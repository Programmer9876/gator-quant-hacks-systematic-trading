"""
test_cme_paper.py -- the paper account (src/cme/paper.py) must act exactly like the back-test, day by day.

This is also the strongest look-ahead test of the whole chain: every step sees a panel that is cut off at its own date, so
it cannot know anything about later days, and still has to end up with the same dollars as the back-test over all data.
Needs the C++ engine (bash cpp/cme_engine/build.sh); made-up prices only.
"""
from __future__ import annotations

import json
import os
import shutil
import time

import numpy as np
import pandas as pd
import pytest

from src.cme import engine, paper
from src.cme.synthetic import make_panel

pytestmark = pytest.mark.skipif(engine.binary() is None, reason="cme_engine is not built and cannot be built here")


@pytest.fixture(scope="module")
def market():
    return make_panel(n_days=850, per_group=3, groups=3, seed=3, trend=1.0, missing=0.05, start="2004-06-01")


@pytest.fixture(scope="module")
def ran(market, tmp_path_factory):
    folder = tmp_path_factory.mktemp("account") / "a"
    return folder, paper.replay(market, 12, folder, "human_mix", 1e8, **{"from": 20050601})


def test_day_by_day_equals_backtest(ran):
    _, x = ran
    assert len(x) == 12 and (x["paper"] != 0).sum() >= 10          # it really traded
    np.testing.assert_allclose(x["paper"], x["backtest"], atol=1e-6)


def test_a_council_trades_like_its_backtest(market, tmp_path):
    x = paper.replay(market, 4, tmp_path / "council", "human_mix,human_long", 1e8, **{"from": 20050601})
    assert (x["paper"] != 0).sum() >= 3
    np.testing.assert_allclose(x["paper"], x["backtest"], atol=1e-6)


def test_an_ai_trader_learns_on_the_same_day_as_in_its_backtest(market, tmp_path):
    # Eight sessions around the turn of the year, when the trader is trained again. The account cannot know on the last session
    # of December that the year is over, so the back-test must not use the new weights before the first session of January.
    p = paper.cut(market, int(market["dates"].searchsorted(pd.Timestamp("2007-01-05"))))
    x = paper.replay(p, 8, tmp_path / "ridge", "ridge", 1e8, **{"from": 20060101})
    assert (x["paper"] != 0).sum() >= 7 and x.index[0].year == 2006 and x.index[-1].year == 2007
    np.testing.assert_allclose(x["paper"], x["backtest"], atol=1e-6)


def test_order_book_is_complete_and_dated_before_the_fill(ran, market):
    folder, _ = ran
    o = pd.read_csv(folder / "orders.csv")
    assert o.groupby("data_until")["sym"].nunique().eq(len(market["sym"])).all()       # one line per market and step, also zeros
    assert o["data_until"].is_monotonic_increasing and o["data_id"].nunique() == o["data_until"].nunique()
    a = paper.Account(folder)
    assert (a.days()["date"].dt.date.astype(str).to_numpy() == o["data_until"].unique()[1:]).all()      # filled one session later


def test_second_step_on_the_same_day_does_nothing(market, tmp_path):
    a = paper.Account(tmp_path / "b", capital=1e8)
    assert a.step(market) is not None
    before = (tmp_path / "b" / "orders.csv").read_bytes()
    assert a.step(market) is None and (tmp_path / "b" / "orders.csv").read_bytes() == before


def last_steps(n, folder, market):
    T = len(market["dates"])
    for t in range(T - n, T):
        paper.Account(folder, capital=1e8).step(paper.cut(market, t))
    return folder


@pytest.fixture(scope="module")
def undisturbed(market, tmp_path_factory):
    return last_steps(3, tmp_path_factory.mktemp("undisturbed") / "a", market)


@pytest.mark.parametrize("moment", range(11))
def test_a_step_interrupted_at_any_moment_is_simply_repeated(market, undisturbed, tmp_path, monkeypatch, moment):
    """Power cut in the second step: at moment 0 while the trader thinks, at moment 1 when all is ready but not yet valid, later
    while the eight files are moved into their places. Whatever happens, no day may be booked twice and no order filled twice."""
    T, folder = len(market["dates"]), tmp_path / "a"
    paper.Account(folder, capital=1e8).step(paper.cut(market, T - 3))
    calls, replace = [], os.replace

    def cut_off(*x, **k):
        raise KeyboardInterrupt("power cut")

    def counted(*x):
        calls.append(x)
        return cut_off() if len(calls) == moment else replace(*x)
    with monkeypatch.context() as m:
        m.setattr(paper.os, "replace", counted)
        if moment == 0:
            m.setattr(paper.engine, "run", cut_off)
        if moment <= 9:
            with pytest.raises(KeyboardInterrupt):
                paper.Account(folder).step(paper.cut(market, T - 2))
        else:                                                           # there is no tenth renaming: this step is complete
            paper.Account(folder).step(paper.cut(market, T - 2))
            assert len(calls) == 9
    last_steps(2, folder, market)
    for f in ("days.csv", "book.csv", "positions.csv", "settings.json", "panel_now.bin"):
        assert (folder / f).read_bytes() == (undisturbed / f).read_bytes(), f
    a, b = (pd.read_csv(d / "orders.csv").drop(columns="made_at") for d in (folder, undisturbed))
    pd.testing.assert_frame_equal(a, b)
    assert not (folder / "step.done").exists() and not (folder / "step.tmp").exists()


def _edit(name, change):
    def do(folder):
        x = pd.read_csv(folder / name)
        change(x)
        x.to_csv(folder / name, index=False)
    return do


def _json(**new):
    def do(folder):
        f = folder / "settings.json"
        f.write_text(json.dumps(json.loads(f.read_text()) | new))
    return do


def _cut(name, n):
    return lambda folder: (folder / name).write_bytes((folder / name).read_bytes()[:-n])


@pytest.mark.parametrize("damage", [
    *(lambda folder, f=f: (folder / f).unlink() for f in ("positions.csv", "orders.csv", "days.csv", "book.csv", "settings.json")),
    _edit("positions.csv", lambda x: x.__setitem__("contracts", -x["contracts"])), _edit("positions.csv", lambda x: x.drop(index=0, inplace=True)),
    _edit("days.csv", lambda x: x.__setitem__("equity", x["equity"] + 1e6)), _edit("orders.csv", lambda x: x.__setitem__("data_until", pd.to_datetime(x["data_until"]).dt.strftime("%m/%d/%Y"))),
    _cut("orders.csv", 150), _cut("orders.csv", 1), _cut("days.csv", 1), _json(last_day="2007-08-28"), _json(last_day="2007-08-30 00:00:00")])
def test_damaged_files_stop_the_account_and_stay_as_they_are(market, undisturbed, tmp_path, damage):
    folder = tmp_path / "a"
    shutil.copytree(undisturbed, folder)
    cut = len(market["dates"]) - 1
    longer = {k: market[k] for k in market} | {"dates": market["dates"].append(market["dates"][-1:] + pd.offsets.BDay(1))}
    longer |= {k: np.vstack([market[k], market[k][cut:]]) for k in paper.FIELDS}
    damage(folder)
    before = {f.name: f.read_bytes() for f in folder.iterdir()}
    with pytest.raises(RuntimeError, match="do not belong together"):
        paper.Account(folder, capital=1e8).step(longer)
    assert {f.name: f.read_bytes() for f in folder.iterdir()} == before


def test_two_programs_at_once_are_refused(market, tmp_path):
    a = paper.Account(tmp_path / "f", capital=1e8)
    with paper.alone(tmp_path / "f"), pytest.raises(RuntimeError, match="another program"):
        a.step(market)
    assert a.step(market) is not None


def test_an_account_keeps_its_trader_and_its_capital(market, tmp_path, capsys):
    """From its first step on: only looking at a new account settles nothing."""
    assert paper.main(["show", "--account", str(tmp_path / "g"), "--trader", "human_mix"]) == 0
    assert "no session settled yet" in capsys.readouterr().out
    paper.Account(tmp_path / "g", "ridge", 5e5).step(market, quick=True)
    for wrong in (["--trader", "human_mix"], ["--trader", "ridge", "--capital", "1000000"]):
        with pytest.raises(SystemExit):
            paper.main(["show", "--account", str(tmp_path / "g"), *wrong])
        assert "belongs to ridge and started with 500,000" in capsys.readouterr().err
    assert paper.main(["show", "--account", str(tmp_path / "g"), "--trader", "ridge"]) == 0


def test_the_council_of_the_plan_is_the_default_trader(market, tmp_path, monkeypatch, capsys):
    """The account keeps the members it started with: another council in a later plan needs a new account."""
    from src.cme.holdout import PLAN
    monkeypatch.setattr(paper, "OUT", tmp_path)
    assert paper.main(["show"]) == 0 and len(PLAN["council"]) > 2
    assert capsys.readouterr().out.startswith(",".join(PLAN["council"]) + ": no session")
    monkeypatch.setitem(PLAN, "council", ["human_mix", "ridge"])
    paper.Account(tmp_path / "paper" / "council", "human_mix,ridge").step(market, quick=True)
    assert paper.main(["show"]) == 0 and capsys.readouterr().out.startswith("human_mix,ridge: orders written")
    monkeypatch.setitem(PLAN, "council", ["human_mix", "ridge", "linear"])
    with pytest.raises(SystemExit):
        paper.main(["show"])


def test_missed_days_get_no_new_orders(market, tmp_path):
    a, T = paper.Account(tmp_path / "c", capital=1e8), len(market["dates"])
    first = a.step(paper.cut(market, T - 6)).set_index("sym")["order"]
    a.step(market)                                                      # five sessions later: only the first orders were live
    ok = market["ok"][T - 5] == 1
    want = np.where(ok, first.reindex(market["sym"]).to_numpy(), 0.0)
    assert (want != 0).any()
    np.testing.assert_allclose([a.positions()[s] for s in market["sym"]], want)
    assert len(a.days()) == 5


def test_wrong_data_set_is_refused(market, tmp_path):
    a = paper.Account(tmp_path / "d", capital=1e8)
    a.step(paper.cut(market, 700))
    for other in (market | {"dates": market["dates"] + pd.Timedelta(days=1)}, market | {"price": market["price"] * 1.01},
                  market | {"sym": market["sym"][::-1]}):
        with pytest.raises(RuntimeError, match="not the data set"):
            a.step(other)
    one = market | {"price": market["price"].copy()}
    one["price"][690, 0] *= 1.01                                       # a single corrected close is fine
    assert a.check_history(one) == 1


def spoiled(market, **new):
    """The market with other numbers; new = name: function that changes a copy of the table."""
    p = market | {k: market[k].copy() for k in new}
    for k, change in new.items():
        change(p[k])
    return p


@pytest.mark.parametrize("live", [5, 50, 100])
@pytest.mark.parametrize("what", ["doubled", "lost", "first half lost"])
def test_a_lost_or_wrong_file_of_one_market_is_refused(market, tmp_path, live, what):
    """Its closes since the last contract-level price are other ones, or gone: one of nine markets, far from 5% of all days and markets."""
    T, j, folder = len(market["dates"]), 4, tmp_path / "a"
    paper.Account(folder, capital=1e8).step(paper.cut(market, T - 2))
    first, last = T - live, T - live // 2 if what == "first half lost" else T

    def double(x):
        x[first:last, j] *= 2

    def stands(x):
        x[first:last, j] = x[first - 1, j]

    def none(x):
        x[first:last, j] = 0
    bad = spoiled(market, price=double) if what == "doubled" else spoiled(market, price=stands, ok=none, chg=none)
    before = {f.name: f.read_bytes() for f in folder.iterdir()}
    with pytest.raises(RuntimeError, match=rf"in {market['sym'][j]} \(\d+ changed, \d+ gone\): this is not the data set"):
        paper.Account(folder).step(bad)
    assert {f.name: f.read_bytes() for f in folder.iterdir()} == before


def test_a_few_corrected_closes_and_new_ones_are_accepted_in_every_market(market, tmp_path):
    T, a = len(market["dates"]), paper.Account(tmp_path / "a", capital=1e8)

    def three(x):
        x[T - 5:T - 2] *= 1.001

    def one(x):
        x[T - 30] = 0
    a.step(paper.cut(spoiled(market, ok=one), T - 2))                           # one session was missing and comes later
    p = spoiled(market, price=three)
    assert a.check_history(p) == int((market["price"][T - 5:T - 2] != p["price"][T - 5:T - 2]).sum()) == 3 * len(market["sym"])


@pytest.mark.parametrize("term, words", [("mult", "dollars per point"), ("fee", "commission")])
def test_other_contract_terms_are_refused(market, tmp_path, term, words):
    a = paper.Account(tmp_path / "a", capital=1e8)
    a.step(paper.cut(market, 700))
    with pytest.raises(RuntimeError, match=f"other {words} than before in {market['sym'][3]}: this is not"):
        a.step(spoiled(market, **{term: lambda x: x.__setitem__(3, 2 * x[3])}))


@pytest.mark.parametrize("first", [True, False])
def test_a_very_large_move_is_believed_with_a_warning(market, tmp_path, capsys, first):
    T, a = len(market["dates"]), paper.Account(tmp_path / "a", capital=1e8)
    if not first:
        a.step(paper.cut(market, T - 2))
    j = int(np.flatnonzero(market["ok"][-1] == 1)[0])
    up = 0.3 * market["price"][-2, j]
    p = spoiled(market, price=lambda x: x.__setitem__((-1, j), x[-2, j] + up), chg=lambda x: x.__setitem__((-1, j), up))
    assert "WARNING" not in capsys.readouterr().out
    assert a.step(p) is not None
    out = [x for x in capsys.readouterr().out.splitlines() if x.startswith("WARNING")]
    assert len(out) == 1 and f"{market['sym'][j]} {up:+g} points" in out[0] and str(market["dates"][-1].date()) in out[0]


def without_orders(a: paper.Account) -> None:
    """From now on the account goes on, but nothing is bought or sold: its positions stay as they are."""
    decide = a.decide
    a.decide = lambda *x, **k: decide(*x, **k).assign(order=0.0)


def test_a_close_that_comes_late_is_booked(market, tmp_path):
    """One market has no close on a day; it is filled in on the next day. The account must end like one that knew it at once."""
    T, late = len(market["dates"]), market | {k: market[k].copy() for k in ("chg", "ok", "price")}
    end = {}
    for name in ("in time", "late"):
        a = paper.Account(tmp_path / name, capital=1e8)
        for t in range(T - 6, T):
            p = paper.cut(market, t)
            if name == "late" and t >= T - 5:
                held = np.array([a.positions()[s] for s in market["sym"]])
                if t == T - 3:
                    j = int(np.argmax(np.abs(held) * (market["ok"][t] == 1) * (market["chg"][t] != 0)))
                    late["chg"][t, j], late["ok"][t, j], late["price"][t, j] = 0.0, 0.0, late["price"][t - 1, j]
                    p = paper.cut(late, t)
                    assert held[j] != 0
            a.step(p)
            if t == T - 6:
                without_orders(a)
        end[name] = a.days()["gross"].sum()
    assert end["late"] == pytest.approx(end["in time"], rel=1e-12)


def test_a_market_whose_closes_come_a_week_late_does_not_stop_the_account(market, tmp_path):
    """The price that stood in for the missing closes is no known close: replacing it is news, not another data set."""
    T, late = len(market["dates"]), market | {k: market[k].copy() for k in ("chg", "ok", "price")}
    end = {}
    j = int(np.argmax((market["ok"][T - 8:T - 1] == 1).sum(axis=0) * (np.abs(market["chg"][T - 8:T - 1]) > 0).sum(axis=0)))
    for t in range(T - 7, T - 2):
        late["chg"][t, j], late["ok"][t, j], late["price"][t, j] = 0.0, 0.0, late["price"][t - 1, j]
    for name in ("in time", "late"):
        a = paper.Account(tmp_path / name, capital=1e8)
        for t in range(T - 8, T):
            a.step(paper.cut(late if name == "late" and T - 7 <= t < T - 2 else market, t))
        end[name] = len(a.days())
    assert end["late"] == end["in time"]


def test_a_roll_that_shows_one_session_late_is_paid_for(market, tmp_path):
    """Contract-level data tell only in the next session that a contract was changed at the last close (data.stitch)."""
    T, end = len(market["dates"]), {}
    m = market | {"roll": market["roll"].copy()}
    m["roll"][T - 8:T - 1] = 1.0
    for name in ("in time", "late"):
        a = paper.Account(tmp_path / name, capital=1e8)
        for t in range(T - 9, T):
            p = paper.cut(m, t)
            if name == "late":
                p = p | {"roll": np.vstack([p["roll"][:-1], np.zeros(len(p["sym"]))])}
            a.step(p)
        end[name] = a.days()
    x, y = end["in time"], end["late"]
    np.testing.assert_array_equal(x["gross"], y["gross"])
    assert y["cost"].sum() == pytest.approx(x["cost"].sum(), rel=1e-12) and (x["cost"] - y["cost"]).abs().iloc[1:-1].max() > 0
    assert y["cost"].iloc[0] < 0.5 * x["cost"].iloc[0] and y["equity"].iloc[-1] == pytest.approx(x["equity"].iloc[-1], rel=1e-14)


def test_the_rolls_of_a_session_that_was_missing_are_paid_for(market, tmp_path):
    """The supplier leaves out a whole session, in which everything was rolled, and delivers it days later."""
    T, end = len(market["dates"]), {}
    m = market | {"roll": market["roll"].copy()}
    hole = T - 5
    m["roll"][hole] = 1.0
    keep = np.arange(T) != hole
    for name in ("in time", "late"):
        a = paper.Account(tmp_path / name, capital=1e8)
        for t in range(T - 8, T):
            p = paper.cut(m, t)
            if name == "late" and hole <= t < T - 2:
                rows = keep[:t + 1]
                p = p | {k: p[k][rows] for k in ("dates", *paper.FIELDS)}
            a.step(p)
            if t == T - 8:
                without_orders(a)                                       # the same contracts all the time, so only the roll can differ
        end[name] = a.days().set_index("date")
        assert np.abs(a.book().iloc[0]).sum() > 0
    x, y = end["in time"], end["late"]
    assert len(y) == len(x) - 1 and x["cost"].sum() > 0
    assert y["cost"].sum() == pytest.approx(x["cost"].sum(), rel=1e-12) and y["gross"].sum() == pytest.approx(x["gross"].sum(), rel=1e-9)


def test_the_first_real_step_builds_its_own_starting_panel(market, monkeypatch, tmp_path):
    from src.cme import yahoo
    calls = []
    monkeypatch.setattr(paper, "CME_DATA", tmp_path)
    monkeypatch.setattr(paper, "build_panel", lambda end, contracts: calls.append((end, len(contracts))) or market)
    monkeypatch.setattr(yahoo, "extend", lambda p, syms: p)
    for _ in range(2):
        p = paper.newest_panel(None, download=False)
        assert p["sym"] == market["sym"] and len(p["dates"]) == len(market["dates"])
    assert calls == [("2025-09-22", 43)]                                # once is enough


def test_an_old_mistake_in_the_data_is_booked_when_it_is_corrected(market, tmp_path):
    """The price change of a session thirty days ago was wrong. Its correction is worth contracts held then x dollars."""
    T, a = len(market["dates"]), paper.Account(tmp_path / "old", capital=1e8)
    a.step(paper.cut(market, T - 40))
    a.step(paper.cut(market, T - 2))
    without_orders(a)
    right = market | {k: market[k].copy() for k in ("chg", "price")}
    held = a.book().loc[market["dates"][T - 31]]
    j = int(np.argmax(np.abs(held.to_numpy())))
    right["chg"][T - 30, j] += 0.5
    right["price"][T - 30, j] += 0.5
    before = float((a.book().iloc[-1].to_numpy() * market["mult"] * market["chg"][T - 1]).sum())
    a.step(right)
    assert held.iloc[j] != 0 and a.days()["gross"].iloc[-1] == pytest.approx(before + held.iloc[j] * market["mult"][j] * 0.5, rel=1e-9)


def test_orders_must_be_written_before_the_close():
    """The close of Friday 2026-12-18 is for the orders of Monday; Christmas is no session."""
    ny = lambda s: pd.Timestamp(s, tz="America/New_York")
    paper.check_clock(pd.Timestamp("2026-12-18"), ny("2026-12-19 10:00"))
    paper.check_clock(pd.Timestamp("2026-12-18"), ny("2026-12-21 09:00"))
    paper.check_clock(pd.Timestamp("2026-12-24"), ny("2026-12-25 15:00"))
    for day, now in (("2026-12-18", "2026-12-21 13:00"), ("2026-12-18", "2026-12-21 18:30"), ("2026-12-17", "2026-12-21 09:00")):
        with pytest.raises(RuntimeError, match="too late"):
            paper.check_clock(pd.Timestamp(day), ny(now))


def test_a_slow_trader_misses_the_deadline(market, tmp_path, monkeypatch):
    """The step begins in time, but the trader thinks until after 13:00: its orders must not count."""
    a, day = paper.Account(tmp_path / "slow", capital=1e8), market["dates"][-1]
    noon = (day + pd.offsets.BDay(1) + pd.Timedelta(hours=12)).tz_localize("America/New_York")
    clock = iter([0.0, 3601.0, 0.0, 60.0])
    monkeypatch.setattr(paper.time, "monotonic", lambda: next(clock))
    with pytest.raises(RuntimeError, match="too late"):
        a.step(market, noon)
    assert a.set["last_day"] is None and a.orders().empty
    assert len(a.step(market, noon)) == len(market["sym"]) and a.set["last_day"] == str(day.date())


def test_an_order_without_a_close_lapses_with_a_message(market, tmp_path, capsys):
    T, a = len(market["dates"]), paper.Account(tmp_path / "lapsed", capital=1e8)
    n = a.step(paper.cut(market, T - 2)).set_index("sym")["order"]
    j = int(np.argmax(np.abs(n.to_numpy())))
    p = market | {"ok": market["ok"].copy()}
    p["ok"][T - 1, j] = 0.0
    capsys.readouterr()
    a.step(p)
    said, sym = capsys.readouterr().out, market["sym"][j]
    assert n.iloc[j] != 0 and f"no close on {market['dates'][-1].date()}, order lapsed: " in said and f"{n.iloc[j]:+g} {sym}" in said
    assert a.positions()[sym] == 0


def test_step_is_locked_until_the_holdout_was_run(monkeypatch, tmp_path, capsys):
    from src.cme import holdout
    monkeypatch.setattr(holdout, "FOLDER", tmp_path)
    monkeypatch.delenv("CME_HOLDOUT", raising=False)
    monkeypatch.setattr(holdout, "OPENED", {})
    with pytest.raises(SystemExit):
        paper.main(["step", "--account", str(tmp_path / "x"), "--offline"])
    assert "still locked" in capsys.readouterr().err and holdout.log() == []
    # Whoever gives up the lock leaves a trace, and the test cannot be run as if nothing had happened.
    monkeypatch.setattr(paper, "newest_panel", lambda *a: (_ for _ in ()).throw(RuntimeError("no data here")))
    with pytest.raises(RuntimeError, match="no data here"):
        paper.main(["step", "--account", str(tmp_path / "x"), "--offline", "--unlock"])
    assert [e["event"] for e in holdout.log()] == ["lock given up"]
    with pytest.raises(SystemExit, match="already opened"):
        holdout.run("main")


def test_replay_never_overwrites_an_account(market, tmp_path):
    paper.Account(tmp_path / "e").step(market)
    with pytest.raises(FileExistsError):
        paper.replay(market, 5, tmp_path / "e")


@pytest.mark.skipif(not hasattr(os, "register_at_fork"), reason="helpers are not forked here")
def test_the_helpers_of_a_killed_program_do_not_keep_its_lock(tmp_path):
    """A program is killed while its helpers run. They hold a copy of everything it had open, and the next start was refused as long as they lived."""
    first = os.fork()
    if not first:
        with paper.alone(tmp_path):
            helper = os.fork()
            if not helper:
                time.sleep(30)
                os._exit(0)
            (tmp_path / "helper").write_text(str(helper))
            os._exit(0)                                                        # no clean end
    os.waitpid(first, 0)
    helper = int((tmp_path / "helper").read_text())
    try:
        time.sleep(0.5)
        os.kill(helper, 0)                                                     # it is still there
        with paper.alone(tmp_path):
            pass
    finally:
        os.kill(helper, 9)
