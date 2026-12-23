"""
test_cme_paper.py -- the paper account (src/cme/paper.py) must act exactly like the back-test, day by day.

This is also the strongest look-ahead test of the whole chain: every step sees a panel that is cut off at its own date, so
it cannot know anything about later days, and still has to end up with the same dollars as the back-test over all data.
Needs the C++ engine (bash cpp/cme_engine/build.sh); made-up prices only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.cme import engine, paper
from src.cme.data import save_panel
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
            a.settle(p) if t > T - 6 else a.step(p)                      # no new orders after the first day: same positions
            save_panel(p, tmp_path / name / "panel_now")
            a._save()
        end[name] = a.days()["gross"].sum()
    assert end["late"] == pytest.approx(end["in time"], rel=1e-12)


def test_orders_must_be_written_before_the_close():
    """The close of Friday 2026-12-18 is for the orders of Monday; Christmas is no session."""
    ny = lambda s: pd.Timestamp(s, tz="America/New_York")
    paper.check_clock(pd.Timestamp("2026-12-18"), ny("2026-12-19 10:00"))
    paper.check_clock(pd.Timestamp("2026-12-18"), ny("2026-12-21 09:00"))
    paper.check_clock(pd.Timestamp("2026-12-24"), ny("2026-12-25 15:00"))
    for day, now in (("2026-12-18", "2026-12-21 13:00"), ("2026-12-18", "2026-12-21 18:30"), ("2026-12-17", "2026-12-21 09:00")):
        with pytest.raises(RuntimeError, match="too late"):
            paper.check_clock(pd.Timestamp(day), ny(now))


def test_step_is_locked_until_the_holdout_was_run(monkeypatch, tmp_path, capsys):
    from src.cme import holdout
    monkeypatch.setattr(holdout, "FOLDER", tmp_path)
    monkeypatch.delenv("CME_HOLDOUT", raising=False)
    with pytest.raises(SystemExit):
        paper.main(["step", "--account", str(tmp_path / "x"), "--offline"])
    assert "still locked" in capsys.readouterr().err


def test_replay_never_overwrites_an_account(market, tmp_path):
    paper.Account(tmp_path / "e")
    with pytest.raises(FileExistsError):
        paper.replay(market, 5, tmp_path / "e")
