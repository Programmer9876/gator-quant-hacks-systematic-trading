"""
test_cme_holdout.py -- the lock on the holdout years (src/cme/holdout.py), tried on made-up prices.

What must hold: one look per window, a trace of every attempt that is written before the first number exists, no run with
uncommitted code, and no result when the past changes as soon as later years are added.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.cme import engine, holdout
from src.cme.data import load_panel, save_panel
from src.cme.paper import cut
from src.cme.synthetic import make_panel

pytestmark = pytest.mark.skipif(engine.binary() is None, reason="cme_engine is not built and cannot be built here")

CLEAN = {"commit": "c0", "changed": [], "code": "f0"}


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """A small market from 2012 to 2020 in place of the real data. All contracts are rolled at the last close of the development
    years. As with the real data (data.stitch), the panel that ends there cannot know it yet."""
    p = make_panel(n_days=2250, per_group=3, groups=3, seed=4, trend=1.0, start="2012-01-02")
    last = int(np.flatnonzero(p["dates"] <= holdout.DEV_END)[-1])
    p["roll"][last] = 1.0
    dev = cut(p, last)
    dev["roll"] = np.vstack([dev["roll"][:-1], np.zeros(len(p["sym"]))])
    assert p["dates"][-1].year == 2020
    save_panel(dev, tmp_path / "panel_dev")
    exe = engine.binary()
    monkeypatch.setattr(engine, "binary", lambda build=True: exe)
    monkeypatch.delenv("CME_ENGINE", raising=False)
    monkeypatch.setattr(holdout, "OPENED", {})
    monkeypatch.setattr(holdout, "CME_DATA", tmp_path)
    monkeypatch.setattr(holdout, "FOLDER", tmp_path / "holdout")
    monkeypatch.setattr(holdout, "PLAN", holdout.PLAN | {"traders": ["human_long", "human_trend", "human_mix"], "council": ["human_mix", "human_trend"], "champion": "council_equal"})
    monkeypatch.setattr(holdout, "code_state", lambda: CLEAN)
    monkeypatch.setattr(holdout, "build_panel", lambda end, contracts: dev)
    monkeypatch.setattr(holdout, "make_panel", lambda window, contracts=None: p)
    monkeypatch.setattr(engine, "build_engine", lambda: None)
    return p


def test_one_look_and_a_trace(lab, tmp_path):
    r = holdout.run("main")
    events = [e["event"] for e in holdout.log()]
    assert events == ["started", "finished"]
    assert r["gap_before_2019"] <= 1e-12 and r["days"] == (lab["dates"] >= "2019-01-01").sum()
    assert r["verdict"][0].startswith(f"council_equal: net Sharpe {r['table']['council_equal']['sharpe']:.2f} ") and r["verdict"][0].endswith("0.000: PASSED")
    assert f"difference {r['table']['council_equal']['sharpe'] - r['table']['human_mix']['sharpe']:+.2f} " in r["verdict"][2]
    assert r["champion_with_crypto"] == pytest.approx(r["table"]["council_equal"]["sharpe"], abs=1e-3)      # the same panel here
    assert set(r["table"]) == {"human_long", "human_trend", "human_mix", "council_equal", "council_merit"}
    # The Sharpe ratio in the table is the plain one of the daily returns inside the window.
    x = engine.read_series(tmp_path / "holdout" / "main" / "x_arena_net.csv").loc["2019-01-01":, "human_mix"]
    assert r["table"]["human_mix"]["sharpe"] == pytest.approx(x.mean() / x.std() * 252 ** 0.5, abs=1e-3)
    with pytest.raises(SystemExit, match="already opened"):
        holdout.run("main")
    assert len(holdout.log()) == 2
    second = holdout.run("main", again="test of the log")
    assert second["verdict"][0] == "NOT THE FIRST RUN (1 before, whose results could be read: this is no holdout result any more; reason: test of the log)"
    assert second["verdict"][1:] == r["verdict"]
    assert [e.get("again") for e in holdout.log() if e["event"] == "started"] == [None, "test of the log"]
    # `show` puts the first look at every window together: here that is the window "main" alone
    y = engine.read_series(tmp_path / "holdout" / "main" / "x_arena_net.csv").loc["2019-01-01":, "council_equal"]
    assert f"all {len(y)} locked days" in holdout.together() and f"net Sharpe {y.mean() / y.std() * 252 ** 0.5:.2f}" in holdout.together()
    # ... but not with a champion that was named afterwards.
    holdout.PLAN["champion"] = "council_merit"
    assert "champion of the plan was changed" in holdout.together()


def test_only_members_sit_in_the_council(lab, tmp_path):
    holdout.run("main")
    x = tmp_path / "holdout" / "main" / "x"
    engine.run("arena", panel=f"{x}_panel", forecasts=x, agents="human_mix,human_trend", out=tmp_path / "two")
    got, two = engine.read_table(f"{x}_council_equal.forecast"), engine.read_table(tmp_path / "two_council_equal.forecast")
    np.testing.assert_array_equal(got, two)
    engine.run("arena", panel=f"{x}_panel", forecasts=x, agents="human_long,human_mix,human_trend", out=tmp_path / "three")
    assert not np.array_equal(got, engine.read_table(tmp_path / "three_council_equal.forecast"), equal_nan=True)
    with pytest.raises(RuntimeError, match="not one of the --agents"):
        engine.run("arena", panel=f"{x}_panel", forecasts=x, agents="human_long,human_mix", council="human_trend", out=tmp_path / "bad")


def test_forecasts_of_other_data_are_refused(lab, tmp_path):
    dev, x = load_panel(tmp_path / "panel_dev"), tmp_path / "dev"
    save_panel(dev, x)
    engine.run("league", panel=x, agents="human_mix,human_trend", out=x)
    engine.run("arena", panel=x, forecasts=x, agents="human_mix,human_trend")
    engine.run("stress", panel=x, forecasts=x, agents="human_mix")
    save_panel(dev | {"fee": dev["fee"] * 1.01}, x)
    for command in ("arena", "stress"):
        with pytest.raises(RuntimeError, match="was not made from this panel"):
            engine.run(command, panel=x, forecasts=x, agents="human_mix,human_trend")


def test_the_plan_is_consistent():
    p = holdout.PLAN
    assert set(p["council"]) < set(p["traders"]) and p["traders"][0] == "human_mix" and len(set(p["traders"])) == len(p["traders"])
    assert set(p["yahoo_markets"]) < set(p["markets"]) and "BTC" not in p["markets"]


def test_the_short_windows_decide_nothing(lab, monkeypatch):
    monkeypatch.setitem(holdout.PLAN["windows"], "newer", ("2019-07-01", None))      # the made-up prices end in 2020
    holdout.run("main")
    assert "too short to decide" in holdout.run("newer")["verdict"][0]


def test_a_crash_still_counts_as_a_look(lab, monkeypatch):
    make = holdout.make_panel

    def broken(window, contracts=None):
        raise RuntimeError("disk full")
    monkeypatch.setattr(holdout, "make_panel", broken)
    with pytest.raises(RuntimeError, match="disk full"):
        holdout.run("main")
    assert [e["event"] for e in holdout.log()] == ["started"]
    with pytest.raises(SystemExit, match="already opened"):
        holdout.run("main")
    # The report of the second run says that nothing could be read after the first; not so once the lock was given up.
    monkeypatch.setattr(holdout, "make_panel", make)
    assert not holdout.readable("main")
    assert holdout.run("main", again="disk full")["verdict"][0].startswith("NOT THE FIRST RUN (1 before, broken off before any result was written; reason: disk full)")
    assert holdout.readable("main") and not holdout.readable("newer")
    holdout.give_up("paper account")
    assert holdout.readable("newer")


def test_results_after_a_broken_first_run_come_from_the_finished_one(lab, monkeypatch, tmp_path):
    compete = holdout._compete

    def broken(p, stem, first, stress=True):
        x = compete(p, stem, first, stress)
        if stem.parent.name == "main":                                  # all files are written, then the computer stops
            f = tmp_path / "holdout" / "main" / "x_arena_net.csv"
            f.write_text(f.read_text().replace("0.0", "0.1"))
            raise RuntimeError("power cut")
        return x
    monkeypatch.setattr(holdout, "_compete", broken)
    with pytest.raises(RuntimeError, match="power cut"):
        holdout.run("main")
    r = holdout.run("main", again="power cut")
    x = engine.read_series(tmp_path / "holdout" / "main_2" / "x_arena_net.csv").loc["2019-01-01":, "council_equal"]
    assert "NOT THE FIRST RUN (1 before, whose results could be read" in r["verdict"][0] and r["folder"] == "main_2" and f"net Sharpe {x.mean() / x.std() * 252 ** 0.5:.2f}" in holdout.together()


def test_a_new_clone_knows_which_windows_were_opened(lab, monkeypatch):
    monkeypatch.setattr(holdout, "OPENED", {"main": "2026-12-31 (commit abc)"})
    assert holdout.log() == [] and holdout.finished("main") and not holdout.finished("newer")
    with pytest.raises(SystemExit, match="already opened on 2026-12-31"):
        holdout.run("main")


def test_another_engine_is_refused(lab, monkeypatch):
    monkeypatch.setenv("CME_ENGINE", "/somewhere/else")
    with pytest.raises(SystemExit, match="unset CME_ENGINE"):
        holdout.run("main")
    assert holdout.log() == []


@pytest.mark.parametrize("what", ["chg", "price", "carry", "ok", "roll", "hs"])
def test_a_development_panel_of_other_code_is_refused(lab, tmp_path, what):
    dev = load_panel(tmp_path / "panel_dev")
    dev[what] = dev[what].copy()
    dev[what].flat[-1] = 0.123
    save_panel(dev, tmp_path / "panel_dev")
    with pytest.raises(SystemExit, match="was not made by this code"):
        holdout.run("main")
    assert holdout.log() == []


@pytest.mark.parametrize("later, noted", [({"code": "f1"}, True), ({"changed": [" M src/cme/data.py"]}, True), ({"commit": "c1"}, False)])
def test_a_change_of_the_code_during_the_run_is_noted(lab, monkeypatch, later, noted):
    states = [CLEAN]                                                    # before the run; afterwards the changed state, however often asked
    monkeypatch.setattr(holdout, "code_state", lambda: states.pop(0) if states else CLEAN | later)
    assert ("code was changed" in holdout.run("main")["verdict"][-1]) == noted


@pytest.mark.parametrize("p, sharpe, want", [(0.01, 0.9, "PASSED"), (0.2, 0.3, "NOT PASSED"), (0.01, -0.9, "NOT PASSED")])
def test_the_sentence_follows_the_numbers_of_the_champion(p, sharpe, want):
    champion = holdout.PLAN["champion"]
    rows = [(who, k, v) for who, more in ((champion, 0), ("human_mix", 5), ("human_long", 7)) for k, v in {"p_zero": p, "sharpe": sharpe + more, "lo": 0.0, "hi": 2.0}.items()]
    d = pd.DataFrame({"a": [champion], "b": ["human_mix"], "sharpe_diff": [0.25], "lo": [-1.0], "hi": [1.0]})
    s = holdout.verdict("main", pd.DataFrame(rows, columns=["trader", "test", "value"]), d)
    assert s[0].endswith(f": {want}") and f"net Sharpe {sharpe:.2f} " in s[0] and "difference +0.25 " in s[2]


def test_saved_panels_of_locked_years_are_refused(lab, tmp_path, capfd):
    """A broken-off run leaves such a panel on the disk: no command may show its years by accident."""
    from src.cme import __main__ as command, paper
    save_panel(lab, tmp_path / "long")
    show = ["league", "--panel", str(tmp_path / "long"), "--agents", "human_long", "--out", str(tmp_path / "y")]
    replay = ["replay", "--base", str(tmp_path / "long"), "--days", "2", "--account", str(tmp_path / "acc")]
    for attempt in (lambda: command.main(show), lambda: paper.main(replay)):
        with pytest.raises(SystemExit, match=r"ends on 2020-.* and shows locked years \(main\)"):
            attempt()
    for f in ("long.txt", "long.bin"):
        with pytest.raises(SystemExit, match="shows locked years"):
            holdout.guard(tmp_path / f)
    holdout.guard(tmp_path / "panel_dev")                               # ends in 2018
    assert "human_long" not in capfd.readouterr().out.replace("--agents human_long", "") and holdout.still_locked("2018-12-31") == []
    assert holdout.still_locked("2019-01-01") == ["main"] and holdout.still_locked() == ["main", "newer", "yahoo"]
    holdout.run("main")
    assert command.main(show) == 0 and holdout.still_locked("2024-03-28") == [] and holdout.still_locked("2024-04-02") == ["newer"]
    holdout.give_up("test")
    assert holdout.still_locked() == []


def test_a_cut_comparison_file_is_not_used(lab, monkeypatch, tmp_path):
    """The run over the known years was killed while it wrote its files: the next one must compute it again."""
    holdout.run("main")
    known = next((tmp_path / "holdout").glob("dev_*"))
    whole = (known / "x_arena_net.csv").read_text()
    (known / "x_arena_net.csv").write_text("".join(whole.splitlines(keepends=True)[:900]))
    (known / "x.txt").unlink()
    holdout.run("main", again="the first one was killed")
    assert (known / "x_arena_net.csv").read_text() == whole


def test_nothing_was_seen_yet(lab):
    assert holdout.together() == "no window has been opened"


def test_uncommitted_code_is_refused(lab, monkeypatch):
    monkeypatch.setattr(holdout, "code_state", lambda: CLEAN | {"changed": [" M src/cme/data.py"]})
    with pytest.raises(SystemExit, match="commit first"):
        holdout.run("main")
    assert holdout.log() == []


def test_no_result_when_the_past_changes(lab, monkeypatch):
    changed = lab | {"chg": lab["chg"].copy()}
    changed["chg"][1500, 0] *= 1.0001                                   # one old price change is a tiny bit different
    monkeypatch.setattr(holdout, "make_panel", lambda window, contracts=None: changed)
    with pytest.raises(SystemExit, match="looks ahead"):
        holdout.run("main")
    last = holdout.log()[-1]
    assert last["verdict"][0].startswith("INVALID") and "table" not in last


@pytest.mark.parametrize("ahead", [1, 2, 5])
def test_a_forecast_that_knows_the_future_is_caught(lab, monkeypatch, ahead):
    """The forecast of one trader gets a piece of the price move `ahead` sessions later; 2 is the move that it earns."""
    run = engine.run

    def league_that_peeks(command, *x, **k):
        text = run(command, *x, **k)
        if command == "league":
            f, chg = Path(f"{k['out']}_human_mix.forecast"), load_panel(k["panel"])["chg"]
            raw = f.read_bytes()
            table = np.frombuffer(raw, "<f8", chg.size, 8).reshape(chg.shape).copy()
            table[:-ahead] = np.clip(table[:-ahead] + np.sign(chg[ahead:]), -20, 20)
            f.write_bytes(raw[:8] + table.tobytes() + raw[8 + table.nbytes:])
        return text
    monkeypatch.setattr(engine, "run", league_that_peeks)
    with pytest.raises(SystemExit, match="human_mix.*something looks ahead"):
        holdout.run("main")
    assert "table" not in holdout.log()[-1] and holdout.log()[-1]["forecasts_changed"] == ["human_mix", "council_equal", "council_merit"]
    with pytest.raises(SystemExit, match="'main' first"):               # a run without a result does not open the way either
        holdout.run("newer")


def test_the_main_window_comes_first(lab, monkeypatch):
    """The files of a later window hold the daily results of all windows before it."""
    end = int(np.flatnonzero(lab["dates"] <= "2019-12-31")[-1])
    monkeypatch.setattr(holdout, "PLAN", holdout.PLAN | {"windows": {"main": ("2019-01-01", "2019-12-31"), "newer": ("2020-01-01", None)}})
    monkeypatch.setattr(holdout, "make_panel", lambda window, contracts=None: cut(lab, end) if window == "main" else lab)
    with pytest.raises(SystemExit, match="'main' first"):
        holdout.run("newer")
    assert holdout.log() == []
    holdout.run("main")
    assert holdout.run("newer")["days"] == (lab["dates"] >= "2020-01-01").sum()


def test_code_state_sees_this_repository():
    s = holdout.code_state()
    assert len(s["commit"]) == 40 and len(s["code"]) == 16
    json.dumps(s)


@pytest.mark.parametrize("turn", [1, 2])
def test_no_test_leaves_the_lock_open(monkeypatch, turn):
    """make_panel() opens the lock for its program. The second turn must find it closed again (tests/conftest.py)."""
    assert "CME_HOLDOUT" not in holdout.os.environ
    monkeypatch.setattr(holdout, "build_panel", lambda *a, **k: {})
    holdout.make_panel("main")
    assert holdout.os.environ["CME_HOLDOUT"] == "1"


def test_new_strategies_have_a_lock_of_their_own(tmp_path, monkeypatch):
    """All windows of the first contest are open. That opens nothing for the lab, its book and the options, whatever CME_HOLDOUT says; the traders of the contest go on."""
    from src.cme import __main__ as command, alpha_book, alpha_lab, cross_data, option_data, world
    monkeypatch.setattr(holdout, "FOLDER", tmp_path / "holdout")
    monkeypatch.setattr(alpha_book, "OPENED", {})
    monkeypatch.setenv("CME_HOLDOUT", "1")
    ran = []
    monkeypatch.setattr(command.engine, "binary", lambda: "engine")
    monkeypatch.setattr(command.subprocess, "run", lambda a: ran.append(a[1]) or type("done", (), {"returncode": 0}))
    assert holdout.still_locked() == []

    def panel(name, syms, last):
        p = make_panel(n_days=80, per_group=len(syms), groups=1, seed=1)
        p["dates"], p["sym"] = pd.bdate_range(end=last, periods=80), list(syms)
        save_panel(p, tmp_path / name)
        return ["--panel", str(tmp_path / name)]
    contest, cross, both = panel("a", ["ES", "ZN"], "2024-03-28"), panel("b", ["ES", "VX", "_VIX"], "2024-03-28"), panel("c", ["ES", "BUND"], "2024-03-28")
    alone = panel("d", ["DAX", "BUND"], "2024-03-28")
    (tmp_path / "o.txt").write_text("CMECHAIN 1\nSPY\n2 0 1\nclose\n20240327 20240328\n")
    agents = ["--agents", "human_mix,forest"]
    for ok in (contest, alone, panel("e", ["ES", "VX"], "2018-12-31")):
        assert command.main(["league", *ok, *agents]) == 0
    for refused in (["league", *cross, *agents], ["league", *both, *agents], ["league", *contest], ["league", *contest, "--agents", "human_mix,policy"], ["league", *contest, *agents, "--agents", "policy"], ["zoo", *contest]):
        with pytest.raises(SystemExit, match="new strategies may see the days up to 2018-12-31 only"):
            command.main(refused)
    for refuse in (lambda: command.call("options", "--chain", tmp_path / "o"), lambda: alpha_lab.guard("2019-01-02"), lambda: cross_data.build("2024-03-28"), lambda: world.build("both", "2024-03-28"),
                   lambda: option_data.build("SPY", "2024-03-28"), lambda: alpha_lab.prices("2024-03-28"), lambda: alpha_lab.chain("SPY", "2024-03-28")):
        with pytest.raises(PermissionError, match="new strategies"):
            refuse()
    assert len(ran) == 3
    # A test that broke off or was refused opens nothing; one with a result opens its own window, and so does the note in the program.
    for e in ({"event": "prepared"}, {"event": "refused"}, {"event": "started"}, {"event": "finished", "changed_before_2019": ["x"]}):
        holdout._write({"window": "book_main"} | e)
    assert holdout.new_until() == "2018-12-31"
    holdout._write({"window": "book_main", "event": "finished", "verdict": []})
    assert holdout.new_until() == "2024-03-28" and command.call("options", "--chain", tmp_path / "o") == 0
    alpha_lab.guard("2024-03-28")
    (holdout.FOLDER / "log.jsonl").unlink()
    monkeypatch.setattr(alpha_book, "OPENED", {"later": "wrong order"})
    assert holdout.new_until() == "2018-12-31"
    monkeypatch.setattr(alpha_book, "OPENED", {"main": "2027", "later": "2027"})
    assert holdout.new_until() == "2025-09-22"
    with pytest.raises(PermissionError):
        alpha_lab.guard("2026-01-02")
