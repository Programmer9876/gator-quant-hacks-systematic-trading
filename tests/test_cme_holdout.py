"""
test_cme_holdout.py -- the lock on the holdout years (src/cme/holdout.py), tried on made-up prices.

What must hold: one look per window, a trace of every attempt that is written before the first number exists, no run with
uncommitted code, and no result when the past changes as soon as later years are added.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from src.cme import engine, holdout
from src.cme.data import save_panel
from src.cme.paper import cut
from src.cme.synthetic import make_panel

pytestmark = pytest.mark.skipif(engine.binary() is None, reason="cme_engine is not built and cannot be built here")

CLEAN = {"commit": "c0", "changed": [], "code": "f0"}


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """A small market from 2012 to 2020 in place of the real data."""
    p = make_panel(n_days=2250, per_group=3, groups=3, seed=4, trend=1.0, start="2012-01-02")
    dev = cut(p, int(np.flatnonzero(p["dates"] <= holdout.DEV_END)[-1]))
    assert p["dates"][-1].year == 2020
    save_panel(dev, tmp_path / "panel_dev")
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
    assert "PASSED" in r["verdict"][0] and "difference" in r["verdict"][2]
    assert r["champion_with_crypto"] == pytest.approx(r["table"]["council_equal"]["sharpe"], abs=1e-3)      # the same panel here
    assert set(r["table"]) == {"human_long", "human_trend", "human_mix", "council_equal", "council_merit"}
    # The Sharpe ratio in the table is the plain one of the daily returns inside the window.
    x = engine.read_series(tmp_path / "holdout" / "main" / "x_arena_net.csv").loc["2019-01-01":, "human_mix"]
    assert r["table"]["human_mix"]["sharpe"] == pytest.approx(x.mean() / x.std() * 252 ** 0.5, abs=1e-3)
    with pytest.raises(SystemExit, match="already opened"):
        holdout.run("main")
    assert len(holdout.log()) == 2
    holdout.run("main", again="test of the log")
    assert [e.get("again") for e in holdout.log() if e["event"] == "started"] == [None, "test of the log"]
    # `show` puts the first look at every window together: here that is the window "main" alone
    y = engine.read_series(tmp_path / "holdout" / "main" / "x_arena_net.csv").loc["2019-01-01":, "council_equal"]
    assert f"all {len(y)} locked days" in holdout.together() and f"net Sharpe {y.mean() / y.std() * 252 ** 0.5:.2f}" in holdout.together()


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


def test_the_plan_is_consistent():
    p = holdout.PLAN
    assert set(p["council"]) < set(p["traders"]) and p["traders"][0] == "human_mix" and len(set(p["traders"])) == len(p["traders"])
    assert set(p["yahoo_markets"]) < set(p["markets"]) and "BTC" not in p["markets"]


def test_the_short_windows_decide_nothing(lab, monkeypatch):
    monkeypatch.setitem(holdout.PLAN["windows"], "newer", ("2019-07-01", None))      # the made-up prices end in 2020
    assert "too short to decide" in holdout.run("newer")["verdict"][0]


def test_a_crash_still_counts_as_a_look(lab, monkeypatch):
    def broken(window, contracts=None):
        raise RuntimeError("disk full")
    monkeypatch.setattr(holdout, "make_panel", broken)
    with pytest.raises(RuntimeError, match="disk full"):
        holdout.run("main")
    assert [e["event"] for e in holdout.log()] == ["started"]
    with pytest.raises(SystemExit, match="already opened"):
        holdout.run("main")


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


def test_code_state_sees_this_repository():
    s = holdout.code_state()
    assert len(s["commit"]) == 40 and len(s["code"]) == 16
    json.dumps(s)
