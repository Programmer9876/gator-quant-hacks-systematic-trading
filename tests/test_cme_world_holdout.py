"""
test_cme_world_holdout.py -- the locked test outside CME (src/cme/world_holdout.py) without opening anything.
Run:  python -m pytest tests/test_cme_world_holdout.py -q
"""
import numpy as np
import pandas as pd
import pytest

from src.cme import holdout, world_holdout as wh


def test_the_champion_is_the_one_of_the_first_test():
    assert all(wh.PLAN[k] == holdout.PLAN[k] for k in ("champion", "council", "traders"))
    assert len(wh.PLAN["markets"]) == 36 and not set(wh.PLAN["markets"]) & set(holdout.PLAN["markets"])
    assert wh.PLAN["window"] == holdout.PLAN["windows"]["main"]


@pytest.mark.parametrize("own, slope", [(0.0, 0.8), (0.0008, 0.8), (0.0008, 0.0)])
def test_the_part_that_the_first_champion_does_not_explain(own, slope):
    """Half of the copied profit comes a day later, as with exchanges that close earlier."""
    rng, days = np.random.default_rng(1), pd.bdate_range("2019-01-01", periods=4000)
    x = pd.Series(rng.normal(0.0005, 0.006, 4000), days)
    y = slope * (0.5 * x + 0.5 * x.shift(1, fill_value=0.0)) + rng.normal(own, 0.004, 4000)
    b = wh.beyond(y, x)
    assert b["slope"] == pytest.approx(slope, abs=0.05) and b["yearly"] == pytest.approx(252 * own, abs=0.04)
    assert (b["t"] > 6) if own else (abs(b["t"]) < 2.5)


def test_two_accounts_side_by_side():
    rng, days = np.random.default_rng(2), pd.bdate_range("2019-01-01", periods=5000)
    x, y = (pd.Series(rng.normal(0.0004, 0.006, 5000), days) for _ in range(2))
    r = wh.side_by_side(y, x)
    assert r["alone"] == pytest.approx(x.mean() / x.std() * 252**0.5, abs=0.01)
    assert r["difference"] == pytest.approx(r["together"] - r["alone"], abs=0.011) and r["lo"] < r["difference"] < r["hi"]
    assert wh.side_by_side(x, x)["hi"] == 0.0


@pytest.mark.parametrize("p, sharpe, word", [(0.04, 0.8, "PASSED"), (0.06, 0.7, "NOT PASSED"), (0.99, -0.8, "NOT PASSED")])
def test_the_verdict_follows_the_plan(p, sharpe, word):
    x = pd.DataFrame([("council_equal", k, v) for k, v in {"sharpe": sharpe, "lo": 0.0, "hi": 1.0, "p_zero": p}.items()], columns=["trader", "test", "value"])
    assert wh.verdict(x).endswith(": " + word)


def test_no_second_look(tmp_path, monkeypatch):
    monkeypatch.setattr(wh, "LOG", tmp_path / "log.jsonl")
    monkeypatch.setattr(wh, "OPENED", "")
    (tmp_path / "log.jsonl").write_text("{}\n")
    with pytest.raises(SystemExit, match="already opened"):
        wh.run()
    (tmp_path / "log.jsonl").unlink()
    monkeypatch.setattr(wh, "OPENED", "yesterday")
    with pytest.raises(SystemExit, match="already opened"):
        wh.run()


def test_uncommitted_code_opens_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(wh, "LOG", tmp_path / "log.jsonl")
    monkeypatch.setattr(wh, "OPENED", "")
    monkeypatch.delenv("CME_ENGINE", raising=False)
    monkeypatch.setattr(holdout, "code_state", lambda: {"commit": "x", "changed": [" M src/cme/world.py"], "code": "y"})
    with pytest.raises(SystemExit, match="commit first"):
        wh.run()
    assert not (tmp_path / "log.jsonl").exists()
