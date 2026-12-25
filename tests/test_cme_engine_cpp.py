"""Runs the engine's own checks (cpp/cme_engine/tests, about 6,000 of them) as part of the Python test suite."""
from __future__ import annotations

import os
import subprocess

import pytest

from src.cme import engine


def test_the_engine_passes_its_own_checks():
    if engine.binary() is None:
        pytest.skip("cme_engine is not built and cannot be built here")
    exe = engine.binary().with_name(engine.binary().name.replace("cme_engine", "cme_tests"))
    if not exe.is_file():
        pytest.skip(f"{exe.name} is not built: bash cpp/cme_engine/build.sh")
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=900)
    assert r.returncode == 0 and " 0 failed" in r.stdout, r.stdout + r.stderr


def test_an_engine_older_than_its_sources_is_refused(tmp_path, monkeypatch):
    monkeypatch.delenv("CME_ENGINE", raising=False)
    monkeypatch.setattr(engine, "HOME", tmp_path)
    source, program = tmp_path / "src" / "a.cpp", tmp_path / "build" / "cme_engine"
    for f, made in ((source, 1000), (program, 2000)):
        f.parent.mkdir()
        f.touch()
        os.utime(f, (made, made))
    assert engine.binary() == program
    os.utime(source, (3000, 3000))
    with pytest.raises(RuntimeError, match="older than its sources, build it again"):
        engine.binary()
    monkeypatch.setenv("CME_ENGINE", str(program))          # named by hand: used as it is
    assert engine.binary() == program


@pytest.fixture
def command(tmp_path, monkeypatch):
    """`python -m src.cme ...` in an empty folder, on a small made-up market of 2010 to 2015."""
    from src.cme import __main__ as program
    from src.cme.data import save_panel
    from src.cme.synthetic import make_panel
    if engine.binary() is None:
        pytest.skip("cme_engine is not built and cannot be built here")
    monkeypatch.setattr(program, "CME_DATA", tmp_path / "data")
    monkeypatch.setattr(program, "OUT", tmp_path / "results" / "cme")          # does not exist yet
    save_panel(make_panel(n_days=1500, per_group=2, groups=3, seed=3, trend=1.0, start="2010-01-04"), tmp_path / "data" / "panel_dev")
    return lambda line: program.main(line.split())


WHO = "--agents human_mix,human_trend,human_long"


def test_the_later_half_does_not_begin_before_the_test(command, capfd):
    assert command(f"league {WHO} --from 20140101 --split 20130101") == 0
    row = next(x for x in capfd.readouterr().out.splitlines() if x.startswith("human_trend")).split("|")
    assert row[1].split()[1] == "nan" and row[2].split()[1:] == row[3].split()[:2]          # net Sharpe and t: after = all


def test_the_stress_test_judges_the_same_days_as_the_duels(command, capfd, tmp_path):
    assert command(f"league {WHO}") == 0
    capfd.readouterr()
    assert command(f"arena {WHO} --from 20120101 --reps 200") == 0
    out = capfd.readouterr().out
    first, last = out.index("human_trend "), out.index("human_trend ", out.index("p(better than luck)"))
    assert out[first:].split("|")[3].split()[0] == out[last:].split()[1]                    # one Sharpe ratio in both tables
    assert "chosen on the years up to 2012" in out and "--eval 20130101" in out and "is newer than" not in out and "above only" not in out
    os.utime(tmp_path / "results" / "cme" / "league_human_long.forecast", (1, 1))
    assert command(f"arena {WHO} --from 20120101 --reps 200 --cost 3") == 0
    out = capfd.readouterr().out
    assert "newer than the forecasts of human_long." in out and "--cost counted above only" in out
    assert command(f"arena {WHO} --out {tmp_path / 'x'}") == 2 and "call the engine itself" in capfd.readouterr().err


def test_a_quick_run_never_replaces_a_full_one(command, capfd):
    assert command(f"league {WHO}") == 0 and command("league --agents human_trend --quick") == 0
    assert command(f"arena {WHO} --reps 200") == 1
    assert "not trained alike: human_mix (seed 1, every 1, from 1990), human_trend (seed 1, every 1, from 1990, quick)" in capfd.readouterr().err
    assert command(f"league {WHO} --quick") == 0 and command(f"arena {WHO} --reps 200") == 0
    assert "quick training runs, for tests only" in capfd.readouterr().out


def test_the_look_ahead_test_needs_days_after_its_date(command, capfd):
    assert command("league --agents human_trend --canary 20141231") == 0 and "canary human_trend      ok" in capfd.readouterr().out
    for day in ("20991231", "20151002"):                      # after the data; their last day
        assert command(f"league --agents human_trend --canary {day}") == 1
        out = capfd.readouterr()
        assert "LOOK-AHEAD" not in out.out and "--canary" in out.err


def test_a_council_without_members_is_refused(command, capfd):
    assert command(f"league {WHO}") == 0
    assert command(f"arena {WHO} --reps 200 --council ,") == 1 and "--council" in capfd.readouterr().err
