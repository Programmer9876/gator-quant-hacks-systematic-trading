"""Runs the engine's own checks (cpp/cme_engine/tests, about 80,000 of them) as part of the Python test suite."""
from __future__ import annotations

import os
import shutil
import signal
import subprocess

import numpy as np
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


def test_the_program_is_built_from_the_sources_of_today(tmp_path, monkeypatch):
    """The real build.sh in a tiny project: code of a deleted or renamed file is gone."""
    if not shutil.which("g++") or not shutil.which("bash"):
        pytest.skip("no compiler here")
    monkeypatch.delenv("CME_ENGINE", raising=False)
    shutil.copy(engine.HOME / "build.sh", tmp_path)
    monkeypatch.setattr(engine, "HOME", tmp_path)
    for f, text in {"src/main.cpp": "int f(); int main() { return f(); }", "src/a.cpp": "int f() { return 1; }", "src/c.cpp": "int c() { return 0; }", "tests/test_a.cpp": "int f(); int main() { return f(); }"}.items():
        (tmp_path / f).parent.mkdir(exist_ok=True)
        (tmp_path / f).write_text(text)

    def answer():
        engine.build_engine()
        return subprocess.run([str(engine.binary())]).returncode
    assert answer() == 1
    (tmp_path / "src" / "a.cpp").rename(tmp_path / "src" / "b.cpp")
    (tmp_path / "src" / "b.cpp").write_text("int f() { return 2; }")
    assert answer() == 2
    (tmp_path / "src" / "b.cpp").unlink()
    with pytest.raises(RuntimeError, match="undefined reference"):
        engine.build_engine()


def test_printed_results_that_get_lost_are_an_error(tmp_path):
    """Tables, orders and the verdict of a look-ahead test sent to a full disk: the program must not end with success."""
    if not os.path.exists("/dev/full"):
        pytest.skip("no /dev/full here")
    stem = small_market(tmp_path)
    for words in (("info",), ("canary", "--rules", "long_only", "--cuts", "1", "--own-cuts", "0")):
        with open("/dev/full", "w") as full:
            done = subprocess.run([str(engine.binary()), words[0], "--panel", str(stem), *words[1:]], stdout=full, stderr=subprocess.PIPE, text=True)
        assert done.returncode == 1 and "cannot write" in done.stderr


def test_stress_refuses_periods_of_no_years(tmp_path):
    for words in (("--years", 0), ("--years", -2), ("--reps", 0)):
        done = call("stress", "--panel", small_market(tmp_path), *words)
        assert done.returncode == 1 and "must be at least 1" in done.stderr


def small_chain(folder):
    """A made-up fund that stays at 100, with one call and one put on it."""
    from src.cme import option_data
    from tests.test_option_reference import flat
    option_data.save(flat([(19, "C", 100, 2.0, 2.1), (19, "P", 100, 2.0, 2.1)], 25), folder / "c")
    return folder / "c"


def small_market(folder, **changes):
    """A made-up panel of eight markets, or with other tables."""
    from src.cme.data import save_panel
    from src.cme.synthetic import make_panel
    save_panel(make_panel(n_days=700, per_group=4, groups=2, seed=3, start="2010-01-04") | changes, folder / "m")
    return folder / "m"


def call(*words):
    if engine.binary() is None:
        pytest.skip("cme_engine is not built and cannot be built here")
    return subprocess.run([str(engine.binary()), *map(str, words)], capture_output=True, text=True, timeout=120)


def test_a_year_is_no_date(tmp_path):
    """--from 2013 was read as a day before all data: the run silently began at the first row, and league --canary 2012 compared one row."""
    stem, x = small_market(tmp_path), tmp_path / "x"
    engine.write_table(x, np.ones((700, 8)))
    words = {"rules": ("--rules", "long_only"), "dump": ("--what", "long_only", "--out", tmp_path / "o"), "sim": ("--forecast", x), "league": ("--agents", "human_mix"),
             "arena": ("--agents", "a,b"), "stress": ("--agents", "a"), "orders": (), "genes": (), "options": ("--what", "signals")}
    for command, dates in (("rules", "from split"), ("dump", "from"), ("sim", "from"), ("league", "from split canary"), ("arena", "from split eval"), ("stress", "from eval"),
                           ("orders", "from"), ("genes", "from"), ("options", "from to")):
        for name in dates.split():
            panel = ("--chain", small_chain(tmp_path)) if command == "options" else ("--panel", stem)
            for day in (2012, 0, 20120230, 201201011):
                done = call(command, *panel, *words[command], f"--{name}", day)
                assert done.returncode == 1 and f"not a date (yyyymmdd): --{name} {day}" in done.stderr, (command, name, day, done.stderr)
    assert "not a date" in call("options", "--chain", small_chain(tmp_path), "--split", 2018).stderr
    for name in ("from", "split", "canary"):
        assert f"not a date (yyyymmdd): --{name} 2012" in call("optleague", "--chains", "none", f"--{name}", 2012).stderr
    assert call("sim", "--panel", stem, "--forecast", x, "--from", 20120102).returncode == 0
    for command in ("league", "orders"):
        assert "not a year: --first-year 20120101" in call(command, "--panel", stem, "--first-year", 20120101).stderr


def test_an_option_without_its_value_is_an_error(tmp_path):
    """--vol alone meant a risk target of 100% a year, --out alone a file named 1; an empty number meant the usual one."""
    stem = small_market(tmp_path)
    for bare in ("--vol", "--split", "--rules", "--out"):
        done = call("rules", "--panel", stem, bare, "--whole")
        assert done.returncode == 1 and f"{bare} needs a value" in done.stderr, bare
    for text in ("", "much", "nan", "0.1x"):
        done = call("rules", "--panel", stem, "--vol", text)
        assert done.returncode == 1 and f"not a number: --vol {text}" in done.stderr, text


def test_a_look_ahead_test_that_compares_nothing_is_an_error(tmp_path):
    stem = small_market(tmp_path)
    for cuts in ((0, 0), (-1, 3), (3, -1)):
        done = call("canary", "--panel", stem, "--rules", "long_only", "--cuts", cuts[0], "--own-cuts", cuts[1])
        assert done.returncode == 1 and "compares nothing" in done.stderr
    still = small_market(tmp_path / "still", ok=np.zeros((700, 8)), chg=np.zeros((700, 8)), roll=np.zeros((700, 8)))          # no market is ever live: nothing changes
    done = call("canary", "--panel", still, "--rules", "long_only", "--cuts", 0, "--own-cuts", 3)
    assert done.returncode == 1 and "compares nothing" in done.stderr
    done = call("options", "--chain", small_chain(tmp_path), "--what", "canary", "--cuts", 0)
    assert done.returncode == 1 and "compares nothing" in done.stderr


def test_settings_that_do_nothing_for_positions_are_refused(tmp_path):
    """A table of positions is not sized with correlations and its no-trade zone does not grow with costs: the two were ignored in silence."""
    stem, x = small_market(tmp_path), tmp_path / "x"
    engine.write_table(x, np.ones((700, 8)))
    words = ("sim", "--panel", stem, "--forecast", x, "--direct")
    for setting in (("--own", 0.5), ("--cost-buffer",), ("--rescale",)):
        done = call(*words, *setting)
        assert done.returncode == 1 and setting[0] in done.stderr and "--direct" in done.stderr, setting
    assert call(*words, "--own", 0, "--cost-buffer", 0, "--buffer", 0.2).returncode == 0


@pytest.mark.parametrize("what", [("rules", "--from", 20100104, "--split", 20110103), ("canary", "--cuts", 1, "--own-cuts", 0)])
def test_correlations_that_do_not_fit_together_are_an_error_and_no_crash(what, tmp_path):
    """Three markets quoted in pairs only: A moves with B, B with C, but A against C. No such correlation matrix exists."""
    from src.cme.synthetic import make_panel
    p = make_panel(n_days=1100, per_group=3, groups=1, seed=3, start="2010-01-04")
    r, T = np.random.default_rng(1), 1100
    x, pair = r.standard_normal(T), np.arange(T) % 3
    chg = np.zeros((T, 3))
    for k, (a, b, sign) in enumerate(((0, 1, 1), (1, 2, 1), (0, 2, -1))):
        chg[pair == k, a], chg[pair == k, b] = x[pair == k], sign * x[pair == k]
    ok = (chg != 0).astype(float)
    ok[0], chg[0] = 1, 0
    stem = small_market(tmp_path, **{k: p[k] for k in ("sym", "cls", "dates")}, chg=chg, ok=ok, price=100 + np.cumsum(chg, 0), carry=chg * 0, roll=chg * 0,
                        mult=np.full(3, 1000.0), tick=np.full(3, 0.01), fee=np.full(3, 1.0), hs=np.full(3, 0.001))
    done = call(what[0], "--panel", stem, "--rules", "long_only,ewmac_16", "--own", 0.01, *what[1:])
    assert done.returncode == 1 and "larger --own" in done.stderr, done.stderr


def test_enormous_positions_from_a_small_own_give_a_warning(tmp_path, capfd):
    """Near twins, one bought and one sold: the less --own holds back, the larger both positions. The numbers stay as they are, but not without a word."""
    r = np.random.default_rng(2)
    move = r.standard_normal((700, 1)) + 0.02 * r.standard_normal((700, 2))
    stem = small_market(tmp_path, sym=["A", "B"], cls=["X", "X"], chg=move, price=100 + np.cumsum(move, 0) * 0.1, ok=np.ones((700, 2)), carry=move * 0, roll=move * 0,
                        mult=np.full(2, 1000.0), tick=np.full(2, 0.01), fee=np.full(2, 1.0), hs=np.full(2, 0.001))
    engine.write_table(tmp_path / "x", np.tile([10.0, -10.0], (700, 1)))
    printed = {}
    for own in (0, 0.01, 0.5):
        printed[own] = engine.run("sim", panel=stem, forecast=tmp_path / "x", own=own)
        said = capfd.readouterr().err
        assert ("warning: --own 0.01 is too small" in said and "times the capital" in said) == (own == 0.01), (own, said)
    assert all("net Sharpe" in x and "warning" not in x for x in printed.values())
    assert "warning" not in call("rules", "--panel", stem, "--rules", "long_only", "--own", 0.01).stderr


def test_a_positions_file_that_cannot_be_read_gives_no_orders(tmp_path):
    from src.cme.data import load_panel
    stem, out, f = small_market(tmp_path), tmp_path / "next.csv", tmp_path / "positions.csv"
    a, b = load_panel(stem)["sym"][:2]

    def orders(text):
        f.write_text(text)
        out.unlink(missing_ok=True)
        return call("orders", "--panel", stem, "--trader", "long_only", "--from", 20100104, "--positions", f, "--out", out)
    for good in (f"sym,contracts\n{a},7\n{b},-2.5\n", f"{a},7\r\n\r\n{b},-2.5"):
        done = orders(good)
        assert done.returncode == 0, done.stderr
        rows = [x.split(",") for x in out.read_text().splitlines()[1:3]]
        assert [float(x[7]) for x in rows] == [7, -2.5]
    for bad in (f"{a},", f"{a},nan", f"{a},seven", f"{a};7", f"{a},1,000", f"{a},7\n{a},8"):
        done = orders(f"sym,contracts\n{bad}\n")
        assert done.returncode == 1 and not out.exists(), bad
        done = orders(f"{bad}\n{b},2\n")                         # no header: the first line is a position, too
        assert done.returncode == 1 and not out.exists(), bad
    for bad in (f" {a};7", f'"{a}";7', f"{a}:7", f"{a.lower()};7", f"\ufeff{a};7", f"7,{a}", "no_market;7"):      # a position in another spelling
        assert orders(f"{bad}\n{b},2\n").returncode == 1 and not out.exists(), bad


def test_nobody_and_the_same_trader_twice_are_refused(tmp_path):
    """An empty council holds nothing: `orders` sold the whole account without a word. A trader named twice had two votes."""
    stem, x, f = small_market(tmp_path), tmp_path / "x", tmp_path / "positions.csv"
    f.write_text("sym,contracts\nS00,7\n")
    one = ("--panel", stem, "--from", 20100104)
    for names in (",", "", "human_mix,human_mix", "human_mix,human_trend,human_mix"):
        assert call("orders", *one, "--trader", names, "--positions", f).returncode == 1, names
        assert call("league", *one, "--agents", names).returncode == 1, names
    assert call("league", *one, "--agents", "human_mix,human_trend", "--out", x).returncode == 0
    files = (*one, "--forecasts", x, "--reps", 20)
    assert call("arena", *files, "--agents", "human_mix,human_trend").returncode == 0
    done = call("arena", *files, "--agents", "human_mix,human_mix,human_trend", "--council", "human_trend")
    assert done.returncode == 1 and "twice" in done.stderr


def test_the_arena_does_not_overwrite_a_council_that_it_was_given(tmp_path):
    """A council of an earlier run named as a trader: the new council got the same file and the same column name, and the old forecast was lost."""
    stem, x = small_market(tmp_path), tmp_path / "x"
    one, files = ("--panel", stem, "--from", 20100104), ("--forecasts", x, "--out", x, "--reps", 20)
    assert call("league", *one, "--agents", "human_mix,human_trend,human_long", "--out", x).returncode == 0
    assert call("arena", *one, *files, "--agents", "human_mix,human_trend").returncode == 0
    old = (tmp_path / "x_council_equal.forecast").read_bytes()
    done = call("arena", *one, *files, "--agents", "human_mix,human_long,council_equal", "--council", "human_mix,human_long")
    assert done.returncode == 1 and "council_equal" in done.stderr and (tmp_path / "x_council_equal.forecast").read_bytes() == old
    assert call("stress", *one, "--forecasts", x, "--agents", "human_mix,council_equal", "--reps", 20).returncode == 0


def test_a_contest_without_random_repeats_is_refused(tmp_path):
    """With --reps below 10 the arena printed nan as the chance of luck, and all title fights were lost because the error of every lead was 0."""
    stem, x = small_market(tmp_path), tmp_path / "x"
    who = ("--panel", stem, "--from", 20100104, "--agents", "human_mix,human_trend")
    assert call("league", *who, "--out", x).returncode == 0
    for command in ("arena", "stress"):
        for reps, code in ((9, 1), (0, 1), (-5, 1), (10, 0)):
            assert call(command, *who, "--forecasts", x, "--reps", reps).returncode == code, (command, reps)


def test_a_run_that_fails_leaves_the_old_result_alone(tmp_path):
    """The disk is full in the middle of a file (played by a limit on the size of a file): the name holds the last complete result, never half of a new one."""
    resource = pytest.importorskip("resource")
    stem, x = small_market(tmp_path), tmp_path / "x"
    engine.write_table(x, np.ones((700, 8)))
    words = [str(engine.binary()), "sim", "--panel", str(stem), "--forecast", str(x), "--from", "20120102", "--out", str(tmp_path / "r")]
    assert subprocess.run(words, capture_output=True).returncode == 0
    old, files = (tmp_path / "r.csv").read_bytes(), sorted(tmp_path.iterdir())

    def small_disk():
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        resource.setrlimit(resource.RLIMIT_FSIZE, (len(old) // 2, len(old) // 2))
    done = subprocess.run([*words, "--cost", "3"], capture_output=True, text=True, preexec_fn=small_disk)
    assert done.returncode == 1 and "cannot write" in done.stderr
    assert (tmp_path / "r.csv").read_bytes() == old and sorted(tmp_path.iterdir()) == files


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


def test_a_canary_needs_days_to_compare_and_days_to_spoil(command, capfd):
    """Behind the last day it read past the end of the tables; before the first forecast it said "ok" about nothing."""
    assert command("league --agents human_mix,human_trend --from 20120101 --canary 20140102") == 0
    assert capfd.readouterr().out.count(" ok\n") == 2
    for day in ("20990101", "20100201"):
        assert command(f"league {WHO} --from 20120101 --canary {day}") != 0
        assert "--canary must be" in capfd.readouterr().err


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


def test_a_forecast_beyond_the_scale_never_meets_the_others(command, capfd, tmp_path):
    """Councils average the opinions: a file from elsewhere with numbers a million times larger decided alone. Those of the league end at 20."""
    f = tmp_path / "results" / "cme" / "league_human_trend.forecast"
    assert command(f"league {WHO}") == 0
    old = f.read_bytes()
    x = engine.read_table(f)
    for by, code in ((1.0, 0), (1.001, 1), (1e6, 1)):
        engine.write_table(f, x * by)
        f.write_bytes(f.read_bytes() + old[8 + 8 * x.size:])                # its fingerprint and its training
        assert command(f"arena {WHO} --reps 200") == code
        assert ("league_human_trend.forecast holds numbers beyond" in capfd.readouterr().err) == bool(code)


def test_a_late_starter_and_a_trader_without_trades_give_a_warning(command, capfd, tmp_path):
    """Months in which a trader sleeps are games in the Elo, and a trader that never trades has a Sharpe ratio of 0.00: neither may pass without a word."""
    from src.cme.data import load_panel, save_panel
    f = tmp_path / "results" / "cme" / "league_human_trend.forecast"
    assert command(f"league {WHO}") == 0 and command(f"arena {WHO} --from 20120101 --reps 200") == 0
    assert "warning" not in capfd.readouterr().err
    x, old = engine.read_table(f).copy(), f.read_bytes()
    x[:1100] = np.nan                                                       # an opinion from March 2014 on
    engine.write_table(f, x)
    f.write_bytes(f.read_bytes() + old[8 + 8 * x.size:])
    assert command(f"arena {WHO} --from 20120101 --reps 200") == 0
    assert "warning: human_trend earns nothing before 2014" in capfd.readouterr().err
    stem = tmp_path / "data" / "panel_dev"
    p = load_panel(stem)
    save_panel(p | {"fee": p["fee"] * 1e9}, stem)                           # so dear that no market is ever live
    assert command(f"league {WHO}") == 0
    assert "warning: human_trend never traded" in capfd.readouterr().err


def test_a_council_without_members_is_refused(command, capfd):
    assert command(f"league {WHO}") == 0
    assert command(f"arena {WHO} --reps 200 --council ,") == 1 and "--council" in capfd.readouterr().err
