"""
Regression tests for the repaired mistakes of the sandbox studies (sandbox/ without sandbox/mft/).
The ids (SBX-1 ...) are those of the sandbox audit.

Every test builds its own small synthetic input. Nothing reads the licensed data, nothing goes online (databento is never imported), and no
holdout script runs inside the repository: those tests work on a copy of the scripts in tmp_path with a made-up PREREG.md.

Run:  python -m pytest tests/test_repair_sandbox.py -q
"""
import ast
import hashlib
import importlib
import re
import runpy
import shutil
import subprocess
import sys
import threading
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binomtest

from src.lib import calendar as cal

ROOT = Path(__file__).resolve().parents[1]
SANDBOX = ROOT / "sandbox"
NAMES = ("common", "weekly", "runner", "model", "signals", "build_macro", "rule_x", "run_rule_x", "build_lists", "combine_venues",
         "make_seconds_bars", "pull_ohlcv1s")                    # the scripts import each other by these bare names
WINDOW = ("2020-03-01", "2021-11-30")                            # the skipped COVID window of the weekly study
PUBLIC_DATA, LIVE_FEED = "tradable with the public data", "needs a live feed, not tradable with the public data"


@pytest.fixture
def load(monkeypatch):
    """load("weekly_jets/weekly.py") imports a script the way the scripts import each other. Afterwards sys.path, sys.modules and
    RUN_HOLDOUT (some of the scripts set it) are as before."""
    monkeypatch.setenv("RUN_HOLDOUT", "0")
    path, mods = list(sys.path), {n: sys.modules.pop(n) for n in NAMES if n in sys.modules}

    def _load(rel, root=SANDBOX):
        sys.path.insert(0, str((root / rel).parent))
        return importlib.import_module(Path(rel).stem)

    yield _load
    sys.path[:] = path
    for n in NAMES:
        sys.modules.pop(n, None)
    sys.modules.update(mods)


@pytest.fixture
def clone(tmp_path):
    """The scripts of the studies in a folder of their own: no data, no results, no PREREG.md."""
    for f in SANDBOX.rglob("*.py"):
        rel = f.relative_to(SANDBOX)
        if rel.parts[0] != "mft":
            (tmp_path / "sandbox" / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, tmp_path / "sandbox" / rel)
    return tmp_path / "sandbox"


def _register(sandbox):
    """A made-up PREREG.md: the three rules and the hash of every script as it is now."""
    lines = [f"{f.relative_to(sandbox).as_posix()} sha256={hashlib.sha256(f.read_bytes()).hexdigest()}" for f in sorted(sandbox.rglob("*.py"))]
    (sandbox / "PREREG.md").write_text("\n".join(["## IDEA 1", "## IDEA 2", "## IDEA 3", *lines]) + "\n", encoding="utf-8")


def _ns(when):
    """New York wall-clock time -> int64 nanoseconds UTC."""
    return int(pd.Timestamp(when, tz="America/New_York").as_unit("ns").value)


# ============================================================================ SBX-13: every script finds its own checkout
STARTERS = ["build_reports.py", "common.py", "weekly_jets/dev.py", "weekly_jets/holdout.py", "weekly_jets/runner.py", "weekly_jets/weekly.py",
            "no_jets_model/dev.py", "no_jets_model/holdout.py", "no_jets_model/model.py", "no_jets_model/runner.py",
            "macro_sweep/build_macro.py", "macro_sweep/rule_eval.py", "macro_sweep/signals.py", "macro_sweep/sweep.py",
            "exec_redo/build_lists.py", "exec_redo/run_rule_x.py", "exec_redo/seconds/combine_venues.py",
            "exec_redo/seconds/make_seconds_bars.py", "exec_redo/seconds/pull_ohlcv1s.py", "exec_redo/seconds/validate_pull.py"]


@pytest.mark.parametrize("rel", STARTERS)
def test_script_finds_its_own_checkout(rel, monkeypatch):
    """SBX-13: the first import line points to the folder of this checkout, not to one computer's folder."""
    text = (SANDBOX / rel).read_text(encoding="utf-8")
    assert "C:/Users" not in text
    setup, module = re.search(r"^(import sys.*); import (common|src)  # noqa", text, re.M).groups()
    monkeypatch.setattr(sys, "path", [])
    exec(setup, {"__file__": str(SANDBOX / rel)})
    folder = Path(sys.path[0])
    assert folder == {"common": SANDBOX, "src": ROOT}[module]
    assert (folder / "common.py").exists() or (folder / "src" / "__init__.py").exists()


def test_second_checkout_is_judged_by_its_own_files(clone, tmp_path):
    """SBX-13 and SBX-3: a script started in another checkout uses the files there, so a rule changed there is refused."""
    shutil.copytree(ROOT / "src", tmp_path / "src", ignore=shutil.ignore_patterns("__pycache__"))
    _register(clone)
    weekly = clone / "weekly_jets" / "weekly.py"
    weekly.write_text(weekly.read_text(encoding="utf-8").replace("\nHOLD = 5\n", "\nHOLD = 3\n"), encoding="utf-8")
    (tmp_path / "elsewhere").mkdir()
    run = subprocess.run([sys.executable, str(clone / "weekly_jets" / "holdout.py")], cwd=tmp_path / "elsewhere", capture_output=True, text=True)
    assert run.returncode != 0
    assert "weekly_jets/weekly.py changed after it was pre-registered" in run.stderr, run.stderr[-600:]
    assert not list(clone.rglob("*.csv"))


def test_a_refused_holdout_prints_the_lines_to_register(load, clone):
    """SBX-3: after a repair the refusal names the changed files only and gives their new lines for PREREG.md."""
    _register(clone)
    common = load("common.py", clone)
    weekly = clone / "weekly_jets" / "weekly.py"
    weekly.write_text(weekly.read_text(encoding="utf-8") + "\n# repaired\n", encoding="utf-8")
    study = ("## IDEA 3", ["common.py", "weekly_jets/weekly.py"], "weekly_jets/summary_holdout.csv")
    with pytest.raises(SystemExit) as refusal:
        common.require_prereg(*study)
    first, _, line = str(refusal.value).splitlines()
    assert first.startswith("weekly_jets/weekly.py changed after it was pre-registered")
    with open(clone / "PREREG.md", "a", encoding="utf-8") as f:
        f.write(line + "\n")
    common.require_prereg(*study)


# ============================================================================ SBX-3: a holdout is run once
def _fake_studies(load, clone, script, looks):
    """Small random inputs instead of the licensed data; `looks` notes every time the script asks for prices."""
    rng = np.random.default_rng(1)
    common = load("common.py", clone)
    if script.startswith("no_jets_model"):
        model, runner = load("no_jets_model/model.py", clone), load("no_jets_model/runner.py", clone)
        months = pd.period_range("2015-01", "2026-08", freq="M")
        cols = ["months_eval", "months_traded", "sharpe_ann", "sharpe_gross", "t_trade_months", "mean_month", "hit_rate", "max_dd",
                "perm_p_gross_onesided", "share_short", "t_paired_vs_intercept_only"]
        model.build_tables = lambda end: (looks.append(end), (pd.DataFrame({"f": 1.0}, index=months), pd.Series(0.0, index=months), ["f"]))[1]
        runner.run_all = lambda X, y, m: (pd.DataFrame(rng.normal(size=(1, 11)), columns=cols), pd.DataFrame({"n": [len(m)]}), pd.Series([1.0]))
        return
    wk, close, opn = _weekly_inputs()
    common.load_ohlc = lambda end: (looks.append(end), (close, opn))[1]
    if script.startswith("weekly_jets"):
        weekly, runner = load("weekly_jets/weekly.py", clone), load("weekly_jets/runner.py", clone)
        weekly.weekly_excess = lambda end: wk
        runner.variant_list = lambda first=runner.variant_list()[0]: [first]
    else:
        signals = load("macro_sweep/signals.py", clone)
        signals.load_signals = lambda end: ({}, {}, {})
        signals.asof_table = lambda sig, dec, last, names: pd.DataFrame(rng.normal(size=(len(dec), len(names))), index=dec, columns=names)


@pytest.mark.parametrize("script, result", [("weekly_jets/holdout.py", "weekly_jets/summary_holdout.csv"),
                                            ("no_jets_model/holdout.py", "no_jets_model/summary_holdout.csv"),
                                            ("macro_sweep/rule_eval.py", "macro_sweep/rule_eval_holdout.csv")])
def test_holdout_script_runs_only_once(load, clone, monkeypatch, script, result):
    """SBX-3: a second run stops before it looks at a price and leaves the recorded result alone."""
    _register(clone)
    looks = []
    _fake_studies(load, clone, script, looks)
    monkeypatch.setattr(sys, "argv", [script, "holdout"])
    runpy.run_path(str(clone / script), run_name="__main__")
    recorded = (clone / result).read_bytes()
    assert len(looks) == 1
    with pytest.raises(SystemExit, match="already run once"):
        runpy.run_path(str(clone / script), run_name="__main__")
    assert len(looks) == 1 and (clone / result).read_bytes() == recorded
    # the way to repeat it on purpose: the old result is kept under another name
    (clone / result).rename(clone / f"{result}.before_fix")
    runpy.run_path(str(clone / script), run_name="__main__")
    assert (clone / result).exists() and (clone / f"{result}.before_fix").read_bytes() == recorded


# ============================================================================ the weekly jets study
def _weekly_inputs():
    """(weeks with their excess growth, adjusted closes, adjusted opens), 2015 to September 2026, all random."""
    rng = np.random.default_rng(3)
    sundays = pd.date_range("2015-01-04", "2026-09-27", freq="W-SUN")
    days = cal.trading_days("2015-01-02", "2026-09-30")
    close = pd.DataFrame(50 * np.exp(rng.normal(0, 0.01, (len(days), 4)).cumsum(axis=0)), index=days, columns=["MGM", "WYNN", "RRR", "BYD"])
    return pd.DataFrame({"excess": rng.normal(0, 5, len(sundays))}, index=sundays), close, close.shift(1).fillna(50.0)


@pytest.fixture
def released(monkeypatch, tmp_path):
    """Month -> session on which the later of its two FAA reports is out, from the project's own release calendar."""
    s0e = importlib.import_module("src.step0e_release_dates")
    monkeypatch.setattr(s0e, "DATA", tmp_path)
    months = pd.period_range(s0e.FIRST_DATA_MONTH, s0e.LAST_DATA_MONTH, freq="M").astype(str)
    ngcb = pd.DataFrame({"data_month": months, "release_date": "2026-12-01", "flagged": 0})       # not used here
    c = s0e.build_release_calendar(ngcb, cal.trading_days("2015-01-01", "2026-12-31")).set_index("data_month")
    return c[["opsnet_public", "tfmsc_conservative_public"]].apply(pd.to_datetime).max(axis=1)


def test_weekly_headline_waits_for_both_faa_releases(load, released):
    """SBX-1: the headline (the first variant) enters at the first open after BOTH reports of the week's month are out, and of the weeks
    that come out together only the newest one is traded."""
    runner = load("weekly_jets/runner.py")
    weekly = sys.modules["weekly"]
    wk, close, _ = _weekly_inputs()
    timing, skip, sizing, _ = runner.variant_list()[0]
    tr = weekly.make_trades(wk, close.index, *runner.SKIPS[skip], timing, sizing)
    tr = tr[tr["entry_idx"] < len(close)]
    out = tr["week"].dt.strftime("%Y-%m").map(released).to_numpy()
    early = int((close.index[tr["entry_idx"]] <= out).sum())
    assert early == 0, f"{early} of {len(tr)} trades of the headline enter before the data they use are public"
    assert (close.index[tr["entry_idx"] - 1] <= out).all()                                        # and not a session too late
    usable = wk.index[weekly.MIN_HIST:]                                                           # the weeks that have a z
    usable = usable[(usable < WINDOW[0]) | (usable > WINDOW[1])].to_series()
    newest = usable.groupby(usable.dt.strftime("%Y-%m")).max()
    assert tr["week"].tolist() == newest[newest.index.map(released) < close.index[-1]].tolist()


def _run_weekly(load, monkeypatch, tmp_path, timings=None):
    """Real run_variants of the 40 bp variants with the 2020-03..2021-11 skip: (summary, {timing: trades file})."""
    runner = load("weekly_jets/runner.py")
    wanted = [v for v in runner.variant_list() if v[1:] == ("skip_2020-03_2021-11", "z", 40.0) and (timings is None or v[0] in timings)]
    monkeypatch.setattr(runner, "variant_list", lambda: wanted)
    summ = runner.run_variants(*_weekly_inputs(), save_prefix=str(tmp_path / "trades"))
    files = {v[0]: pd.read_csv(tmp_path / f"trades_{'_'.join(map(str, v[:3]))}_40bp.csv", parse_dates=["week", "entry", "exit"]) for v in wanted}
    return summ, files


def test_weekly_table_says_which_timing_can_be_traded(load, monkeypatch, tmp_path, released):
    """SBX-1: only a variant without a single early entry is called tradable; the two registered timings stay, with the warning."""
    summ, files = _run_weekly(load, monkeypatch, tmp_path)
    assert list(files) == ["official", "live", "cons30"]
    for (name, data), (timing, f) in zip(summ["data"].items(), files.items()):
        early = f["entry"] <= f["week"].dt.strftime("%Y-%m").map(released)
        assert name.startswith(timing) and data == (LIVE_FEED if early.any() else PUBLIC_DATA), name
    assert summ["data"].tolist() == [PUBLIC_DATA, LIVE_FEED, LIVE_FEED]


def test_weekly_trade_held_in_the_covid_window_is_not_made(load, monkeypatch, tmp_path):
    """SBX-2: the skip counts for the days a trade is held, not only for the week of its signal. The row stays in the trades file, marked,
    because src/mft/events.py takes its weekly signals (week, weight, entry, exit) from there."""
    summ, files = _run_weekly(load, monkeypatch, tmp_path, timings=("live", "cons30"))
    weekly = sys.modules["weekly"]
    wk, close, opn = _weekly_inputs()
    for timing, held in (("live", ["2020-02-23"]), ("cons30", ["2020-01-26", "2020-02-02", "2020-02-09", "2020-02-16", "2020-02-23"])):
        daily, _ = weekly.run_trades(weekly.make_trades(wk, close.index, *WINDOW, timing), close, opn)
        assert (daily.loc[WINDOW[0]:WINDOW[1]] == 0).all(), f"{timing}: P&L inside the skipped window"
        f = files[timing]
        marked = f[f["skipped"]]
        assert marked["week"].dt.strftime("%Y-%m-%d").tolist() == held
        assert marked[["weight", "entry", "exit"]].notna().all(axis=None) and marked[["gross_pnl", "net_pnl"]].isna().all(axis=None)
        inside = (f["exit"] >= WINDOW[0]) & (f["entry"] <= WINDOW[1])
        assert (inside == f["skipped"]).all() and f["week"].is_monotonic_increasing
        assert summ.loc[f"{timing}|skip_2020-03_2021-11|z|40bp", "n_trades"] == len(f) - len(held)


# ============================================================================ statistics
def test_drawdown_counts_the_starting_capital(load):
    """SBX-6: a loss in the first month (no-jets model) or on the first day (weekly study) is a drawdown."""
    model, rng = load("no_jets_model/model.py"), np.random.default_rng(2)
    for r in [np.r_[-0.12, np.full(20, 0.004)], *rng.normal(0, 0.05, (30, 21))]:
        eq, peak, worst = 1.0, 1.0, 0.0
        for x in r:
            eq *= 1 + x
            peak = max(peak, eq)
            worst = min(worst, eq / peak - 1)
        assert model.stats(pd.DataFrame({"pos": 1.0, "net": r}))["max_dd"] == pytest.approx(worst, abs=1e-12)
    weekly = load("weekly_jets/weekly.py")
    days = cal.trading_days("2025-01-02", "2025-03-31")
    daily = pd.Series(np.r_[-0.10, np.full(len(days) - 1, 0.0001)] * weekly.NOTIONAL, index=days)
    tr = pd.DataFrame({"weight": [1.0, -1.0, 0.5], "spread_ret": [0.01, 0.02, -0.01], "gross_pnl": 1.0, "net_pnl": [1.0, 2.0, 3.0]})
    assert weekly.summarize(daily, tr, days[0], days[-1], *WINDOW, n_perm=10)["max_dd_cum"] == pytest.approx(-0.10)


def test_model_that_never_changes_side_has_a_permutation_p_of_one(load):
    """SBX-9: every shuffle then has the same mean return, so p is 1 and not rounding noise."""
    model, rng = load("no_jets_model/model.py"), np.random.default_rng(5)
    p = [model.perm_p_gross(pd.DataFrame({"skipped": False, "pred": 0.01, "y": rng.normal(0, 0.08, 21)}), n_perm=200) for _ in range(20)]
    assert p == [1.0] * 20
    y = rng.normal(0, 0.08, 82)
    assert model.perm_p_gross(pd.DataFrame({"skipped": False, "pred": y, "y": y}), n_perm=200) == pytest.approx(1 / 201)      # perfect timing


@pytest.mark.filterwarnings("ignore:invalid value encountered")
def test_signal_that_never_changes_has_no_p_value(load):
    """SBX-8: no correlation, so no p-value (it was 1 / (n_perm + 1), the most significant one possible)."""
    common, rng = load("common.py"), np.random.default_rng(4)
    y = rng.normal(size=60)
    r, p = common.perm_corr_many([(np.zeros(60), y), (y + 0.1 * rng.normal(size=60), y)], n_perm=500)
    assert np.isnan(r[0]) and np.isnan(p[0])
    assert p[1] == pytest.approx(1 / 501)


def test_missing_return_gives_no_p_value(load):
    """SBX-8 again, in the shuffle tests of the two other studies: with a missing return p was the most significant one possible."""
    model, weekly, rng = load("no_jets_model/model.py"), load("weekly_jets/weekly.py"), np.random.default_rng(6)
    y = np.r_[np.nan, rng.normal(0, 0.08, 20)]
    assert np.isnan(model.perm_p_gross(pd.DataFrame({"skipped": False, "pred": rng.normal(size=21), "y": y}), n_perm=200))
    days = cal.trading_days("2025-01-02", "2025-03-31")
    tr = pd.DataFrame({"weight": [1.0, 0.0, -0.5], "spread_ret": [0.01, np.nan, -0.01], "gross_pnl": 1.0, "net_pnl": [1.0, 0.0, 3.0]})  # weight 0: no return
    assert np.isnan(weekly.summarize(pd.Series(0.0, index=days), tr, days[0], days[-1], *WINDOW, n_perm=200)["perm_p_gross_onesided"])


# ============================================================================ the macro sweep
def test_p_value_without_the_covid_months(load):
    """SBX-4: two emergency rate cuts that happen to meet the two wildest months give a tiny shuffle p although nothing is predictable."""
    common, rng = load("common.py"), np.random.default_rng(8)
    months = pd.period_range("2016-01", "2024-12", freq="M")
    x, y = rng.normal(0, 0.05, 108), rng.normal(0, 0.06, 108)
    wild = months.get_indexer(pd.PeriodIndex(["2020-05", "2020-06"], freq="M"))
    x[wild], y[wild] = [-0.93, -0.60], [-0.45, -0.35]
    p_all = common.perm_corr_many([(x, y)], n_perm=2000)[1][0]
    p_calm = common.perm_p_ex_covid([(x, y)], [months], n_perm=2000)[0]
    assert p_all < 0.01 and p_calm > 0.2
    calm = np.array([not "2020-03" <= str(m) <= "2021-11" for m in months])
    assert calm.sum() == 108 - 21 and p_calm == common.perm_corr_many([(x[calm], y[calm])], n_perm=2000)[1][0]


def _macro_files(root):
    """Small random input files of the macro sweep: monthly prices, three library factors, three FRED series. The fed funds rate only moves in
    March and April 2020, and the spread falls by a third in the two months that follow (planted, a chance match)."""
    rng = np.random.default_rng(6)
    months = pd.period_range("2014-12", "2026-09", freq="M")
    last = [cal.trading_days(m.start_time, m.end_time)[-1] for m in months]
    ret = pd.DataFrame(rng.normal(0, 0.05, (len(months), 4)), index=months, columns=["MGM", "WYNN", "RRR", "BYD"])
    ret.loc[["2020-05", "2020-06"], ["MGM", "WYNN"]] = -0.35
    px = (50 * (1 + ret).cumprod()).set_axis(last).rename_axis("date").melt(ignore_index=False, var_name="ticker", value_name="close").reset_index()
    data = root / "data"
    data.mkdir()
    px.assign(open=px["close"], adj_close=px["close"]).to_csv(data / "ohlcv_daily.csv", index=False)
    names = ["mkt_DX-Y_NYB_mret", "mkt_PENN_mret", "mkt_CLF_mret"]
    lib = pd.DataFrame(rng.normal(size=(len(months), 3)), columns=names).assign(month=months.start_time)
    lib.assign(**{f"{n}__public": (months + 1).start_time for n in names}).to_csv(data / "factors_monthly.csv", index=False)
    pd.DataFrame({"factor": names, "description": "random"}).to_csv(data / "factor_catalog.csv", index=False)
    fred = root / "sandbox" / "macro_sweep" / "fred_raw"
    fred.mkdir()
    rate = pd.Series(2.0 + rng.normal(0, 0.01, len(months)), index=months)
    rate[months >= "2020-03"] -= 0.93
    rate[months >= "2020-04"] -= 0.60
    for name, v in (("FEDFUNDS", rate), ("UNRATE", 4 + rng.normal(0, 0.1, len(months)).cumsum()), ("BAA10Y", 2 + rng.normal(0, 0.1, len(months)))):
        pd.DataFrame({"observation_date": months.start_time, name: np.asarray(v)}).to_csv(fred / f"{name}.csv", index=False)


def test_sweep_tables_show_the_p_value_without_covid(load, clone, monkeypatch):
    """SBX-4: every table of the sweep and of the frozen rules has the second p-value next to the first one."""
    _macro_files(clone.parent)
    common, build_macro = load("common.py", clone), load("macro_sweep/build_macro.py", clone)
    monkeypatch.setattr(build_macro, "DAILY", ["BAA10Y"])
    real = common.perm_corr_many
    monkeypatch.setattr(common, "perm_corr_many", lambda pairs, n_perm, **k: real(pairs, n_perm=min(n_perm, 1000), **k))          # a quick run
    runpy.run_path(str(clone / "macro_sweep" / "sweep.py"), run_name="__main__")
    monkeypatch.setattr(sys, "argv", ["rule_eval.py", "dev"])
    runpy.run_path(str(clone / "macro_sweep" / "rule_eval.py"), run_name="__main__")
    t = {f: pd.read_csv(clone / "macro_sweep" / f"{f}.csv") for f in ("results_all", "results_macro", "results_diagnostic_same_month",
                                                                     "robustness_top", "rule_eval_dev")}
    for f, d in t.items():
        assert d["p_perm_ex_covid"].between(0, 1).all(), f
    for f, p in (("results_all", "p_perm_final"), ("robustness_top", "p_perm_final"), ("rule_eval_dev", "p_perm")):
        d = t[f] if f == "rule_eval_dev" else t[f][t[f]["target"] == "SPREAD"]
        planted = d[(d["signal"] == "macro_FEDFUNDS_chg1") & (d["lag"] == 0)].iloc[0]
        assert planted[p] < 0.01 and planted["p_perm_ex_covid"] > 0.05, (f, planted[p], planted["p_perm_ex_covid"])


def test_delayed_jobs_reports_count_from_their_real_release(load, monkeypatch, tmp_path):
    """SBX-7: the 2025 shutdown delayed the September report to 2025-11-20 (and November's to 2025-12-16)."""
    signals = load("macro_sweep/signals.py")
    build_macro = sys.modules["build_macro"]
    months = pd.period_range("2025-01", "2026-01", freq="M")
    value = pd.Series(np.arange(13.0) ** 2, index=months).drop(pd.Period("2025-10", "M"))                # no household survey in October 2025
    pd.DataFrame({"observation_date": value.index.start_time, "UNRATE": value.to_numpy()}).to_csv(tmp_path / "UNRATE.csv", index=False)
    monkeypatch.setattr(build_macro, "RAW", tmp_path)
    monkeypatch.setattr(build_macro, "MONTHLY", ["UNRATE"])
    monkeypatch.setattr(build_macro, "DAILY", [])
    public = build_macro._monthly_series("UNRATE", "2026-09-30")["public"].dt.strftime("%Y-%m-%d")
    assert public["2025-08"] == "2025-09-10" and public["2025-09"] == "2025-11-20" and public["2025-11"] == "2025-12-16"
    assert public["2025-12"] == "2026-01-12"
    m = build_macro.build("2026-09-30")
    chg = m[m["signal"] == "macro_UNRATE_chg1"].set_index("month")
    decision = pd.Period("2025-10", "M")
    used = signals.asof_table({"u": (chg["public"].to_numpy(), chg["value"].to_numpy())}, [decision], {decision: pd.Timestamp("2025-10-31")})
    assert used.loc[decision, "u"] == chg.loc["2025-08", "value"] != chg.loc["2025-09", "value"]          # August, not September


# ============================================================================ the reports
def test_reports_lead_with_the_tradable_weekly_timing(clone, load):
    """SBX-1 and SBX-4: the weekly table starts with the timing that can be traded and says so in every row; the macro tables carry the
    second p-value."""
    source = (clone / "build_reports.py").read_text(encoding="utf-8")
    key2 = next(ast.literal_eval(n.value) for n in ast.parse(source).body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "KEY2")
    runner = load("weekly_jets/runner.py", clone)
    timing = {"official": PUBLIC_DATA, "live": LIVE_FEED, "cons30": LIVE_FEED}
    rng = np.random.default_rng(9)

    def table(rel, index, cols, **more):
        d = pd.DataFrame(rng.random((len(index), len(cols))), columns=cols, index=pd.Index(index, name="variant")).assign(**more)
        d.to_csv(clone / rel, index="|" in str(index[0]) or index is key2)

    names = [f"{a}|{b}|{c}|{d:g}bp" for a, b, c, d in runner.variant_list()]
    macro = ["macro_BAA10Y_chg1", "macro_UNRATE_chg1", "macro_FEDFUNDS_chg12", "macro_T10Y2Y_chg12", "macro_DGS10_chg1", "macro_DGS10_chg12"]
    p2 = ["p_perm_final", "p_perm_ex_covid", "r"]
    table("macro_sweep/results_all.csv", range(20), ["q_bh_macro_only", "q_bh_all", "rank_p_all", *p2], target="SPREAD", n=108, lag=[0] * 6 + [1] * 14,
          signal=macro + macro + [f"lib{i}" for i in range(8)], family=["new_macro"] * 12 + ["library"] * 8)
    table("macro_sweep/results_diagnostic_same_month.csv", range(4), ["r_same_month", "p_perm", "p_perm_ex_covid", "q_bh_diag"], signal=macro[:4], target="MGM", n=108)
    table("macro_sweep/robustness_top.csv", range(8), ["spearman", "r_ex_covid", *p2], signal="s", target="MGM", lag=0)
    for tag in ("dev", "holdout"):
        table(f"macro_sweep/rule_eval_{tag}.csv", range(8), ["r", "p_perm", "p_perm_ex_covid", "sharpe_net_ann"], signal=[f"s{i}" for i in range(8)], lag=0,
              dev_sign=1, why="w", sign_matches_dev=True, months_traded=20)
        table(f"no_jets_model/summary_{tag}.csv", key2, ["months_eval", "months_traded", "sharpe_ann", "sharpe_gross", "t_trade_months", "mean_month",
                                                         "hit_rate", "max_dd", "share_short", "t_paired_vs_intercept_only"])
        table(f"weekly_jets/summary_{tag}.csv", names, ["n_trades", "trades_per_year", "sharpe_ex_skip_days", "sharpe_all_days", "t_trade", "hit_rate",
                                                        "mean_trade_gross_bp", "mean_trade_net_bp", "max_dd_cum", "perm_p_gross_onesided"],
              data=[timing.get(n.split("|")[0]) for n in names])
    pd.DataFrame({"feature": ["f"], "mean_coef": [0.1]}).to_csv(clone / "no_jets_model/coefs_dev.csv", index=False)
    (clone / "_templates").mkdir()
    for f, keys in {"macro_sweep": ["macro_top", "lag_profile", "lib_top", "diag", "robust", "rule_eval"], "no_jets_model": ["nj_dev", "nj_hold", "nj_coef", "nj_pair"],
                    "weekly_jets": ["wk_dev", "wk_hold"], "README": []}.items():
        (clone / "_templates" / f"{f}.md").write_text("".join(f"# {k}\n{{{{{k}}}}}\n" for k in keys), encoding="utf-8")
    runpy.run_path(str(clone / "build_reports.py"), run_name="__main__")

    for part in (clone / "weekly_jets/REPORT.md").read_text(encoding="utf-8").split("# wk_")[1:]:
        rows = [line.split(" | ") for line in part.splitlines() if line.startswith("| ") and "bp " in line and "variant" not in line]
        assert rows[0][0] == "| official / skip_2020-03_2021-11 / z / 40bp"
        assert len(rows) == 18 and all(r[1] == timing[r[0][2:].split(" / ")[0]] for r in rows)
    tables = {t.split("\n", 1)[0]: t for t in (clone / "macro_sweep/REPORT.md").read_text(encoding="utf-8").split("# ")[1:]}
    for name in ("macro_top", "lib_top", "diag", "robust", "rule_eval"):
        assert "perm p without 2020-03..2021-11 |" in tables[name].splitlines()[1], name


# ============================================================================ Rule X
def _forced_exit(rx, late, kind="open"):
    """One long trade in MGM and WYNN, 2020-03-04 to 2020-03-18, planned out at that day's open. The price is 100 until the night before and 80
    from then on; on the exit day the first trade is `late` minutes after 09:30 and the last one at 15:58. Returns the kernel parameters and
    the leg results of the real run_variant."""
    days = cal.trading_days("2020-03-04", "2020-03-19")
    ts = np.concatenate([_ns(f"{d:%Y-%m-%d} 09:30") + np.arange(390) * 60 * 10**9 for d in days])
    opening = _ns("2020-03-18 09:30")
    ts = ts[((ts < opening) | (ts >= opening + late * 60 * 10**9)) & (ts != _ns("2020-03-18 15:59"))]
    px = np.where(ts < opening, 100.0, 80.0)
    bars = {"ts": ts, "open": px, "high": px, "low": px, "close": px, "volume": np.full(len(ts), 1000.0), "last_close": pd.Series(100.0, index=days)}
    stats = pd.DataFrame({"open": 100.0, "close": 100.0, "prev_close": 100.0, "sigma20": 0.02, "sigma60": 0.02, "adv60": 1e9}, index=days)
    planned = pd.DataFrame([dict(sleeve="B_live", sample="insample", key="2020-02", d0="2020-03-04", d1="2020-03-18", weight=1.0, exit_kind=kind)])
    bars, stats, none = ({s: v for s in rx.SYMBOLS} for v in (bars, stats, {}))
    legs, _ = rx.build_legs(planned, days[-1])
    _, params, _, res, _, _ = rx.run_variant("X_nobracket", rx.add_distances(legs, stats), bars, stats, none, False)
    return params, res


@pytest.mark.parametrize("late", [0, 1, 15])
def test_forced_exit_at_the_open_is_booked_on_the_exit_day(load, late):
    """SBX-5: without a 09:30 bar the forced exit fills in the first bar there is, not at the last price of the day before."""
    rx = load("exec_redo/run_rule_x.py")
    params, res = _forced_exit(rx, late)
    assert res["exit_et"].str[:16].tolist() == [f"2020-03-18 09:{30 + late}"] * 2
    assert res["gross_bps"].tolist() == pytest.approx([-2000.0] * 2)
    assert params["exit_kind"].tolist() == ["open"] * 2                                             # make_seconds_bars.py has to know a moved stop
    assert _forced_exit(rx, late, "close")[1]["exit_et"].str[:16].tolist() == ["2020-03-18 15:58"] * 2                 # a normal exit is not moved


def test_forced_exit_at_the_open_on_one_second_bars(load, monkeypatch, tmp_path):
    """SBX-5: the same on 1-second bars, where the first trade is often some seconds after 09:30:00."""
    ms = load("exec_redo/seconds/make_seconds_bars.py")
    rule_x = load("exec_redo/rule_x.py")
    monkeypatch.setattr(ms.cv, "RAW", tmp_path)
    monkeypatch.setattr(ms.cv, "COMBINED", tmp_path / "combined")
    for name, f in (("PARAMS_IN", "params_minute.csv"), ("PARAMS_OUT", "params_second.csv"), ("BARS_OUT", "bars_second.csv")):
        monkeypatch.setattr(ms, name, tmp_path / f)
    monkeypatch.setattr(sys, "argv", ["make_seconds_bars.py"])
    t = pd.DatetimeIndex([pd.Timestamp(s, tz="America/New_York") for s in ("2020-03-17 09:30:00", "2020-03-17 11:30:00", "2020-03-17 15:59:58",
                                                                           "2020-03-18 09:30:07", "2020-03-18 09:30:08", "2020-03-18 15:59:59")])
    px = np.array([100.0, 100.0, 100.0, 80.0, 79.0, 78.0])
    raw = pd.DataFrame({"open": px, "high": px, "low": px, "close": px, "volume": 5}, index=t.tz_convert("UTC").rename("ts_event"))
    raw.to_parquet(tmp_path / "MGM_XNYS_2020-03.parquet")
    raw.iloc[:0].to_parquet(tmp_path / "MGM_XNAS_2020-03.parquet")

    def run(stop, **more):
        p = dict(trade_id=1, symbol="MGM", side=1, entry_start_ns=_ns("2020-03-17 11:30"), entry_end_ns=_ns("2020-03-17 14:30"),
                 session_start_ns=_ns("2020-03-17 09:30"), tp_dist=1e9, sl_dist=1e9, time_stop_ns=_ns(stop), **more)
        pd.DataFrame([p]).to_csv(ms.PARAMS_IN, index=False)
        ms.main()
        out = rule_x.simulate(pd.read_csv(ms.BARS_OUT), pd.read_csv(ms.PARAMS_OUT)).iloc[0]
        return out["exit_ts_ns"], out["exit_price"], out["exit_reason"]

    first = (_ns("2020-03-18 09:30:07"), 80.0, "TIME")
    assert run("2020-03-18 09:30") == first
    assert run("2020-03-18 09:31", exit_kind="open") == first                                   # a stop run_rule_x.py had to move is still an open exit
    assert run("2020-03-18 15:59", exit_kind="close") == (_ns("2020-03-18 15:59:59"), 78.0, "TIME")
    with pytest.raises(ValueError, match="neither 09:30 nor the last minute"):
        run("2020-03-18 09:31", exit_kind="close")
    # no trade at all on the exit day: the script stops, it does not fall back on the last price of the day before
    raw.iloc[:3].to_parquet(tmp_path / "MGM_XNYS_2020-03.parquet")
    shutil.rmtree(tmp_path / "combined")
    ms.load_month.cache_clear()
    ms.PARAMS_OUT.unlink()
    with pytest.raises(SystemExit, match="no 1-second bar on 2020-03-18"):
        run("2020-03-18 09:30")
    assert not ms.PARAMS_OUT.exists()


def test_win_rate_is_tested_on_independent_bets(load):
    """SBX-10: the two legs of a trade are one bet, and in the pooled row all trades held in the same month are one bet."""
    rx = load("exec_redo/run_rule_x.py")
    flat = pd.Series([0.0, 0.01, -0.01])

    def test(sleeve, holds):
        """Ten months; in the first eight every leg hits the target, in the last two the stop. holds = (sleeve, entry, exit), days from the 1st."""
        rows = []
        for k, m in enumerate(pd.date_range("2022-01-01", periods=10, freq="MS")):
            for name, a, b in holds:
                for leg in range(2):
                    rows.append(dict(uid=f"{name}|{k}", filled=True, reason="TP" if k < 8 else "SL", gross_bps=200.0 if k < 8 else -200.0, net_bps=0.0,
                                     cost_bps=0.0, d0=m + pd.Timedelta(days=a), d1=m + pd.Timedelta(days=b)))
        return rx.summarize("X", sleeve, "insample", pd.DataFrame(rows), None, series=(flat, flat))

    want = binomtest(8, 10).pvalue, binomtest(8, 10, alternative="greater").pvalue
    one = test("A", [("A", 21, 27)])
    assert (one["legs_tp"], one["legs_sl"]) == (16, 4)
    assert (one["binom_p_two_sided"], one["binom_p_tp_gt_50"]) == pytest.approx(want)
    pooled = test("combined_ABC", [("A", 21, 27), ("B_live", 0, 27), ("C20", -3, 25)])            # C20 enters at the end of the month before
    assert (pooled["legs_tp"], pooled["legs_sl"]) == (48, 12)
    assert (pooled["binom_p_two_sided"], pooled["binom_p_tp_gt_50"]) == pytest.approx(want)
    assert one["binom_n_bets"] == pooled["binom_n_bets"] == 10


@pytest.fixture
def lists(load, monkeypatch, tmp_path):
    """build(rebuilt): the real build_lists.main() on three saved trades per sleeve; `rebuilt` is what the rebuild finds for the last sleeve.
    Returns the output folder."""
    importlib.import_module("src.step8_holdout")
    bl = load("exec_redo/build_lists.py")

    def trade(month, d0, d1, weight, kind):
        return types.SimpleNamespace(signal_month=month, info_ts=d0, meta={"entry_session": d0, "exit_session": d1}, weight=weight, exit_rule=(kind, d1))

    saved = [trade("2020-01", "2020-02-03", "2020-02-28", 0.8, "close_on"), trade("2020-02", "2020-03-02", "2020-03-18", -1.2, "open_on"),
             trade("2021-12", "2022-01-03", "2022-01-31", 0.5, "close_on")]
    later = [trade("2025-01", "2025-02-03", "2025-02-28", 0.4, "close_on")]
    (tmp_path / "tables").mkdir()
    for k in bl.h8.PRIMARY:
        pd.DataFrame([dict(signal_month=t.signal_month, info_ts=t.info_ts, d0=t.meta["entry_session"], d1=t.meta["exit_session"], weight=t.weight)
                      for t in saved]).to_csv(tmp_path / "tables" / f"trades_{k}.csv", index=False)
    week = pd.DataFrame({"week": ["2020-02-16", "2020-02-23"], "weight": [0.5, -0.5], "entry": ["2020-02-18", "2020-02-25"],
                         "exit": ["2020-02-24", "2020-03-02"], "skipped": [False, True]})
    for tag in ("dev", "holdout"):
        for timing in ("official", "live", "cons30"):
            week.to_csv(tmp_path / f"trades_{tag}_{timing}_skip_2020-03_2021-11_z_40bp.csv", index=False)
    for name, folder in (("RESULTS", tmp_path), ("WEEKLY", tmp_path), ("OUT", tmp_path / "lists")):
        monkeypatch.setattr(bl, name, folder)

    def build(rebuilt=saved):
        dev = {**{k: saved for k in bl.h8.PRIMARY}, bl.h8.PRIMARY[-1]: rebuilt}
        monkeypatch.setattr(bl.h8, "holdout_trades", lambda: ({k: later for k in bl.h8.PRIMARY}, dev, None))
        bl.main()
        return bl.OUT

    build.saved, build.out, build.trade = saved, bl.OUT, trade
    return build


def test_planned_lists_of_an_unchanged_rebuild(lists, load, monkeypatch):
    """SBX-11, and SBX-1 / SBX-2 for Rule X: the forced exit stays an exit at the open; the weekly lists have the tradable timing and leave out
    the rows that were marked as not traded."""
    out = lists()
    a = pd.read_csv(out / "planned_A_insample.csv")
    assert a["key"].tolist() == ["2020-01", "2020-02", "2021-12"] and a["exit_kind"].tolist() == ["close", "open", "close"]
    assert len(pd.read_csv(out / "planned_A_holdout.csv")) == 1
    for timing in ("official", "live", "cons30"):
        w = pd.read_csv(out / f"planned_weekly_{timing}_insample.csv")
        assert w["key"].tolist() == ["2020-02-16"] and w["sleeve"].tolist() == [f"weekly_{timing}"]
    rx = load("exec_redo/run_rule_x.py")
    monkeypatch.setattr(rx, "LISTS", out)
    assert rx.load_planned()["sleeve"].unique().tolist() == rx.SLEEVE_ORDER                          # Rule X reports every list, none is dropped


@pytest.mark.parametrize("change", ["trade lost", "other weight"])
def test_planned_lists_stop_when_the_rebuild_differs(lists, change):
    """SBX-11: 'must match exactly' stops the script before it writes any file (a lost forced exit used to become an exit at the close)."""
    a, forced, c = lists.saved
    with pytest.raises(SystemExit, match="not the saved ones"):
        lists([a, c] if change == "trade lost" else [a, lists.trade("2020-02", "2020-03-02", "2020-03-18", 1.2, "open_on"), c])
    assert not list(lists.out.glob("*.csv"))


def test_no_claim_about_a_cpp_kernel_that_is_not_here():
    """SBX-12: the Rule X files do not say that a C++ `bracket` kernel agrees with them or can be run; the repository has none."""
    for rel in ("rule_x.py", "run_rule_x.py", "seconds/make_seconds_bars.py"):
        for line in (SANDBOX / "exec_redo" / rel).read_text(encoding="utf-8").splitlines():
            assert "C++" not in line or "not included" in line, f"{rel}: {line}"


# ============================================================================ SBX-14: the 1-second download
class _FakeClient:
    """In-memory stand-in for the Databento client: one cent per symbol and day, three bars per symbol and day."""

    def __init__(self):
        self.asked, self.metadata, self.timeseries = [], self, self

    def get_cost(self, symbols, **_):
        return 0.01 * len(symbols)

    def get_range(self, symbols, start, **_):
        self.asked.append(tuple(symbols))
        bars = [pd.DataFrame({"symbol": s, "open": 1.0, "high": 1.0, "low": 1.0, "close": float(len(self.asked)), "volume": 5},
                             index=pd.date_range(start, periods=3, freq="s", name="ts_event")) for s in symbols]
        return types.SimpleNamespace(to_df=lambda price_type: pd.concat(bars))


def test_only_the_missing_symbols_are_bought(load, monkeypatch, tmp_path):
    """SBX-14: when a symbol is added, the ones already on disk are not requested, paid for or written again."""
    monkeypatch.setitem(sys.modules, "databento", None)                                  # importing the real client would be an error
    pl = load("exec_redo/seconds/pull_ohlcv1s.py")
    monkeypatch.setattr(pl, "OUT", tmp_path / "ohlcv-1s")
    monkeypatch.setattr(pl, "SPEND_LOG", tmp_path / "spend_log.csv")
    pl.SPEND_LOG.write_text("timestamp,request,cost\n")
    days = pd.DataFrame({"date": ["2024-03-04", "2024-03-05"], "close_ny": "16:00"})

    def pull(symbols):
        client, before = _FakeClient(), pd.read_csv(pl.SPEND_LOG)["cost"].sum()
        monkeypatch.setattr(pl, "SYMBOLS", list(symbols))
        status = pl.pull_month(client, pl.Budget(), threading.Event(), "XNAS", "2024-03", days)
        return status, client.asked, pd.read_csv(pl.SPEND_LOG)["cost"].sum() - before

    old, every = ("MGM", "WYNN"), ("MGM", "WYNN", "RRR", "BYD")
    assert pull(old)[1] == [old] * 2
    on_disk = {s: pl.out_path(s, "XNAS", "2024-03").stat().st_mtime_ns for s in old}
    status, asked, paid = pull(every)
    assert asked == [("RRR", "BYD")] * 2 and paid == pytest.approx(0.04)
    assert pd.read_csv(pl.SPEND_LOG)["request"].str.split().str[-1].tolist() == ["MGM+WYNN"] * 2 + ["RRR+BYD"] * 2      # and logged as such
    assert {s: pl.out_path(s, "XNAS", "2024-03").stat().st_mtime_ns for s in old} == on_disk
    assert all(len(pd.read_parquet(pl.out_path(s, "XNAS", "2024-03"))) == 6 for s in every)
    assert pull(every) == ("cached", [], 0.0)
