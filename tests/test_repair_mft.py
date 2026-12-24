"""Regression tests for the mistakes found by the audit of December 2026 in the intraday ("mft") study, src/mft and sandbox/mft.
Every test fails on the code before the repair. All inputs are invented: a small market is written into a temporary folder and
the real modules are pointed at it. No private data, no network.
Run from the project root:  python -m pytest -q tests/test_repair_mft.py"""
import importlib.util
import json
import math
import os
import shutil
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIZING = ROOT / "sandbox" / "mft" / "sizing"
for p in (ROOT, SIZING):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import src  # noqa: E402,F401  (memory guard first)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from scipy import stats  # noqa: E402

import sizing_core as sc  # noqa: E402
from src.bot import inventory as inv  # noqa: E402
from src.lib import calendar as nyse, overfit  # noqa: E402
from src.mft import backtest as bt, costs, data, events as mft_events, kill_switch as ks  # noqa: E402
from src.mft import ml, ml_backtest as mb, scorecard as card_mod, sweep_decay as sd, walkforward as wf  # noqa: E402


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bracket = load_file("repair_bracket_calibrate", "sandbox/mft/bracket/calibrate.py")
own = load_file("repair_sweep_weekly_own", "sandbox/mft/sweep/weekly/own_engine/sweep_weekly_own.py")

NY = "America/New_York"
STOCKS = ("MGM", "WYNN", "RRR", "BYD")
quiet = lambda *a, **k: None  # noqa: E731


# ------------------------------------------------------------------------------------------------
# The invented market
# ------------------------------------------------------------------------------------------------
# start price, daily volatility, dollars traded per day, share of them in the Nasdaq bars, half-spread (bp)
SPEC = {"MGM": (38.0, 0.023, 2.0e8, 0.17, 2.0), "WYNN": (95.0, 0.025, 2.1e8, 0.33, 3.5), "RRR": (48.0, 0.025, 3.2e7, 0.33, 9.0),
        "BYD": (62.0, 0.021, 5.5e7, 0.20, 6.0), "SPY": (450.0, 0.011, 3.0e10, 0.17, 0.2)}
DEV, TEST = ("2024-12-02", "2024-12-13"), ("2025-01-13", "2025-01-24")          # short windows inside the invented data


def event_rows(source, key, ts, w):
    """One event: long MGM and WYNN, short RRR and BYD (times the sign of w); the unhedged variant has the first two only."""
    ts = pd.Timestamp(ts, tz=NY)
    return [dict(source=source, event_id=f"{source}:{key}", info_ts=ts.tz_convert("UTC"), stock=s, direction=int(np.sign(w)) * (1 if j < 2 else -1),
                 strength=abs(w), variant=v, leg="basket" if j < 2 else "hedge", weight=w, planned_exit=(ts + pd.Timedelta(days=10)).tz_convert("UTC"),
                 entry_session=(ts + pd.Timedelta(days=1)).tz_localize(None).normalize(), period="dev" if ts.year < 2025 else "test2025")
            for v in ("hedged", "unhedged") for j, s in enumerate(STOCKS) if v == "hedged" or j < 2]


def write_world(W, start="2024-08-01", end="2025-02-28", seed=1):
    """Raw minute bars, half-spread tables and the event table of the invented market."""
    rng = np.random.default_rng(seed)
    days = nyse.trading_days(start, end)
    live = np.arange(390) < np.array([210 if d.strftime("%Y-%m-%d") in nyse.EARLY_CLOSES else 390 for d in days])[:, None]
    ii, jj = np.nonzero(live)
    ts = pd.DatetimeIndex(days.values[ii].astype("datetime64[m]") + (570 + jj).astype("timedelta64[m]")).tz_localize(NY)
    busy = 1.0 + 3.0 * (np.abs(np.arange(390) - 195.0) / 195.0) ** 2                     # more trading at the open and the close
    for d in ("raw", "tables", "cache"):
        (W / d).mkdir(parents=True)
    detail, profile, holdout = [], [], []
    for s, (px, sig, usd, share, hs) in SPEC.items():
        c = px * np.exp(np.cumsum((rng.standard_normal(live.shape) * live).ravel() * sig / math.sqrt(390.0))).reshape(live.shape)
        o = np.append(px, c.ravel()[:-1]).reshape(live.shape)
        level = usd * np.exp(rng.normal(0, 0.3, (len(days), 1)))
        vol = np.ceil(level * share * busy / busy.sum() * np.exp(rng.normal(0, 0.4, live.shape)) / c)
        pd.DataFrame({"ts": ts, "open": o[ii, jj], "high": np.maximum(o, c)[ii, jj], "low": np.minimum(o, c)[ii, jj], "close": c[ii, jj],
                      "volume": vol[ii, jj].astype("int64"), "rth": True}).to_parquet(W / "raw" / f"{s}.parquet", index=False)
        if s == "SPY":
            continue
        for i in range(4, len(days), 6):
            detail.append(dict(date=days[i].strftime("%Y-%m-%d"), symbol=s, period="dev" if days[i].year < 2025 else "post_dev", qhs_fh_bps=hs,
                               qhs_close_bps=hs / 2, yf_volume=(vol * live)[i].sum() / share / 0.9, close_cross_frac_of_day=0.1))
        profile += [dict(symbol=s, bucket=b, hs_bps_median=hs * (1 - b / 26)) for b in range(13)]
        holdout += [dict(symbol=s, window=w, period="all", hs_bps_median=hs / k) for w, k in (("am", 1), ("pm", 2))]
    for name, rows in (("daily_detail", detail), ("fullday_profile", profile), ("holdout_summary", holdout)):
        pd.DataFrame(rows).to_csv(W / "tables" / f"liquidity_{name}.csv", index=False)
    pd.DataFrame(columns=["date", "ticker", "dividend"]).to_csv(W / "dividends.csv", index=False)
    ev = []
    for m in pd.date_range(start, end, freq="MS"):
        first = days[days.searchsorted(m)]
        for source, day, hour in (("A", m + pd.Timedelta(days=19), 17), ("B_live", first, 9.5), ("C20", m + pd.Timedelta(days=26), 17)):
            ev += event_rows(source, m.strftime("%Y-%m"), day + pd.Timedelta(hours=hour), float(np.clip(rng.normal(0, 1.2), -2, 2)))
    for d in pd.date_range(start, end, freq="W-MON"):
        w = float(np.clip(rng.normal(0, 1.2), -2, 2))
        ev += event_rows("weekly", d.strftime("%Y-%m-%d"), d + pd.Timedelta(hours=17), w)
        ev += event_rows("weekly_lag30", d.strftime("%Y-%m-%d"), d + pd.Timedelta(days=30, hours=17), w)
    ev = pd.DataFrame(ev).sort_values(["info_ts", "source", "event_id"], kind="mergesort")
    ev[ev["info_ts"] < pd.Timestamp(end, tz=NY)].reset_index(drop=True).to_parquet(W / "events.parquet", index=False)
    return W


def new_process():
    """Forget what a new Python process would not know."""
    for cache in (data._MEM, costs._MEM, bt._FULL, bt._DIV, getattr(bt, "_STAMP", {}), ks._cache, wf._W, mb._CACHE, sd._CACHE, sc._W, sc._HORIZON):
        cache.clear()


def attach(mp, W):
    """Point the real modules at the files of the market in W (undone after the test)."""
    for mod, name, val in ((data, "RAW_DIR", W / "raw"), (data, "TABLES", W / "tables"), (costs, "TABLES", W / "tables"), (data, "CACHE_DIR", W / "cache"),
                           (data, "_MARKER", W / "cache" / f"sessions_v{data.CACHE_VERSION}.parquet"), (bt, "DIVIDENDS", W / "dividends.csv"),
                           (mft_events, "OUT_FILE", W / "events.parquet"), (sd, "EVENTS_PATH", W / "events.parquet"),
                           (ks, "KILL_CSV", W / "kill_events.csv"), (ks, "MANUAL_CSV", W / "kill_manual.csv"),
                           (bt, "DEV", DEV), (bt, "TEST", TEST), (mb, "TEST", TEST), (mb, "DEV_OOF", DEV)):
        mp.setattr(mod, name, val, raising=False)
    mp.setattr(mft_events.load_events, "__defaults__", (*mft_events.load_events.__defaults__[:-1], W / "events.parquet"))
    for f in (ks.load_events, ks.write_csv):
        mp.setattr(f, "__defaults__", (W / "kill_events.csv",))
    # the old code reads the dividends of the repository only
    mp.setattr(bt, "_dividends", lambda: pd.read_csv(W / "dividends.csv", parse_dates=["date"]))
    new_process()


@pytest.fixture(scope="module")
def search():
    return load_file("repair_sizing_search", "sandbox/mft/sizing/search.py")       # the old file cannot even be imported on Linux


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return write_world(tmp_path_factory.mktemp("mft") / "world")


@pytest.fixture
def market(world, monkeypatch):
    """The invented market as it is; returns its folder (read only)."""
    attach(monkeypatch, world)
    yield world
    new_process()


@pytest.fixture
def own_market(world, monkeypatch, tmp_path):
    """A copy of the invented market that the test may change."""
    W = tmp_path / "world"
    shutil.copytree(world, W)
    attach(monkeypatch, W)
    yield W
    new_process()


def edit(path, fn):
    df = pd.read_parquet(path)
    fn(df).to_parquet(path, index=False)
    new_process()


# ------------------------------------------------------------------------------------------------
# V2-2  market impact: the volume of a DAY, and one parent order per day, stock and direction
# ------------------------------------------------------------------------------------------------
def day_dollars(W, stock):
    """Consolidated dollars of the five sessions before each session, straight from the raw bars."""
    raw = pd.read_parquet(W / "raw" / f"{stock}.parquet")
    usd = (raw["close"] * raw["volume"]).groupby(raw["ts"].dt.tz_localize(None).dt.normalize()).sum()
    share = data.venue_share_series(stock, (usd.index - pd.Timestamp("1970-01-01")).days.to_numpy())[0]
    return (usd / share).rolling(5).mean().shift(1)


@pytest.mark.parametrize("variant", ["hedged", "unhedged"])
def test_a_days_orders_pay_the_impact_of_their_total_on_the_volume_of_a_day(market, variant):
    mkt = bt.Market(*DEV)
    res = bt.run(mkt, bt.load_prepared(variant), {"tier": 0.10, "part_cap": 0.05}, variant)
    f = pd.DataFrame(res["fills"], columns=["minute", "j", "shares", "px", "cost", "k"])
    f["usd"], f["side"], f["sess"] = f["shares"].abs() * f["px"], np.sign(f["shares"]), mkt.step_sess[f["k"]]
    f["spread_usd"] = f["usd"] * (1.0 + mkt.half_bps[f["k"], f["j"]]) / 1e4                # 1 bp fee + half-spread
    f["sigma"] = mkt.sigma_cost[f["k"], f["j"]]
    volume = {j: day_dollars(market, s) for j, s in enumerate(STOCKS)}
    slices = []
    for (sess, j, _side), g in f.groupby(["sess", "j", "side"]):
        q, v = g["usd"].sum(), volume[j][mkt.sess_dates[sess]]
        assert g["cost"].sum() - g["spread_usd"].sum() == pytest.approx(0.7 * g["sigma"].iloc[0] * math.sqrt(q / v) * q, rel=1e-6)
        slices.append(len(g))
    assert max(slices) >= 3 and len(slices) >= 20                                        # days with one order and with several


def test_bracket_and_ml_costs_use_the_volume_of_a_day_too(market):
    ts, v = pd.Timestamp("2024-12-10 11:00", tz=NY), {s: day_dollars(market, s)["2024-12-10"] for s in STOCKS}
    impact = {s: 0.7 * data.sigma_daily_20(s, "2024-12-10") * math.sqrt(1e5 / v[s]) for s in STOCKS}
    mkt = bracket.Market()
    for s in STOCKS:
        assert mkt.one_way_frac(s, ts, 1e5) - mkt.one_way_frac(s, ts, 1e-9) == pytest.approx(impact[s], rel=1e-3)
    frame = pd.DataFrame({"ts": [ts.tz_convert("UTC")] * 4, "stock": STOCKS, "date": pd.Timestamp("2024-12-10"), "slot_min": 90,
                          "log_hv": [math.log(data.hour_usd_volume_now(s, ts)) for s in STOCKS]})
    got = ml.add_cost(frame, True)["cost_bp"].to_numpy()
    want = [costs.cost_bps(s, ts, 1e5, v[s]) for s in STOCKS]
    assert got == pytest.approx(want, rel=1e-6)


# ------------------------------------------------------------------------------------------------
# MV2S-01 / ML-3  a saved result is used again only for the same setting, engine and data
# ------------------------------------------------------------------------------------------------
class InProcessPool:
    """Stands in for the spawn pool: a spawned process would not see the invented market."""

    def __init__(self, n=1): pass
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def imap_unordered(self, f, xs): return map(f, xs)


@pytest.fixture
def studies(monkeypatch, tmp_path):
    """The walk-forward study in one process, writing into tmp_path; returns the list of all engine runs."""
    ctx = type("Ctx", (), {"Pool": InProcessPool})
    monkeypatch.setattr(wf, "mp", type("mp", (), {"get_context": staticmethod(lambda kind: ctx)}))
    for name, folder in (("OUT", "."), ("GRID_DIR", "grid"), ("ABL_DIR", "sensitivity"), ("PARITY_DIR", "parity")):
        monkeypatch.setattr(wf, name, tmp_path / "wf" / folder)
    (tmp_path / "wf").mkdir()
    runs, real = [], bt.run
    monkeypatch.setattr(bt, "run", lambda *a, **k: runs.append(1) or real(*a, **k))
    return runs


def other_prices(raw):
    """Half the price and twice the shares from the middle on. The dollars of a minute stay, so the table of the sessions does not change."""
    k = np.where(np.arange(len(raw)) < len(raw) // 2, 1, 2)
    return raw.assign(**{c: raw[c] / k for c in ("open", "high", "low", "close")}, volume=raw["volume"] * k)


A = {"theta": 1.0, "k_stop": 1.5, "tier": 0.02, "part_cap": 0.02}
B = {"theta": 0.0, "k_stop": 3.0, "tier": 0.10, "part_cap": 0.05}


def study(params, **kw):
    """The run that walkforward.py keeps under the name base_dev, whatever the chosen setting is."""
    task = {"name": "base_dev", "period": "dev", "variant": "hedged", "params": params, "folder": str(wf.ABL_DIR)}
    return wf.run_tasks([task], 1, quiet, **kw)[0]["net_pnl"]


@pytest.mark.parametrize("change", ["the selected setting", "the minute bars", "the events", "the dividends", "the engine"])
def test_walkforward_computes_again_after_a_change_of(own_market, studies, monkeypatch, change):
    first, setting = study(A), A
    assert study(A) == first and len(studies) == 1                                       # nothing has changed: nothing to do
    if change == "the selected setting":
        setting = B
    elif change == "the minute bars":
        edit(own_market / "raw" / "MGM.parquet", other_prices)
    elif change == "the events":
        edit(own_market / "events.parquet", lambda ev: ev.assign(direction=-ev["direction"]))
    elif change == "the dividends":
        (own_market / "dividends.csv").write_text("date,ticker,dividend\n" + "".join(f"{DEV[0][:8]}{d:02d},MGM,1.5\n" for d in range(3, 14)))
        new_process()
    else:
        shutil.copytree(ROOT / "src", own_market / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        code = own_market / "src" / "mft" / "costs.py"
        code.write_text(code.read_text(encoding="utf-8").replace("FEE_BPS = 1.0", "FEE_BPS = 9.0"), encoding="utf-8")
        monkeypatch.setattr(bt, "ROOT", own_market)                                      # the edited file ...
        monkeypatch.setattr(costs, "FEE_BPS", 9.0)                                       # ... and what it does
        new_process()
    second = study(setting)
    assert second == pytest.approx(bt.run_period(*DEV, setting, "hedged")[0]["net_pnl"]) and second != pytest.approx(first)


def test_force_computes_again_without_a_change(market, studies):
    assert study(A) == study(A, force=True) and len(studies) == 2


def test_the_walkforward_choice_refuses_a_grid_of_other_settings_or_data(own_market, studies, monkeypatch):
    monkeypatch.setattr(wf, "GRID", {"variant": ["hedged"], "theta": [0.0, 1.0], "k_stop": [3.0], "tier": [0.1], "part_cap": [0.05]})
    wf.run_tasks(wf.grid_tasks(), 1, quiet)
    dates, M, table = wf.load_grid()
    assert M.shape == (len(bt.Market(*DEV).sess_dates), 2) and table["theta"].tolist() == [0.0, 1.0]
    monkeypatch.setitem(wf.GRID, "part_cap", [0.02])                                     # the names c000, c001 stay the same
    with pytest.raises(RuntimeError, match="--grid"):
        wf.load_grid()
    monkeypatch.setitem(wf.GRID, "part_cap", [0.05])
    wf.load_grid()
    edit(own_market / "events.parquet", lambda ev: ev.assign(strength=ev["strength"] / 2))
    with pytest.raises(RuntimeError, match="--grid"):
        wf.load_grid()


def test_the_walkforward_summary_shows_results_of_the_present_choice_only(own_market, studies, monkeypatch):
    monkeypatch.setattr(bt, "DEV", ("2024-12-16", "2025-01-10"))                         # one fold: train 2024, test 2025
    for name in ("FIRST_TEST_YEAR", "LAST_TEST_YEAR"):
        monkeypatch.setattr(wf, name, 2025)
    monkeypatch.setattr(wf, "GRID", {"variant": ["hedged", "unhedged"], "theta": [0.0], "k_stop": [2.0], "tier": [0.05], "part_cap": [0.05]})
    years, summarize = {f"{k}_{y}": 0.0 for k in ("sharpe", "pnl") for y in range(2018, 2027)}, bt.summarize
    monkeypatch.setattr(bt, "summarize", lambda *a, **k: {**years, **summarize(*a, **k)})  # the years this small market does not have
    tasks = wf.sensitivity_tasks
    monkeypatch.setattr(wf, "sensitivity_tasks", lambda rec, n: [t for t in tasks(rec, n) if t["name"].startswith(("base", "placebo"))])
    monkeypatch.setattr(wf.capacity_tasks, "__defaults__", ((5,),))

    def select(variant):
        """The selection step, with the winner set by hand."""
        rec = wf.select(quiet)
        rec["chosen"] = next(c for c in wf.configs() if c["variant"] == variant)
        (wf.OUT / "selection.json").write_text(json.dumps({**rec, "chosen_label": wf.label(rec["chosen"])}, default=float))

    wf.run_tasks(wf.grid_tasks(), 1, quiet)
    select("hedged")
    wf.run_test(1, 2, quiet)
    wf.run_capacity(1, quiet)
    wf.run_hedged_diagnostics(1, quiet)
    text = wf.write_summary(quiet)
    assert "LEFT OUT" not in text and "WARNING" not in text and "capacity_x5_test" in text and "hedged_best_dev" in text
    assert "need a live flight feed" in text                                             # V2-7: the assumption stands next to the results
    assert "HEDGED BOOK LOSES" not in text and "split dominates" not in text              # a result must be computed, not typed in
    select("unhedged")
    with pytest.raises(RuntimeError, match="--test"):                                    # the 2025-26 numbers of the hedged choice
        wf.write_summary(quiet)
    wf.run_test(1, 2, quiet)
    text = wf.write_summary(quiet)
    assert "LEFT OUT: made for another configuration; run  python -m src.mft.walkforward --capacity" in text and "capacity_x5_test" not in text
    edit(own_market / "events.parquet", lambda ev: ev.assign(strength=ev["strength"] / 2))
    text = wf.write_summary(quiet)
    assert text.count("WARNING") == 2 and "hedged_best_dev" not in text


def test_sizing_search_recomputes_after_new_data(own_market, tmp_path):
    cfg = sc.make_config("fixed", base_usd=1e5, period=DEV)
    first = sc.run_and_cache(cfg, tmp_path)
    assert first["status"] == "done" and sc.run_and_cache(cfg, tmp_path)["status"] == "cached"
    before = sc.read_cache(cfg, tmp_path)[0]["pnl"].sum()
    edit(own_market / "raw" / "MGM.parquet", other_prices)
    sc.run_and_cache(cfg, tmp_path)
    after = sc.read_cache(cfg, tmp_path)[0]["pnl"].sum()
    assert after == pytest.approx(bt.run_period(*DEV, {"k_stop": 2.0}, "hedged")[0]["net_pnl"]) and after != pytest.approx(before)


def predictions(seed):
    """Invented predictions for every decision step (what src.mft.ml and ml_backtest --predict-test save)."""
    rng, mkt = np.random.default_rng(seed), bt.Market(*DEV)
    df = pd.DataFrame([(ts.tz_convert("UTC"), d, s) for ts, d in zip(mkt.step_ts, mkt.sess_dates[mkt.step_sess]) for s in (*STOCKS, "SPREAD")],
                      columns=["ts", "date", "stock"])
    return df.assign(**{f"pred_{c}_h{h}": rng.normal(0, 1, len(df)) for c in mb.PRED_CFGS for h in mb.HORIZONS})


def test_ml_backtest_recomputes_after_new_predictions_or_thresholds(market, tmp_path, monkeypatch):
    monkeypatch.setattr(mb, "ML_DIR", tmp_path)
    monkeypatch.setattr(mb, "RUN_DIR", tmp_path / "runs")
    monkeypatch.setattr(mb, "log", quiet)
    spec = mb.ml_spec("dev", "oof", "stock", "all4", "ridge_a1e4", 1)

    def run(seed, folder="runs"):
        predictions(seed).to_parquet(tmp_path / "oof_predictions.parquet")
        monkeypatch.setattr(mb, "RUN_DIR", tmp_path / folder)
        new_process()
        return mb.execute(spec)["net_pnl"]

    one, two = run(1), run(2)
    assert two == run(2, "empty folder") and two != one
    monkeypatch.setitem(mb.CHOSEN, "part_cap", 0.10)
    three = run(2)
    assert three == run(2, "another empty folder") and three != two


def test_ml_study_builds_its_feature_table_again(monkeypatch, tmp_path):
    """A table saved earlier may come from other bars, events or kill windows."""
    class Built(Exception):
        pass

    def build(verbose=True):
        raise Built

    for name in ("TABLE_FILE", "SPREAD_FILE"):
        monkeypatch.setattr(ml.F, name, tmp_path / name)
        pd.DataFrame({"date": [pd.Timestamp("2024-01-02")]}).to_parquet(tmp_path / name)
    monkeypatch.setattr(ml.F, "build_tables", build)
    with pytest.raises(Built):
        ml.run(10)


def decay_sweep(mp, folder, shuffles, chunk):
    """One start of  python -m src.mft.sweep_decay  with its results in `folder`."""
    mp.setattr(sd, "SWEEP_DIR", folder)
    mp.setattr(sd, "TAUS", (1, 5, "hold"))
    new_process()
    return sd.main(["--shuffles", str(shuffles), "--chunk", str(chunk), "--jobs", "1", "--boot", "5", "--backend", "cpu"])


class Assembled(Exception):
    """Ends a sweep where its tables would be made; args = the observed ICs, the shuffled ICs and their number."""


@pytest.mark.parametrize("change", ["the chunk size", "the events"])                      # the chunk size = MV2S-10
def test_decay_sweep_computes_again_after_a_change_of(own_market, monkeypatch, tmp_path, change):
    def stop(prep, sources, R, obs, null, B, *rest):
        raise Assembled(obs, null, B)

    def sweep(folder, shuffles, chunk):
        with pytest.raises(Assembled) as e:
            decay_sweep(monkeypatch, tmp_path / folder, shuffles, chunk)
        return e.value.args

    monkeypatch.setattr(sd, "make_tables", stop)
    first = sweep("folder", 8, 4)
    if change == "the events":
        edit(own_market / "events.parquet", lambda ev: ev.assign(strength=ev["strength"] ** 2 + 0.1))
    how = (16, 8) if change == "the chunk size" else (8, 4)
    second, fresh = sweep("folder", *how), sweep("fresh folder", *how)
    assert second[2] == fresh[2] == how[0] - 1 and np.array_equal(second[0], fresh[0]) and np.array_equal(second[1], fresh[1])
    assert len(second[1]) != len(first[1]) or not np.allclose(second[0], first[0])       # the change matters


def test_weekly_cross_check_engine_computes_again_after_new_events(market, monkeypatch, tmp_path):
    monkeypatch.setattr(own, "SPLIT", pd.Timestamp("2024-10-15"))                        # half of the invented market
    grid, signed, valid = own.build_returns()
    targets = own.Targets(grid, signed, valid)
    events = own.load_source_events("weekly", market / "events.parquet")
    task = lambda folder, ev: own.cached_task(folder, "weekly", "3", ev, grid, targets, 5, 5, 0)  # noqa: E731
    (tmp_path / "fresh").mkdir()
    first = task(tmp_path, events)
    events = {**events, "v": events["v"][::-1]}
    second, fresh = task(tmp_path, events), task(tmp_path / "fresh", events)
    assert np.array_equal(second[2]["all"], fresh[2]["all"]) and not np.allclose(second[2]["all"], first[2]["all"])


# ------------------------------------------------------------------------------------------------
# MV2S-06  the decay sweeps also report the dollar-weighted (ordinary) correlation
# ------------------------------------------------------------------------------------------------
def test_decay_sweep_reports_the_ordinary_correlation_next_to_the_rank_ic(market, monkeypatch, tmp_path):
    assert decay_sweep(monkeypatch, tmp_path, 8, 4) == 0
    rank, usd = (pd.read_csv(tmp_path / "monthly" / f"results_{k}.csv") for k in ("full", "dollar"))
    prep = sd.load_prep(tmp_path / "monthly" / "prep.npz")
    signals = sd.observed_signals(prep, sd.FAMILIES["monthly"])
    groups = [*sd.FAMILIES["monthly"], "ALL"]
    spread = (prep["Z"][:, 0] + prep["Z"][:, 1] - prep["Z"][:, 2] - prep["Z"][:, 3]) / 4
    for r in usd[usd["target"].isin(["spread", "RRR"])].itertuples():
        u = signals[[sd.tau_name(t) for t in sd.TAUS].index(str(r.tau))][groups.index(r.group)]
        h = sd.HORIZONS.index(r.horizon)
        want = np.corrcoef(u, spread[:, h])[0, 1] if r.target == "spread" else np.corrcoef(-u, prep["Z"][:, 2, h])[0, 1]
        assert r.ic == pytest.approx(want, abs=1e-9)
    # one false-discovery rate over the tests of both statistics
    p = np.r_[usd["p_two"], rank["p_two"]]
    order = np.argsort(p)
    q = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    assert usd["q_both"].to_numpy() == pytest.approx(q[np.argsort(order)][:len(usd)])
    assert "Dollar-weighted" in (tmp_path / "monthly" / "REPORT.md").read_text(encoding="utf-8")


# ------------------------------------------------------------------------------------------------
# V2-3 = LT-15  the kill switch reads its files again when they change, and has a file for windows flipped by hand
# ------------------------------------------------------------------------------------------------
def at(text):
    return pd.Timestamp(text, tz=NY)


HEAD = "stock,announce_ts_et,clear_ts_et,note\n"


@pytest.fixture
def kill_files(monkeypatch, tmp_path):
    for name in ("KILL_CSV", "MANUAL_CSV"):
        monkeypatch.setattr(ks, name, tmp_path / f"{name}.csv", raising=False)
    for f in (ks.load_events, ks.write_csv):
        monkeypatch.setattr(f, "__defaults__", (tmp_path / "KILL_CSV.csv",))
    ks._cache.clear()
    yield
    ks._cache.clear()


@pytest.mark.parametrize("file", ["table", "manual file"])
def test_kill_switch_sees_a_line_added_while_the_program_runs(kill_files, file):
    now = at("2026-12-23 11:00")
    assert not ks.active("MGM", now)                                                     # the process has read the files
    if file == "table":
        t = ks.load_events()
        new = t.tail(1).assign(stock="MGM", announce_ts_et="2026-12-23 10:40", clear_ts_et="2026-12-24 16:00")
        pd.concat([t, new]).to_csv(ks.KILL_CSV, index=False)
    else:
        ks.MANUAL_CSV.write_text(HEAD + "MGM,2026-12-23 10:40,,a bid on the news wire\n")
    assert ks.active("MGM", now) and not ks.active("MGM", at("2026-12-23 10:39")) and not ks.active("WYNN", now)
    if file == "manual file":
        ks.write_csv()                                                                   # python -m src.mft.kill_switch
        assert ks.active("MGM", now) and ks.active("MGM", at("2027-06-23 11:00"))        # still on: no end was given
        ks.MANUAL_CSV.write_text(HEAD + "MGM,2026-12-23 10:40,2026-12-23 10:55,off again\n")
        assert not ks.active("MGM", now) and ks.active("MGM", at("2026-12-23 10:50"))


@pytest.mark.parametrize("text", [HEAD + "MGN,2026-12-23 10:40,,\n", HEAD + "MGM,2026-12-23 1", HEAD + "MGM,12/23/2026 10:40,,\n", HEAD + "MGM,,,\n",
                                  HEAD + "MGM,2026-12-23 10:40,2026-12-23 09:40,\n", "MGM,2026-12-23 10:40,,\n"],
                         ids=["unknown stock", "half a line", "other date format", "no time", "ends before it starts", "no header"])
def test_kill_switch_refuses_a_line_it_cannot_read(kill_files, text):
    ks.active("MGM", at("2026-12-23 11:00"))
    ks.MANUAL_CSV.write_text(text)
    with pytest.raises(ValueError):
        ks.active("MGM", at("2026-12-23 11:00"))


def test_half_a_table_switches_no_window_off(kill_files, capsys):
    """The windows of the EVENTS list count whatever the file says; that the file is not a copy of the list is reported."""
    ks.write_csv()
    lines = ks.KILL_CSV.read_text(encoding="utf-8").splitlines(keepends=True)
    whole = {s: ks.windows(s) for s in STOCKS}
    ks.KILL_CSV.write_text("".join(lines[:len(lines) // 2]), encoding="utf-8")
    assert ks.active("MGM", at("2026-07-01 12:00"))
    assert all(ks.windows(s).equals(whole[s]) for s in STOCKS) and "is not a copy of the EVENTS list" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["mgm", "MGN", " MGM", ""])
def test_kill_switch_never_skips_a_table_line_with_a_misspelt_stock(kill_files, name):
    """A line typed into the main table counts or is refused; the switch must not stay off in silence."""
    t, now = ks.load_events(), at("2026-12-23 11:00")
    new = t.tail(1).assign(stock=name, announce_ts_et="2026-12-23 10:40", clear_ts_et="2026-12-24 16:00")
    pd.concat([t, new]).to_csv(ks.KILL_CSV, index=False)
    if name == "mgm":
        assert ks.active("MGM", now)
    else:
        with pytest.raises(ValueError, match="unknown stock"):
            ks.active("MGM", now)


# ------------------------------------------------------------------------------------------------
# V2-7  when the weekly counts are public
# ------------------------------------------------------------------------------------------------
def test_public_30_days_after_the_week_is_not_called_the_official_timing():
    """The official counts of a month come 31 days after its end (src/step0e_release_dates.py): later than 30 days after any week of it."""
    weeks = pd.date_range("2018-01-07", "2026-09-27", freq="W-SUN")
    assert (weeks + pd.Timedelta(days=30) < weeks + pd.offsets.MonthEnd(0) + pd.Timedelta(days=31)).all()
    for file in ("src/mft/events.py", "src/mft/sweep_decay_weekly.py", "sandbox/mft/sweep/weekly/own_engine/sweep_weekly_own.py"):
        text = (ROOT / file).read_text(encoding="utf-8")
        assert "31 days after the end of the month" in text
        assert not any(claim in text for claim in ("tradable timing", "real FAA lag", "real TFMSC lag"))


# ------------------------------------------------------------------------------------------------
# The low findings of the engine
# ------------------------------------------------------------------------------------------------
def test_an_ex_dividend_drop_is_not_a_price_stop(own_market):
    """V2-6: k_stop and E2 compared prices before and after an ex-date as if the dividend had been a loss."""
    pd.DataFrame(event_rows("A", "2024-12", "2024-12-03 17:00", 1.5)[:1]).to_parquet(own_market / "events.parquet", index=False)      # MGM only
    raw = pd.read_parquet(own_market / "raw" / "MGM.parquet")
    price = raw.loc[raw["ts"] < at("2024-12-03"), "close"].iloc[-1]
    paid = 0.12 * price
    for day, px in (("2024-12-03", price), ("2024-12-10", price - paid)):                # nothing happens except that the stock goes ex-dividend
        raw.loc[raw["ts"] >= at(day), ["open", "high", "low", "close"]] = px
    raw.to_parquet(own_market / "raw" / "MGM.parquet", index=False)

    def exits():
        new_process()
        mkt, prep = bt.Market(*DEV), bt.load_prepared("hedged")
        k_stop = bt.run(mkt, prep, {"k_stop": 3.0}, "hedged")["diag"]["stops_on"]
        e2 = bt.run(mkt, prep, {"k_stop": 3.0}, "hedged", use_stops=False, e2=True)["exit_events"]
        return [mkt.step_ts[k] for k in np.nonzero(k_stop)[0][:1]], [mkt.step_ts[k] for k, *_ in e2[:1]]

    assert exits() == ([at("2024-12-10 10:00")], [at("2024-12-10 10:00")])               # without a dividend it is a loss
    (own_market / "dividends.csv").write_text(f"date,ticker,dividend\n2024-12-10,MGM,{paid:.6f}\n")
    assert exits() == ([], [])


def test_e2_behind_a_tight_stop_is_reported(market):
    """V2-8: with k_stop 1.5 or 2 the stop closes the position before E2's first tier, for every source."""
    mkt, prep = bt.Market(*DEV), bt.load_prepared("hedged")
    with pytest.warns(UserWarning, match="E2 changes nothing"):
        tight = bt.run(mkt, prep, {"k_stop": 2.0}, "hedged", e2=True)
    assert tight["fills"] == bt.run(mkt, prep, {"k_stop": 2.0}, "hedged")["fills"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        bt.run(mkt, prep, {"k_stop": 3.0}, "hedged", e2=True)


def test_exit_grid_leaves_out_the_copies(search):
    """MV2S-09: E2 with k_stop 1.5 or 2 gave exact copies of the settings without E2, counted as 8 more trials."""
    grid = search.EXIT_GRID
    assert len(grid) == len(set(grid)) == 16 and {k for _e1, e2, _e3, k in grid if e2} == {3.0}


def test_summary_reports_how_one_sided_the_held_book_is(market):
    """V2-10: the balance rule works on the targets; unfilled or capped orders can leave the book held far from balanced."""
    sm, res, _, mkt = bt.run_period(*DEV, {"tier": 0.10, "part_cap": 0.02, "base_usd": 2.5e6, "gross_cap_usd": 2.0e7}, "hedged")
    shares, held = np.zeros(4), []
    fills = {k: [f for f in res["fills"] if f[5] == k] for k in range(mkt.n_steps)}
    for k in range(mkt.n_steps):
        usd = shares * mkt.mark_before[k]
        if np.abs(usd).sum() > 0:
            held.append(abs(usd.sum()) / np.abs(usd).sum())
        for f in fills[k]:
            shares[f[1]] += f[2]
    assert sm["held_one_sided_p95"] == pytest.approx(np.quantile(held, 0.95), rel=1e-6) and sm["held_one_sided_p95"] > 0.05


def test_capacity_runs_limit_the_holding_by_the_average_hour():
    """V2-11: a limit from the clock hour's volume falls at midday, so a large book was sold and bought back every day."""
    tasks = wf.capacity_tasks({"chosen": {"variant": "hedged", **B}})
    assert len(tasks) == 6 and {t.get("limit_volume") for t in tasks} == {"avg"}


@pytest.mark.skipif(os.name == "nt", reason="a build without .exe exists on Linux and macOS only")
def test_parity_export_finds_a_trainer_built_on_linux(market, monkeypatch, tmp_path):
    """ML-11: only ml_trainer.exe was looked for, so the C++ check was silently left out."""
    exe = tmp_path / "cpp" / "ml_trainer" / "build" / "ml_trainer"
    exe.parent.mkdir(parents=True)
    exe.write_text('#!/bin/sh\n# stands in for the C++ core; the output file is the last argument\nfor out; do :; done\n'
                   'cp "$(dirname "$out")/python_out.csv" "$out"\n')
    exe.chmod(0o755)
    monkeypatch.setattr(bt, "ROOT", tmp_path)
    out = wf.export_parity(quiet, "hedged", {}, tmp_path / "parity")
    assert out["cpp_run"] and out["orders_bit_identical"] and out["steps"] > 100


# ------------------------------------------------------------------------------------------------
# MV2S-05 = V2-12  the comparison rule uses the error of the expectancy it ranks by
# ------------------------------------------------------------------------------------------------
def test_the_walkforward_never_chooses_with_the_test_year():
    """ST-08: the check that replaces the test year by noise needed the private grid. Here no setting has an edge: a choice that also
    looks at the test year moves with it, and earns a good Sharpe out of nothing."""
    rng, cs = np.random.default_rng(3), wf.configs()
    dates = pd.bdate_range("2018-05-01", "2024-12-31")
    M = rng.normal(0, 1000, (len(dates), len(cs)))
    folds, oof = wf.walk_forward(dates, M, cs)
    assert folds["test_year"].tolist() == [2019, 2020, 2021, 2022, 2023, 2024]
    for i, Y in enumerate(folds["test_year"]):
        past = M[dates.year < Y]
        assert folds["chosen"][i] == cs[int(np.argmax(past.mean(axis=0) / past.std(axis=0, ddof=1)))]["id"]
        noise = M.copy()
        noise[dates.year >= Y] = rng.normal(0, 1000, (int((dates.year >= Y).sum()), len(cs)))
        assert wf.walk_forward(dates, noise, cs)[0]["chosen"][:i + 1].tolist() == folds["chosen"][:i + 1].tolist()
    assert abs(bt.sharpe(oof["pnl"])) < 1.2                                                 # three standard errors of six years without an edge


def one_lot_a_day(days, bps, usd):
    """Lots and daily P&L of a book that closes one lot of `usd` dollars every session, held five sessions, 8 bp of cost."""
    pnl = np.asarray(bps) * usd / 1e4
    lots = pd.DataFrame({"pnl": pnl, "gross_pnl": pnl + 8.0 * usd / 1e4, "notional": np.broadcast_to(np.asarray(usd, float), len(days)), "hold": 5 * 390.0,
                         "entry_date": days - pd.Timedelta(days=7), "exit_date": days, "stock": 0})
    return lots, pd.DataFrame({"date": days, "pnl": pnl, "pnl_before_costs": lots["gross_pnl"], "cost": 8.0 * usd / 1e4, "gross": 5.0 * usd})


def test_scorecard_error_is_the_newey_west_error_of_the_ratio():
    rng = np.random.default_rng(3)
    days = nyse.trading_days("2023-01-03", "2023-12-29")
    lots, daily = one_lot_a_day(days, np.convolve(rng.normal(5, 80, len(days) + 9), np.ones(10) / 3, "valid"), np.exp(rng.normal(11, 1, len(days))))
    lots = lots[rng.random(len(lots)) < 0.6]                                              # sessions without an exit count in the lags
    card = card_mod.compute_scorecard(lots, daily, 20)
    p, n = (lots.groupby("exit_date")[c].sum().reindex(days, fill_value=0.0).to_numpy() for c in ("pnl", "notional"))
    u, G = p - p.sum() / n.sum() * n, len(lots)
    var = sum(max(0.0, 1.0 - abs(i - j) / 21.0) * u[i] * u[j] for i in range(len(u)) for j in range(len(u)))
    want = math.sqrt(G / (G - 1)) * math.sqrt(max(var, (u * u).sum())) / n.sum() * 1e4
    assert card["expectancy_bps_se_nw"] == pytest.approx(want, rel=1e-9) and want > 1.5 * card["expectancy_bps_se"]


def test_error_matches_the_spread_of_the_expectancy_over_many_histories():
    """Lots that overlap for ten sessions share price moves: the plain standard error of the daily bps is about a third of the truth."""
    rng = np.random.default_rng(4)
    days = nyse.trading_days("2022-01-03", "2023-12-29")
    cards = [card_mod.compute_scorecard(*one_lot_a_day(days, np.convolve(rng.normal(0, 25, len(days) + 9), np.ones(10), "valid"), 1e5), 20) for _ in range(120)]
    truth = np.std([c["expectancy_bps"] for c in cards], ddof=1)
    assert 0.75 < np.mean([c["expectancy_bps_se_nw"] for c in cards]) / truth < 1.25
    assert np.mean([c["expectancy_bps_se"] for c in cards]) / truth < 0.45


def test_the_rule_takes_the_larger_book_when_the_difference_is_noise():
    import sizing_select as ss
    days = nyse.trading_days("2022-01-03", "2022-12-30")
    waves = np.repeat(np.random.default_rng(5).normal(0, 60, len(days) // 10 + 1), 10)[:len(days)]       # ten sessions share a move
    small, large = one_lot_a_day(days, 30 + waves, 1e5), one_lot_a_day(days, 25 + waves, 2e5)
    cards = [{**card_mod.compute_scorecard(*book, 20), "label": name} for name, book in (("small", small), ("large", large))]
    pool = ss.Pool([sc.make_config("fixed", base_usd=u) for u in (1e5, 2e5)], [b[1] for b in (small, large)], [b[0] for b in (small, large)])
    r, s = card_mod.pick_setting(cards), ss.select(pool, [2022])
    assert r["pick"]["label"] == "large" and s["pool_pick"] == 1
    assert r["pick_old_se"] == "small" and s["pool_pick_old_se"] == 0                    # the old rule's pick is kept next to it


# ------------------------------------------------------------------------------------------------
# MV2S-08  theta is a threshold on the signal, not on the signal times the position size
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("b", [0.0001, 0.02])                                             # a unit of signal = 0.01% or 2% of the daily volume
def test_sizing_applies_theta_to_the_unscaled_signal(own_market, b):
    pd.DataFrame(event_rows("A", "2024-12", "2024-12-02 17:00", 1.0)).to_parquet(own_market / "events.parquet", index=False)
    new_process()
    mkt, prep = bt.Market(*DEV), bt.load_prepared("hedged")
    cfg = sc.make_config("adv", b=b, W="5", tier=0.10, part_cap=0.05, k_stop=100.0, theta=0.5, period=DEV)
    res, _, used = sc.run_config_arrays(mkt, prep, cfg, "kwargs")
    z = np.array([inv.decayed_signal(prep, ts, {}).get(("A", "MGM"), 0.0) for ts in mkt.step_ts])
    assert (z > 0.5).sum() > 40 and ((z > 0) & (z < 0.5)).sum() > 10
    net = res["diag"]["net"][:, 0]
    assert np.array_equal(net != 0, z >= 0.5)
    assert net[z >= 0.5] == pytest.approx((z * b * used.adv_steps[:, 0])[z >= 0.5])


# ------------------------------------------------------------------------------------------------
# MV2S-03, MV2S-04  the sizing search runs on Linux, without an old deadline, and says what its walk-forward has seen
# ------------------------------------------------------------------------------------------------
@pytest.fixture
def quick_search(market, search, monkeypatch, tmp_path):
    """The whole search on invented results: one lot a day, an expectancy that falls with the size, a small gain from E3."""
    days = nyse.trading_days("2021-01-04", "2024-12-31")                                 # one walk-forward year: 2024
    noise = np.random.default_rng(6).normal(0, 60, len(days))
    monkeypatch.setattr(data, "sessions", lambda: pd.DataFrame({"date": days}))
    monkeypatch.setattr(search, "adv_check_text", lambda: (pd.DataFrame(), ""))
    monkeypatch.setattr(search.sr, "refine_axes", lambda pick, tried: {k: [v] for k, v in pick.items()})

    def run_and_cache(cfg, cache_dir=None):
        usd = cfg["b"] * 1e8 if cfg["kind"] == "adv" else cfg["base_usd"]
        lots, daily = one_lot_a_day(days, noise + 30 - 4 * math.log2(usd / 1e5) + 30 * cfg["e3"], usd)
        sc.write_cache(cfg, daily, {"fill_rate": 1.0, "max_part": 0.01, "n_fills": 1, "n_unfilled": 0, "traded_usd": 1.0, "cost_bps": 8.0, "seconds": 40.0}, cache_dir, lots)
        return {"hash": sc.config_hash(cfg), "label": sc.label(cfg), "status": "done", "seconds": 40.0}

    monkeypatch.setattr(sc, "run_and_cache", run_and_cache)

    def run(*args):
        a = search.parse_args(["--workers", "1", "--force-workers", "--max-rounds", "1", "--max-alt", "1", "--start", "2021-01-04",
                               "--cache-dir", str(tmp_path / "cache"),
                               "--grid-json", '{"b": [0.1, 0.5], "W": ["5"], "tier": [2, 5], "part_cap": [5]}', "--fixed-json", "[50000, 100000]",
                               "--out-dir", str(tmp_path / "out"), *args])
        if a.describe_2025:
            return search.describe_2025(search.Ctx(a))
        state = search.search(search.Ctx(a))
        return state, pd.read_csv(tmp_path / "out" / "final_judgement.csv"), pd.read_csv(tmp_path / "out" / "results_all.csv")
    return run


def test_sizing_search_runs_on_linux_and_has_no_old_deadline(search):
    """MV2S-03: a deadline of October 2026 was the default, so a run after it silently dropped most of its grid."""
    assert search.parse_args([]).deadline == "none" and 0.05 < search.available_gb() < 1e5


def test_sizing_search_says_what_its_walk_forward_has_seen(quick_search, tmp_path):
    """MV2S-04: the exit setting is picked on all development years, so the years of the walk-forward are not out of sample for it."""
    def walk(judge):
        return [w for w in judge["what"] if w.startswith("pick procedure, walk-forward")]

    state, judge, table = quick_search("--deadline", "none")
    assert state["final_exit"][2] is True and not state["dropped"]                       # E3 was chosen, on all development years
    assert len(walk(judge)) == 1 and "exit setting picked on ALL dev years" in walk(judge)[0] and "OUT OF SAMPLE" not in walk(judge)[0]
    text = (tmp_path / "out" / "REPORT.md").read_text(encoding="utf-8")
    assert "(out of sample for the size only:" in text and "out-of-sample)" not in text and "2021 and 2022 folds" not in text
    assert "picks are honest (they use only earlier years; the exit setting does not)" in text
    luck = 252 / (len(nyse.trading_days("2021-01-04", "2024-12-31")) - 1)                 # ML-1: the variance of a skill-less Sharpe, per year
    assert table["dev_sharpe"].var() > 2 * luck                                          # trials of unlike sizes and exits differ by more
    assert state["sr0_annual"] == pytest.approx(overfit.expected_max_sharpe(state["n_trials"], luck))
    _, judge, _ = quick_search("--deadline", "none", "--no-exits")                       # no searched exit: out of sample indeed
    assert "OUT OF SAMPLE" in walk(judge)[0] and "(out of sample)" in (tmp_path / "out" / "REPORT.md").read_text(encoding="utf-8")


def test_sizing_search_with_a_deadline_drops_settings_and_keeps_the_references(quick_search):
    """MV2S-03: ranking the settings to drop stopped with an error at the first fixed-dollar reference."""
    soon = (pd.Timestamp.now() + pd.Timedelta(minutes=6)).isoformat()
    state, _, table = quick_search("--deadline", soon, "--sec-per-config", "60", "--no-exits")       # time for three runs
    assert (table["kind"] == "fixed").sum() == 2 and (table["kind"] == "adv").sum() >= 1 and "lowest-priority configs dropped" in state["dropped"][0]


@pytest.mark.parametrize("change", ["the engine", "the setting"])
def test_sizing_report_leaves_out_a_2025_description_of(quick_search, monkeypatch, tmp_path, change):
    """MV2S-01: the one-time 2025-26 numbers are kept in a file, and a later search put them into its report whatever they belonged to."""
    def report(*args):
        quick_search("--deadline", "none", "--no-exits", *args)
        return (tmp_path / "out" / "REPORT.md").read_text(encoding="utf-8")

    title = "run once, NOT a test"
    assert title not in report() and title in report("--describe-2025") and title in report()          # nothing has changed: still shown
    if change == "the engine":
        monkeypatch.setattr(sc, "engine", lambda: "after a repair")
    text = report() if change == "the engine" else report("--theta", "0.5")
    assert title not in text and "run --describe-2025 again" in text
    assert title in report("--describe-2025", *(() if change == "the engine" else ("--theta", "0.5")))


# ------------------------------------------------------------------------------------------------
# ML-4  the sentences of the ML summary come from the numbers
# ------------------------------------------------------------------------------------------------
@pytest.fixture
def ml_summary(market, monkeypatch, tmp_path):
    """write_summary() on invented saved runs; sharpe(period, is_ml) = the true yearly Sharpe ratio before noise. Returns its text."""
    monkeypatch.setattr(overfit, "SCRATCH_DIR", tmp_path)
    monkeypatch.setattr(mb, "OUT_DIR", tmp_path)
    monkeypatch.setattr(mb, "RUN_DIR", tmp_path / "runs")
    monkeypatch.setattr(mb, "log", quiet)
    monkeypatch.setattr(mb, "THETAS", (0.0, 0.25))
    monkeypatch.setattr(mb, "EMA_THETAS", (0.0,))
    (tmp_path / "runs").mkdir()
    rng = np.random.default_rng(0)
    days = {"dev": pd.bdate_range("2021-01-04", "2024-12-31"), "test": pd.bdate_range("2025-01-01", "2026-09-30")}
    common = {p: rng.standard_normal(len(d)) for p, d in days.items()}

    def save(sp, sharpe):
        d, name, is_ml = days[sp["period"]], mb.name_of(sp), sp["kind"] == "ml" and sp["cfg"] != "base_default"
        pnl = 1000 * (sharpe(sp["period"], is_ml) / math.sqrt(252) + 0.9 * common[sp["period"]] + 0.4 * rng.standard_normal(len(d)))
        row = dict(name=name, kind=sp["kind"], period=sp["period"], source=sp.get("source", "events"), panel=sp.get("panel", ""), uni=sp.get("uni", ""),
                   cfg=sp.get("cfg", ""), H=sp.get("H", 0), variant=sp.get("variant", "unhedged"), theta=sp["theta"], stops=bool(sp["stops"]),
                   gain_src=sp.get("gain", "dev"), ema=float(sp.get("ema") or 0.0), seconds=1.0, steps_missing_pred=0, mean_abs_z=0.6, sharpe_net=bt.sharpe(pnl),
                   sharpe_before_costs=bt.sharpe(pnl + 100), net_pnl=pnl.sum(), pnl_before_costs=(pnl + 100).sum(), trade_costs=100.0 * len(d),
                   cost_bps_of_traded=8.0, max_dd_usd=bt.max_drawdown(pnl), ann_return_on_cap=pnl.mean() * 252 / 1e6, avg_gross=5e5,
                   turnover_x_gross_per_year=50.0, fills=int(rng.integers(1000, 5000)), lot_hit_rate=0.5, net_exposure_usd_mean=0.0)
        if hasattr(mb, "_key"):
            row["key"] = mb._key(sp)
        np.savez(tmp_path / "runs" / f"{name}.npz", date=d.values.astype("datetime64[D]").astype(np.int64), pnl=pnl, pnl_before_costs=pnl + 100,
                 gross=np.full(len(d), 5e5), cost=np.full(len(d), 100.0))
        (tmp_path / "runs" / f"{name}.json").write_text(json.dumps(row), encoding="utf-8")

    def summary(sharpe):
        for sp in mb.dev_specs():
            save(sp, sharpe)
        for sp in mb.test_specs(mb.select_ml()):
            save(sp, sharpe)
        mb.write_summary()
        return (tmp_path / "summary.txt").read_text(encoding="utf-8")
    return summary


@pytest.mark.parametrize("case, dev, test, answer", [
    ("better", 3.0, 3.0, "YES, the machine-learning signal beats"),
    ("better on dev only", 3.0, -3.0, "NOT CONFIRMED"),
    ("worse", -3.0, -3.0, "significantly worse than the simple decayed rule"),
    ("equal", 0.0, 0.0, "not distinguishable from zero")])
def test_ml_summary_answers_from_the_numbers(ml_summary, case, dev, test, answer):
    text = ml_summary(lambda period, is_ml: (dev if period == "dev" else test) if is_ml else 0.0)
    line = next(x for x in text.splitlines() if x.startswith("PLAIN ANSWER"))
    assert answer in line
    assert "WARNING: rule A and the thresholds" in text                                  # no walk-forward choice belongs to the invented market


# ------------------------------------------------------------------------------------------------
# ML-1, ML-12  deflated Sharpe ratio: only luck raises the benchmark, and overlapping returns count less
# ------------------------------------------------------------------------------------------------
def deflated_by_hand(r, n, n_min, trials):
    """Chance that the true Sharpe ratio of r is above the best of `trials` skill-less ones, each seen over n_min returns."""
    sr, skew, kurt, g = r.mean() / r.std(ddof=1), stats.skew(r), stats.kurtosis(r, fisher=False), 0.5772156649015329
    best = math.sqrt(1 / (n_min - 1)) * ((1 - g) * stats.norm.ppf(1 - 1 / trials) + g * stats.norm.ppf(1 - 1 / (trials * math.e)))
    return stats.norm.cdf((sr - best) * math.sqrt(n - 1) / math.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr * sr))


def test_ml_trials_are_deflated_by_luck_only_and_by_independent_returns(monkeypatch):
    """Trials from very bad to good on four stocks that rise; the return of a session shares a part with the next one."""
    monkeypatch.setattr(ml, "N_PBO_BLOCKS", 4)                                           # not tested here, slow
    n, rng = 500, np.random.default_rng(8)
    e = rng.standard_normal((n + 1, 4))
    y = 0.25 + e[:-1] + 0.5 * e[1:]                                                       # correlation of neighbours 0.4
    signs = np.array([[1 if j < k % 5 else -1 for j in range(4)] for k in range(len(ml.CONFIGS))])
    df = pd.DataFrame({"sidx": np.repeat(np.arange(n), 4), "date": np.repeat(pd.bdate_range("2021-01-04", periods=n), 4), "kill": 0, "fold": 0, "y1": y.ravel()})
    preds = {c: np.tile(s, n) * rng.uniform(1, 2, 4 * n) for c, s in zip(ml.CONFIGS, signs)}
    rows, mat = ml.evaluate_family("stock", 1, df, preds, 5, np.tile(np.arange(4), n), 4)
    out = ml.add_deflation(rows, {("stock", 1): mat}, 60)
    worth = [n / (1 + 2 * max(np.corrcoef(r[:-1], r[1:])[0, 1], 0)) for r in mat.T]
    assert max(worth) < 0.7 * n and np.var([r["sr_period"] for r in out], ddof=1) > 20 / n                 # both corrections matter here
    for row, r, w in zip(out, mat.T, worth):
        assert row["dsr"] == pytest.approx(deflated_by_hand(r, w, min(worth), 60), rel=1e-6, abs=1e-12)
        assert row["psr0"] == pytest.approx(deflated_by_hand(r, w, 1e99, 60), rel=1e-6, abs=1e-12)       # against zero
    assert max(r["dsr"] for r in out) > 0.95


def test_the_walkforward_deflation_counts_luck_only():
    rng = np.random.default_rng(9)
    x, trials = 0.12 + rng.standard_normal(1500), np.concatenate([rng.normal(-0.15, 0.03, 72), rng.normal(0.05, 0.03, 72)])     # hedged and unhedged
    got = wf.dsr_block(x, trials, len(trials))
    assert got["dsr"] == pytest.approx(deflated_by_hand(x, 1500, 1500, 144)) and got["dsr"] > 0.9
    assert got["dsr_uncapped"] < 0.1                                                     # what the study reported before


# ------------------------------------------------------------------------------------------------
# MV2S-02, MV2S-07, MV2S-11  the bracket study
# ------------------------------------------------------------------------------------------------
def bracket_row(side, event="A:x", d=0.03, entry_px=50.0, exit_px=47.0):
    """MGM from Monday to Thursday; three sessions."""
    entry, exit_ = (pd.Timestamp(t, tz=NY).tz_convert("UTC") for t in ("2024-12-09 10:01", "2024-12-12 10:00"))
    return dict(event_id=event, stock="MGM", source="A", side=side, k=1.0, h_kind="3s", h_sessions=3, entry_ts=entry, exit_ts=exit_, decision_ts=entry,
                entry_session=pd.Timestamp("2024-12-09"), d=d, outcome="target", gross_ret=side * (exit_px / entry_px - 1), bars_to_exit=1170,
                entry_px=entry_px, exit_px=exit_px)


def test_bracket_books_dividends_and_the_borrow_of_a_short(market, monkeypatch):
    """A $3 dividend on a $50 stock: the price falls by it, so neither side has earned anything, and the short pays its borrow."""
    monkeypatch.setattr(bt, "_dividends", lambda: pd.DataFrame({"ticker": "MGM", "date": pd.to_datetime(["2024-12-09", "2024-12-11", "2024-12-13"]),
                                                                "dividend": [9.0, 3.0, 9.0]}))          # the first and the last fall outside the trade
    out = bracket.simulate(pd.DataFrame([bracket_row(1, "A:long"), bracket_row(-1, "A:short")]), bracket.Market(), fixed_usd=20_000.0)
    out = out.set_index("event_id")
    assert out.loc["A:long", "gross_pnl"] == pytest.approx(0.0, abs=1e-6)
    assert out.loc["A:short", "gross_pnl"] == pytest.approx(-20_000 * 0.005 * 3 / 365)
    assert (out["pnl"] - out["gross_pnl"] + out["cost"]).abs().max() < 1e-9


class FlatMarket:
    """Costs a + b sqrt(dollars) a side, 25 million dollars of volume a day in each stock, no dividends."""
    a, b = 0.0005, 0.00075 / math.sqrt(1e5)

    def one_way_frac(self, stock, ts, usd, done=0.0): return self.a + self.b * math.sqrt(usd)
    def adv_on(self, session): return pd.Series(2.5e7, index=STOCKS)
    def carry_frac(self, *a): return 0.0


def test_best_size_variant_trades_what_the_registered_rule_drops():
    """The registered rule jumps from $100,000 to half-Kelly of the whole book, where the impact eats the edge, and then does not trade."""
    mkt, p, d = FlatMarket(), 0.58, 0.0243
    cost = lambda usd: 2 * mkt.one_way_frac("MGM", None, usd)  # noqa: E731
    old, new = (rule(p, d, cost, 2.5e7, 1.25e6) for rule in (bracket.plan_size, bracket.plan_best_size))
    assert old["cleared"] and not old["trade"] and new["trade"]
    sizes = np.geomspace(1e3, 1e7, 200_001)
    profit = sizes * ((2 * p - 1) * d - 2 * mkt.a - 2 * mkt.b * np.sqrt(sizes))
    assert new["size"] == pytest.approx(sizes[profit.argmax()], rel=1e-3)
    assert bracket.plan_best_size(p, d, cost, 2.5e7, 5e4)["size"] == 5e4                  # the room left in the stock still binds
    assert not bracket.plan_best_size(0.51, d, cost, 2.5e7, 1.25e6)["trade"]             # no edge after cost
    for bad in ((math.nan, d), (p, math.nan)):                                            # nothing is known: no trade, as in the registered rule
        assert not any(rule(*bad, cost, 2.5e7, 1.25e6)["trade"] for rule in (bracket.plan_size, bracket.plan_best_size))


def test_payoff_ratio_turns_a_win_rate_into_the_mean_return():
    """Random walks with a small drift up or down; at a distance of 1 or 1.5 expected moves 41% or 76% of the brackets run out of time."""
    moves = np.random.default_rng(4).normal(0, 1 / math.sqrt(150), (20_000, 150))
    for d in (0.5, 1.0, 1.5):
        up, down = [], []
        for drift, out in ((0.2, up), (-0.2, down), (0.0, [])):
            x = np.cumsum(moves + drift / 150, axis=1)
            at_ = np.where((np.abs(x) >= d).any(axis=1), (np.abs(x) >= d).argmax(axis=1), 149)
            r = x[np.arange(len(x)), at_]
            out += [r.mean(), 2 * (r > 0).mean() - 1]
        ratio = bracket.payoff_ratio(pd.DataFrame({"gross_ret": r, "d": d}))               # the outcomes without a drift
        assert ratio * d == pytest.approx((up[0] - down[0]) / (up[1] - down[1]), rel=0.03)
    assert bracket.payoff_ratio(pd.DataFrame({"gross_ret": [0.02, -0.02, 0.03], "d": [0.02, 0.02, 0.03]})) == pytest.approx(1.0)


def test_payoff_variant_uses_what_a_win_really_pays():
    """Brackets that time out pay half their distance here: 0.54 is above the hurdle at the full distance and below the true one."""
    rows, mkt = pd.DataFrame([bracket_row(-1, d=0.05, exit_px=48.75)]), FlatMarket()
    mkt.b = 0.0
    mkt.a = 0.0015
    plain = bracket.simulate(rows, mkt, p=pd.Series([0.54])).iloc[0]
    half = bracket.simulate(rows, mkt, p=pd.Series([0.54]), payoff=pd.Series([0.5])).iloc[0]
    assert plain["trade"] and plain["hurdle"] == pytest.approx(0.5 + 0.003 / 0.1)
    assert not half["trade"] and half["hurdle"] == pytest.approx(0.5 + 0.003 / 0.05)


def test_bracket_study_looks_at_earlier_years_only_and_deflates_by_luck_only(monkeypatch, tmp_path):
    """The whole study on invented brackets: the score s1 knows something, s2 nothing; four in ten brackets run out of time."""
    rng, rows = np.random.default_rng(2), []
    for i, day in enumerate(nyse.trading_days("2021-01-04", "2024-12-20")):
        s1, timeout, ts = rng.random(), rng.random() < 0.4, pd.Timestamp(day).tz_localize(NY).tz_convert("UTC") + pd.Timedelta(hours=10)
        up = rng.random() < 0.3 + 0.4 * s1
        ret = 0.03 * (1 if up else -1) * (0.3 if timeout else 1.0)
        rows += [dict(event_id=f"A:{i}", stock=STOCKS[i % 4], source="A", side=1, k=1.0, h_kind=h, h_sessions=3, entry_ts=ts, decision_ts=ts,
                      exit_ts=ts + pd.Timedelta(hours=5), entry_session=pd.Timestamp(day), d=0.03, outcome="timeout" if timeout else "target" if up else "stop",
                      gross_ret=ret, r_mult=ret / 0.03, bars_to_exit=300, entry_px=50.0, exit_px=50.0 * (1 + ret), s1=s1, s2=rng.random(), s1_agree=True, win=float(up))
                 for h in ("3s", "plan")]
    pd.DataFrame(rows).assign(stamp=bracket.labels.stamp()).to_parquet(tmp_path / "labels.parquet")
    mkt = FlatMarket()
    mkt.adv, mkt.sess = pd.DataFrame(), pd.Series(nyse.trading_days("2021-01-04", "2024-12-31"))
    for name, val in (("HERE", tmp_path), ("LABELS", tmp_path / "labels.parquet"), ("SIZING_REPORT", tmp_path / "none"),
                      ("Market", lambda: mkt), ("add_scores", lambda lab: lab)):
        monkeypatch.setattr(bracket, name, val)
    seen, real = [], bracket.payoff_ratio
    monkeypatch.setattr(bracket, "payoff_ratio", lambda r: seen.append(r["exit_ts"].max()) or real(r))
    res = bracket.run(skip_boot=True, log=quiet)
    assert len(seen) == 4 * 3 and all(last < pd.Timestamp(f"{year}-01-01", tz=NY) for last, year in zip(seen, bracket.TEST_YEARS * 4))      # 4 variants
    extra = pd.read_csv(tmp_path / "scorecards_extra_sizing.csv")
    assert extra.groupby("label")["sizing"].apply(list).tolist() == [["registered", "best_size", "payoff"]] * 4
    trials, dsr = res["cards"]["dsr_sr_daily"].fillna(0.0), res["dsr"]
    assert dsr["var_trial_sr_daily"] == pytest.approx(1 / (res["cards"]["dsr_n"].iloc[0] - 1)) and trials.var() > dsr["var_trial_sr_daily"]
    assert dsr["dsr"] > dsr["dsr_uncapped"]
