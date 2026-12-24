"""
Verifier tests for job ml_in_backtest (src/mft/ml_backtest.py).  Owner of this file: the round-1 verifier.

What is checked (independently of the builder's own selftest where possible):
  1. only out-of-fold predictions feed the dev runs; the 2025-26 runs use only the frozen/rolling test predictions
  2. two OOF folds re-fitted here from the saved dev feature tables reproduce oof_predictions.parquet
  3. the frozen 2025-26 model is reproduced from training rows chosen here by date (target window ends before 2025)
  4. the gain constant is the size ratio on dev rows only, and the z handed to the backtest is gain x prediction at the
     SAME decision minute (no shift)
  5. a dev run and a 2025-26 run re-executed into a temp folder equal the saved results (same backtest, same costs)
  6. saved run summaries agree with their daily P&L files and with the headline numbers in summary.txt
  7. the year-by-year walk-forward over the ML trials is recomputed here
Run: python -m pytest tests/test_mft_ml_in_backtest.py -q
"""
import src  # noqa: F401  (always first: memory guard)

import json

import numpy as np
import pandas as pd
import pytest

from src.mft import backtest as bt
from src.mft import features as F
from src.mft import ml
from src.mft import ml_backtest as mb

RUNS = mb.RUN_DIR
SEL = "dev__oof__spread-casino2__logit_c1e-3__h5__th2__s1"


def _json(name):
    return json.loads((RUNS / f"{name}.json").read_text())


@pytest.fixture(scope="module")
def runs():
    RUNS.stat()        # FileNotFoundError: skipped without the private files (tests/conftest.py)
    return mb.load_runs()


@pytest.fixture(scope="module")
def oof():
    return mb.add_ts_ns(pd.read_parquet(mb.ML_DIR / "oof_predictions.parquet"))


# ---------------------------------------------------------------------------------------------
# 1. which predictions feed which period
# ---------------------------------------------------------------------------------------------
def test_dev_uses_only_oof_and_test_never_oof(runs):
    dev_ml = runs[(runs["period"] == "dev") & (runs["kind"] == "ml")]
    test_ml = runs[(runs["period"] == "test") & (runs["kind"] == "ml")]
    assert len(dev_ml) > 0 and len(test_ml) > 0
    assert set(dev_ml["source"]) == {"oof"}
    assert set(test_ml["source"]) <= {"frozen", "rolling"}
    # every ML run had a prediction at every decision step (no silent zero-filling)
    assert (runs.loc[runs["kind"] == "ml", "steps_missing_pred"].fillna(0) == 0).all()


def test_oof_rows_inside_oof_window_and_assigned_to_a_fold(oof):
    assert oof["date"].min() >= pd.Timestamp(mb.DEV_OOF[0])
    assert oof["date"].max() <= pd.Timestamp(mb.DEV_OOF[1])
    assert (oof["fold"] >= 0).all()
    # fold k contains only rows on/after FOLD_STARTS[k] and before FOLD_STARTS[k+1]
    starts = pd.to_datetime(ml.FOLD_STARTS)
    for k, a in enumerate(starts):
        sub = oof[oof["fold"] == k]
        assert sub["date"].min() >= a
        if k + 1 < len(starts):
            assert sub["date"].max() < starts[k + 1]


@pytest.mark.parametrize("panel,cfg,H,fold_start", [("spread", "logit_c1e-3", 5, "2021-01-01"),
                                                     ("stock", "ridge_a1e4", 1, "2022-07-01")])
def test_oof_fold_refit_independent(oof, panel, cfg, H, fold_start):
    """Re-fit one fold here with training rows chosen by my own rule: target window (sidx .. sidx+H) ends at least
    1 session (embargo) before the fold's first session; predictions must equal the saved OOF ones."""
    if panel == "spread":
        tbl, feats, names = pd.read_parquet(F.SPREAD_FILE), F.model_feature_cols(), ["SPREAD"]
    else:
        tbl, feats, names = ml.add_dummies(pd.read_parquet(F.TABLE_FILE)), ml.stock_feature_list(), list(F.STOCKS)
    tbl = tbl.dropna(subset=F.model_feature_cols()).reset_index(drop=True)
    starts = pd.to_datetime(ml.FOLD_STARTS)
    k = list(starts).index(pd.Timestamp(fold_start))
    a, b = starts[k], starts[k + 1]
    t0 = int(tbl.loc[tbl["date"] >= a, "sidx"].min())
    y = tbl[f"y{H}"].to_numpy(float)
    tr = (tbl["sidx"].to_numpy() + H <= t0 - 2) & np.isfinite(y)
    te = ((tbl["date"] >= a) & (tbl["date"] < b)).to_numpy()
    assert tbl.loc[tr, "date"].max() < a
    kind, p = ml.CONFIGS[cfg]
    mine = ml.fit_predict(kind, p, tbl[tr], tbl[te], feats, f"y{H}")
    got = pd.Series(mine, index=pd.MultiIndex.from_frame(mb.add_ts_ns(tbl.loc[te, ["ts", "stock"]])[["ts_ns", "stock"]]))
    ref = oof[oof["stock"].isin(names)].set_index(["ts_ns", "stock"])[f"pred_{cfg}_h{H}"]
    j = ref.index.intersection(got.index)
    assert len(j) > 1000 and len(j) == int(te.sum())
    np.testing.assert_allclose(got.loc[j].to_numpy(float), ref.loc[j].to_numpy(float), atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------------------------
# 3. the frozen 2025-26 model
# ---------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def ext():
    st, sp, dates = mb.extended_tables()
    return st, sp, dates


def test_extended_tables_dev_part_equals_saved(ext):
    st, sp, _ = ext
    for new, f in ((st, F.TABLE_FILE), (sp, F.SPREAD_FILE)):
        old = pd.read_parquet(f).dropna(subset=F.model_feature_cols())
        nd = new[new["date"] <= F.DEV_END]
        m = old.merge(nd, on=["ts", "stock"], suffixes=("_o", "_n"))
        assert len(m) == len(old)
        for c in ("base_rule", "ret_1h_z", "dist_vwap_z", "log_hv", "sig_A_t6"):
            assert np.nanmax(np.abs(m[c + "_o"].to_numpy(float) - m[c + "_n"].to_numpy(float))) < 1e-9, c


@pytest.mark.parametrize("panel,cfg,H", [("spread", "logit_c1e-3", 5), ("stock", "gb_d3_i100", 5),
                                         ("stock", "ridge_a1e4", 1)])
def test_frozen_test_predictions_use_pre2025_rows_only(ext, panel, cfg, H):
    st, sp, dates = ext
    tbl, feats = (sp, F.model_feature_cols()) if panel == "spread" else (st, ml.stock_feature_list())
    first = int(tbl.loc[tbl["date"] >= pd.Timestamp("2025-01-01"), "sidx"].min())
    y = tbl[f"y{H}"].to_numpy(float)
    tr = (tbl["sidx"].to_numpy() + H <= first - 2) & np.isfinite(y)
    # the realised target of every training row must end before the first 2025 session
    assert pd.Timestamp(dates[int(tbl.loc[tr, "sidx"].max()) + H]) < pd.Timestamp("2025-01-01")
    te = (tbl["date"] >= pd.Timestamp("2025-01-01")).to_numpy()
    kind, p = ml.CONFIGS[cfg]
    mine = ml.fit_predict(kind, p, tbl[tr], tbl[te], feats, f"y{H}")
    fz = mb.add_ts_ns(pd.read_parquet(mb.OUT_DIR / "test_pred_frozen.parquet"))
    names = ["SPREAD"] if panel == "spread" else list(F.STOCKS)
    ref = fz[fz["stock"].isin(names)].set_index(["ts_ns", "stock"])[f"pred_{cfg}_h{H}"]
    got = pd.Series(mine, index=pd.MultiIndex.from_frame(mb.add_ts_ns(tbl.loc[te, ["ts", "stock"]])[["ts_ns", "stock"]]))
    j = ref.index.intersection(got.index)
    assert len(j) == len(ref) == len(got)
    np.testing.assert_allclose(ref.loc[j].to_numpy(float), got.loc[j].to_numpy(float), atol=2e-5 * max(1, np.abs(mine).max()))


def test_rolling_block0_equals_frozen():
    fz = pd.read_parquet(mb.OUT_DIR / "test_pred_frozen.parquet")
    ro = pd.read_parquet(mb.OUT_DIR / "test_pred_rolling.parquet")
    assert (fz[["ts", "stock"]].values == ro[["ts", "stock"]].values).all()
    b0 = (fz["date"] < pd.Timestamp("2025-07-01")).to_numpy()
    cols = [c for c in fz.columns if c.startswith("pred_")]
    assert np.array_equal(fz.loc[b0, cols].to_numpy(), ro.loc[b0, cols].to_numpy())
    # later blocks differ for fitted models (they are re-fitted), base rules do not
    assert not np.allclose(fz.loc[~b0, "pred_ridge_a1e4_h1"], ro.loc[~b0, "pred_ridge_a1e4_h1"])
    assert np.array_equal(fz.loc[~b0, "pred_base_default_h1"].to_numpy(), ro.loc[~b0, "pred_base_default_h1"].to_numpy())


# ---------------------------------------------------------------------------------------------
# 4. gain and z alignment
# ---------------------------------------------------------------------------------------------
def test_gain_is_dev_size_ratio(oof):
    g = mb.get_gains()
    for panel, uni in mb.VARIANTS:
        names = list(mb.UNIVERSE[uni]) if panel == "stock" else ["SPREAD"]
        sub = oof[oof["stock"].isin(names)]
        for cfg in mb.MODELS.values():
            for H in mb.HORIZONS:
                mine = sub["pred_base_default_h1"].abs().mean() / sub[f"pred_{cfg}_h{H}"].abs().mean()
                assert g[(panel, uni, cfg, H)] == pytest.approx(mine, rel=1e-12)


def test_z_is_gain_times_prediction_at_the_same_minute(oof):
    mkt = mb.get_market("dev")
    g = mb.get_gains()[("spread", "casino2", "logit_c1e-3", 5)]
    sp = oof[oof["stock"] == "SPREAD"].set_index("ts_ns")["pred_logit_c1e-3_h5"]
    want = g * sp.reindex(mkt.step_ns).to_numpy(float)          # exact-minute join, no shift
    assert np.isfinite(want).all()
    sig = mb.MLSignal(mkt, g * mb.raw_signal(mkt, oof, "spread", "casino2", "pred_logit_c1e-3_h5"), 2.0)
    exp = np.where(np.abs(want) >= 2.0, want, 0.0)
    np.testing.assert_array_equal(sig.Z[:, 0], exp)              # MGM long the spread
    np.testing.assert_array_equal(sig.Z[:, 1], exp)              # WYNN
    assert (sig.Z[:, 2:] == 0).all()                             # RRR, BYD not in casino2
    # the hook answers with that z at the decision minute and with nothing at any other minute
    k = int(np.nonzero(exp)[0][0])
    out = mb.inv.decayed_signal(sig, mkt.step_ts_list[k], None)
    assert out == {("ML", "MGM"): exp[k], ("ML", "WYNN"): exp[k]}
    assert mb.inv.decayed_signal(sig, mkt.step_ts_list[k] + pd.Timedelta(minutes=1), None) == {}
    # predictions are stamped at the decision minute itself (features use bars strictly before it)
    assert set(oof["slot_min"].unique()) <= set(range(30, 361, 30))


# ---------------------------------------------------------------------------------------------
# 5. re-execute runs into a temp folder
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("spec,name", [
    (mb.ml_spec("dev", "oof", "spread", "casino2", "logit_c1e-3", 5, 2.0, True), SEL),
    (mb.ml_spec("dev", "oof", "stock", "casino2", "ridge_a1e4", 5, 0.0, True), "dev__oof__stock-casino2__ridge_a1e4__h5__th0__s1"),
    (mb.ml_spec("test", "frozen", "spread", "casino2", "gb_d3_i100", 5, 0.0, True), "test__frozen__spread-casino2__gb_d3_i100__h5__th0__s1"),
    (mb.ml_spec("test", "frozen", "spread", "casino2", "logit_c1e-3", 5, 2.0, True), "test__frozen__spread-casino2__logit_c1e-3__h5__th2__s1"),
])
def test_rerun_matches_saved(tmp_path, monkeypatch, spec, name):
    monkeypatch.setattr(mb, "RUN_DIR", tmp_path)
    assert mb.name_of(spec) == name
    sm = mb.execute(spec)
    saved = _json(name)
    for c in ("fills", "net_pnl", "trade_costs", "max_dd_usd", "pnl_before_costs"):
        assert sm[c] == pytest.approx(saved[c], rel=1e-9, abs=1e-6), c
    if saved["fills"]:
        assert sm["sharpe_net"] == pytest.approx(saved["sharpe_net"], rel=1e-9)


def test_same_costs_and_backtest_control(runs):
    """With stops off the simple signal through the harness equals the simple rule exactly (costs included)."""
    a, b = _json("dev__simple_unhedged__th0__s0"), _json("dev__oof__stock-casino2__base_default__h1__th0__s0")
    for c in ("fills", "net_pnl", "trade_costs", "pnl_before_costs"):
        assert a[c] == pytest.approx(b[c], rel=1e-7), c   # float summation order of the decayed sum differs
    assert mb.CHOSEN == {"theta": 0.0, "k_stop": 1.5, "tier": 0.02, "part_cap": 0.02}
    chosen = json.loads((bt.OUT_DIR / "selection.json").read_text())["chosen"]
    assert {k: chosen[k] for k in mb.CHOSEN} == mb.CHOSEN and chosen["variant"] == "unhedged"


# ---------------------------------------------------------------------------------------------
# 6. saved numbers
# ---------------------------------------------------------------------------------------------
def test_run_json_agrees_with_daily_npz():
    files = sorted(RUNS.glob("*.json"))
    if not files:
        pytest.skip("no saved runs")
    for f in files:
        d = json.loads(f.read_text())
        z = np.load(RUNS / f"{d['name']}.npz")
        assert z["pnl"].sum() == pytest.approx(d["net_pnl"], rel=1e-6, abs=1e-3), d["name"]
        if d["fills"]:
            assert bt.sharpe(z["pnl"]) == pytest.approx(d["sharpe_net"], rel=1e-9, abs=1e-12), d["name"]


def test_headline_numbers(runs):
    dev = runs[runs["period"] == "dev"]
    t = dev[(dev["kind"] == "ml") & (dev["cfg"] != "base_default") & dev["stops"]]
    assert len(t) == 216
    at0 = t[(t["theta"] == 0) & (t["ema"] == 0)]
    assert len(at0) == 24 and (at0["sharpe_net"] > 0).sum() == 0
    assert round(at0["sharpe_net"].max(), 3) == -0.296 and round(at0["sharpe_net"].median(), 3) == -1.445
    assert round(at0["trade_costs"].mean()) == 406813
    best = t.loc[t["sharpe_net"].idxmax()]
    assert best["name"] == SEL and round(best["sharpe_net"], 3) == 0.690 and int(best["fills"]) == 732
    assert round(_json("dev__simple_unhedged__th0__s1")["sharpe_net"], 3) == -0.127
    assert round(_json("dev__oof__spread-casino2__base_default__h1__th0__s1")["sharpe_net"], 3) == 0.329
    # 2025-26: A equals the official v2 test of the chosen config; the selected ML frozen made no trade
    off = json.loads((bt.OUT_DIR / "test_result.json").read_text())
    a_test = _json("test__simple_unhedged__th0__s1")["sharpe_net"]
    assert a_test == pytest.approx(off["test_summary"]["sharpe_net"], rel=1e-9)
    assert round(a_test, 3) == -0.382
    assert _json("test__frozen__spread-casino2__logit_c1e-3__h5__th2__s1")["fills"] == 0
    assert len(list((mb.OUT_DIR / "superseded_first_pass").glob("dev__*__s1.npz"))) == 96


def test_zero_test_fills_are_genuine(oof):
    """No 2025-26 frozen |z| reaches theta 2 for the selected trial, while dev does (prediction scale shift)."""
    g = mb.get_gains()[("spread", "casino2", "logit_c1e-3", 5)]
    fz = pd.read_parquet(mb.OUT_DIR / "test_pred_frozen.parquet")
    zt = g * fz.loc[fz["stock"] == "SPREAD", "pred_logit_c1e-3_h5"].abs()
    zd = g * oof.loc[oof["stock"] == "SPREAD", "pred_logit_c1e-3_h5"].abs()
    assert zt.max() < 2.0 < zd.max()
    assert zt.mean() < zd.mean()


# ---------------------------------------------------------------------------------------------
# 7. walk-forward by year over the ML trials, recomputed
# ---------------------------------------------------------------------------------------------
def test_year_walk_forward_recomputed(runs):
    dev = runs[runs["period"] == "dev"]
    t = dev[(dev["kind"] == "ml") & (dev["cfg"] != "base_default") & dev["stops"]].reset_index(drop=True)
    daily = {n: mb.load_daily(n) for n in t["name"]}
    idx = daily[t["name"].iloc[0]].index
    assert all(s.index.equals(idx) for s in daily.values())
    parts = []
    for Y in range(2020, 2025):
        best, bs = None, -np.inf
        for n, s in daily.items():
            x = s[idx.year < Y].to_numpy()
            sr = x.mean() / x.std(ddof=1) if x.std(ddof=1) > 0 else np.nan
            if np.isfinite(sr) and sr > bs:
                best, bs = n, sr
        parts.append(daily[best][idx.year == Y])
    o = pd.concat(parts).to_numpy()
    assert round(bt.sharpe(o), 3) == 0.216
    assert round(o.sum()) == 39198
