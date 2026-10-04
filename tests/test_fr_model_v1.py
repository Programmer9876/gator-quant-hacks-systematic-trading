"""Independent verifier spot checks for model v1 (round 1). Reads the builder's outputs; edits nothing.

Run from the project root:  python -m pytest tests/test_fr_model_v1.py -q
"""
import json
import math
from pathlib import Path

import src  # noqa: F401  (memory guard first)
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DEV_END = pd.Timestamp("2024-12-31")
FEAT = ROOT / "data/ml/features_monthly.csv"
PRED = ROOT / "results/tables/model_v1_predictions.csv"
TRIALS = ROOT / "results/tables/model_v1_trials.csv"
OVERFIT = ROOT / "results/tables/model_v1_overfit.csv"
FROZEN = ROOT / "results/frozen_model_v1.json"


@pytest.fixture(scope="module")
def feat():
    return pd.read_csv(FEAT, low_memory=False)


@pytest.fixture(scope="module")
def pred():
    return pd.read_csv(PRED, low_memory=False)


@pytest.fixture(scope="module")
def frozen():
    return json.loads(FROZEN.read_text())


def test_features_public_before_decision(feat):
    """Every non-missing feature value on a development row was public before its decision day
    (date-only public dates must be strictly earlier: D3 17:00 ET rule)."""
    dec = pd.to_datetime(feat["decision_ts"])
    dev = dec <= DEV_END
    bad = []
    # cny_month is a calendar dummy known years ahead (not in any F0-F5 set); its stamp = decision day.
    for pc in [c for c in feat.columns if c.endswith("__public") and c != "cny_month__public"]:
        base = pc[: -len("__public")]
        pub = pd.to_datetime(feat[pc], errors="coerce", utc=True).dt.tz_localize(None)
        has_val = feat[base].notna() if base in feat.columns else pd.Series(True, index=feat.index)
        late = dev & has_val & pub.notna() & (pub.dt.normalize() >= dec.dt.normalize())
        missing_pub = dev & has_val & pub.isna() & (base in feat.columns)
        if late.any():
            bad.append((pc, "late", int(late.sum())))
        if missing_pub.any():
            bad.append((pc, "value without public date", int(missing_pub.sum())))
    assert not bad, bad


def test_holdout_proxy_target_blank(feat):
    """FX-D7: no proxy label on rows outside the development window."""
    te = pd.to_datetime(feat["target_end"])
    hold = te > DEV_END
    assert hold.any()
    assert feat.loc[hold, "target_proxy"].isna().all()


def test_predictions_dev_only(pred):
    dec = pd.to_datetime(pred["decision_ts"])
    te = pd.to_datetime(pred["target_end"])
    assert (dec <= DEV_END).all()
    assert (te[pred["y"].notna()] <= DEV_END).all()


def test_purge_embargo_min_train_recount(pred):
    """A model prediction exists only when >= 36 rows with a realised target ended more than 30 days
    before the decision day (recounted here from the predictions table)."""
    errs = []
    for tid, g in pred.loc[~pred["trial_id"].str.startswith("B")].groupby("trial_id"):
        g = g.sort_values("decision_ts")
        dec = pd.to_datetime(g["decision_ts"]).to_numpy()
        te = pd.to_datetime(g["target_end"]).to_numpy()
        ok_y = g["y"].notna().to_numpy()
        n_train = np.array([int((ok_y & (te + np.timedelta64(30, "D") < d)).sum()) for d in dec])
        has_pred = g["pred"].notna().to_numpy()
        if (has_pred & (n_train < 36)).any():
            errs.append((tid, "pred with < 36 eligible train rows"))
        if (~has_pred & (n_train >= 36)).any():
            errs.append((tid, "missing pred although >= 36 eligible"))
    assert not errs, errs[:10]


def test_position_z_past_only(pred):
    """The position z of month i uses only predictions before i: shifting a later prediction must not
    change it. Checked by recomputing z of the first in-window month from earlier preds only, with the
    primary exclusion list from the trainer."""
    from src import step7_train as st
    md = st.load_model_data_dev()
    excl = set(map(str, st.variant_z_exclude_months("primary", md)))
    g = pred.loc[pred["trial_id"] == "gbm_F1c"].sort_values("decision_ts").reset_index(drop=True)
    months = g["data_month"].astype(str)
    i = int(np.flatnonzero(g["in_window"].astype(bool).to_numpy())[0])
    hist = g.loc[:i - 1]
    hist = hist.loc[~months.loc[:i - 1].isin(excl) & hist["pred"].notna(), "pred"].to_numpy(float)
    z = (g.loc[i, "pred"] - hist.mean()) / hist.std(ddof=1)
    assert len(hist) >= 12
    assert math.isclose(z, g.loc[i, "z"], rel_tol=1e-6, abs_tol=1e-9)


def test_common_window(pred):
    t = pd.read_csv(TRIALS)
    ok = t.loc[t["status"] == "ok"]
    assert ok["window_first_month"].nunique() == 1 and ok["n_obs"].nunique() == 1
    n = int(ok["n_obs"].iloc[0])
    w = pred.loc[pred["in_window"].astype(bool)].groupby("trial_id").size()
    assert (w == n).all()


def test_dsr_recomputed_with_library(pred):
    """DSR of the best primary model, recomputed from its window P&L with overfit.deflated_sharpe_ratio
    and the dev-only monthly trial universe from runs.csv."""
    from src.lib import overfit
    from src.step7_train import monthly_trial_stats
    stats = monthly_trial_stats(ROOT / "results/runs.csv")
    of = pd.read_csv(OVERFIT).set_index("trial_id")
    assert stats.n_trials == int(of.loc["gbm_F1c", "dsr_n_trials"]) == 149
    g = pred.loc[(pred["trial_id"] == "gbm_F1c") & pred["in_window"].astype(bool), "pnl"].astype(float)
    sr = g.mean() / g.std(ddof=1) * math.sqrt(12)
    res = overfit.deflated_sharpe_ratio(sr, len(g), float(g.skew()), float(g.kurt()) + 3.0, stats.sharpes,
                                        periods_per_year=12)
    assert math.isclose(res.dsr, of.loc["gbm_F1c", "dsr"], rel_tol=1e-6, abs_tol=1e-9)
    runs = pd.read_csv(ROOT / "results/runs.csv", low_memory=False)
    s7 = runs.loc[runs["step"] == "step7_train", "sample"].fillna("").astype(str)
    assert s7.str.startswith("dev").all()


def test_pbo_orientation():
    """overfit.pbo: a column that is truly best everywhere gives PBO near 0; pure noise near 0.5."""
    from src.lib import overfit
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 1, (48, 10))
    good = noise.copy()
    good[:, 0] += 1.5
    assert overfit.pbo(good, S=8).pbo < 0.1
    vals = [overfit.pbo(np.random.default_rng(k).normal(0, 1, (48, 10)), S=8).pbo for k in range(10)]
    assert 0.25 < float(np.mean(vals)) < 0.75


def test_frozen_selections(frozen):
    import hashlib
    assert hashlib.sha256(FEAT.read_bytes()).hexdigest() == frozen["features_csv_sha256"]
    assert frozen["dev_end"] == "2024-12-31"
    variants = {s["variant"] for s in frozen["selections"]}
    assert variants == set(frozen["engine_config_by_variant"])
    for s in frozen["selections"]:
        if s["kind"] == "model":
            assert s["model_config"]["embargo_days"] == 30 and s["model_config"]["min_train"] == 36
        if s.get("feature_set") == "F5":
            assert "cji_apriori_excess_natl_z" in s["feature_cols"]
            assert "cji_excess_natl_z" not in s["feature_cols"]
        if s.get("feature_set") in ("F4", "F4c"):
            assert s["lookahead"]


def test_verdict_consistent(frozen):
    v = pd.read_csv(ROOT / "results/tables/model_v1_variants.csv")
    assert (v["verdict"] == "NOT_SHOWN").all()
    assert frozen["ml_beats_rules_primary"] == "NOT_SHOWN"
    first = (ROOT / "results/checkpoint_model_v1.md").read_text(encoding="utf-8").splitlines()[0]
    assert first.startswith("VERDICT: NOT SHOWN")
    of = pd.read_csv(OVERFIT)
    assert (of["dsr"].dropna() < 0.95).all()
