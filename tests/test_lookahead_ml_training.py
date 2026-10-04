"""
Look-ahead audit, lens "ml_training" (results/lookahead_audit/ml_training.md).

Read-only checks of the Step 7 model pipeline: src/step7_features.py, src/step7_train.py,
src/ml/trainer_py.py, src/lib/overfit.py and the files they read / write (data/ml/*,
results/checkpoint_model_v0.md, results/runs.csv).

Two kinds of test live here:
  * normal tests  -- confirm a no-look-ahead property that HOLDS today (keep them green);
  * xfail(strict) -- demonstrate a finding LA-ml_training-<n> from the audit report. Each one
    fails today on purpose; when the owning job fixes the finding the test starts to pass,
    strict=True turns that XPASS into a failure, and the marker should then be removed.

Nothing here writes to the project: temporary files go to pytest's tmp_path only.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
FEATURES_CSV = ROOT / "data" / "ml" / "features_monthly.csv"
CASINO_INDEX_CSV = ROOT / "data" / "casino_plane" / "casino_jet_index_monthly.csv"
REGIME_MONTHLY_CSV = ROOT / "data" / "regime" / "regime_monthly.csv"
V0_RUN_DIR = ROOT / "data" / "ml" / "tmp" / "step7_v0"
V0_CHECKPOINT = ROOT / "results" / "checkpoint_model_v0.md"
DEV_END = pd.Timestamp("2024-12-31")


def _features() -> pd.DataFrame:
    if not FEATURES_CSV.exists():
        pytest.skip(f"{FEATURES_CSV} not built")
    return pd.read_csv(FEATURES_CSV)


def _dev_rows(f: pd.DataFrame) -> pd.DataFrame:
    dev = f["dev_sample"].astype(str).str.lower().isin(["true", "1"])
    return f[dev & (f["covid_flag"] != 1)].reset_index(drop=True)


# =============================================================================================
# Check (1): every feature value is public before the decision
# =============================================================================================
def test_every_feature_public_date_is_strictly_before_decision_day():
    """D3: a release is public at 17:00 ET on its public date and the decision is the 09:30 open,
    so a feature published ON the decision day is already too late. Only cny_month (a calendar
    fact known years ahead, stamped = decision_ts by convention) may sit on the decision day."""
    f = _features()
    dec = pd.to_datetime(f["decision_ts"])
    for col in [c for c in f.columns if c.endswith("__public")]:
        pub = pd.to_datetime(f[col].replace("", np.nan), errors="coerce")
        m = pub.notna()
        if col == "cny_month__public":
            assert (pub[m] <= dec[m]).all(), col
            continue
        bad = f.loc[m & (pub >= dec), "data_month"].tolist()
        assert not bad, f"{col}: public on/after the decision day for months {bad[:5]}"


def test_target_window_closes_before_the_next_decision():
    """Purging is only needed when a target window overlaps a later decision. In the real calendar
    target_end(t) is always before decision_ts(t+1) (gap >= 9 days), so even an embargo of 0 cannot
    put a still-open target into a later row's training set."""
    f = _features().copy()
    f["dec"] = pd.to_datetime(f["decision_ts"])
    f["te"] = pd.to_datetime(f["target_end"])
    f = f.sort_values("dec").reset_index(drop=True)
    gap = (f["dec"].iloc[1:].to_numpy() - f["te"].iloc[:-1].to_numpy()).astype("timedelta64[D]").astype(int)
    assert gap.min() >= 1
    assert (f["te"] > f["dec"]).all(), "a target must end after its own decision"


def test_dev_rows_end_on_or_before_dev_end():
    """D20: the WHOLE window of a development row (decision through target_end) is <= 2024-12-31."""
    f = _features()
    dev = f[f["dev_sample"].astype(str).str.lower().isin(["true", "1"])]
    assert (pd.to_datetime(dev["target_end"]) <= DEV_END).all()
    assert (pd.to_datetime(dev["decision_ts"]) <= DEV_END).all()


def test_expanding_z_features_are_unchanged_when_later_months_are_removed():
    """A past-only z-score of month t must not move when every month after t is deleted. Checked
    for the six aviation z-scores and both casino-jet-index (F4) z-scores, cutting at 2024-11."""
    from src import step7_features as F

    md = F.load_model_data()
    full = F.aviation_z_tables(md)
    cut = F.aviation_z_tables(md.loc[md.index <= "2024-11"])
    for k in full:
        diff = (full[k].loc[:"2024-11"] - cut[k]).abs().max()
        assert not (diff > 0), f"{k}: z changes when later months are removed ({diff})"
    if CASINO_INDEX_CSV.exists():
        ci = F.load_casino_jet_index(CASINO_INDEX_CSV)
        zf = F.casino_index_z_tables(ci, md["covid_flag"])
        zc = F.casino_index_z_tables(ci.loc[ci.index <= "2024-11"], md["covid_flag"])
        for k in zf:
            diff = (zf[k].loc[:"2024-11"] - zc[k]).abs().max()
            assert not (diff > 0), f"{k}: z changes when later months are removed ({diff})"


def test_vix_feature_is_an_unadjusted_level():
    """vix_prior_close is used as a LEVEL; it must not be a back-adjusted price."""
    px = pd.read_csv(ROOT / "data" / "ohlcv_daily.csv", usecols=["ticker", "close", "adj_close"])
    v = px[px["ticker"] == "^VIX"]
    assert len(v) > 0
    assert float((v["close"] - v["adj_close"]).abs().max()) == 0.0


# =============================================================================================
# Checks (2) + (3) + (4): purge/embargo, train-only scaling, inner-CV hyper-parameters
# =============================================================================================
def _synthetic_dataset(tmp_path: Path, n: int = 60, seed: int = 7, perturb_from: int | None = None) -> Path:
    """Monthly rows, decision on the 15th, target realised 8 days later (like Sleeve A)."""
    rng = np.random.default_rng(seed)
    dec = pd.date_range("2016-01-15", periods=n, freq="MS") + pd.Timedelta(days=14)
    te = dec + pd.Timedelta(days=8)
    X = rng.normal(size=(n, 3))
    y = 0.3 * X[:, 0] - 0.2 * X[:, 1] + rng.normal(scale=0.5, size=n)
    if perturb_from is not None:                       # wreck every LATER row (features and targets)
        X[perturb_from:, :] = 1e6 * rng.normal(size=(n - perturb_from, 3))
        y[perturb_from:] = 1e6
    df = pd.DataFrame({"row_id": [d.strftime("%Y-%m") for d in dec], "decision_ts": dec.strftime("%Y-%m-%d"),
                       "target_end": te.strftime("%Y-%m-%d"), "y": y, "f1": X[:, 0], "f2": X[:, 1], "f3": X[:, 2]})
    path = tmp_path / f"ds_{perturb_from}.csv"
    df.to_csv(path, index=False, float_format="%.17g")
    return path


@pytest.mark.parametrize("model", ["ridge", "enet", "logit", "gbm"])
def test_trainer_predictions_ignore_every_later_row(tmp_path, model):
    """Standardisation, imputation, the inner-CV lambda choice and the fit itself must use only
    rows realised before the decision: blowing up all rows from index 40 on must not change any
    prediction for rows 0..39."""
    from src.ml import trainer_py as T

    cfg = T.Config(model=model, min_train=12, embargo_days=30, inner_cv=0 if model == "gbm" else 1, n_threads=1)
    a = T.load_dataset(_synthetic_dataset(tmp_path))
    b = T.load_dataset(_synthetic_dataset(tmp_path, perturb_from=40))
    for i in range(40):
        ra, rb = T._process_row(i, a, cfg), T._process_row(i, b, cfg)
        assert ra.n_train == rb.n_train
        assert (np.isnan(ra.pred) and np.isnan(rb.pred)) or ra.pred == rb.pred, (model, i)
        assert (np.isnan(ra.lambda_used) and np.isnan(rb.lambda_used)) or ra.lambda_used == rb.lambda_used


def test_trainer_purge_and_one_month_embargo(tmp_path):
    """n_train(i) = #{j: y_j realised and day(target_end_j) + 30 < day(decision_i)}. With an 8-day
    target and monthly decisions the 30-day embargo removes exactly the most recent month."""
    from src.ml import trainer_py as T

    ds = T.load_dataset(_synthetic_dataset(tmp_path))
    cfg = T.Config(model="ridge", min_train=0, embargo_days=30, n_threads=1)
    for i in range(len(ds.row_ids)):
        expected = int(np.count_nonzero(~np.isnan(ds.y) & ((ds.day_target + 30) < ds.day_decision[i])))
        assert T._process_row(i, ds, cfg).n_train == expected
    cfg0 = T.Config(model="ridge", min_train=0, embargo_days=0, n_threads=1)
    assert T._process_row(30, ds, cfg0).n_train == 30          # every earlier row
    assert T._process_row(30, ds, cfg).n_train == 29           # the last month is embargoed


def test_step7_v1_trains_with_the_one_month_embargo():
    """notes/ANALYSIS_PLAN.md 'purge + 1-month embargo' -- the v1 harness (snapshot 12:43:37) uses 30
    days for both backends and for its own independent purge recount."""
    from src import step7_train as S

    assert S.EMBARGO_DAYS == 30
    assert S.COMMON_CPP_CONFIG["embargo_days"] == 30
    assert S.COMMON_PY_CONFIG["embargo_days"] == 30


# =============================================================================================
# Findings (xfail strict): each one fails today on purpose
# =============================================================================================
@pytest.mark.xfail(strict=True, reason="LA-ml_training-5: v0 checkpoint numbers were trained with embargo_days=0, "
                                         "not the pre-registered 1-month embargo")
def test_v0_results_used_the_pre_registered_embargo():
    cfgs = glob.glob(str(V0_RUN_DIR / "*_config.txt"))
    if not cfgs:
        pytest.skip("v0 run directory not present")
    values = {Path(c).read_text().split("embargo_days=")[1].split()[0] for c in cfgs}
    assert values == {"30"}, f"v0 embargo_days values: {values}"


@pytest.mark.xfail(strict=True, reason="LA-ml_training-1: step7 outputs say 'no look-ahead' but F1-F4 and B2 use month-t "
                                         "TFMSC under the live-ADS-B assumption without saying so")
def test_step7_outputs_disclose_the_tfmsc_live_assumption():
    text = V0_CHECKPOINT.read_text(encoding="utf-8") if V0_CHECKPOINT.exists() else ""
    src_text = (ROOT / "src" / "step7_train.py").read_text(encoding="utf-8")
    assert "tfmsc" in text.lower(), "results/checkpoint_model_v0.md never mentions the TFMSC live assumption"
    assert "tfmsc" in src_text.lower(), "src/step7_train.py's checkpoint writer never mentions it either"


# (fixed in model v1 -- the strict xfail marker was removed)
def test_some_feature_set_offers_the_conservative_tfmsc_columns():
    from src import step7_train as S

    f = _features()
    df, _notes, _z = S.canonicalize_real_column_names(f)
    df, _t1 = S.add_t1_lags(df, S.GAMING_T1_SOURCE)
    cat = pd.read_csv(ROOT / "data" / "ml" / "feature_catalog.csv")
    sets, _ = S.select_feature_sets(df, cat)
    used = set().union(*map(set, sets.values()))
    assert any(c.endswith("_tfmsc_cons") for c in used), f"feature sets use only: {sorted(used)}"


# (fixed in model v1 -- the strict xfail marker was removed)
def test_f4_trial_log_params_carry_the_lookahead_flag():
    from src import step7_train as S

    t = S.TrialResult(trial_id="ridge_F4", kind="model", model="ridge", feature_set="F4",
                      feature_cols=["excess_natl", "cji_excess_natl_z", "cji_apriori_excess_natl_z"])
    params = S._trial_log_params(t, target_col="engine_net", tag="v1", variant="primary", engine_config="A",
                                 n_active=30, window_start="2020-01", embargo_days=30)
    assert any("lookahead" in k.lower() or "look_ahead" in k.lower() for k in params), sorted(params)


def _runs_rows(tmp_path: Path) -> Path:
    rows = [
        dict(run_id="a", timestamp_utc="2026-10-03T10:00:00+00:00", step="step7_train", sleeve="model",
             variant="ridge_F0|net|primary", primary=False, sample="dev_non_covid",
             params_json=json.dumps({"freq": "monthly", "target_key": "net", "variant": "primary"}), sharpe=0.2),
        dict(run_id="b", timestamp_utc="2026-10-04T10:00:00+00:00", step="step7_train", sleeve="model",
             variant="ridge_F0|net|primary_holdout", primary=False, sample="holdout_2025_2026",
             params_json=json.dumps({"freq": "monthly", "target_key": "net", "variant": "primary_holdout"}), sharpe=2.5),
    ]
    p = tmp_path / "runs.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


# (fixed in model v1 -- the strict xfail marker was removed)
def test_step7_dsr_trial_universe_excludes_holdout_rows(tmp_path):
    from src import step7_train as S

    stats = S.monthly_trial_stats(_runs_rows(tmp_path), current_rows=[])
    assert stats.n_trials == 1, f"holdout row counted: n_trials={stats.n_trials}, sharpes={stats.sharpes}"


@pytest.mark.xfail(strict=True, reason="LA-ml_training-4: src.lib.overfit.n_trials_from_runs has no dev/holdout filter")
def test_overfit_trial_count_excludes_holdout_rows(tmp_path):
    from src.lib import overfit as O

    stats = O.n_trials_from_runs(_runs_rows(tmp_path))
    assert stats.n_trials == 1, f"holdout row counted: n_trials={stats.n_trials}"


# (fixed in model v1 -- the strict xfail marker was removed)
def test_r3_variant_reads_the_regime_file_with_its_lookahead_guard():
    from src import step7_train as S

    if not REGIME_MONTHLY_CSV.exists():
        pytest.skip("regime file not built")
    f = _features()
    dec = pd.Series(pd.to_datetime(f["decision_ts"]).to_numpy(), index=f["data_month"].astype(str).to_numpy())
    flags, info = S.load_regime_flags(REGIME_MONTHLY_CSV, decision_by_month=dec)
    assert info["public_column"] is not None, "no knowable-date column recognised -> look-ahead guard skipped"


# (fixed in model v1 -- the strict xfail marker was removed)
def test_step7_outputs_disclose_hindsight_choice_of_f0_f1():
    text = (V0_CHECKPOINT.read_text(encoding="utf-8") if V0_CHECKPOINT.exists() else "").lower()
    src_text = (ROOT / "src" / "step7_train.py").read_text(encoding="utf-8").lower()
    assert "findings so far" in text or "findings so far" in src_text
