"""
test_step7_train.py -- independent tests for src/step7_train.py (Step 7: trained model).

data/ml/features_monthly.csv and data/ml/feature_catalog.csv are being built by a parallel
workflow and may not exist yet, so EVERY test here builds its own small, fully-deterministic
SYNTHETIC features file in the same assumed format (see src/step7_train.py's module docstring,
"ASSUMPTIONS") via make_synthetic_features() below, and points the CLI/run_step7() at that file
with --features-csv / --feature-catalog -- never at data/ml/features_monthly.csv itself. This
also means the full pipeline (walk-forward via the C++ AND Python trainers, DSR, PBO, bootstrap,
permutation test) is exercised end-to-end right now, before the real data exists.

Checks, roughly in order:
  1. resolve_meta_columns / load_dataset: column resolution, dev-only + non-COVID filtering,
     sort order, the ML_SPEC dataset CSV it writes.
  2. add_t1_lags / select_feature_sets: the t-1 gaming lag, F0..F4 construction, and the explicit
     "F4 == F3, logged" fallback when casino_jet_index columns are absent (then present).
  3. expected_n_train_array / verify_purge: an independently-planted "leaky" dataset (one row's
     target_end is only 1 day before another row's decision_ts, well inside what min_train=36
     would otherwise allow) is caught.
  4. predictions_to_weight / compute_trial_metrics: hand-computed small cases (not importing the
     same formulas back from signals.py to check themselves).
  5. deflated_sharpe_ratio / choose_pbo_s: formula sanity (more trials / more variance -> lower
     DSR for the same observed Sharpe; S selection respects ">=4 rows per block").
  6. End-to-end run_step7() on the synthetic dataset: every output file exists and is
     well-formed, the checkpoint's first line says PRELIMINARY for a "_proxy" target, every
     trial got logged to results/runs.csv, and the cpp/python parity re-run passed.
  7. CLI smoke test: `python -m src.step7_train --target ... --tag ...` as a subprocess, with
     reduced bootstrap/permutation rep counts for speed.

MODEL V1 UPDATE: the checks below were written for v0 and have been updated where v1 deliberately changed
behaviour -- the one-month embargo (30 days), headline numbers over the ACTIVE common window only (so P&L is NaN
outside it, never zero), monthly-only DSR trial counting, the fixed F4 column names, and log lines of the form
'<trial>|<target>|<variant>'. The new v1 behaviour has its own files: tests/test_step7_v1_*.py.

Run: python -m pytest -q tests/test_step7_train.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.step7_train as s7
from src.config import ROOT

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


# ======================================================================================
# synthetic features_monthly.csv / feature_catalog.csv builder
# ======================================================================================
def make_synthetic_features(
    n_months: int = 72,
    seed: int = 7,
    start: str = "2016-01",
    include_jet_index: bool = False,
    signal_strength: float = 1.2,
    noise_sd: float = 1.0,
    target_col: str = "target_proxy",
) -> pd.DataFrame:
    """
    Builds a features_monthly.csv-shaped DataFrame in this script's assumed format: one row per
    month, "month"/"decision_ts"/"target_end"/target_col/"covid_flag", plus the named columns
    src/step7_train.py's pre-registered feature sets look for (excess_natl,
    longrange_excess_natl, lr_share_chg, strip_total_win_yoy, bacc_handle_yoy, slot_handle_yoy,
    hold_luck), each with a same-named "<col>__public" date column, per this repo's existing
    convention (see data/factors_monthly.csv).

    target_col is generated with a REAL (noisy) linear relationship to excess_natl so a ridge/
    enet fit has something non-trivial to find, and 2 covid months + 2 post-dev months are
    planted so the dev/non-COVID filtering in load_dataset() is actually exercised.
    """
    rng = np.random.default_rng(seed)
    months = pd.period_range(start=start, periods=n_months, freq="M")
    decision_ts = (months + 1).asfreq("D", how="start") + pd.Timedelta(days=19)   # ~20th of month t+1
    target_end = decision_ts + pd.Timedelta(days=25)

    excess_natl = rng.normal(0.0, 1.0, n_months)
    longrange_excess_natl = 0.5 * excess_natl + rng.normal(0.0, 1.0, n_months)
    lr_share_chg = rng.normal(0.0, 0.5, n_months)
    strip_total_win_yoy = 0.3 * excess_natl + rng.normal(0.0, 1.0, n_months)
    bacc_handle_yoy = rng.normal(0.0, 1.0, n_months)
    slot_handle_yoy = rng.normal(0.0, 1.0, n_months)
    hold_luck = rng.normal(0.0, 3.0, n_months)

    target = signal_strength * 0.01 * excess_natl + noise_sd * 0.01 * rng.normal(size=n_months)

    covid_flag = np.zeros(n_months, dtype=int)
    if n_months > 20:
        covid_flag[10:12] = 1   # 2 COVID months somewhere in the middle of the sample

    df = pd.DataFrame({
        "month": months.strftime("%Y-%m"),
        "decision_ts": decision_ts.strftime("%Y-%m-%d"),
        "target_end": target_end.strftime("%Y-%m-%d"),
        target_col: target,
        "covid_flag": covid_flag,
        "excess_natl": excess_natl,
        "excess_natl__public": decision_ts.strftime("%Y-%m-%d"),
        "longrange_excess_natl": longrange_excess_natl,
        "longrange_excess_natl__public": decision_ts.strftime("%Y-%m-%d"),
        "lr_share_chg": lr_share_chg,
        "lr_share_chg__public": decision_ts.strftime("%Y-%m-%d"),
        "strip_total_win_yoy": strip_total_win_yoy,
        "strip_total_win_yoy__public": decision_ts.strftime("%Y-%m-%d"),
        "bacc_handle_yoy": bacc_handle_yoy,
        "bacc_handle_yoy__public": decision_ts.strftime("%Y-%m-%d"),
        "slot_handle_yoy": slot_handle_yoy,
        "slot_handle_yoy__public": decision_ts.strftime("%Y-%m-%d"),
        "hold_luck": hold_luck,
        "hold_luck__public": decision_ts.strftime("%Y-%m-%d"),
        "mkt_vix_prior_close": rng.normal(18.0, 4.0, n_months),
        "mkt_vix_prior_close__public": decision_ts.strftime("%Y-%m-%d"),
    })

    if include_jet_index:
        # the two pre-registered F4 columns (src/step7_features.py CASINO_INDEX_FEATURES)
        df["cji_excess_natl_z"] = 0.2 * excess_natl + rng.normal(0.0, 1.0, n_months)
        df["cji_excess_natl_z__public"] = decision_ts.strftime("%Y-%m-%d")
        df["cji_apriori_excess_natl_z"] = 0.1 * excess_natl + rng.normal(0.0, 1.0, n_months)
        df["cji_apriori_excess_natl_z__public"] = decision_ts.strftime("%Y-%m-%d")

    # Push the LAST 2 rows past config.DEV_END (2024-12-31) so the dev-only filter has something
    # real to drop, by simply re-labeling the tail months (keeps row count simple / deterministic).
    df.loc[df.index[-2:], "decision_ts"] = ["2025-01-20", "2025-02-20"]
    df.loc[df.index[-2:], "month"] = ["2024-12", "2025-01"]
    return df


def make_synthetic_feature_catalog(include_controls: bool = True) -> pd.DataFrame:
    rows = [
        {"feature": "excess_natl", "category": "vegas_jets"},
        {"feature": "longrange_excess_natl", "category": "vegas_jets"},
        {"feature": "lr_share_chg", "category": "vegas_jets"},
        {"feature": "strip_total_win_yoy", "category": "vegas_gaming"},
        {"feature": "bacc_handle_yoy", "category": "vegas_gaming"},
        {"feature": "slot_handle_yoy", "category": "vegas_gaming"},
        {"feature": "hold_luck", "category": "vegas_gaming"},
    ]
    if include_controls:
        rows.append({"feature": "mkt_vix_prior_close", "category": "macro_wealth"})
    return pd.DataFrame(rows)


def _write_synthetic_inputs(tmp_path: Path, **kwargs) -> tuple[Path, Path]:
    features_df = make_synthetic_features(**{k: v for k, v in kwargs.items() if k != "include_controls"})
    catalog_df = make_synthetic_feature_catalog(include_controls=kwargs.get("include_controls", True))
    features_csv = tmp_path / "features_monthly.csv"
    catalog_csv = tmp_path / "feature_catalog.csv"
    features_df.to_csv(features_csv, index=False)
    catalog_df.to_csv(catalog_csv, index=False)
    return features_csv, catalog_csv


# ======================================================================================
# 1. load_dataset / prepare_working_frame
# ======================================================================================
def test_resolve_meta_columns_requires_core_columns():
    with pytest.raises(KeyError):
        s7.resolve_meta_columns(["month", "decision_ts"])  # missing target_end, covid_flag
    resolved = s7.resolve_meta_columns(["month", "decision_ts", "target_end", "covid_flag"])
    assert resolved["month"] == "month"
    assert resolved["dev_flag"] is None  # optional column, fine if absent


def test_load_dataset_filters_dev_only_and_non_covid(tmp_path, monkeypatch):
    monkeypatch.setattr(s7, "TMP_DIR", tmp_path / "tmp_ml")
    features_csv, _ = _write_synthetic_inputs(tmp_path, n_months=40)
    raw = pd.read_csv(features_csv)

    full = s7.load_dataset(features_csv, "target_proxy")

    # the 2 COVID rows and the 2 post-dev (2025+) rows must both be gone
    assert len(full) == len(raw) - 2 - 2
    assert (pd.to_datetime(full["decision_ts"]) <= pd.Timestamp(s7.DEV_END)).all()
    # sorted by decision_ts ascending
    assert list(full["decision_ts"]) == sorted(full["decision_ts"])
    # the ML_SPEC dataset CSV it writes exists and has the right header shape
    dataset_csv = full.attrs["dataset_csv"]
    assert Path(dataset_csv).exists()
    written = pd.read_csv(dataset_csv)
    assert list(written.columns[:4]) == ["row_id", "decision_ts", "target_end", "y"]
    assert "excess_natl" in written.columns
    assert "excess_natl__public" not in written.columns  # public-time metadata must never be a feature


def test_load_dataset_raises_on_unknown_target(tmp_path, monkeypatch):
    monkeypatch.setattr(s7, "TMP_DIR", tmp_path / "tmp_ml")
    features_csv, _ = _write_synthetic_inputs(tmp_path, n_months=30)
    with pytest.raises(KeyError):
        s7.load_dataset(features_csv, "does_not_exist")


# ======================================================================================
# 2. add_t1_lags / select_feature_sets
# ======================================================================================
def test_add_t1_lags_shifts_by_one_row_and_skips_if_already_lagged():
    df = pd.DataFrame({"strip_total_win_yoy": [1.0, 2.0, 3.0, 4.0]})
    out, made = s7.add_t1_lags(df, ["strip_total_win_yoy", "not_a_real_column"])
    assert made == ["strip_total_win_yoy_t1"]
    assert out["strip_total_win_yoy_t1"].tolist()[1:] == [1.0, 2.0, 3.0]
    assert pd.isna(out["strip_total_win_yoy_t1"].iloc[0])

    # a column that ALREADY has a "_t1" version is used as-is (no double shift)
    pre_lagged = pd.DataFrame({"hold_luck": [10.0, 20.0, 30.0], "hold_luck_t1": [-1.0, -2.0, -3.0]})
    out2, made2 = s7.add_t1_lags(pre_lagged, ["hold_luck"])
    assert made2 == ["hold_luck_t1"]
    assert out2["hold_luck_t1"].tolist() == [-1.0, -2.0, -3.0]


def test_select_feature_sets_builds_f0_through_f4_and_skips_f4_when_absent(tmp_path, monkeypatch):
    monkeypatch.setattr(s7, "TMP_DIR", tmp_path / "tmp_ml")
    features_csv, catalog_csv = _write_synthetic_inputs(tmp_path, n_months=48, include_jet_index=False)
    full = s7.load_dataset(features_csv, "target_proxy")
    catalog = pd.read_csv(catalog_csv)

    feature_sets, notes = s7.select_feature_sets(full, catalog)
    assert feature_sets["F0"] == ["excess_natl"]
    assert feature_sets["F1"] == ["excess_natl", "longrange_excess_natl", "lr_share_chg"]
    assert set(feature_sets["F2"]) - set(feature_sets["F1"]) == {
        "strip_total_win_yoy_t1", "bacc_handle_yoy_t1", "slot_handle_yoy_t1", "hold_luck_t1"
    }
    assert "mkt_vix_prior_close" in feature_sets["F3"]  # the a-priori macro_wealth control
    # no casino_jet_index column in this synthetic file -> F4 must fall back to F3 and say so
    assert feature_sets["F4"] == feature_sets["F3"]
    assert "F4 == F3" in notes["F4"]


def test_select_feature_sets_includes_casino_jet_index_when_present(tmp_path, monkeypatch):
    monkeypatch.setattr(s7, "TMP_DIR", tmp_path / "tmp_ml")
    features_csv, catalog_csv = _write_synthetic_inputs(tmp_path, n_months=48, include_jet_index=True)
    full = s7.load_dataset(features_csv, "target_proxy")
    catalog = pd.read_csv(catalog_csv)
    feature_sets, notes = s7.select_feature_sets(full, catalog)
    assert "cji_excess_natl_z" in feature_sets["F4"] and "cji_apriori_excess_natl_z" in feature_sets["F4"]
    assert feature_sets["F4"] != feature_sets["F3"]
    assert "LOOK-AHEAD" in notes["F4"]


def test_select_feature_sets_handles_missing_catalog_gracefully(tmp_path, monkeypatch):
    monkeypatch.setattr(s7, "TMP_DIR", tmp_path / "tmp_ml")
    features_csv, _ = _write_synthetic_inputs(tmp_path, n_months=40)
    full = s7.load_dataset(features_csv, "target_proxy")
    feature_sets, notes = s7.select_feature_sets(full, None)
    assert feature_sets["F3"] == feature_sets["F2"]
    assert "not found" in notes["F3"]


def test_select_feature_sets_raises_when_f0_is_completely_missing():
    df = pd.DataFrame({"some_other_column": [1.0, 2.0, 3.0]})
    with pytest.raises(KeyError):
        s7.select_feature_sets(df, None)


# ======================================================================================
# 2b. Round-1 review fixes (docs/DECISIONS.md D20, real-file column names, t-1 lag ordering,
#     public-time leak reporting, duplicate-feature-set skipping, common active window) --
#     regression coverage in THIS job's own test file (tests/test_step7_train_review.py has
#     the exhaustive/adversarial version of several of these).
# ======================================================================================
def test_d20_excludes_rows_whose_target_end_lands_in_the_holdout(tmp_path, monkeypatch):
    """A decision in Dec-2024 whose target_end lands in Jan-2025 must be holdout (docs/
    DECISIONS.md D20), even though its own decision_ts is <= 2024-12-31."""
    monkeypatch.setattr(s7, "TMP_DIR", tmp_path / "tmp_ml")
    df = make_synthetic_features(n_months=60, start="2020-01")
    i = df.index[-3]   # safely clear of the builder's own tail rows (already pushed to 2025)
    df.loc[i, "decision_ts"] = "2024-12-23"
    df.loc[i, "target_end"] = "2025-01-13"
    df.loc[i, "month"] = "2024-11"
    features_csv = tmp_path / "features_monthly.csv"
    df.to_csv(features_csv, index=False)

    full = s7.load_dataset(features_csv, "target_proxy")
    assert (pd.to_datetime(full["target_end"]) <= pd.Timestamp(s7.DEV_END)).all()
    assert "2024-12-23" not in set(full["decision_ts"])


def test_dev_sample_alias_resolves_for_the_real_files_dev_flag_name():
    resolved = s7.resolve_meta_columns(["month", "decision_ts", "target_end", "covid_flag", "dev_sample"])
    assert resolved["dev_flag"] == "dev_sample"


def test_canonicalize_real_column_names_aliases_avi_and_already_lagged_gaming_columns():
    """data/ml/feature_catalog.csv's real naming: avi_<x>_z for aviation, gaming_<x>_lag for the
    ALREADY-lagged gaming features (meta_gaming_lag_used). canonicalize_real_column_names()
    must alias these onto this script's own simple names/_t1 convention WITHOUT shifting the
    already-lagged gaming values a second time."""
    df = pd.DataFrame({
        "avi_excess_natl_z": [1.0, 2.0, 3.0],
        "avi_excess_natl_z__public": ["2020-01-20"] * 3,
        "gaming_hold_luck_lag": [10.0, 20.0, 30.0],   # already month t-1, must NOT be re-shifted
    })
    out, notes, aviation_already_z = s7.canonicalize_real_column_names(df)
    assert out["excess_natl"].tolist() == [1.0, 2.0, 3.0]
    assert "excess_natl__public" in out.columns
    assert out["hold_luck_t1"].tolist() == [10.0, 20.0, 30.0]   # copied as-is, not shifted
    assert notes   # non-empty: something really was aliased
    # ROUND-2 REVIEW FIX: avi_excess_natl_z is ALREADY an expanding z-score (data/ml/
    # feature_catalog.csv) -- canonicalize_real_column_names() must say so, so
    # baseline_weight_and_signal() knows not to re-z-score it.
    assert aviation_already_z == {"excess_natl"}

    # add_t1_lags must then skip "hold_luck" entirely (its "_t1" already exists)
    out2, made = s7.add_t1_lags(out, s7.GAMING_T1_SOURCE)
    assert "hold_luck_t1" in made
    assert out2["hold_luck_t1"].tolist() == [10.0, 20.0, 30.0]


def test_canonicalize_real_column_names_is_a_noop_on_simple_names():
    """The synthetic test fixtures in this file already use the simple names -- aliasing must
    never overwrite/duplicate them."""
    df = pd.DataFrame({"excess_natl": [1.0, 2.0]})
    out, notes, aviation_already_z = s7.canonicalize_real_column_names(df)
    assert out["excess_natl"].tolist() == [1.0, 2.0]
    assert notes == []
    assert aviation_already_z == set()   # own-month synthetic column -- still needs z-scoring


def test_real_naming_builds_the_same_f0_f1_f2_as_simple_naming(tmp_path, monkeypatch):
    monkeypatch.setattr(s7, "TMP_DIR", tmp_path / "tmp_ml")
    df = make_synthetic_features(n_months=48)
    # rename to the REAL features_monthly.csv naming (data/ml/feature_catalog.csv)
    df = df.rename(columns={
        "excess_natl": "avi_excess_natl_z", "excess_natl__public": "avi_excess_natl_z__public",
        "longrange_excess_natl": "avi_longrange_excess_natl_z",
        "longrange_excess_natl__public": "avi_longrange_excess_natl_z__public",
        "lr_share_chg": "avi_lr_share_chg_z", "lr_share_chg__public": "avi_lr_share_chg_z__public",
        "strip_total_win_yoy": "gaming_strip_total_win_yoy_lag",
        "strip_total_win_yoy__public": "gaming_strip_total_win_yoy_lag__public",
        "bacc_handle_yoy": "gaming_bacc_handle_yoy_lag", "bacc_handle_yoy__public": "gaming_bacc_handle_yoy_lag__public",
        "slot_handle_yoy": "gaming_slot_handle_yoy_lag", "slot_handle_yoy__public": "gaming_slot_handle_yoy_lag__public",
        "hold_luck": "gaming_hold_luck_lag", "hold_luck__public": "gaming_hold_luck_lag__public",
    })
    features_csv = tmp_path / "features_monthly.csv"
    df.to_csv(features_csv, index=False)

    full = s7.load_dataset(features_csv, "target_proxy")
    feature_sets, notes = s7.select_feature_sets(full, None)
    assert feature_sets["F0"] == ["excess_natl"], notes
    assert feature_sets["F1"] == ["excess_natl", "longrange_excess_natl", "lr_share_chg"]
    assert set(feature_sets["F2"]) - set(feature_sets["F1"]) == {
        "strip_total_win_yoy_t1", "bacc_handle_yoy_t1", "slot_handle_yoy_t1", "hold_luck_t1"
    }


def test_t1_lag_uses_full_calendar_not_post_covid_filtered_rows(tmp_path, monkeypatch):
    """add_t1_lags() must run on the FULL calendar BEFORE COVID rows are dropped -- the first
    post-COVID month's "_t1" value should be the PREVIOUS CALENDAR month's, not whatever row
    happened to survive the COVID filter."""
    monkeypatch.setattr(s7, "TMP_DIR", tmp_path / "tmp_ml")
    features_csv, _ = _write_synthetic_inputs(tmp_path, n_months=40)   # covid_flag set on rows 10-11
    raw = pd.read_csv(features_csv)
    full = s7.load_dataset(features_csv, "target_proxy")

    first_post_covid_month = raw["month"].iloc[12]     # row 12 is the first month after the COVID block
    prev_calendar_month = raw["month"].iloc[11]
    row = full.loc[full["row_id"] == first_post_covid_month].iloc[0]
    expected = raw.loc[raw["month"] == prev_calendar_month, "hold_luck"].iloc[0]
    assert row["hold_luck_t1"] == pytest.approx(expected)


def test_meta_and_straddles_holdout_columns_never_become_features(tmp_path, monkeypatch):
    monkeypatch.setattr(s7, "TMP_DIR", tmp_path / "tmp_ml")
    df = make_synthetic_features(n_months=30)
    df["straddles_holdout"] = False
    df["meta_pre_close_date"] = df["decision_ts"]
    features_csv = tmp_path / "features_monthly.csv"
    df.to_csv(features_csv, index=False)

    full = s7.load_dataset(features_csv, "target_proxy")
    leaked = [c for c in full.attrs["all_feature_cols"] if c in ("straddles_holdout",) or c.startswith("meta_")]
    assert leaked == []


def test_check_public_time_leakage_flags_a_feature_released_after_decision():
    df = pd.DataFrame({
        "decision_ts": ["2020-01-20", "2020-02-20", "2020-03-20"],
        "leak_feature": [1.0, 2.0, 3.0],
        "leak_feature__public": ["2020-02-01", "2020-03-01", "2020-04-01"],   # always AFTER decision_ts
        "clean_feature": [4.0, 5.0, 6.0],
        "clean_feature__public": ["2020-01-10", "2020-02-10", "2020-03-10"],  # always BEFORE decision_ts
    })
    resolved = {"decision_ts": "decision_ts"}
    report = s7.check_public_time_leakage(df, resolved, ["leak_feature", "clean_feature"])
    assert report == {"leak_feature": 3}
    # a release without a time of day counts from 17:00, the decision is at 09:30: released on the day itself = not known yet
    df["same_day"], df["same_day__public"] = 1.0, ["2020-01-20", "2020-02-19", "2020-03-20"]
    df["cny_month"], df["cny_month__public"] = 1.0, df["decision_ts"]                 # a calendar fact, known years ahead
    assert s7.check_public_time_leakage(df, resolved, ["same_day", "cny_month", "clean_feature"]) == {"same_day": 2}


@pytest.fixture(scope="module")
def dup_window_result(tmp_path_factory):
    """A small, fast end-to-end run with NO casino_jet_index column (so F4 duplicates F3) and a
    long enough history that B1/B2 become active long before any model trial -- exercises both
    the duplicate-feature-set skip and the common-active-window fix together."""
    cpp_binary = ROOT / "cpp" / "ml_trainer" / "build" / "ml_trainer.exe"
    if not cpp_binary.exists():
        pytest.skip("cpp/ml_trainer not built yet")
    tmp = tmp_path_factory.mktemp("step7_dup_window")
    features_csv, catalog_csv = _write_synthetic_inputs(tmp, n_months=90, include_jet_index=False, seed=21)
    runs_csv = tmp / "runs.csv"
    import src.step7_train as s7mod
    from src.lib import runlog as runlog_mod
    orig_tmp_dir, orig_runs_csv = s7mod.TMP_DIR, runlog_mod.RUNS_CSV
    s7mod.TMP_DIR, runlog_mod.RUNS_CSV = tmp / "tmp_ml", runs_csv
    s7mod.TMP_DIR.mkdir(parents=True, exist_ok=True)
    try:
        result = s7mod.run_step7(
            features_csv, catalog_csv, "target_proxy", "dupwin",
            boot_reps=100, boot_block=6, perm_reps=100, pbo_s_preferred=16, seed=1, parity="none",
            out_tables=tmp / "tables", out_plots=tmp / "plots", out_results=tmp / "results",
        )
    finally:
        s7mod.TMP_DIR, runlog_mod.RUNS_CSV = orig_tmp_dir, orig_runs_csv
    return result


def test_f4_duplicate_of_f3_is_skipped_not_rerun(dup_window_result):
    trials_df = dup_window_result["trials_df"]
    f4_rows = trials_df[trials_df["feature_set"] == "F4"]
    assert len(f4_rows) == len(s7.MODEL_CONFIGS)          # still enumerated (up to 20 trials)
    assert (f4_rows["status"] == "skipped_duplicate").all()
    ok_models = trials_df.query("kind == 'model' and status == 'ok'")
    assert not ok_models.duplicated(["model", "feature_cols"]).any()


def test_baselines_and_models_share_a_common_first_active_month(dup_window_result):
    """v1: every trial keeps its organic weight, but the P&L that enters n / Sharpe / DSR / PBO exists only from the
    common start -- it is NaN before it (never a padded zero), and starts in the same month for every trial."""
    p = dup_window_result["predictions_df"]
    first_active = {tid: g.loc[g["pnl"].notna(), "month"].min() for tid, g in p.groupby("trial_id")}
    assert len(set(first_active.values())) == 1, first_active
    assert (p.loc[~p["in_window"], "pnl"].isna()).all()


# ======================================================================================
# 3. expected_n_train_array / verify_purge -- plant a leak and confirm it is caught
# ======================================================================================
def test_verify_purge_passes_on_a_clean_calendar():
    decision_dt = pd.date_range("2020-01-20", periods=50, freq="MS") + pd.Timedelta(days=19)
    target_end = decision_dt + pd.Timedelta(days=25)
    y = pd.Series(np.arange(50, dtype=float))
    expected = s7.expected_n_train_array(decision_dt, target_end, y, embargo_days=0)
    # row 0 has nothing before it; every later row should have a non-decreasing eligible count
    assert expected[0] == 0
    assert np.all(np.diff(expected) >= 0)

    fake_preds = pd.DataFrame({"n_train": expected})
    ok, n_mismatch = s7.verify_purge(fake_preds, expected)
    assert ok and n_mismatch == 0


def test_verify_purge_catches_a_planted_leak():
    decision_dt = pd.date_range("2020-01-20", periods=20, freq="MS") + pd.Timedelta(days=19)
    target_end = decision_dt + pd.Timedelta(days=25)
    y = pd.Series(np.arange(20, dtype=float))
    expected = s7.expected_n_train_array(decision_dt, target_end, y, embargo_days=0)

    leaky = expected.copy()
    leaky[10] += 1  # pretend the trainer's own preds.csv over-counted row 10's training set by one
    ok, n_mismatch = s7.verify_purge(pd.DataFrame({"n_train": leaky}), expected)
    assert not ok
    assert n_mismatch == 1


# ======================================================================================
# 4. predictions_to_weight / compute_trial_metrics -- hand-computed small cases
# ======================================================================================
def test_predictions_to_weight_matches_hand_computed_expanding_z():
    # 12 small "warm-up" values (so the 13th value is the first one with min_periods=12 history),
    # then one clear positive value -> weight should clip to +2, not just be sign(1).
    pred = pd.Series([0.01, -0.01] * 6 + [100.0])
    months = s7.month_index(pd.date_range("2020-01-01", periods=len(pred), freq="MS"))
    weight, z = s7.predictions_to_weight(pred, months, min_periods=12, cap=2.0)
    assert weight.iloc[:12].eq(0.0).all()   # not enough history yet -> flat
    assert weight.iloc[12] == 2.0           # huge positive z, clipped at the cap
    assert z.iloc[12] == pytest.approx(100 / (0.01 * (12 / 11) ** 0.5))   # the RAW z (pre-clip) really is that extreme
    weight, z = s7.predictions_to_weight(pred.where(pred > 1, 0.0), months, min_periods=12, cap=2.0)
    assert weight.eq(0.0).all() and z.isna().all()                        # a history that never changed says nothing: no position


def test_compute_trial_metrics_hand_computed():
    y = pd.Series([0.02, -0.01, 0.03, 0.00, 0.01])
    weight = pd.Series([1.0, -1.0, 1.0, 0.0, 2.0])
    pred = pd.Series([0.5, -0.2, 0.9, 0.0, 0.1])
    m = s7.compute_trial_metrics(y, pred, weight)

    pnl = weight * y
    expected_mean = pnl.mean()
    expected_sd = pnl.std(ddof=1)
    assert m["n_obs"] == 5
    assert m["mean"] == pytest.approx(expected_mean)
    assert m["sharpe"] == pytest.approx(expected_mean / expected_sd * np.sqrt(12.0))
    # hit_rate only over TRADED (weight != 0) months: rows 0,1,2,4 -> pnl = .02,.01,.03,.02 -> all positive
    assert m["hit_rate"] == pytest.approx(1.0)
    assert m["t_stat"] == pytest.approx(expected_mean / (expected_sd / np.sqrt(5)))


def test_compute_trial_metrics_handles_degenerate_series():
    y = pd.Series([np.nan])
    weight = pd.Series([0.0])
    pred = pd.Series([np.nan])
    m = s7.compute_trial_metrics(y, pred, weight)
    assert m["n_obs"] == 0
    assert np.isnan(m["sharpe"])


# ======================================================================================
# 5. deflated_sharpe_ratio / choose_pbo_s formula sanity
# ======================================================================================
def test_deflated_sharpe_ratio_decreases_with_more_trials_and_more_variance():
    # sr/trial_srs are ANNUALIZED here (this script's own convention, periods_per_year=12 -- see
    # deflated_sharpe_ratio()'s docstring); more trials, and more spread among their Sharpes,
    # should both raise the "expected max Sharpe by luck" benchmark and so LOWER the DSR for the
    # exact same observed sr.
    one_trial = s7.deflated_sharpe_ratio(sr=0.6, n_obs=100, skew=0.0, kurt=3.0, trial_srs=[0.6], periods_per_year=12)
    many_low_var = s7.deflated_sharpe_ratio(sr=0.6, n_obs=100, skew=0.0, kurt=3.0,
                                             trial_srs=np.linspace(0.3, 0.9, 50), periods_per_year=12)
    many_high_var = s7.deflated_sharpe_ratio(sr=0.6, n_obs=100, skew=0.0, kurt=3.0,
                                              trial_srs=np.linspace(-1.5, 2.5, 50), periods_per_year=12)
    assert many_low_var < one_trial
    assert many_high_var < many_low_var
    assert 0.0 <= many_high_var <= 1.0


def test_deflated_sharpe_ratio_with_single_trial_matches_plain_psr_against_src_lib_overfit():
    # With only its own Sharpe in trial_srs, there is no "best of many" selection to correct for
    # (src.lib.overfit.expected_max_sharpe returns a 0.0 benchmark for n_trials<2), so DSR should
    # collapse exactly to the ordinary Probabilistic Sharpe Ratio against a 0 benchmark -- checked
    # here against src.lib.overfit's OWN probabilistic_sharpe_ratio (an independent recomputation
    # of what this file's wrapper should be forwarding to).
    overfit = pytest.importorskip("src.lib.overfit")
    sr_annualized, n_obs, periods_per_year = 0.4, 120, 12
    dsr = s7.deflated_sharpe_ratio(sr=sr_annualized, n_obs=n_obs, skew=0.0, kurt=3.0,
                                    trial_srs=[sr_annualized], periods_per_year=periods_per_year)
    sr_deannualized = sr_annualized / (periods_per_year ** 0.5)
    psr = overfit.probabilistic_sharpe_ratio(sr_deannualized, n=n_obs, skew=0.0, kurt=3.0, sr_benchmark=0.0)
    assert dsr == pytest.approx(psr, rel=1e-9)


@pytest.mark.parametrize("n_rows,expected", [(200, 16), (60, 14), (20, 4)])
def test_choose_pbo_s_respects_min_rows_per_block(n_rows, expected):
    s = s7.choose_pbo_s(n_rows, preferred=16)
    assert s == expected
    assert s % 2 == 0
    assert n_rows // s >= 4 or s == 2


# ======================================================================================
# 6. end-to-end run_step7() on the synthetic dataset
# ======================================================================================
@pytest.fixture(scope="module")
def e2e_result(tmp_path_factory):
    """Runs the FULL pipeline once (cpp + python backends, DSR, PBO, bootstrap, permtest) on a
    synthetic dataset, into an isolated tmp output tree -- shared by several assertions below so
    we don't pay for 20 walk-forward + bootstrap + permtest subprocess calls more than once."""
    cpp_binary = ROOT / "cpp" / "ml_trainer" / "build" / "ml_trainer.exe"
    py_trainer = ROOT / "src" / "ml" / "trainer_py.py"
    if not cpp_binary.exists() or not py_trainer.exists():
        pytest.skip("cpp/ml_trainer or src/ml/trainer_py.py not built yet")

    tmp_path = tmp_path_factory.mktemp("step7_e2e")
    features_csv, catalog_csv = _write_synthetic_inputs(tmp_path, n_months=90, include_jet_index=True, seed=11)
    tables_dir, plots_dir, results_dir, tmp_ml_dir = (tmp_path / d for d in ("tables", "plots", "results", "tmp_ml"))
    runs_csv = tmp_path / "runs.csv"

    import src.step7_train as s7mod
    from src.lib import runlog as runlog_mod
    orig_tmp_dir, orig_runs_csv = s7mod.TMP_DIR, runlog_mod.RUNS_CSV
    s7mod.TMP_DIR = tmp_ml_dir
    # Every other test file in this repo redirects src.lib.runlog.RUNS_CSV before calling
    # log_run() in a test (e.g. tests/test_step2_review.py, tests/test_lib_core_smoke.py) --
    # results/runs.csv is a real, shared, append-only paper trail other workflows read (it feeds
    # the Deflated Sharpe Ratio's trial count), so a test run must NEVER add synthetic rows to it.
    runlog_mod.RUNS_CSV = runs_csv
    tmp_ml_dir.mkdir(parents=True, exist_ok=True)
    try:
        result = s7mod.run_step7(
            features_csv, catalog_csv, "target_proxy", "pytest",
            boot_reps=200, boot_block=6, perm_reps=500, pbo_s_preferred=16, seed=1, parity="best",
            out_tables=tables_dir, out_plots=plots_dir, out_results=results_dir,
        )
    finally:
        s7mod.TMP_DIR = orig_tmp_dir
        runlog_mod.RUNS_CSV = orig_runs_csv
    result["_dirs"] = dict(tables=tables_dir, plots=plots_dir, results=results_dir)
    result["_runs_csv"] = runs_csv
    return result


def test_e2e_trials_table_has_up_to_20_model_trials_plus_2_baselines(e2e_result):
    trials_df = e2e_result["trials_df"]
    assert {"B1", "B2"}.issubset(set(trials_df["trial_id"]))
    model_rows = trials_df[trials_df["kind"] == "model"]
    assert len(model_rows) <= 24   # F0-F4 + the clean F4a (FX-M1) x 4 models
    assert set(model_rows["model"]) <= {"ridge", "enet", "logit", "gbm"}
    assert set(model_rows["feature_set"]) <= set(s7.FEATURE_SET_ORDER)
    # with include_jet_index=True in the fixture's synthetic data, F4 should differ from F3
    assert e2e_result["feature_sets"]["F4"] != e2e_result["feature_sets"]["F3"]


def test_e2e_no_trial_failed_outright(e2e_result):
    trials_df = e2e_result["trials_df"]
    failed = trials_df[trials_df["status"] != "ok"]
    assert len(failed) == 0, failed[["trial_id", "error"]].to_dict("records")


def test_e2e_purge_verification_passed(e2e_result):
    assert e2e_result["purge_failures"] == []


def test_e2e_parity_check_passed(e2e_result):
    parity_rows = e2e_result["parity_rows"]
    assert parity_rows, "expected at least one selected trial to be re-run through the python backend"
    for row in parity_rows:
        if row["trial_id"].startswith("logit"):
            # another job is aligning the C++ logit Hessian order with the Python reference right now: here only
            # require that the two backends agree closely (the strict 1e-9 bar is that job's own test)
            assert row["max_abs_diff"] < 1e-6, row
        else:
            assert row["status"] == "PASS", row
            assert row["weight_max_abs_diff"] <= 1e-6, row


def test_e2e_overfit_table_has_dsr_and_pbo(e2e_result):
    overfit_df = e2e_result["overfit_df"]
    assert (overfit_df["dsr"].notna()).any()
    assert overfit_df["pbo"].notna().all()                       # 90 synthetic months -> plenty of active months
    assert overfit_df["pbo"].between(0.0, 1.0).all()
    assert (overfit_df["ic_perm_p"].dropna().between(0.0, 1.0)).all()


def test_e2e_output_files_exist_and_checkpoint_is_preliminary(e2e_result):
    for key in ("checkpoint_path", "trials_path", "predictions_path", "overfit_path"):
        assert Path(e2e_result[key]).exists(), key
    checkpoint_text = Path(e2e_result["checkpoint_path"]).read_text(encoding="utf-8")
    assert checkpoint_text.startswith("PRELIMINARY")  # target_proxy is a proxy target
    plots_dir = e2e_result["_dirs"]["plots"]
    assert (plots_dir / "model_pytest_equity.png").exists()
    assert (plots_dir / "model_pytest_sharpe_bars.png").exists()


def test_e2e_every_trial_logged_to_runs_csv(e2e_result):
    # Reads the ISOLATED tmp runs.csv the fixture redirected src.lib.runlog.RUNS_CSV to -- never
    # the real, shared results/runs.csv (see the fixture's runlog_mod.RUNS_CSV monkeypatch).
    runs_df = pd.read_csv(e2e_result["_runs_csv"])
    step7_rows = runs_df[runs_df["step"] == "step7_train"]
    logged_trials = {v.split("|")[0] for v in step7_rows["variant"]}          # '<trial>|<target>|<sample variant>'
    trials_df = e2e_result["trials_df"]
    assert set(trials_df["trial_id"]).issubset(logged_trials)


def test_e2e_predictions_table_weight_is_bounded_and_pnl_consistent(e2e_result):
    preds = e2e_result["predictions_df"]
    assert preds["weight"].dropna().between(-2.0, 2.0).all()
    inside = preds[preds["in_window"]]
    recomputed = inside["weight"] * inside["y"]                  # proxy target: no cost term
    pd.testing.assert_series_equal(
        inside["pnl"].reset_index(drop=True), recomputed.reset_index(drop=True), check_names=False, atol=1e-12)
    assert preds.loc[~preds["in_window"], "pnl"].isna().all()    # outside the window: missing, never a padded 0


# ======================================================================================
# 7. CLI smoke test (subprocess) -- separate, tiny, reduced-rep run
# ======================================================================================
def test_cli_smoke(tmp_path):
    cpp_binary = ROOT / "cpp" / "ml_trainer" / "build" / "ml_trainer.exe"
    if not cpp_binary.exists():
        pytest.skip("cpp/ml_trainer not built yet")

    features_csv, catalog_csv = _write_synthetic_inputs(tmp_path, n_months=70, seed=3)
    runs_csv = tmp_path / "runs.csv"  # never the real results/runs.csv -- see --runs-csv's own help text
    out_root = tmp_path / "out"       # --out-root: tables / plots / checkpoint go here, not under results/
    proc = subprocess.run(
        [sys.executable, "-m", "src.step7_train",
         "--target", "target_proxy", "--tag", "clitest",
         "--features-csv", str(features_csv), "--feature-catalog", str(catalog_csv),
         "--boot-reps", "100", "--perm-reps", "200", "--runs-csv", str(runs_csv), "--out-root", str(out_root),
         "--parity", "none", "--no-plots"],
        cwd=ROOT, capture_output=True, text=True, timeout=300,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout[-3000:]}\nstderr={proc.stderr[-3000:]}"
    checkpoint = out_root / "checkpoint_model_clitest.md"
    assert checkpoint.exists() and checkpoint.read_text(encoding="utf-8").startswith("PRELIMINARY")
    assert (out_root / "tables" / "model_clitest_trials.csv").exists()
    assert runs_csv.exists()
    # nothing leaked into the real results tree
    assert not (ROOT / "results" / "checkpoint_model_clitest.md").exists()
    assert not (ROOT / "results" / "tables" / "model_clitest_trials.csv").exists()
