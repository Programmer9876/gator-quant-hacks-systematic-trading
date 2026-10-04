"""
Tests for the Python-vs-C++ ML trainer comparison harness (src/ml/compare_py_cpp.py),
plus a couple of format-sanity checks on its synthetic test data (src/ml/make_synthetic.py).

How this file is organized:
  1. A module-scoped fixture runs the ENTIRE "quick" comparison suite exactly once
     (cmp.run_all(quick=True)) -- small dataset sizes, fast, so the whole test file
     finishes in a couple of seconds even while other heavy jobs share this laptop.
  2. One pytest test per case in that suite, each just looking up its own row and
     asserting it is a PASS. If a case comes back SKIP (because src/ml/trainer_py.py
     or cpp/ml_trainer/ isn't built yet), the test SKIPS too, with the harness's own
     explanation -- this is expected while other agents are still writing those files,
     not a failure of this test file.
  3. A couple of standalone tests on make_synthetic.py's output format itself, which
     have no dependency on either trainer and should always pass.

Tolerances come straight from notes/ML_SPEC.md section 6 via compare_py_cpp.py's
LINEAR_ATOL/LINEAR_RTOL (ridge/enet/logit: |difference| <= 1e-9) and EXACT_ATOL/
EXACT_RTOL (gbm + every heavy statistic: exact equality) -- this file does not repeat
those numbers, it just trusts the PASS/FAIL verdict compare_py_cpp.py already computed
with them.
"""

import numpy as np
import pandas as pd
import pytest

from src.config import TABLES
from src.ml import compare_py_cpp as cmp
from src.ml.make_synthetic import make_dataset, make_return_series, make_strategy_matrix, make_xy_pair

# Every case name compare_py_cpp.run_all() is expected to produce (see its
# PLANNED_CASES). Listed here explicitly, rather than just looping over whatever the
# results table happens to contain, so that a case silently disappearing (e.g. a typo
# in a future edit) shows up as a named test failure instead of just not being checked.
WALKFORWARD_PREDICTION_CASES = [
    "walkforward_ridge",
    "walkforward_ridge_inner_cv",
    "walkforward_enet",
    "walkforward_logit",
    "walkforward_logit_separable",
    "walkforward_logit_inner_cv",
    "walkforward_gbm",
]
WALKFORWARD_COEF_CASES = [
    "walkforward_ridge_coefs",
    "walkforward_ridge_inner_cv_coefs",
    "walkforward_enet_coefs",
    "walkforward_logit_coefs",
    "walkforward_logit_separable_coefs",
    "walkforward_logit_inner_cv_coefs",
]
HEAVY_STAT_CASES = ["bootstrap_block", "pbo_cscv", "permtest_corr"]


@pytest.fixture(scope="module")
def results():
    """Runs the full quick-mode comparison once per test session and reuses it."""
    return cmp.run_all(quick=True)


def _assert_case_passes(results, case_name):
    row = results.get(case_name)
    assert row is not None, f"no result row named {case_name!r} -- did compare_py_cpp.py's case list change?"
    if row["status"] == "SKIP":
        pytest.skip(row["note"])
    assert row["status"] == "PASS", (
        f"{case_name} FAILED: {row['note']} "
        f"(max_abs_diff={row['max_abs_diff']}, max_rel_diff={row['max_rel_diff']}, "
        f"n_mismatched_cells={row['n_mismatched_cells']})"
    )


def test_not_ready_reason_is_visible(results):
    """Not a real check -- just makes sure that if EVERYTHING is skipped, pytest's
    output says why (instead of 15 identically-worded individual skips burying it)."""
    if results.not_ready_reason:
        pytest.skip(results.not_ready_reason)


@pytest.mark.parametrize("case_name", WALKFORWARD_PREDICTION_CASES)
def test_walkforward_predictions_match(results, case_name):
    """preds.csv: ridge/enet/logit within 1e-9, gbm exact (ML_SPEC.md section 6)."""
    _assert_case_passes(results, case_name)


@pytest.mark.parametrize("case_name", WALKFORWARD_COEF_CASES)
def test_walkforward_coefficients_match(results, case_name):
    """coefs.csv for the three linear models (gbm has none to compare, spec section 4)."""
    _assert_case_passes(results, case_name)


@pytest.mark.parametrize("case_name", WALKFORWARD_PREDICTION_CASES + WALKFORWARD_COEF_CASES)
def test_walkforward_results_are_bit_for_bit_identical(results, case_name):
    """Since notes/ML_SPEC.md sections 11-12 (one Hessian order, the trainers' own exp/log1p, the
    intercept added after the dot product) the two trainers do not merely agree to 1e-9 on any
    model: every number is identical. exact_match_rate is the share of numeric cells that are
    exactly equal (or both NaN); max_abs_diff must be exactly 0."""
    _assert_case_passes(results, case_name)
    row = results.get(case_name)
    assert row["max_abs_diff"] == 0.0 and row["exact_match_rate"] == 1.0, (
        f"{case_name}: passes the 1e-9 tolerance but is not bit-identical "
        f"(max_abs_diff={row['max_abs_diff']}, exact_match_rate={row['exact_match_rate']})")


@pytest.mark.parametrize("case_name", HEAVY_STAT_CASES)
def test_heavy_statistics_match_exactly(results, case_name):
    """bootstrap / pbo / permtest: exact equality expected (ML_SPEC.md section 6)."""
    _assert_case_passes(results, case_name)


def test_cpp_gives_same_answer_regardless_of_thread_count(results):
    """ML_SPEC.md section 0: parallelism only ever runs independent fits side by side,
    so the C++ binary must produce the EXACT same preds.csv with n_threads=1 as with
    n_threads=0 (all cores) -- only the wall-clock time may differ."""
    _assert_case_passes(results, "gbm_threads")


def test_results_table_was_written(results):
    """compare_py_cpp.py must always leave results/tables/ml_py_vs_cpp.csv behind,
    whether every case passed, some were skipped, or (hopefully never) something failed
    -- it is the one file a human or another agent would open to see the verdict."""
    path = TABLES / "ml_py_vs_cpp.csv"
    assert path.exists(), f"{path} was not written"
    on_disk = pd.read_csv(path)
    assert list(on_disk["case"]) == list(results.df["case"])


# ===================================================================================
# Format sanity checks on the synthetic test data itself (no trainer needed for these)
# ===================================================================================
def test_synthetic_dataset_matches_ml_spec_layout():
    """Checks make_dataset()'s output against notes/ML_SPEC.md section 1's exact rules:
    column order, row order, the 20-35 day horizon, the unrealized-y tail, the
    deliberately awkward constant/near-duplicate feature columns."""
    df = make_dataset(n_features=6, seed=42, end_month="2013-12", tail_unrealized=4)

    assert list(df.columns[:4]) == ["row_id", "decision_ts", "target_end", "y"]
    assert list(df.columns[4:]) == [f"f{k}" for k in range(6)]
    assert list(df["row_id"]) == list(range(len(df)))

    decision = pd.to_datetime(df["decision_ts"])
    assert decision.is_monotonic_increasing  # sorted by decision_ts, as the spec requires

    target_end = pd.to_datetime(df["target_end"])
    horizon_days = (target_end - decision).dt.days
    assert horizon_days.between(20, 35).all()

    # the most recent `tail_unrealized` rows (and only those) are NaN
    assert df["y"].iloc[-4:].isna().all()
    assert df["y"].iloc[:-4].notna().all()

    # one feature column is a constant (every value identical, zero variance)
    feature_cols = df.filter(regex=r"^f\d+$")
    assert (feature_cols.std(skipna=True) < 1e-8).any()

    # one feature column is a near-duplicate of another (correlation ~1)
    corr = feature_cols.corr().abs().to_numpy().copy()  # pandas can hand back a
    # read-only array here (copy-on-write); fill_diagonal needs to write, hence .copy()
    np.fill_diagonal(corr, 0.0)
    assert np.nanmax(corr) > 0.999


def test_synthetic_separable_mode_is_signed_by_feature_zero():
    """y_mode="separable" must give logistic regression a perfectly separable problem:
    sign(y) == sign(f0) for every row, with no noise at all."""
    df = make_dataset(
        n_features=5, seed=7, end_month="2013-06", y_mode="separable",
        tail_unrealized=0, feature_nan_prob=0.0,
    )
    assert (df["y"] != 0).all()
    assert ((df["y"] > 0) == (df["f0"] > 0)).all()


def test_synthetic_dataset_rejects_too_few_features():
    with pytest.raises(ValueError):
        make_dataset(n_features=2)


def test_synthetic_stat_helpers_have_the_right_shape():
    """Quick shape/sanity check on the bootstrap/pbo/permtest input generators --
    these have no ML_SPEC.md format rules of their own (the trainer's CLI decides the
    file format), just basic "did we build a sensible array" checks."""
    r = make_return_series(n=40, seed=1)
    assert r.shape == (40,)
    assert np.isfinite(r).all()  # the bootstrap command requires a complete series

    m = make_strategy_matrix(n_rows=32, n_strategies=4, seed=2)
    assert m.shape == (32, 4)
    assert not m.isna().any().any()  # the pbo command requires a complete matrix

    xy = make_xy_pair(n=50, seed=3)
    assert list(xy.columns) == ["x", "y"]
    assert len(xy) == 50
    assert xy["x"].isna().any() and xy["y"].isna().any()  # permtest exercises pairwise-NaN handling
