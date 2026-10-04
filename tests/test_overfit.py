"""
tests/test_overfit.py -- tests for src/lib/overfit.py.

Three kinds of check, per the project's anti-overfitting mandate (notes/ANALYSIS_PLAN.md
"Overfitting controls"):

  1. PSR/DSR: a worked numerical example, computed by hand from Bailey & Lopez de Prado
     (2014)'s own formulas (every intermediate number shown in a comment, independently of
     src/lib/overfit.py's code), and checked against what the module actually returns.
  2. pbo(): a TINY hand-computable strategy matrix (4 periods x 2 strategies) where every
     one of the 6 combinatorial splits can be -- and below, IS -- worked out by hand.
  3. Backend parity: block_bootstrap/pbo/permtest run on both the C++ binary and the Python
     reference and must agree to within float-formatting noise. These SKIP (not fail) if
     cpp/ml_trainer/build/ml_trainer.exe has not been built yet on this machine, per the
     task spec ("backend parity if the C++ binary exists ... otherwise [skip]").

Plus a few smaller sanity/edge-case tests on n_trials_from_runs() and the backend plumbing.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.lib import overfit


# ======================================================================================
# 1. PSR / DSR worked example (Bailey & Lopez de Prado 2014, "The Deflated Sharpe Ratio",
#    Journal of Portfolio Management 40(5), eq. 1-2 for PSR and eq. 7 for E[max Sharpe])
# ======================================================================================
def test_psr_worked_example():
    """
    PSR(SR*) = Phi[ (SR_hat - SR*) * sqrt(n-1) / sqrt(1 - skew*SR_hat + (kurt-1)/4*SR_hat^2) ]

    Hand-worked inputs: SR_hat = 0.1, n = 50, skew = 0, kurt = 3 (normal), SR* = 0.

      numerator   = (0.1 - 0)  * sqrt(49)                     = 0.1 * 7              = 0.7
      denominator = sqrt(1 - 0*0.1 + (3-1)/4 * 0.1^2)
                  = sqrt(1 + 0.5 * 0.01) = sqrt(1.005)                               ~= 1.0024968828
      z           = 0.7 / 1.0024968828                                               ~= 0.6982565353
      PSR         = Phi(0.6982565353)   [standard normal CDF]                        ~= 0.7574916120

    (Phi(z) cross-checked independently via math.erf: Phi(z) = 0.5*(1+erf(z/sqrt(2))),
    which is a different code path from scipy.stats.norm.cdf used inside the module.)
    """
    sr, n, skew, kurt, sr_benchmark = 0.1, 50, 0.0, 3.0, 0.0

    numerator = (sr - sr_benchmark) * math.sqrt(n - 1)
    denominator = math.sqrt(1 - skew * sr + (kurt - 1) / 4.0 * sr * sr)
    z = numerator / denominator
    expected_psr = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

    assert numerator == pytest.approx(0.7, abs=1e-12)
    assert denominator == pytest.approx(1.0024968827881711, abs=1e-12)
    assert expected_psr == pytest.approx(0.7574916119977991, abs=1e-9)

    got = overfit.probabilistic_sharpe_ratio(sr, n, skew, kurt, sr_benchmark)
    assert got == pytest.approx(expected_psr, abs=1e-9)
    assert 0.0 <= got <= 1.0


def test_psr_benchmark_zero_is_default_and_higher_sr_is_more_probable():
    low = overfit.probabilistic_sharpe_ratio(0.05, 60, 0.0, 3.0, 0.0)
    high = overfit.probabilistic_sharpe_ratio(0.5, 60, 0.0, 3.0, 0.0)
    assert low < high
    # explicit sr_benchmark=0.0 must match the default
    assert overfit.probabilistic_sharpe_ratio(0.05, 60, 0.0, 3.0) == pytest.approx(low)


def test_psr_degenerate_n_returns_nan():
    assert math.isnan(overfit.probabilistic_sharpe_ratio(0.1, 1, 0.0, 3.0))
    assert math.isnan(overfit.probabilistic_sharpe_ratio(0.1, 0, 0.0, 3.0))


def test_expected_max_sharpe_worked_example():
    """
    E[max] = sqrt(V) * ( (1-gamma)*Phi^-1(1 - 1/N) + gamma*Phi^-1(1 - 1/(N*e)) )

    Hand-worked inputs: 5 trial Sharpes = [0.1, -0.2, 0.3, 0.0, 0.15].
      mean  = 0.35 / 5 = 0.07
      devs  = [0.03, -0.27, 0.23, -0.07, 0.08]
      sq    = [0.0009, 0.0729, 0.0529, 0.0049, 0.0064] -> sum = 0.138
      V (ddof=1) = 0.138 / 4 = 0.0345                         sqrt(V) ~= 0.1857417562
      N = 5: Phi^-1(1 - 1/5) = Phi^-1(0.8)                     ~=  0.8416212336
             Phi^-1(1 - 1/(5e)) = Phi^-1(0.9264241118)         ~=  1.4496656592
      gamma = 0.5772156649
      E[max] = 0.1857417562 * ((1-gamma)*0.8416212336 + gamma*1.4496656592)
             ~= 0.1857417562 * (0.4227069... which multiplies out to)           ~= 0.2215145042
    """
    trial_srs = [0.1, -0.2, 0.3, 0.0, 0.15]
    variance = sum((x - 0.07) ** 2 for x in trial_srs) / 4
    assert variance == pytest.approx(0.0345, abs=1e-12)

    got = overfit.expected_max_sharpe(n_trials=5, variance_sr=variance)
    assert got == pytest.approx(0.22151450419407748, abs=1e-9)


def test_expected_max_sharpe_needs_at_least_two_trials():
    assert overfit.expected_max_sharpe(1, 0.5) == 0.0
    assert overfit.expected_max_sharpe(0, 0.5) == 0.0
    assert overfit.expected_max_sharpe(10, 0.0) == 0.0


def test_deflated_sharpe_ratio_worked_example():
    """
    DSR = PSR(SR_0) with SR_0 = expected_max_sharpe(trial_srs), evaluated at the selected
    strategy's own (sr, n_obs, skew, kurt) -- Bailey & Lopez de Prado (2014) section 4.

    Continuing the two examples above: trial_srs = [0.1, -0.2, 0.3, 0.0, 0.15] -> SR_0 ~=
    0.22151450419407748 (test above). Selected strategy: sr = 0.2, n_obs = 120,
    skew = -0.3, kurt = 4.5.

      numerator   = (0.2 - 0.22151450419407748) * sqrt(119)   ~= -0.23469553254231373
      denominator = sqrt(1 - (-0.3)*0.2 + (4.5-1)/4*0.2^2)
                  = sqrt(1 + 0.06 + 0.035)  = sqrt(1.095)       ~=  1.0464224768228174
      z           = numerator / denominator                     ~= -0.22428372644947772
      DSR = Phi(z)                                               ~=  0.41126826904661506
    """
    trial_srs = [0.1, -0.2, 0.3, 0.0, 0.15]
    sr, n_obs, skew, kurt = 0.2, 120, -0.3, 4.5

    result = overfit.deflated_sharpe_ratio(sr, n_obs, skew, kurt, trial_srs)

    assert result.n_trials == 5
    assert result.variance_sr == pytest.approx(0.0345, abs=1e-12)
    assert result.sr0 == pytest.approx(0.22151450419407748, abs=1e-9)
    assert result.dsr == pytest.approx(0.41126826904661506, abs=1e-9)

    # Cross-check: calling probabilistic_sharpe_ratio directly with sr0 as the benchmark
    # must reproduce the exact same DSR (that's the whole definition of DSR).
    direct = overfit.probabilistic_sharpe_ratio(sr, n_obs, skew, kurt, sr_benchmark=result.sr0)
    assert direct == pytest.approx(result.dsr, abs=1e-12)


def test_deflated_sharpe_ratio_with_one_trial_equals_plain_psr():
    """Fewer than 2 trials -> no "best of many" selection happened -> SR_0 = 0 -> DSR
    collapses to the plain PSR(SR*=0)."""
    result = overfit.deflated_sharpe_ratio(0.3, 80, 0.1, 3.2, trial_srs=[0.3])
    assert result.n_trials == 1
    assert result.sr0 == 0.0
    plain_psr = overfit.probabilistic_sharpe_ratio(0.3, 80, 0.1, 3.2, sr_benchmark=0.0)
    assert result.dsr == pytest.approx(plain_psr)


def test_deflated_sharpe_ratio_more_trials_is_a_bigger_haircut():
    """More competing trials with the same spread -> a higher bar (sr0) -> a lower DSR for
    the exact same selected strategy -- the core point of the deflated Sharpe ratio."""
    base_trials = [0.05, -0.05, 0.1, -0.1]
    many_trials = base_trials * 20  # same variance, 20x the trial count
    few = overfit.deflated_sharpe_ratio(0.3, 100, 0.0, 3.0, base_trials)
    many = overfit.deflated_sharpe_ratio(0.3, 100, 0.0, 3.0, many_trials)
    assert many.n_trials > few.n_trials
    assert many.sr0 > few.sr0
    assert many.dsr < few.dsr


def test_deflated_sharpe_ratio_periods_per_year_deannualizes_like_the_paper():
    """
    Units regression test for the `periods_per_year` argument (added for a review finding:
    deflated_sharpe_ratio()'s formula needs NON-annualized Sharpes, but results/runs.csv's
    `sharpe` column -- src/lib/metrics.py -- is annualized, and nothing used to say so).

    Bailey & Lopez de Prado (2014)'s own numerical example states its inputs ANNUALIZED (250
    trading days/year): N=100 trials, annualized SR of the selected strategy = 2.5, annualized
    variance across the 100 trial Sharpes V=0.5, T=1250 DAILY observations, skew=-3, kurt=10
    -> the paper's own answer: SR_0 ~= 0.1132 (daily), DSR ~= 0.9004 (see
    tests/test_overfit_review.py::test_dsr_reproduces_paper_numerical_example, which feeds
    the already-de-annualized daily numbers directly). Passing periods_per_year=250 here must
    de-annualize sr=2.5 and trial_srs (built to have sample variance, ddof=1, of EXACTLY 0.5)
    to reproduce that same daily-unit answer -- the fix for
    tests/test_overfit_review.py::test_dsr_units_trap_annualized_inputs_give_a_very_different_answer,
    which documents what periods_per_year=None with these same annualized inputs wrongly
    gives instead (DSR > 0.9999).
    """
    rng = np.random.default_rng(0)
    raw = rng.standard_normal(100)
    trial_srs_annualized = (raw - raw.mean()) / raw.std(ddof=1) * math.sqrt(0.5)  # V=0.5 exactly

    result = overfit.deflated_sharpe_ratio(
        sr=2.5, n_obs=1250, skew=-3.0, kurt=10.0,
        trial_srs=trial_srs_annualized, periods_per_year=250,
    )

    assert result.n_trials == 100
    assert result.variance_sr == pytest.approx(0.5 / 250, rel=1e-9)
    assert result.sr0 == pytest.approx(0.1132, abs=5e-5)
    assert result.dsr == pytest.approx(0.9004, abs=5e-5)

    # Must agree exactly with calling periods_per_year=None on already-de-annualized inputs.
    direct = overfit.deflated_sharpe_ratio(
        sr=2.5 / math.sqrt(250), n_obs=1250, skew=-3.0, kurt=10.0,
        trial_srs=trial_srs_annualized / math.sqrt(250),
    )
    assert result.dsr == pytest.approx(direct.dsr, abs=1e-12)
    assert result.sr0 == pytest.approx(direct.sr0, abs=1e-12)


def test_deflated_sharpe_ratio_periods_per_year_none_keeps_old_behavior():
    """Default (periods_per_year=None) must be byte-identical to before this argument
    existed -- the worked example above re-derives a DIFFERENT result with the SAME inputs
    once periods_per_year=250 is added, so this pins down that omitting it changes nothing."""
    trial_srs = [0.1, -0.2, 0.3, 0.0, 0.15]
    result = overfit.deflated_sharpe_ratio(0.2, 120, -0.3, 4.5, trial_srs)
    assert result.dsr == pytest.approx(0.41126826904661506, abs=1e-9)


def test_deflated_sharpe_ratio_rejects_non_positive_periods_per_year():
    with pytest.raises(ValueError, match="periods_per_year"):
        overfit.deflated_sharpe_ratio(0.1, 100, 0.0, 3.0, [0.1, 0.2], periods_per_year=0)
    with pytest.raises(ValueError, match="periods_per_year"):
        overfit.deflated_sharpe_ratio(0.1, 100, 0.0, 3.0, [0.1, 0.2], periods_per_year=-12)


# ======================================================================================
# 2. pbo() on a tiny hand-computable matrix (Bailey, Borwein, Lopez de Prado & Zhu 2017)
# ======================================================================================
def test_pbo_hand_computable_matrix():
    """
    4 periods x 2 strategies, S=4 (so T mod S = 0 and each of the 4 CSCV blocks is exactly
    one period/row):  A = [1, 2, 3, 4]  (rising),  B = [4, 3, 2, 1]  (falling) -- a perfect
    mirror-image pair. For 2 values [x, y], Sharpe = mean/sd(ddof=1) reduces to
    (x+y) / (sqrt(2)*|x-y|), which is used below to hand-check every one of the
    C(4,2) = 6 in-sample/out-of-sample block splits (itertools.combinations order):

      IS blocks (0,1) -> OOS (2,3): IS Sharpes [A=1.5*sqrt2, B=3.5*sqrt2] -> n*=B (index1);
        OOS Sharpes [A=3.5*sqrt2, B=1.5*sqrt2] -> target=OOS_B=1.5*sqrt2; both OOS values
        are >= target (B ties itself, A is bigger) -> n_below=0 -> omega=(1+0)/3=1/3
        -> lambda_c = ln(0.5) ~= -0.6931471805599453
      IS (0,2) -> OOS (1,3): same shape (n*=B again) -> lambda_c = ln(0.5)
      IS (0,3) -> OOS (1,2): IS Sharpes tie [A=B=2.5*sqrt2/3] -> n*=A (ties -> lowest
        index); OOS Sharpes also tie [A=B=2.5*sqrt2] -> target=OOS_A, n_below=0 (B ties,
        not strictly below) -> lambda_c = ln(0.5)
      IS (1,2) -> OOS (0,3): mirror of the above -> lambda_c = ln(0.5)
      IS (1,3) -> OOS (0,2): n*=A -> lambda_c = ln(0.5)
      IS (2,3) -> OOS (0,1): n*=A -> lambda_c = ln(0.5)

    Every one of the 6 splits gives omega = 1/3 -> lambda_c = ln(1/3 / (2/3)) = ln(0.5) < 0,
    so PBO = 6/6 = 1.0: with this perfectly mirror-imaged pair, whichever strategy looks
    best in-sample is *guaranteed* to be the worse one out-of-sample -- the textbook
    "overfit" signature CSCV is built to catch.
    """
    matrix = np.array([[1.0, 4.0], [2.0, 3.0], [3.0, 2.0], [4.0, 1.0]])

    result = overfit.pbo(matrix, S=4, backend="python")

    assert result.backend == "python"
    assert result.lambdas.shape == (6,)
    expected_lambda = math.log(0.5)
    assert result.lambdas == pytest.approx(np.full(6, expected_lambda), abs=1e-9)
    assert result.pbo == pytest.approx(1.0)


def test_pbo_rejects_nan_matrix():
    matrix = np.array([[1.0, np.nan], [2.0, 3.0], [3.0, 2.0], [4.0, 1.0]])
    with pytest.raises(ValueError, match="NaN"):
        overfit.pbo(matrix, S=4, backend="python")


def test_pbo_requires_even_s_via_backend():
    # S=3 is odd -> notes/ML_SPEC.md 'pbo' requires an even S; the Python reference raises.
    matrix = np.ones((6, 2))
    with pytest.raises(ValueError):
        overfit.pbo(matrix, S=3, backend="python")


# ======================================================================================
# n_trials_from_runs(): counting distinct variants + their Sharpe variance
# ======================================================================================
def _fake_runs_df():
    rows = [
        # (step, sleeve, variant, sharpe) -- two logged Sharpes for the SAME variant
        # (a re-run); only the LAST one should count.
        ("step2", "A", "baseline", 0.40),
        ("step2", "A", "baseline", 0.55),      # re-run of the row above -> same trial
        ("step2", "A", "z_capped_1", 0.10),
        ("step2", "B", "baseline", -0.20),
        ("data_qa", "none", "vision_check", None),   # not a trial: no Sharpe
        ("step2", "B", "z_capped_3", ""),            # not a trial: blank Sharpe
    ]
    return pd.DataFrame(rows, columns=["step", "sleeve", "variant", "sharpe"])


def test_n_trials_from_runs_counts_distinct_variants_and_drops_unscored_rows():
    stats = overfit.n_trials_from_runs(_fake_runs_df())
    # 3 distinct (step, sleeve, variant) trials with a numeric Sharpe:
    # (step2,A,baseline)=0.55 [last], (step2,A,z_capped_1)=0.10, (step2,B,baseline)=-0.20
    assert stats.n_trials == 3
    assert sorted(stats.sharpes.tolist()) == pytest.approx(sorted([0.55, 0.10, -0.20]))
    expected_var = np.var([0.55, 0.10, -0.20], ddof=1)
    assert stats.variance_sr == pytest.approx(expected_var)


def test_n_trials_from_runs_feeds_directly_into_deflated_sharpe_ratio():
    stats = overfit.n_trials_from_runs(_fake_runs_df())
    result = overfit.deflated_sharpe_ratio(0.5, 100, 0.0, 3.0, trial_srs=stats.sharpes)
    assert result.n_trials == stats.n_trials
    assert result.variance_sr == pytest.approx(stats.variance_sr)


def test_n_trials_from_runs_on_the_real_project_runs_csv_does_not_crash():
    """Smoke test against the actual results/runs.csv other workflows are appending to
    (read-only; this test never writes to it) -- just checks the function tolerates
    whatever shape that live file currently has."""
    from src.config import RUNS_CSV
    if not RUNS_CSV.exists():
        pytest.skip("results/runs.csv does not exist yet")
    stats = overfit.n_trials_from_runs(RUNS_CSV)
    assert stats.n_trials >= 0
    assert stats.sharpes.shape == (stats.n_trials,)


def test_n_trials_from_runs_missing_column_raises():
    df = pd.DataFrame({"step": ["a"], "sleeve": ["b"]})
    with pytest.raises(ValueError, match="missing column"):
        overfit.n_trials_from_runs(df)


def test_n_trials_from_runs_periods_per_year_deannualizes_sharpes():
    """results/runs.csv's `sharpe` column is annualized (src/lib/metrics.py: mean/std*
    sqrt(periods)); `periods_per_year` must divide it back down to what
    deflated_sharpe_ratio() needs -- see both functions' docstrings (review 'Blocking' note:
    the DSR units trap)."""
    stats_raw = overfit.n_trials_from_runs(_fake_runs_df())              # old default: unchanged
    stats_deann = overfit.n_trials_from_runs(_fake_runs_df(), periods_per_year=252)

    assert stats_deann.n_trials == stats_raw.n_trials
    np.testing.assert_allclose(stats_deann.sharpes, stats_raw.sharpes / math.sqrt(252))
    assert stats_deann.variance_sr == pytest.approx(
        np.var(stats_raw.sharpes / math.sqrt(252), ddof=1)
    )


def test_n_trials_from_runs_periods_per_year_feeds_straight_into_dsr_without_double_dividing():
    """Once n_trials_from_runs() has de-annualized, deflated_sharpe_ratio() must be called
    with its OWN periods_per_year left at the default (None) -- passing it again would divide
    by sqrt(periods_per_year) a second time."""
    stats = overfit.n_trials_from_runs(_fake_runs_df(), periods_per_year=252)
    result = overfit.deflated_sharpe_ratio(0.5 / math.sqrt(252), 100, 0.0, 3.0,
                                            trial_srs=stats.sharpes)
    assert result.n_trials == stats.n_trials
    assert result.variance_sr == pytest.approx(stats.variance_sr)


def test_n_trials_from_runs_rejects_non_positive_periods_per_year():
    with pytest.raises(ValueError, match="periods_per_year"):
        overfit.n_trials_from_runs(_fake_runs_df(), periods_per_year=0)


# ======================================================================================
# block_bootstrap / permtest: basic behavior on the Python backend (always available)
# ======================================================================================
def test_block_bootstrap_python_backend_is_deterministic_and_shaped_right():
    rng = np.random.default_rng(0)
    series = rng.normal(loc=0.001, scale=0.01, size=40)

    r1 = overfit.block_bootstrap(series, block=5, reps=200, seed=42, backend="python")
    r2 = overfit.block_bootstrap(series, block=5, reps=200, seed=42, backend="python")

    assert r1.backend == "python"
    assert r1.means.shape == (200,)
    assert r1.sharpes.shape == (200,)
    np.testing.assert_array_equal(r1.means, r2.means)       # same seed -> identical resamples
    np.testing.assert_array_equal(r1.sharpes, r2.sharpes)
    assert set(r1.mean_quantiles.keys()) == set(overfit.QUANTILE_LEVELS)
    assert r1.mean_quantiles[0.5] == pytest.approx(np.median(r1.means))


def test_block_bootstrap_rejects_nan_series():
    with pytest.raises(ValueError, match="NaN"):
        overfit.block_bootstrap([0.01, float("nan"), 0.02], block=2, reps=10, seed=1, backend="python")


def test_permtest_python_backend_detects_real_correlation_vs_shuffled():
    rng = np.random.default_rng(1)
    x = rng.normal(size=60)
    y = 3.0 * x + rng.normal(scale=0.1, size=60)   # strongly correlated with x

    result = overfit.permtest(x, y, reps=500, seed=7, backend="python")

    assert result.backend == "python"
    assert abs(result.r_obs) > 0.9
    assert result.r_perms.shape == (500,)
    # a strong real correlation should look nothing like a shuffled (null) one
    assert result.p_value < 0.05


def test_permtest_handles_nan_pairwise():
    x = np.array([1.0, 2.0, np.nan, 4.0, 5.0])
    y = np.array([1.1, 2.1, 3.1, np.nan, 5.1])
    # Only rows 0, 4 are pairwise non-NaN in BOTH -- just check it runs and returns a
    # finite result rather than crashing on the NaNs.
    result = overfit.permtest(x, y, reps=50, seed=3, backend="python")
    assert math.isfinite(result.r_obs)
    assert 0.0 <= result.p_value <= 1.0


# ======================================================================================
# backend plumbing
# ======================================================================================
def test_resolve_backend_rejects_unknown_name():
    with pytest.raises(ValueError):
        overfit._resolve_backend("gpu")


def test_resolve_backend_auto_picks_something_real():
    resolved = overfit._resolve_backend("auto")
    assert resolved in ("cpp", "python")
    if overfit.find_cpp_binary() is not None:
        assert resolved == "cpp"
    else:
        assert resolved == "python"


# ======================================================================================
# 3. Backend parity: C++ binary vs Python reference (skip if the binary isn't built)
# ======================================================================================
_CPP_AVAILABLE = overfit.find_cpp_binary() is not None
_skip_no_cpp = pytest.mark.skipif(not _CPP_AVAILABLE, reason="cpp/ml_trainer binary not built on this machine")


@_skip_no_cpp
def test_backend_parity_bootstrap():
    rng = np.random.default_rng(2)
    series = rng.normal(loc=0.0005, scale=0.02, size=36).tolist()
    report = overfit.backend_parity_check("bootstrap", series=series, block=4, reps=100, seed=123)
    assert report["cpp_available"] is True
    assert report["match"] is True, report


@_skip_no_cpp
def test_backend_parity_pbo():
    matrix = np.array([[1.0, 4.0], [2.0, 3.0], [3.0, 2.0], [4.0, 1.0],
                        [2.0, 2.0], [1.0, 3.0], [4.0, 0.0], [0.5, 1.5]])
    report = overfit.backend_parity_check("pbo", matrix=matrix, S=4)
    assert report["cpp_available"] is True
    assert report["match"] is True, report


@_skip_no_cpp
def test_backend_parity_permtest():
    rng = np.random.default_rng(4)
    x = rng.normal(size=30).tolist()
    y = (rng.normal(size=30) + 0.5 * np.array(x)).tolist()
    report = overfit.backend_parity_check("permtest", x=x, y=y, reps=100, seed=99)
    assert report["cpp_available"] is True
    assert report["match"] is True, report


def test_backend_parity_check_unknown_kind_raises():
    with pytest.raises(ValueError):
        overfit.backend_parity_check("walkforward")
