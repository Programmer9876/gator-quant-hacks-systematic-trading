"""
tests/test_overfit_review.py -- independent reviewer tests for src/lib/overfit.py.

Written by a second ("skeptical tester") pass, NOT the module's author. The idea is to
re-derive every number with a DIFFERENT implementation than the module uses:

  * PSR / DSR / E[max SR]: recomputed with Python's standard-library statistics.NormalDist
    (the module uses scipy.stats.norm), and checked against the worked numerical example
    printed in the paper itself:
      Bailey, D. H. & Lopez de Prado, M. (2014), "The Deflated Sharpe Ratio: Correcting
      for Selection Bias, Backtest Overfitting, and Non-Normality", Journal of Portfolio
      Management 40(5), 94-107.  Numerical example: N = 100 trials, annualized
      V[SR_n] = 1/2, best annualized SR = 2.5, T = 1250 daily obs, skew = -3,
      kurtosis = 10, 250 days/yr  ->  SR_0 ~= 0.1132 (daily), DSR ~= 0.9004.
  * Euler-Mascheroni constant: checked against -digamma(1), an independent definition.
  * E[max] approximation: checked against a Monte-Carlo maximum of N iid normals.
  * PBO (CSCV, Bailey, Borwein, Lopez de Prado & Zhu 2017, J. Computational Finance 20(4)):
    a NEW hand-worked 4x3 matrix (different from tests/test_overfit.py's) plus a small,
    separately written CSCV implementation compared on random matrices.
  * Backend parity / fallback: both backends on awkward inputs, and the "no C++ binary"
    path simulated with monkeypatch.

Kept fast: small reps everywhere.
"""
from __future__ import annotations

import itertools
import math
from statistics import NormalDist

import numpy as np
import pytest

from src.lib import overfit
from src.ml import compare_py_cpp

PHI = NormalDist()                     # stdlib standard normal: cdf() and inv_cdf()
GAMMA = 0.57721566490153286060         # Euler-Mascheroni constant (OEIS A001620)
HAVE_CPP = compare_py_cpp.find_cpp_binary() is not None


# ---------------------------------------------------------------- independent formulas
def my_psr(sr, n, skew, kurt, sr_star=0.0):
    """PSR, paper eq. 2 -- kurt is RAW kurtosis (3 for a normal distribution)."""
    var_term = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2
    return PHI.cdf((sr - sr_star) * math.sqrt(n - 1) / math.sqrt(var_term))


def my_emax(n_trials, v):
    """E[max SR] approximation, paper eq. 7 (via stdlib inverse normal)."""
    return math.sqrt(v) * ((1 - GAMMA) * PHI.inv_cdf(1 - 1 / n_trials)
                           + GAMMA * PHI.inv_cdf(1 - 1 / (n_trials * math.e)))


# ======================================================================================
# 1. constants and the E[max SR] formula
# ======================================================================================
def test_euler_mascheroni_constant_matches_independent_definition():
    from scipy.special import digamma
    assert overfit.EULER_MASCHERONI == pytest.approx(GAMMA, abs=1e-16)
    assert overfit.EULER_MASCHERONI == pytest.approx(-digamma(1.0), abs=1e-15)


@pytest.mark.parametrize("n_trials", [2, 3, 10, 100, 1000, 12870])
@pytest.mark.parametrize("v", [1e-4, 0.002, 0.5])
def test_expected_max_sharpe_matches_stdlib_implementation(n_trials, v):
    assert overfit.expected_max_sharpe(n_trials, v) == pytest.approx(my_emax(n_trials, v), rel=1e-12)


def test_expected_max_sharpe_is_close_to_monte_carlo_max_of_normals():
    """With V = 1, E[max] should approximate the mean maximum of N iid N(0,1) draws.
    It is an asymptotic (large-N) approximation: exact E[max of 10] = 1.5388 vs approx
    1.5746 (+2.3%), so allow 5% at N=10 and 2% for N >= 100."""
    rng = np.random.default_rng(7)
    for n_trials, tol in ((10, 0.05), (100, 0.02), (1000, 0.02)):
        mc = rng.standard_normal((4000, n_trials)).max(axis=1).mean()
        approx = overfit.expected_max_sharpe(n_trials, 1.0)
        assert approx == pytest.approx(mc, rel=tol), (n_trials, approx, mc)


def test_expected_max_sharpe_grows_with_trials_and_scales_with_sqrt_v():
    vals = [overfit.expected_max_sharpe(n, 1.0) for n in (2, 5, 20, 100, 1000)]
    assert all(a < b for a, b in zip(vals, vals[1:]))
    assert overfit.expected_max_sharpe(50, 4.0) == pytest.approx(2 * overfit.expected_max_sharpe(50, 1.0))


# ======================================================================================
# 2. PSR / DSR against the paper's own numerical example and the stdlib re-implementation
# ======================================================================================
def test_dsr_reproduces_paper_numerical_example():
    """Bailey & Lopez de Prado (2014) numerical example (all inputs de-annualized to daily,
    as the paper does): V = 0.5/250, N = 100, SR = 2.5/sqrt(250), T = 1250, skew = -3,
    kurt = 10.  Paper: SR_0 ~= 0.1132 and DSR ~= 0.9004.

    By hand:  sqrt(V) = 0.044721;  Phi^-1(0.99) = 2.326348;  Phi^-1(1 - 1/(100e)) = 2.679...
              SR_0 = 0.044721 * (0.422784*2.326348 + 0.577216*2.6797) ~= 0.11317
              SR   = 0.158114
              z    = (0.158114 - 0.113172) * sqrt(1249) / sqrt(1 + 3*0.158114 + 2.25*0.158114^2)
                   = 0.044942 * 35.3412 / 1.23718 ~= 1.2838   ->   Phi(1.2838) ~= 0.9004
    """
    V, N = 0.5 / 250, 100
    sr = 2.5 / math.sqrt(250)
    sr0 = overfit.expected_max_sharpe(N, V)
    assert sr0 == pytest.approx(0.1132, abs=5e-5)
    assert sr0 == pytest.approx(my_emax(N, V), rel=1e-12)

    psr_at_sr0 = overfit.probabilistic_sharpe_ratio(sr, 1250, -3.0, 10.0, sr_benchmark=sr0)
    assert psr_at_sr0 == pytest.approx(0.9004, abs=5e-5)
    assert psr_at_sr0 == pytest.approx(my_psr(sr, 1250, -3.0, 10.0, sr0), abs=1e-12)

    # The full deflated_sharpe_ratio() path: build 100 trial SRs whose sample variance is
    # EXACTLY V (standardize any 100 numbers, then rescale) -- result must equal the above.
    raw = np.random.default_rng(0).standard_normal(N)
    trials = (raw - raw.mean()) / raw.std(ddof=1) * math.sqrt(V)
    res = overfit.deflated_sharpe_ratio(sr, 1250, -3.0, 10.0, trials)
    assert res.n_trials == N
    assert res.variance_sr == pytest.approx(V, rel=1e-12)
    assert res.sr0 == pytest.approx(sr0, rel=1e-12)
    assert res.dsr == pytest.approx(0.9004, abs=5e-5)


def test_dsr_units_trap_annualized_inputs_give_a_very_different_answer():
    """Documents a caller hazard: the PSR formula needs the NON-annualized Sharpe at the
    sampling frequency of n_obs. Feeding the SAME example in annualized units (as stored in
    results/runs.csv's `sharpe` column, which src/lib/metrics.py annualizes) inflates the
    DSR from 0.90 to ~1.00. overfit.py does not guard against this."""
    sr0_ann = overfit.expected_max_sharpe(100, 0.5)
    wrong = overfit.probabilistic_sharpe_ratio(2.5, 1250, -3.0, 10.0, sr_benchmark=sr0_ann)
    assert wrong > 0.9999
    assert abs(wrong - 0.9004) > 0.09


@pytest.mark.parametrize("sr,n,skew,kurt,bench", [
    (0.1, 50, 0.0, 3.0, 0.0),
    (0.25, 36, -0.8, 5.5, 0.05),
    (-0.1, 120, 0.4, 2.2, 0.0),
    (0.5, 24, 1.2, 9.0, 0.3),
    (0.0, 10, 0.0, 3.0, 0.0),
])
def test_psr_matches_stdlib_implementation(sr, n, skew, kurt, bench):
    assert overfit.probabilistic_sharpe_ratio(sr, n, skew, kurt, bench) == pytest.approx(
        my_psr(sr, n, skew, kurt, bench), abs=1e-12)


def test_psr_basic_properties():
    # SR equal to the benchmark -> exactly 50%.
    assert overfit.probabilistic_sharpe_ratio(0.3, 60, -1.0, 7.0, 0.3) == pytest.approx(0.5, abs=1e-15)
    # Negative skew and fat tails make a positive Sharpe LESS trustworthy (paper section 3).
    base = overfit.probabilistic_sharpe_ratio(0.2, 60, 0.0, 3.0)
    assert overfit.probabilistic_sharpe_ratio(0.2, 60, -1.0, 3.0) < base
    assert overfit.probabilistic_sharpe_ratio(0.2, 60, 0.0, 8.0) < base
    # More observations -> more confidence.
    assert overfit.probabilistic_sharpe_ratio(0.2, 240, 0.0, 3.0) > base


def test_psr_nonpositive_variance_term_warns_and_returns_nan():
    # 1 - skew*sr + (kurt-1)/4*sr^2 = 1 - 3*1 + 0 < 0 with kurt=1
    with pytest.warns(UserWarning):
        assert math.isnan(overfit.probabilistic_sharpe_ratio(1.0, 50, 3.0, 1.0))


def test_dsr_random_inputs_match_independent_pipeline():
    rng = np.random.default_rng(42)
    for _ in range(25):
        trials = rng.normal(0.0, rng.uniform(0.02, 0.3), size=int(rng.integers(2, 400)))
        sr = float(trials.max())
        n_obs, skew, kurt = int(rng.integers(24, 2000)), float(rng.uniform(-1, 1)), float(rng.uniform(3, 8))
        v = float(np.var(trials, ddof=1))
        expected = my_psr(sr, n_obs, skew, kurt, my_emax(trials.size, v))
        res = overfit.deflated_sharpe_ratio(sr, n_obs, skew, kurt, trials)
        assert res.dsr == pytest.approx(expected, abs=1e-10)


def test_dsr_ignores_nan_trials():
    a = overfit.deflated_sharpe_ratio(0.2, 100, 0.0, 3.0, [0.1, np.nan, -0.05, 0.2, np.nan])
    b = overfit.deflated_sharpe_ratio(0.2, 100, 0.0, 3.0, [0.1, -0.05, 0.2])
    assert a.n_trials == 3 and a.dsr == pytest.approx(b.dsr, abs=1e-15)


# ======================================================================================
# 3. PBO: new hand example + independent CSCV implementation
# ======================================================================================
def my_cscv_pbo(M, S):
    """Separately written CSCV (Bailey et al. 2017) following notes/ML_SPEC.md section 5,
    vectorized with numpy (the reference is a plain loop)."""
    M = np.asarray(M, float)
    M = M[M.shape[0] % S:]
    blocks = np.array_split(np.arange(M.shape[0]), S)
    N = M.shape[1]

    def sharpe(rows):
        sd = rows.std(axis=0, ddof=1)
        out = np.full(N, -np.inf)
        ok = sd != 0
        out[ok] = rows.mean(axis=0)[ok] / sd[ok]
        return out

    lams = []
    for combo in itertools.combinations(range(S), S // 2):
        is_idx = np.concatenate([blocks[b] for b in combo])
        oos_idx = np.concatenate([blocks[b] for b in range(S) if b not in combo])
        n_star = int(np.argmax(sharpe(M[is_idx])))          # argmax -> lowest index on ties
        oos = sharpe(M[oos_idx])
        omega = (1 + np.sum(oos < oos[n_star])) / (N + 1)
        lams.append(math.log(omega / (1 - omega)))
    lams = np.array(lams)
    return lams, float(np.mean(lams <= 0))


# 4 periods x 3 strategies, S = 2 -> block0 = rows 0-1, block1 = rows 2-3.
#   A = [5, 4 | 0, -2]: block0 mean 4.5 sd 0.7071 -> SR 6.364 ; block1 mean -1 sd 1.414 -> SR -0.707
#   B = [1, 0 | 1,  0]: SR 0.707 in both blocks
#   C = [2, 1 | 4,  1]: block0 SR 1.5/0.7071 = 2.121          ; block1 mean 2.5 sd 2.121 -> SR 1.179
# combo {0}: IS=block0 -> best A (6.364); OOS SRs A -0.707, B 0.707, C 1.179 -> 0 below A
#            omega = 1/4, lambda = ln(1/3)
# combo {1}: IS=block1 -> best C (1.179); OOS SRs A 6.364, B 0.707, C 2.121 -> 1 below C (B)
#            omega = 2/4, lambda = ln(1) = 0  -> counts as overfit (spec: lambda <= 0)
# PBO = 2/2 = 1.0
HAND_M = np.array([[5, 1, 2], [4, 0, 1], [0, 1, 4], [-2, 0, 1]], float)
HAND_LAMBDAS = [math.log(1 / 3), 0.0]


def _backends():
    return ["python", "cpp"] if HAVE_CPP else ["python"]


@pytest.mark.parametrize("backend", _backends())
def test_pbo_new_hand_example(backend):
    res = overfit.pbo(HAND_M, S=2, backend=backend)
    assert res.backend == backend
    np.testing.assert_allclose(res.lambdas, HAND_LAMBDAS, atol=1e-12)
    assert res.pbo == 1.0
    lams, p = my_cscv_pbo(HAND_M, 2)
    np.testing.assert_allclose(lams, HAND_LAMBDAS, atol=1e-12)
    assert p == 1.0


@pytest.mark.parametrize("backend", _backends())
def test_pbo_drops_first_t_mod_s_rows(backend):
    junk = np.array([[1e6, -1e6, 3.0]])                 # row 0 must be ignored (5 mod 2 = 1)
    res = overfit.pbo(np.vstack([junk, HAND_M]), S=2, backend=backend)
    np.testing.assert_allclose(res.lambdas, HAND_LAMBDAS, atol=1e-12)


@pytest.mark.parametrize("backend", _backends())
def test_pbo_good_strategy_gives_low_pbo(backend):
    """One column has a real, consistent edge -> it wins IS and stays top OOS -> PBO 0."""
    rng = np.random.default_rng(3)
    M = rng.normal(0, 1, (64, 6))
    M[:, 2] += 1.5
    assert overfit.pbo(M, S=8, backend=backend).pbo == 0.0


@pytest.mark.parametrize("backend", _backends())
def test_pbo_matches_independent_cscv_on_random_matrices(backend):
    rng = np.random.default_rng(11)
    for T, N, S in [(40, 5, 4), (37, 4, 6), (64, 10, 8), (23, 3, 2)]:
        M = rng.normal(0.0, 1.0, (T, N))
        res = overfit.pbo(M, S=S, backend=backend)
        lams, p = my_cscv_pbo(M, S)
        assert len(res.lambdas) == math.comb(S, S // 2)
        np.testing.assert_allclose(res.lambdas, lams, atol=1e-12)
        assert res.pbo == pytest.approx(p, abs=1e-15)


@pytest.mark.parametrize("backend", _backends())
def test_pbo_constant_column_has_minus_inf_sharpe_and_is_never_picked(backend):
    rng = np.random.default_rng(5)
    M = rng.normal(0, 1, (16, 3))
    M[:, 0] = 0.25                                     # sd = 0 -> Sharpe = -inf (spec)
    res = overfit.pbo(M, S=4, backend=backend)
    lams, p = my_cscv_pbo(M, 4)
    np.testing.assert_allclose(res.lambdas, lams, atol=1e-12)
    assert res.pbo == pytest.approx(p)


# ======================================================================================
# 4. backend parity and fallback
# ======================================================================================
@pytest.mark.skipif(not HAVE_CPP, reason="cpp/ml_trainer/build/ml_trainer.exe not built")
def test_parity_bootstrap_awkward_lengths():
    rng = np.random.default_rng(8)
    for n, block in [(37, 5), (12, 12), (50, 1)]:
        out = overfit.backend_parity_check("bootstrap", series=rng.normal(0.001, 0.01, n),
                                           block=block, reps=60, seed=123)
        assert out["match"] is True, (n, block, out)


@pytest.mark.skipif(not HAVE_CPP, reason="cpp/ml_trainer/build/ml_trainer.exe not built")
def test_parity_permtest_with_nans_and_exact_r_obs():
    rng = np.random.default_rng(9)
    x = rng.normal(size=40)
    y = 0.4 * x + rng.normal(size=40)
    x[[3, 17]] = np.nan
    y[[5, 30]] = np.nan
    out = overfit.backend_parity_check("permtest", x=x, y=y, reps=80, seed=2024)
    assert out["match"] is True, out
    # r_obs equals numpy's Pearson r on pairwise-complete rows, for both backends.
    keep = ~np.isnan(x) & ~np.isnan(y)
    r_np = np.corrcoef(x[keep], y[keep])[0, 1]
    for backend in ("cpp", "python"):
        res = overfit.permtest(x, y, reps=20, seed=1, backend=backend)
        assert res.r_obs == pytest.approx(r_np, abs=1e-12)
        assert 1 / 21 <= res.p_value <= 1.0


@pytest.mark.skipif(not HAVE_CPP, reason="cpp/ml_trainer/build/ml_trainer.exe not built")
def test_parity_pbo_with_ties():
    M = np.tile(np.array([[1.0, 1.0, 0.5], [0.0, 0.0, 0.2], [2.0, 2.0, -0.1]]), (6, 1))  # cols 0,1 identical
    out = overfit.backend_parity_check("pbo", matrix=M, S=6)
    assert out["match"] is True, out


def test_bootstrap_quantiles_are_numpy_type7_of_reps():
    r = np.random.default_rng(1).normal(0.0005, 0.01, 30)
    res = overfit.block_bootstrap(r, block=4, reps=50, seed=99, backend="python")
    assert res.means.shape == (50,) and res.sharpes.shape == (50,)
    for q, v in res.mean_quantiles.items():
        assert v == pytest.approx(np.quantile(res.means, q), abs=1e-15)
    # Sharpe per rep = mean/sd(ddof=1)*sqrt(252) (spec) -- check one rep is consistent in sign
    assert np.all(np.sign(res.sharpes) == np.sign(res.means))


def test_fallback_to_python_when_no_cpp_binary(monkeypatch):
    monkeypatch.setattr(overfit, "find_cpp_binary", lambda: None)
    monkeypatch.setattr(compare_py_cpp, "find_cpp_binary", lambda: None)
    assert overfit._resolve_backend("auto") == "python"
    assert overfit.pbo(HAND_M, S=2).backend == "python"
    assert overfit.permtest([1, 2, 3, 4], [1, 3, 2, 4], reps=5, seed=1).backend == "python"
    out = overfit.backend_parity_check("pbo", matrix=HAND_M, S=2)
    assert out["cpp_available"] is False and out["match"] is None
    # Explicitly asking for cpp with no binary must fail loudly, not silently fall back.
    with pytest.raises(RuntimeError):
        overfit.pbo(HAND_M, S=2, backend="cpp")


@pytest.mark.skipif(not HAVE_CPP, reason="cpp/ml_trainer/build/ml_trainer.exe not built")
def test_auto_backend_uses_cpp_when_present_and_cleans_scratch():
    before = set(overfit.SCRATCH_DIR.glob("*")) if overfit.SCRATCH_DIR.exists() else set()
    assert overfit.pbo(HAND_M, S=2).backend == "cpp"
    after = set(overfit.SCRATCH_DIR.glob("*")) if overfit.SCRATCH_DIR.exists() else set()
    assert after - before == set()                     # per-call scratch dir removed


# ======================================================================================
# 5. ROUND 2 -- the new `periods_per_year` argument (units fix), re-derived independently
# ======================================================================================
# Independent pipeline: stdlib-only statistics (no numpy var, no scipy) so a shared bug in
# numpy/scipy usage could not hide on both sides.
def my_dsr_from_annualized(sr_ann, n_obs, skew, kurt, trial_srs_ann, periods_per_year):
    """De-annualize with the square-root-of-time rule (Lo 2002, 'The Statistics of Sharpe
    Ratios', Financial Analysts Journal 58(4): SR_annual = SR_period * sqrt(q)), then apply
    Bailey & Lopez de Prado (2014) eq. 7 (E[max]) and eq. 2 (PSR)."""
    import statistics
    root = math.sqrt(periods_per_year)
    sr = sr_ann / root
    trials = [t / root for t in trial_srs_ann if not math.isnan(t)]
    v = statistics.variance(trials)                  # sample variance, ddof = 1
    sr0 = my_emax(len(trials), v)
    return my_psr(sr, n_obs, skew, kurt, sr0), sr0, v


def test_r2_paper_example_from_annualized_inputs_by_hand():
    """Paper numerical example, stated ANNUALIZED (Bailey & Lopez de Prado 2014, JPM 40(5)):
    SR = 2.5/yr, variance of the 100 annualized trial SRs V = 0.5, N = 100, T = 1250 days,
    skew = -3, kurt = 10, 250 days/yr.  By hand, after dividing by sqrt(250) = 15.8114:
        SR = 0.158114, V = 0.5/250 = 0.002, sqrt(V) = 0.044721
        SR_0 = 0.044721*(0.422784*2.326348 + 0.577216*2.6797) = 0.11317
        DSR  = Phi(1.2838) = 0.9004   (paper prints 0.9004)"""
    raw = np.random.default_rng(123).standard_normal(100)       # different seed than builder
    trials_ann = (raw - raw.mean()) / raw.std(ddof=1) * math.sqrt(0.5)
    res = overfit.deflated_sharpe_ratio(2.5, 1250, -3.0, 10.0, trials_ann, periods_per_year=250)
    exp_dsr, exp_sr0, exp_v = my_dsr_from_annualized(2.5, 1250, -3.0, 10.0, list(trials_ann), 250)
    assert res.variance_sr == pytest.approx(exp_v, rel=1e-12) and exp_v == pytest.approx(0.002, rel=1e-12)
    assert res.sr0 == pytest.approx(exp_sr0, rel=1e-12) and exp_sr0 == pytest.approx(0.1132, abs=5e-5)
    assert res.dsr == pytest.approx(exp_dsr, abs=1e-12) and exp_dsr == pytest.approx(0.9004, abs=5e-5)


@pytest.mark.parametrize("ppy", [12, 52, 250, 252, 365.25])
def test_r2_periods_per_year_random_inputs_match_independent_pipeline(ppy):
    rng = np.random.default_rng(int(ppy * 4))
    for _ in range(10):
        trials = list(rng.normal(0.0, rng.uniform(0.2, 1.5), size=int(rng.integers(3, 300))))
        trials[0] = float("nan")                      # NaNs must be ignored in both paths
        sr = float(np.nanmax(trials))
        n_obs, skew, kurt = int(rng.integers(24, 3000)), float(rng.uniform(-1, 0.5)), float(rng.uniform(3, 9))
        res = overfit.deflated_sharpe_ratio(sr, n_obs, skew, kurt, trials, periods_per_year=ppy)
        exp_dsr, exp_sr0, exp_v = my_dsr_from_annualized(sr, n_obs, skew, kurt, trials, ppy)
        assert res.n_trials == len(trials) - 1
        assert res.variance_sr == pytest.approx(exp_v, rel=1e-10)
        assert res.sr0 == pytest.approx(exp_sr0, rel=1e-10)
        assert res.dsr == pytest.approx(exp_dsr, abs=1e-10)


def test_r2_deannualizing_sharpes_divides_variance_by_p_exactly():
    """Var(x / sqrt(p)) = Var(x) / p -- the docstring's claim that no separate 'divide V by p'
    step is needed."""
    x = np.random.default_rng(1).normal(0, 0.8, 57)
    a = overfit.deflated_sharpe_ratio(1.0, 500, 0.0, 3.0, x, periods_per_year=252)
    b = overfit.deflated_sharpe_ratio(1.0, 500, 0.0, 3.0, x)
    assert a.variance_sr == pytest.approx(b.variance_sr / 252, rel=1e-12)
    assert a.sr0 == pytest.approx(b.sr0 / math.sqrt(252), rel=1e-12)   # E[max] scales with sqrt(V)


def test_r2_periods_per_year_accepts_common_container_and_number_types():
    import pandas as pd
    trials = [0.4, -0.3, 1.1, 0.2, 0.0]
    ref = overfit.deflated_sharpe_ratio(1.2, 300, -0.2, 4.0, trials, periods_per_year=252)
    for make in (np.array, pd.Series, tuple, lambda t: (v for v in t)):
        for p in (252, 252.0, np.int64(252), np.float64(252)):
            r = overfit.deflated_sharpe_ratio(1.2, 300, -0.2, 4.0, make(trials), periods_per_year=p)
            assert r.dsr == pytest.approx(ref.dsr, abs=1e-15)
    assert overfit.deflated_sharpe_ratio(np.float64(1.2), 300, -0.2, 4.0, trials,
                                         periods_per_year=252).dsr == pytest.approx(ref.dsr, abs=1e-15)


def test_r2_unit_fix_independent_of_starting_frequency():
    """Annualized inputs + periods_per_year=12 must equal hand-converted MONTHLY inputs."""
    trials_m = np.random.default_rng(5).normal(0, 0.15, 40)           # monthly Sharpes
    sr_m = float(trials_m.max())
    direct = overfit.deflated_sharpe_ratio(sr_m, 96, -0.5, 5.0, trials_m)
    via_ann = overfit.deflated_sharpe_ratio(sr_m * math.sqrt(12), 96, -0.5, 5.0,
                                            trials_m * math.sqrt(12), periods_per_year=12)
    assert via_ann.dsr == pytest.approx(direct.dsr, abs=1e-12)
    assert via_ann.sr0 == pytest.approx(direct.sr0, rel=1e-12)


def _r2_runs_df():
    import pandas as pd
    return pd.DataFrame({
        "step": ["s5", "s5", "s5", "s5", "s7", "data_qa", "s7"],
        "sleeve": ["a", "a", "b", "c", "m", "x", "m"],
        "variant": ["v1", "v1", "v1", "v1", "t1", "q", "t2"],
        # s5/a/v1 logged twice -> LAST (2.0) kept; blanks dropped (not trials)
        "sharpe": [9.9, 2.0, -1.0, 0.5, "", "", 1.5],
    })


def test_r2_n_trials_from_runs_periods_per_year_by_hand():
    """By hand: kept annualized Sharpes = {a:2.0, b:-1.0, c:0.5, t2:1.5}. Mean 0.75; sample
    var = (1.25^2 + 1.75^2 + 0.25^2 + 0.75^2)/3 = (1.5625+3.0625+0.0625+0.5625)/3 = 1.75.
    De-annualized at 252 -> variance 1.75/252."""
    import statistics
    s = overfit.n_trials_from_runs(_r2_runs_df(), periods_per_year=252)
    assert s.n_trials == 4
    assert s.variance_sr == pytest.approx(1.75 / 252, rel=1e-12)
    assert sorted(s.sharpes * math.sqrt(252)) == pytest.approx(sorted([2.0, -1.0, 0.5, 1.5]), abs=1e-12)
    assert statistics.variance(list(s.sharpes)) == pytest.approx(s.variance_sr, rel=1e-12)
    # end to end: converted stats.sharpes into DSR == raw annualized + periods_per_year once
    a = overfit.deflated_sharpe_ratio(2.0 / math.sqrt(252), 1000, 0.0, 3.0, s.sharpes)
    raw = overfit.n_trials_from_runs(_r2_runs_df())
    b = overfit.deflated_sharpe_ratio(2.0, 1000, 0.0, 3.0, raw.sharpes, periods_per_year=252)
    assert a.dsr == pytest.approx(b.dsr, abs=1e-15) and a.sr0 == pytest.approx(b.sr0, abs=1e-15)


def test_r2_double_deannualizing_is_detectably_different():
    """Documents the 'pass periods_per_year to BOTH functions' hazard both docstrings warn
    about: sr0 shrinks by another sqrt(252), so the DSR changes."""
    s = overfit.n_trials_from_runs(_r2_runs_df(), periods_per_year=252)
    once = overfit.deflated_sharpe_ratio(2.0 / math.sqrt(252), 1000, 0.0, 3.0, s.sharpes)
    twice = overfit.deflated_sharpe_ratio(2.0 / math.sqrt(252), 1000, 0.0, 3.0, s.sharpes, periods_per_year=252)
    assert twice.sr0 == pytest.approx(once.sr0 / math.sqrt(252), rel=1e-12)
    assert abs(twice.dsr - once.dsr) > 1e-6


@pytest.mark.parametrize("bad", [0, -1, -252.0])
def test_r2_non_positive_periods_rejected(bad):
    with pytest.raises(ValueError):
        overfit.deflated_sharpe_ratio(0.5, 100, 0.0, 3.0, [0.1, 0.2, 0.3], periods_per_year=bad)
    with pytest.raises(ValueError):
        overfit.n_trials_from_runs(_r2_runs_df(), periods_per_year=bad)


def test_r2_periods_per_year_nan_does_not_return_a_plausible_number():
    """A NaN periods_per_year (e.g. a blank config cell) must NOT silently produce a finite,
    plausible-looking DSR. Either a ValueError or a NaN result is acceptable."""
    try:
        res = overfit.deflated_sharpe_ratio(0.5, 100, 0.0, 3.0, [0.1, 0.2, 0.3],
                                            periods_per_year=float("nan"))
    except ValueError:
        return
    assert math.isnan(res.dsr)


def test_r2_default_none_matches_independent_pipeline_at_p1():
    """periods_per_year=None == no conversion == independent pipeline at p = 1."""
    trials = [0.1, -0.2, 0.3, 0.0, 0.15]
    res = overfit.deflated_sharpe_ratio(0.2, 120, -0.3, 4.5, trials)
    exp_dsr, exp_sr0, _ = my_dsr_from_annualized(0.2, 120, -0.3, 4.5, trials, 1)
    assert res.dsr == pytest.approx(exp_dsr, abs=1e-12)
    assert res.sr0 == pytest.approx(exp_sr0, abs=1e-12)
    assert overfit.deflated_sharpe_ratio(0.2, 120, -0.3, 4.5, trials, periods_per_year=1).dsr == res.dsr


# ---------------------------------------------------------------- round 2: E[max], PBO extras
def test_r2_emax_hand_values_at_small_n():
    """By hand, V = 1, N = 2: Phi^-1(1 - 1/2) = 0, Phi^-1(1 - 1/(2e)) = Phi^-1(0.816060) =
    0.900453 (normal table), so E[max] = gamma * 0.900453 = 0.519755.  N = 100:
    0.422784*2.326348 + 0.577216*Phi^-1(0.996321) = 0.983531 + 0.577216*2.680210 = 2.530603."""
    assert overfit.expected_max_sharpe(2, 1.0) == pytest.approx(GAMMA * PHI.inv_cdf(1 - 1 / (2 * math.e)), rel=1e-12)
    assert overfit.expected_max_sharpe(2, 1.0) == pytest.approx(0.519755, abs=1e-6)
    assert overfit.expected_max_sharpe(100, 1.0) == pytest.approx(2.530603, abs=1e-6)


@pytest.mark.parametrize("backend", _backends())
def test_r2_pbo_second_hand_example_no_overfit(backend):
    """6 periods x 2 strategies, S = 2 (block0 rows 0-2, block1 rows 3-5).
       X = [1,2,3 | 1,2,3] (SR 2 in both halves), Y = [0,1,0 | 0,1,0] (SR 0.577 in both).
       combo {0}: IS best X; OOS X 2 > Y 0.577 -> 1 below X -> omega = 2/3, lambda = ln 2
       combo {1}: symmetric -> lambda = ln 2.   PBO = 0/2 = 0."""
    M = np.array([[1, 0], [2, 1], [3, 0], [1, 0], [2, 1], [3, 0]], float)
    res = overfit.pbo(M, S=2, backend=backend)
    np.testing.assert_allclose(res.lambdas, [math.log(2), math.log(2)], atol=1e-12)
    assert res.pbo == 0.0


@pytest.mark.skipif(not HAVE_CPP, reason="cpp/ml_trainer/build/ml_trainer.exe not built")
def test_r2_parity_on_larger_inputs_and_default_s16():
    rng = np.random.default_rng(77)
    out = overfit.backend_parity_check("pbo", matrix=rng.normal(0, 1, (96, 7)), S=16)
    assert out["match"] is True, out
    assert len(overfit.pbo(rng.normal(0, 1, (32, 3))).lambdas) == math.comb(16, 8)
    out = overfit.backend_parity_check("bootstrap", series=rng.normal(0, 0.01, 200), block=7, reps=300, seed=5)
    assert out["match"] is True, out
