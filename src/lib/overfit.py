"""
overfit.py -- overfitting controls for trained models and "best of many" selected variants.

PLAIN-ENGLISH OVERVIEW (read this first)
------------------------------------------------------------------------------------
A backtested Sharpe ratio looks better than the strategy's TRUE (future) Sharpe for two
reasons this file corrects for:

  1. A SHORT sample. Even a strategy with zero true skill shows a positive Sharpe about
     half the time, and a noisy one. `probabilistic_sharpe_ratio()` (PSR) answers "given
     how few months/trades we have, and how skewed/fat-tailed the returns are, how
     confident can we really be that the true Sharpe beats some benchmark (often 0)?"

  2. TRYING MANY VARIANTS and reporting only the best one (a correlation sweep, a grid of
     sleeve parameters, a model hyperparameter search -- see results/runs.csv, which logs
     every variant ever tried). Even with pure noise, the BEST of N tries has a Sharpe
     well above 0 just by luck -- `expected_max_sharpe()` estimates how much, and
     `deflated_sharpe_ratio()` (DSR) is just PSR with that "how much better than 0 does
     the best of N noise strategies look" number used as the benchmark instead of 0.

Both are from Bailey & Lopez de Prado (2014), "The Deflated Sharpe Ratio: Correcting for
Selection Bias, Backtest Overfitting, and Non-Normality", Journal of Portfolio Management
40(5), 94-107. `n_trials_from_runs()` is this project's own glue: it reads results/runs.csv
(every variant src.lib.runlog.log_run() has ever logged) to get the N and the across-trial
Sharpe variance that deflated_sharpe_ratio() needs.

`pbo()` is a second, independent overfitting check -- Probability of Backtest Overfitting
via Combinatorially-Symmetric Cross-Validation (CSCV), from Bailey, Borwein, Lopez de Prado
& Zhu (2017), "The Probability of Backtest Overfitting", Journal of Computational Finance
20(4): instead of asking "how lucky could the BEST trial have gotten", it directly checks,
across every balanced in-sample/out-of-sample split of the trials' return history, whether
the variant that looked best in-sample tends to also do well out-of-sample (not overfit) or
tends to flip to below-median out-of-sample (overfit).

`block_bootstrap()` (how uncertain is one Sharpe ratio, given serial correlation?) and
`permtest()` (is one correlation just noise?) are the other two "is this real" checks used
elsewhere in the project. All three of pbo/block_bootstrap/permtest are heavy, loop-based
statistics that notes/ML_SPEC.md section 5 specifies bit-for-bit identically in two
languages: a fast C++ binary (cpp/ml_trainer) and a Python reference (src.ml.trainer_py).
This file calls whichever is available (`backend="auto"`, the default), always falls back
to the Python reference if the C++ binary hasn't been built, and `backend_parity_check()`
lets a test (or anyone curious) confirm the two still agree on a given input.

Everything here only READS src/ml/* and cpp/ml_trainer/ (both owned by other workflows,
per the project's DO-NOT-EDIT list) -- this file never modifies either.
"""
from __future__ import annotations

import json
import math
import shutil
import uuid
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.config import RESULTS, RUNS_CSV
from src.ml import trainer_py
from src.ml.compare_py_cpp import find_cpp_binary, run_cpp_trainer

# Euler-Mascheroni constant (Bailey & Lopez de Prado 2014 eq. for E[max Sharpe]).
EULER_MASCHERONI = 0.5772156649015329


def _deannualize(values, periods_per_year) -> np.ndarray:
    """SR_period = SR_annual / sqrt(periods_per_year) -- the ONE conversion the PSR/DSR
    formulas need before use (Bailey & Lopez de Prado 2014's own numerical example does this:
    SR=2.5/year -> 2.5/sqrt(250) per day). It also fixes the VARIANCE across trials in the
    same step without any extra math: if SR_annual = SR_period * sqrt(p), then
    Var(SR_annual) = p * Var(SR_period), so dividing the Sharpes by sqrt(p) BEFORE computing
    a sample variance on them (as deflated_sharpe_ratio/n_trials_from_runs both do) already
    gives Var(SR_period) = Var(SR_annual) / p -- no separate "divide V by p" step needed.
    `periods_per_year=None` means "already non-annualized" -- returned unchanged."""
    arr = np.asarray(values, dtype=float)
    if periods_per_year is None:
        return arr
    if periods_per_year <= 0:
        raise ValueError(f"periods_per_year must be positive; got {periods_per_year}")
    return arr / math.sqrt(periods_per_year)

# Quantile levels for the bootstrap summary (notes/ML_SPEC.md section 5, 'bootstrap'),
# numpy's 'linear' method == the type-7 interpolation the spec asks for.
QUANTILE_LEVELS = (0.025, 0.05, 0.10, 0.25, 0.5, 0.75, 0.90, 0.95, 0.975)

# Scratch space for the files handed to the C++ binary (subprocess CLI, not stdin/stdout).
# Kept INSIDE the project (never the OS temp dir) per the project rule against writing
# outside the project folder; each call gets its own throwaway subdirectory, removed when
# that call finishes (see _scratch_subdir()).
SCRATCH_DIR = RESULTS / "tmp" / "overfit"


# ======================================================================================
# Probabilistic Sharpe Ratio / Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014)
# ======================================================================================
def probabilistic_sharpe_ratio(sr: float, n: int, skew: float, kurt: float,
                                sr_benchmark: float = 0.0) -> float:
    """
    PSR(SR*): the probability that the TRUE Sharpe ratio exceeds a benchmark `sr_benchmark`,
    given an estimated Sharpe `sr` over `n` observations with sample skewness `skew` and
    sample (NON-excess) KURTOSIS `kurt` (normal distribution => kurt = 3; if you only have
    EXCESS kurtosis, e.g. scipy.stats.kurtosis(x, fisher=True), add 3 before calling this).

    Bailey & Lopez de Prado (2014), eq. 1-2 (building on Mertens 2002 / Lo 2002's asymptotic
    variance of the Sharpe-ratio estimator under non-iid, non-normal returns):

        PSR(SR*) = Z[ (SR_hat - SR*) * sqrt(n - 1) / sqrt(1 - skew*SR_hat + (kurt-1)/4*SR_hat^2) ]

    where Z is the standard normal CDF. `n` is the number of return observations the Sharpe
    was measured over (e.g. months of trades), not the number of trials -- for the "how many
    variants did we try" correction, see deflated_sharpe_ratio() below.
    """
    if n <= 1:
        return float("nan")
    denom_sq = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr
    if denom_sq <= 0.0:
        # Can happen with extreme skew/kurtosis/SR combinations; the variance estimate the
        # formula relies on would be negative, which has no meaning -- report "unknown"
        # rather than a wrong number.
        warnings.warn(
            f"probabilistic_sharpe_ratio: non-positive variance term ({denom_sq}); "
            "check skew/kurt/sr inputs -- returning NaN"
        )
        return float("nan")
    z = (sr - sr_benchmark) * math.sqrt(n - 1) / math.sqrt(denom_sq)
    return float(norm.cdf(z))


def expected_max_sharpe(n_trials: int, variance_sr: float) -> float:
    """
    E[max_N{SR_n}]: the Sharpe ratio you'd EXPECT the best of `n_trials` independent,
    skill-less (true Sharpe = 0) trials to show, purely from picking the luckiest one.
    Bailey & Lopez de Prado (2014) eq. 7 (itself from Embrechts, Kluppelberg & Mikosch
    1997's extreme-value approximation for the expected maximum of N iid standard-normal-ish
    variables):

        E[max] ~= sqrt(V) * ( (1 - gamma) * Phi^-1(1 - 1/N) + gamma * Phi^-1(1 - 1/(N*e)) )

    `variance_sr` = V = the variance ACROSS the N trials' own Sharpe ratios (an empirical
    stand-in for the variance of the Sharpe estimator each trial shares); `gamma` is the
    Euler-Mascheroni constant; Phi^-1 is the standard normal quantile function.

    With fewer than 2 trials there is no "best of many" selection to correct for (and the
    variance across a single trial is undefined), so this returns 0.0 -- no haircut.
    """
    if n_trials < 2 or variance_sr <= 0.0:
        return 0.0
    term1 = (1.0 - EULER_MASCHERONI) * norm.ppf(1.0 - 1.0 / n_trials)
    term2 = EULER_MASCHERONI * norm.ppf(1.0 - 1.0 / (n_trials * math.e))
    return float(math.sqrt(variance_sr) * (term1 + term2))


@dataclass
class DeflatedSharpeResult:
    """Everything deflated_sharpe_ratio() computed along the way, for reporting in the
    thesis/runs.csv (not just the final number)."""
    dsr: float            # PSR evaluated against sr0 -- the deflated Sharpe ratio itself
    sr0: float             # expected_max_sharpe(n_trials, variance_sr): the benchmark used
    n_trials: int
    variance_sr: float


def deflated_sharpe_ratio(sr: float, n_obs: int, skew: float, kurt: float,
                           trial_srs, *, periods_per_year: float | None = None,
                           cap_trial_variance: bool = False) -> DeflatedSharpeResult:
    """
    DSR: the Probabilistic Sharpe Ratio of the SELECTED strategy (sr, over n_obs
    observations, with sample skew/kurt), benchmarked not against 0 but against
    expected_max_sharpe() of all the OTHER variants that were tried -- Bailey & Lopez de
    Prado (2014) section 4-5. `trial_srs` is the array/list of Sharpe ratios of every
    trial that was tried (selected one included or not -- it is not special-cased in the
    paper); N = len(trial_srs) (after dropping NaNs) and V = their sample variance (ddof=1)
    feed expected_max_sharpe(). See n_trials_from_runs() to build `trial_srs` from this
    project's results/runs.csv.

    UNITS -- read before calling: `sr` and every value in `trial_srs` must be NON-ANNUALIZED
    Sharpe ratios at the SAME per-period frequency `n_obs` counts (e.g. per-day Sharpes if
    n_obs counts days). That is what the paper's formulas assume, and what its own worked
    numerical example does: an annualized SR=2.5 is converted to 2.5/sqrt(250) per day
    BEFORE being plugged in. If your Sharpes are ANNUALIZED instead (e.g. results/runs.csv's
    `sharpe` column -- src/lib/metrics.py computes it as mean/std*sqrt(periods)), pass
    `periods_per_year` (e.g. 252 for Sharpes annualized from daily returns, 12 from monthly)
    and this function de-annualizes `sr`/`trial_srs` for you first (divide by
    sqrt(periods_per_year) -- see _deannualize()); leave it None (the default) only when
    `sr`/`trial_srs` are already non-annualized. There is no way to detect this from the
    numbers alone, so getting it right is the caller's job: feeding annualized Sharpes in
    with periods_per_year=None silently overstates the DSR (the paper's own example goes
    from DSR~=0.90 to DSR>0.9999 this way -- see
    tests/test_overfit_review.py::test_dsr_units_trap_annualized_inputs_give_a_very_different_answer
    and this module's own test_deflated_sharpe_ratio_periods_per_year_matches_paper_example).

    cap_trial_variance: the paper's V stands for the LUCK in the trials' Sharpes: it assumes that
    every trial is skill-less. When the trials differ in real skill, in costs or in length, V
    measures those differences too, the bar grows with the edge of the good trials and a truly good
    one is rejected. True caps V at 1/(n_obs - 1), the variance of a skill-less Sharpe measured on
    n_obs returns. Use it when many unlike trials are compared; the default False is the published
    formula.
    """
    if periods_per_year is not None:
        sr = float(_deannualize(np.array([sr]), periods_per_year)[0])
    arr = _deannualize(list(trial_srs), periods_per_year)
    arr = arr[~np.isnan(arr)]
    n_trials = int(arr.size)
    variance_sr = float(np.var(arr, ddof=1)) if n_trials > 1 else 0.0
    if cap_trial_variance and n_obs > 1:
        variance_sr = min(variance_sr, 1.0 / (n_obs - 1))
    sr0 = expected_max_sharpe(n_trials, variance_sr)
    dsr = probabilistic_sharpe_ratio(sr, n_obs, skew, kurt, sr_benchmark=sr0)
    return DeflatedSharpeResult(dsr=dsr, sr0=sr0, n_trials=n_trials, variance_sr=variance_sr)


# ======================================================================================
# n_trials_from_runs: how many variants did we actually try? (feeds deflated_sharpe_ratio)
# ======================================================================================
@dataclass
class TrialStats:
    n_trials: int
    variance_sr: float
    sharpes: np.ndarray     # one Sharpe per distinct variant, in the UNITS n_trials_from_runs()
                            # was called with (see its `periods_per_year` argument) -- pass
                            # straight into deflated_sharpe_ratio(trial_srs=...), WITHOUT
                            # also passing periods_per_year there again (that would de-
                            # annualize twice), once units match deflated_sharpe_ratio's own
                            # `sr`/n_obs.
    group_cols: tuple


MIN_TRADES = 5              # the Sharpe of a variant with fewer trades is noise, not a trial (step4_final's B_cons has 1 trade)


def _is_monthly_trial(step, params_json) -> bool:
    """Same rule as src/step7_train.monthly_trial_stats: params_json says "freq": "monthly", or it is a step7_train
    row without a "freq"."""
    try:
        freq = json.loads(params_json).get("freq")
    except (TypeError, ValueError, AttributeError):      # blank or unreadable params
        freq = None
    return (freq or ("monthly" if step == "step7_train" else "")) == "monthly"


def n_trials_from_runs(runs_csv: Union[str, Path, pd.DataFrame] = RUNS_CSV,
                        group_cols=("step", "sleeve", "variant"), *,
                        periods_per_year: float | None = None) -> TrialStats:
    """
    Counts the distinct VARIANTS tried in results/runs.csv (every row src.lib.runlog.
    log_run() ever appended -- HANDOFF.md ground rule #2 / notes/ANALYSIS_PLAN.md
    "Overfitting controls") and the variance of their Sharpe ratios, for
    deflated_sharpe_ratio()'s `trial_srs` argument.

    A "distinct variant" is one row per unique (step, sleeve, variant) combination
    (default `group_cols`) -- re-logging the exact same spec again (e.g. a re-run after a
    bug fix) is not an extra independent try, so only the LAST logged Sharpe for a given
    combination is kept. Rows with a blank/non-numeric Sharpe (data-QA checks, follow-up
    investigations that never computed a strategy return -- see results/runs.csv's
    `data_qa` / `step0_followups` rows) are not trials and are dropped before counting.

    Only DEVELOPMENT rows count (a `sample` that is blank or starts with "dev"): a holdout run
    chooses nothing, so it is not a try. With a `periods_per_year` other than 12 the monthly
    trials (the ML models of src/step7_train.py) are left out as well: their Sharpes are
    annualised from another frequency, and step7_train counts them itself. A row with fewer than
    MIN_TRADES trades is not a trial either; one with a blank `n_trades` counts.

    `runs_csv` may be a path (default: results/runs.csv) or an already-loaded DataFrame
    (handy for tests, so they don't need to write a real file).

    UNITS -- read before feeding the result into deflated_sharpe_ratio(): results/runs.csv's
    `sharpe` column is ANNUALIZED (src/lib/metrics.py: mean/std*sqrt(periods); every current
    caller of metrics.summarize() uses the default periods=252, i.e. daily returns
    annualized to a 252-day year) -- NOT the non-annualized, per-n_obs-period Sharpe that
    deflated_sharpe_ratio()'s formula needs (see its own docstring). Pass `periods_per_year`
    here (252 to match metrics.py's current default; use whatever frequency your own Sharpe
    source actually annualized from if it is not metrics.summarize()) to de-annualize
    `sharpes`/`variance_sr` before they are returned -- the result can then go straight into
    deflated_sharpe_ratio(trial_srs=stats.sharpes) with that function's own
    `periods_per_year` left at its default of None (it is already de-annualized; passing
    periods_per_year to BOTH functions would divide twice). Leave periods_per_year=None here
    (the old default, unchanged) only if `runs_csv`'s Sharpes are already non-annualized.
    Getting this wrong silently inflates the DSR -- see deflated_sharpe_ratio()'s docstring
    and tests/test_overfit_review.py's test_dsr_units_trap_...
    """
    df = runs_csv if isinstance(runs_csv, pd.DataFrame) else pd.read_csv(runs_csv)
    cols = list(group_cols)
    missing = [c for c in cols + ["sharpe"] if c not in df.columns]
    if missing:
        raise ValueError(f"n_trials_from_runs: runs_csv is missing column(s) {missing}")

    sharpe_numeric = pd.to_numeric(df["sharpe"], errors="coerce")
    keep = sharpe_numeric.notna()
    if "sample" in df.columns:
        label = df["sample"].fillna("").astype(str)
        keep &= label.eq("") | label.str.startswith("dev")
    if "n_trades" in df.columns:
        keep &= ~(pd.to_numeric(df["n_trades"], errors="coerce") < MIN_TRADES)
    if periods_per_year is not None and periods_per_year != 12 and "step" in df.columns:
        params = df["params_json"] if "params_json" in df.columns else [None] * len(df)
        keep &= np.array([not _is_monthly_trial(s, p) for s, p in zip(df["step"], params)], dtype=bool)
    scored = df.loc[keep, cols].copy()
    scored["__sharpe__"] = sharpe_numeric[keep].to_numpy()

    last_per_variant = scored.groupby(cols, dropna=False)["__sharpe__"].last()
    sharpes = _deannualize(last_per_variant.to_numpy(dtype=float), periods_per_year)
    n_trials = int(sharpes.size)
    variance_sr = float(np.var(sharpes, ddof=1)) if n_trials > 1 else 0.0
    return TrialStats(n_trials=n_trials, variance_sr=variance_sr, sharpes=sharpes,
                       group_cols=tuple(cols))


# ======================================================================================
# backend plumbing shared by block_bootstrap / pbo / permtest
# ======================================================================================
def _resolve_backend(backend: str) -> str:
    if backend not in ("auto", "cpp", "python"):
        raise ValueError(f"backend must be 'auto', 'cpp' or 'python'; got {backend!r}")
    if backend == "auto":
        if find_cpp_binary() is not None:
            return "cpp"
        warnings.warn("overfit.py: the C++ trainer is not built, so the slow Python version runs (same numbers). "
                      "Build it with: bash cpp/ml_trainer/build.sh", stacklevel=3)
        return "python"
    return backend


def _scratch_subdir(tag: str) -> Path:
    """A fresh, empty, project-local throwaway directory for one subprocess call's input/
    output files (unique per call so parallel calls -- e.g. joblib, or two tests running
    at once -- never collide). Caller removes it with shutil.rmtree() when done."""
    d = SCRATCH_DIR / f"{tag}_{uuid.uuid4().hex[:8]}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _write_series_csv(path: Path, values: np.ndarray, col: str = "r") -> None:
    """One value per line, written by hand rather than via pandas.to_csv: pandas quotes a
    lone NaN cell as the 2-character string '""' instead of leaving the line blank, and
    neither trainer's small CSV reader supports quoting (cpp/ml_trainer's cli_utils.hpp:
    "No quoting support") -- it reads a MISSING value as a genuinely blank line (see
    notes/ML_SPEC.md "Integration notes" and src/ml/make_synthetic.py's write_series_csv,
    which this mirrors). `repr(float)` round-trips exactly, matching both trainers' own
    `_fmt`/`%.17g` output style.
    """
    lines = [col]
    for v in values:
        v = float(v)
        lines.append("" if math.isnan(v) else repr(v))
    path.write_text("\n".join(lines) + "\n")


def _write_matrix_csv(path: Path, matrix: np.ndarray) -> None:
    """A comma-separated T x N numeric grid WITH a header row of column names. The header
    is NOT optional here, unlike the single-column series format above: the Python
    reference's matrix reader auto-detects one (skips row 0 only if it fails to parse as
    floats), but the C++ side's read_matrix_csv() has no such auto-detection -- it
    unconditionally treats line 0 as the header and uses its cell COUNT as N (the number
    of strategies), always skipping it as data. A header-less matrix therefore silently
    loses row 0 as real data on the C++ side only (this was caught by this module's own
    backend_parity_check() -- see tests/test_overfit.py). "s0,s1,..." never parses as a
    float, so it is also skipped correctly by the Python reader's auto-detection.
    A NaN cell is written as nothing between its commas (a real, kept data cell -- not a
    dropped row; see notes/ML_SPEC.md "Integration notes")."""
    matrix = np.asarray(matrix, dtype=float)
    n_cols = matrix.shape[1] if matrix.ndim == 2 else 0
    lines = [",".join(f"s{k}" for k in range(n_cols))]
    for row in matrix:
        lines.append(",".join("" if math.isnan(float(v)) else repr(float(v)) for v in row))
    path.write_text("\n".join(lines) + "\n")


def _quantiles(values: np.ndarray) -> dict:
    qs = np.quantile(np.asarray(values, dtype=float), QUANTILE_LEVELS, method="linear")
    return {q: float(v) for q, v in zip(QUANTILE_LEVELS, qs)}


def _run_cpp_or_raise(argv: list, scratch: Path, timeout: int) -> None:
    result = run_cpp_trainer(argv, timeout=timeout)
    if not result["ok"]:
        raise RuntimeError(
            f"cpp/ml_trainer/build/ml_trainer.exe {argv[0]} failed "
            f"({result['note']}); stderr={result['stderr']!r}"
        )


# ======================================================================================
# block_bootstrap: moving-block bootstrap of a Sharpe ratio (notes/ML_SPEC.md section 5)
# ======================================================================================
@dataclass
class BootstrapResult:
    means: np.ndarray
    sharpes: np.ndarray
    mean_quantiles: dict
    sharpe_quantiles: dict
    backend: str


def block_bootstrap(series, block: int, reps: int, seed: int, backend: str = "auto",
                     timeout: int = 180) -> BootstrapResult:
    """
    Moving-block bootstrap of a return series' Sharpe ratio, to get a confidence interval
    that accounts for serial correlation (unlike an iid bootstrap) -- notes/ML_SPEC.md
    section 5, 'bootstrap' (Kunsch 1989 block bootstrap). `series` must be a complete
    (no-NaN) 1-D array-like of per-period returns. Calls the C++ binary when it has been
    built (fast; exact bit-for-bit match to the formula below) or the identical algorithm
    in Python (src.ml.trainer_py) otherwise -- see module docstring.
    """
    r = np.asarray(series, dtype=float)
    if r.ndim != 1:
        raise ValueError("block_bootstrap: series must be 1-D")
    if np.any(np.isnan(r)):
        raise ValueError("block_bootstrap: series must not contain NaN "
                          "(notes/ML_SPEC.md 'bootstrap' has no missing-value rule)")
    backend = _resolve_backend(backend)

    if backend == "python":
        means, sharpes = trainer_py.run_bootstrap(r, block, reps, seed)
    else:
        scratch = _scratch_subdir("bootstrap")
        try:
            series_path, out_path = scratch / "series.csv", scratch / "out.csv"
            _write_series_csv(series_path, r)
            _run_cpp_or_raise(
                ["bootstrap", "--series", str(series_path), "--block", str(block),
                 "--reps", str(reps), "--seed", str(seed), "--out", str(out_path)],
                scratch, timeout,
            )
            df = pd.read_csv(out_path, float_precision="round_trip")
            means = df["mean"].to_numpy(dtype=float)
            sharpes = df["sharpe"].to_numpy(dtype=float)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

    finite_sharpes = sharpes[~np.isnan(sharpes)]
    sharpe_q = _quantiles(finite_sharpes) if finite_sharpes.size else {q: float("nan") for q in QUANTILE_LEVELS}
    return BootstrapResult(means=means, sharpes=sharpes, mean_quantiles=_quantiles(means),
                            sharpe_quantiles=sharpe_q, backend=backend)


# ======================================================================================
# pbo: Probability of Backtest Overfitting via CSCV (Bailey, Borwein, Lopez de Prado & Zhu 2017)
# ======================================================================================
@dataclass
class PboResult:
    lambdas: np.ndarray    # logit(omega) per IS/OOS combination
    pbo: float             # fraction of combinations with lambda_c <= 0
    backend: str


def pbo(matrix, S: int = 16, backend: str = "auto", timeout: int = 180) -> PboResult:
    """
    Probability of Backtest Overfitting via Combinatorially-Symmetric Cross-Validation
    (CSCV; Bailey, Borwein, Lopez de Prado & Zhu 2017), per notes/ML_SPEC.md section 5,
    'pbo'. `matrix` is a complete (no-NaN) T x N grid of per-period returns, one column
    per strategy/variant that was tried; `S` (even, default 16) is the number of CSCV
    blocks the T periods are split into. PBO near 1 means the variant that looked best
    IN-SAMPLE tends to rank BELOW MEDIAN out-of-sample -- a sign the backtest selection
    itself (not the strategy) produced the apparent edge.

    A variant that never traded (0 in every period) is left out: it has no Sharpe, would rank
    below every losing variant, and a grid with many of them would show a PBO near 0. If that
    leaves fewer than two variants there was no choice to test and the PBO is NaN.
    """
    M = np.asarray(matrix, dtype=float)
    if M.ndim != 2:
        raise ValueError("pbo: matrix must be 2-D (T periods x N strategies)")
    if np.isnan(M).any():
        raise ValueError("pbo: matrix must not contain NaN "
                          "(notes/ML_SPEC.md 'pbo' has no missing-value rule)")
    backend = _resolve_backend(backend)
    traded = (M != 0.0).any(axis=0)
    if not traded.all():
        M = M[:, traded]
        if M.shape[1] < 2:
            warnings.warn("pbo: fewer than two variants ever traded -- returning NaN")
            return PboResult(lambdas=np.array([]), pbo=float("nan"), backend=backend)

    if backend == "python":
        lambdas_list, pbo_value = trainer_py.run_pbo(M, S)
        lambdas = np.asarray(lambdas_list, dtype=float)
    else:
        scratch = _scratch_subdir("pbo")
        try:
            matrix_path, out_path = scratch / "matrix.csv", scratch / "out.csv"
            _write_matrix_csv(matrix_path, M)
            _run_cpp_or_raise(
                ["pbo", "--matrix", str(matrix_path), "--S", str(S), "--out", str(out_path)],
                scratch, timeout,
            )
            lambdas = pd.read_csv(out_path, float_precision="round_trip")["lambda_c"].to_numpy(dtype=float)
            summary = pd.read_csv(scratch / "out_summary.csv", float_precision="round_trip")
            pbo_value = float(summary["pbo"].iloc[0])
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

    return PboResult(lambdas=lambdas, pbo=float(pbo_value), backend=backend)


# ======================================================================================
# permtest: permutation test of a Pearson correlation (notes/ML_SPEC.md section 5)
# ======================================================================================
@dataclass
class PermtestResult:
    r_obs: float
    p_value: float
    r_perms: np.ndarray
    backend: str


def permtest(x, y, reps: int, seed: int, backend: str = "auto", timeout: int = 180) -> PermtestResult:
    """
    Permutation test of a Pearson correlation: is the observed |correlation| between `x`
    and `y` bigger than what shuffling `y` at random typically produces? notes/ML_SPEC.md
    section 5, 'permtest'. Unlike block_bootstrap/pbo, NaNs in `x`/`y` are fine -- only
    pairwise-non-NaN rows are used (e.g. a correlation-sweep lag that shortens one series).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError(f"permtest: x and y must be the same length; got {x.shape} vs {y.shape}")
    backend = _resolve_backend(backend)

    if backend == "python":
        r_obs, r_perms, p_value = trainer_py.run_permtest(x, y, reps, seed)
    else:
        scratch = _scratch_subdir("permtest")
        try:
            x_path, y_path, out_path = scratch / "x.csv", scratch / "y.csv", scratch / "out.csv"
            _write_series_csv(x_path, x, col="x")
            _write_series_csv(y_path, y, col="y")
            _run_cpp_or_raise(
                ["permtest", "--x", str(x_path), "--y", str(y_path),
                 "--reps", str(reps), "--seed", str(seed), "--out", str(out_path)],
                scratch, timeout,
            )
            r_perms = pd.read_csv(out_path, float_precision="round_trip")["r_perm"].to_numpy(dtype=float)
            summary = pd.read_csv(scratch / "out_summary.csv", float_precision="round_trip")
            r_obs = float(summary["r_obs"].iloc[0])
            p_value = float(summary["p_value"].iloc[0])
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

    return PermtestResult(r_obs=float(r_obs), p_value=float(p_value),
                           r_perms=np.asarray(r_perms, dtype=float), backend=backend)


# ======================================================================================
# backend_parity_check: confirm the C++ binary and the Python reference still agree
# ======================================================================================
def backend_parity_check(kind: str, *, atol: float = 1e-9, **kwargs) -> dict:
    """
    Runs the same block_bootstrap/pbo/permtest call on BOTH backends and compares every
    number they produce. notes/ML_SPEC.md section 6 expects EXACT equality for every heavy
    statistic (same RNG, same summation order in both languages), so `atol` is only a tiny
    float-formatting margin (the C++/Python round trip through a `repr()`/`%.17g` text
    file, not raw memory).

    Returns {"cpp_available": bool, "match": bool | None, "max_abs_diff": float, "note":
    str}. `match` is None (meaning: skip this check, nothing to compare) when the C++
    binary has not been built on this machine yet.

    `kind` is "bootstrap", "pbo" or "permtest"; `kwargs` are that function's own arguments
    (e.g. series=..., block=..., reps=..., seed=... for "bootstrap"), minus `backend`.
    """
    if kind not in ("bootstrap", "pbo", "permtest"):
        raise ValueError(f"kind must be 'bootstrap', 'pbo' or 'permtest'; got {kind!r}")
    if find_cpp_binary() is None:
        return {"cpp_available": False, "match": None, "max_abs_diff": float("nan"),
                "note": "cpp/ml_trainer/build/ml_trainer.exe not found yet -- build it first"}

    fn = {"bootstrap": block_bootstrap, "pbo": pbo, "permtest": permtest}[kind]
    cpp_result = fn(backend="cpp", **kwargs)
    py_result = fn(backend="python", **kwargs)

    if kind == "bootstrap":
        diffs = [np.nanmax(np.abs(cpp_result.means - py_result.means)),
                 np.nanmax(np.abs(cpp_result.sharpes - py_result.sharpes))]
    elif kind == "pbo":
        diffs = [float(np.max(np.abs(cpp_result.lambdas - py_result.lambdas))),
                 abs(cpp_result.pbo - py_result.pbo)]
    else:
        diffs = [np.nanmax(np.abs(cpp_result.r_perms - py_result.r_perms)),
                 abs(cpp_result.r_obs - py_result.r_obs),
                 abs(cpp_result.p_value - py_result.p_value)]
    max_abs_diff = float(np.nanmax(np.asarray(diffs, dtype=float)))
    return {"cpp_available": True, "match": bool(max_abs_diff <= atol),
            "max_abs_diff": max_abs_diff, "note": ""}
