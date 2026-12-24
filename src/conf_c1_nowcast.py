"""
conf_c1_nowcast.py -- CONFIDENCE PACK item C1 ("mechanism / nowcast").

Pre-registered 2026-10-03 ~05:40, BEFORE any backtest P&L existed (notes/ANALYSIS_PLAN.md
"CONFIDENCE PACK", docs/DECISIONS.md D22). Question: does the FIRST link of the trading
mechanism -- jets traffic into Vegas -> Strip gaming volumes -- hold out of sample, on its own,
before any trading rule or cost model is applied?

THE PRE-REGISTERED PART (unchanged)
For each dev month t, at Sleeve-A's own decision time (decision_ts(t), from
data/ml/features_monthly.csv -- "after opsnet_public(t)", strictly before ngcb_public(t)), fit an
EXPANDING-WINDOW OLS using only months strictly before t (min 24 non-COVID training months, and
every training row independently re-checked for ngcb_public(s) < decision_ts(t) -- belt and
suspenders on top of "only earlier rows") of each target in {bacc_handle_yoy, slot_handle_yoy,
strip_total_win_yoy} on the jets signals {excess_natl, longrange_excess_natl, lr_share_chg}, plus
each target's natural single-signal pairing (slot<-excess_natl; bacc<-longrange_excess_natl;
bacc<-lr_share_chg). Any spec that uses a TFMSC-derived signal (longrange_excess_natl,
lr_share_chg) is run twice: "live" (month t's own TFMSC count, under the labelled live-ADS-B
assumption -- HANDOFF Sleeve B note) and "cons" (conservative: month t-1's TFMSC count instead,
the assumption-free timing, since real TFMSC posts ~31 days after month end -- too late for
month t). Every spec is also run under the D21 variant (skip_covid_base: also drops
covid_base_flag==1 months, 2021-03..2023-06, i.e. the 2022-07..2023-06 base-effect months in the
evaluated sample).

Dev only (D20): months are taken from features_monthly's own `dev_sample` flag, which already
implements "whole window <= 2024-12-31" (Nov/Dec 2024 signal months whose NGCB release falls in
2025 are correctly excluded there -- not re-derived here).

Per target/spec/variant the pre-registered columns are: N, Campbell & Thompson (2008)
out-of-sample R^2 vs a trailing-12-month-mean benchmark ("the last 12 non-COVID TRAINING rows",
not necessarily 12 calendar months), the Clark & West (2007) statistic, correlation of forecast
vs actual, hit rate of sign(forecast-benchmark) vs sign(actual-benchmark), and a regression of the
NGCB "surprise" (actual-benchmark) on the model's own edge over the benchmark (forecast-benchmark).

WHAT WAS ADDED AFTER THE FIRST REVIEW (the pre-registered numbers above are kept, not replaced)
The reviewer showed that the Clark-West p-value, and the bar "R^2_OS > 0 and CW p < 0.10", are
NOT calibrated here. Clark & West (2007) is a test for NESTED models: if the extra regressors are
useless, the big model's forecast should collapse onto the small model's. An OLS with useless
signals collapses onto the EXPANDING mean of all training months, not onto the trailing-12-month
mean, so the benchmark is not nested in the model and the test's correction term rewards the model
merely for differing from the benchmark (an intercept-only model with no jets signal at all
"passes" the old bar). So, next to the old columns, this script now also reports:
  1. r2_gain: R^2_OS of the jets model vs the EXPANDING mean fitted on the same training rows (the
     intercept-only model -- Campbell & Thompson's own benchmark), plus the Clark-West test on
     that properly nested pair (iid and Newey-West variance).
  2. Placebo p-values: the whole pipeline is re-run with the signal rows (a) shuffled across
     months (10,000 times) and (b) circularly shifted (every shift of >= 6 months), same sample,
     same training windows, same benchmark. p = (1 + #placebos at least as good) / (1 + #placebos)
     (Phipson & Smyth 2010). These need no asymptotic approximation and are calibrated by
     construction; the circular shift keeps the signals' month-to-month smoothness and is the
     tougher of the two.
  3. The surprise regression gets Newey-West (HAC) standard errors, a placebo p-value, and its
     no-signal baseline (the expanding-mean "edge" alone already predicts part of the surprise).
  4. Sub-period split (before / after COVID) and the benchmark-window facts the report must state.

This file owns: results/tables/conf_c1_*.csv, results/plots/conf_c1_*.png,
results/conf_c1_nowcast.md, tests/test_conf_c1.py. It does not change the primary trading spec
(HANDOFF's sleeves) -- this is a standalone diagnostic.

Run:  python -m src.conf_c1_nowcast
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as scipy_stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

from src.config import DATA, PLOTS, TABLES, ROOT, COVID_START, COVID_END
from src.lib.plots import CATEGORICAL, INK, INK_SECONDARY, INK_MUTED, GRID, BASELINE, SURFACE
from src.lib.runlog import log_run

RESULTS_MD = ROOT / "results" / "conf_c1_nowcast.md"
SUMMARY_CSV = TABLES / "conf_c1_summary.csv"
FORECASTS_CSV = TABLES / "conf_c1_forecasts.csv"
PLACEBO_PNG = PLOTS / "conf_c1_placebo.png"

TARGETS = ["bacc_handle_yoy", "slot_handle_yoy", "strip_total_win_yoy"]
ALL_SIGNALS = ["excess_natl", "longrange_excess_natl", "lr_share_chg"]
TFMSC_SIGNALS = {"longrange_excess_natl", "lr_share_chg"}  # too-late-live signals (HANDOFF Sleeve B)
MIN_TRAIN_MONTHS = 24  # task minimum: "min 24 non-COVID months"
BENCH_WINDOW = 12      # benchmark = mean of the last 12 (non-COVID) training rows

# --- calibration settings (added after review) ---
N_SHUFFLES = 10_000    # shuffled-signal placebo draws per spec (p-value resolution 1/10,001)
MIN_SHIFT = 6          # circular shifts of fewer than 6 rows are skipped (same rule as plan item C2c)
HAC_LAGS = 3           # Newey-West / Bartlett lags (rule of thumb for ~54 monthly points)
PLACEBO_ALPHA = 0.05   # a spec "beats placebos" when BOTH placebo p-values are below this
SEED = 20261003        # every spec gets its own deterministic random stream from this seed
SPLIT_MONTH = "2021-01"  # sub-period split: evaluated months before this are "pre-COVID"

# (target, spec label, signal columns). "all3" = every jets signal; the rest are each target's
# own natural pairing (ANALYSIS_PLAN C1: "slot<-excess_natl, bacc<-longrange_excess_natl /
# lr_share_chg"). strip_total_win_yoy has no stated natural single-signal pairing -> all3 only.
SPEC_DEFS = [
    ("bacc_handle_yoy", "all3", ALL_SIGNALS),
    ("bacc_handle_yoy", "longrange_excess_natl", ["longrange_excess_natl"]),
    ("bacc_handle_yoy", "lr_share_chg", ["lr_share_chg"]),
    ("slot_handle_yoy", "all3", ALL_SIGNALS),
    ("slot_handle_yoy", "excess_natl", ["excess_natl"]),
    ("strip_total_win_yoy", "all3", ALL_SIGNALS),
]
# (variant label, model_data column whose ==1 months are additionally excluded)
COVID_VARIANTS = [("primary", None), ("skip_covid_base", "covid_base_flag")]


# =============================================================================================
# 1. DATA
# =============================================================================================
def load_panel() -> pd.DataFrame:
    """
    One row per month, 2016-01..2026-08 (features_monthly.csv's own range), indexed by "YYYY-MM":
    model_data.csv's signals/targets/release-dates joined onto features_monthly.csv's decision_ts/
    dev_sample (the D20 dev/holdout gate, already computed there -- not re-derived here), plus a
    one-row-back (month t-1) copy of each TFMSC-derived signal for the "cons" timing variant.
    """
    md = pd.read_csv(DATA / "model_data.csv")
    for c in ("opsnet_public", "tfmsc_live_public", "tfmsc_conservative_public", "ngcb_public"):
        md[c] = pd.to_datetime(md[c])
    md = md.set_index("month").sort_index()

    feat = pd.read_csv(DATA / "ml" / "features_monthly.csv")
    feat["decision_ts"] = pd.to_datetime(feat["decision_ts"])
    feat = feat.set_index("data_month").sort_index()

    panel = feat[["decision_ts", "dev_sample", "straddles_holdout"]].join(md, how="left")
    # Panel rows are a consecutive run of months (features_monthly/model_data both enforce this
    # elsewhere -- src.lib.signals._validate_monthly_index), so a plain positional shift(1) is a
    # true month-t-1 lookup, not an index-gap bug.
    for sig in TFMSC_SIGNALS:
        panel[sig + "_prev"] = panel[sig].shift(1)
    return panel


def signal_col(signal: str, tfmsc_variant: str) -> str:
    """Column to read for `signal` under timing `tfmsc_variant` ('live' uses month t itself;
    'cons' uses month t-1 for a TFMSC-derived signal -- see module docstring)."""
    if tfmsc_variant == "cons" and signal in TFMSC_SIGNALS:
        return signal + "_prev"
    return signal


# =============================================================================================
# 2. THE NOWCAST ITSELF (pre-registered): who is evaluated, what each fit may see, the forecasts
# =============================================================================================
def build_plan(panel: pd.DataFrame, y: np.ndarray, X: np.ndarray, covid_base_col: str | None) -> list:
    """
    The no-look-ahead bookkeeping, done ONCE per spec and shared by the real fit and every placebo
    fit (so the placebos are like-for-like). Returns one (i, train) pair per evaluated month:
    i = the month's row position in the panel, train = row positions of its training months.

    A month is evaluated only if: it is in the dev sample (D20); it is not a COVID month (and, in the
    D21 variant, not a covid_base month); its target and signals exist; and its decision time is
    before its own NGCB release (so the forecast really is made BEFORE the release).
    Its training rows are ONLY earlier panel rows whose own NGCB release came out strictly before
    this month's decision time (the explicit no-look-ahead check, never just "earlier by position"),
    that are non-COVID (and non-covid_base in the D21 variant) with target and signals present.
    Months with fewer than MIN_TRAIN_MONTHS training rows are not evaluated.
    """
    dec = panel["decision_ts"].to_numpy("datetime64[ns]")
    rel = panel["ngcb_public"].to_numpy("datetime64[ns]")
    dev = panel["dev_sample"].to_numpy(bool)
    covid = panel["covid_flag"].to_numpy(float)
    base = panel[covid_base_col].to_numpy(float) if covid_base_col is not None else np.zeros(len(panel))
    has_data = ~np.isnan(y) & ~np.isnan(X).any(axis=1)

    eval_ok = dev & (covid != 1) & (base != 1) & has_data & ~np.isnat(dec) & ~np.isnat(rel)
    train_ok = (covid == 0) & (base == 0) & has_data

    plan = []
    for i in range(len(panel)):
        if not eval_ok[i] or dec[i] >= rel[i]:
            continue  # would not actually be "before the NGCB release" -- skip, don't fake it
        train = np.flatnonzero(train_ok[:i] & (rel[:i] < dec[i]))  # NO LOOK-AHEAD (explicit check)
        if len(train) < MIN_TRAIN_MONTHS:
            continue
        plan.append((i, train))
    return plan


def spec_forecasts(panel: pd.DataFrame, target: str, signals: list[str], tfmsc_variant: str,
                   covid_base_col: str | None):
    """
    Runs one spec. For every evaluated month it fits OLS on the training rows and predicts month t.
    Returns (df, plan, y, X) where df has one row per evaluated month:
      forecast       jets model (OLS of the target on the signals, expanding window)
      forecast_null  NO-SIGNAL model: the plain average of the same training rows (intercept-only OLS)
      benchmark      pre-registered benchmark: mean of the last 12 training rows
      actual, n_train, bench_start (first month of the benchmark window)
    """
    cols = [signal_col(s, tfmsc_variant) for s in signals]
    y = panel[target].to_numpy(float)
    X = panel[cols].to_numpy(float)
    plan = build_plan(panel, y, X, covid_base_col)

    rows = []
    for i, tr in plan:
        A = np.column_stack([np.ones(len(tr)), X[tr]])
        beta, *_ = np.linalg.lstsq(A, y[tr], rcond=None)
        rows.append(dict(
            month=panel.index[i],
            forecast=float(beta[0] + X[i] @ beta[1:]),
            actual=float(y[i]),
            benchmark=float(y[tr][-BENCH_WINDOW:].mean()),
            n_train=len(tr),
            forecast_null=float(y[tr].mean()),
            bench_start=panel.index[tr[-BENCH_WINDOW]],
        ))
    df = pd.DataFrame(rows, columns=["month", "forecast", "actual", "benchmark", "n_train",
                                      "forecast_null", "bench_start"])
    return df, plan, y, X


def run_spec(panel: pd.DataFrame, target: str, signals: list[str], tfmsc_variant: str,
             covid_base_col: str | None) -> pd.DataFrame:
    """
    Expanding-window OLS nowcast of `target` from `signals`, one row of output per evaluated dev
    month t. No look-ahead: the training set for month t is only ever earlier panel ROWS,
    independently re-checked for ngcb_public(s) < decision_ts(t) per the task's explicit rule
    (see build_plan). Same output as the first version plus forecast_null / bench_start.
    """
    return spec_forecasts(panel, target, signals, tfmsc_variant, covid_base_col)[0]


# =============================================================================================
# 3. PRE-REGISTERED TEST STATISTICS (kept exactly as first reported)
# =============================================================================================
def clark_west(actual: np.ndarray, forecast: np.ndarray, benchmark: np.ndarray) -> tuple[float, float]:
    """
    Clark & West (2007), "Approximate normal tests for equal predictive accuracy in nested
    models", J. Econometrics 138(1):291-311. MSPE-adjusted statistic for "does the bigger model's
    forecast beat the smaller model's", compared to a STANDARD NORMAL (one-sided p-value).

    IMPORTANT: this is a valid test only when `benchmark` is the forecast of a model NESTED in
    `forecast`'s model (the same regression minus the extra variables, fitted on the same data).
    Called with the trailing-12-month mean (the pre-registered benchmark) it is NOT nested and the
    p-value is not calibrated -- see the module docstring. Called with the no-signal expanding
    mean (`forecast_null`) it is the proper nested test. Returns (statistic, one-sided p-value).
    """
    f = (actual - benchmark) ** 2 - ((actual - forecast) ** 2 - (benchmark - forecast) ** 2)
    n = len(f)
    if n < 2:
        return float("nan"), float("nan")
    se = f.std(ddof=1) / np.sqrt(n)
    if not (se > 0):
        return float("nan"), float("nan")
    stat = float(f.mean() / se)
    pvalue = float(1.0 - scipy_stats.norm.cdf(stat))
    return stat, pvalue


def clark_west_hac(actual: np.ndarray, forecast: np.ndarray, benchmark: np.ndarray,
                    lags: int = HAC_LAGS) -> tuple[float, float]:
    """
    Same Clark & West (2007) statistic as `clark_west`, but with a Newey-West (1987)/Bartlett-kernel
    long-run variance in place of the plain iid one. Monthly YoY targets and their forecast errors
    are autocorrelated, which the iid variance ignores. Returns (statistic, one-sided p-value).
    """
    f = (actual - benchmark) ** 2 - ((actual - forecast) ** 2 - (benchmark - forecast) ** 2)
    n = len(f)
    if n < 2:
        return float("nan"), float("nan")
    e = f - f.mean()
    lrv = float(np.sum(e * e) / (n - 1))  # lag-0 term matches clark_west's iid variance
    for lag in range(1, lags + 1):
        lrv += 2 * (1 - lag / (lags + 1)) * float(np.sum(e[lag:] * e[:-lag])) / (n - 1)
    if not (lrv > 0):
        return float("nan"), float("nan")
    stat = float(f.mean() / np.sqrt(lrv / n))
    pvalue = float(1.0 - scipy_stats.norm.cdf(stat))
    return stat, pvalue


def r2_oos(actual, forecast, reference) -> float:
    """Campbell & Thompson (2008) out-of-sample R^2: 1 - SSE(forecast) / SSE(reference forecast).
    > 0 means `forecast` has lower squared error than `reference`."""
    sse_ref = float(np.sum((np.asarray(actual) - np.asarray(reference)) ** 2))
    if not sse_ref > 0:
        return float("nan")
    return 1.0 - float(np.sum((np.asarray(actual) - np.asarray(forecast)) ** 2)) / sse_ref


def compute_metrics(df: pd.DataFrame) -> dict:
    """Pre-registered per-spec summary stats from `run_spec`'s per-month output (the benchmark here
    is the trailing-12 mean -- NOT nested, so cw_pvalue is reported for the record, not relied on)."""
    n = len(df)
    out = {"n": n}
    if n == 0:
        for k in ("r2_os", "cw_stat", "cw_pvalue", "corr_forecast_actual", "hit_rate",
                   "surprise_beta", "surprise_t", "surprise_pvalue", "surprise_r2"):
            out[k] = float("nan")
        return out

    actual, forecast, benchmark = df["actual"].values, df["forecast"].values, df["benchmark"].values
    out["r2_os"] = r2_oos(actual, forecast, benchmark)

    out["cw_stat"], out["cw_pvalue"] = clark_west(actual, forecast, benchmark)

    out["corr_forecast_actual"] = (
        float(np.corrcoef(forecast, actual)[0, 1]) if n > 1 and np.std(forecast) > 0 else float("nan")
    )

    surprise = actual - benchmark          # the NGCB surprise: what the release adds beyond naive
    edge = forecast - benchmark            # our model's own deviation from naive, known pre-release
    out["hit_rate"] = float(np.mean(np.sign(edge) == np.sign(surprise)))

    if n > 2 and np.std(edge) > 0:
        X = sm.add_constant(edge, has_constant="add")
        m = sm.OLS(surprise, X).fit()
        out["surprise_beta"] = float(m.params[1])
        out["surprise_t"] = float(m.tvalues[1])
        out["surprise_pvalue"] = float(m.pvalues[1])
        out["surprise_r2"] = float(m.rsquared)
    else:
        for k in ("surprise_beta", "surprise_t", "surprise_pvalue", "surprise_r2"):
            out[k] = float("nan")
    return out


# =============================================================================================
# 4. PLACEBO MACHINERY (added after review): re-run the identical pipeline on fake signals
# =============================================================================================
def used_rows(plan: list) -> np.ndarray:
    """Sorted row positions a spec touches: every evaluated month plus every training month."""
    parts = [np.array([i for i, _ in plan], dtype=int)] + [tr for _, tr in plan]
    return np.unique(np.concatenate(parts))


def shuffle_perms(m: int, n_draws: int, rng: np.random.Generator) -> np.ndarray:
    """(n_draws, m) integer array; every row is an independent random permutation of 0..m-1."""
    return rng.permuted(np.tile(np.arange(m), (n_draws, 1)), axis=1)


def shift_perms(m: int, min_shift: int = MIN_SHIFT) -> np.ndarray:
    """One row per circular shift s = min_shift .. m-min_shift (inclusive); row s is (0..m-1)+s mod m.
    A circular shift keeps the signal's own month-to-month smoothness but breaks its alignment."""
    shifts = np.arange(min_shift, m - min_shift + 1)
    return (np.arange(m)[None, :] + shifts[:, None]) % m


def placebo_forecasts(y: np.ndarray, X: np.ndarray, plan: list, perms: np.ndarray) -> np.ndarray:
    """
    Jets-model forecasts when the signal rows are re-assigned to months. `perms` has one row per
    placebo draw: in draw b, the k-th used row (see used_rows) receives the REAL signal values of
    used row perms[b, k] (so rows of the signal matrix move together, keeping the signals' cross-
    correlation). Everything else is untouched: same evaluated months, same training windows, same
    targets, same OLS with an intercept. Identity permutation == the real forecasts.

    Fast version: OLS for all draws of one evaluated month at once, through the centered normal
    equations (signals are first standardised with fixed constants: an affine rescaling does not
    change an OLS-with-intercept forecast, it only keeps the 3x3 systems well conditioned).
    Returns an array (n_draws, n_evaluated_months).
    """
    used = used_rows(plan)
    pos = np.full(len(y), -1)
    pos[used] = np.arange(len(used))
    XU = X[used]
    sd = XU.std(axis=0)
    sd[sd == 0] = 1.0
    PX = ((XU - XU.mean(axis=0)) / sd)[perms]          # (draws, used rows, signals): placebo signals

    out = np.empty((perms.shape[0], len(plan)))
    for e, (i, tr) in enumerate(plan):
        Z = PX[:, pos[tr], :]                          # (draws, n_train, k)
        ytr = y[tr]
        ybar = ytr.mean()
        zbar = Z.mean(axis=1)                          # (draws, k)
        Zc = Z - zbar[:, None, :]
        S = np.matmul(Zc.transpose(0, 2, 1), Zc)       # (draws, k, k)
        c = np.matmul(Zc.transpose(0, 2, 1), ytr - ybar)  # (draws, k)
        try:
            beta = np.linalg.solve(S, c[..., None])[..., 0]
        except np.linalg.LinAlgError:                  # a singular draw: fall back to least squares
            beta = np.einsum("bkl,bl->bk", np.linalg.pinv(S), c)
        out[:, e] = ybar + np.einsum("bk,bk->b", PX[:, pos[i], :] - zbar, beta)
    return out


def draw_stats(actual: np.ndarray, bench: np.ndarray, null: np.ndarray, F: np.ndarray) -> dict:
    """
    Scores every row of F (one row of forecasts per draw; a single real forecast is a 1-row F):
      r2_os      R^2_OS vs the pre-registered trailing-12 benchmark
      r2_gain    R^2_OS vs the no-signal expanding mean (the properly nested comparison)
      cw_p_bench Clark-West one-sided p vs the trailing-12 benchmark (the retired, non-nested one)
      surprise_t t-statistic of the slope in: (actual - bench) = a + b * (forecast - bench)
      hit_rate   share of months where sign(forecast - bench) == sign(actual - bench)
    """
    F = np.atleast_2d(F)
    n = F.shape[1]
    err = actual - F
    sse = (err ** 2).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = {
            "r2_os": 1.0 - sse / np.sum((actual - bench) ** 2),
            "r2_gain": 1.0 - sse / np.sum((actual - null) ** 2),
        }
        d = (actual - bench) ** 2 - (err ** 2 - (bench - F) ** 2)
        out["cw_p_bench"] = scipy_stats.norm.sf(d.mean(axis=1) / (d.std(axis=1, ddof=1) / np.sqrt(n)))
        surprise = actual - bench
        edge = F - bench
        ec = edge - edge.mean(axis=1, keepdims=True)
        sc = surprise - surprise.mean()
        r = (ec @ sc) / np.sqrt((ec ** 2).sum(axis=1) * (sc ** 2).sum())
        out["surprise_t"] = r * np.sqrt((n - 2) / (1.0 - r ** 2))
        out["hit_rate"] = (np.sign(edge) == np.sign(surprise)).mean(axis=1)
    return out


def rank_pvalue(observed: float, placebo: np.ndarray) -> float:
    """One-sided placebo p-value for 'bigger is better' statistics:
    (1 + #placebo draws at least as good as the real one) / (1 + #draws) -- Phipson & Smyth (2010),
    so p is never exactly 0 and the real data counts as one of the draws."""
    placebo = np.asarray(placebo, float)
    placebo = placebo[np.isfinite(placebo)]
    if not np.isfinite(observed) or len(placebo) == 0:
        return float("nan")
    return float((1 + np.sum(placebo >= observed)) / (1 + len(placebo)))


def verdict_label(effect: float, p_shuffle: float, p_shift: float, alpha: float = PLACEBO_ALPHA) -> str:
    """'yes' = the effect (R^2 gain, or the surprise-regression t-stat) is positive AND beats both placebo
    families at `alpha`; 'partly' = positive and beats exactly one of them; 'no' = everything else."""
    if not (np.isfinite(effect) and effect > 0 and np.isfinite(p_shuffle) and np.isfinite(p_shift)):
        return "no"
    hits = int(p_shuffle < alpha) + int(p_shift < alpha)
    return {2: "yes", 1: "partly", 0: "no"}[hits]


def surprise_hac(edge: np.ndarray, surprise: np.ndarray, lags: int = HAC_LAGS) -> tuple[float, float]:
    """Slope t-statistic and two-sided p-value of surprise = a + b*edge with Newey-West (1987)
    standard errors (Bartlett kernel, `lags` lags, normal reference -- statsmodels' HAC default)."""
    if len(edge) <= 2 or not np.std(edge) > 0:
        return float("nan"), float("nan")
    m = sm.OLS(surprise, sm.add_constant(edge, has_constant="add")).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(m.tvalues[1]), float(m.pvalues[1])


def segment_stats(df: pd.DataFrame, base_flag: np.ndarray, plan: list) -> dict:
    """
    R^2_OS (vs trailing-12) and r2_gain (vs the no-signal model) inside three stretches of the evaluated
    months, computed from the SAME pooled forecasts (nothing is re-estimated):
      pre    evaluated months before SPLIT_MONTH (2018-01..2020-02)
      base   evaluated months with covid_base_flag==1 (2022-07..2023-06): their YoY numbers compare
             against COVID-depressed months a year earlier (D21), so level shifts there are partly mechanical
      later  every other evaluated month from SPLIT_MONTH on (2023-07..2024-10)
    """
    month = df["month"].to_numpy()
    is_base = base_flag[np.array([i for i, _ in plan], dtype=int)] == 1
    masks = {
        "pre": month < SPLIT_MONTH,
        "base": (month >= SPLIT_MONTH) & is_base,
        "later": (month >= SPLIT_MONTH) & ~is_base,
    }
    out = {}
    for name, mask in masks.items():
        out[f"n_{name}"] = int(mask.sum())
        if mask.sum() >= 3:
            a, f, f0, b = (df[c].to_numpy(float)[mask] for c in ("actual", "forecast", "forecast_null", "benchmark"))
            out[f"r2_os_{name}"] = r2_oos(a, f, b)
            out[f"r2_gain_{name}"] = r2_oos(a, f, f0)
        else:
            out[f"r2_os_{name}"] = out[f"r2_gain_{name}"] = float("nan")
    return out


# One line per column of results/tables/conf_c1_summary.csv (written into the report's column guide, and
# checked by a test so that no column is ever left undocumented).
COLUMN_NOTES = [
    (("target", "spec", "tfmsc_variant", "covid_variant"),
     "Which regression: target, signal set, TFMSC timing ('live' = month t's own count, the labelled live-ADS-B assumption; "
     "'cons' = month t-1's official count; the OPSNET-only spec is listed under 'live' but needs no assumption) and COVID rule "
     "('primary' or 'skip_covid_base' = D21)."),
    (("n",), "Number of evaluated months."),
    (("r2_os",), "PRE-REGISTERED out-of-sample R^2 of the jets model vs the trailing-12 benchmark (Campbell & Thompson 2008)."),
    (("cw_stat", "cw_pvalue"),
     "PRE-REGISTERED Clark-West statistic / one-sided p vs the trailing-12 benchmark. NOT a valid test (benchmark not nested)."),
    (("corr_forecast_actual",), "Correlation of the jets forecast with the actual number."),
    (("hit_rate",), "Share of months where sign(forecast - benchmark) = sign(actual - benchmark)."),
    (("surprise_beta", "surprise_t", "surprise_pvalue", "surprise_r2"),
     "PRE-REGISTERED OLS of surprise (actual - benchmark) on edge (forecast - benchmark): slope, t, two-sided p (plain errors), R^2."),
    (("r2_os_nosignal", "cw_pvalue_nosignal"),
     "The no-signal model (average of the same training rows) scored exactly like the jets model against the trailing-12 benchmark."),
    (("r2_gain",), "HEADLINE: R^2_OS of the jets model vs the no-signal model (positive = the signals add information)."),
    (("cw_nested_stat", "cw_nested_p", "cw_nested_p_nw3"),
     "Clark-West test of jets model vs no-signal model (the nested pair): statistic, one-sided p with iid variance, with Newey-West (3 lags)."),
    (("placebo_p_shuffle", "placebo_p_shift", "placebo_p"),
     "Rank p-values of r2_gain among shuffled-signal and circular-shift placebos, and the larger of the two."),
    (("verdict",), "'yes' = positive r2_gain and both placebo p < 0.05; 'partly' = one of them; 'no' = neither."),
    (("n_shuffles", "n_shifts"), "Number of shuffled / circular-shift placebo draws."),
    (("placebo_gain_p05", "placebo_gain_p50", "placebo_gain_p95"),
     "5th / 50th / 95th percentile of r2_gain over the shuffled placebos."),
    (("placebo_gain_p95_shift",), "95th percentile of r2_gain over the circular-shift placebos."),
    (("old_bar_pass", "old_bar_noise_rate"),
     "Whether the real spec passes the retired bar (r2_os > 0 and cw_pvalue < 0.10), and the share of shuffled-signal placebos that do."),
    (("surprise_t_hac", "surprise_p_hac"),
     "Surprise-regression slope t and two-sided p with Newey-West (3 lags) errors, normal reference."),
    (("surprise_p_placebo_shuffle", "surprise_p_placebo_shift"),
     "One-sided rank p of the surprise-regression slope t among shuffled / circular-shift placebos."),
    (("surprise_verdict",), "'yes' = positive slope t and both of those placebo p < 0.05; 'partly' / 'no' as for verdict."),
    (("surprise_r2_nosignal", "surprise_p_nosignal"),
     "R^2 and plain p of the same regression using the no-signal model's own edge (average of all earlier months - trailing-12)."),
    (("hit_rate_nosignal", "hit_rate_placebo_mean", "hit_rate_p_placebo_shuffle"),
     "Hit rate of the no-signal model; mean hit rate over shuffled placebos; one-sided rank p of the real hit rate."),
    (("n_pre", "r2_os_pre", "r2_gain_pre", "n_base", "r2_os_base", "r2_gain_base", "n_later", "r2_os_later", "r2_gain_later"),
     "Months, r2_os and r2_gain inside three stretches (before COVID / COVID base-effect months / later), from the same pooled forecasts."),
    (("n_bench_stale",), "Evaluated post-COVID months whose trailing-12 benchmark window starts before COVID."),
]
FORECAST_COLUMN_NOTE = (
    "`conf_c1_forecasts.csv`: one row per evaluated month and variant: `month`, `forecast` (jets model), `actual`, `benchmark` "
    "(trailing-12 mean), `n_train` (training months used), `forecast_null` (no-signal model), `bench_start` (first month of the "
    "benchmark window), plus the four variant columns."
)


NAN_CAL_KEYS = [
    "r2_os_nosignal", "cw_pvalue_nosignal", "r2_gain", "cw_nested_stat", "cw_nested_p", "cw_nested_p_nw3",
    "placebo_p_shuffle", "placebo_p_shift", "placebo_p", "verdict",
    "placebo_gain_p05", "placebo_gain_p50", "placebo_gain_p95", "placebo_gain_p95_shift",
    "old_bar_pass", "old_bar_noise_rate", "n_shuffles", "n_shifts",
    "surprise_t_hac", "surprise_p_hac", "surprise_p_placebo_shuffle", "surprise_p_placebo_shift",
    "surprise_r2_nosignal", "surprise_p_nosignal", "surprise_verdict",
    "hit_rate_nosignal", "hit_rate_placebo_mean", "hit_rate_p_placebo_shuffle",
    "n_pre", "r2_os_pre", "r2_gain_pre", "n_base", "r2_os_base", "r2_gain_base",
    "n_later", "r2_os_later", "r2_gain_later", "n_bench_stale",
]


def calibrated_metrics(df: pd.DataFrame, plan: list, y: np.ndarray, X: np.ndarray, base_flag: np.ndarray,
                       rng: np.random.Generator, n_shuffles: int = N_SHUFFLES) -> dict:
    """
    The post-review, calibrated numbers for one spec/variant (see the module docstring).
    `df`, `plan`, `y`, `X` come from spec_forecasts; `base_flag` is the panel's covid_base_flag array.
    """
    out = {k: float("nan") for k in NAN_CAL_KEYS}
    out["old_bar_pass"] = False
    out["verdict"] = out["surprise_verdict"] = "no"
    n = len(df)
    if n < 5:
        return out

    actual, f, f0, bench = (df[c].to_numpy(float) for c in ("actual", "forecast", "forecast_null", "benchmark"))
    obs = draw_stats(actual, bench, f0, f)                     # the real forecasts, scored
    obs = {k: float(v[0]) for k, v in obs.items()}
    null = draw_stats(actual, bench, f0, f0)                   # the no-signal model, scored the same way

    # --- the no-signal model on its own: how much of the pre-registered "edge" is just its anchor
    out["r2_os_nosignal"] = float(null["r2_os"][0])
    out["cw_pvalue_nosignal"] = float(null["cw_p_bench"][0])
    out["hit_rate_nosignal"] = float(null["hit_rate"][0])

    # --- the properly nested comparison: jets model vs intercept-only model on the same rows
    out["r2_gain"] = obs["r2_gain"]
    out["cw_nested_stat"], out["cw_nested_p"] = clark_west(actual, f, f0)
    _, out["cw_nested_p_nw3"] = clark_west_hac(actual, f, f0, lags=HAC_LAGS)

    # --- placebo draws: identical pipeline, fake signals
    m = len(used_rows(plan))
    perms_shuffle = shuffle_perms(m, n_shuffles, rng)
    perms_shift = shift_perms(m)
    # self-check: the fast placebo engine, run on the identity permutation, must reproduce the
    # real forecasts (so the observed score and the placebo scores come from the same arithmetic)
    f_engine = placebo_forecasts(y, X, plan, np.arange(m)[None, :])[0]
    if not np.allclose(f_engine, f, rtol=1e-6, atol=1e-6 * max(1.0, float(np.abs(f).max()))):
        raise RuntimeError("placebo engine does not reproduce the real forecasts; refusing to continue")

    stats_shuffle = draw_stats(actual, bench, f0, placebo_forecasts(y, X, plan, perms_shuffle))
    stats_shift = draw_stats(actual, bench, f0, placebo_forecasts(y, X, plan, perms_shift))
    out["n_shuffles"], out["n_shifts"] = len(perms_shuffle), len(perms_shift)
    out["placebo_p_shuffle"] = rank_pvalue(obs["r2_gain"], stats_shuffle["r2_gain"])
    out["placebo_p_shift"] = rank_pvalue(obs["r2_gain"], stats_shift["r2_gain"])
    out["placebo_p"] = max(out["placebo_p_shuffle"], out["placebo_p_shift"])   # the conservative one
    out["verdict"] = verdict_label(obs["r2_gain"], out["placebo_p_shuffle"], out["placebo_p_shift"])
    g = stats_shuffle["r2_gain"]
    out["placebo_gain_p05"], out["placebo_gain_p50"], out["placebo_gain_p95"] = (
        float(v) for v in np.nanpercentile(g, [5, 50, 95]))
    out["placebo_gain_p95_shift"] = float(np.nanpercentile(stats_shift["r2_gain"], 95))

    # the retired bar ("R^2_OS > 0 and CW p < 0.10 vs the trailing-12 mean"): did the real model pass
    # it, and how often does a RANDOM signal pass it?
    out["old_bar_pass"] = bool(obs["r2_os"] > 0 and obs["cw_p_bench"] < 0.10)
    out["old_bar_noise_rate"] = float(np.mean((stats_shuffle["r2_os"] > 0) & (stats_shuffle["cw_p_bench"] < 0.10)))

    # --- the NGCB-surprise regression: Newey-West errors, placebo ranks, and the no-signal baseline
    surprise = actual - bench
    out["surprise_t_hac"], out["surprise_p_hac"] = surprise_hac(f - bench, surprise)
    out["surprise_p_placebo_shuffle"] = rank_pvalue(obs["surprise_t"], stats_shuffle["surprise_t"])
    out["surprise_p_placebo_shift"] = rank_pvalue(obs["surprise_t"], stats_shift["surprise_t"])
    out["surprise_verdict"] = verdict_label(obs["surprise_t"], out["surprise_p_placebo_shuffle"],
                                            out["surprise_p_placebo_shift"])
    if np.std(f0 - bench) > 0:
        m0 = sm.OLS(surprise, sm.add_constant(f0 - bench, has_constant="add")).fit()
        out["surprise_r2_nosignal"], out["surprise_p_nosignal"] = float(m0.rsquared), float(m0.pvalues[1])
    out["hit_rate_placebo_mean"] = float(np.nanmean(stats_shuffle["hit_rate"]))
    out["hit_rate_p_placebo_shuffle"] = rank_pvalue(obs["hit_rate"], stats_shuffle["hit_rate"])

    out.update(segment_stats(df, base_flag, plan))

    # --- benchmark-window fact for the report: after the COVID gap, how many evaluated months have a
    # trailing-12 window that still starts before COVID (there are no non-COVID rows in between)?
    out["n_bench_stale"] = int(np.sum((df["month"] > COVID_END) & (df["bench_start"] < COVID_START)))
    return out


# =============================================================================================
# 5. RUN EVERYTHING
# =============================================================================================
def run_all(panel: pd.DataFrame, n_shuffles: int = N_SHUFFLES, seed: int = SEED,
            log: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Runs every (target, spec, tfmsc_variant, covid_variant) combination. Returns
    (summary_df, forecasts_df). With log=True each variant also gets one row in results/runs.csv."""
    base_flag = panel["covid_base_flag"].to_numpy(float)
    summary_rows, forecast_frames = [], []
    combo = 0
    for target, spec, signals in SPEC_DEFS:
        tfmsc_variants = ["live", "cons"] if any(s in TFMSC_SIGNALS for s in signals) else ["live"]
        for tfmsc_variant in tfmsc_variants:
            for covid_variant, covid_base_col in COVID_VARIANTS:
                df, plan, y, X = spec_forecasts(panel, target, signals, tfmsc_variant, covid_base_col)
                metrics = compute_metrics(df)
                rng = np.random.default_rng([seed, combo])   # one reproducible stream per combination
                combo += 1
                cal = calibrated_metrics(df, plan, y, X, base_flag, rng, n_shuffles)
                summary_rows.append(dict(target=target, spec=spec, tfmsc_variant=tfmsc_variant,
                                          covid_variant=covid_variant, **metrics, **cal))
                if len(df):
                    df = df.copy()
                    df["target"], df["spec"] = target, spec
                    df["tfmsc_variant"], df["covid_variant"] = tfmsc_variant, covid_variant
                    forecast_frames.append(df)

                if log:
                    primary = tfmsc_variant == "live" and covid_variant == "primary"
                    log_run(
                        step="confidence", sleeve="C1", variant=f"{spec}__{tfmsc_variant}__{covid_variant}",
                        params={"target": target, "signals": signals, "tfmsc_variant": tfmsc_variant,
                                "covid_variant": covid_variant, "min_train_months": MIN_TRAIN_MONTHS,
                                "n_shuffles": n_shuffles, "min_shift": MIN_SHIFT, "hac_lags": HAC_LAGS,
                                "seed": seed},
                        sample="dev", primary=primary,
                        metrics={"n_trades": metrics["n"], "hit_rate": metrics["hit_rate"]},
                        notes=(f"C1 nowcast v2 (calibrated): R2_OS vs trailing-12={metrics['r2_os']:.4f} "
                               f"(pre-registered; CW_p={metrics['cw_pvalue']:.4f} is vs a NON-nested benchmark, "
                               f"not relied on) R2_gain_vs_nosignal={cal['r2_gain']:.4f} "
                               f"placebo_p_shuffle={cal['placebo_p_shuffle']:.4f} "
                               f"placebo_p_shift={cal['placebo_p_shift']:.4f} verdict={cal['verdict']} "
                               f"corr={metrics['corr_forecast_actual']:.3f} "
                               f"surprise_beta={metrics['surprise_beta']:.3f} "
                               f"(plain p={metrics['surprise_pvalue']:.3f}, NW3 p={cal['surprise_p_hac']:.3f}, "
                               f"placebo p={cal['surprise_p_placebo_shuffle']:.3f}/"
                               f"{cal['surprise_p_placebo_shift']:.3f}, R2={metrics['surprise_r2']:.3f})"),
                    )

    summary_df = pd.DataFrame(summary_rows)
    forecasts_df = (pd.concat(forecast_frames, ignore_index=True) if forecast_frames
                     else pd.DataFrame(columns=["month", "forecast", "actual", "benchmark", "n_train",
                                                 "forecast_null", "bench_start",
                                                 "target", "spec", "tfmsc_variant", "covid_variant"]))
    return summary_df, forecasts_df


# =============================================================================================
# 6. LABELS + PLOTS
# =============================================================================================
TARGET_LABEL = {"bacc_handle_yoy": "baccarat handle", "slot_handle_yoy": "slot handle",
                "strip_total_win_yoy": "total Strip win"}
SPEC_LABEL = {"all3": "all 3 jets signals", "longrange_excess_natl": "long-range excess",
              "lr_share_chg": "long-range share chg", "excess_natl": "national excess"}
SPEC_SIGNALS = {(t, sp): sig for t, sp, sig in SPEC_DEFS}
WHALE_TARGETS = ["bacc_handle_yoy", "strip_total_win_yoy"]   # targets whose jets signal is TFMSC-based
SLOT = "slot_handle_yoy"                                       # crowd signal: OPSNET only, no ADS-B assumption


def uses_tfmsc(target: str, spec: str) -> bool:
    """True when the spec reads a TFMSC-derived signal (so it has a live-vs-conservative timing choice)."""
    return any(sig in TFMSC_SIGNALS for sig in SPEC_SIGNALS[(target, spec)])


def timing_label(target: str, spec: str, tfmsc_variant: str) -> str:
    """Human label for the timing: only TFMSC-based specs depend on the live-ADS-B assumption."""
    if not uses_tfmsc(target, spec):
        return "OPSNET only"
    return "live ADS-B" if tfmsc_variant == "live" else "conservative t-1"


def spec_rows() -> list[tuple[str, str, str]]:
    """(target, spec, tfmsc_variant) in report order: each spec's live row, then its conservative row."""
    out = []
    for target, spec, _ in SPEC_DEFS:
        out.append((target, spec, "live"))
        if uses_tfmsc(target, spec):
            out.append((target, spec, "cons"))
    return out


def _style_axes(ax) -> None:
    """Recessive chrome, same look as src/lib/plots.py: hairline grid, muted ticks, no top/right spine."""
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9)
    ax.title.set_color(INK)
    ax.xaxis.label.set_color(INK_SECONDARY)
    ax.yaxis.label.set_color(INK_SECONDARY)


def _save(fig, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor(SURFACE)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def plot_forecast_vs_actual(forecasts_df: pd.DataFrame, target: str, path, summary_df: pd.DataFrame | None = None,
                            base_span: tuple[str, str] | None = None) -> None:
    """
    One target's headline spec (all 3 jets signals, live-ADS-B timing, primary COVID rule).
    Left: actual vs the jets model's forecast vs the no-signal model's forecast, month by month (lines
    break across the excluded COVID months). Right: forecast vs actual with the 45-degree line.
    The no-signal model is the plain average of all earlier months: the jets model has to beat THAT.
    """
    sub = forecasts_df[(forecasts_df["target"] == target) & (forecasts_df["spec"] == "all3")
                        & (forecasts_df["tfmsc_variant"] == "live") & (forecasts_df["covid_variant"] == "primary")]
    fig, (ax_t, ax_s) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [2.3, 1]})
    if len(sub):
        dates = pd.to_datetime(sub["month"] + "-01")
        full = pd.date_range(dates.min(), dates.max(), freq="MS")

        def series(col):
            return pd.Series(sub[col].to_numpy(float), index=dates).reindex(full)   # NaN gap -> line breaks

        covid_lo = pd.Timestamp(COVID_START + "-01")
        covid_hi = pd.Timestamp(COVID_END + "-01") + pd.offsets.MonthEnd(0)
        ax_t.axvspan(covid_lo, covid_hi, color=GRID, alpha=0.7, linewidth=0, zorder=1)
        # span labels sit just ABOVE the plot area so they never collide with the data
        ax_t.text(covid_lo + (covid_hi - covid_lo) / 2, 1.01, "COVID months excluded", transform=ax_t.get_xaxis_transform(),
                  ha="center", va="bottom", fontsize=8, color=INK_SECONDARY)
        if base_span is not None:
            b_lo = pd.Timestamp(base_span[0] + "-01")
            b_hi = pd.Timestamp(base_span[1] + "-01") + pd.offsets.MonthEnd(0)
            ax_t.axvspan(b_lo, b_hi, color=GRID, alpha=0.35, linewidth=0, zorder=1)
            ax_t.text(b_lo + (b_hi - b_lo) / 2, 1.01, "COVID base-effect months", transform=ax_t.get_xaxis_transform(),
                      ha="center", va="bottom", fontsize=8, color=INK_SECONDARY)
        ax_t.plot(full, series("forecast_null"), color=INK_MUTED, linewidth=1.6, zorder=2, label="no-signal model")
        ax_t.plot(full, series("forecast"), color=CATEGORICAL[0], linewidth=2.0, zorder=3, label="jets-signal model")
        ax_t.plot(full, series("actual"), color=INK, linewidth=1.6, zorder=4, label="actual (NGCB release)")
        ax_t.axhline(0, color=BASELINE, linewidth=0.8, zorder=1)
        # the legend lives in the empty COVID gap, where there are no lines to hide
        gap_mid = mdates.date2num(covid_lo + (covid_hi - covid_lo) / 2)
        ax_t.legend(loc="center", bbox_to_anchor=(gap_mid, 0.30), bbox_transform=ax_t.get_xaxis_transform(),
                    frameon=False, labelcolor=INK_SECONDARY, fontsize=8.5)

        lo = min(sub["forecast"].min(), sub["actual"].min())
        hi = max(sub["forecast"].max(), sub["actual"].max())
        pad = 0.05 * (hi - lo) if hi > lo else 1.0
        ax_s.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=BASELINE, linewidth=1.0, linestyle="--", zorder=1)
        ax_s.scatter(sub["forecast"], sub["actual"], color=CATEGORICAL[0], alpha=0.85, s=34,
                     edgecolors=SURFACE, linewidths=1.0, zorder=3)
        corr_txt = f" (correlation {np.corrcoef(sub['forecast'], sub['actual'])[0, 1]:+.2f})" if len(sub) > 2 else ""
    else:
        corr_txt = ""
    ax_t.set_ylabel("Year-over-year change (%)")
    ax_t.set_xlabel("no-signal model = plain average of all earlier months; lines break across excluded months",
                    fontsize=8.5)
    ax_t.set_title("Month by month", loc="left", fontsize=10)
    ax_s.set_xlabel("Forecast (%)   [dashed line = perfect forecast]", fontsize=8.5)
    ax_s.set_ylabel("Actual (%)")
    ax_s.set_title("Forecast vs actual" + corr_txt, loc="left", fontsize=10)
    for ax in (ax_t, ax_s):
        _style_axes(ax)

    sub_title = ""
    if summary_df is not None:
        r = summary_df[(summary_df["target"] == target) & (summary_df["spec"] == "all3")
                        & (summary_df["tfmsc_variant"] == "live") & (summary_df["covid_variant"] == "primary")]
        if len(r):
            r = r.iloc[0]
            sub_title = (f"n = {int(r['n'])} months | R^2 gain over no-signal model {r['r2_gain']:+.3f} | "
                         f"placebo p: shuffled {r['placebo_p_shuffle']:.4f}, circular shift {r['placebo_p_shift']:.3f}")
    fig.suptitle(f"C1 nowcast, {TARGET_LABEL[target]}: all 3 jets signals, live-ADS-B timing, non-COVID months",
                 x=0.01, ha="left", fontsize=11.5, color=INK, y=1.02)
    if sub_title:
        fig.text(0.01, 0.975, sub_title, ha="left", va="top", fontsize=9, color=INK_SECONDARY)
    fig.tight_layout()
    _save(fig, path)


def plot_placebo_summary(summary_df: pd.DataFrame, path) -> None:
    """
    Observed out-of-sample R^2 gain over the no-signal model (dot) against what FAKE signals achieve:
    the grey bar is the middle 90% of the shuffled-signal placebos, the tick is the 95th percentile of the
    circular-shift placebos. A dot to the right of both is a spec that beats the placebos. Left panel: the
    primary COVID rule; right panel: the D21 variant (also dropping 2022-07..2023-06).
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    rows = spec_rows()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6), sharey=True)
    titles = {"primary": "All non-COVID months", "skip_covid_base": "Also dropping the COVID base-effect months (D21)"}
    needs_assumption = CATEGORICAL[0]
    assumption_free = CATEGORICAL[1]
    for ax, (cv, title) in zip(axes, titles.items()):
        for k, (t, sp, tv) in enumerate(rows):
            r = summary_df[(summary_df["target"] == t) & (summary_df["spec"] == sp)
                            & (summary_df["tfmsc_variant"] == tv) & (summary_df["covid_variant"] == cv)]
            if not len(r):
                continue
            r = r.iloc[0]
            y = len(rows) - 1 - k
            colour = needs_assumption if (uses_tfmsc(t, sp) and tv == "live") else assumption_free
            ax.barh(y, r["placebo_gain_p95"] - r["placebo_gain_p05"], left=r["placebo_gain_p05"], height=0.46,
                    color=BASELINE, zorder=2)
            ax.plot([r["placebo_gain_p95_shift"]] * 2, [y - 0.3, y + 0.3], color=INK_SECONDARY, linewidth=1.8, zorder=3)
            ax.scatter([r["r2_gain"]], [y], s=70, color=colour, edgecolors=SURFACE, linewidths=1.4, zorder=4)
        ax.axvline(0, color=BASELINE, linewidth=1.0, zorder=1)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("Out-of-sample R^2 gain over the no-signal model")
        _style_axes(ax)
        ax.grid(False, axis="y")
        sub_cv = summary_df[summary_df["covid_variant"] == cv]
        lo = min(sub_cv["placebo_gain_p05"].min(), sub_cv["r2_gain"].min())
        hi = max(sub_cv["placebo_gain_p95"].max(), sub_cv["placebo_gain_p95_shift"].max(), sub_cv["r2_gain"].max())
        margin = 0.06 * (hi - lo)
        ax.set_xlim(lo - margin, hi + margin)   # room so no bar or dot touches the frame
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([f"{TARGET_LABEL[t]} <- {SPEC_LABEL[sp]} ({timing_label(t, sp, tv)})"
                             for (t, sp, tv) in reversed(rows)], fontsize=8.5)
    handles = [
        Line2D([], [], marker="o", linestyle="", markersize=8, color=needs_assumption,
               label="actual result: needs the live-ADS-B assumption"),
        Line2D([], [], marker="o", linestyle="", markersize=8, color=assumption_free,
               label="actual result: assumption-free (t-1 TFMSC or OPSNET only)"),
        Patch(facecolor=BASELINE, label="shuffled-signal placebos, middle 90%"),
        Line2D([], [], color=INK_SECONDARY, linewidth=1.8, label="circular-shift placebos, 95th percentile"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8.5, labelcolor=INK_SECONDARY,
               bbox_to_anchor=(0.5, -0.07))
    fig.suptitle("C1: does the real signal beat fake signals? (dot right of the grey bar and the tick = yes)",
                 x=0.01, ha="left", fontsize=11.5, color=INK, y=1.0)
    fig.tight_layout()
    _save(fig, path)


# =============================================================================================
# 7. THE PLAIN-ENGLISH REPORT (results/conf_c1_nowcast.md)
# Every number in the prose is pulled from the summary table, never typed by hand, and each
# qualitative sentence is only written if the numbers actually support it.
# =============================================================================================
def _to_markdown_table(df: pd.DataFrame) -> str:
    """Tiny GitHub-flavored-markdown table writer (avoids adding the optional `tabulate`
    dependency just for this one report -- owner's Python stays simple/few-dependency)."""
    header = "| " + " | ".join(df.columns) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = "\n".join("| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False))
    return "\n".join([header, sep, body])


def _p(v) -> str:
    """p-value text: three decimals, '<0.001' below that (smallest possible placebo p is 1/(B+1))."""
    if pd.isna(v):
        return "NA"
    return "<0.001" if v < 0.001 else f"{v:.3f}"


def _s(v, nd: int = 3) -> str:
    """Signed number text."""
    return "NA" if pd.isna(v) else f"{v:+.{nd}f}"


def _rng(series: pd.Series, nd: int = 3) -> str:
    """'a to b' (signed) for a column of numbers; a single value if they all round the same."""
    lo, hi = series.min(), series.max()
    return f"{lo:+.{nd}f}" if f"{lo:+.{nd}f}" == f"{hi:+.{nd}f}" else f"{lo:+.{nd}f} to {hi:+.{nd}f}"


def _prng(series: pd.Series) -> str:
    """'a-b' (unsigned, p-value style) for a column of p-values."""
    lo, hi = series.min(), series.max()
    return _p(lo) if _p(lo) == _p(hi) else f"{_p(lo)}-{_p(hi)}"


def _lead(k: int, n: int) -> str:
    """'yes' / 'partly' / 'no' for k of n specifications passing."""
    return "yes" if k == n else ("no" if k == 0 else "partly")


def _gains(df: pd.DataFrame) -> str:
    """The R^2 gains of some specifications; if only some of them pass, passing and failing rows get their own range."""
    ok = df["verdict"] == "yes"
    if ok.all() or not ok.any():
        return _rng(df["r2_gain"])
    return f"{_rng(df[ok]['r2_gain'])}; failing: {_rng(df[~ok]['r2_gain'])}"


def _spec_name(row) -> str:
    return f"{TARGET_LABEL[row['target']]} <- {SPEC_LABEL[row['spec']]} ({timing_label(row['target'], row['spec'], row['tfmsc_variant'])})"


def _ordered(S: pd.DataFrame, covid: str) -> pd.DataFrame:
    """The summary rows of one COVID rule, in report order (each spec's live row, then its conservative row)."""
    parts = []
    for t, sp, tv in spec_rows():
        r = S[(S["target"] == t) & (S["spec"] == sp) & (S["tfmsc_variant"] == tv) & (S["covid_variant"] == covid)]
        parts.append(r)
    return pd.concat(parts, ignore_index=True)


def _verdict_table(S: pd.DataFrame, covid: str) -> str:
    rows = []
    for _, r in _ordered(S, covid).iterrows():
        rows.append({
            "target": TARGET_LABEL[r["target"]], "signals": SPEC_LABEL[r["spec"]],
            "timing": timing_label(r["target"], r["spec"], r["tfmsc_variant"]), "n": int(r["n"]),
            "R^2_OS vs trailing-12 (pre-registered)": _s(r["r2_os"]),
            "R^2 gain over no-signal model": _s(r["r2_gain"]),
            "placebo p, shuffled": _p(r["placebo_p_shuffle"]), "placebo p, circular shift": _p(r["placebo_p_shift"]),
            "nested Clark-West p (iid / Newey-West)": f"{_p(r['cw_nested_p'])} / {_p(r['cw_nested_p_nw3'])}",
            "beats both placebos?": r["verdict"],
        })
    return _to_markdown_table(pd.DataFrame(rows))


def _segment_table(S: pd.DataFrame) -> str:
    rows = []

    def cell(r, name):
        return "n/a" if r[f"n_{name}"] < 3 or pd.isna(r[f"r2_gain_{name}"]) else f"{r[f'r2_gain_{name}']:+.3f} ({int(r[f'n_{name}'])})"

    for _, r in _ordered(S, "primary").iterrows():
        rows.append({
            "target": TARGET_LABEL[r["target"]], "signals": SPEC_LABEL[r["spec"]],
            "timing": timing_label(r["target"], r["spec"], r["tfmsc_variant"]),
            "2018-01..2020-02 (before COVID)": cell(r, "pre"),
            "2022-07..2023-06 (base-effect months)": cell(r, "base"),
            "2023-07..2024-10 (later)": cell(r, "later"),
            "all evaluated months": f"{r['r2_gain']:+.3f} ({int(r['n'])})",
        })
    return _to_markdown_table(pd.DataFrame(rows))


def _surprise_table(S: pd.DataFrame, covid: str) -> str:
    rows = []
    for _, r in _ordered(S, covid).iterrows():
        rows.append({
            "target": TARGET_LABEL[r["target"]], "signals": SPEC_LABEL[r["spec"]],
            "timing": timing_label(r["target"], r["spec"], r["tfmsc_variant"]),
            "slope": _s(r["surprise_beta"], 2),
            "p, plain / Newey-West": f"{_p(r['surprise_pvalue'])} / {_p(r['surprise_p_hac'])}",
            "placebo p, shuffled / shift": f"{_p(r['surprise_p_placebo_shuffle'])} / {_p(r['surprise_p_placebo_shift'])}",
            "R^2 of edge -> surprise: model / no-signal": f"{r['surprise_r2']:.3f} / {r['surprise_r2_nosignal']:.3f}",
            "hit rate: model / no-signal / random-signal avg": f"{r['hit_rate']:.2f} / {r['hit_rate_nosignal']:.2f} / {r['hit_rate_placebo_mean']:.2f}",
            "beats both placebos?": r["surprise_verdict"],
        })
    return _to_markdown_table(pd.DataFrame(rows))


def _old_bar_table(S: pd.DataFrame) -> str:
    rows = []
    for _, r in _ordered(S, "primary").iterrows():
        rows.append({
            "target": TARGET_LABEL[r["target"]], "signals": SPEC_LABEL[r["spec"]],
            "timing": timing_label(r["target"], r["spec"], r["tfmsc_variant"]),
            "R^2_OS vs trailing-12": _s(r["r2_os"]), "Clark-West p (not nested)": _p(r["cw_pvalue"]),
            "passed the old bar?": "yes" if r["old_bar_pass"] else "no",
            "model with NO signal: R^2_OS": _s(r["r2_os_nosignal"]),
            "model with NO signal: Clark-West p": _p(r["cw_pvalue_nosignal"]),
            "share of shuffled-signal placebos that pass the old bar": f"{100 * r['old_bar_noise_rate']:.0f}%",
        })
    return _to_markdown_table(pd.DataFrame(rows))


def _preregistered_table(S: pd.DataFrame) -> str:
    """The first version's table, unchanged: the first six columns keep their original order and format."""
    cols = ["target", "spec", "tfmsc_variant", "covid_variant", "n", "r2_os", "cw_pvalue",
            "corr_forecast_actual", "hit_rate", "surprise_beta", "surprise_pvalue", "surprise_r2"]
    fmt = S[cols].copy()
    for c in ("r2_os", "corr_forecast_actual", "hit_rate", "surprise_beta", "surprise_r2"):
        fmt[c] = fmt[c].map(lambda v: f"{v:.3f}" if pd.notna(v) else "NA")
    for c in ("cw_pvalue", "surprise_pvalue"):
        fmt[c] = fmt[c].map(lambda v: f"{v:.4g}" if pd.notna(v) else "NA")  # 4g: don't round tiny p to "0.000"
    return _to_markdown_table(fmt)


def _short_answer(S: pd.DataFrame) -> list[str]:
    """The plain-English bullets at the top. Each sentence is built from the table, with its
    qualitative claim checked first (otherwise a neutral sentence is written instead)."""
    P = S[S["covid_variant"] == "primary"]
    D = S[S["covid_variant"] == "skip_covid_base"]
    whale = lambda df, tv: df[df["target"].isin(WHALE_TARGETS) & (df["tfmsc_variant"] == tv)]
    L, LD, C, CD = whale(P, "live"), whale(D, "live"), whale(P, "cons"), whale(D, "cons")
    out = []

    # --- 1. live-ADS-B assumption: baccarat + total win
    LY, LN = L[L["verdict"] == "yes"], L[L["verdict"] != "yes"]          # the numbers of the passing rows only
    yes_l, yes_ld = len(LY), int((LD["verdict"] == "yes").sum())
    b1 = f"**With the labelled live-ADS-B assumption: {_lead(yes_l, len(L))}, for baccarat handle and total Strip win.** "
    if yes_l:
        b1 += (f"{yes_l} of {len(L)} specifications have an out-of-sample R^2 gain of {_rng(LY['r2_gain'])} over a plain long-run "
               f"average (squared forecast error {100 * LY['r2_gain'].min():.0f}-{100 * LY['r2_gain'].max():.0f}% lower), "
               "and beat both kinds of fake-signal placebo (placebo p at most "
               f"{LY['placebo_p_shuffle'].max():.4f} for shuffled signals, {LY['placebo_p_shift'].max():.3f} for circular shifts). ")
    if len(LN):
        b1 += f"Failing: {len(LN)} of {len(L)} (gain {_rng(LN['r2_gain'])}, placebo p {_prng(LN['placebo_p'])}). "
    b1 += (f"With the 12 COVID base-effect months removed (D21), {yes_ld} of {len(LD)} {'still do' if not len(LN) else 'beat both'} "
           f"(gain {_gains(LD)}).")
    bacc_l = L[L["target"] == "bacc_handle_yoy"]
    strip_l = L[L["target"] == "strip_total_win_yoy"]
    if len(bacc_l) and len(strip_l):
        if (bacc_l["r2_gain_pre"] > 0).all() and (bacc_l["r2_gain_later"] > 0).all() and (bacc_l["r2_gain_base"] < 0).all():
            b1 += (f" Baccarat's gain is positive before COVID ({_rng(bacc_l['r2_gain_pre'])}) and after the base-effect "
                   f"months ({_rng(bacc_l['r2_gain_later'])}) but negative inside them ({_rng(bacc_l['r2_gain_base'])}).")
        if (strip_l["r2_gain_pre"].abs() < 0.03).all() and (strip_l["r2_gain_later"] > 0).all() and (strip_l["r2_gain_base"] > 0).all():
            b1 += (f" Total Strip win's gain is entirely post-COVID: {_rng(strip_l['r2_gain_pre'])} over 2018-01..2020-02 "
                   f"(about zero), {_rng(strip_l['r2_gain_base'])} in the base-effect months, {_rng(strip_l['r2_gain_later'])} over 2023-07..2024-10.")
    out.append(b1)

    # --- 2. conservative timing: baccarat + total win
    yes_c = int((C["verdict"] == "yes").sum())
    bacc_c = C[C["target"] == "bacc_handle_yoy"]
    strip_c = C[C["target"] == "strip_total_win_yoy"]
    strip_cd = CD[CD["target"] == "strip_total_win_yoy"]
    if yes_c == 0 and len(bacc_c) and len(strip_c) and len(strip_cd):
        sc, scd = strip_c.iloc[0], strip_cd.iloc[0]
        b2 = (f"**Without that assumption (month t-1's official TFMSC count, the conservative timing): no, for both.** "
              f"0 of {len(C)} specifications beat the placebos. Baccarat: "
              + (f"all {len(bacc_c)} specifications do WORSE than a plain average (" if (bacc_c["r2_gain"] < 0).all() else "compared with a plain average (")
              + f"gain {_rng(bacc_c['r2_gain'])}; placebo p {_prng(bacc_c['placebo_p'])}). Total Strip win: gain "
              f"{_s(sc['r2_gain'])}, placebo p {_p(sc['placebo_p_shuffle'])} (shuffled) and {_p(sc['placebo_p_shift'])} (circular shift), "
              f"so it cannot be told apart from noise; with D21 it is {_s(scd['r2_gain'])} (placebo p {_p(scd['placebo_p_shuffle'])} / "
              f"{_p(scd['placebo_p_shift'])}).")
        if yes_l:
            b2 += (" So for these two targets the first link of the mechanism rests on the "
                   "live-ADS-B assumption (that a live ADS-B tracker reproduces month t's official long-range jet count), "
                   "which this test cannot check.")
    else:
        b2 = (f"**Without that assumption (conservative timing): {_lead(yes_c, len(C))}.** {yes_c} of {len(C)} baccarat / total-win "
              "specifications beat the placebos; see the tables below for which ones.")
    out.append(b2)

    # --- 3. slot handle
    SL, SLD = P[P["target"] == SLOT], D[D["target"] == SLOT]
    yes_s, yes_sd = int((SL["verdict"] == "yes").sum()), int((SLD["verdict"] == "yes").sum())
    pre_ok = (SL["r2_gain_pre"] <= 0).all()
    base_ok = (SL["r2_gain_base"] > 0).all()
    later_ok = (SL["r2_gain_later"].max() < 0.05)
    if yes_s == len(SL) and yes_sd == 0 and pre_ok and base_ok and later_ok:
        b3 = (f"**Slot handle (crowd signal, OPSNET only, so no ADS-B assumption): passes the placebos in the primary rule, but only "
              f"because of 12 COVID base-effect months, so it is not counted as support.** "
              f"All {len(SL)} specifications beat the placebos (gain {_rng(SL['r2_gain'])}), but the gain comes from the 12 months "
              f"2022-07..2023-06 ({_rng(SL['r2_gain_base'])}); before COVID it is {_rng(SL['r2_gain_pre'])} and over 2023-07..2024-10 "
              f"{_rng(SL['r2_gain_later'])}. With those 12 months removed (D21) {yes_sd} of {len(SLD)} pass "
              f"(gain {_rng(SLD['r2_gain'])}; placebo p {_prng(SLD['placebo_p'])}). Every year-over-year number in those months is measured "
              "against a COVID-depressed month, so a signal and a target can move together for purely mechanical reasons; "
              "that is why D21 exists. This test cannot prove that is what happened here, only that the edge is gone without those months.")
    else:
        b3 = (f"**Slot handle (crowd signal, OPSNET only): {_lead(yes_s, len(SL))} in the primary rule, {_lead(yes_sd, len(SLD))} with D21.** "
              f"{yes_s} of {len(SL)} specifications beat the placebos (gain {_gains(SL)}); with D21 {yes_sd} of {len(SLD)} "
              f"(gain {_gains(SLD)}). See the stretch table for where the gain sits.")
    out.append(b3)

    # --- 4. the NGCB-surprise regression
    live_all = P[P["tfmsc_variant"] == "live"]
    cons_all = P[P["tfmsc_variant"] == "cons"]
    su_l = int((live_all["surprise_verdict"] == "yes").sum())
    su_c_rows = cons_all[cons_all["surprise_verdict"] == "yes"]
    su_ld = int((D[D["tfmsc_variant"] == "live"]["surprise_verdict"] == "yes").sum())
    n_ld = int((D["tfmsc_variant"] == "live").sum())
    names = ", ".join(_spec_name(r) for _, r in su_c_rows.iterrows()) or "none"
    same = yes_l > 0 and yes_c == 0 and 2 * su_l > len(live_all) and 2 * len(su_c_rows) < len(cons_all)   # yes with the assumption, no without it
    out.append(
        f"**Does the model's edge over the naive trailing average predict the NGCB surprise?{' The same pattern.' if same else ''}** With the live "
        f"assumption {su_l} of {len(live_all)} specifications predict the surprise better than random signals do (both placebo p < 0.05; "
        f"{su_ld} of {n_ld} under D21). With the conservative timing {len(su_c_rows)} of {len(cons_all)} do ({names}). Part of this "
        "relationship exists even with no jets signal at all (the long-run average pulls the forecast back toward its mean, "
        "which predicts some of the surprise): R^2 of edge -> surprise is "
        f"{live_all['surprise_r2_nosignal'].min():.2f}-{live_all['surprise_r2_nosignal'].max():.2f} for the no-signal model against "
        f"{live_all['surprise_r2'].min():.2f}-{live_all['surprise_r2'].max():.2f} for the live-timing jets models.")

    # --- 5. what this does not show
    n_after = int((P["n_base"] + P["n_later"]).max())
    out.append(
        f"**What this does not show.** n is only {int(P['n'].max())} months (about {n_after} of them after COVID), which is thin "
        f"whatever the p-values say; the {len(S)} specifications are different "
        "cuts of the same data, not independent tests, and no multiple-testing adjustment is applied; and C1 checks only the FIRST link "
        "(jets -> gaming numbers), not whether the market trades on it (that is the sleeves' and event study's job). "
        "None of this changes the primary spec (D22).")
    return out


def write_report(summary_df: pd.DataFrame, forecasts_df: pd.DataFrame, facts: dict | None = None) -> None:
    """Plain-English results/conf_c1_nowcast.md: does jets -> gaming volumes hold out of sample?
    `facts` (from main) carries panel-derived statements the prose may make; without it those are left out."""
    S = summary_df.copy()
    facts = facts or {}
    first_m = forecasts_df["month"].min() if len(forecasts_df) else "NA"
    last_m = forecasts_df["month"].max() if len(forecasts_df) else "NA"
    P = S[S["covid_variant"] == "primary"]
    n_stale_p = int(P["n_bench_stale"].max())
    n_stale_d = int(S[S["covid_variant"] == "skip_covid_base"]["n_bench_stale"].max())
    n_shuffles = int(S["n_shuffles"].max())
    n_shifts_lo, n_shifts_hi = int(S["n_shifts"].min()), int(S["n_shifts"].max())

    ns = S[(S["target"] == "strip_total_win_yoy") & (S["spec"] == "all3") & (S["tfmsc_variant"] == "live")
           & (S["covid_variant"] == "primary")].iloc[0]
    old_bar_live = P[(P["tfmsc_variant"] == "live") & (P["target"].isin(WHALE_TARGETS))]

    L = []
    L.append("# C1 confidence-pack result: does the jets -> gaming-volume link hold out of sample?\n")
    L.append(
        "**Version 2 (calibrated).** The first version of this file called a specification a pass when its out-of-sample "
        "R^2 beat a trailing-12-month-mean benchmark and the Clark-West p-value was below 0.10. A review showed that bar is "
        "not calibrated (section 6: random signals pass it far too often, and so does a model with no jets signal at all). "
        "Every verdict below therefore comes from (a) a **no-signal model** comparison, which is the properly nested one, and "
        "(b) **placebo tests** that re-run the identical pipeline on fake signals. The pre-registered numbers are all still "
        "reported, unchanged (section 7).\n"
    )
    L.append(
        "Pre-registered 2026-10-03 ~05:40 (notes/ANALYSIS_PLAN.md CONFIDENCE PACK, docs/DECISIONS.md D22), before any backtest "
        "P&L existed. This checks the FIRST link of the trading mechanism only -- jets signals forecasting Strip gaming volumes "
        "a few weeks before the official NGCB release -- with no trading rule, position sizing or cost model involved. "
        f"Dev sample only (D20: whole window <= 2024-12-31): the evaluated months run {first_m} to {last_m} (the last month whose NGCB "
        "release is on or before 2024-12-31). Months with `covid_flag==1` (2020-03..2022-06) are excluded from fitting and "
        "evaluation everywhere; the D21 variant also excludes the `covid_base_flag` months, which removes the 12 evaluated "
        "months 2022-07..2023-06 (their year-over-year numbers compare against COVID-depressed months a year earlier).\n"
    )

    L.append("## Short answer\n")
    answer = _short_answer(S)
    whale_live = P[(P["tfmsc_variant"] == "live") & P["target"].isin(WHALE_TARGETS)]
    whale_cons = P[(P["tfmsc_variant"] == "cons") & P["target"].isin(WHALE_TARGETS)]
    slot_d21 = S[(S["covid_variant"] == "skip_covid_base") & (S["target"] == SLOT)]
    if ((whale_live["verdict"] == "yes").all() and (whale_cons["verdict"] == "yes").sum() == 0
            and (slot_d21["verdict"] == "yes").sum() == 0):
        L.append("**Yes for baccarat handle and total Strip win if you accept the live-ADS-B assumption, and no without it. "
                 "Slot handle does not survive removing the COVID base-effect months.**\n")
    else:
        L.append("**Mixed: the verdict depends on the target, the timing assumption and the COVID rule; "
                 "see the bullets and tables below.**\n")
    for b in answer:
        L.append(f"- {b}")
    L.append("")

    L.append("## 1. Results, all non-COVID months (primary rule)\n")
    L.append(_verdict_table(S, "primary"))
    L.append(
        "\n`R^2 gain over no-signal model` is the headline number: +0.14 means the jets signals cut out-of-sample squared "
        "forecast error by 14% compared with just forecasting the average of all earlier months; negative means the signals "
        "made the forecast worse. A spec **beats both placebos** (`yes`) when that gain is positive and the real signals "
        "outperform the fake ones with p < 0.05 in both placebo families; `partly` = one family only. Definitions are in section 5.\n"
    )
    L.append("![Observed gain vs placebo signals](plots/conf_c1_placebo.png)\n")

    L.append("## 2. The same, with the COVID base-effect months removed (D21: skip_covid_base)\n")
    L.append(_verdict_table(S, "skip_covid_base"))
    L.append("")

    L.append("## 3. Where the gain comes from\n")
    L.append(
        "R^2 gain over the no-signal model, computed from the same pooled primary-rule forecasts but only over each stretch "
        "(number of months in brackets). Small stretches are noisy; read signs and orders of magnitude, not decimals.\n"
    )
    L.append(_segment_table(S))
    L.append("")
    for t in TARGETS:
        L.append(f"![{TARGET_LABEL[t]}: forecast vs actual](plots/conf_c1_{t}.png)\n")

    L.append("## 4. Does the model's edge predict the NGCB surprise?\n")
    L.append(
        "The pre-registered question: does (forecast - naive trailing average) predict (actual - naive trailing average), i.e. the "
        "part of the NGCB number that the naive guess misses? `slope` is the regression slope of the surprise on the model's edge "
        "(1.0 = the edge is the right size). The plain p-value assumes independent months; the Newey-West p-value allows for "
        "autocorrelation (3 lags); the placebo p-values rank the real t-statistic against the t-statistics from fake signals "
        "(one-sided: a bigger positive t is better). "
        "`R^2 ... no-signal` is what the no-signal model's own edge (average of all earlier months minus trailing average) already "
        "achieves, and `hit rate` is how often the sign of the edge matches the sign of the surprise; the last number in that "
        "cell is the average over shuffled-signal placebos. Primary COVID rule shown; D21 numbers are in `conf_c1_summary.csv`.\n"
    )
    L.append(_surprise_table(S, "primary"))
    L.append("")
    hit = P[(P["hit_rate_p_placebo_shuffle"] < PLACEBO_ALPHA) & (P["hit_rate"] > P["hit_rate_nosignal"])]
    if len(hit):
        rest = P.drop(hit.index)
        same = int(((rest["hit_rate"] - rest["hit_rate_nosignal"]).abs() < 1e-12).sum())
        L.append(
            f"Calling the direction of the surprise better than random signals do (hit-rate placebo p < {PLACEBO_ALPHA}): "
            + "; ".join(f"{_spec_name(r)}, hit rate {r['hit_rate']:.2f} vs {r['hit_rate_nosignal']:.2f} for the no-signal model "
                        f"(placebo p {_p(r['hit_rate_p_placebo_shuffle'])})" for _, r in hit.iterrows())
            + f". For the other {len(rest)} primary-rule specifications the model's hit rate is no better than random signals get"
            + (f"; for {same} of them it equals the no-signal model's exactly, i.e. the sign of the edge is set by which side of "
               "the trailing average the long-run average sits, not by the jets signals" if same else "")
            + ".\n"
        )
    else:
        L.append("No primary-rule specification calls the direction of the surprise better than random signals do.\n")

    L.append("## 5. Definitions and method\n")
    def stale_span(covid):
        """(first month, last month, earliest window start) of the post-COVID months whose benchmark window starts before COVID."""
        g = forecasts_df[(forecasts_df["covid_variant"] == covid) & (forecasts_df["month"] > COVID_END)
                         & (forecasts_df["bench_start"] < COVID_START)]
        return (g["month"].min(), g["month"].max(), g["bench_start"].min()) if len(g) else None

    sp, sd = stale_span("primary"), stale_span("skip_covid_base")
    stale_text = ""
    if sp:
        stale_text = (f"For {n_stale_p} of the evaluated months ({sp[0]}..{sp[1]}) the benchmark window starts before COVID (as early as "
                      f"{sp[2]}), because no non-COVID months exist in between")
        stale_text += (f"; under D21 the same happens for {n_stale_d} months ({sd[0]}..{sd[1]})." if sd else ".")
    L.append(
        "- **Nowcast.** For each dev month t, at Sleeve A's decision time (after the OPSNET release for month t, before the NGCB release), "
        "an expanding-window OLS is fitted on earlier months only (at least 24 non-COVID months; each training month's own NGCB "
        "release must be strictly before month t's decision time) and predicts month t. Targets: `bacc_handle_yoy`, "
        "`slot_handle_yoy`, `strip_total_win_yoy`; signals: `excess_natl`, `longrange_excess_natl`, `lr_share_chg` "
        "(all three together, plus each target's natural single-signal pairing).\n"
        "- **Timing of the TFMSC-based signals.** *Live ADS-B*: month t's own long-range jet count, which is an assumption (a live "
        "ADS-B tracker would have it at the start of month t+1; HANDOFF Sleeve B note). "
        + ("The official TFMSC count for month t is not public by decision time in any evaluated month, so the assumption is real. "
           if facts.get("official_tfmsc_late") else "")
        + "*Conservative t-1*: month t-1's official TFMSC count, which is assumption-free but a month staler. `OPSNET only` "
        "(slot <- national excess) uses no TFMSC signal, so it needs no assumption.\n"
        "- **Trailing-12 benchmark (pre-registered).** The average of the last 12 non-COVID months in the training set (not "
        f"necessarily the last 12 calendar months). {stale_text}\n"
        "- **No-signal model.** The plain average of the same training months (an intercept-only OLS on identical rows). This is "
        "what the jets model collapses to when the signals are useless, so it is the benchmark *nested* in the model, which is what "
        "Campbell & Thompson's (2008) out-of-sample R^2 (historical-average benchmark) and the Clark & West (2007) test are built for.\n"
        "- **R^2 gain** = 1 - (sum of squared errors of the jets model) / (sum of squared errors of the no-signal model). "
        "**R^2_OS vs trailing-12** is the same ratio against the pre-registered benchmark instead.\n"
        f"- **Shuffled-signal placebo.** Keep the sample, the training windows, the benchmark and the OLS exactly as they are, but randomly "
        f"re-assign which month's jets values go with which month's gaming numbers ({n_shuffles:,} times; the three signals move together), refit "
        "and re-score. If the real signals' R^2 gain beats nearly all of these, it is not just what any signal-shaped noise gets.\n"
        f"- **Circular-shift placebo.** The same, but rotate the whole signal history against the gaming numbers by at least {MIN_SHIFT} months "
        f"({n_shifts_lo}-{n_shifts_hi} distinct shifts depending on the spec). This keeps each signal's month-to-month persistence, which "
        "the shuffle destroys, so it is the stricter test for any signal that is persistent month to month. Its smallest possible p-value is "
        f"{1 / (n_shifts_hi + 1):.3f}-{1 / (n_shifts_lo + 1):.3f} (one over the number of shifts plus one), which is where the "
        "best specifications sit.\n"
        "- **Placebo p-value** = (1 + number of placebo runs at least as good as the real one) / (1 + number of placebo runs) "
        "(Phipson & Smyth 2010). It needs no distributional assumption.\n"
        "- **Nested Clark-West p** applies the Clark & West (2007) one-sided test to jets model vs no-signal model (iid variance, and "
        f"Newey & West 1987 variance with {HAC_LAGS} lags). The normal reference is only an approximation (the test's own title says so), "
        "particularly with an expanding window and ~54 monthly points, which is why the verdicts use the placebo p-values and this column "
        "is a cross-check.\n"
        "- **Surprise regression.** surprise = actual - trailing-12 benchmark; edge = forecast - trailing-12 benchmark; OLS of surprise on edge.\n"
    )

    L.append("## 6. Why the first version's significance bar was replaced\n")
    L.append(
        "The first version counted a spec as a pass when R^2_OS > 0 and the Clark & West (2007) p-value (against the trailing-12-month "
        "mean) was below 0.10. That test is built for **nested** models: if the extra regressors are useless, the big model's forecast "
        "should collapse onto the small model's, and the test's correction term allows for the noise that estimating the useless "
        "coefficients adds. Here an OLS with useless signals collapses onto the **expanding** mean of all training months, not onto the "
        "trailing-12-month mean, so the benchmark is **not nested** in the model, and the correction term rewards the model merely "
        "for differing from the benchmark. The same applies to the surprise regression's edge, which contains the gap between the two "
        "averages. Two checks make this concrete:\n\n"
        f"- A model with **no jets signal at all** (the expanding mean) scores R^2_OS = {ns['r2_os_nosignal']:+.3f} with Clark-West "
        f"p = {_p(ns['cw_pvalue_nosignal'])} against the trailing-12 benchmark for total Strip win, so it would pass the old bar by itself.\n"
        f"- When the real signal values are shuffled across months, {100 * old_bar_live['old_bar_noise_rate'].min():.0f}%-"
        f"{100 * old_bar_live['old_bar_noise_rate'].max():.0f}% of the shuffled-signal runs still clear the old bar for the live-timing baccarat and "
        "total-win specifications (a calibrated bar would be cleared about 10% of the time). The last column below gives every row.\n"
    )
    L.append(_old_bar_table(S))
    L.append("")
    slot_p = P[P["target"] == SLOT]
    L.append(
        "So the old p-values are reported (section 7) but not used for any verdict. The placebo tests above are calibrated by "
        "construction because the fake signals go through exactly the same benchmark, windows and fitting.\n"
    )
    if len(slot_p) and (slot_p["r2_os_nosignal"] < 0).all():
        L.append(
            "For slot handle the old bar errs the other way: the plain long-run average is a poor forecast there (R^2_OS "
            f"{_rng(slot_p['r2_os_nosignal'])} against the trailing-12 mean), so the pre-registered R^2_OS ({_rng(slot_p['r2_os'])}) looks "
            f"modest while the gain over the no-signal model is {_rng(slot_p['r2_gain'])}. Section 3 shows where that gain comes from.\n"
        )

    L.append("## 7. The pre-registered numbers, as first reported\n")
    L.append(_preregistered_table(S))
    L.append("")
    L.append(
        "`r2_os`: Campbell-Thompson out-of-sample R^2 vs the trailing-12-month-mean benchmark (>0 means the model beats that benchmark "
        "on mean squared error). `cw_pvalue`: Clark & West (2007) one-sided p-value against that benchmark -- **not a valid "
        "significance test here, because the benchmark is not nested in the model (section 6)**; kept for the record. "
        "`hit_rate`: how often sign(forecast - benchmark) matches sign(actual - benchmark). `surprise_*`: OLS of (actual - benchmark) "
        "on (forecast - benchmark) with plain standard errors (section 4 has the Newey-West and placebo versions). "
        "Every column of the calibrated analysis is in `results/tables/conf_c1_summary.csv`.\n"
    )

    L.append("## 8. Limits\n")
    acf = facts.get("acf1")
    persistence = ""
    if acf:
        persistence = (
            " Month-to-month persistence (lag-1 autocorrelation, dev non-COVID months) is modest for the targets ("
            + ", ".join(f"{TARGET_LABEL[t]} {acf[t]:+.2f}" for t in TARGETS) + ") and mixed for the signals ("
            + ", ".join(f"{SPEC_LABEL[s]} {acf[s]:+.2f}" for s in ALL_SIGNALS)
            + "); the circular-shift placebo and the Newey-West errors are there for the persistent ones.")
    L.append(
        f"- n is {int(P['n'].max())} months at most (about {int((P['n_base'] + P['n_later']).max())} after COVID), so the evidence is thin "
        f"whatever the p-values say.{persistence}\n"
        f"- {len(S)} specification x timing x COVID-rule combinations are reported. They share the same targets and signals, so they are not "
        "independent tests, and no multiple-testing correction is applied. A `yes` is a screening result, not a discovery claim.\n"
        "- The live-ADS-B timing is an assumption this test cannot verify; the conservative timing is the assumption-free reading.\n"
        "- The benchmarks are simple averages. Last month's published gaming figure is public by decision time (the training windows rely on "
        "that), so a model that also uses it, or a seasonal pattern, could be a tougher baseline"
        + (" (the targets' persistence is limited, see above, but" if acf and max(acf[t] for t in TARGETS) < 0.5 else " (")
        + " that comparison was not run). Beating the plain average says the jets signals carry information, not that they "
        "beat every sensible forecaster.\n"
        "- C1 is the first link only. Whether the NGCB surprise moves casino stocks, and whether a rule can trade it after costs, are the "
        "event study (Step 1) and the sleeves; none of this changes the primary spec (D22).\n"
    )

    L.append("## 9. Column guide for `conf_c1_summary.csv`\n")
    for names, text in COLUMN_NOTES:
        L.append("- " + ", ".join(f"`{c}`" for c in names) + ": " + text)
    L.append("")
    L.append("- " + FORECAST_COLUMN_NOTE + "\n")

    L.append("## Citations\n")
    L.append(
        "- Campbell, J.Y. and Thompson, S.B. (2008). \"Predicting Excess Stock Returns Out of Sample: Can Anything Beat the Historical "
        "Average?\" *Review of Financial Studies*, 21(4), 1509-1531.\n"
        "- Clark, T.E. and West, K.D. (2007). \"Approximate normal tests for equal predictive accuracy in nested models.\" "
        "*Journal of Econometrics*, 138(1), 291-311.\n"
        "- Newey, W.K. and West, K.D. (1987). \"A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent "
        "Covariance Matrix.\" *Econometrica*, 55(3), 703-708.\n"
        "- Phipson, B. and Smyth, G.K. (2010). \"Permutation P-values Should Never Be Zero: Calculating Exact P-values When "
        "Permutations Are Randomly Drawn.\" *Statistical Applications in Genetics and Molecular Biology*, 9(1), Article 39.\n"
    )
    L.append("## Reproduce\n")
    L.append(
        "`python -m src.conf_c1_nowcast` writes this file, `results/tables/conf_c1_summary.csv` (one row per target/spec/timing/COVID rule, "
        "pre-registered and calibrated columns), `results/tables/conf_c1_forecasts.csv` (one row per evaluated month, with the no-signal "
        "forecast and the benchmark window start, for independent re-checking), `results/plots/conf_c1_<target>.png`, "
        "`results/plots/conf_c1_placebo.png`, and logs every variant to `results/runs.csv` (step='confidence', sleeve='C1'). "
        f"Placebo draws are seeded (seed {SEED}), so the numbers reproduce exactly. `python -m pytest -q tests/test_conf_c1.py` runs the unit tests.\n"
    )
    RESULTS_MD.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_MD, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L))


# =============================================================================================
# 8. MAIN
# =============================================================================================
def lag1_autocorr(series: pd.Series) -> float:
    """Correlation of a monthly series with itself one month earlier, using consecutive months only
    (a missing month, e.g. across the COVID gap, never gets paired with a distant one)."""
    pairs = pd.concat([series, series.shift(1)], axis=1).dropna()
    return float(pairs.corr().iloc[0, 1]) if len(pairs) > 2 else float("nan")


def panel_facts(panel: pd.DataFrame, forecasts_df: pd.DataFrame) -> dict:
    """Statements about the panel that the report prose is allowed to make, computed from the data."""
    months = forecasts_df["month"].unique() if len(forecasts_df) else []
    sub = panel.loc[panel.index.isin(months)]
    base = panel.index[(panel["covid_base_flag"] == 1) & (panel["covid_flag"] == 0)]
    dev_ok = panel["dev_sample"].astype(bool) & (panel["covid_flag"] == 0)   # dev, non-COVID months
    return {
        # month t's own official TFMSC count is NOT public by its decision time in every evaluated month
        "official_tfmsc_late": bool(len(sub) and (sub["tfmsc_conservative_public"] >= sub["decision_ts"]).all()),
        "base_span": (base[0], base[-1]) if len(base) else None,
        # month-to-month persistence of every target and signal (dev, non-COVID months, consecutive pairs only)
        "acf1": {c: lag1_autocorr(panel[c].where(dev_ok)) for c in TARGETS + ALL_SIGNALS},
    }


def main(log: bool = True, n_shuffles: int = N_SHUFFLES) -> None:
    panel = load_panel()
    summary_df, forecasts_df = run_all(panel, n_shuffles=n_shuffles, log=log)
    facts = panel_facts(panel, forecasts_df)

    TABLES.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(SUMMARY_CSV, index=False)
    forecasts_df.to_csv(FORECASTS_CSV, index=False)
    for target in TARGETS:
        plot_forecast_vs_actual(forecasts_df, target, PLOTS / f"conf_c1_{target}.png", summary_df, facts["base_span"])
    plot_placebo_summary(summary_df, PLACEBO_PNG)
    write_report(summary_df, forecasts_df, facts)

    print(f"Wrote {SUMMARY_CSV}, {FORECASTS_CSV}, {RESULTS_MD}, {PLACEBO_PNG} and {len(TARGETS)} forecast plots.")
    show = summary_df[summary_df["covid_variant"] == "primary"]
    print(show[["target", "spec", "tfmsc_variant", "n", "r2_os", "r2_gain", "placebo_p_shuffle", "placebo_p_shift",
                "cw_nested_p_nw3", "verdict", "surprise_verdict"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
