"""
conf_c3_permutation.py -- CONFIDENCE PACK item C3 (notes/ANALYSIS_PLAN.md "CONFIDENCE PACK",
docs/DECISIONS.md D22): permutation p-value of each PRIMARY sleeve's NET Sharpe ratio.

PREPARED AHEAD OF THE REAL RUN. This code was written and tested on synthetic data only, before
the real Step 2-4 results exist (the final wave's confidence job runs it once, after Steps 2-4).
No real P&L, signal or trade was computed while writing it, and nothing was written to results/.
It also holds the machinery that src/conf_c2_placebo.py and src/conf_c4_consistency.py reuse
(the engine "backend", the cached trade paths, the p-value formula).

PLAIN-ENGLISH OVERVIEW (read this first)
------------------------------------------------------------------------------------
A sleeve's Sharpe ratio can look good by luck. The permutation test asks: "if the sleeve's
weights (the sizes and directions the signal chose, month by month) had been handed out to the
months AT RANDOM, how often would the net Sharpe come out as high as the one we actually got?"

  1. Keep every month's return path FIXED (what the hedged basket really did in that month's
     trade window, after costs).
  2. Shuffle the signal weights across the development months, 10,000 times.
  3. Recompute the sleeve's NET Sharpe (daily returns, annualised with sqrt(252) -- the same
     number Step 3/4 report) for each shuffle.
  4. p = (1 + #{shuffles with Sharpe >= the real one}) / (10,000 + 1)   (one-sided).

A small p says: the real weights lined up with the real returns better than almost any random
hand-out, i.e. the signal carried information about WHICH months to trade. A large p says the
timing cannot be told apart from a random hand-out. With so few trades per sleeve (see
results/conf_c5_power.md) that does NOT prove there is no edge; it says the sample cannot tell.
The test measures timing only: a shuffle keeps the average weight, so what a steady lean earns from
the pair's average return is in every shuffle too (reported as null_mean, next to the average weight).

HOW THE 10,000 PERMUTATIONS STAY CHEAP AND EXACT (no engine re-runs, no cost approximation)
------------------------------------------------------------------------------------
Re-running the backtest engine for every shuffle would take hours. Instead, each trade is run
through the engine ONCE per (sign, cost-model) pair at unit weight, and its day-by-day path is
cached. Everything the engine books is a simple function of the trade's weight w:
    gross P&L          = w * U(d)                       (linear in w, sign included)
    fee + spread + borrow = |w| * F_sign(d)             (linear in |w|; which legs are short
                                                          depends on the sign, so F is cached for
                                                          +1 and -1)
    market impact      = |w|**1.5 * M_sign(d)           (cost fraction ~ sqrt(notional), times
                                                          the notional |w|)
(src/lib/costs.py: impact = k * sigma * sqrt(notional / ADV); src/lib/engine.py books it on the
entry day d0 and the exit day d1.) So a sleeve's daily net return series for ANY weight vector is
a fixed linear combination of cached paths, and its mean and variance need only the Gram matrix of
those paths (T trades -> a 4T x 4T matrix). 10,000 shuffles of 66 trades are one matrix product.
This is exact, not an approximation: tests/test_conf_c3_permutation.py re-runs the REAL engine
(real CostModel) with re-weighted trades -- dollar hedge, beta hedge, no hedge, overlapping trades,
flipped signs, sizes from 0.05 to 2 -- and the cached-path Sharpe matches to better than 1e-9. The
common shortcut of re-weighting each trade's unit-weight NET return would scale market impact
linearly in |w| instead of as |w|**1.5 and book it at the wrong size; that shortcut is NOT used (the
same test file shows it gives a different Sharpe).

WHAT IS PERMUTED (the "pool")
------------------------------------------------------------------------------------
  Sleeve A and Sleeve B_live: weights = clip(z, +/-2) are non-zero in every traded month, so the
      pool is the set of executed trades (the same months as the Step 3 net result).
  Sleeve C20: weights are +1 / -1 / 0 (z beyond +/-1, else flat). "Weights across dev months"
      includes the flat months, so the PRIMARY test permutes the +1/-1/0 vector across EVERY
      eligible dev month. That needs a return path for the months the sleeve did not trade, so
      those are priced as hypothetical unit trades (the same builder with threshold_k=0; nothing
      is ever booked for them in the sleeve's own result). A SECONDARY test permutes only among
      the executed months (direction information only). A/B report one test (the two coincide).
The test statistic is measured over the pool's session span; for A and B_live that is exactly the
sleeve's own span, so the observed value equals the Step 3 net Sharpe (checked against
results/tables/sleeves_net.csv when it exists). For C20 the pool span is a few sessions longer;
the engine-span figure is shown next to it.

SECONDARY NUMBERS (same cached paths, other questions)
------------------------------------------------------------------------------------
  * Circular-shift cross-check (p_shift, p_shift_enum): the weight vector moved around the calendar by
    6 or more months (1,000 random shifts; and each distinct shift once). It keeps the signal's
    persistence, which a plain shuffle destroys -- see CAVEATS and CALIBRATION below. Same code and seed
    as the timing shuffle of src/conf_c2_placebo.py.
  * GROSS Sharpe p-value: is there information in the weights before any cost?
  * Information-coefficient test: Pearson correlation of the weights with each trade's gross
    unit return, 10,000 permutations, p = (1 + #{|r_perm| >= |r_obs|}) / (B + 1) (two-sided),
    run through src/lib/overfit.permtest -- the C++ trainer (cpp/ml_trainer) when the binary is
    built, the Python reference otherwise. Costs play no part in this one.

CAVEATS (also printed in results/conf_c3_permutation.md)
------------------------------------------------------------------------------------
  * Exchangeability. A shuffle makes the weights exchangeable across months. The real weights
    are autocorrelated (an expanding z of year-over-year series) and so are some returns; when
    both are, a plain shuffle gives p-values that are too small. Measured on synthetic no-signal data
    (CALIBRATION below): the shuffle test falsely reports p < 0.05 in 5% / 8% / 18% of data sets at a
    month-to-month autocorrelation of 0 / 0.5 / 0.8, the circular-shift test (exact enumeration) in
    3.5% / 3.7% / 7.2%. So: report p_shift next to p_net and trust the larger of the two.
  * Three tests, not independent: A and B_live trade the same months. No multiplicity adjustment
    is applied; the Bonferroni line for three tests (0.05 / 3) is printed for reference.
  * One-sided on purpose: H1 is "the weights carry information that raises net Sharpe".

HOW TO RUN (the final wave's confidence job; about 1-3 minutes of compute)
------------------------------------------------------------------------------------
    python -m src.conf_c3_permutation              # full run: engine + real data, writes results
    python -m src.conf_c3_permutation --dry-run    # lists the plan, runs nothing
    python -m src.conf_c3_permutation --no-log     # re-render without appending to runs.csv
Outputs: results/tables/conf_c3_permutation.csv, results/conf_c3_permutation.md; one
results/runs.csv row per sleeve (step "confidence", variant "c3_permutation_<config>", no Sharpe
value logged so these rows never count as strategy trials in the deflated-Sharpe calculation).
With --source databento: results/tables/execution_databento/ and results/conf_c3_permutation_databento.md
(see out_paths), so the headline files are never overwritten.

REFERENCES (accessed 2026-10-03)
------------------------------------------------------------------------------------
  Phipson, B. & Smyth, G.K. (2010). "Permutation P-values should never be zero: calculating exact
      P-values when permutations are randomly drawn." Statistical Applications in Genetics and
      Molecular Biology 9(1), Article 39. https://doi.org/10.2202/1544-6115.1585
  North, B.V., Curtis, D. & Sham, P.C. (2002). "A note on the calculation of empirical P values
      from Monte Carlo procedures." American Journal of Human Genetics 71(2), 439-441.
      https://doi.org/10.1086/341527      (both: the (1 + count) / (B + 1) formula)
  Sharpe, W.F. (1994). "The Sharpe Ratio." Journal of Portfolio Management 21(1), 49-58.
      https://doi.org/10.3905/jpm.1994.409501      (the statistic; sqrt(252) is the project's
      src/lib/metrics.summarize convention)
"""
from __future__ import annotations

import argparse
import contextlib
import math
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from src.config import DEV_END, RESULTS, TABLES

# ---------------------------------------------------------------- settings (pre-registered)
N_PERM = 10_000                         # ANALYSIS_PLAN C3: 10,000 permutations
SEED = 42                               # fixed; the project uses 42 elsewhere (half-spread sample)
PERIODS = 252                           # Sharpe annualisation, same as src/lib/metrics.summarize
BASE_NOTIONAL = 1_000_000.0             # D6: $1M per side at weight 1 (Sharpe is scale-free)
PRIMARY_SLEEVES = ("A", "B_live", "C20")
TIE_TOL = 1e-10                         # a permuted Sharpe within this of the real one counts as a tie (>=)
CHUNK = 2_000                           # permutations per matrix product (keeps memory small)
BLAS_THREADS = 2                        # cap for numpy's BLAS thread pool (see limit_threads)
N_SHIFTS = 1000                         # ANALYSIS_PLAN C2(c): 1,000 random circular shifts ...
MIN_SHIFT = 6                           # ... of at least 6 months
DEV_END_TS = pd.Timestamp(DEV_END)      # D20: the whole trade window must end on/before this date

OUT_CSV = TABLES / "conf_c3_permutation.csv"
OUT_MD = RESULTS / "conf_c3_permutation.md"
SLEEVES_NET_CSV = TABLES / "sleeves_net.csv"
SOURCE_LABEL = {"free": "free daily opens (the headline run)",
                "databento": "Databento minute fills (execution-realism check, not the headline run)"}

# How often does the plain shuffle test cry wolf when there is nothing to find? Measured on SYNTHETIC data only (no
# real data involved) with `python -m src.conf_c2_placebo --calibrate`: 66 trades over 1,000 sessions, trade returns
# and weights independent AR(1) series, 800 replicates per row, 199 draws per test. Each row is the share of
# no-signal data sets with p <= 0.05, nominal 0.05:
#   (month-to-month autocorrelation rho, plain shuffle test, circular-shift test with Monte Carlo draws,
#    circular-shift test with exact enumeration)
CALIBRATION = ((0.0, 0.051, 0.058, 0.035), (0.5, 0.083, 0.068, 0.037), (0.8, 0.180, 0.091, 0.072))


# =================================================================================================
# 1. Small statistics helpers (pure numpy; unit-tested against pandas / hand calculations)
# =================================================================================================
def mc_pvalue(null_stats, observed: float, tol: float = TIE_TOL) -> float:
    """One-sided Monte Carlo / permutation p-value WITH the +1 correction:

            p = (1 + #{null >= observed}) / (B + 1)

    B = len(null_stats). The "+1" counts the real data as one of the possible assignments, so p can
    never be 0 and is never anti-conservative (North, Curtis & Sham 2002; Phipson & Smyth 2010).
    A draw within `tol` of the observed value counts as a tie (>=) -- ties go against the signal.
    A NaN draw is never >= anything (it still counts in B)."""
    null = np.asarray(null_stats, dtype=float)
    if not np.isfinite(observed):
        return float("nan")
    slack = tol * max(1.0, abs(float(observed)))
    n_ge = int(np.count_nonzero(null >= observed - slack))
    return (1.0 + n_ge) / (null.size + 1.0)


def sharpe_ratio(r, periods: int = PERIODS) -> float:
    """Annualised Sharpe of a daily return series: mean / std(ddof=1) * sqrt(periods); NaN if the
    series is constant. Same definition as src/lib/metrics.summarize (zero risk-free rate)."""
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]
    if r.size < 2:
        return float("nan")
    sd = r.std(ddof=1)
    if not sd > 1e-12 * float(np.abs(r).max()):
        return float("nan")
    return float(r.mean() / sd * math.sqrt(periods))


def sharpe_from_moments(s1, s2, n: int, periods: int = PERIODS) -> np.ndarray:
    """Sharpe from running sums: s1 = sum(r), s2 = sum(r^2) over n days (vectorised over many
    series). NaN where the variance is zero up to float noise."""
    s1 = np.asarray(s1, dtype=float)
    s2 = np.asarray(s2, dtype=float)
    out = np.full(s1.shape, np.nan)
    if n < 2:
        return out
    mean = s1 / n
    var = (s2 - n * mean * mean) / (n - 1)
    ok = var > 1e-12 * (s2 / n)
    out[ok] = mean[ok] / np.sqrt(var[ok]) * math.sqrt(periods)
    return out


def t_stat(x) -> float:
    """One-sample t statistic of the mean, mean / (sd / sqrt(n)), ddof=1; NaN if n < 2 or the
    values are constant. Same rule as src/lib/metrics.summarize's trade_t_stat."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return float("nan")
    sd = x.std(ddof=1)
    if not sd > 1e-12 * float(np.abs(x).max()):
        return float("nan")
    return float(x.mean() / (sd / math.sqrt(x.size)))


def permute_weights(w, n: int, rng: np.random.Generator, mask=None) -> np.ndarray:
    """n random re-assignments of the weight vector `w` to its months: an (n, T) matrix, each row a
    fresh random permutation of `w`. If `mask` (boolean, length T) is given, only the masked
    positions are shuffled among themselves; every other position keeps its value (used for the
    'executed months only' variant of Sleeve C20)."""
    w = np.asarray(w, dtype=float)
    out = np.tile(w, (n, 1))
    idx = np.arange(w.size) if mask is None else np.flatnonzero(np.asarray(mask, dtype=bool))
    if idx.size > 1:
        out[:, idx] = rng.permuted(np.tile(w[idx], (n, 1)), axis=1)
    return out


def limit_threads(n: int = BLAS_THREADS):
    """Context manager that caps numpy's BLAS / OpenMP thread pools (default 2 threads). The matrix products
    in this pack are small (a few hundred columns), and with the default one-thread-per-core pool they spend
    their time spinning against each other and against whatever else is running: in a test, a 12-thread
    OpenBLAS pool kept 4-5 cores busy for a job that needs a fraction of one core. threadpoolctl comes with
    scikit-learn; without it this does nothing."""
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return contextlib.nullcontext()
    return threadpool_limits(limits=n)


def md_cell(v, nd: int = 3) -> str:
    """One markdown table cell: whole numbers as integers, floats rounded, NaN / None / NA blank, bool yes/no."""
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return "" if math.isnan(v) else f"{float(v):.{nd}f}"
    try:
        if pd.isna(v):
            return ""
    except (TypeError, ValueError):
        pass
    return str(v)


def count_range(counts) -> str:
    """'33-72' for a set of trade counts, '60' if they are all equal, 'few' if there are none."""
    n = sorted(int(c) for c in counts if pd.notna(c))
    return "few" if not n else (str(n[0]) if n[0] == n[-1] else f"{n[0]}-{n[-1]}")


def out_paths(source: str = "free") -> dict:
    """Where C2, C3 and C4 write for a price source, and the Step 3 table the run is checked against. Same rule as
    src/step4_final.out_dirs: the free run is the headline; the Databento run gets its own folder and report name."""
    if source == "free":
        return {"tables": TABLES, "suffix": "", "sleeves_net": SLEEVES_NET_CSV, "folder": "results/tables"}
    tables = TABLES / f"execution_{source}"
    return {"tables": tables, "suffix": f"_{source}", "sleeves_net": tables / SLEEVES_NET_CSV.name,
            "folder": f"results/tables/{tables.name}"}


def md_table(rows: list, columns: list, nd: int = 3) -> str:
    """Tiny markdown table from a list of dicts (no extra dependency)."""
    if not rows:
        return "(none)"
    head = "| " + " | ".join(columns) + " |"
    sep = "|" + "|".join(["---"] * len(columns)) + "|"
    body = ["| " + " | ".join(md_cell(r.get(c), nd) for c in columns) + " |" for r in rows]
    return "\n".join([head, sep, *body])


# =================================================================================================
# 2. The backend: everything the cache builder needs from the rest of the project (injectable)
# =================================================================================================
@dataclass
class Backend:
    """Bundle of the project pieces this pack uses. The real ones come from default_backend();
    the tests hand in synthetic stand-ins, so nothing here needs the real data to be tested.

    configs      {name: Step 2 config dict} (keys used: name, sleeve, build, build_kwargs, hedge, hedge_mode)
    md           dev-sample model data (data/model_data.csv, signal months <= 2024-12)
    build_trades (cfg, md) -> list of engine Trade   (src.step2_sleeves.build_trades)
    build_legs   (cfg) -> engine LegSpec             (src.step2_sleeves.build_legs)
    run_trades   the engine's run_trades(trades, legs, prices, costs, base_notional=, sample=)
    prices       a PriceStore (or stand-in)
    cost_model   the Step 3 primary cost model (src.step3_costs.default_cost_model())
    trading_days calendar.trading_days(start, end) -> DatetimeIndex of NYSE sessions
    cost_model_noimpact   same model with impact_k = 0 (derived automatically if left out)
    """
    configs: dict
    md: pd.DataFrame
    build_trades: Callable
    build_legs: Callable
    run_trades: Callable
    prices: object
    cost_model: object
    trading_days: Callable
    cost_model_noimpact: object = None
    base_notional: float = BASE_NOTIONAL

    def __post_init__(self):
        if self.cost_model_noimpact is None:
            self.cost_model_noimpact = replace(self.cost_model, impact_k=0.0)

    def pool_trades(self, name: str) -> list:
        """Trades whose return paths feed the permutation pool for config `name`.
        Threshold sleeve C: every eligible month (threshold_k = 0 gives a +/-1 trade for any month
        with a z-score); other sleeves: the config's own trades."""
        cfg = self.configs[name]
        if cfg.get("sleeve") == "C":
            kwargs = dict(cfg.get("build_kwargs", {}))
            kwargs["params"] = {**kwargs.get("params", {}), "threshold_k": 0.0}
            return self.build_trades({**cfg, "build_kwargs": kwargs}, self.md)
        return self.build_trades(cfg, self.md)


def default_backend(source: str = "free") -> Backend:
    """The real thing: Step 2's configs/builders, the real engine and price store, Step 3's primary
    cost model. Imported lazily so that importing this module never touches the other jobs' files.

    source "free" (default, D45 headline): free daily Yahoo prices, every order fills at the next session's
        open (src.step4_execution.make_price_source), so the observed Sharpe equals the headline
        results/tables/sleeves_net.csv. "databento": the licensed 1-minute fills (execution realism)."""
    from src import step2_sleeves, step3_costs, step4_execution
    from src.config import CORE, HEDGE_PRIMARY, HEDGE_ROBUST
    from src.lib import calendar as calendar_lib
    from src.lib.engine import run_trades
    from src.lib.prices import PriceStore
    from src.lib.sleeves import load_model_data

    # These four names are the interface this pack was written against (Step 2 / Step 3 as of 2026-10-03).
    # If the final wave renamed one, say so plainly instead of failing later with an AttributeError.
    for module, names in ((step2_sleeves, ("CONFIGS", "build_trades", "build_legs")), (step3_costs, ("default_cost_model",))):
        missing = [n for n in names if not hasattr(module, n)]
        if missing:
            raise RuntimeError(f"{module.__name__} no longer has {missing}; update default_backend() in "
                               "src/conf_c3_permutation.py (or pass your own Backend) before running the confidence pack")

    return Backend(configs={c["name"]: c for c in step2_sleeves.CONFIGS},
                   md=load_model_data(),
                   build_trades=step2_sleeves.build_trades,
                   build_legs=step2_sleeves.build_legs,
                   run_trades=run_trades,
                   prices=(step4_execution.make_price_source(
                       "free", tickers=sorted(set(CORE) | set(HEDGE_PRIMARY) | set(HEDGE_ROBUST)), last_date=DEV_END)
                       if source == "free" else PriceStore()),
                   cost_model=step3_costs.default_cost_model(),
                   trading_days=calendar_lib.trading_days)


# =================================================================================================
# 3. PathCache: cached unit paths of every trade in a pool + fast Sharpe for ANY weight vector
# =================================================================================================
@dataclass(eq=False, repr=False)
class PathCache:
    """Day-by-day paths of T trades over N sessions, cached from the engine, so the net daily
    return series for any weight vector w (length T) is

        r(d) = sum_i [ w_i^+ * A_i(d) + w_i^- * B_i(d) + (w_i^+)^1.5 * C_i(d) + (w_i^-)^1.5 * D_i(d) ]

    with w^+ = max(w, 0) and w^- = max(-w, 0). A_i = gross + fixed costs of trade i at weight +1,
    B_i = same at weight -1, C_i / D_i = the market-impact path at +1 / -1 (all as fractions of the
    base notional). `gross` is the gross path at +1 (at -1 it is exactly minus that).
    All arrays are (T, N); `obs_weights` are the signal weights actually used (0 = month not traded).
    """
    label: str
    months: list                      # T signal months "YYYY-MM", chronological
    obs_weights: np.ndarray           # (T,)
    days: pd.DatetimeIndex            # N sessions (first entry .. last exit of the pool)
    gross: np.ndarray                 # U: gross path at +1
    net_pos: np.ndarray               # A: gross + fixed costs at +1
    net_neg: np.ndarray               # B: -gross + fixed costs at -1
    imp_pos: np.ndarray               # C: impact path at +1
    imp_neg: np.ndarray               # D: impact path at -1
    n_engine_calls: int = 0
    dropped: list = field(default_factory=list)     # [(month, reason)] pool trades the engine skipped
    meta: dict = field(default_factory=dict)        # free-form: engine_sharpe, recon check, ...

    def __post_init__(self):
        shapes = {a.shape for a in (self.gross, self.net_pos, self.net_neg, self.imp_pos, self.imp_neg)}
        if len(shapes) != 1:
            raise ValueError(f"PathCache: path arrays have different shapes: {shapes}")
        T, N = self.gross.shape
        if len(self.months) != T or len(self.obs_weights) != T or len(self.days) != N:
            raise ValueError("PathCache: months / weights / days do not match the path arrays")
        self.obs_weights = np.asarray(self.obs_weights, dtype=float)
        # Gram matrices: all a Sharpe needs. Built once.
        phi = np.vstack([self.net_pos, self.net_neg, self.imp_pos, self.imp_neg])    # (4T, N)
        self._phi = phi
        self._gram = phi @ phi.T
        self._sum = phi.sum(axis=1)
        self._gram_gross = self.gross @ self.gross.T
        self._sum_gross = self.gross.sum(axis=1)

    def __repr__(self) -> str:
        return f"PathCache({self.label!r}, {self.n_trades} trades, {self.n_days} sessions)"

    @property
    def n_trades(self) -> int:
        return self.gross.shape[0]

    @property
    def n_days(self) -> int:
        return self.gross.shape[1]

    @staticmethod
    def _theta(W: np.ndarray) -> np.ndarray:
        """(B, T) weights -> (B, 4T) coefficients of the four path families."""
        wp = np.maximum(W, 0.0)
        wm = np.maximum(-W, 0.0)
        return np.hstack([wp, wm, wp ** 1.5, wm ** 1.5])

    def sharpe(self, W, net: bool = True, chunk: int = CHUNK) -> np.ndarray:
        """Annualised Sharpe of the sleeve's daily series for each row of W ((B, T) or (T,)).
        net=False drops all costs (gross Sharpe)."""
        W = np.atleast_2d(np.asarray(W, dtype=float))
        if W.shape[1] != self.n_trades:
            raise ValueError(f"weights have {W.shape[1]} columns, cache has {self.n_trades} trades")
        out = np.empty(W.shape[0])
        for a in range(0, W.shape[0], chunk):
            block = W[a:a + chunk]
            if net:
                th = self._theta(block)
                s1 = th @ self._sum
                s2 = np.einsum("ij,ij->i", th @ self._gram, th)
            else:
                s1 = block @ self._sum_gross
                s2 = np.einsum("ij,ij->i", block @ self._gram_gross, block)
            out[a:a + chunk] = sharpe_from_moments(s1, s2, self.n_days)
        return out

    def daily_returns(self, w, net: bool = True) -> np.ndarray:
        """The (N,) daily return series for ONE weight vector (fraction of base notional per day)."""
        w = np.asarray(w, dtype=float)
        if net:
            return self._theta(w[None, :])[0] @ self._phi
        return w @ self.gross

    def trade_pnl(self, W, net: bool = True) -> np.ndarray:
        """(B, T) total P&L of each trade (fraction of base notional) for each row of W."""
        W = np.atleast_2d(np.asarray(W, dtype=float))
        if not net:
            return W * self.gross.sum(axis=1)[None, :]
        wp = np.maximum(W, 0.0)
        wm = np.maximum(-W, 0.0)
        return (wp * self.net_pos.sum(axis=1) + wm * self.net_neg.sum(axis=1)
                + wp ** 1.5 * self.imp_pos.sum(axis=1) + wm ** 1.5 * self.imp_neg.sum(axis=1))

    @property
    def trade_gross_totals(self) -> np.ndarray:
        """(T,) each trade's gross return path summed over its days at weight +1 (long basket / short hedge)."""
        return self.gross.sum(axis=1)


def _unit_run(trade, sign: int, legs, backend: Backend):
    """Run ONE trade alone at weight +1 or -1 under the full cost model and the no-impact model.
    Returns None if the engine skipped it, else (gross, fixed_cost, impact_cost, skipped_reason)
    as pandas Series of daily returns (fractions of base notional; costs are <= 0)."""
    t1 = replace(trade, weight=float(sign))
    full = backend.run_trades([t1], legs, backend.prices, backend.cost_model,
                              base_notional=backend.base_notional, sample="dev")
    noimp = backend.run_trades([t1], legs, backend.prices, backend.cost_model_noimpact,
                               base_notional=backend.base_notional, sample="dev")
    reasons = [str(df.trades["skipped_reason"].iloc[0]) if len(df.trades) else "no_row" for df in (full, noimp)]
    if any(r != "" for r in reasons):
        return None, next(r for r in reasons if r != "")
    gross = full.daily["gross_ret"].astype(float)
    cost_full = (full.daily["net_ret"] - full.daily["gross_ret"]).astype(float)
    cost_fix = (noimp.daily["net_ret"] - noimp.daily["gross_ret"]).astype(float)
    if not np.allclose(noimp.daily["gross_ret"].to_numpy(), gross.to_numpy(), atol=1e-14, rtol=0):
        raise RuntimeError("gross P&L differs between cost models -- the engine is not cost-neutral")
    return (gross, cost_fix, cost_full - cost_fix), ""


def build_path_cache(pool_trades: list, legs, backend: Backend, obs_weights: dict, label: str = "") -> PathCache:
    """Run every pool trade alone (4 engine calls each: +1/-1 x full/no-impact cost model), cache its
    paths on a common session axis, and return the PathCache.

    obs_weights {signal_month: weight actually used by the sleeve} -- months absent get weight 0.
    A pool trade the engine skips is dropped (reason recorded in cache.dropped); a trade skipped at
    one sign but not the other is a bug and raises. All trades must lie inside the dev sample."""
    months_seen = [t.signal_month for t in pool_trades]
    if len(set(months_seen)) != len(months_seen):
        raise ValueError("pool trades contain a duplicate signal month")
    kept, dropped, calls = [], [], 0
    for tr in sorted(pool_trades, key=lambda t: t.signal_month):
        plus, why_p = _unit_run(tr, +1, legs, backend)
        minus, why_m = _unit_run(tr, -1, legs, backend)
        calls += 4
        if (plus is None) != (minus is None):
            raise RuntimeError(f"trade {tr.signal_month}: skipped at one sign only ({why_p or why_m}) -- unexpected")
        if plus is None:
            dropped.append((tr.signal_month, why_p))
            continue
        gross_m = minus[0]
        if not np.allclose(gross_m.reindex(plus[0].index).to_numpy(), -plus[0].to_numpy(), atol=1e-12, rtol=0):
            raise RuntimeError(f"trade {tr.signal_month}: gross P&L is not linear in the weight sign")
        kept.append((tr.signal_month, plus, minus))
    if not kept:
        raise RuntimeError("no pool trade could be run by the engine")

    first = min(s[1][0].index.min() for s in kept)
    last = max(s[1][0].index.max() for s in kept)
    if pd.Timestamp(last) > DEV_END_TS:
        raise RuntimeError(f"D20 violated: a pool trade ends {pd.Timestamp(last).date()} > {DEV_END}")
    days = backend.trading_days(first, last)
    T, N = len(kept), len(days)
    U, A, B, C, D = (np.zeros((T, N)) for _ in range(5))

    def on_axis(series: pd.Series) -> np.ndarray:
        if not series.index.isin(days).all():
            raise RuntimeError("a trade path has a session outside the pool's session axis")
        return series.reindex(days, fill_value=0.0).to_numpy(dtype=float)

    months = []
    for i, (month, plus, minus) in enumerate(kept):
        months.append(month)
        (g_p, fix_p, imp_p), (g_m, fix_m, imp_m) = plus, minus
        U[i] = on_axis(g_p)
        A[i] = U[i] + on_axis(fix_p)
        B[i] = on_axis(g_m) + on_axis(fix_m)
        C[i] = on_axis(imp_p)
        D[i] = on_axis(imp_m)
    w = np.array([float(obs_weights.get(m, 0.0)) for m in months])
    return PathCache(label=label, months=months, obs_weights=w, days=days, gross=U, net_pos=A, net_neg=B,
                     imp_pos=C, imp_neg=D, n_engine_calls=calls, dropped=dropped)


def cache_for_trades(backend: Backend, label: str, real_trades: list, legs, pool_trades: Optional[list] = None,
                     sleeve: str = "") -> PathCache:
    """Joint engine run of `real_trades` (the sleeve's real result), then the PathCache of its pool.
    The pool is the executed trades, except for the threshold sleeve 'C' where `pool_trades` should hold
    every eligible month. Checks that the cached paths re-create the engine's own daily net series at
    the real weights (cache.meta['recon_max_abs_diff']) and raises if they do not."""
    joint = backend.run_trades(real_trades, legs, backend.prices, backend.cost_model,
                               base_notional=backend.base_notional, sample="dev")
    executed = joint.trades[joint.trades["skipped_reason"] == ""]
    if executed.empty:
        raise RuntimeError(f"{label}: the engine executed no trade")
    obs = {str(m): float(w) for m, w in zip(executed["signal_month"], executed["weight"])}

    pool = list(real_trades if pool_trades is None else pool_trades)
    if sleeve != "C":
        pool = [t for t in pool if t.signal_month in obs]          # A / B: exactly the executed trades
    cache = build_path_cache(pool, legs, backend, obs, label=label)
    cache.n_engine_calls += 1

    missing = sorted(set(obs) - set(cache.months))
    if missing:
        raise RuntimeError(f"{label}: executed months missing from the pool: {missing[:5]}")
    # for the threshold sleeve the hypothetical pool trade must point the same way as the real one
    pool_sign = {t.signal_month: np.sign(t.weight) for t in pool}
    bad = [m for m, w in obs.items() if pool_sign.get(m, np.sign(w)) != np.sign(w)]
    if bad:
        raise RuntimeError(f"{label}: pool trade direction differs from the real trade in {bad[:5]}")

    # integrity check: the cached paths must re-create the engine's own net series
    rebuilt = pd.Series(cache.daily_returns(cache.obs_weights), index=cache.days)
    engine_net = joint.daily["net_ret"].astype(float)
    inside = float((rebuilt.reindex(engine_net.index) - engine_net).abs().max())
    outside = rebuilt.drop(engine_net.index, errors="ignore")
    diff = max(inside, float(outside.abs().max()) if len(outside) else 0.0)
    if not diff < 1e-9:
        raise RuntimeError(f"{label}: cached paths do not reproduce the engine's net series (max diff {diff:.3e})")
    cache.meta.update(
        config=label, sleeve=sleeve, n_executed=len(executed), n_pool=cache.n_trades,
        engine_sharpe=sharpe_ratio(engine_net.to_numpy()), engine_days=len(engine_net),
        recon_max_abs_diff=diff, engine_trades=executed.reset_index(drop=True), engine_daily=joint.daily)
    return cache


def build_cache_for_config(backend: Backend, name: str) -> PathCache:
    """Cache for one Step 2 config (its own trades, legs and permutation pool)."""
    cfg = backend.configs[name]
    return cache_for_trades(backend, name, backend.build_trades(cfg, backend.md), backend.build_legs(cfg),
                            pool_trades=backend.pool_trades(name), sleeve=cfg.get("sleeve", ""))


# =================================================================================================
# 4. The permutation test
# =================================================================================================
def null_summary(null: np.ndarray) -> dict:
    """Mean, sd and quantiles of the finite part of a null distribution (and how many were NaN)."""
    x = np.asarray(null, dtype=float)
    good = x[np.isfinite(x)]
    if good.size < 2:
        return {k: float("nan") for k in ("null_mean", "null_sd", "null_p05", "null_p50", "null_p95", "null_p99")} | {
            "n_nan": int(x.size - good.size)}
    q = np.quantile(good, [0.05, 0.5, 0.95, 0.99])
    return {"null_mean": float(good.mean()), "null_sd": float(good.std(ddof=1)), "null_p05": float(q[0]),
            "null_p50": float(q[1]), "null_p95": float(q[2]), "null_p99": float(q[3]),
            "n_nan": int(x.size - good.size)}


def permutation_test(cache: PathCache, n_perm: int = N_PERM, seed: int = SEED, domain: str = "all",
                     net: bool = True) -> dict:
    """Permute the cache's weights across its months n_perm times (returns fixed) and compare the
    real Sharpe with the shuffled ones. domain 'all' = every pool month; 'executed' = only the months
    that carry a non-zero weight (zeros stay where they are). Returns observed, null array, p-value."""
    if domain not in ("all", "executed"):
        raise ValueError("domain must be 'all' or 'executed'")
    w = cache.obs_weights
    mask = None if domain == "all" else (w != 0)
    rng = np.random.default_rng(seed)
    observed = float(cache.sharpe(w, net=net)[0])
    null = np.empty(n_perm)
    for a in range(0, n_perm, CHUNK):
        n = min(CHUNK, n_perm - a)
        null[a:a + n] = cache.sharpe(permute_weights(w, n, rng, mask), net=net)
    return {"observed": observed, "null": null, "p_value": mc_pvalue(null, observed), "n_perm": n_perm,
            "domain": domain, "net": net, **null_summary(null)}


# =================================================================================================
# 4b. Circular shifts (used by C2's timing shuffle and reported next to the shuffle p-value here)
# =================================================================================================
def allowed_shifts(n_months: int, min_shift: int = MIN_SHIFT) -> np.ndarray:
    """The distinct circular shifts k with min_shift <= k <= n_months - min_shift (T - 2*min + 1 of them)."""
    if n_months < 2 * min_shift + 1:
        raise ValueError(f"{n_months} months is too few for circular shifts of at least {min_shift} "
                         f"(need >= {2 * min_shift + 1})")
    return np.arange(min_shift, n_months - min_shift + 1)


def shift_weights(w, shifts) -> np.ndarray:
    """(len(shifts), T) matrix whose row b is the weight vector moved around the circle by shifts[b]
    months: month i receives the weight of month (i + k) mod T (np.roll(w, -k))."""
    w = np.asarray(w, dtype=float)
    k = np.asarray(shifts, dtype=int)
    idx = (np.arange(w.size)[None, :] + k[:, None]) % w.size
    return w[idx]


def shift_test(cache: PathCache, weights=None, n_draws: int = N_SHIFTS, min_shift: int = MIN_SHIFT,
               seed: int = SEED) -> dict:
    """Net Sharpe of `weights` (default: the cache's real weights) against `n_draws` random circular
    shifts of them, return paths unchanged. Reports the pre-registered Monte Carlo p-value (1,000 draws,
    +1 correction), the exact-enumeration p-value over the distinct shifts, and p_decision = their max."""
    w = cache.obs_weights if weights is None else np.asarray(weights, dtype=float)
    ks = allowed_shifts(cache.n_trades, min_shift)
    rng = np.random.default_rng(seed)
    draws = rng.choice(ks, size=n_draws, replace=True)
    observed = float(cache.sharpe(w)[0])
    null = cache.sharpe(shift_weights(w, draws))
    each_once = cache.sharpe(shift_weights(w, ks))
    p_mc, p_enum = mc_pvalue(null, observed), mc_pvalue(each_once, observed)
    return {"observed": observed, "null": null, "shifts": draws, "p_shift": p_mc, "p_shift_enum": p_enum,
            "p_decision": max(p_mc, p_enum) if np.isfinite(p_mc) and np.isfinite(p_enum) else float("nan"),
            "n_distinct": int(ks.size), "n_draws": int(n_draws), "min_shift": int(min_shift), "seed": int(seed),
            **null_summary(null)}


def ic_permtest(x, y, reps: int = N_PERM, seed: int = SEED, backend: str = "auto") -> dict:
    """Pearson correlation of x (weights) with y (gross unit return of each trade) and its two-sided
    permutation p-value, via src/lib/overfit.permtest (C++ binary if built, Python reference
    otherwise). Imported lazily; any failure is reported, never raised."""
    try:
        from src.lib.overfit import permtest
        res = permtest(x, y, reps=reps, seed=seed, backend=backend)
        return {"ic_r": float(res.r_obs), "ic_p": float(res.p_value), "ic_backend": res.backend, "ic_error": ""}
    except Exception as exc:                       # noqa: BLE001 -- a diagnostic must never stop the run
        return {"ic_r": float("nan"), "ic_p": float("nan"), "ic_backend": "", "ic_error": f"{type(exc).__name__}: {exc}"}


def step3_crosscheck(config: str, sharpe: float, n_trades: int, path: Optional[Path] = None,
                     tol: float = 1e-6) -> dict:
    """Compare the engine-span net Sharpe / trade count used here with Step 3's results/tables/
    sleeves_net.csv row (config, cost_variant == 'net'). Says 'not checked' if the file or row is
    missing -- never fails the run."""
    path = Path(path) if path is not None else SLEEVES_NET_CSV
    if not path.exists():
        return {"status": "not checked (sleeves_net.csv not found)", "step3_sharpe": float("nan")}
    df = pd.read_csv(path)
    if not {"config", "cost_variant", "sharpe", "n_trades"} <= set(df.columns):
        return {"status": "not checked (unexpected sleeves_net.csv columns)", "step3_sharpe": float("nan")}
    row = df[(df["config"] == config) & (df["cost_variant"] == "net")]
    if row.empty:
        return {"status": f"not checked (no net row for {config})", "step3_sharpe": float("nan")}
    s3, n3 = float(row["sharpe"].iloc[0]), int(row["n_trades"].iloc[0])
    same = abs(s3 - sharpe) <= tol * max(1.0, abs(s3)) and n3 == int(n_trades)
    return {"status": "match" if same else f"MISMATCH (step3 sharpe {s3:.6f}, n {n3})", "step3_sharpe": s3}


# =================================================================================================
# 5. Running C3 for the primary sleeves
# =================================================================================================
def run_c3(backend: Backend, sleeves=PRIMARY_SLEEVES, n_perm: int = N_PERM, seed: int = SEED,
           sleeves_net_path: Optional[Path] = None, say: Callable = print) -> pd.DataFrame:
    """One row per (sleeve, permutation domain). Sleeve C20 gets a second row (executed months only)."""
    rows = []
    for k, name in enumerate(sleeves):
        t0 = time.time()
        cache = build_cache_for_config(backend, name)
        t_cache = time.time() - t0
        domains = ["all"] + (["executed"] if int(np.count_nonzero(cache.obs_weights)) < cache.n_trades else [])
        check = step3_crosscheck(name, cache.meta["engine_sharpe"], cache.meta["n_executed"], sleeves_net_path)
        ic = ic_permtest(cache.obs_weights, cache.trade_gross_totals, reps=n_perm, seed=seed)
        first_row = len(rows)
        # cross-check that keeps the signal's persistence (same call and seed as C2's timing shuffle)
        shift = (shift_test(cache, None, N_SHIFTS, MIN_SHIFT, seed * 1000 + k)
                 if cache.n_trades >= 2 * MIN_SHIFT + 1 else None)
        for domain in domains:
            net = permutation_test(cache, n_perm, seed=seed * 1000 + k, domain=domain, net=True)
            gross = permutation_test(cache, n_perm, seed=seed * 1000 + k, domain=domain, net=False)
            on_shift = shift if (shift is not None and domain == "all") else None
            rows.append({
                "config": name, "sleeve": cache.meta["sleeve"], "domain": domain,
                "primary_test": domain == "all",
                "n_executed": cache.meta["n_executed"], "n_pool": cache.n_trades,
                "n_pool_dropped": len(cache.dropped), "pool_days": cache.n_days,
                "engine_days": cache.meta["engine_days"],
                "sharpe_engine": cache.meta["engine_sharpe"], "sharpe_net": net["observed"],
                "mean_weight": float(cache.obs_weights.mean()),        # over the pool; every shuffle keeps it
                "n_perm": n_perm, "seed": seed * 1000 + k,
                "null_mean": net["null_mean"], "null_sd": net["null_sd"], "null_p05": net["null_p05"],
                "null_p50": net["null_p50"], "null_p95": net["null_p95"], "null_p99": net["null_p99"],
                "p_net": net["p_value"], "sharpe_gross": gross["observed"], "p_gross": gross["p_value"],
                "p_shift": on_shift["p_shift"] if on_shift else float("nan"),
                "p_shift_enum": on_shift["p_shift_enum"] if on_shift else float("nan"),
                "p_shift_decision": on_shift["p_decision"] if on_shift else float("nan"),
                **{kk: ic[kk] for kk in ("ic_r", "ic_p", "ic_backend", "ic_error")},
                "recon_max_abs_diff": cache.meta["recon_max_abs_diff"], "step3_check": check["status"],
                "step3_sharpe": check["step3_sharpe"], "n_engine_calls": cache.n_engine_calls,
                "seconds_cache": t_cache,
            })
        say(f"  {name}: {cache.meta['n_executed']} trades, pool {cache.n_trades}, net Sharpe {rows[first_row]['sharpe_net']:.3f}, "
            f"p = {rows[first_row]['p_net']:.4f} ({cache.n_engine_calls} engine calls, {t_cache:.1f} s)")
    return pd.DataFrame(rows)


# =================================================================================================
# 6. Report
# =================================================================================================
def calibration_sentence(which: str = "shuffle") -> str:
    """One markdown sentence quoting CALIBRATION for the plain shuffle test (which="shuffle") or the circular-shift
    tests (which="shift"), or '' if it has not been measured."""
    if not CALIBRATION:
        return ""

    def pct(col: int) -> str:
        return " / ".join(f"{100 * row[col]:.0f}%" for row in CALIBRATION)

    head = (" In a synthetic check (66 trades; weights and returns independent AR(1) series; reproduce with "
            "`python -m src.conf_c2_placebo --calibrate`), at a month-to-month autocorrelation of "
            + " / ".join(f"{row[0]:g}" for row in CALIBRATION))
    if which == "shift":
        return (head + f" the circular-shift test gave p < 0.05 in {pct(2)} of data sets with NOTHING to find with Monte Carlo "
                f"draws and in {pct(3)} with exact enumeration (nominal 5%).")
    return (head + f" the plain shuffle test gave p < 0.05 in {pct(1)} of data sets with NOTHING to find (nominal 5%), the "
            f"circular-shift test with exact enumeration in {pct(3)}. If the real signal is persistent, weigh the shift "
            "p-values in results/conf_c2_placebo.md above these.")


def _p(v) -> str:
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.4f}"


def _pct(v) -> str:
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{100.0 * v:.2f}%"


def write_markdown(table: pd.DataFrame, path: Path, seconds: float = float("nan"), source: str = "free") -> Path:
    """results/conf_c3_permutation.md -- plain-English write-up built from the table."""
    net_csv = out_paths(source)["folder"] + "/" + SLEEVES_NET_CSV.name
    prim = table[table["primary_test"]].to_dict("records")
    sec = table[~table["primary_test"]].to_dict("records")
    n_perm = int(table["n_perm"].iloc[0]) if len(table) else N_PERM
    sig = [r["config"] for r in prim if r["p_net"] < 0.05]
    L = ["# C3 -- permutation p-value of each primary sleeve's NET Sharpe (confidence pack)", "",
         "Development sample only (every trade window ends on or before " + DEV_END + "; D20). Pre-registered in "
         "notes/ANALYSIS_PLAN.md (CONFIDENCE PACK, C3) before any backtest P&L existed; reported whatever the outcome. "
         "None of this can change the primary spec.", "",
         f"Price source: {SOURCE_LABEL[source]}.", "",
         "## Bottom line", ""]
    for r in prim:
        lean = "" if pd.isna(r.get("mean_weight")) else f" (average weight {r['mean_weight']:+.2f})"
        L.append(f"- **{r['config']}**: net Sharpe {r['sharpe_engine']:.2f} over {r['n_executed']} trades. Handing its own "
                 f"weights out to the months at random did at least as well in {_pct(r['p_net'])} of {n_perm:,} shuffles "
                 f"(p = {_p(r['p_net'])}); a typical shuffle earns a net Sharpe of {r['null_mean']:.2f}{lean}, the 95th "
                 f"percentile is {r['null_p95']:.2f}. Cross-check that keeps the signal's persistence (circular shifts): "
                 f"p = {_p(r['p_shift_decision'])}.")
    L.append("")
    if not sig:
        L.append(f"None of the three primary sleeves clears p < 0.05. With {count_range(r['n_executed'] for r in prim)} trades that "
                 "means the timing of the weights cannot be told apart from a random hand-out; it does NOT show there is no edge "
                 "(results/conf_c5_power.md states what this sample size cannot detect).")
    else:
        L.append(f"{len(sig)} of {len(prim)} primary sleeves ({', '.join(sig)}) have p < 0.05: their net Sharpe is higher "
                 "than 95% of random hand-outs of the same weights. Read that with the caveats below (autocorrelated "
                 "weights can make a shuffle test too generous; three tests were run; A and B_live share months). For "
                 "reference the Bonferroni line for three tests is 0.0167.")
    L += ["", "The test measures timing only. A shuffle keeps the average weight, so what a steady lean earns from the pair's "
              "average return is in every shuffle too: a sleeve that makes its money only that way will usually show a large p."]
    flip = [r["config"] for r in prim if r["p_net"] < 0.05 and r["p_shift_decision"] >= 0.05]
    if flip:
        L += ["", f"**Note:** for {', '.join(flip)} the plain shuffle gives p < 0.05 but the circular-shift cross-check does not. "
                  "A shuffle destroys the persistence of the weights and can then be too generous (see Caveats); read the "
                  "shift p-value as the more cautious one."]
    L += ["", "## Results", "",
          md_table(prim, ["config", "n_executed", "n_pool", "mean_weight", "sharpe_engine", "sharpe_net", "null_mean", "null_p95",
                          "null_p99", "p_net", "p_shift", "p_shift_enum", "sharpe_gross", "p_gross", "ic_r", "ic_p",
                          "ic_backend"], 3), "",
          "`sharpe_engine` = the sleeve's own net Sharpe (Step 3 definition, its own session span); `sharpe_net` = the same "
          "statistic measured over the permutation pool's span (identical for A and B_live). `mean_weight` = the average "
          "weight over the pool's months. `p_net` = (1 + #{shuffled "
          "net Sharpe >= observed}) / (B + 1). `p_gross` repeats the test with every cost switched off: is there "
          "information in the weights at all, before costs? `p_shift` / `p_shift_enum` = the circular-shift cross-check of "
          "results/conf_c2_placebo.md (the weights moved around the calendar by 6 or more months: 1,000 random shifts, and each "
          "distinct shift once); unlike a plain shuffle it keeps the signal's persistence. `ic_r` / `ic_p` = correlation of the "
          "weights with each trade's gross unit return and its two-sided permutation p-value (backend in the last column).", ""]
    if sec:
        L += ["### Sleeve C20, second domain: only the months the sleeve actually traded", "",
              md_table(sec, ["config", "n_executed", "n_pool", "sharpe_net", "null_mean", "null_p95", "p_net", "p_gross"], 3),
              "", "This shuffles only the +1/-1 directions among the executed months (the flat months stay flat). It "
              "tests the contrarian direction rule alone; the table above shuffles the whole +1/-1/0 vector across "
              "every eligible month and is the pre-registered primary reading.", ""]

    L += ["## What was done", "",
          f"1. Each trade's day-by-day path was cached from the real engine (`src/lib/engine.run_trades`), run once alone at "
          f"weight +1 and -1 under Step 3's primary cost model and under the same model with market impact switched off "
          f"({int(table[table['primary_test']]['n_engine_calls'].sum())} engine calls in all, none during the permutations).",
          "2. Everything the engine books is linear in the weight (gross P&L, fee, half-spread, borrow) or scales as "
          "|w|^1.5 (square-root market impact times notional), so the sleeve's net daily series for any weight vector is "
          "a fixed combination of the cached paths. No cost approximation is used. The cached paths re-create the "
          "engine's own daily net series at the real weights to within "
          f"{table['recon_max_abs_diff'].max():.1e} (largest over the sleeves); the run stops if they do not.",
          f"3. {n_perm:,} permutations of the weight vector (numpy {np.__version__} Generator, PCG64; fixed seeds in the CSV), net Sharpe for each, "
          "p-value with the +1 correction (Phipson & Smyth 2010; North, Curtis & Sham 2002). One-sided: H1 is that the "
          "weights raise net Sharpe.",
          "4. Sleeve C20: the pool is every eligible dev month (flat months priced as hypothetical unit trades that are "
          "never booked in the sleeve's own result); the executed-months-only version is the second table.", ""]
    L += ["## Integrity checks", "",
          md_table([{"config": r["config"], "recon_max_abs_diff": r["recon_max_abs_diff"], "step3_check": r["step3_check"],
                     "step3_sharpe": r["step3_sharpe"], "sharpe_engine": r["sharpe_engine"],
                     "n_pool_dropped": r["n_pool_dropped"]} for r in prim],
                   ["config", "recon_max_abs_diff", "step3_check", "step3_sharpe", "sharpe_engine", "n_pool_dropped"], 6), "",
          f"`step3_check` compares `sharpe_engine` and the trade count with {net_csv} (row cost_variant = "
          "net). `n_pool_dropped` = pool trades the engine could not price (C20 hypothetical months only).", ""]
    L += ["## Caveats", "",
          "- **Exchangeability.** A shuffle treats every month's weight as interchangeable. The real weights are an expanding "
          "z-score of year-over-year series, hence autocorrelated, and some returns are too; when both are, a plain "
          "shuffle can give p-values that are too small. The circular-shift test in results/conf_c2_placebo.md keeps the "
          "signal's autocorrelation and is the cross-check." + calibration_sentence(),
          "- **Three tests, one data set.** A and B_live trade the same signal months; the p-values are not independent and "
          "no multiplicity adjustment is applied.",
          f"- **Power.** With {count_range(r['n_executed'] for r in prim)} trades even a real Sharpe near 1 is often missed: "
          "results/conf_c5_power.md puts the 80%-power boundary at an annualized Sharpe of about 1.0.",
          "- **Costs.** Net uses Step 3's primary cost model (fee, measured/default half-spread, square-root impact, borrow). "
          "A shuffle pays the same kind of costs and earns, on average, the average weight times the pair's average return. "
          "So its average Sharpe is not zero by construction; here it is "
          + ", ".join(f"{r['null_mean']:.2f} ({r['config']})" for r in prim) + ".",
          f"- **IC test.** Gross only (no costs), two-sided, Pearson on {count_range(r['n_pool'] for r in prim)} points; see "
          "`ic_backend` for which implementation produced it.", ""]
    read = ("Step 2's sleeve configs and trade builders (`src/step2_sleeves.py`), the real engine and price store, Step 3's "
            "primary cost model (`src/step3_costs.default_cost_model`), `data/model_data.csv` (development months only), and "
            f"`{net_csv}` for the integrity check. Price source: {SOURCE_LABEL[source]}. No 2025+ signal, trade "
            "or price is used.")
    if seconds == seconds:
        read += f" Compute: {seconds:.0f} s."
    L += ["## Methods and citations (accessed 2026-10-03)", "",
          "- Permutation p-value with the +1 correction: Phipson, B. & Smyth, G.K. (2010), \"Permutation P-values should never "
          "be zero: calculating exact P-values when permutations are randomly drawn,\" *Statistical Applications in Genetics "
          "and Molecular Biology* 9(1), Article 39, https://doi.org/10.2202/1544-6115.1585; North, B.V., Curtis, D. & Sham, "
          "P.C. (2002), \"A note on the calculation of empirical P values from Monte Carlo procedures,\" *American Journal of "
          "Human Genetics* 71(2), 439-441, https://doi.org/10.1086/341527.",
          "- Sharpe ratio: Sharpe, W.F. (1994), \"The Sharpe Ratio,\" *Journal of Portfolio Management* 21(1), 49-58, "
          "https://doi.org/10.3905/jpm.1994.409501; annualised with sqrt(252) as in `src/lib/metrics.summarize`.",
          "- Correlation permutation test: `src/lib/overfit.permtest` (notes/ML_SPEC.md section 5; C++ trainer `cpp/ml_trainer` "
          "or the Python reference `src/ml/trainer_py.py`).", "",
          "## What was read", "", read, ""]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path

def _log_rows(table: pd.DataFrame, log_run_fn: Callable, source: str = "free") -> int:
    """One runs.csv row per primary-domain sleeve row. The Sharpe is deliberately NOT put in the
    `sharpe` column: n_trials_from_runs() would count a confidence check as a strategy trial."""
    n = 0
    for r in table[table["primary_test"]].to_dict("records"):
        log_run_fn(step="confidence", sleeve=r["sleeve"], variant=f"c3_permutation_{r['config']}",
                   params={"n_perm": int(r["n_perm"]), "seed": int(r["seed"]), "domain": r["domain"],
                           "statistic": "net Sharpe, daily, sqrt(252)", "exec_source": source},
                   sample="dev", metrics={"n_trades": int(r["n_executed"])}, primary=False,
                   notes=(f"C3 permutation test ({r['config']}): net Sharpe {r['sharpe_engine']:.3f}; null mean "
                          f"{r['null_mean']:.3f}, 95th pct {r['null_p95']:.3f}; p = {r['p_net']:.4f} "
                          f"(+1 corrected, {int(r['n_perm']):,} permutations); gross p = {r['p_gross']:.4f}; circular-shift p = "
                          f"{r['p_shift_decision']:.4f}; {source} prices. "
                          f"See results/{OUT_MD.stem}{out_paths(source)['suffix']}.md."))
        n += 1
    return n


def main(argv=None, *, backend: Optional[Backend] = None, out_dir: Optional[Path] = None,
         results_dir: Optional[Path] = None, log_run_fn: Optional[Callable] = None,
         sleeves_net_path: Optional[Path] = None) -> Optional[pd.DataFrame]:
    parser = argparse.ArgumentParser(description="C3: permutation p-value of each primary sleeve's net Sharpe.")
    parser.add_argument("--dry-run", action="store_true", help="list the plan; run nothing")
    parser.add_argument("--no-log", action="store_true", help="do not append rows to results/runs.csv")
    parser.add_argument("--n-perm", type=int, default=N_PERM)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--source", choices=("free", "databento"), default="free",
                        help="price source: free daily opens (headline, default) or Databento minute fills")
    args = parser.parse_args(argv)
    paths = out_paths(args.source)
    md_name = f"{OUT_MD.stem}{paths['suffix']}.md"

    if args.dry_run:
        print(f"C3 plan: sleeves {', '.join(PRIMARY_SLEEVES)}; {args.n_perm:,} permutations each (seed {args.seed}); "
              "statistic = net Sharpe (daily, sqrt(252)); p = (1 + #>=) / (B + 1), one-sided.")
        print("  per trade: 4 engine evaluations (+1/-1 x full/no-impact cost model), cached; permutations never call the engine.")
        print(f"  outputs: {paths['tables'] / OUT_CSV.name}, {RESULTS / md_name}")
        return None

    t0 = time.time()
    backend = backend if backend is not None else default_backend(args.source)
    print("C3 permutation test -- development sample only ...")
    with limit_threads():
        table = run_c3(backend, n_perm=args.n_perm, seed=args.seed,
                       sleeves_net_path=sleeves_net_path if sleeves_net_path is not None else paths["sleeves_net"])
    out_dir = Path(out_dir) if out_dir is not None else paths["tables"]
    results_dir = Path(results_dir) if results_dir is not None else RESULTS
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / OUT_CSV.name
    table.to_csv(csv_path, index=False)
    md_path = write_markdown(table, results_dir / md_name, seconds=time.time() - t0, source=args.source)
    print(f"Wrote {csv_path}\nWrote {md_path}")
    if not args.no_log:
        if log_run_fn is None:
            from src.lib.runlog import log_run as log_run_fn
        print(f"Logged {_log_rows(table, log_run_fn, args.source)} rows to results/runs.csv (step=confidence).")
    print(f"Done in {time.time() - t0:.0f} s.")
    return table


if __name__ == "__main__":
    main()
