"""
conf_c2_placebo.py -- CONFIDENCE PACK item C2, FALSIFICATION tests (notes/ANALYSIS_PLAN.md "CONFIDENCE
PACK", docs/DECISIONS.md D22): does the result survive things that should NOT work?

PREPARED AHEAD OF THE REAL RUN. This code was written and tested on synthetic data only, before the
real Step 2-4 results exist (the final wave's confidence job runs it once, after Steps 2-4). No real
P&L, signal or trade was computed while writing it and nothing was written to results/. The shared
machinery (engine backend, cached trade paths, p-value formula) lives in src/conf_c3_permutation.py.

PLAIN-ENGLISH OVERVIEW (read this first)
------------------------------------------------------------------------------------
A "placebo" is a test that SHOULD come back empty. If a method finds an edge where none can exist,
the edge it finds elsewhere is suspect (the idea of a negative control: Lipsitch, Tchetgen Tchetgen
& Cohen 2010). Three pre-registered placebos, reported whatever the outcome, none of which can change
the primary spec:

  (a) PLACEBO AIRPORTS. Replace the Vegas jets signal of Sleeve A, z(excess_natl), by the private-jet
      traffic of two airports with no link to Las Vegas casinos: Teterboro (TEB) and Palm Beach
      International (PBI), column tebpbi_control_yoy of data/model_data.csv (FAA OPSNET). Same z-score
      recipe, same clip at +/-2, same trade months, same timing, same MGM/WYNN vs RRR/BYD legs; only
      the signal differs. Expected: no edge.
  (b) PLACEBO ASSETS. Keep the real Sleeve-A trades (same months, timing and weights) but trade a
      pair that has nothing to do with Vegas jets: XLY vs SPY (consumer discretionary ETF against the
      market) and HLT + MAR vs SPY (hotel stocks against the market), beta-neutral like the project's
      SPY-hedge variant. Expected: no edge. A control row runs the REAL pair (MGM+WYNN vs RRR+BYD) under
      exactly the same fill rule and costs, so a difference between placebo and control is not an
      artefact of how the placebo is executed.
  (c) TIMING SHUFFLE. Shift each primary sleeve's weight vector around a circle by k months
      (k = 6 .. T-6, "min shift 6"), 1,000 random shifts, and recompute the NET Sharpe each time
      against the unchanged return paths. The shifted weights keep every property of the real signal
      (its values, its autocorrelation) but are paired with the wrong months. Where does the real
      Sharpe sit in that distribution?

HOW IT IS KEPT CHEAP AND EXACT
------------------------------------------------------------------------------------
Same trick as C3 (see src/conf_c3_permutation.py): every trade is run through the real engine a few
times, its day-by-day paths are cached, and any other weight vector (shifted, placebo) is a fixed
linear combination of those paths. No engine call happens inside a loop of shifts. (a) re-weights the
cached Sleeve-A paths with the placebo signal (valid because the placebo only changes the WEIGHTS;
months where the real sleeve had no executed trade have no cached path and so no placebo trade, the
count is reported). (b) needs new engine runs because the ASSETS change.

TWO WAYS TO READ A SHIFT P-VALUE (both reported; the verdicts use the larger)
------------------------------------------------------------------------------------
With T traded months there are only T - 2*min_shift + 1 DISTINCT shifts (55 for T = 66), so 1,000
random draws repeat the same shifts about 18 times each. p_shift = (1 + #{draws >= real}) / 1,001 is the
pre-registered presentation; p_shift_enum = (1 + #{distinct shifts >= real}) / (distinct + 1) uses each
shift once and cannot go below 1/56 for T = 66. The first understates the uncertainty when the real
Sharpe beats every shift; p_decision = max of the two.
Circular shifts are a convenient null, not an exact one: wrapping the end of the sample to its start
creates a seam, and a published simulation study finds that cyclic-permutation tests can reject a true
null more than the nominal 5% of the time (Yuan & Shou 2024). Read these p-values as indicative. A
non-wrapping shift test with a proven guarantee exists (Harris 2020); the pre-registration asks for
circular shifts, so those are what is run. How liberal each test is, measured on synthetic no-signal
data with persistent (AR(1)) weights and returns, is in src/conf_c3_permutation.CALIBRATION and
reproducible with --calibrate (below).

DECISION RULE FOR THE PLACEBOS (stated here, before the real run)
------------------------------------------------------------------------------------
A placebo "shows an edge" if its net Sharpe is above zero AND p_decision < 0.05. That is a warning
sign, not a proof; failing to show an edge is not proof of none (see results/conf_c5_power.md).

DATA NOTES
------------------------------------------------------------------------------------
XLY and SPY daily bars come from data/ohlcv_daily.csv (Yahoo! Finance via yfinance, docs/SOURCES.md).
HLT and MAR are not in that file; they are pulled the same way (yfinance Ticker.history,
auto_adjust=False) for 2015-01-01 .. 2024-12-31 ONLY (end date exclusive 2025-01-01; D20) and cached in
data/placebo/ohlcv_daily_placebo.csv. If the pull fails the HLT+MAR case is reported as "not run".
None of XLY/HLT/MAR has 1-minute bars, so ALL legs of every placebo-asset run (and of its control)
fill at the next session's daily OPEN (src/lib/prices.PriceStore with minute={}); costs are the Step 3
primary model with the 3 bp default half-spread for every name that has no measured one.

HOW TO RUN (the final wave's confidence job; about 2-4 minutes of compute)
------------------------------------------------------------------------------------
    python -m src.conf_c2_placebo                 # full run (needs the engine + real data; HLT/MAR need network once)
    python -m src.conf_c2_placebo --dry-run       # lists the plan, runs nothing
    python -m src.conf_c2_placebo --no-log        # re-render without appending to runs.csv
    python -m src.conf_c2_placebo --skip-assets   # timing shuffle + placebo airports only
    python -m src.conf_c2_placebo --calibrate     # SYNTHETIC only (about 3 minutes): how often the C3 shuffle test and the
                                                  # shift tests cry wolf on no-signal data; recorded in conf_c3_permutation.CALIBRATION
Outputs: results/tables/conf_c2_placebo.csv, results/tables/conf_c2_shift_null.csv (every shifted
Sharpe), results/conf_c2_placebo.md; one results/runs.csv row per case (step "confidence", variant
"c2_...", no Sharpe value logged so these rows never count as strategy trials). With --source databento:
results/tables/execution_databento/ and results/conf_c2_placebo_databento.md (conf_c3_permutation.out_paths).

REFERENCES (accessed 2026-10-03)
------------------------------------------------------------------------------------
  Lipsitch, M., Tchetgen Tchetgen, E. & Cohen, T. (2010). "Negative controls: a tool for detecting
      confounding and bias in observational studies." Epidemiology 21(3), 383-388.
      https://doi.org/10.1097/EDE.0b013e3181d61eeb
  Phipson, B. & Smyth, G.K. (2010). Statistical Applications in Genetics and Molecular Biology 9(1),
      Article 39. https://doi.org/10.2202/1544-6115.1585  and  North, B.V., Curtis, D. & Sham, P.C.
      (2002). American Journal of Human Genetics 71(2), 439-441. https://doi.org/10.1086/341527
      (the (1 + count) / (B + 1) p-value).
  Yuan, A.E. & Shou, W. (2024). "A rigorous and versatile statistical test for correlations between
      stationary time series." PLOS Biology 22(8), e3002758. https://doi.org/10.1371/journal.pbio.3002758
      (cyclic-permutation tests can be too liberal).
  Harris, K.D. (2020). "A Shift Test for Independence in Generic Time Series." arXiv:2012.06862
      [stat.ME]. https://arxiv.org/abs/2012.06862
  Data: FAA OPSNET (https://aspm.faa.gov/opsnet/sys/) and Yahoo! Finance via yfinance
      (https://finance.yahoo.com/) as listed in docs/SOURCES.md.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import math
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from src.conf_c3_permutation import (Backend, MIN_SHIFT, N_SHIFTS, PRIMARY_SLEEVES, SEED, SOURCE_LABEL, PathCache,
                                     build_cache_for_config, cache_for_trades, calibration_sentence, count_range,
                                     default_backend, limit_threads, md_table, out_paths, permutation_test, shift_test,
                                     t_stat)
# The circular-shift helpers live in the shared core module; they are also available here as c2.allowed_shifts /
# c2.shift_weights (the tests and the module docstring talk about them as part of C2).
from src.conf_c3_permutation import allowed_shifts, shift_weights  # noqa: F401
from src.config import CORE, DATA, DEV_END, HEDGE_PRIMARY, RESULTS, SAMPLE_START, TABLES

# ---------------------------------------------------------------- settings (pre-registered)
ALPHA = 0.05
PLACEBO_AIRPORT_COLUMN = "tebpbi_control_yoy"
# A placebo signal must carry no Las Vegas information. Column families that do are refused outright.
VEGAS_COLUMN_PREFIXES = ("vegas", "excess", "longrange", "lr_share", "bizjet", "foreign", "bacc", "slot",
                         "strip", "hold", "luck", "nonbacc", "casino")
REAL_UNIVERSE = frozenset({"MGM", "WYNN", "RRR", "BYD", "LVS", "CZR"})
PLACEBO_ASSETS = {
    "XLY_vs_SPY": {"long_basket": ["XLY"], "hedge": ["SPY"], "hedge_mode": "beta"},
    "HLT_MAR_vs_SPY": {"long_basket": ["HLT", "MAR"], "hedge": ["SPY"], "hedge_mode": "beta"},
}
CONTROL_CASE = ("real_pair_daily_open", {"long_basket": list(CORE), "hedge": list(HEDGE_PRIMARY), "hedge_mode": "dollar"})
DAILY_CSV = DATA / "ohlcv_daily.csv"
PLACEBO_PRICES_CSV = DATA / "placebo" / "ohlcv_daily_placebo.csv"
OUT_CSV = TABLES / "conf_c2_placebo.csv"
OUT_SHIFTS_CSV = TABLES / "conf_c2_shift_null.csv"
OUT_MD = RESULTS / "conf_c2_placebo.md"

COLUMNS = ["part", "case", "sleeve", "signal", "legs", "status", "n_trades", "n_months_weighted", "sharpe_net",
           "sharpe_engine", "mean_pnl_bp", "t_pnl", "null_mean", "null_sd", "null_p05", "null_p50", "null_p95",
           "p_shift", "p_shift_enum", "p_decision", "n_distinct_shifts", "n_draws", "min_shift", "seed",
           "corr_with_real_weights", "verdict", "note"]


# =================================================================================================
# 1b. Calibration: how often do the tests cry wolf when there is nothing to find?  (synthetic only)
# =================================================================================================
def _ar1(n: int, rho: float, rng: np.random.Generator) -> np.ndarray:
    """A stationary AR(1) series with unit variance and first-order autocorrelation rho."""
    e = rng.normal(size=n)
    x = np.zeros(n)
    for i in range(n):
        x[i] = (rho * x[i - 1] if i else 0.0) + math.sqrt(1.0 - rho * rho) * e[i]
    return x


def simulated_cache(T: int, N: int, rho: float, rng: np.random.Generator, window: int = 8) -> PathCache:
    """A PathCache of T trades spread evenly over N sessions in which NOTHING is there to find: each trade's
    gross return and each trade's weight are independent AR(1) series (autocorrelation rho), like month-to-month
    persistence in a z-score and in returns. Small fixed and impact costs on a trade's first and last day."""
    ret, wz = _ar1(T, rho, rng), _ar1(T, rho, rng)
    w = np.clip(wz, -2.0, 2.0)
    w[w == 0] = 0.01
    start = np.linspace(0, N - window - 1, T).astype(int)
    U, F, M = np.zeros((T, N)), np.zeros((T, N)), np.zeros((T, N))
    for i in range(T):
        span = slice(start[i], start[i] + window)
        U[i, span] = 0.02 * ret[i] / window + rng.normal(0.0, 0.004, window)
        F[i, start[i]] = F[i, start[i] + window - 1] = -1.5e-4
        M[i, start[i]] = M[i, start[i] + window - 1] = -1.0e-4
    months = [str(m) for m in pd.period_range("2016-01", periods=T, freq="M")]
    return PathCache(label="simulated", months=months, obs_weights=w, days=pd.bdate_range("2016-03-01", periods=N),
                     gross=U, net_pos=U + F, net_neg=-U + F, imp_pos=M, imp_neg=M)


def simulate_size(rho: float, reps: int = 800, T: int = 66, N: int = 1000, n_draws: int = 199, seed: int = 7) -> dict:
    """Share of 'nothing there' data sets (see simulated_cache) with p <= 0.05, for the plain shuffle test (C3), the
    circular-shift test with Monte Carlo draws, and the circular-shift test with exact enumeration. A valid test
    gives about 0.05 (the enumerated shift test is conservative by construction: its smallest p is 1 / 56)."""
    rng = np.random.default_rng(seed)
    hits = np.zeros(3)
    for _ in range(reps):
        cache = simulated_cache(T, N, rho, rng)
        p_perm = permutation_test(cache, n_draws, seed=int(rng.integers(2 ** 31)))["p_value"]
        sh = shift_test(cache, None, n_draws, MIN_SHIFT, int(rng.integers(2 ** 31)))
        hits += [p_perm <= 0.05, sh["p_shift"] <= 0.05, sh["p_shift_enum"] <= 0.05]
    rates = hits / reps
    return {"rho": rho, "reps": reps, "trades": T, "shuffle": float(rates[0]), "shift_mc": float(rates[1]),
            "shift_enum": float(rates[2])}


# =================================================================================================
# 2. Placebo airport signal
# =================================================================================================
def check_placebo_column(column: str) -> None:
    """Refuse any column that carries Las Vegas (or gaming) information: a placebo signal built from
    one would not be a placebo."""
    low = str(column).lower()
    hit = [p for p in VEGAS_COLUMN_PREFIXES if low.startswith(p)]
    if hit:
        raise ValueError(f"{column!r} is a Las Vegas / gaming column (prefix {hit[0]!r}) -- not allowed as a placebo signal")


def placebo_weights(md: pd.DataFrame, months, column: str = PLACEBO_AIRPORT_COLUMN) -> np.ndarray:
    """The weights Sleeve A's own builder (src/lib/sleeves.build_sleeve_A, primary regime mask) gives when a
    PLACEBO column takes the place of excess_natl. A copy of the recipe here would miss later changes of the
    sleeve. Returns one weight per month in `months` (0 where the placebo has no z-score yet, where Sleeve A's
    own rules skip the month, or where the month is absent). Only the columns month, opsnet_public, ngcb_public
    and `column` are ever read -- the real signal cannot leak in."""
    from src.lib.sleeves import build_sleeve_A
    check_placebo_column(column)
    table = md[["month", "opsnet_public", "ngcb_public", column]].rename(columns={column: "excess_natl"})
    weight = {t.signal_month: t.weight for t in build_sleeve_A(table)}
    return np.array([float(weight.get(str(m), 0.0)) for m in months])


# =================================================================================================
# 3. Placebo assets: price data and engine runs
# =================================================================================================
def check_placebo_legs(spec: dict) -> None:
    """A placebo pair must not contain any name of the real casino universe."""
    clash = (set(spec["long_basket"]) | set(spec["hedge"])) & REAL_UNIVERSE
    if clash:
        raise ValueError(f"placebo legs overlap the real casino universe: {sorted(clash)}")


def fetch_yfinance_daily(tickers, start: str = SAMPLE_START, end_exclusive: str = "2025-01-01") -> pd.DataFrame:
    """Daily OHLCV from Yahoo! Finance via yfinance, shaped like data/ohlcv_daily.csv. The end date is
    EXCLUSIVE and may not be later than the day after the development sample ends (D20)."""
    if pd.Timestamp(end_exclusive) > pd.Timestamp(DEV_END) + pd.Timedelta(days=1):
        raise ValueError(f"end_exclusive {end_exclusive} is past the development sample ({DEV_END})")
    import yfinance as yf                               # lazily: only this one function needs the network
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "dollar_volume"]
    frames = []
    for t in tickers:
        h = yf.Ticker(t).history(start=start, end=end_exclusive, auto_adjust=False, actions=False)
        if h is None or h.empty:
            continue
        idx = pd.DatetimeIndex(h.index)
        day = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()      # the exchange-local calendar date
        close, volume = h["Close"].to_numpy(dtype=float), h["Volume"].to_numpy(dtype=float)
        frames.append(pd.DataFrame({"date": day, "ticker": t, "open": h["Open"].to_numpy(dtype=float),
                                    "high": h["High"].to_numpy(dtype=float), "low": h["Low"].to_numpy(dtype=float),
                                    "close": close, "adj_close": h["Adj Close"].to_numpy(dtype=float),
                                    "volume": volume, "dollar_volume": close * volume}))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)


def load_placebo_daily(tickers, base_csv: Optional[Path] = None, extra_csv: Optional[Path] = None,
                       fetch_fn: Optional[Callable] = None) -> tuple:
    """(daily frame, notes) with every wanted ticker that can be had, development sample only (<= DEV_END).
    Tickers missing from data/ohlcv_daily.csv are read from the cache file `extra_csv` or, failing that,
    pulled once with `fetch_fn` (default: yfinance) and cached. A ticker that cannot be had is simply
    absent from the frame; the case that needs it is reported as not run."""
    base_csv = Path(base_csv) if base_csv is not None else DAILY_CSV
    extra_csv = Path(extra_csv) if extra_csv is not None else PLACEBO_PRICES_CSV
    fetch_fn = fetch_fn if fetch_fn is not None else fetch_yfinance_daily
    dev_end = pd.Timestamp(DEV_END)
    notes = []
    base = pd.read_csv(base_csv, parse_dates=["date"])
    base = base[base["ticker"].isin(list(tickers)) & (base["date"] <= dev_end)]
    parts = [base]
    need = [t for t in tickers if t not in set(base["ticker"])]
    if need:
        cached = []                                                  # frames already on disk for the missing names
        if extra_csv.exists():
            old = pd.read_csv(extra_csv, parse_dates=["date"])
            cached.append(old[old["ticker"].isin(need) & (old["date"] <= dev_end)])
        have = {t for df in cached for t in df["ticker"]}
        still = [t for t in need if t not in have]
        if still:
            try:
                got = fetch_fn(still)
                got = got[got["date"] <= dev_end]
                if len(got):
                    extra_csv.parent.mkdir(parents=True, exist_ok=True)
                    kept = [pd.read_csv(extra_csv, parse_dates=["date"])] if extra_csv.exists() else []
                    pd.concat(kept + [got], ignore_index=True).to_csv(extra_csv, index=False)
                    notes.append(f"{', '.join(sorted(set(got['ticker'])))} pulled from Yahoo! Finance via yfinance on "
                                 f"{dt.date.today()} (dates <= {DEV_END}) and cached in {extra_csv.parent.name}/{extra_csv.name}")
                    cached.append(got)
                gone = [t for t in still if t not in set(got["ticker"])]
                if gone:
                    notes.append(f"no price data returned for {', '.join(gone)}")
            except Exception as exc:                                 # noqa: BLE001 -- a missing placebo must not stop C2
                notes.append(f"could not pull {', '.join(still)}: {type(exc).__name__}: {exc}")
        else:
            notes.append(f"{', '.join(need)} read from the cache {extra_csv.parent.name}/{extra_csv.name}")
        parts.extend(cached)
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame(columns=["date", "ticker", "open", "high", "low", "close", "adj_close", "volume",
                                     "dollar_volume"]), notes
    return pd.concat(parts, ignore_index=True), notes


def _legs_text(spec: dict) -> str:
    return f"{'+'.join(spec['long_basket'])} vs {'+'.join(spec['hedge'])} ({spec['hedge_mode']})"


def run_asset_case(backend: Backend, name: str, spec: dict, trades: list, frame: pd.DataFrame,
                   store_factory: Optional[Callable] = None) -> Optional[PathCache]:
    """Real Sleeve-A trades, placebo (or control) legs, daily-open fills for every leg. Returns the
    PathCache, or None if the price frame lacks one of the tickers."""
    from src.lib.engine import LegSpec
    needed = set(spec["long_basket"]) | set(spec["hedge"])
    if needed - set(frame["ticker"]):
        return None
    if store_factory is None:
        from src.lib.prices import PriceStore
        store_factory = lambda df: PriceStore(daily=df, minute={})          # noqa: E731 -- no 1-minute bars: daily-open fills
    sub = dataclasses.replace(backend, prices=store_factory(frame[frame["ticker"].isin(needed)]))
    legs = LegSpec(long_basket=list(spec["long_basket"]), hedge=list(spec["hedge"]), hedge_mode=spec["hedge_mode"])
    return cache_for_trades(sub, name, trades, legs, pool_trades=None, sleeve="A")


# =================================================================================================
# 4. Rows
# =================================================================================================
def placebo_verdict(sharpe_net: float, p_decision: float, alpha: float = ALPHA) -> str:
    """The pre-registered decision rule for a placebo (see module docstring)."""
    if not (np.isfinite(sharpe_net) and np.isfinite(p_decision)):
        return "n/a"
    if sharpe_net > 0 and p_decision < alpha:
        return "WARNING: edge survives the placebo"
    if sharpe_net > 0:
        return "positive Sharpe, not distinguishable from luck"
    return "no edge (net Sharpe <= 0)"


def real_verdict(p_decision: float, alpha: float = ALPHA) -> str:
    if not np.isfinite(p_decision):
        return "n/a"
    return ("real alignment beats the shifted signals" if p_decision < alpha
            else "not distinguishable from shifted signals")


def _row(**kw) -> dict:
    row = {c: None for c in COLUMNS}
    row.update(kw)
    return row


def case_row(part: str, case: str, cache: PathCache, weights: np.ndarray, shift: dict, *, sleeve: str,
             signal: str, legs: str, real_weights: Optional[np.ndarray] = None, note: str = "") -> dict:
    """One result row from a PathCache, the weight vector traded, and its shift test."""
    w = np.asarray(weights, dtype=float)
    traded = w != 0
    pnl = cache.trade_pnl(w)[0][traded]
    corr = float("nan")
    if real_weights is not None and traded.sum() > 2 and np.std(w) > 0 and np.std(real_weights) > 0:
        corr = float(np.corrcoef(w, real_weights)[0, 1])
    if part == "timing_shuffle":
        verdict = real_verdict(shift["p_decision"])
    elif part == "control":          # the REAL pair under the placebo's fill rule: a yardstick, not a placebo
        verdict = "control (real pair, daily-open fills): " + real_verdict(shift["p_decision"])
    else:
        verdict = placebo_verdict(shift["observed"], shift["p_decision"])
    return _row(part=part, case=case, sleeve=sleeve, signal=signal, legs=legs, status="ok",
                n_trades=int(traded.sum()), n_months_weighted=int(traded.sum()), sharpe_net=shift["observed"],
                sharpe_engine=cache.meta.get("engine_sharpe") if np.array_equal(w, cache.obs_weights) else None,
                mean_pnl_bp=float(1e4 * pnl.mean()) if pnl.size else float("nan"), t_pnl=t_stat(pnl),
                null_mean=shift["null_mean"], null_sd=shift["null_sd"], null_p05=shift["null_p05"],
                null_p50=shift["null_p50"], null_p95=shift["null_p95"], p_shift=shift["p_shift"],
                p_shift_enum=shift["p_shift_enum"], p_decision=shift["p_decision"],
                n_distinct_shifts=shift["n_distinct"], n_draws=shift["n_draws"], min_shift=shift["min_shift"],
                seed=shift["seed"], corr_with_real_weights=corr, verdict=verdict, note=note)


def not_run_row(part: str, case: str, sleeve: str, signal: str, legs: str, why: str) -> dict:
    return _row(part=part, case=case, sleeve=sleeve, signal=signal, legs=legs, status="not run",
                verdict="n/a", note=why)


# =================================================================================================
# 5. Running C2
# =================================================================================================
def run_c2(backend: Backend, *, sleeves=PRIMARY_SLEEVES, n_shifts: int = N_SHIFTS, min_shift: int = MIN_SHIFT,
           seed: int = SEED, include_assets: bool = True, daily_frame: Optional[pd.DataFrame] = None,
           daily_notes: Optional[list] = None, fetch_fn: Optional[Callable] = None,
           store_factory: Optional[Callable] = None, say: Callable = print) -> tuple:
    """Returns (table, shift_draws, notes). table has one row per case; shift_draws one row per shifted Sharpe."""
    if "A" not in backend.configs:
        raise KeyError("Sleeve A config 'A' is needed for the placebos")
    rows, draws, notes = [], [], []
    caches = {}

    def keep_draws(case: str, shift: dict) -> None:
        draws.extend({"case": case, "draw": i, "shift": int(k), "sharpe": float(s)}
                     for i, (k, s) in enumerate(zip(shift["shifts"], shift["null"])))

    # ---- (c) timing shuffle, every primary sleeve ----------------------------------------------
    for k, name in enumerate(sleeves):
        t0 = time.time()
        cfg = backend.configs[name]
        cache = caches[name] = build_cache_for_config(backend, name)
        legs = backend.build_legs(cfg)
        shift = shift_test(cache, None, n_shifts, min_shift, seed * 1000 + k)
        rows.append(case_row("timing_shuffle", name, cache, cache.obs_weights, shift, sleeve=cfg.get("sleeve", ""),
                             signal="own signal", legs=_legs_text({"long_basket": legs.long_basket, "hedge": legs.hedge,
                                                                   "hedge_mode": legs.hedge_mode}),
                             note=f"pool of {cache.n_trades} months"))
        keep_draws(f"timing_shuffle:{name}", shift)
        say(f"  timing shuffle {name}: net Sharpe {shift['observed']:.3f}, p = {shift['p_shift']:.4f} "
            f"(exact {shift['p_shift_enum']:.4f}, {shift['n_distinct']} distinct shifts, {time.time() - t0:.1f} s)")

    # ---- (a) placebo airports: re-weight Sleeve A's cached paths with the TEB/PBI signal ---------
    cache_a = caches.get("A") or build_cache_for_config(backend, "A")
    w_p = placebo_weights(backend.md, cache_a.months)
    # months the placebo signal would trade but Sleeve A did not execute have no cached path, so no placebo trade (reported)
    all_months = [str(m) for m in backend.md["month"]]
    in_cache = set(cache_a.months)
    unpriced = [m for m, w in zip(all_months, placebo_weights(backend.md, all_months)) if w != 0 and m not in in_cache]
    if int(np.count_nonzero(w_p)) < 2 * min_shift + 1:
        rows.append(not_run_row("placebo_airport", "TEB_PBI", "A", PLACEBO_AIRPORT_COLUMN, "same as Sleeve A",
                                f"only {int(np.count_nonzero(w_p))} months have a placebo weight"))
    else:
        shift = shift_test(cache_a, w_p, n_shifts, min_shift, seed * 1000 + 100)
        rows.append(case_row("placebo_airport", "TEB_PBI", cache_a, w_p, shift, sleeve="A", signal=PLACEBO_AIRPORT_COLUMN,
                             legs="same as Sleeve A", real_weights=cache_a.obs_weights,
                             note=(f"{int(np.count_nonzero(w_p))} of {cache_a.n_trades} Sleeve-A months get a placebo weight (the "
                                   f"rest have no placebo z-score yet); {len(unpriced)} further month(s) would trade on the placebo signal but "
                                   "have no executed Sleeve-A trade to re-weight and are left out"
                                   + (f" ({', '.join(unpriced[:4])}{', ...' if len(unpriced) > 4 else ''})" if unpriced else ""))))
        keep_draws("placebo_airport:TEB_PBI", shift)
        say(f"  placebo airports TEB/PBI: net Sharpe {shift['observed']:.3f}, p = {shift['p_decision']:.4f}")

    # ---- (b) placebo assets + control ------------------------------------------------------------
    if include_assets:
        trades_a = backend.build_trades(backend.configs["A"], backend.md)
        cases = [(n, s, "placebo_asset") for n, s in PLACEBO_ASSETS.items()] + [(CONTROL_CASE[0], CONTROL_CASE[1], "control")]
        for s in PLACEBO_ASSETS.values():
            check_placebo_legs(s)
        if daily_frame is None:
            wanted = sorted({t for _n, s, _p in cases for t in (*s["long_basket"], *s["hedge"])})
            daily_frame, daily_notes = load_placebo_daily(wanted, fetch_fn=fetch_fn)
        notes.extend(daily_notes or [])
        for k, (name, spec, part) in enumerate(cases):
            t0 = time.time()
            cache = run_asset_case(backend, name, spec, trades_a, daily_frame, store_factory)
            if cache is None:
                rows.append(not_run_row(part, name, "A", "Sleeve A weights (real signal)", _legs_text(spec),
                                        "price data missing for " + ", ".join(sorted(
                                            (set(spec["long_basket"]) | set(spec["hedge"])) - set(daily_frame["ticker"])))))
                say(f"  {name}: not run (price data missing)")
                continue
            if int(np.count_nonzero(cache.obs_weights)) < 2 * min_shift + 1:
                rows.append(not_run_row(part, name, "A", "Sleeve A weights (real signal)", _legs_text(spec),
                                        f"only {cache.meta['n_executed']} trades executed"))
                continue
            shift = shift_test(cache, None, n_shifts, min_shift, seed * 1000 + 200 + k)
            rows.append(case_row(part, name, cache, cache.obs_weights, shift, sleeve="A",
                                 signal="Sleeve A weights (real signal)", legs=_legs_text(spec),
                                 note=f"{cache.meta['n_executed']} trades executed with daily-open fills"))
            keep_draws(f"{part}:{name}", shift)
            say(f"  {name}: net Sharpe {shift['observed']:.3f}, p = {shift['p_decision']:.4f} ({time.time() - t0:.1f} s)")
    table = pd.DataFrame(rows, columns=COLUMNS)
    for col in ("n_trades", "n_months_weighted", "n_distinct_shifts", "n_draws", "min_shift", "seed"):
        table[col] = pd.to_numeric(table[col]).astype("Int64")        # whole numbers, blank for a case that did not run
    return table, pd.DataFrame(draws, columns=["case", "draw", "shift", "sharpe"]), notes


# =================================================================================================
# 6. Report
# =================================================================================================
def _f(v, nd: int = 2) -> str:
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}"


def write_markdown(table: pd.DataFrame, notes: list, path: Path, seconds: float = float("nan"), source: str = "free") -> Path:
    """results/conf_c2_placebo.md -- plain-English write-up built from the table."""
    ok = table[table["status"] == "ok"]
    timing = ok[ok["part"] == "timing_shuffle"].to_dict("records")
    airport = ok[ok["part"] == "placebo_airport"].to_dict("records")
    assets = ok[ok["part"] == "placebo_asset"].to_dict("records")
    control = ok[ok["part"] == "control"].to_dict("records")
    not_run = table[table["status"] != "ok"].to_dict("records")
    n_draws = int(ok["n_draws"].dropna().iloc[0]) if ok["n_draws"].notna().any() else N_SHIFTS
    placebos = airport + assets
    warn = [r for r in placebos if str(r["verdict"]).startswith("WARNING")]

    L = ["# C2 -- falsification tests: placebo airports, placebo assets, timing shuffle (confidence pack)", "",
         "Development sample only (every trade window ends on or before " + DEV_END + "; D20). Pre-registered in "
         "notes/ANALYSIS_PLAN.md (CONFIDENCE PACK, C2) before any backtest P&L existed; reported whatever the outcome. "
         "None of this can change the primary spec. Expected result of the placebos: NO edge.", "",
         f"Price source of the timing shuffle and the placebo airports: {SOURCE_LABEL[source]}. The placebo assets and their "
         "control always fill at the daily open.", "",
         "## Bottom line", ""]
    for r in timing:
        L.append(f"- **Timing shuffle, {r['case']}**: net Sharpe {_f(r['sharpe_net'])}. Shifting its own weights around the "
                 f"calendar by 6 or more months gives a median net Sharpe of {_f(r['null_p50'])} and a 95th percentile of "
                 f"{_f(r['null_p95'])}. p = {_f(r['p_shift'], 4)} for {int(r['n_draws']):,} random draws, {_f(r['p_shift_enum'], 4)} "
                 f"counting each of the {r['n_distinct_shifts']} distinct shifts once. Reading: {r['verdict']}.")
    for r in airport:
        L.append(f"- **Placebo airports (TEB/PBI as the Sleeve-A signal)**: net Sharpe {_f(r['sharpe_net'])} "
                 f"(t of the mean trade P&L {_f(r['t_pnl'])}, {r['n_trades']} trades), p = {_f(r['p_decision'], 4)} against its own "
                 f"shifted signals. {r['verdict']}.")
    for r in assets:
        L.append(f"- **Placebo asset {r['case']}**: net Sharpe {_f(r['sharpe_net'])} (t {_f(r['t_pnl'])}, {r['n_trades']} trades), "
                 f"p = {_f(r['p_decision'], 4)}. {r['verdict']}.")
    for r in control:
        L.append(f"- **Control (the real pair under the same daily-open fills and costs)**: net Sharpe {_f(r['sharpe_net'])} "
                 f"(t {_f(r['t_pnl'])}, {r['n_trades']} trades). Compare it with the placebo assets above.")
    for r in not_run:
        L.append(f"- **{r['case']}: NOT RUN** -- {r['note']}.")
    L.append("")
    if not placebos:
        L.append("No placebo produced a result in this run.")
    elif warn:
        L.append(f"**WARNING: {len(warn)} of {len(placebos)} placebo(s) show an edge** ({', '.join(r['case'] for r in warn)}). "
                 "Pre-registered reading: an edge that survives a placebo is a warning sign about the method (look-ahead, "
                 "a common market factor, or the timing rule), not good news. Investigate before quoting any primary result.")
    else:
        L.append(f"None of the {len(placebos)} placebo(s) shows an edge (net Sharpe above zero AND p < {ALPHA}), as pre-registered. "
                 "That is reassuring about the method; it does not prove the primary result is real (results/conf_c5_power.md "
                 "says what this sample size cannot detect).")

    cols = ["part", "case", "n_trades", "sharpe_net", "mean_pnl_bp", "t_pnl", "null_mean", "null_p50", "null_p95",
            "p_shift", "p_shift_enum", "p_decision", "verdict"]
    L += ["", "## All cases", "", md_table(ok.to_dict("records"), cols, 3), "",
          "`sharpe_net` = net Sharpe (daily, sqrt(252), Step 3 primary cost model) over the pool's session span; `mean_pnl_bp` / "
          "`t_pnl` = mean and t statistic of the per-trade net P&L (|weight| x net return, basis points of the base "
          "notional). `null_*` = the shifted-signal distribution of net Sharpe; `p_shift` = (1 + #{draws >= real}) / "
          f"{n_draws + 1:,} (draws + 1); "
          "`p_shift_enum` = the same over the distinct shifts, each used once; `p_decision` = the larger of the two.", ""]
    if airport:
        a = airport[0]
        L += ["## Placebo airports in detail", "",
              f"Signal `{PLACEBO_AIRPORT_COLUMN}` (year-over-year change in private operations at TEB and PBI, FAA OPSNET) goes "
              "through Sleeve A's own builder (`src/lib/sleeves.build_sleeve_A`): expanding z-score (12 months minimum), clipped at "
              "+/-2, with the same primary regime mask (its months are not traded and stay out of the z-score history). "
              f"{a['note']}. Correlation of the placebo weights with the real Sleeve-A weights "
              f"over the same months: {_f(a['corr_with_real_weights'])}. The real Sleeve-A signal is never read.", ""]
    if assets or control:
        L += ["## Placebo assets in detail", "",
              "The real Sleeve-A trades (same signal months, timing, weights) are run on pairs unrelated to Las Vegas jets, "
              "beta-neutral against SPY (the hedge ratio comes from the 252 sessions before entry, as in the project's SPY "
              "variant). XLY, HLT, MAR and SPY have no 1-minute bars, so every leg of these runs (and of the control) fills at "
              "the next session's daily open; the control repeats the real MGM+WYNN vs RRR+BYD pair under that same rule.", ""]
    L += ["## Caveats", "",
          "- **Circular shifts are indicative, not exact.** Wrapping the end of the sample onto its start creates a seam, and a "
          "published simulation study found cyclic-permutation tests can reject a true null more often than the nominal "
          "rate (Yuan & Shou 2024). With T traded months there are only T - 11 distinct shifts of at least 6 months, so the 1,000 "
          "draws repeat; the verdicts use the larger of the Monte Carlo and the exact-enumeration p-value." + calibration_sentence("shift"),
          f"- **A placebo that shows no edge is weak evidence.** With {count_range(r['n_trades'] for r in placebos)} trades most true "
          "Sharpes below about 1 would not be flagged either (results/conf_c5_power.md); a quiet placebo mostly rules out gross method errors.",
          "- **The placebos are not independent of each other** (they share the Sleeve-A signal months and, for the airport "
          "placebo, the very same return paths).",
          "- **Execution differs for placebo assets** (daily-open fills; 3 bp default half-spread); the control row is there to "
          "show how much that alone moves the real pair.", ""]
    if notes:
        L += ["## Data notes", ""] + [f"- {n}" for n in notes] + [""]
    L += ["## Methods and citations (accessed 2026-10-03)", "",
          "- Negative controls / placebo logic: Lipsitch, M., Tchetgen Tchetgen, E. & Cohen, T. (2010), \"Negative controls: a tool "
          "for detecting confounding and bias in observational studies,\" *Epidemiology* 21(3), 383-388, "
          "https://doi.org/10.1097/EDE.0b013e3181d61eeb.",
          "- p-value with the +1 correction: Phipson, B. & Smyth, G.K. (2010), *Statistical Applications in Genetics and Molecular "
          "Biology* 9(1), Article 39, https://doi.org/10.2202/1544-6115.1585; North, B.V., Curtis, D. & Sham, P.C. (2002), "
          "*American Journal of Human Genetics* 71(2), 439-441, https://doi.org/10.1086/341527.",
          "- Cyclic-permutation caveat: Yuan, A.E. & Shou, W. (2024), \"A rigorous and versatile statistical test for correlations "
          "between stationary time series,\" *PLOS Biology* 22(8), e3002758, https://doi.org/10.1371/journal.pbio.3002758. "
          "Non-wrapping shift test: Harris, K.D. (2020), \"A Shift Test for Independence in Generic Time Series,\" arXiv:2012.06862, "
          "https://arxiv.org/abs/2012.06862.",
          "- Data: FAA OPSNET, Airport Operations Standard Report (https://aspm.faa.gov/opsnet/sys/) for tebpbi_control_yoy; "
          "Yahoo! Finance via the yfinance package (https://finance.yahoo.com/) for XLY, SPY, HLT, MAR and the casino names "
          "(both listed in docs/SOURCES.md).", "",
          "## What was read", "",
          "Step 2's Sleeve configs and trade builders, the real engine and price store, Step 3's primary cost model, "
          "`data/model_data.csv` (development months; for the placebo airport only the columns month, opsnet_public, ngcb_public "
          f"and {PLACEBO_AIRPORT_COLUMN}), `data/ohlcv_daily.csv` and the HLT/MAR cache (dates <= {DEV_END}). No 2025+ signal, trade "
          "or price is used." + (f" Compute: {seconds:.0f} s." if seconds == seconds else ""), ""]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path


def _log_rows(table: pd.DataFrame, log_run_fn: Callable, source: str = "free") -> int:
    """One runs.csv row per case that ran. The Sharpe is deliberately NOT put in the `sharpe` column: a
    confidence check must never count as a strategy trial in n_trials_from_runs()."""
    n = 0
    for r in table[table["status"] == "ok"].to_dict("records"):
        used = source if r["part"] in ("timing_shuffle", "placebo_airport") else "free"      # asset runs: always daily opens
        variant = {"timing_shuffle": f"c2_timing_shuffle_{r['case']}", "placebo_airport": "c2_placebo_airport_tebpbi",
                   "placebo_asset": f"c2_placebo_asset_{r['case']}", "control": f"c2_control_{r['case']}"}[r["part"]]
        log_run_fn(step="confidence", sleeve=r["sleeve"], variant=variant,
                   params={"part": r["part"], "signal": r["signal"], "legs": r["legs"], "n_draws": r["n_draws"],
                           "min_shift": r["min_shift"], "seed": r["seed"], "exec_source": used},
                   sample="dev", metrics={"n_trades": int(r["n_trades"])}, primary=False,
                   notes=(f"C2 {r['part']} ({r['case']}): net Sharpe {r['sharpe_net']:.3f}, t(pnl) {r['t_pnl']:.2f}; shift p = "
                          f"{r['p_shift']:.4f} (exact {r['p_shift_enum']:.4f}); {r['verdict']}; {used} prices. "
                          f"See results/{OUT_MD.stem}{out_paths(source)['suffix']}.md."))
        n += 1
    return n


def main(argv=None, *, backend: Optional[Backend] = None, out_dir: Optional[Path] = None,
         results_dir: Optional[Path] = None, log_run_fn: Optional[Callable] = None,
         daily_frame: Optional[pd.DataFrame] = None, fetch_fn: Optional[Callable] = None,
         store_factory: Optional[Callable] = None) -> Optional[pd.DataFrame]:
    parser = argparse.ArgumentParser(description="C2: placebo airports, placebo assets, circular-shift timing shuffle.")
    parser.add_argument("--dry-run", action="store_true", help="list the plan; run nothing")
    parser.add_argument("--no-log", action="store_true", help="do not append rows to results/runs.csv")
    parser.add_argument("--skip-assets", action="store_true", help="timing shuffle and placebo airports only")
    parser.add_argument("--calibrate", action="store_true",
                        help="synthetic only: false-positive rates of the shuffle and shift tests (about 2 minutes)")
    parser.add_argument("--n-shifts", type=int, default=N_SHIFTS)
    parser.add_argument("--min-shift", type=int, default=MIN_SHIFT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--source", choices=("free", "databento"), default="free",
                        help="price source for the primary-sleeve runs: free daily opens (headline, default) or Databento minute fills")
    args = parser.parse_args(argv)
    paths = out_paths(args.source)
    md_name = f"{OUT_MD.stem}{paths['suffix']}.md"

    if args.calibrate:
        print("False-positive rate at a nominal 5% when weights and returns are independent AR(1) series (synthetic):")
        with limit_threads():
            for rho in (0.0, 0.5, 0.8):
                r = simulate_size(rho)
                print(f"  rho={rho}: shuffle test {r['shuffle']:.3f} | circular shift, Monte Carlo {r['shift_mc']:.3f} | "
                      f"circular shift, exact enumeration {r['shift_enum']:.3f}   ({r['reps']} replicates, {r['trades']} trades)")
        return None

    if args.dry_run:
        print(f"C2 plan (development sample only):\n  (c) timing shuffle: {', '.join(PRIMARY_SLEEVES)}; {args.n_shifts:,} random circular "
              f"shifts of at least {args.min_shift} months each (seed {args.seed})\n  (a) placebo airports: {PLACEBO_AIRPORT_COLUMN} as the "
              "Sleeve-A signal (re-weights the cached Sleeve-A paths)\n  (b) placebo assets: "
              + "; ".join(f"{n} = {_legs_text(s)}" for n, s in PLACEBO_ASSETS.items())
              + f"; control = {_legs_text(CONTROL_CASE[1])} (daily-open fills)\n  outputs: {paths['tables'] / OUT_CSV.name}, "
              f"{paths['tables'] / OUT_SHIFTS_CSV.name}, {RESULTS / md_name}")
        return None

    t0 = time.time()
    backend = backend if backend is not None else default_backend(args.source)
    print("C2 falsification tests -- development sample only ...")
    with limit_threads():
        table, draws, notes = run_c2(backend, n_shifts=args.n_shifts, min_shift=args.min_shift, seed=args.seed,
                                     include_assets=not args.skip_assets, daily_frame=daily_frame, fetch_fn=fetch_fn,
                                     store_factory=store_factory)
    out_dir = Path(out_dir) if out_dir is not None else paths["tables"]
    results_dir = Path(results_dir) if results_dir is not None else RESULTS
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / OUT_CSV.name, index=False)
    draws.to_csv(out_dir / OUT_SHIFTS_CSV.name, index=False)
    md_path = write_markdown(table, notes, results_dir / md_name, seconds=time.time() - t0, source=args.source)
    print(f"Wrote {out_dir / OUT_CSV.name}\nWrote {out_dir / OUT_SHIFTS_CSV.name}\nWrote {md_path}")
    if not args.no_log:
        if log_run_fn is None:
            from src.lib.runlog import log_run as log_run_fn
        print(f"Logged {_log_rows(table, log_run_fn, args.source)} rows to results/runs.csv (step=confidence).")
    print(f"Done in {time.time() - t0:.0f} s.")
    return table


if __name__ == "__main__":
    main()
