"""
step5_correlation_sweep.py -- Step 5 correlation-sweep engine (notes/ANALYSIS_PLAN.md "Step 5" +
"OWNER DIRECTIVE -- VEGAS FOCUS"). Builds X (signals) and Y (targets), then calls
src.lib.sweep.sweep() to compute, for every (signal, target, lag), Pearson r / Spearman rho / N /
p / BH-q / a block-bootstrap CI / split-half stability.

THIS IS EXPLORATORY, DATA-MINED ANALYSIS -- not the pre-registered primary spec (HANDOFF sleeves).
Every row in the output is labelled data_mined=True so any signal later promoted out of this sweep
gets an overfitting haircut (Deflated Sharpe Ratio / PBO) before being trusted, per
notes/ANALYSIS_PLAN.md "Overfitting controls".

Scope rules respected here (see notes/OWNER_DIRECTIVES.md, HANDOFF.md, docs/DECISIONS.md):
  - DEVELOPMENT SAMPLE ONLY, decision D20 ("DEV/HOLDOUT BOUNDARY", supersedes D8): the WHOLE
    window used -- entry through exit for a trade, the release date for a descriptive print, and
    a factor's own `<col>__public` date -- must be <= 2024-12-31. (D8 only checked a trade's
    ENTRY; that was a leak D20 closed, since a Nov/Dec-2024 trade's EXIT or a Dec-2024 factor's
    public date can land in Jan 2025.) Three places enforce this, each dropping the value AND its
    timestamp to NaN/NaT before the sweep ever sees it, rather than relying on a downstream
    filter: build_tradeable_targets()/_make_target() (entry OR exit after 2024-12-31 -> NaN),
    build_descriptive_targets() (that target month's own ngcb_public after 2024-12-31 -> NaN), and
    main() itself (any X cell whose public_date is after 2024-12-31 -> NaN, for every target type).
    Rows/cells dropped only because of the D20 (not D8) part of this rule are counted and reported
    in results/checkpoint_sweep.md as `straddles_holdout`. The 2025+ holdout itself (trading on
    signals dated 2025+) is never touched.
  - COVID months (2020-03..2022-06) are excluded from every correlation, and so are the 12 months
    after them (2022-07..2023-06, covid_base_flag): their year-over-year values compare with a COVID
    month, so every series that dipped in COVID jumps together there.
  - Vegas-only signals: the "vegas_jets" category is the aviation columns in model_data.csv (+ a
    casino-plane index, if that file exists yet -- see CASINO_JET_INDEX_PATH below). Everything
    else is a draw_away / vegas_demand / macro_wealth / market_control factor or control, never a
    second geography's own trading signal.
  - No look-ahead: tradeable targets only ever use a signal value once src.lib.sweep has checked
    (inside sweep()) that the signal's `<col>__public` date is before that target's decision
    day. Descriptive (gaming-print) targets are never tradeable regardless of lag, so they carry
    the note "descriptive, not tradeable" instead.
  - This script only reads src/lib/calendar.py and src/lib/signals.py (read-only, per the handoff
    rules) and never imports engine.py / prices.py / costs.py / metrics.py -- prices are read
    directly from data/prices_daily.csv here.

Outputs (this job owns these paths):
  results/tables/corr_sweep.csv              -- every cell
  results/tables/corr_sweep_top.csv          -- |r| ranked, q_bh < 0.10 & split-half same sign
  results/tables/corr_sweep_factor_categories.csv -- audit trail: every signal's category + why
  results/plots/corr_sweep_<category>_<target>.png -- heatmaps (signal x lag), by category
  results/checkpoint_sweep.md                -- multiple-testing warning + what-survives summary
  one row appended to results/runs.csv (src.lib.runlog.log_run)

Run: python -m src.step5_correlation_sweep
"""
from __future__ import annotations

import os
import sys
import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import DATA, PLOTS, TABLES, RESULTS, COVID_START, COVID_END, DEV_END
from src.lib import calendar as cal
from src.lib.sweep import sweep, DEFAULT_MIN_N_CORR
from src.lib.runlog import log_run

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

DEV_END_MONTH = pd.Period(DEV_END, "M")          # 2024-12
DEV_END_TS = pd.Timestamp(DEV_END)                # 2024-12-31, the D8 entry-date cutoff
LAGS = range(-2, 7)                               # k = -2 .. +6 (X at t-k)
N_JOBS = 6                                        # owner rule: joblib n_jobs <= 6
MIN_N = 12

# GPU SWEEP PASS (notes/ANALYSIS_PLAN.md): exact permutation p-value, B=100,000 replications per
# eligible cell -- the resolution the owner's plan asks for (1/(100_000+1) ~ 1e-5, fine enough to
# matter for BH-FDR across tens of thousands of cells). This is the expensive Monte Carlo step
# (see results/tables/compute_benchmark_sweep.csv for measured GPU vs CPU seconds) -- an earlier,
# smaller run can be done by setting the SWEEP_N_PERM environment variable instead of editing this
# file (e.g. `SWEEP_N_PERM=2000 python -m src.step5_correlation_sweep` for a quick validation pass);
# the committed default is the full, pre-registered 100,000 used for the real reported sweep.
N_PERM = int(os.environ.get("SWEEP_N_PERM", 100_000))
USE_GPU = os.environ.get("SWEEP_USE_GPU", "1") != "0"  # set SWEEP_USE_GPU=0 to force the CPU path

# If/when the casino-plane ML index or a future online-gambling path lands at these spots, this
# script picks them up automatically next run (owner's instruction) -- no other edit needed.
CASINO_JET_INDEX_PATH = DATA / "casino_plane" / "casino_jet_index_monthly.csv"
ONLINE_GAMBLING_PATH = DATA / "factors" / "online_gambling_monthly.csv"

CORE = ["MGM", "WYNN"]
HEDGE = ["RRR", "BYD"]

# -------------------------------------------------------------------------------------------
# 1. Vegas-jets signals (model_data.csv aviation columns) -- the only primary-spec signal family.
# -------------------------------------------------------------------------------------------
VEGAS_JETS_OPSNET = ["vegas_yoy", "excess_natl", "natl_control_yoy"]
VEGAS_JETS_TFMSC = [
    "excess_tebpbi", "bizjet_yoy", "bizjet_excess_natl", "longrange_yoy", "longrange_excess_natl",
    "lr_share", "lr_share_chg", "foreign_arrivals_total", "foreign_bizjet_arrivals",
    "foreign_longrange_arrivals",
]
VEGAS_JETS_COLS = VEGAS_JETS_OPSNET + VEGAS_JETS_TFMSC

GAMING_YOY_COLS = [
    "bacc_handle_yoy", "bacc_win_yoy", "slot_handle_yoy", "slot_win_yoy",
    "nonbacc_table_handle_yoy", "strip_total_win_yoy",
]


def load_model_data() -> pd.DataFrame:
    md = pd.read_csv(DATA / "model_data.csv")
    md["month"] = pd.PeriodIndex(md["month"], freq="M")
    md = md.set_index("month").sort_index()
    for c in ["opsnet_public", "tfmsc_live_public", "tfmsc_conservative_public", "ngcb_public"]:
        md[c] = pd.to_datetime(md[c])
    return md


def build_vegas_jets(md: pd.DataFrame):
    """X columns + their public-date columns, from model_data.csv aviation fields."""
    x = md[VEGAS_JETS_COLS].copy()
    pub = pd.DataFrame(index=md.index)
    for c in VEGAS_JETS_OPSNET:
        pub[c] = md["opsnet_public"]
    for c in VEGAS_JETS_TFMSC:
        pub[c] = md["tfmsc_live_public"]  # "live" ADS-B timing assumption (ANALYSIS_PLAN Sleeve B(i));
        # tfmsc_conservative_public (31 days after month end) is the documented robustness alternative.
    cat = {c: "vegas_jets" for c in VEGAS_JETS_COLS}
    basis = {c: "model_data.csv aviation column (HANDOFF dictionary)" for c in VEGAS_JETS_COLS}
    return x, pub, cat, basis


# -------------------------------------------------------------------------------------------
# 2. Internet factor library (data/factors_monthly.csv) -- categorised per the owner's mapping:
#      lvcva_*/airport_* -> vegas_demand, macau_* and online/igaming -> draw_away,
#      FRED macro & luxury/wealth -> macro_wealth, market returns -> market_control.
#    factor_catalog.csv has no literal "category" column, but its own `description` field already
#    tags every mkt_* ticker as "casino ticker" / "Macau-exposed ticker" / "market/macro ticker" /
#    "Macro indicator level: ..." -- that IS used as "its catalog category" per the task. Anything
#    left (extra_* tickers) gets one explicit, documented override below; every assignment is
#    written to results/tables/corr_sweep_factor_categories.csv for review.
# -------------------------------------------------------------------------------------------

# extra_<TICKER>_{level,mret,yoy}: tickers with no catalog-description hint, classified by hand.
_EXTRA_MACRO_WEALTH = {
    "BTC-USD",   # speculative wealth / risk-sentiment proxy
    "CFR.SW", "MC.PA", "RMS.PA",  # Richemont / LVMH / Hermes -- luxury-goods wealth proxies
    "EMBJ", "GD", "TXT", "UP",    # Embraer / General Dynamics-Gulfstream / Textron-Cessna / Wheels Up
    # -- national/global private-jet-INDUSTRY stocks, not a Vegas traffic measure -> macro proxy
    "HLT", "MAR",  # global hotel chains -- general travel/leisure demand, not Vegas-specific
    "broad_dollar_index", "chicago_fed_nfci", "continued_claims", "cpi_all_urban",
    "housing_starts", "jet_fuel_gulf_coast", "pce", "retail_sales", "tsa_checkpoint_travelers",
}
_EXTRA_MARKET_CONTROL = {
    "GLPI", "VICI",              # national gaming REITs -- tradable sector/real-asset control
    "HKD=X", "KRW=X", "SGD=X",   # Asian FX -- market risk factors
    "^KS11", "^N225",            # foreign equity indices
    "sp500_index",               # literally "the market" (FRED-sourced duplicate of mkt_SPY)
}


def _categorize_catalog_factor(name: str, desc: str):
    d = str(desc)
    if name.startswith("online_") or d.startswith("Online-gambling"):
        # Online-gambling usage (NJ DGE iGaming / online sports betting, AGA quarterly figures) is the
        # owner's "online = online gambling" directive (OWNER_DIRECTIVES 01:40): a DRAW-AWAY factor, i.e.
        # a substitute for visiting Vegas. src/step0u_factor_library.py merged these into
        # data/factors_monthly.csv as `online_<name>` (DECISIONS D16, closed 08:11) and every catalog
        # description starts "Online-gambling draw_away factor ...", so without this rule they would land
        # in 'uncategorized'.
        return "draw_away", "catalog description: Online-gambling draw_away factor (owner directive; merged into the library by step0u)"
    if d.startswith("Macau-exposed ticker"):
        return "draw_away", "catalog description: Macau-exposed ticker (Asian baccarat-whale draw-away)"
    if d.startswith("casino ticker"):
        if any(t in name for t in ("PENN", "CHDN")):
            return "draw_away", "catalog description: casino ticker; regional/sports-betting-&-racing competitor (owner directive)"
        return "market_control", ("catalog description: casino ticker; core/Vegas trading-universe name "
                                   "used as a market/exposure control -- correlating it with hedged-return "
                                   "targets built from the same names is partly circular for lag 0, flagged")
    if d.startswith("market/macro ticker"):
        return "market_control", "catalog description: market/macro ticker"
    if d.startswith("Macro indicator level:"):
        return "macro_wealth", "catalog description: FRED macro indicator"
    if name.startswith("lvcva_"):
        return "vegas_demand", "task mapping rule: lvcva_* -> vegas_demand"
    if name.startswith("airport_"):
        return "vegas_demand", "task mapping rule: airport_* -> vegas_demand (Harry Reid Intl traffic)"
    if name.startswith("macau_"):
        return "draw_away", "task mapping rule: macau_* -> draw_away"
    if name.startswith("extra_"):
        body = name[len("extra_"):]
        for suf in ("_level", "_mret", "_yoy"):
            if body.endswith(suf):
                body = body[: -len(suf)]
                break
        if body in _EXTRA_MACRO_WEALTH:
            return "macro_wealth", f"manual override: extra_{body} is a luxury/wealth/private-aviation-industry/travel proxy"
        if body in _EXTRA_MARKET_CONTROL:
            return "market_control", f"manual override: extra_{body} is a tradable market/sector/FX control"
        return "uncategorized", f"extra_{body}: not in either override list -- needs manual review"
    return "uncategorized", "no rule matched -- needs manual review"


def build_factor_library():
    fm = pd.read_csv(DATA / "factors_monthly.csv")
    fm["month"] = pd.PeriodIndex(pd.to_datetime(fm["month"]), freq="M")
    fm = fm.set_index("month").sort_index()
    factor_cols = [c for c in fm.columns if not c.endswith("__public")]
    for c in factor_cols:
        pub_col = c + "__public"
        if pub_col in fm.columns:
            fm[pub_col] = pd.to_datetime(fm[pub_col])

    catalog = pd.read_csv(DATA / "factor_catalog.csv").set_index("factor")["description"].to_dict()

    cat, basis = {}, {}
    keep_cols, dropped_empty = [], []
    for c in factor_cols:
        numeric = pd.to_numeric(fm[c], errors="coerce")  # defensive: factors_monthly.csv is owned by
        # another job and may change; a non-numeric cell becomes NaN here rather than crashing the sweep.
        if numeric.notna().sum() == 0:
            dropped_empty.append(c)  # entirely empty column (e.g. Macau visitor counts never filled
            continue                 # in for this run) -- not usable as a signal, so it is dropped.
        fm[c] = numeric
        keep_cols.append(c)
        c_cat, c_basis = _categorize_catalog_factor(c, catalog.get(c, ""))
        cat[c] = c_cat
        basis[c] = c_basis
    # Record every dropped column in the audit trail too (category 'dropped_empty', never a signal
    # in X_df) so the checkpoint doesn't silently omit them -- they are a real, documented count.
    for c in dropped_empty:
        cat[c] = "dropped_empty"
        basis[c] = "entirely empty in data/factors_monthly.csv (0 numeric values) -- excluded from the sweep"

    x = fm[keep_cols].copy()
    pub = pd.DataFrame(index=fm.index)
    for c in keep_cols:
        pub_col = c + "__public"
        pub[c] = pd.to_datetime(fm[pub_col], errors="coerce") if pub_col in fm.columns else pd.NaT
    return x, pub, cat, basis


def _library_has_online_block() -> bool:
    """True when data/factors_monthly.csv already carries the online-gambling factors, i.e. columns
    named `online_<name>` (merged in by src/step0u_factor_library.py since DECISIONS D16 was closed)."""
    try:
        header = pd.read_csv(DATA / "factors_monthly.csv", nrows=0).columns   # header only: cheap
    except Exception:
        return False
    return any(str(c).startswith("online_") for c in header)


def build_online_gambling():
    """data/factors/online_gambling_monthly.csv -- the standalone file, read directly ONLY as a fallback
    for an older factor library that has not been re-assembled yet (per the task's instruction to
    include it if present). Already tagged category='draw_away' in the file itself.

    Once step0u has merged it into factors_monthly.csv (columns `online_<name>`, picked up by
    build_factor_library() and labelled draw_away there), this returns nothing: loading the standalone
    file as well would put the SAME series into the sweep twice under two names (`nj_igaming_win` and
    `online_nj_igaming_win`) and double count them in the Benjamini-Hochberg family.
    """
    if not ONLINE_GAMBLING_PATH.exists() or _library_has_online_block():
        return None, None, {}, {}
    og = pd.read_csv(ONLINE_GAMBLING_PATH)
    og["month"] = pd.PeriodIndex(pd.to_datetime(og["month"]), freq="M")
    og = og.set_index("month").sort_index()
    meta_cols = {"category", "source"}  # non-numeric bookkeeping columns, never signals
    candidate_cols = [c for c in og.columns if not c.endswith("__public") and c not in meta_cols]
    cat, basis, keep = {}, {}, []
    for c in candidate_cols:
        numeric = pd.to_numeric(og[c], errors="coerce")
        # Anything that isn't actually numeric (e.g. the text column `nj_release_date_type`,
        # values 'actual'/'rule') is metadata, not a signal -- skip it rather than crash/corrupt.
        # A column that parses as numeric but is entirely empty (e.g. `nv_mobile_sports_share`,
        # not yet populated for this run) is likewise not usable. Both cases are recorded in the
        # audit trail (category 'dropped_nonnumeric' / 'dropped_empty') rather than silently vanishing.
        if numeric.notna().sum() == 0:
            is_text = og[c].dropna().apply(lambda v: not isinstance(v, (int, float))).any()
            cat[c] = "dropped_nonnumeric" if is_text else "dropped_empty"
            basis[c] = ("text/metadata column, not a numeric signal" if is_text
                        else "entirely empty in data/factors/online_gambling_monthly.csv -- excluded from the sweep")
            continue
        og[c] = numeric
        keep.append(c)
        cat[c] = str(og["category"].dropna().iloc[0]) if og["category"].notna().any() else "draw_away"
        basis[c] = "data/factors/online_gambling_monthly.csv own 'category' column (draw_away: iGaming/sports-betting substitute for Vegas visits)"
    x = og[keep].copy()
    pub = pd.DataFrame(index=og.index)
    for c in keep:
        pub_col = c + "__public"
        pub[c] = pd.to_datetime(og[pub_col], errors="coerce") if pub_col in og.columns else pd.NaT
    return x, pub, cat, basis


def build_casino_jet_index(md: pd.DataFrame):
    """Auto-include data/casino_plane/casino_jet_index_monthly.csv the moment it exists (owner:
    "if not, the script must include them automatically on the next run"). Not present as of this
    run -- see results/checkpoint_sweep.md. If/when present with no own `<col>__public` column,
    this falls back to opsnet_public(t) (the index would be built from OPSNET/TFMSC-timed inputs,
    so that is the conservative, documented assumption -- re-check once the real file exists).

    LOOK-AHEAD: every column without "apriori" in its name uses weights learned on sample weeks of
    2019-2024. Its values could not be known before the last of those weeks, i.e. before the first
    month that the file's own `lookahead_flag` calls "after_training_clean", so no earlier public
    date is passed on, and the audit text ("basis") carries the mark.
    """
    if not CASINO_JET_INDEX_PATH.exists():
        return None, None, {}, {}
    ci = pd.read_csv(CASINO_JET_INDEX_PATH)
    ci["month"] = pd.PeriodIndex(pd.to_datetime(ci["month"]), freq="M")
    ci = ci.set_index("month").sort_index()
    flagged = "lookahead_flag" in ci.columns
    clean = ci.index[ci["lookahead_flag"] == "after_training_clean"] if flagged else ci.index[:0]
    candidate_cols = [c for c in ci.columns if not c.endswith("__public")]
    cat, basis, value_cols = {}, {}, []
    for c in candidate_cols:
        numeric = pd.to_numeric(ci[c], errors="coerce")
        if numeric.notna().sum() == 0:
            continue
        ci[c] = numeric
        value_cols.append(c)
        cat[c] = "vegas_jets"
        basis[c] = "data/casino_plane/casino_jet_index_monthly.csv (auto-included)"
        if "apriori" not in c:
            basis[c] += "; LOOK-AHEAD: weights learned on sample weeks of 2019-2024 (lookahead_flag in the file)"
    x = ci[value_cols].copy()
    pub = pd.DataFrame(index=ci.index)
    for c in value_cols:
        pub_col = c + "__public"
        pub[c] = (pd.to_datetime(ci[pub_col], errors="coerce") if pub_col in ci.columns
                  else md["opsnet_public"].reindex(ci.index))
        if "apriori" not in c and flagged:
            # no clean month at all: the weights are newer than the whole file, so no value ever counts as public
            pub[c] = pub[c].clip(lower=clean[0].start_time) if len(clean) else pd.NaT
    return x, pub, cat, basis


# -------------------------------------------------------------------------------------------
# 3. Descriptive targets: gaming YoY prints, hold_luck, and past-only "surprises".
# -------------------------------------------------------------------------------------------
def build_descriptive_targets(md: pd.DataFrame):
    y = pd.DataFrame(index=md.index)
    for c in GAMING_YOY_COLS:
        y[c] = md[c]
    y["hold_luck"] = md["hold_luck"]
    for c in GAMING_YOY_COLS:
        trailing_mean = md[c].shift(1).rolling(12, min_periods=12).mean()  # past-only, excludes month t
        y[f"surprise_{c.replace('_yoy', '')}"] = md[c] - trailing_mean

    # D20 (docs/DECISIONS.md; supersedes D8): dev sample = the WHOLE window used is <= 2024-12-31.
    # A descriptive target's own release (the NGCB print, ngcb_public(t)) IS that window's end --
    # a month whose NGCB release falls in 2025 (or is unknown) straddles the holdout boundary and
    # must be dropped here too, not just for the tradeable targets. As of this run that is exactly
    # 2024-11 (NGCB out 2025-01-10) and 2024-12 (NGCB out 2025-01-30).
    holdout_release = md["ngcb_public"].isna() | (md["ngcb_public"] > DEV_END_TS)
    n_straddle_months = int(holdout_release.reindex(y.index, fill_value=True).sum())
    y.loc[holdout_release.reindex(y.index, fill_value=True)] = np.nan

    target_type = {c: "descriptive" for c in y.columns}
    y.attrs["straddles_holdout_months"] = n_straddle_months
    y.attrs["straddles_holdout_cells"] = n_straddle_months * y.shape[1]
    return y, target_type


# -------------------------------------------------------------------------------------------
# 4. Tradeable targets: hedged EW(MGM,WYNN) vs EW(RRR,BYD) returns over three windows, + MGM-only
#    / WYNN-only versions of the Sleeve-A window. Prices from data/prices_daily.csv (read directly
#    -- src/lib/prices.py is off-limits per the handoff rules).
# -------------------------------------------------------------------------------------------
def load_prices() -> pd.DataFrame:
    px = pd.read_csv(DATA / "prices_daily.csv", parse_dates=["date"]).set_index("date").sort_index()
    return px


def _price(px: pd.DataFrame, date, ticker) -> float:
    if date is None or pd.isna(date):
        return np.nan
    date = pd.Timestamp(date).normalize()
    if date not in px.index or ticker not in px.columns:
        return np.nan
    v = px.loc[date, ticker]
    return float(v) if pd.notna(v) else np.nan


def _leg_return(px, entry, exit_, tickers) -> float:
    rets = []
    for t in tickers:
        p0, p1 = _price(px, entry, t), _price(px, exit_, t)
        if np.isnan(p0) or np.isnan(p1) or p0 == 0:
            return np.nan
        rets.append(p1 / p0 - 1.0)
    return float(np.mean(rets))


def _make_target(px: pd.DataFrame, win: pd.DataFrame, entry_col: str, exit_col: str,
                  long_tickers: list, short_tickers: list, dev_end_ts: pd.Timestamp):
    """Build one hedged-return target column + its decision_time, then apply D20 (docs/DECISIONS.md;
    supersedes D8): dev sample = the WHOLE trade window -- entry AND exit -- is <= dev_end_ts. The
    old D8 rule only checked the entry, which let a trade whose EXIT used 2025 prices leak into the
    dev-only sweep (e.g. a Nov-2024 Sleeve-A trade enters 2024-12-23 but exits 2025-01-13, after the
    Jan-2025 NGCB release). Both the value and the decision_time are set to NaN/NaT whenever either
    end of the window falls after dev_end_ts. Returns the count of rows that straddle the boundary
    (entry <= dev_end_ts < exit) -- a window that was otherwise dev-sample-eligible except for its
    exit -- for the D20 'straddles_holdout' reporting requirement.
    """
    entry_s, exit_s = win[entry_col], win[exit_col]
    vals = pd.Series(
        [
            _leg_return(px, e, x, long_tickers) - _leg_return(px, e, x, short_tickers) if pd.notna(e) else np.nan
            for e, x in zip(entry_s, exit_s)
        ],
        index=win.index, dtype=float,
    )
    dec_s = entry_s.copy()
    holdout_entry = (entry_s > dev_end_ts).fillna(False)
    holdout_exit = (exit_s > dev_end_ts).fillna(False)
    holdout_window = holdout_entry | holdout_exit  # D20: either end in 2025+ -> holdout
    straddles = (~holdout_entry) & holdout_exit  # entry in dev, exit in holdout -- the new D20 drop
    n_straddle = int((straddles & vals.notna()).sum())
    vals[holdout_window] = np.nan
    dec_s[holdout_window] = pd.NaT
    return vals, dec_s, n_straddle


def build_tradeable_targets(md: pd.DataFrame, px: pd.DataFrame):
    rows = []
    for t, row in md.iterrows():
        opsnet_pub, ngcb_pub = row["opsnet_public"], row["ngcb_public"]
        if pd.isna(opsnet_pub) or pd.isna(ngcb_pub):
            continue

        # (a) Sleeve-A window: close of session after opsnet_public(t) -> close of session after ngcb_public(t)
        entry_a = cal.next_trading_day(opsnet_pub, include_self=False)
        exit_a = cal.next_trading_day(ngcb_pub, include_self=False)
        if exit_a <= entry_a:
            entry_a = exit_a = pd.NaT  # "skip if exit <= entry" (ANALYSIS_PLAN Step 2)

        # (b) NGCB release window: close(R-1) -> close(R+1)
        R = cal.next_trading_day(ngcb_pub, include_self=True)
        entry_b = cal.prev_trading_day(R, include_self=False)
        exit_b = cal.next_trading_day(R, include_self=False)

        # (c) next calendar month hedged return: last session of month t -> last session of month t+1
        entry_c = cal.prev_trading_day(t.end_time, include_self=True)
        nxt = (t + 1)
        exit_c = cal.prev_trading_day(nxt.end_time, include_self=True)

        rows.append(dict(
            month=t,
            entry_a=entry_a, exit_a=exit_a,
            entry_b=entry_b, exit_b=exit_b,
            entry_c=entry_c, exit_c=exit_c,
        ))
    win = pd.DataFrame(rows).set_index("month")

    y = pd.DataFrame(index=win.index)
    dec = pd.DataFrame(index=win.index)

    # D20 (docs/DECISIONS.md; supersedes D8): dev sample = the WHOLE trade window -- entry AND
    # exit -- is <= 2024-12-31, applied inside _make_target for every one of the five tradeable
    # targets below. A target whose entry OR exit is in 2025 is a holdout-era trade and must not be
    # used to compute a dev-sample correlation; n_straddle counts rows that would have passed the
    # old D8 (entry-only) rule but are now correctly dropped because the EXIT used 2025 prices.
    n_straddle_total = 0
    for col, entry_col, exit_col, longs in [
        ("hedged_sleeveA", "entry_a", "exit_a", CORE),
        ("hedged_ngcb_window", "entry_b", "exit_b", CORE),
        ("hedged_next_month", "entry_c", "exit_c", CORE),
        ("hedged_sleeveA_mgm", "entry_a", "exit_a", ["MGM"]),
        ("hedged_sleeveA_wynn", "entry_a", "exit_a", ["WYNN"]),
    ]:
        y[col], dec[col], n_straddle = _make_target(px, win, entry_col, exit_col, longs, HEDGE, DEV_END_TS)
        n_straddle_total += n_straddle

    target_type = {c: "tradeable" for c in y.columns}
    y.attrs["straddles_holdout_rows"] = n_straddle_total
    return y, dec, target_type


# -------------------------------------------------------------------------------------------
# 5. Assemble, run, and write outputs.
# -------------------------------------------------------------------------------------------
def make_heatmaps(df: pd.DataFrame):
    PLOTS.mkdir(parents=True, exist_ok=True)
    rep_targets = {
        "tradeable": "hedged_sleeveA",
        "descriptive": "strip_total_win_yoy",
    }
    categories = sorted(df["category"].unique())
    for cat in categories:
        for ttype, tgt in rep_targets.items():
            sub = df[(df["category"] == cat) & (df["target"] == tgt)]
            if sub.empty:
                continue
            piv = sub.pivot_table(index="signal", columns="lag", values="pearson_r")
            if piv.empty:
                continue
            # cap rows for readability: keep the 35 signals with the largest |r| anywhere in the row
            if len(piv) > 35:
                order = piv.abs().max(axis=1).sort_values(ascending=False).index[:35]
                piv = piv.loc[order]
            piv = piv.sort_index()
            fig_h = max(3, 0.28 * len(piv) + 1.5)
            fig, ax = plt.subplots(figsize=(8, fig_h))
            im = ax.imshow(piv.values, cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto")
            ax.set_xticks(range(len(piv.columns)))
            ax.set_xticklabels(piv.columns)
            ax.set_yticks(range(len(piv.index)))
            ax.set_yticklabels(piv.index, fontsize=7)
            ax.set_xlabel("lag k (X at month t-k)")
            ax.set_title(f"{cat} vs {tgt} ({ttype})\nPearson r, dev sample without 2020-03..2023-06 -- data-mined, see checkpoint", fontsize=9)
            cbar = fig.colorbar(im, ax=ax, shrink=0.8)
            cbar.set_label("Pearson r")
            fig.tight_layout()
            out_path = PLOTS / f"corr_sweep_{cat}_{tgt}.png"
            fig.savefig(out_path, dpi=120)
            plt.close(fig)


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)

    md = load_model_data()
    md_dev = md.loc[md.index <= DEV_END_MONTH]

    # ---- X (signals) ----
    x_parts, pub_parts, cat, basis = [], [], {}, {}
    for builder, args in [
        (build_vegas_jets, (md,)),
        (build_factor_library, ()),
        (build_online_gambling, ()),
        (build_casino_jet_index, (md,)),
    ]:
        x_i, pub_i, cat_i, basis_i = builder(*args)
        if x_i is None:
            continue
        x_parts.append(x_i)
        pub_parts.append(pub_i)
        cat.update(cat_i)
        basis.update(basis_i)

    # Which signals are online-gambling draw-away factors, and did they come from the merged factor
    # library or the standalone file? (Only used for the wording of the checkpoint.)
    online_sigs = [c for c in cat if cat[c] == "draw_away"
                   and ("Online-gambling" in basis.get(c, "") or "online_gambling_monthly" in basis.get(c, ""))]
    online_standalone = any("online_gambling_monthly" in basis.get(c, "") for c in online_sigs)

    X_df = pd.concat(x_parts, axis=1)
    online_sigs = [c for c in online_sigs if c in X_df.columns]     # drop the ones removed as empty/non-numeric
    X_df = X_df.loc[X_df.index <= DEV_END_MONTH]  # "signal months <= 2024-12"
    pub_df = pd.concat(pub_parts, axis=1)
    pub_df = pub_df.reindex(index=X_df.index, columns=X_df.columns)

    # D20 (docs/DECISIONS.md; supersedes D8): dev sample = the WHOLE window used is <= 2024-12-31,
    # which covers "factor public dates" explicitly. A signal's MONTH can be <= 2024-12 while its
    # own __public date is in 2025 (e.g. excess_natl for 2024-12 is public 2025-01-21, since OPSNET
    # comes out ~20 days after month end) -- that value is holdout-era information and must not be
    # used in this dev-only sweep for ANY target, tradeable or descriptive. (For tradeable targets
    # this is already implied by the public<decision gate once decision_time itself is <=
    # 2024-12-31 -- see build_tradeable_targets -- but descriptive targets have no such gate, so
    # this is the only place that protects them.) Dropped, non-NaN cells are counted as
    # straddles_holdout for the checkpoint.
    holdout_public = pub_df.notna() & (pub_df > DEV_END_TS)
    n_straddle_x = int((holdout_public & X_df.notna()).sum().sum())
    X_df = X_df.mask(holdout_public)

    # category audit trail
    audit = pd.DataFrame({
        "signal": list(cat.keys()),
        "category": [cat[k] for k in cat],
        "basis": [basis[k] for k in cat],
    }).sort_values(["category", "signal"])
    audit.to_csv(TABLES / "corr_sweep_factor_categories.csv", index=False)
    n_uncat = int((audit["category"] == "uncategorized").sum())
    dropped_cats = {"dropped_empty", "dropped_nonnumeric"}
    n_dropped = int(audit["category"].isin(dropped_cats).sum())
    dropped_names = sorted(audit.loc[audit["category"].isin(dropped_cats), "signal"])

    # ---- Y (targets) ----
    y_desc, tt_desc = build_descriptive_targets(md_dev)
    px = load_prices()
    y_trade, dec_trade, tt_trade = build_tradeable_targets(md_dev, px)

    # D20 straddles_holdout counts (see build_descriptive_targets / build_tradeable_targets):
    n_straddle_desc_months = int(y_desc.attrs.get("straddles_holdout_months", 0))
    n_straddle_desc_cells = int(y_desc.attrs.get("straddles_holdout_cells", 0))
    n_straddle_trade_rows = int(y_trade.attrs.get("straddles_holdout_rows", 0))
    n_straddle_total = n_straddle_x + n_straddle_desc_cells + n_straddle_trade_rows

    Y_df = pd.concat([y_desc, y_trade], axis=1)
    target_type = {**tt_desc, **tt_trade}
    decision_time = pd.DataFrame(index=Y_df.index)
    for c in y_desc.columns:
        decision_time[c] = pd.NaT
    for c in dec_trade.columns:
        decision_time[c] = dec_trade[c]

    # covid_base_flag: a year-over-year value measured against a COVID month is not a clean observation either
    covid_flag = md[["covid_flag", "covid_base_flag"]].max(axis=1).reindex(X_df.index.union(Y_df.index))

    meta = dict(
        category=cat,
        target_type=target_type,
        covid_flag=covid_flag,
        public_date=pub_df,
        decision_time=decision_time,
        block_months=6,
        n_boot=2000,
        seed=42,
        ci=0.90,
        min_n=MIN_N,
        split_half1=("2016-01", "2019-12"),
        split_half2=("2022-01", "2024-12"),
        n_jobs=N_JOBS,
        n_perm=N_PERM,          # GPU SWEEP PASS: exact permutation p-value, column p_perm + q_bh_perm
        use_gpu=USE_GPU,        # CuPy float32 for the Monte Carlo steps only; auto-fallback to numpy
    )

    print(f"X: {X_df.shape[1]} signals x {X_df.shape[0]} months | Y: {Y_df.shape[1]} targets | "
          f"lags: {list(LAGS)} -> {X_df.shape[1] * Y_df.shape[1] * len(list(LAGS))} cells | "
          f"n_perm={N_PERM} use_gpu={USE_GPU}", file=sys.stderr)

    # Timed so the thesis compute table (results/tables/compute_benchmark_sweep.csv is the
    # controlled CPU-vs-GPU benchmark; this is simply "how long did THIS run actually take, on
    # whichever backend it actually used") has a real number from the real production sweep, not
    # just the synthetic benchmark workload.
    t0 = time.perf_counter()
    out = sweep(X_df, Y_df, LAGS, meta)
    elapsed_s = time.perf_counter() - t0
    out.to_csv(TABLES / "corr_sweep.csv", index=False)

    # backend + timing (notes/ANALYSIS_PLAN.md "GPU SWEEP PASS": "Report GPU vs CPU timings in the
    # thesis compute table"): boot_backend is set PER ROW by mc_stats (a GPU OOM mid-run falls back
    # to CPU for just the affected cells, see src/lib/sweep.py), so a real run can legitimately be a
    # mix -- both counts are printed, but the single CSV row below reports the one that actually did
    # the work (the common case: either all-GPU or all-CPU) alongside how many cells used each, so
    # nothing is silently averaged away.
    backend_counts = out["boot_backend"].value_counts()
    backend_main = backend_counts.idxmax() if len(backend_counts) else ""
    print(f"Sweep backend(s): {backend_counts.to_dict()} | elapsed: {elapsed_s:.2f}s", file=sys.stderr)
    pd.DataFrame([{
        "cells": len(out), "n_perm": N_PERM, "backend": backend_main, "seconds": round(elapsed_s, 3),
        "gpu_cells": int(backend_counts.get("gpu", 0)), "cpu_cells": int(backend_counts.get("cpu", 0)),
    }]).to_csv(TABLES / "sweep_timing.csv", index=False)

    eligible = out[(out["n"] >= MIN_N) & out["pearson_r"].notna()]
    n_tests = len(eligible)
    expected_fp = 0.05 * n_tests

    # GPU SWEEP PASS: q_bh (analytic t-test p) stays the PRIMARY filter for corr_sweep_top.csv --
    # the permutation-based q_bh_perm is extra, optional corroborating evidence (notes/ANALYSIS_PLAN.md:
    # "Keep the analytic t-test p-values too"), reported alongside it in the checkpoint rather than
    # used to pick a different set of survivors, so there is exactly one definition of "top" per run.
    has_perm = "q_bh_perm" in out.columns
    survivors = eligible[(eligible["q_bh"] < 0.10) & (eligible["split_half_same_sign"] == True)]  # noqa: E712
    top = survivors.reindex(survivors["pearson_r"].abs().sort_values(ascending=False).index)
    top.to_csv(TABLES / "corr_sweep_top.csv", index=False)

    make_heatmaps(out)

    # ---- checkpoint ----
    by_cat = (
        survivors.groupby("category")
        .agg(n_survive=("signal", "count"), n_signals=("signal", "nunique"))
        .reset_index()
        .sort_values("n_survive", ascending=False)
    )
    by_cat_all = (
        eligible.groupby("category").agg(n_tested=("signal", "count")).reset_index()
    )
    summary = by_cat_all.merge(by_cat, on="category", how="left").fillna({"n_survive": 0, "n_signals": 0})

    if has_perm:
        # Same "q < 0.10 & same-signed split-half" filter, applied to q_bh_perm instead of q_bh --
        # reported side by side so a reader can see whether the two q's broadly agree on which
        # categories survive (they need not agree cell-by-cell: the permutation p-value drops the
        # t-test's normality assumption, though not its independence assumption, and is itself only
        # as fine-grained as 1/(n_perm+1)).
        eligible_perm = eligible[eligible["q_bh_perm"].notna()]
        survivors_perm = eligible_perm[
            (eligible_perm["q_bh_perm"] < 0.10) & (eligible_perm["split_half_same_sign"] == True)  # noqa: E712
        ]
        by_cat_perm = (
            survivors_perm.groupby("category").agg(n_survive_perm=("signal", "count")).reset_index()
        )
        summary = summary.merge(by_cat_perm, on="category", how="left").fillna({"n_survive_perm": 0})
        n_tests_perm = int(eligible_perm.shape[0])
        n_survive_perm_total = int(len(survivors_perm))
    else:
        summary["n_survive_perm"] = np.nan
        n_tests_perm = 0
        n_survive_perm_total = 0

    lines = []
    lines.append("# Step 5 -- Correlation sweep checkpoint\n")
    lines.append(f"Run: `python -m src.step5_correlation_sweep` | signals={X_df.shape[1]} | "
                 f"targets={Y_df.shape[1]} | lags={list(LAGS)} | total cells={len(out)}\n")
    n_bh_family = int(out["pearson_p"].notna().sum())
    lines.append("## MULTIPLE-TESTING WARNING\n")
    lines.append(
        f"This sweep ran **{len(out)} total (signal, target, lag) cells**, of which **{n_tests}** had "
        f"N >= {MIN_N} and a computable Pearson r (the rest are logged with their N but not treated as "
        f"tests). At a nominal p < 0.05 threshold, pure chance alone would produce roughly "
        f"**{expected_fp:.0f} 'significant' correlations** among {n_tests} tests, even if every true "
        "relationship were exactly zero -- that expected count (0.05 x N) holds REGARDLESS of how "
        "correlated the tests are with each other; dependence between tests only makes the *actual* "
        "count more variable from sample to sample, it does not change its average. The real statistical "
        "problem here runs the OTHER way: these are monthly year-over-year series built from overlapping "
        "12-month windows, which makes them strongly autocorrelated. That autocorrelation makes the "
        "naive i.i.d. t-distribution p-values too small (too confident), which means the "
        "Benjamini-Hochberg q-values computed from them -- `q_bh` in corr_sweep.csv, computed ONCE over "
        "the WHOLE sweep, not per category or per target, to control the false-discovery rate across all "
        "tests simultaneously -- systematically OVERSTATE significance: a q-value below 0.10 here is "
        "weaker evidence than the same q-value would be for independent, non-overlapping observations. "
        "**Every row in this output is labelled `data_mined=True`**: nothing here is a trading signal "
        "until it has also survived split-half stability (below), a Deflated Sharpe Ratio / PBO haircut "
        "at the model stage (notes/ANALYSIS_PLAN.md), and ideally an a-priori economic rationale -- not "
        "just a low q-value.\n"
    )
    lines.append(
        f"**BH family note:** `q_bh` is computed over every cell with a computable Pearson p-value "
        f"(N >= {DEFAULT_MIN_N_CORR}, src/lib/sweep.py) -- **{n_bh_family}** cells -- which is a larger "
        f"family than the **{n_tests}** cells with N >= {MIN_N} used for the false-positive count above "
        f"and for `corr_sweep_top.csv` eligibility. This is deliberate (the house-wide FDR correction is "
        f"not tied to the separate, somewhat arbitrary N >= {MIN_N} 'trustworthy-N' cutoff used "
        f"elsewhere), but the two denominators ({n_bh_family} vs {n_tests}) are genuinely different "
        "things and should not be read as the same number of 'tests'.\n"
    )
    if has_perm:
        lines.append(
            f"**Permutation p-value (GPU SWEEP PASS):** `p_perm` is a Monte Carlo two-sided permutation "
            f"p-value (`(1 + #{{|r_perm|>=|r_obs|}}) / (n_perm+1)`, n_perm={N_PERM:,}: the target's months are "
            f"shuffled uniformly at random n_perm times and r is recomputed each time; src/lib/sweep.py "
            f"`mc_stats()`), computed on {USE_GPU and 'GPU (CuPy, float32)' or 'CPU (numpy)'} "
            f"with automatic CPU fallback; `q_bh_perm` is its own separate BH-FDR pass over the "
            f"**{n_tests_perm}** cells with a computable `p_perm`. It does NOT replace `q_bh` -- the "
            "analytic t-test p/q stays primary (notes/ANALYSIS_PLAN.md: 'Keep the analytic t-test "
            "p-values too') -- it is reported alongside it as corroborating evidence that drops the "
            "t-test's normality assumption (but NOT its independence assumption, see the comparison below; "
            f"and its resolution is no finer than 1/(n_perm+1) = {1 / (N_PERM + 1):.2e}). "
            f"**{n_survive_perm_total} of {n_tests_perm}** cells survive q_bh_perm < 0.10 & same-signed "
            "split-half (the identical filter used for `q_bh` below) -- see the per-category table's "
            "`n_survive_perm` column.\n"
        )
        # Analytic vs permutation, side by side. Every number is computed from `eligible`, so it can
        # never drift from corr_sweep.csv.
        sh_ok = eligible["split_half_same_sign"] == True  # noqa: E712
        a_q, p_q = eligible["q_bh"] < 0.10, eligible["q_bh_perm"] < 0.10
        ci_excl0 = (eligible["boot_ci_low"] > 0) | (eligible["boot_ci_high"] < 0)
        rank_corr = float(eligible[["pearson_p", "p_perm"]].rank().corr().iloc[0, 1])
        n_p05_a, n_p05_p = int((eligible["pearson_p"] < 0.05).sum()), int((eligible["p_perm"] < 0.05).sum())
        lines.append(
            "**Analytic vs permutation, side by side** (eligible cells, q < 0.10). Before the split-half "
            f"filter {int(a_q.sum())} cells pass `q_bh` and {int(p_q.sum())} pass `q_bh_perm` "
            f"({int((a_q & p_q).sum())} pass both, {int((a_q & ~p_q).sum())} analytic only, "
            f"{int((~a_q & p_q).sum())} permutation only); after it, {int((a_q & sh_ok).sum())} and "
            f"{int((p_q & sh_ok).sum())} ({int((a_q & p_q & sh_ok).sum())} pass both). At p < 0.05 the sweep "
            f"shows {n_p05_a} cells by the t-test and {n_p05_p} by the permutation test, against about "
            f"{expected_fp:.0f} expected by chance alone. The two p-values agree almost perfectly (rank "
            f"correlation {rank_corr:.4f}) because a free permutation of the months treats the months as "
            "exchangeable (independent) under the null: it drops the t-test's normality assumption but not "
            "its independence assumption, so for these overlapping 12-month YoY series it is just as optimistic "
            "as the t-test and does NOT repair the autocorrelation problem described above. The 6-month "
            "moving-block bootstrap CI takes only a part of the autocorrelation into account: "
            f"{int((ci_excl0 & a_q & sh_ok).sum())} of the {int((a_q & sh_ok).sum())} cells in "
            "`corr_sweep_top.csv` also have a 90% block-bootstrap CI that excludes zero, but in simulations "
            "of UNRELATED year-over-year pairs that interval still excluded zero in roughly 20% to 30% of the "
            "cases (10% would be right). Passing this check does not confirm a year-over-year pair; the "
            "survivors that fail it are the ones to distrust most.\n"
        )
    else:
        lines.append(
            "**Permutation p-value:** not computed for this run (`meta['n_perm']` was 0) -- "
            "`p_perm`/`q_bh_perm` columns are absent from `corr_sweep.csv`. The GPU-accelerated "
            "exact-permutation pass (src/lib/sweep.py `mc_stats()`, parity-tested in "
            "tests/test_sweep_gpu.py) is implemented and ready; set `SWEEP_N_PERM` (default "
            "100,000) to turn it on for the next run.\n"
        )
    lines.append(f"`corr_sweep_top.csv` keeps cells with q_bh < 0.10 AND same-signed split-half r "
                 f"(2016-2019 vs 2022-2024): **{len(survivors)} of {n_tests}** eligible cells "
                 f"survive both filters. The COVID months and the 12 months whose year-over-year base is a COVID "
                 f"month (together 2020-03..2023-06) are left out of every correlation, so the second half "
                 f"starts in 2023-07.\n")
    lines.append("## What survives, by category\n")
    if has_perm:
        lines.append("| category | n_tested | n_survive (q_bh) | n_signals_surviving | n_survive (q_bh_perm) |")
        lines.append("|---|---:|---:|---:|---:|")
        for _, r in summary.iterrows():
            lines.append(f"| {r['category']} | {int(r['n_tested'])} | {int(r['n_survive'])} | "
                         f"{int(r['n_signals'])} | {int(r['n_survive_perm'])} |")
    else:
        lines.append("| category | n_tested | n_survive (q_bh) | n_signals_surviving |")
        lines.append("|---|---:|---:|---:|")
        for _, r in summary.iterrows():
            lines.append(f"| {r['category']} | {int(r['n_tested'])} | {int(r['n_survive'])} | {int(r['n_signals'])} |")
    lines.append("\n")

    # ---- the online-gambling draw_away factors, signal by signal (owner: "online = online gambling") ----
    if online_sigs:
        og_el = eligible[eligible["signal"].isin(online_sigs)]
        og_sh = og_el["split_half_same_sign"] == True  # noqa: E712
        lines.append("### Online-gambling draw_away factors, signal by signal\n")
        lines.append("Survive = q < 0.10 and a same-signed split-half r (the same filter as the table above). "
                     "Quarterly AGA series have N = 12 at most, too few months for a split-half comparison, so "
                     "they can be tested but never 'survive'.\n")
        if has_perm:
            lines.append("| signal | eligible cells | median N | survive (q_bh) | survive (q_bh_perm) | smallest p_perm |")
            lines.append("|---|---:|---:|---:|---:|---:|")
        else:
            lines.append("| signal | eligible cells | median N | survive (q_bh) | smallest pearson_p |")
            lines.append("|---|---:|---:|---:|---:|")
        no_cells = []
        for sig in online_sigs:
            g = og_el[og_el["signal"] == sig]
            if g.empty:
                no_cells.append(sig)
                continue
            s_a = int(((g["q_bh"] < 0.10) & og_sh.reindex(g.index)).sum())
            if has_perm:
                s_p = int(((g["q_bh_perm"] < 0.10) & og_sh.reindex(g.index)).sum())
                lines.append(f"| {sig} | {len(g)} | {g['n'].median():.0f} | {s_a} | {s_p} | {g['p_perm'].min():.2g} |")
            else:
                lines.append(f"| {sig} | {len(g)} | {g['n'].median():.0f} | {s_a} | {g['pearson_p'].min():.2g} |")
        lines.append("")
        if no_cells:
            lines.append("No eligible cell (fewer than " + str(MIN_N) + " usable months at every lag, so logged but "
                         "not tested): " + ", ".join(f"`{c}`" for c in no_cells) + ".\n")

    # ---- top 10 and the tradeable survivors ----
    def _cell_row(r):
        """One markdown table row for a sweep cell."""
        perm = (f" {r['p_perm']:.2g} | {r['q_bh_perm']:.2g} |" if has_perm else "")
        return (f"| {r['signal']} | {r['target']} ({r['target_type']}) | {int(r['lag'])} | {int(r['n'])} | "
                f"{r['pearson_r']:+.3f} | {r['q_bh']:.2g} |{perm} [{r['boot_ci_low']:+.2f}, {r['boot_ci_high']:+.2f}] |")

    head = ("| signal | target | lag | N | r | q_bh |" + (" p_perm | q_bh_perm |" if has_perm else "") +
            " 90% block-bootstrap CI |")
    sep = "|---|---|---:|---:|---:|---:|" + ("---:|---:|" if has_perm else "") + "---|"
    lines.append("## Top 10 survivors by |r| (the first rows of corr_sweep_top.csv)\n")
    lines.append("Read this list with care: the top of any |r| ranking is dominated by pairs that measure the same "
                 "quantity from two publishers (e.g. LVCVA vs NGCB Strip gaming revenue), by trending macro levels, "
                 "and by descriptive or negative-lag cells that cannot be traded.\n")
    lines.append(head)
    lines.append(sep)
    for _, r in top.head(10).iterrows():
        lines.append(_cell_row(r))
    lines.append("")
    trade_surv = top[top["target_type"] == "tradeable"]
    lines.append(f"## Survivors on tradeable targets ({len(trade_surv)} of {len(top)})\n")
    lines.append("Only the five `hedged_*` targets are returns that could be traded. Every one of these cells passed "
                 "the look-ahead gate (the signal value was public by the target's decision time). Lag 0 pairs a "
                 "signal and a target from the same calendar month, so a lag-0 hit may be a co-movement rather "
                 "than a lead.\n")
    if len(trade_surv):
        lines.append(head)
        lines.append(sep)
        for _, r in trade_surv.head(25).iterrows():
            lines.append(_cell_row(r))
        lines.append("")
    lines.append("## DEV/HOLDOUT BOUNDARY (decision D20, supersedes D8)\n")
    lines.append(
        "D20 (notes/ANALYSIS_PLAN.md 'DEV/HOLDOUT BOUNDARY') requires the WHOLE window used -- not "
        "just a trade's entry (the old D8 rule) -- to be <= 2024-12-31: a trade's entry AND exit, a "
        "descriptive target's own release date, and a factor's own `__public` date. Items dropped "
        "*only* because of the D20 (not D8) part of this rule -- i.e. they would have looked like "
        "clean dev-sample observations under the old entry-only rule -- are counted here as "
        "`straddles_holdout`:\n"
    )
    lines.append(
        f"- **{n_straddle_x} signal value(s)** (`straddles_holdout`, X side): a non-missing factor "
        "value whose own `__public` date fell after 2024-12-31 even though its signal MONTH is "
        "<= 2024-12 (e.g. `excess_natl` for 2024-12, public 2025-01-21 -- OPSNET comes out ~20 days "
        "after month end). Dropped for every target, tradeable and descriptive alike, before the "
        "sweep ever ran (see `main()`, after `build_*` assembles `X_df`/`pub_df`).\n"
    )
    lines.append(
        f"- **{n_straddle_desc_months} descriptive-target month(s)** x **{y_desc.shape[1]} "
        f"descriptive target column(s)** = **{n_straddle_desc_cells} cell(s)** (`straddles_holdout`, "
        "descriptive Y side): gaming-print / hold_luck / surprise_* targets for a month whose own "
        "NGCB release fell after 2024-12-31 (2024-11, NGCB 2025-01-10; 2024-12, NGCB 2025-01-30). "
        "Set to NaN in `build_descriptive_targets()` regardless of lag.\n"
    )
    lines.append(
        f"- **{n_straddle_trade_rows} tradeable target row(s)** (`straddles_holdout`, tradeable Y "
        "side): a trade whose ENTRY was <= 2024-12-31 (so it looked dev-sample-eligible under the "
        "old D8 rule) but whose EXIT fell after 2024-12-31, e.g. the 2024-11 `hedged_sleeveA` / "
        "`hedged_sleeveA_mgm` / `hedged_sleeveA_wynn` trades (enter 2024-12-23, exit 2025-01-13 -- "
        "after the Jan-2025 NGCB release) and the 2024-12 `hedged_next_month` trade (exits "
        "2025-01-31). Set to NaN in `build_tradeable_targets()`/`_make_target()`.\n"
    )
    lines.append(
        f"- **{n_straddle_total} total items dropped as `straddles_holdout`** across the three "
        "categories above (these are genuinely dev-sample-shaped observations removed only by the "
        "D20 tightening; items that were already outside the dev window under the old D8 rule -- "
        "e.g. 2024-12 Sleeve-A, whose ENTRY alone is already 2025-01-22 -- are simply holdout and "
        "are not double-counted here).\n"
    )
    lines.append("## Category assignment caveats\n")
    lines.append(
        f"- `data/factor_catalog.csv` has no literal `category` column; every factor's category was "
        "inferred either from its own `description` field (which already tags each `mkt_*` ticker as "
        "'casino ticker' / 'Macau-exposed ticker' / 'market/macro ticker' / a FRED 'Macro indicator') "
        "or, for `extra_*` tickers with no such hint, from an explicit hand-written override list. "
        f"Full per-signal basis: `results/tables/corr_sweep_factor_categories.csv` "
        f"({n_uncat} signal(s) landed in 'uncategorized' and should be reviewed by hand).\n"
    )
    lines.append(
        "- Core/hedge-universe tickers (MGM, WYNN, RRR, BYD, CZR, LVS) are filed under `market_control` "
        "rather than `draw_away`/`vegas_demand`: correlating e.g. `mkt_MGM_mret` against a hedged-return "
        "target built partly from MGM's own price is partly circular at lag 0 -- treat any such hit as a "
        "sanity check, not a discovery.\n"
    )
    if online_sigs:
        # where the online-gambling signals came from (see build_online_gambling / _library_has_online_block)
        online_src = ("read directly from the standalone file `data/factors/online_gambling_monthly.csv` "
                      "(the factor library has not been re-assembled with them yet)" if online_standalone else
                      "taken from the merged factor library (the `online_*` columns of "
                      "`data/factors_monthly.csv`, assembled by `src/step0u_factor_library.py`, DECISIONS D16)")
        lines.append(
            f"- **Online-gambling draw-away factors:** {len(online_sigs)} signals "
            f"({', '.join(f'`{c}`' for c in online_sigs)}) are in the sweep, all category `draw_away`, "
            f"{online_src}. The standalone file is deliberately NOT loaded a second time when the library "
            "already carries them: that would test the same series twice under two names and double count "
            "them in the Benjamini-Hochberg family. `online_nv_mobile_sports_share` is empty at source and is "
            "dropped (see the dropped-column note below).\n"
        )
    else:
        lines.append("- No online-gambling signals were available for this run.\n")
    if CASINO_JET_INDEX_PATH.exists():
        lines.append("- `data/casino_plane/casino_jet_index_monthly.csv` exists and its columns are included "
                     "(category `vegas_jets`). The columns without `apriori` in their name use weights learned on "
                     "sample weeks of 2019-2024: their rows on descriptive targets contain LOOK-AHEAD, and they "
                     "count as public only from the first month after those weeks, so they have practically no "
                     "months on tradeable targets.\n")
    else:
        lines.append(
            "- `data/casino_plane/casino_jet_index_monthly.csv` does **not** exist yet; this script checks "
            "for it and will include it automatically (category `vegas_jets`) the next time it is run, once "
            "that ML index lands -- no edit needed here.\n"
        )
    lines.append(
        "- Gaming-print targets (`bacc_handle_yoy`, ..., `strip_total_win_yoy`, `hold_luck`, and the "
        "`surprise_*` columns) are report values, not positions you can trade directly -- every row for "
        "these targets is labelled `descriptive, not tradeable` regardless of lag. Only the five "
        "`hedged_*` targets are tradeable returns, and only for those are signal values gated to their "
        "own `__public` date versus that target's decision time (see src/lib/sweep.py docstring).\n"
    )
    lines.append(
        "- Signals with very short history (quarterly AGA figures, factors that only start 2019+, "
        f"etc.) can fall below the N >= {MIN_N} floor used for the top-list and the multiple-testing "
        "count; they are still in corr_sweep.csv with their true N so nothing is silently dropped.\n"
    )
    lines.append(
        f"- **{n_dropped} column(s) were dropped before the sweep ever ran** (never appear in "
        "corr_sweep.csv, only in corr_sweep_factor_categories.csv under category `dropped_empty` / "
        "`dropped_nonnumeric`): " + (", ".join(f"`{c}`" for c in dropped_names) if dropped_names else "none") +
        ". Reason: entirely empty after numeric coercion (a text metadata column would be dropped the same "
        "way, as `dropped_nonnumeric`).\n"
    )
    lines.append(
        "- **Look-ahead gate timing convention:** a tradeable cell requires `public_date < decision_time` "
        "at DAY resolution: a number released on the entry day itself is not used, because a release without "
        "a time of day counts as public at 17:00, after the close at which the targets start. This also drops "
        "the month-end return signals (`mkt_*_mret`) from `hedged_next_month` at lag 0, whose close is the "
        "entry close itself. Runs before December 2026 let the same day in.\n"
    )
    lines.append(
        "- **`surprise_*` targets and COVID-era base values:** `surprise_<col> = <col>_yoy - trailing "
        "12-month mean of <col>_yoy` (past-only). For target months in 2023-07..2024-06, that trailing "
        "window still includes YoY prints of 2022-07..2023-06, which compare with a COVID month and were "
        "extreme (gaming reopening base effects). Those `surprise_*` values are therefore noisier than "
        "they look for roughly a year after the excluded months end -- a known limitation, not a bug.\n"
    )
    lines.append("## Files\n")
    lines.append(
        "- `results/tables/corr_sweep.csv` -- every cell (incl. `p_perm`/`boot_ci_low`/`boot_ci_high`/"
        "`q_bh`/`q_bh_perm` when n_perm>0).\n"
        "- `results/tables/corr_sweep_top.csv` -- ranked by |r|, q_bh<0.10 & split-half same sign.\n"
        "- `results/tables/corr_sweep_factor_categories.csv` -- every signal's category + why.\n"
        "- `results/tables/sweep_timing.csv` -- this run's cells/n_perm/backend/seconds (GPU SWEEP PASS).\n"
        "- `results/tables/compute_benchmark_sweep.csv` -- controlled CPU-vs-GPU benchmark for the thesis.\n"
        "- `results/plots/corr_sweep_<category>_<target>.png` -- heatmaps, signal x lag, for "
        "hedged_sleeveA (tradeable) and strip_total_win_yoy (descriptive) per category.\n"
    )
    (RESULTS / "checkpoint_sweep.md").write_text("\n".join(lines), encoding="utf-8")

    log_run(
        step="step5",
        sleeve="correlation_sweep",
        variant="full_sweep_vegas_focus",
        params=dict(
            lags=list(LAGS), n_signals=int(X_df.shape[1]), n_targets=int(Y_df.shape[1]),
            block_months=6, n_boot=2000, seed=42, min_n=MIN_N, n_perm=N_PERM, use_gpu=USE_GPU,
            split_half1=("2016-01", "2019-12"), split_half2=("2022-01", "2024-12"),
        ),
        sample="dev (<=2024-12, without 2020-03..2023-06 = COVID + base-effect months)",
        metrics={"n_trades": len(out), "n_straddles_holdout": n_straddle_total,
                 "sweep_seconds": round(elapsed_s, 3)},
        notes=(f"{len(out)} cells tested ({n_tests} with N>={MIN_N}); {len(survivors)} survive "
               f"q_bh<0.10 & split-half same sign"
               + (f"; {n_survive_perm_total}/{n_tests_perm} survive q_bh_perm<0.10 (n_perm={N_PERM})"
                  if has_perm else "")
               + f"; D20 dropped {n_straddle_total} straddles_holdout "
               f"item(s) (x={n_straddle_x}, descriptive={n_straddle_desc_cells}, tradeable="
               f"{n_straddle_trade_rows}); backend(s)={dict(backend_counts)} in {elapsed_s:.1f}s; "
               f"see results/tables/corr_sweep_top.csv and results/checkpoint_sweep.md"),
        primary=False,
    )

    print(f"Done. {len(out)} cells -> {TABLES/'corr_sweep.csv'}", file=sys.stderr)
    print(f"{len(survivors)} / {n_tests} eligible cells survive q_bh<0.10 & split-half same sign "
          f"-> {TABLES/'corr_sweep_top.csv'}", file=sys.stderr)


if __name__ == "__main__":
    main()
