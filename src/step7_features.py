"""
step7_features.py -- Job "features" (notes/ANALYSIS_PLAN.md "Step 7").

Owned files: this script, data/ml/features_monthly.csv, data/ml/feature_catalog.csv,
tests/test_features.py. Read-only imports of src/lib (calendar.py, signals.py, factors.py) and
src/config.py; does NOT import/modify src/lib/engine.py, prices.py, costs.py, metrics.py,
sweep.py, signals.py (contents), runlog.py, ledger.py (all owned by other jobs) -- prices are
read directly from data/ohlcv_daily.csv (same defensive pattern as src/step1_event_study.py and
src/step5_correlation_sweep.py, which document the same constraint).

WHAT THIS BUILDS
----------------
One row per data month t, t in [2016-01, 2026-08] (2016-01 is the first month with any non-NaN
aviation signal in data/model_data.csv). Decision time follows the Sleeve-A entry rule (HANDOFF
"Information timing" + src/step3a_liquidity_pull.py's identical formula): information is public
at opsnet_public(t) (treated as 17:00 ET, i.e. after that day's close), so the earliest a trade
decision can act on it is the OPEN of the very next NYSE session:

    decision_ts(t) = next_trading_day(opsnet_public(t), include_self=False)   # next session, 09:30 ET

target_end(t) is the Sleeve-A EXIT session: the next NYSE session after that month's NGCB release
(HANDOFF Sleeve A: "exit at the close of the trading day after the NGCB release"):

    target_end(t) = next_trading_day(ngcb_public(t), include_self=False)

target_proxy(t) is a PROXY ONLY for the eventual engine-computed Sleeve-A return (no costs, no
intraday fill, close-to-close instead of open-to-close): the hedged, dollar-neutral basket return
from the close of the session immediately BEFORE decision_ts (the last fully-known, uninformed
close -- "meta_pre_close_date" below) to the close of target_end, using adjusted closes:

    target_proxy(t) = EW(MGM, WYNN) return - EW(RRR, BYD) return   over [meta_pre_close_date, target_end]

The real engine target (net of costs, actual fills, per src/lib/engine.py's Trade/run_trades
contract) REPLACES this proxy later in step7_model.py -- this column is named target_proxy, and
only target_proxy, specifically so nothing downstream mistakes it for the final label.

FEATURES (every one is public before the day of decision_ts(t) -- see "NO LOOK-AHEAD" below):
  - avi_<col>_z (6): expanding, past-only z-scores (src/lib/signals.expanding_z, min_periods=12,
    ddof=1) of model_data.csv's aviation columns for month t itself -- excess_natl,
    longrange_excess_natl, lr_share_chg, bizjet_excess_natl, excess_tebpbi, vegas_yoy. COVID
    months (covid_flag==1) are excluded from the running mean/std, never from the output.
    TIMING (HANDOFF data dictionary: these 6 columns do NOT all share one source):
      * OPSNET_AVIATION_COLS (excess_natl, excess_tebpbi, vegas_yoy) are public at opsnet_public(t)
        (history used in the mean/std is, by past_only=True, entirely months before t, whose own
        opsnet_public is necessarily earlier still).
      * TFMSC_AVIATION_COLS (longrange_excess_natl, lr_share_chg, bizjet_excess_natl) come from FAA
        TFMSC, not OPSNET. HANDOFF's timing table says TFMSC posts "up to 31 days after month end
        (too late live)" and its Sleeve-B note gives two usable versions: (i) LIVE -- assumes
        real-time ADS-B tracking matches month-t's eventual TFMSC count, available the first NYSE
        session of t+1 (tfmsc_live_public(t)); this must be LABELLED AS AN ASSUMPTION, not treated
        as a free lunch. (ii) CONSERVATIVE -- the actual TFMSC posting lag, tfmsc_conservative_public
        (~31 days after month t ends), which is AFTER decision_ts(t) in every row, so month t's own
        TFMSC is simply not usable live that way; this job stamps the primary avi_<col>_z features
        (for the 3 TFMSC columns) with tfmsc_live_public(t) UNDER THE LABELLED ASSUMPTION, and also
        provides avi_<col>_z_tfmsc_cons -- an assumption-free conservative variant that instead uses
        month t-1's TFMSC-derived z-score, stamped tfmsc_conservative_public(t-1) (about 1 month
        after t-1 ends, so before decision_ts(t) -- see tfmsc_conservative_lag1()).
  - gaming_<col>_lag (4): strip_total_win_yoy, bacc_handle_yoy, slot_handle_yoy, hold_luck for
    month t-1 IF ngcb_public(t-1) < decision_ts(t) (checked per row), else month t-2 (checked the
    same way). Neither available -> NaN. meta_gaming_lag_used records which lag actually won.
  - mom_hedged_spread_1m / _3m: trailing 21 / 63 trading-day hedged-basket return (same EW(MGM,
    WYNN) - EW(RRR,BYD) construction as target_proxy, adjusted closes), ending at
    meta_pre_close_date -- i.e. "up to the prior close", never using a price dated >= decision_ts.
  - vix_prior_close: ^VIX adjusted close on meta_pre_close_date.
  - cny_month: model_data.csv's Chinese-New-Year-month indicator. This is a calendar fact knowable
    years in advance (not "released" data), so there's no real public-lag risk; its __public
    column is set equal to decision_ts (KNOWN_IN_ADVANCE: the only one that may be), not because
    that is its true (much earlier) knowable date.
  - ctrl_* (5, from data/factors_monthly.csv via src/lib/factors.as_of -- the ONLY sanctioned
    reader of that file; see per-feature rationale next to CONTROL_FACTORS below): a small,
    a-priori "draw-away" / macro control set, chosen BEFORE looking at any correlation, per
    notes/ANALYSIS_PLAN.md's "Overfitting controls" ("small feature sets ... fixed a priori").
    A value whose release is older than MAX_AGE_DAYS at the decision is left blank (the series stopped):
      ctrl_macau_ggr_yoy            -- Macau competition / MGM+WYNN Macau exposure control
      ctrl_consumer_sentiment       -- broad US consumer/discretionary-spend control
      ctrl_jet_fuel_gulf_coast_yoy  -- cost-of-flying-private control (could suppress the very
                                        jet traffic the aviation signals measure)
      ctrl_tsa_travelers_yoy        -- national air-travel-demand control
      ctrl_sp500_yoy                -- broad wealth-effect control
    NOTE on "online gambling yoy if present" (mentioned in the job spec as a possible 6th
    control): data/factors/online_gambling_monthly.csv exists (job "online_gambling") but has
    NOT been merged into data/factors_monthly.csv / src/lib/factors.as_of() yet as of 2026-10-03
    -- that merge is owned by src/step0u_factor_library.py, which is on this job's DO-NOT-EDIT
    list. It is therefore not "present" for as_of() and is left out (still <= 5 controls either
    way). Revisit once it appears in factors_monthly.csv.

NOT used as features (explicitly out of scope for this pre-registered list, kept out to avoid
growing the feature set past what was asked for -- notes/ANALYSIS_PLAN.md "small feature sets"):
  - data/vegas_events.csv: no event-calendar feature is in the Step 7 spec above.
  - data/corporate_events.csv IS read, but only to populate a diagnostic column
    (meta_corp_event_flag), matching HANDOFF rule 5 ("flag MGM's People Inc. takeover-bid
    period") -- it is metadata for the modeller to filter/robustness-check on, not a model input.

NO LOOK-AHEAD, proved mechanically: every feature column `<f>` has a companion `<f>__public`
column (same convention as data/factors_monthly.csv) giving the exact date that value became
known; `_assert_no_lookahead` asserts every one of them is before that row's decision day before the
file is written, and tests/test_features.py re-checks it against the written file plus several
adversarial synthetic cases (delayed NGCB release forcing the t-2 fallback, etc).

dev_sample / straddles_holdout: docs/DECISIONS.md D20 (supersedes D8) defines "dev" as the WHOLE
window -- decision through target_end/model target -- on or before DEV_END (2024-12-31), not just
the signal month t. dev_sample(t) = target_end(t) <= DEV_END. straddles_holdout(t) flags rows that
WOULD have been "dev" under the superseded D8 rule (t <= DEV_END's month) but move to the holdout
under D20 because target_end(t) lands in 2025+ -- i.e. their target_proxy label would otherwise
leak holdout prices into training (data months 2024-11 and 2024-12 hit this: their NGCB release,
and so target_end, falls in Jan 2025). See dev_sample_flags().

MODEL-V1 ADDITIONS (code prepared 2026-10-03 AHEAD of the real Step 2-4 run; exercised on synthetic
inputs only -- nothing in this block has been run on the real files, and this job did not rewrite
data/ml/*):
  - F4 / casino-jet-index features. `build_features(..., casino_index_path=...)` (opt-in, so every
    older caller is unchanged) adds, from data/casino_plane/casino_jet_index_monthly.csv, the two
    expanding past-only z-scores listed in CASINO_INDEX_FEATURES (same recipe as the avi_*_z
    columns: src.lib.signals.expanding_z, min_periods=12, COVID months out of the history) of the
    index's "excess vs the national OPSNET control" series -- one with LEARNED propensities, one
    with the UNLEARNED a-priori ones -- each with a `<col>__public` stamp copied from the index file,
    plus the file's own `lookahead_flag` as the meta column `meta_cji_lookahead`.
    LOOK-AHEAD CAVEAT (read before using F4): the learned propensities were fitted on ADS-B/OpenSky
    sample weeks from 2019-2024 and are then applied to earlier months, so for the learned column the
    flag is `lookahead_full` / `lookahead_partial` wherever the month precedes (some of) those
    weeks; the a-priori column never touches those samples. The index is also built from FAA TFMSC
    counts, so its public stamp rests on the same labelled live-ADS-B assumption as Sleeve B(i)
    (HANDOFF Sleeve B note). F4 trials are therefore OPTIMISTIC upper bounds and are labelled so.
  - D21 hook (per D36). `aviation_z_tables(md, extra_exclude=months)` and
    `casino_index_z_tables(..., extra_exclude=months)` leave the extra (COVID-base) months out of the
    expanding mean/std exactly like covid_flag months (D4/D36); src/step7_train.py calls them to
    rebuild the z-score columns for its `skip_covid_base` variant. The default call is unchanged.

Run:  python -m src.step7_features
Test: python -m pytest tests/test_features.py -q
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA, DEV_END
from src.lib.calendar import next_trading_day, prev_trading_day, shift_trading_days
from src.lib.factors import as_of as factors_as_of
from src.lib.factors import public_date_for          # FX-D1: ONE shared "latest public date over the source legs" helper
from src.lib.signals import expanding_z

OUT_DIR = DATA / "ml"
FEATURES_CSV = OUT_DIR / "features_monthly.csv"
CATALOG_CSV = OUT_DIR / "feature_catalog.csv"

MONTH_START = "2016-01"   # first month with any non-NaN aviation signal in model_data.csv
MONTH_END = "2026-08"     # last month currently in model_data.csv

BASKET = ["MGM", "WYNN"]          # primary traded basket (equal weight), per HANDOFF
HEDGE = ["RRR", "BYD"]             # primary hedge (equal weight, dollar-neutral), per HANDOFF
PRICE_TICKERS = BASKET + HEDGE + ["^VIX"]

MOM_WINDOWS = {"1m": 21, "3m": 63}   # trading days (~1 and ~3 calendar months)

AVIATION_COLS = [
    "excess_natl", "longrange_excess_natl", "lr_share_chg",
    "bizjet_excess_natl", "excess_tebpbi", "vegas_yoy",
]
# Split by TRUE public source (HANDOFF "model_data.csv dictionary"): these do not all release the
# same way, so they do not all get the same __public stamp -- see module docstring "TIMING".
OPSNET_AVIATION_COLS = ["excess_natl", "excess_tebpbi", "vegas_yoy"]
TFMSC_AVIATION_COLS = ["longrange_excess_natl", "lr_share_chg", "bizjet_excess_natl"]
assert set(OPSNET_AVIATION_COLS) | set(TFMSC_AVIATION_COLS) == set(AVIATION_COLS)

GAMING_COLS = ["strip_total_win_yoy", "bacc_handle_yoy", "slot_handle_yoy", "hold_luck"]

# A-priori draw_away / macro controls (<= 5, chosen before looking at any correlation; see the
# module docstring above for the "why" behind each one -- also written into feature_catalog.csv).
CONTROL_FACTORS = {
    "ctrl_macau_ggr_yoy": "macau_macau_ggr_yoy",
    "ctrl_consumer_sentiment": "mkt_consumer_sentiment",
    "ctrl_jet_fuel_gulf_coast_yoy": "extra_jet_fuel_gulf_coast_yoy",
    "ctrl_tsa_travelers_yoy": "extra_tsa_checkpoint_travelers_yoy",
    "ctrl_sp500_yoy": "extra_sp500_index_yoy",
}

KNOWN_IN_ADVANCE = ("cny_month",)      # calendar facts known years ahead: their __public may be the decision day itself

CORP_EVENT_TICKERS = set(BASKET + HEDGE)

# --- F4 / casino-jet-index features (model v1; see the module docstring's MODEL-V1 ADDITIONS) -------
CASINO_INDEX_CSV = DATA / "casino_plane" / "casino_jet_index_monthly.csv"
# feature name in features_monthly.csv  ->  source column in casino_jet_index_monthly.csv.
# Fixed a priori (two columns, not the file's twelve) to keep the feature set small:
#   * the "excess" series (index YoY minus the OPSNET national control YoY) is the exact analogue of
#     the Sleeve-A signal excess_natl, so it is the natural thing to try next to it;
#   * one version with LEARNED type propensities (look-ahead flagged) and one with the unlearned
#     a-priori ones (no look-ahead), so the effect of the look-ahead can be seen.
CASINO_INDEX_FEATURES = {
    "cji_excess_natl_z": "casino_jet_index_excess_natl",
    "cji_apriori_excess_natl_z": "casino_jet_index_apriori_excess_natl",
}
CASINO_INDEX_LEARNED = ("cji_excess_natl_z",)      # the column(s) whose weights use later sample weeks
CASINO_INDEX_LOOKAHEAD_COL = "meta_cji_lookahead"  # text column (meta_ prefix => never a model feature)
# FX-M1: the catalog category of the LEARNED index column (kept out of the sweep's BH family; F4 trials carry the flag)
CASINO_INDEX_LEARNED_CATEGORY = "vegas_jets_lookahead"
# FX-M3: conservative twins of the casino-index columns = the previous month's z (the index rests on the same
# live-ADS-B assumption as the TFMSC columns; month t-1 is the conservative analogue of tfmsc_conservative_lag1)
CASINO_INDEX_LAG1 = {f + "_lag1": f for f in CASINO_INDEX_FEATURES}

# --- F5 / A2 point-in-time regime features (D43 "A2 data-driven"; every one read as of the decision day) -------------
REGIME_DAILY_CSV = DATA / "regime" / "regime_daily.csv"
IN_PERSON_CSV = DATA / "regime" / "in_person_share_daily.csv"
F5_FACTOR_FEATURES = {            # feature -> data/factors_monthly.csv column (read with its own __public stamp)
    "reg_online_nj_igaming_yoy": "online_nj_igaming_win_yoy",      # NJ online casino (iGaming) win YoY
    "reg_online_us_share_q": "online_us_online_share_q",           # AGA online share of US commercial gaming (quarterly)
    "reg_hri_pax_total_yoy": "airport_pax_total_yoy",              # Harry Reid total passengers YoY
    "reg_hri_pax_intl_yoy": "airport_pax_intl_total_yoy",          # Harry Reid international passengers YoY
    "reg_lvcva_visitors_yoy": "lvcva_visitor_volume_yoy",          # LVCVA visitor volume YoY
}
F5_DAILY_FEATURES = {             # feature -> (file, column); the row dated D is usable from 17:00 ET on D (D3) => strict <
    "reg_inperson_share": ("in_person", "basket_in_person_mean"),          # operators' in-person share (D39)
    "reg_tsa_level_vs_baseline": ("regime", "tsa_x28_over_N365"),          # TSA 28-day level / frozen 365-day baseline (R2 internals)
}
F5_FEATURES = list(F5_FACTOR_FEATURES) + list(F5_DAILY_FEATURES)

# A factor whose newest release is older than this many days at the decision has stopped (or misses releases): the feature
# is left blank instead of carrying the old number forward for years. A live monthly series is at most about 2 months old,
# a quarterly one about 4; one missing quarter still passes.
MAX_AGE_DAYS = 120
MAX_AGE_DAYS_QUARTERLY = 270
QUARTERLY_FACTORS = ("online_us_online_share_q",)


# =================================================================================== data loading
def load_model_data(path: Path | None = None) -> pd.DataFrame:
    """data/model_data.csv indexed by month ('YYYY-MM' string, sorted ascending)."""
    df = pd.read_csv(path or (DATA / "model_data.csv"))
    df = df.sort_values("month").reset_index(drop=True)
    for c in ("opsnet_public", "ngcb_public", "tfmsc_live_public", "tfmsc_conservative_public"):
        df[c] = pd.to_datetime(df[c])
    return df.set_index("month")


def load_price_wide(path: Path | None = None) -> pd.DataFrame:
    """Wide adjusted-close pivot (index=date, columns=ticker) for BASKET + HEDGE + ^VIX."""
    df = pd.read_csv(path or (DATA / "ohlcv_daily.csv"), parse_dates=["date"])
    df = df[df["ticker"].isin(PRICE_TICKERS)]
    return df.pivot(index="date", columns="ticker", values="adj_close").sort_index()


def load_factors_raw(path: Path | None = None) -> pd.DataFrame:
    """
    data/factors_monthly.csv, read directly (same file src/lib/factors.py reads) ONLY to recover
    each control's own `__public` date for the audit trail -- src/lib/factors.as_of() is still the
    value source actually used (see control_value_and_public, which cross-checks the two agree).
    """
    df = pd.read_csv(path or (DATA / "factors_monthly.csv"))
    df["month"] = pd.to_datetime(df["month"])
    for c in df.columns:
        if c.endswith("__public"):
            df[c] = pd.to_datetime(df[c])
    return df.sort_values("month").reset_index(drop=True)


def load_corporate_events(path: Path | None = None) -> pd.DataFrame:
    """Flagged (exclude_flag==1) events for MGM/WYNN/RRR/BYD, plus ticker=='ALL' rows (e.g. the
    2020-03..06 Nevada-ordered casino shutdown), which apply to every ticker by convention."""
    df = pd.read_csv(path or (DATA / "corporate_events.csv"), parse_dates=["start_date", "end_date"])
    relevant = df["ticker"].isin(CORP_EVENT_TICKERS) | (df["ticker"] == "ALL")
    return df[relevant & (df["exclude_flag"] == 1)]


def load_casino_jet_index(path: Path | None = None) -> pd.DataFrame:
    """data/casino_plane/casino_jet_index_monthly.csv indexed by month ('YYYY-MM' string, sorted).
    Every `<col>__public` column is parsed to dates. Raises FileNotFoundError if the file is absent."""
    df = pd.read_csv(Path(path) if path is not None else CASINO_INDEX_CSV)
    df["month"] = df["month"].astype(str).str.slice(0, 7)
    df = df.sort_values("month").reset_index(drop=True)
    for c in df.columns:
        if c.endswith("__public"):
            df[c] = pd.to_datetime(df[c], errors="coerce")
    return df.set_index("month")


def load_daily_regime_inputs():
    """({"in_person": df, "regime": df}) indexed by date, only the columns F5 needs. Missing file -> that key absent."""
    out = {}
    for key, path, col in (("in_person", IN_PERSON_CSV, "basket_in_person_mean"), ("regime", REGIME_DAILY_CSV, "tsa_x28_over_N365")):
        if Path(path).exists():
            d = pd.read_csv(path, usecols=["date", col], parse_dates=["date"]).set_index("date").sort_index()
            out[key] = d
    return out


def daily_value_strictly_before(df: pd.DataFrame, col: str, decision_ts: pd.Timestamp, max_stale_days: int = 5):
    """(value, row date) of the latest row dated STRICTLY before decision_ts's calendar day (D3: a daily row dated D is
    public from 17:00 ET on D, the 09:30 decision of D cannot use it). Rows more than `max_stale_days` older than the
    decision (the file stops there) give NaN, never a stale carry-forward."""
    day = pd.Timestamp(decision_ts).normalize()
    sub = df.loc[df.index < day, col].dropna()
    if sub.empty or (day - sub.index[-1]).days > max_stale_days:
        return float("nan"), pd.NaT
    return float(sub.iloc[-1]), sub.index[-1]


def regime_exclude_months(md: pd.DataFrame, regime: str = "policy") -> list:
    """The months src.lib.sleeves.RegimeMask(regime) leaves out of the z history (and skips as trades) -- the SAME mask the
    Step 2 engine uses, so B1 here == Sleeve A there. `regime` is a key of src.lib.sleeves.REGIMES ("none" -> [])."""
    from src.lib import sleeves                       # lazy: only the feature build needs it
    mask = sleeves.RegimeMask(md.reset_index().rename(columns={"index": "month"}), {"regime": regime})
    return sorted(mask.skip)


# =================================================================================== date helpers
def shift_month(month: str, k: int) -> str:
    """'YYYY-MM' -> 'YYYY-MM' shifted by k calendar months (k may be negative)."""
    return (pd.Period(month, freq="M") + k).strftime("%Y-%m")


def decision_ts_for(opsnet_public: pd.Timestamp) -> pd.Timestamp:
    """Next NYSE session after opsnet_public (Sleeve-A entry timing, 09:30 ET open)."""
    return next_trading_day(opsnet_public, include_self=False)


def target_end_for(ngcb_public: pd.Timestamp) -> pd.Timestamp:
    """Next NYSE session after ngcb_public (Sleeve-A/B exit timing)."""
    return next_trading_day(ngcb_public, include_self=False)


def dev_sample_flags(
    data_month: str, target_end, dev_cutoff_month: str, dev_end: pd.Timestamp
) -> tuple[bool, bool]:
    """
    docs/DECISIONS.md D20 (supersedes D8): "dev" = the WHOLE window (decision through
    target_end/model target) on or before dev_end (2024-12-31) -- not just the signal month.

    Returns (dev_sample, straddles_holdout):
      dev_sample        -- True iff target_end <= dev_end.
      straddles_holdout -- True iff this row WOULD have been "dev" under the superseded D8 rule
                            (data_month <= dev_cutoff_month) but isn't under D20, because
                            target_end lands after dev_end -- i.e. its target_proxy label would
                            use holdout (2025+) prices. False for rows D8 never called dev either.
    """
    old_rule_dev = data_month <= dev_cutoff_month
    new_rule_dev = bool(pd.notna(target_end) and pd.Timestamp(target_end) <= dev_end)
    return new_rule_dev, bool(old_rule_dev and not new_rule_dev)


# =================================================================================== price helpers
def price_on(wide: pd.DataFrame, ticker: str, date: pd.Timestamp) -> float:
    date = pd.Timestamp(date).normalize()
    if ticker not in wide.columns or date not in wide.index:
        return float("nan")
    v = wide.loc[date, ticker]
    return float(v) if pd.notna(v) else float("nan")


def basket_return(wide: pd.DataFrame, tickers: list[str], d0: pd.Timestamp, d1: pd.Timestamp) -> float:
    """Equal-weight simple return of `tickers` from close(d0) to close(d1); NaN if any leg is missing."""
    rets = []
    for tk in tickers:
        p0, p1 = price_on(wide, tk, d0), price_on(wide, tk, d1)
        if pd.isna(p0) or pd.isna(p1) or p0 == 0:
            return float("nan")
        rets.append(p1 / p0 - 1.0)
    return float(np.mean(rets))


def hedged_return(wide: pd.DataFrame, d0: pd.Timestamp, d1: pd.Timestamp) -> float:
    """EW(BASKET) return - EW(HEDGE) return, close(d0) -> close(d1), adjusted closes."""
    b, h = basket_return(wide, BASKET, d0, d1), basket_return(wide, HEDGE, d0, d1)
    if pd.isna(b) or pd.isna(h):
        return float("nan")
    return b - h


# =================================================================================== feature blocks
def _exclude_flags(index, covid_by_month, extra_exclude=None) -> pd.Series:
    """0/1 series on `index` (sorted 'YYYY-MM' months): 1 for COVID months (covid_by_month==1) and for
    every month listed in `extra_exclude` (docs/DECISIONS.md D21/D36: the COVID-base months of the
    `skip_covid_base` variant are left out of the history exactly like COVID months). A month missing
    from covid_by_month counts as 0."""
    flags = pd.Series(covid_by_month).reindex(index).fillna(0).astype(float)
    flags = (flags == 1.0).astype(float)
    if extra_exclude is not None:
        extra = set(str(m)[:7] for m in extra_exclude)
        flags.loc[flags.index.isin(extra)] = 1.0
    return flags


def aviation_z_tables(md: pd.DataFrame, extra_exclude=None, use_covid_flag: bool = True) -> dict[str, pd.Series]:
    """{col: expanding past-only z-score series (indexed by month)}, COVID months excluded from history.

    `extra_exclude` (optional list of 'YYYY-MM' months) leaves those months out of the history too --
    the D21/D36 `skip_covid_base` variant; the default call (None) is exactly the original behaviour.
    use_covid_flag=False (model v1, D48) ignores the hindsight covid_flag column: only `extra_exclude` months
    (the regime mask's own months, src.lib.sleeves.RegimeMask.skip) are left out of the history."""
    if not use_covid_flag:
        covid = _exclude_flags(md.index, pd.Series(0.0, index=md.index), extra_exclude or [])
    else:
        covid = md["covid_flag"] if extra_exclude is None else _exclude_flags(md.index, md["covid_flag"], extra_exclude)
    return {c: expanding_z(md[c], exclude=covid, past_only=True) for c in AVIATION_COLS}


def casino_index_z_tables(ci: pd.DataFrame, covid_by_month, extra_exclude=None) -> dict[str, pd.Series]:  # covid_by_month may be all-zero (D48)
    """{feature name: expanding past-only z of the casino-jet-index 'excess' series, indexed by month}.
    Same recipe as aviation_z_tables (min 12 months of history, COVID months and `extra_exclude`
    months out of the history). A feature whose source column is missing from `ci` is skipped."""
    exclude = _exclude_flags(ci.index, covid_by_month, extra_exclude)
    out = {}
    for fname, src in CASINO_INDEX_FEATURES.items():
        if src in ci.columns:
            out[fname] = expanding_z(ci[src].astype(float), exclude=exclude, past_only=True)
    return out


def casino_index_columns(ci: pd.DataFrame, covid_by_month, months, extra_exclude=None) -> pd.DataFrame:
    """The F4 columns for the requested `months` (list of 'YYYY-MM'): one row per month, columns
    = each CASINO_INDEX_FEATURES name (the z-score), its `<name>__public` date string (copied from the
    index file's own `<source>__public` stamp, '' when unknown) and CASINO_INDEX_LOOKAHEAD_COL (the
    index file's own look-ahead flag text, '' when absent). A requested month the index file does not
    cover gets NaN / ''. Nothing here looks at prices or targets."""
    z_tables = casino_index_z_tables(ci, covid_by_month, extra_exclude)
    rows = []
    for t in months:
        row = {}
        for fname, src in CASINO_INDEX_FEATURES.items():
            z = z_tables.get(fname)
            row[fname] = float(z.get(t, np.nan)) if z is not None else float("nan")
            pub_col = src + "__public"
            pub = ci[pub_col].get(t, pd.NaT) if pub_col in ci.columns else pd.NaT
            row[fname + "__public"] = _date_str(pub)
        flag = ci["lookahead_flag"].get(t, "") if "lookahead_flag" in ci.columns else ""
        row[CASINO_INDEX_LOOKAHEAD_COL] = "" if pd.isna(flag) else str(flag)
        rows.append(row)
    return pd.DataFrame(rows, index=list(months))


def lag_gaming_block(md: pd.DataFrame, t: str, decision_ts: pd.Timestamp):
    """
    Gaming features for month t-1, or t-2 if t-1's NGCB release isn't yet public as of
    decision_ts. Returns (values dict, lag_used int|None, public_ts Timestamp|NaT).
    """
    for lag in (1, 2):
        m_prev = shift_month(t, -lag)
        if m_prev not in md.index:
            continue
        ngcb_pub = md.loc[m_prev, "ngcb_public"]
        if pd.isna(ngcb_pub) or not (pd.Timestamp(ngcb_pub) < decision_ts):
            continue
        return {c: md.loc[m_prev, c] for c in GAMING_COLS}, lag, pd.Timestamp(ngcb_pub)
    return {c: float("nan") for c in GAMING_COLS}, None, pd.NaT


def tfmsc_conservative_lag1(md: pd.DataFrame, z_tables: dict, t: str, decision_ts: pd.Timestamp):
    """
    Conservative (assumption-free) Sleeve-B(ii) TFMSC variant for TFMSC_AVIATION_COLS.

    Month t's own TFMSC data is NOT public under the conservative assumption until
    tfmsc_conservative_public(t) (~31 days after month t ends), which is AFTER decision_ts(t) in
    every row (HANDOFF: TFMSC "too late live") -- so it cannot be used here at all. Month t-1's
    TFMSC data, however, is public by tfmsc_conservative_public(t-1) (~1 month after t-1 ends,
    i.e. early in month t), which IS before decision_ts(t) (checked per row, same pattern as
    lag_gaming_block). Returns (values dict for TFMSC_AVIATION_COLS, public_ts Timestamp|NaT).
    """
    m_prev = shift_month(t, -1)
    if m_prev not in md.index:
        return {c: float("nan") for c in TFMSC_AVIATION_COLS}, pd.NaT
    cons_pub = md.loc[m_prev, "tfmsc_conservative_public"]
    if pd.isna(cons_pub) or not (pd.Timestamp(cons_pub) < decision_ts):
        return {c: float("nan") for c in TFMSC_AVIATION_COLS}, pd.NaT
    return {c: z_tables[c].get(m_prev, float("nan")) for c in TFMSC_AVIATION_COLS}, pd.Timestamp(cons_pub)


def control_value_and_public(factors_df: pd.DataFrame, decision_ts: pd.Timestamp, col: str):
    """
    Same point-in-time eligibility rule as src/lib/factors.as_of() for a single column, but also
    returns the winning row's own `__public` date (as_of() only returns the value).

    NOTE (D3 strictness, flagged in review as a latent gap, zero occurrences today): D3 treats a
    release as public at 17:00 ET on its date, so strictly a factor published ON decision_ts's own
    calendar date should NOT be usable at that day's 09:30 decision (`<` not `<=`). This function
    deliberately keeps `<=` to match src/lib/factors.as_of() (DO-NOT-EDIT, also `<=`) exactly, per
    this function's own docstring/contract and the tests that check the two agree
    (tests/test_features.py::test_control_value_and_public_matches_factors_as_of; the review
    suite's test_controls_independent_recompute_and_sanctioned_reader). In the real data the
    smallest control-to-decision gap is 14 days (see notes/OWNER_DIRECTIVES.md review), so this
    never actually admits a same-day release -- tightening it would require changing as_of() too
    (owned by a different job).
    """
    pub_col = col + "__public"
    if pub_col not in factors_df.columns or col not in factors_df.columns:
        return float("nan"), pd.NaT
    eligible = factors_df[
        factors_df[pub_col].notna() & (factors_df[pub_col] < pd.Timestamp(decision_ts).normalize()) & factors_df[col].notna()
    ]
    if eligible.empty:
        return float("nan"), pd.NaT
    row = eligible.iloc[-1]
    return float(row[col]), pd.Timestamp(row[pub_col])


def fresh_control_value(factors_df: pd.DataFrame, decision_ts: pd.Timestamp, col: str):
    """control_value_and_public(), but (NaN, NaT) when that newest release is older than the age limit of its
    frequency (MAX_AGE_DAYS / MAX_AGE_DAYS_QUARTERLY). factors.as_of() has no such limit."""
    val, pub = control_value_and_public(factors_df, decision_ts, col)
    limit = MAX_AGE_DAYS_QUARTERLY if col in QUARTERLY_FACTORS else MAX_AGE_DAYS
    if pd.notna(pub) and (pd.Timestamp(decision_ts).normalize() - pub.normalize()).days > limit:
        print(f"[step7_features] {col}: newest value at {pd.Timestamp(decision_ts).date()} was released {pub.date()}, more than "
              f"{limit} days earlier -- left blank")
        return float("nan"), pd.NaT
    return val, pub


def corp_event_overlap(events: pd.DataFrame, window_start: pd.Timestamp, window_end: pd.Timestamp) -> int:
    """1 if [window_start, window_end] overlaps any flagged corporate-event row (open-ended end_date
    = ongoing), else 0. Diagnostic only (HANDOFF rule 5: 'flag' the MGM bid window), not a feature."""
    for _, ev in events.iterrows():
        starts_before_or_in = ev["start_date"] <= window_end
        still_open = pd.isna(ev["end_date"]) or ev["end_date"] >= window_start
        if starts_before_or_in and still_open:
            return 1
    return 0


def _date_str(ts) -> str:
    return "" if pd.isna(ts) else pd.Timestamp(ts).strftime("%Y-%m-%d")


# =================================================================================== main build
def build_features(
    model_data_path: Path | None = None,
    prices_path: Path | None = None,
    factors_path: Path | None = None,
    corp_events_path: Path | None = None,
    casino_index_path: Path | None = None,
    z_regime: str | None = None,
    regime_inputs: dict | None = None,
) -> pd.DataFrame:
    """One row per data month (see the module docstring).

    z_regime (model v1): which src.lib.sleeves REGIME mask leaves months out of the expanding z history. "policy" =
    the PRIMARY D48 policy-based RESTRICTED state (real time, the same mask Step 2 uses; main() passes it); None (the
    default) = the legacy hindsight covid_flag (D4) behaviour that older callers/tests expect. regime_inputs = load_daily_regime_inputs() result
    (None -> read the files), used for the F5 columns. `casino_index_path` is OPT-IN (None = the
    original columns only, so every older caller and test is unchanged): pass the casino-jet-index
    file to add the F4 columns (CASINO_INDEX_FEATURES + their __public stamps + the look-ahead flag)."""
    md = load_model_data(model_data_path)
    wide = load_price_wide(prices_path)
    factors_df = load_factors_raw(factors_path)
    corp_events = load_corporate_events(corp_events_path)
    if z_regime is None:
        z_excl = None
        z_tables = aviation_z_tables(md)
    else:
        z_excl = regime_exclude_months(md, z_regime)
        z_tables = aviation_z_tables(md, extra_exclude=z_excl, use_covid_flag=False)
    if regime_inputs is None:
        regime_inputs = load_daily_regime_inputs()

    dev_cutoff_month = pd.Timestamp(DEV_END).strftime("%Y-%m")  # superseded D8 rule, kept only to
    dev_end_ts = pd.Timestamp(DEV_END)                          # detect straddles_holdout (D20)
    months = [m for m in md.index if MONTH_START <= m <= MONTH_END]

    ci_cols = None
    if casino_index_path is not None:
        covid_for_ci = md["covid_flag"] if z_regime is None else pd.Series(0.0, index=md.index)
        ci_cols = casino_index_columns(load_casino_jet_index(casino_index_path), covid_for_ci, months,
                                       extra_exclude=z_excl)

    rows = []
    for t in months:
        opsnet_pub = md.loc[t, "opsnet_public"]
        ngcb_pub_t = md.loc[t, "ngcb_public"]
        decision_ts = decision_ts_for(opsnet_pub)
        target_end = target_end_for(ngcb_pub_t)
        pre_close = prev_trading_day(decision_ts, include_self=False)
        opsnet_pub_str, decision_ts_str = _date_str(opsnet_pub), _date_str(decision_ts)
        pre_close_str = _date_str(pre_close)
        dev_sample, straddles_holdout = dev_sample_flags(t, target_end, dev_cutoff_month, dev_end_ts)

        row = {
            "data_month": t,
            "decision_ts": decision_ts_str,
            "target_end": _date_str(target_end),
            "dev_sample": dev_sample,
            "straddles_holdout": straddles_holdout,
            "covid_flag": int(md.loc[t, "covid_flag"]),
            "meta_pre_close_date": pre_close_str,
            "meta_corp_event_flag": corp_event_overlap(corp_events, pre_close, target_end),
            # FX-D7: the proxy label of a holdout row is built from 2025+ prices -> NaN until the holdout is unlocked
            "target_proxy": hedged_return(wide, pre_close, target_end) if dev_sample else float("nan"),
        }

        # --- aviation z-scores ---------------------------------------------------------------
        # OPSNET-sourced columns are public at opsnet_public(t); TFMSC-sourced columns are
        # stamped tfmsc_live_public(t) UNDER THE LABELLED SLEEVE-B(i) ASSUMPTION (see module
        # docstring "TIMING") -- avi_<col>_z_tfmsc_cons below is the assumption-free alternative.
        # FX-D1: the stamp is the LATEST public date over the column's source legs (public_date_for): a mixed TFMSC-minus-
        # OPSNET column needs both; excess_tebpbi is OPSNET-only.
        for c in AVIATION_COLS:
            fname = f"avi_{c}_z"
            row[fname] = z_tables[c].get(t, float("nan"))
            row[fname + "__public"] = _date_str(public_date_for(c, md.loc[[t]]).iloc[0])

        # --- TFMSC conservative variant (month t-1, no live-ADS-B assumption needed) ---------
        cons_vals, cons_pub = tfmsc_conservative_lag1(md, z_tables, t, decision_ts)
        cons_pub_str = _date_str(cons_pub)      # month t-1's own TFMSC AND OPSNET legs are public by then (t-1 < t)
        for c in TFMSC_AVIATION_COLS:
            fname = f"avi_{c}_z_tfmsc_cons"
            row[fname] = cons_vals[c]
            row[fname + "__public"] = cons_pub_str

        # --- gaming t-1 (or t-2 fallback) block ---------------------------------------------
        gaming_vals, lag_used, gaming_pub = lag_gaming_block(md, t, decision_ts)
        row["meta_gaming_lag_used"] = lag_used if lag_used is not None else np.nan
        gaming_pub_str = _date_str(gaming_pub)
        for c in GAMING_COLS:
            fname = f"gaming_{c}_lag"
            row[fname] = gaming_vals[c]
            row[fname + "__public"] = gaming_pub_str

        # --- momentum + VIX, both "up to the prior close" -----------------------------------
        for label, n_days in MOM_WINDOWS.items():
            fname = f"mom_hedged_spread_{label}"
            row[fname] = hedged_return(wide, shift_trading_days(pre_close, -n_days), pre_close)
            row[fname + "__public"] = pre_close_str
        row["vix_prior_close"] = price_on(wide, "^VIX", pre_close)
        row["vix_prior_close__public"] = pre_close_str

        # --- calendar fact -------------------------------------------------------------------
        row["cny_month"] = int(md.loc[t, "cny_month"])
        row["cny_month__public"] = decision_ts_str  # see module docstring: known years in advance

        # --- a-priori draw_away / macro controls --------------------------------------------
        # control_value_and_public() implements the EXACT SAME per-column eligibility rule as
        # src.lib.factors.as_of() (same <=decision_ts / notna filter, same "latest eligible month
        # wins"); tests/test_features.py proves the two agree. as_of() itself is NOT called here,
        # deliberately: it scans and filters all ~200 factor columns on every call, so calling it
        # once per month row (128x) turned a sub-second build into a multi-minute one for a check
        # that a one-time test already covers -- see notes/OWNER_DIRECTIVES.md "time is of the
        # essence" / compute-plan efficiency pass. factors_monthly.csv is still read only via the
        # same file factors.py reads, and only for the 5 columns actually used. On top of as_of()'s rule a
        # value past its age limit is left blank (fresh_control_value).
        for fname, src_col in CONTROL_FACTORS.items():
            val, pub = fresh_control_value(factors_df, decision_ts, src_col)
            row[fname] = val
            row[fname + "__public"] = _date_str(pub)

        # --- F5 / A2: point-in-time regime features (as of the decision day, strict D3 rule) ------------------------
        for fname, src_col in F5_FACTOR_FEATURES.items():
            val, pub = fresh_control_value(factors_df, decision_ts, src_col)
            row[fname] = val
            row[fname + "__public"] = _date_str(pub)
        for fname, (key, src_col) in F5_DAILY_FEATURES.items():
            if key in regime_inputs:
                val, pub = daily_value_strictly_before(regime_inputs[key], src_col, decision_ts)
            else:
                val, pub = float("nan"), pd.NaT
            row[fname] = val
            row[fname + "__public"] = _date_str(pub)

        # --- F4: casino-jet-index z-scores (opt-in; see the module docstring's look-ahead caveat) --
        if ci_cols is not None:
            for fname in CASINO_INDEX_FEATURES:
                row[fname] = ci_cols.loc[t, fname]
                row[fname + "__public"] = ci_cols.loc[t, fname + "__public"]
            row[CASINO_INDEX_LOOKAHEAD_COL] = ci_cols.loc[t, CASINO_INDEX_LOOKAHEAD_COL]
            # FX-M3 conservative twins: the previous month's index z (public a month earlier, so before decision_ts)
            prev = shift_month(t, -1)
            for lname, base in CASINO_INDEX_LAG1.items():
                if prev in ci_cols.index:
                    row[lname] = ci_cols.loc[prev, base]
                    row[lname + "__public"] = ci_cols.loc[prev, base + "__public"]
                else:
                    row[lname], row[lname + "__public"] = float("nan"), ""

        rows.append(row)

    out = pd.DataFrame(rows)
    _assert_no_lookahead(out)
    return out


def _assert_no_lookahead(df: pd.DataFrame) -> None:
    """Every `<feature>__public` date must be before that row's decision day: a release dated on the day itself counts
    from 17:00 (D3), the decision is at 09:30. KNOWN_IN_ADVANCE may carry the decision day. Raises on violation."""
    decision = pd.to_datetime(df["decision_ts"]).dt.normalize()
    pub_cols = [c for c in df.columns if c.endswith("__public")]
    problems = []
    for c in pub_cols:
        pub = pd.to_datetime(df[c].replace("", pd.NA))
        bad = pub.notna() & (pub > decision if c.removesuffix("__public") in KNOWN_IN_ADVANCE else pub >= decision)
        if bad.any():
            problems.append((c, df.loc[bad, "data_month"].tolist()))
    if problems:
        raise AssertionError(f"Look-ahead detected in {len(problems)} column(s): {problems}")


# =================================================================================== catalog
def build_feature_catalog(include_casino_index: bool = False) -> pd.DataFrame:
    """Static documentation table: one row per non-__public column in features_monthly.csv.
    `include_casino_index=True` adds the rows for the F4 columns (use it whenever build_features was
    given a casino_index_path, so every written column is documented)."""
    rows = [
        # id / sample columns
        dict(feature="data_month", source_column="model_data.csv:month", category="id",
             public_time_rule="n/a (row key, the signal month itself)", transformation="n/a"),
        dict(feature="decision_ts", source_column="derived (release_calendar opsnet_public via model_data.csv)",
             category="id", public_time_rule="next NYSE session after opsnet_public(t)",
             transformation="calendar.next_trading_day(opsnet_public(t), include_self=False)"),
        dict(feature="target_end", source_column="derived (release_calendar ngcb_public via model_data.csv)",
             category="id", public_time_rule="next NYSE session after ngcb_public(t)",
             transformation="calendar.next_trading_day(ngcb_public(t), include_self=False)"),
        dict(feature="dev_sample", source_column="derived from src.config.DEV_END", category="id",
             public_time_rule="n/a",
             transformation="docs/DECISIONS.md D20 (supersedes D8): target_end <= DEV_END "
                             "('2024-12-31') -- the WHOLE window (decision through target/exit) "
                             "must be on or before the dev cutoff, not just the signal month t; "
                             "see straddles_holdout"),
        dict(feature="straddles_holdout", source_column="derived (decision_ts/target_end vs DEV_END)",
             category="id", public_time_rule="n/a",
             transformation="docs/DECISIONS.md D20: True iff data_month <= DEV_END's month "
                             "(the superseded D8 rule would have called this row dev) but "
                             "target_end > DEV_END, i.e. target_proxy's label uses 2025+ "
                             "(holdout) prices -- e.g. data months 2024-11 and 2024-12"),
        # meta / diagnostic (not model inputs)
        dict(feature="covid_flag", source_column="model_data.csv:covid_flag", category="meta",
             public_time_rule="n/a (researcher-defined ex-post window, 2020-03..2022-06)",
             transformation="pass-through; downstream must skip covid_flag==1 rows per project rules"),
        dict(feature="meta_pre_close_date", source_column="derived", category="meta",
             public_time_rule="n/a",
             transformation="prev_trading_day(decision_ts, include_self=False) -- last close known before decision"),
        dict(feature="meta_gaming_lag_used", source_column="derived", category="meta",
             public_time_rule="n/a",
             transformation="1 if month t-1 NGCB data was public before decision_ts, 2 if t-2 fallback used, blank if neither"),
        dict(feature="meta_corp_event_flag", source_column="data/corporate_events.csv", category="meta",
             public_time_rule="n/a",
             transformation="1 if [meta_pre_close_date, target_end] overlaps an exclude_flag==1 event "
                             "for MGM/WYNN/RRR/BYD or ticker=='ALL' (e.g. MGM People Inc. bid window, "
                             "2020 Nevada-ordered casino shutdown), else 0"),
        # target
        dict(feature="target_proxy", source_column="data/ohlcv_daily.csv adj_close (MGM,WYNN,RRR,BYD)",
             category="target",
             public_time_rule="target_end (realized AT/AFTER decision_ts -- NEVER usable as a feature)",
             transformation="[EW(MGM,WYNN) - EW(RRR,BYD)] simple return, close(meta_pre_close_date) -> "
                             "close(target_end), adjusted closes. PROXY ONLY: no costs, no intraday fill "
                             "-- step7_model.py's engine-computed target replaces this."),
    ]

    avi_opsnet_rule = (
        "opsnet_public(t) (history used by the expanding z excludes covid months and only "
        "ever contains months strictly before t, whose own opsnet_public is earlier still)")
    avi_tfmsc_rule = (
        "tfmsc_live_public(t) -- first NYSE session of month t+1. SOURCE IS FAA TFMSC, NOT "
        "OPSNET (HANDOFF dictionary); TFMSC normally posts up to 31 days after month end "
        "('too late live', HANDOFF Sleeve B note). ASSUMPTION: live ADS-B tracking matches "
        "month-t's eventual TFMSC count (HANDOFF Sleeve B version (i)) -- this is a LABELLED "
        "ASSUMPTION, not an observed release date. See avi_<col>_z_tfmsc_cons for the "
        "assumption-free conservative (Sleeve B version (ii)) variant.")
    avi_xform = ("src.lib.signals.expanding_z(model_data[col], exclude=<D48 regime-mask months>, past_only=True, "
                 "min_periods=12, ddof=1)")
    for c in AVIATION_COLS:
        rule = avi_tfmsc_rule if c in TFMSC_AVIATION_COLS else avi_opsnet_rule
        rows.append(dict(feature=f"avi_{c}_z", source_column=f"model_data.csv:{c}", category="aviation",
                          public_time_rule=rule, transformation=avi_xform))

    cons_rule = (
        "tfmsc_conservative_public(t-1) -- HANDOFF Sleeve B version (ii), assumption-free. "
        "Month t's own TFMSC is not public under the conservative (31-days-after-month-end) "
        "timing until AFTER decision_ts(t), so this variant uses month t-1's TFMSC-derived "
        "z-score instead; tfmsc_conservative_public(t-1) (~1 month after t-1 ends) IS before "
        "decision_ts(t). No live-ADS-B assumption needed -- see tfmsc_conservative_lag1().")
    cons_xform = ("same avi_<col>_z z-table (src.lib.signals.expanding_z, min_periods=12, ddof=1), "
                  "value read at month t-1 instead of month t")
    for c in TFMSC_AVIATION_COLS:
        rows.append(dict(feature=f"avi_{c}_z_tfmsc_cons", source_column=f"model_data.csv:{c} (month t-1)",
                          category="aviation", public_time_rule=cons_rule, transformation=cons_xform))

    gaming_rule = "ngcb_public(t-1) if < decision_ts(t), else ngcb_public(t-2) -- see meta_gaming_lag_used"
    for c in GAMING_COLS:
        rows.append(dict(feature=f"gaming_{c}_lag", source_column=f"model_data.csv:{c} (month t-1 or t-2)",
                          category="gaming", public_time_rule=gaming_rule,
                          transformation="raw NGCB-month value, no transform; lag chosen per-row"))

    for label, n_days in MOM_WINDOWS.items():
        rows.append(dict(
            feature=f"mom_hedged_spread_{label}",
            source_column="data/ohlcv_daily.csv adj_close (MGM,WYNN,RRR,BYD)", category="momentum",
            public_time_rule="meta_pre_close_date (last close known before decision_ts)",
            transformation=f"{n_days}-trading-day EW(MGM,WYNN)-EW(RRR,BYD) hedged return ending at the prior close",
        ))

    rows.append(dict(feature="vix_prior_close", source_column="data/ohlcv_daily.csv adj_close (^VIX)",
                      category="macro", public_time_rule="meta_pre_close_date",
                      transformation="level, no transform"))

    rows.append(dict(feature="cny_month", source_column="model_data.csv:cny_month", category="calendar",
                      public_time_rule="n/a (calendar fact, knowable years in advance; __public set "
                                        "= decision_ts by convention, see KNOWN_IN_ADVANCE)",
                      transformation="0/1 indicator, no transform"))

    rationale = {
        "ctrl_macau_ggr_yoy": "Macau is Vegas's main competing whale-gambling destination; MGM/WYNN "
            "(not RRR/BYD) also directly operate Macau casinos, so Macau GGR swings add non-Vegas "
            "noise to the hedged spread (ANALYSIS_PLAN 'VEGAS FOCUS': exposure control + draw-away).",
        "ctrl_consumer_sentiment": "Broad US consumer/discretionary-spend control (FRED UMCSENT), "
            "standard for any consumer-discretionary equity spread.",
        "ctrl_jet_fuel_gulf_coast_yoy": "Jet fuel cost is a direct input to the cost of flying a "
            "private jet to Vegas; rising fuel costs could suppress the very jet traffic the aviation "
            "signals measure (ANALYSIS_PLAN draw-away category 'airfare/jet fuel').",
        "ctrl_tsa_travelers_yoy": "National air-travel-demand control (ANALYSIS_PLAN draw-away "
            "'TSA volumes'): separates a Vegas-specific jet signal from a broad travel-demand cycle.",
        "ctrl_sp500_yoy": "Broad wealth-effect control: discretionary gambling spend by high-net-worth "
            "visitors plausibly tracks aggregate equity wealth (ANALYSIS_PLAN 'luxury/wealth proxies').",
    }
    for fname, src_col in CONTROL_FACTORS.items():
        rows.append(dict(
            feature=fname, source_column=f"data/factors_monthly.csv:{src_col} via src.lib.factors.as_of",
            category="draw_away", public_time_rule="per-factor <col>__public (see data/factor_catalog.csv); blank when the newest "
                                                   f"release is more than {MAX_AGE_DAYS} days old",
            transformation="as-of value, no further transform",
        ))
        rows[-1]["rationale"] = rationale[fname]

    if include_casino_index:
        ci_rule = (
            "the index file's own `<source>__public` stamp: the OPSNET public date of month t (the "
            "'excess' series subtracts the OPSNET national control), i.e. at or before decision_ts(t). "
            "The index itself is built from FAA TFMSC arrival counts, so its stamp rests on the labelled "
            "live-ADS-B assumption of Sleeve B(i) (HANDOFF Sleeve B note), not on an observed release date.")
        ci_xform = ("src.lib.signals.expanding_z(<source series>, exclude=<D48 regime-mask months>, past_only=True, "
                    "min_periods=12, ddof=1)")
        for fname, src in CASINO_INDEX_FEATURES.items():
            learned = fname in CASINO_INDEX_LEARNED
            rows.append(dict(
                feature=fname, source_column=f"data/casino_plane/casino_jet_index_monthly.csv:{src}",
                category=(CASINO_INDEX_LEARNED_CATEGORY if learned else "casino_index"),
                public_time_rule=ci_rule, transformation=ci_xform,
                rationale=("LEARNED type propensities (fitted on 2019-2024 ADS-B/OpenSky sample weeks): "
                           "LOOK-AHEAD for months before those weeks -- see meta_cji_lookahead. F4 results that "
                           "use this column are optimistic upper bounds." if learned else
                           "UNLEARNED a-priori propensities (constants chosen without looking at the samples): "
                           "no look-ahead. The clean companion of the learned column.")))
        for lname, base in CASINO_INDEX_LAG1.items():
            rows.append(dict(
                feature=lname, source_column=f"previous month's {base}",
                category=(CASINO_INDEX_LEARNED_CATEGORY if base in CASINO_INDEX_LEARNED else "casino_index"),
                public_time_rule="the previous month's own stamp (before decision_ts)",
                transformation="month t-1 value of " + base,
                rationale="FX-M3 conservative twin (F4c): the index rests on the live-ADS-B assumption, so the twin uses last month's value."))
        rows.append(dict(
            feature=CASINO_INDEX_LOOKAHEAD_COL,
            source_column="data/casino_plane/casino_jet_index_monthly.csv:lookahead_flag", category="meta",
            public_time_rule="n/a", transformation="text copy: lookahead_full | lookahead_partial | "
            "in_sample_month | after_training_clean (months relative to the sample weeks the learned "
            "propensities were fitted on); never a model input"))

    for fname, src_col in F5_FACTOR_FEATURES.items():
        rows.append(dict(
            feature=fname, source_column=f"data/factors_monthly.csv:{src_col} (as-of reader)", category="regime_f5",
            public_time_rule="per-factor <col>__public strictly before the decision day (D3); blank when the newest release is "
                             f"more than {MAX_AGE_DAYS_QUARTERLY if src_col in QUARTERLY_FACTORS else MAX_AGE_DAYS} days old",
            transformation="as-of value, no further transform",
            rationale="A2/F5 point-in-time regime feature (D43): a data-driven read of the online / in-person / travel regime."))
    for fname, (key, src_col) in F5_DAILY_FEATURES.items():
        rows.append(dict(
            feature=fname, source_column=f"{'data/regime/in_person_share_daily.csv' if key == 'in_person' else 'data/regime/regime_daily.csv'}:{src_col}",
            category="regime_f5", public_time_rule="latest daily row dated strictly before the decision day (D3 17:00 ET rule); NaN when the file is >5 days stale",
            transformation="as-of value, no further transform (NaN before the series starts -> mean-imputed by the trainer)",
            rationale="A2/F5 point-in-time regime feature (D43)."))

    cat = pd.DataFrame(rows)
    for col in ("feature", "source_column", "category", "public_time_rule", "transformation", "rationale"):
        if col not in cat.columns:
            cat[col] = ""
    cat = cat.fillna("")
    return cat[["feature", "source_column", "category", "public_time_rule", "transformation", "rationale"]]


def _spot_check_controls_against_sanctioned_reader(features: pd.DataFrame) -> None:
    """
    One-time (not per-row -- see build_features' control block for why) sanity check that
    control_value_and_public()'s values agree with the sanctioned src.lib.factors.as_of() reader,
    on the single most recent row (the one most likely to be affected by any future change to
    factors_monthly.csv's schema), and that the table holds this value there, or a blank when it is
    past its age limit (as_of() has none). The exhaustive, all-rows version of this check lives in
    tests/test_features.py (test_control_value_and_public_matches_factors_as_of), which uses a
    tiny synthetic factors table precisely so it stays fast.
    """
    last = features.iloc[-1]
    decision_ts = pd.Timestamp(last["decision_ts"])
    sanctioned, factors_df = factors_as_of(decision_ts), load_factors_raw()
    for fname, src_col in CONTROL_FACTORS.items():
        value, _pub = control_value_and_public(factors_df, decision_ts, src_col)
        fresh, _pub = fresh_control_value(factors_df, decision_ts, src_col)
        for got, ref in ((value, sanctioned.get(src_col, float("nan"))), (last[fname], fresh)):
            both_nan = pd.isna(got) and pd.isna(ref)
            if not (both_nan or abs(got - ref) < 1e-9):
                raise AssertionError(f"{fname} ({src_col}) disagrees with factors.as_of(): {got!r} != {ref!r}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # F4 columns are added whenever the casino-jet-index file exists (model v1); without it the output
    # is exactly the original 53-column table.
    casino_path = CASINO_INDEX_CSV if CASINO_INDEX_CSV.exists() else None
    features = build_features(casino_index_path=casino_path, z_regime="policy")
    catalog = build_feature_catalog(include_casino_index=casino_path is not None)
    _spot_check_controls_against_sanctioned_reader(features)

    # Every base column (other than its own __public companion) must be documented.
    base_cols = [c for c in features.columns if not c.endswith("__public")]
    missing = sorted(set(base_cols) - set(catalog["feature"]))
    if missing:
        raise AssertionError(f"feature_catalog.csv is missing rows for: {missing}")

    features.to_csv(FEATURES_CSV, index=False)
    catalog.to_csv(CATALOG_CSV, index=False)

    n_dev = int(features["dev_sample"].sum())
    print(f"Wrote {FEATURES_CSV} ({len(features)} rows, {n_dev} dev / {len(features) - n_dev} post-2024-12)")
    print(f"Wrote {CATALOG_CSV} ({len(catalog)} documented columns)")


if __name__ == "__main__":
    main()
