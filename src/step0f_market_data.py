"""
step0f_market_data.py  --  job "market_yf"

What this reads:
    - yfinance (live download, no key) for daily OHLCV on the casino/travel universe
      plus extra "other signal" tickers (peers, Macau names, FX, rates, commodities).
    - FRED's keyless CSV endpoint (https://fred.stlouisfed.org/graph/fredgraph.csv)
      for macro series.
  This is the owner's original get_market_data.py (left untouched in the project root),
  copied and extended per HANDOFF.md step 0.

What this writes (all in data/, this job owns these files):
    - data/ohlcv_daily.csv        long format: date, ticker, open, high, low, close
                                   (TRULY unadjusted -- splits undone, see note below),
                                   adj_close (yfinance's split+dividend adjusted close,
                                   untouched), volume (true as-traded shares), dollar_volume
    - data/prices_daily.csv       wide adjusted closes, one column per ticker
    - data/corporate_actions.csv  date, ticker, dividend (TRUE as-paid $/share, splits
                                   undone), split_ratio (nonzero rows only)
    - data/macro_daily.csv        FRED series, long format, native (as-published) frequency,
                                   with a release_lag_days_assumed column per series so later
                                   steps can shift macro data forward and avoid look-ahead,
                                   plus known_date_assumed (= date + lag, for convenience) and
                                   shutdown_risk_flag (1 = a federal shutdown is known to have
                                   pushed the real release later than release_lag_days_assumed
                                   suggests for this obs date -- see SHUTDOWN_WINDOWS below;
                                   treat known_date_assumed as unreliable, verify before use)
    - data/market_macro_monthly.csv  month-end adjusted closes + monthly mean of each macro
                                   series (same idea as the owner's original file). NOTE: this
                                   joins macro by OBSERVATION month with NO release lag applied
                                   (same as the owner's original script) -- any model using
                                   this file directly must still lag the macro columns itself
                                   using macro_daily.csv's release_lag_days_assumed; this file
                                   is a convenience snapshot, not a look-ahead-safe table.
  Scratch / validation output (not owned elsewhere, ok to write under data/raw/):
    - data/raw/market_yf_validation.txt  plain-text validation report (also printed)

Run from the project root:
    python -m src.step0f_market_data

Known limitations (see validation report for full detail):
    - SPLIT UN-ADJUSTMENT: yfinance's history(auto_adjust=False) still returns OHLC,
      Dividends that are SPLIT-adjusted (a known yfinance quirk -- only dividend adjustment
      is toggled by auto_adjust, split adjustment is always applied to "Close" etc). Since
      this job's spec requires a truly unadjusted close (to adjust intraday/Databento data
      later), we undo splits ourselves: see apply_split_unadjustment() below. Only CHDN
      (3:1 on 2019-01-28, 2:1 on 2023-05-22) and XLY (2:1 on 2025-12-05) have splits in this
      universe; MGM/WYNN/SPY/BYD/RRR/LVS/CZR have none and are unaffected either way.
    - CZR IDENTITY HAZARD: yfinance's "CZR" ticker before the 2020-07-20 Eldorado/Caesars
      merger is actually Eldorado Resorts (ERI, ~$45 in mid-2018). Databento's "CZR" symbol
      for the same pre-merger dates is the OLD Caesars Entertainment (~$12). Daily (this
      file, via yfinance) and intraday (Databento) CZR data must NOT be mixed before
      2020-07-21 -- they are different companies with the same later ticker.
    - FRED series BAMLH0A0HYM2 (ICE BofA HY OAS): FRED's public keyless CSV endpoint only
      serves recent history for this series (ICE license restriction on public
      redistribution) -- we get it from ~2023-10 onward only, not back to 2015. This is a
      known FRED limitation, not a bug in this script. (If a full-history credit-spread proxy
      is wanted later, FRED's keyless BAA10Y, or an HYG/IEF ratio from yfinance, go back
      further -- not fetched here since it's outside this job's exact spec.)
    - release_lag_days_assumed is an ASSUMPTION (documented inline in FRED_SERIES below),
      measured as calendar days after the date FRED stamps the observation (which for
      monthly series is the 1st of the period) until the value is actually public. Later
      steps should treat a macro value as "known" only on obs_date + release_lag_days_assumed,
      or later. These are sized conservatively (checked against actual 2024 BLS/BEA/UMich
      release calendars) but are NOT valid during a federal government shutdown -- see
      SHUTDOWN_WINDOWS and the shutdown_risk_flag column: a 2018-12/2019-01 shutdown delayed
      BEA's Personal Income release (DSPIC96, PSAVERT) for Oct-Dec 2018 data to ~2019-03-01,
      and the 2025-2026 shutdown (funding lapsed 2025-10-01) disrupted both BLS (UNRATE has no
      2025-10-01 observation at all -- the October household survey was not collected; ICSA
      weeks 2025-09-27..2025-11-15 were bulk-released ~5-8 weeks late) and, more severely, BEA's
      Personal Income release: DSPIC96/PSAVERT built up a backlog that pushed obs months
      2025-09 through 2026-02 to real lags of roughly 68-115 days (vs. the normal 62-day
      assumption), confirmed via ALFRED vintage_date queries (see SHUTDOWN_WINDOWS for the
      per-month dates) and not fully cleared until the 2026-03 obs month. Rows in those windows
      are flagged, not corrected to an exact per-row date, because exact BEA/BLS release
      calendars were not independently cross-checked beyond the specific ALFRED first-release
      dates recorded in SHUTDOWN_WINDOWS's comments.
    - HK tickers (0027.HK, 1928.HK, 2282.HK, 1128.HK) are priced in HKD, not USD; mixing them
      with USD series downstream needs an FX conversion. CNY=X, DX-Y.NYB, ^TNX, ^VIX have
      volume=0 throughout (index/FX/rate quotes, not traded shares), so dollar_volume=0 for
      those too. CL=F has the real negative WTI print on 2020-04-20 (-37.63) -- a known market
      event, not a data error; log-returns on CL=F will break on that one day.
    - HK tickers also carry ~15 rows each of O=H=L=C with volume=0 -- yfinance artifacts on
      typhoon closures (e.g. 2016-08-02, 2016-10-21, 2017-08-23, where ^HSI correctly has no
      row at all) and HKEX half-day sessions (Dec 24, Dec 31, Lunar New Year eve, where ^HSI
      shows real trading). 2023-09-01 and 2023-09-08 (typhoon / black rainstorm) are correctly
      absent, not zero-volume. A handful of rows also have internally inconsistent OHLC
      (1128.HK 2022-01-27 & 2023-11-20; 2282.HK 2023-12-29 & 2024-11-13; ~55 rows in CNY=X).
      None of these are core tickers; downstream code should drop or mask them rather than
      trust them as real trading days.
    - prices_daily.csv mixes trading calendars (US, HK, FX, futures) -- rows are NaN on days a
      given market was closed. Downstream code should align/forward-fill explicitly rather
      than assume a common calendar.
    - market_macro_monthly.csv's LAST row is whatever partial calendar month is in progress when
      this script runs (e.g. a run on 2026-10-03 produces a "2026-10" row built from only 1-2
      trading days) -- it is not a real month-end and should be dropped or treated as
      provisional by any downstream step that assumes one row per completed month.
"""
import time
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yfinance as yf

from src.config import CORE, DATA, HEDGE_PRIMARY, HEDGE_ROBUST, RAW, SAMPLE_START

warnings.filterwarnings("ignore")

TODAY = datetime.today().strftime("%Y-%m-%d")

# ---------------------------------------------------------------- universe
# Core trades, gaming-peer hedges, Macau names, market/FX/vol (from HANDOFF + owner's script)
CORE_TICKERS = ["MGM", "WYNN", "CZR", "LVS", "RRR", "BYD", "SPY", "^HSI", "CNY=X", "^VIX"]

# Extra "other signal" series requested for this job
EXTRA_TICKERS = [
    "MLCO",      # Melco Resorts (Macau peer, US-listed)
    "PENN",      # Penn Entertainment (regional casino peer)
    "CHDN",      # Churchill Downs (gaming/racing peer)
    "XLY",       # Consumer discretionary sector ETF
    "JETS",      # US Global Jets ETF (airline/travel proxy)
    "0027.HK",   # Galaxy Entertainment (HKEX)
    "1928.HK",   # Sands China (HKEX)
    "2282.HK",   # MGM China Holdings (HKEX)
    "1128.HK",   # Wynn Macau (HKEX)
    "DX-Y.NYB",  # US Dollar Index
    "CL=F",      # WTI crude front-month future
    "^TNX",      # 10-year Treasury yield (x10)
]

ALL_TICKERS = CORE_TICKERS + EXTRA_TICKERS

# Tickers the validation step checks hardest against the NYSE calendar (US-listed, liquid,
# full history expected back to SAMPLE_START). HK names and FX/futures/index trade on their
# own calendars so we don't hold them to the NYSE schedule.
NYSE_CORE_FOR_CALENDAR_CHECK = ["MGM", "WYNN", "RRR", "BYD", "SPY", "CZR", "LVS"]

# ---------------------------------------------------------------- FRED macro series
# code -> (friendly name, native frequency, assumed release lag in days after the
# FRED-stamped observation date, short note on why)
#
# Lags were checked against ACTUAL 2024 release calendars (BLS Employment Situation, BEA
# Personal Income and Outlays, UMich final reading) and sized so obs_date + lag is ON OR AFTER
# every 2024 release date (see tests/test_step0_market_yf.py::test_release_lag_not_too_early),
# with a couple of days of buffer on top of the worst 2024 month:
#   UNRATE worst case (Dec-2024 data, delayed by the holiday calendar): released +40d -> lag 41
#   DSPIC96/PSAVERT worst case (several months tied): released +60d -> lag 62
#   UMCSENT: see FIX note just below the dict (lag 33, not 31 -- the old "Aug-2024 +29d" worst
#   case was wrong; Jul-2019 and Jan-2024 are both +32d).
# These lags are NOT valid during a federal government shutdown -- see SHUTDOWN_WINDOWS below.
#
# FIX (BLOCKING, round-2 tester, step0_followups): UMCSENT's lag was 31d, sized off a wrong
# "Aug-2024 +29d" worst case. UMich's FINAL reading is released at 10:00 ET on a Friday that can
# fall as late as the first Friday of month t+1, which is obs+32d in the worst case the tester
# found live-confirmed twice: (1) Jul-2019 final (98.4) released Fri 2019-08-02 -- obs 2019-07-01
# + old lag 31 = 2019-08-01, ONE DAY BEFORE the real release (CNBC article JSON-LD datePublished
# 2019-08-02T14:01:58Z, https://www.cnbc.com/2019/08/02/us-consumer-sentiment-july-2019-final.html;
# ALFRED first vintage 2019-08-02); (2) Jan-2024 final (79.0) released Fri 2024-02-02 -- obs
# 2024-01-01 + old lag 31 = 2024-02-01, again one day early (Bloomberg 2024-02-02 "US Consumer
# Sentiment Increases Sharply at Start of 2024"; ALFRED first vintage 2024-02-02). Both were
# real look-ahead in data/factors_monthly.csv's mkt_consumer_sentiment__public for dev-sample
# months 2019-07 and 2024-01 (tests/test_step0_followups.py::
# test_r2_umcsent_public_not_before_umich_final_date, BLOCKING). A full ALFRED first-release
# scan of every 2015+ UMCSENT obs (data/raw/tester2_alfred_first_release_UMCSENT.csv, excluding
# the one Mar-2018 FRED-ingestion outlier which is handled separately, see below) confirms 32
# days is the worst observed first-release lag, so lag=33 covers it with a 1-day buffer and
# lands strictly after the 10:00 ET release day in every case checked
# (tests/test_step0_followups.py::test_r2_umcsent_lag_covers_alfred_first_release_lags).
FRED_SERIES = {
    "DSPIC96":      ("real_disp_income",   "M", 62, "BEA Personal Income release, ~month t+1 end, obs dated month t start"),
    "UMCSENT":      ("consumer_sentiment", "M", 33, "UMich final release, ~month t end, obs dated month t start; FIX "
                                                      "(round-2 tester, step0_followups): raised from 31 to 33 -- the "
                                                      "final reading can land on the first Friday of t+1, up to obs+32d "
                                                      "(Jul-2019 and Jan-2024 both +32d, ALFRED- and press-confirmed); "
                                                      "31 was 1 day too early for those two dev-sample months."),
    "UNRATE":       ("unemployment",       "M", 41, "BLS Employment Situation, first Friday of month t+1 (can slip into t+2 around holidays)"),
    "GASREGW":      ("gas_price",          "W", 1,  "EIA weekly retail gasoline, published same day (Monday)"),
    "T10Y2Y":       ("t10y2y_spread",      "D", 1,  "Treasury par yield curve, published next business day"),
    "BAMLH0A0HYM2": ("hy_oas_spread",      "D", 1,  "ICE BofA HY OAS, published next business day (see note: public CSV truncated to recent history)"),
    "ICSA":         ("initial_claims",     "W", 5,  "DOL initial claims, obs week ends Sat, released following Thu"),
    "VIXCLS":       ("vix_fred",           "D", 1,  "CBOE VIX close, published next business day"),
    "DCOILWTICO":   ("wti_spot",           "D", 14, "EIA WTI spot -- ALFRED 2024 vintages show first-release lag median 6d, p75 8d, max 40d "
                                                      "(2024-05-31 obs reached FRED 2024-06-11+, 29-40d late); 14d covers most of that tail. "
                                                      "WTI is a visible market price (see CL=F) so the real look-ahead risk from the residual "
                                                      "tail is small."),
    "PSAVERT":      ("personal_saving_rate", "M", 62, "Same BEA Personal Income release as DSPIC96"),
}

# Known federal-government-shutdown windows where the lags above are known to UNDERSTATE the
# true release delay. series_code -> list of (obs_month_start, obs_month_end) INCLUSIVE date
# ranges (by the FRED-stamped observation date). Rows whose date falls in one of these windows
# get shutdown_risk_flag=1 in macro_daily.csv: treat known_date_assumed as unreliable for them
# and verify the actual release date before using. Windows are sized from ACTUAL first-release
# dates measured via ALFRED's keyless vintage endpoint (alfred.stlouisfed.org/graph/
# alfredgraph.csv?id=CODE&vintage_date=...), not guessed -- see the per-series evidence below --
# which is why shutdown_risk_flag is a flag (verify before use) and not a silent per-row lag
# override (release_lag_days_assumed stays one constant per series so a single, auditable number
# governs the "normal", non-shutdown case).
SHUTDOWN_WINDOWS = {
    # 35-day shutdown 2018-12-22 -> 2019-01-25 hit Commerce/BEA; the backlog delayed BEA's
    # Personal Income release (DSPIC96, PSAVERT) for several obs months in a row, not just the
    # shutdown months themselves -- confirmed via ALFRED first-release vintage scans:
    #   obs 2018-10-01: first released 2018-11-29  (on time, not flagged)
    #   obs 2018-11-01: first released 2018-12-21  (on time, not flagged)
    #   obs 2018-12-01: first released 2019-03-01  (~87d; assumed 62d -> 2019-02-01, 28d early)
    #   obs 2019-01-01: first released 2019-03-29  (~87d; assumed 62d -> 2019-03-04, 25d early)
    #   obs 2019-02-01: first released 2019-04-29  (~87d; assumed 62d -> 2019-04-04, 25d early)
    #   obs 2019-03-01: first released ~2019-05-31 (back on the normal ~62d schedule -- window
    #     stops here)
    # i.e. the release delay outlasted the shutdown itself by two extra data months while BEA
    # cleared the backlog, so the window below covers obs 2018-10-01..2019-02-01 inclusive (not
    # just 2018-10-01..2018-12-01) -- obs 2018-10/11 are included in the window range but are
    # harmless since they were on time (flag=1 just means "verify", not "is late").
    #
    # 2025-2026 shutdown (funding lapsed 2025-10-01): BEA's Personal Income and Outlays release
    # (DSPIC96, PSAVERT) built up a multi-month backlog that was still not fully cleared as of
    # this run (2026-10). ALFRED vintage_date scan, re-verified 2026-10 against the cached full
    # scan in data/raw/tester2_alfred_first_release_{DSPIC96,PSAVERT}.csv (and, for 2025-12, also
    # against BEA's own published schedule: https://www.bea.gov/news/2026/personal-income-and-
    # outlays-december-2025, "December 2025 | February 20, 2026") -- FIX (BLOCKING, round 1
    # tester): the 2025-12 row below previously read "~2026-02-16", 4 days earlier than the real
    # 2026-02-20 release (confirmed 3 ways: live ALFRED obs-absent/obs-present bracketing, BEA's
    # schedule page, and this cached scan) -- that was a look-ahead bug in the factor table
    # (mkt_real_disp_income__public / mkt_personal_saving_rate__public for month 2025-12 became
    # "known" 3 NYSE sessions before the real release). Corrected below; see
    # SHUTDOWN_RELEASE_OVERRIDE in src/step0u_factor_library.py for the actual override values
    # (kept >= every date here, often by a small deliberate buffer):
    #   obs 2025-09-01: first released 2025-12-05  (95d; assumed 62d -> 2025-11-02, 33d early)
    #   obs 2025-10-01: first released 2026-01-22  (113d; assumed 62d -> 2025-12-02, 51d early)
    #   obs 2025-11-01: first released 2026-01-22  (82d; assumed 62d -> 2026-01-02, 20d early)
    #   obs 2025-12-01: first released 2026-02-20  (81d; assumed 62d -> 2026-02-01, 19d early) --
    #     see the FIX note above; this is the corrected date (was wrongly 2026-02-16).
    #   obs 2026-01-01: first released 2026-03-13  (71d; assumed 62d -> 2026-03-04, 9d early)
    #   obs 2026-02-01: first released 2026-04-09  (67d; assumed 62d -> 2026-04-04, 5d early)
    #   obs 2026-03-01: first released 2026-04-30  (60d) -- back inside the 62-day assumption,
    #     so the window stops here; re-verify via ALFRED if BEA slips again.
    "DSPIC96": [("2018-10-01", "2019-02-01"), ("2025-09-01", "2026-02-01")],
    "PSAVERT": [("2018-10-01", "2019-02-01"), ("2025-09-01", "2026-02-01")],
    # Same 2025-2026 shutdown disrupted BLS/DOL data collection and release scheduling; the
    # Oct-2025 household survey underlying UNRATE was not collected at all (no 2025-10-01 row
    # will exist below). ALFRED-confirmed (cached scan: data/raw/tester2_alfred_first_release_
    # UNRATE.csv): obs 2025-09-01 first released 2025-11-20 (80d; assumed 41d -> 2025-10-12,
    # 39d early -- same shutdown bulk catch-up as ICSA below); obs 2025-11-01 first released
    # 2025-12-16 (45d; assumed 41d -> 2025-12-12, 4d early); obs 2025-12-01 first released
    # 2026-01-09 (39d; assumed 41d -> 2026-01-11, NOT early, back to normal, so the window stops
    # at 2025-11-01). ICSA (weekly) ALFRED-confirmed: obs weeks 2025-09-06/13/20 were released on
    # the normal ~5-day schedule (shutdown started 2025-10-01, after those releases); obs weeks
    # 2025-09-27 through 2025-11-15 were all held back and released in a bulk catch-up around
    # 2025-11-20..26 (5-8 weeks late vs. the normal 5-day lag) -- FIX (BLOCKING, round 1 tester):
    # obs week 2025-09-27 (the only ICSA week dated inside obs month 2025-09) was independently
    # confirmed at exactly 2025-11-20 (live ALFRED: absent 2025-11-19, present 2025-11-20), but
    # had no explicit override, so it fell through to the generic +30d buffer on top of its
    # (date+5d) assumed lag = 2025-10-02 + 30d = 2025-11-01 -- 19 days BEFORE the real release, a
    # look-ahead bug in mkt_initial_claims__public for month 2025-09. Fixed by adding an explicit
    # ("initial_claims", "2025-09") override in SHUTDOWN_RELEASE_OVERRIDE (see step0u). Obs week
    # 2025-11-22 onward was back to a normal ~5-6 day lag, confirmed late enough (by month-end
    # flooring + the generic buffer) for obs months 2025-10/2025-11 not to need their own explicit
    # overrides. Window is therefore 2025-09-21..2025-11-15 (tight to the confirmed-late weeks,
    # not the whole month).
    "UNRATE": [("2025-09-01", "2025-11-01")],
    "ICSA":   [("2025-09-21", "2025-11-15")],
}


def shutdown_flag_for(code, dates):
    """Return a 0/1 array: 1 where `dates` (a DatetimeIndex) falls inside a known shutdown
    window for this FRED series_code (see SHUTDOWN_WINDOWS), else 0."""
    dates = pd.DatetimeIndex(dates)
    flag = np.zeros(len(dates), dtype=int)
    for start, end in SHUTDOWN_WINDOWS.get(code, []):
        flag |= ((dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))).astype(int)
    return flag

VALIDATION_LINES = []  # collected here, printed + saved at the end


def log(msg=""):
    print(msg)
    VALIDATION_LINES.append(str(msg))


# ---------------------------------------------------------------- 1) yfinance OHLCV
def fetch_one_ticker(ticker, tries=3, pause=1.5):
    """Download one ticker's full daily history (unadjusted OHLC + Adj Close + actions).
    Retries a couple of times (Yahoo occasionally rate-limits / hiccups), returns None on
    repeated failure so the caller can skip and report it."""
    for attempt in range(1, tries + 1):
        try:
            h = yf.Ticker(ticker).history(
                start=SAMPLE_START, end=TODAY, auto_adjust=False, actions=True
            )
            if h is None or h.empty:
                raise ValueError("empty response")
            return h
        except Exception as e:
            if attempt == tries:
                log(f"  FAILED {ticker}: {e}")
                return None
            time.sleep(pause)
    return None


def apply_split_unadjustment(df):
    """Undo yfinance's split adjustment on one ticker's history so 'close' etc are truly
    as-traded (unadjusted) prices, matching the job spec.

    yfinance quirk: Ticker.history(auto_adjust=False) toggles OFF dividend adjustment, but
    Open/High/Low/Close/Dividends are STILL split-adjusted -- divided by the split ratio for
    every date before a later split (so the series looks continuous across the split), while
    Volume is scaled the opposite way (multiplied up) for the same reason. 'Adj Close' is left
    completely alone: it's the standard split+dividend total-return series and is correct as
    yfinance returns it.

    For each row, we compute future_factor = the product of split_ratio for every split that
    happens STRICTLY AFTER that row's date (a split ratio of 3.0 means a 3-for-1 split; by the
    split's own ex-date the price already trades in the new, post-split terms, so that date
    itself is not re-multiplied by its own ratio). We then multiply Open/High/Low/Close/
    Dividends by future_factor, and divide Volume by future_factor, which recovers the true
    as-traded numbers. Tickers with no splits get future_factor == 1.0 everywhere (no-op).

    Expects df sorted by date ascending, with columns open/high/low/close/dividends/volume/
    split_ratio (split_ratio == 0 on non-split days). Returns a copy with those columns fixed.
    """
    df = df.sort_values("date").reset_index(drop=True).copy()
    row_mult = np.where(df["split_ratio"].to_numpy() != 0, df["split_ratio"].to_numpy(), 1.0)
    # cum_from_end[i] = product(row_mult[i:])  (inclusive of row i)
    cum_from_end = np.cumprod(row_mult[::-1])[::-1]
    future_factor = cum_from_end / row_mult  # = product(row_mult[i+1:]), excludes row i itself
    for col in ["open", "high", "low", "close", "dividends"]:
        df[col] = df[col] * future_factor
    df["volume"] = df["volume"] / future_factor
    return df


def build_ohlcv():
    frames = []
    failed = []
    for tk in ALL_TICKERS:
        h = fetch_one_ticker(tk)
        if h is None:
            failed.append(tk)
            continue
        h = h.copy()
        h.index = pd.to_datetime(h.index).tz_localize(None)  # drop tz, keep calendar date
        h["ticker"] = tk
        frames.append(h)
        time.sleep(0.3)  # be polite to Yahoo

    if not frames:
        raise RuntimeError("No tickers downloaded successfully -- check network / yfinance.")
    # a price file without a traded stock would silently drop its trades and replace the good older file
    missing = [tk for tk in CORE + HEDGE_PRIMARY + HEDGE_ROBUST if tk in failed]
    if missing:
        raise RuntimeError(f"{missing} failed to download; nothing was written, the older price files stay -- run again.")

    raw = pd.concat(frames)
    raw = raw.reset_index().rename(columns={"index": "Date", "Date": "date"})
    raw.columns = [c.lower().replace(" ", "_") for c in raw.columns]
    raw = raw.rename(columns={"stock_splits": "split_ratio"})

    # undo yfinance's split adjustment per ticker so 'close' is truly unadjusted (see
    # apply_split_unadjustment docstring). Only CHDN and XLY actually have splits in this
    # universe; everyone else's future_factor is 1.0 everywhere (no-op, no change vs before).
    # (Plain loop over groupby, not .groupby().apply(), so the 'ticker' column is never
    # silently dropped -- pandas' apply() has version-dependent behavior around group keys.)
    raw = pd.concat(
        [apply_split_unadjustment(g) for _, g in raw.groupby("ticker")], ignore_index=True
    )

    ohlcv = raw[["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]].copy()
    ohlcv["dollar_volume"] = ohlcv["close"] * ohlcv["volume"]
    ohlcv = ohlcv.sort_values(["ticker", "date"]).reset_index(drop=True)
    ohlcv.to_csv(DATA / "ohlcv_daily.csv", index=False)
    log(f"wrote data/ohlcv_daily.csv  ({len(ohlcv):,} rows, {ohlcv['ticker'].nunique()} tickers)")

    # corporate actions: only rows with an actual dividend or split. 'dividend' here is the
    # true as-paid $/share (also un-adjusted above), not yfinance's split-adjusted figure.
    ca = raw[["date", "ticker", "dividends", "split_ratio"]].rename(
        columns={"dividends": "dividend"}
    )
    ca = ca[(ca["dividend"] != 0) | (ca["split_ratio"] != 0)].sort_values(["ticker", "date"])
    ca.to_csv(DATA / "corporate_actions.csv", index=False)
    log(f"wrote data/corporate_actions.csv  ({len(ca):,} action rows)")

    # wide adjusted-close price table (same idea as the owner's original prices_daily.csv)
    prices = ohlcv.pivot(index="date", columns="ticker", values="adj_close").sort_index()
    prices = prices[sorted(prices.columns)]
    prices.to_csv(DATA / "prices_daily.csv")
    log(f"wrote data/prices_daily.csv  ({prices.shape[0]:,} dates x {prices.shape[1]} tickers)")

    if failed:
        log(f"SKIPPED (failed to download): {failed}")
    else:
        log("All requested tickers downloaded successfully.")

    return ohlcv, prices, ca, failed


# ---------------------------------------------------------------- 2) FRED macro
def fetch_fred_series(code):
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}"
    s = pd.read_csv(url, index_col=0, parse_dates=True, na_values=".").iloc[:, 0]
    return s.dropna()


def build_macro(prices):
    long_rows = []
    wide = {}
    failed = []
    for code, (name, freq, lag, note) in FRED_SERIES.items():
        try:
            s = fetch_fred_series(code)
        except Exception as e:
            log(f"  FAILED FRED {code}: {e}")
            failed.append(code)
            continue
        s = s[s.index >= pd.Timestamp(SAMPLE_START) - pd.Timedelta(days=5)]  # tiny buffer
        wide[name] = s
        df = pd.DataFrame({
            "date": s.index,
            "series_code": code,
            "series_name": name,
            "frequency": freq,
            "value": s.values,
            "release_lag_days_assumed": lag,
            "known_date_assumed": s.index + pd.to_timedelta(lag, unit="D"),
            "shutdown_risk_flag": shutdown_flag_for(code, s.index),
            "note": note,
        })
        long_rows.append(df)
        time.sleep(0.2)

    saved = DATA / "macro_daily.csv"
    if failed and long_rows and saved.exists():      # a series whose download failed keeps the rows of the older file
        old = pd.read_csv(saved, parse_dates=["date", "known_date_assumed"])
        old = old[old["series_code"].isin(failed)]
        for name, g in old.groupby("series_name"):
            wide[name] = g.set_index("date")["value"]
            log(f"  WARNING: {name} not refreshed, kept from the older file (last value {g['date'].max().date()})")
        long_rows.append(old)
    macro_long = pd.concat(long_rows, ignore_index=True).sort_values(["series_code", "date"])
    macro_long.to_csv(saved, index=False)
    log(f"wrote data/macro_daily.csv  ({len(macro_long):,} rows, {macro_long['series_code'].nunique()} series)")
    if failed:
        log(f"SKIPPED (failed FRED series): {failed}")

    # monthly macro-and-price table, same idea as the owner's original script
    try:
        m_px = prices.resample("ME").last()
    except ValueError:
        m_px = prices.resample("M").last()
    macro_wide = pd.DataFrame(wide)
    try:
        m_macro = macro_wide.resample("ME").mean()
    except ValueError:
        m_macro = macro_wide.resample("M").mean()

    out = m_px.join(m_macro, how="outer")
    out = out[out.index >= SAMPLE_START]
    out.index = out.index.to_period("M").astype(str)
    out.index.name = "month"
    out.to_csv(DATA / "market_macro_monthly.csv")
    log(f"wrote data/market_macro_monthly.csv  ({out.shape[0]} months x {out.shape[1]} columns)")

    return macro_long, out, failed


# ---------------------------------------------------------------- validation
def validate(ohlcv, failed_tickers, ca, failed_fred, macro_long):
    log("\n" + "=" * 70)
    log("VALIDATION")
    log("=" * 70)

    # (a) first/last date per ticker
    log("\n-- first/last date per ticker --")
    span = ohlcv.groupby("ticker")["date"].agg(["min", "max", "count"]).sort_index()
    for tk, row in span.iterrows():
        log(f"  {tk:10s} {row['min'].date()} -> {row['max'].date()}  ({int(row['count'])} rows)")

    # (b) NYSE trading-day coverage for core US tickers
    log("\n-- NYSE trading-day coverage (core US tickers) --")
    try:
        import pandas_market_calendars as mcal
        nyse = mcal.get_calendar("NYSE")
        for tk in NYSE_CORE_FOR_CALENDAR_CHECK:
            if tk in failed_tickers:
                log(f"  {tk:6s} SKIPPED (download failed)")
                continue
            d = ohlcv.loc[ohlcv["ticker"] == tk, "date"]
            if d.empty:
                log(f"  {tk:6s} SKIPPED (no rows)")
                continue
            d0, d1 = d.min(), d.max()
            sched = nyse.schedule(start_date=d0, end_date=d1)
            expected = set(pd.DatetimeIndex(sched.index).normalize())
            have = set(pd.to_datetime(d).dt.normalize())
            missing = sorted(expected - have)
            log(f"  {tk:6s} {d0.date()}->{d1.date()}: expected {len(expected)} NYSE sessions, "
                f"have {len(have)}, missing {len(missing)}"
                + (f"  e.g. {[m.date().isoformat() for m in missing[:5]]}" if missing else ""))
    except Exception as e:
        log(f"  could not run NYSE calendar check: {e}")

    # (c) MGM/WYNN splits & dividends
    log("\n-- MGM / WYNN corporate actions --")
    for tk in ["MGM", "WYNN"]:
        rows = ca[ca["ticker"] == tk]
        splits = rows[rows["split_ratio"] != 0]
        divs = rows[rows["dividend"] != 0]
        log(f"  {tk}: {len(splits)} split event(s), {len(divs)} dividend-paying dates")
        for _, r in splits.iterrows():
            log(f"    split {r['date'].date()}: ratio {r['split_ratio']}")
        if len(divs):
            log(f"    dividends {divs['date'].min().date()} -> {divs['date'].max().date()}, "
                f"total paid (unadjusted) ${divs['dividend'].sum():.2f}/share")

    # (c2) split un-adjustment check for the two tickers that actually have splits
    log("\n-- split un-adjustment check (CHDN, XLY) --")
    for tk, chk_date, expect in [("CHDN", "2018-06-04", 297.20), ("XLY", "2025-12-04", None)]:
        r = ohlcv[(ohlcv["ticker"] == tk) & (ohlcv["date"] == chk_date)]
        if len(r):
            c = r.iloc[0]["close"]
            msg = f"  {tk} close on {chk_date}: ${c:.2f}"
            if expect is not None:
                msg += f"  (expect ~${expect:.2f} raw pre-split -- {'OK' if abs(c - expect) / expect < 0.02 else 'CHECK'})"
            log(msg)
        splits = ca[(ca["ticker"] == tk) & (ca["split_ratio"] != 0)]
        for _, s in splits.iterrows():
            log(f"    {tk} split on {s['date'].date()}: ratio {s['split_ratio']} "
                f"(close should jump by ~this factor across the ex-date in the raw series)")

    # (d) price sanity check: WYNN ~ $60-150 2022-2024
    log("\n-- price sanity check --")
    w = ohlcv[(ohlcv["ticker"] == "WYNN") & (ohlcv["date"] >= "2022-01-01") & (ohlcv["date"] <= "2024-12-31")]
    if len(w):
        lo, hi = w["close"].min(), w["close"].max()
        ok = (lo > 40) and (hi < 200)  # loose bounds around the expected $60-150
        log(f"  WYNN close 2022-2024: min ${lo:.2f}, max ${hi:.2f}  "
            f"({'within expected ~$60-150 range' if ok else 'OUT OF EXPECTED RANGE -- check'})")
    else:
        log("  WYNN 2022-2024 rows not found -- cannot sanity-check")

    if failed_tickers:
        log(f"\n-- yfinance tickers skipped: {failed_tickers} --")
    if failed_fred:
        log(f"-- FRED series skipped: {failed_fred} --")

    # (e) shutdown-window flags and the known UNRATE Oct-2025 gap
    log("\n-- macro release-timing caveats --")
    flagged = macro_long[macro_long["shutdown_risk_flag"] == 1]
    if len(flagged):
        for code, grp in flagged.groupby("series_code"):
            log(f"  {code}: {len(grp)} obs date(s) flagged shutdown_risk_flag=1 "
                f"({grp['date'].min().date()} -> {grp['date'].max().date()}) -- "
                f"known_date_assumed is unreliable for these, verify before use")
    unrate = macro_long[macro_long["series_code"] == "UNRATE"]
    has_oct25 = (unrate["date"] == pd.Timestamp("2025-10-01")).any()
    log(f"  UNRATE 2025-10-01 observation present: {has_oct25} "
        f"(expected False -- Oct-2025 household survey was not collected during the 2025 "
        f"shutdown; downstream monthly joins should expect this gap, not treat it as missing data)")

    # (f) CZR identity hazard (documentation only -- see test_czr_pre_merger_is_eldorado_in_yfinance)
    czr = ohlcv[(ohlcv["ticker"] == "CZR") & (ohlcv["date"] == "2018-06-04")]
    if len(czr):
        log(f"\n-- CZR identity hazard --")
        log(f"  yfinance CZR close on 2018-06-04: ${czr.iloc[0]['close']:.2f} -- this is "
            f"Eldorado Resorts (ERI) pre-merger, NOT old Caesars (~$12, what Databento's CZR "
            f"symbol returns for the same date). Do not mix daily (yfinance) and intraday "
            f"(Databento) CZR data before the 2020-07-20 merger.")

    log("\n-- known limitations --")
    log("  BAMLH0A0HYM2 (ICE BofA HY OAS): FRED's public keyless CSV only returns recent "
        "history (ICE license restriction), not back to 2015. See macro_daily.csv coverage "
        "for this series_code for the actual available range.")
    log("  release_lag_days_assumed values are documented assumptions (see FRED_SERIES in "
        "this script), checked against actual 2024 release calendars but NOT valid during a "
        "government shutdown -- see shutdown_risk_flag above.")


def main():
    log(f"step0f_market_data.py run at {datetime.now().isoformat(timespec='seconds')}")
    log(f"universe ({len(ALL_TICKERS)} tickers): {ALL_TICKERS}")

    ohlcv, prices, ca, failed_tickers = build_ohlcv()
    macro_long, monthly, failed_fred = build_macro(prices)

    validate(ohlcv, failed_tickers, ca, failed_fred, macro_long)

    report_path = RAW / "market_yf_validation.txt"
    report_path.write_text("\n".join(VALIDATION_LINES), encoding="utf-8")
    log(f"\nvalidation report saved to {report_path}")


if __name__ == "__main__":
    main()
