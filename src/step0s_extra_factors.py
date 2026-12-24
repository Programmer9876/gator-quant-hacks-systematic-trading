"""
step0s_extra_factors.py  --  job "extras"

Pulls EXTRA market/macro factors not already covered by step0f_market_data.py (the "market_yf"
job). Owns ONLY: data/factors/extra_daily.csv, data/factors/extra_monthly.csv. Does not touch
any file owned by another job (ohlcv_daily.csv, prices_daily.csv, market_macro_monthly.csv,
model_data.csv, etc).

SOURCES (publisher | title | URL | accessed | licence/terms):
  1. TSA | "Passenger Volumes" daily checkpoint throughput, current + archived years |
     https://www.tsa.gov/travel/passenger-volumes and
     https://www.tsa.gov/travel/passenger-volumes/{year} (2019-2025) | accessed 2026-10-03 |
     U.S. Government work, tsa.gov terms of use (public data, no login/key).
  2. Yahoo! Finance via the `yfinance` python package (unofficial API) | daily OHLCV for the
     tickers listed in EXTRA_TICKERS below | https://finance.yahoo.com/ | accessed 2026-10-03 |
     for research/personal use; Yahoo's terms of service apply, no redistribution implied here.
  3. Federal Reserve Bank of St. Louis (FRED) | keyless public CSV endpoint | series listed in
     FRED_SERIES below | https://fred.stlouisfed.org/graph/fredgraph.csv?id=<CODE> |
     accessed 2026-10-03 | FRED data are public domain unless the series page says otherwise
     (none of the series below carry a redistribution restriction).

NO LOOK-AHEAD: every row carries a release-lag / "public date" so later steps can shift a value
forward to when it was actually known. TSA and yfinance data are published same-day (T+0) or
next business day; FRED monthly macro has longer, documented lags (see FRED_SERIES notes --
these are TYPICAL publication lags from the issuing agency's release calendar, not exact
per-month "realtime" vintages, and are flagged as rule-based below).

Run from the project root:
    python -m src.step0s_extra_factors

Outputs:
    data/factors/extra_daily.csv    long format: date, series, value, public_date, frequency,
                                     release_lag_days, release_lag_is_rule, source
    data/factors/extra_monthly.csv  one row per series x month: month_end value (level),
                                     monthly return (pct, for price-like series), yoy (pct),
                                     public_date for that month's value, release_lag_days,
                                     release_lag_is_rule
    (validation: printed + data/raw/factors/extra_validation.txt)
"""
import os
import time
import re
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import yfinance as yf

from src.config import DATA, RAW, SAMPLE_START

warnings.filterwarnings("ignore")

TODAY = datetime.today().strftime("%Y-%m-%d")
FACTORS_DIR = DATA / "factors"
RAW_JOB = RAW / "factors" / "extras"
FACTORS_DIR.mkdir(parents=True, exist_ok=True)
RAW_JOB.mkdir(parents=True, exist_ok=True)

VALIDATION = []


def log(msg=""):
    print(msg)
    VALIDATION.append(str(msg))


# ====================================================================================
# 1) TSA checkpoint travel numbers (daily, 2019+)
# ====================================================================================
# TSA posts same-day/next-business-day throughput on a rolling current-year page, plus one
# archive page per past year. Both pages share one HTML table: <td class="text-align-center">
# M/D/YYYY</td><td class="text-align-center">N,NNN,NNN</td>. Regex is robust to the exact
# markup drifting slightly and avoids needing BeautifulSoup/lxml.
TSA_BASE = "https://www.tsa.gov/travel/passenger-volumes"
TSA_ROW_RE = re.compile(
    r'text-align-center">(\d{1,2}/\d{1,2}/\d{4})</td>\s*'
    r'<td class="text-align-center">([\d,]+)</td>'
)


def fetch_tsa_year(year, current=False):
    import requests
    url = TSA_BASE if current else f"{TSA_BASE}/{year}"
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0 (research script)"}, timeout=30)
    r.raise_for_status()
    (RAW_JOB / f"tsa_{year}.html").write_text(r.text, encoding="utf-8")
    rows = TSA_ROW_RE.findall(r.text)
    df = pd.DataFrame(rows, columns=["date_str", "value_str"])
    df["date"] = pd.to_datetime(df["date_str"], format="%m/%d/%Y")
    df["value"] = df["value_str"].str.replace(",", "").astype(float)
    return df[["date", "value"]]


def build_tsa():
    this_year = datetime.today().year
    frames = []
    failed = []
    for year in range(2019, this_year):  # archive pages, 2019 .. last full year
        try:
            frames.append(fetch_tsa_year(year))
            time.sleep(0.3)
        except Exception as e:
            log(f"  FAILED TSA {year}: {e}")
            failed.append(str(year))
    try:
        frames.append(fetch_tsa_year(this_year, current=True))  # rolling current-year page
    except Exception as e:
        log(f"  FAILED TSA {this_year} (current): {e}")
        failed.append(str(this_year))

    if not frames:
        raise RuntimeError("TSA scrape returned nothing -- check network / page markup.")

    tsa = pd.concat(frames).drop_duplicates(subset="date").sort_values("date").reset_index(drop=True)
    tsa = tsa[tsa["date"] >= pd.Timestamp("2019-01-01")]
    log(f"TSA: {len(tsa):,} daily rows, {tsa['date'].min().date()} -> {tsa['date'].max().date()}"
        + (f"  FAILED years: {failed}" if failed else ""))
    return tsa, failed


# ====================================================================================
# 2) yfinance extras (luxury/wealth, private aviation, hotels, Vegas REITs, crypto, Asia FX/eq)
# ====================================================================================
EXTRA_TICKERS = [
    "MC.PA", "CFR.SW", "RMS.PA",            # luxury/wealth proxies: LVMH, Richemont, Hermes
    "UP", "GD", "TXT", "EMBJ",               # private aviation: Wheels Up, Gulfstream, Cessna/Beech, Embraer
    "HLT", "MAR",                            # hotels
    "VICI", "GLPI",                          # Las Vegas-exposed gaming REITs
    "BTC-USD",                               # crypto, wealth-effect proxy
    "^N225", "^KS11",                        # Asian wealth proxies: Nikkei, KOSPI
    "KRW=X", "HKD=X", "SGD=X",               # Asian FX
]


def fetch_one_ticker(ticker, tries=3, pause=1.5):
    for attempt in range(1, tries + 1):
        try:
            h = yf.Ticker(ticker).history(start=SAMPLE_START, end=TODAY, auto_adjust=False)
            if h is None or h.empty:
                raise ValueError("empty response")
            return h
        except Exception as e:
            if attempt == tries:
                log(f"  FAILED yfinance {ticker}: {e}")
                return None
            time.sleep(pause)
    return None


def build_yf():
    frames = []
    failed = []
    for tk in EXTRA_TICKERS:
        h = fetch_one_ticker(tk)
        if h is None:
            failed.append(tk)
            continue
        h = h.copy()
        h.index = pd.to_datetime(h.index).tz_localize(None)
        s = h["Close"].rename("value").to_frame()
        s["series"] = tk
        s["date"] = s.index
        frames.append(s[["date", "series", "value"]])
        time.sleep(0.3)
    if not frames:
        log("  WARNING: no yfinance tickers downloaded.")
        return pd.DataFrame(columns=["date", "series", "value"]), failed
    yf_long = pd.concat(frames).reset_index(drop=True)
    log(f"yfinance: {yf_long['series'].nunique()} of {len(EXTRA_TICKERS)} tickers downloaded "
        f"({len(yf_long):,} rows)" + (f"  FAILED: {failed}" if failed else ""))
    return yf_long, failed


# ====================================================================================
# 3) FRED extras (monthly/weekly/daily macro, each with a documented typical release lag)
# ====================================================================================
# code -> (friendly name, native frequency, assumed release lag in CALENDAR days after the
# FRED-stamped observation date, note). These are TYPICAL publication lags from each agency's
# release calendar (rule-based), not per-month realtime vintages -- flagged via
# release_lag_is_rule=True for every FRED series below.
FRED_SERIES = {
    "DJFUELUSGULF": ("jet_fuel_gulf_coast", "W", 7,  "EIA weekly U.S. Gulf Coast kerosene-type jet fuel spot price, published following Monday"),
    # FIX (was LOOK-AHEAD): lags below are measured from MONTH-END t and checked against ALFRED
    # first-release vintages. The old lags were too short even in NORMAL (non-shutdown) months --
    # e.g. at the old 16d RSAFS lag, 7 of 24 months in 2023-2024 were stamped public before the
    # real release (2024-11 real release 2024-12-17, old lag -> 2024-12-16, 1 day early); at the
    # old 19d HOUST lag, 2 of 24 months were early; at the old 14d CPI lag, 2 of 24 months were
    # early. Raised to the smallest lag that cleared every checked 2023-2024 month (see
    # tests/test_factor_extras.py::test_monthly_macro_no_lookahead for the Jan-2024 check). None
    # of these lags are valid during a federal shutdown -- see SHUTDOWN_WINDOWS /
    # SHUTDOWN_RELEASE_OVERRIDE below, applied in build_daily.
    "CPIAUCSL":     ("cpi_all_urban",       "M", 15, "BLS CPI release, ~15 days after MONTH-END t (obs dated month t start by FRED)"),
    "PCE":          ("pce",                 "M", 31, "BEA Personal Income/Outlays release, ~last business day of month t+1 (~31d after month-end t)"),
    "RSAFS":        ("retail_sales",        "M", 18, "Census Advance Retail Sales, ~18 days after month-end t (mid-late month t+1)"),
    "HOUST":        ("housing_starts",      "M", 20, "Census New Residential Construction, ~20 days after month-end t (mid-late month t+1)"),
    "NFCI":         ("chicago_fed_nfci",    "W", 6,  "Chicago Fed National Financial Conditions Index, published Friday for week ending prior Friday; "
                                                       "lag bumped 5->6d so a holiday-shifted Friday release (e.g. MLK week) is never leaked early"),
    "SP500":        ("sp500_index",         "D", 1,  "S&P 500 (FRED fallback for WILL5000IND, which FRED discontinued/renamed and returns 404), published next business day"),
    "DTWEXBGS":     ("broad_dollar_index",  "D", 1,  "Fed H.10 broad trade-weighted dollar index -- FRED labels it daily but the Fed only RELEASES it "
                                                       "weekly, each Monday, for the prior business week (see special-cased public_date in build_daily)"),
    "CCSA":         ("continued_claims",    "W", 12, "DOL continued claims, obs week ends Sat, released 2 Thursdays later. NOT valid during a federal "
                                                       "shutdown -- see SHUTDOWN_WINDOWS/SHUTDOWN_RELEASE_OVERRIDE below."),
}

# FIX (was LOOK-AHEAD): a federal shutdown can delay a release far past the normal lag above --
# e.g. HOUST obs 2025-09 was stamped public 2025-10-19 (old 19d lag) but ALFRED's first vintage
# holding it is 2026-01-09, 82 days later. The project's SHUTDOWN_RELEASE_OVERRIDE /
# SHUTDOWN_WINDOWS pattern (src/step0u_factor_library.py, src/step0f_market_data.py) was only ever
# applied to mkt_* macro columns, not to these extra_* series -- this reproduces the same pattern
# here, scoped to the FRED codes this file owns. Keyed by (friendly series name from FRED_SERIES
# above, "YYYY-MM" obs month for the monthly series / exact "YYYY-MM-DD" obs date for the weekly
# CCSA) -> confirmed first-release date. Dates are ALFRED-confirmed (keyless vintage endpoint:
# fred.stlouisfed.org/graph/alfredgraph.csv?id=<code>&vintage_date=...) -- absent in the vintage
# the day before, present on the date given -- except where noted.
# FIX (BLOCKING, tester round 2): round 1 only added the override for the shutdown month itself
# (2018-12 / 2025-09 for RSAFS/HOUST) and widened SHUTDOWN_WINDOWS to match just that one month,
# so the Census backlog's later catch-up months (2019-01/02, 2025-10 through 2026-03/04) still
# fell through to the normal 18d/20d lag -- still early vs. their real, ALFRED-confirmed release.
# Every month in that backlog now has its own explicit override below, confirmed the same way.
SHUTDOWN_RELEASE_OVERRIDE = {
    # 35-day shutdown 2018-12-22 -> 2019-01-25 hit Commerce (Census RSAFS/HOUST); BLS (CPI) and
    # DOL (CCSA) were funded under separate, already-passed appropriations that year and were not
    # delayed, so there are no 2018-19 entries for cpi_all_urban/continued_claims.
    ("retail_sales", "2018-12"): "2019-02-14",
    ("housing_starts", "2018-12"): "2019-02-26",
    # FIX (BLOCKING, tester round 2): the first fix above only covered the shutdown month itself
    # (2018-12). The Census backlog it created pushed the NEXT two obs months' own releases out
    # too -- each still earlier than the 18d/20d normal lag assumed, i.e. still a look-ahead bug.
    # Live ALFRED first-release vintage dates (binary search over
    # alfred.stlouisfed.org/graph/alfredgraph.csv?id=<code>&vintage_date=..., observation absent
    # in the vintage the day before the date given, present on it):
    #   RSAFS 2019-01 -> 2019-03-11 (21d later than the normal 18d-after-month-end lag)
    #   RSAFS 2019-02 -> 2019-04-01 (14d later; back within the normal lag by 2019-03, window
    #     stops here -- see SHUTDOWN_WINDOWS)
    #   HOUST 2019-01 -> 2019-03-08 (16d later than the normal 20d lag)
    #   HOUST 2019-02 -> 2019-03-26 (6d later; back within the normal lag by 2019-03)
    ("retail_sales", "2019-01"): "2019-03-11",
    ("retail_sales", "2019-02"): "2019-04-01",
    ("housing_starts", "2019-01"): "2019-03-08",
    ("housing_starts", "2019-02"): "2019-03-26",
    # 2025-26 shutdown (funding lapsed 2025-10-01):
    ("retail_sales", "2025-09"): "2025-11-25",
    ("housing_starts", "2025-09"): "2026-01-09",
    # FIX (BLOCKING, tester round 2): same backlog pattern as 2018-19 above, but the 2025-26
    # catch-up took several more obs months to clear -- each one still stamped early under the
    # normal lag. Live ALFRED first-release vintage dates, same method/evidence as above (one
    # binary search per obs month, re-verified against the tester's independently-measured
    # delays, which matched exactly for every month the tester itself checked):
    #   RSAFS 2025-10 -> 2025-12-16 (28d later than the normal 18d lag)
    #   RSAFS 2025-11 -> 2026-01-14 (27d later)
    #   RSAFS 2025-12 -> 2026-02-10 (23d later)
    #   RSAFS 2026-01 -> 2026-03-07 (17d later)
    #   RSAFS 2026-02 -> 2026-04-01 (14d later)
    #   RSAFS 2026-03 -> 2026-04-21 (3d later; back within the normal lag by 2026-04, window
    #     stops here -- see SHUTDOWN_WINDOWS)
    #   HOUST 2025-10 -> 2026-01-09 (50d later than the normal 20d lag; released alongside the
    #     2025-09 obs above, same report)
    #   HOUST 2025-11 -> 2026-02-18 (60d later; released together with 2025-12 below, same report)
    #   HOUST 2025-12 -> 2026-02-18 (29d later; same report as 2025-11)
    #   HOUST 2026-01 -> 2026-03-12 (20d later)
    #   HOUST 2026-02 -> 2026-04-29 (40d later; released together with 2026-03 below, same report)
    #   HOUST 2026-03 -> 2026-04-29 (9d later; same report as 2026-02)
    #   HOUST 2026-04 -> 2026-05-21 (1d later; back within the normal lag by 2026-05, window
    #     stops here)
    ("retail_sales", "2025-10"): "2025-12-16",
    ("retail_sales", "2025-11"): "2026-01-14",
    ("retail_sales", "2025-12"): "2026-02-10",
    ("retail_sales", "2026-01"): "2026-03-07",
    ("retail_sales", "2026-02"): "2026-04-01",
    ("retail_sales", "2026-03"): "2026-04-21",
    ("housing_starts", "2025-10"): "2026-01-09",
    ("housing_starts", "2025-11"): "2026-02-18",
    ("housing_starts", "2025-12"): "2026-02-18",
    ("housing_starts", "2026-01"): "2026-03-12",
    ("housing_starts", "2026-02"): "2026-04-29",
    ("housing_starts", "2026-03"): "2026-04-29",
    ("housing_starts", "2026-04"): "2026-05-21",
    ("cpi_all_urban", "2025-09"): "2025-10-24",
    ("cpi_all_urban", "2025-11"): "2025-12-18",
    # PCE (Personal Consumption Expenditures) is published in the SAME BEA "Personal Income and
    # Outlays" release as real_disp_income/personal_saving_rate -- see
    # src/step0u_factor_library.py's SHUTDOWN_RELEASE_OVERRIDE for those two series, same evidence
    # (ALFRED vintage scan of DSPIC96/PSAVERT). The 2025-09 date here was independently confirmed
    # via live ALFRED for PCE itself; the rest follow from being the same release event, not
    # separately re-verified per month.
    ("pce", "2018-10"): "2019-03-01", ("pce", "2018-11"): "2019-03-01", ("pce", "2018-12"): "2019-03-01",
    ("pce", "2019-01"): "2019-03-29", ("pce", "2019-02"): "2019-04-29",
    ("pce", "2025-09"): "2025-12-05", ("pce", "2025-10"): "2026-01-22", ("pce", "2025-11"): "2026-01-22",
    ("pce", "2025-12"): "2026-02-20", ("pce", "2026-01"): "2026-03-13", ("pce", "2026-02"): "2026-04-09",
    # DOL continued claims (CCSA) is published in the SAME weekly report as initial claims (ICSA);
    # src/step0f_market_data.py's SHUTDOWN_WINDOWS documents obs weeks 2025-09-27..2025-11-15 as
    # held back and bulk-released ~2025-11-20..26. Two of CCSA's own obs weeks were independently
    # confirmed at exactly 2025-11-20 via live ALFRED (2025-09-20 and 2025-10-04); the other weeks
    # in the same held-back run follow the same report / bulk release.
    ("continued_claims", "2025-09-20"): "2025-11-20", ("continued_claims", "2025-09-27"): "2025-11-20",
    ("continued_claims", "2025-10-04"): "2025-11-20", ("continued_claims", "2025-10-11"): "2025-11-20",
    ("continued_claims", "2025-10-18"): "2025-11-20", ("continued_claims", "2025-10-25"): "2025-11-20",
    ("continued_claims", "2025-11-01"): "2025-11-20",
}
# Windows (inclusive, on the raw FRED-stamped obs date: month-start for the monthly series, the
# actual weekly obs date for CCSA) where the lag above is known to be unreliable. Any obs in one
# of these windows with no explicit override above still gets the generic per-series buffer
# (sized from the SMALLEST confirmed delay for that series, so it can only push later than an
# honest computation, never earlier, and never overshoots past what's independently confirmed).
SHUTDOWN_WINDOWS = {
    # FIX (BLOCKING, tester round 2): these windows used to cover only the shutdown month itself
    # (2018-12-01/2025-09-01), so every backlog month after it (2019-01/02, 2025-10..2026-03/04)
    # fell outside SHUTDOWN_WINDOWS entirely and got the normal 18d/20d lag with no override and
    # no generic-buffer fallback -- still stamped public before the real (ALFRED-confirmed)
    # release. Widened to the full confirmed backlog range; every month inside each range now has
    # its own explicit SHUTDOWN_RELEASE_OVERRIDE entry above, so the generic buffer is pure
    # defense-in-depth here, not load-bearing.
    "RSAFS":     [("2018-12-01", "2019-02-01"), ("2025-09-01", "2026-03-01")],
    "HOUST":     [("2018-12-01", "2019-02-01"), ("2025-09-01", "2026-04-01")],
    "PCE":       [("2018-10-01", "2019-02-01"), ("2025-09-01", "2026-02-01")],
    "CPIAUCSL":  [("2025-09-01", "2025-11-01")],
    "CCSA":      [("2025-09-20", "2025-11-01")],
}
SHUTDOWN_GENERIC_BUFFER_DAYS = {
    "RSAFS": 27,      # smaller of the two confirmed 2018-12/2025-09 delays (27d, 38d)
    "HOUST": 37,      # smaller of the two confirmed 2018-12/2025-09 delays (37d, 81d)
    "PCE": 35,        # confirmed 2025-09 delay (every other windowed month has its own override)
    "CPIAUCSL": 3,    # smaller of the two confirmed 2025-09/2025-11 delays (9d, 3d) -- only
                      # 2025-10 (no explicit evidence) in the CPI window ever uses this, and it is
                      # a weak, documented floor, not a confirmed date.
}


def _apply_shutdown_release_dates(f, code, name, key_fmt):
    """Raise `f`'s public_date (in place) for FRED series `name` wherever a confirmed shutdown
    delay applies: SHUTDOWN_RELEASE_OVERRIDE where we have an ALFRED-confirmed date, else the
    series' generic buffer (SHUTDOWN_GENERIC_BUFFER_DAYS) for any other obs inside a known
    SHUTDOWN_WINDOWS range. Only ever pushes public_date LATER than what was already computed,
    never earlier, so a wrong or missing table entry can't itself create a look-ahead bug.
    key_fmt(date) builds the SHUTDOWN_RELEASE_OVERRIDE lookup key for one obs: month string
    "YYYY-MM" for the monthly series, exact date string "YYYY-MM-DD" for the weekly CCSA."""
    sel = f["series"] == name
    if not sel.any():
        return
    dates = f.loc[sel, "date"]
    in_window = pd.Series(False, index=dates.index)
    for start, end in SHUTDOWN_WINDOWS.get(code, []):
        in_window |= dates.between(pd.Timestamp(start), pd.Timestamp(end))
    override = pd.to_datetime(dates.map(lambda d: SHUTDOWN_RELEASE_OVERRIDE.get((name, key_fmt(d)))))
    normal_pub = f.loc[sel, "public_date"]
    buffer_days = SHUTDOWN_GENERIC_BUFFER_DAYS.get(code, 0)
    adjusted = normal_pub.copy()
    has_override = override.notna()
    adjusted.loc[has_override] = np.maximum(override.loc[has_override].values, normal_pub.loc[has_override].values)
    generic = in_window & ~has_override
    adjusted.loc[generic] = normal_pub.loc[generic] + pd.Timedelta(days=buffer_days)
    f.loc[sel, "public_date"] = adjusted.values


def fetch_fred_series(code):
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}"
    s = pd.read_csv(url, index_col=0, parse_dates=True, na_values=".").iloc[:, 0]
    return s.dropna()


def build_fred():
    long_rows = []
    failed = []
    for code, (name, freq, lag, note) in FRED_SERIES.items():
        try:
            s = fetch_fred_series(code)
        except Exception as e:
            log(f"  FAILED FRED {code}: {e}")
            failed.append(code)
            continue
        s = s[s.index >= pd.Timestamp(SAMPLE_START) - pd.Timedelta(days=5)]
        df = pd.DataFrame({
            "date": s.index, "series": name, "value": s.values,
            "frequency": freq, "release_lag_days": lag, "release_lag_is_rule": True,
            "note": note, "source": f"FRED:{code}",
        })
        long_rows.append(df)
    if not long_rows:
        log("  WARNING: no FRED series downloaded.")
        return pd.DataFrame(columns=["date", "series", "value"]), failed
    fred_long = pd.concat(long_rows).reset_index(drop=True)
    log(f"FRED: {fred_long['series'].nunique()} of {len(FRED_SERIES)} series downloaded "
        f"({len(fred_long):,} rows)" + (f"  FAILED: {failed}" if failed else ""))
    return fred_long, failed


# ====================================================================================
# FX-D2 / FX-D3: public-date corrections found by the look-ahead audit
# (results/lookahead_audit/factor_library.md, LA-factor_library-1/-2/-3/-4/-10)
# ====================================================================================
ALFRED_FIRST_RELEASE_CSV = FACTORS_DIR / "alfred_first_release.csv"   # built by step0s_alfred_first_release.py
TSA_FIRST_POSTING = pd.Timestamp("2020-03-21")   # first Wayback capture of TSA's daily-throughput page
TSA_FIRST_POSTED_DAY = pd.Timestamp("2020-03-04")  # that capture lists 3/4..3/19/2020; earlier days were not posted yet


def _next_weekday(d):
    """Date+1, rolled forward to Monday if it lands on a weekend (TSA posts Monday-Friday)."""
    n = d + pd.Timedelta(days=1)
    return n + pd.to_timedelta((7 - n.dt.dayofweek).where(n.dt.dayofweek >= 5, 0), unit="D")


def apply_public_date_fixes(daily):
    """Re-derive `public_date` in the long daily table (values are not touched):
      * TSA (FX-D3): max(next weekday, 2020-03-21); days before 2020-03-04 were not posted by TSA
        at all in March 2020, so their public date is blank (NaT) and they are never "known".
      * jet fuel (FX-D2): EIA posts the week's daily spot prices on the Wednesday after the week.
      * FRED series (FX-D2): never earlier than the date the observation FIRST appeared in ALFRED
        (data/factors/alfred_first_release.csv): CPI, jet fuel, PCE, HOUST, CCSA, NFCI, RSAFS.
    Only ever moves a public date later (or blanks an impossible one)."""
    daily = daily.copy()
    daily["date"] = pd.to_datetime(daily["date"])
    daily["public_date"] = pd.to_datetime(daily["public_date"])
    # --- TSA
    tsa = daily["series"].eq("tsa_checkpoint_travelers")
    if tsa.any():
        new = _next_weekday(daily.loc[tsa, "date"]).clip(lower=TSA_FIRST_POSTING)
        new[daily.loc[tsa, "date"] < TSA_FIRST_POSTED_DAY] = pd.NaT
        daily.loc[tsa, "public_date"] = new
        daily.loc[tsa, "release_lag_days"] = 1
    # --- jet fuel Wednesday rule
    jf = daily["series"].eq("jet_fuel_gulf_coast")
    if jf.any():
        d = daily.loc[jf, "date"]
        friday = d + pd.to_timedelta((4 - d.dt.dayofweek) % 7, unit="D")
        wed = friday + pd.Timedelta(days=5)
        daily.loc[jf, "public_date"] = pd.concat([daily.loc[jf, "public_date"], wed], axis=1).max(axis=1)
    # --- ALFRED first-release floor
    if ALFRED_FIRST_RELEASE_CSV.exists():
        fr = pd.read_csv(ALFRED_FIRST_RELEASE_CSV, parse_dates=["date", "first_release"])
        for code, (name, *_rest) in FRED_SERIES.items():
            sel = daily["series"].eq(name)
            sub = fr[fr["series_code"] == code].set_index("date")["first_release"]
            if not sel.any() or sub.empty:
                continue
            floor = pd.to_datetime(daily.loc[sel, "date"].map(sub))
            cur = daily.loc[sel, "public_date"]
            daily.loc[sel, "public_date"] = pd.concat([cur, floor], axis=1).max(axis=1)   # later of the two
    else:
        log("  WARNING: data/factors/alfred_first_release.csv missing; FRED first-release floor NOT applied "
            "(run python -m src.step0s_alfred_first_release)")
    return daily


# ====================================================================================
# assemble daily long file
# ====================================================================================
def build_daily(tsa, yf_long, fred_long):
    rows = []

    # TSA: published same day by 9am, or next business day for the prior day's count
    t = tsa.copy()
    t["series"] = "tsa_checkpoint_travelers"
    t["frequency"] = "D"
    t["public_date"] = t["date"] + pd.Timedelta(days=1)  # conservative: known next calendar day
    t["release_lag_days"] = 1
    t["release_lag_is_rule"] = True
    t["source"] = "TSA passenger-volumes"
    rows.append(t[["date", "series", "value", "frequency", "public_date",
                   "release_lag_days", "release_lag_is_rule", "source"]])

    # yfinance: close price known at/after that day's market close
    if not yf_long.empty:
        y = yf_long.copy()
        y["frequency"] = "D"
        y["public_date"] = y["date"]  # close is public same day after the close
        y["release_lag_days"] = 0
        y["release_lag_is_rule"] = True
        y["source"] = "yfinance"
        rows.append(y[["date", "series", "value", "frequency", "public_date",
                       "release_lag_days", "release_lag_is_rule", "source"]])

    # FRED: public_date = obs date + documented lag.
    # FIX (was LOOK-AHEAD): FRED stamps a MONTHLY obs on the 1st of the reference month, so
    # adding the lag to `date` lands ~a month too early. For freq "M" the lag must be measured
    # from that month's MONTH-END instead (W/D series are already dated at/near the period they
    # describe, so they keep date + lag).
    if not fred_long.empty:
        f = fred_long.copy()
        f["public_date"] = f["date"] + pd.to_timedelta(f["release_lag_days"], unit="D")
        is_monthly = f["frequency"].eq("M")
        f.loc[is_monthly, "public_date"] = (
            f.loc[is_monthly, "date"] + pd.offsets.MonthEnd(0)
            + pd.to_timedelta(f.loc[is_monthly, "release_lag_days"], unit="D")
        )
        # FIX (was LOOK-AHEAD): DTWEXBGS is daily-FREQUENCY data but WEEKLY-RELEASED (Fed H.10
        # comes out Mondays for the prior business week) -- date+1 made Tue-Fri obs public days
        # before the real Monday release. public_date = the Monday after the obs week (Friday of
        # that business week + 3 calendar days), which matches the ALFRED vintage evidence exactly
        # (e.g. 2024-01-02 Tue -> Fri 2024-01-05 -> Mon 2024-01-08, the first vintage that holds it).
        is_dxy = f["source"].eq("FRED:DTWEXBGS")
        wd = f.loc[is_dxy, "date"].dt.dayofweek  # Mon=0..Sun=6 (data is business days only)
        friday_of_week = f.loc[is_dxy, "date"] + pd.to_timedelta((4 - wd) % 7, unit="D")
        f.loc[is_dxy, "public_date"] = friday_of_week + pd.Timedelta(days=3)

        # FIX (was LOOK-AHEAD): apply the SHUTDOWN_RELEASE_OVERRIDE / SHUTDOWN_WINDOWS table above
        # so a federal shutdown's longer real release delay isn't masked by the normal fixed lag
        # (see those tables' comments for the ALFRED evidence). Monthly series keyed by obs month;
        # CCSA (weekly) keyed by its exact obs date.
        for mcode in ("CPIAUCSL", "PCE", "RSAFS", "HOUST"):
            _apply_shutdown_release_dates(f, mcode, FRED_SERIES[mcode][0],
                                           key_fmt=lambda d: d.strftime("%Y-%m"))
        _apply_shutdown_release_dates(f, "CCSA", FRED_SERIES["CCSA"][0],
                                       key_fmt=lambda d: d.strftime("%Y-%m-%d"))

        rows.append(f[["date", "series", "value", "frequency", "public_date",
                       "release_lag_days", "release_lag_is_rule", "source"]])

    daily = pd.concat(rows).sort_values(["series", "date"]).reset_index(drop=True)
    daily = apply_public_date_fixes(daily)
    # Write atomically: other jobs may be reading extra_daily.csv concurrently, so a
    # partially-written file must never be visible at the final path.
    out_path = FACTORS_DIR / "extra_daily.csv"
    if out_path.exists():                            # a series whose download failed keeps the rows of the older file
        old = pd.read_csv(out_path, parse_dates=["date", "public_date"])
        old = old[~old["series"].isin(daily["series"])]
        for series, g in old.groupby("series"):
            log(f"  WARNING: {series} not refreshed, kept from the older file (last value {g['date'].max().date()})")
        if len(old):
            daily = pd.concat([daily, old], ignore_index=True).sort_values(["series", "date"]).reset_index(drop=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    daily.to_csv(tmp_path, index=False)
    os.replace(tmp_path, out_path)
    log(f"wrote data/factors/extra_daily.csv  ({len(daily):,} rows, {daily['series'].nunique()} series)")
    return daily


# ====================================================================================
# assemble monthly file: month-end level, monthly return (price-like series only), yoy
# ====================================================================================
PRICE_LIKE_PREFIXES = tuple(EXTRA_TICKERS)  # yfinance tickers -> compute monthly return
FLOW_SERIES = {"tsa_checkpoint_travelers"}  # daily counts -> monthly value = SUM, not month-end level


def build_monthly(daily):
    out = []
    for series, g in daily.groupby("series"):
        g = g.sort_values("date").set_index("date")
        agg = "sum" if series in FLOW_SERIES else "last"
        # FIX (was WRONG YoY/return across a gap): resample FIRST, then compute monthly_return_pct
        # and yoy_pct on that regular (one row per calendar month) series, and only drop the empty
        # months afterward. The old code called .dropna() right after resample(), which deletes
        # any missing month's row -- so shift(12)/pct_change(), which shift by ROW POSITION, not by
        # actual elapsed calendar months, silently turned into a 13-month (or more) change across
        # any gap. CPI has no 2025-10 observation (BLS never published it), so every stored
        # cpi_all_urban yoy_pct from 2025-11 on was really a 13-month change (e.g. 2025-11 stored
        # 2.9883 vs the true 12-month value of 2.6964). The explicit reindex to a full month-end
        # range is defensive -- resample('ME') already produces a regular index with NaN for an
        # empty bin, but this guarantees it even if the input had an unexpected gap at the edges.
        months = g["value"].resample("ME")
        me_raw = months.sum(min_count=1) if agg == "sum" else months.agg(agg)          # a month without counts is missing, not 0
        if me_raw.dropna().empty:
            continue
        full_idx = pd.date_range(me_raw.index.min(), me_raw.index.max(), freq="ME")
        me_full = me_raw.reindex(full_idx)
        mret_full = (me_full.pct_change() * 100 if series in PRICE_LIKE_PREFIXES
                     else pd.Series(np.nan, index=full_idx))
        yoy_full = (me_full / me_full.shift(12) - 1) * 100
        keep = me_full.notna()
        me = me_full[keep]
        month_end = me.index
        # public_date for the month = the public_date of the actual last observation used,
        # but never earlier than the calendar month-end itself -- e.g. a price series' last
        # trading day can fall a day or two before a weekend/holiday month-end, and the
        # "monthly" figure for that month is not meaningfully final until the month is over.
        last_public = g["public_date"].resample("ME").last().reindex(full_idx)[keep]
        last_public = pd.Series(np.maximum(last_public.values, month_end.values), index=month_end)
        lag = g["release_lag_days"].iloc[0]
        is_rule = bool(g["release_lag_is_rule"].iloc[0])
        df = pd.DataFrame({
            "month_end": month_end, "series": series, "value": me.values,
            "public_date": last_public.values,
            "release_lag_days": lag, "release_lag_is_rule": is_rule,
            "monthly_return_pct": mret_full[keep].values,
            "yoy_pct": yoy_full[keep].values,
        })
        out.append(df)
    monthly = pd.concat(out).sort_values(["series", "month_end"]).reset_index(drop=True)
    # FIX: drop any row for a month that has not finished yet as of the run date (e.g. two days
    # of October data was showing up as a full "2026-10-31" month with a misleading sum/yoy).
    # A finished calendar month can still legitimately lag `TODAY` by a few days (weekends,
    # holidays, a slow source), so this only ever drops the current/future partial month, never a
    # complete past one.
    is_partial = monthly["month_end"] > pd.Timestamp(TODAY)
    if is_partial.any():
        log(f"  dropping {int(is_partial.sum())} partial-current-month row(s) "
            f"(month_end after run date {TODAY}): "
            f"{sorted(monthly.loc[is_partial, 'series'].unique().tolist())}")
        monthly = monthly.loc[~is_partial].reset_index(drop=True)
    # Write atomically: other jobs may be reading extra_monthly.csv concurrently, so a
    # partially-written file must never be visible at the final path.
    out_path = FACTORS_DIR / "extra_monthly.csv"
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    monthly.to_csv(tmp_path, index=False)
    os.replace(tmp_path, out_path)
    log(f"wrote data/factors/extra_monthly.csv  ({len(monthly):,} rows, {monthly['series'].nunique()} series)")
    return monthly


# ====================================================================================
# validation: per-series date coverage + failure list
# ====================================================================================
def validate(daily, failed_tsa, failed_yf, failed_fred):
    log("\n--- validation: per-series daily coverage ---")
    cov = daily.groupby("series")["date"].agg(["min", "max", "count"]).sort_index()
    for s, row in cov.iterrows():
        log(f"  {s:28s} {row['min'].date()} -> {row['max'].date()}  n={int(row['count']):,}")

    all_failed = failed_tsa + failed_yf + failed_fred
    if all_failed:
        log(f"\nFAILURES ({len(all_failed)}): {all_failed}")
    else:
        log("\nNo failures -- all requested series downloaded.")

    (RAW / "factors" / "extra_validation.txt").write_text("\n".join(VALIDATION), encoding="utf-8")


def redate_only():
    """Re-derive public dates in the CURRENT data/factors/extra_daily.csv (no downloads, values
    unchanged), then rebuild extra_monthly.csv. Used for the FX-D2/FX-D3 corrections."""
    daily = pd.read_csv(FACTORS_DIR / "extra_daily.csv", parse_dates=["date", "public_date"],
                        float_precision="round_trip")
    before = daily["public_date"].copy()
    daily = apply_public_date_fixes(daily)
    sentinel = pd.Timestamp("1900-01-01")
    changed = before.fillna(sentinel) != daily["public_date"].fillna(sentinel)
    log("redate-only: daily rows with a changed public_date, by series:")
    log(changed.groupby(daily["series"]).sum().loc[lambda x: x > 0].to_string())
    out_path = FACTORS_DIR / "extra_daily.csv"
    tmp = out_path.with_suffix(".csv.tmp")
    daily.to_csv(tmp, index=False)
    os.replace(tmp, out_path)
    build_monthly(daily)


def main():
    import sys
    if "--redate-only" in sys.argv:
        redate_only()
        return
    log(f"=== step0s_extra_factors  (run {TODAY}) ===\n")
    tsa, failed_tsa = build_tsa()
    yf_long, failed_yf = build_yf()
    fred_long, failed_fred = build_fred()
    daily = build_daily(tsa, yf_long, fred_long)
    build_monthly(daily)
    validate(daily, failed_tsa, failed_yf, failed_fred)


if __name__ == "__main__":
    main()
