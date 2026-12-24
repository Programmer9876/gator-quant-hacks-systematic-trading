"""
step0u_factor_library.py -- job "factor_library"

Assembles the per-month factor library used by the Step 5 correlation sweep and the Step 7
model. Owns ONLY: data/factors_monthly.csv, data/factor_catalog.csv, src/lib/factors.py.
Reads (read-only, does not modify): data/factors/*.csv (lvcva, harry_reid, macau, extras,
online_gambling -- each built and owned by its own upstream job), data/market_macro_monthly.csv and
data/ohlcv_daily.csv (both owned by other jobs; ohlcv_daily.csv's tickers are the same set
market_macro_monthly.csv's month-end levels were built from, so monthly returns are computed
directly off those levels here rather than re-parsing ~3M ohlcv_daily.csv rows -- a deliberate
budget-saving choice, not a different data source).

NO LOOK-AHEAD: every factor column `<f>` gets a companion `<f>__public` column -- the date that
month's value actually became known. Upstream per-source files already carry a real per-row
public_date where the upstream job found one (flagged actual vs rule-based in their own
output); where a source has no per-row public date at all (market_macro_monthly.csv has none),
this script applies ONE documented, conservative rule per column:
  - price/FX/index/vol levels (traded same-day): public_date = that month's last calendar day
    (rule: "close is public same trading day"), public_date_kind = rule.
  - macro indicator levels (unemployment, PCE, claims, etc.): public_date = last business day of
    month t+1 (rule: "~1-month publication lag", a simplification -- BLS/Census/Michigan actual
    release calendars vary day-to-day; see factor_catalog.csv issues), public_date_kind = rule.
  - online gambling (data/factors/online_gambling_monthly.csv, DECISIONS D16): that file already
    stores a `<col>__public` date next to EVERY column (NJ DGE press-release datelines, AGA report
    PDF creationDates), so load_online_gambling() copies those dates through UNCHANGED, and
    check_online_block() proves after every build that no online public date is earlier than the
    source file's (and that every value is identical).

SOURCES (publisher | title | URL | accessed | licence/terms) -- these are the upstream sources
already cited in full, with their own release-rule evidence, in the header comments of the six
scripts this job reads from; repeated here only at the file level per the "every source must be
cited" rule:
  1. LVCVA Research Center, "Executive Summary of Southern Nevada Tourism Indicators" |
     https://www.lvcva.com/research/reports/post/lvcva-executive-summary-of-southern-nevada-tourism-indicators/
     | accessed 2026-10-03 | public, no login, no explicit reuse licence. Via data/factors/lvcva_monthly.csv
     (built by src/step0p_lvcva.py).
  2. Clark County Dept. of Aviation / Harry Reid Intl, "Monthly Airport Traffic Report" |
     https://www.harryreidairport.com/business/airport-operations/financial-reporting-statistics/airport-activity/
     | accessed 2026-10-03 | public government record. Via data/factors/harry_reid_monthly.csv
     (built by src/step0q_harry_reid.py).
  3. DICJ (Macao SAR Gaming Inspection and Coordination Bureau), monthly GGR XML feed |
     https://www.dicj.gov.mo/web/en/information/DadosEstat_mensal/{year}/report_en.xml |
     accessed 2026-10-03 | public Macao SAR government statistics. Via
     data/factors/macau_monthly.csv (built by src/step0r_macau.py).
  4. TSA Passenger Volumes, Yahoo! Finance (yfinance), FRED (fred.stlouisfed.org/graph/fredgraph.csv)
     | accessed 2026-10-03 | see src/step0s_extra_factors.py header for the full per-series list.
     Via data/factors/extra_monthly.csv.
  5. data/market_macro_monthly.csv / data/ohlcv_daily.csv -- owned by another job (step0f/step0g
     "market_yf"-style build); month-end price/index levels and FRED-sourced macro levels for
     tickers in CASINO_TICKERS/MACAU_TICKERS/MARKET_TICKERS/MACRO_COLS below. Underlying data is
     Yahoo! Finance (unofficial API, Yahoo ToS applies) and FRED (public domain). Read-only here;
     no new HTTP requests are made by this script (budget: 0 live network calls).
  6. New Jersey Division of Gaming Enforcement (NJ Office of the Attorney General), monthly
     "DGE Announces <Month> <Year> ... Gaming Revenue Results" press releases | archive index
     https://www.njoag.gov/about/divisions-and-offices/division-of-gaming-enforcement-home/financial-and-statistical-information/monthly-press-releases-and-statistical-summaries/
     (one PDF per month: https://www.nj.gov/oag/ge/docs/Financials/PressRelease<year>/<Month><year>.pdf,
     folder PressRel<year> through 2020) | accessed 2026-10-03 | public NJ state government record,
     no login. Via data/factors/online_gambling_monthly.csv (built by src/step0v_online_gambling.py).
  7. American Gaming Association, "Commercial Gaming Revenue Tracker" (national, quarterly report
     PDFs; the per-quarter URLs are listed in AGA_QUARTERS of src/step0v_online_gambling.py, e.g.
     https://www.americangaming.org/wp-content/uploads/2024/05/Q1-2024_CGRT.pdf ) | accessed
     2026-10-03 | public AGA research reports, no login; AGA says figures can be revised. Same file.
  8. Nevada Gaming Control Board, monthly "Gaming Revenue Report", e.g.
     https://www.gaming.nv.gov/siteassets/content/about/gaming-revenue/monthly-revenue-report----may-2026.pdf
     | accessed 2026-10-03 | public NV state government record. Checked for a statewide
     mobile-sports share and none can be extracted cheaply, so online_nv_mobile_sports_share is an
     EMPTY column (documented, not fabricated). Same file.

Run:  python -m src.step0u_factor_library
"""
import os
import time

import numpy as np
import pandas as pd

from src.config import DATA

FACTORS_DIR = DATA / "factors"
OUT_MONTHLY = DATA / "factors_monthly.csv"
OUT_CATALOG = DATA / "factor_catalog.csv"

# Market-side column groups in data/market_macro_monthly.csv (see job "market_yf"'s own build).
CASINO_TICKERS = ["MGM", "WYNN", "RRR", "BYD", "LVS", "CZR", "PENN", "CHDN"]
MACAU_TICKERS = ["0027.HK", "1128.HK", "1928.HK", "2282.HK", "MLCO"]   # Galaxy, Wynn Macau, Sands China, MGM China, Melco
MARKET_TICKERS = ["SPY", "XLY", "JETS", "^HSI", "^TNX", "^VIX", "CNY=X", "DX-Y.NYB", "CL=F"]
MACRO_COLS = ["real_disp_income", "consumer_sentiment", "unemployment", "gas_price",
              "t10y2y_spread", "hy_oas_spread", "initial_claims", "vix_fred", "wti_spot",
              "personal_saving_rate"]
# FRED code behind each MACRO_COLS name (see src/step0f_market_data.py FRED_SERIES) -- used
# only to build a real, series-specific source_url for factor_catalog.csv.
MACRO_FRED_CODE = {"real_disp_income": "DSPIC96", "consumer_sentiment": "UMCSENT",
                    "unemployment": "UNRATE", "gas_price": "GASREGW", "t10y2y_spread": "T10Y2Y",
                    "hy_oas_spread": "BAMLH0A0HYM2", "initial_claims": "ICSA", "vix_fred": "VIXCLS",
                    "wti_spot": "DCOILWTICO", "personal_saving_rate": "PSAVERT"}

# FIX (BLOCKING: LOOK-AHEAD): confirmed first-release dates for FRED macro observation-months
# that a federal shutdown delayed well past the normal release_lag_days_assumed in
# data/macro_daily.csv (that file's own known_date_assumed is NOT shutdown-adjusted -- see its
# shutdown_risk_flag column and src/step0f_market_data.py's SHUTDOWN_WINDOWS header comment,
# whose own ALFRED-vintage evidence is reproduced here as the source of these dates). Keyed by
# (macro_daily series_name, "YYYY-MM" observation month) -> actual/ALFRED-confirmed release date.
SHUTDOWN_RELEASE_OVERRIDE = {
    ("real_disp_income", "2018-10"): "2019-03-01", ("real_disp_income", "2018-11"): "2019-03-01",
    ("real_disp_income", "2018-12"): "2019-03-01",
    ("personal_saving_rate", "2018-10"): "2019-03-01", ("personal_saving_rate", "2018-11"): "2019-03-01",
    ("personal_saving_rate", "2018-12"): "2019-03-01",
    # FIX: the 2018-19 BEA backlog did not clear with the Dec-2018 catch-up release above -- it
    # also pushed the next TWO obs months' own releases out (ALFRED-confirmed first-release
    # vintage dates, same evidence as src/step0f_market_data.py's SHUTDOWN_WINDOWS header and
    # tests/test_step0_market_yf.py's BEA_2019_FIRST_RELEASE): Jan-2019 obs first released
    # 2019-03-29 (~87d vs the normal ~62d), Feb-2019 obs first released 2019-04-29 (~87d).
    # Mar-2019 obs was back on the normal ~62d schedule, so no override past Feb-2019.
    ("real_disp_income", "2019-01"): "2019-03-29", ("real_disp_income", "2019-02"): "2019-04-29",
    ("personal_saving_rate", "2019-01"): "2019-03-29", ("personal_saving_rate", "2019-02"): "2019-04-29",
    # 2025-26 shutdown backlog (see src/step0f_market_data.py SHUTDOWN_WINDOWS for the full
    # ALFRED evidence); dates below are the cached full-scan first-release dates from
    # data/raw/tester2_alfred_first_release_{DSPIC96,PSAVERT}.csv (each re-verified: observation
    # absent in the vintage the day before, present on the date given).
    ("real_disp_income", "2025-09"): "2025-12-05", ("personal_saving_rate", "2025-09"): "2025-12-05",
    ("real_disp_income", "2025-10"): "2026-01-22", ("personal_saving_rate", "2025-10"): "2026-01-22",
    ("real_disp_income", "2025-11"): "2026-01-22", ("personal_saving_rate", "2025-11"): "2026-01-22",
    # FIX (BLOCKING, round 1 tester): this pair was "2026-02-16" -- 4 days BEFORE the real
    # release, a look-ahead bug. Corrected to 2026-02-20, confirmed 3 ways: live ALFRED
    # (observation absent in the 2026-02-16 and 2026-02-19 vintages, present in 2026-02-20),
    # BEA's own schedule (https://www.bea.gov/news/2026/personal-income-and-outlays-december-2025,
    # "December 2025 | February 20, 2026"), and the cached ALFRED scan above.
    ("real_disp_income", "2025-12"): "2026-02-20", ("personal_saving_rate", "2025-12"): "2026-02-20",
    ("real_disp_income", "2026-01"): "2026-03-13", ("personal_saving_rate", "2026-01"): "2026-03-13",
    ("real_disp_income", "2026-02"): "2026-04-09", ("personal_saving_rate", "2026-02"): "2026-04-09",
    # UNRATE: cached full-scan first-release dates from
    # data/raw/tester2_alfred_first_release_UNRATE.csv (same shutdown; no 2025-10 obs exists --
    # the October household survey was never collected, see step0f's SHUTDOWN_WINDOWS comment).
    ("unemployment", "2025-09"): "2025-11-20", ("unemployment", "2025-11"): "2025-12-16",
    # FIX (BLOCKING, round 1 tester): ICSA (initial_claims) had NO override at all for obs month
    # 2025-09, so it fell through to known_date_assumed (2025-09-27 week, date+5d = 2025-10-02)
    # plus the generic +30d shutdown buffer = 2025-11-01 -- 19 days BEFORE the real, independently
    # ALFRED-confirmed release of 2025-11-20 (absent 2025-11-19, present 2025-11-20), a look-ahead
    # bug in mkt_initial_claims__public for month 2025-09. The 2025-09-27 week was part of the
    # same shutdown bulk catch-up documented in step0f's SHUTDOWN_WINDOWS (released ~2025-11-20..
    # 26 alongside the Oct/Nov weeks); Oct and Nov's own monthly aggregates still clear the
    # generic +30d buffer without a bug (their last contributing week's assumed lag pushes well
    # past the 2025-11-20..26 catch-up window once floored at month-end), so only 2025-09 needs an
    # explicit override.
    ("initial_claims", "2025-09"): "2025-11-20",
}
# Generic conservative buffer (days) added on top of known_date_assumed for any OTHER
# shutdown_risk_flag=1 row with no specific override above -- always pushes the public date
# LATER (never earlier), so it cannot introduce look-ahead; sized from the smallest observed
# shutdown delay across the override cases above (28-39 days).
SHUTDOWN_GENERIC_BUFFER_DAYS = 30

CATALOG_ROWS = []  # collected as we go; written out at the end
TODAYS_VINTAGE = " (today's vintage, revisions not tracked)"   # the public date is right, the value may have been revised since


def _catalog(factor, desc, units, freq, publisher, url, citation, rule, kind, series):
    """Record one factor_catalog.csv row, deriving first/last month and n_missing from `series`."""
    s = series.dropna()
    fmt = lambda ts: ts.strftime("%Y-%m") if pd.notna(ts) else ""
    CATALOG_ROWS.append({
        "factor": factor, "description": desc, "units": units, "frequency": freq,
        "source_publisher": publisher, "source_url": url, "citation": citation,
        "release_rule": rule, "public_date_kind": kind,
        "first_month": fmt(s.index.min()) if len(s) else "", "last_month": fmt(s.index.max()) if len(s) else "",
        "n_missing": int(series.isna().sum()), "job": "factor_library",
    })


def month_end(period_str: str) -> pd.Timestamp:
    """'2024-03' -> 2024-03-31 (calendar last day, used as the month index)."""
    return pd.Period(period_str, freq="M").end_time.normalize()


def load_lvcva() -> pd.DataFrame:
    df = pd.read_csv(FACTORS_DIR / "lvcva_monthly.csv")
    df.index = df["month"].apply(month_end)
    pub = pd.to_datetime(df["public_date"])
    rule = df["public_date_is_rule_based"].fillna(True)
    cols = [c for c in df.columns if c not in ("month", "public_date", "public_date_is_rule_based")]
    out = {}
    for c in cols:
        out[f"lvcva_{c}"] = df[c]
        out[f"lvcva_{c}__public"] = pub
        _catalog(f"lvcva_{c}", f"LVCVA Southern Nevada tourism indicator: {c}{TODAYS_VINTAGE}", "level or % yoy",
                  "M", "LVCVA Research Center",
                  "https://www.lvcva.com/research/reports/post/lvcva-executive-summary-of-southern-nevada-tourism-indicators/",
                  "LVCVA Executive Summary of Southern Nevada Tourism Indicators (monthly workbook)",
                  "rule-based: last business day of month t+1 (no per-month confirmed publish date recoverable)",
                  "rule" if rule.any() else "actual", pd.Series(df[c].values, index=df.index))
    return pd.DataFrame(out, index=df.index)


def load_harry_reid() -> pd.DataFrame:
    df = pd.read_csv(FACTORS_DIR / "harry_reid_monthly.csv")
    df.index = df["month"].apply(month_end)
    pub = pd.to_datetime(df["public_date"])
    cols = [c for c in df.columns if c not in ("month", "public_date", "public_date_source", "public_date_adj")]
    out = {}
    for c in cols:
        out[f"airport_{c}"] = df[c]
        out[f"airport_{c}__public"] = pub
        # FIX (was LOOK-AHEAD-adjacent mislabel): upstream's actual-date rows are tagged
        # "pdf_metadata_creation_date", not "pdf_metadata" -- the old check never matched, so
        # every one of the 56 real-dated airport months was mislabeled "rule" in the catalog.
        # FX-D4 (LA-factor_library-7): a PDF creation date is NOT a posting date (it can be days
        # earlier), so these dates are no longer called "actual": they are creation date + 2 US
        # business days, an estimate, hence kind = "rule".
        kind = "rule"
        _catalog(f"airport_{c}", f"Harry Reid Intl monthly traffic report: {c}", "level or % yoy",
                  "M", "Clark County Dept. of Aviation / Harry Reid Intl",
                  "https://www.harryreidairport.com/business/airport-operations/financial-reporting-statistics/airport-activity/",
                  "Harry Reid Intl Monthly Airport Traffic Report (per-month Traffic Summary PDF)",
                  "PDF metadata creationDate + 2 US business days (creation date can precede posting); rule-based fallback otherwise",
                  kind, pd.Series(df[c].values, index=df.index))
    return pd.DataFrame(out, index=df.index)


def load_macau() -> pd.DataFrame:
    df = pd.read_csv(FACTORS_DIR / "macau_monthly.csv")
    df.index = df["month"].apply(month_end)  # source gives 1st-of-month; normalize to month-end
                                              # so it aligns with every other loader's index
    pub = pd.to_datetime(df["public_date"])
    cols = [c for c in df.columns if c not in ("month", "public_date", "release_date_type", "source")]
    out = {}
    for c in cols:
        out[f"macau_{c}"] = df[c]
        out[f"macau_{c}__public"] = pub
        _catalog(f"macau_{c}", f"DICJ Macau monthly gaming statistic: {c}", "MOP millions, level, or % yoy",
                  "M", "DICJ (Macao SAR Gaming Inspection and Coordination Bureau)",
                  "https://www.dicj.gov.mo/web/en/information/DadosEstat_mensal/{year}/report_en.xml",
                  "DICJ Monthly Gross Revenue from Games of Fortune (XML data feed)",
                  "rule-based: 1st calendar day of month t+1 (per DICJ's own 'Next Update' notice)",
                  "rule", pd.Series(df[c].values, index=df.index))
    return pd.DataFrame(out, index=df.index)


# Per-series real source (FIX: catalog used to cite "see src/step0s_extra_factors.py header"
# for all 71 extra_* factors instead of that series' own publisher/URL). Mirrors the
# EXTRA_TICKERS / FRED_SERIES tables already defined, cited and sourced in that script's header.
_YF_EXTRA_TICKERS = ["MC.PA", "CFR.SW", "RMS.PA", "UP", "GD", "TXT", "EMBJ", "HLT", "MAR",
                     "VICI", "GLPI", "BTC-USD", "^N225", "^KS11", "KRW=X", "HKD=X", "SGD=X"]
_FRED_EXTRA_CODE = {  # friendly series name (as it appears in extra_monthly.csv) -> FRED code
    "jet_fuel_gulf_coast": "DJFUELUSGULF", "cpi_all_urban": "CPIAUCSL", "pce": "PCE",
    "retail_sales": "RSAFS", "housing_starts": "HOUST", "chicago_fed_nfci": "NFCI",
    "sp500_index": "SP500", "broad_dollar_index": "DTWEXBGS", "continued_claims": "CCSA",
}


def _extra_source(series: str):
    """-> (publisher, url) for one extra_monthly.csv series, citing its real origin."""
    if series in _YF_EXTRA_TICKERS:
        return "Yahoo! Finance (yfinance)", f"https://finance.yahoo.com/quote/{series}"
    if series in _FRED_EXTRA_CODE:
        code = _FRED_EXTRA_CODE[series]
        return "FRED (St. Louis Fed)", f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}"
    if series == "tsa_checkpoint_travelers":
        return "TSA", "https://www.tsa.gov/travel/passenger-volumes"
    return "see src/step0s_extra_factors.py header", "https://fred.stlouisfed.org/"  # should not hit


def load_extras() -> pd.DataFrame:
    df = pd.read_csv(FACTORS_DIR / "extra_monthly.csv")
    df["month_end"] = pd.to_datetime(df["month_end"])
    out = {}
    for series, g in df.groupby("series"):
        g = g.set_index("month_end").sort_index()
        name = f"extra_{series}"
        pub = g["public_date"].pipe(pd.to_datetime)
        kind = "rule" if g["release_lag_is_rule"].astype(bool).any() else "actual"
        publisher, url = _extra_source(series)
        vintage = "" if series in _YF_EXTRA_TICKERS else TODAYS_VINTAGE
        out[f"{name}_level"] = g["value"]
        out[f"{name}_level__public"] = pub
        _catalog(f"{name}_level", f"Extra factor level: {series}{vintage}", "native units", "M",
                  publisher, url, f"extra_monthly.csv series={series}",
                  "see src/step0s_extra_factors.py per-series release lag", kind, g["value"])
        if g["monthly_return_pct"].notna().any():
            out[f"{name}_mret"] = g["monthly_return_pct"]
            out[f"{name}_mret__public"] = pub
            _catalog(f"{name}_mret", f"Extra factor monthly return: {series}{vintage}", "%", "M",
                      publisher, url, f"extra_monthly.csv series={series}",
                      "same public date as the level", kind, g["monthly_return_pct"])
        if g["yoy_pct"].notna().any():
            out[f"{name}_yoy"] = g["yoy_pct"]
            out[f"{name}_yoy__public"] = pub
            _catalog(f"{name}_yoy", f"Extra factor YoY %: {series}{vintage}", "%", "M",
                      publisher, url, f"extra_monthly.csv series={series}",
                      "same public date as the level", kind, g["yoy_pct"])
    idx = sorted(set().union(*[s.index for s in out.values()])) if out else []
    return pd.DataFrame(out).reindex(idx)


_FR_CACHE = {}


def _first_release_tables():
    """series code -> {observation date: ALFRED first-release date}, from alfred_first_release.csv
    (monthly macro series only are used here). Stops if the file has not been built."""
    if not _FR_CACHE:
        path = FACTORS_DIR / "alfred_first_release.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing, so macro numbers could be dated before their real release: run "
                                    "python -m src.step0s_alfred_first_release, then src.step0s_extra_factors, then this script")
        fr = pd.read_csv(path, parse_dates=["date", "first_release"])
        for code, g in fr.groupby("series_code"):
            _FR_CACHE[code] = dict(zip(g["date"], g["first_release"]))
    return _FR_CACHE


def load_market() -> pd.DataFrame:
    """market_macro_monthly.csv has no per-row public_date (owned by another job) -- apply the
    two documented rules from the header comment: same-month-end for tradeable levels, t+1
    last-business-day for macro indicator levels."""
    path = DATA / "market_macro_monthly.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    df.index = df["month"].apply(month_end)
    out = {}
    price_cols = [c for c in (CASINO_TICKERS + MACAU_TICKERS + MARKET_TICKERS) if c in df.columns]
    for c in price_cols:
        safe = c.replace("^", "").replace("=", "").replace(".", "_")
        level_pub = df.index.to_series()  # rule: public same calendar day as month-end close
        out[f"mkt_{safe}_level"] = df[c]
        out[f"mkt_{safe}_level__public"] = level_pub
        ret = df[c].pct_change() * 100
        out[f"mkt_{safe}_mret"] = ret
        out[f"mkt_{safe}_mret__public"] = level_pub
        group = "Macau-exposed" if c in MACAU_TICKERS else ("casino" if c in CASINO_TICKERS else "market/macro")
        for suffix, desc_u in ((f"mkt_{safe}_level", "month-end price/index level"),
                                (f"mkt_{safe}_mret", "monthly return, %")):
            _catalog(suffix, f"{group} ticker {c}: {desc_u}", "level" if "level" in suffix else "%", "M",
                      "Yahoo! Finance (yfinance) via market_macro_monthly.csv",
                      "https://finance.yahoo.com/", f"market_macro_monthly.csv column {c}",
                      "rule-based: public same calendar day as month-end close (tradeable asset)",
                      "rule", df[c] if "level" in suffix else ret)
    # FIX (BLOCKING: LOOK-AHEAD): read each macro observation's REAL known_date_assumed and
    # shutdown_risk_flag from data/macro_daily.csv (the upstream owner already computed a
    # per-series, per-month release lag there) instead of one flat "last business day of t+1"
    # rule for every macro column -- that flat rule ignored both the per-series lag (e.g.
    # personal-income's real ~62-day lag vs unemployment's ~41-day lag) and shutdown delays,
    # which dated several shutdown-held-back releases weeks before they were actually public.
    macro_daily_path = DATA / "macro_daily.csv"
    md = pd.read_csv(macro_daily_path, parse_dates=["date", "known_date_assumed"]) if macro_daily_path.exists() else pd.DataFrame()

    macro_cols = [c for c in MACRO_COLS if c in df.columns]
    for c in macro_cols:
        sub = md[md["series_name"] == c].set_index("date") if len(md) else pd.DataFrame()
        pub_vals, kind_vals = [], []
        for month_end_ts in df.index:
            month_start = pd.Timestamp(month_end_ts).replace(day=1)
            mstr = month_start.strftime("%Y-%m")
            # For D/W-frequency macro series (gas_price, t10y2y_spread, hy_oas_spread,
            # initial_claims, vix_fred, wti_spot), market_macro_monthly.csv's "monthly" level is
            # an aggregate over the WHOLE month -- it can only be fully known once that month's
            # LAST daily/weekly observation is public, so we take the latest known_date_assumed
            # among all of this month's macro_daily.csv rows (a range match also covers true
            # monthly series, which have exactly one row dated to month_start).
            in_month = sub.loc[(sub.index >= month_start) & (sub.index <= month_end_ts)] if len(sub) else sub
            if len(in_month):
                # Month can't be "fully known" before it ends even if the last underlying
                # weekly/daily print landed a few days earlier -- floor at month-end.
                known = max(in_month["known_date_assumed"].max(), month_end_ts)
                shutdown = bool(in_month["shutdown_risk_flag"].any())
                override = SHUTDOWN_RELEASE_OVERRIDE.get((c, mstr))
                if override is not None:
                    # FIX (defensive, round 1 tester): take max(override, known, month_end), not
                    # just max(override, month_end) -- an override value that is itself wrong (as
                    # the 2025-12 DSPIC96/PSAVERT and 2025-09 ICSA cases were) used to be able to
                    # land BEFORE the generic per-row known_date_assumed floor with no safety net.
                    # This can never make a correct override later than intended (known_date_assumed
                    # is always <= the true first release for a non-shutdown-buffered row), but it
                    # bounds the damage of a mistyped/stale override going forward.
                    pub_vals.append(max(pd.Timestamp(override), known, month_end_ts)); kind_vals.append("actual")
                elif shutdown:
                    buffered = known + pd.Timedelta(days=SHUTDOWN_GENERIC_BUFFER_DAYS)
                    pub_vals.append(buffered); kind_vals.append("rule")
                else:
                    pub_vals.append(known); kind_vals.append("rule")
            else:
                # No per-row release-lag data for this month (shouldn't normally happen for
                # MACRO_COLS, which macro_daily.csv covers 2015-01 on) -- documented fallback.
                pub_vals.append(pd.date_range(end=month_start + pd.offsets.MonthEnd(2), periods=1, freq="BME")[0])
                kind_vals.append("rule")
        pub = pd.Series(pub_vals, index=df.index)
        # FX-D2 (LA-market_costs-5): never earlier than the date the observation first appeared in
        # ALFRED (monthly series only; floor looked up by the month's first day).
        floor_code = MACRO_FRED_CODE.get(c)
        if floor_code in _first_release_tables():
            fr_map = _first_release_tables()[floor_code]
            fl = pd.Series([fr_map.get(pd.Timestamp(m).replace(day=1)) for m in df.index], index=df.index)
            pub = pd.Series(np.where(fl.notna() & (pd.to_datetime(fl) > pub), pd.to_datetime(fl), pub), index=df.index)
        out[f"mkt_{c}"] = df[c]
        out[f"mkt_{c}__public"] = pub
        fred_code = MACRO_FRED_CODE.get(c, "")
        kind = "actual" if any(k == "actual" for k in kind_vals) else "rule"
        _catalog(f"mkt_{c}", f"Macro indicator level: {c} (FRED {fred_code}; today's vintage, "
                  "revisions not tracked)", "native units", "M",
                  "FRED (St. Louis Fed) via market_macro_monthly.csv / data/macro_daily.csv",
                  f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={fred_code}",
                  f"market_macro_monthly.csv column {c}; public date from data/macro_daily.csv "
                  "known_date_assumed, shutdown-overridden where confirmed (see SHUTDOWN_RELEASE_OVERRIDE)",
                  "per-row known_date_assumed from data/macro_daily.csv, shutdown-adjusted; "
                  "see release_lag_days_assumed/shutdown_risk_flag there for the per-series rule",
                  kind, df[c])
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------------------------
# Online-gambling "draw_away" factors (DECISIONS D16)
#
# data/factors/online_gambling_monthly.csv was finished AFTER the first assembly run, and this
# script had no loader for it, so it was never merged. The file (built by
# src/step0v_online_gambling.py, whose header documents every column) has three groups of columns:
#   nj  = New Jersey DGE monthly press releases (online casino "iGaming", online sports betting)
#   aga = American Gaming Association national QUARTERLY tracker (a quarter's value is repeated on
#         the quarter's 3 months)
#   nv  = Nevada mobile-sports share (checked; no clean statewide figure exists -> column is EMPTY)
# ---------------------------------------------------------------------------------------------
ONLINE_CSV = FACTORS_DIR / "online_gambling_monthly.csv"

# group -> (short label, publisher, source_url, citation). All three source_urls were link-checked
# OK (HTTP 200) on 2026-10-03, see results/link_check.md; the per-month / per-quarter PDF addresses
# are in the citation text.
ONLINE_SOURCES = {
    "nj": ("NJ DGE",
           "New Jersey Division of Gaming Enforcement (NJ Office of the Attorney General)",
           "https://www.njoag.gov/about/divisions-and-offices/division-of-gaming-enforcement-home/"
           "financial-and-statistical-information/monthly-press-releases-and-statistical-summaries/",
           "NJ DGE monthly press releases 'DGE Announces <Month> <Year> ... Gaming Revenue Results', one PDF per month: "
           "https://www.nj.gov/oag/ge/docs/Financials/PressRelease<year>/<Month><year>.pdf (2021 on; folder "
           "PressRel<year> for 2016-2020); parsed by src/step0v_online_gambling.py; accessed 2026-10-03"),
    "aga": ("AGA",
            "American Gaming Association (Commercial Gaming Revenue Tracker)",
            "https://www.americangaming.org/wp-content/uploads/2024/05/Q1-2024_CGRT.pdf",
            "AGA Commercial Gaming Revenue Tracker, one quarterly report PDF per quarter (all URLs in AGA_QUARTERS of "
            "src/step0v_online_gambling.py; source_url is the latest one, Q1 2024); figures compiled by AGA from state "
            "regulators' disclosures; accessed 2026-10-03"),
    "nv": ("NGCB",
           "Nevada Gaming Control Board",
           "https://www.gaming.nv.gov/siteassets/content/about/gaming-revenue/monthly-revenue-report----may-2026.pdf",
           "NGCB monthly Gaming Revenue Report (May 2026 inspected: no clean statewide mobile-sports share in it, so the "
           "column is empty); accessed 2026-10-03"),
}

# One entry per factor column of the source file: column -> (group, what it is, units, frequency).
# Units matter here: the *_yoy columns are FRACTIONS (0.10 = +10%), and nj_online_share_of_total_win
# is a FRACTION while us_online_share_q is a PERCENT -- do not mix them up.
ONLINE_COLUMNS = {
    "nj_igaming_win": ("nj", "Internet Gaming Win (online casino games: slots, tables, poker)",
                       "USD per month", "M"),
    "nj_igaming_win_yoy": ("nj", "Internet Gaming Win, change vs the same month a year earlier (computed from the series)",
                           "fraction (0.10 = +10%)", "M"),
    "nj_casino_win": ("nj", "land-based Casino Win of the Atlantic City casino hotels (context for the online share)",
                      "USD per month", "M"),
    "nj_sports_wagering_rev": ("nj", "Sports Wagering Gross Revenue, retail and online combined, casinos and racetracks",
                               "USD per month", "M"),
    "nj_total_gaming_rev": ("nj", "Total Gaming Revenue = casino win + internet gaming win + sports wagering gross revenue",
                            "USD per month", "M"),
    "nj_online_sports_handle": ("nj", "online (internet) sports wagering handle; DGE's retail-vs-online handle table is "
                                "missing from some releases",
                                "USD per month", "M"),
    "nj_online_sports_handle_yoy": ("nj", "online sports wagering handle, change vs the same month a year earlier (computed)",
                                    "fraction (0.10 = +10%)", "M"),
    "nj_online_sports_revenue": ("nj", "online-only sports wagering gross revenue (DGE prints this line only from the "
                                 "January 2025 release)",
                                 "USD per month", "M"),
    "nj_online_sports_revenue_yoy": ("nj", "online sports wagering revenue, change vs the same month a year earlier (computed)",
                                     "fraction (0.10 = +10%)", "M"),
    "nj_online_share_of_total_win": ("nj", "iGaming share of NJ total gaming revenue = nj_igaming_win / nj_total_gaming_rev "
                                     "(leaves out online sports, so it understates the full online share)",
                                     "fraction 0-1", "M"),
    "nv_mobile_sports_share": ("nv", "mobile share of Nevada sports wagering -- EMPTY: the NGCB monthly report has no clean "
                              "statewide figure (column kept so the schema matches the source file)",
                              "share (no values)", "M"),
    "us_igaming_rev_q": ("aga", "US iGaming revenue for the quarter, repeated on the quarter's 3 months",
                         "USD per quarter", "Q"),
    "us_sports_betting_rev_q": ("aga", "US sports betting revenue for the quarter (AGA headline figure, includes some retail), "
                                "repeated on the quarter's 3 months",
                                "USD per quarter", "Q"),
    "us_online_share_q": ("aga", "US online share (iGaming + online sports betting) of commercial gaming revenue as AGA states "
                          "it, repeated on the quarter's 3 months; AGA's definition varies a little by quarter",
                          "percent 0-100 (NOT a fraction)", "Q"),
}


def _online_release_rule(df: pd.DataFrame, valued: pd.Series, group: str):
    """-> (public_date_kind, release_rule text) for one online factor. `df` is the source file
    (month-end index); `valued` marks the months where this factor has a value."""
    if not valued.any():
        return "rule", "no values and no public dates (column is empty; kept so the schema matches the source file)"
    if group == "nj":
        # nj_release_date_type is stored per month: 'actual' = the press release's own "For Immediate
        # Release" date; 'rule' = fallback of the 15th of month t+1 (used when that line is missing
        # or impossible, e.g. DGE's Dec-2016 release misprints the year).
        by_month = df["nj_release_date_type"]
        n_actual = int((valued & (by_month == "actual")).sum())
        rule_months = df.index[(valued & (by_month == "rule")).to_numpy()].strftime("%Y-%m")
        text = (f"NJ DGE press-release dateline ('For Immediate Release') = actual public date for {n_actual} of "
                f"{n_actual + len(rule_months)} months with a value")
        if len(rule_months):
            text += f"; rule-based fallback (15th of month t+1) for {len(rule_months)}: {', '.join(rule_months)}"
        text += "; same date for every NJ column of a month; source file's __public dates copied unchanged"
        # Label by the majority of months, like the airport/macro columns ('actual' when real dates
        # were found); the exact counts are in the text above.
        return ("actual" if n_actual >= len(rule_months) else "rule"), text
    if group == "aga":
        quarters = ", ".join(df.index[valued.to_numpy()].to_period("Q").unique().astype(str))
        return "actual", (f"AGA report PDF metadata creationDate = observed source date, quarters {quarters} "
                          "(a LOWER bound on the true publication date, not a confirmed release date); the quarter's "
                          "value is public from that date for all 3 of its months; source file's __public dates "
                          "copied unchanged")
    return "rule", "source file's own __public dates, copied unchanged"


def load_online_gambling() -> pd.DataFrame:
    """data/factors/online_gambling_monthly.csv -> one `online_<col>` factor per column.

    Unlike the other source files, this one already stores a `<col>__public` date next to EVERY
    value column (the NJ columns of a month share that month's press-release date; the AGA
    columns carry their report's date). Those dates are copied through UNCHANGED, so the library
    never says an online value became public earlier than the source file does
    (check_online_block() proves it after every build). `nj_release_date_type`, `category` and
    `source` have no `__public` partner: they are labels, not factors, and are left out."""
    df = pd.read_csv(ONLINE_CSV)
    df.index = df["month"].apply(month_end)  # source gives 1st-of-month; normalize to month-end
                                              # so it aligns with every other loader's index
    category = df["category"].dropna().iloc[0]  # 'draw_away': the owner's name for this group
    month_ends = pd.Series(df.index, index=df.index)
    out = {}
    for c in [c for c in df.columns if f"{c}__public" in df.columns]:
        if c not in ONLINE_COLUMNS:  # a new upstream column needs a description + source first
            raise KeyError(f"{ONLINE_CSV.name} has a new factor column {c!r}: add it to ONLINE_COLUMNS "
                           "(description, units, source group) so the catalog can cite it")
        group, what, units, freq = ONLINE_COLUMNS[c]
        short, publisher, url, citation = ONLINE_SOURCES[group]
        pub = pd.to_datetime(df[f"{c}__public"])
        valued = df[c].notna()
        # NO LOOK-AHEAD guard: a value cannot be public before its month is over (or have no date).
        too_early = valued & ~(pub > month_ends)
        if too_early.any():
            raise ValueError(f"{c}: {int(too_early.sum())} value(s) with a public date on/before month-end or no date, "
                             f"e.g. {df.index[too_early.to_numpy()][:3].strftime('%Y-%m').tolist()}")
        kind, rule = _online_release_rule(df, valued, group)
        out[f"online_{c}"] = df[c]
        out[f"online_{c}__public"] = pub
        _catalog(f"online_{c}", f"Online-gambling {category} factor ({short}): {what}", units, freq,
                  publisher, url, citation, rule, kind, df[c])
    return pd.DataFrame(out, index=df.index)


def check_online_block(monthly_csv) -> int:
    """NO-LOOK-AHEAD proof for the online block. Re-reads a WRITTEN library file (`monthly_csv`) and
    the source file, and checks for every online factor and month that the library's value is
    identical and its `__public` date is NOT EARLIER than the source file's date. Raises
    ValueError if not; otherwise returns how many (month, factor) public dates were compared."""
    lib = pd.read_csv(monthly_csv).set_index("month")      # month looks like '2016-01'
    src = pd.read_csv(ONLINE_CSV)
    src["month"] = src["month"].str[:7]                    # '2016-01-01' -> '2016-01'
    src = src.set_index("month")
    n_dates, problems = 0, []
    for c in [c for c in src.columns if f"{c}__public" in src.columns]:
        if f"online_{c}" not in lib.columns or f"online_{c}__public" not in lib.columns:
            problems.append(f"{c}: missing from the library")
            continue
        src_pub = pd.to_datetime(src[f"{c}__public"])
        lib_pub = pd.to_datetime(lib[f"online_{c}__public"]).reindex(src.index)  # same months as the source
        has_date = src_pub.notna()
        n_dates += int(has_date.sum())
        if (has_date & ~(lib_pub >= src_pub)).any():  # earlier than the source (or lost) = look-ahead risk
            problems.append(f"{c}: public date earlier than, or missing vs, the source file")
        a = src[c].astype(float).to_numpy()
        b = lib[f"online_{c}"].reindex(src.index).astype(float).to_numpy()
        if not np.allclose(a, b, rtol=1e-9, atol=0, equal_nan=True):
            problems.append(f"{c}: values differ from the source file")
    if problems:
        raise ValueError("online-gambling block check FAILED: " + "; ".join(problems))
    return n_dates


def _write_csv_safely(df: pd.DataFrame, final_path, check=None):
    """Write `df` next to `final_path` as '<name>.tmp', run `check(tmp_path)` on it (if given), then
    swap it in with os.replace. So (1) another job reading the file never sees a half-written CSV
    and (2) a failed check leaves the previous file untouched. Returns whatever `check` returned."""
    tmp = final_path.with_name(final_path.name + ".tmp")
    df.to_csv(tmp, index=False)
    result = None
    try:
        if check is not None:
            result = check(tmp)
    except Exception:
        tmp.unlink(missing_ok=True)  # don't leave a rejected file lying around
        raise
    for _ in range(10):
        try:
            os.replace(tmp, final_path)
            return result
        except PermissionError:      # Windows: another process has the old file open this instant
            time.sleep(0.5)
    os.replace(tmp, final_path)      # last try -- if it still fails, let the error show
    return result


def assemble_library(pieces) -> pd.DataFrame:
    """Join the loader outputs into the factors_monthly table (month string first column).
    FX-D6 (LA-factor_library-9): months whose month-end is still in the future (the partial current
    month) are dropped."""
    pieces = [p for p in pieces if len(p)]
    full = pd.concat(pieces, axis=1, sort=True).sort_index()
    full.index.name = "month"
    full = full[(full.index >= "2015-01-01") & (full.index <= pd.Timestamp.today().normalize())]
    full.insert(0, "month_str", full.index.strftime("%Y-%m"))
    full = full.drop(columns=[c for c in full.columns if c == "month"], errors="ignore")
    return full.rename(columns={"month_str": "month"})


def finalize_catalog(rows, full) -> pd.DataFrame:
    """Catalog table from CATALOG_ROWS. The rows were filled before the partial month was dropped;
    where a factor's last_month is that dropped month, move it back to its last month still in the
    table (the dropped row held a value, so n_missing is unchanged)."""
    cat = pd.DataFrame(rows).sort_values("factor")
    final_month = full["month"].iloc[-1]
    late = cat["last_month"].astype(str) > final_month
    for i in cat.index[late]:
        ser = full.set_index("month")[cat.loc[i, "factor"]].dropna()
        cat.loc[i, "last_month"] = ser.index.max() if len(ser) else ""
    return cat


def main():
    # Online gambling is LAST so the original 195 factors keep their column order (DECISIONS D16:
    # it was missing from the first assembly run because this script had no loader for it).
    full = assemble_library([load_lvcva(), load_harry_reid(), load_macau(), load_extras(), load_market(),
                             load_online_gambling()])

    OUT_MONTHLY.parent.mkdir(parents=True, exist_ok=True)
    # Written to a temp file, checked, then swapped in (see _write_csv_safely): if the online block
    # ever fails its look-ahead check, the previous factors_monthly.csv stays in place.
    n_online_dates = _write_csv_safely(full, OUT_MONTHLY, check=check_online_block)

    cat = finalize_catalog(CATALOG_ROWS, full)
    _write_csv_safely(cat, OUT_CATALOG)

    # ---- coverage report ----
    value_cols = [c for c in full.columns if c != "month" and not c.endswith("__public")]
    print(f"Wrote {OUT_MONTHLY} : {len(full)} months ({full['month'].iloc[0]}..{full['month'].iloc[-1]}), "
          f"{len(value_cols)} factor columns.")
    print(f"Wrote {OUT_CATALOG} : {len(cat)} factor rows.")
    n_online = sum(c.startswith("online_") for c in value_cols)
    print(f"Online-gambling block: {n_online} factors merged; {n_online_dates} public dates compared with "
          f"{ONLINE_CSV.name}: none earlier, every value identical.")
    print("\nCoverage (n_missing / n_months) for the 15 sparsest factors:")
    cov = cat[["factor", "first_month", "last_month", "n_missing"]].copy()
    cov["n_months"] = len(full)
    cov["pct_missing"] = (cov["n_missing"] / cov["n_months"] * 100).round(1)
    print(cov.sort_values("pct_missing", ascending=False).head(15).to_string(index=False))


if __name__ == "__main__":
    main()
