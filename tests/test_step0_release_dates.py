"""Tester checks for the release_dates job (src/step0e_release_dates.py).

Reads:  data/ngcb_release_dates.csv, data/release_calendar.csv,
        data/raw/ngcb/press/pdfs/<YYYY-MM>.pdf (cached NGCB press-release PDFs)
Writes: nothing.

The calendar columns are recomputed here independently with
pandas_market_calendars, and every release date is re-read from the PDF's
own text with pymupdf word extraction (a different method than the builder).
"""
import os
import re

import pandas as pd
import pandas_market_calendars as mcal
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NGCB_CSV = os.path.join(ROOT, "data", "ngcb_release_dates.csv")
CAL_CSV = os.path.join(ROOT, "data", "release_calendar.csv")
PDF_DIR = os.path.join(ROOT, "data", "raw", "ngcb", "press", "pdfs")

EXPECTED_MONTHS = [str(p) for p in pd.period_range("2015-01", "2026-08", freq="M")]

MONTH_NUM = {m: i + 1 for i, m in enumerate(
    "January February March April May June July August September October November December".split())}

# Spot values verified by the tester from the PDFs (and re-downloaded from
# gaming.nv.gov for 2017-05, 2020-03, 2024-10, 2024-11, 2026-08; 2024-10 also
# confirmed by Las Vegas Review-Journal coverage dated 2024-12-04).
SPOT_RELEASES = {
    "2015-01": "2015-02-27",
    "2016-12": "2017-01-31",
    "2017-05": "2017-06-29",
    "2020-03": "2020-04-29",
    "2020-07": "2020-08-26",
    "2024-10": "2024-12-04",
    "2024-11": "2025-01-09",
    "2024-12": "2025-01-30",
    "2026-01": "2026-02-27",  # owner anchor
    "2026-06": "2026-07-28",  # owner anchor
    "2026-08": "2026-09-30",
}


@pytest.fixture(scope="module")
def ngcb():
    return pd.read_csv(NGCB_CSV, dtype=str)


@pytest.fixture(scope="module")
def cal():
    return pd.read_csv(CAL_CSV, dtype=str)


@pytest.fixture(scope="module")
def sessions():
    nyse = mcal.get_calendar("NYSE")
    sched = nyse.schedule(start_date="2014-12-01", end_date="2027-03-31")
    return pd.DatetimeIndex(sched.index).normalize()


def roll_forward(day, sessions):
    """First NYSE session on or after `day`."""
    return sessions[sessions.searchsorted(pd.Timestamp(day))]


def test_files_exist():
    os.stat(NGCB_CSV)        # FileNotFoundError: skipped without the private files (tests/conftest.py)
    os.stat(CAL_CSV)


def test_ngcb_columns_and_coverage(ngcb):
    for c in ["data_month", "release_date", "release_time_note", "source", "flagged", "confidence"]:
        assert c in ngcb.columns
    assert list(ngcb["data_month"]) == EXPECTED_MONTHS
    assert ngcb["data_month"].is_unique
    assert ngcb["release_date"].notna().all()


def test_ngcb_sources_and_flags(ngcb):
    assert set(ngcb["flagged"]) <= {"0", "1"}
    assert set(ngcb["confidence"]) <= {"high", "medium", "low"}
    unflagged = ngcb[ngcb["flagged"] == "0"]
    # every non-fallback date needs a source
    assert unflagged["source"].fillna("").str.len().gt(0).all()
    assert ngcb["source"].is_unique


def test_release_lag_sane_no_lookahead(ngcb):
    month_end = pd.PeriodIndex(ngcb["data_month"], freq="M").to_timestamp(how="end").normalize()
    rel = pd.to_datetime(ngcb["release_date"])
    lag = (rel - month_end).dt.days
    # never released before the data month is over (would be look-ahead)
    assert (lag > 0).all()
    # observed range 24..40 days; anything outside 20..45 is suspicious
    assert lag.between(20, 45).all(), ngcb[~lag.between(20, 45)]
    # release dates are strictly increasing month to month
    assert rel.is_monotonic_increasing and rel.is_unique


@pytest.mark.parametrize("month,date", sorted(SPOT_RELEASES.items()))
def test_spot_release_dates(ngcb, month, date):
    row = ngcb[ngcb["data_month"] == month].iloc[0]
    assert row["release_date"] == date


def test_release_dates_match_pdf_text(ngcb):
    """Re-read each cached PDF with pymupdf words: release date and data-month label."""
    pymupdf = pytest.importorskip("pymupdf")
    from dateutil import parser as dparser
    missing = [m for m in ngcb["data_month"] if not os.path.exists(os.path.join(PDF_DIR, m + ".pdf"))]
    if len(missing) == len(ngcb):
        pytest.skip("raw PDF cache not present")
    assert not missing, missing
    bad = []
    for _, r in ngcb.iterrows():
        doc = pymupdf.open(os.path.join(PDF_DIR, r["data_month"] + ".pdf"))
        head = " ".join(w[4] for w in doc[0].get_text("words")[:120])
        m = re.search(r"Release[:\s]+([A-Z][a-z]+\.?\s+\d{1,2},?\s+\d{4})", head)
        pdf_date = dparser.parse(m.group(1).replace(".", "")).date().isoformat() if m else None
        labels = re.findall(r"\b(" + "|".join(MONTH_NUM) + r")\s+(\d{4})\b(?!\s*,)", head)
        pdf_month = f"{labels[0][1]}-{MONTH_NUM[labels[0][0]]:02d}" if labels else None
        if pdf_date != r["release_date"] or pdf_month != r["data_month"]:
            bad.append((r["data_month"], r["release_date"], pdf_date, pdf_month))
    assert not bad, bad


def test_calendar_columns_and_coverage(cal):
    for c in ["data_month", "opsnet_public", "tfmsc_live_public", "tfmsc_conservative_public",
              "ngcb_public", "ngcb_flagged"]:
        assert c in cal.columns
    assert list(cal["data_month"]) == EXPECTED_MONTHS
    assert cal.notna().all().all()


def test_calendar_recomputed(cal, ngcb, sessions):
    """Recompute every calendar column independently and compare."""
    rows = []
    for _, r in cal.iterrows():
        p = pd.Period(r["data_month"], freq="M")
        nxt = p + 1
        month_end = p.to_timestamp(how="end").normalize()
        exp_opsnet = roll_forward(pd.Timestamp(nxt.year, nxt.month, 20), sessions)
        exp_live = roll_forward(nxt.to_timestamp(how="start"), sessions)
        exp_cons = roll_forward(month_end + pd.Timedelta(days=31), sessions)
        raw = ngcb.loc[ngcb["data_month"] == r["data_month"], "release_date"].iloc[0]
        exp_ngcb = roll_forward(raw, sessions)
        got = (r["opsnet_public"], r["tfmsc_live_public"], r["tfmsc_conservative_public"], r["ngcb_public"])
        exp = tuple(d.strftime("%Y-%m-%d") for d in (exp_opsnet, exp_live, exp_cons, exp_ngcb))
        if got != exp:
            rows.append((r["data_month"], got, exp))
    assert not rows, rows[:10]


def test_calendar_dates_are_trading_days_and_after_month_end(cal, sessions):
    sess = set(sessions)
    for c in ["opsnet_public", "tfmsc_live_public", "tfmsc_conservative_public", "ngcb_public"]:
        d = pd.to_datetime(cal[c])
        assert d.isin(sess).all(), c
        month_end = pd.PeriodIndex(cal["data_month"], freq="M").to_timestamp(how="end").normalize()
        assert (d > month_end).all(), c


def test_calendar_matches_ngcb_file(cal, ngcb):
    m = cal.merge(ngcb, on="data_month")
    assert len(m) == len(EXPECTED_MONTHS)
    if "ngcb_release_date_raw" in cal.columns:
        assert (m["ngcb_release_date_raw"] == m["release_date"]).all()
    assert (m["ngcb_flagged"] == m["flagged"]).all()
    assert (pd.to_datetime(m["ngcb_public"]) >= pd.to_datetime(m["release_date"])).all()


def test_calendar_spot_values(cal):
    c = cal.set_index("data_month")
    # Jan 2015: Feb 20 2015 was a Friday trading day; Feb 2 first session; Jan31+31=Mar 3
    assert c.loc["2015-01", "opsnet_public"] == "2015-02-20"
    assert c.loc["2015-01", "tfmsc_live_public"] == "2015-02-02"
    assert c.loc["2015-01", "tfmsc_conservative_public"] == "2015-03-03"
    # Dec 2015 -> 2016-01-20 (Wed), first session 2016-01-04
    assert c.loc["2015-12", "opsnet_public"] == "2016-01-20"
    assert c.loc["2015-12", "tfmsc_live_public"] == "2016-01-04"
    # Jun 2026 anchor
    assert c.loc["2026-06", "ngcb_public"] == "2026-07-28"
