"""
step0e_release_dates.py

Builds the information-release calendar used everywhere else in this project to avoid
look-ahead: for every month of data (the "data month"), what date did that month's
numbers actually become public?

Reads (downloads once, then re-uses the cached copies):
  - https://www.gaming.nv.gov/about-us/abbreviated-revenue-release-arr/
      -> saved to data/raw/ngcb/press/arr_archive_list.html
      This single page lists every NGCB "Abbreviated Revenue Release" (the monthly
      gaming-win press release) back to 1998, organized in one table per calendar
      year, each row showing which month the release came out in and a link to that
      release's PDF.
  - https://www.gaming.nv.gov/about-us/press-releases-public-statements/
      -> saved to data/raw/ngcb/press/press_releases_list.html
      Only used as a human-readable cross-check for the most recent ~3 years (it is
      not scraped for dates; the ARR archive page above already covers every month
      we need and is easier to parse).
  - every individual release PDF named in the ARR archive table
      -> cached under data/raw/ngcb/press/pdfs/<data_month>.pdf
      Every one of these PDFs prints its own release date on the first page, e.g.:
          "Release:    February 27, 2015"
          "January 2015"
      so the release date and the data month it covers are both read straight off
      the document instead of guessed from the filename.
  - data/strip_gaming_monthly.csv (step0d), only for a check: its Strip total win
      must be the one printed in that month's first press release (NGCB replaces
      report files later without notice, e.g. 2017-09).

The script stops with an error, before it writes a date, when a month has no
confirmed release date.

Writes:
  - data/ngcb_release_dates.csv   one row per NGCB data month 2015-01..2026-08
  - data/release_calendar.csv     one row per data month with the no-look-ahead
                                   public date (rolled to an NYSE trading day) for
                                   each of OPSNET, TFMSC (both Sleeve-B timing
                                   assumptions) and NGCB

Run from the project root:   python -m src.step0e_release_dates
"""

import re
import time

import pandas as pd
import requests
from lxml import html as lxml_html
import pymupdf as fitz
import pandas_market_calendars as mcal

from src.config import *

BASE_URL = "https://www.gaming.nv.gov"
ARR_ARCHIVE_URL = BASE_URL + "/about-us/abbreviated-revenue-release-arr/"
PRESS_LIST_URL = BASE_URL + "/about-us/press-releases-public-statements/"

PRESS_DIR = RAW_NGCB / "press"
PDF_DIR = PRESS_DIR / "pdfs"
PRESS_DIR.mkdir(parents=True, exist_ok=True)
PDF_DIR.mkdir(parents=True, exist_ok=True)

ARR_ARCHIVE_HTML = PRESS_DIR / "arr_archive_list.html"
PRESS_LIST_HTML = PRESS_DIR / "press_releases_list.html"

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                          "(research script, casino-jets backtest project)"}

FIRST_DATA_MONTH = "2015-01"
LAST_DATA_MONTH = "2026-08"

# Filled in by hand (WebSearch / news) for any data month the automated scrape below
# could not resolve to a press-release PDF. Every entry here needs a real source.
# (Left empty: the ARR archive page covers every month in our 2015-01..2026-08 range,
# so this dict is a safety net, not something this run actually needed. See the
# validation printout for confirmation that zero months fell back to it or to the
# last-resort rule.)
MANUAL_OVERRIDES = {
    # "2015-03": {"release_date": "2015-04-30", "source": "https://...",
    #             "confidence": "medium", "note": "..."},
}


def fetch_if_missing(url, local_path, timeout=30, refresh=False):
    """Download url -> local_path, but only if we don't already have a cached copy
    (refresh=True: replace the cached copy)."""
    if not refresh and local_path.exists() and local_path.stat().st_size > 0:
        return
    resp = requests.get(url, headers=HEADERS, timeout=timeout)
    resp.raise_for_status()
    local_path.write_bytes(resp.content)


def build_release_url_map():
    """
    Parse the ARR archive page into a dict {data_month "YYYY-MM": absolute PDF url}.

    Each row's first column is the month the release CAME OUT (e.g. "Feb 2015") and
    the link in the second column is the PDF for the PRIOR month's data (here, the
    January 2015 release) -- so data_month = released_month - 1.

    The third column repeats the release month as a bare month abbreviation (no
    year), e.g. "Feb". It should always name the same month as the first column.
    Two kinds of mismatch show up in practice, and we use the third column to fix
    both (printing a note each time so the correction is visible):
      1. Pre-2014 tables (2011, 2012, 2013, ...) consistently label column 1 one
         month LATER than the real release month -- e.g. a row says "Released
         Jan 2012" and links the November-2011 ARR, with column 3 correctly
         saying "Dec". (Outside the 2015-2026 range we need, but handled anyway.)
      2. A one-off NGCB data-entry slip: the "2024 Abbreviated Revenue Release"
         table's first row says "Released Jan 2025" (should be "Dec 2024") for
         the same reason -- column 3 says "Dec" and the linked PDF is the
         November-2024 ARR.
    Both cases are really the same mechanics: column 1 is one month ahead of the
    truth. So if column 3 doesn't match column 1's month, but DOES match
    (column 1's month - 1), we shift column 1 back a month -- computed with
    Period arithmetic so the year rolls over correctly (Jan 2012 - 1 = Dec 2011).
    """
    tree = lxml_html.parse(str(ARR_ARCHIVE_HTML))
    url_map = {}
    for table in tree.xpath("//table"):
        captions = table.xpath(".//caption/text()")
        if not captions or "Abbreviated Revenue Release" not in captions[0]:
            continue
        for row in table.xpath(".//tbody/tr"):
            cells = row.xpath("./td")
            if len(cells) < 2:
                continue
            released_text = cells[0].text_content().strip()
            links = cells[1].xpath(".//a")
            if not links or not links[0].get("href"):
                continue
            href = links[0].get("href")
            try:
                released_month = pd.Period(pd.to_datetime(released_text), freq="M")
            except (ValueError, TypeError):
                continue  # a non-date row (shouldn't happen, but skip rather than crash)

            if len(cells) >= 3:
                check_text = cells[2].text_content().strip()[:3].lower()
                shifted = released_month - 1
                if check_text and check_text != released_month.strftime("%b").lower():
                    if check_text == shifted.strftime("%b").lower():
                        print(f"  [correcting a site error] row said 'Released {released_text}' "
                              f"but column 3 ('{cells[2].text_content().strip()}') shows this is "
                              f"really the {shifted} release -- using that")
                        released_month = shifted
                    else:
                        print(f"  [unresolved mismatch -- check by hand] 'Released {released_text}' "
                              f"vs column 3 ('{cells[2].text_content().strip()}')")

            data_month = released_month - 1
            url = href if href.startswith("http") else BASE_URL + href
            url_map[str(data_month)] = url
    return url_map


def extract_release_date(pdf_path):
    """
    Read the first page of an ARR press-release PDF and pull out the two facts it
    prints near the top: the release date ("Release:   <Month Day, Year>") and the
    data month the release covers (the first "<Month Year>" on the page, just above
    "Nevada Gaming Revenues and Collections"). Returns (release_date, data_month_text);
    data_month_text is None if the page names no month, both are None if the
    "Release:" line isn't found.
    """
    doc = fitz.open(pdf_path)
    text = doc[0].get_text()
    doc.close()
    m = re.search(r"Release:\s*\n?\s*([A-Za-z]+\.?\s+\d{1,2},\s*\d{4})", text)
    if not m:
        return None, None
    release_date = pd.to_datetime(m.group(1)).date()
    m2 = re.search(r"\b((?:January|February|March|April|May|June|July|August|September|October|November|December)"
                   r"\s+\d{4})\b(?!\s*,)", text)
    data_month_text = " ".join(m2.group(1).split()) if m2 else None
    return release_date, data_month_text


def roll_forward(date, nyse_days):
    """Smallest NYSE trading day >= date (nyse_days must be a sorted DatetimeIndex)."""
    ts = pd.Timestamp(date)
    idx = nyse_days.searchsorted(ts)
    return nyse_days[idx].date()


def build_ngcb_release_dates(url_map, nyse_days):
    """Scrape/read one release date per data month -> DataFrame, and save the CSV."""
    data_months = pd.period_range(FIRST_DATA_MONTH, LAST_DATA_MONTH, freq="M")
    rows = []
    for period in data_months:
        data_month_str = str(period)
        url = url_map.get(data_month_str)
        release_date, source, confidence, flagged, note = None, "", "", 0, ""

        if url is not None:
            pdf_path = PDF_DIR / f"{data_month_str}.pdf"
            try:
                fetch_if_missing(url, pdf_path)
                time.sleep(0.15)  # be polite to the server
                release_date, month_in_pdf = extract_release_date(pdf_path)
                expected_label = period.strftime("%B %Y")
                if release_date is not None and month_in_pdf != expected_label:
                    # another month's press release (or no month on the page): its date says nothing about this month
                    release_date = None
                    note = (f"the PDF is the '{month_in_pdf or 'unknown month'}' release, not '{expected_label}' -- "
                            f"check the link and delete {pdf_path}")
                elif release_date is not None:
                    source, confidence, flagged = url, "high", 0
                    note = "exact date from the PDF's own 'Release:' line " \
                           "(time of day not stated in the document)"
            except requests.RequestException as e:
                note = f"download failed ({e})"

        if data_month_str in MANUAL_OVERRIDES:
            o = MANUAL_OVERRIDES[data_month_str]
            release_date = pd.to_datetime(o["release_date"]).date()
            source, confidence, flagged = o["source"], o["confidence"], 0
            note = o.get("note", "manual lookup (WebSearch)")

        if release_date is None:
            # fallback: last NYSE trading day of month t+1
            t1 = period + 1
            in_month = nyse_days[(nyse_days.year == t1.year) & (nyse_days.month == t1.month)]
            release_date = in_month[-1].date()
            source = "fallback: last NYSE trading day of month t+1 (no press release found)"
            confidence, flagged = "low", 1
            note = note or "no ARR press release located for this month"

        rows.append({
            "data_month": data_month_str,
            "release_date": release_date,
            "release_time_note": note,
            "source": source,
            "flagged": flagged,
            "confidence": confidence,
        })

    out = pd.DataFrame(rows)
    # The fallback date can be days before the real release and no later step looks at the flag, so never write it.
    unconfirmed = out[out["flagged"] == 1]
    if len(unconfirmed):
        raise RuntimeError("no confirmed NGCB release date for "
                           + "; ".join(f"{r.data_month} ({r.release_time_note})" for r in unconfirmed.itertuples())
                           + ". Nothing was written: enter the real date in MANUAL_OVERRIDES")
    out.to_csv(DATA / "ngcb_release_dates.csv", index=False)
    return out


def build_release_calendar(ngcb_dates, nyse_days):
    """Combine OPSNET / TFMSC (two versions) / NGCB public dates -> release_calendar.csv."""
    data_months = pd.period_range(FIRST_DATA_MONTH, LAST_DATA_MONTH, freq="M")
    rows = []
    for period in data_months:
        t1 = period + 1

        # OPSNET: 20th of month t+1, rolled forward to the next NYSE trading day
        opsnet_target = pd.Timestamp(year=t1.year, month=t1.month, day=20)
        opsnet_public = roll_forward(opsnet_target, nyse_days)

        # TFMSC Sleeve-B(i): first NYSE trading day of month t+1 (assumes live
        # ADS-B tracking matches the TFMSC count -- an assumption, per HANDOFF.md)
        first_of_t1 = nyse_days[(nyse_days.year == t1.year) & (nyse_days.month == t1.month)][0]
        tfmsc_live_public = first_of_t1.date()

        # TFMSC Sleeve-B(ii), conservative: month-end of t + 31 calendar days,
        # rolled forward to the next NYSE trading day
        month_end_t = period.to_timestamp(how="end").normalize()
        tfmsc_conservative_public = roll_forward(month_end_t + pd.Timedelta(days=31), nyse_days)

        ngcb_row = ngcb_dates.loc[ngcb_dates["data_month"] == str(period)].iloc[0]
        ngcb_raw = pd.to_datetime(ngcb_row["release_date"]).date()
        ngcb_public = roll_forward(ngcb_raw, nyse_days)

        rows.append({
            "data_month": str(period),
            "opsnet_public": opsnet_public,
            "tfmsc_live_public": tfmsc_live_public,
            "tfmsc_conservative_public": tfmsc_conservative_public,
            "ngcb_release_date_raw": ngcb_raw,
            "ngcb_public": ngcb_public,
            "ngcb_flagged": int(ngcb_row["flagged"]),
        })

    cal = pd.DataFrame(rows)
    cal.to_csv(DATA / "release_calendar.csv", index=False)
    return cal


def check_strip_totals(ngcb_dates):
    """Compare the Strip total win of data/strip_gaming_monthly.csv (step0d) with the "LV Strip" figure of each
    month's own press release, the first number the public saw. NGCB rounds to $1k. Raises ValueError when a month
    differs: then the report on the NGCB site is a later, corrected one."""
    strip_csv = DATA / "strip_gaming_monthly.csv"
    if not strip_csv.exists():
        print("Strip totals not compared with the press releases: run step0d_strip_gaming first")
        return
    strip = pd.read_csv(strip_csv).set_index("month")["strip_total_win"].dropna()
    n_equal, differ, no_figure = 0, [], []
    for month in [m for m in ngcb_dates["data_month"] if m in strip.index]:
        text, pdf_path = "", PDF_DIR / f"{month}.pdf"
        # for a month in MANUAL_OVERRIDES the link can lead to another month's press release: leave that one out
        if pdf_path.exists() and extract_release_date(pdf_path)[1] == pd.Period(month).strftime("%B %Y"):
            doc = fitz.open(pdf_path)
            text = doc[0].get_text()
            doc.close()
        m = re.search(r"LV Strip\s*\n\s*([\d,]+)\s*\n", text)
        if not m:
            no_figure.append(month)
            continue
        first = int(m.group(1).replace(",", "")) / 1000.0      # dollars -> $ thousands
        if abs(strip[month] - first) > 1.0:
            differ.append(f"{month}: report {strip[month]:,.0f}, press release {first:,.3f}")
        else:
            n_equal += 1
    print(f"Strip total win vs the first press release: {n_equal} months equal, {len(differ)} different, "
          f"not compared (no press release of that month with this figure): {no_figure or 'none'}")
    if differ:
        raise ValueError(f"re-issued NGCB report(s), $ thousands: {'; '.join(differ)}. Enter the press-release figure in "
                         "FIRST_PUBLISHED_STRIP_TOTAL_WIN of step0d_strip_gaming.py and check that month's Baccarat "
                         "numbers by hand (Sleeve C trades on them)")


def run_validation(ngcb_dates):
    """Print the checks the owner asked for. Pure reporting -- no files written here."""
    print("\n--- VALIDATION ---")
    n = len(ngcb_dates)
    n_flagged = int(ngcb_dates["flagged"].sum())
    print(f"data months: {n}  |  found via press release: {n - n_flagged}  "
          f"|  flagged (fallback used): {n_flagged}")
    print("confidence counts:")
    print(ngcb_dates["confidence"].value_counts().to_string())

    dm = pd.PeriodIndex(ngcb_dates["data_month"], freq="M")
    rel = pd.to_datetime(ngcb_dates["release_date"])
    month_end_t = dm.to_timestamp(how="end").normalize()
    lag_days = (rel - month_end_t).dt.days

    print("\nrelease day-of-month distribution:")
    print(rel.dt.day.describe().to_string())
    print("\nlag (release date minus month-t end, calendar days) distribution:")
    print(lag_days.describe().to_string())

    t1 = (dm + 1)
    too_early = rel.dt.date < pd.to_datetime([f"{p.year}-{p.month:02d}-15" for p in t1]).date
    t2 = (dm + 2)
    too_late = rel.dt.date > pd.to_datetime([f"{p.year}-{p.month:02d}-05" for p in t2]).date
    suspicious = ngcb_dates[too_early | too_late]
    print(f"\nreleases before the 15th of t+1 or after the 5th of t+2 "
          f"(suspicious, recheck): {len(suspicious)}")
    if len(suspicious):
        print(suspicious[["data_month", "release_date", "confidence", "source"]].to_string(index=False))

    print("\nowner anchor check:")
    for data_month, expected in [("2026-01", "2026-02-27"), ("2026-06", "2026-07-28")]:
        got = ngcb_dates.loc[ngcb_dates["data_month"] == data_month, "release_date"].iloc[0]
        status = "OK" if str(got) == expected else "MISMATCH"
        print(f"  {data_month} data -> release {got}  (owner said {expected})  [{status}]")


def main():
    print("Step 0e: building the NGCB release-date calendar (no-look-ahead timing) ...")

    fetch_if_missing(ARR_ARCHIVE_URL, ARR_ARCHIVE_HTML)
    fetch_if_missing(PRESS_LIST_URL, PRESS_LIST_HTML)

    url_map = build_release_url_map()
    wanted = set(pd.period_range(FIRST_DATA_MONTH, LAST_DATA_MONTH, freq="M").astype(str))
    if wanted - set(url_map) - set(MANUAL_OVERRIDES):
        # the saved archive page is older than the newest release we need
        fetch_if_missing(ARR_ARCHIVE_URL, ARR_ARCHIVE_HTML, refresh=True)
        url_map = build_release_url_map()
    print(f"parsed {len(url_map)} press-release rows from the ARR archive page")

    nyse = mcal.get_calendar("NYSE")
    nyse_days = nyse.schedule(start_date="2014-01-01", end_date="2027-06-30").index

    ngcb_dates = build_ngcb_release_dates(url_map, nyse_days)
    print(f"wrote {DATA / 'ngcb_release_dates.csv'}  ({len(ngcb_dates)} rows)")

    cal = build_release_calendar(ngcb_dates, nyse_days)
    print(f"wrote {DATA / 'release_calendar.csv'}  ({len(cal)} rows)")

    run_validation(ngcb_dates)
    check_strip_totals(ngcb_dates)


if __name__ == "__main__":
    main()
