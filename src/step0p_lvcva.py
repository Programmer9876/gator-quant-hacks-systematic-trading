"""
step0p_lvcva.py

Builds the monthly LVCVA (Las Vegas Convention and Visitors Authority) tourism
factor table: visitor volume, convention attendance, occupancy, ADR, RevPAR,
room nights, airport passengers, and two gaming-revenue series that can be
cross-checked against the NGCB-based data other jobs build.

READS: data/ngcb_release_dates.csv -- only to clamp public_date (see NO LOOK-AHEAD
    below); not otherwise used. Everything else it scrapes and downloads itself.

WRITES:
    data/raw/factors/lvcva/*.xlsx, *.pdf   -- cached downloads (gitignored)
    data/raw/factors/lvcva/_source_urls.csv -- which URL each cached file came from
    data/factors/lvcva_monthly.csv          -- the deliverable

WHERE THE NUMBERS COME FROM
LVCVA's research site (https://www.lvcva.com/research/) publishes a page titled
"LVCVA Executive Summary of Southern Nevada Tourism Indicators". It links the
current month's PDF plus, for each calendar year, a "Year-to-Date/Year-End
Summary" Excel workbook with one tab per market (Las Vegas / Laughlin /
Mesquite). The "Las Vegas <year>" tab has a "Tourism Indicators" block (levels,
Jan-Dec + YTD) followed by a "Change from Previous Year" block (the same rows
as YoY fractions) -- so LVCVA computes the _yoy figures for us; we just rescale
them from fractions (0.052) to percent (5.2), matching the convention used by
the project's other monthly factor files (see strip_gaming_monthly.csv).

As of this run (see docs/SOURCES.md-style citations below), the live page only
exposes workbooks for 2019 onward. We checked the Wayback Machine
(web.archive.org CDX API) for older individual monthly "ES-<mon>-<year>.pdf"
files and for 2015-2018 Year-End/Year-to-Date workbooks: the CDX index lists a
handful of old filenames, but almost every one was only ever crawled as a
redirect/HTML error page, not as the real file (one exception: es-jan-2017.pdf,
a single real capture -- not enough to reconstruct 4 years of monthly detail).
So 2015-01..2018-12 are NOT in the monthly output below; see the "COVERAGE GAP"
note at the bottom of this file. LVCVA's own "Historical Visitation Statistics,
1970-2025" PDF gives ANNUAL (not monthly) totals back to 1970, which we use
only to cross-check 2019 and 2023 and to document the size of the gap.

NO LOOK-AHEAD
The task brief states LVCVA releases month t's data around the end of month
t+1; we found direct evidence for this in the PDF metadata of the August-2026
Executive Summary (creationDate 2026-09-30, the last business day of September
2026 -- i.e. month t+1). We do not have a confirmed release date for every
individual month (the Year-to-Date workbooks are revised in place over time,
so only the latest revision date survives, not each month's first-publish
date). We therefore use the rule from the brief -- the last US business day
of month t+1 -- as a base, for every row, and flag every row rule-based (True).

BUT: the LVCVA Executive Summary's "Gaming Revenue" rows are themselves NGCB
numbers (Nevada Gaming Control Board monthly gaming revenue report), so the
whole LVCVA row cannot be public before NGCB has released that month's
revenue -- found by joining against data/ngcb_release_dates.csv (confidence
"high", read from each release PDF's own "Release:" line). The brief's rule
alone gets this wrong twice in-sample: month 2024-10 rule-dates to
2024-11-29, five days before NGCB's actual 2024-12-04 release; 2024-11
rule-dates to 2024-12-31, nine days before NGCB's actual 2025-01-09 release.
It also ignores federal holidays (e.g. 2021-04 rule-dated to 2021-05-31,
which is Memorial Day, not a business day). So public_date is instead:
    max(last US business day of month t+1, NGCB release_date for month t)
    + at least one more US business day (skipping weekends AND federal
      holidays, via pandas' USFederalHolidayCalendar) for a safety buffer,
      since even on the 25/92 in-sample months where the two base dates
      land on the same day there is otherwise no buffer at all.
A month with no matching row in data/ngcb_release_dates.csv (future months
the NGCB job hasn't reached yet) falls back to the brief's rule alone, still
plus the one-business-day buffer.

UNITS
occupancy columns are percent (0-100, not 0-1). adr/revpar are dollars/night.
gaming-revenue columns are dollars (LVCVA reports whole dollars here, NOT the
thousands convention NGCB-sourced files in this repo use -- divide by 1000
before comparing to strip_gaming_monthly.csv). *_yoy columns are percent
(12-month % change), same convention as the rest of the repo.
hotel_occupancy / motel_occupancy are requested columns LVCVA does not publish
in this report (it publishes Total/Weekend/Midweek occupancy instead); they
are included as all-NaN for schema completeness and documented here.

SOURCES (publisher | title | URL | accessed | licence/terms)
- LVCVA Research Center | "LVCVA Executive Summary of Southern Nevada Tourism
  Indicators" (index page, links current PDF + per-year Excel workbooks) |
  https://www.lvcva.com/research/reports/post/lvcva-executive-summary-of-southern-nevada-tourism-indicators/
  | accessed 2026-10-03 | publicly downloadable LVCVA research data, no login,
  no explicit reuse licence posted on-site -- used here for research only.
- LVCVA Research Center | per-year "Year-to-Date/Year-End Summary" workbooks
  (2019-2026), hosted at assets.simpleviewcms.com/.../Year_*_Summary_for_<year>*.xlsx
  (exact URLs saved to data/raw/factors/lvcva/_source_urls.csv each run) |
  accessed 2026-10-03 | same terms as above.
- LVCVA Research Center | "Las Vegas Historical Visitation Statistics, 1970-2025"
  (annual-only, used for cross-check) |
  https://www.lvcva.com/research/reports/post/historical-visitation-statistics-1970-2025/
  | accessed 2026-10-03 | same terms as above.
- Internet Archive Wayback Machine CDX API | https://web.archive.org/cdx/search/cdx
  | accessed 2026-10-03 | used only to confirm no usable 2015-2018 monthly
  captures exist; no data from it is in the output CSV.
"""

import datetime as dt
import io
import os
import re
from pathlib import Path

import pandas as pd
import requests
import pymupdf
from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay

from src.config import DATA, ROOT

RAW = DATA / "raw" / "factors" / "lvcva"
RAW.mkdir(parents=True, exist_ok=True)
OUT_CSV = DATA / "factors" / "lvcva_monthly.csv"
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
NGCB_RELEASE_CSV = DATA / "ngcb_release_dates.csv"  # read-only; owned by the release_dates job

# Weekends + federal holidays excluded (fixes the old rule's Memorial-Day bug: a plain
# "last weekday of the month" could land ON a federal holiday, e.g. 2021-05-31).
US_BDAY = CustomBusinessDay(calendar=USFederalHolidayCalendar())

INDEX_PAGE = "https://www.lvcva.com/research/reports/post/lvcva-executive-summary-of-southern-nevada-tourism-indicators/"
HISTORICAL_PAGE = "https://www.lvcva.com/research/reports/post/historical-visitation-statistics-1970-2025/"
UA = {"User-Agent": "Mozilla/5.0 (research script; contact: see project README)"}

# LVCVA row label -> our column name (levels block; same labels reused for the
# "Change from Previous Year" block, suffixed _yoy below).
ROW_MAP = {
    "Visitor Volume": "visitor_volume",
    "Convention Attendance": "convention_attendance",
    "Available Room Inventory": "room_inventory",
    "Total Occupancy": "total_occupancy",
    "Weekend Occupancy": "weekend_occupancy",
    "Midweek Occupancy": "midweek_occupancy",
    "Average Daily Room Rate (ADR)": "adr",
    "Revenue Per Available Room (RevPAR)": "revpar",
    "Total Room Nights Occupied": "room_nights_occupied",
    "Total En/Deplaned Passengers": "las_passengers",
    "Gaming Revenue: Clark County": "clark_county_gaming_revenue",
    "Gaming Revenue: Las Vegas Strip": "strip_gaming_revenue",
}
PCT_COLS = {"total_occupancy", "weekend_occupancy", "midweek_occupancy"}  # stored as 0-1 fractions in the sheet -> *100


def norm_label(s: str) -> str:
    """Collapse the sheet's inconsistent spacing/colons so labels match ROW_MAP."""
    return re.sub(r"\s+", " ", str(s).replace(" : ", ": ")).strip()


def discover_workbook_urls() -> dict:
    """Scrape the LVCVA index page for every per-year Year-to-Date/Year-End Excel URL."""
    html = requests.get(INDEX_PAGE, headers=UA, timeout=30).text
    urls = re.findall(r'https://assets\.simpleviewcms\.com/\S+?\.xlsx', html)
    by_year = {}
    for u in urls:
        m = re.search(r"Year_(?:to_Date|End)_Summary_for_(\d{4})", u)
        if m:
            by_year.setdefault(int(m.group(1)), u.rstrip('"'))
    return dict(sorted(by_year.items()))


def download(url: str, dest: Path) -> Path:
    if not dest.exists():
        r = requests.get(url, headers=UA, timeout=60)
        r.raise_for_status()
        dest.write_bytes(r.content)
    return dest


def parse_workbook(path, year: int) -> pd.DataFrame:
    """Pull the 'Las Vegas <year>' tab's monthly levels + YoY blocks into a tidy frame."""
    import openpyxl

    wb = openpyxl.load_workbook(path, data_only=True)
    sheet = next(s for s in wb.sheetnames if s.strip() == f"Las Vegas {year}")
    ws = wb[sheet]
    rows = list(ws.iter_rows(values_only=True))

    # Find the two header rows ("Tourism Indicators" = levels, "Change from
    # Previous Year" = YoY%). Month columns are every-other starting at index 1
    # (index 0 is the row label; odd columns hold revision flags like 'r'/'e').
    header_idx = {r[0]: i for i, r in enumerate(rows) if r and r[0] in ("Tourism Indicators", "Change from Previous Year")}
    month_cols = [c for c in range(1, 25, 2)]  # Jan..Dec levels columns

    out = {}
    for block_label, suffix, scale_pct in (("Tourism Indicators", "", False), ("Change from Previous Year", "_yoy", True)):
        start = header_idx[block_label] + 1
        for r in rows[start:]:
            if not r or r[0] is None or r[0] == "Change from Previous Year":
                if r and r[0] == "Change from Previous Year":
                    break
                continue
            label = norm_label(r[0])
            col = ROW_MAP.get(label)
            if col is None:
                continue
            for mi, c in enumerate(month_cols):
                v = r[c] if c < len(r) else None
                if v in (None, "", "N/A"):
                    continue
                if not suffix and col in PCT_COLS:
                    v = v * 100.0  # levels: occupancy stored as a 0-1 fraction -> percent
                if suffix and col not in PCT_COLS:
                    v = v * 100.0  # YoY: most rows are a 0-1 fraction -> percent change
                # NOTE: the sheet's "Change from Previous Year" rows for the occupancy
                # columns (PCT_COLS) are already percentage-POINT differences (e.g. 19.8,
                # not 0.198) -- confirmed against the raw workbook, so they are left as-is.
                out.setdefault(f"{col}{suffix}", {})[mi + 1] = v

    months = [f"{year}-{m:02d}" for m in range(1, 13)]
    df = pd.DataFrame({col: [vals.get(m) for m in range(1, 13)] for col, vals in out.items()}, index=months)
    return df


def load_year(year: int, url: str, dest: Path, saved_from) -> tuple:
    """(one year's table, the URL its workbook came from). The saved workbook (from the URL saved_from)
    is reused only once it holds December and while the page still links the same URL: an unfinished
    year gets a new month every month, and a Year-End edition replaces the Year-to-Date one.
    If there is no better file today, the saved one is used and a line says so."""
    saved = parse_workbook(dest, year) if dest.exists() else None
    if saved is not None and url == saved_from and saved.iloc[-1].notna().all():
        return saved, url
    try:
        r = requests.get(url, headers=UA, timeout=60)
        r.raise_for_status()
        new = parse_workbook(io.BytesIO(r.content), year)
        if saved is not None and len(new.dropna(how="all")) < len(saved.dropna(how="all")):
            raise ValueError("it holds fewer months than the saved file")
    except Exception as e:
        if saved is None:
            raise
        print(f"  ({year}: no new workbook: {e}. Using the saved one, the newest months may be missing)")
        return saved, saved_from
    dest.write_bytes(r.content)
    return new, url


def load_ngcb_release_dates() -> pd.Series:
    """data_month ('YYYY-MM') -> NGCB gaming-revenue release_date (Timestamp).

    Read-only: data/ngcb_release_dates.csv is owned and written by the release_dates job.
    """
    ngcb = pd.read_csv(NGCB_RELEASE_CSV, dtype={"data_month": str})
    return pd.Series(pd.to_datetime(ngcb["release_date"]).values, index=ngcb["data_month"])


def release_date_rule(month: str, ngcb_release: pd.Series) -> str:
    """public_date for data month `month`.

    = max(last US business day of month t+1, NGCB's release_date for this month)
      + at least one more US business day, skipping weekends and federal holidays.

    See the NO LOOK-AHEAD note in the module docstring for why the NGCB clamp and the
    holiday-aware business-day calendar are both needed.
    """
    period = pd.Period(month, freq="M") + 1
    rule_date = US_BDAY.rollback(period.end_time.normalize())  # last US business day of t+1

    ngcb_date = ngcb_release.get(month)
    base = rule_date if pd.isna(ngcb_date) else max(rule_date, ngcb_date)

    public_date = base + US_BDAY  # >= 1 US business day after base (weekends/holidays skipped)
    return public_date.date().isoformat()


def atomic_to_csv(df: pd.DataFrame, dest: Path, **kw) -> None:
    """Write dest.csv via a same-directory temp file + os.replace (atomic on Windows and
    POSIX), so a concurrently-running reader (e.g. step0u_factor_library.py) never sees a
    half-written file -- it either reads the old complete file or the new complete one."""
    tmp = dest.with_name(dest.name + f".tmp{os.getpid()}")
    df.to_csv(tmp, **kw)
    os.replace(tmp, dest)


def validate(df: pd.DataFrame) -> None:
    """Print the checks the task asked for (annual visitor volume, occupancy range, coverage)."""
    ann = df["visitor_volume"].groupby(df.index.str[:4]).sum()
    print("Annual visitor_volume from monthly sum: 2019 = {:,.0f} (target ~42.5M); 2023 = {:,.0f} (target ~40.8M)"
          .format(ann.get("2019", float("nan")), ann.get("2023", float("nan"))))
    occ_cols = ["total_occupancy", "weekend_occupancy", "midweek_occupancy"]
    occ = df[occ_cols].stack()
    print(f"Occupancy range check ({occ_cols}): min={occ.min():.1f}, max={occ.max():.1f} (expect 0-100)")
    print(f"Month coverage: {df.index.min()} .. {df.index.max()}  ({len(df)} months)")

    # Cross-check 2019 & 2023 against LVCVA's independent annual-only "Historical" PDF.
    try:
        pdf_path = RAW / "Historical_1970_2025.pdf"
        txt = pymupdf.open(pdf_path)[0].get_text().split("\n")
        for i, line in enumerate(txt):
            if line.strip() in ("2019", "2023"):
                print(f"  Historical-PDF cross-check {line.strip()}: visitor volume = {txt[i + 1]}")
    except Exception as e:
        print(f"  (historical PDF cross-check skipped: {e})")


def main():
    # 1) discover + download each year's workbook, logging the URL we used
    by_year = discover_workbook_urls()
    log_csv = RAW / "_source_urls.csv"
    saved_from = dict(pd.read_csv(log_csv)[["file", "url"]].to_numpy()) if log_csv.exists() else {}
    log_rows = []
    frames = []
    for year, url in by_year.items():
        dest = RAW / f"YTD_{year}.xlsx"
        frame, url = load_year(year, url, dest, saved_from.get(dest.name))
        log_rows.append({"year": year, "url": url, "file": dest.name})
        frames.append(frame)

    # 2) also grab the annual-only Historical PDF, for the validation cross-check only
    hist_html = requests.get(HISTORICAL_PAGE, headers=UA, timeout=30).text
    hist_url = re.search(r'https?://res\.cloudinary\.com/\S+?\.pdf', hist_html)
    if hist_url:
        download(hist_url.group(0), RAW / "Historical_1970_2025.pdf")
        log_rows.append({"year": "annual-1970-2025", "url": hist_url.group(0), "file": "Historical_1970_2025.pdf"})
    atomic_to_csv(pd.DataFrame(log_rows), log_csv, index=False)

    df = pd.concat(frames).sort_index()
    df = df.dropna(how="all")  # months in a year's workbook that haven't happened yet (e.g. Sep-Dec 2026)

    # schema completeness: two requested columns LVCVA doesn't publish in this report
    df["hotel_occupancy"] = pd.NA
    df["motel_occupancy"] = pd.NA

    df.insert(0, "month", df.index)
    ngcb_release = load_ngcb_release_dates()
    df["public_date"] = df["month"].map(lambda m: release_date_rule(m, ngcb_release))
    df["public_date_is_rule_based"] = True  # see NO LOOK-AHEAD note above -- true for every row

    atomic_to_csv(df, OUT_CSV, index=False)
    print(f"Wrote {OUT_CSV} ({len(df)} rows, {df['month'].min()}..{df['month'].max()})")
    print("COVERAGE GAP: 2015-01..2018-12 not included -- see module docstring (no usable public source found).")
    validate(df)


if __name__ == "__main__":
    main()
