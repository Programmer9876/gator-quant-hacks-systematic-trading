"""
step0d_strip_gaming.py

Builds the monthly Las Vegas STRIP gaming data set from the Nevada Gaming Control
Board (NGCB) "Gaming Revenue Information" (GRI) monthly PDF reports.

READS:  nothing on disk to start -- it downloads everything itself:
    - the NGCB GRI index page (lists a link to every month's PDF report)
    - https://www.gaming.nv.gov/about-us/gaming-revenue-information-gri/
    - each month's PDF report (cached to data/raw/ngcb/reports/YYYY-MM.pdf)

WRITES:
    - data/raw/ngcb/reports/YYYY-MM.pdf   (one cached PDF per month, gitignored)
    - data/raw/ngcb/reports/_source_urls.csv  (which URL each cached PDF came from)
    - data/strip_gaming_monthly.csv       (the final monthly table -- the deliverable)

WHAT'S IN THE PDF (Las Vegas Strip "All Nonrestricted Locations" summary page):
Each report has a page titled "Clark County Las Vegas Strip Area - All Nonrestricted
Locations / Summary" with a "Current Month" column block for: Baccarat, Mini-Baccarat,
a table-games "Total" row (win $ and win-percent = hold), a slot-machines "Total" row,
and a "Total Gaming" win row (all games + slots). We only ever use the "Current Month"
numbers for the report's own month (never the 3-month or 12-month blocks, and the
report's own %-change column is ignored -- we compute our own _yoy from the win levels
we pull out month by month, so it doesn't depend on any single report's % math).

Two report layouts exist over 2015-2026:
    OLD layout (reports through April 2018): a fixed-width ASCII table, one physical
        text line per game, columns separated by '|'.
    NEW layout (reports from May 2018 on): one PDF text line per table *cell*, in
        reading order (label line, then its numbers each on their own line).
A handful of reports (so far: July 2025) have their page header/section-header text
rasterized as an image, so the header string can't be found by searching page text.
For those we fall back to the known fixed position of this page (it is always the
page printed as "Page 12 of 45" in the footer -> physical index 14 in every report
checked across 2015-2026) and infer OLD vs NEW from whether the page text still has
'|' table-drawing characters.

Definitions (dollars in thousands, hold/handle as FRACTIONS not percent):
    bacc_win    = Baccarat win + Mini-Baccarat win (combined, per the project spec)
    bacc_hold   = bacc_win / bacc_handle
    bacc_handle = (Baccarat win / Baccarat win-percent) + (Mini-Bacc win / Mini-Bacc win-percent)
    slot_win    = "Total" (Slot Machines) win
    slot_hold   = "Total" (Slot Machines) win-percent / 100
    slot_handle = slot_win / slot_hold
    table_win   = "Total" (Table, Counter and Card Games) win
    table_hold  = "Total" (Table, Counter and Card Games) win-percent / 100
    table_drop  = table_win / table_hold               (NOTE: this is NOT pure table-games
                  handle -- the "Total" (Table, Counter and Card Games) row includes the
                  "Race Book (1)" and "Sports Pool (2)" rows, so table_win/table_drop also
                  carries race and sports wagering handle. See race_handle/sports_handle
                  and nonbacc_table_handle_ex_sports below.)
    race_win, race_hold   = "Race Book (1)" win and win-percent/100; race_handle = race_win/race_hold
    sports_win, sports_hold = "Sports Pool (2)" win and win-percent/100; sports_handle = sports_win/sports_hold
    nonbacc_table_handle = table_drop - bacc_handle    (kept for backward compatibility --
                  STILL INCLUDES race_handle + sports_handle; sports wagering is seasonal
                  (football) and jumped when mobile sports betting arrived in 2021-22, so
                  this column's _yoy moves with sports betting as well as table play)
    nonbacc_table_handle_ex_sports = table_drop - bacc_handle - race_handle - sports_handle
                  (the actual non-baccarat TABLE-games handle, with race book and sports
                  pool removed -- prefer this one for anything meant to track table play)
    strip_total_win = "Total Gaming" win (all games + slots, current month)
    *_yoy = 12-month-ago percent change, computed from the levels we parsed
            (value_t / value_(t-12) - 1) * 100 -- NOT the report's own %Chg column.

Run from the project root:  python -m src.step0d_strip_gaming
"""
import os
import re
import time
import datetime as dt

import pandas as pd
import requests
import pymupdf as fitz

from src.config import RAW_NGCB, DATA


def _atomic_write_bytes(dest, data):
    """Write bytes to dest without other processes ever seeing a partial file:
    write to a temp file in the same directory, then os.replace (atomic on the
    same filesystem) over the final path. Other jobs may be reading dest."""
    tmp = dest.with_name(dest.name + f".tmp{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, dest)


def _atomic_to_csv(df, dest):
    """Same atomicity guarantee as _atomic_write_bytes, for a DataFrame -> CSV write."""
    tmp = dest.with_name(dest.name + f".tmp{os.getpid()}")
    df.to_csv(tmp, index=False)
    os.replace(tmp, dest)

REPORTS_DIR = RAW_NGCB / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_CSV = DATA / "strip_gaming_monthly.csv"
SOURCE_URLS_CSV = REPORTS_DIR / "_source_urls.csv"

INDEX_URL = "https://www.gaming.nv.gov/about-us/gaming-revenue-information-gri/"
BASE_HOST = "https://www.gaming.nv.gov"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) research-script"}

# first month we want, and the month we stop looking for (today's month: NGCB won't have it yet)
START_YM = (2015, 1)
TODAY = dt.date.today()

MONTH_NUM = {m.lower(): i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July",
     "August", "September", "October", "November", "December"], start=1)}
MONTH_NUM.update({m.lower()[:3]: i for m, i in
                   zip(["January", "February", "March", "April", "May", "June", "July",
                        "August", "September", "October", "November", "December"], range(1, 13))})

FALLBACK_PAGE_INDEX = 14  # see module docstring


# ---------------------------------------------------------------- 1. find every month's PDF URL
def discover_report_urls():
    """Scrape the GRI index page and return {(year, month): absolute_pdf_url}.

    The index page is mostly static HTML (the links are embedded directly in the page
    source, not loaded by client-side JS), so a plain GET + regex works. Over the years
    the site's CMS has used three different URL/filename conventions for the same kind
    of monthly report; we recognize all three.
    """
    resp = requests.get(INDEX_URL, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    html = resp.text

    # any relative link to a monthly revenue report PDF, under any of the 3 asset prefixes
    # the site has used (uploadedFiles = old CMS, siteassets/contentassets = new CMS)
    links = re.findall(
        r'(?:/siteassets|/uploadedFiles|/contentassets)[^"\']*\.pdf',
        html, flags=re.IGNORECASE,
    )
    links = sorted(set(links))
    links = [l for l in links if re.search(r'gri|monthly-revenue', l, re.IGNORECASE)]

    url_map = {}
    for link in links:
        fname = link.rsplit("/", 1)[-1]
        ym = None
        # Pattern A: 2015Jan-gri.pdf / 2025jul-gri.pdf
        m = re.match(r'(\d{4})([A-Za-z]{3})-gri\.pdf$', fname, re.IGNORECASE)
        if m:
            year, mon = int(m.group(1)), MONTH_NUM.get(m.group(2).lower())
            if mon:
                ym = (year, mon)
        # Pattern B: november-2025-monthly-revenue-report.pdf
        if ym is None:
            m = re.match(r'([a-z]+)-(\d{4})-monthly-revenue-report\.pdf$', fname, re.IGNORECASE)
            if m:
                mon, year = MONTH_NUM.get(m.group(1).lower()), int(m.group(2))
                if mon:
                    ym = (year, mon)
        # Pattern C: monthly-revenue-report----february-2026.pdf (varying dash counts)
        if ym is None:
            m = re.match(r'monthly-revenue-report-+([a-z]+)-(\d{4})\.pdf$', fname, re.IGNORECASE)
            if m:
                mon, year = MONTH_NUM.get(m.group(1).lower()), int(m.group(2))
                if mon:
                    ym = (year, mon)
        if ym is None:
            continue  # unrecognized filename pattern -- skip rather than guess
        if ym < START_YM:
            continue
        if ym > (TODAY.year, TODAY.month):
            continue
        if ym in url_map:
            print(f"  WARNING: two different report links for {ym[0]}-{ym[1]:02d}: {url_map[ym]} and {BASE_HOST + link}"
                  " -- using the second one; check which is the original")
        url_map[ym] = BASE_HOST + link
    return url_map


# ---------------------------------------------------------------- 2. download (with caching)
def download_report(year, month, url):
    dest = REPORTS_DIR / f"{year:04d}-{month:02d}.pdf"
    if dest.exists() and dest.stat().st_size > 10_000:
        return dest, False  # cached
    r = requests.get(url, headers=HEADERS, timeout=60)
    r.raise_for_status()
    _atomic_write_bytes(dest, r.content)
    return dest, True


# ---------------------------------------------------------------- 3. parse one PDF
NUM_RE = re.compile(r'^\(?-?[\d,]+\.?\d*\)?$')
# A bare single digit in parens, e.g. "(1)", is a footnote marker (see "(1)Race Book
# Parimutuel" / "(2)Sports Pool Detail" in the report), not a data value -- every real
# dollar/percent figure in this report is either multi-digit or has a decimal point.
FOOTNOTE_RE = re.compile(r'^\([1-9]\)$')


def _is_data_number(tok):
    return bool(NUM_RE.match(tok)) and not FOOTNOTE_RE.match(tok)


def _to_float(tok):
    tok = tok.strip()
    neg = tok.startswith('(') and tok.endswith(')')
    tok = tok.strip('()').replace(',', '')
    if tok in ('', '-'):
        return float('nan')
    v = float(tok)
    return -v if neg else v


def _find_strip_page(doc):
    """Return (page_index, fmt, page_text). fmt in {'OLD', 'NEW'}."""
    for i in range(doc.page_count):
        t = doc[i].get_text('text')
        tu = t.upper()
        if 'BACCARAT' not in tu:
            continue
        has_old_hdr = 'CLARK COUNTY LAS VEGAS STRIP AREA' in tu and 'ALL NONRESTRICTED LOCATIONS' in tu
        has_new_hdr = 'LAS VEGAS STRIP AREA - ALL NONRESTRICTED' in tu
        if has_new_hdr:
            return i, 'NEW', t
        if has_old_hdr:
            return i, 'OLD', t
    # Fallback for the rare report whose header text is rasterized (not in the text layer)
    if doc.page_count > FALLBACK_PAGE_INDEX:
        t = doc[FALLBACK_PAGE_INDEX].get_text('text')
        if 'BACCARAT' in t.upper():
            fmt = 'OLD' if '|' in t else 'NEW'
            return FALLBACK_PAGE_INDEX, fmt, t
    return None, None, None


def _detect_narrow_current_month(lines, tg_idx):
    """NGCB drops the current-month '% Chg' figure wherever the year-ago base month was
    (near-)zero -- which happened Strip-wide for April and May 2021, one year after the
    Covid closure (the Strip was shut entirely for Apr-2020 and most of May-2020). When
    that happens EVERY row on the page loses one current-month field (Loc, Units, Win,
    WinPercent -- 4 fields -- instead of Loc, Units, Win, %Chg, WinPercent -- 5 fields),
    so we detect it once per page from the unambiguous "Total Gaming" row (normally 2
    fields/period = 6 total; narrow = 1 field for the current month = 5 total) and apply
    it to every row, instead of guessing row by row."""
    if tg_idx >= len(lines):
        return False
    vals, k = [], tg_idx + 1
    while len(vals) < 6 and k < len(lines):
        if _is_data_number(lines[k]):
            vals.append(lines[k]); k += 1
        else:
            break
    return len(vals) == 5  # 1 (narrow current month) + 2 + 2, vs normal 2+2+2=6


def _normalize_cm_row(raw):
    """raw: the list of raw (string, not-yet-converted) current-month number tokens
    read after a row label, in order [Loc, Units, Win, (%Chg,) WinPercent] -- 4 long
    when the page is page-wide "narrow" (see _detect_narrow_current_month), else 5.
    Returns the converted-to-float [Loc, Units, Win, WinPercent] (always 4 long).

    A handful of individual rows leave THEIR OWN current-month '%Chg' cell blank
    (the prior-year win for that one game was negative or ~zero) even though the
    page as a whole is NOT narrow -- _detect_narrow_current_month only catches a
    page-wide narrow month, from the unambiguous "Total Gaming" row. When a single
    row is narrow like this, blindly reading 5 numbers walks one field past that
    row's real data and grabs the NEXT row's Loc count instead of this row's
    WinPercent. WinPercent is always printed with a decimal point (e.g. "7.96"); a
    bare location/unit count like "35" never is -- that's how we tell a genuine
    5-field row from this per-row-narrow case, without needing a page-wide signal.
    """
    if len(raw) == 5 and '.' not in raw[-1]:
        raw = raw[:4]
    vals = [_to_float(x) for x in raw]
    return [vals[0], vals[1], vals[2], vals[-1]]


def _parse_new(text):
    """NEW layout (May-2018 on): one cell per text line, in reading order."""
    lines = [l.strip() for l in text.split('\n')]
    tg_idx = next((i for i, l in enumerate(lines) if l.startswith('Total Gaming')), len(lines))
    narrow = _detect_narrow_current_month(lines, tg_idx)
    cm_width = 4 if narrow else 5  # current-month field count: [Loc,Units,Win,(%Chg,)WinPercent]

    def numbers_after(label, width):
        for j, l in enumerate(lines):
            if l == label:
                raw, k = [], j + 1
                while len(raw) < width and k < len(lines):
                    if _is_data_number(lines[k]):
                        raw.append(lines[k]); k += 1
                    else:
                        break
                if len(raw) == width:
                    return _normalize_cm_row(raw)
        return [float('nan')] * 4

    bacc = numbers_after('Baccarat', cm_width)
    mini = numbers_after('Mini-Baccarat', cm_width)
    race = numbers_after('Race Book (1)', cm_width)
    sports = numbers_after('Sports Pool (2)', cm_width)

    # Table-games "Total" and slot-machines "Total" are NOT distinguished by a reliable
    # section header in the text layer (it can be missing -- see module docstring), so we
    # rely on row order instead: the two bare "Total" rows before "Total Gaming" always
    # appear in the order [table-games total, slot-machines total].
    totals = []
    for j in range(tg_idx):
        if lines[j] == 'Total':
            raw, k = [], j + 1
            while len(raw) < cm_width and k < len(lines):
                if _is_data_number(lines[k]):
                    raw.append(lines[k]); k += 1
                else:
                    break
            if len(raw) == cm_width:
                totals.append(_normalize_cm_row(raw))
    table_total = totals[0] if len(totals) >= 1 else [float('nan')] * 4
    slot_total = totals[1] if len(totals) >= 2 else [float('nan')] * 4

    tg_width = 1 if narrow else 2
    tg = [float('nan')]
    if tg_idx < len(lines):
        vals, k = [], tg_idx + 1
        while len(vals) < tg_width and k < len(lines):
            if _is_data_number(lines[k]):
                vals.append(_to_float(lines[k])); k += 1
            else:
                break
        if len(vals) == tg_width:
            tg = [vals[0]]

    # bacc/mini/table_total/slot_total are now [Loc, Units, Win, WinPercent] (4-long);
    # pad with a dummy in position 3 so the rest of the module's "[.., win@2, .., hold@4]"
    # indexing (shared with the OLD-format parser's 5-wide convention) keeps working.
    def pad(v4):
        return [v4[0], v4[1], v4[2], float('nan'), v4[3]]

    return pad(bacc), pad(mini), pad(table_total), pad(slot_total), tg, pad(race), pad(sports)


def _parse_old(text):
    """OLD layout (through April 2018): fixed-width ASCII table, '|'-delimited columns."""
    def row_first_chunk_numbers(label, count):
        for line in text.split('\n'):
            if line.strip().upper().startswith(label):
                chunks = line.split('|')
                if len(chunks) < 2:
                    return [float('nan')] * count
                nums = re.findall(r'\(?-?[\d,]+\.?\d*\)?', chunks[1])   # "(5,365)" = a loss
                vals = [_to_float(x) for x in nums[:count]]
                return vals + [float('nan')] * (count - len(vals))
        return [float('nan')] * count

    bacc = row_first_chunk_numbers('BACCARAT', 5)
    mini = row_first_chunk_numbers('MINI-BACCARAT', 5)
    table_total = row_first_chunk_numbers('TOTAL GAMES', 5)
    slot_total = row_first_chunk_numbers('TOTAL SLOT MACHINES', 5)
    tg = row_first_chunk_numbers('TOTAL GAMING WIN', 2)
    race = row_first_chunk_numbers('RACE BOOK', 5)
    sports = row_first_chunk_numbers('SPORTS POOL', 5)
    return bacc, mini, table_total, slot_total, tg, race, sports


def parse_report(pdf_path):
    """Parse one month's PDF. Returns a dict of raw fields, or None if the Strip page
    could not be found at all."""
    doc = fitz.open(pdf_path)
    page_idx, fmt, text = _find_strip_page(doc)
    if page_idx is None:
        doc.close()
        return None
    bacc, mini, table_total, slot_total, tg, race, sports = (
        _parse_new(text) if fmt == 'NEW' else _parse_old(text))
    doc.close()

    def _pct(v):
        return v / 100.0 if v == v else float('nan')

    # vals layout: [# Loc, # Units, Win $k, %Chg (report's own, unused), Win Percent]
    row = {
        "parse_format": fmt,
        "parse_page_index": page_idx,
        "bacc_only_win": bacc[2], "bacc_only_hold": _pct(bacc[4]),
        "bacc_num_locations": bacc[0],
        "minibacc_win": mini[2], "minibacc_hold": _pct(mini[4]),
        "minibacc_num_locations": mini[0],
        "table_win": table_total[2], "table_hold": _pct(table_total[4]),
        "table_num_locations": table_total[0],
        "slot_win": slot_total[2], "slot_hold": _pct(slot_total[4]),
        "slot_num_locations": slot_total[0],
        "strip_total_win": tg[0],
        # "Race Book (1)" and "Sports Pool (2)" rows -- both are components of the
        # "Total" (Table, Counter and Card Games) row above, so their handle has to be
        # subtracted back out to get pure table-games handle (see module docstring).
        "race_win": race[2], "race_hold": _pct(race[4]),
        "sports_win": sports[2], "sports_hold": _pct(sports[4]),
    }
    return row


# ---------------------------------------------------------------- 4. derived columns
# FX-D5 (look-ahead audit LA-ngcb_gaming-1): NGCB re-issued the 2017-09 report; the file on the
# site today (PDF created 2018-10-30) shows Strip total win 567,042 ($ thousands), but the first
# press release (2017-10-31) printed $567,889,878. Months listed here get the FIRST-PUBLISHED
# strip_total_win; the revised value stays in strip_total_win_revised. Only this column is
# overridden: baccarat and race figures are identical in both vintages (audit check).
FIRST_PUBLISHED_STRIP_TOTAL_WIN = {"2017-09": 567889.878}
# Vintage guard: a GRI report whose PDF creationDate is more than this many days after the end
# of its own month was re-issued (normal reports are created within about 2 months). An earlier
# re-issue is caught by step0e_release_dates.check_strip_totals, which stops when a month's Strip
# total differs from that month's first press release.
REISSUE_GUARD_DAYS = 180


def pdf_creation_date(pdf_path):
    """PDF metadata creationDate as a date (None if absent)."""
    doc = fitz.open(pdf_path)
    cd = (doc.metadata or {}).get("creationDate", "") or ""
    doc.close()
    m = re.match(r"D:(\d{4})(\d{2})(\d{2})", cd)
    return dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None


def add_derived_columns(df):
    df = df.sort_values("month").reset_index(drop=True)

    # FX-D5: first-published override for re-issued months (see FIRST_PUBLISHED_STRIP_TOTAL_WIN)
    df["strip_total_win_revised"] = float("nan")
    df["vintage"] = "first_published"
    for ym, first_val in FIRST_PUBLISHED_STRIP_TOTAL_WIN.items():
        sel = df["month"] == ym
        if sel.any():
            df.loc[sel, "strip_total_win_revised"] = df.loc[sel, "strip_total_win"]
            df.loc[sel, "strip_total_win"] = first_val
            df.loc[sel, "vintage"] = "revised_file_strip_total_win_overridden_with_first_published"
    if "reissue_flag" in df.columns:   # months the guard caught that have no override yet
        unhandled = df["reissue_flag"].fillna(False) & ~df["month"].isin(FIRST_PUBLISHED_STRIP_TOTAL_WIN)
        if unhandled.any():
            print("  WARNING (vintage guard): re-issued GRI report(s) with no first-published "
                  f"override: {df.loc[unhandled, 'month'].tolist()}")
            df.loc[unhandled, "vintage"] = "revised_no_override"

    # baccarat handle = win / hold, computed separately for Baccarat and Mini-Baccarat
    # then summed (handle is additive; hold is not), per the project spec:
    # "define bacc_* as Baccarat + Mini-Baccarat combined"
    bacc_only_handle = df["bacc_only_win"] / df["bacc_only_hold"]
    minibacc_handle = df["minibacc_win"] / df["minibacc_hold"]
    minibacc_handle = minibacc_handle.where(df["minibacc_win"].notna(), 0.0)
    minibacc_win_filled = df["minibacc_win"].fillna(0.0)

    df["bacc_win"] = df["bacc_only_win"] + minibacc_win_filled
    df["bacc_handle"] = bacc_only_handle + minibacc_handle
    df["bacc_hold"] = df["bacc_win"] / df["bacc_handle"]

    df["slot_handle"] = df["slot_win"] / df["slot_hold"]
    df["table_drop"] = df["table_win"] / df["table_hold"]
    # table_drop includes Race Book and Sports Pool handle (both are rows of the "Total"
    # Table, Counter and Card Games total -- see module docstring), so it is NOT pure
    # table-games handle. race_handle/sports_handle let us subtract that back out below.
    df["race_handle"] = df["race_win"] / df["race_hold"]
    df["sports_handle"] = df["sports_win"] / df["sports_hold"]

    # kept for backward compatibility -- STILL INCLUDES race + sports handle
    df["nonbacc_table_handle"] = df["table_drop"] - df["bacc_handle"]
    # the actual non-baccarat TABLE-games handle, with race book and sports pool removed
    df["nonbacc_table_handle_ex_sports"] = (
        df["table_drop"] - df["bacc_handle"] - df["race_handle"] - df["sports_handle"]
    )

    # 12-month % change, computed from OUR parsed levels (not the report's own %Chg column)
    for col in ["bacc_handle", "bacc_win", "slot_handle", "slot_win",
                "nonbacc_table_handle", "nonbacc_table_handle_ex_sports", "strip_total_win"]:
        df[f"{col}_yoy"] = (df[col] / df[col].shift(12) - 1.0) * 100.0

    return df


# ---------------------------------------------------------------- main
def main():
    print("Discovering NGCB GRI report URLs ...")
    url_map = discover_report_urls()
    print(f"  found {len(url_map)} monthly report URLs from the index page "
          f"({min(url_map) if url_map else '-'} .. {max(url_map) if url_map else '-'})")

    all_months = []
    y, m = START_YM
    last_full_month = (TODAY.year, TODAY.month - 1) if TODAY.month > 1 else (TODAY.year - 1, 12)
    while (y, m) <= last_full_month:
        all_months.append((y, m))
        m += 1
        if m > 12:
            m = 1
            y += 1

    rows = []
    source_rows = []
    missing_months = []
    download_failures = []
    parse_failures = []

    # NOTE: we append exactly one row per target month, in order, EVEN when a month could
    # not be downloaded/parsed (an all-NaN row except "month"). This keeps every row's
    # position equal to its calendar position, so the _yoy columns' shift(12) lines up a
    # row with the same calendar month 12 rows earlier -- if we instead dropped unobtainable
    # months from the table, every later _yoy figure would be silently mis-aligned by however
    # many months were dropped before it.
    for (year, month) in all_months:
        ym_str = f"{year:04d}-{month:02d}"
        url = url_map.get((year, month))
        if url is None:
            missing_months.append(ym_str)
            rows.append({"month": ym_str})
            continue
        try:
            pdf_path, was_downloaded = download_report(year, month, url)
            if was_downloaded:
                time.sleep(0.25)  # be polite to the server
        except Exception as e:
            download_failures.append((ym_str, url, str(e)))
            rows.append({"month": ym_str})
            continue

        source_rows.append({"month": ym_str, "source_url": url,
                             "pdf_path": str(pdf_path.relative_to(REPORTS_DIR.parent.parent))})

        try:
            parsed = parse_report(pdf_path)
        except Exception as e:
            parse_failures.append((ym_str, str(e)))
            rows.append({"month": ym_str})
            continue
        if parsed is None:
            parse_failures.append((ym_str, "Strip summary page not found"))
            rows.append({"month": ym_str})
            continue

        parsed["month"] = ym_str
        parsed["source_url"] = url
        # FX-D5 vintage guard: a report created long after its own month ended was re-issued.
        cdate = pdf_creation_date(pdf_path)
        month_end_d = (pd.Period(ym_str, freq="M").end_time).date()
        parsed["reissue_flag"] = bool(cdate is not None and (cdate - month_end_d).days > REISSUE_GUARD_DAYS)
        rows.append(parsed)

    df = pd.DataFrame(rows)
    if not df.empty:
        df = add_derived_columns(df)

    col_order = [
        "month",
        "bacc_win", "bacc_hold", "bacc_handle",
        "slot_win", "slot_hold", "slot_handle",
        "table_win", "table_hold", "table_drop",
        "nonbacc_table_handle", "nonbacc_table_handle_ex_sports", "strip_total_win",
        "bacc_handle_yoy", "bacc_win_yoy", "slot_handle_yoy", "slot_win_yoy",
        "nonbacc_table_handle_yoy", "nonbacc_table_handle_ex_sports_yoy", "strip_total_win_yoy",
        "bacc_only_win", "bacc_only_hold", "minibacc_win", "minibacc_hold",
        "race_win", "race_hold", "race_handle",
        "sports_win", "sports_hold", "sports_handle",
        "bacc_num_locations", "minibacc_num_locations", "table_num_locations",
        "slot_num_locations",
        "parse_format", "parse_page_index", "source_url",
        "vintage", "strip_total_win_revised",
    ]
    col_order = [c for c in col_order if c in df.columns]
    df = df[col_order]
    _atomic_to_csv(df, OUT_CSV)
    _atomic_to_csv(pd.DataFrame(source_rows), SOURCE_URLS_CSV)

    print(f"\nWrote {len(df)} months to {OUT_CSV}")
    print(f"Wrote source URL manifest to {SOURCE_URLS_CSV}")

    # ---------------------------------------------------------- validation
    print("\n--- VALIDATION ---")

    # (a) hold = win/handle identity (handle was derived as win/hold, so this checks our
    #     own arithmetic is self-consistent, not an independent check of the PDF numbers)
    chk = (df["bacc_win"] / df["bacc_handle"] - df["bacc_hold"]).abs().max()
    print(f"(a) max |win/handle - hold| identity error: bacc={chk:.2e}, "
          f"slot={(df['slot_win']/df['slot_handle'] - df['slot_hold']).abs().max():.2e}, "
          f"table={(df['table_win']/df['table_drop'] - df['table_hold']).abs().max():.2e}")

    # (b) annual strip_total_win vs published figures. strip_total_win is in $ thousands,
    #     so dividing by 1e6 gives $ billions. Published (NGCB/press, see job summary for
    #     citations): 2019 ~$6.58B, 2023 ~$8.9B, 2024 ~$8.8B.
    df["year"] = df["month"].str[:4]
    annual_billions = df.groupby("year")["strip_total_win"].sum() / 1_000_000.0
    for yr in ["2019", "2023", "2024"]:
        if yr in annual_billions.index:
            print(f"(b) {yr} Strip total win (sum of 12 current-month win figures) = "
                  f"${annual_billions[yr]:.2f}B  (n_months={df[df.year==yr].shape[0]})")

    # (c) hold ranges
    print(f"(c) bacc_hold range: {df['bacc_hold'].min():.3f} - {df['bacc_hold'].max():.3f} "
          f"(expect ~0.08-0.18); slot_hold range: {df['slot_hold'].min():.3f} - "
          f"{df['slot_hold'].max():.3f} (expect ~0.06-0.09)")

    # (d) missing months
    print(f"(d) months with no URL found: {missing_months}")
    print(f"    months that failed to download: {[m for m,_,_ in download_failures]}")
    print(f"    months that failed to parse: {[m for m,_ in parse_failures]}")

    print("\nDone.")
    return df


if __name__ == "__main__":
    main()
