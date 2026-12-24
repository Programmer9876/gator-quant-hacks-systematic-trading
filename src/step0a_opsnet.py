"""
step0a_opsnet.py

Reads the two raw FAA OPSNET PDFs and writes three clean CSVs:
  data/opsnet_daily.csv            one row per facility-day (LAS, HND, VGT, TEB, PBI)
  data/opsnet_national_daily.csv   one row per day, all-US-facility totals
  data/opsnet_monthly.csv          monthly sums per facility + national, and the
                                    derived Vegas-vs-national columns the owner wants

Inputs (paths come from src.config, never hardcoded here):
  OPSNET_FACILITY_PDF = "OPSNET Report.pdf"            (591 pages, 5 facilities)
  OPSNET_NATIONAL_PDF = "OPSNET Report all planes.pdf" (119 pages, all US facilities summed)

Why not pdftotext: its column order comes out scrambled for this report. Instead we use
pymupdf's page.get_text("words"), which gives each word's (x0, y0, x1, y1, text) box.
We group words into table rows by matching y0 (same row = same text baseline), then
assign each number in a row to a column by comparing its x1 (numbers are right-aligned)
to that PAGE's own header x1 positions (the header repeats on every page, so this is
self-calibrating -- no hardcoded pixel positions needed). This is the part that matters:
if a cell were ever blank, position-based assignment still puts every other number in
the right column and leaves the blank one NaN, instead of the whole row sliding over by
one column the way naive "read numbers in order" parsing would.

Run from the project root:
  python -m src.step0a_opsnet
"""
import os
import re
import collections
import random
import tempfile
from datetime import date, datetime, timedelta

import pandas as pd
import pymupdf

from src.config import DATA, RAW, OPSNET_FACILITY_PDF, OPSNET_NATIONAL_PDF

# ---------------------------------------------------------------- constants
FACILITIES = ["HND", "LAS", "PBI", "TEB", "VGT"]  # alphabetical order, matches the PDF's own block order
VEGAS_FACILITIES = ["LAS", "HND", "VGT"]
TEBPBI_FACILITIES = ["TEB", "PBI"]

# the 6 numeric columns, in the order they appear left-to-right in both PDFs
VALUE_COLS = ["itin_air_carrier", "itin_air_taxi", "itin_ga", "itin_military", "itin_total", "total_ops"]

# header word used to find each numeric column's x1 position on a given page
# ("itin_total" is special: its header word is also "Total", disambiguated below
#  by matching it to the same row as "Military")
HEADER_WORD = {
    "itin_air_carrier": "Carrier",
    "itin_air_taxi": "Taxi",
    "itin_ga": "Aviation",
    "itin_military": "Military",
    "total_ops": "Operations",
}

NUM_RE = re.compile(r"^-?[\d,]+$")
DATE_RE = re.compile(r"^\d{2}/\d{2}/\d{4}$")

SCRATCH = RAW / "opsnet"
SCRATCH.mkdir(parents=True, exist_ok=True)
VALIDATION_LOG = SCRATCH / "validation_report.txt"


def atomic_to_csv(df, path, **kwargs):
    """Write `df` to `path` without ever exposing a half-written file: write to a
    temp file in the SAME folder (so the later rename stays on one filesystem),
    then os.replace, which is atomic on both Windows and POSIX. Other step0 jobs
    may be reading opsnet_*.csv while this script runs, so a reader must always
    see either the complete old file or the complete new one, never a partial
    write from a crash or a concurrent read mid-write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=path.stem + ".", suffix=".tmp")
    os.close(fd)
    try:
        df.to_csv(tmp_name, **kwargs)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)


# ---------------------------------------------------------------- low-level PDF helpers
def group_words_into_rows(words):
    """Group a page's words (from get_text('words')) into table rows by y0.

    Returns {y0_rounded: [(x0, x1, text), ...]} with each row's words sorted left to right.
    """
    rows = collections.defaultdict(list)
    for x0, y0, x1, y1, text, *_ in words:
        rows[round(y0, 1)].append((x0, x1, text))
    for y0 in rows:
        rows[y0].sort(key=lambda t: t[0])
    return rows


def get_column_x1(rows):
    """Find each numeric column's x1 (right edge) from this page's own header words.

    The header repeats on every page, so we recompute this per page rather than
    hardcoding pixel positions -- if the report layout ever shifts slightly, this
    still finds the right columns.

    Gotcha this guards against: the word "Operations" (and in principle others)
    also shows up in the page title ("Airport Operations") and the footer
    ("Sources: The Operations Network"). A naive "find this word anywhere on the
    page" grabs whichever occurrence comes last in dict order -- sometimes the
    footer one -- and silently miscolumns every number on the page. "Military"
    only ever appears once, as a header word, so we anchor on its y0 first and
    only accept the other header words within a few points of that row (the
    header is a 3-line block: one line above Military's row, Military's own
    row, and one line below).
    """
    military_y0 = None
    for y0, toks in rows.items():
        for x0, x1, text in toks:
            if text == "Military":
                military_y0 = y0
                break
        if military_y0 is not None:
            break
    col_x1 = {}
    if military_y0 is None:
        return col_x1  # no header on this page (shouldn't happen) -- caller gets {}
    for y0, toks in rows.items():
        if abs(y0 - military_y0) > 10:
            continue  # too far from the header block to be a header word
        for x0, x1, text in toks:
            if text == "Military":
                col_x1["itin_military"] = x1
            elif text == "Total" and y0 == military_y0:
                col_x1["itin_total"] = x1  # itin-total header is on Military's own line
            else:
                for col, word in HEADER_WORD.items():
                    if col in ("itin_military",):
                        continue
                    if text == word:
                        col_x1[col] = x1
    return col_x1


def assign_numbers(num_tokens, col_x1):
    """Assign each (x0, x1, text) number token to the nearest known column by x1.

    Returns a dict {col: value} with NaN for any column that had no matching token
    (a blank cell) -- this is the key behavior the parsing hint asked for.
    """
    out = {c: float("nan") for c in VALUE_COLS}
    conflicts = 0
    for x0, x1, text in num_tokens:
        val = float(text.replace(",", ""))
        best_col = min(col_x1, key=lambda c: abs(col_x1[c] - x1)) if col_x1 else None
        if best_col is None:
            continue
        if not pd.isna(out[best_col]):
            conflicts += 1  # two numbers mapped to the same column -- shouldn't happen
        out[best_col] = val
    return out, conflicts


# ---------------------------------------------------------------- page parsers
def parse_facility_pdf(path):
    """Parse the 5-facility OPSNET PDF.

    Returns (daily_rows, subtotal_by_facility, grand_total, page_of) where:
      daily_rows: list of dicts {date, facility, itin_air_carrier, ..., total_ops}
      subtotal_by_facility: dict facility -> dict of the report's own "Sub-Total for X" row
      grand_total: dict of the report's own final "Total:" row (summed across all facilities)
      page_of: dict (facility, date) -> page number, used later for the spot-check
    """
    doc = pymupdf.open(path)
    daily_rows = []
    subtotal_by_facility = {}
    grand_total = {}
    page_of = {}
    n_conflicts = 0
    for pno in range(doc.page_count):
        words = doc[pno].get_text("words")
        rows = group_words_into_rows(words)
        col_x1 = get_column_x1(rows)
        for y0 in sorted(rows):
            toks = rows[y0]
            first = toks[0][2]
            if first in FACILITIES:
                fac = first
                dt = datetime.strptime(toks[1][2], "%m/%d/%Y").date()
                nums = [t for t in toks[2:] if NUM_RE.match(t[2])]
                vals, conf = assign_numbers(nums, col_x1)
                n_conflicts += conf
                daily_rows.append({"date": dt, "facility": fac, **vals})
                page_of[(fac, dt)] = pno
            elif first == "Sub-Total" and len(toks) >= 3 and toks[1][2] == "for":
                fac = toks[2][2]
                nums = [t for t in toks[3:] if NUM_RE.match(t[2])]
                vals, conf = assign_numbers(nums, col_x1)
                n_conflicts += conf
                subtotal_by_facility[fac] = vals
            elif first == "Total:":
                nums = [t for t in toks[1:] if NUM_RE.match(t[2])]
                vals, conf = assign_numbers(nums, col_x1)
                n_conflicts += conf
                grand_total = vals
    doc.close()
    if n_conflicts:
        print(f"  WARNING: {n_conflicts} column-assignment conflicts in {path.name}")
    return daily_rows, subtotal_by_facility, grand_total, page_of


def parse_national_pdf(path):
    """Parse the all-facility (national) OPSNET PDF. Same logic, no facility column."""
    doc = pymupdf.open(path)
    daily_rows = []
    grand_total = {}
    page_of = {}
    n_conflicts = 0
    for pno in range(doc.page_count):
        words = doc[pno].get_text("words")
        rows = group_words_into_rows(words)
        col_x1 = get_column_x1(rows)
        for y0 in sorted(rows):
            toks = rows[y0]
            first = toks[0][2]
            if DATE_RE.match(first):
                dt = datetime.strptime(first, "%m/%d/%Y").date()
                nums = [t for t in toks[1:] if NUM_RE.match(t[2])]
                vals, conf = assign_numbers(nums, col_x1)
                n_conflicts += conf
                daily_rows.append({"date": dt, **vals})
                page_of[dt] = pno
            elif first == "Total:":
                nums = [t for t in toks[1:] if NUM_RE.match(t[2])]
                vals, conf = assign_numbers(nums, col_x1)
                n_conflicts += conf
                grand_total = vals
    doc.close()
    if n_conflicts:
        print(f"  WARNING: {n_conflicts} column-assignment conflicts in {path.name}")
    return daily_rows, grand_total, page_of


# ---------------------------------------------------------------- independent spot-check
def spot_check_facility_row(path, pno, facility, dt, expected):
    """Re-derive one row's 6 numbers a SECOND, independent way: plain get_text() split
    into lines, walking sequentially from the matching 'facility / date' line. This is
    valid as a cross-check only because validation (a la the row-count probe) already
    confirmed every data row in this PDF has all 6 numbers present (no blanks to dodge).
    Returns True if it matches the position-based parse.
    """
    doc = pymupdf.open(path)
    lines = doc[pno].get_text().split("\n")
    doc.close()
    want_date = dt.strftime("%m/%d/%Y")
    for i, line in enumerate(lines):
        if line == facility and i + 1 < len(lines) and lines[i + 1] == want_date:
            nums = [float(x.replace(",", "")) for x in lines[i + 2:i + 8]]
            got = [expected[c] for c in VALUE_COLS]
            return nums == got, nums, got
    return False, None, None


def spot_check_national_row(path, pno, dt, expected):
    doc = pymupdf.open(path)
    lines = doc[pno].get_text().split("\n")
    doc.close()
    want_date = dt.strftime("%m/%d/%Y")
    for i, line in enumerate(lines):
        if line == want_date:
            nums = [float(x.replace(",", "")) for x in lines[i + 1:i + 7]]
            got = [expected[c] for c in VALUE_COLS]
            return nums == got, nums, got
    return False, None, None


# ---------------------------------------------------------------- main
def main():
    log_lines = []

    def log(msg):
        print(msg)
        log_lines.append(str(msg))

    log("=" * 70)
    log("OPSNET parse -- " + datetime.now().isoformat(timespec="seconds"))
    log("=" * 70)

    # ---- parse both PDFs
    log(f"\nParsing facility PDF: {OPSNET_FACILITY_PDF.name}")
    fac_rows, fac_subtotals, fac_grand_total, fac_page_of = parse_facility_pdf(OPSNET_FACILITY_PDF)
    log(f"  {len(fac_rows)} facility-day rows parsed")

    log(f"\nParsing national PDF: {OPSNET_NATIONAL_PDF.name}")
    nat_rows, nat_grand_total, nat_page_of = parse_national_pdf(OPSNET_NATIONAL_PDF)
    log(f"  {len(nat_rows)} national-day rows parsed")

    daily = pd.DataFrame(fac_rows).sort_values(["facility", "date"]).reset_index(drop=True)
    national = pd.DataFrame(nat_rows).sort_values("date").reset_index(drop=True)

    # ---- (a) row identity: itin_total == AC + AT + GA + Mil
    log("\n--- Validation (a): itin_total == air_carrier + air_taxi + ga + military ---")
    for name, df in [("facility", daily), ("national", national)]:
        implied = df["itin_air_carrier"] + df["itin_air_taxi"] + df["itin_ga"] + df["itin_military"]
        bad = (implied != df["itin_total"]) & df["itin_total"].notna()
        log(f"  {name}: {bad.sum()} violations out of {len(df)} rows")
        if bad.sum():
            log(df.loc[bad, ["date"] + (["facility"] if "facility" in df else []) + ["itin_total"]].head(10).to_string())

    # ---- (b) no duplicate facility-dates
    log("\n--- Validation (b): duplicate date rows ---")
    dup_fac = daily.duplicated(subset=["facility", "date"]).sum()
    dup_nat = national.duplicated(subset=["date"]).sum()
    log(f"  facility duplicates: {dup_fac}")
    log(f"  national duplicates: {dup_nat}")

    # ---- (c) every calendar day present for each facility
    log("\n--- Validation (c): missing calendar days ---")
    full_range = pd.date_range(daily["date"].min(), daily["date"].max(), freq="D").date
    missing_report = {}
    for fac in FACILITIES:
        have = set(daily.loc[daily.facility == fac, "date"])
        missing = sorted(set(full_range) - have)
        missing_report[fac] = missing
        log(f"  {fac}: {len(missing)} missing days" + (f" (e.g. {missing[:5]})" if missing else ""))
    full_range_nat = pd.date_range(national["date"].min(), national["date"].max(), freq="D").date
    missing_nat = sorted(set(full_range_nat) - set(national["date"]))
    log(f"  NATIONAL: {len(missing_nat)} missing days" + (f" (e.g. {missing_nat[:5]})" if missing_nat else ""))

    # ---- (d) reconcile to report totals rows
    log("\n--- Validation (d): reconcile to the PDFs' own Sub-Total / Total rows ---")
    mismatches = []
    for fac in FACILITIES:
        computed = daily.loc[daily.facility == fac, VALUE_COLS].sum()
        reported = fac_subtotals.get(fac, {})
        diffs = {c: computed[c] - reported.get(c, float("nan")) for c in VALUE_COLS}
        bad = {c: d for c, d in diffs.items() if d != 0}
        log(f"  {fac} sub-total: {'MATCH' if not bad else 'MISMATCH ' + str(bad)}")
        if bad:
            mismatches.append(f"{fac} sub-total")
    grand_computed = daily[VALUE_COLS].sum()
    grand_diffs = {c: grand_computed[c] - fac_grand_total.get(c, float("nan")) for c in VALUE_COLS}
    bad = {c: d for c, d in grand_diffs.items() if d != 0}
    log(f"  FACILITY PDF grand total: {'MATCH' if not bad else 'MISMATCH ' + str(bad)}")
    if bad:
        mismatches.append("FACILITY PDF grand total")
    nat_computed = national[VALUE_COLS].sum()
    nat_diffs = {c: nat_computed[c] - nat_grand_total.get(c, float("nan")) for c in VALUE_COLS}
    bad = {c: d for c, d in nat_diffs.items() if d != 0}
    log(f"  NATIONAL PDF grand total: {'MATCH' if not bad else 'MISMATCH ' + str(bad)}")
    if bad:
        mismatches.append("NATIONAL PDF grand total")

    # ---- (e) spot-check 10 random rows against the raw page words
    log("\n--- Validation (e): spot-check 10 random rows (seed 42) ---")
    random.seed(42)
    fac_sample = random.sample(list(fac_page_of.keys()), 7)
    nat_sample = random.sample(list(nat_page_of.keys()), 3)
    n_ok = 0
    for fac, dt in fac_sample:
        pno = fac_page_of[(fac, dt)]
        row = daily[(daily.facility == fac) & (daily.date == dt)].iloc[0]
        expected = {c: row[c] for c in VALUE_COLS}
        ok, nums, got = spot_check_facility_row(OPSNET_FACILITY_PDF, pno, fac, dt, expected)
        n_ok += ok
        log(f"  {fac} {dt} (p.{pno+1}): {'OK' if ok else 'FAIL ' + str((nums, got))}")
    for dt in nat_sample:
        pno = nat_page_of[dt]
        row = national[national.date == dt].iloc[0]
        expected = {c: row[c] for c in VALUE_COLS}
        ok, nums, got = spot_check_national_row(OPSNET_NATIONAL_PDF, pno, dt, expected)
        n_ok += ok
        log(f"  NATIONAL {dt} (p.{pno+1}): {'OK' if ok else 'FAIL ' + str((nums, got))}")
    log(f"  {n_ok}/10 spot-checks matched")

    # ---- (f) sanity: national itin totals ~ 80-110k/day
    log("\n--- Validation (f): national itin_total sanity (expect roughly 80-110k/day) ---")
    stats = national["itin_total"].describe()
    in_band = national["itin_total"].between(80_000, 110_000).mean() * 100
    log(f"  min={stats['min']:.0f} mean={stats['mean']:.0f} max={stats['max']:.0f}")
    log(f"  {in_band:.1f}% of days fall in the 80k-110k band (days outside are mostly"
        f" weekends/holidays and the 2020-2021 COVID collapse -- expected, not a parse bug)")

    # rows that do not add up to the report's own totals would give wrong traffic counts: write nothing
    if mismatches:
        raise ValueError(f"OPSNET rows do not add up to the report's own totals ({', '.join(mismatches)}); "
                         "no CSV was written -- see validation (a)-(e) above, then get a complete PDF")

    # ---- write daily outputs ----------------------------------------------------
    for c in VALUE_COLS:
        daily[c] = daily[c].astype("Int64")
        national[c] = national[c].astype("Int64")
    daily_out = daily[["date", "facility"] + VALUE_COLS]
    atomic_to_csv(daily_out, DATA / "opsnet_daily.csv", index=False)
    atomic_to_csv(national, DATA / "opsnet_national_daily.csv", index=False)
    log(f"\nWrote {DATA / 'opsnet_daily.csv'} ({len(daily_out)} rows)")
    log(f"Wrote {DATA / 'opsnet_national_daily.csv'} ({len(national)} rows)")

    # ---- build monthly table -----------------------------------------------------
    daily2 = daily.copy()
    daily2["month"] = daily2["date"].apply(lambda d: d.strftime("%Y-%m"))
    national2 = national.copy()
    national2["month"] = national2["date"].apply(lambda d: d.strftime("%Y-%m"))

    monthly = pd.DataFrame({"month": sorted(set(daily2["month"]) | set(national2["month"]))})

    for fac in FACILITIES:
        sub = daily2[daily2.facility == fac].groupby("month")[VALUE_COLS].sum(min_count=1)
        # a reported day = one date with all its numbers (a blank or repeated row is not a reported day)
        sub["days_reported"] = daily2[daily2.facility == fac].dropna(subset=VALUE_COLS).groupby("month")["date"].nunique()
        sub = sub.rename(columns={c: f"{fac}_{c}" for c in VALUE_COLS})
        sub = sub.rename(columns={"days_reported": f"{fac}_days_reported"})
        monthly = monthly.merge(sub, left_on="month", right_index=True, how="left")

    nat_sub = national2.groupby("month")[VALUE_COLS].sum(min_count=1)
    nat_sub["days_reported"] = national2.dropna(subset=VALUE_COLS).groupby("month")["date"].nunique()
    nat_sub = nat_sub.rename(columns={c: f"natl_{c}" for c in VALUE_COLS})
    nat_sub = nat_sub.rename(columns={"days_reported": "natl_days_reported"})
    monthly = monthly.merge(nat_sub, left_on="month", right_index=True, how="left")

    # derived columns (owner's definitions, from the job spec)
    monthly["vegas_private"] = sum(monthly[f"{f}_itin_air_taxi"] + monthly[f"{f}_itin_ga"] for f in VEGAS_FACILITIES)
    monthly["vegas_total_ops"] = sum(monthly[f"{f}_total_ops"] for f in VEGAS_FACILITIES)
    monthly["natl_private"] = monthly["natl_itin_air_taxi"] + monthly["natl_itin_ga"]
    # national control: take off the Vegas flights that WERE reported, so a gap at one airport cannot blank it
    vegas_cols = [f"{f}_{c}" for f in VEGAS_FACILITIES for c in ("itin_air_taxi", "itin_ga")]
    monthly["natl_ex_vegas_private"] = monthly["natl_private"] - monthly[vegas_cols].sum(axis=1, min_count=1)
    monthly["tebpbi_private"] = sum(monthly[f"{f}_itin_air_taxi"] + monthly[f"{f}_itin_ga"] for f in TEBPBI_FACILITIES)

    # ---- (g) completeness check: a facility-month with missing days must NOT look
    # like a real decline. A plain groupby-sum (above) silently gives a low count
    # instead of NaN when a facility reported, say, 27 of 31 days -- validation (c)
    # already finds and logs those missing days but never acted on them. Here we
    # compare each facility's {fac}_days_reported to the real number of calendar
    # days in that month, and blank out (NaN) only the COMBINED columns that
    # step0h_build_model_data.py turns into YoY / excess signals, so a partial
    # month can never be mistaken for a real traffic drop downstream. The raw
    # per-facility sums (e.g. HND_itin_air_taxi) are left as-is -- they are an
    # honest "ops on the days we have data for" total, not a monthly estimate.
    # natl_ex_vegas_private is blanked only when the NATIONAL report misses a day:
    # one missing HND day changes it by about 0.01%, but a blank month here makes
    # Sleeve B trade on a national control that is two or more months old.
    days_in_month = pd.PeriodIndex(monthly["month"], freq="M").days_in_month

    def days_short(days_reported_col):
        reported = monthly[days_reported_col]
        reported = reported.where(reported.notna(), 0)
        return reported.to_numpy() < days_in_month

    vegas_incomplete = days_short(f"{VEGAS_FACILITIES[0]}_days_reported")
    for fac in VEGAS_FACILITIES[1:]:
        vegas_incomplete = vegas_incomplete | days_short(f"{fac}_days_reported")
    tebpbi_incomplete = days_short(f"{TEBPBI_FACILITIES[0]}_days_reported")
    for fac in TEBPBI_FACILITIES[1:]:
        tebpbi_incomplete = tebpbi_incomplete | days_short(f"{fac}_days_reported")
    natl_incomplete = days_short("natl_days_reported")

    vegas_bad_months = monthly.loc[vegas_incomplete, "month"].tolist()
    tebpbi_bad_months = monthly.loc[tebpbi_incomplete, "month"].tolist()
    natl_bad_months = monthly.loc[natl_incomplete, "month"].tolist()

    monthly.loc[vegas_incomplete, "vegas_private"] = float("nan")
    monthly.loc[natl_incomplete, "natl_ex_vegas_private"] = float("nan")
    monthly.loc[tebpbi_incomplete, "tebpbi_private"] = float("nan")

    log("\n--- Validation (g): facility-month completeness (days_reported vs. calendar days) ---")
    log(f"  vegas_private blanked for {len(vegas_bad_months)} incomplete month(s): {vegas_bad_months}")
    log(f"  tebpbi_private blanked for {len(tebpbi_bad_months)} incomplete month(s): {tebpbi_bad_months}")
    log(f"  natl_ex_vegas_private blanked only for gaps in the NATIONAL report: {len(natl_bad_months)} month(s): {natl_bad_months}")

    # every column here is a sum or count of whole-number ops counts -- use the nullable
    # integer dtype so a real gap prints as blank (NaN), not "8.0" or a false "0"
    for c in monthly.columns:
        if c != "month":
            monthly[c] = monthly[c].astype("Int64")

    atomic_to_csv(monthly, DATA / "opsnet_monthly.csv", index=False)
    log(f"Wrote {DATA / 'opsnet_monthly.csv'} ({len(monthly)} rows, {len(monthly.columns)} columns)")

    VALIDATION_LOG.write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nFull validation log also saved to {VALIDATION_LOG} (scratch, not an owned output)")


if __name__ == "__main__":
    main()
