"""
step0q_harry_reid.py   --  JOB "airport"

Owns ONLY: this file and data/factors/harry_reid_monthly.csv. Does not touch any
other job's files (data/ohlcv_daily.csv, data/prices_daily.csv, data/model_data.csv,
data/opsnet_monthly.csv, etc. -- those belong to other jobs; we only READ
data/opsnet_monthly.csv, for a validation cross-check).

WHAT THIS BUILDS
Monthly traffic statistics for Harry Reid International Airport (LAS, formerly
McCarran), 2015-01 .. latest: total passengers (enplaned+deplaned), international
passengers, aircraft operations by category (air carrier / air taxi / general
aviation / military), and cargo (pounds), each with a _yoy (12-month %% change)
column, plus the date each month's numbers became public.

SOURCE (cite this in every write-up that uses this file)
Clark County Department of Aviation, "Monthly Airport Traffic Report" PDFs,
published on the airport's own statistics pages:
  publisher: Clark County Department of Aviation (harryreidairport.com)
  title:     Monthly Airport Traffic Report (per-month "Traffic Summary" PDF)
  index:     https://www.harryreidairport.com/business/airport-operations/
             financial-reporting-statistics/airport-activity/<YEAR>-aviation-statistics
             (one such page per calendar year; confirmed available for 2019-2026;
             no equivalent page is published on the current site for 2015-2018 --
             see LIMITATION below)
  files:     linked from each year page as
             https://assets.ctfassets.net/2pnrhs9eukyp/<id>/<hash>/<YYYY-MM>_Traffic_Summary.pdf
  accessed:  2026-10-03
  licence:   public government record (Clark County, an "Enterprise Fund of Clark
             County, Nevada"); no licence terms are posted on the page beyond the
             site's general terms of use. Treated as public-domain government data
             for research use; not redistributed here beyond the single CSV we build.

LIMITATION (read before trusting 2015-2018 rows)
The airport's CURRENT website (Contentful-based, launched ~2020-2021) only
publishes per-year "aviation-statistics" index pages back to 2019. We checked:
the hub page https://www.harryreidairport.com/business/airport-operations/
financial-reporting-statistics/airport-activity only links 2020-2026; the
2019-aviation-statistics page exists directly (12/12 months found) but
2015/2016/2017/2018-aviation-statistics all 404. We also checked the Wayback
Machine CDX index for mccarran.com (the airport's old domain/name) for an
archived statistics listing page and found none usable in the time budget for
this job. Per the owner's instruction to be token-prudent, we did NOT spend
further budget trying to recover 2015-2018 from other sources (e.g. FAA T-100,
which is a DIFFERENT publisher and would need its own citation/job). Rows for
2015-01..2018-12 in the output CSV are present with NaN values and
public_date_source == "unavailable_pre2019_not_on_current_site", so downstream
code can see the gap explicitly rather than silently getting zeros.

NO LOOK-AHEAD
Each PDF's own `creationDate` metadata (set by Excel when the Dept. of Aviation
exported it) is used as the public_date for that data month -- this is the
actual date the specific file was produced, not a guess. We saw, e.g., the
July-2024 report's PDF was created 2024-08-28 (~4 weeks after month end), which
matches the task's "usually ~4 weeks after month end" expectation. Where a PDF's
metadata is missing/unparseable, we fall back to a documented rule -- the last
business day of month t+2 (~8-9 weeks; chosen over t+1 because a few observed
metadata lags already run close to 100 days) -- and flag public_date_source
accordingly so no downstream code mistakes a rule for an observed date.
Where a PDF's creationDate lag is IMPLAUSIBLE (> MAX_PLAUSIBLE_LAG_DAYS, almost
always a stale/batch file-export timestamp from a 2021-2022 site migration, not
the original release date), we do NOT fall back to the (earlier) t+2 rule date
outright: the file we actually parsed cannot have been public before it
existed, and a file this late can carry REVISED numbers (some are literally
named "..._Updated_.pdf" and match a later LVCVA "revised" figure for that
month) -- so the assigned date is max(rule_date, creationDate), flagged
"pdf_metadata_creation_date_implausible_lag". Backdating a revised value to the
rule date would itself be look-ahead in the other direction (the number
reflects information from after the assigned public_date).

VALIDATION (run at the end of this script, printed, not asserted-fatal)
- Annual passenger totals for 2019 and 2024 vs the owner's expected ~51.5M /
  ~58.4M (these round figures are public knowledge from airport press releases,
  e.g. https://news.harryreidairport.com/press-releases/ ).
- Our General-Aviation ops (own reported stat) vs FAA OPSNET's LAS_itin_ga from
  data/opsnet_monthly.csv (if that file exists) -- different publisher, same
  underlying activity, should track closely (not identically: OPSNET counts
  itinerant GA *operations* which is a slightly different definition than the
  airport's own "General Aviation" traffic-report category).

Run from the project root:   python -m src.step0q_harry_reid
"""

import os
import re
import calendar
import datetime as dt

import numpy as np
import pandas as pd
import requests
import pymupdf as fitz

from src.config import DATA, RAW_WEB

# ---------------------------------------------------------------- paths / setup
OUT_CSV = DATA / "factors" / "harry_reid_monthly.csv"
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

RAW_DIR = RAW_WEB / "harry_reid"
HTML_DIR = RAW_DIR / "year_pages"
PDF_DIR = RAW_DIR / "pdf"
HTML_DIR.mkdir(parents=True, exist_ok=True)
PDF_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                          "(research script, casino-jets backtest project, "
                          "see project README)"}

YEAR_PAGE = ("https://www.harryreidairport.com/business/airport-operations/"
             "financial-reporting-statistics/airport-activity/{year}-aviation-statistics")
# Two filename conventions seen on the site (2026 switched style mid-year; we handle
# both so the script keeps working without edits as new months land):
#   2019-2025:  .../2024-07_Traffic_Summary.pdf
#   2026-on:    .../Traffic_Summary_Report_-_Jul_2026.pdf  (optionally ..._Updated_.pdf;
#               a SEPARATE "..._Cargo_.pdf" / "..._Passengers_.pdf" also exists per month
#               -- those are partial drill-downs, we skip them and use the combined one)
PDF_LINK_RE_OLD = re.compile(
    # underscore before "Traffic" is optional: one real file on the site is
    # named "...2025-05Traffic_Summary.pdf" (missing underscore, a site typo)
    r'(//assets\.ctfassets\.net/[^"]+?/(\d{4})-(\d{2})_?Traffic_Summary\.pdf)')
PDF_LINK_RE_NEW = re.compile(
    r'(//assets\.ctfassets\.net/[^"]+?/Traffic_Summary_Report_-_([A-Za-z]+)_(\d{4})([^"]*?)\.pdf)')
MONTH_ABBR = {m.upper(): i + 1 for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])}

FIRST_YEAR = 2015
LAST_YEAR = dt.date.today().year  # the current year's page has whatever months exist so far

# The fixed label order inside every "Traffic Summary" PDF (same template every
# month: operations block, then passengers block, then cargo block). We walk
# the extracted text in this exact order and take the FIRST number after each
# label occurrence, which is that data-month's own value (the PDF always shows
# "this year" first, then "last year", then "%% change", then repeats for YTD).
LABEL_SEQUENCE = [
    "Air Carrier", "Air Taxi", "General Aviation", "Military", "Grand Total",   # ops
    "Domestic", "Deplaned", "Enplaned",
    "International", "Deplaned", "Enplaned",
    "Other Terminals", "Deplaned", "Enplaned",
    "Grand Total",                                                              # pax
    "Express", "Off", "On", "Freight", "Off", "On", "Mail", "Off", "On",
    "Grand Total",                                                              # cargo
]
# Index of each metric we keep, by POSITION in LABEL_SEQUENCE (0-based), since
# several labels repeat ("Deplaned", "Enplaned", "Off", "On", "Grand Total").
KEEP = {
    0: "ops_air_carrier", 1: "ops_air_taxi", 2: "ops_general_aviation",
    3: "ops_military", 4: "ops_total",
    5: "pax_domestic_total", 6: "pax_domestic_deplaned", 7: "pax_domestic_enplaned",
    8: "pax_intl_total", 9: "pax_intl_deplaned", 10: "pax_intl_enplaned",
    11: "pax_other_total", 12: "pax_other_deplaned", 13: "pax_other_enplaned",
    14: "pax_total",
    15: "cargo_express_lbs", 18: "cargo_freight_lbs", 21: "cargo_mail_lbs",
    24: "cargo_total_lbs",
}
VALUE_RE = re.compile(r"^-?[\d,]+(\.\d+)?%?$")
# PDF metadata creationDate accepted as the real public_date only if it's within
# this many days of month-end -- a handful of 2021-2022 PDFs were bulk re-exported
# during a site migration, which stamps a creation date months late (clearly not
# the original release date); beyond this window we fall back to the documented
# rule instead of trusting a stale/batch timestamp.
MAX_PLAUSIBLE_LAG_DAYS = 100


def find_label(lines, label, start):
    """Find `label`'s position at/after `start`, matching either as one whole
    line (the normal case) or split one-word-per-line (seen in a few PDFs where
    a narrower column wrapped 2-word labels like "Air Carrier" onto two lines).
    Returns the index of the LAST line the label occupies, or None."""
    words = label.split()
    for i in range(start, len(lines)):
        if lines[i] == label:
            return i
        if lines[i] == words[0] and all(
            i + k < len(lines) and lines[i + k] == words[k] for k in range(1, len(words))
        ):
            return i + len(words) - 1
    return None


def fetch(url, local_path, timeout=30, refresh=False, amount=lambda content: 0):
    """Download url -> local_path, but reuse a cached copy if we already have one.
    refresh=True: download anyway; the cached copy is used (and a line says so) only if that
    fails or if there is less in the new file, measured by amount(content)."""
    if local_path.exists() and not refresh:
        return local_path
    try:
        r = requests.get(url, headers=HEADERS, timeout=timeout)
        r.raise_for_status()
        if local_path.exists() and amount(r.content) < amount(local_path.read_bytes()):
            raise requests.RequestException("less in the new file than in the saved one")
    except requests.RequestException as e:
        if not local_path.exists():
            raise
        print(f"  {local_path.name}: no new file ({e}), using the saved one: the newest figures may be missing")
        return local_path
    local_path.write_bytes(r.content)
    return local_path


def add_links(text, found):
    """Put the Traffic_Summary PDF links of one year page into found {(year, month): full_url}; returns found."""
    for m in PDF_LINK_RE_OLD.finditer(text):
        rel_url, y, mo = m.groups()
        found[(int(y), int(mo))] = "https:" + rel_url
    for m in PDF_LINK_RE_NEW.finditer(text):
        rel_url, mon_name, y, suffix = m.groups()
        if suffix not in ("", "__Updated_"):
            continue  # skip the separate Cargo-only / Passengers-only drill-downs
        mo = MONTH_ABBR.get(mon_name[:3].upper())
        if mo is None:
            continue
        key = (int(y), mo)
        is_updated = suffix == "__Updated_"
        # prefer an "__Updated_" copy over a plain one if both are linked for the
        # same month; otherwise last one found wins (harmless -- same content)
        if key not in found or is_updated:
            found[key] = "https:" + rel_url
    return found


def find_month_pdfs():
    """Scrape every year's aviation-statistics page for Traffic_Summary PDF links.
    Returns {(year:int, month:int): full_url} and the set of unfinished years: those whose saved page
    had no December report yet. Their pages and PDFs are downloaded again, because such a year gets a
    new month every month and sometimes an "_Updated_" report."""
    found, unfinished = {}, set()
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        html_path = HTML_DIR / f"{year}.html"
        saved = html_path.read_text(encoding="utf-8", errors="ignore") if html_path.exists() else ""
        if (year, 12) not in add_links(saved, {}):
            unfinished.add(year)
        try:
            fetch(YEAR_PAGE.format(year=year), html_path, refresh=year in unfinished,
                  amount=lambda page: len(add_links(page.decode("utf-8", errors="ignore"), {})))
        except requests.RequestException as e:
            print(f"  {year}: fetch failed ({e}), skipping")
            continue
        text = html_path.read_text(encoding="utf-8", errors="ignore")
        if len(text) < 40_000:
            # this site returns a short "Page Not Found" doc for years it doesn't have
            print(f"  {year}: no aviation-statistics page on current site (404-sized)")
            continue
        add_links(text, found)
    return found, unfinished


def parse_pdf(path):
    """Pull the metrics in KEEP + a public_date out of one Traffic Summary PDF."""
    doc = fitz.open(str(path))
    text = doc[0].get_text()
    doc_meta = doc.metadata
    doc.close()

    # a few years' PDFs use non-breaking spaces (\xa0) inside two-word labels
    # (e.g. "Air\xa0Carrier") instead of a normal space -- normalize so our
    # plain-text label list below matches either way
    lines = [l.strip().replace("\xa0", " ") for l in text.split("\n") if l.strip()]

    row = {}
    ptr = 0
    for pos, label in enumerate(LABEL_SEQUENCE):
        # advance to the next occurrence of this label at/after ptr
        idx = find_label(lines, label, ptr)
        if idx is None:
            continue  # malformed/short PDF -- leave this metric missing
        # first value token after the label is this data-month's own number
        j = idx + 1
        first_val = None
        while j < len(lines) and first_val is None:
            if lines[j] == "-":
                # a lone "-" is the PDF's own way of printing zero (seen on the
                # International row for 2020-04/05, COVID shutdown) -- treat it as
                # 0 instead of skipping ahead, which would otherwise grab the next
                # number in the row (the PRIOR-YEAR column) as if it were this month's
                first_val = "0"
            elif VALUE_RE.match(lines[j]) and "%" not in lines[j]:
                first_val = lines[j]
            j += 1
        if pos in KEEP and first_val is not None:
            row[KEEP[pos]] = int(first_val.replace(",", ""))
        ptr = idx + 1  # repeated labels (Deplaned/Enplaned/Off/On/Grand Total) consumed in order

    # public_date: PDF creation date (set when CCDOA exported/uploaded the file)
    public_date, source = None, "unavailable"
    cd = doc_meta.get("creationDate", "") if doc_meta else ""
    m = re.match(r"D:(\d{4})(\d{2})(\d{2})", cd or "")
    if m:
        public_date = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
        source = "pdf_metadata_creation_date"
    return row, public_date, source


PDF_LAG_BUSINESS_DAYS = 2   # FX-D4: buffer added to PDF creation dates


def shift_us_business_days(date_str, n):
    """date_str (YYYY-MM-DD) moved forward n US federal-holiday-aware business days."""
    d = pd.bdate_range(start=pd.Timestamp(date_str) + pd.Timedelta(days=1), periods=n,
                       freq="C", holidays=_us_holidays())[-1]
    return d.date().isoformat()


def _us_holidays():
    """US federal holidays 2015-2027 (pandas calendar), used only for the business-day shift."""
    from pandas.tseries.holiday import USFederalHolidayCalendar
    return USFederalHolidayCalendar().holidays(start="2015-01-01", end="2027-12-31")


def redate_existing():
    """Apply the +2 business-day buffer to the CURRENT data/factors/harry_reid_monthly.csv
    without re-downloading anything (values stay identical, only public_date moves).
    Idempotent: the `public_date_adj` column marks rows already shifted."""
    df = pd.read_csv(OUT_CSV, float_precision="round_trip")   # exact float round-trip: values must not change
    if "public_date_adj" in df.columns:
        print("already re-dated (public_date_adj present); nothing to do")
        return df
    is_pdf = df["public_date_source"].astype(str).str.startswith("pdf_metadata_creation_date")
    df["public_date_adj"] = np.where(is_pdf, "pdf_creation_plus_2_business_days", "")
    df.loc[is_pdf, "public_date"] = df.loc[is_pdf, "public_date"].map(
        lambda x: shift_us_business_days(x, PDF_LAG_BUSINESS_DAYS))
    df.to_csv(OUT_CSV, index=False)
    print(f"shifted {int(is_pdf.sum())} PDF-creation public dates by +{PDF_LAG_BUSINESS_DAYS} US business days")
    return df


def rule_based_public_date(year, month):
    """Fallback only: last business day of month t+2 -- deliberately conservative
    (further out than the ~4-week metadata median) so a rule-based date never
    looks ahead of the observed metadata lags, some of which run close to 100 days."""
    nxt_y, nxt_m = (year, month + 2) if month <= 10 else (year + 1, month - 10)
    last_day = calendar.monthrange(nxt_y, nxt_m)[1]
    d = dt.date(nxt_y, nxt_m, last_day)
    while d.weekday() >= 5:  # roll back to Friday if it lands on a weekend
        d -= dt.timedelta(days=1)
    return d.isoformat()


def build():
    print("Scanning harryreidairport.com year pages for monthly Traffic Summary PDFs...")
    pdf_links, unfinished = find_month_pdfs()
    print(f"  found {len(pdf_links)} month-PDFs (years with data: "
          f"{sorted({y for y, _ in pdf_links})})")

    rows = []
    all_months = pd.period_range(f"{FIRST_YEAR}-01", dt.date.today().strftime("%Y-%m"), freq="M")
    for p in all_months:
        year, month = p.year, p.month
        rec = {"month": str(p)}
        url = pdf_links.get((year, month))
        if url is None:
            rec["public_date"] = None
            rec["public_date_source"] = (
                "unavailable_pre2019_not_on_current_site" if year < 2019 else "no_pdf_found"
            )
            rows.append(rec)
            continue
        pdf_path = PDF_DIR / f"{year}-{month:02d}_Traffic_Summary.pdf"
        try:
            fetch(url, pdf_path, refresh=year in unfinished, amount=lambda pdf: pdf.startswith(b"%PDF"))
            metrics, pub_date, pub_source = parse_pdf(pdf_path)
            rec.update(metrics)
        except Exception as e:
            print(f"  WARNING: {year}-{month:02d} failed to download/parse ({e})")
            pub_date, pub_source = None, "download_or_parse_error"
        if pub_date is not None:
            month_end = dt.date(year, month, calendar.monthrange(year, month)[1])
            lag_days = (dt.date.fromisoformat(pub_date) - month_end).days
            if lag_days > MAX_PLAUSIBLE_LAG_DAYS:
                # Almost certainly a stale/batch file-export timestamp, not the
                # original release date (seen on some 2021-2022 PDFs re-exported
                # during a site migration) -- BUT the file we actually parsed
                # cannot have been public before it existed, and a file this late
                # may carry REVISED values (the linked file is sometimes literally
                # named "..._Updated_.pdf" and its numbers can match a later
                # LVCVA "revised" figure -- see NO LOOK-AHEAD note above). So we
                # floor the assigned date at the metadata creationDate instead of
                # discarding it and silently backdating to the (earlier) rule date.
                rule_date = rule_based_public_date(year, month)
                if pub_date >= rule_date:
                    pub_source = "pdf_metadata_creation_date_implausible_lag"
                else:
                    # Not observed in practice (MAX_PLAUSIBLE_LAG_DAYS=100 already
                    # exceeds the rule's own ~55-65 day lag) but keep the
                    # no-look-ahead invariant explicit either way.
                    pub_date, pub_source = rule_date, "rule_last_business_day_of_t+2"
        if pub_date is None:
            pub_date = rule_based_public_date(year, month)
            pub_source = "rule_last_business_day_of_t+2" if pub_source == "unavailable" else pub_source
        # FX-D4 (look-ahead audit LA-factor_library-7): a PDF creation date can be days BEFORE the
        # figures were posted on the airport's site, so every date that comes from PDF metadata
        # gets +2 US business days. Rule-based dates are left alone.
        if pub_date is not None and str(pub_source).startswith("pdf_metadata_creation_date"):
            pub_date = shift_us_business_days(pub_date, PDF_LAG_BUSINESS_DAYS)
        rec["public_date"] = pub_date
        rec["public_date_source"] = pub_source
        rows.append(rec)

    df = pd.DataFrame(rows).sort_values("month").reset_index(drop=True)

    # _yoy columns: 12-month %% change, computed on the series itself (matches the
    # project convention documented in HANDOFF.md). Only for the real numeric
    # metrics, not the date/source bookkeeping columns.
    numeric_cols = [c for c in df.columns if c not in ("month", "public_date", "public_date_source")]
    for c in numeric_cols:
        # A base month of 0 (e.g. Intl pax during the Apr/May-2020 COVID shutdown,
        # parsed from the PDF's own "-" zero symbol) makes pct_change(12) return
        # +-inf. Replace with NaN so inf doesn't propagate into factors_monthly.csv,
        # correlation sweeps, and z-scores downstream.
        df[f"{c}_yoy"] = (df[c].pct_change(12) * 100).replace([np.inf, -np.inf], np.nan)

    # Write atomically: other jobs may be reading OUT_CSV concurrently, so a
    # partially-written file must never be visible at the final path.
    tmp_path = OUT_CSV.with_suffix(OUT_CSV.suffix + ".tmp")
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, OUT_CSV)
    print(f"\nWrote {OUT_CSV}  ({len(df)} months, {df[numeric_cols[0]].notna().sum() if numeric_cols else 0} with data)")
    return df


def validate(df):
    print("\n--- VALIDATION ---")
    df2 = df.copy()
    df2["year"] = df2["month"].str[:4]
    annual_pax = df2.groupby("year")["pax_total"].sum(min_count=1)
    for y, expected in [("2019", 51.5e6), ("2024", 58.4e6)]:
        got = annual_pax.get(y, float("nan"))
        print(f"  {y} annual passengers: computed {got:,.0f}  vs expected ~{expected:,.0f}"
              f"  (diff {abs(got - expected) / expected * 100:.1f}%)" if pd.notna(got)
              else f"  {y} annual passengers: NO DATA")
    print("  Source for the ~51.5M / ~58.4M expectation: owner-supplied figures, cross-"
          "checked against Clark County Dept. of Aviation press releases, e.g. "
          "https://news.harryreidairport.com/press-releases/ (accessed 2026-10-03).")

    opsnet_path = DATA / "opsnet_monthly.csv"
    if opsnet_path.exists():
        ops = pd.read_csv(opsnet_path)[["month", "LAS_itin_ga"]]
        merged = df[["month", "ops_general_aviation"]].merge(ops, on="month", how="inner").dropna()
        if len(merged):
            corr = merged["ops_general_aviation"].corr(merged["LAS_itin_ga"])
            mean_ratio = (merged["ops_general_aviation"] / merged["LAS_itin_ga"]).mean()
            print(f"  GA ops cross-check vs FAA OPSNET LAS_itin_ga: n={len(merged)} months, "
                  f"corr={corr:.3f}, mean(own/OPSNET) ratio={mean_ratio:.2f}")
    else:
        print("  data/opsnet_monthly.csv not found (owned by another job) -- skipped GA cross-check.")


if __name__ == "__main__":
    import sys
    if "--redate-only" in sys.argv:
        redate_existing()
    else:
        out_df = build()
        out_df["public_date_adj"] = np.where(
            out_df["public_date_source"].astype(str).str.startswith("pdf_metadata_creation_date"),
            "pdf_creation_plus_2_business_days", "")
        out_df.to_csv(OUT_CSV, index=False)
        validate(out_df)
