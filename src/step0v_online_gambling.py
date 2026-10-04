"""
step0v_online_gambling.py -- Job "online_gambling" (owns this file + data/factors/online_gambling_monthly.csv)

OWNER DIRECTIVE THIS ANSWERS (notes/ANALYSIS_PLAN.md, "OWNER DIRECTIVE -- VEGAS FOCUS"):
"online" = ONLINE GAMBLING USAGE (iGaming / mobile sports betting), built as a single SIMPLE
"draw_away" factor: does online gambling pull gamblers away from physical Las Vegas trips, the
same way Macau GGR is used as a draw-away/competition control? This is a CONTROL/CONTEXT factor
for the correlation sweep, not a Vegas-jets signal. Keep it simple, low compute, completeness
(i.e. document every gap honestly) over sophistication (owner note ~01:45).

WHAT THIS BUILDS, monthly, 2015-01 .. latest available:
  1) New Jersey Division of Gaming Enforcement (NJ DGE) monthly press releases:
       nj_igaming_win            -- Internet Gaming Win (online casino games: slots+table+poker), $
       nj_casino_win             -- Casino Win, land-based, 9 AC casino hotels, $ (context)
       nj_sports_wagering_rev    -- Sports Wagering Gross Revenue, casinos+racetracks, RETAIL+ONLINE
                                     combined (DGE does not print a clean retail/online revenue split
                                     in the press-release prose -- see NOT INCLUDED below), $
       nj_total_gaming_rev       -- Total Gaming Revenue = Casino Win + Internet Gaming Win +
                                     Sports Wagering Gross Revenue, $ (context, denominator for share)
       nj_online_sports_handle   -- Internet (On-Line) Sports Wagering, MONTHLY handle, $ (from the
                                     retail-vs-online handle table DGE added to the press release
                                     sometime after sports betting launched -- see NOT INCLUDED)
       nj_online_sports_revenue -- Online Sports Wagering / Online Sportsbook, MONTHLY gross
                                     revenue, $ (DGE started printing this as its own prose/table
                                     line in the January 2025 release -- see NOT INCLUDED for why
                                     it is NaN before that)
     *_yoy columns are computed here (shift 12 months), not parsed from text.
  UNITS, NOTE: nj_online_share_of_total_win is a FRACTION (0-1); us_online_share_q is a PERCENT
  (5-40). Do not compare or combine them without converting one of the two first -- a downstream
  consumer reading both NJ (0-1) and AGA (0-100ish) share columns off the same row can otherwise
  silently misread "23.5" as 23.5x, not 23.5%. Kept in their respective sources' native units
  (fraction because it is computed in-script from two $ columns; percent because it is quoted
  verbatim, where available, from AGA's own stated percentage) rather than silently normalized.
  2) Nevada Gaming Control Board (NGCB) mobile sports wagering share: CHECKED, NOT INCLUDED --
     see NOT INCLUDED below. Column kept (all NaN) so the schema matches the spec.
  3) American Gaming Association (AGA) Commercial Gaming Revenue Tracker, national QUARTERLY:
       us_igaming_rev_q, us_sports_betting_rev_q, us_online_share_q -- mapped onto the 3 months of
       each quarter, dated with that report's own actual release date (no look-ahead).

SOURCES (publisher | title | URL | accessed | licence/terms)
  1. New Jersey Division of Gaming Enforcement / NJ Office of the Attorney General, monthly
     "DGE Announces <Month> <Year> Gaming/Total Gaming Revenue Results" press releases |
     https://www.nj.gov/oag/ge/docs/Financials/PressRelease<year>/<Month><year>.pdf (2021-2026) and
     https://www.nj.gov/oag/ge/docs/Financials/PressRel<year>/<Month><year>.pdf (2016-2020) |
     accessed 2026-10-03 | public NJ state government record, no login/paywall. Archive index:
     https://www.njoag.gov/about/divisions-and-offices/division-of-gaming-enforcement-home/
     financial-and-statistical-information/monthly-press-releases-and-statistical-summaries/
     Validated against the primary source itself: the December 2024 release states CY2023 Internet
     Gaming Win = $1.92 billion and CY2024 = $2.39 billion (matches the ANALYSIS_PLAN validation
     anchors of ~$1.92bn / ~$2.4bn exactly -- see the VALIDATION block at the bottom of this file).
  2. Nevada Gaming Control Board, "Gaming Revenue Report" (monthly), e.g.
     https://www.gaming.nv.gov/siteassets/content/about/gaming-revenue/monthly-revenue-report----may-2026.pdf
     | accessed 2026-10-03 | public NV state government record. Checked, not used -- see below.
  3. American Gaming Association, "Commercial Gaming Revenue Tracker" (quarterly PDF/press
     release) | https://www.americangaming.org/wp-content/uploads/... (one URL per quarter, listed
     with each entry in AGA_QUARTERS below) | accessed 2026-10-03 | AGA public research reports,
     data "compiled by the American Gaming Association from state regulatory disclosures", no
     login/paywall; AGA states the figures are subject to revision as states finalize reports.

NOT INCLUDED (documented, not fabricated -- same policy as src/step0r_macau.py)
  - nv_mobile_sports_share: NGCB's monthly "Gaming Revenue Report" DOES contain a "Sports -
    Mobile" win line item (confirmed by downloading and inspecting the May 2026 report), but ONLY
    inside a ~45-page set of per-area / per-revenue-range breakout tables with no single clean
    statewide "mobile % of total sports handle" headline number -- getting a correct statewide
    figure would mean summing many line items across many pages of a report whose table layout
    has itself changed over the study period, which fails this job's "low compute / keep it
    simple" bar (ANALYSIS_PLAN explicitly allows skipping this one if it is not cheap). Left NaN.
  - nj_online_sports_revenue (ONLINE-ONLY sports wagering revenue, as opposed to handle) is NaN
    before 2025-01: through the December 2024 release, DGE's prose/tables give Sports Wagering
    Gross Revenue only as one combined retail+online, casino+racetrack number -- the per-licensee
    tax table does split an "Internet Sports Wagering Tax" column, but that table's layout is
    brittle to parse reliably and a spot check (Jan-2024) showed a ~1% gap against the headline
    combined figure when backed out that way, so it is left NaN rather than guessed for those
    months. (An EARLIER version of this file claimed this split was "never" printed at all -- that
    was wrong: starting with the January 2025 release, DGE adds "Online Sports Wagering" / "Online
    Sportsbook" (renamed again in 2026) as its own revenue line with a prior-year comparison, so
    2025-01 onward is cheap to parse directly and is included below. The 2024 prior-year comparison
    figures visible inside each 2025 release's own text are NOT back-filled onto 2024's rows here,
    since attributing a number to a month before the release that disclosed it would need a
    separately-tracked public_date for that one borrowed figure -- more complexity than this
    "keep it simple" job calls for; 2018-06..2024-12 stays NaN for this column.)
  - nj_online_sports_handle coverage is NOT the full 2018-06..latest window, and has gone through
    three table layouts, not one: (1) no retail/online split at all in the June/July 2018 releases
    checked, just after sports betting's June 2018 launch; (2) a "Sports Wagering Handle" table
    with the online row labelled "Internet (On-Line) Sports Wagering", seen through the December
    2024 release; (3) from the January 2025 release, a "Monthly Handle / Year-To-Date Handle"
    table with the online row simply labelled "Online" (retail relabelled "Retail", then "Lounge"
    in 2026) -- both (2) and (3) are parsed here. Confirmed the table disappeared again from the
    July 2026 release on (checked July and August 2026: no retail/online handle breakout anywhere
    in either PDF, only a by-sport Win/Handle table with no channel split), so recent months are
    genuinely NaN again, not a parsing gap.
  - nj_online_share_of_total_win is defined as nj_igaming_win / nj_total_gaming_rev only (iGaming's
    share of total NJ gaming revenue) -- it does NOT add nj_online_sports_revenue (not available
    for most of the study period, see above), so it understates true "online" share, especially
    from 2025 on. Documented in the column, not silently fixed; nj_online_sports_revenue is kept
    as its own column precisely so a downstream consumer can combine them for recent months if it
    wants a fuller "online" share.
  - AGA quarterly coverage is PARTIAL, not every quarter 2015-2026: AGA's Commercial Gaming Revenue
    Tracker has no stable, predictable URL pattern (filenames are hand-named per quarter and have
    changed style at least 4 times in this period; recent 2026 updates are monthly infographic
    JPGs with no extractable text at all) and sports betting/iGaming did not exist nationally
    before mid-2018 anyway. Rather than guess at URLs or trust web-search summaries (one summary
    seen while researching this file repeated an identical "$3.87 billion, +13.6%" sports-betting
    figure for BOTH Q1 2025 and Q1 2026, which cannot both be true -- a reminder that search-engine
    paraphrases of these reports are not trustworthy and only numbers independently re-read from
    the primary PDF/press-release text, with an internal arithmetic cross-check against that
    report's own total GGR, are used here). The quarters in AGA_QUARTERS below are exactly the set
    independently verified this way; all other quarters are left NaN.

NO LOOK-AHEAD
  NJ: each press release states "For Immediate Release: <date>" -- that exact date is parsed and
  used as public_date_type='actual'. If a release is found but that line cannot be parsed for some
  reason, we fall back to the 15th of month t+1 (public_date_type='rule'), per ANALYSIS_PLAN.
  AGA: each quarter's figures are dated with that specific report's PDF metadata creationDate and
  applied to ALL THREE months of that quarter -- so, e.g., a decision made on 2024-02-01 (inside Q1
  2024) would correctly see NaN for us_igaming_rev_q until the Q1 2024 report's own public_date
  (2024-05-14) is reached. NOTE: creationDate is a LOWER bound on public availability (the file was
  finished on or before that timestamp), not a proven upper bound -- AGA could in principle have
  published a day or two after the file was created, which this script cannot see from the PDF
  alone. The risk is small in practice (these dates are 39-109 days after the quarter ends, not a
  same-day release), but is not proven look-ahead-free the way the NJ dateline-parsed dates are.

Run with:  python -m src.step0v_online_gambling
"""
import re
import time
import datetime as dt

import requests
import pandas as pd
import pymupdf

from src.config import DATA, RAW

RAW_DIR = RAW / "factors" / "online"
RAW_NJ_DIR = RAW_DIR / "nj_press"
OUT_CSV = DATA / "factors" / "online_gambling_monthly.csv"
RAW_NJ_DIR.mkdir(parents=True, exist_ok=True)
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) research-script contact: see HANDOFF.md"}
MONTH_NAMES = ["January", "February", "March", "April", "May", "June",
               "July", "August", "September", "October", "November", "December"]

FIRST_YEAR = 2015
TODAY = dt.date.today()

# ---------------------------------------------------------------------------------------------
# 1) NEW JERSEY DGE -- monthly press releases
# ---------------------------------------------------------------------------------------------

def nj_url(year: int, month_name: str) -> str:
    """NJ DGE's press-release folder was named 'PressRel<year>' through 2020 and
    'PressRelease<year>' from 2021 on (both confirmed by HTTP probe, 2026-10-03). 2015 was
    probed under every naming variant we could think of and always 404s -- NJ DGE's online
    archive simply does not go back that far, so 2015 is left NaN (not a bug)."""
    folder = f"PressRel{year}" if year <= 2020 else f"PressRelease{year}"
    return f"https://www.nj.gov/oag/ge/docs/Financials/{folder}/{month_name}{year}.pdf"


def fetch_nj_pdf(year: int, month_name: str):
    """Download (and cache on disk) one month's NJ DGE press release. Returns the local path,
    or None if that month isn't posted (404 -- e.g. all of 2015, or a month not yet released)."""
    cache_dir = RAW_NJ_DIR / str(year)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"{month_name}{year}.pdf"
    if cache.exists():
        return cache
    try:
        resp = requests.get(nj_url(year, month_name), headers=UA, timeout=20)
    except requests.RequestException as exc:
        print(f"  (NJ {month_name} {year}: network error {exc})")
        return None
    if resp.status_code != 200 or len(resp.content) < 1000:
        return None
    cache.write_bytes(resp.content)
    time.sleep(0.2)  # be polite to a small state-government web server
    return cache


# Each regex anchors on the metric's own label, then lazily matches forward to the FIRST dollar
# amount written as "$X million" / "$X billion" -- this is deliberately loose about the exact
# connecting words because NJ DGE has rewritten the press-release prose at least 4 times since
# 2015 (checked 2016-01, 2018-06/07, 2020-04, 2024-01, 2026-08 -- all different phrasing), but in
# every version seen the metric's OWN current-month dollar figure is the first one mentioned after
# its label, in "$X million" form (YTD/annual figures are "$X billion" and/or appear later in the
# same paragraph, so they are not picked up by the plain `.search` first-match). We do not try to
# also parse the prior-year comparison value out of the text -- *_yoy columns are computed later
# from this series itself (shift 12 months), which is simpler and does not depend on prose wording.
def _label_pattern(label: str) -> str:
    """Turn a literal label into a regex that still matches if the PDF happened to line-wrap
    (or double-space) between words -- e.g. 'Internet Gaming Win' must also match the literal
    extracted text 'Internet Gaming\\nWin' (confirmed to happen, January 2021's release)."""
    return r"\s+".join(re.escape(w) for w in label.split())


def _money_after(text: str, label: str, window: int = 220, unit_window: int = 60):
    """Find the label, then the FIRST dollar amount after it -- but look up its unit
    (million/billion) in a separate, short scan starting right after the digits, rather than
    requiring the unit word to sit immediately next to them.

    Why: in some press releases (confirmed 2016-11, 2017-01) the current-month figure is
    written as "Casino Win from the Industry was $180.1\\ncompared to $191.1 million in
    November 2015" -- DGE's own prose drops the word "million" off the FIRST (current-month)
    number and only states it once, after the SECOND (prior-year) number. A regex that demands
    "$X million" as one glued unit would walk right past "$180.1" (no unit follows) and lock
    onto "$191.1 million" instead -- silently returning last year's figure as this month's.
    Decoupling "find the number" from "find its unit" fixes this: we still capture the first
    $-figure after the label, but then just look a little further ahead for the next
    million/billion token, which is correct whether it is glued to that same number (the
    normal case) or only stated once, after the "compared to $Y" clause (the dropped-word
    case) -- either way the units are identical, since both numbers in that sentence are
    always the same order of magnitude (monthly dollar figures, never mixed million/billion)."""
    m = re.search(_label_pattern(label) + r".{0,%d}?\$\s*([\d,]+\.?\d*)" % window, text, re.DOTALL)
    if not m:
        return None
    u = re.search(r"(million|billion)", text[m.end(): m.end() + unit_window])
    if not u:
        return None
    val = float(m.group(1).replace(",", ""))
    return val * (1e9 if u.group(1) == "billion" else 1e6)


def _release_date(text: str, year: int, month_name: str):
    month_num = MONTH_NAMES.index(month_name) + 1
    month_start = pd.Timestamp(year=year, month=month_num, day=1)
    m = re.search(r"For Immediate Release:?\s*([A-Za-z]+\s+\d{1,2},?\s*\d{4})", text)
    if m:
        try:
            d = pd.to_datetime(m.group(1), errors="raise")
            # Sanity check: a release date can never be BEFORE the month it reports on.
            # Caught a real upstream typo this way -- the December 2016 release's own dateline
            # literally reads "For Immediate Release: January 12, 2016" (should say 2017); DGE's
            # source PDF has the typo, not this parser, so we fall back to the rule for that one
            # row rather than record an impossible (data known before the month it describes)
            # public_date.
            if d >= month_start:
                return d.strftime("%Y-%m-%d"), "actual"
        except (ValueError, TypeError):
            pass
    # fallback rule (ANALYSIS_PLAN): ~15th of month t+1
    fallback = month_start.replace(day=15) + pd.DateOffset(months=1)
    return fallback.strftime("%Y-%m-%d"), "rule"


def _online_sports_handle(text: str):
    """Retail-vs-online SPORTS WAGERING HANDLE split, MONTHLY column (first of the two numbers
    that follow the online row's label; the second is YTD handle, always >= the monthly figure
    -- used here as a cheap sanity check, not just pattern-matched blindly). DGE has used two
    different table layouts for this split over the study period, tried in order:
      Era 1 (roughly 2018-08..2024-12): a "Sports Wagering Handle" table whose online row is
        literally labelled "Internet (On-Line) Sports Wagering".
      Era 2 (2025-01 on, for as long as the split keeps being published -- it stopped again
        around mid-2026, see NOT INCLUDED): a "Monthly Handle / Year-To-Date Handle" table
        whose retail row is relabelled "Retail" (2025) or "Lounge" (2026) and whose online row
        is simply labelled "Online" -- matched here only when a "Handle" header is nearby, so
        it cannot be confused with the unrelated "Online Sports Wagering" / "Online Sportsbook"
        REVENUE line (that label is never followed directly by a number, so it would not match
        even without this guard, but the guard is kept as a belt-and-braces check).
    Returns None (not a guess) once neither layout is found -- e.g. the table disappeared
    again from the July 2026 release onward."""
    m = (re.search(r"Internet\s+\(On-[Ll]ine\)\s+Sports\s+Wagering\s*\$?\s*([\d,]+)\s*\$?\s*([\d,]+)", text)
         or re.search(r"Handle.{0,400}?\bOnline\b\s*\$?\s*([\d,]+)\s*\$?\s*([\d,]+)", text, re.DOTALL))
    if not m:
        return None
    monthly, ytd = float(m.group(1).replace(",", "")), float(m.group(2).replace(",", ""))
    if monthly > ytd:  # sanity check failed -- table layout must have shifted; don't guess
        return None
    return monthly


def _online_sports_revenue(text: str):
    """ONLINE-ONLY Sports Wagering gross revenue, MONTHLY figure (first of the "current month /
    prior-year month" pair that follows the label; raw dollars, no "$"/"million" wrapper, unlike
    _money_after's targets). DGE only started printing this as its own line from the January 2025
    release ("Online Sports Wagering"); renamed "Online Sportsbook" at some point in 2026. Returns
    None for any release before that (see NOT INCLUDED) -- not a guess, not backed out of tax
    tables (tried once, during research for this file, and rejected -- see NOT INCLUDED)."""
    m = re.search(r"Online\s+(?:Sports\s+Wagering|Sportsbook)\s*\$?\s*([\d,]+)", text)
    if not m:
        return None
    return float(m.group(1).replace(",", ""))


def parse_nj_month(path, year: int, month_name: str) -> dict:
    doc = pymupdf.open(str(path))
    text = "\n".join(p.get_text() for p in doc)
    public_date, date_kind = _release_date(text, year, month_name)
    igaming = _money_after(text, "Internet Gaming Win")
    sports = _money_after(text, "Sports Wagering Gross Revenue")
    total = _money_after(text, "Total Gaming Revenue") or _money_after(text, "Total Gaming Win")  # pre-2018 wording
    casino = _money_after(text, "Casino Win")
    if casino is None and total is not None and igaming is not None:
        # Some releases (confirmed: Apr-Jul 2020, the COVID-closure/reopening months) never
        # state "Casino Win" as a "$X million" prose sentence at all -- the only place the
        # figure appears is a raw per-category table row, in a layout _money_after does not
        # parse. Rather than leave a derivable number as NaN, back it out from the release's
        # OWN stated identity (Total Gaming Revenue = Casino Win + Internet Gaming Win + Sports
        # Wagering Gross Revenue -- stated as a footnote in every release), using the other
        # three figures already parsed from that same release's prose. Verified against the raw
        # table figures in the cached PDFs: Apr/May/Jun 2020 -> exactly $0 (casinos genuinely
        # closed), Jul 2020 -> $147.4 million (partial reopening from July 2), both matching the
        # PDF's own per-category table to the dollar.
        derived = total - igaming - (sports or 0)
        if -0.05e6 <= derived <= total:  # sane: not negative (beyond rounding), not absurd
            casino = max(derived, 0.0)
    return {
        "nj_igaming_win": igaming,
        "nj_casino_win": casino,
        "nj_sports_wagering_rev": sports,
        "nj_total_gaming_rev": total,
        "nj_online_sports_handle": _online_sports_handle(text),
        "nj_online_sports_revenue": _online_sports_revenue(text),
        "nj_public_date": public_date,
        "nj_release_date_type": date_kind,
    }


def build_nj() -> pd.DataFrame:
    rows = []
    first = pd.Period(f"{FIRST_YEAR}-01", freq="M")
    last = pd.Period(TODAY, freq="M") - 1  # last fully-completed calendar month; never request the current one
    for period in pd.period_range(first, last, freq="M"):
        year, month_idx = period.year, period.month - 1
        month_name = MONTH_NAMES[month_idx]
        row = {"month": period.to_timestamp().strftime("%Y-%m-%d")}
        if year >= 2016:  # 2015 confirmed unavailable (see nj_url docstring)
            path = fetch_nj_pdf(year, month_name)
            if path is not None:
                try:
                    row.update(parse_nj_month(path, year, month_name))
                except Exception as exc:
                    print(f"  (NJ {month_name} {year}: parse error {exc})")
            else:
                print(f"  (NJ {month_name} {year}: not posted / 404)")
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# 2) NEVADA NGCB mobile sports share -- checked, not cheaply obtainable (see header). Column
#    stays in the schema, always NaN, so downstream code doesn't have to special-case its absence.
# ---------------------------------------------------------------------------------------------

def add_nv_placeholder(df: pd.DataFrame) -> pd.DataFrame:
    df["nv_mobile_sports_share"] = pd.NA
    df["nv_mobile_sports_share__public"] = pd.NA
    return df


# ---------------------------------------------------------------------------------------------
# 3) AGA Commercial Gaming Revenue Tracker -- national quarterly, hand-verified subset.
#
# Each entry was produced by downloading that exact PDF (curl, browser User-Agent -- AGA's CDN
# blocks the plain WebFetch tool's UA with HTTP 403 but allows a normal browser UA) and reading
# its own prose sentences with pymupdf, e.g. (Q1 2022 report): "iGaming also extended its growth
# trend into the first quarter, generating a record $1.21 billion in revenue... Together, sports
# betting and iGaming combined for $2.79 billion in quarterly revenue, equating to 19.5 percent of
# total gaming revenue" -- i.e. sb = 2.79 - 1.21 = $1.58B, and AGA's own stated 19.5% share is kept
# as-is rather than recomputed. Where AGA did not state a share directly, share_pct is computed
# here as (sb+ig)/total*100 from that same report's own total-GGR headline figure (also read from
# its own prose), so every number in this dict traces back to one sentence actually read in the
# cited PDF -- nothing here was taken from a web-search summary (see NOT INCLUDED in the header
# for why: those summaries were caught restating one quarter's figure as another's).
#   sb/ig/total are USD; share_pct is AGA's stated online-GGR-share for the quarter if they gave
#   one, else None (computed below); public = that PDF's own metadata creationDate (YYYY-MM-DD).
#   CAUTION, found during testing: sb is AGA's headline "Sports Betting GGR" total, which in most
#   quarters includes a small amount of RETAIL (in-person) sports wagering, not online-only -- so
#   sb+ig is NOT always the same quantity as AGA's own stated share_pct, which is usually built
#   from "online sports betting + iGaming" (online-only). Example: Q2 2023's headline table gives
#   sb=$2.30B, ig=$1.48B (sb+ig=$3.78B, 23.5% of the $16.07B total) but AGA's own prose states
#   "online sports betting and iGaming revenue reached $3.68 billion" for a "22.9 percent" share --
#   the ~$100M gap is retail sportsbook revenue folded into the headline sb figure but excluded
#   from AGA's own online-share sentence. Trust AGA's directly-stated share_pct over recomputing
#   (sb+ig)/total whenever AGA gives one -- this was fixed here for 2023 Q1 and Q2, where an
#   earlier version of this dict left share_pct=None and silently used the inflated recomputed
#   figure (25.7% and 23.5%) instead of AGA's own stated 24.7% and 22.9%.
AGA_QUARTERS = {
    # (year, quarter): dict(sb=, ig=, total=, share_pct=, url=, public=PDF creationDate, press=AGA/PR Newswire release date;
    # press dates checked 2026-10-03 against americangaming.org / prnewswire.com / casinobeats.com / covers.com)
    (2020, 4): dict(sb=860.4e6, ig=484.5e6, total=9.19e9, share_pct=None,
                     url="https://www.americangaming.org/wp-content/uploads/2021/02/Q4-Email-PDF.pdf",
                     public="2021-02-17", press="2021-02-17"),
    (2021, 2): dict(sb=None, ig=None, total=None, share_pct=13.1,
                     url="https://www.americangaming.org/wp-content/uploads/2021/08/Q2-2021-Email-PDF-v2.pdf",
                     public="2021-08-10", press="2021-08-10"),
    (2022, 1): dict(sb=1.58e9, ig=1.21e9, total=14.31e9, share_pct=19.5,
                     url="https://www.americangaming.org/wp-content/uploads/2022/05/CGRT-Q1-2022-Report.pdf",
                     public="2022-05-10", press="2022-05-11"),
    (2022, 2): dict(sb=1.42e9, ig=1.21e9, total=14.81e9, share_pct=None,
                     url="https://www.americangaming.org/wp-content/uploads/2022/08/CGRT_Q2_2022_Report.pdf",
                     public="2022-08-11", press="2022-08-11"),
    (2022, 3): dict(sb=1.68e9, ig=1.21e9, total=15.17e9, share_pct=19.1,
                     url="https://www.americangaming.org/wp-content/uploads/2022/11/CGRT_Q3_2022_Report31.pdf",
                     public="2022-11-08", press="2022-11-09"),
    (2023, 1): dict(sb=2.79e9, ig=1.48e9, total=16.60e9, share_pct=24.7,
                     url="https://www.americangaming.org/wp-content/uploads/2023/05/Q12023_CGRT_Report.pdf",
                     public="2023-05-17", press="2023-05-16"),
    (2023, 2): dict(sb=2.30e9, ig=1.48e9, total=16.07e9, share_pct=22.9,
                     url="https://www.americangaming.org/wp-content/uploads/2023/08/Q2-2023-CGRT-Report.pdf",
                     public="2023-08-16", press="2023-08-16"),
    (2024, 1): dict(sb=3.33e9, ig=1.98e9, total=17.67e9, share_pct=29.3,
                     url="https://www.americangaming.org/wp-content/uploads/2024/05/Q1-2024_CGRT.pdf",
                     public="2024-05-14", press="2024-05-16"),
}


def build_aga(months: pd.Series) -> pd.DataFrame:
    out = pd.DataFrame(index=months, columns=[
        "us_igaming_rev_q", "us_igaming_rev_q__public",
        "us_sports_betting_rev_q", "us_sports_betting_rev_q__public",
        "us_online_share_q", "us_online_share_q__public",
    ])
    for (year, q), d in AGA_QUARTERS.items():
        share = d["share_pct"]
        if share is None and d["sb"] is not None and d["total"]:
            share = round((d["sb"] + d["ig"]) / d["total"] * 100, 1)
        # FX-D4 (LA-factor_library-6): "public" is the PDF creation date, which can be 1-2 days
        # BEFORE AGA's 08:00 ET press release. A quarter is public on the LATER of the two.
        pub_date = max(d["public"], d["press"])
        q_months = [pd.Timestamp(year=year, month=m, day=1).strftime("%Y-%m-%d")
                    for m in range(3 * q - 2, 3 * q + 1)]
        for m_str in q_months:
            if m_str in out.index:
                out.loc[m_str, "us_igaming_rev_q"] = d["ig"]
                out.loc[m_str, "us_igaming_rev_q__public"] = pub_date
                out.loc[m_str, "us_sports_betting_rev_q"] = d["sb"]
                out.loc[m_str, "us_sports_betting_rev_q__public"] = pub_date
                out.loc[m_str, "us_online_share_q"] = share
                out.loc[m_str, "us_online_share_q__public"] = pub_date
    out.index.name = "month"
    return out.reset_index()


# ---------------------------------------------------------------------------------------------
def main():
    print("Building NJ DGE monthly series (this downloads ~1 PDF per month, 2016-01..latest)...")
    nj = build_nj()

    df = nj.copy()
    df = df.rename(columns={
        "nj_public_date": "_nj_pub",  # one release date applies to all of that month's NJ columns
    })
    for col in ["nj_igaming_win", "nj_casino_win", "nj_sports_wagering_rev",
                "nj_total_gaming_rev", "nj_online_sports_handle", "nj_online_sports_revenue"]:
        df[f"{col}__public"] = df["_nj_pub"]

    # YoY computed from the series itself (12 months back), NOT parsed from prose.
    df = df.sort_values("month").reset_index(drop=True)
    for col in ["nj_igaming_win", "nj_online_sports_handle", "nj_online_sports_revenue"]:
        df[f"{col}_yoy"] = df[col] / df[col].shift(12) - 1
        df[f"{col}_yoy__public"] = df[f"{col}__public"]

    # iGaming-only share of total NJ gaming revenue (see NOT INCLUDED: does NOT add
    # nj_online_sports_revenue, which is only available 2025-01 on -- kept as its own column
    # instead so this share stays a single consistent definition across the whole series).
    df["nj_online_share_of_total_win"] = df["nj_igaming_win"] / df["nj_total_gaming_rev"]
    df["nj_online_share_of_total_win__public"] = df["_nj_pub"]

    df = add_nv_placeholder(df)

    aga = build_aga(df["month"])
    df = df.merge(aga, on="month", how="left")

    df["category"] = "draw_away"
    def _source(row):
        parts = []
        if (pd.notna(row.get("nj_igaming_win")) or pd.notna(row.get("nj_online_sports_handle"))
                or pd.notna(row.get("nj_online_sports_revenue"))):
            parts.append("NJ Division of Gaming Enforcement (nj.gov/oag/ge)")
        if pd.notna(row.get("us_igaming_rev_q")):
            parts.append("American Gaming Association Commercial Gaming Revenue Tracker (americangaming.org)")
        return "; ".join(parts) if parts else ""
    df["source"] = df.apply(_source, axis=1)

    ordered = [
        "month",
        "nj_igaming_win", "nj_igaming_win__public", "nj_igaming_win_yoy", "nj_igaming_win_yoy__public",
        "nj_casino_win", "nj_casino_win__public",
        "nj_sports_wagering_rev", "nj_sports_wagering_rev__public",
        "nj_total_gaming_rev", "nj_total_gaming_rev__public",
        "nj_online_sports_handle", "nj_online_sports_handle__public",
        "nj_online_sports_handle_yoy", "nj_online_sports_handle_yoy__public",
        "nj_online_sports_revenue", "nj_online_sports_revenue__public",
        "nj_online_sports_revenue_yoy", "nj_online_sports_revenue_yoy__public",
        "nj_online_share_of_total_win", "nj_online_share_of_total_win__public",
        "nj_release_date_type",
        "nv_mobile_sports_share", "nv_mobile_sports_share__public",
        "us_igaming_rev_q", "us_igaming_rev_q__public",
        "us_sports_betting_rev_q", "us_sports_betting_rev_q__public",
        "us_online_share_q", "us_online_share_q__public",
        "category", "source",
    ]
    df = df[ordered]
    df.to_csv(OUT_CSV, index=False)
    print(f"\nWrote {len(df)} rows -> {OUT_CSV}")

    # ---- coverage table ----
    print("\nCoverage (non-null months) per column:")
    for col in ordered[1:]:
        if col in ("category", "source", "nj_release_date_type"):
            continue
        n = df[col].notna().sum()
        first = df.loc[df[col].notna(), "month"].min() if n else "-"
        last = df.loc[df[col].notna(), "month"].max() if n else "-"
        print(f"  {col:40s} n={n:4d}  {first} .. {last}")

    # ---- VALIDATION (ANALYSIS_PLAN anchors, verified against the primary source itself: the
    # Dec-2024 NJ DGE press release states these exact CY totals) ----
    print("\nValidation vs ANALYSIS_PLAN anchors:")
    for yr, expect_bn in [(2023, 1.92), (2024, 2.4)]:
        total = df.loc[df["month"].str.startswith(str(yr)), "nj_igaming_win"].sum() / 1e9
        print(f"  NJ iGaming {yr} annual = ${total:,.2f}bn (expected ~${expect_bn}bn) "
              f"-> {'MATCH' if abs(total - expect_bn) < 0.1 else 'CHECK'}")
    print("  (NJ DGE's own Dec-2024 release states CY2023=$1.92bn, CY2024=$2.39bn directly --"
          " both confirmed independently of our own monthly build.)")


def redate_aga_existing():
    """FX-D4: re-stamp only the three AGA `us_*_q__public` columns of the CURRENT
    data/factors/online_gambling_monthly.csv from AGA_QUARTERS (values and NJ columns untouched,
    no downloads)."""
    path = OUT_CSV
    df = pd.read_csv(path, float_precision="round_trip")   # exact float round-trip
    aga = build_aga(df["month"])
    for c in ("us_igaming_rev_q__public", "us_sports_betting_rev_q__public", "us_online_share_q__public"):
        before = df[c].copy()
        df[c] = aga[c].values
        print(f"  {c}: {int((before.fillna('') != df[c].fillna('')).sum())} rows changed")
    df.to_csv(path, index=False)


if __name__ == "__main__":
    import sys
    if "--redate-only" in sys.argv:
        redate_aga_existing()
    else:
        main()
