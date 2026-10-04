"""
step0y_online_exposure.py  --  JOB "regime_data"  (pre-registered decision D39, notes/ANALYSIS_PLAN.md
'REGIME + ONLINE-OFFSET PRE-REGISTRATION', item O1).   Owns ONLY: this file and data/regime/*

QUESTION (owner): casinos lost in-person revenue in COVID but gained online gambling, so it was not a
complete loss.  The jets signal measures IN-PERSON Las Vegas demand, so each operator's online share of
gaming revenue is a "dock" on that signal.  This file measures that share from SEC filings, stamped with the
FILING DATE (the date the number became public), with no parameters fitted.

WHAT THIS BUILDS  (data/regime/, nothing public after 2024-12-31 is used by the as-of tables, D20)
  online_exposure.csv           one row per operator and period (fiscal year; quarter where easy):
                                online gaming revenue, total gaming revenue, online share, in-person share,
                                source filing (EDGAR URL + accession number) and filing date for each piece
  online_exposure_facts.csv     the long "ledger" behind it: every single number with its own source + date
  in_person_share_daily.csv     in_person_share = 1 - online_share for each operator and CALENDAR DAY,
                                forward-filled from filing dates (no look-ahead)
  national_online_context.csv   NJ iGaming share of NJ gaming win (NJ DGE) and AGA national online share
  online_offset_summary.csv     how much of the COVID in-person revenue loss online revenue offset
  sec_filings_used.csv          every SEC filing read (operator, form, filing date, accession, URL)

DEFINITIONS (per operator, per period; US dollars)
  gaming revenue (denominator) = consolidated "Casino" (BYD: "Gaming") revenue line of the income statement
                                 PLUS online revenue that is NOT inside that line (equity-method BetMGM for
                                 MGM; Wynn Interactive, which Wynn books under "Entertainment, retail and other";
                                 Boyd's separate "Online" line).
  online revenue (numerator)   = MGM: 50% of BetMGM net revenue (an equity-method JV, so MGM's own statements
                                 show only its share of the loss) plus MGM's consolidated LeoVegas (MGM Digital)
                                 when a full-year figure had been disclosed
                                 CZR: Caesars Digital segment net revenue (it contains retail sportsbook too)
                                 WYNN: Wynn Interactive segment net revenue (2020-2023)
                                 BYD: "Online" segment / revenue line (first reported in 2023, restated back to
                                 2021); the 5% FanDuel equity stake is NOT revenue and is noted separately
                                 RRR: none (its filings call online operators competitors)
  online share                 = online revenue / gaming revenue          in-person share = 1 - online share
  Not disclosed -> the number is missing (NaN) and the as-of table uses 0% online with the flag
  "online_not_disclosed"; we never invent a figure.

WHY NOT ONE UNIFORM TAG?  Every company labels its online business differently, and several only began
reporting it years later (restating earlier years).  Each number therefore carries the date of the FIRST
filing that showed it; later restatements are kept as extra columns, never used earlier (no look-ahead).

NON-SEC EXCEPTION (documented): MGM's own filings (10-K, 10-Q, 8-K earnings releases 2019-2025, all scanned)
never state BetMGM's revenue - only MGM's share of BetMGM's loss.  BetMGM's net revenue is therefore taken
from the joint BetMGM / Entain announcements (source_type = company_release, not SEC), each dated by its own
release time.  All other numbers are from SEC EDGAR.

SEC ACCESS: sec.gov asks every script to identify itself; the User-Agent below names the project and a
placeholder contact (no personal address is sent).  Requests are paced at 4 per second (SEC limit: 10).

SOURCES (publisher | title | URL | accessed 2026-10-03)
  U.S. Securities and Exchange Commission | EDGAR submissions API and filing documents (10-K, 10-Q)
      | https://data.sec.gov/submissions/CIK##########.json  and  https://www.sec.gov/Archives/edgar/data/...
      | public record; per-filing URLs and accession numbers are in the output files
  BetMGM LLC / Entain plc / MGM Resorts International | BetMGM business updates and Entain results
      | URLs listed in BETMGM below
  New Jersey Division of Gaming Enforcement | monthly press releases  (via data/factors/online_gambling_monthly.csv)
  American Gaming Association | Commercial Gaming Revenue Tracker (via the same file)

Run from the project root:   python -m src.step0y_online_exposure            (uses cached downloads)
                             python -m src.step0y_online_exposure --collect   (download + parse SEC filings first)
"""

import json
import os
import re
import sys
import time
import warnings
import datetime as dt

import numpy as np
import pandas as pd
import requests
from lxml import etree

from src.config import DATA, DEV_END, RAW_WEB

OUT_DIR = DATA / "regime"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEC_DIR = RAW_WEB / "regime" / "sec"          # cached downloads (gitignored)
FACTS_DIR = SEC_DIR / "facts"                  # compact parsed facts, one csv per filing
SEC_DIR.mkdir(parents=True, exist_ok=True)
FACTS_DIR.mkdir(parents=True, exist_ok=True)

ACCESSED = "2026-10-03"
SEC_UA = {"User-Agent": "casino-jets-backtest research contact@example.org", "Accept-Encoding": "gzip, deflate"}
SEC_PAUSE = 0.25                                # seconds between SEC requests
FIRST_FILING_DATE = "2019-01-01"                # FY2018 10-Ks (filed Feb-Mar 2019) and everything after
LAST_FILING_DATE = "2025-03-31"                 # FY2024 10-Ks; rows public after DEV_END are flagged, not used as-of

# operator -> (CIK, ticker).  CZR's CIK is the former Eldorado Resorts (renamed after the 2020 merger).
OPERATORS = {"MGM": 789570, "CZR": 1590895, "WYNN": 1174922, "BYD": 906553, "RRR": 1653653}

# =================================================================================== 1. EDGAR helpers


def sec_get(url, tries=5):
    """GET with the declared User-Agent, a pause, and retries (SEC answers 403/429 when you go too fast)."""
    last = None
    for k in range(tries):
        try:
            r = requests.get(url, headers=SEC_UA, timeout=180)
        except requests.RequestException as exc:
            last = exc
            time.sleep(3 * (k + 1))
            continue
        if r.status_code == 200 and len(r.content) > 0:
            time.sleep(SEC_PAUSE)
            return r
        last = f"HTTP {r.status_code} ({len(r.content)} bytes)"
        time.sleep(3 * (k + 1))
    raise RuntimeError(f"SEC download failed for {url}: {last}")


def list_filings(op):
    """All 10-K / 10-Q filings of an operator between FIRST_FILING_DATE and LAST_FILING_DATE (cached json)."""
    cik = OPERATORS[op]
    cache = SEC_DIR / f"submissions_{op}.json"
    if not cache.exists():
        cache.write_text(sec_get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").text, encoding="utf-8")
    sub = json.loads(cache.read_text(encoding="utf-8"))
    parts = [pd.DataFrame(sub["filings"]["recent"])]
    for f in sub["filings"].get("files", []):
        cp = SEC_DIR / f["name"]
        if not cp.exists():
            cp.write_text(sec_get(f"https://data.sec.gov/submissions/{f['name']}").text, encoding="utf-8")
        parts.append(pd.DataFrame(json.loads(cp.read_text(encoding="utf-8"))))
    df = pd.concat(parts, ignore_index=True)
    df = df[df["form"].isin(["10-K", "10-Q"])].copy()
    df = df[(df["filingDate"] >= FIRST_FILING_DATE) & (df["filingDate"] <= LAST_FILING_DATE)]
    df["operator"] = op
    df["cik"] = cik
    df["url"] = [filing_url(cik, a, d) for a, d in zip(df["accessionNumber"], df["primaryDocument"])]
    # acceptanceDateTime is UTC; show it in New York time (the moment the filing became public)
    acc = pd.to_datetime(df["acceptanceDateTime"], utc=True).dt.tz_convert("America/New_York")
    df["acceptance_ts_et"] = acc.dt.strftime("%Y-%m-%d %H:%M")
    return df.sort_values("filingDate").reset_index(drop=True)


def filing_url(cik, accession, doc):
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/{doc}"


def fetch_doc(op, row):
    """Download one filing's main document once; later runs read the cached copy."""
    path = SEC_DIR / f"{op}_{row['accessionNumber']}_{row['primaryDocument']}"
    if not path.exists() or path.stat().st_size == 0:
        path.write_bytes(sec_get(row["url"]).content)
    return path


# =================================================================================== 2. inline-XBRL facts
NS_IX = "http://www.xbrl.org/2013/inlineXBRL"
NS_XBRLI = "http://www.xbrl.org/2003/instance"
# the only axes we keep: product line, business segment, consolidation item (anything else is noise here)
KEEP_AXES = {"ProductOrServiceAxis", "StatementBusinessSegmentsAxis", "ConsolidationItemsAxis"}


def _read_contexts(root):
    """xbrli:context id -> (start, end, {axis: member}) for duration contexts."""
    contexts = {}
    for c in root.iter("{%s}context" % NS_XBRLI):
        per = c.find("{%s}period" % NS_XBRLI)
        st, en = per.find("{%s}startDate" % NS_XBRLI), per.find("{%s}endDate" % NS_XBRLI)
        if st is None or en is None:
            continue                                   # instants are not revenue
        dims = {}
        seg = c.find(".//{%s}segment" % NS_XBRLI)
        if seg is not None:
            for m in seg:
                dims[(m.get("dimension") or "").split(":")[-1]] = (m.text or "").strip().split(":")[-1]
        contexts[c.get("id")] = (st.text, en.text, dims)
    return contexts


def _fact_row(name, value, ctx):
    days = (pd.Timestamp(ctx[1]) - pd.Timestamp(ctx[0])).days + 1
    return dict(concept=name, value=value, start=ctx[0], end=ctx[1], days=days,
                dims=";".join(f"{k}={v}" for k, v in sorted(ctx[2].items())))


FACT_COLUMNS = ["concept", "value", "start", "end", "days", "dims"]


def ixbrl_revenue_facts(path):
    """Read an inline-XBRL filing and return every duration REVENUE fact whose dimensions are only product /
    segment / consolidation axes, as a DataFrame: concept, value (US dollars), start, end, days, dims."""
    parser = etree.XMLParser(recover=True, huge_tree=True)
    root = etree.fromstring(path.read_bytes(), parser)
    if root is None:
        return pd.DataFrame(columns=FACT_COLUMNS)
    contexts = _read_contexts(root)
    rows = []
    for f in root.iter("{%s}nonFraction" % NS_IX):
        name = f.get("name") or ""
        if "revenue" not in name.split(":")[-1].lower() or f.get("{http://www.w3.org/2001/XMLSchema-instance}nil") == "true":
            continue
        ctx = contexts.get(f.get("contextRef"))
        if ctx is None or not set(ctx[2]).issubset(KEEP_AXES):
            continue
        txt = "".join(f.itertext()).strip()
        digits = re.sub(r"[^\d.]", "", txt)
        value = float(digits) if digits else 0.0           # a dash is the filing's way of printing zero
        value *= 10 ** int(f.get("scale") or 0)
        if f.get("sign") == "-":
            value = -value
        rows.append(_fact_row(name, value, ctx))
    return pd.DataFrame(rows, columns=FACT_COLUMNS).drop_duplicates()


def instance_revenue_facts(path):
    """Same facts from the plain XBRL instance file the SEC extracts from an inline filing (<doc>_htm.xml).
    Used as a fallback when the main document cannot be downloaded (the SEC occasionally serves 0 bytes)."""
    parser = etree.XMLParser(recover=True, huge_tree=True)
    root = etree.fromstring(path.read_bytes(), parser)
    contexts = _read_contexts(root)
    rows = []
    for el in root.iter():
        ctx_id = el.get("contextRef")
        if ctx_id is None or not isinstance(el.tag, str):
            continue
        local = etree.QName(el).localname
        ctx = contexts.get(ctx_id)
        if "revenue" not in local.lower() or ctx is None or not set(ctx[2]).issubset(KEEP_AXES):
            continue
        try:
            value = float((el.text or "").strip())
        except ValueError:
            continue
        rows.append(_fact_row(f"{el.prefix}:{local}", value, ctx))
    return pd.DataFrame(rows, columns=FACT_COLUMNS).drop_duplicates()


def collect_facts(op, verbose=True):
    """Download (once) and parse every 10-K / 10-Q of an operator; cache the compact facts per filing.
    Returns the operator's facts DataFrame with the filing columns attached."""
    filings = list_filings(op)
    pieces = []
    for _, row in filings.iterrows():
        cache = FACTS_DIR / f"{op}_{row['accessionNumber']}.csv"
        if cache.exists():
            facts = pd.read_csv(cache, keep_default_na=False)
            facts["value"] = pd.to_numeric(facts["value"], errors="coerce")
        else:
            try:
                facts = ixbrl_revenue_facts(fetch_doc(op, row))
            except Exception as exc:
                # the main document is sometimes served empty: use the extracted XBRL instance of the same filing
                try:
                    inst = row["url"].rsplit(".", 1)[0] + "_htm.xml"
                    path = SEC_DIR / f"{op}_{row['accessionNumber']}_{inst.rsplit('/', 1)[-1]}"
                    if not path.exists() or path.stat().st_size == 0:
                        path.write_bytes(sec_get(inst).content)
                    facts = instance_revenue_facts(path)
                    print(f"  {op} {row['form']} {row['filingDate']}: main document unavailable ({exc}); read {path.name}")
                except Exception as exc2:
                    print(f"  {op} {row['form']} {row['filingDate']}: parse failed ({exc2})")
                    continue
            facts.to_csv(cache, index=False)
            if verbose:
                print(f"  {op} {row['form']} {row['filingDate']} {row['accessionNumber']}: {len(facts)} revenue facts")
        if len(facts):
            for c in ("accessionNumber", "form", "filingDate", "acceptance_ts_et", "reportDate", "url"):
                facts[c] = row[c]
            facts["operator"] = op
            pieces.append(facts)
    return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()


# =================================================================================== 3. first-disclosure facts
# Preferred XBRL revenue concepts, in order (a company may tag the same number with more than one).
CONCEPT_ORDER = ["RevenueFromContractWithCustomerExcludingAssessedTax",
                 "RevenueFromContractWithCustomerIncludingAssessedTax", "Revenues"]
# the XBRL 'dims' strings of the lines we need (axis=member;... sorted)
DIMS = {
    "total": "",
    "casino": "ProductOrServiceAxis=CasinoMember",
    "czr_digital": "ConsolidationItemsAxis=OperatingSegmentsMember;StatementBusinessSegmentsAxis=CaesarsDigitalMember",
    "czr_digital_casino": "ConsolidationItemsAxis=OperatingSegmentsMember;ProductOrServiceAxis=CasinoMember;StatementBusinessSegmentsAxis=CaesarsDigitalMember",
    "wynn_interactive": "ConsolidationItemsAxis=OperatingSegmentsMember;StatementBusinessSegmentsAxis=WynnInteractiveMember",
    "byd_online": "ProductOrServiceAxis=OnlineMember",
    "mgm_digital_casino": "ConsolidationItemsAxis=OperatingSegmentsMember;ProductOrServiceAxis=CasinoMember;StatementBusinessSegmentsAxis=MGMDigitalMember",
}
# (operator, metric) -> (DIMS key, role).  role tells the table builder how the number is used:
#   denominator = consolidated gaming (casino) revenue line          memo = shown, not used in the share
#   numerator = online revenue already inside that line              numerator_separate_line = online revenue booked
#   OUTSIDE that line (so it is added to the denominator as well)    numerator_equity = equity-method online revenue
LINES = {
    ("MGM", "gaming_line"): ("casino", "denominator"),
    ("MGM", "total_net_revenue"): ("total", "memo"),
    ("MGM", "mgm_digital_leovegas"): ("mgm_digital_casino", "numerator"),
    ("CZR", "gaming_line"): ("casino", "denominator"),
    ("CZR", "total_net_revenue"): ("total", "memo"),
    ("CZR", "online_segment"): ("czr_digital", "numerator"),
    ("CZR", "online_segment_casino_line"): ("czr_digital_casino", "memo"),
    ("WYNN", "gaming_line"): ("casino", "denominator"),
    ("WYNN", "total_net_revenue"): ("total", "memo"),
    ("WYNN", "online_segment"): ("wynn_interactive", "numerator_separate_line"),
    ("BYD", "gaming_line"): ("casino", "denominator"),
    ("BYD", "total_net_revenue"): ("total", "memo"),
    ("BYD", "online_segment"): ("byd_online", "numerator_separate_line"),
    ("RRR", "gaming_line"): ("casino", "denominator"),
    ("RRR", "total_net_revenue"): ("total", "memo"),
}
NUMERATOR_ROLES = ["numerator", "numerator_separate_line", "numerator_equity"]
QUARTER_OPERATORS = ("CZR", "BYD")        # quarterly online revenue is disclosed by these two only (informational rows)
FY_RANGE = range(2018, 2025)


def fiscal_label(end, kind):
    e = pd.Timestamp(end)
    return f"FY{e.year}" if kind == "FY" else f"{e.year}Q{(e.month - 1) // 3 + 1}"


def first_disclosures(F, op, dims_key, kind):
    """For one line of one operator: the value from the EARLIEST filing that showed each period, plus the
    values later filings gave if they differ (restatements: kept for information, never used earlier)."""
    lo, hi = {"FY": (355, 372), "Q": (80, 100)}[kind]
    d = F[(F["operator"] == op) & (F["dims"] == DIMS[dims_key]) & F["days"].between(lo, hi)].copy()
    d["local"] = d["concept"].str.split(":").str[-1]
    d = d[d["local"].isin(CONCEPT_ORDER)]
    if d.empty:
        return []
    d["rank"] = d["local"].map({c: i for i, c in enumerate(CONCEPT_ORDER)})
    d = d.sort_values(["start", "end", "filingDate", "rank"])
    out = []
    for (start, end), g in d.groupby(["start", "end"]):
        first = g.iloc[0]
        later = g[g["filingDate"] > first["filingDate"]]
        revised = sorted({round(v / 1e6, 3) for v in later["value"]
                          if abs(v - first["value"]) > max(0.005 * abs(first["value"]), 0.5e6)})
        out.append(dict(period_type=kind, fiscal_label=fiscal_label(end, kind), period_start=start, period_end=end,
                        value_usd=float(first["value"]), source_type="SEC", form=first["form"],
                        accession=first["accessionNumber"], filing_date=first["filingDate"],
                        acceptance_ts_et=first["acceptance_ts_et"], public_date=first["filingDate"],
                        source_url=first["url"], concept=first["concept"], dims=first["dims"],
                        quote="", revised_later_values_musd=";".join(map(str, revised))))
    return out


# ---- facts that the XBRL tags do not carry: read from the filing TEXT, each with a quote that is re-checked
# against the downloaded document every run (verify_quotes).  'doc' is the cached filing document.
TEXT_FACTS = [
    # Wynn Interactive was a reportable segment in the FY2021 10-K, but its revenue is not tagged there; the
    # segment table (in thousands) reads "Wynn Interactive: Entertainment, retail and other 59,438 6,171 —"
    # for 2021, 2020 and 2019 (a dash = nil).
    dict(operator="WYNN", metric="online_segment", fiscal_label="FY2021", period_start="2021-01-01", period_end="2021-12-31",
         value_usd=59.438e6, accession="0001174922-22-000031", doc="wynn-20211231.htm", filing_date="2022-02-28",
         quote="Total Wynn Interactive 59,438 6,171 —"),
    dict(operator="WYNN", metric="online_segment", fiscal_label="FY2020", period_start="2020-01-01", period_end="2020-12-31",
         value_usd=6.171e6, accession="0001174922-22-000031", doc="wynn-20211231.htm", filing_date="2022-02-28",
         quote="Total Wynn Interactive 59,438 6,171 —"),
    dict(operator="WYNN", metric="online_segment", fiscal_label="FY2019", period_start="2019-01-01", period_end="2019-12-31",
         value_usd=0.0, accession="0001174922-22-000031", doc="wynn-20211231.htm", filing_date="2022-02-28",
         quote="Total Wynn Interactive 59,438 6,171 —"),
    # MGM's consolidated LeoVegas: the only dollar figure in the development-sample filings is a partial year
    dict(operator="MGM", metric="leovegas_partial_year_2022", fiscal_label="FY2022", period_start="2022-09-07",
         period_end="2022-12-31", value_usd=133e6, accession="0000789570-23-000008", doc="mgm-20221231.htm",
         filing_date="2023-02-24",
         quote="net revenue for the period from September 7, 2022 through December 31, 2022 was $ 133 million"),
]

# ---- BetMGM: NOT in any SEC filing of MGM (verified: all 10-K, 10-Q and 8-K earnings releases 2019-2025 were
# scanned; MGM reports only its share of BetMGM's loss).  Taken from the joint BetMGM / Entain announcements.
# value_usd = BetMGM's own revenue at 100% (MGM owns 50%, equity method).  The first two figures are Entain's
# 'net gaming revenue' (NGR) and later ones BetMGM's 'net revenue from operations'; both are net of bonuses.
BETMGM = [
    dict(fiscal_label="FY2020", value_usd=178e6, public_date="2021-03-04", acceptance_ts_et="2021-03-04 02:00",
         publisher="Entain plc", title="Final results for the year ended 31 December 2020 (RNS 07:00 UK time, 4 March 2021)",
         url="https://www.entaingroup.com/media/q3aj4sf3/entain-full-rns-fy20-final2.pdf", cache="entain_fy20_rns.pdf",
         quote="delivered total NGR of $178m for 2020"),
    dict(fiscal_label="FY2021", value_usd=850e6, public_date="2022-03-03", acceptance_ts_et="2022-03-03 02:00",
         publisher="Entain plc", title="2021 Full Year Results (3 March 2022)",
         url="https://www.entaingroup.com/news-insights/latest-news/2022/2021-full-year-results/",
         cache="fy21_entain_results_page.html", quote="FY21 NGR of approximately $850m"),
    dict(fiscal_label="FY2022", value_usd=1.44e9, public_date="2023-01-26", acceptance_ts_et="2023-01-26 08:30",
         publisher="Entain plc and MGM Resorts International",
         title="BetMGM Business Update (RNS 1.30pm UK time, 26 January 2023)",
         url="https://www.investegate.co.uk/announcement/rns/entain--ent/betmgm-business-update/7230600",
         cache="fy22_investegate.html", quote="Net revenue from operations of $1.44 billion"),
    dict(fiscal_label="FY2023", value_usd=1.96e9, public_date="2024-02-08", acceptance_ts_et="2024-02-08 09:00",
         publisher="BetMGM LLC (PR Newswire)",
         title="BetMGM FY23 Update: FY23 net revenue from operations of $1.96 billion at top end of guidance (8 February 2024, 09:00 ET)",
         url="https://www.prnewswire.com/news-releases/betmgm-fy23-update-fy23-net-revenue-from-operations-of-1-96-billion-at-top-end-of-guidance-302057217.html",
         cache="fy23_prnewswire.html", quote="Net revenue from operations grew 36% year over year to $1.96 billion"),
    dict(fiscal_label="FY2024", value_usd=2.102e9, public_date="2025-02-04", acceptance_ts_et="2025-02-04 09:00",
         publisher="Entain plc", title="2024 BetMGM FY Update (4 February 2025)",
         url="https://www.entaingroup.com/news-insights/latest-news/2025/2024-betmgm-fy-update/",
         cache="fy24_entain_page.html", quote="Total $2,102"),
]
BETMGM_DIR = RAW_WEB / "regime" / "betmgm"
BROWSER_UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
              "Accept": "text/html,application/pdf,*/*"}

# ---- statements (not numbers) that are part of the evidence: RRR runs no online gaming; Wynn closed its online
# business; Boyd's FanDuel stake; how Caesars classifies sports betting.  Each quote is re-checked in the cached filing.
STATEMENTS = [
    dict(operator="RRR", topic="no online gaming business; Nevada internet gaming is poker and sports betting, run by competitors", accession="0001653653-23-000004",
         doc="rrr-20221231.htm", filing_date="2023-02-24",
         quote="We also face competition from internet poker and sports betting operators in Nevada."),
    dict(operator="WYNN", topic="decision to close WynnBET in certain jurisdictions (2023)", accession="0001174922-24-000046",
         doc="wynn-20231231.htm", filing_date="2024-02-23",
         quote="our decision to close its online sports betting and iGaming platform, WynnBET, in certain jurisdictions"),
    dict(operator="WYNN", topic="online business ceased; no longer a reportable segment (FY2024 10-K, public after the dev sample)",
         accession="0001174922-25-000039", doc="wynn-20241231.htm", filing_date="2025-02-13",
         quote="no longer met the requirements for a reportable segment due to the Company's decision to cease operating Wynn Interactive's digital sports betting and casino business"),
    dict(operator="BYD", topic="5% equity stake in FanDuel Group (not revenue; not included)", accession="0001437749-22-004655",
         doc="bgc20211231_10k.htm", filing_date="2022-02-28",
         quote="We hold a five percent equity ownership in and have a strategic partnership with FanDuel Group"),
    dict(operator="CZR", topic="casino revenue includes sports betting and iGaming", accession="0001590895-23-000070",
         doc="czr-20221231.htm", filing_date="2023-02-22",
         quote="Our casino revenues consists of gaming wagers, pari-mutuel commissions, sports betting and iGaming wagers."),
    dict(operator="CZR", topic="Caesars Digital segment also holds retail sports betting", accession="0001590895-23-000070",
         doc="czr-20221231.htm", filing_date="2023-02-22",
         quote="Caesars Digital includes the operations for our retail and mobile sports betting, online casino, poker and horse racing"),
]


def _norm(text):
    """Normalise text for quote checks: straight quotes, single spaces."""
    t = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", t).strip()


def filing_text(op, accession, doc):
    """Plain text of a cached SEC filing document (downloaded on demand)."""
    from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
    warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
    path = SEC_DIR / f"{op}_{accession}_{doc}"
    if not path.exists() or path.stat().st_size == 0:
        path.write_bytes(sec_get(filing_url(OPERATORS[op], accession, doc)).content)
    soup = BeautifulSoup(path.read_bytes().decode("utf-8", errors="ignore"), "lxml")
    for t in soup(["script", "style"]):
        t.decompose()
    return _norm(soup.get_text(" ", strip=True))


def release_text(item):
    """Plain text of a cached BetMGM / Entain page or PDF (downloaded on demand)."""
    BETMGM_DIR.mkdir(parents=True, exist_ok=True)
    path = BETMGM_DIR / item["cache"]
    if not path.exists() or path.stat().st_size == 0:
        r = requests.get(item["url"], headers=BROWSER_UA, timeout=120)
        r.raise_for_status()
        path.write_bytes(r.content)
    raw = path.read_bytes()
    if raw[:4] == b"%PDF":
        import pymupdf
        return _norm("\n".join(pg.get_text() for pg in pymupdf.open(stream=raw, filetype="pdf")))
    html = raw.decode("utf-8", errors="ignore")
    html = re.sub(r"<script.*?</script>|<style.*?</style>", " ", html, flags=re.S)
    html = re.sub(r"&#160;|&nbsp;", " ", re.sub(r"<[^>]+>", " ", html))
    return _norm(html.replace("&amp;", "&"))


def verify_quotes():
    """Re-read every quoted source and return the list of quotes that are NOT found (should be empty)."""
    bad = []
    for t in TEXT_FACTS:
        if _norm(t["quote"]) not in filing_text(t["operator"], t["accession"], t["doc"]):
            bad.append((t["operator"], t["fiscal_label"], t["quote"]))
    for st in STATEMENTS:
        if _norm(st["quote"]) not in filing_text(st["operator"], st["accession"], st["doc"]):
            bad.append((st["operator"], st["topic"], st["quote"]))
    for b in BETMGM:
        if _norm(b["quote"]) not in release_text(b):
            bad.append(("BetMGM", b["fiscal_label"], b["quote"]))
    return bad


def build_ledger(F):
    """Every number used, one row each, with its own source and the date it became public."""
    rows = []
    for (op, metric), (dkey, role) in LINES.items():
        kinds = ["FY"] + (["Q"] if (op in QUARTER_OPERATORS) else [])
        for kind in kinds:
            for r in first_disclosures(F, op, dkey, kind):
                rows.append(dict(operator=op, metric=metric, role=role, **r))
    filings = {op: list_filings(op) for op in OPERATORS}
    for t in TEXT_FACTS:
        f = filings[t["operator"]]
        acc = f[f["accessionNumber"] == t["accession"]].iloc[0]
        rows.append(dict(operator=t["operator"], metric=t["metric"],
                         role="numerator_separate_line" if t["metric"] == "online_segment" else "memo",
                         period_type="FY", fiscal_label=t["fiscal_label"], period_start=t["period_start"],
                         period_end=t["period_end"], value_usd=t["value_usd"], source_type="SEC_text", form=acc["form"],
                         accession=t["accession"], filing_date=t["filing_date"], acceptance_ts_et=acc["acceptance_ts_et"],
                         public_date=t["filing_date"],
                         source_url=filing_url(OPERATORS[t["operator"]], t["accession"], t["doc"]),
                         concept="(table in filing text)", dims="", quote=t["quote"], revised_later_values_musd=""))
    for b in BETMGM:
        year = int(b["fiscal_label"][2:])
        base = dict(operator="MGM", period_type="FY", fiscal_label=b["fiscal_label"], period_start=f"{year}-01-01",
                    period_end=f"{year}-12-31", source_type="company_release", form="n/a (not an SEC filing)",
                    accession="", filing_date="", acceptance_ts_et=b["acceptance_ts_et"], public_date=b["public_date"],
                    source_url=b["url"], concept=f"{b['publisher']}: {b['title']}", dims="", quote=b["quote"],
                    revised_later_values_musd="")
        rows.append(dict(base, metric="betmgm_net_revenue_100pct", role="memo", value_usd=b["value_usd"]))
        rows.append(dict(base, metric="betmgm_equity_share_50pct", role="numerator_equity",
                         value_usd=0.5 * b["value_usd"]))
    led = pd.DataFrame(rows)
    # a number can appear twice (XBRL and text): keep the earliest source per operator/metric/period
    led = led.sort_values(["operator", "metric", "period_type", "period_start", "period_end", "public_date"])
    led = led.drop_duplicates(["operator", "metric", "period_type", "period_start", "period_end"], keep="first")
    return led.reset_index(drop=True)


# =================================================================================== 3b. MGM disclosure scan
def list_8k_earnings(op):
    """Earnings-release 8-Ks (Item 2.02) of an operator within the filing window."""
    sub = json.loads((SEC_DIR / f"submissions_{op}.json").read_text(encoding="utf-8"))
    parts = [pd.DataFrame(sub["filings"]["recent"])]
    for f in sub["filings"].get("files", []):
        parts.append(pd.DataFrame(json.loads((SEC_DIR / f["name"]).read_text(encoding="utf-8"))))
    df = pd.concat(parts, ignore_index=True)
    df = df[(df["form"] == "8-K") & df["items"].fillna("").str.contains("2.02")]
    df = df[(df["filingDate"] >= FIRST_FILING_DATE) & (df["filingDate"] <= LAST_FILING_DATE)]
    return df.sort_values("filingDate").reset_index(drop=True)


def _filing_documents(op, accession):
    """Names of the .htm documents (main + exhibits) in a filing, from the EDGAR directory listing (cached)."""
    cache = SEC_DIR / f"idx_{op}_{accession}.json"
    if not cache.exists():
        url = f"https://www.sec.gov/Archives/edgar/data/{OPERATORS[op]}/{accession.replace('-', '')}/index.json"
        cache.write_text(sec_get(url).text, encoding="utf-8")
    items = json.loads(cache.read_text(encoding="utf-8"))["directory"]["item"]
    return [i["name"] for i in items if i["name"].lower().endswith(".htm") and not re.match(r"R\d+\.htm", i["name"])
            and "index" not in i["name"].lower()]


def scan_mgm_for_betmgm_revenue():
    """MGM's own SEC filings never give BetMGM's revenue.  Check it: read every 10-K, 10-Q and earnings-release 8-K
    of MGM in the window and count the places where BetMGM, the word revenue and a dollar amount sit within
    120 characters of each other."""
    rows = []
    jobs = [(r["form"], r["filingDate"], r["accessionNumber"], [r["primaryDocument"]]) for _, r in list_filings("MGM").iterrows()]
    for _, r in list_8k_earnings("MGM").iterrows():
        jobs.append(("8-K (earnings release)", r["filingDate"], r["accessionNumber"], _filing_documents("MGM", r["accessionNumber"])))
    for form, date, acc, docs in sorted(jobs, key=lambda j: j[1]):
        n_mentions = n_hit = 0
        example = ""
        for doc in docs:
            try:
                text = filing_text("MGM", acc, doc)
            except Exception as exc:                      # a missing exhibit is reported, not hidden
                rows.append(dict(filing_date=date, form=form, accession=acc, document=doc, betmgm_mentions=np.nan,
                                 betmgm_revenue_dollar_hits=np.nan, example=f"download failed: {exc}"))
                continue
            # a 'hit' = BetMGM, the word revenue and a dollar amount all within 120 characters of each other
            for m in re.finditer("BetMGM", text):
                n_mentions += 1
                window = text[max(0, m.start() - 120): m.end() + 120]
                if re.search(r"(?i)revenues?", window) and re.search(r"\$\s?[\d.,]+\s?(million|billion)", window):
                    n_hit += 1
                    example = example or window
        rows.append(dict(filing_date=date, form=form, accession=acc, document=";".join(docs), betmgm_mentions=n_mentions,
                         betmgm_revenue_dollar_hits=n_hit, example=example))
    return pd.DataFrame(rows)


def statements_table():
    """The quoted statements (and where to read them) as a small evidence table."""
    rows = []
    for st in STATEMENTS:
        rows.append(dict(operator=st["operator"], topic=st["topic"], accession=st["accession"], filing_date=st["filing_date"],
                         url=filing_url(OPERATORS[st["operator"]], st["accession"], st["doc"]), quote=st["quote"]))
    return pd.DataFrame(rows)


# =================================================================================== 4. period table
def build_period_table(led):
    """One row per operator and period (fiscal years 2018-2024; quarters for CZR and BYD) using everything that was
    public by the date the row first became computable; later-disclosed online pieces go in the extra_ columns."""
    out = []
    for op in OPERATORS:
        for kind in ("FY", "Q"):
            L = led[(led["operator"] == op) & (led["period_type"] == kind)]
            for _, g in L[L["metric"] == "gaming_line"].iterrows():
                label = g["fiscal_label"]
                year = int(label[2:]) if kind == "FY" else int(label[:4])
                if year not in FY_RANGE:
                    continue
                same = L[L["fiscal_label"] == label]
                num = same[same["role"].isin(NUMERATOR_ROLES)]
                if kind == "Q" and num.empty:
                    continue                                     # quarterly rows only where online is disclosed
                first_num_date = num["public_date"].min() if len(num) else None
                row_date = max([g["public_date"]] + ([first_num_date] if first_num_date else []))
                used = num[num["public_date"] <= row_date]
                if op == "MGM":
                    # LeoVegas in 2022 is only 4 months (acquired 2022-09-07): keep that partial year out of the share
                    used = used[~((used["metric"] == "mgm_digital_leovegas") & (used["fiscal_label"] == "FY2022"))]
                late = num[num["public_date"] > row_date]
                online = float(used["value_usd"].sum()) if len(used) else np.nan
                equity_in_denom = float(used.loc[used["role"] == "numerator_equity", "value_usd"].sum())
                separate_in_denom = float(used.loc[used["role"] == "numerator_separate_line", "value_usd"].sum())
                gaming_total = g["value_usd"] + equity_in_denom + separate_in_denom
                share = online / gaming_total if np.isfinite(online) and gaming_total else np.nan
                tot = same[same["metric"] == "total_net_revenue"]
                memo_line = same[same["metric"] == "online_segment_casino_line"]
                status = "disclosed" if len(used) else ("none_operated" if op == "RRR" else "not_disclosed")
                if op == "RRR":
                    online = 0.0                                 # stated zero: no online line or segment exists
                    share = 0.0
                notes = []
                if op == "WYNN" and label == "FY2024":
                    status = "ceased"
                    notes.append("Wynn Interactive wound down; no longer a reportable segment (FY2024 10-K)")
                if op == "RRR":
                    notes.append("Red Rock runs no online gaming business; its 10-K lists online operators as competitors")
                if op == "CZR":
                    notes.append("Caesars Digital also holds retail sportsbooks; periods before 2020-07-20 are Eldorado Resorts only (merger date)")
                    if label == "2022Q1":
                        notes.append("Caesars Digital net revenue is negative as reported (promotional costs netted against revenue)")
                if op in ("MGM", "WYNN"):
                    notes.append("consolidated casino line includes Macau (MGM China / Wynn Macau)")
                if op == "MGM":
                    notes.append("online = 50% of BetMGM net revenue (company releases, not SEC) plus consolidated LeoVegas when disclosed")
                if op == "BYD":
                    notes.append("5% FanDuel equity stake is not revenue and is not included")
                if len(late):
                    notes.append("later-disclosed online pieces are in the extra_ columns")
                out.append(dict(
                    operator=op, ticker=op, period_type=kind, fiscal_label=label,
                    period_start=g["period_start"], period_end=g["period_end"],
                    online_rev_usd=online,
                    online_rev_components=" + ".join(f"{m}={v / 1e6:,.1f}m" for m, v in zip(used["metric"], used["value_usd"])),
                    gaming_line_usd=g["value_usd"], equity_online_added_to_denominator_usd=equity_in_denom,
                    separate_line_online_added_to_denominator_usd=separate_in_denom,
                    total_gaming_rev_usd=gaming_total, online_share=share,
                    in_person_share=(1 - share) if np.isfinite(share) else np.nan,
                    online_status=status,
                    total_net_revenue_usd=float(tot["value_usd"].iloc[0]) if len(tot) else np.nan,
                    memo_czr_digital_casino_line_usd=float(memo_line["value_usd"].iloc[0]) if len(memo_line) else np.nan,
                    gaming_line_source_form=g["form"], gaming_line_accession=g["accession"],
                    gaming_line_filing_date=g["filing_date"], gaming_line_acceptance_ts_et=g["acceptance_ts_et"],
                    gaming_line_url=g["source_url"], gaming_line_revised_later_musd=g["revised_later_values_musd"],
                    online_source_type=";".join(sorted(set(used["source_type"]))),
                    online_source_forms=";".join(sorted(set(used["form"]))),
                    online_accessions=";".join(sorted({a for a in used["accession"] if a})),
                    online_filing_dates=";".join(sorted(set(used["public_date"]))),
                    online_urls=" | ".join(dict.fromkeys(used["source_url"])),
                    public_date=row_date, dev_usable=int(row_date <= DEV_END),
                    extra_online_rev_usd=float(late["value_usd"].sum()) if len(late) else np.nan,
                    extra_online_what=";".join(late["metric"] + " " + late["fiscal_label"]) if len(late) else "",
                    extra_online_public_date=late["public_date"].max() if len(late) else "",
                    use_in_asof_table=int(kind == "FY"), notes="; ".join(notes)))
    df = pd.DataFrame(out)
    return df.sort_values(["period_type", "operator", "period_end"]).reset_index(drop=True)


# =================================================================================== 5. as-of daily table
def _asof_one(led, days, latest_period):
    """In-person share of every operator on every calendar day, using only numbers public by that day.
    latest_period False (PRIMARY): take the latest FISCAL YEAR whose gaming revenue AND online pieces are public (if
        the newest year's online figure is not out yet, an older year's real figure is used, never a made-up one).
    latest_period True (robustness): the same, but quarters count as periods too, so the most recent period wins.
    No online piece public for any period -> 0% online with a flag.  The online share is clipped to [0, 1]
    (Caesars Digital reported negative net revenue in 2022Q1)."""
    kinds = ["FY", "Q"] if latest_period else ["FY"]
    cols = {}
    for op in OPERATORS:
        L = led[(led["operator"] == op) & led["period_type"].isin(kinds)]
        g = L[L["metric"] == "gaming_line"].copy()
        g["year"] = [int(x[2:]) if x.startswith("FY") else int(x[:4]) for x in g["fiscal_label"]]
        g = g[g["year"].isin(list(FY_RANGE))].sort_values("period_end")
        num = L[L["role"].isin(NUMERATOR_ROLES)]
        if op == "MGM":
            num = num[~((num["metric"] == "mgm_digital_leovegas") & (num["fiscal_label"] == "FY2022"))]
        none_flag = "none_operated" if op == "RRR" else "online_not_disclosed"
        change = sorted(set(L["public_date"]))                 # the answer only changes on these days
        cache, inperson, used, basis = {}, [], [], []
        for t in days:
            ts = t.strftime("%Y-%m-%d")
            key = max([c for c in change if c <= ts], default="")
            if key not in cache:
                known = g[g["public_date"] <= key] if key else g.iloc[0:0]
                result = (1.0, "", "no_filing_yet") if known.empty else (1.0, known.iloc[-1]["fiscal_label"], none_flag)
                for _, cur in known.iloc[::-1].iterrows():
                    n = num[(num["fiscal_label"] == cur["fiscal_label"]) & (num["public_date"] <= key)]
                    if len(n):
                        eq = float(n.loc[n["role"] == "numerator_equity", "value_usd"].sum())
                        sep = float(n.loc[n["role"] == "numerator_separate_line", "value_usd"].sum())
                        share = float(n["value_usd"].sum()) / (cur["value_usd"] + eq + sep)
                        result = (1.0 - min(max(share, 0.0), 1.0), cur["fiscal_label"], "disclosed")
                        break
                cache[key] = result
            inperson.append(cache[key][0])
            used.append(cache[key][1])
            basis.append(cache[key][2])
        cols[f"{op}_in_person_share"], cols[f"{op}_period_used"], cols[f"{op}_basis"] = inperson, used, basis
    out = pd.DataFrame({"date": days})
    for k, v in cols.items():
        out[k] = v
    # the pre-registered scale for variant `inperson_scaled`: mean p(basket) / mean p(hedge), capped to [0.5, 1.5]
    basket = out[["MGM_in_person_share", "WYNN_in_person_share"]].mean(axis=1)
    hedge = out[["RRR_in_person_share", "BYD_in_person_share"]].mean(axis=1)
    out["basket_in_person_mean"] = basket
    out["hedge_in_person_mean"] = hedge
    out["scale_vs_rrr_byd_hedge"] = (basket / hedge).clip(0.5, 1.5)
    out["scale_vs_spy_hedge"] = basket.clip(0.5, 1.5)           # SPY has no online gaming share: p = 1
    return out


def asof_share_table(led, days):
    """Primary (annual) table plus the latest-period robustness columns, suffixed _latest."""
    prim = _asof_one(led, days, latest_period=False)
    late = _asof_one(led, days, latest_period=True).drop(columns=["date"]).add_suffix("_latest")
    return pd.concat([prim, late], axis=1)


# =================================================================================== 6. national context + offset
ONLINE_FILE = DATA / "factors" / "online_gambling_monthly.csv"
# AGA Commercial Gaming Revenue Tracker, Q4 2020 (published 2021-02-17): calendar-2020 US commercial GGR by vertical.
AGA_CY2020 = dict(
    total=29.98e9, total_yoy=-0.313, slots=18.87e9, slots_yoy=-0.338, tables=5.09e9, tables_yoy=-0.394,
    sports_betting=1.53e9, sports_betting_yoy=0.689, igaming=1.55e9, igaming_yoy=1.989,
    public_date="2021-02-17", url="https://www.americangaming.org/wp-content/uploads/2021/02/Q4-Email-PDF.pdf")


def national_context():
    """NJ DGE monthly land-based vs iGaming win with the online share, and AGA national figures (long format)."""
    o = pd.read_csv(ONLINE_FILE)
    o["month"] = pd.to_datetime(o["month"])
    o = o[(o["month"] >= "2016-01-01") & (o["month"] <= DEV_END)].copy()
    rows = []
    cols = [("nj_casino_win", "NJ land-based casino win (Atlantic City casinos)", "usd"),
            ("nj_igaming_win", "NJ internet gaming win", "usd"),
            ("nj_total_gaming_rev", "NJ total gaming revenue (casino + internet + sports wagering)", "usd"),
            ("nj_online_share_of_total_win", "NJ internet gaming win / total gaming revenue", "share")]
    for _, r in o.iterrows():
        pub = r.get("nj_igaming_win__public")
        if pd.isna(r["nj_igaming_win"]) or pd.isna(pub):
            continue
        for c, label, unit in cols:
            rows.append(dict(series="NJ_DGE_monthly", period=r["month"].strftime("%Y-%m"), metric=c, value=r[c], unit=unit,
                             public_date=pub, source_url="https://www.nj.gov/oag/ge/docs/Financials/ (monthly press release)",
                             note=label))
    # land-based vs internet change against the same month a year earlier: the COVID offset where both exist
    nj = o.set_index("month")
    for m in nj.index:
        prev = m - pd.DateOffset(years=1)
        if prev in nj.index and m.year in (2020, 2021) and pd.notna(nj.loc[m, "nj_casino_win"]) and pd.notna(nj.loc[prev, "nj_casino_win"]):
            d_land = nj.loc[m, "nj_casino_win"] - nj.loc[prev, "nj_casino_win"]
            d_onl = nj.loc[m, "nj_igaming_win"] - nj.loc[prev, "nj_igaming_win"]
            rows.append(dict(series="NJ_DGE_offset", period=m.strftime("%Y-%m"), metric="online_gain_over_landbased_loss",
                             value=(d_onl / -d_land) if d_land < 0 else np.nan, unit="ratio",
                             public_date=nj.loc[m, "nj_igaming_win__public"], source_url="data/factors/online_gambling_monthly.csv",
                             note=f"vs same month a year earlier: land-based {d_land / 1e6:,.1f}m, internet {d_onl / 1e6:,.1f}m"))
    # calendar-year totals (only years with all 12 months), the online share, and the 2020 / 2021 offset vs 2019
    yr = nj.groupby(nj.index.year).agg(n=("nj_igaming_win", "count"), land=("nj_casino_win", "sum"),
                                       online=("nj_igaming_win", "sum"), total=("nj_total_gaming_rev", "sum"))
    yr = yr[yr["n"] == 12]
    for y, r in yr.iterrows():
        last_pub = nj.loc[nj.index.year == y, "nj_igaming_win__public"].max()
        rows.append(dict(series="NJ_DGE_annual", period=str(y), metric="nj_online_share_of_total_win", value=r["online"] / r["total"],
                         unit="share", public_date=last_pub, source_url="data/factors/online_gambling_monthly.csv",
                         note=f"internet {r['online'] / 1e6:,.1f}m of total {r['total'] / 1e6:,.1f}m; land-based {r['land'] / 1e6:,.1f}m"))
        if y in (2020, 2021) and 2019 in yr.index:
            d_land, d_onl = r["land"] - yr.loc[2019, "land"], r["online"] - yr.loc[2019, "online"]
            rows.append(dict(series="NJ_DGE_annual", period=str(y), metric="online_gain_over_landbased_loss_vs_2019",
                             value=(d_onl / -d_land) if d_land < 0 else np.nan, unit="ratio", public_date=last_pub,
                             source_url="data/factors/online_gambling_monthly.csv",
                             note=f"vs 2019: land-based {d_land / 1e6:,.1f}m, internet {d_onl / 1e6:,.1f}m"))
    # AGA quarterly online share (percent) as already stored in the factor file
    q = o.dropna(subset=["us_online_share_q"]).drop_duplicates("us_online_share_q__public")
    for _, r in q.iterrows():
        rows.append(dict(series="AGA_quarterly", period=f"{r['month'].year}Q{(r['month'].month - 1) // 3 + 1}",
                         metric="us_online_share_pct", value=r["us_online_share_q"], unit="percent",
                         public_date=r["us_online_share_q__public"], source_url="data/factors/online_gambling_monthly.csv",
                         note="American Gaming Association Commercial Gaming Revenue Tracker (online sports betting + iGaming as % of total GGR)"))
    a = AGA_CY2020
    for k in ("total", "slots", "tables", "sports_betting", "igaming"):
        rows.append(dict(series="AGA_CY2020", period="2020", metric=f"ggr_{k}", value=a[k], unit="usd",
                         public_date=a["public_date"], source_url=a["url"], note=f"year-over-year {a[k + '_yoy']:+.1%}"))
    prev = {k: a[k] / (1 + a[k + "_yoy"]) for k in ("total", "slots", "tables", "sports_betting", "igaming")}
    in_person_loss = (prev["slots"] + prev["tables"]) - (a["slots"] + a["tables"])
    online_gain = (a["sports_betting"] + a["igaming"]) - (prev["sports_betting"] + prev["igaming"])
    rows.append(dict(series="AGA_CY2020", period="2020", metric="online_gain_over_slot_table_loss",
                     value=online_gain / in_person_loss, unit="ratio", public_date=a["public_date"], source_url=a["url"],
                     note=f"implied 2019 slots+tables {(prev['slots'] + prev['tables']) / 1e9:.2f}bn -> 2020 "
                          f"{(a['slots'] + a['tables']) / 1e9:.2f}bn; online (sports betting + iGaming) "
                          f"{(prev['sports_betting'] + prev['igaming']) / 1e9:.2f}bn -> {(a['sports_betting'] + a['igaming']) / 1e9:.2f}bn"))
    out = pd.DataFrame(rows)
    # development sample only (D20): a figure published after 2024-12-31 (NJ's December-2024 release came out in
    # January 2025) is left out, so the annual 2024 line is not included
    return out[pd.to_datetime(out["public_date"]) <= pd.Timestamp(DEV_END)].reset_index(drop=True)


def offset_summary(period_table):
    """How much of each operator's lost in-person gaming revenue (FY2019 -> FY2020 and -> FY2021) online revenue
    replaced.  Descriptive (uses numbers published later); the as-of table is the look-ahead-free one."""
    fy = period_table[period_table["period_type"] == "FY"].set_index(["operator", "fiscal_label"])
    rows = []
    for op in OPERATORS:
        for base, comp in (("FY2019", "FY2020"), ("FY2019", "FY2021")):
            if (op, base) not in fy.index or (op, comp) not in fy.index:
                continue
            b, c = fy.loc[(op, base)], fy.loc[(op, comp)]
            on_b = b["online_rev_usd"] if np.isfinite(b["online_rev_usd"]) else 0.0
            on_c = c["online_rev_usd"] if np.isfinite(c["online_rev_usd"]) else 0.0
            in_b, in_c = b["total_gaming_rev_usd"] - on_b, c["total_gaming_rev_usd"] - on_c
            d_in, d_on = in_c - in_b, on_c - on_b
            note = []
            if not np.isfinite(b["online_rev_usd"]):
                note.append(f"{base} online not disclosed (taken as 0)")
            if not np.isfinite(c["online_rev_usd"]):
                note.append(f"{comp} online not disclosed (taken as 0; offset understated)")
            if op == "CZR":
                note.append("Eldorado->Caesars merger (2020-07-20) inflates the later year: not like-for-like")
            rows.append(dict(entity=op, comparison=f"{base}->{comp}", in_person_gaming_before_usd=in_b,
                             in_person_gaming_after_usd=in_c, change_in_person_usd=d_in, change_online_usd=d_on,
                             online_offset_ratio=(d_on / -d_in) if d_in < 0 else np.nan, notes="; ".join(note)))
    return pd.DataFrame(rows)


# =================================================================================== 7. main
def _write(df, name):
    path = OUT_DIR / name
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)
    return path


def main(argv):
    warnings.filterwarnings("ignore")
    if "--collect" in argv:
        for op in OPERATORS:
            print(f"collecting {op} ...")
            collect_facts(op)
        return
    F = pd.concat([collect_facts(op, verbose=False) for op in OPERATORS], ignore_index=True)
    bad = verify_quotes()
    if bad:
        raise SystemExit(f"quotes not found in their sources: {bad}")
    led = build_ledger(F)
    led["dev_usable"] = (led["public_date"] <= DEV_END).astype(int)
    pt = build_period_table(led)
    days = pd.date_range("2015-01-01", DEV_END, freq="D")
    asof = asof_share_table(led, days)
    nat = national_context()
    off = offset_summary(pt)
    filings = pd.concat([list_filings(op) for op in OPERATORS], ignore_index=True)
    used = filings[filings["accessionNumber"].isin(set(led["accession"]))]
    used = used[["operator", "form", "filingDate", "acceptance_ts_et", "reportDate", "accessionNumber", "url"]]
    _write(led, "online_exposure_facts.csv")
    _write(pt, "online_exposure.csv")
    _write(asof, "in_person_share_daily.csv")
    _write(nat, "national_online_context.csv")
    _write(off, "online_offset_summary.csv")
    _write(used, "sec_filings_used.csv")
    _write(statements_table(), "online_exposure_statements.csv")
    scan = scan_mgm_for_betmgm_revenue()
    # the two automatic hits were read by hand: neither gives BetMGM's revenue
    reviewed = {"0000789570-22-000005": "false positive: capital-expenditure sentence (planned contributions to BetMGM of about $225 million)",
                "0000789570-24-000028": "false positive: bullet list; BetMGM '3Q net revenues increasing nearly 20%' is a percentage, no dollar figure"}
    scan["manual_review"] = scan["accession"].map(reviewed).fillna("")
    _write(scan, "mgm_betmgm_disclosure_scan.csv")
    report(led, pt, asof, nat, off)
    print("MGM disclosure scan:", len(scan), "documents in", scan["accession"].nunique(), "filings,",
          int(scan["betmgm_revenue_dollar_hits"].sum()), "places giving BetMGM revenue in dollars")


def report(led, pt, asof, nat, off):
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_colwidth", 60)
    print(f"\nledger: {len(led)} numbers; period table: {len(pt)} rows ({(pt['period_type'] == 'FY').sum()} fiscal-year, "
          f"{(pt['period_type'] == 'Q').sum()} quarterly)")
    fy = pt[pt["period_type"] == "FY"]
    print("\n=== online share of gaming revenue by operator and fiscal year (first-release version) ===")
    print(fy.pivot(index="fiscal_label", columns="operator", values="online_share").round(4).to_string())
    print("\n=== public date of each fiscal-year row ===")
    print(fy.pivot(index="fiscal_label", columns="operator", values="public_date").to_string())
    print("\n=== offset summary ===")
    print(off[["entity", "comparison", "change_in_person_usd", "change_online_usd", "online_offset_ratio", "notes"]].to_string(index=False))
    n = nat[(nat["series"] == "AGA_CY2020") & (nat["metric"] == "online_gain_over_slot_table_loss")]
    print("\nAGA CY2020 online gain / in-person loss:", n["value"].round(3).tolist())
    a = asof.set_index("date")
    for d in ("2019-12-31", "2020-03-20", "2020-06-30", "2021-03-05", "2022-03-05", "2023-03-05", "2024-03-05", "2024-12-31"):
        r = a.loc[d]
        print(d, {k.replace("_in_person_share", ""): round(float(r[k]), 4) for k in
                  ("MGM_in_person_share", "WYNN_in_person_share", "RRR_in_person_share", "BYD_in_person_share", "CZR_in_person_share")},
              "scale", round(float(r["scale_vs_rrr_byd_hedge"]), 4), "| latest-period scale", round(float(r["scale_vs_rrr_byd_hedge_latest"]), 4))


if __name__ == "__main__":
    main(sys.argv[1:])
