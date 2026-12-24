"""
step0r_macau.py  --  Job "macau": Macau gaming-revenue factor (owns this file + data/factors/macau_monthly.csv)

WHAT THIS PULLS
  Macau monthly Gross Gaming Revenue (GGR), MOP millions, 2015-01 .. latest.
  Relevant because MGM and WYNN run Macau casinos; RRR and BYD do not (regional-only).

SOURCE (primary, machine-readable, no scraping of rendered HTML needed):
  Publisher : DICJ - Direccao de Inspeccao e Coordenacao de Jogos (Macao SAR Gaming
              Inspection and Coordination Bureau)
  Title     : "Monthly Gross Revenue from Games of Fortune in <year> and <year-1>"
  URL       : https://www.dicj.gov.mo/web/en/information/DadosEstat_mensal/<year>/report_en.xml
              (found by reading the year page's loadContent() call in
               .../DadosEstat_mensal/<year>/index.html, which points at this XML + an XSL
               stylesheet - the XML itself is the clean, structured data feed DICJ's own
               page renders client-side.)
  Accessed  : 2026-10-03
  Licence   : Macao SAR public-sector open statistics, published for public information on
              dicj.gov.mo; no login/paywall. No explicit reuse licence text found on-site -
              treated as public-domain-style government statistics, cited back to DICJ.

RELEASE-DATE VERIFICATION for the "when did month t become public" column:
  - DICJ's own index page (DadosEstat_mensal/index.html, accessed 2026-10-03) states
    "Statistics (Next Update: November 1-3, 2026)" i.e. October 2026 data is slated for
    release on the 1st-3rd calendar day of the FOLLOWING month.
  - Spot-checked against two independent news write-ups that cite DICJ the day they publish:
      * asgam.com, "Macau GGR up 14.4% year-on-year to MOP$21.1 billion in November"
        https://asgam.com/2025/12/01/macau-ggr-up-14-4-year-on-year-to-mop21-1-billion-in-november/
        (Nov-2025 data -> published 2025-12-01, accessed 2026-10-03)
      * asgam.com, "Macau GGR up 15% year-on-year to MOP$22.6 billion in March"
        https://asgam.com/2026/04/01/macau-ggr-up-15-year-on-year-to-mop22-6-billion-in-march/
        (Mar-2026 data -> published 2026-04-01, accessed 2026-10-03)
  Both instances match "1st calendar day of month t+1". We apply that RULE to every month
  and flag release_date_type='rule_based' for all rows (we did not look up an exact dated
  press release for every single historical month back to 2015, only the rule + 2 spot checks).

NOT INCLUDED (documented, not fabricated):
  - vip_ggr / mass_ggr (quarterly VIP vs mass split): DICJ stopped publishing this split
    after the 2022 junket-law overhaul and it is not in this feed. Left as NaN.
  - macau_visitors / macau_visitors_yoy (DSEC visitor arrivals): not found at a similarly
    cheap machine-readable endpoint within this run's time/token budget. Left as NaN so the
    correlation-sweep engine can simply skip these columns. A follow-up job can fill them
    from dsec.gov.mo without touching this file's GGR columns.

VALIDATION (per ANALYSIS_PLAN):
  2019 annual GGR ~ MOP 292.5bn  -- DICJ 2019 report_en.xml accumulated Dec = 292,454 MOP-m -> MATCH
  2024 annual GGR ~ MOP 226.8bn  -- DICJ 2024 report_en.xml accumulated Dec = 226,782 MOP-m -> MATCH
  (printed again at the bottom when this script runs)

Run with:  python -m src.step0r_macau
"""
import re
import datetime as dt
import xml.etree.ElementTree as ET

import requests
import pandas as pd

from src.config import DATA, RAW

RAW_DIR = RAW / "factors" / "macau"
OUT_CSV = DATA / "factors" / "macau_monthly.csv"
RAW_DIR.mkdir(parents=True, exist_ok=True)
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

URL_TMPL = "https://www.dicj.gov.mo/web/en/information/DadosEstat_mensal/{year}/report_en.xml"
MONTHS = {"Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
          "Jul": 7, "Aug": 8, "Sept": 9, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12}
FIRST_YEAR = 2015
LAST_YEAR = dt.date.today().year


def fetch_year(year: int) -> str:
    """Download (and cache on disk) one year's DICJ XML feed. The saved file is reused only once it
    holds December, because an unfinished year gets a new month every month. If there is no better
    file today, the saved one is used and a line says so."""
    cache = RAW_DIR / f"report_en_{year}.xml"
    saved = cache.read_text(encoding="utf-8") if cache.exists() else ""
    if (year, 12) in months_in(saved):
        return saved
    try:
        resp = requests.get(URL_TMPL.format(year=year), headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        resp.raise_for_status()
        if len(months_in(resp.text)) < len(months_in(saved)):
            raise ValueError("it holds fewer months than the saved file")
    except (requests.RequestException, ValueError) as exc:
        if not months_in(saved):
            raise
        print(f"  ({year}: no new file: {exc}. Using the saved one, the newest months may be missing)")
        return saved
    cache.write_text(resp.text, encoding="utf-8")
    return resp.text


def months_in(xml_text: str) -> dict:
    """parse_year, but nothing for an empty text or an error page."""
    try:
        return parse_year(xml_text)
    except ET.ParseError:
        return {}


def parse_year(xml_text: str) -> dict:
    """Return {(year, month_num): ggr_mop_million} using THIS report's own-year column
    (i.e. the figure as first published for that year, not a later year's echo of it)."""
    root = ET.fromstring(xml_text)
    title = root.findtext(".//TITLE") or ""
    m = re.search(r"in (\d{4}) and (\d{4})", title)
    if not m:
        return {}
    this_year = int(m.group(1))
    out = {}
    for record in root.findall(".//DATA/RECORD"):
        cells = record.findall("DATA")
        if len(cells) < 2:
            continue
        mon = MONTHS.get((cells[0].text or "").strip())
        val_txt = (cells[1].text or "").strip().replace(",", "")
        if mon and val_txt and re.match(r"^-?\d+(\.\d+)?$", val_txt):
            out[(this_year, mon)] = float(val_txt)
    return out


def main():
    values = {}
    for year in range(FIRST_YEAR - 1, LAST_YEAR + 1):  # one extra prior year -> lets us compute 2015 YoY
        try:
            values.update(parse_year(fetch_year(year)))
        except Exception as exc:
            print(f"  (skip {year}: {exc})")

    rows = []
    for (y, mo), ggr in sorted(values.items()):
        if y < FIRST_YEAR:
            continue
        month_start = pd.Timestamp(year=y, month=mo, day=1)
        next_month = month_start + pd.DateOffset(months=1)
        prior = values.get((y - 1, mo))
        rows.append({
            "month": month_start.strftime("%Y-%m-%d"),
            "macau_ggr_mop_m": ggr,
            "macau_ggr_yoy": round(ggr / prior - 1, 6) if prior else None,
            "vip_ggr_mop_m": None,       # not published by DICJ since 2022 junket-law overhaul
            "mass_ggr_mop_m": None,      # see above
            "macau_visitors": None,      # DSEC - not cheaply available this run, left for a follow-up job
            "macau_visitors_yoy": None,
            "public_date": next_month.strftime("%Y-%m-01"),
            "release_date_type": "rule_based",  # rule: 1st calendar day of month t+1 (see header)
            "source": "DICJ dicj.gov.mo DadosEstat_mensal",
        })

    df = pd.DataFrame(rows).sort_values("month")
    df.to_csv(OUT_CSV, index=False)
    print(f"Wrote {len(df)} rows -> {OUT_CSV}")

    # validation against ANALYSIS_PLAN anchors
    for yr, expect in [(2019, 292.5), (2024, 226.8)]:
        total = df.loc[df["month"].str.startswith(str(yr)), "macau_ggr_mop_m"].sum() / 1000
        print(f"  {yr} annual GGR = MOP {total:,.1f}bn (expected ~{expect}bn) "
              f"-> {'MATCH' if abs(total - expect) < 3 else 'CHECK'}")


if __name__ == "__main__":
    main()
