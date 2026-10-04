"""
check_vision_vs_parser.py  --  independent TEST: vision transcriptions vs code-parsed data

What it does (one pass, ~1 minute, read-only on all inputs):
  1. OPSNET facility  : data/raw/vision/opsnet_facility_p*.csv  vs data/opsnet_daily.csv
                        key = (facility, date); 6 numeric columns. The two whole-report
                        total rows on p591 ("TOTAL VGT", "TOTAL") are compared to column sums.
  2. OPSNET national  : data/raw/vision/opsnet_national_p*.csv  vs data/opsnet_national_daily.csv
                        key = date; 6 numeric columns.
  3. TFMSC            : data/raw/vision/tfmsc_p*.csv vs
                        (a) the raw daily <tr> rows of TFMSC-Report-98189.xls, re-parsed here
                            independently by streaming the file line by line (never loaded whole)
                            and keeping only the dates that appear on the vision pages;
                            key = (date, airport, flight_type, weight_class, ac_code);
                            subtotal rows are compared to group sums of the raw rows.
                        (b) the parser output data/tfmsc_daily_by_class.parquet (step0k), which is
                            aggregated over weight class: for each vision date the full raw-row
                            aggregate is compared with the parquet (every key), and each vision row
                            whose (date, airport, flight_type, ac_code) has a single weight class
                            is compared directly.
Writes:
  results/tables/vision_vs_parser_all.csv  (source, page, batch, key, column, vision_value, parser_value, match)
     (the first run, earlier batch only, wrote results/tables/vision_vs_parser.csv; that file is kept as-is)
  results/tables/vision_vs_parser_tfmsc_xls_vs_parquet.csv  (check 3b, full-day, mismatches only)
Sources / method:
  - Vision CSVs: page images of the owner's PDFs ("OPSNET Report.pdf", "OPSNET Report all planes.pdf",
    "TFMSC Report las Vegas.pdf") transcribed by eye (notes/PROGRESS.md, vision swarm log).
  - Parsed data: src/step0a_opsnet.py (pymupdf word boxes) and src/step0k_tfmsc_daily.py (HTML stream).
  - FAA OPSNET https://aspm.faa.gov/opsnet/sys/ and FAA TFMSC https://www.aspm.faa.gov/tfms/sys/Airport.asp
Run from the project root:  python -m src.check_vision_vs_parser
"""
import glob
import html
import re

import pandas as pd

from src.config import DATA, TABLES, TFMSC_VEGAS_HTML

VIS = DATA / "raw" / "vision"
NUM = ["itin_air_carrier", "itin_air_taxi", "itin_ga", "itin_military", "itin_total", "total_ops"]
out = []  # one dict per compared cell


def add(source, page, key, col, v, p):
    """Record one compared cell. Numbers compared as ints; text compared stripped."""
    if isinstance(v, str) or isinstance(p, str):
        m = " ".join(str(v).split()) == " ".join(str(p).split())   # ignore repeated spaces
    else:
        m = (pd.notna(v) and pd.notna(p) and int(v) == int(p))
    out.append(dict(source=source, page=page, key=key, column=col, vision_value=v, parser_value=p, match=bool(m)))


# Pages transcribed by the SECOND vision swarm (03:00 owner request). Every other page = "earlier" batch.
NEW_PAGES = {
    "opsnet_facility": {12, 57, 101, 149, 203, 248, 277, 310, 352, 377, 405, 433, 466, 497, 529, 571},
    "opsnet_national": {8, 22, 35, 49, 66, 77, 98, 108},
    "tfmsc": {11, 40, 85, 110, 133, 152, 170, 193},
}


def page_of(path):
    return int(re.search(r"_p(\d+)\.csv$", path).group(1))


# ------------------------------------------------------------- 1. OPSNET facility
fac = pd.read_csv(DATA / "opsnet_daily.csv")
fac_idx = fac.set_index(["facility", "date"])
for f in sorted(glob.glob(str(VIS / "opsnet_facility_p*.csv")), key=page_of):
    for _, r in pd.read_csv(f, dtype={"date": str}).iterrows():
        pg = page_of(f)
        if r.facility in ("TOTAL", "TOTAL VGT"):          # whole-report total rows (last page)
            sub = fac if r.facility == "TOTAL" else fac[fac.facility == "VGT"]
            for c in NUM:
                add("opsnet_facility", pg, f"{r.facility}|all dates", c, r[c], sub[c].sum())
            continue
        key = (r.facility, r.date)
        for c in NUM:
            p = fac_idx.loc[key, c] if key in fac_idx.index else None
            add("opsnet_facility", pg, f"{r.facility}|{r.date}", c, r[c], p)

# ------------------------------------------------------------- 2. OPSNET national
nat = pd.read_csv(DATA / "opsnet_national_daily.csv").set_index("date")
for f in sorted(glob.glob(str(VIS / "opsnet_national_p*.csv")), key=page_of):
    for _, r in pd.read_csv(f, dtype={"date": str}).iterrows():
        for c in NUM:
            p = nat.loc[r.date, c] if r.date in nat.index else None
            add("opsnet_national", page_of(f), r.date, c, r[c], p)

# ------------------------------------------------------------- 3. TFMSC
vis = []
for f in glob.glob(str(VIS / "tfmsc_p*.csv")):
    d = pd.read_csv(f, dtype=str, keep_default_na=False)
    d["page"] = page_of(f)
    vis.append(d)
vis = pd.concat(vis, ignore_index=True)
# Some transcribers left the parent levels of a "Sub-Total for X" row blank (the PDF prints only "X").
# A subtotal closes the group of the data rows just above it, so fill each blank PARENT level from the
# nearest preceding data row on the same page. A subtotal at the very top of a page (no data row above)
# closes a group from the previous page and stays uncheckable.
LEV = ["date", "airport", "flight_type", "weight_class"]
vis["ctx_filled"] = 0
for pg, idx in vis.groupby("page").groups.items():
    prev = None
    for i in idx:
        r = vis.loc[i]
        if r.is_subtotal != "1":
            prev = r
            continue
        filled = [k for k in LEV if r[k] != ""]
        if not filled or prev is None:
            continue
        deepest = LEV.index(filled[-1])
        for k in LEV[:deepest]:
            if vis.at[i, k] == "":
                vis.at[i, k] = prev[k]
                vis.at[i, "ctx_filled"] = 1
dates = set(vis.loc[vis.date != "", "date"])
# xls dates are mm/dd/yyyy -> build the set of strings to keep
# keep EVERY day from the report start to the last vision date (~70 days, ~10k rows): needed to rebuild
# the PDF's row numbering and running subtotals (section 3d), and widens the parquet check (3b)
all_days = pd.date_range("2015-01-01", max(dates))
want = {d.strftime("%m/%d/%Y") for d in all_days}

# stream the 479 MB HTML: a data row is a <tr> whose first cell is <td align=right>N</td>
TD = re.compile(r"<td[^>]*>(?:<span[^>]*>)?(.*?)(?:</span>)?</td>", re.S)
rows, cells, in_tr = [], [], False
with open(TFMSC_VEGAS_HTML, encoding="latin-1") as fh:
    for line in fh:
        s = line.strip()
        if s == "<tr>":
            in_tr, cells = True, []
        elif s == "</tr>":
            in_tr = False
            if len(cells) == 13 and cells[0].isdigit() and cells[2] in want:
                rows.append(cells)
        elif in_tr and s.startswith("<td"):
            m = TD.search(s)
            cells.append(html.unescape(m.group(1)).strip() if m else "")
# xls column order: #, Airport, Date, Flight Type, Weight Class, Aircraft Type, Dep, Arr, Total Ops, (seats...)
raw = pd.DataFrame([c[:9] for c in rows], columns=["row_num", "airport", "date", "flight_type", "weight_class",
                                                   "aircraft", "departures", "arrivals", "total_ops"])
raw["date"] = pd.to_datetime(raw.date, format="%m/%d/%Y").dt.strftime("%Y-%m-%d")
raw["ac_code"] = raw.aircraft.str.split(" - ", n=1).str[0].str.strip()
raw["ac_name"] = raw.aircraft.str.split(" - ", n=1).str[1].fillna("").str.strip()
for c in ["departures", "arrivals", "total_ops"]:
    raw[c] = raw[c].str.replace(",", "").astype(int)
print(f"TFMSC xls: kept {len(raw)} raw rows for {len(all_days)} days (2015-01-01..{max(dates)})")
K5 = ["date", "airport", "flight_type", "weight_class", "ac_code"]
raw["rn"] = raw.row_num.astype(int)
raw = raw.sort_values(["date", "airport", "rn"]).reset_index(drop=True)
raw["pdf_rn"] = range(1, len(raw) + 1)            # PDF "#" = running row count in date > airport order
raw_idx = raw.drop_duplicates(K5).set_index(K5)
VCOL = ["departures", "arrivals", "total_ops"]

for _, r in vis.iterrows():
    if r.is_subtotal == "1":
        # subtotal: sum the raw rows over whichever key levels the transcriber filled in
        filt = {k: r[k] for k in ["date", "airport", "flight_type", "weight_class"] if r[k] != ""}
        key = ("SUBTOTAL(ctx filled)|" if r.ctx_filled else "SUBTOTAL|") + "|".join(f"{k}={v}" for k, v in filt.items())
        if "date" not in filt:   # page-top carry-over subtotal with no date on the page -> not checkable
            for c in VCOL:
                out.append(dict(source="tfmsc_xls", page=r.page, key=key, column=c, vision_value=r[c],
                                parser_value=None, match=None))
            continue
        sub = raw
        for k, v in filt.items():
            sub = sub[sub[k] == v]
        for c in VCOL:
            add("tfmsc_xls", r.page, key, c, int(r[c]), int(sub[c].sum()))
        continue
    key = (r.date, r.airport, r.flight_type, r.weight_class, r.ac_code)
    ks = "|".join(key)
    hit = raw_idx.loc[key] if key in raw_idx.index else None
    for c in VCOL:
        add("tfmsc_xls", r.page, ks, c, int(r[c]), None if hit is None else int(hit[c]))
    add("tfmsc_xls", r.page, ks, "ac_name", r.ac_name, None if hit is None else hit["ac_name"])
    # row_num: the xls numbers rows airport-first (HND all dates, then LAS, then VGT) while the PDF print
    # numbers them date-first; the PDF number is rebuilt below as the rank in (date, airport, xls #) order.
    add("tfmsc_xls", r.page, ks, "row_num(pdf order)", int(r.row_num), None if hit is None else int(hit["pdf_rn"]))

# 3b. parser output (parquet, summed over weight class) vs raw xls rows, full vision days
pq = pd.read_parquet(DATA / "tfmsc_daily_by_class.parquet")
pq["date"] = pq.date.dt.strftime("%Y-%m-%d")
pq = pq[pq.date <= max(dates)]
K4 = ["date", "airport", "flight_type", "ac_code"]
raw["ap"] = raw.airport.str[:3]
agg = raw.groupby(["date", "ap", "flight_type", "ac_code"])[["arrivals", "departures"]].sum()
agg.index.names = K4
pqa = pq.groupby(K4)[["arrivals", "departures"]].sum()
both = agg.join(pqa, how="outer", lsuffix="_xls", rsuffix="_parquet").fillna(-1).astype(int)
bad = both[(both.arrivals_xls != both.arrivals_parquet) | (both.departures_xls != both.departures_parquet)]
bad.reset_index().to_csv(TABLES / "vision_vs_parser_tfmsc_xls_vs_parquet.csv", index=False)
print(f"TFMSC parquet vs raw xls on {len(all_days)} days: {len(both)} keys, {len(bad)} mismatching keys")

# 3c. vision rows directly vs parquet where the 4-key has a single weight class in the raw xls
nwc = raw.groupby(["date", "ap", "flight_type", "ac_code"]).weight_class.nunique()
for _, r in vis[vis.is_subtotal != "1"].iterrows():
    k4 = (r.date, r.airport[:3], r.flight_type, r.ac_code)
    if nwc.get(k4, 0) != 1:
        continue
    for c in ["departures", "arrivals"]:
        p = pqa.loc[k4, c] if k4 in pqa.index else None
        add("tfmsc_parquet", r.page, "|".join(k4), c, int(r[c]), p)

# 3d. the PDF's own subtotal logic. Some PDF "Sub-Total for X" rows do not equal the sum of their group
# (e.g. "Sub-Total for Domestic" = 627 at HND whose whole-airport total is 63). Hypothesis: the FAA report
# writer closes a subtotal level only when THAT column's own value changes between consecutive rows, never
# when a parent level changes, so e.g. LAS-Domestic rows keep accumulating into the next VGT/HND-Domestic
# group. Re-create that logic on the raw xls rows (PDF order) and compare EVERY vision subtotal row to it.
sim, acc = {}, {l: [0, 0, 0] for l in LEV}
R = raw[LEV + VCOL + ["pdf_rn"]].to_dict("records")
for i, r in enumerate(R):
    nx = R[i + 1] if i + 1 < len(R) else None
    for l in reversed(LEV):                       # deepest level first, as the PDF prints them
        acc[l] = [a + r[c] for a, c in zip(acc[l], VCOL)]
    for l in reversed(LEV):
        if nx is None or nx[l] != r[l]:           # only this level's own value is checked
            sim[(r["pdf_rn"], l, r[l])] = acc[l]
            acc[l] = [0, 0, 0]
for pg, d in vis.groupby("page"):
    d = d.reset_index(drop=True)
    nums = [int(x) if st != "1" else None for x, st in zip(d.row_num, d.is_subtotal)]
    for i, r in d[d.is_subtotal == "1"].iterrows():
        prev, nxt = [x for x in nums[:i] if x], [x for x in nums[i:] if x]
        after = prev[-1] if prev else nxt[0] - 1  # PDF row the subtotal is printed under
        lvl = [l for l in LEV if r[l] != ""][-1]  # deepest level named = the "Sub-Total for X" label
        got = sim.get((after, lvl, r[lvl]))
        for j, c in enumerate(VCOL):
            add("tfmsc_pdf_subtotal_logic", pg, f"after pdf row {after}|Sub-Total for {r[lvl]}", c, int(r[c]),
                None if got is None else got[j])

# ------------------------------------------------------------- write + summary
res = pd.DataFrame(out)
# tag each compared cell with the swarm batch its page came from
fam = res.source.map(lambda s: "tfmsc" if s.startswith("tfmsc") else s)
res.insert(2, "batch", ["new" if pg in NEW_PAGES[f] else "earlier" for f, pg in zip(fam, res.page)])
res.to_csv(TABLES / "vision_vs_parser_all.csv", index=False)
chk = res[res.match.notna()]
print(chk.groupby(["source", "batch"]).match.agg(["size", "sum", "mean"]))
print(res[res.match == False].to_string())   # noqa: E712  (every mismatch, for the write-up)

# ------------------------------------------------------------- log this check (no performance metrics: data QA only)
from src.lib.runlog import log_run  # noqa: E402
rates = chk.groupby("source").match.agg(["size", "sum"])
log_run(step="data_qa", sleeve="none", variant="vision_vs_parser_all",
        params={"vision_dir": "data/raw/vision", "tfmsc_days": f"2015-01-01..{max(dates)}"},
        sample="data_qa", metrics={},
        notes="cells matched/compared: " + "; ".join(f"{s}={int(r['sum'])}/{int(r['size'])}" for s, r in rates.iterrows())
              + ". Raw-count transcription check only (some OPSNET pages are dated 2025-26; no signals/returns computed).")
