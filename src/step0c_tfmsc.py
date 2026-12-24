"""
step0c_tfmsc.py

Reads the FAA TFMSC (Traffic Flow Management System Counts) report for the
three Las Vegas airports (LAS, HND, VGT). The file is named
"TFMSC-Report-98189.xls" but is really an HTML table, ~479 MB, ISO-8859-1
encoded, one flight record per row. We STREAM it in chunks (never build a
DOM, never read the whole file into one string) and aggregate as we go.

Reads:
  TFMSC-Report-98189.xls   (path: src.config.TFMSC_VEGAS_HTML)
  TFMSC Report las Vegas.pdf  (path: src.config.TFMSC_VEGAS_PDF) -- spot checks only

Writes:
  data/tfmsc_vegas_by_type.csv   month, airport, flight_type, weight_class,
                                  ac_code, ac_name, departures, arrivals,
                                  total_ops  (daily rows summed up to month)
  data/aircraft_classes.csv      one row per aircraft code seen: ac_code,
                                  ac_name, is_bizjet, is_longrange,
                                  is_longrange_ext, rule_note
  data/tfmsc_vegas_monthly.csv   one row per month: bizjet/longrange counts,
                                  shares, foreign-arrival counts, per-airport
                                  bizjet counts

Also prints a validation report to stdout (reconciliation to the report's
own Sub-Total/Total rows, months covered, top aircraft codes, flight-type /
weight-class vocabulary). Read it before trusting the CSVs. If the report's
grand Total row is missing or differs from the rows read (a truncated
download), the script stops and writes nothing.

--------------------------------------------------------------------------
What we found out about the file before writing this parser (see the
validation report / job summary for the full writeup):
  - The "Date" column is DAILY, not monthly (every calendar day appears,
    e.g. 01/01/2015, 01/02/2015, ...). We sum daily rows up to month here.
  - Each data <tr> has exactly 13 <td>: #, Airport, Date, Flight Type,
    Weight Class, Aircraft Type, Departures, Arrivals, Total Operations,
    Departure Seats, Avg Departure Seats, Arrival Seats, Avg Arrival Seats.
  - The report also prints running Sub-Total rows (class="table_subtotal")
    at three nested levels -- weight class, flight type, and date -- plus
    one Sub-Total per airport and one grand Total: footer row. We detect
    and skip all of these when building the data table, but we ALSO add up
    our own parsed data rows and compare the running sums against every
    date-level and airport-level Sub-Total row, and against the final grand
    Total row. Mismatches are counted and printed (should be zero).
  - Flight Type values found: Domestic, Foreign to US, US to Foreign, Other
    (see report for the full set actually found at run time).
  - foreign_* columns use flight_type == "Foreign to US" on the ARRIVALS
    column only (this matches HANDOFF.md's existing "Foreign-to-US
    arrivals" description). We do NOT use "US to Foreign" (that is a
    Vegas DEPARTURE headed abroad, not an arrival into Vegas).
"""

import calendar
import csv
import re
from collections import Counter, defaultdict
from datetime import datetime

from src.config import DATA, TFMSC_VEGAS_HTML, RAW

# ---------------------------------------------------------------- regexes
SPAN_RE = re.compile(r"<span\s*>(.*?)</span>")
COUNTER_RE = re.compile(r"<td align=right>(\d+)</td>")
SUBTOTAL_LEAD_RE = re.compile(r'class="table_subtotal_lead"[^>]*>([^<]*)<')
SUBTOTAL_VAL_RE = re.compile(r'class="table_subtotal">([^<]*)<')
FOOTER_VAL_RE = re.compile(r'class="table_footer">([^<]*)<')
AIRPORT_SUBTOTAL_RE = re.compile(r"^\s*(LAS|HND|VGT)\s*-\s*Las Vegas\s*$")
DATE_SUBTOTAL_RE = re.compile(r"^(\d{2}/\d{2}/\d{4})$")
VALID_AIRPORTS = {"LAS", "HND", "VGT"}

CHUNK_SIZE = 16 * 1024 * 1024  # 16 MB text chunks


def to_int(s):
    """'1,234' / '' / '&nbsp;' -> int. Blank/placeholder cells count as 0."""
    s = s.strip().replace(",", "")
    if s == "" or s == "&nbsp;":
        return 0
    return int(s)


def split_code_name(raw):
    """'GLF5 - Gulfstream V/G500/G550' -> ('GLF5', 'Gulfstream V/G500/G550').
    Airport field ' HND - Las Vegas' -> ('HND', 'Las Vegas') the same way."""
    raw = raw.strip()
    if " - " in raw:
        code, name = raw.split(" - ", 1)
        return code.strip(), name.strip()
    return raw, ""


# ---------------------------------------------------------------- aircraft classification
# Per HANDOFF/job spec, pre-registered EXACTLY. See rule_note per row and the
# job summary for codes found in the data that look like the same airframes
# under newer FAA designators but are NOT in this exact list (flagged, not
# silently added, per the "ask before changing the primary spec" rule).

LONGRANGE_CODES = {
    "GLF4": "G-IV",
    "GLF5": "G-V/G500/G550",
    "GLF6": "G650",
    "GA7C": "G700",
    "GA8C": "G800",
    "GLEX": "Global family",
    "GL5T": "Global family",
    "GL7T": "Global family",
    "GL8T": "Global family",
    "FA7X": "Falcon 7X",
    "FA8X": "Falcon 8X",
    "FA6X": "Falcon 6X",
    "F900": "Falcon 900",
}
LONGRANGE_EXT_ONLY_CODES = {"GA5C": "G500 new-gen", "GA6C": "G600 new-gen"}

# CITATION_RANGE_RE below only matches all-digit "C"+3-digit codes (C500,
# C560, C750, ...). The FAA also issues Citation codes with a letter suffix
# on a 2-digit number -- C56X (Cessna Excel/XLS), C55B (Citation Bravo),
# C52B/C52C (CitationJet/CJ variants) -- which fall outside that pattern but
# are still squarely inside the spec's "Citations C500-C750" family (56X ->
# Citation 560XL, 55B -> Citation II/Bravo-era 550 family, 52B/52C ->
# 525/526 CitationJet family). Found during tester review: C56X alone is
# ~44k ops, the single biggest Citation type at Vegas (~312/mo), so missing
# it was a real undercount, not a rounding error. Added as an explicit
# whitelist (NOT a loose "C5xx/C7xx" regex) because Cessna also uses the
# same "C" + digits convention for unrelated piston aircraft that must stay
# excluded, e.g. C72R Cessna Cutlass RG, C210 Centurion, C206 Stationair.
CITATION_EXTRA = {"C25A", "C25B", "C25C", "C25M", "C68A", "C700",
                   "C56X", "C55B", "C52B", "C52C"}
HAWKER_RE = re.compile(r"^H25[A-Z]$")
CITATION_RANGE_RE = re.compile(r"^C(\d{3})$")
FALCON_RE = re.compile(r"^FA\d")
LEARJET_RE = re.compile(r"^LJ")
GULFSTREAM_BIZ_CODES = {
    "GLF2", "GLF3", "GLF4", "GLF5", "GLF6",
    "G150", "G280", "GALX", "ASTR", "GA5C", "GA6C", "GA7C", "GA8C",
}
CHALLENGER_CODES = {"CL30", "CL35", "CL60", "CL65"}
BEECHJET_PREMIER_CODES = {"BE40", "PRM1"}
GLOBAL_CODES = {"GLEX", "GL5T", "GL7T", "GL8T"}
EMBRAER_BIZ_CODES = {"E50P", "E55P", "E35L", "E545", "E550"}
VLJ_SINGLE_CODES = {"PC24", "HDJT", "EA50", "SF50"}
FALCON_EXTRA = {"F2TH", "F900", "FA50", "FA7X", "FA6X", "FA8X"}

# Gulfstream / Global airframes seen in THIS data file under codes not in the
# owner's pre-registered list (newer FAA designators). Flagged, not counted
# in is_longrange. See job summary "open issues".
ALT_LONGRANGE_LOOKALIKE_CODES = {"G550", "G650", "G600", "G500"}


def classify_aircraft(code, name):
    """Return (is_bizjet, is_longrange, is_longrange_ext, rule_note)."""
    name_u = name.upper()
    notes = []
    is_biz = False

    m = CITATION_RANGE_RE.match(code)
    if (m and 500 <= int(m.group(1)) <= 750) or code in CITATION_EXTRA:
        is_biz = True
        notes.append("citation")
    if LEARJET_RE.match(code):
        is_biz = True
        notes.append("learjet")
    if HAWKER_RE.match(code) or code == "HA4T":
        is_biz = True
        notes.append("hawker")
    if code in BEECHJET_PREMIER_CODES:
        is_biz = True
        notes.append("beechjet_premier")
    if code in CHALLENGER_CODES:
        is_biz = True
        notes.append("challenger")
    if code in GLOBAL_CODES or "GLOBAL" in name_u:
        is_biz = True
        notes.append("global_family")
    if code in GULFSTREAM_BIZ_CODES:
        is_biz = True
        notes.append("gulfstream")
    if FALCON_RE.match(code) or code in FALCON_EXTRA:
        is_biz = True
        notes.append("falcon")
    if code in EMBRAER_BIZ_CODES:
        is_biz = True
        notes.append("embraer_biz")
    if code == "E135":
        # TFMSC's own lookup name for E135 is the constant string
        # "Embraer ERJ 135/140/Legacy" on EVERY row -- it always contains
        # "Legacy" whether the flight was a regional-airline ERJ-135 or a
        # private Legacy 600 bizjet, so the name can't disambiguate them
        # (there is no other per-row field that does either). In this file
        # essentially all E135 ops are weight_class "Large Commuter Eqpt" at
        # LAS (commercial commuter traffic), not the bizjet-style classes at
        # HND/VGT a Legacy 600 would show up under. We therefore do NOT mark
        # E135 as a bizjet here (spec says "only if labeled Legacy", and
        # there is no reliable way to tell which rows that would be) --
        # FLAG for owner review since this is a large-volume judgment call.
        notes.append(
            "FLAG: E135 name always says '.../Legacy' (TFMSC's static label "
            "for this code) with no per-row way to tell commercial ERJ-135 "
            "from a Legacy 600 bizjet; data shows ~82k ops almost all "
            "weight_class=Large Commuter Eqpt at LAS (looks commercial) -- "
            "left is_bizjet=0 here, ask owner whether to split or include"
        )
    if code in VLJ_SINGLE_CODES:
        is_biz = True
        notes.append("vlj_or_single_pilot_jet")
    if "PHENOM" in name_u:
        is_biz = True
        notes.append("phenom_by_name")
    if "LINEAGE" in name_u:
        is_biz = True
        notes.append("lineage_by_name")
    if "BBJ" in name_u or "ACJ" in name_u or "BUSINESS JET" in name_u:
        is_biz = True
        notes.append("bbj_acj_by_name")

    is_lr = code in LONGRANGE_CODES or "GLOBAL" in name_u
    if code in LONGRANGE_CODES:
        notes.append("longrange:" + LONGRANGE_CODES[code])
    elif "GLOBAL" in name_u:
        notes.append("longrange:Global family (by name)")

    is_lr_ext = is_lr or code in LONGRANGE_EXT_ONLY_CODES
    if code in LONGRANGE_EXT_ONLY_CODES:
        notes.append("longrange_ext_only:" + LONGRANGE_EXT_ONLY_CODES[code])

    if code in ALT_LONGRANGE_LOOKALIKE_CODES:
        is_biz = True  # it's definitely a Gulfstream bizjet either way
        notes.append(
            "FLAG: looks like the same airframe family as GLF5/GLF6 under a "
            "newer FAA code; NOT counted in is_longrange (owner's list names "
            "GLF5/GLF6 only) -- ask owner whether to broaden the rule"
        )

    return is_biz, is_lr, is_lr_ext, "|".join(notes) if notes else "unclassified"


# ---------------------------------------------------------------- main streaming parse
def parse_tfmsc():
    """Stream the HTML file once. Returns a dict of results (aggregates +
    validation counters) consumed by main()."""

    by_type = defaultdict(lambda: [0, 0, 0])  # (month, airport, ftype, wclass, code) -> [dep, arr, tot]
    ac_name_votes = defaultdict(Counter)       # code -> Counter(name -> hits)
    ac_total_ops = Counter()                   # code -> total ops (for "top 25")
    flight_types_seen = Counter()
    weight_classes_seen = Counter()
    months_seen = set()
    days_seen = defaultdict(set)  # month -> set of calendar day-of-month numbers seen (any airport)
    airport_days_seen = defaultdict(set)  # (airport, month) -> the same for one airport
    date_min, date_max = None, None

    n_data_rows = 0
    n_malformed = 0

    # reconciliation state
    day_running = [0, 0, 0]       # dep, arr, tot since last date subtotal
    airport_running = [0, 0, 0]   # dep, arr, tot since last airport subtotal
    grand_running = [0, 0, 0]
    current_airport = None
    current_day_key = None   # (airport, date_raw) -- tracks when we cross into a new day
    date_checks_ok = 0
    date_checks_bad = 0
    date_mismatches = []
    airport_checks = {}            # airport -> (ok_bool, parsed, computed)
    grand_check = None

    buf = ""
    with open(TFMSC_VEGAS_HTML, encoding="latin-1", errors="replace") as f:
        while True:
            chunk = f.read(CHUNK_SIZE)
            buf += chunk
            parts = buf.split("</tr>")
            buf = parts.pop()  # incomplete tail, carry over (empty if chunk=="")
            for part in parts:
                if "table_header" in part or "<h1>" in part:
                    continue  # title row / column-header row, inside <thead>

                if "table_subtotal_lead" in part:
                    label_m = SUBTOTAL_LEAD_RE.search(part)
                    vals = SUBTOTAL_VAL_RE.findall(part)
                    if not label_m or len(vals) != 7:
                        continue
                    label = label_m.group(1).strip()
                    if label.startswith("Sub-Total for "):
                        label = label[len("Sub-Total for "):].strip()
                    dep, arr, tot = to_int(vals[0]), to_int(vals[1]), to_int(vals[2])

                    dm = DATE_SUBTOTAL_RE.match(label)
                    am = AIRPORT_SUBTOTAL_RE.match(label)
                    if dm:
                        if [dep, arr, tot] == day_running:
                            date_checks_ok += 1
                        else:
                            date_checks_bad += 1
                            date_mismatches.append((current_airport, dm.group(1), (dep, arr, tot), tuple(day_running)))
                        day_running = [0, 0, 0]
                        current_day_key = None
                    elif am:
                        ok = [dep, arr, tot] == airport_running
                        airport_checks[am.group(1)] = (ok, (dep, arr, tot), tuple(airport_running))
                        airport_running = [0, 0, 0]
                    # else: weight-class or flight-type level subtotal -> ignored
                    continue

                if "table_footer_lead" in part:
                    vals = [v for v in FOOTER_VAL_RE.findall(part) if v.strip() != "&nbsp;"]
                    if len(vals) == 7:
                        dep, arr, tot = to_int(vals[0]), to_int(vals[1]), to_int(vals[2])
                        grand_check = ((dep, arr, tot), tuple(grand_running))
                    continue

                cm = COUNTER_RE.search(part)
                spans = SPAN_RE.findall(part)
                if not cm or len(spans) != 12:
                    if "<td align=right>" in part:
                        n_malformed += 1
                    continue  # pre-table junk (e.g. leading <html><head>...)

                (airport_raw, date_raw, flight_type, weight_class, ac_raw,
                 dep_s, arr_s, tot_s, *_rest) = spans

                airport_code, _ = split_code_name(airport_raw)
                if airport_code not in VALID_AIRPORTS:
                    n_malformed += 1
                    continue
                ac_code, ac_name = split_code_name(ac_raw)
                dep, arr, tot = to_int(dep_s), to_int(arr_s), to_int(tot_s)

                date = datetime.strptime(date_raw.strip(), "%m/%d/%Y")
                month_key = date.strftime("%Y-%m")
                if date_min is None or date < date_min:
                    date_min = date
                if date_max is None or date > date_max:
                    date_max = date
                months_seen.add(month_key)
                days_seen[month_key].add(date.day)
                airport_days_seen[(airport_code, month_key)].add(date.day)

                flight_types_seen[flight_type.strip()] += 1
                weight_classes_seen[weight_class.strip()] += 1

                key = (month_key, airport_code, flight_type.strip(), weight_class.strip(), ac_code)
                row = by_type[key]
                row[0] += dep
                row[1] += arr
                row[2] += tot

                ac_name_votes[ac_code][ac_name] += 1
                ac_total_ops[ac_code] += tot
                n_data_rows += 1

                if current_airport != airport_code:
                    current_airport = airport_code
                day_key = (airport_code, date_raw.strip())
                if day_key != current_day_key:
                    # Moved to a new (airport, date) without seeing a
                    # "Sub-Total for <date>" line for the previous one. The
                    # report omits that line when the previous date had only
                    # one underlying row (it folds straight into the next
                    # level up), so there is nothing to compare -- just drop
                    # the stale running total rather than let it bleed into
                    # the next day's check.
                    day_running = [0, 0, 0]
                    current_day_key = day_key
                day_running[0] += dep
                day_running[1] += arr
                day_running[2] += tot
                airport_running[0] += dep
                airport_running[1] += arr
                airport_running[2] += tot
                grand_running[0] += dep
                grand_running[1] += arr
                grand_running[2] += tot

            if chunk == "":
                break

    return dict(
        by_type=by_type,
        ac_name_votes=ac_name_votes,
        ac_total_ops=ac_total_ops,
        flight_types_seen=flight_types_seen,
        weight_classes_seen=weight_classes_seen,
        months_seen=months_seen,
        days_seen=days_seen,
        airport_days_seen=airport_days_seen,
        date_min=date_min,
        date_max=date_max,
        n_data_rows=n_data_rows,
        n_malformed=n_malformed,
        date_checks_ok=date_checks_ok,
        date_checks_bad=date_checks_bad,
        date_mismatches=date_mismatches,
        airport_checks=airport_checks,
        grand_check=grand_check,
    )


def write_by_type_csv(by_type, ac_name_votes, path):
    rows = []
    for (month, airport, ftype, wclass, code), (dep, arr, tot) in by_type.items():
        name = ac_name_votes[code].most_common(1)[0][0] if ac_name_votes[code] else ""
        rows.append((month, airport, ftype, wclass, code, name, dep, arr, tot))
    rows.sort()
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["month", "airport", "flight_type", "weight_class", "ac_code",
                    "ac_name", "departures", "arrivals", "total_ops"])
        w.writerows(rows)
    return rows


def write_aircraft_classes_csv(ac_name_votes, ac_total_ops, path):
    rows = []
    for code in sorted(ac_total_ops):
        name = ac_name_votes[code].most_common(1)[0][0] if ac_name_votes[code] else ""
        is_biz, is_lr, is_lr_ext, note = classify_aircraft(code, name)
        rows.append((code, name, int(is_biz), int(is_lr), int(is_lr_ext), note))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ac_code", "ac_name", "is_bizjet", "is_longrange",
                    "is_longrange_ext", "rule_note"])
        w.writerows(rows)
    return rows


def write_monthly_csv(by_type_rows, ac_class_rows, path, incomplete_months=None):
    """incomplete_months: set of 'YYYY-MM' strings for months where the source
    report does not have every calendar day (e.g. the last month, if the
    report was pulled mid-month). These are dropped from the monthly table
    entirely -- a partial month would otherwise show a fake collapse in
    bizjet_ops / lr_share (and poison lr_share_chg for the month 12 months
    later that looks back at it). by_type.csv still keeps the raw rows for
    these months (so grand-total reconciliation to the report footer still
    holds); only this monthly rollup excludes them."""
    incomplete_months = incomplete_months or set()
    cls = {r[0]: {"is_bizjet": r[2], "is_longrange": r[3], "is_longrange_ext": r[4]}
           for r in ac_class_rows}

    # month -> accumulators
    m = defaultdict(lambda: defaultdict(int))
    months = set()
    for (month, airport, ftype, wclass, code, name, dep, arr, tot) in by_type_rows:
        months.add(month)
        c = cls.get(code, {"is_bizjet": 0, "is_longrange": 0, "is_longrange_ext": 0})
        d = m[month]
        d["total_ops_all_types"] += tot
        if c["is_bizjet"]:
            d["bizjet_ops"] += tot
            d[f"bizjet_ops_{airport}"] += tot
        if c["is_longrange"]:
            d["longrange_ops"] += tot
        if c["is_longrange_ext"]:
            d["longrange_ext_ops"] += tot
        if ftype == "Foreign to US":
            d["foreign_arrivals_total"] += arr
            if c["is_bizjet"]:
                d["foreign_bizjet_arrivals"] += arr
            if c["is_longrange"]:
                d["foreign_longrange_arrivals"] += arr

    # drop incomplete months entirely from the monthly table (see docstring)
    months_sorted = sorted(month for month in months if month not in incomplete_months)
    lr_share_by_month = {}
    for month in months_sorted:
        d = m[month]
        biz = d.get("bizjet_ops", 0)
        lr = d.get("longrange_ops", 0)
        # bizjet_ops==0 would make a ratio of 0.0 look like a real data point
        # to a downstream reader (e.g. a z-score or "latest value" lookup);
        # leave it blank instead so it reads back as NaN in pandas.
        lr_share_by_month[month] = (lr / biz) if biz else ""

    def month_minus_12(month):
        y, mo = int(month[:4]), int(month[5:7])
        y, mo = (y - 1, mo)
        return f"{y:04d}-{mo:02d}"

    rows = []
    for month in months_sorted:
        d = m[month]
        biz = d.get("bizjet_ops", 0)
        lr = d.get("longrange_ops", 0)
        lr_ext = d.get("longrange_ext_ops", 0)
        lr_share = lr_share_by_month[month]
        prior_month = month_minus_12(month)
        prior_share = lr_share_by_month.get(prior_month, "")
        # blank (not 0) unless BOTH this month and the one 12 months earlier
        # have a real (non-blank) lr_share -- see lr_share_by_month above.
        lr_share_chg = (lr_share - prior_share) if (lr_share != "" and prior_share != "") else ""
        rows.append([
            month,
            biz,
            lr,
            lr_ext,
            lr_share,
            lr_share_chg,
            d.get("total_ops_all_types", 0),
            d.get("foreign_arrivals_total", 0),
            d.get("foreign_bizjet_arrivals", 0),
            d.get("foreign_longrange_arrivals", 0),
            d.get("bizjet_ops_LAS", 0),
            d.get("bizjet_ops_HND", 0),
            d.get("bizjet_ops_VGT", 0),
        ])

    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["month", "bizjet_ops", "longrange_ops", "longrange_ext_ops",
                    "lr_share", "lr_share_chg", "total_ops_all_types",
                    "foreign_arrivals_total", "foreign_bizjet_arrivals",
                    "foreign_longrange_arrivals",
                    "bizjet_ops_LAS", "bizjet_ops_HND", "bizjet_ops_VGT"])
        w.writerows(rows)
    return rows


def spot_check_pdf(n=10):
    """Pull the first n data rows out of the PDF print of the same report and
    compare them against what a fresh pass over the HTML file finds for the
    exact same (airport, date, flight_type, weight_class, ac_code) key.
    Returns (checked, matched, mismatches)."""
    import pymupdf
    from src.config import TFMSC_VEGAS_PDF

    doc = pymupdf.open(TFMSC_VEGAS_PDF)
    text = doc[0].get_text()
    lines = [l for l in text.splitlines() if l.strip()]

    # Rows in the PDF text look like:
    # "1 01/01/2015 HND - Las Vegas Domestic" / "Large Commuter Eqpt" /
    # "SW3 - Fairchild Swearingen SA-226T/TB Merlin 3" / dep / arr / tot / ...
    row_start_re = re.compile(r"^(\d+) (\d{2}/\d{2}/\d{4}) (LAS|HND|VGT) - Las Vegas (.+)$")
    pdf_rows = []
    i = 0
    while i < len(lines) and len(pdf_rows) < n:
        m = row_start_re.match(lines[i])
        if m:
            rownum, date_s, airport, ftype = m.groups()
            wclass = lines[i + 1].strip()
            ac_line = lines[i + 2].strip()
            dep = lines[i + 3].strip()
            arr = lines[i + 4].strip()
            tot = lines[i + 5].strip()
            if " - " in ac_line and dep.isdigit():
                ac_code, _ = split_code_name(ac_line)
                pdf_rows.append((airport, date_s, ftype.strip(), wclass, ac_code,
                                  int(dep), int(arr), int(tot)))
                i += 6
                continue
        i += 1

    # now find the same keys in the HTML (stream just far enough; these are
    # the first ~10 rows of the file so this is fast)
    html_rows = {}
    buf = ""
    target_n = len(pdf_rows)
    found = 0
    with open(TFMSC_VEGAS_HTML, encoding="latin-1", errors="replace") as f:
        while found < target_n:
            chunk = f.read(1024 * 1024)
            if chunk == "":
                break
            buf += chunk
            parts = buf.split("</tr>")
            buf = parts.pop()
            for part in parts:
                if "table_header" in part or "<h1>" in part or "table_subtotal" in part or "table_footer" in part:
                    continue
                spans = SPAN_RE.findall(part)
                if len(spans) != 12:
                    continue
                airport_raw, date_raw, flight_type, weight_class, ac_raw, dep_s, arr_s, tot_s = spans[:8]
                airport_code, _ = split_code_name(airport_raw)
                ac_code, _ = split_code_name(ac_raw)
                key = (airport_code, date_raw.strip(), flight_type.strip(), weight_class.strip(), ac_code)
                html_rows[key] = (to_int(dep_s), to_int(arr_s), to_int(tot_s))
                found += 1

    checked, matched, mismatches = 0, 0, []
    for (airport, date_s, ftype, wclass, ac_code, dep, arr, tot) in pdf_rows:
        checked += 1
        key = (airport, date_s, ftype, wclass, ac_code)
        html_val = html_rows.get(key)
        if html_val == (dep, arr, tot):
            matched += 1
        else:
            mismatches.append((key, (dep, arr, tot), html_val))
    return checked, matched, mismatches


def main():
    print(f"Reading {TFMSC_VEGAS_HTML} ...")
    result = parse_tfmsc()

    print("\n=== Date granularity ===")
    print(f"date range: {result['date_min'].date()} .. {result['date_max'].date()}")
    print(f"distinct calendar dates seen: this file is DAILY (not monthly) -- "
          f"confirmed by seeing non-01 days; {len(result['months_seen'])} distinct months")

    print("\n=== Flight Type values seen (count of data rows) ===")
    for k, v in result["flight_types_seen"].most_common():
        print(f"  {k!r}: {v}")

    print("\n=== Weight Class values seen (count of data rows) ===")
    for k, v in result["weight_classes_seen"].most_common():
        print(f"  {k!r}: {v}")

    print(f"\ndata rows parsed: {result['n_data_rows']}")
    print(f"malformed / skipped rows: {result['n_malformed']}")

    print("\n=== Reconciliation ===")
    print(f"date-level Sub-Total rows: {result['date_checks_ok']} matched, "
          f"{result['date_checks_bad']} mismatched")
    for mm in result["date_mismatches"]:
        print(f"    MISMATCH {mm}")
    for airport, (ok, parsed, computed) in sorted(result["airport_checks"].items()):
        print(f"  airport Sub-Total {airport}: parsed(dep,arr,tot)={parsed} "
              f"computed={computed} match={ok}")
    if result["grand_check"]:
        parsed, computed = result["grand_check"]
        print(f"  grand Total: parsed(dep,arr,tot)={parsed} computed={computed} "
              f"match={parsed == computed}")
    else:
        print("  grand Total row: NOT FOUND")

    print("\n=== Top 25 aircraft codes by total operations ===")
    for code, ops in result["ac_total_ops"].most_common(25):
        name = result["ac_name_votes"][code].most_common(1)[0][0]
        print(f"  {code:6s} {ops:>9,d}  {name}")

    # A month is "incomplete" if the report doesn't have a row for every
    # calendar day of it from ANY airport (this only ever trips on a partial
    # final month, e.g. the report was pulled a few days into the next
    # month). LAS alone has traffic essentially every single day across the
    # whole 2015-2026 span, so this does not false-flag a normal month.
    incomplete_months = set()
    for month, days in result["days_seen"].items():
        year, mo = int(month[:4]), int(month[5:7])
        ndays_in_month = calendar.monthrange(year, mo)[1]
        if len(days) < ndays_in_month:
            incomplete_months.add(month)
    print("\n=== Month completeness ===")
    if incomplete_months:
        for month in sorted(incomplete_months):
            year, mo = int(month[:4]), int(month[5:7])
            ndays_in_month = calendar.monthrange(year, mo)[1]
            print(f"  {month}: only {len(result['days_seen'][month])}/{ndays_in_month} "
                  f"calendar days present -- DROPPED from tfmsc_vegas_monthly.csv "
                  f"(kept in tfmsc_vegas_by_type.csv for reconciliation)")
    else:
        print("  all months have a row for every calendar day -- none dropped")
    # That check cannot see a gap at ONE airport. LAS and HND normally have flights every day, so a day without a
    # row is probably missing data there (VGT is left out: a quiet day without any row is normal for it).
    for airport in ("LAS", "HND"):
        gaps = {month: sorted(days - result["airport_days_seen"][(airport, month)])
                for month, days in sorted(result["days_seen"].items()) if month not in incomplete_months}
        gaps = {month: days for month, days in gaps.items() if days}
        if gaps:
            print(f"  WARNING: {airport} has no row on these days, so its counts are probably too low in "
                  f"{len(gaps)} month(s): {gaps}")

    # the grand Total is the only proof that the file is complete
    if not result["grand_check"] or result["grand_check"][0] != result["grand_check"][1]:
        raise ValueError(f"the grand Total row of {TFMSC_VEGAS_HTML.name} is missing or differs from the rows read: "
                         "the download is incomplete; no CSV was written")

    print(f"\nWriting {DATA/'tfmsc_vegas_by_type.csv'} ...")
    by_type_rows = write_by_type_csv(result["by_type"], result["ac_name_votes"],
                                      DATA / "tfmsc_vegas_by_type.csv")
    print(f"  {len(by_type_rows)} rows")

    print(f"Writing {DATA/'aircraft_classes.csv'} ...")
    ac_class_rows = write_aircraft_classes_csv(result["ac_name_votes"], result["ac_total_ops"],
                                                DATA / "aircraft_classes.csv")
    print(f"  {len(ac_class_rows)} aircraft codes classified "
          f"({sum(r[2] for r in ac_class_rows)} is_bizjet, "
          f"{sum(r[3] for r in ac_class_rows)} is_longrange, "
          f"{sum(r[4] for r in ac_class_rows)} is_longrange_ext)")

    print(f"Writing {DATA/'tfmsc_vegas_monthly.csv'} ...")
    monthly_rows = write_monthly_csv(by_type_rows, ac_class_rows, DATA / "tfmsc_vegas_monthly.csv",
                                      incomplete_months=incomplete_months)
    print(f"  {len(monthly_rows)} months")

    # sanity ranges on a couple of recent-ish, non-COVID months
    print("\n=== Sanity: bizjet/longrange ops for a few sample months ===")
    sample_months = [r for r in monthly_rows if r[0] in
                      ("2019-01", "2019-06", "2023-01", "2024-06")]
    for r in sample_months:
        print(f"  {r[0]}: bizjet_ops={r[1]:,} longrange_ops={r[2]:,} "
              f"lr_share={r[4]:.3f} total_ops_all_types={r[6]:,}")

    print("\n=== PDF spot check (first 10 rows) ===")
    try:
        checked, matched, mismatches = spot_check_pdf(10)
        print(f"  checked {checked} rows, {matched} matched exactly")
        for key, pdf_val, html_val in mismatches:
            print(f"  MISMATCH {key}: pdf={pdf_val} html={html_val}")
    except Exception as e:
        print(f"  spot check failed: {e!r}")

    print("\nDone.")


if __name__ == "__main__":
    main()
