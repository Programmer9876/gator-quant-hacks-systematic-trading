"""
check_vision_vs_parser_ngcb.py  --  independent TEST: NGCB vision transcriptions vs the code parser

What it does (read-only on all inputs, runs in about a second):
  1. For each of the 16 "check" months (data/raw/vision/ngcb_check_<YYYY-MM>.csv) it compares
     the eye-transcribed Las Vegas Strip "Current Month" numbers with the parser output
     data/strip_gaming_monthly.csv (built by src/step0d_strip_gaming.py):
        Baccarat             win / win%  ->  bacc_only_win / bacc_only_hold
        Mini-Baccarat        win / win%  ->  minibacc_win  / minibacc_hold
        (Baccarat + Mini)    win         ->  bacc_win  (the parser's combined baccarat column)
        Total Games & Tables win / win%  ->  table_win / table_hold
        Total Slot Machines  win / win%  ->  slot_win  / slot_hold
        Total Gaming         win         ->  strip_total_win
     (the parser stores holds as fractions, so we multiply by 100 to compare with the printed %)
  2. Same comparison for the two scanned months 2020-04 and 2020-05
     (data/raw/vision/ngcb_strip_2020-0X.csv). The parser leaves these months blank because the
     PDFs are image scans with no text layer, so here we report "parser blank" instead of a match.
     Location counts are compared too (table_num_locations, slot_num_locations).
  3. A 3-month-block arithmetic check for 2020-04 / 2020-05. Each report page also prints a
     "Three Months" block (Feb-Apr on the April page, Mar-May on the May page). The tester read
     those totals off the rendered page (constants below). The parser's Feb/Mar 2020 values plus
     the vision Apr/May values should add up to them, within $1-2k of rounding.
Writes:
  results/tables/vision_vs_parser_ngcb.csv
     columns: month, row_label, field, vision_value, parser_column, parser_value, match, explanation
  results/tables/vision_vs_parser_ngcb_3month.csv   (check 3)
Run from the project root:  python -m src.check_vision_vs_parser_ngcb
"""
import glob
import math

import pandas as pd

from src.config import DATA, TABLES

VIS = DATA / "raw" / "vision"

# vision row label -> (parser win column, parser hold column or None)
ROW_MAP = {
    "Baccarat": ("bacc_only_win", "bacc_only_hold"),
    "Mini-Baccarat": ("minibacc_win", "minibacc_hold"),
    "Total Games & Tables": ("table_win", "table_hold"),
    "Total Slot Machines": ("slot_win", "slot_hold"),
    "Total Gaming": ("strip_total_win", None),
}
# location-count columns (only the 2020 scan CSVs have a "locations" column)
LOC_MAP = {"Total Games & Tables": "table_num_locations",
           "Total Slot Machines": "slot_num_locations"}

WIN_TOL = 0.5      # win is a whole number of $ thousands -> must be identical
PCT_TOL = 0.005    # win% is printed with 2 decimals -> identical up to float noise


def is_blank(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


def compare(month, label, field, vis_val, pcol, par_val, tol):
    """Return one result row. match is 'yes', 'NO', 'parser_blank', or 'both_blank'."""
    if is_blank(vis_val) and is_blank(par_val):
        match, why = "both_blank", "blank on the printed page and blank in the parser"
    elif is_blank(par_val):
        match, why = "parser_blank", "parser has no value (scanned PDF, no text layer); vision value is the only source"
    elif is_blank(vis_val):
        match, why = "NO", "vision blank but parser has a value"
    elif abs(vis_val - par_val) <= tol:
        match, why = "yes", ""
    else:
        match, why = "NO", "values differ"
    return {"month": month, "row_label": label, "field": field, "vision_value": vis_val,
            "parser_column": pcol, "parser_value": par_val, "match": match, "explanation": why}


def main():
    parsed = pd.read_csv(DATA / "strip_gaming_monthly.csv").set_index("month")

    files = sorted(glob.glob(str(VIS / "ngcb_check_*.csv"))) + \
            sorted(glob.glob(str(VIS / "ngcb_strip_2020-0*.csv")))
    out = []
    for f in files:
        vis = pd.read_csv(f)
        month = str(vis["month"].iloc[0])
        p = parsed.loc[month]
        for _, r in vis.iterrows():
            label = r["row_label"]
            # the 2020-05 file calls the slot "Other" row "Other (slots)"; we don't compare it anyway
            if label not in ROW_MAP:
                continue
            win_col, hold_col = ROW_MAP[label]
            out.append(compare(month, label, "win_amount_k", r["win_amount_k"],
                               win_col, p[win_col], WIN_TOL))
            if hold_col is not None:
                par_pct = p[hold_col] * 100.0  # fraction -> percent (NaN stays NaN)
                out.append(compare(month, label, "win_percent", r["win_percent"],
                                   hold_col + " x100", par_pct, PCT_TOL))
            if "locations" in vis.columns and label in LOC_MAP:
                out.append(compare(month, label, "locations", r["locations"],
                                   LOC_MAP[label], p[LOC_MAP[label]], WIN_TOL))
        # combined baccarat (the column the models actually use)
        b = vis.set_index("row_label")["win_amount_k"]
        if "Baccarat" in b.index and "Mini-Baccarat" in b.index:
            vis_comb = b["Baccarat"] + b["Mini-Baccarat"]
            out.append(compare(month, "Baccarat + Mini-Baccarat", "win_amount_k", vis_comb,
                               "bacc_win", p["bacc_win"], WIN_TOL))

    res = pd.DataFrame(out)
    res.to_csv(TABLES / "vision_vs_parser_ngcb.csv", index=False)

    # ---------------------------------------------------------- check 3: 3-month blocks
    # Read by the tester off the rendered report pages (pypdfium2, page index 14).
    # April-2020 page, "Three Months - 2/1/2020 to 4/30/2020" block:
    three_apr = {"bacc_only_win": 157472, "minibacc_win": 7434, "table_win": 427059,
                 "slot_win": 472431, "strip_total_win": 899490}
    # May-2020 page, "Three Months - 3/1/2020 to 5/31/2020" block:
    three_may = {"bacc_only_win": 42465, "minibacc_win": 1782, "table_win": 121857,
                 "slot_win": 185206, "strip_total_win": 307063}
    # vision current-month values for Apr/May (baccarat rows are blank on the page)
    vis_cur = {"2020-04": {"bacc_only_win": None, "minibacc_win": None, "table_win": 3326,
                           "slot_win": 70, "strip_total_win": 3397},
               "2020-05": {"bacc_only_win": None, "minibacc_win": None, "table_win": 3611,
                           "slot_win": 158, "strip_total_win": 3770}}
    chk = []
    for block, months, printed in [("Feb-Apr 2020 (April page)", ["2020-02", "2020-03", "2020-04"], three_apr),
                                   ("Mar-May 2020 (May page)", ["2020-03", "2020-04", "2020-05"], three_may)]:
        for col, printed_val in printed.items():
            total, parts, implied_from_blank = 0.0, [], []
            for m in months:
                if m in vis_cur:
                    v = vis_cur[m][col]
                    if v is None:          # blank on the page -> we solve for it below
                        implied_from_blank.append(m)
                        v = 0
                    src = "vision"
                else:
                    v, src = parsed.loc[m, col], "parser"
                total += v
                parts.append(f"{m}={v:,.0f}({src})")
            diff = printed_val - total
            note = ("rounding" if abs(diff) <= 2 else "CHECK")
            if implied_from_blank:
                note = f"implies {'+'.join(implied_from_blank)} = {diff:,.0f}"
            chk.append({"block": block, "column": col, "printed_3month": printed_val,
                        "sum_of_months": total, "diff": diff, "parts": "; ".join(parts),
                        "note": note})
    chk = pd.DataFrame(chk)
    chk.to_csv(TABLES / "vision_vs_parser_ngcb_3month.csv", index=False)

    # ---------------------------------------------------------- print a short summary
    print(res.groupby(["month", "match"]).size().unstack(fill_value=0).to_string())
    print("\nmismatches:", int((res["match"] == "NO").sum()))
    print(chk[["block", "column", "printed_3month", "sum_of_months", "diff", "note"]].to_string(index=False))


if __name__ == "__main__":
    main()
