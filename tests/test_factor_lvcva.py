"""Independent tester for job "lvcva" (data/factors/lvcva_monthly.csv).
Re-downloads LVCVA Year-to-Date workbooks LIVE (not the builder's cache), parses them
independently, and checks random months, units, coverage and the no-look-ahead public_date.
Source: LVCVA Research Center | Year-to-Date/Year-End Summary workbooks (URLs in
data/raw/factors/lvcva/_source_urls.csv, from
https://www.lvcva.com/research/reports/post/lvcva-executive-summary-of-southern-nevada-tourism-indicators/)
| accessed 2026-10-03 | public download, no explicit licence.
Run: python -m pytest -q tests/test_factor_lvcva.py
"""
import datetime as dt, io, random, re
from pathlib import Path
import openpyxl, pandas as pd, pytest, requests

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data/factors/lvcva_monthly.csv"
URLS = ROOT / "data/raw/factors/lvcva/_source_urls.csv"
df = pd.read_csv(CSV, dtype={"month": str}).set_index("month")

# independent label -> column map (labels compared with ALL whitespace removed)
LAB = {"VisitorVolume": "visitor_volume", "ConventionAttendance": "convention_attendance",
       "AvailableRoomInventory": "room_inventory", "TotalOccupancy": "total_occupancy",
       "AverageDailyRoomRate(ADR)": "adr", "RevenuePerAvailableRoom(RevPAR)": "revpar",
       "TotalEn/DeplanedPassengers": "las_passengers",
       "GamingRevenue:ClarkCounty": "clark_county_gaming_revenue",
       "GamingRevenue:LasVegasStrip": "strip_gaming_revenue"}

def live(year):
    """{(col, month_no): value} from the live 'Las Vegas <year>' levels block."""
    urls = pd.read_csv(URLS).set_index("year")["url"]
    b = requests.get(urls[str(year)], headers={"User-Agent": "Mozilla/5.0"}, timeout=60).content
    ws = next(w for w in openpyxl.load_workbook(io.BytesIO(b), data_only=True).worksheets
              if w.title.strip() == f"Las Vegas {year}")
    out = {}
    for r in ws.iter_rows(values_only=True):
        if r and r[0] == "Change from Previous Year":
            break                                    # levels block only
        key = re.sub(r"\s+", "", str(r[0] or ""))
        if key in LAB:
            for m in range(12):
                v = r[1 + 2 * m]
                if isinstance(v, (int, float)):
                    out[(LAB[key], m + 1)] = v * 100 if LAB[key] == "total_occupancy" else v
    return out

def test_random_months_match_live_source():
    months = random.Random(7).sample(list(df.index), 6) + ["2019-01", "2026-08"]
    cache, bad = {}, []
    for mo in months:
        y, m = int(mo[:4]), int(mo[5:])
        cache.setdefault(y, live(y))
        for col in LAB.values():
            src = cache[y].get((col, m))
            if src is None:
                continue
            got = df.loc[mo, col] if col in df.columns else None
            if got is None or pd.isna(got) or abs(got - src) > 1e-6 * max(1, abs(src)):
                bad.append((mo, col, src, got))
    assert not bad, f"mismatches vs live LVCVA workbook: {bad[:10]}"

def test_schema_has_spec_columns():
    need = ["visitor_volume", "convention_attendance", "total_occupancy", "adr", "revpar",
            "room_nights_occupied", "room_inventory", "las_passengers", "strip_gaming_revenue",
            "clark_county_gaming_revenue", "visitor_volume_yoy", "public_date"]
    missing = [c for c in need if c not in df.columns]
    assert not missing, f"missing columns: {missing}"

def test_units_and_ranges():
    for c in ["total_occupancy", "weekend_occupancy", "midweek_occupancy"]:
        assert df[c].between(0, 100).all() and df[c].max() > 1    # percent, not fraction
    assert df.loc["2019-06", "adr"] < 1000 and df["strip_gaming_revenue"].median() > 1e8  # dollars
    assert df["visitor_volume_yoy"].abs().max() > 1                  # percent, not fraction

def test_annual_validation():
    ann = df["visitor_volume"].groupby(df.index.str[:4]).sum()
    assert abs(ann["2019"] - 42.5e6) < 0.1e6 and abs(ann["2023"] - 40.8e6) < 0.1e6

def test_coverage_contiguous():
    p = pd.PeriodIndex(df.index, freq="M")
    assert all((b - a).n == 1 for a, b in zip(p[:-1], p[1:])) and str(p.min()) <= "2019-01"

def test_public_date_no_lookahead():
    pub = pd.to_datetime(df["public_date"])
    mend = pd.PeriodIndex(df.index, freq="M").to_timestamp(how="end")
    assert (pub.values > mend.values).all()                          # never before month ends
    assert (pub <= pd.Timestamp(dt.date.today())).all()               # nothing from the future
    assert pub.dt.dayofweek.lt(5).all() and df["public_date_is_rule_based"].all()
    # rule (after the look-ahead audit): last business day of t+1, or the first business day of t+2
    # once the NGCB release is added -- so the public month is t+1 or t+2, never earlier
    lag_m = (pd.PeriodIndex(pub, freq="M") - pd.PeriodIndex(df.index, freq="M")).map(lambda x: x.n)
    assert set(lag_m) <= {1, 2}

def test_clark_county_gaming_populated_and_yoy_consistent():
    # round-2 check: the ROW_MAP fix must populate Clark County gaming revenue for every month
    assert df["clark_county_gaming_revenue"].notna().all()
    cc = df["clark_county_gaming_revenue"].drop(["2020-04", "2020-05"])  # COVID casino closures ($3.7M Apr-2020 is real)
    assert cc.between(1e8, 2e9).all()      # whole dollars
    # LVCVA-published YoY (percent) should agree with YoY computed from our own levels
    for c in ["visitor_volume", "clark_county_gaming_revenue", "strip_gaming_revenue"]:
        calc = (df[c] / df[c].shift(12) - 1) * 100
        diff = (calc - df[f"{c}_yoy"]).dropna().abs()
        # LVCVA YoY uses its own (sometimes revised) prior-year base: 2022-06 gaming differs ~1.5-2.7pp
        assert len(diff) > 50 and diff.max() < 3 and diff.median() < 0.1, (c, diff.max())
