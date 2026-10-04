"""Independent tester for job "macau" (data/factors/macau_monthly.csv).
Re-fetches random months LIVE from DICJ (not the builder's cache) and checks values,
units, coverage, and the no-look-ahead public_date rule.
Source: DICJ | Monthly Gross Revenue from Games of Fortune | 
https://www.dicj.gov.mo/web/en/information/DadosEstat_mensal/<year>/report_en.xml | accessed 2026-10-03
Run: python -m pytest -q tests/test_factor_macau.py
"""
import random, re, xml.etree.ElementTree as ET
from pathlib import Path
import pandas as pd, requests

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data/factors/macau_monthly.csv"
URL = "https://www.dicj.gov.mo/web/en/information/DadosEstat_mensal/{y}/report_en.xml"
MON = {m: i + 1 for i, m in enumerate("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split())}
df = pd.read_csv(CSV, parse_dates=["month", "public_date"])

def live(year):
    """{month: (ggr, dicj_yoy_pct)} parsed from DICJ live XML, own-year column."""
    x = ET.fromstring(requests.get(URL.format(y=year), headers={"User-Agent": "Mozilla/5.0"}, timeout=30).content)
    assert "MOP million" in (x.findtext(".//REMARKS") or "")          # unit check
    out = {}
    for r in x.findall(".//DATA/RECORD"):
        c = [(d.text or "").strip() for d in r.findall("DATA")]
        if c and c[0] in MON and re.match(r"^[\d,]+$", c[1]):
            out[MON[c[0]]] = (float(c[1].replace(",", "")), c[3])
    return out

def test_random_months_match_live_dicj():
    rng = random.Random()
    rows = df.sample(6, random_state=rng.randint(0, 9999))
    for _, r in rows.iterrows():
        v, var = live(r.month.year)[r.month.month]
        print(r.month.date(), r.macau_ggr_mop_m, v, var)
        assert abs(v - r.macau_ggr_mop_m) < 0.5
        if var.endswith("%"):                                          # DICJ's own YoY
            assert abs(float(var[:-1]) / 100 - r.macau_ggr_yoy) < 0.0011

def test_validation_totals():
    a = df.groupby(df.month.dt.year).macau_ggr_mop_m.sum()
    assert abs(a[2019] - 292_455) < 300 and abs(a[2024] - 226_782) < 300

def test_coverage_contiguous():
    assert df.month.min() == pd.Timestamp("2015-01-01")
    assert (df.month.diff().dropna().dt.days.between(28, 31)).all()
    assert df.macau_ggr_mop_m.notna().all() and (df.macau_ggr_mop_m > 0).all()

def test_no_lookahead():
    month_end = df.month + pd.offsets.MonthEnd(0)
    assert (df.public_date > month_end).all()
    assert (df.public_date == df.month + pd.offsets.MonthBegin(1)).all()
    assert df.public_date.max() <= pd.Timestamp.today().normalize()

def test_sources_cited_in_script():
    s = (ROOT / "src/step0r_macau.py").read_text(encoding="utf-8")
    for k in ["dicj.gov.mo", "Accessed", "Licence", "asgam.com"]:
        assert k in s
