"""
tests/test_factor_airport.py  --  independent tester for job "airport"
(src/step0q_harry_reid.py -> data/factors/harry_reid_monthly.csv)

Run:  python -m pytest -q tests/test_factor_airport.py
      (network tests re-download 5 random months live; set AIRPORT_OFFLINE=1 to skip)

Sources used by these tests (same as the builder's):
  Clark County Department of Aviation | Monthly Airport Traffic Report ("Traffic Summary" PDF) |
  https://www.harryreidairport.com/business/airport-operations/financial-reporting-statistics/airport-activity/<YEAR>-aviation-statistics |
  accessed 2026-10-03 | public government record, site terms of use
"""
import os
import random
import re

import pandas as pd
import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "factors" / "harry_reid_monthly.csv"
SCRIPT = ROOT / "src" / "step0q_harry_reid.py"
YEAR_PAGE = ("https://www.harryreidairport.com/business/airport-operations/"
             "financial-reporting-statistics/airport-activity/{y}-aviation-statistics")
UA = {"User-Agent": "Mozilla/5.0 (research test script)"}

LEVELS = ["ops_air_carrier", "ops_air_taxi", "ops_general_aviation", "ops_military", "ops_total",
          "pax_domestic_total", "pax_intl_total", "pax_other_total", "pax_total",
          "cargo_express_lbs", "cargo_freight_lbs", "cargo_mail_lbs", "cargo_total_lbs"]


@pytest.fixture(scope="module")
def df():
    d = pd.read_csv(CSV)
    d["per"] = pd.PeriodIndex(d["month"], freq="M")
    d["pub"] = pd.to_datetime(d["public_date"])
    d["lag"] = (d["pub"] - d["per"].dt.end_time.dt.normalize()).dt.days
    return d


# ------------------------------------------------------------------ structure
def test_columns_and_coverage(df):
    for c in LEVELS + ["public_date", "public_date_source"] + [c + "_yoy" for c in LEVELS]:
        assert c in df.columns, c
    assert df["month"].iloc[0] == "2015-01"
    assert df["month"].is_unique
    # contiguous monthly index (pct_change(12) relies on this)
    assert (df["per"].diff().dropna().apply(lambda x: x.n) == 1).all()
    have = df[df["pax_total"].notna()]
    assert have["month"].min() == "2019-01" and len(have) >= 90


def test_internal_sums(df):
    h = df[df["pax_total"].notna()]
    ops = h[["ops_air_carrier", "ops_air_taxi", "ops_general_aviation", "ops_military"]].sum(axis=1)
    assert (ops - h["ops_total"]).abs().max() <= 1
    pax = h[["pax_domestic_total", "pax_intl_total", "pax_other_total"]].sum(axis=1)
    assert (pax - h["pax_total"]).abs().max() <= 1
    for seg in ["domestic", "intl", "other"]:
        s = h[f"pax_{seg}_deplaned"] + h[f"pax_{seg}_enplaned"]
        assert (s - h[f"pax_{seg}_total"]).abs().max() <= 1, seg
    # zero cells are printed as '-' in the PDF (e.g. International, Apr/May 2020)
    assert (h.loc[h["month"].isin(["2020-04", "2020-05"]), "pax_intl_total"] == 0).all(),         "'-' (zero) cells parsed as the NEXT number (prior-year value)"
    cg = h[["cargo_express_lbs", "cargo_freight_lbs", "cargo_mail_lbs"]].sum(axis=1)
    assert ((cg - h["cargo_total_lbs"]).abs() / h["cargo_total_lbs"]).max() < 0.001


def test_units_plausible(df):
    h = df[df["pax_total"].notna()]
    pre = h[h["month"] >= "2022-01"]
    assert pre["pax_total"].between(2.5e6, 5.5e6).all()          # persons / month
    assert pre["ops_total"].between(30_000, 60_000).all()        # operations / month
    assert pre["cargo_total_lbs"].between(5e6, 40e6).all()       # pounds (not tons, not kg)


def test_annual_totals(df):
    y = df.assign(yr=df["month"].str[:4]).groupby("yr")["pax_total"].sum(min_count=12)
    assert abs(y["2019"] / 51.5e6 - 1) < 0.01
    assert abs(y["2024"] / 58.4e6 - 1) < 0.01


def test_yoy_matches_levels(df):
    s = df.set_index("month")["pax_total"]
    exp = (s / s.shift(12) - 1) * 100
    got = df.set_index("month")["pax_total_yoy"]
    m = exp.notna()
    assert (exp[m] - got[m]).abs().max() < 1e-6


def test_opsnet_ga_crosscheck(df):
    p = ROOT / "data" / "opsnet_monthly.csv"
    if not p.exists():
        pytest.skip("no opsnet file")
    o = pd.read_csv(p)
    col = [c for c in o.columns if "LAS" in c and "ga" in c.lower()]
    if not col:
        pytest.skip("no LAS GA column")
    mcol = o.columns[0]
    o["month"] = pd.to_datetime(o[mcol]).dt.strftime("%Y-%m")
    j = df.merge(o[["month", col[0]]], on="month").dropna(subset=["ops_general_aviation", col[0]])
    assert len(j) > 60
    assert j["ops_general_aviation"].corr(j[col[0]]) > 0.9


# ------------------------------------------------------------- no look-ahead
def test_public_date_never_before_month_end(df):
    h = df[df["pax_total"].notna()]
    assert h["pub"].notna().all(), "every data row needs a public_date"
    assert (h["lag"] >= 14).all(), h.loc[h["lag"] < 14, ["month", "public_date"]]


def test_rule_dates_are_last_business_day_t2(df):
    """NOTE: the builder's code implements last business day of month t+2 (more
    conservative) although its docstring / source label say 't+1'. We test what is
    implemented; the label mismatch is reported as a note."""
    r = df[df["public_date_source"].str.startswith("rule")]
    for _, row in r.iterrows():
        nxt = (row["per"] + 2)
        exp = pd.bdate_range(nxt.start_time, nxt.end_time)[-1]
        assert row["pub"] == exp, row["month"]


def test_rule_not_less_conservative_than_observed(df):
    """Any fallback-dated month -- pure rule (no usable metadata at all) or an
    implausible-metadata month floored at its own creationDate -- must not be
    EARLIER than what the observed (plausible metadata) release lags show. If a
    large share of observed lags exceed the fallback, it leaks future data for
    those months."""
    obs = df[df["public_date_source"] == "pdf_metadata_creation_date"]["lag"]
    fallback = df[df["public_date_source"].str.startswith("rule")
                  | (df["public_date_source"] == "pdf_metadata_creation_date_implausible_lag")]["lag"]
    assert len(fallback) > 0
    assert fallback.min() >= obs.quantile(0.75), (fallback.min(), obs.quantile(0.75))


def test_sources_cited_in_script():
    txt = SCRIPT.read_text(encoding="utf-8")[:6000]
    for k in ["publisher", "title", "harryreidairport.com", "accessed", "licence"]:
        assert k in txt, k


# ---------------------------------------------------------- live re-fetch (5)
def _num(s):
    return float(s.replace(",", ""))


def _parse_first(text, label):
    """Independent parser: first integer after the label line."""
    m = re.search(re.escape(label) + r"\s*\n\s*([\d,]+)\s*\n", text)
    return _num(m.group(1)) if m else None


@pytest.mark.skipif(os.environ.get("AIRPORT_OFFLINE") == "1", reason="offline")
def test_live_refetch_5_random_months(df, tmp_path):
    requests = pytest.importorskip("requests")
    fitz = pytest.importorskip("pymupdf")
    months = df[df["pax_total"].notna()]["month"].tolist()
    picks = random.Random(int(os.environ.get("AIRPORT_SEED", "7"))).sample(months, 5)
    abbr = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    checked = []
    for mo in picks:
        y, m = mo.split("-")
        try:
            html = requests.get(YEAR_PAGE.format(y=y), headers=UA, timeout=30).text
        except Exception as e:
            pytest.skip(f"network: {e}")
        links = re.findall(r'//assets\.ctfassets\.net/[^"\s]+?\.pdf', html)
        cand = [l for l in links if re.search(fr"{y}-{m}_?Traffic_Summary\.pdf$", l)] or \
               [l for l in links if f"Traffic_Summary_Report_-_{abbr[int(m)-1]}_{y}" in l
                and "Cargo" not in l and "Passengers" not in l]
        assert cand, f"no PDF link for {mo} on live year page"
        pdf = tmp_path / f"{mo}.pdf"
        pdf.write_bytes(requests.get("https:" + cand[-1], headers=UA, timeout=60).content)
        text = "".join(p.get_text() for p in fitz.open(pdf)).replace("\xa0", " ")
        row = df[df["month"] == mo].iloc[0]
        for label, col in [("Air Carrier", "ops_air_carrier"), ("General Aviation", "ops_general_aviation"),
                           ("Military", "ops_military"), ("International", "pax_intl_total"),
                           ("Domestic", "pax_domestic_total")]:
            v = _parse_first(text, label)
            assert v is not None, (mo, label)
            assert v == row[col], (mo, col, v, row[col])
        totals = [_num(x) for x in re.findall(r"Grand Total\s*\n\s*([\d,]+)\s*\n", text)]
        assert totals[0] == row["ops_total"] and totals[1] == row["pax_total"], (mo, totals[:3])
        assert abs(totals[2] - row["cargo_total_lbs"]) <= 1, (mo, totals[2])
        checked.append(mo)
    print("live-checked:", checked)
    assert len(checked) == 5
