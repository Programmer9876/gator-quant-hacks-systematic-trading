"""
Independent tester checks for job "factor_library" (src/step0u_factor_library.py, src/lib/factors.py).

Run:  python -m pytest tests/test_factor_library.py -q
Network tests re-fetch the ORIGINAL sources (DICJ XML, FRED CSV) and skip if offline.

Sources re-fetched (accessed 2026-10-03):
  DICJ | Monthly Gross Revenue from Games of Fortune | https://www.dicj.gov.mo/web/en/information/DadosEstat_mensal/{year}/report_en.xml | public Macao SAR gov stats
  FRED (St. Louis Fed) | UNRATE, UMCSENT | https://fred.stlouisfed.org/graph/fredgraph.csv?id=<CODE> | public
Actual release dates used for the look-ahead check (shutdown-delayed releases):
  BLS Employment Situation for Sep-2025: released 2025-11-20 (delayed by Oct-Nov 2025 federal shutdown)
  BEA Personal Income & Outlays for Sep-2025: released 2025-12-05 (same shutdown)
  BEA Personal Income for Dec-2018: released 2019-03-01 (Dec-2018/Jan-2019 shutdown)
  (also documented in src/step0f_market_data.py SHUTDOWN_WINDOWS, the upstream owner of these columns)
"""
import io
import re

import pandas as pd
import pytest
import requests

from src.config import DATA
from src.lib.factors import as_of

FM = pd.read_csv(DATA / "factors_monthly.csv")
CAT = pd.read_csv(DATA / "factor_catalog.csv")
VALUE_COLS = [c for c in FM.columns if c != "month" and not c.endswith("__public")]
UA = {"User-Agent": "Mozilla/5.0"}


def _get(url):
    try:
        r = requests.get(url, headers=UA, timeout=30)
        r.raise_for_status()
        return r.text
    except Exception as e:  # offline -> skip, not fail
        pytest.skip(f"network unavailable: {e}")


# ---------------- structure / spec ----------------
def test_months_contiguous_from_2015():
    m = pd.PeriodIndex(FM["month"], freq="M")
    assert str(m[0]) == "2015-01"
    assert all((b - a).n == 1 for a, b in zip(m[:-1], m[1:]))


def test_every_factor_has_public_column_and_catalog_row():
    for c in VALUE_COLS:
        assert c + "__public" in FM.columns, c
    assert set(CAT["factor"]) == set(VALUE_COLS)


def test_catalog_columns():
    need = ["factor", "description", "units", "frequency", "source_publisher", "source_url", "citation",
            "release_rule", "public_date_kind", "first_month", "last_month", "n_missing", "job"]
    assert list(CAT.columns) == need
    assert CAT["public_date_kind"].isin(["actual", "rule"]).all()


def test_every_factor_has_a_real_source_url():
    """Spec: every source cited. 'see <script> header' is not a URL."""
    bad = CAT[~CAT["source_url"].astype(str).str.startswith("http")]
    assert bad.empty, f"{len(bad)} factors lack a source URL, e.g. {bad.factor.head(3).tolist()}"


def test_airport_pdf_metadata_rows_marked_rule():
    """FX-D4: a PDF creation date is not a posting date. The airport dates are creation date + 2 US
    business days (an estimate), so the catalog labels them 'rule', not 'actual'."""
    kinds = CAT[CAT.factor.str.startswith("airport_")]["public_date_kind"]
    assert (kinds == "rule").all()


# ---------------- no look-ahead ----------------
def test_public_never_before_month_end():
    """A month's value can never be public before that month has ended."""
    me = pd.PeriodIndex(FM["month"], freq="M").end_time.normalize()
    for c in VALUE_COLS:
        pub = pd.to_datetime(FM[c + "__public"])
        ok = FM[c].isna() | pub.isna() | (pub.values >= me.values)
        assert ok.all(), f"{c}: public before month-end in {FM.loc[~ok, 'month'].tolist()[:3]}"


@pytest.mark.parametrize("col,month,actual_release", [
    ("mkt_unemployment", "2025-09", "2025-11-20"),
    ("mkt_real_disp_income", "2025-09", "2025-12-05"),
    ("mkt_personal_saving_rate", "2025-09", "2025-12-05"),
    ("mkt_real_disp_income", "2018-12", "2019-03-01"),
])
def test_macro_public_not_before_actual_release(col, month, actual_release):
    """Shutdown-delayed releases: rule 'last bday of t+1' dates them weeks too early -> LOOK-AHEAD."""
    r = FM[FM.month == month].iloc[0]
    if pd.isna(r[col]):
        pytest.skip("value missing")
    assert pd.Timestamp(r[col + "__public"]) >= pd.Timestamp(actual_release), \
        f"{col} {month} public {r[col + '__public']} < real release {actual_release}"


@pytest.mark.parametrize("d", ["2016-03-15", "2019-08-01", "2020-05-20", "2023-04-02", "2025-11-01"])
def test_as_of_only_returns_published_values(d):
    known = as_of(d)
    ts = pd.Timestamp(d)
    for f, v in known.items():
        pub = pd.to_datetime(FM[f + "__public"])
        rows = FM[(pub <= ts) & FM[f].notna()]
        assert len(rows), f
        assert rows[f].iloc[-1] == v, f


def test_as_of_macau_timing():
    known = as_of("2024-06-15")
    may = FM.loc[FM.month == "2024-05", "macau_macau_ggr_mop_m"].iloc[0]
    assert known["macau_macau_ggr_mop_m"] == may


# ---------------- re-fetch from original sources ----------------
def _dicj(year, mon):
    xml = _get(f"https://www.dicj.gov.mo/web/en/information/DadosEstat_mensal/{year}/report_en.xml")
    m = re.search(rf'<DATA css="formheading">{mon}</DATA><DATA>([\d,]+)</DATA>', xml)
    return float(m.group(1).replace(",", ""))


@pytest.mark.parametrize("month", ["2016-11", "2019-07", "2023-03"])
def test_refetch_dicj_ggr(month):
    p = pd.Period(month, "M")
    src = _dicj(p.year, p.strftime("%b"))
    lib = FM.loc[FM.month == month, "macau_macau_ggr_mop_m"].iloc[0]
    assert lib == pytest.approx(src, rel=1e-6)


@pytest.mark.parametrize("code,col,month", [("UNRATE", "mkt_unemployment", "2020-04"),
                                            ("UMCSENT", "mkt_consumer_sentiment", "2024-12")])
def test_refetch_fred(code, col, month):
    df = pd.read_csv(io.StringIO(_get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}")))
    df.columns = ["date", "v"]
    src = float(df.loc[df.date == f"{month}-01", "v"].iloc[0])
    lib = FM.loc[FM.month == month, col].iloc[0]
    assert lib == pytest.approx(src, abs=1e-6)
