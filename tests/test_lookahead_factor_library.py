"""
Look-ahead audit, lens "factor_library" (results/lookahead_audit/factor_library.md).

Scope: src/step0p_lvcva.py, src/step0q_harry_reid.py, src/step0r_macau.py, src/step0s_extra_factors.py,
src/step0u_factor_library.py, src/step0v_online_gambling.py, src/lib/factors.py and their outputs
(data/factors/*, data/factors_monthly.csv, data/factor_catalog.csv).

Normal tests confirm behaviour that is correct. Tests marked xfail(strict=True) demonstrate a leak
(LA-factor_library-<n>): they fail today, and they will XPASS (and so fail the suite) once the leak is
fixed, so the marker must then be removed.

Offline: every external date used below was looked up once during the audit and is hard-coded with its
source (accessed 2026-10-03):
  * ALFRED first-release vintages: keyless https://alfred.stlouisfed.org/graph/alfredgraph.csv?id=<CODE>&vintage_date=...
    (observation absent in the vintage the day before the date given, present on it).
  * TSA throughput page, first Wayback captures:
    https://web.archive.org/web/20200321020324/https://www.tsa.gov/coronavirus/passenger-throughput (rows 3/4-3/19/2020 only)
    https://web.archive.org/web/20200701041817/https://www.tsa.gov/coronavirus/passenger-throughput (rows 3/1-6/29/2020)
  * AGA press releases (PR Newswire, 08:00 ET):
    https://www.prnewswire.com/news-releases/q1-2024-commercial-gaming-revenue-sets-new-quarterly-high-marks-13th-straight-month-of-industry-growth-302147204.html (2024-05-16)
    https://www.prnewswire.com/news-releases/commercial-gaming-off-to-fastest-start-ever-q1-revenue-tops-14-billion-301544573.html (2022-05-11)
  * DICJ release days via press: https://www.ggrasia.com/macau-casino-ggr-falls-3-4pct-in-full-year-2019-govt/ (2020-01-01),
    https://www.ggrasia.com/macau-september-ggr-down-13pct-on-august-govt (2023-10-01)
  * LVCVA Executive Summary PDFs (metadata creationDate): ES_Mar2024 2024-04-24, ES_Dec2023 2024-01-23, ES_Mar2025 2025-04-28
    https://assets.simpleviewcms.com/simpleview/image/upload/v1/clients/lasvegas/ES_Mar2024_97baa1e1-b274-42e2-b9f9-9e93c9bcd1d1.pdf
  * Harry Reid June 2025 numbers reported 2025-07-30 09:34:
    https://news3lv.com/news/local/harry-reid-airport-continues-to-see-decline-in-passengers-according-to-june-numbers

Run:  python -m pytest tests/test_lookahead_factor_library.py -q
"""
import os

import numpy as np
import pandas as pd
import pytest

from src.config import DATA
import src.lib.factors as factors

FM_PATH = DATA / "factors_monthly.csv"
FM = pd.read_csv(FM_PATH)
VALUE_COLS = [c for c in FM.columns if c != "month" and not c.endswith("__public")]
MONTH_END = pd.PeriodIndex(FM["month"], freq="M").to_timestamp(how="end").normalize()


def _pub(col: str) -> pd.Series:
    return pd.to_datetime(FM[col + "__public"])


def _row(month: str):
    return FM.index[FM["month"] == month][0]


def _public_of(col: str, month: str) -> pd.Timestamp:
    return _pub(col).loc[_row(month)]


# --------------------------------------------------------------------------------------------
# Confirming tests (correct behaviour)
# --------------------------------------------------------------------------------------------

def test_every_factor_has_a_public_column_and_every_value_a_date():
    missing = [c for c in VALUE_COLS if c + "__public" not in FM.columns]
    assert not missing
    no_date = [c for c in VALUE_COLS if (FM[c].notna() & _pub(c).isna()).any()]
    # FX-D3: TSA months 2019-01..2020-02 have a value but deliberately NO public date (TSA had
    # posted nothing yet), so as_of() never returns them. Nothing else may be blank.
    assert not [c for c in no_date if "tsa_checkpoint" not in c], no_date


def test_no_public_date_before_the_period_ends():
    # month-end itself is allowed only for traded prices (close is public on the last day)
    early = {c: int((FM[c].notna() & (_pub(c) < MONTH_END)).sum()) for c in VALUE_COLS}
    assert not {c: n for c, n in early.items() if n}, early
    same_day = [c for c in VALUE_COLS if (FM[c].notna() & (_pub(c) == MONTH_END)).any()]
    # non-market sources must be strictly after month-end
    assert not [c for c in same_day if c.split("_")[0] in ("lvcva", "airport", "macau", "online")]


def test_as_of_matches_independent_point_in_time_recomputation():
    for ts in ["2016-06-30", "2019-02-21", "2020-03-23", "2022-09-22", "2024-06-21"]:
        ts = pd.Timestamp(ts)
        got = factors.as_of(ts)
        for c in VALUE_COLS:
            ok = FM[c].notna() & _pub(c).notna() & (_pub(c) <= ts)
            if ok.any():
                exp = FM.loc[ok[ok].index[-1], c]
                assert c in got.index and np.isclose(float(got[c]), float(exp), equal_nan=True), (ts, c)
            else:
                assert c not in got.index, (ts, c)


def test_as_of_ignores_rows_published_after_the_decision(monkeypatch):
    """Perturb every value whose public date is after the decision: as_of must not move."""
    base = factors._load().copy()
    ts = pd.Timestamp("2021-03-15")
    before = factors.as_of(ts)
    pert = base.copy()
    for c in [c for c in base.columns if c != "month" and not c.endswith("__public")]:
        fut = base[c + "__public"] > ts
        pert.loc[fut, c] = pert.loc[fut, c] * 1000 + 7
    monkeypatch.setattr(factors, "_load", lambda: pert)
    after = factors.as_of(ts)
    pd.testing.assert_series_equal(before.astype(float), after.astype(float))


def test_as_of_skips_values_without_a_public_date(monkeypatch):
    df = pd.DataFrame({"month": pd.to_datetime(["2020-01-31", "2020-02-29"]),
                       "x": [1.0, 2.0], "x__public": pd.to_datetime(["2020-02-10", pd.NaT]),
                       "y": [5.0, 6.0]})  # y has no __public column at all
    monkeypatch.setattr(factors, "_load", lambda: df)
    out = factors.as_of("2020-12-31")
    assert out.to_dict() == {"x": 1.0}


def test_daily_to_monthly_aggregates_are_public_only_after_month_end():
    em = pd.read_csv(DATA / "factors" / "extra_monthly.csv", parse_dates=["month_end", "public_date"])
    known = em.dropna(subset=["public_date"])        # TSA <= 2020-02: blank by design (FX-D3)
    assert (known["public_date"] >= known["month_end"]).all()
    tsa = known[known["series"] == "tsa_checkpoint_travelers"]
    assert (tsa["public_date"] > tsa["month_end"]).all()  # sum of daily counts: last day posted later


def test_macau_rule_matches_dicj_release_days_and_first_print_values():
    m = pd.read_csv(DATA / "factors" / "macau_monthly.csv").set_index("month")
    for month, release, value in [("2019-12-01", "2020-01-01", 22838.0),
                                  ("2020-01-01", "2020-02-01", 22126.0),
                                  ("2023-09-01", "2023-10-01", 14937.0)]:
        assert m.loc[month, "public_date"] == release
        assert m.loc[month, "macau_ggr_mop_m"] == value


def test_nj_rule_fallback_months_are_not_before_the_real_dateline():
    o = pd.read_csv(DATA / "factors" / "online_gambling_monthly.csv").set_index("month")
    # real datelines read from the cached PDFs: Dec-2016 'January 12, 2016' (typo for 2017), Mar-2018 'April12, 2018'
    assert pd.Timestamp(o.loc["2016-12-01", "nj_igaming_win__public"]) >= pd.Timestamp("2017-01-12")
    assert pd.Timestamp(o.loc["2018-03-01", "nj_igaming_win__public"]) >= pd.Timestamp("2018-04-12")


def test_lvcva_rule_is_after_the_executive_summary_pdf_dates():
    lv = pd.read_csv(DATA / "factors" / "lvcva_monthly.csv").set_index("month")
    for month, created in [("2024-03", "2024-04-25"), ("2023-12", "2024-01-24"), ("2025-03", "2025-04-29")]:
        assert pd.Timestamp(lv.loc[month, "public_date"]) >= pd.Timestamp(created)


def test_unrate_public_dates_not_before_alfred_first_release():
    path = DATA / "raw" / "tester2_alfred_first_release_UNRATE.csv"
    if not path.exists():
        pytest.skip("cached ALFRED scan not present")
    fr = pd.read_csv(path, parse_dates=["date", "first_release"])
    fr["month"] = fr["date"].dt.strftime("%Y-%m")
    m = FM[["month", "mkt_unemployment", "mkt_unemployment__public"]].merge(fr, on="month")
    m = m[m["mkt_unemployment"].notna() & (m["month"] >= "2015-02")]
    assert (pd.to_datetime(m["mkt_unemployment__public"]) >= m["first_release"]).all()


# --------------------------------------------------------------------------------------------
# Leak demonstrations (xfail strict)
# --------------------------------------------------------------------------------------------

# FIXED by job fix_data (FX): LA-factor_library-1
def test_cpi_public_not_before_bls_first_release():
    alfred_first = {"2015-01": "2015-02-26", "2015-04": "2015-05-22", "2015-12": "2016-01-20", "2016-12": "2017-01-18"}
    early = {m: (str(_public_of("extra_cpi_all_urban_yoy", m).date()), d) for m, d in alfred_first.items()
             if _public_of("extra_cpi_all_urban_yoy", m) < pd.Timestamp(d)}
    assert not early, early


# FIXED by job fix_data (FX): LA-factor_library-2
def test_jet_fuel_public_not_before_first_release():
    alfred_first = {"2015-03": "2015-04-08", "2020-02": "2020-03-11", "2023-10": "2023-11-15", "2024-05": "2024-07-10"}
    early = {m: (str(_public_of("extra_jet_fuel_gulf_coast_yoy", m).date()), d) for m, d in alfred_first.items()
             if _public_of("extra_jet_fuel_gulf_coast_yoy", m) < pd.Timestamp(d)}
    assert not early, early


# FIXED by job fix_data (FX): LA-factor_library-3
def test_other_fred_public_not_before_first_release():
    alfred_first = {("extra_pce_level", "2015-06"): "2015-08-03",
                    ("extra_housing_starts_level", "2020-12"): "2021-01-21",
                    ("extra_continued_claims_level", "2017-12"): "2018-01-18",
                    ("extra_chicago_fed_nfci_level", "2019-12"): "2020-01-08",
                    ("mkt_real_disp_income", "2015-06"): "2015-08-03",
                    ("mkt_personal_saving_rate", "2015-06"): "2015-08-03"}
    early = {k: (str(_public_of(*k).date()), d) for k, d in alfred_first.items() if _public_of(*k) < pd.Timestamp(d)}
    assert not early, early


# FIXED by job fix_data (FX): LA-factor_library-4
def test_tsa_monthly_rows_not_public_before_tsa_started_publishing():
    first_capture = pd.Timestamp("2020-03-21")
    for col in ["extra_tsa_checkpoint_travelers_level", "extra_tsa_checkpoint_travelers_yoy"]:
        rows = FM[(FM["month"] <= "2020-02") & FM[col].notna()]
        pub = pd.to_datetime(rows[col + "__public"]).dropna()   # blank = never public: allowed (FX-D3)
        assert (pub >= first_capture).all(), col


@pytest.mark.xfail(strict=True, reason="LA-factor_library-5: TSA daily values are a later, revised vintage (2020 values revised up by median 9% vs the 2020-07-01 page)")
def test_tsa_values_equal_what_tsa_posted_at_the_time():
    d = pd.read_csv(DATA / "factors" / "extra_daily.csv", usecols=["date", "series", "value"], parse_dates=["date"])
    t = d[d["series"] == "tsa_checkpoint_travelers"].set_index("date")["value"]
    as_posted = {"2020-06-29": 625235.0, "2020-06-28": 633810.0, "2020-03-19": 623608.0, "2020-12-30": 1163696.0}
    diffs = {k: (v, float(t.loc[pd.Timestamp(k)])) for k, v in as_posted.items() if float(t.loc[pd.Timestamp(k)]) != v}
    assert not diffs, diffs


# FIXED by job fix_data (FX): LA-factor_library-6
def test_aga_public_not_before_press_release():
    release = {"2024-01": "2024-05-16", "2022-01": "2022-05-11"}
    early = {m: (str(_public_of("online_us_online_share_q", m).date()), d) for m, d in release.items()
             if _public_of("online_us_online_share_q", m) < pd.Timestamp(d)}
    assert not early, early


@pytest.mark.xfail(strict=True, reason="LA-factor_library-7: Harry Reid public date = PDF creationDate; June-2025 file created 07-24, numbers reported 07-30")
def test_harry_reid_public_not_before_reported():
    assert _public_of("airport_pax_total", "2025-06") >= pd.Timestamp("2025-07-29")


# FIXED by job fix_data (FX): LA-factor_library-8
def test_as_of_does_not_admit_same_day_release_before_17et():
    # airport 2022-07 is public 2022-09-21 (creationDate); a 09:30 decision that day must still see 2022-06
    got = factors.as_of(pd.Timestamp("2022-09-21 09:30"))["airport_pax_total"]
    assert got == FM.loc[_row("2022-06"), "airport_pax_total"]


# FIXED by job fix_data (FX): LA-factor_library-9
def test_no_partial_month_rows():
    built = pd.Timestamp(os.path.getmtime(FM_PATH), unit="s").normalize()
    unfinished = FM[(MONTH_END > built)]
    filled = [c for c in VALUE_COLS if unfinished[c].notna().any()]
    assert not filled, filled[:10]


@pytest.mark.xfail(strict=True, reason="LA-factor_library-10: model control ctrl_tsa_travelers_yoy uses TSA data before TSA published it (data months 2020-01, 2020-02)")
def test_step7_tsa_control_blank_before_tsa_published():
    f = pd.read_csv(DATA / "ml" / "features_monthly.csv", parse_dates=["decision_ts"])
    # Jan-Feb 2020 calendar days were not on the TSA page in 2020 at all (captures 2020-03-21..2020-07-01 start at 3/1/2020)
    pre = f[f["data_month"] <= "2020-02"]
    assert pre["ctrl_tsa_travelers_yoy"].isna().all()
