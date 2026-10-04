"""
Tester checks for src/step0c_tfmsc.py outputs (FAA TFMSC, Las Vegas airports).

Reads:  data/tfmsc_vegas_by_type.csv, data/aircraft_classes.csv,
        data/tfmsc_vegas_monthly.csv
Writes: nothing.

Hard-coded spot values below were re-derived by the tester with an
independent line-by-line parser of TFMSC-Report-98189.xls (not the
builder's code), and the grand totals come from the report's own
"Total:" footer row.
"""

import numpy as np
import pandas as pd
import pytest

from src.config import DATA, COVID_START, COVID_END

BY_TYPE = DATA / "tfmsc_vegas_by_type.csv"
CLASSES = DATA / "aircraft_classes.csv"
MONTHLY = DATA / "tfmsc_vegas_monthly.csv"

LONGRANGE = {"GLF4", "GLF5", "GLF6", "GA7C", "GA8C", "GLEX", "GL5T", "GL7T",
             "GL8T", "FA7X", "FA8X", "FA6X", "F900"}
LONGRANGE_EXT_ONLY = {"GA5C", "GA6C"}


@pytest.fixture(scope="module")
def by_type():
    return pd.read_csv(BY_TYPE, keep_default_na=False,
                       dtype={"ac_code": str, "month": str})


@pytest.fixture(scope="module")
def classes():
    return pd.read_csv(CLASSES, keep_default_na=False, dtype={"ac_code": str})


@pytest.fixture(scope="module")
def monthly():
    return pd.read_csv(MONTHLY, dtype={"month": str})


# ------------------------------------------------------------ structure
def test_files_and_columns(by_type, classes, monthly):
    assert list(by_type.columns) == ["month", "airport", "flight_type", "weight_class",
                                     "ac_code", "ac_name", "departures", "arrivals", "total_ops"]
    assert list(classes.columns) == ["ac_code", "ac_name", "is_bizjet", "is_longrange",
                                     "is_longrange_ext", "rule_note"]
    for c in ["month", "bizjet_ops", "longrange_ops", "longrange_ext_ops", "lr_share",
              "lr_share_chg", "total_ops_all_types", "foreign_arrivals_total",
              "foreign_bizjet_arrivals", "foreign_longrange_arrivals",
              "bizjet_ops_LAS", "bizjet_ops_HND", "bizjet_ops_VGT"]:
        assert c in monthly.columns


def test_by_type_keys_unique_and_vocab(by_type):
    key = ["month", "airport", "flight_type", "weight_class", "ac_code"]
    assert not by_type.duplicated(key).any()
    assert set(by_type.airport) == {"LAS", "HND", "VGT"}
    assert set(by_type.flight_type) == {"Domestic", "Foreign to US", "US to Foreign"}
    assert (by_type.departures + by_type.arrivals == by_type.total_ops).all()
    assert (by_type[["departures", "arrivals", "total_ops"]] >= 0).all().all()


def test_grand_totals_match_report_footer(by_type):
    # "Total:" footer row of TFMSC-Report-98189.xls
    assert by_type.departures.sum() == 2_730_658
    assert by_type.arrivals.sum() == 2_734_103
    assert by_type.total_ops.sum() == 5_464_761


def test_airport_totals_match_report_subtotals(by_type):
    t = by_type.groupby("airport")[["departures", "arrivals", "total_ops"]].sum()
    assert tuple(t.loc["HND"]) == (120_860, 121_225, 242_085)
    assert tuple(t.loc["LAS"]) == (2_550_902, 2_555_237, 5_106_139)
    assert tuple(t.loc["VGT"]) == (58_896, 57_641, 116_537)


def test_spot_values_from_raw(by_type):
    def ops(month, airport, code):
        s = by_type[(by_type.month == month) & (by_type.airport == airport)
                    & (by_type.ac_code == code)]
        return tuple(int(x) for x in s[["departures", "arrivals", "total_ops"]].sum())
    assert ops("2019-01", "LAS", "GLF4") == (190, 179, 369)
    assert ops("2023-01", "HND", "GLEX") == (6, 9, 15)
    assert ops("2024-06", "LAS", "C56X") == (108, 111, 219)


# ------------------------------------------------------------ coverage
def test_month_coverage_contiguous(monthly):
    months = pd.PeriodIndex(monthly.month, freq="M")
    assert months[0] == pd.Period("2015-01", "M")
    assert months.is_monotonic_increasing and months.is_unique
    expected = pd.period_range(months[0], months[-1], freq="M")
    assert len(expected) == len(months)
    assert pd.Period("2026-08", "M") in months


def test_no_partial_stub_month_with_fake_share(monthly):
    # Source file ends with a single row on 09/01/2026 (LAS only). A month
    # with zero bizjet ops must not carry lr_share = 0 / a fake lr_share_chg;
    # either drop the stub month or leave the ratios blank.
    zero = monthly[monthly.bizjet_ops == 0]
    assert zero.lr_share.isna().all(), zero[["month", "bizjet_ops", "lr_share", "lr_share_chg"]]
    assert zero.lr_share_chg.isna().all()
    # Every pre-holdout month should look like a real month of traffic --
    # except the project's own pre-registered COVID window (src.config
    # COVID_START/COVID_END), which is a real, reconciled trough, not a
    # parsing artifact: 2020-04 total_ops_all_types=9,610 (HND=399+LAS=9,033+
    # VGT=178, matches tfmsc_vegas_by_type.csv exactly), on a smooth collapse
    # curve from 2020-01=41,760 -> 02=37,938 -> 03=29,390 -> 04=9,610 (trough)
    # -> 05=11,504 -> 06=18,049 recovering. src/config.py already carves this
    # exact window out for downstream modeling for this reason, so this
    # sanity check uses the same window rather than a threshold low enough to
    # let a real parsing bug slip through for every other month.
    pre = monthly[monthly.month < "2025-01"]
    pre_ex_covid = pre[(pre.month < COVID_START) | (pre.month > COVID_END)]
    assert (pre_ex_covid.bizjet_ops > 500).all()
    assert (pre_ex_covid.total_ops_all_types > 10_000).all()
    # COVID months should still be real traffic, just depressed -- not zero
    # and not another accidental stub.
    covid = pre[(pre.month >= COVID_START) & (pre.month <= COVID_END)]
    assert (covid.bizjet_ops > 100).all()
    assert (covid.total_ops_all_types > 1_000).all()


# ------------------------------------------------------------ classification
def test_longrange_lists_exact(classes):
    lr = set(classes.loc[classes.is_longrange == 1, "ac_code"])
    present = {c for c in LONGRANGE if c in set(classes.ac_code)}
    assert lr == present  # owner's pre-registered list, nothing more
    ext = set(classes.loc[classes.is_longrange_ext == 1, "ac_code"])
    assert ext == lr | (LONGRANGE_EXT_ONLY & set(classes.ac_code))
    # every long-range code is also a bizjet
    assert (classes.loc[classes.is_longrange_ext == 1, "is_bizjet"] == 1).all()


def test_bizjet_includes_core_families(classes):
    biz = set(classes.loc[classes.is_bizjet == 1, "ac_code"])
    must = {"C25A", "C25B", "C510", "C525", "C550", "C560", "C680", "C68A", "C750",
            "LJ45", "LJ60", "H25B", "BE40", "PRM1", "CL30", "CL35", "CL60",
            "GLEX", "GLF4", "GLF5", "GLF6", "G280", "F2TH", "F900", "FA7X",
            "E55P", "E50P", "PC24", "HDJT", "SF50"}
    assert must <= biz
    # Citation-family codes inside the C500-C750 range with a letter suffix
    # (C56X Citation Excel/XLS = ~44k ops; C55B Citation Bravo = ~1.2k ops)
    assert {"C56X", "C55B"} <= biz, "Citation Excel/Bravo missing from is_bizjet"


def test_no_airliners_as_bizjet(classes):
    biz = set(classes.loc[classes.is_bizjet == 1, "ac_code"])
    for c in ["B737", "B738", "A320", "A321", "E75L", "CRJ2", "CRJ9", "E145", "B190"]:
        assert c not in biz


# ------------------------------------------------------------ identities
def test_monthly_rebuilds_from_by_type(by_type, classes, monthly):
    cls = classes.set_index("ac_code")
    b = by_type.join(cls[["is_bizjet", "is_longrange", "is_longrange_ext"]], on="ac_code")
    g = b.groupby("month")
    m = monthly.set_index("month")
    # by_type.csv intentionally keeps every month (including an incomplete
    # trailing month, kept there so it still reconciles to the report's own
    # grand-total footer -- see test_grand_totals_match_report_footer), while
    # monthly.csv intentionally drops incomplete months (see
    # test_no_partial_stub_month_with_fake_share). So by_type's month index
    # can be a superset of monthly's; reindex to monthly's index before
    # comparing, exactly like every other assertion in this function already
    # does -- this line was the one place that pattern was missing.
    assert (g.total_ops.sum().reindex(m.index, fill_value=0) == m.total_ops_all_types).all()
    assert (b[b.is_bizjet == 1].groupby("month").total_ops.sum()
            .reindex(m.index, fill_value=0) == m.bizjet_ops).all()
    assert (b[b.is_longrange == 1].groupby("month").total_ops.sum()
            .reindex(m.index, fill_value=0) == m.longrange_ops).all()
    f = b[b.flight_type == "Foreign to US"]
    assert (f.groupby("month").arrivals.sum().reindex(m.index, fill_value=0)
            == m.foreign_arrivals_total).all()
    assert (f[f.is_longrange == 1].groupby("month").arrivals.sum()
            .reindex(m.index, fill_value=0) == m.foreign_longrange_arrivals).all()


def test_monthly_internal_identities(monthly):
    m = monthly
    assert (m.bizjet_ops_LAS + m.bizjet_ops_HND + m.bizjet_ops_VGT == m.bizjet_ops).all()
    assert (m.longrange_ops <= m.longrange_ext_ops).all()
    assert (m.longrange_ext_ops <= m.bizjet_ops).all()
    assert (m.foreign_longrange_arrivals <= m.foreign_bizjet_arrivals).all()
    assert (m.foreign_bizjet_arrivals <= m.foreign_arrivals_total).all()
    ok = m.bizjet_ops > 0
    assert np.allclose(m.loc[ok, "lr_share"], m.loc[ok, "longrange_ops"] / m.loc[ok, "bizjet_ops"])
    share = m.set_index("month").lr_share
    chg = m.set_index("month").lr_share_chg
    assert chg.iloc[:12].isna().all()
    for i in range(12, len(m)):
        if ok.iloc[i] and ok.iloc[i - 12]:
            assert np.isclose(chg.iloc[i], share.iloc[i] - share.iloc[i - 12])


def test_sanity_ranges(monthly):
    pre = monthly[(monthly.month >= "2015-01") & (monthly.month < "2025-01")]
    assert 3000 < pre.bizjet_ops.median() < 9000
    assert 500 < pre.longrange_ops.median() < 2000
    assert 10 < pre.foreign_longrange_arrivals.mean() < 60


# ======================================================================
# Round-2 tester additions. Values below were re-derived with a second,
# independent parser (line-based <td> state machine over the raw .xls; the
# full 64,578-row by_type table matched the builder's CSV cell-for-cell) and
# 21 rows from 7 different PDF pages matched the raw HTML via lxml iterparse.
# ======================================================================
def key_ops(by_type, month, airport, ftype, wclass, code):
    s = by_type[(by_type.month == month) & (by_type.airport == airport)
                & (by_type.flight_type == ftype) & (by_type.weight_class == wclass)
                & (by_type.ac_code == code)]
    assert len(s) == 1
    return tuple(int(x) for x in s.iloc[0][["departures", "arrivals", "total_ops"]])


def test_round2_by_type_spot_values(by_type):
    MC = "Medium Commuter Eqpt"
    assert key_ops(by_type, "2015-03", "LAS", "US to Foreign", "Heavy Eqpt", "B77W") == (13, 0, 13)
    assert key_ops(by_type, "2020-04", "LAS", "Domestic", MC, "GLF4") == (21, 19, 40)
    assert key_ops(by_type, "2018-07", "LAS", "Foreign to US", MC, "GLEX") == (0, 11, 11)
    assert key_ops(by_type, "2018-07", "HND", "Domestic", MC, "C56X") == (19, 21, 40)
    assert key_ops(by_type, "2024-11", "LAS", "Domestic", MC, "GLF6") == (82, 84, 166)
    assert key_ops(by_type, "2024-11", "VGT", "Domestic", MC, "GLEX") == (5, 5, 10)


def test_round2_flight_type_direction(by_type):
    # foreign_* uses "Foreign to US" arrivals; confirm that type never has
    # departures and "US to Foreign" never has arrivals (direction is clean).
    g = by_type.groupby("flight_type")[["departures", "arrivals"]].sum()
    assert g.loc["Foreign to US", "departures"] == 0
    assert g.loc["US to Foreign", "arrivals"] == 0
    assert g.loc["Foreign to US", "arrivals"] == 124_334


def test_round2_monthly_exact_coverage(monthly, by_type):
    # 2015-01 .. 2026-08 inclusive, 140 rows; 2026-09 (1 day of LAS data) is
    # only in by_type.
    assert monthly.month.iloc[0] == "2015-01" and monthly.month.iloc[-1] == "2026-08"
    assert len(monthly) == 140
    assert "2026-09" not in set(monthly.month)
    assert set(by_type.month) - set(monthly.month) == {"2026-09"}


def test_round2_monthly_spot_values(monthly):
    m = monthly.set_index("month")
    assert tuple(m.loc["2019-01", ["bizjet_ops", "longrange_ops", "longrange_ext_ops"]]) == (5991, 1115, 1119)
    assert tuple(m.loc["2020-04", ["bizjet_ops", "longrange_ops", "total_ops_all_types"]]) == (797, 115, 9610)
    assert tuple(m.loc["2023-01", ["foreign_arrivals_total", "foreign_bizjet_arrivals",
                                   "foreign_longrange_arrivals"]]) == (994, 170, 64)
    assert tuple(m.loc["2024-12", ["bizjet_ops_LAS", "bizjet_ops_HND", "bizjet_ops_VGT"]]) == (5155, 1811, 449)
    assert tuple(m.loc["2026-08", ["bizjet_ops", "longrange_ops"]]) == (5844, 1026)
    assert np.isclose(m.loc["2019-01", "lr_share"], 1115 / 5991)


def test_round2_lr_share_chg_is_calendar_yoy(monthly):
    # check by calendar month label (not by row position)
    s = monthly.set_index(pd.PeriodIndex(monthly.month, freq="M")).lr_share
    prev = s.copy()
    prev.index = prev.index + 12
    exp = (s - prev.reindex(s.index))
    got = monthly.lr_share_chg.values
    assert np.allclose(got, exp.values, equal_nan=True)


def test_round2_bizjet_misclass_volume_tiny(by_type, classes):
    # Codes flagged is_bizjet that are not business jets: FA18 (F/A-18 Hornet,
    # caught by the ^FA\d Falcon regex), FA9, C738 (in the C500-C750 numeric
    # range but not a Citation). Known, 1 op each -- keep total impact tiny.
    biz = set(classes.loc[classes.is_bizjet == 1, "ac_code"])
    odd = biz & {"FA18", "FA9", "C738"}
    assert by_type[by_type.ac_code.isin(odd)].total_ops.sum() <= 5
    # E135 (airline ERJ-135/140, 100% Large Commuter Eqpt) stays excluded;
    # the true Legacy 600/650 code E35L is included.
    assert "E135" not in biz and "E35L" in biz
