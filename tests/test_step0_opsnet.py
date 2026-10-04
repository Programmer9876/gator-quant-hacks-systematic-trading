"""
Tester invariants for job "opsnet" (src/step0a_opsnet.py).

Reads:  data/opsnet_daily.csv, data/opsnet_national_daily.csv, data/opsnet_monthly.csv
Checks: files/columns exist, date coverage and known gaps, row identities, no duplicates,
        exact reconciliation to the PDFs' own Sub-Total / Total rows, monthly sums and the
        derived columns, and hard-coded spot values the tester read from the raw PDFs with
        poppler `pdftotext -raw` (a different extractor than the builder's pymupdf).

Run:  python -m pytest tests/test_step0_opsnet.py -q
"""
import pandas as pd
import pytest

from src.config import DATA

COLS = ["itin_air_carrier", "itin_air_taxi", "itin_ga", "itin_military", "itin_total", "total_ops"]
FACS = ["HND", "LAS", "PBI", "TEB", "VGT"]


@pytest.fixture(scope="module")
def daily():
    return pd.read_csv(DATA / "opsnet_daily.csv", dtype={"date": str, "facility": str})


@pytest.fixture(scope="module")
def natl():
    return pd.read_csv(DATA / "opsnet_national_daily.csv", dtype={"date": str})


@pytest.fixture(scope="module")
def monthly():
    return pd.read_csv(DATA / "opsnet_monthly.csv", dtype={"month": str}).set_index("month")


# ---------------------------------------------------------------- structure
def test_columns(daily, natl, monthly):
    assert list(daily.columns) == ["date", "facility"] + COLS
    assert list(natl.columns) == ["date"] + COLS
    for c in ["vegas_private", "vegas_total_ops", "natl_private", "natl_ex_vegas_private", "tebpbi_private"]:
        assert c in monthly.columns
    for f in FACS:
        assert f"{f}_days_reported" in monthly.columns
        for c in COLS:
            assert f"{f}_{c}" in monthly.columns


def test_no_blanks_in_daily(daily, natl):
    # raw PDFs have no blank cells; every parsed row has all 6 numbers
    assert daily[COLS].notna().all().all()
    assert natl[COLS].notna().all().all()
    assert (daily[COLS] >= 0).all().all() and (natl[COLS] >= 0).all().all()


def test_no_duplicates(daily, natl):
    assert not daily.duplicated(["date", "facility"]).any()
    assert not natl.duplicated(["date"]).any()


# ---------------------------------------------------------------- coverage
def test_row_counts(daily, natl):
    assert len(daily) == 21238
    assert len(natl) == 4261
    assert daily.groupby("facility").size().to_dict() == {
        "HND": 4248, "LAS": 4261, "PBI": 4207, "TEB": 4261, "VGT": 4261}


def test_date_coverage(daily, natl):
    full = set(pd.date_range("2015-01-01", "2026-08-31").strftime("%Y-%m-%d"))
    assert set(natl["date"]) == full
    for f in ["LAS", "TEB", "VGT"]:
        assert set(daily.loc[daily.facility == f, "date"]) == full
    # HND: 13 genuine gaps in the FAA source (verified absent in pdftotext output)
    hnd_missing = sorted(full - set(daily.loc[daily.facility == "HND", "date"]))
    assert hnd_missing == ["2025-07-12", "2025-07-19", "2025-07-23", "2025-07-30", "2025-08-02",
                           "2025-08-09", "2025-08-24", "2025-10-08", "2025-10-19", "2025-10-20",
                           "2025-12-25", "2026-01-01", "2026-05-03"]
    # PBI: source stops at 2026-07-08
    pbi_missing = sorted(full - set(daily.loc[daily.facility == "PBI", "date"]))
    assert pbi_missing[0] == "2026-07-09" and pbi_missing[-1] == "2026-08-31" and len(pbi_missing) == 54
    # no gaps at all in the dev sample (pre-2025)
    dev = {d for d in full if d < "2025-01-01"}
    for f in FACS:
        assert dev <= set(daily.loc[daily.facility == f, "date"]), f


# ---------------------------------------------------------------- identities
def test_itin_identity(daily, natl):
    for df in (daily, natl):
        s = df.itin_air_carrier + df.itin_air_taxi + df.itin_ga + df.itin_military
        assert (s == df.itin_total).all()
        assert (df.total_ops >= df.itin_total).all()


def test_reconcile_to_pdf_subtotals(daily, natl):
    # numbers copied from the "Sub-Total for X" and "Total:" lines of the raw PDFs
    subtotals = {
        "HND": [80, 199392, 520067, 2617, 722156, 865331],
        "LAS": [4180077, 1566642, 456178, 69453, 6272350, 6272350],
        "PBI": [623551, 472025, 647435, 14771, 1757782, 1761769],
        "TEB": [891, 973843, 945837, 4435, 1925006, 1925010],
        "VGT": [131, 183938, 649200, 16394, 849663, 2119579],
    }
    for f, want in subtotals.items():
        assert daily.loc[daily.facility == f, COLS].sum().tolist() == want, f
    assert daily[COLS].sum().tolist() == [4804730, 3395840, 3218717, 107670, 11526957, 12944039]
    assert natl[COLS].sum().tolist() == [177647100, 79587989, 165777256, 14339218, 437351563, 608060911]


def test_national_sanity(natl):
    assert 95_000 < natl.itin_total.mean() < 110_000
    assert natl.itin_total.min() > 20_000 and natl.itin_total.max() < 150_000
    # COVID trough is the minimum day
    assert natl.loc[natl.itin_total.idxmin(), "date"] == "2020-04-12"


# ---------------------------------------------------------------- spot values from raw PDFs
SPOT_FAC = [
    ("HND", "2015-01-01", [0, 76, 59, 0, 135, 139]),
    ("HND", "2025-07-13", [0, 24, 136, 3, 163, 231]),
    ("LAS", "2019-12-31", [864, 407, 78, 6, 1355, 1355]),
    ("TEB", "2020-04-15", [0, 21, 17, 0, 38, 38]),
    ("VGT", "2022-03-14", [0, 21, 102, 4, 127, 626]),
    ("PBI", "2026-07-08", [148, 88, 137, 7, 380, 380]),
    ("VGT", "2026-08-31", [0, 39, 129, 2, 170, 456]),
]
SPOT_NAT = [
    ("2015-01-01", [30368, 14450, 17005, 203, 62026, 71580]),
    ("2020-04-12", [13644, 3845, 9032, 310, 26831, 35909]),
    ("2026-08-31", [49103, 18750, 42711, 2861, 113425, 164930]),
]


@pytest.mark.parametrize("fac,dt,want", SPOT_FAC)
def test_spot_facility(daily, fac, dt, want):
    row = daily[(daily.facility == fac) & (daily.date == dt)]
    assert len(row) == 1
    assert row[COLS].iloc[0].tolist() == want


@pytest.mark.parametrize("dt,want", SPOT_NAT)
def test_spot_national(natl, dt, want):
    row = natl[natl.date == dt]
    assert len(row) == 1
    assert row[COLS].iloc[0].tolist() == want


# ---------------------------------------------------------------- monthly
def test_monthly_index(monthly):
    want = pd.period_range("2015-01", "2026-08", freq="M").strftime("%Y-%m").tolist()
    assert monthly.index.tolist() == want


def test_monthly_sums_match_daily(daily, natl, monthly):
    d = daily.assign(month=daily.date.str[:7])
    for f in FACS:
        g = d[d.facility == f].groupby("month")
        for c in COLS:
            got = monthly[f"{f}_{c}"].reindex(g[c].sum().index)
            assert (got == g[c].sum()).all(), (f, c)
        assert (monthly[f"{f}_days_reported"].reindex(g.size().index) == g.size()).all(), f
    n = natl.assign(month=natl.date.str[:7]).groupby("month")
    for c in COLS:
        assert (monthly[f"natl_{c}"] == n[c].sum()).all(), c
    assert (monthly["natl_days_reported"] == n.size()).all()


def test_monthly_derived(monthly):
    m = monthly
    # vegas_private/tebpbi_private/natl_ex_vegas_private are blanked (NaN) for any
    # month where an underlying facility (HND, PBI) reported fewer days than the
    # calendar month has -- a partial-month sum must not look like a real count.
    # HND's 13 scattered missing days fall in these 6 months (see test_date_coverage).
    vegas_incomplete_months = ["2025-07", "2025-08", "2025-10", "2025-12", "2026-01", "2026-05"]
    # PBI reports only 8/31 days in 2026-07 and 0 days in 2026-08 (source stops 2026-07-08).
    tebpbi_incomplete_months = ["2026-07", "2026-08"]

    vp = sum(m[f"{f}_itin_air_taxi"] + m[f"{f}_itin_ga"] for f in ["LAS", "HND", "VGT"])
    vegas_ok = ~m.index.isin(vegas_incomplete_months)
    assert (m.vegas_private[vegas_ok] == vp[vegas_ok]).all()
    assert m.index[m.vegas_private.isna()].tolist() == vegas_incomplete_months

    assert (m.vegas_total_ops == sum(m[f"{f}_total_ops"] for f in ["LAS", "HND", "VGT"])).all()
    assert (m.natl_private == m.natl_itin_air_taxi + m.natl_itin_ga).all()

    expected_natl_ex_vegas = m.natl_private - m.vegas_private  # NaN propagates through incomplete months
    both_notna = m.natl_ex_vegas_private.notna() & expected_natl_ex_vegas.notna()
    assert (m.natl_ex_vegas_private[both_notna] == expected_natl_ex_vegas[both_notna]).all()
    assert m.natl_ex_vegas_private.isna().equals(expected_natl_ex_vegas.isna())
    assert m.index[m.natl_ex_vegas_private.isna()].tolist() == vegas_incomplete_months

    tp = sum(m[f"{f}_itin_air_taxi"] + m[f"{f}_itin_ga"] for f in ["TEB", "PBI"])
    tebpbi_ok = m.tebpbi_private.notna()
    assert (m.tebpbi_private[tebpbi_ok] == tp[tebpbi_ok]).all()
    # blank both for PBI's partial month (2026-07, 8/31 days) and its zero-data month (2026-08)
    assert m.index[m.tebpbi_private.isna()].tolist() == tebpbi_incomplete_months

    # hard-coded derived values (tester recomputed from pdftotext re-parse) -- both
    # months below are fully-reported months, unaffected by the completeness fix
    assert m.loc["2019-03", "vegas_private"] == 26236
    assert m.loc["2019-03", "natl_ex_vegas_private"] == 1816414
    assert m.loc["2023-10", "vegas_total_ops"] == 83716
    assert m.loc["2023-10", "tebpbi_private"] == 24170
