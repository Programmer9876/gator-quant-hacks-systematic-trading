"""
Tester invariants for job "gaming" (src/step0d_strip_gaming.py).

Reads:  data/strip_gaming_monthly.csv (and, if cached, data/raw/ngcb/reports/*.pdf)
Checks: file/columns, monthly coverage with no duplicates or gaps, the only allowed
        missing months, units ($ thousands), win = hold * handle identities, the
        Baccarat + Mini-Baccarat combination, _yoy recomputed with calendar alignment,
        plausible hold ranges, annual Strip totals vs NGCB 12-month figures, and
        hard-coded spot values the tester re-read from the raw PDFs with a different
        method (pymupdf word coordinates matched to the "Amount"/"Percent" header columns)
        and, for Jul-2025/Jul-2024, from press coverage of the NGCB release.

Run:  python -m pytest tests/test_step0_gaming.py -q
"""
import numpy as np
import pandas as pd
import pytest

from src.config import DATA, RAW_NGCB

CSV = DATA / "strip_gaming_monthly.csv"

REQUIRED = [
    "month",
    "bacc_win", "bacc_hold", "bacc_handle",
    "slot_win", "slot_hold", "slot_handle",
    "table_win", "table_hold", "table_drop",
    "nonbacc_table_handle", "strip_total_win",
    "bacc_handle_yoy", "bacc_win_yoy", "slot_handle_yoy", "slot_win_yoy",
    "nonbacc_table_handle_yoy", "strip_total_win_yoy",
    "bacc_only_win", "bacc_only_hold", "minibacc_win", "minibacc_hold",
    "source_url",
]
YOY_COLS = ["bacc_handle", "bacc_win", "slot_handle", "slot_win",
            "nonbacc_table_handle", "strip_total_win"]

# months that may legitimately be empty: Apr/May-2020 (scanned PDFs, Strip closed for Covid)
# and the not-yet-released latest month
ALLOWED_MISSING = {"2020-04", "2020-05", "2026-09"}

# spot values (win in $k, win percent as printed) re-read by the tester from the PDFs
SPOT = {
    # month: (bacc_only_win, bacc_pct, mini_win, mini_pct, table_win, table_pct, slot_win, slot_pct, total_gaming)
    "2015-01": (137663, 17.52, 9489, 15.87, 313831, 13.48, 256821, 7.78, 576811),  # OLD layout
    "2016-07": (148527, 16.48, 6137, 12.08, 340325, 15.93, 272693, 7.96, 613019),  # OLD layout
    "2021-04": (28337, 7.79, 2323, 10.36, 156443, 11.51, 326961, 8.50, 483403),    # NEW, no current %Chg column
    "2023-09": (147364, 22.24, 4125, 14.60, 358148, 17.29, 383081, 8.14, 741228),  # NEW layout
    "2025-07": (114452, 17.46, 3585, 9.92, 320927, 16.24, 428154, 8.07, 749081),   # header rasterized
}


@pytest.fixture(scope="module")
def df():
    assert CSV.exists(), f"missing {CSV}"
    return pd.read_csv(CSV, dtype={"month": str})


def test_columns(df):
    missing = [c for c in REQUIRED if c not in df.columns]
    assert not missing, missing


def test_months_contiguous_unique(df):
    assert df["month"].is_unique
    assert df["month"].iloc[0] == "2015-01"
    assert df["month"].max() >= "2026-08"
    expected = pd.period_range("2015-01", df["month"].max(), freq="M").astype(str).tolist()
    assert df["month"].tolist() == expected, "rows must be one per calendar month, in order"


def test_only_allowed_months_missing(df):
    core = ["bacc_win", "bacc_hold", "slot_win", "slot_hold", "table_win", "table_hold", "strip_total_win"]
    missing = set(df.loc[df[core].isna().any(axis=1), "month"])
    assert missing <= ALLOWED_MISSING, sorted(missing - ALLOWED_MISSING)
    # everything 2015-01 .. 2026-08 outside Covid closure must be present
    assert "2026-08" not in missing


def test_units_are_thousands(df):
    w = df["strip_total_win"].dropna()
    # monthly Strip win is ~$0.24B-$0.95B => 240,000 - 950,000 in $ thousands
    assert w.between(200_000, 1_000_000).all()
    assert df["bacc_win"].dropna().between(-50_000, 400_000).all()


def test_holds_are_fractions_and_plausible(df):
    d = df.dropna(subset=["slot_hold"])
    assert d["slot_hold"].between(0.05, 0.13).all()
    assert d["bacc_hold"].between(0.02, 0.30).all()
    assert d["table_hold"].between(0.09, 0.21).all()
    # medians in the textbook ranges
    assert 0.11 < d["bacc_hold"].median() < 0.16
    assert 0.07 < d["slot_hold"].median() < 0.09


def test_win_hold_handle_identities(df):
    d = df.dropna(subset=["bacc_handle"])
    np.testing.assert_allclose(d["bacc_win"] / d["bacc_handle"], d["bacc_hold"], rtol=1e-9)
    np.testing.assert_allclose(d["slot_win"] / d["slot_handle"], d["slot_hold"], rtol=1e-9)
    np.testing.assert_allclose(d["table_win"] / d["table_drop"], d["table_hold"], rtol=1e-9)
    np.testing.assert_allclose(d["table_drop"] - d["bacc_handle"], d["nonbacc_table_handle"], rtol=1e-9)
    assert (d["nonbacc_table_handle"] > 0).all()


def test_bacc_is_baccarat_plus_mini(df):
    d = df.dropna(subset=["bacc_handle"])
    np.testing.assert_allclose(d["bacc_win"], d["bacc_only_win"] + d["minibacc_win"], atol=0.5)
    handle = d["bacc_only_win"] / d["bacc_only_hold"] + d["minibacc_win"] / d["minibacc_hold"]
    np.testing.assert_allclose(d["bacc_handle"], handle, rtol=1e-9)


def test_total_gaming_is_tables_plus_slots(df):
    # Jan-Jun 2015 reports print "TOTAL GAMES" WITHOUT card games (card games listed below
    # it), so table_win there is ~$5-13M short of Total Gaming - slots. From Jul-2015 the
    # row is "TOTAL GAMES & TABLES" (card games included) and the identity holds to rounding.
    d = df.dropna(subset=["strip_total_win"])
    early = d["month"] < "2015-07"
    gap_early = d.loc[early, "strip_total_win"] - d.loc[early, "table_win"] - d.loc[early, "slot_win"]
    assert gap_early.between(4_000, 15_000).all()
    d = d[~early]
    # FX-D5: 2017-09 strip_total_win is the first-published figure (567,890) while table/slot come
    # from the re-issued file, so that one month is off by the re-issue difference (about 848).
    d = d[d["month"] != "2017-09"]
    gap = (d["strip_total_win"] - d["table_win"] - d["slot_win"]).abs()
    assert (gap <= 3).all(), d.loc[gap > 3, "month"].tolist()  # rounding only


def test_yoy_calendar_aligned(df):
    s = df.set_index(pd.PeriodIndex(df["month"], freq="M"))
    for c in YOY_COLS:
        lag = s[c].copy()
        lag.index = lag.index + 12
        expect = (s[c] / lag.reindex(s.index) - 1) * 100
        both = expect.notna() | s[f"{c}_yoy"].notna()
        np.testing.assert_allclose(s.loc[both, f"{c}_yoy"], expect[both], rtol=1e-9, err_msg=c)


def test_annual_totals_match_ngcb(df):
    yr = df.assign(y=df["month"].str[:4]).groupby("y")["strip_total_win"].sum(min_count=12)
    # NGCB December reports' twelve-month Strip "Total Gaming" ($k)
    assert yr["2019"] == pytest.approx(6_587_454, rel=0.002)
    assert yr["2023"] == pytest.approx(8_902_009, rel=0.002)
    assert yr["2024"] == pytest.approx(8_812_482, rel=0.002)
    # published: Strip 2024 ~ $8.8B, down ~1% from 2023
    assert 8.75e6 < yr["2024"] < 8.85e6
    assert -0.02 < yr["2024"] / yr["2023"] - 1 < 0


@pytest.mark.parametrize("month", sorted(SPOT))
def test_spot_values(df, month):
    r = df.set_index("month").loc[month]
    bw, bp, mw, mp, tw, tp, sw, sp, tg = SPOT[month]
    assert r["bacc_only_win"] == bw
    assert r["bacc_only_hold"] == pytest.approx(bp / 100, abs=1e-9)
    assert r["minibacc_win"] == mw
    assert r["minibacc_hold"] == pytest.approx(mp / 100, abs=1e-9)
    assert r["bacc_win"] == bw + mw
    assert r["table_win"] == tw
    assert r["table_hold"] == pytest.approx(tp / 100, abs=1e-9)
    assert r["slot_win"] == sw
    assert r["slot_hold"] == pytest.approx(sp / 100, abs=1e-9)
    assert r["strip_total_win"] == tg


def test_press_reported_july_2025(df):
    # NGCB release coverage (CDC Gaming): Strip July-2025 win $749M vs $709M a year earlier (+5.6%);
    # baccarat $114.5M at 17.5% hold vs $64M at 8.8%
    r = df.set_index("month")
    assert r.loc["2025-07", "strip_total_win"] == pytest.approx(749_000, abs=1_000)
    assert r.loc["2024-07", "strip_total_win"] == pytest.approx(709_000, abs=1_000)
    assert r.loc["2025-07", "strip_total_win_yoy"] == pytest.approx(5.6, abs=0.05)
    assert r.loc["2024-07", "bacc_only_win"] == pytest.approx(64_000, abs=500)


def test_source_url_matches_month(df):
    mons = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
    d = df.dropna(subset=["source_url"])
    for m, u in zip(d["month"], d["source_url"]):
        fname = u.rsplit("/", 1)[-1].lower()
        y, mm = m.split("-")
        assert y in fname and mons[int(mm) - 1] in fname, (m, u)


@pytest.mark.parametrize("month", ["2016-07", "2023-09"])
def test_raw_pdf_contains_spot_values(month):
    pdf = RAW_NGCB / "reports" / f"{month}.pdf"
    if not pdf.exists():
        pytest.skip("raw PDF not cached")
    import pymupdf
    text = pymupdf.open(pdf)[14].get_text()
    bw, bp, mw, mp, tw, tp, sw, sp, tg = SPOT[month]
    for v in (bw, mw, tw, sw, tg):
        assert f"{v:,}" in text, (month, v)


# "Sports Pool (2)"/"Race Book (1)" spot checks, re-read by the tester from the raw
# PDFs word-by-word. 2021-07/2022-12/2025-12 are regression cases: those 3 reports
# leave THIS ROW's current-month "%Chg" cell blank (prior-year win was negative/tiny
# for sports specifically, even though the page overall is a normal, non-narrow
# month), so a parser that always reads 5 numbers after the label and takes the last
# one as Win% grabs the NEXT row's Loc count instead (e.g. 2022-12 raw row
# ['36','36','25,076','6.14','36'] -> wrong win% 36.0 instead of the correct 6.14).
RACE_SPORTS_SPOT = {
    # month: (race_win, race_pct, sports_win, sports_pct) -- pct is Win%, the LAST
    # current-month field (not the report's own %Chg, which sits one field earlier).
    "2021-07": (866, 16.28, 13859, 7.96),
    "2022-12": (655, 17.03, 25076, 6.14),
    "2025-12": (519, 16.65, 30255, 9.04),
    "2022-01": (828, 15.80, 24762, 3.96),  # normal (non-blank) row, for contrast
}


@pytest.mark.parametrize("month", sorted(RACE_SPORTS_SPOT))
def test_race_sports_spot_values(df, month):
    r = df.set_index("month").loc[month]
    rw, rp, sw, sp = RACE_SPORTS_SPOT[month]
    assert r["race_win"] == rw
    assert r["race_hold"] == pytest.approx(rp / 100, abs=1e-9)
    assert r["sports_win"] == sw
    assert r["sports_hold"] == pytest.approx(sp / 100, abs=1e-9), (
        "blank current-month %Chg misparsed as win%% -- see module docstring / "
        "_normalize_cm_row in src/step0d_strip_gaming.py")


def test_nonbacc_table_handle_ex_sports_matches_audited_stats(df):
    # Confirmed-finding stats (re-derived by re-parsing every cached PDF independently):
    # race+sports share of nonbacc_table_handle: mean 20.3%, median 20.4%, max 41.7%;
    # |nonbacc_table_handle_yoy - nonbacc_table_handle_ex_sports_yoy| > 5pp in 28/124
    # non-NaN months. These only match once sports_hold is parsed correctly for the
    # 3 blank-%Chg rows above (see test_race_sports_spot_values) -- a prior fix attempt
    # got 20.0/20.3/41.7 and 31/124 because of that misparse.
    d = df.dropna(subset=["nonbacc_table_handle", "nonbacc_table_handle_ex_sports",
                           "race_handle", "sports_handle"])
    share = (d["race_handle"] + d["sports_handle"]) / d["nonbacc_table_handle"]
    assert share.mean() == pytest.approx(0.203, abs=0.002)
    assert share.median() == pytest.approx(0.204, abs=0.002)
    assert share.max() == pytest.approx(0.417, abs=0.002)

    dy = df.dropna(subset=["nonbacc_table_handle_yoy", "nonbacc_table_handle_ex_sports_yoy"])
    gap = (dy["nonbacc_table_handle_yoy"] - dy["nonbacc_table_handle_ex_sports_yoy"]).abs()
    assert (gap > 5).sum() == 28
