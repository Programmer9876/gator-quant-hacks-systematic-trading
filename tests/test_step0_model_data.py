"""
Tester (round 1) for job "model_data":
    src/step0h_build_model_data.py -> data/model_data.csv
    src/step0_checkpoint.py        -> results/tables/{data_coverage,release_dates,findings_reproduction}.csv,
                                      results/checkpoint_step0.md

The hard-coded spot values below were re-derived by the tester straight from the
raw sources with a different method than the builder:
  * OPSNET: poppler `pdftotext -layout` of "OPSNET Report.pdf" / "OPSNET Report all planes.pdf"
    + regex (builder chain used pymupdf). Every month matched exactly.
  * TFMSC: regex streaming of the raw 479 MB "TFMSC-Report-98189.xls" HTML (builder used lxml).
  * NGCB: poppler text of data/raw/ngcb/reports/<month>.pdf, Strip page, summing
    Baccarat + Mini-Baccarat win and win/hold% handle by hand.

Run:  python -m pytest tests/test_step0_model_data.py -q
"""
import numpy as np
import pandas as pd
import pytest

from src.config import DATA, TABLES, RESULTS, COVID_START, COVID_END, DEV_END

MD_PATH = DATA / "model_data.csv"


@pytest.fixture(scope="module")
def md():
    df = pd.read_csv(MD_PATH)
    return df.set_index("month")


def yoy_by_calendar(series):
    """value_t / value_{t-12} - 1 (in percent) via explicit calendar-month lookup,
    not .shift(), so it is a different method than the builder's."""
    out = {}
    for m in series.index:
        prev = (pd.Period(m, "M") - 12).strftime("%Y-%m")
        out[m] = (series[m] / series[prev] - 1) * 100 if prev in series.index else np.nan
    return pd.Series(out)


# ----------------------------------------------------------------- shape / columns
HANDOFF_COLS = [
    "vegas_private", "vegas_yoy", "natl_control_yoy", "excess_natl",
    "tebpbi_control_yoy", "excess_tebpbi",
    "bizjet_ops", "longrange_ops", "lr_share", "lr_share_chg",
    "longrange_yoy", "longrange_excess_natl", "bizjet_yoy", "bizjet_excess_natl",
    "bacc_handle", "bacc_win", "bacc_hold",
    "slot_handle", "slot_win", "nonbacc_table_handle", "strip_total_win",
    "bacc_handle_yoy", "slot_handle_yoy", "slot_win_yoy",
    "nonbacc_table_handle_yoy", "strip_total_win_yoy",
    "exp_bacc_hold", "hold_luck", "luck_dollars_k", "cny_month", "covid_flag",
    "opsnet_public", "tfmsc_live_public", "tfmsc_conservative_public",
    "ngcb_public", "ngcb_flagged",
]


def test_file_and_columns(md):
    assert MD_PATH.exists()
    missing = [c for c in HANDOFF_COLS if c not in md.columns]
    assert not missing, missing
    assert any(c.startswith("foreign_") for c in md.columns)


def test_month_spine_complete_no_dupes(md):
    expected = pd.period_range("2015-01", "2026-08", freq="M").astype(str).tolist()
    assert md.index.tolist() == expected
    assert not md.index.duplicated().any()


# ----------------------------------------------------------------- spot values from raw sources
@pytest.mark.parametrize("month,vegas,natl_ex", [
    ("2016-07", 27028, 1961151),
    ("2019-07", 25572, 2031453),
    ("2023-11", 29221, 1724266),
])
def test_opsnet_spot_values_from_pdf(md, month, vegas, natl_ex):
    assert md.loc[month, "vegas_private"] == vegas
    assert md.loc[month, "natl_ex_vegas_private"] == natl_ex


@pytest.mark.parametrize("month,biz,lr", [
    ("2016-08", 4508, 840),
    ("2019-07", 4577, 858),
    ("2023-03", 8744, 1394),
    ("2024-12", 7415, 1146),
])
def test_tfmsc_spot_values_from_raw_html(md, month, biz, lr):
    assert md.loc[month, "bizjet_ops"] == biz
    assert md.loc[month, "longrange_ops"] == lr


# (month, bacc win, mini win, bacc hold%, mini hold%, slot win, strip total win)  -- $ thousands
NGCB_SPOTS = [
    ("2017-03", 54319, 4583, 10.01, 12.46, 277926, 526093),
    ("2019-06", 156685, 3133, 20.89, 5.94, 280378, 616593),
    ("2023-02", 99086, 4003, 14.60, 8.76, 390433, 712459),
]


@pytest.mark.parametrize("month,bw,mw,bh,mh,slot_win,total", NGCB_SPOTS)
def test_ngcb_spot_values_from_pdf(md, month, bw, mw, bh, mh, slot_win, total):
    r = md.loc[month]
    assert r["bacc_win"] == bw + mw
    handle = bw / (bh / 100) + mw / (mh / 100)
    assert r["bacc_handle"] == pytest.approx(handle, rel=1e-6)
    assert r["bacc_hold"] == pytest.approx((bw + mw) / handle, rel=1e-6)
    assert r["slot_win"] == slot_win
    assert r["strip_total_win"] == total


def test_gaming_units_are_thousands(md):
    # Strip baccarat handle is roughly $0.3B-$2B a month -> 3e5..2e6 in $k.
    h = md["bacc_handle"].dropna()
    assert h.between(1e5, 3e6).all()
    assert md["strip_total_win"].dropna().between(1e5, 1.2e6).all()
    assert md["bacc_hold"].dropna().between(0, 0.4).all()


# ----------------------------------------------------------------- upstream consistency
def test_opsnet_matches_daily_files(md):
    od = pd.read_csv(DATA / "opsnet_daily.csv", parse_dates=["date"])
    od["m"] = od["date"].dt.strftime("%Y-%m")
    od["priv"] = od["itin_air_taxi"] + od["itin_ga"]
    veg = od[od["facility"].isin(["LAS", "HND", "VGT"])].groupby("m")["priv"].sum()
    nd = pd.read_csv(DATA / "opsnet_national_daily.csv", parse_dates=["date"])
    nat = (nd["itin_air_taxi"] + nd["itin_ga"]).groupby(nd["date"].dt.strftime("%Y-%m")).sum()
    assert (md["vegas_private"] - veg.reindex(md.index)).abs().max() == 0
    assert (md["natl_ex_vegas_private"] - (nat - veg).reindex(md.index)).abs().max() == 0


def test_gaming_levels_match_upstream(md):
    g = pd.read_csv(DATA / "strip_gaming_monthly.csv").set_index("month").reindex(md.index)
    for c in ["bacc_handle", "bacc_win", "bacc_hold", "slot_handle", "slot_win",
              "nonbacc_table_handle", "strip_total_win"]:
        pd.testing.assert_series_equal(md[c], g[c], check_names=False)


# ----------------------------------------------------------------- definitions / identities
@pytest.mark.parametrize("level,yoy", [
    ("vegas_private", "vegas_yoy"),
    ("natl_ex_vegas_private", "natl_control_yoy"),
    ("tebpbi_private", "tebpbi_control_yoy"),
    ("bizjet_ops", "bizjet_yoy"),
    ("longrange_ops", "longrange_yoy"),
    ("bacc_handle", "bacc_handle_yoy"),
    ("slot_handle", "slot_handle_yoy"),
    ("slot_win", "slot_win_yoy"),
    ("nonbacc_table_handle", "nonbacc_table_handle_yoy"),
    ("strip_total_win", "strip_total_win_yoy"),
])
def test_yoy_is_12_calendar_months_in_percent(md, level, yoy):
    expected = yoy_by_calendar(md[level])
    pd.testing.assert_series_equal(md[yoy], expected, check_names=False, rtol=1e-9)


def test_excess_identities(md):
    pairs = [
        ("excess_natl", "vegas_yoy", "natl_control_yoy"),
        ("excess_tebpbi", "vegas_yoy", "tebpbi_control_yoy"),
        ("longrange_excess_natl", "longrange_yoy", "natl_control_yoy"),
        ("bizjet_excess_natl", "bizjet_yoy", "natl_control_yoy"),
    ]
    for out, a, b in pairs:
        pd.testing.assert_series_equal(md[out], md[a] - md[b], check_names=False, rtol=1e-12)


def test_lr_share_and_change(md):
    share = md["longrange_ops"] / md["bizjet_ops"]
    pd.testing.assert_series_equal(md["lr_share"], share, check_names=False, rtol=1e-12)
    chg = share - share.shift(12)  # spine is complete (tested above)
    pd.testing.assert_series_equal(md["lr_share_chg"], chg, check_names=False, rtol=1e-9, atol=1e-12)


def test_exp_hold_uses_prior_12_months_only(md):
    hold = md["bacc_hold"]
    for m in md.index:
        p = pd.Period(m, "M")
        prior = hold.reindex([(p - k).strftime("%Y-%m") for k in range(1, 13)])
        exp = prior.mean() if prior.notna().all() else np.nan
        got = md.loc[m, "exp_bacc_hold"]
        if np.isnan(exp):
            assert np.isnan(got), m
        else:
            assert got == pytest.approx(exp, rel=1e-12), m
    pd.testing.assert_series_equal(md["hold_luck"], md["bacc_hold"] - md["exp_bacc_hold"],
                                   check_names=False)
    pd.testing.assert_series_equal(md["luck_dollars_k"], md["hold_luck"] * md["bacc_handle"],
                                   check_names=False)


def test_hold_luck_available_on_all_noncovid_dev_months(md):
    dev = md[(md.index >= "2016-01") & (md.index <= "2024-12") & (md["covid_flag"] == 0)]
    assert dev["hold_luck"].notna().all()
    assert dev["excess_natl"].notna().all()
    assert dev["longrange_excess_natl"].notna().all()


def test_covid_and_cny_flags(md):
    covid = md.index[md["covid_flag"] == 1]
    assert covid.min() == COVID_START and covid.max() == COVID_END and len(covid) == 28
    cny = md.index[md["cny_month"] == 1].tolist()
    assert cny == ["2015-02", "2016-02", "2017-01", "2018-02", "2019-02", "2020-01",
                   "2021-02", "2022-02", "2023-01", "2024-02", "2025-01", "2026-02"]


# ----------------------------------------------------------------- release dates / look-ahead
def test_release_dates_not_too_early(md):
    import pandas_market_calendars as mcal
    days = set(mcal.get_calendar("XNYS").valid_days("2015-01-01", "2027-01-31")
               .tz_localize(None).normalize())
    p = pd.PeriodIndex(md.index, freq="M")
    month_end = p.to_timestamp(how="end").normalize()
    for c in ["opsnet_public", "tfmsc_live_public", "tfmsc_conservative_public", "ngcb_public"]:
        d = pd.to_datetime(md[c])
        assert d.notna().all(), c
        assert d.isin(days).all(), f"{c} has non-NYSE days"
        assert (d > month_end).all(), c
    # OPSNET: first NYSE day on/after the 20th of t+1
    o = pd.to_datetime(md["opsnet_public"])
    t20 = (p + 1).to_timestamp() + pd.Timedelta(days=19)
    first = pd.to_datetime([min(x for x in days if x >= t) for t in t20])
    assert (o.values == first.values).all()
    # TFMSC conservative: >= 31 days after month end
    assert ((pd.to_datetime(md["tfmsc_conservative_public"]) - month_end).dt.days >= 31).all()
    # NGCB public never before the raw press-release date
    rc = pd.read_csv(DATA / "release_calendar.csv").set_index("data_month").reindex(md.index)
    assert (pd.to_datetime(md["ngcb_public"]) >= pd.to_datetime(rc["ngcb_release_date_raw"])).all()
    for c in ["opsnet_public", "tfmsc_live_public", "tfmsc_conservative_public", "ngcb_public"]:
        assert (md[c].astype(str) == rc[c].astype(str)).all(), c


def test_known_late_ngcb_releases(md):
    assert md.loc["2024-10", "ngcb_public"] == "2024-12-04"
    assert md.loc["2024-11", "ngcb_public"] == "2025-01-10"  # NYSE closed 2025-01-09


# ----------------------------------------------------------------- checkpoint outputs
def test_release_dates_table_flags():
    rel = pd.read_csv(TABLES / "release_dates.csv")
    assert len(rel) == 140
    assert "any_flag" in rel.columns
    flagged = rel.loc[rel["any_flag"] == 1, "data_month"].tolist()
    assert "2024-10" in flagged and "2024-11" in flagged


def test_data_coverage_table():
    cov = pd.read_csv(TABLES / "data_coverage.csv")
    for c in ["dataset", "first_date", "last_date", "n_missing", "notes"]:
        assert c in cov.columns
    groups = " ".join(cov["column_group"].astype(str))
    for sym in ["MGM", "WYNN", "RRR", "BYD", "LVS", "SPY"]:
        assert f"symbol={sym}" in groups
        assert f"ticker={sym}" in groups
    assert cov["dataset"].str.contains("model_data").any()


def test_findings_reproduction_independent():
    rep = pd.read_csv(TABLES / "findings_reproduction.csv")
    md = pd.read_csv(MD_PATH)
    for _, r in rep.iterrows():
        assert r["window_end"] <= DEV_END[:7], "evaluated on holdout months"
        w = md[(md["month"] >= r["window_start"]) & (md["month"] <= r["window_end"])
               & (md["covid_flag"] == 0)]
        if r["signal"] == "hold_luck":
            x = w["hold_luck"].dropna()
            assert r["n"] == len(x)
            assert r["our_value"] == pytest.approx(x.std() * 100, abs=1e-3)
        else:
            x = w[[r["signal"], r["target"]]].dropna()
            assert r["n"] == len(x)
            assert r["our_value"] == pytest.approx(x[r["signal"]].corr(x[r["target"]]), abs=1e-3)
    main = rep[rep["window_start"] == "2015-01"]
    assert (main["n"] == 80).all()
    # signs of the four non-zero owner findings reproduce
    for sig, tgt in [("excess_natl", "slot_handle_yoy"), ("longrange_excess_natl", "bacc_handle_yoy"),
                     ("lr_share_chg", "bacc_handle_yoy")]:
        v = main[(main["signal"] == sig) & (main["target"] == tgt)]["our_value"].iloc[0]
        assert v > 0.3


def test_checkpoint_md_exists():
    text = (RESULTS / "checkpoint_step0.md").read_text(encoding="utf-8")
    assert "Data coverage" in text and "Release calendar" in text
    assert "Findings reproduction" in text and "Known data issues" in text
