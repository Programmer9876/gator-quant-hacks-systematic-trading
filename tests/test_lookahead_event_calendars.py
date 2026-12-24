"""
Look-ahead audit, lens "event_calendars" (results/lookahead_audit/event_calendars.md).

Scope: src/step0i_events.py, data/vegas_events.csv, data/corporate_events.csv,
data/release_calendar.csv (calendar aspect only -- its per-series public-date rules are audited
by the faa_flight and ngcb_gaming lenses) and every consumer of those files.

Tests that CONFIRM correctness are normal tests. Tests that DEMONSTRATE a leak / missing
point-in-time control are xfail(strict=True) so the shared suite stays green; remove the marker
once the defect is fixed.

Read-only: nothing here writes to data/ or results/. Reads only small CSVs (no heavy imports).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.config import DATA, DEV_END

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
VEGAS_CSV = DATA / "vegas_events.csv"
CORP_CSV = DATA / "corporate_events.csv"
MD_CSV = DATA / "model_data.csv"
FEATURES_CSV = DATA / "ml" / "features_monthly.csv"
CATALOG_CSV = DATA / "ml" / "feature_catalog.csv"
VISITS_CSV = DATA / "casino_plane" / "visit_labels.csv"
TABLES = ROOT / "results" / "tables"
DEV_END_TS = pd.Timestamp(DEV_END)

# ---------------------------------------------------------------------------------------------
# Independently researched first-public (announcement) dates, accessed 2026-10-03.
# ---------------------------------------------------------------------------------------------
# Vegas events that fall inside the casino-plane training windows (the only place a 'high'
# whale-draw event is used today -- the lf_event_weekend labeling function in step0l).
VEGAS_ANNOUNCED = {
    # Lunar new year is an astronomical calendar fact, published decades in advance.
    "Chinese New Year 2024": "2015-01-01",
    # NFL owners awarded Super Bowl LVIII to Las Vegas on 2021-12-15
    # (https://www.prnewswire.com/news-releases/las-vegas-to-host-super-bowl-lviii-301445768.html,
    #  https://www.cbssports.com/nfl/news/las-vegas-is-getting-a-super-bowl-and-heres-how-soon-it-will-reportedly-be-happening).
    "Super Bowl LVIII (Allegiant Stadium, Las Vegas)": "2021-12-15",
    # F1 2024 calendar with Las Vegas on 2024-11-23 published 2023-07-05
    # (https://www.racefans.net/2023/07/05/f1-reveals-record-24-round-calendar-for-2024-with-three-saturday-races/).
    "F1 Las Vegas Grand Prix 2024": "2023-07-05",
    # The race itself was first announced 2022-03-30 (https://www.fox5vegas.com/2022/03/30/...).
    "F1 Las Vegas Grand Prix 2023": "2022-03-30",
}

# Corporate events: first public report of each exclude/robustness row (date, ET).
CORP_FIRST_PUBLIC = {
    # People Inc. proposal and MGM confirmation both dated 2026-06-01 (MGM PR Newswire 11:39 ET):
    # https://www.prnewswire.com/news-releases/mgm-resorts-international-confirms-receipt-of-acquisition-proposal-from-people-incorporated-302787276.html
    ("MGM", "2026-06-01"): "2026-06-01",
    ("MGM", "2026-09-24"): "2026-09-24",
    # CZR: row starts on the LAST UNAFFECTED day 2026-02-25; the FT report hit 2026-02-26
    # (Caesars 8-K / merger proxy: "unaffected share price as of February 25, 2026 (the last
    #  trading day before rumors"), https://www.sec.gov/Archives/edgar/data/0001590895/000119312526242995/d143382dex991.htm).
    ("CZR", "2026-02-25"): "2026-02-26",
    ("LVS", "2022-02-23"): "2022-02-23",
    ("WYNN", "2018-01-26"): "2018-01-26",
    # MGM cyberattack: row starts 2023-09-10 (a Sunday); MGM's first public statement was
    # 2023-09-11 and the row's own cited 8-K exhibit is dated 2023-09-12
    # (https://www.sec.gov/Archives/edgar/data/789570/000119312523233855/d502352dex991.htm).
    ("MGM", "2023-09-10"): "2023-09-11",
    ("CZR", "2020-07-20"): "2020-07-20",
    ("MGM", "2021-08-04"): "2021-08-04",
    ("WYNN", "2020-05-06"): "2020-05-06",
    ("MGM", "2017-10-01"): "2017-10-01",
    ("RRR", "2021-05-04"): "2021-05-04",
    ("BYD", "2025-07-10"): "2025-07-10",
    # Nevada closure announced 2020-03-17 afternoon (data/regime/nv_closure.csv NV02, Carson Now 15:51 PT).
    ("ALL", "2020-03-17"): "2020-03-17",
}


@pytest.fixture(scope="module")
def vegas():
    return pd.read_csv(VEGAS_CSV)


@pytest.fixture(scope="module")
def corp():
    return pd.read_csv(CORP_CSV, dtype={"start_date": str, "end_date": str})


@pytest.fixture(scope="module")
def feats():
    return pd.read_csv(FEATURES_CSV)


# =============================================================================================
# Confirming tests (should pass)
# =============================================================================================
def test_vegas_events_has_no_decision_time_consumer():
    """Guard: today vegas_events.csv is read only by the writer (step0i), the CNY-month flag
    (step0h) and the casino-plane labeling function (step0l, training labels only). Mentions in
    docstrings/comments (step7_features, check_citations) are allowed. If a new module starts to
    read it (e.g. the planned event-weekend whale variant), this test fails so the reader adds a
    point-in-time announcement rule first (LA-event_calendars-1 / -5)."""
    allowed = {"step0i_events.py", "step0h_build_model_data.py", "step0l_casino_plane_model.py",
               "step7_features.py", "check_citations.py"}
    readers = {p.name for p in SRC.rglob("*.py") if "__pycache__" not in p.parts
               and "vegas_events" in p.read_text(encoding="utf-8", errors="ignore")}
    assert readers <= allowed, f"new consumer(s) of vegas_events.csv: {sorted(readers - allowed)}"


def test_cny_month_equals_vegas_events_cny_dates(vegas):
    """cny_month (the only vegas_events-derived model input) is exactly the month of each
    lunar new year -- a calendar fact published decades ahead, so no announcement lag exists."""
    md = pd.read_csv(MD_CSV, usecols=["month", "cny_month"])
    cny = pd.to_datetime(vegas.loc[vegas["event"].str.startswith("Chinese New Year"), "start_date"])
    cny_months = {d.strftime("%Y-%m") for d in cny}
    flagged = set(md.loc[md["cny_month"] == 1, "month"].astype(str).str[:7])
    in_span = {m for m in cny_months if md["month"].astype(str).str[:7].min() <= m
               <= md["month"].astype(str).str[:7].max()}
    assert flagged == in_span
    # one per calendar year
    assert pd.Series(sorted(flagged)).str[:4].is_unique


def test_cny_month_public_not_after_decision(feats):
    pub = pd.to_datetime(feats["cny_month__public"])
    dec = pd.to_datetime(feats["decision_ts"])
    assert (pub <= dec).all()


def test_event_labeling_function_fires_only_after_event_announcement(vegas):
    """step0l lf_event_weekend: every training visit it marks arrived after the matching 'high'
    event was publicly announced. All fires are in the ADS-B windows W2 (Super Bowl LVIII + CNY,
    Feb 2024) and W5 (F1 Las Vegas GP, Nov 2024)."""
    v = pd.read_csv(VISITS_CSV, usecols=["window_id", "arr_time_utc", "lf_event_weekend"])
    fires = v[v["lf_event_weekend"] == 1].copy()
    assert len(fires) > 0
    assert set(fires["window_id"]) == {"W2", "W5"}
    arr = pd.to_datetime(fires["arr_time_utc"], utc=True).dt.tz_localize(None).dt.normalize()
    high = vegas[vegas["expected_whale_draw"] == "high"].copy()
    high["s"] = pd.to_datetime(high["start_date"]) - pd.Timedelta(days=4)  # 3-day lead + UTC slack
    high["e"] = pd.to_datetime(high["end_date"]) + pd.Timedelta(days=1)
    matched = set()
    for a in arr:
        hit = high[(high["s"] <= a) & (high["e"] >= a)]
        assert len(hit) >= 1
        for name in hit["event"]:
            assert name in VEGAS_ANNOUNCED, f"no announcement date researched for {name}"
            assert a >= pd.Timestamp(VEGAS_ANNOUNCED[name]), (name, a)
            matched.add(name)
    assert matched <= set(VEGAS_ANNOUNCED)


def test_event_labeling_function_coverage_is_two_windows_only():
    """Quantifies the lens' exposure: 1,562 of the training visits get the event vote, 732 in W2
    and 830 in W5 (no OpenSky window contains a 'high' event)."""
    v = pd.read_csv(VISITS_CSV, usecols=["window_id", "source", "lf_event_weekend"])
    by_w = v[v["lf_event_weekend"] == 1].groupby("window_id").size().to_dict()
    assert by_w == {"W2": 732, "W5": 830}


def test_meta_corp_event_flag_is_not_a_model_feature():
    cat = pd.read_csv(CATALOG_CSV)
    row = cat.loc[cat["feature"] == "meta_corp_event_flag"]
    assert len(row) == 1 and row["category"].iloc[0] == "meta"
    src = (SRC / "step7_train.py").read_text(encoding="utf-8")
    assert 'META_PREFIX = "meta_"' in src and "col.startswith(META_PREFIX)" in src


def test_dev_meta_corp_event_flags_were_public_at_decision(feats, corp):
    """In the development sample every row flagged by meta_corp_event_flag (2020-02..2020-04,
    the Nevada closure) had that closure already announced by its decision_ts."""
    dev = feats[(feats["meta_corp_event_flag"] == 1) & (feats["dev_sample"].astype(str) == "True")]
    assert list(dev["data_month"]) == ["2020-02", "2020-03", "2020-04"]
    announced = pd.Timestamp(CORP_FIRST_PUBLIC[("ALL", "2020-03-17")])
    assert (pd.to_datetime(dev["decision_ts"]) >= announced).all()


def test_no_dev_planned_trade_overlaps_any_mgm_exclusion_window():
    """The *_ex_mgm_bid variants drop zero development trades (the bid window is 2026)."""
    tables = {f.name: pd.read_csv(f) for f in sorted(TABLES.glob("trades_planned_*.csv"))}
    tables = {name: d for name, d in tables.items() if "mgm_bid_overlap" in d.columns}
    if not tables:
        pytest.skip("no planned trades with the column")
    for name, d in tables.items():
        assert not d["mgm_bid_overlap"].astype(str).str.lower().eq("true").any(), name


def test_corporate_event_start_dates_mostly_equal_first_public_date(corp):
    """Every corporate-events row has a researched first-public date; 11 of 13 start on it."""
    keys = list(zip(corp["ticker"], corp["start_date"]))
    assert set(keys) == set(CORP_FIRST_PUBLIC)
    same = sum(CORP_FIRST_PUBLIC[k] == k[1] for k in keys)
    assert same == len(keys) - 2


# =============================================================================================
# Leak / missing-control demonstrations (xfail strict)
# =============================================================================================
# FIXED by job fix_data: LA-event_calendars-1
def test_vegas_events_carry_announcement_dates(vegas):
    assert {"announced_date", "knowable_ts_et"} & set(vegas.columns)


# FIXED by job fix_data: LA-event_calendars-2 (announced_date column added)
def test_corporate_events_start_not_before_first_public(corp):
    assert {"announced_date", "knowable_ts_et"} & set(corp.columns)
    # the row's start_date stays the economic start; the knowable date is announced_date
    early = [(t, sd) for t, sd, ad in zip(corp["ticker"], corp["start_date"], corp["announced_date"])
             if pd.Timestamp(ad) < pd.Timestamp(CORP_FIRST_PUBLIC[(t, sd)])]
    assert early == []


@pytest.mark.xfail(strict=True, reason="LA-event_calendars-3: step7 meta_corp_event_flag=1 on rows whose decision_ts precedes the flagged event's announcement (2026-04 row vs MGM bid)")
def test_meta_corp_event_flag_only_uses_events_public_at_decision(feats, corp):
    ev = corp[corp["exclude_flag"] == 1].copy()
    ev = ev[ev["ticker"].isin(["MGM", "WYNN", "RRR", "BYD", "ALL"])]
    bad = []
    for _, r in feats[feats["meta_corp_event_flag"] == 1].iterrows():
        dec = pd.Timestamp(r["decision_ts"])
        w0, w1 = pd.Timestamp(r["meta_pre_close_date"]), pd.Timestamp(r["target_end"])
        known_overlap = []
        for _, e in ev.iterrows():
            s = pd.Timestamp(e["start_date"])
            end = pd.Timestamp(e["end_date"]) if isinstance(e["end_date"], str) and e["end_date"] else pd.Timestamp.max
            overlaps = s <= w1 and end >= w0
            public = pd.Timestamp(CORP_FIRST_PUBLIC[(e["ticker"], e["start_date"])]) <= dec
            if overlaps and public:
                known_overlap.append(e["event"])
        if not known_overlap:
            bad.append(r["data_month"])
    assert bad == []


@pytest.mark.xfail(strict=True, reason="LA-event_calendars-4: vegas_events.csv is the realized (ex-post) calendar; events cancelled after being scheduled (March Madness 2020, NAB 2020) are missing, so it cannot be read as of an earlier date")
def test_vegas_calendar_is_point_in_time_as_of_2020_03_01(vegas):
    names = " | ".join(vegas["event"])
    # Both were scheduled (and publicly expected) as of 2020-03-01; cancelled 2020-03-12 / 2020-03-11.
    assert "March Madness opening weekend (NCAA D-I men's basketball) 2020" in names
    assert "NAB Show 2020" in names
