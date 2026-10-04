"""
Look-ahead audit, lens "ngcb_gaming" (results/lookahead_audit/ngcb_gaming.md).

Checks that NGCB (Nevada Gaming Control Board) gaming data -- release dates, Strip gaming
figures, hold_luck, Sleeve C and the Step 1 event study -- only use numbers that were public
at the decision/event time. Tests that CONFIRM correctness are normal tests. Tests that
DEMONSTRATE a leak/defect are xfail(strict=True) so the shared suite stays green and the
marker must be removed once the defect is fixed.

Read-only: nothing here writes to data/ or results/.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import DATA, DEV_END

ROOT = Path(__file__).resolve().parents[1]
REL_CSV = DATA / "ngcb_release_dates.csv"
CAL_CSV = DATA / "release_calendar.csv"
SG_CSV = DATA / "strip_gaming_monthly.csv"
MD_CSV = DATA / "model_data.csv"
ARR_DIR = DATA / "raw" / "ngcb" / "press" / "pdfs"
GRI_DIR = DATA / "raw" / "ngcb" / "reports"
EVENTS_CSV = ROOT / "results" / "tables" / "event_study_events.csv"
FEATURES_CSV = DATA / "ml" / "features_monthly.csv"
DEV_END_TS = pd.Timestamp(DEV_END)


@pytest.fixture(scope="module")
def rel():
    return pd.read_csv(REL_CSV)


@pytest.fixture(scope="module")
def md():
    return pd.read_csv(MD_CSV).sort_values("month").reset_index(drop=True)


@pytest.fixture(scope="module")
def sg():
    return pd.read_csv(SG_CSV).sort_values("month").reset_index(drop=True)


# ----------------------------------------------------------------------------- (1) release dates
def test_release_dates_monotone_after_month_end_and_not_flagged(rel):
    """Every data month has a confirmed (non-fallback) date, after its own month end, and releases
    come out in data-month order -- so 'all months before t' are always public before month t."""
    d = pd.to_datetime(rel["release_date"])
    month_end = pd.PeriodIndex(rel["data_month"], freq="M").to_timestamp(how="end").normalize()
    assert (rel["flagged"] == 0).all()
    assert (d > month_end).all()
    assert d.is_monotonic_increasing and d.is_unique
    # nothing earlier than the 15th of t+1 (fastest real release in sample is ~the 24th)
    lag = (d - month_end).dt.days
    assert lag.min() >= 15


# Spot checks against NGCB's own press releases and same-day news (accessed 2026-10-03).
EXTERNAL_RELEASE_DATES = {
    # NGCB ARR https://www.gaming.nv.gov/uploadedFiles/gamingnvgov/content/about/abb-revenue/arrjun19.pdf
    # ("Release: July 30, 2019"); Review-Journal reported Tuesday July 30, 2019
    "2019-06": "2019-07-30",
    # NGCB ARR https://www.gaming.nv.gov/siteassets/content/about/abb-revenue/arrfeb20.pdf
    "2020-02": "2020-03-26",
    # NGCB ARR https://www.gaming.nv.gov/siteassets/content/about/abb-revenue/arrjun21.pdf ;
    # Nevada Independent "figures released Thursday" (2021-07-29 is a Thursday)
    "2021-06": "2021-07-29",
    # news3lv "Nevada gaming win sets new monthly record..." Wed Jan 31 2024 6:39 AM
    "2023-12": "2024-01-31",
    # NGCB ARR https://www.gaming.nv.gov/siteassets/content/about/abb-revenue/2024Oct-arrevenue.pdf
    # (live copy re-fetched: "Release: December 4, 2024"); news3lv Wed Dec 4 2024 6:51 AM
    "2024-10": "2024-12-04",
    # NGCB ARR .../2024Nov-arrevenue.pdf; news3lv "...dips in November for fifth straight month"
    # Thu Jan 9 2025 6:53 AM
    "2024-11": "2025-01-09",
    # news3lv "...dips for 6th straight month to close out 2024" Thu Jan 30 2025 9:04 AM
    "2024-12": "2025-01-30",
    # cdcgaming.com "Baccarat win helps Las Vegas Strip record ~1% increase..." Mar 26 2026 3:50 PM
    # (quotes Strip baccarat $119.9M on 14.7% hold the same day)
    "2026-02": "2026-03-26",
}


@pytest.mark.parametrize("month,expected", sorted(EXTERNAL_RELEASE_DATES.items()))
def test_release_date_matches_external_evidence(rel, month, expected):
    got = rel.loc[rel["data_month"] == month, "release_date"].iloc[0]
    assert got == expected


def test_release_date_equals_pdf_release_line_and_month_label(rel):
    """Re-read every cached ARR press release: printed 'Release:' date and data-month label."""
    fitz = pytest.importorskip("pymupdf")
    if not ARR_DIR.exists():
        pytest.skip("cached NGCB press-release PDFs not present")
    checked = 0
    for _, r in rel.iterrows():
        p = ARR_DIR / f"{r['data_month']}.pdf"
        if not p.exists():
            continue
        doc = fitz.open(p)
        text = doc[0].get_text()
        doc.close()
        m = re.search(r"Release:\s*\n?\s*([A-Za-z]+\.?\s+\d{1,2},\s*\d{4})", text)
        assert m, r["data_month"]
        assert str(pd.to_datetime(m.group(1)).date()) == r["release_date"], r["data_month"]
        label = pd.Period(r["data_month"], freq="M").strftime("%B %Y")
        assert label in text, r["data_month"]
        checked += 1
    assert checked >= 130


def test_release_calendar_ngcb_public_is_raw_date_rolled_to_session(rel):
    from src.lib.calendar import is_trading_day, next_trading_day
    cal = pd.read_csv(CAL_CSV)
    m = cal.merge(rel, on="data_month")
    assert (m["ngcb_release_date_raw"] == m["release_date"]).all()
    for raw, pub in zip(pd.to_datetime(m["ngcb_release_date_raw"]), pd.to_datetime(m["ngcb_public"])):
        assert is_trading_day(pub)
        assert pub == next_trading_day(raw, include_self=True)


def test_model_data_ngcb_public_matches_release_calendar(md):
    cal = pd.read_csv(CAL_CSV).set_index("data_month")
    sub = md.dropna(subset=["ngcb_public"]).set_index("month")
    assert (sub["ngcb_public"] == cal.loc[sub.index, "ngcb_public"]).all()


# ----------------------------------------------------------------------------- (2)+(3) Sleeve C
@pytest.fixture(scope="module")
def c20(md):
    from src.lib import sleeves as S
    return S.build_sleeve_C(S._dev_slice(md), hold_days=20)


def test_sleeve_C_info_ts_is_17ET_on_release_day_and_entry_next_session(md, c20):
    from src.lib.calendar import next_trading_day
    pub = md.set_index("month")["ngcb_public"]
    assert len(c20) > 0
    for tr in c20:
        rel_day = pd.Timestamp(pub[tr.signal_month])
        assert tr.info_ts.tz is not None
        assert tr.info_ts.tz_convert("America/New_York") == pd.Timestamp(
            f"{rel_day.date()} 17:00", tz="America/New_York")
        assert tr.meta["entry_session"] == next_trading_day(rel_day, include_self=False)
        assert tr.meta["entry_session"] > rel_day
        assert tr.meta["exit_session"] <= DEV_END_TS


def test_sleeve_C_z_recomputed_from_released_months_only(md, c20):
    """For every C20 trade, rebuild z(hold_luck) from scratch using ONLY months whose own NGCB
    release date is strictly before the trade's release day (and non-COVID, per D4)."""
    # D48: the primary mask is the policy RESTRICTED state (months with a restricted day), not covid_flag (D4)
    from src.lib import sleeves as S
    reg = S.load_regime_daily()
    restricted_months = set(reg.index[reg["restricted"] == 1].strftime("%Y-%m"))
    pub = pd.to_datetime(md["ngcb_public"])
    for tr in c20:
        rel_day = pd.Timestamp(md.loc[md["month"] == tr.signal_month, "ngcb_public"].iloc[0])
        hist = md[(pub < rel_day) & (~md["month"].isin(restricted_months))]["hold_luck"].dropna().astype(float)
        assert len(hist) >= 12
        x = float(md.loc[md["month"] == tr.signal_month, "hold_luck"].iloc[0])
        z = (x - hist.mean()) / hist.std(ddof=1)
        assert z == pytest.approx(tr.meta["z"], abs=1e-9)
        assert np.sign(-z) == np.sign(tr.weight) and abs(z) > 1.0


# ----------------------------------------------------------------------------- (5) hold_luck
def test_hold_luck_uses_only_prior_12_months_each_released_before_t(md, sg):
    """exp_bacc_hold(t) = mean(bacc_hold t-12..t-1) from strip_gaming_monthly truncated at t-1
    (so changing any later row cannot move it), and every input month was public before t's
    own release."""
    s = sg.set_index("month")["bacc_hold"]
    pub = md.set_index("month")["ngcb_public"]
    dev = md[(md["month"] <= "2024-12") & md["hold_luck"].notna()]
    assert len(dev) >= 80
    for _, r in dev.iterrows():
        p = pd.Period(r["month"], freq="M")
        prior = [str(p - k) for k in range(1, 13)]
        assert all(pub[m] < pub[r["month"]] for m in prior)
        exp = s.loc[prior].mean()
        assert r["exp_bacc_hold"] == pytest.approx(exp, abs=1e-12)
        assert r["hold_luck"] == pytest.approx(s[r["month"]] - exp, abs=1e-12)


# ----------------------------------------------------------------------------- (3) event study
def test_event_study_surprise_is_past_only():
    from src.step1_event_study import trailing12_surprise
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=60), "covid_flag": 0})
    base = trailing12_surprise(df, "x")
    df2 = df.copy()
    df2.loc[40:, "x"] = 1e6  # change the future only
    pert = trailing12_surprise(df2, "x")
    pd.testing.assert_series_equal(base.iloc[:40], pert.iloc[:40])


def test_event_study_windows_are_ordered_and_inside_dev(md):
    if not EVENTS_CSV.exists():
        pytest.skip("event study not run")
    from src.lib.calendar import next_trading_day
    ev = pd.read_csv(EVENTS_CSV, parse_dates=["ngcb_public", "pre_day", "event_day", "post_day"])
    assert (ev["pre_day"] < ev["event_day"]).all() and (ev["event_day"] < ev["post_day"]).all()
    assert (ev["post_day"] <= DEV_END_TS).all()
    assert (ev["event_day"] == ev["ngcb_public"].apply(lambda d: next_trading_day(d, include_self=True))).all()
    # the late 2024-10 release (2024-12-04) is priced on its real date, not a rule date
    r = ev.loc[ev["month"] == "2024-10"].iloc[0]
    assert r["event_day"] == pd.Timestamp("2024-12-04")


# ----------------------------------------------------------------------------- (2) other NGCB consumers
def test_ml_gaming_lag_features_public_strictly_before_decision_day(md):
    """D3: NGCB public at 17:00 ET on its date, so a gaming feature is usable at decision_ts
    (a 09:30 session open) only if its public DATE is strictly earlier than the decision DATE."""
    if not FEATURES_CSV.exists():
        pytest.skip("features_monthly.csv not built")
    f = pd.read_csv(FEATURES_CSV)
    dec = pd.to_datetime(f["decision_ts"].astype(str).str[:10])
    for c in [c for c in f.columns if c.startswith("gaming_") and c.endswith("__public")]:
        pubd = pd.to_datetime(f[c]).dt.normalize()
        ok = pubd.notna()
        assert (pubd[ok] < dec[ok]).all(), c


# ----------------------------------------------------------------------------- (4) revisions/vintages
def _arr_strip_first_published():
    fitz = pytest.importorskip("pymupdf")
    if not ARR_DIR.exists():
        pytest.skip("cached NGCB press-release PDFs not present")
    out = {}
    for p in sorted(ARR_DIR.glob("*.pdf")):
        doc = fitz.open(p)
        t = doc[0].get_text()
        doc.close()
        m = re.search(r"LV Strip\s*\n\s*([\d,]+)\s*\n", t)
        if m:
            out[p.stem] = int(m.group(1).replace(",", "")) / 1000.0  # -> $ thousands
    return out


def test_gri_strip_total_win_equals_first_published_press_release(sg):
    """The Strip monthly report values we parsed equal the figure printed in that month's own
    first press release (to NGCB's $1k rounding) -- i.e. first-published vintage, not later
    revisions -- for every month except the one known replaced report (LA-ngcb_gaming-1)."""
    arr = _arr_strip_first_published()
    s = sg.set_index("month")["strip_total_win"].dropna()
    common = [m for m in s.index if m in arr and m != "2017-09"]
    assert len(common) >= 130
    diff = np.array([abs(s[m] - arr[m]) for m in common])
    assert diff.max() <= 1.0


# FIXED by job fix_data: LA-ngcb_gaming-1
def test_2017_09_strip_total_win_is_first_published(sg):
    arr = _arr_strip_first_published()
    s = sg.set_index("month")["strip_total_win"]
    assert abs(s["2017-09"] - arr["2017-09"]) <= 1.0


@pytest.mark.xfail(strict=True, reason="LA-ngcb_gaming-3: docs/data/model_data.md calls 2025-01-10 the "
                   "2024-11 NGCB release date; NGCB released 2025-01-09 (NYSE closed), 01-10 is the rolled session")
def test_docs_model_data_states_correct_2024_11_release_date(rel):
    """Documentation-only defect (no data impact): ngcb_public=2025-01-10 is correct because the
    NYSE was closed on 2025-01-09 (National Day of Mourning); the RELEASE date is 2025-01-09."""
    txt = (ROOT / "docs" / "data" / "model_data.md").read_text(encoding="utf-8")
    actual = rel.loc[rel["data_month"] == "2024-11", "release_date"].iloc[0]
    assert "2025-01-10" not in txt and actual in txt
