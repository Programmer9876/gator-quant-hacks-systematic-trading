"""
tests/test_lookahead_regime_online.py  --  look-ahead audit, lens "regime_online"
(report: results/lookahead_audit/regime_online.md)

Scope: src/step0x_regime.py, src/step0y_online_exposure.py, data/regime/*.
Normal tests confirm a timing property that holds today.  Tests marked
@pytest.mark.xfail(strict=True, reason="LA-regime_online-<n>: ...") DEMONSTRATE a leak / timing defect:
they fail now (xfail) and will XPASS - turning the suite red - once the owning job fixes it, so the marker
must then be removed.

Read-only: these tests only read data/regime/*, data/factors/* and the source files. No network.
Run:  python -m pytest -q tests/test_lookahead_regime_online.py
"""
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import step0x_regime as rg

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "data" / "regime"
HRI_CSV = ROOT / "data" / "factors" / "harry_reid_monthly.csv"
EXTRA_DAILY = ROOT / "data" / "factors" / "extra_daily.csv"

# TSA "Passenger Volumes" page (accessed 2026-10-03): "Passenger travel numbers are updated Monday through
# Friday by 9 a.m. Travel numbers during holiday weeks though may be slightly delayed."
# https://www.tsa.gov/travel/passenger-volumes
# The page was started during March 2020 (earliest dated public reference found: Calculated Risk,
# 2020-03-30 15:24, https://www.calculatedriskblog.com/2020/03/tsa-checkpoint-travel-numbers.html).
TSA_FIRST_PUBLIC_MONTH_START = pd.Timestamp("2020-03-01")   # the most generous possible launch date


@pytest.fixture(scope="module")
def daily():
    return pd.read_csv(REG / "regime_daily.csv", parse_dates=["date"])


@pytest.fixture(scope="module")
def monthly():
    return pd.read_csv(REG / "regime_monthly.csv")


@pytest.fixture(scope="module")
def tsa():
    return rg.load_tsa()


def _tsa_posting_day(d):
    """Day TSA posts data day d under its Mon-Fri 09:00 schedule (holidays ignored): the next weekday."""
    p = pd.Timestamp(d) + pd.Timedelta(days=1)
    while p.weekday() >= 5:
        p += pd.Timedelta(days=1)
    return p


# ============================================================================ confirming tests (should pass)
def test_every_knowable_column_is_on_or_before_its_row_date(daily):
    """Row date t may only carry information whose knowable date is <= t."""
    for c in [c for c in daily.columns if "knowable" in c]:
        k = pd.to_datetime(daily[c], errors="coerce")
        bad = k.notna() & (k > daily["date"])
        assert not bad.any(), (c, daily.loc[bad, "date"].head().tolist())


def test_tsa_row_uses_data_through_previous_day_only(daily):
    t = pd.to_datetime(daily["tsa_data_through"], errors="coerce")
    assert (t.isna() | (t <= daily["date"] - pd.Timedelta(days=1))).all()


def test_tsa_detector_is_causal_under_future_perturbation(tsa):
    """Multiply every TSA value AFTER a cut day by 10 (or 0.1): states and N up to the cut must not move.
    Catches any centred window, full-sample normalisation or backward-looking revision of the baseline."""
    base = rg.tsa_detector(tsa)
    for cut in ("2020-03-20", "2020-04-15", "2021-06-30", "2022-12-31"):
        for mult in (10.0, 0.1):
            t2 = tsa.copy()
            t2.loc[t2.index > pd.Timestamp(cut), "value"] *= mult
            alt = rg.tsa_detector(t2)
            sl = base.index <= pd.Timestamp(cut)
            assert (base.loc[sl, "state"].values == alt.loc[sl, "state"].values).all(), (cut, mult)
            np.testing.assert_allclose(base.loc[sl, "N"].values, alt.loc[sl, "N"].values, equal_nan=True)
            np.testing.assert_allclose(base.loc[sl, "B"].values, alt.loc[sl, "B"].values, equal_nan=True)


def test_tsa_baseline_excludes_the_current_day(tsa):
    """N_t must not contain x_t: changing only the LAST day's value changes x_t but never N_t."""
    t2 = tsa.loc[:"2020-03-31"].copy()
    t2.iloc[-1, t2.columns.get_loc("value")] *= 50
    a = rg.tsa_detector(tsa.loc[:"2020-03-31"])
    b = rg.tsa_detector(t2)
    assert a["N"].iloc[-1] == pytest.approx(b["N"].iloc[-1])
    assert a["x"].iloc[-1] != pytest.approx(b["x"].iloc[-1])


def test_tsa_baseline_frozen_through_the_episode(daily):
    e = daily[daily["r2_tsa"] == 1]
    assert len(e) > 0
    assert e["tsa_frozen_baseline"].nunique() == 1


def test_tsa_inputs_dropped_after_dev_end(tsa):
    assert tsa["public_date"].max() <= pd.Timestamp(rg.DEV_END)


def test_session_open_entries_use_tsa_data_that_was_posted(daily):
    """flag_for_entry(S) reads row S-1, i.e. TSA data through S-2.  Under TSA's Mon-Fri 09:00 posting
    schedule that day is posted no later than 09:00 on S, before the 09:30 open (holidays ignored)."""
    reg = daily.set_index("date")
    for s in pd.bdate_range("2020-01-02", "2024-12-31"):
        through = reg.loc[s - pd.Timedelta(days=1), "tsa_data_through"]
        if pd.isna(through):
            continue
        assert _tsa_posting_day(through) <= s, (s, through)


def test_closure_flag_not_before_announcement(daily):
    on = daily[daily["r1_closure"] == 1]
    assert on["date"].min() == pd.Timestamp(rg.CLOSURE_ANNOUNCED)
    assert (pd.to_datetime(on["r1_knowable_date"]) <= on["date"]).all()
    reg = daily.set_index("date")
    # announced in the afternoon / evening of 2020-03-17: not usable at that day's 09:30 open
    assert rg.flag_for_entry("2020-03-17", "r1_closure", reg) == 0
    assert rg.flag_for_entry("2020-03-18", "r1_closure", reg) == 1


def test_nv_events_knowable_not_before_announcement():
    nv = pd.read_csv(REG / "nv_closure.csv", dtype=str).fillna("")
    for _, r in nv.iterrows():
        assert r["knowable_ts_et"].startswith(r["announced_date"]), r["event_id"]
        # an event can never be announced after it starts being flagged as in force in R1
        if r["in_r1"] == "1":
            assert r["announced_date"] <= r["start_date"], r["event_id"]


def test_hri_strict_rows_use_months_whose_reports_were_all_public(daily):
    """The strict airport flag on day t uses data month m only if every month <= m was public by t."""
    h = pd.read_csv(HRI_CSV, usecols=["month", "public_date"])
    pub = pd.to_datetime(h.set_index("month")["public_date"]).cummax()
    for col in ("hri_total_month_used", "hri_intl_month_used"):
        used = daily[["date", col]].dropna()
        k = used[col].map(pub)
        assert (k <= used["date"]).all(), col


def test_hri_strict_detector_is_causal_under_future_perturbation():
    hri = rg.load_hri()
    base = rg.hri_detector(hri, "pax_total")
    for cut in ("2020-04", "2021-06", "2022-10"):
        h2 = hri.copy()
        h2.loc[h2.index > pd.Period(cut, "M"), "pax_total"] *= 7
        alt = rg.hri_detector(h2, "pax_total")
        sl = base.index <= pd.Period(cut, "M")
        assert (base.loc[sl, "state"].values == alt.loc[sl, "state"].values).all(), cut


def test_online_exposure_stamps_filings_by_filing_or_acceptance_time():
    """Static check of step0y (unfinished): filings are listed with filingDate and acceptanceDateTime (ET);
    no period-end/reportDate is used as a public date in the code that exists today."""
    src = (ROOT / "src" / "step0y_online_exposure.py").read_text(encoding="utf-8")
    assert "acceptanceDateTime" in src and "filingDate" in src
    assert "public_date = reportDate" not in src and '"public_date"] = row["reportDate"]' not in src


# ============================================================================ demonstrated leaks (xfail)
@pytest.mark.xfail(strict=True, reason="LA-regime_online-1: R1 'no trade overlapping the closure' drops trades "
                                       "entered before the closure was public (B_live 2020-02: entry 2020-03-02)")
def test_r1_real_time_rule_does_not_drop_trades_entered_before_announcement(daily):
    reg = daily.set_index("date")
    # B_live signal month 2020-02: entry 2020-03-02 open, exit 2020-03-27 close (src.step2_sleeves.trade_window).
    # Nobody knew on 2020-03-02 that Nevada would close casinos on 2020-03-17 (announced that afternoon).
    assert rg.overlaps_closure("2020-03-02", "2020-03-27", reg) is False


@pytest.mark.xfail(strict=True, reason="LA-regime_online-2: '_r35' airport detectors date months at month-end+35d, "
                                       "earlier than the airport's own public date for 13 of 38 dev months")
def test_r35_knowable_not_before_observed_airport_public_date():
    h = pd.read_csv(HRI_CSV, usecols=["month", "public_date", "public_date_source"])
    h = h[(h["public_date_source"] == "pdf_metadata_creation_date") & (h["month"] <= "2024-12")]
    me = pd.PeriodIndex(h["month"], freq="M").end_time.normalize()
    r35 = pd.Series(me + pd.Timedelta(days=rg.HRI_RULE_LAG_DAYS), index=h.index)
    assert (r35 >= pd.to_datetime(h["public_date"])).all()


@pytest.mark.xfail(strict=True, reason="LA-regime_online-3: TSA x28/N365 ratio is filled for 2020-01-28..2020-02-29 "
                                       "although TSA only began publishing daily throughput in March 2020")
def test_tsa_ratio_blank_before_tsa_publication_began(daily):
    pre = daily[daily["date"] < TSA_FIRST_PUBLIC_MONTH_START]
    assert pre["tsa_x28_over_N365"].isna().all()


@pytest.mark.xfail(strict=True, reason="LA-regime_online-4: TSA public_date = data day + 1 calendar day, but TSA "
                                       "posts Mon-Fri only (Fri/Sat data are public on Monday)")
def test_tsa_public_date_respects_weekday_posting_schedule(tsa):
    sched = pd.Series([_tsa_posting_day(d) for d in tsa.index], index=tsa.index)
    assert (tsa["public_date"] >= sched).all()


@pytest.mark.xfail(strict=True, reason="LA-regime_online-5: regime_monthly.csv exposes no R3 flag with a knowable "
                                       "date that step7's guarded reader recognises (as-of-decision lookup missing)")
def test_regime_monthly_offers_a_dated_r3_flag_for_step7(monthly):
    tree = ast.parse((ROOT / "src" / "step7_train.py").read_text(encoding="utf-8"))
    consts = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("REGIME_FLAG_COLUMNS", "REGIME_PUBLIC_COLUMNS"):
                consts[node.targets[0].id] = ast.literal_eval(node.value)
    flag = next((c for c in consts["REGIME_FLAG_COLUMNS"] if c in monthly.columns), None)
    assert flag is not None
    pub = [p.format(flag=flag) for p in consts["REGIME_PUBLIC_COLUMNS"]]
    assert any(p in monthly.columns for p in pub)
