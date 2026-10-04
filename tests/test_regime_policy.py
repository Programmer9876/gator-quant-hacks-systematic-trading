"""
tests/test_regime_policy.py  --  tests for job "regime_finish" (src/step0x_regime.py, D48 policy state + audit fixes)

What is checked
  * the D48 policy events: dates, public-before-or-at-use, primary sources, the later-of rule
  * the daily / monthly RESTRICTED flags and their knowable dates
  * the real-time R1 trade rule (no entry after the announcement, forced exit at the next open, no hindsight drop)
  * audit fixes: TSA weekday posting + March-2020 start, Harry Reid buffer and conservative lag
  * CANARY: change every input that became public AFTER day T -> every state dated at or before T is unchanged

Run:  python -m pytest -q tests/test_regime_policy.py     (reads data/regime/*.csv from `python -m src.step0x_regime`; no network)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import step0x_regime as rg

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "data" / "regime"
HRI_CSV = ROOT / "data" / "factors" / "harry_reid_monthly.csv"


@pytest.fixture(scope="module")
def daily():
    return pd.read_csv(REG / "regime_daily.csv", parse_dates=["date"])


@pytest.fixture(scope="module")
def reg(daily):
    return daily.set_index("date")


@pytest.fixture(scope="module")
def monthly():
    return pd.read_csv(REG / "regime_monthly.csv")


# ------------------------------------------------------------------------------ the events
def test_policy_events_dates_and_sources():
    ev = pd.read_csv(REG / "policy_events.csv", dtype=str).fillna("").set_index("event_id")
    assert list(ev.index) == ["P01", "P02", "P03", "P04", "P05", "P06"]
    assert ev.loc["P01", "public_date"] == "2020-03-17"
    assert ev.loc["P02", "effective_date"] == "2020-06-04"
    assert ev.loc["P03", "effective_date"] == "2021-06-01" and ev.loc["P03", "public_date"] == "2021-05-26"
    assert ev.loc["P04", "effective_date"] == "2021-11-08" and ev.loc["P04", "public_date"] == "2021-10-25"
    assert ev.loc["P06", "effective_date"] == "2023-05-12"
    for eid, r in ev.iterrows():
        assert r["source1_url"].startswith("https://") and r["source1_publisher"], eid
        assert r["accessed"] == "2026-10-03"
        # an event counts as lifted from the later of its effective and public date -- never earlier than either
        assert r["free_from_date"] == max(r["effective_date"], r["public_date"]), eid
        assert r["public_date"] <= r["free_from_date"], eid


def test_primary_state_is_the_later_of_nv_limits_and_air_travel(reg):
    on = reg.index[reg["restricted"] == 1]
    assert on.min() == pd.Timestamp("2020-03-17") and on.max() == pd.Timestamp("2021-11-07")
    assert len(on) == 601 and (on[-1] - on[0]).days + 1 == 601           # one unbroken episode
    # Nevada lifted on 2021-06-01, the US on 2021-11-08: the air-travel component is the binding one
    assert reg.loc["2021-05-31", "restricted_nv_pending"] == 1 and reg.loc["2021-06-01", "restricted_nv_pending"] == 0
    assert reg.loc["2021-11-07", "restricted_air_pending"] == 1 and reg.loc["2021-11-08", "restricted_air_pending"] == 0
    assert reg.loc["2021-07-01", "restricted_phase"] == "air_travel" and reg.loc["2020-05-01", "restricted_phase"] == "closure"
    assert reg.loc["2020-07-01", "restricted_phase"] == "nv_limits"
    assert reg.loc["2021-11-08", "restricted"] == 0
    assert ((reg["restricted_nv_pending"] | reg["restricted_air_pending"]) == reg["restricted"]).all()


def test_variants_casino_only_and_extended(reg):
    assert (reg["restricted_casino_only"] == reg["r1_closure"]).all()      # closure -> reopening = R1
    assert reg["restricted_casino_only"].sum() == 79
    ext = reg.index[reg["restricted_full"] == 1]
    assert ext.max() == pd.Timestamp("2023-05-11")                         # vaccine requirement ended 2023-05-12
    assert (reg["restricted_full"] >= reg["restricted"]).all() and (reg["restricted"] >= reg["restricted_casino_only"]).all()


def test_knowable_dates_never_after_the_row(reg):
    k = pd.to_datetime(reg["restricted_knowable_date"])
    assert (k.dropna() <= reg.index[k.notna()]).all()
    assert k.loc[reg["restricted"] == 1].eq(pd.Timestamp("2020-03-17")).all()
    assert pd.isna(k.loc["2020-03-16"]) and k.loc["2021-11-08"] == pd.Timestamp("2021-10-25")


def test_policy_function_uses_max_of_effective_and_public():
    ev = [dict(e) for e in rg.P_EVENTS]
    # pretend NV published the lifting AFTER it took effect: it must not be used retroactively
    for e in ev:
        if e["event_id"] == "P03":
            e["public_date"] = "2021-07-15"
    rc = rg.restricted_columns(pd.date_range("2021-05-01", "2021-12-31"), ev).set_index("date")
    assert rc.loc["2021-06-01", "restricted_nv_pending"] == 1 and rc.loc["2021-07-15", "restricted_nv_pending"] == 0


# ------------------------------------------------------------------------------ real-time trade rule (LA-1)
def test_trade_entered_before_the_announcement_is_kept_then_exits_at_next_open(reg):
    # B_live signal 2020-02: entry 2020-03-02, planned exit 2020-03-27; the closure was announced on 03-17 evening
    r = rg.entry_decision("2020-03-02", "2020-03-27", "restricted", reg)
    assert r["take"] and r["exit_at"] == "open" and r["exit_date"] == pd.Timestamp("2020-03-18")
    assert rg.overlaps_closure("2020-03-02", "2020-03-27", reg) is False      # not dropped by hindsight


def test_entry_after_the_announcement_is_blocked_until_restriction_ends(reg):
    for entry in ("2020-03-18", "2020-03-23", "2020-12-01", "2021-11-08"):
        assert not rg.entry_decision(entry, "2022-01-31", "restricted", reg)["take"], entry
    ok = rg.entry_decision("2021-11-09", "2021-11-30", "restricted", reg)
    assert ok["take"] and ok["exit_at"] == "planned" and ok["exit_date"] == pd.Timestamp("2021-11-30")


def test_entry_the_day_of_the_announcement_open_is_not_blocked_but_exits_next_open(reg):
    r = rg.entry_decision("2020-03-17", "2020-03-27", "restricted", reg)       # entered at the 03-17 open: nobody knew
    assert r["take"] and r["exit_date"] == pd.Timestamp("2020-03-18")


def test_casino_only_variant_blocks_only_until_reopening(reg):
    assert not rg.entry_decision("2020-06-03", "2020-06-30", "restricted_casino_only", reg)["take"]
    assert rg.entry_decision("2020-06-05", "2020-06-30", "restricted_casino_only", reg)["take"]
    assert not rg.entry_decision("2020-06-05", "2020-06-30", "restricted", reg)["take"]


def test_flag_asof_follows_the_1700_et_convention(reg):
    assert rg.flag_asof("2020-03-17 16:59", "restricted", reg) == 0
    assert rg.flag_asof("2020-03-17 17:00", "restricted", reg) == 1
    assert rg.flag_asof("2020-03-18", "restricted", reg) == 1            # a bare date = the session open
    assert rg.flag_asof(pd.Timestamp("2020-03-17 20:59", tz="UTC"), "restricted", reg) == 0   # 16:59 EDT
    assert rg.flag_asof(pd.Timestamp("2020-03-17 21:00", tz="UTC"), "restricted", reg) == 1   # 17:00 EDT
    assert rg.flag_asof("2021-11-08 09:30", "restricted", reg) == 1       # row of 11-07 is still restricted
    assert rg.flag_asof("2021-11-09 09:30", "restricted", reg) == 0


def test_z_history_exclusion_is_as_they_occur(reg):
    assert rg.z_exclusion_months("2020-03-20", "restricted", reg) == []                 # March has not ended
    assert rg.z_exclusion_months("2020-04-01", "restricted", reg) == ["2020-03"]
    last = rg.z_exclusion_months("2022-01-01", "restricted", reg)
    assert last[0] == "2020-03" and last[-1] == "2021-11" and len(last) == 21


# ------------------------------------------------------------------------------ monthly readers
def test_monthly_columns_have_public_dates_not_after_month_end_or_decision(monthly):
    m = monthly.set_index("month")
    for flag in ("restricted", "r3", "restricted_any_day", "z_history_exclude"):
        pub = pd.to_datetime(m[flag + "__public"])
        month_end = pd.PeriodIndex(m.index, freq="M").end_time.normalize()
        assert (pub == month_end).all(), flag                      # known on the last day of the month, not before
    # an entry at the first open of the month uses a row published BEFORE the month starts
    pub0 = pd.to_datetime(m["restricted_at_first_open__public"])
    assert (pub0 == pd.to_datetime(m["first_session_date"]) - pd.Timedelta(days=1)).all()
    assert m.loc["2020-03", "restricted"] == 1 and m.loc["2020-03", "restricted_at_first_open"] == 0
    assert m.loc["2020-04", "restricted_at_first_open"] == 1
    assert m.loc["2021-11", "restricted"] == 0 and m.loc["2021-11", "restricted_any_day"] == 1
    assert m.loc["2020-02", "restricted_any_day"] == 0                      # the closure starts in March


def test_base_effect_guard_is_the_real_time_year_ago_flag(monthly):
    m = monthly.set_index("month")
    assert m.loc["2021-03", "base_effect_guard"] == 1 and m.loc["2022-11", "base_effect_guard"] == 1
    assert m.loc["2022-12", "base_effect_guard"] == 0 and m.loc["2021-02", "base_effect_guard"] == 0
    # known at the END of the year-ago month, i.e. 12 months before the month it guards
    assert m.loc["2021-03", "base_effect_guard__public"] == "2020-03-31"


# ------------------------------------------------------------------------------ audit fixes
def test_tsa_posting_schedule_weekdays_holidays_and_start():
    from pandas.tseries.holiday import USFederalHolidayCalendar
    hol = set(USFederalHolidayCalendar().holidays("2019-01-01", "2024-12-31"))
    assert rg.tsa_posting_day("2023-06-06", hol) == pd.Timestamp("2023-06-07")      # Tuesday -> Wednesday
    assert rg.tsa_posting_day("2023-06-09", hol) == pd.Timestamp("2023-06-12")      # Friday -> Monday
    assert rg.tsa_posting_day("2023-06-10", hol) == pd.Timestamp("2023-06-12")      # Saturday -> Monday
    assert rg.tsa_posting_day("2023-06-11", hol) == pd.Timestamp("2023-06-12")      # Sunday -> Monday
    assert rg.tsa_posting_day("2023-11-22", hol) == pd.Timestamp("2023-11-24")      # Wed before Thanksgiving -> Friday
    assert rg.tsa_posting_day("2019-06-04", hol) == pd.Timestamp("2020-03-30")      # nothing public before March 2020


def test_tsa_public_dates_in_loader_and_ratio_blank_before_launch(daily):
    t = rg.load_tsa()
    assert (t["public_date"] >= pd.Timestamp(rg.TSA_FIRST_PUBLIC)).all()
    assert (t["public_date"] > t.index).all() and (t["public_date"].dt.weekday < 5).all()
    assert daily.loc[daily["date"] < "2020-03-30", "tsa_x28_over_N365"].isna().all()


def test_harry_reid_lag_is_not_earlier_than_any_observed_public_date():
    h = pd.read_csv(HRI_CSV, usecols=["month", "public_date", "public_date_source"])
    h = h[(h["public_date_source"] == "pdf_metadata_creation_date") & (h["month"] <= "2024-12")]
    me = pd.PeriodIndex(h["month"], freq="M").end_time.normalize()
    lag = (pd.to_datetime(h["public_date"]) - me).dt.days
    assert lag.max() <= rg.HRI_RULE_LAG_DAYS < 100 and lag.max() >= 80        # the old 35 days was far too short
    assert ((me + pd.Timedelta(days=rg.HRI_RULE_LAG_DAYS)) >= pd.to_datetime(h["public_date"])).all()


def test_harry_reid_strict_knowable_includes_posting_buffer():
    hri = rg.load_hri()
    det = rg.hri_detector(hri, "pax_total")
    pub = hri["public_date"].dropna()
    k = det.loc[pub.index, "knowable"]
    assert (k >= pub + pd.offsets.BDay(rg.HRI_POSTING_BUFFER_BDAYS)).all()


# ------------------------------------------------------------------------------ CANARY
STATE_COLS = ["r1_closure", "restricted", "restricted_casino_only", "restricted_full", "restricted_nv_pending",
              "restricted_air_pending", "restricted_phase", "r2_tsa", "r3", "tsa_x28_over_N365", "tsa_frozen_baseline",
              "r2_hri_total", "r2_hri_intl", "r2_hri_total_lag", "r2_hri_intl_lag", "r3_hri_total_lag", "r3_hri_intl_lag", "r2_tsa_on040", "r2_tsa_on060",
              "r2_tsa_rec080", "r2_tsa_rec090", "r3_hri_total", "r3_hri_intl"]


@pytest.mark.parametrize("T", ["2020-03-30", "2020-06-04", "2021-05-27", "2021-10-26"])
def test_canary_perturbing_data_published_after_T_leaves_states_up_to_T_unchanged(T, daily):
    """Scale every TSA value and Harry Reid month that became public after T (x10, then x0.1), and move every policy
    event published after T to a different date.  A state dated at or before T may not move."""
    T = pd.Timestamp(T)
    base = daily[daily["date"] <= T].reset_index(drop=True)
    tsa, hri = rg.load_tsa(), rg.load_hri()
    month_end = pd.Series([m.end_time.normalize() for m in hri.index], index=hri.index)
    for factor in (10.0, 0.1):
        # strict airport columns are dated by the file's public dates (+buffer); the '_lag' columns assume a
        # month is public at month end + HRI_RULE_LAG_DAYS, so each family gets its own "published after T" mask
        for lag_family in (False, True):
            t2, h2 = tsa.copy(), hri.copy()
            t2.loc[t2["public_date"] > T, "value"] *= factor
            if lag_family:
                late = (month_end + pd.Timedelta(days=rg.HRI_RULE_LAG_DAYS)) > T
            else:
                late = h2["public_date"] + pd.offsets.BDay(rg.HRI_POSTING_BUFFER_BDAYS) > T
            h2.loc[late, ["pax_total", "pax_intl_total"]] *= factor
            ev = [dict(e) for e in rg.P_EVENTS]
            for e in ev:
                if pd.Timestamp(e["public_date"]) > T:
                    e["public_date"] = "2029-01-01"
                    e["effective_date"] = "2029-01-01"
            d2, _, _, _, _ = rg.build_all(tsa=t2, hri=h2, events=ev)
            got = d2[d2["date"] <= T].reset_index(drop=True)
            for c in STATE_COLS:
                if c.endswith("_lag") != lag_family and c.startswith(("r2_hri", "r3_hri")):
                    continue                                   # compared in the other family's run
                x, y = base[c], got[c]
                if c == "restricted_phase":
                    x, y = x.fillna(""), y.fillna("")
                pd.testing.assert_series_equal(x, y, check_names=False, obj=f"{c} (T={T.date()}, x{factor})")


def test_canary_actually_bites_after_T(daily):
    """Guard against a vacuous canary: the same perturbation DOES change states after T."""
    T = pd.Timestamp("2020-06-04")
    t2 = rg.load_tsa()
    t2.loc[t2["public_date"] > T, "value"] *= 10.0
    d2, _, _, _, _ = rg.build_all(tsa=t2)
    after = slice(pd.Timestamp("2020-07-01"), None)
    a = daily.set_index("date").loc[after, "r2_tsa"]
    b = d2.set_index("date").loc[after, "r2_tsa"]
    assert not a.equals(b)
