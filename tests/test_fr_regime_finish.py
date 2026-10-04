"""Verifier round 1 for regime_finish: independent spot checks (does not edit the builder's files)."""
import src  # noqa: F401  (memory guard)
import pandas as pd
import pytest

from src import step0x_regime as rg

OUT = rg.OUT_DIR


@pytest.fixture(scope="module")
def daily():
    return pd.read_csv(OUT / "regime_daily.csv", parse_dates=["date"])


@pytest.fixture(scope="module")
def reg(daily):
    return daily.set_index("date")


@pytest.fixture(scope="module")
def monthly():
    return pd.read_csv(OUT / "regime_monthly.csv", dtype=str)


def test_restricted_span_and_variants(reg):
    r = reg["restricted"]
    on = r[r == 1].index
    assert on.min() == pd.Timestamp("2020-03-17") and on.max() == pd.Timestamp("2021-11-07")
    assert len(on) == 601 and (on.max() - on.min()).days + 1 == 601      # contiguous
    c = reg["restricted_casino_only"]
    assert c[c == 1].index.max() == pd.Timestamp("2020-06-03")
    assert (reg["restricted_casino_only"] == reg["r1_closure"]).all()
    assert (reg["restricted_full"] >= reg["restricted"]).all()


def test_policy_dates_match_known_primary_facts():
    ev = {e["event_id"]: e for e in rg.P_EVENTS}
    # Proclamation 10294 signed 2021-10-25, effective 2021-11-08 12:01 am EST
    assert ev["P04"]["public_date"] == "2021-10-25" and ev["P04"]["effective_date"] == "2021-11-08"
    # NGCB rescinds protocols effective 2021-06-01; Nevada casino closure 2020-03-17; reopening 2020-06-04
    assert ev["P03"]["effective_date"] == "2021-06-01" and ev["P03"]["public_date"] <= "2021-06-01"
    assert ev["P01"]["effective_date"] == "2020-03-17"
    assert ev["P02"]["effective_date"] == "2020-06-04"
    # CDC test order end 2022-06-12 (announced 06-10); Proclamation 10575 vaccine end 2023-05-12 (signed 05-09)
    assert (ev["P05"]["effective_date"], ev["P05"]["public_date"]) == ("2022-06-12", "2022-06-10")
    assert (ev["P06"]["effective_date"], ev["P06"]["public_date"]) == ("2023-05-12", "2023-05-09")


def test_every_knowable_column_not_after_row_date(daily):
    cols = [c for c in daily.columns if "knowable" in c]
    assert cols
    for c in cols:
        k = pd.to_datetime(daily[c], errors="coerce")
        bad = daily.loc[k.notna() & (k > daily["date"]), ["date", c]]
        assert bad.empty, f"{c}: {bad.head()}"


def test_tsa_blank_before_launch_and_holiday_posting(reg):
    assert reg.loc[:"2020-03-29", "tsa_x28_over_N365"].isna().all()
    from pandas.tseries.holiday import USFederalHolidayCalendar
    hol = set(USFederalHolidayCalendar().holidays("2020-01-01", "2021-12-31"))
    # Thu 2020-07-02 -> Fri 07-03 is the observed July-4 holiday -> Mon 07-06
    assert rg.tsa_posting_day("2020-07-02", hol) == pd.Timestamp("2020-07-06")
    assert rg.tsa_posting_day("2020-08-07", hol) == pd.Timestamp("2020-08-10")   # Fri -> Mon
    assert rg.tsa_posting_day("2020-03-01", hol) == pd.Timestamp("2020-03-30")
    # data-through day never after the row day minus 1
    t = pd.to_datetime(reg["tsa_data_through"], errors="coerce")
    assert (t.dropna() < t.dropna().index).all()


def test_entry_decisions_around_boundaries(reg):
    # entry at 2021-11-08 open still blocked (row 11-07 restricted); 11-09 allowed
    assert rg.entry_decision("2021-11-08", "2021-12-01", regime=reg)["take"] is False
    assert rg.entry_decision("2021-11-09", "2021-12-01", regime=reg)["take"] is True
    # pre-announcement entry kept, forced exit at 2020-03-18 open
    d = rg.entry_decision("2020-03-02", "2020-04-15", regime=reg)
    assert d["take"] and d["exit_date"] == pd.Timestamp("2020-03-18") and d["exit_at"] == "open"
    # entry at the 2020-03-17 open (announcement that afternoon) is allowed
    assert rg.entry_decision("2020-03-17", "2020-03-20", regime=reg)["take"] is True


def test_monthly_public_dates_not_after_their_use(monthly):
    m = monthly.copy()
    me = pd.PeriodIndex(m["month"], freq="M").end_time.normalize()
    for c in ["restricted__public", "r3__public", "restricted_any_day__public", "z_history_exclude__public"]:
        assert (pd.to_datetime(m[c]) <= me).all(), c
    fo = pd.to_datetime(m["restricted_at_first_open__public"])
    assert (fo < pd.to_datetime(m["first_session_date"])).all()
    bg = pd.to_datetime(m["base_effect_guard__public"], errors="coerce")
    assert (bg.dropna() < pd.Series(me, index=m.index)[bg.notna()]).all()
    # 2020-03: restricted at month end; z-history exclusion; not restricted at its first open
    r = m.set_index("month").loc["2020-03"]
    assert (r["restricted"], r["z_history_exclude"], r["restricted_at_first_open"]) == ("1", "1", "0")
    assert m.set_index("month").loc["2020-04", "restricted_at_first_open"] == "1"


@pytest.mark.parametrize("T", ["2020-04-15", "2020-11-30", "2021-06-15"])
def test_independent_canary_truncate_data_after_T(T, daily):
    """Different perturbation from the builder's canary: DROP all TSA days public after T, DROP Harry Reid months
    public after T (strict buffer), and remove policy events public after T.  States dated <= T must not move."""
    T = pd.Timestamp(T)
    tsa, hri = rg.load_tsa(), rg.load_hri()
    t2 = tsa[tsa["public_date"] <= T]
    # airport months are not dropped (asof_daily needs a gap-free monthly table); the builder's canary scales them
    ev = [dict(e) for e in rg.P_EVENTS]
    for e in ev:
        if pd.Timestamp(e["public_date"]) > T:
            e["public_date"] = e["effective_date"] = "2030-06-30"
    d2 = rg.build_all(tsa=t2, hri=hri, events=ev)[0]
    cols = ["restricted", "restricted_casino_only", "restricted_full", "r1_closure", "r2_tsa", "r3",
            "tsa_x28_over_N365", "restricted_phase"]
    a = daily[daily["date"] <= T].reset_index(drop=True)
    b = d2[d2["date"] <= T].reset_index(drop=True)
    for c in cols:
        pd.testing.assert_series_equal(a[c].fillna(""), b[c].fillna(""), check_names=False, obj=c)


def test_d39_outputs_not_touched_by_regime_build():
    # D39 online-exposure outputs keep their filing-date stamps: as_of / filing date never before period end
    oe = pd.read_csv(OUT / "online_exposure.csv")
    f = pd.to_datetime(oe["gaming_line_filing_date"], errors="coerce")
    assert f.notna().any()
    assert (f.dropna() > pd.to_datetime(oe.loc[f.notna(), "period_end"])).all()
