"""
Look-ahead audit, lens "faa_flight" (FAA OPSNET / TFMSC timing, vintages, national control).

Report: results/lookahead_audit/faa_flight.md

Normal tests confirm a timing rule is implemented as documented. Tests marked
xfail(strict=True) DEMONSTRATE a leak/risk found by the audit (they fail today, so the shared
suite stays green; once the owning job fixes the issue the test XPASSes and strict=True turns
that into a failure, which is the signal to drop the xfail marker).

Evidence for the public-date rules (accessed 2026-10-03):
  OPSNET: "finalized OPSNET operations and delay data for each month on the 20th of the next
          month; i.e., June data are available on July 20."
          https://www.aspm.faa.gov/aspmhelp/index/Operations_Network_(OPSNET).html
  TFMSC : "Monthly data become accessible within 31 days after month-end ... June records appear
          by August 1st" https://www.aspm.faa.gov/aspmhelp/index/TFMSC.html  and "approximately
          10 days after the end of the month" https://www.aspm.faa.gov/aspmhelp/index/TFMSC_Manual.html
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import DATA
from src.lib import calendar as cal

MODEL_DATA = DATA / "model_data.csv"
RELEASE_CAL = DATA / "release_calendar.csv"
HARRY_REID = DATA / "factors" / "harry_reid_monthly.csv"
OPSNET_MONTHLY = DATA / "opsnet_monthly.csv"
DEV_END = pd.Timestamp("2024-12-31")


def _rc():
    rc = pd.read_csv(RELEASE_CAL)
    for c in ("opsnet_public", "tfmsc_live_public", "tfmsc_conservative_public"):
        rc[c] = pd.to_datetime(rc[c])
    rc["p"] = pd.PeriodIndex(rc["data_month"], freq="M")
    return rc


def _md():
    md = pd.read_csv(MODEL_DATA)
    for c in ("opsnet_public", "tfmsc_live_public", "tfmsc_conservative_public", "ngcb_public"):
        md[c] = pd.to_datetime(md[c])
    return md


# ------------------------------------------------------------------ rules implemented as documented
def test_opsnet_public_is_first_session_on_or_after_20th_of_t_plus_1():
    """FAA: finalized OPSNET month t is public on the 20th of t+1. The calendar must never be earlier."""
    rc = _rc()
    for p, pub in zip(rc["p"], rc["opsnet_public"]):
        t1 = p + 1
        twentieth = pd.Timestamp(t1.year, t1.month, 20)
        assert pub >= twentieth, (str(p), pub)
        assert pub == cal.next_trading_day(twentieth, include_self=True), (str(p), pub)


def test_tfmsc_live_public_is_first_session_of_t_plus_1():
    """B_live's labelled assumption (HANDOFF Sleeve B note): first NYSE session of month t+1."""
    rc = _rc()
    for p, pub in zip(rc["p"], rc["tfmsc_live_public"]):
        t1 = p + 1
        assert pub == cal.next_trading_day(pd.Timestamp(t1.year, t1.month, 1), include_self=True)


def test_tfmsc_conservative_base_entry_not_before_faa_example_date():
    """FAA's own example ('June records appear by August 1st'): under the BASE timing (17:00 rule ->
    next session) a B_cons entry must never be before the first session on/after the 1st of t+2."""
    rc = _rc()
    for p, pub in zip(rc["p"], rc["tfmsc_conservative_public"]):
        t2 = p + 2
        first_t2 = cal.next_trading_day(pd.Timestamp(t2.year, t2.month, 1), include_self=True)
        entry = cal.next_trading_day(pub, include_self=False)
        assert entry >= first_t2, (str(p), pub, entry)


def test_sleeve_A_uses_opsnet_timing_for_both_vegas_and_national_legs():
    """Check (4): Sleeve A's excess_natl = vegas_yoy - natl_control_yoy; both legs are OPSNET, so
    every Sleeve-A entry must be strictly after opsnet_public(t)."""
    from src.lib import sleeves
    md = pd.read_csv(MODEL_DATA)
    pub = _md().set_index("month")["opsnet_public"]
    trades = sleeves.build_sleeve_A(md)
    assert trades
    for t in trades:
        m = t.meta["signal_month"]
        assert pd.Timestamp(t.meta["entry_session"]) > pub.loc[m], m


def test_casino_index_excess_columns_wait_for_opsnet_control():
    """step0l does it right: *_excess_natl public date = max(tfmsc_live_public, opsnet_public)."""
    from src.step0l_casino_plane_model import public_dates
    md = _md()
    md["month"] = pd.PeriodIndex(md["month"], freq="M")
    md = md.set_index("month")
    months = md.index[(md.index >= pd.Period("2016-01", "M")) & (md.index <= pd.Period("2024-12", "M"))]
    live, live_ops = public_dates(months, md)
    assert (live_ops >= md.loc[months, "opsnet_public"]).all()


def test_model_data_every_row_has_faa_public_dates():
    md = _md()
    for c in ("opsnet_public", "tfmsc_live_public", "tfmsc_conservative_public"):
        assert md[c].notna().all(), c


# ------------------------------------------------------------------ demonstrated leaks / risks
@pytest.mark.xfail(strict=True, reason="LA-faa_flight-1: B_live enters on day 1 of t+1 but its signal "
                   "longrange_excess_natl subtracts the OPSNET national control, public only ~20th of t+1")
def test_B_live_entry_after_national_control_is_public():
    from src.lib import sleeves
    md = pd.read_csv(MODEL_DATA)
    pub = _md().set_index("month")["opsnet_public"]
    trades = sleeves.build_sleeve_B(md, version="live", signal="longrange_excess_natl")
    assert trades
    early = [t.meta["signal_month"] for t in trades
             if pd.Timestamp(t.meta["entry_session"]) <= pub.loc[t.meta["signal_month"]]]
    assert not early, f"{len(early)}/{len(trades)} B_live trades enter before natl control is public"


@pytest.mark.xfail(strict=True, reason="LA-faa_flight-2: step5 stamps excess_tebpbi (pure OPSNET) and "
                   "*_excess_natl (TFMSC+OPSNET) with tfmsc_live_public instead of opsnet/max date")
def test_step5_public_stamps_respect_opsnet_leg():
    from src.step5_correlation_sweep import load_model_data, build_vegas_jets
    md = load_model_data()
    _x, pub, _cat, _basis = build_vegas_jets(md)
    ops = md["opsnet_public"]
    for c in ("excess_tebpbi", "bizjet_excess_natl", "longrange_excess_natl"):
        assert (pub[c] >= ops).all(), c


@pytest.mark.xfail(strict=True, reason="LA-faa_flight-2: features_monthly stamps avi_*_excess_natl_z__public "
                   "with tfmsc_live_public, earlier than its OPSNET national-control leg")
def test_step7_feature_public_stamps_respect_opsnet_leg():
    f = pd.read_csv(DATA / "ml" / "features_monthly.csv").set_index("data_month")
    ops = _md().set_index("month")["opsnet_public"].reindex(f.index)
    for c in ("avi_longrange_excess_natl_z__public", "avi_bizjet_excess_natl_z__public"):
        p = pd.to_datetime(f[c])
        ok = p.isna() | ops.isna() | (p >= ops)
        assert ok.all(), (c, int((~ok).sum()))


@pytest.mark.xfail(strict=True, reason="LA-faa_flight-3: 2026 OPSNET vintage differs from the contemporaneous "
                   "Harry Reid monthly report for LAS private ops (2019-01 -2.3%, 2024-07 +10.5%) in dev non-COVID months")
def test_opsnet_las_private_matches_contemporaneous_airport_report():
    if not HARRY_REID.exists():
        pytest.skip("harry_reid_monthly.csv not built")
    h = pd.read_csv(HARRY_REID)
    o = pd.read_csv(OPSNET_MONTHLY)
    md = pd.read_csv(MODEL_DATA)[["month", "covid_flag"]]
    m = h.merge(o, on="month").merge(md, on="month").dropna(subset=["ops_air_taxi", "ops_general_aviation"])
    m = m[(m["month"] <= "2024-12") & (m["covid_flag"] == 0)]
    hr = m["ops_air_taxi"] + m["ops_general_aviation"]
    op = m["LAS_itin_air_taxi"] + m["LAS_itin_ga"]
    pct = (hr / op - 1.0).abs() * 100
    bad = m.loc[pct > 1.0, "month"].tolist()
    assert not bad, bad
