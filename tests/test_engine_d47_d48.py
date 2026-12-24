"""
test_engine_d47_d48.py -- the D47 / D48 / D39-43 changes in the sleeve builders and the engine's open-exit.

* engine: ("open_on", S) closes the position at the OPEN of S (hand-computed P&L incl. an ex-dividend day).
* D47: B_live's national control is the latest national YoY already PUBLISHED at the decision time.
* D48: policy-based RESTRICTED mask: no entry while restricted, forced exit at the next open after the closure
  announcement, restricted months leave the z history, variants REPLACE the mask (never layered).
* inperson_scaled (D39/D43): weight x the in-person scale read as of the decision.

Hand-made inputs where possible; the real data/model_data.csv and data/regime/*.csv for the facts about 2020-21.
"""
import numpy as np
import pandas as pd
import pytest

from src.config import DATA, TZ
from src.lib import sleeves as S
from src.lib.costs import CostModel
from src.lib.engine import LegSpec, Trade, run_trades
from tests.test_engine_accounting import CLOSES, DAYS, make_raw, store, et, D0, D1, D2, D3, D4

MD_PATH = DATA / "model_data.csv"
REG_PATH = DATA / "regime" / "regime_daily.csv"
needs_data = pytest.mark.skipif(not (MD_PATH.exists() and REG_PATH.exists()), reason="needs data/model_data.csv + regime_daily.csv")


# ================================================================================ engine: exit at the open
def _long_short(exit_rule, raw=None):
    legs = LegSpec(long_basket=["MGM"], hedge=["RRR"], hedge_mode="dollar")
    t = Trade(sleeve="A", signal_month="2024-02", info_ts=et("2024-03-01 09:30"), exit_rule=exit_rule, weight=1.0)
    return run_trades([t], legs, store(raw) if raw is not None else store(), CostModel.zero(), base_notional=1_000_000.0)


# fixture indices: D0 = 4, D1 = 5, D2 = 6, D3 = 7;  open[i] = close[i-1] + 0.5
def test_open_on_exit_books_only_the_overnight_gap_on_the_last_day():
    res = _long_short(("open_on", D3))
    row = res.trades.iloc[0]
    assert row["skipped_reason"] == "" and row["d0"] == D0 and row["d1"] == D3
    c = CLOSES
    mgm_in, mgm_out = c["MGM"][3] + 0.5, c["MGM"][6] + 0.5          # entry open D0, exit open D3
    rrr_in, rrr_out = c["RRR"][3] + 0.5, c["RRR"][6] + 0.5
    expected = (mgm_out / mgm_in - 1.0) - (rrr_out / rrr_in - 1.0)          # long basket, short dollar hedge
    assert row["gross_ret"] == pytest.approx(expected, abs=1e-12)
    # D3's P&L is the gap from the D2 close to the D3 open, on the notionals as drifted to the D2 close
    long_val, short_val = 1e6 * c["MGM"][6] / mgm_in, 1e6 * c["RRR"][6] / rrr_in
    gap_pnl = long_val * ((c["MGM"][6] + 0.5) / c["MGM"][6] - 1.0) - short_val * ((c["RRR"][6] + 0.5) / c["RRR"][6] - 1.0)
    assert res.daily.loc[D3, "gross_pnl"] == pytest.approx(gap_pnl, abs=1e-6)


def test_open_exit_differs_from_close_exit_by_exactly_the_last_session():
    c = CLOSES
    op = _long_short(("open_on", D3)).trades.iloc[0]
    cl3 = _long_short(("close_on", D3)).trades.iloc[0]
    cl2 = _long_short(("close_on", D2)).trades.iloc[0]
    assert op["gross_ret"] != cl3["gross_ret"] and op["gross_ret"] != cl2["gross_ret"]
    assert cl3["gross_ret"] == pytest.approx((c["MGM"][7] / (c["MGM"][3] + 0.5) - 1) - (c["RRR"][7] / (c["RRR"][3] + 0.5) - 1), abs=1e-12)
    assert cl2["gross_ret"] == pytest.approx((c["MGM"][6] / (c["MGM"][3] + 0.5) - 1) - (c["RRR"][6] / (c["RRR"][3] + 0.5) - 1), abs=1e-12)


def test_open_on_the_entry_day_is_exit_before_entry_and_hold_rules_unchanged():
    assert _long_short(("open_on", D0)).trades.iloc[0]["skipped_reason"] == "exit_before_entry"
    assert _long_short(("close_on", D2)).trades.iloc[0]["d1"] == D2
    assert _long_short(("hold_days", 2)).trades.iloc[0]["d1"] == D2
    with pytest.raises(ValueError):
        _long_short(("nope", D2))


def test_open_exit_collects_a_dividend_that_goes_ex_on_the_exit_day():
    # MGM goes ex-dividend on D3 (index 7): adjusted history before D3 is scaled by f < 1, D3 itself is unadjusted
    f = 0.97
    adj = {s_: list(CLOSES[s_]) for s_ in CLOSES}
    adj["MGM"] = [x * f if i < 7 else x for i, x in enumerate(CLOSES["MGM"])]
    res = _long_short(("open_on", D3), raw=make_raw(DAYS, CLOSES, adj=adj)).trades.iloc[0]
    c = CLOSES
    mgm_mult = (c["MGM"][6] + 0.5) / ((c["MGM"][3] + 0.5) * f)             # price gap / adjusted previous close
    rrr_mult = (c["RRR"][6] + 0.5) / (c["RRR"][3] + 0.5)
    assert res["gross_ret"] == pytest.approx((mgm_mult - 1.0) - (rrr_mult - 1.0), abs=1e-12)
    assert res["gross_ret"] > (((c["MGM"][6] + 0.5) / (c["MGM"][3] + 0.5) - 1.0) - (rrr_mult - 1.0))   # more than without it


def test_open_exit_does_not_see_a_dividend_that_comes_after_the_exit():
    # MGM goes ex-dividend after D3: every adjusted price up to D3 is scaled by the same f, so nothing may change
    f = 0.9
    adj = {s_: list(CLOSES[s_]) for s_ in CLOSES}
    adj["MGM"] = [x * f if i < 8 else x for i, x in enumerate(CLOSES["MGM"])]
    plain = _long_short(("open_on", D3))
    paid_later = _long_short(("open_on", D3), raw=make_raw(DAYS, CLOSES, adj=adj))
    assert paid_later.trades.iloc[0]["gross_ret"] == pytest.approx(plain.trades.iloc[0]["gross_ret"], abs=1e-12)
    assert paid_later.daily.loc[D3, "gross_pnl"] == pytest.approx(plain.daily.loc[D3, "gross_pnl"], abs=1e-6)


# ================================================================================ D47
@needs_data
def test_B_live_control_is_the_latest_published_one_and_never_after_the_signal_month():
    md = S.load_model_data()
    trades = S.build_sleeve_B(md, version="live", signal="longrange_excess_natl", params={"regime": "none"})
    ops = pd.Series(pd.to_datetime(md["opsnet_public"]).to_numpy(), index=md["month"])
    assert len(trades) > 60
    for t in trades:
        cm = t.meta["control_month"]
        assert cm <= t.signal_month
        # the control's OPSNET release (17:00 ET) was already out when the 09:30 decision was taken
        assert pd.Timestamp(f"{ops[cm].date()} 17:00", tz=TZ) <= t.info_ts
        # ... and no newer month (<= t) had been released
        newer = [m for m in md["month"] if cm < m <= t.signal_month and pd.Timestamp(f"{ops[m].date()} 17:00", tz=TZ) <= t.info_ts]
        assert newer == []
    # the usual case is t-1: B_live decides on the first session of t+1, OPSNET(t) comes out around the 20th
    lag = [(pd.Period(t.signal_month, "M") - pd.Period(t.meta["control_month"], "M")).n for t in trades]
    assert set(lag) <= {0, 1, 2} and np.mean([x == 1 for x in lag]) > 0.9


@needs_data
def test_B_live_weight_ignores_a_control_value_published_after_the_decision():
    md = S.load_model_data()
    base = {t.signal_month: t for t in S.build_sleeve_B(md, params={"regime": "none"})}
    row = md["month"] == "2018-05"                       # OPSNET(2018-05) is public 2018-06-20, B_live decides 2018-06-01
    pert = md.copy()
    pert["natl_control_yoy"] = pert["natl_control_yoy"].astype(float)
    pert.loc[row, "natl_control_yoy"] = pert.loc[row, "natl_control_yoy"] + 0.25
    got = {t.signal_month: t for t in S.build_sleeve_B(pert, params={"regime": "none"})}
    assert got["2018-05"].weight == base["2018-05"].weight and got["2018-05"].meta["z"] == base["2018-05"].meta["z"]


@needs_data
def test_as_implemented_variant_keeps_the_old_column_and_is_flagged():
    md = S.load_model_data()
    old = S.build_sleeve_B(md, params={"regime": "none", "control_timing": "as_implemented"})
    new = S.build_sleeve_B(md, params={"regime": "none"})
    col = md.set_index("month")["longrange_excess_natl"]
    assert all(t.meta["raw_signal"] == pytest.approx(col[t.signal_month]) for t in old)
    assert all(t.meta["control_timing"] == "as_implemented" for t in old)
    assert all(t.meta["control_timing"] == "public_date" for t in new)
    assert [t.weight for t in old] != [t.weight for t in new]
    with pytest.raises(ValueError):
        S.build_sleeve_B(md, params={"control_timing": "whenever"})


def test_missing_yoy_columns_fall_back_loudly_not_silently():
    md = pd.DataFrame({"month": [f"2016-{m:02d}" for m in range(1, 13)] + [f"2017-{m:02d}" for m in range(1, 7)]})
    rng = np.random.default_rng(3)
    for c in ("excess_natl", "longrange_excess_natl", "hold_luck", "lr_share_chg"):
        md[c] = rng.normal(size=len(md))
    md["covid_flag"] = 0
    md["tfmsc_live_public"] = pd.to_datetime(md["month"] + "-28") + pd.Timedelta(days=5)
    md["ngcb_public"] = pd.to_datetime(md["month"] + "-28") + pd.Timedelta(days=30)
    md["opsnet_public"] = pd.to_datetime(md["month"] + "-28") + pd.Timedelta(days=20)
    for c in ("tfmsc_live_public", "ngcb_public", "opsnet_public"):
        md[c] = md[c].apply(lambda d: d + pd.offsets.BDay(0))
    with pytest.warns(UserWarning, match="D47"):
        tr = S.build_sleeve_B(md, params={"regime": "none"})
    assert all(t.meta["control_timing"] == "as_implemented_columns_missing" for t in tr)


# ================================================================================ D48
@needs_data
def test_primary_regime_blocks_every_entry_while_restricted_and_never_trades_a_restricted_month():
    md = S.load_model_data()
    reg = S.load_regime_daily()
    for build, kw in ((S.build_sleeve_A, {}), (S.build_sleeve_B, {}), (S.build_sleeve_C, {"hold_days": 20})):
        for t in build(md, **kw):
            entry = pd.Timestamp(t.meta["entry_session"])
            assert reg.loc[entry - pd.Timedelta(days=1), "restricted"] == 0
            m0 = pd.Period(t.signal_month, "M")
            days = reg.loc[m0.start_time:m0.end_time, "restricted"]
            assert days.max() == 0


@needs_data
def test_position_open_at_the_closure_announcement_exits_at_the_next_open():
    md = S.load_model_data()
    b = {t.signal_month: t for t in S.build_sleeve_B(md)}["2020-02"]          # enters 2020-03-02, closure announced 03-17
    assert b.meta["forced_exit"] is True
    assert b.exit_rule == ("open_on", pd.Timestamp("2020-03-18"))             # first session open after the 17:00 notice
    assert b.meta["exit_session"] == pd.Timestamp("2020-03-18")
    a = {t.signal_month: t for t in S.build_sleeve_A(md)}["2020-01"]          # exits 2020-03-02, before the announcement
    assert a.meta["forced_exit"] is False and a.exit_rule[0] == "close_on"
    # the hindsight window variant drops the B 2020-02 trade completely (its window touches the fixed window)
    assert "2020-02" not in {t.signal_month for t in S.build_sleeve_B(md, params={"regime": "a1_handoff_window"})}


@needs_data
def test_restricted_months_leave_the_z_history_and_later_trades_do_not_depend_on_their_values():
    md = S.load_model_data()
    base = {t.signal_month: t for t in S.build_sleeve_A(md)}
    pert = md.copy()
    bad = (pert["month"] >= "2020-03") & (pert["month"] <= "2021-11")          # exactly the RESTRICTED months
    pert.loc[bad, "excess_natl"] = 1e6
    got = {t.signal_month: t for t in S.build_sleeve_A(pert)}
    assert set(base) == set(got)
    assert all(base[m].meta["z"] == got[m].meta["z"] for m in base)
    # the old D4 mask (covid_flag) cannot be fooled this way for 2021-12..2022-06 but is the same machinery
    old = S.build_sleeve_A(md, params={"regime": "d4_old"})
    assert {t.signal_month for t in old}.isdisjoint({"2020-03", "2021-06", "2022-06"})


@needs_data
def test_variants_replace_the_mask_instead_of_layering_it():
    md = S.load_model_data()
    months = lambda reg: {t.signal_month for t in S.build_sleeve_A(md, params={"regime": reg})}   # noqa: E731
    prim, reopen, r3 = months("policy"), months("casino_reopen"), months("r3")
    a1, flat, d4 = months("a1_handoff_window"), months("covid_flat_to_2021"), months("d4_old")
    guard = months("base_effect_guard")
    # casino-reopen-only trades the months the primary mask blocks (2020-06 .. 2021-11 signals) -> it is NOT a subset
    assert reopen - prim != set()
    assert guard < prim                                                       # the guard only removes months
    assert a1 <= d4                                                           # A1 = D4 + trade-window drops
    assert flat - a1 != set()                                                 # window ending 2021-12 re-admits 2022-01..06 months
    assert r3 != prim
    for name in ("policy", "r3", "a1_handoff_window", "d4_old"):
        assert S.REGIMES[name]["kind"] in ("flag", "window", "covid_flag")
    with pytest.raises(ValueError):
        S.build_sleeve_A(md, params={"regime": "layered"})


@needs_data
def test_a1_window_variant_has_no_trade_touching_the_window():
    md = S.load_model_data()
    for build, kw in ((S.build_sleeve_A, {}), (S.build_sleeve_B, {}), (S.build_sleeve_C, {"hold_days": 20})):
        for t in build(md, params={"regime": "a1_handoff_window"}, **kw):
            e, x = pd.Timestamp(t.meta["entry_session"]), pd.Timestamp(t.meta["exit_session"])
            assert not (e <= pd.Timestamp("2022-06-30") and x >= pd.Timestamp("2020-03-01"))


@needs_data
def test_r3_is_read_at_the_entry_date_not_keyed_by_the_signal_month():
    md = S.load_model_data()
    reg = S.load_regime_daily()
    for t in S.build_sleeve_A(md, params={"regime": "r3"}):
        entry = pd.Timestamp(t.meta["entry_session"])
        assert reg.loc[entry - pd.Timedelta(days=1), "r3"] == 0
    # injecting a different table changes the decision: the builder reads the table it is given
    flipped = reg.copy()
    flipped["r3"] = 1
    assert S.build_sleeve_A(md, params={"regime": "r3", "regime_daily": flipped}) == []


def test_regime_mask_hand_made_calendar():
    days = pd.date_range("2019-12-01", "2020-04-30")
    reg = pd.DataFrame({"restricted": (days >= pd.Timestamp("2020-03-17")).astype(int)}, index=days)
    md = pd.DataFrame({"month": ["2020-01", "2020-02", "2020-03", "2020-04"]})
    mask = S.RegimeMask(md, {"regime": "policy", "regime_daily": reg})
    assert mask.skip == {"2020-03": "restricted_month", "2020-04": "restricted_month"}
    assert list(mask.exclude) == [0.0, 0.0, 1.0, 1.0]
    # entry Wed 2020-03-18 is blocked (row of 03-17 is set); entry Tue 03-17 is not (row of 03-16 is 0)
    assert mask.check_trade(pd.Timestamp("2020-03-18"), pd.Timestamp("2020-03-31"), ("close_on", pd.Timestamp("2020-03-31")))[0] \
        == "restricted_entry_blocked"
    reason, rule, forced = mask.check_trade(pd.Timestamp("2020-03-02"), pd.Timestamp("2020-03-31"),
                                            ("close_on", pd.Timestamp("2020-03-31")))
    assert reason is None and forced and rule == ("open_on", pd.Timestamp("2020-03-18"))
    reason, rule, forced = mask.check_trade(pd.Timestamp("2020-03-17"), pd.Timestamp("2020-03-17") + pd.Timedelta(days=0),
                                            ("close_on", pd.Timestamp("2020-03-17")))
    assert reason is None and not forced


# ================================================================================ inperson_scaled
@needs_data
def test_inperson_scaled_weight_is_base_weight_times_the_scale_usable_at_entry():
    md = S.load_model_data()
    tab = S.load_in_person_table()
    base = {t.signal_month: t for t in S.build_sleeve_A(md)}
    sc = {t.signal_month: t for t in S.build_sleeve_A(md, params={"inperson_scaled": True})}
    assert set(base) == set(sc)
    for m, t in sc.items():
        entry = pd.Timestamp(t.meta["entry_session"])
        s = float(tab.loc[entry - pd.Timedelta(days=1), "scale_vs_rrr_byd_hedge"])
        assert 0.5 <= s <= 1.5
        assert t.weight == pytest.approx(base[m].weight * s)
        assert t.meta["inperson_scale"] == pytest.approx(s)
    spy = S.build_sleeve_A(md, params={"inperson_scaled": True, "inperson_hedge": "spy"})
    assert spy[0].meta["inperson_scale"] == pytest.approx(float(tab.loc[pd.Timestamp(spy[0].meta["entry_session"]) - pd.Timedelta(days=1), "scale_vs_spy_hedge"]))
    with pytest.raises(ValueError):
        S.build_sleeve_A(md, params={"inperson_scaled": True, "inperson_hedge": "qqq"})


def test_inperson_scale_is_one_when_off_or_when_the_table_has_no_row():
    assert S.inperson_scale_at(pd.Timestamp("2020-05-01"), {}) == 1.0
    tab = pd.DataFrame({"scale_vs_rrr_byd_hedge": [1.2]}, index=[pd.Timestamp("2020-04-30")])
    assert S.inperson_scale_at(pd.Timestamp("2020-05-01"), {"inperson_scaled": True, "inperson_table": tab}) == 1.2
    assert S.inperson_scale_at(pd.Timestamp("2020-06-01"), {"inperson_scaled": True, "inperson_table": tab}) == 1.0
