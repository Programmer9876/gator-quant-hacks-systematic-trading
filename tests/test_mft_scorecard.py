"""Tests for src/mft/scorecard.py - every expected number below was worked out by hand (see the comments)."""
import math

import numpy as np
import pandas as pd
import pytest

from src.mft import scorecard as sc

# ---- the 5-lot book ------------------------------------------------------------------------------------------------
# lot       pnl   notional   hold (min)   exit date
#   1       100     10000        390      2024-01-02      (1 session)
#   2       -50      5000        780      2024-01-02      (2)
#   3       200     20000       1170      2024-01-03      (3)
#   4      -100     10000       1950      2024-01-04      (5)
#   5        50      5000       3900      2024-01-04      (10)
LOTS = pd.DataFrame({
    "pnl": [100.0, -50.0, 200.0, -100.0, 50.0],
    "notional": [10000.0, 5000.0, 20000.0, 10000.0, 5000.0],
    "hold": [390.0, 780.0, 1170.0, 1950.0, 3900.0],
    "exit_date": pd.to_datetime(["2024-01-02", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-04"]),
})
# daily book: net 50, 200, -50 (sum 200 = sum of lot pnl); trade costs 10, 20, 30 (sum 60); before costs 60, 220, -20 (sum 260)
DAILY = pd.DataFrame({"date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
                      "pnl": [50.0, 200.0, -50.0], "pnl_before_costs": [60.0, 220.0, -20.0], "cost": [10.0, 20.0, 30.0],
                      "gross": [100.0, 200.0, 300.0]})


@pytest.fixture(scope="module")
def card():
    return sc.compute_scorecard(LOTS, DAILY, intended_horizon_sessions=4)


def test_counts_and_expectancy(card):
    assert card["n_trades"] == 5
    assert card["total_pnl_usd"] == pytest.approx(200.0)
    assert card["expectancy_usd"] == pytest.approx(40.0)                      # 200 / 5
    assert card["expectancy_bps"] == pytest.approx(40.0)                      # 200 / 50000 x 1e4
    # per-lot bps: +100, -100, +100, -100, +100 -> mean 20
    assert card["expectancy_bps_mean_of_lots"] == pytest.approx(20.0)


def test_day_clustered_se(card):
    # exit days: 01-02 (lots 1,2) = 50/15000 = 33.33 bps; 01-03 = 200/20000 = 100 bps; 01-04 (lots 4,5) = -50/15000 = -33.33 bps
    # mean 33.33, deviations 0, +66.67, -66.67 -> sample var = 2 x 66.67^2 / 2 = 4444.4 -> sd 66.667 -> SE = 66.667 / sqrt(3) = 38.4900
    assert card["n_exit_days"] == 3
    assert card["expectancy_bps_se"] == pytest.approx(66.666667 / math.sqrt(3), rel=1e-6)
    # ratio estimator: r = 200/50000 = 0.004; p_d - r n_d = 50-60=-10, 200-80=120, -50-60=-110; sum sq = 100+14400+12100 = 26600;
    # SE = sqrt(3/2) x sqrt(26600) / 50000 x 1e4 = 1.224745 x 163.0951 / 5 = 39.9500
    assert card["expectancy_bps_se_ratio"] == pytest.approx(math.sqrt(1.5) * math.sqrt(26600.0) / 50000.0 * 1e4, rel=1e-9)
    assert card["expectancy_bps_se_ratio"] == pytest.approx(39.95, abs=0.01)
    # Newey-West over 20 sessions (days 1, 2, 3 are neighbours): cross terms 2 x [20/21 x (-10x120 - 120x110) + 19/21 x 1100] < 0,
    # so the error stays at its floor, the ratio error
    assert card["expectancy_bps_se_nw"] == pytest.approx(card["expectancy_bps_se_ratio"], rel=1e-12)


def test_profit_factor_win_payoff(card):
    assert card["profit_factor"] == pytest.approx(350.0 / 150.0)              # wins 100+200+50, losses 50+100
    assert card["win_rate"] == pytest.approx(0.6)
    assert card["avg_win"] == pytest.approx(350.0 / 3)
    assert card["avg_loss"] == pytest.approx(75.0)
    assert card["payoff_ratio"] == pytest.approx((350.0 / 3) / 75.0)          # 1.5556
    assert card["breakeven_win_rate"] == pytest.approx(1.0 / (1.0 + 1.55555556), rel=1e-6)   # 0.391304


def test_hold_times(card):
    # sessions 1, 2, 3, 5, 10 -> median 3; p90 (linear) at position 3.6 -> 5 + 0.6 x (10 - 5) = 8
    assert card["hold_median_sessions"] == pytest.approx(3.0)
    assert card["hold_p90_sessions"] == pytest.approx(8.0)
    assert card["hold_p90_over_intended"] == pytest.approx(2.0)               # 8 / 4


def test_skew_and_tail(card):
    # mean 40; deviations 60, -90, 160, -140, 10; m2 = 57000/5 = 11400; m3 = 840000/5 = 168000
    assert card["skew_lot_pnl"] == pytest.approx(168000.0 / 11400.0 ** 1.5, rel=1e-9)
    assert card["skew_lot_pnl"] == pytest.approx(0.1380, abs=1e-3)
    assert card["worst_lot_usd"] == pytest.approx(-100.0)
    assert card["worst_lot_over_avg_win"] == pytest.approx(100.0 / (350.0 / 3))   # 0.857143


def test_costs_sharpe_drawdown_book(card):
    assert card["pnl_before_costs_usd"] == pytest.approx(260.0)
    assert card["trade_costs_usd"] == pytest.approx(60.0)
    assert card["cost_share_of_gross_edge"] == pytest.approx(60.0 / 260.0)    # 0.230769
    assert card["no_gross_edge"] is False
    # daily net 50, 200, -50: mean 66.667, sample sd = sqrt((277.78 + 17777.78 + 13611.11) / 2) = 125.8306
    assert card["sharpe_net"] == pytest.approx(66.666667 / 125.830573 * math.sqrt(252), rel=1e-5)   # 8.4106
    # cumulative 0, 50, 250, 200: peak 250 on 01-03, depth -50, never recovered -> duration to 01-04 = 1 day
    assert card["max_dd_usd"] == pytest.approx(-50.0)
    assert card["max_dd_duration_days"] == 1
    assert card["max_dd_unrecovered"] is True
    assert card["mean_gross_exposure_usd"] == pytest.approx(200.0)


def test_gates_of_the_book(card):
    # expectancy 40 > 0 ok; PF 2.33 >= 1.2 ok; cost share 0.23 <= 0.5 ok; p90/intended 2.0 <= 3 ok -> deployable
    assert card["g_expectancy"] and card["g_profit_factor"] and card["g_cost_share"] and card["g_hold"]
    assert card["deployable"] is True
    assert card["failed_gates"] == ""
    assert card["flag_dd_duration"] is False and card["flag_skew"] is False


def test_years_filter():
    old = pd.DataFrame({"pnl": [-1000.0], "notional": [1000.0], "hold": [390.0], "exit_date": pd.to_datetime(["2023-06-01"])})
    lots = pd.concat([old, LOTS], ignore_index=True)
    daily = pd.concat([pd.DataFrame({"date": pd.to_datetime(["2023-06-01"]), "pnl": [-1000.0], "pnl_before_costs": [-990.0], "cost": [10.0]}), DAILY],
                      ignore_index=True)
    c24 = sc.compute_scorecard(lots, daily, 4, years=[2024])
    assert c24["n_trades"] == 5 and c24["total_pnl_usd"] == pytest.approx(200.0) and c24["trade_costs_usd"] == pytest.approx(60.0)
    call = sc.compute_scorecard(lots, daily, 4)
    assert call["n_trades"] == 6 and call["total_pnl_usd"] == pytest.approx(-800.0)
    c23 = sc.compute_scorecard(lots, daily, 4, years=2023)
    assert c23["n_trades"] == 1 and c23["g_expectancy"] is False


def test_start_end_window_drops_lots_entered_before_start():
    # A lot entered 2023-12-29 and exited 2024-01-02 has an exit year of 2024 (so `years` keeps it) but was NOT entered in the window.
    lots = LOTS.copy()
    lots["entry_date"] = pd.to_datetime(["2023-12-29", "2024-01-02", "2024-01-02", "2024-01-03", "2024-01-03"])
    ky = sc.compute_scorecard(lots, DAILY, 4, years=[2024])
    assert ky["n_trades"] == 5                                   # years filter keeps the lot entered in 2023
    kw = sc.compute_scorecard(lots, DAILY, 4, start="2024-01-01", end="2024-12-31")
    assert kw["n_trades"] == 4 and kw["total_pnl_usd"] == pytest.approx(100.0)       # lot 1 (+100) dropped
    assert kw["start"] == "2024-01-01" and kw["end"] == "2024-12-31"
    ke = sc.compute_scorecard(lots, DAILY, 4, start="2024-01-01", end="2024-01-03")  # lot 1 entered before start, lots 4, 5 exit 01-04: dropped; daily 01-04 dropped
    assert ke["n_trades"] == 2 and ke["n_days"] == 2 and ke["daily_net_pnl_usd"] == pytest.approx(250.0)
    with pytest.raises(ValueError):
        sc.compute_scorecard(LOTS, DAILY, 4, start="2024-01-01")  # no entry_date column


def test_v1_holdout_2526_rows_are_inside_the_window():
    """The v1 2025-26 holdout rows must hold no trade entered before 2025-01-01 and no daily row before it (review fix)."""
    from pathlib import Path
    d = Path(__file__).resolve().parents[1] / "results" / "scorecard"
    lf, df_ = d / "v1_lots_holdout2526.csv", d / "v1_daily_holdout2526.csv"
    if not (lf.exists() and df_.exists()):
        pytest.skip("results/scorecard not built")
    lots = pd.read_csv(lf, parse_dates=["entry_date", "exit_date"])
    daily = pd.read_csv(df_, parse_dates=["date"])
    assert lots["entry_date"].min() >= pd.Timestamp("2025-01-01") and daily["date"].min() >= pd.Timestamp("2025-01-01")
    assert lots["exit_date"].max() <= pd.Timestamp("2026-09-30") and daily["date"].max() <= pd.Timestamp("2026-09-30")
    for k, g in lots.groupby("book"):                          # lot P&L and daily P&L tell the same story
        assert g["pnl"].sum() == pytest.approx(daily[daily.book == k]["pnl"].sum(), abs=1e-6)


# ---- no gross edge ------------------------------------------------------------------------------------------------
def test_no_gross_edge_case():
    lots = pd.DataFrame({"pnl": [-5.0, -5.0], "notional": [1000.0, 1000.0], "hold": [390.0, 390.0],
                         "exit_date": pd.to_datetime(["2024-01-02", "2024-01-03"])})
    daily = pd.DataFrame({"date": pd.to_datetime(["2024-01-02", "2024-01-03"]), "pnl": [-5.0, -5.0],
                          "pnl_before_costs": [-2.0, -3.0], "cost": [3.0, 2.0]})   # before costs -5 (<= 0), costs 5
    c = sc.compute_scorecard(lots, daily, 1)
    assert c["no_gross_edge"] is True
    assert math.isnan(c["cost_share_of_gross_edge"])
    assert c["g_cost_share"] is False and c["deployable"] is False
    assert "g_cost_share" in c["failed_gates"]
    # exactly zero before costs is also "no gross edge"
    daily0 = daily.assign(pnl_before_costs=[1.0, -1.0])
    assert sc.compute_scorecard(lots, daily0, 1)["no_gross_edge"] is True


def test_no_losses_and_no_wins():
    win = pd.DataFrame({"pnl": [10.0, 20.0], "notional": [1000.0, 1000.0], "hold": [390.0, 390.0]})
    c = sc.compute_scorecard(win, None, 1)
    assert c["profit_factor"] == math.inf and c["g_profit_factor"] is True       # no losses -> infinite PF passes
    assert c["breakeven_win_rate"] == 0.0 and c["payoff_ratio"] == math.inf
    lose = pd.DataFrame({"pnl": [-10.0], "notional": [1000.0], "hold": [390.0]})
    c = sc.compute_scorecard(lose, None, 1)
    assert c["profit_factor"] == 0.0 and c["payoff_ratio"] == 0.0 and c["breakeven_win_rate"] == 1.0
    assert c["win_rate"] == 0.0
    empty = sc.compute_scorecard(pd.DataFrame({"pnl": [], "notional": [], "hold": []}), None, 1)
    assert empty["n_trades"] == 0 and empty["deployable"] is False


# ---- drawdown -----------------------------------------------------------------------------------------------------
def test_drawdown_recovered_and_unrecovered():
    # daily pnl 10, -5, -5, 3, 12, -20, 4 from 2024-01-01 -> cumulative 10, 5, 0, 3, 15, -5, -1
    # drawdown 1: peak 10 on 01-01 -> low 0 (depth -10) -> back at >= 10 on 01-05  => 4 days
    # drawdown 2: peak 15 on 01-05 -> low -5 (depth -20) -> never back by 01-07    => open, 2 days
    d = pd.date_range("2024-01-01", periods=7)
    s = sc.drawdown_stats(d, [10, -5, -5, 3, 12, -20, 4])
    assert s["max_dd_usd"] == pytest.approx(-20.0)
    assert s["max_dd_duration_days"] == 2 and s["max_dd_unrecovered"] is True
    assert s["longest_underwater_days"] == 4 and s["underwater_unrecovered"] is False


def test_drawdown_recovered():
    d = pd.date_range("2024-01-01", periods=3)
    s = sc.drawdown_stats(d, [10, -5, 10])                    # cumulative 10, 5, 15 -> peak 01-01, back above on 01-03
    assert s["max_dd_usd"] == pytest.approx(-5.0)
    assert s["max_dd_duration_days"] == 2 and s["max_dd_unrecovered"] is False
    assert s["longest_underwater_days"] == 2


def test_drawdown_starts_from_zero():
    d = pd.date_range("2024-01-01", periods=3)
    s = sc.drawdown_stats(d, [-4, -1, 2])                     # cumulative -4, -5, -3 : never above the start value 0
    assert s["max_dd_usd"] == pytest.approx(-5.0)
    assert s["max_dd_unrecovered"] is True
    assert s["max_dd_duration_days"] == 3                      # from 2023-12-31 (the zero point) to 2024-01-03
    flat = sc.drawdown_stats(d, [1, 1, 1])
    assert flat["max_dd_usd"] == 0.0 and flat["longest_underwater_days"] == 0


def test_long_drawdown_flag():
    d = pd.date_range("2024-01-01", periods=400)
    pnl = np.zeros(400)
    pnl[0] = 100.0
    pnl[1] = -50.0                                            # under water from 2024-01-01 to the end: 399 days
    lots = pd.DataFrame({"pnl": [10.0], "notional": [1000.0], "hold": [390.0], "exit_date": pd.to_datetime(["2024-01-02"])})
    daily = pd.DataFrame({"date": d, "pnl": pnl, "pnl_before_costs": pnl, "cost": 0.0})
    c = sc.compute_scorecard(lots, daily, 1)
    assert c["longest_underwater_days"] == 399 and c["flag_dd_duration"] is True


# ---- gate boundaries (inclusive) ----------------------------------------------------------------------------------
def _gate_card(**kw):
    base = dict(expectancy_usd=1.0, expectancy_bps=1.0, profit_factor=2.0, cost_share_of_gross_edge=0.1, no_gross_edge=False,
                hold_p90_over_intended=1.0, skew_lot_pnl=0.0, max_dd_duration_days=0, longest_underwater_days=0)
    base.update(kw)
    return sc.gates(base)


def test_gate_boundaries():
    assert _gate_card(profit_factor=1.2)["g_profit_factor"] is True
    assert _gate_card(profit_factor=1.1999)["g_profit_factor"] is False
    assert _gate_card(cost_share_of_gross_edge=0.5)["g_cost_share"] is True
    assert _gate_card(cost_share_of_gross_edge=0.5001)["g_cost_share"] is False
    assert _gate_card(hold_p90_over_intended=3.0)["g_hold"] is True
    assert _gate_card(hold_p90_over_intended=3.0001)["g_hold"] is False
    assert _gate_card(expectancy_usd=0.0, expectancy_bps=0.0)["g_expectancy"] is False
    assert _gate_card(expectancy_usd=1e-9, expectancy_bps=1e-9)["g_expectancy"] is True
    assert _gate_card(skew_lot_pnl=-1.0)["flag_skew"] is False and _gate_card(skew_lot_pnl=-1.01)["flag_skew"] is True
    assert _gate_card(max_dd_duration_days=365)["flag_dd_duration"] is False
    assert _gate_card(max_dd_duration_days=366)["flag_dd_duration"] is True
    assert _gate_card(no_gross_edge=True, cost_share_of_gross_edge=float("nan"))["g_cost_share"] is False
    assert _gate_card(profit_factor=math.inf)["g_profit_factor"] is True
    assert _gate_card(profit_factor=float("nan"))["g_profit_factor"] is False
    assert _gate_card()["deployable"] is True
    assert _gate_card(profit_factor=1.0)["deployable"] is False


def test_boundaries_end_to_end():
    """The same boundaries reached through compute_scorecard (exactly 1.2 / 50% / 3x)."""
    # PF: wins 60, loss 50 -> exactly 1.2.  Hold: every lot 3 sessions, intended 1 -> p90/intended exactly 3.
    lots = pd.DataFrame({"pnl": [60.0, -50.0], "notional": [10000.0, 10000.0], "hold": [1170.0, 1170.0],
                         "exit_date": pd.to_datetime(["2024-01-02", "2024-01-03"])})
    # before costs 110 -> wait: net sum 10 + costs 10 = before 20 -> cost share 10/20 = exactly 0.5
    daily = pd.DataFrame({"date": pd.to_datetime(["2024-01-02", "2024-01-03"]), "pnl": [60.0, -50.0],
                          "pnl_before_costs": [65.0, -45.0], "cost": [5.0, 5.0]})
    c = sc.compute_scorecard(lots, daily, 1)
    assert c["profit_factor"] == pytest.approx(1.2)
    assert c["cost_share_of_gross_edge"] == pytest.approx(0.5)
    assert c["hold_p90_over_intended"] == pytest.approx(3.0)
    assert c["g_profit_factor"] and c["g_cost_share"] and c["g_hold"] and c["g_expectancy"] and c["deployable"]
    c2 = sc.compute_scorecard(lots, daily.assign(cost=[5.5, 5.5], pnl_before_costs=[65.5, -44.5]), 1)   # share 11/21 > 0.5
    assert c2["g_cost_share"] is False
    c3 = sc.compute_scorecard(lots, daily, 0.99)                                                        # ratio 3.03 > 3
    assert c3["g_hold"] is False


# ---- comparison rule ----------------------------------------------------------------------------------------------
def _row(label, bps, se, cap, pf=2.0, p90=3.0, dep=True, fails=()):
    r = dict(label=label, expectancy_bps=bps, expectancy_bps_se=se, expectancy_bps_se_nw=se, mean_gross_exposure_usd=cap, profit_factor=pf,
             hold_p90_sessions=p90, deployable=dep)
    for g in sc.GATE_NAMES:
        r[g] = g not in fails
    return r


def test_pick_setting_rule():
    rows = [_row("A", 10, 2, 100), _row("B", 9, 2, 200), _row("C", 7, 2, 900), _row("D", 50, 1, 5000, dep=False, fails=("g_cost_share",))]
    p = sc.pick_setting(rows)
    assert p["deployable"] is True and p["n_pass"] == 3
    assert p["pick"]["label"] == "B"                       # B is within one SE (10 - 2 = 8) of the best and has more exposure than A; C is outside; D fails
    assert p["within_one_se"] == ["B", "A"]
    # tie on exposure -> higher profit factor, then shorter p90
    rows2 = [_row("A", 10, 2, 100, pf=1.5), _row("B", 9, 2, 100, pf=1.9), _row("C", 9.5, 2, 100, pf=1.9, p90=2.0)]
    assert sc.pick_setting(rows2)["pick"]["label"] == "C"
    # nothing passes: rule applied to all, labelled NOT DEPLOYABLE, most-failed gate named
    rows3 = [_row("A", 10, 2, 100, dep=False, fails=("g_cost_share", "g_hold")), _row("B", 9, 2, 300, dep=False, fails=("g_cost_share",))]
    p3 = sc.pick_setting(rows3)
    assert p3["deployable"] is False and p3["most_failed_gate"] == "g_cost_share"
    assert p3["pick"]["label"] == "B" and p3["note"].startswith("NOT DEPLOYABLE")


# ---- the engine glue ----------------------------------------------------------------------------------------------
def test_fifo_matches_backtest_lot_stats():
    bt = pytest.importorskip("src.mft.backtest")
    rng = np.random.default_rng(7)
    fills = []
    for fi in range(0, 600, 3):
        for j in rng.choice(4, size=int(rng.integers(0, 3)), replace=False):
            nsh = float(rng.choice([-1, 1]) * rng.integers(1, 40))
            px = float(50 + rng.normal(0, 3))
            fills.append((fi, int(j), nsh, px, abs(nsh) * 0.01, 0))
    a = bt.lot_stats(fills)
    b = sc.fifo_lots_with_dates(fills)
    assert len(a["pnl"]) == len(b["pnl"]) > 10
    for k in ("pnl", "notional", "hold"):
        assert np.allclose(a[k], b[k])


def test_lots_from_fills_hand_case():
    class Mkt:                                              # two sessions of 390 minutes
        sess_offs = np.array([0, 390])
        sess_dates = pd.DatetimeIndex(["2024-03-04", "2024-03-05"])
    # buy 10 @ 100 in minute 10 (session 1, cost 1); sell 10 @ 103 in minute 400 (session 2, cost 1)
    fills = [(10, 0, 10.0, 100.0, 1.0, 0), (400, 0, -10.0, 103.0, 1.0, 0)]
    L = sc.lots_from_fills(fills, Mkt())
    # pnl = 10 x 3 - 10 x (1/10) - 10 x (1/10) = 28; notional = 1000; hold = 390 minutes
    assert len(L) == 1
    assert L["pnl"][0] == pytest.approx(28.0) and L["notional"][0] == pytest.approx(1000.0) and L["hold"][0] == 390
    assert L["exit_date"][0] == pd.Timestamp("2024-03-05") and L["entry_date"][0] == pd.Timestamp("2024-03-04")
    c = sc.compute_scorecard(L, None, 1)
    assert c["expectancy_bps"] == pytest.approx(280.0) and c["hold_median_sessions"] == pytest.approx(1.0)
