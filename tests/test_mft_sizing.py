"""Tests for sandbox/mft/sizing (the D59 %ADV sizing search).  Synthetic data except one short real-engine check.
Run from the project root:  python -m pytest -q tests/test_mft_sizing.py"""
import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SIZING = ROOT / "sandbox" / "mft" / "sizing"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SIZING))

import src  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import sizing_core as sc  # noqa: E402
import sizing_rules as sr  # noqa: E402
from src.bot import inventory as inv  # noqa: E402
from src.mft import backtest as bt  # noqa: E402
from src.mft import scorecard as card_mod  # noqa: E402


def _load_search():
    spec = importlib.util.spec_from_file_location("sizing_search", SIZING / "search.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sizing_search"] = mod
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------------
# 1. ADV is point in time
# ------------------------------------------------------------------------------------------------
def _usd(n=120, seed=0):
    rng = np.random.default_rng(seed)
    return pd.Series(rng.uniform(1e6, 5e6, n), index=pd.bdate_range("2019-01-02", periods=n), name="X")


def test_adv_is_mean_of_the_prior_sessions_only():
    u = _usd()
    a5 = sc.adv_from_daily(u, 5)
    assert a5.iloc[10] == pytest.approx(u.iloc[5:10].mean())          # sessions 5..9, NOT session 10 itself
    a20 = sc.adv_from_daily(u, 20)
    assert a20.iloc[40] == pytest.approx(u.iloc[20:40].mean())
    assert a5.iloc[:5].isna().all()                                    # fewer than 5 prior sessions -> unknown
    # short history: W=60 early on uses what exists (>= 5 sessions)
    a60 = sc.adv_from_daily(u, 60)
    assert a60.iloc[6] == pytest.approx(u.iloc[0:6].mean())
    mix = sc.adv_from_daily(u, "mix")
    assert mix.iloc[70] == pytest.approx(min(a5.iloc[70], a60.iloc[70]))


@pytest.mark.parametrize("W", [5, 20, 60, "mix"])
def test_changing_a_future_day_never_changes_an_earlier_adv(W):
    u = _usd()
    base = sc.adv_from_daily(u, W)
    t = 80
    u2 = u.copy()
    u2.iloc[t:] = u2.iloc[t:] * 37.0 + 1e9                             # wild change from day t on
    new = sc.adv_from_daily(u2, W)
    pd.testing.assert_series_equal(base.iloc[:t + 1], new.iloc[:t + 1])   # day t itself still sees only days < t
    assert not np.allclose(base.iloc[t + 1:], new.iloc[t + 1:])        # and later days do change (the test has teeth)


# ------------------------------------------------------------------------------------------------
# 2. z scaling gives exactly b x ADV_W; caps bind at tier x ADV_W
# ------------------------------------------------------------------------------------------------
def _events():
    ev = pd.DataFrame({
        "source": ["A", "A", "weekly"], "stock": ["MGM", "WYNN", "MGM"],
        "info_ts": pd.to_datetime(["2024-03-04 20:00", "2024-03-05 20:00", "2024-03-06 15:00"], utc=True),
        "direction": [1.0, -1.0, 1.0], "strength": [1.0, 2.0, 0.5]})
    return inv.prepare_events(ev)


def _factors(n_sess, b, adv):
    return b * adv / sc.BASE_REF


def test_scaled_signal_equals_z_times_b_times_adv_at_the_right_day():
    prep = _events()
    adv = np.array([[2e7, 3e7, 1e7, 5e6], [4e7, 6e7, 2e7, 1e7]])     # session 0 and session 1
    b = 0.0025
    events = sc.ScaledEvents(prep, _factors(2, b, adv))
    ts = pd.Timestamp("2024-03-07 11:00", tz="America/New_York")
    p = {"tier": 1e6, "gross_cap_usd": 1e15, "neutral_tol": 1.0, "base_usd": sc.BASE_REF}     # nothing binds
    z = inv.decayed_signal(prep, ts, p)
    z_mgm = z[("A", "MGM")] + z[("weekly", "MGM")]
    z_wynn = z[("A", "WYNN")]
    vol = {s: 1e9 for s in sc.STOCKS}
    for sess in (0, 1):
        events.set_session(sess)
        _s, _o, log = inv.step({"current": {}}, {"events": events, "now_ts": ts, "hour_usd_volume_5d": vol,
                                                 "hour_usd_volume_now": vol}, p)
        assert log["net"]["MGM"] == pytest.approx(z_mgm * b * adv[sess, 0], rel=1e-12)
        assert log["net"]["WYNN"] == pytest.approx(z_wynn * b * adv[sess, 1], rel=1e-12)
    # at z = 1 exactly one unit of signal is b x ADV_W: one event of strength 1, direction +1, aged 0 sessions
    one = inv.prepare_events(pd.DataFrame({"source": ["A"], "stock": ["MGM"], "info_ts": pd.to_datetime(["2024-03-07 15:00"], utc=True),
                                           "direction": [1.0], "strength": [1.0]}))
    ev1 = sc.ScaledEvents(one, _factors(2, b, adv))
    ev1.set_session(1)
    now = pd.Timestamp("2024-03-07 10:00", tz="America/New_York") + pd.Timedelta(seconds=1)   # 15:00 UTC = 10:00 ET
    zz = inv.decayed_signal(one, now, p)[("A", "MGM")]
    assert zz == pytest.approx(1.0, abs=1e-4)      # one second of age: decay 0.99999
    _s, _o, log = inv.step({"current": {}}, {"events": ev1, "now_ts": now, "hour_usd_volume_5d": vol, "hour_usd_volume_now": vol}, p)
    assert log["net"]["MGM"] == pytest.approx(zz * b * adv[1, 0], rel=1e-12)


def test_nan_adv_means_no_position_and_groups_need_a_session():
    prep = _events()
    adv = np.array([[np.nan, 3e7, 1e7, 5e6]])
    events = sc.ScaledEvents(prep, 0.001 * adv / sc.BASE_REF)
    with pytest.raises(RuntimeError):
        _ = events.groups
    events.set_session(0)
    ts = pd.Timestamp("2024-03-07 11:00", tz="America/New_York")
    z = inv.decayed_signal(events, ts, {})
    assert z[("A", "MGM")] == 0.0 and z[("A", "WYNN")] != 0.0


def _fake_market(adv_sessions, dates):
    """A bt.Market without data: just the fields SizedMarket.view needs."""
    m = object.__new__(bt.Market)
    m.sess_dates = pd.DatetimeIndex(dates)
    m.step_sess = np.array([0, 0, 1, 1, 1], dtype=np.int64)
    m.n_steps = 5
    m.vol_now = np.full((5, 4), 2e6)
    m.vol_avg = np.full((5, 4), 123.0)
    m.step_ts_list = [pd.Timestamp("2024-03-04 10:00", tz="America/New_York") + pd.Timedelta(minutes=30 * k) for k in range(5)]
    return m


def test_limits_bind_at_tier_times_adv_and_orders_at_part_cap():
    adv = np.array([[2e7, 3e7, 1e7, 5e6], [4e7, 6e7, 2e7, 1e7]])
    mkt = _fake_market(adv, ["2024-03-04", "2024-03-05"])
    prep = _events()
    events = sc.ScaledEvents(prep, np.full((2, 4), 1e3))              # huge desired positions: the caps must decide
    view = sc.SizedMarket.view(mkt, adv[mkt.step_sess], events)
    tier, part = 0.05, 0.025
    p = {"tier": tier, "part_cap": part, "gross_cap_usd": sc.BIG_GROSS, "neutral_tol": 1.0, "base_usd": sc.BASE_REF}
    assert isinstance(view, bt.Market) and view.vol_now is mkt.vol_now   # a view: arrays shared, vol_now untouched
    for k in range(5):
        ts = view.step_ts_list[k]                                    # reading the item sets the session
        vol_limit = {s: float(view.vol_avg[k, j]) for j, s in enumerate(sc.STOCKS)}
        vol_now = {s: float(view.vol_now[k, j]) for j, s in enumerate(sc.STOCKS)}
        _s, orders, log = inv.step({"current": {}}, {"events": events, "now_ts": ts.tz_convert("UTC") + pd.Timedelta(days=3),
                                                     "hour_usd_volume_5d": vol_limit, "hour_usd_volume_now": vol_now}, p)
        sess = int(mkt.step_sess[k])
        for j, s in enumerate(sc.STOCKS):
            assert log["limits"][s] == pytest.approx(tier * adv[sess, j], rel=1e-12)      # tier x ADV_W, not tier x hour x 6.5
        for s in ("MGM", "WYNN"):
            assert abs(log["targets"][s]) == pytest.approx(log["limits"][s], rel=1e-12)    # capped by the stock's limit
        for o in orders:
            assert abs(o["usd"]) <= part * view.vol_now[k, sc.STOCKS.index(o["stock"])] * (1 + 1e-12)
    # the clock follows the step: the second session's factor was used from step 2 on
    assert events._session == 1


def test_real_week_scaling_and_caps_on_the_engine():
    """The hook on the real engine: net target = (sum of decayed z) x b x ADV_W of the decision day, limit = tier x ADV_W."""
    b, tier, part = 0.002, 0.05, 0.05
    try:
        base = bt.Market("2024-03-04", "2024-03-15")
        prepared = bt.load_prepared("hedged")
    except Exception as e:  # the study data is not on this machine
        pytest.skip(f"engine data unavailable: {e}")
    adv = sc.adv_per_session(base, "20")
    events = sc.ScaledEvents(prepared, b * adv / sc.BASE_REF)
    mkt = sc.SizedMarket.view(base, adv[base.step_sess], events)
    p = {"tier": tier, "part_cap": part, "gross_cap_usd": sc.BIG_GROSS, "base_usd": sc.BASE_REF, "k_stop": 2.0, "theta": 0.0}
    res = bt.run(mkt, events, p, "hedged", use_kill=False, use_stops=False, limit_volume="avg")
    d = res["diag"]
    act = np.where(d["active"])[0]
    assert len(act) > 50 and np.nanmax(np.abs(d["net"][act])) > 0
    pp = inv.with_defaults(p)
    for k in act[::37]:
        ts = base.step_ts_list[k]
        z = inv.decayed_signal(prepared, ts, pp)
        i = int(base.step_sess[k])
        for j, s in enumerate(sc.STOCKS):
            z_s = sum(v for (src_, stk), v in z.items() if stk == s)
            assert d["net"][k, j] == pytest.approx(z_s * b * adv[i, j], rel=1e-9, abs=1e-6)
            assert d["limit"][k, j] == pytest.approx(tier * adv[i, j], rel=1e-9)
    assert (np.abs(d["target"][act]) <= d["limit"][act] * (1 + 1e-9) + 1e-6).all()
    mp = sc.scalars_of(mkt, res, bt.account(mkt, res), 0.0)["max_part"]
    assert mp <= part * 1.15            # participation measured at the fill price vs the mark used for the order size


# ------------------------------------------------------------------------------------------------
# 3. D60: lots, expectancy bps with the day-clustered SE, scorecard, gates, the comparison rule
# ------------------------------------------------------------------------------------------------
import sizing_select as ss  # noqa: E402


def test_lots_detail_equals_backtest_lot_stats_and_adds_dates():
    rng = np.random.default_rng(3)
    sess_dates = pd.bdate_range("2024-03-04", periods=6)
    offs = np.arange(6) * 390
    fills = []
    for k in range(400):                                   # random buys and sells in 4 stocks (partial closes, flips)
        fi = int(rng.integers(0, 6 * 390))
        j = int(rng.integers(0, 4))
        nsh = float(rng.choice([-1, 1]) * rng.uniform(10, 300))
        px = float(rng.uniform(20, 40))
        fills.append((fi, j, nsh, px, abs(nsh) * px * 5e-4, k))
    ref = bt.lot_stats(fills)
    det = sc.lots_detail(fills, offs, sess_dates)
    assert len(det) == len(ref["pnl"]) > 50
    np.testing.assert_allclose(det["pnl"], ref["pnl"], rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(det["notional"], ref["notional"], rtol=1e-12)
    np.testing.assert_allclose(det["hold"], ref["hold"])             # minutes of trading time, the scorecard's unit
    assert (det["exit_date"] >= det["entry_date"]).all()
    assert (det["gross_pnl"] - det["pnl"] >= -1e-9).all()               # costs are positive: gross lot P&L >= net
    # a hand round trip: buy 100 at 10 in session 0, sell 100 at 11 in session 2, costs 1 + 2
    one = sc.lots_detail([(5, 0, 100.0, 10.0, 1.0, 0), (2 * 390 + 7, 0, -100.0, 11.0, 2.0, 1)], offs, sess_dates)
    assert len(one) == 1
    assert one["gross_pnl"].iloc[0] == pytest.approx(100.0) and one["pnl"].iloc[0] == pytest.approx(97.0) and one["notional"].iloc[0] == pytest.approx(1000.0)
    assert one["entry_date"].iloc[0] == sess_dates[0] and one["exit_date"].iloc[0] == sess_dates[2]
    assert one["hold"].iloc[0] == pytest.approx(2 * 390 + 2)


def _hand_lots():
    # day d1: lots (pnl 30, notional 1000) and (pnl 30, notional 3000); day d2: (pnl -40, notional 4000)
    return pd.DataFrame({"pnl": [30.0, 30.0, -40.0], "notional": [1000.0, 3000.0, 4000.0], "hold": [390.0, 780.0, 1170.0],
                         "exit_date": pd.to_datetime(["2020-01-02", "2020-01-02", "2020-01-03"]),
                         "entry_date": pd.to_datetime(["2019-12-30", "2019-12-31", "2019-12-31"])})


def _hand_daily():
    return pd.DataFrame({"date": pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"]), "pnl": [10.0, -5.0, 20.0],
                         "pnl_before_costs": [12.0, -3.0, 22.0], "cost": [2.0, 2.0, 2.0], "gross": [100.0, 200.0, 300.0]})


def test_scorecard_feeds_expectancy_bps_with_the_day_clustered_se():
    c = ss.scorecard_for(_hand_lots(), _hand_daily(), 20.0)
    assert c["expectancy_bps"] == pytest.approx(20.0 / 8000.0 * 1e4)                   # sum pnl 20 / sum notional 8000 = 25 bp
    d1, d2 = 60.0 / 4000.0 * 1e4, -40.0 / 4000.0 * 1e4                                   # day 1: 150 bp, day 2: -100 bp
    assert c["expectancy_bps_se"] == pytest.approx(np.std([d1, d2], ddof=1) / math.sqrt(2))   # clustered by exit DAY, not lot by lot
    assert c["profit_factor"] == pytest.approx(60.0 / 40.0) and c["n_trades"] == 3
    assert c["hold_median_sessions"] == pytest.approx(2.0)                                # hold is minutes / 390
    assert c["mean_gross_exposure_usd"] == pytest.approx(200.0)
    assert c["cost_share_of_gross_edge"] == pytest.approx(6.0 / 31.0)
    assert c["g_hold"] and c["g_cost_share"] and c["g_expectancy"] and c["g_profit_factor"] and c["deployable"]
    c2 = ss.scorecard_for(_hand_lots(), _hand_daily(), 0.5)                              # tiny intended horizon: p90 hold 2.8 > 3 x 0.5
    assert not c2["g_hold"]
    # duplicating every lot on the same exit days leaves the SE and the expectancy unchanged
    dup = pd.concat([_hand_lots()] * 2, ignore_index=True)
    c3 = ss.scorecard_for(dup, _hand_daily(), 20.0)
    assert c3["expectancy_bps_se"] == pytest.approx(c["expectancy_bps_se"]) and c3["expectancy_bps"] == pytest.approx(c["expectancy_bps"])


def test_select_on_a_hand_pool_uses_gates_expectancy_se_and_capacity():
    # four configs; config i has lots exiting on 20 distinct days with a daily bps pattern we control; mean gross differs
    days = pd.bdate_range("2020-01-02", periods=20)
    cfgs, dailies, lots = [], [], []
    spec = [  # (mean bp, spread bp, mean gross, cost per day)
        (30.0, 40.0, 1e5, 1.0),       # best expectancy, small
        (28.0, 40.0, 4e5, 1.0),       # within one SE of the best, 4x the capacity -> the pick
        (5.0, 40.0, 9e5, 1.0),        # far below the best
        (60.0, 40.0, 9e6, 1e9),       # highest expectancy but costs eat the gross edge -> fails the cost-share gate
    ]
    rng = np.random.default_rng(0)
    for m, (mu, sd, gross, cost) in enumerate(spec):
        cfgs.append(_cfg(b=0.001 * (m + 1)))
        bps = mu + sd * np.tile([-1.0, 1.0], 10)                                        # exactly mean mu on every pair
        notional = np.full(20, 1e5)
        lots.append(pd.DataFrame({"pnl": notional * bps / 1e4, "gross_pnl": notional * bps / 1e4, "notional": notional, "hold": np.full(20, 390.0),
                                  "entry_date": days - pd.Timedelta(days=1), "exit_date": days}))
        dailies.append(pd.DataFrame({"date": days, "pnl": rng.normal(10, 5, 20), "pnl_before_costs": np.full(20, 20.0),
                                     "cost": np.full(20, cost), "gross": np.full(20, gross)}))
    pool = ss.Pool(cfgs, dailies, lots)
    sel = ss.select(pool, [2020])
    rows = sel["rows"]
    assert rows["gate_cost_share"].tolist() == [True, True, True, False] and rows["gate_profit_factor"].all()
    se = rows.loc[0, "se_bps"]
    assert se == pytest.approx(np.std(30.0 + 40.0 * np.tile([-1.0, 1.0], 10), ddof=1) / math.sqrt(20))      # 20 exit days, one lot each
    assert sel["deployable"] and sel["best"] == 0 and sorted(sel["candidates"]) == [0, 1]       # config 2 is > 1 SE below, config 3 fails a gate
    assert sel["pool_pick"] == 1                                                            # larger gross exposure inside the 1-SE band
    # the same table through the scorecard module's own comparison rule gives the same pick
    cards = []
    for i in range(len(pool)):
        d = dict(pool.row(i, [2020])["_card"])
        d["label"] = str(i)
        cards.append(d)
    ref = card_mod.pick_setting(cards)
    assert ref["deployable"] and ref["pick"]["label"] == "1"


def _rows(**cols):
    """Hand table for select_d60: each kwarg is a list (one entry per config); gates default to passing."""
    n = len(next(iter(cols.values())))
    base = {"gate_expectancy": [True] * n, "gate_profit_factor": [True] * n, "gate_cost_share": [True] * n, "gate_p90_hold": [True] * n,
            "se_bps": [1.0] * n, "mean_gross": [1.0] * n, "profit_factor": [1.5] * n, "p90_hold": [10.0] * n}
    base.update(cols)
    return pd.DataFrame(base)


def test_comparison_rule_gates_come_first_then_expectancy_then_capacity():
    # config 3 has the best expectancy but fails a gate -> never considered while others pass
    r = _rows(exp_bps=[5.0, 8.0, 9.0, 20.0], mean_gross=[100.0, 50.0, 10.0, 999.0], gate_p90_hold=[True, True, True, False])
    out = sr.select_d60(r)
    assert out["deployable"] and out["label"] == "DEPLOYABLE" and out["best"] == 2 and out["n_pass"] == 3
    # best = 9 (SE 1): within one SE means exp >= 8 -> configs 1, 2; the larger gross of the two is config 1 (50 > 10)
    assert sorted(out["candidates"]) == [1, 2] and out["pick"] == 1
    # exactly one SE away is inside (>=), a hair further is outside
    assert sr.select_d60(_rows(exp_bps=[8.0, 9.0], mean_gross=[500.0, 10.0]))["pick"] == 0
    assert sr.select_d60(_rows(exp_bps=[7.99, 9.0], mean_gross=[500.0, 10.0]))["pick"] == 1
    # the SE that counts is the SE of the BEST config
    assert sr.select_d60(_rows(exp_bps=[5.0, 9.0], mean_gross=[500.0, 10.0], se_bps=[50.0, 1.0]))["pick"] == 1
    assert sr.select_d60(_rows(exp_bps=[5.0, 9.0], mean_gross=[500.0, 10.0], se_bps=[1.0, 5.0]))["pick"] == 0


def test_comparison_rule_tiebreaks_profit_factor_then_p90_hold():
    r = _rows(exp_bps=[9.0, 9.0, 9.0], mean_gross=[100.0, 100.0, 100.0], profit_factor=[1.3, 1.9, 1.9], p90_hold=[5.0, 12.0, 8.0])
    assert sr.select_d60(r)["pick"] == 2                     # equal capacity -> higher PF (1 and 2) -> shorter p90 hold (2)
    r2 = _rows(exp_bps=[9.0, 9.0], mean_gross=[100.0, 100.0], profit_factor=[1.9, 1.3], p90_hold=[50.0, 5.0])
    assert sr.select_d60(r2)["pick"] == 0                    # PF outranks hold time
    r3 = _rows(exp_bps=[9.0, 9.0], mean_gross=[100.0, 101.0], profit_factor=[1.9, 1.3], p90_hold=[5.0, 50.0])
    assert sr.select_d60(r3)["pick"] == 1                    # capacity outranks PF
    r4 = _rows(exp_bps=[9.0, 9.0, 9.0], mean_gross=[1.0, 1.0, 1.0], profit_factor=[np.nan, np.inf, 2.0])
    assert sr.select_d60(r4)["pick"] == 1                    # NaN PF does not crash; an infinite PF is the best PF


def test_not_deployable_fallback_labels_the_most_failed_gate():
    r = _rows(exp_bps=[-3.0, -1.0, -2.0], mean_gross=[300.0, 100.0, 900.0], gate_expectancy=[False] * 3,
              gate_profit_factor=[False, False, True], gate_cost_share=[False] * 3, gate_p90_hold=[True] * 3)
    out = sr.select_d60(r)
    assert not out["deployable"] and out["n_pass"] == 0
    assert out["fails"] == {"expectancy": 3, "profit_factor": 2, "cost_share": 3, "p90_hold": 0}
    assert out["worst_gate"] == "expectancy"                 # 3 fails, tie with cost_share -> the first in gate order
    assert "NOT DEPLOYABLE" in out["label"] and "expectancy" in out["label"]
    # (ii)-(iii) on ALL configs: best = -1 (config 1); within one SE (-2.0 and up): configs 1 and 2; larger gross = config 2
    assert out["best"] == 1 and out["pick"] == 2
    assert sr.select_d60(_rows(exp_bps=[np.nan, np.nan]))["pick"] is None      # nothing finite -> no pick


def test_exit_alternation_prefers_fewer_tools_only_on_ties():
    # D60: 'preferring fewer tools ON TIES' -- capacity decides first, the tool count only breaks a tie on gross, PF and p90 hold
    r = _rows(exp_bps=[9.0, 9.4, 9.2], mean_gross=[10.0, 99.0, 50.0], tools=[1, 3, 0])
    assert sr.select_d60(r, prefer_fewer_tools=True)["pick"] == 1      # all within 1 SE of 9.4 -> largest gross, tools do NOT outrank capacity
    assert sr.select_d60(r)["pick"] == 1                               # identical to the sizing rule when there is no tie
    rt = _rows(exp_bps=[9.0, 9.4, 9.2], mean_gross=[50.0, 50.0, 50.0], tools=[2, 3, 1])
    assert sr.select_d60(rt, prefer_fewer_tools=True)["pick"] == 2     # tie on gross, PF and p90 hold -> fewest tools
    assert sr.select_d60(rt)["pick"] == 0                              # without the flag the lower row number wins the tie
    r2 = _rows(exp_bps=[2.0, 9.4, 9.2], mean_gross=[10.0, 99.0, 50.0], tools=[0, 3, 1])
    assert sr.select_d60(r2, prefer_fewer_tools=True)["pick"] == 1     # config 0 is outside one SE even with 0 tools


def test_sharpe_and_se_formulas():
    sr_a, n = 1.0, 504
    assert sr.se_sharpe(sr_a, n) == pytest.approx(math.sqrt((1 + (1 / math.sqrt(252)) ** 2 / 2) / n) * math.sqrt(252))
    x = np.random.default_rng(0).normal(0.1, 1, 300)
    assert sr.sharpe(x) == pytest.approx(x.mean() / x.std(ddof=1) * math.sqrt(252))


# ------------------------------------------------------------------------------------------------
# 3b. walk-forward on a synthetic pool: year Y is picked on years < Y only
# ------------------------------------------------------------------------------------------------
def _cfg(b=0.001, W="5", tier=0.05, part=0.05, **kw):
    return sc.make_config("adv", b=b, W=W, tier=tier, part_cap=part, **kw)


def _synthetic_pool(seed=0, n_cfg=5):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-05-01", "2024-12-31")
    cfgs, dailies, lots = [], [], []
    for m in range(n_cfg):
        cfgs.append(_cfg(b=0.001 * (m + 1)))
        dailies.append(pd.DataFrame({"date": dates, "pnl": rng.normal(50.0 * (m + 1), 1000.0, len(dates)),
                                     "pnl_before_costs": rng.normal(80.0 * (m + 1), 1000.0, len(dates)),
                                     "cost": np.full(len(dates), 30.0), "gross": np.full(len(dates), 1e5 * (m + 1))}))
        n = 3000
        ex = dates[rng.integers(0, len(dates), n)]
        notional = rng.uniform(5e3, 5e4, n)
        bps = rng.normal(40.0 - 12.0 * m, 150.0, n)              # bigger configs have lower per-lot bps (impact)
        pnl = notional * bps / 1e4
        lots.append(pd.DataFrame({"pnl": pnl, "gross_pnl": pnl + notional * 5e-4, "notional": notional, "hold": np.full(n, 600.0),
                                  "entry_date": ex - pd.Timedelta(days=2), "exit_date": ex,
                                  "stock": rng.integers(0, 4, n)}).sort_values("exit_date").reset_index(drop=True))
    return ss.Pool(cfgs, dailies, lots, horizons=[20.0] * n_cfg)


def test_walk_forward_never_uses_year_ge_Y():
    pool = _synthetic_pool()
    years = np.asarray(pool.dates.year)
    tests = [2021, 2022, 2023, 2024]
    out = ss.walk_forward_d60(pool, tests)
    assert out["folds"]["test_year"].tolist() == tests
    for Y in tests:
        pool2 = _synthetic_pool()
        rng = np.random.default_rng(5)
        for i in range(len(pool2)):                            # destroy every day and every lot that EXITS in year >= Y
            d, l_ = pool2.daily[i], pool2.lots[i]
            m = (years >= Y)
            d.loc[m, "pnl"] = rng.normal(-500.0, 3000.0, m.sum())
            d.loc[m, "gross"] = rng.uniform(1e3, 1e7, m.sum())
            ml = (l_["exit_date"].dt.year >= Y).to_numpy()
            l_.loc[ml, "pnl"] = rng.normal(-900.0, 2000.0, ml.sum())
            l_.loc[ml, "notional"] = rng.uniform(1e3, 1e6, ml.sum())
        out2 = ss.walk_forward_d60(pool2, [Y])
        a, b = out["folds"][out["folds"]["test_year"] == Y].iloc[0], out2["folds"].iloc[0]
        assert a["pick_hash"] == b["pick_hash"]
        for k in ("train_exp_bps", "train_se_bps", "train_mean_gross", "train_profit_factor", "n_pass_gates"):
            assert a[k] == b[k], k
    # the OOS slice of year Y is exactly the pick's own year-Y days and lots
    for Y in tests:
        row = out["folds"][out["folds"]["test_year"] == Y].iloc[0]
        i = pool.hashes.index(row["pick_hash"])
        np.testing.assert_allclose(out["oos_daily"][out["oos_daily"]["date"].dt.year == Y]["pnl"].to_numpy(), pool.daily[i][years == Y]["pnl"].to_numpy())
        want = pool.lots[i][pool.lots[i]["exit_date"].dt.year == Y]
        got = out["oos_lots"][out["oos_lots"]["exit_date"].dt.year == Y]
        assert len(got) == len(want) and got["pnl"].sum() == pytest.approx(want["pnl"].sum())
    assert out["sharpe"] == pytest.approx(sr.sharpe(out["oos_daily"]["pnl"].to_numpy()))
    assert len(out["oos_daily"]) == int(np.isin(years, tests).sum())
    assert out["max_dd_usd"] <= 0 and out["card"]["sharpe_net"] == pytest.approx(out["sharpe"])


def test_select_on_a_pool_uses_exit_year_of_lots_and_the_rule():
    pool = _synthetic_pool(1)
    sel = ss.select(pool, [2018, 2019, 2020])
    rows = sel["rows"]
    assert len(rows) == 5 and set(rows["pool_index"]) == set(range(5))
    i = 2                                                     # the table's expectancy equals a direct computation on the lots exiting in those years
    l_ = pool.lots[i][pool.lots[i]["exit_date"].dt.year.isin([2018, 2019, 2020])]
    assert rows.loc[rows["pool_index"] == i, "exp_bps"].iloc[0] == pytest.approx(l_["pnl"].sum() / l_["notional"].sum() * 1e4)
    assert sel["pool_pick"] == int(rows.loc[sel["pick"], "pool_index"])


def test_gate_failure_table_counts_by_region():
    search = _load_search()
    t = pd.DataFrame({"kind": ["adv"] * 4 + ["fixed"], "b_pct": [0.1, 0.1, 0.5, 0.5, np.nan], "W": ["5", "20", "5", "20", ""],
                      "tier_pct": [5.0] * 5, "part_cap_pct": [5.0] * 5, "k_stop": [2.0] * 5, "e1": [False] * 5, "e2": [False] * 5, "e3": [False] * 5,
                      "gate_expectancy": [True, True, False, False, False], "gate_profit_factor": [True, False, False, False, False],
                      "gate_cost_share": [True, True, True, False, False], "gate_p90_hold": [True] * 5,
                      "deployable": [True, False, False, False, False]})
    g = search.gate_failure_table(t)
    allrow = g[(g["group"] == "all")].iloc[0]
    assert allrow["n_configs"] == 5 and allrow["fail_expectancy"] == pytest.approx(3 / 5) and allrow["fail_any"] == pytest.approx(4 / 5)
    b05 = g[(g["group"] == "b (% of ADV)") & (g["value"] == 0.5)].iloc[0]
    assert b05["n_configs"] == 2 and b05["fail_expectancy"] == 1.0 and b05["fail_cost_share"] == pytest.approx(0.5) and b05["n_pass_all"] == 0
    fx = g[(g["group"] == "kind") & (g["value"] == "fixed-dollar")].iloc[0]
    assert fx["n_configs"] == 1 and fx["fail_any"] == 1.0


def test_intended_horizon_is_the_longest_planned_exit_and_e3_caps_it():
    h = {"A": 6.0, "B_live": 20.0, "C20": 20.0, "weekly": 4.0}
    assert sc.intended_horizon(_cfg(), h) == 20.0
    assert sc.intended_horizon(_cfg(e3=True), h) == 3.0
    assert sc.intended_horizon(_cfg(), {"A": 6.0, "weekly": 4.0}) == 6.0


def test_select_d60_agrees_with_the_scorecard_modules_pick_setting_on_random_pools():
    for seed in range(4):
        pool = _synthetic_pool(seed, 6)
        years = [2018, 2019, 2020]
        sel = ss.select(pool, years)
        cards = []
        for i in range(len(pool)):
            d = dict(pool.row(i, years)["_card"])
            d["label"] = str(i)
            cards.append(d)
        ref = card_mod.pick_setting(cards)
        assert sel["deployable"] == ref["deployable"]
        assert str(sel["pool_pick"]) == ref["pick"]["label"]


# ------------------------------------------------------------------------------------------------
# 4. resume, hashes, refinement and the stopping rule
# ------------------------------------------------------------------------------------------------
def test_hash_is_stable_and_sensitive():
    a, b = _cfg(), _cfg()
    assert sc.config_hash(a) == sc.config_hash(b)
    assert sc.config_hash(a) != sc.config_hash(_cfg(b=0.002))
    assert sc.config_hash(a) != sc.config_hash(_cfg(e1=True))
    assert sc.config_hash(a) != sc.config_hash(_cfg(period=("2025-01-01", "2026-09-30")))
    assert sc.config_hash(a) != sc.config_hash(sc.make_config("fixed", base_usd=1e5))


def test_resume_skips_cached_configs(tmp_path):
    search = _load_search()
    cfgs = [_cfg(b=0.001 * k) for k in range(1, 5)] + [sc.make_config("fixed", base_usd=1e5)]
    calls = []
    dates = pd.bdate_range("2019-01-02", periods=30)

    def runner(c):
        calls.append(sc.config_hash(c))
        d = pd.DataFrame({"date": dates, "pnl": np.arange(30.0), "pnl_before_costs": np.arange(30.0), "cost": 1.0, "gross": 5.0})
        sc.write_cache(c, d, {"fill_rate": 1.0, "max_part": 0.01, "n_fills": 3, "n_unfilled": 0, "traded_usd": 1e6, "cost_bps": 5.0, "seconds": 1.0}, tmp_path)
        return {"hash": sc.config_hash(c), "label": sc.label(c), "status": "done", "seconds": 1.0}

    msgs = []
    out1 = search.run_configs(cfgs, 1, tmp_path, msgs.append, runner=runner)
    assert len(out1) == 5 and len(calls) == 5
    out2 = search.run_configs(cfgs + cfgs[:2], 1, tmp_path, msgs.append, runner=runner)       # duplicates too
    assert out2 == [] and len(calls) == 5                                                  # nothing re-run
    d, scal = sc.read_cache(cfgs[0], tmp_path)
    assert len(d) == 30 and scal["max_part"] == pytest.approx(0.01)
    more = cfgs + [_cfg(b=0.009)]
    search.run_configs(more, 1, tmp_path, msgs.append, runner=runner)
    assert len(calls) == 6                                                                 # only the new one ran


def test_refine_numeric_halves_the_step_and_extends_edges():
    assert sr.refine_numeric(0.25, [0.05, 0.1, 0.25, 0.5, 1.0], True) == pytest.approx([0.175, 0.25, 0.375])
    assert sr.refine_numeric(1.0, [0.05, 0.1, 0.25, 0.5, 1.0], True) == pytest.approx([0.75, 1.0, 1.5])
    assert sr.refine_numeric(0.05, [0.05, 0.1, 0.25, 0.5, 1.0], True) == pytest.approx([0.025, 0.05, 0.075])
    assert sr.refine_numeric(10.0, [2.0, 5.0, 10.0], False) == pytest.approx([7.5, 10.0])       # no extension for caps
    assert sr.refine_numeric(5.0, [2.0, 5.0, 10.0], False) == pytest.approx([3.5, 5.0, 7.5])
    assert sr.refine_W("5") == ["5", "20"] and sr.refine_W("20") == ["5", "20", "60"] and sr.refine_W("mix") == ["60", "mix"]
    ax = sr.refine_axes({"b": 0.25, "W": "20", "tier": 5.0, "part_cap": 5.0}, {"b": [0.05, 0.1, 0.25, 0.5, 1.0], "tier": [2.0, 5.0, 10.0], "part_cap": [2.5, 5.0, 10.0]})
    assert ax["tier"] == pytest.approx([3.5, 5.0, 7.5]) and ax["part_cap"] == pytest.approx([3.75, 5.0, 7.5])


def test_convergence_stop_rule():
    h = lambda *picks: [{"pick": p} for p in picks]       # noqa: E731
    assert sr.converged(h("a"))[0] is False                                    # one round never stops
    assert sr.converged(h("a", "b"))[0] is False                               # pick changed
    assert sr.converged(h("a", "a"))[0] is True                                # same pick in two rounds
    assert sr.converged(h("a", "b", "b"))[0] is True
    assert sr.converged(h("a", "b", "a"))[0] is False                          # going back is not 'repeated in two rounds'
    assert sr.converged(h("a", "b", "c", "d"))[0] is True                      # 4 rounds pass
    assert sr.converged(h("a", "b", "c"))[0] is False
    assert sr.converged(h("a", "b", "c", "d"), max_rounds=6)[0] is False


def test_engine_exit_support_detection_is_a_clear_statement():
    s = sc.engine_exit_support()
    assert s["style"] in (None, "kwargs", "dict") and isinstance(s["note"], str)
    assert sc.exit_kwargs(_cfg(), s["style"]) == {}                              # no tool on -> nothing passed to any engine
    with pytest.raises(RuntimeError):
        sc.exit_kwargs(_cfg(e1=True), None)


def test_adv5_matches_6p5_times_the_engines_hour_volume_numerically():
    """ADV_5 (prior-close mean of consolidated daily $ volume) ~ 6.5 x data.avg_hour_usd_volume_5d (the engine's own number: mean of the 7
    clock hours of the trailing-5-session hourly $ volume), stock by stock, on random real sessions."""
    from src.mft import data
    try:
        tbl = sc.adv_tables()["5"]
        rng = np.random.default_rng(7)
        days = tbl.index[(tbl.index >= "2019-01-02") & (tbl.index <= "2024-12-31")]
        picks = rng.choice(len(days), size=25, replace=False)
        ratios = {s: [] for s in sc.STOCKS}
        for k in picks:
            d = days[k]
            ts = (d + pd.Timedelta(hours=10)).tz_localize("America/New_York")
            for s in sc.STOCKS:
                ratios[s].append(tbl.loc[d, s] / (sc.UNWIND * data.avg_hour_usd_volume_5d(s, ts)))
    except Exception as e:  # the study data is not on this machine
        pytest.skip(f"engine data unavailable: {e}")
    for s in sc.STOCKS:
        med = float(np.median(ratios[s]))
        assert 0.85 < med < 1.10, (s, med)           # the 09:30 half hour is doubled in the hourly rate, so not exactly 1
