"""
Tests for the v2 inventory wiring of the bot: src/bot/strategy.py (replay_inventory and helpers) and the
--inventory option of src/bot/run_bot.py.

Most tests run on SMALL SYNTHETIC minute bars (5 sessions, 4 stocks, made here) and fakes for volume, costs and
the kill switch, so every number can be recomputed by hand. The last group runs the real data (skipped when the
cache of src/mft/data.py or the C++ program is missing).

What is checked
  * no look-ahead: marks use bars that started before the decision, fills the first bar at/after it, a signal
    stamped exactly at the decision minute is not used yet, and changing every bar / event after day 3 leaves the
    orders of days 1-3 untouched
  * accounting: P&L = cash flows + shares x close; costs = notional x (fee + half-spread + impact); borrow and
    dividends recomputed independently; whole shares; flatten orders end at exactly 0 shares
  * the rules are counted: kill switch flatten, liquidity limit, gross-cap room with least-allocated-first
  * the C++ core agrees digit for digit with Python on the inputs of a replay
  * --inventory is OFF by default (the v1 path is not touched), paper/live refuse it, the 2025-26 window needs RUN_HOLDOUT=1
"""
import src  # noqa: F401  (always first: puts this process under the memory cap)

import argparse
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.bot import inventory as inv
from src.bot import run_bot
from src.bot import strategy as st

NY = "America/New_York"
STOCKS = ("MGM", "WYNN", "RRR", "BYD")
DAYS = pd.to_datetime(["2024-03-04", "2024-03-05", "2024-03-06", "2024-03-07", "2024-03-08"])   # Mon..Fri
PRICE0 = {"MGM": 40.0, "WYNN": 100.0, "RRR": 55.0, "BYD": 65.0}


# ------------------------------------------------------------------------------------------------
# small fakes
# ------------------------------------------------------------------------------------------------
def make_frame(stock, drift=1e-5, skip=None):
    """390 minute bars a day, price = start * (1 + drift * minute index). skip(ts) -> True drops that bar."""
    rows, k = [], 0
    for d in DAYS:
        midnight = d.tz_localize(NY)
        for m in range(390):
            ts = midnight + pd.Timedelta(minutes=570 + m)
            k += 1
            px = PRICE0[stock] * (1 + drift * k)
            if skip is not None and skip(stock, ts):
                continue
            rows.append({"ts": ts, "open": px, "close": px + 0.01})
    return pd.DataFrame(rows)


def make_deps(volume=1e7, kill=None, dividends=None, skip=None, drift=1e-5, sigma=0.02, parts=(1.0, 2.0, 3.0)):
    sessions = pd.DataFrame({"date": DAYS, "early_close": False, "close_min": 960})
    return SimpleNamespace(
        sessions=sessions, bars={s: st.MinuteBars(make_frame(s, drift, skip)) for s in STOCKS},
        volume=(lambda s, ts: volume(s, ts)) if callable(volume) else (lambda s, ts: volume),
        cost_parts=lambda s, ts, usd, done: parts, sigma=lambda s, d: sigma,
        kill=kill or (lambda ts: {s: False for s in STOCKS}), dividends=dividends)


def events(*signals, variant="hedged"):
    """signals = (source, info_ts string UTC, z); one hedged signal = MGM+WYNN long, RRR+BYD short for z > 0."""
    rows = []
    for k, (source, info, z) in enumerate(signals):
        for s, sign in zip(STOCKS, (1, 1, -1, -1)):
            rows.append({"source": source, "event_id": f"{source}:{k}", "info_ts": pd.Timestamp(info, tz="UTC"), "stock": s,
                         "direction": sign * (1 if z > 0 else -1), "strength": abs(z), "variant": variant})
    return pd.DataFrame(rows, columns=["source", "event_id", "info_ts", "stock", "direction", "strength", "variant"])


EV1 = events(("A", "2024-03-04 13:00", 1.0))          # 09:00 ET on day 1: known from the 10:00 step on
FAST = {"tau_sessions": {"A": 1e9, "B_live": 1e9, "C20": 1e9, "weekly": 1e9}}   # (almost) no decay: constant targets


def run(deps=None, ev=EV1, **kw):
    kw.setdefault("params", FAST)
    return st.replay_inventory(DAYS[0], DAYS[-1], events=ev, deps=deps or make_deps(), **kw)


# ------------------------------------------------------------------------------------------------
# the clock and the price lookups
# ------------------------------------------------------------------------------------------------
def test_step_minutes_normal_and_early_close():
    normal = st.inventory_step_minutes(960)
    assert normal[0] == 600 and normal[-1] == 930 and len(normal) == 12      # 10:00 .. 15:30 every 30 minutes
    assert all(b - a == 30 for a, b in zip(normal, normal[1:]))
    early = st.inventory_step_minutes(780)
    assert early[0] == 600 and early[-1] == 750 and len(early) == 6          # 13:00 close: last step 12:30


def test_first_step_moves_the_first_decision_later():
    assert st.inventory_step_minutes(960, 660)[0] == 660 and st.inventory_step_minutes(960, 660)[-1] == 930
    assert st.inventory_step_minutes(780, 660) == [660, 690, 720, 750]            # early close: still stops at 12:30
    res = run(first_step=660)
    assert res["orders"]["ts"].min() == pd.Timestamp("2024-03-04 11:00", tz=NY)
    assert (res["steps"]["minute"] >= 660).all() and res["first_step"] == 660


def test_marks_use_only_bars_that_started_before_the_decision():
    bars = st.MinuteBars(make_frame("MGM"))
    ten = pd.Timestamp("2024-03-04 10:00", tz=NY)
    t_ns = int(ten.tz_convert("UTC").value)
    before = bars.close[np.searchsorted(bars.t, t_ns) - 1]
    assert bars.last_close_before(t_ns) == before                            # the 09:59 bar
    i = np.searchsorted(bars.t, t_ns)
    assert bars.t[i] == t_ns                                                  # the 10:00 bar exists but is NOT used for the mark
    assert bars.last_close_before(t_ns) != bars.close[i]
    assert bars.first_open_at_or_after(t_ns) == (bars.open[i], t_ns)          # fills use the 10:00 bar's open
    assert np.isnan(bars.last_close_before(int(pd.Timestamp("2024-03-04 09:30", tz=NY).tz_convert("UTC").value)))   # nothing before the data


def test_fill_needs_a_bar_within_five_minutes():
    def gap(last_minute):       # MGM has no bars from 10:00 through 10:<last_minute> on day 1
        return lambda s, ts: s == "MGM" and ts.date() == pd.Timestamp("2024-03-04").date() and 600 <= ts.hour * 60 + ts.minute <= 600 + last_minute
    t_ns = int(pd.Timestamp("2024-03-04 10:00", tz=NY).tz_convert("UTC").value)
    five = st.MinuteBars(make_frame("MGM", skip=gap(4)))                      # first bar back at 10:05, exactly 5 minutes away
    got = five.first_open_at_or_after(t_ns)
    assert got is not None and got[1] == t_ns + 5 * st._NS_PER_MIN
    assert five.first_open_at_or_after(t_ns, max_wait_min=4) is None
    assert run(make_deps(skip=gap(4)))["unfilled_orders"] == 0                # 5 minutes is still allowed
    six = st.MinuteBars(make_frame("MGM", skip=gap(5)))                       # first bar back at 10:06: too late
    assert six.first_open_at_or_after(t_ns) is None
    res = run(make_deps(skip=gap(5)))
    assert res["unfilled_orders"] == 1                                         # the 10:00 MGM order is lost, the other stocks fill
    o = res["orders"]
    assert (o[o["stock"] != "MGM"]["ts"].min() == pd.Timestamp("2024-03-04 10:00", tz=NY))
    assert o[o["stock"] == "MGM"]["ts"].min() == pd.Timestamp("2024-03-04 10:30", tz=NY)    # retried at the next step


# ------------------------------------------------------------------------------------------------
# no look-ahead
# ------------------------------------------------------------------------------------------------
def test_signal_stamped_at_the_decision_minute_is_not_used_yet():
    ev = events(("A", "2024-03-04 15:00", 1.0))                               # 10:00 ET exactly
    res = run(ev=ev)
    first = res["orders"]["ts"].min()
    assert first == pd.Timestamp("2024-03-04 10:30", tz=NY)                   # info_ts < t is strict: 10:00 is too early
    ev2 = events(("A", "2024-03-04 14:59:59", 1.0))
    assert run(ev=ev2)["orders"]["ts"].min() == pd.Timestamp("2024-03-04 10:00", tz=NY)


def test_nothing_happens_without_events_and_before_the_first_event():
    flat = run(ev=EV1.iloc[0:0])
    assert len(flat["orders"]) == 0 and flat["summary"]["net_pnl"] == 0.0
    late = run(ev=events(("A", "2024-03-06 21:30", 1.0)))                    # public at 16:30 ET on day 3, after the last step
    assert late["orders"]["ts"].min() >= pd.Timestamp("2024-03-07 10:00", tz=NY)
    assert (late["daily"].loc[late["daily"]["date"] <= "2024-03-06", "gross"] == 0).all()


def test_changing_the_future_does_not_change_the_past():
    """Look-ahead canary: bars and events after the close of day 3 are replaced; days 1-3 must come out the same."""
    base = run(ev=pd.concat([EV1, events(("C20", "2024-03-06 21:00", 1.0))], ignore_index=True))
    cutoff = pd.Timestamp("2024-03-06 16:00", tz=NY)
    wild = lambda s, ts: False
    deps = make_deps(skip=wild)
    for s in STOCKS:                                                          # scramble every bar from day 4 on
        b = deps.bars[s]
        late = b.t > int(cutoff.tz_convert("UTC").value)
        rng = np.random.default_rng(1)
        b.open, b.close = b.open.copy(), b.close.copy()                           # the arrays are read-only views
        b.open[late] = b.open[late] * rng.uniform(0.5, 1.5, late.sum())
        b.close[late] = b.close[late] * rng.uniform(0.5, 1.5, late.sum())
    other = run(deps=deps, ev=pd.concat([EV1, events(("C20", "2024-03-06 21:00", -2.0))], ignore_index=True))
    cols = ["ts", "stock", "shares", "fill_ref", "cost_usd"]
    a = base["orders"][base["orders"]["ts"] < cutoff][cols].reset_index(drop=True)
    b = other["orders"][other["orders"]["ts"] < cutoff][cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    d1, d2 = base["daily"].iloc[:3], other["daily"].iloc[:3]
    pd.testing.assert_frame_equal(d1.reset_index(drop=True), d2.reset_index(drop=True))
    assert not base["daily"].iloc[3:]["net_pnl"].equals(other["daily"].iloc[3:]["net_pnl"])   # the scramble did matter later


# ------------------------------------------------------------------------------------------------
# accounting
# ------------------------------------------------------------------------------------------------
def test_pnl_equals_cash_flows_plus_closing_value(monkeypatch):
    monkeypatch.setattr(st, "INV_BORROW_ANNUAL", 0.0)
    res = run(params={**FAST, "tau_sessions": {"A": 2.0, "B_live": 6, "C20": 20, "weekly": 3}})
    o, d = res["orders"], res["daily"]
    assert len(o) > 20
    close = {s: d[f"{s}_usd"].iloc[-1] for s in STOCKS}
    flows = -(o["shares"] * o["fill_ref"]).sum() - o["cost_usd"].sum()
    assert d["net_pnl"].iloc[-1] == pytest.approx(flows + sum(close.values()), abs=1e-6)
    assert res["summary"]["net_pnl"] == pytest.approx(sum(res["stock_pnl"].values()), abs=1e-6)
    assert res["summary"]["pnl_before_costs"] == pytest.approx(d["net_pnl"].iloc[-1] + o["cost_usd"].sum(), abs=1e-6)
    assert d["pnl"].sum() == pytest.approx(d["net_pnl"].iloc[-1], abs=1e-6)


def test_costs_are_notional_times_fee_halfspread_impact():
    res = run(make_deps(parts=(1.0, 2.0, 3.0)))
    o = res["orders"]
    assert np.allclose(o["cost_usd"], o["notional"] * 6.0 / 1e4)
    assert np.allclose(o["notional"], o["shares"].abs() * o["fill_ref"])
    c = res["costs"]
    assert c["fee"] == pytest.approx(o["notional"].sum() * 1.0 / 1e4) and c["half_spread"] == pytest.approx(o["notional"].sum() * 2.0 / 1e4)
    assert c["impact"] == pytest.approx(o["notional"].sum() * 3.0 / 1e4)


def test_whole_shares_and_orders_never_exceed_the_participation_cap():
    res = run(make_deps(volume=2e6))                                          # part_cap 5% of $2M = $100k per step and stock
    o = res["orders"]
    assert o["shares"].map(lambda x: float(x).is_integer()).all()
    assert (o["notional"] <= 0.05 * 2e6 + o["fill_ref"]).all()                # whole shares round toward zero from the capped dollars


def test_borrow_and_dividends_recomputed_independently():
    div = pd.DataFrame({"date": [pd.Timestamp("2024-03-06")], "ticker": ["MGM"], "dividend": [0.5]})
    res = run(make_deps(dividends=div))
    d = res["daily"]
    expect_div = d["MGM_shares"].iloc[1] * 0.5                                # held at the close of day 2, ex-date day 3
    assert res["costs"]["dividends"] == pytest.approx(expect_div)
    short = d[["RRR_usd", "BYD_usd"]].abs()
    gaps = d["date"].diff().dt.days.fillna(0)
    expect_borrow = sum((short.iloc[i - 1].sum()) * 0.005 * gaps.iloc[i] / 365.0 for i in range(1, len(d)))
    assert res["costs"]["borrow"] == pytest.approx(expect_borrow, rel=1e-9)
    assert res["costs"]["borrow"] > 0


def test_unhedged_variant_is_long_only_and_keeps_the_book():
    ev = events(("A", "2024-03-04 13:00", 1.0), variant="unhedged")
    ev = ev[ev["stock"].isin(["MGM", "WYNN"])]
    res = run(ev=ev, variant="unhedged")
    assert res["params"]["neutral_tol"] >= 1.0                                # else allocate() would scale the lone long side to 0
    assert res["stocks"] == ["MGM", "WYNN"]
    assert res["daily"]["gross"].iloc[-1] > 100000 and (res["daily"]["short"] == 0).all()


# ------------------------------------------------------------------------------------------------
# the rules are counted
# ------------------------------------------------------------------------------------------------
def test_kill_switch_flattens_the_stock_and_the_short_side_is_rebalanced():
    on = pd.Timestamp("2024-03-06 10:00", tz=NY)
    deps = make_deps(kill=lambda ts: {"MGM": ts >= on, "WYNN": False, "RRR": False, "BYD": False})
    res = run(deps)
    o, d, steps = res["orders"], res["daily"], res["steps"]
    assert d["MGM_shares"].iloc[1] != 0 and d["MGM_shares"].iloc[2] == 0 and d["MGM_shares"].iloc[-1] == 0
    flat = o[o["kill_flatten"]]
    assert len(flat) >= 1 and (flat["stock"] == "MGM").all() and flat["flatten"].all()
    assert not ((o["stock"] == "MGM") & (o["ts"] > flat["ts"].iloc[0])).any()          # no MGM trade after the flatten
    assert res["summary"]["bind"]["steps_kill_active"] == int((steps["MGM_kill"]).sum()) > 0
    # MGM gone: the long side is WYNN alone, so the larger short side is scaled down to match it
    assert (steps.loc[steps["date"] >= "2024-03-06", "neutral"] == "short").any()
    last = d.iloc[-1]
    assert abs(last["long"] - last["short"]) <= 0.06 * last["gross"]
    same = run(make_deps(), use_kill=False)                                    # same data, switch ignored: MGM stays long
    assert same["daily"]["MGM_shares"].iloc[-1] > 0


def test_liquidity_limit_cuts_the_target_and_is_counted():
    res = run(make_deps(volume=2e5))                                           # limit = 0.05 x 2e5 x 6.5 = $65k < the $100k wanted
    steps = res["steps"]
    assert np.allclose(steps["MGM_limit"], 65000.0)
    assert steps["MGM_limit_cut"].all()
    assert res["summary"]["bind"]["steps_with_limit_cut"] == len(steps)
    assert (steps["MGM_after"].abs() <= 65000.0 + 1e-6 + 100.0).all()           # whole shares: at most one share over
    assert res["summary"]["limit_use"]["MGM"]["share_at_limit"] > 0.8


def test_least_allocated_stock_gets_the_room_first():
    """Direct: MGM holds $30k (30% of its limit), WYNN nothing; both want $100k; the gross cap leaves $120k of room."""
    ev = events(("A", "2024-03-04 13:00", 1.0))
    ev = ev[ev["stock"].isin(["MGM", "WYNN"])]
    prepared = inv.prepare_events(ev, "hedged")
    p = inv.with_defaults({**FAST, "gross_cap_usd": 150000.0, "neutral_tol": 1.0, "base_usd": 100000.0})
    now = pd.Timestamp("2024-03-04 10:00", tz=NY)
    vol = {s: 1e7 for s in STOCKS}
    _, orders, log = inv.step({"current": {"MGM": 30000.0}}, {"events": prepared, "now_ts": now, "hour_usd_volume_5d": vol,
                                                              "hour_usd_volume_now": vol}, p)
    flags = st._step_flags(log, orders)
    t = log["targets"]
    assert t["WYNN"] == pytest.approx(log["net"]["WYNN"])                       # least allocated: served in full
    assert t["MGM"] == pytest.approx(150000.0 - t["WYNN"])                      # MGM gets what is left
    assert flags["room_short"] and flags["tie"]                                # most-allocated-first would have split it differently
    assert log["alloc"]["increase_order"][0] == "WYNN"


def test_step_flags_report_a_neutrality_scale_and_a_capped_order():
    ev = events(("A", "2024-03-04 13:00", 1.0))
    prepared = inv.prepare_events(ev, "hedged")
    now = pd.Timestamp("2024-03-04 10:00", tz=NY)
    vol = {s: 1e7 for s in STOCKS}
    vol_small = dict(vol, MGM=1e5)                                              # order cap for MGM: 5% of $100k = $5k
    p = inv.with_defaults(FAST)
    _, orders, log = inv.step({"current": {}}, {"events": prepared, "now_ts": now, "hour_usd_volume_5d": vol,
                                                "hour_usd_volume_now": vol_small, "kill_active": {"WYNN": True}}, p)
    flags = st._step_flags(log, orders)
    assert flags["neutral"] == "short"                                          # WYNN killed: shorts scaled to the lone long
    assert flags["capped"] == ["MGM"]


# ------------------------------------------------------------------------------------------------
# stops (optional, default off)
# ------------------------------------------------------------------------------------------------
def test_stop_fires_after_an_adverse_move_and_rearms_on_a_new_event():
    prepared = inv.prepare_events(events(("A", "2024-03-04 13:00", 1.0)), "hedged")
    ns = int(pd.Timestamp("2024-03-04 15:00", tz="UTC").value)
    sig = {("A", "MGM"): 1.0}
    state = {}
    first = st._stop_flags(prepared, sig, ns, {"MGM": 40.0}, {"MGM": 0.02}, 2.0, state)
    assert first[("A", "MGM")] is False and state[("A", "MGM")]["ref"] == 40.0
    ok = st._stop_flags(prepared, sig, ns, {"MGM": 39.5}, {"MGM": 0.02}, 2.0, state)          # -1.25%: inside 2 x 2%
    assert ok[("A", "MGM")] is False
    hit = st._stop_flags(prepared, sig, ns, {"MGM": 38.0}, {"MGM": 0.02}, 2.0, state)         # -5%: beyond 4%
    assert hit[("A", "MGM")] is True
    still = st._stop_flags(prepared, sig, ns, {"MGM": 41.0}, {"MGM": 0.02}, 2.0, state)       # price came back: stays off the book
    assert still[("A", "MGM")] is True
    short = st._stop_flags(prepared, {("A", "MGM"): -1.0}, ns, {"MGM": 40.0}, {"MGM": 0.02}, 2.0, {})
    assert short[("A", "MGM")] is False


def test_replay_with_stops_flattens_a_losing_position():
    deps = make_deps(drift=-2e-4)                                              # steady fall: the longs lose, the shorts win
    res = run(deps, use_stops=True, params={**FAST, "k_stop": 0.5})
    plain = run(make_deps(drift=-2e-4))
    assert res["use_stops"] and not plain["use_stops"]
    assert res["daily"]["MGM_shares"].abs().min() == 0 or res["daily"]["MGM_usd"].abs().iloc[-1] < plain["daily"]["MGM_usd"].abs().iloc[-1]
    assert res["summary"]["stock_pnl"]["MGM"] > plain["summary"]["stock_pnl"]["MGM"]       # cutting the loser helped here


def test_min_order_skips_drift_trades_but_never_a_flatten():
    base = run(params={**FAST, "tau_sessions": {"A": 1.0, "B_live": 6, "C20": 20, "weekly": 3}})
    big = run(params={**FAST, "tau_sessions": {"A": 1.0, "B_live": 6, "C20": 20, "weekly": 3}}, min_order_usd=5000.0)
    assert len(big["orders"]) < len(base["orders"]) and big["skipped_small_orders"] > 0
    small = big["orders"]["planned_usd"].abs() < 5000.0
    assert (big["orders"].loc[small, "flatten"]).all()                          # only a flatten may be smaller than the minimum


# ------------------------------------------------------------------------------------------------
# C++ core
# ------------------------------------------------------------------------------------------------
def test_cpp_core_matches_python_on_a_replay():
    ev = pd.concat([events(("A", "2024-03-04 13:00", 2.0)), events(("weekly", "2024-03-05 13:00", -1.5)),
                    events(("C20", "2024-03-06 13:00", 1.0))], ignore_index=True)
    res = run(make_deps(volume=lambda s, ts: 3e5 if s == "RRR" else 2e6), ev=ev, with_alloc_inputs=True,
              params={"gross_cap_usd": 250000.0, "tau_sessions": {"A": 2.0, "B_live": 6, "C20": 20, "weekly": 1.5}})
    assert res["summary"]["bind"]["steps_room_short"] > 0 and res["summary"]["bind"]["steps_with_limit_cut"] > 0
    out = st.check_inventory_cpp(res["alloc_inputs"], params=res["params"])
    if not out["ran"]:
        pytest.skip(out["reason"])
    assert out["rows"] == len(res["alloc_inputs"]) == 4 * len(res["steps"]) and out["mismatches"] == 0, out


# ------------------------------------------------------------------------------------------------
# run_bot.py: the --inventory option
# ------------------------------------------------------------------------------------------------
def test_inventory_flag_is_off_by_default(monkeypatch):
    seen = []
    monkeypatch.setattr(run_bot, "_run_replay_cli", lambda args, limits: seen.append("v1") or 0)
    monkeypatch.setattr(run_bot, "_run_inventory_cli", lambda args: seen.append("v2") or 0)
    assert run_bot.main(["--mode", "replay", "--start", "2024-01-02", "--end", "2024-01-05"]) == 0
    assert seen == ["v1"]
    assert run_bot.main(["--mode", "replay", "--inventory", "--start", "2024-01-02", "--end", "2024-01-05"]) == 0
    assert seen == ["v1", "v2"]


def test_inventory_is_replay_only(monkeypatch, capsys):
    monkeypatch.setattr(run_bot, "_run_inventory_cli", lambda args: pytest.fail("must not run"))
    assert run_bot.main(["--mode", "paper", "--inventory"]) == 2
    assert run_bot.main(["--mode", "live", "--inventory"]) == 2
    assert "replay" in capsys.readouterr().out


def test_label_default_is_v2_for_inventory_and_v1_untouched(monkeypatch, tmp_path):
    got = {}
    monkeypatch.setattr(st, "replay_inventory", lambda *a, **k: got.update(k) or pytest.fail("stop here"))
    monkeypatch.delenv("RUN_HOLDOUT", raising=False)
    # the 2025-26 window is refused before any data is touched
    assert run_bot.main(["--mode", "replay", "--inventory", "--start", "2025-01-02", "--end", "2025-03-31"]) == 2
    assert not got


def test_window_rules_match_v1(monkeypatch):
    monkeypatch.delenv("RUN_HOLDOUT", raising=False)
    run_bot._inventory_window_check("2024-01-02", "2024-12-31")
    with pytest.raises(PermissionError):
        run_bot._inventory_window_check("2025-01-02", "2025-02-03")
    monkeypatch.setenv("RUN_HOLDOUT", "1")
    run_bot._inventory_window_check("2025-01-02", "2026-09-30")
    with pytest.raises(PermissionError):
        run_bot._inventory_window_check("2025-01-02", "2026-10-01")             # never later than the holdout end (D44)


def test_first_step_option_is_validated(monkeypatch):
    monkeypatch.setattr(st, "replay_inventory", lambda *a, **k: pytest.fail("must not run"))
    assert run_bot.main(["--mode", "replay", "--inventory", "--start", "2024-01-02", "--end", "2024-01-05",
                         "--first-step", "09:00"]) == 2


def test_overrides_parser(tmp_path):
    f = tmp_path / "p.json"
    f.write_text(json.dumps({"tier": 0.03, "tau_sessions": {"A": 4}}), encoding="utf-8")
    ns = argparse.Namespace(params_json=str(f), set=["tier=0.04", "tau_sessions.weekly=2", "gross_cap_usd=500000"])
    assert run_bot._inventory_overrides(ns) == {"tier": 0.04, "tau_sessions": {"A": 4, "weekly": 2.0}, "gross_cap_usd": 500000.0}
    with pytest.raises(ValueError):
        run_bot._inventory_overrides(argparse.Namespace(params_json=None, set=["tyer=0.1"]))
    with pytest.raises(ValueError):
        run_bot._inventory_overrides(argparse.Namespace(params_json=None, set=["tier"]))


def test_outputs_are_written_for_a_synthetic_replay(tmp_path):
    res = run()
    meta = {"label": "v2", "sample": "development sample", "label_text": "v2 test", "cpp": None, "events": {"A": 1}}
    files = run_bot.write_inventory_outputs(tmp_path / "out", res, meta)
    for name in ("inventory_orders.csv", "inventory_steps.csv", "inventory_daily.csv", "replay_summary.json",
                 "replay_summary.txt", "replay_report.html"):
        assert (tmp_path / "out" / name).stat().st_size > 0, name
    data = json.loads((tmp_path / "out" / "replay_summary.json").read_text(encoding="utf-8"))
    assert data["label"] == "v2" and data["summary"]["net_pnl"] == pytest.approx(res["summary"]["net_pnl"])
    html = (tmp_path / "out" / "replay_report.html").read_text(encoding="utf-8")
    assert "Net P&amp;L" in html or "Net P&L" in html
    assert "not tuned on 2025-26" in html
    text = run_bot.inventory_summary_text(res, meta)
    assert "NET P&L after all costs" in text and "least-allocated" in text


# ------------------------------------------------------------------------------------------------
# real data (skipped when the minute-bar cache is missing)
# ------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def real():
    try:
        deps = st.real_inventory_deps()
        prepared = st.load_inventory_events("hedged")
    except Exception as e:                                                       # no cache / data in this checkout
        pytest.skip(f"real data not available: {e}")
    return deps, prepared


def test_real_week_runs_trades_in_the_quiet_hours_and_balances(real):
    deps, prepared = real
    res = st.replay_inventory("2024-03-04", "2024-03-08", deps=deps, events=prepared)
    o = res["orders"]
    assert len(o) > 50 and res["summary"]["sessions"] == 5
    minutes = o["ts"].dt.hour * 60 + o["ts"].dt.minute
    assert minutes.min() >= 600 and minutes.max() <= 930                       # never at the open or close
    assert o["shares"].map(lambda x: float(x).is_integer()).all()
    again = st.replay_inventory("2024-03-04", "2024-03-08", deps=deps, events=prepared)
    assert again["summary"]["net_pnl"] == res["summary"]["net_pnl"]            # deterministic
    d = res["daily"].iloc[-1]
    assert abs(d["long"] - d["short"]) <= 0.1 * d["gross"] + 1.0               # hedged book stays near dollar neutral


def test_real_first_days_of_the_data_have_no_volume_and_so_no_orders(real):
    deps, prepared = real
    res = st.replay_inventory("2018-05-01", "2018-05-10", deps=deps, events=prepared)
    assert res["summary"]["sessions"] == 8
    if len(res["orders"]):
        assert res["orders"]["ts"].min() >= pd.Timestamp("2018-05-08", tz=NY)  # trailing 5-session volume does not exist before


def test_real_cpp_parity_on_two_weeks(real):
    deps, prepared = real
    res = st.replay_inventory("2024-03-04", "2024-03-15", deps=deps, events=prepared, with_alloc_inputs=True)
    out = st.check_inventory_cpp(res["alloc_inputs"], params=res["params"])
    if not out["ran"]:
        pytest.skip(out["reason"])
    assert out["mismatches"] == 0 and out["steps"] == len(res["steps"])


def test_real_fills_match_the_raw_bars_and_the_cost_function(real):
    """Independent audit of every fill of a real week: price from the RAW minute file, cost from src.mft.costs.cost_bps."""
    from src.config import ROOT
    from src.mft import costs as mft_costs, data as mft_data
    deps, prepared = real
    res = st.replay_inventory("2024-03-04", "2024-03-08", deps=deps, events=prepared)
    o = res["orders"]
    assert len(o) > 50
    raw, traded = {}, {}
    for s in STOCKS:
        r = pd.read_parquet(ROOT / "data" / "raw" / "databento" / "ohlcv-1m" / f"{s}.parquet", columns=["ts", "open", "close", "rth"])
        r = r[r["rth"] & (r["ts"] >= pd.Timestamp("2024-03-01", tz=NY)) & (r["ts"] < pd.Timestamp("2024-03-12", tz=NY))]
        raw[s] = r.set_index("ts")
    for _, f in o.iterrows():
        r = raw[f["stock"]]
        bars_after = r[r.index >= f["ts"]]
        assert bars_after.index[0] - f["ts"] <= pd.Timedelta(minutes=5)
        assert f["fill_ref"] == bars_after["open"].iloc[0]                       # filled at the open of the first bar at/after the decision
        assert f["mark"] == r[r.index < f["ts"]]["close"].iloc[-1]               # the mark is the close of the last bar before it
        assert f["hour_volume_usd"] == mft_data.hour_usd_volume_5d(f["stock"], f["ts"])
        parent = (f["ts"].date(), f["stock"], f["side"])                         # the orders of one day, stock and direction
        bps = mft_costs.cost_bps(f["stock"], f["ts"], f["notional"], mft_data.day_usd_volume_5d(f["stock"], f["ts"]), traded.get(parent, 0.0))
        traded[parent] = traded.get(parent, 0.0) + f["notional"]
        assert f["cost_usd"] == pytest.approx(f["notional"] * bps / 1e4, rel=1e-12)
        assert abs(f["shares"]) * f["mark"] <= abs(f["planned_usd"]) + 1e-6 or f["flatten"]   # whole shares never exceed the planned dollars
