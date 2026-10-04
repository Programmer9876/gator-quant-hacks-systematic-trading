"""
test_inventory.py -- unit tests for src/bot/inventory.py (contract C1, v2 inventory strategy).

Every expected number is worked out by hand in the comments (plain arithmetic), never by calling
the function under test. Synthetic data only: nothing on disk is read.

Run:  python -m pytest tests/test_inventory.py -q
"""
import math
import random

import pandas as pd
import pytest

from src.bot import inventory as inv

NY = "America/New_York"


def ny(text):
    """A New York wall-clock timestamp (tz-aware)."""
    return pd.Timestamp(text, tz=NY)


def ev(source, stock, when, strength=1.0, direction=1, **extra):
    """One C3-style event row (only the columns the module reads, plus any extras)."""
    row = {"source": source, "event_id": f"{source}-{stock}-{when}", "info_ts": ny(when).tz_convert("UTC"),
           "stock": stock, "direction": direction, "strength": strength}
    row.update(extra)
    return row


# Allocation tests switch the neutrality rule off unless they test it.
FREE = {"neutral_tol": 1.0}


# ---------------------------------------------------------------------------------------------
# DEFAULTS and params
# ---------------------------------------------------------------------------------------------
def test_defaults_are_the_contract():
    assert inv.DEFAULTS == {
        "tier": 0.05, "unwind_hours": 6.5, "gross_cap_usd": 800000.0, "k_stop": 2.0, "part_cap": 0.05,
        "neutral_tol": 0.05, "tau_sessions": {"A": 6, "B_live": 6, "C20": 20, "weekly": 3},
        "base_usd": 100000.0, "theta": 0.0}
    assert inv.STOCKS == ("MGM", "WYNN", "RRR", "BYD")


def test_with_defaults_merges_and_never_mutates_defaults():
    p = inv.with_defaults({"tier": 0.1, "tau_sessions": {"A": 2}})
    assert p["tier"] == 0.1 and p["tau_sessions"] == {"A": 2, "B_live": 6, "C20": 20, "weekly": 3}
    p["tau_sessions"]["A"] = 99
    assert inv.DEFAULTS["tau_sessions"]["A"] == 6 and inv.DEFAULTS["tier"] == 0.05


# ---------------------------------------------------------------------------------------------
# Session clock
# ---------------------------------------------------------------------------------------------
def test_session_clock_counts_only_open_time():
    pos = lambda t: inv.session_position(ny(t))
    # Mon 2025-03-03 close to Tue 2025-03-11 close = Mar 4,5,6,7,10,11 = 6 sessions
    assert pos("2025-03-11 16:00") - pos("2025-03-03 16:00") == 6.0
    # intraday: 09:30 -> 12:45 is 195 of 390 minutes = half a session
    assert pos("2025-03-04 12:45") - pos("2025-03-04 09:30") == 0.5
    # weekend adds nothing: Fri close == Mon open
    assert pos("2025-03-07 16:00") == pos("2025-03-10 09:30")
    # before the open and after the close clamp to the session edges
    assert pos("2025-03-04 08:00") == pos("2025-03-03 16:00")
    assert pos("2025-03-04 20:00") == pos("2025-03-05 09:30")
    # Good Friday 2025-04-18 (holiday): Thu close .. Mon close = 1 session (Mon)
    assert pos("2025-04-21 16:00") - pos("2025-04-17 16:00") == 1.0
    # early close 2024-11-29 (13:00): 13:00 is the end of that session, 11:15 is half-way
    assert pos("2024-11-29 13:00") - pos("2024-11-29 09:30") == 1.0
    assert pos("2024-11-29 11:15") - pos("2024-11-29 09:30") == 0.5


def test_session_clock_takes_utc_and_arrays_and_naive_means_utc():
    utc_close = pd.Timestamp("2025-03-03 21:00", tz="UTC")      # 16:00 EST
    assert inv.session_position(utc_close) == inv.session_position(ny("2025-03-03 16:00"))
    assert inv.session_position(pd.Timestamp("2025-03-03 21:00")) == inv.session_position(utc_close)  # naive = UTC
    arr = inv.session_position(pd.DatetimeIndex(["2025-03-03 21:00", "2025-03-04 21:00"], tz="UTC"))
    assert list(arr) == [arr[0], arr[0] + 1.0]
    # DST: the same New York close is 20:00 UTC in summer
    assert inv.session_position(pd.Timestamp("2025-07-01 20:00", tz="UTC")) == \
        inv.session_position(ny("2025-07-01 16:00"))


# ---------------------------------------------------------------------------------------------
# decayed_signal
# ---------------------------------------------------------------------------------------------
def test_decay_half_life_per_source():
    # a signal stamped at a close is `n` sessions old at the close n sessions later
    cases = [("A", 6, 6), ("B_live", 6, 6), ("weekly", 3, 3), ("C20", 20, 20)]
    for src, tau, _ in cases:
        events = [ev(src, "MGM", "2025-03-03 16:00", strength=2.0, direction=1)]
        now_after_tau = {6: ny("2025-03-11 16:00"), 3: ny("2025-03-06 16:00"), 20: ny("2025-03-31 16:00")}[tau]
        # Mar 3 -> Mar 31 is 20 sessions (Mar 4-7, 10-14, 17-21, 24-28, 31)
        sig = inv.decayed_signal(events, now_after_tau)
        assert sig[(src, "MGM")] == pytest.approx(1.0, rel=1e-12), src      # 2.0 * 0.5**1
    # two half-lives -> a quarter; zero age -> full strength
    events = [ev("A", "MGM", "2025-03-03 16:00", strength=4.0)]
    assert inv.decayed_signal(events, ny("2025-03-19 16:00"))[("A", "MGM")] == pytest.approx(1.0)  # 12 sessions
    assert inv.decayed_signal(events, ny("2025-03-03 16:30"))[("A", "MGM")] == pytest.approx(4.0)  # same night, age 0


def test_decay_fractional_age_inside_a_session():
    # event at the close, evaluated next day 11:00 -> age 90/390 session; tau 6
    events = [ev("A", "WYNN", "2025-03-03 16:00", strength=1.5, direction=-1)]
    sig = inv.decayed_signal(events, ny("2025-03-04 11:00"))
    assert sig[("A", "WYNN")] == pytest.approx(-1.5 * 0.5 ** ((90 / 390) / 6), rel=1e-12)


def test_only_events_strictly_before_now_count():
    events = [ev("A", "MGM", "2025-03-04 10:00", strength=1.0)]
    assert inv.decayed_signal(events, ny("2025-03-04 10:00")) == {}              # stamped exactly now: unknown
    assert inv.decayed_signal(events, ny("2025-03-04 09:59")) == {}              # in the future
    assert inv.decayed_signal(events, ny("2025-03-04 10:01")) != {}
    assert inv.decayed_signal([], ny("2025-03-04 10:01")) == {}


def test_sum_over_events_sign_and_keys():
    now = ny("2025-03-11 16:00")
    events = [
        ev("A", "MGM", "2025-03-03 16:00", strength=2.0, direction=1),       # 6 sessions old -> +1.0
        ev("A", "MGM", "2025-03-11 15:00", strength=1.0, direction=-1),      # 60/390 old -> negative
        ev("weekly", "RRR", "2025-03-10 16:00", strength=0.5, direction=-1), # 1 session, tau 3
        ev("C20", "BYD", "2025-03-10 16:00", strength=1.0, direction=1),     # 1 session, tau 20
    ]
    sig = inv.decayed_signal(events, now)
    a2 = -1.0 * 0.5 ** ((60 / 390) / 6)    # 15:00 -> 16:00 is 60 of 390 minutes of the session
    assert sig[("A", "MGM")] == pytest.approx(1.0 + a2, rel=1e-12)
    assert sig[("weekly", "RRR")] == pytest.approx(-0.5 * 0.5 ** (1 / 3), rel=1e-12)
    assert sig[("C20", "BYD")] == pytest.approx(0.5 ** (1 / 20), rel=1e-12)
    assert set(sig) == {("A", "MGM"), ("weekly", "RRR"), ("C20", "BYD")}       # sparse: no entry = 0
    assert list(sig) == sorted(sig)                                            # deterministic key order


def test_events_accept_dataframe_dicts_naive_utc_and_input_order_does_not_matter():
    rows = [ev("A", "MGM", "2025-03-03 16:00", 2.0), ev("A", "MGM", "2025-03-05 16:00", 1.0)]
    now = ny("2025-03-10 16:00")
    a = inv.decayed_signal(rows, now)
    b = inv.decayed_signal(pd.DataFrame(rows), now)
    c = inv.decayed_signal(list(reversed(rows)), now)
    d = inv.decayed_signal(rows, now.tz_convert("UTC").tz_localize(None))        # naive now = UTC
    assert a == b == c == d
    # ages 5 and 3 sessions, tau 6
    assert a[("A", "MGM")] == pytest.approx(2.0 * 0.5 ** (5 / 6) + 1.0 * 0.5 ** (3 / 6), rel=1e-12)


def test_variant_filter_and_unknown_source():
    rows = [ev("A", "MGM", "2025-03-03 16:00", 1.0, variant="hedged"),
            ev("A", "MGM", "2025-03-03 16:00", 3.0, variant="unhedged")]
    now = ny("2025-03-11 16:00")
    assert inv.decayed_signal(rows, now)[("A", "MGM")] == pytest.approx(2.0)            # no filter: both rows
    assert inv.decayed_signal(rows, now, {"variant": "unhedged"})[("A", "MGM")] == pytest.approx(1.5)
    with pytest.raises(ValueError):
        inv.decayed_signal([ev("A", "MGM", "2025-03-03 16:00")], now, {"variant": "hedged"})
    with pytest.raises(KeyError):
        inv.decayed_signal([ev("Z", "MGM", "2025-03-03 16:00")], now)


def test_prepared_events_match_raw_events_and_can_be_reused():
    rows = [ev("A", "MGM", "2025-03-03 16:00", 2.0, +1, variant="hedged"),
            ev("A", "MGM", "2025-03-03 16:00", 5.0, +1, variant="unhedged"),
            ev("weekly", "RRR", "2025-03-05 11:00", 1.0, -1, variant="hedged"),
            ev("C20", "BYD", "2025-03-06 11:00", 1.0, +1, variant="hedged")]
    prep = inv.prepare_events(rows, "hedged")
    assert inv.prepare_events(prep) is prep                                    # idempotent
    for now in (ny("2025-03-04 10:00"), ny("2025-03-10 16:00"), ny("2025-03-31 12:00")):
        assert inv.decayed_signal(prep, now) == inv.decayed_signal(rows, now, {"variant": "hedged"})
    # the same prepared block answers for earlier times: later events drop out as `now` moves back
    assert set(inv.decayed_signal(prep, ny("2025-03-04 10:00"))) == {("A", "MGM")}
    assert set(inv.decayed_signal(prep, ny("2025-03-10 10:00"))) == {("A", "MGM"), ("weekly", "RRR"), ("C20", "BYD")}
    assert inv.decayed_signal(inv.prepare_events([]), ny("2025-03-10 10:00")) == {}


def test_extra_source_without_tau_is_a_loud_error():
    with pytest.raises(KeyError, match="weekly_lag30"):
        inv.decayed_signal([ev("weekly_lag30", "MGM", "2025-03-03 16:00")], ny("2025-03-11 16:00"))
    # giving it a tau makes it work
    sig = inv.decayed_signal([ev("weekly_lag30", "MGM", "2025-03-03 16:00")], ny("2025-03-06 16:00"),
                             {"tau_sessions": {"weekly_lag30": 3}})
    assert sig[("weekly_lag30", "MGM")] == pytest.approx(0.5)


def test_custom_tau_changes_decay():
    events = [ev("A", "MGM", "2025-03-03 16:00", 1.0)]
    sig = inv.decayed_signal(events, ny("2025-03-05 16:00"), {"tau_sessions": {"A": 2}})     # 2 sessions, tau 2
    assert sig[("A", "MGM")] == pytest.approx(0.5)


# ---------------------------------------------------------------------------------------------
# desired_from_signal (theta), risk_overrides, net_by_stock, liquidity_limits
# ---------------------------------------------------------------------------------------------
def test_desired_scales_by_base_usd():
    sig = {("A", "MGM"): 1.5, ("A", "RRR"): -0.25}
    assert inv.desired_from_signal(sig) == {("A", "MGM"): 150000.0, ("A", "RRR"): -25000.0}
    assert inv.desired_from_signal(sig, {"base_usd": 1000.0})[("A", "RRR")] == -250.0


def test_theta_threshold_is_on_absolute_value_and_inclusive():
    sig = {("A", "MGM"): 0.5, ("A", "WYNN"): -0.5, ("A", "RRR"): 0.49, ("A", "BYD"): -0.2}
    out = inv.desired_from_signal(sig, {"theta": 0.5, "base_usd": 100.0})
    assert out == {("A", "MGM"): 50.0, ("A", "WYNN"): -50.0, ("A", "RRR"): 0.0, ("A", "BYD"): 0.0}
    # default theta 0: everything passes
    assert inv.desired_from_signal({("A", "MGM"): 1e-9}, {"base_usd": 1.0})[("A", "MGM")] == 1e-9


def test_stop_and_kill_zero_the_right_entries_only():
    desired = {("A", "MGM"): 100.0, ("weekly", "MGM"): 40.0, ("A", "WYNN"): -70.0, ("C20", "RRR"): -30.0}
    snapshot = dict(desired)
    out = inv.risk_overrides(desired, {("A", "MGM"): True, ("A", "WYNN"): False}, {"RRR": True})
    assert out == {("A", "MGM"): 0.0, ("weekly", "MGM"): 40.0, ("A", "WYNN"): -70.0, ("C20", "RRR"): 0.0}
    assert desired == snapshot                                                  # input untouched
    # kill switch zeroes every source of the stock
    out = inv.risk_overrides(desired, {}, {"MGM": True})
    assert out[("A", "MGM")] == 0.0 and out[("weekly", "MGM")] == 0.0 and out[("A", "WYNN")] == -70.0
    # missing / None inputs mean nothing is blocked
    assert inv.risk_overrides(desired, None, None) == desired
    assert inv.risk_overrides(desired, {("A", "MGM"): False}, {"MGM": False}) == desired


def test_net_across_sources():
    desired = {("A", "MGM"): 100.0, ("B_live", "MGM"): -40.0, ("weekly", "MGM"): 15.0,
               ("A", "RRR"): -30.0, ("C20", "RRR"): 30.0}
    net = inv.net_by_stock(desired)
    assert net == {"MGM": 75.0, "RRR": 0.0}                                    # opposite signals cancel
    assert inv.net_by_stock({}) == {}


def test_liquidity_limits_formula():
    # 0.05 * 1,000,000 * 6.5 = 325,000 ; 0.05 * 200,000 * 6.5 = 65,000
    lim = inv.liquidity_limits({"MGM": 1_000_000.0, "RRR": 200_000.0})
    assert lim == {"MGM": pytest.approx(325000.0), "RRR": pytest.approx(65000.0)}
    lim = inv.liquidity_limits({"MGM": 1_000_000.0}, {"tier": 0.1, "unwind_hours": 2})
    assert lim["MGM"] == pytest.approx(200000.0)


# ---------------------------------------------------------------------------------------------
# allocate: clipping, decreases, ordering, room
# ---------------------------------------------------------------------------------------------
def alloc(net, current, limits, **p):
    params = dict(FREE)
    params.update(p)
    return inv.allocate(net, current, limits, params)


def test_clip_to_each_stocks_own_limit_both_signs():
    out = alloc({"MGM": 500.0, "WYNN": -500.0, "RRR": 100.0, "BYD": -50.0},
                {}, {"MGM": 300.0, "WYNN": 200.0, "RRR": 400.0, "BYD": 400.0}, gross_cap_usd=10_000.0)
    assert out == {"MGM": 300.0, "WYNN": -200.0, "RRR": 100.0, "BYD": -50.0}


def test_missing_nan_or_negative_limit_means_no_new_position():
    nan = float("nan")
    out = alloc({"MGM": 100.0, "WYNN": 100.0, "RRR": 100.0}, {}, {"MGM": nan, "WYNN": -5.0}, gross_cap_usd=10_000.0)
    assert out == {"MGM": 0.0, "WYNN": 0.0, "RRR": 0.0}
    assert alloc({"MGM": nan}, {}, {"MGM": 100.0}) == {"MGM": 0.0}               # NaN target = flat


def test_limit_below_holding_forces_a_decrease_to_the_limit():
    out = alloc({"MGM": 400.0}, {"MGM": 400.0}, {"MGM": 150.0}, gross_cap_usd=100.0)   # cap far below, still shrinks
    assert out == {"MGM": 150.0}


def test_decreases_are_always_allowed_even_over_the_gross_cap():
    # gross 1,300 > cap 1,000 ; MGM 900 -> 0 and WYNN 400 -> 100 are decreases and need no room
    out = alloc({"MGM": 0.0, "WYNN": 100.0}, {"MGM": 900.0, "WYNN": 400.0}, {"MGM": 5000.0, "WYNN": 5000.0},
                gross_cap_usd=1000.0)
    assert out == {"MGM": 0.0, "WYNN": 100.0}
    # shorts decrease the same way
    out = alloc({"MGM": -50.0}, {"MGM": -900.0}, {"MGM": 5000.0}, gross_cap_usd=0.0)
    assert out == {"MGM": -50.0}
    # a held stock with no net entry is flattened
    out = alloc({"MGM": 100.0}, {"MGM": 100.0, "BYD": -300.0}, {"MGM": 5000.0, "BYD": 5000.0})
    assert out == {"MGM": 100.0, "BYD": 0.0}


def test_decreases_free_up_room_for_increases():
    # cap 1,000. MGM 900 -> 0 frees its room; WYNN 0 -> 800 fits (room 1,000 - 0 - ... = 1,000)
    out = alloc({"MGM": 0.0, "WYNN": 800.0}, {"MGM": 900.0, "WYNN": 0.0}, {"MGM": 5000.0, "WYNN": 5000.0},
                gross_cap_usd=1000.0)
    assert out == {"MGM": 0.0, "WYNN": 800.0}


def test_no_increase_when_there_is_no_room():
    out = alloc({"MGM": 500.0, "WYNN": 300.0}, {"MGM": 600.0, "WYNN": 100.0}, {"MGM": 5000.0, "WYNN": 5000.0},
                gross_cap_usd=700.0)
    # MGM decreases 600 -> 500; post-decrease gross = 500 + 100 = 600; room = 100; WYNN wants +200, gets +100
    assert out == {"MGM": 500.0, "WYNN": 200.0}
    out = alloc({"WYNN": 300.0}, {"MGM": 800.0, "WYNN": 100.0}, {"MGM": 5000.0, "WYNN": 5000.0}, gross_cap_usd=700.0)
    # MGM (no net) flattens -> post gross 100 ; room 600 ; WYNN +200 fits fully
    assert out == {"WYNN": 300.0, "MGM": 0.0}
    out = alloc({"WYNN": 300.0, "MGM": 800.0}, {"MGM": 800.0, "WYNN": 100.0}, {"MGM": 5000.0, "WYNN": 5000.0},
                gross_cap_usd=900.0)
    # nothing decreases; post gross = 900 = cap; room 0 -> WYNN stays at 100
    assert out == {"WYNN": 100.0, "MGM": 800.0}


def test_least_allocated_first_with_ties_and_partial_room():
    # cap 1,000. current: MGM 200, WYNN 0, RRR 100, BYD 0 (post-decrease gross 300 -> room 700)
    # limits all 400 -> |current|/limit: MGM .5, WYNN 0, RRR .25, BYD 0
    # requests: MGM +100, WYNN +300, RRR +200, BYD +300
    # order: BYD (0, name before WYNN), WYNN (0), RRR (.25), MGM (.5)
    # BYD gets 300 (room 400), WYNN gets 300 (room 100), RRR gets the last 100 (partial -> 200), MGM nothing
    net = {"MGM": 300.0, "WYNN": 300.0, "RRR": 300.0, "BYD": 300.0}
    cur = {"MGM": 200.0, "WYNN": 0.0, "RRR": 100.0, "BYD": 0.0}
    lim = {"MGM": 400.0, "WYNN": 400.0, "RRR": 400.0, "BYD": 400.0}
    target, info = inv._allocate(net, cur, lim, {**FREE, "gross_cap_usd": 1000.0})
    assert target == {"MGM": 200.0, "WYNN": 300.0, "RRR": 200.0, "BYD": 300.0}
    assert info["increase_order"] == ["BYD", "WYNN", "RRR", "MGM"]
    assert info["room_start"] == 700.0 and info["room_left"] == 0.0
    assert sum(abs(v) for v in target.values()) == 1000.0


def test_priority_uses_each_stocks_own_limit_not_dollars():
    # current RRR 50 (limit 200 -> ratio .25) and MGM 100 (limit 1000 -> ratio .1): MGM is less allocated
    # although it holds more dollars. cap 400: post gross 150 -> room 250 ; MGM wants +300 -> takes all 250
    net = {"RRR": 200.0, "MGM": 400.0}
    out = alloc(net, {"RRR": 50.0, "MGM": 100.0}, {"RRR": 200.0, "MGM": 1000.0}, gross_cap_usd=400.0)
    assert out == {"RRR": 50.0, "MGM": 350.0}


def test_tie_break_is_by_stock_name_not_input_order():
    # two untouched stocks with equal ratio 0; room for one only
    for net in ({"WYNN": 100.0, "MGM": 100.0}, {"MGM": 100.0, "WYNN": 100.0}):
        out = alloc(net, {}, {"MGM": 500.0, "WYNN": 500.0}, gross_cap_usd=100.0)
        assert out == {"MGM": 100.0, "WYNN": 0.0}                              # 'MGM' < 'WYNN'
    # shorts count by absolute size too
    out = alloc({"BYD": -100.0, "RRR": -100.0}, {}, {"BYD": 500.0, "RRR": 500.0}, gross_cap_usd=150.0)
    assert out == {"BYD": -100.0, "RRR": -50.0}                               # BYD first, RRR gets the 50 left


def test_full_increase_is_exact_and_partial_keeps_the_sign():
    out = alloc({"MGM": 123.45678901234567}, {"MGM": 10.1}, {"MGM": 1e6}, gross_cap_usd=1e6)
    assert out["MGM"] == 123.45678901234567                                    # exactly the clipped net
    out = alloc({"MGM": -300.0}, {"MGM": -100.0}, {"MGM": 1e6}, gross_cap_usd=150.0)
    assert out["MGM"] == -150.0                                               # post gross 100 -> room 50 -> -150


def test_sign_change_flattens_first_then_competes_for_room():
    # long 200 -> wants short 100: flatten (always allowed), then open 100 short out of the room
    out = alloc({"MGM": -100.0}, {"MGM": 200.0}, {"MGM": 1e6}, gross_cap_usd=1000.0)
    assert out == {"MGM": -100.0}
    # no room at all: the flatten still happens, the new side does not
    out = alloc({"MGM": -100.0}, {"MGM": 200.0}, {"MGM": 1e6}, gross_cap_usd=0.0)
    assert out == {"MGM": 0.0} and out["MGM"] == 0.0 and math.copysign(1, out["MGM"]) == 1.0   # +0.0
    # the flatten frees room for a competitor: cap 500, MGM flips (post gross 0 + WYNN 300), room 200
    out = alloc({"MGM": -400.0, "WYNN": 300.0}, {"MGM": 400.0, "WYNN": 300.0}, {"MGM": 1e6, "WYNN": 1e6},
                gross_cap_usd=500.0)
    assert out == {"MGM": -200.0, "WYNN": 300.0}


def test_flip_priority_uses_the_current_holding():
    # MGM flips from +400 (ratio 400/1000 = .4); WYNN opens from 0 (ratio 0) -> WYNN is served first
    net = {"MGM": -300.0, "WYNN": 300.0}
    target, info = inv._allocate(net, {"MGM": 400.0, "WYNN": 0.0}, {"MGM": 1000.0, "WYNN": 1000.0},
                                 {**FREE, "gross_cap_usd": 400.0})
    assert info["increase_order"] == ["WYNN", "MGM"]
    assert target == {"MGM": -100.0, "WYNN": 300.0}                            # WYNN 300, MGM gets the last 100


def test_allocate_does_not_mutate_inputs_and_returns_plain_zero():
    net, cur, lim = {"MGM": 5.0}, {"MGM": 0.0}, {"MGM": 10.0}
    snap = (dict(net), dict(cur), dict(lim))
    out = inv.allocate(net, cur, lim, FREE)
    assert (net, cur, lim) == snap and out == {"MGM": 5.0}
    assert math.copysign(1, alloc({"MGM": -0.0}, {}, {"MGM": 1.0})["MGM"]) == 1.0


# ---------------------------------------------------------------------------------------------
# allocate: neutrality
# ---------------------------------------------------------------------------------------------
BIG = {"MGM": 1e9, "WYNN": 1e9, "RRR": 1e9, "BYD": 1e9}


def test_neutrality_scales_the_long_side_proportionally():
    # long 300 + 300 = 600, short 200 -> |600-200| = 400 > .05 * 800 -> long x (200/600)
    net = {"MGM": 300.0, "WYNN": 300.0, "RRR": -200.0, "BYD": 0.0}
    out = inv.allocate(net, {}, BIG, {"gross_cap_usd": 1e6})
    assert out["MGM"] == pytest.approx(100.0) and out["WYNN"] == pytest.approx(100.0)
    assert out["RRR"] == -200.0 and out["BYD"] == 0.0
    # different sizes on the larger side keep their ratio
    net = {"MGM": 400.0, "WYNN": 200.0, "RRR": -300.0, "BYD": 0.0}              # long 600, short 300 -> x 0.5
    out = inv.allocate(net, {}, BIG, {"gross_cap_usd": 1e6})
    assert (out["MGM"], out["WYNN"], out["RRR"]) == (pytest.approx(200.0), pytest.approx(100.0), -300.0)


def test_neutrality_scales_the_short_side_when_it_is_larger():
    net = {"MGM": 100.0, "RRR": -300.0, "BYD": -100.0}                         # long 100, short 400 -> x .25
    out = inv.allocate(net, {}, BIG, {"gross_cap_usd": 1e6})
    assert out["MGM"] == 100.0
    assert out["RRR"] == pytest.approx(-75.0) and out["BYD"] == pytest.approx(-25.0)


def test_neutrality_tolerance_is_strict_and_can_be_switched_off():
    gross_cap = {"gross_cap_usd": 1e6}
    # long 525 / short 475: diff 50 == 0.05 * 1000 -> NOT more than tol -> untouched
    out = inv.allocate({"MGM": 525.0, "RRR": -475.0}, {}, BIG, gross_cap)
    assert out == {"MGM": 525.0, "RRR": -475.0}
    # diff 60 > 0.05 * 1000 -> scaled: 530 vs 470 -> long x 470/530
    out = inv.allocate({"MGM": 530.0, "RRR": -470.0}, {}, BIG, gross_cap)
    assert out["MGM"] == pytest.approx(470.0) and out["RRR"] == -470.0
    # neutral_tol 1.0 switches it off (unhedged long-only book survives)
    out = inv.allocate({"MGM": 500.0, "WYNN": 300.0}, {}, BIG, {"gross_cap_usd": 1e6, "neutral_tol": 1.0})
    assert out == {"MGM": 500.0, "WYNN": 300.0}
    # with the rule on, a one-sided book is flattened completely (smaller side is 0)
    out = inv.allocate({"MGM": 500.0, "WYNN": 300.0}, {}, BIG, {"gross_cap_usd": 1e6})
    assert out == {"MGM": 0.0, "WYNN": 0.0}


def test_neutrality_runs_after_the_room_split_and_can_force_sells():
    # cap 600: MGM +400 and RRR -400 requested ; RRR is served first only by name order (both ratio 0: MGM first)
    # MGM gets 400 (room 200), RRR gets 200 -> long 400 / short 200 -> long x 0.5 = 200
    out = inv.allocate({"MGM": 400.0, "RRR": -400.0}, {}, BIG, {"gross_cap_usd": 600.0})
    assert out["MGM"] == pytest.approx(200.0) and out["RRR"] == -200.0
    # holding MGM 400 and the scaled target is 200 -> a forced sell of 200
    out = inv.allocate({"MGM": 400.0, "RRR": -200.0}, {"MGM": 400.0}, BIG, {"gross_cap_usd": 1e6})
    assert out["MGM"] == pytest.approx(200.0) and out["RRR"] == -200.0


# ---------------------------------------------------------------------------------------------
# orders
# ---------------------------------------------------------------------------------------------
def test_orders_clip_to_participation_both_ways():
    # part_cap .05 * 1,000,000 = 50,000 per step
    cur = {"MGM": 0.0, "WYNN": 100000.0, "RRR": 10000.0, "BYD": -10000.0}
    tgt = {"MGM": 120000.0, "WYNN": 30000.0, "RRR": 40000.0, "BYD": -70000.0}
    vol = {s: 1_000_000.0 for s in cur}
    got = {o["stock"]: o["usd"] for o in inv.orders(cur, tgt, vol)}
    # MGM +120k -> +50k ; WYNN -70k -> -50k ; RRR +30k inside the cap ; BYD -60k -> -50k
    assert got == {"MGM": 50000.0, "WYNN": -50000.0, "RRR": 30000.0, "BYD": -50000.0}


def test_orders_skip_zero_and_unknown_volume_and_follow_part_cap_param():
    cur = {"MGM": 100.0, "WYNN": 0.0, "RRR": 0.0}
    tgt = {"MGM": 100.0, "WYNN": 500.0, "RRR": 500.0}                          # MGM: nothing to do
    out = inv.orders(cur, tgt, {"MGM": 1e6, "WYNN": float("nan")}, {"part_cap": 0.1})
    assert out == []                                                           # WYNN NaN volume, RRR no volume
    out = inv.orders(cur, tgt, {"WYNN": 1000.0, "RRR": 1e6}, {"part_cap": 0.1})
    assert out == [{"stock": "WYNN", "usd": 100.0}, {"stock": "RRR", "usd": 500.0}]


def test_order_exactly_at_the_cap_and_just_inside():
    assert inv.orders({"MGM": 0.0}, {"MGM": 50000.0}, {"MGM": 1e6}) == [{"stock": "MGM", "usd": 50000.0}]
    assert inv.orders({"MGM": 0.0}, {"MGM": 49999.5}, {"MGM": 1e6}) == [{"stock": "MGM", "usd": 49999.5}]


# ---------------------------------------------------------------------------------------------
# step: the whole chain
# ---------------------------------------------------------------------------------------------
def make_inputs(events, now, **extra):
    base = {"events": events, "now_ts": now,
            "hour_usd_volume_5d": {"MGM": 1_000_000.0, "WYNN": 1_000_000.0, "RRR": 400_000.0, "BYD": 800_000.0},
            "hour_usd_volume_now": {"MGM": 2_000_000.0, "WYNN": 2_000_000.0, "RRR": 1_000_000.0, "BYD": 1_000_000.0}}
    base.update(extra)
    return base


def test_step_end_to_end_numbers():
    # signals stamped at the close: age 0 on the same evening
    events = [ev("A", "MGM", "2025-03-03 16:00", 2.0, +1), ev("A", "RRR", "2025-03-03 16:00", 2.0, -1)]
    now = ny("2025-03-03 16:30")
    params = {"neutral_tol": 1.0}
    state = {"current": {}}
    s1, o1, log = inv.step(state, make_inputs(events, now), params)
    # desired: MGM +200,000 ; RRR -200,000. limits: MGM .05*1e6*6.5 = 325,000 ; RRR .05*4e5*6.5 = 130,000
    # -> MGM +200,000 (fits) ; RRR -130,000 (clipped). Orders capped at .05 * hour volume now:
    # MGM 100,000 ; RRR 50,000
    assert log["desired"] == {("A", "MGM"): 200000.0, ("A", "RRR"): -200000.0}
    assert log["limits"]["MGM"] == pytest.approx(325000.0) and log["limits"]["RRR"] == pytest.approx(130000.0)
    assert log["targets"] == {"MGM": 200000.0, "WYNN": 0.0, "RRR": -130000.0, "BYD": 0.0}
    assert {o["stock"]: o["usd"] for o in o1} == {"MGM": 100000.0, "RRR": -50000.0}
    assert s1["current"] == {"MGM": 100000.0, "WYNN": 0.0, "RRR": -50000.0, "BYD": 0.0}
    assert s1["step"] == 1 and state == {"current": {}}                       # state not mutated
    # second step: finish the build (MGM +100,000 reaches the target exactly, RRR -50,000 again)
    s2, o2, _ = inv.step(s1, make_inputs(events, ny("2025-03-03 16:31")), params)
    assert {o["stock"]: o["usd"] for o in o2} == {"MGM": 100000.0, "RRR": -50000.0}
    assert s2["current"]["MGM"] == 200000.0 and s2["current"]["RRR"] == -100000.0
    # third step: RRR needs -30,000 to reach -130,000, then everything is at target and quiet
    s3, o3, _ = inv.step(s2, make_inputs(events, ny("2025-03-03 16:32")), params)
    assert {o["stock"]: o["usd"] for o in o3} == {"RRR": -30000.0} and s3["current"]["RRR"] == -130000.0
    s4, o4, _ = inv.step(s3, make_inputs(events, ny("2025-03-03 16:33")), params)
    assert o4 == [] and s4["current"] == s3["current"] and s4["step"] == 4


def test_step_default_neutrality_balances_the_hedge():
    events = [ev("A", "MGM", "2025-03-03 16:00", 2.0, +1), ev("A", "RRR", "2025-03-03 16:00", 2.0, -1)]
    _, _, log = inv.step({"current": {}}, make_inputs(events, ny("2025-03-03 16:30")))
    # long 200,000 vs short 130,000: diff 70,000 > .05 * 330,000 -> long x 130/200 = 130,000
    assert log["targets"]["MGM"] == pytest.approx(130000.0) and log["targets"]["RRR"] == -130000.0
    assert log["alloc"]["neutral_side_scaled"] == "long" and log["alloc"]["neutral_factor"] == pytest.approx(0.65)
    assert log["long"] == pytest.approx(130000.0) and log["short"] == pytest.approx(130000.0)


def test_step_kill_switch_flattens_and_stop_zeroes_one_source():
    events = [ev("A", "MGM", "2025-03-03 16:00", 1.0, +1), ev("weekly", "MGM", "2025-03-03 16:00", 1.0, +1)]
    now = ny("2025-03-03 16:30")
    held = {"current": {"MGM": 80000.0, "WYNN": 0.0, "RRR": 0.0, "BYD": 0.0}}
    p = {"neutral_tol": 1.0}
    # nothing active: both sources add, desired 200,000, held 80,000 -> buy 100,000 (cap) ... part_cap*2e6 = 100,000
    _, o, log = inv.step(held, make_inputs(events, now), p)
    assert log["net"]["MGM"] == 200000.0 and o == [{"stock": "MGM", "usd": 100000.0}]
    # stop on 'A' only: desired 100,000 (weekly) -> buy 20,000
    _, o, log = inv.step(held, make_inputs(events, now, stop_hit={("A", "MGM"): True}), p)
    assert log["net"]["MGM"] == 100000.0 and o == [{"stock": "MGM", "usd": 20000.0}]
    # kill switch on MGM: net 0 -> flatten, selling is capped at 100,000 so 80,000 goes in one order
    s, o, log = inv.step(held, make_inputs(events, now, kill_active={"MGM": True}), p)
    assert log["net"]["MGM"] == 0.0 and o == [{"stock": "MGM", "usd": -80000.0}] and s["current"]["MGM"] == 0.0


def test_step_unwinds_stocks_without_a_signal_and_handles_extra_names():
    held = {"current": {"BYD": 30000.0, "XYZ": 5000.0}}
    s, o, log = inv.step(held, make_inputs([], ny("2025-03-03 16:30")), {})
    assert log["sig"] == {} and log["targets"]["BYD"] == 0.0
    got = {x["stock"]: x["usd"] for x in o}
    assert got["BYD"] == -30000.0 and "XYZ" not in got                         # XYZ has no volume -> cannot trade
    assert s["current"]["XYZ"] == 5000.0 and s["current"]["BYD"] == 0.0


def test_step_decays_old_signals_over_time():
    events = [ev("A", "MGM", "2025-03-03 16:00", 2.0, +1)]
    p = {"neutral_tol": 1.0}
    big_vol = {"hour_usd_volume_now": {s: 1e9 for s in inv.STOCKS}}
    _, _, fresh = inv.step({"current": {}}, make_inputs(events, ny("2025-03-03 16:30"), **big_vol), p)
    _, _, old = inv.step({"current": {}}, make_inputs(events, ny("2025-03-11 16:00"), **big_vol), p)   # 6 sessions
    assert fresh["targets"]["MGM"] == 200000.0
    assert old["targets"]["MGM"] == pytest.approx(100000.0)


def test_step_accepts_prepared_events():
    events = [ev("A", "MGM", "2025-03-03 16:00", 2.0, +1), ev("A", "RRR", "2025-03-03 16:00", 2.0, -1)]
    now = ny("2025-03-03 16:30")
    a = inv.step({"current": {}}, make_inputs(events, now))
    b = inv.step({"current": {}}, make_inputs(inv.prepare_events(events), now))
    assert a == b


def test_step_log_replays_exactly_through_allocate_and_orders():
    events = [ev("A", "MGM", "2025-03-03 16:00", 1.3, +1), ev("B_live", "WYNN", "2025-03-04 10:00", 0.9, +1),
              ev("weekly", "RRR", "2025-03-04 11:00", 1.1, -1), ev("C20", "BYD", "2025-03-03 16:00", 0.7, -1)]
    now = ny("2025-03-04 13:00")
    s, o, log = inv.step({"current": {"MGM": 20000.0, "BYD": -5000.0}}, make_inputs(events, now))
    a = log["alloc_inputs"]
    assert inv.allocate(a["net"], a["current"], a["limits"]) == log["targets"]
    assert inv.orders(a["current"], log["targets"], a["hour_usd_volume_now"]) == o


def test_state_and_inputs_not_mutated_by_step():
    events = pd.DataFrame([ev("A", "MGM", "2025-03-03 16:00", 2.0, +1)])
    inputs = make_inputs(events, ny("2025-03-03 16:30"))
    before = events.copy()
    state = {"current": {"MGM": 1.0}}
    inv.step(state, inputs, {})
    assert state == {"current": {"MGM": 1.0}}
    pd.testing.assert_frame_equal(events, before)


# ---------------------------------------------------------------------------------------------
# Randomised invariants of allocate / orders (no reference implementation needed)
# ---------------------------------------------------------------------------------------------
def test_random_allocations_respect_every_rule():
    rnd = random.Random(12345)
    names = list(inv.STOCKS)
    for _ in range(3000):
        net = {s: rnd.choice([0.0, rnd.uniform(-5e5, 5e5)]) for s in names}
        cur = {s: rnd.choice([0.0, rnd.uniform(-5e5, 5e5)]) for s in names}
        lim = {s: rnd.uniform(0, 4e5) for s in names}
        cap = rnd.uniform(0, 1e6)
        tol = rnd.choice([0.05, 0.2, 1.0])
        p = {"gross_cap_usd": cap, "neutral_tol": tol}
        tgt = inv.allocate(net, cur, lim, p)
        post_dec = 0.0
        for s in names:
            assert abs(tgt[s]) <= lim[s] + 1e-9                                # per-stock limit
            clipped = math.copysign(min(abs(net[s]), lim[s]), net[s])
            if abs(clipped) <= abs(cur[s]) and (cur[s] == 0 or clipped * cur[s] >= 0):
                assert abs(tgt[s]) <= abs(clipped) + 1e-9                      # decrease never blocked ...
                if tol == 1.0:
                    assert tgt[s] == pytest.approx(clipped, abs=1e-9)          # ... and lands on the clipped target
                post_dec += abs(clipped)
            elif cur[s] != 0 and clipped * cur[s] < 0:
                pass                                                           # flip: post-decrease level is 0
            else:
                post_dec += abs(cur[s])
        gross = sum(abs(v) for v in tgt.values())
        assert gross <= max(cap, post_dec) + 1e-6                              # increases never exceed the room
        long_ = sum(v for v in tgt.values() if v > 0)
        short_ = sum(-v for v in tgt.values() if v < 0)
        if tol < 1.0:
            assert abs(long_ - short_) <= tol * (long_ + short_) + 1e-6        # balanced, or tol off
        for s in names:                                                        # a stock never moves past its clipped net
            clipped = math.copysign(min(abs(net[s]), lim[s]), net[s])
            assert abs(tgt[s]) <= abs(clipped) + 1e-9 and tgt[s] * clipped >= -1e-12


def test_random_orders_respect_participation():
    rnd = random.Random(7)
    for _ in range(500):
        cur = {s: rnd.uniform(-1e5, 1e5) for s in inv.STOCKS}
        tgt = {s: rnd.uniform(-1e5, 1e5) for s in inv.STOCKS}
        vol = {s: rnd.uniform(0, 3e6) for s in inv.STOCKS}
        for o in inv.orders(cur, tgt, vol):
            s = o["stock"]
            cap = 0.05 * vol[s]
            delta = tgt[s] - cur[s]
            assert abs(o["usd"]) <= cap + 1e-9 and o["usd"] * delta > 0        # right direction, within cap
            assert o["usd"] == pytest.approx(math.copysign(min(abs(delta), cap), delta))
