"""
test_mft_inventory_module.py -- independent verifier tests for src/bot/inventory.py (contract C1)
and its C++ twin (contract C2: ml_trainer inventory).

The checks use a SEPARATE reference implementation of allocate()/orders() written here straight
from the words of contract C1 (not copied from the module), hand-worked numbers, and edge cases:
zero limits, zero volume, all decreases, sign flips, room exactly 0 / negative, ties, neutrality
at the boundary. Synthetic data only, except one optional smoke test on the C3 events file.

Run:  python -m pytest tests/test_mft_inventory_module.py -q
"""
import copy
import math
import os
import random
import subprocess
import tempfile

import pandas as pd
import pytest

import src  # noqa: F401  (project rule: import src first)
from src.bot import inventory as inv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(ROOT, "cpp", "ml_trainer", "build", "ml_trainer.exe")
EVENTS = os.path.join(ROOT, "sandbox", "mft", "events", "signal_events.parquet")
NY = "America/New_York"
P = dict(inv.DEFAULTS)


# ---------------------------------------------------------------------------------------------
# Reference implementation, written from the contract text
# ---------------------------------------------------------------------------------------------
def ref_allocate(net, current, limits, gross_cap, neutral_tol):
    """Contract C1 allocate(), step by step, plain Python (sums with built-in sum())."""
    names = list(net)
    # (1) clip each |net| to its limit
    t = {}
    for s in names:
        lim = limits[s]
        t[s] = max(-lim, min(lim, net[s]))
    # (2) decreases always allowed; a sign change goes to 0 first
    after, inc = {}, {}
    for s in names:
        c = current[s]
        if t[s] == 0 or c == 0:
            after[s] = 0.0
        elif (t[s] > 0) != (c > 0):
            after[s] = 0.0
        elif abs(t[s]) < abs(c):
            after[s] = t[s]
        else:
            after[s] = c
        inc[s] = abs(t[s]) - abs(after[s])
    # (3) increases compete for room, least |current|/limit first, ties by name
    room = gross_cap - sum(abs(after[s]) for s in names)
    queue = sorted([s for s in names if inc[s] > 0], key=lambda s: (abs(current[s]) / limits[s], s))
    target = dict(after)
    room_short = False
    for s in queue:
        avail = room if room > 0 else 0.0
        if inc[s] <= avail:
            give = inc[s]
            target[s] = t[s]
        else:
            room_short = True
            give = avail
            target[s] = math.copysign(abs(after[s]) + give, t[s]) if give > 0 else after[s]
        room = room - give
    # (4) neutrality: the larger side comes down to the smaller one
    lg = sum(v for v in target.values() if v > 0)
    sh = sum(-v for v in target.values() if v < 0)
    g = lg + sh
    if g > 0 and abs(lg - sh) > neutral_tol * g:
        big, small = max(lg, sh), min(lg, sh)
        side = [s for s in names if (target[s] > 0 if lg > sh else target[s] < 0)]
        held = sum(abs(after[s]) for s in side)
        for s in side:
            if not room_short:                                 # every increase fitted: one factor for all
                target[s] = target[s] * (small / big)
            elif held < small:                                 # keep what is held, cut the increases
                target[s] = after[s] + (target[s] - after[s]) * ((small - held) / (big - held))
            elif held - small <= neutral_tol * (held + small): # no increase on this side, nothing sold
                target[s] = after[s]
            else:                                              # the held dollars alone are too many
                target[s] = after[s] * (small / held)
    return {s: v + 0.0 for s, v in target.items()}


def ref_orders(current, target, vol, part_cap):
    """Contract C1 orders(): clip(target - current, +/- part_cap * vol); zeros dropped here."""
    out = {}
    for s in target:
        cap = part_cap * vol[s]
        d = target[s] - current[s]
        o = max(-cap, min(cap, d))
        if o != 0:
            out[s] = o
    return out


def params(**kw):
    p = dict(P)
    p.update(kw)
    return p


def as_dict(order_list):
    return {o["stock"]: o["usd"] for o in order_list}


def random_case(rng):
    """A random step with many edge values (zeros, equal magnitudes, flips, ties, tiny caps)."""
    names = ["MGM", "WYNN", "RRR", "BYD"]
    net, cur, lim, vol = {}, {}, {}, {}
    pick = lambda vals: rng.choice(vals)
    for s in names:
        lim[s] = pick([0.0, 100000.0, 250000.0, rng.uniform(0, 1e6)])
        cur[s] = pick([0.0, 100000.0, -100000.0, lim[s], -lim[s], rng.uniform(-1e6, 1e6)])
        net[s] = pick([0.0, cur[s], -cur[s], cur[s] / 2, 2 * cur[s], lim[s], -lim[s],
                       rng.uniform(-1.5e6, 1.5e6)])
        vol[s] = pick([0.0, 1e6, rng.uniform(0, 5e7)])
    gross = pick([0.0, 200000.0, 800000.0, rng.uniform(0, 2e6)])
    tol = pick([0.0, 0.05, 1.0, rng.uniform(0, 0.5)])
    return net, cur, lim, vol, gross, tol


# ---------------------------------------------------------------------------------------------
# DEFAULTS and purity
# ---------------------------------------------------------------------------------------------
def test_defaults_match_contract():
    assert inv.DEFAULTS == {'tier': 0.05, 'unwind_hours': 6.5, 'gross_cap_usd': 800000.0, 'k_stop': 2.0,
                            'part_cap': 0.05, 'neutral_tol': 0.05,
                            'tau_sessions': {'A': 6, 'B_live': 6, 'C20': 20, 'weekly': 3},
                            'base_usd': 100000.0, 'theta': 0.0}


def test_functions_do_not_mutate_inputs():
    net = {"MGM": 500000.0, "WYNN": -300000.0, "RRR": 0.0, "BYD": -100.0}
    cur = {"MGM": 100000.0, "WYNN": 50000.0, "RRR": -20000.0, "BYD": 0.0}
    lim = {"MGM": 400000.0, "WYNN": 0.0, "RRR": 10.0, "BYD": 1e6}
    vol = {"MGM": 1e6, "WYNN": 0.0, "RRR": 1e5, "BYD": 2e6}
    snap = copy.deepcopy((net, cur, lim, vol, P))
    tg = inv.allocate(net, cur, lim, P)
    inv.orders(cur, tg, vol, P)
    inv.liquidity_limits(vol, P)
    d = {("A", "MGM"): 1.0}
    inv.risk_overrides(d, {("A", "MGM"): True}, {"MGM": True})
    assert d == {("A", "MGM"): 1.0}
    assert copy.deepcopy((net, cur, lim, vol, P)) == snap


# ---------------------------------------------------------------------------------------------
# allocate(): hand-worked rules
# ---------------------------------------------------------------------------------------------
def test_zero_limit_forces_flatten_and_no_increase():
    # limit 0: net clipped to 0, so a held position goes to 0 (a decrease, no room needed)
    tg = inv.allocate({"A1": 500.0, "B1": -500.0}, {"A1": 300.0, "B1": 0.0}, {"A1": 0.0, "B1": 0.0},
                      params(gross_cap_usd=1e6, neutral_tol=1.0))
    assert tg == {"A1": 0.0, "B1": 0.0}


def test_all_decreases_allowed_even_over_gross_cap():
    # gross cap 0, all four shrink: every decrease goes through untouched
    net = {"a": 50.0, "b": -40.0, "c": 0.0, "d": 10.0}
    cur = {"a": 100.0, "b": -80.0, "c": 70.0, "d": 10.0}
    lim = {k: 1e9 for k in net}
    tg = inv.allocate(net, cur, lim, params(gross_cap_usd=0.0, neutral_tol=1.0))
    assert tg == {"a": 50.0, "b": -40.0, "c": 0.0, "d": 10.0}


def test_negative_room_blocks_increases_but_keeps_holdings():
    # current gross 1000 > cap 500: the stock that wants more gets nothing, others unchanged
    tg = inv.allocate({"a": 900.0, "b": -500.0}, {"a": 500.0, "b": -500.0}, {"a": 1e9, "b": 1e9},
                      params(gross_cap_usd=500.0, neutral_tol=1.0))
    assert tg == {"a": 500.0, "b": -500.0}


def test_sign_flip_flattens_then_competes_for_room():
    # a: +100 -> -300; flatten frees 100; room = 250 - |b|=100 -> 150; a gets 150 -> -150
    tg = inv.allocate({"a": -300.0, "b": 100.0}, {"a": 100.0, "b": 100.0}, {"a": 1e9, "b": 1e9},
                      params(gross_cap_usd=250.0, neutral_tol=1.0))
    assert tg == {"a": -150.0, "b": 100.0}
    # with plenty of room the flip lands exactly on the clipped net
    tg = inv.allocate({"a": -300.0}, {"a": 100.0}, {"a": 200.0}, params(gross_cap_usd=1e9, neutral_tol=1.0))
    assert tg == {"a": -200.0}


def test_sign_flip_with_zero_room_goes_flat():
    tg = inv.allocate({"a": -300.0, "b": 500.0}, {"a": 100.0, "b": 500.0}, {"a": 1e9, "b": 1e9},
                      params(gross_cap_usd=500.0, neutral_tol=1.0))
    assert tg == {"a": 0.0, "b": 500.0}


def test_priority_by_ratio_not_dollars_and_ties_by_name():
    # ratios: x 50/100 = 0.5, y 100/1000 = 0.1 -> y first although it holds more dollars
    net = {"x": 100.0, "y": 300.0}
    cur = {"x": 50.0, "y": 100.0}
    lim = {"x": 100.0, "y": 1000.0}
    # room = 300 - 150 = 150; y wants 200 -> gets 150 (partial); x gets 0
    tg = inv.allocate(net, cur, lim, params(gross_cap_usd=300.0, neutral_tol=1.0))
    assert tg == {"x": 50.0, "y": 250.0}
    # tie: both ratio 0 -> name order "BYD" < "MGM": BYD full 100, MGM gets remaining 50
    tg = inv.allocate({"MGM": 100.0, "BYD": 100.0}, {"MGM": 0.0, "BYD": 0.0}, {"MGM": 1e3, "BYD": 1e3},
                      params(gross_cap_usd=150.0, neutral_tol=1.0))
    assert tg == {"MGM": 50.0, "BYD": 100.0}


def test_room_exactly_equal_to_request_is_full():
    tg = inv.allocate({"a": 300.0}, {"a": 100.0}, {"a": 1e9}, params(gross_cap_usd=300.0, neutral_tol=1.0))
    assert tg == {"a": 300.0}


def test_neutrality_boundary_and_one_sided():
    # long 105, short 100, gross 205: diff 5 <= 0.05*205=10.25 -> untouched
    tg = inv.allocate({"a": 105.0, "b": -100.0}, {"a": 0.0, "b": 0.0}, {"a": 1e9, "b": 1e9},
                      params(gross_cap_usd=1e9, neutral_tol=0.05))
    assert tg == {"a": 105.0, "b": -100.0}
    # long 300 (two stocks), short 100: scale long by 1/3
    tg = inv.allocate({"a": 150.0, "c": 150.0, "b": -100.0}, {"a": 0.0, "c": 0.0, "b": 0.0},
                      {"a": 1e9, "b": 1e9, "c": 1e9}, params(gross_cap_usd=1e9, neutral_tol=0.05))
    f = 100.0 / 300.0
    assert tg == {"a": 150.0 * f, "c": 150.0 * f, "b": -100.0}
    # one-sided with tol 0.05 -> flat; tol 1.0 -> kept
    one = ({"a": 100.0}, {"a": 0.0}, {"a": 1e9})
    assert inv.allocate(*one, params(gross_cap_usd=1e9, neutral_tol=0.05)) == {"a": 0.0}
    assert inv.allocate(*one, params(gross_cap_usd=1e9, neutral_tol=1.0)) == {"a": 100.0}


def test_nan_and_missing_limit_treated_as_zero():
    tg = inv.allocate({"a": 100.0, "b": 50.0}, {"a": 40.0, "b": 0.0}, {"a": float("nan")},
                      params(gross_cap_usd=1e9, neutral_tol=1.0))
    assert tg == {"a": 0.0, "b": 0.0}


def test_allocate_matches_reference_on_random_edge_cases():
    rng = random.Random(7)
    for _ in range(4000):
        net, cur, lim, vol, gross, tol = random_case(rng)
        p = params(gross_cap_usd=gross, neutral_tol=tol)
        got = inv.allocate(net, cur, lim, p)
        want = ref_allocate(net, cur, lim, gross, tol)
        assert got == want, (net, cur, lim, gross, tol)
        # invariants: within limit; increases never exceed the room
        for s in net:
            assert abs(got[s]) <= lim[s] * (1 + 1e-12)
        assert as_dict(inv.orders(cur, got, vol, p)) == ref_orders(cur, got, vol, p["part_cap"])


# ---------------------------------------------------------------------------------------------
# orders()
# ---------------------------------------------------------------------------------------------
def test_orders_participation_and_zero_volume():
    cur = {"a": 0.0, "b": 100.0, "c": 0.0}
    tg = {"a": 1e6, "b": -1e6, "c": 500.0}
    vol = {"a": 1e6, "b": 2e6, "c": 0.0}
    got = as_dict(inv.orders(cur, tg, vol, params(part_cap=0.05)))
    assert got == {"a": 50000.0, "b": -100000.0}       # c: volume 0 -> no trade


# ---------------------------------------------------------------------------------------------
# signal chain
# ---------------------------------------------------------------------------------------------
def _ev(source, stock, ts_utc, strength, direction=1):
    return {"source": source, "event_id": "x", "info_ts": pd.Timestamp(ts_utc, tz="UTC"),
            "stock": stock, "direction": direction, "strength": strength}


def test_decay_across_dst_and_strict_before():
    # Mon 2025-03-03 16:00 EST = 21:00 UTC -> Tue 2025-03-11 16:00 EDT = 20:00 UTC: 6 sessions
    evs = [_ev("A", "MGM", "2025-03-03 21:00", 2.0, -1), _ev("weekly", "MGM", "2025-03-03 21:00", 1.0),
           _ev("C20", "WYNN", "2025-03-03 21:00", 1.0),
           _ev("A", "MGM", "2025-03-11 20:00", 100.0)]     # stamped exactly now: not known yet
    sig = inv.decayed_signal(evs, pd.Timestamp("2025-03-11 20:00", tz="UTC"), P)
    assert sig[("A", "MGM")] == pytest.approx(-2.0 * 0.5, abs=1e-12)
    assert sig[("weekly", "MGM")] == pytest.approx(0.25, abs=1e-12)
    assert sig[("C20", "WYNN")] == pytest.approx(0.5 ** 0.3, abs=1e-12)
    # tz-aware New York now_ts gives the same answer as UTC
    sig2 = inv.decayed_signal(evs, pd.Timestamp("2025-03-11 16:00", tz=NY), P)
    assert sig2 == sig


def test_decayed_signal_no_future_events():
    evs = [_ev("A", "MGM", "2025-03-04 15:00", 1.0)]
    assert inv.decayed_signal(evs, pd.Timestamp("2025-03-04 14:59:59", tz="UTC"), P) == {}


def test_theta_stop_kill_netting():
    sig = {("A", "MGM"): 0.3, ("C20", "MGM"): -0.1, ("A", "WYNN"): -0.2, ("weekly", "RRR"): 0.05}
    d = inv.desired_from_signal(sig, params(theta=0.1))
    assert d == {("A", "MGM"): 30000.0, ("C20", "MGM"): -10000.0, ("A", "WYNN"): -20000.0,
                 ("weekly", "RRR"): 0.0}
    r = inv.risk_overrides(d, {("A", "WYNN"): True}, {"RRR": True})
    assert r[("A", "WYNN")] == 0.0 and r[("A", "MGM")] == 30000.0
    assert inv.net_by_stock(r) == {"MGM": 20000.0, "WYNN": 0.0, "RRR": 0.0}
    assert inv.liquidity_limits({"MGM": 2e6}, P) == {"MGM": 0.05 * 2e6 * 6.5}


def test_step_equals_manual_chain():
    evs = [_ev("A", "MGM", "2025-03-03 21:00", 1.0), _ev("A", "RRR", "2025-03-03 21:00", 1.0, -1),
           _ev("C20", "WYNN", "2025-03-04 15:00", 0.5), _ev("weekly", "BYD", "2025-03-05 15:00", 0.8, -1)]
    now = pd.Timestamp("2025-03-11 15:00", tz="UTC")
    state = {"current": {"MGM": 10000.0, "BYD": 5000.0}}
    inputs = {"events": evs, "now_ts": now,
              "hour_usd_volume_5d": {"MGM": 3e6, "WYNN": 2e6, "RRR": 5e5, "BYD": 1e6},
              "hour_usd_volume_now": {"MGM": 3e6, "WYNN": 0.0, "RRR": 5e5, "BYD": 1e6},
              "kill_active": {"BYD": True}}
    snap = copy.deepcopy(state)
    new_state, ords, log = inv.step(state, inputs, P)
    assert state == snap
    sig = inv.decayed_signal(evs, now, P)
    net = inv.net_by_stock(inv.risk_overrides(inv.desired_from_signal(sig, P), None, {"BYD": True}))
    lim = inv.liquidity_limits(inputs["hour_usd_volume_5d"], P)
    names = ["MGM", "WYNN", "RRR", "BYD"]
    netf = {s: net.get(s, 0.0) for s in names}
    curf = {s: state["current"].get(s, 0.0) for s in names}
    tg = ref_allocate(netf, curf, lim, P["gross_cap_usd"], P["neutral_tol"])
    assert log["targets"] == tg
    assert as_dict(ords) == ref_orders(curf, tg, inputs["hour_usd_volume_now"], P["part_cap"])
    assert "WYNN" not in as_dict(ords)          # zero volume now -> no order
    assert netf["BYD"] == 0.0                   # kill switch zeroes it


# ---------------------------------------------------------------------------------------------
# C++ parity (contract C2) on the edge-case generator
# ---------------------------------------------------------------------------------------------
@pytest.mark.skipif(not os.path.exists(EXE), reason="ml_trainer.exe not built")
@pytest.mark.parametrize("gross", [0.0, 200000.0, 800000.0])
@pytest.mark.parametrize("tol", [0.0, 0.05, 1.0])
def test_cpp_parity_edge_cases(tol, gross):
    rng = random.Random(11 + int(tol * 100))
    cases = []
    for _ in range(3000):
        net, cur, lim, vol, _g, _t = random_case(rng)
        cases.append((net, cur, lim, vol))
    # gross cap comes from the parametrize (0 = only decreases possible)
    p = params(gross_cap_usd=gross, neutral_tol=tol)
    with tempfile.TemporaryDirectory() as tmp:
        steps = os.path.join(tmp, "steps.csv")
        pars = os.path.join(tmp, "params.csv")
        out = os.path.join(tmp, "out.csv")
        with open(steps, "w", newline="") as f:
            f.write("step_id,stock,net_usd,current_usd,limit_usd,hour_usd_volume_now\n")
            for i, (net, cur, lim, vol) in enumerate(cases):
                for s in net:
                    f.write(f"{i},{s},{net[s]!r},{cur[s]!r},{lim[s]!r},{vol[s]!r}\n")
        with open(pars, "w", newline="") as f:
            f.write(f"key,value\ngross_cap_usd,{gross!r}\npart_cap,{p['part_cap']!r}\nneutral_tol,{tol!r}\n")
        r = subprocess.run([EXE, "inventory", "--steps", steps, "--params", pars, "--out", out],
                           capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr
        got = pd.read_csv(out, dtype={"step_id": str, "stock": str, "target_usd": str, "order_usd": str})  # parse floats with float(), exact
    bad = 0
    rows = got.itertuples(index=False)
    for i, (net, cur, lim, vol) in enumerate(cases):
        tg = inv.allocate(net, cur, lim, p)
        od = as_dict(inv.orders(cur, tg, vol, p))
        for s in net:
            row = next(rows)
            assert row.step_id == str(i) and row.stock == s
            if float(row.target_usd) != tg[s] or float(row.order_usd) != od.get(s, 0.0):
                bad += 1
    assert bad == 0


# ---------------------------------------------------------------------------------------------
# Smoke test on the real C3 file (optional)
# ---------------------------------------------------------------------------------------------
@pytest.mark.skipif(not os.path.exists(EVENTS), reason="C3 events file not present")
def test_real_events_prepared_matches_raw():
    ev = pd.read_parquet(EVENTS)
    ev = ev[ev["source"].isin(["A", "B_live", "C20", "weekly"]) & (ev["variant"] == "hedged")]
    now = pd.Timestamp("2023-06-14 17:31", tz="UTC")
    raw = inv.decayed_signal(ev, now, P)
    prep = inv.decayed_signal(inv.prepare_events(ev), now, P)
    assert raw.keys() == prep.keys()
    for k in raw:
        assert raw[k] == pytest.approx(prep[k], abs=1e-12)
    # independent per-event loop with ages from session_position
    nowp = inv.session_position(now)
    past = ev[ev["info_ts"] < now]
    want = {}
    for row in past.itertuples(index=False):
        age = nowp - inv.session_position(row.info_ts)
        assert age >= 0
        key = (row.source, row.stock)
        want[key] = want.get(key, 0.0) + row.strength * row.direction * 0.5 ** (age / P["tau_sessions"][row.source])
    assert want.keys() == raw.keys()
    for k in want:
        assert raw[k] == pytest.approx(want[k], abs=1e-12)
