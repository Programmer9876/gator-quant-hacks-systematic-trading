"""Checks the C++ `ml_trainer inventory` subcommand against a tiny independent Python version.

Run from the project root:   python sandbox/mft/cpp/toy_cases.py

What it does
  1. 42 hand-checked toy steps. Each one lists the targets worked out by hand (comment next to
     it). The Python reference (written below from the contract text, in a different style from
     the C++) must reproduce the hand numbers, and the C++ program must reproduce the reference
     EXACTLY (bit for bit, compared as floats), once case by case and once with the rows of many
     steps mixed together in one file.
  2. Fuzz: thousands of random steps under many parameter sets, exact comparison again.
  3. Error cases: bad inputs must give a non-zero exit code and an "Error:" message.
  4. Speed on 1,000,000 random rows (250,000 steps of 4 stocks), also compared exactly.

Sums: params key py_sum = 1 (the default when the key is absent) means "add like Python's built-in
sum()", which since Python 3.12 is a compensated (Neumaier) sum, as src/bot/inventory.py does; the
reference below then calls the real sum(). py_sum = 0 means a plain left-to-right loop. Both are tested.
"""
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import src  # noqa: E402,F401  (memory guard first, as every process in this project does)

EXE = ROOT / "cpp" / "ml_trainer" / "build" / "ml_trainer.exe"
WORK = ROOT / "sandbox" / "mft" / "cpp" / "work"
WORK.mkdir(parents=True, exist_ok=True)

K = 1000.0
DEFAULT = {"gross_cap_usd": 800000.0, "part_cap": 0.05, "neutral_tol": 0.05}


# ---------------------------------------------------------------------------------------
# Independent reference: allocate() then orders(), straight from the contract text.
# rows = list of (stock, net, current, limit, hour_volume) in file order.
# Returns {stock: (target, order)}.
# ---------------------------------------------------------------------------------------
def sign(x):
    return (x > 0) - (x < 0)


def add_up(values, python_sum):
    """The dollars added either by Python's real sum() or by a plain left-to-right loop."""
    if python_sum:
        return sum(values)
    total = 0.0
    for v in values:
        total += v
    return total


def ref_step(rows, params):
    cap, part, tol = params["gross_cap_usd"], params["part_cap"], params["neutral_tol"]
    psum = params.get("py_sum", 1) == 1
    kept = {}      # position left after the decreases
    clipped = {}   # (1) net clipped to the limit
    ratio = {}
    for stock, net, cur, lim, hv in rows:
        t = min(max(net, -lim), lim)
        clipped[stock] = t
        # (2) a shrink or a move to zero is taken at once; a side flip goes through zero first
        if sign(t) == 0 or sign(cur) == 0 or sign(t) != sign(cur):
            kept[stock] = 0.0
        else:
            kept[stock] = t if abs(t) < abs(cur) else cur
        ratio[stock] = abs(cur) / lim if lim > 0 else math.inf
    target = dict(kept)
    # (3) the increases share the room, least allocated first, ties by name
    room, room_short = cap - add_up([abs(kept[stock]) for stock, *_ in rows], psum), False
    wanting = [s for s, *_ in rows if abs(clipped[s]) - abs(kept[s]) > 0]
    for s in sorted(wanting, key=lambda s: (ratio[s], s)):
        want = abs(clipped[s]) - abs(kept[s])
        avail = room if room > 0 else 0.0
        if want <= avail:
            give = want
            target[s] = clipped[s]
        else:
            give, room_short = avail, True
            if give > 0:
                target[s] = math.copysign(abs(kept[s]) + give, clipped[s])
        room = room - give
    # (4) keep long and short sides the same size
    longs = add_up([target[s] for s, *_ in rows if target[s] > 0], psum)
    shorts = add_up([-target[s] for s, *_ in rows if target[s] < 0], psum)
    gross = longs + shorts
    if gross > 0 and abs(longs - shorts) > tol * gross:
        side, small, large = (1, shorts, longs) if longs > shorts else (-1, longs, shorts)
        big = [s for s, *_ in rows if target[s] * side > 0]
        if not room_short:                      # every increase was served: the larger side shrinks to the smaller one
            f = small / large
            for s in big:
                target[s] = target[s] * f
        else:                                   # the room ran out: first take back what this step adds, then sell what is held
            held = add_up([abs(kept[s]) for s in big], psum)
            share = (small - held) / (large - held) if held < small else 0.0
            stay = small / held if held - small > tol * (held + small) else 1.0
            for s in big:
                target[s] = kept[s] * stay + (target[s] - kept[s]) * share
    # (5) orders
    out = {}
    for stock, net, cur, lim, hv in rows:
        d = target[stock] - cur
        c = part * hv
        o = min(max(d, -c), c)
        out[stock] = (target[stock] + 0.0, o + 0.0)   # "+ 0.0" turns -0.0 into 0.0
    return out


# ---------------------------------------------------------------------------------------
# The 42 toy cases.  R(stock, net, cur, lim, hv); prm(**changes) overrides the defaults.
# `hand` = targets worked out on paper.  `hand_orders` = orders worked out on paper (only
# where they are easy).  Defaults: limit 200k, hour volume 4M (so orders are capped at 200k).
# ---------------------------------------------------------------------------------------
def R(stock, net, cur=0.0, lim=200 * K, hv=4e6):
    return (stock, float(net), float(cur), float(lim), float(hv))


def prm(**kw):
    p = dict(DEFAULT)
    p.update(kw)
    return p


CASES = []


def case(name, rows, params=None, hand=None, hand_orders=None):
    CASES.append(dict(name=name, rows=rows, params=params or dict(DEFAULT), hand=hand, hand_orders=hand_orders))


# 1 balanced entry: nothing is clipped, nothing scaled, orders = targets
case("balanced_entry", [R("MGM", 100 * K), R("WYNN", 100 * K), R("RRR", -100 * K), R("BYD", -100 * K)],
     hand={"MGM": 100 * K, "WYNN": 100 * K, "RRR": -100 * K, "BYD": -100 * K},
     hand_orders={"MGM": 100 * K, "WYNN": 100 * K, "RRR": -100 * K, "BYD": -100 * K})
# 2 long wish above the limit is clipped to 150k
case("clip_long_to_limit", [R("MGM", 500 * K, lim=150 * K), R("WYNN", 150 * K), R("RRR", -150 * K), R("BYD", -150 * K)],
     hand={"MGM": 150 * K, "WYNN": 150 * K, "RRR": -150 * K, "BYD": -150 * K})
# 3 short wish beyond the limit is clipped to -100k
case("clip_short_to_limit", [R("MGM", 100 * K), R("WYNN", 100 * K), R("RRR", -900 * K, lim=100 * K), R("BYD", -100 * K)],
     hand={"MGM": 100 * K, "WYNN": 100 * K, "RRR": -100 * K, "BYD": -100 * K})
# 4 positions shrink toward a smaller wish on the same side: targets 40k, orders -60k / +60k
case("decrease_same_side", [R("MGM", 40 * K, 100 * K), R("WYNN", 40 * K, 100 * K), R("RRR", -40 * K, -100 * K), R("BYD", -40 * K, -100 * K)],
     hand={"MGM": 40 * K, "WYNN": 40 * K, "RRR": -40 * K, "BYD": -40 * K},
     hand_orders={"MGM": -60 * K, "WYNN": -60 * K, "RRR": 60 * K, "BYD": 60 * K})
# 5 wish is zero: go flat
case("go_flat", [R("MGM", 0, 50 * K), R("WYNN", 0, 50 * K), R("RRR", 0, -50 * K), R("BYD", 0, -50 * K)],
     hand={"MGM": 0, "WYNN": 0, "RRR": 0, "BYD": 0},
     hand_orders={"MGM": -50 * K, "WYNN": -50 * K, "RRR": 50 * K, "BYD": 50 * K})
# 6 cap 300k, all ratios 0 -> order by name BYD, MGM, RRR, WYNN. BYD takes 200k (room 100k),
#   MGM gets the remaining 100k, RRR and WYNN get 0. Long 100k vs short 200k: gross 300k, diff
#   100k > 5% -> the short side is scaled by 100/200 = 0.5 -> BYD -100k
case("room_short_tie_by_name_then_neutral_scale",
     [R("MGM", 200 * K, lim=300 * K), R("WYNN", 200 * K, lim=300 * K), R("RRR", -200 * K, lim=300 * K), R("BYD", -200 * K, lim=300 * K)],
     params=prm(gross_cap_usd=300 * K),
     hand={"MGM": 100 * K, "WYNN": 0, "RRR": 0, "BYD": -100 * K})
# 7 same, neutral rule switched off (tol 1): BYD -200k, MGM +100k
case("room_short_no_neutral",
     [R("MGM", 200 * K, lim=300 * K), R("WYNN", 200 * K, lim=300 * K), R("RRR", -200 * K, lim=300 * K), R("BYD", -200 * K, lim=300 * K)],
     params=prm(gross_cap_usd=300 * K, neutral_tol=1.0),
     hand={"MGM": 100 * K, "WYNN": 0, "RRR": 0, "BYD": -200 * K})
# 8 MGM holds 100k (ratio .5), WYNN holds 0 (ratio 0). Room = 300k-100k = 200k goes to WYNN first
case("least_allocated_first",
     [R("MGM", 200 * K, 100 * K), R("WYNN", 200 * K, 0)],
     params=prm(gross_cap_usd=300 * K, neutral_tol=1.0),
     hand={"MGM": 100 * K, "WYNN": 200 * K}, hand_orders={"MGM": 0, "WYNN": 200 * K})
# 9 ratios .5 (MGM 50k/100k) and .3 (WYNN 60k/200k): WYNN first. used 110k, room 140k -> WYNN +140k
case("ratio_with_different_limits",
     [R("MGM", 100 * K, 50 * K, lim=100 * K), R("WYNN", 200 * K, 60 * K, lim=200 * K)],
     params=prm(gross_cap_usd=250 * K, neutral_tol=1.0),
     hand={"MGM": 50 * K, "WYNN": 200 * K})
# 10 equal ratios, name order: MGM first gets 200k, WYNN gets the 50k left
case("partial_fill_by_name", [R("MGM", 200 * K), R("WYNN", 200 * K)],
     params=prm(gross_cap_usd=250 * K, neutral_tol=1.0), hand={"MGM": 200 * K, "WYNN": 50 * K})
# 11 MGM holds 50k (ratio .25) so WYNN (0) goes first even though M < W alphabetically.
#    used 50k, room 200k: WYNN +200k takes it all, MGM +150k gets nothing
case("least_allocated_beats_name", [R("MGM", 200 * K, 50 * K), R("WYNN", 200 * K, 0)],
     params=prm(gross_cap_usd=250 * K, neutral_tol=1.0), hand={"MGM": 50 * K, "WYNN": 200 * K})
# 12 RRR flips from +100k to -50k; room is plentiful. MGM +50k balances it
case("flip_with_room", [R("MGM", 50 * K), R("RRR", -50 * K, 100 * K)],
     hand={"MGM": 50 * K, "RRR": -50 * K}, hand_orders={"MGM": 50 * K, "RRR": -150 * K})
# 13 flip with no room: MGM keeps 100k, cap 100k, RRR goes to zero and cannot go short
case("flip_no_room", [R("MGM", 100 * K, 100 * K), R("RRR", -60 * K, 60 * K)],
     params=prm(gross_cap_usd=100 * K, neutral_tol=1.0),
     hand={"MGM": 100 * K, "RRR": 0}, hand_orders={"MGM": 0, "RRR": -60 * K})
# 14 flip frees its room. After decreases used 0, room 200k. MGM (ratio 0) +150k, RRR (ratio .75)
#    wants +150k from -150k but only 50k is left -> +50k; order 200k exactly equals the cap
case("flip_then_partial", [R("MGM", 150 * K), R("RRR", 150 * K, -150 * K)],
     params=prm(gross_cap_usd=200 * K, neutral_tol=1.0),
     hand={"MGM": 150 * K, "RRR": 50 * K}, hand_orders={"MGM": 150 * K, "RRR": 200 * K})
# 15 limit 0: wish clipped to 0, the old 80k position is closed
case("limit_zero_forces_flat", [R("MGM", 100 * K, 80 * K, lim=0), R("RRR", -100 * K, -80 * K, lim=0)],
     hand={"MGM": 0, "RRR": 0}, hand_orders={"MGM": -80 * K, "RRR": 80 * K})
# 16 position 150k is above a limit of 100k: it shrinks to 100k
case("current_above_limit_shrinks", [R("MGM", 150 * K, 150 * K, lim=100 * K), R("RRR", -100 * K, -100 * K, lim=100 * K)],
     hand={"MGM": 100 * K, "RRR": -100 * K}, hand_orders={"MGM": -50 * K, "RRR": 0})
# 17 long 400k vs short 200k: long side x 0.5
case("neutral_long_larger", [R("MGM", 200 * K), R("WYNN", 200 * K), R("RRR", -100 * K), R("BYD", -100 * K)],
     hand={"MGM": 100 * K, "WYNN": 100 * K, "RRR": -100 * K, "BYD": -100 * K})
# 18 short side x 0.5
case("neutral_short_larger", [R("MGM", 100 * K), R("WYNN", 100 * K), R("RRR", -200 * K), R("BYD", -200 * K)],
     hand={"MGM": 100 * K, "WYNN": 100 * K, "RRR": -100 * K, "BYD": -100 * K})
# 19 long 210k vs short 200k: diff 10k < 5% of 410k -> untouched
case("neutral_inside_tolerance", [R("MGM", 110 * K), R("WYNN", 100 * K), R("RRR", -100 * K), R("BYD", -100 * K)],
     hand={"MGM": 110 * K, "WYNN": 100 * K, "RRR": -100 * K, "BYD": -100 * K})
# 20 tol .25: long 125k short 75k -> diff 50k equals 25% of 200k exactly -> NOT "more than" -> untouched
case("neutral_exact_boundary_no_scale", [R("MGM", 125 * K), R("RRR", -75 * K)],
     params=prm(neutral_tol=0.25), hand={"MGM": 125 * K, "RRR": -75 * K})
# 21 tol .25: long 150k short 50k -> diff 100k > 50k -> long x 1/3 = 50k
case("neutral_just_over_boundary", [R("MGM", 150 * K), R("RRR", -50 * K)],
     params=prm(neutral_tol=0.25), hand={"MGM": 50 * K, "RRR": -50 * K})
# 22 tol 1 switches the rule off: long-only book stays
case("neutral_disabled_long_only", [R("MGM", 100 * K), R("WYNN", 100 * K)],
     params=prm(neutral_tol=1.0), hand={"MGM": 100 * K, "WYNN": 100 * K})
# 23 default tol with a long-only book: short side 0, so the long side is scaled to 0
case("long_only_default_tol_flattens", [R("MGM", 100 * K), R("WYNN", 100 * K)],
     hand={"MGM": 0, "WYNN": 0})
# 24 single stock, same thing
case("single_stock_default_flattens", [R("MGM", 100 * K)], hand={"MGM": 0})
# 25 cap 0: no increase possible, a decrease still is (MGM 50k -> 20k)
case("gross_cap_zero", [R("MGM", 20 * K, 50 * K), R("WYNN", 100 * K)],
     params=prm(gross_cap_usd=0.0, neutral_tol=1.0), hand={"MGM": 20 * K, "WYNN": 0})
# 26 already above the cap (150k held, cap 100k): room is negative -> no increase, no forced sale
case("room_negative_no_increase", [R("MGM", 150 * K, 150 * K), R("WYNN", 50 * K)],
     params=prm(gross_cap_usd=100 * K, neutral_tol=1.0), hand={"MGM": 150 * K, "WYNN": 0})
# 27 MGM shrinks 200k -> 100k, which frees the room WYNN uses: cap 300k, used 100+100, room 100k
case("decrease_frees_room", [R("MGM", 100 * K, 200 * K), R("WYNN", 200 * K, 100 * K)],
     params=prm(gross_cap_usd=300 * K, neutral_tol=1.0), hand={"MGM": 100 * K, "WYNN": 200 * K})
# 28 hour volume 1M -> orders capped at 50k either way
case("order_clip_positive_and_negative",
     [R("MGM", 100 * K, hv=1e6), R("WYNN", 100 * K, hv=1e6), R("RRR", -100 * K, hv=1e6), R("BYD", -100 * K, hv=1e6)],
     hand={"MGM": 100 * K, "WYNN": 100 * K, "RRR": -100 * K, "BYD": -100 * K},
     hand_orders={"MGM": 50 * K, "WYNN": 50 * K, "RRR": -50 * K, "BYD": -50 * K})
# 29 no volume this hour: no orders at all
case("hv_zero_orders_zero", [R("MGM", 100 * K, hv=0), R("RRR", -100 * K, hv=0)],
     hand={"MGM": 100 * K, "RRR": -100 * K}, hand_orders={"MGM": 0, "RRR": 0})
# 30 order exactly equal to the cap (200k)
case("order_equals_cap_exactly", [R("MGM", 200 * K), R("RRR", -200 * K)],
     hand={"MGM": 200 * K, "RRR": -200 * K}, hand_orders={"MGM": 200 * K, "RRR": -200 * K})
# 31 equal nonzero ratios .5: BYD (name first) +50k, then MGM gets the last 50k of 100k wanted.
#    cap 250k, used 150k -> room 100k
case("tie_ratio_nonzero_by_name",
     [R("MGM", 200 * K, 100 * K, lim=200 * K), R("BYD", -100 * K, -50 * K, lim=100 * K)],
     params=prm(gross_cap_usd=250 * K, neutral_tol=1.0), hand={"MGM": 150 * K, "BYD": -100 * K})
# 32 large dollars
case("big_dollars", [R("MGM", 5e8, lim=1e9, hv=1e10), R("RRR", -5e8, lim=1e9, hv=1e10)],
     params=prm(gross_cap_usd=5e9), hand={"MGM": 5e8, "RRR": -5e8}, hand_orders={"MGM": 5e8, "RRR": -5e8})
# 33 awkward decimals (no hand numbers: this one is for the exact-bits check)
case("awkward_floats_no_scale",
     [R("MGM", 12345.678, 0.1, 20000.5, 123456.789), R("WYNN", 23456.789, 0.2, 30000.25, 1e6),
      R("RRR", -17000.123, -0.3, 25000.5, 98765.4321), R("BYD", -18802.344, 0.0, 40000.0, 55555.5)])
# 34 awkward decimals with neutral scaling
case("awkward_floats_neutral_scale",
     [R("MGM", 90000.3, 1234.5, 100 * K, 3.3e6), R("WYNN", 70000.7, 17.25, 100 * K, 2.2e6),
      R("RRR", -50000.1, -3000.7, 100 * K, 1.1e6), R("BYD", -20000.9, 0.01, 100 * K, 9.9e5)])
# 35 -0.0 inputs must not print "-0"
case("negative_zero_net", [R("MGM", -0.0, 0.0), R("RRR", -0.0, -0.0)],
     hand={"MGM": 0, "RRR": 0}, hand_orders={"MGM": 0, "RRR": 0})
# 36 BYD flips +30k -> -80k wish; cap 100k, MGM holds 60k, used 60k, room 40k -> BYD -40k
case("flip_partial_room", [R("MGM", 60 * K, 60 * K), R("BYD", -80 * K, 30 * K)],
     params=prm(gross_cap_usd=100 * K, neutral_tol=1.0),
     hand={"MGM": 60 * K, "BYD": -40 * K}, hand_orders={"MGM": 0, "BYD": -70 * K})
# 37 six stocks (names AAA..FFF), cap 400k, limit 100k, tol 1. After decreases:
#    AAA 0, BBB 50k, CCC -80k, DDD 0, EEE 0, FFF 100k -> used 230k, room 170k.
#    order by ratio: AAA 0, EEE .3, BBB .5, CCC .8. AAA +100k (room 70k), EEE +60k (room 10k),
#    BBB wants +50k, gets 10k -> 60k, CCC gets 0 -> stays -80k
case("six_stocks_mixed",
     [R("AAA", 100 * K, 0, 100 * K), R("BBB", 100 * K, 50 * K, 100 * K), R("CCC", -100 * K, -80 * K, 100 * K),
      R("DDD", 0, 90 * K, 100 * K), R("EEE", 60 * K, -30 * K, 100 * K), R("FFF", 100 * K, 100 * K, 100 * K)],
     params=prm(gross_cap_usd=400 * K, neutral_tol=1.0),
     hand={"AAA": 100 * K, "BBB": 60 * K, "CCC": -80 * K, "DDD": 0, "EEE": 60 * K, "FFF": 100 * K})
# 38 nothing wanted, nothing held
case("all_zero", [R("MGM", 0), R("WYNN", 0), R("RRR", 0), R("BYD", 0)],
     hand={"MGM": 0, "WYNN": 0, "RRR": 0, "BYD": 0}, hand_orders={"MGM": 0, "WYNN": 0, "RRR": 0, "BYD": 0})
# 39 the increase is exactly the room (200k): fully served, next stock gets nothing
case("increase_exactly_equals_room", [R("MGM", 200 * K), R("WYNN", 200 * K)],
     params=prm(gross_cap_usd=200 * K, neutral_tol=1.0), hand={"MGM": 200 * K, "WYNN": 0})
# 40 wish equals holding: no change, no order
case("target_equals_current_no_order", [R("MGM", 80 * K, 80 * K), R("RRR", -80 * K, -80 * K)],
     hand={"MGM": 80 * K, "RRR": -80 * K}, hand_orders={"MGM": 0, "RRR": 0})
# 41 one grows, one shrinks, all inside the cap; used 350k, room 450k; orders +50k -50k 0 0
case("grow_and_shrink_inside_cap",
     [R("MGM", 150 * K, 100 * K), R("WYNN", 50 * K, 100 * K), R("RRR", -150 * K, -150 * K), R("BYD", -50 * K, -50 * K)],
     hand={"MGM": 150 * K, "WYNN": 50 * K, "RRR": -150 * K, "BYD": -50 * K},
     hand_orders={"MGM": 50 * K, "WYNN": -50 * K, "RRR": 0, "BYD": 0})
# 42 cap 150k: BYD (name first) takes 100k, MGM the last 50k, RRR and WYNN nothing
case("room_short_on_short_side_first",
     [R("MGM", 100 * K), R("WYNN", 100 * K), R("RRR", -100 * K), R("BYD", -100 * K)],
     params=prm(gross_cap_usd=150 * K, neutral_tol=1.0),
     hand={"MGM": 50 * K, "WYNN": 0, "RRR": 0, "BYD": -100 * K})


# ---------------------------------------------------------------------------------------
# Running the C++ program
# ---------------------------------------------------------------------------------------
def write_steps(path, steps, newline="\n"):
    """steps = list of (step_id, rows). Rows of different steps may already be interleaved:
    pass a flat list of (step_id, stock, net, cur, lim, hv) with write_flat instead."""
    flat = [(sid,) + r for sid, rows in steps for r in rows]
    write_flat(path, flat, newline)


def write_flat(path, flat, newline="\n"):
    with open(path, "w", newline="") as f:
        f.write("step_id,stock,net_usd,current_usd,limit_usd,hour_usd_volume_now" + newline)
        for sid, stock, net, cur, lim, hv in flat:
            f.write(f"{sid},{stock},{net!r},{cur!r},{lim!r},{hv!r}{newline}")


def write_params(path, params):
    with open(path, "w", newline="") as f:
        f.write("key,value\n")
        for k, v in params.items():
            f.write(f"{k},{v!r}\n")


def child_cpu_seconds(proc):
    """CPU seconds (user + kernel) used by a finished child process, or None if unavailable."""
    try:
        import ctypes
        from ctypes import wintypes
        t = [wintypes.FILETIME() for _ in range(4)]
        ok = ctypes.windll.kernel32.GetProcessTimes(wintypes.HANDLE(int(proc._handle)), *[ctypes.byref(x) for x in t])
        if not ok:
            return None
        ticks = lambda ft: ((ft.dwHighDateTime << 32) | ft.dwLowDateTime) / 1e7
        return ticks(t[2]) + ticks(t[3])
    except Exception:
        return None


LAST_CPU = {"secs": None}


def run_exe(steps_path, params_path, out_path):
    """Runs the C++ program; returns (completed process, wall seconds). CPU seconds -> LAST_CPU."""
    t0 = time.perf_counter()
    p = subprocess.Popen([str(EXE), "inventory", "--steps", str(steps_path), "--params", str(params_path),
                          "--out", str(out_path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    stdout, stderr = p.communicate()
    wall = time.perf_counter() - t0
    LAST_CPU["secs"] = child_cpu_seconds(p)
    return subprocess.CompletedProcess(p.args, p.returncode, stdout, stderr), wall


def read_out(path):
    """Returns {(step_id, stock): (target, order)}, plus the raw text."""
    text = Path(path).read_text()
    lines = text.split("\n")
    assert lines[0] == "step_id,stock,target_usd,order_usd", lines[0]
    res = {}
    for ln in lines[1:]:
        if not ln:
            continue
        sid, stock, tg, od = ln.split(",")
        res[(sid, stock)] = (float(tg), float(od))
    return res, text


fails = []


def check(cond, msg):
    if not cond:
        fails.append(msg)
        print("FAIL:", msg)


def exact_equal(a, b):
    return a == b and math.copysign(1.0, a) == math.copysign(1.0, b) or (a == 0.0 and b == 0.0)


def test_hand_checked():
    # (a) the reference reproduces the hand-worked numbers
    for c in CASES:
        ref = ref_step(c["rows"], c["params"])
        if c["hand"] is not None:
            for s, v in c["hand"].items():
                check(math.isclose(ref[s][0], v, rel_tol=1e-12, abs_tol=1e-6),
                      f"hand target {c['name']} {s}: reference {ref[s][0]!r} vs hand {v!r}")
        if c["hand_orders"] is not None:
            for s, v in c["hand_orders"].items():
                check(math.isclose(ref[s][1], v, rel_tol=1e-12, abs_tol=1e-6),
                      f"hand order {c['name']} {s}: reference {ref[s][1]!r} vs hand {v!r}")
    print(f"reference vs hand numbers: {len(CASES)} cases, "
          f"{sum(1 for c in CASES if c['hand'] is not None)} with hand targets, "
          f"{sum(1 for c in CASES if c['hand_orders'] is not None)} with hand orders")

    # (b) C++ vs reference, one run per case (own params file each time)
    for i, c in enumerate(CASES):
        sp, pp, op = WORK / f"case{i}_steps.csv", WORK / f"case{i}_params.csv", WORK / f"case{i}_out.csv"
        write_steps(sp, [("s1", c["rows"])])
        write_params(pp, c["params"])
        r, _ = run_exe(sp, pp, op)
        check(r.returncode == 0, f"{c['name']}: exit code {r.returncode} {r.stderr.strip()}")
        if r.returncode:
            continue
        got, text = read_out(op)
        ref = ref_step(c["rows"], c["params"])
        check("-0," not in text and "-0\n" not in text, f"{c['name']}: output contains -0")
        for s, (tg, od) in ref.items():
            gt, go = got[("s1", s)]
            check(exact_equal(gt, tg) and exact_equal(go, od),
                  f"{c['name']} {s}: C++ ({gt!r},{go!r}) vs reference ({tg!r},{od!r})")
        check([k[1] for k in got] == [r_[0] for r_ in c["rows"]], f"{c['name']}: row order changed")
    print(f"C++ vs reference, case by case: {len(CASES)} cases done")

    # (c) cases with the same params go into ONE file with their rows mixed together
    rng = random.Random(7)
    groups = {}
    for i, c in enumerate(CASES):
        groups.setdefault(tuple(sorted(c["params"].items())), []).append((i, c))
    for gi, (key, members) in enumerate(groups.items()):
        pending = {f"c{i}": list(c["rows"]) for i, c in members}
        flat = []
        while any(pending.values()):          # take the next row of a random step each time
            sid = rng.choice([k for k, v in pending.items() if v])
            flat.append((sid,) + pending[sid].pop(0))
        sp, pp, op = WORK / f"mix{gi}_steps.csv", WORK / f"mix{gi}_params.csv", WORK / f"mix{gi}_out.csv"
        write_flat(sp, flat)
        write_params(pp, dict(key))
        r, _ = run_exe(sp, pp, op)
        check(r.returncode == 0, f"mixed run {gi}: {r.stderr.strip()}")
        if r.returncode:
            continue
        got, _ = read_out(op)
        for i, c in members:
            ref = ref_step(c["rows"], c["params"])
            for s, (tg, od) in ref.items():
                gt, go = got[(f"c{i}", s)]
                check(exact_equal(gt, tg) and exact_equal(go, od), f"mixed run, {c['name']} {s}")
    print(f"C++ vs reference, rows of many steps mixed: {len(groups)} files done")

    # (d) a file with Windows line endings (CRLF) gives the same answers
    c = CASES[5]
    sp, pp, op = WORK / "crlf_steps.csv", WORK / "crlf_params.csv", WORK / "crlf_out.csv"
    write_steps(sp, [("s1", c["rows"])], newline="\r\n")
    write_params(pp, c["params"])
    r, _ = run_exe(sp, pp, op)
    check(r.returncode == 0, "CRLF file failed")
    got, _ = read_out(op)
    ref = ref_step(c["rows"], c["params"])
    check(all(exact_equal(got[("s1", s)][0], v[0]) for s, v in ref.items()), "CRLF file: different numbers")
    print("CRLF input: ok")


# ---------------------------------------------------------------------------------------
# Random steps (fuzz and speed test)
# ---------------------------------------------------------------------------------------
STOCKS = ["MGM", "WYNN", "RRR", "BYD"]


def random_flat(n_steps, seed, ragged=True):
    """Random rows: many exact ties and round numbers on purpose; some steps have 2 or 3 stocks."""
    rng = random.Random(seed)
    flat = []
    for sid in range(n_steps):
        k = rng.choice([2, 3, 4, 4, 4, 4]) if ragged else 4
        names = rng.sample(STOCKS, k)
        for s in names:
            quant = rng.random() < 0.5            # round to whole thousands: ties and boundaries
            lim = rng.uniform(0, 300 * K) if rng.random() > 0.03 else 0.0
            net = rng.uniform(-350 * K, 350 * K) if rng.random() > 0.15 else 0.0
            cur = rng.uniform(-250 * K, 250 * K) if rng.random() > 0.35 else 0.0
            hv = rng.uniform(0.5e6, 5e6) if rng.random() > 0.02 else 0.0
            if quant:
                lim, net, cur = round(lim, -3), round(net, -3), round(cur, -3)
            flat.append((f"t{sid}", s, net, cur, lim, hv))
    return flat


def compare_random(flat, params, label):
    sp, pp, op = WORK / f"{label}_steps.csv", WORK / f"{label}_params.csv", WORK / f"{label}_out.csv"
    write_flat(sp, flat)
    write_params(pp, params)
    r, secs = run_exe(sp, pp, op)
    check(r.returncode == 0, f"{label}: {r.stderr.strip()}")
    if r.returncode:
        return secs, 0
    got, _ = read_out(op)
    by_step = {}
    for sid, *rest in flat:
        by_step.setdefault(sid, []).append(tuple(rest))
    bad = 0
    for sid, rows in by_step.items():
        ref = ref_step(rows, params)
        for s, (tg, od) in ref.items():
            gt, go = got[(sid, s)]
            if not (exact_equal(gt, tg) and exact_equal(go, od)):
                bad += 1
                if bad <= 3:
                    print(f"  mismatch {label} {sid} {s}: C++ ({gt!r},{go!r}) vs ref ({tg!r},{od!r})")
    check(bad == 0, f"{label}: {bad} rows differ from the reference")
    check(len(got) == len(flat), f"{label}: {len(got)} output rows for {len(flat)} input rows")
    return secs, bad


def test_fuzz():
    rng = random.Random(11)
    total, n_sets = 0, 0
    for cap in (0.0, 1e5, 3e5, 8e5, 2e6):
        for tol in (0.0, 0.05, 0.25, 1.0):
            for part in (0.0, 0.01, 0.05, 0.2):
                if rng.random() < 0.55:
                    continue
                flat = random_flat(1500, seed=rng.randrange(10**9))
                params = {"gross_cap_usd": cap, "part_cap": part, "neutral_tol": tol}
                if rng.random() < 0.5:                       # half of the sets name py_sum explicitly
                    params["py_sum"] = rng.choice([0, 1])
                _, bad = compare_random(flat, params, "fuzz")
                total += len(flat)
                n_sets += 1
    print(f"fuzz: {n_sets} parameter sets, {total} rows, exact comparison done")
    # the two sum modes really differ somewhere, so the py_sum switch is being tested
    flat = random_flat(4000, seed=99)
    by_step = {}
    for sid, *rest in flat:
        by_step.setdefault(sid, []).append(tuple(rest))
    differ = 0
    for rows in by_step.values():
        a = ref_step(rows, dict(DEFAULT, py_sum=0))
        b = ref_step(rows, dict(DEFAULT, py_sum=1))
        differ += sum(1 for s in a if a[s] != b[s])
    check(differ > 0, "py_sum 0 and 1 never differ: the mode test has no power")
    print(f"fuzz: py_sum=0 and py_sum=1 give different numbers in {differ} of {len(flat)} rows (so both modes are exercised)")


def test_errors():
    good_steps, good_params = WORK / "e_steps.csv", WORK / "e_params.csv"
    write_steps(good_steps, [("s1", [R("MGM", 1), R("RRR", -1)])])
    write_params(good_params, DEFAULT)
    out = WORK / "e_out.csv"

    def expect_fail(name, steps=None, params=None, outp=None, extra=None):
        args = [str(EXE), "inventory", "--steps", str(steps or good_steps), "--params", str(params or good_params),
                "--out", str(outp or out)] + (extra or [])
        r = subprocess.run(args, capture_output=True, text=True)
        check(r.returncode != 0 and "Error:" in r.stderr, f"error case '{name}': exit {r.returncode}, stderr '{r.stderr.strip()}'")

    def bad_file(name, text):
        p = WORK / f"bad_{name}.csv"
        p.write_text(text)
        return p

    hdr = "step_id,stock,net_usd,current_usd,limit_usd,hour_usd_volume_now\n"
    expect_fail("missing steps file", steps=WORK / "no_such_file.csv")
    expect_fail("missing params file", params=WORK / "no_such_params.csv")
    expect_fail("output folder does not exist", outp=WORK / "no_such_dir" / "o.csv")
    expect_fail("unknown flag", extra=["--typo", "1"])
    expect_fail("text in number cell", steps=bad_file("text", hdr + "s1,MGM,abc,0,1,1\n"))
    expect_fail("empty number cell", steps=bad_file("empty", hdr + "s1,MGM,,0,1,1\n"))
    expect_fail("nan number", steps=bad_file("nan", hdr + "s1,MGM,nan,0,1,1\n"))
    expect_fail("inf number", steps=bad_file("inf", hdr + "s1,MGM,inf,0,1,1\n"))
    expect_fail("negative limit", steps=bad_file("neglim", hdr + "s1,MGM,1,0,-1,1\n"))
    expect_fail("negative volume", steps=bad_file("negvol", hdr + "s1,MGM,1,0,1,-1\n"))
    expect_fail("ragged row", steps=bad_file("ragged", hdr + "s1,MGM,1,0,1\n"))
    expect_fail("missing column", steps=bad_file("nocol", "step_id,stock,net_usd\ns1,MGM,1\n"))
    expect_fail("duplicate stock in a step", steps=bad_file("dup", hdr + "s1,MGM,1,0,1,1\ns1,MGM,2,0,1,1\n"))
    expect_fail("empty steps file", steps=bad_file("emptyfile", ""))
    expect_fail("params key missing", params=bad_file("pmiss", "key,value\ngross_cap_usd,1\npart_cap,0.05\n"))
    expect_fail("params key repeated", params=bad_file("pdup", "key,value\ngross_cap_usd,1\ngross_cap_usd,2\npart_cap,1\nneutral_tol,1\n"))
    expect_fail("params negative", params=bad_file("pneg", "key,value\ngross_cap_usd,1\npart_cap,-0.05\nneutral_tol,1\n"))
    expect_fail("params py_sum not 0/1", params=bad_file("psum", "key,value\ngross_cap_usd,1\npart_cap,1\nneutral_tol,1\npy_sum,2\n"))
    expect_fail("params wrong header", params=bad_file("phdr", "k,v\ngross_cap_usd,1\npart_cap,1\nneutral_tol,1\n"))
    # header-only steps file is fine: header-only output, exit 0
    p = bad_file("headeronly", hdr)
    r, _ = run_exe(p, good_params, out)
    check(r.returncode == 0 and Path(out).read_text() == "step_id,stock,target_usd,order_usd\n", "header-only steps file")
    # a file that cannot be written to a full disk cannot be simulated here; a non-existent folder is the stand-in
    print("error cases: done")


def test_speed():
    n_steps = 250_000
    t0 = time.perf_counter()
    flat = random_flat(n_steps, seed=2026, ragged=False)
    print(f"speed: made {len(flat):,} random rows in {time.perf_counter() - t0:.1f}s")
    secs, bad = compare_random(flat, DEFAULT, "speed")
    cpu = LAST_CPU["secs"]
    size_mb = (WORK / "speed_steps.csv").stat().st_size / 1e6
    cpu_txt = f", {cpu:.2f}s CPU ({len(flat) / cpu:,.0f} rows/s)" if cpu else ""
    print(f"speed: C++ inventory on {len(flat):,} rows ({n_steps:,} steps x 4 stocks, input {size_mb:.0f} MB, "
          f"read + allocate + write) took {secs:.2f}s wall{cpu_txt}; rows differing from the Python reference: {bad}")
    t0 = time.perf_counter()
    by_step = {}
    for sid, *rest in flat:
        by_step.setdefault(sid, []).append(tuple(rest))
    for rows in by_step.values():
        ref_step(rows, DEFAULT)
    py_secs = time.perf_counter() - t0
    print(f"speed: the Python reference alone (no file reading or writing) took {py_secs:.2f}s -> C++ with file I/O is "
          f"{py_secs / secs:.1f}x faster in wall time (the machine is busy with other jobs, so times vary)")
    return secs, bad


if __name__ == "__main__":
    if not EXE.exists():
        sys.exit(f"build first: bash cpp/ml_trainer/build.sh   ({EXE} is missing)")
    assert len(CASES) >= 40, len(CASES)
    test_hand_checked()
    test_fuzz()
    test_errors()
    test_speed()
    if fails:
        print(f"\n{len(fails)} CHECK(S) FAILED")
        sys.exit(1)
    print(f"\nALL OK: {len(CASES)} toy cases, fuzz, error cases and speed test passed with exact agreement")
