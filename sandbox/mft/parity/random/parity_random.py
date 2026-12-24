"""
parity_random.py -- random parity test: Python src/bot/inventory.py (allocate + orders) against the
C++ subcommand `ml_trainer inventory` (contract C1 / C2).

Plain words
  * We make many random "steps". One step = a few stocks, each with the five numbers the C++
    program reads (net_usd, current_usd, limit_usd, hour_usd_volume_now) -- see contract C2.
  * Python side: inventory.allocate(net, current, limits, params) then inventory.orders(...).
  * C++ side: one `ml_trainer inventory` run per params set over all its steps.
  * We compare target_usd and order_usd for every row. The pass rule is BIT-EXACT equality (which
    is stricter than the contract's 1e-9); a mismatch that is still inside 1e-9 is reported
    separately as "within tolerance".
  * If anything differs, shrink() cuts the failing step down to a minimal case (fewest stocks,
    simplest numbers) that still differs, and the report prints it.

The steps deliberately include the nasty cases: zero limits, zero volume, decreases only, sign flips,
room that runs out in the middle of the serving order, exact ties (served by stock name), exact
"room == request" and neutrality-at-the-tolerance edges, mixed magnitudes (where the compensated
sum of CPython 3.12+ differs from a plain loop), -0.0 inputs, stocks held but with no signal.

Run (from the project root):
    python sandbox/mft/parity/random/parity_random.py [--steps 20000] [--seed 20261004] [--out DIR]
Files written to DIR (default: this folder): steps_<set>.csv, params_<set>.csv, cpp_<set>.csv,
py_<set>.csv for each params set, plus report.json and report.txt.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]                       # .../sandbox/mft/parity/random -> project root
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src  # noqa: E402,F401  (project rule: every python process imports src first)
from src.bot import inventory as inv  # noqa: E402

_BUILD = ROOT / "cpp" / "ml_trainer" / "build"            # a CMake build on Linux / macOS may be called ml_trainer
SHARED_EXE = max((f for f in (_BUILD / "ml_trainer.exe", _BUILD / "ml_trainer") if f.is_file()), key=lambda f: f.stat().st_mtime,
                 default=_BUILD / "ml_trainer.exe")
CPP_SRC = ROOT / "cpp" / "ml_trainer" / "src"
# the C++ files that decide the behaviour of the `inventory` subcommand
RELEVANT_SOURCES = ["cmd_inventory.cpp", "cmd_inventory.hpp", "cli_utils.cpp", "cli_utils.hpp", "main.cpp"]

TOL = 1e-9                                   # contract tolerance (relative to max(1, |value|))
# CPython >= 3.12 sums floats with compensation; the C++ copies that unless py_sum = 0
PY_SUM = 1 if sys.version_info >= (3, 12) else 0

# (name, params). Every params set gets the same share of steps.
PARAM_SETS = [
    ("default",      {"gross_cap_usd": 800000.0, "part_cap": 0.05, "neutral_tol": 0.05}),
    ("neutral_off",  {"gross_cap_usd": 800000.0, "part_cap": 0.05, "neutral_tol": 1.0}),
    ("neutral_zero", {"gross_cap_usd": 800000.0, "part_cap": 0.05, "neutral_tol": 0.0}),
    ("tight_gross",  {"gross_cap_usd": 150000.0, "part_cap": 0.05, "neutral_tol": 0.05}),
    ("huge_gross",   {"gross_cap_usd": 1e12,     "part_cap": 0.05, "neutral_tol": 0.05}),
    ("zero_gross",   {"gross_cap_usd": 0.0,      "part_cap": 0.05, "neutral_tol": 0.05}),
    ("part_cap_1",   {"gross_cap_usd": 800000.0, "part_cap": 1.0,  "neutral_tol": 0.2}),
    ("part_cap_0",   {"gross_cap_usd": 800000.0, "part_cap": 0.0,  "neutral_tol": 0.05}),
]

POOL = ["MGM", "WYNN", "RRR", "BYD"]
EXTRA_NAMES = ["LVS", "CZR", "PENN", "DKNG", "aaa", "Zed", "MGM2", "x", "Éa"]   # one non-ASCII name


# ---------------------------------------------------------------------------------------------
# The C++ program: use a private copy of the shared build (so another job rebuilding the shared
# file in the middle of our run cannot break us); rebuild from the current sources if it is stale.
# ---------------------------------------------------------------------------------------------
def prepare_exe(work_dir, exe=None):
    """Returns (path of the exe to use, dict describing where it came from)."""
    work_dir = Path(work_dir)
    bin_dir = work_dir / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    private = bin_dir / "ml_trainer.exe"
    if exe is not None:
        how = "explicit --exe"
        shutil.copy2(exe, private)
    else:
        newest = max((CPP_SRC / n).stat().st_mtime for n in RELEVANT_SOURCES if (CPP_SRC / n).exists())
        fresh = SHARED_EXE.exists() and SHARED_EXE.stat().st_mtime >= newest
        if fresh:
            how = "copy of cpp/ml_trainer/build/ml_trainer.exe (newer than the inventory sources)"
            shutil.copy2(SHARED_EXE, private)
        else:
            # same flags as cpp/ml_trainer/build.sh, output into our private folder
            cmd = ["g++", "-O2", "-std=c++17", "-ffp-contract=off", "-fopenmp", "-Wall", "-Wextra", "-Wpedantic",
                   "-o", str(private)] + sorted(str(p) for p in CPP_SRC.glob("*.cpp"))
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
            if r.returncode != 0:
                if not SHARED_EXE.exists():
                    raise RuntimeError("no ml_trainer.exe and the rebuild failed:\n" + r.stderr[-2000:])
                how = "copy of the shared build (it is older than the sources and the rebuild failed)"
                shutil.copy2(SHARED_EXE, private)
            else:
                how = "built from the current sources with the build.sh flags"
    digest = hashlib.sha256(private.read_bytes()).hexdigest()[:16]
    return private, {"how": how, "sha256_16": digest, "size": private.stat().st_size}


# ---------------------------------------------------------------------------------------------
# Random step generation. A step is a list of rows [stock, net, current, limit, hour_volume].
# net / limit may be None = "this stock is held but has no signal / no limit entry" (Python gets the
# stock only in `current`; the C++ file gets net 0 and limit 0, which is what Python assumes).
# Extra (None) rows are always last, because Python sums net's stocks first, then extras.
# ---------------------------------------------------------------------------------------------
def sgn(r):
    return 1.0 if r.random() < 0.5 else -1.0


def val(r, lo, hi):
    """A non-negative float in [lo, hi]; often rounded to a coarse grid so exact equalities occur."""
    x = r.uniform(lo, hi)
    m = r.random()
    if m < 0.35:
        x = float(round(x))
    elif m < 0.55:
        x = float(round(x, -3))
    return max(x, 0.0)


def vol(r, scale):
    """An hourly dollar volume from 3% to 200x the scale (so the participation clip sometimes binds)."""
    x = scale * 10 ** r.uniform(-1.5, 2.3)
    return float(round(x, -3)) if r.random() < 0.3 else x


def pick_names(r, lo=1, hi=8):
    k = r.choices([1, 2, 3, 4, 5, 6, 8], weights=[6, 10, 14, 50, 8, 6, 6])[0]
    k = max(lo, min(hi, k))
    return r.sample(POOL, k) if k <= 4 else r.sample(POOL + EXTRA_NAMES, k)


def gen_generic(r, names, c):
    s_ = c["scale"]
    rows = []
    for s in names:
        lim = val(r, 0.01 * s_, 0.8 * s_)
        cur = 0.0 if r.random() < 0.3 else sgn(r) * val(r, 0.0, 1.3 * lim)
        net = 0.0 if r.random() < 0.1 else sgn(r) * val(r, 0.0, 1.6 * lim)
        rows.append([s, net, cur, lim, vol(r, s_)])
    return rows


def gen_zero_limit(r, names, c):
    rows = gen_generic(r, names, c)
    k = r.randint(1, len(rows))                      # at least one, sometimes every stock
    for row in r.sample(rows, k):
        row[3] = 0.0
    return rows


def gen_zero_volume(r, names, c):
    rows = gen_generic(r, names, c)
    k = r.randint(1, len(rows))
    for row in r.sample(rows, k):
        row[4] = 0.0
    return rows


def gen_all_decrease(r, names, c):
    s_ = c["scale"]
    rows = []
    for s in names:
        lim = val(r, 0.01 * s_, 0.8 * s_)
        cur = sgn(r) * max(val(r, 0.0, 1.2 * lim), 1.0)
        pick = r.random()
        net = 0.0 if pick < 0.2 else cur if pick < 0.4 else cur * r.random()       # same side, no bigger
        rows.append([s, net, cur, lim, vol(r, s_)])
    return rows


def gen_flip(r, names, c):
    s_ = c["scale"]
    rows = []
    for s in names:
        lim = max(val(r, 0.02 * s_, 0.8 * s_), 1.0)
        cur = sgn(r) * max(val(r, 0.01 * s_, 1.0 * s_), 1.0)
        if r.random() < 0.8:
            net = -math.copysign(val(r, 0.0, 1.5 * lim), cur)                   # opposite side
        else:
            net = math.copysign(val(r, 0.0, 1.5 * lim), cur)                    # same side (mixed step)
        rows.append([s, net, cur, lim, vol(r, s_)])
    return rows


def gen_room_short(r, names, c):
    """Big limits and big requests against the gross cap; sometimes the cap is already exceeded."""
    s_ = c["scale"]
    rows = []
    for s in names:
        lim = val(r, 0.3 * s_, 1.2 * s_)
        cur = 0.0 if r.random() < 0.4 else sgn(r) * val(r, 0.0, 0.6 * s_ if r.random() < 0.7 else 1.5 * s_)
        side = math.copysign(1.0, cur) if (cur != 0 and r.random() < 0.7) else sgn(r)
        net = side * lim * r.uniform(0.6, 1.5)
        rows.append([s, net, cur, lim, vol(r, s_)])
    return rows


def gen_ties(r, names, c):
    """Several stocks with the same |current| / limit; they must be served by stock name."""
    s_ = c["scale"]
    pattern = r.choice("abcd")
    base_l = max(val(r, 0.05 * s_, 0.5 * s_), 1.0)
    base_c = r.choice([0.0, 0.0, base_l * r.choice([0.25, 0.5]), val(r, 0.0, 0.9 * base_l)])
    rows = []
    for s in names:
        if pattern == "a":                                   # nobody holds anything: ratio 0 for all
            lim, cur = val(r, 0.05 * s_, 0.5 * s_) + 1.0, 0.0
        elif pattern == "b":                                 # same ratio k = 0.4 up to rounding
            lim = val(r, 0.05 * s_, 0.5 * s_) + 1.0
            cur = lim * 0.4
        elif pattern == "c":                                 # power-of-two scaling: bit-identical ratios
            p = 2.0 ** r.randint(0, 4)
            lim, cur = base_l * p, base_c * p
        else:                                                # identical limit and holding
            lim, cur = base_l, base_c
        side = 1.0 if (pattern == "d" or r.random() < 0.5) else -1.0
        cur = side * cur
        net = side * lim * r.uniform(1.0, 1.5)               # asks for at least the limit: clipped to it
        rows.append([s, net, cur, lim, vol(r, s_)])
    return rows


def gen_boundary(r, names, c):
    """Everything on an exact grid of u = gross/1000 so that 'request == room' (and +-1 unit) is exact."""
    g = c["gross"]
    if g <= 0 or len(names) > 8:
        return gen_generic(r, names, c)
    u = g / 1000.0
    n = len(names)
    levels = [r.randint(0, 100) for _ in range(n)]
    room_units = 1000 - sum(levels)
    want_total = room_units + r.choice([-1, 0, 0, 1])      # requests: one unit short, exact, one unit over
    want_total = max(want_total, n)
    cuts = sorted(r.sample(range(1, want_total), n - 1)) if n > 1 else []
    parts = [b - a for a, b in zip([0] + cuts, cuts + [want_total])]
    r.shuffle(parts)
    rows = []
    for s, a, q in zip(names, levels, parts):
        side = sgn(r)
        cur = side * a * u
        net = side * (a + q) * u
        lim = abs(net) if r.random() < 0.5 else 2 * abs(net)
        rows.append([s, net, cur, lim, 1e15])
    return rows


def gen_neutral_edge(r, names, c):
    """Long and short totals at the neutrality tolerance (+- a few ulps / small relative offsets)."""
    tol = c["tol"]
    if not (0.0 <= tol < 1.0) or len(names) < 2:
        return gen_generic(r, names, c)
    n_long = r.randint(1, len(names) - 1)
    longs, shorts = names[:n_long], names[n_long:]
    s_total = val(r, 0.02, 0.2) * c["scale"] + 10.0
    eps = r.choice([0.0, 2.2e-16, -2.2e-16, 1e-15, -1e-15, 1e-12, -1e-12, 1e-6, -1e-6, 1e-3, -1e-3])
    l_total = s_total * (1.0 + tol) / (1.0 - tol) * (1.0 + eps)

    def split(total, k):
        w = [r.uniform(0.2, 1.0) for _ in range(k)]
        return [total * x / sum(w) for x in w]
    rows = []
    for s, x in list(zip(longs, split(l_total, len(longs)))) + list(zip(shorts, split(s_total, len(shorts)))):
        sign = 1.0 if s in longs else -1.0
        rows.append([s, sign * x, 0.0, 2.0 * x, 1e15])
    r.shuffle(rows)
    return rows


def gen_extreme(r, names, c):
    """Mixed magnitudes (1e-14 .. 1e3 of the scale) and a few denormals: sums are sensitive to order."""
    s_ = c["scale"]
    rows = []
    for s in names:
        if r.random() < 0.1:
            lim = r.choice([5e-324, 1e-310, 1e-300, 2.2250738585072014e-308])
        else:
            lim = s_ * 10 ** r.uniform(-14, 1.5)
        cur = 0.0 if r.random() < 0.3 else sgn(r) * lim * r.uniform(0.0, 1.3)
        net = 0.0 if r.random() < 0.1 else sgn(r) * lim * r.uniform(0.0, 1.6)
        rows.append([s, net, cur, lim, s_ * 10 ** r.uniform(-5, 6)])
    return rows


def gen_extra_current(r, names, c):
    """Stocks that are held but have no signal and no limit: Python flattens them, C++ gets net=0, limit=0."""
    rows = gen_generic(r, names, c)
    taken = {x[0] for x in rows}
    free = [s for s in POOL + EXTRA_NAMES if s not in taken]
    for s in r.sample(free, min(r.randint(1, 2), len(free))):
        rows.append([s, None, sgn(r) * max(val(r, 0.0, 0.5 * c["scale"]), 1.0), None, vol(r, c["scale"])])
    return rows


def gen_neg_zero(r, names, c):
    """Signed zeros in every input column."""
    rows = gen_generic(r, names, c)
    for row in rows:
        for j in (1, 2, 3, 4):
            if r.random() < 0.3:
                row[j] = r.choice([0.0, -0.0])
    return rows


def gen_many(r, names, c):
    return gen_generic(r, r.sample(POOL + EXTRA_NAMES, r.randint(5, 13)), c)


KINDS = {  # name -> (generator, weight)
    "generic": (gen_generic, 22), "zero_limit": (gen_zero_limit, 8), "zero_volume": (gen_zero_volume, 6),
    "all_decrease": (gen_all_decrease, 8), "flip": (gen_flip, 10), "room_short": (gen_room_short, 12),
    "ties": (gen_ties, 8), "boundary": (gen_boundary, 7), "neutral_edge": (gen_neutral_edge, 6),
    "extreme": (gen_extreme, 6), "extra_current": (gen_extra_current, 4), "neg_zero": (gen_neg_zero, 2),
    "many_stocks": (gen_many, 2),
}


def hand_cases(c):
    """Hand-written edge cases (scaled by the params set's scale S). (name, rows)."""
    S, u = c["scale"], c["scale"] / 1000.0
    B = 1e15                                              # volume so large the participation clip never binds
    return [
        ("zero_limit_open", [["MGM", 0.3 * S, 0.0, 0.0, B]]),
        ("all_limits_zero_flatten", [["MGM", 0.3 * S, 0.2 * S, 0.0, B], ["WYNN", -0.3 * S, -0.2 * S, 0.0, B]]),
        ("zero_volume_all", [["MGM", 0.2 * S, 0.0, 0.5 * S, 0.0], ["WYNN", -0.2 * S, 0.0, 0.5 * S, 0.0]]),
        ("flip_no_room", [["MGM", -50 * u, 600 * u, 900 * u, B], ["WYNN", 400 * u, 500 * u, 900 * u, B]]),
        ("tie_by_name", [["MGM", 400 * u, 0.0, 400 * u, B], ["BYD", 400 * u, 0.0, 400 * u, B],
                         ["WYNN", 400 * u, 0.0, 400 * u, B], ["RRR", 400 * u, 0.0, 400 * u, B]]),
        ("ratio_not_abs", [["WYNN", 400 * u, 200 * u, 400 * u, B], ["RRR", 1000 * u, 300 * u, 3000 * u, B]]),
        ("room_equals_request", [["MGM", 500 * u, 300 * u, 900 * u, B], ["WYNN", -500 * u, -300 * u, 900 * u, B],
                                 ["RRR", 300 * u, 0.0, 900 * u, B], ["BYD", -300 * u, 0.0, 900 * u, B]]),
        ("room_one_unit_short", [["MGM", 500 * u, 300 * u, 900 * u, B], ["WYNN", -500 * u, -300 * u, 900 * u, B],
                                 ["RRR", 301 * u, 0.0, 900 * u, B], ["BYD", -300 * u, 0.0, 900 * u, B]]),
        ("over_cap_already", [["MGM", 900 * u, 800 * u, 900 * u, B], ["WYNN", -100 * u, -400 * u, 900 * u, B],
                              ["RRR", 300 * u, 0.0, 900 * u, B]]),
        ("hold_exact", [["MGM", 250 * u, 250 * u, 900 * u, B], ["WYNN", -250 * u, -250 * u, 900 * u, B]]),
        ("limit_fell_below_holding", [["MGM", 900 * u, 500 * u, 100 * u, B], ["WYNN", -900 * u, -500 * u, 100 * u, B]]),
        ("neutral_boundary", [["MGM", 105 * u, 0.0, 900 * u, B], ["WYNN", -95 * u, 0.0, 900 * u, B]]),
        ("long_only_single", [["MGM", 300 * u, 0.0, 900 * u, B]]),
        ("held_no_signal", [["MGM", 300 * u, 0.0, 900 * u, B], ["WYNN", -300 * u, 0.0, 900 * u, B],
                            ["RRR", None, 200 * u, None, B]]),
        ("negative_zeros", [["MGM", -0.0, -0.0, -0.0, -0.0], ["WYNN", 0.0, -0.0, 5 * u, B]]),
        ("denormal_limit_flip", [["MGM", -1.0, 100 * u, 5e-324, B], ["WYNN", 1.0, -100 * u, 5e-324, B]]),
        ("eight_stocks", [[s, (i + 1) * 50 * u * (1 if i % 2 == 0 else -1), 0.0, 900 * u, B]
                          for i, s in enumerate(POOL + EXTRA_NAMES[:4])]),
    ]


def make_steps(n_steps, seed, c, tag):
    """n_steps random steps + the hand cases for params set `c`. Returns list of (step_id, kind, rows)."""
    r = random.Random(f"{seed}/{tag}")
    kinds = list(KINDS)
    weights = [KINDS[k][1] for k in kinds]
    steps = []
    for name, rows in hand_cases(c):
        steps.append((f"{tag}-hand-{name}", "hand", rows))
    for i in range(n_steps):
        kind = r.choices(kinds, weights)[0]
        rows = KINDS[kind][0](r, pick_names(r), c)
        steps.append((f"{tag}-{i:05d}", kind, [list(x) for x in rows]))
    return steps


# ---------------------------------------------------------------------------------------------
# Python side and C++ side
# ---------------------------------------------------------------------------------------------
def py_inputs(rows):
    net = {x[0]: x[1] for x in rows if x[1] is not None}
    cur = {x[0]: x[2] for x in rows}
    lim = {x[0]: x[3] for x in rows if x[3] is not None}
    hv = {x[0]: x[4] for x in rows}
    return net, cur, lim, hv


def py_solve(rows, params):
    """[(target, order)] per row from src/bot/inventory.py (a missing order = 0.0)."""
    net, cur, lim, hv = py_inputs(rows)
    target = inv.allocate(net, cur, lim, params)
    order = {o["stock"]: o["usd"] for o in inv.orders(cur, target, hv, params)}
    return [(target[x[0]], order.get(x[0], 0.0)) for x in rows]


def coverage(rows, params):
    """Which allocation branches this step exercised (from inventory._allocate's diagnostics)."""
    flags = set()
    try:
        net, cur, lim, hv = py_inputs(rows)
        _t, info = inv._allocate(net, cur, lim, params)
        clipped, req, grants = info["clipped"], info["requests"], info["grants"]
        sign = inv._sign
        if not req:
            flags.add("decrease_only")
        for s in req:
            c, t = cur.get(s, 0.0), clipped[s]
            if c != 0 and sign(t) == -sign(c):
                flags.add("flip_request")
            if grants[s] == 0:
                flags.add("zero_grant(room_exhausted)")
            elif grants[s] < req[s]:
                flags.add("partial_grant(room_short)")
        if len(req) > 1:
            ratios = [abs(cur.get(s, 0.0)) / inv._clean(lim.get(s, 0.0)) for s in req]
            if len(set(ratios)) < len(ratios):
                flags.add("ratio_tie")
        if info["room_start"] < 0:
            flags.add("room_negative")
        if info["neutral_side_scaled"]:
            flags.add("neutral_scaled_" + info["neutral_side_scaled"])
        for x in rows:
            s = x[0]
            if x[3] == 0:
                flags.add("zero_limit")
            if x[4] == 0:
                flags.add("zero_volume")
            if x[1] is None:
                flags.add("held_no_signal")
            elif x[3] is not None and abs(x[1]) > x[3]:
                flags.add("net_clipped_to_limit")
            if abs(info["clipped"][s]) < abs(cur.get(s, 0.0)) and info["clipped"][s] != 0 \
                    and sign(info["clipped"][s]) == sign(cur.get(s, 0.0)):
                flags.add("decrease_partial")
            if abs(_t[s] - cur.get(s, 0.0)) > params["part_cap"] * x[4]:
                flags.add("order_capped_by_volume")
        if len(rows) == 1:
            flags.add("single_stock")
    except AttributeError:      # private helpers renamed by the inventory owner: coverage is optional
        pass
    return flags


def write_steps_csv(path, steps, interleave=False):
    """Writes steps; returns the list of (step index, row index) in the order the rows were written."""
    order = [(si, ri) for si, (_sid, _k, rows) in enumerate(steps) for ri in range(len(rows))]
    if interleave:   # row 0 of every step, then row 1 of every step ... (within a step the order is kept)
        order.sort(key=lambda t: (t[1], t[0]))
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write("step_id,stock,net_usd,current_usd,limit_usd,hour_usd_volume_now\n")
        for si, ri in order:
            sid, _k, rows = steps[si]
            s, net, cur, lim, hv = rows[ri]
            net = 0.0 if net is None else net
            lim = 0.0 if lim is None else lim
            f.write(f"{sid},{s},{net!r},{cur!r},{lim!r},{hv!r}\n")
    return order


def write_params_csv(path, params, py_sum=PY_SUM):
    with open(path, "w", newline="") as f:
        f.write("key,value\n")
        for k, v in params.items():
            f.write(f"{k},{v!r}\n")
        f.write(f"py_sum,{py_sum}\n")


def run_cpp(exe, steps, params, folder, tag, interleave=False, py_sum=PY_SUM):
    """Runs `ml_trainer inventory` on the steps; returns {(step index, row index): (target, order)}."""
    folder = Path(folder)
    sp, pp, op = folder / f"steps_{tag}.csv", folder / f"params_{tag}.csv", folder / f"cpp_{tag}.csv"
    order = write_steps_csv(sp, steps, interleave)
    write_params_csv(pp, params, py_sum)
    res = subprocess.run([str(exe), "inventory", "--steps", str(sp), "--params", str(pp), "--out", str(op)],
                         capture_output=True, text=True, timeout=900)
    if res.returncode != 0:
        raise RuntimeError(f"ml_trainer inventory failed (exit {res.returncode}): {res.stderr.strip()[:1500]}")
    with open(op, newline="", encoding="utf-8") as f:
        out = list(csv.reader(f))
    if out[0] != ["step_id", "stock", "target_usd", "order_usd"] or len(out) - 1 != len(order):
        raise RuntimeError(f"unexpected C++ output shape in {op}: header {out[0]}, {len(out) - 1} rows, expected {len(order)}")
    result = {}
    for (si, ri), row in zip(order, out[1:]):
        sid, _k, rows = steps[si]
        if row[0] != sid or row[1] != rows[ri][0]:
            raise RuntimeError(f"C++ output row out of order at step {sid}: got {row[:2]}")
        result[(si, ri)] = (float(row[2]), float(row[3]))
    return result


def bits(x):
    return struct.pack("<d", x)


def close(a, b):
    return abs(a - b) <= TOL * max(1.0, abs(a), abs(b))


def compare(steps, py_results, cpp_results):
    """Mismatch records. exact = bit-identical; 'within_tol' = differs but inside the contract's 1e-9."""
    bad = []
    for si, (sid, kind, rows) in enumerate(steps):
        for ri, (pv, cv) in enumerate(zip(py_results[si], [cpp_results[(si, j)] for j in range(len(rows))])):
            for field, a, b in (("target_usd", pv[0], cv[0]), ("order_usd", pv[1], cv[1])):
                if bits(a) != bits(b):
                    bad.append({"step_id": sid, "kind": kind, "stock": rows[ri][0], "field": field,
                                "python": repr(a), "cpp": repr(b), "within_tol": close(a, b)})
    return bad


# ---------------------------------------------------------------------------------------------
# Shrinking a failing step to a minimal case
# ---------------------------------------------------------------------------------------------
def shrink(rows, is_bad, max_checks=400):
    """Greedy: drop stocks, then replace numbers by simpler ones, as long as is_bad(rows) stays True."""
    rows = [list(x) for x in rows]
    checks = 0

    def bad(rs):
        nonlocal checks
        checks += 1
        return is_bad(rs)

    changed = True
    while changed and checks < max_checks:
        changed = False
        for i in range(len(rows) - 1, -1, -1):             # 1. fewer stocks
            if len(rows) > 1 and checks < max_checks:
                trial = rows[:i] + rows[i + 1:]
                if bad(trial):
                    rows, changed = trial, True
        for row in rows:                                    # 2. simpler numbers
            for j in (1, 2, 3, 4):
                x = row[j]
                if x is None:
                    continue
                for cand in (0.0, float(round(x, -3)), float(round(x)), float(f"{x:.3g}")):
                    if checks >= max_checks or bits(cand) == bits(x):
                        continue
                    old, row[j] = row[j], cand
                    if bad(rows):
                        changed = True
                        break
                    row[j] = old
    return rows, checks


def mismatch_in_one_step(rows, params, exe, folder, tag="shrink"):
    """True if C++ and Python differ on this single step (used as is_bad for shrink())."""
    steps = [("one", "shrink", [list(x) for x in rows])]
    cpp = run_cpp(exe, steps, params, folder, tag)
    return bool(compare(steps, [py_solve(rows, params)], cpp))


# ---------------------------------------------------------------------------------------------
# The whole run
# ---------------------------------------------------------------------------------------------
def run_all(n_steps=20000, seed=20261004, out_dir=HERE, exe=None, sensitivity=False, log=print):
    """Runs every params set. Returns the report dict (report['mismatches'] is empty on success)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    exe_path, exe_info = prepare_exe(out_dir, exe)
    log(f"C++ exe: {exe_info['how']} sha256[:16]={exe_info['sha256_16']}")
    per_set = [n_steps // len(PARAM_SETS) + (1 if i < n_steps % len(PARAM_SETS) else 0) for i in range(len(PARAM_SETS))]
    report = {"seed": seed, "python": sys.version.split()[0], "py_sum": PY_SUM, "exe": exe_info, "sets": [],
              "random_steps": 0, "hand_steps": 0, "rows": 0, "kinds": {}, "coverage": {}, "mismatches": [],
              "interleave_identical": None, "sensitivity_plain_sum_steps_differing": None}
    for (tag, params), n in zip(PARAM_SETS, per_set):
        c = {"scale": params["gross_cap_usd"] if params["gross_cap_usd"] > 0 else 100000.0,
             "gross": params["gross_cap_usd"], "tol": params["neutral_tol"], "part": params["part_cap"]}
        steps = make_steps(n, seed, c, tag)
        py = []
        for sid, kind, rows in steps:
            py.append(py_solve(rows, params))
            report["kinds"][kind] = report["kinds"].get(kind, 0) + 1
            for fl in coverage(rows, params):
                report["coverage"][fl] = report["coverage"].get(fl, 0) + 1
        cpp = run_cpp(exe_path, steps, params, out_dir, tag)
        bad = compare(steps, py, cpp)
        nrows = sum(len(s[2]) for s in steps)
        with open(out_dir / f"py_{tag}.csv", "w", newline="", encoding="utf-8") as f:
            f.write("step_id,stock,target_usd,order_usd\n")
            for (sid, _k, rows), res in zip(steps, py):
                for x, (t, o) in zip(rows, res):
                    f.write(f"{sid},{x[0]},{t!r},{o!r}\n")
        entry = {"set": tag, "params": params, "steps": len(steps), "rows": nrows, "mismatching_values": len(bad)}
        if tag == "default":      # same steps, rows interleaved across steps: the answers must not change
            cpp2 = run_cpp(exe_path, steps, params, out_dir, tag + "_interleaved", interleave=True)
            report["interleave_identical"] = all(bits(cpp[k][0]) == bits(cpp2[k][0]) and bits(cpp[k][1]) == bits(cpp2[k][1])
                                                 for k in cpp)
            if sensitivity:       # power check: a plain left-to-right sum in C++ should disagree on some steps
                cpp3 = run_cpp(exe_path, steps, params, out_dir, tag + "_plainsum", py_sum=0)
                bad3 = compare(steps, py, cpp3)
                report["sensitivity_plain_sum_steps_differing"] = len({b["step_id"] for b in bad3})
        report["sets"].append(entry)
        report["random_steps"] += n
        report["hand_steps"] += len(steps) - n
        report["rows"] += nrows
        report["mismatches"] += [dict(b, set=tag) for b in bad]
        log(f"  set {tag:13s} steps={len(steps):6d} rows={nrows:6d} mismatching values={len(bad)}")
        if bad:      # shrink the first failing step of this set to a minimal case
            first = next(s for s in steps if s[0] == bad[0]["step_id"])
            small, checks = shrink(first[2], lambda rs: mismatch_in_one_step(rs, params, exe_path, out_dir), 300)
            net, cur, lim, hv = py_inputs(small)
            pv = py_solve(small, params)
            cv = run_cpp(exe_path, [("one", "shrink", small)], params, out_dir, "shrink")
            report["minimal_case"] = {"set": tag, "params": params, "rows": small, "shrink_checks": checks,
                                      "python": pv, "cpp": [cv[(0, j)] for j in range(len(small))]}
    report["seconds"] = round(time.time() - t0, 1)
    report["total_steps"] = report["random_steps"] + report["hand_steps"]
    return report


def format_report(rep):
    lines = [f"parity_random: python {rep['python']} (py_sum={rep['py_sum']}), seed {rep['seed']}",
             f"C++ exe: {rep['exe']['how']} (sha256[:16] {rep['exe']['sha256_16']}, {rep['exe']['size']} bytes)",
             f"steps: {rep['random_steps']} random + {rep['hand_steps']} hand-written = {rep['total_steps']}; "
             f"{rep['rows']} rows (= {2 * rep['rows']} compared numbers)",
             f"mismatching numbers (bit level): {len(rep['mismatches'])}  "
             f"(of which within 1e-9: {sum(1 for m in rep['mismatches'] if m['within_tol'])})",
             f"row order interleaved across steps gives identical output: {rep['interleave_identical']}",
             f"plain-loop sum in C++ would disagree with Python on {rep['sensitivity_plain_sum_steps_differing']} steps"
             " (power check, only when run with --sensitivity)",
             "per params set:"]
    for s in rep["sets"]:
        lines.append(f"  {s['set']:13s} {s['params']}  steps={s['steps']} rows={s['rows']} mismatches={s['mismatching_values']}")
    lines.append("step kinds: " + ", ".join(f"{k}={v}" for k, v in sorted(rep["kinds"].items())))
    lines.append("branch coverage (steps that hit it): " + ", ".join(f"{k}={v}" for k, v in sorted(rep["coverage"].items())))
    if rep["mismatches"]:
        lines.append("FIRST MISMATCHES: " + json.dumps(rep["mismatches"][:5]))
        if "minimal_case" in rep:
            lines.append("MINIMAL CASE: " + json.dumps(rep["minimal_case"]))
    else:
        lines.append("RESULT: exact agreement, no mismatch")
    lines.append(f"seconds: {rep['seconds']}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--steps", type=int, default=20000, help="random steps in total (default 20000)")
    ap.add_argument("--seed", type=int, default=20261004)
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--exe", default=None, help="use this ml_trainer.exe instead of the shared build")
    ap.add_argument("--sensitivity", action="store_true", help="also run C++ with a plain-loop sum (power check)")
    a = ap.parse_args()
    rep = run_all(a.steps, a.seed, a.out, a.exe, a.sensitivity)
    text = format_report(rep)
    Path(a.out, "report.txt").write_text(text + "\n", encoding="utf-8")
    Path(a.out, "report.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    print(text)
    return 1 if rep["mismatches"] else 0


if __name__ == "__main__":
    sys.exit(main())
