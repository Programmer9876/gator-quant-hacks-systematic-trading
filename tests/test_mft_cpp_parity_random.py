"""
test_mft_cpp_parity_random.py -- INDEPENDENT verifier (round 1) of the "cpp_parity_random" job.

Checks that src/bot/inventory.allocate() + orders() (contract C1) and the C++ subcommand
`ml_trainer inventory` (contract C2) give the same numbers, using a generator written here from
scratch (it does not reuse the builder's sandbox/mft/parity/random driver).

What is checked (plain words):
  * the C++ program is compiled privately from the CURRENT sources (build.sh flags), so the test
    checks the source text and not a possibly stale shared exe (falls back to a copy of the shared
    exe when no g++ is on PATH);
  * 20,000 random steps (own seed and own value pools: round dollars for exact ties, plain floats,
    and extreme values such as -0.0, subnormals and numbers near overflow) run through both sides
    under 10 params sets; every target_usd and order_usd must agree BIT FOR BIT (stricter than 1e-9);
  * the generator really reaches every branch of allocate() (counted from inputs and outputs);
  * hand-made minimal cases with known answers (tie by name, room running out mid-list, flip, ...)
    give the expected numbers on both sides;
  * the rows of one step may be split up in the file and step ids may repeat out of order;
  * replaying the 'alloc_inputs' that inventory.step() logs through the C++ gives step()'s own
    targets and orders (the path the bot really uses);
  * the C++ output never prints "-0" and keeps the input row order.
"""
import src  # noqa: F401  (project rule: every python process imports src first)

import csv
import math
import random
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from src.bot import inventory as inv

ROOT = Path(__file__).resolve().parents[1]
CPP_SRC = ROOT / "cpp" / "ml_trainer" / "src"
SHARED_EXE = ROOT / "cpp" / "ml_trainer" / "build" / "ml_trainer.exe"

pytestmark = pytest.mark.skipif(not (CPP_SRC / "cmd_inventory.cpp").exists() and not SHARED_EXE.exists(),
                                reason="no C++ inventory sources or exe")

N_RANDOM = 20000
SEED = 7031   # not the builder's seed

# params sets (all finite and >= 0, as C2 requires)
PARAM_SETS = [
    {"gross_cap_usd": 800000.0, "part_cap": 0.05, "neutral_tol": 0.05},
    {"gross_cap_usd": 800000.0, "part_cap": 0.05, "neutral_tol": 0.0},
    {"gross_cap_usd": 800000.0, "part_cap": 0.05, "neutral_tol": 1.0},
    {"gross_cap_usd": 800000.0, "part_cap": 0.05, "neutral_tol": 7.5},
    {"gross_cap_usd": 0.0, "part_cap": 0.05, "neutral_tol": 0.05},
    {"gross_cap_usd": 120000.0, "part_cap": 0.3, "neutral_tol": 0.1},
    {"gross_cap_usd": 1.5e308, "part_cap": 1e300, "neutral_tol": 0.05},
    {"gross_cap_usd": 5e-324, "part_cap": 0.0, "neutral_tol": 0.5},
    {"gross_cap_usd": 1000.0, "part_cap": 1.0, "neutral_tol": 0.05},
    {"gross_cap_usd": 333333.33333333331, "part_cap": 0.1, "neutral_tol": 0.3333333333333333},
]

NAMES = ["MGM", "WYNN", "RRR", "BYD", "LVS", "CZR", "PENN", "mgm", "A", "AA", "B", "Z_1"]
EXTREME = [0.0, -0.0, 5e-324, -5e-324, 2.2250738585072014e-308, 1e-300, 1e300, -1e300,
           1.7976931348623157e308, -1.7976931348623157e308, 0.1, 0.3, 1.0 / 3.0, 2.0 / 3.0, 1.0, -1.0]


# ---------------------------------------------------------------------------------------------
# C++ program
# ---------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    """ml_trainer.exe compiled privately from the current sources (build.sh flags)."""
    out = tmp_path_factory.mktemp("cppbin") / "ml_trainer.exe"
    gpp = shutil.which("g++")
    if gpp:
        cmd = [gpp, "-O2", "-std=c++17", "-ffp-contract=off", "-fopenmp", "-Wall", "-Wextra", "-Wpedantic",
               "-o", str(out)] + sorted(str(p) for p in CPP_SRC.glob("*.cpp"))
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        assert r.returncode == 0, "private build of ml_trainer failed:\n" + r.stderr[-3000:]
    else:
        shutil.copy2(SHARED_EXE, out)
    return out


def run_cpp(exe_path, folder, tag, rows, params, py_sum=None):
    """rows: list of (step_id, stock, net, cur, lim, hv) in file order. Returns (text rows, raw text)."""
    folder = Path(folder)
    sp, pp, op = folder / f"steps_{tag}.csv", folder / f"params_{tag}.csv", folder / f"out_{tag}.csv"
    with open(sp, "w", newline="", encoding="utf-8") as f:
        f.write("step_id,stock,net_usd,current_usd,limit_usd,hour_usd_volume_now\n")
        for sid, s, n, c, lim, hv in rows:
            f.write(f"{sid},{s},{n!r},{c!r},{lim!r},{hv!r}\n")
    with open(pp, "w", newline="") as f:
        f.write("key,value\n")
        for k, v in params.items():
            f.write(f"{k},{v!r}\n")
        if py_sum is not None:
            f.write(f"py_sum,{py_sum}\n")
    r = subprocess.run([str(exe_path), "inventory", "--steps", str(sp), "--params", str(pp), "--out", str(op)],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, f"ml_trainer inventory failed: {r.stderr[-2000:]}"
    text = op.read_text(encoding="utf-8")
    out = list(csv.reader(text.splitlines()))
    assert out[0] == ["step_id", "stock", "target_usd", "order_usd"]
    assert len(out) - 1 == len(rows)
    return out[1:], text


# ---------------------------------------------------------------------------------------------
# Python side
# ---------------------------------------------------------------------------------------------
def py_step(step_rows, params):
    """step_rows: [(stock, net, cur, lim, hv)] in file order -> {stock: (target, order)}."""
    net = {s: n for s, n, c, lim, hv in step_rows}
    cur = {s: c for s, n, c, lim, hv in step_rows}
    lim = {s: x for s, n, c, x, hv in step_rows}
    hv = {s: v for s, n, c, x, v in step_rows}
    target = inv.allocate(net, cur, lim, params)
    od = {o["stock"]: o["usd"] for o in inv.orders(cur, target, hv, params)}
    return {s: (target[s], od.get(s, 0.0)) for s in net}


def bits(x):
    return struct.pack("<d", x + 0.0)       # +0.0: a -0 and a +0 count as the same number


# ---------------------------------------------------------------------------------------------
# Own random generator
# ---------------------------------------------------------------------------------------------
def gen_step(r):
    """One random step: list of (stock, net, cur, lim, hv)."""
    k = r.choice([1, 2, 3, 4, 4, 4, 5, 6, 8, 12])
    names = r.sample(NAMES, k)
    mode = r.random()
    rows = []
    base_lim = r.choice([1000.0, 50000.0, 250000.0, 3.0])
    for s in names:
        u = r.random()
        if mode < 0.30:          # round dollars: exact equalities and ratio ties are common
            lim = float(r.choice([0, 0, 1, 2, 3, 4, 6]) * 50000)
            n = float(r.randint(-8, 8) * 25000)
            c = float(r.randint(-6, 6) * 25000)
        elif mode < 0.45:        # ratio ties with different limits: current = q * limit
            lim = base_lim * r.choice([1, 2, 3, 7])
            q = r.choice([0.0, 1.0 / 3.0, 0.5, 1.0])
            c = r.choice([1, -1]) * q * lim
            n = r.choice([1, -1]) * lim * r.choice([0.5, 1.0, 2.0])
        elif mode < 0.60:        # extreme values mixed in
            pick = lambda: r.choice(EXTREME) if r.random() < 0.6 else r.uniform(-1e6, 1e6)
            lim = abs(pick())
            n, c = pick(), pick()
        else:                    # plain floats
            lim = 0.0 if u < 0.08 else r.uniform(0, 400000)
            n = r.uniform(-600000, 600000)
            c = 0.0 if u > 0.8 else r.uniform(-400000, 400000)
            if r.random() < 0.15:
                c = -0.0
            if r.random() < 0.1:
                n = c                          # hold exactly
            if r.random() < 0.1:
                n = -c * r.uniform(0.1, 2.0)   # flip
        hv = r.choice([0.0, 0.0, r.uniform(0, 5e6), 1e6, r.choice(EXTREME[:10])])
        rows.append((s, n, c, abs(lim), abs(hv)))
    return rows


def classify(step_rows, params):
    """Branches this step reached, from allocate's diagnostics (reference side)."""
    net = {s: n for s, n, c, lim, hv in step_rows}
    cur = {s: c for s, n, c, lim, hv in step_rows}
    lim = {s: x for s, n, c, x, hv in step_rows}
    t, info = inv._allocate(net, cur, lim, params)
    flags = set()
    req, grants, level = info["requests"], info["grants"], info["post_decrease"]
    flags.add("decrease_only" if not req else "has_increase")
    for s in req:
        if cur[s] != 0 and level[s] == 0 and inv._sign(info["clipped"][s]) == -inv._sign(cur[s]):
            flags.add("flip")
        if grants[s] == 0:
            flags.add("zero_grant")
        elif grants[s] < req[s]:
            flags.add("partial_grant")
        else:
            flags.add("full_grant")
    order = info["increase_order"]
    ratios = [abs(cur[s]) / lim[s] for s in order]
    if len(set(ratios)) < len(ratios):
        flags.add("ratio_tie")
    if any(grants[a] > 0 for a in order) and any(grants[b] == 0 for b in order):
        flags.add("room_exhausted_mid_list")
    if info["room_start"] < 0:
        flags.add("room_negative")
    if info["neutral_side_scaled"]:
        flags.add("neutral_" + info["neutral_side_scaled"])
    for s, n, c, x, hv in step_rows:
        if x == 0:
            flags.add("zero_limit")
        if hv == 0:
            flags.add("zero_volume")
        if abs(n) > x:
            flags.add("clipped")
        if c != 0 and t[s] != 0 and abs(t[s]) < abs(c) and (t[s] > 0) == (c > 0):
            flags.add("partial_decrease")
        if hv > 0 and abs(t[s] - c) > params["part_cap"] * hv:
            flags.add("order_capped")
    return flags


@pytest.fixture(scope="module")
def random_run(exe, tmp_path_factory):
    """All random steps through both sides; returns (mismatches, branch counts, n rows)."""
    folder = tmp_path_factory.mktemp("rand")
    r = random.Random(SEED)
    per_set = N_RANDOM // len(PARAM_SETS)
    mismatches, counts, n_rows = [], {}, 0
    for pi, params in enumerate(PARAM_SETS):
        steps = [gen_step(r) for _ in range(per_set)]
        rows = [(f"s{pi}_{i}", *row) for i, st in enumerate(steps) for row in st]
        out, text = run_cpp(exe, folder, f"p{pi}", rows, params)
        assert "-0," not in text and not any(line.endswith(",-0") for line in text.splitlines())
        pos = 0
        for i, st in enumerate(steps):
            py = py_step(st, params)
            for f in classify(st, params):
                counts[f] = counts.get(f, 0) + 1
            for s, n, c, lim, hv in st:
                o = out[pos]
                pos += 1
                assert o[0] == f"s{pi}_{i}" and o[1] == s, "C++ output row order differs from input"
                ct, co = float(o[2]), float(o[3])
                pt, po = py[s]
                for field, a, b in (("target", pt, ct), ("order", po, co)):
                    if bits(a) != bits(b) and not (math.isnan(a) and math.isnan(b)):
                        mismatches.append({"params": params, "step": st, "stock": s, "field": field,
                                           "python": repr(a), "cpp": repr(b)})
        n_rows += len(rows)
    return mismatches, counts, n_rows


# ---------------------------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------------------------
def test_random_steps_agree_bit_for_bit(random_run):
    mismatches, _counts, n_rows = random_run
    assert n_rows > N_RANDOM
    assert not mismatches, f"{len(mismatches)} numbers differ; first: {mismatches[:2]}"


def test_generator_reaches_every_branch(random_run):
    _m, counts, _n = random_run
    need = ["decrease_only", "has_increase", "flip", "zero_grant", "partial_grant", "full_grant",
            "ratio_tie", "room_exhausted_mid_list", "room_negative", "neutral_long", "neutral_short",
            "zero_limit", "zero_volume", "clipped", "partial_decrease", "order_capped"]
    thin = {k: counts.get(k, 0) for k in need if counts.get(k, 0) < 100}
    assert not thin, f"branches reached by fewer than 100 steps: {thin} (all counts: {counts})"


# hand cases with known answers: (rows, params, {stock: (target, order)})
P0 = {"gross_cap_usd": 100.0, "part_cap": 1.0, "neutral_tol": 1.0}
HAND = [
    # tie on ratio 0 -> served by name: BYD before MGM; room 100 gives BYD 60, MGM 40
    ([("MGM", 60.0, 0.0, 1000.0, 1e9), ("BYD", 60.0, 0.0, 1000.0, 1e9)], P0,
     {"BYD": (60.0, 60.0), "MGM": (40.0, 40.0)}),
    # least allocated first: WYNN (0.5) before MGM (0.6 = 30/50); room = 100 - 30 - 10 = 60
    ([("MGM", 50.0, 30.0, 50.0, 1e9), ("WYNN", 80.0, 10.0, 20.0, 1e9)], P0,
     {"WYNN": (20.0, 10.0), "MGM": (50.0, 20.0)}),
    # flip: MGM held +40 wants -50 -> level 0, request 50; room 100 - 0 = 100 -> full
    ([("MGM", -50.0, 40.0, 100.0, 1e9)], P0, {"MGM": (-50.0, -90.0)}),
    # room exhausted mid-list: RRR, WYNN served (by name, ratio 0), room 100: RRR 70, WYNN 30, ZZZ 0
    ([("ZZZ", 70.0, 0.0, 100.0, 1e9), ("WYNN", 70.0, 0.0, 100.0, 1e9), ("RRR", 70.0, 0.0, 100.0, 1e9)], P0,
     {"RRR": (70.0, 70.0), "WYNN": (30.0, 30.0), "ZZZ": (0.0, 0.0)}),
    # neutrality: long 100 vs short 50 with tol 0 -> long scaled by 0.5; orders capped at 0.1*100 = 10
    ([("MGM", 100.0, 0.0, 100.0, 100.0), ("RRR", -50.0, 0.0, 100.0, 100.0)],
     {"gross_cap_usd": 1000.0, "part_cap": 0.1, "neutral_tol": 0.0},
     {"MGM": (50.0, 10.0), "RRR": (-50.0, -10.0)}),
    # zero limit: held 30 must go to 0; zero volume: no order
    ([("MGM", 80.0, 30.0, 0.0, 0.0), ("BYD", 0.0, -20.0, 10.0, 1e9)], P0,
     {"MGM": (0.0, 0.0), "BYD": (0.0, 20.0)}),
]


@pytest.mark.parametrize("case", range(len(HAND)))
def test_hand_cases_known_answers(exe, tmp_path, case):
    rows, params, want = HAND[case]
    py = py_step(rows, params)
    out, _ = run_cpp(exe, tmp_path, f"h{case}", [("h", *x) for x in rows], params)
    cpp = {o[1]: (float(o[2]), float(o[3])) for o in out}
    for s, (t, o) in want.items():
        assert py[s] == (t, o), f"python {s}: {py[s]} != {(t, o)}"
        assert cpp[s] == (t, o), f"c++ {s}: {cpp[s]} != {(t, o)}"


def test_split_steps_and_repeated_ids_out_of_order(exe, tmp_path):
    """Rows of one step scattered through the file (ids reused out of order) give the same answers."""
    r = random.Random(11)
    params = PARAM_SETS[0]
    steps = [gen_step(r) for _ in range(500)]
    flat = [(f"q{i}", *row) for i, st in enumerate(steps) for row in st]
    # keep each step's own row order but interleave steps randomly
    queues = {i: [x for x in flat if x[0] == f"q{i}"] for i in range(len(steps))}
    mixed = []
    while queues:
        i = r.choice(list(queues))
        mixed.append(queues[i].pop(0))
        if not queues[i]:
            del queues[i]
    out, _ = run_cpp(exe, tmp_path, "mixed", mixed, params)
    py = {f"q{i}": py_step(st, params) for i, st in enumerate(steps)}
    for row, o in zip(mixed, out):
        assert (o[0], o[1]) == (row[0], row[1])
        pt, po = py[row[0]][row[1]]
        assert bits(float(o[2])) == bits(pt) and bits(float(o[3])) == bits(po), (row, o, (pt, po))


def test_step_log_replays_through_cpp(exe, tmp_path):
    """inventory.step()'s logged alloc_inputs -> C++ gives step()'s own targets and orders."""
    import pandas as pd
    r = random.Random(5)
    # the cap binds on most steps, not on all: far below the wishes the book settles at once and hardly trades
    params = {"gross_cap_usd": 800000.0, "part_cap": 0.05, "neutral_tol": 0.05}
    t0 = pd.Timestamp("2024-03-05 14:00", tz="UTC")
    events = []
    for j in range(40):
        events.append({"source": r.choice(["A", "B_live", "C20", "weekly"]), "event_id": j,
                       "info_ts": t0 - pd.Timedelta(hours=r.randint(1, 400)),
                       "stock": r.choice(list(inv.STOCKS)), "direction": r.choice([1, -1]),
                       "strength": r.uniform(0.2, 3.0)})
    prepared = inv.prepare_events(events)
    state = {"current": {}}
    rows, expect = [], {}
    for m in range(200):
        now = t0 + pd.Timedelta(minutes=m)
        vol5 = {s: r.uniform(1e5, 8e6) for s in inv.STOCKS}
        vnow = {s: r.choice([0.0, r.uniform(1e5, 8e6)]) for s in inv.STOCKS}
        state, olist, log = inv.step(state, {"events": prepared, "now_ts": now, "hour_usd_volume_5d": vol5,
                                             "hour_usd_volume_now": vnow}, params)
        ai = log["alloc_inputs"]
        od = {o["stock"]: o["usd"] for o in olist}
        for s in ai["net"]:
            rows.append((f"m{m}", s, ai["net"][s], ai["current"][s], ai["limits"].get(s, 0.0),
                         ai["hour_usd_volume_now"][s]))
            expect[(f"m{m}", s)] = (log["targets"][s], od.get(s, 0.0))
    out, _ = run_cpp(exe, tmp_path, "steplog", rows, params)
    n_orders = 0
    for o in out:
        pt, po = expect[(o[0], o[1])]
        n_orders += po != 0
        assert bits(float(o[2])) == bits(pt) and bits(float(o[3])) == bits(po), (o, (pt, po))
    assert n_orders > 50          # the replay actually traded


def test_compensated_sum_case(exe, tmp_path):
    """A cancellation-heavy step (1e16 + 1 + 1 + 1e16) still matches with the default py_sum=1."""
    # level sum 1e16 + 1 + 1 - 1e16: compensated = 2, plain = 0 (or 2 depending on order) -> room differs
    rows = [("A", 1e16, 1e16, 1e16, 1e30), ("B", 1.0, 1.0, 1e16, 1e30), ("C", 1.0, 1.0, 1e16, 1e30),
            ("D", -1e16, -1e16, 1e16, 1e30), ("E", 50.0, 0.0, 100.0, 1e30)]
    params = {"gross_cap_usd": 2e16 + 50.0, "part_cap": 1.0, "neutral_tol": 1.0}
    py = py_step(rows, params)
    out1, _ = run_cpp(exe, tmp_path, "sum1", [("x", *x) for x in rows], params, py_sum=1)
    got1 = {o[1]: float(o[2]) for o in out1}
    assert all(bits(got1[s]) == bits(py[s][0]) for s in got1)
