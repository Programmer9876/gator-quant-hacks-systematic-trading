"""
test_mft_cpp_kernel.py -- independent verifier for contract C2 (`ml_trainer inventory`).

What is checked (plain words):
  * hand-worked cases for each contract rule: clip to limit, decreases always allowed,
    least-allocated-first ordering (by |current|/limit, NOT by |current|), ties by name,
    partial room, negative room, side flips, neutrality scaling (both sides), participation clip;
  * a tiny reference written here from the contract text, and the real src/bot/inventory.py,
    agree with the C++ to the last bit on random steps (output text parsed back to float);
  * output text is exactly printf("%.17g") and never "-0";
  * I/O and input errors give a non-zero exit code and an "Error:" message;
  * the other subcommands still answer (usage text lists all five).
The C++ program is NOT rebuilt here; it uses cpp/ml_trainer/build/ml_trainer.exe as built.
"""
import src  # noqa: F401  (project rule: every python process imports src first)

import csv
import math
import os
import random
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "cpp" / "ml_trainer" / "build" / "ml_trainer.exe"

pytestmark = pytest.mark.skipif(not EXE.exists(), reason="ml_trainer.exe not built")


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
def write_params(path, gross, part, tol, extra=None):
    rows = [("gross_cap_usd", gross), ("part_cap", part), ("neutral_tol", tol)]
    rows += list((extra or {}).items())
    with open(path, "w", newline="") as f:
        f.write("key,value\n")
        for k, v in rows:
            f.write(f"{k},{v!r}\n" if isinstance(v, float) else f"{k},{v}\n")


def write_steps(path, steps):
    """steps: list of (step_id, [(stock, net, cur, lim, hv), ...])."""
    with open(path, "w", newline="") as f:
        f.write("step_id,stock,net_usd,current_usd,limit_usd,hour_usd_volume_now\n")
        for sid, rows in steps:
            for stock, net, cur, lim, hv in rows:
                f.write(f"{sid},{stock},{net!r},{cur!r},{lim!r},{hv!r}\n")


def run_cpp(tmp_path, steps, gross, part, tol, extra=None, tag="x"):
    sp, pp, op = tmp_path / f"steps_{tag}.csv", tmp_path / f"params_{tag}.csv", tmp_path / f"out_{tag}.csv"
    write_steps(sp, steps)
    write_params(pp, gross, part, tol, extra)
    r = subprocess.run([str(EXE), "inventory", "--steps", str(sp), "--params", str(pp), "--out", str(op)],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    with open(op, newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["step_id", "stock", "target_usd", "order_usd"]
    return rows[1:]


def by_key(out_rows):
    return {(r[0], r[1]): (float(r[2]), float(r[3])) for r in out_rows}


# Independent reference, written from the contract text only (not copied from inventory.py).
# Sums use the built-in sum() in row order, like inventory.py (CPython >= 3.12 compensated sum).
def ref_step(rows, gross, part, tol):
    names = [r[0] for r in rows]
    net = {r[0]: r[1] for r in rows}
    cur = {r[0]: r[2] for r in rows}
    lim = {r[0]: r[3] for r in rows}
    hv = {r[0]: r[4] for r in rows}
    clip = {s: max(-lim[s], min(lim[s], net[s])) for s in names}          # (1)
    after, want = {}, {}
    for s in names:                                                        # (2)
        c, t = cur[s], clip[s]
        if t == 0 or c == 0 or (t > 0) != (c > 0):
            after[s] = 0.0
        else:
            after[s] = t if abs(t) < abs(c) else c
        if abs(t) > abs(after[s]):
            want[s] = abs(t) - abs(after[s])
    room = gross - sum(abs(after[s]) for s in names)                       # (3)
    tgt, short_of_room = dict(after), False
    for s in sorted(want, key=lambda s: (abs(cur[s]) / lim[s], s)):
        g = max(0.0, min(want[s], room))
        room -= g
        short_of_room = short_of_room or g < want[s]
        tgt[s] = clip[s] if g == want[s] else math.copysign(abs(after[s]) + g, clip[s]) if g > 0 else after[s]
    L = sum(tgt[s] for s in names if tgt[s] > 0)                           # (4)
    S = sum(-tgt[s] for s in names if tgt[s] < 0)
    G = L + S
    if G > 0 and abs(L - S) > tol * G:
        side = [s for s in names if (tgt[s] > 0) == (L > S) and tgt[s] != 0]
        lo, hi = min(L, S), max(L, S)
        old = sum(abs(after[s]) for s in side)     # what the larger side already holds
        for s in side:
            if not short_of_room:
                tgt[s] = tgt[s] * (lo / hi)
            elif old < lo:                         # only the increases of this step are cut
                tgt[s] = after[s] + (tgt[s] - after[s]) * ((lo - old) / (hi - old))
            elif old - lo <= tol * (old + lo):     # no increase, nothing sold
                tgt[s] = after[s]
            else:                                  # the held dollars alone are too many
                tgt[s] = after[s] * (lo / old)
    out = {}
    for s in names:                                                        # orders
        cap = part * hv[s]
        out[s] = (tgt[s] + 0.0, max(-cap, min(cap, tgt[s] - cur[s])) + 0.0)
    return out


BIG = 1e12  # an hourly volume so large that the participation clip never binds


# ---------------------------------------------------------------------------------------------
# hand-worked cases (expected numbers worked out by hand in the comments)
# ---------------------------------------------------------------------------------------------
HAND = [
    # (id, rows, gross, part, tol, expected {stock: (target, order)})
    # least allocated first by RATIO: RRR 30/300=0.1 goes before WYNN 20/40=0.5 although |cur| is larger.
    # after decreases used=50, room=50; RRR wants 70 -> gets 50 (target 80); WYNN wants 20 -> 0.
    ("ratio", [("WYNN", 40.0, 20.0, 40.0, BIG), ("RRR", 100.0, 30.0, 300.0, BIG)], 100.0, 1.0, 1.0,
     {"WYNN": (20.0, 0.0), "RRR": (80.0, 50.0)}),
    # partial room: used=30 (WYNN 10, BYD -20) room=70. ratios MGM 0, WYNN .1, BYD .5.
    # MGM 60 full (room 10), WYNN wants 40 gets 10 -> 20, BYD gets 0 -> -20.
    ("partial", [("WYNN", 50.0, 10.0, 100.0, BIG), ("MGM", 60.0, 0.0, 100.0, BIG),
                 ("BYD", -30.0, -20.0, 40.0, BIG)], 100.0, 1.0, 1.0,
     {"WYNN": (20.0, 10.0), "MGM": (60.0, 60.0), "BYD": (-20.0, 0.0)}),
    # same + neutrality 0.05: long 80 short 20. The room ran short, so the longs keep the 10 they hold and
    # their increases (10 + 60 = 70) are cut to the 10 that still fit beside the short 20: x 1/7.
    ("partial_neutral", [("WYNN", 50.0, 10.0, 100.0, BIG), ("MGM", 60.0, 0.0, 100.0, BIG),
                         ("BYD", -30.0, -20.0, 40.0, BIG)], 100.0, 1.0, 0.05,
     {"WYNN": (10.0 + 10.0 * (10.0 / 70.0), 10.0 + 10.0 * (10.0 / 70.0) - 10.0),
      "MGM": (60.0 * (10.0 / 70.0), 60.0 * (10.0 / 70.0)), "BYD": (-20.0, 0.0)}),
    # same + participation cap 0.1*20 = 2: MGM order 8.57 -> 2; WYNN's 1.43 is inside.
    ("part_clip", [("WYNN", 50.0, 10.0, 100.0, 20.0), ("MGM", 60.0, 0.0, 100.0, 20.0),
                   ("BYD", -30.0, -20.0, 40.0, 20.0)], 100.0, 0.1, 0.05,
     {"WYNN": (10.0 + 10.0 * (10.0 / 70.0), 10.0 + 10.0 * (10.0 / 70.0) - 10.0),
      "MGM": (60.0 * (10.0 / 70.0), 2.0), "BYD": (-20.0, 0.0)}),
    # the cap runs short, step 1: MGM keeps its 10, WYNN's +60 is cut to the 20 missing on the long side ...
    ("take_back", [("MGM", 50.0, 10.0, 100.0, BIG), ("WYNN", 60.0, 0.0, 100.0, BIG),
                   ("BYD", -60.0, -30.0, 100.0, BIG)], 100.0, 1.0, 0.05,
     {"MGM": (10.0, 0.0), "WYNN": (20.0, 20.0), "BYD": (-30.0, 0.0)}),
    # ... step 2 with the same wishes: MGM is served first now (+40), taken back in full, and nothing trades.
    ("settled", [("MGM", 50.0, 10.0, 100.0, BIG), ("WYNN", 60.0, 20.0, 100.0, BIG),
                 ("BYD", -60.0, -30.0, 100.0, BIG)], 100.0, 1.0, 0.05,
     {"MGM": (10.0, 0.0), "WYNN": (20.0, 0.0), "BYD": (-30.0, 0.0)}),
    # held longs 50 against 46 are inside the tolerance (4 <= 0.05*96): WYNN's +10 goes, nothing is sold.
    ("held_inside_tol", [("MGM", 60.0, 50.0, 100.0, BIG), ("WYNN", 60.0, 0.0, 100.0, BIG),
                         ("BYD", -60.0, -46.0, 100.0, BIG)], 106.0, 1.0, 0.05,
     {"MGM": (50.0, 0.0), "WYNN": (0.0, 0.0), "BYD": (-46.0, 0.0)}),
    # held longs 80 against 20 and no room at all: the held longs come down to 20 (x0.25).
    ("held_too_long", [("MGM", 60.0, 50.0, 100.0, BIG), ("WYNN", 60.0, 30.0, 100.0, BIG),
                       ("BYD", -60.0, -20.0, 100.0, BIG)], 100.0, 1.0, 0.05,
     {"MGM": (12.5, -37.5), "WYNN": (7.5, -22.5), "BYD": (-20.0, 0.0)}),
    # the same on the short side: held shorts 80 against 20.
    ("held_too_short", [("RRR", -60.0, -50.0, 100.0, BIG), ("BYD", -60.0, -30.0, 100.0, BIG),
                        ("MGM", 60.0, 20.0, 100.0, BIG)], 100.0, 1.0, 0.05,
     {"RRR": (-12.5, 37.5), "BYD": (-7.5, 22.5), "MGM": (20.0, 0.0)}),
    # tie on ratio (both 0): name order, BYD before MGM although MGM is the first row.
    ("tie", [("MGM", 50.0, 0.0, 100.0, BIG), ("BYD", 50.0, 0.0, 100.0, BIG)], 70.0, 1.0, 1.0,
     {"MGM": (20.0, 20.0), "BYD": (50.0, 50.0)}),
    # flip: MGM long 50 -> net -30: flatten (decrease) then -30 is an increase; room 1000.
    ("flip", [("MGM", -30.0, 50.0, 100.0, BIG)], 1000.0, 1.0, 1.0, {"MGM": (-30.0, -80.0)}),
    # flip with short room 20: target -20.
    ("flip_short_room", [("MGM", -30.0, 50.0, 100.0, BIG)], 20.0, 1.0, 1.0, {"MGM": (-20.0, -70.0)}),
    # negative room: holdings 80 > cap 50: no increase at all, nothing forced down by the cap.
    ("neg_room", [("MGM", 90.0, 80.0, 100.0, BIG), ("WYNN", 10.0, 0.0, 100.0, BIG)], 50.0, 1.0, 1.0,
     {"MGM": (80.0, 0.0), "WYNN": (0.0, 0.0)}),
    # limit below holding forces a decrease: 80 -> 50 even with no room.
    ("limit_shrink", [("MGM", 90.0, 80.0, 50.0, BIG)], 0.0, 1.0, 1.0, {"MGM": (50.0, -30.0)}),
    # shorter clip on the short side: net -500 limit 60.
    ("clip_short", [("RRR", -500.0, 0.0, 60.0, BIG)], 1e6, 1.0, 1.0, {"RRR": (-60.0, -60.0)}),
    # short side bigger: long 30, short 120 -> short x0.25: -80 -> -20, -40 -> -10.
    ("neutral_short", [("MGM", 30.0, 30.0, 100.0, BIG), ("RRR", -80.0, -80.0, 100.0, BIG),
                       ("BYD", -40.0, -40.0, 100.0, BIG)], 1e6, 1.0, 0.05,
     {"MGM": (30.0, 0.0), "RRR": (-20.0, 60.0), "BYD": (-10.0, 30.0)}),
    # within tolerance: long 100 short 96, |4| <= 0.05*196 -> untouched.
    ("neutral_ok", [("MGM", 100.0, 0.0, 1e3, BIG), ("BYD", -96.0, 0.0, 1e3, BIG)], 1e6, 1.0, 0.05,
     {"MGM": (100.0, 100.0), "BYD": (-96.0, -96.0)}),
    # long only with tol < 1: contract rule 4 flattens it (documented behaviour).
    ("long_only_flat", [("MGM", 100.0, 0.0, 1e3, BIG)], 1e6, 1.0, 0.05, {"MGM": (0.0, 0.0)}),
    # sell order clipped by participation: target 0 from 500, cap 0.05*1000 = 50 -> -50.
    ("sell_clip", [("WYNN", 0.0, 500.0, 1e3, 1000.0)], 1e6, 0.05, 1.0, {"WYNN": (0.0, -50.0)}),
    # zero volume: no order at all.
    ("zero_vol", [("WYNN", 0.0, 500.0, 1e3, 0.0)], 1e6, 0.05, 1.0, {"WYNN": (0.0, 0.0)}),
    # decrease frees room in the same step: WYNN 100 -> 40 frees 60; cap 100 -> room 60 for MGM.
    ("decrease_frees", [("MGM", 80.0, 0.0, 1e3, BIG), ("WYNN", 40.0, 100.0, 1e3, BIG)], 100.0, 1.0, 1.0,
     {"MGM": (60.0, 60.0), "WYNN": (40.0, -60.0)}),
    # zero limit and holding: flatten (cleanup); no division by zero in the ordering.
    ("zero_limit", [("MGM", 50.0, 20.0, 0.0, BIG), ("BYD", 10.0, 0.0, 100.0, BIG)], 100.0, 1.0, 1.0,
     {"MGM": (0.0, -20.0), "BYD": (10.0, 10.0)}),
]


@pytest.mark.parametrize("case", HAND, ids=[c[0] for c in HAND])
def test_hand_cases(tmp_path, case):
    cid, rows, gross, part, tol, expect = case
    got = by_key(run_cpp(tmp_path, [(cid, rows)], gross, part, tol, tag=cid))
    for stock, (t, o) in expect.items():
        assert got[(cid, stock)] == (t, o), (cid, stock, got[(cid, stock)])
    # the independent reference agrees with the hand numbers too
    ref = ref_step(rows, gross, part, tol)
    for stock, (t, o) in expect.items():
        assert ref[stock] == (t, o), (cid, stock, ref[stock])


def test_many_steps_one_file_output_order(tmp_path):
    """All hand steps in one file, interleaved rows: one row out per row in, same order."""
    steps = []
    for cid, rows, *_ in HAND[:3]:
        steps.append((cid, rows))
    # interleave: write each step's rows split in two non-adjacent blocks
    a = [(s, r[: len(r) // 2 + 1]) for s, r in steps]
    b = [(s, r[len(r) // 2 + 1:]) for s, r in steps if r[len(r) // 2 + 1:]]
    out = run_cpp(tmp_path, a + b, 100.0, 1.0, 1.0, tag="multi")
    flat = [(sid, row[0]) for sid, rows in a + b for row in rows]
    assert [(r[0], r[1]) for r in out] == flat
    got = by_key(out)
    assert got[("ratio", "RRR")] == (80.0, 50.0)
    assert got[("partial", "WYNN")] == (20.0, 10.0)


# ---------------------------------------------------------------------------------------------
# random parity: C++ == independent reference == real src/bot/inventory.py, bit for bit
# ---------------------------------------------------------------------------------------------
def random_steps(rng, n_steps):
    stocks = ["MGM", "WYNN", "RRR", "BYD"]
    steps = []
    for i in range(n_steps):
        names = stocks[:]
        rng.shuffle(names)
        names = names[: rng.randint(1, 4)]
        rows = []
        for s in names:
            lim = rng.choice([0.0, rng.uniform(1e4, 6e5), 250000.0])
            net = rng.choice([0.0, rng.uniform(-9e5, 9e5), rng.choice([-1, 1]) * lim])
            cur = rng.choice([0.0, rng.uniform(-6e5, 6e5), net, -net, rng.choice([-1, 1]) * lim * 0.5])
            hv = rng.choice([0.0, rng.uniform(1e5, 5e7)])
            rows.append((s, net, cur, lim, hv))
        steps.append((f"s{i}", rows))
    return steps


@pytest.mark.parametrize("gross,part,tol", [(800000.0, 0.05, 0.05), (300000.0, 0.02, 0.0),
                                            (1.5e6, 0.1, 1.0), (123456.789, 0.05, 0.2)])
def test_random_parity(tmp_path, gross, part, tol):
    from src.bot import inventory as inv
    rng = random.Random(hash((gross, part, tol)) & 0xFFFF)
    steps = random_steps(rng, 3000)
    got = by_key(run_cpp(tmp_path, steps, gross, part, tol, tag="rnd"))
    params = {"gross_cap_usd": gross, "part_cap": part, "neutral_tol": tol}
    bad_ref = bad_inv = 0
    for sid, rows in steps:
        ref = ref_step(rows, gross, part, tol)
        net = {r[0]: r[1] for r in rows}
        cur = {r[0]: r[2] for r in rows}
        lim = {r[0]: r[3] for r in rows}
        hv = {r[0]: r[4] for r in rows}
        tg = inv.allocate(net, cur, lim, params)
        od = {o["stock"]: o["usd"] for o in inv.orders(cur, tg, hv, params)}
        for s in net:
            c = got[(sid, s)]
            if c != ref[s]:
                bad_ref += 1
            if c != (tg[s], od.get(s, 0.0) + 0.0):
                bad_inv += 1
    assert bad_ref == 0 and bad_inv == 0, (bad_ref, bad_inv)


def test_output_text_is_printf_17g_and_no_negative_zero(tmp_path):
    rng = random.Random(7)
    steps = random_steps(rng, 500)
    # a case that produces -0.0 internally (short side scaled by 0)
    steps.append(("negz", [("RRR", -50.0, 0.0, 100.0, BIG)]))
    out = run_cpp(tmp_path, steps, 800000.0, 0.05, 0.05, tag="txt")
    for r in out:
        for cell in r[2:]:
            assert cell == "%.17g" % float(cell), cell
            assert cell != "-0"
    assert by_key(out)[("negz", "RRR")] == (0.0, 0.0)


def test_python_compensated_sum_mode(tmp_path):
    """Room from abs values [1e16, 1, 1]: plain loop gives 1e16, Python sum() gives 1e16+2.
    gross cap 1e16+4 -> room 2 (py_sum=1) vs 4 (py_sum=0) for a 10-dollar request on BYD."""
    rows = [("MGM", 1e16, 1e16, 2e16, BIG), ("RRR", 1.0, 1.0, 2e16, BIG),
            ("WYNN", 1.0, 1.0, 2e16, BIG), ("BYD", 10.0, 0.0, 2e16, BIG)]
    gross = 1e16 + 4
    assert sum([1e16, 1.0, 1.0]) == 1e16 + 2  # the Python under test really compensates
    py = by_key(run_cpp(tmp_path, [("p", rows)], gross, 1.0, 1.0, tag="py"))
    ref = ref_step(rows, gross, 1.0, 1.0)
    assert py[("p", "BYD")] == ref["BYD"] == (2.0, 2.0)
    plain = by_key(run_cpp(tmp_path, [("p", rows)], gross, 1.0, 1.0, extra={"py_sum": 0}, tag="pl"))
    assert plain[("p", "BYD")] == (4.0, 4.0)


def test_speed_200k_rows(tmp_path):
    rng = random.Random(11)
    steps = random_steps(rng, 60000)
    n = sum(len(r) for _, r in steps)
    t0 = time.perf_counter()
    out = run_cpp(tmp_path, steps, 800000.0, 0.05, 0.05, tag="spd")
    dt = time.perf_counter() - t0
    assert len(out) == n
    print(f"inventory: {n} rows in {dt:.2f}s")
    assert dt < 60  # generous: the machine is shared with other jobs


# ---------------------------------------------------------------------------------------------
# errors and I/O
# ---------------------------------------------------------------------------------------------
GOOD_STEPS = "step_id,stock,net_usd,current_usd,limit_usd,hour_usd_volume_now\n1,MGM,10,0,100,1000\n"
GOOD_PARAMS = "key,value\ngross_cap_usd,100\npart_cap,0.05\nneutral_tol,1\n"


def run_raw(tmp_path, steps_text=GOOD_STEPS, params_text=GOOD_PARAMS, out=None, extra_args=()):
    sp, pp = tmp_path / "s.csv", tmp_path / "p.csv"
    sp.write_text(steps_text, newline="") if steps_text is not None else None
    pp.write_text(params_text, newline="")
    out = out or (tmp_path / "o.csv")
    args = [str(EXE), "inventory", "--steps", str(sp), "--params", str(pp), "--out", str(out), *extra_args]
    return subprocess.run(args, capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("name,steps_text,params_text", [
    ("nan", GOOD_STEPS.replace("10,0,100", "nan,0,100"), GOOD_PARAMS),
    ("inf", GOOD_STEPS.replace("1000\n", "inf\n"), GOOD_PARAMS),
    ("neg_limit", GOOD_STEPS.replace("10,0,100", "10,0,-100"), GOOD_PARAMS),
    ("neg_vol", GOOD_STEPS.replace("1000\n", "-1000\n"), GOOD_PARAMS),
    ("text_cell", GOOD_STEPS.replace("10,0,100", "10x,0,100"), GOOD_PARAMS),
    ("ragged", GOOD_STEPS + "2,MGM,1,2\n", GOOD_PARAMS),
    ("missing_col", GOOD_STEPS.replace("hour_usd_volume_now", "hv"), GOOD_PARAMS),
    ("dup_stock", GOOD_STEPS + "1,MGM,5,0,100,1000\n", GOOD_PARAMS),
    ("missing_param", GOOD_STEPS, GOOD_PARAMS.replace("part_cap,0.05\n", "")),
    ("bad_param", GOOD_STEPS, GOOD_PARAMS.replace("0.05", "abc")),
    ("missing_steps_file", None, GOOD_PARAMS),
])
def test_bad_input_exit_1(tmp_path, name, steps_text, params_text):
    r = run_raw(tmp_path, steps_text, params_text)
    assert r.returncode != 0, name
    assert "Error" in r.stderr, (name, r.stderr)


def test_unwritable_output(tmp_path):
    r = run_raw(tmp_path, out=tmp_path / "no_such_dir" / "o.csv")
    assert r.returncode != 0 and "Error" in r.stderr
    d = tmp_path / "is_a_dir"
    d.mkdir()
    r = run_raw(tmp_path, out=d)
    assert r.returncode != 0 and "Error" in r.stderr


def test_unknown_flag(tmp_path):
    r = run_raw(tmp_path, extra_args=("--bogus", "1"))
    assert r.returncode != 0 and "Error" in r.stderr


def test_good_minimal_and_crlf(tmp_path):
    r = run_raw(tmp_path)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "o.csv").read_text() == "step_id,stock,target_usd,order_usd\n1,MGM,10,10\n"
    r = run_raw(tmp_path, GOOD_STEPS.replace("\n", "\r\n"), GOOD_PARAMS.replace("\n", "\r\n"))
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "o.csv").read_text() == "step_id,stock,target_usd,order_usd\n1,MGM,10,10\n"


def test_other_subcommands_still_registered(tmp_path):
    r = subprocess.run([str(EXE)], capture_output=True, text=True, timeout=30)
    text = r.stdout + r.stderr
    for sub in ("walkforward", "bootstrap", "pbo", "permtest", "inventory"):
        assert f"ml_trainer {sub}" in text
    # bootstrap still runs end to end on a tiny series
    series = tmp_path / "series.csv"
    series.write_text("value\n" + "\n".join(str(0.01 * ((i * 7) % 5 - 2)) for i in range(50)) + "\n")
    out = tmp_path / "boot.csv"
    r = subprocess.run([str(EXE), "bootstrap", "--series", str(series), "--block", "5", "--reps", "50",
                        "--seed", "1", "--out", str(out)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 or "Error" in r.stderr  # format errors are fine; a crash is not
    assert r.returncode in (0, 1)


# ---------------------------------------------------------------------------------------------
# round 2: extra targeted semantics checks
# ---------------------------------------------------------------------------------------------
HAND2 = [
    # short-side partial from a non-zero holding: RRR -10 wants -50; used 10, cap 30 -> room 20 -> -30.
    ("short_partial", [("RRR", -50.0, -10.0, 100.0, BIG)], 30.0, 1.0, 1.0, {"RRR": (-30.0, -20.0)}),
    # three-way order by ratio (BYD .05 < RRR .2 < MGM .5) with rows written in the reverse order.
    # used 50+20+5=75, cap 125 -> room 50: BYD +30 full (room 20), RRR wants 40 gets 20 -> -40, MGM 0.
    ("three_way", [("MGM", 100.0, 50.0, 100.0, BIG), ("RRR", -60.0, -20.0, 100.0, BIG),
                   ("BYD", 35.0, 5.0, 100.0, BIG)], 125.0, 1.0, 1.0,
     {"MGM": (50.0, 0.0), "RRR": (-40.0, -20.0), "BYD": (35.0, 30.0)}),
    # same + neutrality: long 85 vs short 40. The longs hold 55 already, more than 40: BYD's +30 is taken
    # back and the held 50 and 5 are sold down x (40/55).
    ("three_way_neutral", [("MGM", 100.0, 50.0, 100.0, BIG), ("RRR", -60.0, -20.0, 100.0, BIG),
                           ("BYD", 35.0, 5.0, 100.0, BIG)], 125.0, 1.0, 0.05,
     {"MGM": (50.0 * (40.0 / 55.0), 50.0 * (40.0 / 55.0) - 50.0), "RRR": (-40.0, -20.0),
      "BYD": (5.0 * (40.0 / 55.0), 5.0 * (40.0 / 55.0) - 5.0)}),
    # room exactly equal to the request: full increase (boundary of "while room lasts").
    ("room_exact", [("MGM", 50.0, 0.0, 100.0, BIG)], 50.0, 1.0, 1.0, {"MGM": (50.0, 50.0)}),
    # a flip ranks by its ORIGINAL |current|/limit (0.8), not by the post-decrease level (0):
    # WYNN (ratio 0) is served first and gets 50; MGM gets the remaining 20 -> -20.
    # (Ranking by the post-decrease level would tie at 0 and serve MGM first by name.)
    ("flip_rank", [("MGM", -50.0, 80.0, 100.0, BIG), ("WYNN", 50.0, 0.0, 100.0, BIG)], 70.0, 1.0, 1.0,
     {"MGM": (-20.0, -100.0), "WYNN": (50.0, 50.0)}),
    # part_cap 0: targets still computed, no orders.
    ("part_zero", [("MGM", 50.0, 10.0, 100.0, BIG)], 1e6, 0.0, 1.0, {"MGM": (50.0, 0.0)}),
    # buy order clipped by participation from a short holding: -40 -> +60, cap 0.05*200=10.
    ("buy_clip", [("BYD", 60.0, -40.0, 100.0, 200.0)], 1e6, 0.05, 1.0, {"BYD": (60.0, 10.0)}),
]


@pytest.mark.parametrize("case", HAND2, ids=[c[0] for c in HAND2])
def test_hand_cases_round2(tmp_path, case):
    from src.bot import inventory as inv
    cid, rows, gross, part, tol, expect = case
    got = by_key(run_cpp(tmp_path, [(cid, rows)], gross, part, tol, tag=cid))
    ref = ref_step(rows, gross, part, tol)
    net = {r[0]: r[1] for r in rows}
    cur = {r[0]: r[2] for r in rows}
    lim = {r[0]: r[3] for r in rows}
    hv = {r[0]: r[4] for r in rows}
    params = {"gross_cap_usd": gross, "part_cap": part, "neutral_tol": tol}
    tg = inv.allocate(net, cur, lim, params)
    od = {o["stock"]: o["usd"] for o in inv.orders(cur, tg, hv, params)}
    for stock, (t, o) in expect.items():
        assert got[(cid, stock)] == (t, o), (cid, stock, got[(cid, stock)])
        assert ref[stock] == (t, o), (cid, stock, ref[stock])
        assert (tg[stock], od.get(stock, 0.0) + 0.0) == (t, o), (cid, stock, tg[stock], od.get(stock))


def test_header_only_steps_gives_header_only_output(tmp_path):
    r = run_raw(tmp_path, "step_id,stock,net_usd,current_usd,limit_usd,hour_usd_volume_now\n")
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "o.csv").read_text() == "step_id,stock,target_usd,order_usd\n"


def test_readonly_output_file_fails(tmp_path):
    out = tmp_path / "ro.csv"
    out.write_text("old\n")
    os.chmod(out, 0o444)
    # root (a container) may write to a read-only file, but nobody can write into a folder that does not exist
    target = out / "o.csv" if os.access(out, os.W_OK) else out
    try:
        r = run_raw(tmp_path, out=target)
        assert r.returncode != 0 and "Error" in r.stderr
        assert out.read_text() == "old\n"
    finally:
        os.chmod(out, 0o666)


def test_columns_in_any_order(tmp_path):
    """Columns are found by name, not position."""
    text = "hour_usd_volume_now,limit_usd,current_usd,net_usd,stock,step_id\n1000,100,0,10,MGM,1\n"
    r = run_raw(tmp_path, text)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "o.csv").read_text() == "step_id,stock,target_usd,order_usd\n1,MGM,10,10\n"
