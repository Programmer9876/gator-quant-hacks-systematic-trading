"""
Independent verifier (round 1) of "cpp_parity_real": the C++ `ml_trainer inventory` subcommand (contract C2) must agree
EXACTLY with the Python rules (contract C1: allocate() then orders()) on every row of the real backtest steps in
sandbox/mft/backtest/parity/ (main set, plus the extra_hedged and extra_capacity_x25 sets when present).

This file does NOT reuse the builder's parity_real.py. It:
  * snapshots steps.csv / params.csv / python_out.csv and the exe into a temp folder (other jobs may rewrite them),
  * runs the exe itself, parses every number with Python's own float() (exactly rounded) and compares the IEEE-754
    BIT PATTERNS (so -0.0 vs 0.0 and 1-ulp changes count as mismatches),
  * compares three ways: C++ vs recorded python_out.csv, C++ vs a fresh replay through src/bot/inventory.py, and C++ vs a
    clean-room reference written here straight from the C1 text (so C++ and Python are not just copying each other),
  * checks the printed text is %.17g of the value, keys/order equal steps.csv, and contract invariants hold on the output,
  * times the C++ command and the Python replay and prints rows/s (run pytest with -s to see the numbers).
"""
import src  # noqa: F401  (always first: puts this process under the memory cap)

import hashlib
import math
import shutil
import struct
import subprocess
import time
from pathlib import Path

import pytest

from src.bot import inventory as inv

ROOT = Path(__file__).resolve().parents[1]
PARITY = ROOT / "sandbox" / "mft" / "backtest" / "parity"
EXE = ROOT / "cpp" / "ml_trainer" / "build" / "ml_trainer.exe"
SETS = {"main": PARITY, "extra_hedged": PARITY / "extra_hedged", "extra_capacity_x25": PARITY / "extra_capacity_x25"}
STOCK_ORDER = ["MGM", "WYNN", "RRR", "BYD"]


# ---------------------------------------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------------------------------------
def bits(x: float) -> int:
    """The 64-bit pattern of a double (so 0.0 and -0.0 differ, and every ulp counts)."""
    return struct.unpack("<q", struct.pack("<d", x))[0]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path: Path):
    """CSV as (header, list of cell lists); CRLF and LF both accepted; blank lines skipped."""
    with open(path, "r", encoding="utf-8", newline="") as f:
        lines = [ln.rstrip("\r\n") for ln in f]
    lines = [ln for ln in lines if ln.strip()]
    return lines[0].split(","), [ln.split(",") for ln in lines[1:]]


def read_steps(path: Path):
    """steps.csv -> list of steps, each a list of (step_id, stock, net, cur, lim, vol) in file order."""
    header, rows = read_rows(path)
    assert header == ["step_id", "stock", "net_usd", "current_usd", "limit_usd", "hour_usd_volume_now"], header
    steps, last = [], None
    for r in rows:
        rec = (r[0], r[1], float(r[2]), float(r[3]), float(r[4]), float(r[5]))
        if r[0] != last:
            steps.append([])
            last = r[0]
        steps[-1].append(rec)
    return steps


def read_params(path: Path) -> dict:
    header, rows = read_rows(path)
    assert header == ["key", "value"]
    return {k: float(v) for k, v in rows}


def read_out(path: Path):
    """out.csv -> list of (step_id, stock, target, order, target_text, order_text)."""
    header, rows = read_rows(path)
    assert header == ["step_id", "stock", "target_usd", "order_usd"], header
    return [(r[0], r[1], float(r[2]), float(r[3]), r[2], r[3]) for r in rows]


def compare(a, b) -> dict:
    """Bitwise comparison of two outputs (lists from read_out or replays: (sid, stock, target, order, ...))."""
    res = {"rows_a": len(a), "rows_b": len(b), "key_mismatch": 0, "target_mismatch": 0, "order_mismatch": 0,
           "max_abs_target": 0.0, "max_abs_order": 0.0, "first_bad": None}
    if len(a) != len(b):
        res["first_bad"] = "row count"
        return res
    for i, (x, y) in enumerate(zip(a, b)):
        bad = False
        if (x[0], x[1]) != (y[0], y[1]):
            res["key_mismatch"] += 1
            bad = True
        if bits(x[2]) != bits(y[2]):
            res["target_mismatch"] += 1
            res["max_abs_target"] = max(res["max_abs_target"], abs(x[2] - y[2]))
            bad = True
        if bits(x[3]) != bits(y[3]):
            res["order_mismatch"] += 1
            res["max_abs_order"] = max(res["max_abs_order"], abs(x[3] - y[3]))
            bad = True
        if bad and res["first_bad"] is None:
            res["first_bad"] = (i, x[:4], y[:4])
    return res


def exact(res) -> bool:
    return (res["rows_a"] == res["rows_b"] and res["key_mismatch"] == 0
            and res["target_mismatch"] == 0 and res["order_mismatch"] == 0)


# ---------------------------------------------------------------------------------------------------------------------
# replay 1: the project's Python rules (src/bot/inventory.py)
# ---------------------------------------------------------------------------------------------------------------------
def replay_inventory(steps, prm):
    p = {"gross_cap_usd": prm["gross_cap_usd"], "part_cap": prm["part_cap"], "neutral_tol": prm["neutral_tol"]}
    out = []
    for st in steps:
        net = {s: n for (_, s, n, _, _, _) in st}
        cur = {s: c for (_, s, _, c, _, _) in st}
        lim = {s: l for (_, s, _, _, l, _) in st}
        vol = {s: v for (_, s, _, _, _, v) in st}
        tgt = inv.allocate(net, cur, lim, p)
        od = {o["stock"]: o["usd"] for o in inv.orders(cur, tgt, vol, p)}
        for (sid, s, _, _, _, _) in st:
            out.append((sid, s, tgt[s] + 0.0, od.get(s, 0.0) + 0.0))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# replay 2: clean-room reference written from the C1 contract text only
# ---------------------------------------------------------------------------------------------------------------------
def _sgn(x):
    return 1.0 if x > 0 else (-1.0 if x < 0 else 0.0)


def ref_step(st, gross_cap, part_cap, neutral_tol):
    """C1 allocate() then orders() for one step, written independently ('compute in the order written')."""
    names = [r[1] for r in st]
    net = {r[1]: r[2] for r in st}
    cur = {r[1]: r[3] for r in st}
    lim = {r[1]: r[4] for r in st}
    vol = {r[1]: r[5] for r in st}
    # (1) clip each |net| to its limit
    t = {s: (net[s] if abs(net[s]) <= lim[s] else math.copysign(lim[s], net[s])) for s in names}
    # (2) decreases always allowed; a sign change goes to 0 first
    after, inc = {}, {}
    for s in names:
        c = cur[s]
        if t[s] == 0.0:
            after[s] = 0.0
        elif c != 0.0 and _sgn(t[s]) != _sgn(c):
            after[s], inc[s] = 0.0, abs(t[s])
        elif abs(t[s]) <= abs(c):
            after[s] = t[s]
        else:
            after[s], inc[s] = c, abs(t[s]) - abs(c)
    # (3) increases compete for room, least allocated (|current|/limit) first, ties by name
    room = max(gross_cap - sum(abs(after[s]) for s in names), 0.0)
    target, room_short = dict(after), False
    for s in sorted(inc, key=lambda s: (abs(cur[s]) / lim[s], s)):
        if inc[s] <= room:
            target[s] = t[s]
            room = room - inc[s]
        else:
            target[s] = after[s] + _sgn(t[s]) * room
            room, room_short = 0.0, True
    # (4) neutrality: the larger side comes down to the smaller one; after a room shortage its increases go first
    long_ = sum(target[s] for s in names if target[s] > 0)
    short_ = sum(-target[s] for s in names if target[s] < 0)
    gross = long_ + short_
    if gross > 0 and abs(long_ - short_) > neutral_tol * gross:
        big, small = max(long_, short_), min(long_, short_)
        side = [s for s in names if (target[s] > 0 if long_ > short_ else target[s] < 0)]
        held = sum(abs(after[s]) for s in side)
        for s in side:
            if not room_short:
                target[s] = target[s] * (small / big)
            elif held < small:
                target[s] = after[s] + (target[s] - after[s]) * ((small - held) / (big - held))
            elif held - small <= neutral_tol * (held + small):
                target[s] = after[s]
            else:
                target[s] = after[s] * (small / held)
    # orders: clip(target - current, +/- part_cap * volume_now)
    out = []
    for s in names:
        cap = part_cap * vol[s]
        d = target[s] - cur[s]
        o = cap if d > cap else (-cap if d < -cap else d)
        out.append((st[0][0], s, target[s] + 0.0, o + 0.0))
    return out


def replay_reference(steps, prm):
    out = []
    for st in steps:
        out.extend(ref_step(st, prm["gross_cap_usd"], prm["part_cap"], prm["neutral_tol"]))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# fixtures: snapshot inputs + exe, run C++ once per set
# ---------------------------------------------------------------------------------------------------------------------
def run_exe(exe: Path, folder: Path, out_name="cpp_out.csv"):
    t0 = time.perf_counter()
    r = subprocess.run([str(exe), "inventory", "--steps", str(folder / "steps.csv"), "--params",
                        str(folder / "params.csv"), "--out", str(folder / out_name)], capture_output=True, text=True)
    return r, time.perf_counter() - t0


@pytest.fixture(scope="module")
def snap(tmp_path_factory):
    if not EXE.exists() or not (PARITY / "steps.csv").exists():
        pytest.skip("exe or parity inputs missing")
    base = tmp_path_factory.mktemp("cpp_parity_real")
    exe = base / "ml_trainer.exe"
    shutil.copy2(EXE, exe)
    assert sha(exe) == sha(EXE), "exe changed while copying"
    data = {"exe": exe, "exe_sha": sha(exe), "sets": {}}
    for name, src_dir in SETS.items():
        if not (src_dir / "steps.csv").exists():
            continue
        d = base / name
        d.mkdir()
        for fn in ("steps.csv", "params.csv", "python_out.csv"):
            shutil.copy2(src_dir / fn, d / fn)
            assert sha(d / fn) == sha(src_dir / fn), f"{name}/{fn} changed while copying"
        r, secs = run_exe(exe, d)
        assert r.returncode == 0, f"{name}: exe failed rc={r.returncode} stderr={r.stderr[-500:]}"
        steps = read_steps(d / "steps.csv")
        prm = read_params(d / "params.csv")
        data["sets"][name] = {"dir": d, "steps": steps, "params": prm, "cpp": read_out(d / "cpp_out.csv"),
                              "py_rec": read_out(d / "python_out.csv"), "cpp_secs_first": secs}
    return data


# ---------------------------------------------------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------------------------------------------------
def test_comparator_has_power():
    """The bitwise comparator catches a 1-ulp change, a -0.0, a key swap and a missing row."""
    a = [("s1", "MGM", 100.0, 0.0), ("s1", "WYNN", 0.0, 5.0)]
    assert exact(compare(a, list(a)))
    assert not exact(compare(a, [("s1", "MGM", math.nextafter(100.0, 1e9), 0.0), a[1]]))
    assert not exact(compare(a, [("s1", "MGM", 100.0, -0.0), a[1]]))
    assert not exact(compare(a, [a[1], a[0]]))
    assert not exact(compare(a, a[:1]))


def test_main_set_present_and_shape(snap):
    """Main set exists; every step has the 4 stocks in MGM, WYNN, RRR, BYD order; ~25k steps."""
    assert "main" in snap["sets"]
    for name, s in snap["sets"].items():
        steps = s["steps"]
        assert len(steps) > 1000, name
        assert all([r[1] for r in st] == STOCK_ORDER for st in steps), name
        ids = [st[0][0] for st in steps]
        assert len(set(ids)) == len(ids), f"{name}: a step_id appears in two separate blocks"
        print(f"\n[{name}] steps={len(steps)} rows={sum(len(st) for st in steps)} params={s['params']}")


@pytest.mark.parametrize("name", list(SETS))
def test_cpp_equals_recorded_python_bitwise(snap, name):
    if name not in snap["sets"]:
        pytest.skip(f"{name} not present")
    s = snap["sets"][name]
    res = compare(s["cpp"], s["py_rec"])
    print(f"\n[{name}] C++ vs recorded python_out: {res}")
    assert exact(res), res
    # keys and row order equal steps.csv
    keys = [(r[0], r[1]) for st in s["steps"] for r in st]
    assert keys == [(r[0], r[1]) for r in s["cpp"]]


@pytest.mark.parametrize("name", list(SETS))
def test_cpp_equals_fresh_python_replay_bitwise(snap, name):
    """Recorded python_out could be stale; replay every step through src/bot/inventory.py now and compare to C++."""
    if name not in snap["sets"]:
        pytest.skip(f"{name} not present")
    s = snap["sets"][name]
    rep = replay_inventory(s["steps"], s["params"])
    res = compare(s["cpp"], rep)
    print(f"\n[{name}] C++ vs fresh inventory.py replay: {res}")
    assert exact(res), res


@pytest.mark.parametrize("name", list(SETS))
def test_cpp_equals_clean_room_contract_reference(snap, name):
    """C++ vs a reference written here from the C1 text (not from either implementation)."""
    if name not in snap["sets"]:
        pytest.skip(f"{name} not present")
    s = snap["sets"][name]
    ref = replay_reference(s["steps"], s["params"])
    res = compare(s["cpp"], ref)
    print(f"\n[{name}] C++ vs clean-room C1 reference: {res}")
    assert exact(res), res


@pytest.mark.parametrize("name", list(SETS))
def test_output_text_is_g17_and_no_negative_zero(snap, name):
    """C2 says 17 significant digits: every printed cell equals format(value, '.17g'); no '-0' anywhere."""
    if name not in snap["sets"]:
        pytest.skip(f"{name} not present")
    bad = 0
    for (_, _, t, o, tt, ot) in snap["sets"][name]["cpp"]:
        if tt != format(t, ".17g") or ot != format(o, ".17g"):
            bad += 1
        if (t == 0 and tt != "0") or (o == 0 and ot != "0"):
            bad += 1
    assert bad == 0


@pytest.mark.parametrize("name", list(SETS))
def test_contract_invariants_on_cpp_output(snap, name):
    """Properties C1 promises, checked on the C++ output of the real steps."""
    if name not in snap["sets"]:
        pytest.skip(f"{name} not present")
    s = snap["sets"][name]
    prm = s["params"]
    cpp = s["cpp"]
    i = 0
    viol = {"limit": 0, "order_cap": 0, "gross": 0, "sign": 0, "neutral": 0, "decrease_blocked": 0}
    for st in s["steps"]:
        rows = cpp[i:i + len(st)]
        i += len(st)
        gross_after_dec = 0.0
        for (r, o) in zip(st, rows):
            _, _, net, cur, lim, vol = r
            tgt, od = o[2], o[3]
            if abs(tgt) > lim:
                viol["limit"] += 1
            if abs(od) > prm["part_cap"] * vol:
                viol["order_cap"] += 1
            if tgt != 0 and _sgn(tgt) != _sgn(net):
                viol["sign"] += 1
            # a decrease (same side, smaller) or a flatten must never be refused for lack of room
            t = net if abs(net) <= lim else math.copysign(lim, net)
            if (t == 0 or (_sgn(t) == _sgn(cur) and abs(t) <= abs(cur))) and prm["neutral_tol"] >= 1 and tgt != t:
                viol["decrease_blocked"] += 1
            gross_after_dec += min(abs(cur), abs(t)) if _sgn(t) == _sgn(cur) else 0.0
        gross = sum(abs(o[2]) for o in rows)
        # increases never push gross above the cap (unless decreases alone already leave it above)
        if gross > max(prm["gross_cap_usd"], gross_after_dec) * (1 + 1e-12) + 1e-6:
            viol["gross"] += 1
        long_ = sum(o[2] for o in rows if o[2] > 0)
        short_ = sum(-o[2] for o in rows if o[2] < 0)
        if long_ + short_ > 0 and abs(long_ - short_) > prm["neutral_tol"] * (long_ + short_) * (1 + 1e-9) + 1e-6:
            viol["neutral"] += 1
    print(f"\n[{name}] invariant violations: {viol}")
    assert all(v == 0 for v in viol.values()), viol


def test_python_sum_compensation_case(snap, tmp_path):
    """A hand-made step where CPython's compensated sum() differs from a plain loop: C++ (default py_sum=1) must follow
    inventory.py; also flipping one target bit in C++ output is caught by the comparator."""
    exe = snap["exe"]
    # |positions after decreases| = 1, 1e16, 1, 1: a plain loop gives 1e16, CPython's sum() gives 1e16 + 4.
    # With gross_cap = 1e16 + 4 the room is 4 (RRR's +2 fully granted) under a plain loop but 0 under sum().
    steps = [("x0", "MGM", 1.0, 1.0, 10.0, 1e9), ("x0", "WYNN", 1e16, 1e16, 2e16, 1e9),
             ("x0", "RRR", 3.0, 1.0, 10.0, 1e9), ("x0", "BYD", 1.0, 1.0, 10.0, 1e9)]
    plain = 0.0
    for v in (1.0, 1e16, 1.0, 1.0):
        plain += v
    assert plain != sum([1.0, 1e16, 1.0, 1.0]), "case does not separate the two summations"
    with open(tmp_path / "steps.csv", "w", newline="\n") as f:
        f.write("step_id,stock,net_usd,current_usd,limit_usd,hour_usd_volume_now\n")
        for r in steps:
            f.write(",".join([r[0], r[1]] + [format(v, ".17g") for v in r[2:]]) + "\n")
    with open(tmp_path / "params.csv", "w", newline="\n") as f:
        f.write("key,value\ngross_cap_usd,10000000000000004\npart_cap,1\nneutral_tol,1\n")
    r, _ = run_exe(exe, tmp_path)
    assert r.returncode == 0, r.stderr
    cpp = read_out(tmp_path / "cpp_out.csv")
    prm = read_params(tmp_path / "params.csv")
    st = read_steps(tmp_path / "steps.csv")
    assert exact(compare(cpp, replay_inventory(st, prm)))
    assert exact(compare(cpp, replay_reference(st, prm)))
    assert cpp[2][2] == 1.0, f"RRR should get no room under CPython's sum(): {cpp[2]}"
    flipped = struct.unpack("<d", struct.pack("<q", bits(cpp[0][2]) ^ 1))[0]   # last mantissa bit flipped
    mutated = [cpp[0][:2] + (flipped,) + cpp[0][3:]] + cpp[1:]
    assert not exact(compare(mutated, cpp))


def test_speed_rows_per_second(snap):
    """C++ whole command vs Python (parse + allocate + orders) on the main set; prints rows/s (approximate on a busy box)."""
    s = snap["sets"]["main"]
    d = s["dir"]
    rows = sum(len(st) for st in s["steps"])
    cpp_times = []
    for _ in range(5):
        r, secs = run_exe(snap["exe"], d, "cpp_speed.csv")
        assert r.returncode == 0
        cpp_times.append(secs)
    assert (d / "cpp_speed.csv").read_bytes() == (d / "cpp_out.csv").read_bytes(), "C++ output not deterministic"
    py_times = []
    for _ in range(2):
        t0 = time.perf_counter()
        st = read_steps(d / "steps.csv")
        replay_inventory(st, read_params(d / "params.csv"))
        py_times.append(time.perf_counter() - t0)
    c, p = sorted(cpp_times)[len(cpp_times) // 2], min(py_times)
    print(f"\n[speed] rows={rows}: C++ median {c:.3f}s = {rows / c:,.0f} rows/s; "
          f"Python best {p:.3f}s = {rows / p:,.0f} rows/s; ratio {p / c:.1f}x")
    assert c < p, "C++ slower than Python"
