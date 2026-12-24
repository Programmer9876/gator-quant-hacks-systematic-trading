"""
parity_real.py -- does the C++ core (ml_trainer inventory) give EXACTLY the same numbers as the Python
rules (src/bot/inventory.py allocate() + orders()) on the REAL decision steps of the v2 backtest?

Run from the project root:   python -m sandbox.mft.parity.real.parity_real      (or: python <this file>)

Inputs (written by src/mft/walkforward.py, read-only here), folder sandbox/mft/backtest/parity/:
    steps.csv       step_id,stock,net_usd,current_usd,limit_usd,hour_usd_volume_now   (every step the backtest took)
    params.csv      key,value                                                         (gross_cap_usd, part_cap, neutral_tol)
    python_out.csv  step_id,stock,target_usd,order_usd   what Python produced INSIDE the backtest (17 significant digits)
The same three files also exist in extra_hedged/ (neutrality rule on) and extra_capacity_x25/ (limits bind).

What this script does, per set
  1. snapshots the three input files and the C++ exe into sandbox/mft/parity/real/ (other jobs may rewrite the
     originals while we work; hashes before and after the copy must agree),
  2. runs  ml_trainer inventory --steps .. --params .. --out ..  several times (wall clock, whole process, including
     reading steps.csv and writing the output),
  3. REPLAYS the same steps through src/bot/inventory.py here (a second, independent Python run, not the recorded file),
  4. compares three pairs bit for bit (the 64-bit pattern of every double, so 0.0 vs -0.0 and 1-ulp differences count):
       cpp_out  vs  python_out.csv (recorded)      <- the requirement
       replay   vs  python_out.csv (recorded)      <- the recorded file really is what the Python rules give
       cpp_out  vs  replay
  5. times Python: core only (allocate+orders on parsed numbers) and end to end (read csv, core, write csv),
  6. power check: flips ONE bit in ONE number of a copy of cpp_out and shows the comparison catches it.

Outputs: sandbox/mft/parity/real/report.json and report.txt.
"""
import sys
from pathlib import Path

# make `import src` work when this file is run directly (python sandbox/mft/parity/real/parity_real.py)
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import src  # noqa: E402,F401  (project rule: every python process imports src first -> memory cap)

import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

from src.bot import inventory as inv  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]                                     # .../sandbox/mft/parity/real -> project root
SRC_PARITY = ROOT / "sandbox" / "mft" / "backtest" / "parity"
_BUILD = ROOT / "cpp" / "ml_trainer" / "build"            # a CMake build on Linux / macOS may be called ml_trainer
EXE = max((f for f in (_BUILD / "ml_trainer.exe", _BUILD / "ml_trainer") if f.is_file()), key=lambda f: f.stat().st_mtime,
          default=_BUILD / "ml_trainer.exe")
SETS = {"main": SRC_PARITY, "extra_hedged": SRC_PARITY / "extra_hedged",
        "extra_capacity_x25": SRC_PARITY / "extra_capacity_x25"}
PARAM_KEYS = ("gross_cap_usd", "part_cap", "neutral_tol")


# ------------------------------------------------------------------------------------------------
# Small helpers
# ------------------------------------------------------------------------------------------------
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def g17(x):
    """The text form both sides use: 17 significant digits, and -0.0 written as 0."""
    return format(float(x) + 0.0, ".17g")


def read_steps(path):
    """steps.csv -> (step_ids, stocks, groups). groups = list of (list of row indices) per step, in order of first
    appearance; inside a step the rows keep file order (sums depend on that order). Values are float() of the text,
    which is exactly rounded like the C++ side's from_chars."""
    step_ids, stocks, vals = [], [], []
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        for r in rd:
            step_ids.append(r["step_id"])
            stocks.append(r["stock"])
            vals.append((float(r["net_usd"]), float(r["current_usd"]), float(r["limit_usd"]),
                         float(r["hour_usd_volume_now"])))
    groups = {}
    for i, sid in enumerate(step_ids):
        groups.setdefault(sid, []).append(i)
    return step_ids, stocks, vals, list(groups.values())


def read_params(path):
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[r["key"]] = float(r["value"])
    return out


def load_out(path):
    """out csv -> (step_ids, stocks, target float64 array, order float64 array)."""
    sids, stocks, tgt, od = [], [], [], []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sids.append(r["step_id"])
            stocks.append(r["stock"])
            tgt.append(float(r["target_usd"]))
            od.append(float(r["order_usd"]))
    return sids, stocks, np.array(tgt, dtype=np.float64), np.array(od, dtype=np.float64)


def write_out(path, step_ids, stocks, target, order):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("step_id,stock,target_usd,order_usd\n")
        for sid, s, t, o in zip(step_ids, stocks, target, order):
            f.write(f"{sid},{s},{g17(t)},{g17(o)}\n")


# ------------------------------------------------------------------------------------------------
# The Python side: the rules of src/bot/inventory.py, one step at a time
# ------------------------------------------------------------------------------------------------
def python_core(stocks, vals, groups, params):
    """allocate() then orders() for every step. Returns (target, order) float64 arrays in file row order.
    A stock that gets no order has order 0.0 (inventory.orders() skips zero orders)."""
    n = len(stocks)
    target = np.zeros(n)
    order = np.zeros(n)
    for idx in groups:
        net = {stocks[i]: vals[i][0] for i in idx}
        cur = {stocks[i]: vals[i][1] for i in idx}
        lim = {stocks[i]: vals[i][2] for i in idx}
        vol = {stocks[i]: vals[i][3] for i in idx}
        tgt = inv.allocate(net, cur, lim, params)
        od = {o["stock"]: o["usd"] for o in inv.orders(cur, tgt, vol, params)}
        for i in idx:
            target[i] = tgt[stocks[i]] + 0.0
            order[i] = od.get(stocks[i], 0.0) + 0.0
    return target, order


def python_end_to_end(steps_path, params_path, out_path):
    """What the C++ command does, done in Python: read both csv files, run the rules, write the output csv."""
    step_ids, stocks, vals, groups = read_steps(steps_path)
    params = read_params(params_path)
    target, order = python_core(stocks, vals, groups, params)
    write_out(out_path, step_ids, stocks, target, order)
    return len(step_ids)


def coverage(stocks, vals, groups, params):
    """How many real steps exercised each branch of the rules (so 'exact' is not exact only on easy steps).
    Counts steps (not rows) from the diagnostics of inventory._allocate()."""
    c = dict.fromkeys(["steps", "any_net_signal", "any_open_position", "limit_clips_a_net", "limit_is_zero_with_signal",
                       "decrease_or_flatten", "flip_through_zero", "increase_request", "room_short_partial_or_zero_grant",
                       "two_or_more_compete_for_room", "neutral_side_scaled", "order_capped_by_volume",
                       "zero_volume_blocks_order"], 0)
    for idx in groups:
        net = {stocks[i]: vals[i][0] for i in idx}
        cur = {stocks[i]: vals[i][1] for i in idx}
        lim = {stocks[i]: vals[i][2] for i in idx}
        vol = {stocks[i]: vals[i][3] for i in idx}
        tgt, info = inv._allocate(net, cur, lim, params)
        c["steps"] += 1
        c["any_net_signal"] += any(v != 0 for v in net.values())
        c["any_open_position"] += any(v != 0 for v in cur.values())
        c["limit_clips_a_net"] += any(abs(info["clipped"][s]) < abs(net[s]) for s in net)
        c["limit_is_zero_with_signal"] += any(net[s] != 0 and lim[s] == 0 for s in net)
        c["decrease_or_flatten"] += any(abs(tgt[s]) < abs(cur[s]) for s in cur)
        c["flip_through_zero"] += any(cur[s] * info["clipped"][s] < 0 for s in cur)
        c["increase_request"] += bool(info["requests"])
        c["room_short_partial_or_zero_grant"] += any(info["grants"][s] < info["requests"][s] for s in info["requests"])
        c["two_or_more_compete_for_room"] += len(info["requests"]) >= 2
        c["neutral_side_scaled"] += info["neutral_side_scaled"] is not None
        capped = False
        zero_vol = False
        for s in tgt:
            want = tgt[s] - cur[s]
            cap = params["part_cap"] * vol[s]
            capped = capped or abs(want) > cap > 0
            zero_vol = zero_vol or (want != 0 and cap == 0)
        c["order_capped_by_volume"] += capped
        c["zero_volume_blocks_order"] += zero_vol
    return {k: int(v) for k, v in c.items()}


# ------------------------------------------------------------------------------------------------
# Bit-exact comparison
# ------------------------------------------------------------------------------------------------
def _bits(a):
    return np.ascontiguousarray(a, dtype=np.float64).view(np.uint64)


def compare_arrays(name_a, a, name_b, b, keys_a=None, keys_b=None):
    """Compare two (target, order) pairs bit for bit. a, b = (target, order) arrays. Returns a dict."""
    res = {"pair": f"{name_a} vs {name_b}", "rows_a": int(len(a[0])), "rows_b": int(len(b[0]))}
    res["keys_equal"] = (keys_a == keys_b) if (keys_a is not None and keys_b is not None) else None
    if len(a[0]) != len(b[0]):
        res.update({"rows_compared": 0, "target_bit_mismatches": None, "order_bit_mismatches": None,
                    "rows_with_any_mismatch": None, "exact": False, "examples": []})
        return res
    bad_t = _bits(a[0]) != _bits(b[0])
    bad_o = _bits(a[1]) != _bits(b[1])
    bad = bad_t | bad_o
    res["rows_compared"] = int(len(a[0]))
    res["target_bit_mismatches"] = int(bad_t.sum())
    res["order_bit_mismatches"] = int(bad_o.sum())
    res["rows_with_any_mismatch"] = int(bad.sum())
    with np.errstate(invalid="ignore"):
        res["max_abs_diff_target"] = float(np.nanmax(np.abs(a[0] - b[0]))) if len(a[0]) else 0.0
        res["max_abs_diff_order"] = float(np.nanmax(np.abs(a[1] - b[1]))) if len(a[1]) else 0.0
    res["exact"] = bool(not bad.any() and res["keys_equal"] is not False)
    res["examples"] = [{"row": int(i), "a": [float(a[0][i]), float(a[1][i])], "b": [float(b[0][i]), float(b[1][i])]}
                       for i in np.flatnonzero(bad)[:5]]
    return res


def text_identical(path_a, path_b):
    """True when the two files hold the same text (line endings ignored). Stricter than the numbers: also catches a
    different number format, though equal numbers are what the rule needs."""
    with open(path_a, "rb") as fa, open(path_b, "rb") as fb:
        return fa.read().replace(b"\r\n", b"\n") == fb.read().replace(b"\r\n", b"\n")


# ------------------------------------------------------------------------------------------------
# The C++ side
# ------------------------------------------------------------------------------------------------
def run_cpp(exe, steps, params, out):
    """Run the inventory subcommand once. Returns (returncode, wall seconds, stderr tail)."""
    t0 = time.perf_counter()
    r = subprocess.run([str(exe), "inventory", "--steps", str(steps), "--params", str(params), "--out", str(out)],
                       capture_output=True, text=True)
    return r.returncode, time.perf_counter() - t0, r.stderr[-400:]


def snapshot(src_file, dst_file):
    """Copy a file and check it did not change while copying (hash before == hash of the copy == hash after)."""
    h1 = sha256(src_file)
    shutil.copyfile(src_file, dst_file)
    h2 = sha256(dst_file)
    h3 = sha256(src_file)
    if not (h1 == h2 == h3):
        raise RuntimeError(f"{src_file} changed while it was being copied; run again")
    return h2


# ------------------------------------------------------------------------------------------------
# One set
# ------------------------------------------------------------------------------------------------
def run_set(name, folder, exe, cpp_repeats=7, py_core_repeats=3, py_e2e_repeats=3, log=print):
    work = HERE / name
    work.mkdir(parents=True, exist_ok=True)
    hashes = {fn: snapshot(folder / fn, work / fn) for fn in ("steps.csv", "params.csv", "python_out.csv")}
    steps, params_p, rec_p = work / "steps.csv", work / "params.csv", work / "python_out.csv"
    step_ids, stocks, vals, groups = read_steps(steps)
    params = read_params(params_p)
    n_rows, n_steps = len(step_ids), len(groups)
    log(f"[{name}] {n_steps} steps, {n_rows} rows, params {params}")

    # --- C++ runs (the first output is kept; later runs must write the same bytes)
    cpp_out = work / "cpp_out.csv"
    walls, first_digest = [], None
    for k in range(cpp_repeats):
        tmp = work / f"cpp_out_run{k}.csv"
        rc, wall, err = run_cpp(exe, steps, params_p, tmp)
        if rc != 0:
            raise RuntimeError(f"ml_trainer inventory failed (code {rc}): {err}")
        walls.append(wall)
        d = sha256(tmp)
        if first_digest is None:
            first_digest = d
            shutil.copyfile(tmp, cpp_out)
        tmp.unlink()
        if d != first_digest:
            raise RuntimeError("C++ output changed between two runs of the same input (not deterministic)")
    log(f"[{name}] C++ wall seconds per run: {[round(w, 4) for w in walls]}")

    # --- Python replay (independent of the recorded file) and its timing
    core_times = []
    for _ in range(py_core_repeats):
        t0 = time.perf_counter()
        replay = python_core(stocks, vals, groups, params)
        core_times.append(time.perf_counter() - t0)
    e2e_times = []
    replay_csv = work / "python_replay.csv"
    for _ in range(py_e2e_repeats):
        t0 = time.perf_counter()
        python_end_to_end(steps, params_p, replay_csv)
        e2e_times.append(time.perf_counter() - t0)
    log(f"[{name}] Python core seconds {[round(t, 3) for t in core_times]}, end to end {[round(t, 3) for t in e2e_times]}")

    # --- comparisons
    c_ids, c_st, c_t, c_o = load_out(cpp_out)
    r_ids, r_st, r_t, r_o = load_out(rec_p)
    in_keys = list(zip(step_ids, stocks))
    cpp_keys, rec_keys = list(zip(c_ids, c_st)), list(zip(r_ids, r_st))
    cmp_main = compare_arrays("C++ out", (c_t, c_o), "recorded python_out.csv", (r_t, r_o), cpp_keys, rec_keys)
    cmp_main["keys_equal_to_steps_csv"] = bool(cpp_keys == in_keys and rec_keys == in_keys)
    cmp_main["text_identical"] = text_identical(cpp_out, rec_p)
    cmp_replay = compare_arrays("Python replay", replay, "recorded python_out.csv", (r_t, r_o), in_keys, rec_keys)
    cmp_cpp_replay = compare_arrays("C++ out", (c_t, c_o), "Python replay", replay, cpp_keys, in_keys)

    # --- power check: flip the lowest bit of ONE target in a copy of the C++ output, and the comparison must notice
    t_mut = c_t.copy()
    j = int(np.flatnonzero(t_mut != 0)[len(t_mut[t_mut != 0]) // 2]) if (t_mut != 0).any() else 0
    t_mut.view(np.uint64)[j] ^= np.uint64(1)
    power = compare_arrays("C++ out with 1 bit flipped", (t_mut, c_o), "recorded python_out.csv", (r_t, r_o), cpp_keys, rec_keys)
    t_neg = c_t.copy()
    z = np.flatnonzero(t_neg == 0)
    neg_zero = None
    if len(z):
        t_neg[z[0]] = -0.0
        neg_zero = compare_arrays("C++ out with one -0.0", (t_neg, c_o), "recorded python_out.csv", (r_t, r_o), cpp_keys, rec_keys)

    cov = coverage(stocks, vals, groups, params)

    # --- speed
    cpp_med, cpp_best = statistics.median(walls), min(walls)
    py_core_best, py_core_med = min(core_times), statistics.median(core_times)
    py_e2e_best, py_e2e_med = min(e2e_times), statistics.median(e2e_times)
    speed = {
        "rows": n_rows, "steps": n_steps,
        "cpp_wall_s_all": walls, "cpp_wall_s_best": cpp_best, "cpp_wall_s_median": cpp_med,
        "cpp_rows_per_s_best": n_rows / cpp_best, "cpp_rows_per_s_median": n_rows / cpp_med,
        "cpp_steps_per_s_median": n_steps / cpp_med,
        "python_core_s_best": py_core_best, "python_core_s_median": py_core_med,
        "python_core_rows_per_s_best": n_rows / py_core_best, "python_core_rows_per_s_median": n_rows / py_core_med,
        "python_e2e_s_best": py_e2e_best, "python_e2e_s_median": py_e2e_med,
        "python_e2e_rows_per_s_best": n_rows / py_e2e_best, "python_e2e_rows_per_s_median": n_rows / py_e2e_med,
        "speedup_cpp_vs_python_e2e_median": py_e2e_med / cpp_med,
        "speedup_cpp_vs_python_e2e_best": py_e2e_best / cpp_best,
        "speedup_cpp_vs_python_core_median": py_core_med / cpp_med,
    }
    return {"set": name, "folder": str(folder), "input_sha256": hashes, "params": params, "rows": n_rows, "steps": n_steps,
            "cpp_out_sha256": first_digest, "cpp_vs_recorded": cmp_main, "replay_vs_recorded": cmp_replay,
            "cpp_vs_replay": cmp_cpp_replay, "power_check_one_bit": power, "power_check_neg_zero": neg_zero,
            "coverage_steps": cov, "speed": speed}


def format_report(rep):
    L = [f"cpp_parity_real: C++ `ml_trainer inventory` vs src/bot/inventory.py on the real v2 backtest steps",
         f"python {sys.version.split()[0]}, C++ exe sha256[:16] {rep['exe_sha256'][:16]} ({rep['exe_bytes']} bytes), "
         f"run at {rep['when']}", ""]
    for s in rep["sets"]:
        a, b, c = s["cpp_vs_recorded"], s["replay_vs_recorded"], s["cpp_vs_replay"]
        sp = s["speed"]
        L += [f"== set {s['set']}: {s['steps']} steps, {s['rows']} rows, params {s['params']}",
              f"   C++ vs recorded python_out.csv : rows {a['rows_compared']}, target bit mismatches {a['target_bit_mismatches']}, "
              f"order bit mismatches {a['order_bit_mismatches']}, max |diff| target {a.get('max_abs_diff_target')}, "
              f"order {a.get('max_abs_diff_order')}, keys equal to steps.csv {a['keys_equal_to_steps_csv']}, "
              f"files text-identical {a['text_identical']}  -> {'EXACT' if a['exact'] else 'MISMATCH'}",
              f"   Python replay vs recorded      : mismatching rows {b['rows_with_any_mismatch']}  -> {'EXACT' if b['exact'] else 'MISMATCH'}",
              f"   C++ vs Python replay           : mismatching rows {c['rows_with_any_mismatch']}  -> {'EXACT' if c['exact'] else 'MISMATCH'}",
              f"   power check (1 bit flipped in one target): caught {s['power_check_one_bit']['rows_with_any_mismatch']} row(s)"
              + (f"; one -0.0 planted: caught {s['power_check_neg_zero']['rows_with_any_mismatch']} row(s)" if s["power_check_neg_zero"] else ""),
              "   branches hit (steps): " + ", ".join(f"{k}={v}" for k, v in s["coverage_steps"].items() if k != "steps"),
              f"   speed (whole command, file in -> file out): C++ {sp['cpp_wall_s_median']:.3f} s median "
              f"({sp['cpp_wall_s_best']:.3f} s best) = {sp['cpp_rows_per_s_median']:,.0f} rows/s median, {sp['cpp_rows_per_s_best']:,.0f} best",
              f"      Python end to end: {sp['python_e2e_s_median']:.3f} s median = {sp['python_e2e_rows_per_s_median']:,.0f} rows/s "
              f"({sp['python_e2e_rows_per_s_best']:,.0f} best);  C++ is {sp['speedup_cpp_vs_python_e2e_median']:.1f}x faster (median)",
              f"      Python core only (allocate+orders, numbers already parsed): {sp['python_core_s_median']:.3f} s median = "
              f"{sp['python_core_rows_per_s_median']:,.0f} rows/s;  C++ whole command is {sp['speedup_cpp_vs_python_core_median']:.1f}x faster than that",
              ""]
    L.append("RESULT: " + ("exact agreement on every row of every set" if rep["all_exact"] else "MISMATCH -- see report.json"))
    return "\n".join(L)


def main(sets=None):
    if not EXE.exists():
        raise SystemExit(f"missing {EXE}; build with cpp/ml_trainer/build.sh")
    (HERE / "bin").mkdir(exist_ok=True)
    exe = HERE / "bin" / "ml_trainer.exe"
    exe_hash = snapshot(EXE, exe)                           # a private copy: another job may rebuild the original
    out_sets = []
    for name, folder in SETS.items():
        if sets and name not in sets:
            continue
        if not all((folder / fn).exists() for fn in ("steps.csv", "params.csv", "python_out.csv")):
            print(f"[{name}] input files missing in {folder}; skipped")
            continue
        out_sets.append(run_set(name, folder, exe))
    all_exact = bool(out_sets) and all(s["cpp_vs_recorded"]["exact"] and s["replay_vs_recorded"]["exact"] and
                                       s["cpp_vs_replay"]["exact"] for s in out_sets)
    rep = {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "python": sys.version.split()[0], "exe_sha256": exe_hash,
           "exe_bytes": exe.stat().st_size, "sets": out_sets, "all_exact": all_exact}
    (HERE / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    text = format_report(rep)
    (HERE / "report.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    return rep


if __name__ == "__main__":
    main(sys.argv[1:] or None)
