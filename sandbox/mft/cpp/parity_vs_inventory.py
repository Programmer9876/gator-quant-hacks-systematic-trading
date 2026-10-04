"""Compares the C++ `ml_trainer inventory` output with the REAL Python src/bot/inventory.py
(allocate() then orders()) on random steps.   Run from the project root:
    python sandbox/mft/cpp/parity_vs_inventory.py [n_steps]
Rows of a step are written in the key order of the dicts given to allocate(), because the C++
sums follow the row order (see cmd_inventory.hpp).
"""
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE))
import src  # noqa: E402,F401
from src.bot import inventory as inv  # noqa: E402
import toy_cases as tc  # noqa: E402  (helpers: write_flat, write_params, run_exe, read_out, exact_equal)

K = 1000.0


def one_run(n_steps, params, seed):
    rng = random.Random(seed)
    flat, expect = [], {}
    for sid in range(n_steps):
        names = list(inv.STOCKS)
        if rng.random() < 0.3:                        # sometimes fewer stocks
            names = rng.sample(names, rng.choice([2, 3]))
        net, cur, lim, hv = {}, {}, {}, {}
        for s in names:
            q = rng.random() < 0.4                    # round numbers make ties and boundaries
            n = rng.uniform(-350 * K, 350 * K) if rng.random() > 0.15 else 0.0
            c = rng.uniform(-250 * K, 250 * K) if rng.random() > 0.35 else 0.0
            l = rng.uniform(0, 300 * K) if rng.random() > 0.03 else 0.0
            v = rng.uniform(0.5e6, 5e6) if rng.random() > 0.02 else 0.0
            if q:
                n, c, l = round(n, -3), round(c, -3), round(l, -3)
            net[s], cur[s], lim[s], hv[s] = n, c, l, v
            flat.append((f"t{sid}", s, n, c, l, v))
        tgt = inv.allocate(net, cur, lim, params)
        od = {o["stock"]: o["usd"] for o in inv.orders(cur, tgt, hv, params)}
        for s in names:
            expect[(f"t{sid}", s)] = (tgt[s] + 0.0, od.get(s, 0.0) + 0.0)
    sp, pp, op = tc.WORK / "par_steps.csv", tc.WORK / "par_params.csv", tc.WORK / "par_out.csv"
    tc.write_flat(sp, flat)
    tc.write_params(pp, {k: params[k] for k in ("gross_cap_usd", "part_cap", "neutral_tol")} | extra_params)
    r, _ = tc.run_exe(sp, pp, op)
    assert r.returncode == 0, r.stderr
    got, _ = tc.read_out(op)
    bad_t = sum(1 for k, v in expect.items() if not tc.exact_equal(got[k][0], v[0]))
    bad_o = sum(1 for k, v in expect.items() if not tc.exact_equal(got[k][1], v[1]))
    return len(expect), bad_t, bad_o


extra_params = {}
if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40000
    total = [0, 0, 0]
    for cap in (1e5, 3e5, 8e5):
        for tol in (0.0, 0.05, 0.25, 1.0):
            params = inv.with_defaults({"gross_cap_usd": cap, "neutral_tol": tol})
            rows, bt, bo = one_run(n // 12, params, seed=int(cap) + int(tol * 100))
            print(f"cap {cap:>9.0f} tol {tol:<4}: {rows} rows, target differs in {bt}, order differs in {bo}")
            total = [total[0] + rows, total[1] + bt, total[2] + bo]
    print(f"TOTAL {total[0]} rows: {total[1]} targets and {total[2]} orders differ from src/bot/inventory.py")
    sys.exit(0 if total[1] == 0 and total[2] == 0 else 1)
