"""
mutation_check.py -- does the random parity test have teeth?

Plain words: we copy cpp/ml_trainer/src/cmd_inventory.cpp, break ONE rule in the copy (a "mutant":
tie-break reversed, room not floored at 0, ...), compile it into a private exe (our own tiny main +
the copy + cli_utils.cpp; the project's own build is never touched) and run the same random
comparison against it. A good test must find mismatches ("kills" the mutant). The unbroken copy
(mutant "none") is built the same way and must agree exactly, which proves the build path is fair.

Run:  python sandbox/mft/parity/random/mutation_check.py [--steps 4000] [--only name,name]
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import parity_random as pr  # noqa: E402  (also imports src first)

SRC = pr.CPP_SRC
BUILD = HERE / "_mut"

MAIN_CPP = """// tiny main: only the `inventory` subcommand (for mutation testing)
#include <iostream>
#include "cli_utils.hpp"
#include "cmd_inventory.hpp"
int main(int argc, char** argv) {
    try {
        return cmd_inventory(parse_flags(argc, argv, 2));
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\\n";
        return 1;
    }
}
"""

# name -> list of (exact old text, new text) edits to cmd_inventory.cpp; each old text occurs once
MUTANTS = {
    "none": [],
    "tie_reverse": [("return tb.stock[idx[i]] < tb.stock[idx[j]];", "return tb.stock[idx[i]] > tb.stock[idx[j]];")],
    "ratio_abs_only": [("const double ri = std::fabs(tb.current[idx[i]]) / tb.limit[idx[i]];",
                        "const double ri = std::fabs(tb.current[idx[i]]);"),
                       ("const double rj = std::fabs(tb.current[idx[j]]) / tb.limit[idx[j]];",
                        "const double rj = std::fabs(tb.current[idx[j]]);")],
    "room_not_floored": [("const double avail = room > 0.0 ? room : 0.0;", "const double avail = room;"),
                         ("if (give > 0.0) s.tg[k] = std::copysign(std::fabs(s.a[k]) + give, s.t[k]);",
                          "s.tg[k] = std::copysign(std::fabs(s.a[k]) + give, s.t[k]);")],
    "flip_as_decrease": [("if (c == 0.0 || t == 0.0 || (t > 0.0) != (c > 0.0)) {", "if (c == 0.0 || t == 0.0) {")],
    "neutral_ge": [("std::fabs(long_total - short_total) > p.neutral_tol * gross",
                    "std::fabs(long_total - short_total) >= p.neutral_tol * gross")],
    "order_no_lower_clip": [("(d < -cap ? -cap : d)", "d")],
    "negative_zero_printed": [("return x == 0.0 ? 0.0 : x;", "return x;")],
    "partial_grant_sign": [("std::copysign(std::fabs(s.a[k]) + give, s.t[k])", "(std::fabs(s.a[k]) + give)")],
    "full_grant_strict": [("if (s.inc[k] <= avail) {", "if (s.inc[k] < avail) {")],
    "decreases_cost_room": [("used.add(std::fabs(s.a[k]));", "used.add(std::fabs(tb.current[idx[k]]));")],
    "clip_no_negative_side": [("const double t = x > lim ? lim : (x < -lim ? -lim : x);", "const double t = x > lim ? lim : x;")],
    "long_short_swapped": [("const double f = short_total / long_total;", "const double f = long_total / short_total;")],
}


# Mutants that can differ from the original by at most 1 ulp, only when the room equals the request to
# the last bit (|a| + (|t| - |a|) rounds back to |t|), so no test can or should kill them at 1e-9.
EQUIVALENT = {"full_grant_strict": "full grant when room == request: both branches give |t| (to 1 ulp)"}


def build_mutant(name, build_dir=BUILD):
    """Compile the mutant; returns the exe path. Raises if an edit does not apply exactly once."""
    folder = Path(build_dir) / name
    folder.mkdir(parents=True, exist_ok=True)
    text = (SRC / "cmd_inventory.cpp").read_text(encoding="utf-8")
    for old, new in MUTANTS[name]:
        if text.count(old) != 1:
            raise RuntimeError(f"mutant {name}: edit text found {text.count(old)} times (need 1): {old[:60]}")
        text = text.replace(old, new)
    (folder / "cmd_inventory.cpp").write_text(text, encoding="utf-8")
    (folder / "main.cpp").write_text(MAIN_CPP, encoding="utf-8")
    exe = folder / "mut.exe"
    cmd = ["g++", "-O2", "-std=c++17", "-ffp-contract=off", "-I", str(SRC), "-o", str(exe),
           str(folder / "main.cpp"), str(folder / "cmd_inventory.cpp"), str(SRC / "cli_utils.cpp")]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"mutant {name} did not compile:\n{r.stderr[-1500:]}")
    return exe


def check_mutant(name, n_steps, seed=20261004, build_dir=BUILD):
    """Returns (mismatching numbers, distinct mismatching steps, total steps) for the mutant."""
    exe = build_mutant(name, build_dir)
    out = Path(build_dir) / name / "run"
    rep = pr.run_all(n_steps, seed, out, exe=exe, log=lambda *_: None)
    steps = {m["step_id"] for m in rep["mismatches"]}
    return len(rep["mismatches"]), len(steps), rep["total_steps"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    names = [n for n in a.only.split(",") if n] or list(MUTANTS)
    t0 = time.time()
    lines, survived = [], []
    for name in names:
        n_bad, n_steps_bad, total = check_mutant(name, a.steps)
        verdict = ("OK (agrees)" if n_bad == 0 else "FAILS") if name == "none" else ("SURVIVED" if n_bad == 0 else "killed")
        if name in EQUIVALENT and n_bad == 0:
            verdict = "equivalent"            # expected to survive, see EQUIVALENT
        elif name != "none" and n_bad == 0:
            survived.append(name)
        if name == "none" and n_bad:
            survived.append("none-built-wrongly")
        lines.append(f"{name:24s} {verdict:12s} mismatching numbers={n_bad:6d} in {n_steps_bad:5d} of {total} steps")
        print(lines[-1], flush=True)
    summary = f"mutants survived: {survived or 'none'}  ({round(time.time() - t0)} s)"
    print(summary)
    (HERE / "mutation_report.txt").write_text("\n".join(lines + [summary]) + "\n", encoding="utf-8")
    return 1 if survived else 0


if __name__ == "__main__":
    sys.exit(main())
