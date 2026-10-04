"""
tests/test_ml_equivalence.py -- DIFFERENTIAL FUZZ test: Python reference trainer vs C++ trainer.

PLAIN-ENGLISH OVERVIEW
----------------------
notes/ML_SPEC.md describes ONE algorithm that is implemented TWICE:
  * src/ml/trainer_py.py                 (Python, slow, easy to read = the "reference")
  * cpp/ml_trainer/build/ml_trainer.exe  (C++, fast)
If both were written correctly they must print (almost) the same numbers for the same input.

This file:
  1. Invents hundreds of small RANDOM datasets + configs (a "fuzzer"): random row counts,
     feature counts, missing values, constant / duplicate columns, random lambdas, tree
     depths, embargoes, etc. -- plus random inputs for the three statistics commands.
  2. Runs BOTH programs on each one (as separate processes, exactly like a user would).
  3. Compares the output files number by number using the tolerances from ML_SPEC.md
     section 6: ridge/enet/logit within 1e-9 (scaled by the size of y), everything else
     (gbm, bootstrap, pbo, permtest, and all integer/status columns) EXACTLY equal.
  4. When a case disagrees, it "shrinks" it (removes rows / columns / trees one at a time
     while the disagreement still happens) and saves the smallest failing case under
     tests/fixtures/ml_fail_<name>/ so a human can reproduce it with two commands.
  5. A few hand-made "targeted" tests pin down specific suspected bugs precisely.

Knobs (environment variables): ML_FUZZ_WF (number of walk-forward cases, default 220),
ML_FUZZ_STATS (number of statistics cases, default 240), ML_FUZZ_WORKERS (parallel
processes, default 5 -- the machine is shared with other jobs), ML_FUZZ_WF_SEED0 /
ML_FUZZ_STATS_SEED0 (first seed; round 1 used 1000 / 5000, round 2 20000 / 60000,
round 3 defaults to 40000 / 90000 so a re-run explores NEW random cases -- round-1's failures are still
re-checked by test_replay_saved_fixtures below).

ROUND 2 additions (section 7 at the bottom): a replay of every saved failing case, the
generator now also tries gbm+inner_cv (must be ignored), exact lambda extremes and
perfectly separable logit labels, and targeted tests for input-file and edge-config
disagreements found by reading both implementations side by side.

ROUND 3 additions (section 8 at the bottom): default seeds moved to 40000 / 90000 (fresh
random cases again), an "extremes" fuzz (tiny / zero lambda, tol=0, long logit runs) whose
logit differences are no longer waved through as "libm noise" when they are really caused
by the line search, a test for infinite / overflowing feature values, and a replay that
uses the STRICT 1e-9 tolerance for fixtures marked "strict_tol". Scratch files go to the
folder named by ML_FUZZ_TMP if set (default: tests/_ml_equiv_tmp_<pid>, deleted at the end).

PASS-4 regression tests (section 9 at the bottom): a non-finite feature column is dropped only in the
fits that contain the bad value, the exact soft-threshold formula, and BOTH trainers refusing a huge
pbo --S, bare-CR (old Mac) files and misspelled command-line flags while accepting the good inputs.

ROUND 4 additions (section 10 at the very bottom): a second "who is really to blame" check for the
logit differences still excused as libm noise (the Hessian's lower triangle is multiplied in a
different order in C++), bit-exactness checks for the libm-free models (ridge / enet coefficients),
an "edge config" fuzz (legal-but-odd settings: lambda 0 / negative / inf, alpha outside [0, 1],
min_train <= 0, negative embargo, inner_folds -1..30, max_iter 0, tol < 0, gbm depth -1..6, huge
min_leaf, lr <= 0, plus data quirks), an "edge argument" fuzz for bootstrap / pbo / permtest (block 0
or > n, reps 0, S odd / 0, T < S, x and y of different lengths, ...) where both programs must either
agree or BOTH refuse, number-spelling and quoting parity of the file readers, and thread-count
invariance. Knobs: ML_FUZZ_R4 (edge-config cases, default 120), ML_FUZZ_R4_STATS (default 150).

ROUND 5 (job ml_trainer_fix, notes/ML_SPEC.md sections 11-12): the two defects round 4 found are fixed in
the trainers -- the logit Hessian is built in ONE order (section 3) and both trainers use their own
det_exp / det_log1p (section 12) -- and the last difference round 4 had only "reported" is gone too (C++ now
adds the intercept after the dot product, like Python). Consequences for this file: the "libm noise" excuse
for logit is switched off (LOGIT_NOISE_TOL = 0: any difference above 1e-9 fails), the ridge / enet
prediction bit-exactness test no longer needs its xfail, and test_logit_is_bit_identical_on_the_former_
libm_noise_cases (section 11 at the bottom) re-runs 23 logit cases that differed by up to 1.5e-4 before and
demands IDENTICAL bits. The Hessian-order attribution machinery of section 10a is kept: it can only fire if
someone brings the old C++ order back.
"""
from __future__ import annotations

# Importing `src` FIRST puts this process (and every child it starts) under the project's
# memory guard (src/_memguard.py), so a runaway test fails alone instead of crashing the PC.
import src  # noqa: F401  (imported for its side effect)

import csv
import datetime as dt
import json
import math
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CPP_BIN = ROOT / "cpp" / "ml_trainer" / "build" / "ml_trainer.exe"
FIXTURES = ROOT / "tests" / "fixtures"
# scratch space INSIDE the project (rule); one folder per pytest process so two runs at
# once never delete each other's files at teardown
TMP_ROOT = (Path(os.environ["ML_FUZZ_TMP"]) / f"ml_equiv_{os.getpid()}" if os.environ.get("ML_FUZZ_TMP")
            else ROOT / "tests" / f"_ml_equiv_tmp_{os.getpid()}")

N_WF = int(os.environ.get("ML_FUZZ_WF", "220"))
N_STATS = int(os.environ.get("ML_FUZZ_STATS", "240"))
WORKERS = int(os.environ.get("ML_FUZZ_WORKERS", "5"))
WF_SEED0 = int(os.environ.get("ML_FUZZ_WF_SEED0", "40000"))   # round 3
STATS_SEED0 = int(os.environ.get("ML_FUZZ_STATS_SEED0", "90000"))   # round 3
LINEAR_TOL = 1e-9                                 # ML_SPEC.md section 6

pytestmark = pytest.mark.skipif(not CPP_BIN.exists(), reason="C++ binary not built (cpp/ml_trainer/build.sh)")


# =============================================================================================
# 1. Running the two programs
# =============================================================================================
def _run(argv, timeout=900):
    """Run a command from the project root. Returns (exit_code, last part of stderr)."""
    p = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stderr[-1500:]


def _py_main_in_worker(args):
    """Runs INSIDE a pool process: call the Python trainer's own command-line entry point
    (trainer_py.main) with the same arguments a user would type. Importing numpy/joblib
    takes ~5 s on this busy machine, so we pay that once per worker, not once per call."""
    import traceback
    from src.ml import trainer_py
    try:
        trainer_py.main(args)
        return 0, ""
    except BaseException:                           # argparse exits with SystemExit
        return 1, traceback.format_exc()[-1500:]


_POOL = None


def run_py(args):
    global _POOL
    if _POOL is None:
        from concurrent.futures import ProcessPoolExecutor
        _POOL = ProcessPoolExecutor(WORKERS)
    return _POOL.submit(_py_main_in_worker, [str(a) for a in args]).result(timeout=1800)


def run_cpp(args):
    return _run([str(CPP_BIN)] + [str(a) for a in args])


def _fmt(v: float) -> str:
    """Write a float so it reads back bit-for-bit (empty cell = missing)."""
    return "" if (v is None or (isinstance(v, float) and math.isnan(v))) else "%.17g" % v


def read_csv(path):
    with open(path, newline="") as f:
        return [row for row in csv.reader(f)]


def same(a: float, b: float, tol: float) -> bool:
    """Equal-within-tolerance, where NaN==NaN and inf must match exactly."""
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    if math.isinf(a) or math.isinf(b) or tol == 0.0:
        return a == b
    return abs(a - b) <= tol


def compare_tables(py_path, cpp_path, tol_by_col: dict, label: str):
    """Compare two CSV tables cell by cell. tol_by_col maps column name -> tolerance
    (0.0 = exact numeric, None = exact TEXT, e.g. status / row_id). Returns a list of
    mismatch dicts (empty list = identical within tolerance)."""
    a, b = read_csv(py_path), read_csv(cpp_path)
    if a[0] != b[0] or len(a) != len(b):
        return [{"file": label, "problem": "shape/header differs",
                 "py_header": a[0], "cpp_header": b[0], "py_rows": len(a), "cpp_rows": len(b)}]
    out = []
    for i in range(1, len(a)):
        for j, col in enumerate(a[0]):
            tol = tol_by_col.get(col, 0.0)
            x, y = a[i][j], b[i][j]
            if tol is None:
                ok = x == y
            else:
                fx, fy = float(x), float(y)
                ok = same(fx, fy, tol)
            if not ok:
                out.append({"file": label, "row": i - 1, "col": col, "py": x, "cpp": y})
    return out


# =============================================================================================
# 2. Walk-forward cases: generate, write, run, compare
# =============================================================================================
def _add_months(d: dt.date, m: int) -> dt.date:
    y, mo = divmod(d.month - 1 + m, 12)
    return dt.date(d.year + y, mo + 1, min(d.day, 28))


def _train_sizes(rows, embargo):
    """|T_i| for every row, using the spec's rule (Python dates; only differences matter)."""
    dec = np.array([r["dec"].toordinal() for r in rows])
    te = np.array([r["te"].toordinal() for r in rows])
    ok = np.array([not math.isnan(r["y"]) for r in rows])
    return [int(np.count_nonzero(ok & (te + embargo < dec[i]))) for i in range(len(rows))]


def _cost_per_fit(cfg, n, p):
    """Very rough count of Python-level operations for ONE walk-forward fit, used only to
    keep each fuzz case to roughly a second of Python time."""
    m = cfg["model"]
    if m == "ridge":
        c = n * p * p / 2 + 4 * n * p
    elif m == "enet":
        c = min(cfg["max_iter"], 120) * p * 3 * n
    elif m == "logit":
        c = 9 * (n * p * p / 2 + 10 * n * p)
    else:
        c = cfg["gbm_n_trees"] * (2 ** cfg["gbm_max_depth"]) * p * n * 6
    if cfg.get("inner_cv") and m != "gbm":          # gbm ignores inner_cv entirely
        c *= 1 + 0.6 * len(cfg["lambda_grid"]) * cfg["inner_folds"]
    return c + 6 * n * p


def gen_wf_case(seed: int, budget: float = 6e6, force_model: str | None = None) -> dict:
    """Invent one random walk-forward dataset + config (see module docstring for ranges).
    force_model (round 3) picks the model without changing the rest of the random stream."""
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)   # all-NaN columns are intended
    rng = np.random.default_rng(seed)
    model = str(rng.choice(["ridge", "enet", "logit", "gbm"]))
    model = force_model or model
    n = int(rng.integers(40, 201))
    p = int(rng.integers(1, 31))
    cfg = {
        "model": model,
        "lambda": float(10 ** rng.uniform(-4, 3)),
        "alpha": float(rng.choice([0.0, 1.0, rng.uniform(0, 1), rng.uniform(0, 1)])),
        "embargo_days": int(rng.integers(0, 61)),
        # round 2: gbm also gets inner_cv=1 sometimes -- both programs must IGNORE it
        "inner_cv": int(rng.random() < 0.4),
        "inner_folds": int(rng.integers(2, 6)),
        "gbm_n_trees": int(rng.integers(2, 26)),
        "gbm_lr": float(rng.uniform(0.01, 0.5)),
        "gbm_max_depth": int(rng.integers(1, 4)),
        "gbm_min_leaf": int(rng.integers(1, 11)),
        "max_iter": int(rng.integers(30, 400)),
        "tol": float(rng.choice([1e-10, 1e-8, 1e-6])),
    }
    grid = sorted(float(10 ** rng.uniform(-4, 3)) for _ in range(int(rng.integers(2, 5))))
    if rng.random() < 0.3:
        grid.append(grid[0])                       # a duplicated grid value (tie-break path)
    cfg["lambda_grid"] = grid
    if rng.random() < 0.15:                        # round 2: the exact ends of the 1e-4..1e3 range
        cfg["lambda"] = float(rng.choice([1e-4, 1e3]))
    separable = model == "logit" and rng.random() < 0.25   # round 2: perfectly separable labels

    # Keep the Python side to ~a second: shrink p (then n) until one fit is affordable.
    while _cost_per_fit(cfg, n, p) > budget and p > 1:
        p = max(1, p // 2)
    while _cost_per_fit(cfg, n, p) > budget and n > 40:
        n = max(40, int(n * 0.7))

    # ---- dates: monthly / weekly / daily decisions, random horizons, some tied dates ----
    freq = str(rng.choice(["M", "W", "D"]))
    year0 = int(rng.integers(1996, 2000)) if rng.random() < 0.1 else int(rng.integers(2001, 2021))
    d0 = dt.date(year0, int(rng.integers(1, 13)), int(rng.integers(1, 29)))
    hmax = int(rng.choice([0, 7, 30, 90]))
    var_h = rng.random() < 0.4
    tie_p = 0.15 if rng.random() < 0.25 else 0.0
    decs, d = [], d0
    for i in range(n):
        if i > 0 and rng.random() >= tie_p:
            d = _add_months(d, 1) if freq == "M" else d + dt.timedelta(days=7 if freq == "W" else 1)
        decs.append(d)

    # ---- features: several "kinds" to hit the edge cases in preprocessing / gbm ----
    nan_rate = float(rng.uniform(0, 0.4))
    X = np.empty((n, p))
    kinds = []
    for k in range(p):
        kind = str(rng.choice(["normal", "normal", "normal", "int", "binary", "const",
                               "dup", "nearconst", "bigoffset", "allnan"],
                              p=[.2, .15, .15, .12, .08, .08, .1, .04, .06, .02]))
        if kind == "dup" and k == 0:
            kind = "normal"
        scale = 10 ** rng.uniform(-3, 3)
        if kind == "normal":
            col = rng.normal(rng.uniform(-5, 5) * scale, scale, n)
        elif kind == "int":
            col = rng.integers(0, 5, n).astype(float)
        elif kind == "binary":
            col = (rng.random(n) < 0.3).astype(float)
        elif kind == "const":
            col = np.full(n, float(rng.normal()))
        elif kind == "dup":
            col = X[:, int(rng.integers(0, k))].copy()
        elif kind == "nearconst":
            col = 1.0 + rng.normal(0, 10 ** rng.uniform(-15, -11), n)
        elif kind == "bigoffset":
            col = 1e6 + rng.normal(0, 1e-3, n)
        else:
            col = np.full(n, np.nan)
        if kind != "dup":
            miss = rng.random(n) < nan_rate * rng.uniform(0, 1)
            col[miss] = np.nan
        X[:, k] = col
        kinds.append(kind)

    # ---- y: a linear signal of a few columns + noise, some missing (incl. the tail) ----
    Xc = np.nan_to_num((X - np.nanmean(X, axis=0)) / (np.nanstd(X, axis=0) + 1e-300)) if p else X
    beta = rng.normal(0, 1, p) * (rng.random(p) < 0.4)
    yscale = 10 ** rng.uniform(-3, 3)
    y = yscale * (Xc @ beta + rng.normal(0, 1, n) + rng.uniform(-0.5, 0.5))
    if separable and p:
        # label = sign of standardized feature 0 -> a perfect separator exists, so the
        # logit Newton iterations run long with only lambda holding them back
        y = np.where(Xc[:, 0] > 0, 1.0, -1.0) * yscale
    elif rng.random() < 0.2:
        y = np.round(y / yscale)                   # discrete y, many exact zeros (logit label edge)
    y[rng.random(n) < float(rng.uniform(0, 0.15))] = np.nan
    y[n - int(rng.integers(0, 6)):] = np.nan

    rows = []
    for i in range(n):
        h = int(rng.integers(0, hmax + 1)) if var_h else hmax
        rows.append({"row_id": "r%04d" % i, "dec": decs[i], "te": decs[i] + dt.timedelta(days=h),
                     "y": float(y[i]), "x": [float(v) for v in X[i]]})

    # ---- min_train: only let as many rows be fitted as the time budget allows ----
    sizes = _train_sizes(rows, cfg["embargo_days"])
    allowed = max(1, int(budget / max(1.0, _cost_per_fit(cfg, max(sizes) or 1, p))))
    desc = sorted((s for s in sizes if s > 0), reverse=True)
    if not desc:
        cfg["min_train"] = 1
    elif len(desc) <= allowed and rng.random() < 0.5:
        cfg["min_train"] = int(rng.integers(1, 37))
    else:
        cfg["min_train"] = max(1, desc[min(allowed, len(desc)) - 1])
    return {"seed": seed, "rows": rows, "features": ["f%02d_%s" % (k, kinds[k]) for k in range(p)],
            "cfg": cfg, "cpp_threads": int(rng.choice([1, 1, 2, 0]))}


def write_wf_case(case: dict, folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "data.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["row_id", "decision_ts", "target_end", "y"] + case["features"])
        for r in case["rows"]:
            w.writerow([r["row_id"], r["dec"].isoformat(), r["te"].isoformat(), _fmt(r["y"])]
                       + [_fmt(v) for v in r["x"]])
    for name, threads in (("config_py.txt", 1), ("config_cpp.txt", case.get("cpp_threads", 1))):
        lines = []
        for k, v in case["cfg"].items():
            if k == "lambda_grid":
                v = ",".join("%.17g" % g for g in v)
            elif isinstance(v, float):
                v = "%.17g" % v
            lines.append(f"{k}={v}")
        lines.append(f"n_threads={threads}")
        (folder / name).write_text("\n".join(lines) + "\n")


def run_wf_case(case: dict, folder: Path):
    """Run both trainers on one case. Returns a list of mismatches ([] = agree)."""
    write_wf_case(case, folder)
    rc1, e1 = run_py(["walkforward", "--data", folder / "data.csv", "--config", folder / "config_py.txt",
                      "--out", folder / "py_preds.csv", "--coefs", folder / "py_coefs.csv"])
    rc2, e2 = run_cpp(["walkforward", "--data", folder / "data.csv", "--config", folder / "config_cpp.txt",
                       "--out", folder / "cpp_preds.csv", "--coefs", folder / "cpp_coefs.csv"])
    if rc1 != 0 or rc2 != 0:
        return [{"file": "exit", "py_rc": rc1, "cpp_rc": rc2, "py_err": e1[-400:], "cpp_err": e2[-400:]}]
    ys = [abs(r["y"]) for r in case["rows"] if not math.isnan(r["y"])]
    scale = max([1.0] + ys)
    lin = case["cfg"]["model"] != "gbm"
    tol = LINEAR_TOL * scale if lin else 0.0
    tols = {"row_id": None, "decision_ts": None, "status": None, "n_train": 0.0,
            "n_features_used": 0.0, "lambda_used": 0.0, "pred": tol, "prob": LINEAR_TOL}
    mism = compare_tables(folder / "py_preds.csv", folder / "cpp_preds.csv", tols, "preds")
    if lin:
        ctol = {c: tol for c in ["b0"] + case["features"]}
        ctol["row_id"] = None
        mism += compare_tables(folder / "py_coefs.csv", folder / "cpp_coefs.csv", ctol, "coefs")
    if case["cfg"]["model"] == "logit":
        # Rounds 1-4: Python (MSVC UCRT) and MinGW used DIFFERENT exp/log1p (~25% of
        # log1p(exp(-|t|)) results differ by an ulp). The spec's line search then accepts /
        # rejects steps on objective changes that are at rounding-noise level, so logit
        # outputs wandered by ~1e-9..1e-4 and any difference up to LOGIT_NOISE_TOL (relative)
        # was tagged "libm_noise" (reported, not failed).
        # ROUND 5 (ML_SPEC.md sections 11-12): both trainers now use their OWN exp / log1p
        # (det_exp / det_log1p), identical to the last bit, so there is no libm noise any more and
        # LOGIT_NOISE_TOL is 0: a logit difference above the spec's 1e-9 is a real failure.
        # (The tagging code is kept, switched off, so that this stays a one-line change.)
        for m in mism:
            if "py" in m and m.get("col") not in ("status", "n_train", "n_features_used", "lambda_used"):
                a, b = float(m["py"]), float(m["cpp"])
                if abs(a - b) <= LOGIT_NOISE_TOL * max(1.0, abs(a), abs(b)):
                    m["libm_noise"] = abs(a - b)
    return mism


# Rounds 1-4 waved logit differences up to 1e-6 (relative) through as "libm noise". Round 5 removed the
# cause (the two trainers use the same exp / log1p bits, notes/ML_SPEC.md section 12), so nothing is
# excused any more: the walk-forward fuzz fails on any difference above the spec's 1e-9.
LOGIT_NOISE_TOL = 0.0


def gross(mism):
    """Mismatches that are NOT explained by the logit libm-noise analysis above."""
    return [m for m in mism if "libm_noise" not in m]


# =============================================================================================
# 3. Statistics cases (bootstrap / pbo / permtest)
# =============================================================================================
def gen_stats_case(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    kind = ["bootstrap", "pbo", "permtest"][seed % 3]
    rseed = int(rng.integers(0, 2 ** 63 - 1))
    reps = int(rng.integers(50, 501))
    if kind == "bootstrap":
        n = int(rng.integers(10, 301))
        r = rng.normal(rng.uniform(-0.01, 0.01), 10 ** rng.uniform(-4, -1), n)
        if rng.random() < 0.1:
            r = np.full(n, 0.001)                  # constant series -> every Sharpe is NaN
        elif rng.random() < 0.2:
            r = np.round(r, 3)                     # many ties
        block = int(rng.choice([1, int(rng.integers(1, min(n, 30) + 1)), n]))
        return {"kind": kind, "seed": seed, "series": r.tolist(), "block": block, "reps": reps, "rseed": rseed}
    if kind == "pbo":
        S = int(rng.choice([4, 6, 8, 10]))
        N = int(rng.integers(2, 21))
        T = S * int(rng.integers(1, 16)) + int(rng.integers(0, S))
        M = rng.normal(rng.uniform(-0.002, 0.002, N), rng.uniform(0.005, 0.02, N), (T, N))
        for k in range(N):
            u = rng.random()
            if u < 0.08:
                M[:, k] = 0.001                    # constant strategy -> Sharpe -inf
            elif u < 0.16 and k > 0:
                M[:, k] = M[:, int(rng.integers(0, k))]   # duplicate -> argmax ties
            elif u < 0.25:
                M[:, k] = np.round(M[:, k], 3)
        return {"kind": kind, "seed": seed, "matrix": M.tolist(), "S": S}
    n = int(rng.integers(5, 201))
    x = rng.normal(0, 1, n)
    yv = float(rng.uniform(-1, 1)) * x + rng.normal(0, 1, n)
    if rng.random() < 0.1:
        yv = np.round(yv)
    nr = float(rng.uniform(0, 0.4))
    x[rng.random(n) < nr] = np.nan
    yv[rng.random(n) < nr] = np.nan
    good = ~np.isnan(x) & ~np.isnan(yv)
    if good.sum() < 3:                             # C++ refuses < 2 pairs; keep it a valid input
        x[:3], yv[:3] = [0.1, 0.5, -0.3], [0.2, -0.1, 0.7]
    return {"kind": kind, "seed": seed, "x": x.tolist(), "y": yv.tolist(), "reps": reps, "rseed": rseed}


def _write_series(vals, path: Path, col: str):
    path.write_text("\n".join([col] + [_fmt(v) for v in vals]) + "\n")


def run_stats_case(case: dict, folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    kind = case["kind"]
    if kind == "bootstrap":
        _write_series(case["series"], folder / "series.csv", "r")
        args = ["bootstrap", "--series", folder / "series.csv", "--block", case["block"],
                "--reps", case["reps"], "--seed", case["rseed"]]
        out_t, sum_t = {"rep": 0.0, "mean": 0.0, "sharpe": 0.0}, {"quantile": 0.0, "mean": 0.0, "sharpe": 0.0}
    elif kind == "pbo":
        with open(folder / "matrix.csv", "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            N = len(case["matrix"][0])
            w.writerow(["s%d" % k for k in range(N)])
            for row in case["matrix"]:
                w.writerow([_fmt(v) for v in row])
        args = ["pbo", "--matrix", folder / "matrix.csv", "--S", case["S"]]
        out_t, sum_t = {"combo_index": 0.0, "lambda_c": 0.0}, {"pbo": 0.0}
    else:
        _write_series(case["x"], folder / "x.csv", "x")
        _write_series(case["y"], folder / "y.csv", "y")
        args = ["permtest", "--x", folder / "x.csv", "--y", folder / "y.csv",
                "--reps", case["reps"], "--seed", case["rseed"]]
        out_t, sum_t = {"rep": 0.0, "r_perm": 0.0}, {"r_obs": 0.0, "p_value": 0.0}
    rc1, e1 = run_py(args + ["--out", folder / "py_out.csv"])
    rc2, e2 = run_cpp(args + ["--out", folder / "cpp_out.csv"])
    if rc1 != 0 or rc2 != 0:
        return [{"file": "exit", "py_rc": rc1, "cpp_rc": rc2, "py_err": e1[-400:], "cpp_err": e2[-400:]}]
    return (compare_tables(folder / "py_out.csv", folder / "cpp_out.csv", out_t, "out")
            + compare_tables(folder / "py_out_summary.csv", folder / "cpp_out_summary.csv", sum_t, "summary"))


# =============================================================================================
# 4. Shrinking + saving failing cases
# =============================================================================================
def _try(fn, case, folder):
    try:
        return fn(case, folder)
    except Exception as exc:                          # a crash in the harness counts as "no repro"
        return [{"file": "harness", "error": repr(exc)}]


def shrink_wf(case: dict, folder: Path, max_tries: int = 140, run_fn=None) -> dict:
    """Make a failing walk-forward case as small as possible while it still fails.
    run_fn (round 3) replaces run_wf_case, e.g. with run_wf_case_attributed."""
    tries = [0]
    run_fn = run_fn or run_wf_case

    def fails(c):
        tries[0] += 1
        m = gross(_try(run_fn, c, folder))
        return bool(m) and m[0].get("file") not in ("harness",)

    def first_bad_row(c):
        m = gross(run_fn(c, folder))
        return min((x["row"] for x in m if "row" in x), default=None)

    c = json.loads(json.dumps(case, default=str))
    for r in c["rows"]:
        r["dec"], r["te"] = dt.date.fromisoformat(r["dec"]), dt.date.fromisoformat(r["te"])
    # (a) cut the file right after the first disagreeing row (later rows never affect it)
    bad = first_bad_row(c)
    if bad is not None:
        c2 = dict(c, rows=c["rows"][:bad + 1])
        if fails(c2):
            c = c2
    # (b) only fit the last row
    def only_last(cc):
        size = _train_sizes(cc["rows"], cc["cfg"]["embargo_days"])[-1]
        return dict(cc, cfg=dict(cc["cfg"], min_train=max(1, size)))
    c2 = only_last(c)
    if fails(c2):
        c = c2
    # (c) drop feature columns one at a time
    k = 0
    while k < len(c["features"]) and tries[0] < max_tries:
        rows = [dict(r, x=r["x"][:k] + r["x"][k + 1:]) for r in c["rows"]]
        c2 = dict(c, rows=rows, features=c["features"][:k] + c["features"][k + 1:])
        if len(c2["features"]) >= 1 and fails(c2):
            c = c2
        else:
            k += 1
    # (d) drop earlier rows in shrinking chunks (delta-debugging style)
    chunk = max(1, (len(c["rows"]) - 1) // 2)
    while chunk >= 1 and tries[0] < max_tries:
        i = 0
        while i < len(c["rows"]) - 1 and tries[0] < max_tries:
            # never remove the last row: it is the test row that disagrees
            keep = c["rows"][:i] + c["rows"][min(i + chunk, len(c["rows"]) - 1):]
            c2 = only_last(dict(c, rows=keep))
            if len(keep) < len(c["rows"]) and fails(c2):
                c = c2
            else:
                i += chunk
        chunk //= 2
    # (e) fewer trees / shallower trees / smaller lambda grid
    for key, lo in (("gbm_n_trees", 1), ("gbm_max_depth", 1)):
        while c["cfg"]["model"] == "gbm" and c["cfg"][key] > lo and tries[0] < max_tries:
            c2 = dict(c, cfg=dict(c["cfg"], **{key: c["cfg"][key] - 1}))
            if not fails(c2):
                break
            c = c2
    if c["cfg"].get("inner_cv"):
        j = 0
        while j < len(c["cfg"]["lambda_grid"]) and len(c["cfg"]["lambda_grid"]) > 1 and tries[0] < max_tries:
            g = c["cfg"]["lambda_grid"][:j] + c["cfg"]["lambda_grid"][j + 1:]
            c2 = dict(c, cfg=dict(c["cfg"], lambda_grid=g))
            if fails(c2):
                c = c2
            else:
                j += 1
    return c


def save_fixture(name: str, case: dict, run_fn, note: str):
    """Write the (shrunk) failing case + both programs' outputs + a description."""
    folder = FIXTURES / f"ml_fail_{name}"
    if folder.exists():
        shutil.rmtree(folder)
    mism = run_fn(case, folder)
    info = {"note": note, "mismatches_first_10": mism[:10], "n_mismatches": len(mism),
            "case": json.loads(json.dumps(case, default=str))}
    if "rows" in case:
        info["reproduce"] = [
            "python -m src.ml.trainer_py walkforward --data DIR/data.csv --config DIR/config_py.txt "
            "--out DIR/py_preds.csv --coefs DIR/py_coefs.csv",
            "cpp/ml_trainer/build/ml_trainer.exe walkforward --data DIR/data.csv --config DIR/config_cpp.txt "
            "--out DIR/cpp_preds.csv --coefs DIR/cpp_coefs.csv"]
        info.pop("case")                               # data.csv + configs already hold it
    (folder / "info.json").write_text(json.dumps(info, indent=1, default=str))
    return folder, mism


def _classify_wf(case, mism):
    """Short label for a failure so we save one fixture per distinct problem."""
    cols = sorted({m.get("col", m.get("file")) for m in mism})
    years = {r["dec"].year for r in case["rows"]}
    crosses_2000 = min(years) <= 2000 and max(years) >= 2000
    tag = "date2000" if crosses_2000 else case["cfg"]["model"] + ("_innercv" if case["cfg"].get("inner_cv") else "")
    return f"{tag}__{'-'.join(cols)}"


# =============================================================================================
# 5. The fuzz tests
# =============================================================================================
@pytest.fixture(scope="module")
def tmp_root():
    global _POOL
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    yield TMP_ROOT
    if _POOL is not None:
        _POOL.shutdown()
        _POOL = None
    shutil.rmtree(TMP_ROOT, ignore_errors=True)


def test_fuzz_walkforward(tmp_root):
    seeds = list(range(WF_SEED0, WF_SEED0 + N_WF))
    cases = {s: gen_wf_case(s) for s in seeds}

    def one(s):
        return s, _try(run_wf_case, cases[s], tmp_root / f"wf_{s}")

    with ThreadPoolExecutor(WORKERS) as ex:
        results = dict(ex.map(one, seeds))
    failing = {s: gross(m) for s, m in results.items() if gross(m)}
    noisy = {s: max(x["libm_noise"] for x in m if "libm_noise" in x)
             for s, m in results.items() if any("libm_noise" in x for x in m)}
    n_logit = sum(1 for s in seeds if cases[s]["cfg"]["model"] == "logit")
    groups = {}
    for s, m in failing.items():
        groups.setdefault(_classify_wf(cases[s], m), []).append(s)
    lines = [f"models: { {k: sum(1 for s in seeds if cases[s]['cfg']['model'] == k) for k in ('ridge', 'enet', 'logit', 'gbm')} }",
             f"logit libm-noise (>1e-9 but <=1e-6 rel, not failed): {len(noisy)}/{n_logit} logit cases, "
             f"max |diff| {max(noisy.values(), default=0.0):.3g}, seeds {sorted(noisy)[:15]}",
             f"{len(failing)}/{len(seeds)} walk-forward cases disagree; {len(groups)} distinct kinds:"]
    for label, ss in sorted(groups.items()):
        s0 = ss[0]
        small = shrink_wf(cases[s0], tmp_root / f"shrink_{s0}")
        folder, mism = save_fixture(f"wf_{label[:60]}_seed{s0}", small, run_wf_case,
                                    f"walk-forward seed {s0}; same-kind seeds: {ss[:20]}")
        lines.append(f"  [{label}] seeds={ss[:12]}{'...' if len(ss) > 12 else ''} -> {folder.name} "
                     f"({len(small['rows'])} rows, {len(small['features'])} feats) first: {mism[:2]}")
    print("\n".join(lines))
    assert not failing, "\n".join(lines)


def test_fuzz_stats(tmp_root):
    seeds = list(range(STATS_SEED0, STATS_SEED0 + N_STATS))
    cases = {s: gen_stats_case(s) for s in seeds}

    def one(s):
        return s, _try(run_stats_case, cases[s], tmp_root / f"st_{s}")

    with ThreadPoolExecutor(WORKERS) as ex:
        results = dict(ex.map(one, seeds))
    failing = {s: m for s, m in results.items() if m}
    groups = {}
    for s, m in failing.items():
        label = cases[s]["kind"] + "__" + "-".join(sorted({f"{x['file']}.{x.get('col', '')}" for x in m}))
        groups.setdefault(label, []).append(s)
    lines = [f"{len(failing)}/{len(seeds)} stats cases disagree; {len(groups)} distinct kinds:"]
    for label, ss in sorted(groups.items()):
        s0 = min(ss, key=lambda s: len(json.dumps(cases[s])))
        c = shrink_stats(cases[s0], tmp_root / f"sshrink_{s0}")
        folder, mism = save_fixture(f"stats_{label[:50]}_seed{s0}", c, run_stats_case,
                                    f"stats seed {s0}; same-kind seeds: {ss[:20]}")
        lines.append(f"  [{label}] {len(ss)} cases e.g. {ss[:8]} -> {folder.name}: {mism[:2]}")
    print("\n".join(lines))
    assert not failing, "\n".join(lines)


def shrink_stats(case: dict, folder: Path, max_tries: int = 60) -> dict:
    """Shrink a failing stats case: fewer reps, shorter series, fewer strategy columns."""
    c, tries = dict(case), 0

    def fails(cc):
        nonlocal tries
        tries += 1
        m = _try(run_stats_case, cc, folder)
        return bool(m) and m[0].get("file") != "harness"

    if "reps" in c:
        while c["reps"] > 1 and tries < max_tries:
            c2 = dict(c, reps=max(1, c["reps"] // 2))
            if not fails(c2):
                break
            c = c2
    if c["kind"] == "pbo":
        k = 0
        while len(c["matrix"][0]) > 2 and k < len(c["matrix"][0]) and tries < max_tries:
            c2 = dict(c, matrix=[r[:k] + r[k + 1:] for r in c["matrix"]])
            if fails(c2):
                c = c2
            else:
                k += 1
    return c


# =============================================================================================
# 6. Targeted tests for specific suspected defects (small, precise, fast)
# =============================================================================================
def _simple_case(decs, tes, ys, xs, cfg, feats=None):
    rows = [{"row_id": "r%04d" % i, "dec": decs[i], "te": tes[i], "y": float(ys[i]),
             "x": [float(v) for v in xs[i]]} for i in range(len(decs))]
    full = {"lambda": 1.0, "alpha": 0.5, "min_train": 5, "embargo_days": 0, "inner_cv": 0,
            "inner_folds": 5, "lambda_grid": [0.01, 0.1, 1.0, 10.0, 100.0], "gbm_n_trees": 1,
            "gbm_lr": 1.0, "gbm_max_depth": 1, "gbm_min_leaf": 1, "max_iter": 1000, "tol": 1e-10}
    full.update(cfg)
    return {"rows": rows, "features": feats or ["f%d" % k for k in range(len(xs[0]))], "cfg": full,
            "cpp_threads": 1}


def test_dates_spanning_march_2000(tmp_root):
    """Monthly rows 1999-06 .. 2000-09, target_end = decision date. Every row's training
    set is simply 'all earlier rows', so n_train must be 0,1,2,... in BOTH programs."""
    decs = [_add_months(dt.date(1999, 6, 15), i) for i in range(16)]
    rng = np.random.default_rng(0)
    case = _simple_case(decs, decs, rng.normal(size=16), rng.normal(size=(16, 2)),
                        {"model": "ridge", "min_train": 3})
    folder = tmp_root / "t_dates"
    run_wf_case(case, folder)
    py = [int(r[2]) for r in read_csv(folder / "py_preds.csv")[1:]] if (folder / "py_preds.csv").exists() else None
    assert py == list(range(16)), f"python n_train wrong: {py}"
    mism = run_wf_case(case, folder)
    if mism:
        save_fixture("date_era_2000", case, run_wf_case,
                     "C++ days_from_civil returns era*400 (should be era*146097): any dataset that "
                     "crosses 2000-03-01 gets wrong day numbers in C++")
    assert not mism, f"C++ disagrees on a dataset crossing 2000-03-01: {mism[:3]}"


def _adjacent_standardized_values():
    """Search for 4 raw training values whose STANDARDIZED values (spec section 2) at
    sorted positions 1,2 are adjacent doubles a<b with (a+b)/2 rounding UP to b."""
    from src.ml.trainer_py import standardize_fit, standardize_row
    rng = np.random.default_rng(7)
    for _ in range(20000):
        v = float(rng.uniform(0.2, 0.8))
        raw = [0.0, v, math.nextafter(v, 2.0), 1.0]
        Xtr = np.array(raw).reshape(-1, 1)
        means, sds, dropped = standardize_fit(Xtr)
        z = [standardize_row(np.array([x]), means, sds, dropped)[0] for x in raw]
        a, b = z[1], z[2]
        if math.nextafter(a, 9.0) == b and (a + b) / 2.0 == b:
            return raw
    raise RuntimeError("no adjacent pair found")


def test_gbm_split_children_follow_threshold_rule(tmp_root):
    """ML_SPEC.md sec. 3: 'Children: L = {x'_k <= threshold}'. When the two values around
    the best cut are ADJACENT doubles, threshold=(a+b)/2 rounds to b, so the row with
    value b belongs to L by the spec's rule. Python partitions by the rule; check C++."""
    raw = _adjacent_standardized_values()
    decs = [dt.date(2020, m, 1) for m in range(1, 6)]
    ys = [0.0, 0.0, 1.0, 2.0, float("nan")]
    xs = [[raw[0]], [raw[1]], [raw[2]], [raw[3]], [raw[3]]]
    case = _simple_case(decs, decs, ys, xs, {"model": "gbm", "min_train": 4})
    mism = run_wf_case(case, tmp_root / "t_gbm_adj")
    if mism:
        save_fixture("gbm_adjacent_threshold", case, run_wf_case,
                     "C++ gbm builds children from the sorted CUT POSITION instead of the spec's "
                     "x'<=threshold rule; differs when threshold==(a+b)/2 rounds to b")
    assert not mism, f"gbm child partition differs: {mism}"


def test_inner_cv_when_no_fold_is_usable(tmp_root):
    """Daily rows with a 60-day horizon: inside a small T_i every inner-training row is
    purged, so NO inner fold can be scored for ANY lambda. Both programs must then make
    the same choice (Python: falls back to config lambda; C++ comment claims the same)."""
    decs = [dt.date(2021, 1, 1) + dt.timedelta(days=i) for i in range(90)]
    tes = [d + dt.timedelta(days=60) for d in decs]
    rng = np.random.default_rng(3)
    case = _simple_case(decs, tes, rng.normal(size=90), rng.normal(size=(90, 3)),
                        {"model": "ridge", "inner_cv": 1, "min_train": 5, "lambda": 1.0})
    mism = run_wf_case(case, tmp_root / "t_icv")
    if mism:
        save_fixture("inner_cv_no_usable_fold", case, run_wf_case,
                     "when every inner fold is empty/purged, Python uses config lambda but C++ "
                     "picks the LARGEST grid lambda (inf==inf tie-break overrides its fallback)")
    assert not mism, f"lambda_used differs when no inner fold is usable: {mism[:3]}"


def test_seed_at_or_above_2_pow_63(tmp_root):
    """splitmix64 state is a uint64, so any seed in [0, 2^64) is valid. Python masks to
    64 bits; check C++ parses large seeds the same way instead of saturating."""
    case = {"kind": "permtest", "x": [0.1, 0.5, -0.3, 0.9, 0.2, -0.7], "y": [0.2, -0.1, 0.7, 0.3, 0.0, 0.4],
            "reps": 20, "rseed": 2 ** 63 + 12345}
    mism = run_stats_case(case, tmp_root / "t_seed")
    if mism:
        save_fixture("seed_ge_2_63", case, run_stats_case,
                     "C++ parse_int_strict uses strtoll: seeds >= 2^63 silently saturate to 2^63-1")
    assert not mism, f"large seed gives different random streams: {mism[:3]}"


def _cpp_style_quantile(data, q):
    """Copy of cpp/ml_trainer/src/stats_utils.cpp quantile_linear: h=(n-1)*q, a+frac*(b-a).
    numpy's type-7 instead uses h = n*q + (1-q) - 1 and, for frac >= 0.5, b - (b-a)*(1-frac);
    these round differently in ~0.3% of (sample, q) pairs."""
    d = sorted(data)
    n = len(d)
    h = (n - 1.0) * q
    lo = math.floor(h)
    if lo >= n - 1:
        return d[-1]
    return d[lo] + (h - lo) * (d[lo + 1] - d[lo])


def test_bootstrap_summary_quantiles_exact(tmp_root):
    """ML_SPEC.md sec. 5: bootstrap quantiles are 'numpy linear / type-7' and stats must
    match EXACTLY. The integration harness never diffed the *_summary.csv files. Find a
    (series, seed) where numpy's and the C++ formula's rounding differ, then run both CLIs."""
    from src.ml.trainer_py import run_bootstrap, _QUANTILE_LEVELS
    rng = np.random.default_rng(11)
    series = rng.normal(0.0005, 0.01, 120)
    found = None
    for seed in range(400):
        means, _ = run_bootstrap(series, 5, 113, seed)
        npq = np.quantile(means, _QUANTILE_LEVELS, method="linear")
        if any(_cpp_style_quantile(means, q) != v for q, v in zip(_QUANTILE_LEVELS, npq)):
            found = seed
            break
    assert found is not None, "search found no rounding-sensitive case (unexpected)"
    case = {"kind": "bootstrap", "series": series.tolist(), "block": 5, "reps": 113, "rseed": found}
    mism = run_stats_case(case, tmp_root / "t_quant")
    if mism:
        save_fixture("bootstrap_quantile_rounding", case, run_stats_case,
                     "C++ quantile_linear uses h=(n-1)*q and a+f*(b-a); numpy type-7 uses "
                     "h=n*q+(1-q)-1 and b-(b-a)*(1-f) when f>=0.5 -> last-bit differences")
    assert not mism, f"bootstrap summary quantiles differ: {mism[:3]}"


def test_ridge_cholesky_failure_path(tmp_root):
    """lambda=0 with an exactly duplicated column makes X'X singular: the spec says a
    Cholesky pivot <= 1e-14 means status=fail, pred=NaN. Both programs must agree on
    WHICH rows fail (the fuzz never reaches this: its lambda is always >= 1e-4)."""
    decs = [_add_months(dt.date(2010, 1, 1), i) for i in range(30)]
    rng = np.random.default_rng(5)
    a = rng.normal(size=30)
    xs = np.column_stack([a, a, rng.normal(size=30)])
    case = _simple_case(decs, decs, rng.normal(size=30), xs, {"model": "ridge", "lambda": 0.0, "min_train": 4})
    mism = run_wf_case(case, tmp_root / "t_chol")
    st = {r[7] for r in read_csv(tmp_root / "t_chol" / "py_preds.csv")[1:]}
    assert "fail" in st, f"expected some status=fail rows, got {st}"
    assert not mism, f"Cholesky failure path differs: {mism[:3]}"


# =============================================================================================
# 7. ROUND 2: replay of saved failures + targeted tests for input/edge disagreements
# =============================================================================================
def _load_wf_fixture(folder: Path) -> dict:
    """Turn a saved walk-forward fixture folder (data.csv + config_py.txt + config_cpp.txt)
    back into the in-memory 'case' dict that run_wf_case() understands."""
    rows_txt = read_csv(folder / "data.csv")
    feats = rows_txt[0][4:]
    rows = []
    for r in rows_txt[1:]:
        rows.append({"row_id": r[0], "dec": dt.date.fromisoformat(r[1]), "te": dt.date.fromisoformat(r[2]),
                     "y": float(r[3]) if r[3] else float("nan"),
                     "x": [float(v) if v else float("nan") for v in r[4:]]})
    cfg, threads = {}, 1
    for name in ("config_py.txt", "config_cpp.txt"):
        for line in (folder / name).read_text().splitlines():
            k, _, v = line.partition("=")
            if k == "n_threads":
                threads = int(v) if name == "config_cpp.txt" else threads
            elif k == "lambda_grid":
                cfg[k] = [float(g) for g in v.split(",")]
            elif k and name == "config_py.txt":
                cfg[k] = v                          # text; write_wf_case writes it back verbatim
    return {"rows": rows, "features": feats, "cfg": cfg, "cpp_threads": threads}


def _fixture_folders():
    out = []
    for d in sorted(FIXTURES.glob("ml_fail_*")):
        info = json.loads((d / "info.json").read_text()) if (d / "info.json").exists() else {}
        if info.get("replay") == "raw":
            continue                                # hand-made raw-file fixture: has its own test
        out.append(d)
    return out


@pytest.mark.parametrize("folder", _fixture_folders(), ids=lambda d: d.name[8:60])
def test_replay_saved_fixtures(folder, tmp_root):
    """Every failing case saved by round 1 (and any later round) must now AGREE. Re-run in a
    scratch folder so the saved evidence (both programs' old outputs) is never overwritten."""
    info = json.loads((folder / "info.json").read_text())
    work = tmp_root / ("replay_" + folder.name[8:40])
    if (folder / "data.csv").exists():
        case = _load_wf_fixture(folder)
        mism = run_wf_case(case, work)
        if not info.get("strict_tol"):               # round 3: strict fixtures get no libm excuse
            mism = gross(mism)
    else:
        mism = run_stats_case(info["case"], work)
    assert not mism, f"{folder.name} still disagrees: {mism[:3]}"


def _run_both_raw(args_with_out, work: Path):
    """Run both programs on hand-written input files. 'OUT' in an argument is replaced by
    work/py_out or work/cpp_out. Returns (py_rc, cpp_rc, {name: text of every output file},
    python error tail, C++ error tail)."""
    work.mkdir(parents=True, exist_ok=True)
    rc1, e1 = run_py([str(a).replace("OUT", str(work / "py_out")) for a in args_with_out])
    rc2, e2 = run_cpp([str(a).replace("OUT", str(work / "cpp_out")) for a in args_with_out])
    files = {f.name: f.read_text() for f in sorted(work.glob("*_out*.csv"))}
    return rc1, rc2, files, e1[-300:], e2[-300:]


def _save_raw_fixture(name: str, inputs: dict, note: str, reproduce: list, outputs: dict):
    folder = FIXTURES / f"ml_fail_{name}"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    for fname, text in {**inputs, **outputs}.items():
        (folder / fname).write_text(text)
    (folder / "info.json").write_text(json.dumps(
        {"replay": "raw", "note": note, "reproduce": reproduce}, indent=1))
    return folder


def _floats_of_table(text: str):
    """All cells below the header of a small CSV, as floats (for an exact comparison)."""
    return [[float(c) for c in line.split(",")] for line in text.splitlines()[1:] if line]


# The stats commands' input files always have a header line (ML_SPEC.md section 7: "a blank
# line between the header and EOF is a data row"). C++ always skips line 0. Python's
# _load_series_csv / _load_matrix_csv instead GUESS: "if line 0 parses as a number it is
# data". A header that IS a number -- e.g. the "0" that pd.Series(r).to_csv(index=False)
# writes, or "0,1,2" from a DataFrame with default integer column names -- is then read as a
# data value by Python only. Same file in, different numbers out, both exit 0.
_SERIES = [0.01, -0.02, 0.03, 0.005, -0.01, 0.02, 0.004, -0.007]


def test_series_with_numeric_header_bootstrap(tmp_root):
    text = "0\n" + "\n".join(repr(v) for v in _SERIES) + "\n"     # pandas-style header "0"
    work = tmp_root / "t_hdr_boot"
    work.mkdir(parents=True, exist_ok=True)
    (work / "s.csv").write_text(text)
    args = ["bootstrap", "--series", work / "s.csv", "--block", 2, "--reps", 5, "--seed", 1, "--out", "OUT.csv"]
    rc1, rc2, files, e1, e2 = _run_both_raw(args, work)
    ok = (rc1 == rc2 == 0 and
          _floats_of_table(files.get("py_out.csv", "")) == _floats_of_table(files.get("cpp_out.csv", "")))
    if not ok:
        _save_raw_fixture("series_numeric_header", {"series_header0.csv": text},
                          "Series file whose header line is the number '0' (what pandas "
                          "Series.to_csv(index=False) writes). C++ skips line 0 as the header "
                          "(n=8); trainer_py._load_series_csv parses it as a DATA value 0.0 "
                          "(n=9), so every bootstrap rep differs, both exit 0. Same for "
                          "permtest --x/--y and pbo --matrix (_load_matrix_csv).",
                          ["python -m src.ml.trainer_py bootstrap --series DIR/series_header0.csv "
                           "--block 2 --reps 5 --seed 1 --out DIR/py_out.csv",
                           "cpp/ml_trainer/build/ml_trainer.exe bootstrap --series DIR/series_header0.csv "
                           "--block 2 --reps 5 --seed 1 --out DIR/cpp_out.csv"], files)
    assert ok, (f"bootstrap on a series with header '0' disagrees (py rc={rc1}, cpp rc={rc2}):\n"
                f"py : {files.get('py_out.csv', e1)[:200]}\ncpp: {files.get('cpp_out.csv', e2)[:200]}")


def test_series_with_numeric_header_permtest(tmp_root):
    work = tmp_root / "t_hdr_perm"
    work.mkdir(parents=True, exist_ok=True)
    (work / "x.csv").write_text("0\n1\n2\n3\n4\n5\n")
    (work / "y.csv").write_text("0\n2\n1\n4\n3\n6\n")
    rc1, rc2, files, e1, e2 = _run_both_raw(
        ["permtest", "--x", work / "x.csv", "--y", work / "y.csv", "--reps", 3, "--seed", 1, "--out", "OUT.csv"], work)
    py_s = _floats_of_table(files.get("py_out_summary.csv", ""))
    cpp_s = _floats_of_table(files.get("cpp_out_summary.csv", ""))
    assert rc1 == rc2 == 0 and py_s == cpp_s, \
        f"[r_obs, p] differ for x/y files with header '0': python {py_s} vs C++ {cpp_s}"


def test_matrix_with_numeric_header_pbo(tmp_root):
    """T=11 rows, S=4: C++ drops 11 % 4 = 3 rows; Python (header read as a data row of
    0,1,2) has 12 rows, drops none and treats the header as 'returns' 0, 1 and 2."""
    rng = np.random.default_rng(0)
    M = rng.normal(0, 0.01, (11, 3))
    text = "0,1,2\n" + "\n".join(",".join(repr(float(v)) for v in r) for r in M) + "\n"
    work = tmp_root / "t_hdr_pbo"
    work.mkdir(parents=True, exist_ok=True)
    (work / "m.csv").write_text(text)
    rc1, rc2, files, e1, e2 = _run_both_raw(["pbo", "--matrix", work / "m.csv", "--S", 4, "--out", "OUT.csv"], work)
    py_l = _floats_of_table(files.get("py_out.csv", ""))
    cpp_l = _floats_of_table(files.get("cpp_out.csv", ""))
    if py_l != cpp_l:
        _save_raw_fixture("matrix_numeric_header", {"matrix_header012.csv": text},
                          "pbo matrix whose header is '0,1,2' (pandas DataFrame default integer "
                          "column names). C++ treats line 0 as the header (T=11); "
                          "trainer_py._load_matrix_csv treats it as a data row (T=12).",
                          ["python -m src.ml.trainer_py pbo --matrix DIR/matrix_header012.csv --S 4 "
                           "--out DIR/py_out.csv",
                           "cpp/ml_trainer/build/ml_trainer.exe pbo --matrix DIR/matrix_header012.csv --S 4 "
                           "--out DIR/cpp_out.csv"], files)
    assert rc1 == rc2 == 0 and py_l == cpp_l, f"pbo lambda_c differ with header '0,1,2': py {py_l} cpp {cpp_l}"


def test_min_train_zero_empty_training_set(tmp_root):
    """ML_SPEC.md section 8 treats min_train=0 as legal ('lets a row be trained on an empty
    set'). The first row then has |T_i| = 0. Both programs must produce the same file."""
    decs = [dt.date(2020, m, 1) for m in range(1, 7)]
    ys = [-0.2, -0.1, 0.0, 0.1, 0.2, 0.3]
    xs = [[float(i)] for i in range(6)]
    bad = {}
    for model in ("ridge", "enet", "logit", "gbm"):
        case = _simple_case(decs, decs, ys, xs, {"model": model, "min_train": 0})
        mism = run_wf_case(case, tmp_root / f"t_mt0_{model}")
        if mism:
            bad[model] = mism[:2]
            if model == "ridge":
                save_fixture("min_train_zero", case, run_wf_case,
                             "min_train=0: row r0000 has an EMPTY training set. trainer_py raises "
                             "ZeroDivisionError (seq_dot(...)/n with n=0 in fit_ridge; same in "
                             "fit_enet/fit_logit/_grow_gbm_tree) and writes nothing; C++ writes "
                             "pred=nan, status=ok for that row and normal rows after it.")
    assert not bad, f"min_train=0 disagreements: {bad}"


def test_pbo_many_strategies_libm_log(tmp_root):
    """lambda_c = ln(w/(1-w)) goes through libm log(). MinGW's and Python's (UCRT) log()
    differ by 1 ulp for some w, first at N=22 strategies (k=11) -- outside the fuzz's N<=20.
    ML_SPEC.md section 6 allows an EXPLAINED libm ulp difference, so lambda_c is checked to
    2 ulp; the PBO value itself (a count of lambda_c <= 0) must still match exactly, since
    log() never changes sign across implementations."""
    from src.ml.trainer_py import run_pbo
    N, S = 22, 4
    target = math.log((12 / 23) / (1.0 - 12 / 23))   # omega = 12/23 (k=11): the ulp-sensitive value
    for seed in range(200):                          # find a matrix where some combo hits k=11
        M = np.random.default_rng(seed).normal(0, 0.01, (S * 6, N))
        if target in run_pbo(M, S)[0]:
            break
    else:
        pytest.skip("no matrix hitting omega=12/23 found")
    case = {"kind": "pbo", "matrix": M.tolist(), "S": S}
    work = tmp_root / "t_pbo22"
    run_stats_case(case, work)
    py = [float(r[1]) for r in read_csv(work / "py_out.csv")[1:]]
    cpp = [float(r[1]) for r in read_csv(work / "cpp_out.csv")[1:]]
    ulp_diffs = sum(1 for a, b in zip(py, cpp) if a != b)
    print(f"pbo N=22 (matrix seed {seed}): {ulp_diffs}/{len(py)} lambda_c differ by libm-log ulps "
          f"-> lambda_c is NOT bit-exact for N>=22, PBO still is")
    assert len(py) == len(cpp) == 6
    assert all(abs(a - b) <= 2 * math.ulp(max(abs(a), abs(b))) for a, b in zip(py, cpp))
    assert float(read_csv(work / "py_out_summary.csv")[1][0]) == float(read_csv(work / "cpp_out_summary.csv")[1][0])


@pytest.mark.xfail(strict=False, reason="ML_SPEC.md does not define permtest with < 2 usable pairs: "
                   "C++ exits with an error, Python writes NaN r_perm (documented divergence)")
def test_permtest_fewer_than_two_pairs(tmp_root):
    case = {"kind": "permtest", "x": [1.0, float("nan"), 3.0], "y": [2.0, 5.0, float("nan")],
            "reps": 3, "rseed": 1}
    assert not run_stats_case(case, tmp_root / "t_perm1")


@pytest.mark.xfail(strict=False, reason="blank target_end (allowed by C++ when y is blank) crashes "
                   "trainer_py.parse_iso_date_to_days; the real pipeline always fills target_end")
def test_blank_target_end_on_unrealized_row(tmp_root):
    work = tmp_root / "t_blank_te"
    work.mkdir(parents=True, exist_ok=True)
    lines = ["row_id,decision_ts,target_end,y,f0"] + \
        [f"r{i},2020-0{i + 1}-01,2020-0{i + 1}-01,{0.1 * i!r},{float(i * i)!r}" for i in range(5)] + \
        ["r5,2020-06-01,,,7.0"]
    (work / "d.csv").write_text("\n".join(lines) + "\n")
    (work / "c.txt").write_text("model=ridge\nmin_train=2\nn_threads=1\n")
    rc1, rc2, files, e1, e2 = _run_both_raw(["walkforward", "--data", work / "d.csv", "--config", work / "c.txt",
                                             "--out", "OUT.csv", "--coefs", "OUT_coefs.csv"], work)
    assert rc1 == rc2 == 0, f"py rc={rc1} ({e1[-120:]}), cpp rc={rc2}"


# =============================================================================================
# 8. ROUND 3: logit line-search attribution, an "extremes" fuzz, non-finite feature values
# =============================================================================================
# Why: the walk-forward fuzz above EXCUSES logit differences up to 1e-6 (relative) as "libm
# noise" (Python and MinGW use different exp/log1p). Round 3 found that some of those
# differences are NOT libm noise at all: ML_SPEC.md sec. 3 says the logit line search may
# "halve (up to 30 times)", i.e. try the 31 steps 1, 1/2, ..., 2^-30. C++ tries all 31;
# trainer_py.fit_logit's loop `for _halve in range(30)` tries only 30 (1 .. 2^-29). When no
# step is accepted (flat objective: tiny lambda, tol=0, separable labels) the two programs
# then move by DIFFERENT amounts. To tell the two causes apart we re-run Python with a copy
# of fit_logit whose loop count is 31 (the "literal" version): if THAT copy agrees with C++
# to 1e-9, the difference was the line search, not libm, and it is reported as a failure.
import contextlib
import inspect

N_R3 = int(os.environ.get("ML_FUZZ_R3", "60"))
R3_SEED0 = int(os.environ.get("ML_FUZZ_R3_SEED0", "70000"))


def _literal_fit_logit():
    """A copy of trainer_py.fit_logit with the line search running the spec's 31 trials.
    Returns None if trainer_py no longer contains the 30-trial loop (i.e. it was fixed)."""
    from src.ml import trainer_py
    code = inspect.getsource(trainer_py.fit_logit)
    patched = code.replace("for _halve in range(30):", "for _halve in range(31):")
    if patched == code:
        return None
    namespace = dict(trainer_py.__dict__)          # same helpers (sigmoid, cholesky_solve, ...)
    exec(patched, namespace)
    return namespace["fit_logit"]


@contextlib.contextmanager
def _python_logit_patched(fit):
    """Temporarily swap trainer_py.fit_logit inside THIS process (the configs use n_threads=1,
    so joblib runs every row in this same process and sees the swap)."""
    from src.ml import trainer_py
    original = trainer_py.fit_logit
    trainer_py.fit_logit = fit
    try:
        yield
    finally:
        trainer_py.fit_logit = original


def _run_py_here(args):
    """Run the Python trainer's command-line entry point inside this process (not the pool)."""
    from src.ml import trainer_py
    try:
        trainer_py.main([str(a) for a in args])
        return 0, ""
    except BaseException as exc:                      # argparse exits with SystemExit
        return 1, repr(exc)[-400:]


def attribute_logit(case: dict, folder: Path, mism: list) -> list:
    """For a logit case with differences tagged 'libm_noise': re-run Python with the literal
    31-trial line search. If that version matches C++ within the spec's 1e-9, the tagged
    differences were really the line-search defect -> they are no longer excused."""
    if case["cfg"]["model"] != "logit" or not any("libm_noise" in m for m in mism):
        return mism
    fit = _literal_fit_logit()
    if fit is None:
        return mism
    with _python_logit_patched(fit):
        rc, _ = _run_py_here(["walkforward", "--data", folder / "data.csv", "--config", folder / "config_py.txt",
                              "--out", folder / "pyL_preds.csv", "--coefs", folder / "pyL_coefs.csv"])
    if rc != 0:
        return mism
    ys = [abs(r["y"]) for r in case["rows"] if not math.isnan(r["y"])]
    tol = LINEAR_TOL * max([1.0] + ys)
    tols = {"row_id": None, "decision_ts": None, "status": None, "n_train": 0.0,
            "n_features_used": 0.0, "lambda_used": 0.0, "pred": tol, "prob": LINEAR_TOL}
    ctol = {c: tol for c in ["b0"] + case["features"]}
    ctol["row_id"] = None
    literal_vs_cpp = (compare_tables(folder / "pyL_preds.csv", folder / "cpp_preds.csv", tols, "preds")
                      + compare_tables(folder / "pyL_coefs.csv", folder / "cpp_coefs.csv", ctol, "coefs"))
    if literal_vs_cpp:
        return mism                                   # literal copy differs too -> really libm (or other)
    out = []
    for m in mism:
        m = dict(m)
        if m.pop("libm_noise", None) is not None:
            m["cause"] = "python fit_logit line search tries 30 steps, spec/C++ 31"
        out.append(m)
    return out


# Round 5: no difference between the trainers is excused any more -- neither "libm noise" (LOGIT_NOISE_TOL = 0)
# nor "lambda ~ 0, only the coefficients differ" (this switch). Both excuses only existed because the two
# trainers rounded exp / log1p differently; with ML_SPEC.md section 12 they return identical bits.
EXCUSE_ILL_CONDITIONED = False


def excuse_ill_conditioned(case: dict, mism: list) -> list:
    """lambda ~ 0 logit with duplicate columns (or more features than rows): the Hessian is
    singular except for the spec's +1e-12 on the diagonal, so its condition number is ~1e12
    and the libm ulp differences above get amplified ~1e12-fold -- but ONLY along directions
    the data cannot identify (e.g. how a total weight is split between two identical
    columns). Predictions do not depend on that split. So when lambda <= 1e-8, every
    prediction agrees and only COEFFICIENTS differ (and the line search was not the cause),
    tag them 'ill_conditioned' (reported, not failed).
    ROUND 5: switched off (EXCUSE_ILL_CONDITIONED = False). The two trainers now use the same exp /
    log1p and the same operation order, so even a lambda ~ 0 fit gives IDENTICAL coefficients; a
    coefficient-only difference is a failure like any other (ML_SPEC.md sections 11-12)."""
    if (not EXCUSE_ILL_CONDITIONED or case["cfg"]["model"] != "logit"
            or float(case["cfg"]["lambda"]) > 1e-8 or case["cfg"].get("inner_cv")):
        return mism
    left = [m for m in mism if "libm_noise" not in m]
    if not left or any(m.get("file") != "coefs" or "cause" in m for m in left):
        return mism
    return [dict(m, ill_conditioned=True, libm_noise=m.get("libm_noise", True)) for m in mism]


def run_wf_case_attributed(case: dict, folder: Path):
    return excuse_ill_conditioned(case, attribute_logit(case, folder, run_wf_case(case, folder)))


def gen_r3_case(seed: int) -> dict:
    """An 'extremes' case: a normal fuzz case pushed into corners the main fuzz avoids --
    lambda far below 1e-4 (even exactly 0), tol = 0 (never stop early), logit-heavy.
    Budgets are smaller because tol=0 makes every fit run its maximum iterations."""
    rng = np.random.default_rng(seed + 7_000_000)
    model = ["logit", "logit", "enet", "ridge"][seed % 4]
    budget = {"logit": 4e5, "enet": 1.5e6, "ridge": 6e6}[model]
    case = gen_wf_case(seed, budget=budget, force_model=model)
    cfg = case["cfg"]
    if rng.random() < 0.6:
        cfg["lambda"] = float(rng.choice([0.0, 1e-12, 1e-8, 1e-6, 3e-5]))
    cfg["tol"] = float(rng.choice([0.0, 0.0, 1e-14]))
    cfg["max_iter"] = int(min(cfg["max_iter"], 150))
    cfg["lambda_grid"] = sorted(set(cfg["lambda_grid"] + [float(rng.choice([1e-8, 1e-6]))]))
    return case


def _attributed_results(cases, prefix, tmp_root, seeds):
    def one(s):
        return s, _try(run_wf_case, cases[s], tmp_root / f"{prefix}_{s}")

    with ThreadPoolExecutor(WORKERS) as ex:
        results = dict(ex.map(one, seeds))
    # attribution runs Python in THIS process with a patched fit_logit -> one case at a time
    return {s: excuse_ill_conditioned(cases[s], attribute_logit(cases[s], tmp_root / f"{prefix}_{s}", m))
            for s, m in results.items()}


def test_fuzz_walkforward_r3_extremes(tmp_root):
    seeds = list(range(R3_SEED0, R3_SEED0 + N_R3))
    cases = {s: gen_r3_case(s) for s in seeds}
    results = _attributed_results(cases, "r3", tmp_root, seeds)
    failing = {s: gross(m) for s, m in results.items() if gross(m)}
    noisy = sorted(s for s, m in results.items() if any("libm_noise" in x for x in m))
    illc = sorted(s for s, m in results.items() if any("ill_conditioned" in x for x in m))
    groups = {}
    for s, m in failing.items():
        cause = "logit_line_search" if any("cause" in x for x in m) else _classify_wf(cases[s], m)
        groups.setdefault(cause, []).append(s)
    lines = [f"r3 extremes: models { {k: sum(1 for s in seeds if cases[s]['cfg']['model'] == k) for k in ('ridge', 'enet', 'logit')} }",
             f"still-excused libm noise (the literal line search does NOT explain it): {len(noisy)} cases {noisy[:15]}",
             f"  of which lambda~0 ill-conditioned (coefs only, preds agree): {len(illc)} cases {illc[:15]}",
             f"{len(failing)}/{len(seeds)} cases disagree; {len(groups)} kinds:"]
    for label, ss in sorted(groups.items()):
        s0 = min(ss, key=lambda s: len(cases[s]["rows"]) * max(1, len(cases[s]["features"])))
        small = shrink_wf(cases[s0], tmp_root / f"r3shrink_{s0}", max_tries=60, run_fn=run_wf_case_attributed)
        folder, mism = save_fixture(f"r3_{label[:50]}_seed{s0}", small, run_wf_case_attributed,
                                    f"round-3 extremes fuzz seed {s0}; same-kind seeds: {ss[:20]}")
        info = json.loads((folder / "info.json").read_text())
        info["strict_tol"] = True                     # the replay must not excuse it as libm noise
        (folder / "info.json").write_text(json.dumps(info, indent=1, default=str))
        lines.append(f"  [{label}] seeds={ss[:12]} -> {folder.name} ({len(small['rows'])} rows, "
                     f"{len(small['features'])} feats) first: {mism[:2]}")
    print("\n".join(lines))
    assert not failing, "\n".join(lines)


def test_fuzz_logit_noise_attribution(tmp_root):
    """Re-check the MAIN fuzz's logit cases (same seeds as test_fuzz_walkforward): how many of
    the differences it excused as 'libm noise' are really the line-search defect?"""
    seeds = [s for s in range(WF_SEED0, WF_SEED0 + N_WF)
             if str(np.random.default_rng(s).choice(["ridge", "enet", "logit", "gbm"])) == "logit"]
    cases = {s: gen_wf_case(s) for s in seeds}
    results = _attributed_results(cases, "attr", tmp_root, seeds)
    by_ls = sorted(s for s, m in results.items() if any("cause" in x for x in m))
    libm = sorted(s for s, m in results.items() if any("libm_noise" in x for x in m))
    other = sorted(s for s, m in results.items() if gross(m) and s not in by_ls)
    print(f"main-fuzz logit cases: {len(seeds)}; line-search-caused: {len(by_ls)} {by_ls[:15]}; "
          f"still libm noise: {len(libm)} {libm[:15]}; other failures: {other}")
    assert not by_ls and not other, (f"{len(by_ls)} logit cases excused as libm noise are really the "
                                     f"30-vs-31 line-search defect: seeds {by_ls[:15]}; other: {other}")


def test_logit_line_search_tries_31_steps(tmp_root):
    """Saved, shrunk case (5 training rows, lambda=1e-8, tol=0): the line search is exhausted,
    so Python (30 trials) and C++ (31 trials = the spec's 'halve up to 30 times') step by
    different amounts. Checked with the spec's strict 1e-9 tolerance, no libm excuse."""
    folder = FIXTURES / "ml_fail_logit_line_search_30_trials"
    case = _load_wf_fixture(folder)
    work = tmp_root / "t_ls31"
    mism = run_wf_case(case, work)
    explained = attribute_logit(case, work, mism)
    by_line_search = any("cause" in m for m in explained)
    assert not mism, (f"logit coefficients differ beyond 1e-9 (line search exhausted). The literal "
                      f"31-trial Python copy matches C++ exactly: {by_line_search}. First: {mism[:2]}")


# A raw feature value 'inf' (a ratio feature that divided by zero -- pandas writes it as
# "inf"), or two huge finite values whose SUM overflows (1.7e308 + 1.7e308 = inf), make the
# spec's training mean inf and sd NaN; NaN is not < 1e-12, so the feature is NOT dropped and
# every standardized value becomes NaN. ML_SPEC.md does not say what to do with non-finite
# features, but both programs exit 0 -- so they must at least write the SAME file (or both
# refuse the input, as section 9 already requires for bootstrap/pbo). Round 3: enet and gbm differ.
def _nonfinite_case(model: str, kind: str):
    if model == "gbm":                                # the shrunk gbm fixture: 12 rows, 1 feature
        return _load_wf_fixture(FIXTURES / "ml_fail_gbm_nonfinite_feature") if kind == "inf" else None
    rng = np.random.default_rng(1)
    decs = [dt.date(2020, m, 1) for m in range(1, 9)]
    f1 = rng.normal(size=8)
    big = [math.inf] if kind == "inf" else [1.7e308, 1.7e308]
    f0 = [1.0] + big + [3.0, 4.0, 5.0, 6.0, 7.0, 8.0][:7 - len(big)]   # always 8 values
    ys = list(f1 + rng.normal(size=8) * 0.3)
    return _simple_case(decs, decs, ys, [[a, b] for a, b in zip(f0, f1)],
                        {"model": model, "min_train": 5, "lambda": 0.1})


@pytest.mark.parametrize("kind", ["inf", "overflow"])
@pytest.mark.parametrize("model", ["ridge", "enet", "logit", "gbm"])
def test_nonfinite_feature_values(model, kind, tmp_root):
    case = _nonfinite_case(model, kind)
    if case is None:
        pytest.skip("gbm is covered by the 'inf' fixture")
    mism = run_wf_case(case, tmp_root / f"t_nonfinite_{model}_{kind}")
    both_refused = bool(mism) and mism[0].get("file") == "exit" and mism[0]["py_rc"] != 0 and mism[0]["cpp_rc"] != 0
    assert not mism or both_refused, f"{model}/{kind}: programs disagree on non-finite features: {mism[:3]}"


# =============================================================================================
# 9. PASS-4 regression tests: the fixes made for the round-3 findings (notes/ML_SPEC.md section 10)
# =============================================================================================
# test_logit_line_search_tries_31_steps and test_nonfinite_feature_values above pin the two
# blocking equivalence defects themselves. These add what they do not cover: that a non-finite
# column is dropped ONLY in the fits whose training window contains the bad value, the exact
# soft-threshold formula, and that BOTH trainers refuse the same bad inputs (a huge pbo --S,
# files with bare-CR line endings, misspelled command-line flags) and accept the same good ones.
@pytest.mark.parametrize("model", ["ridge", "enet", "logit", "gbm"])
def test_inf_feature_is_dropped_only_in_fits_that_contain_it(model, tmp_root):
    """Feature f0 holds one 'inf' (row 7 of 10). Rows 4-7 train on rows BEFORE row 7, so they
    never see it: both features are used. Rows 8-9 train on a window that contains the inf: f0 is
    dropped (coefficient exactly 0, not counted in n_features_used) while f1 is still fitted and
    the prediction is a normal finite number -- the same in both programs."""
    n = 10
    decs = [dt.date(2020, m, 1) for m in range(1, n + 1)]
    rng = np.random.default_rng(5)
    f1 = rng.normal(size=n)
    f0 = [float(v) for v in rng.normal(size=n)]
    f0[7] = math.inf
    ys = list(f1 + 0.3 * rng.normal(size=n))
    case = _simple_case(decs, decs, ys, [[a, b] for a, b in zip(f0, f1)],
                        {"model": model, "min_train": 4, "lambda": 0.1})
    work = tmp_root / f"t_infdrop_{model}"
    mism = run_wf_case(case, work)
    assert not mism, f"{model}: the programs disagree on an inf feature: {mism[:3]}"
    preds = read_csv(work / "py_preds.csv")[1:]
    assert [int(r[6]) for r in preds] == [0, 0, 0, 0, 2, 2, 2, 2, 1, 1], [r[6] for r in preds]
    assert all(math.isfinite(float(r[3])) for r in preds[8:]), [r[3] for r in preds[8:]]
    if model != "gbm":
        for r in read_csv(work / "py_coefs.csv")[1:][8:]:
            assert float(r[2]) == 0.0 and math.isfinite(float(r[3])), r


def test_overflowing_sum_feature_is_dropped_like_an_inf_feature(tmp_root):
    """Two finite 1.7e308 values: their SUM overflows to inf, so the training mean is inf and
    the sd NaN -- the same 'not a finite number' case as a literal inf. Dropped in both."""
    from src.ml.trainer_py import standardize_fit
    assert standardize_fit(np.array([[1.7e308], [1.7e308], [1.0]]))[2].tolist() == [True]
    assert standardize_fit(np.array([[1.0], [math.inf], [3.0]]))[2].tolist() == [True]
    assert standardize_fit(np.array([[1.0], [-math.inf], [math.inf]]))[2].tolist() == [True]   # mean NaN
    assert standardize_fit(np.array([[1.0], [2.0], [3.0]]))[2].tolist() == [False]


def test_soft_threshold_follows_the_spec_formula_exactly():
    """S(a, t) = sign(a) * max(|a| - t, 0), written as C++'s models.cpp writes it. NaN in -> NaN
    out (the old Python returned 0.0, the C++ NaN), and a negative t shrinks AWAY from zero."""
    from src.ml.trainer_py import soft_threshold as S
    nan, inf = math.nan, math.inf
    assert S(3.0, 1.0) == 2.0 and S(-3.0, 1.0) == -2.0
    assert S(0.5, 1.0) == 0.0 and S(-0.5, 1.0) == 0.0 and S(1.0, 1.0) == 0.0
    assert math.isnan(S(nan, 0.1)) and math.isnan(S(nan, 0.0))
    assert S(inf, 1.0) == inf and S(-inf, 1.0) == -inf
    assert math.isnan(S(inf, inf))                      # inf - inf
    assert S(-0.01, -0.025) == pytest.approx(-0.035, abs=1e-15)   # old Python gave +0.015


def _pbo_matrix_file(work: Path, rows: int = 60, cols: int = 3) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    M = np.random.default_rng(2).normal(0, 0.01, (rows, cols))
    path = work / "m.csv"
    path.write_text("\n".join([",".join(f"s{k}" for k in range(cols))]
                              + [",".join(repr(float(v)) for v in r) for r in M]) + "\n")
    return path


def test_pbo_refuses_a_huge_S_in_both_trainers_and_still_runs_small_ones(tmp_root):
    """C(S, S/2) must not exceed 3,000,000 (S <= 24): --S 40 (1.4e11 combinations) and --S 26
    (10.4 million) are refused up front by BOTH, with an error naming the limit and no output
    written; --S 4 runs in both and gives the same numbers."""
    work = tmp_root / "t_pbo_limit"
    m = _pbo_matrix_file(work)
    for S in (40, 26):
        wk = work / f"S{S}"
        wk.mkdir(parents=True, exist_ok=True)
        rc1, rc2, files, e1, e2 = _run_both_raw(["pbo", "--matrix", m, "--S", S, "--out", "OUT.csv"], wk)
        assert rc1 != 0 and rc2 == 1, f"--S {S}: python rc={rc1}, cpp rc={rc2}"
        assert "limit" in e1 and "limit" in e2, (e1, e2)
        assert not files, f"--S {S}: a refused run must not write files, got {sorted(files)}"
    wk = work / "S4"
    wk.mkdir(parents=True, exist_ok=True)
    rc1, rc2, files, e1, e2 = _run_both_raw(["pbo", "--matrix", m, "--S", 4, "--out", "OUT.csv"], wk)
    assert rc1 == rc2 == 0, (e1, e2)
    assert _floats_of_table(files["py_out.csv"]) == _floats_of_table(files["cpp_out.csv"])
    from src.ml.trainer_py import pbo_combination_count, MAX_PBO_COMBINATIONS
    assert pbo_combination_count(16) == 12870 and pbo_combination_count(24) == 2704156
    assert pbo_combination_count(26) > MAX_PBO_COMBINATIONS and pbo_combination_count(10 ** 9) > MAX_PBO_COMBINATIONS


_FOUR_INPUTS = {
    "data": "row_id,decision_ts,target_end,y,f0\n" + "".join(
        f"r{i},2020-0{i + 1}-01,2020-0{i + 1}-01,{0.1 * i!r},{float(i * i)!r}\n" for i in range(8)),
    "config": "model=ridge\nmin_train=3\nn_threads=1\n",
    "series": "r\n" + "".join(f"{v!r}\n" for v in _SERIES),
    "matrix": "a,b\n" + "".join(f"{(i * 7) % 5 - 2},{(i * 3) % 4 - 1}\n" for i in range(16)),
}


def _four_commands(w: Path):
    """The four command lines, reading the four input kinds from folder w (the OUT placeholder is
    replaced by _run_both_raw)."""
    return {
        "walkforward": ["walkforward", "--data", w / "data.csv", "--config", w / "config.txt",
                        "--out", "OUT.csv", "--coefs", "OUT_coefs.csv"],
        "bootstrap": ["bootstrap", "--series", w / "series.csv", "--block", 2, "--reps", 5, "--seed", 1,
                      "--out", "OUT.csv"],
        "pbo": ["pbo", "--matrix", w / "matrix.csv", "--S", 4, "--out", "OUT.csv"],
        "permtest": ["permtest", "--x", w / "series.csv", "--y", w / "series.csv", "--reps", 5, "--seed", 1,
                     "--out", "OUT.csv"],
    }


def _write_four_inputs(w: Path, eol: str, cr_for: str | None = None):
    """Writes the four input files. Every file gets line ending `eol`, except the one named by
    cr_for, which gets old-Mac bare-CR endings."""
    w.mkdir(parents=True, exist_ok=True)
    names = {"data": "data.csv", "config": "config.txt", "series": "series.csv", "matrix": "matrix.csv"}
    for kind, text in _FOUR_INPUTS.items():
        e = "\r" if kind == cr_for else eol
        (w / names[kind]).write_bytes(text.replace("\n", e).encode())


def test_bare_cr_files_are_refused_by_both_trainers_and_crlf_is_fine(tmp_root):
    """A file whose lines end in a lone CR (classic-Mac / Excel 'CSV (Macintosh)') used to be read
    as ONE giant line by C++ (exit 0, empty preds.csv) and quietly accepted by Python. Now BOTH
    refuse it, for all four input kinds (dataset, config, series, matrix); a CRLF copy of the same
    inputs gives byte-identical outputs to the LF copy in both."""
    base = tmp_root / "t_crlf"
    outputs = {}
    for eol in ("\n", "\r\n"):
        w = base / ("lf" if eol == "\n" else "crlf")
        _write_four_inputs(w, eol)
        outputs[eol] = {}
        for name, args in _four_commands(w).items():
            rc1, rc2, files, e1, e2 = _run_both_raw(args, w / f"run_{name}")
            assert rc1 == rc2 == 0, f"{name} with eol={eol!r}: python rc={rc1} ({e1[-150:]}), cpp rc={rc2} ({e2[-150:]})"
            outputs[eol][name] = files
    assert outputs["\n"] == outputs["\r\n"], "CRLF inputs changed an output file"
    cr_for = {"walkforward": "data", "bootstrap": "series", "pbo": "matrix", "permtest": "series"}
    for name, kind in cr_for.items():
        w = base / f"cr_{name}"
        _write_four_inputs(w, "\n", cr_for=kind)
        rc1, rc2, files, e1, e2 = _run_both_raw(_four_commands(w)[name], w / "run")
        assert rc1 != 0 and rc2 == 1, f"{name}/{kind} with bare CR: python rc={rc1}, cpp rc={rc2}"
        assert "line endings" in e1 and "line endings" in e2, (e1[-200:], e2[-200:])
        assert not files, f"{name}: a refused run wrote {sorted(files)}"
    w = base / "cr_config"                              # the config file is read by the same reader
    _write_four_inputs(w, "\n", cr_for="config")
    rc1, rc2, files, e1, e2 = _run_both_raw(_four_commands(w)["walkforward"], w / "run")
    assert rc1 != 0 and rc2 == 1 and "line endings" in e1 and "line endings" in e2, (rc1, rc2, e1[-200:], e2[-200:])


@pytest.mark.parametrize("command,bad", [
    ("pbo", ["--s", 4]), ("pbo", ["--threads", 2]), ("pbo", ["--mat", "x.csv"]),
    ("walkforward", ["--coef", "c.csv"]), ("bootstrap", ["--rep", 3]), ("permtest", ["--seeds", 3])])
def test_unknown_and_misspelled_flags_are_refused_by_both(command, bad, tmp_root):
    """C++ used to ignore any '--name' it did not look up (`pbo --s 4` ran with the default S=16);
    Python's argparse accepted prefix abbreviations (`--mat`). Both now accept only the exact
    flag names and refuse the rest with a non-zero exit (C++: exit 1 and 'unknown flag')."""
    w = tmp_root / f"t_badflag_{command}_{bad[0].strip('-')}"
    _write_four_inputs(w, "\n")
    rc1, rc2, files, e1, e2 = _run_both_raw(_four_commands(w)[command] + bad, w)
    assert rc1 != 0, f"python accepted {bad}"
    assert rc2 == 1 and "unknown flag" in e2, f"C++ rc={rc2}: {e2}"
    assert not files, f"a refused command line wrote {sorted(files)}"


def test_coefs_flag_is_optional_in_both_trainers(tmp_root):
    """The README always said --coefs is optional; Python's argparse used to require it."""
    w = tmp_root / "t_nocoefs"
    _write_four_inputs(w, "\n")
    args = ["walkforward", "--data", w / "data.csv", "--config", w / "config.txt", "--out", "OUT.csv"]
    rc1, rc2, files, e1, e2 = _run_both_raw(args, w)
    assert rc1 == rc2 == 0, (e1, e2)
    assert sorted(files) == ["cpp_out.csv", "py_out.csv"], sorted(files)       # no coefs files appeared
    assert compare_tables(w / "py_out.csv", w / "cpp_out.csv", {"row_id": None, "decision_ts": None, "status": None,
                                                              "n_train": 0.0, "n_features_used": 0.0,
                                                              "lambda_used": 0.0, "pred": 1e-9, "prob": 1e-9},
                          "preds") == []


def test_spaces_around_cells_give_identical_preds_files(tmp_root):
    """'a, 2020-01-01 , 2020-01-02' : C++ trims the row_id/date cells before echoing them, Python
    used to copy the leading space into preds.csv. Whitespace-only lines are skipped by both."""
    w = tmp_root / "t_spaces"
    w.mkdir(parents=True, exist_ok=True)
    rows = ["row_id,decision_ts,target_end,y,f0"] + [
        f" r{i} , 2020-0{i + 1}-01 , 2020-0{i + 1}-01 , {0.1 * i!r}, {float(i * i)!r}" for i in range(8)]
    rows.insert(3, "   ")                                # a whitespace-only line in the middle
    (w / "d.csv").write_text("\n".join(rows) + "\n")
    (w / "c.txt").write_text("model=ridge\nmin_train=3\nn_threads=1\n")
    rc1, rc2, files, e1, e2 = _run_both_raw(["walkforward", "--data", w / "d.csv", "--config", w / "c.txt",
                                             "--out", "OUT.csv"], w)
    assert rc1 == rc2 == 0, (e1, e2)
    py_rows, cpp_rows = read_csv(w / "py_out.csv"), read_csv(w / "cpp_out.csv")
    assert [r[:2] for r in py_rows] == [r[:2] for r in cpp_rows]
    assert [r[0] for r in py_rows[1:]] == [f"r{i}" for i in range(8)]
    assert [r[1] for r in py_rows[1:]] == [f"2020-0{i + 1}-01" for i in range(8)]


# =============================================================================================
# 10. ROUND 4: Hessian-order attribution, bit-exactness, edge-config / edge-argument fuzz,
#     file-reader parity, thread-count invariance
# =============================================================================================
N_R4 = int(os.environ.get("ML_FUZZ_R4", "120"))
R4_SEED0 = int(os.environ.get("ML_FUZZ_R4_SEED0", "110000"))
N_R4_STATS = int(os.environ.get("ML_FUZZ_R4_STATS", "150"))
R4_STATS_SEED0 = int(os.environ.get("ML_FUZZ_R4_STATS_SEED0", "130000"))

# --- 10a. Is the remaining "libm noise" in logit really libm? -------------------------------
# Python (trainer_py.fit_logit) builds the Hessian's UPPER triangle, sum_i (w_i*x_ia)*x_ib with
# a <= b, and COPIES it into the lower triangle. C++ (models.cpp fit_logit) fills every entry
# itself: H[k][l] += (w*x_k)*x_l, so its lower triangle (k > l) is (w*x_k)*x_l, i.e. the same
# three numbers multiplied in the OTHER order. Floating-point multiplication is not associative,
# so the two Hessians differ in the last bit -- and Cholesky only READS the lower triangle.
# ML_SPEC.md never says which order to use, but the difference is deterministic (no libm
# involved), so it must not hide behind the "libm noise" excuse. To tell the two causes apart
# we re-run Python with a copy of fit_logit that fills the Hessian exactly like C++: if THAT copy
# matches C++ within the spec's 1e-9, the difference was the Hessian order, not libm.
_PY_HESSIAN_BLOCK = """        for a in range(p):
            for b in range(a, p):
                s = 0.0
                for i in range(n):
                    s += w[i] * cols[a][i] * cols[b][i]
                v = div_or_nan(s, n)
                if a == b:
                    v += lam
                H[a + 1, b + 1] = v
                H[b + 1, a + 1] = v
"""
_CPP_STYLE_HESSIAN_BLOCK = """        for a in range(p):
            for b in range(p):
                s = 0.0
                for i in range(n):
                    s += w[i] * cols[a][i] * cols[b][i]
                v = div_or_nan(s, n)
                if a == b:
                    v += lam
                H[a + 1, b + 1] = v
"""


def _cpp_hessian_fit_logit():
    """A copy of trainer_py.fit_logit whose Hessian is filled entry by entry like C++'s.
    Returns None once trainer_py no longer contains the copy-the-upper-triangle block
    (i.e. after a fix changed it) -- then there is nothing left to attribute."""
    from src.ml import trainer_py
    code = inspect.getsource(trainer_py.fit_logit)
    if _PY_HESSIAN_BLOCK not in code:
        return None
    namespace = dict(trainer_py.__dict__)
    exec(code.replace(_PY_HESSIAN_BLOCK, _CPP_STYLE_HESSIAN_BLOCK), namespace)
    return namespace["fit_logit"]


def _linear_tols(case):
    ys = [abs(r["y"]) for r in case["rows"] if not math.isnan(r["y"])]
    tol = LINEAR_TOL * max([1.0] + ys)
    tols = {"row_id": None, "decision_ts": None, "status": None, "n_train": 0.0,
            "n_features_used": 0.0, "lambda_used": 0.0, "pred": tol, "prob": LINEAR_TOL}
    ctol = {c: tol for c in ["b0"] + case["features"]}
    ctol["row_id"] = None
    return tols, ctol


def attribute_logit_hessian(case: dict, folder: Path, mism: list) -> list:
    """For a logit case with ANY difference (excused as libm noise or not): re-run Python with
    the C++-ordered Hessian. If that copy matches C++ within 1e-9, the whole difference was the
    Hessian order: every excuse is withdrawn and every difference gets a 'cause' (= a real
    failure). Otherwise the differences are left exactly as they were."""
    if case["cfg"]["model"] != "logit" or not mism or any(m.get("file") == "exit" for m in mism):
        return mism
    fit = _cpp_hessian_fit_logit()
    if fit is None:
        return mism
    with _python_logit_patched(fit):
        rc, _ = _run_py_here(["walkforward", "--data", folder / "data.csv", "--config", folder / "config_py.txt",
                              "--out", folder / "pyH_preds.csv", "--coefs", folder / "pyH_coefs.csv"])
    if rc != 0:
        return mism
    tols, ctol = _linear_tols(case)
    if (compare_tables(folder / "pyH_preds.csv", folder / "cpp_preds.csv", tols, "preds")
            + compare_tables(folder / "pyH_coefs.csv", folder / "cpp_coefs.csv", ctol, "coefs")):
        return mism                                   # still differs -> the libm excuse stands
    out = []
    for m in mism:
        m = dict(m)
        m.pop("libm_noise", None)
        m["cause"] = "logit Hessian lower triangle: C++ (w*x_k)*x_l vs Python mirrored (w*x_l)*x_k"
        out.append(m)
    return out


# The same kind of check for ridge / enet PREDICTIONS: C++ predict_linear computes
# s = ybar; s += b_k*x_k (k = 0..p-1), Python ybar + (sum_k x_k*b_k). A difference that vanishes
# when Python adds ybar FIRST is that summation-order deviation: 1 ulp of the prediction itself.
# It only exceeds the harness's 1e-9*max|y| tolerance when a prediction is far larger than y
# (e.g. lambda <= 0 with nearly collinear columns), so it is reported, not failed (see 10b).
def _ybar_first(ybar, x, b):
    s = ybar
    for xi, bi in zip(x, b):
        s += float(bi) * float(xi)
    return s


def attribute_linear_pred_order(case: dict, folder: Path, mism: list) -> list:
    if case["cfg"]["model"] not in ("ridge", "enet") or not mism or any(m.get("col") != "pred" for m in mism):
        return mism
    from src.ml import trainer_py
    code = inspect.getsource(trainer_py._process_row)
    if "pred = ybar + seq_dot(xtest, b)" not in code:
        return mism
    namespace = dict(trainer_py.__dict__, _ybar_first=_ybar_first)
    exec(code.replace("pred = ybar + seq_dot(xtest, b)", "pred = _ybar_first(ybar, xtest, b)"), namespace)
    original = trainer_py._process_row
    trainer_py._process_row = namespace["_process_row"]
    try:
        rc, _ = _run_py_here(["walkforward", "--data", folder / "data.csv", "--config", folder / "config_py.txt",
                              "--out", folder / "pyY_preds.csv"])
    finally:
        trainer_py._process_row = original
    if rc != 0 or _exact_mismatches(folder / "pyY_preds.csv", folder / "cpp_preds.csv"):
        return mism
    return [dict(m, pred_order="C++ adds ybar first (1 ulp of the prediction)") for m in mism]


def excuse_ill_conditioned_r4(case: dict, mism: list) -> list:
    """Round-3's lambda~0 excuse (coefficients of an unidentifiable direction may differ, every
    prediction must agree), but judged by the lambda each row ACTUALLY used -- so it also covers
    inner_cv with a grid of only zeros. Never excuses a difference that has a 'cause'.
    ROUND 5: switched off (EXCUSE_ILL_CONDITIONED), for the reason given in excuse_ill_conditioned."""
    if not EXCUSE_ILL_CONDITIONED or case["cfg"]["model"] != "logit" or any("cause" in m for m in mism):
        return mism
    left = [m for m in mism if "libm_noise" not in m]
    if not left or any(m.get("file") != "coefs" for m in left):
        return mism
    rows = {m["row"] for m in left}
    lam_used = {i: r[5] for i, r in enumerate(read_csv(case["_folder"] / "py_preds.csv")[1:])}
    if any(float(lam_used[i]) > 1e-8 for i in rows):
        return mism
    return [dict(m, ill_conditioned=True, libm_noise=m.get("libm_noise", True)) for m in mism]


def gross_r4(mism):
    return [m for m in gross(mism) if "pred_order" not in m]


def run_wf_case_r4(case: dict, folder: Path):
    """run_wf_case + every attribution: round-3 line search, round-4 Hessian order and pred order."""
    return _attribute_all(case, folder, run_wf_case(case, folder))


def _attribute_all(case: dict, folder: Path, mism: list) -> list:
    mism = attribute_logit(case, folder, mism)
    mism = attribute_logit_hessian(case, folder, mism)
    mism = attribute_linear_pred_order(case, folder, mism)
    return excuse_ill_conditioned_r4(dict(case, _folder=folder), mism)


def test_fuzz_logit_hessian_attribution(tmp_root):
    """Re-check every logit case of the MAIN fuzz (same seeds as test_fuzz_walkforward): how
    many of the >1e-9 differences it excuses as libm noise disappear completely once Python
    fills its Hessian in C++'s order? Each such case is a deterministic disagreement beyond the
    spec's 1e-9 tolerance that ML_SPEC.md section 10 wrongly calls 'genuine libm noise'.
    (Round 5: the C++ order was replaced by Python's and the libm noise is gone too, so no
    difference is left to attribute; the test now guards against the OLD C++ order returning.)"""
    seeds = [s for s in range(WF_SEED0, WF_SEED0 + N_WF)
             if str(np.random.default_rng(s).choice(["ridge", "enet", "logit", "gbm"])) == "logit"]
    cases = {s: gen_wf_case(s) for s in seeds}

    def one(s):
        return s, _try(run_wf_case, cases[s], tmp_root / f"hess_{s}")

    with ThreadPoolExecutor(WORKERS) as ex:
        results = dict(ex.map(one, seeds))
    # the attribution re-runs Python in THIS process with a patched fit_logit -> one at a time
    results = {s: attribute_logit_hessian(cases[s], tmp_root / f"hess_{s}", m) for s, m in results.items()}
    by_hessian = sorted(s for s, m in results.items() if any("cause" in x for x in m))
    still_libm = sorted(s for s, m in results.items() if any("libm_noise" in x for x in m))
    lines = [f"main-fuzz logit cases: {len(seeds)}; excused as libm noise but really the Hessian "
             f"product order: {len(by_hessian)} {by_hessian}; still libm noise: {len(still_libm)} {still_libm[:15]}"]
    if by_hessian:
        s0 = min(by_hessian, key=lambda s: len(cases[s]["rows"]) * len(cases[s]["features"]))
        small = shrink_wf(cases[s0], tmp_root / f"hshrink_{s0}", max_tries=40, run_fn=run_wf_case_r4)
        folder, mism = save_fixture(f"logit_hessian_order_seed{s0}", small, run_wf_case_r4,
                                    "logit: C++ fills the Hessian's lower triangle as (w*x_k)*x_l, Python copies "
                                    "its upper triangle (w*x_l)*x_k; Cholesky reads the lower triangle, so the "
                                    f"two solve different matrices (last-bit). Same-kind main-fuzz seeds: {by_hessian}")
        info = json.loads((folder / "info.json").read_text())
        info["strict_tol"] = True                     # the replay must not excuse it as libm noise
        (folder / "info.json").write_text(json.dumps(info, indent=1, default=str))
        lines.append(f"  shrunk -> {folder.name} ({len(small['rows'])} rows, {len(small['features'])} feats): {mism[:2]}")
    print("\n".join(lines))
    assert not by_hessian, "\n".join(lines)


# --- 10b. Models with no libm call must be BIT-exact ----------------------------------------
# ridge and enet use only + - * / and sqrt (correctly rounded in both languages), so if both
# trainers follow ML_SPEC.md literally their numbers are identical to the last bit -- the 1e-9
# tolerance only exists for logit's exp/log1p. Coefficients ARE bit-exact. Predictions were not in
# rounds 1-4: C++ predict_linear started its running sum at ybar (s = ybar; s += b_k*x_k) while Python
# computes ybar + (sum_k x_k*b_k), the "add ybar once at the end" reading ML_SPEC.md section 7 chose for
# gbm. Round 5 made C++ follow Python (ML_SPEC.md section 3, "Prediction order"), so they are bit-exact now.
def _exact_mismatches(py_path, cpp_path):
    a, b = read_csv(py_path), read_csv(cpp_path)
    out = []
    for i, (ra, rb) in enumerate(zip(a[1:], b[1:])):
        for col, x, y in zip(a[0], ra, rb):
            if x == y:
                continue
            try:
                fx, fy = float(x), float(y)
            except ValueError:
                out.append((i, col, x, y))
                continue
            if not (fx == fy or (math.isnan(fx) and math.isnan(fy))):
                out.append((i, col, x, y))
    return out


def _linear_exact_results(tmp_root, n_cases=24):
    seeds = [s for s in range(WF_SEED0, WF_SEED0 + 4 * n_cases)
             if str(np.random.default_rng(s).choice(["ridge", "enet", "logit", "gbm"])) in ("ridge", "enet")][:n_cases]
    cases = {s: gen_wf_case(s) for s in seeds}

    def one(s):
        f = tmp_root / f"exact_{s}"
        mism = _try(run_wf_case, cases[s], f)
        if mism:
            return s, mism, [], []
        return s, [], _exact_mismatches(f / "py_preds.csv", f / "cpp_preds.csv"), \
            _exact_mismatches(f / "py_coefs.csv", f / "cpp_coefs.csv")

    with ThreadPoolExecutor(WORKERS) as ex:
        return list(ex.map(one, seeds))


def test_ridge_enet_coefficients_are_bit_exact(tmp_root):
    res = _linear_exact_results(tmp_root)
    bad = [(s, m[:2], c[:2]) for s, m, p, c in res if m or c or any(x[1] != "pred" for x in p)]
    assert not bad, f"ridge/enet coefficients, lambda_used, n_train or status not bit-exact: {bad[:4]}"


def test_ridge_enet_predictions_are_bit_exact(tmp_root):
    # (Was xfail(strict=False) in rounds 1-4: C++ predict_linear started the running sum at ybar while
    # Python and ML_SPEC.md add ybar after the dot product. Fixed in round 5, ML_SPEC.md section 11.)
    res = _linear_exact_results(tmp_root)
    bad = [(s, p[:2]) for s, m, p, c in res if p]
    assert not bad, f"{len(bad)}/{len(res)} ridge/enet cases have last-bit pred differences: {bad[:3]}"


# --- 10c. Edge-config fuzz -----------------------------------------------------------------
# Legal-but-odd settings that the main fuzz never uses. Neither program treats any of them as
# an error (both exit 0), so both must write the same numbers.
_R4_EDITS = {
    "lambda": [0.0, -1e-3, -0.5, 1e300, math.inf],
    "alpha": [-0.5, 1.5, 0.0, 1.0],
    "min_train": [0, -3, "n+1"],
    "embargo_days": [-400, -30, -1, 400],
    "inner_folds": [-1, 0, 1, 30],
    "lambda_grid": [[0.0], [0.0, 1.0], [-0.1, 1.0], [5.0], [1e-300, 1e300], [1.0, 1.0, 1.0]],
    "max_iter": [0, 1, 2],
    "tol": [-1.0, 0.0, 1.0, 1e300],
    "gbm_n_trees": [0, 1],
    "gbm_max_depth": [0, 4, 6, -1],
    "gbm_min_leaf": ["n/2", "n", 1000],
    "gbm_lr": [0.0, -0.3, 1.0, 3.0],
}
_R4_KEYS = {
    "ridge": ["lambda", "min_train", "embargo_days", "inner_folds", "lambda_grid"],
    "enet": ["lambda", "alpha", "min_train", "embargo_days", "inner_folds", "lambda_grid", "max_iter", "tol"],
    # logit: no negative lambda (a concave "penalty" just lets b run off to infinity, where the
    # libm differences are amplified without limit -- not a meaningful equivalence check)
    "logit": ["lambda+", "min_train", "embargo_days", "inner_folds", "lambda_grid+", "max_iter", "tol"],
    "gbm": ["min_train", "embargo_days", "gbm_n_trees", "gbm_max_depth", "gbm_min_leaf", "gbm_lr"],
}
R4_BUDGET = 6e6


def _r4_cost(cfg, rows, p):
    """Rough Python cost of a whole walk-forward with this (possibly odd) config."""
    c = dict(cfg)
    if c["model"] == "gbm":
        d = c["gbm_max_depth"]
        c["gbm_max_depth"] = 8 if d < 0 else min(d, 8)
    c["inner_folds"] = max(1, c["inner_folds"])
    if float(c["tol"]) <= 0:
        c["max_iter"] = 3 * max(1, c["max_iter"])
    sizes = _train_sizes(rows, c["embargo_days"])
    return sum(_cost_per_fit(c, s, p) for s in sizes if s >= c["min_train"])


def gen_r4_case(seed: int) -> dict:
    """A normal fuzz case with 1-3 config settings replaced by odd values (and some data quirks)."""
    rng = np.random.default_rng(seed + 9_000_000)
    model = ["ridge", "enet", "logit", "gbm"][seed % 4]
    case = gen_wf_case(seed, budget={"logit": 1e6, "enet": 2e6, "ridge": 4e6, "gbm": 3e6}[model], force_model=model)
    cfg, rows = case["cfg"], case["rows"]
    n = len(rows)
    edits = {}
    keys = _R4_KEYS[model]
    for key in rng.choice(keys, size=int(rng.integers(1, 4)), replace=False):
        key = str(key)
        base = key.rstrip("+")
        options = _R4_EDITS[base]
        if key.endswith("+"):                     # logit: non-negative choices only
            options = [o for o in options if (min(o) if isinstance(o, list) else o) >= 0]
        v = options[int(rng.integers(0, len(options)))]
        if isinstance(v, str):
            v = {"n+1": n + 1, "n/2": max(1, n // 2), "n": n}[v]
        cfg[base] = v
        edits[base] = v
    if "lambda_grid" in edits or "inner_folds" in edits:
        cfg["inner_cv"] = 1
    if model == "enet" and float(cfg["tol"]) <= 0:
        cfg["max_iter"] = min(cfg["max_iter"], 60)    # tol <= 0 = every fit runs all its sweeps
    # ---- data quirks ----
    quirks = []
    p = len(case["features"])
    if rng.random() < 0.25:                           # target_end BEFORE decision_ts (bad data, legal)
        quirks.append("neg_horizon")
        for r in rows:
            if rng.random() < 0.3:
                r["te"] = r["dec"] - dt.timedelta(days=int(rng.integers(1, 40)))
    if p and rng.random() < 0.25:                     # magnitudes whose squares overflow / underflow
        k = int(rng.integers(0, p))
        f = float(rng.choice([1e160, 1e-160, 1e-310]))
        quirks.append(f"scale_f{k}_x{f:g}")
        for r in rows:
            r["x"][k] = r["x"][k] * f
    if p and rng.random() < 0.2:                      # rows with every feature missing
        quirks.append("nan_rows")
        for r in rows:
            if rng.random() < 0.15:
                r["x"] = [math.nan] * p
    if p and rng.random() < 0.15:                     # negative zeros
        quirks.append("neg_zero")
        for r in rows:
            r["x"] = [-0.0 if (v == 0.0 or rng.random() < 0.1) else v for v in r["x"]]
    if model == "logit" and rng.random() < 0.2:       # one-class labels (all y <= 0, or all y > 0)
        quirks.append("one_class")
        sign = float(rng.choice([-1.0, 1.0]))
        for r in rows:
            if not math.isnan(r["y"]):
                r["y"] = sign * abs(r["y"]) if r["y"] != 0 else (0.0 if sign < 0 else 1.0)
    # ---- keep the Python side affordable: drop rows from the END until cheap enough ----
    while len(rows) > 12 and _r4_cost(cfg, rows, p) > R4_BUDGET:
        rows = rows[:int(len(rows) * 0.8)]
    case["rows"] = rows
    case["r4"] = {"edits": edits, "quirks": quirks}
    return case


def test_fuzz_walkforward_r4_edge_configs(tmp_root):
    seeds = list(range(R4_SEED0, R4_SEED0 + N_R4))
    cases = {s: gen_r4_case(s) for s in seeds}

    def one(s):
        return s, _try(run_wf_case, cases[s], tmp_root / f"r4_{s}")

    with ThreadPoolExecutor(WORKERS) as ex:
        results = dict(ex.map(one, seeds))
    # the attributions re-run Python in THIS process (patched functions) -> one case at a time
    results = {s: _attribute_all(cases[s], tmp_root / f"r4_{s}", m) for s, m in results.items()}
    failing = {s: gross_r4(m) for s, m in results.items() if gross_r4(m)}
    noisy = sorted(s for s, m in results.items() if any("libm_noise" in x for x in m))
    pred_order = sorted(s for s, m in results.items() if any("pred_order" in x for x in m))
    groups = {}
    for s, m in failing.items():
        if any("cause" in x for x in m):
            label = "logit_hessian_order" if "Hessian" in next(x["cause"] for x in m if "cause" in x) else "logit_line_search"
        else:
            label = (cases[s]["cfg"]["model"] + "_" + "-".join(sorted(cases[s]["r4"]["edits"])) + "__"
                     + "-".join(sorted({str(x.get("col", x.get("file"))) for x in m}))[:30])
        groups.setdefault(label, []).append(s)
    lines = [f"r4 edge configs: {len(seeds)} cases, logit libm-noise (excused): {len(noisy)} {noisy[:12]}",
             f"ridge/enet preds off by C++'s ybar-first sum only (reported, not failed): {pred_order}",
             f"{len(failing)}/{len(seeds)} cases disagree; {len(groups)} kinds:"]
    for label, ss in sorted(groups.items()):
        s0 = min(ss, key=lambda s: len(cases[s]["rows"]) * max(1, len(cases[s]["features"])))
        small = shrink_wf(cases[s0], tmp_root / f"r4shrink_{s0}", max_tries=40, run_fn=run_wf_case_r4)
        folder, mism = save_fixture(f"r4_{label[:50]}_seed{s0}", small, run_wf_case_r4,
                                    f"round-4 edge-config fuzz seed {s0} ({cases[s0]['r4']}); same-kind seeds: {ss[:20]}")
        if label.startswith("logit_"):                # attributed logit defect: no libm excuse on replay
            info = json.loads((folder / "info.json").read_text())
            info["strict_tol"] = True
            (folder / "info.json").write_text(json.dumps(info, indent=1, default=str))
        lines.append(f"  [{label}] seeds={ss[:12]} -> {folder.name} ({len(small['rows'])} rows, "
                     f"{len(small['features'])} feats, {cases[s0]['r4']}) first: {mism[:2]}")
    print("\n".join(lines))
    assert not failing, "\n".join(lines)


# --- 10d. Edge-argument fuzz for bootstrap / pbo / permtest -----------------------------------
# Odd but type-correct command lines: block 0 / -1 / > n, reps 0, a 1-value series, S odd / 0 /
# negative, fewer matrix rows than S, one strategy, x and y of different lengths, a constant x,
# no usable (x, y) pair, seeds at the edges of the 64-bit range. ML_SPEC.md does not say what
# each of these should do, so the rule is only: BOTH programs refuse (non-zero exit), or BOTH
# succeed and write exactly the same numbers.
def gen_r4_stats_case(seed: int) -> dict:
    rng = np.random.default_rng(seed + 11_000_000)
    kind = ["bootstrap", "pbo", "permtest"][seed % 3]
    seed_choices = [0, 1, -1, -(2 ** 63), 2 ** 63, 2 ** 64 - 1, int(rng.integers(0, 2 ** 62))]
    rseed = seed_choices[int(rng.integers(0, len(seed_choices)))]
    if kind == "bootstrap":
        n = int(rng.choice([1, 2, 3, 5, int(rng.integers(1, 40))]))
        r = rng.normal(0.0005, 0.01, n)
        if rng.random() < 0.15:
            r[:] = 0.002                               # constant series: every sd is 0
        block = int(rng.choice([0, -1, 1, n, n + 1, int(rng.integers(1, n + 1))]))
        reps = int(rng.choice([0, 1, 2, int(rng.integers(1, 60))]))
        return {"kind": kind, "seed": seed, "series": r.tolist(), "block": block, "reps": reps, "rseed": rseed}
    if kind == "pbo":
        S = int(rng.choice([0, 2, 3, 4, 5, 6, -2]))
        N = int(rng.choice([1, 2, int(rng.integers(1, 6))]))
        T = max(0, int(rng.choice([0, 1, S - 1, S, S + 1, 2 * S + 3, 3 * abs(S)])))
        M = rng.normal(0.0005, 0.01, (T, N))
        if T and rng.random() < 0.2:
            M[:, 0] = 0.001                            # constant strategy: Sharpe -inf
        if T and N > 1 and rng.random() < 0.2:
            M[:, 1] = M[:, 0]                          # identical strategies: argmax tie
        return {"kind": kind, "seed": seed, "matrix": M.tolist(), "N": N, "S": S}
    n = int(rng.choice([1, 2, 3, 6, int(rng.integers(2, 40))]))
    ny = max(0, n + int(rng.choice([0, 0, 0, -1, 1])))
    x, yv = rng.normal(0, 1, n), rng.normal(0, 1, ny)
    u = rng.random()
    if u < 0.12:
        x[:] = 0.5                                     # constant x: r_obs = 0/0
    elif u < 0.2:
        x[:] = math.nan                                # no usable pair at all
    elif u < 0.3 and ny:
        yv = np.round(yv)
    reps = int(rng.choice([0, 1, 2, 30]))
    return {"kind": kind, "seed": seed, "x": x.tolist(), "y": yv.tolist(), "reps": reps, "rseed": rseed}


def run_stats_case_r4(case: dict, folder: Path):
    """Like run_stats_case, but 'both programs refused' counts as agreement, the pbo matrix
    may have zero rows, and every number must match EXACTLY."""
    folder.mkdir(parents=True, exist_ok=True)
    for f in folder.glob("*_out*.csv"):
        f.unlink()
    kind = case["kind"]
    if kind == "bootstrap":
        _write_series(case["series"], folder / "series.csv", "r")
        args = ["bootstrap", "--series", folder / "series.csv", "--block", case["block"],
                "--reps", case["reps"], "--seed", case["rseed"]]
    elif kind == "pbo":
        lines = [",".join("s%d" % k for k in range(case["N"]))] + [",".join(_fmt(v) for v in r) for r in case["matrix"]]
        (folder / "matrix.csv").write_text("\n".join(lines) + "\n")
        args = ["pbo", "--matrix", folder / "matrix.csv", "--S", case["S"]]
    else:
        _write_series(case["x"], folder / "x.csv", "x")
        _write_series(case["y"], folder / "y.csv", "y")
        args = ["permtest", "--x", folder / "x.csv", "--y", folder / "y.csv",
                "--reps", case["reps"], "--seed", case["rseed"]]
    rc1, e1 = run_py(args + ["--out", folder / "py_out.csv"])
    rc2, e2 = run_cpp(args + ["--out", folder / "cpp_out.csv"])
    if rc1 != 0 and rc2 != 0:
        return []                                      # both refused: that is agreement
    if rc1 != 0 or rc2 != 0:
        return [{"file": "exit", "py_rc": rc1, "cpp_rc": rc2, "py_err": e1[-300:], "cpp_err": e2[-300:]}]
    exact = {}                                         # empty dict -> every column exact (tol 0.0)
    return (compare_tables(folder / "py_out.csv", folder / "cpp_out.csv", exact, "out")
            + compare_tables(folder / "py_out_summary.csv", folder / "cpp_out_summary.csv", exact, "summary"))


def _r4_stats_label(case):
    if case["kind"] == "bootstrap":
        n = len(case["series"])
        b = case["block"]
        return f"bootstrap_n{min(n, 4)}_block{'0' if b == 0 else 'neg' if b < 0 else 'gt_n' if b > n else 'ok'}_reps{min(case['reps'], 2)}"
    if case["kind"] == "pbo":
        S, T = case["S"], len(case["matrix"])
        return f"pbo_S{S}_{'T0' if T == 0 else 'T_lt_S' if T < abs(S) else 'T_ok'}_N{min(case['N'], 2)}"
    nx, ny = len(case["x"]), len(case["y"])
    good = sum(1 for a, b in zip(case["x"], case["y"]) if not (math.isnan(a) or math.isnan(b)))
    const = len({a for a in case["x"] if not math.isnan(a)}) <= 1
    return f"permtest_{'len_mismatch' if nx != ny else 'same_len'}_pairs{min(good, 3)}_{'constx' if const else 'x'}_reps{min(case['reps'], 2)}"


def _known_permtest_divergence(case, mism):
    """The two permtest inputs on which the programs are KNOWN to differ only in exit code (both
    have their own xfail test): --reps 0 (C++ refuses 'reps must be at least 1', Python writes an
    empty table and p = 1/1), and fewer than 2 usable (x, y) pairs (C++ refuses, Python writes NaN;
    round-2 test_permtest_fewer_than_two_pairs). Python also never checks that --x and --y have the
    same length; numpy refuses a mismatch by itself EXCEPT a 1-row vs 0-row pair, which therefore
    lands in the 'fewer than 2 pairs' group."""
    if case["kind"] != "permtest" or len(mism) != 1 or mism[0].get("file") != "exit" or mism[0]["py_rc"] != 0:
        return False
    good = sum(1 for a, b in zip(case["x"], case["y"]) if not (math.isnan(a) or math.isnan(b)))
    return case["reps"] < 1 or good < 2


@pytest.mark.xfail(strict=False, reason="permtest --reps 0: C++ refuses ('--reps must be at least 1'); Python "
                   "writes an empty r_perm table and p_value = (1+0)/(0+1) = 1. Exit-code divergence (non-blocking)")
def test_permtest_zero_reps_parity(tmp_root):
    case = {"kind": "permtest", "x": [0.1, 0.5, -0.3, 0.9], "y": [0.2, -0.1, 0.7, 0.3], "reps": 0, "rseed": 1}
    assert not run_stats_case_r4(case, tmp_root / "t_perm_reps0")


def test_fuzz_stats_r4_edge_args(tmp_root):
    seeds = list(range(R4_STATS_SEED0, R4_STATS_SEED0 + N_R4_STATS))
    cases = {s: gen_r4_stats_case(s) for s in seeds}

    def one(s):
        return s, _try(run_stats_case_r4, cases[s], tmp_root / f"r4s_{s}")

    with ThreadPoolExecutor(WORKERS) as ex:
        results = dict(ex.map(one, seeds))
    known = {s for s, m in results.items() if m and _known_permtest_divergence(cases[s], m)}
    failing = {s: m for s, m in results.items() if m and s not in known}
    groups = {}
    for s, m in failing.items():
        groups.setdefault(_r4_stats_label(cases[s]) + "__" + m[0].get("file", "?"), []).append(s)
    lines = [f"r4 stats edge args: known, documented permtest exit-code divergences (reps < 1 or < 2 "
             f"usable pairs; see the xfail tests): {len(known)} cases",
             f"{len(failing)}/{len(seeds)} disagree otherwise; {len(groups)} kinds:"]
    for label, ss in sorted(groups.items()):
        s0 = min(ss, key=lambda s: len(json.dumps(cases[s])))
        folder = FIXTURES / f"ml_fail_r4_stats_{label[:60]}"
        if folder.exists():
            shutil.rmtree(folder)
        mism = run_stats_case_r4(cases[s0], folder)
        (folder / "info.json").write_text(json.dumps(
            {"note": f"round-4 stats edge-argument fuzz seed {s0}; same-kind seeds {ss[:20]}",
             "mismatches_first_10": mism[:10], "case": cases[s0]}, indent=1, default=str))
        lines.append(f"  [{label}] {len(ss)} cases e.g. {ss[:8]} -> {folder.name}: {str(mism[:1])[:400]}")
    print("\n".join(lines))
    assert not failing, "\n".join(lines)


# --- 10e. File-reader parity: number spellings, config spellings, CSV quoting -----------------
# The rule (as in sections 7-10 of ML_SPEC.md): the same input file must either be read as the
# same numbers by both programs, or be refused by both. Python's float() and C++'s strtod() agree
# on every ordinary spelling (and both round correctly -- checked separately on 20,000 random
# 17-25-digit decimals), but each also accepts a few spellings the other refuses.
_SPELLINGS = ["1.5", "+1.5", "1.", ".5", "1E+0", "  1.5", "1.5  ", "-0", "1e400", "-1e-400", "nan", "NaN",
              "-nan", "inf", "-Infinity", "INF", "1d0", "--1", "e5", "1e", "1.5f", "0x", "\u0661"]
_SPELLINGS_DIVERGENT = {
    "0x1p3": "C++ strtod reads a C99 hex float (= 8.0); Python float() refuses it",
    "1_0": "Python float() accepts digit-group underscores (= 10.0); C++ strtod stops at '_' and refuses",
    "nan(7)": "C++ strtod accepts the C 'nan(chars)' form; Python float() refuses it",
    "\u00a01.5": "a no-break space (byte 0xA0, e.g. pasted from Excel): Python's str.strip() removes it, "
                 "C++ isspace() does not, so only C++ refuses the cell",
}


def _wf_with_cell(work: Path, cell: str, encoding: str):
    """6-row ridge dataset; feature f0 of training row 2 is spelled `cell`."""
    work.mkdir(parents=True, exist_ok=True)
    vals = ["0.5", "1.25", cell, "2.0", "-0.75", "3.5"]
    lines = ["row_id,decision_ts,target_end,y,f0,f1"] + [
        f"r{i},2020-0{i + 1}-01,2020-0{i + 1}-01,{0.1 * i - 0.2!r},{vals[i]},{float(i * i % 5)!r}" for i in range(6)]
    (work / "d.csv").write_bytes(("\n".join(lines) + "\n").encode(encoding))
    (work / "c.txt").write_text("model=ridge\nmin_train=3\nlambda=0.1\nn_threads=1\n")
    return ["walkforward", "--data", work / "d.csv", "--config", work / "c.txt", "--out", "OUT.csv",
            "--coefs", "OUT_coefs.csv"]


def _parity_problem(rc1, rc2, files, e1, e2):
    """None if both refused or both wrote the same numbers; otherwise a short description."""
    if rc1 != 0 and rc2 != 0:
        return None
    if rc1 != 0 or rc2 != 0:
        return f"only one refused: python rc={rc1} ({e1.strip()[-120:]!r}), C++ rc={rc2} ({e2.strip()[-120:]!r})"
    for name in ("out.csv", "out_coefs.csv"):
        a, b = files.get("py_" + name), files.get("cpp_" + name)
        if (a is None) != (b is None):
            return f"{name} written by only one program"
        if a is not None:
            ra = [[c for c in line.split(",")] for line in a.splitlines()]
            rb = [[c for c in line.split(",")] for line in b.splitlines()]
            if len(ra) != len(rb) or ra[0] != rb[0]:
                return f"{name}: shapes differ"
            for x, y in zip(ra[1:], rb[1:]):
                for u, v in zip(x, y):
                    try:
                        if not same(float(u), float(v), 1e-12 * max(1.0, abs(float(u)))):
                            return f"{name}: {u} vs {v}"
                    except ValueError:
                        if u != v:
                            return f"{name}: text {u!r} vs {v!r}"
    return None


def _spelling_params():
    out = [pytest.param(s, id=repr(s)) for s in _SPELLINGS]
    for s, why in _SPELLINGS_DIVERGENT.items():
        out.append(pytest.param(s, id=repr(s), marks=pytest.mark.xfail(strict=False, reason=why)))
    return out


@pytest.mark.parametrize("cell", _spelling_params())
def test_number_spelling_parity(cell, tmp_root):
    work = tmp_root / f"t_spell_{abs(hash(cell)) % 10 ** 8}"
    enc = "cp1252" if cell.startswith("\u00a0") else "utf-8"
    rc1, rc2, files, e1, e2 = _run_both_raw(_wf_with_cell(work, cell, enc), work)
    problem = _parity_problem(rc1, rc2, files, e1, e2)
    assert problem is None, f"feature cell {cell!r}: {problem}"


_CONFIG_SPELLINGS = {
    "plain": ("model=ridge\nmin_train=3\nlambda=0.1\n", None),
    "spaces": ("  model = ridge \nmin_train =  3\n lambda=0.1\n", None),
    "comment_and_blank": ("# a comment\n\nmodel=ridge\nmin_train=3\nlambda=0.1\n", None),
    "unknown_key": ("model=ridge\nmin_train=3\nlambda=0.1\nlamda=99\n", None),
    "duplicate_key_last_wins": ("model=ridge\nmin_train=3\nlambda=5\nlambda=0.1\n", None),
    "plus_and_leading_zero": ("model=ridge\nmin_train=+03\nlambda=+0.1\n", None),
    "grid_trailing_comma": ("model=ridge\nmin_train=3\ninner_cv=1\ninner_folds=2\nlambda_grid=0.1,1,\n", None),
    "float_int": ("model=ridge\nmin_train=3.0\n", None),
    "model_upper": ("model=RIDGE\nmin_train=3\n", None),
    "inner_cv_true": ("model=ridge\nmin_train=3\ninner_cv=true\n", None),
    "hex_lambda": ("model=ridge\nmin_train=3\nlambda=0x1p-1\n", "C++ strtod reads 0x1p-1 = 0.5; Python float() refuses"),
    "underscore_int": ("model=ridge\nmin_train=0_3\n", "Python int() accepts '0_3' = 3; C++ strtoll refuses"),
    "inner_cv_2": ("model=ridge\nmin_train=3\ninner_cv=2\n", "C++ requires inner_cv to be 0 or 1; Python "
                   "accepts any integer (2 = on)"),
    "no_model_key": ("min_train=3\nlambda=0.1\n", "C++ requires a 'model' line; Python silently defaults to ridge"),
    "line_without_equals": ("model=ridge\nmin_train=3\nlambda 0.1\n", "C++ refuses a line with no '='; Python "
                            "silently skips it (here: the intended lambda=0.1 is lost and the default 1.0 used)"),
    "grid_empty_item": ("model=ridge\nmin_train=3\ninner_cv=1\ninner_folds=2\nlambda_grid=0.1,,1\n",
                        "Python drops the empty grid item; C++ refuses it"),
    "bom": ("\ufeffmodel=ridge\nmin_train=3\n", "UTF-8 byte-order mark on line 1 (Notepad 'UTF-8 with BOM'): C++ "
            "then misses the 'model' key and refuses; Python (cp1252) ignores the garbled key and defaults to ridge"),
}


def _config_params():
    out = []
    for name, (text, why) in _CONFIG_SPELLINGS.items():
        marks = [pytest.mark.xfail(strict=False, reason=why)] if why else []
        out.append(pytest.param(name, marks=marks, id=name))
    return out


@pytest.mark.parametrize("name", _config_params())
def test_config_spelling_parity(name, tmp_root):
    text = _CONFIG_SPELLINGS[name][0]
    work = tmp_root / f"t_cfgspell_{name}"
    args = _wf_with_cell(work, "1.0", "utf-8")
    (work / "c.txt").write_bytes((text + "n_threads=1\n").encode("utf-8"))
    rc1, rc2, files, e1, e2 = _run_both_raw(args, work)
    problem = _parity_problem(rc1, rc2, files, e1, e2)
    assert problem is None, f"config {name!r}: {problem}"


@pytest.mark.parametrize("quoting", [
    pytest.param("minimal", id="minimal"),
    pytest.param("all", id="quote_all", marks=pytest.mark.xfail(strict=False, reason=(
        "Python reads the dataset with csv.reader (quotes removed); C++ split_csv_line keeps the quote "
        "characters and refuses the header / dates / numbers"))),
    pytest.param("comma_in_id", id="comma_in_row_id", marks=pytest.mark.xfail(strict=False, reason=(
        "a quoted row_id containing a comma: one cell for Python's csv.reader, two cells (ragged row) for C++"))),
])
def test_quoted_csv_parity(quoting, tmp_root):
    """pandas' DataFrame.to_csv quotes a cell that contains a comma (and quotes EVERY cell with
    quoting=csv.QUOTE_ALL). Both programs must read such a file the same way or both refuse it."""
    work = tmp_root / f"t_quote_{quoting}"
    work.mkdir(parents=True, exist_ok=True)
    rows = [["row_id", "decision_ts", "target_end", "y", "f0"]] + [
        [f"r{i}" if not (quoting == "comma_in_id" and i == 2) else "r,2", f"2020-0{i + 1}-01", f"2020-0{i + 1}-01",
         repr(0.1 * i - 0.2), repr(float(i * i % 5))] for i in range(6)]
    with open(work / "d.csv", "w", newline="") as f:
        csv.writer(f, lineterminator="\n", quoting=csv.QUOTE_ALL if quoting == "all" else csv.QUOTE_MINIMAL).writerows(rows)
    (work / "c.txt").write_text("model=ridge\nmin_train=3\nn_threads=1\n")
    rc1, rc2, files, e1, e2 = _run_both_raw(["walkforward", "--data", work / "d.csv", "--config", work / "c.txt",
                                             "--out", "OUT.csv"], work)
    problem = _parity_problem(rc1, rc2, files, e1, e2)
    assert problem is None, f"quoting={quoting}: {problem}"


@pytest.mark.xfail(strict=False, reason="ML_SPEC.md sec. 8: --seed is 'ANY integer ... reduced to its low 64 "
                   "bits, never rejected'. Python masks 2^64+5 to 5; C++ parse_seed_u64 refuses values whose "
                   "magnitude is >= 2^64 (strtoull ERANGE). Exit-code divergence only (non-blocking).")
@pytest.mark.parametrize("big", [2 ** 64 + 5, -(2 ** 64) - 3])
def test_seed_beyond_64_bits_wraps_in_both(big, tmp_root):
    case = {"kind": "permtest", "x": [0.1, 0.5, -0.3, 0.9, 0.2, -0.7], "y": [0.2, -0.1, 0.7, 0.3, 0.0, 0.4],
            "reps": 15, "rseed": big}
    mism = run_stats_case_r4(case, tmp_root / f"t_bigseed_{big & 0xff}")
    assert not mism, f"seed {big}: {str(mism)[:300]}"
    a = read_csv(tmp_root / f"t_bigseed_{big & 0xff}" / "cpp_out.csv")
    case2 = dict(case, rseed=big & (2 ** 64 - 1))
    run_stats_case_r4(case2, tmp_root / "t_bigseed_wrapped")
    assert a == read_csv(tmp_root / "t_bigseed_wrapped" / "cpp_out.csv"), "seed is not reduced mod 2^64"


# --- 10f. Thread-count invariance (ML_SPEC.md section 0) ------------------------------------
@pytest.mark.parametrize("model", ["ridge", "gbm"])
def test_outputs_identical_for_any_thread_count(model, tmp_root):
    """Each program must write byte-identical files whatever n_threads is (Python: joblib
    processes; C++: OpenMP threads). The fuzz above always runs Python with n_threads=1."""
    seed = 40001 if model == "ridge" else 40003
    case = gen_wf_case(seed, budget=1.5e6, force_model=model)
    if model == "ridge":
        case["cfg"]["inner_cv"] = 1
    work = tmp_root / f"t_threads_{model}"
    write_wf_case(case, work)
    outs = {}
    for prog, threads in (("py", 1), ("py", 3), ("cpp", 1), ("cpp", 4), ("cpp", 0)):
        cfg = (work / "config_py.txt").read_text().replace("n_threads=1", f"n_threads={threads}")
        (work / f"cfg_{prog}{threads}.txt").write_text(cfg)
        args = ["walkforward", "--data", work / "data.csv", "--config", work / f"cfg_{prog}{threads}.txt",
                "--out", work / f"{prog}{threads}_p.csv", "--coefs", work / f"{prog}{threads}_c.csv"]
        rc, err = (run_py if prog == "py" else run_cpp)(args)
        assert rc == 0, err
        coefs = work / f"{prog}{threads}_c.csv"       # C++ writes no coefs file for gbm (Python does)
        outs[(prog, threads)] = ((work / f"{prog}{threads}_p.csv").read_bytes(),
                                 coefs.read_bytes() if coefs.exists() else b"")
    assert outs[("py", 1)] == outs[("py", 3)], "Python output depends on n_threads"
    assert outs[("cpp", 1)] == outs[("cpp", 4)] == outs[("cpp", 0)], "C++ output depends on n_threads"


# --- 10g. Date spellings and degenerate dataset shapes ----------------------------------------
_DATE_SPELLINGS = {
    "iso": ("2020-03-05", None),
    "padded_spaces": ("  2020-03-05 ", None),
    "feb_30_both_accept": ("2020-02-30", None),          # no calendar check in either; same day number
    "year_0002": ("0002-03-05", None),
    "year_9999": ("9999-03-05", None),
    "slashes": ("2020/03/05", None),
    "compact": ("20200305", None),
    "with_time": ("2020-03-05T00:00", None),
    "no_zero_pad": ("2020-3-5", "Python's parse_iso_date_to_days just splits on '-' and int()s the parts, so "
                    "'2020-3-5' is accepted; C++ requires exactly YYYY-MM-DD and refuses"),
    "month_13": ("2020-13-05", "Python accepts month 13 (and day 0 / day 32) and computes a garbage day "
                 "number; C++ range-checks month 1-12 and day 1-31 and refuses"),
}


def _date_params():
    return [pytest.param(k, id=k, marks=[pytest.mark.xfail(strict=False, reason=why)] if why else [])
            for k, (_, why) in _DATE_SPELLINGS.items()]


@pytest.mark.parametrize("name", _date_params())
def test_date_spelling_parity(name, tmp_root):
    """The decision_ts of the LAST row is spelled oddly; both must read it the same or both refuse."""
    spelled = _DATE_SPELLINGS[name][0]
    work = tmp_root / f"t_date_{name}"
    work.mkdir(parents=True, exist_ok=True)
    year = spelled.strip()[:4]
    lines = ["row_id,decision_ts,target_end,y,f0"]
    base = dt.date(int(year) - 1 if year.isdigit() else 2019, 1, 1)     # 5 earlier rows, a year before
    for i in range(5):
        d = (base + dt.timedelta(days=30 * i)).isoformat()
        lines.append(f"r{i},{d},{d},{0.3 * i - 0.5!r},{float(i * i % 4)!r}")
    lines.append(f"r5,{spelled},{spelled},,2.0")
    (work / "d.csv").write_text("\n".join(lines) + "\n")
    (work / "c.txt").write_text("model=ridge\nmin_train=2\nn_threads=1\n")
    rc1, rc2, files, e1, e2 = _run_both_raw(["walkforward", "--data", work / "d.csv", "--config", work / "c.txt",
                                             "--out", "OUT.csv"], work)
    problem = _parity_problem(rc1, rc2, files, e1, e2)
    assert problem is None, f"date {spelled!r}: {problem}"


@pytest.mark.parametrize("model", ["ridge", "enet", "logit", "gbm"])
@pytest.mark.parametrize("shape", ["no_features", "header_only", "one_row", "all_y_missing"])
def test_degenerate_dataset_shapes(shape, model, tmp_root):
    """Zero feature columns, zero data rows, a single row, no realized y at all: both programs
    must write the same file (or both refuse)."""
    work = tmp_root / f"t_shape_{shape}_{model}"
    work.mkdir(parents=True, exist_ok=True)
    feats = shape != "no_features"
    lines = ["row_id,decision_ts,target_end,y" + (",f0,f1" if feats else "")]
    n = {"header_only": 0, "one_row": 1}.get(shape, 8)
    for i in range(n):
        d = f"2020-{i + 1:02d}-01"
        y = "" if shape == "all_y_missing" else repr(0.25 * i - 0.8)
        lines.append(f"r{i},{d},{d},{y}" + (f",{float(i % 3)!r},{0.5 * i * i!r}" if feats else ""))
    (work / "d.csv").write_text("\n".join(lines) + "\n")
    (work / "c.txt").write_text(f"model={model}\nmin_train=2\ngbm_n_trees=3\ngbm_min_leaf=1\nn_threads=1\n")
    args = ["walkforward", "--data", work / "d.csv", "--config", work / "c.txt", "--out", "OUT.csv"]
    if model != "gbm":
        args += ["--coefs", "OUT_coefs.csv"]
    rc1, rc2, files, e1, e2 = _run_both_raw(args, work)
    problem = _parity_problem(rc1, rc2, files, e1, e2)
    assert problem is None, f"{shape}/{model}: {problem}"


def test_logit_hessian_lower_triangle_order(tmp_root):
    """Saved, shrunk main-fuzz case (seed 40111, only the last row is fitted, inner_cv on): before
    round 5 the logit coefficients differed by ~3e-9 (> the spec's 1e-9), and a copy of Python's
    fit_logit that filled its Hessian exactly like the old C++ ((w*x_k)*x_l for the lower triangle
    too) matched C++ within 1e-9 -- so the difference was that product order, not libm. FIXED in
    round 5 (ML_SPEC.md section 3 + 11: C++ now computes the upper triangle and mirrors it); this
    stays as the regression test. Strict tolerance."""
    folder = FIXTURES / "ml_fail_logit_hessian_order_seed40111"
    case = _load_wf_fixture(folder)
    work = tmp_root / "t_hessian_order"
    mism = run_wf_case(case, work)
    explained = attribute_logit_hessian(case, work, mism)
    by_hessian = any("cause" in m for m in explained)
    assert not mism, (f"logit differs beyond 1e-9; the C++-ordered-Hessian Python copy matches C++: "
                      f"{by_hessian}. First: {mism[:2]}")


# =============================================================================================
# 11. ROUND 5 (job ml_trainer_fix): bit-for-bit logit parity
# =============================================================================================
# Before round 5 these logit cases (seeds of the main fuzz, the round-3 extremes fuzz and the round-4
# edge-config fuzz) gave a C++ answer that differed from Python's by 1e-9 .. 1.5e-4: first because the
# two trainers multiplied the Hessian's lower triangle in a different order, then -- once that was fixed
# -- because Python's and MinGW's exp / log1p round the last bit differently and the logit line search
# turns that into ~1e-8 (ML_SPEC.md sections 11 and 12). Now both trainers build the Hessian in one order
# and use the same det_exp / det_log1p, and add the intercept after the dot product, so EVERY number in
# preds.csv and coefs.csv must be IDENTICAL, not just inside 1e-9.
_FORMER_LIBM_NOISE_SEEDS = {
    "main": (gen_wf_case, [40058, 40004, 40036, 40007, 40089, 40048, 40199, 40206, 40158, 40138, 40111, 40026, 40127]),
    "r3": (gen_r3_case, [70057, 70008, 70013, 70004, 70001]),
    "r4": (gen_r4_case, [110102, 110050, 110022, 110002, 110006]),
}


def test_logit_is_bit_identical_on_the_former_libm_noise_cases(tmp_root):
    cases = {f"{group}_{seed}": make(seed) for group, (make, seeds) in _FORMER_LIBM_NOISE_SEEDS.items()
             for seed in seeds}
    assert all(c["cfg"]["model"] == "logit" for c in cases.values())

    def one(item):
        label, case = item
        folder = tmp_root / f"bits_{label}"
        return label, folder, _try(run_wf_case, case, folder)

    with ThreadPoolExecutor(WORKERS) as ex:
        results = list(ex.map(one, cases.items()))
    bad = {}
    for label, folder, mism in results:
        if mism:                                       # beyond the spec's 1e-9 (or one program refused)
            bad[label] = mism[:2]
            continue
        diffs = (_exact_mismatches(folder / "py_preds.csv", folder / "cpp_preds.csv")
                 + _exact_mismatches(folder / "py_coefs.csv", folder / "cpp_coefs.csv"))
        if diffs:                                      # inside 1e-9 but not bit-identical
            bad[label] = diffs[:2]
    assert not bad, f"{len(bad)}/{len(cases)} logit cases are not bit-identical in Python and C++: {dict(list(bad.items())[:4])}"
