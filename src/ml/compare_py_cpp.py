"""
compare_py_cpp.py -- runs the Python reference trainer AND the C++ trainer on the SAME
synthetic inputs (src/ml/make_synthetic.py), compares every number they produce, and
writes a plain PASS/FAIL table (results/tables/ml_py_vs_cpp.csv).

Why this file exists: notes/ML_SPEC.md describes ONE algorithm that is implemented
twice, on purpose, so bugs in one implementation show up as a disagreement with the
other ("differential testing"). This file is the referee.

-------------------------------------------------------------------------------------
CLI CONTRACT (matches src/ml/trainer_py.py's build_arg_parser() and the equivalent
cpp/ml_trainer/src/cmd_*.cpp files as of when this was last checked -- if either side's
flags change, update ONLY the small *_args() functions below; everything else in this
file does not care what the exact flag spellings are):

  <program> walkforward --data DATA.csv --config CONFIG.txt --out PREDS.csv --coefs COEFS.csv
  <program> bootstrap   --series RETURNS.csv --block L --reps B --seed S --out OUT.csv
  <program> pbo         --matrix MATRIX.csv --S S --out OUT.csv
  <program> permtest    --x X.csv --y Y.csv --reps B --seed S --out OUT.csv

  <program> is either:
      python -m src.ml.trainer_py   (preferred; falls back to `python <path to the
                                      file>` if it isn't set up as a runnable module)
  or  cpp/ml_trainer/build/ml_trainer.exe   (several common build-output locations are
                                      tried, see find_cpp_binary()).

  DATA.csv / CONFIG.txt / RETURNS.csv / MATRIX.csv / X.csv / Y.csv are written by this
  file using src/ml/make_synthetic.py, in the formats that module documents. CONFIG.txt
  is the "key=value" text file from ML_SPEC.md section 1.

  Known pre-existing disagreement between the two trainers (as of this writing, while
  both are still being actively written): their bootstrap/pbo/permtest commands already
  differ in small ways beyond --out itself -- e.g. whether a quantile/summary table is a
  second file or appended after a blank line in the same file, and whether an index
  column starts at 0 or 1. ML_SPEC.md section 5 does not pin these details down. This
  harness therefore only diffs the single --out file both sides are contractually
  required to write (never a second "summary" file that only one side produces), and
  reports whatever mismatch that reveals as a plain FAIL rather than trying to paper
  over it -- that disagreement is exactly the kind of thing this harness exists to catch.

Tolerances (ML_SPEC.md section 6): ridge/enet/logit predictions and coefficients must
agree to |difference| <= 1e-9 (scaled for size); gbm predictions and every "heavy
statistic" (bootstrap/pbo/permtest) must match EXACTLY. (Since ML_SPEC.md sections 11-12 the
walk-forward results of ALL models are in fact bit-for-bit identical -- see the
"exact_match_rate" column of the results table, 1.0 for every walk-forward row -- and 1e-9
remains the pass/fail line.)

If either trainer hasn't been built yet, every comparison below is skipped (status
"SKIP") with a message saying so, instead of crashing. The exit code tells the three
outcomes apart: 0 = everything compared and equal, 1 = a FAIL, 3 = nothing was compared.
"""

import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ROOT, RESULTS, TABLES
from src.ml.make_synthetic import (
    make_dataset,
    make_return_series,
    make_strategy_matrix,
    make_xy_pair,
    write_dataset_csv,
    write_matrix_csv,
    write_series_csv,
)

# --------------------------------------------------------------------- tolerances --
# ML_SPEC.md section 6.
LINEAR_ATOL, LINEAR_RTOL = 1e-9, 1e-9   # ridge / enet / logit predictions & coefficients
EXACT_ATOL, EXACT_RTOL = 0.0, 0.0      # gbm predictions, bootstrap/pbo/permtest stats

LINEAR_MODELS = {"ridge", "enet", "logit"}

# ML_SPEC.md section 1 config defaults ("key=value" file, one entry per line).
#
# n_threads is deliberately 1 here, NOT the spec's own default of 0 ("use every core"):
# ML_SPEC.md section 0 guarantees the answer is identical no matter how many threads
# are used (that is exactly what compare_thread_scaling()/"gbm_threads" below checks),
# so every ORDINARY correctness case gains nothing from multi-threading but pays for
# it twice over -- joblib has to spin up a whole new worker-process pool on every single
# CLI call (measured: ~60s for a 60-row dataset with n_threads=0 vs ~11s with
# n_threads=1, on this shared, memory-constrained machine with several other workflows
# running), AND spawning a dozen extra processes for a few seconds of work is not a
# friendly way to share a 6-core/12-thread laptop with those other workflows. Only the
# dedicated thread-scaling case below deliberately overrides this back to 0.
DEFAULT_CONFIG = {
    "model": "ridge",
    "lambda": 1.0,
    "alpha": 0.5,
    "min_train": 36,
    "embargo_days": 0,
    "inner_cv": 0,
    "lambda_grid": "0.01,0.1,1,10,100",
    "inner_folds": 5,
    "gbm_n_trees": 100,
    "gbm_lr": 0.05,
    "gbm_max_depth": 2,
    "gbm_min_leaf": 5,
    "max_iter": 10000,
    "tol": 1e-10,
    "n_threads": 1,
}

# Every result row has exactly these columns (unused ones for a given row are left
# blank/None) so the output CSV always has a stable, predictable shape.
RESULT_COLUMNS = [
    "case", "kind", "status", "n_rows", "max_abs_diff", "max_rel_diff",
    "n_mismatched_cells", "exact_match_rate",
    "py_time_s", "cpp_time_s", "cpp_time_s_1thread", "cpp_time_s_allthreads",
    "note",
]

# The full list of cases run_all() produces, kept here so the "neither trainer is
# built yet" shortcut can emit a correctly-shaped SKIP table without actually running
# anything. A consistency check at the bottom of run_all() makes sure this list never
# silently drifts out of sync with the real case list.
PLANNED_CASES = [
    ("walkforward_ridge", "walkforward:ridge"),
    ("walkforward_ridge_coefs", "walkforward:ridge:coefs"),
    ("walkforward_ridge_inner_cv", "walkforward:ridge"),
    ("walkforward_ridge_inner_cv_coefs", "walkforward:ridge:coefs"),
    ("walkforward_enet", "walkforward:enet"),
    ("walkforward_enet_coefs", "walkforward:enet:coefs"),
    ("walkforward_logit", "walkforward:logit"),
    ("walkforward_logit_coefs", "walkforward:logit:coefs"),
    ("walkforward_logit_separable", "walkforward:logit"),
    ("walkforward_logit_separable_coefs", "walkforward:logit:coefs"),
    ("walkforward_logit_inner_cv", "walkforward:logit"),
    ("walkforward_logit_inner_cv_coefs", "walkforward:logit:coefs"),
    ("walkforward_gbm", "walkforward:gbm"),
    ("bootstrap_block", "bootstrap"),
    ("pbo_cscv", "pbo"),
    ("permtest_corr", "permtest"),
    ("gbm_threads", "cpp_thread_scaling"),
]


# ============================================================== finding the trainers
def find_cpp_binary():
    """Returns the Path to the built C++ binary, or None if it hasn't been built yet."""
    candidates = [
        ROOT / "cpp" / "ml_trainer" / "build" / "ml_trainer.exe",
        ROOT / "cpp" / "ml_trainer" / "build" / "Release" / "ml_trainer.exe",
        ROOT / "cpp" / "ml_trainer" / "build" / "Debug" / "ml_trainer.exe",
        ROOT / "cpp" / "ml_trainer" / "ml_trainer.exe",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def find_python_trainer():
    """Returns the Path to src/ml/trainer_py.py, or None if it doesn't exist yet."""
    path = ROOT / "src" / "ml" / "trainer_py.py"
    return path if path.exists() else None


# ================================================================= running a trainer
def _as_text(output):
    """What a timed-out program had printed: on Linux and macOS this is bytes even with text=True, None if nothing."""
    return output.decode(errors="replace") if isinstance(output, bytes) else (output or "")


def _run_subprocess(argv, timeout):
    """Runs argv as a subprocess from the project root; never raises -- returns a dict."""
    t0 = time.perf_counter()
    try:
        # errors="replace": a refusal shows the bad cell, and its characters may not exist in this computer's encoding
        proc = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, errors="replace", timeout=timeout)
    except OSError as exc:      # not there, no permission to run it, or a program for another system
        return {"ok": False, "ready": True, "wall_s": time.perf_counter() - t0, "returncode": None,
                "stdout": "", "stderr": str(exc), "note": f"could not launch {argv[0]!r}: {exc}"}
    except subprocess.TimeoutExpired as exc:
        return {"ok": False, "ready": True, "wall_s": timeout, "returncode": None,
                "stdout": _as_text(exc.stdout), "stderr": _as_text(exc.stderr), "note": f"timed out after {timeout}s"}
    wall_s = time.perf_counter() - t0
    ok = proc.returncode == 0
    return {"ok": ok, "ready": True, "wall_s": wall_s, "returncode": proc.returncode,
            "stdout": proc.stdout, "stderr": proc.stderr,
            "note": "" if ok else f"exit code {proc.returncode}"}


def run_python_trainer(argv, timeout=180):
    """
    Runs `python -m src.ml.trainer_py <argv>` (the "CLI mirrors C++" design from
    ML_SPEC.md section 6). Falls back to running the file directly as a plain script
    if it isn't wired up as a runnable package module. Returns a result dict with
    "ready" = False only when the file does not exist at all yet.
    """
    script = find_python_trainer()
    if script is None:
        return {"ok": False, "ready": False, "wall_s": 0.0, "returncode": None,
                "stdout": "", "stderr": "", "note": "src/ml/trainer_py.py not found yet"}

    result = _run_subprocess([sys.executable, "-m", "src.ml.trainer_py"] + argv, timeout)
    if not result["ok"] and "No module named" in (result["stderr"] or ""):
        result = _run_subprocess([sys.executable, str(script)] + argv, timeout)
    return result


def run_cpp_trainer(argv, timeout=180):
    """Runs the built C++ binary. "ready" = False only when no binary has been built yet."""
    binary = find_cpp_binary()
    if binary is None:
        return {"ok": False, "ready": False, "wall_s": 0.0, "returncode": None,
                "stdout": "", "stderr": "",
                "note": "cpp/ml_trainer/build/ml_trainer.exe not found yet -- build it first"}
    return _run_subprocess([str(binary)] + argv, timeout)


def _case_outcome(py_run, cpp_run):
    """
    Decides, from the two run_*_trainer() results, whether a case should be SKIPPED
    (one or both programs simply don't exist yet -- not ready, not a bug) or FAILED
    (a program that DOES exist crashed when we ran it -- a real problem to report).
    Returns (None, None) when both ran successfully and we should go on to diff their
    output files.
    """
    if not py_run["ready"] or not cpp_run["ready"]:
        bits = [r["note"] for r, ready in ((py_run, py_run["ready"]), (cpp_run, cpp_run["ready"])) if not ready]
        return "SKIP", "; ".join(bits)
    if not py_run["ok"]:
        return "FAIL", f"python trainer crashed ({py_run['note']}): {py_run['stderr'][-500:]}"
    if not cpp_run["ok"]:
        return "FAIL", f"cpp trainer crashed ({cpp_run['note']}): {cpp_run['stderr'][-500:]}"
    return None, None


# ===================================================================== CLI builders
def write_config(path: Path, **overrides) -> None:
    """Writes ML_SPEC.md's plain key=value config file: DEFAULT_CONFIG plus overrides."""
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(overrides)
    path.write_text("\n".join(f"{k}={v}" for k, v in cfg.items()) + "\n", encoding="utf-8")


def walkforward_args(data_csv, config_txt, out_preds, out_coefs):
    return ["walkforward", "--data", str(data_csv), "--config", str(config_txt),
            "--out", str(out_preds), "--coefs", str(out_coefs)]


def bootstrap_args(series_csv, block, reps, seed, out_csv):
    return ["bootstrap", "--series", str(series_csv), "--block", str(block),
            "--reps", str(reps), "--seed", str(seed), "--out", str(out_csv)]


def pbo_args(matrix_csv, s, out_csv):
    return ["pbo", "--matrix", str(matrix_csv), "--S", str(s), "--out", str(out_csv)]


def permtest_args(x_csv, y_csv, reps, seed, out_csv):
    return ["permtest", "--x", str(x_csv), "--y", str(y_csv),
            "--reps", str(reps), "--seed", str(seed), "--out", str(out_csv)]


# ========================================================================= diffing
def diff_csv(path_a: Path, path_b: Path, atol: float, rtol: float) -> dict:
    """
    Generic "are these two output CSVs the same" check, used for preds.csv, coefs.csv,
    and every heavy-statistic output. Column order and row order must match exactly
    (both trainers are implementing the same deterministic spec, so this is a fair
    requirement, not an implementation detail of this harness).

    Numeric columns are compared with the given tolerance (both-NaN counts as a match,
    since that just means both trainers agree a fit failed; one-NaN-one-not is always a
    mismatch). Non-numeric columns (e.g. the preds.csv "status" column: ok/too_few/fail)
    are compared as exact strings.

    Returns a dict with keys matching RESULT_COLUMNS: status, n_rows, max_abs_diff,
    max_rel_diff, n_mismatched_cells, exact_match_rate, note.
    """
    if not path_a.exists() or not path_b.exists():
        missing = [p.name for p in (path_a, path_b) if not p.exists()]
        return {"status": "FAIL", "note": f"expected output file(s) missing: {', '.join(missing)}"}

    # The two trainers are two independent, still-evolving implementations -- it is
    # entirely possible one writes a file that cannot even be parsed as a simple CSV in
    # the way this harness expects (e.g. a second table appended after a blank line).
    # Never let that crash the whole comparison run: catch ANYTHING unexpected here and
    # report it as a plain FAIL with the error message, not a harness crash.
    try:
        return _diff_csv_unsafe(path_a, path_b, atol, rtol)
    except Exception as exc:  # noqa: BLE001 -- deliberately broad, see comment above
        return {"status": "FAIL", "note": f"could not compare the two output files: {exc}"}


def _diff_csv_unsafe(path_a: Path, path_b: Path, atol: float, rtol: float) -> dict:
    """The actual comparison -- split out from diff_csv() so the whole thing can be
    wrapped in one try/except there without one giant indented block."""
    # IMPORTANT: float_precision="round_trip" is not optional here. pandas.read_csv's
    # DEFAULT float parser is a fast approximate one that can be off by 1 ULP from the
    # text's true value (e.g. it reads the string "4.3031880386390213" back as
    # 4.30318803863902, not 4.303188038639021 -- verified: Python's own float() and
    # "round_trip" both agree on the latter). Both trainers write with repr()/%.17g
    # specifically so their text round-trips EXACTLY -- using the default parser here
    # would make this harness invent ~1e-16 "mismatches" between two files that are
    # actually bit-for-bit identical, which is exactly what used to happen before this
    # fix (see notes/ML_SPEC.md "Integration notes").
    df_a = pd.read_csv(path_a, float_precision="round_trip")
    df_b = pd.read_csv(path_b, float_precision="round_trip")

    if list(df_a.columns) != list(df_b.columns):
        return {"status": "FAIL", "note": f"column mismatch: {list(df_a.columns)} vs {list(df_b.columns)}"}
    if len(df_a) != len(df_b):
        return {"status": "FAIL", "note": f"row count mismatch: {len(df_a)} vs {len(df_b)}"}

    max_abs_diff = 0.0
    max_rel_diff = 0.0
    n_mismatched = 0
    n_numeric_cells = 0
    n_exact_cells = 0
    string_notes = []

    for col in df_a.columns:
        col_a, col_b = df_a[col], df_b[col]
        if pd.api.types.is_numeric_dtype(col_a) and pd.api.types.is_numeric_dtype(col_b):
            a = col_a.to_numpy(dtype=float)
            b = col_b.to_numpy(dtype=float)
            both_nan = np.isnan(a) & np.isnan(b)
            one_nan = np.isnan(a) ^ np.isnan(b)
            abs_diff = np.abs(a - b)
            with np.errstate(invalid="ignore"):
                scale = np.maximum(np.abs(a), np.abs(b))
                rel_diff = np.where(scale > 0, abs_diff / scale, 0.0)
            matches = np.where(one_nan, False, both_nan | ((abs_diff <= atol) & (rel_diff <= rtol)))
            clean = ~(both_nan | one_nan)  # cells where a plain numeric diff makes sense

            if clean.any():
                max_abs_diff = max(max_abs_diff, float(np.max(abs_diff[clean])))
                max_rel_diff = max(max_rel_diff, float(np.max(rel_diff[clean])))
            n_mismatched += int((~matches).sum())
            n_numeric_cells += len(a)
            n_exact_cells += int((both_nan | (abs_diff == 0)).sum())
        else:
            mism = col_a.astype(str) != col_b.astype(str)
            n_mismatched += int(mism.sum())
            if mism.any():
                string_notes.append(f"{col}: {int(mism.sum())} string mismatch(es)")

    status = "PASS" if n_mismatched == 0 else "FAIL"
    exact_match_rate = (n_exact_cells / n_numeric_cells) if n_numeric_cells else float("nan")
    return {
        "status": status,
        "n_rows": len(df_a),
        "max_abs_diff": max_abs_diff,
        "max_rel_diff": max_rel_diff,
        "n_mismatched_cells": n_mismatched,
        "exact_match_rate": exact_match_rate,
        "note": "; ".join(string_notes),
    }


def _base_row(case: str, kind: str) -> dict:
    row = {c: None for c in RESULT_COLUMNS}
    row.update(case=case, kind=kind, status="FAIL", note="")
    return row


# ============================================================ one case per command
def compare_walkforward(name, data_df, config_overrides, scratch_dir, atol, rtol, timeout=180):
    """
    Writes `data_df` + a config file, runs `walkforward` in both trainers, and diffs
    preds.csv (always) and coefs.csv (only for ridge/enet/logit -- gbm has no
    coefficients to compare, per ML_SPEC.md section 4). Returns a list of 1 or 2 rows.
    """
    model = config_overrides.get("model", "ridge")
    scratch_dir.mkdir(parents=True, exist_ok=True)

    data_csv = scratch_dir / f"{name}_data.csv"
    write_dataset_csv(data_df, data_csv)
    config_txt = scratch_dir / f"{name}_config.txt"
    write_config(config_txt, **config_overrides)

    py_preds, py_coefs = scratch_dir / f"{name}_py_preds.csv", scratch_dir / f"{name}_py_coefs.csv"
    cpp_preds, cpp_coefs = scratch_dir / f"{name}_cpp_preds.csv", scratch_dir / f"{name}_cpp_coefs.csv"

    py_run = run_python_trainer(walkforward_args(data_csv, config_txt, py_preds, py_coefs), timeout)
    cpp_run = run_cpp_trainer(walkforward_args(data_csv, config_txt, cpp_preds, cpp_coefs), timeout)

    preds_row = _base_row(f"walkforward_{name}", f"walkforward:{model}")
    rows = [preds_row]
    if model in LINEAR_MODELS:
        coefs_row = _base_row(f"walkforward_{name}_coefs", f"walkforward:{model}:coefs")
        rows.append(coefs_row)

    outcome, msg = _case_outcome(py_run, cpp_run)
    if outcome:
        for row in rows:
            row.update(status=outcome, note=msg)
        return rows

    preds_row["py_time_s"], preds_row["cpp_time_s"] = py_run["wall_s"], cpp_run["wall_s"]
    preds_row.update(diff_csv(py_preds, cpp_preds, atol=atol, rtol=rtol))
    if model in LINEAR_MODELS:
        coefs_row.update(diff_csv(py_coefs, cpp_coefs, atol=atol, rtol=rtol))
    return rows


def compare_bootstrap(name, r, reps, block_len, seed, scratch_dir, timeout=180):
    scratch_dir.mkdir(parents=True, exist_ok=True)
    returns_csv = scratch_dir / f"{name}_returns.csv"
    write_series_csv(r, returns_csv)
    py_out, cpp_out = scratch_dir / f"{name}_py_out.csv", scratch_dir / f"{name}_cpp_out.csv"

    py_run = run_python_trainer(bootstrap_args(returns_csv, block_len, reps, seed, py_out), timeout)
    cpp_run = run_cpp_trainer(bootstrap_args(returns_csv, block_len, reps, seed, cpp_out), timeout)

    row = _base_row(name, "bootstrap")
    outcome, msg = _case_outcome(py_run, cpp_run)
    if outcome:
        row.update(status=outcome, note=msg)
        return [row]

    row["py_time_s"], row["cpp_time_s"] = py_run["wall_s"], cpp_run["wall_s"]
    row.update(diff_csv(py_out, cpp_out, atol=EXACT_ATOL, rtol=EXACT_RTOL))
    return [row]


def compare_pbo(name, strategy_df, s, scratch_dir, timeout=180):
    scratch_dir.mkdir(parents=True, exist_ok=True)
    matrix_csv = scratch_dir / f"{name}_matrix.csv"
    write_matrix_csv(strategy_df, matrix_csv)
    py_out, cpp_out = scratch_dir / f"{name}_py_out.csv", scratch_dir / f"{name}_cpp_out.csv"

    py_run = run_python_trainer(pbo_args(matrix_csv, s, py_out), timeout)
    cpp_run = run_cpp_trainer(pbo_args(matrix_csv, s, cpp_out), timeout)

    row = _base_row(name, "pbo")
    outcome, msg = _case_outcome(py_run, cpp_run)
    if outcome:
        row.update(status=outcome, note=msg)
        return [row]

    row["py_time_s"], row["cpp_time_s"] = py_run["wall_s"], cpp_run["wall_s"]
    row.update(diff_csv(py_out, cpp_out, atol=EXACT_ATOL, rtol=EXACT_RTOL))
    return [row]


def compare_permtest(name, xy_df, reps, seed, scratch_dir, timeout=180):
    """xy_df has columns "x" and "y" (see make_xy_pair) -- the permtest command takes
    them as two SEPARATE single-column files, not one combined file."""
    scratch_dir.mkdir(parents=True, exist_ok=True)
    x_csv = scratch_dir / f"{name}_x.csv"
    y_csv = scratch_dir / f"{name}_y.csv"
    write_series_csv(xy_df["x"].to_numpy(), x_csv, col="x")
    write_series_csv(xy_df["y"].to_numpy(), y_csv, col="y")
    py_out, cpp_out = scratch_dir / f"{name}_py_out.csv", scratch_dir / f"{name}_cpp_out.csv"

    py_run = run_python_trainer(permtest_args(x_csv, y_csv, reps, seed, py_out), timeout)
    cpp_run = run_cpp_trainer(permtest_args(x_csv, y_csv, reps, seed, cpp_out), timeout)

    row = _base_row(name, "permtest")
    outcome, msg = _case_outcome(py_run, cpp_run)
    if outcome:
        row.update(status=outcome, note=msg)
        return [row]

    row["py_time_s"], row["cpp_time_s"] = py_run["wall_s"], cpp_run["wall_s"]
    row.update(diff_csv(py_out, cpp_out, atol=EXACT_ATOL, rtol=EXACT_RTOL))
    return [row]


def compare_thread_scaling(name, data_df, config_overrides, scratch_dir, timeout=180):
    """
    Not a Python-vs-C++ check -- this one is C++-vs-itself. ML_SPEC.md section 0 says
    parallelism only ever runs independent fits side by side (each fit is still a
    sequential computation), so the ANSWER must come out identical no matter how many
    threads are used -- only the wall-clock time should change. This case runs the C++
    binary once with n_threads=1 and once with n_threads=0 ("all") on the same data and
    checks both: that the two output files are byte-for-byte identical, and how much
    faster the all-threads run was.
    """
    scratch_dir.mkdir(parents=True, exist_ok=True)
    data_csv = scratch_dir / f"{name}_data.csv"
    write_dataset_csv(data_df, data_csv)
    cfg_1 = scratch_dir / f"{name}_cfg_1thread.txt"
    cfg_all = scratch_dir / f"{name}_cfg_allthreads.txt"
    write_config(cfg_1, **{**config_overrides, "n_threads": 1})
    write_config(cfg_all, **{**config_overrides, "n_threads": 0})
    out_1, coefs_1 = scratch_dir / f"{name}_1thread_preds.csv", scratch_dir / f"{name}_1thread_coefs.csv"
    out_all, coefs_all = scratch_dir / f"{name}_allthreads_preds.csv", scratch_dir / f"{name}_allthreads_coefs.csv"

    run_1 = run_cpp_trainer(walkforward_args(data_csv, cfg_1, out_1, coefs_1), timeout)
    run_all_threads = run_cpp_trainer(walkforward_args(data_csv, cfg_all, out_all, coefs_all), timeout)

    row = _base_row(name, "cpp_thread_scaling")
    if not run_1["ready"]:
        row.update(status="SKIP", note=run_1["note"])
        return [row]
    if not run_1["ok"] or not run_all_threads["ok"]:
        row.update(status="FAIL",
                    note=f"1-thread: {run_1['note'] or 'ok'}; all-threads: {run_all_threads['note'] or 'ok'}")
        return [row]

    row["cpp_time_s_1thread"] = run_1["wall_s"]
    row["cpp_time_s_allthreads"] = run_all_threads["wall_s"]
    diff = diff_csv(out_1, out_all, atol=EXACT_ATOL, rtol=EXACT_RTOL)
    speedup = run_1["wall_s"] / max(run_all_threads["wall_s"], 1e-9)
    row.update(diff)
    row["note"] = f"1-thread={run_1['wall_s']:.3f}s all-threads={run_all_threads['wall_s']:.3f}s speedup={speedup:.2f}x; {diff.get('note', '')}".strip("; ")
    return [row]


# ============================================================================= glue
class CompareResults:
    """Small read-only wrapper around the results DataFrame, for tests/test_ml_compare.py."""

    def __init__(self, df: pd.DataFrame, overall_ok: bool, not_ready_reason):
        self.df = df
        self.overall_ok = overall_ok
        self.not_ready_reason = not_ready_reason

    def get(self, case: str):
        """Returns the result row (as a dict) for one case name, or None if missing."""
        matches = self.df[self.df["case"] == case]
        return None if matches.empty else matches.iloc[0].to_dict()


def _skip_all_table(reason: str) -> pd.DataFrame:
    rows = []
    for case, kind in PLANNED_CASES:
        row = _base_row(case, kind)
        row.update(status="SKIP", note=reason)
        rows.append(row)
    return pd.DataFrame(rows, columns=RESULT_COLUMNS)


def run_all(quick: bool = False, timeout: float = 180.0) -> CompareResults:
    """
    Runs every comparison case and writes results/tables/ml_py_vs_cpp.csv.

    quick=True uses small, pytest-speed dataset sizes (this is what
    tests/test_ml_compare.py uses, so the whole suite finishes in a couple of seconds
    even on a busy 6-core laptop). quick=False (the default for a human running this
    file directly) uses the fuller 2012-2024 range, for a more realistic timing read.
    """
    scratch_dir = RESULTS / "tmp" / "ml_compare"

    # If either program genuinely doesn't exist yet, don't bother generating data or
    # launching anything -- just report that cleanly and stop. (Once both exist, a
    # per-case check below still catches one of them crashing on a SPECIFIC input.)
    py_script, cpp_binary = find_python_trainer(), find_cpp_binary()
    if py_script is None or cpp_binary is None:
        missing = []
        if py_script is None:
            missing.append("src/ml/trainer_py.py not found yet")
        if cpp_binary is None:
            missing.append("cpp/ml_trainer/build/ml_trainer.exe not found yet -- build it first")
        reason = "; ".join(missing)
        df = _skip_all_table(reason)
        TABLES.mkdir(parents=True, exist_ok=True)
        df.to_csv(TABLES / "ml_py_vs_cpp.csv", index=False)
        return CompareResults(df, overall_ok=True, not_ready_reason=reason)

    # ---- pick dataset sizes -------------------------------------------------------
    if quick:
        end_month, p, gbm_trees = "2016-12", 5, 20          # 60 months
        n_return_obs, boot_B, boot_L = 60, 60, 5
        pbo_rows, pbo_strats, pbo_S = 64, 6, 8
        perm_n, perm_B = 60, 60
    else:
        end_month, p, gbm_trees = "2024-12", 10, 100        # 156 months
        n_return_obs, boot_B, boot_L = 180, 500, 10
        pbo_rows, pbo_strats, pbo_S = 160, 8, 16
        perm_n, perm_B = 150, 500

    # ---- build the synthetic inputs once, reuse across the relevant cases ---------
    ds_linear = make_dataset(n_features=p, seed=101, end_month=end_month, y_mode="linear")
    ds_logit = make_dataset(n_features=p, seed=102, end_month=end_month, y_mode="logit_friendly")
    ds_separable = make_dataset(n_features=min(p, 6), seed=103, end_month=end_month, y_mode="separable")
    returns = make_return_series(n=n_return_obs, seed=201)
    strategies = make_strategy_matrix(n_rows=pbo_rows, n_strategies=pbo_strats, seed=202)
    xy = make_xy_pair(n=perm_n, seed=203)

    rows = []
    rows += compare_walkforward("ridge", ds_linear, {"model": "ridge", "lambda": 1.0},
                                 scratch_dir, LINEAR_ATOL, LINEAR_RTOL, timeout)
    rows += compare_walkforward("ridge_inner_cv", ds_linear, {"model": "ridge", "inner_cv": 1},
                                 scratch_dir, LINEAR_ATOL, LINEAR_RTOL, timeout)
    rows += compare_walkforward("enet", ds_linear, {"model": "enet", "lambda": 0.5, "alpha": 0.5},
                                 scratch_dir, LINEAR_ATOL, LINEAR_RTOL, timeout)
    rows += compare_walkforward("logit", ds_logit, {"model": "logit", "lambda": 1.0},
                                 scratch_dir, LINEAR_ATOL, LINEAR_RTOL, timeout)
    rows += compare_walkforward("logit_separable", ds_separable, {"model": "logit", "lambda": 0.1},
                                 scratch_dir, LINEAR_ATOL, LINEAR_RTOL, timeout)
    # logit + inner_cv is the configuration the model-training script (src/step7_train.py) actually uses
    rows += compare_walkforward("logit_inner_cv", ds_logit, {"model": "logit", "inner_cv": 1},
                                 scratch_dir, LINEAR_ATOL, LINEAR_RTOL, timeout)
    rows += compare_walkforward("gbm", ds_linear, {"model": "gbm", "gbm_n_trees": gbm_trees},
                                 scratch_dir, EXACT_ATOL, EXACT_RTOL, timeout)

    rows += compare_bootstrap("bootstrap_block", returns, boot_B, boot_L, seed=301,
                               scratch_dir=scratch_dir, timeout=timeout)
    rows += compare_pbo("pbo_cscv", strategies, pbo_S, scratch_dir=scratch_dir, timeout=timeout)
    rows += compare_permtest("permtest_corr", xy, perm_B, seed=303,
                              scratch_dir=scratch_dir, timeout=timeout)

    rows += compare_thread_scaling("gbm_threads", ds_linear, {"model": "gbm", "gbm_n_trees": gbm_trees},
                                    scratch_dir, timeout=max(timeout, 120))

    # Safety net: if a future edit adds/renames a case above without updating
    # PLANNED_CASES, fail loudly here instead of silently breaking the "not built yet"
    # SKIP table's shape.
    produced_names = {r["case"] for r in rows}
    planned_names = {c for c, _ in PLANNED_CASES}
    assert produced_names == planned_names, (
        f"PLANNED_CASES is out of sync with run_all(): "
        f"missing={planned_names - produced_names} extra={produced_names - planned_names}"
    )

    df = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / "ml_py_vs_cpp.csv", index=False)

    overall_ok = not (df["status"] == "FAIL").any()
    return CompareResults(df, overall_ok=overall_ok, not_ready_reason=None)


def print_table(df: pd.DataFrame) -> None:
    cols = ["case", "status", "max_abs_diff", "max_rel_diff", "n_mismatched_cells",
            "py_time_s", "cpp_time_s", "cpp_time_s_1thread", "cpp_time_s_allthreads", "note"]
    with pd.option_context("display.max_rows", None, "display.width", 200, "display.max_colwidth", 60):
        print(df[cols].to_string(index=False))


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="small/fast sizes (what pytest uses)")
    ap.add_argument("--timeout", type=float, default=180.0, help="seconds to allow each trainer call")
    args = ap.parse_args()

    results = run_all(quick=args.quick, timeout=args.timeout)
    print_table(results.df)
    print(f"\nresults written to {TABLES / 'ml_py_vs_cpp.csv'}")

    if results.not_ready_reason:
        print(f"\nNOTE: {results.not_ready_reason}")
        print("Every case was skipped: NOTHING was compared (exit code 3).")
        sys.exit(3)
    sys.exit(0 if results.overall_ok else 1)


if __name__ == "__main__":
    main()
