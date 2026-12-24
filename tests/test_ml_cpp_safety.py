"""
C++ SAFETY tests for cpp/ml_trainer (the C++ half of notes/ML_SPEC.md).

What this file checks, in plain words:
  * The C++ program must NEVER crash, hang or hit undefined behaviour, no matter how
    bad its input is. Bad input must give a clean "Error: ..." message and exit code 1.
    Good input must give exit code 0.
  * We run THREE builds of the same source code:
        release -> cpp/ml_trainer/build/ml_trainer.exe       (what you normally use)
        debug   -> -D_GLIBCXX_ASSERTIONS -D_GLIBCXX_DEBUG -DDEBUG_BOUNDS_CHECK
                   (every std::vector access is bounds-checked; a bad index aborts)
        ubsan   -> -fsanitize=undefined -fsanitize-undefined-trap-on-error
                   (integer overflow / divide-by-zero / bad shifts etc. trap at once)
    The MSVC AddressSanitizer build (build_msvc_asan.bat) cannot be compiled on this
    machine (the Windows SDK, which holds math.h/float.h, is not installed), so the
    debug + ubsan builds are the strongest checkers available here.
  * "Crash" detection: on Windows a crashed process returns a big NTSTATUS code
    (0xC0000005 = access violation, 0xC0000094 = integer divide by zero,
    0xC000001D = illegal instruction (a UBSan trap), 3 = abort()). Anything other than
    exit code 0 or 1 is treated as a crash.

The debug/ubsan binaries are compiled ONCE into results/tmp/ml_cpp_safety/bin and
reused until a source file changes (compiling takes ~1 minute each). Test data is
small and synthetic (seconds per test).

ROUND 2 (bottom of this file) adds:
  * a real attempt at the MSVC AddressSanitizer build (skips, with the reason, when
    the Windows SDK headers are missing -- as they are on this machine today),
  * a strict-warnings compile (-Wall -Wextra -Wpedantic -Wconversion) and a clang-tidy
    pass (bugprone-*, cert-*, performance-*, a few readability-* bug-finders),
  * more adversarial inputs. Tests WITHOUT a marker that fail = real defects.
    Tests marked xfail(strict=True) = known, lower-severity quirks that are documented
    (they will start "XPASS -> fail" the day someone fixes them, as a reminder to
    drop the marker).

ROUND 3 (very bottom of this file) adds:
  * a "memory cap" runner: on Windows the binary can be started inside a Job Object
    with a hard per-process memory limit, so tests that probe "does this input make
    the program eat all the RAM?" can never actually hurt the (shared) machine,
  * pbo with a large-but-legal S (S <= T): must be refused up front, not enumerate
    C(S, S/2) combinations in memory (S=40 -> 1.4e11 combinations, ~15 TB),
  * classic-Mac / Excel "CSV (Macintosh)" files that use a bare '\r' as the line ending,
  * more adversarial config values and inputs run through all three builds,
  * (section 10, added after the 07:50 machine-wide crash re-run) running OUT OF MEMORY
    inside the OpenMP walk-forward loop (must be a clean 'Error:', not abort()), huge
    --reps under a memory cap, misspelled flags that are silently ignored, and
    non-ASCII file paths.

ROUND 4 (end of this file) adds:
  * OUTPUT WRITE FAILURES: an output file that stops accepting data halfway (disk full,
    network share dropped, reader hung up) must give 'Error:' + exit 1, never a silent
    exit 0 with a truncated file. Simulated with a Windows named pipe whose reader hangs
    up after 64 bytes,
  * the DEEPEST gbm tree the double range allows (~1280-row one-row-per-split chain,
    unlimited depth): recursion must not overflow the stack in any build or thread,
  * Clang's static analyzer (clang-analyzer-*), which earlier rounds did not run,
  * more odd files: UTF-16 ("Unicode") files from Excel/Notepad/PowerShell, the NUL
    device, a folder given as a file, tab/semicolon separated files, overflowing y.
  * Still NO AddressSanitizer: MSVC's cl.exe cannot compile here (the Windows SDK /
    UCRT headers such as math.h, float.h, crtdbg.h are not installed) and no clang
    compiler exists on the machine (VS's Llvm folder only holds clang-format and
    clang-tidy). Nearly every memory access in this code goes through std::vector, so
    the _GLIBCXX_DEBUG build (checked container access) covers most of what ASan would.
"""

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src.config import ROOT

CPP_DIR = ROOT / "cpp" / "ml_trainer"
SRC_DIR = CPP_DIR / "src"
RELEASE_EXE = CPP_DIR / "build" / "ml_trainer.exe"
WORK = ROOT / "results" / "tmp" / "ml_cpp_safety"
BIN_DIR = WORK / "bin"

# Exact flags for the two checking builds (see module docstring).
BUILD_FLAGS = {
    "debug": ["-O0", "-g", "-D_GLIBCXX_ASSERTIONS", "-D_GLIBCXX_DEBUG", "-DDEBUG_BOUNDS_CHECK"],
    "ubsan": ["-O1", "-g", "-fsanitize=undefined", "-fsanitize-undefined-trap-on-error",
              "-fstack-protector-strong", "-D_GLIBCXX_ASSERTIONS"],
}
TIMEOUT_S = 60


# ----------------------------------------------------------------------------- builds
def _newest_source_mtime():
    return max(p.stat().st_mtime for p in SRC_DIR.iterdir() if p.suffix in (".cpp", ".hpp"))


def _build(kind):
    """Compile one checking build if it is missing or older than the newest source."""
    exe = BIN_DIR / f"ml_trainer_{kind}.exe"
    if exe.exists() and exe.stat().st_mtime >= _newest_source_mtime():
        return exe
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not on PATH; cannot build the checking binaries")
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    srcs = sorted(str(p) for p in SRC_DIR.glob("*.cpp"))
    cmd = [gxx, "-std=c++17", "-fopenmp", "-Wall", "-Wextra", "-Wpedantic",
           *BUILD_FLAGS[kind], "-o", str(exe), *srcs]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, f"{kind} build failed:\n{r.stderr[-3000:]}"
    return exe


@pytest.fixture(scope="session")
def binaries():
    if not RELEASE_EXE.exists():
        pytest.skip("release binary missing; run cpp/ml_trainer/build.sh first")
    return {"release": RELEASE_EXE, "debug": _build("debug"), "ubsan": _build("ubsan")}


BUILDS = ["release", "debug", "ubsan"]


@pytest.fixture
def work(request):
    """A fresh per-test folder INSIDE the project (rule: never write outside it)."""
    d = WORK / "cases" / request.node.name.replace("[", "_").replace("]", "").replace("/", "_")
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def run(exe, args):
    """Runs the binary; returns (exit_code, stderr). Converts a hang into a failure."""
    try:
        r = subprocess.run([str(exe), *map(str, args)], capture_output=True, text=True, timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        pytest.fail(f"HANG: {exe.name} {args} did not finish in {TIMEOUT_S}s")
    return r.returncode, r.stderr


def assert_clean(code, err, expect, what):
    """expect='ok' -> exit 0; expect='error' -> exit 1 with an 'Error:' message.
    Any other exit code means the process crashed (see module docstring)."""
    assert code in (0, 1), f"CRASH ({what}): exit code {code} = {hex(code & 0xFFFFFFFF)}; stderr={err[-400:]!r}"
    if expect == "ok":
        assert code == 0, f"{what}: expected success, got error: {err[-400:]!r}"
    else:
        assert code == 1 and "Error:" in err, f"{what}: expected a clean 'Error:' exit, got {code}: {err[-400:]!r}"


# ------------------------------------------------------------------ synthetic inputs
def dataset_text(n=48, p=3, seed=0, horizon=25, big=None, allnan_col=None, eol="\n"):
    """Tiny monthly dataset in the ML_SPEC.md section 1 layout (30-day spacing)."""
    import datetime as dt
    rng = np.random.default_rng(seed)
    lines = ["row_id,decision_ts,target_end,y," + ",".join(f"f{k}" for k in range(p))]
    d0 = dt.date(2015, 1, 1)
    for i in range(n):
        d = d0 + dt.timedelta(days=30 * i)
        te = d + dt.timedelta(days=horizon)
        x = rng.normal(size=p)
        y = x[0] + rng.normal()
        cells = ["%.17g" % v for v in x]
        if big is not None:
            cells[1] = repr(big if i % 2 else -big)
        if allnan_col is not None:
            cells[allnan_col] = ""
        lines.append(f"{i},{d},{te},{y:.17g}," + ",".join(cells))
    return eol.join(lines) + eol


def config_text(**kw):
    base = {"model": "ridge", "min_train": 12}
    base.update(kw)
    return "".join(f"{k}={v}\n" for k, v in base.items())


def write(path, content):
    path.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
    return path


def walkforward_args(work, data, cfg, coefs=True):
    d = write(work / "data.csv", data)
    c = write(work / "cfg.txt", cfg)
    args = ["walkforward", "--data", d, "--config", c, "--out", work / "preds.csv"]
    if coefs:
        args += ["--coefs", work / "coefs.csv"]
    return args


SERIES = "r\n" + "\n".join("%.17g" % v for v in np.random.default_rng(1).normal(0.0005, 0.01, 60)) + "\n"
MATRIX = "s0,s1,s2\n" + "\n".join(
    ",".join("%.17g" % v for v in row) for row in np.random.default_rng(2).normal(0, 0.01, (40, 3))) + "\n"
XS = "x\n" + "\n".join("%.17g" % v for v in np.random.default_rng(3).normal(size=30)) + "\n"
YS = "y\n" + "\n".join("%.17g" % v for v in np.random.default_rng(4).normal(size=30)) + "\n"


# ========================================================== 1. synthetic suite, all builds
SYNTH_CONFIGS = {
    "ridge": dict(model="ridge"),
    "ridge_inner_cv": dict(model="ridge", inner_cv=1),
    "enet": dict(model="enet", **{"lambda": 0.1}),
    "logit": dict(model="logit", **{"lambda": 0.1}),
    "gbm": dict(model="gbm", gbm_n_trees=15),
}


def _assert_preds_close(a_text, b_text, atol):
    """Same rows/status everywhere; numeric cells equal within atol (0 -> exact text)."""
    if atol == 0:
        assert a_text == b_text
        return
    a_rows = [r.split(",") for r in a_text.splitlines()]
    b_rows = [r.split(",") for r in b_text.splitlines()]
    assert len(a_rows) == len(b_rows)
    for ra, rb in zip(a_rows, b_rows):
        assert ra[:3] == rb[:3] and ra[-2:] == rb[-2:]
        for ca, cb in zip(ra[3:6], rb[3:6]):
            if ca != cb:
                assert abs(float(ca) - float(cb)) <= atol, (ra, rb)


@pytest.mark.parametrize("name", list(SYNTH_CONFIGS))
def test_synthetic_walkforward_all_builds_agree(binaries, work, name):
    """Every build runs cleanly and gives the same numbers. gbm uses only + - * / and must
    be byte-identical. The linear models call sqrt/exp/log1p: at -O2 GCC inlines sqrt as
    the exactly-rounded `sqrtsd` instruction, while the -O0 debug build calls MinGW's
    library sqrt/exp (x87-based, can be 1 ulp off) -- so those may differ by ~1e-16
    between builds (seen on logit), which is a toolchain fact, not a trainer bug."""
    from src.ml.make_synthetic import make_dataset, write_dataset_csv
    df = make_dataset(n_features=5, seed=11, start_month="2017-01", end_month="2023-12")
    write_dataset_csv(df, work / "data.csv")
    write(work / "cfg.txt", config_text(**SYNTH_CONFIGS[name]))
    outputs = {}
    for b in BUILDS:
        args = ["walkforward", "--data", work / "data.csv", "--config", work / "cfg.txt",
                "--out", work / f"p_{b}.csv", "--coefs", work / f"c_{b}.csv"]
        code, err = run(binaries[b], args)
        assert_clean(code, err, "ok", f"{b}/{name}")
        outputs[b] = (work / f"p_{b}.csv").read_text()
    atol = 0 if name == "gbm" else 1e-12
    _assert_preds_close(outputs["release"], outputs["debug"], atol)
    _assert_preds_close(outputs["release"], outputs["ubsan"], atol)


def test_thread_count_does_not_change_results(binaries, work):
    """Spec section 0: results identical for any thread count."""
    write(work / "data.csv", dataset_text(n=60, p=4))
    texts = []
    for t in (1, 6):
        write(work / "cfg.txt", config_text(model="gbm", gbm_n_trees=10, n_threads=t))
        code, err = run(binaries["release"], ["walkforward", "--data", work / "data.csv", "--config",
                                               work / "cfg.txt", "--out", work / f"p{t}.csv"])
        assert_clean(code, err, "ok", f"threads={t}")
        texts.append((work / f"p{t}.csv").read_text())
    assert texts[0] == texts[1]


@pytest.mark.parametrize("build", BUILDS)
def test_synthetic_stats_all_builds(binaries, work, build):
    s = write(work / "s.csv", SERIES)
    m = write(work / "m.csv", MATRIX)
    x, y = write(work / "x.csv", XS), write(work / "y.csv", YS)
    for args in (["bootstrap", "--series", s, "--block", 5, "--reps", 50, "--seed", 7, "--out", work / "b.csv"],
                 ["pbo", "--matrix", m, "--S", 8, "--out", work / "pbo.csv"],
                 ["permtest", "--x", x, "--y", y, "--reps", 50, "--seed", 7, "--out", work / "pt.csv"]):
        code, err = run(binaries[build], args)
        assert_clean(code, err, "ok", f"{build}/{args[0]}")


# ======================================================= 2. adversarial walkforward inputs
BOM = b"\xef\xbb\xbf"
WF_CASES = {
    # name: (data, config, expected)
    "empty_file": (b"", config_text(), "error"),
    "header_only": ("row_id,decision_ts,target_end,y,f0\n", config_text(), "ok"),
    "ragged_row": ("row_id,decision_ts,target_end,y,f0\n0,2020-01-01,2020-01-20,1.0\n", config_text(), "error"),
    "non_numeric_cell": ("row_id,decision_ts,target_end,y,f0\n0,2020-01-01,2020-01-20,1.0,abc\n",
                         config_text(), "error"),
    "huge_values_1e300": (dataset_text(big=1e300), config_text(), "ok"),
    "huge_values_gbm": (dataset_text(big=1.7e308), config_text(model="gbm", gbm_n_trees=5), "ok"),
    "all_nan_feature": (dataset_text(allnan_col=2), config_text(), "ok"),
    "all_nan_feature_gbm": (dataset_text(allnan_col=2), config_text(model="gbm", gbm_n_trees=5), "ok"),
    "n_less_than_p": (dataset_text(n=20, p=30), config_text(min_train=5), "ok"),
    "n_less_than_p_lambda0": (dataset_text(n=20, p=30), config_text(min_train=5, **{"lambda": 0}), "ok"),
    "n_equals_min_train": (dataset_text(n=20), config_text(min_train=18), "ok"),
    "unsorted_dates": ("row_id,decision_ts,target_end,y,f0\n0,2020-02-01,2020-02-20,1,1\n"
                       "1,2020-01-01,2020-01-20,1,2\n", config_text(), "error"),
    "crlf_line_endings": (dataset_text(eol="\r\n"), config_text(), "ok"),
    "utf8_bom": (BOM + dataset_text().encode(), config_text(), "error"),  # clean header error is fine
    "logit_n_less_than_p": (dataset_text(n=20, p=30), config_text(model="logit", min_train=5), "ok"),
    "enet_huge": (dataset_text(big=1e300), config_text(model="enet"), "ok"),
    "negative_max_depth": (dataset_text(), config_text(model="gbm", gbm_max_depth=-1, gbm_min_leaf=1,
                                                       gbm_n_trees=2), "ok"),
    "inner_folds_minus2": (dataset_text(), config_text(inner_cv=1, inner_folds=-2), "ok"),
    # ---- config values that currently CRASH the C++ binary (real defects) ----
    # gbm_min_leaf=0 -> build_node() reads order[c-1] with c=0 (index -1): out-of-bounds.
    "gbm_min_leaf_zero": (dataset_text(), config_text(model="gbm", gbm_min_leaf=0, gbm_n_trees=3), "no_crash"),
    "gbm_min_leaf_negative": (dataset_text(), config_text(model="gbm", gbm_min_leaf=-1, gbm_n_trees=3), "no_crash"),
    # inner_folds=-1 -> K = 0 -> integer division n / K by zero in select_lambda_inner_cv().
    "inner_folds_minus1": (dataset_text(), config_text(inner_cv=1, inner_folds=-1), "no_crash"),
}


@pytest.mark.parametrize("build", BUILDS)
@pytest.mark.parametrize("case", list(WF_CASES))
def test_walkforward_adversarial(binaries, work, case, build):
    data, cfg, expect = WF_CASES[case]
    code, err = run(binaries[build], walkforward_args(work, data, cfg))
    if expect == "no_crash":
        # Either a clean rejection (preferred) or a clean run -- never a crash.
        assert code in (0, 1), (f"CRASH ({build}/{case}): exit code {hex(code & 0xFFFFFFFF)}; "
                                f"stderr={err[-300:]!r}")
    else:
        assert_clean(code, err, expect, f"{build}/{case}")


def _read_csv_rows(path):
    return [line.split(",") for line in path.read_text().splitlines()]


def test_crlf_gives_same_numbers_as_lf(binaries, work):
    outs = []
    for eol in ("\n", "\r\n"):
        code, err = run(binaries["release"], walkforward_args(work, dataset_text(eol=eol), config_text()))
        assert_clean(code, err, "ok", repr(eol))
        outs.append((work / "preds.csv").read_text())
    assert outs[0] == outs[1]


def test_all_nan_feature_is_dropped(binaries, work):
    code, err = run(binaries["release"], walkforward_args(work, dataset_text(allnan_col=2), config_text()))
    assert_clean(code, err, "ok", "all-NaN")
    preds = _read_csv_rows(work / "preds.csv")
    coefs = _read_csv_rows(work / "coefs.csv")
    ok_rows = [i for i, r in enumerate(preds) if r[-1] == "ok"]
    assert ok_rows
    for i in ok_rows:
        assert preds[i][6] == "2"            # n_features_used excludes the all-NaN column
        assert float(coefs[i][2 + 2]) == 0.0  # its coefficient is exactly 0


def test_n_equals_min_train_boundary(binaries, work):
    code, err = run(binaries["release"], walkforward_args(work, dataset_text(n=20), config_text(min_train=18)))
    assert_clean(code, err, "ok", "n==min_train")
    for r in _read_csv_rows(work / "preds.csv")[1:]:
        n_train, status = int(r[2]), r[-1]
        assert status == ("ok" if n_train >= 18 else "too_few")


def test_ridge_lambda0_n_less_than_p_reports_fail(binaries, work):
    """Singular X'X with lambda=0 must be reported as status=fail, not garbage numbers."""
    code, err = run(binaries["release"], walkforward_args(work, dataset_text(n=20, p=30),
                                                            config_text(min_train=5, **{"lambda": 0})))
    assert_clean(code, err, "ok", "lambda0")
    rows = _read_csv_rows(work / "preds.csv")[1:]
    fitted = [r for r in rows if r[-1] != "too_few"]
    assert fitted and all(r[-1] == "fail" and r[3] == "nan" for r in fitted)


def test_coefs_csv_is_never_ragged_when_training_set_is_empty(binaries, work):
    """min_train=0 lets a row be fitted on ZERO training rows. coefs.csv must still have
    one cell per header column (row_id, b0, every feature) on every line.
    DEFECT: fit_ridge/fit_enet take p from Xs[0].size(), so with n=0 they return an
    EMPTY coef vector and the C++ writes the 2-cell row '0,nan' under a 5-column header."""
    code, err = run(binaries["release"], walkforward_args(work, dataset_text(p=3), config_text(min_train=0)))
    assert_clean(code, err, "ok", "min_train=0")
    rows = _read_csv_rows(work / "coefs.csv")
    widths = {len(r) for r in rows}
    assert widths == {len(rows[0])}, f"ragged coefs.csv; first lines: {rows[:3]}"


def test_inner_cv_with_no_evaluable_fold_falls_back_to_config_lambda(binaries, work):
    """When no inner fold can be evaluated, select_lambda_inner_cv()'s own comment says it
    falls back to cfg.lambda (and the Python reference returns cfg.lam).
    DEFECT: every candidate scores +inf, and the tie rule 'inf == inf && lambda > best'
    makes the C++ pick the LARGEST grid value, so the fallback branch is dead code and
    the two trainers disagree (C++ lambda_used=100, Python 1.0)."""
    code, err = run(binaries["release"], walkforward_args(
        work, dataset_text(), config_text(inner_cv=1, inner_folds=0, **{"lambda": 1.0})))
    assert_clean(code, err, "ok", "inner_folds=0")
    used = {r[5] for r in _read_csv_rows(work / "preds.csv")[1:] if r[-1] == "ok"}
    assert used == {"1"}, f"lambda_used values: {used}"


# ================================================================ 3. adversarial stats inputs
def _stats_cases(work):
    s = write(work / "s.csv", SERIES)
    m = write(work / "m.csv", MATRIX)
    x, y = write(work / "x.csv", XS), write(work / "y.csv", YS)
    out = work / "o.csv"
    bs = lambda series, L, B, seed=1: ["bootstrap", "--series", series, "--block", L, "--reps", B,
                                      "--seed", seed, "--out", out]
    return {
        "bs_ok": (bs(s, 5, 20), "ok"),
        "bs_B_zero": (bs(s, 5, 0), "error"),
        "bs_L_gt_n": (bs(s, 61, 10), "error"),
        "bs_L_zero": (bs(s, 0, 10), "error"),
        "bs_negative_seed": (bs(s, 5, 5, -1), "ok"),
        "bs_empty_file": (bs(write(work / "e.csv", b""), 5, 5), "error"),
        "bs_header_only": (bs(write(work / "h.csv", "r\n"), 1, 5), "error"),
        "bs_huge_values": (bs(write(work / "hv.csv", "r\n1e300\n-1e300\n1e300\n"), 1, 5), "ok"),
        "bs_crlf": (bs(write(work / "cr.csv", SERIES.replace("\n", "\r\n")), 5, 5), "ok"),
        "bs_bom": (bs(write(work / "bom.csv", BOM + SERIES.encode()), 5, 5), "ok"),
        "bs_non_numeric": (bs(write(work / "nn.csv", "r\n1\nx\n"), 1, 5), "error"),
        "bs_reps_absurd": (bs(s, 5, 10 ** 15), "error"),
        "pbo_ok": (["pbo", "--matrix", m, "--S", 8, "--out", out], "ok"),
        "pbo_S_gt_T": (["pbo", "--matrix", m, "--S", 42, "--out", out], "error"),
        "pbo_S_odd": (["pbo", "--matrix", m, "--S", 7, "--out", out], "error"),
        "pbo_S_negative": (["pbo", "--matrix", m, "--S", -2, "--out", out], "error"),
        # DEFECT: S=0 passes the 'even' and 'S > T' checks, then T % S divides by zero.
        "pbo_S_zero": (["pbo", "--matrix", m, "--S", 0, "--out", out], "error"),
        "pbo_ragged": (["pbo", "--matrix", write(work / "mr.csv", "a,b\n1,2\n3\n"), "--S", 2, "--out", out], "error"),
        "pbo_empty": (["pbo", "--matrix", write(work / "me.csv", b""), "--S", 2, "--out", out], "error"),
        "pbo_header_only": (["pbo", "--matrix", write(work / "mh.csv", "a,b\n"), "--S", 2, "--out", out], "error"),
        "pbo_constant": (["pbo", "--matrix", write(work / "mc.csv", "a,b\n" + "1,1\n" * 8), "--S", 4,
                          "--out", out], "ok"),
        "pbo_crlf": (["pbo", "--matrix", write(work / "mcr.csv", MATRIX.replace("\n", "\r\n")), "--S", 8,
                      "--out", out], "ok"),
        "pt_ok": (["permtest", "--x", x, "--y", y, "--reps", 30, "--seed", 3, "--out", out], "ok"),
        "pt_B_zero": (["permtest", "--x", x, "--y", y, "--reps", 0, "--seed", 3, "--out", out], "error"),
        "pt_len_mismatch": (["permtest", "--x", x, "--y", write(work / "y1.csv", "y\n1\n"), "--reps", 5,
                             "--seed", 3, "--out", out], "error"),
        "pt_constant_y": (["permtest", "--x", x, "--y", write(work / "yc.csv", "y\n" + "1\n" * 30), "--reps", 5,
                           "--seed", 3, "--out", out], "ok"),
        "pt_all_nan": (["permtest", "--x", write(work / "xn.csv", "x\n" + "\n" * 30), "--y", y, "--reps", 5,
                        "--seed", 3, "--out", out], "error"),
        "cli_no_args": ([], "error_usage"),
        "cli_bad_subcommand": (["frob"], "error"),
        "cli_flag_without_value": (["bootstrap", "--series"], "error"),
        "cli_missing_file": (bs(work / "nope.csv", 1, 1), "error"),
        "cli_bad_out_dir": (["bootstrap", "--series", s, "--block", 1, "--reps", 1, "--seed", 1,
                             "--out", work / "no_such_dir" / "o.csv"], "error"),
    }


STATS_CASE_NAMES = ["bs_ok", "bs_B_zero", "bs_L_gt_n", "bs_L_zero", "bs_negative_seed", "bs_empty_file",
                    "bs_header_only", "bs_huge_values", "bs_crlf", "bs_bom", "bs_non_numeric", "bs_reps_absurd",
                    "pbo_ok", "pbo_S_gt_T", "pbo_S_odd", "pbo_S_negative", "pbo_S_zero", "pbo_ragged",
                    "pbo_empty", "pbo_header_only", "pbo_constant", "pbo_crlf", "pt_ok", "pt_B_zero",
                    "pt_len_mismatch", "pt_constant_y", "pt_all_nan", "cli_no_args", "cli_bad_subcommand",
                    "cli_flag_without_value", "cli_missing_file", "cli_bad_out_dir"]


@pytest.mark.parametrize("build", BUILDS)
@pytest.mark.parametrize("case", STATS_CASE_NAMES)
def test_stats_and_cli_adversarial(binaries, work, case, build):
    args, expect = _stats_cases(work)[case]
    code, err = run(binaries[build], args)
    if expect == "error_usage":
        assert code == 1 and "Usage" in err, f"{build}/{case}: {code} {err[-200:]!r}"
    else:
        assert_clean(code, err, expect, f"{build}/{case}")


def test_stats_crlf_and_bom_series_give_identical_results(binaries, work):
    outs = []
    for name, content in (("lf", SERIES.encode()), ("crlf", SERIES.replace("\n", "\r\n").encode()),
                          ("bom", BOM + SERIES.encode())):
        s = write(work / f"{name}.csv", content)
        code, err = run(binaries["release"], ["bootstrap", "--series", s, "--block", 5, "--reps", 20,
                                               "--seed", 9, "--out", work / f"o_{name}.csv"])
        assert_clean(code, err, "ok", name)
        outs.append((work / f"o_{name}.csv").read_text())
    assert outs[0] == outs[1] == outs[2]


# =====================================================================================
# ROUND 2 -- second independent C++-safety pass
# =====================================================================================
import sys  # noqa: E402  (kept next to the round-2 code that needs it)

PY_TRAINER = [sys.executable, "-m", "src.ml.trainer_py"]


def run_py(args):
    """Runs the PYTHON reference trainer with the same CLI; returns (exit_code, stderr)."""
    r = subprocess.run([*PY_TRAINER, *map(str, args)], capture_output=True, text=True,
                       timeout=TIMEOUT_S * 3, cwd=str(ROOT))
    return r.returncode, r.stderr


# ------------------------------------------------------------- 4. build / static checks
VCVARS = Path("C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Auxiliary/Build/vcvars64.bat")
ASAN_EXE = CPP_DIR / "build_asan" / "ml_trainer_asan.exe"


@pytest.fixture(scope="session")
def asan_exe():
    """Builds the MSVC AddressSanitizer binary with the project's own build_msvc_asan.bat.
    Plain words: if Visual Studio cannot compile on this machine (the Windows SDK, which
    holds math.h/float.h/kernel32.lib, is not installed), there is simply no ASan binary
    to test -- we SKIP with the compiler's own message rather than pretend it passed."""
    if os.name != "nt" or not VCVARS.exists():
        pytest.skip("MSVC (vcvars64.bat) not installed")
    r = subprocess.run(["cmd", "/c", str(CPP_DIR / "build_msvc_asan.bat")], capture_output=True,
                       text=True, timeout=900, cwd=str(CPP_DIR))
    if r.returncode != 0:
        missing = [ln.strip() for ln in r.stdout.splitlines() if "C1083" in ln][:1]
        pytest.skip(f"MSVC ASan build impossible on this machine: {missing or r.stdout[-300:]}")
    return ASAN_EXE


def test_msvc_asan_build_runs_synthetic_and_adversarial_inputs(asan_exe, work):
    """Only runs if the ASan build succeeded: every input must exit 0/1, never an ASan report."""
    cases = [(dataset_text(), config_text(model=m), "ok") for m in ("ridge", "enet", "logit", "gbm")]
    cases += [(v[0], v[1], v[2]) for v in WF_CASES.values()]
    cases += [(v[0], v[1], v[2]) for v in WF_CASES_R2.values()]
    for data, cfg, expect in cases:
        code, err = run(asan_exe, walkforward_args(work, data, cfg))
        assert "AddressSanitizer" not in err, err[-1500:]
        assert code in (0, 1), f"CRASH under ASan: {hex(code & 0xFFFFFFFF)} {err[-500:]!r}"


def test_strict_warnings_are_clean():
    """-Wall -Wextra -Wpedantic -Wconversion must print zero warnings (only -Wsign-conversion,
    i.e. 'int used as a vector index', is left out: it is pure noise in this code base)."""
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not on PATH")
    srcs = sorted(str(p) for p in SRC_DIR.glob("*.cpp"))
    r = subprocess.run([gxx, "-std=c++17", "-fopenmp", "-fsyntax-only", "-Wall", "-Wextra", "-Wpedantic",
                        "-Wconversion", "-Wshadow", "-Wnull-dereference", "-Wduplicated-cond",
                        "-Wlogical-op", *srcs], capture_output=True, text=True, timeout=900)
    assert r.returncode == 0 and "warning:" not in r.stderr, r.stderr[-3000:]


CLANG_TIDY = Path("C:/Program Files (x86)/JetBrains/CLion 2024.2.0.1/bin/clang/win/x64/clang-tidy.exe")
# Left out on purpose (style, not bugs):
#   bugprone-easily-swappable-parameters        every f(x, y) pair trips it
#   performance-inefficient-string-concatenation only in error-message paths
#   cert-err33-c                                the one hit is snprintf("%.17g") into a
#                                               64-byte buffer (output is at most ~24 chars)
TIDY_CHECKS = ("-*,bugprone-*,cert-*,performance-*,readability-misleading-indentation,"
               "readability-suspicious-call-argument,readability-container-size-empty,"
               "-bugprone-easily-swappable-parameters,-performance-inefficient-string-concatenation,"
               "-cert-err33-c")


def test_clang_tidy_bug_finding_checks_are_clean():
    gxx = shutil.which("g++")
    if not CLANG_TIDY.exists() or gxx is None:
        pytest.skip("clang-tidy / MinGW not found")
    mingw = Path(gxx).parent.parent
    gcc_lib = mingw / "lib" / "gcc" / "x86_64-w64-mingw32" / "13.1.0"
    if not gcc_lib.exists():
        pytest.skip(f"unexpected MinGW layout: {gcc_lib}")
    inc = []
    for d in (gcc_lib / "include" / "c++", gcc_lib / "include" / "c++" / "x86_64-w64-mingw32",
              gcc_lib / "include" / "c++" / "backward", mingw / "x86_64-w64-mingw32" / "include",
              gcc_lib / "include"):
        inc += ["-isystem", str(d)]
    srcs = sorted(str(p) for p in SRC_DIR.glob("*.cpp"))
    r = subprocess.run([str(CLANG_TIDY), f"-checks={TIDY_CHECKS}", "-header-filter=.*ml_trainer.*", *srcs,
                        "--", "-std=c++17", "--target=x86_64-w64-mingw32", "-nostdinc++", "-fopenmp", *inc],
                       capture_output=True, text=True, timeout=900)
    text = r.stdout + r.stderr
    assert "error:" not in text, text[-3000:]          # it must actually have compiled everything
    hits = [ln for ln in text.splitlines() if "warning:" in ln]
    assert not hits, "\n".join(hits[:40])


# --------------------------------------------------- 5. more adversarial inputs (all builds)
def _daily_rows(n, y_of, feat_of=None):
    """n rows on consecutive days in 2020 (decision_ts == target_end, so each row's target is
    realized the day it is decided and becomes trainable for every LATER row)."""
    import datetime as dt
    out = []
    for i in range(n):
        d = dt.date(2020, 1, 1) + dt.timedelta(days=i)
        tail = "" if feat_of is None else "," + feat_of(i)
        out.append(f"{i},{d},{d},{y_of(i)}{tail}\n")
    return "".join(out)


WF_CASES_R2 = {
    # name: (data, config, expected)  -- expected: ok / error / no_crash
    # Text that overflows a double ('1e999') becomes +-inf via strtod (no range check).
    "feature_overflow_text_gbm": ("row_id,decision_ts,target_end,y,f0\n" + _daily_rows(
        40, lambda i: i % 3, lambda i: "1e999" if i % 4 == 0 else "-1e999" if i % 4 == 1 else str(i)),
        config_text(model="gbm", gbm_n_trees=3, min_train=5), "ok"),
    "feature_inf_ridge": ("row_id,decision_ts,target_end,y,f0\n" + _daily_rows(
        40, lambda i: i % 3, lambda i: "inf" if i % 5 == 0 else str(i)), config_text(min_train=5), "ok"),
    "y_inf_logit": ("row_id,decision_ts,target_end,y,f0\n" + _daily_rows(
        40, lambda i: "-inf" if i % 6 == 0 else (i % 3) - 1, lambda i: str(i % 7)),
        config_text(model="logit", min_train=5), "ok"),
    "no_feature_columns_gbm": ("row_id,decision_ts,target_end,y\n" + _daily_rows(25, lambda i: i % 5),
                               config_text(model="gbm", gbm_n_trees=3, min_train=3), "ok"),
    "no_feature_columns_logit": ("row_id,decision_ts,target_end,y\n" + _daily_rows(25, lambda i: (i % 5) - 2),
                                 config_text(model="logit", min_train=3), "ok"),
    "min_train_zero_gbm": (dataset_text(), config_text(model="gbm", min_train=0, gbm_n_trees=3), "ok"),
    "min_train_zero_logit": (dataset_text(), config_text(model="logit", min_train=0), "ok"),
    "min_train_zero_enet_inner_cv": (dataset_text(), config_text(model="enet", min_train=0, inner_cv=1), "ok"),
    "inner_folds_bigger_than_n": (dataset_text(), config_text(inner_cv=1, inner_folds=500), "ok"),
    "many_threads": (dataset_text(), config_text(n_threads=256), "ok"),
    "lambda_grid_garbage": (dataset_text(), config_text(inner_cv=1, lambda_grid="1,,x"), "error"),
    "unknown_model": (dataset_text(), config_text(model="xgboost"), "error"),
    "bad_date": ("row_id,decision_ts,target_end,y,f0\n0,2020-1-01,2020-01-20,1,1\n", config_text(), "error"),
    "y_without_target_end": ("row_id,decision_ts,target_end,y,f0\n0,2020-01-01,,1,1\n", config_text(), "error"),
    # ---- REAL DEFECTS (fail today) ----
    # inner_folds = INT_MAX: K = inner_folds + 1 overflows int (UB), chunk_start gets size 1,
    # then the fold loop reads chunk_start[1], chunk_start[2], ... -> out-of-bounds read
    # (release: 0xC0000005 access violation; debug: _GLIBCXX_DEBUG abort; ubsan: trap).
    "inner_folds_int_max": (dataset_text(), config_text(inner_cv=1, inner_folds=2147483647), "no_crash"),
    # gbm_min_leaf = 1.5e9: `n < 2 * min_leaf` in gbm.cpp build_node is signed int overflow
    # (UB). Release happens to survive, the UBSan build traps.
    "gbm_min_leaf_huge": (dataset_text(), config_text(model="gbm", gbm_min_leaf=1500000000, gbm_n_trees=2),
                          "no_crash"),
}


@pytest.mark.parametrize("build", BUILDS)
@pytest.mark.parametrize("case", list(WF_CASES_R2))
def test_walkforward_adversarial_round2(binaries, work, case, build):
    data, cfg, expect = WF_CASES_R2[case]
    code, err = run(binaries[build], walkforward_args(work, data, cfg))
    if expect == "no_crash":
        assert code in (0, 1), (f"CRASH ({build}/{case}): exit code {hex(code & 0xFFFFFFFF)}; "
                                f"stderr={err[-300:]!r}")
    else:
        assert_clean(code, err, expect, f"{build}/{case}")


def test_walkforward_inf_feature_values_in_gbm_all_builds_agree(binaries, work):
    """+-inf features make sd = NaN -> standardized values NaN -> gbm sorts NaN keys. That is
    formally a broken ordering for std::stable_sort; it must at least not crash and must not
    depend on the build (debug vs release)."""
    data = "row_id,decision_ts,target_end,y,f0,f1\n" + _daily_rows(
        40, lambda i: (i * 7) % 11 - 5, lambda i: ("inf" if i % 6 == 0 else "-inf" if i % 6 == 3 else str(i % 9))
        + "," + str((i * 3) % 7))
    write(work / "data.csv", data)
    write(work / "cfg.txt", config_text(model="gbm", gbm_n_trees=4, min_train=5))
    texts = []
    for b in BUILDS:
        code, err = run(binaries[b], ["walkforward", "--data", work / "data.csv", "--config", work / "cfg.txt",
                                      "--out", work / f"p_{b}.csv"])
        assert_clean(code, err, "ok", b)
        texts.append((work / f"p_{b}.csv").read_text())
    assert texts[0] == texts[1] == texts[2]


def _status_counts(path):
    st = [r.split(",")[-1] for r in path.read_text().splitlines()[1:]]
    return {s: st.count(s) for s in set(st)}


@pytest.mark.parametrize("key,value", [("min_train", 4294967296),       # 2^32   -> becomes 0
                                       ("embargo_days", 4294967301),    # 2^32+5 -> becomes 5
                                       ("gbm_n_trees", 4294967297)])    # 2^32+1 -> becomes 1
def test_config_integers_outside_int_range_are_not_silently_wrapped(binaries, work, key, value):
    """DEFECT: config.cpp does `static_cast<int>(parse_int_strict(...))`, so a value that does not
    fit in a 32-bit int silently wraps (min_train=4294967296 -> 0: every row 'ok', even rows
    trained on 0 samples; embargo_days=2^32+5 -> 5). Python's int() keeps the real value
    (min_train=2^32 -> every row 'too_few'). Expected: a clean 'Error:' OR the same
    statuses as the Python reference -- never a silently different configuration."""
    model = "gbm" if key == "gbm_n_trees" else "ridge"
    cfg = config_text(model=model, **{key: value})
    if key == "gbm_n_trees":
        # Comparing 2^32+1 trees against Python is impossible (it would never finish);
        # the only acceptable C++ behaviour is a clean rejection.
        code, err = run(binaries["release"], walkforward_args(work, dataset_text(), cfg, coefs=False))
        assert code == 1 and "Error:" in err, f"gbm_n_trees={value} silently accepted (exit {code})"
        return
    code, err = run(binaries["release"], walkforward_args(work, dataset_text(), cfg))
    assert code in (0, 1), f"CRASH: {hex(code & 0xFFFFFFFF)}"
    if code == 1:
        return  # clean rejection is fine
    cpp = _status_counts(work / "preds.csv")
    pcode, perr = run_py(["walkforward", "--data", work / "data.csv", "--config", work / "cfg.txt",
                          "--out", work / "py_preds.csv", "--coefs", work / "py_coefs.csv"])
    assert pcode == 0, perr[-500:]
    py = _status_counts(work / "py_preds.csv")
    assert cpp == py, f"{key}={value}: C++ statuses {cpp} vs Python {py}"


def test_bootstrap_with_infinite_returns_matches_python_or_is_rejected(binaries, work):
    """DEFECT (undefined behaviour + wrong output): a series holding both 'inf' and '-inf'
    (strtod accepts both; the NaN check does not catch them) gives some resamples a mean of
    inf + -inf = NaN. quantile_linear() then std::sort()s a vector containing NaN -- that
    breaks std::sort's strict-weak-ordering precondition (UB) and in practice returns a
    NON-MONOTONE quantile column mixing nan and numbers (seen: q0.025..0.25 = nan,
    q0.5 = -0.14, q0.75 = 0.058, q0.9 = nan, q0.975 = 0.15). numpy's np.quantile returns nan
    for every level. Expected: a clean 'Error:' (like a missing value) OR the same summary
    file as the Python reference."""
    vals = ["inf", "-inf"] + ["%.6f" % v for v in np.random.default_rng(1).normal(size=40)]
    s = write(work / "s.csv", "r\n" + "\n".join(vals) + "\n")
    args = ["bootstrap", "--series", s, "--block", 3, "--reps", 200, "--seed", 1]
    code, err = run(binaries["release"], [*args, "--out", work / "cpp.csv"])
    assert code in (0, 1), f"CRASH: {hex(code & 0xFFFFFFFF)}"
    if code == 1:
        return
    pcode, perr = run_py([*args, "--out", work / "py.csv"])
    assert pcode == 0, perr[-500:]
    cpp_q = [r.split(",")[1] for r in (work / "cpp_summary.csv").read_text().splitlines()[1:]]
    py_q = [r.split(",")[1] for r in (work / "py_summary.csv").read_text().splitlines()[1:]]
    assert cpp_q == py_q, f"mean quantiles differ:\n C++ {cpp_q}\n Py  {py_q}"


STATS_R2 = {
    # name: (function(work_dir, series_path) -> CLI args without --out, expected)
    "bs_block_equals_n": (lambda w, s: ["bootstrap", "--series", s, "--block", 60, "--reps", 5, "--seed", 1], "ok"),
    "bs_seed_max_u64": (lambda w, s: ["bootstrap", "--series", s, "--block", 5, "--reps", 5,
                                      "--seed", 2 ** 64 - 1], "ok"),
    "bs_seed_min_i64": (lambda w, s: ["bootstrap", "--series", s, "--block", 5, "--reps", 5,
                                      "--seed", -(2 ** 63)], "ok"),
    # any whole number is a seed, only its low 64 bits count (spec section 8; Python always did this)
    "bs_seed_2_64": (lambda w, s: ["bootstrap", "--series", s, "--block", 5, "--reps", 5,
                                   "--seed", 2 ** 64], "ok"),
    "bs_seed_garbage": (lambda w, s: ["bootstrap", "--series", s, "--block", 5, "--reps", 5,
                                      "--seed", "12abc"], "error"),
    "bs_reps_negative": (lambda w, s: ["bootstrap", "--series", s, "--block", 5, "--reps", -3, "--seed", 1],
                         "error"),
    "bs_block_overflow_text": (lambda w, s: ["bootstrap", "--series", s, "--block", "99999999999999999999",
                                             "--reps", 5, "--seed", 1], "error"),
    # A series file ending in extra blank lines: each blank line is a NaN -> clean error.
    "bs_trailing_blank_lines": (lambda w, s: ["bootstrap", "--series",
                                              write(w / "tb.csv", "r\n1\n2\n3\n\n\n"), "--block", 1,
                                              "--reps", 5, "--seed", 1], "error"),
    "bs_inf_only": (lambda w, s: ["bootstrap", "--series", write(w / "inf.csv", "r\ninf\n1\n2\n"),
                                  "--block", 1, "--reps", 5, "--seed", 1], "no_crash"),
    "pbo_S2_T2": (lambda w, s: ["pbo", "--matrix", write(w / "m2.csv", "a,b\n1,2\n3,4\n"), "--S", 2], "ok"),
    "pbo_single_strategy": (lambda w, s: ["pbo", "--matrix", write(w / "m1.csv", "a\n" + "".join(
        f"{(i * 7) % 5 - 2}\n" for i in range(16))), "--S", 4], "ok"),
    "pbo_inf_cells": (lambda w, s: ["pbo", "--matrix", write(w / "mi.csv", "a,b\n" + "".join(
        f"{'inf' if i % 3 == 0 else i},{'-inf' if i % 5 == 0 else -i}\n" for i in range(16))), "--S", 4],
                      "no_crash"),
    "pbo_S_overflow_text": (lambda w, s: ["pbo", "--matrix", write(w / "mo.csv", "a,b\n1,2\n3,4\n"),
                                          "--S", "99999999999999999999"], "error"),
    "pt_n_equals_2": (lambda w, s: ["permtest", "--x", write(w / "x2.csv", "x\n1\n2\n"),
                                    "--y", write(w / "y2.csv", "y\n3\n5\n"), "--reps", 10, "--seed", 1], "ok"),
    "pt_inf_values": (lambda w, s: ["permtest", "--x", write(w / "xi.csv", "x\ninf\n1\n2\n3\n"),
                                    "--y", write(w / "yi.csv", "y\n1\n-inf\n2\n3\n"), "--reps", 10, "--seed", 1],
                      "no_crash"),
    "pt_reps_large": (lambda w, s: ["permtest", "--x", write(w / "xl.csv", XS), "--y", write(w / "yl.csv", YS),
                                    "--reps", 100000, "--seed", 1], "ok"),
    "cli_out_is_directory": (lambda w, s: ["bootstrap", "--series", s, "--block", 5, "--reps", 5, "--seed", 1,
                                           "--out", w], "error"),
}


@pytest.mark.parametrize("build", BUILDS)
@pytest.mark.parametrize("case", list(STATS_R2))
def test_stats_adversarial_round2(binaries, work, case, build):
    builder, expect = STATS_R2[case]
    s = write(work / "s.csv", SERIES)
    args = builder(work, s)
    if "--out" not in args:
        args += ["--out", work / "o.csv"]
    code, err = run(binaries[build], args)
    if expect == "no_crash":
        assert code in (0, 1), f"CRASH ({build}/{case}): {hex(code & 0xFFFFFFFF)} {err[-300:]!r}"
    else:
        assert_clean(code, err, expect, f"{build}/{case}")


# ------------------------------------------- 6. known lower-severity quirks (documented)
# (fixed in both trainers -- the strict xfail marker was removed) A config with a UTF-8 BOM (PowerShell 5.1 Out-File
# default) silently lost its FIRST key.
def test_config_with_utf8_bom_does_not_silently_drop_first_key(binaries, work):
    write(work / "data.csv", dataset_text())
    write(work / "cfg.txt", BOM + b"lambda=5\nmodel=ridge\nmin_train=12\n")
    code, err = run(binaries["release"], ["walkforward", "--data", work / "data.csv", "--config",
                                          work / "cfg.txt", "--out", work / "p.csv"])
    assert code in (0, 1)
    if code == 0:
        used = {r.split(",")[5] for r in (work / "p.csv").read_text().splitlines()[1:] if r.endswith(",ok")}
        assert used == {"5"}, f"lambda=5 was ignored, lambda_used={used}"


def test_headerless_series_is_read_the_same_as_python(binaries, work):
    """ROUND 3 update: spec section 9 made BOTH trainers always skip line 0 as the header, so a
    header-less file now loses its first value in both -- identically. (The old strict-xfail
    version kept 'failing' only because it compared TEXT: C++ prints %.17g
    ('-0.40089244827586201') and Python prints repr() ('-0.400892448275862') -- the same double.)
    Compare the parsed NUMBERS instead, exactly."""
    s = write(work / "s.csv", "\n".join("%.6f" % v for v in np.random.default_rng(5).normal(size=30)) + "\n")
    args = ["bootstrap", "--series", s, "--block", 3, "--reps", 20, "--seed", 4]
    code, err = run(binaries["release"], [*args, "--out", work / "c.csv"])
    pcode, perr = run_py([*args, "--out", work / "p.csv"])
    assert code == pcode == 0, (err[-300:], perr[-300:])
    assert _float_table(work / "c.csv") == _float_table(work / "p.csv")


def _float_table(path):
    """Reads one of our CSV outputs as a list of rows of floats (header dropped). Python's
    float() is exact (correctly rounded), so '%.17g' text and repr() text of the same double
    give equal floats -- that is how two differently-printed files are compared exactly."""
    return [[float(c) for c in line.split(",")] for line in path.read_text().splitlines()[1:]]


# (fixed in C++ -- the strict xfail marker was removed) strtod accepts hex floats ('0x10' = 16); Python float() rejects them.
def test_hex_float_cell_is_rejected_like_python(binaries, work):
    data = "row_id,decision_ts,target_end,y,f0\n0,2020-01-01,2020-01-20,1.0,0x10\n"
    code, err = run(binaries["release"], walkforward_args(work, data, config_text()))
    assert code == 1 and "Error:" in err


# =====================================================================================
# ROUND 3 -- third independent C++-safety pass
# =====================================================================================
import ctypes  # noqa: E402
import time  # noqa: E402


# ------------------------------------------------------- 7. "memory cap" process runner
class _IoCounters(ctypes.Structure):
    _fields_ = [(n, ctypes.c_ulonglong) for n in ("r", "w", "o", "rb", "wb", "ob")]


class _BasicLimits(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", ctypes.c_uint32), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", ctypes.c_uint32),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", ctypes.c_uint32),
                ("SchedulingClass", ctypes.c_uint32)]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [("Basic", _BasicLimits), ("Io", _IoCounters), ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t)]


def run_capped(exe, args, mem_mb, timeout=TIMEOUT_S):
    """Runs the binary with a HARD memory limit of `mem_mb` MB (Windows Job Object).
    Plain words: Windows lets us put a process in a "job" that is not allowed to use more
    than N MB. Any allocation past that simply fails inside the program (C++ sees
    std::bad_alloc), so a test can safely ask "would this input eat all the RAM?" without
    the machine (which is running other jobs) ever actually running out of memory.
    The process is started SUSPENDED, put in the job, then resumed -- so it cannot
    allocate anything before the limit is in place.
    Returns (exit_code, stderr, seconds, peak_MB)."""
    if os.name != "nt":
        pytest.skip("memory-capped runner is Windows-only")
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    ntdll = ctypes.WinDLL("ntdll")
    k32.CreateJobObjectW.restype = ctypes.c_void_p
    k32.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    k32.QueryInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                              ctypes.c_uint32, ctypes.c_void_p]
    k32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    ntdll.NtResumeProcess.argtypes = [ctypes.c_void_p]
    job = k32.CreateJobObjectW(None, None)
    info = _ExtendedLimits()
    info.Basic.LimitFlags = 0x100 | 0x2000          # PROCESS_MEMORY limit | kill on job close
    info.ProcessMemoryLimit = mem_mb * 1024 * 1024
    assert k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
    t0 = time.time()
    p = subprocess.Popen([str(exe), *map(str, args)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, creationflags=0x4)  # CREATE_SUSPENDED
    try:
        assert k32.AssignProcessToJobObject(job, ctypes.c_void_p(int(p._handle)))
        ntdll.NtResumeProcess(ctypes.c_void_p(int(p._handle)))
        try:
            _, err = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            p.communicate()
            pytest.fail(f"HANG: {Path(exe).name} {args} did not finish in {timeout}s")
        k32.QueryInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info), None)
        return p.returncode, err, time.time() - t0, info.PeakProcessMemoryUsed / 2 ** 20
    finally:
        if p.poll() is None:
            p.kill()
        k32.CloseHandle(job)


def _matrix_text(T, N, seed=2):
    rows = np.random.default_rng(seed).normal(0, 0.01, (T, N))
    return ",".join(f"s{k}" for k in range(N)) + "\n" + "\n".join(
        ",".join("%.17g" % v for v in r) for r in rows) + "\n"


def test_memory_capped_runner_works(binaries, work):
    """Sanity check of run_capped itself: a normal small pbo run fits easily in 64 MB."""
    m = write(work / "m.csv", MATRIX)
    code, err, secs, peak = run_capped(binaries["release"], ["pbo", "--matrix", m, "--S", 8,
                                                             "--out", work / "o.csv"], 64)
    assert code == 0, err
    assert 0 < peak < 64


# ------------------------------------------------------------- 8. real defects (round 3)
@pytest.mark.parametrize("build", ["release", "debug"])
def test_pbo_large_S_is_rejected_up_front_not_by_running_out_of_memory(binaries, work, build):
    """DEFECT (unbounded memory/time). cmd_pbo.cpp checks S > 0, S even and S <= T -- but
    never an upper bound on the NUMBER OF COMBINATIONS C(S, S/2), and generate_combinations()
    materialises every one of them as a std::vector<int> BEFORE doing any work (~108 bytes
    each, measured). So a perfectly legal-looking `--S 40` on a 60-row matrix asks for
    C(40,20) = 1.4e11 combinations (~15 TB). Measured on this machine (60x3 matrix):
        S=24 -> 2.7M combos, 290 MB, 13 s       S=26 -> 10.4M combos, 1.1 GB, 49 s
        S=28 -> 40M combos, ~4.3 GB (more than this machine has free)
        S=40 -> under a 400 MB cap the RELEASE build dies with abort() (exit 3, no message);
                under an 800 MB cap with a stack overflow (0xC00000FD); the debug build
                says 'Error: std::bad_alloc'. Without a cap it would swallow all RAM +
                page file of a machine that is running other jobs.
    (The Python reference also has no bound: it would just run for days.)
    Expected: a clean, immediate 'Error:' naming the limit (e.g. refuse when C(S,S/2)
    exceeds a few million, or S > 24), using almost no memory."""
    m = write(work / "m.csv", _matrix_text(60, 3))
    code, err, secs, peak = run_capped(binaries[build], ["pbo", "--matrix", m, "--S", 40,
                                                         "--out", work / "o.csv"], 512)
    assert code in (0, 1), f"CRASH: exit {hex(code & 0xFFFFFFFF)} after {secs:.1f}s, peak {peak:.0f} MB"
    assert code == 1 and "Error:" in err and "bad_alloc" not in err, (
        f"--S 40 was not refused up front: exit {code}, peak {peak:.0f} MB, {secs:.1f}s, stderr={err[-200:]!r}")
    assert peak < 100, f"used {peak:.0f} MB before refusing"


def test_cr_only_line_endings_dataset_is_not_silently_empty(binaries, work):
    """DEFECT (silent wrong result). A dataset saved with bare '\\r' line endings (classic-Mac
    style; Excel for Mac's 'CSV (Macintosh)' still writes it) is ONE line to std::getline.
    split_csv_line() then throws every '\\r' away, so the whole file becomes one giant HEADER
    (feature names like 'f20,2015-01-01,...' merge) with zero data rows -- and the C++ exits 0
    with an EMPTY preds.csv. The Python reference (csv module, newline='') reads all 48 rows.
    Expected: a clean 'Error:' OR the same 48 rows as Python -- never 'success, 0 rows'."""
    data = dataset_text().replace("\n", "\r")
    code, err = run(binaries["release"], walkforward_args(work, data, config_text()))
    assert code in (0, 1), f"CRASH: {hex(code & 0xFFFFFFFF)}"
    if code == 1:
        assert "Error:" in err
        return
    n_cpp = len((work / "preds.csv").read_text().splitlines()) - 1
    pcode, perr = run_py(["walkforward", "--data", work / "data.csv", "--config", work / "cfg.txt",
                          "--out", work / "py.csv", "--coefs", work / "pyc.csv"])
    assert pcode == 0, perr[-300:]
    n_py = len((work / "py.csv").read_text().splitlines()) - 1
    assert n_cpp == n_py, f"C++ wrote {n_cpp} prediction rows (exit 0), Python {n_py}"


def test_cr_only_series_is_rejected_cleanly(binaries, work):
    """Same '\\r'-only file for a series: C++ gives a clean 'series ... is empty' error
    (Python happens to read it). A clean error is acceptable for the C++ side."""
    s = write(work / "s.csv", "r\r" + "\r".join(str(i % 7) for i in range(30)) + "\r")
    for b in BUILDS:
        code, err = run(binaries[b], ["bootstrap", "--series", s, "--block", 2, "--reps", 3, "--seed", 1,
                                      "--out", work / "o.csv"])
        assert_clean(code, err, "error", b)


# ------------------------------------------- 9. more adversarial inputs (all builds, round 3)
def _deep_chain_rows():
    # y grows geometrically with x, so each best split peels off ONE row: the deepest
    # possible tree (recursion depth ~ hundreds) when gbm_max_depth = -1 (unlimited).
    return "row_id,decision_ts,target_end,y,f0\n" + _daily_rows(300, lambda i: repr(3.0 ** (i / 2 - 75)),
                                                                lambda i: str(i))


WF_CASES_R3 = {
    "nul_byte_in_row_id": (dataset_text().replace("\n1,", "\n1\x00,", 1), config_text(), "ok"),
    "month_zero": ("row_id,decision_ts,target_end,y,f0\n0,2020-00-10,2020-01-20,1,1\n", config_text(), "error"),
    "feb_31": ("row_id,decision_ts,target_end,y,f0\n" + "".join(
        f"{i},2020-02-{i + 1:02d},2020-02-{i + 1:02d},{i % 3},{i}\n" for i in range(31)),
        config_text(min_train=3), "ok"),
    "gbm_unlimited_depth_chain": (_deep_chain_rows(), config_text(model="gbm", gbm_max_depth=-1, gbm_min_leaf=1,
                                                                  gbm_n_trees=2, min_train=290), "ok"),
    "gbm_depth_int_max": (dataset_text(), config_text(model="gbm", gbm_max_depth=2147483647, gbm_n_trees=3), "ok"),
    "gbm_zero_trees": (dataset_text(), config_text(model="gbm", gbm_n_trees=0), "ok"),
    "gbm_lr_nan": (dataset_text(), config_text(model="gbm", gbm_lr="nan", gbm_n_trees=3), "ok"),
    "ridge_lambda_nan": (dataset_text(), config_text(**{"lambda": "nan"}), "ok"),
    "ridge_lambda_negative": (dataset_text(), config_text(**{"lambda": -5}), "ok"),
    "enet_alpha_2_tol_negative": (dataset_text(), config_text(model="enet", alpha=2, tol=-1, max_iter=50), "ok"),
    "enet_max_iter_zero": (dataset_text(), config_text(model="enet", max_iter=0), "ok"),
    "logit_lambda_inf": (dataset_text(), config_text(model="logit", **{"lambda": "inf"}), "ok"),
    "embargo_int_min": (dataset_text(), config_text(embargo_days=-2147483648), "error"),   # negative: trains on the future
    "embargo_int_max": (dataset_text(), config_text(embargo_days=2147483647), "ok"),
    "min_train_negative": (dataset_text(), config_text(min_train=-5), "ok"),
    "inner_cv_grid_with_nan": (dataset_text(), config_text(inner_cv=1, lambda_grid="nan,1,nan"), "ok"),
    "inner_cv_logit_tiny": (dataset_text(n=16), config_text(model="logit", inner_cv=1, min_train=2), "ok"),
    "inner_folds_negative": (dataset_text(), config_text(inner_cv=1, inner_folds=-7), "ok"),
    "inner_folds_million": (dataset_text(n=24), config_text(inner_cv=1, inner_folds=1000000, n_threads=2), "ok"),
    "inner_folds_too_big": (dataset_text(), config_text(inner_cv=1, inner_folds=1000001), "error"),
    "row_id_with_spaces": ("row_id,decision_ts,target_end,y,f0\n a b ,2020-01-01,2020-01-02,1,1\n",
                           config_text(), "ok"),
    "wide_400_features": ("row_id,decision_ts,target_end,y," + ",".join(f"f{k}" for k in range(400)) + "\n" +
                          "".join(f"{i},2020-01-{i + 1:02d},2020-01-{i + 1:02d},{i % 3}," +
                                  ",".join(str((i * k) % 7) for k in range(400)) + "\n" for i in range(20)),
                          config_text(min_train=3), "ok"),
    "blank_lines_between_rows": (dataset_text().replace("\n", "\n\n"), config_text(), "ok"),
    "config_crlf_and_comments": (dataset_text(), "# comment\r\nmodel = ridge \r\n\r\nmin_train=12\r\n", "ok"),
    "config_missing_model": (dataset_text(), "lambda=1\n", "error"),
    "config_no_equals": (dataset_text(), "model ridge\n", "error"),
    "config_empty_file": (dataset_text(), "", "error"),
    "config_inner_cv_2": (dataset_text(), config_text(inner_cv=2), "error"),
    "config_float_int": (dataset_text(), config_text(min_train="12.0"), "error"),
    "header_wrong_order": ("decision_ts,row_id,target_end,y,f0\n2020-01-01,0,2020-01-02,1,1\n", config_text(),
                           "error"),
    "header_three_columns": ("row_id,decision_ts,target_end\n0,2020-01-01,2020-01-02\n", config_text(), "error"),
    "empty_row_id": ("row_id,decision_ts,target_end,y,f0\n,2020-01-01,2020-01-02,1,1\n", config_text(), "error"),
    "y_nan_text_and_blank_target": ("row_id,decision_ts,target_end,y,f0\n0,2020-01-01,,nan,1\n"
                                    "1,2020-01-02,,,2\n", config_text(), "ok"),
    "date_with_time": ("row_id,decision_ts,target_end,y,f0\n0,2020-01-01T00:00,2020-01-02,1,1\n", config_text(),
                       "error"),
    "year_zero_and_9999": ("row_id,decision_ts,target_end,y,f0\n0,0000-03-01,0000-03-02,1,1\n"
                           "1,9999-12-31,9999-12-31,2,2\n", config_text(min_train=1), "ok"),
}


@pytest.mark.parametrize("build", BUILDS)
@pytest.mark.parametrize("case", list(WF_CASES_R3))
def test_walkforward_adversarial_round3(binaries, work, case, build):
    data, cfg, expect = WF_CASES_R3[case]
    code, err = run(binaries[build], walkforward_args(work, data, cfg))
    assert_clean(code, err, expect, f"{build}/{case}")
    if expect == "ok":
        # Every successful run must write exactly one prediction row per data row.
        n_data = len([ln for ln in data.split("\n")[1:] if ln.strip()])
        assert len((work / "preds.csv").read_text().splitlines()) - 1 == n_data


def test_huge_n_threads_does_not_crash(binaries, work):
    """n_threads=INT_MAX is accepted by config.cpp and passed straight to OpenMP's
    num_threads(). Run under a 1 GB cap: it must not CRASH (libgomp currently exits 1
    with its own 'libgomp: Out of memory' message -- not the program's 'Error:' format,
    noted in the report as a low-severity quirk). n_threads=5000 must simply work."""
    write(work / "data.csv", dataset_text())
    for t, expect_ok in ((5000, True), (2147483647, False)):
        write(work / "cfg.txt", config_text(n_threads=t))
        code, err, secs, peak = run_capped(binaries["release"], ["walkforward", "--data", work / "data.csv",
                                                                 "--config", work / "cfg.txt",
                                                                 "--out", work / "p.csv"], 1024)
        assert code in (0, 1), f"CRASH with n_threads={t}: {hex(code & 0xFFFFFFFF)} {err[-200:]!r}"
        if expect_ok:
            assert code == 0, err[-300:]


STATS_R3 = {
    "pbo_S_20_ok": (lambda w: ["pbo", "--matrix", write(w / "m.csv", _matrix_text(40, 3)), "--S", 20], "ok"),
    "pbo_all_strategies_constant": (lambda w: ["pbo", "--matrix", write(w / "m.csv", "a,b,c\n" + "1,2,3\n" * 16),
                                               "--S", 4], "ok"),
    "pbo_header_trailing_comma": (lambda w: ["pbo", "--matrix", write(w / "m.csv", "a,b,\n" + "1,2,3\n" * 8),
                                             "--S", 4], "ok"),
    "pbo_nan_text_cell": (lambda w: ["pbo", "--matrix", write(w / "m.csv", "a,b\n" + "1,2\n" * 7 + "nan,1\n"),
                                     "--S", 4], "error"),
    "pbo_blank_cell": (lambda w: ["pbo", "--matrix", write(w / "m.csv", "a,b\n" + "1,2\n" * 7 + ",1\n"),
                                  "--S", 4], "error"),
    "pbo_S_float_text": (lambda w: ["pbo", "--matrix", write(w / "m.csv", MATRIX), "--S", "8.0"], "error"),
    "pbo_bom": (lambda w: ["pbo", "--matrix", write(w / "m.csv", BOM + MATRIX.encode()), "--S", 8], "ok"),
    "pbo_cr_only": (lambda w: ["pbo", "--matrix", write(w / "m.csv", MATRIX.replace("\n", "\r")), "--S", 8],
                    "error"),
    "bs_n1_block1": (lambda w: ["bootstrap", "--series", write(w / "s.csv", "r\n0.5\n"), "--block", 1,
                                "--reps", 3, "--seed", 1], "ok"),
    "bs_constant_series": (lambda w: ["bootstrap", "--series", write(w / "s.csv", "r\n" + "0.1\n" * 20),
                                      "--block", 4, "--reps", 5, "--seed", 1], "ok"),
    "bs_blank_middle_line": (lambda w: ["bootstrap", "--series", write(w / "s.csv", "r\n1\n\n2\n"), "--block", 1,
                                        "--reps", 3, "--seed", 1], "error"),
    "bs_two_cells_per_line": (lambda w: ["bootstrap", "--series", write(w / "s.csv", "r\n1,2\n3,4\n"),
                                         "--block", 1, "--reps", 3, "--seed", 1], "no_crash"),
    "bs_duplicate_flag": (lambda w: ["bootstrap", "--series", write(w / "s.csv", SERIES), "--block", 1,
                                     "--block", 3, "--reps", 3, "--seed", 1], "ok"),
    "bs_equals_form_flags": (lambda w: ["bootstrap", "--series=" + str(write(w / "s.csv", SERIES)), "--block=3",
                                        "--reps=3", "--seed=1"], "ok"),
    "bs_positional_garbage": (lambda w: ["bootstrap", "oops"], "error"),
    "pt_both_constant": (lambda w: ["permtest", "--x", write(w / "x.csv", "x\n" + "1\n" * 10),
                                    "--y", write(w / "y.csv", "y\n" + "2\n" * 10), "--reps", 5, "--seed", 1], "ok"),
    "pt_huge_values": (lambda w: ["permtest", "--x", write(w / "x.csv", "x\n1e300\n-1e300\n1e300\n2\n"),
                                  "--y", write(w / "y.csv", "y\n1e300\n1\n-1e300\n3\n"), "--reps", 5,
                                  "--seed", 1], "ok"),
    "pt_one_pair_left": (lambda w: ["permtest", "--x", write(w / "x.csv", "x\n1\n\n3\n"),
                                    "--y", write(w / "y.csv", "y\n\n2\n3\n"), "--reps", 5, "--seed", 1], "error"),
    "pt_bom_crlf": (lambda w: ["permtest", "--x", write(w / "x.csv", BOM + XS.replace("\n", "\r\n").encode()),
                               "--y", write(w / "y.csv", YS), "--reps", 5, "--seed", 1], "ok"),
}


@pytest.mark.parametrize("build", BUILDS)
@pytest.mark.parametrize("case", list(STATS_R3))
def test_stats_adversarial_round3(binaries, work, case, build):
    builder, expect = STATS_R3[case]
    args = builder(work) + ["--out", work / "o.csv"]
    code, err = run(binaries[build], args)
    if expect == "no_crash":
        assert code in (0, 1), f"CRASH ({build}/{case}): {hex(code & 0xFFFFFFFF)} {err[-300:]!r}"
    else:
        assert_clean(code, err, expect, f"{build}/{case}")


def test_permtest_bom_crlf_input_gives_same_numbers_as_plain(binaries, work):
    """A BOM + CRLF x-file must parse to exactly the same numbers as the plain LF file."""
    outs = []
    for name, xcontent in (("plain", XS.encode()), ("bomcrlf", BOM + XS.replace("\n", "\r\n").encode())):
        x = write(work / f"x_{name}.csv", xcontent)
        y = write(work / "y.csv", YS)
        code, err = run(binaries["release"], ["permtest", "--x", x, "--y", y, "--reps", 50, "--seed", 5,
                                               "--out", work / f"o_{name}.csv"])
        assert_clean(code, err, "ok", name)
        outs.append((work / f"o_{name}_summary.csv").read_text() + (work / f"o_{name}.csv").read_text())
    assert outs[0] == outs[1]


def test_gbm_deep_tree_results_identical_across_builds(binaries, work):
    """Deepest-possible gbm trees (unlimited depth, one row peeled per split) must give
    byte-identical predictions in release, debug and ubsan (gbm uses only + - * /)."""
    write(work / "data.csv", _deep_chain_rows())
    write(work / "cfg.txt", config_text(model="gbm", gbm_max_depth=-1, gbm_min_leaf=1, gbm_n_trees=3,
                                        min_train=280))
    texts = []
    for b in BUILDS:
        code, err = run(binaries[b], ["walkforward", "--data", work / "data.csv", "--config", work / "cfg.txt",
                                      "--out", work / f"p_{b}.csv"])
        assert_clean(code, err, "ok", b)
        texts.append((work / f"p_{b}.csv").read_text())
    assert texts[0] == texts[1] == texts[2]


# ------------------------------- 10. round 3, continued (re-run after the 07:50 crash)
def _wide_dataset_text(p, n=40):
    """n rows x p features, all on Jan-2020 days (decision_ts == target_end, so every later
    row trains on every earlier one). Only used to make p x p matrices big."""
    rows = []
    for i in range(n):
        d = f"2020-01-{i % 28 + 1:02d}"
        rows.append((d, f"{i},{d},{d},{i % 3}," + ",".join(str((i * k) % 7) for k in range(p))))
    rows.sort(key=lambda t: t[0])   # file must be sorted by decision_ts
    return "row_id,decision_ts,target_end,y," + ",".join(f"f{k}" for k in range(p)) + "\n" + \
        "".join(r + "\n" for _, r in rows)


@pytest.mark.parametrize("build,model,threads", [("release", "ridge", 1), ("release", "ridge", 4),
                                                 ("release", "logit", 1), ("debug", "ridge", 1)])
def test_out_of_memory_inside_walkforward_is_a_clean_error(binaries, work, build, model, threads):
    """DEFECT (crash instead of a clean error). run_walkforward() fits every row inside an
    `#pragma omp parallel for`. fit_ridge / fit_logit / cholesky_solve allocate p x p matrices
    PER THREAD (p = number of features; p = 3000 -> 72 MB each, x2 for Cholesky's L, x the
    number of threads). When such an allocation fails, std::bad_alloc is thrown INSIDE the
    OpenMP region. An exception may not leave an OpenMP region, so the C++ runtime calls
    std::terminate(): the process dies with abort() -- exit code 3 and the message
    "terminate called after throwing an instance of 'std::bad_alloc'" -- instead of main()'s
    "Error: ..." exit 1. With 4 threads the crash mode varies run to run (seen: exit 3
    "terminate called recursively", and a STACK OVERFLOW 0xC00000FD with no message). The
    debug build dies with a stack overflow (0xC00000FD) after ~15 s.
    Here a 100-200 MB Windows Job-Object cap stands in for "the machine is out of RAM"
    (it is shared with other jobs and has ~4 GB free; 12 threads x p=5000 would need ~4.8 GB
    for real). The same terminate() path is behind the round-3 pbo note "--S 40 under a
    400 MB cap: abort(), exit 3, no message" (pbo's per-combination loop is also an OpenMP
    region). Expected: catch inside the parallel loop (e.g. record the error per row and
    rethrow after the loop) so the user gets a clean 'Error:' and exit code 1."""
    write(work / "data.csv", _wide_dataset_text(3000))
    write(work / "cfg.txt", config_text(model=model, min_train=30, n_threads=threads))
    code, err, secs, peak = run_capped(binaries[build], ["walkforward", "--data", work / "data.csv",
                                                         "--config", work / "cfg.txt",
                                                         "--out", work / "p.csv"],
                                       100 if threads == 1 else 200, timeout=120)
    assert code in (0, 1), (f"CRASH ({build}/{model}/threads={threads}): exit {hex(code & 0xFFFFFFFF)} "
                            f"after {secs:.1f}s, peak {peak:.0f} MB, stderr={err[-200:]!r}")
    if code == 1:
        assert "Error:" in err


@pytest.mark.parametrize("cmd", ["bootstrap", "permtest"])
def test_absurd_reps_run_out_of_memory_cleanly(binaries, work, cmd):
    """--reps 200,000,000 needs ~1.6 GB per result vector. Under a 256 MB cap the allocation
    happens OUTSIDE any OpenMP region, so it must surface as a clean 'Error:' (exit 1),
    quickly, never a crash or a multi-minute grind. (Passes today; guards against a
    regression such as moving that allocation into a parallel loop.)"""
    s = write(work / "s.csv", SERIES)
    if cmd == "bootstrap":
        args = ["bootstrap", "--series", s, "--block", 5]
    else:
        args = ["permtest", "--x", write(work / "x.csv", XS), "--y", write(work / "y.csv", YS)]
    code, err, secs, peak = run_capped(binaries["release"], [*args, "--reps", 200_000_000, "--seed", 1,
                                                             "--out", work / "o.csv"], 256, timeout=60)
    assert code == 1 and "Error:" in err, f"exit {hex(code & 0xFFFFFFFF)} after {secs:.1f}s: {err[-200:]!r}"
    assert secs < 30


@pytest.mark.parametrize("args_tail,what", [
    (["--s", "4"], "pbo --s 4 (lower-case typo of --S)"),
    (["--S", "4", "--threads", "2"], "pbo with an unknown flag --threads"),
])
def test_unknown_or_misspelled_flags_are_rejected(binaries, work, args_tail, what):
    """DEFECT (silent misconfiguration; low severity). parse_flags() in cli_utils.cpp stores
    EVERY --name it sees and each command only looks up the names it knows, so a typo is
    silently ignored: `pbo --matrix m.csv --s 4` runs with the DEFAULT S=16 (12870
    combinations instead of 6) and exits 0; `walkforward ... --coef c.csv` silently writes no
    coefficients file. The Python reference (argparse) refuses both ('unrecognized
    arguments: --s 4', exit 2). Expected: a clean 'Error: unknown flag --s' (exit 1)."""
    m = write(work / "m.csv", _matrix_text(32, 3))
    code, err = run(binaries["release"], ["pbo", "--matrix", m, *args_tail, "--out", work / "o.csv"])
    pcode, _ = run_py(["pbo", "--matrix", m, *args_tail, "--out", work / "py.csv"])
    assert pcode != 0, "the Python reference is expected to refuse this command line"
    assert code == 1 and "Error:" in err, (f"{what}: C++ silently accepted it (exit {code}, "
                                           f"{len((work / 'o.csv').read_text().splitlines()) - 1 if code == 0 else 0}"
                                           f" combinations written)")


@pytest.mark.skipif(os.name != "nt", reason="only Windows hands the program a changed path; elsewhere the file is simply read")
def test_non_ascii_path_that_cannot_be_opened_gives_clean_error(binaries, work):
    """A path with characters outside the ANSI code page (here Chinese) reaches the MinGW
    program as '?' (narrow argv). That must be a clean 'cannot open file' error -- never a
    crash -- in every build."""
    d = work / "数据"
    d.mkdir()
    s = write(d / "s.csv", SERIES)
    for b in BUILDS:
        code, err = run(binaries[b], ["bootstrap", "--series", s, "--block", 3, "--reps", 5, "--seed", 1,
                                      "--out", d / "o.csv"])
        assert_clean(code, err, "error", b)


@pytest.mark.xfail(os.name == "nt", strict=True, reason="narrow (ANSI) argv: Windows 'best-fit' maps 'dāta' to 'data', "
                                                        "so the C++ silently opens a DIFFERENT file; Python uses wide paths")
def test_non_ascii_path_never_silently_opens_a_different_file(binaries, work):
    """Low-severity quirk (this project's own paths are plain ASCII). MinGW's main() gets argv
    in the ANSI code page, and Windows' 'best-fit' conversion turns 'a-macron' (U+0101) into a
    plain 'a'. So `--series .../dāta/s.csv` silently reads `.../data/s.csv` if such a
    folder exists (and `--out` would silently write there). Fix: read the UTF-16 command line
    (wmain / GetCommandLineW) or embed a UTF-8 activeCodePage manifest."""
    (work / "data").mkdir()
    (work / "dāta").mkdir()
    write(work / "data" / "s.csv", "r\n1\n2\n3\n4\n")
    s = write(work / "dāta" / "s.csv", "r\n10\n20\n30\n40\n")
    code, err = run(binaries["release"], ["bootstrap", "--series", s, "--block", 4, "--reps", 1, "--seed", 1,
                                          "--out", work / "o.csv"])
    assert code in (0, 1)
    if code == 0:
        mean = float((work / "o.csv").read_text().splitlines()[1].split(",")[1])
        assert mean == 25.0, f"read the WRONG file (mean {mean}; data/s.csv has mean 2.5)"


# =====================================================================================
# ROUND 4 -- fourth independent C++-safety pass
# =====================================================================================
import datetime as _dt  # noqa: E402
import threading  # noqa: E402
from ctypes import wintypes  # noqa: E402

_INVALID_HANDLE = ctypes.c_void_p(-1).value


# --------------------------------------------------- 11. output files that fail mid-write
class _PipeServer:
    """A Windows NAMED PIPE that pretends to be an output file.

    Plain words: the C++ program is told `--out \\\\.\\pipe\\something`. Windows lets a
    program open such a "pipe" exactly like a file, but the bytes go straight to us (this
    test) instead of to the disk. That lets us simulate the output file breaking halfway
    through: we read only `limit` bytes and then hang up -- every later write by the C++
    program fails, just like it would on a full disk or a dropped network drive.
    With limit=None we read everything (a healthy "file").

    Two options added for the final-flush tests (ROUND 5, bottom of this file):
      * buffer=0 makes an UNBUFFERED pipe: a write by the program then waits until we read it or
        hang up, and FAILS once we hang up. (With the default 4096-byte buffer a small write is
        simply swallowed by the buffer and "succeeds" even if we close right after -- measured --
        so a tiny output file could never be made to fail reliably.) With limit=0 as well we hang
        up the moment the program has opened the pipe, without reading anything.
      * keep=N remembers the first N bytes we received in self.data (to check what arrived)."""

    def __init__(self, name, limit, buffer=4096, keep=0):
        self.keep, self.data = keep, bytearray()
        k = self.k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateNamedPipeW.restype = ctypes.c_void_p
        k.CreateNamedPipeW.argtypes = [wintypes.LPCWSTR] + [wintypes.DWORD] * 6 + [ctypes.c_void_p]
        k.ConnectNamedPipe.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        k.ReadFile.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD,
                               ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
        k.CloseHandle.argtypes = [ctypes.c_void_p]
        k.CreateFileW.restype = ctypes.c_void_p
        k.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                  wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p]
        self.name, self.limit, self.received = name, limit, 0
        # PIPE_ACCESS_INBOUND (we only read), byte mode, 1 instance, 4 KB buffers (or none: buffer=0).
        self.handle = k.CreateNamedPipeW(name, 1, 0, 1, buffer, buffer, 0, None)
        assert self.handle not in (None, _INVALID_HANDLE), "CreateNamedPipeW failed"
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self):
        k = self.k32
        k.ConnectNamedPipe(self.handle, None)          # wait for the C++ program to open it
        chunk = 64 if self.limit is not None else 65536
        buf, got = ctypes.create_string_buffer(chunk), wintypes.DWORD()
        while self.limit is None or self.received < self.limit:
            if not k.ReadFile(self.handle, buf, chunk, ctypes.byref(got), None) or got.value == 0:
                break
            self.received += got.value
            if len(self.data) < self.keep:
                self.data += buf.raw[:got.value]
        k.CloseHandle(self.handle)                     # hang up: later writes now FAIL

    def finish(self):
        """If the program never opened the pipe, open it ourselves so the thread can end."""
        if self.thread.is_alive():
            h = self.k32.CreateFileW(self.name, 0x40000000, 0, None, 3, 0, None)  # GENERIC_WRITE, OPEN_EXISTING
            if h not in (None, _INVALID_HANDLE):
                self.k32.CloseHandle(h)
        self.thread.join(10)


def _pipe_name(tag):
    b = "\\"
    return f"{b}{b}.{b}pipe{b}ml_cpp_safety_{os.getpid()}_{tag}"


def _day(i):
    return _dt.date(2000, 1, 1) + _dt.timedelta(days=i)


def _write_failure_cases(work):
    """name -> (args with "OUT" standing for the broken pipe, needs_summary_pipe).
    Every output is far bigger than the 64 bytes the broken pipe accepts."""
    rows = [f"{i},{_day(i)},{_day(i)},{i % 5},{i % 7}\n" for i in range(3000)]
    head = "row_id,decision_ts,target_end,y,f0\n"
    data = write(work / "data.csv", head + "".join(rows))          # 3000 rows -> ~150 KB preds
    lin = write(work / "lin.csv", head + "".join(rows[:300]))      # 300 fitted rows -> ~15 KB coefs
    cfg_too_few = write(work / "c1.txt", config_text(min_train=10 ** 6))  # instant: all 'too_few'
    cfg_fit = write(work / "c2.txt", config_text(min_train=5))
    s = write(work / "s.csv", SERIES)
    x, y = write(work / "x.csv", XS), write(work / "y.csv", YS)
    m = write(work / "m.csv", _matrix_text(48, 3))
    return {
        "walkforward_out": (["walkforward", "--data", data, "--config", cfg_too_few, "--out", "OUT"], False),
        "walkforward_coefs": (["walkforward", "--data", lin, "--config", cfg_fit, "--out", work / "p.csv",
                               "--coefs", "OUT"], False),
        "bootstrap_out": (["bootstrap", "--series", s, "--block", 5, "--reps", 5000, "--seed", 1, "--out", "OUT"],
                          True),
        "permtest_out": (["permtest", "--x", x, "--y", y, "--reps", 5000, "--seed", 1, "--out", "OUT"], True),
        "pbo_out": (["pbo", "--matrix", m, "--S", 16, "--out", "OUT"], True),
    }


@pytest.mark.skipif(os.name != "nt", reason="uses Windows named pipes")
@pytest.mark.parametrize("case", ["walkforward_out", "walkforward_coefs", "bootstrap_out", "permtest_out",
                                  "pbo_out"])
def test_output_write_failure_is_reported_not_silent(binaries, work, case):
    """DEFECT (silent truncated output). Every cmd_*.cpp writes its results with
    `std::ofstream out(path); out << ...;` and checks ONLY that the file OPENED. It never
    checks that the WRITES succeeded (no `out.flush(); if (!out) throw ...` / close() check)
    before `return 0`. So when the output stops accepting data halfway -- a full disk, a
    network/OneDrive folder that drops, a USB stick pulled, a reader that hangs up -- the
    program prints nothing and exits 0, and the caller trusts a truncated preds.csv /
    bootstrap table. Simulated here with a named pipe that accepts 64 bytes, then closes
    (the summary file, where there is one, gets a healthy pipe of its own so that only
    the main --out write fails).
    The Python reference raises OSError and exits 1 in the same situation (checked by hand).
    Expected: 'Error: ...' and exit code 1."""
    args, needs_summary = _write_failure_cases(work)[case]
    out_name = _pipe_name(case) + ".csv"
    broken = _PipeServer(out_name, limit=64)
    healthy = _PipeServer(_pipe_name(case) + "_summary.csv", limit=None) if needs_summary else None
    try:
        code, err = run(binaries["release"], [out_name if str(a) == "OUT" else a for a in args])
    finally:
        broken.finish()
        if healthy:
            healthy.finish()
    assert broken.received > 0, f"the program never wrote to the pipe (exit {code}, {err[-200:]!r})"
    assert code in (0, 1), f"CRASH: {hex(code & 0xFFFFFFFF)}"
    assert code == 1 and "Error:" in err, (
        f"{case}: output stream failed after {broken.received} bytes but the program exited {code} "
        f"with no error (stderr={err[-200:]!r}) -- the caller would trust a truncated file")


# ------------------------------------- 12. deepest possible gbm recursion (all builds, 2 threads)
def test_deepest_possible_gbm_chain_does_not_overflow_the_stack(binaries, work):
    """build_node() and eval_tree() are recursive (clang-tidy misc-no-recursion). The
    deepest tree is a 'peel one row per split' chain, which needs y to grow geometrically;
    the double range (squares must stay below 1.8e308) caps that at ~1280 rows (y from
    3^-320 to 3^320 ~ 1e152). Runs it in every build -- the -O0 debug build has the
    biggest stack frames -- on an OpenMP worker thread (n_threads=2), and checks the
    numbers are byte-identical everywhere. Passes today: guards against regressions."""
    write(work / "data.csv", "row_id,decision_ts,target_end,y,f0\n" + "".join(
        f"{i},{_day(i)},{_day(i)},{repr(3.0 ** (i / 2 - 320))},{i}\n" for i in range(1280)))
    write(work / "cfg.txt", config_text(model="gbm", gbm_max_depth=-1, gbm_min_leaf=1, gbm_n_trees=2,
                                        min_train=1276, n_threads=2))
    texts = []
    for b in BUILDS:
        code, err = run(binaries[b], ["walkforward", "--data", work / "data.csv", "--config", work / "cfg.txt",
                                      "--out", work / f"p_{b}.csv"])
        assert_clean(code, err, "ok", b)
        texts.append((work / f"p_{b}.csv").read_text())
    assert texts[0] == texts[1] == texts[2]


# ------------------------------------------------------------- 13. clang static analyzer
def test_clang_static_analyzer_is_clean():
    """Clang's path-sensitive static analyzer (clang-analyzer-*: null dereference, use of
    uninitialised memory, leaks, division by zero, ...). Clean today (~2.5 minutes).
    One check is left out: deadcode.DeadStores flags `nthreads = ...` as 'never read'
    because this clang-tidy does not count the read inside
    `#pragma omp ... num_threads(nthreads)` -- a false positive.
    (GCC 13's -fanalyzer was also run by hand: 27 hits, all inside std::string/std::vector
    internals or on vectors proven non-empty earlier -- its C++ support is experimental.)"""
    gxx = shutil.which("g++")
    if not CLANG_TIDY.exists() or gxx is None:
        pytest.skip("clang-tidy / MinGW not found")
    mingw = Path(gxx).parent.parent
    gcc_lib = mingw / "lib" / "gcc" / "x86_64-w64-mingw32" / "13.1.0"
    if not gcc_lib.exists():
        pytest.skip(f"unexpected MinGW layout: {gcc_lib}")
    inc = []
    for d in (gcc_lib / "include" / "c++", gcc_lib / "include" / "c++" / "x86_64-w64-mingw32",
              gcc_lib / "include" / "c++" / "backward", mingw / "x86_64-w64-mingw32" / "include",
              gcc_lib / "include"):
        inc += ["-isystem", str(d)]
    srcs = sorted(str(p) for p in SRC_DIR.glob("*.cpp"))
    r = subprocess.run([str(CLANG_TIDY), "-checks=-*,clang-analyzer-*,-clang-analyzer-deadcode.DeadStores",
                        "-header-filter=.*ml_trainer.*", *srcs, "--", "-std=c++17",
                        "--target=x86_64-w64-mingw32", "-nostdinc++", "-fopenmp", *inc],
                       capture_output=True, text=True, timeout=900)
    text = r.stdout + r.stderr
    assert "error:" not in text, text[-3000:]
    hits = [ln for ln in text.splitlines() if "warning:" in ln]
    assert not hits, "\n".join(hits[:40])


# ---------------------------------------------------- 14. more odd input files (all builds)
_HEAD = "row_id,decision_ts,target_end,y,f0\n"
WF_CASES_R4 = {
    # name: (data, config, expected).  UTF-16 = Excel "Unicode Text", Notepad "Unicode",
    # PowerShell 5.1's `>` redirect. Each must be a clean error, never garbage numbers.
    "utf16_dataset": (dataset_text().encode("utf-16"), config_text(), "error"),
    "utf16le_no_bom_dataset": (dataset_text().encode("utf-16-le"), config_text(), "error"),
    "utf16_config": (dataset_text(), config_text().encode("utf-16"), "error"),
    "only_blank_lines": ("\n\n \n\r\n", config_text(), "error"),
    "tab_separated": (dataset_text().replace(",", "\t"), config_text(), "error"),
    "semicolon_separated_decimal_comma": ("row_id;decision_ts;target_end;y;f0\n0;2020-01-01;2020-01-02;1,5;2,5\n",
                                          config_text(), "error"),
    "header_with_spaces": ("row_id, decision_ts, target_end, y, f0\n0,2020-01-01,2020-01-02,1,1\n",
                           config_text(), "error"),
    # every y blank -> nothing is ever trainable -> every row 'too_few'
    "y_all_blank": (_HEAD + "".join(f"{i},2020-01-{i + 1:02d},,,{i}\n" for i in range(20)), config_text(), "ok"),
    # sum of y overflows to inf -> ybar = inf: garbage-in, but never a crash
    "y_overflowing_mean_ridge": (_HEAD + _daily_rows(30, lambda i: "1.7e308", lambda i: str(i % 4)),
                                 config_text(min_train=3), "ok"),
    "y_overflowing_mean_gbm": (_HEAD + _daily_rows(30, lambda i: "1.7e308" if i % 2 else "-1.7e308",
                                                   lambda i: str(i % 4)),
                               config_text(model="gbm", gbm_n_trees=3, min_train=3), "ok"),
    "y_overflowing_logit": (_HEAD + _daily_rows(30, lambda i: "1.7e308" if i % 2 else "-1.7e308",
                                                lambda i: str(i % 4)), config_text(model="logit", min_train=3), "ok"),
    "duplicate_feature_names": ("row_id,decision_ts,target_end,y,f0,f0\n" + _daily_rows(
        30, lambda i: i % 3, lambda i: f"{i % 4},{i % 5}"), config_text(min_train=3), "ok"),
    "very_long_row_id": (_HEAD + "r" * 200000 + ",2020-01-01,2020-01-02,1,1\n", config_text(), "ok"),
}


@pytest.mark.parametrize("build", BUILDS)
@pytest.mark.parametrize("case", list(WF_CASES_R4))
def test_walkforward_adversarial_round4(binaries, work, case, build):
    data, cfg, expect = WF_CASES_R4[case]
    code, err = run(binaries[build], walkforward_args(work, data, cfg))
    assert_clean(code, err, expect, f"{build}/{case}")
    if expect == "ok":
        n_data = len([ln for ln in data.split("\n")[1:] if ln.strip()])
        assert len((work / "preds.csv").read_text().splitlines()) - 1 == n_data


STATS_R4 = {
    "bs_utf16": (lambda w: ["bootstrap", "--series", write(w / "s.csv", SERIES.encode("utf-16")), "--block", 3,
                            "--reps", 5, "--seed", 1], "error"),
    "pt_utf16_x": (lambda w: ["permtest", "--x", write(w / "x.csv", XS.encode("utf-16")),
                              "--y", write(w / "y.csv", YS), "--reps", 5, "--seed", 1], "error"),
    "pbo_utf16": (lambda w: ["pbo", "--matrix", write(w / "m.csv", MATRIX.encode("utf-16")), "--S", 8], "error"),
    "pbo_semicolons": (lambda w: ["pbo", "--matrix", write(w / "m.csv", MATRIX.replace(",", ";")), "--S", 8],
                       "error"),
    "bs_nul_device": (lambda w: ["bootstrap", "--series", "NUL", "--block", 1, "--reps", 5, "--seed", 1], "error"),
    "bs_series_is_a_folder": (lambda w: ["bootstrap", "--series", w, "--block", 1, "--reps", 5, "--seed", 1],
                              "error"),
    "pbo_matrix_is_a_folder": (lambda w: ["pbo", "--matrix", w, "--S", 2], "error"),
    "pt_large_n_constant_x": (lambda w: ["permtest", "--x", write(w / "x.csv", "x\n" + "3\n" * 20000),
                                         "--y", write(w / "y.csv", "y\n" + "".join(f"{i % 7}\n" for i in range(20000))),
                                         "--reps", 3, "--seed", 1], "ok"),
    "bs_values_with_spaces_and_plus": (lambda w: ["bootstrap", "--series",
                                                  write(w / "s.csv", "r\n +1.5 \n-2\n\t3\n"),
                                                  "--block", 1, "--reps", 3, "--seed", 1], "ok"),
}


@pytest.mark.parametrize("build", BUILDS)
@pytest.mark.parametrize("case", list(STATS_R4))
def test_stats_adversarial_round4(binaries, work, case, build):
    builder, expect = STATS_R4[case]
    code, err = run(binaries[build], builder(work) + ["--out", work / "o.csv"])
    assert_clean(code, err, expect, f"{build}/{case}")


@pytest.mark.parametrize("build", BUILDS)
@pytest.mark.parametrize("what", ["data", "config"])
def test_folder_given_as_walkforward_input_is_a_clean_error(binaries, work, build, what):
    d = write(work / "data.csv", dataset_text())
    c = write(work / "cfg.txt", config_text())
    args = ["walkforward", "--data", work if what == "data" else d, "--config", work if what == "config" else c,
            "--out", work / "p.csv"]
    code, err = run(binaries[build], args)
    assert_clean(code, err, "error", f"{build}/{what}")


# =====================================================================================
# ROUND 5 -- job ml_trainer_fix: the output-write check (notes/ML_SPEC.md section 11)
# =====================================================================================
# The round-4 test above makes the program's output pipe hang up AFTER 64 bytes, so the write
# fails in the middle of the file. That is not the only way a write can fail. A TINY result
# file (a few hundred bytes) sits entirely in the program's write buffer and only reaches the
# disk when the file is flushed and closed -- and that is exactly where a full disk, a dropped
# network share or a pulled USB stick shows up (the file could be created, but the data cannot be
# stored). A program that checks only the writes in the middle, not the final flush and close,
# still exits 0 with a missing file. The tests below make the pipe an UNBUFFERED one that hangs up
# at once (buffer=0, limit=0), so every write -- including the one at the very end -- fails.
#
# Also covered: the SECOND file of the three statistics commands (the "<out>_summary.csv"
# companion) failing while --out is perfectly fine, and a positive control (healthy pipes ->
# exit 0, nothing reported) so a false alarm on a good pipe would be caught as well.
def _tiny_write_args(work, command, out, summary_name_hint=None, coefs=None):
    """Argument list for one command with a TINY output; `out` (and `coefs`) are the paths to
    write to (a pipe name or a plain file). Every result file is a few hundred bytes at most."""
    if command == "walkforward":
        head = "row_id,decision_ts,target_end,y,f0\n"
        data = write(work / "tiny.csv", head + "".join(f"{i},{_day(i)},{_day(i)},{i % 5},{i % 7}\n" for i in range(3)))
        cfg = write(work / "tiny_cfg.txt", config_text(min_train=1, n_threads=1))   # 1 thread: no joblib pool in Python
        args = ["walkforward", "--data", data, "--config", cfg, "--out", out]
        return args + (["--coefs", coefs] if coefs else [])
    if command == "bootstrap":
        s = write(work / "s.csv", SERIES)
        return ["bootstrap", "--series", s, "--block", 5, "--reps", 2, "--seed", 1, "--out", out]
    if command == "permtest":
        x, y = write(work / "x.csv", XS), write(work / "y.csv", YS)
        return ["permtest", "--x", x, "--y", y, "--reps", 2, "--seed", 1, "--out", out]
    m = write(work / "m.csv", _matrix_text(40, 3))
    return ["pbo", "--matrix", m, "--S", 4, "--out", out]


# what the healthy --out file must look like (header, number of data lines) for each command
_TINY_OUT_SHAPE = {"walkforward": ("row_id,decision_ts,n_train,pred,prob,lambda_used,n_features_used,status", 3),
                   "bootstrap": ("rep,mean,sharpe", 2), "permtest": ("rep,r_perm", 2),
                   "pbo": ("combo_index,lambda_c", 6)}
_HAS_SUMMARY = ("bootstrap", "permtest", "pbo")


@pytest.mark.skipif(os.name != "nt", reason="uses Windows named pipes")
@pytest.mark.parametrize("build", BUILDS + ["python"])
@pytest.mark.parametrize("command,broken", [
    ("walkforward", "out"), ("walkforward", "coefs"),
    ("bootstrap", "out"), ("bootstrap", "summary"),
    ("permtest", "out"), ("permtest", "summary"),
    ("pbo", "out"), ("pbo", "summary"),
])
def test_tiny_output_write_failure_is_reported(binaries, work, build, command, broken):
    """One result file (--out, --coefs or the _summary.csv companion) cannot be written at all,
    and what it would have received is only a few hundred bytes: every command, in every build,
    must still stop with 'Error: ...' (exit code 1), and the message must name the file that
    failed. When the failing file is the summary, --out (written first) must have arrived
    complete -- header and every data line -- before the failure.
    build='python' runs the Python reference trainer on the very same pipes: it must fail loudly
    too (a Python OSError, non-zero exit) -- the reference the C++ programs are compared with."""
    tag = f"{command}_{broken}_{build}"
    out_pipe = _pipe_name(tag) + ".csv"
    summary_pipe = _pipe_name(tag) + "_summary.csv"
    coefs_pipe = _pipe_name(tag) + "_coefs.csv"
    servers = {}

    def dead(name):                                  # hangs up at once, accepts nothing
        return _PipeServer(name, limit=0, buffer=0)

    def healthy(name):                               # reads everything, keeps a copy
        return _PipeServer(name, limit=None, keep=100000)

    try:
        if command == "walkforward":
            out_target = out_pipe if broken == "out" else str(work / "preds_ok.csv")
            coefs_target = coefs_pipe if broken == "coefs" else (str(work / "coefs_ok.csv") if broken != "out" else None)
            if broken == "out":
                servers["out"] = dead(out_pipe)
            if broken == "coefs":
                servers["coefs"] = dead(coefs_pipe)
            args = _tiny_write_args(work, command, out_target, coefs=coefs_target)
        else:
            servers["out"] = dead(out_pipe) if broken == "out" else healthy(out_pipe)
            servers["summary"] = dead(summary_pipe) if broken == "summary" else healthy(summary_pipe)
            args = _tiny_write_args(work, command, out_pipe)
        if build == "python":
            code, err = run_py(args)
        else:
            code, err = run(binaries[build], args)
    finally:
        for s in servers.values():
            s.finish()

    if build == "python":
        assert code != 0 and "OSError" in err, (
            f"{tag}: the Python reference did not fail loudly on an unwritable result file: exit {code}, "
            f"stderr={err[-300:]!r}")
    else:
        assert code in (0, 1), f"CRASH: {hex(code & 0xFFFFFFFF)}"
        assert code == 1 and "Error:" in err, (
            f"{tag}: a result file could not be written but the program exited {code} with "
            f"stderr={err[-300:]!r} -- the caller would trust a missing/incomplete file")
        failing_path = {"out": out_pipe, "summary": summary_pipe, "coefs": coefs_pipe}[broken]
        assert failing_path in err, f"{tag}: the error does not name the failing file {failing_path}: {err[-300:]!r}"
        if broken == "summary":
            assert "summary" in err, f"{tag}: the error does not say it was the summary file: {err[-300:]!r}"
    if broken == "summary":                          # --out is written (and checked) first: it must be complete
        header, n_lines = _TINY_OUT_SHAPE[command]
        text = servers["out"].data.decode().replace("\r\n", "\n")    # (Windows text mode writes CRLF; so does csv)
        assert text.startswith(header + "\n") and text.endswith("\n") and text.count("\n") == n_lines + 1, (
            f"{tag}: --out was not delivered complete before the summary failed: {text[:200]!r}")


@pytest.mark.skipif(os.name != "nt", reason="uses Windows named pipes")
@pytest.mark.parametrize("build", BUILDS)
@pytest.mark.parametrize("command", ["walkforward", "bootstrap", "permtest", "pbo"])
def test_healthy_pipe_outputs_are_not_reported_as_failures(binaries, work, build, command):
    """Positive control for the test above: with pipes that accept everything, the same tiny
    commands must succeed (exit 0, empty stderr) and deliver complete files. Guards against a
    write check that cries wolf on a good stream (e.g. a close() that reports an error)."""
    tag = f"ok_{command}_{build}"
    out_pipe = _pipe_name(tag) + ".csv"
    servers = {"out": _PipeServer(out_pipe, limit=None, keep=100000)}
    if command in _HAS_SUMMARY:
        servers["summary"] = _PipeServer(_pipe_name(tag) + "_summary.csv", limit=None, keep=100000)
    try:
        code, err = run(binaries[build], _tiny_write_args(work, command, out_pipe))
    finally:
        for s in servers.values():
            s.finish()
    assert code == 0 and err == "", f"{tag}: healthy pipe was reported as a failure: exit {code}, stderr={err[-300:]!r}"
    header, n_lines = _TINY_OUT_SHAPE[command]
    text = servers["out"].data.decode().replace("\r\n", "\n")        # (Windows text mode writes CRLF)
    assert text.startswith(header + "\n") and text.count("\n") == n_lines + 1, f"{tag}: {text[:200]!r}"
    if command in _HAS_SUMMARY:
        assert servers["summary"].received > 0
