"""
tests/test_ml_detmath.py -- the trainers' OWN exp() and log1p() (notes/ML_SPEC.md section 12).

PLAIN-ENGLISH OVERVIEW
----------------------
Logistic regression needs exp() and log1p(). The maths library that ships with Python on Windows
and the one that ships with the C++ compiler round the very last bit differently (measured: about
1 input in 200 for exp, 1 in 5 for log1p). That 1e-16 difference is harmless on its own, but the
logistic-regression solver compares two almost equal objective values to decide how far to step, so
the two trainers' final answers drifted apart by up to ~2e-8 (and by 1e-4 in extreme cases).

So both trainers use their OWN exp() and log1p() -- `det_exp` / `det_log1p` in src/ml/trainer_py.py
and in cpp/ml_trainer/src/detmath.cpp -- written as the same sequence of + - * / and exact
power-of-two scalings, which every IEEE-754 computer rounds identically.

What this file checks:
  1. the two functions are accurate (within 2 ulp of the platform library over their whole range)
     and behave on the special values (NaN, +-inf, 0, the overflow / underflow edges),
  2. det_exp(x) never exceeds 1 for x <= 0, which is what keeps det_log1p inside its [0, 1] domain,
  3. the Python and the C++ versions return IDENTICAL BITS on several hundred thousand inputs,
     including all the special values (the C++ half is compiled from cpp/ml_trainer/src/detmath.cpp
     with cpp/ml_trainer/tests/detmath_probe.cpp, which prints the answer bit patterns),
  4. the sigmoid and the log-loss built on them still have the textbook properties.
"""
from __future__ import annotations

# Importing `src` FIRST puts this process (and every child it starts) under the project's memory guard.
import src  # noqa: F401  (imported for its side effect)

import math
import random
import shutil
import struct
import subprocess

import pytest

from src.config import ROOT
from src.ml import trainer_py as tp

CPP_DIR = ROOT / "cpp" / "ml_trainer"
PROBE_SRC = CPP_DIR / "tests" / "detmath_probe.cpp"
DETMATH_SRC = CPP_DIR / "src" / "detmath.cpp"
WORK = ROOT / "results" / "tmp" / "ml_detmath"


def ulps(a: float, b: float) -> float:
    """Distance between two doubles in units of the last place of b."""
    return 0.0 if a == b else abs(a - b) / math.ulp(b)


def bits(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def same_bits(a: float, b: float) -> bool:
    """Identical doubles (any NaN equals any NaN; +0.0 and -0.0 are different)."""
    return (a != a and b != b) or bits(a) == bits(b)


# --------------------------------------------------------------------------- 1. accuracy, special values
def test_det_exp_special_values():
    assert tp.det_exp(0.0) == 1.0 and tp.det_exp(-0.0) == 1.0
    assert math.isnan(tp.det_exp(math.nan))
    assert tp.det_exp(math.inf) == math.inf and tp.det_exp(-math.inf) == 0.0
    assert tp.det_exp(710.0) == math.inf and tp.det_exp(1e300) == math.inf
    assert tp.det_exp(-746.0) == 0.0 and tp.det_exp(-1e300) == 0.0
    assert tp.det_exp(1.0) == pytest.approx(math.e, rel=1e-15)
    # the edge of the double range: the biggest finite answer and the smallest subnormal one
    assert math.isfinite(tp.det_exp(709.7))
    assert tp.det_exp(-744.0) == pytest.approx(math.exp(-744.0), abs=5e-324 * 2)
    assert 0.0 < tp.det_exp(-745.0) <= 1e-323


def test_det_log1p_special_values():
    assert tp.det_log1p(0.0) == 0.0 and math.copysign(1.0, tp.det_log1p(-0.0)) == -1.0
    assert math.isnan(tp.det_log1p(math.nan))
    assert tp.det_log1p(1.0) == pytest.approx(math.log(2.0), rel=2e-16)
    assert tp.det_log1p(1e-300) == pytest.approx(1e-300, rel=1e-15)        # log1p(z) ~ z for tiny z
    assert tp.det_log1p(2.2250738585072014e-308) == pytest.approx(2.2250738585072014e-308, rel=1e-15)


def test_det_exp_is_accurate_over_the_whole_range():
    rnd = random.Random(1)
    xs = ([rnd.uniform(-745.0, 709.0) for _ in range(40000)] + [rnd.uniform(-40.0, 0.0) for _ in range(40000)]
          + [-rnd.random() * 10 ** rnd.uniform(-300, 0) for _ in range(5000)]
          + [rnd.uniform(-709.0, -708.0) for _ in range(2000)])            # the subnormal-answer boundary
    worst = max(ulps(tp.det_exp(x), math.exp(x)) for x in xs if math.exp(x) not in (0.0, math.inf))
    assert worst <= 2.0, f"det_exp is {worst} ulp away from math.exp"


def test_det_log1p_is_accurate_on_its_domain():
    rnd = random.Random(2)
    zs = ([rnd.random() for _ in range(40000)] + [math.exp(-rnd.uniform(0, 40)) for _ in range(40000)]
          + [10 ** rnd.uniform(-300, 0) for _ in range(5000)] + [1.0, 0.5, 1 - 2 ** -53])
    worst = max(ulps(tp.det_log1p(z), math.log1p(z)) for z in zs)
    assert worst <= 3.0, f"det_log1p is {worst} ulp away from math.log1p"


# --------------------------------------------------------------------------- 2. the [0, 1] domain of log1p
def test_det_exp_of_a_non_positive_number_never_exceeds_one():
    """The log-loss hands det_log1p z = det_exp(-|t|). det_log1p is only specified on [0, 1], so
    det_exp must never round UP above 1.0 for a non-positive argument (not even for -1e-30)."""
    rnd = random.Random(3)
    xs = ([-rnd.random() * 10 ** rnd.uniform(-320, 2) for _ in range(30000)] + [-0.0, -5e-324, -1e-300, -1e-17, -1e-16,
                                                                               -0.34657359027997264, -0.3466])
    assert all(0.0 <= tp.det_exp(x) <= 1.0 for x in xs)


# --------------------------------------------------------------------------- 3. Python vs C++, bit for bit
@pytest.fixture(scope="module")
def probe_exe():
    gxx = shutil.which("g++")
    if gxx is None or not PROBE_SRC.exists():
        pytest.skip("g++ (or the probe source) not available")
    WORK.mkdir(parents=True, exist_ok=True)
    exe = WORK / "detmath_probe.exe"
    newest = max(PROBE_SRC.stat().st_mtime, DETMATH_SRC.stat().st_mtime,
                 (CPP_DIR / "src" / "detmath.hpp").stat().st_mtime)
    if not exe.exists() or exe.stat().st_mtime < newest:
        cmd = [gxx, "-O2", "-std=c++17", "-ffp-contract=off", "-Wall", "-Wextra", "-Wpedantic",
               "-I", str(CPP_DIR / "src"), str(PROBE_SRC), str(DETMATH_SRC), "-o", str(exe)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr[-3000:]
    return exe


def _inputs():
    """Several hundred thousand doubles: the whole exp range, score-like values, the edges, tiny
    and subnormal numbers, and every special value."""
    rnd = random.Random(7)
    xs = [rnd.uniform(-745.5, 710.0) for _ in range(120000)]                    # whole exp range
    xs += [rnd.uniform(-40.0, 0.0) for _ in range(120000)]                      # score-like
    xs += [-rnd.random() * 10 ** rnd.uniform(-300, 0) for _ in range(40000)]    # tiny negatives
    xs += [rnd.uniform(-745.2, -745.0) for _ in range(2000)] + [rnd.uniform(709.7, 709.8) for _ in range(2000)]
    xs += [rnd.uniform(-709.0, -708.0) for _ in range(4000)]                    # subnormal-answer boundary
    xs += [rnd.random() for _ in range(100000)]                                 # the log1p domain
    xs += [math.exp(-rnd.uniform(0, 745)) for _ in range(60000)]                # what the log-loss really passes
    xs += [0.0, -0.0, 1.0, -1.0, 0.5, 1 - 2 ** -53, 709.782712893383973096, 709.7827128933841,
           -745.1332191019411, -745.13321910194122, -745.2, 710.0, -1000.0, 1e300, -1e300, math.inf, -math.inf,
           math.nan, 5e-324, -5e-324, 1e-320, 2.2250738585072014e-308, 1.7976931348623157e308]
    return xs


def test_python_and_cpp_return_identical_bits(probe_exe):
    xs = _inputs()
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "probe_in.txt").write_text("\n".join("%016x" % bits(x) for x in xs) + "\n")
    r = subprocess.run([str(probe_exe), str(WORK / "probe_in.txt"), str(WORK / "probe_out.txt")],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-500:]
    rows = [ln.split() for ln in (WORK / "probe_out.txt").read_text().splitlines()]
    assert len(rows) == len(xs)
    bad_exp, bad_log, shown = 0, 0, []
    for x, (ce, cl) in zip(xs, rows):
        cpp_exp = struct.unpack("<d", struct.pack("<Q", int(ce, 16)))[0]
        cpp_log = struct.unpack("<d", struct.pack("<Q", int(cl, 16)))[0]
        if not same_bits(tp.det_exp(x), cpp_exp):
            bad_exp += 1
            shown.append(("det_exp", x, tp.det_exp(x), cpp_exp))
        # det_log1p is only specified on [0, 1] and NaN; every x > -1 (and NaN) must still give the
        # same bits in both languages -- same steps in the same order -- even where it is not accurate.
        if (x != x or x > -1.0) and not same_bits(tp.det_log1p(x), cpp_log):
            bad_log += 1
            shown.append(("det_log1p", x, tp.det_log1p(x), cpp_log))
    assert bad_exp == 0 and bad_log == 0, (
        f"{len(xs)} inputs: det_exp differs on {bad_exp}, det_log1p on {bad_log}; first: {shown[:4]}")


# --------------------------------------------------------------------------- 4. what is built on them
def test_sigmoid_has_the_textbook_properties():
    assert tp.sigmoid(0.0) == 0.5 and tp.sigmoid(-0.0) == 0.5
    assert tp.sigmoid(math.inf) == 1.0 and tp.sigmoid(-math.inf) == 0.0
    assert math.isnan(tp.sigmoid(math.nan))
    rnd = random.Random(4)
    for _ in range(2000):
        t = rnd.uniform(-30, 30)          # (beyond |t| ~ 37 the answer rounds to exactly 0.0 / 1.0)
        s, s_neg = tp.sigmoid(t), tp.sigmoid(-t)
        assert 0.0 < s < 1.0 and abs((s + s_neg) - 1.0) <= 4e-16
        assert s == pytest.approx(1.0 / (1.0 + math.exp(-t)), rel=4e-16)
    for t in (-800.0, 800.0, -1e5, 1e5, 40.0, -40.0):                               # no overflow, no exception
        assert 0.0 <= tp.sigmoid(t) <= 1.0
    for t in (-800.0, 800.0, -1e5, 1e5):
        assert tp.sigmoid(t) in (0.0, 1.0)


def test_logloss_matches_the_textbook_formula():
    rnd = random.Random(5)
    for _ in range(2000):
        t, u = rnd.uniform(-30, 30), float(rnd.random() < 0.5)
        want = math.log1p(math.exp(t)) - u * t
        # (a correct, confident prediction -- u = 1 with t = +16 -- is a tiny number computed as
        # "16.0000001 - 16.0": both the textbook and the stable formula lose ~1 ulp of 16 = 3.6e-15)
        assert tp.logloss_term(t, u) == pytest.approx(want, rel=1e-13, abs=2e-14)
    assert tp.logloss_term(0.0, 1.0) == pytest.approx(math.log(2.0), rel=1e-15)
    assert tp.logloss_term(1000.0, 1.0) == pytest.approx(0.0, abs=1e-300)          # a sure, correct prediction
    assert tp.logloss_term(1000.0, 0.0) == pytest.approx(1000.0, rel=1e-15)        # a sure, wrong one
    assert math.isnan(tp.logloss_term(math.nan, 1.0))
