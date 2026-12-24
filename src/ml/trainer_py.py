"""
src/ml/trainer_py.py -- the Python REFERENCE implementation of notes/ML_SPEC.md.

PLAIN-ENGLISH OVERVIEW (read this first if you are not fluent in Python/ML)
----------------------------------------------------------------------------
This file trains small statistical models (ridge regression, elastic-net regression,
logistic regression, and a tiny gradient-boosted tree) to predict a number `y` from a
handful of feature columns, one "test row" at a time, always training only on data that
would have been available BEFORE that row's decision date ("walk-forward", like a real
trading desk would have to do -- never peek at the future). It also has three stand-alone
statistics tools used to sanity-check a strategy: `bootstrap` (how uncertain is a Sharpe
ratio?), `pbo` (did we just get lucky picking the best of many variants?), and `permtest`
(is a correlation just noise?).

There is a SECOND, independent implementation of this exact same math written in C++
(cpp/ml_trainer/, built by a different agent, for speed on the heavy loops). A separate
script runs both on the same inputs and checks the numbers agree almost exactly. For that
comparison to be meaningful, both programs must do their arithmetic in the EXACT same
order -- so this file is written in an unusually "low level" style for Python:

  - No `np.sum`, `np.mean`, `.sum()`, `.mean()`, `@`, or `np.dot` on arrays of numbers
    anywhere in the actual math. Those numpy functions add numbers up in a clever
    "pairwise" order for speed, which gives a (very slightly) different answer than a
    plain left-to-right loop. Instead we always use the small helper functions
    `seq_sum`/`seq_dot`/`seq_mean` below, which add numbers one at a time, in order,
    exactly like a simple `for` loop in C++ would.
  - Our own `splitmix64` random-number generator (not numpy's), so "random" choices are
    byte-for-byte identical between Python and C++ given the same seed.
  - Our own Cholesky solver (not `numpy.linalg.solve`), again so both languages take the
    exact same arithmetic steps.
  - Our own exp() and log1p() (`det_exp`, `det_log1p`), not `math.exp` / `math.log1p`: the
    maths libraries of Python and of the C++ compiler round the last bit differently, which made
    the logistic-regression answers of the two trainers drift apart (notes/ML_SPEC.md section 12).

Numpy is still used, but only as a convenient array CONTAINER (to hold numbers and index
into them) and for a few operations that are not "fuzzy" about order, such as building
boolean true/false masks, or computing distribution quantiles (numpy's default quantile
method for sorted data has a fixed, well defined answer regardless of summation order).

Sections in this file (search for the "# ===" banners):
  1. splitmix64 random-number generator
  2. Calendar date -> day-number helper (so "30 days after Jan 1" works across months)
  3. Sequential math helpers (seq_sum, seq_dot, seq_mean, variance, Cholesky solve, and the
     trainers' own exp/log1p -- det_exp / det_log1p -- which both languages compute identically)
  4. Dataset + config file loading (every input file goes through ONE line reader,
     read_text_lines, which refuses old Mac-style "\\r" line endings -- same as C++)
  5. Per-row preprocessing (standardizing features) shared by every model
  6. The four models: ridge, elastic-net ("enet"), logistic ("logit"), gradient boosting ("gbm")
  7. inner_cv: picks the best `lambda` (ridge/enet/logit only) by trying each candidate on
     a few inner folds before refitting on all the data
  8. walkforward: the outer loop that ties 4-7 together, one test row at a time, run in
     parallel across rows with joblib
  9. CSV reading/writing for the walkforward outputs (preds.csv / coefs.csv)
  10. The three "heavy statistics" tools: bootstrap, pbo (CSCV), permtest
  11. The command-line interface (so this file can be run with
      `python -m src.ml.trainer_py walkforward --data ... --config ... --out ... --coefs ...`)

A note on file formats for bootstrap/pbo/permtest: notes/ML_SPEC.md describes the MATH for
these three commands but not the exact file layout, since they are plumbing shared with the
C++ binary (built by a different agent) rather than part of the "literal" algorithm spec.
The choices made here (one-column CSV for a return series, a plain T-by-N numeric grid for
the PBO matrix, and a "<out>_summary.csv" companion file next to --out holding the single
summary number(s) such as the PBO value or the permutation p-value) are this file's own,
documented choice -- see notes/PROGRESS.md / the workflow summary for a flag to double-check
the C++ side reads/writes the same layout.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import math
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from joblib import Parallel, delayed

# Numbers and dates in the input files are plain ASCII text, as the C++ reader wants them. Python's own float(), int()
# and strip() take more: "1_0", digits of other alphabets ("\u0661" is an Arabic 1), other spaces ("\u00a01.5"). The two
# trainers would then read the same file differently, so every cell is checked against these patterns first.
_ASCII_SPACE = " \t\n\v\f\r"
_DECIMAL = re.compile(r"[+-]?(([0-9]+(\.[0-9]*)?|\.[0-9]+)(e[+-]?[0-9]+)?|inf(inity)?|nan)", re.IGNORECASE | re.ASCII)
_WHOLE = re.compile(r"[+-]?[0-9]+")
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")

# ======================================================================================
# 1. splitmix64 random-number generator (notes/ML_SPEC.md section 0)
# ======================================================================================
# All arithmetic below must wrap around at 2**64, exactly like an unsigned 64-bit integer
# would in C++. Python integers grow without limit, so we mask with MASK64 after every
# add/multiply/xor to simulate that wraparound by hand.
MASK64 = (1 << 64) - 1
_SM64_INC = 0x9E3779B97F4A7C15
_SM64_MUL1 = 0xBF58476D1CE4E5B9
_SM64_MUL2 = 0x94D049BB133111EB


class SplitMix64:
    """The ONE random-number generator used everywhere in this spec (never numpy's own
    random module), so that a given --seed produces the exact same "random" sequence of
    numbers in Python and in C++.

    Usage: rng = SplitMix64(seed); rng.next_u64() gives the next raw 64-bit integer;
    rng.below(m) gives a uniform integer in [0, m), per the spec's "next() % m" rule.
    """

    def __init__(self, seed: int):
        self.state = int(seed) & MASK64

    def next_u64(self) -> int:
        self.state = (self.state + _SM64_INC) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * _SM64_MUL1) & MASK64
        z = ((z ^ (z >> 27)) * _SM64_MUL2) & MASK64
        z = z ^ (z >> 31)
        return z & MASK64

    def below(self, m: int) -> int:
        """A uniform-ish integer in [0, m). Spec rule: next() % m."""
        return self.next_u64() % m


# ======================================================================================
# 2. Civil date (year, month, day) -> an integer "day number"
# ======================================================================================
# We need to compare dates like "2024-02-20" and "2024-03-01" by how many days apart they
# really are (not just by treating the date as the number 20240220, which would make
# February 28 -> March 1 look like a jump of -27!). days_from_civil() below is Howard
# Hinnant's well-known algorithm for turning a calendar date into a plain day-count
# (days since 1970-01-01, negative before that). It uses only integer +, -, *, // so it
# gives the exact same answer in Python and in C++ -- no floating point involved.
def days_from_civil(y: int, m: int, d: int) -> int:
    y = y - 1 if m <= 2 else y            # if Jan/Feb, treat as part of the PREVIOUS "civil year"
    era = (y if y >= 0 else y - 399) // 400
    yoe = y - era * 400                   # year-of-era, always in [0, 399]
    mp = (m - 3) if m > 2 else (m + 9)    # "month position": 0=Mar, 1=Apr, ..., 11=Feb
    doy = (153 * mp + 2) // 5 + d - 1     # day-of-year within that shifted year, [0, 365]
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy   # day-of-era, [0, 146096]
    return era * 146097 + doe - 719468


def parse_iso_date_to_days(s: str) -> int:
    """'YYYY-MM-DD' -> integer day number. Used for every decision_ts / target_end. Refuses every other spelling, and a
    month or day out of range, like date_utils.cpp ("2024-13-01" used to be read as 2025-01-01)."""
    t = s.strip(_ASCII_SPACE)
    if not _DATE.fullmatch(t):
        raise ValueError(f"bad ISO date {s!r} (expected YYYY-MM-DD)")
    y, m, d = int(t[:4]), int(t[5:7]), int(t[8:])
    if not 1 <= m <= 12 or not 1 <= d <= 31:
        raise ValueError(f"bad ISO date {s!r} (month or day out of range)")
    return days_from_civil(y, m, d)


# ======================================================================================
# 3. Sequential math helpers -- the heart of the "both languages must agree" rule
# ======================================================================================
def seq_sum(values) -> float:
    """Add up `values` one at a time, left to right. NOT the same as np.sum (which uses a
    faster but order-different 'pairwise' summation) -- that tiny difference is exactly
    what this helper exists to avoid."""
    total = 0.0
    for v in values:
        total += float(v)
    return total


def seq_dot(a, b) -> float:
    """Sequential dot product: sum_i a[i]*b[i], one multiply-add at a time, in order."""
    total = 0.0
    for x, y in zip(a, b):
        total += float(x) * float(y)
    return total


def seq_mean(values) -> float:
    n = len(values)
    if n == 0:
        return float("nan")
    return seq_sum(values) / n


def seq_var(values, ddof: int, mean: Optional[float] = None) -> float:
    """Two-pass variance (spec section 0): the mean is computed first (sequentially), THEN
    a second sequential pass sums the squared deviations from that mean. ddof=0 is the
    "population" variance (divide by n); ddof=1 is the "sample" variance (divide by n-1).
    """
    n = len(values)
    if n - ddof <= 0:
        return float("nan")
    m = seq_mean(values) if mean is None else mean
    total = 0.0
    for v in values:
        d = float(v) - m
        total += d * d
    return total / (n - ddof)


def is_constant(vals) -> bool:
    """True if all values are the same up to rounding. The computed sd of such a series is not exactly 0 (0.1 fifty times
    gives 1e-17), so dividing by it would turn rounding noise into a huge Sharpe ratio or a correlation."""
    lo, hi = float(np.min(vals)), float(np.max(vals))
    return hi - lo <= 1e-12 * max(abs(lo), abs(hi))


def div_or_nan(numerator: float, n: int) -> float:
    """numerator / n, but returns NaN instead of RAISING when n == 0.

    ML_SPEC.md section 8 explicitly allows min_train=0 (a row "trained" on an empty
    set), so the training-set size `n` that every model below divides by can legally
    be 0. Every single division site this helper replaces is a SUM OVER n TRAINING
    ROWS divided by that same n -- and a sum over zero rows is always exactly 0.0, so
    the mathematically-correct IEEE-754 answer is 0.0/0.0 = NaN. C++ gets this for
    free (its '/' operator on two `double`s never raises), but Python's '/' raises
    ZeroDivisionError on ANY division by zero, even 0.0/0 -- which used to crash the
    whole walk-forward the instant a row's training set was empty, instead of
    quietly producing the NaN prediction the C++ side already did (see
    notes/ML_SPEC.md "Integration notes", pass 3).
    """
    return float("nan") if n == 0 else numerator / n


def soft_threshold(a: float, t: float) -> float:
    """S(a, t) = sign(a) * max(|a| - t, 0). Used by the elastic-net coordinate descent.

    Written to be the SAME arithmetic, step for step, as C++'s soft_threshold in
    cpp/ml_trainer/src/models.cpp, including what happens to odd inputs:
      * mag = |a| - t is the amount left after shrinking toward zero;
      * if mag <= 0 the answer is exactly 0;
      * otherwise the answer is mag with the sign of a (a >= 0 counts as +, so -0.0 is +).
    Two details matter (notes/ML_SPEC.md section 10):
      * a NaN input must give a NaN answer (mag is NaN, "NaN <= 0" is False, so we fall
        through to the multiply, and sign * NaN = NaN). The old branchy version
        ("if a > t ... if a < -t ... else 0.0") turned NaN into 0.0, silently hiding the
        problem, and the C++ side gave NaN -- the two trainers then disagreed;
      * a NEGATIVE t (a nonsense negative lambda) is shrunk "away from zero" by this
        formula, exactly like C++; the old branchy version only matched for t >= 0.
    """
    mag = abs(a) - t
    if mag <= 0.0:
        return 0.0
    return (1.0 if a >= 0.0 else -1.0) * mag


# --- the trainers' OWN exp() and log1p() (notes/ML_SPEC.md section 12) --------------------
# Python's math.exp / math.log1p and the C++ compiler's exp / log1p round the last bit
# differently (about 1 input in 200 for exp, 1 in 5 for log1p -- measured). Logistic regression
# compares two almost-equal objective values to decide its step size, so that 1e-16 difference
# made the two trainers' answers drift apart by up to ~2e-8. The fix: both trainers use these
# two functions instead, which perform the SAME sequence of + - * / (all correctly rounded by any
# IEEE-754 computer) and exact power-of-two scalings, so they return the same bits.
# cpp/ml_trainer/src/detmath.cpp is the other half -- change one, change the other
# (tests/test_ml_detmath.py checks the two against each other on over a million inputs).
_INV_LN2 = 1.44269504088896338700e+00        # 1 / ln 2
_LN2_HI = 6.93147180369123816490e-01         # ln 2, high part (21 trailing zero bits: k * _LN2_HI is exact)
_LN2_LO = 1.90821492927058770002e-10         # ln 2 - _LN2_HI
_EXP_OVERFLOW = 7.09782712893383973096e+02   # above this exp(x) is +infinity
_EXP_UNDERFLOW = -7.45133219101941108420e+02  # below this exp(x) rounds to 0
_EXP_C14 = 1.0 / math.factorial(14)           # 1/14!   (n! is an exact float up to 18!, the division is rounded once)
_EXP_C13_TO_C2 = tuple(1.0 / math.factorial(n) for n in range(13, 1, -1))   # 1/13!, 1/12!, ..., 1/2!
_LOG1P_TERMS = 20
_LOG1P_LAST = 1.0 / float(2 * (_LOG1P_TERMS - 1) + 3)                         # 1/41
_LOG1P_REST = tuple(1.0 / float(2 * m + 3) for m in range(_LOG1P_TERMS - 2, -1, -1))   # 1/39, 1/37, ..., 1/3
# 2**e exactly for e = -1022..1023 (table index e + 1022), built from the bit pattern of the double
_POW2 = [struct.unpack("<d", struct.pack("<Q", (e + 1023) << 52))[0] for e in range(-1022, 1024)]


def det_exp(x: float) -> float:
    """exp(x) for any x, using only + - * / and exact power-of-two scalings (spec section 12).
    NaN gives NaN; x above ~709.78 gives +inf; x below ~-745.13 gives 0.0. About 1 ulp accurate."""
    x = float(x)          # a plain Python float: the callers pass numpy.float64 scores, whose arithmetic is
    #                       ~3x slower (same IEEE results either way)
    if x != x:
        return x                                  # NaN in, NaN out
    if x > _EXP_OVERFLOW:
        return math.inf
    if x < _EXP_UNDERFLOW:
        return 0.0
    # 1. x = k*ln2 + r with k a whole number and |r| <= ln2/2 (about 0.35)
    kf = float(math.floor(x * _INV_LN2 + 0.5))
    r = (x - kf * _LN2_HI) - kf * _LN2_LO
    # 2. exp(r) = 1 + r + r*r*Q(r), Q(r) = 1/2! + r/3! + ... + r^12/14!  (Horner, innermost first)
    q = _EXP_C14
    for c in _EXP_C13_TO_C2:
        q = q * r + c
    p = 1.0 + (r + (r * r) * q)
    # 3. exp(x) = p * 2**k. Exact, except for a subnormal answer (k < -1000), which is scaled in
    #    two steps so that the very last multiplication is the only rounding.
    k = int(kf)
    if k > 1000:
        return (p * _POW2[k - 1000 + 1022]) * _POW2[1000 + 1022]
    if k < -1000:
        return (p * _POW2[k + 1000 + 1022]) * _POW2[-1000 + 1022]
    return p * _POW2[k + 1022]


def det_log1p(z: float) -> float:
    """log(1 + z) for z in [0, 1] (the log-loss only ever passes z = exp(-|t|)), using only
    + - * / (spec section 12). NaN gives NaN, 0 gives 0. About 2 ulp accurate."""
    z = float(z)          # plain Python float (see det_exp)
    if z != z or z == 0.0:
        return z                                  # NaN in, NaN out; log1p(+-0) = +-0
    # log(1+z) = 2*atanh(s), s = z/(2+z) in (0, 1/3], atanh(s) = s + s^3/3 + s^5/5 + ...
    s = z / (2.0 + z)
    w = s * s
    r = _LOG1P_LAST
    for c in _LOG1P_REST:
        r = r * w + c
    two_s = 2.0 * s
    return two_s + two_s * (w * r)


def sigmoid(t: float) -> float:
    """Numerically-stable logistic sigmoid (spec section 3, 'logit'), built on det_exp."""
    if t >= 0:
        return 1.0 / (1.0 + det_exp(-t))
    e = det_exp(t)
    return e / (1.0 + e)


def logloss_term(t: float, u: float) -> float:
    """Stable per-sample log-loss for score t and label u in {0,1} (spec section 3, 'logit'):
    log(1+exp(t)) - u*t, rewritten so it never overflows: log1p(exp(-|t|)) + max(t,0) - u*t,
    with the trainers' own det_log1p / det_exp (spec section 12).
    """
    return det_log1p(det_exp(-abs(t))) + max(t, 0.0) - u * t


# --- Cholesky (L L^T) solve, with loops in index order (spec section 0) -------------------
def cholesky_decompose(A: np.ndarray) -> Optional[np.ndarray]:
    """A: symmetric p x p matrix. Returns lower-triangular L with L @ L.T == A, built one
    entry at a time (the standard "Cholesky-Crout" loop order), or None if a diagonal pivot
    is <= 1e-14 (per spec: that means the fit has failed -> caller must report NaN)."""
    p = A.shape[0]
    L = np.zeros((p, p), dtype=np.float64)
    for i in range(p):
        for j in range(i + 1):
            s = 0.0
            for k in range(j):
                s += L[i, k] * L[j, k]
            if i == j:
                pivot = A[i, i] - s
                if pivot <= 1e-14:
                    return None
                L[i, j] = math.sqrt(pivot)
            else:
                L[i, j] = (A[i, j] - s) / L[j, j]
    return L


def cholesky_solve(A: np.ndarray, rhs) -> Optional[np.ndarray]:
    """Solve A x = rhs for symmetric positive-definite A, via Cholesky + forward/back
    substitution (both loops run in ascending index order)."""
    L = cholesky_decompose(A)
    if L is None:
        return None
    p = A.shape[0]
    y = np.zeros(p, dtype=np.float64)
    for i in range(p):
        s = 0.0
        for k in range(i):
            s += L[i, k] * y[k]
        y[i] = (rhs[i] - s) / L[i, i]
    x = np.zeros(p, dtype=np.float64)
    for i in range(p - 1, -1, -1):
        s = 0.0
        for k in range(i + 1, p):
            s += L[k, i] * x[k]
        x[i] = (y[i] - s) / L[i, i]
    return x


# ======================================================================================
# 4. Dataset + config loading (notes/ML_SPEC.md section 1)
# ======================================================================================
@dataclass
class Dataset:
    row_ids: List[str]
    decision_ts: List[str]            # original text, echoed back unchanged in the output
    target_end: List[str]
    day_decision: np.ndarray          # int64, one per row -- decision_ts as a day-number
    day_target: np.ndarray            # int64, one per row -- target_end as a day-number
    y: np.ndarray                     # float64, NaN where the target is not realized yet
    X: np.ndarray                     # float64, n_rows x n_features, NaN where missing
    feature_names: List[str]


def decimal_number(s: str) -> float:
    t = s.strip(_ASCII_SPACE)
    if not _DECIMAL.fullmatch(t):
        raise ValueError(f"not a number: {s!r}")
    return float(t)


def whole_number(s: str) -> int:
    t = s.strip(_ASCII_SPACE)
    if not _WHOLE.fullmatch(t):
        raise ValueError(f"not a whole number: {s!r}")
    return int(t)


def _parse_float_or_nan(s: str) -> float:
    return float("nan") if s.strip(_ASCII_SPACE) == "" else decimal_number(s)


def split_csv_line(line: str) -> List[str]:
    """Cuts a line at every comma, like split_csv_line() in cli_utils.cpp. Quoted cells are refused by both trainers: one
    could hide a comma, and a reader that knows no quotes would then shift every cell after it."""
    if '"' in line:
        raise ValueError(f"quoted cells are not supported: {line[:80]!r}")
    return line.split(",")


def read_text_lines(path) -> List[str]:
    """Reads a text file and returns its lines as a list of strings, line endings removed.

    Plain words: this is the ONE place every input file (dataset, config, series, matrix) is
    read, and it mirrors read_text_lines() in cpp/ml_trainer/src/cli_utils.cpp so the two
    trainers split a file into lines in exactly the same way:
      * lines end at "\\n"; a "\\r" directly before it (Windows "\\r\\n") is dropped;
      * a file that ends with a newline does not get an extra empty last line;
      * a "\\r" that is NOT followed by "\\n" (classic-Mac / Excel "CSV (Macintosh)"
        line endings) is refused with a clear error. Python's own text mode would quietly
        treat such a "\\r" as a line break while the C++ reader saw the whole file as ONE
        long line and wrote an empty result with exit code 0 -- the two trainers must
        never disagree like that, so both now say "no" (notes/ML_SPEC.md section 10).
    """
    # newline="": hand over the raw characters untouched. UTF-8 on every computer; "surrogateescape" carries bytes that
    # are not UTF-8 through to the output file unchanged, as the C++ trainer does.
    with open(path, newline="", encoding="utf-8", errors="surrogateescape") as f:
        text = f.read()
    lone_cr = re.search("\r(?!\n)", text)  # a "\r" with no "\n" right after it = not Windows endings
    if lone_cr:
        raise ValueError(
            f"{path}: found a carriage return ('\\r') that is not followed by a newline "
            f"(character {lone_cr.start()}); old Mac-style line endings are not supported -- "
            "re-save the file with LF or CRLF line endings")
    lines = text.split("\n")
    if lines[-1] == "":                    # the file ended with a newline (or is completely empty)
        lines.pop()
    return [ln[:-1] if ln.endswith("\r") else ln for ln in lines]


_NO_TARGET_DAY = 2 ** 62        # day number of a blank target_end: later than every decision


def load_dataset(path) -> Dataset:
    """Reads the dataset CSV described in ML_SPEC.md section 1:
    row_id,decision_ts,target_end,y,<feature columns...> -- sorted by decision_ts already.
    Refuses the same files as read_dataset_csv() in csv_io.cpp.
    """
    # Lines that are only spaces/tabs are formatting noise (the C++ reader skips them too).
    lines = [ln for ln in read_text_lines(path) if ln.strip(_ASCII_SPACE) != ""]
    if not lines:
        raise ValueError(f"dataset file is empty: {path}")
    header = split_csv_line(lines[0])
    if header[:4] != ["row_id", "decision_ts", "target_end", "y"]:
        raise ValueError(f"unexpected dataset header: {header}")
    feature_names = header[4:]

    row_ids, decision_ts, target_end = [], [], []
    day_decision, day_target = [], []
    y_list: List[float] = []
    x_rows: List[List[float]] = []
    # Spec section 1 requires the file to already be sorted by decision_ts
    # (ascending, ties allowed). The C++ reader (csv_io.cpp) refuses a file
    # that is not sorted, because inner_cv's folds are FILE-order contiguous
    # chunks and its purge rule compares against the FIRST decision_ts of the
    # validation chunk -- an unsorted file would silently leak a not-yet-
    # realized target into an inner-training fold. This reader used to skip
    # that check entirely and just trust the file; now it checks the same way,
    # row by row, as rows are read (notes/ML_SPEC.md "Integration notes").
    prev_decision_day: Optional[int] = None
    for line in lines[1:]:
        row = split_csv_line(line)
        if len(row) != len(header):
            raise ValueError(f"ragged row in {path}: expected {len(header)} columns, got {len(row)}: {line[:80]!r}")
        # row_id / decision_ts / target_end are echoed back into preds.csv: strip stray
        # spaces ("a, 2020-01-01") exactly like the C++ reader does, so both write the same text.
        row_id, dec_text, te_text = (cell.strip(_ASCII_SPACE) for cell in row[:3])
        if row_id == "":
            raise ValueError(f"empty row_id in {path}: {line[:80]!r}")
        day_dec = parse_iso_date_to_days(dec_text)
        if prev_decision_day is not None and day_dec < prev_decision_day:
            raise ValueError(
                f"decision_ts not sorted ascending at row_id={row_id!r} in {path} "
                f"(decision_ts={dec_text!r} is before the previous row's)"
            )
        prev_decision_day = day_dec
        y = _parse_float_or_nan(row[3])
        if te_text != "":
            day_te = parse_iso_date_to_days(te_text)
            # Such a row would count as realized for test rows decided months before its own features existed.
            if day_te < day_dec:
                raise ValueError(f"target_end is before decision_ts at row_id={row_id!r} in {path}")
        elif math.isnan(y):
            day_te = _NO_TARGET_DAY            # not realized yet: the row is predicted, but never trained on
        else:
            raise ValueError(f"row_id={row_id!r} in {path} has a value for y but target_end is blank")
        row_ids.append(row_id)
        decision_ts.append(dec_text)
        target_end.append(te_text)
        day_decision.append(day_dec)
        day_target.append(day_te)
        y_list.append(y)
        x_rows.append([_parse_float_or_nan(v) for v in row[4:]])

    return Dataset(
        row_ids=row_ids,
        decision_ts=decision_ts,
        target_end=target_end,
        day_decision=np.array(day_decision, dtype=np.int64),
        day_target=np.array(day_target, dtype=np.int64),
        y=np.array(y_list, dtype=np.float64),
        X=np.array(x_rows, dtype=np.float64) if x_rows else np.zeros((0, len(feature_names))),
        feature_names=feature_names,
    )


@dataclass
class Config:
    model: str = "ridge"
    lam: float = 1.0                  # config key is "lambda"; `lambda` is a python keyword
    alpha: float = 0.5
    min_train: int = 36
    embargo_days: int = 0
    inner_cv: int = 0
    lambda_grid: List[float] = field(default_factory=lambda: [0.01, 0.1, 1.0, 10.0, 100.0])
    inner_folds: int = 5
    gbm_n_trees: int = 100
    gbm_lr: float = 0.05
    gbm_max_depth: int = 2
    gbm_min_leaf: int = 5
    max_iter: int = 10000
    tol: float = 1e-10
    n_threads: int = 0


_CONFIG_DEFAULTS = {
    "model": "ridge", "lambda": "1.0", "alpha": "0.5", "min_train": "36", "embargo_days": "0",
    "inner_cv": "0", "lambda_grid": "0.01,0.1,1,10,100", "inner_folds": "5",
    "gbm_n_trees": "100", "gbm_lr": "0.05", "gbm_max_depth": "2", "gbm_min_leaf": "5",
    "max_iter": "10000", "tol": "1e-10", "n_threads": "0",
}


def _model_name(s: str) -> str:
    if s not in ("ridge", "enet", "logit", "gbm"):
        raise ValueError(f"unknown model {s!r} (expected ridge, enet, logit or gbm)")
    return s


def _bounded_int(lo: int, hi: int):
    def parse(s: str) -> int:
        v = whole_number(s)
        if not lo <= v <= hi:
            raise ValueError(f"value {v} is outside the allowed range [{lo}, {hi}]")
        return v
    return parse


def _number_list(s: str) -> List[float]:
    parts = s.split(",")
    if len(parts) > 1 and parts[-1] == "":      # one comma at the very end is allowed, like in C++
        parts.pop()
    return [decimal_number(part) for part in parts]


_int32 = _bounded_int(-2 ** 31, 2 ** 31 - 1)
_CONFIG_KEYS = {        # key in the file -> (field of Config, how to read it); the same limits as config.cpp
    "model": ("model", _model_name), "lambda": ("lam", decimal_number), "alpha": ("alpha", decimal_number),
    "min_train": ("min_train", _int32), "embargo_days": ("embargo_days", _int32), "inner_cv": ("inner_cv", _bounded_int(0, 1)),
    "lambda_grid": ("lambda_grid", _number_list), "inner_folds": ("inner_folds", _bounded_int(-1_000_000, 1_000_000)),
    "gbm_n_trees": ("gbm_n_trees", _int32), "gbm_lr": ("gbm_lr", decimal_number), "gbm_max_depth": ("gbm_max_depth", _int32),
    "gbm_min_leaf": ("gbm_min_leaf", _bounded_int(-1_000_000, 1_000_000)), "max_iter": ("max_iter", _int32),
    "tol": ("tol", decimal_number), "n_threads": ("n_threads", _int32),
}


def load_config(path) -> Config:
    """Reads a plain `key=value` text file (one setting per line, '#' comments allowed). `model` is required; any other
    key not present falls back to the default from notes/ML_SPEC.md section 1. Unknown keys are ignored. Refuses the same
    files as parse_config_file() in config.cpp: a setting that cannot be read must not become the default."""
    cfg = Config(**{name: parse(_CONFIG_DEFAULTS[key]) for key, (name, parse) in _CONFIG_KEYS.items()})
    model_seen = False
    for no, line in enumerate(read_text_lines(path), start=1):      # same line splitting as C++ (a bare "\r" is refused)
        if no == 1:
            line = line.removeprefix("\ufeff")          # byte-order mark of some Windows editors, not part of the first key
        line = line.strip(_ASCII_SPACE)
        if not line or line.startswith("#"):
            continue
        key, equals, val = line.partition("=")
        key = key.strip(_ASCII_SPACE)
        if not equals:
            raise ValueError(f"config line {no} in {path} is not of the form key=value: {line!r}")
        if key not in _CONFIG_KEYS:
            continue
        name, parse = _CONFIG_KEYS[key]
        try:
            setattr(cfg, name, parse(val.strip(_ASCII_SPACE)))
        except ValueError as e:
            raise ValueError(f"config line {no} ({key}) in {path}: {e}") from None
        model_seen = model_seen or key == "model"
    if not model_seen:
        raise ValueError(f"missing required config key 'model' in {path}")
    if cfg.gbm_min_leaf < 1:
        raise ValueError(f"gbm_min_leaf must be >= 1 (got {cfg.gbm_min_leaf}) in {path}")
    if cfg.embargo_days < 0:         # it would let a row train on targets that end after its decision
        raise ValueError(f"embargo_days must be >= 0 (got {cfg.embargo_days}) in {path}")
    return cfg


# ======================================================================================
# 5. Per-row preprocessing: standardize features using ONLY the training rows (spec sec. 2)
# ======================================================================================
def standardize_fit(X_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each feature column, computes the training mean/sd from its non-NaN values only
    (two-pass, sequential), and marks a feature "dropped" if it has no non-NaN training
    values at all, or its population sd is below 1e-12 (spec section 2), or its sd is not
    a finite number (spec section 10 -- see the comment inside the loop).

    Returns (means, sds, dropped), each of length p (= number of feature columns).
    """
    n, p = X_train.shape
    means = np.zeros(p)
    sds = np.zeros(p)
    dropped = np.zeros(p, dtype=bool)
    for k in range(p):
        vals = [v for v in X_train[:, k] if not math.isnan(v)]
        if len(vals) == 0:
            dropped[k] = True
            continue
        m = seq_mean(vals)
        var = seq_var(vals, ddof=0, mean=m)
        sd = math.sqrt(var)
        means[k] = m
        sds[k] = sd
        # Drop a near-constant feature (sd < 1e-12) -- AND a feature whose sd is not a
        # finite number (notes/ML_SPEC.md section 10). That happens when the column holds a
        # literal inf (a ratio that divided by zero; pandas writes it as "inf") or when the
        # values are so large that their sum overflows: the mean is then inf or NaN and
        # the sd is NaN or inf. "NaN < 1e-12" is False, so without this extra test such a
        # feature was KEPT, every standardized value became NaN, and the models then
        # disagreed about what to do with NaN (see soft_threshold / the gbm split scan).
        # Dropping it instead means: this fit simply ignores the unusable column (its
        # standardized value is 0, its coefficient is 0, it is not counted in
        # n_features_used) and every other feature is fitted normally. C++ does the same.
        if sd < 1e-12 or not math.isfinite(sd):
            dropped[k] = True
    return means, sds, dropped


def standardize_row(row: np.ndarray, means: np.ndarray, sds: np.ndarray, dropped: np.ndarray) -> np.ndarray:
    """Applies an already-fitted standardization to one row (train or test): (x-mean)/sd,
    with a dropped feature or a NaN value standardizing to exactly 0.0 (spec section 2).
    An infinite value counts as missing too: one "inf" in the row to predict would otherwise
    make the prediction infinite."""
    p = row.shape[0]
    out = np.zeros(p)
    for k in range(p):
        if dropped[k]:
            continue
        v = row[k]
        if not math.isfinite(v):
            continue
        out[k] = (v - means[k]) / sds[k]
    return out


def standardize_matrix(X: np.ndarray, means: np.ndarray, sds: np.ndarray, dropped: np.ndarray) -> np.ndarray:
    n, p = X.shape
    out = np.zeros((n, p))
    for r in range(n):
        out[r, :] = standardize_row(X[r, :], means, sds, dropped)
    return out


# ======================================================================================
# 6. The four models (notes/ML_SPEC.md section 3)
# ======================================================================================
# Every fit_* function below takes an ALREADY-STANDARDIZED training matrix Xp (n x p) and
# the raw training y values, and returns the fitted coefficients -- it does NOT predict on
# the test row itself, so the exact same fit_* function can be reused by both the main
# walk-forward loop (section 8) and the inner_cv lambda search (section 7).

def fit_ridge(Xp: np.ndarray, y: np.ndarray, lam: float) -> Optional[Tuple[float, np.ndarray]]:
    """Ridge: solve (X'^T X'/n + lambda*I) b = X'^T (y - ybar)/n via Cholesky.
    Returns (ybar, b), or None if the Cholesky pivot check fails (fit has failed)."""
    n, p = Xp.shape
    ybar = seq_mean(y)
    yc = [float(y[i]) - ybar for i in range(n)]
    cols = [Xp[:, k] for k in range(p)]
    A = np.zeros((p, p), dtype=np.float64)
    rhs = np.zeros(p, dtype=np.float64)
    for a in range(p):
        for b in range(a, p):
            v = div_or_nan(seq_dot(cols[a], cols[b]), n)   # n may be 0 -- see div_or_nan
            A[a, b] = v
            A[b, a] = v
        A[a, a] += lam
        rhs[a] = div_or_nan(seq_dot(cols[a], yc), n)
    b_vec = cholesky_solve(A, rhs)
    if b_vec is None:
        return None
    return ybar, b_vec


def fit_enet(Xp: np.ndarray, y: np.ndarray, lam: float, alpha: float,
             max_iter: int, tol: float) -> Tuple[float, np.ndarray]:
    """Elastic net via cyclic coordinate descent (spec section 3, 'enet'). Always succeeds
    (no Cholesky pivot involved) -- returns (ybar, b)."""
    n, p = Xp.shape
    ybar = seq_mean(y)
    r = [float(y[i]) - ybar for i in range(n)]       # residual y - ybar - X'b, starts at b=0
    b = [0.0] * p
    cols = [Xp[:, k] for k in range(p)]
    z = [div_or_nan(seq_dot(cols[k], cols[k]), n) for k in range(p)]   # n may be 0
    thresh = lam * alpha
    for _sweep in range(max_iter):
        max_delta = 0.0
        for k in range(p):
            xk = cols[k]
            # "un-do" feature k's own contribution to the residual before scoring it
            s = 0.0
            for i in range(n):
                s += xk[i] * (r[i] + xk[i] * b[k])
            rho = div_or_nan(s, n)
            denom = z[k] + lam * (1.0 - alpha)
            b_new = 0.0 if denom <= 1e-14 else soft_threshold(rho, thresh) / denom
            delta = b_new - b[k]
            if delta != 0.0:
                for i in range(n):
                    r[i] -= xk[i] * delta
            b[k] = b_new
            if abs(delta) > max_delta:
                max_delta = abs(delta)
        if max_delta < tol:
            break
    return ybar, np.array(b, dtype=np.float64)


def fit_logit(Xp: np.ndarray, y: np.ndarray, lam: float,
              max_iter: int, tol: float) -> Optional[Tuple[float, np.ndarray]]:
    """L2-penalized logistic regression via damped Newton's method (spec section 3, 'logit').
    Label u_j = 1 if y_j > 0 else 0. Returns (b0, b), or None if a Cholesky solve of the
    Hessian ever fails."""
    n, p = Xp.shape
    u = [1.0 if float(yy) > 0 else 0.0 for yy in y]
    cols = [Xp[:, k] for k in range(p)]
    theta = [0.0] * (p + 1)     # theta[0] = intercept b0, theta[1:] = b

    def scores(th):
        b0 = th[0]
        out = []
        for i in range(n):
            t = b0
            for k in range(p):
                t += cols[k][i] * th[k + 1]
            out.append(t)
        return out

    def objective(th):
        ts = scores(th)
        total = 0.0
        for i in range(n):
            total += logloss_term(ts[i], u[i])
        total = div_or_nan(total, n)   # n may be 0 (min_train=0) -- see div_or_nan
        reg = 0.0
        for k in range(p):
            reg += th[k + 1] * th[k + 1]
        return total + 0.5 * lam * reg

    for _it in range(100):
        ts = scores(theta)
        sig = [sigmoid(t) for t in ts]
        w = [sig[i] * (1.0 - sig[i]) for i in range(n)]

        g = [0.0] * (p + 1)
        g[0] = div_or_nan(seq_sum([sig[i] - u[i] for i in range(n)]), n)   # n may be 0
        for k in range(p):
            s = 0.0
            for i in range(n):
                s += (sig[i] - u[i]) * cols[k][i]
            g[k + 1] = div_or_nan(s, n) + lam * theta[k + 1]

        # HESSIAN ORDER -- the one order notes/ML_SPEC.md section 3 ("Order of the gradient and
        # Hessian") writes down for BOTH trainers (reason: section 11). Every entry is a sequential
        # sum over the rows, divided by n at the end. Only the UPPER triangle (a <= b) is
        # computed, each term as (w_i * x_ia) * x_ib with the LOWER feature index a multiplied
        # first, and the lower triangle is then a plain COPY of the upper one. This matters
        # because Cholesky reads only the lower triangle, and (w*x_a)*x_b can differ from
        # (w*x_b)*x_a in the last bit. The C++ trainer (models.cpp fit_logit) does exactly this;
        # it used to fill every entry as (w * x_row) * x_column instead, so its lower triangle
        # (the half Cholesky reads) disagreed with this one and the two solved slightly
        # different matrices (coefficients off by up to ~1e-8).
        H = np.zeros((p + 1, p + 1), dtype=np.float64)
        H[0, 0] = div_or_nan(seq_sum(w), n)
        for k in range(p):
            s = 0.0
            for i in range(n):
                s += w[i] * cols[k][i]
            v = div_or_nan(s, n)
            H[0, k + 1] = v
            H[k + 1, 0] = v
        for a in range(p):
            for b in range(a, p):
                s = 0.0
                for i in range(n):
                    s += w[i] * cols[a][i] * cols[b][i]
                v = div_or_nan(s, n)
                if a == b:
                    v += lam
                H[a + 1, b + 1] = v
                H[b + 1, a + 1] = v
        for d in range(p + 1):
            H[d, d] += 1e-12     # spec: add 1e-12 to every diagonal entry, always

        delta = cholesky_solve(H, np.array(g, dtype=np.float64))
        if delta is None:
            return None

        obj0 = objective(theta)
        s_step = 1.0
        cand = theta
        used_step = s_step        # the step size that actually produced `cand` below --
        # Spec section 3: "step size s = 1, halve (up to 30 times) until objective(theta -
        # s*delta) <= objective(theta)". Trying s = 1 and then halving up to 30 times means
        # 31 trial step sizes in total: 1, 1/2, 1/4, ..., 2**-30. (An earlier version had
        # `range(30)`, one trial short: whenever the objective was flat at rounding-noise
        # level -- tiny lambda, tol = 0, nearly separable labels -- no step was accepted, and
        # this loop then settled for 2**-29 where the spec (and C++) take 2**-30. That was
        # a real, ~1e-8 disagreement that the old "libm noise" excuse in the tests hid.)
        # If NO trial is accepted, the LAST one tried (2**-30) is used, same as C++.
        for _halve in range(31):  # kept separate from s_step, which this loop keeps halving
            cand = [theta[i] - s_step * delta[i] for i in range(p + 1)]
            used_step = s_step
            if objective(cand) <= obj0:
                break
            s_step *= 0.5
        max_step = max(abs(used_step * delta[i]) for i in range(p + 1))
        theta = cand
        if max_step < tol:
            break

    return theta[0], np.array(theta[1:], dtype=np.float64)


# --- gradient boosting (spec section 3, 'gbm') -----------------------------------------
class _GbmNode:
    """One node of one regression tree. A leaf has is_leaf=True and a `value`; an internal
    node routes a row left (x <= threshold) or right using `feature`/`threshold`."""
    __slots__ = ("is_leaf", "feature", "threshold", "left", "right", "value")

    def __init__(self):
        self.is_leaf = True
        self.feature = -1
        self.threshold = 0.0
        self.left: Optional["_GbmNode"] = None
        self.right: Optional["_GbmNode"] = None
        self.value = 0.0


def _grow_gbm_tree(indices: List[int], depth: int, Xp: np.ndarray, r: List[float],
                    max_depth: int, min_leaf: int, active_features: List[int], lr: float) -> _GbmNode:
    node = _GbmNode()
    n_node = len(indices)
    total = seq_sum([r[i] for i in indices])

    if depth == max_depth or n_node < 2 * min_leaf:
        # n_node can legally be 0 here: min_train=0 lets the very first row train on
        # an empty set, which starts gbm's root node with zero sample rows (ML_SPEC.md
        # sec. 8) -- div_or_nan keeps this a NaN leaf value instead of a crash.
        node.value = lr * div_or_nan(total, n_node)
        return node

    best_gain = -math.inf
    best_feature = -1
    best_threshold = 0.0
    for k in active_features:
        # sort this node's rows by (feature value, row index), both ascending -- a stable
        # sort on just the value would already do this, but sorting the (value, index)
        # pair makes the tie-break on row index explicit, per spec section 3.
        order = sorted(indices, key=lambda i: (Xp[i, k], i))
        vals = [Xp[i, k] for i in order]
        n_s = len(order)
        prefix = [0.0] * (n_s + 1)
        running = 0.0
        for c in range(n_s):
            running += r[order[c]]
            prefix[c + 1] = running
        total_s = prefix[n_s]
        for c in range(min_leaf, n_s - min_leaf + 1):
            # Spec section 3: a cut is a candidate only "where value[c-1] < value[c]".
            # Written as "not (a < b)" -- exactly like C++ (`!(v_prev < v_cur)`) -- and
            # NOT as "a == b": the two differ when a value is NaN (every comparison with
            # NaN is False, so "NaN == NaN" is False and the old test would have let a NaN
            # pair through as a split candidate with a NaN threshold, i.e. an EMPTY left
            # child and a NaN leaf). After section 10's drop-non-finite-feature rule a
            # kept feature never holds NaN here, but the literal test costs nothing.
            if not (vals[c - 1] < vals[c]):
                continue        # not a distinct split point
            nL, nR = c, n_s - c
            sL = prefix[c]
            sR = total_s - sL
            gain = (sL * sL) / nL + (sR * sR) / nR - (total_s * total_s) / n_s
            if gain > best_gain:
                best_gain = gain
                best_feature = k
                # threshold = midpoint of the two neighbouring (distinct) values.
                # BUG FIX (notes/ML_SPEC.md "Integration notes"): when vals[c-1] and
                # vals[c] are ADJACENT doubles, their true mathematical average can
                # round to exactly vals[c] -- then "x <= threshold" below would pull
                # the vals[c] rows into the LEFT child too (even leaving the right
                # child empty, which used to raise ZeroDivisionError a few lines
                # down in the recursive call). Falling back to vals[c-1] keeps the
                # threshold strictly between the two groups, since vals[c-1] < vals[c].
                mid = (vals[c - 1] + vals[c]) / 2.0
                best_threshold = vals[c - 1] if mid == vals[c] else mid

    if best_feature == -1 or best_gain <= 1e-12:
        node.value = lr * (total / n_node)
        return node

    left_idx = [i for i in indices if Xp[i, best_feature] <= best_threshold]
    right_idx = [i for i in indices if Xp[i, best_feature] > best_threshold]
    node.is_leaf = False
    node.feature = best_feature
    node.threshold = best_threshold
    node.left = _grow_gbm_tree(left_idx, depth + 1, Xp, r, max_depth, min_leaf, active_features, lr)
    node.right = _grow_gbm_tree(right_idx, depth + 1, Xp, r, max_depth, min_leaf, active_features, lr)
    return node


def _gbm_route(node: _GbmNode, xrow: np.ndarray) -> float:
    while not node.is_leaf:
        node = node.left if xrow[node.feature] <= node.threshold else node.right
    return node.value


def fit_gbm(Xp: np.ndarray, y: np.ndarray, cfg: "Config", dropped: np.ndarray) -> Tuple[float, List[_GbmNode]]:
    """Squared-loss gradient boosting (spec section 3, 'gbm'). Returns (ybar, trees); add
    ybar + sum of each tree's routed leaf value to predict a row (see predict_gbm below)."""
    n, p = Xp.shape
    active_features = [k for k in range(p) if not dropped[k]]
    ybar = seq_mean(y)
    F = [ybar] * n
    trees: List[_GbmNode] = []
    all_idx = list(range(n))
    for _m in range(cfg.gbm_n_trees):
        r = [float(y[j]) - F[j] for j in range(n)]
        tree = _grow_gbm_tree(all_idx, 0, Xp, r, cfg.gbm_max_depth, cfg.gbm_min_leaf, active_features, cfg.gbm_lr)
        for j in range(n):
            F[j] += _gbm_route(tree, Xp[j])
        trees.append(tree)
    return ybar, trees


def predict_gbm(ybar: float, trees: List[_GbmNode], xp_test: np.ndarray) -> float:
    return ybar + seq_sum([_gbm_route(t, xp_test) for t in trees])


# ======================================================================================
# 7. inner_cv: pick the best lambda by purged walk-forward cross-validation (spec sec. 3)
# ======================================================================================
def _make_inner_folds(n: int, k: int) -> List[Tuple[int, int]]:
    """Splits [0, n) into k contiguous (start, end) chunks of near-equal size. The chunks
    don't overlap and cover every row; the first (n % k) chunks get one extra row each.

    k <= 0 (a nonsense config such as inner_folds=-1, which makes k = inner_folds + 1 = 0)
    means "no chunks at all": select_lambda then finds no usable fold and falls back to the
    fixed config lambda -- exactly what the C++ trainer does. (divmod(n, 0) used to crash
    here with ZeroDivisionError.)"""
    if k <= 0:
        return []
    base, extra = divmod(n, k)
    chunks = []
    start = 0
    for f in range(k):
        size = base + (1 if f < extra else 0)
        chunks.append((start, start + size))
        start += size
    return chunks


def _inner_score(model: str, Xin_raw: np.ndarray, yin: np.ndarray, means, sds, dropped,
                  lam: float, cfg: Config, Xval_raw: np.ndarray, yval: np.ndarray) -> float:
    """Fits `model` with this one candidate lambda on the inner-training rows, then scores
    it on the inner-validation rows: mean squared error for ridge/enet, mean log-loss for
    logit (spec section 3, 'inner_cv'). A failed fit scores +inf so it never gets chosen."""
    Xin = standardize_matrix(Xin_raw, means, sds, dropped)
    n_val = Xval_raw.shape[0]

    if model in ("ridge", "enet"):
        fit = fit_ridge(Xin, yin, lam) if model == "ridge" else fit_enet(Xin, yin, lam, cfg.alpha, cfg.max_iter, cfg.tol)
        if fit is None:
            return math.inf
        ybar, b = fit
        errs = []
        for r in range(n_val):
            xr = standardize_row(Xval_raw[r, :], means, sds, dropped)
            pred = ybar + seq_dot(xr, b)
            e = float(yval[r]) - pred
            errs.append(e * e)
        return seq_mean(errs)

    if model == "logit":
        fit = fit_logit(Xin, yin, lam, cfg.max_iter, cfg.tol)
        if fit is None:
            return math.inf
        b0, b = fit
        errs = []
        for r in range(n_val):
            xr = standardize_row(Xval_raw[r, :], means, sds, dropped)
            t = b0 + seq_dot(xr, b)
            u = 1.0 if float(yval[r]) > 0 else 0.0
            errs.append(logloss_term(t, u))
        return seq_mean(errs)

    raise ValueError(f"inner_cv is only defined for ridge/enet/logit, not {model!r}")


def select_lambda(model: str, Xraw: np.ndarray, y: np.ndarray, day_target: np.ndarray,
                   day_decision: np.ndarray, cfg: Config) -> float:
    """Chooses the lambda in cfg.lambda_grid with the lowest mean inner-CV score (ties go to
    the LARGER lambda), then the caller refits on all of T_i with that lambda. Xraw/y/
    day_target/day_decision must all be in FILE order already (= sorted by decision_ts),
    since the folds are contiguous chunks of that order (spec section 3, 'inner_cv')."""
    n = Xraw.shape[0]
    k = cfg.inner_folds + 1
    chunks = _make_inner_folds(n, k)
    best_lam: Optional[float] = None
    best_score: Optional[float] = None

    for lam in cfg.lambda_grid:
        fold_scores = []
        for f in range(1, cfg.inner_folds + 1):
            train_end = chunks[f - 1][1]            # chunks 0..f-1 concatenated = [0, train_end)
            val_start, val_end = chunks[f]
            if train_end == 0 or val_end == val_start:
                continue
            first_decision_val = day_decision[val_start]
            cand_idx = np.arange(0, train_end)
            keep = day_target[cand_idx] < first_decision_val     # purge rows that overlap chunk f
            inner_train_idx = cand_idx[keep]
            if inner_train_idx.size == 0:
                continue
            means, sds, dropped = standardize_fit(Xraw[inner_train_idx, :])
            score = _inner_score(model, Xraw[inner_train_idx, :], y[inner_train_idx], means, sds, dropped,
                                  lam, cfg, Xraw[val_start:val_end, :], y[val_start:val_end])
            fold_scores.append(score)
        if not fold_scores:
            continue
        mean_score = seq_mean(fold_scores)
        better = best_score is None or mean_score < best_score
        tie_prefers_larger = best_score is not None and mean_score == best_score and lam > best_lam
        if better or tie_prefers_larger:
            best_score, best_lam = mean_score, lam

    return cfg.lam if best_lam is None else best_lam


# ======================================================================================
# 8. walkforward: the outer loop (spec section 2), one test row at a time, in parallel
# ======================================================================================
@dataclass
class RowResult:
    row_id: str
    decision_ts: str
    n_train: int
    pred: float
    prob: float
    lambda_used: float
    n_features_used: int
    status: str            # "ok" | "too_few" | "fail"
    b0: float
    coefs: List[float]     # length p; NaN where there is no linear coefficient to report


def _process_row(i: int, dataset: Dataset, cfg: Config) -> RowResult:
    """Everything notes/ML_SPEC.md section 2 says to do for ONE test row: build its
    training set, standardize, fit the configured model, and predict. This function takes
    only plain, picklable inputs so joblib can run many of these in parallel processes."""
    p = dataset.X.shape[1]
    nan = float("nan")
    row_id = dataset.row_ids[i]
    decision_ts = dataset.decision_ts[i]

    # training set T_i: target already realized, AND fully realized (with embargo) before
    # this row's decision date. (Boolean masking of integer day-numbers -- not a float sum,
    # so this does not need to go through seq_sum/seq_dot.)
    not_nan_y = ~np.isnan(dataset.y)
    eligible = (dataset.day_target + cfg.embargo_days) < dataset.day_decision[i]
    train_idx = np.nonzero(not_nan_y & eligible)[0]
    n_train = int(train_idx.size)

    if n_train < cfg.min_train:
        return RowResult(row_id, decision_ts, n_train, nan, nan, nan, 0, "too_few", nan, [nan] * p)

    Xtr_raw = dataset.X[train_idx, :]
    ytr = dataset.y[train_idx]
    xtest_raw = dataset.X[i, :]

    means, sds, dropped = standardize_fit(Xtr_raw)
    n_active = int(p - np.count_nonzero(dropped))
    Xtr = standardize_matrix(Xtr_raw, means, sds, dropped)
    xtest = standardize_row(xtest_raw, means, sds, dropped)

    model = cfg.model

    if model == "gbm":
        ybar, trees = fit_gbm(Xtr, ytr, cfg, dropped)
        pred = predict_gbm(ybar, trees, xtest)
        return RowResult(row_id, decision_ts, n_train, pred, nan, nan, n_active, "ok", nan, [nan] * p)

    if model in ("ridge", "enet", "logit"):
        if cfg.inner_cv:
            day_target_tr = dataset.day_target[train_idx]
            day_decision_tr = dataset.day_decision[train_idx]
            lam = select_lambda(model, Xtr_raw, ytr, day_target_tr, day_decision_tr, cfg)
        else:
            lam = cfg.lam
    else:
        raise ValueError(f"unknown model in config: {model!r}")

    if model == "ridge":
        fit = fit_ridge(Xtr, ytr, lam)
        if fit is None:
            return RowResult(row_id, decision_ts, n_train, nan, nan, lam, n_active, "fail", nan, [nan] * p)
        ybar, b = fit
        pred = ybar + seq_dot(xtest, b)
        return RowResult(row_id, decision_ts, n_train, pred, nan, lam, n_active, "ok", ybar, list(b))

    if model == "enet":
        ybar, b = fit_enet(Xtr, ytr, lam, cfg.alpha, cfg.max_iter, cfg.tol)
        pred = ybar + seq_dot(xtest, b)
        return RowResult(row_id, decision_ts, n_train, pred, nan, lam, n_active, "ok", ybar, list(b))

    # model == "logit"
    fit = fit_logit(Xtr, ytr, lam, cfg.max_iter, cfg.tol)
    if fit is None:
        return RowResult(row_id, decision_ts, n_train, nan, nan, lam, n_active, "fail", nan, [nan] * p)
    b0, b = fit
    t = b0 + seq_dot(xtest, b)
    prob = sigmoid(t)
    pred = prob - 0.5
    return RowResult(row_id, decision_ts, n_train, pred, prob, lam, n_active, "ok", b0, list(b))


def walkforward(dataset: Dataset, cfg: Config) -> List[RowResult]:
    """Runs _process_row for every row, in parallel across cfg.n_threads workers (0 means
    'use every core'). joblib.Parallel always returns results in the SAME order the tasks
    were submitted in, so the output never depends on how many workers were used -- each
    row's fit is independent and, by itself, fully sequential (spec section 0)."""
    n = len(dataset.row_ids)
    n_jobs = -1 if cfg.n_threads == 0 else cfg.n_threads
    return Parallel(n_jobs=n_jobs)(delayed(_process_row)(i, dataset, cfg) for i in range(n))


# ======================================================================================
# 9. Writing preds.csv / coefs.csv (spec section 4)
# ======================================================================================
def _fmt(v) -> str:
    """repr() of a float round-trips exactly back to the same float when re-parsed -- the
    Python equivalent of C++'s '%.17g' (spec section 4)."""
    return repr(float(v)) if isinstance(v, float) else str(v)


def _open_output(path):
    """Opens a result file for writing: UTF-8 on every computer, like read_text_lines()."""
    return open(path, "w", newline="", encoding="utf-8", errors="surrogateescape")


def write_preds_csv(path, results: List[RowResult]) -> None:
    with _open_output(path) as f:
        w = csv.writer(f)
        w.writerow(["row_id", "decision_ts", "n_train", "pred", "prob", "lambda_used", "n_features_used", "status"])
        for r in results:
            w.writerow([r.row_id, r.decision_ts, r.n_train, _fmt(r.pred), _fmt(r.prob),
                        _fmt(r.lambda_used), r.n_features_used, r.status])


def write_coefs_csv(path, results: List[RowResult], feature_names: List[str]) -> None:
    with _open_output(path) as f:
        w = csv.writer(f)
        w.writerow(["row_id", "b0"] + list(feature_names))
        for r in results:
            w.writerow([r.row_id, _fmt(r.b0)] + [_fmt(c) for c in r.coefs])


# ======================================================================================
# 10. Heavy statistics: bootstrap, pbo (CSCV), permtest (spec section 5)
# ======================================================================================
def _summary_path(out_path) -> Path:
    """Where the single summary number(s) for a stats command go, alongside --out (which
    holds the full per-rep / per-combination table). See the module docstring's note on
    file-format choices."""
    p = Path(out_path)
    return p.with_name(p.stem + "_summary.csv")


def _load_series_csv(path) -> np.ndarray:
    """One number per line, IN FILE ORDER, after a header line. A blank line is a real
    data value (NaN), not something to be dropped -- see src/ml/make_synthetic.py's
    write_series_csv, which writes a missing value as a genuinely empty line so two
    series (--x/--y) stay aligned position-for-position. Dropping blank lines (an
    earlier bug here) silently shifts every later value up by one slot, which is what
    used to crash permtest with mismatched x/y shapes whenever a series had any NaNs
    -- see notes/ML_SPEC.md "Integration notes".

    Line 0 is ALWAYS the header and is ALWAYS skipped -- never guessed at. An earlier
    version of this function tried to be clever and only skip line 0 if it DIDN'T
    parse as a float, to tolerate a header-less file; but a real data file written by
    this project always has a header (see write_series_csv), and a header that
    happens to BE a number -- e.g. the literal "0" that pandas' own
    `pd.Series(r).to_csv(index=False)` writes -- was then silently read as a DATA
    value instead, shifting every real value down by one slot and quietly changing
    n (the series length) for the rest of the command. The C++ reader
    (read_single_column_csv in csv_io.cpp) always skips line 0 unconditionally; this
    now matches it exactly (notes/ML_SPEC.md "Integration notes", pass 3)."""
    lines = read_text_lines(path)       # refuses a bare "\r" (old Mac line endings), like C++
    out = []
    for ln in lines[1:]:    # line 0 is always the header -- see docstring above
        out.append(_parse_float_or_nan(split_csv_line(ln)[0]))
    return np.array(out, dtype=np.float64)


def _load_matrix_csv(path) -> np.ndarray:
    """A plain comma-separated T-by-N numeric grid, after a header row that is ALWAYS
    skipped (line 0) -- never guessed at; see _load_series_csv's docstring above for
    why guessing is wrong (a header that happens to parse as a number, e.g. the
    "0,1,2" a pandas DataFrame with default integer column names writes, used to be
    silently read as a DATA row instead -- notes/ML_SPEC.md "Integration notes",
    pass 3). A row that is ENTIRELY empty (no commas at all, e.g. a trailing blank
    line) is just formatting and is skipped -- but a data row whose cells are all
    blank (all-NaN for that time period, e.g. ",,,,,\\n" for 6 columns) is real data
    and is KEPT. These look similar but are not the same thing: a row of blank CELLS
    still has commas and so still has the right number of (empty) fields. Dropping
    the latter (an earlier bug here) would silently delete a whole time period and
    shift every later row up by one -- see notes/ML_SPEC.md "Integration notes".
    A row with another number of cells than the header is refused, as in C++."""
    lines = [ln for ln in read_text_lines(path) if ln.strip(_ASCII_SPACE) != ""]
    if not lines:
        raise ValueError(f"file is empty: {path}")
    n_cols = len(split_csv_line(lines[0]))
    out = []
    for ln in lines[1:]:        # line 0 is always the header -- see docstring above
        cells = split_csv_line(ln)
        if len(cells) != n_cols:
            raise ValueError(f"ragged row in {path}: expected {n_cols} columns, got {len(cells)}: {ln[:80]!r}")
        out.append([_parse_float_or_nan(c) for c in cells])
    return np.array(out, dtype=np.float64).reshape(len(out), n_cols)


# --- bootstrap --------------------------------------------------------------------------
def moving_block_bootstrap_rep(r: np.ndarray, block: int, rng: SplitMix64) -> np.ndarray:
    """One resample: draw ceil(n/block) block starts in order, concatenate those blocks,
    and truncate back to length n (spec section 5, 'bootstrap')."""
    n = r.shape[0]
    if block <= 0 or block > n:
        raise ValueError(f"--block must be in [1, n]; got block={block}, n={n}")
    n_blocks = math.ceil(n / block)
    out: List[float] = []
    max_start = n - block
    for _ in range(n_blocks):
        s = rng.below(max_start + 1)
        out.extend(float(r[s + t]) for t in range(block))
    return np.array(out[:n], dtype=np.float64)


def bootstrap_stats(vals: np.ndarray) -> Tuple[float, float]:
    mean = seq_mean(vals)
    sd = math.sqrt(seq_var(vals, ddof=1, mean=mean))
    sharpe = float("nan") if sd == 0.0 or is_constant(vals) else (mean / sd) * math.sqrt(252.0)
    return mean, sharpe


def run_bootstrap(r: np.ndarray, block: int, reps: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    if reps < 1:
        raise ValueError(f"--reps must be at least 1; got {reps}")
    rng = SplitMix64(seed)
    means = np.zeros(reps)
    sharpes = np.zeros(reps)
    for b in range(reps):
        sample = moving_block_bootstrap_rep(r, block, rng)
        means[b], sharpes[b] = bootstrap_stats(sample)
    return means, sharpes


_QUANTILE_LEVELS = [0.025, 0.05, 0.10, 0.25, 0.5, 0.75, 0.90, 0.95, 0.975]


def cmd_bootstrap(series_path, block: int, reps: int, seed: int, out_path) -> None:
    r = _load_series_csv(series_path)
    # ML_SPEC.md doesn't say what a missing value in the bootstrap's input series
    # should do; the C++ side treats it as a hard error (a NaN silently poisons every
    # block that happens to contain it), so this matches that choice rather than
    # letting NaN quietly propagate -- see notes/ML_SPEC.md "Integration notes".
    # A literal +-infinity (strtod/float() both accept the text "inf") is rejected
    # the same way: a resample containing both +inf and -inf averages to NaN, and
    # a NaN mixed into the quantile sort produces a nonsense (non-monotone) result --
    # see notes/ML_SPEC.md "Integration notes", pass 3.
    if not np.all(np.isfinite(r)):
        raise ValueError(f"series in {series_path} contains a missing or non-finite (inf) value; "
                          "the bootstrap needs a complete, finite series")
    means, sharpes = run_bootstrap(r, block, reps, seed)
    with _open_output(out_path) as f:
        w = csv.writer(f)
        w.writerow(["rep", "mean", "sharpe"])
        for b in range(reps):
            w.writerow([b, _fmt(means[b]), _fmt(sharpes[b])])

    finite_sharpes = sharpes[~np.isnan(sharpes)]
    # np.quantile's default ('linear') interpolation is exactly numpy's type-7 method the
    # spec asks for; quantile computation (sorting + interpolating between two values) does
    # not depend on summation order, so it is fine to use numpy directly here.
    mean_q = np.quantile(means, _QUANTILE_LEVELS, method="linear")
    sharpe_q = (np.quantile(finite_sharpes, _QUANTILE_LEVELS, method="linear")
                if finite_sharpes.size else np.full(len(_QUANTILE_LEVELS), float("nan")))
    with _open_output(_summary_path(out_path)) as f:
        w = csv.writer(f)
        w.writerow(["quantile", "mean", "sharpe"])
        for q, mv, sv in zip(_QUANTILE_LEVELS, mean_q, sharpe_q):
            w.writerow([_fmt(q), _fmt(mv), _fmt(sv)])


# --- pbo (CSCV) -------------------------------------------------------------------------
def _sharpe_plain(vals: np.ndarray) -> float:
    """mean/sd (ddof=1), no annualizing factor -- the PBO-specific Sharpe (spec section 5). A constant column has none:
    -inf, so it is never picked as the in-sample winner."""
    mean = seq_mean(vals)
    sd = math.sqrt(seq_var(vals, ddof=1, mean=mean))
    return float("-inf") if sd == 0.0 or is_constant(vals) else mean / sd


# The most in-sample/out-of-sample splits C(S, S/2) that `pbo` agrees to enumerate
# (notes/ML_SPEC.md section 10). C(16,8) = 12,870 is the default; C(24,12) = 2,704,156 is
# the biggest even S that fits under this limit; C(26,13) = 10.4 million does not. Without a
# limit, an innocent-looking `--S 40` means C(40,20) = 1.4e11 splits (terabytes, then days of
# CPU). The C++ trainer has the SAME constant (cmd_pbo.cpp) so both refuse the same inputs.
MAX_PBO_COMBINATIONS = 3_000_000


def pbo_combination_count(S: int, limit: int = MAX_PBO_COMBINATIONS) -> int:
    """C(S, S/2) -- but stops early and returns limit + 1 as soon as the count is known to
    be bigger than `limit`, so a silly S (say 10**8) never builds a gigantic integer.

    How: C(S, k) with k = S/2 is the product, for i = 1..k, of (k + i) / i, built up one
    factor at a time. After i factors the running value is C(k + i, i), a whole number that
    only ever grows with i, so the first time it passes `limit` we can stop."""
    k = S // 2
    count = 1
    for i in range(1, k + 1):
        count = count * (k + i) // i      # exact: the running value is always a whole number
        if count > limit:
            return limit + 1
    return count


def pbo_largest_allowed_S() -> int:
    """The biggest even S whose C(S, S/2) is within MAX_PBO_COMBINATIONS (24 today). Only
    used to make the error message below say something useful."""
    S = 2
    while pbo_combination_count(S + 2) <= MAX_PBO_COMBINATIONS:
        S += 2
    return S


def run_pbo(matrix: np.ndarray, S: int) -> Tuple[List[float], float]:
    T, N = matrix.shape
    if S <= 0 or S % 2 != 0:
        raise ValueError(f"--S must be a positive even number; got {S}")
    if S > T:
        raise ValueError(f"not enough rows ({T}) to form S={S} blocks (--S must not exceed the row count)")
    # Refuse a split count that would take forever / exhaust memory -- BEFORE doing any work.
    if pbo_combination_count(S) > MAX_PBO_COMBINATIONS:
        raise ValueError(f"--S {S} would need C({S},{S // 2}) combinations, more than the limit of "
                         f"{MAX_PBO_COMBINATIONS} (the largest allowed S is {pbo_largest_allowed_S()}); "
                         "use a smaller --S")
    M = matrix[T % S:, :]           # drop the first T mod S rows
    T2 = M.shape[0]
    block_size = T2 // S
    if block_size == 0:
        raise ValueError(f"not enough rows ({T}) to form S={S} blocks")
    blocks = [M[b * block_size:(b + 1) * block_size, :] for b in range(S)]
    half = S // 2

    lambdas: List[float] = []
    for combo in itertools.combinations(range(S), half):       # lexicographic order, built in
        is_set = set(combo)
        is_rows = np.concatenate([blocks[b] for b in sorted(is_set)], axis=0)
        oos_rows = np.concatenate([blocks[b] for b in range(S) if b not in is_set], axis=0)

        is_sharpe = [_sharpe_plain(is_rows[:, n]) for n in range(N)]
        n_star = max(range(N), key=lambda n: (is_sharpe[n], -n))   # ties -> lowest index

        oos_sharpe = [_sharpe_plain(oos_rows[:, n]) for n in range(N)]
        target = oos_sharpe[n_star]
        n_below = sum(1 for n in range(N) if oos_sharpe[n] < target)
        omega = (1 + n_below) / (N + 1)
        if omega <= 0.0:
            lam_c = float("-inf")
        elif omega >= 1.0:
            lam_c = float("inf")
        else:
            lam_c = math.log(omega / (1.0 - omega))
        lambdas.append(lam_c)

    pbo = sum(1 for lc in lambdas if lc <= 0.0) / len(lambdas)
    return lambdas, pbo


def cmd_pbo(matrix_path, S: int, out_path) -> None:
    M = _load_matrix_csv(matrix_path)
    # Matches the C++ side's explicit check: ML_SPEC.md doesn't define a missing-value
    # rule for pbo's input matrix, so both trainers treat it as a hard error rather than
    # silently computing something (a NaN would quietly poison every Sharpe ratio that
    # touches it) -- see notes/ML_SPEC.md "Integration notes". A literal +-infinity is
    # rejected the same way, for the same reason (pass 3).
    if not np.isfinite(M).all():
        raise ValueError(f"matrix in {matrix_path} contains a missing or non-finite (inf) value; "
                          "pbo needs a complete, finite matrix")
    lambdas, pbo = run_pbo(M, S)
    with _open_output(out_path) as f:
        w = csv.writer(f)
        w.writerow(["combo_index", "lambda_c"])
        for idx, lc in enumerate(lambdas):
            w.writerow([idx, _fmt(lc)])
    with _open_output(_summary_path(out_path)) as f:
        w = csv.writer(f)
        w.writerow(["pbo"])
        w.writerow([_fmt(pbo)])


# --- permtest -----------------------------------------------------------------------------
def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation via sequential two-pass sums (means first, then one more
    sequential pass for the cross/sum-of-squares terms -- spec section 0's variance rule
    applied to a correlation). NaN if x or y is constant."""
    n = x.shape[0]
    mx = seq_mean(x)
    my = seq_mean(y)
    sxy = sxx = syy = 0.0
    for i in range(n):
        dx = float(x[i]) - mx
        dy = float(y[i]) - my
        sxy += dx * dy
        sxx += dx * dx
        syy += dy * dy
    denom = math.sqrt(sxx * syy)
    return float("nan") if denom <= 0.0 or is_constant(x) or is_constant(y) else sxy / denom


def fisher_yates_shuffle(arr: np.ndarray, rng: SplitMix64) -> None:
    """In-place shuffle, EXACT spec order: for i = n-1 down to 1, j = next() % (i+1), swap."""
    for i in range(arr.shape[0] - 1, 0, -1):
        j = rng.below(i + 1)
        arr[i], arr[j] = arr[j], arr[i]


def run_permtest(x: np.ndarray, y: np.ndarray, reps: int, seed: int) -> Tuple[float, np.ndarray, float]:
    if x.shape != y.shape:
        raise ValueError(f"--x ({x.size} rows) and --y ({y.size} rows) must have the same length")
    if reps < 1:
        raise ValueError(f"--reps must be at least 1; got {reps}")
    pair_mask = ~np.isnan(x) & ~np.isnan(y)
    xs = x[pair_mask].copy()
    y_orig = y[pair_mask].copy()
    if xs.size < 2:
        raise ValueError("fewer than 2 paired (non-missing) rows between --x and --y")
    r_obs = pearson_r(xs, y_orig)

    rng = SplitMix64(seed)       # ONE continuing RNG stream across all reps (not reseeded)
    r_perms = np.zeros(reps)
    count = 0
    for b in range(reps):
        # Each rep re-shuffles a FRESH COPY of the original y, not the previous rep's
        # already-shuffled result -- this is the standard permutation-test definition
        # (every replicate is an independent random permutation of the ORIGINAL labels),
        # and it's what the C++ side does too. The RNG itself is never reset -- only the
        # array being shuffled is -- so rep 0 and rep 1 still consume different random
        # numbers. See notes/ML_SPEC.md "Integration notes".
        y_work = y_orig.copy()
        fisher_yates_shuffle(y_work, rng)
        r_b = pearson_r(xs, y_work)
        r_perms[b] = r_b
        if abs(r_b) >= abs(r_obs) - 1e-12:   # a permutation that ties exactly can differ in the last bit
            count += 1
    # Without an observed correlation (a constant series) there is nothing to test. Counting would find no
    # permutation as extreme and give 1/(reps + 1), the most significant p-value there is.
    p_value = float("nan") if math.isnan(r_obs) else (1 + count) / (reps + 1)
    return r_obs, r_perms, p_value


def cmd_permtest(x_path, y_path, reps: int, seed: int, out_path) -> None:
    x = _load_series_csv(x_path)
    y = _load_series_csv(y_path)
    r_obs, r_perms, p_value = run_permtest(x, y, reps, seed)
    with _open_output(out_path) as f:
        w = csv.writer(f)
        w.writerow(["rep", "r_perm"])
        for b in range(reps):
            w.writerow([b, _fmt(r_perms[b])])
    with _open_output(_summary_path(out_path)) as f:
        w = csv.writer(f)
        w.writerow(["r_obs", "p_value"])
        w.writerow([_fmt(r_obs), _fmt(p_value)])


def cmd_walkforward(data_path, config_path, out_path, coefs_path) -> None:
    dataset = load_dataset(data_path)
    cfg = load_config(config_path)
    results = walkforward(dataset, cfg)
    write_preds_csv(out_path, results)
    if coefs_path:      # --coefs is optional, like in the C++ trainer
        write_coefs_csv(coefs_path, results, dataset.feature_names)


# ======================================================================================
# 11. Command-line interface
# ======================================================================================
def build_arg_parser() -> argparse.ArgumentParser:
    # allow_abbrev=False: argparse would otherwise accept any unambiguous PREFIX of a flag
    # (`--mat` for `--matrix`), which the C++ trainer does not -- it accepts only the exact
    # flag names. Switching it off here keeps the two command lines equally strict, so a typo
    # is refused by both instead of being accepted by one and ignored by the other.
    parser = argparse.ArgumentParser(prog="python -m src.ml.trainer_py", allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)

    wf = sub.add_parser("walkforward", allow_abbrev=False,
                        help="run the walk-forward model fits (spec sections 2-4)")
    wf.add_argument("--data", required=True, help="dataset CSV (see load_dataset)")
    wf.add_argument("--config", required=True, help="key=value config text file (see load_config)")
    wf.add_argument("--out", required=True, help="output path for preds.csv")
    wf.add_argument("--coefs", default=None, help="output path for coefs.csv (optional, like C++)")

    bs = sub.add_parser("bootstrap", allow_abbrev=False, help="moving-block bootstrap of a return series")
    bs.add_argument("--series", required=True)
    bs.add_argument("--block", type=whole_number, required=True)
    bs.add_argument("--reps", type=whole_number, required=True)
    bs.add_argument("--seed", type=whole_number, required=True)
    bs.add_argument("--out", required=True)

    pbo = sub.add_parser("pbo", allow_abbrev=False,
                         help="combinatorial purged cross-validation overfitting probability")
    pbo.add_argument("--matrix", required=True)
    pbo.add_argument("--S", type=whole_number, default=16)
    pbo.add_argument("--out", required=True)

    pt = sub.add_parser("permtest", allow_abbrev=False, help="permutation test of a Pearson correlation")
    pt.add_argument("--x", required=True)
    pt.add_argument("--y", required=True)
    pt.add_argument("--reps", type=whole_number, required=True)
    pt.add_argument("--seed", type=whole_number, required=True)
    pt.add_argument("--out", required=True)

    return parser


def main(argv=None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.command == "walkforward":
        cmd_walkforward(args.data, args.config, args.out, args.coefs)
    elif args.command == "bootstrap":
        cmd_bootstrap(args.series, args.block, args.reps, args.seed, args.out)
    elif args.command == "pbo":
        cmd_pbo(args.matrix, args.S, args.out)
    elif args.command == "permtest":
        cmd_permtest(args.x, args.y, args.reps, args.seed, args.out)


if __name__ == "__main__":
    main()
