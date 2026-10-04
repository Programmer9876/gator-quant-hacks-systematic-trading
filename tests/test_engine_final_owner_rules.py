"""
test_engine_final_owner_rules.py -- independent adversarial conformance tests (final round, round 1
of the post-round-6 review) for the binding "OWNER DECISIONS" 1-7 in notes/ENGINE_SPEC.md.

Owner (verbatim): "1. default to trade doesn't go thru 2. hardcode that for certain days and make
a note into that 3. check for months in order 4. use a linked list + dictionary/hashset for
sorting and access O(1) for recency stuff 5. if its 0 weight why is it a trade"
(+ item 6 = the 2024-12-31 development-sample boundary, D20; item 7 = the 05:12 clarification of
rule 1: "same moment" = same SESSION + same SOURCE, windows end strictly before d0.)

Main focus: rule 4b. `rolling.RunningWindow` now claims to be EXACT -- its mean and std are THE
float nearest to the exact mean / exact sample std of the values in the window. This file checks
that claim with a reference that shares NO code with rolling.py (and does not even trust Python's
own int/int division or the `statistics` module): the exact answer is built from
`fractions.Fraction`, and "is the float nearest to it" is checked by comparing the float against
its two floating-point neighbours, in exact rational arithmetic. For the std we never take a square
root at all: a float s is the correctly rounded sqrt(V) exactly when V lies between the squares of
the two half-way points to s's neighbours.

Convention (same as tests/test_engine_owner_rules.py): a defect src/lib still has is marked
`xfail(strict=True)` with the reason, so a fix turns it into an XPASS failure and the marker must
come off. Nothing here edits src/lib.
"""
import math
import statistics
import sys
import time
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from src.config import DEV_END, TZ
from src.lib import calendar as cal
from src.lib.costs import CostModel
from src.lib.engine import LegSpec, Trade, run_trades
from src.lib.prices import MissingPriceData, PriceStore
from src.lib.rolling import RunningWindow, _RollingCov, _RollingPrefix
from src.lib.signals import expanding_z, yoy

TOL = 1e-12
MAX_FLOAT = sys.float_info.max
DEV_END_TS = pd.Timestamp(DEV_END)


# =================================================================================================
# Exact reference (shares no code with src/lib/rolling.py)
# =================================================================================================
def _neighbours(f: float):
    return math.nextafter(f, -math.inf), math.nextafter(f, math.inf)


def is_nearest_float(got: float, exact: Fraction) -> bool:
    """True if `got` is a float nearest to the exact rational `exact` (round-to-nearest)."""
    if math.isinf(got):
        # overflow: only acceptable if exact is past the largest float plus half an ulp
        half_ulp = (Fraction(MAX_FLOAT) - Fraction(math.nextafter(MAX_FLOAT, 0))) / 2
        return abs(exact) >= Fraction(MAX_FLOAT) + half_ulp and (got > 0) == (exact > 0)
    err = abs(Fraction(got) - exact)
    for other in _neighbours(got):
        if not math.isinf(other) and abs(Fraction(other) - exact) < err:
            return False
    return True


def is_nearest_sqrt(got: float, V: Fraction) -> bool:
    """True if `got` is the float nearest to sqrt(V), checked WITHOUT taking a square root:
    the half-way points m- and m+ between `got` and its neighbours must satisfy m-^2 <= V <= m+^2."""
    assert V >= 0
    if math.isnan(got):
        return False
    if math.isinf(got):
        half = (Fraction(MAX_FLOAT) + Fraction(MAX_FLOAT) + (Fraction(MAX_FLOAT) - Fraction(math.nextafter(MAX_FLOAT, 0)))) / 2
        return V >= half * half
    if got < 0:
        return False
    g = Fraction(got)
    lo, hi = _neighbours(got)
    m_lo = Fraction(0) if got == 0 else (g + Fraction(lo)) / 2
    if math.isinf(hi):
        m_hi = None
    else:
        m_hi = (g + Fraction(hi)) / 2
    if got == 0:
        return V <= m_hi * m_hi
    return m_lo * m_lo <= V and (m_hi is None or V <= m_hi * m_hi)


def exact_stats(window_values, ddof=1):
    """(n, exact mean, exact variance with ddof) of the FINITE values, as Fractions (None if undefined)."""
    fin = [Fraction(v) for v in window_values if math.isfinite(v)]
    n = len(fin)
    if n == 0:
        return 0, None, None
    mu = sum(fin) / n
    var = sum((x - mu) ** 2 for x in fin) / (n - ddof) if n - ddof > 0 else None
    return n, mu, var


def check_window(w: RunningWindow, window_values, where=""):
    """Assert w's mean/std(ddof=0,1,2)/n_valid are the correctly rounded exact answers."""
    n, mu, var1 = exact_stats(window_values, 1)
    assert w.n_valid == n, (where, w.n_valid, n)
    assert len(w) == len(window_values), where
    if n == 0:
        assert math.isnan(w.mean) and math.isnan(w.std()), where
        return
    m = w.mean
    assert is_nearest_float(m, mu), (where, "mean", m, float(mu))
    for ddof in (0, 1, 2):
        _, _, var = exact_stats(window_values, ddof)
        s = w.std(ddof=ddof)
        if var is None:
            assert math.isnan(s), (where, ddof, s)
        else:
            assert is_nearest_sqrt(s, var), (where, f"std(ddof={ddof})", s)


def run_and_check_every_tick(vals, maxlen, every=1, extra_ticks=()):
    w = RunningWindow(maxlen)
    extra = set(extra_ticks)
    checked = 0
    for i, v in enumerate(vals):
        w.push(i, v)
        if i % every == 0 or i in extra or i == len(vals) - 1:
            win = vals[max(0, i - maxlen + 1): i + 1]
            check_window(w, win, where=f"tick {i}")
            checked += 1
    assert w.values() == vals[-maxlen:] or all(
        (a == b) or (math.isnan(a) and math.isnan(b)) for a, b in zip(w.values(), vals[-maxlen:]))
    return w, checked


# --- self-test of the reference itself (so a bug in the checker cannot make every test pass) ----
def test_reference_checker_rejects_off_by_one_ulp():
    exact = Fraction(1, 3)
    good = 1 / 3
    assert is_nearest_float(good, exact)
    assert not is_nearest_float(math.nextafter(good, 1), exact)
    assert not is_nearest_float(math.nextafter(good, 0), exact)
    V = Fraction(2)
    assert is_nearest_sqrt(math.sqrt(2.0), V)
    assert not is_nearest_sqrt(math.nextafter(math.sqrt(2.0), 2), V)
    assert not is_nearest_sqrt(math.nextafter(math.sqrt(2.0), 0), V)
    assert is_nearest_sqrt(0.0, Fraction(0))
    assert not is_nearest_sqrt(0.0, Fraction(1, 10**300))         # true std ~1e-150 is NOT 0.0
    tiny = Fraction(5e-324) ** 2
    assert is_nearest_sqrt(5e-324, tiny)
    assert is_nearest_sqrt(math.inf, Fraction(MAX_FLOAT) ** 2 * 4)
    assert not is_nearest_sqrt(math.inf, Fraction(MAX_FLOAT) ** 2 / 4)


# =================================================================================================
# RULE 4b -- RunningWindow is EXACT (correctly rounded) at every tick
# =================================================================================================
def _returns(n, seed):
    return [float(x) for x in np.random.default_rng(seed).normal(5e-4, 0.02, n)]


def _burst_streams():
    out = []
    for outlier in (1e4, 1e8, 1e300, -1e300, 5e-324):
        for burst in (1, 10, 40, 60):
            for start in (0, 30, 59, 100):
                vals = _returns(260, seed=burst * 7 + start)
                vals[start:start + burst] = [outlier] * burst
                out.append(pytest.param(vals, id=f"burst-{outlier:g}x{burst}@{start}"))
    return out


@pytest.mark.parametrize("vals", _burst_streams())
def test_r4b_exact_at_every_tick_through_bursts_of_outliers(vals):
    run_and_check_every_tick(vals, 60)


@pytest.mark.parametrize("hi,lo", [(1e6, 1e-3), (1e300, 1e-300), (1e-300, 1e300), (1e15, 1.0), (-1e8, 1e-8)])
def test_r4b_exact_at_every_tick_through_level_regimes(hi, lo):
    rng = np.random.default_rng(int(abs(math.log10(abs(hi)))) + 1)
    vals = [float(hi * (1 + 1e-6 * x)) for x in rng.normal(0, 1, 90)] + \
           [float(lo * (1 + 0.3 * x)) for x in rng.normal(0, 1, 150)]
    run_and_check_every_tick(vals, 60)


@pytest.mark.parametrize("maxlen", [1, 2, 3, 60, 252])
def test_r4b_exact_on_geometric_streams_up_and_down_into_subnormals(maxlen):
    up = [2.0 ** k * 1.5 for k in range(-1074, 1023, 9)]          # 5e-324 * 1.5 rounds -> subnormals
    down = [1.25 * 2.0 ** -k for k in range(-1020, 1075, 11)]
    mixed = [(-1) ** k * 3.0 ** (k % 600 - 300) for k in range(400)]  # 3^-300 .. 3^299, alternating sign
    for vals in (up, down, mixed):
        run_and_check_every_tick(vals, maxlen, every=1 if maxlen < 252 else 3)


def test_r4b_exact_with_float_extremes_and_signed_zeros():
    rng = np.random.default_rng(11)
    pool = [MAX_FLOAT, -MAX_FLOAT, 5e-324, -5e-324, 0.0, -0.0, 1.0, 2.2250738585072014e-308, 1e-320, 0.1]
    vals = [float(x) for x in rng.choice(pool, 600)]
    for maxlen in (2, 7, 60):
        run_and_check_every_tick(vals, maxlen)


def test_r4b_variance_beyond_float_range_gives_inf_and_mean_stays_finite():
    w = RunningWindow(3)
    for k, v in enumerate([-MAX_FLOAT, MAX_FLOAT]):
        w.push(k, v)
    assert w.mean == 0.0
    assert w.std() == math.inf                     # exact std = max*sqrt(2) > largest float
    check_window(w, [-MAX_FLOAT, MAX_FLOAT])
    w.push(2, MAX_FLOAT)                           # mean = max/3, still representable
    check_window(w, [-MAX_FLOAT, MAX_FLOAT, MAX_FLOAT])


def test_r4b_tiny_values_do_not_underflow_the_std_to_zero():
    # values ~1e-170: their squares (1e-340) underflow a float, so a float variance would be 0.0.
    vals = [1e-170 * (1 + 0.5 * x) for x in np.random.default_rng(3).normal(0, 1, 120)]
    w, _ = run_and_check_every_tick(vals, 60)
    assert w.std() > 0


@pytest.mark.parametrize("pattern", ["nan_burst", "inf_mix", "all_bad_window", "single_finite", "alternating"])
def test_r4b_nan_and_inf_rows_are_kept_but_never_summed(pattern):
    rng = np.random.default_rng(5)
    vals = _returns(300, 5)
    if pattern == "nan_burst":
        vals[50:90] = [math.nan] * 40
    elif pattern == "inf_mix":
        for i in rng.integers(0, 300, 60):
            vals[i] = float(rng.choice([math.inf, -math.inf, math.nan]))
    elif pattern == "all_bad_window":
        vals[100:170] = [math.nan, math.inf, -math.inf, math.nan, math.nan] * 14     # 70 >= maxlen bad rows
    elif pattern == "single_finite":
        vals[100:170] = [math.nan] * 70
        vals[140] = 0.0123                          # exactly one finite value in some windows
    elif pattern == "alternating":
        vals = [v if i % 2 else math.nan for i, v in enumerate(vals)]
    run_and_check_every_tick(vals, 60)


def test_r4b_exact_over_200k_pushes_with_scattered_bad_ticks():
    n, L = 200_000, 60
    rng = np.random.default_rng(2026)
    vals = [float(x) for x in rng.normal(5e-4, 0.02, n)]
    bad_at = sorted(int(i) for i in rng.choice(np.arange(1000, n - 200), 40, replace=False))
    for k, i in enumerate(bad_at):
        vals[i] = [1e8, -1e6, 1e-9, math.nan, math.inf, 1e300, 5e-324, -MAX_FLOAT][k % 8]
    # check: every 211th tick, plus EVERY tick of the 70 ticks after each bad tick leaves the window
    extra = [j for i in bad_at for j in range(i + L - 2, i + L + 70)]
    w, checked = run_and_check_every_tick(vals, L, every=211, extra_ticks=extra)
    assert checked > 3500
    # the integer sums stay inside the fixed bound set by the float range -> O(1) per operation
    assert abs(w._sum).bit_length() <= 1024 + 1074 + 7
    assert abs(w._sumsq).bit_length() <= 2 * (1024 + 1074) + 7


def test_r4b_integer_sums_never_grow_with_stream_length():
    # Whatever has gone through the window, the sums only depend on what is IN it.
    w = RunningWindow(60)
    for i in range(5_000):
        w.push(i, 1e300 if i < 60 else 0.01)       # 60 huge values first, then ordinary returns
    sizes = (abs(w._sum).bit_length(), abs(w._sumsq).bit_length())
    w2 = RunningWindow(60)
    for i in range(60):
        w2.push(i, 0.01)
    assert sizes == (abs(w2._sum).bit_length(), abs(w2._sumsq).bit_length())
    assert w.mean == w2.mean == 0.01 and w.std() == w2.std() == 0.0


def test_r4b_matches_statistics_module_where_it_is_defined():
    vals = _returns(500, 9)
    vals[100:110] = [1e8] * 10
    w = RunningWindow(60)
    for i, v in enumerate(vals):
        w.push(i, v)
        win = vals[max(0, i - 59): i + 1]
        assert w.mean == statistics.mean(win), i
        if len(win) >= 2:
            assert w.std() == statistics.stdev(win), i
            assert w.std(ddof=0) == statistics.pstdev(win), i


def test_r4b_failed_push_leaves_the_window_untouched():
    w = RunningWindow(5)
    for i, v in enumerate([0.1, 0.2, 1e8, -0.3]):
        w.push(i, v)
    before = (list(w._data.items()), w._n_valid, w._sum, w._sumsq)
    with pytest.raises(KeyError):
        w.push(2, 0.5)                              # duplicate key still in the window
    for bad in (None, "not a number", 10 ** 400, object()):
        with pytest.raises((TypeError, ValueError, OverflowError)):
            w.push("k", bad)
    assert (list(w._data.items()), w._n_valid, w._sum, w._sumsq) == before
    check_window(w, [0.1, 0.2, 1e8, -0.3])


def test_r4b_key_can_be_reused_after_eviction_and_rows_count_toward_maxlen():
    w = RunningWindow(3)
    for k, v in [("a", 1.0), ("b", math.nan), ("c", 3.0), ("d", 4.0)]:      # "a" evicted
        w.push(k, v)
    assert len(w) == 3 and w.n_valid == 2
    w.push("a", 10.0)                              # "a" is free again; "b" (the NaN row) leaves
    assert [k for k in w._data] == ["c", "d", "a"]
    check_window(w, [3.0, 4.0, 10.0])


def test_r4b_numpy_and_int_inputs_are_taken_at_their_float_value():
    w = RunningWindow(4)
    raw = [np.float32(0.1), np.int64(3), 2 ** 60 + 1, np.float64(1e-310)]
    for i, v in enumerate(raw):
        w.push(i, v)
    check_window(w, [float(v) for v in raw])


def test_r4b_storage_is_an_ordered_hash_map_with_o1_eviction():
    from collections import OrderedDict
    w = RunningWindow(2)
    assert isinstance(w._data, OrderedDict)
    for i in range(10):
        w.push(pd.Timestamp("2020-01-01") + pd.Timedelta(days=i), float(i))
    assert w.values() == [8.0, 9.0]


# ---- rule 4b O(1) timing -----------------------------------------------------------------------
MAX_RATIO = 4.0
N_TIMED = 5_000


def _time_ops(w, vals, start_key):
    """Seconds for N_TIMED (push + mean + std) operations on an already-filled window."""
    best = math.inf
    for rep in range(3):
        k0 = start_key + rep * N_TIMED
        t0 = time.perf_counter()
        for j, v in enumerate(vals):
            w.push(k0 + j, v)
            w.mean
            w.std()
        best = min(best, time.perf_counter() - t0)
    return best


def _filled_window(maxlen, n_before, value_fn):
    w = RunningWindow(maxlen)
    for i in range(n_before):
        w.push(i, value_fn(i))
    return w


@pytest.mark.parametrize("maxlen", [60, 252])
def test_r4b_per_tick_cost_does_not_grow_with_stream_length(maxlen):
    rng = np.random.default_rng(1)
    timed = [float(x) for x in rng.normal(0, 0.02, N_TIMED)]
    small = _filled_window(maxlen, 2_000, lambda i: 0.01 * math.sin(i))
    big = _filled_window(maxlen, 200_000, lambda i: 1e8 if i % 997 == 0 else 0.01 * math.sin(i))
    t_small = _time_ops(small, timed, 10 ** 7)
    t_big = _time_ops(big, timed, 10 ** 7)
    assert t_big / t_small < MAX_RATIO, (maxlen, t_small, t_big)


@pytest.mark.parametrize("n_before", [25_000, 200_000])
def test_r4b_per_tick_cost_does_not_grow_with_window_size(n_before):
    rng = np.random.default_rng(2)
    timed = [float(x) for x in rng.normal(0, 0.02, N_TIMED)]
    small = _filled_window(60, n_before, lambda i: 0.01 * math.cos(i))
    big = _filled_window(20_000, n_before, lambda i: 0.01 * math.cos(i))
    t_small = _time_ops(small, timed, 10 ** 7)
    t_big = _time_ops(big, timed, 10 ** 7)
    assert t_big / t_small < MAX_RATIO, (n_before, t_small, t_big)


def test_r4b_per_tick_cost_on_geometric_stream_does_not_grow_with_length():
    # A geometric stream was the round-5 design's "re-sum storm" case; exact sums have no re-sum.
    geo = lambda i: 1.0001 ** (i % 7000) * (1 if i % 2 else -1)          # noqa: E731
    timed = [geo(i) for i in range(N_TIMED)]
    small = _filled_window(60, 2_000, geo)
    big = _filled_window(60, 200_000, geo)
    t_small = _time_ops(small, timed, 10 ** 7)
    t_big = _time_ops(big, timed, 10 ** 7)
    assert t_big / t_small < MAX_RATIO, (t_small, t_big)


# =================================================================================================
# RULE 4a -- batch prefix-sum windows: equal the exact recomputation within 1e-12, O(1) per query
# =================================================================================================
def _exact_window(vals, dates, q, L):
    mask = dates < q
    win = [v for v in np.asarray(vals)[mask][-L:].tolist() if math.isfinite(v)]
    return win


def test_r4a_prefix_window_within_1e12_of_exact_with_bursts_and_gaps():
    rng = np.random.default_rng(31)
    n = 1500
    dates = pd.bdate_range("2005-01-03", periods=n)
    r = rng.normal(4e-4, 0.018, n)
    r[200:240] = 1e8
    r[600:610] = -1e6
    r[900:905] = np.nan
    r[1000] = np.inf
    rp = _RollingPrefix(dates, r)
    worst = 0.0
    for i in range(1, n + 2, 7):
        q = dates[i] if i < n else dates[-1] + pd.Timedelta(days=3)
        for L in (2, 15, 16, 17, 31, 32, 33, 60, 252):
            m, s, k = rp.window(q, L)
            win = _exact_window(r, dates, q, L)
            assert k == len(win)
            if len(win) >= 2 and max(abs(x) for x in win) < 1.0:
                fr = [Fraction(x) for x in win]
                mu = sum(fr) / len(fr)
                sd = math.sqrt(float(sum((x - mu) ** 2 for x in fr) / (len(fr) - 1)))
                worst = max(worst, abs(m - float(mu)), abs(s - sd))
    assert worst <= TOL, worst


def test_r4a_cov_beta_within_1e12_of_exact_with_outliers_on_both_sides():
    rng = np.random.default_rng(32)
    n = 1200
    dates = pd.bdate_range("2005-01-03", periods=n)
    x = rng.normal(3e-4, 0.011, n)
    y = 0.8 * x + rng.normal(0, 0.009, n)
    x[100:130] = 1e7
    y[500:505] = -1e8
    y[700] = np.nan
    rc = _RollingCov(pd.Series(y, index=dates), pd.Series(x, index=dates))
    ok = np.isfinite(x) & np.isfinite(y)
    xd, yd, dd = x[ok], y[ok], dates[ok]
    for i in range(3, len(dd), 9):
        for L in (3, 16, 17, 60, 252):
            lo = max(0, i - L)
            xs, ys = xd[lo:i], yd[lo:i]
            if len(xs) < 2 or max(np.abs(xs).max(), np.abs(ys).max()) >= 1.0:
                continue
            fx, fy = [Fraction(v) for v in xs], [Fraction(v) for v in ys]
            mx, my = sum(fx) / len(fx), sum(fy) / len(fy)
            exact = float(sum((a - mx) * (b - my) for a, b in zip(fx, fy)) / sum((a - mx) ** 2 for a in fx))
            assert abs(rc.beta(dd[i], L) - exact) <= TOL, (i, L)


# Rule 4a, degenerate windows. The batch structures still take the variance as
# "sum of squares - n * mean^2" (ENGINE_SPEC note 9(b): fine "where the mean is nowhere near the
# spread"). When a window's values are (nearly) all the same NON-zero number, that subtraction
# cancels and leaves rounding noise: measured std 1.2e-11 for 60 x 0.001 (exact: 0), 1.8e-10 for
# 60 x 0.0123, 1.6e-10 off on 0.01 + 1e-10 noise -- past rule 4's 1e-12 bar -- and an OLS beta
# against a constant hedge return comes back 1.5 / 1.0 / -0.0 instead of undefined (NaN, which the
# engine would turn into an unhedged trade). Not reachable with real equity returns (a stale price
# gives returns of exactly 0, which IS exact), hence non-blocking; a cheap fix is to sum
# (v - first value of the window) instead of v, or fall back to the direct two-pass sum when
# var < ~1e-8 * mean^2 (still O(L), independent of the history length).
@pytest.mark.xfail(strict=True, reason="rule 4a: one-pass variance cancels on constant non-zero windows "
                                       "(std ~1e-11..1e-10 instead of 0; beta 1.5 instead of NaN)")
def test_r4a_constant_nonzero_window_has_zero_std_and_undefined_beta():
    n = 300
    dates = pd.bdate_range("2010-01-04", periods=n)
    for c in (0.001, 0.0123, 1e-3 / 3):
        rp = _RollingPrefix(dates, np.full(n, c))
        for i in range(20, n, 11):
            for L in (17, 60, 252):
                _m, s, _k = rp.window(dates[i], L)
                assert s <= TOL, (c, i, L, s)
    rng = np.random.default_rng(0)
    rc = _RollingCov(pd.Series(rng.normal(0, 0.01, n), index=dates), pd.Series(np.full(n, 0.001), index=dates))
    for i in (100, 200, 300 - 1):
        assert math.isnan(rc.beta(dates[i], 60)), rc.beta(dates[i], 60)


N_Q = 10_000


def _best(fn, reps=3):
    b = math.inf
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        b = min(b, time.perf_counter() - t0)
    return b


@pytest.mark.parametrize("L", [60, 252])
def test_r4a_query_time_independent_of_history_length_at_two_lookbacks(L):
    def make(n):
        rng = np.random.default_rng(n + L)
        dates = pd.date_range("1700-01-01", periods=n, freq="D")
        rp = _RollingPrefix(dates, rng.normal(0, 0.02, n))
        rc = _RollingCov(pd.Series(rng.normal(0, 0.02, n), index=dates), pd.Series(rng.normal(0, 0.02, n), index=dates))
        q = list(dates[rng.integers(L + 10, n, N_Q)])
        return lambda: [(rp.window(d, L), rc.beta(d, L)) for d in q]
    t_small, t_big = _best(make(2_000)), _best(make(200_000))
    assert t_big / t_small < MAX_RATIO, (L, t_small, t_big)


# =================================================================================================
# Synthetic market data (self-contained; nothing on disk is read)
# =================================================================================================
SYMS = ["MGM", "WYNN", "RRR", "BYD", "SPY"]


def make_daily(start="2023-01-03", end="2024-12-31", syms=SYMS, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = cal.trading_days(start, end)
    frames = []
    for k, sym in enumerate(syms):
        p0 = 30.0 + 25.0 * k
        close = p0 * np.cumprod(1 + rng.normal(0.0003, 0.018, len(days)))
        prev = np.concatenate([[p0], close[:-1]])
        open_ = prev * (1 + rng.normal(0, 0.005, len(days)))
        vol = rng.integers(500_000, 4_000_000, len(days)).astype(float)
        frames.append(pd.DataFrame({
            "date": days, "ticker": sym, "open": open_, "high": np.maximum(open_, close) * 1.003,
            "low": np.minimum(open_, close) * 0.997, "close": close, "adj_close": close * 0.98,
            "volume": vol, "dollar_volume": vol * close,
        }))
    return pd.concat(frames, ignore_index=True)


def make_minute(sessions, px=50.0, first="09:30", last="15:59") -> pd.DataFrame:
    """1-minute bars from `first` to `last` on each session, rth flagged True by the CLOCK (like
    step0g). The bar's open encodes its minute, so a test can tell which bar was used."""
    frames = []
    for d in sessions:
        d = pd.Timestamp(d)
        ts = pd.date_range(pd.Timestamp(f"{d.date()} {first}", tz=TZ),
                           pd.Timestamp(f"{d.date()} {last}", tz=TZ), freq="1min")
        opens = px + (ts.hour * 60 + ts.minute) / 1000.0
        frames.append(pd.DataFrame({"ts": ts, "open": opens, "high": opens, "low": opens,
                                    "close": opens, "volume": 100.0, "rth": True}))
    return pd.concat(frames, ignore_index=True)


def et(s):
    return pd.Timestamp(s, tz=TZ)


@pytest.fixture(scope="module")
def daily():
    return make_daily()


@pytest.fixture(scope="module")
def daily_2025():
    return make_daily(end="2025-02-28")


def legs3(mode="dollar", hedge=("RRR",)):
    return LegSpec(long_basket=["MGM", "WYNN"], hedge=list(hedge), hedge_mode=mode)


def trade(info, hold=3, weight=1.0, month="2024-02", exit_rule=None):
    return Trade("T", month, info, exit_rule or ("hold_days", hold), weight)


def without(df, sym, cond):
    return df.loc[~((df["ticker"] == sym) & cond(df["date"]))]


def assert_skipped(res, reason, n=1):
    t = res.trades
    assert len(t) == n
    assert (t["skipped_reason"] == reason).all(), t["skipped_reason"].tolist()
    for col in ("gross_ret", "cost_ret", "net_ret", "basket_ret", "hedge_ret"):
        assert t[col].isna().all(), col
    assert len(res.daily) == 0


class RecordingStore(PriceStore):
    """PriceStore that records every price it hands out (and the session it belongs to)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.sessions_read = []

    def entry_price(self, sym, ts):
        out = super().entry_price(sym, ts)
        self.sessions_read.append(("entry", sym, pd.Timestamp(out[1].date())))
        return out

    def close(self, sym, d):
        self.sessions_read.append(("close", sym, pd.Timestamp(d).normalize()))
        return super().close(sym, d)

    def adj_close(self, sym, d):
        self.sessions_read.append(("adj_close", sym, pd.Timestamp(d).normalize()))
        return super().adj_close(sym, d)


# =================================================================================================
# RULES 1 + 7 -- same session + same source, or the trade doesn't go through; missing data skips
# =================================================================================================
SESSION = pd.Timestamp("2024-04-09")
NEXT = cal.next_trading_day(SESSION)


@pytest.mark.parametrize("first_bars", [("09:30", "09:41", "09:59"), ("09:59", "09:30", "10:00"),
                                        ("10:00", "10:00", "09:31")])
def test_r1_r7_different_minutes_inside_30min_fill_each_leg_at_its_own_bar(daily, first_bars):
    minute = {s: make_minute([SESSION], px=40.0 + i, first=f) for i, (s, f) in enumerate(zip(["MGM", "WYNN", "RRR"], first_bars))}
    ps = PriceStore(daily=daily, minute=minute)
    res = run_trades([trade(et(f"{SESSION.date()} 08:00"), hold=2)], legs3(), ps, CostModel.zero())
    row = res.trades.iloc[0]
    assert row["skipped_reason"] == "" and row["fill_source"] == "1m" and row["d0"] == SESSION
    # hand-check gross P&L: each leg priced from ITS OWN first bar's open
    dd = daily.set_index(["ticker", "date"])
    days = cal.trading_days(SESSION, cal.shift_trading_days(SESSION, 2))
    total = 0.0
    for i, (sym, f) in enumerate(zip(["MGM", "WYNN", "RRR"], first_bars)):
        hh, mm = map(int, f.split(":"))
        fill = 40.0 + i + (hh * 60 + mm) / 1000.0
        notional = 0.5e6 if sym != "RRR" else -1e6
        v = notional
        for j, d in enumerate(days):
            r = dd.loc[(sym, d), "close"] / fill - 1 if j == 0 else dd.loc[(sym, d), "adj_close"] / dd.loc[(sym, days[j - 1]), "adj_close"] - 1
            total += v * r
            v *= 1 + r
    assert row["gross_ret"] == pytest.approx(total / 1e6, abs=1e-12)


@pytest.mark.parametrize("late_leg", ["MGM", "WYNN", "RRR"])
def test_r1_any_leg_with_no_bar_within_30min_voids_the_trade(daily, late_leg):
    sess = [SESSION, NEXT]
    minute = {s: make_minute(sess, px=40.0 + i, first="10:01" if s == late_leg else "09:30")
              for i, s in enumerate(["MGM", "WYNN", "RRR"])}
    res = run_trades([trade(et(f"{SESSION.date()} 08:00"), hold=2)], legs3(), PriceStore(daily=daily, minute=minute), CostModel())
    assert_skipped(res, "leg_fill_mismatch")


def test_r1_mixed_source_on_a_coincidentally_matching_session_is_still_a_mismatch(daily):
    # Pre-market info: a leg without minute data falls back to TODAY's daily open (same session),
    # the others fill on today's 09:30 bar. Same session, different source -> mismatch.
    minute = {s: make_minute([SESSION], px=40.0 + i) for i, s in enumerate(["MGM", "WYNN"])}
    res = run_trades([trade(et(f"{SESSION.date()} 08:00"))], legs3(), PriceStore(daily=daily, minute=minute), CostModel())
    assert_skipped(res, "leg_fill_mismatch")
    assert res.trades.iloc[0]["d0"] == SESSION


@pytest.mark.parametrize("case", ["unknown_hedge", "hedge_ends_before_fill", "anchor_ends_before_fill",
                                  "hole_on_d0_with_minute_fill", "hole_on_d1", "hole_mid_window",
                                  "ends_inside_window"])
def test_r1_missing_price_data_skips_only_that_trade_and_leaves_no_partial_pnl(daily, case):
    good = trade(et("2024-02-05 17:00"), hold=3, month="2024-01")         # fills 02-06 .. 02-09
    bad = trade(et("2024-05-06 17:00"), hold=4, month="2024-04")          # fills 05-07 .. 05-13
    d0, d1 = pd.Timestamp("2024-05-07"), pd.Timestamp("2024-05-13")
    minute = {}
    legs = legs3()
    df = daily
    expect = "missing_price_data"
    if case == "unknown_hedge":
        # ZZZ (no data at all) is an active hedge leg only from May on -> only the bad trade needs it
        legs = LegSpec(["MGM", "WYNN"], ["RRR", "ZZZ"], "dollar",
                       universe_filter=lambda s, d: s != "ZZZ" or d >= pd.Timestamp("2024-05-01"))
    elif case == "hedge_ends_before_fill":
        df = without(daily, "RRR", lambda d: d >= pd.Timestamp("2024-05-01"))
    elif case == "anchor_ends_before_fill":
        df = without(daily, "MGM", lambda d: d >= pd.Timestamp("2024-05-01"))
    elif case == "hole_on_d0_with_minute_fill":
        # every leg fills on a real 1m bar on d0, but WYNN's DAILY bar for d0 is missing
        df = without(daily, "WYNN", lambda d: d == d0)
        minute = {s: make_minute([pd.Timestamp("2024-02-06"), d0], px=40.0 + i) for i, s in enumerate(["MGM", "WYNN", "RRR"])}
    elif case == "hole_on_d1":
        df = without(daily, "RRR", lambda d: d == d1)
    elif case == "hole_mid_window":
        df = without(daily, "MGM", lambda d: d == pd.Timestamp("2024-05-09"))
    elif case == "ends_inside_window":
        df = without(daily, "WYNN", lambda d: d > pd.Timestamp("2024-05-09"))
        expect = "exit_beyond_data"
    ps = PriceStore(daily=df, minute=minute)
    res = run_trades([good, bad], legs, ps, CostModel())
    t = res.trades.set_index("signal_month")
    assert t.loc["2024-04", "skipped_reason"] == expect
    for col in ("gross_ret", "cost_ret", "net_ret", "basket_ret", "hedge_ret", "hedge_ratio"):
        assert pd.isna(t.loc["2024-04", col]), col
    assert res.skip_counts == {expect: 1}
    if case in ("unknown_hedge", "hedge_ends_before_fill", "anchor_ends_before_fill"):
        assert pd.isna(t.loc["2024-04", "d0"]) and pd.isna(t.loc["2024-04", "entry_ts"])
    # the good trade is untouched and the skipped one left nothing in the daily table
    alone = run_trades([good], legs, ps, CostModel())
    pd.testing.assert_frame_equal(res.daily, alone.daily, check_exact=True)
    assert res.daily.index.max() == pd.Timestamp("2024-02-09")
    # and the order of the trades does not matter
    rev = run_trades([bad, good], legs, ps, CostModel())
    pd.testing.assert_frame_equal(rev.daily, alone.daily, check_exact=True)


def test_r1_missing_price_data_is_a_lookup_error_with_a_plain_message():
    ps = PriceStore(daily=make_daily(syms=["MGM"]), minute={})
    with pytest.raises(MissingPriceData) as ei:
        ps.close("MGM", pd.Timestamp("2030-01-02"))
    assert isinstance(ei.value, KeyError) and isinstance(ei.value, ValueError)
    assert str(ei.value).startswith("No daily bar for MGM")


# Round 6 catches EVERY LookupError around the entry fills and the marking, not just
# MissingPriceData. A KeyError that is a SCHEMA bug -- the daily file's "close" column renamed to
# "Close", "ticker" renamed to "symbol", "open" missing, or a minute frame without an "open"
# column -- is then reported as "missing_price_data" for EVERY trade: a whole backtest quietly comes
# back with zero completed trades instead of failing loudly (the round-4 "fail loudly" rule for
# broken data). Measured: all four cases give skip_counts {'missing_price_data': 1}, no error.
# Cheap fix: `except MissingPriceData` instead of `except LookupError` in engine.run_trades.
@pytest.mark.xfail(strict=True, reason="rule 1 skip path swallows schema KeyErrors (renamed/missing "
                                       "columns) as missing_price_data instead of raising")
@pytest.mark.parametrize("broken", ["daily_close_renamed", "daily_ticker_renamed", "daily_open_renamed",
                                    "minute_without_open"])
def test_r1_a_schema_error_is_not_mistaken_for_missing_data(daily, broken):
    minute = {}
    df = daily
    if broken == "daily_close_renamed":
        df = daily.rename(columns={"close": "Close"})
    elif broken == "daily_ticker_renamed":
        df = daily.rename(columns={"ticker": "symbol"})
    elif broken == "daily_open_renamed":
        df = daily.rename(columns={"open": "Open"})
    else:
        minute = {s: make_minute([pd.Timestamp("2024-03-12")], px=40.0 + i).drop(columns=["open"])
                  for i, s in enumerate(["MGM", "WYNN", "RRR"])}
    with pytest.raises((KeyError, ValueError)):
        run_trades([trade(et("2024-03-11 17:00"))], legs3(), PriceStore(daily=df, minute=minute), CostModel())


def test_r1_present_but_blank_bar_still_raises(daily):
    blank = daily.copy()
    blank.loc[(blank["ticker"] == "RRR") & (blank["date"] == pd.Timestamp("2024-03-13")), "close"] = np.nan
    blank.loc[(blank["ticker"] == "RRR") & (blank["date"] == pd.Timestamp("2024-03-13")), "adj_close"] = np.nan
    with pytest.raises(ValueError, match="RRR"):
        run_trades([trade(et("2024-03-12 17:00"))], legs3(), PriceStore(daily=blank, minute={}), CostModel())


@pytest.mark.parametrize("mode,hedge", [("beta", ("SPY",)), ("beta", ("RRR", "BYD")), ("dollar", ("RRR", "BYD"))])
def test_r7_sizing_and_cost_windows_use_only_data_before_d0(daily, mode, hedge):
    # Rewrite EVERYTHING from d0 on (prices, volumes) for every symbol: P&L changes, but the hedge
    # ratio (beta window) and the cost (sigma/ADV windows) must not move by a single bit.
    info = et("2024-06-10 17:00")
    d0 = pd.Timestamp("2024-06-11")
    legs = LegSpec(["MGM", "WYNN"], list(hedge), mode)
    base = run_trades([trade(info, hold=4)], legs, PriceStore(daily=daily, minute={}), CostModel())
    rng = np.random.default_rng(99)
    future = daily["date"] >= d0
    shook = daily.copy()
    k = rng.uniform(0.5, 1.5, future.sum())
    for col in ("open", "high", "low", "close", "adj_close"):
        shook.loc[future, col] = shook.loc[future, col] * k
    shook.loc[future, "volume"] *= 50
    shook.loc[future, "dollar_volume"] *= 50
    alt = run_trades([trade(info, hold=4)], legs, PriceStore(daily=shook, minute={}), CostModel())
    a, b = base.trades.iloc[0], alt.trades.iloc[0]
    assert a["skipped_reason"] == b["skipped_reason"] == "" and a["d0"] == d0
    assert a["hedge_ratio"] == b["hedge_ratio"]
    # costs: entry/exit side costs use sigma/ADV strictly before d0 and the leg notionals; the
    # notionals depend only on the hedge ratio -> cost_ret identical, bit for bit
    assert a["cost_ret"] == b["cost_ret"]
    assert a["gross_ret"] != b["gross_ret"]                                 # the perturbation did bite


# =================================================================================================
# RULE 2 -- hard-coded early closes
# =================================================================================================
def test_r2_every_table_day_closes_at_1300_and_no_fill_at_or_after_it():
    for day, hhmm in cal.EARLY_CLOSES.items():
        d = pd.Timestamp(day)
        _o, c = cal.session_open_close(d)
        assert c == et(f"{day} {hhmm}")
        nxt = cal.next_trading_day(d)
        minute = {s: make_minute([d, nxt], px=40.0 + i) for i, s in enumerate(["MGM", "WYNN", "RRR"])}
        ps = PriceStore(daily=make_daily(start=str((d - pd.Timedelta(days=40)).date()),
                                         end=str((d + pd.Timedelta(days=20)).date()), syms=["MGM", "WYNN", "RRR"]),
                        minute=minute)
        for info in (f"{day} 12:58:30", f"{day} 12:59:30", f"{day} 13:00", f"{day} 15:00"):
            px, fts, src = ps.entry_price("RRR", et(info))
            assert fts >= et(info)
            assert not (fts.date() == d.date() and fts >= c), (info, fts)
        if d > DEV_END_TS:
            continue          # 2025/2026 table days are holdout dates: a dev run (correctly) drops them
        # 12:59:30: every bar inside the 30-min tolerance is at/after the 13:00 close -> all legs
        # fall back together to the NEXT session's daily open (same session + same source = a fill)
        res = run_trades([trade(et(f"{day} 12:59:30"), hold=1)], legs3(), ps, CostModel())
        row = res.trades.iloc[0]
        assert row["skipped_reason"] == "" and row["d0"] == nxt and row["fill_source"] == "daily_open"
        # 13:00 sharp: after the close -> the next session's 09:30 1-minute bar
        res = run_trades([trade(et(f"{day} 13:00"), hold=1)], legs3(), ps, CostModel())
        row = res.trades.iloc[0]
        assert row["skipped_reason"] == "" and row["d0"] == nxt and row["fill_source"] == "1m"
        assert row["entry_ts"] == et(f"{nxt.date()} 09:30")


def test_r2_table_is_authoritative_inside_its_range(monkeypatch):
    # A library close that disagrees with the table is ignored inside 2015..2026.
    sched = cal._get_schedule().copy()
    d = pd.Timestamp("2024-03-05")
    sched.loc[d, "market_close"] = pd.Timestamp("2024-03-05 18:00", tz="UTC")        # 13:00 ET
    monkeypatch.setattr(cal, "_schedule", sched)
    assert cal.session_open_close(d)[1] == et("2024-03-05 16:00")
    assert cal.session_open_close(pd.Timestamp("2024-12-24"))[1] == et("2024-12-24 13:00")


# =================================================================================================
# RULE 3 -- months in order; a misaligned exclude raises
# =================================================================================================
def _months(n, start="2015-01"):
    return [str(p) for p in pd.period_range(start, periods=n, freq="M")]


@pytest.mark.parametrize("mutate", ["swap_last_two", "reverse", "dup", "gap_for_yoy", "space", "slash",
                                    "month13", "int_labels", "timestamps", "periods"])
def test_r3_bad_month_index_raises(mutate):
    idx = _months(30)
    vals = np.arange(1.0, 31.0)
    if mutate == "swap_last_two":
        idx[-1], idx[-2] = idx[-2], idx[-1]
    elif mutate == "reverse":
        idx = idx[::-1]
    elif mutate == "dup":
        idx[10] = idx[9]
    elif mutate == "gap_for_yoy":
        idx = idx[:15] + _months(15, start="2017-01")
    elif mutate == "space":
        idx[5] = idx[5] + " "
    elif mutate == "slash":
        idx[5] = idx[5].replace("-", "/")
    elif mutate == "month13":
        idx[-1] = "2017-13"
    elif mutate == "int_labels":
        idx = list(range(30))
    elif mutate == "timestamps":
        idx = list(pd.date_range("2015-01-31", periods=30, freq="ME"))
    elif mutate == "periods":
        idx = pd.period_range("2015-01", periods=30, freq="M")
    s = pd.Series(vals, index=idx)
    with pytest.raises(ValueError):
        yoy(s)
    if mutate != "gap_for_yoy":                     # expanding_z allows gaps by design
        with pytest.raises(ValueError):
            expanding_z(s)


@pytest.mark.parametrize("kind", ["range", "dates", "ymd_strings", "unsorted", "dup", "int_months"])
def test_r3_misaligned_exclude_raises(kind):
    idx = _months(40, "2018-01")
    s = pd.Series(np.random.default_rng(1).normal(size=40), index=idx)
    flag = (pd.Index(idx) >= "2020-03") & (pd.Index(idx) <= "2021-06")
    if kind == "range":
        ex = pd.Series(flag.astype(int))
    elif kind == "dates":
        ex = pd.Series(flag.astype(int), index=pd.date_range("2018-01-31", periods=40, freq="ME"))
    elif kind == "ymd_strings":
        ex = pd.Series(flag.astype(int), index=[f"{m}-01" for m in idx])
    elif kind == "unsorted":
        ex = pd.Series(flag.astype(int), index=idx).iloc[::-1]
    elif kind == "dup":
        ex = pd.Series(flag.astype(int), index=idx[:-1] + [idx[-2]])
    else:
        ex = pd.Series(flag.astype(int), index=[int(m.replace("-", "")) for m in idx])
    with pytest.raises(ValueError):
        expanding_z(s, min_periods=6, exclude=ex)


def test_r3_expanding_z_with_exclude_equals_exact_naive():
    idx = _months(80, "2016-01")
    rng = np.random.default_rng(4)
    s = pd.Series(rng.normal(0.02, 0.1, 80), index=idx)
    s.iloc[[3, 40]] = np.nan
    ex = pd.Series(((pd.Index(idx) >= "2020-03") & (pd.Index(idx) <= "2022-06")).astype(float), index=idx)
    ex = ex.iloc[10:]                               # partial cover is allowed
    z = expanding_z(s, min_periods=12, exclude=ex)
    exd = ex.reindex(idx).fillna(0)
    for t in range(80):
        hist = [s.iloc[j] for j in range(t) if exd.iloc[j] == 0 and not np.isnan(s.iloc[j])]
        if len(hist) < 12:
            assert np.isnan(z.iloc[t])
            continue
        mu, sd = statistics.fmean(hist), statistics.stdev(hist)
        expect = (s.iloc[t] - mu) / sd
        if np.isnan(expect):
            assert np.isnan(z.iloc[t])
        else:
            assert abs(z.iloc[t] - expect) <= 1e-9, t


# =================================================================================================
# RULE 5 -- weight 0 (or not a number) is not a trade
# =================================================================================================
class _Exploding:
    def __getattr__(self, name):
        raise AssertionError(f"touched PriceStore.{name}")


@pytest.mark.parametrize("w", [0, 0.0, -0.0, np.float64(0.0), np.int64(0), float("nan"), float("inf"), -np.inf])
def test_r5_zero_or_non_finite_weight_never_touches_prices(w):
    res = run_trades([trade(et("2024-03-11 17:00"), weight=w)], legs3("beta"), _Exploding(), CostModel())
    assert_skipped(res, "zero_weight")
    assert res.skip_counts == {"zero_weight": 1}


def test_r5_zero_weight_next_to_real_trades_changes_nothing(daily):
    ps = PriceStore(daily=daily, minute={})
    real = [trade(et("2024-03-11 17:00"), month="2024-01"), trade(et("2024-04-15 17:00"), weight=-0.5, month="2024-03")]
    zero = [trade(et("2024-03-12 17:00"), weight=0.0, month="2024-02")]
    a = run_trades(real, legs3(), ps, CostModel())
    b = run_trades(real[:1] + zero + real[1:], legs3(), ps, CostModel())
    pd.testing.assert_frame_equal(a.daily, b.daily, check_exact=True)
    assert b.skip_counts == {"zero_weight": 1}


# =================================================================================================
# RULE 6 -- the whole window must be <= DEV_END (D20); a dev run needs no 2025 prices
# =================================================================================================
@pytest.fixture
def no_holdout(monkeypatch):
    monkeypatch.delenv("RUN_HOLDOUT", raising=False)


def test_r6_holdout_and_all_are_locked(no_holdout, daily):
    for sample in ("holdout", "all"):
        with pytest.raises(PermissionError):
            run_trades([trade(et("2024-03-11 17:00"))], legs3(), PriceStore(daily=daily, minute={}), CostModel(), sample=sample)


@pytest.mark.parametrize("exit_rule,expect", [
    (("hold_days", 1), ""),                                   # 12-27 -> 12-30: fully dev
    (("hold_days", 2), ""),                                   # -> 12-31: fully dev
    (("hold_days", 3), "straddles_holdout"),                  # -> 2025-01-02
    (("close_on", "2024-12-31"), ""),
    (("close_on", "2025-01-01"), "straddles_holdout"),        # holiday rolls to 01-02
    (("close_on", pd.Timestamp("2025-01-01 03:00", tz="UTC")), ""),   # = 2024-12-31 22:00 ET
])
def test_r6_window_boundary(no_holdout, daily_2025, exit_rule, expect):
    ps = RecordingStore(daily=daily_2025, minute={})
    t = Trade("T", "2024-11", et("2024-12-26 17:00"), exit_rule, 1.0)
    res = run_trades([t], legs3(), ps, CostModel(), sample="dev")
    row = res.trades.iloc[0]
    assert row["skipped_reason"] == expect
    assert all(s <= DEV_END_TS for _k, _sym, s in ps.sessions_read), ps.sessions_read
    if expect:
        assert_skipped(res, expect)
        assert row["d0"] <= DEV_END_TS and row["entry_ts"] < et("2025-01-01")
    else:
        assert res.daily.index.max() <= DEV_END_TS


def test_r6_dev_result_is_identical_with_or_without_2025_data(no_holdout, daily_2025):
    # The dev result may not depend on whether 2025 prices exist at all.
    trades = [trade(et("2024-11-04 17:00"), hold=5, month="2024-09"),
              trade(et("2024-12-20 17:00"), hold=3, month="2024-10"),       # 12-23 .. 12-27
              trade(et("2024-12-26 17:00"), hold=4, month="2024-11"),       # straddles
              trade(et("2024-12-31 16:30"), hold=2, month="2024-12"),       # info after last dev close
              trade(et("2025-01-15 17:00"), hold=2, month="2025-01")]       # holdout
    cut = daily_2025.loc[daily_2025["date"] <= DEV_END_TS]
    a = run_trades(trades, legs3(), PriceStore(daily=daily_2025, minute={}), CostModel(), sample="dev")
    b = run_trades(trades, legs3(), PriceStore(daily=cut, minute={}), CostModel(), sample="dev")
    pd.testing.assert_frame_equal(a.trades, b.trades, check_exact=True)
    pd.testing.assert_frame_equal(a.daily, b.daily, check_exact=True)
    assert a.skip_counts == {"straddles_holdout": 1}
    assert set(a.trades["signal_month"]) == {"2024-09", "2024-10", "2024-11"}


def test_r6_holdout_is_the_mirror_image(monkeypatch, daily_2025):
    monkeypatch.setenv("RUN_HOLDOUT", "1")
    trades = [trade(et("2024-12-20 17:00"), hold=3, month="2024-10"),       # fully dev
              trade(et("2024-12-26 17:00"), hold=4, month="2024-11"),       # straddles
              trade(et("2025-01-15 17:00"), hold=2, month="2025-01")]
    ps = PriceStore(daily=daily_2025, minute={})
    dev = run_trades(trades, legs3(), ps, CostModel(), sample="dev")
    hold = run_trades(trades, legs3(), ps, CostModel(), sample="holdout")
    allr = run_trades(trades, legs3(), ps, CostModel(), sample="all")
    assert list(hold.trades["signal_month"]) == ["2024-11", "2025-01"]
    assert (hold.trades["skipped_reason"] == "").all()
    assert list(allr.trades["signal_month"]) == ["2024-10", "2024-11", "2025-01"]
    assert list(dev.trades["skipped_reason"]) == ["", "straddles_holdout"]


def test_r6_info_after_last_dev_close_reads_no_price(no_holdout):
    res = run_trades([trade(et("2024-12-31 16:00"), hold=1), trade(et("2025-01-01 10:00"), hold=1)],
                     legs3(), _Exploding(), CostModel(), sample="dev")
    assert len(res.trades) == 0 and len(res.daily) == 0


# ENGINE_SPEC note 8(g) says the earliest-fill short-circuit means "a dev run never needs 2025
# prices"; note 10(b) narrows it to "in the ordinary case". Not true for INTRADAY information on the
# last dev session whose fill cannot happen that day: info at 10:00 on 2024-12-31 with no minute
# data (the daily-open fallback rolls to the NEXT session), or info at 15:59:30 WITH full minute
# data (the 15:59 bar opened before the info; the 16:00 bar is at the close). The earliest-fill
# check passes (the info arrives before the 2024-12-31 close), so the engine asks PriceStore for
# every leg's fill and gets the 2025-01-02 09:30 open for all three, then drops the trade (d0 >
# DEV_END, no row) -- the 2025 price is read but never reaches the result. With data that ends at
# 2024-12-31 the very same dev run instead returns a "missing_price_data" row, so the dev result
# depends on whether 2025 data exists. Non-blocking (no 2025 number reaches a dev result).
@pytest.mark.xfail(strict=True, reason="rule 6: a dev run reads 2025-01-02 fills for intraday info on "
                                       "2024-12-31 that cannot fill that day (and the dev result then "
                                       "depends on whether 2025 data exists)")
@pytest.mark.parametrize("info,with_minute", [("2024-12-31 10:00", False), ("2024-12-31 15:59:30", True)])
def test_r6_dev_run_never_reads_a_2025_fill(no_holdout, daily_2025, info, with_minute):
    minute = {}
    if with_minute:
        sess = [d for d in cal.trading_days("2024-12-30", "2025-01-06")]
        minute = {s: make_minute(sess, px=40.0 + i) for i, s in enumerate(["MGM", "WYNN", "RRR"])}
    ps = RecordingStore(daily=daily_2025, minute=minute)
    res = run_trades([trade(et(info), hold=1, month="2024-11")], legs3(), ps, CostModel(), sample="dev")
    assert all(s <= DEV_END_TS for _k, _sym, s in ps.sessions_read), ps.sessions_read
    cut = daily_2025.loc[daily_2025["date"] <= DEV_END_TS]
    res_cut = run_trades([trade(et(info), hold=1, month="2024-11")], legs3(), PriceStore(daily=cut, minute=minute),
                         CostModel(), sample="dev")
    pd.testing.assert_frame_equal(res.trades, res_cut.trades)


def test_r6_holdout_period_trade_leaves_no_trace_in_dev_even_when_skipped_for_other_reasons(no_holdout, daily_2025):
    ps = PriceStore(daily=daily_2025, minute={})
    trades = [trade(et("2025-01-10 17:00"), weight=0.0),                            # zero weight, holdout date
              Trade("T", "2025-01", et("2025-01-10 17:00"), ("close_on", "2025-01-02"), 1.0),   # exit_before_entry
              trade(et("2025-01-10 17:00"), month="2025-01")]
    legs = LegSpec(["MGM", "WYNN"], ["RRR", "BYD"], "dollar",
                   universe_filter=lambda s, d: not (s == "BYD" and d >= pd.Timestamp("2025-01-01")))
    res = run_trades(trades, legs, ps, CostModel(), sample="dev")
    assert len(res.trades) == 0 and res.skip_counts == {}
