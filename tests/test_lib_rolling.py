"""
test_lib_rolling.py -- tests for src/lib/rolling.py (OWNER DECISION #4, notes/ENGINE_SPEC.md
"OWNER DECISIONS": O(1) recency structures for rolling-window stats).

Two things are checked for each structure:
  1. Correctness: every O(1) (or O(log n)) query must equal a plain, straightforward
     recomputation (a Python loop with no cleverness) to within 1e-12 -- the owner's own bar
     ("must equal the straightforward recomputation within 1e-12").
  2. The "recency" mechanics themselves: the hash-map lookup really is exact (not approximate),
     and the streaming window really does evict the oldest entry, not some other one.
"""
import math

import numpy as np
import pandas as pd
import pytest

from src.lib.rolling import RunningWindow, _RollingCov, _RollingPrefix

TOL = 1e-12


# ------------------------------------------------------------------------------------------------
# _RollingPrefix (sigma / ADV style: one series, window = last `lookback` ROWS before d)
# ------------------------------------------------------------------------------------------------
def naive_window_stats(dates, values, d, lookback):
    """Plain-Python reference: last `lookback` ROWS with date < d, skipping NaN (matches pandas'
    own .tail(lookback).std()/mean() skipna semantics -- see src/lib/rolling.py's _RollingPrefix)."""
    pos = sum(1 for dt in dates if dt < d)
    window = [v for v in values[max(0, pos - lookback):pos]]
    usable = [v for v in window if not (isinstance(v, float) and math.isnan(v))]
    n = len(usable)
    if n == 0:
        return float("nan"), float("nan"), 0
    mean = sum(usable) / n
    if n < 2:
        return mean, float("nan"), n
    var = sum((x - mean) ** 2 for x in usable) / (n - 1)
    return mean, math.sqrt(var), n


@pytest.fixture
def dates_values():
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2022-01-03", periods=400)
    values = rng.normal(0, 1, len(dates))
    values[5] = np.nan   # an early NaN, like a return series' leading pct_change() NaN
    values[120] = np.nan
    return dates, values


@pytest.mark.parametrize("lookback", [1, 2, 5, 60, 252])
@pytest.mark.parametrize("pos", [1, 2, 6, 60, 121, 130, 399])
def test_rolling_prefix_matches_naive_recomputation(dates_values, lookback, pos):
    dates, values = dates_values
    rp = _RollingPrefix(dates, values)
    d = dates[pos]
    mean, std, n = rp.window(d, lookback)
    exp_mean, exp_std, exp_n = naive_window_stats(list(dates), list(values), d, lookback)
    assert n == exp_n
    if exp_n == 0:
        assert math.isnan(mean)
    else:
        assert mean == pytest.approx(exp_mean, abs=TOL, rel=TOL)
    if exp_n < 2:
        assert math.isnan(std)
    else:
        assert std == pytest.approx(exp_std, abs=TOL, rel=TOL)


def test_rolling_prefix_date_lookup_is_hash_map_not_bisect_for_exact_dates(dates_values):
    """The common case (query date IS one of the series' own dates) must use the O(1) dict path:
    monkeypatch away the bisect fallback and confirm an exact-date query still works."""
    dates, values = dates_values
    rp = _RollingPrefix(dates, values)
    rp._dates = None  # breaks searchsorted/bisect entirely -- only the dict path may be used now
    mean, std, n = rp.window(dates[200], lookback=10)
    exp_mean, exp_std, exp_n = naive_window_stats(list(dates), list(values), dates[200], 10)
    assert n == exp_n and mean == pytest.approx(exp_mean, abs=TOL)


def test_rolling_prefix_non_member_date_falls_back_to_bisect(dates_values):
    """A date that is NOT one of the series' own rows (e.g. a weekend) must still give the right
    answer via the bisect fallback."""
    dates, values = dates_values
    rp = _RollingPrefix(dates, values)
    # Every row in `dates` sits exactly at midnight (pd.bdate_range); noon the same day is
    # guaranteed to fall strictly between two rows (unlike dates[50] + 1 day, which can land on
    # another business day if dates[50] isn't a Friday) -- a reliable "not a row" gap either way.
    gap = dates[50] + pd.Timedelta(hours=12)
    assert gap not in set(dates)
    mean, std, n = rp.window(gap, lookback=20)
    exp_mean, exp_std, exp_n = naive_window_stats(list(dates), list(values), gap, 20)
    assert n == exp_n and mean == pytest.approx(exp_mean, abs=TOL)


def test_rolling_prefix_window_excludes_d_itself():
    dates = pd.bdate_range("2023-01-02", periods=10)
    values = np.arange(10, dtype=float)
    rp = _RollingPrefix(dates, values)
    mean, std, n = rp.window(dates[5], lookback=5)
    assert n == 5
    assert mean == pytest.approx(values[:5].mean())   # [0,1,2,3,4], not including index 5


# ------------------------------------------------------------------------------------------------
# _RollingCov (beta style: two series, window = last `lookback` ALIGNED (dropna) rows before d)
# ------------------------------------------------------------------------------------------------
def naive_beta(dates, y, x, d, lookback):
    pairs = [(dt, a, b) for dt, a, b in zip(dates, y, x)
             if dt < d and not math.isnan(a) and not math.isnan(b)]
    pairs = pairs[-lookback:]
    if len(pairs) < 2:
        return float("nan")
    ys = [p[1] for p in pairs]
    xs = [p[2] for p in pairs]
    n = len(ys)
    my, mx = sum(ys) / n, sum(xs) / n
    cov = sum((a - my) * (b - mx) for a, b in zip(ys, xs)) / (n - 1)
    var = sum((b - mx) ** 2 for b in xs) / (n - 1)
    return float("nan") if var == 0 else cov / var


@pytest.fixture
def two_series():
    rng = np.random.default_rng(11)
    dates = pd.bdate_range("2022-06-01", periods=300)
    x = pd.Series(rng.normal(0, 1, len(dates)), index=dates)
    y = pd.Series(1.3 * x.to_numpy() + rng.normal(0, 0.3, len(dates)), index=dates)
    y.iloc[10] = np.nan     # a gap in y only
    x.iloc[40] = np.nan     # a gap in x only -- both rows must drop out of the ALIGNED series
    return dates, y, x


@pytest.mark.parametrize("lookback", [2, 5, 60, 252])
@pytest.mark.parametrize("pos", [3, 15, 45, 100, 299])
def test_rolling_cov_beta_matches_naive_recomputation(two_series, lookback, pos):
    dates, y, x = two_series
    rc = _RollingCov(y, x)
    d = dates[pos]
    got = rc.beta(d, lookback)
    exp = naive_beta(list(dates), list(y.to_numpy()), list(x.to_numpy()), d, lookback)
    if math.isnan(exp):
        assert math.isnan(got)
    else:
        assert got == pytest.approx(exp, abs=TOL, rel=TOL)


def test_rolling_cov_recovers_exact_slope_noise_free():
    dates = pd.bdate_range("2023-01-02", periods=50)
    x = pd.Series(np.linspace(1, 2, 50), index=dates)
    y = pd.Series(2.5 * x.to_numpy() + 10.0, index=dates)   # y = 2.5x + 10 exactly
    rc = _RollingCov(y, x)
    assert rc.beta(dates[49], lookback=48) == pytest.approx(2.5, rel=1e-9)


def test_rolling_cov_drops_rows_where_either_side_is_nan():
    dates = pd.bdate_range("2023-01-02", periods=6)
    y = pd.Series([1.0, 2.0, np.nan, 4.0, 5.0, 6.0], index=dates)
    x = pd.Series([1.0, np.nan, 3.0, 4.0, 5.0, 6.0], index=dates)
    rc = _RollingCov(y, x)
    # only (d0,d3,d4,d5) survive dropna; strictly before d5 with lookback=10 -> d0,d3,d4
    got = rc.beta(dates[5], lookback=10)
    exp = naive_beta(list(dates), list(y.to_numpy()), list(x.to_numpy()), dates[5], 10)
    assert got == pytest.approx(exp, abs=TOL)


# ------------------------------------------------------------------------------------------------
# RunningWindow (streaming, bot-facing): OrderedDict hash-map + insertion-order eviction
# ------------------------------------------------------------------------------------------------
def test_running_window_matches_naive_recomputation_while_sliding():
    rng = np.random.default_rng(5)
    xs = rng.normal(0.0005, 0.02, 500)
    w = RunningWindow(maxlen=60)
    for i, x in enumerate(xs):
        w.push(i, x)
        lo = max(0, i + 1 - 60)
        window = xs[lo:i + 1]
        assert w.mean == pytest.approx(window.mean(), abs=TOL, rel=TOL)
        if len(window) >= 2:
            assert w.std() == pytest.approx(window.std(ddof=1), abs=TOL, rel=TOL)
        else:
            assert math.isnan(w.std())


def test_running_window_evicts_oldest_not_something_else():
    w = RunningWindow(maxlen=3)
    for k, v in [("a", 1.0), ("b", 2.0), ("c", 3.0)]:
        w.push(k, v)
    assert w.values() == [1.0, 2.0, 3.0]
    w.push("d", 4.0)              # "a" (oldest) must be evicted, not "b" or "c"
    assert w.values() == [2.0, 3.0, 4.0]
    assert len(w) == 3
    w.push("e", 5.0)
    assert w.values() == [3.0, 4.0, 5.0]


def test_running_window_rejects_duplicate_key():
    w = RunningWindow(maxlen=5)
    w.push("2024-01-02", 1.0)
    with pytest.raises(KeyError):
        w.push("2024-01-02", 2.0)


def test_running_window_mean_std_nan_when_empty_or_singleton():
    w = RunningWindow(maxlen=5)
    assert math.isnan(w.mean)
    assert math.isnan(w.std())
    w.push(1, 7.0)
    assert w.mean == pytest.approx(7.0)
    assert math.isnan(w.std())   # ddof=1 needs >= 2 points


def test_running_window_rejects_bad_maxlen():
    with pytest.raises(ValueError):
        RunningWindow(maxlen=0)


# ------------------------------------------------------------------------------------------------
# Round 5: no number from outside the window may enter the arithmetic (owner rule 4's 1e-12 bar
# must hold even after an outlier has passed through, and on long or price-level data).
# ------------------------------------------------------------------------------------------------
import statistics

from src.lib.rolling import _DIRECT_MAX_ROWS, _ChunkSums


def test_chunk_sums_equal_fsum_for_every_window_longer_than_the_direct_cutoff():
    """Exhaustive: every (lo, pos) pair with pos - lo > 16 on an array that spans several chunks,
    including a partial last chunk and a huge value, must equal an exact sum of just those rows."""
    rng = np.random.default_rng(8)
    for n in (17, 40, 64, 65, 100):
        v = rng.normal(0, 0.02, n)
        v[3] = 1e9                                   # a giant value near the start
        cs = _ChunkSums(v)
        for lo in range(n):
            for pos in range(lo + _DIRECT_MAX_ROWS + 1, n + 1):
                exact = math.fsum(v[lo:pos])
                assert abs(cs.range_sum(lo, pos) - exact) <= 1e-12 * max(1.0, abs(exact)), (n, lo, pos)


@pytest.mark.parametrize("outlier", [1e2, 1e4, 1e6, 1e8, -1e8])
def test_running_window_is_exact_at_every_tick_after_an_outlier_is_evicted(outlier):
    rng = np.random.default_rng(34)
    vals = list(rng.normal(5e-4, 0.02, 400))
    vals[10] = outlier
    w = RunningWindow(60)
    for i, v in enumerate(vals):
        w.push(i, v)
        if i >= 70:                                  # the outlier left the window at push 70
            win = vals[i - 59: i + 1]
            assert abs(w.mean - statistics.fmean(win)) <= TOL, i
            assert abs(w.std() - statistics.stdev(win)) <= TOL, i


def test_running_window_holds_1e12_on_a_price_level_stream():
    """Price LEVELS (~100 +- a few) instead of returns: the plain 'sum of squares minus n*mean^2'
    formula loses digits here; the anchored sums must not."""
    rng = np.random.default_rng(7)
    n = 20_000
    e = rng.normal(0, 0.01, n)
    lp = np.empty(n)
    lp[0] = 0.0
    for i in range(1, n):                            # mean-reverting log price, stays near 100
        lp[i] = 0.999 * lp[i - 1] + e[i]
    px = 100 * np.exp(lp)
    px[500] = 1e8                                    # one bad tick in the middle of it
    for maxlen in (60, 252):
        w = RunningWindow(maxlen)
        for i, v in enumerate(px):
            w.push(i, v)
            if i - maxlen < 500 <= i:
                continue                             # bad tick inside the window: std ~ 1e8/sqrt(n), no
                                                     # float64 answer can be within 1e-12 ABSOLUTE of it
            if i >= maxlen and (i % 211 == 0 or 500 + maxlen <= i <= 510 + maxlen):
                win = list(px[i - maxlen + 1: i + 1])
                assert abs(w.mean - statistics.fmean(win)) <= TOL, (maxlen, i)
                assert abs(w.std() - statistics.stdev(win)) <= TOL, (maxlen, i)


def test_running_window_has_no_resum_and_no_anchor_any_more():
    """Round 6 replaced the round-5 'anchor + periodic re-sum' design with exact integer sums:
    there is nothing to recompute, so no O(maxlen) step can ever run on a push (see the round-6
    section below for the exactness proof)."""
    w = RunningWindow(60)
    assert not hasattr(w, "_resum") and not hasattr(w, "_shift") and not hasattr(w, "_since_resum")
    for i, v in enumerate(np.random.default_rng(1).normal(5e-4, 0.02, 600)):
        w.push(i, v)
    assert isinstance(w._sum, int) and isinstance(w._sumsq, int)   # exact integers, not floats


def test_rolling_prefix_window_unaffected_by_an_earlier_outlier():
    rng = np.random.default_rng(1)
    n = 3000
    dates = pd.bdate_range("2012-01-02", periods=n)
    r = rng.normal(4e-4, 0.02, n)
    r[5] = 1e8                                       # one giant return early in the history
    rp = _RollingPrefix(dates, r)
    sr = pd.Series(r, index=dates)
    for d in dates[rng.integers(300, n, 200)]:
        for L in (17, 60, 252):
            m, s, k = rp.window(d, L)
            win = list(sr[sr.index < d].tail(L))
            assert k == L and abs(m - statistics.fmean(win)) <= TOL and abs(s - statistics.stdev(win)) <= TOL, (d, L)


def test_rolling_cov_beta_holds_1e12_on_a_200k_row_history_with_outliers():
    rng = np.random.default_rng(2)
    n = 200_000
    dates = pd.date_range("1700-01-01", periods=n, freq="D")
    x = rng.normal(3e-4, 0.012, n)
    y = 1.3 * x + rng.normal(0, 0.01, n)
    x[7], y[9] = 1e6, -1e6                           # outliers early in the history
    rc = _RollingCov(pd.Series(y, index=dates), pd.Series(x, index=dates))
    both = pd.DataFrame({"y": y, "x": x}, index=dates)
    for d in dates[rng.integers(300, n, 60)]:
        for L in (17, 252):
            h = both[both.index < d].tail(L)
            ref = statistics.covariance(list(h["y"]), list(h["x"])) / statistics.variance(list(h["x"]))
            assert abs(rc.beta(d, L) - ref) <= TOL, (d, L)


# ------------------------------------------------------------------------------------------------
# Round 6: the streaming sums are EXACT. Every float is a whole number times 2**-1074, so
# RunningWindow keeps sum(x) * 2**1074 and sum(x*x) * 2**2148 as Python integers (no rounding,
# ever); mean/std are the exact fraction rounded ONCE -- the same floats statistics.mean /
# statistics.stdev return. These tests assert EXACT equality (==), not a 1e-12 tolerance.
# ------------------------------------------------------------------------------------------------
from fractions import Fraction

from src.lib.rolling import _exact_int, _float_sqrt_of_frac


def _exact_mean(win):
    return float(sum(Fraction(x) for x in win) / len(win))


def _assert_exact_at_every_tick(vals, maxlen, every=1):
    """Push vals one by one; at every `every`-th tick the integer sums must BE the exact sums of the
    finite values in the window, and mean/std must equal the exact answer rounded once."""
    w = RunningWindow(maxlen)
    for i, v in enumerate(vals):
        w.push(i, v)
        if i % every:
            continue
        win = [x for x in vals[max(0, i - maxlen + 1): i + 1] if math.isfinite(x)]
        assert w.n_valid == len(win), i
        assert w._sum == sum(_exact_int(x) for x in win), i
        assert w._sumsq == sum(_exact_int(x) ** 2 for x in win), i
        if not win:
            assert math.isnan(w.mean) and math.isnan(w.std())
            continue
        assert w.mean == _exact_mean(win), (i, w.mean, _exact_mean(win))
        if len(win) >= 2:
            try:
                ref = statistics.stdev(win)
            except OverflowError:
                ref = float("inf")
            assert w.std() == ref, (i, w.std(), ref)
        else:
            assert math.isnan(w.std())
    return w


def test_exact_int_puts_every_float_on_one_whole_number_scale():
    for x in (0.1, -0.75, 1e-320, 5e-324, 1.7976931348623157e308, 123456.789, 0.0, -0.0, 2.0 ** -1074):
        assert Fraction(_exact_int(x), 2 ** 1074) == Fraction(x), x


@pytest.mark.parametrize("outlier", [1e4, 1e8, -1e8])
@pytest.mark.parametrize("burst", [10, 40])
def test_running_window_exact_before_during_and_after_a_burst_of_outliers(outlier, burst):
    for start in (10, 55, 100, 117):
        vals = list(np.random.default_rng(start).normal(5e-4, 0.02, 400))
        vals[start:start + burst] = [outlier] * burst
        _assert_exact_at_every_tick(vals, 60)


def test_running_window_exact_across_a_level_regime_change():
    rng = np.random.default_rng(7)
    vals = list(1e6 + rng.normal(0, 1, 90)) + list(rng.normal(1e-3, 2e-4, 300))   # prices, then returns
    _assert_exact_at_every_tick(vals, 60)


def test_running_window_exact_on_geometric_streams_across_the_whole_float_range():
    rng = np.random.default_rng(9)
    up = [2.0 ** (i * 0.1 - 1000) * (1 + 0.3 * rng.random()) for i in range(20_000)]   # 2^-1000 .. 2^1000
    _assert_exact_at_every_tick(up, 60, every=37)
    down = [2.0 ** (1000 - i * 0.11) for i in range(20_000)]                           # into subnormals, then 0
    _assert_exact_at_every_tick(down, 60, every=37)


def test_running_window_exact_with_nan_and_inf_rows_interleaved():
    vals = list(np.random.default_rng(3).normal(0, 0.02, 500))
    for i in range(0, 500, 17):
        vals[i] = float("nan")
    for i in range(5, 500, 41):
        vals[i] = float("inf") if i % 2 else float("-inf")
    w = _assert_exact_at_every_tick(vals, 60)
    assert len(w) == 60 and w.n_valid < 60                      # rows kept, non-finite not counted


def test_running_window_exact_from_the_very_first_push_on_price_levels():
    vals = list(1000.0 + np.random.default_rng(8).normal(0, 1, 59))   # fewer pushes than maxlen
    _assert_exact_at_every_tick(vals, 60)


def test_running_window_exact_over_200k_pushes_with_bounded_integer_sizes():
    rng = np.random.default_rng(2)
    vals = list(rng.normal(5e-4, 0.02, 200_000))
    for i in rng.integers(0, 200_000, 50):
        vals[int(i)] = float(rng.choice([1e8, -1e6, 1e-9, 123456.789]))
    w = _assert_exact_at_every_tick(vals, 252, every=997)
    # O(1): the integers are bounded by the float range (<= 1024 + 1074 bits per value, twice that
    # for a square, + log2(maxlen)), however long the stream has been running.
    assert abs(w._sum).bit_length() <= 1024 + 1074 + 8
    assert abs(w._sumsq).bit_length() <= 2 * (1024 + 1074) + 8


def test_running_window_std_is_correctly_rounded_even_when_a_float_variance_would_underflow():
    vals = [2.0 ** -1000 * k for k in (1.0, 1.5, 2.0, 2.5)]        # variance ~2^-2000: below any float
    w = RunningWindow(10)
    for i, v in enumerate(vals):
        w.push(i, v)
    assert w.std() == statistics.stdev(vals) > 0.0
    assert _float_sqrt_of_frac(2, 1) == math.sqrt(2.0) and _float_sqrt_of_frac(0, 7) == 0.0
    assert _float_sqrt_of_frac(10 ** 700, 1) == float("inf")


def test_running_window_values_and_eviction_still_work_with_the_exact_rows():
    w = RunningWindow(3)
    for k, v in [("a", 1.5), ("b", float("nan")), ("c", 3.25), ("d", -0.5)]:
        w.push(k, v)
    vals = w.values()                                            # "a" evicted: [nan, 3.25, -0.5]
    assert len(vals) == 3 and math.isnan(vals[0]) and vals[1:] == [3.25, -0.5]
    assert w.n_valid == 2 and w.mean == (3.25 - 0.5) / 2
