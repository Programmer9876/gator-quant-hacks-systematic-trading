"""
rolling.py -- O(1) "recency" data structures shared by the engine (batch) and the bot (streaming).

Owner decision #4 (notes/ENGINE_SPEC.md "OWNER DECISIONS", verbatim: "use a linked list +
dictionary/hashset for sorting and access O(1) for recency stuff") asks for rolling-window
statistics (beta, sigma, ADV, and anything similar the bot needs later) to be O(1) per query
instead of re-slicing and re-summing a pandas Series from scratch every time. Two different
situations need two different structures:

  (a) BATCH backtests already have the whole price history sitting in memory before any query
      happens, and only ever ask "give me the window ending strictly before date d" -- the data
      itself never changes. For that we build the summary ONCE per series: a plain Python dict
      maps each date straight to its row number (a hash map -- O(1) average lookup, no scanning),
      and running ("prefix") sums let us turn "sum of a window of rows" into a fixed handful of
      additions instead of re-adding every row in the window. See `_RollingPrefix` (one series,
      e.g. sigma/ADV) and `_RollingCov` (two aligned series, for an OLS beta's sums). This is the
      "prefix sums + a dict date->index" half of decision #4.

  (b) STREAMING use (the live/paper trading bot, built on top of this module later) sees ONE new
      observation at a time and must keep a rolling mean/std over the most recent N of them,
      updating in O(1) per tick -- it can't rebuild a prefix-sum array from scratch on every new
      bar. `collections.OrderedDict` is exactly a hash map (O(1) get/set by key) that ALSO keeps
      its keys in insertion order using an internal doubly linked list, so popping the OLDEST
      entry (`popitem(last=False)`) to evict it from the window is O(1) too -- no scanning the
      window to find what's oldest. That hash-map + linked-list combination is the "linked list +
      dictionary/hashset ... O(1) for recency" the owner asked for; see `RunningWindow`.

Three rules shared by all the structures, all about floating-point ROUNDING (a double keeps about
16 significant digits; every addition rounds the result to that):

  * A value that is not a finite number (NaN, +inf, -inf) is treated as MISSING: it is kept as a
    row (so "the last 60 rows" still means the last 60 rows), but it never enters a running sum and
    is not counted. Adding a NaN to a running sum would poison it forever (`sum - nan` is still
    nan after the value is evicted), and `inf - inf` is nan too, so the window could never recover.
    The first value of any pct_change() return series IS NaN, so this is the normal case, not an
    edge case.  (Round-4 fix.)
  * Very short windows (at most `_DIRECT_MAX_ROWS` rows) are summed directly from the stored
    values. Summing at most 16 numbers is a fixed, tiny amount of work, so every query is still
    O(1), and it is the most accurate thing possible for a window that small.  (Round-4 fix.)
  * No number from OUTSIDE the window may ever enter the arithmetic.  (Round-5 fix for the batch
    side; round-6 fix for the streaming side.)  The old code kept ONE running sum over the whole
    history (batch) or the whole stream (streaming) and got a window's sum as "big total minus big
    total". The problem: once a large value (a bad tick of 1e4, or just a long history) has been
    added to the total, every later addition is rounded to the size of that total, so the small
    values pushed afterwards lose their low digits -- and subtracting the big value back out does
    NOT give those digits back. A single 1e8 tick made the streaming std wrong by 35% for the rest
    of the stream, silently. Now:
      - batch (`_ChunkSums`): the history is cut into 16-row chunks with sums kept per chunk, so a
        window's sum is built only from pieces that lie inside the window -- a value outside the
        window is never added and never subtracted;
      - streaming (`RunningWindow`): the running sums are EXACT. Every float is turned into a whole
        number (see "The exact-arithmetic trick" below `RunningWindow`'s imports), and Python's
        unlimited-size integers add and subtract whole numbers with no rounding at all. Push adds
        a value's whole number, evict subtracts the very same whole number, so the sums are always
        precisely the sums of the values in the window -- no drift, no anchor, no periodic re-sum.
        The only rounding is the single step that turns the exact mean / variance / std into a
        float, and that step is correctly rounded (the same floats `statistics.mean` /
        `statistics.variance` / `statistics.stdev` return). The round-5 design (sums measured from an anchor K near the
        window mean, recomputed every `maxlen` pushes) was still silently wrong after a BURST of
        outliers or a level regime left the window (the anchor stayed far from the new values), on
        the first `maxlen` pushes of a price-level stream (K was 0 until the first re-sum), and it
        could re-sum on nearly every push on a geometric stream; the exact design has none of
        those cases because it has no approximation to go wrong.
    Both are tested against a plain from-scratch recomputation (tests/test_lib_rolling.py and
    tests/test_engine_owner_rules.py): the batch side to 1e-12, the streaming side to EXACT
    equality with `fractions.Fraction` arithmetic, including after bursts of outliers, level
    regimes and 200k-push streams.
"""
from __future__ import annotations

import math
import sys
from collections import OrderedDict

import numpy as np
import pandas as pd

# Windows with at most this many ROWS are summed directly from the stored values (second rule in
# the module docstring). It is ALSO the chunk size of `_ChunkSums` (third rule): a window LONGER
# than this can never sit inside a single chunk, which is what lets `_ChunkSums.range_sum` assume
# that the window's first and last rows are in different chunks.
_DIRECT_MAX_ROWS = 16

# "Sum of squares minus n * mean^2" loses its digits when a window's values are nearly the same number (60 times 0.001
# gave a std of 1e-11 and a beta of 1.5 instead of 0 and NaN). Below this share of the mean square the few rows of the
# window are added up directly instead. Returns and dollar volumes are never near it.
_FLAT = 1e-6


class _ChunkSums:
    """
    Sum of any row range lo..pos-1 of ONE float array, computed only from numbers INSIDE that
    range (third rule in the module docstring). Built once, O(n); each query is a fixed handful of
    additions whose count depends on the window length, never on the length of the whole array.

    Picture the array laid out as a table with `_DIRECT_MAX_ROWS` (16) columns: each table row is
    one "chunk" of 16 consecutive array rows (the last chunk may be shorter). We keep three things:
      _pre[i]  = sum of the rows from the START of i's chunk up to, but not including, row i
      _suf[i]  = sum of the rows from row i to the END of i's chunk
      _tot[c]  = sum of the whole chunk c
    The sum of rows lo..pos-1 (with lo and pos-1 in different chunks) is then
      _suf[lo]  +  (the whole chunks strictly between)  +  _pre[pos]
    i.e. "the tail of the first chunk + the chunks in the middle + the head of the last chunk".
    A 252-row window touches at most 15 middle chunks, a 60-row window at most 3.
    """

    def __init__(self, values: np.ndarray):
        v = np.asarray(values, dtype=float)   # non-finite values must already be zeroed by the caller
        n = len(v)
        width = _DIRECT_MAX_ROWS
        n_chunks = (n + width - 1) // width             # ceil(n / width)
        grid = np.zeros((n_chunks, width))
        grid.flat[:n] = v                                # table row c = chunk c (zero padding at the end)
        # Running sum from the LEFT inside each chunk. cumsum along a table row gives "sum of the
        # chunk's first j+1 rows"; shifted one place right that is "sum of the rows before i"...
        pre = np.zeros(n + 1)
        pre[1:] = np.cumsum(grid, axis=1).ravel()[:n]
        pre[width::width] = 0.0                          # ...restarting from 0 at every chunk boundary
        self._pre = pre
        # Running sum from the RIGHT inside each chunk: flip each table row, cumsum, flip back.
        self._suf = np.cumsum(grid[:, ::-1], axis=1)[:, ::-1].ravel()[:n]
        # Whole-chunk totals as a plain Python list (slicing a few entries out of it is cheap).
        self._tot = grid.sum(axis=1).tolist()

    def range_sum(self, lo: int, pos: int) -> float:
        """Sum of rows lo..pos-1. Requires pos - lo > _DIRECT_MAX_ROWS (callers add up shorter
        windows directly), so lo and pos-1 are guaranteed to sit in different chunks."""
        width = _DIRECT_MAX_ROWS
        c_lo, c_pos = lo // width, pos // width          # chunk holding row lo; chunk holding row pos
        parts = [self._suf[lo]] + self._tot[c_lo + 1:c_pos] + [self._pre[pos]]
        return math.fsum(parts)                          # fsum adds a short list without losing digits


class _RollingPrefix:
    """
    O(1)-per-query mean/std/count over "the last `lookback` ROWS (by position, not by how many are
    non-NaN) with date strictly before d", for ONE series (e.g. one symbol's daily returns, or its
    dollar volume) indexed by date. Matches the old "pandas .tail(lookback)" window exactly,
    including pandas' own behavior of skipping NaN rows WITHIN that row-window rather than
    stretching the window to find `lookback` non-NaN values.

    Built once (O(n)) per series and then reused for every query -- see PriceStore's small caches
    (`_prefix_cache`, `_cov_cache` below) so a given symbol's prefix arrays are computed only once
    no matter how many trades end up querying it.

    Meant for return- or volume-scale series (sigma of daily returns, ADV in dollars): the std uses
    the usual "sum of squares minus n*mean^2" formula, which is accurate when the mean is not
    enormously larger than the spread. A stream of raw price LEVELS belongs in `RunningWindow`
    (whose sums are exact) rather than here.
    """

    def __init__(self, dates: pd.DatetimeIndex, values: np.ndarray):
        self._dates = dates  # sorted ascending (the caller guarantees this: PriceStore sorts by date)
        # Hash map: date -> row number. O(1) average lookup for the common case where the query
        # date `d` is itself one of our rows (true for every real engine query: d0 is always a
        # trading session that's IN this symbol's own daily table).
        self._pos_by_date = {d: i for i, d in enumerate(dates)}
        values = np.asarray(values, dtype=float)
        valid = np.isfinite(values)          # NaN / +-inf count as missing (module docstring)
        v = np.where(valid, values, 0.0)
        self._values = v                     # kept for the short-window direct path in window()
        self._valid = valid
        # Row COUNTS are whole numbers, which doubles add exactly, so a plain running count is
        # fine: count of a window = cum_n[pos] - cum_n[lo], one subtraction.
        self._cum_n = np.concatenate(([0.0], np.cumsum(valid.astype(float))))
        # The value sums use the chunked structure (third rule in the module docstring).
        self._sum = _ChunkSums(v)
        self._sumsq = _ChunkSums(v * v)

    def _position_before(self, d: pd.Timestamp) -> int:
        """Row count with date < d. O(1) if d is one of our own dates (the normal case); otherwise
        one bisect call (O(log n)) -- still far cheaper than rescanning/re-summing the series,
        which is the expensive part the prefix sums above exist to avoid."""
        i = self._pos_by_date.get(d)
        if i is not None:
            return i
        return int(self._dates.searchsorted(d, side="left"))

    def window(self, d: pd.Timestamp, lookback: int) -> tuple:
        """(mean, std(ddof=1), n_used) over the last `lookback` rows strictly before d."""
        pos = self._position_before(d)
        lo = max(0, pos - lookback)
        if pos - lo <= _DIRECT_MAX_ROWS:
            # Short window: add up the few rows directly (exact to rounding; see module docstring).
            return _mean_std_direct(self._values[lo:pos][self._valid[lo:pos]])
        n = self._cum_n[pos] - self._cum_n[lo]
        if n <= 0:
            return float("nan"), float("nan"), 0
        s = self._sum.range_sum(lo, pos)
        mean = s / n
        if n < 2:
            return mean, float("nan"), int(n)
        sq = self._sumsq.range_sum(lo, pos)
        var = (sq - n * mean * mean) / (n - 1)
        if var <= _FLAT * mean * mean:
            return _mean_std_direct(self._values[lo:pos][self._valid[lo:pos]])
        return mean, math.sqrt(var), int(n)


def _mean_std_direct(vals: np.ndarray) -> tuple:
    """(mean, std(ddof=1), n) of a SHORT array of finite values, computed the plain two-pass way
    (mean first, then squared deviations from it) -- the straightforward recomputation itself."""
    n = len(vals)
    if n == 0:
        return float("nan"), float("nan"), 0
    mean = float(vals.sum()) / n
    if n < 2:
        return mean, float("nan"), n
    var = float(((vals - mean) ** 2).sum()) / (n - 1)
    return mean, math.sqrt(var), n


def _beta_direct(y: np.ndarray, x: np.ndarray) -> float:
    """Slope of y on x over a few rows, the plain two-pass way; NaN if x is the same number in all of them."""
    if x.max() == x.min():
        return float("nan")
    dx = x - float(x.sum()) / len(x)
    var = float((dx ** 2).sum())
    return float((dx * (y - float(y.sum()) / len(y))).sum() / var) if var else float("nan")


class _RollingCov:
    """
    O(1)-per-query OLS beta (slope of y on x) over "the last `lookback` ROWS where BOTH y and x
    are non-NaN, strictly before d" -- i.e. the same `pd.concat([y, x]).dropna()` alignment the
    original beta() used, just pre-computed once instead of re-aligning/re-slicing on every call.
    """

    def __init__(self, y: pd.Series, x: pd.Series):
        # sort=True is explicit (not just relying on the current pandas default) so the union index
        # stays sorted even if y/x's date sets differ -- self._dates below must be sorted for
        # searchsorted/_position_before to work, and a future pandas version is dropping the
        # default-sort-on-concat behavior we'd otherwise be silently depending on.
        aligned = pd.concat([y, x], axis=1, keys=["y", "x"], sort=True).astype(float)
        # Keep only rows where BOTH sides are finite numbers (NaN / +-inf count as missing, see the
        # module docstring) -- the same "dropna" alignment as before, just also dropping infinities.
        aligned = aligned.loc[np.isfinite(aligned["y"]) & np.isfinite(aligned["x"])]
        self._dates = aligned.index  # already sorted (y, x are sorted-by-date PriceStore series)
        self._pos_by_date = {d: i for i, d in enumerate(self._dates)}  # hash map, see module docstring
        yv = aligned["y"].to_numpy()
        xv = aligned["x"].to_numpy()
        self._y, self._x = yv, xv            # kept for the short-window direct path in beta()
        # The four OLS sums, each as a chunked structure (third rule in the module docstring).
        self._sum_y = _ChunkSums(yv)
        self._sum_x = _ChunkSums(xv)
        self._sum_xy = _ChunkSums(xv * yv)
        self._sum_xx = _ChunkSums(xv * xv)

    def _position_before(self, d: pd.Timestamp) -> int:
        i = self._pos_by_date.get(d)
        if i is not None:
            return i
        return int(self._dates.searchsorted(d, side="left"))

    def beta(self, d: pd.Timestamp, lookback: int) -> float:
        pos = self._position_before(d)
        lo = max(0, pos - lookback)
        n = pos - lo
        if n < 2:
            return float("nan")
        if n <= _DIRECT_MAX_ROWS:
            # Short window: plain two-pass OLS slope on the few rows themselves (module docstring).
            return _beta_direct(self._y[lo:pos], self._x[lo:pos])
        sy = self._sum_y.range_sum(lo, pos)
        sx = self._sum_x.range_sum(lo, pos)
        sxy = self._sum_xy.range_sum(lo, pos)
        sxx = self._sum_xx.range_sum(lo, pos)
        my, mx = sy / n, sx / n
        cov = (sxy - n * mx * my) / (n - 1)
        var = (sxx - n * mx * mx) / (n - 1)
        if var <= _FLAT * mx * mx:
            return _beta_direct(self._y[lo:pos], self._x[lo:pos])
        return float(cov / var)


# ---------------------------------------------------------------------------------------------
# The exact-arithmetic trick behind RunningWindow (round-6 design), in plain words.
#
# A Python float is a binary fraction: a whole number times a power of two. 0.75 is 3 x 2**-2,
# 0.1 is really 3602879701896397 x 2**-55 (which is why 0.1 + 0.2 != 0.3 in floating point), and
# the smallest power of two any float can carry is 2**-1074. So multiplying ANY finite float by
# 2**1074 gives a whole number, with nothing rounded away. `float.as_integer_ratio()` hands us
# that whole number almost directly: it returns the value as a fraction numerator / 2**k in lowest
# terms, and shifting the numerator left by (1074 - k) bits puts every value on the same 2**1074
# scale. (Think of it as moving the binary point 1074 places to the right, so every value becomes
# an integer measured in units of 2**-1074.)
#
# Python integers have no size limit and never round, so once every value is a whole number the
# running sums are EXACT: push adds the value's whole number, evict subtracts the very same whole
# number, and the sum is always precisely the sum of the values currently in the window -- after a
# million pushes, after a 1e8 bad tick has come and gone, after a jump from 1e6-sized prices to
# 1e-3-sized returns. There is nothing to re-anchor and nothing to re-sum, because nothing is ever
# approximated. The one and only rounding happens when the mean or std is asked for: ONE integer
# division (Python's int / int is correctly rounded), so the result is the float nearest to the
# exact answer -- the very same float `statistics.mean` / `statistics.variance` return, since they
# also compute the exact fraction first and round once.
#
# Cost: a value's whole number has at most ~2100 bits (the float range is bounded: the largest
# float is below 2**1024, times the 2**1074 scale), its square at most ~4200, and a sum of n of
# them needs only log2(n) more bits. Adding or subtracting integers of that size is a fixed, tiny
# amount of work (well under a microsecond), so push / evict / mean / std are each O(1), and the
# per-tick cost does not depend on how long the stream has been running.
# ---------------------------------------------------------------------------------------------
_SCALE_BITS = 1074   # 2**-1074 is the smallest step a float can represent, so x * 2**1074 is always a whole number


def _exact_int(x: float) -> int:
    """The whole number x * 2**1074, computed exactly. `x` must be a finite float."""
    num, den = x.as_integer_ratio()                    # x == num / den, den is a power of two 2**k, k <= 1074
    return num << (_SCALE_BITS - (den.bit_length() - 1))   # num * 2**(1074 - k), still exact


# Square root of an exact fraction, correctly rounded to a float -- the same method CPython's own
# `statistics.stdev` uses (bpo-45876, since Python 3.11; `_sqrt_bit_width` / `_float_sqrt_of_frac`
# in Lib/statistics.py), so `RunningWindow.std()` returns exactly the float `statistics.stdev`
# would. In plain words: we take the square root while everything is still a whole number
# (`math.isqrt`, exact), on a number scaled up to 109 bits -- so the root itself has ~55 bits, the
# 53 a float holds plus two guard bits -- and make the last bit "sticky" (if the root was not
# exact, force the lowest bit to 1). That sticky bit is what guarantees the final whole-number
# division into a float rounds the right way instead of rounding twice. Going through a float
# variance first would instead lose the answer entirely when the variance is below the float range
# (values ~1e-160 and smaller: variance underflows to 0.0, sqrt(0.0) = 0.0, but the true std is
# ~1e-160).
_SQRT_BITS = sys.float_info.mant_dig * 2 + 3       # 109: bits under the integer root (root ~55 bits)


def _isqrt_rto(n: int, m: int) -> int:
    """Integer square root of n/m, rounded "to odd" (the sticky-bit trick explained above)."""
    a = math.isqrt(n // m)
    return a | (a * a * m != n)


def _float_sqrt_of_frac(n: int, m: int) -> float:
    """sqrt(n/m) for integers n >= 0, m > 0 as a correctly rounded float; inf beyond the float range."""
    q = (n.bit_length() - m.bit_length() - _SQRT_BITS) // 2
    if q >= 0:
        num, den = _isqrt_rto(n, m << 2 * q) << q, 1
    else:
        num, den = _isqrt_rto(n << -2 * q, m), 1 << -q
    try:
        return num / den                               # int / int: correctly rounded
    except OverflowError:
        return float("inf")


class RunningWindow:
    """
    Streaming O(1) append/evict mean+std over the most recent `maxlen` pushes -- for the live/paper
    bot (src/bot/*), which sees one new observation per tick and cannot afford to recompute a
    window from scratch every time. See the module docstring for why OrderedDict gives O(1) here:
    it is a hash map (hence O(1) get/set-by-key) that also remembers insertion order via an
    internal doubly linked list (hence O(1) "pop the oldest item").

    Usage: w = RunningWindow(60); w.push(date, daily_return); w.mean; w.std().

    A NaN or +-inf value (e.g. the first pct_change() return of a series) is accepted and kept as
    a row of the window, but it is NOT added to the running sums and NOT counted: `mean`/`std` are
    over the window's finite values only (`n_valid` of them), exactly like `_RollingPrefix`. Once
    such a row is evicted the window is back to normal -- see the module docstring for why
    adding it to the sums would instead poison them for good.

    How the running sums stay exact (round-6 design; see "The exact-arithmetic trick" just above
    this class): each stored row holds the value AND its whole-number form `x = value * 2**1074`
    (plus `x*x`), and the two running sums are plain Python integers:
        _sum   = sum of x    over the finite values in the window  (= sum(value)   * 2**1074)
        _sumsq = sum of x*x  over the finite values in the window  (= sum(value^2) * 2**2148)
    Push adds a row's integers, evict subtracts the SAME integers, so both sums are exact at every
    tick. `mean` and `std` turn them back into a float with a single correctly rounded division:
        mean     = _sum / (n * 2**1074)
        variance = (n * _sumsq - _sum**2) / (n * (n - ddof) * 2**2148)
    (`n * _sumsq - _sum**2` is n times the exact sum of squared deviations from the window's own
    mean, so it is never negative -- the classic "sum of squares minus n*mean^2" cancellation that
    the float version suffers from simply does not exist in exact arithmetic). `std` takes the
    square root of that exact fraction while it is still whole numbers (`_float_sqrt_of_frac`
    above), so it too is the correctly rounded float: `mean`, the variance and `std` are exactly
    the floats `statistics.mean` / `statistics.variance` / `statistics.stdev` return for the same
    window.
    """

    def __init__(self, maxlen: int):
        if maxlen < 1:
            raise ValueError("RunningWindow: maxlen must be >= 1")
        self.maxlen = int(maxlen)
        # key -> (value, x, x*x): the float as pushed, and its exact whole-number form (None for a
        # NaN/inf row, which is stored but never summed). Oldest-first insertion order.
        self._data: "OrderedDict[object, tuple]" = OrderedDict()
        self._n_valid = 0        # how many of the stored values are finite (only those are summed)
        self._sum = 0            # EXACT integer: sum(value) * 2**1074 over the finite values in the window
        self._sumsq = 0          # EXACT integer: sum(value**2) * 2**2148 over the same values

    def push(self, key, value: float) -> None:
        """Add one new (key, value) -- e.g. (session_date, daily_return). O(1): add the value's
        exact integers to the running sums, insert the key (hash map), and -- only once the window
        is over-full -- evict the single oldest key (the linked-list part of OrderedDict:
        popitem(last=False) is O(1), no need to search for which key is oldest) and subtract ITS
        exact integers back out."""
        if key in self._data:
            raise KeyError(f"RunningWindow.push: key {key!r} was already pushed (keys must be unique)")
        value = float(value)
        if math.isfinite(value):
            x = _exact_int(value)
            xx = x * x
            self._n_valid += 1
            self._sum += x
            self._sumsq += xx
        else:
            x = xx = None                   # a NaN/inf row is stored but never summed or counted
        self._data[key] = (value, x, xx)
        if len(self._data) > self.maxlen:
            _, (_evicted, ex, exx) = self._data.popitem(last=False)   # O(1): drop the OLDEST entry
            if ex is not None:
                self._n_valid -= 1
                self._sum -= ex             # the very same integer that was added when it was pushed
                self._sumsq -= exx

    def __len__(self) -> int:
        return len(self._data)

    @property
    def n_valid(self) -> int:
        """Number of finite values currently in the window (the ones mean/std are computed over)."""
        return self._n_valid

    @property
    def mean(self) -> float:
        n = self._n_valid
        if not n:
            return float("nan")
        # Exact fraction sum(value) / n, rounded ONCE: int / int is correctly rounded in Python.
        return self._sum / (n << _SCALE_BITS)

    def std(self, ddof: int = 1) -> float:
        n = self._n_valid
        if n - ddof <= 0:
            return float("nan")
        # n * sum(x^2) - (sum x)^2  ==  n * sum((x - mean)^2), computed exactly (never negative), on
        # the 2**2148 scale; divided by n*(n-ddof)*2**2148 it is the sample variance, as an exact
        # fraction num/den. Its square root is taken exactly and rounded once (see
        # _float_sqrt_of_frac above): the same float statistics.stdev gives.
        num = n * self._sumsq - self._sum * self._sum
        den = (n * (n - ddof)) << (2 * _SCALE_BITS)
        return _float_sqrt_of_frac(num, den)

    def values(self) -> list:
        """The window's current values, oldest first (mainly for tests/debugging)."""
        return [v for v, _x, _xx in self._data.values()]
