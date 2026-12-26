"""
signals.py — small, generic helpers for turning a monthly series into a trading signal.

All functions are plain pandas, no look-ahead by construction (expanding_z only ever
looks at history strictly before the current row unless past_only=False is asked for).
"""
import re

import numpy as np
import pandas as pd

# OWNER DECISION #3 (notes/ENGINE_SPEC.md "OWNER DECISIONS"): "months must be in order". A monthly
# series' index IS its timeline -- "history strictly before t" only means "earlier rows" if the
# rows are already in chronological order. Earlier versions of this file silently re-sorted the
# index to cover for a caller handing in an unsorted series (e.g. built from a dict or a merge);
# the owner's decision is the opposite: fail loudly instead, so a caller bug is caught immediately
# rather than quietly computing a wrong (and possibly look-ahead-leaking) answer.
# Strict "YYYY-MM", zero-padded, ASCII digits only. Used with .fullmatch() (round-4 fix): with
# re.match + '$', "2019-10\n" also passed ('$' matches just before a trailing newline), letting a
# duplicate month through; and \d also matched non-ASCII digits (e.g. fullwidth "2018-01"), which
# sort AFTER every ASCII label and so slipped past the "sorted" check. [0-9] + fullmatch close both.
_MONTH_RE = re.compile(r"[0-9]{4}-(0[1-9]|1[0-2])")


def _month_add(label: str, n: int) -> str:
    """"YYYY-MM" -> the label n months later (n may be negative), zero-padded."""
    y, m = int(label[:4]), int(label[5:7])
    total = (y * 12 + (m - 1)) + n
    return f"{total // 12:04d}-{total % 12 + 1:02d}"


def _validate_monthly_index(s: pd.Series, fn_name: str, require_consecutive: bool = False) -> None:
    """
    Raise ValueError (never silently fix it up) unless s's index is ALL:
      1. parseable "YYYY-MM" strings (zero-padded, e.g. "2024-03", never "2024-3" or a Timestamp),
      2. strictly increasing (no duplicate months),
    in that exact row order. Because "YYYY-MM" strings sort lexicographically in the same order as
    chronological order, checking `idx == sorted(idx)` after the format check above IS the
    chronological-order check -- no date parsing needed.

    `require_consecutive=True` additionally checks there is no missing month anywhere in the index
    (OWNER DECISION #3, notes/ENGINE_SPEC.md "OWNER DECISIONS", owner verbatim: "check for months in
    order" -- being "in order" means no gap either, per the spec's own "Complete-month gaps are
    allowed only if explicitly reindexed by the caller"). `yoy` needs this: it finds t-12 by
    COUNTING 12 rows back (`s.shift(12)`), not by computing "12 months before t" -- a missing month
    quietly shifts every later lookup by one month too few, e.g. with 2019-07 absent, 2020-08 would
    silently be compared to 2019-08 (11 months back) as if nothing were missing, with no error. A
    caller that wants a gap on purpose reindexes first (inserting a NaN row for the missing month,
    which keeps the index consecutive and relies on the normal NaN handling instead of this check).
    """
    idx = list(s.index)
    bad = [m for m in idx if not isinstance(m, str) or not _MONTH_RE.fullmatch(m)]
    if bad:
        raise ValueError(
            f"{fn_name}: index must be 'YYYY-MM' strings (zero-padded); unparseable value(s): {bad[:5]!r}"
        )
    if len(set(idx)) != len(idx):
        seen, dupes = set(), []
        for m in idx:
            if m in seen and m not in dupes:
                dupes.append(m)
            seen.add(m)
        raise ValueError(f"{fn_name}: index has duplicate month(s): {dupes[:5]!r}")
    if idx != sorted(idx):
        raise ValueError(
            f"{fn_name}: index must be sorted, strictly increasing 'YYYY-MM' months (fail loudly "
            f"instead of silently re-sorting -- 'strictly before t' only means 'earlier rows' if "
            f"the rows are already in time order); got out-of-order months."
        )
    if require_consecutive:
        # Simple string-arithmetic gap check (no date library needed): the month right after
        # idx[i] must be exactly idx[i+1].
        gaps = [(idx[i], idx[i + 1]) for i in range(len(idx) - 1) if _month_add(idx[i], 1) != idx[i + 1]]
        if gaps:
            raise ValueError(
                f"{fn_name}: index has a missing month between {gaps[0][0]!r} and {gaps[0][1]!r} "
                f"(gaps are allowed only if the caller explicitly reindexes first, inserting a NaN "
                f"row for the missing month)."
            )


def yoy(s: pd.Series) -> pd.Series:
    """
    12-month percent change of a monthly series indexed by complete, sorted "YYYY-MM" strings.
    s/s.shift(12) - 1.  Raises ValueError if the index isn't sorted/unique/well-formed, OR has a
    missing month (see _validate_monthly_index / owner decision #3) -- never silently re-sorts and
    never silently computes a 12-row lag that is secretly a 13-month (or more) change. A caller that
    wants a gap reindexes first (NaN row for the missing month).
    """
    _validate_monthly_index(s, "yoy", require_consecutive=True)
    return s / s.shift(12) - 1


def expanding_z(
    s: pd.Series,
    min_periods: int = 12,
    exclude: pd.Series | None = None,
    past_only: bool = True,
) -> pd.Series:
    """
    Expanding z-score: z_t = (x_t - mean(hist)) / std(hist, ddof=1).

    hist = values strictly before t (past_only=True; or up to and including t if
    past_only=False), restricted to rows where `exclude` is 0/False (e.g. exclude=
    covid_flag so COVID months never enter the running mean/std -- the COVID row's
    own z_t is still computed, just using a history that skips other COVID rows).

    NaN until hist has >= min_periods non-NaN values, and as long as they are all the same (no spread to measure
    against; the tolerance is the one of metrics._std_is_zero, 1e-12 of the size of the values).

    Raises ValueError if s's index isn't a sorted, strictly-increasing run of unique "YYYY-MM"
    strings (see _validate_monthly_index / owner decision #3): "strictly before t" is a statement
    about TIME, which only means "earlier rows" when the rows are already in time order -- this
    function never silently re-sorts an out-of-order caller input.

    Also raises ValueError unless `exclude` is itself indexed by valid "YYYY-MM" month labels
    (round-4 fix). A flag series on some other index -- month-end dates, "YYYY-MM-DD" strings, or a
    plain 0..n RangeIndex taken straight off a DataFrame column -- used to reindex to all-NaN, which
    fillna(0) then read as "exclude nothing": COVID months would silently enter every later
    mean/std. `exclude` MAY cover only some of s's months (e.g. a flag series that starts later): a
    month of s that is absent from it, or whose flag is NaN, counts as "not excluded", as before.
    """
    _validate_monthly_index(s, "expanding_z")
    s = s.astype(float)
    if exclude is None:
        allowed = pd.Series(True, index=s.index)
    else:
        # exclude's labels must be real months too (same check as s), or it can't line up with s
        # at all -- the reindex below would then silently drop every flag.
        _validate_monthly_index(exclude, "expanding_z(exclude)")
        allowed = exclude.reindex(s.index).fillna(0).astype(float) == 0

    # Usable-for-history values: NaN wherever excluded or the series itself is NaN.
    usable = s.where(allowed & s.notna())

    present = usable.notna().astype(float)
    cum_n = present.cumsum()
    cum_sum = usable.fillna(0.0).cumsum()
    cum_sumsq = (usable.fillna(0.0) ** 2).cumsum()

    if past_only:
        hist_n = cum_n.shift(1).fillna(0.0)
        hist_sum = cum_sum.shift(1).fillna(0.0)
        hist_sumsq = cum_sumsq.shift(1).fillna(0.0)
    else:
        hist_n, hist_sum, hist_sumsq = cum_n, cum_sum, cum_sumsq

    mean = hist_sum / hist_n
    var = (hist_sumsq - hist_n * mean**2) / (hist_n - 1)
    std = np.sqrt(var)

    z = (s - mean) / std
    z = z.where((hist_n >= min_periods) & (hist_n > 1))
    # Without this, rounding in the running sums decides whether a history of one repeated value has a std of 0, 1e-17 or NaN.
    top, bottom = usable.cummax().ffill(), usable.cummin().ffill()
    if past_only:
        top, bottom = top.shift(1), bottom.shift(1)
    same = top - bottom <= 1e-12 * np.maximum(top.abs(), bottom.abs())
    return z.mask(same)


def size_from_z(z, cap: float = 2.0):
    """Position size from a z-score (scalar or Series): clip(z, -cap, cap); NaN -> 0."""
    if isinstance(z, pd.Series):
        return z.clip(lower=-cap, upper=cap).fillna(0.0)
    if pd.isna(z):
        return 0.0
    return float(np.clip(z, -cap, cap))


def threshold_position(z, k: float = 1.0, contrarian: bool = True):
    """
    Sleeve C threshold rule (scalar or Series).
    contrarian=True (mean-reversion, the HANDOFF default): z < -k -> +1 (long), z > +k -> -1 (short), else 0.
    contrarian=False (momentum, robustness): signs flipped.
    NaN -> 0.
    """
    long_val, short_val = (1.0, -1.0) if contrarian else (-1.0, 1.0)

    if isinstance(z, pd.Series):
        pos = pd.Series(0.0, index=z.index)
        pos = pos.mask(z < -k, long_val)
        pos = pos.mask(z > k, short_val)
        return pos.mask(z.isna(), 0.0)

    if pd.isna(z):
        return 0.0
    if z < -k:
        return long_val
    if z > k:
        return short_val
    return 0.0
