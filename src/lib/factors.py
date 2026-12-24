"""
factors.py -- point-in-time reader for data/factors_monthly.csv.

This is the ONLY sanctioned way for the Step 5 correlation sweep / Step 7 model to read the
factor library. data/factors_monthly.csv stores, for every factor column `<f>`, a companion
`<f>__public` column: the calendar date on which that month's value actually became public
(an observed source date) or was assumed public under a documented rule (see
data/factor_catalog.csv, column `public_date_kind`). `as_of()` enforces NO LOOK-AHEAD by
only ever returning values whose `__public` date is <= the decision timestamp given to it.

Usage:
    from src.lib.factors import as_of
    known = as_of("2024-03-15 09:30")   # pd.Series of factor -> latest publicly-known value

TIMING (D3, FX-E4): a `__public` DATE has no time of day, so it counts as public from 17:00 ET on
that date. A decision at 09:30 on the release day therefore does NOT see it (look-ahead audit
LA-factor_library-8). `as_of(t, d3=True)` applies that rule exactly: a value is known when
`__public` + 17:00 <= t, which for a date-only `t` (midnight) means a STRICT `<`. The default
`d3=None` means "True when `t` carries a time of day, legacy inclusive `<=` when `t` is a bare
date" -- the bot passes a bare date that it has already reduced to the last fully-public day
(`strategy._factor_decision_ts`), and its meaning must not change. New callers that pass the
session-open entry time or a bare entry date should pass `d3=True`.

`public_date_for(col, md)` is the ONE place that says when an aviation model_data.csv column
becomes public (OPSNET, TFMSC, or the later of the two for mixed columns).
"""
import warnings
from pathlib import Path

import pandas as pd

_FACTORS_CSV = Path(__file__).resolve().parents[2] / "data" / "factors_monthly.csv"
_cache = None  # module-level cache of the parsed factors_monthly.csv (reloaded if file changes)
_cache_mtime = None


def _load() -> pd.DataFrame:
    """Load (and cache) data/factors_monthly.csv, re-reading if the file has changed on disk."""
    global _cache, _cache_mtime
    mtime = _FACTORS_CSV.stat().st_mtime
    if _cache is None or mtime != _cache_mtime:
        df = pd.read_csv(_FACTORS_CSV)
        df["month"] = pd.to_datetime(df["month"])
        for c in df.columns:
            if c.endswith("__public"):
                df[c] = pd.to_datetime(df[c])
        _cache = df.sort_values("month").reset_index(drop=True)
        _cache_mtime = mtime
    return _cache


_D3_RELEASE_HOUR = 17   # a date-only release is public from 17:00 ET (D3)


OLD_DAYS = 270          # longer than the gap between two releases of any quarterly series: the series has stopped


def as_of(month_decision_date, d3=None, max_age_days=None) -> pd.Series:
    """
    Point-in-time factor lookup: no look-ahead, ever.

    For every factor column `f` in data/factors_monthly.csv, finds the most recent month whose
    `f__public` date is <= `month_decision_date` and returns that month's value for `f`. Each
    factor is evaluated independently, because different factors publish on different lags
    (e.g. a stock return is public same-day, LVCVA visitor volume ~2 months later) -- so the
    returned Series can (and routinely will) mix values from several different source months.

    Parameters
    ----------
    month_decision_date : str | datetime-like
        The timestamp a decision is being made at (e.g. opsnet_public(t) for Sleeve A timing).
    d3 : bool | None
        True: known when `__public` + 17:00 <= decision (strict `<` for a bare date).
        False: legacy `__public <= decision`. None (default): True if the decision has a time of
        day, False if it is a bare date. See the module docstring "TIMING".
    max_age_days : int | None
        Leave out values released more than this many days before the decision (src/step7_features.py uses 120, quarterly
        series 270). None (default): no limit, but values older than OLD_DAYS are named in a warning.

    Returns
    -------
    pd.Series indexed by factor name -> last publicly-known value as of that timestamp.
    Factors with no value yet published by that date are simply absent (not NaN-filled), so
    callers can tell "unknown" apart from "known to be missing". `.attrs["public"]` = {factor: its release date}.
    """
    decision = pd.Timestamp(month_decision_date)
    if d3 is None:
        d3 = decision != decision.normalize()          # has a time of day
    # D3: the release is public from 17:00 on its date, so compare against the decision minus 17h.
    limit = decision - pd.Timedelta(hours=_D3_RELEASE_HOUR) if d3 else decision
    df = _load()
    factor_cols = [c for c in df.columns if c != "month" and not c.endswith("__public")]

    out, public = {}, {}
    for f in factor_cols:
        pub_col = f + "__public"
        if pub_col not in df.columns:
            continue  # malformed catalog entry -- skip rather than guess a public date
        eligible = df[df[pub_col].notna() & (df[pub_col] <= limit) & df[f].notna()]
        if len(eligible):
            row = eligible.iloc[-1]        # latest eligible month wins (most recent known value)
            if max_age_days is None or (decision - row[pub_col]).days <= max_age_days:
                out[f], public[f] = row[f], row[pub_col]
    stopped = sorted(f for f, d in public.items() if (decision - d).days > OLD_DAYS)
    if stopped and max_age_days is None:
        warnings.warn(f"factors.as_of({decision}): released more than {OLD_DAYS} days before: {', '.join(stopped)} (max_age_days "
                      "leaves such values out)", stacklevel=2)
    known = pd.Series(out, name=decision).sort_index()
    known.attrs["public"] = public
    return known


# ---------------------------------------------------------------------------------------------
# public_date_for: column -> when does model_data.csv's aviation column become public (FX-D1)
# ---------------------------------------------------------------------------------------------
# Source legs of every aviation column of data/model_data.csv (HANDOFF "model_data.csv dictionary"):
#   opsnet = built only from FAA OPSNET (Las Vegas itinerant + national control + TEB/PBI control)
#   tfmsc  = built only from FAA TFMSC (long-range / business-jet counts, shares, foreign arrivals)
#   mixed  = a TFMSC column minus the OPSNET national control -> needs BOTH, so the later date
# This is also written to data/factors/column_public_rule.csv (see write_column_public_rule()).
COLUMN_SOURCE_LEGS = {
    "vegas_yoy": ("opsnet",), "natl_control_yoy": ("opsnet",), "excess_natl": ("opsnet",),
    "tebpbi_control_yoy": ("opsnet",), "excess_tebpbi": ("opsnet",),
    "bizjet_yoy": ("tfmsc",), "longrange_yoy": ("tfmsc",), "lr_share": ("tfmsc",), "lr_share_chg": ("tfmsc",),
    "foreign_arrivals_total": ("tfmsc",), "foreign_bizjet_arrivals": ("tfmsc",), "foreign_longrange_arrivals": ("tfmsc",),
    "bizjet_excess_natl": ("tfmsc", "opsnet"), "longrange_excess_natl": ("tfmsc", "opsnet"),
}


def public_date_for(col, md, tfmsc="live"):
    """Public date(s) of aviation column `col`: the LATEST public date over its source legs.

    md    : model_data.csv as a DataFrame (or one row / Series) holding `opsnet_public`,
            `tfmsc_live_public`, `tfmsc_conservative_public` as datetimes.
    tfmsc : "live" (Sleeve B(i) ADS-B timing assumption) or "conservative" (31 days after month end).
    Returns a Series (same index as md) of Timestamps, or one Timestamp for a single row."""
    legs = COLUMN_SOURCE_LEGS[col]
    names = {"opsnet": "opsnet_public", "tfmsc": f"tfmsc_{tfmsc}_public"}
    cols = [pd.to_datetime(md[names[l]]) for l in legs]
    out = cols[0]
    for c in cols[1:]:
        out = out.where(out >= c, c) if isinstance(out, pd.Series) else max(out, c)
    return out
