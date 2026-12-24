"""
sleeves.py -- build engine `Trade` lists for the three pre-registered sleeves (HANDOFF.md Step 2,
notes/ANALYSIS_PLAN.md "Step 2" + "Timing conventions").

Pure functions only: given `model_data.csv` (already joined with `release_calendar.csv`'s public
dates -- see HANDOFF.md's dictionary), each `build_sleeve_*` returns a `list[Trade]`. Nothing here
runs the engine, prices anything, or computes a return -- that is Step 2/3/4's job, not this
module's. This module owns: this file, `results/tables/trades_planned_*.csv`, `tests/test_sleeves.py`.

Development-sample scope (RULES): every function below truncates its input to signal months
<= the month of `config.DEV_END` ("2024-12") *before* computing anything, so a 2025+ row is never
even read, let alone used to build a trade. `expanding_z` only ever looks backward anyway, so
truncating the tail cannot change any z-score for the months that remain. That signal-month
truncation alone is NOT sufficient to keep the output dev-only, though, and neither is an
entry-only date check: docs/DECISIONS.md D20 / notes/ANALYSIS_PLAN.md "DEV/HOLDOUT BOUNDARY" /
notes/ENGINE_SPEC.md item 6 (binding, supersedes the older D8 / ENGINE_SPEC-line-14 "entry date
<= config.DEV_END" rule) define dev as trades whose ENTIRE window -- entry fill through exit
close -- is <= 2024-12-31. A December (and sometimes November) signal month's release dates land
in January of the following year, so its *entry* can still be <= DEV_END while its *exit* is not.
Every builder therefore drops a trade in two separate places: (`entry_after_dev_end`) if the
(proxy) entry session itself would fall after `config.DEV_END`, and (`straddles_holdout`, D20) if
the entry session is <= DEV_END but the exit session is > DEV_END, i.e. the trade's window
straddles the dev/holdout boundary. This keeps the planned tables -- and the counts reported from
them -- free of any row that uses a 2025 price, which is what D20 requires of "sleeve trade
lists" specifically.

Owner binding decision (docs/DECISIONS.md D19.5): "weight-0 signals are not trades". Sleeves A
and B drop (`zero_weight`) any month whose sized weight comes out to exactly 0.0 rather than
emitting a Trade with weight=0.0. Sleeve C never needs this check: its `no_signal` skip (a flat
z inside the threshold) is the only way its discrete position can be 0, and that is already
skipped before a Trade is ever built.

Timing (notes/ANALYSIS_PLAN.md "Timing conventions", docs/DECISIONS.md D3):
  - Sleeve A:  info_ts = opsnet_public(t) 17:00 ET (D3: unknown-intraday-time rule).
  - Sleeve B(i)  "live":         info_ts = tfmsc_live_public(t) 09:30 ET (= first NYSE session of
    month t+1; release_calendar.csv already builds that column this way -- see src/step0e_
    release_dates.py -- so this is NOT recomputed here, just read).
  - Sleeve B(ii) "conservative": info_ts = tfmsc_conservative_public(t) 17:00 ET.
  - Sleeve C:  info_ts = ngcb_public(t) 17:00 ET.
  - Sleeve A/B exit: close of the NYSE session after ngcb_public(t) (`next_trading_day`, default
    include_self=False).
  - `params["timing"]` ("ANALYSIS_PLAN: Timing robustness for A", applied generically to whichever
    public date anchors a sleeve's entry): "base" (the rule above), "optimistic" (that same public
    date at 09:30 ET), "conservative" (the NEXT session at 10:00 ET). See `_timing_info_ts`.

Every release-calendar date (`opsnet_public`, `ngcb_public`, `tfmsc_live_public`,
`tfmsc_conservative_public`) is already rolled forward to a real NYSE session by
`src/step0e_release_dates.py` (`roll_forward(..., nyse_days)`), so this module never needs to
roll a *public* date itself -- only to find the NEXT session after one.

"Entry session" used below (for the pre-filter "skip if exit <= entry" and the planned-trades
CSV) is a PROXY for what `PriceStore.entry_price` will actually resolve to at run time: info_ts
at/after a session's close (17:00 ET) -> rolls to the NEXT session's 09:30 open; info_ts AT a
session's open (09:30 ET) or during RTH (10:00 ET) -> fills that same session. This module has no
price data at all, so it cannot know about minute-bar gaps etc. -- the real engine independently
re-derives and enforces the actual fill (and its own "exit_before_entry" skip) from real prices;
this proxy only keeps obviously-impossible trades (and holidays/weekends -- none occur here since
the public dates are already sessions) out of the planned-trades table.

AUDIT FIXES (docs/DECISIONS.md D47, D48):
  - D47: Sleeve B's national OPSNET control enters at ITS OWN public date.  `b_signal_public_control` builds
    the live signal longrange_yoy(t) - (latest national YoY already published at B's decision time; usually
    month t-1).  params["control_timing"] = "as_implemented" keeps the old column as a disclosed variant.
  - D48: the COVID mask is the policy-based RESTRICTED state read from data/regime/regime_daily.csv
    (`RegimeMask`, params["regime"]="policy"): signal months touching RESTRICTED are skipped and left out of the
    expanding z history; no entry while the usable flag is set (D3: row dated S-1 for an entry at the open of S);
    a position open when the flag turns on exits at the next session OPEN (exit_rule ("open_on", S)).  Other masks
    (REGIMES) REPLACE it, they are never layered on it.  Hindsight masks are labelled as such.

z-scores: `expanding_z(signal, min_periods=12, exclude=<regime mask months>, past_only=True)` from
`src.lib.signals` is used if importable; otherwise a local fallback replicates it exactly from
notes/ENGINE_SPEC.md (flagged with `SIGNALS_FALLBACK_ACTIVE`). Same pattern for `Trade`
(`src.lib.engine`, flagged `TRADE_FALLBACK_ACTIVE`) and `next_trading_day`/`shift_trading_days`
(`src.lib.calendar`, flagged `CALENDAR_FALLBACK_ACTIVE`).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.config import COVID_END, COVID_START, DATA, DEV_END, TABLES, TZ

# -------------------------------------------------------------------------------------------
# Trade -- prefer the real engine dataclass; fall back to an identical local one if engine.py
# is not importable yet (e.g. mid-edit by another workflow -- see notes/ENGINE_SPEC.md).
# -------------------------------------------------------------------------------------------
try:
    from src.lib.engine import Trade  # noqa: F401
    TRADE_FALLBACK_ACTIVE = False
except Exception:  # pragma: no cover -- exercised only if src.lib.engine is broken
    TRADE_FALLBACK_ACTIVE = True

    @dataclass
    class Trade:  # identical fields to notes/ENGINE_SPEC.md's Trade dataclass
        sleeve: str
        signal_month: str
        info_ts: pd.Timestamp
        exit_rule: tuple
        weight: float
        meta: dict = field(default_factory=dict)

# -------------------------------------------------------------------------------------------
# signals.py helpers -- prefer the real module; fall back to an exact replica per ENGINE_SPEC.
# -------------------------------------------------------------------------------------------
try:
    from src.lib.signals import expanding_z, size_from_z, threshold_position  # noqa: F401
    SIGNALS_FALLBACK_ACTIVE = False
except Exception:  # pragma: no cover -- exercised only if src.lib.signals is broken
    SIGNALS_FALLBACK_ACTIVE = True

    def expanding_z(s, min_periods: int = 12, exclude=None, past_only: bool = True):
        orig_index = s.index
        s = s.sort_index().astype(float)
        if exclude is None:
            allowed = pd.Series(True, index=s.index)
        else:
            allowed = exclude.reindex(s.index).fillna(0).astype(float) == 0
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
        return z.reindex(orig_index)

    def size_from_z(z, cap: float = 2.0):
        if isinstance(z, pd.Series):
            return z.clip(lower=-cap, upper=cap).fillna(0.0)
        if pd.isna(z):
            return 0.0
        return float(np.clip(z, -cap, cap))

    def threshold_position(z, k: float = 1.0, contrarian: bool = True):
        long_val, short_val = (1.0, -1.0) if contrarian else (-1.0, 1.0)
        if pd.isna(z):
            return 0.0
        if z < -k:
            return long_val
        if z > k:
            return short_val
        return 0.0

# -------------------------------------------------------------------------------------------
# calendar.py helpers -- prefer the real module; fall back to pandas_market_calendars directly.
# -------------------------------------------------------------------------------------------
try:
    from src.lib import calendar as calendar_lib
    calendar_lib.next_trading_day  # noqa: B018 -- touch the attribute to force a real check
    CALENDAR_FALLBACK_ACTIVE = False

    def _next_trading_day(d, include_self: bool = False) -> pd.Timestamp:
        return calendar_lib.next_trading_day(d, include_self=include_self)

    def _shift_trading_days(d, n: int) -> pd.Timestamp:
        return calendar_lib.shift_trading_days(d, n)

except Exception:  # pragma: no cover -- exercised only if src.lib.calendar is broken
    CALENDAR_FALLBACK_ACTIVE = True
    import pandas_market_calendars as mcal
    _NYSE = mcal.get_calendar("NYSE")

    def _next_trading_day(d, include_self: bool = False) -> pd.Timestamp:
        d = pd.Timestamp(d).normalize()
        sched = _NYSE.schedule(start_date=d, end_date=d + pd.Timedelta(days=30))
        idx = sched.index
        pos = idx.searchsorted(d, side="left" if include_self else "right")
        return pd.Timestamp(idx[pos])

    def _shift_trading_days(d, n: int) -> pd.Timestamp:
        d0 = _next_trading_day(d, include_self=True)
        window = pd.Timedelta(days=30) * (abs(n) + 2)
        if n >= 0:
            sched = _NYSE.schedule(start_date=d0, end_date=d0 + window)
        else:
            sched = _NYSE.schedule(start_date=d0 - window, end_date=d0)
        idx = sched.index
        pos = idx.get_loc(d0)
        return pd.Timestamp(idx[pos + n])


# =============================================================================================
# Shared defaults / small helpers
# =============================================================================================
DEV_END_MONTH = pd.Timestamp(DEV_END).strftime("%Y-%m")  # "2024-12" -- never read past this
DEV_END_TS = pd.Timestamp(DEV_END)  # "2024-12-31" -- D20: dev = WHOLE window (entry AND exit) <= DEV_END

DEFAULT_PARAMS = {
    "min_periods": 12,     # expanding_z min_periods (ANALYSIS_PLAN variant: 24)
    "past_only": True,     # expanding_z past_only (ANALYSIS_PLAN variant: False)
    "z_cap": 2.0,          # A/B size_from_z cap
    "threshold_k": 1.0,    # C threshold_position k
    "timing": "base",      # "base" | "optimistic" | "conservative" -- see module docstring
    # D48: the regime mask (which signal months / entries / holding windows are switched off).
    #   "policy" = PRIMARY (policy-state RESTRICTED from data/regime/regime_daily.csv, real time);
    #   the variants that REPLACE it (never layered) are listed in REGIMES below.
    "regime": "policy",
    "regime_daily": None,  # optional DataFrame (date index) that replaces data/regime/regime_daily.csv (tests)
    # D47: when B's national OPSNET control enters.  "public_date" = PRIMARY (the latest national YoY already
    # published at the decision time, usually month t-1); "as_implemented" = the old column
    # longrange_excess_natl (control of month t used 11-21 days before it was published; disclosed variant).
    "control_timing": "public_date",
    # D39/D43 variant `inperson_scaled`: weight x (mean in-person share of the basket / of the hedge, capped to
    # [0.5, 1.5]) read as of the decision (data/regime/in_person_share_daily.csv, row dated entry session - 1 day).
    "inperson_scaled": False,
    "inperson_hedge": "rrr_byd",   # "rrr_byd" (EW RRR+BYD hedge) | "spy" (SPY hedge: p = 1)
    "inperson_table": None,        # optional DataFrame (date index) that replaces the csv (tests)
}

MODEL_DATA_CSV = DATA / "model_data.csv"
CORPORATE_EVENTS_CSV = DATA / "corporate_events.csv"

PLANNED_COLUMNS = [
    "sleeve", "variant", "signal_month", "info_ts", "entry_session", "exit_session",
    "weight", "z", "raw_signal", "covid_flag", "mgm_bid_overlap",
    "regime", "forced_exit", "control_month",
]


def load_model_data(path: Optional[Path] = None) -> pd.DataFrame:
    """
    Read data/model_data.csv, parse its date columns, sort by month, and truncate to the
    development sample (signal month <= DEV_END_MONTH) -- see module docstring. Callers may also
    build/pass their own DataFrame with the same columns (e.g. tests use a small synthetic one);
    this loader is a convenience for `python -m src.lib.sleeves` and is not required by the
    `build_sleeve_*` functions, which accept any DataFrame with the right columns.
    """
    df = pd.read_csv(path or MODEL_DATA_CSV)
    return _dev_slice(df)


def _dev_slice(md: pd.DataFrame) -> pd.DataFrame:
    """Sort by month and drop every row with signal month > DEV_END_MONTH (RULES: dev sample only;
    never compute on 2025+). Also parses the four release-calendar date columns if present."""
    md = md.sort_values("month").reset_index(drop=True)
    md = md.loc[md["month"] <= DEV_END_MONTH].reset_index(drop=True)
    for col in ("opsnet_public", "ngcb_public", "tfmsc_live_public", "tfmsc_conservative_public"):
        if col in md.columns:
            md[col] = pd.to_datetime(md[col])
    return md


def _load_mgm_bid_windows(path: Optional[Path] = None) -> list:
    """
    [(start, end)] windows from data/corporate_events.csv where ticker == 'MGM' and
    exclude_flag == 1 (the People Inc. take-private bid period, per HANDOFF.md rule 5: "Flag MGM's
    People Inc. takeover-bid period ... and report results with and without it"). An open-ended
    window (blank end_date) is treated as extending to the far future. Read fresh each call (this
    file is small and owned by a different workflow) rather than cached at import time.
    """
    ev = pd.read_csv(path or CORPORATE_EVENTS_CSV)
    mgm = ev.loc[(ev["ticker"] == "MGM") & (ev["exclude_flag"] == 1)].copy()
    mgm["start_date"] = pd.to_datetime(mgm["start_date"])
    mgm["end_date"] = pd.to_datetime(mgm["end_date"]).fillna(pd.Timestamp.max)
    return list(zip(mgm["start_date"], mgm["end_date"]))


def _overlaps_any(entry_date, exit_date, windows: list) -> bool:
    """True if the closed interval [entry_date, exit_date] overlaps ANY (start, end) window."""
    return any(entry_date <= end and exit_date >= start for start, end in windows)


def _timing_info_ts(public_date: pd.Timestamp, base_time: str, timing: str):
    """
    public_date is always already an NYSE session (release_calendar.csv rolls every public date
    forward with `roll_forward(..., nyse_days)` -- see src/step0e_release_dates.py). Returns
    (info_ts, entry_session_proxy); see module docstring for what the proxy means and why.

    base_time: "17:00" (D3 unknown-intraday-time rule -> rolls to the NEXT session's open) or
               "09:30" (Sleeve B "live": already known to be at that session's own open).
    timing:    "base" (use base_time as above) | "optimistic" (public_date @ 09:30 ET, same
               session) | "conservative" (next session after public_date @ 10:00 ET, that session).
    """
    public_date = pd.Timestamp(public_date).normalize()
    if timing == "optimistic":
        info_ts = pd.Timestamp(f"{public_date.date()} 09:30", tz=TZ)
        entry_session = public_date
    elif timing == "conservative":
        nxt = _next_trading_day(public_date, include_self=False)
        info_ts = pd.Timestamp(f"{nxt.date()} 10:00", tz=TZ)
        entry_session = nxt
    elif timing == "base":
        if base_time == "17:00":
            info_ts = pd.Timestamp(f"{public_date.date()} 17:00", tz=TZ)
            entry_session = _next_trading_day(public_date, include_self=False)
        elif base_time == "09:30":
            info_ts = pd.Timestamp(f"{public_date.date()} 09:30", tz=TZ)
            entry_session = public_date
        else:
            raise ValueError(f"base_time must be '17:00' or '09:30', got {base_time!r}")
    else:
        raise ValueError(f"params['timing'] must be 'base', 'optimistic' or 'conservative', got {timing!r}")
    return info_ts, entry_session


def _record_skip(skip_log: Optional[list], sleeve: str, variant: str, month: str, reason: str) -> None:
    if skip_log is not None:
        skip_log.append({"sleeve": sleeve, "variant": variant, "signal_month": month, "reason": reason})


def _is_past_dev_end(entry_session) -> bool:
    """True if a (proxy) entry session falls after config.DEV_END ("2024-12-31", inclusive).
    RULES / ANALYSIS_PLAN: dev sample = trades ENTERING <= 2024-12-31, not just signal month <=
    2024-12 -- a December signal month can still enter in January of the following year (its
    release dates land after month end), so `_dev_slice`'s signal-month filter alone is not
    enough to keep a dev-labelled trade list holdout-free. This is necessary but, per D20 (see
    `_straddles_holdout` below), NOT sufficient on its own: an entry that is itself <= DEV_END can
    still belong to a trade whose exit is not."""
    return pd.Timestamp(entry_session) > DEV_END_TS


def _straddles_holdout(exit_session) -> bool:
    """True if a trade's exit session falls after config.DEV_END ("2024-12-31", inclusive).

    Binding decision D20 (docs/DECISIONS.md; notes/ANALYSIS_PLAN.md "DEV/HOLDOUT BOUNDARY";
    notes/ENGINE_SPEC.md item 6) -- both written 03:15, ~1 minute before this module's prior
    version was last saved -- supersedes the older D8 / ENGINE_SPEC-line-14 "dev = entry date <=
    DEV_END" rule with: dev = the trade's WHOLE window (entry fill through exit close) is <=
    DEV_END. A trade can pass `_is_past_dev_end` (entry <= DEV_END) and still use a 2025 price if
    its exit session is in January 2025 or later -- that trade must be dropped here, counted under
    the reason `"straddles_holdout"` (D20's own name for it), not kept."""
    return pd.Timestamp(exit_session) > DEV_END_TS


# =============================================================================================
# D48 regime masks (REPLACE each other, never layered -- audit LA-signals_engine-3)
# =============================================================================================
REGIME_DAILY_CSV = DATA / "regime" / "regime_daily.csv"

# name -> how the mask works.
#   kind "flag":   a column of regime_daily.csv (state as KNOWABLE on each calendar day).
#                  * a signal month with any flagged day is skipped and left out of the expanding z history
#                    (real-time D4: a month leaves the history only once it has occurred);
#                  * no entry if the flag usable at the entry open is set (D3: the row dated S-1 calendar day
#                    is usable for an entry at the open of session S);
#                  * a position open when the flag first becomes usable exits at the OPEN of that session
#                    (exit_rule ("open_on", S)).
#   kind "window": HINDSIGHT fixed calendar window: signal months inside it are skipped + left out of the z
#                  history, and a trade whose holding window touches it is dropped (A1 / D32 / D43).
#   kind "covid_flag": the OLD D4 mask as implemented (md['covid_flag'], signal months only, hindsight end).
REGIMES = {
    "policy": {"kind": "flag", "column": "restricted",
               "label": "PRIMARY D48 policy-based RESTRICTED state (NV closure -> later of NV limits lifted / US air-travel bans lifted)"},
    "casino_reopen": {"kind": "flag", "column": "restricted_casino_only",
                      "label": "variant: casino-reopen only (closure -> 2020-06-04)"},
    "r3": {"kind": "flag", "column": "r3",
           "label": "variant: R3 = closure OR TSA detector (D38), read at the decision date"},
    "base_effect_guard": {"kind": "flag", "column": "restricted", "base_guard": True,
                          "label": "variant: policy mask + skip months whose year-ago month was RESTRICTED (real-time D21)"},
    "a1_handoff_window": {"kind": "window", "start": "2020-03-01", "end": "2022-06-30",
                          "label": "variant A1 (hindsight): HANDOFF window 2020-03-01..2022-06-30, trade = 0 if its holding window touches it (D32/D43)"},
    "covid_flat_to_2021": {"kind": "window", "start": "2020-03-01", "end": "2021-12-31",
                           "label": "variant (hindsight): same as A1 but the window ends 2021-12-31 (D43)"},
    "d4_old": {"kind": "covid_flag",
               "label": "disclosed old D4 mask as implemented: skip covid_flag signal months (2020-03..2022-06) only"},
    "d21_covid_base": {"kind": "covid_flag", "base_flag": True,
                       "label": "disclosed old D21 mask: covid_flag OR covid_base_flag signal months skipped (hindsight)"},
    "none": {"kind": "none", "label": "no regime mask at all (reference only)"},
}

_REGIME_CACHE: dict = {}


def load_regime_daily(path: Optional[Path] = None) -> pd.DataFrame:
    """data/regime/regime_daily.csv as a DataFrame indexed by calendar date (cached per path).
    Row date D holds the regime state KNOWABLE on D (D3: usable from 17:00 ET on D)."""
    path = Path(path or REGIME_DAILY_CSV)
    key = str(path)
    if key not in _REGIME_CACHE:
        _REGIME_CACHE[key] = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    return _REGIME_CACHE[key]


def regime_flag_usable(entry_session, column: str, regime: pd.DataFrame) -> int:
    """Flag usable for an entry at the OPEN of session `entry_session`: the row dated one calendar day earlier
    (information public on D is usable from 17:00 ET on D -- D3). Dates outside the table read as 0."""
    key = pd.Timestamp(entry_session).normalize() - pd.Timedelta(days=1)
    if key not in regime.index or pd.isna(regime.at[key, column]):
        return 0
    return int(regime.at[key, column])


IN_PERSON_CSV = DATA / "regime" / "in_person_share_daily.csv"
_IN_PERSON_COLUMN = {"rrr_byd": "scale_vs_rrr_byd_hedge", "spy": "scale_vs_spy_hedge"}


def load_in_person_table(path: Optional[Path] = None) -> pd.DataFrame:
    """data/regime/in_person_share_daily.csv indexed by calendar date; each row holds the share as it was public
    on that date (forward-filled from filing dates, no look-ahead)."""
    path = Path(path or IN_PERSON_CSV)
    key = "inperson:" + str(path)
    if key not in _REGIME_CACHE:
        _REGIME_CACHE[key] = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    return _REGIME_CACHE[key]


def inperson_scale_at(entry_session, params: dict) -> float:
    """The `inperson_scaled` multiplier usable for an entry at the open of `entry_session` (row dated one calendar
    day earlier, D3); 1.0 when the variant is off or the table has no such row."""
    if not params.get("inperson_scaled"):
        return 1.0
    hedge = params.get("inperson_hedge", "rrr_byd")
    if hedge not in _IN_PERSON_COLUMN:
        raise ValueError(f"params['inperson_hedge'] must be one of {sorted(_IN_PERSON_COLUMN)}, got {hedge!r}")
    table = params.get("inperson_table")
    if table is None:
        table = load_in_person_table()
    key = pd.Timestamp(entry_session).normalize() - pd.Timedelta(days=1)
    col = _IN_PERSON_COLUMN[hedge]
    if key not in table.index or pd.isna(table.at[key, col]):
        return 1.0
    return float(table.at[key, col])


class RegimeMask:
    """The D48 regime mask of one builder call.

    `skip` : {month label -> reason} signal months that get no trade; the same months are left out of the
             expanding z-score history (`exclude`, a 0/1 Series indexed by month).
    `check_trade()` : entry test, hindsight window test and the forced exit, given a trade's entry/exit sessions.
    """

    def __init__(self, md: pd.DataFrame, params: dict):
        name = params.get("regime", "policy")
        if name not in REGIMES:
            raise ValueError(f"params['regime'] must be one of {sorted(REGIMES)}, got {name!r}")
        self.name = name
        self.spec = REGIMES[name]
        self.kind = self.spec["kind"]
        months = list(md["month"])
        self.skip: dict = {}
        self.regime = None
        self.window = None
        if self.kind == "flag":
            self.regime = params.get("regime_daily")
            if self.regime is None:
                self.regime = load_regime_daily()
            col = self.spec["column"]
            touched = self.regime[col].fillna(0).astype(int).groupby(self.regime.index.strftime("%Y-%m")).max()
            for m in months:
                if int(touched.get(m, 0)) == 1:
                    self.skip[m] = "restricted_month"
                elif self.spec.get("base_guard"):
                    base = str(pd.Period(m, freq="M") - 12)
                    if int(touched.get(base, 0)) == 1:
                        self.skip[m] = "base_effect_month"
        elif self.kind == "window":
            w0, w1 = pd.Timestamp(self.spec["start"]), pd.Timestamp(self.spec["end"])
            self.window = (w0, w1)
            for m in months:
                per = pd.Period(m, freq="M")
                if per.start_time.normalize() <= w1 and per.end_time.normalize() >= w0:
                    self.skip[m] = "covid_month"
        elif self.kind == "covid_flag":
            flag = md["covid_flag"].fillna(0).astype(int) if "covid_flag" in md.columns else pd.Series(0, index=md.index)
            if self.spec.get("base_flag"):
                if "covid_base_flag" in md.columns:
                    base_flag = md["covid_base_flag"].fillna(0).astype(int)
                else:                      # hand-made tables: same definition from the month labels (t-12 in the window)
                    base_month = pd.PeriodIndex(md["month"], freq="M") - 12
                    base_flag = pd.Series(((base_month >= pd.Period(COVID_START, freq="M"))
                                           & (base_month <= pd.Period(COVID_END, freq="M"))).astype(int), index=md.index)
                flag = ((flag == 1) | (base_flag == 1)).astype(int)
            for m, f in zip(months, flag):
                if int(f) == 1:
                    self.skip[m] = "covid_month"
        self.exclude = pd.Series([1.0 if m in self.skip else 0.0 for m in months], index=months)

    def skip_reason(self, month: str) -> Optional[str]:
        return self.skip.get(month)

    def check_trade(self, entry_session, exit_session, exit_rule: tuple):
        """-> (skip_reason or None, exit_rule, forced_exit).  Only the "flag" and "window" kinds act here."""
        if self.kind == "window":
            w0, w1 = self.window
            if pd.Timestamp(entry_session) <= w1 and pd.Timestamp(exit_session) >= w0:
                return "covid_window_overlap", exit_rule, False
            return None, exit_rule, False
        if self.kind != "flag":
            return None, exit_rule, False
        col = self.spec["column"]
        entry = pd.Timestamp(entry_session).normalize()
        if regime_flag_usable(entry, col, self.regime) == 1:
            return "restricted_entry_blocked", exit_rule, False
        # position open when the state turns RESTRICTED: exit at the OPEN of the first session whose usable flag is set
        last = pd.Timestamp(exit_session).normalize()
        day = _next_trading_day(entry, include_self=False)
        while day <= last:
            if regime_flag_usable(day, col, self.regime) == 1:
                return None, ("open_on", day), True
            day = _next_trading_day(day, include_self=False)
        return None, exit_rule, False


def _z_from_raw(raw: pd.Series, mask: RegimeMask, params: dict) -> pd.Series:
    """expanding_z of a month-indexed signal Series; months the mask skips are left out of the history."""
    return expanding_z(raw.astype(float), min_periods=params["min_periods"], exclude=mask.exclude,
                       past_only=params["past_only"])


def _z_series(md: pd.DataFrame, signal_col: str, params: dict, mask: Optional[RegimeMask] = None) -> pd.Series:
    """expanding_z of md[signal_col], indexed by md['month'], leaving the regime mask's months out of the history."""
    mask = mask if mask is not None else RegimeMask(md, params)
    raw = pd.Series(md[signal_col].to_numpy(dtype=float), index=md["month"].to_numpy())
    return _z_from_raw(raw, mask, params)


# =============================================================================================
# D47: B's national control at its own public date
# =============================================================================================
def b_signal_public_control(md: pd.DataFrame, date_col: str, base_time: str, timing: str):
    """B's signal as a live trader sees it: longrange_yoy(t) minus the LATEST national OPSNET YoY already public
    at the decision time (usually month t-1; month t only if its OPSNET release is already out).

    OPSNET month m is usable from opsnet_public(m) 17:00 ET (D3, time of day unknown).  The decision time is
    the trade's own info_ts.  Never a month later than t.  Returns (signal Series, control_month Series), both
    indexed by month label; NaN / "" where a release date or a value is missing."""
    months = list(md["month"])
    ops_ts = {}
    for m, d in zip(months, md["opsnet_public"]):
        if pd.notna(d):
            ops_ts[m] = pd.Timestamp(f"{pd.Timestamp(d).date()} 17:00", tz=TZ)
    ctrl = dict(zip(months, md["natl_control_yoy"].astype(float)))
    sig, cm = {}, {}
    for m, lr, pub in zip(months, md["longrange_yoy"].astype(float), md[date_col]):
        sig[m], cm[m] = np.nan, ""
        if pd.isna(pub) or pd.isna(lr):
            continue
        info_ts, _ = _timing_info_ts(pub, base_time, timing)
        usable = [mm for mm in months if mm <= m and mm in ops_ts and ops_ts[mm] <= info_ts
                  and not np.isnan(ctrl[mm])]
        if usable:
            use = max(usable)                    # latest published month (month labels sort as dates)
            sig[m], cm[m] = lr - ctrl[use], use
    old = [f"{m} (control of {u})" for m, u in cm.items() if u and (pd.Period(m, "M") - pd.Period(u, "M")).n > 1]
    if old:                                      # the rule stays as registered; the reader must know
        warnings.warn(f"sleeve B: the newest national figure was more than one month old in {len(old)} month(s): {', '.join(old[:6])}"
                      f"{' ...' if len(old) > 6 else ''}", stacklevel=2)
    return pd.Series(sig), pd.Series(cm)


# =============================================================================================
# Shared per-month loop pieces (regime mask + the D20 dev/holdout skips)
# =============================================================================================
def _apply_regime(mask: RegimeMask, sleeve: str, variant: str, month: str, entry_session, exit_session,
                  exit_rule: tuple, skip_log: Optional[list]):
    """Regime entry test + forced exit.  -> (ok, exit_rule, exit_session, forced_exit)."""
    reason, new_rule, forced = mask.check_trade(entry_session, exit_session, exit_rule)
    if reason is not None:
        _record_skip(skip_log, sleeve, variant, month, reason)
        return False, exit_rule, exit_session, False
    if forced:
        exit_session = pd.Timestamp(new_rule[1])
    return True, new_rule, exit_session, forced


def _trade_meta(month, z_t, raw, variant, entry_session, exit_session, mask: RegimeMask, forced: bool, **extra) -> dict:
    meta = {
        "signal_month": month, "z": float(z_t), "raw_signal": float(raw),
        "variant": variant, "entry_session": entry_session, "exit_session": exit_session,
        "regime": mask.name, "forced_exit": bool(forced),
        "flags": {"covid_month": False, "mgm_bid_overlap": None},  # filled in by _tag_mgm_bid
    }
    meta.update(extra)
    return meta


# =============================================================================================
# Sleeve A -- crowd: z(excess_natl)
# =============================================================================================
def build_sleeve_A(md: pd.DataFrame, params: Optional[dict] = None, skip_log: Optional[list] = None) -> list:
    """
    HANDOFF Step 2 / ANALYSIS_PLAN "A": info_ts = opsnet_public(t) 17:00 ET; exit = close of the
    NYSE session after ngcb_public(t); weight = clip(z(excess_natl), +/- z_cap). Skip a signal
    month if: the regime mask skips it (D48: params["regime"], default the policy-based RESTRICTED state),
    z is NaN, a release date is missing, the (proxy) entry session falls
    after config.DEV_END ("entry_after_dev_end"), the (proxy) exit session is <= the (proxy) entry
    session ("exit_before_entry"), the (proxy) exit session falls after config.DEV_END while the
    entry does not ("straddles_holdout" -- D20: dev = whole window <= DEV_END, not just entry),
    the regime blocks the entry (D48 "restricted_entry_blocked" / "covid_window_overlap"), or
    the sized weight is exactly 0.0 ("zero_weight" -- D19.5: weight-0 is not a trade).
    A position open when the regime turns RESTRICTED exits at the next session OPEN (exit_rule ("open_on", S)).
    """
    p = {**DEFAULT_PARAMS, **(params or {})}
    md = _dev_slice(md)
    mask = RegimeMask(md, p)
    z = _z_series(md, "excess_natl", p, mask)
    trades = []
    for i, row in md.iterrows():
        month = row["month"]
        why = mask.skip_reason(month)
        if why is not None:
            _record_skip(skip_log, "A", p["timing"], month, why)
            continue
        z_t = z.loc[month] if month in z.index else z.iloc[i]
        if pd.isna(z_t):
            _record_skip(skip_log, "A", p["timing"], month, "z_nan")
            continue
        opsnet_pub, ngcb_pub = row.get("opsnet_public"), row.get("ngcb_public")
        if pd.isna(opsnet_pub) or pd.isna(ngcb_pub):
            _record_skip(skip_log, "A", p["timing"], month, "missing_release_date")
            continue
        info_ts, entry_session = _timing_info_ts(opsnet_pub, "17:00", p["timing"])
        if _is_past_dev_end(entry_session):
            _record_skip(skip_log, "A", p["timing"], month, "entry_after_dev_end")
            continue
        exit_session = _next_trading_day(ngcb_pub, include_self=False)
        if exit_session <= entry_session:
            _record_skip(skip_log, "A", p["timing"], month, "exit_before_entry")
            continue
        if _straddles_holdout(exit_session):
            _record_skip(skip_log, "A", p["timing"], month, "straddles_holdout")
            continue
        ok, exit_rule, exit_session, forced = _apply_regime(
            mask, "A", p["timing"], month, entry_session, exit_session, ("close_on", exit_session), skip_log)
        if not ok:
            continue
        weight = size_from_z(z_t, cap=p["z_cap"])
        if weight == 0.0:
            _record_skip(skip_log, "A", p["timing"], month, "zero_weight")
            continue
        ip_scale = inperson_scale_at(entry_session, p)
        trades.append(Trade(
            sleeve="A", signal_month=month, info_ts=info_ts, exit_rule=exit_rule, weight=weight * ip_scale,
            meta=_trade_meta(month, z_t, row["excess_natl"], p["timing"], entry_session, exit_session, mask, forced,
                             inperson_scale=ip_scale),
        ))
    _tag_mgm_bid(trades)
    return trades


# =============================================================================================
# Sleeve B -- whales: z(longrange_excess_natl) [robustness: z(lr_share_chg)]
# =============================================================================================
def build_sleeve_B(md: pd.DataFrame, version: str = "live", signal: str = "longrange_excess_natl",
                    params: Optional[dict] = None, skip_log: Optional[list] = None) -> list:
    """
    HANDOFF Step 2 / ANALYSIS_PLAN "B": version="live" -> info_ts = tfmsc_live_public(t) 09:30 ET
    (first NYSE session of month t+1, the "live ADS-B tracking" assumption); version="conservative"
    -> info_ts = tfmsc_conservative_public(t) 17:00 ET. Exit as Sleeve A. `signal` selects the
    primary signal (longrange_excess_natl) or the robustness signal (lr_share_chg). Same skip
    rules as Sleeve A (including the D48 regime mask, "entry_after_dev_end", "straddles_holdout" -- D20 -- and
    "zero_weight").

    D47 (params["control_timing"]): for the primary signal the national control is the latest national OPSNET
    YoY ALREADY PUBLISHED at the decision time (`b_signal_public_control`), so the live trade (first session of
    t+1) uses month t-1's control.  "as_implemented" keeps the old column longrange_excess_natl (control of
    month t, 11-21 days before its release) as a disclosed variant only.  lr_share_chg has no national control.
    """
    if version not in ("live", "conservative"):
        raise ValueError(f"version must be 'live' or 'conservative', got {version!r}")
    if signal not in ("longrange_excess_natl", "lr_share_chg"):
        raise ValueError(f"signal must be 'longrange_excess_natl' or 'lr_share_chg', got {signal!r}")
    p = {**DEFAULT_PARAMS, **(params or {})}
    if p["control_timing"] not in ("public_date", "as_implemented"):
        raise ValueError(f"params['control_timing'] must be 'public_date' or 'as_implemented', got {p['control_timing']!r}")
    md = _dev_slice(md)
    mask = RegimeMask(md, p)
    date_col = "tfmsc_live_public" if version == "live" else "tfmsc_conservative_public"
    base_time = "09:30" if version == "live" else "17:00"
    variant = f"{version}_{signal}"
    control_month = None
    control_timing_used = p["control_timing"]
    if (signal == "longrange_excess_natl" and control_timing_used == "public_date"
            and not {"longrange_yoy", "natl_control_yoy", "opsnet_public"} <= set(md.columns)):
        # A hand-made table without the YoY legs / OPSNET dates cannot be re-timed: use its own column and SAY so.
        # (The real data/model_data.csv always has the three columns.)
        warnings.warn("build_sleeve_B: md lacks longrange_yoy / natl_control_yoy / opsnet_public -> D47 re-timing "
                      "not possible, using the as-implemented longrange_excess_natl column", stacklevel=2)
        control_timing_used = "as_implemented_columns_missing"
    if signal == "longrange_excess_natl" and control_timing_used == "public_date":
        raw_sig, control_month = b_signal_public_control(md, date_col, base_time, p["timing"])
        z = _z_from_raw(raw_sig, mask, p)
    else:
        raw_sig = pd.Series(md[signal].to_numpy(dtype=float), index=md["month"].to_numpy())
        z = _z_from_raw(raw_sig, mask, p)
    trades = []
    for i, row in md.iterrows():
        month = row["month"]
        why = mask.skip_reason(month)
        if why is not None:
            _record_skip(skip_log, "B", variant, month, why)
            continue
        z_t = z.loc[month] if month in z.index else z.iloc[i]
        if pd.isna(z_t):
            _record_skip(skip_log, "B", variant, month, "z_nan")
            continue
        tfmsc_pub, ngcb_pub = row.get(date_col), row.get("ngcb_public")
        if pd.isna(tfmsc_pub) or pd.isna(ngcb_pub):
            _record_skip(skip_log, "B", variant, month, "missing_release_date")
            continue
        info_ts, entry_session = _timing_info_ts(tfmsc_pub, base_time, p["timing"])
        if _is_past_dev_end(entry_session):
            _record_skip(skip_log, "B", variant, month, "entry_after_dev_end")
            continue
        exit_session = _next_trading_day(ngcb_pub, include_self=False)
        if exit_session <= entry_session:
            _record_skip(skip_log, "B", variant, month, "exit_before_entry")
            continue
        if _straddles_holdout(exit_session):
            _record_skip(skip_log, "B", variant, month, "straddles_holdout")
            continue
        ok, exit_rule, exit_session, forced = _apply_regime(
            mask, "B", variant, month, entry_session, exit_session, ("close_on", exit_session), skip_log)
        if not ok:
            continue
        weight = size_from_z(z_t, cap=p["z_cap"])
        if weight == 0.0:
            _record_skip(skip_log, "B", variant, month, "zero_weight")
            continue
        ip_scale = inperson_scale_at(entry_session, p)
        extra = {"control_timing": control_timing_used if signal == "longrange_excess_natl" else "n/a",
                 "inperson_scale": ip_scale}
        if control_month is not None:
            extra["control_month"] = str(control_month.loc[month])
        trades.append(Trade(
            sleeve="B", signal_month=month, info_ts=info_ts, exit_rule=exit_rule, weight=weight * ip_scale,
            meta=_trade_meta(month, z_t, raw_sig.loc[month], variant, entry_session, exit_session, mask, forced, **extra),
        ))
    _tag_mgm_bid(trades)
    return trades


# =============================================================================================
# Sleeve C -- hold-luck reversal
# =============================================================================================
def build_sleeve_C(md: pd.DataFrame, hold_days: int = 20, params: Optional[dict] = None,
                    skip_log: Optional[list] = None) -> list:
    """
    HANDOFF Step 2 / ANALYSIS_PLAN "C": info_ts = ngcb_public(t) 17:00 ET. z(hold_luck) < -threshold_k
    -> long (+1), > +threshold_k -> short (-1), else NO TRADE for that month (not a zero-weight
    trade -- this sleeve is discrete, unlike A/B's continuous sizing). Exit after `hold_days`
    trading sessions (20 primary, 5 robustness per HANDOFF). Also skips ("entry_after_dev_end")
    any month whose (proxy) entry session would fall after config.DEV_END, and skips
    ("straddles_holdout" -- D20) any month whose entry is <= DEV_END but whose exit (entry +
    hold_days trading sessions) is not.  The D48 regime mask applies exactly as for A and B.
    """
    if hold_days <= 0:
        raise ValueError(f"hold_days must be a positive number of trading sessions, got {hold_days!r}")
    p = {**DEFAULT_PARAMS, **(params or {})}
    md = _dev_slice(md)
    mask = RegimeMask(md, p)
    z = _z_series(md, "hold_luck", p, mask)
    variant = f"hold{hold_days}"
    trades = []
    for i, row in md.iterrows():
        month = row["month"]
        why = mask.skip_reason(month)
        if why is not None:
            _record_skip(skip_log, "C", variant, month, why)
            continue
        z_t = z.loc[month] if month in z.index else z.iloc[i]
        if pd.isna(z_t):
            _record_skip(skip_log, "C", variant, month, "z_nan")
            continue
        ngcb_pub = row.get("ngcb_public")
        if pd.isna(ngcb_pub):
            _record_skip(skip_log, "C", variant, month, "missing_release_date")
            continue
        position = threshold_position(z_t, k=p["threshold_k"], contrarian=True)
        if position == 0.0:
            _record_skip(skip_log, "C", variant, month, "no_signal")
            continue
        info_ts, entry_session = _timing_info_ts(ngcb_pub, "17:00", p["timing"])
        if _is_past_dev_end(entry_session):
            _record_skip(skip_log, "C", variant, month, "entry_after_dev_end")
            continue
        exit_session = _shift_trading_days(entry_session, int(hold_days))
        if _straddles_holdout(exit_session):
            _record_skip(skip_log, "C", variant, month, "straddles_holdout")
            continue
        ok, exit_rule, exit_session, forced = _apply_regime(
            mask, "C", variant, month, entry_session, exit_session, ("hold_days", int(hold_days)), skip_log)
        if not ok:
            continue
        ip_scale = inperson_scale_at(entry_session, p)
        trades.append(Trade(
            sleeve="C", signal_month=month, info_ts=info_ts, exit_rule=exit_rule, weight=float(position) * ip_scale,
            meta=_trade_meta(month, z_t, row["hold_luck"], variant, entry_session, exit_session, mask, forced,
                             hold_days=int(hold_days), threshold_k=p["threshold_k"], inperson_scale=ip_scale),
        ))
    _tag_mgm_bid(trades)
    return trades


# =============================================================================================
# MGM-bid overlap tagging (HANDOFF rule 5), planned-trades table, and a small CLI report
# =============================================================================================
def _tag_mgm_bid(trades: list, windows: Optional[list] = None) -> None:
    """Fill in meta['flags']['mgm_bid_overlap'] for every trade in place (loads
    data/corporate_events.csv once per call; trade lists here are small, so this is cheap)."""
    if not trades:
        return
    windows = windows if windows is not None else _load_mgm_bid_windows()
    for tr in trades:
        entry_session, exit_session = tr.meta["entry_session"], tr.meta["exit_session"]
        tr.meta["flags"]["mgm_bid_overlap"] = _overlaps_any(entry_session, exit_session, windows)


def trades_to_planned_df(trades: list) -> pd.DataFrame:
    """[Trade] -> the 'planned trades' table (signal_month, info_ts, entry/exit session, weight, z,
    + a little extra context; NO returns -- see module docstring). Dev-only by construction, since
    every build_sleeve_* already truncates its input to the development sample."""
    rows = []
    for tr in trades:
        m = tr.meta
        rows.append({
            "sleeve": tr.sleeve, "variant": m.get("variant", ""), "signal_month": tr.signal_month,
            "info_ts": tr.info_ts, "entry_session": m.get("entry_session"), "exit_session": m.get("exit_session"),
            "weight": tr.weight, "z": m.get("z"), "raw_signal": m.get("raw_signal"),
            "covid_flag": 0, "mgm_bid_overlap": m.get("flags", {}).get("mgm_bid_overlap"),
            "regime": m.get("regime", ""), "forced_exit": bool(m.get("forced_exit", False)),
            "control_month": m.get("control_month", ""),
        })
    return pd.DataFrame(rows, columns=PLANNED_COLUMNS)


# One row per output file: (output stem, builder, kwargs).
_PLANNED_SPECS = [
    ("A", build_sleeve_A, {}),
    ("B_live", build_sleeve_B, {"version": "live", "signal": "longrange_excess_natl"}),
    ("B_cons", build_sleeve_B, {"version": "conservative", "signal": "longrange_excess_natl"}),
    ("B_lrshare", build_sleeve_B, {"version": "live", "signal": "lr_share_chg"}),
    ("C20", build_sleeve_C, {"hold_days": 20}),
    ("C5", build_sleeve_C, {"hold_days": 5}),
]


def build_all_sleeves(md: pd.DataFrame, params: Optional[dict] = None) -> tuple:
    """Build every sleeve/variant in `_PLANNED_SPECS`. Returns (trades_by_key, skip_log) where
    trades_by_key maps the CSV stem (e.g. "B_live") to its list[Trade], and skip_log is a single
    combined list of {sleeve, variant, signal_month, reason} dicts from all builders."""
    skip_log: list = []
    trades_by_key = {}
    for key, builder, kwargs in _PLANNED_SPECS:
        trades_by_key[key] = builder(md, params=params, skip_log=skip_log, **kwargs)
    return trades_by_key, skip_log


def write_planned_tables(trades_by_key: dict, out_dir: Optional[Path] = None) -> dict:
    """Write results/tables/trades_planned_<key>.csv for every sleeve/variant. Returns {key: path}."""
    out_dir = Path(out_dir) if out_dir is not None else TABLES
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key, trades in trades_by_key.items():
        path = out_dir / f"trades_planned_{key}.csv"
        trades_to_planned_df(trades).to_csv(path, index=False)
        paths[key] = path
    return paths


def summarize_counts(trades_by_key: dict, skip_log: list) -> tuple:
    """Return (counts_per_sleeve_year, skip_counts) DataFrames for the console report."""
    rows = []
    for key, trades in trades_by_key.items():
        for tr in trades:
            rows.append({"key": key, "sleeve": tr.sleeve, "year": tr.signal_month[:4]})
    counts = (pd.DataFrame(rows, columns=["key", "sleeve", "year"])
              .groupby(["key", "year"]).size().rename("n_trades").reset_index()
              if rows else pd.DataFrame(columns=["key", "year", "n_trades"]))
    skips = (pd.DataFrame(skip_log, columns=["sleeve", "variant", "signal_month", "reason"])
             .groupby(["sleeve", "variant", "reason"]).size().rename("n_skipped").reset_index()
             if skip_log else pd.DataFrame(columns=["sleeve", "variant", "reason", "n_skipped"]))
    return counts, skips


def main() -> None:
    """CLI entry point: build every sleeve, write the planned-trades CSVs, print the counts/skip
    report. Run with: python -m src.lib.sleeves"""
    md = load_model_data()
    trades_by_key, skip_log = build_all_sleeves(md)
    paths = write_planned_tables(trades_by_key)
    counts, skips = summarize_counts(trades_by_key, skip_log)

    print(f"Loaded {len(md)} dev-sample months (<= {DEV_END_MONTH}) from {MODEL_DATA_CSV}")
    if TRADE_FALLBACK_ACTIVE:
        print("NOTE: src.lib.engine.Trade not importable -- used local fallback dataclass.")
    if SIGNALS_FALLBACK_ACTIVE:
        print("NOTE: src.lib.signals not importable -- used local fallback replica.")
    if CALENDAR_FALLBACK_ACTIVE:
        print("NOTE: src.lib.calendar not importable -- used local pandas_market_calendars fallback.")
    print()
    for key, trades in trades_by_key.items():
        print(f"  {key:10s}: {len(trades):3d} planned trades -> {paths[key]}")
    print("\nCounts per sleeve/year:")
    print(counts.pivot(index="year", columns="key", values="n_trades").fillna(0).astype(int).to_string())
    print("\nSkipped, by sleeve/variant/reason:")
    print(skips.to_string(index=False))


if __name__ == "__main__":
    main()
