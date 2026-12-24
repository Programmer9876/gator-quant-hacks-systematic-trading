"""
costs.py -- transaction cost model for the event-trade backtester.

Everything here is a fraction of leg notional (1 bp = 1e-4) except `borrow_cost`, which is a
dollar amount (borrow is charged on the short leg's notional, prorated by calendar days held).

Per notes/ENGINE_SPEC.md:
    side_cost(sym, notional, sigma_daily, adv_dollars) -> fraction of notional for ONE side
        (entry OR exit) of one leg:
            fee + spread_mult * half_spread + impact_k * sigma_daily * sqrt(notional / adv_dollars)
    borrow_cost(short_notional, days_held_calendar) -> dollars, on short notional only.

Half-spreads: `load_half_spreads()` reads data/half_spread.csv (symbol, half_spread_bps, ...), built by
the data-layer step from Databento tbbo quotes. That file may not exist yet (built in parallel) --
load_half_spreads() just returns {} in that case, and CostModel falls back to
`default_half_spread_bps` for every symbol.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.config import DATA


HALF_SPREAD_SANITY_RANGE_BPS = (0.01, 50.0)   # plausible range for a single US-equity half-spread
# HANDOFF Step 3 defines the half-spread as the measured median |price-mid|/mid: the EFFECTIVE spread, not the quoted one
_HALF_SPREAD_COLUMNS = ("median_eff_half_spread_bps", "half_spread_bps", "median_quoted_half_spread_bps")


def load_half_spreads(path: Path | None = None) -> dict:
    """
    {SYMBOL: measured half-spread in bps} from data/half_spread.csv. The column is found BY NAME (the first of
    _HALF_SPREAD_COLUMNS that is there) and every value must lie in HALF_SPREAD_SANITY_RANGE_BPS: this function used to
    take the second column when it knew no name, and charged a day count (20) as a spread of about 1.3 bps.
    Returns {} if the file doesn't exist (e.g. the parallel data build hasn't produced it yet) --
    callers should never require this file to be present.
    """
    path = Path(path) if path is not None else (DATA / "half_spread.csv")
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    sym_col = cols.get("symbol", df.columns[0])
    bps_col = next((cols[name] for name in _HALF_SPREAD_COLUMNS if name in cols), None)
    if bps_col is None:
        raise ValueError(f"{path}: no recognizable half-spread column among {list(df.columns)} (expected one of "
                         f"{', '.join(_HALF_SPREAD_COLUMNS)}) -- refusing to guess a column by position")
    lo, hi = HALF_SPREAD_SANITY_RANGE_BPS
    out = {}
    for _, row in df.iterrows():
        sym = str(row[sym_col]).strip().upper()
        if pd.isna(row[bps_col]):
            continue
        bps = float(row[bps_col])
        if not lo <= bps <= hi:
            raise ValueError(f"{path}: {sym} half-spread {bps:.4f} bps (column {bps_col!r}) is outside the plausible range "
                             f"[{lo}, {hi}] bps for a single US equity -- looks like the wrong column (a day or trade count?)")
        out[sym] = bps
    return out


@dataclass
class CostModel:
    fee_bps: float = 1.0
    half_spread_bps: dict = field(default_factory=dict)   # per symbol (upper-cased); missing -> default
    default_half_spread_bps: float = 3.0
    spread_mult: float = 1.0           # sensitivity: 2.0 (2x spread)
    impact_k: float = 0.7              # sensitivity: 1.0
    borrow_annual: float = 0.005       # annual borrow rate on short notional

    def side_cost(self, sym: str, notional: float, sigma_daily: float, adv_dollars: float) -> float:
        """
        Fraction of `notional` for ONE side (entry or exit) of one leg:
            fee + spread_mult*half_spread + impact_k * sigma_daily * sqrt(notional / adv_dollars)
        `notional` should be the (positive) dollar size of the leg; we take abs() defensively so a
        signed notional doesn't produce a negative sqrt argument or flip the cost's sign.
        Impact is 0 if sigma/ADV are unavailable (NaN) or ADV is non-positive, rather than raising --
        early history (first ~60 sessions) or a thin/new symbol shouldn't crash a whole run.
        """
        notional = abs(notional)
        fee = self.fee_bps * 1e-4
        half_spread = self.half_spread_bps.get(sym.upper(), self.default_half_spread_bps) * 1e-4
        spread_cost = self.spread_mult * half_spread

        if adv_dollars is None or sigma_daily is None or pd.isna(adv_dollars) or pd.isna(sigma_daily) or adv_dollars <= 0:
            impact = 0.0
        else:
            impact = self.impact_k * sigma_daily * math.sqrt(notional / adv_dollars)

        return fee + spread_cost + impact

    def borrow_cost(self, short_notional: float, days_held_calendar: int) -> float:
        """Dollar borrow cost on a short leg: |short_notional| * borrow_annual * days/365."""
        return abs(short_notional) * self.borrow_annual * (days_held_calendar / 365.0)

    @classmethod
    def zero(cls) -> "CostModel":
        """A cost model with every term zeroed out, for gross (no-cost) runs."""
        return cls(fee_bps=0.0, half_spread_bps={}, default_half_spread_bps=0.0,
                    spread_mult=0.0, impact_k=0.0, borrow_annual=0.0)
