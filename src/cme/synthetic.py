"""
synthetic.py -- a made-up futures market in the same format as the real panel, for tests and for a demo without data.

NOT REAL DATA. Prices are random walks with volatility that changes over time, markets of one group move together, markets
start at different dates, some quotes are missing and contracts are rolled every quarter. `trend` adds a slow drift that a
trend follower can find (0 = no edge at all, so every strategy should lose about its costs).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

GROUPS = ["EQUITY", "RATES", "FX", "METALS", "ENERGY", "GRAINS"]


def coin_flip(p: dict, seed: int = 0) -> dict:
    """
    Placebo market: the real panel, but every day the moves of ALL markets are multiplied by the same random +1 or -1.

    Volatility, correlations between markets, trading days, rolls and costs stay real. The direction of tomorrow is a coin
    flip whatever happened before, so no strategy can have an edge here: on average it must lose exactly its costs.
    A method that looks good on this market is fooling itself.
    """
    sign = np.random.default_rng(seed).choice([-1.0, 1.0], size=(len(p["dates"]), 1))
    return dict(p) | {"chg": p["chg"] * sign}


def make_panel(n_days: int = 1500, per_group: int = 3, groups: int = 4, seed: int = 0, trend: float = 0.0,
               missing: float = 0.02, start: str = "2001-01-02") -> dict:
    """A panel dictionary like data.build_panel returns. `trend` = yearly Sharpe of the hidden drift of one market."""
    r = np.random.default_rng(seed)
    N = per_group * groups
    dates = pd.bdate_range(start, periods=n_days)
    group = np.repeat(np.arange(groups), per_group)
    level = np.exp(r.uniform(np.log(5), np.log(5000), N))
    vol = level * r.uniform(0.004, 0.02, N)                                 # typical daily move in points
    logv = np.zeros((n_days, N))
    for t in range(1, n_days):
        logv[t] = 0.98 * logv[t - 1] + 0.07 * r.standard_normal(N)          # volatility wanders
    common = r.standard_normal((n_days, groups))[:, group]
    shock = 0.6 * common + 0.8 * r.standard_normal((n_days, N))
    drift = np.zeros((n_days, N))
    for t in range(1, n_days):
        drift[t] = 0.99 * drift[t - 1] + np.sqrt(1 - 0.99 ** 2) * r.standard_normal(N)
    move = vol * np.exp(logv) * (shock + trend / np.sqrt(252) * drift)
    ok = (r.random((n_days, N)) >= missing).astype(float)
    first = np.where(np.arange(N) % 4 == 3, r.integers(0, n_days // 3, N), 0)
    for j in range(N):
        ok[:first[j], j] = 0.0
        ok[first[j], j] = 1.0
    roll = np.zeros((n_days, N))
    for j in range(N):
        roll[r.integers(20, 60)::63, j] = 1.0
        roll[ok[:, j] == 0.0, j] = 0.0
    chg = np.zeros((n_days, N))
    wait = np.zeros(N)                                                       # moves on days without a quote are booked later
    for t in range(n_days):
        wait += move[t]
        chg[t] = np.where(ok[t] == 1.0, wait, 0.0)
        wait = np.where(ok[t] == 1.0, 0.0, wait)
    for j in range(N):
        chg[:first[j] + 1, j] = 0.0
    spread = np.cumsum(np.vstack([np.zeros(N), roll[:-1]]) * vol * r.normal(0.0, 0.5, (n_days, N)), axis=0)
    price = level + np.cumsum(chg, axis=0) + spread                         # the quoted price also jumps at a roll
    carry = vol * 16 * (0.3 * r.standard_normal(N) + 0.2 * np.sin(2 * np.pi * np.arange(n_days)[:, None] / 252 + r.uniform(0, 6, N)))
    carry[r.random((n_days, N)) < 0.03] = np.nan
    for j in range(N):
        price[:first[j], j] = np.nan
        carry[:first[j], j] = np.nan
    mult = np.round(10.0 ** r.uniform(1, 4, N))
    tick = vol / 40
    return {"dates": dates, "price": price, "chg": chg, "carry": carry, "ok": ok, "roll": roll,
            "sym": [f"S{j:02d}" for j in range(N)], "cls": [GROUPS[g] for g in group],
            "mult": mult, "tick": tick, "fee": np.full(N, 2.5), "hs": tick * r.uniform(0.5, 1.5, N)}
