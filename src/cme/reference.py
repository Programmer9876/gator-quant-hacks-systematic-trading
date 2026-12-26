"""
reference.py -- the C++ engine's trading rules once more, in plain numpy, to catch mistakes in either version.

Written from the text of cpp/cme_engine/README.md alone, without looking at the C++ code. tests/test_cme_parity.py compares
every table below with the engine. It is slow on purpose: one day at a time, every line can be read next to the README.
Where the text left a choice, the first comparison showed what the engine does; those places say "engine's choice".
Use the engine for research and this file only to check it.

A panel is the dictionary that src.cme.data.load_panel returns. Tables are T days x N markets, NaN = missing. "Quote" = a
day with ok = 1. Numbers for day t use data up to and including day t.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

YEAR = 252                      # trading days


@dataclass
class Result:
    """One backtest. Profits are shares of the capital per day; everything is 0 before the first simulated day."""
    net: np.ndarray
    gross: np.ndarray
    cost: np.ndarray
    by_market: np.ndarray       # net profit per market, T x N
    held: np.ndarray            # contracts after the close, T x N
    turnover: float             # trades per year and market, in average positions


# ---------------------------------------------------------------------------------------------------- one market
def volatility(panel: dict) -> np.ndarray:
    """sig: usual daily move in points. A mix of a fast and a slow average of squared changes, from the 40th change on."""
    ok, chg = panel["ok"] == 1, panel["chg"]
    T, N = chg.shape
    sig = np.full((T, N), np.nan)
    fast, slow, n = np.zeros(N), np.zeros(N), np.full(N, -1)        # n = changes so far; the first quote brings it to 0
    for t in range(T):
        n = n + ok[t]
        new = ok[t] & (n >= 1)
        w = 1.0 / np.maximum(n, 1)                                  # a plain average until the exponential weight is larger
        fast = np.where(new, fast + np.maximum(2 / 33, w) * (chg[t] ** 2 - fast), fast)
        slow = np.where(new, slow + np.maximum(2 / 2521, w) * (chg[t] ** 2 - slow), slow)
        sig[t] = np.where(n >= 40, 0.7 * np.sqrt(fast) + 0.3 * np.sqrt(slow), np.nan)
    return sig


def usable(sig: np.ndarray) -> np.ndarray:
    """Engine's choice: while a price has never moved at all, sig is 0 and nothing can be measured in it, so there is no
    signal and the market is not live."""
    return np.where(sig > 0, sig, np.nan)


def scaled_moves(panel: dict, sig: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(z, cumz): each change divided by the sig known before it, limited to -8 .. +8, and its running sum.
    Engine's choice: a price that has not moved before (sig 0) has no z, and its sum is 0."""
    ok = panel["ok"] == 1
    before = np.vstack([np.full(sig.shape[1], np.nan), sig[:-1]])   # sig only moves on quotes: yesterday's row is enough
    z = np.where(ok & (before != 0), np.clip(panel["chg"] / np.where(before == 0, 1.0, before), -8.0, 8.0), np.nan)
    begun = np.maximum.accumulate(ok & np.isfinite(before), axis=0)
    return z, np.where(begun, np.cumsum(np.nan_to_num(z), axis=0), np.nan)


def era(panel: dict) -> np.ndarray:
    """Trading was dearer in the past: costs x3 before 1995, x2 before 2005."""
    d = panel["dates"]
    return np.where(d < pd.Timestamp("1995-01-01"), 3.0, np.where(d < pd.Timestamp("2005-01-01"), 2.0, 1.0))


def live(panel: dict, sig: np.ndarray) -> np.ndarray:
    """May the market be held? A year of history, a recent quote, and it is cheap: one trade costs at most 2% of a year's
    risk and a year of rolls at most 10%. A market that is in stays in until it is 1.5 times over one of the limits."""
    ok, mult = panel["ok"] == 1, panel["mult"]
    row = np.arange(len(ok))[:, None]
    last_quote = np.maximum.accumulate(np.where(ok, row, -1000), axis=0)
    changes = np.cumsum(ok, axis=0) - 1
    ready = (changes >= 252) & (row - last_quote <= 5) & np.isfinite(usable(sig))
    rolls = np.zeros(sig.shape)        # roll flags on a market's 252 quotes before the present one: its own shows only later
    for j in range(sig.shape[1]):
        flag = (panel["roll"][ok[:, j], j] == 1).astype(float)
        rolls[ok[:, j], j] = pd.Series(flag).shift(fill_value=0.0).rolling(252, min_periods=1).sum()
        rolls[:, j] = pd.Series(np.where(ok[:, j], rolls[:, j], np.nan)).ffill().fillna(0.0)
    risk, dearer = usable(sig) * mult * np.sqrt(YEAR), era(panel)[:, None]
    one_trade = (panel["fee"] + panel["hs"] * mult) * dearer / (0.02 * risk)
    year_of_rolls = rolls * (2 * panel["fee"] + panel["hs"] * mult) * dearer / (0.10 * risk)
    load, inside, out = np.maximum(one_trade, year_of_rolls), np.zeros(sig.shape[1], bool), np.zeros(sig.shape, bool)
    for t in range(len(ok)):
        inside = np.where(ready[t], load[t] <= np.where(inside, 1.5, 1.0), inside)
        out[t] = ready[t] & inside
    return out


# ---------------------------------------------------------------------------------------------------- three signals
def average_over_quotes(x: np.ndarray, ok: np.ndarray, span: int) -> np.ndarray:
    """Exponential average per market. It moves on quotes only; a missing x is skipped."""
    q = 1 - 2 / (span + 1)
    num, den, out = np.zeros(x.shape[1]), np.zeros(x.shape[1]), np.full(x.shape, np.nan)
    for t in range(len(x)):
        use = ok[t] & np.isfinite(x[t])
        num = np.where(use, q * num + x[t], num)
        den = np.where(use, q * den + 1, den)
        out[t] = np.divide(num, den, out=np.full(len(num), np.nan), where=den > 0)
    return out


def ewmac(panel: dict, sig: np.ndarray, L: int) -> np.ndarray:
    """Trend: fast minus slow average of the summed price changes, in units of sig."""
    ok = panel["ok"] == 1
    quotes = np.cumsum(ok, axis=0)
    level = np.cumsum(np.where(ok & (quotes > 1), panel["chg"], 0.0), axis=0)       # 0 at the first quote
    gap = average_over_quotes(level, ok, L) - average_over_quotes(level, ok, 4 * L)
    return np.where(quotes >= 4 * L + 1, gap / usable(sig), np.nan)


def carry(panel: dict, sig: np.ndarray, S: int) -> np.ndarray:
    """Roll yield per unit of yearly risk, smoothed. On a quote without a new number the last one counts, up to 130 quotes
    long; after that there is no signal."""
    ok = panel["ok"] == 1
    x = np.where(ok, np.clip(panel["carry"] / (usable(sig) * np.sqrt(YEAR)), -5.0, 5.0), np.nan)
    for j in range(x.shape[1]):
        x[ok[:, j], j] = pd.Series(x[ok[:, j], j]).ffill(limit=130)
    known = pd.DataFrame(np.where(ok, np.isfinite(x), np.nan)).ffill().to_numpy() == 1
    return np.where(known, average_over_quotes(x, ok, S), np.nan)


def xsmom(panel: dict, sig: np.ndarray, L: int) -> np.ndarray:
    """Momentum over L quotes against the group. Engine's choice: a market's own number waits for its next quote, but the
    group mean is taken again every day, so the signal can move on a day without a quote of its own."""
    ok, alive, cls = panel["ok"] == 1, live(panel, sig), np.array(panel["cls"])
    cumz = scaled_moves(panel, sig)[1]
    gain = np.full(sig.shape, np.nan)
    for j in range(sig.shape[1]):
        rows = np.flatnonzero(ok[:, j])
        gain[rows[L:], j] = cumz[rows[L:], j] - cumz[rows[:-L], j]
    gain = pd.DataFrame(gain).ffill().to_numpy()
    out = np.full(sig.shape, np.nan)
    for g in sorted(set(cls)):
        x = gain[:, cls == g]
        use = alive[:, cls == g] & np.isfinite(x)
        n = use.sum(axis=1, keepdims=True)
        mean = np.where(use, x, 0.0).sum(axis=1, keepdims=True) / np.maximum(n, 1)
        out[:, cls == g] = np.where(n >= 3, x - mean, np.nan)
    return out


def scale_forecast(raw: np.ndarray, live: np.ndarray) -> np.ndarray:
    """Live values only, brought to an average size of 10 (judged by all values so far) and limited to -20 .. +20."""
    x = np.where(live, raw, np.nan)
    n = np.cumsum(np.isfinite(x).sum(axis=1))
    size = np.cumsum(np.nansum(np.abs(x), axis=1))
    mean = np.where((n >= 500) & (size > 0), size / np.maximum(n, 1), np.nan)
    return np.clip(x * (10.0 / mean)[:, None], -20.0, 20.0)


def rule(panel: dict, name: str) -> np.ndarray:
    """The finished forecast of a rule by its name in the engine: ewmac_16, carry_60, xsmom_126, ..."""
    kind, days = name.split("_")
    sig = volatility(panel)
    return scale_forecast({"ewmac": ewmac, "carry": carry, "xsmom": xsmom}[kind](panel, sig, int(days)), live(panel, sig))


# ---------------------------------------------------------------------------------------------------- portfolio
def risk_shares(active: np.ndarray, cls: list[str]) -> np.ndarray:
    """Split of the risk per day: a group with n active markets gets sqrt(n) parts, shared equally by its markets."""
    parts = np.zeros(active.shape)
    for g in sorted(set(cls)):
        c = np.array(cls) == g
        n = active[:, c].sum(axis=1, keepdims=True)
        parts[:, c] = np.where(active[:, c], np.sqrt(n) / np.maximum(n, 1), 0.0)
    total = parts.sum(axis=1, keepdims=True)
    return np.where(total > 0, parts / np.where(total > 0, total, 1.0), 0.0)


def risk_scale(panel: dict, unit: np.ndarray, lag: int, capital: float, vol_target: float) -> np.ndarray:
    """One factor per day that brings the whole book to the wanted risk, judged by what the unscaled positions earned.
    Days on which nothing was held do not count; 0 until 60 days are known, never more than 8. Engine's choice: also 0
    while they earned exactly nothing, which only happens in made-up data."""
    q, num, den, days = 0.5 ** (1 / 126), 0.0, 0.0, 0
    scale = np.zeros(len(unit))
    for t in range(len(unit)):
        k = t - 1 - lag                                             # these positions were held during day t
        if k >= 0 and np.any(unit[k] != 0):
            u = np.sum(unit[k] * panel["mult"] * panel["chg"][t]) / capital
            num, den, days = q * num + u * u, q * den + 1, days + 1
        if days >= 60 and num > 0:
            scale[t] = min(8.0, vol_target / np.sqrt(YEAR) / np.sqrt(num / den))
    return scale


def nearest(x: np.ndarray) -> np.ndarray:
    """Nearest integer, halves away from zero (np.round would turn 2.5 into 2)."""
    whole = np.trunc(x)
    return whole + np.sign(x) * (np.abs(x - whole) >= 0.5)


def simulate(panel: dict, forecast: np.ndarray, lag: int = 1, buffer: float = 0.10, cost_mult: float = 1.0,
             whole_contracts: bool = False, capital: float = 10e6, vol_target: float = 0.10, first: int = 0) -> Result:
    """Trade a forecast table from row `first` on, starting flat: the numbers of day s - lag are traded at the close of day
    s. `buffer` = half width of the no-trade zone in average positions, `cost_mult` = all trading costs times this."""
    ok, chg, roll, mult = panel["ok"] == 1, panel["chg"], panel["roll"] == 1, panel["mult"]
    T, N = chg.shape
    sig = volatility(panel)
    active = live(panel, sig) & np.isfinite(forecast)               # a forecast of 0 is a forecast: it takes a risk share
    daily_risk = capital * vol_target / np.sqrt(YEAR)
    average = np.where(active, risk_shares(active, panel["cls"]) * daily_risk / (mult * usable(sig)), 0.0)
    unit = np.where(active, average * np.clip(forecast, -20, 20) / 10, 0.0)     # engine's choice: any table is limited
    scale = risk_scale(panel, unit, lag, capital, vol_target)

    trade_cost = panel["fee"] + panel["hs"] * mult                  # dollars per contract; a roll pays two fees, one spread
    roll_cost = 2 * panel["fee"] + panel["hs"] * mult
    dearer = era(panel) * cost_mult
    gain, paid, held = np.zeros((T, N)), np.zeros((T, N)), np.zeros((T, N))
    pos, traded = np.zeros(N), 0.0
    for s in range(first, T):
        gain[s] = pos * mult * chg[s] / capital                     # held since yesterday's close
        old, k = pos, s - lag
        if k >= 0:
            usual = average[k] * scale[k]
            want, room = unit[k] * scale[k], buffer * usual
            low, high = want - room, want + room
            if whole_contracts:
                low, high = nearest(low), nearest(high)
            pos = np.where(ok[s], np.clip(old, low, high), old)     # no quote, no trade; inside the zone nothing changes
            traded += np.sum(np.abs(pos - old)[usual > 0] / usual[usual > 0])
        paid[s] = (np.abs(pos - old) * trade_cost + roll[s] * np.abs(pos) * roll_cost) * dearer[s] / capital
        held[s] = pos

    # Engine's choice: turnover is counted per market that is live and has a forecast, also while nothing is held yet, and
    # without the trades that close a market that is no longer live (its average position is 0 by then).
    market_years = np.sum(average[first:] > 0) / YEAR
    turnover = traded / market_years if market_years else 0.0
    net = gain - paid
    return Result(net.sum(axis=1), gain.sum(axis=1), paid.sum(axis=1), net, held, turnover)
