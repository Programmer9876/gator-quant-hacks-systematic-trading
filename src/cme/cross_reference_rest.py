"""
cross_reference_rest.py -- the 43 strategies across markets that cross_reference.py leaves out, once more in plain numpy.

Written from the one-line description of every rule (python -m src.cme cross list) and the comments of rules_cross_*.cpp; same language as cross_reference.py:
units of risk, days x markets, NaN = not held. tests/test_cross_reference_rest.py compares with the engine. Slow, only for checking.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.cme import cross_reference as X, reference as ref
from src.cme.cross_reference import STOCKS, Line, World, by_row, level, month_of, shift, trend_units

YEAR = 252
NOTES = ("ZF", "ZN", "ZB")
ROOT = np.sqrt
COMMODITIES = ("ENERGY", "GRAINS", "METALS", "MEATS")


# ---------------------------------------------------------------------------------------------------- small tools
def above(a, b, sig):
    """Less than a billionth of a normal day is no difference: the last digit of a sum must not decide a trade."""
    return a - b > 1e-9 * sig


def windows(x, n: int) -> np.ndarray:
    """The last n numbers at every row; missing before there are n. (pandas carries rounding errors along from row to row.)"""
    x = np.r_[np.full(n - 1, np.nan), np.asarray(x, float)]
    return np.lib.stride_tricks.sliding_window_view(x, n)


def sma(x, n: int) -> np.ndarray:
    return windows(x, n).mean(axis=1)


def std(x, n: int) -> np.ndarray:
    """0 while the numbers stand still: what is left then is rounding."""
    v = windows(x, n)
    s = v.std(axis=1, ddof=1)
    return np.where(s <= 1e-12 * np.abs(v).max(axis=1), 0.0, s)


def ago(x, n: int) -> np.ndarray:
    return pd.Series(x).shift(n).to_numpy()


def cap(x, k: float, most: float = 2.0) -> np.ndarray:
    return np.clip(k * x, -most, most)


def path(w: World, sym: str) -> np.ndarray:
    s = w.line(sym)
    return by_row(w, s.t, s.cumz)


def trend(w: World, sym: str, fast: int) -> np.ndarray:
    s = w.line(sym)
    return by_row(w, s.t, trend_units(s.cumz, fast)) if len(s.t) else np.full(w.T, np.nan)


def moved(x: np.ndarray, n: int) -> np.ndarray:
    return (x - ago(x, n)) / ROOT(n)


def carry(s: Line, span: int) -> np.ndarray:
    x = pd.Series(s.carry).ffill(limit=130).to_numpy()
    y = ref.average_over_quotes(x[:, None], np.ones((len(x), 1), bool), span)[:, 0]
    return np.where(np.isnan(x), np.nan, y)


def table(w: World, *parts) -> np.ndarray:
    b = X.Book(w)
    for sym, want, share in parts:
        b.market(sym, want, share)
    return b.table()


def among(markets, want) -> list:
    return [(m, want, 1 / len(markets)) for m in markets]


def forecasts(w: World, signal, groups=None) -> np.ndarray:
    """A signal per market on its own days, kept until its next quote; then brought to an average size of 10 like every forecast."""
    raw = np.full((w.T, w.N), np.nan)
    for j, sym in enumerate(w.p["sym"]):
        s = w.line(sym)
        if len(s.t) and (groups is None or w.p["cls"][j] in groups):
            raw[:, j] = by_row(w, s.t, signal(s, len(s.t)), w.T)
    return finished(w, raw)


def finished(w: World, raw: np.ndarray) -> np.ndarray:
    return ref.scale_forecast(raw, w.live) / 10


# ---------------------------------------------------------------------------------------------------- one market moves first
def oil_to_stocks(w):
    return table(w, *among(STOCKS, cap(moved(path(w, "CL"), 21), -1)))


def oil_to_bonds(w):
    return table(w, *among(NOTES, cap(trend(w, "CL", 16), -1)))


def copper_gold_to_bonds(w):
    return table(w, *among(NOTES, cap(trend(w, "HG", 16) - trend(w, "GC", 16), -0.7)))


def exports_to_currency(w):
    oil, metal = cap(trend(w, "CL", 16), 1), cap(trend(w, "HG", 16) + trend(w, "GC", 16), 0.7)
    return table(w, *[(m, x, 0.2) for m, x in (("6C", oil), ("6M", oil), ("6A", metal), ("6N", cap(trend(w, "DC", 16), 1)), ("6L", cap(trend(w, "ZS", 16), 1)))])


def dollar_to_commodities(w):
    return table(w, *among(("GC", "SI", "HG", "CL", "HO", "ZC", "ZW", "ZS"), cap(trend(w, "_DX", 16), -1)))


def yields_to_gold(w):
    return table(w, *among(("GC", "SI"), cap(trend(w, "_FVX", 16), -1)))


def corn_to_cattle(w):
    return table(w, ("GF", cap(trend(w, "ZC", 16), -1), 1))


def risk_currencies_to_stocks(w):
    return table(w, *among(STOCKS, cap(trend(w, "6A", 8) - trend(w, "6J", 8), 0.7)))


def credit_to_stocks(w):
    return table(w, *among(STOCKS, cap(trend(w, "_HYG", 8) - trend(w, "_IEF", 8), 0.7)))


def steep_curve_to_bonds(w):
    """The slope against its average and deviation of about ten years, plain at first, once five years are known."""
    slope, y = level(w, "_TNX") - level(w, "_IRX"), np.full(w.T, np.nan)
    mean = var = 0.0
    for n, t in enumerate(np.flatnonzero(np.isfinite(slope)), 1):
        a, far = max(1 / n, 1 / 2520), slope[t] - mean
        mean += a * far
        var = (1 - a) * (var + a * far**2)
        if n >= 1260 and var > 0:
            y[t] = np.clip((slope[t] - mean) / ROOT(var), -2, 2)
    return table(w, *among(NOTES, y))


def flight_to_bonds(w):
    fell = pd.Series(moved(path(w, "ES"), 5) < -1.5)
    return table(w, *among(("ZF", "ZN"), fell.rolling(5, min_periods=1).max().to_numpy()))


def neighbours(w: World, fast: int) -> np.ndarray:
    """Average trend of the others, weighted by the past correlation (halflife 500, moves up to 4 deviations, 60 common days, at least 0.2)."""
    own, z, N, q = np.column_stack([trend(w, s, fast) for s in w.p["sym"]]), np.clip(w.z, -4, 4), w.N, 0.5 ** (1 / 500)
    both, size, n, out = np.zeros((N, N)), np.zeros((N, N)), np.zeros((N, N)), np.full((w.T, N), np.nan)
    for t in range(w.T):
        on = np.isfinite(z[t])
        pair, x = np.outer(on, on), np.nan_to_num(z[t])
        both, size, n = np.where(pair, q * both + np.outer(x, x), both), np.where(pair, q * size + (x * x)[:, None], size), n + pair
        c = np.divide(both, ROOT(size * size.T), out=np.zeros((N, N)), where=(n >= 60) & (size > 0) & (size.T > 0))
        np.fill_diagonal(c, 0)
        use = w.live[t] & np.isfinite(own[t])
        c = np.where((np.abs(c) >= 0.2) & use, c, 0)
        weight = np.abs(c).sum(axis=1)
        out[t] = np.where((weight > 0) & w.live[t], (c * np.where(use, own[t], 0)).sum(axis=1) / np.where(weight > 0, weight, 1), np.nan)
    return finished(w, out)


def neighbours_16(w):
    return neighbours(w, 16)


def neighbours_64(w):
    return neighbours(w, 64)


# ---------------------------------------------------------------------------------------------------- hedges, volatility futures
def stocks_bonds_gold(w):
    return table(w, *among(("ES", "ZN", "GC"), 1.0))


def stocks_vix_hedge(w):
    return table(w, ("ES", 1.0, 1), ("VX", 0.25, 1))


def stocks_vix_hedge_cheap(w):
    s = w.line("VX")
    a_day = by_row(w, s.t, pd.Series(w.p["carry"][s.t, w.find("VX")] / YEAR).ffill(limit=10).to_numpy()) if len(s.t) else np.full(w.T, np.nan)
    return table(w, ("ES", 1.0, 1), ("VX", np.where(a_day > -0.05, 0.5, 0.0), 1))


def vx_carry(w):
    s = w.line("VX")
    return table(w, ("VX", cap(by_row(w, s.t, carry(s, 5)), 1), 1))


def vx_roll_switch(w):
    return table(w, ("VX", X.vx_roll_switch(w), 1))


def vix_premium_to_stocks(w):
    s = w.line("ES")
    real = by_row(w, s.t, 100 * ROOT(YEAR * sma(np.r_[np.nan, s.chg[1:] / s.price[:-1]] ** 2, 21)))
    return table(w, ("ES", np.clip((level(w, "_VIX") - real) / 4, -2, 2), 1))


def vix_spike_to_stocks(w):
    v = level(w, "_VIX")
    mean, buy, peak = sma(v, 60), np.zeros(w.T), 0.0
    for t in np.flatnonzero(np.isfinite(mean + v)):
        if v[t] > 1.5 * mean[t]:
            peak = max(peak, v[t])
        if peak and v[t] < 0.9 * peak:
            buy[t], peak = 1, 0.0
    return table(w, ("ES", pd.Series(buy).rolling(21, min_periods=1).max().to_numpy(), 1))


# ---------------------------------------------------------------------------------------------------- boom and bust
def bubble_ride(w):
    def signal(s, n):
        mean, y, pos = sma(s.adj, 100), np.full(n, np.nan), 0
        for k in range(252, n):
            if np.isnan(s.cumz[k - 252]):
                continue
            year, half, before, side = (s.cumz[k] - s.cumz[k - 252]) / ROOT(252), s.cumz[k] - s.cumz[k - 126], s.cumz[k - 126] - s.cumz[k - 252], s.adj[k] - mean[k]
            if above(0, pos * side, s.sig[k]):
                pos = 0
            for up in (1, -1):
                if up * year > 1.5 and up * half > up * before and above(up * side, 0, s.sig[k]):
                    pos = up
            y[k] = pos
        return y
    return forecasts(w, signal)


def bubble_burst(w):
    def signal(s, n):
        mean, y, left, armed = sma(s.adj, 100), np.full(n, np.nan), 0, -999
        for k in range(504, n):
            if np.isnan(s.cumz[k - 504]):
                continue
            if above(s.adj[k], mean[k], s.sig[k]):
                left = 0
            if s.cumz[k] >= s.cumz[k - 125:k + 1].max() and s.cumz[k] - s.cumz[k - 504:k - 125].min() > 2 * ROOT(252):
                armed = k
            if k - armed < 126 and above(mean[k], s.adj[k], s.sig[k]) and not left:
                left, armed = 126, -999
            y[k], left = -float(left > 0), max(left - 1, 0)
        return y
    return forecasts(w, signal)


def crash_rebound(w):
    def signal(s, n):
        mean, vol, y, left, ready = sma(s.adj, 50), std(s.chg, 21), np.full(n, np.nan), 0, True
        for k in range(504, n):
            past = s.cumz[k - 503:k + 1]
            if np.isnan(past).any():
                continue
            if above(mean[k], s.adj[k], s.sig[k]):
                left, ready = 0, True
            if ready and above(s.adj[k], mean[k], s.sig[k]) and past[-1] < past.max() - 1.5 * ROOT(252) and above(0.75 * vol[k - 125:k + 1].max(), vol[k], s.sig[k]):
                left, ready = 126, False
            y[k], left = float(left > 0), max(left - 1, 0)
        return y
    return forecasts(w, signal)


def long_cycle(w):
    def signal(s, n):
        slow, quick = (ago(s.cumz, 126) - ago(s.cumz, 882)) / ROOT(756), (s.cumz - ago(s.cumz, 126)) / ROOT(126)
        return np.where(np.isnan(slow), np.nan, np.where(slow * quick < 0, np.sign(quick) * ROOT(np.abs(slow * quick)), 0))
    return forecasts(w, signal)


def shortage(w):
    def signal(s, n):
        x = pd.Series(s.adj).rolling(756)
        place, roll = ((s.adj - x.min()) / (x.max() - x.min())).to_numpy(), carry(s, 20)
        edge = above(place, 0.85, 1) | above(0.15, place, 1)
        return np.where(np.isfinite(place) & np.isfinite(roll), np.where(edge, np.where(roll > 0, 1, -1), 0), np.nan)
    return forecasts(w, signal, COMMODITIES)


def parabola_fade(w):
    def signal(s, n):
        y, x = np.full(n, np.nan), np.linspace(-1, 1, 126)
        for k in range(125, n):
            v = s.cumz[k - 125:k + 1]
            if np.isnan(v).any():
                continue
            bend, slope, middle = np.polyfit(x, v, 2)
            rest, all_of_it = ((v - middle - slope * x - bend * x * x) ** 2).sum(), ((v - v.mean()) ** 2).sum()
            y[k] = -np.sign(slope) if all_of_it > 0 and 1 - rest / all_of_it > 0.9 and above(slope * bend, 0, slope**2) else 0
        return y
    return forecasts(w, signal)


def calm_before_storm(w):
    def signal(s, n):
        vol, y = std(s.z, 63), np.full(n, np.nan)
        for k in range(819, n):
            before = vol[k - 755:k]
            if not np.isnan(before[0]):
                place = above(vol[k], before, 1).mean()
                y[k] = 0.5 if place < 0.2 else 2 if place > 0.8 and above(vol[k - 21], vol[k], 1) else 1
        return y
    return forecasts(w, signal, ("EQUITY",))


def breadth(w):
    up = []
    for m in "ES NQ RTY EMD YM HG SI PL PA CL HO RB 6A 6C 6N 6M".split():
        s = w.line(m)
        if len(s.t):
            old = ago(s.adj, 126)
            up.append(by_row(w, s.t, np.where(np.isnan(old), np.nan, above(s.adj, old, s.sig))))
    n = np.isfinite(up).sum(axis=0)
    share = np.where(n >= 6, np.clip(3 * np.nansum(up, axis=0) / np.maximum(n, 1) - 1, 0, 1), np.nan)
    return table(w, ("ES", share, 1), ("ZN", 1 - share, 1))


# ---------------------------------------------------------------------------------------------------- those who have to trade
def earning(w: World):
    """Of the day two weekdays ahead: month, weekday of the month, weekdays still to come in it, number of the month."""
    day = shift(w.date, 2)
    month = month_of(day)
    return month, np.busday_count(month.astype("datetime64[D]"), day) + 1, X.left_in_month(day), month.astype(int) % 12 + 1


def race(w: World, months: int, z: np.ndarray, least: int) -> tuple[np.ndarray, np.ndarray]:
    """Moves since the start of the month (quarter) in deviations, and the same for the whole one before."""
    key, now, done = month_of(w.date).astype(int) // months, np.full(w.T, np.nan), np.full(w.T, np.nan)
    total, n, last = 0.0, 0, np.nan
    for t in range(w.T):
        if t and key[t] != key[t - 1]:
            total, n, last = 0.0, 0, total / ROOT(n) if n >= least else np.nan
        if np.isfinite(z[t]):
            total, n = total + z[t], n + 1
        now[t], done[t] = total / ROOT(n) if n else np.nan, last
    return now, done


def rebalance(w: World, every: int) -> np.ndarray:
    month, number, left, name = earning(w)
    now, done = race(w, 1, (w.z[:, w.find("ES")] - w.z[:, w.find("ZN")]) / ROOT(2), 10)
    first = np.where(month_of(w.date) == month, done, now)
    y = np.clip(np.where((left < 5) & (name % every == 0), -now, np.where((number <= 5) & ((name - 1) % every == 0), first, 0)), -2, 2)
    return table(w, ("ES", y, 1), ("ZN", -y, 1))


def rebalance_month(w):
    return rebalance(w, 1)


def rebalance_quarter(w):
    return rebalance(w, 3)


def index_fund_roll(w):
    number, goods = earning(w)[1], np.isin(w.p["cls"], COMMODITIES)
    return finished(w, np.where(goods, (number <= 9)[:, None].astype(float), np.nan))


def window_dressing(w):
    month, number, left, name = earning(w)
    same, y, out = month_of(w.date) == month, np.zeros((w.T, w.N)), np.full((w.T, w.N), np.nan)
    for j in range(w.N):
        now, done = race(w, 3, w.z[:, j], 40)
        y[:, j] = np.where((left < 5) & (name % 3 == 0), now, np.where((number <= 5) & (name % 3 == 1), np.where(same, -done, -now), 0))
    for g in sorted(set(w.p["cls"])):
        c = np.array(w.p["cls"]) == g
        x = np.where(w.live[:, c], y[:, c], np.nan)
        n = np.isfinite(x).sum(axis=1, keepdims=True)
        out[:, c] = np.where(n >= 3, x - np.nansum(x, axis=1, keepdims=True) / np.maximum(n, 1), np.nan)
    return finished(w, out)


def trend_fund_flow(w):
    return forecasts(w, lambda s, n: trend_units(s.cumz, 32) - ago(trend_units(s.cumz, 32), 5))


def stop_cascade(w):
    def signal(s, n):
        known, x, y, at, side = ago(trend_units(s.cumz, 32), 1), pd.Series(s.adj).rolling(20), np.full(n, np.nan), -99, 0
        low, high = ago(x.min(), 1), ago(x.max(), 1)
        for k in np.flatnonzero(np.isfinite(known)):
            if known[k] > 1 and above(low[k], s.adj[k], s.sig[k]):
                at, side = k, -1
            if known[k] < -1 and above(s.adj[k], high[k], s.sig[k]):
                at, side = k, 1
            y[k] = side if k - at < 10 else 0
        return y
    return forecasts(w, signal)


def volatility_fund_flow(w):
    return forecasts(w, lambda s, n: -np.log(ref.usable(s.sig) / ref.usable(ago(s.sig, 5))), ("EQUITY", "RATES"))


# ---------------------------------------------------------------------------------------------------- spreads
def distance(s: Line, n: int) -> np.ndarray:
    dev = std(s.cumz, n)
    return np.divide(s.cumz - sma(s.cumz, n), dev, out=np.full(len(dev), np.nan), where=dev > 0)


def spread_rev_10(w):
    return X.spreads(w, lambda s, _: np.clip(-distance(s, 10), -2, 2))


def spread_rev_250(w):
    return X.spreads(w, lambda s, _: np.clip(-distance(s, 250), -2, 2))


def spread_bands_60(w):
    def signal(s, _):
        z = distance(s, 60)
        y, pos, wait = np.full(len(z), np.nan), 0, False
        for k, v in enumerate(z):
            if np.isnan(v):
                pos = 0
                continue
            if pos * v >= 0 or abs(v) > 4:
                pos = 0
            wait = abs(v) > 4 or (wait and abs(v) >= 0.5)
            if pos == 0 and not wait and abs(v) > 2:
                pos = -np.sign(v)
            y[k] = pos
        return y
    return X.spreads(w, signal)


def spread_trend_8(w):
    return X.spreads(w, lambda s, _: np.clip(trend_units(s.cumz, 8), -2, 2))


def spread_trend_64(w):
    return X.spreads(w, lambda s, _: np.clip(trend_units(s.cumz, 64), -2, 2))


def spread_combo(w):
    """Two units at most of a quarter of the sum times the root of the four signals; one that is missing counts nothing."""
    def signal(s, ratio):
        x = np.array([X.spread_trend_32(s, ratio), X.spread_carry(s, ratio), X.spread_season(w.date[s.t], s), X.spread_value_3y(s, ratio)])
        return np.where(np.isfinite(x).any(axis=0), np.clip(np.nansum(x, axis=0) / 2, -2, 2), np.nan)
    return X.spreads(w, signal)


def computer_pairs(w):
    """Every 63 sessions the ten pairs of one group with the lowest test value below -3 over 756 days; in at two deviations, out at the average or at four."""
    out, known = np.zeros((w.T, w.N)), np.where(np.cumsum(w.ok, axis=0) > 41, w.cumz, np.nan)
    chosen, pos = [], []
    for t in range(756, w.T):
        if t % 63 == 0:
            found, use = [], [j for j in range(w.N) if w.live[t, j] and np.isfinite(known[t - 755, j])]
            for a, b in [(a, b) for a in use for b in use if a != b and w.p["cls"][a] == w.p["cls"][b]]:
                y, x = known[t - 755:t + 1, a], known[t - 755:t + 1, b]
                if np.var(x) <= 0:
                    continue
                beta = ((x - x.mean()) * (y - y.mean())).mean() / np.var(x)
                rest = y - y.mean() - beta * (x - x.mean())
                if not 0.2 < beta < 5:
                    continue
                step = np.diff(rest)
                Z = np.column_stack([rest[1:-1], step[:-1]])
                inv = np.linalg.pinv(Z.T @ Z)
                g = inv @ Z.T @ step[1:]
                noise = step[1:] - Z @ g
                test = g[0] / ROOT(noise @ noise / (len(noise) - 2) * inv[0, 0])
                if test < -3:
                    found.append((test, a, b, beta, y.mean() - beta * x.mean(), ROOT(rest @ rest / 754)))
            chosen = []
            for q in sorted(found):
                if len(chosen) < 10 and not any((q[1], q[2]) == (p[2], p[1]) for p in chosen):
                    chosen.append(q)
            pos = [0.0] * len(chosen)
        for i, (_, a, b, beta, mean, dev) in enumerate(chosen):
            if not (w.live[t, a] and w.live[t, b]):
                pos[i] = 0.0
                continue
            z = (known[t, a] - beta * known[t, b] - mean) / dev
            if pos[i]:
                pos[i] = 0.0 if z * pos[i] >= 0 or abs(z) > 4 else pos[i]
            elif 2 < abs(z) < 4:
                pos[i] = -np.sign(z)
            out[t, a] += pos[i] / ROOT(1 + beta**2)
            out[t, b] -= pos[i] * beta / ROOT(1 + beta**2)
    return np.where(w.live & (out != 0), out, np.nan)


RULES = {f.__name__: f for f in (
    oil_to_stocks, oil_to_bonds, copper_gold_to_bonds, exports_to_currency, dollar_to_commodities, yields_to_gold, corn_to_cattle, risk_currencies_to_stocks,
    credit_to_stocks, steep_curve_to_bonds, flight_to_bonds, neighbours_16, neighbours_64, stocks_bonds_gold, stocks_vix_hedge, stocks_vix_hedge_cheap, vx_carry,
    vx_roll_switch, vix_premium_to_stocks, vix_spike_to_stocks, bubble_ride, bubble_burst, crash_rebound, long_cycle, shortage, parabola_fade, calm_before_storm,
    breadth, rebalance_month, rebalance_quarter, index_fund_roll, window_dressing, trend_fund_flow, stop_cascade, volatility_fund_flow, spread_rev_10,
    spread_rev_250, spread_bands_60, spread_trend_8, spread_trend_64, spread_combo, computer_pairs)}
