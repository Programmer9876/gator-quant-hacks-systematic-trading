"""
cross_reference.py -- the strategies across markets once more in plain numpy, to catch mistakes in either version.

Written from the texts of cross.hpp, sim.hpp, README.md and the one-line description of every rule; src/cme/reference.py gives
volatility and live markets. A table of positions holds units of risk, T days x N markets: 1 = a daily profit of the size that
"one unit" stands for in sim.hpp, NaN = not held because the market is not live. tests/test_cross_reference.py compares with the
engine. Use the engine for research and this file only to check it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.cme import reference as ref

YEAR = 252
AGE = 5                         # sessions for which a signal outlives its last quote


# ---------------------------------------------------------------------------------------------------- the simulator
def simulate_direct(panel: dict, table: np.ndarray, lag: int = 1, buffer: float = 0.10, cost_mult: float = 1.0,
                    capital: float = 10e6, vol_target: float = 0.10, first: int = 0) -> ref.Result:
    """Trade a table of positions (10 = one unit). As reference.simulate, but nothing is shared out by risk group."""
    ok, chg, roll, mult = panel["ok"] == 1, panel["chg"], panel["roll"] == 1, panel["mult"]
    T, N = chg.shape
    sig = ref.volatility(panel)
    active = ref.live(panel, sig) & np.isfinite(table)
    one = np.where(active, capital * vol_target / np.sqrt(YEAR) / (mult * ref.usable(sig)), 0.0)    # contracts of one unit
    units = np.where(active, np.clip(table, -500, 500) / 10, 0.0)
    unit = units * one
    scale = scale_direct(panel, unit, lag, capital, vol_target)
    usual = usual_size(units, active)
    dearer = ref.era(panel) * cost_mult
    trade_cost, roll_cost = panel["fee"] + panel["hs"] * mult, 2 * panel["fee"] + panel["hs"] * mult
    gain, paid, held, pos = np.zeros((T, N)), np.zeros((T, N)), np.zeros((T, N)), np.zeros(N)
    for s in range(first, T):
        gain[s] = pos * mult * chg[s] / capital
        old, k = pos, s - lag
        if k >= 0:
            want, room = unit[k] * scale[k], buffer * np.minimum(1.0, usual[k]) * one[k] * scale[k]
            pos = np.where(ok[s], np.clip(old, want - room, want + room), old)
        paid[s] = (np.abs(pos - old) * trade_cost + roll[s] * np.abs(pos) * roll_cost) * dearer[s] / capital
        held[s] = pos
    net = gain - paid
    return ref.Result(net.sum(axis=1), gain.sum(axis=1), paid.sum(axis=1), net, held, 0.0)


def usual_size(units: np.ndarray, active: np.ndarray) -> np.ndarray:
    """The usual position of a market in units: past average size over the days with a position. Engine's choice: halflife 126."""
    q, size, n, out = 0.5 ** (1 / 126), np.zeros(units.shape[1]), np.zeros(units.shape[1]), np.zeros(units.shape)
    for t in range(len(units)):
        on = units[t] != 0
        size, n = np.where(on, q * size + np.abs(units[t]), size), np.where(on, q * n + 1, n)
        out[t] = np.where(active[t] & (n > 0), size / np.maximum(n, 1), 0.0)
    return out


def scale_direct(panel: dict, unit: np.ndarray, lag: int, capital: float, vol_target: float) -> np.ndarray:
    """As reference.risk_scale, from the first day on. Engine's choice: as if 30 days had shown exactly the wanted risk."""
    q, day = 0.5 ** (1 / 126), vol_target / np.sqrt(YEAR)
    num, den, scale = 30 * day ** 2, 30.0, np.zeros(len(unit))
    for t in range(len(unit)):
        k = t - 1 - lag
        if k >= 0 and np.any(unit[k] != 0):
            num, den = q * num + (np.sum(unit[k] * panel["mult"] * panel["chg"][t]) / capital) ** 2, q * den + 1
        scale[t] = min(8.0, day / np.sqrt(num / den))
    return scale


# ---------------------------------------------------------------------------------------------------- markets, baskets
@dataclass
class Line:
    """A market or basket without its gaps: entry k is the k-th day with a quote, row t[k]."""
    t: np.ndarray
    price: np.ndarray
    adj: np.ndarray
    chg: np.ndarray
    sig: np.ndarray
    z: np.ndarray
    cumz: np.ndarray
    carry: np.ndarray           # yearly roll yield / yearly volatility, limited to -5 .. +5


class World:
    """A panel with the numbers that every rule needs."""
    def __init__(self, panel: dict):
        self.p = panel
        self.sig = ref.volatility(panel)
        self.live = ref.live(panel, self.sig)
        self.z, self.cumz = ref.scaled_moves(panel, self.sig)
        self.ok = panel["ok"] == 1
        self.T, self.N = self.ok.shape
        self.baskets: dict[str, Basket] = {}                        # the spreads, once for all signals
        self.date = pd.DatetimeIndex(panel["dates"]).values.astype("datetime64[D]")

    def find(self, sym: str) -> int:
        return self.p["sym"].index(sym) if sym in self.p["sym"] else -1

    def line(self, sym: str) -> Line:
        j = self.find(sym)
        t = np.flatnonzero(self.ok[:, j]) if j >= 0 else np.zeros(0, int)
        if j < 0:
            return Line(t, *[np.zeros(0)] * 7)
        price, chg, sig = self.p["price"][t, j], self.p["chg"][t, j], self.sig[t, j]
        carry = np.clip(self.p["carry"][t, j] / (ref.usable(sig) * np.sqrt(YEAR)), -5, 5)
        return Line(t, price, price[0] + np.cumsum(chg) if len(t) else price, chg, sig, self.z[t, j], self.cumz[t, j], carry)


@dataclass
class Basket:
    leg: list[int]
    s: Line
    n: np.ndarray               # contracts of every leg in one basket, entries x legs


def make_basket(w: World, legs: list[str], weight: list[float], ratio: str) -> Basket:
    """ratio: contracts, value (the same dollars) or risk (the same volatility)."""
    j = [w.find(s) for s in legs]
    if min(j) < 0:
        return Basket([], Line(np.zeros(0, int), *[np.zeros(0)] * 7), np.zeros((0, len(legs))))
    whole = w.ok[:, j] & np.isfinite(ref.usable(w.sig[:, j]))
    if ratio == "value":                                            # no such thing as the same dollars at a price of 0 or less
        whole &= w.p["price"][:, j] > 0
    t = np.flatnonzero(whole.all(axis=1))
    if not len(t):                                                  # the legs were never quoted together
        return Basket([], Line(t, *[np.zeros(0)] * 7), np.zeros((0, len(legs))))
    mult, price, sig = w.p["mult"][j], w.p["price"][np.ix_(t, j)], w.sig[np.ix_(t, j)]
    one = {"contracts": np.ones(price.shape), "value": 1 / (mult * price), "risk": 1 / (mult * sig)}[ratio]
    n = np.array(weight) * one
    moved = np.add.reduceat(w.p["chg"][:t[-1] + 1, j], np.r_[0, t[:-1] + 1], axis=0)[1:]             # exactly 0 while nothing moves
    chg = np.r_[0.0, (n[:-1] * mult * moved).sum(axis=1)]
    alone = {"ok": np.ones((len(t), 1)), "chg": chg[:, None]}
    vol = ref.volatility(alone)
    z, cumz = ref.scaled_moves(alone, vol)
    roll = np.column_stack([on_quotes(w.ok[:, i], w.p["carry"][:, i])[t] for i in j])
    carry = np.clip((n * mult * roll).sum(axis=1) / (ref.usable(vol[:, 0]) * np.sqrt(YEAR)), -5, 5)
    return Basket(j, Line(t, (n * mult * price).sum(axis=1), np.cumsum(chg), chg, vol[:, 0], z[:, 0], cumz[:, 0], carry), n)


def on_quotes(ok: np.ndarray, x: np.ndarray) -> np.ndarray:
    """A roll yield counts until the next one, for 130 quotes of its market at most."""
    rows = np.flatnonzero(ok)
    out = np.full(len(x), np.nan)
    out[rows] = pd.Series(x[rows]).ffill(limit=130)
    return out


class Book:
    """Collects positions in units of risk. Engine's choice: 0 and missing both mean out of the market, without a rest."""
    def __init__(self, w: World):
        self.w, self.o = w, np.zeros((w.T, w.N))

    def market(self, sym: str, want, share: float = 1.0) -> None:
        j = self.w.find(sym)
        if j >= 0:
            self.o[:, j] += share * np.nan_to_num(np.broadcast_to(want, self.w.T))

    def basket(self, b: Basket, want: np.ndarray, share: float = 1.0, slack: float = 0.25) -> None:
        """The contracts stay until the wanted size is more than `slack` units away from the size held or changes its side.
        Engine's choice: nothing is held while a leg is not live, or longer than AGE sessions after the last day with all legs."""
        if not b.leg:
            return
        w, mult = self.w, self.w.p["mult"][b.leg]
        baskets, held, all_days = 0.0, np.zeros(len(b.leg)), np.zeros((w.T, len(b.leg)))
        fine = np.isfinite(want) & (b.s.sig > 0) & w.live[np.ix_(b.s.t, b.leg)].all(axis=1)
        for k, a in enumerate(b.s.t):
            goal, now = float(want[k]) if fine[k] else 0.0, baskets * np.nan_to_num(b.s.sig[k])
            if goal == 0:
                baskets, held = 0.0, np.zeros(len(b.leg))
            elif abs(goal - now) > slack or np.sign(goal) != np.sign(now):
                baskets = goal / b.s.sig[k]
                held = baskets * b.n[k]
            end = min(a + AGE + 1, b.s.t[k + 1] if k + 1 < len(b.s.t) else w.T)
            all_days[a:end] = held
        self.o[:, b.leg] += share * all_days * mult * np.nan_to_num(w.sig[:, b.leg])

    def table(self) -> np.ndarray:
        return np.where(self.w.live & (self.o != 0), np.clip(self.o, -50, 50), np.nan)


def by_row(w: World, t: np.ndarray, y: np.ndarray, age: int = AGE) -> np.ndarray:
    """A signal of a market's own days on the rows of the panel, kept for at most `age` sessions."""
    out = np.full(w.T, np.nan)
    for k, a in enumerate(t):
        out[a:min(a + age + 1, t[k + 1] if k + 1 < len(t) else w.T)] = y[k]
    return out


# ---------------------------------------------------------------------------------------------------- calendar
def shift(date: np.ndarray, n: int) -> np.ndarray:
    """The n-th weekday after a date."""
    return np.busday_offset(date, n, roll="backward")


def month_of(d: np.ndarray) -> np.ndarray:
    return d.astype("datetime64[M]")


def left_in_month(d: np.ndarray) -> np.ndarray:
    """Weekdays of the month that come after d."""
    return np.busday_count(d + np.timedelta64(1, "D"), (month_of(d) + np.timedelta64(1, "M")).astype("datetime64[D]"))


def third_friday(d: np.ndarray) -> np.ndarray:
    return np.busday_offset(month_of(d).astype("datetime64[D]"), 2, roll="forward", weekmask="Fri")


# ---------------------------------------------------------------------------------------------------- the rules
STOCKS = ("ES", "NQ", "YM", "RTY")


def on(where: np.ndarray, size: float = 1.0) -> np.ndarray:
    return np.where(where, size, 0.0)


def each(b: Book, markets, want, share: float | None = None) -> None:
    """The same position in several markets, one unit in all."""
    for m in markets:
        b.market(m, want, share or 1 / len(markets))


def bond_month_end(w, b):
    each(b, ("ZN", "ZB"), on(left_in_month(shift(w.date, 2)) < 5))


def treasury_auction(w, b):
    earn = shift(w.date, 2)
    second = np.busday_offset(month_of(earn).astype("datetime64[D]"), 1, roll="forward", weekmask="Wed")
    gap, year, month = np.busday_count(second, earn), earn.astype("datetime64[Y]").astype(int) + 1970, month_of(earn).astype(int) % 12 + 1
    new = (year >= 2009) | np.isin(month, (2, 5, 8, 11))            # engine's choice: once a quarter until 2008, then every month
    each(b, ("ZN", "ZB"), on(new & (gap >= -4) & (gap <= 0), -1.0) + on(new & (gap >= 1) & (gap <= 5)))


def fed_day(w, b):
    each(b, STOCKS, on(np.isin(shift(w.date, 2), FED)))


def fed_weeks(w, b):
    """Engine's choice: a week starts on the day before the weekday of the meeting; week 6 is the last one."""
    earn = shift(w.date, 2)
    k = np.searchsorted(FED, shift(earn, 1), side="right") - 1
    days = np.busday_count(FED[np.maximum(k, 0)], earn)
    days = np.where(FED[np.maximum(k, 0)] > earn, -1, days)
    each(b, STOCKS, on((k >= 0) & ((days + 1) // 5 % 2 == 0) & (days < 34)))


def expiry_week(w, b):
    earn = shift(w.date, 2)
    gap = np.busday_count(earn, third_friday(earn))
    each(b, STOCKS, on((gap >= 0) & (gap < 5)))


def expiry_hangover(w, b):
    earn = shift(w.date, 2)
    gap = np.busday_count(third_friday(earn), earn)
    each(b, STOCKS, on((gap >= 1) & (gap <= 5), -1.0))


def small_january(w, b):
    earn = shift(w.date, 2)
    month, day = month_of(earn).astype(int) % 12 + 1, (earn - month_of(earn).astype("datetime64[D]")).astype(int) + 1
    season = ((month == 12) & (day >= 18)) | ((month == 1) & (day <= 12))
    for small in ("RTY", "EMD"):
        k = make_basket(w, [small, "ES"], [1, -1], "value")
        b.basket(k, on(season[k.s.t]), 0.5)


def stocks_and_bonds(w, b):
    each(b, ("ES", "ZN"), 1.0)


def vx_short(w, b):
    b.market("VX", -1.0)


def level(w: World, sym: str) -> np.ndarray:
    s = w.line(sym)
    return by_row(w, s.t, s.price)


def vix_curve_to_stocks(w, b):
    v, q = level(w, "_VIX"), level(w, "_VIX3M")
    b.market("ES", np.where(np.isfinite(v + q), np.where(v < q, 1.0, -1.0), np.nan))


def vx_calm_only(w, b):
    """Engine's choice: "below" means below 0.95 times the brother."""
    v, q = level(w, "_VIX"), level(w, "_VIX3M")
    b.market("VX", on((v < 0.95 * q) & (v < 25), -1.0))


def vx_roll_switch(w: World) -> np.ndarray:
    """Short below -0.10 points a day, long above 0.10, out inside 0.05. A roll yield counts for ten quotes."""
    s = w.line("VX")
    a_day = pd.Series(w.p["carry"][s.t, w.find("VX")] / YEAR).ffill(limit=10).to_numpy() if len(s.t) else s.price
    r, pos, out = by_row(w, s.t, a_day), 0, np.zeros(w.T)
    for t in range(w.T):
        x = r[t]
        if np.isnan(x):
            pos = 0
        elif abs(x) > 0.10:
            pos = np.sign(x)
        elif pos * x < 0.05:
            pos = 0
        out[t] = pos
    return out


def past_correlation(x: np.ndarray, y: np.ndarray, halflife: float, cap: float = 8.0) -> np.ndarray:
    """Of two series of scaled moves (mean 0), over the days on which both moved, 60 at least; kept on other days."""
    x, y = np.clip(x, -cap, cap), np.clip(y, -cap, cap)
    both, q = np.isfinite(x) & np.isfinite(y), 0.5 ** (1 / halflife)
    out, xy, xx, yy, n = np.full(len(x), np.nan), 0.0, 0.0, 0.0, 0
    for t in range(len(x)):
        if both[t]:
            xy, xx, yy, n = q * xy + x[t] * y[t], q * xx + x[t] ** 2, q * yy + y[t] ** 2, n + 1
        if n >= 60 and xx > 0 and yy > 0:
            out[t] = xy / np.sqrt(xx * yy)
    return out


def vx_roll_hedged(w, b):
    x = vx_roll_switch(w)
    b.market("VX", x)
    b.market("ES", -x * past_correlation(w.z[:, w.find("VX")], w.z[:, w.find("ES")], 60))


def recession_switch(w, b):
    ten, bill, s = level(w, "_TNX"), level(w, "_IRX"), w.line("ES")
    lately = pd.Series(ten < bill).rolling(379, min_periods=1).max().to_numpy() > 0       # today and 378 sessions before
    mean = pd.Series(s.adj).rolling(200).mean().to_numpy()
    up = by_row(w, s.t, np.where(np.isnan(mean), np.nan, s.adj > mean))
    b.market("ES", on(~np.isnan(up) & ~(lately & (up == 0))))
    b.market("ZF", on(lately & (up == 0)))


def credit_cycle(w, b):
    """Engine's choice: "beat" means that the ratio of the two stands above its average of 200 sessions."""
    x = pd.Series(np.log(level(w, "_HYG") / level(w, "_IEF")))
    mean = x.rolling(200).mean()
    b.market("ES", on(x > mean))
    b.market("ZF", on(x <= mean))


def hedged(w: World, forecast: np.ndarray) -> np.ndarray:
    """A finished forecast table as positions; the S&P holds only what takes out the past co-movement of the rest (halflife 125).
    Engine's choice: moves count up to four standard deviations in these correlations."""
    h = w.find("ES")
    x = ref.risk_shares(w.live & np.isfinite(forecast), w.p["cls"]) * np.nan_to_num(forecast) / 10
    x[:, h] = 0.0
    beta = sum(x[:, j] * np.nan_to_num(past_correlation(w.z[:, j], w.z[:, h], 125, 4.0)) for j in range(w.N) if (x[:, j] != 0).any())
    x[~np.isfinite(forecast)] = np.nan
    x[:, h] = -beta
    x[~w.live[:, h]] = np.nan
    return np.where(w.live, x, np.nan)


# ---------------------------------------------------------------------------------------------------- spreads
def trend_units(path: np.ndarray, fast: int) -> np.ndarray:
    """Fast minus slow average (4 x fast) of a path in standard deviations, average size 1 for a random walk."""
    ok = np.ones((len(path), 1), bool)
    gap = (ref.average_over_quotes(path[:, None], ok, fast) - ref.average_over_quotes(path[:, None], ok, 4 * fast))[:, 0]
    return np.where(np.cumsum(np.isfinite(path)) >= 4 * fast, gap * 0.375 * np.sqrt(16 / fast), np.nan)


def spread_trend_32(s: Line, ratio: str) -> np.ndarray:
    return np.clip(trend_units(s.cumz, 32), -2, 2)


def spread_carry(s: Line, ratio: str) -> np.ndarray:
    x = pd.Series(s.carry).ffill(limit=130).to_numpy()
    y = ref.average_over_quotes(x[:, None], np.ones((len(x), 1), bool), 20)[:, 0]
    return np.where(np.isnan(x), np.nan, np.clip(2 * y, -2, 2))


def windows(x, n: int) -> np.ndarray:
    """The last n numbers at every row; missing before there are n. (pandas carries rounding errors along from row to row.)"""
    if not len(x):
        return np.empty((0, n))
    return np.lib.stride_tricks.sliding_window_view(np.r_[np.full(n - 1, np.nan), np.asarray(x, float)], n)


def sma(x, n: int) -> np.ndarray:
    return windows(x, n).mean(axis=1)


def std(x, n: int) -> np.ndarray:
    """0 while the numbers stand still: what is left then is rounding."""
    v = windows(x, n)
    s = v.std(axis=1, ddof=1)
    return np.where(s <= 1e-12 * np.abs(v).max(axis=1), 0.0, s)


def distance(x: np.ndarray, n: int) -> np.ndarray:
    """From the average of the last n numbers, in their standard deviations."""
    dev = std(x, n)
    return np.divide(x - sma(x, n), dev, out=np.full(len(dev), np.nan), where=dev > 0)


def spread_rev_60(s: Line, ratio: str) -> np.ndarray:
    return np.clip(-distance(s.cumz, 60), -2, 2)


def spread_value_3y(s: Line, ratio: str) -> np.ndarray:
    """Engine's choice: a margin by its value in dollars, a ratio by its path; nothing where the legs have equal risk."""
    if ratio == "risk":
        return np.full(len(s.t), np.nan)
    x, y = s.price if ratio == "contracts" else s.cumz, np.full(len(s.t), np.nan)
    for k in range(755, len(x)):
        before = x[k - 755:k]
        y[k] = 1 - 2 * ((before < x[k]).sum() + 0.5 * (before == x[k]).sum()) / 755
    return 2 * y


def spread_season(date: np.ndarray, s: Line) -> np.ndarray:
    """The calendar month of two weekdays ahead in earlier years: t-value of its moves / 1.5. Engine's choice: a month counts with 15 moves."""
    month, ahead = month_of(date), month_of(shift(date, 2)).astype(int) % 12
    moved = pd.Series(s.z).groupby(month).agg(["sum", "count"])         # by year and month, so a long rest never joins two years
    ends = np.r_[moved.index.to_numpy().astype("datetime64[M]")[1:], np.datetime64("9999-01")]     # a month is known when the next one with a quote begins
    y = np.full(len(date), np.nan)
    good, of = moved["count"].to_numpy() >= 15, moved.index.to_numpy().astype("datetime64[M]").astype(int) % 12
    for k in range(len(date)):
        x = moved["sum"].to_numpy()[good & (ends <= month[k]) & (of == ahead[k])]
        if len(x) >= 5 and x.std() > 0:
            y[k] = np.clip(x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) / 1.5, -2, 2)
    return y


def spreads(w: World, signal) -> np.ndarray:
    b, groups = Book(w), [g for _, g, *_ in SPREADS]
    part = np.array([1 / np.sqrt(groups.count(g)) for g in groups])
    for (legs, _, weight, ratio), share in zip(SPREADS, part / part.sum()):
        if legs not in w.baskets:
            w.baskets[legs] = make_basket(w, legs.split(), weight, ratio)
        k = w.baskets[legs]
        b.basket(k, signal(k.s, ratio), share)
    return b.table()


C, V, R = "contracts", "value", "risk"
SPREADS = [("CL RB HO", "ENERGY", [-3, 2, 1], C), ("HO RB", "ENERGY", [1, -1], C), ("NG HO", "ENERGY", [1, -1], R)] + [
    ("ZS ZM ZL", "GRAINS", [-10, 11, 9], C), ("ZW ZC", "GRAINS", [1, -1], C), ("KE ZW", "GRAINS", [1, -1], C)] + [
    (x, "GRAINS", [1, -1], V) for x in ("ZS ZC", "ZO ZC", "ZM ZL")] + [
    (x, "METALS", [1, -1], V) for x in ("GC SI", "PL GC", "PA PL", "HG GC")] + [
    ("ZT ZN", "RATES", [1, -1], R), ("ZF ZB", "RATES", [1, -1], R), ("ZT ZF ZN", "RATES", [1, -2, 1], R), ("ZF ZN ZB", "RATES", [1, -2, 1], R),
    ("SR3 ZT", "RATES", [1, -1], R)] + [(f"{x} ES", "EQUITY", [1, -1], V) for x in ("RTY", "EMD", "NQ", "YM")] + [
    (x, "FX", [1, -1], V) for x in ("6A 6N", "6E 6S", "6E 6B", "6A 6C")] + [
    ("LE GF ZC", "MEATS", [8, -4, -3], C), ("HE LE", "MEATS", [1, -1], V), ("ES ZN", "MIXED", [1, -1], R), ("CL GC", "MIXED", [1, -1], V),
    ("6C CL", "MIXED", [1, -1], R), ("6A HG", "MIXED", [1, -1], R), ("GC ZB", "MIXED", [1, -1], R)]

RULES = {f.__name__: f for f in (bond_month_end, treasury_auction, fed_day, fed_weeks, expiry_week, expiry_hangover, small_january,
                                 stocks_and_bonds, vx_short, vix_curve_to_stocks, vx_calm_only, vx_roll_hedged, recession_switch, credit_cycle)}
SIGNALS = {f.__name__: f for f in (spread_trend_32, spread_carry, spread_rev_60, spread_value_3y)}


def rule(w: World, name: str) -> np.ndarray:
    """Units of risk after every day."""
    if name == "spread_season":
        return spreads(w, lambda s, _: spread_season(w.date[s.t], s))
    if name in SIGNALS:
        return spreads(w, SIGNALS[name])
    b = Book(w)
    RULES[name](w, b)
    return b.table()


# Scheduled decisions of the Federal Reserve, 1994-2026: month and day of the announcement. 2020 has seven: the one of 18 March was given up.
FED = np.sort(np.array([f"{y}-{d[:2]}-{d[2:]}" for y, days in {
    1994: "0204 0322 0517 0706 0816 0927 1115 1220", 1995: "0201 0328 0523 0706 0822 0926 1115 1219",
    1996: "0131 0326 0521 0703 0820 0924 1113 1217", 1997: "0205 0325 0520 0702 0819 0930 1112 1216",
    1998: "0204 0331 0519 0701 0818 0929 1117 1222", 1999: "0203 0330 0518 0630 0824 1005 1116 1221",
    2000: "0202 0321 0516 0628 0822 1003 1115 1219", 2001: "0131 0320 0515 0627 0821 1002 1106 1211",
    2002: "0130 0319 0507 0626 0813 0924 1106 1210", 2003: "0129 0318 0506 0625 0812 0916 1028 1209",
    2004: "0128 0316 0504 0630 0810 0921 1110 1214", 2005: "0202 0322 0503 0630 0809 0920 1101 1213",
    2006: "0131 0328 0510 0629 0808 0920 1025 1212", 2007: "0131 0321 0509 0628 0807 0918 1031 1211",
    2008: "0130 0318 0430 0625 0805 0916 1029 1216", 2009: "0128 0318 0429 0624 0812 0923 1104 1216",
    2010: "0127 0316 0428 0623 0810 0921 1103 1214", 2011: "0126 0315 0427 0622 0809 0921 1102 1213",
    2012: "0125 0313 0425 0620 0801 0913 1024 1212", 2013: "0130 0320 0501 0619 0731 0918 1030 1218",
    2014: "0129 0319 0430 0618 0730 0917 1029 1217", 2015: "0128 0318 0429 0617 0729 0917 1028 1216",
    2016: "0127 0316 0427 0615 0727 0921 1102 1214", 2017: "0201 0315 0503 0614 0726 0920 1101 1213",
    2018: "0131 0321 0502 0613 0801 0926 1108 1219", 2019: "0130 0320 0501 0619 0731 0918 1030 1211",
    2020: "0129 0429 0610 0729 0916 1105 1216", 2021: "0127 0317 0428 0616 0728 0922 1103 1215",
    2022: "0126 0316 0504 0615 0727 0921 1102 1214", 2023: "0201 0322 0503 0614 0726 0920 1101 1213",
    2024: "0131 0320 0501 0612 0731 0918 1107 1218", 2025: "0129 0319 0507 0618 0730 0917 1029 1210",
    2026: "0128 0318 0429 0617 0729 0916 1028 1209"}.items() for d in days.split()], dtype="datetime64[D]"))
