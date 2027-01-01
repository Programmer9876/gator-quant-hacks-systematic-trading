"""
hourly.py -- medium frequency: positions held from one hour to a few days, decided on hourly bars.

    python -m src.cme.hourly_bars download    # Yahoo's hourly bars (the development part only)
    python -m src.cme.alpha.hourly                  # both data sets, all variants -> results/cme/alpha/hourly.csv and the verdict
    python -m src.cme.alpha.hourly confirm          # the two that passed, on hours of 2009 to 2013 that no rule had seen

Prices, clocks, rolls, costs and the simulator: hourly_bars.py. Every number used at a moment of the grid is known at that moment; the trade is made at the
NEXT moment. "10 to 16" below = bought at the price of 10:00 New York time, decided at 9:00, sold at 16:00, decided at 15:00. z = move in units of a day's
volatility. Each variant holds its markets at equal risk and is brought to 10% volatility a year by what was known two days before.

FIRST LIST (rules, settings and signs written before any result was seen; the sources are published papers unless marked "own")
  night_stocks, night_stocks_europe   long stocks 16 to 10 / 0 to 4: dealers unload overnight what they had to take at the close (Boyarchenko, Larsen, Whelan)
  fx_home, fx_us_hours     a currency falls in the working hours of its own country and rises in America's: firms buy foreign money by day (Breedon, Ranaldo)
  metals_night             gold and silver long 16 to 8, short 8 to 13
  bonds_month_end(2)       long bonds 10 to 16 on the last (two) day(s) of the month: index funds must lengthen
  pre_fomc                 long stocks from 14:00 the day before to 14:00 on the day of a Fed decision (Lucca, Moench)
  post_fomc                with the first hour's move after the decision, 16 to 16 the next day, stocks, bonds and currencies
  jobs_follow              first Friday: with the move from 8 to 9, 10 to 16, financial markets and metals
  oil_stocks_follow        Wednesday: with the move of oil from 10 to 11, 12 to 15
  late, late_half, late_one    with the move since yesterday 16 up to 14, 15 to 17; the same only if |z| > 0.5 / 1 (Gao and others; Baltussen and others)
  fade_night, _xs          against the move 16 to 9, 10 to 16; the same against the group's average (overnight-intraday reversal)
  fade_day, _xs            against the move 10 to 15, 16 to 10
  night_after_fall         long stocks 16 to 10 after a day session that fell by more than half a day's volatility
  part_20, part_60, part_250   night and day each go on as they were on average in the last n days, market by market (Lou, Polk, Skouras; Heston and others)
  trend_1, trend_3, trend_10   with the move of the last 1, 3, 10 days, looked at twice a day (9 and 15)
  europe_leads             stocks 10 to 16 with what German shares did from 4 to 9 more than American futures
  oil_leads_cad            Canadian dollar 10 to 16 with what oil did since 17:00 more than the currency
  bonds_lead_stocks        stocks 10 to 16 with the move of bonds from 17 to 9
  catch_up, catch_up_day   a market that fell behind its group since yesterday follows: 16 to 16 / 10 to 16 (own)
  breakout                 at 11 outside the range of 22 to 10: with it until 16
  fade_asia                a move of more than 0.75 z from 17 to 4 comes back 5 to 11: few traders were there (own)

SECOND LIST (written after the first one was seen: a round trip costs 2.5 to 6% of a day's volatility, every hourly effect was smaller than that. So: act only on
large moves, hold longer, or read something slow out of the hours. Signs again fixed before the test; it is a second look at the same years and counts as such.)
  breakout_night, breakout_3   like breakout, held to 16 of the next day / for three days (each day's trade is a third)
  breakout_yesterday       at 10, 12 or 14 outside yesterday's range (17 to 17): with it to 16 of the next day
  late_cheap               late_one only where a round trip costs less than 3.5% of a day's volatility
  fade_close, fade_close_half   against a move from 14 to 16 of more than 0.25 / 0.5 z, 17 to 5: pressure at the close comes back at night (Baltussen, Da, Soebhag)
  shock_follow_3, _4       a bar between 8 and 14 that moves 3 / 4 times its usual size for that hour: with it to 16 of the next day (slow digestion of news)
  shock_fade_3, _4         the same between 17 and 7: against it to 16
  good_vol_5, 20, _xs      hours that rise bring more of the variance than hours that fall = the good news is paid for already: against it, a week
                           (Bollerslev, Li, Zhao); _xs: against the average of the group
  skew_20, _xs             the same with the third moment of the hourly moves (Amaya and others)
  tug_20, _xs              nights up and days down again and again, more than the other way round: long, a week (Akbas and others)
  smooth_10, smooth_40     trend of 10 / 40 days only as far as the way there was straight, hour by hour (frog in the pan: Da, Gurun, Warachka)
  gap_3, gap_10            a market more than 1 z a day^0.5 away from its group over 3 / 10 days comes back: in at 1, out at 0.3
  rebalance                last three days of the month: funds sell what did better this month, stocks or bonds (Harvey, Mazzoleni, Melone); rebalance_day: only 10 to 16

CONFIRMATION (written after both lists were seen, before any number of the years 2009 to 2013 was computed)
  About half of the files have hourly rows from 2009 to 2012 on. No rule above was looked at in those years. Of 56 variants only breakout_3 (t 3.2; 3.1 on the repaired bars) and rebalance
  (t 2.6) passed the bar of 2.5 in 2014 to 2018. Each is run once, unchanged, on 2009 to 2013. It is confirmed if the net Sharpe ratio is above 0.5 and stays
  above zero with double cost. Not confirmed = no candidate, whatever 2014 to 2018 say.

RESULT: nothing found. 56 variants. One round trip costs 2.5 to 6% of a day's volatility, and hardly any hourly effect is that large: before costs late momentum,
nights in stocks and nights after a push at the close look as published, after costs they lose. Of the two that passed in 2014 to 2018, breakout_3 lost in 2010 to
2013 (net Sharpe -0.6), and in 2014 to 2018 it worked only when decided at 10 to 12, not at 8, 9, 14 or 15. rebalance had 0.4 there, 0.3 with double cost: below the
mark, but with the right sign in all three samples. The same idea on daily closes from 1998 to 2013 earned nothing (0.05). It belongs to a topic with daily data.
Yahoo's hourly bars reach back two years from the day of the download: only ten months before the locked part, too few to prove or refute anything.
REPEATED on the repaired code and data (2014 to 2018 and 2009 to 2013; the Yahoo part needs bars after 2018 and was not repeated): breakout_3 Sharpe 1.40, halves 1.07
and 1.78, t 3.1 (before 1.44 and 3.2: night rows that only repeat the close of 23:00 are no longer taken for prices), 0.82 at double cost, 1.22 an hour later;
rebalance 1.01, t 2.6, 0.93, 0.88. In 2009 to 2013 again -0.6 and 0.4. The look-ahead test now sees the positions too: nothing found at the ends 2015-08-20,
2015-12-15, 2016-06-29, 2018-02-02; shorter data change nothing.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from src.cme import alpha_lab as lab
from src.cme import hourly_bars as B
from src.cme.data import DEV_END

SLOTS = B.SLOTS
GROUP = {"stocks": ["ES", "NQ", "YM", "RTY", "EMD"], "bonds": ["ZF", "ZN", "TN", "ZB", "UB"], "fx": ["6A", "6B", "6C", "6E", "6J", "6S", "6N"],
         "metals": ["GC", "SI", "PL", "HG"], "energy": ["CL", "RB", "HO", "NG"], "grains": ["ZW", "KE", "ZS", "ZM"], "meats": ["LE", "HE"]}
FED = pd.DatetimeIndex("""2014-01-29 2014-03-19 2014-04-30 2014-06-18 2014-07-30 2014-09-17 2014-10-29 2014-12-17 2015-01-28 2015-03-18 2015-04-29 2015-06-17 2015-07-29 2015-09-17
2015-10-28 2015-12-16 2016-01-27 2016-03-16 2016-04-27 2016-06-15 2016-07-27 2016-09-21 2016-11-02 2016-12-14 2017-02-01 2017-03-15 2017-05-03 2017-06-14 2017-07-26 2017-09-20
2017-11-01 2017-12-13 2018-01-31 2018-03-21 2018-05-02 2018-06-13 2018-08-01 2018-09-26 2018-11-08 2018-12-19 2019-01-30 2019-03-20 2019-05-01 2019-06-19 2019-07-31 2019-09-18
2019-10-30 2019-12-11 2020-01-29 2020-04-29 2020-06-10 2020-07-29 2020-09-16 2020-11-05 2020-12-16 2021-01-27 2021-03-17 2021-04-28 2021-06-16 2021-07-28 2021-09-22 2021-11-03
2021-12-15 2022-01-26 2022-03-16 2022-05-04 2022-06-15 2022-07-27 2022-09-21 2022-11-02 2022-12-14 2023-02-01 2023-03-22 2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01
2023-12-13 2024-01-31 2024-03-20 2024-05-01 2024-06-12 2024-07-31 2024-09-18 2024-11-07 2024-12-18 2025-01-29 2025-03-19 2025-05-07 2025-06-18 2025-07-30 2025-09-17 2025-10-29""".split())
CANDIDATES: dict[str, str] = {}


class Day:
    """What the rules may look at, and how they say what they want."""

    def __init__(self, g: dict):
        self.g, self.days, self.sym = g, g["days"], g["sym"]
        T, S, N = g["r"].shape
        self.shape = (T, S, N)
        self.level = np.cumsum(g["r"].reshape(T * S, N), axis=0)
        self.ends = pd.Series(self.days, self.days)

    def at(self, slot: int, back: int = 0) -> np.ndarray:
        """Level at a slot, `back` days ago."""
        T, S, N = self.shape
        x = self.level.reshape(T, S, N)[:, SLOTS.index(slot)]
        return np.vstack([np.full((back, N), np.nan), x[:T - back]]) if back else x

    def z(self, a: int, b: int, back: int = 0) -> np.ndarray:
        """Move from slot a (`back` days ago) to slot b of this day, in units of the day's volatility known yesterday. Missing where the market is not known yet."""
        with np.errstate(invalid="ignore", divide="ignore"):
            return (self.at(b) - self.at(a, back)) / self.g["vol"]

    def cols(self, *groups: str) -> np.ndarray:
        names = [s for k in groups for s in GROUP.get(k, [k])]
        return np.array([s in names for s in self.sym])

    def of(self, sym: str, x: np.ndarray) -> np.ndarray:
        return x[:, [self.sym.index(sym)]]

    def hold(self, value, enter: int, leave: int, groups=None, wish: np.ndarray | None = None) -> np.ndarray:
        """Position `value` (days x markets, known one moment before `enter`) from slot enter to slot leave (of the next day if that is not later)."""
        T, S, N = self.shape
        w = np.full(self.shape, np.nan) if wish is None else wish
        v = np.nan_to_num(np.broadcast_to(np.asarray(value, float), (T, N))).copy()
        j = np.ones(N, bool) if groups is None else self.cols(*groups)
        a, b = SLOTS.index(enter) - 1, SLOTS.index(leave) - 1
        out = w[:, b].copy()
        out[:, j] = np.where(np.isnan(out[:, j]), 0.0, out[:, j])            # flat, unless the next leg starts at this very moment
        w[:, b] = out
        w[:, a, j] = v[:, j]
        return w


def _rel(d: Day, x: np.ndarray, weight_self: bool = False) -> np.ndarray:
    """Each market minus the average of the others of its group (only markets that are traded)."""
    out = np.full(x.shape, np.nan)
    for k in GROUP:
        j = d.cols(k) & d.g["trade"]
        if j.sum() < 2:
            continue
        v = x[:, j]
        n, s = np.isfinite(v).sum(1, keepdims=True), np.nansum(v, 1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[:, j] = np.where(n > 1, v - (s - np.nan_to_num(v)) / (n - 1), np.nan)
    return out


def _clip(x):
    return np.clip(np.nan_to_num(x), -2, 2)


def first_list(d: Day) -> dict[str, np.ndarray]:
    T, S, N = d.shape
    days = d.days
    on = lambda mask: np.where(np.asarray(mask)[:, None], 1.0, 0.0)
    w: dict[str, np.ndarray] = {}
    w["night_stocks"] = d.hold(1.0, 16, 10, ["stocks"])
    w["night_stocks_europe"] = d.hold(1.0, 0, 4, ["stocks"])

    europe, asia = ["6S", "6E", "6B"], ["6J", "6A", "6N"]
    x = d.hold(1.0, 11, 16, europe)
    x = d.hold(-1.0, 23, 11, europe, x)
    x = d.hold(1.0, 8, 16, asia, x)
    x = d.hold(-1.0, 22, 4, asia, x)
    x = d.hold(-1.0, 8, 16, ["6C"], x)
    w["fx_home"] = x
    w["fx_us_hours"] = d.hold(1.0, 11, 16, europe + asia)
    x = d.hold(1.0, 16, 8, ["GC", "SI"])
    w["metals_night"] = d.hold(-1.0, 8, 13, ["GC", "SI"], x)

    left = _days_left(days)
    w["bonds_month_end"] = d.hold(on(left == 0), 10, 16, ["bonds"])
    w["bonds_month_end2"] = d.hold(on(left <= 1), 10, 16, ["bonds"])
    fed, eve = days.isin(FED), days.isin(FED - pd.offsets.BDay(1))
    x = np.full(d.shape, np.nan)
    x[:, SLOTS.index(13)][:, d.cols("stocks")] = 0.0
    x[np.ix_(eve, [SLOTS.index(13)], d.cols("stocks"))] = 1.0
    w["pre_fomc"] = x
    x = np.full(d.shape, np.nan)
    j = d.cols("stocks", "bonds", "fx")
    v = np.where(fed[:, None], np.sign(np.nan_to_num(d.z(14, 15))), 0.0)
    x[np.ix_(np.arange(T), [SLOTS.index(15)], j)] = v[:, None, j]
    w["post_fomc"] = x
    jobs = (days.weekday == 4) & (days.day <= 7)
    w["jobs_follow"] = d.hold(on(jobs) * np.sign(np.nan_to_num(d.z(8, 9))), 10, 16, ["stocks", "bonds", "fx", "metals"])
    w["oil_stocks_follow"] = d.hold(on(days.weekday == 2) * np.sign(np.nan_to_num(d.z(10, 11))), 12, 15, ["CL", "RB", "HO"])

    z = d.z(16, 14, 1)
    w["late"] = d.hold(_clip(z), 15, 17)
    w["late_half"] = d.hold(_clip(np.where(np.abs(z) > 0.5, np.sign(z), 0)), 15, 17)
    w["late_one"] = d.hold(_clip(np.where(np.abs(z) > 1.0, np.sign(z), 0)), 15, 17)
    night, day = d.z(16, 9, 1), d.z(10, 15)
    w["fade_night"] = d.hold(-_clip(night), 10, 16)
    w["fade_night_xs"] = d.hold(-_clip(_rel(d, night)), 10, 16)
    w["fade_day"] = d.hold(-_clip(day), 16, 10)
    w["fade_day_xs"] = d.hold(-_clip(_rel(d, day)), 16, 10)
    w["night_after_fall"] = d.hold(np.where(day < -0.5, 1.0, 0.0), 16, 10, ["stocks"])

    for n in (20, 60, 250):
        mean = lambda q: (pd.DataFrame(q).rolling(n, min_periods=n // 2 + 5).mean() / pd.DataFrame(q).rolling(n, min_periods=n // 2 + 5).std() * n**0.5).to_numpy()
        # known at 9: day sessions up to yesterday; known at 15: nights up to this morning
        by_day, by_night = pd.DataFrame(mean(d.z(10, 16))).shift().to_numpy(), mean(d.z(16, 10, 1))
        x = d.hold(_clip(by_day), 10, 16)
        w[f"part_{n}"] = d.hold(_clip(by_night), 16, 10, None, x)
    for n in (1, 3, 10):
        x = np.full(d.shape, np.nan)
        for slot in (9, 15):
            x[:, SLOTS.index(slot)] = _clip(d.z(slot, slot, n) / n**0.5)
        w[f"trend_{n}"] = x

    w["europe_leads"] = d.hold(_clip(d.of("DAX", d.z(4, 9)) - d.of("YM", d.z(4, 9))), 10, 16, ["stocks"])
    oil = d.of("BRENT", d.z(17, 9, 1))
    w["oil_leads_cad"] = d.hold(_clip(oil - d.of("6C", d.z(17, 9, 1))), 10, 16, ["6C"])
    w["bonds_lead_stocks"] = d.hold(_clip(d.of("UB", d.z(17, 9, 1))), 10, 16, ["stocks"])
    w["catch_up"] = _daily(d, -_clip(_rel(d, d.z(15, 15, 1))), 15)
    w["catch_up_day"] = d.hold(-_clip(_rel(d, d.z(15, 9, 1))), 10, 16)

    L = d.level.reshape(d.shape)
    a, b = SLOTS.index(22), SLOTS.index(10) + 1
    x = np.full(d.shape, np.nan)
    x[:, SLOTS.index(15)] = 0.0
    now = L[:, SLOTS.index(10)]
    past = L[:, a:b - 1]
    x[:, SLOTS.index(10)] = np.where(now > past.max(1), 1.0, np.where(now < past.min(1), -1.0, 0.0))
    w["breakout"] = x
    z = d.z(17, 4, 1)
    w["fade_asia"] = d.hold(np.where(np.abs(z) > 0.75, -np.sign(z), 0.0), 5, 11)
    return w


def _slow(x: np.ndarray, n: int) -> np.ndarray:
    """Average of the last n days' signals: n overlapping positions."""
    return pd.DataFrame(np.nan_to_num(x)).rolling(n, min_periods=1).mean().to_numpy()


def _swing(x: np.ndarray, enter: float, leave: float) -> np.ndarray:
    """-1 above `enter` until below `leave`, +1 the other way round."""
    out, now = np.zeros(x.shape), np.zeros(x.shape[1])
    for t in range(len(x)):
        v = np.nan_to_num(x[t])
        now = np.where(np.abs(v) > enter, -np.sign(v), np.where(now * v > -leave, 0.0, now))       # now * v is negative while the gap is open
        out[t] = now
    return out


def second_list(d: Day) -> dict[str, np.ndarray]:
    T, S, N = d.shape
    w: dict[str, np.ndarray] = {}
    at = SLOTS.index
    L, r, vol = d.level.reshape(d.shape), d.g["r"], d.g["vol"]
    past = L[:, at(22):at(10)]
    now = L[:, at(10)]
    out = np.where(now > past.max(1), 1.0, np.where(now < past.min(1), -1.0, 0.0))
    w["breakout_night"] = _daily(d, out, 10)
    w["breakout_3"] = _daily(d, _slow(out, 3), 10)
    x = np.full(d.shape, np.nan)
    high, low = (pd.DataFrame(q).shift().to_numpy() for q in (L.max(1), L.min(1)))
    x[:, at(15)] = 0.0                                                         # yesterday's trade ends at 16, today's may begin at 11, 13 or 15
    side = np.zeros((T, N))
    for k in (10, 12, 14):
        new = np.where(L[:, at(k)] > high, 1.0, np.where(L[:, at(k)] < low, -1.0, 0.0))
        first = (side == 0) & (new != 0)
        side = np.where(first, new, side)
        x[:, at(k)] = np.where(first, new, np.nan)
    x[:, at(15)] = side                                                        # today's goes on until tomorrow's 16
    w["breakout_yesterday"] = x
    z = d.z(16, 14, 1)
    with np.errstate(invalid="ignore"):
        trip = np.nanmedian(d.g["cost"], axis=1) * 2 / vol
    cheap = pd.DataFrame(trip).rolling(250, min_periods=40).median().shift().to_numpy() < 0.035
    w["late_cheap"] = d.hold(np.where((np.abs(z) > 1) & cheap, np.sign(z), 0.0), 15, 17)
    z = d.z(14, 16)
    for name, h in (("fade_close", 0.25), ("fade_close_half", 0.5)):
        w[name] = d.hold(np.where(np.abs(z) > h, -np.sign(z), 0.0), 17, 5)

    # a bar against the usual size of the same hour in the last 60 days
    usual = np.stack([pd.DataFrame(np.abs(r[:, k])).where(d.g["ok"][:, k]).rolling(60, min_periods=20).mean().shift().to_numpy() for k in range(S)], axis=1) * 1.25
    with np.errstate(invalid="ignore", divide="ignore"):
        size = np.where(d.g["ok"], r / usual, 0.0)
    size = np.nan_to_num(size, posinf=0, neginf=0)
    for h in (3, 4):
        x = np.full(d.shape, np.nan)
        busy = np.zeros((T, N))
        for k in range(at(8), at(14) + 1):
            hit = np.abs(size[:, k]) >= h
            busy = np.where(hit, np.sign(size[:, k]), busy)
            x[:, k] = np.where(hit, np.sign(size[:, k]), np.nan)
        x[:, at(15)] = busy
        w[f"shock_follow_{h}"] = x
        x = np.full(d.shape, np.nan)
        for k in range(at(22), at(7) + 1):
            x[:, k] = np.where(np.abs(size[:, k]) >= h, -np.sign(size[:, k]), np.nan)
        x[:, at(15)] = 0.0
        w[f"shock_fade_{h}"] = x

    q = r[:, at(4):]
    up, down, cube = (np.where(q > 0, q, 0) ** 2).sum(1), (np.where(q < 0, q, 0) ** 2).sum(1), (q**3).sum(1)
    total = lambda x, n: pd.DataFrame(x).where(np.isfinite(vol)).rolling(n, min_periods=n).sum().to_numpy()
    norm = lambda x: x / pd.DataFrame(x).expanding(60).std().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        for n in (5, 20):
            good = (total(up, n) - total(down, n)) / total(up + down, n)
            w[f"good_vol_{n}"] = _daily(d, _slow(-_clip(norm(good)), 5), 16)
            w[f"good_vol_{n}_xs"] = _daily(d, _slow(-_clip(_rel(d, norm(good))), 5), 16)
        skew = total(cube, 20) / total(up + down, 20) ** 1.5
        w["skew_20"] = _daily(d, _slow(-_clip(norm(skew)), 5), 16)
        w["skew_20_xs"] = _daily(d, _slow(-_clip(_rel(d, norm(skew))), 5), 16)
        night, day = d.z(16, 10, 1), d.z(10, 16)
        tug = norm(total(((night > 0) & (day < 0)) * 1.0 - ((night < 0) & (day > 0)) * 1.0, 20))
        w["tug_20"] = _daily(d, _slow(_clip(tug), 5), 16)
        w["tug_20_xs"] = _daily(d, _slow(_clip(_rel(d, tug)), 5), 16)
        for n in (10, 40):
            way = total(r.sum(1), n)
            straight = np.abs(way) / total(np.abs(r).sum(1), n)
            w[f"smooth_{n}"] = _daily(d, _slow(np.sign(np.nan_to_num(way)) * _clip(straight / pd.DataFrame(straight).expanding(60).mean().to_numpy()), 3), 16)
    for n in (3, 10):
        w[f"gap_{n}"] = _daily(d, _swing(_rel(d, d.z(16, 16, n) / n**0.5), 1.0, 0.3), 16)

    left = _days_left(d.days)
    month = d.days.year * 12 + d.days.month
    first = np.r_[True, month[1:] != month[:-1]]
    start = np.maximum.accumulate(np.where(first, np.arange(T), 0)) - 1            # last day of the month before
    so_far = (d.at(15) - np.where((start >= 0)[:, None], L[np.maximum(start, 0), at(16)], np.nan)) / vol
    since = np.sqrt(np.maximum(np.arange(T) - start, 1))[:, None]
    stock, bond = d.of("YM", so_far) / since, d.of("UB", so_far) / since
    lead = _clip(stock - bond)
    value = lead * np.where(d.cols("bonds"), 1.0, np.where(d.cols("stocks"), -1.0, 0.0))[None, :]
    w["rebalance"] = _daily(d, np.where(((left >= 1) & (left <= 3))[:, None], value, 0.0), 15)
    early = pd.DataFrame(value).shift().to_numpy()
    w["rebalance_day"] = d.hold(np.where((left <= 2)[:, None], early, 0.0), 10, 16, ["stocks", "bonds"])
    return w


def _daily(d: Day, value: np.ndarray, slot: int) -> np.ndarray:
    """A position looked at once a day, known at `slot`."""
    x = np.full(d.shape, np.nan)
    x[:, SLOTS.index(slot)] = value
    return x


def _days_left(days: pd.DatetimeIndex) -> np.ndarray:
    """Business days left in the month, by the calendar of the exchange (no look at the data)."""
    bd = B.business_days()
    i, e = bd.searchsorted(days), bd.searchsorted(days + pd.offsets.MonthEnd(0), side="right") - 1
    return e - i


LISTS = [first_list, second_list]


def variants(g: dict, part: str = "net") -> pd.DataFrame:
    d = Day(g)
    return pd.DataFrame({k: B.simulate(w, g)[part] for f in LISTS for k, w in f(d).items()})


def run(end: str = DEV_END) -> pd.DataFrame:
    lab.guard(end)
    return variants(B.files(end))


def run_yahoo(end: str = B.YAHOO_END, part: str = "net") -> pd.DataFrame:
    B.yahoo_guard(end)
    return variants(B.yahoo(end), part)


def confirm() -> pd.DataFrame:
    """The two survivors in 2009 to 2013."""
    g = B.files(B.EARLY_END, B.EARLY_START)
    w = second_list(Day(g))
    rows = {}
    for k in ("breakout_3", "rebalance"):
        a = B.simulate(w[k], g)
        with lab.stressed(cost=2.0):
            b = B.simulate(w[k], g)
        with lab.stressed(delay=1):
            c = B.simulate(w[k], g)
        rows[k] = {"gross": sharpe(a[["gross"]]).iloc[0], "net": sharpe(a[["net"]]).iloc[0], "dear": sharpe(b[["net"]]).iloc[0], "late": sharpe(c[["net"]]).iloc[0],
                   **{str(y): sharpe(v[["net"]]).iloc[0] for y, v in a.groupby(a.index.year)}}
    return pd.DataFrame(rows).T


def sharpe(r: pd.DataFrame) -> pd.Series:
    r = r[r.ne(0).any(axis=1).cumsum() > 0]
    return r.mean() / r.std() * B.YEAR**0.5


def main(argv: list[str]) -> int:
    if argv == ["confirm"]:
        print(confirm().round(2).to_string())
        return 0
    r = run()
    y = run_yahoo()
    d = lab.finish("hourly", r, CANDIDATES)
    more = pd.DataFrame({"gross": sharpe(variants(B.files(), "gross")), "net": sharpe(r), "y_gross": sharpe(run_yahoo(part="gross")), "y_net": sharpe(y)})
    with lab.stressed(cost=2.0):
        more["dear"] = sharpe(run())
    with lab.stressed(delay=1):
        more["late"] = sharpe(run())
    print(more.join(d[["t", "t1", "t2", "p_luck"]]).sort_values("t", ascending=False).round(2).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
