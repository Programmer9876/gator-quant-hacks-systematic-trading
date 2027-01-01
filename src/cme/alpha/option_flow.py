"""
option_flow.py -- what option buyers want, and what their dealers must therefore do: open interest, volume and expiry days as signals.

    python -m src.cme.alpha.option_flow               # everything on the development years -> results/cme/alpha/option_flow.csv
    python -m src.cme.alpha.option_flow calendar      # only what needs no option quotes (Yahoo prices and indexes)
    python -m src.cme.alpha.option_flow attack        # double cost, one more day of delay, half and double memory, without the best year

THE IDEA. Customers buy puts on the index for protection and sell calls on what they own. Dealers take the other side and hedge it in the fund or the
future, whatever they think of the price. Their hedges are trades that somebody must do, and part of them can be worked out from the open interest.

ASSUMPTION ABOUT DEALERS, the same everywhere: they own the calls that are open and are short the puts that are open. Nobody publishes who holds what.
For one option (forward F, strike K, volatility s a year, T years left, d1 and d2 as usual, phi = the bell curve):
    gamma = phi(d1) / (S s sqrt T)       how much the hedge changes when the price moves; dealers long gamma sell rises and buy falls
    vanna = -phi(d1) d2 / s              change of delta when volatility rises by 1; if the dealers' sum is positive they buy when volatility falls
    charm = phi(d1) d2 / (2 T) / 365     change of delta from one day to the next; dealers buy minus their own sum
Volatility comes from the middle quote of the option that is out of the money at that strike, the forward from call minus put.

IN TIME. The open interest of a day is published the next morning, and files differ in which one they print on the row of day t. We take the worse case:
at the close of day t only the open interest printed on row t-1 is used (its last change is row t-1 less row t-2), together with prices of day t.
Volume of day t is known at its close. Options that expire on day t no longer count. The fund is traded at the close of the next session; the
"session" variants are decided at the close, bought at the next opening price and sold at the same day's close.

A SCORE is a gauge less its average of the last 252 days, over their standard deviation, cut at 2 and halved: -1 .. +1. Position = score x size, size = 10%
a year / volatility of the fund (last quarter or whole life, whichever is larger), at most 2. It changes only when it is off by 0.1 of a unit. Each
variant holds a third in SPY, QQQ (from 2011) and IWM, each by the gauges of its own chain.

FIRST LIST (rules and signs written before any result was seen)
 from the chains, close to close
  gamma_turn      yesterday's move x minus the score of net gamma: dealers long gamma dampen moves (go against), short gamma stretch them (go with)
  gamma_low       long when net gamma is low, short when it is high: who holds the fund in wild times is paid for it
  vanna_calm      net vanna x score of the 30-day volatility: high volatility comes down, and then dealers with positive vanna buy
  charm           score of the stock that dealers must buy per day because options with at most 10 days left lose their delta
  put_volume      long when put volume is high against call volume: protection is dear when all want it
  put_open        the same with open interest, average of 21 days
  crash_puts      short after 21 days of growing open interest in puts more than 15% below the price (Chen, Joslin, Ni 2019: demand foretells low returns)
  skew_up         short after five days in which 25-delta puts became dearer against calls (Xing, Zhang, Zhao 2010, there for single stocks)
  new_delta       with the direction of contracts opened in five days (Fodor, Krieger, Doran 2011, there for single stocks)
  wall            within four days of an expiry toward the strike with the largest open interest (Golez, Jackwerth 2012), if its share is above usual
  lottery         against the last five days' move when options of a week or less have an unusual share of the volume
  flow_mix        average of all of the above
 the same, only from open to close
  gamma_turn_day, charm_day
 volatility, by options at real quotes
  vol_long_gamma  sell a hedged 30-day straddle while the score of net gamma is above 0
  vol_short_gamma buy one while the score is below -0.5
  vol_release     buy one when an unusual share of all gamma has just expired (score above 0.5): the brake is off
  pin_fly         sell a one-week iron butterfly at the money when the strike with the largest open interest is within 1%
 futures (panel needed; gauges of the SPY chain)
  es_flow         flow_mix of SPY in the E-mini S&P future
  vix_gamma       VIX future: long when net gamma is low, short when it is high
  vix_fear        VIX future: short when put volume is high against call volume
 from the calendar and the volatility indexes only (no chains; the monthly expiry is the third Friday, known for ever)
  expiry_week     long in the week that ends with the monthly expiry, short a third in the others (Stivers, Sun 2013)
  week_after      short in the week after the monthly expiry, long a third in the others (same paper)
  quarter_expiry  expiry_week only in March, June, September and December, when index futures expire as well
  spike_night     long from Thursday's close to the opening of the monthly expiry Friday: index options settle at the opening
  spike_day       short from that opening to the close
  vanna_week      in expiry week long x score of the VIX: with a high VIX there is more volatility to come out
  tail_index      short after a five-day rise of the SKEW index (score)
  vvix_index      short when VVIX is high against VIX (score): somebody buys protection against a jump that has not come
  release_vix     hold VIXY (short VIX futures) for five sessions after the monthly expiry: the brake is off. From 2011
Neighbours: run(memory=126) and run(memory=504).

SECOND LIST (made after the calendar part of the first one had been seen: spike_day was its best with a t-value of 2.2, the rest nothing; before any result
from a chain). If the settlement of options at an opening price pushes that price, it should do so more when more is settled, and for the VIX, too.
  spike_quarter   spike_day only in the four months in which index futures settle at the same opening
  settle_vix      short VIXY from the opening to the close of the day on which VIX options and futures settle (Griffin, Shams 2018: the opening prices
                  of the options in the index are pushed). From 2011
  settle_funds    long the three funds in the same session

RESULT, up to 2018 after costs. Tested so far: only the 12 variants of the calendar and the indexes, on Yahoo prices, against stocks, bonds and put selling (trend
and carry were not at hand). None passes. The nearest is spike_day: Sharpe 0.42, t-value 2.2, chance of luck 12% among the 12; one session later it
loses (it lives on one day a month, so that is no surprise, but the rule of the lab is not met). Expiry weeks give 0.1, VIX settlement days
nothing; tail_index, vvix_index and release_vix lose. The 21 variants that need option quotes or the futures panel have run on made-up data only.
"""
from __future__ import annotations

import sys
from functools import partial

import numpy as np
import pandas as pd
from scipy.special import ndtr

from src.cme import alpha_lab as lab
from src.cme.data import DEV_END
from src.cme.yahoo import _Holidays

FUNDS = ("SPY", "QQQ", "IWM")
YEAR, MEMORY = 252, 252
CANDIDATES: dict[str, str] = {}
_kept: dict | None = None        # attack() runs the list eight times: the gauges do not depend on cost, delay and memory


# ------------------------------------------------------------------------------------------------ small tools
def score(x: pd.Series, memory: int = MEMORY) -> pd.Series:
    """-1 .. +1: how unusual a gauge is against its own last `memory` days."""
    x = x.replace([np.inf, -np.inf], np.nan)
    r = x.rolling(memory, min_periods=min(memory, 126))
    return ((x - r.mean()) / r.std().where(lambda s: s > 1e-12)).clip(-2, 2) / 2


def steady(x: pd.Series, band: float = 0.1) -> pd.Series:
    """Follows x, but moves only when it is off by more than `band`; a missing number means out."""
    out, held = np.empty(len(x)), 0.0
    for i, v in enumerate(np.nan_to_num(x.to_numpy(float))):
        if abs(v - held) > band or (v == 0 and held != 0):
            held = v
        out[i] = held
    return pd.Series(out, x.index)


def unit(q: pd.DataFrame, vol: float = 0.10) -> pd.Series:
    """Weight that gives the fund `vol` a year, by what is known at the close; moves in steps of a tenth, at most 2."""
    v = q["close"].pct_change() ** 2
    risk = np.sqrt(np.maximum(v.ewm(span=63, min_periods=40).mean(), v.expanding(40).mean()) * YEAR)
    return ((vol / risk).clip(upper=2.0) * 10).round() / 10


def third_fridays(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Monthly expiry days over the years of `days` and one more, a holiday moved to the day before. Needs no prices."""
    off = _Holidays().holidays(str(days[0].year), str(days[-1].year + 2))
    months = pd.date_range(f"{days[0].year}-01-01", f"{days[-1].year + 1}-12-01", freq="MS")
    f = [m + pd.Timedelta(days=(4 - m.weekday()) % 7 + 14) for m in months]
    return pd.DatetimeIndex([d - pd.Timedelta(days=1) if d in off else d for d in f])


def vix_settlements(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Days on which VIX futures settle at the opening: 30 days before the monthly expiry of the month after; a holiday moved to the day before."""
    off = _Holidays().holidays(str(days[0].year - 1), str(days[-1].year + 2))
    f = third_fridays(days) - pd.Timedelta(days=30)
    return pd.DatetimeIndex([d - pd.Timedelta(days=1) if d in off else d for d in f])


def week_of(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The Monday of each day's week."""
    return days - pd.to_timedelta(days.weekday, unit="D")


def next_session(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The next working day after each day, from the calendar alone."""
    off = pd.offsets.CustomBusinessDay(holidays=list(_Holidays().holidays(str(days[0].year), str(days[-1].year + 2))))
    return pd.DatetimeIndex([d + off for d in days])


# ------------------------------------------------------------------------------------------------ gauges of a chain
def greeks(c: dict) -> pd.DataFrame:
    """One row per quote: day (row), left (calendar days to the last trading day), put, k = strike / price, vol = volatility a year, delta, gamma (per share),
    vanna, charm (change of delta by tomorrow), volume, and the open interest known at that close (oi1) and one day before (oi2);
    nan where the option had no quote then: it may have been open all the same."""
    first, days = c["first"], c["days"]
    day = np.repeat(np.arange(len(days)), np.diff(first))
    put, strike = c["put"].astype(np.int64), c["strike"].astype(np.int64)
    dates, which = np.unique(c["expiry"], return_inverse=True)
    serial = pd.to_datetime(dates.astype(str))
    friday = serial - pd.to_timedelta((serial.weekday == 5).astype(int), unit="D")
    off = friday.isin(_Holidays().holidays(str(friday.min().year), str(friday.max().year + 1)))       # Good Friday 2008 and 2014: traded until Thursday
    last = (friday - pd.to_timedelta(off.astype(int), unit="D")).to_numpy().astype("datetime64[D]").astype(np.int64)[which]
    today = days.index.to_numpy().astype("datetime64[D]").astype(np.int64)[day]
    left = last - today

    contract = ((which.astype(np.int64) << 1 | put) << 26) | strike                    # which < 2^13, strike < 2^26
    key = (day.astype(np.int64) << 42) | contract
    if (np.diff(key) <= 0).any():
        raise ValueError("quotes are not sorted by day, expiry, put, strike")

    def look(other: np.ndarray, values: np.ndarray, missing: float) -> np.ndarray:
        i = np.minimum(np.searchsorted(key, other), len(key) - 1)
        return np.where(key[i] == other, values[i], missing)
    # Open interest printed on the last row with a chain before this one, and on the one before that.
    has = np.flatnonzero(np.diff(first) > 0)
    order = np.searchsorted(has, day)
    oi = c["oi"].astype(float)
    cut = np.cumsum(np.rint(1000 * days["strike_cut"].to_numpy()).astype(np.int64)) if "strike_cut" in days else np.zeros(len(days), np.int64)

    def back(n: int) -> np.ndarray:
        row = has[np.maximum(order - n, 0)].astype(np.int64)
        return np.where(order >= n, look((row << 42) | contract + cut[day] - cut[row], oi, np.nan), np.nan)       # the same option, before its strike was lowered (QQQ, February 2014)

    S, K = days["close"].to_numpy()[day], strike / 1000.0
    bid, ask = c["bid"] / 10000.0, c["ask"] / 10000.0
    mid = np.where(bid > 0, (bid + ask) / 2, np.nan)
    other = look(key ^ (np.int64(1) << 26), mid, np.nan)                                 # the same strike on the other side
    T = np.maximum(left, 1) / 365.0
    D = np.exp(-np.nan_to_num(days["rate"].to_numpy())[day] * T)
    group = (day.astype(np.int64) << 13) | which
    # Forward: the middle one of the six strikes where call and put cost most nearly the same.
    p = pd.DataFrame({"g": group, "gap": np.abs(mid - other), "F": K + (mid - other) / D})[(put == 0) & np.isfinite(other) & np.isfinite(mid)]
    p = p.sort_values(["g", "gap"], kind="stable").groupby("g").head(6).groupby("g")["F"].median()
    i = np.minimum(np.searchsorted(p.index.to_numpy(), group), max(len(p) - 1, 0))
    F = np.where(p.index.to_numpy()[i] == group, p.to_numpy()[i], np.nan) if len(p) else np.full(len(K), np.nan)
    F = np.where(np.abs(F / S - 1) <= 0.03, F, S / D)

    out = np.where(put == 1, K < F, K >= F)                                              # out of the money
    value = np.where(out, mid, other) / D                                                # undiscounted price of the option that is out of the money
    alone = out | np.isfinite(value)
    value = np.where(alone, value, mid / D - np.abs(F - K))                              # otherwise from the dear one, less what it is worth at once
    x, half = np.log(F / K), np.abs(np.log(F / K))
    good = np.isfinite(value) & (value > 1e-4) & (left > 0)
    lo, hi = np.full(len(K), 1e-4), np.full(len(K), 3.0)
    small, large = np.minimum(F, K), np.maximum(F, K)
    a, v, l, h, m1, m2 = -half[good], value[good], lo[good], hi[good], small[good], large[good]
    for _ in range(32):                                                                  # price of the cheap side = small N(d) - large N(d - s)
        s = (l + h) / 2
        dear = m1 * ndtr(a / s + s / 2) - m2 * ndtr(a / s - s / 2) > v
        h, l = np.where(dear, s, h), np.where(dear, l, s)
    sd = np.full(len(K), np.nan)
    sd[good] = (l + h) / 2
    sd[(sd < 2e-4) | (sd > 2.9)] = np.nan
    d1 = x / sd + sd / 2
    d2, phi = d1 - sd, np.exp(-d1 ** 2 / 2) / np.sqrt(2 * np.pi)
    return pd.DataFrame({"day": day, "left": left, "put": put, "k": K / S, "strike": K, "expiry": which, "vol": sd / np.sqrt(T), "delta": ndtr(d1) - put, "gamma": phi / (S * sd),
                         "vanna": -phi * d2 / (sd / np.sqrt(T)), "charm": phi * d2 / (2 * T) / 365, "volume": c["volume"].astype(float), "oi1": back(1), "oi2": back(2)})


def ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.divide(a, b, out=np.full(len(a), np.nan), where=np.abs(b) > 1e-12)


def gauges(c: dict) -> pd.DataFrame:
    """One row per day, everything known at its close."""
    q = greeks(c)
    T, day = len(c["days"]), q["day"].to_numpy()
    q = {k: q[k].to_numpy() for k in q}
    total = lambda w, where=True: np.bincount(day, np.nan_to_num(np.where(where, w, 0.0)), T)              # noqa: E731
    alive, put, oi, vol = q["left"] > 0, q["put"] == 1, q["oi1"], q["volume"]
    side = np.where(put, -1.0, 1.0)                                                      # dealers own calls and are short puts
    size = total(np.abs(q["delta"]) * oi, alive)
    d = pd.DataFrame(index=c["days"].index)
    d["gamma"] = ratio(total(side * q["gamma"] * oi, alive), total(q["gamma"] * oi, alive))
    d["vanna"] = ratio(total(side * q["vanna"] * oi, alive), total(np.abs(q["vanna"]) * oi, alive))
    d["charm"] = ratio(-total(side * q["charm"] * oi, alive & (q["left"] <= 10)), size)
    d["put_volume"] = ratio(total(vol, put), total(vol, ~put))
    d["put_open"] = ratio(total(oi, put & alive), total(oi, ~put & alive))
    d["crash_oi"] = total(oi, put & alive & (q["k"] < 0.85))
    d["new_delta"] = ratio(total(q["delta"] * (oi - q["oi2"]), alive), size)
    d["short_share"] = ratio(total(vol, q["left"] <= 7), total(vol))
    d["expired"] = ratio(total(q["gamma"] * oi, alive & (q["left"] <= 1)), total(q["gamma"] * oi, alive))

    # The expiry nearest to 30 days (7 to 90): volatility at the money, and of the 25-delta put less the 25-delta call.
    z = pd.DataFrame({k: q[k] for k in ("day", "left", "put", "vol", "delta")})[(q["left"] >= 7) & (q["left"] <= 90) & np.isfinite(q["vol"])]
    z["off"] = (z["left"] - 30).abs() + z["left"] / 1000
    z = z[z["off"] == z.groupby("day")["off"].transform("min")]

    def nearest(side: int, delta: float) -> pd.Series:
        y = z[z["put"] == side]
        return y.assign(miss=(y["delta"].abs() - delta).abs()).query("miss < 0.1").sort_values(["day", "miss"], kind="stable").groupby("day")["vol"].first().reindex(range(T))
    d["vol"] = ((nearest(0, 0.5) + nearest(1, 0.5)) / 2).to_numpy()
    d["skew"] = ((nearest(1, 0.25) - nearest(0, 0.25)) / d["vol"].to_numpy()).to_numpy()

    # The strike with the largest open interest among expiries of the next days, within 5% of the price.
    w = pd.DataFrame({k: q[k] for k in ("day", "strike", "oi1", "left")})[alive & (q["left"] <= 7) & (np.abs(q["k"] - 1) <= 0.05)].fillna(0.0)
    w["big"] = w["oi1"].where(w["left"] <= 4, 0.0)
    g = w.groupby(["day", "strike"])["big"].sum().reset_index()
    top = g.sort_values(["day", "big"], kind="stable").groupby("day").tail(1).set_index("day")
    share = (top["big"] / g.groupby("day")["big"].sum()).where(top["big"] > 0)
    d["wall"] = (top["strike"].where(top["big"] > 0).reindex(range(T)).to_numpy() / c["days"]["close"].to_numpy()) - 1
    d["wall_share"] = share.reindex(range(T)).to_numpy()
    d[np.diff(c["first"]) == 0] = np.nan                                                 # a day without a chain
    return d


def load(fund: str, end: str) -> tuple[pd.DataFrame, pd.Series]:
    """Gauges and closing prices of a fund's chain."""
    keep = _kept is not None and lab._junk_after is None
    if keep and (fund, end) in _kept:
        return _kept[fund, end]
    c = lab.chain(fund, end)
    out = gauges(c), c["days"]["close"]
    if keep:
        _kept[fund, end] = out
    return out


def positions(g: pd.DataFrame, close: pd.Series, memory: int = MEMORY) -> pd.DataFrame:
    """The signals of the first list, -1 .. +1, one column per variant, known at the close."""
    s = partial(score, memory=memory)
    r = np.log(close).diff()
    sd = np.sqrt((r ** 2).ewm(span=63, min_periods=40).mean())
    p = pd.DataFrame(index=g.index)
    p["gamma_turn"] = -(r / sd).clip(-2, 2) / 2 * s(g["gamma"])
    p["gamma_low"] = -s(g["gamma"])
    p["vanna_calm"] = g["vanna"] * s(g["vol"])
    p["charm"] = s(g["charm"])
    p["put_volume"] = s(g["put_volume"].rolling(5, min_periods=3).mean())
    p["put_open"] = s(g["put_open"].rolling(21, min_periods=10).mean())
    p["crash_puts"] = -s(np.log(g["crash_oi"].where(g["crash_oi"] > 0).rolling(5, min_periods=3).mean()).diff(21))
    p["skew_up"] = -s(g["skew"].diff(5))
    p["new_delta"] = s(g["new_delta"].rolling(5, min_periods=3).sum())
    usual = g["wall_share"].rolling(memory, min_periods=30).median()
    p["wall"] = (g["wall"] / (2 * sd)).clip(-1, 1).where(g["wall_share"] > usual, 0.0)
    p["lottery"] = -(r.rolling(5).sum() / (sd * 5 ** 0.5)).clip(-2, 2) / 2 * s(g["short_share"]).clip(lower=0)
    p["flow_mix"] = p.fillna(0.0).mean(axis=1) * 2                                       # the average is smaller than its parts
    return p


# ------------------------------------------------------------------------------------------------ back-tests that the lab does not have
def session(weights: pd.DataFrame, end: str = DEV_END, part: str = "day", borrow: float = 0.01) -> pd.Series:
    """Net return of weights decided at the close. part = "day": bought at the next session's opening price, sold at its close. part = "night": the row
    says what to hold over the night AFTER the next close (bought at that close, sold at the opening after it), like funds(). Every
    trade pays the cost of the lab on both sides. Obeys stressed()."""
    lag, cost, total = lab._stress["delay"] + 1, lab._stress["cost"], 0.0
    for t in weights:
        q = lab.yahoo(t, end)
        w = weights[t].reindex(q.index).fillna(0.0)
        side = np.maximum(0.01 / (q["close"] * q["quoted"]), 0.0002) * cost
        if part == "day":
            held, move = w.shift(lag).fillna(0.0), q["close"] / q["open"] - 1
        else:
            held, move = w.shift(lag + 1).fillna(0.0), (q["open"] + q["dividend"]) / q["close"].shift() - 1
        paid = 2 * held.abs() * side + (held.clip(upper=0).abs() * borrow / YEAR if part == "night" else 0.0)
        total = (held * move.fillna(0.0) - paid).add(total, fill_value=0.0)
    return total


def close_to_close(tables: dict[str, pd.DataFrame], end: str) -> pd.DataFrame:
    """tables: fund -> signals; every column becomes one back-test with a third in each fund."""
    out = {}
    for name in next(iter(tables.values())):
        w = pd.DataFrame({f: (steady(p[name]) * unit(lab.yahoo(f, end)).reindex(p.index)).fillna(0.0) for f, p in tables.items()}).fillna(0.0) / len(FUNDS)
        out[name] = lab.funds(w, end)["net"]
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------ the list
def calendar(end: str = DEV_END, memory: int = MEMORY) -> pd.DataFrame:
    """The variants that need no option quotes."""
    lab.guard(end)
    q = {f: lab.yahoo(f, end) for f in FUNDS}
    index = {n: lab.yahoo(t, end)["close"] for n, t in (("vix", "^VIX"), ("skew", "^SKEW"), ("vvix", "^VVIX"))}
    s, tables, night, day, quarterly, settle = partial(score, memory=memory), {}, {}, {}, {}, {}
    for f, d in q.items():
        days, size = d.index, unit(d)
        x = {n: v.reindex(days.union(v.index)).ffill().reindex(days) for n, v in index.items()}
        # Row t decides what is held after the close of session t+1, that is during session t+2.
        one = next_session(days)
        two = next_session(one)
        expiry = third_fridays(days)
        mine, after = week_of(two).isin(week_of(expiry)), week_of(two).isin(week_of(expiry) + pd.Timedelta(days=7))
        quarter = week_of(two).isin(week_of(expiry[expiry.month % 3 == 0]))
        on = lambda yes, a, b: pd.Series(np.where(yes, a, b), days)                      # noqa: E731
        p = pd.DataFrame(index=days)
        p["expiry_week"] = on(mine, 1.0, -1 / 3)
        p["week_after"] = on(after, -1.0, 1 / 3)
        p["quarter_expiry"] = on(quarter, 1.0, 0.0)
        p["vanna_week"] = on(mine, 1.0, 0.0) * s(x["vix"])
        p["tail_index"] = -s(x["skew"].diff(5))
        p["vvix_index"] = -s(np.log(x["vvix"] / x["vix"]))
        tables[f] = p
        night[f] = on(two.isin(expiry), 1.0, 0.0) * size.fillna(0) / len(FUNDS)
        day[f] = on(one.isin(expiry), -1.0, 0.0) * size.fillna(0) / len(FUNDS)
        quarterly[f] = day[f] * (one.month % 3 == 0)
        settle[f] = on(one.isin(vix_settlements(days)), 1.0, 0.0) * size.fillna(0) / len(FUNDS)
    out = close_to_close(tables, end)
    # One night a month is a small bet; it stays at the size of the funds (its volatility over all days would say nothing about that night).
    out["spike_night"], out["spike_day"] = session(pd.DataFrame(night), end, "night"), session(pd.DataFrame(day), end, "day")
    v = lab.yahoo("VIXY", end)
    since = pd.Series(np.arange(len(v)), v.index)
    expiry = third_fridays(v.index)
    two = next_session(next_session(v.index))
    release = [bool(((expiry < t) & (expiry >= t - pd.Timedelta(days=7))).any()) for t in two]
    w = (pd.Series(np.where(release, 1.0, 0.0), v.index) * unit(v)).where(since >= 40, 0.0).fillna(0.0)
    out["release_vix"] = lab.funds(w.to_frame("VIXY"), end)["net"]
    out["spike_quarter"], out["settle_funds"] = session(pd.DataFrame(quarterly), end, "day"), session(pd.DataFrame(settle), end, "day")
    w = -(unit(v).where(next_session(v.index).isin(vix_settlements(v.index)), 0.0)).where(since >= 40, 0.0).fillna(0.0)
    out["settle_vix"] = session(w.to_frame("VIXY"), end, "day")
    return out


def chains(end: str = DEV_END, memory: int = MEMORY) -> pd.DataFrame:
    """The variants that need the option quotes of the three funds; the last three also the panel of futures."""
    lab.guard(end)
    tables, extra = {}, None
    for f in FUNDS:
        g, close = load(f, end)
        tables[f] = positions(g, close, memory)
        if f == "SPY":
            s = partial(score, memory=memory)
            extra = pd.DataFrame({"zgamma": s(g["gamma"]), "zexpired": s(g["expired"].shift(1)), "wallfar": 100 * g["wall"].abs()})
    out = close_to_close(tables, end)
    for name in ("gamma_turn", "charm"):
        w = pd.DataFrame({f: steady(p[name]) * unit(lab.yahoo(f, end)).reindex(p.index) for f, p in tables.items()}) / len(FUNDS)
        out[f"{name}_day"] = session(w, end)
    straddle = "legs={0}1P:atm,{0}1C:atm dte=30 hedge=daily"
    specs = [f"vol_long_gamma: {straddle.format('-')} while=zgamma>0", f"vol_short_gamma: {straddle.format('+')} while=zgamma<-0.5",
             f"vol_release: {straddle.format('+')} exit=21 if=zexpired>0.5", "pin_fly: legs=-1P:atm,+1P:-3,-1C:atm,+1C:+3 dte=7 if=wallfar<1"]
    o = lab.options("; ".join(specs), "SPY", end, extra)
    for name in o:
        out[name] = lab.target_volatility(o[name])
    p, z = tables["SPY"], extra["zgamma"]
    bets = {"es_flow": ("ES", p["flow_mix"]), "vix_gamma": ("VX", -z), "vix_fear": ("VX", -p["put_volume"])}
    for name, (sym, x) in bets.items():
        out[name] = lab.futures((10 * steady(x)).where(x.notna()).to_frame(sym), end)["net"]
    return out


def run(end: str = DEV_END, memory: int = MEMORY) -> pd.DataFrame:
    lab.guard(end)
    return pd.concat([calendar(end, memory), chains(end, memory)], axis=1).sort_index()


# ------------------------------------------------------------------------------------------------ verdict
def small_base(end: str = DEV_END) -> pd.DataFrame:
    """Without the panel of futures: stocks, bonds and put selling from Yahoo. Trend and carry are missing, so its t-values are too kind."""
    bill = lab.yahoo("^IRX", end)["close"] / 100 / YEAR
    r = {}
    for name, t in (("stocks", "SPY"), ("bonds", "IEF"), ("put", "^PUT")):
        q = lab.yahoo(t, end)
        r[name] = (q["close"] + q["dividend"]) / q["close"].shift() - 1 - bill.reindex(q.index, method="ffill")
    b = pd.DataFrame(r)
    return pd.DataFrame({"stocks": lab.target_volatility(b["stocks"]), "bonds": lab.target_volatility(b["bonds"].dropna()), "put_selling": lab.target_volatility(b["put"].dropna()),
                         "stocks_plain": b["stocks"], "put_plain": b["put"]}).reindex(b["stocks"].index).fillna(0.0)


def attack(which, base: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per variant: t of alpha and Sharpe as tested, Sharpe with double cost, one more day of delay, half and double memory, without the best year; correct = no peek."""
    sharpe = lambda x: (x.mean() / x.std() * YEAR ** 0.5)                                # noqa: E731
    life = lambda d: d.where(d.fillna(0).ne(0).cumsum() > 0)                             # noqa: E731
    global _kept
    _kept = {}
    r = which()
    v = lab.judge(r, base=base)
    out = pd.DataFrame({"sharpe": sharpe(life(r)), "t": v["t"], "p_luck": v["p_luck"]})
    with lab.stressed(cost=2):
        out["cost2"] = sharpe(life(which()))
    with lab.stressed(delay=1):
        out["late"] = sharpe(life(which()))
    out["memory126"], out["memory504"] = sharpe(life(which(memory=126))), sharpe(life(which(memory=504)))
    _kept = None
    by = r.fillna(0).groupby(r.index.year).sum()
    out["no_best_year"] = pd.Series({c: sharpe(life(r)[c][r.index.year != by[c].idxmax()]) for c in r})
    bad = lab.peek(which)
    out["peeks"] = pd.Series({c: ";".join(d for d, names in bad.items() if any(n.split(":")[0] == c for n in names)) for c in r})
    return out.sort_values("t", ascending=False)


def main(argv: list[str]) -> int:
    part, base = (calendar, small_base()) if "calendar" in argv else (run, None)
    if "attack" in argv:
        print(attack(part, base).round(2).to_string())
        return 0
    r = part()
    if base is None:
        lab.finish("option_flow", r, CANDIDATES)
    else:
        print(lab.judge(r, base=base).round(2).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
