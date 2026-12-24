"""
margin.py -- margin, leverage and financing: what borrowed money costs, whether its price is a signal, and how much leverage helps.

    python -m src.cme.alpha.margin            # the list on the development years -> results/cme/alpha/margin.csv and the verdict
    python -m src.cme.alpha.margin stress     # attacks: junk future, shorter data, double cost, one more day of delay, without the best year
    python -m src.cme.alpha.margin account    # leverage, margin calls and the smallest account (margin_account.py)

WHAT A FUTURE COSTS. A future is a purchase on credit. Two contracts of one index, quoted at the same moment, show the interest rate of that
credit: (later / nearer price - 1) a year, plus the dividends that the holder of the future does not get. Less the bill rate this is the
`financing` spread. When many want to be long with little money, dealers raise it.

THE FIRST LIST (settings and signs written, and committed, before any result was seen)
  idx_ts               stock-index futures: short when financing is dear against its own past, long when it is cheap (Hazelkorn, Moskowitz, Vasudevan 2023:
                       a rich future means crowded demand for leverage, and low returns after it). Median of the last 20 quotes against the last 250.
    idx_ts_fast, _slow       median of 5 or 60 quotes;     idx_ts_short, _long     against 125 or 500 quotes
  idx_xs               long the index whose financing is cheapest, short the dearest, market-neutral; _fast, _slow as above.
  met_ts               the same as idx_ts for gold, silver, platinum and palladium: contango above the bill rate = demand for leverage; _fast, _slow; gold_ts: gold only.
  fin_ts               idx_ts and met_ts together.
  bab_rates            who may not borrow buys long bonds instead of levered short ones: long ZT and ZF, short ZB and UB, without exposure to the level of
                       rates. Correlations of 250 days; _short 125, _long 500.
  bab_index            the same for indexes: long the low-beta one, short the high-beta one.
  bab_all              the same in every group of at least four markets; _short, _long.
  spring_10, _20, _40  exchanges raise margins after volatility (Hedegaard 2014), holders must sell: where the modelled margin rose by a quarter within n days, against
                       the move of these n days. (Hedegaard found no effect of margins on prices: we expect little.)
  pair_2x, pair_3x     short a levered fund and its inverse twin (SSO and SDS; SPXL and SPXS), equal dollars every month: earns their fees and their daily
                       rebalancing, pays 3% a year to borrow the shares (an assumption; the true fee was at times higher).
  parity               equal risk in stocks, ten-year notes and an equal mix of gold, crude oil, copper and corn: the yardstick for leverage.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from src.cme import alpha_lab as lab
from src.cme.data import DEV_END, load_panel

YEAR = 252
INDEX = {"ES": "SPY", "NQ": "QQQ", "YM": "DIA", "RTY": "IWM", "EMD": "MDY"}        # the fund that shows the dividends
METAL = ["GC", "SI", "PL", "PA"]
CANDIDATES: dict[str, str] = {}


# ------------------------------------------------------------------------------------------------ what credit costs
def dividends(ticker: str, days: pd.DatetimeIndex, end: str) -> pd.Series:
    """Dividend yield of the last twelve months, known at the close."""
    d = lab.yahoo(ticker, end)
    paid = d["dividend"].rolling("365D").sum()
    y = (paid / d["close"])[d.index >= d.index[0] + pd.Timedelta(days=365)]
    return y.reindex(y.index.union(days)).ffill().reindex(days)


def financing(p: dict[str, pd.DataFrame], end: str = DEV_END) -> pd.DataFrame:
    """The yearly interest rate inside the futures, less the bill rate. Missing on days without two live quotes."""
    bill, out = p["price"]["_IRX"] / 100, {}
    for s in [*INDEX, *METAL]:
        rate = (-p["carry"][s] / p["price"][s]).where(p["ok"][s] > 0)
        out[s] = rate - bill + (dividends(INDEX[s], rate.index, end) if s in INDEX else 0.0)
    return pd.DataFrame(out)


def richness(f: pd.DataFrame, smooth: int = 20, window: int = 250) -> pd.DataFrame:
    """How dear credit is against its own past, in standard deviations, counted in quotes and not in days. Valid for 90 days."""
    out = {}
    for s in f:
        x = f[s].dropna()
        m = x.rolling(smooth, min_periods=smooth).median()
        z = (m - x.rolling(window, min_periods=window // 2).median()) / x.rolling(window, min_periods=window // 2).std()
        out[s] = z.clip(-2, 2).reindex(f.index).ffill(limit=60)
    return pd.DataFrame(out)


def cheapest(f: pd.DataFrame, smooth: int = 20) -> pd.DataFrame:
    """Long cheap, short dear, by rank, adds up to zero; needs three markets."""
    m = pd.DataFrame({s: f[s].dropna().rolling(smooth, min_periods=smooth).median().reindex(f.index).ffill(limit=60) for s in f})
    k = m.rank(axis=1)
    w = -(k.sub(k.mean(axis=1), axis=0))
    return w.where(m.notna().sum(axis=1) >= 3)


# ------------------------------------------------------------------------------------------------ who may not borrow
def scaled(p: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The day's move in units of its usual size, as known the day before."""
    c = p["chg"].where(p["ok"] > 0)
    vol = np.sqrt((c**2).ewm(span=63, min_periods=40).mean())
    return (c / vol.shift()).clip(-8, 8)


def flat_beta(z: pd.DataFrame, pct: pd.DataFrame, group: list[str], window: int, low: list[str] | None = None, high: list[str] | None = None) -> pd.DataFrame:
    """Long the low-beta half of a group, short the high-beta half, each leg with the same exposure to the group's common move."""
    x = z[group]
    common = x.mean(axis=1).where(x.notna().sum(axis=1) >= 2)
    rho = x.rolling(window, min_periods=window // 2).corr(common).clip(0.3, 1.0)
    beta = rho * pct[group]
    if low is None:
        k = beta.rank(axis=1)
        mid = k.mean(axis=1)
        side = pd.DataFrame(np.sign(-(k.sub(mid, axis=0))), k.index, k.columns).where(beta.notna())
    else:
        side = pd.DataFrame({s: 1.0 if s in low else -1.0 for s in group}, x.index).where(rho.notna())
    up, down = side.gt(0), side.lt(0)
    w = up.div(up.sum(axis=1).replace(0, np.nan), axis=0) - down.div(down.sum(axis=1).replace(0, np.nan), axis=0)
    return (10 * w / rho).where(up.any(axis=1) & down.any(axis=1))


# ------------------------------------------------------------------------------------------------ margins as exchanges set them
def modelled_margin(p: dict[str, pd.DataFrame], times: float = 4.0) -> pd.DataFrame:
    """Maintenance margin as a share of the contract's value: `times` the daily volatility of the last month or the last year, whichever is larger.
    Four fits the S&P future in August 2018 ($6,160 on about $140,000 = 4.4%); an average of 2.5 was measured for commodities up to 2011."""
    r = (p["chg"] / p["price"].shift().abs()).where(p["ok"] > 0)
    v = r**2
    return times * np.sqrt(np.maximum(v.ewm(span=20, min_periods=20).mean(), v.ewm(span=250, min_periods=60).mean()))


def spring(p: dict[str, pd.DataFrame], z: pd.DataFrame, syms: list[str], n: int) -> pd.DataFrame:
    m = modelled_margin(p)[syms]
    return (-10 * np.sign(z[syms].rolling(n, min_periods=n // 2).sum())).where(m / m.shift(n) > 1.25)


# ------------------------------------------------------------------------------------------------ levered funds
def twins(a: str, b: str, end: str = DEV_END, borrow: float = 0.03) -> pd.Series:
    """Short half of the capital in each of two funds; equal dollars again at every change of the month; in between the shares stay as they are."""
    k, late = lab._stress["cost"], lab._stress["delay"]
    A, B = lab.yahoo(a, end), lab.yahoo(b, end)
    days = A.index.intersection(B.index)
    r = np.column_stack([((d["close"] + d["dividend"]) / d["close"].shift() - 1).reindex(days).fillna(0.0) for d in (A, B)])
    side = np.column_stack([np.maximum(0.01 / (d["close"] * d["quoted"]).reindex(days), 0.0002) for d in (A, B)])
    month = days.month.to_numpy()
    reset = np.r_[False, month[1:] != month[:-1]]                       # the first session of a month
    reset = np.r_[np.zeros(late, bool), reset[:len(reset) - late]]
    out, w = np.zeros(len(days)), np.zeros(2)
    for t in range(len(days)):
        gain = w @ r[t] - np.abs(w).sum() * borrow / YEAR               # shorts of 100% lie in bills, as does the capital: nothing above the bill rate
        w = w * (1 + r[t]) / (1 + gain)
        if reset[t]:
            new = np.array([-0.5, -0.5])
            gain -= k * np.abs(new - w) @ side[t]
            w = new
        out[t] = gain
    first = np.argmax(reset) + 1
    return lab.target_volatility(pd.Series(out, days).iloc[first:])


# ------------------------------------------------------------------------------------------------ the list
def tables(p: dict[str, pd.DataFrame], cls: dict[str, str], end: str = DEV_END) -> dict[str, pd.DataFrame]:
    f, z = financing(p, end), scaled(p)
    pct = np.sqrt(((p["chg"] / p["price"].shift().abs()).where(p["ok"] > 0) ** 2).ewm(span=250, min_periods=60).mean())
    idx, met = f[list(INDEX)], f[METAL]
    t = {}
    for name, s, w in (("", 20, 250), ("_fast", 5, 250), ("_slow", 60, 250), ("_short", 20, 125), ("_long", 20, 500)):
        t["idx_ts" + name] = -10 * richness(idx, s, w)
    for name, s in (("", 20), ("_fast", 5), ("_slow", 60)):
        t["idx_xs" + name] = 10 * cheapest(idx, s)
        t["met_ts" + name] = -10 * richness(met, s)
    t["gold_ts"] = -10 * richness(met[["GC"]])
    t["fin_ts"] = pd.concat([t["idx_ts"], t["met_ts"]], axis=1)
    groups = {g: [s for s in cls if cls[s] == g] for g in dict.fromkeys(cls.values()) if g not in ("GAUGE", "VOL")}
    for name, w in (("", 250), ("_short", 125), ("_long", 500)):
        t["bab_rates" + name] = flat_beta(z, pct, ["ZT", "ZF", "ZB", "UB"], w, ["ZT", "ZF"], ["ZB", "UB"])
        t["bab_all" + name] = pd.concat([flat_beta(z, pct, g, w) for g in groups.values() if len(g) >= 4], axis=1)
    t["bab_index"] = flat_beta(z, pct, groups["EQUITY"], 250)
    goods = [s for g in groups if g not in ("EQUITY", "RATES", "FX") for s in groups[g]]
    for n in (10, 20, 40):
        t[f"spring_{n}"] = spring(p, z, goods, n)
    t["parity"] = pd.DataFrame({"ES": 10.0, "ZN": 10.0, **{s: 4.0 for s in ("GC", "CL", "HG", "ZC")}}, z.index).where(z.notna())
    return t


def run(end: str = DEV_END) -> pd.DataFrame:
    lab.guard(end)
    panel = load_panel(lab._stem(end))
    cls = dict(zip(panel["sym"], panel["cls"]))
    p = lab.prices(end)
    out = {k: lab.futures(x, end)["net"] for k, x in tables(p, cls, end).items()}
    out |= {"pair_2x": twins("SSO", "SDS", end), "pair_3x": twins("SPXL", "SPXS", end)}
    return pd.DataFrame(out).fillna(0.0)


def main(argv: list[str]) -> int:
    if argv:
        print(__doc__)
        return 2
    lab.finish("margin", run(), CANDIDATES)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
