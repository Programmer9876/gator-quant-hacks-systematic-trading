"""
margin.py -- margin, leverage and financing: what borrowed money costs, whether its price is a signal, and how much leverage helps.

    python -m src.cme.alpha.margin            # the list on the development years -> results/cme/alpha/margin.csv and the verdict
    python -m src.cme.alpha.margin stress     # attacks: junk future, double cost, one more day of delay, without the best year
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

THE SECOND LIST (made after the first results, before its own: in the first list only idx_xs pointed the right way, t 1.9, and it had five indexes that are nearly one)
  world_xs             the published effect was found in indexes of the whole world: long the third with the cheapest financing, short the dearest, by rank, equal
                       risk. No bill rates and dividends of the other countries here: the rate inside the quotes less that of the same season one and two years
                       before, which removes both as far as they last. Median of 20 quotes; world_xs_fast 5, world_xs_slow 60.
                       (Repaired after the first run: OMX and BOVESPA are out. The spread table gives them 2 to 10% and 0.6% of the price, which nobody can trade.
                       The verdict does not hang on it: with no costs at all and all 15 indexes the three had Sharpe ratios of 0.15 to 0.31.)
  world_ts             each index against its own past alone.
  idx_xz               idx_xs with richness against its own past in place of the level (a wrong dividend level drops out).
  note_ts              Treasury notes and bonds: financing = yield - roll yield - bills; short when dear (funds hold futures in place of notes); _fast, _slow.

RESULT (development years, after costs; 34 variants). Nothing passes. The price of credit can be measured well: S&P futures cost 0.4% a year above bills in the middle, 0.8% in
2007-2009. But it does not tell where prices go: the best variants, idx_xs and idx_xz, have t-values of 1.9 and 1.7 beyond the known (p_luck above 0.5), and each earned its money in one
half only. Across the world the effect is nil. Betting against beta earned nothing in rates and indexes and lost in all groups together; going against moves after a rise of the margin lost.
CANDIDATES is empty. REPEATED on the repaired code and data: no number moved by more than 0.05. The look-ahead test sees the positions of hold() too now: nothing found at the ends
1999-06-30, 2008-10-03, 2011-08-03, 2015-08-20 and 2018-02-02; shorter data change nothing.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from src.cme import alpha_lab as lab
from src.cme.data import DEV_END, clean_market, half_spread, load_panel
from src.cme.universe import Contract

YEAR = 252
INDEX = {"ES": "SPY", "NQ": "QQQ", "YM": "DIA", "RTY": "IWM", "EMD": "MDY"}        # the fund that shows the dividends
METAL = ["GC", "SI", "PL", "PA"]
WORLD = ["SP500", "FTSE100", "HANG", "IBEX", "MSCISING", "CAC", "AEX", "TOPIX", "NIKKEI", "FTSECHINAA", "EUROSTX", "SMI", "KOSPI"]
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


def note_financing(p: dict[str, pd.DataFrame], end: str = DEV_END) -> pd.DataFrame:
    """The same for Treasury futures; the yield of the usual maturity stands in for the coupon."""
    long = lab.yahoo("^TYX", end)["close"].reindex(p["price"].index).ffill(limit=5)
    y = {"ZF": p["price"]["_FVX"], "ZN": p["price"]["_TNX"], "ZB": long}
    return pd.DataFrame({s: (v / 100 - p["carry"][s] / p["price"][s] - p["price"]["_IRX"] / 100).where(p["ok"][s] > 0) for s, v in y.items()})


# ------------------------------------------------------------------------------------------------ indexes of the world
def world(end: str = DEV_END) -> dict[str, pd.DataFrame]:
    """price, chg, carry, roll of the indexes with calendar quotes, and `side`: half a spread and the commission as a share of the price."""
    lab.guard(end)
    q = {s: clean_market(Contract(s, s, "", "EQUITY", 1.0, 0.0, 0.0, s), end) for s in WORLD}
    d = {k: lab._spoil(pd.DataFrame({s: x[k] for s, x in q.items()}), signs=k != "price") if k != "roll" else pd.DataFrame({s: x[k] for s, x in q.items()}) for k in ("price", "chg", "carry", "roll")}
    half = pd.Series({s: half_spread(Contract(s, s, "", "EQUITY", 1.0, 0.0, 0.0, s)) for s in WORLD})
    days = d["price"].index.to_series()
    era = np.where(days < pd.Timestamp("1995-01-01"), 3.0, np.where(days < pd.Timestamp("2005-01-01"), 2.0, 1.0))
    return d | {"side": (half / d["price"] + 0.00005).mul(era, axis=0)}


def season_free(rate: pd.DataFrame, smooth: int = 20) -> pd.DataFrame:
    """The rate inside the quotes less the average of the same season one and two years before."""
    m = pd.DataFrame({s: rate[s].dropna().rolling(smooth, min_periods=smooth).median().reindex(rate.index).ffill(limit=20) for s in rate})
    def before(years: int) -> pd.DataFrame:
        x = m.copy()
        x.index = x.index + pd.Timedelta(days=364 * years)
        return x.reindex(m.index.union(x.index)).ffill(limit=5).reindex(m.index)
    one, two = before(1), before(2)
    return m - (one + two.fillna(one)) / 2


def hold(units: pd.DataFrame, d: dict[str, pd.DataFrame], lag: int = 1) -> pd.Series:
    """Daily net return at 10% volatility: units of equal risk, decided at the close, traded `lag` closes later, moved only when off by a tenth of a unit."""
    k, lag = lab._stress["cost"], lag + lab._stress["delay"]
    lab._note(units)                                                    # for the peek test
    r = d["chg"] / (d["price"] - d["chg"]).abs()
    vol = np.sqrt(np.maximum((r**2).ewm(span=63, min_periods=40).mean(), (r**2).expanding(40).mean()))
    want = units.shift(lag).where(d["price"].notna())
    pos, out = np.zeros(units.shape[1]), np.zeros(len(units))
    W, V, R, S, L = want.to_numpy(), vol.shift(lag).to_numpy(), r.fillna(0).to_numpy(), d["side"].fillna(0).to_numpy(), d["roll"].fillna(0).to_numpy()
    U, risk = units.shift(lag).ffill(limit=5).isna().to_numpy(), 0.10 / YEAR**0.5
    for t in range(len(out)):
        out[t] = pos @ R[t] - k * (np.abs(pos) * L[t]) @ S[t]
        goal = W[t] * risk / V[t]
        new = np.where(np.isfinite(goal), np.where(np.abs(goal - pos) > 0.1 * risk / V[t], goal, pos), np.where(U[t] & (S[t] > 0), 0.0, pos))
        out[t] -= k * np.abs(new - pos) @ S[t]
        pos = new
    x = pd.Series(out, units.index)
    on = x.ne(0)
    return lab.target_volatility(x.loc[on.idxmax():]) if on.any() else x


def world_list(end: str = DEV_END) -> dict[str, pd.Series]:
    d = world(end)
    rate = -d["carry"] / d["price"]
    out = {}
    for name, s in (("", 20), ("_fast", 5), ("_slow", 60)):
        x = season_free(rate, s)
        k = x.rank(axis=1)
        n = x.notna().sum(axis=1)
        w = -k.sub(k.mean(axis=1), axis=0).div(n, axis=0) * 2
        out["world_xs" + name] = hold(w.where(n >= 4), d)
        if not name:
            sd = x.expanding(250).std()
            out["world_ts"] = hold((-x / sd).clip(-2, 2), d)
    return out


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
    t["idx_xz"] = 10 * cheapest(richness(idx), 1)
    note = note_financing(p, end)
    for name, s in (("", 20), ("_fast", 5), ("_slow", 60)):
        t["note_ts" + name] = -10 * richness(note, s)
    return t


def run(end: str = DEV_END) -> pd.DataFrame:
    lab.guard(end)
    panel = load_panel(lab._stem(end))
    cls = dict(zip(panel["sym"], panel["cls"]))
    p = lab.prices(end)
    out = {k: lab.futures(x, end)["net"] for k, x in tables(p, cls, end).items()}
    out |= {"pair_2x": twins("SSO", "SDS", end), "pair_3x": twins("SPXL", "SPXS", end)} | world_list(end)
    return pd.DataFrame(out).fillna(0.0)


def stress(end: str = DEV_END) -> pd.DataFrame:
    """Sharpe ratios under attack, and the columns that know the future (must be none)."""
    sh = lambda x: x[x.ne(0).cumsum() > 0].mean() / x[x.ne(0).cumsum() > 0].std() * YEAR**0.5                       # noqa: E731
    r = run(end)
    d = pd.DataFrame({"net": r.apply(sh)})
    with lab.stressed(cost=2):
        d["double_cost"] = run(end).apply(sh)
    with lab.stressed(delay=1):
        d["day_later"] = run(end).apply(sh)
    d["no_best_year"] = r.apply(lambda x: sh(x[x.index.year != x.groupby(x.index.year).sum().idxmax()]))
    print(d.round(2).to_string())
    print("junk future:", lab.peek(run, end=end))
    return d


def main(argv: list[str]) -> int:
    if argv == ["stress"]:
        stress()
        return 0
    if argv == ["account"]:
        from src.cme import margin_account
        return margin_account.main([])
    if argv:
        print(__doc__)
        return 2
    lab.finish("margin", run(), CANDIDATES)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
