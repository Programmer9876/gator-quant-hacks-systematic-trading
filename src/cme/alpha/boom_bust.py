"""
boom_bust.py -- booms, busts and protection that should pay for itself.

    python -m src.cme.alpha.boom_bust             # all lists on the development years -> results/cme/alpha/boom_bust.csv
    python -m src.cme.alpha.boom_bust council     # the drawdown overlays on the council of the futures contest (needs its arena files)

THE FIRST LIST (settings and signs written before any result was seen; the sign is always the one of the text)
 Protection
  paid_hedge        every future that moves against stocks is held long, every one that moves with them short, but only while the roll yield PAYS
                    for that side (correlation of 5-day moves, two years). Who needs protection overpays for the famous ones, not for these.
  paid_hedge_1y     the same with one year of correlation (neighbour).
  paid_hedge_trend  the same, and the last half year must agree.
  vix_low           long the VIX future only while it costs less than a forecast of the VIX (Cheng 2019: the premium FALLS when danger rises).
  vix_low_stocks    stocks all the time plus one unit of risk of vix_low.
  put_cheap         25-delta puts of 60 days while options cost less than the fund moved lately.            (real quotes, SPY)
  put_spread_storm  buy a 40-delta, sell a 15-delta put of 45 days while the near term is dearer than three months.
  backspread        sell one 45-delta put, buy two of 20 delta, 60 days, in calm times only: the tail for (almost) nothing.
 Drawdown control of a plain mix of trend and carry (the mix itself is shown as `mix`, it is not new)
  dd_half           half size while the mix is more than 8% below its top, until it is less than 4% below.
  dd_slope          size falls in a straight line from 1 at the top to 0.25 at 15% below it.
  crowd_cut         half size while the average absolute correlation of all markets (60 days) is in the highest fifth of five years.
  panic_cut         half size for 42 days after a panic has ended (see panic_end): that is when trends turn.
 Booms
  fund_calm         sector and country funds 30% ahead of SPY over two years, with volatility NOT up on the year before: long against SPY.
  fund_wild         the same run-up with volatility up, volume up and speeding up, once the price is below its 50-day average: short against SPY
                    (Greenwood, Shleifer, You 2019: a run-up alone says nothing, these marks say "crash").
  fund_wild_only    fund_wild without waiting for the break.
  boom_quiet        futures: a year's move of more than one normal year on volatility that did not rise: with it. Same for falls.
  boom_loud         a rise of that size on volatility up by a quarter, then a close below the 50-day average: short for up to 63 days.
  pair_ride         a market a normal year ahead of its class (relative line): with it until the relative line crosses its 100-day average.
  pair_burst        that boom broken: against it for up to half a year, or until the line is back above the average.
 Busts
  panic_end         the VIX was above 30 and is now a third below its peak of the last 63 days: long stocks for 63 days.
  crisis_unwind     at the same moment: AGAINST the last quarter's moves of all markets for 42 days (Daniel, Moskowitz 2016: momentum crashes).
  fund_rebound      funds 40% below their three-year high, volatility a third below its peak, above the 50-day average: long against SPY, 126 days.
  cycle_turn        commodities in the lowest third of five years whose curve moved towards scarcity over half a year: long; the mirror: short.
 Regimes
  fragile           few forces explain more of all markets than usual (absorption ratio, Kritzman et al. 2011): notes instead of stocks.
  strange_days      unusual moves of the whole cross-section (turbulence, Kritzman and Li 2010) persist: notes instead of stocks.

REPAIR after the first run (no rule changed): an option book shows returns of the size of rounding before its first trade; sized by them it was twenty
times too big at the start (put_cheap had a skew of -19). `started` now begins at the first day that moves by more than 0.01%.

THE SECOND LIST (made after the first results, before its own; learned: fading and drawdown control lose, cheap VIX futures and the absorption
ratio were the only ones with something left beyond the known sources, both far from proof. So: their neighbours, and protection chosen by its price)
  vix_low_20, vix_low_60    vix_low with a forecast 20 or 60 days ahead instead of 30 (neighbours).
  vix_low_5         vix_low only when the future is at least 5% below the forecast (neighbour).
  vix_low_hedged    vix_low plus as many stocks as cancel its fall when stocks rise (beta of a year): is it the insurance that is cheap?
  vix_after_storm   short the VIX future for 63 days after a panic has ended: insurance is dearest when the house has just burned.
  cheapest_shield   stocks, plus one unit of notes, yen, francs, gold or the short side of copper or the Australian dollar: always the one with the best
                    sum of roll yield and protection (minus the correlation with stocks), chosen every 21 days.
  crisis_trend      only those trends (half a year) that protect: long what moves against stocks, short what moves with them.
  fragile_pure      only the days of `fragile`: short stocks, long notes; otherwise nothing.
  fragile_fast      fragile with an absorption ratio of 120 days (neighbour).
  fragile_half      fragile from half a standard deviation on (neighbour).
  narrow_boom       stocks within 3% of their high of a year while fewer than half of the sector funds are above their 200-day average: notes instead.

RESULT (development years, after costs; 36 rules and 7 overlays on the council). Nothing passes, CANDIDATES stays empty.
  Cheap VIX futures come closest: vix_low_5 has a Sharpe ratio of 0.45 and a t-value of 2.3 beyond the known sources, and crash-like skew on the
  right side. But all of it is 2008: without that year -0.13, the second half loses, one more day of delay leaves 0.14, luck explains it with 17%.
  Riding a boom: 0.65 before and 0.36 after costs in futures, explained by trend. Leaders of a class: 0.47 before, 0.10 after costs.
  Selling a broken boom, buying a bust, going against the trends after a panic: all lose, already before costs.
  The marks of Greenwood, Shleifer and You do not earn money in funds (0.0). Regime switches between stocks and notes: 0.67 at best, which is stocks and bonds.
  Drawdown control: of the 7 overlays on the council none has a smaller drawdown than the council held at the same average size all the time, and
  two time it significantly badly (t -2). Less risk is had by holding less, not by selling after losses.
  Not covered: the junk test does not reach the three option books (the engine reads their file itself); the test with shorter data does, and is clean.
All futures books are sized by the simulator, fund and option books by target_volatility.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from src.cme import alpha_lab as lab
from src.cme.data import DEV_END

YEAR = 252
CANDIDATES: dict[str, str] = {}
CLASSES = {"EQUITY": "ES NQ YM RTY EMD", "RATES": "ZT ZF ZN TN ZB UB", "FX": "6A 6B 6C 6E 6J 6S 6N 6M 6L", "METALS": "GC SI HG PL PA",
           "ENERGY": "CL NG RB HO", "GRAINS": "ZC ZW KE ZS ZM ZL ZO ZR", "MEATS": "HE LE GF"}         # without the money-market contracts: no risk to speak of
CLASS = {s: c for c, t in CLASSES.items() for s in t.split()}
COMMODITY = [s for s, c in CLASS.items() if c in ("METALS", "ENERGY", "GRAINS", "MEATS")]
SECTORS = "XLB XLE XLF XLI XLK XLP XLU XLV XLY SMH IBB XBI ITB KRE XME XOP OIH GDX IYR IYT IYZ TAN URA PBW IGV".split()
COUNTRIES = "EWA EWC EWD EWG EWH EWI EWJ EWK EWL EWM EWN EWO EWP EWQ EWS EWT EWU EWW EWY EWZ EZA FXI TUR EPI THD EIDO ECH EPU".split()
FUNDS = SECTORS + COUNTRIES          # those that Yahoo still has: dead ones (coal, Russia) are missing
SIZE_COST = 0.0010                   # cost of taking a whole mix of futures from nothing to full size, share of capital


# ------------------------------------------------------------------------------------------------ building blocks (all known at the close of their day)
def base(end: str) -> dict[str, pd.DataFrame]:
    """price, chg, carry, ok of the panel; sd = daily risk in points, z = move in units of the risk known before, line = sum of z, roll = yearly yield / yearly risk."""
    p = lab.prices(end)
    ok = p["ok"].eq(1)
    chg = p["chg"].where(ok)
    sd = (chg**2).ewm(span=63, min_periods=40, ignore_na=True).mean() ** 0.5
    sd = sd.ffill(limit=10).where(lambda x: x > 0)
    z = (chg / sd.shift()).clip(-8, 8)
    return {**p, "chg": chg, "sd": sd, "z": z, "line": z.fillna(0).cumsum().where(sd.notna()),
            "roll": (p["carry"] / (sd * YEAR**0.5)).rolling(20, min_periods=5).mean()}


def balanced(x: pd.DataFrame) -> pd.DataFrame:
    """Every class the same say, whatever its number of markets. 10 = one unit of risk."""
    n = pd.Series({c: sum(CLASS.get(s) == c for s in x) for c in CLASSES})
    return x.mul([10.0 / n[CLASS[s]] ** 0.5 for s in x], axis=1)


def hold(start: pd.DataFrame, stop: pd.DataFrame, days: int = 10**9) -> pd.DataFrame:
    """1 from a day with `start` until `stop` or for `days` days; a new start sets the clock back. stop wins."""
    s, e = start.to_numpy(bool), stop.to_numpy(bool)
    out, left = np.zeros(s.shape), np.zeros(s.shape[1], np.int64)
    for t in range(len(s)):
        left = np.where(e[t], 0, np.where(s[t], days, np.maximum(left - 1, 0)))
        out[t] = left > 0
    return pd.DataFrame(out, start.index, start.columns)


def corr_with(z: pd.DataFrame, to: str, days: int) -> pd.DataFrame:
    five = z.fillna(0).rolling(5).sum()
    return five.rolling(days, min_periods=days // 2).corr(five[to]).where(z.notna().rolling(days).sum() > days // 2)


def panic_over(vix: pd.Series, level: float = 30.0, fall: float = 1 / 3, window: int = 63) -> pd.Series:
    """The day on which the VIX is first a third below a peak above 30."""
    peak = vix.rolling(window, min_periods=20).max()
    calm = (peak > level) & (vix < peak * (1 - fall))
    return calm & ~calm.shift(fill_value=False)


# ------------------------------------------------------------------------------------------------ futures books
def paid_hedge(b: dict, days: int = 504, trend: bool = False) -> pd.DataFrame:
    s = list(CLASS)
    c = corr_with(b["z"], "ES", days)[s]
    side = -np.sign(c).where(c.abs() > 0.1, 0.0)
    want = side * (c.abs().clip(upper=0.5) / 0.5) * (side * b["roll"][s] > 0)
    if trend:
        want = want * (side * b["line"][s].diff(126) > 0)
    return balanced(want).drop(columns=CLASSES["EQUITY"].split())


def vix_forecast(vix: pd.Series, ahead: int = 30, first: int = 1000) -> pd.Series:
    """The VIX `ahead` trading days on: log VIX on its level and its average of a year, coefficients from the past only, new every 63 days."""
    y = np.log(vix.ffill())
    X = pd.DataFrame({"one": 1.0, "now": y, "mean": y.rolling(YEAR).mean()})
    goal, out = y.shift(-ahead), pd.Series(np.nan, vix.index)
    for t in range(first, len(y), 63):
        a = X.iloc[: t - ahead].assign(goal=goal.iloc[: t - ahead]).dropna()          # goals known at the close of day t - 1
        if len(a) < 500:
            continue
        coef = np.linalg.lstsq(a[["one", "now", "mean"]].to_numpy(), a["goal"].to_numpy(), rcond=None)[0]
        out.iloc[t : t + 63] = X.iloc[t : t + 63].to_numpy() @ coef
    return np.exp(out)


def vix_low(b: dict, margin: float = 0.0, ahead: int = 30) -> pd.Series:
    v, f = b["price"]["VX"].where(b["ok"]["VX"].eq(1)).ffill(limit=5), vix_forecast(b["price"]["_VIX"], ahead)
    return ((v / f - 1) < -margin).astype(float).where(v.notna() & f.notna())


def boom(b: dict) -> dict[str, pd.DataFrame]:
    s = list(CLASS)
    line, sd = b["line"][s], b["sd"][s]
    adj = b["chg"][s].fillna(0).cumsum()
    year = line.diff(252) / 252**0.5
    louder = sd / sd.shift(252)
    fast = adj.rolling(50).mean()
    quiet = np.sign(year) * ((year.abs() > 1) & (louder <= 1.0))
    loud = (year > 1) & (louder > 1.25)
    armed = loud.rolling(63, min_periods=1).max().eq(1)
    broken = (adj < fast) & (adj.shift() >= fast.shift())
    return {"boom_quiet": balanced(quiet.astype(float)), "boom_loud": balanced(-hold(armed & broken, adj > fast, 63))}


def pairs(b: dict) -> dict[str, pd.DataFrame]:
    """The line of a market against the average line of its class; the trade is the market against equal parts of the others."""
    ride, burst = {}, {}
    for c, t in CLASSES.items():
        s = t.split()
        z = b["z"][s]
        n = z.notna().sum(axis=1)
        rel = z.sub(z.mean(axis=1), axis=0).where(n >= 3)
        rel = rel / rel.rolling(252, min_periods=126).std().shift()                # in units of its own risk
        line = rel.fillna(0).cumsum()
        far, m = line.diff(252) / 252**0.5, line.rolling(100).mean()
        up, down = far > 1, far < -1
        r = hold(up & (line > m), line < m) - hold(down & (line < m), line > m)
        was_up, was_down = up.rolling(126, min_periods=1).max().eq(1), down.rolling(126, min_periods=1).max().eq(1)
        cross_down, cross_up = (line < m) & (line.shift() >= m.shift()), (line > m) & (line.shift() <= m.shift())
        x = hold(was_down & cross_up, line < m, 126) - hold(was_up & cross_down, line > m, 126)
        for out, p in ((ride, r), (burst, x)):
            p = p.where(z.notna(), 0.0)
            net = p.sub(p.mean(axis=1), axis=0).where(z.notna(), 0.0)              # as much risk long as short inside the class
            out.update({k: net[k] for k in s})
    return {"pair_ride": balanced(pd.DataFrame(ride)), "pair_burst": balanced(pd.DataFrame(burst))}


def panics(b: dict) -> dict[str, pd.DataFrame]:
    s = list(CLASS)
    over = panic_over(b["price"]["_VIX"])
    es = hold(over.to_frame("ES"), (~over & False).to_frame("ES"), 63) * 10
    against = -np.sign(b["line"][s].diff(63)) * np.minimum(b["line"][s].diff(63).abs() / 63**0.5, 1.5)
    frozen = against.where(over, axis=0).ffill(limit=41).fillna(0.0)               # the moves up to that day, kept for 42 days
    return {"panic_end": es, "crisis_unwind": balanced(frozen)}


def cycle_turn(b: dict) -> pd.DataFrame:
    adj = b["chg"][COMMODITY].fillna(0).cumsum()
    lo, hi = adj.rolling(1260, min_periods=756).min(), adj.rolling(1260, min_periods=756).max()
    place = ((adj - lo) / (hi - lo)).where(b["sd"][COMMODITY].notna())
    turn = b["roll"][COMMODITY].diff(126)                                          # half a year ago to today
    turn = turn - turn.rolling(YEAR, min_periods=126).mean()
    return balanced(((place < 1 / 3) & (turn > 0)).astype(float) - ((place > 2 / 3) & (turn < 0)).astype(float))


def absorption(z: pd.DataFrame, days: int = 250, parts: float = 0.2) -> pd.Series:
    """Share of the variance of all markets that the first fifth of their common forces explain, every fifth day."""
    out = pd.Series(np.nan, z.index)
    v = z.fillna(0).to_numpy()
    here = z.notna().rolling(days).mean().to_numpy() > 0.8
    for t in range(days, len(z), 5):
        k = here[t]
        if k.sum() >= 10:
            e = np.linalg.eigvalsh(np.corrcoef(v[t - days + 1 : t + 1, k].T))[::-1]
            out.iloc[t] = e[: max(1, round(parts * k.sum()))].sum() / k.sum()
    return out.ffill()


def turbulence(z: pd.DataFrame, days: int = 750) -> pd.Series:
    """Distance of the day's moves from the usual ones, by the covariances of the three years before (new every 21 days)."""
    out, v = pd.Series(np.nan, z.index), z.fillna(0).to_numpy()
    here = z.notna().rolling(days).mean().to_numpy() > 0.8
    for t in range(days, len(z), 21):
        k = here[t - 1]
        if k.sum() >= 10:
            c = np.cov(v[t - days : t, k].T)
            inv = np.linalg.inv(0.8 * c + 0.2 * np.diag(np.diag(c)))
            q = v[t : t + 21][:, k]
            out.iloc[t : t + 21] = np.einsum("ij,jk,ik->i", q, inv, q) / k.sum()
    return out


def notes_when(bad: pd.Series, known: pd.Series) -> pd.DataFrame:
    bad = bad.astype(float).where(known)
    return pd.DataFrame({"ES": 10 * (1 - bad), "ZF": 10 * bad})


def fragile(b: dict, days: int = 250, level: float = 1.0) -> tuple[pd.Series, pd.Series]:
    a = absorption(b["z"][list(CLASS)], days)
    jump = (a.rolling(15).mean() - a.rolling(YEAR).mean()) / a.rolling(YEAR).std()
    return jump > level, jump.notna()


SHIELDS = {"ZN": 1, "6J": 1, "6S": 1, "GC": 1, "HG": -1, "6A": -1}


def cheapest_shield(b: dict) -> pd.DataFrame:
    side = pd.Series(SHIELDS)
    score = (b["roll"][list(SHIELDS)] - corr_with(b["z"], "ES", YEAR)[list(SHIELDS)]) * side
    best = score.eq(score.max(axis=1), axis=0).astype(float) * side * 10
    best = best.where(score.notna().any(axis=1), axis=0)[np.arange(len(score)) % 21 == 0].reindex(score.index).ffill()
    return best.assign(ES=best["ZN"] * 0 + 10)


def crisis_trend(b: dict) -> pd.DataFrame:
    s = [k for k in CLASS if CLASS[k] != "EQUITY"] + ["ES"]
    c = corr_with(b["z"], "ES", 504)[s]
    side = -np.sign(c).where(c.abs() > 0.1, 0.0)
    return balanced(side * (side * b["line"][s].diff(126) > 0))


def second(b: dict, end: str) -> dict[str, pd.DataFrame]:
    low = vix_low(b)
    z = b["z"]
    five = z[["VX", "ES"]].fillna(0).rolling(5).sum()
    beta = (five["VX"].rolling(YEAR, min_periods=126).cov(five["ES"]) / five["ES"].rolling(YEAR, min_periods=126).var()).clip(-1.5, 0)
    over = panic_over(b["price"]["_VIX"]).to_frame("VX")
    storm = -10 * hold(over, over & False, 63).where(b["ok"]["VX"].eq(1).cumsum() > 0)
    bad, known = fragile(b)
    line = pd.DataFrame({t: lab.yahoo(t, end)["close"] for t in SECTORS}).reindex(b["z"].index).ffill(limit=5)
    mean = line.rolling(200).mean()
    broad = (line > mean).sum(axis=1) / mean.notna().sum(axis=1).where(lambda n: n >= 9)
    es = b["chg"]["ES"].fillna(0).cumsum()
    near = (es.rolling(YEAR).max() - es) < 0.03 * b["price"]["ES"]
    return {"vix_low_20": pd.DataFrame({"VX": 10 * vix_low(b, ahead=20)}), "vix_low_60": pd.DataFrame({"VX": 10 * vix_low(b, ahead=60)}),
            "vix_low_5": pd.DataFrame({"VX": 10 * vix_low(b, 0.05)}), "vix_low_hedged": pd.DataFrame({"VX": 10 * low, "ES": -10 * low * beta}),
            "vix_after_storm": storm, "cheapest_shield": cheapest_shield(b), "crisis_trend": crisis_trend(b),
            "fragile_pure": pd.DataFrame({"ES": -10.0 * bad, "ZF": 10.0 * bad}).where(known, axis=0),
            "fragile_fast": notes_when(*fragile(b, 120)), "fragile_half": notes_when(*fragile(b, level=0.5)),
            "narrow_boom": notes_when(near & (broad < 0.5), broad.notna())}


def regimes(b: dict) -> dict[str, pd.DataFrame]:
    z = b["z"][list(CLASS)]
    t = turbulence(z).ewm(span=10).mean()
    rank = t.rolling(756, min_periods=YEAR).rank(pct=True)
    return {"fragile": notes_when(*fragile(b)), "strange_days": notes_when(rank > 0.8, rank.notna())}


# ------------------------------------------------------------------------------------------------ drawdown control
def mix(b: dict, end: str) -> pd.Series:
    """A plain trend and carry book with equal weights: average sign of four trends, and the roll yield."""
    s = list(CLASS)
    trend = sum(np.sign(b["line"][s].diff(n)) for n in (32, 64, 126, 252)) / 4 * 10
    carry = (b["roll"][s] * 10).clip(-20, 20)
    r = [lab.futures(x, end, direct=False)["net"] for x in (trend, carry)]
    return lab.target_volatility((r[0] + r[1]) / 2)


def depth(r: pd.Series) -> pd.Series:
    eq = r.fillna(0).cumsum()
    return eq.cummax().clip(lower=0) - eq


def dd_half(r: pd.Series, out: float = 0.08, back: float = 0.04) -> pd.Series:
    d, size, now = depth(r).to_numpy(), np.ones(len(r)), 1.0
    for t in range(len(d)):
        now = 0.5 if d[t] > out else 1.0 if d[t] < back else now
        size[t] = now
    return pd.Series(size, r.index)


def dd_slope(r: pd.Series, floor: float = 0.25, deep: float = 0.15) -> pd.Series:
    return (1 - (1 - floor) * depth(r) / deep).clip(lower=floor)


def crowd_cut(b: dict) -> pd.Series:
    z = b["z"][list(CLASS)]
    v, n = z.to_numpy(), pd.Series(np.nan, z.index)
    for t in range(60, len(z), 5):
        w = v[t - 59 : t + 1]
        w = w[:, np.isfinite(w).mean(0) > 0.8]
        if w.shape[1] >= 10:
            n.iloc[t] = np.abs(np.corrcoef(np.nan_to_num(w).T)[np.triu_indices(w.shape[1], 1)]).mean()
    n = n.ffill()
    return 1 - 0.5 * (n.rolling(1260, min_periods=504).rank(pct=True) > 0.8)


def panic_cut(b: dict) -> pd.Series:
    over = panic_over(b["price"]["_VIX"]).to_frame("x")
    return 1 - 0.5 * hold(over, over & False, 42)["x"]


def overlay(r: pd.Series, size: pd.Series) -> pd.Series:
    """The size decided at the close of day t is traded at the next close and earns from the day after."""
    s = size.reindex(r.index).ffill().fillna(1.0).shift(1 + lab._stress["delay"]).fillna(1.0)
    return s.shift().fillna(1.0) * r - s.diff().abs().fillna(0) * SIZE_COST * lab._stress["cost"]


# ------------------------------------------------------------------------------------------------ funds
def volume(ticker: str, end: str) -> pd.Series:
    """Shares traded a day, from the same answer of Yahoo that yahoo() has stored (splits are in it already)."""
    from src.cme.option_data import raw_folder
    q = json.loads((raw_folder() / (ticker.replace("^", "_").replace("=", "_") + ".json")).read_bytes())["chart"]["result"][0]
    day = pd.DatetimeIndex(pd.to_datetime(q["timestamp"], unit="s", utc=True).tz_convert(q["meta"]["exchangeTimezoneName"]).tz_localize(None).normalize())
    v = pd.Series(np.array(q["indicators"]["quote"][0]["volume"], float), day)
    v = v[~v.index.duplicated(keep="last")].sort_index().loc[:end]
    return lab._spoil(v.to_frame("v"), 0.3)["v"]


def fund_table(end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Total-return lines and dollars traded, on the days of SPY."""
    spy = lab.yahoo("SPY", end)
    line, dollars = {}, {}
    for t in ["SPY", *FUNDS]:
        d = lab.yahoo(t, end)
        line[t] = (1 + ((d["close"] + d["dividend"]) / d["close"].shift() - 1).fillna(0)).cumprod().reindex(spy.index)
        dollars[t] = (d["close"] * volume(t, end).reindex(d.index)).reindex(spy.index)
    return pd.DataFrame(line), pd.DataFrame(dollars)


def against_spy(side: pd.DataFrame, line: pd.DataFrame, end: str) -> pd.Series:
    """Equal risk per fund (1% of daily risk shared by at least five), SPY against it by the beta of a year; weekly changes, so that costs stay low."""
    r = line.pct_change(fill_method=None)
    risk = r.rolling(63).std()
    beta = (r[list(side)].rolling(YEAR, min_periods=126).cov(r["SPY"])).div(r["SPY"].rolling(YEAR, min_periods=126).var(), axis=0)
    w = side.div(np.maximum(side.abs().sum(axis=1), 5), axis=0) * (0.01 / risk[list(side)])
    w = w.clip(-0.5, 0.5).fillna(0.0)
    w["SPY"] = -(w * beta).sum(axis=1)
    week = np.arange(len(w)) % 5 == 0
    net = lab.funds(w[week & (np.arange(len(w)) > YEAR)], end)["net"]
    return started(net)


def started(net: pd.Series) -> pd.Series:
    """Sized from the first trade on."""
    net = net[(net.abs() > 1e-4).cumsum() > 0]
    return lab.target_volatility(net).clip(-0.2, 0.2)


def fund_books(end: str) -> dict[str, pd.Series]:
    line, dollars = fund_table(end)
    r = np.log(line).diff()
    lead = (np.log(line).diff(504)).sub(np.log(line["SPY"]).diff(504), axis=0)[FUNDS]
    half = np.log(line).diff(126).sub(np.log(line["SPY"]).diff(126), axis=0)[FUNDS]
    vol = r.rolling(126).std()[FUNDS]
    louder = vol / vol.shift(252)
    busy = (dollars.rolling(63).mean() / dollars.rolling(504).mean()).pipe(lambda x: x.div(x["SPY"], axis=0))[FUNDS]
    run_up = lead > np.log(1.3)
    wild = run_up & (louder > 1) & (busy > 1) & (half > lead / 4)                  # the last half year brought more than its quarter
    fast = line[FUNDS] < line[FUNDS].rolling(50).mean()
    short_vol = r.rolling(21).std()[FUNDS]
    bust = (line[FUNDS] < 0.6 * line[FUNDS].rolling(756, min_periods=YEAR).max()) & (short_vol < 2 / 3 * short_vol.rolling(126).max()) & ~fast
    first = bust & ~bust.shift(fill_value=False)
    sides = {"fund_calm": (run_up & (louder <= 1)).astype(float),
             "fund_wild": -hold(wild.rolling(63, min_periods=1).max().eq(1) & fast, ~fast & ~wild, 63) * fast,
             "fund_wild_only": -wild.astype(float),
             "fund_rebound": hold(first, first & False, 126)}
    return {k: against_spy(v.astype(float), line, end) for k, v in sides.items()}


PUTS = """put_cheap: legs=+1P:d25 dte=60 exit=21 if=vrp<0 ; put_spread_storm: legs=+1P:d40,-1P:d15 dte=45 exit=14 while=ts>100 ;
backspread: legs=-1P:d45,+2P:d20 dte=60 exit=21 if=ts<95""".replace("\n", " ")


def run(end: str = DEV_END) -> pd.DataFrame:
    lab.guard(end)
    b = base(end)
    low = vix_low(b)
    tables = {"paid_hedge": paid_hedge(b), "paid_hedge_1y": paid_hedge(b, 252), "paid_hedge_trend": paid_hedge(b, trend=True),
              "vix_low": pd.DataFrame({"VX": 10 * low}), "vix_low_stocks": pd.DataFrame({"VX": 10 * low, "ES": low * 0 + 10}),
              **boom(b), **pairs(b), **panics(b), "cycle_turn": cycle_turn(b), **regimes(b), **second(b, end)}
    out = {k: lab.futures(t, end)["net"] for k, t in tables.items()}
    m = mix(b, end)
    out["mix"] = m
    out |= {k: overlay(m, s) for k, s in (("dd_half", dd_half(m)), ("dd_slope", dd_slope(m)), ("crowd_cut", crowd_cut(b)), ("panic_cut", panic_cut(b)))}
    out |= fund_books(end)
    puts = lab.options(PUTS, "SPY", end)
    out |= {k: started(puts[k]) for k in puts}
    return pd.DataFrame(out).sort_index().loc[:end]


def council(name: str = "council_equal") -> pd.DataFrame:
    """The overlays on the finished council (python -m src.cme league, arena) against the council held at the same average size all the time."""
    from src.cme import engine
    from src.cme.data import OUT
    r = engine.read_series(OUT / "league_arena_net.csv").loc[:DEV_END, name]
    r, b = r[r.ne(0).cumsum() > 0], base(DEV_END)
    sizes = {"plain": r * 0 + 1, "dd_half 4/2": dd_half(r, 0.04, 0.02), "dd_half 6/3": dd_half(r, 0.06, 0.03), "dd_half 8/4": dd_half(r), "dd_slope 7": dd_slope(r, deep=0.07),
             "dd_slope 15": dd_slope(r), "crowd_cut": crowd_cut(b), "panic_cut": panic_cut(b)}
    rows = {}
    for k, s in sizes.items():
        o, m = overlay(r, s), s.reindex(r.index).ffill().fillna(1.0).mean()
        d, half = o - m * r, len(o) // 2
        ratio = lambda x: x.mean() / x.std() * YEAR**0.5      # noqa: E731
        rows[k] = {"size": m, "sharpe": ratio(o), "half1": ratio(o.iloc[:half]), "half2": ratio(o.iloc[half:]), "drawdown": depth(o).max(), "drawdown_same_size": depth(r * m).max(),
                   "t_of_timing": d.mean() / d.std() * len(d) ** 0.5 if d.std() > 1e-9 else 0.0}
    return pd.DataFrame(rows).T


def main(argv: list[str]) -> int:
    if argv[:1] == ["council"]:
        print(council().round(2).to_string())
        return 0
    lab.finish("boom_bust", run(), CANDIDATES)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
