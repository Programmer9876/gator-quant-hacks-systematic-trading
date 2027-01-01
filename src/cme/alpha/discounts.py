"""
discounts.py -- closed-end funds: the price against the value of the assets.

    python -m src.cme.alpha.discounts fetch     # Yahoo's daily asset values (ticker X...X) up to the end of 2018, kept on disk. Later ones only for the
                                                # locked test of the book:  python -m src.cme.alpha_book fetch main
    python -m src.cme.alpha.discounts audit     # what is wrong with the asset values (no strategy)
    python -m src.cme.alpha.discounts split     # question 1: how much of January is the assets, how much the discount
    python -m src.cme.alpha.discounts           # the list below on the development years -> results/cme/alpha/discounts.csv
    python -m src.cme.alpha.discounts slow      # question 2 without hedge and size: do wide discounts earn more than their assets?
    python -m src.cme.alpha.discounts attack    # double and threefold cost, one more day, without the best year and the best fund, against the losers
    python -m src.cme.alpha.discounts peek      # and: shorter

IN TIME. The asset value of a day comes out in the evening. It counts for a decision after that day, traded at the next close; `attack` waits another day.
MONEY, costs, borrowing and size as in funds.py. Closed-end funds are bought only, never sold short; the hedge is an index fund.

RESULT (development years, 29 variants on two lists). No new idea; the January rule is confirmed and gets simpler.
 1. JANUARY is mostly the discount. Municipal funds, all with asset values: 5.2% a season, 3.2 from the discount (18 of 20 seasons up), 2.1 from the assets;
    taxable 5.2 = 3.3 (17 of 18) + 1.9. Without 2009: 3.8 = 2.5 + 1.3 and 4.0 = 2.4 + 1.6. From 2010 the discount gives only 1.3 (t 2.1) and 1.6 (t 4.1), about
    half. No other month has a discount that closes with t above 1.5. Bought from mid-December the assets rise as well: MUB takes out most of it for
    municipal funds, HYG only a part for taxable ones, IEF hardly anything.
 2. SLOW HOLDING: the wide third earns 3.5 to 5.6% a year more than its assets before costs (t 2.0 to 3.2), but outside the January weeks nothing that can be
    told from luck in bond funds. Hedged and after costs: Sharpe -0.1 to 0.3. They do beat the other funds, but those cannot be sold short.
 3. CHOICE BY DISCOUNT in January: no better than by loss (0.0 and -0.2% a season); 0.5% a season better than all funds (t 3.3 and 1.9 without 2009).
 4. MOOD: wrong or nothing. Buying when discounts are wide lost in credit (t -2.1) and in municipal bonds (-1.6): they went on widening in 2008.
Second list: january_all has Sharpe 1.4, t 3.2; without 2009 t 4.5; at double costs 1.3, at three times the costs 1.2, a day later 1.4. 2009 is over a third of the profit. Leaving out the autumn
helps the slow rules to 0.8 (t 2.1), below the bar, and the idea came from the table of the months.
ONE TRADE, ONE LINE. Three topics found the January trade: funds.py (losers from 15 December, hedged), events.py (all funds from the 7th last session of December, no hedge)
and this one. The lines move together (0.5 to 0.9), so they are one family, and january_all stands for it: both groups, no choice among the funds, hedged. It was named here
before the three were compared; the others stay in their tables. The partnerships of tax_selling.py have the same days and the same reason, but other papers (0.2).
AFTER THE REPAIRS of the shared code and data all numbers above were made again: no variant moved by more than 0.05 in Sharpe ratio when the factors under FOOTING are there.
In question 2 the range was 4 to 5% (t 2.4 to 3.4) before; the asset values of ADX are not on this computer any more, the rest of that change was not traced.
LIMITS (found when the result was checked again). The line holds 2.5 to 4.6 times the capital in closed-end funds (4.6 at the start of the season of 2009; a usual margin account allows 2) and is at
26% volatility while it runs; 10% is the average with the eleven months without a trade. All funds together lost 39% in the 30 sessions up to 2008-10-10: at the usual 2.6 times the
capital that is everything, and no January up to 2018 had such weeks. Without 2009 the sum of the seasons grows steadily, but since 2014 the Sharpe ratio is 0.8 and the last full season lost. An
account of a million dollars buys 3% of a fund's usual day (one fund in ten: 10%), before 2005 16 to 21%; five million need two days at a tenth of the turnover, in the small funds a week. Money at 1.5% above bills: 1.34; four times the costs: 1.15.
MISSING FUNDS: 68 of 163 funds have no prices or no asset values at Yahoo; most were probably merged or wound up (not checked). A fund that is wound up or opened pays its full asset value, so the gain of wide discounts is
rather too small here; funds that lost their assets are missing too, which works the other way. January against the other months is hardly touched.

FOOTING. Discount = log(price / asset value), both without dividends added back: both fall on the same day when a dividend leaves. Yahoo's old prices
contain the splits made since 2018, the asset values (asked for up to 2018) do not: MIN, MMT, MGF, BKT, NCV, NCZ would stand at three to six times their
assets. The prices are brought back by that factor. Splits before 2018 are in both. A price file that was cut at 2018 without keeping the factor of the later splits (key
locked_after and the split itself) leaves these six funds without a discount and makes their trades too cheap: taxable_group and taxable_own move by 0.07, january_all by 0.003.
LATER YEARS. The asset values end with 2018. january_all needs only the list of funds that have them, and that list then stays as it was; all rules that look at a discount
have nothing to do after 2018 and cannot be tested there.
CHECK OF THE DATA (before any result). Asset values are daily, from 1998 to 2003 on or from 2007 on, dated on the right day: they go with the index fund of the
same day (0.2 to 0.6) and not with that of the next (0.0; taxable up to 0.09). Weekly values: PFD, PFO always, MXE 2009 to 2013; such funds are left out
while their value stands still on three days of four. Single wrong values exist: signals use the middle one of five days.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from src.cme import alpha_lab as lab
from src.cme.alpha import funds as F
from src.cme.data import DEV_END

# Only five country funds have asset values, too few for thirds: they are one group with the American stock funds, each hedged by its own index.
GROUPS = {"muni": F.MUNI, "taxable": F.TAXABLE, "stock": [*F.CLOSED_STOCK, *F.CLOSED_COUNTRY]}
OTHER_NAME = {"ADX": "XADEX", "TY": "XTYCX"}        # asset values that are not called X + ticker + X
FUNDS = list(dict.fromkeys(t for g in GROUPS.values() for t in g))
CANDIDATES: dict[str, str] = {
    "january_all": "the January rule of funds.py without any choice: all municipal and all taxable closed-end bond funds with a year of asset values, bought a close after the first from 15 December, "
                   "sold after 29 January, IEF short by slope (takes the place of muni_january and taxable_january, not beside them)",
}

FIRST = """
THE FIRST LIST, written after the check of the data and before any result. Known from papers: discounts come back with a half-life of about eight months
(Pontiff 1995), and municipal funds rise in January while their assets do not (Starks, Yong, Zheng 2006).
Discount: the middle one of the last five days. "own" = against its own average of 250 days, in units of its own spread over these days.
"group" = the plain level against the other funds of its group. Decided every 20 days, equal weights, bought only. Hedge by slope: municipal MUB, taxable
HYG (IEF until these are half a year old), American stock funds SPY, country funds the exchange-traded fund of the country (both in one group, "stock").
QUESTION 1, a measurement and no variant: the January rule of funds.py on the funds with asset values, and all funds instead of the losers. Each season is split
  into the return of the assets, the change of the discount, and the hedge. The same for all months of the year.
QUESTION 2, sign: a wide discount earns more than the assets.
  muni_own, taxable_own, stock_own         the third with the widest discount against its own year.
  muni_group, taxable_group, stock_group   the third with the widest discount of the group.
  muni_all, taxable_all, stock_all         all funds of the group with the same hedge: the yardstick for the six above.
  all_own, all_group        a third each of the three groups.
  all_own_125, _500         half and double of the year.
  all_own_h10, _h60         decided every 10 or 60 days.
  all_band                  a fund is bought when it is 1.5 spreads below its average and sold at the average, looked at every week.
QUESTION 3, one variant, on both groups of bond funds: dates, thirds and hedge (IEF) of the January rule, but the third with the widest discount against its own
  year on the first close from 15 December, instead of the third that fell most.
  muni_january_discount, taxable_january_discount
QUESTION 4, the average of the funds' own deviations, z, cut at 2 on both sides, looked at every week. Wide discounts = private owners are afraid. Sign: against them.
  mood_muni, mood_taxable   all funds of the group while their own average discount is wide (size -z, never short), hedged.
  mood_small                stock funds: wide = long IWM, short SPY by slope; narrow = the reverse (Lee, Shleifer, Thaler 1991: the same owners).
  mood_stocks               stock funds: wide = long SPY, narrow = short.
  mood_credit               taxable funds: wide = long HYG, short IEF by slope; narrow = the reverse.
  mood_muni_bonds           municipal funds: wide = long MUB, short IEF by slope; narrow = the reverse.
  mood_bonds                municipal and taxable funds: wide = long IEF, narrow = short.
Together 25 variants. No setting is chosen by its result.
"""

SECOND = """
THE SECOND LIST, written after the results of the first. Seen there: wide discounts do earn more than the assets, but nearly all of it from mid-December to January;
the choice by discount is no better than the choice by loss, and all funds together do nearly as well. In the other months discounts widen, most in autumn.
  january_discount, january_all     half municipal, half taxable funds: the third by discount, or simply all funds with asset values.
  own_no_autumn, group_no_autumn    the first list's bond rules (half municipal, half taxable), but no funds from 1 September to 14 December, when private owners
                                    sell for the tax. Chosen after the table of the months had been seen: too kind.
Together with the first list 29 variants.
"""


# ------------------------------------------------------------------------------------------------ data
def symbol(ticker: str) -> str:
    return OTHER_NAME.get(ticker, f"X{ticker}X")


def neighbour(ticker: str) -> str:
    """The index fund that hedges a stock or country fund."""
    return F.CLOSED_COUNTRY.get(ticker, "SPY")


def folder():
    from src.cme.option_data import raw_folder
    return raw_folder() / "nav"


def file_of(ticker: str):
    """Fetched by this module they lie in their own folder; a file of the same symbol beside the prices is as good."""
    f = folder() / f"{symbol(ticker)}.json"
    return f if f.is_file() or not (other := folder().parent / f.name).is_file() else other


def _asked(ticker: str) -> tuple[dict, str]:
    """The file of a fund's asset values, and the last day that Yahoo was asked for. The first files have no note of it: they end with 2018."""
    f = file_of(ticker)
    a = json.loads(f.read_bytes()) if f.is_file() else {}
    return a, a["chart"].get("asked_until", DEV_END) if a else ""


def _any(answer: dict) -> bool:
    return any("timestamp" in r for r in answer.get("chart", {}).get("result") or [])


def fetch(end: str = DEV_END, pause: float = 1.5) -> list[str]:
    """Downloads the asset values up to `end` that are not on disk yet -> the funds without any. While the later years are locked they are not even asked
    for. A longer file takes the place of a shorter one, unless it is empty."""
    from src.cme.option_data import _keep
    from src.cme.yahoo import CHART, _get
    lab.guard(end)
    stop, lost = int(pd.Timestamp(end).timestamp()) + 86399, []
    for t in FUNDS:
        a, until = _asked(t)
        if until < end:
            new = json.loads(_get(CHART.format(symbol(t), 0, stop).replace("events=history", "events=div%2Csplit")))
            if _any(new) or not _any(a):
                new["chart"]["asked_until"], a = end, new
                _keep(folder() / f"{symbol(t)}.json", new)
            time.sleep(pause)
        if not _any(a):
            lost.append(t)
    return lost


def behind(end: str) -> list[str]:
    """Funds whose asset values do not go up to `end`, or were never asked for. The rules that look at the discount sell those funds and sleep; january_all does not need
    them (see valued()), so its test does not wait for them. A fund that had no asset values up to 2018 is in no rule."""
    return [symbol(t) for t in FUNDS for a, until in [_asked(t)] if not until or (_any(a) and until < end)]


def fetch_until(end: str) -> None:
    fetch(end)


def asset_value(ticker: str, end: str = DEV_END) -> pd.Series:
    """The asset value of a share by the day Yahoo gives it, as Yahoo has it."""
    lab.guard(end)
    f = file_of(ticker)
    if not f.is_file():
        raise FileNotFoundError(f"{symbol(ticker)}: not on disk (python -m src.cme.alpha.discounts fetch)")
    text = f.read_bytes()
    if b'"timestamp"' not in text:
        raise ValueError(f"no asset values for {ticker}")
    r = json.loads(text)["chart"]["result"][0]
    day = pd.to_datetime(r["timestamp"], unit="s", utc=True).tz_convert(r["meta"]["exchangeTimezoneName"]).tz_localize(None).normalize()
    v = pd.Series(np.array(r["indicators"]["quote"][0]["close"], float), day).dropna()
    v = v[~v.index.duplicated(keep="last")].loc[:end]
    if v.empty:
        raise ValueError(f"no asset values for {ticker} up to {end}")
    return lab._spoil(v[v > 0].to_frame(ticker), 0.1, symbol(ticker))[ticker]


def audit(end: str = DEV_END) -> pd.DataFrame:
    """One line per fund: days with both numbers, level of price over asset value, share of days on which the value stands still, jumps of the ratio that stay,
    and how well the value of a day goes with the index fund of the day before, the same day, and the day after (dated a day early or late?)."""
    rows = {}
    for g, names in GROUPS.items():
        for t in names:
            try:
                d, v = F.fund(t, end), asset_value(t, end)
            except (ValueError, FileNotFoundError):
                continue
            both = pd.concat([d["close"], v.rename("nav"), d["dividend"]], axis=1, join="inner")
            if len(both) < 250:
                continue
            ratio = np.log(both["close"] / both["nav"])
            slow = ratio.rolling(10).median()
            r = np.log((both["nav"] + both["dividend"]) / both["nav"].shift())
            index = neighbour(t) if g == "stock" else {"muni": "IEF", "taxable": "HYG"}[g]
            x = np.log(lab.yahoo(index, end)["close"]).diff().reindex(both.index)
            rows[t] = {"group": g, "from": both.index[0].date(), "days": len(both), "missing": 1 - len(both) / max(1, (d.index >= both.index[0]).sum()), "level": np.exp(ratio.median()),
                       "low": np.exp(ratio.min()), "high": np.exp(ratio.max()), "still": (both["nav"].diff() == 0).mean(), "largest": r.abs().max(), "shift": slow.diff(10).abs().max(), "splits": (v.index[0] <= d.index[d["split"] != 1]).sum(),
                       "quoted": d["quoted"].iloc[-1], "before": r.corr(x.shift()), "same": r.corr(x), "after": r.corr(x.shift(-1))}
    return pd.DataFrame(rows).T


# ------------------------------------------------------------------------------------------------ tools
def table(end: str = DEV_END, names: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """The tables of funds.py, and `nav` = asset value on the days of the prices (at most five days old), `gap` = the discount, the middle one of five days."""
    names = names or [*FUNDS, "MUB", "HYG", "IEF", "SPY", "IWM", *sorted(set(F.CLOSED_COUNTRY.values()))]
    p = F.tables(list(dict.fromkeys(names)), end)
    v = {}
    for t in p["close"]:
        if t in FUNDS:
            try:
                v[t] = asset_value(t, end)
            except (ValueError, FileNotFoundError):
                continue
    # Yahoo has put the splits after 2018 into the old prices, but not into the asset values. After 2018 only those that are still to come count.
    since = {t: F.fund(t, end)["quoted"] for t in v}
    later = pd.DataFrame({t: q.where(q.index > DEV_END, q[:DEV_END].iloc[-1] if q.index[0] <= pd.Timestamp(DEV_END) else np.nan) for t, q in since.items()})
    nav = pd.DataFrame(v)
    nav = (nav / later.reindex(nav.index.union(later.index)).ffill().bfill().reindex(nav.index)).reindex(p["seen"].index)
    still = (nav.diff() == 0).where(nav.notna()).rolling(250, min_periods=60).mean()
    nav = nav.ffill(limit=5)
    gap = np.log(p["close"][nav.columns] / nav).where(p["seen"][nav.columns])
    gap = gap.where(gap.abs() < 0.7)                                            # beyond half or double the assets: not the same share any more
    gap = gap.where(~(still >= 0.74))                                           # a value a week
    return {**p, "nav": nav, "gap": gap.rolling(5, min_periods=3).median()}


def own(gap: pd.DataFrame, n: int = 250) -> pd.DataFrame:
    """The discount against its own average of n days, in units of its spread (at least one per cent)."""
    r = gap.rolling(n, min_periods=int(0.8 * n))
    return (gap - r.mean()) / r.std().clip(lower=0.01)


def members(p: dict, group: str) -> list[str]:
    return [t for t in GROUPS[group] if t in p["gap"]]


def cover(p: dict, w: pd.DataFrame, group: str) -> pd.DataFrame:
    """The table with its hedge. Nothing before the hedge is half a year old."""
    r, out = p["total"], w.copy()
    old = lambda h: p["seen"][h].cumsum() >= 130                                                                            # noqa: E731
    slope = lambda x, h: F.beta(r[x], r[h]).clip(-0.5, 1.5).fillna(0.0)                                                     # noqa: E731
    x = list(w.columns)
    if group == "stock":
        for t in x:
            h = neighbour(t)
            out[t] = w[t].where(old(h), 0.0)
            out[h] = out.get(h, 0.0) - out[t] * slope([t], h)[t]
        return out
    first = {"muni": "MUB", "taxable": "HYG"}[group]
    a, b = F.hedged(w, slope(x, first), first), F.hedged(w, slope(x, "IEF"), "IEF")
    names = [*x, first, "IEF"]
    a, b = a.reindex(columns=names, fill_value=0.0), b.reindex(columns=names, fill_value=0.0)
    late = np.asarray(old(first))[:, None]
    return F.only(a.where(np.broadcast_to(late, a.shape), b), old("IEF"), 0.0)


def able(p: dict, x: list[str]) -> pd.DataFrame:
    return F.alive(p, x) & p["gap"][x].notna()


def cheapest(score: pd.DataFrame, least: int = 6) -> pd.DataFrame:
    """The third with the lowest score, equal weights."""
    return F.ranks(-score, least=least).clip(lower=0)


def everyone(ok: pd.DataFrame, least: int = 6) -> pd.DataFrame:
    n = ok.sum(axis=1)
    return F.only(ok.astype(float).div(n.replace(0, np.nan), axis=0).fillna(0.0), n >= least, 0.0)


def pick(p: dict, group: str, how: str, n: int = 250) -> pd.DataFrame:
    """Weights of the funds of a group, for every day, without hedge. how: own, group or all."""
    x = members(p, group)
    ok = able(p, x)
    if how == "all":
        return everyone(ok & own(p["gap"][x], n).notna())
    return cheapest((own(p["gap"][x], n) if how == "own" else p["gap"][x]).where(ok))


def band(p: dict, group: str, enter: float = 1.5) -> pd.DataFrame:
    x = members(p, group)
    z = own(p["gap"][x]).where(able(p, x))
    on = pd.DataFrame(np.where(z < -enter, 1.0, np.where(z > 0, 0.0, np.nan)), z.index, x).ffill().fillna(0.0) * p["seen"][x].rolling(5).max().fillna(0.0)
    return on / max(4, len(x) / 3)


def january(p: dict, names: list[str], score: pd.DataFrame | None = None, everybody: bool = False) -> pd.DataFrame:
    """The January rule of funds.py with another choice of funds: the third with the lowest score."""
    w = F.january(p, names, "IEF", who="everyone")                              # gives the season and the days of decision
    x = [t for t in names if t in p["total"]]
    if everybody:
        return w
    new = F.hedged(cheapest(score.reindex(columns=x).where(F.alive(p, x)), least=12), F.beta(p["total"][x], p["total"]["IEF"]).clip(-0.5, 1.5).fillna(0.0), "IEF")
    on = w[x].abs().sum(axis=1) > 0
    return new[w.columns].where(np.repeat(np.asarray(on)[:, None], w.shape[1], axis=1), w)


def mood(p: dict, groups: list[str], least: int = 6) -> pd.Series:
    """Average of the funds' own deviations, turned round (wide discount = plus) and cut at 2."""
    x = [t for g in groups for t in members(p, g)]
    z = own(p["gap"][x]).where(able(p, x))
    return (-z.mean(axis=1)).clip(-2, 2).where(z.notna().sum(axis=1) >= least)


def against(p: dict, size: pd.Series, long: str, short: str | None) -> pd.DataFrame:
    w = size.where(p["seen"][long].cumsum() >= 130).fillna(0.0).to_frame(long)
    if short:
        b = F.beta(p["total"][[long]], p["total"][short])
        w = F.hedged(w.where(b.notna(), 0.0), b.fillna(0.0), short)
    return F.every(w, 5)


# ------------------------------------------------------------------------------------------------ the list
def designs(p: dict) -> dict[str, list[pd.DataFrame]]:
    """Name -> the tables of weights whose sized returns are averaged."""
    out = {}
    for how in ("own", "group", "all"):
        for g in GROUPS:
            out[f"{g}_{how}"] = [F.every(cover(p, pick(p, g, how), g), 20)]
    out["all_own"] = [out[f"{g}_own"][0] for g in GROUPS]
    out["all_group"] = [out[f"{g}_group"][0] for g in GROUPS]
    for n in (125, 500):
        out[f"all_own_{n}"] = [F.every(cover(p, pick(p, g, "own", n), g), 20) for g in GROUPS]
    for h in (10, 60):
        out[f"all_own_h{h}"] = [F.every(cover(p, pick(p, g, "own"), g), h) for g in GROUPS]
    out["all_band"] = [F.every(cover(p, band(p, g), g), 5) for g in GROUPS]
    for g in ("muni", "taxable"):
        x = members(p, g)
        out[f"{g}_january_discount"] = [january(p, x, own(p["gap"][x]))]
    for g in ("muni", "taxable"):
        out[f"mood_{g}"] = [F.every(cover(p, pick(p, g, "all").mul(mood(p, [g]).clip(lower=0).fillna(0.0), axis=0), g), 5)]
    out["mood_small"] = [against(p, mood(p, ["stock"]), "IWM", "SPY")]
    out["mood_stocks"] = [against(p, mood(p, ["stock"]), "SPY", None)]
    out["mood_credit"] = [against(p, mood(p, ["taxable"]), "HYG", "IEF")]
    out["mood_muni_bonds"] = [against(p, mood(p, ["muni"]), "MUB", "IEF")]
    out["mood_bonds"] = [against(p, mood(p, ["muni", "taxable"]), "IEF", None)]
    return out


def second(p: dict) -> dict[str, list[pd.DataFrame]]:
    out, bonds = {}, ("muni", "taxable")
    out["january_discount"] = [january(p, members(p, g), own(p["gap"][members(p, g)])) for g in bonds]
    out["january_all"] = [january(valued(p, members(p, g)), members(p, g), everybody=True) for g in bonds]
    day = p["seen"].index
    at = day.month * 100 + day.day
    autumn = pd.Series((at >= 901) & (at <= 1214), day)
    back = autumn.shift(fill_value=False) & ~autumn
    for how in ("own", "group"):
        out[f"{how}_no_autumn"] = []
        for g in bonds:
            w = cover(p, pick(p, g, how), g)
            out[f"{how}_no_autumn"].append(F.only(F.every(w, 20).where(np.repeat(~back.to_numpy()[:, None], w.shape[1], axis=1), w), ~autumn, 0.0))
    return out


def run(end: str = DEV_END) -> pd.DataFrame:
    lab.guard(end)
    p = table(end)
    d = pd.DataFrame({k: sum(F.sized(p, w) for w in ws) / len(ws) for k, ws in {**designs(p), **second(p)}.items()})
    return d.loc[d.index <= pd.Timestamp(end)].fillna(0.0)


# ------------------------------------------------------------------------------------------------ prices against assets
def assets(p: dict) -> pd.DataFrame:
    """Daily total return of the assets of each fund, for measuring only: a single wrong value that is gone within days is taken out by looking at both sides."""
    v = np.log(p["nav"])
    v = v.where((v - v.rolling(7, center=True, min_periods=3).median()).abs() < 0.04 + 4 * v.diff().rolling(63, min_periods=20).std()).ffill()
    v = np.exp(v)
    return ((v + p["div"][v.columns]) / v.shift() - 1).fillna(0.0)


def parts(p: dict, w: pd.DataFrame, value: pd.DataFrame | None = None) -> pd.DataFrame:
    """Daily, before costs and without sizing: price = return of the funds held, assets = of their assets, discount = the difference, hedge = of the index funds."""
    value = assets(p) if value is None else value
    seen = p["seen"][w.columns]
    held = w.reindex(seen.index).ffill().shift(1).fillna(0.0).where(seen).ffill().fillna(0.0).shift().fillna(0.0)
    x = [t for t in w if t in value]
    price, inside = (held[x] * p["total"][x]).sum(axis=1), (held[x] * value[x]).sum(axis=1)
    hedge = (held.drop(columns=x) * p["total"][[t for t in w if t not in x]]).sum(axis=1)
    return pd.DataFrame({"price": price, "assets": inside, "discount": price - inside, "hedge": hedge, "invested": held[x].sum(axis=1)})


def valued(p: dict, x: list[str]) -> dict:
    """The tables with prices only from the day on which there are asset values as well, so that both sides of a comparison hold the same funds. After
    2018 the list of funds stays as it was on the last day: january_all then needs no later asset value and cannot fall asleep because one is missing."""
    seen, there = p["seen"].copy(), p["nav"][x].notna()
    last = there.index.searchsorted(pd.Timestamp("2018-12-31"), side="right")
    if 0 < last < len(there):
        there.iloc[last:] = np.broadcast_to(there.iloc[last - 1].to_numpy(), there.iloc[last:].shape)
    seen[x] &= there
    return {**p, "seen": seen}


def seasons(p: dict, group: str, everybody: bool = False) -> pd.DataFrame:
    """Question 1: one line per January, in per cent of the money in the funds. Only funds with asset values for a year."""
    x = members(p, group)
    p = valued(p, x)
    w = january(p, x, everybody=True) if everybody else F.january(p, x, "IEF")
    q = parts(p, w)
    q = q[q["invested"] > 0].drop(columns="invested")
    return 100 * q.groupby((q.index + pd.Timedelta(days=60)).year).sum()


def months(p: dict, group: str) -> pd.DataFrame:
    """All funds of a group with asset values, equal weights: average return of a calendar month in per cent, prices, assets and discount."""
    x = members(p, group)
    ok = (F.alive(p, x) & p["nav"][x].notna()).shift(fill_value=False)
    n = ok.sum(axis=1)
    value = assets(p)
    mean = lambda r: r[x].where(ok).mean(axis=1).where(n >= 6)                                                             # noqa: E731
    d = pd.DataFrame({"price": mean(p["total"]), "assets": mean(value)}).dropna()
    d["discount"] = d["price"] - d["assets"]
    m = 100 * d.groupby(d.index.to_period("M")).sum()
    out = m.groupby(m.index.month).agg(["mean", lambda s: s.mean() / s.std() * len(s) ** 0.5])
    out.columns = [f"{a} {'t' if 'lambda' in b else b}" for a, b in out.columns]
    return out


def split(p: dict) -> None:
    for g in ("muni", "taxable"):
        for text, every in (("losers", False), ("all funds", True)):
            s = seasons(p, g, every)
            print(f"\n{g}, {text}: per cent a season")
            print(s.round(2).to_string())
            for name, z in (("all", s), ("without 2009", s.drop(index=2009, errors="ignore")), ("to 2008", s.loc[:2008]), ("from 2009", s.loc[2009:]), ("from 2010", s.loc[2010:])):
                print(f"{name:13s}", "  ".join(f"{c} {z[c].mean():5.2f} (t {z[c].mean() / z[c].std() * len(z) ** 0.5:4.1f}, up {(z[c] > 0).sum()}/{len(z)})" for c in z))
        print(f"\n{g}: average month, all funds")
        print(months(p, g).round(2).to_string())


def slow(p: dict) -> pd.DataFrame:
    """Question 2 in per cent a year of the money in the funds, before costs, without sizing: prices, assets, the difference with its t-value (months), the
    same without the weeks of the January rule, the costs, and the money turned over."""
    rows, value = {}, assets(p)
    for g in GROUPS:
        for how in ("own", "group", "all"):
            w = F.every(pick(p, g, how), 20)
            q = parts(p, w, value)
            q = q[q["invested"].cumsum() > 0]
            at = q.index.month * 100 + q.index.day
            quiet = q["discount"].where((at < 1215) & (at > 131), 0.0)
            cost = F.account(p, w)["cost"].reindex(q.index)
            t = lambda s: (lambda m: m.mean() / m.std() * len(m) ** 0.5)(s.groupby(s.index.to_period("M")).sum())                # noqa: E731
            half = len(q) // 2
            rows[f"{g}_{how}"] = {"from": q.index[0].date(), **{k: 100 * 252 * q[k].mean() for k in ("price", "assets", "discount")}, "t": t(q["discount"]),
                                  "half 1": 100 * 252 * q["discount"].iloc[:half].mean(), "half 2": 100 * 252 * q["discount"].iloc[half:].mean(),
                                  "without January": 100 * 252 * quiet.mean(), "t ": t(quiet), "cost": 100 * 252 * cost.mean()}
    return pd.DataFrame(rows).T


def attack(p: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The January rule by discount under stress, beside the old choice (losers) and all funds, on the same funds and years. Second table: seasons in per cent of
    the money in the funds, before costs, the hedge included, and the difference of the choices with its t-value."""
    out, rows = {}, {}
    for g in ("muni", "taxable"):
        x = members(p, g)
        same = valued(p, x)
        z = own(p["gap"][x])
        w = {"discount": january(same, x, z), "losers": F.january(same, x, "IEF"), "all": january(same, x, everybody=True)}
        started = w["discount"][x].sum(axis=1).gt(0).cumsum() > 0
        w = {k: v.where(started, 0.0) for k, v in w.items()}
        for k, v in w.items():
            out[f"{g}, {k}"] = F.sized(p, v)
            for text, how in (("cost x2", {"cost": 2}), ("cost x3", {"cost": 3}), ("1 day later", {"delay": 1}), ("5 days later", {"delay": 5})):
                with lab.stressed(**how):
                    out[f"{g}, {k}, {text}"] = F.sized(p, v)
        base = out[f"{g}, discount"]
        out[f"{g}, discount, without 2009"] = F.without(base, 2009)
        held = w["discount"][x].ffill().shift(2).fillna(0.0)
        best = (held * p["total"][x]).sum().idxmax()
        rest = [t for t in x if t != best]
        out[f"{g}, discount, without {best}"] = F.sized(p, january(same, rest, z[rest]))
        for n in (125, 500):
            out[f"{g}, discount against {n} days"] = F.sized(p, january(same, x, own(p["gap"][x], n)))
        out[f"{g}, plain discount"] = F.sized(p, january(same, x, p["gap"][x]))
        s = {}
        for k, v in w.items():
            q = parts(p, v)
            q = q[q["invested"] > 0]
            s[k] = 100 * (q["price"] + q["hedge"]).groupby((q.index + pd.Timedelta(days=60)).year).sum()
        s = pd.DataFrame(s)
        for a, b in (("discount", "losers"), ("discount", "all"), ("losers", "all")):
            d = s[a] - s[b]
            for text, e in (("", d), (", without 2009", d.drop(index=2009))):
                rows[f"{g}: {a} less {b}{text}"] = {"mean": e.mean(), "t": e.mean() / e.std() * len(e) ** 0.5, "up": (e > 0).sum(), "of": len(e)}
        for k in s:
            rows[f"{g}: {k}"] = {"mean": s[k].mean(), "t": s[k].mean() / s[k].std() * len(s) ** 0.5, "up": (s[k] > 0).sum(), "of": len(s)}
    return lab.judge(pd.DataFrame(out).fillna(0.0)).reindex(out), pd.DataFrame(rows).T


def main(argv: list[str]) -> int:
    if argv[:1] == ["fetch"]:
        print("no asset values:", fetch(), "| no prices:", F.fetch())
        return 0
    if argv[:1] == ["audit"]:
        print(audit().to_string(float_format=lambda x: f"{x:.3f}"))
        return 0
    if argv[:1] == ["split"]:
        split(table())
        return 0
    if argv[:1] == ["slow"]:
        print(slow(table()).to_string(float_format=lambda x: f"{x:.2f}"))
        return 0
    if argv[:1] == ["attack"]:
        a, b = attack(table())
        print(a[["from", "sharpe", "half1", "half2", "drawdown", "alpha", "t", "t1", "t2"]].round(2).to_string(), "\n\n", b.astype(float).round(2).to_string())
        return 0
    if argv[:1] == ["peek"]:                                                    # the junk begins between the days of decision and in the middle of a season
        cuts = tuple(argv[1:]) or ("2009-01-05", "2013-12-16", "2015-06-30")
        print("junk future:", lab.peek(run, cuts=cuts) or "nothing changes")
        return 0
    if argv[:1] == ["shorter"]:
        print("shorter data:", lab.shorter(run) or "nothing changes")
        return 0
    if argv:
        print(__doc__)
        return 2
    lab.finish("discounts", run(), CANDIDATES)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
