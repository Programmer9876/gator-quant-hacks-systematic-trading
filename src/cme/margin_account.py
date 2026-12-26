"""
margin_account.py -- one account with borrowed money, day by day: how much leverage helps, when the margin call comes, how small the account may be.

    python -m src.cme.margin_account            # all tables (development years only)

THE ACCOUNT. A position of `leverage` x equity is set up, and set back to that size every `every` sessions; in between the number of shares or contracts
stays as it is, so losses raise the leverage. Every day the equity is compared with the maintenance margin at the close. If it is smaller, the
position is cut at the NEXT close to what uses 60% of the equity as margin, and stays at that size for 21 sessions. If the equity is gone, the account is ruined.

MARGIN. Funds on a loan: 25% of their value (broker). Futures and index options by risk: opt_margin.hpp describes both rule books; the formulas for one short put
or covered call are repeated here because without option chains the C++ simulator cannot run. The exchange's old margins are not public in a form we could get
(cmegroup.com is blocked here), so futures use a model: 4 x daily volatility, the larger of a fast and a slow estimate (margin.modelled_margin).

OPTIONS HERE ARE MODEL PRICES (Black, volatility = VIX x LEVEL at the money plus a skew, half-spread 1.5% of the premium and at least 0.05 points of the index),
on the S&P 500 since 1990: good enough for when margin calls come, not for judging whether selling options pays.
LEVEL is the one number that was fitted: the sold put at the money shall earn what Cboe's PutWrite index earned above bills from August 1996 to 2018.
"""
from __future__ import annotations

import sys
import tempfile

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.cme import alpha_lab as lab
from src.cme.alpha.margin import modelled_margin
from src.cme.data import CME_DATA, DEV_END, load_panel
from src.cme.paper import era_cost

YEAR = 252
LOAN = 0.015                    # a broker's loan above the bill rate (opt_sim.hpp)
LEVEL = 0.86
BOX = 0.0035                    # a box spread above bills: 0.10-0.30% measured by van Binsbergen, Diamond, Grotteria (2021), plus trading
SHOCKS = np.array([(0.08 * k / 3 if k < 0 else 0.06 * k / 3, v) for k in range(-3, 4) for v in (0.75, 1.25)]).T      # price moves, volatility factors
GOODS = ["GC", "CL", "HG", "ZC"]
STORMS = {"2008": ("2007-10-09", "2009-03-09"), "2011": ("2011-04-29", "2011-10-03"), "2015": ("2015-07-20", "2016-02-11"), "2018": ("2018-01-26", "2018-12-31")}


def account(gain: pd.Series, need: pd.Series, leverage: float, every: int = 21, loan: float = 0.0, own: float = 1.0, control=None, drift: bool = True) -> dict:
    """gain: daily return above bills of 1 unit of the position; need: maintenance margin of 1 unit; loan: yearly cost above bills of what exceeds `own` x equity
    (futures borrow nothing: loan = 0). drift: gain and need are shares of the position's present value (shares, one future);
    False: of a fixed unit (a book sized for a fixed capital, options on the index value of their first day). control(t, equity so far) -> share of the leverage wanted, must use the past only. Returns above bills."""
    g, m = gain.to_numpy(float), need.to_numpy(float)
    if not (np.isfinite(g).all() and np.isfinite(m).all() and (m > 0).all() and leverage >= 0):          # a comparison with NaN is never a margin call
        raise ValueError("account: gain and need without holes, need above 0, leverage 0 or more")
    e, w, wait, calls, sold, called = 1.0, 0.0, 0, 0, [], False
    eq = np.empty(len(g))
    for t in range(len(g)):
        r = w * g[t] - max(w - own, 0.0) * loan / YEAR
        e *= 1 + r
        if e <= 1e-3 or 1 + r <= 0:
            eq[t:] = 1e-3
            return {"equity": pd.Series(eq, gain.index), "calls": calls + 1, "days": [*sold, gain.index[t]], "ruined": True}
        w *= (1 + g[t] if drift else 1.0) / (1 + r)
        wait -= 1
        if called:                                                        # yesterday's call is met today
            w, wait, calls = min(w, 0.6 / m[t]), 21, calls + 1
            sold.append(gain.index[t])
        elif wait <= 0 and t % every == 0:
            w = min(leverage * (control(t, eq[:t]) if control else 1.0), 0.9 / m[t])
        called = w * m[t] > 1
        eq[t] = e
    return {"equity": pd.Series(eq, gain.index), "calls": calls, "days": sold, "ruined": False}


def line(a: dict) -> dict:
    q = a["equity"]
    r = q.pct_change().fillna(q.iloc[0] - 1)
    s = {f"calls_{k}": sum(pd.Timestamp(x) <= d <= pd.Timestamp(y) for d in a["days"]) for k, (x, y) in STORMS.items()}
    return {"gain_year": q.iloc[-1] ** (YEAR / len(q)) - 1, "vol": r.std() * YEAR**0.5, "sharpe": r.mean() / r.std() * YEAR**0.5, "worst_fall": (1 - q / q.cummax().clip(lower=1)).max(), "calls": a["calls"], **s,
            "ruined": a["ruined"]}


def careful(limit: float = 0.10):
    """Half of the leverage while the equity is more than `limit` below its peak (seen at the close before)."""
    def share(t: int, past: np.ndarray) -> float:
        return 0.5 if t and past[-1] < (1 - limit) * past.max() else 1.0
    return share


# ------------------------------------------------------------------------------------------------ option positions at model prices
def black(F, K, sd, D, put):
    d1 = np.log(F / K) / sd + sd / 2
    s = -1 if put else 1
    return s * D * (F * norm.cdf(s * d1) - K * norm.cdf(s * (d1 - sd)))


def option_book(end: str = DEV_END, kind: str = "put", moneyness: float = 1.0, rule: str = "broker", width: float = 0.0, level: float | None = None) -> tuple[pd.Series, pd.Series]:
    """One unit = options on an index worth 1 x the price at the start of the month. kind: put (sold), covered (index plus a sold call), spread (sold put, bought put
    `width` lower). -> daily profit above bills and maintenance margin, both as a share of the index value of one unit at the last roll."""
    level = LEVEL if level is None else level
    spx, vix = lab.yahoo("^SP500TR", end)["close"], lab.yahoo("^VIX", end)["close"]
    px = lab.yahoo("^GSPC", end)["close"]
    d = pd.concat({"tr": spx, "s": px, "v": vix, "b": lab.yahoo("^IRX", end)["close"] / 100}, axis=1, sort=True).ffill().dropna().loc["1990-01-02":]
    S, tr, vol, bill = (d[k].to_numpy() for k in ("s", "tr", "v", "b"))
    y = (np.r_[0, tr[1:] / tr[:-1] - S[1:] / S[:-1]] * YEAR).mean()
    n, call = len(d), kind == "covered"
    half = lambda p, s: np.maximum(0.015 * p, 0.05 * s / 1000)                               # noqa: E731
    gain, need = np.zeros(n), np.full(n, 0.25)
    age, legs, S0, mark = 21, [], S[0], []

    def price(t, K, left, move=0.0, more=1.0):
        s, T = S[t] * (1 + move), max(left, 0.02) / YEAR
        F = s * np.exp((bill[t] - y) * T)
        iv = level * vol[t] / 100 * np.maximum(1 - 0.10 * np.log(K / F) / (vol[t] / 100 * T**0.5), 0.7) * more
        return black(F, K, iv * T**0.5, np.exp(-bill[t] * T), not call)

    for t in range(n):
        if legs:
            new = [price(t, K, 21 - age - 1) if age + 1 < 21 else max((S[t] - K) if call else (K - S[t]), 0.0) for _, K in legs]
            p = sum(q * (b - a) for (q, _), a, b in zip(legs, mark, new))
            if call:
                p += S[t - 1] * (tr[t] / tr[t - 1] - 1 - bill[t - 1] / YEAR)
            gain[t] = p / S0
            mark, age = new, age + 1
        if age >= 21:
            S0, age = S[t], 0
            legs = [(-1, moneyness * S0)] + ([(1, (moneyness - width) * S0)] if width else [])
            mark = [price(t, K, 21) for _, K in legs]
            gain[t] -= sum(half(m, S0) for m in mark) / S0                                    # it is held to its last day: one side only
        left = 21 - age
        if rule == "scan":
            mv, more = SHOCKS
            worst = max(0.0, -np.min(sum(q * (price(t, K, left, mv, more) - price(t, K, left)) for q, K in legs) + call * S[t] * mv))
            need[t] = max(worst, 0.00375 * S[t] * 0.1) / S0
        else:
            K = legs[0][1]
            if call:
                need[t] = 0.25 * min(S[t], K) / S0
            else:
                plain = max(0.20 * S[t] - max(S[t] - K, 0.0), 0.10 * K)
                need[t] = (min(width * S0 - mark[0] + mark[1], plain) if width else plain) / S0
    return pd.Series(gain, d.index), pd.Series(np.maximum(need, 1e-4), d.index)


# ------------------------------------------------------------------------------------------------ futures
def whole_contracts(want: np.ndarray, ok: np.ndarray, zone: float = 0.1) -> np.ndarray:
    """The contracts of one account that wishes `want` (days x markets, fractions): the nearest whole number, changed only on a day with a quote and only when the
    wish is `zone` beyond the middle between two numbers."""
    held, now = np.empty_like(want), np.zeros(want.shape[1])
    for t in range(len(want)):
        now = np.where((ok[t] == 1) & (np.abs(want[t] - now) > 0.5 + zone), np.round(want[t]), now)
        held[t] = now
    return held


def profit(p: dict, held: np.ndarray, capital: float) -> np.ndarray:
    """Daily net return of these contracts (days x markets, after the close) with the simulator's costs: a trade pays the fee and half the spread, a roll two fees and
    half the spread, more in the dear years before 2005."""
    era = np.array([era_cost(d) for d in p["dates"]])[:, None]
    before = np.vstack([np.zeros(held.shape[1]), held[:-1]])
    cost = era * (np.abs(held - before) * (p["fee"] + p["hs"] * p["mult"]) + (p["roll"] == 1) * np.abs(held) * (2 * p["fee"] + p["hs"] * p["mult"]))
    return (before * p["mult"] * p["chg"] - cost).sum(axis=1) / capital


def classic(end: str = DEV_END, capital: float = 1e7, whole: bool = False, start: int = 19900101) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    """Half trend, half carry, each aimed at 10% volatility (together about 8%): daily net return, maintenance margin as a share of the capital (no offsets between
    markets), contracts. This is not the mix of seven ideas (combo_all). whole: the wishes of both halves are added first and rounded once, as one account would."""
    from src.cme import engine
    stem = CME_DATA / "panel_dev" if end == DEV_END else CME_DATA / f"panel_{end}"
    lab.guard(end)
    p, books, days = load_panel(stem), [], []
    with tempfile.TemporaryDirectory() as tmp:
        for r in ("combo_trend", "combo_carry"):
            engine.run("dump", panel=stem, what=r, out=f"{tmp}/{r}", capital=capital / 2, **{"from": start})
            books.append(engine.read_table(f"{tmp}/{r}.held"))
            x = pd.read_csv(f"{tmp}/{r}.csv", index_col=0)
            days.append(x.set_axis(pd.to_datetime(x.index.astype(str)))["net"])
    both, net = books[0] + books[1], (days[0] + days[1]) / 2
    if whole:
        both = whole_contracts(both, p["ok"])
        net = pd.Series(profit(p, both, capital), p["dates"]).reindex(net.index)
    held = pd.DataFrame(both, p["dates"], p["sym"])
    frame = {k: pd.DataFrame(p[k], p["dates"], p["sym"]) for k in ("price", "chg", "ok")}
    share = modelled_margin(frame).ffill()
    need = (held.abs() * frame["price"].abs() * share * p["mult"]).sum(axis=1) / capital
    return net, need.reindex(net.index).clip(lower=1e-4), held


def stocks(end: str = DEV_END) -> pd.Series:
    d, b = lab.yahoo("^SP500TR", end)["close"], lab.yahoo("^IRX", end)["close"] / 100
    return (d.pct_change() - b.reindex(d.index).ffill().shift() / YEAR).loc["1990-01-02":]


def future(sym: str, end: str = DEV_END) -> tuple[pd.Series, pd.Series]:
    p = lab.prices(end)
    r = (p["chg"][sym] / p["price"][sym].shift().abs()).loc["1990-01-02":].fillna(0.0)
    return r, modelled_margin(p)[sym].reindex(r.index).ffill().bfill()


# ------------------------------------------------------------------------------------------------ the tables
def show(title: str, rows: list[dict]) -> None:
    print(f"\n{title}\n{pd.DataFrame(rows).set_index('what').round(3).to_string()}")


def leverage_table(end: str = DEV_END) -> None:
    s = stocks(end)
    net, need, _ = classic(end)
    z = pd.Series(0.25, s.index)
    show("the S&P 500 on a loan: broker's loan (bills + 1.5%), box spread (+0.35%), margin 25%; years 1990-2018",
         [{"what": f"{n} x{L}", **line(account(s, z, L, loan=c))} for n, c in (("broker", LOAN), ("box", BOX)) for L in (1, 1.5, 2, 3)])
    e, m = future("ES", end)
    show("the S&P 500 future, margin by the model", [{"what": f"future x{L}", **line(account(e, m, L))} for L in (1, 1.5, 2, 3, 5)])
    b, mb = future("ZN", end)
    j = net.index.intersection(e.index)
    stack = e.reindex(j).fillna(0) * 0.6 + b.reindex(j).fillna(0) * 0.4
    margin = m.reindex(j) * 0.6 + mb.reindex(j) * 0.4
    p = lab.prices(end)
    goods = [(p["chg"][x] / p["price"][x].shift().abs()).reindex(j).fillna(0) for x in GOODS]
    risk = modelled_margin(p).ffill()[GOODS].mean(axis=1).reindex(j).fillna(0.2)
    mixes = {"classic mix": (net, need), "60/40": (stack, margin),
             "risk parity": (0.33 * e.reindex(j).fillna(0) + 0.92 * b.reindex(j).fillna(0) + 0.40 * sum(goods) / len(goods), 0.33 * m.reindex(j) + 0.92 * mb.reindex(j) + 0.40 * risk)}
    for a in (0.5, 1.0, 1.5):
        mixes[f"60/40 + {a:g} mix"] = (stack + a * net.reindex(j), margin + a * need.reindex(j))
    show("futures: the classic mix (half trend, half carry, x1 = about 8% volatility), on top of a 60/40 portfolio of futures, and risk parity (fixed: 33% stocks, 92% ten-year notes, 40% goods); margin to equity = average, highest",
         [{"what": f"{k} x{L}", "margin_mean": (L * n).mean(), "margin_max": (L * n).max(), **line(account(g, n, L, drift=False))} for k, (g, n) in mixes.items() for L in ((1, 2, 3, 4, 6) if k == "classic mix" else (1, 2, 3))])
    show("the same with a brake: half of the leverage while more than 10% below the peak",
         [{"what": f"{k} x{L}", **line(account(g, n, L, drift=False, control=careful()))} for k, (g, n) in mixes.items() for L in (2, 3)])


def kelly_table(end: str = DEV_END) -> None:
    """The leverage that would have been best, learned on one half of the years and used on the other."""
    e, m = future("ES", end)
    net, need, _ = classic(end)
    rows = []
    for name, g, n in (("S&P future", e, m), ("classic mix", net, need)):
        h = len(g) // 2
        for part, a, b in (("1st half -> 2nd", slice(0, h), slice(h, None)), ("2nd half -> 1st", slice(h, None), slice(0, h))):
            k = max(g.iloc[a].mean() / g.iloc[a].var(), 0.0)
            for f in (1.0, 0.5, 0.25):
                rows.append({"what": f"{name}, {part}, {f:g} Kelly", "leverage": k * f, **{x: y for x, y in line(account(g.iloc[b], n.iloc[b], k * f, drift=name == "S&P future")).items() if "_20" not in x}})
    show("how much leverage: Kelly = mean / variance of the other half of the years", rows)


def option_table(end: str = DEV_END) -> None:
    rows = []
    for text, kind, k, width, sizes in (("sold put at the money", "put", 1.0, 0.0, (1, 2, 3, 4)), ("sold put 5% below", "put", 0.95, 0.0, (1, 3, 5)), ("put spread 95/85", "spread", 0.95, 0.10, (1, 3, 5)),
                                        ("covered call at the money", "covered", 1.0, 0.0, (1, 2, 3)), ("covered call 3% above", "covered", 1.03, 0.0, (1, 2, 3))):
        for rule in ("broker", "scan"):
            g, n = option_book(end, kind, k, rule, width)
            rows += [{"what": f"{text}, {rule} x{L}", "margin_mean": (n * L).mean(), **line(account(g, n, L, loan=LOAN if kind == "covered" else 0.0, drift=False))} for L in sizes]
    show("options on the S&P 500 at MODEL prices, 1990-2018; x = index value under the options / equity", rows)


def small_table(end: str = DEV_END) -> None:
    """Whole contracts: how closely a small account follows the big one, which holds fractions."""
    from concurrent.futures import ThreadPoolExecutor
    sizes = (1e5, 2.5e5, 5e5, 1e6, 2.5e6, 5e6)
    with ThreadPoolExecutor(3) as ex:
        big, *rest = list(ex.map(lambda c: classic(end, c or 1e7, bool(c), 20050101)[0], (0, *sizes)))
    show("the classic mix in whole contracts since 2005 (one contract size a market, no micros)",
         [{"what": f"${c:,.0f}", "correlation": r.corr(big), "vol": r.std() * YEAR**0.5, "sharpe": r.mean() / r.std() * YEAR**0.5 if r.std() else 0.0, "sharpe_big": big.mean() / big.std() * YEAR**0.5} for c, r in zip(sizes, rest)])


def credit_table(end: str = DEV_END) -> None:
    """What the credit inside a future really cost: the fund's return above bills less the future's, by period, before the future's trading costs."""
    p, rows = lab.prices(end), []
    for s, t in (("ES", "SPY"), ("NQ", "QQQ"), ("EMD", "MDY"), ("GC", "GLD")):
        f = lab.yahoo(t, end)
        c = f["close"] + f["dividend"]
        fund = (c / f["close"].shift() - 1 - (p["price"]["_IRX"] / 100).reindex(f.index).ffill().shift() * np.r_[1, np.diff(f.index).astype("timedelta64[D]").astype(int)] / 360)
        fut = (p["chg"][s] / p["price"][s].shift().abs()).where(p["price"][s].notna())
        first = max(fund.dropna().index[0], fut.dropna().index[0])
        # days that only one of the two calendars has: compare sums, not days
        for a, b in (("1993", "2002"), ("2003", "2007"), ("2008", "2009"), ("2010", "2014"), ("2015", "2018")):
            x, y = fund.loc[a:b], fut.loc[a:b]
            x, y = x[x.index > first], y[y.index > first]
            if len(x) > 400:
                rows.append({"what": f"{s} for {t} {x.index[0].year}-{b}", "fund": np.log1p(x).sum() / len(x) * YEAR, "future": np.log1p(y.fillna(0)).sum() / len(x) * YEAR,
                             "future_dearer": (np.log1p(x).sum() - np.log1p(y.fillna(0)).sum()) / len(x) * YEAR})
    show("yearly return above bills of a fund (after its fee) and of the future; the difference = credit cost of the future less the fund's fee", rows)


def _text(f) -> str:
    import io
    from contextlib import redirect_stdout
    with redirect_stdout(io.StringIO()) as out:
        f()
    return out.getvalue()


def main(argv: list[str]) -> int:
    if argv:
        print(__doc__)
        return 2
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as ex:                                    # the slowest first; printed as they are ready, in order
        for text in ex.map(_text, (option_table, small_table, leverage_table, kelly_table, credit_table)):
            print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
