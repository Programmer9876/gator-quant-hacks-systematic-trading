"""
macro.py -- what one market says about another in the next weeks and months: many weak gauges, regimes, countries, neutral books.

    python -m src.cme.alpha.macro             # the lists below on the development years -> results/cme/alpha/macro.csv

Data: the 43 futures, the VIX future and the gauges of lab.prices(); daily closes of stock indexes and funds from Yahoo; foreign bond futures of
pysystemtrade (to look at, never traded, and read one day late because some of them are quoted in another time zone).
Real figures of growth and inflation as they were first published (fred.stlouisfed.org) cannot be reached from here: prices stand in for them.

FIRST LIST (written with its signs before any result was seen; three settings each: about half, usual, about double)
 many_H          Twenty-odd gauges, each a poor forecaster. For every market and every gauge one slope, learned from the past only; the forecast is the
                 plain average (Rapach, Strauss, Zhou 2010). H = days ahead. The market's own average gain is not part of it.
 near_Q          The Q% of past months whose state of the world was most like today's (seven gauges, change over a year; Mulliner, Harvey, Xia, Fang, van
                 Hemert 2025): hold what did better than usual in the month after them.
 cluster_K       The same with K groups of months found by k-means, fitted again every year.
 economy_N       Growth, inflation, policy and fear read from prices over N days, and a fixed table who likes what (Brooks 2017).
 rate_gap_N      A currency follows the change over N days of its interest rate against that of the dollar.
 stock_gap_N     A currency follows its country's stock index against the American one (money goes where it was earned).
 foreign_bonds_N American bonds follow the foreign ones that have run ahead of them.
 fx_curve_S      A currency whose yield curve is flatter than the others' rises (Ang, Chen 2010). S = days of smoothing.
 fair_value_N    A currency that has left the value given by stocks, bonds, oil, gold and copper (regression over N days) comes back.
 rest_rev_N      What the five common factors do not explain in the last N days is given back; factor-neutral book.
 rest_mom_N      What they do not explain in the last N days, without the last month, goes on; factor-neutral book.
 low_beta_N      In every group long the markets that move little with it, short those that move much, at the same risk (Frazzini, Pedersen 2014).
 class_mom_N     Relative strength between asset classes, not inside them; long the strong, short the weak.
 bonds_stocks_N  Rising bonds are good for stocks, rising stocks bad for bonds (Pitkaejaervi, Suominen, Vaittinen 2020).
 parity_exit_N   Equal risk in stocks, notes, gold and commodities; bonds are left while they fall together with stocks over N days.
 stress_vix_N    Long the VIX future while the average of the fear gauges has risen over N days, short nothing.
 trend_neutral_K, carry_neutral_K     the classic mixes with the first K common factors of all markets taken out of the book.

SECOND LIST (made after the results of the first: bonds -> stocks had looked best, the neutral carry book second; written before its own results)
 bonds_stocks_31, bonds_stocks_avg    a shorter neighbour, and the plain average of the three settings of the first list.
 stocks_by_bonds_N, bonds_by_stocks_N the two halves of the rule on their own.
 easy_money_N    If cheaper money is the reason, rising bonds should help everything that lives on growth: stocks, industrial metals, energy and the
                 currencies of commodity countries.
 carry_minvar_S, trend_minvar_S       the classic mixes as minimum-variance books: inverse of the correlation matrix, shrunk by S% towards no correlation.
 policy_curve_N  Falling bill yields steepen the curve: long five-year notes against bonds at the same risk; rising ones flatten it.
 credit_follow_N Risky bonds trade rarely and follow stocks late (Hong, Lin, Wu 2012): funds of them are held while stocks have risen over N days.
 credit_hedged_N The same with SPY and IEF sold against it by past betas.
 chooser         Every new year: the plain average of those rules of the first list whose profit to date has a t-value above 1.

WHAT THE ATTACKS SAID ABOUT THE TWO CANDIDATES. Bonds and stocks: the same rule, before costs, was positive in five other countries (Britain, Canada, Japan,
Germany, Switzerland) apart from one setting in Switzerland. Policy and curve: every pair of Treasury futures works, but not the three-month rate future
against ten-year notes, and not the European curve after Euribor from 2008 to 2018. Neither passes a t-value of 2.5 at double cost.
"""
from __future__ import annotations

import sys
import tempfile
from functools import partial

import numpy as np
import pandas as pd

from src.cme import alpha_lab as lab
from src.cme.data import DEV_END
from src.cme.universe import CORE, Contract

CANDIDATES: dict[str, str] = {
    "bonds_stocks_63": "S&P future long in proportion to the last 63 days' move of the ten-year note (in standard deviations, at most 2), ten-year note short in proportion to the S&P's",
    "policy_curve_252": "bill yields fell over the last 252 days: long five-year notes against bonds at equal risk; they rose: the reverse; in proportion, at most 2",
}
TRIED = 95                      # the two lists and the neighbours looked at while attacking the candidates

CLS = {c.sym: c.cls for c in CORE}
FUTURES = list(CLS)
HOME_INDEX = {"6A": "^AORD", "6B": "^FTSE", "6C": "^GSPTSE", "6E": "^GDAXI", "6J": "^N225", "6S": "^SSMI", "6N": "^NZ50", "6M": "^MXX", "6L": "^BVSP"}
BONDS = {"6E": Contract("FGBL", "BUND", "EUREX", "RATES", 1000, 0.01, 2.5, "Bund"), "6B": Contract("G", "GILT", "ICE", "RATES", 1000, 0.01, 2.5, "Gilt"),
         "6J": Contract("JGB", "JGB", "OSE", "RATES", 1000, 0.01, 2.5, "JGB"), "6C": Contract("CGB", "CAD10", "MX", "RATES", 1000, 0.01, 2.5, "Canada 10 years")}
LOOK = ["^RUT", "^NDX", "^SOX", "^DJT", "^DJU", "XLY", "XLP"]


# ------------------------------------------------------------------------------------------------ tools
def smooth_z(x, days: int = 756):
    """Distance from the average of the last years in their standard deviations, -3 to 3."""
    r = x.rolling(days, min_periods=252)
    return ((x - r.mean()) / r.std().replace(0, np.nan)).clip(-3, 3)


def move(path, n: int):
    """Move over n days of a path of daily standard deviations: about 1 in size."""
    return (path - path.shift(n)) / n**0.5


def deviations(chg: pd.DataFrame, ok: pd.DataFrame) -> pd.DataFrame:
    """Daily moves in standard deviations known the evening before; missing on days without a quote."""
    c = chg.where(ok > 0)
    sig = 0.7 * (c**2).ewm(span=32, min_periods=40).mean() ** 0.5 + 0.3 * (c**2).ewm(span=2520, min_periods=40).mean() ** 0.5
    return (c / sig.shift().ffill().replace(0, np.nan)).clip(-8, 8)


class World:
    """Everything the rules look at, one row per day of the panel."""

    def __init__(self, end: str):
        p = lab.prices(end)
        self.end, self.price, self.carry, self.ok = end, p["price"], p["carry"], p["ok"]
        self.days = self.price.index
        self.z = deviations(p["chg"], p["ok"])
        self.path = self.z.fillna(0).cumsum().where(self.z.ffill().notna())
        self.live = self._table("live")[FUTURES + ["VX"]] == 1
        index = {}
        for t in [*HOME_INDEX.values(), *LOOK]:
            s = np.log(lab.yahoo(t, end)["close"])
            d = s.diff()
            index[t] = (d / d.ewm(span=63, min_periods=40).std().shift()).clip(-8, 8).fillna(0).cumsum().reindex(self.days, method="ffill", limit=10)
        self.index = pd.DataFrame(index)
        self.gauges = self._gauges()

    def _table(self, what: str) -> pd.DataFrame:
        """A table of the engine (it uses the past only: cme_engine canary)."""
        from src.cme import engine
        with tempfile.TemporaryDirectory() as tmp:
            engine.run("dump", panel=lab._stem(self.end), what=what, out=f"{tmp}/x")
            return pd.DataFrame(engine.read_table(f"{tmp}/x"), self.days, self.price.columns)

    def bonds(self) -> dict[str, pd.DataFrame]:
        """Foreign bond futures, a day late: path in standard deviations and roll yield in per cent of the price."""
        if not hasattr(self, "_bonds"):
            from src.cme.data import clean_market
            path, roll = {}, {}
            for k, c in BONDS.items():
                q = clean_market(c, self.end)
                x = lab._spoil(q[["price", "chg", "carry"]])
                z = deviations(x[["chg"]], x[["chg"]].notna().astype(float))["chg"]
                path[k] = z.fillna(0).cumsum().reindex(self.days, method="ffill", limit=10).shift()
                roll[k] = (100 * x["carry"] / x["price"]).reindex(self.days, method="ffill", limit=60).shift()
            self._bonds = {"path": pd.DataFrame(path), "roll": pd.DataFrame(roll)}
        return self._bonds

    def _gauges(self) -> pd.DataFrame:
        """The gauges, all about between -3 and 3, none of them fitted."""
        m, x, g = self.path, self.price, {}
        i = self.index
        q = lambda a: move(m[a], 63)                                           # noqa: E731
        for a in ("ES", "ZN", "CL", "GC", "HG", "ZC", "_DX", "_IRX", "_TNX", "_VIX", "6J"):
            g[f"move {a}"] = q(a)
        g["copper gold"] = q("HG") - q("GC")
        g["silver gold"] = q("SI") - q("GC")
        g["platinum gold"] = smooth_z(np.log(x["PL"] / x["GC"]))
        g["aussie yen"] = q("6A") - q("6J")
        g["credit"] = move(m["_HYG"], 63) - move(m["_IEF"], 63)
        g["quality credit"] = move(m["_LQD"], 63) - move(m["_IEF"], 63)
        g["slope"] = smooth_z(x["_TNX"] - x["_IRX"], 2520)
        g["belly"] = smooth_z(2 * x["_FVX"] - x["_TNX"] - x["_IRX"], 2520)
        g["fear"] = smooth_z(np.log(x["_VIX"]))
        g["small big"] = move(i["^RUT"], 63) - q("_SPX")
        g["transport utilities"] = move(i["^DJT"], 63) - move(i["^DJU"], 63)
        g["chips"] = move(i["^SOX"], 63) - move(i["^NDX"], 63)
        g["shops"] = move(i["XLY"], 63) - move(i["XLP"], 63)
        g["world stocks"] = pd.concat([move(i[t], 63) for t in ("^FTSE", "^GDAXI", "^N225", "^GSPTSE", "^AORD")], axis=1).mean(axis=1) - q("_SPX")
        g["stocks with bonds"] = smooth_z(self.z["ES"].fillna(0).ewm(halflife=60).corr(self.z["ZN"].fillna(0)), 2520)
        return pd.DataFrame(g).clip(-3, 3)

    def mean_move(self, names, n: int) -> pd.Series:
        return move(self.path[list(names)], n).mean(axis=1)

    def factors(self, k: int) -> "Factors":
        if not hasattr(self, "_corr"):
            self._corr = correlations(self.z[FUTURES].fillna(0).to_numpy().clip(-4, 4), self.live[FUTURES].to_numpy())
        return Factors(self._corr, k)

    def trade(self, table: pd.DataFrame, direct: bool = True) -> pd.Series:
        return lab.futures(table, self.end, direct=direct)["net"]

    def book(self, units: pd.DataFrame) -> pd.Series:
        """Positions in units of risk; 1 = usual."""
        return self.trade(10 * units.where(self.live.reindex(columns=units.columns)))


def correlations(z: np.ndarray, live: np.ndarray, halflife: float = 250, step: int = 5) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Every fifth day: (day, the live markets, eigenvectors of their correlation matrix, the strongest first)."""
    q, S, out = 0.5 ** (1 / halflife), np.zeros((z.shape[1],) * 2), []
    for t in range(len(z)):
        S = q * S + np.outer(z[t], z[t])
        if t % step == 0:
            on = np.flatnonzero(live[t] & (np.diag(S) > 0))
            if len(on) >= 10:
                d = np.diag(S)[on] ** 0.5
                out.append((t, on, np.linalg.eigh(S[np.ix_(on, on)] / np.outer(d, d))[1][:, ::-1]))
    return out


class Factors:
    """The first k common factors of all live markets, as known on each day."""

    def __init__(self, parts, k: int):
        self.parts, self.k = parts, k

    def without(self, x: np.ndarray, late: int = 0) -> np.ndarray:
        """Every row of x (days x markets) less its part along the factors that were known `late` days before; missing where a market was not live."""
        out = np.full(x.shape, np.nan)
        for n, (t, on, V) in enumerate(self.parts):
            a, b = t + late, (self.parts[n + 1][0] if n + 1 < len(self.parts) else len(x)) + late
            y, U = np.nan_to_num(x[a:b][:, on]), V[:, :self.k]
            if len(y):
                out[a:b][:, on] = y - y @ U @ U.T
        return out


# ------------------------------------------------------------------------------------------------ many weak gauges, regimes
def many(w: World, ahead: int) -> pd.Series:
    X = w.gauges.fillna(0).to_numpy()
    z = w.z[FUTURES]
    y = z.fillna(0).rolling(ahead).sum() / ahead**0.5                            # the move of the last `ahead` days ...
    known = z.notna().rolling(ahead).sum() > ahead / 2
    y = (y - y.where(known).expanding(1).mean()).where(known).fillna(0).to_numpy()
    before = np.vstack([np.zeros((ahead + 1, X.shape[1])), X[:-ahead - 1]])       # ... and the gauges of the evening before it could be traded
    # Running sums only: the slope of day t knows what had happened by day t.
    XY = np.cumsum(before[:, :, None] * y[:, None, :], axis=0)
    XX = np.cumsum(before[:, :, None] ** 2 * (known.to_numpy(float))[:, None, :], axis=0)
    slope = np.where(XX > 1250 * 0.2, XY / np.maximum(XX, 1), 0.0)
    f = pd.DataFrame(np.einsum("tg,tgj->tj", X, slope), w.days, FUTURES)
    f = f / f.abs().where(w.live[FUTURES]).stack().groupby(level=0).mean().expanding(250).mean().reindex(w.days).to_numpy()[:, None]
    return w.trade((10 * f).clip(-20, 20), direct=False)


def state(w: World) -> pd.DataFrame:
    """Seven numbers at the end of every month: change over a year against its own ten years."""
    x = w.price
    s = pd.DataFrame({"stocks": np.log(x["_SPX"]), "slope": x["_TNX"] - x["_IRX"], "oil": w.path["HO"], "copper": w.path["HG"].fillna(w.path["SI"]), "bills": x["_IRX"],
                      "fear": np.log(x["_VIX"]), "together": w.z["ES"].fillna(0).ewm(halflife=60).corr(w.z["ZN"].fillna(0))})
    d = s.diff(252)
    return (d / d.rolling(2520, min_periods=504).std()).clip(-3, 3)[month_ends(w.days)]


def month_ends(days: pd.DatetimeIndex) -> np.ndarray:
    """The first day of a new month (then the old one is known to be over)."""
    return np.r_[False, days.month[1:] != days.month[:-1]]


def after(w: World, s: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Move of every market from two days after a month's state to the next one, in standard deviations; and whether it was quoted."""
    p = w.path[FUTURES].shift(-1).reindex(s.index)                                # used only for months that are over: see the callers
    y = (p.shift(-1) - p) / 21**0.5
    return y.to_numpy(), y.notna().to_numpy()


def spread_out(w: World, f: np.ndarray, rows: pd.DatetimeIndex) -> pd.Series:
    d = pd.DataFrame(f, rows, FUTURES).reindex(w.days).ffill(limit=30)
    size = d.abs().where(w.live[FUTURES]).mean(axis=1).expanding(250).mean()
    return w.trade((10 * d.div(size, axis=0)).clip(-20, 20), direct=False)


def near(w: World, share: float) -> pd.Series:
    s = state(w)
    X, (Y, seen) = s.to_numpy(), after(w, s)
    f = np.full(Y.shape, np.nan)
    for t in range(len(s)):
        past = [i for i in range(t - 1) if np.isfinite(X[i]).sum() >= 5]          # month t - 1 ends with a price of tomorrow, so it is left out
        if len(past) < 60 or np.isfinite(X[t]).sum() < 5:
            continue
        d = np.sqrt(np.nanmean((X[past] - X[t]) ** 2, axis=1))
        best = np.array(past)[np.argsort(d, kind="stable")[:max(6, round(share * len(past)))]]
        n = seen[best].sum(0)
        f[t] = np.where(n >= 5, np.nansum(Y[best], 0) / np.maximum(n, 1) - np.nansum(Y[past], 0) / np.maximum(seen[past].sum(0), 1), np.nan)
    return spread_out(w, f, s.index)


def cluster(w: World, k: int) -> pd.Series:
    from sklearn.cluster import KMeans
    s = state(w)
    X, (Y, seen) = s.fillna(0).to_numpy(), after(w, s)
    good = np.isfinite(s.to_numpy()).sum(1) >= 5
    f, model = np.full(Y.shape, np.nan), None
    for t in range(len(s)):
        past = np.flatnonzero(good[:max(t - 1, 0)])
        if len(past) < 60 or not good[t]:
            continue
        if model is None or s.index[t].month == 1:
            model = KMeans(k, n_init=10, random_state=0).fit(X[past])
        same = past[model.predict(X[past]) == model.predict(X[t:t + 1])[0]]
        n = seen[same].sum(0)
        f[t] = np.where(n >= 5, np.nansum(Y[same], 0) / np.maximum(n, 1) - np.nansum(Y[past], 0) / np.maximum(seen[past].sum(0), 1), np.nan)
    return spread_out(w, f, s.index)


#            growth inflation tighter fear
LIKES = {"EQUITY": (1, -1, -1, -1), "RATES": (-1, -1, -1, 1), "FX": (1, 0, -1, -1), "SAFE_FX": (-1, 0, -1, 1), "METALS": (1, 1, -1, -1), "GOLD": (-1, 1, -1, 1),
         "ENERGY": (1, 1, 0, -1), "GRAINS": (0, 1, 0, 0), "MEATS": (1, 0, 0, 0)}


def economy(w: World, n: int) -> pd.Series:
    m, i = partial(w.mean_move, n=n), w.index
    growth = pd.concat([m(["HG"]) - m(["GC"]), m(["6A"]) - m(["6J"]), move(i["^DJT"], n) - move(i["^DJU"], n), move(i["XLY"], n) - move(i["XLP"], n),
                        m(["_HYG"]) - m(["_IEF"]), move(i["^RUT"], n) - m(["_SPX"])], axis=1).mean(axis=1)
    inflation = pd.concat([m(["CL", "HO"]), m(["ZC", "ZW", "ZS"]), m(["GC"]), m(["_TNX"])], axis=1).mean(axis=1)
    tighter = pd.concat([m(["_IRX"]), m(["_FVX"]) - m(["_TNX"])], axis=1).mean(axis=1)
    fear = pd.concat([m(["_VIX"]), m(["6J"]) - m(["6B"])], axis=1).mean(axis=1)
    G = pd.concat([growth, inflation, tighter, fear], axis=1).ewm(span=5).mean()
    G = G / G.expanding(500).std()
    f = {}
    for s in FUTURES:
        k = "SAFE_FX" if s in ("6J", "6S") else "GOLD" if s == "GC" else CLS[s]
        a = np.array(LIKES[k], float)
        f[s] = (G * a).sum(axis=1, min_count=2) / (a**2).sum() ** 0.5
    return w.trade((10 * pd.DataFrame(f)).clip(-20, 20), direct=False)


# ------------------------------------------------------------------------------------------------ countries
def rate_gap(w: World, n: int) -> pd.Series:
    gap = (100 * w.carry / w.price)[list(HOME_INDEX)].rolling(20, min_periods=5).median()
    d = gap - gap.shift(n)
    return w.book((d / d.rolling(1260, min_periods=252).std().replace(0, np.nan)).clip(-2, 2))


def stock_gap(w: World, n: int) -> pd.Series:
    us = w.mean_move(["_SPX"], n)
    return w.book(pd.DataFrame({k: 0.7 * (move(w.index[t], n) - us) for k, t in HOME_INDEX.items()}).clip(-2, 2))


def foreign_bonds(w: World, n: int) -> pd.Series:
    x = (move(w.bonds()["path"], n).mean(axis=1) - w.mean_move(["ZN"], n)).clip(-2, 2)
    return w.book(pd.DataFrame({s: x / 3 for s in ("ZF", "ZN", "ZB")}))


def fx_curve(w: World, span: int) -> pd.Series:
    r = smooth_z(w.bonds()["roll"].ewm(span=span, min_periods=span // 2).mean(), 2520)
    r = r.where(r.notna().sum(axis=1) >= 2)
    return w.book(-r.sub(r.mean(axis=1), axis=0))


def fair_value(w: World, n: int) -> pd.Series:
    X = w.path[["ES", "ZN", "HO", "GC", "SI"]]
    out = {}
    for s in HOME_INDEX:
        y, b = w.path[s], np.full(len(w.days), np.nan)
        D = np.column_stack([np.ones(len(X)), X.to_numpy()])
        good = np.isfinite(D).all(1) & y.notna().to_numpy()
        D, v = np.where(good[:, None], D, 0.0), np.where(good, y.to_numpy(), 0.0)
        level = D[good][0] if good.any() else 0
        D = np.where(good[:, None], D - np.r_[0, level[1:]], 0.0) if good.any() else D
        A, B, C = np.cumsum(D[:, :, None] * D[:, None, :], 0), np.cumsum(D * v[:, None], 0), np.cumsum(v * v)
        cnt = np.cumsum(good)
        for t in range(n, len(D)):
            if good[t] and cnt[t] - cnt[t - n] > 0.9 * n:
                XX, Xy = A[t] - A[t - n], B[t] - B[t - n]
                beta = np.linalg.lstsq(XX, Xy, rcond=1e-10)[0]
                rss = (C[t] - C[t - n]) - beta @ Xy
                if rss > 0:
                    b[t] = (v[t] - D[t] @ beta) / (rss / n) ** 0.5
        out[s] = -pd.Series(b, w.days).clip(-2, 2)
    return w.book(pd.DataFrame(out))


# ------------------------------------------------------------------------------------------------ neutral books
def rest(w: World, n: int, skip: int, sign: float, k: int = 5) -> pd.Series:
    f = w.factors(k)
    e = f.without(w.z[FUTURES].fillna(0).to_numpy(), late=1)
    x = pd.DataFrame(e, w.days, FUTURES).fillna(0).cumsum()
    x = move(x.shift(skip), n - skip)
    x = (sign * x / x.where(w.live[FUTURES]).std(axis=1).to_numpy()[:, None]).clip(-2, 2)
    if n <= 21:
        x = x.ewm(span=max(2, n // 2)).mean()
    return w.book(pd.DataFrame(f.without(x.to_numpy()), w.days, FUTURES))


def low_beta(w: World, n: int) -> pd.Series:
    r = lab.prices(w.end)["chg"][FUTURES] / w.price[FUTURES].shift().abs()
    r = r.where(w.ok[FUTURES] > 0)
    out = pd.DataFrame(np.nan, w.days, FUTURES)
    for g in sorted(set(CLS.values())):
        s = [m for m in FUTURES if CLS[m] == g]
        a = r[s].where(w.live[s])
        common = a.mean(axis=1)
        beta = a.fillna(0).rolling(n).cov(common.fillna(0)).div(common.rolling(n, min_periods=n // 2).var(), axis=0).where(w.live[s])
        rank = beta.rank(axis=1)
        x = -(rank.sub(rank.mean(axis=1), axis=0))
        x = x.div(x.abs().sum(axis=1).replace(0, np.nan), axis=0)
        # Equal risk of the two sides against the group: every leg has the same volatility per unit, so plain ranks do it.
        out[s] = x.ewm(span=20).mean().where(w.live[s])
    return w.book(out)


CLASSES = ["EQUITY", "RATES", "FX", "METALS", "ENERGY", "GRAINS", "MEATS"]


def class_mom(w: World, n: int) -> pd.Series:
    z, live = w.z[FUTURES].fillna(0), w.live[FUTURES]
    base = {}
    for g in CLASSES:
        s = [m for m in FUTURES if CLS[m] == g]
        x = z[s].where(live[s].shift().eq(True)).mean(axis=1).fillna(0)
        base[g] = (x / (x**2).ewm(span=250, min_periods=60).mean().shift() ** 0.5).clip(-8, 8).fillna(0).cumsum()
    m = move(pd.DataFrame(base), n)
    m = m.sub(m.mean(axis=1), axis=0).clip(-2, 2)
    out = {}
    for g in CLASSES:
        s = [q for q in FUTURES if CLS[q] == g]
        for q in s:
            out[q] = m[g] / live[s].sum(axis=1).replace(0, np.nan) ** 0.75
    return w.book(pd.DataFrame(out)[FUTURES])


# ------------------------------------------------------------------------------------------------ stocks, bonds, fear
def bonds_stocks(w: World, n: int) -> pd.Series:
    b, s = w.mean_move(["ZN"], n).clip(-2, 2), w.mean_move(["ES"], n).clip(-2, 2)
    return w.book(pd.DataFrame({"ES": b, "ZN": -s}))


def parity_exit(w: World, n: int) -> pd.Series:
    c = w.z["ES"].fillna(0).rolling(n).corr(w.z["ZN"].fillna(0))
    leave = (c > 0) & (w.mean_move(["ZN"], n) < 0) & (w.mean_move(["ES"], n) < 0)
    x = {"ES": 0.25, "ZN": (0.25 * ~leave).ewm(span=5).mean(), "GC": 0.25} | {s: 0.25 / 4 for s in ("HG", "HO", "ZC", "ZS")}
    return w.book(pd.DataFrame(x, w.days))


def stress_vix(w: World, n: int) -> pd.Series:
    m = partial(w.mean_move, n=n)
    x = pd.concat([m(["_VIX"]), m(["_IEF"]) - m(["_HYG"]), m(["6J"]) - m(["6A"]), m(["GC"]) - m(["HG"]), -m(["_SPX"])], axis=1).mean(axis=1)
    return w.book(pd.DataFrame({"VX": x.ewm(span=3).mean().clip(0, 2)}))


def neutral(w: World, rule: str, k: int) -> pd.Series:
    x = w._table(rule)[FUTURES] / 10
    live = w.live[FUTURES] & x.notna()
    n = pd.DataFrame({m: live[[q for q in FUTURES if CLS[q] == CLS[m]]].sum(axis=1) for m in FUTURES})
    x = (x / n**0.5).where(live)                                                  # groups share as in the engine
    return w.book(pd.DataFrame(w.factors(k).without(x.to_numpy()), w.days, FUTURES))


FIRST = {
    **{f"many_{h}": partial(many, ahead=h) for h in (10, 21, 42)},
    **{f"near_{q}": partial(near, share=q / 100) for q in (10, 20, 40)},
    **{f"cluster_{k}": partial(cluster, k=k) for k in (3, 5, 8)},
    **{f"economy_{n}": partial(economy, n=n) for n in (63, 126, 252)},
    **{f"rate_gap_{n}": partial(rate_gap, n=n) for n in (21, 63, 126)},
    **{f"stock_gap_{n}": partial(stock_gap, n=n) for n in (21, 63, 126)},
    **{f"foreign_bonds_{n}": partial(foreign_bonds, n=n) for n in (10, 21, 63)},
    **{f"fx_curve_{n}": partial(fx_curve, span=n) for n in (20, 60, 120)},
    **{f"fair_value_{n}": partial(fair_value, n=n) for n in (126, 252, 504)},
    **{f"rest_rev_{n}": partial(rest, n=n, skip=0, sign=-1.0) for n in (5, 10, 21)},
    **{f"rest_mom_{n}": partial(rest, n=n, skip=21, sign=1.0) for n in (63, 126, 252)},
    **{f"low_beta_{n}": partial(low_beta, n=n) for n in (125, 250, 500)},
    **{f"class_mom_{n}": partial(class_mom, n=n) for n in (63, 126, 252)},
    **{f"bonds_stocks_{n}": partial(bonds_stocks, n=n) for n in (63, 126, 252)},
    **{f"parity_exit_{n}": partial(parity_exit, n=n) for n in (60, 120, 250)},
    **{f"stress_vix_{n}": partial(stress_vix, n=n) for n in (5, 10, 21)},
    **{f"trend_neutral_{k}": partial(neutral, rule="combo_trend", k=k) for k in (1, 3, 5)},
    **{f"carry_neutral_{k}": partial(neutral, rule="combo_carry", k=k) for k in (1, 3, 5)},
}


# ------------------------------------------------------------------------------------------------ the second list
def one_leg(w: World, n: int, stocks: bool) -> pd.Series:
    x = w.mean_move(["ZN" if stocks else "ES"], n).clip(-2, 2)
    return w.book(pd.DataFrame({"ES": x} if stocks else {"ZN": -x}))


def bonds_stocks_avg(w: World) -> pd.Series:
    f = lambda s: sum(w.mean_move([s], n).clip(-2, 2) for n in (63, 126, 252)) / 3                     # noqa: E731
    return w.book(pd.DataFrame({"ES": f("ZN"), "ZN": -f("ES")}))


GROWTH = {"EQUITY": ["ES", "NQ", "YM", "RTY", "EMD"], "METALS": ["HG", "PL", "PA", "SI"], "ENERGY": ["CL", "HO", "RB"], "FX": ["6A", "6C", "6N", "6M", "6L"]}


def easy_money(w: World, n: int) -> pd.Series:
    x = w.mean_move(["ZN"], n).clip(-2, 2)
    return w.book(pd.DataFrame({s: 0.25 * x / w.live[g].sum(axis=1).replace(0, np.nan) for g in GROWTH.values() for s in g}))


def minvar(w: World, rule: str, shrink: float) -> pd.Series:
    x = (w._table(rule)[FUTURES] / 10).to_numpy()
    live, z = w.live[FUTURES].to_numpy(), w.z[FUTURES].fillna(0).to_numpy().clip(-4, 4)
    q, S, out = 0.5 ** (1 / 250), np.zeros((len(FUTURES),) * 2), np.full(x.shape, np.nan)
    on, inv = np.array([], int), np.zeros((0, 0))
    for t in range(len(z)):
        S = q * S + np.outer(z[t], z[t])
        if t % 5 == 0:
            on = np.flatnonzero(live[t] & (np.diag(S) > 0))
            d = np.diag(S)[on] ** 0.5
            C = (1 - shrink) * S[np.ix_(on, on)] / np.outer(d, d)
            C[np.diag_indices(len(on))] = 1.0
            inv = np.linalg.inv(C)
        if len(on) >= 10:
            out[t, on] = inv @ np.nan_to_num(x[t, on]) / len(on) ** 0.5
    return w.book(pd.DataFrame(out, w.days, FUTURES))


def policy_curve(w: World, n: int) -> pd.Series:
    x = -w.mean_move(["_IRX"], n).clip(-2, 2)
    return w.book(pd.DataFrame({"ZF": x / 2, "ZB": -x / 2}))


SLOW = ["HYG", "JNK", "EMB", "BKLN", "PFF", "CWB"]


def credit(w: World, n: int, hedged: bool) -> pd.Series:
    r = {}
    for t in SLOW + ["SPY", "IEF"]:
        d = lab.yahoo(t, w.end)
        r[t] = ((d["close"] + d["dividend"]) / d["close"].shift() - 1).iloc[1:]
    r = pd.DataFrame(r).loc["2007-01-01":]
    on = (r["SPY"].rolling(n).sum() > 0).astype(float)
    sig = r[SLOW].rolling(126, min_periods=60).std() * lab.YEAR**0.5
    x = (0.10 / sig).clip(upper=2.0)
    x = x.div(x.notna().sum(axis=1).replace(0, np.nan), axis=0).mul(on, axis=0)
    # Sized every 21 days, or when the signal changes: small daily changes of the size are not worth a trade.
    keep = (on != on.shift()) | (pd.Series(np.arange(len(r)) % 21 == 0, r.index))
    W = x.fillna(0.0)
    if hedged:
        X = r[["SPY", "IEF"]]
        V = X.rolling(252, min_periods=60).cov().unstack()
        a, b, c = V[("SPY", "SPY")], V[("IEF", "IEF")], V[("SPY", "IEF")]
        for t in ("SPY", "IEF"):
            W[t] = 0.0
        for s in SLOW:
            u, v = r[s].rolling(252, min_periods=60).cov(r["SPY"]), r[s].rolling(252, min_periods=60).cov(r["IEF"])
            det = a * b - c * c
            W["SPY"] -= (x[s] * (u * b - v * c) / det).fillna(0.0)
            W["IEF"] -= (x[s] * (v * a - u * c) / det).fillna(0.0)
    return lab.target_volatility(lab.funds(W[keep], w.end)["net"].loc["2007-06-01":])


def chooser(w: World) -> pd.Series:
    r = pd.DataFrame({k: f(w) for k, f in FIRST.items()}).loc["1990-01-01":]
    out = pd.Series(0.0, r.index)
    for y in range(1995, r.index[-1].year + 1):
        x = r.loc[:f"{y - 1}-12-31"]
        x = x.loc[:, (x != 0).sum() > 1250]
        t = x.mean() / x.std() * len(x) ** 0.5
        if len(good := t.index[t > 1]):
            out.loc[f"{y}"] = r.loc[f"{y}", good].mean(axis=1)
    return lab.target_volatility(out[out.ne(0).cumsum() > 0])                    # leading zeros would make the first sizes infinite


SECOND = {
    "bonds_stocks_31": partial(bonds_stocks, n=31), "bonds_stocks_avg": bonds_stocks_avg,
    **{f"stocks_by_bonds_{n}": partial(one_leg, n=n, stocks=True) for n in (63, 126, 252)},
    **{f"bonds_by_stocks_{n}": partial(one_leg, n=n, stocks=False) for n in (63, 126, 252)},
    **{f"easy_money_{n}": partial(easy_money, n=n) for n in (63, 126, 252)},
    **{f"carry_minvar_{s}": partial(minvar, rule="combo_carry", shrink=s / 100) for s in (20, 50, 80)},
    **{f"trend_minvar_{s}": partial(minvar, rule="combo_trend", shrink=s / 100) for s in (20, 50, 80)},
    **{f"policy_curve_{n}": partial(policy_curve, n=n) for n in (63, 126, 252)},
    **{f"credit_follow_{n}": partial(credit, n=n, hedged=False) for n in (5, 10, 21)},
    **{f"credit_hedged_{n}": partial(credit, n=n, hedged=True) for n in (5, 10, 21)},
    "chooser": chooser,
}
RULES = {**FIRST, **SECOND}


def run(end: str = DEV_END, names: list[str] | None = None) -> pd.DataFrame:
    lab.guard(end)
    w = World(end)
    out = {k: RULES[k](w) for k in names or RULES}
    # At least 1990; the junk test and the final test need the same call.
    return pd.DataFrame(out).loc["1990-01-01":]


if __name__ == "__main__":
    r = run()
    lab.finish("macro", r, CANDIDATES, TRIED)
    sys.exit(0)
