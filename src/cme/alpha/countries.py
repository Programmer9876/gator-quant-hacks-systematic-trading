"""
countries.py -- choosing between countries: bond against bond, stock index against stock index, and two older rules taken abroad.

    python -m src.cme.alpha.countries         # everything below on the development years -> results/cme/alpha/countries.csv

Data: the panel both_dev (43 CME futures and 36 from other exchanges: python -m src.cme.world build both) and the American bill rate from Yahoo.
One market a country: twelve stock indexes and seven ten-year bonds. Few are old: indexes 1982 America, 1984 Britain, 1986 Hong Kong, 1992 Spain, 2000
Germany, the rest 2001 to 2014; bonds 1982 America, 1983 Britain, 1993 Canada, 2001 Japan, 2006 Germany, 2010 Italy, 2012 France. A market can be held
after a year of prices, and a comparison needs three: stocks begin in 1990 (with three markets until 1996) and bonds in 1994. With fewer than five markets
(before March 2001 and December 2007) a result says little.

TIME. Asia closes ten hours before New York. Decisions use the closes of day t in all countries, and every order is filled at the market's NEXT close.

PASS MARK for the two rules of macro.py, written before their first result on this panel (their own setting, nothing new, after costs):
 bonds_stocks_abroad_63 (all countries but America) passes with
    a t-value of alpha of at least 1.65; a profit in both halves, at double cost and one day later; a profit in at least three of the four countries alone,
    and a profit without Britain.
 policy_curve_abroad_252 passes with the same, but in at least two of its three countries (no part about Britain).
 A rule that fails leaves the candidates of macro.py. (The British, German and Japanese pairs were seen before in cash indexes, before costs, and looked
 good; the German curve was seen too, and looked bad. Only France, Italy and Canada's curve are entirely new, so a pass is worth less than it seems.)

THE LIST (written before any result; three settings each, the middle one is the usual one)
 Inside a class, always as much risk long as short; the weights are the ranks:
 stock_carry_N, bond_carry_N     highest roll yield against lowest, averaged over N days (Koijen, Moskowitz, Pedersen, Vrugt 2018). Stock dividends
                                 come once a year, so a year is the usual setting there.
 stock_mom_N, bond_mom_N         gain of the last N days without the last 21 (Asness, Moskowitz, Pedersen 2013).
 stock_value_N, bond_value_N     smallest gain of the last N days against the largest: five years is usual.
 bond_yield                      highest yield worked out from the price of the future (its coupon is a fixed number) against the lowest.
 stock_safe_N, bond_safe_N       least beta to the class against most (Frazzini, Pedersen 2014).
 curve_carry_N                   in every country with two maturities: long the one with more roll yield for its risk, short the other.
 stocks_mix, bonds_mix           plain average of the positions of the middle settings of these rules.
 Who follows whom, over N days; the follower is bought with the leader sold against it when it lags, and the reverse:
 us_stocks_lead_N                all indexes after the S&P (Rapach, Strauss, Zhou 2013).
 us_bonds_lead_N                 all bonds after the American ten-year note.
 region_lead_N                   the smaller markets of Europe after Germany, of Asia after Japan, stocks and bonds.
 The older rules:
 bonds_stocks_{abroad,world}_N, bonds_stocks_CC          all without America, all, and one country alone (usual setting only)
 policy_curve_{abroad,world}_N, policy_curve_CC
 book                            equal risk in stocks_mix, bonds_mix, curve_carry, bonds_stocks_world and policy_curve_world, middle settings, no fitted weight.

VERDICT ON THE PASS MARK. bonds_stocks_abroad_63 passes every part, but most of its history is Britain: the three countries without it start in 2007 and
prove little by themselves. policy_curve_abroad_252 fails (it loses) and has left the candidates of macro.py. Choosing between countries by carry,
momentum, value, yield or low risk, and following the leading country, found nothing.

NUMBERS, 1990 to 2018, after costs, computed again on the repaired code in December 2026 (Sharpe ratio of the whole life, of its two halves; t = t-value of alpha):
                             Sharpe  half 1  half 2      t   double cost  a day later
 bonds_stocks_world_63         0.57    0.47    0.67   3.16          0.45         0.54     the candidate; chance of luck among 155 variants 0.03
 bonds_stocks_world_31, _126   0.48, 0.45            2.74, 2.22     0.29, 0.37   0.49, 0.44     its neighbours
 bonds_stocks_abroad_63        0.54    0.48    0.59   2.84          0.46         0.50     from 1990; Britain alone until December 2007
 one country: Britain 0.51 (t 2.92), Japan 0.44 (from 2011), Germany 0.14 (from 2007), France 0.13 (from 2013); without Britain 0.25 (t 0.73)
 policy_curve_abroad_252      -0.53   -0.19   -0.77  -1.49         -0.64        -0.48     Canada 0.16, Germany -0.42, Italy -0.76
 book                          0.36    0.69    0.07   2.14          0.13         0.36
The code and the data of the first run (25 December 2026) give the same daily returns to the last digit: no repair since then touches this panel or the back-test
of a table of positions. Only the chance of luck has moved, from 0.02 to 0.03, because it now counts the 95 variants of macro.py that are not in the table.
The candidate earned in 19 of 29 years; the best, 2018, brought 25%: without it the Sharpe ratio is 0.50 (t 2.66), without the best three years 0.40.
It is the sum of two bets that are little alike (America with Britain: correlation 0.37); America alone, the candidate of macro.py, has 0.43 (t 2.78) here.

WHAT THE AUDIT ADDED (January 2027, years up to 2018 only).
 A second version, written from the sentence in CANDIDATES alone with a back-test of its own, has Sharpe 0.50, t 3.07, and a correlation of 0.98 with the candidate.
 The difference is how a move is measured (63 days' gain over today's volatility instead of daily steps over the volatility of their own day): so 0.5 is a
 better guess of its size than 0.57.
 The money comes from 1990 to 2008 (0.71) and from 2018. In the nine years 2009 to 2017 it earned nothing: Sharpe 0.05, t -0.21.
 1985 to 1989, outside the test above, with America and Britain only: 1.06, but 47 of its 58 points are 1987; the rule was short of stocks on October 19.
 Whole contracts: an account of 1 million dollars 0.59, of 5 million 0.57, of 100,000 0.31 and a loss since 2009 (it cannot hold half a contract).
 The position is no insurance: it can be long of stocks at up to 2.5 times the capital and short of bonds at up to 8 times. Stocks 20% down and bonds 4% up in one
 day would cost 33% on the worst 5% of all days, 47% on the worst 1%.
 155 is a lower bound: macro.py runs 81 rules and its other tries (foreign cash indexes, other pairs of maturities) were not listed one by one. With 215 the chance
 of luck would be 0.05.

A LATER END. The panel both_<end> has to be built first (alpha_lab build). After 2024-03-28 a market goes on only if the newer data set has its file; one without
it falls silent, its country is dropped and the rest gets its share. World warns about that. The coupons in COUPON are known up to 2018 only: bond_yield,
bonds_mix and book need the later changes, the candidate does not.

LOOK-AHEAD TESTS. lab.peek on all 60 columns with junk after 1992-09-11, 1998-08-14, 2008-10-03, 2011-08-04, 2011-12-23, 2013-10-04, 2015-08-20 and
2018-02-02, and lab.shorter with files that end in 2016: nothing. Since December 2026 the engine reads the junk as well (who can be held, the size of the
book); before, it read the true file, and a rule that knew a week early which market falls silent was not caught. The junk does not reach what is written
down here by hand: the coupons and their dates, the years of the bonds, the list of markets and pairs.
"""
from __future__ import annotations

import sys
import tempfile
import warnings
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from src.cme import alpha_lab as lab
from src.cme.alpha.macro import deviations, move
from src.cme.data import DEV_END, load_panel, save_panel

CANDIDATES: dict[str, str] = {
    "bonds_stocks_world_63": "in America, Britain, Germany, Japan and France: the stock index in proportion to the last 63 days' move of the country's ten-year bond (every day's "
                             "change divided by the volatility known the evening before, their sum divided by the root of 63, at most 2), the bond against the same number of "
                             "the index; every country the same share",
}
TRIED = 155                     # this list and the 95 of macro.py

STOCKS = ["ES", "FTSE", "DAX", "CAC", "AEX", "IBEX", "SMI", "HSI", "SIMSCI", "TOPIX", "KOSPI", "A50"]
BONDS = ["ZN", "GILT", "BUND", "JGB", "CGB", "OAT", "BTP"]
PAIRS = {"US": ("ES", "ZN"), "GB": ("FTSE", "GILT"), "DE": ("DAX", "BUND"), "JP": ("TOPIX", "JGB"), "FR": ("CAC", "OAT")}
CURVES = {"US": ("ZF", "ZB"), "DE": ("BOBL", "BUND"), "IT": ("BTP3", "BTP"), "CA": ("CGF", "CGB")}
REGIONS = {"DAX": ["CAC", "AEX", "IBEX", "SMI"], "TOPIX": ["HSI", "SIMSCI", "KOSPI"], "BUND": ["OAT", "BTP"]}
# Coupon of the bond that the contract names, with the first day of the panel on which the new one is held; and the usual years left of what is delivered.
COUPON = {"ZN": [("1900", 8), ("1999-11-29", 6)], "GILT": [("1900", 12), ("1988-06-27", 9), ("1998-03-25", 7), ("2003-12-29", 6), ("2011-12-27", 4)],
          "CGB": [("1900", 9), ("2000-03-02", 6)], "BUND": [("1900", 6)], "JGB": [("1900", 6)], "OAT": [("1900", 6)], "BTP": [("1900", 6)]}
YEARS = {"ZN": 7, "GILT": 10, "CGB": 9, "BUND": 9, "JGB": 7, "OAT": 9, "BTP": 9}


def bond_yields(price: pd.Series, coupon: np.ndarray, years: float) -> pd.Series:
    """Yield in % of a bond with this price, coupon (yearly) and years to go: halving steps between -5 and 40."""
    p = price.to_numpy(float)
    lo, hi = np.full(len(p), -5.0), np.full(len(p), 40.0)
    n = np.arange(1, int(years) + 1)
    for _ in range(40):
        y = (lo + hi) / 2
        d = (1 + y[:, None] / 100) ** -n
        dear = coupon * d.sum(1) + 100 * d[:, -1] > p                              # the bond would be worth more than its price: the yield is higher
        lo, hi = np.where(dear, y, lo), np.where(dear, hi, y)
    return pd.Series(np.where(np.isfinite(p), (lo + hi) / 2, np.nan), price.index)


class World:
    def __init__(self, end: str):
        lab.guard(end)
        from src.cme.world import stem
        self.end, self.stem = end, lab._ends_in_time(stem("both", end), 3, end)
        p = load_panel(self.stem)
        t = {k: pd.DataFrame(p[k], index=p["dates"], columns=p["sym"]) for k in ("price", "chg", "carry", "ok", "roll")}
        self.price, self.chg = lab._spoil(t["price"], name="both price"), lab._spoil(t["chg"], name="both chg", signs=True)
        self.carry, self.ok = lab._spoil(t["carry"], name="both carry", signs=True), lab._spoil_flags(t["ok"], 0.8, "both ok").where(t["price"].notna(), 0.0)
        if lab._junk_after is not None:                                              # the engine must read the junk as well
            self._junk = tempfile.TemporaryDirectory()
            self.stem = Path(self._junk.name) / "panel"
            save_panel(p | {k: x.to_numpy(float) for k, x in (("price", self.price), ("chg", self.chg), ("carry", self.carry), ("ok", self.ok),
                                                              ("roll", lab._spoil_flags(t["roll"], 0.05, "both roll")))}, self.stem)
        self.days = self.price.index
        self.bill = lab.yahoo("^IRX", end)["close"].reindex(self.days, method="ffill", limit=10)
        self.live = self._live()
        quoted = self.ok.reindex(columns=sorted({m for c in PAIRS.values() for m in c})).fillna(0.0) > 0
        if lab._junk_after is None and (gone := [m for m in quoted if not quoted[m].iloc[-20:].any()]):
            warnings.warn(f"no quote in the last 20 sessions before {end}: {', '.join(gone)}; the rules go on with the other countries alone", stacklevel=2)
        self.prepare()

    def prepare(self) -> None:
        self.z = deviations(self.chg, self.ok)
        self.path = self.z.fillna(0).cumsum().where(self.z.ffill().notna())
        self.r = (self.chg / self.price.shift().abs()).where(self.ok > 0)
        self.vol = self.r.pow(2).ewm(span=63, min_periods=40).mean() ** 0.5 * 252**0.5
        # Yearly roll yield as a share of the price: the median of a month, because single quotes of the neighbour contract can be wild.
        self.roll = (self.carry / self.price.abs()).rolling(20, min_periods=3).median().ffill(limit=130)
        self.kept: dict[str, pd.DataFrame] = {}

    def _live(self) -> pd.DataFrame:
        """What the engine lets one hold (it uses the past only)."""
        from src.cme import engine
        with tempfile.TemporaryDirectory() as tmp:
            engine.run("dump", panel=self.stem, what="live", out=f"{tmp}/x")
            return pd.DataFrame(engine.read_table(f"{tmp}/x") == 1, self.days, self.price.columns)

    def trade(self, units: pd.DataFrame) -> pd.Series:
        """Net daily returns of positions in units of risk, with the settings of stressed()."""
        from src.cme import engine
        table = 10 * units.where(self.live.reindex(columns=units.columns))
        lab._note(table)
        with tempfile.TemporaryDirectory() as tmp:
            engine.write_table(f"{tmp}/x", table.reindex(columns=self.price.columns).to_numpy(float))
            engine.run("sim", "direct", panel=self.stem, forecast=f"{tmp}/x", out=f"{tmp}/r", **{"from": "19900101"}, **lab._harder({}))
            r = pd.read_csv(f"{tmp}/r.csv", index_col=0)
        r.index = pd.to_datetime(r.index.astype(str))
        return r["net"]


# ------------------------------------------------------------------------------------------------ positions, in units of risk
def ranks(w: World, signal: pd.DataFrame, least: int = 3) -> pd.DataFrame:
    """Long the high, short the low, by rank; both sides carry one unit of risk. Nothing with fewer than `least` markets."""
    x = signal.where(w.live[signal.columns])
    k = x.rank(axis=1)
    k = k.sub(k.mean(axis=1), axis=0).where(x.notna().sum(axis=1) >= least)
    k = k.div(k.clip(lower=0).sum(axis=1).replace(0, np.nan), axis=0)
    return k.fillna(0).ewm(span=5).mean().where(k.notna())


def carry(w, s, n):
    return ranks(w, w.roll[s].rolling(n, min_periods=n // 2).mean())


def mom(w, s, n):
    return ranks(w, w.path[s].shift(21) - w.path[s].shift(n))


def value(w, s, n):
    return ranks(w, -(w.path[s] - w.path[s].shift(n)))


def by_yield(w):
    y = {}
    for m in BONDS:
        c = pd.Series(np.nan, w.days)
        for day, rate in COUPON[m]:
            c[w.days >= day] = rate
        y[m] = bond_yields(w.price[m], c.to_numpy(), YEARS[m])
    return ranks(w, pd.DataFrame(y))


def safe(w, s, n):
    r = w.r[s].where(w.live[s])
    r = r.fillna(0).rolling(5).sum().where(w.live[s])                                  # weeks: the closes of a day are hours apart
    m = r.mean(axis=1)
    beta = pd.DataFrame({c: r[c].rolling(n, min_periods=n).cov(m) / m.rolling(n, min_periods=n).var() for c in s})
    return ranks(w, -beta)


def curve_carry(w, n):
    out = pd.DataFrame(0.0, w.days, sorted({m for c in CURVES.values() for m in c}))
    q = (w.roll / w.vol).clip(-3, 3).rolling(n, min_periods=n // 2).mean()
    for a, b in CURVES.values():
        x = (2 * (q[a] - q[b])).clip(-2, 2).where(w.live[a] & w.live[b]).fillna(0)
        out[a] += x / 2
        out[b] -= x / 2
    return out


def follow(w, pairs, n):
    """Every (leader, follower): buy the follower against the leader by how much more the leader has moved."""
    out, count = {}, 0
    for a, b in pairs:
        on = w.live[a] & w.live[b]
        x = (move(w.path[a], n) - move(w.path[b], n)).clip(-2, 2).where(on).fillna(0)
        out[b], out[a], count = out.get(b, 0) + x, out.get(a, 0) - x, count + on
    return pd.DataFrame(out).div(count.replace(0, np.nan), axis=0)


def bonds_stocks(w, who, n):
    """macro.bonds_stocks in every country of the list."""
    out, count = {}, 0
    for c in who:
        s, b = PAIRS[c]
        on = w.live[s] & w.live[b]
        out[s] = move(w.path[b], n).clip(-2, 2).where(on).fillna(0)
        out[b] = -move(w.path[s], n).clip(-2, 2).where(on).fillna(0)
        count = count + on
    return pd.DataFrame(out).div(count.replace(0, np.nan), axis=0)


def short_rate(w, c) -> pd.Series:
    """Path of a country's three-month rate in standard deviations. Canada: the American bill rate plus what the currency future says about the difference."""
    if c in ("DE", "IT"):
        return -w.path["EURIBOR"]
    y = w.bill if c == "US" else w.bill + 100 * (w.carry["6C"] / w.price["6C"]).rolling(20, min_periods=3).median().ffill(limit=20)
    d = pd.DataFrame({"y": y.diff()})
    return deviations(d, d.notna().astype(float))["y"].fillna(0).cumsum().where(y.notna())


def policy_curve(w, who, n):
    """macro.policy_curve in every country of the list."""
    out, count = pd.DataFrame(0.0, w.days, sorted({m for c in who for m in CURVES[c]})), 0
    for c in who:
        a, b = CURVES[c]
        on = w.live[a] & w.live[b]
        x = -move(short_rate(w, c), n).clip(-2, 2).where(on).fillna(0)
        out[a] += x / 2
        out[b] -= x / 2
        count = count + on
    return out.div(count.replace(0, np.nan), axis=0)


def mix(w, names):
    """Plain average of the positions of rules; a rule without an opinion that day leaves its share to the others."""
    t = [POSITIONS[k](w) for k in names]
    n = sum(x.notna().any(axis=1).astype(int) for x in t)
    return sum(x.reindex(columns=w.price.columns).fillna(0) for x in t).loc[:, sorted({m for x in t for m in x})].div(n.replace(0, np.nan), axis=0)


ABROAD, OUTSIDE = ["GB", "DE", "JP", "FR"], ["DE", "IT", "CA"]
_three = lambda name, f, settings, **k: {f"{name}_{n}": partial(f, n=n, **k) for n in settings}                      # noqa: E731
POSITIONS = {
    **_three("stock_carry", carry, (126, 252, 504), s=STOCKS), **_three("bond_carry", carry, (20, 60, 120), s=BONDS),
    **_three("stock_mom", mom, (126, 252, 504), s=STOCKS), **_three("bond_mom", mom, (126, 252, 504), s=BONDS),
    **_three("stock_value", value, (756, 1260, 1764), s=STOCKS), **_three("bond_value", value, (756, 1260, 1764), s=BONDS), "bond_yield": by_yield,
    **_three("stock_safe", safe, (126, 252, 504), s=STOCKS), **_three("bond_safe", safe, (126, 252, 504), s=BONDS),
    **_three("curve_carry", curve_carry, (20, 60, 120)),
    "stocks_mix": partial(mix, names=["stock_carry_252", "stock_mom_252", "stock_value_1260", "stock_safe_252"]),
    "bonds_mix": partial(mix, names=["bond_carry_60", "bond_mom_252", "bond_value_1260", "bond_yield", "bond_safe_252"]),
    **_three("us_stocks_lead", follow, (5, 21, 63), pairs=[("ES", m) for m in STOCKS[1:]]),
    **_three("us_bonds_lead", follow, (5, 21, 63), pairs=[("ZN", m) for m in BONDS[1:]]),
    **_three("region_lead", follow, (5, 21, 63), pairs=[(a, b) for a, small in REGIONS.items() for b in small]),
    **_three("bonds_stocks_abroad", bonds_stocks, (31, 63, 126), who=ABROAD), **_three("bonds_stocks_world", bonds_stocks, (31, 63, 126), who=["US", *ABROAD]),
    **{f"bonds_stocks_{c}": partial(bonds_stocks, who=[c], n=63) for c in ABROAD}, "bonds_stocks_no_GB": partial(bonds_stocks, who=ABROAD[1:], n=63),
    **_three("policy_curve_abroad", policy_curve, (126, 252, 504), who=OUTSIDE), **_three("policy_curve_world", policy_curve, (126, 252, 504), who=["US", *OUTSIDE]),
    **{f"policy_curve_{c}": partial(policy_curve, who=[c], n=252) for c in OUTSIDE},
}
BOOK = ["stocks_mix", "bonds_mix", "curve_carry_60", "bonds_stocks_world_63", "policy_curve_world_252"]


def book(r: pd.DataFrame) -> pd.Series:
    """Equal risk in the pieces that are alive."""
    x = r[BOOK]
    x = x.where(x.ne(0).cumsum() > 0)
    m = x.mean(axis=1).fillna(0)
    return lab.target_volatility(m[m.ne(0).cumsum() > 0]).reindex(r.index)


def run(end: str = DEV_END, names: list[str] | None = None) -> pd.DataFrame:
    w = World(end)
    out = pd.DataFrame({k: w.trade(POSITIONS[k](w)) for k in names or POSITIONS}).loc["1990-01-01":]
    return out if names else out.assign(book=book(out))


if __name__ == "__main__":
    lab.finish("countries", run(), CANDIDATES, TRIED)
    sys.exit(0)
