"""
curves.py -- the shape of futures curves: near against far contract months, and butterflies of three of them.

    python -m src.cme.alpha.curves            # both parts -> results/cme/alpha/curves.csv and the verdict
    python -m src.cme.alpha.curves funds      # only the part that needs nothing but Yahoo's daily prices
    python -m src.cme.alpha.curves audit      # how far the spread quotes of every futures market can be trusted

PART 1, FUTURES. Every row of the public files names up to three contract months with their prices. spread_market() follows one pair (near
minus far) or one butterfly from quote to quote: the profit of a day is always that of the SAME contracts on both days. The danger is a pair
of prices from two moments. So a day counts as a quote only if the legs agree on whether the market moved: a leg that stands still while the
other one moves by more than two ticks is old. The move of such a day is booked on the next good quote, and nobody trades on it. A market
whose spread has lately bounced back too much from day to day (the mark of unequal quotes) is not traded: see TRUST.
Cost of one spread, per side: one half-spread (at least half a tick) and two commissions, times 3 before 1995 and 2 before 2005; a change of
contracts is two such orders.

PART 2, FUNDS. The same trades with funds that hold different parts of a curve: VIXY (VIX futures of month 1-2) against VIXM (4-7), USO against
USL (oil, month 1 against the average of 12), UNG against UNL (the same for gas), and butterflies of Treasury funds. Real closes of one
moment. Thin funds pay EXTRA per side on top of the lab's cost.

THE FIRST LIST (all settings and signs written before any result was seen). Position +1 = long near, short far.
  slope      near dearer than far (a shortage) -> +1. The near month rises towards the spot price; hedgers and indexes pay for it.
  curve      the first gap is steeper than the second -> +1: the roll yield of the spread itself.
  trend      the spread goes on in its direction (basis-momentum: Boons and Prado 2019): shortages take months to heal.
  reversal   the opposite over five days: forced flows are given back.
  value      the slope is far above its usual level for this month of the year -> -1.
  season     the sign of the average profit of the same calendar month in earlier years.
  scarce     the outright price rises over a quarter -> +1: scarcity shows first in the near month.
  roll       -1 in the days before and during the index funds' roll (5th to 9th working day), which sells near and buys far.
  fly        the same ideas for near - 2 middle + far.
  book       slope, trend, value and season in one netted book that trades little.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src.cme import alpha_lab as lab
from src.cme.data import DEV_END, STILL, _still, daily_rows, half_spread, read_raw
from src.cme.universe import CORE, Contract

CANDIDATES: dict[str, str] = {}

YEAR = 252
COMMODITIES = {"METALS", "ENERGY", "GRAINS", "MEATS"}
LEGS = ("PRICE", "CARRY", "FORWARD")
MOVED = 2.0             # ticks: an unchanged leg is old if the other one moved by more
TRUST = -0.30           # first autocorrelation of the last two years; below it the quotes are of unequal moments
SLACK = 0.25            # units of risk a position may be off before it is traded


# ------------------------------------------------------------------------------------------------ part 1: from rows to spreads
def month(contract: float) -> float:
    return np.floor(contract / 10000) * 12 + np.floor(contract % 10000 / 100)


def spread_market(x: pd.DataFrame, tick: float, legs: int = 2) -> pd.DataFrame:
    """x: one row a day with PRICE, CARRY, FORWARD and their _CONTRACT. -> a row per good quote: level (near - far, or the butterfly), chg = profit
    since the last good quote, slope and slope2 (points a year, positive = near is dearer), near = price of the near leg, roll = 1 if the
    contracts are changed at this close, lost = 1 if the old contracts had no good quote on the next day (its profit is left out)."""
    con = x[[f"{k}_CONTRACT" for k in LEGS]].to_numpy(float)
    px = x[list(LEGS)].to_numpy(float)
    still = np.column_stack([_still(x[k], x[f"{k}_CONTRACT"]) for k in LEGS])
    out, held, last = [], None, {}
    for t, day in enumerate(x.index):
        row: dict[float, tuple[float, int]] = {}
        for k in range(3):
            if np.isfinite(px[t, k]) and np.isfinite(con[t, k]) and con[t, k] not in row:
                row[con[t, k]] = (px[t, k], still[t, k])
        before = last
        last = {c: p for c, (p, _) in row.items()}

        def good(cs) -> bool:
            if any(c not in row or row[c][1] >= STILL for c in cs):
                return False
            moves = [abs(row[c][0] - before[c]) for c in cs if c in before]
            return not (moves and min(moves) == 0 and max(moves) > MOVED * tick * (1 + 1e-9))
        # The pair is the held contract and its neighbour (the first of CARRY, FORWARD that is there); a butterfly takes all three.
        base = [c for c in con[t] if c in row]
        mine = tuple(sorted(dict.fromkeys(base), key=month)[:3] if legs == 3 else sorted(list(dict.fromkeys(base))[:2], key=month))
        if len(mine) < legs or con[t, 0] not in mine or len({month(c) for c in mine}) < legs or not good(mine):
            continue
        m = [month(c) / 12 for c in mine]
        g = (m[1] - m[0]) / (m[2] - m[1]) if legs == 3 else 0.0
        w = (1.0, -(1.0 + g), g) if legs == 3 else (1.0, -1.0)
        p = [row[c][0] for c in mine]
        rec = {"date": day, "level": float(np.dot(w, p)), "chg": 0.0, "slope": (p[0] - p[1]) / (m[1] - m[0]), "near": p[0], "roll": 0.0, "lost": 0.0,
               "slope2": (p[1] - p[2]) / (m[2] - m[1]) if legs == 3 else np.nan}
        if held is not None:
            old, oldw, oldp = held
            if good(old):
                rec["chg"] = float(np.dot(oldw, [row[c][0] - q for c, q in zip(old, oldp)]))
            else:
                out[-1]["lost"] = 1.0
            out[-1]["roll"] = float(old != mine)
        held = (mine, w, p)
        out.append(rec)
    cols = ["date", "level", "chg", "slope", "slope2", "near", "roll", "lost"]
    return pd.DataFrame(out, columns=cols).set_index("date")


def _load(job: tuple[Contract, str, int]) -> tuple[pd.DataFrame, float]:
    c, end, legs = job
    m = read_raw(c)
    m = m[m.index < pd.Timestamp(end) + pd.Timedelta(days=1)]               # first of all: nothing later can influence anything
    return spread_market(daily_rows(m), c.tick, legs), half_spread(c)


def markets() -> list[Contract]:
    """Commodities, interest rates and the VIX future. In shares and currencies a calendar spread is only the interest rate."""
    from src.cme.cross_data import VX
    return [c for c in CORE if c.cls in COMMODITIES | {"RATES"}] + [VX]


def panel(end: str = DEV_END, legs: int = 2, workers: int = 4) -> dict:
    """All spreads (or butterflies) on one calendar: tables days x markets, and the terms of every market."""
    lab.guard(end)
    cs = markets()
    with ProcessPoolExecutor(workers) as ex:
        per = list(ex.map(_load, [(c, end, legs) for c in cs]))
    keep = [i for i, (d, _) in enumerate(per) if len(d) > YEAR]
    return assemble([per[i][0] for i in keep], [cs[i] for i in keep], [per[i][1] for i in keep])


def assemble(per: list[pd.DataFrame], cs: list[Contract], hs: list[float]) -> dict:
    days = pd.DatetimeIndex(sorted(set().union(*(d.index for d in per))))
    sym = [c.sym for c in cs]
    p = {k: pd.DataFrame({s: d[k] for s, d in zip(sym, per)}).reindex(days) for k in ("level", "chg", "slope", "slope2", "near", "roll", "lost")}
    p["ok"] = p["level"].notna()
    for k in ("level", "chg", "slope", "slope2", "near"):
        p[k] = lab._spoil(p[k], signs=k == "chg")                                             # junk after a date in a peek test
    p["cls"] = pd.Series([c.cls for c in cs], sym)
    p["mult"] = pd.Series([c.mult for c in cs], sym)
    p["side"] = pd.Series([h * c.mult + 2 * c.fee for h, c in zip(hs, cs)], sym)      # dollars per spread and side
    return p


# ------------------------------------------------------------------------------------------------ signals: known at the close of their row
def by_quote(d: pd.DataFrame, f) -> pd.DataFrame:
    """f on every market's own quotes, without the days it has none; kept for at most ten rows after a quote."""
    return pd.DataFrame({s: f(d[s].dropna()).reindex(d.index) for s in d}).ffill(limit=10)


def volatility(chg: pd.DataFrame) -> pd.DataFrame:
    """Of a day's profit, in points: the larger of the last quarter's and half the whole life's."""
    def one(x):
        q = x**2
        return np.sqrt(np.maximum(q.ewm(span=63, min_periods=60).mean(), 0.25 * q.expanding(60).mean())).replace(0.0, np.nan)
    return by_quote(chg, one)


def trusted(chg: pd.DataFrame, ok: pd.DataFrame) -> pd.DataFrame:
    def one(x):
        return x.rolling(2 * YEAR, min_periods=YEAR).corr(x.shift())
    return by_quote(chg.where(ok), one) > TRUST


def trend(z: pd.DataFrame, n: int) -> pd.DataFrame:
    return by_quote(z, lambda x: x.rolling(n, min_periods=n).sum() / n**0.5)


def against_season(slope: pd.DataFrame, years: int = 5) -> pd.DataFrame:
    """The slope minus its average in the same month of earlier years (at least three), in standard deviations of such differences."""
    def one(x):
        m = x.groupby([x.index.year, x.index.month]).mean().unstack()
        usual = m.shift().rolling(years, min_periods=3).mean().stack()
        key = pd.MultiIndex.from_arrays([x.index.year, x.index.month])
        d = x - usual.reindex(key).to_numpy()
        return d / d.expanding(YEAR).std()
    return by_quote(slope, one)


def same_month(z: pd.DataFrame, years: int = 5) -> pd.DataFrame:
    """t-value of the profits of the month that lies ten days ahead, from earlier years only."""
    ahead = z.index + pd.Timedelta(days=10)
    out = {}
    for s in z:
        x = z[s].dropna()
        g = x.groupby([x.index.year, x.index.month])
        total, n = g.sum().unstack(), g.count().unstack()
        full = pd.RangeIndex(z.index[0].year, ahead[-1].year + 1)
        total, n = (q.reindex(index=full, columns=range(1, 13)).fillna(0.0) for q in (total, n))
        before, count, lived = (q.cumsum().shift(fill_value=0.0) for q in (total, n, (n > 0).astype(float)))
        t = (before / np.sqrt(count.where(count > 0))).where(lived >= years)
        out[s] = t.stack().reindex(pd.MultiIndex.from_arrays([ahead.year, ahead.month])).to_numpy()
    return pd.DataFrame(out, index=z.index)


def working_day(days: pd.DatetimeIndex) -> np.ndarray:
    """Number of the weekday in its month, 1 = the first; the calendar alone, no list of future sessions."""
    first = days.to_period("M").to_timestamp()
    return np.busday_count(first.values.astype("datetime64[D]"), days.values.astype("datetime64[D]")) + 1


def left_in_month(days: pd.DatetimeIndex) -> np.ndarray:
    """Weekdays from this one, itself included, to the end of the month."""
    return np.busday_count(days.values.astype("datetime64[D]"), (days.to_period("M") + 1).to_timestamp().values.astype("datetime64[D]"))


def clip(d: pd.DataFrame) -> pd.DataFrame:
    return d.clip(-2.0, 2.0)


# ------------------------------------------------------------------------------------------------ the simulator for spreads
def simulate(want: pd.DataFrame, p: dict, lag: int = 1, cost: float = 1.0, slack: float = SLACK, vol: float = 0.10) -> pd.DataFrame:
    """want: units of risk per market after the close of each row (NaN = none), traded `lag` rows later at a good quote. The book is brought to
    10% volatility by what was known at the decision. -> net, gross, cost as shares of capital. The dials of lab.stressed() work."""
    lag, cost = lag + lab._stress["delay"], cost * lab._stress["cost"]
    days, mult = want.index, p["mult"].to_numpy()
    ok, chg = p["ok"].to_numpy(), p["chg"].fillna(0.0).to_numpy() * mult
    rolls = p["roll"].fillna(0.0).to_numpy()
    unit = 1.0 / (volatility(p["chg"]).to_numpy() * mult)                   # spreads per dollar of daily risk
    raw = np.nan_to_num(want.to_numpy(float) * unit)
    plain = pd.Series((pd.DataFrame(raw).shift(2).fillna(0.0).to_numpy() * chg).sum(1))        # the unscaled book, for its volatility only
    q = plain[plain.ne(0).cumsum() > 0] ** 2
    size = (vol / YEAR**0.5 / np.sqrt(np.maximum(q.ewm(span=63, min_periods=60).mean(), q.expanding(60).mean()))).reindex(range(len(days))).fillna(0.0).to_numpy()
    era = np.where(days < "1995", 3.0, np.where(days < "2005", 2.0, 1.0)) * cost
    side = p["side"].to_numpy()
    held = np.zeros(raw.shape[1])
    gross, paid = np.zeros(len(days)), np.zeros(len(days))
    for t in range(len(days)):
        gross[t] = held @ chg[t]
        paid[t] = (np.abs(held) * rolls[t] * 2 * side).sum() * era[t]
        s = t - lag
        if s < 0:
            continue
        target = raw[s] * size[s]
        room = slack * np.nan_to_num(unit[s]) * size[s]
        go = ok[t] & ((np.abs(target - held) > room) | ((target == 0) & (held != 0)))
        paid[t] += (np.abs(target - held)[go] * side[go]).sum() * era[t]
        held = np.where(go, target, held)
    return pd.DataFrame({"net": gross - paid, "gross": gross, "cost": paid}, index=days)


def futures_wants(p: dict, f: dict) -> dict[str, tuple[pd.DataFrame, dict, float]]:
    """The first list on futures: name -> (units, panel, slack)."""
    cls, trust = p["cls"], trusted(p["chg"], p["ok"])
    sig = volatility(p["chg"])
    z = (p["chg"] / sig.shift()).clip(-6, 6)
    com, rates, vix = (list(cls.index[cls.isin(g)]) for g in (COMMODITIES, {"RATES"}, {"VOL"}))
    slope = by_quote(p["slope"] / (sig * YEAR**0.5), lambda x: x.ewm(span=20).mean())
    year_scale = by_quote(slope.abs(), lambda x: x.expanding(60).mean())
    slope = slope / year_scale
    value, season = -against_season(p["slope"]), same_month(z)
    # The near leg's own move, from quote to quote and never across a change of contracts.
    near = pd.DataFrame({s: (lambda q: q["near"].diff().where(q["roll"].shift() == 0))(pd.DataFrame({"near": p["near"][s], "roll": p["roll"][s]}).dropna()) for s in p["near"]}).reindex(sig.index)
    nz = near / volatility(near).shift()
    out: dict[str, tuple[pd.DataFrame, dict, float]] = {}

    def add(name: str, want: pd.DataFrame, cols: list[str], q: dict = p, ok: pd.DataFrame = trust, slack: float = SLACK) -> None:
        out[name] = (clip(want).where(ok)[cols].reindex(columns=want.columns), q, slack)
    for group, cols in (("com", com), ("rates", rates), ("vix", vix)):
        add(f"{group}_slope", slope, cols)
        for n in (30, 60, 120):
            add(f"{group}_trend{n}", trend(z, n), cols)
        add(f"{group}_reversal5", -trend(z, 5), cols)
        add(f"{group}_value", value, cols)
    add("com_season", season, com)
    for n in (30, 60, 120):
        add(f"com_scarce{n}", trend(nz, n), com)
    wd, left = working_day(p["chg"].index), left_in_month(p["chg"].index)
    for n in (5, 10):
        inside = (wd <= 8) | (left <= n)                                    # decided a day ahead: sold n days before the month ends, back on day 9
        add(f"com_roll{n}", pd.DataFrame(np.where(inside, -1.0, 0.0)[:, None] * np.ones(p["chg"].shape), p["chg"].index, p["chg"].columns), com)
    parts = [clip(q).fillna(0.0) for q in (slope, trend(z, 60), value, season[com].reindex(columns=season.columns))]
    mix = by_quote(sum(parts) / 2, lambda x: x.ewm(span=10).mean())
    add("book", mix, com + rates + vix, slack=0.5)
    # Butterflies: near - 2 middle + far.
    fz = (f["chg"] / volatility(f["chg"]).shift()).clip(-6, 6)
    ftrust, every = trusted(f["chg"], f["ok"]), list(f["cls"].index)
    gap = (f["slope"] - f["slope2"]) / (volatility(f["chg"]) * YEAR**0.5)
    gap = by_quote(gap, lambda x: x.ewm(span=20).mean())
    add("fly_curve", gap / by_quote(gap.abs(), lambda x: x.expanding(60).mean()), every, f, ftrust)
    add("fly_trend60", trend(fz, 60), every, f, ftrust)
    for n in (10, 20, 40):
        add(f"fly_reversal{n}", -trend(fz, n), every, f, ftrust)
    # The roll yield of the spread itself, where three months are quoted.
    curve = (f["slope"] - f["slope2"]).reindex(index=sig.index, columns=sig.columns) / (sig * YEAR**0.5)
    curve = by_quote(curve, lambda x: x.ewm(span=20).mean())
    add("com_curve", curve / by_quote(curve.abs(), lambda x: x.expanding(60).mean()), com)
    return out


def futures_part(end: str = DEV_END) -> pd.DataFrame:
    p, f = panel(end), panel(end, 3)
    return pd.DataFrame({k: simulate(w, q, slack=s)["net"] for k, (w, q, s) in futures_wants(p, f).items()})


def audit(end: str = DEV_END) -> pd.DataFrame:
    """Per market: share of rows that are good quotes, share of nights whose profit was left out, day-to-day bounce of the spread, and how large its
    daily move is against one round trip."""
    p = panel(end)
    c = p["chg"]
    alive = p["ok"].cumsum() > 0
    return pd.DataFrame({"from": p["ok"].idxmax().dt.date, "quotes": p["ok"].sum(), "share": p["ok"].sum() / alive.sum(), "lost": p["lost"].sum(),
                         "bounce": pd.Series({s: c[s].dropna().autocorr() for s in c}), "move/cost": c.std() * p["mult"] / (2 * p["side"])})


# ------------------------------------------------------------------------------------------------ part 2: funds
# More per side than the lab charges, because these funds trade little: shares of the traded value.
# Known limit: lab.funds() does not see splits after `end`, so its one cent a share is too little for funds with later reverse splits (all of these but
# the Treasury funds may be concerned), and lab.shorter() therefore names the energy columns. The error flatters; every variant fails all the same.
EXTRA = {"VIXM": 0.0010, "USL": 0.0015, "UNL": 0.0025, "USCI": 0.0015, "GSG": 0.0005, "VIXY": 0.0005, "UNG": 0.0003}
GROSS = 6.0             # never more than this times the capital, long and short together


def closes(tickers, end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = {t: lab.yahoo(t, end) for t in tickers}
    c = pd.DataFrame({t: x["close"] for t, x in d.items()}).dropna()
    div = pd.DataFrame({t: x["dividend"] for t, x in d.items()}).reindex(c.index).fillna(0.0)
    return c, ((c + div) / c.shift() - 1).fillna(0.0)


def hedge(y: pd.Series, X: pd.DataFrame, n: int = YEAR) -> pd.DataFrame:
    """Trailing regression weights of y on X (no constant), known at the close of each row."""
    a = {(i, j): (X[i] * X[j]).rolling(n, min_periods=60).mean() for i in X for j in X}
    b = {i: (X[i] * y).rolling(n, min_periods=60).mean() for i in X}
    if len(X.columns) == 1:
        i = X.columns[0]
        return (b[i] / a[i, i]).to_frame(i)
    i, j = X.columns
    det = a[i, i] * a[j, j] - a[i, j] ** 2
    return pd.DataFrame({i: (b[i] * a[j, j] - b[j] * a[i, j]) / det, j: (b[j] * a[i, i] - b[i] * a[i, j]) / det})


def package(r: pd.DataFrame, long: str) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """One unit of `long` hedged with the other columns -> weights known at each close, the package's profit per day, its volatility."""
    others = [c for c in r if c != long]
    h = hedge(r[long], r[others])
    w = pd.concat([pd.Series(1.0, r.index, name=long), -h], axis=1)[list(r.columns)].where(h.notna().all(axis=1))
    pnl = (w.shift() * r).sum(axis=1, min_count=1).dropna()
    q = pnl**2
    vol = np.sqrt(np.maximum(q.ewm(span=63, min_periods=40).mean(), q.expanding(40).mean())).reindex(r.index)
    return w, pnl.reindex(r.index), vol


def trade(units: pd.Series, w: pd.DataFrame, vol: pd.Series, end: str, borrow: float, weekly: bool = True) -> pd.Series:
    """units (+1 = the package at 10% volatility a year) decided on Wednesdays, or every day when the position is a calendar rule."""
    table = w.mul((units / vol * 0.10 / YEAR**0.5).fillna(0.0), axis=0).fillna(0.0)
    table = table.mul((GROSS / table.abs().sum(axis=1).replace(0.0, np.nan)).clip(upper=1.0).fillna(1.0), axis=0)
    if weekly:
        table = table[table.index.weekday == 2]
    else:                                                                   # hold the size while the side stays the same
        table = table[units.fillna(0.0).ne(units.fillna(0.0).shift())]
    net = lab.funds(table, end, borrow=borrow)["net"]
    lag = 1 + lab._stress["delay"]
    turn = table.reindex(net.index).ffill().shift(lag).fillna(0.0).diff().abs().fillna(0.0)
    return net - (turn * pd.Series(EXTRA).reindex(turn.columns).fillna(0.0)).sum(axis=1) * lab._stress["cost"]


def _sum(x: pd.Series, n: int) -> pd.Series:
    """Profit of the last n days in standard deviations, at most +-2."""
    s = np.sqrt((x**2).ewm(span=63, min_periods=40).mean())
    return ((x / s.shift()).clip(-6, 6).rolling(n).sum() / n**0.5).clip(-2, 2)


def funds_part(end: str = DEV_END) -> pd.DataFrame:
    out: dict[str, pd.Series] = {}
    # VIX: short near, long middle is the package's PLUS side here (long = VIXM, hedged with VIXY).
    _, r = closes(["VIXM", "VIXY"], end)
    w, pnl, vol = package(r, "VIXM")
    g = pd.DataFrame({t: lab.yahoo(t, end)["close"] for t in ("^VIX", "^VIX3M", "^VIX6M")}).reindex(r.index).ffill(limit=3)
    calm = np.sign(g["^VIX3M"] - g["^VIX"])
    front, back = np.log(g["^VIX3M"] / g["^VIX"]) / 2, np.log(g["^VIX6M"] / g["^VIX3M"]) / 3
    bend = front - back
    vix = {"static": pd.Series(1.0, r.index), "slope": calm, "slope_or_out": calm.clip(lower=0), "bend": ((bend - bend.rolling(YEAR).mean()) / bend.rolling(YEAR).std()).clip(-2, 2),
           "trend30": _sum(pnl, 30), "trend60": _sum(pnl, 60), "trend120": _sum(pnl, 120), "reversal5": -_sum(pnl, 5)}
    for k, u in vix.items():
        out[f"f_vix_{k}"] = trade(u, w, vol, end, 0.03)
    # Oil and gas: the package is long near, short far. Each fund pair is half of the book.
    both: dict[str, list[pd.Series]] = {}
    for near, far in (("USO", "USL"), ("UNG", "UNL")):
        _, r = closes([near, far], end)
        w, pnl, vol = package(r, near)
        wd, left = working_day(r.index), left_in_month(r.index)
        u = {"static": pd.Series(-1.0, r.index), "trend30": _sum(pnl, 30), "trend60": _sum(pnl, 60), "trend120": _sum(pnl, 120), "reversal5": -_sum(pnl, 5),
             "scarce60": _sum(r[near], 60)} | {f"roll{n}": pd.Series(np.where((wd <= 8) | (left <= n), -1.0, 0.0), r.index) for n in (5, 10)}
        for k, x in u.items():
            both.setdefault(k, []).append(trade(x, w, vol, end, 0.03, weekly=not k.startswith("roll")))
    for k, x in both.items():
        out[f"f_energy_{k}"] = pd.concat(x, axis=1).fillna(0.0).mean(axis=1) * 2**0.5
    # An index that picks its months by scarcity against one that always holds the front.
    _, r = closes(["USCI", "GSG"], end)
    w, pnl, vol = package(r, "USCI")
    out["f_usci_static"] = trade(pd.Series(1.0, r.index), w, vol, end, 0.02)
    # Treasuries: the belly against both wings, and a steepener, hedged by trailing regression.
    _, r = closes(["SHY", "IEF", "TLT"], end)
    y = pd.DataFrame({t: lab.yahoo(t, end)["close"] for t in ("^FVX", "^TNX", "^TYX")}).reindex(r.index).ffill(limit=3)
    hump = 2 * y["^TNX"] - y["^FVX"] - y["^TYX"]
    w, pnl, vol = package(r, "IEF")
    fly = {"yield": ((hump - hump.rolling(YEAR).mean()) / hump.rolling(YEAR).std()).clip(-2, 2), "trend60": _sum(pnl, 60)} | {f"reversal{n}": -_sum(pnl, n) for n in (10, 20, 40)}
    for k, u in fly.items():
        out[f"f_fly_{k}"] = trade(u, w, vol, end, 0.01)
    w, pnl, vol = package(r[["IEF", "TLT"]], "IEF")
    for k, u in {"trend60": _sum(pnl, 60), "reversal20": -_sum(pnl, 20)}.items():
        out[f"f_steep_{k}"] = trade(u, w, vol, end, 0.01)
    return pd.DataFrame(out).fillna(0.0)


def run(end: str = DEV_END) -> pd.DataFrame:
    lab.guard(end)
    a, b = futures_part(end), funds_part(end)
    return a.join(b, how="outer").fillna(0.0)


def main(argv: list[str]) -> int:
    if argv == ["audit"]:
        print(audit().round(2).to_string())
        return 0
    if argv == ["funds"]:
        r = funds_part()
        lab.FOLDER.mkdir(parents=True, exist_ok=True)
        r.to_csv(lab.FOLDER / "curves_funds.csv")
        print((r.mean() / r.std() * YEAR**0.5).round(2).sort_values(ascending=False).to_string())
        return 0
    if argv:
        print(__doc__)
        return 2
    lab.finish("curves", run(), CANDIDATES)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
