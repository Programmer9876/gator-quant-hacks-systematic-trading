"""
vix.py -- volatility futures: the curve of the VIX, its European brother V2X, funds of VIX futures, and VIX futures as insurance.

    python -m src.cme.alpha.vix            # all variants up to 2018 -> results/cme/alpha/vix.csv, and the verdict
    python -m src.cme.alpha.vix attack     # double cost, one more day of delay, both halves, without the best year, crash days, junk future
    python -m src.cme.alpha.vix insurance  # what the rules do for a holder of stocks, of sold puts and of the classic mix

DATA. Three neighbouring contract months a day: near (30 to 60 days to expiry), mid (60 to 90) and far (90 to 120). The very first month is
not in the files. VIX from 2007 (the file of the small contract has the same prices and all three months), V2X from 2013. Hourly from late 2012.
TIME. Day t = the last row of the afternoon; a rule decides with it and trades one full session later, so the quarter of an hour between the
close of stocks and that of the VIX, and the earlier end of trading in Europe, cannot be used.
COST. Half a spread and the fee per contract and side, every monthly roll one half-spread and two fees per leg, twice as much before 2011.

FIRST LIST (written before any result was seen; expected sign: every rule as it stands earns money, except those marked "control")
 roll_*     Simon, Campasano 2014: short the mid future while it loses more than 0.10 a day by waiting, long while it gains more than 0.10, out at 0.05;
            hedged with the S&P future. half / double = thresholds; slow = five-day average; size = in proportion to the slope; units = slope per risk
 prem_*     Cheng 2019: future minus the VIX that an autoregression expects at expiry. prop = in proportion, short = only short, out when negative
 real       VIX minus the volatility of the last month; roll_prem = roll and premium must agree
 roll_vvix, roll_skew    Park 2015: insurance is dear when VVIX (SKEW) is high: larger short positions then
 roll_9d    no short position while the nine-day VIX is above the VIX; vix3m = switch on VIX against its three-month brother
 cal_*      near against mid, mid against far, equal exposure to the level: short the steep end in contango, the other way when inverted; always = control
 fly        near - 2 mid + far has strayed from its 60-day average: it comes back
 spike      after a rise of more than two deviations in a day: short, hedged, for five days
 late       the funds must buy after a rise and sell after a fall in the last hour: fade the move of the last three hours, next morning to next close
 v2x_*      the same switch, size and calendar in Europe, hedged with Euro Stoxx 50; us = by the American curve; both = the two markets together
 us_eu_*    V2X against VIX: rich = the price ratio has strayed from its yearly average; carry = short the one with the steeper curve
 fund_*     VIXY short against SPY, VIXY against VIXM, SVXY against SPY, all while VIX < VIX3M; decay = short UVXY and SVXY at once
 ins_*      long the mid future: always (control), only while waiting is cheap, only while the curve is inverted, only while the VIX is low

SECOND LIST (written after the results of the first; the premium of Cheng was its best rule with trades in all years, t 2.4. Is that real or luck?)
 p_*        prem_prop with one thing changed: ten = the autoregression sees ten years instead of all; level = of the VIX itself, not its logarithm;
            h_half, h_double = expiry half or twice as far; slow = five-day average; cap1, cap4 = largest position 1 or 4 instead of 2 usual ones;
            sign = only the side; pct = premium in per cent of the future; near, far = traded in the other months; bare = without the stock hedge
 p_har      the forecast comes from the VIX and the volatility of the last day, week and month (Corsi 2009; Bekaert, Hoerova 2014) instead of the VIX alone
 p_eu       the American signal traded in Europe;  p_vixy, p_vixm = in the funds, hedged with SPY: other prices, other source
 p_roll     mean of prem_prop and roll_size
 pct_*      the switch with thresholds that fit neighbouring months: in at a slope of 5% a month, out at 2.5%; half and double
 rel        the slope against its own average so far instead of against zero
 ins_prem   insurance that is only bought when it is cheap: long, unhedged, while the premium is negative; ins_prem_big = while it is below its usual size

AFTER THE AUDIT: p_near_limit = p_near, but never more than what loses 10% of the capital on a day on which the VIX future doubles and stocks fall by 5%. Without
the limit the rule was short up to two thirds of the capital in calm years, and the files hold no price for the evening of 5 February 2018, when the
future did double. It is the only variant that may go into the book: a rebuild with separate code confirmed the 30 to 60-day contract, not the later one.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from src.cme import alpha_lab as lab
from src.cme.data import DEV_END, clean_market, daily_rows, load_panel, read_raw
from src.cme.universe import Contract

VIX = Contract("VX", "VIX", "CFE", "VOL", 1000, 0.05, 2.50, "VIX future", since="2007-01-01")
SMALL = Contract("VXM", "VIX_mini", "CFE", "VOL", 100, 0.05, 0.25, "small VIX future", since="2007-01-01")    # same prices; its file has no rows from 2018-10-24 on
V2X = Contract("FVS", "V2X", "EUREX", "VOL", 100, 0.05, 2.0, "VSTOXX future", since="2013-01-01")
SX5E = Contract("FESX", "EUROSTX", "EUREX", "EQUITY", 10, 1.0, 2.0, "Euro Stoxx 50 future", since="2012-01-01")
HALF = {"VX": 0.025, "FVS": 0.026, "FESX": 0.5}                    # half a spread in points
LEGS, YEAR = ("near", "mid", "far"), lab.YEAR
CANDIDATES: dict[str, str] = {
    "p_near_limit": "VIX future 30 to 60 days from expiry against the VIX that an autoregression (all days since 1990) expects at its expiry: short in proportion when it is dearer, "
                    "long when it is cheaper, at most twice the usual size, hedged with the S&P future, and never more than what loses 10% of the capital on a day like 5 February 2018"}


# ------------------------------------------------------------------------------------------------ data
def era(days: pd.DatetimeIndex) -> np.ndarray:
    """Costs count twice before 2011, when volatility futures were often quoted two ticks wide (the simulator of the main panel charges once)."""
    return np.where(days.year < 2011, 2.0, 1.0)


def rows(c: Contract, end: str) -> pd.DataFrame:
    """One row a day. Neighbours that the file of the large VIX future lacks come from the same moment in the file of the small one. A neighbour that
    leaps alone (three times as far as the mid contract and two points more) is a bad quote, as on 2014-07-04."""
    def read(k):
        m = read_raw(k)
        m = m[m.index < pd.Timestamp(end) + pd.Timedelta(days=1)]
        # daily_rows drops the 23:00 row while such rows have lately looked like yesterday's. From 2018-10-31 the file has nothing else, and these rows
        # are the closes of their own day (checked against VIXY): a day without any row before 23:00 takes it.
        x, day = daily_rows(m), m.index.normalize()
        alone = m[(m.index.hour == 23) & ~day.isin(day[m.index.hour < 23]) & (day.dayofweek < 5)]
        alone = alone.set_axis(alone.index.normalize())
        return pd.concat([x, alone[~alone.index.isin(x.index)]]).sort_index()
    x = read(c)
    if c is VIX:
        y = read(SMALL).reindex(x.index)
        same = (y["PRICE_CONTRACT"] == x["PRICE_CONTRACT"]) & (y["PRICE"] == x["PRICE"])
        for k in ("CARRY", "FORWARD"):
            gap = x[k].isna() & same
            x[k], x[k + "_CONTRACT"] = x[k].where(~gap, y[k]), x[k + "_CONTRACT"].where(~gap, y[k + "_CONTRACT"])
    for k in ("CARRY", "FORWARD"):
        steady = (x[k + "_CONTRACT"] == x[k + "_CONTRACT"].shift()) & (x["PRICE_CONTRACT"] == x["PRICE_CONTRACT"].shift())
        x[k] = x[k].where(~(steady & (x[k].diff().abs() > 3 * x["PRICE"].diff().abs() + 2)))
    return x


def curve(x: pd.DataFrame, days: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    """price, chg, roll and contract of the three legs on the given days. chg = today's minus yesterday's price of the SAME contract, whichever column
    shows it today; without a quote of it the move is booked on the day of its next quote."""
    x = x[x.index.isin(days)]
    names = {"near": "CARRY", "mid": "PRICE", "far": "FORWARD"}
    px = lab._spoil(pd.DataFrame({k: x[v] for k, v in names.items()}))
    con = pd.DataFrame({k: x[v + "_CONTRACT"] for k, v in names.items()}).where(px.notna())
    out = {k: pd.DataFrame(np.nan if k in ("price", "contract") else 0.0, index=days, columns=LEGS) for k in ("price", "chg", "roll", "contract")}
    held, last = dict.fromkeys(LEGS, np.nan), dict.fromkeys(LEGS, np.nan)
    for d, p, c in zip(x.index, px.to_numpy(float), con.to_numpy(float)):
        quote = {a: b for a, b in zip(c, p) if a == a}
        for leg, a, b in zip(LEGS, c, p):
            if held[leg] in quote:
                out["chg"].at[d, leg] = quote[held[leg]] - last[leg]
                last[leg] = quote[held[leg]]
            if a == a:
                if a != held[leg]:
                    out["roll"].at[d, leg] = float(held[leg] == held[leg])
                    held[leg], last[leg] = a, b
                out["price"].at[d, leg], out["contract"].at[d, leg] = b, a
    return out


def load(end: str) -> dict:
    """Everything the rules look at, on the days of the main panel: tables of the legs (price, chg, roll, side = cost of one side) and gauges."""
    lab.guard(end)
    q = lab.prices(end)
    p = load_panel(lab._stem(end))
    days = q["chg"].loc["2007-01-01":].index
    legs: dict[str, pd.DataFrame] = {}

    def leg(name, price, chg, roll, ok, side, fee):
        legs[name] = pd.DataFrame({"price": price, "chg": chg, "roll": roll, "ok": ok, "side": side, "fee": fee})
    for c, tag in ((VIX, "vx"), (V2X, "eu")):
        t = curve(rows(c, end), days)
        for k in LEGS:
            leg(f"{tag}_{k}", t["price"][k].ffill(limit=5), t["chg"][k], t["roll"][k], t["price"][k].notna(), HALF[c.sym], c.fee / c.mult)
            legs[f"{tag}_{k}"]["contract"] = t["contract"][k].ffill(limit=5)
    j = p["sym"].index("ES")
    leg("es", *(q[k]["ES"].loc[days] for k in ("price", "chg", "roll", "ok")), p["hs"][j], p["fee"][j] / p["mult"][j])
    x = clean_market(SX5E, end)
    x = lab._spoil(x[["price", "chg"]]).join(x["roll"])
    x = x[x.index.isin(days)].reindex(days)
    leg("sx", x["price"].ffill(), x["chg"].fillna(0.0), x["roll"].fillna(0.0), x["price"].notna(), HALF["FESX"], SX5E.fee / SX5E.mult)
    g = {k: lab.yahoo(t, end)["close"] for k, t in (("vix", "^VIX"), ("vix3m", "^VIX3M"), ("vix9d", "^VIX9D"), ("vvix", "^VVIX"), ("skew", "^SKEW"))}
    return {"end": end, "days": days, "legs": legs, "vix_all": g["vix"], "spx_all": lab.yahoo("^GSPC", end)["close"], **{k: v.reindex(days).ffill(limit=5) for k, v in g.items()}}


# ------------------------------------------------------------------------------------------------ the back-test
def crash(x: np.ndarray, px: np.ndarray, jump: float = 1.0, fall: float = 0.05) -> np.ndarray:
    """What a day like 5 February 2018, or a worse one, would take from the positions x (first column: volatility future, second: stock future) as a share
    of the capital: the volatility future doubles and stocks fall by 5%."""
    v = x * px
    return -v[:, 0] * jump + np.maximum(0.0, v[:, 1] * fall if x.shape[1] > 1 else 0.0)


def trade(want: dict[str, pd.Series], w: dict, zone: float = 0.10, limit: float | None = None) -> pd.Series:
    """Daily net return at 10% volatility. want = contracts (times their multiplier) of every leg, decided at the close of the day, any common scale.
    Traded `1 + delay` closes later if there is a quote. The scale is known at the decision: the larger of the last quarter's volatility and
    that of the whole life. A change smaller than `zone` of the usual position is not traded. limit = the largest loss allowed on a day as in crash()."""
    lag, dear = 1 + lab._stress["delay"], lab._stress["cost"]
    days, names = w["days"], list(want)
    get = lambda k: np.column_stack([w["legs"][n][k].to_numpy(float) for n in names])      # noqa: E731
    chg, roll, ok, side, fee = (get(k) for k in ("chg", "roll", "ok", "side", "fee"))
    x = np.column_stack([want[n].reindex(days).fillna(0.0).to_numpy(float) for n in names])
    raw = pd.Series((pd.DataFrame(x).shift(lag + 1).fillna(0.0).to_numpy() * chg).sum(1), index=days)
    began = np.flatnonzero(raw.to_numpy() != 0)
    if not len(began):
        return raw
    q = raw.iloc[began[0]:] ** 2
    var = np.maximum(q.ewm(span=63, min_periods=40).mean(), q.expanding(min_periods=40).mean())
    scale = (0.10 / YEAR**0.5 / var**0.5).reindex(days).fillna(0.0).to_numpy()
    x = x * scale[:, None]
    if limit is not None:
        bad = crash(x, np.nan_to_num(get("price")))
        x = x * np.where(bad > limit, limit / np.where(bad > 0, bad, 1.0), 1.0)[:, None]
    usual = pd.DataFrame(np.abs(x)).replace(0.0, np.nan).ewm(span=126, ignore_na=True).mean().ffill().fillna(0.0).to_numpy()
    rate = era(days) * dear
    held, out = np.zeros(len(names)), np.zeros(len(days))
    for t in range(len(days)):
        paid = (np.abs(held) * roll[t] * (side[t] + 2 * fee[t])).sum()
        gain = (held * chg[t]).sum()
        if t >= lag:
            to = x[t - lag]
            go = (ok[t] == 1) & ((np.abs(to - held) > zone * usual[t - lag]) | ((to == 0) & (held != 0)))
            paid += (np.abs(to - held) * go * (side[t] + fee[t])).sum()
            held = np.where(go, to, held)
        out[t] = gain - paid * rate[t]
    return pd.Series(out, index=days)


def risk(leg: pd.DataFrame) -> pd.Series:
    """Points a day the leg usually moves: volatility in per cent of the last quarter (at least half of its lifelong one) times today's price."""
    r = (leg["chg"] / leg["price"].shift()) ** 2
    r = r.where(leg["ok"].astype(bool))
    v = np.maximum(r.ewm(span=63, min_periods=20).mean(), 0.25 * r.expanding(min_periods=20).mean())
    return v**0.5 * leg["price"]


def beta(a: pd.DataFrame, b: pd.DataFrame, halflife: int = 60) -> pd.Series:
    """Points leg a moves for one point of leg b (no constant), from past days."""
    kw = dict(halflife=halflife, min_periods=40)
    return (a["chg"] * b["chg"]).ewm(**kw).mean() / (b["chg"] ** 2).ewm(**kw).mean()


def outright(s: pd.Series, w: dict, leg: str = "vx_mid", hedge: str | None = "es") -> dict[str, pd.Series]:
    """s units of risk in one future, and the stock future that takes out its usual co-movement."""
    n = s / risk(w["legs"][leg])
    return {leg: n} | ({hedge: -n * beta(w["legs"][leg], w["legs"][hedge])} if hedge else {})


def calendar(s: pd.Series, w: dict, a: str, b: str) -> dict[str, pd.Series]:
    """s units of leg a against as much of leg b as moves alike."""
    n = s / risk(w["legs"][a])
    return {a: n, b: -n * beta(w["legs"][a], w["legs"][b])}


# ------------------------------------------------------------------------------------------------ signals, known at the close of their day
def waiting(w: dict, tag: str = "vx", a: str = "near", b: str = "mid") -> pd.Series:
    """What a long position in leg b gains per day if the curve stays as it is, in points."""
    return (w["legs"][f"{tag}_{a}"]["price"] - w["legs"][f"{tag}_{b}"]["price"]) / 21


def slope(w: dict, tag: str = "vx", a: str = "near", b: str = "mid") -> pd.Series:
    return w["legs"][f"{tag}_{a}"]["price"] / w["legs"][f"{tag}_{b}"]["price"] - 1


def switch(r: pd.Series, enter: float = 0.10, leave: float = 0.05) -> pd.Series:
    y, pos = np.full(len(r), np.nan), 0.0
    for t, v in enumerate(r.to_numpy()):
        if v != v:
            pos = 0.0
            continue
        if pos * v < leave:
            pos = 0.0
        if abs(v) > enter:
            pos = float(np.sign(v))
        y[t] = pos
    return pd.Series(y, index=r.index)


def by_size(x: pd.Series, cap: float = 2.0) -> pd.Series:
    """A signal in units of its own usual size so far."""
    return (x / x.abs().expanding(min_periods=60).mean()).clip(-cap, cap)


def rank(x: pd.Series, n: int = 250) -> pd.Series:
    return x.rolling(n, min_periods=120).rank(pct=True)


def zscore(x: pd.Series, n: int) -> pd.Series:
    return (x - x.rolling(n, min_periods=n // 2).mean()) / x.rolling(n, min_periods=n // 2).std()


def to_expiry(c: pd.Series) -> pd.Series:
    """Weekdays from each day to the third Wednesday of the month of its contract (yyyymm00): a rule of the calendar."""
    good = c.notna()
    first = pd.to_datetime((c[good] // 100).astype(int).astype(str) + "01", format="%Y%m%d")
    third = first + pd.to_timedelta((2 - first.dt.dayofweek) % 7 + 14, unit="D")
    n = np.busday_count(c.index[good].values.astype("datetime64[D]"), third.values.astype("datetime64[D]"))
    return pd.Series(n, index=c.index[good]).clip(lower=0).reindex(c.index)


def expected_vix(w: dict, leg: str = "vx_mid", years: int | None = None, logs: bool = True, stretch: float = 1.0) -> pd.Series:
    """The VIX that an autoregression (of its logarithm, on all days since 1990 up to today) expects at the expiry of the contract."""
    x = np.log(w["vix_all"]) if logs else w["vix_all"]
    y, z = x, x.shift()
    past = lambda q: (q.rolling(years * YEAR, min_periods=750) if years else q.expanding(min_periods=750)).mean()      # noqa: E731
    mz, my = past(z), past(y.where(z.notna()))
    phi = (past(y * z) - my * mz) / (past(z**2) - mz**2)
    phi, mean = phi.clip(0.5, 0.9999), (my - phi * mz) / (1 - phi)
    noise = past((y - my - phi * (z - mz)) ** 2)
    h = to_expiry(w["legs"][leg]["contract"]) * stretch
    phi, mean, x, noise = (k.reindex(h.index).ffill(limit=5) for k in (phi, mean, x, noise))
    f = phi**h
    e = mean + f * (x - mean)
    return np.exp(e + noise * (1 - f**2) / (1 - phi**2) / 2) if logs else e


def expected_har(w: dict, ahead: int = 50) -> pd.Series:
    """The same from the VIX and the realised volatility of the last day, week and month: a regression of the logarithm of the VIX `ahead` sessions later
    on what was known, fitted once a month on all pairs that are complete by then (stocks: the index since 1990)."""
    v = np.log(w["vix_all"])
    r2 = w["spx_all"].pct_change().reindex(v.index) ** 2
    X = pd.DataFrame({"c": 1.0, "v": v, **{f"r{n}": np.log(100 * (r2.rolling(n).mean() * YEAR) ** 0.5 + 1) for n in (1, 5, 21)}})
    y = v.shift(-ahead).to_numpy()
    good, A = X.notna().all(axis=1).to_numpy(), X.to_numpy(float)
    out, fit = np.full(len(v), np.nan), None
    month = v.index.month
    for t in range(1000, len(v)):
        if fit is None or month[t] != month[t - 1]:
            k = np.flatnonzero(good[:t - ahead + 1])                  # pairs whose later value is known at the close of day t
            b = np.linalg.lstsq(A[k], y[k], rcond=None)[0]
            fit = b, (y[k] - A[k] @ b).var()
        out[t] = np.exp(A[t] @ fit[0] + fit[1] / 2)
    return pd.Series(out, index=v.index).reindex(w["days"]).ffill(limit=5)


def hold(x: pd.Series, n: int) -> pd.Series:
    """1 on the days of the signal and the n - 1 after it."""
    return x.astype(float).rolling(n, min_periods=1).max()


# ------------------------------------------------------------------------------------------------ rules that need more than daily closes
def late(w: dict) -> pd.Series:
    """Fade the move of the last three hours (in units of a day's risk): in at the first row from 14:00 London time of the next day, out at its last row."""
    m = read_raw(VIX)
    m = m[(m.index < pd.Timestamp(w["end"]) + pd.Timedelta(days=1)) & (m.index.hour <= 22) & (m.index >= "2012-10-01")]
    day = m.index.normalize()
    if lab._junk_after is not None:
        m = m.assign(PRICE=np.where(day > lab._junk_after, m["PRICE"] * np.exp(np.random.default_rng(3).normal(0, 0.1, len(m))), m["PRICE"]))
    pick = lambda q, how: getattr(q.groupby(q.index.normalize()), how)()[["PRICE", "PRICE_CONTRACT"]]      # noqa: E731
    before, last = pick(m[m.index.hour <= 18], "last"), pick(m[m.index.hour >= 20], "last")
    enter = pick(m[(m.index.hour >= 14) & (m.index.hour <= 16)], "first")
    same = lambda a, b: (a["PRICE"] - b["PRICE"].reindex(a.index)).where(a["PRICE_CONTRACT"] == b["PRICE_CONTRACT"].reindex(a.index))      # noqa: E731
    s = risk(w["legs"]["vx_mid"])
    n = (-(same(last, before).reindex(w["days"]) / s).clip(-2, 2) / s).shift(1 + lab._stress["delay"])
    move = same(last, enter).reindex(w["days"])
    n = n.where(move.notna())
    net = n * move - 2 * n.abs() * (HALF["VX"] + VIX.fee / VIX.mult) * lab._stress["cost"]
    return lab.target_volatility(net.fillna(0.0).loc["2012-11-01":])


def fund(weights: dict[str, pd.Series], w: dict, borrow: float = 0.03) -> pd.Series:
    """Weights in funds, renewed on the first day of a month and whenever the signal changes; shares of volatility funds cost 3% a year to borrow."""
    x = pd.DataFrame(weights).dropna()
    new = (np.sign(x) != np.sign(x.shift())).any(axis=1) | (x.index.month != pd.Series(x.index.month, index=x.index).shift())
    r = lab.funds(x[new], w["end"], borrow=borrow)["net"]
    return lab.target_volatility(r.loc[r.ne(0).idxmax():])


def fund_rules(w: dict) -> dict[str, pd.Series]:
    f = {t: lab.yahoo(t, w["end"]) for t in ("VIXY", "VIXM", "SVXY", "SPY")}
    r = pd.DataFrame({t: d["close"].pct_change() for t, d in f.items()}).loc["2011-01-04":]

    def b(a, c):
        kw = dict(halflife=60, min_periods=40)
        return (r[a] * r[c]).ewm(**kw).mean() / (r[c] ** 2).ewm(**kw).mean()
    calm = (w["vix"] < w["vix3m"]).astype(float).reindex(r.index)
    k = 0.2
    one = pd.Series(1.0, index=r.index[r["SVXY"].notna()])
    return {"fund_vixy_spy": fund({"VIXY": -k * calm, "SPY": k * calm * b("VIXY", "SPY")}, w),
            "fund_vixy_vixm": fund({"VIXY": -k * calm, "VIXM": k * calm * b("VIXY", "VIXM")}, w),
            "fund_svxy_spy": fund({"SVXY": k * calm, "SPY": -k * calm * b("SVXY", "SPY")}, w),
            "fund_decay": fund({"UVXY": -k / 2 * one, "SVXY": -k * one}, w, borrow=0.05)}


# ------------------------------------------------------------------------------------------------ all variants
def positions(w: dict) -> dict[str, dict[str, pd.Series]]:
    L = w["legs"]
    r, sl, eu, sle = waiting(w), slope(w), waiting(w, "eu"), slope(w, "eu")
    sw, swe, one = switch(r), switch(eu), pd.Series(1.0, index=w["days"])
    es = (L["es"]["chg"] / L["es"]["price"].shift()) ** 2
    realised = 100 * (es.rolling(21).mean() * YEAR) ** 0.5
    prem = L["vx_mid"]["price"] - expected_vix(w)
    fly = L["vx_near"]["price"] - 2 * L["vx_mid"]["price"] + L["vx_far"]["price"]
    more = lambda s, g: s.where(s > 0, s * (0.5 + rank(g)))      # noqa: E731
    up = L["vx_mid"]["chg"] / risk(L["vx_mid"]).shift() > 2
    pair = lambda s: {"eu_mid": s / risk(L["eu_mid"]), "vx_mid": -s / risk(L["vx_mid"])}      # noqa: E731
    v = {
        "roll": outright(sw, w), "roll_half": outright(switch(r, 0.05, 0.025), w), "roll_double": outright(switch(r, 0.20, 0.10), w),
        "roll_slow": outright(switch(r.rolling(5, min_periods=3).mean()), w), "roll_size": outright(by_size(sl), w),
        "roll_units": outright(by_size(r / risk(L["vx_mid"])), w),
        "prem_prop": outright(-by_size(prem), w), "prem_short": outright(-(prem > 0).astype(float).where(prem.notna()), w),
        "real": outright(-by_size(w["vix"] - realised).clip(lower=0), w), "roll_prem": outright(sw.where(np.sign(sw) == -np.sign(prem), 0.0), w),
        "roll_vvix": outright(more(sw, w["vvix"]), w), "roll_skew": outright(more(sw, w["skew"]), w),
        "roll_9d": outright(sw.where(~((sw < 0) & (w["vix9d"] > w["vix"])), 0.0).where(w["vix9d"].notna()), w),
        "vix3m": outright(np.sign(w["vix"] - w["vix3m"]), w),
        "cal_near_mid": calendar(switch(r), w, "vx_near", "vx_mid"), "cal_mid_far": calendar(switch(waiting(w, "vx", "mid", "far")), w, "vx_mid", "vx_far"),
        "cal_always": calendar(-one, w, "vx_near", "vx_mid"),
        "fly": (lambda n: {"vx_near": n, "vx_mid": -2 * n, "vx_far": n})(-zscore(fly, 60).clip(-2, 2) / risk(L["vx_mid"])),
        "spike": outright(-hold(up, 5), w),
        "v2x_roll": outright(swe, w, "eu_mid", "sx"), "v2x_size": outright(by_size(sle), w, "eu_mid", "sx"),
        "v2x_cal": calendar(swe, w, "eu_near", "eu_mid"), "v2x_us": outright(sw.where(sle.notna()), w, "eu_mid", "sx"),
        "us_eu_rich": pair(-zscore(np.log(L["eu_mid"]["price"] / L["vx_mid"]["price"]), 250).clip(-2, 2)),
        "us_eu_carry": pair(by_size(sle - sl)),
        "ins_always": outright(one, w, hedge=None), "ins_cheap": outright((r > -0.05).astype(float), w, hedge=None),
        "ins_inverted": outright((r > 0).astype(float), w, hedge=None), "ins_low": outright((rank(w["vix"]) < 0.2).astype(float), w, hedge=None),
    }
    v["both"] = {**{k: x.where(sle.notna(), 0.0) for k, x in v["v2x_roll"].items()}, **v["roll"]}
    return v


def second(w: dict) -> dict[str, dict[str, pd.Series]]:
    L, sl, one = w["legs"], slope(w), pd.Series(1.0, index=w["days"])
    rich = lambda leg="vx_mid", **k: L[leg]["price"] - expected_vix(w, leg, **k)      # noqa: E731
    prem = rich()
    eu = L["eu_mid"]["price"].notna()
    return {
        "p_ten": outright(-by_size(rich(years=10)), w), "p_level": outright(-by_size(rich(logs=False)), w),
        "p_h_half": outright(-by_size(rich(stretch=0.5)), w), "p_h_double": outright(-by_size(rich(stretch=2.0)), w),
        "p_slow": outright(-by_size(prem.rolling(5, min_periods=3).mean()), w), "p_cap1": outright(-by_size(prem, 1.0), w), "p_cap4": outright(-by_size(prem, 4.0), w),
        "p_sign": outright(-np.sign(prem), w), "p_pct": outright(-by_size(prem / L["vx_mid"]["price"]), w),
        "p_near": outright(-by_size(rich("vx_near")), w, "vx_near"), "p_far": outright(-by_size(rich("vx_far")), w, "vx_far"),
        "p_bare": outright(-by_size(prem), w, hedge=None), "p_har": outright(-by_size(L["vx_mid"]["price"] - expected_har(w)), w),
        "p_eu": outright(-by_size(prem).where(eu), w, "eu_mid", "sx"), "p_roll": outright((by_size(sl) - by_size(prem)) / 2, w),
        "pct_switch": outright(switch(sl, 0.05, 0.025), w), "pct_half": outright(switch(sl, 0.025, 0.0125), w), "pct_double": outright(switch(sl, 0.10, 0.05), w),
        "rel": outright(by_size(sl - sl.expanding(min_periods=60).mean()), w),
        "ins_prem": outright(one.where(prem < 0, 0.0), w, hedge=None),
        "ins_prem_big": outright(one.where(prem < -prem.abs().expanding(min_periods=60).mean(), 0.0), w, hedge=None),
    }


def premium_funds(w: dict) -> dict[str, pd.Series]:
    s = -by_size(w["legs"]["vx_mid"]["price"] - expected_vix(w))
    out = {}
    for t in ("VIXY", "VIXM"):
        a, b = (lab.yahoo(k, w["end"])["close"].pct_change() for k in (t, "SPY"))
        a, b = a, b.reindex(a.index)
        kw = dict(halflife=60, min_periods=40)
        n = 0.1 * s.reindex(a.index)
        x = pd.DataFrame({t: n, "SPY": -n * (a * b).ewm(**kw).mean() / (b**2).ewm(**kw).mean()}).dropna()
        x = x[x.index.dayofweek == 2]                                  # once a week, on Wednesday
        r = lab.funds(x, w["end"], borrow=0.03)["net"]
        out[f"p_{t.lower()}"] = lab.target_volatility(r.loc[r.ne(0).idxmax():])
    return out


def run(end: str = DEV_END) -> pd.DataFrame:
    lab.guard(end)
    w = load(end)
    out = {k: trade(x, w) for k, x in (positions(w) | second(w)).items()}
    out["p_near_limit"] = trade(second(w)["p_near"], w, limit=0.10)
    out |= {"late": late(w)} | fund_rules(w) | premium_funds(w)
    return pd.DataFrame(out).reindex(w["days"]).fillna(0.0)


def _hard(job: tuple[float, int]) -> pd.DataFrame:
    with lab.stressed(*job):
        return run()


def attack(names: list[str]) -> pd.DataFrame:
    """The variants under harder conditions. alpha_t columns: t-value of alpha as in judge(). best = the year, week and day with the largest profit taken out."""
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(1.0, 0), (2.0, 0), (3.0, 0), (1.0, 1), (1.0, 2), (1.0, 5), (2.0, 1)]
    with ProcessPoolExecutor(3) as ex:
        res = dict(zip(jobs, ex.map(_hard, jobs)))
    base, sharpe = lab.known(), lambda r: r.mean() / r.std() * YEAR**0.5

    def t(r):
        X = base.reindex(r.index).fillna(0.0)
        b, se, _ = lab.regression(r.to_numpy(), X.to_numpy())
        return b[0] / se[0]
    out = {}
    for n in names:
        live = lambda r: r.loc[r.ne(0).idxmax():]      # noqa: E731
        r = live(res[jobs[0]][n])
        o = {f"sharpe_cost{c:g}_delay{d}": sharpe(live(res[c, d][n])) for c, d in jobs} | {f"t_cost{c:g}_delay{d}": t(live(res[c, d][n])) for c, d in jobs}
        year = r.groupby(r.index.year).sum()
        o |= {"best_year": year.idxmax(), "t_no_best_year": t(r[r.index.year != year.idxmax()]), "sharpe_no_best_year": sharpe(r[r.index.year != year.idxmax()])}
        for k, m in (("5", 5), ("10", 10)):
            q = r.drop(r.nlargest(m).index)
            o |= {f"sharpe_no_best{k}days": sharpe(q), f"t_no_best{k}days": t(q)}
        feb = (r.index >= "2018-02-02") & (r.index <= "2018-02-09")
        o |= {"t_no_feb2018": t(r[~feb]), "feb2018": r[feb].sum(), "worst_day": r.min(), "worst_date": r.idxmin().date(), "best_day": r.max(), "best_date": r.idxmax().date(), "years_up": (year > 0).mean()}
        out[n] = o | {str(y): v for y, v in year.items()}
    return pd.DataFrame(out)


def insurance(names: list[str], end: str = DEV_END) -> pd.DataFrame:
    """Sharpe ratio, worst drawdown and worst month of a book alone and with 30% of its risk in the rule; both at the same volatility."""
    r, k = run(end), lab.known(end)
    books = {"stocks": k["stocks"], "put_selling": k["put_selling"], "classic mix": k[["bonds", "trend", "carry"]].sum(axis=1), "stocks+mix": k[["stocks", "bonds", "trend", "carry"]].sum(axis=1)}
    out = []
    for b, x in books.items():
        for n in ["nothing", *names]:
            y = x / x.std() if n == "nothing" else (x / x.std() * 0.7 + r[n].reindex(x.index) / r[n].std() * 0.3)
            y = y.loc["2007-06-01":]
            y = y / y.std() * 0.10 / YEAR**0.5
            eq = y.cumsum()
            out.append({"book": b, "with": n, "sharpe": y.mean() / y.std() * YEAR**0.5, "drawdown": (eq.cummax().clip(lower=0) - eq).max(), "worst_month": y.groupby(y.index.to_period("M")).sum().min(),
                        "2008-09..11": y.loc["2008-09":"2008-11"].sum(), "2018-02": y.loc["2018-02"].sum()})
    return pd.DataFrame(out).set_index(["book", "with"])


FAMILY = ["prem_prop", "p_near", "p_har", "p_slow", "p_ten", "p_level", "p_sign", "p_vixy", "roll"]


def main(argv: list[str]) -> int:
    if argv[:1] == ["attack"]:
        print(attack(argv[1:] or FAMILY).map(lambda x: round(x, 3) if isinstance(x, float) else x).to_string())
        return 0
    if argv[:1] == ["insurance"]:
        print(insurance(argv[1:] or ["ins_always", "ins_cheap", "ins_inverted", "ins_prem", "prem_prop", "p_near"]).round(3).to_string())
        return 0
    if argv:
        print(__doc__)
        return 2
    lab.finish("vix", run(), CANDIDATES)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
