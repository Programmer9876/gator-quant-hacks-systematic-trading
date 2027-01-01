"""
option_income.py -- better ways to be paid for options on SPY, QQQ and IWM: when, which strike, how long, how large.

    python -m src.cme.alpha.option_income index     # part 1 only: needs nothing but Yahoo's daily prices
    python -m src.cme.alpha.option_income           # both parts -> results/cme/alpha/option_income.csv (part 2 needs the option chains)

PART 1, THE INDEX (columns ix_...). The Cboe PutWrite index sells an at-the-money put on the S&P 500 every third Friday, at prices that were
really paid, since 1996. Most of its risk is simply the stock market. Strike and expiry are known, so the delta of its put can be worked out
every evening, and the shares can be sold against it: what is left is the pure price of the insurance. That gives twelve years more than the
chains, and the bear markets of 2000 to 2002. Shares: S&P 500 with dividends. The delta comes from the VIX as the volatility of every strike
(an approximation; an error leaves some stock risk in the result, which the yardstick takes out).
  Costs: 0.10% of the value insured whenever options are traded outside the index's own monthly sale, 0.02% for shares.
PART 2, THE CHAINS (columns spy_, qqq_, iwm_, all_...). Real bid and ask by the simulator, one day later.
  A choice that is made once a month is made at the close of the monthly expiry, and traded at the next close.

FORECAST OF VOLATILITY (`forecast`): the next 21 days from the daily, weekly, monthly and quarterly volatility so far (Corsi 2009), least squares on all
days whose 21 days were over. edge = volatility index (part 1) or the fund's own implied volatility (part 2) minus this forecast.

THE FIRST LIST (written before any result was seen; the expected sign is always a profit beyond stocks and put selling)
  ix_hedged       put index, delta hedged every day: the yardstick of part 1.
  ix_edge0 _edge2 _edge4     only in months that begin with an edge of more than 0, 2, 4 points. Premium is worth taking if it is dear.
  ix_calm         only in months that begin with the VIX below the 3-month VIX (from 2006).
  ix_after        only in months that begin with the VIX at least 15% below its highest close of 21 days: fear is paid best when it recedes.
  ix_trend        only in months that begin above the 200-day average.
  ix_size         size = 20 / VIX, at most 2: the same risk every month.    ix_edgesize   size = edge / 4, from 0 to 2.
  ix_early _late  only the first, only the last two weeks of the option's life (little against much gamma).
  ix_stop         out on any day when the VIX is above the 3-month VIX, back in when it is not.
  roll_hold       at-the-money straddle, 30 days, four parts, hedged in a band, held to expiry: the yardstick of part 2.
  roll_15         the same, closed with 15 days left.          roll_45      45 days, closed with 21 left.
  tp_25 tp_50     closed at a gain of a quarter, half of the premium.      tp_put  30-delta put, not hedged, closed at half.
  wings           roll_hold with bought options 8% away: the crash is insured.
  edge_0 edge_2   roll_hold, new parts only with an edge above 0, 2 points.  after  only when the VIX has come down 15% from its 21-day high.
  weekend         at-the-money straddle with a week to live, sold on Friday, bought back on Monday, hedged (Muravyev, Ni 2020; Terstegge 2024).
  week_month      weekly straddle sold, monthly one bought, hedged: gamma against vega.
  cc_spread       fund + call spread sold (30 delta, 4% wide): the far upside stays ours.
  cc_ratio        fund + one call at the money bought, two of 25 delta sold: more of a usual rise, less of a big one.
  cc_rally        fund + 30-delta call only after a rise of more than 3% in 21 days.
  ev_put ev_puth  each month the put (10, 20, 30, 50 delta) with the best expected profit at the bid per unit of its worst 5%, from the forecast
                  and the shape of all past 21-day moves, without any view on direction; none if no profit is expected. h = hedged.
  ev_call         the same with calls on a fund that we hold.
  tail            30-delta put, sized each month so that a fall of 20% costs 10% of the capital.
  dear_cheap      (all_ only) each month the hedged straddle of the fund with the largest edge sold, that with the smallest edge bought.
  Each on SPY, QQQ, IWM and as all_ = a third of the money in each fund (counted as variants of their own).

THE SECOND LIST (written after the results of ix_ on the first list, before its own; index only)
  ix2_weekly      as ix_hedged, but the shares are adjusted on Fridays only: indexes tend to turn back within days, and every trade costs.
  ix2_loss _gain  only in months after a month in which the seller lost (gained): insurers who lost money charge more (Garleanu and others 2009).
  ix2_tail        ix_hedged + the VIX calls of the Cboe tail hedge index (VXTH minus S&P): is the insurer cheaper to insure elsewhere? From 2006.
  ix2_qyld        the listed Nasdaq covered-call fund, its beta (126 days) to QQQ sold: the same premium in a product that exists. From 2014.
  ix2_mix         the average of ix_edge0, ix_after, ix_trend and ix_size: no choice among them.

RESULT. Part 1 (1996 to 2018, 18 variants and 15 neighbours of ix_after): no candidate. t against stand_in(); the lab's full list of what is known gives nearly the same.
  The hedged index alone has a Sharpe of 0.73 (t 2.1), and no signal makes it reliably better. ix_after (0.77, t 2.8) and ix2_mix (0.77, t 2.6) look best, but
  one more day of delay leaves t 0.3 and 1.4, double cost 0.6 and -1.3, and the neighbours of ix_after ran from t 0.1 to 3.0 without order (not repeated). Asking for a
  larger edge did not help; trading within the month (early, late, stop) lost its costs; VIX calls as insurance ate the premium.
  By the letter of the book's rules both pass: t above 2.5, halves 1.19 / 0.39 and 1.17 / 0.42, Sharpe 0.35 and 0.22 at double cost, 0.42 and 0.65 a day later. They stay out because they
  are the hedged put seller once more (ix2_mix goes with ix_hedged by 0.96; beyond it t is 1.7 and 1.2), because both lost money from 2014 to 2018 (Sharpe -0.3 and -0.1), because without
  their ten best days t is 1.5 and 1.0, and because ix_after hangs on its setting.
  Part 2 (77 variants, real quotes of 2008 to 2018, QQQ from 2011; run for the first time after the repair of simulator and chains): nothing passes. Best is spy_after:
  Sharpe 0.68 (halves 0.74 and 0.61), t 2.2 beyond what is known, p_luck 0.43, 0.49 at double cost, 0.74 a day later. all_after has t 1.8, iwm_roll_hold 1.8, every covered
  call at most 1.4. Other terms (45 and 15 days), wings and weekends earned nothing or lost, gamma against vega lost heavily (Sharpe -1.6 to -2.4). CANDIDATES is empty.
  The look-ahead test sees the positions now: nothing found at the ends 2008-10-17, 2011-08-19, 2015-08-20, 2018-02-02; shorter data change nothing.
"""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.special import ndtr

from src.cme import alpha_lab as lab
from src.cme.data import DEV_END

SYMS = ("SPY", "QQQ", "IWM")
OPTION_COST, SHARE_COST = 0.0010, 0.0002          # part 1: per unit of value traded
SOON = 5                                          # a monthly choice may be carried out within so many days
DELTAS = (10, 20, 30, 50)
CANDIDATES: dict[str, str] = {}


# ------------------------------------------------------------------------------------------------ what is known on an evening
def forecast(d: pd.DataFrame, ahead: int = 21, least: int = 750) -> pd.Series:
    """Volatility of the next `ahead` days (per cent a year), known at the close. Refitted every 21 days on targets that were over."""
    r2 = (np.log((d["close"] + d.get("dividend", 0.0)) / d["close"].shift())) ** 2
    span = np.log(d["high"].clip(lower=d["close"]) / d["low"].clip(upper=d["close"])) ** 2 / (4 * np.log(2))
    vol = lambda v, n: np.sqrt(v.rolling(n).mean() * lab.YEAR) * 100                       # noqa: E731
    X = pd.DataFrame({"one": 1.0, "d": vol(span, 1), "w": vol((r2 + span) / 2, 5), "m": vol(r2, 21), "q": vol(r2, 63)}, index=d.index)
    y = vol(r2, ahead).shift(-ahead).to_numpy()
    x, out = X.to_numpy(), np.full(len(d), np.nan)
    ok = np.isfinite(x).all(1)
    for t in range(least, len(d), 21):
        old = np.flatnonzero(ok[: t - ahead + 1] & np.isfinite(y[: t - ahead + 1]))       # the target of day s is known at s + ahead <= t
        if len(old) < least // 2:
            continue
        b = np.linalg.lstsq(x[old], y[old], rcond=None)[0]
        out[t:t + 21] = x[t:t + 21] @ b
    return pd.Series(out, d.index).clip(lower=3.0)


def expiries(days: pd.DatetimeIndex) -> np.ndarray:
    """Row of the last trading day of every monthly option (third Friday, or the day before a holiday) that lies within the days."""
    first = pd.date_range(days[0].replace(day=1), days[-1], freq="MS")
    third = first + pd.to_timedelta((4 - first.day_of_week) % 7 + 14, unit="D")
    third = third[(third >= days[0]) & (third <= days[-1])]
    return days.searchsorted(third, side="right") - 1


# ------------------------------------------------------------------------------------------------ part 1: the index
def put_index(end: str = DEV_END) -> pd.Series:
    """Closes of the PutWrite index. Yahoo's 1563.71 of 2015-08-21 (+4.1% on a day when the S&P lost 3.2%, then -8.9%) cannot be true for somebody who
    has sold puts; with one digit changed, 1463.71, both days fit (-2.6%, -2.7%). An inference, not a published correction. option_data.daily leaves the day
    out, but it is a day on which the index sold its next put: without it part 1 would take the strike from the evening before, 3% too high for a month."""
    p = lab.yahoo("^PUT", end)["close"].copy()
    day = pd.Timestamp("2015-08-21")
    if len(p) and p.index[0] < day < p.index[-1] and (day not in p.index or abs(p[day] - 1563.71) < 0.01):
        p[day] = 1463.71
    return p.sort_index()


def index_part(end: str = DEV_END) -> pd.DataFrame:
    """Daily net return above bills of every ix_ variant, one unit of insured value, not yet scaled."""
    lab.guard(end)
    put, spx, tr = put_index(end), lab.yahoo("^GSPC", end), lab.yahoo("^SP500TR", end)["close"]
    days = put.index.intersection(spx.index).intersection(tr.index)
    put, tr, S = put[days], tr[days], spx["close"][days]
    vix = lab.yahoo("^VIX", end)["close"].reindex(days).ffill()
    far = lab.yahoo("^VIX3M", end)["close"].reindex(days).ffill()
    gap = pd.Series(np.r_[0, np.diff(days).astype("timedelta64[D]").astype(int)], days)
    bill = lab.yahoo("^IRX", end)["close"].reindex(days, method="ffill") / 100
    earn = bill.shift().fillna(0) * gap / 360
    ex_put, ex_tr = put.pct_change().fillna(0) - earn, tr.pct_change().fillna(0) - earn

    at = expiries(days)
    cyc = np.searchsorted(at, np.arange(len(days)), side="right") - 1                      # number of the sale that is alive at the close
    n = np.arange(len(days))
    K = pd.Series(np.nan, days)
    K.iloc[at] = np.floor((spx["open"][days] + S).iloc[at] / 2 / 5) * 5                      # sold during the day, just below the index
    K = K.ffill()
    until = _next_expiry(days)
    left = (until - days).days.to_numpy() / 365.0
    sd = np.maximum(vix.to_numpy() / 100 * np.sqrt(np.maximum(left, 0.5 / 365)), 1e-4)
    d1 = (np.log(S / K) + bill * left) / sd + sd / 2
    delta = pd.Series(ndtr(-d1), days) * (S / K)                                         # shares short per unit of collateral, positive = the put behaves like that much stock
    delta[cyc < 0] = 0.0

    lag = 1 + lab._stress["delay"]
    cost = lab._stress["cost"]

    def held(size: pd.Series, monthly: bool) -> pd.Series:
        """size: wanted at every close; monthly: only the close `lag` days before a sale counts, and it lasts to the next one."""
        size = size.fillna(0.0)
        if monthly:
            z = pd.Series(np.nan, days)
            z.iloc[at] = size.shift(lag).iloc[at]                                          # known the evening(s) before the sale
            return z.ffill().fillna(0.0)
        return size.shift(lag).fillna(0.0)

    def account(own: pd.Series, monthly: bool, delta: pd.Series = delta) -> pd.Series:
        """own: size in place at the close; the shares follow the delta of the same close (as in the simulator), one day later in a delay test."""
        h = own * delta.shift(lag - 1).fillna(0.0)
        lab._note(pd.DataFrame({"own": own, "shares": h}))                                   # for the peek test
        gross = own.shift().fillna(0) * ex_put - h.shift().fillna(0) * ex_tr
        fee = SHARE_COST * h.diff().abs().fillna(0)
        if not monthly:
            swap = own.diff().abs().fillna(0)
            swap.iloc[at] = 0.0                                                            # the index's own sale: its prices hold that cost
            fee = fee + OPTION_COST * swap
        return gross - cost * fee - (cost - 1) * _sale_cost(own, at, days)

    f = forecast(spx.assign(dividend=0.0)).reindex(days)
    edge = vix - f
    known = pd.Series(1.0, days)
    first_half = pd.Series((until - days).days > 14, days).astype(float)
    calm = (vix < far).where(far.notna())
    trend = S > spx["close"].rolling(200).mean().reindex(days)
    after = vix < 0.85 * vix.rolling(21).max()
    out = {"hedged": account(held(known, True), True)}
    for k in (0, 2, 4):
        out[f"edge{k}"] = account(held((edge > k).astype(float), True), True)
    out["calm"] = account(held(calm.astype(float), True), True)
    out["after"] = account(held(after.astype(float), True), True)
    out["trend"] = account(held(trend.astype(float), True), True)
    out["size"] = account(held((20 / vix).clip(upper=2), True), True)
    out["edgesize"] = account(held((edge / 4).clip(0, 2), True), True)
    out["early"] = account(first_half.where(n >= at[0], 0.0), False)                         # the calendar is known: no delay needed
    out["late"] = account((1 - first_half).where(n >= at[0], 0.0), False)
    out["stop"] = account(held(calm.astype(float), False), False)
    first = pd.DataFrame(out).add_prefix("ix_")

    # ---- the second list
    friday = pd.Series(n, days).where((days.day_of_week == 4) | np.isin(n, at)).ffill().fillna(0).astype(int).to_numpy()
    full = held(known, True)
    second = {"weekly": account(full, True, pd.Series(delta.to_numpy()[friday], days))}
    eq = first["ix_hedged"].cumsum()
    lost = pd.Series(np.nan, days)
    lost.iloc[at[1:]] = np.diff(eq.iloc[np.maximum(at - lag, 0)])                          # from the evening before a sale to the evening before the next (earlier evenings in a delay test)
    lost = lost.ffill()
    second["loss"], second["gain"] = (account((lost < 0).astype(float), True), account((lost >= 0).astype(float), True))
    vxth = lab.yahoo("^VXTH", end)["close"].reindex(days)
    calls = (vxth / vxth.shift() - tr / tr.shift()).fillna(0.0)
    fee = pd.Series(0.0, days)
    fee.iloc[at] = 0.0005 * cost                                                           # about 1% of the capital in VIX calls, 5% half spread
    begun = vxth.notna().cumsum() > 0
    second["tail"] = (first["ix_hedged"] + calls - fee).where(begun, 0.0)
    second["mix"] = first[["ix_edge0", "ix_after", "ix_trend", "ix_size"]].mean(axis=1)
    return first.join(pd.DataFrame(second).add_prefix("ix2_"))


def covered_fund(end: str = DEV_END) -> pd.Series:
    """QYLD held, its beta to QQQ sold, both adjusted on Fridays."""
    lab.guard(end)
    a, b = (lab.yahoo(t, end) for t in ("QYLD", "QQQ"))
    r = pd.DataFrame({k: (d["close"] + d["dividend"]) / d["close"].shift() - 1 for k, d in (("a", a), ("b", b))}).dropna()
    beta = r["a"].rolling(126).cov(r["b"]) / r["b"].rolling(126).var()
    w = pd.DataFrame({"QYLD": 1.0, "QQQ": -beta})[beta.notna() & (r.index.day_of_week == 4)]
    return lab.funds(w, end)["net"].rename("ix2_qyld")


def _next_expiry(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """For every day the date of the next third Friday after it (on the third Friday itself: that of the next month)."""
    def third(month: pd.Series) -> pd.Series:
        return month + pd.to_timedelta((4 - month.dt.day_of_week) % 7 + 14, unit="D")
    d = pd.Series(days)
    m = d.dt.to_period("M").dt.to_timestamp()
    a, b = third(m), third((d.dt.to_period("M") + 1).dt.to_timestamp())
    return pd.DatetimeIndex(a.where(a > d, b))


def _sale_cost(own: pd.Series, at: np.ndarray, days: pd.DatetimeIndex) -> pd.Series:
    """The half spread that the index already pays at its monthly sale; charged again when costs are doubled."""
    z = pd.Series(0.0, days)
    z.iloc[at] = OPTION_COST * own.iloc[at]
    return z


# ------------------------------------------------------------------------------------------------ part 2: the chains
_BASE = "legs=-1P:atm,-1C:atm hedge=0.1"
PLAIN = {
    "roll_hold": f"{_BASE} dte=30 ladder=4", "roll_15": f"{_BASE} dte=30 exit=15 ladder=4", "roll_45": f"{_BASE} dte=45 exit=21 ladder=4",
    "tp_25": f"{_BASE} dte=30 ladder=4 tp=25", "tp_50": f"{_BASE} dte=30 ladder=4 tp=50", "tp_put": "legs=-1P:d30 dte=30 ladder=4 tp=50",
    "wings": "legs=-1P:atm,+1P:-8,-1C:atm,+1C:+8 hedge=0.1 dte=30 ladder=4",
    "edge_0": f"{_BASE} dte=30 ladder=4 if=edge>0", "edge_2": f"{_BASE} dte=30 ladder=4 if=edge>2", "after": f"{_BASE} dte=30 ladder=4 if=after>0",
    "weekend": "legs=-1P:atm,-1C:atm dte=7 exit=4 hedge=daily if=wd>4.5", "week_month": "legs=-1P:atm@7,-1C:atm@7,+1P:atm@30,+1C:atm@30 dte=7 hedge=daily",
    "cc_spread": "stock=1 legs=-1C:d30,+1C:+4 dte=30 monthly", "cc_ratio": "stock=1 legs=+1C:atm,-2C:d25 dte=30 monthly",
    "cc_rally": "stock=1 legs=-1C:d30 dte=30 monthly if=ret21>3",
}
MONTHLY = {f"put{d}": f"legs=-1P:d{d} dte=30 monthly if=pick_p>{d - 1}&pick_p<{d + 1}" for d in DELTAS} \
    | {f"puth{d}": f"legs=-1P:d{d} dte=30 monthly hedge=daily if=pick_p>{d - 1}&pick_p<{d + 1}" for d in DELTAS} \
    | {f"call{d}": f"stock=1 legs=-1C:d{d} dte=30 monthly if=pick_c>{d - 1}&pick_c<{d + 1}" for d in DELTAS} \
    | {"tail_unit": "legs=-1P:d30 dte=30 monthly if=turn>0", "short": "legs=-1P:atm,-1C:atm dte=30 monthly hedge=daily if=turn>0",
       "long": "legs=+1P:atm,+1C:atm dte=30 monthly hedge=daily if=turn>0", "hold": "stock=1"}


def monthly(x: pd.Series, at: np.ndarray) -> pd.Series:
    """The values of the expiry days, kept for SOON days, missing on all others: a choice of the month cannot change under way."""
    z = pd.Series(np.nan, x.index)
    for a in at:
        z.iloc[a:a + SOON] = x.iloc[a]
    return z


def choose(q: pd.DataFrame, F: float, D: float, years: float, vol: float, moves: np.ndarray, put: bool) -> tuple[int, float]:
    """The delta (10, 20, 30, 50) whose sale at the bid has the best expected profit per unit of its worst 5% -> delta (0 = none), that ratio.
    q: strike, bid, ask of one side; moves: past moves in units of their forecast volatility; vol: forecast, 0.20 = 20% a year."""
    end = np.exp(moves * vol * np.sqrt(years))
    end = F * end / end.mean()                                                             # no view on the direction
    K, mid = q["strike"].to_numpy(), ((q["bid"] + q["ask"]) / 2).to_numpy()
    if not len(K):
        return 0, 0.0
    lo, hi = np.full(len(K), 1e-4), np.full(len(K), 5.0)                                     # implied volatility x sqrt(years) by halving
    sign = -1.0 if put else 1.0
    price = lambda s: D * sign * (F * ndtr(sign * (np.log(F / K) / s + s / 2)) - K * ndtr(sign * (np.log(F / K) / s - s / 2)))    # noqa: E731
    for _ in range(40):
        m = (lo + hi) / 2
        low = price(m) < mid
        lo, hi = np.where(low, m, lo), np.where(low, hi, m)
    delta = ndtr(sign * (np.log(F / K) / hi + hi / 2)) * 100
    best, score = 0, 0.0
    for want in DELTAS:
        j = int(np.argmin(np.abs(delta - want) + 1e9 * (q["bid"].to_numpy() <= 0)))
        if abs(delta[j] - want) > min(want, 100 - want) / 2 or q["bid"].iloc[j] <= 0:
            continue
        gain = q["bid"].iloc[j] - 0.0065 - D * np.maximum(sign * (end - K[j]), 0)
        worst = -np.sort(gain)[: max(1, len(gain) // 20)].mean()
        if gain.mean() > 0 and gain.mean() / max(worst, 1e-9) > score:
            best, score = want, gain.mean() / max(worst, 1e-9)
    return best, score


def signals(sym: str, end: str) -> pd.DataFrame:
    """Everything our rules ask for beyond the simulator's own signals, known at the close of the day."""
    c = lab.chain(sym, end)
    days = c["days"].index
    d = lab.yahoo(sym, end)
    f = forecast(d)
    level = lab.yahoo("^VIX" if sym != "QQQ" else "^VXN", end)["close"].reindex(d.index).ffill()
    at = expiries(days)
    r = np.log((d["close"] + d["dividend"]) / d["close"].shift())
    z = (r.rolling(21).sum() / (f.shift(21) / 100 * np.sqrt(21 / lab.YEAR))).dropna()          # moves of 21 days in units of their forecast
    ff = f.reindex(days).ffill()
    close, rate = c["days"]["close"].to_numpy(), c["days"]["rate"].to_numpy()
    turn = {}
    for t in at:
        turn[t] = _choices(c, t, days, close[t], rate[t], ff.iloc[t] / 100, z.loc[:days[t]].to_numpy())
    pick = pd.DataFrame(turn, index=["pick_p", "pick_c", "iv", "tail"]).T.reindex(range(len(days))).set_axis(days)
    x = pd.DataFrame({k: monthly(pick[k], at) for k in pick})
    x["turn"] = monthly(pd.Series(1.0, days), at)
    x["miv"] = x.pop("iv") - monthly(ff, at)                                               # the edge at the choice of the month
    x["edge"] = (_own_iv(c) - ff)
    x["after"] = (level < 0.85 * level.rolling(21).max()).astype(float).reindex(days)
    return x


def _day(c: dict, t: int) -> dict[str, np.ndarray]:
    s = slice(int(c["first"][t]), int(c["first"][t + 1]))
    q = {k: c[k][s] for k in ("expiry", "strike", "put", "bid", "ask")}
    return q | {"strike": q["strike"] / 1000, "bid": q["bid"] / 10000, "ask": q["ask"] / 10000}


def _only(q: dict[str, np.ndarray], keep: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[keep] for k, v in q.items()}


def _pairs(q: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strikes of one expiry with a call and a put, and the middle of both quotes."""
    mid, c, p = (q["bid"] + q["ask"]) / 2, q["put"] == 0, q["put"] == 1
    K, i, j = np.intersect1d(q["strike"][c], q["strike"][p], return_indices=True)
    return K, mid[c][i], mid[p][j]


def _forward(q: dict[str, np.ndarray], D: float, S: float) -> float:
    """From call minus put at the six strikes where both cost nearly the same."""
    K, call, put = _pairs(q)
    if not len(K):
        return S / D
    near = np.argsort(np.abs(call - put), kind="stable")[:6]
    F = float(np.median((call - put)[near] / D + K[near]))
    return F if abs(F / (S / D) - 1) < 0.03 else S / D


def _choices(c: dict, t: int, days: pd.DatetimeIndex, S: float, rate: float, vol: float, moves: np.ndarray) -> list[float]:
    """At the monthly expiry t: best put, best call, implied volatility at the money, loss of a sold 30-delta put after a fall of 20%."""
    q = _day(c, t)
    want = _next_expiry(days[[t]])[0]
    kinds = np.unique(q["expiry"])
    kinds = kinds[np.abs((pd.to_datetime(kinds.astype(str)) - want).days) <= 2]
    if not len(kinds) or not np.isfinite(vol) or len(moves) < 500:
        return [np.nan] * 4
    q = _only(q, q["expiry"] == kinds[0])
    years = (want - days[t]).days / 365.0
    D = float(np.exp(-rate * years))
    F = _forward(q, D, S)
    p, k = (pd.DataFrame(_only(q, q["put"] == i)) for i in (1, 0))
    a = (choose(p, F, D, years, vol, moves, True)[0], choose(k, F, D, years, vol, moves, False)[0])
    iv = _atm(q, F, D, years)
    # A 30-delta put is about 0.52 standard deviations below the forward price; after a fall of 20% it is worth at least what it pays.
    K = F * np.exp(-0.52 * (iv / 100) * np.sqrt(years))
    return [*a, iv, max(K - 0.8 * S, 0.01 * S) / S]


def _atm(q: dict[str, np.ndarray], F: float, D: float, years: float) -> float:
    """Implied volatility (per cent a year) from the straddle at the strike nearest to the forward price, by halving."""
    K, call, put = _pairs(q)
    if not len(K):
        return np.nan
    i = int(np.abs(K - F).argmin())
    s, k = float(call[i] + put[i]) / D / F, float(K[i]) / F
    lo, hi = 1e-4, 5.0
    for _ in range(40):
        m = (lo + hi) / 2
        a = -np.log(k) / m + m / 2
        lo, hi = (m, hi) if 2 * ndtr(a) - 1 - k * (2 * ndtr(a - m) - 1) < s else (lo, m)
    return 100 * hi / np.sqrt(years)


def _own_iv(c: dict) -> pd.Series:
    """The fund's implied volatility for 30 days, every day: the expiry nearest to 30 days (at least 15)."""
    days, rate, close = c["days"].index, c["days"]["rate"].to_numpy(), c["days"]["close"].to_numpy()
    out, today = np.full(len(days), np.nan), days.to_numpy().astype("datetime64[D]")
    for t in range(len(days)):
        q = _day(c, t)
        if not len(q["bid"]):
            continue
        kinds = np.unique(q["expiry"])
        left = (np.array([f"{k // 10000}-{k // 100 % 100:02d}-{k % 100:02d}" for k in kinds.tolist()], "datetime64[D]") - today[t]).astype(int)
        if not (left >= 15).any():
            continue
        j = int(np.argmin(np.where(left >= 15, np.abs(left - 30), 10**6)))
        e = _only(q, (q["expiry"] == kinds[j]) & (np.abs(q["strike"] / close[t] - 1) < 0.06))
        years = left[j] / 365.0
        D = float(np.exp(-rate[t] * years))
        out[t] = _atm(e, _forward(e, D, close[t]), D, years)
    return pd.Series(out, days).ffill()


def fund_part(sym: str, end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The variants of one fund, not yet scaled, and the raw accounts and signals that the mixes of all funds need."""
    x = signals(sym, end)
    specs = " ; ".join(f"{k}: {v}" for k, v in (PLAIN | MONTHLY).items())
    r = lab.options(specs, sym, end, extra=x)
    out = r[list(PLAIN)].copy()
    out["ev_put"] = sum(r[f"put{d}"] for d in DELTAS)
    out["ev_puth"] = sum(r[f"puth{d}"] for d in DELTAS)
    out["ev_call"] = r["hold"] + sum(r[f"call{d}"] - r["hold"] for d in DELTAS)
    out["tail"] = r["tail_unit"] * spread((0.10 / x["tail"]).clip(upper=2.0)).reindex(r.index)
    return out, r[["short", "long"]].join(x[["miv"]])


def spread(choice: pd.Series) -> pd.Series:
    """The size chosen on expiry days, put on the returns that it earns: traded `lag` closes later, earning from the day after."""
    lag = 1 + lab._stress["delay"]
    lab._note(choice.to_frame("size"))                                                     # for the peek test
    return choice.ffill().shift(1 + lag).fillna(0.0)


def chain_part(end: str) -> pd.DataFrame:
    with ThreadPoolExecutor(3) as ex:
        parts = dict(zip(SYMS, ex.map(lambda s: fund_part(s, end), SYMS)))
    out = [d.add_prefix(f"{s.lower()}_") for s, (d, _) in parts.items()]
    names = parts["SPY"][0].columns
    joint = {f"all_{n}": pd.concat([parts[s][0][n] for s in SYMS], axis=1).mean(axis=1) for n in names}
    raw = {s: p[1] for s, p in parts.items()}
    edge = pd.DataFrame({s: raw[s]["miv"] for s in SYMS})
    top, low = _extreme(edge, True), _extreme(edge, False)
    joint["all_dear_cheap"] = sum(raw[s]["short"].reindex(edge.index).fillna(0) * spread(top[s]) + raw[s]["long"].reindex(edge.index).fillna(0) * spread(low[s]) for s in SYMS)
    return pd.concat([*out, pd.DataFrame(joint)], axis=1)


def _extreme(edge: pd.DataFrame, high: bool) -> pd.DataFrame:
    """1 for the fund with the largest (smallest) edge on days when a choice is made and at least two funds have one; missing otherwise."""
    rank = edge.rank(axis=1, ascending=not high, method="first")
    return rank.eq(1).astype(float).where(edge.notna().sum(axis=1) >= 2)


# ------------------------------------------------------------------------------------------------ the table
def scaled(d: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({k: lab.target_volatility(d[k].fillna(0.0)[d[k].fillna(0).ne(0).cumsum() > 0]) for k in d}).sort_index().fillna(0.0)


def run(end: str = DEV_END) -> pd.DataFrame:
    lab.guard(end)
    return scaled(pd.concat([index_part(end), covered_fund(end), chain_part(end)], axis=1).sort_index())


def run_index(end: str = DEV_END) -> pd.DataFrame:
    """Part 1 alone: works without the option chains."""
    lab.guard(end)
    return scaled(pd.concat([index_part(end), covered_fund(end)], axis=1).sort_index())


def stand_in(end: str = DEV_END) -> pd.DataFrame:
    """A substitute for lab.known() on a computer without the futures: stocks, bonds (IEF, from 2002), a trend mix of eight funds (sign of the last
    12 months) and put selling. There is no carry in it, so a verdict against it is only provisional."""
    lab.guard(end)
    bill = lab.yahoo("^IRX", end)["close"] / 100 / lab.YEAR
    ex = lambda t: (lambda d: ((d["close"] + d["dividend"]) / d["close"].shift() - 1 - bill.reindex(d.index, method="ffill")).dropna())(lab.yahoo(t, end))    # noqa: E731
    stock, p = ex("^SP500TR"), put_index(end)
    put = (p / p.shift() - 1 - bill.reindex(p.index, method="ffill")).dropna()
    trend = {}
    for t in ("SPY", "QQQ", "IWM", "EFA", "EEM", "IEF", "TLT", "GLD"):
        r = ex(t)
        trend[t] = lab.target_volatility(r) * np.sign(r.rolling(252).sum()).shift(2)
    b = pd.DataFrame({"stocks": lab.target_volatility(stock), "bonds": lab.target_volatility(ex("IEF")), "trend": lab.target_volatility(pd.DataFrame(trend).mean(axis=1).dropna()),
                      "put_selling": lab.target_volatility(put), "stocks_plain": stock, "put_plain": put})
    return b.loc["1990":].fillna(0.0)


def main(argv: list[str]) -> int:
    if argv == ["index"]:
        d = lab.judge(run_index(), base=stand_in())
        print(d.round(2).to_string())
        return 0
    lab.finish("option_income", run(), CANDIDATES)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
