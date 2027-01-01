"""
relative_value.py -- spreads, pairs and one cost-aware book of what markets do beyond the common moves.

    python -m src.cme.alpha.relative_value            # all variants on the development years -> results/cme/alpha/relative_value.csv
    python -m src.cme.alpha.relative_value stress     # the same with double cost, one more day of delay, and before costs

THE QUESTION. The spreads of rules_cross_spread.cpp earn before costs and lose after them. Can the same kind of idea live on fewer trades?

THE BOOK (Garleanu and Pedersen 2013, with costs in proportion to the size of a trade). Positions y are in units of risk, one per market. Every day
        maximise   sum_i life_i s_i'y  -  LIFE/2 y'R y  -  m/EDGE sum_j c_j |y_j - y_j(yesterday)|  -  m LIFE/EDGE sum_j h_j |y_j|
s_i = signal i in units of its own usual size, life_i = years for which it is worth something (a trade has to be paid back within that time),
c_j = cost of trading one year's risk of market j, h_j = cost of its rolls a year, EDGE = the Sharpe ratio that we believe one unit of signal has in
one market (0.1: a guess made before the test), R = half correlations, half identity, plus a heavy fine on the common factors. The result is a
no-trade zone that is wide for dear markets and short-lived signals, and all signals are netted before anything is traded. m = 1 is the theory.

WHAT IS LEFT OF A MOVE. Moves are divided by their volatility; the five strongest principal components of the past correlations (half-life 500 days,
renewed every five days) are taken out with yesterday's weights. "group": the averages of the seven groups of markets are taken out instead.

FIRST LIST (rules, settings and signs written and committed before any of them was tested)
 A book of residual signals, 43 futures
  rv_mom       + rest of the last year without the last month (Blitz, Huij, Martens 2011)              life 1/2 year
  rv_rev5      - rest of the last week                                                                 life 5 days
  rv_rev21     - rest of the last month                                                                life 21 days
  rv_carry     + roll yield against the other markets, average of a quarter                            life 1/2 year
  rv_value     - rest of the last five years without the last one (de Bondt and Thaler; Asness)         life 1 year
  rv_season    + average rest of the same calendar month in earlier years (Keloharju and others 2016)  life 1 month
  rv_slope     + roll yield now against its own last year (Boons and Prado 2019, as far as our data go) life 1/4 year
  rv_skew      - skewness of the last year's moves (Fernandez-Perez and others 2018)                    life 1/2 year
  rv_all       the sum of the eight; rv_all_half, rv_all_double: m = 1/2 and 2; rv_all_blind: m = 0
  rv_new       the sum without carry (carry is known already)
  rv_all_group, rv_mom_group     groups taken out instead of principal components
  rv_mom_pc3, rv_mom_pc8         three and eight components;   rv_mom_6     half a year instead of a year
 B the 33 spreads of rules_cross_spread.cpp, netted first, then traded towards the sum only where a trade pays
  sp_trend     + trend of the spread, 128 against 512 days
  sp_far250    - in at two deviations from the 250-day average, out at the average
  sp_far750    - the same with 750 days
  sp_paid      - more than one deviation (750 days) from the average AND the roll yield pays for waiting
  sp_carry     + roll yield of the spread, average of a quarter
  sp_kalman    - two-legged spreads, proportion followed by a Kalman filter, in at two deviations, out at zero
  sp_all       the sum of the six
 C funds: the 17 country funds of March 1996 and the 9 sector funds of December 1998. ALL funds of both launches still exist, so nothing was
   picked by survival. Decided on the first session of a month, at inverse volatility, long and short the same money. Double the lab's costs for countries.
  cty_mom, sec_mom       + rest (beyond the average fund) of the last year without the last month, average of three months' decisions
  cty_rev, sec_rev       - rest of the last month
  cty_value, sec_value   - rest of the last five years without the last one
  cty_season, sec_season + average rest of the same calendar month in earlier years, at least five
  cty_pairs              Gatev, Goetzmann, Rouwenhorst 2006: twice a year the ten closest pairs of the year before; in at two deviations, out at zero

SECOND LIST (written after the first results: betting on a return lost even before costs, the rest of the last year went on, but the half year
did not. The question is whether that is one lucky window. Signs and settings written and committed before the test)
  r2_mix        + rest of the last 6, 9, 12, 15, 18 and 24 months, each without the last month, after 3, 5 and 8 components: the average of all 18,
                nothing is picked. THE MAIN LINE OF THIS LIST.   r2_mix_half, r2_mix_double: m = 1/2 and 2
  r2_9, r2_15, r2_18, r2_24      single windows, five components: the neighbours of rv_mom
  r2_echo       + rest of the months 7 to 12 before (Novy-Marx 2012)
  r2_11         + the last year without the last month and without the month whose name comes next: is it only the season?
  r2_smooth     + rest of the last year, every day cut at one deviation (Da, Gurun, Warachka 2014: news in small pieces is followed too slowly)
  r2_jump       + what was cut off there; expected to be weaker
  r2_mom_season, r2_mom_season_carry    rv_mom with the one or two next best of the first list: picked afterwards, only to be shown
  s2_mom        + the last year without the last month of every one of the 33 spreads

THIRD LIST (an attack on r2_smooth, the only rule that had passed; written before the test, no new idea in it)
  r3_smooth_mix              windows and components averaged as in r2_mix, every day cut at one deviation: is it more than the window?
  r3_smooth_6, _9, _15, _18, _24                other windows
  r3_smooth_cut05, _cut2     cut at half a deviation and at two;     r3_smooth_pc3, _pc8, _group     other common factors
  r3_smooth_half, _double    m = 1/2 and 2

RESULT (development years, after costs, all 61 variants kept in the table; p_luck of r2_smooth 0.05)
 Betting that a spread or a residual goes back earned nothing worth having: most versions lose even before costs, the best (rv_rev5, cty_pairs, sec_rev) have
 a net Sharpe of 0.1 to 0.2 and t below 1.7. Thinner trading does not save it. The cost-aware book does
 what it should (the sum of eight signals: Sharpe 0.45 blind to costs, 0.51 with them, at double cost 0.09 and 0.22), but it cannot make a signal.
 What a market did beyond the common factors in the last year goes on, most of all when it came in small steps: r2_smooth has Sharpe 0.80 (0.85 and
 0.76 in the halves), t 2.8 for alpha, 0.60 at double cost, 0.82 a day later. BUT it hangs on the twelve-month window: 6, 9, 15, 18, 24 months have
 0.4 to 0.5, and the average of all windows only 0.60 with t 1.8. Without the metals t is 2.0. Expect the average, not the peak. The older rule
 residual_mom_250 of the engine is nearly the same trade as rv_mom (correlation 0.86). The same idea fails on country and sector funds.
 REJECTED LATER: r2_smooth, unchanged, on futures markets that no rule had seen; so was res_book_6, a later book of the same kind. CANDIDATES is empty.
 REPEATED on the repaired code and data: no number moved by more than 0.05. Look-ahead test with the last day known on 1999-06-30, 2008-10-03, 2011-08-03, 2015-08-20 and
 2018-02-02: nothing found; shorter data change nothing.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import pandas as pd

from src.cme import alpha_lab as lab
from src.cme.data import DEV_END, load_panel

# Empty: r2_smooth, the only rule that passed here, was rejected on futures markets that no rule had seen; so was res_book_6, a later book of the same kind.
CANDIDATES: dict[str, str] = {}
YEAR, WEEK, MONTH = 252, 5, 21
EDGE, LIFE, FINE = 0.1, 0.25, 10.0
FIRST = "1990-01-01"

LIVES = {"mom": 0.5, "mom6": 0.5, "rev5": 5 / YEAR, "rev21": 21 / YEAR, "carry": 0.5, "value": 1.0, "season": 21 / YEAR, "slope": 0.25, "skew": 0.5}
EIGHT = ("mom", "rev5", "rev21", "carry", "value", "season", "slope", "skew")
# name: (signals, factors, m)
BOOKS = {f"rv_{s}": ((s,), "pc5", 1.0) for s in EIGHT} | {
    "rv_all": (EIGHT, "pc5", 1.0), "rv_all_half": (EIGHT, "pc5", 0.5), "rv_all_double": (EIGHT, "pc5", 2.0), "rv_all_blind": (EIGHT, "pc5", 0.0),
    "rv_new": (tuple(s for s in EIGHT if s != "carry"), "pc5", 1.0), "rv_mom_6": (("mom6",), "pc5", 1.0),
    "rv_all_group": (EIGHT, "group", 1.0), "rv_mom_group": (("mom",), "group", 1.0),
    "rv_mom_pc3": (("mom",), "pc3", 1.0), "rv_mom_pc8": (("mom",), "pc8", 1.0)}
WINDOWS = {"mom6": 126, "mom9": 189, "mom": 252, "mom15": 315, "mom18": 378, "mom24": 504}
LIVES |= dict.fromkeys(("mom9", "mom15", "mom18", "mom24", "echo", "mom11", "smooth", "jump", "mix"), 0.5)
LIVES |= dict.fromkeys(("smooth_mix", "cut05", "cut2", *(f"smooth{d}" for d in (6, 9, 15, 18, 24))), 0.5)
BOOKS |= {"r2_mix": (("mix",), "pc5", 1.0), "r2_mix_half": (("mix",), "pc5", 0.5), "r2_mix_double": (("mix",), "pc5", 2.0)} | {
    f"r2_{n}": ((k,), "pc5", 1.0) for n, k in (("9", "mom9"), ("15", "mom15"), ("18", "mom18"), ("24", "mom24"), ("echo", "echo"), ("11", "mom11"), ("smooth", "smooth"), ("jump", "jump"))} | {
    "r2_mom_season": (("mom", "season"), "pc5", 1.0), "r2_mom_season_carry": (("mom", "season", "carry"), "pc5", 1.0)}
BOOKS |= {"r3_smooth_mix": (("smooth_mix",), "pc5", 1.0), "r3_smooth_half": (("smooth",), "pc5", 0.5), "r3_smooth_double": (("smooth",), "pc5", 2.0)} | {
    f"r3_smooth_{d}": ((f"smooth{d}",), "pc5", 1.0) for d in (6, 9, 15, 18, 24)} | {f"r3_smooth_{c}": ((c,), "pc5", 1.0) for c in ("cut05", "cut2")} | {
    f"r3_smooth_{k}": (("smooth",), k, 1.0) for k in ("pc3", "pc8", "group")}

C, V, R = "contracts", "value", "risk"
SPREADS = [
    ("ENERGY", C, {"CL": -3, "RB": 2, "HO": 1}), ("ENERGY", C, {"HO": 1, "RB": -1}), ("ENERGY", R, {"NG": 1, "HO": -1}),
    ("GRAINS", C, {"ZS": -10, "ZM": 11, "ZL": 9}), ("GRAINS", C, {"ZW": 1, "ZC": -1}), ("GRAINS", C, {"KE": 1, "ZW": -1}),
    ("GRAINS", V, {"ZS": 1, "ZC": -1}), ("GRAINS", V, {"ZO": 1, "ZC": -1}), ("GRAINS", V, {"ZM": 1, "ZL": -1}),
    ("METALS", V, {"GC": 1, "SI": -1}), ("METALS", V, {"PL": 1, "GC": -1}), ("METALS", V, {"PA": 1, "PL": -1}), ("METALS", V, {"HG": 1, "GC": -1}),
    ("RATES", R, {"ZT": 1, "ZN": -1}), ("RATES", R, {"ZF": 1, "ZB": -1}), ("RATES", R, {"ZT": 1, "ZF": -2, "ZN": 1}),
    ("RATES", R, {"ZF": 1, "ZN": -2, "ZB": 1}), ("RATES", R, {"SR3": 1, "ZT": -1}),
    ("EQUITY", V, {"RTY": 1, "ES": -1}), ("EQUITY", V, {"EMD": 1, "ES": -1}), ("EQUITY", V, {"NQ": 1, "ES": -1}), ("EQUITY", V, {"YM": 1, "ES": -1}),
    ("FX", V, {"6A": 1, "6N": -1}), ("FX", V, {"6E": 1, "6S": -1}), ("FX", V, {"6E": 1, "6B": -1}), ("FX", V, {"6A": 1, "6C": -1}),
    ("MEATS", C, {"LE": 8, "GF": -4, "ZC": -3}), ("MEATS", V, {"HE": 1, "LE": -1}),
    ("MIXED", R, {"ES": 1, "ZN": -1}), ("MIXED", V, {"CL": 1, "GC": -1}), ("MIXED", R, {"6C": 1, "CL": -1}), ("MIXED", R, {"6A": 1, "HG": -1}),
    ("MIXED", R, {"GC": 1, "ZB": -1})]
SPREAD_RULES = ("trend", "far250", "far750", "paid", "carry", "kalman")          # the first list; "mom" belongs to the second

COUNTRIES = "EWA EWC EWD EWG EWH EWI EWJ EWK EWL EWM EWN EWO EWP EWQ EWS EWU EWW".split()
SECTORS = "XLB XLE XLF XLI XLK XLP XLU XLV XLY".split()


# ------------------------------------------------------------------------------------------------ the markets
def markets(end: str) -> dict:
    """Moves in units of the volatility known the day before (z), volatility (sig), costs per year's risk, which markets may be held (as derived.cpp)."""
    p, info = lab.prices(end), load_panel(lab._stem(end))
    syms = [s for s, g in zip(info["sym"], info["cls"]) if g not in ("GAUGE", "VOL")]
    at = [info["sym"].index(s) for s in syms]
    ok, chg = p["ok"][syms].to_numpy() == 1, p["chg"][syms].to_numpy(float)
    price, carry, roll = (p[k][syms].to_numpy(float) for k in ("price", "carry", "roll"))
    days, (T, N) = p["ok"].index, ok.shape
    mult, fee, hs = (np.asarray(info[k], float)[at] for k in ("mult", "fee", "hs"))
    ymd = days.year * 10000 + days.month * 100 + days.day
    era = np.where(ymd < 19950101, 3.0, np.where(ymd < 20050101, 2.0, 1.0))[:, None]
    z, sig, live, hold = np.full((T, N), np.nan), np.full((T, N), np.nan), np.zeros((T, N), bool), np.zeros((T, N))
    fast, slow, n, last = np.zeros(N), np.zeros(N), np.zeros(N), np.full(N, -1)
    s, rolls = np.full(N, np.nan), np.zeros(N)
    for t in range(T):
        q = ok[t] & (last >= 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            z[t] = np.where(q & (s > 0), np.clip(chg[t] / s, -8, 8), np.nan)
        n = n + q
        k = np.maximum(n, 1)
        c2 = np.nan_to_num(chg[t]) ** 2
        fast += np.where(q, np.maximum(2 / 33, 1 / k) * (c2 - fast), 0)
        slow += np.where(q, np.maximum(2 / 2521, 1 / k) * (c2 - slow), 0)
        s = np.where(q & (n >= 40), 0.7 * np.sqrt(fast) + 0.3 * np.sqrt(slow), s)
        rolls = np.where(q, rolls * (1 - 1 / YEAR) + (roll[np.maximum(t - 1, 0)] == 1), rolls)           # rolls a year, about
        last = np.where(ok[t], t, last)
        sig[t] = s
        live[t] = (n >= YEAR) & (t - last <= 5) & (s > 0)
        hold[t] = rolls
    with np.errstate(invalid="ignore", divide="ignore"):
        risk = sig * mult * YEAR**0.5
        cost = (fee + hs * mult) * era / risk
        hold = hold * (2 * fee + hs * mult) * era / risk
        load = np.fmax(cost / 0.02, hold / 0.1)                    # too dear to trade: out above 1.5, in again below 1
        cheap = np.zeros(N, bool)
        for t in range(T):
            cheap = np.where(live[t], load[t] <= np.where(cheap, 1.5, 1.0), cheap)
            live[t] &= cheap
    return {"days": days, "syms": syms, "group": [info["cls"][j] for j in at], "z": z, "sig": sig, "live": live, "price": price, "carry": carry, "mult": mult, "cost": cost, "hold": hold}


def proper(c: np.ndarray, least: float = 0.02) -> np.ndarray:
    """The nearest matrix that can be one of correlations. Numbers estimated pair by pair over different days need not fit together: with a negative
    eigenvalue the optimiser finds a book of 'negative risk' and doubles it every day (seen in July 2003 in the first run of the spreads)."""
    e, v = np.linalg.eigh(c)
    if e[0] >= least:
        return c
    c = (v * np.maximum(e, least)) @ v.T
    d = np.sqrt(np.diag(c))
    return c / d[:, None] / d


def correlations(z: np.ndarray, halflife: float = 500, every: int = WEEK) -> dict[int, np.ndarray]:
    """Correlations of the past moves on every fifth row."""
    q, x, m = 0.5 ** (1 / halflife), np.nan_to_num(np.clip(z, -4, 4)), np.isfinite(z).astype(float)
    N = z.shape[1]
    ab, aa, seen, out = np.zeros((N, N)), np.zeros((N, N)), np.zeros((N, N)), {}
    for t in range(len(z)):
        ab = q * ab + np.outer(x[t], x[t])
        aa = q * aa + np.outer(x[t] ** 2, m[t])
        seen += np.outer(m[t], m[t])
        if t % every == 0:
            d = np.sqrt(aa * aa.T)
            c = np.where((seen >= 60) & (d > 0), ab / np.where(d > 0, d, 1), 0.0)
            np.fill_diagonal(c, 1.0)
            out[t] = proper(c)
    return out


def factors(m: dict, corr: dict[int, np.ndarray], kind: str) -> dict[int, np.ndarray]:
    """Orthonormal weights (markets x factors) on every fifth row; markets that are not live have weight 0."""
    out, group = {}, np.array(m["group"])
    for t, c in corr.items():
        who = np.flatnonzero(m["live"][t])
        if len(who) < 15:
            continue
        if kind == "group":
            b = np.column_stack([(group[who] == g) for g in dict.fromkeys(group[who])]).astype(float)
            b /= np.sqrt(b.sum(0))
        else:
            b = np.linalg.eigh(c[np.ix_(who, who)])[1][:, -int(kind[2:]):]
        w = np.zeros((len(group), b.shape[1]))
        w[who] = b
        out[t] = w
    return out


def rests(m: dict, fac: dict[int, np.ndarray]) -> np.ndarray:
    """The moves without the common factors, by the weights known the day before; 0 where nothing is known."""
    out, w = np.zeros_like(m["z"]), None
    for t in range(len(out)):
        if w is not None:
            x = np.where(m["live"][t], np.nan_to_num(m["z"][t]), 0.0)
            out[t] = np.where(m["live"][t], x - w @ (w.T @ x), 0.0)
        w = fac.get(t, w)
    return out


# ------------------------------------------------------------------------------------------------ signals of a single market
def _sum(x: np.ndarray, days: int, skip: int = 0) -> np.ndarray:
    c = np.vstack([np.zeros(x.shape[1]), np.cumsum(x, 0)])
    i = np.arange(1, len(x) + 1)
    return c[np.maximum(i - skip, 0)] - c[np.maximum(i - skip - days, 0)]


def same_month(rest: np.ndarray, days: pd.DatetimeIndex, need: int = 5) -> np.ndarray:
    """Average rest of the calendar month in which most of the next month lies (the month of ten days later), over earlier finished years."""
    month = days.year * 12 + days.month - 1
    out, past, year = np.full_like(rest, np.nan), {k: [] for k in range(12)}, np.zeros(rest.shape[1])
    ahead = (days + pd.Timedelta(days=10)).month - 1
    for t in range(len(rest)):
        if t and month[t] != month[t - 1]:
            past[month[t - 1] % 12].append(np.where(seen > 10, year, np.nan))
            year = np.zeros(rest.shape[1])
        if t == 0 or month[t] != month[t - 1]:
            seen = np.zeros(rest.shape[1])
            tab = {}
        year, seen = year + rest[t], seen + (rest[t] != 0)
        if ahead[t] not in tab:
            a = np.array(past[ahead[t]])
            k = np.isfinite(a).sum(0) if len(a) else np.zeros(rest.shape[1])
            tab[ahead[t]] = np.where(k >= need, np.nansum(a, 0) / np.maximum(k, 1) * np.sqrt(k), np.nan) if len(a) else np.full(rest.shape[1], np.nan)
        out[t] = tab[ahead[t]]
    return out


def signals(m: dict, rest: np.ndarray, which) -> dict[str, np.ndarray]:
    """Raw signals, sign included; NaN = no opinion."""
    live, z = m["live"], m["z"]
    age = np.cumsum(live, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        y = pd.DataFrame(np.clip(m["carry"] / (m["sig"] * YEAR**0.5), -3, 3))
    carry = y.ewm(span=63, min_periods=20).mean().to_numpy()
    make = {
        **{k: (lambda d=d: np.where(age > d, _sum(rest, d - MONTH, MONTH), np.nan)) for k, d in WINDOWS.items()},
        **{f"smooth{d}": (lambda d=d: np.where(age > d * MONTH, _sum(np.clip(rest, -1, 1), (d - 1) * MONTH, MONTH), np.nan)) for d in (6, 9, 12, 15, 18, 24)},
        **{k: (lambda c=c: np.where(age > YEAR, _sum(np.clip(rest, -c, c), 231, MONTH), np.nan)) for k, c in (("cut05", 0.5), ("cut2", 2.0))},
        "echo": lambda: np.where(age > YEAR, _sum(rest, 126, 126), np.nan),
        "mom11": lambda: np.where(age > YEAR, _sum(rest, 210, MONTH), np.nan),
        "smooth": lambda: np.where(age > YEAR, _sum(np.clip(rest, -1, 1), 231, MONTH), np.nan),
        "jump": lambda: np.where(age > YEAR, _sum(rest - np.clip(rest, -1, 1), 231, MONTH), np.nan),
        "rev5": lambda: np.where(age > 63, -_sum(rest, 5), np.nan),
        "rev21": lambda: np.where(age > 63, -_sum(rest, 21), np.nan),
        "carry": lambda: carry,
        "value": lambda: np.where(age > 3 * YEAR, -_sum(rest, 4 * YEAR, YEAR) / np.sqrt(np.clip(age - YEAR, 1, 4 * YEAR)), np.nan),
        "season": lambda: same_month(rest, m["days"]),
        "slope": lambda: y.ewm(span=21, min_periods=20).mean().to_numpy() - y.rolling(YEAR, min_periods=200).mean().to_numpy(),
        "skew": lambda: -pd.DataFrame(np.clip(z, -6, 6)).rolling(YEAR, min_periods=200).skew().to_numpy()}
    return {k: np.where(live, make[k](), np.nan) for k in which}


def unit(x: np.ndarray, fac: dict[int, np.ndarray]) -> np.ndarray:
    """Common factors out, usual size (over all markets and days so far) = 1, cut at 2.5; no opinion = 0."""
    out, w = np.zeros_like(x), None
    for t in range(len(x)):
        w = fac.get(t, w)
        if w is not None and np.isfinite(x[t]).sum() >= 10:
            has = np.isfinite(x[t])
            a = np.where(has, x[t] - np.nanmean(x[t]), 0.0)
            out[t] = np.where(has, a - w @ (w.T @ a), 0.0)
    n = np.cumsum((out != 0).sum(1))
    size = np.sqrt(np.cumsum((out**2).sum(1)) / np.maximum(n, 1))
    return np.where((n >= 500)[:, None], np.clip(out / np.where(size > 0, size, 1)[:, None], -2.5, 2.5), 0.0)


# ------------------------------------------------------------------------------------------------ the optimiser
def trade(gain: np.ndarray, risk, cost: np.ndarray, hold: np.ndarray, live: np.ndarray, m: np.ndarray, start: int, sweeps: int = 4) -> np.ndarray:
    """gain: books x days x markets. risk(t) -> matrix or None (= as yesterday). Every day coordinate descent from yesterday's positions. -> positions"""
    B, T, N = gain.shape
    y, out, q = np.zeros((B, N)), np.zeros((B, T, N)), np.eye(N)
    m = np.asarray(m, float)[:, None] / EDGE
    for t in range(start, T):
        new = risk(t)
        q = q if new is None else new
        who = np.flatnonzero(live[t])
        y[:, ~live[t]] = 0.0
        old, g = y.copy(), gain[:, t]
        pay, keep = m * np.nan_to_num(cost[t]), m * LIFE * np.nan_to_num(hold[t])
        grad = g - LIFE * (y @ q)
        for _ in range(sweeps):
            moved = 0.0
            for j in who:
                k = LIFE * q[j, j]
                top = grad[:, j] + k * y[:, j]                     # slope of the gain at y_j = 0, without costs
                v = _best(top, k, old[:, j], pay[:, j], keep[:, j])
                d = v - y[:, j]
                big = np.abs(d).max()
                if big > 1e-6:
                    y[:, j] = v
                    grad -= LIFE * d[:, None] * q[j]
                    moved = max(moved, big)
            if moved < 1e-3:
                break
        out[:, t] = y
    return out


def _best(top, k, old, pay, keep):
    """argmax of top v - k/2 v^2 - pay |v - old| - keep |v|: concave, with corners at 0 and at old."""
    up, down = top - pay, top + pay
    side = np.where(old >= 0, 1.0, -1.0)
    a, b, o = np.where(side > 0, up, -down), np.where(side > 0, down, -up), np.abs(old)            # mirrored: old >= 0; a = slope when buying, b = when selling
    more, less = (a - keep) / k, (b - keep) / k
    v = np.where(more > o, more, np.where(less < o, np.where(less > 0, less, np.minimum((b + keep) / k, 0.0)), o))
    return side * v


def _risk(corr, fac=None, own=0.5):
    def f(t):
        if t not in corr:
            return None
        q = (1 - own) * corr[t] + own * np.eye(len(corr[t]))
        return q + FINE * fac[t] @ fac[t].T if fac is not None and t in fac else q
    return f


def _table(m: dict, y: np.ndarray) -> pd.DataFrame:
    n = np.maximum(m["live"].sum(1), 1)[:, None] ** 0.5
    return pd.DataFrame(np.where(m["live"], 10 * y / n, np.nan), index=m["days"], columns=m["syms"])


def residual_books(end: str, kind: str, names: list[str], books: dict = BOOKS) -> dict[str, pd.DataFrame]:
    m = markets(end)
    corr = correlations(m["z"])
    fac = factors(m, corr, kind)
    rest = rests(m, fac)
    want = dict.fromkeys(s for n in names for s in books[n][0])
    mixes = {"mix": tuple(WINDOWS), "smooth_mix": tuple(f"smooth{d}" for d in (6, 9, 12, 15, 18, 24))}
    s = {k: unit(v, fac) for k, v in signals(m, rest, [w for w in want if w not in mixes]).items()}
    for name in mixes.keys() & want.keys():
        parts = []
        for k in ("pc3", "pc5", "pc8"):
            f = factors(m, corr, k)
            parts += [unit(v, f) for v in signals(m, rests(m, f), mixes[name]).values()]
        s[name] = unit(np.where(m["live"], np.mean(parts, axis=0), np.nan), fac)
    gain = np.stack([sum(LIVES[k] * s[k] for k in books[n][0]) for n in names])
    y = trade(gain, _risk(corr, fac), m["cost"], m["hold"], m["live"], [books[n][2] for n in names], int(m["days"].searchsorted(pd.Timestamp(FIRST))) - YEAR)
    return {n: _table(m, y[i]) for i, n in enumerate(names)}


# ------------------------------------------------------------------------------------------------ the spreads
def in_out(z: np.ndarray, enter: float = 2.0, leave: float = 0.0) -> np.ndarray:
    """Against the distance: in beyond `enter`, out when it is back at `leave`."""
    y, pos = np.zeros(len(z)), 0.0
    for t, v in enumerate(z):
        if not np.isfinite(v):
            pos = 0.0
        elif pos and v * pos >= -leave:
            pos = 0.0
        if not pos and np.isfinite(v) and abs(v) > enter:
            pos = -np.sign(v)
        y[t] = pos
    return y


def kalman(a: np.ndarray, b: np.ndarray, drift: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
    """a = beta b + level + noise, both wander. -> beta known at the close of t, surprise of t in deviations. Restarts are not needed: gaps are NaN days."""
    x, P, noise = np.array([1.0, 0.0]), np.eye(2), 1e-3
    beta, e = np.full(len(a), np.nan), np.full(len(a), np.nan)
    n = 0
    for t in range(len(a)):
        if not (np.isfinite(a[t]) and np.isfinite(b[t])):
            continue
        h = np.array([b[t], 1.0])
        P = P + drift * np.eye(2)
        d = a[t] - h @ x
        S = h @ P @ h + noise
        x, P = x + P @ h * (d / S), P - np.outer(P @ h, h @ P) / S
        noise = 0.99 * noise + 0.01 * max(d * d, 1e-8)
        n += 1
        if n > YEAR:
            beta[t], e[t] = x[0], d / S**0.5
    return beta, e


def spread_books(end: str) -> dict[str, pd.DataFrame]:
    m = markets(end)
    corr, col = correlations(m["z"]), {s: j for j, s in enumerate(m["syms"])}
    T, N = m["z"].shape
    want = {k: np.zeros((T, N)) for k in (*SPREAD_RULES, "mom")}
    size = pd.Series([g for g, _, _ in SPREADS]).value_counts()
    total = np.sqrt(size).sum()
    grid = np.array(sorted(corr))
    cube = np.stack([corr[t] for t in grid])[np.maximum(np.searchsorted(grid, np.arange(T), side="right") - 1, 0)]
    with np.errstate(invalid="ignore", divide="ignore"):
        ret = m["z"] * np.vstack([np.full(N, np.nan), m["sig"][:-1] / np.abs(m["price"][:-1])])
        yld = m["carry"] / (m["sig"] * YEAR**0.5)
        per = {C: m["mult"] * m["sig"], V: m["sig"] / np.abs(m["price"]), R: np.ones((T, N))}
    for g, kind, legs in SPREADS:
        j, n = [col[s] for s in legs], np.array(list(legs.values()), float)
        ok = m["live"][:, j].all(1)
        w = n * per[kind][:, j]
        w = np.where(ok[:, None], w, np.nan)
        cc = cube[np.ix_(range(T), j, j)]
        w = w / np.sqrt(np.einsum("ti,tij,tj->t", w, cc, w))[:, None]                          # legs in units of risk, the whole = 1
        move = pd.Series((np.vstack([np.full(len(j), np.nan), w[:-1]]) * np.nan_to_num(m["z"][:, j])).sum(1))
        path = move.fillna(0).cumsum().where(move.notna())
        pay = (w * yld[:, j]).sum(1)
        pay = pd.Series(np.clip(pay, -3, 3)).ewm(span=63, min_periods=20).mean().to_numpy()
        far = {L: ((path - path.rolling(L, min_periods=L * 4 // 5).mean()) / path.rolling(L, min_periods=L * 4 // 5).std()).to_numpy() for L in (250, 750)}
        slow = (path.ewm(span=128, min_periods=256).mean() - path.ewm(span=512, min_periods=256).mean()).to_numpy() / 512**0.5 * 2
        u = {"trend": np.clip(2 * slow, -2, 2), "far250": in_out(far[250]), "far750": in_out(far[750]),
             "paid": np.where((np.abs(far[750]) > 1) & (far[750] * pay < 0), -np.sign(far[750]), 0.0), "carry": np.clip(2 * pay, -2, 2),
             "mom": np.clip((path.shift(MONTH) - path.shift(YEAR)).to_numpy() / 231**0.5, -2, 2)}
        share = 1 / size[g] ** 0.5 / total * len(SPREADS)
        for k, v in u.items():
            want[k][:, j] += share * np.nan_to_num(v[:, None] * w)
        if len(j) == 2:
            a, b = (np.where(ok, np.nancumsum(ret[:, i]), np.nan) for i in j)
            beta, e = kalman(a, b)
            v = np.column_stack([np.ones(T), -beta]) * per[V][:, j]
            v = v / np.sqrt(np.einsum("ti,tij,tj->t", v, cc, v))[:, None]
            want["kalman"][:, j] += share * np.nan_to_num(in_out(e)[:, None] * v)
    want["all"] = sum(want[k] for k in SPREAD_RULES)
    names, risk = list(want), _risk(corr, own=0.1)
    cur, gain = np.eye(N), np.zeros((len(names), T, N))
    for t in range(T):
        new = risk(t)
        cur = cur if new is None else new
        gain[:, t] = LIFE * np.stack([want[k][t] for k in names]) @ cur
    y = trade(gain, risk, m["cost"], m["hold"], m["live"], [1.0] * len(names), int(m["days"].searchsorted(pd.Timestamp(FIRST))) - YEAR)
    return {f"{'s2' if k == 'mom' else 'sp'}_{k}": _table(m, y[i]) for i, k in enumerate(names)}


# ------------------------------------------------------------------------------------------------ the funds
def fund_returns(tickers: list[str], end: str) -> pd.DataFrame:
    d = {t: lab.yahoo(t, end) for t in tickers}
    return pd.DataFrame({t: (x["close"] + x["dividend"]) / x["close"].shift() - 1 for t, x in d.items()})


def size_to(w: np.ndarray, past: np.ndarray, vol: float = 0.10, most: float = 4.0) -> np.ndarray:
    """Weights at the volatility wanted, by the last year's moves; at most `most` of the capital long and short together."""
    s = (np.nan_to_num(past) @ w).std() * YEAR**0.5
    if not s > 0:
        return w * 0
    w = w * vol / s
    return w * min(1.0, most / np.abs(w).sum())


def fund_books(tickers: list[str], end: str) -> dict[str, pd.DataFrame]:
    r = fund_returns(tickers, end)
    x, days = r.to_numpy(), r.index
    rest = np.nan_to_num(x - np.nansum(x, 1, keepdims=True) / np.maximum(np.isfinite(x).sum(1, keepdims=True), 1))
    first = np.r_[False, days.month[1:] != days.month[:-1]] & (np.arange(len(days)) > YEAR + 21)
    age = np.cumsum(np.isfinite(x), 0)
    raw = {"mom": np.where(age > YEAR, _sum(rest, 231, 21), np.nan), "rev": np.where(age > 63, -_sum(rest, 21), np.nan),
           "value": np.where(age > 3 * YEAR, -_sum(rest, 4 * YEAR, YEAR), np.nan), "season": same_month(rest, days)}
    out = {}
    for k, s in raw.items():
        w, last = pd.DataFrame(np.nan, days, tickers), []
        for t in np.flatnonzero(first):
            if np.isfinite(s[t]).sum() < 6:
                continue
            past = x[t - YEAR + 1:t + 1]
            vol = np.nanstd(past, axis=0)
            a = pd.Series(s[t] / vol).rank().to_numpy()
            a = np.nan_to_num((a - np.nanmean(a)) / vol)
            a = np.where(a > 0, a / a[a > 0].sum(), a / -a[a < 0].sum())
            last = (last + [a])[-(3 if k == "mom" else 1):]
            w.iloc[t] = size_to(np.mean(last, axis=0), past)
        out[k] = w.dropna(how="all")
    return out


def pairs(tickers: list[str], end: str, most: int = 10, enter: float = 2.0) -> pd.DataFrame:
    r = fund_returns(tickers, end)
    path, days = np.log1p(r.fillna(0)).cumsum().to_numpy(), r.index
    good, now, w = np.cumsum(r.notna().to_numpy(), 0) > YEAR, [], np.zeros(path.shape)
    half, cur = days.year * 2 + (days.month > 6), None
    for t in range(YEAR + 5, len(days)):
        if half[t] != half[t - 1]:
            p = path[t - YEAR:t + 1] - path[t - YEAR]
            d = sorted((((p[:, a] - p[:, b]) ** 2).sum(), a, b) for a in range(len(tickers)) for b in range(a) if good[t, a] and good[t, b])[:most]
            now = [[a, b, path[t - YEAR, a] - path[t - YEAR, b], (p[:, a] - p[:, b]).std(), 0.0] for _, a, b in d]
            cur = r.to_numpy()[t - YEAR + 1:t + 1]
        new = np.zeros(len(tickers))
        for q in now:
            z = (path[t, q[0]] - path[t, q[1]] - q[2]) / max(q[3], 1e-9)
            if q[4] and z * q[4] >= 0:
                q[4] = 0.0
            if not q[4] and abs(z) > enter:
                q[4] = -np.sign(z)
            new[q[0]] += q[4]
            new[q[1]] -= q[4]
        w[t] = new * 0.10 / (most**0.5 * _pair_risk(cur)) if cur is not None else 0.0
    w = pd.DataFrame(w, days, tickers)
    return w[w.ne(w.shift()).any(axis=1)]


def _pair_risk(past: np.ndarray) -> float:
    """Yearly volatility of the usual pair: long one fund, short another."""
    v = np.nan_to_num(past)
    c = np.cov(v.T)
    d = np.diag(c)
    k = d[:, None] + d[None] - 2 * c
    return float(np.sqrt(np.median(k[np.triu_indices(len(d), 1)]) * YEAR))


# ------------------------------------------------------------------------------------------------ all together
def _job(job) -> dict[str, pd.DataFrame]:
    what, end, arg, junk = job
    lab._junk_after = junk                       # a peek test must reach the helper processes too
    if what == "book":
        return residual_books(end, arg[0], arg[1])
    if what == "spreads":
        return spread_books(end)
    if what == "countries":
        return {f"cty_{k}": v for k, v in fund_books(COUNTRIES, end).items()} | {"cty_pairs": pairs(COUNTRIES, end)}
    return {f"sec_{k}": v for k, v in fund_books(SECTORS, end).items()}


def tables(end: str = DEV_END, only: tuple[str, ...] = ()) -> dict[str, pd.DataFrame]:
    """The wanted positions of every variant, or of `only` these books."""
    lab.guard(end)
    parts = []
    for kind in dict.fromkeys(b[1] for b in BOOKS.values()):
        names = [n for n, b in BOOKS.items() if b[1] == kind and (not only or n in only)]
        parts += [("book", end, (kind, names[i:i + 7]), lab._junk_after) for i in range(0, len(names), 7)]
    other = [] if only else [(what, end, None, lab._junk_after) for what in ("spreads", "countries", "sectors")]
    jobs = other[:1] + parts + other[1:]
    with ProcessPoolExecutor(4) as ex:
        return {k: v for d in ex.map(_job, jobs) for k, v in d.items()}


def results(tab: dict[str, pd.DataFrame], end: str = DEV_END) -> dict[str, pd.DataFrame]:
    """net, gross and cost of every table."""
    def one(k):
        return lab.funds(tab[k], end, cost=2.0 if k.startswith("cty") else 1.0) if k[:3] in ("cty", "sec") else lab.futures(tab[k], end)
    with ThreadPoolExecutor(4) as ex:
        return dict(zip(tab, ex.map(one, tab)))


def run(end: str = DEV_END) -> pd.DataFrame:
    lab.guard(end)
    return pd.DataFrame({k: r["net"] for k, r in results(tables(end), end).items()}).loc[FIRST:]


def stress(end: str = DEV_END, tab: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """Sharpe ratios of every variant: as it is, before costs, double cost, one more day of delay, both; cost a year."""
    tab = tab or tables(end)

    def sharpe(x: pd.Series) -> float:
        x = x[x.ne(0).cumsum() > 0]
        return x.mean() / x.std() * YEAR**0.5 if x.std() > 0 else np.nan
    plain = results(tab, end)
    d = pd.DataFrame({"net": {k: sharpe(r["net"]) for k, r in plain.items()}, "gross": {k: sharpe(r["gross"]) for k, r in plain.items()},
                      "cost_a_year": {k: r["cost"].mean() * YEAR for k, r in plain.items()}})
    for name, c, lag in (("double_cost", 2, 0), ("day_later", 1, 1), ("both", 2, 1)):
        with lab.stressed(cost=c, delay=lag):
            d[name] = {k: sharpe(r["net"]) for k, r in results(tab, end).items()}
    return d


def main(argv: list[str]) -> int:
    if argv == ["stress"]:
        print(stress().round(3).to_string())
    elif argv:
        print(__doc__)
        return 2
    else:
        lab.finish("relative_value", run(), CANDIDATES)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
