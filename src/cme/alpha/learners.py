"""
learners.py -- can a trader that sees all markets, the gauges and all 153 strategies beat the plain average of the old AI traders?

    python -m src.cme.alpha.learners                 # everything -> results/cme/alpha/learners.csv and the verdict
    python -m src.cme.alpha.learners compare         # against the champion: both periods, seeds, range of the difference
    python -m src.cme.alpha.learners attack          # double cost, a day later, without the best year and the best group of markets
    python -m src.cme.alpha.learners seeds           # other random numbers (15 minutes the first time)
    python -m src.cme.alpha.learners arena           # duels with the old traders in the C++ arena

THE FIRST LIST (written and committed before any of its results was seen)
Every strategy s of the engine (86 classic ones, 67 across markets) is a position table U[day, s, market] in units of risk, brought to the
same volatility with what was known. A learner decides how much of each to hold: P = sum over s of w[s] U[s], w >= 0 (never against the
textbook sign). All start from the same place w0: half the classic mix (combo_all), half an equal share for each of the 23 families of
strategies. All are refitted at the turn of the year on finished examples only, trade under the league's rules (own 0.5, cost-aware zones of
0.2), and are paid by the simulator. In brackets the neighbours that are tried as well; the first number is the one that counts.
  prior      w0 itself, nothing learned: the bar for every learner below.          equal     the same share for every family, without the mix
  kelly      votes w that would have made past wealth grow fastest, after half of the stand-alone costs, pulled to w0; every month; half-life
             16 years, reach 1 (0.5, 2).    Vovk 2001; Hazan, Agarwal, Kale 2007
  momentum   strategies that earned in the last 12 months (6, 24) get more: w0 x (1 + past Sharpe ratio), between 0 and 3. Gupta, Kelly 2019
  hmm        hidden Markov model with 3 states (2, 4) on six gauges, probabilities by the forward pass only; kelly votes per state, pulled to
             the common ones.       cluster     the same with 5 k-means clusters
  linear     w0 x (1 + a + B gauges), trained on the Sharpe ratio after costs of the whole book; penalty 1 (0.5, 2). Brandt et al. 2009
  net        family weights from a small network that sees 12 gauges; its goal is the Sharpe ratio after costs plus the average of the worst half-years
             (drawdown goal, weight 1; 0, 2). After DeePM 2026
  seq        a recurrent network (16 units) that reads the weekly gauges and the profits of all families
  attention  one layer of attention among all markets and the gauges decides, for each market, how much of which family to hold
  boost      boosted trees on family positions x gauges, horizons 5, 21 and 63 days together, half mix and half trees
  quantile   the same trees asked for the 10%, 50% and 90% points of the next 21 days: middle of the three over their distance
  online     fixed share among the learners above by their own past profit, eta 2 (1, 4)
  council    plain average of the ten learners kelly .. quantile       both      half old champion, half council
Expected: a Sharpe ratio like the champion's (about 1.4), a correlation of 0.8 to 0.9 with it, and a small gain for `both`. The one question that
decides: is `both` better than the champion alone, beyond luck? 1990 to 2012 is for choosing, 2013 to 2018 for checking.
WHAT CAME OUT: nothing beats the champion (1.39); `both` is a draw (+0.03, range -0.03 to 0.09). Learned votes are worse than no learning at all, and
`linear` fitted noise because its penalty was far too weak.

THE SECOND LIST (made after the results of the first, written and committed before its own)
It no longer asks which strategy is best. It keeps the champion and changes what the first list did not touch.
  patient    the champion's positions move only a part of the way each day: an exponential average with span 10 (5, 20). Costs take 0.2 of its
             Sharpe ratio, and most of its signals live for weeks. Garleanu, Pedersen 2013
  calm       the champion with less risk when its own positions have been wilder in the last month than in the last half year: halflife 20 days
             (10, 40), factor 0.5 to 1.5. Moreira, Muir 2017
  satellite  the champion plus an equal share of the 7 families of strategies across markets, after their common risk with the champion is taken out,
             at 0.3 of its risk (0.15, 0.6)
  marginal   the champion plus votes that are paid only for what they add to the champion's own growth, starting at 0.2 in equal shares; reach 0.5 (0.25, 1)
  second     satellite 0.3, then calm 20, then patient 10, all together
The question stays the same: beyond luck better than the champion?
WHAT CAME OUT: no. The best of all 40 variants, `satellite`, leads by 0.05 (range -0.05 to 0.15): ahead up to 2012, behind afterwards, level at double
cost. Slower trading costs more signal than it saves. CANDIDATES stays empty: many variants pass the general bar of the lab, but only because they are
90 to 99% the champion, whose own locked years are open already; none adds anything to it that luck does not explain. So there is no C++ version either.
REPEATED on the repaired code and data, all 40 variants: champion 1.39 (1.20 at double cost, 1.36 a day later), satellite 1.44 (1.22, 1.39), both 1.42 (1.21, 1.37), council
1.39, linear 0.30; no number above moved by more than 0.02.
Look-ahead test, with one set of random numbers for each network and tree: nothing found at the ends 2008-10-03 and 2018-02-02; shorter data change nothing.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import pandas as pd

from src.cme import alpha_lab as lab, engine
from src.cme.data import DEV_END, OUT, load_panel, save_panel

FAMILIES = {
    "benchmark": "long_only",
    "trend": "ewmac_2 ewmac_4 ewmac_8 ewmac_16 ewmac_32 ewmac_64 tsmom_21 tsmom_63 tsmom_126 tsmom_252 zmom_21 zmom_63 zmom_126 zmom_252 breakout_10 "
             "breakout_20 breakout_40 breakout_80 breakout_160 breakout_320 turtle_20 turtle_55 sma_50_200 price_sma_200 macd_12_26_9 trend_t_63 trend_t_252 "
             "smooth_trend_126 jump_follow",
    "acceleration": "accel_16 accel_32 accel_64",
    "carry": "carry_5 carry_20 carry_60 carry_120 carry_250 carry_sign_60",
    "carry relative": "carry_rel_20 carry_rel_60",
    "carry change": "carry_change_60 carry_change_250",
    "relative momentum": "xsmom_21 xsmom_63 xsmom_126 xsmom_252 xsmom_12_1",
    "relative reversal": "xsrev_5 xsrev_21",
    "value": "value_rel_5y value_spot_5y value_5y",
    "group trend": "group_trend_16 group_trend_32 group_trend_64 own_trend_16 own_trend_64",
    "skew": "skew_60 skew_250 skew_rel_250",
    "cross-asset": "cross_asset",
    "reversal": "rev_1 rev_5 rev_21 rsi_2 rsi_14 bollinger_20 zscore_60 zscore_250 dip_in_uptrend dip_trend_smooth",
    "seasonal": "same_month same_weekday turn_of_month halloween",
    "pairs": "pairs_rev_20 pairs_rev_60 pairs_rev_250 pairs_trend_250",
    "combination": "combo_trend combo_trend_calm combo_carry combo_trend_carry combo_relative combo_all",
    "spreads": "spread_rev_10 spread_rev_60 spread_rev_250 spread_bands_60 spread_trend_8 spread_trend_32 spread_trend_64 spread_carry spread_season "
               "spread_value_3y spread_combo",
    "stat arb": "computer_pairs residual_rev_5 residual_rev_20 residual_mom_250",
    "lead-lag": "oil_to_stocks oil_to_bonds copper_gold_to_bonds exports_to_currency dollar_to_commodities yields_to_gold corn_to_cattle "
                "risk_currencies_to_stocks credit_to_stocks steep_curve_to_bonds flight_to_bonds neighbours_16 neighbours_64",
    "hedge": "trend_hedged carry_hedged mix_hedged stocks_and_bonds stocks_bonds_gold stocks_vix_hedge stocks_vix_hedge_cheap",
    "volatility": "vx_short vx_carry vx_roll_switch vx_roll_hedged vx_calm_only vix_curve_to_stocks vix_premium_to_stocks vix_spike_to_stocks",
    "boom and bust": "bubble_ride bubble_burst crash_rebound long_cycle shortage parabola_fade calm_before_storm recession_switch credit_cycle breadth",
    "flow": "rebalance_month rebalance_quarter bond_month_end treasury_auction expiry_week expiry_hangover fed_day fed_weeks index_fund_roll "
            "window_dressing small_january trend_fund_flow stop_cascade volatility_fund_flow",
}
STRATEGIES = [s for v in FAMILIES.values() for s in v.split()]
FAMILY = np.array([i for i, v in enumerate(FAMILIES.values()) for _ in v.split()])
OLD = "human_mix,ridge,linear,forest,mlp,lstm,rl_learned,network,experts,allocator"      # the old council
LEAGUE = {"own": 0.5, "cost_buffer": 1, "buffer": 0.2}                                    # league_rules() of the engine
FIRST, STEP, CACHE = 1990, 5, OUT / "learners" / "cache"
CANDIDATES: dict[str, str] = {}


# ------------------------------------------------------------------------------------------------ the tables
def prior_weights() -> np.ndarray:
    size = np.bincount(FAMILY)
    w = 0.5 / len(size) / size[FAMILY]
    w[STRATEGIES.index("combo_all")] += 0.5
    return w


def correlations(z: np.ndarray, halflife: float = 250):
    """Day by day the matrix of the simulator (own = 0.5): 1 on the diagonal, half the correlation elsewhere."""
    T, N = z.shape
    q, ab, aa, n = 0.5 ** (1 / halflife), np.zeros((N, N)), np.zeros((N, N)), np.zeros((N, N))
    for t in range(T):
        ok = np.isfinite(z[t])
        v = np.clip(np.where(ok, z[t], 0.0), -4, 4)
        both = np.outer(ok, ok)
        ab = np.where(both, q * ab + np.outer(v, v), ab)
        aa = np.where(both, q * aa + (v**2)[:, None], aa)
        n += both
        den = np.sqrt(aa * aa.T)
        M = 0.5 * np.where((n >= 60) & (den > 0), ab / np.where(den > 0, den, 1.0), 0.0)
        np.fill_diagonal(M, 1.0)
        yield t, M


def to_forecast(P: np.ndarray, d: dict) -> np.ndarray:
    """Positions in units of risk -> the forecasts that make the league's simulator take these positions."""
    out = np.full(P.shape, np.nan)
    for t in range(len(P)):
        who = np.flatnonzero(d["live"][t] == 1)
        if len(who):
            out[t, who] = d["M"][t][np.ix_(who, who)] @ P[t, who] * len(who) ** 0.5
    s, n = np.nancumsum(np.nansum(np.abs(out), 1)), np.cumsum(np.isfinite(out).sum(1))
    k = np.where((n >= 500) & (s > 0), 10 * n / np.where(s > 0, s, 1), np.nan)
    return np.clip(out * k[:, None], -20, 20)


def _z(x: np.ndarray, need: int = 500) -> np.ndarray:
    """Distance from the average of all earlier days in their standard deviations, -3 .. 3; missing = 0."""
    s = pd.Series(x)
    return ((s - s.expanding(need).mean()) / s.expanding(need).std()).clip(-3, 3).fillna(0.0).to_numpy()


GAUGES = ["vix", "slope", "slope_change", "yield_change", "dollar", "credit", "stock_trend", "stock_bond", "wildness", "together", "commodities", "curve_vix"]


def gauges(p: dict, z: np.ndarray, sig: np.ndarray) -> np.ndarray:
    """Twelve numbers about the state of the world at the close of each day (names in GAUGES)."""
    col = {s: j for j, s in enumerate(p["sym"])}
    px = lambda s: pd.Series(p["price"][:, col[s]]).where(pd.Series(p["ok"][:, col[s]]).cumsum() > 0) if s in col else pd.Series(np.full(len(z), np.nan))
    zz = pd.DataFrame(np.where(np.isfinite(z), z, np.nan))
    run = lambda s, n: zz[col[s]].fillna(0).rolling(n).sum() / n**0.5 if s in col else pd.Series(np.full(len(z), np.nan))
    core = [j for j, c in enumerate(p["cls"]) if c not in ("GAUGE", "VOL")]
    goods = [j for j, c in enumerate(p["cls"]) if c not in ("GAUGE", "VOL", "EQUITY", "EQUITIES", "STOCKS", "RATES", "BONDS", "FX")]
    slope = px("_TNX") - px("_IRX")
    fast = (zz[core] ** 2).ewm(span=20, min_periods=20).mean().mean(axis=1)
    mean = zz[core].mean(axis=1).fillna(0)
    es, zn = zz[col["ES"]].fillna(0), zz[col["ZN"]].fillna(0)
    vix, real = np.log(px("_VIX")), np.log(pd.Series(sig[:, col["_SPX"]] if "_SPX" in col else sig[:, col["ES"]]) / px("_SPX" if "_SPX" in col else "ES") * 1587)
    x = [vix.fillna(real), slope, slope - slope.shift(126), px("_FVX") - px("_FVX").shift(126), run("_DX", 126), run("_HYG", 126) - run("_IEF", 126), run("ES", 252),
         (es * zn).ewm(span=126).mean() / np.sqrt((es**2).ewm(span=126).mean() * (zn**2).ewm(span=126).mean() + 1e-12), np.log(fast),
         (mean**2).ewm(span=63).mean() / ((zz[core] ** 2).ewm(span=63).mean().mean(axis=1) + 1e-12), zz[goods].fillna(0).rolling(126).sum().mean(axis=1), vix - np.log(px("_VIX3M"))]
    return np.column_stack([_z(np.asarray(v, float)) for v in x])


def tables(end: str = DEV_END) -> dict:
    """Everything a learner may look at, made by the engine from the panel as lab.prices() gives it (so that the junk of a peek test gets here too)."""
    p = load_panel(lab._stem(end))
    for k, v in lab.prices(end).items():
        p[k] = v.to_numpy(float)
    key = hashlib.sha256(b"".join(np.nan_to_num(p[k], nan=-1e9).tobytes() for k in ("price", "chg", "carry", "ok", "roll")) + " ".join(STRATEGIES).encode()).hexdigest()[:16]
    home = CACHE / key
    home.mkdir(parents=True, exist_ok=True)
    if not (home / "done").is_file():
        save_panel(p, home / "panel")
        nc = [j for j, c in enumerate(p["cls"]) if c not in ("GAUGE", "VOL")]
        save_panel(p | {k: p[k][:, nc] for k in ("price", "chg", "carry", "ok", "roll")} | {k: p[k][nc] for k in ("mult", "tick", "fee", "hs")}
                   | {k: [p[k][j] for j in nc] for k in ("sym", "cls")}, home / "core")
        for k in ("sig", "live", "cumz"):
            engine.run("dump", panel=home / "panel", what=k, out=home / k)
        sig, risk, first = engine.read_table(home / "sig"), 1e7 * 0.1 / 252**0.5, p["dates"][0].strftime("%Y%m%d")

        def one(s: str):
            with tempfile.TemporaryDirectory() as tmp:
                engine.run("dump", panel=home / "panel", what=s, out=f"{tmp}/a", lag=0, buffer=0, cost=0, own=0.5, threads=1, **{"from": first})    # the wish itself
                u = np.nan_to_num(engine.read_table(f"{tmp}/a.held") * p["mult"] * sig / risk)
                engine.run("dump", panel=home / "panel", what=s, out=f"{tmp}/b", threads=1, **LEAGUE, **{"from": first})                              # traded alone
                r = pd.read_csv(f"{tmp}/b.csv")
                return u, r["gross"].to_numpy() * 1e7 / risk, r["cost"].to_numpy() * 1e7 / risk
        with ThreadPoolExecutor(4) as ex:
            got = list(ex.map(one, STRATEGIES))
        np.save(home / "U.npy", np.stack([g[0] for g in got], 1))
        np.savez(home / "alone.npz", gross=np.stack([g[1] for g in got], 1), cost=np.stack([g[2] for g in got], 1))
        engine.run("league", panel=home / "core", agents=OLD, out=home / "old")
        engine.run("arena", panel=home / "core", forecasts=home / "old", agents=OLD, out=home / "old", reps=50)
        (home / "done").write_text("yes")
    d = {"home": str(home), "dates": p["dates"], "sym": p["sym"], "cls": p["cls"], **{k: engine.read_table(home / k) for k in ("sig", "live", "cumz")}}
    T, N = d["sig"].shape
    d["U"] = np.load(home / "U.npy", mmap_mode="r")
    a = np.load(home / "alone.npz")
    d["net"] = a["gross"] - 0.5 * a["cost"]                                     # a member of a team pays about half of what it would pay alone
    last = np.vstack([np.full(N, np.nan), d["sig"][:-1]])
    z = np.clip(np.divide(p["chg"], last, out=np.full((T, N), np.nan), where=np.isfinite(last) & (last > 0)), -8, 8)
    d["z"] = np.where(p["ok"] == 1, z, np.nan)
    d["M"] = [M for _, M in correlations(d["z"])]
    d["state"] = gauges(p, d["z"], d["sig"])
    era = np.select([p["dates"] < "1995-01-01", p["dates"] < "2005-01-01"], [3.0, 2.0], 1.0)[:, None]
    dollar = d["sig"] * p["mult"]
    held = d["live"] == 1
    d["trade"] = np.where(held, era * (p["fee"] + p["hs"] * p["mult"]) / np.where(held, dollar, 1.0), 0.0)      # cost of one unit of risk, in daily risks
    d["rollcost"] = np.where(held, era * (2 * p["fee"] + p["hs"] * p["mult"]) / np.where(held, dollar, 1.0), 0.0)
    # Decided at t, traded at t+1: the profit of the STEP days t+2 .. t+1+STEP, known at t+1+STEP.
    c = np.vstack([np.zeros(N), np.cumsum(p["chg"], 0)])
    rolls = np.vstack([np.zeros(N), np.cumsum(p["roll"], 0)])
    y, k = np.zeros((T, N)), T - 1 - STEP
    y[:k] = np.where(held[:k], (c[2 + STEP:T + 1] - c[2:T + 1 - STEP]) / np.where(held[:k], d["sig"][:k], 1.0), 0.0)
    d["y"] = np.clip(y, -20, 20)
    d["rolls"] = np.zeros((T, N))
    d["rolls"][:k] = rolls[2 + STEP:T + 1] - rolls[2:T + 1 - STEP]
    d["champion"] = np.full((T, N), np.nan)
    x = engine.read_table(home / "old_council_equal.forecast")
    d["champion"][:, [j for j, cl in enumerate(p["cls"]) if cl not in ("GAUGE", "VOL")]] = x
    return d


def folds(dates: pd.DatetimeIndex) -> list[tuple[int, int, int]]:
    """(last row that may be learned from, first row forecast, end)"""
    y = dates.year.to_numpy()
    s = [t for t in range(1, len(y)) if y[t] != y[t - 1] and y[t] >= FIRST]
    return [(t - 1, t, e) for t, e in zip(s, s[1:] + [len(y)])]


def weeks(fit: int, start: int = 756) -> np.ndarray:
    """Rows of the training weeks that are over at the close of row `fit`."""
    t = np.arange(start, fit + 1, STEP)
    return t[t + 1 + STEP <= fit]


# ------------------------------------------------------------------------------------------------ learners that vote on strategies: day x strategy weights
def _votes(A: np.ndarray, b: np.ndarray, w0: np.ndarray, reach: float) -> np.ndarray:
    """max b.w - w'Aw/2 - |w - w0|^2 / (2 reach^2 / S), w >= 0"""
    from scipy.optimize import nnls
    k = len(w0) / reach**2
    L = np.linalg.cholesky(A + k * np.eye(len(w0)))
    return nnls(L.T, np.linalg.solve(L, b + k * w0), maxiter=20 * len(w0))[0]


def _months(d: dict) -> list[tuple[int, int]]:
    m = d["dates"].month.to_numpy()
    s = [t for t in range(1, len(m)) if m[t] != m[t - 1] and d["dates"][t].year >= FIRST]
    return list(zip(s, s[1:] + [len(m)]))


def kelly(d: dict, reach: float = 1.0, years: float = 16.0) -> np.ndarray:
    r, w0, W = d["net"] / 252**0.5, prior_weights(), np.zeros(d["net"].shape)
    q, A, b, t0 = 0.5 ** (1 / (252 * years)), np.zeros((len(w0),) * 2), np.zeros(len(w0)), 0
    for a, e in _months(d):
        for t in range(t0, a - 1):                                               # what the last night's rolls cost is not known yet
            A, b = q * A + np.outer(r[t], r[t]), q * b + r[t]
        t0 = a - 1
        W[a:e] = _votes(A, b, w0, reach)
    return W


def momentum(d: dict, days: int = 252) -> np.ndarray:
    w0, W, r = prior_weights(), np.zeros(d["net"].shape), d["net"]
    for a, e in _months(d):
        x = r[max(0, a - 1 - days):a - 1]
        s = x.mean(0) / np.where(x.std(0) > 0, x.std(0), 1.0) * 252**0.5
        W[a:e] = w0 * np.clip(1 + s, 0, 3)
    return W


HMM_GAUGES = [GAUGES.index(g) for g in ("vix", "slope", "yield_change", "stock_trend", "stock_bond", "wildness")]


def _gauss(x: np.ndarray, m: np.ndarray, C: np.ndarray) -> np.ndarray:
    out = np.empty((len(x), len(m)))
    for k in range(len(m)):
        L = np.linalg.cholesky(C[k])
        u = np.linalg.solve(L, (x - m[k]).T)
        out[:, k] = -0.5 * (u**2).sum(0) - np.log(np.diag(L)).sum()
    return out


def _forward(ll: np.ndarray, Q: np.ndarray, p0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a, c, now = np.empty_like(ll), np.empty(len(ll)), p0
    for t in range(len(ll)):
        v = (now if t == 0 else now @ Q) * np.exp(ll[t] - ll[t].max())
        c[t] = v.sum()
        a[t] = now = v / c[t]
    return a, c


def fit_hmm(x: np.ndarray, K: int, seed: int = 1, rounds: int = 60):
    """Baum-Welch for K Gaussian states with full covariances, started from k-means."""
    from sklearn.cluster import KMeans
    lab_ = KMeans(K, n_init=5, random_state=seed).fit(x).labels_
    D = x.shape[1]
    g = np.eye(K)[lab_]
    Q, p0 = np.full((K, K), 0.02 / (K - 1)) + np.eye(K) * (0.98 - 0.02 / (K - 1)), np.full(K, 1 / K)
    for i in range(rounds + 1):
        n = g.sum(0) + 1e-9
        m = g.T @ x / n[:, None]
        C = np.stack([((x - m[k]).T * g[:, k]) @ (x - m[k]) / n[k] for k in range(K)]) + 0.05 * np.eye(D)
        if i == rounds:
            break
        ll = _gauss(x, m, C)
        a, _ = _forward(ll, Q, p0)
        e, b, xi = np.exp(ll - ll.max(1, keepdims=True)), np.ones(K), np.zeros((K, K))
        g = np.empty_like(a)
        g[-1] = a[-1]
        for t in range(len(x) - 2, -1, -1):
            v = Q * a[t][:, None] * (e[t + 1] * b)[None]
            xi += v / v.sum()
            b = Q @ (e[t + 1] * b)
            b /= b.sum()
            g[t] = a[t] * b / (a[t] @ b)
        Q = (xi + 5 * np.eye(K) + 0.1) / (xi + 5 * np.eye(K) + 0.1).sum(1, keepdims=True)
        p0 = g[0]
    return m, C, Q, p0


def regimes(d: dict, K: int = 3, kind: str = "hmm", reach: float = 1.0, seed: int = 1) -> np.ndarray:
    """Votes per state of the world, pulled to the common votes; the state is known only as a probability, from the past alone."""
    r, w0, W = d["net"] / 252**0.5, prior_weights(), np.zeros(d["net"].shape)
    x = d["state"][:, HMM_GAUGES]
    grid = np.arange(756, len(x), STEP)
    for fit, a, e in folds(d["dates"]):
        tr, now = grid[grid <= fit], grid[grid < e]
        if kind == "hmm":
            m, C, Q, p0 = fit_hmm(x[tr], K, seed)
            pr = _forward(_gauss(x[now], m, C), Q, p0)[0]
        else:
            from sklearn.cluster import KMeans
            pr = np.eye(K)[KMeans(K, n_init=5, random_state=seed).fit(x[tr]).predict(x[now])]
        day = np.zeros((e, K))                                                  # probability of the last finished week
        idx = np.searchsorted(now, np.arange(e), side="right") - 1
        day[idx >= 0] = pr[idx[idx >= 0]]
        R = r[2:fit]                                                            # profit of day t+2 belongs to the state of day t
        common = _votes(R.T @ R, R.sum(0), w0, reach)
        w = np.stack([_votes((R.T * day[:fit - 2, k]) @ R, day[:fit - 2, k] @ R, common, reach / K**0.5) for k in range(K)])
        W[a:e] = day[a:e] @ w
    return W


# ------------------------------------------------------------------------------------------------ learners trained on the profit of the whole book
def _book(P, y, trade, rolls):
    """Weekly profit after costs of positions P (weeks x markets, torch), in units of a week's risk."""
    import torch
    g = (P * y).sum(1)
    c = (torch.diff(P, dim=0, prepend=torch.zeros_like(P[:1])).abs() * trade).sum(1) + (P.abs() * rolls).sum(1)
    return (g - 0.7 * c) / STEP**0.5                                            # the no-trade zones save about a third


def _goal(r, worst: float, block: int = 26):
    """Sharpe ratio a year, plus `worst` times a soft average of the worst half-years."""
    import torch
    s = r.mean() / (r.std() + 1e-6) * 52**0.5 * 0.98
    if not worst:
        return s
    n = len(r) // block
    m = r[-n * block:].reshape(n, block).mean(1) / (r.std() + 1e-6) * 52**0.5
    return s + worst * (torch.softmax(-m, 0) * m).sum()


def _train(job):
    """One learner, one year, one seed. Returns the weights or positions of the new year."""
    import torch
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    kind, home, (fit, a, e), seed, o = job
    f = np.load(Path(home) / "deep.npz", mmap_mode=None)
    torch.manual_seed(1000 * seed + fit)
    T = lambda k, i: torch.from_numpy(np.ascontiguousarray(f[k][i]))
    tr = weeks(fit)
    y, trade, rolls, state = T("y", tr), T("trade", tr), T("rolls", tr) * T("rollcost", tr), T("state", tr)
    new = np.arange(a, e)
    nf, w0 = len(FAMILIES), torch.from_numpy(prior_weights())
    share = torch.zeros(nf).index_add(0, torch.from_numpy(FAMILY), w0)
    K = state.shape[1]
    P = torch.nn.Parameter

    if kind == "linear":
        U = torch.from_numpy(np.load(Path(home) / "U.npy", mmap_mode="r")[tr])
        s, B = P(torch.zeros(len(w0))), P(torch.zeros(len(w0), K))
        par, wt = [s, B], lambda z: w0 * torch.relu(1 + s + z @ B.T)
        out = lambda: torch.einsum("ts,tsj->tj", wt(state), U)
        pen = lambda: o["penalty"] * ((s**2).mean() + 3 * (B**2).sum(1).mean()) * 200 / len(tr) ** 0.5 / 10
        final, steps, rate = lambda: wt(T("state", new)), 150, 0.02
    else:
        F = T("F", tr)                                                          # weeks x families x markets, each family at its share of w0
        live = T("live", tr)
        if kind == "net":
            h = o.get("hidden", 16)
            l1, l2 = torch.nn.Linear(K, h), torch.nn.Linear(h, nf)
            torch.nn.init.zeros_(l2.weight), torch.nn.init.zeros_(l2.bias)
            par, drop = [*l1.parameters(), *l2.parameters()], torch.nn.Dropout(0.3)
            gate = lambda z: torch.exp(torch.clamp(l2(drop(torch.tanh(l1(z)))), -2, 2))
            out = lambda: (gate(state)[:, :, None] * F).sum(1)
            final = lambda: gate(T("state", new))
        elif kind == "seq":
            g, l2 = torch.nn.GRU(K + nf, 16), torch.nn.Linear(16, nf)
            torch.nn.init.zeros_(l2.weight), torch.nn.init.zeros_(l2.bias)
            par, drop = [*g.parameters(), *l2.parameters()], torch.nn.Dropout(0.3)
            seqi = lambda i: torch.cat([T("state", i), T("famweek", i)], 1)[:, None]
            x = seqi(tr)
            gate = lambda x_: torch.exp(torch.clamp(l2(drop(g(x_)[0][:, 0])), -2, 2))
            out = lambda: (gate(x)[:, :, None] * F).sum(1)

            def final():
                grid = np.arange(756, e, STEP)                                  # weekly steps; a day uses the last finished one
                v = gate(seqi(grid))
                return v[torch.from_numpy(np.searchsorted(grid, new, side="right") - 1)]
        else:                                                                   # attention among the markets
            D = 16
            emb, ctx = torch.nn.Linear(nf + 2, D), torch.nn.Linear(K, D)
            q, k_, v_, l2 = torch.nn.Linear(D, D), torch.nn.Linear(D, D), torch.nn.Linear(D, D), torch.nn.Linear(2 * D, nf)
            torch.nn.init.zeros_(l2.weight), torch.nn.init.zeros_(l2.bias)
            par, drop = [p for m in (emb, ctx, q, k_, v_, l2) for p in m.parameters()], torch.nn.Dropout(0.3)

            def gate(F_, m_, z_, live_):
                tok = torch.tanh(emb(torch.cat([F_.transpose(1, 2) / share, m_], 2))) + torch.tanh(ctx(z_))[:, None]
                s_ = (q(tok) @ k_(tok).transpose(1, 2)) / D**0.5
                at = torch.softmax(s_.masked_fill(live_[:, None] == 0, -1e9), 2)
                return torch.exp(torch.clamp(l2(drop(torch.cat([tok, torch.tanh(at @ v_(tok))], 2))), -2, 2)).transpose(1, 2)
            mk = T("market", tr)
            out = lambda: (gate(F, mk, state, live) * F).sum(1)
            final = lambda: (gate(T("F", new), T("market", new), T("state", new), T("live", new)) * T("F", new)).sum(1)
        pen, steps, rate = lambda: 0.0, o.get("steps", 120), 0.003
    opt = torch.optim.AdamW(par, lr=rate, weight_decay=0.0 if kind == "linear" else 0.01)
    n = len(tr)
    rng = np.random.default_rng(1000 * seed + fit)
    for i in range(steps):
        r = _book(out(), y, trade, rolls)
        if kind != "linear":                                                    # every step sees another two thirds of the half-years
            keep = np.repeat(rng.random(n // 26 + 1) < 0.67, 26)[:n]
            r = r[torch.from_numpy(np.flatnonzero(keep))] if keep.sum() > 104 else r
        loss = pen() - _goal(r, o.get("worst", 0.0))
        opt.zero_grad()
        loss.backward()
        opt.step()
    if kind != "linear":
        drop.eval()
    with torch.no_grad():
        return kind, a, e, seed, final().numpy()


def _trees(job):
    """Boosted trees for one year: the average move of the days ahead, seen from the position of every family and the gauges."""
    from sklearn.ensemble import HistGradientBoostingRegressor as H
    from threadpoolctl import threadpool_limits
    kind, home, (fit, a, e), seed, o = job
    f = np.load(Path(home) / "deep.npz")
    share = np.bincount(FAMILY, prior_weights())
    F, state, market, live, cz = f["F"], f["state"], f["market"], f["live"], f["cumz"]
    N = F.shape[2]

    def rows(t):
        x = np.concatenate([np.swapaxes(F[t], 1, 2) / share, market[t], np.repeat(state[t][:, None], N, 1)], 2)
        return x.reshape(-1, x.shape[2])
    nf, new = len(FAMILIES), np.arange(a, e)
    ask, total = rows(new), 0.0
    flip = np.r_[-np.ones(nf), np.ones(market.shape[2] + state.shape[1])]
    with threadpool_limits(1):
        for h in ((5, 21, 63) if kind == "boost" else (21,)):
            tr = np.arange(756 + seed % STEP, fit - h, STEP)                     # finished at t + 1 + h <= fit
            Y = np.nan_to_num((cz[tr + 1 + h] - cz[tr + 1]) / h**0.5)
            ok = (live[tr] == 1).ravel()
            X, Y = rows(tr)[ok], np.clip(Y, -4, 4).ravel()[ok]
            w = np.repeat(1 / np.maximum((live[tr] == 1).sum(1), 1), N)[ok]
            X, Y, w = np.vstack([X, X * flip]), np.r_[Y, -Y], np.r_[w, w]        # every example also in the mirror: nobody learns "bonds always rise"
            same = dict(max_iter=80, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=2000, l2_regularization=100.0, max_features=0.3, early_stopping=False, random_state=seed)
            if kind == "boost":
                m = H(monotonic_cst=[1] * nf + [0] * (len(flip) - nf), **same).fit(X, Y, sample_weight=w)
                total = total + (m.predict(ask) - m.predict(ask * flip)) / 2
            else:
                q = [H(loss="quantile", quantile=v, **same).fit(X, Y, sample_weight=w) for v in (0.1, 0.5, 0.9)]
                lo, mid, hi = (m.predict(ask) for m in q)
                l2, m2, h2 = (m.predict(ask * flip) for m in q)
                lo, mid, hi = (lo - h2) / 2, (mid - m2) / 2, (hi - l2) / 2
                total = (lo + mid + hi) / 3 / np.maximum(hi - lo, 0.5)
    return kind, a, e, seed, np.where(live[new] == 1, total.reshape(len(new), N), 0.0)


def _deep_inputs(d: dict) -> None:
    f = Path(d["home"]) / "deep.npz"
    if f.is_file():
        return
    w0, nf = prior_weights(), len(FAMILIES)
    F = np.stack([np.einsum("s,tsj->tj", w0[FAMILY == k], d["U"][:, FAMILY == k]) for k in range(nf)], 1)
    now = pd.DataFrame(d["z"] ** 2)
    vol = np.log(now.ewm(span=20, min_periods=20).mean() / now.ewm(span=250, min_periods=60).mean()).clip(-2, 2).fillna(0).to_numpy()
    big = np.clip(pd.DataFrame(d["z"]).fillna(0).ewm(span=5).mean().abs().to_numpy(), 0, 3)
    fam = np.stack([d["net"][:, FAMILY == k].mean(1) for k in range(nf)], 1)
    famweek = np.zeros_like(fam)
    c = np.cumsum(fam, 0)
    famweek[STEP + 1:] = np.clip((c[STEP:-1] - c[:-STEP - 1]) / STEP**0.5, -4, 4)   # the last finished days, without today
    part = f.with_name(f"deep{os.getpid()}.npz")
    np.savez(part, F=F, y=d["y"], trade=d["trade"], rolls=d["rolls"], rollcost=d["rollcost"], state=d["state"], live=d["live"], cumz=np.nan_to_num(d["cumz"]),
             market=np.stack([vol, big], 2), famweek=famweek)
    part.rename(f)


def _run_jobs(d: dict, fn, kind: str, seeds: list[int], o: dict) -> dict[int, np.ndarray]:
    _deep_inputs(d)
    jobs = [(kind, d["home"], f, s, o) for s in seeds for f in reversed(folds(d["dates"]))]
    out = {}
    import multiprocessing as mp
    with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn")) as ex:
        for _, a, e, s, x in ex.map(fn, jobs):
            out.setdefault(s, {})[a] = x
    T = len(d["dates"])
    res = {}
    for s, parts in out.items():
        z = np.zeros((T,) + next(iter(parts.values())).shape[1:])
        for a, x in parts.items():
            z[a:a + len(x)] = x
        res[s] = z
    return res


# ------------------------------------------------------------------------------------------------ positions
def _hold(d: dict, W: np.ndarray) -> np.ndarray:
    """Day x strategy weights -> positions."""
    return np.einsum("ts,tsj->tj", W, d["U"])


def _level(P: np.ndarray, d: dict) -> np.ndarray:
    """The same average volatility for everybody, with what was known: a year's average, by the profits of the positions themselves."""
    r = np.zeros(len(P))
    r[2:] = np.nansum(P[:-2] * np.nan_to_num(d["z"][2:]), 1)
    v = pd.Series(np.where(np.abs(P).sum(1) > 0, r**2, np.nan)).ewm(halflife=126, min_periods=40, ignore_na=True).mean().ffill().bfill(limit=60).to_numpy()
    v = np.where(np.isfinite(v), v, 1.0)
    first = np.flatnonzero(np.abs(P).sum(1) > 0)
    if len(first):                                                              # before 40 days are known: as it is
        v[:first[0] + 45] = 1.0
    return P / np.sqrt(np.maximum(v, 1e-4))[:, None]


def spec() -> dict[str, tuple]:
    """name -> (group, settings): all variants of the first list."""
    return {"equal": ("fixed", {}), "prior": ("fixed", {}),
            "kelly": ("votes", {"reach": 1.0}), "kelly_half": ("votes", {"reach": 0.5}), "kelly_double": ("votes", {"reach": 2.0}),
            "momentum": ("votes", {"days": 252}), "momentum_half": ("votes", {"days": 126}), "momentum_double": ("votes", {"days": 504}),
            "hmm": ("votes", {"K": 3}), "hmm_2": ("votes", {"K": 2}), "hmm_4": ("votes", {"K": 4}), "cluster": ("votes", {"K": 5, "kind": "kmeans"}),
            "linear": ("weights", {"penalty": 1.0}), "linear_half": ("weights", {"penalty": 0.5}), "linear_double": ("weights", {"penalty": 2.0}),
            "net": ("gates", {"worst": 1.0}), "net_plain": ("gates", {"worst": 0.0}), "net_double": ("gates", {"worst": 2.0}),
            "seq": ("gates", {}), "attention": ("positions", {}), "boost": ("trees", {}), "quantile": ("trees", {})}


TEN = ["kelly", "momentum", "hmm", "cluster", "linear", "net", "seq", "attention", "boost", "quantile"]
SEEDS = {"linear": 1, "net": 4, "seq": 4, "attention": 3, "boost": 2, "quantile": 2}


def positions(d: dict, name: str, shift: int = 0) -> np.ndarray:
    """Positions of one variant (kept on disk). shift: other random numbers."""
    f = Path(d["home"]) / f"P_{name}_{shift}.npy"
    if f.is_file():
        return np.load(f)
    group, o = spec()[name]
    base = name.split("_")[0]
    w0 = prior_weights()
    seeds = [1 + shift + i for i in range(SEEDS.get(base, 1))]
    if group == "fixed":
        w = w0 if name == "prior" else 1 / np.bincount(FAMILY)[FAMILY] / len(FAMILIES)
        P = _hold(d, np.broadcast_to(w, (len(d["U"]), len(w))))
    elif group == "votes":
        W = kelly(d, **o) if base == "kelly" else momentum(d, **o) if base == "momentum" else regimes(d, seed=1 + shift, **o)
        P = _hold(d, W)
    elif group == "weights":
        P = _hold(d, np.mean(list(_run_jobs(d, _train, base, seeds, o).values()), 0))
    elif group in ("gates", "positions"):
        x = np.mean(list(_run_jobs(d, _train, base, seeds, o).values()), 0)
        P = x if group == "positions" else np.einsum("tf,tfj->tj", x, np.load(Path(d["home"]) / "deep.npz")["F"])
    else:
        x = np.mean(list(_run_jobs(d, _trees, base, seeds, o).values()), 0)
        size = pd.Series(np.abs(x).sum(1)).replace(0, np.nan).expanding(1).mean().to_numpy()[:, None]      # its own usual size so far
        f_ = np.where(np.isfinite(size), x / np.where(np.isfinite(size), size, 1), 0.0)
        for t in np.flatnonzero(np.abs(f_).sum(1) > 0):
            who = np.flatnonzero(d["live"][t] == 1)
            f_[t, who] = np.linalg.solve(d["M"][t][np.ix_(who, who)], f_[t, who])
        P = _level(f_, d) / 2 + _level(positions(d, "prior"), d) / 2
    np.save(f, P)
    return P


def online(d: dict, members: list[str], eta: float = 2.0) -> np.ndarray:
    """Fixed share among the members by their own profit after costs, every month (Herbster, Warmuth 1998)."""
    Ps = [_level(positions(d, m), d) for m in members]
    r = []
    for P in Ps:
        x = np.zeros(len(P))
        move = np.abs(np.diff(P, axis=0, prepend=0)) * d["trade"]
        x[2:] = np.nansum(P[:-2] * np.nan_to_num(d["z"][2:]), 1) - 0.5 * move[:-2].sum(1)
        r.append(x / 252**0.5)
    r, w, out = np.array(r).T, np.full(len(members), 1 / len(members)), np.zeros_like(Ps[0])
    last = None
    for a, e in _months(d):
        if last is not None:
            x = r[last:a - 1]
            w = w * np.exp(eta * (x.sum(0) - (x**2).sum(0) / 2))
            w = (1 - 1 / 60) * w / w.sum() + 1 / 60 / len(w)
        last = a - 1
        out[a:e] = sum(wk * P[a:e] for wk, P in zip(w, Ps))
    return out


def wishes(d: dict) -> np.ndarray:
    """The champion's positions in units of risk: its forecasts through the sizing equations."""
    f, P = np.nan_to_num(d["champion"]) / 10, np.zeros(d["champion"].shape)
    for t in np.flatnonzero(np.isfinite(d["champion"]).any(1)):
        who = np.flatnonzero(np.isfinite(d["champion"][t]) & (d["live"][t] == 1))
        if len(who):
            P[t, who] = np.linalg.solve(d["M"][t][np.ix_(who, who)], f[t, who]) / len(who) ** 0.5
    return _level(P, d)


def patient(P: np.ndarray, d: dict, span: float) -> np.ndarray:
    return pd.DataFrame(P).ewm(span=span, adjust=False).mean().to_numpy() * (d["live"] == 1)


def calm(P: np.ndarray, d: dict, halflife: float) -> np.ndarray:
    r = np.zeros(len(P))
    r[2:] = np.nansum(P[:-2] * np.nan_to_num(d["z"][2:]), 1)
    v = [pd.Series(r**2).ewm(halflife=h, min_periods=60).mean().to_numpy() for h in (126, halflife)]
    k = np.sqrt(np.divide(v[0], v[1], out=np.ones(len(P)), where=np.nan_to_num(v[1]) > 0))
    return P * np.clip(np.nan_to_num(k, nan=1.0), 0.5, 1.5)[:, None]


def satellite(P: np.ndarray, d: dict, size: float) -> np.ndarray:
    cross = [k for k, n in enumerate(FAMILIES) if n in ("spreads", "stat arb", "lead-lag", "hedge", "volatility", "boom and bust", "flow")]
    w = np.where(np.isin(FAMILY, cross), 1 / np.bincount(FAMILY)[FAMILY] / len(cross), 0.0)
    Q = _hold(d, np.broadcast_to(w, (len(P), len(w))))
    C = np.stack(d["M"]) * 2 - np.eye(P.shape[1])                                # the correlations themselves
    CP = np.einsum("tij,tj->ti", C, P)
    own = (P * CP).sum(1)
    beta = np.divide((Q * CP).sum(1), own, out=np.zeros(len(P)), where=own > 1e-9)
    return P + size * _level(Q - beta[:, None] * P, d)


def marginal(P: np.ndarray, d: dict, reach: float, years: float = 16.0) -> np.ndarray:
    r, w0, W = d["net"] / 252**0.5, 0.2 / np.bincount(FAMILY)[FAMILY] / len(FAMILIES), np.zeros(d["net"].shape)
    c = np.zeros(len(P))
    c[2:] = np.nansum(P[:-2] * np.nan_to_num(d["z"][2:]), 1) / 252**0.5
    q, A, b, t0 = 0.5 ** (1 / (252 * years)), np.zeros((len(w0),) * 2), np.zeros(len(w0)), int(np.flatnonzero(c)[0])
    for a, e in _months(d):
        for t in range(t0, a - 1):
            A, b = q * A + np.outer(r[t], r[t]), q * b + r[t] - r[t] * c[t]      # growth of champion and votes together: profit minus common risk
        t0 = max(t0, a - 1)
        W[a:e] = _votes(A, b, w0, reach)
    return P + _hold(d, W)


def second(d: dict) -> dict[str, np.ndarray]:
    P = wishes(d)
    out = {f"patient{n}": patient(P, d, x) for n, x in (("", 10), ("_half", 5), ("_double", 20))}
    out |= {f"calm{n}": calm(P, d, x) for n, x in (("", 20), ("_half", 10), ("_double", 40))}
    out |= {f"satellite{n}": satellite(P, d, x) for n, x in (("", 0.3), ("_half", 0.15), ("_double", 0.6))}
    out |= {f"marginal{n}": marginal(P, d, x) for n, x in (("", 0.5), ("_half", 0.25), ("_double", 1.0))}
    return out | {"second": patient(calm(satellite(P, d, 0.3), d, 20), d, 10)}


def forecasts(end: str = DEV_END, shift: int = 0, names: list[str] | None = None) -> tuple[dict, dict[str, np.ndarray]]:
    """The table every variant hands to the simulator."""
    d = tables(end)
    f = {n: to_forecast(positions(d, n, shift), d) for n in names or spec()}
    if names is None or set(TEN) <= set(names):
        for n, eta in (("online", 2.0), ("online_half", 1.0), ("online_double", 4.0)):
            f[n] = to_forecast(online(d, TEN + ["prior"], eta), d)
        f["council"] = np.nanmean([f[n] for n in TEN], 0)
        f["both"] = np.where(np.isfinite(d["champion"]), (d["champion"] + f["council"]) / 2, f["council"])
        f |= {n: to_forecast(P, d) for n, P in second(d).items()}
    f["champion"] = d["champion"]
    return d, f


def trade(f: np.ndarray, d: dict, end: str = DEV_END, column: str = "net") -> pd.Series:
    return lab.futures(pd.DataFrame(f, index=d["dates"], columns=d["sym"]), end, direct=False, start=f"{FIRST}-01-01", **LEAGUE)[column]


def run(end: str = DEV_END) -> pd.DataFrame:
    lab.guard(end)
    d, f = forecasts(end)
    with ThreadPoolExecutor(4) as ex:
        return pd.concat(dict(zip(f, ex.map(lambda x: trade(x, d, end), f.values()))), axis=1)


# ------------------------------------------------------------------------------------------------ against the champion
def difference(a: pd.Series, b: pd.Series, draws: int = 2000, block: int = 20) -> tuple[float, float, float]:
    """Sharpe ratio of a minus that of b, and its 95% range (the same days drawn in blocks for both)."""
    x, rng = np.column_stack([a, b]), np.random.default_rng(12)
    T, year = len(x), 252**0.5
    s = lambda v: (v[:, 0].mean() / v[:, 0].std() - v[:, 1].mean() / v[:, 1].std()) * year
    out = np.empty(draws)
    for i in range(draws):
        new = rng.random(T) < 1 / block
        new[0] = True
        first = np.maximum.accumulate(np.where(new, np.arange(T), 0))
        out[i] = s(x[(rng.integers(0, T, T)[first] + np.arange(T) - first) % T])
    return s(x), float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))


def sharpe(x: pd.Series) -> float:
    return float(x.mean() / x.std() * 252**0.5)


def compare(r: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for n in r:
        x, c = r[n], r["champion"]
        eq = x.cumsum()
        dif = [difference(x.loc[s], c.loc[s]) if n != "champion" else (0.0, 0.0, 0.0) for s in (slice(None, "2012"), slice("2013", None), slice(None))]
        rows[n] = {"1990-2012": sharpe(x[:"2012"]), "2013-2018": sharpe(x["2013":]), "all": sharpe(x), "worst fall": (eq.cummax().clip(lower=0) - eq).max(), "correlation": x.corr(c),
                   "gain 1": dif[0][0], "gain 2": dif[1][0], "gain": dif[2][0], "low": dif[2][1], "high": dif[2][2]}
    return pd.DataFrame(rows).T


LOOK = ["both", "council", "quantile", "boost", "net", "satellite", "champion"]        # who is attacked


def attack(end: str = DEV_END) -> pd.DataFrame:
    """Sharpe ratios of the leaders when life is harder."""
    d, f = forecasts(end)
    f = {n: f[n] for n in LOOK}
    rows = {}
    for title, dial in (("as it is", {}), ("cost x2", {"cost": 2.0}), ("a day later", {"delay": 1}), ("both", {"cost": 2.0, "delay": 1})):
        with lab.stressed(**dial):
            rows[title] = {n: sharpe(trade(x, d, end)) for n, x in f.items()}
    r = {n: trade(x, d, end) for n, x in f.items()}
    rows["without its best year"] = {n: sharpe(x[x.index.year != x.groupby(x.index.year).sum().idxmax()]) for n, x in r.items()}
    worst = {n: [] for n in f}
    for g in sorted(set(d["cls"]) - {"GAUGE", "VOL"}):
        out = np.array([c == g for c in d["cls"]])
        for n, x in f.items():
            worst[n].append(sharpe(trade(np.where(out, np.nan, x), d, end)))
    rows["without its best group"] = {n: min(v) for n, v in worst.items()}
    return pd.DataFrame(rows).T


def seeds(shifts=(100, 200), end: str = DEV_END) -> pd.DataFrame:
    """The learners that use random numbers, with others."""
    names, out = ["hmm", "net", "boost", "quantile"], {}
    for s in (0, *shifts):
        d, f = forecasts(end, s, names)
        out[s] = {n: sharpe(trade(f[n], d, end)) for n in names}
    return pd.DataFrame(out).T


def arena(end: str = DEV_END) -> str:
    """Duels in the C++ arena: the leaders against the champion, the network and the classic mix."""
    d, f = forecasts(end)
    home = Path(d["home"])
    nc = [j for j, c in enumerate(d["cls"]) if c not in ("GAUGE", "VOL")]
    tail = (home / "old_mlp.forecast").read_bytes()[8 + 8 * len(d["dates"]) * len(nc):]                  # fingerprint of the panel and the training words
    for n in LOOK:
        engine.write_table(home / f"duel_{n}.forecast", f[n][:, nc])
        with open(home / f"duel_{n}.forecast", "ab") as h:
            h.write(tail)
    for n in ("human_mix", "mlp"):
        (home / f"duel_{n}.forecast").write_bytes((home / f"old_{n}.forecast").read_bytes())
    return engine.run("arena", panel=home / "core", forecasts=home / "duel", agents=",".join(["human_mix", "mlp", *LOOK]), out=home / "duel")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what == "attack":
        print(attack().round(2).to_string())
    elif what == "seeds":
        print(seeds().round(3).to_string())
    elif what == "arena":
        print(arena())
    elif what == "compare":
        print(compare(run()).round(2).to_string())
    else:
        lab.finish("learners", run(), CANDIDATES)
