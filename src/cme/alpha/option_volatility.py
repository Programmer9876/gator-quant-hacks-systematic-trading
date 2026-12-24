"""
option_volatility.py -- volatility as an asset, without a bet on direction.

    python -m src.cme.alpha.option_volatility           # -> results/cme/alpha/option_volatility.csv and the verdict

The question everywhere: is the volatility that is being paid for (options, VIX futures) dear or cheap against a forecast of the volatility that will come?
The forecasts (FORECASTS) are HAR, HAR with the VIX, an exponential average and GARCH, each fitted again and again on the past only, and their average.

FIRST LIST (written before any result was seen; every line is traded as it stands, a loser is not turned around)
 A. The VIX future (second month), hedged with the E-mini S&P by their correlation of the last half year. Sold when it is dearer than the VIX that
    is to be expected 30 trading days later, bought when cheaper; the size grows with the gap, up to 20%.
      vx_short           always sold: the plain premium, the thing the others must beat
      vx_<forecast>      expected VIX from the past link with VIX, its average and that forecast; vx_avg uses the average forecast
      vx_ar              the same without any forecast of realised volatility
      vx_avg_h15, _h60   vx_avg with half and double the horizon
      vx_avg_sell, _buy  only one side of vx_avg
      vx_avg_plain       vx_avg without the hedge: shows how much of it is stocks
      vx_basis           sold when it is above the VIX index, bought when below (Simon and Campasano)
      vx_forward         against the forward volatility between one and three months that VIX and VIX3M imply: the future belongs below it
                         (convexity), so it is dear when the gap is smaller than usual
      vx_volofvol        sold when VVIX is high against the volatility the VIX has really shown, bought when low
 B. Term structure of volatility in funds, 2011 on: short VIXY (one to two months) against long VIXM (four to seven months), beta neutral, set weekly.
      term_always        all the time            term_ts   only when VIX is below VIX3M            term_flip   the other way round when above
 C. Options with real quotes, delta hedged daily, for SPY, QQQ and IWM (needs the chain files; without them these columns are missing and it is said).
      <fund>_rich        straddle of 30 days sold while implied is more than 10% above the average forecast
      <fund>_both        the same, and bought while implied is below the forecast
      <fund>_rich90      <fund>_rich with 90 days
      <fund>_strip       a strip of options with weights 1/K^2 (a variance swap), sold while rich
      <fund>_fwd         30 days sold against 90 days bought while the 30-day premium is the larger one, turned round while it is not
      <fund>_skew        put skew sold (put of 25 delta against call of 25 delta) while it is steeper than in 70% of the last year
      <fund>_weekend     a two-week straddle sold from the last close of the week to the first of the next
      rel_qqq_spy, rel_iwm_spy, rel_iwm_qqq    straddle sold in the fund with the larger premium, bought in the other one, against the usual gap

SECOND LIST (written after the first results of parts A and B: the timed VIX rules earned, mostly before 2013; the forecasts hardly differ)
      vx_avg_w5, _w20    vx_avg with full size already at half / only at double the gap
      vx_avg_week        decided once a week: costs took a fifth of the profit
      vx_avg_halfhedge   half the hedge in the E-mini
      vx_avg_floor       smaller in proportion when the VIX is below its median so far: a future that sleeps can jump the most
      vx_blend           the average of the positions of vx_avg, vx_basis and vx_forward
      vx_realised        against the average forecast of realised volatility itself, compared with the usual gap
      vx_realised_w5, _w20   added after the results of the second list, only as neighbours of vx_realised: full size at half and at double the gap

Costs: futures and options as in the simulators; the volatility funds pay 4% a year for borrowed shares instead of 1%.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter

from src.cme import alpha_lab as lab
from src.cme.data import DEV_END

CANDIDATES: dict[str, str] = {
    "vx_avg": "second VIX future against the VIX expected in 30 trading days (past link with VIX, its averages and the mean of four volatility forecasts): sold when dearer, "
              "bought when cheaper, full size at 20%, hedged with the E-mini by their correlation of 126 days",
    "vx_realised": "second VIX future against the mean of four forecasts of realised volatility for 21 days: sold when the gap is above its median so far, bought when below, same hedge",
}
FORECASTS = ("har", "harvix", "ewma", "garch")
FUNDS = ("SPY", "QQQ", "IWM")
MONTH, REFIT, WARM = 21, 21, 750


# ------------------------------------------------------------------------------------------------ forecasts, from the past only
def day_variance(d: pd.DataFrame) -> pd.Series:
    """Variance of one day: the night squared, plus what high, low, open and close say about the day (Garman and Klass)."""
    hl, co = np.log(d["high"] / d["low"]), np.log(d["close"] / d["open"])
    night = np.log(d["open"] / d["close"].shift())
    gk = (0.5 * hl**2 - (2 * np.log(2) - 1) * co**2).clip(lower=0)
    return (night**2 + gk).fillna(gk).clip(lower=1e-7)


def rolling_fit(X: pd.DataFrame, y: pd.Series, horizon: int, smear: bool = True) -> pd.Series:
    """Forecast of exp(y) for each day by least squares on all days whose outcome was known; y[t] is known at t + horizon. Fitted again every REFIT days."""
    Z, v = np.column_stack([np.ones(len(X)), X.to_numpy(float)]), y.to_numpy(float)
    good = np.isfinite(Z).all(1)
    out = np.full(len(X), np.nan)
    if good.sum() <= WARM + horizon:
        return pd.Series(out, X.index)
    for t in range(int(np.flatnonzero(good)[0]) + WARM + horizon, len(X), REFIT):
        use = np.flatnonzero(good[:t - horizon + 1] & np.isfinite(v[:t - horizon + 1]))
        b = np.linalg.lstsq(Z[use], v[use], rcond=None)[0]
        rest = (v[use] - Z[use] @ b).var() / 2 if smear else 0.0
        out[t:t + REFIT] = np.exp(Z[t:t + REFIT] @ b + rest)
    return pd.Series(out, X.index).where(good)


def garch(r: pd.Series, horizon: int) -> pd.Series:
    """Mean variance of the next `horizon` days by GARCH(1,1) around the long mean, fitted once a year on all days before."""
    x2, out = np.nan_to_num(r.to_numpy()) ** 2, np.full(len(r), np.nan)

    def path(p, m, x):
        a, b = p
        return lfilter([1.0], [1.0, -b], np.r_[m, (1 - a - b) * m + a * x[:-1]])

    for t in range(WARM, len(r), 252):
        x, m = x2[:t], x2[:t].mean()

        def loss(p):
            if p[0] <= 0 or p[1] <= 0 or p[0] + p[1] >= 0.9995:
                return 1e12
            h = path(p, m, x)
            return (np.log(h) + x / h).sum()
        a, b = minimize(loss, (0.08, 0.90), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-3}).x
        stop = min(t + 252, len(r))
        now = (1 - a - b) * m + a * x2[:stop] + b * path((a, b), m, x2[:stop])          # variance of tomorrow, known today
        k = a + b
        out[t:stop] = (m + (now - m) * (1 - k**horizon) / (1 - k) / horizon)[t:]
    return pd.Series(out, r.index)


def forecasts(d: pd.DataFrame, index: pd.Series, horizon: int = MONTH) -> pd.DataFrame:
    """Volatility of the next `horizon` trading days in per cent a year, by each method and their average (avg), known at the close of the day.
    d: open, high, low, close; index: a volatility index in per cent."""
    r = np.log(d["close"]).diff()
    v = day_variance(d)
    X = pd.DataFrame({k: np.log(v.rolling(k).mean()) for k in (5, 22, 66)})
    y = np.log((r**2).rolling(horizon).mean().shift(-horizon).clip(lower=1e-7))
    iv = np.log(index.reindex(d.index).ffill(limit=5))
    f = pd.DataFrame({"har": rolling_fit(X, y, horizon), "harvix": rolling_fit(X.assign(iv=iv), y, horizon),
                      "ewma": (r**2).ewm(alpha=0.06, min_periods=66).mean(), "garch": garch(r, horizon)})
    f = 100 * np.sqrt(f * lab.YEAR)
    return f.assign(avg=f[list(FORECASTS)].mean(axis=1, skipna=False))


# ------------------------------------------------------------------------------------------------ A: the VIX future against its hedge
def hedged(p: dict, vx: pd.Series, hedge: float = 1.0) -> pd.DataFrame:
    """Position table: vx units of risk in the VIX future, and as many in the E-mini as their correlation of the last 126 days asks for."""
    c = p["chg"][["VX", "ES"]]
    c = c / c.ewm(span=63, min_periods=40).std()
    rho = c["VX"].rolling(126, min_periods=100).corr(c["ES"])
    vx = vx.where(p["ok"]["VX"] > 0).ffill(limit=5).where(rho.notna())
    return pd.DataFrame({"VX": vx, "ES": -vx * rho * hedge}) if hedge else vx.to_frame("VX")


def vix_views(p: dict, f: pd.DataFrame) -> dict[str, pd.DataFrame]:
    vix, vix3, fut = p["price"]["_VIX"], p["price"]["_VIX3M"], p["price"]["VX"]
    lv = np.log(vix)
    base = pd.DataFrame({"now": lv, "mean": lv.rolling(66).mean(), "year": lv.rolling(252).mean()})
    f = np.log(f.reindex(vix.index).ffill(limit=5))
    size = lambda gap, width=0.10: -10 * (gap / width).clip(-2, 2)                                      # noqa: E731

    def gap(name: str | None, h: int = 30) -> pd.Series:
        X = base if name is None else base.assign(f=f[name])
        return np.log(fut) - np.log(rolling_fit(X, lv.shift(-h), h))
    main = gap("avg")
    avg = size(main)
    out = {"vx_short": hedged(p, 0 * fut - 10), "vx_ar": hedged(p, size(gap(None)))}
    out |= {f"vx_{k}": hedged(p, size(gap(k))) for k in FORECASTS}
    out |= {"vx_avg": hedged(p, avg), "vx_avg_h15": hedged(p, size(gap("avg", 15))), "vx_avg_h60": hedged(p, size(gap("avg", 60))),
            "vx_avg_sell": hedged(p, avg.clip(upper=0)), "vx_avg_buy": hedged(p, avg.clip(lower=0)), "vx_avg_plain": hedged(p, avg, hedge=0),
            "vx_basis": hedged(p, size(np.log(fut / vix)))}
    forward = np.sqrt(((3 * vix3**2 - vix**2) / 2).clip(lower=1))
    g = np.log(fut / forward)
    ahead = size(2 * (g - g.expanding(252).median()))
    out["vx_forward"] = hedged(p, ahead)
    shown = 100 * lv.diff().rolling(MONTH).std() * lab.YEAR**0.5
    g = np.log(lab.yahoo("^VVIX", str(vix.index[-1].date()))["close"].reindex(vix.index).ffill(limit=5) / shown)
    out["vx_volofvol"] = hedged(p, size(0.5 * (g - g.expanding(252).median())))
    # second list
    out |= {"vx_avg_w5": hedged(p, size(main, 0.05)), "vx_avg_w20": hedged(p, size(main, 0.20)), "vx_avg_halfhedge": hedged(p, avg, hedge=0.5)}
    week = vix.index.to_series().dt.isocalendar().week.diff().fillna(0) != 0                              # the first trading day of a week
    out["vx_avg_week"] = hedged(p, avg).where(week).ffill(limit=5).where(p["ok"]["VX"].rolling(5, min_periods=1).sum() > 0)
    out["vx_avg_floor"] = hedged(p, avg * (vix / vix.expanding(252).median()).clip(upper=1))
    out["vx_blend"] = hedged(p, (avg + size(np.log(fut / vix)) + ahead) / 3)
    g = np.log(fut) - f["avg"]
    out |= {f"vx_realised{k}": hedged(p, size(0.5 * (g - g.expanding(252).median()), w)) for k, w in (("", 0.10), ("_w5", 0.05), ("_w20", 0.20))}
    return out


# ------------------------------------------------------------------------------------------------ B: near against far volatility funds
def term_funds(end: str, p: dict) -> dict[str, pd.Series]:
    a, b = (lab.yahoo(t, end) for t in ("VIXY", "VIXM"))
    r = pd.DataFrame({"VIXY": a["close"].pct_change(), "VIXM": b["close"].pct_change()}).dropna()
    beta = (r["VIXY"].rolling(126).cov(r["VIXM"]) / r["VIXY"].rolling(126).var()).clip(0.1, 1.0)       # moves of the far fund per move of the near one
    calm = (p["price"]["_VIX"] < p["price"]["_VIX3M"]).reindex(r.index)
    week = r.index.to_series().dt.isocalendar().week.diff().fillna(0) != 0                                # the first trading day of a week
    out = {}
    for name, side in (("term_always", 1.0), ("term_ts", calm.astype(float)), ("term_flip", 2.0 * calm - 1)):
        w = pd.DataFrame({"VIXY": -beta * side, "VIXM": pd.Series(1.0, r.index) * side})[week & beta.notna()]
        out[name] = lab.target_volatility(lab.funds(w, end, borrow=0.04)["net"].loc[w.index[0]:])
    return out


# ------------------------------------------------------------------------------------------------ C: options with real quotes
def implied(c: dict, terms=(30, 90)) -> pd.DataFrame:
    """Implied volatility at the money for some terms in per cent a year, from the straddle at the strike where call and put cost most nearly the same."""
    n = np.diff(c["first"])
    q = pd.DataFrame({"row": np.repeat(np.arange(len(n)), n), **{k: c[k] for k in ("expiry", "strike", "put")}, "mid": (c["bid"] + c["ask"]) / 20000.0})[c["bid"] > 0]
    q = q[q["put"] == 0].merge(q[q["put"] == 1], on=["row", "expiry", "strike"], suffixes=("_c", "_p"))
    q["off"] = (q["mid_c"] - q["mid_p"]).abs()
    q = q.loc[q.groupby(["row", "expiry"])["off"].idxmin()]
    left = (pd.to_datetime(q["expiry"].astype(str)).to_numpy() - c["days"].index.to_numpy()[q["row"]]) / np.timedelta64(1, "D")
    F = q["strike"] / 1000.0 + q["mid_c"] - q["mid_p"]
    q = q.assign(left=left, var=((q["mid_c"] + q["mid_p"]) / F * np.sqrt(np.pi / 2)) ** 2)
    q = q[(q["left"] >= 5) & (q["off"] < 0.03 * F)]
    out = np.full((len(n), len(terms)), np.nan)
    for row, g in q.groupby("row"):
        x, v = g["left"].to_numpy(), g["var"].to_numpy()
        for j, days in enumerate(terms):
            if x[0] <= days <= x[-1]:
                out[row, j] = 100 * np.sqrt(np.interp(days, x, v) / days * 365)
    return pd.DataFrame(out, c["days"].index, [f"iv{k}" for k in terms])


STRIP = ",".join(f"{-(100 / m) ** 2:.4f}{k}:m{m:g}" for k, ms in (("P", (80, 85, 90, 95, 97.5, 100)), ("C", (100, 102.5, 105, 110))) for m in ms)
STRADDLE = "legs={0}1P:atm,{0}1C:atm hedge=daily"
SPECS = {"rich": STRADDLE.format("-") + " dte=30 while=gap30>10", "cheap": STRADDLE.format("+") + " dte=30 while=gap30<0",
         "rich90": STRADDLE.format("-") + " dte=90 exit=30 while=gap90>10", "strip": f"legs={STRIP} dte=30 hedge=daily while=gap30>10",
         "near": "legs=-1P:atm@30,-1C:atm@30,+1P:atm@90,+1C:atm@90 dte=30 hedge=daily while=slope>0",
         "far": "legs=+1P:atm@30,+1C:atm@30,-1P:atm@90,-1C:atm@90 dte=30 hedge=daily while=slope<0",
         "skew": "legs=-1P:d25,+1C:d25 dte=45 exit=21 hedge=daily while=steep>70", "weekend": STRADDLE.format("-") + " dte=14 while=wd>4"}
PAIRS = {"rel_qqq_spy": ("QQQ", "SPY"), "rel_iwm_spy": ("IWM", "SPY"), "rel_iwm_qqq": ("IWM", "QQQ")}


def fund_signals(sym: str, end: str) -> pd.DataFrame:
    """Per fund and day: gap30, gap90 = per cent by which implied volatility is above the average forecast; slope = gap30 - gap90; steep = rank of the
    SKEW index in its last year (0 to 100), the same for all funds."""
    iv = implied(lab.chain(sym, end))
    d = lab.yahoo(sym, end)
    index = lab.yahoo("^VXN" if sym == "QQQ" else "^VIX", end)["close"]
    f1, f3 = (forecasts(d, index, h)["avg"].reindex(iv.index) for h in (21, 63))
    skew = lab.yahoo("^SKEW", end)["close"]
    s = pd.DataFrame({"gap30": 100 * (iv["iv30"] / f1 - 1), "gap90": 100 * (iv["iv90"] / f3 - 1), "steep": 100 * skew.rolling(252).rank(pct=True).reindex(iv.index).ffill(limit=5)})
    return s.assign(slope=s["gap30"] - s["gap90"])


def with_options(end: str) -> dict[str, pd.Series]:
    signals = {s: fund_signals(s, end) for s in FUNDS}
    out, legs = {}, {s: {} for s in FUNDS}
    for name, (a, b) in PAIRS.items():
        gap = signals[a]["gap30"] - signals[b]["gap30"].reindex(signals[a].index)
        dev = gap - gap.expanding(252).median()
        signals[a][name], signals[b][name] = dev, -dev.reindex(signals[b].index)
        for s in (a, b):
            legs[s] |= {f"{name}_s": f"{STRADDLE.format('-')} dte=30 while={name}>5", f"{name}_b": f"{STRADDLE.format('+')} dte=30 while={name}<-5"}
    raw = {s: lab.options("; ".join(f"{k}: {v}" for k, v in (SPECS | legs[s]).items()), s, end, extra=signals[s]) for s in FUNDS}
    size = lab.target_volatility
    for s, r in raw.items():
        t = s.lower()
        out |= {f"{t}_{k}": size(r[k]) for k in ("rich", "rich90", "strip", "skew", "weekend")}
        out |= {f"{t}_both": size(r["rich"] + r["cheap"]), f"{t}_fwd": size(r["near"] + r["far"])}
    for name, (a, b) in PAIRS.items():
        both = [raw[s][f"{name}_s"] + raw[s][f"{name}_b"] for s in (a, b)]
        out[name] = size(pd.concat(both, axis=1).dropna().sum(axis=1))
    return out


def have_chains(end: str) -> bool:
    return all(Path(f"{lab._chain_stem(s, end)}.bin").is_file() for s in FUNDS)


# ------------------------------------------------------------------------------------------------ everything
def run(end: str = DEV_END) -> pd.DataFrame:
    lab.guard(end)
    p = lab.prices(end)
    f = forecasts(lab.yahoo("SPY", end), p["price"]["_VIX"])
    out = {k: lab.futures(x, end, start="2007-01-01")["net"] for k, x in vix_views(p, f).items()}
    out |= term_funds(end, p)
    if have_chains(end):
        out |= with_options(end)
    else:
        print("option_volatility: no option files of SPY, QQQ and IWM on this computer; the variants of part C are MISSING from this table", file=sys.stderr)
    r = pd.DataFrame(out).sort_index()
    return r.loc["2007":end].fillna(0.0)


def main() -> int:
    lab.finish("option_volatility", run(), CANDIDATES)
    return 0


if __name__ == "__main__":
    sys.exit(main())
