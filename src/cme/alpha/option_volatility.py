"""
option_volatility.py -- volatility as an asset, without a bet on direction: options on SPY, QQQ and IWM whose delta is hedged at every close, and the VIX
future against forecasts and against the options.

    python -m src.cme.alpha.option_volatility           # -> results/cme/alpha/option_volatility.csv and the verdict

The question everywhere: is the volatility that is being paid for dear or cheap against the volatility that will come? Two groups asked it without knowing
of each other. Lists A to C are those of the first, D to H those of the second; both stay as they were written, with their own forecasts (A to C: HAR, HAR
with the VIX, an exponential average and GARCH, each fitted again and again on the past only, and their average; D to H: HAR with falls, GARCH with falls,
and one learned on the VIX since 1990).

LISTS A TO C, written before any result was seen; every line is traded as it stands, a loser is not turned around
 A. The VIX future (the third month most of the time, the second one before each roll), hedged with the E-mini S&P by their correlation of the last half year. Sold when it is dearer than the VIX that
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

 A, SECOND LIST (written after the first results of A and B: the timed VIX rules earned, mostly before 2013; the forecasts hardly differ)
      vx_avg_w5, _w20    vx_avg with full size already at half / only at double the gap
      vx_avg_week        decided once a week: costs took a fifth of the profit
      vx_avg_halfhedge   half the hedge in the E-mini
      vx_avg_floor       smaller in proportion when the VIX is below its median so far: a future that sleeps can jump the most
      vx_blend           the average of the positions of vx_avg, vx_basis and vx_forward
      vx_realised        against the mean of the four forecasts of realised volatility for 21 days itself: sold when the gap is above its median so far, bought when
                         below, full size at a gap of 40%
      vx_realised_w5, _w20   added after the results of the second list, only as neighbours of vx_realised: full size at half and at double the gap

LISTS D TO H stand below as tables of engine lines, each with its expected sign and its reason, written down before its first result was seen; the later ones
were written after the results of the one before, and say what they learned from it. H holds the half and double settings of the two parts of the book, to show
and not to choose from. 30 days, four weekly parts, a delta of 25 and round thresholds are what the trade uses.
One variant = one engine line (cpp/cme_engine/src/opt_spec.hpp), or a few of them in equal parts, on each of the three funds. Each account is brought to the
same risk, then the funds are averaged, so that an idea has to work on all of them. Pairs hold one fund against another.

RESULTS to the end of 2018 on the repaired code and data, in brackets before the repairs. Sharpe ratio, its halves, t-value of what is not known already:
      book               1.05 (1.07)   1.26  0.84 (1.27  0.86)   t 2.98 (2.98)   double cost 0.72 (0.81)   a day later 0.90 (0.99)   the only candidate
        calls            0.63 (0.67)   0.93  0.35 (0.96  0.39)   t 1.61 (1.94)   double cost 0.36 (0.52)   a day later 0.54 (0.67)
        vx_gap_week      0.78 (0.77)   0.94  0.71 (0.96  0.67)   t 2.51 (2.36)   double cost 0.62 (0.61)   a day later 0.69 (0.69)
      vx_realised        1.02 (1.17)   1.96  0.29 (1.97  0.52)   t 2.99 (3.37)   double cost 0.80          a day later 1.04
      vx_avg             1.07 (1.07)   1.76  0.44 (1.86  0.34)   t 3.13 (3.36)   double cost 0.82          a day later 1.14
  Double cost of options now doubles commissions and share costs too, and the day of delay now reaches options without a signal: hence the lower numbers of calls.
  book: its best year is 2010, without it 0.81; without 2018 the second half keeps 0.69; without its ten best days 0.80. Chance of luck among all tried 0.11.
  vx_realised was a candidate and is none any more: without 2015 it loses in the second half of its life (-0.05, before the repairs +0.26), the reason for which
  vx_avg was none from the beginning. Until the repair the prices of the VIX future ended on 2018-10-30, and for a week the hedge in the S&P was held alone: a
  profit of 8.7% out of nothing. With the real prices the last two months of 2018 lose 5.1%. vx_realised_w5, _w20, vx_basis, vx_blend and vx_volofvol lost 0.07
  to 0.15 for the same reason.
  Other changes above 0.05, all of them in rules that are no candidates:
   - vx_avg_h15 and vx_avg_sell (-0.09, -0.06), and half of vx_basis: list A begins in January 2008 instead of May 2007. In the first year of the VIX future, which
     the simulator does not hold, only its hedge was in the account.
   - spy_skew, iwm_skew, rel_qqq_spy, rel_iwm_spy, rel_iwm_qqq: -1.2, -1.4, -3.7, -3.6, -3.9 instead of -0.2, -0.4, -0.1, 0.0, -0.4. The days of an idle account
     counted as days with a tiny profit, so the first trade had billions of times its size and hid all that followed. The weekend lines: the same, -0.06 to +0.08.
   - The strips, iwm_rich, iwm_rich90, iwm_both and the fwd lines (-0.43 to +0.24): that, the repaired quotes of QQQ, and the days left of options that are dated on
     a Saturday (until January 2015) or on Good Friday, which were one too many.
   - term_ts (+0.13): the repaired lab.target_volatility waits for 40 days in the market.
   - calendar_stress (-0.10): the repaired simulator. far_minvar, far_by_gap (-0.06, -0.09), spy_qqq, pairs_raw, pairs_har, weekend (+0.05 to +0.13): simulator and
     quotes together.

SIZE. In D to H it follows the larger of a quick and a slow estimate of the account's own volatility, days without a position left out (scaled): a quiet year
makes sold options look harmless. With the common lab.target_volatility instead the book has 1.04, halves 1.22 and 0.86, t 2.96: shown, not chosen.
COSTS. Futures and options as in the simulators; the volatility funds pay 4% a year for borrowed shares instead of 1%. NOT CHARGED: an option account is
brought to its risk by multiplying its returns; resizing the open options costs nothing here. Charged like new sales, it takes the book to 1.02 (t 2.88), and
to 0.66 with double cost. The hedge pays half a cent a share, the real gap of these funds, and not the two hundredths of a per cent of the lab's rule for
funds: with 3 cents a share the book has 0.82. Half of the VIX part is less than one future for a small account.

LIMITS OF THE BOOK, found by a second check with simulators of its own, written from the rule in CANDIDATES alone (straight lines between the three indexes, no
zone without trades). They give the calls 0.70 (correlation with the calls here 0.98), the VIX part 0.62 (0.79) and the book 0.87 (0.82), halves 1.06 and 0.70,
t 2.49; double cost 0.36, because without that zone the VIX part trades more. So the calls are right, and how much the VIX part earns hangs on details: 0.65 to
0.82 with straight lines, without the VIX6M (whose early years were only worked out afterwards, in 2013) or with the VIX alone.
 - One year and one day: without 2010 t is 2.17; without 2018-02-05 (+7.6%, the VIX part +20%, the calls -5%) Sharpe 1.01, the second half 0.74. The calls
   alone have t 1.61, and 0.34 in their second half.
 - The delta hedge uses the quotes of the very close at which it is traded, and the day of delay of stressed() does not reach it. Hedged one close later the
   calls have 0.36 and the book 0.90 (t 2.55).
 - Size: the calls stand for 5 times the capital on average, 8 at most. An ordinary margin account would need more than its capital on 39% of the days; only
   portfolio margin allows it.
 - Crash: the seller of hedged calls holds shares, so he has a crash risk, whatever the reason in list D says. After a calm year a fall of 20% in one day
   would cost about 17% of the capital at the usual size, a rise of 10% about 27%; with the VIX future sold at its largest (March 2010) a doubling of it while
   stocks lose 10% costs about 49% more. Nothing like that is in these years.
FOR ANOTHER END run() needs the panel with the VIX future (cross_data) and the option chains of that end, and Yahoo's SPY, QQQ, IWM, VIXY, VIXM, HYG, IEF,
^GSPC, ^IRX, ^VIX, ^VIX3M, ^VIX6M, ^VXN, ^VVIX and ^SKEW. When the future has no quote its last gap counts for five more days, then no position is wanted.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import ndtr, ndtri

from src.cme import alpha_lab as lab
from src.cme.data import DEV_END
from src.cme.option_reference import Chain

# Neither vx_realised nor vx_avg is a candidate: without 2015 both lose money in the second half of their lives.
CANDIDATES: dict[str, str] = {
    "book": "half: sell the 25-delta call with 30 days to live on SPY, QQQ and IWM, a quarter every week, hold it to its last day and hedge the delta at every close; "
            "half: sell the VIX future while its mean gap of a week to the forward volatility of the VIX, VIX3M and VIX6M is above that of the last year, buy it while it "
            "is below, in proportion, hedged with the S&P future; both halves at the same risk",
}
TRIED = 145                             # 51 columns of A to C; 69 of D to H and 25 looks at once: other weights, one fund left out, the neighbours within the book, plain ratios
# p_luck counts single columns. The book is a pair picked after the results of both halves were seen. Judged as the best of all pairs of the lists D to H the
# chance of luck is 0.10, as the best of all pairs of the whole table 0.33.
FORECASTS = ("har", "harvix", "ewma", "garch")
FUNDS = ("SPY", "QQQ", "IWM")
MONTH, YEAR, REFIT, WARM = 21, lab.YEAR, 21, 750          # trading days: a forecast looks one month ahead, the life of a 30-day option


# ------------------------------------------------------------------------------------------------ LISTS A TO C: forecasts, from the past only
def between_open_and_close(d: pd.DataFrame) -> pd.Series:
    """What high, low, open and close say about the variance between the open and the close (Garman and Klass 1980)."""
    return (0.5 * np.log(d["high"] / d["low"])**2 - (2 * np.log(2) - 1) * np.log(d["close"] / d["open"])**2).clip(lower=0)


def day_variance(d: pd.DataFrame) -> pd.Series:
    """Variance of one day: the night squared, plus that of the day."""
    night, gk = np.log(d["open"] / d["close"].shift()), between_open_and_close(d)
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


def plain_garch(r: pd.Series, horizon: int) -> pd.Series:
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
                      "ewma": (r**2).ewm(alpha=0.06, min_periods=66).mean(), "garch": plain_garch(r, horizon)})
    f = 100 * np.sqrt(f * lab.YEAR)
    return f.assign(avg=f[list(FORECASTS)].mean(axis=1, skipna=False))


# ------------------------------------------------------------------------------------------------ A: the VIX future against its hedge
def new_week(days: pd.DatetimeIndex) -> pd.Series:
    """True on the first trading day of a week."""
    return days.to_series().dt.isocalendar().week.diff().fillna(0) != 0


def hedged(p: dict, vx: pd.Series, hedge: float = 1.0) -> pd.DataFrame:
    """Position table: vx units of risk in the VIX future, and as many in the E-mini as their correlation of the last 126 days asks for.
    Nothing in the first year of the VIX future: the simulator does not hold a new market, and the hedge alone would be a bet on stocks."""
    c = p["chg"][["VX", "ES"]]
    c = c / c.ewm(span=63, min_periods=40).std()
    rho = c["VX"].rolling(126, min_periods=100).corr(c["ES"])
    vx = vx.where(p["ok"]["VX"] > 0).ffill(limit=5).where(rho.notna() & (p["ok"]["VX"].cumsum() > YEAR))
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
    week = new_week(vix.index)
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
    week = new_week(r.index)
    out = {}
    for name, side in (("term_always", 1.0), ("term_ts", calm.astype(float)), ("term_flip", 2.0 * calm - 1)):
        w = pd.DataFrame({"VIXY": -beta * side, "VIXM": pd.Series(1.0, r.index) * side})[week & beta.notna()]
        out[name] = lab.target_volatility(lab.funds(w, end, borrow=0.04)["net"].loc[w.index[0]:])
    return out


# ------------------------------------------------------------------------------------------------ C: options with real quotes
def last_day(expiry: np.ndarray) -> np.ndarray:
    """yyyymmdd -> last trading day (days since 1970) as the simulator has it: until January 2015 expiries were dated on a Saturday, trading ended on the
    Friday, and on Thursday when that was Good Friday."""
    u, back = np.unique(expiry, return_inverse=True)
    return (np.array([Chain.last(int(e)) for e in u]) - pd.Timestamp(1970, 1, 1).toordinal())[back]


def implied(c: dict, terms=(30, 90)) -> pd.DataFrame:
    """Implied volatility at the money for some terms in per cent a year, from the straddle at the strike where call and put cost most nearly the same."""
    n = np.diff(c["first"])
    q = pd.DataFrame({"row": np.repeat(np.arange(len(n)), n), **{k: c[k] for k in ("expiry", "strike", "put")}, "mid": (c["bid"] + c["ask"]) / 20000.0})[c["bid"] > 0]
    q = q[q["put"] == 0].merge(q[q["put"] == 1], on=["row", "expiry", "strike"], suffixes=("_c", "_p"))
    q["off"] = (q["mid_c"] - q["mid_p"]).abs()
    q = q.loc[q.groupby(["row", "expiry"])["off"].idxmin()]
    left = last_day(q["expiry"].to_numpy()) - c["days"].index.to_numpy().astype("datetime64[D]").astype(int)[q["row"]]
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
FUND_LINES = {"rich": STRADDLE.format("-") + " dte=30 while=gap30>10", "cheap": STRADDLE.format("+") + " dte=30 while=gap30<0",
         "rich90": STRADDLE.format("-") + " dte=90 exit=30 while=gap90>10", "strip": f"legs={STRIP} dte=30 hedge=daily while=gap30>10",
         "near": "legs=-1P:atm@30,-1C:atm@30,+1P:atm@90,+1C:atm@90 dte=30 hedge=daily while=slope>0",
         "far": "legs=+1P:atm@30,+1C:atm@30,-1P:atm@90,-1C:atm@90 dte=30 hedge=daily while=slope<0",
         "skew": "legs=-1P:d25,+1C:d25 dte=45 exit=21 hedge=daily while=steep>70", "weekend": STRADDLE.format("-") + " dte=14 while=wd>4"}
FUND_PAIRS = {"rel_qqq_spy": ("QQQ", "SPY"), "rel_iwm_spy": ("IWM", "SPY"), "rel_iwm_qqq": ("IWM", "QQQ")}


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
    for name, (a, b) in FUND_PAIRS.items():
        gap = signals[a]["gap30"] - signals[b]["gap30"].reindex(signals[a].index)
        dev = gap - gap.expanding(252).median()
        signals[a][name], signals[b][name] = dev, -dev.reindex(signals[b].index)
        for s in (a, b):
            legs[s] |= {f"{name}_s": f"{STRADDLE.format('-')} dte=30 while={name}>5", f"{name}_b": f"{STRADDLE.format('+')} dte=30 while={name}<-5"}
    raw = {s: lab.options("; ".join(f"{k}: {v}" for k, v in (FUND_LINES | legs[s]).items()), s, end, extra=signals[s]) for s in FUNDS}
    size = lab.target_volatility
    for s, r in raw.items():
        t = s.lower()
        out |= {f"{t}_{k}": size(r[k]) for k in ("rich", "rich90", "strip", "skew", "weekend")}
        out |= {f"{t}_both": size(r["rich"] + r["cheap"]), f"{t}_fwd": size(r["near"] + r["far"])}
    for name, (a, b) in FUND_PAIRS.items():
        both = [raw[s][f"{name}_s"] + raw[s][f"{name}_b"] for s in (a, b)]
        out[name] = size(pd.concat(both, axis=1).dropna().sum(axis=1))
    return out


def have_chains(end: str) -> bool:
    return all(Path(f"{lab._chain_stem(s, end)}.bin").is_file() for s in FUNDS)


# ------------------------------------------------------------------------------------------------ LISTS D TO H as engine lines. D: written before any result
SOLD = "legs=-1P:atm,-1C:atm dte=30 ladder=4 hedge=daily"            # a straddle in four parts, one a week, each held to its last day: the exit costs nothing
BOUGHT = SOLD.replace("-1", "+1")
CALLS, PUTS = (f"legs=-1{x}:d25 dte=30 ladder=4 hedge=daily" for x in "CP")
WEEK = "legs=-1P:atm,-1C:atm dte=7 hedge=daily"
NEAR_FAR = "legs=-1P:atm@30,-1C:atm@30,+0.6P:atm@90,+0.6C:atm@90 dte=30 ladder=4 hedge=daily"
SKEW = "legs=-1P:d25,+1C:d25 dte=30 ladder=4 hedge=daily"

FIRST = {                               # name: (expected sign, engine lines, why somebody pays for it)
    # ---- selling volatility all the time, in other shapes than the 58 strategies tried before
    "ladder": ("+", [SOLD], "the yardstick: funds buy protection and pay more than the coming volatility is worth"),
    "calls": ("+", [CALLS], "call buyers want leverage and a lottery ticket; the seller has no crash risk"),
    "smile": ("+", ["legs=-1P:d10,-1P:d20,-1P:d35,-1C:d35,-1C:d20,-1C:d10 dte=30 ladder=4 hedge=daily"], "a short variance swap: the same premium, but no single strike decides"),
    "iron_fly": ("+", ["legs=-1P:atm,+1P:d10,-1C:atm,+1C:d10 dte=30 ladder=4 hedge=daily"], "tails bought back: less premium, no ruin"),
    "put_spread": ("+", ["legs=-1P:d30,+1P:d10 dte=30 ladder=4 hedge=daily"], "the protection most funds buy, with the crash bought back"),
    "managed": ("+", ["legs=-1P:d20,-1C:d20 dte=45 exit=21 tp=50 ladder=4 hedge=daily"], "what private sellers do: out at half the premium or three weeks before the end"),
    "by_vix": ("+", [SOLD + " calm=15"], "the premium grows less than the risk when volatility is high (Moreira, Muir 2017)"),
    "rare_hedge": ("+", [SOLD.replace("daily", "0.3")], "index returns tend to reverse from day to day: who hedges rarely pays for less movement"),
    # ---- timing by a forecast of the coming volatility against the implied one
    "har": ("+", [f"{SOLD} if=har>{x}" for x in (0, 10, 20)], "sell only what is dearer than the forecast: day, week, month (Corsi 2009)"),
    "garch": ("+", [f"{SOLD} if=garch>{x}" for x in (0, 10, 20)], "the same with GARCH"),
    "trained": ("+", [f"{SOLD} if=trained>{x}" for x in (25, 50, 75)], "expected premium learned on the VIX since 1990, long before the first option quote here; its rank within the last year"),
    "buy_cheap": ("0", [f"{BOUGHT} if=trained<10"], "the only time when buying should not lose"),
    "richest": ("+", [f"{SOLD} if=best>0"], "one fund at a time: the one with the highest price above its forecast"),
    "fair_value": ("+", [f"{PUTS} size=2.5 if=rich_p>0", f"{SOLD} if=rich_a>0", f"{CALLS} size=2.5 if=rich_c>0"],
                   "put, straddle or call: whichever is dearest against the fund's own past months, brought to today's volatility"),
    # ---- timing by the state of the market
    "steep": ("+", [f"{SOLD} if=ts<90"], "a steep VIX curve means a high price of variance, not a coming rise (Johnson 2017)"),
    "after_spike": ("+", [f"{SOLD} if=spike>0"], "fear leaves the market faster than it leaves the option prices"),
    "hurt": ("+", [f"{SOLD} if=hurt>0"], "sellers who have just lost have less capital and want more for it"),
    "shock": ("+", [f"{SOLD} if=shock>2"], "option buyers read too much into one large move (Stein 1989)"),
    "dealers": ("+", [f"{SOLD} if=gamma_rank>50"], "dealers who are long gamma sell rises and buy falls: a calmer market"),
    "put_rush": ("+", [f"{PUTS} if=rush_z>1"], "a rush for puts moves their price, not the risk (Garleanu, Pedersen, Poteshman 2009)"),
    "vvix": ("+", [f"{PUTS.replace('d25', 'd10')} if=vv_rank>70"], "far puts earn least after a high volatility of volatility (Park 2015)"),
    "credit": ("+", [f"{SOLD} if=credit>0.5"], "stock options in fear while corporate bonds are not"),
    # ---- the shape of volatility
    "skew_fade": ("+", [f"{SKEW} if=skew_z>1", f"{SKEW.replace('-1P', '+1P').replace('+1C', '-1C')} if=skew_z<-1"], "the slope of the smile returns to its usual size"),
    "wings": ("+", ["legs=-2P:d10,+1P:d30,-2C:d10,+1C:d30 dte=30 ladder=4 hedge=daily"], "far options are the dearest for their risk"),
    "calendar": ("+", [NEAR_FAR], "only realised variance is paid for, the risk of a changing VIX is not (Dew-Becker and others 2017): hedge it with the third month"),
    "calendar_stress": ("+", [f"{NEAR_FAR} if=ts>100"], "in a panic the near month is too dear against the third"),
    "roll_down": ("+", ["legs=-1P:atm,-1C:atm dte=90 exit=60 ladder=4 hedge=daily if=ts<90"], "far volatility slides down a steep curve"),
    # ---- the calendar
    "weekend": ("+", [f"{WEEK} if=wd>4 while=wd>4"], "options lose over days on which nothing can move (Jones, Shemesh 2018); two trades a week may cost more"),
    "fomc": ("+", [f"{WEEK} if=fomc>0 while=fomc>0"], "the known date is overpaid; the volatility falls once the Fed has spoken"),
    "opex": ("+", [f"{WEEK} if=opex>0"], "in the week of the monthly expiry the hedges of the dealers hold the market"),
    # ---- the other side
    "breakout": ("0", [f"{BOUGHT} if=fast>100"], "gamma scalping while the last week moved more than the options say"),
}
PAIRS = {                               # name: (expected sign, how, why). Both sides have the same vega for the usual ratio of the two volatilities
    "spy_iwm": ("+", "always", "protection is bought on the S&P 500: its premium is the largest, the Russell 2000 pays for the common moves"),
    "spy_qqq": ("+", "always", "the same against the Nasdaq-100"),
    "pairs_raw": ("+", "raw", "all three pairs: the ratio of two implied volatilities returns to its usual value"),
    "pairs_har": ("+", "rel", "the same after what the forecasts explain"),
}

# ------------------------------------------------------------------------------------------------ E: written after the results of D
# What the first list taught: (1) no forecast and no state of the market made selling much better than selling always; (2) the two volatilities of a pair do
# not come together again within a month; (3) far options and calls were the better ones to sell; (4) before costs the premium comes around the
# week-end, from Thursday's to Monday's close, in all three funds and every shape; a sold variance swap at the VIX shows the same before 2008,
# though less. Only a cheap trade can use that: one option instead of two.
FAR = "legs=-1P:atm,-1C:atm dte=90 exit=60 ladder=4 hedge=daily"
FAR_CALLS = FAR.replace("-1P:atm,-1C:atm", "-1C:d25")
CALL = "legs=-1C:d25 dte={} hedge=daily if=break2>0 while=break1>0"      # sold at the close one session before a week-end, bought back at the close after it
MINVAR = " minvar"                       # not a word of the engine: accounts() adds a second hedge in the fund, see minvar()
SECOND = {
    "far": ("+", [FAR], "roll_down without its condition"),
    "far_calls": ("+", [FAR_CALLS], "calls and far volatility were the two best parts of the first list"),
    "two_months": ("+", ["legs=-1P:atm,-1C:atm dte=60 ladder=4 hedge=daily"], "far volatility without the cost of an exit"),
    "calls_all": ("+", [CALLS, CALLS.replace("dte=30", "dte=60"), FAR_CALLS], "calls of one, two and three months in equal parts: no maturity is chosen"),
    "calls_minvar": ("+", [CALLS + MINVAR], "volatility falls when the fund rises: the usual delta leaves a bet on the direction in the account (Hull, White 2017)"),
    "far_minvar": ("+", [FAR + MINVAR], "the same: a far option carries more of that bet"),
    "thursday_calls": ("+", [f"{CALLS} if=break2>0"], "one paid day more for the same cost: sold before the week-end begins to be priced, held to the last day"),
    "break_calls": ("+", [CALL.format(30)], "the week-end alone, with the option that is cheapest to trade"),
    "break_calls_14": ("+", [CALL.format(14)], "the same with twice the time value a day"),
    "break_calls_60": ("+", [CALL.format(60)], "the same with less gamma"),
    "break_straddle": ("+", [CALL.format(30).replace("-1C:d25", "-1P:atm,-1C:atm")], "the same with both sides"),
}
VX = {                                  # the VIX future against the forward volatility that the options of the S&P 500 hold, hedged with the S&P future: name: (sign, settings, why)
    "vx_gap": ("+", {}, "funds that must hold the future push it away from the options (Park 2020, Van Tassel 2020)"),
}

# ------------------------------------------------------------------------------------------------ F: written after the results of E
# What the second list taught: (1) the second hedge takes away more profit than risk; (2) the week-end is worth less than two trades a week, even with
# the cheapest option; (3) the gap between the VIX future and the options pays before costs in both halves, through its slow part as much as through
# its fast part, but following it every day is dear.
VX |= {
    "vx_gap_week": ("+", {"days": 5}, "the mean gap of a week: the slow part earns as much and trades less (Garleanu, Pedersen 2013)"),
    "vx_fair": ("+", {"of": "fair", "days": 5}, "a future on a volatility is worth less than the forward volatility, the more so the less certain it is: half the VVIX squared is added"),
}
THIRD = {
    "far_by_gap": ("+", [f"{FAR} if=vxgap<0"], "the other side: far options sold only while they are dear against the future"),
}
MARCH_2007 = 2007 * 12 + 2               # months are counted from the year 0
BOOK = ("calls", "vx_gap_week")         # half and half: the premium of the calls and the mispriced future rest on different reasons

# ------------------------------------------------------------------------------------------------ G: written after the results of F
# Before costs roll_down was the best of all variants that hold their options for weeks, but the costs took much of it: every part is bought back after
# a month.
LONG = "legs={} dte=90 exit=30 ladder=4 hedge=daily if=ts<90"
FOURTH = {
    "roll_down_long": ("+", [LONG.format("-1P:atm,-1C:atm")], "the same held twice as long: half as many exits to pay for"),
    "roll_down_strangle": ("+", [LONG.format("-1P:d25,-1C:d25")], "and with the strikes on both sides, whose spread is smaller"),
    "roll_down_calls": ("+", [LONG.format("-1C:d25")], "and with the calls alone, which are the cheapest to trade"),
}

# ------------------------------------------------------------------------------------------------ H: the attacks on the book, to show and not to choose from
# What they taught: the book keeps a profit in all of them, but the reason given for its second half is wrong. Measured with the options of SPY itself
# the gap says nothing, and a plain ratio of the future to the VIX says as much as the gap: it is the old basis of the VIX future (Simon, Campasano
# 2014) against its own last year. Whoever sells volatility products when the risk rises leaves the future behind the VIX (Cheng 2019).
CHECKS = {
    "calls_d12": ("+", [CALLS.replace("d25", "d12")], "half the delta"),
    "calls_d50": ("+", [CALLS.replace("d25", "d50")], "double the delta"),
    "calls_15": ("+", [CALLS.replace("dte=30", "dte=15")], "half the life"),
    "calls_60": ("+", [CALLS.replace("dte=30", "dte=60")], "double the life"),
    "calls_2_parts": ("+", [CALLS.replace("ladder=4", "ladder=2")], "half as many parts"),
    "calls_8_parts": ("+", [CALLS.replace("ladder=4", "ladder=8")], "twice as many parts"),
}
WITH_OPTIONS = {**FIRST, **SECOND, **THIRD, **FOURTH, **CHECKS}
VX_CHECKS = {
    "vx_gap_2": ("+", {"days": 2}, "half a week"),
    "vx_gap_10": ("+", {"days": 10}, "two weeks"),
    "vx_gap_21": ("+", {"days": 21}, "a month"),
    "vx_gap_126": ("+", {"days": 5, "window": 126}, "against half a year"),
    "vx_gap_504": ("+", {"days": 5, "window": 504}, "against two years"),
    "vx_gap_exact": ("+", {"of": "exact", "days": 5}, "the forward volatility from variance swaps made of SPY's own options, between two expiries"),
    "vx_gap_smooth": ("+", {"of": "smooth", "days": 5}, "the same on a smooth curve through all expiries"),
}


# ------------------------------------------------------------------------------------------------ LISTS D TO H: what the option quotes say
def _sd(price: np.ndarray, F: np.ndarray, K: np.ndarray, D: np.ndarray, put: np.ndarray) -> np.ndarray:
    """Volatility x sqrt(years) of options that are out of the money (Black 1976), by halving; missing where no volatility fits."""
    x, p = np.log(F / K), price / D
    s = np.where(put, -1.0, 1.0)
    lo, hi = np.full(len(p), 1e-5), np.full(len(p), 3.0)

    def value(v):
        d = x / v + v / 2
        return s * (F * ndtr(s * d) - K * ndtr(s * (d - v)))
    ok = (p > np.maximum(s * (F - K), 0) + 1e-9) & (value(hi) > p)
    for _ in range(40):
        mid = (lo + hi) / 2
        low = value(mid) < p
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
    return np.where(ok, (lo + hi) / 2, np.nan)


EXPIRY = ["row", "left"]                 # one expiry on one day


def _quotes(c: dict, reach: float, longest: int):
    """A chain year by year, to keep the memory small: tables of the quotes with strikes at most `reach` away from the price and at most `longest` days to
    live, with the price F of the forward and the discount D of their expiry."""
    days = c["days"]
    day = days.index.to_numpy().astype("datetime64[D]").astype(int)
    close, rate, first = days["close"].to_numpy(float), days["rate"].to_numpy(float), c["first"]
    for y in range(days.index[0].year, days.index[-1].year + 1):
        t0, t1 = np.searchsorted(days.index, [pd.Timestamp(y, 1, 1), pd.Timestamp(y + 1, 1, 1)])
        cut = slice(first[t0], first[t1])
        row = np.repeat(np.arange(t0, t1), np.diff(first[t0:t1 + 1]))
        left = last_day(c["expiry"][cut]) - day[row]
        near = (left >= 1) & (left <= longest) & (np.abs(c["strike"][cut] / 1000 / close[row] - 1) < reach)
        q = pd.DataFrame({"row": row[near], "left": left[near], "K": c["strike"][cut][near] / 1000, "put": c["put"][cut][near] == 1,
                          "bid": c["bid"][cut][near] / 1e4, "ask": c["ask"][cut][near] / 1e4, "oi": c["oi"][cut][near], "vol": c["volume"][cut][near]})
        q["S"], q["years"] = close[q["row"]], q["left"] / 365
        q["D"], q["mid"] = np.exp(-rate[q["row"]] * q["years"]), (q["bid"] + q["ask"]) / 2
        # Forward price of an expiry: the middle of the four strikes where call and put cost most nearly the same.
        at = q[(q["bid"] > 0) & (np.abs(q["K"] / q["S"] - 1) < 0.06)]
        both = at[~at["put"]].merge(at[at["put"]], on=[*EXPIRY, "K"], suffixes=("", "_p"))
        both["gap"] = both["mid"] - both["mid_p"]
        both["F"] = both["K"] + both["gap"] / both["D"]
        both = both.iloc[np.argsort(both["gap"].abs().to_numpy(), kind="stable")]
        q = q.join(both.groupby(EXPIRY, sort=False).head(4).groupby(EXPIRY)["F"].median(), on=EXPIRY)
        plain = q["S"] / q["D"]
        q["F"] = q["F"].where((q["F"] / plain - 1).abs() < 0.03, plain)
        yield q


def surface(sym: str, end: str = DEV_END) -> pd.DataFrame:
    """One row per day of the chain, all known at its close, volatilities in per cent a year:
    iv7 iv30 iv60 iv90      at the forward price, between the two nearest expiries along total variance
    p25 p10 c25 c10         of the 25- and 10-delta put and call of the expiry nearest to 30 days, which has `term` days left
    gamma                   (gamma of all open calls - of all open puts) / their sum
    rush                    log of put volume / call volume"""
    c = lab.chain(sym, end)
    days = c["days"].index
    return pd.concat([_surface(q) for q in _quotes(c, 0.35, 200)]).reindex(range(len(days))).set_axis(days)


def _surface(q: pd.DataFrame) -> pd.DataFrame:
    e = EXPIRY
    out = q[(q["bid"] > 0) & (q["put"] == (q["K"] <= q["F"])) & (q["left"] >= 5)].copy()
    out["sd"] = _sd(*(out[k].to_numpy(float) for k in ("mid", "F", "K", "D")), out["put"].to_numpy())
    out = out.dropna(subset="sd").sort_values([*e, "K"])
    # At the forward: between the strike below and the strike above.
    lo, hi = out[out["put"]].groupby(e).tail(1).set_index(e), out[~out["put"]].groupby(e).head(1).set_index(e)
    x = lo[["K", "sd", "F", "years"]].join(hi[["K", "sd"]], rsuffix="_up", how="inner").reset_index()
    x = x[(x["K_up"] - x["K"]) / x["F"] < 0.06]                                    # late in 2008 the quarterly expiries had no strike near the price
    x["atm"] = x["sd"] + (x["sd_up"] - x["sd"]) * (x["F"] - x["K"]) / (x["K_up"] - x["K"])
    r = pd.DataFrame(index=pd.Index(sorted(q["row"].unique()), name="row"))
    for days in (7, 30, 60, 90):
        a, b = x[x["left"] <= days].groupby("row").tail(1).set_index("row"), x[x["left"] > days].groupby("row").head(1).set_index("row")
        va, vb = (z["atm"].reindex(r.index)**2 for z in (a, b))
        ya, yb = (z["years"].reindex(r.index) for z in (a, b))
        between = np.sqrt((va + (vb - va) * (days / 365 - ya) / (yb - ya)).clip(lower=0) / (days / 365))
        r[f"iv{days}"] = 100 * between.fillna(np.sqrt(va / ya)).fillna(np.sqrt(vb / yb))
    # The smile of the expiry nearest to 30 days.
    m = x[x["left"] >= 15].assign(off=lambda z: (z["left"] - 30).abs()).sort_values(["row", "off"], kind="stable").groupby("row").head(1)
    s = out.merge(m[e], on=e)
    side = np.where(s["put"], -1, 1)
    s["delta"] = side * ndtr(side * (np.log(s["F"] / s["K"]) / s["sd"] + s["sd"] / 2))
    s["v"] = 100 * s["sd"] / np.sqrt(s["years"])
    for name, want in (("p25", -0.25), ("p10", -0.10), ("c25", 0.25), ("c10", 0.10)):
        z = s[s["put"] == (want < 0)].assign(off=lambda z: (z["delta"] - want).abs())
        z = z[z["off"] < 0.1].sort_values(["row", "off"], kind="stable").groupby("row").head(1).set_index("row")
        r[name] = z["v"].reindex(r.index)
    r["term"] = m.set_index("row")["left"].reindex(r.index)
    # Open interest and volume of the next three months. One volatility per expiry is enough for the gamma.
    g = q[q["left"] <= 95].merge(x[[*e, "atm"]], on=e)
    w = np.exp(-(np.log(g["F"] / g["K"]) / g["atm"] + g["atm"] / 2)**2 / 2) / g["atm"] * g["oi"]
    calls, puts = (w.where(k, 0.0).groupby(g["row"]).sum().reindex(r.index) for k in (~g["put"], g["put"]))
    r["gamma"] = (calls - puts) / (calls + puts)
    calls, puts = (q["vol"].where(k, 0).groupby(q["row"]).sum().reindex(r.index) for k in (~q["put"], q["put"]))
    r["rush"] = np.log((puts + 1) / (calls + 1))
    return r


def swaps(sym: str = "SPY", end: str = DEV_END) -> pd.DataFrame:
    """What a variance swap made of all options of an expiry costs, the way the VIX is made: date, days left, variance until then (volatility points
    squared x days)."""
    c, parts = lab.chain(sym, end), []
    for q in _quotes(c, 0.60, 250):
        q = q[(q["bid"] > 0) & (q["put"] == (q["K"] <= q["F"])) & (q["left"] >= 20)].sort_values([*EXPIRY, "K"])
        up, down = (q.groupby(EXPIRY)["K"].shift(k) for k in (-1, 1))
        width = (up.fillna(q["K"]) - down.fillna(q["K"])) / np.where(up.isna() | down.isna(), 1, 2)
        g = q.assign(part=2 * width / q["K"]**2 * q["mid"] / q["D"]).groupby(EXPIRY)
        w = g["part"].sum() - (g["F"].first() / q[q["put"]].groupby(EXPIRY)["K"].max() - 1)**2
        parts.append((w * 1e4 * 365)[(g.size() >= 12) & (g["K"].min() < 0.85 * g["F"].first())].dropna().rename("w").reset_index())
    d = pd.concat(parts)
    return d.assign(date=c["days"].index[d["row"]])[["date", "left", "w"]]


# ------------------------------------------------------------------------------------------------ forecasts of the volatility to come
def moves(ticker: str, end: str = DEV_END) -> pd.DataFrame:
    """r = daily log return with dividend; v = the day's variance from the night's gap and the day's open, high, low and close (between_open_and_close),
    brought to the level of the squared daily returns so far: an index moves less within the day than its fund, because old prices are in it."""
    d = lab.yahoo(ticker, end)
    night, day = np.log((d["open"] + d["dividend"]) / d["close"].shift()), between_open_and_close(d)
    m = pd.DataFrame({"r": np.log((d["close"] + d["dividend"]) / d["close"].shift()), "v": night**2 + day}).iloc[1:]
    return m.assign(v=m["v"] * (m["r"]**2).expanding(YEAR).mean() / m["v"].expanding(YEAR).mean())


def learn(X: np.ndarray, y: np.ndarray, ahead: int = MONTH, least: int = 500) -> np.ndarray:
    """Weights of a regression of y on X for every day, from the rows whose y was known by then (y of row s is complete at the close of row
    s + ahead). y is a logarithm and we want the mean of exp(y): half the variance of the error is added to the constant, the first column."""
    T, k = X.shape
    use = np.isfinite(X).all(axis=1) & np.isfinite(y)
    x, z = np.where(use[:, None], X, 0.0), np.where(use, y, 0.0)
    past = lambda a: np.concatenate([np.zeros((ahead, *a.shape[1:])), np.cumsum(a, axis=0)[:T - ahead]])                     # noqa: E731
    xx, xy, yy, n = past(x[:, :, None] * x[:, None, :]), past(x * z[:, None]), past(z * z), past(use.astype(float))
    b, good = np.full((T, k), np.nan), n >= least
    if good.any():
        b[good] = np.linalg.solve(xx[good] + 1e-9 * np.eye(k), xy[good][:, :, None])[:, :, 0]
        b[good, 0] += (yy[good] - (b[good] * xy[good]).sum(axis=1)) / n[good] / 2
    return b


def _inputs(m: pd.DataFrame) -> np.ndarray:
    """Logs of the variance of the last day, week and month (Corsi 2009), and how much of the last week was falling."""
    v = [np.log(m["v"].rolling(k).mean() + 1e-8) for k in (1, 5, 22)]
    return np.column_stack([*v, m["r"].clip(upper=0).rolling(5).sum() / np.sqrt(m["v"].rolling(22).mean() + 1e-8)])


def _coming(m: pd.DataFrame) -> np.ndarray:
    """Log of the mean squared daily return of the next month."""
    return np.log((m["r"]**2).rolling(MONTH).mean().shift(-MONTH) + 1e-8).to_numpy()


def har(m: pd.DataFrame) -> pd.Series:
    """Volatility forecast for the next month in per cent a year, from the past of the fund alone."""
    X = np.column_stack([np.ones(len(m)), _inputs(m)])
    return pd.Series(100 * np.sqrt(YEAR * np.exp((X * learn(X, _coming(m))).sum(axis=1))), index=m.index).where(np.isfinite(X).all(axis=1))


def garch(m: pd.DataFrame) -> pd.Series:
    """The same from daily returns: GARCH(1,1) in which falls count more (Glosten, Jagannathan, Runkle 1993), fitted again at every new year."""
    r = m["r"].to_numpy()
    r2, down, year = r**2, r**2 * (r < 0), m.index.year.to_numpy()

    def variance(q, n, level):                                                     # one longer than the past: the last number is for the next day
        a, g, b = q
        x = level * (1 - a - g / 2 - b) + a * r2[:n] + g * down[:n]
        return np.r_[level, lfilter([1.0], [1.0, -b], x, zi=[b * level])[0]]

    out, q = np.full(len(r), np.nan), np.array([0.03, 0.10, 0.88])
    for y in np.unique(year)[1:]:
        n, stop = np.searchsorted(year, [y, y + 1])
        if n < 750:
            continue
        level = r2[:n].mean()

        def loss(q):
            if min(q) < 0 or q[0] + q[1] / 2 + q[2] > 0.999:
                return 1e10
            h = np.maximum(variance(q, n, level)[:-1], 1e-9)
            return (np.log(h) + r2[:n] / h).sum()
        q = minimize(loss, q, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-2, "maxiter": 400}).x
        keep = q[0] + q[1] / 2 + q[2]
        out[n:stop] = level + (variance(q, stop, level)[n + 1:] - level) * (1 - keep**MONTH) / (MONTH * (1 - keep))
    return pd.Series(100 * np.sqrt(YEAR * out), index=m.index)


def premium(iv: dict[str, pd.Series], past: dict[str, pd.DataFrame], end: str) -> dict[str, pd.Series]:
    """Expected log(implied / coming variance), learned on the S&P 500 and its VIX since 1990 and used for all funds. The regression sees the VIX
    itself, so it learns how much the VIX knows more than the past does."""
    vix = lab.yahoo("^VIX", end)["close"]

    def table(m, v):
        v = v.reindex(m.index)
        var, x = np.log((v / 100)**2 / YEAR), _inputs(m)
        return np.column_stack([np.ones(len(m)), x[:, :3] - var.to_numpy()[:, None], x[:, 3], np.log(v), np.log(v).diff(5)]), var.to_numpy()
    m = moves("^GSPC", end).loc["1990-01-02":]
    X, var = table(m, vix)
    b = pd.DataFrame(learn(X, _coming(m) - var), index=m.index)
    out = {}
    for s in iv:
        Z, _ = table(past[s], iv[s] * (vix / iv["SPY"]).reindex(iv[s].index))        # the VIX contains the dear far puts: every fund gets the same surcharge
        out[s] = pd.Series(-(Z * b.reindex(past[s].index).to_numpy()).sum(axis=1), index=past[s].index).reindex(iv[s].index)
    return out


def fair(m: pd.DataFrame, forecast: pd.Series, s: pd.DataFrame) -> pd.DataFrame:
    """How dear are the 25-delta put, the straddle and the 25-delta call of the expiry near 30 days? All past months of the fund, each divided by the
    volatility that was forecast for it and multiplied by today's forecast, are the possible outcomes, moved so that the forward price is their mean.
    -> log(volatility in the market / volatility that makes the option worth its mean payoff) for p, a, c."""
    day = forecast.reindex(m.index) / 100 / YEAR**0.5
    z = (m["r"].rolling(MONTH).sum().shift(-MONTH) / (day * MONTH**0.5)).to_numpy()              # row s: the month after s, complete at row s + MONTH
    at = m.index.get_indexer(s.index)
    out = np.full((len(s), 3), np.nan)
    years, now = s["term"].to_numpy() / 365, day.to_numpy()
    iv = s[["p25", "iv30", "c25"]].to_numpy() / 100
    for i, t in enumerate(at):
        if t < 0 or not np.isfinite(now[t]) or not np.isfinite(iv[i]).all() or not np.isfinite(years[i]):
            continue
        q = z[:max(t - MONTH + 1, 0)]
        q = q[np.isfinite(q)]
        if len(q) < 1000:
            continue
        end = np.exp(q * now[t] * np.sqrt(years[i] * YEAR))
        end /= end.mean()
        sd = iv[i] * np.sqrt(years[i])
        K = np.exp([-ndtri(0.75) * sd[0] + sd[0]**2 / 2, 0.0, ndtri(0.75) * sd[2] + sd[2]**2 / 2])
        put = np.array([True, True, False])
        worth = np.array([np.maximum(K[0] - end, 0).mean(), np.maximum(K[1] - end, 0).mean(), np.maximum(end - K[2], 0).mean()])
        out[i] = np.log(sd / _sd(worth, np.ones(3), K, np.ones(3), put))
    return pd.DataFrame(out, index=s.index, columns=["p", "a", "c"])


# ------------------------------------------------------------------------------------------------ dates that are known in advance: no prices
FOMC = """2008 0130 0318 0430 0625 0805 0916 1029 1216   2009 0128 0318 0429 0624 0812 0923 1104 1216   2010 0127 0316 0428 0623 0810 0921 1103 1214
2011 0126 0315 0427 0622 0809 0921 1102 1213   2012 0125 0313 0425 0620 0801 0913 1024 1212   2013 0130 0320 0501 0619 0731 0918 1030 1218
2014 0129 0319 0430 0618 0730 0917 1029 1217   2015 0128 0318 0429 0617 0729 0917 1028 1216   2016 0127 0316 0427 0615 0727 0921 1102 1214
2017 0201 0315 0503 0614 0726 0920 1101 1213   2018 0131 0321 0502 0613 0801 0926 1108 1219   2019 0130 0320 0501 0619 0731 0918 1030 1211
2020 0129 0318 0429 0610 0729 0916 1105 1216   2021 0127 0317 0428 0616 0728 0922 1103 1215   2022 0126 0316 0504 0615 0727 0921 1102 1214
2023 0201 0322 0503 0614 0726 0920 1101 1213   2024 0131 0320 0501 0612 0731 0918 1107 1218   2025 0129 0319 0507 0618 0730 0917 1029 1210
2026 0128 0318 0429 0617 0729 0916 1028 1209"""       # days of the decisions, as they were planned; meetings called at short notice are not in it


def decisions() -> pd.DatetimeIndex:
    out, year = [], ""
    for w in FOMC.split():
        if w[:2] == "20" and int(w) >= 2000:
            year = w
        else:
            out.append(pd.Timestamp(f"{year}{w}"))
    return pd.DatetimeIndex(out)


def third_friday(day: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Of the month of each day."""
    first = day - pd.to_timedelta(day.day - 1, unit="D")
    return first + pd.to_timedelta((4 - first.dayofweek) % 7 + 14, unit="D")


def calendar(d: pd.DatetimeIndex) -> pd.DataFrame:
    """Conditions made of dates alone. The sessions of the exchange are known in advance: the last rows guess them from the weekdays."""
    ahead = [pd.DatetimeIndex([*d[k:], *(d[-1] + pd.offsets.BDay(i) for i in range(1, k + 1))]) for k in range(4)]     # the session itself and the next three
    monday = lambda q: q - pd.to_timedelta(q.dayofweek, unit="D")                                                       # noqa: E731
    out = pd.DataFrame(index=d)
    out["fomc"] = ahead[2].isin(decisions())                                       # two sessions from now: sold at the close before, bought back on the day
    out["opex"] = (monday(ahead[2]) == monday(third_friday(ahead[2]))) & (monday(ahead[1]) < monday(ahead[2]))         # tomorrow ends the week before the expiry
    pause = [(b - a).days >= 3 for a, b in zip(ahead[1:], ahead[2:])]              # a week-end or more after the next session, after the one behind it
    out["break2"], out["break1"] = pause[1], pause[0] | pause[1]
    return out.astype(float)


# ------------------------------------------------------------------------------------------------ the signals, one table per fund
def _z(x: pd.Series, days: int = YEAR) -> pd.Series:
    return (x - x.rolling(days, min_periods=days // 2).mean()) / x.rolling(days, min_periods=days // 2).std()


def _rank(x: pd.Series, days: int = YEAR) -> pd.Series:
    return 100 * x.rolling(days, min_periods=days // 2).rank(pct=True)


def signals(gaps: pd.DataFrame, end: str = DEV_END) -> dict[str, pd.DataFrame]:
    """What the conditions of the engine lines read: known at the close of the row's day, traded at the close of the next one."""
    lab.guard(end)
    S, M = {s: surface(s, end) for s in FUNDS}, {s: moves(s, end) for s in FUNDS}
    iv = {s: S[s]["iv30"].ffill(limit=5) for s in FUNDS}
    H, G, P = {s: har(M[s]) for s in FUNDS}, {s: garch(M[s]) for s in FUNDS}, premium(iv, M, end)
    edge = pd.DataFrame({s: 100 * np.log(iv[s] / H[s].reindex(iv[s].index)) for s in FUNDS})
    level = pd.DataFrame(iv)
    vix, vvix = (lab.yahoo(t, end)["close"] for t in ("^VIX", "^VVIX"))
    total = lambda t: np.log1p((d := lab.yahoo(t, end))["close"].pct_change() + d["dividend"] / d["close"].shift()).cumsum()     # noqa: E731
    bonds = total("IEF") - total("HYG")                                              # rises when corporate bonds are in trouble
    high = vix.rolling(10).max()
    gap = vx_signal(gaps, days=5)
    out = {}
    for s in FUNDS:
        x, m = S[s], M[s]
        d = x.index
        rv = lambda k: 100 * np.sqrt(YEAR * (m["r"]**2).rolling(k).mean()).reindex(d)                                            # noqa: E731
        sig = pd.DataFrame(index=d)
        sig["har"], sig["garch"], sig["trained"] = edge[s].reindex(d), 100 * np.log(iv[s] / G[s].reindex(d)), _rank(P[s])
        sig["best"] = (edge[s] == edge.max(axis=1)).reindex(d).astype(float)
        f = fair(m, H[s], x)
        top = f.max(axis=1)
        for k in "pac":
            sig[f"rich_{k}"] = ((f[k] == top) & (top > 0)).astype(float).where(top.notna())
        sig["spike"] = ((high > 1.25 * vix.rolling(63).mean()) & (vix < 0.9 * high)).astype(float).reindex(d)
        sig["hurt"] = rv(MONTH) - iv[s].shift(MONTH)
        sig["shock"] = (m["r"].abs() / (H[s].shift() / 100 / YEAR**0.5)).reindex(d)
        sig["gamma_rank"], sig["rush_z"] = _rank(x["gamma"]), _z(x["rush"].rolling(5).mean())
        sig["vv_rank"], sig["credit"] = _rank(vvix).reindex(d), (_z(np.log(vix), 126) - _z(bonds.reindex(vix.index), 126)).reindex(d)
        sig["skew_z"], sig["fast"] = _z((x["p25"] - x["c25"]) / x["iv30"]), 100 * rv(5) / iv[s]
        sig = sig.join(calendar(d)).assign(vxgap=gap.reindex(d, method="ffill", limit=3))
        for o in FUNDS:
            if o != s:
                sig[f"rel_{o}"], sig[f"raw_{o}"] = _z(edge[s] - edge[o]).reindex(d), _z(np.log(level[s] / level[o])).reindex(d)
            else:
                sig[f"rel_{o}"] = sig[f"raw_{o}"] = np.nan
        sig["level"] = iv[s].rolling(63, min_periods=20).mean()                       # for the size of the two sides of a pair
        out[s] = sig
    return out


# ------------------------------------------------------------------------------------------------ the VIX future against the options
def vx_left(p: dict) -> pd.Series:
    """Calendar days until the VIX future that the panel holds expires: 30 days before the options of the month after its own. The panel does not
    keep the contract month but marks the night of every roll, and each roll went one month on: MARCH_2007 is the contract of the first day. It is the
    third month most of the time and the second one in the days before the roll."""
    roll = p["roll"]["VX"].loc["2007-01-03":]
    after = MARCH_2007 + 1 + roll.shift(fill_value=0.0).cumsum().astype(int)
    friday = third_friday(pd.DatetimeIndex([f"{m // 12}-{m % 12 + 1:02d}-01" for m in after]))
    today = roll.index.to_numpy().astype("datetime64[D]").astype(int)
    return pd.Series(last_day(friday.strftime("%Y%m%d").astype(int).to_numpy()) - 30.0 - today, index=roll.index)


def vx_gaps(end: str = DEV_END) -> pd.DataFrame:
    """log(VIX future / forward volatility for its 30 days), four times: read off the VIX, VIX3M and VIX6M; the same less what the future is worth less
    because the VIX is uncertain (`fair`); off variance swaps made of SPY's options, on straight lines between two expiries (`exact`) or on one smooth
    curve through all of them (`smooth`)."""
    p = lab.prices(end)
    vx, d = p["price"]["VX"].where(p["ok"]["VX"] == 1), p["price"].index
    left = vx_left(p).reindex(d)
    if (odd := vx.notna() & (left.lt(40) | left.gt(97))).any():                     # 47 to 90 in all years up to 2018; a month is counted wrongly only if a mark is
        warnings.warn(f"the VIX future would expire in {left[odd].iloc[0]:.0f} days on {d[odd][0].date()}: a roll is not marked, or one mark is too many, and every gap after it is wrong")
    left = left.where(lambda x: x.between(30, 100))
    W = {k: lab.yahoo(t, end)["close"].reindex(d)**2 * k for k, t in {30: "^VIX", 93: "^VIX3M", 184: "^VIX6M"}.items()}

    def total(t):                                                                    # variance until day t: a parabola through the three, so that its slope is smooth
        return sum(w * np.prod([(t - o) / (k - o) for o in W if o != k], axis=0) for k, w in W.items())
    f = pd.DataFrame({"family": (total(left + 30) - total(left)) / 30, **_forwards(swaps("SPY", end), left)}, index=d)
    g = f.clip(lower=1 / 30).apply(lambda v: np.log(vx) - np.log(v) / 2)
    return g.assign(fair=g["family"] + (lab.yahoo("^VVIX", end)["close"].reindex(d) / 100)**2 * 30 / 365 / 2)


def _forwards(swap: pd.DataFrame, left: pd.Series) -> dict[str, pd.Series]:
    """Variance per day for the 30 days after the future's expiry, from the swaps of every day."""
    out: dict[str, dict] = {"exact": {}, "smooth": {}}
    for day, g in swap.groupby("date"):
        x, t, w = left.get(day, np.nan), g["left"].to_numpy(float), g["w"].to_numpy()
        if not np.isfinite(x):
            continue
        if t[0] <= x and x + 30 <= t[-1]:
            out["exact"][day] = (np.interp(x + 30, t, w) - np.interp(x, t, w)) / 30
        if (t <= 200).sum() >= 4:
            b = np.polyfit(t[t <= 200], (w / t)[t <= 200], 2)                          # the mean variance until day t is a parabola
            out["smooth"][day] = (np.polyval(b, x + 30) * (x + 30) - np.polyval(b, x) * x) / 30
    return {k: pd.Series(v, dtype=float) for k, v in out.items()}


def vx_signal(gaps: pd.DataFrame, of: str = "family", days: int = 1, window: int = YEAR) -> pd.Series:
    """A gap against its own usual size of the last year, in standard deviations."""
    g = gaps[of]
    return _z(g if days == 1 else g.ffill(limit=5).rolling(days, min_periods=(days + 1) // 2).mean(), window)


def vx_trade(z: pd.Series, end: str = DEV_END) -> pd.Series:
    """Sell the VIX future while it is dearer than usual, buy it while it is cheaper, with the S&P future as a hedge against their common moves."""
    p = lab.prices(end)
    move = {s: (p["chg"][s] / p["price"][s].shift()).where(p["ok"][s] == 1) for s in ("VX", "ES")}
    x = -5 * z.clip(-2, 2)
    table = pd.DataFrame({"VX": x, "ES": -x * move["VX"].rolling(126, min_periods=60).corr(move["ES"])})
    return lab.futures(table, end, start="2007-01-01")["net"]


# ------------------------------------------------------------------------------------------------ from accounts to variants
def scaled(r: pd.Series, lag: int = 1, vol: float = 0.10) -> pd.Series:
    """To 10% volatility a year with what was known when the position was decided."""
    v = (r**2).where(r.abs() > 1e-12)
    risk = np.sqrt(np.maximum(*(v.ewm(span=k, min_periods=40, ignore_na=True).mean() for k in (63, 504)))).ffill().shift(lag + 1)
    return (r / risk * vol / YEAR**0.5).fillna(0.0)


def lines() -> list[str]:
    """Every engine line that the lists need."""
    pairs = [SOLD, BOUGHT] + [f"{side} if={kind}_{o}{sign}" for kind in ("raw", "rel") for o in FUNDS for side, sign in ((SOLD, ">1"), (BOUGHT, "<-1"))]
    return list(dict.fromkeys([x for _, ls, _ in WITH_OPTIONS.values() for x in ls] + pairs))


def minvar(r: pd.Series, vega: pd.Series, fund: pd.Series, cost: float = 1.0) -> pd.Series:
    """An account with a second hedge: as much of the fund as makes up for the usual answer of the volatility to a move of the fund. How strong it is, in
    volatility points per move, is learned from the account's own past; the vega is the one of the close at which the hedge is traded, like the delta."""
    x = vega.shift() * fund
    answer = ((x * r).expanding(YEAR).sum() / (x * x).expanding(YEAR).sum()).shift()
    held = -(answer * vega).fillna(0.0)
    return r + held.shift().fillna(0.0) * fund - held.diff().abs().fillna(0.0) * 0.0002 * cost


def accounts(sig: dict[str, pd.DataFrame], end: str = DEV_END, wanted: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """Daily net return above bills of every engine line on every fund: days x lines."""
    ls = wanted or lines()
    plain = list(dict.fromkeys(x.replace(MINVAR, "") for x in ls))
    text, out = " ; ".join(f"x{i}: {x}" for i, x in enumerate(plain)), {}
    for s in FUNDS:
        d = lab.options(text, s, end, extra=sig[s].drop(columns="level"), days=True)
        r = d[[f"x{i}" for i in range(len(plain))]].set_axis(plain, axis=1)
        out[s] = r.assign(**{x: minvar(r[y], d[f"x{plain.index(y)}.vega"], d["fund"], lab._stress["cost"]) for x in ls if (y := x.replace(MINVAR, "")) != x})
    return out


def variants(acc: dict[str, pd.DataFrame], sig: dict[str, pd.DataFrame], lag: int = 1, vx: pd.DataFrame | None = None) -> pd.DataFrame:
    """One column per variant, each at about 10% volatility."""
    out = {}
    for name, (_, ls, _) in WITH_OPTIONS.items():
        each = pd.DataFrame({s: scaled(acc[s][ls].mean(axis=1), lag) for s in FUNDS})
        out[name] = each.mean(axis=1)                                                 # a fund that has not started yet is left out, not counted as 0
    size = pd.DataFrame({s: 15 / sig[s]["level"].shift(lag + 1) for s in FUNDS})        # the same vega on both sides of a pair
    for name, (_, how, _) in PAIRS.items():
        legs = []
        for a, b in (("SPY", name[4:].upper()),) if how == "always" else (("SPY", "QQQ"), ("SPY", "IWM"), ("QQQ", "IWM")):
            one = lambda s, o: acc[s][[f"{SOLD} if={how}_{o}>1", f"{BOUGHT} if={how}_{o}<-1"]].sum(axis=1, min_count=1)               # noqa: E731
            x, y = (acc[a][SOLD], acc[b][BOUGHT]) if how == "always" else (one(a, b), one(b, a))
            legs.append(scaled((x * size[a] + y * size[b]).dropna(), lag))
        out[name] = pd.concat(legs, axis=1, sort=True).mean(axis=1)
    d = pd.DataFrame(out)
    good = [k for k, v in {**FIRST, **PAIRS}.items() if v[0] == "+"]
    d["everything"] = scaled(d[good].mean(axis=1), lag)                                # all ideas with an expected plus in equal parts: nothing is chosen
    if vx is not None:
        d = d.join(vx.cumsum().reindex(d.index, method="ffill").diff())                 # on some half-holidays only the futures trade: their profit counts on the next day
        d["second_all"] = scaled(d[[*SECOND, "vx_gap"]].mean(axis=1), lag)
        d["book"] = scaled(d[list(BOOK)].mean(axis=1), lag)
    return d.fillna(0.0)


# ------------------------------------------------------------------------------------------------ everything
def lists_a_to_c(end: str) -> pd.DataFrame:
    p = lab.prices(end)
    f = forecasts(lab.yahoo("SPY", end), p["price"]["_VIX"])
    out = {k: lab.futures(x, end, start="2007-01-01")["net"] for k, x in vix_views(p, f).items()} | term_funds(end, p)
    if have_chains(end):
        out |= with_options(end)
    return pd.DataFrame(out).sort_index().loc["2007":end]


def lists_d_to_h(end: str) -> pd.DataFrame:
    gaps = vx_gaps(end)
    sig = signals(gaps, end)
    vx = pd.DataFrame({k: vx_trade(vx_signal(gaps, **s), end) for k, (_, s, _) in {**VX, **VX_CHECKS}.items()})
    return variants(accounts(sig, end), sig, 1 + lab._stress["delay"], vx)


def run(end: str = DEV_END) -> pd.DataFrame:
    lab.guard(end)
    out = [lists_a_to_c(end)]
    if have_chains(end):
        out.append(lists_d_to_h(end))
    else:
        print("option_volatility: no option files of SPY, QQQ and IWM on this computer; the variants of the lists C to H, the book among them, are MISSING from this table", file=sys.stderr)
    return pd.concat(out, axis=1).sort_index().fillna(0.0)


def main() -> int:
    lab.finish("option_volatility", run(), CANDIDATES, TRIED)
    return 0


if __name__ == "__main__":
    sys.exit(main())
