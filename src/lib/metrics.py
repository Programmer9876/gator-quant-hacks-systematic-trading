"""
metrics.py -- performance metrics for the event-trade backtester.

Plain pandas/numpy on top of the Series engine.run_trades() produces (daily net/gross returns,
per-trade returns). See notes/ENGINE_SPEC.md "Module: src/lib/metrics.py".
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import t as student_t


def drawdown_series(daily_ret: pd.Series) -> pd.Series:
    """Drawdown of cumprod(1+r) from its running peak, as a <= 0 fraction series (same index).

    Equity starts at 1.0 BEFORE the first return is applied, so that starting value is itself a
    peak -- a loss on day 1 is a real drawdown, not a free pass. Using curve.cummax() alone misses
    this (its "peak" on day 1 is whatever day 1's own equity is, even if that's already a loss), so
    the running peak is clipped to never fall below the starting equity of 1.0.
    """
    curve = (1.0 + daily_ret.fillna(0.0)).cumprod()
    running_max = curve.cummax().clip(lower=1.0)
    return curve / running_max - 1.0


def _std_is_zero(std: float, values) -> bool:
    """True if `std` is zero up to floating-point noise RELATIVE to the series' own size.

    Plain `std > 0` is defeated by float noise: pandas' std(ddof=1) of 100 identical 0.001 values
    comes back ~2.2e-19 instead of exactly 0, which (mean / 2.2e-19) turns into a Sharpe/t-stat in
    the 1e16 range instead of the NaN a truly-constant series should report. NaN std (e.g. n<2)
    also counts as "zero" here (not > tol), matching the old `std_d > 0` guard's behavior for NaN.

    The tolerance is scale-invariant (round-6 fix): tol = 1e-12 * max(|values|), the series' own
    magnitude (which is always >= |mean|). The old `1e-12 * max(1.0, |mean|)` was an ABSOLUTE
    1e-12 floor for any series of returns smaller than 1, so a genuinely varying series of tiny
    returns (e.g. `summarize(1e-11 * r)`) was reported as constant (Sharpe NaN) while `summarize(r)`
    gave a number -- but Sharpe/t-stats do not depend on the unit the returns are measured in.
    Float noise on a constant series is ~1e-16 of its size, so 1e-12 of the size still catches it.
    """
    vals = np.asarray(values, dtype=float)
    scale = float(np.nanmax(np.abs(vals))) if len(vals) else 0.0
    tol = 1e-12 * scale
    return not (std > tol)


def vol_target(daily_ret_unscaled: pd.Series, target: float = 0.10, lookback: int = 60, cap: float = 5.0,
               in_position: pd.Series | None = None) -> pd.Series:
    """
    Scale factor scale_t = target / realized_ann_vol_t, where realized_ann_vol_t is computed from
    returns UP TO t-1 only (never t itself -- no look-ahead), clipped at `cap`.
    Multiply this by daily_ret_unscaled to get the vol-targeted return series: NaN where there isn't
    yet `lookback` days of history (left to the caller to decide how to treat, e.g. drop or treat as 0).

    Flat days count as returns of 0 (the pre-registered rule), so after a long flat spell the measured
    volatility is 0 and the book restarts at exactly `cap` (5x on 2022-01-03, after the COVID pause).
    in_position (optional, True on the sessions with an open position) measures the volatility on the
    last `lookback` of those sessions instead and carries it through flat spells.

    net return x scale charges costs only in proportion to the scale: see scaling_costs().
    """
    if in_position is None:
        vol = daily_ret_unscaled.rolling(lookback).std(ddof=1)
    else:
        held = daily_ret_unscaled[in_position.reindex(daily_ret_unscaled.index, fill_value=False).astype(bool)]
        vol = held.rolling(lookback).std(ddof=1).reindex(daily_ret_unscaled.index).ffill()
    realized_vol = vol.shift(1) * np.sqrt(252)
    scale = (target / realized_vol).clip(upper=cap)
    return scale


def summarize(daily_ret: pd.Series, trade_ret: pd.Series | None = None, periods: int = 252) -> dict:
    """
    daily_ret: one row per session, daily return as a fraction of base notional.
    trade_ret: optional, one row per trade, per-trade return (gross or net -- caller's choice;
        call this twice, once per each, to get both mean_trade_gross and mean_trade_net for runlog).
    Returns a flat dict: ann_return, ann_vol, sharpe, max_drawdown (<=0), calmar, exposure_share,
    and (if trade_ret given) n_trades, hit_rate, mean_trade, trade_t_stat, trade_sharpe_ann.
    """
    daily_ret = daily_ret.dropna()
    out = {}
    if len(daily_ret) == 0:
        out.update(ann_return=np.nan, ann_vol=np.nan, sharpe=np.nan, max_drawdown=np.nan,
                    calmar=np.nan, exposure_share=np.nan)
    else:
        mean_d = daily_ret.mean()
        std_d = daily_ret.std(ddof=1)
        ann_return = mean_d * periods
        ann_vol = std_d * np.sqrt(periods)
        sharpe = np.nan if _std_is_zero(std_d, daily_ret) else (mean_d / std_d * np.sqrt(periods))
        dd = drawdown_series(daily_ret)
        max_dd = dd.min() if len(dd) else np.nan
        calmar = (ann_return / abs(max_dd)) if pd.notna(max_dd) and max_dd != 0 else np.nan
        exposure_share = float((daily_ret != 0).sum()) / len(daily_ret)
        out.update(ann_return=ann_return, ann_vol=ann_vol, sharpe=sharpe, max_drawdown=max_dd,
                    calmar=calmar, exposure_share=exposure_share)

    if trade_ret is not None:
        trade_ret = trade_ret.dropna()
        n = len(trade_ret)
        out["n_trades"] = n
        if n > 0:
            t_mean = trade_ret.mean()
            t_std = trade_ret.std(ddof=1)
            t_std_nonzero = n > 1 and not _std_is_zero(t_std, trade_ret)
            out["hit_rate"] = float((trade_ret > 0).sum()) / n
            out["mean_trade"] = t_mean
            out["trade_t_stat"] = (t_mean / (t_std / np.sqrt(n))) if t_std_nonzero else np.nan
            # Annualize the trade-level Sharpe using trades/year inferred from the trade dates if the
            # index is datetime-like, else from the daily_ret span, else a session-count fallback.
            if t_std_nonzero:
                span_years = np.nan
                if isinstance(trade_ret.index, pd.DatetimeIndex) and trade_ret.index.max() > trade_ret.index.min():
                    span_years = (trade_ret.index.max() - trade_ret.index.min()).days / 365.25
                elif isinstance(daily_ret.index, pd.DatetimeIndex) and len(daily_ret) > 1:
                    span_years = (daily_ret.index.max() - daily_ret.index.min()).days / 365.25
                elif len(daily_ret) > 1:
                    # Neither index is datetime-like (e.g. plain RangeIndex) -- assume each daily_ret
                    # row is one session and `periods` sessions make a year.
                    span_years = len(daily_ret) / periods
                trades_per_year = (n / span_years) if span_years and span_years > 0 else np.nan
                out["trade_sharpe_ann"] = (t_mean / t_std * np.sqrt(trades_per_year)) if pd.notna(trades_per_year) else np.nan
            else:
                out["trade_sharpe_ann"] = np.nan
        else:
            out.update(hit_rate=np.nan, mean_trade=np.nan, trade_t_stat=np.nan, trade_sharpe_ann=np.nan)

    return out


def capacity_curve(run_fn, notionals=(1e5, 2.5e5, 5e5, 1e6, 2e6, 5e6, 1e7, 2e7)) -> pd.DataFrame:
    """
    run_fn(notional) -> BacktestResult. Returns a DataFrame, one row per notional, with the net
    summarize() stats (net Sharpe, ann_return, max_drawdown, n_trades, ...) at that size.
    """
    rows = []
    for notional in notionals:
        result = run_fn(notional)
        daily_net = result.daily["net_ret"] if len(result.daily) else pd.Series(dtype=float)
        if len(result.trades):
            ok = result.trades["skipped_reason"] == ""
            trade_net = result.trades.loc[ok, "net_ret"]
        else:
            trade_net = pd.Series(dtype=float)
        stats = summarize(daily_net, trade_net)
        rows.append({"notional": notional, **stats})
    return pd.DataFrame(rows)


def newey_west_t(series: pd.Series, lags: int = 5) -> float:
    """HAC (Newey-West) t-stat for the null that the mean of `series` is zero."""
    s = pd.Series(series).dropna()
    if len(s) < 2:
        return float("nan")
    # A (near-)constant series has a (near-)zero HAC variance too -- without this guard the ratio
    # below is a finite-but-astronomical number (~1e16) from float noise, not the NaN/inf a truly
    # constant series should report (same floating-point pitfall as summarize()'s sharpe/t-stat).
    if _std_is_zero(s.std(ddof=1), s):
        return float("nan")
    x = np.ones(len(s))
    model = sm.OLS(s.values, x).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(model.tvalues[0])


def trade_p_value(t_stat: float, n: int) -> float:
    """Two-sided p-value of summarize()'s plain trade_t_stat against Student's t with n - 1 degrees of freedom.
    Below about 50 trades judge a mean trade by this and not by newey_west_t against 1.96: with so few trades the
    Newey-West variance comes out too small and a true zero looks significant 11% (33 trades) to 31% (7 trades) of the
    time instead of 5%."""
    if n < 2 or not np.isfinite(t_stat):
        return float("nan")
    return float(2.0 * student_t.sf(abs(t_stat), n - 1))


# =================================================================================================
# D51 half-Kelly sizing (owner 14:35, pre-registered before any real P&L) and the Kelly fraction a
# volatility target implies.  All estimates use PAST daily net returns of the book only.
# =================================================================================================
def count_return_episodes(daily_ret: pd.Series) -> pd.Series:
    """Number of finished 'episodes' (runs of consecutive non-zero daily returns) strictly BEFORE each day.
    A stand-in for 'trades closed so far' when the trade table is not at hand: a book that is flat (exactly 0)
    between trades shows one run per trade (back-to-back trades merge into one run, so this undercounts)."""
    nz = (daily_ret.fillna(0.0) != 0).to_numpy()
    ended = np.zeros(len(nz), dtype=int)           # 1 on the first flat day after a run
    for i in range(1, len(nz)):
        ended[i] = int(nz[i - 1] and not nz[i])
    # a run that ended on day i is complete from day i on; "before day t" = completed on days <= t-1
    done = np.cumsum(ended)
    out = np.zeros(len(nz), dtype=int)
    out[1:] = done[:-1]
    return pd.Series(out, index=daily_ret.index)


def half_kelly_scale(daily_ret: pd.Series, kelly_multiple: float = 0.5, cap: float = 4.0,
                     warmup_months: float = 12.0, warmup_trades: int = 10,
                     trade_close_dates=None) -> pd.Series:
    """D51 capital fraction for each day t:  f_t = kelly_multiple * max(0, mu_{t-1}) / sigma2_{t-1},  capped at `cap`.

    mu_{t-1} and sigma2_{t-1} are the EXPANDING mean and variance (ddof=1) of the book's daily net returns at BASE
    sizing up to and including day t-1 -- never day t itself, so nothing after t-1 can change f_t (the canary test
    perturbs later returns).  Daily returns include the flat days (zeros), so mu and sigma2 are per-day numbers and
    f = mu/sigma2 is the continuous-time Kelly leverage.
    Warm-up: until the history is at least `warmup_months` long OR at least `warmup_trades` trades have closed (the
    earlier of the two), f = 1.0 (the base sizing).  `trade_close_dates` = the exit days of the book's trades; if
    omitted, completed non-zero return runs stand in for trades (count_return_episodes).
    f = 0 when the past mean is not positive or the past variance is 0.  Multiply the day's base-sized return by f_t."""
    r = daily_ret.astype(float).fillna(0.0)
    mu = r.expanding().mean().shift(1)
    var = r.expanding().var(ddof=1).shift(1)
    raw = kelly_multiple * mu.clip(lower=0.0) / var.where(var > 0)
    f = raw.fillna(0.0).clip(upper=cap)
    if len(r) == 0:
        return f
    idx = pd.DatetimeIndex(r.index)
    months_seen = pd.Series((idx - idx[0]).days / 30.4375, index=r.index)
    if trade_close_dates is None:
        n_closed = count_return_episodes(r)
    else:
        closes = np.sort(pd.to_datetime(pd.Series(list(trade_close_dates))).dropna().to_numpy())
        n_closed = pd.Series(np.searchsorted(closes, idx.to_numpy(), side="left"), index=r.index)   # closes strictly before day t
    warm = (months_seen < warmup_months) & (n_closed < warmup_trades)
    return f.where(~warm, 1.0)


def half_kelly_returns(daily_ret: pd.Series, **kwargs) -> pd.DataFrame:
    """DataFrame(base_ret, kelly_fraction, kelly_ret): kelly_ret = kelly_fraction * base_ret (D51)."""
    f = half_kelly_scale(daily_ret, **kwargs)
    base = daily_ret.astype(float).fillna(0.0)
    return pd.DataFrame({"base_ret": base, "kelly_fraction": f, "kelly_ret": base * f})


def implied_kelly_fraction(target_vol: float, sharpe: float) -> float:
    """Fraction of FULL Kelly that a volatility target implies: scaling a strategy with Sharpe S to volatility
    sigma_T gives leverage sigma_T / sigma, and full Kelly is mu / sigma^2 = S / sigma, so the fraction is
    sigma_T / S.  Half-Kelly <=> target volatility = Sharpe / 2.  NaN when the Sharpe is not positive."""
    if sharpe is None or not np.isfinite(sharpe) or sharpe <= 0:
        return float("nan")
    return float(target_vol / sharpe)


def implied_kelly_series(daily_ret: pd.Series, target_vol: float = 0.10, periods: int = 252) -> pd.Series:
    """Past-only version of implied_kelly_fraction: target_vol / (expanding annualised Sharpe up to t-1)."""
    r = daily_ret.astype(float).fillna(0.0)
    sr = (r.expanding().mean() / r.expanding().std(ddof=1)).shift(1) * np.sqrt(periods)
    return (target_vol / sr).where(sr > 0)


# =================================================================================================
# Turnover
# =================================================================================================
def turnover(trades: pd.DataFrame, base_notional: float = 1_000_000.0, years: float | None = None,
             scale: pd.Series | None = None) -> dict:
    """Annual turnover = traded notional per year / capital.

    FORMULA.  For each executed trade (skipped_reason == ""):
        traded_notional = 2 x |weight| x base_notional x (1 + hedge_ratio) x scale(d0)
    (2 = entry + exit; the basket leg is |weight| x base_notional, the hedge leg is hedge_ratio x that; the exit is
    valued at the entry notional, i.e. price drift between entry and exit is ignored).  Then
        turnover = sum(traded_notional) / years / capital,   capital = base_notional (the sizing capital).
    `years` defaults to (last exit - first entry) / 365.25 over the executed trades.  `scale` is an optional
    leverage series (vol target, Kelly) looked up at each trade's entry day d0 (last value on/before d0; 1.0 if none).
    Returns turnover (two-sided, buys + sells), one_sided (= turnover / 2), n_trades, years."""
    if trades is None or len(trades) == 0:
        return {"turnover": float("nan"), "one_sided": float("nan"), "n_trades": 0, "years": float("nan")}
    ok = trades[trades["skipped_reason"].fillna("") == ""].copy()
    if len(ok) == 0:
        return {"turnover": float("nan"), "one_sided": float("nan"), "n_trades": 0, "years": float("nan")}
    d0 = pd.to_datetime(ok["d0"])
    d1 = pd.to_datetime(ok["d1"])
    mult = np.ones(len(ok))
    if scale is not None:
        s_ = scale.sort_index()
        pos = s_.index.searchsorted(d0.to_numpy(), side="right") - 1
        vals = s_.to_numpy(dtype=float)
        mult = np.where(pos >= 0, vals[np.clip(pos, 0, None)], 1.0)
        mult = np.where(np.isfinite(mult), mult, 1.0)
    hedge = ok["hedge_ratio"].fillna(0.0).abs().to_numpy()
    traded = 2.0 * ok["weight"].abs().to_numpy() * float(base_notional) * (1.0 + hedge) * mult
    if years is None:
        years = (d1.max() - d0.min()).days / 365.25
    t = float(traded.sum() / years / float(base_notional)) if years and years > 0 else float("nan")
    return {"turnover": t, "one_sided": t / 2.0 if np.isfinite(t) else float("nan"),
            "n_trades": int(len(ok)), "years": float(years)}


# =================================================================================================
# Costs of a book whose size follows a daily factor (volatility target, half-Kelly)
# =================================================================================================
LEG_COLUMNS = ["symbol", "notional", "sigma_daily", "adv_dollars", "d0", "d1"]


def trade_legs(trades: pd.DataFrame, legs, prices, base_notional: float = 1_000_000.0) -> pd.DataFrame:
    """One row per leg of every executed trade, as engine.run_trades sized it: `notional` = unsigned dollars at the
    fill, sigma_daily / adv_dollars = the values its costs were computed with (sessions before d0)."""
    from src.lib.engine import _active_symbols, _to_naive_date
    rows = []
    for t in trades[trades["skipped_reason"].fillna("") == ""].itertuples():
        side_usd = abs(t.weight) * float(base_notional)
        sides = [(legs.long_basket, side_usd)]
        if legs.hedge_mode != "none":
            sides.append((legs.hedge, side_usd * abs(t.hedge_ratio)))
        for names, usd in sides:
            active = _active_symbols(names, legs.universe_filter, _to_naive_date(t.info_ts))
            for sym in active:
                sigma, adv = prices.sigma_adv(sym, t.d0)
                rows.append({"symbol": sym, "notional": usd / len(active), "sigma_daily": sigma, "adv_dollars": adv,
                             "d0": t.d0, "d1": t.d1})
    return pd.DataFrame(rows, columns=LEG_COLUMNS)


def scaling_costs(leg_table: pd.DataFrame, scale: pd.Series, costs, capital: float) -> pd.Series:
    """Costs per session, as a fraction of `capital`, that `net return x factor` leaves out. Subtract them:

        true net return = net return x factor - scaling_costs(...)

    The engine priced every leg at factor 1. With the factor f_t (`scale`, one value per session) a leg of N dollars
      - is bought on d0 and closed on d1 at f x N: the side cost of f x N dollars is due, not f x the side cost of
        N dollars (impact per dollar grows with the size);
      - is re-sized on every other session it is open: the side cost of |f_t - f_(t-1)| x N dollars.
    Borrow is proportional to the size, so net return x factor already contains factor x borrow.
    A session without a factor (NaN, the warm-up) is outside the book: a trade already open when the factor starts is
    bought on that session. Sizes, sigma and ADV are those of the fill, and every trade pays for itself (no netting
    between sleeves), both as in the engine. Can be negative on a day: below factor 1 the engine charged too much."""
    f = scale.astype(float).fillna(0.0).to_numpy()
    out = np.zeros(len(f))
    for leg in leg_table.itertuples():
        def side_usd(dollars):
            return costs.side_cost(leg.symbol, dollars, leg.sigma_daily, leg.adv_dollars) * dollars
        i, j = scale.index.get_loc(leg.d0), scale.index.get_loc(leg.d1)      # KeyError: the trade is not in this book
        for k in (i, j):
            out[k] += side_usd(f[k] * leg.notional) - f[k] * side_usd(leg.notional)
        for k in range(i + 1, j + 1):
            if f[k] != f[k - 1]:
                out[k] += side_usd(abs(f[k] - f[k - 1]) * leg.notional)
    return pd.Series(out / float(capital), index=scale.index)
