"""
step4_blend_framework.py -- HANDOFF Step 4 "blend": re-run the owner's own backtrader-starter
example strategies (dual_ma.py on SPY, the momentum-rotation portfolio.py) using PLAIN backtrader
fed from data/ohlcv_daily.csv (yfinance-sourced daily bars, same file src.lib.prices.PriceStore
reads) -- NEVER the WebullData feed ("do not use Webull" -- and the real `webull` SDK it needs
isn't even installed in this environment). Their combined daily returns stand in for "the existing
portfolio" (ANALYSIS_PLAN Step 4: "the repo has no live portfolio ... use the owner framework's
example strategies [...] re-run on yfinance daily data, and report blended Sharpe/MDD/correlation")
so our combined casino-jets strategy's correlation and blended Sharpe/MDD against it can be
reported. Dev period only (RULES: development sample only).

Owned files: this script, tests/test_step4_blend_framework.py (grouped with
tests/test_step4_metrics.py's suite as this step's tests).

Two integration points worked around WITHOUT touching anything under _framework/ (not ours to
own or edit -- see HANDOFF "Don't edit files other jobs own"):

  1. `webull_bt/__init__.py` eagerly imports its `WebullData` feed and `WebullBroker`, which in
     turn import the real `webull` trading SDK package -- not installed here, and we're told not
     to use it anyway. Both strategy files only actually need two pure, data-free utility
     functions from `webull_bt.timeutils` (`decode_trading_session`, `to_market_tz`) and a trivial
     `webull_bt.logging_utils.get_logger`. `_install_webull_bt_stub()` plants minimal,
     behavior-identical stand-ins for exactly those three names directly into `sys.modules`
     *before* the strategy files are loaded, so their `from webull_bt.x import y` lines resolve
     without ever importing the real package (and the two stand-ins are copied verbatim from
     webull_bt/timeutils.py's own encode table, not reinvented).
  2. `dual_ma.py`'s strategy reads `data.trading_session[0]` on every bar (a Webull-feed-only
     line). `_SessionPandasData` below is a `bt.feeds.PandasData` subclass that adds that same
     line, fed a constant 0 ("no session" -- exactly what Webull's own daily bars decode to, per
     its own docstring: "Daily bars and above do not carry a session [...] which decodes to \"\"")
     from an extra all-zero DataFrame column, so the strategy file runs completely unmodified.

Pure, fake-data-testable functions: `run_dual_ma`, `run_portfolio_momentum`,
`existing_portfolio_returns`, `blend_report`. `main()` wires them to data/ohlcv_daily.csv and (if
src/step4_metrics.py has already produced it) results/tables/combined_daily_returns.csv.
Run for real with: python -m src.step4_blend_framework
"""
from __future__ import annotations

import importlib.util
import logging
import sys
import types
from datetime import timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import backtrader as bt
import numpy as np
import pandas as pd

from src.config import DATA, DEV_END, ROOT, TABLES
from src.lib import metrics as metrics_mod

FRAMEWORK_STRATEGIES_DIR = (
    ROOT / "_framework" / "gqh-webull-backtrader-starter" / "examples" / "strategies"
)
# A small, liquid, generic equity/ETF basket (all present in data/ohlcv_daily.csv) for the
# momentum-rotation "existing portfolio" proxy -- deliberately NOT our own traded names
# (MGM/WYNN/RRR/BYD), since this is meant to stand in for an unrelated existing book, not a copy
# of the casino-jets strategy's own universe.
DEFAULT_PORTFOLIO_BASKET = ("SPY", "JETS", "XLY", "CHDN", "PENN", "LVS", "CZR", "MLCO")


# =================================================================================================
# Integration point 1: a webull_bt stub with no dependency on the real `webull` SDK
# =================================================================================================
def _install_webull_bt_stub() -> None:
    """See module docstring, integration point 1. No-op if webull_bt is already in sys.modules
    (e.g. the real SDK IS installed in some environment, or a previous call already ran)."""
    if "webull_bt" in sys.modules:
        return
    pkg = types.ModuleType("webull_bt")
    pkg.__path__ = []  # mark as a package so `webull_bt.x` submodule imports are legal
    sys.modules["webull_bt"] = pkg

    logging_utils = types.ModuleType("webull_bt.logging_utils")
    logging_utils.get_logger = lambda name: logging.getLogger(f"webull.{name.rsplit('.', 1)[-1]}")
    sys.modules["webull_bt.logging_utils"] = logging_utils
    pkg.logging_utils = logging_utils

    timeutils = types.ModuleType("webull_bt.timeutils")
    # Copied verbatim from the real webull_bt/timeutils.py's own encode table.
    _CODES = {"": 0, "PRE": 1, "RTH": 2, "ATH": 3, "OVN": 4}
    _NAMES = {v: k for k, v in _CODES.items()}

    def to_market_tz(dt):
        if dt is None:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(ZoneInfo("America/New_York"))

    def decode_trading_session(code):
        try:
            return _NAMES.get(int(code), "UNKNOWN")
        except (TypeError, ValueError):
            return "UNKNOWN"

    timeutils.to_market_tz = to_market_tz
    timeutils.decode_trading_session = decode_trading_session
    sys.modules["webull_bt.timeutils"] = timeutils
    pkg.timeutils = timeutils


def _load_strategy_class(filename: str, module_name: str):
    """Load examples/strategies/<filename>.py as a standalone module (bypassing _framework's own
    package `__init__.py`s entirely -- see integration point 1) and return its `STRATEGY_CLASS`.
    Cached in `sys.modules` under `module_name` so repeated calls (e.g. from tests, or calling
    `run_dual_ma` more than once) don't re-exec the file.
    """
    _install_webull_bt_stub()
    if module_name in sys.modules:
        return sys.modules[module_name].STRATEGY_CLASS
    path = FRAMEWORK_STRATEGIES_DIR / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    try:
        spec.loader.exec_module(mod)
        return mod.STRATEGY_CLASS
    except BaseException:
        sys.modules.pop(module_name, None)     # or the next call finds the half-loaded module and hides the real error
        raise


# =================================================================================================
# Integration point 2: a PandasData feed carrying the Webull-only `trading_session` line
# =================================================================================================
class _SessionPandasData(bt.feeds.PandasData):
    """`bt.feeds.PandasData` + the `trading_session` line dual_ma.py reads every bar. The line
    must be backed by an actual DataFrame column (a bare param of -1, "no column", leaves the line
    permanently NaN, which dual_ma's `int(code)` call would crash on) -- see `_wide_ohlcv`, which
    adds a constant 0.0 column for exactly this.
    """
    lines = ("trading_session",)
    params = (("trading_session", "trading_session"),)


def _wide_ohlcv(df_long: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """data/ohlcv_daily.csv's long format (date, ticker, open, high, low, close, adj_close,
    volume, dollar_volume) -> one symbol's wide DataFrame indexed by date, with the constant
    trading_session=0 column `_SessionPandasData` needs.

    REVIEW FIX (tests/test_step4_review.py::test_momentum_proxy_has_no_fake_split_loss): open/
    high/low/close are scaled by the per-row `adj_close / close` ratio (the standard
    backward-adjustment used everywhere else in this repo), not passed through raw. This file's
    `close` is NOT split-adjusted (e.g. CHDN -66% on 2019-01-28, -51% on 2023-05-22 are stock
    splits, not real P&L), so an unmodified close/open/high/low would book a fake one-day loss
    whenever a held name split, corrupting the "existing portfolio" proxy's returns (and, via
    `blend_report`, our own blended MDD/Sharpe/correlation deliverables). Scaling every OHLC
    field by the same ratio keeps each bar's own internal shape (high >= open/close >= low) while
    making day-over-day returns match `adj_close`'s -- which also folds dividends back in (e.g.
    for SPY in `run_dual_ma`), matching how a real portfolio's total return behaves.
    """
    sub = df_long.loc[df_long["ticker"] == symbol].copy()
    if sub.empty:
        raise ValueError(f"No rows for ticker {symbol!r} in the OHLCV data")
    sub["date"] = pd.to_datetime(sub["date"])
    sub = sub.sort_values("date").set_index("date")
    adj_factor = sub["adj_close"] / sub["close"]
    for col in ("open", "high", "low", "close"):
        sub[col] = sub[col] * adj_factor
    sub["trading_session"] = 0.0
    return sub[["open", "high", "low", "close", "volume", "trading_session"]]


def _daily_returns_from_result(strat) -> pd.Series:
    """A finished `cerebro.run()` strategy instance's TimeReturn analyzer -> a daily return
    pd.Series indexed by normalized date, ascending."""
    analysis = strat.analyzers.timereturn.get_analysis()
    s = pd.Series(analysis, dtype=float)
    s.index = pd.to_datetime([pd.Timestamp(d).normalize() for d in s.index])
    return s.sort_index()


# =================================================================================================
# Pure(ish) runners -- take an already-loaded long OHLCV DataFrame, never read a file themselves,
# so tests can hand them a small synthetic one.
# =================================================================================================
def run_dual_ma(df_long: pd.DataFrame, symbol: str = "SPY", cash: float = 1_000_000.0,
                 percents: float = 95.0, short_period: int = 5, long_period: int = 20) -> pd.Series:
    """Run the owner's `DualMovingAverageStrategy` (examples/strategies/dual_ma.py), UNMODIFIED,
    on one symbol from a data/ohlcv_daily.csv-shaped `df_long`. A `PercentSizer` is added here (by
    us, the runner -- not a change to the strategy file) so its position is a meaningful fraction
    of the book; the strategy's own `self.buy(data=data)` has no size of its own and would
    otherwise fall back to backtrader's 1-share default, making the position (and its return
    contribution) economically negligible no matter the price series. Returns a daily return
    Series.
    """
    strategy_class = _load_strategy_class("dual_ma.py", "owner_dual_ma")
    cerebro = bt.Cerebro(stdstats=False)
    cerebro.broker.setcash(cash)
    cerebro.addsizer(bt.sizers.PercentSizer, percents=percents)
    cerebro.adddata(_SessionPandasData(dataname=_wide_ohlcv(df_long, symbol)), name=symbol)
    cerebro.addstrategy(strategy_class, short_period=short_period, long_period=long_period)
    cerebro.addanalyzer(bt.analyzers.TimeReturn, _name="timereturn", timeframe=bt.TimeFrame.Days)
    result = cerebro.run()
    return _daily_returns_from_result(result[0])


def run_portfolio_momentum(df_long: pd.DataFrame, symbols=None, cash: float = 1_000_000.0,
                            **strategy_kwargs) -> pd.Series:
    """Run the owner's `PortfolioMomentumStrategy` (examples/strategies/portfolio.py), UNMODIFIED,
    across `symbols` (default `DEFAULT_PORTFOLIO_BASKET`) from a data/ohlcv_daily.csv-shaped
    `df_long`. Unlike `run_dual_ma`, no extra sizer is needed -- the strategy already sizes with
    `order_target_percent`, a fraction of portfolio value. Returns a daily return Series.
    """
    symbols = list(symbols) if symbols is not None else list(DEFAULT_PORTFOLIO_BASKET)
    strategy_class = _load_strategy_class("portfolio.py", "owner_portfolio")
    cerebro = bt.Cerebro(stdstats=False)
    cerebro.broker.setcash(cash)
    for sym in symbols:
        cerebro.adddata(_SessionPandasData(dataname=_wide_ohlcv(df_long, sym)), name=sym)
    cerebro.addstrategy(strategy_class, **strategy_kwargs)
    cerebro.addanalyzer(bt.analyzers.TimeReturn, _name="timereturn", timeframe=bt.TimeFrame.Days)
    result = cerebro.run()
    return _daily_returns_from_result(result[0])


def existing_portfolio_returns(dual_ma_ret: pd.Series, portfolio_ret: pd.Series) -> pd.Series:
    """The "existing portfolio" proxy (ANALYSIS_PLAN Step 4: "the repo has no live portfolio ...
    use the owner framework's example strategies [...] as a proxy"): equal-weight average of the
    two example strategies' daily returns, aligned on their union of dates (0-filled -- a date
    where only one series has a return is simply a day the other strategy was flat or not yet
    warmed up, not missing data).
    """
    aligned = pd.concat({"dual_ma": dual_ma_ret, "portfolio_momentum": portfolio_ret}, axis=1, sort=True).fillna(0.0)
    return aligned.mean(axis=1)


def blend_report(our_combined: pd.Series, existing_portfolio: pd.Series, weight_ours: float = 0.5) -> dict:
    """Correlation of our combined casino-jets strategy to the "existing portfolio" proxy, and the
    blended Sharpe/MDD/Calmar of combining the two at `weight_ours` / (1 - weight_ours) (default:
    equal weight, matching this step's own sleeve-combination convention in step4_metrics.py).
    Aligned on the INTERSECTION of dates: unlike step4_metrics.combined_portfolio's sleeves (all
    legs of one engine's own `daily` table, where "absent" unambiguously means "flat"), these are
    two independently-built return series from different runners, so there's no shared convention
    to 0-fill a day only one of them covers with. `ours_*` and `existing_*` are the same statistics of each
    of the two alone on the same days: only next to them does the blend say whether adding ours helped.
    """
    alone = ("sharpe", "max_drawdown", "calmar", "ann_return", "ann_vol")
    aligned = pd.concat({"ours": our_combined, "existing": existing_portfolio}, axis=1, sort=True).dropna()
    if aligned.empty:
        return {"n_days": 0, "correlation": np.nan, "weight_ours": weight_ours,
                "sharpe": np.nan, "max_drawdown": np.nan, "calmar": np.nan,
                "ann_return": np.nan, "ann_vol": np.nan,
                **{f"{who}_{k}": np.nan for who in ("ours", "existing") for k in alone}}
    blended = weight_ours * aligned["ours"] + (1.0 - weight_ours) * aligned["existing"]
    stats = metrics_mod.summarize(blended)
    return {
        "n_days": len(aligned),
        "correlation": float(aligned["ours"].corr(aligned["existing"])),
        "weight_ours": weight_ours,
        "sharpe": stats["sharpe"], "max_drawdown": stats["max_drawdown"], "calmar": stats["calmar"],
        "ann_return": stats["ann_return"], "ann_vol": stats["ann_vol"],
        **{f"{who}_{k}": s[k] for who in ("ours", "existing") for s in (metrics_mod.summarize(aligned[who]),) for k in alone},
    }


def _dev_slice(s: pd.Series, dev_end=DEV_END) -> pd.Series:
    """RULES: development sample only -- trim to dates <= config.DEV_END."""
    return s.loc[s.index <= pd.Timestamp(dev_end)]


# =================================================================================================
# Live wiring
# =================================================================================================
def main() -> None:
    ohlcv_path = DATA / "ohlcv_daily.csv"
    df_long = pd.read_csv(ohlcv_path, parse_dates=["date"])
    df_long = df_long.loc[df_long["date"] <= pd.Timestamp(DEV_END)]  # dev sample only, per RULES

    dual_ma_ret = run_dual_ma(df_long, symbol="SPY")
    portfolio_ret = run_portfolio_momentum(df_long)
    existing = existing_portfolio_returns(dual_ma_ret, portfolio_ret)

    TABLES.mkdir(parents=True, exist_ok=True)
    out = pd.concat(
        {"dual_ma_spy": dual_ma_ret, "portfolio_momentum": portfolio_ret, "existing_portfolio": existing},
        axis=1,
    )
    out.to_csv(TABLES / "blend_framework_returns.csv", index_label="date")
    print(f"Wrote {TABLES / 'blend_framework_returns.csv'} ({len(out)} sessions).")

    combined_path = TABLES / "combined_daily_returns.csv"
    if combined_path.exists():
        combined = pd.read_csv(combined_path, index_col=0, parse_dates=True)
        # first the registered series (its scaling costs are not charged), then the corrected one
        series = [c for c in ("daily_vol_targeted", "daily_vol_targeted_scaling_costs_charged") if c in combined.columns]
        report = [{**blend_report(_dev_slice(combined[c].dropna()), existing), "ours": c} for c in series]
        pd.DataFrame(report).to_csv(TABLES / "blend_framework_report.csv", index=False)
        print(f"Wrote {TABLES / 'blend_framework_report.csv'}: {report}")
    else:
        print(f"NOTE: {combined_path} not found yet (src/step4_metrics.py needs the real engine "
              "first) -- wrote the framework-only returns only; re-run this script once it exists.")


if __name__ == "__main__":
    main()
