"""
Regression tests for the repairs of the strategy audit in src/lib/engine.py, src/lib/ledger.py and
src/lib/bt_crosscheck.py. Synthetic prices only; every test marked EA-n fails on the code before the repair.

  EA-3  one leg stops trading while a trade is open: the trade is closed at that leg's last bar, not dropped
  EA-4  a missing or empty dividend file next to a price file is an error, an old one a warning
  EA-5  the ledger sells a forced open exit (D48) at the open, like the engine and the bot
  EA-6  the ledger needs no price for a stock it does not hold (also bot-v1-07)
  EA-7  the ledger's drawdown counts a loss from the starting capital (also bot-v1-08)
  EA-8  the backtrader cross-check fills a forced open exit at the open
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from src.bot.paper_broker import PaperBroker
from src.lib import bt_crosscheck as btc
from src.lib import calendar as cal
from src.lib import ledger as L
from src.lib import metrics
from src.lib.costs import CostModel
from src.lib.engine import LegSpec, Trade, run_trades
from src.lib.prices import PriceStore

SYMS = ["MGM", "WYNN", "RRR", "BYD"]
LEGS = LegSpec(long_basket=["MGM", "WYNN"], hedge=["RRR", "BYD"], hedge_mode="dollar")
COSTS = CostModel(half_spread_bps={"MGM": 1.26, "WYNN": 1.59})      # impact and borrow switched on (the defaults)
NO_ACTIONS = pd.DataFrame(columns=["date", "ticker", "dividend", "split_ratio"])
DAYS = cal.trading_days("2024-01-02", "2024-06-28")


def et(s):
    return pd.Timestamp(s, tz="America/New_York")


@pytest.fixture(scope="module")
def daily():
    rng = np.random.default_rng(3)
    frames = []
    for sym, start in zip(SYMS, (40.0, 95.0, 50.0, 60.0)):
        close = start * np.exp(np.cumsum(rng.normal(0, 0.015, len(DAYS))))
        open_ = close * np.exp(rng.normal(0, 0.005, len(DAYS)))
        frames.append(pd.DataFrame({"date": DAYS, "ticker": sym, "open": open_, "high": np.maximum(open_, close),
                                    "low": np.minimum(open_, close), "close": close, "adj_close": close,
                                    "volume": 2e6, "dollar_volume": 2e6 * close}))
    return pd.concat(frames, ignore_index=True)


def store(frame, minute=None):
    return PriceStore(daily=frame, minute=minute or {})


def ends(frame, sym, last_day):
    """`frame` with the bars of `sym` after `last_day` removed (the stock stopped trading)."""
    return frame[~((frame["ticker"] == sym) & (frame["date"] > pd.Timestamp(last_day)))]


def hole(frame, sym, day):
    return frame[~((frame["ticker"] == sym) & (frame["date"] == pd.Timestamp(day)))]


def trade(entry, exit_, weight=1.0, rule="close_on", month="m1"):
    """Enters at the open of `entry`; exits at the close (or, open_on, the open) of `exit_`."""
    return Trade("A", month, et(f"{entry} 09:30"), (rule, pd.Timestamp(exit_)), weight, {})


# =================================================================================================
# EA-3 -- one leg stops trading while the trade is open
# =================================================================================================
@pytest.mark.parametrize("sym", SYMS)
@pytest.mark.parametrize("weight", [1.5, -1.0])
def test_ea3_a_trade_is_closed_at_the_last_bar_of_a_leg_that_stops_trading(daily, sym, weight):
    """Planned 02-05 .. 03-05, `sym` trades for the last time on 02-20. The result must be exactly the trade that was
    planned to end on 02-20: same P&L, exit cost and borrow on that day, and nothing in the daily table after it."""
    res = run_trades([trade("2024-02-05", "2024-03-05", weight)], LEGS, store(ends(daily, sym, "2024-02-20")), COSTS)
    row = res.trades.iloc[0]
    assert row["skipped_reason"] == "" and res.skip_counts == {}
    assert row["d1"] == pd.Timestamp("2024-02-20") and row["exit_at"] == "last_bar"
    want = run_trades([trade("2024-02-05", "2024-02-20", weight)], LEGS, store(daily), COSTS)
    pd.testing.assert_frame_equal(res.daily, want.daily, check_exact=True)
    pd.testing.assert_frame_equal(res.trades.drop(columns="exit_at"), want.trades.drop(columns="exit_at"), check_exact=True)
    assert want.trades["exit_at"].tolist() == ["close"]


def test_ea3_the_loss_of_a_take_over_is_in_the_result(daily):
    """By hand: a short RRR leg is bid for at +40% and delisted three sessions later. The loss used to vanish."""
    bid = daily.copy()
    after = (bid["ticker"] == "RRR") & (bid["date"] >= pd.Timestamp("2024-02-15"))
    deal = 1.4 * float(bid.loc[(bid["ticker"] == "RRR") & (bid["date"] == pd.Timestamp("2024-02-14")), "close"].iloc[0])
    bid.loc[after, ["open", "high", "low", "close", "adj_close"]] = deal
    legs = LegSpec(["MGM"], ["RRR"], "dollar")
    res = run_trades([trade("2024-02-05", "2024-03-05")], legs, store(ends(bid, "RRR", "2024-02-20")), CostModel.zero())
    px = bid.set_index(["ticker", "date"])
    ret = {s: px.loc[(s, pd.Timestamp("2024-02-20")), "close"] / px.loc[(s, pd.Timestamp("2024-02-05")), "open"] - 1
           for s in ("MGM", "RRR")}
    assert ret["RRR"] > 0.2                                              # a real loss on the short leg
    assert res.trades.iloc[0]["gross_ret"] == pytest.approx(ret["MGM"] - ret["RRR"], abs=1e-12)
    assert res.daily["net_pnl"].sum() == pytest.approx(1e6 * (ret["MGM"] - ret["RRR"]), abs=1e-6)


def test_ea3_a_forced_open_exit_after_the_last_bar_is_closed_at_that_last_close(daily):
    res = run_trades([trade("2024-02-05", "2024-03-05", rule="open_on")], LEGS, store(ends(daily, "WYNN", "2024-02-20")), COSTS)
    want = run_trades([trade("2024-02-05", "2024-02-20")], LEGS, store(daily), COSTS)
    pd.testing.assert_frame_equal(res.daily, want.daily, check_exact=True)
    assert res.trades.iloc[0]["exit_at"] == "last_bar"


def test_ea3_a_leg_that_stops_on_the_entry_day_is_an_intraday_trade(daily):
    """The position existed from the open to the close of 02-05, so its P&L and both sides' costs are booked."""
    cut, planned = ends(daily, "BYD", "2024-02-05"), trade("2024-02-05", "2024-03-05")
    res = run_trades([planned], LEGS, store(cut), COSTS)
    row, day = res.trades.iloc[0], pd.Timestamp("2024-02-05")
    px = daily[daily["date"] == day].set_index("ticker")
    ret = px["close"] / px["open"] - 1
    assert row["gross_ret"] == pytest.approx((ret["MGM"] + ret["WYNN"]) / 2 - (ret["RRR"] + ret["BYD"]) / 2, abs=1e-12)
    assert row["d0"] == row["d1"] == day and row["exit_at"] == "last_bar"
    assert list(res.daily.index) == [day] and row["cost_ret"] < 0
    acct = L.build_ledger(res, LEGS, store(cut), COSTS, corporate_actions=NO_ACTIONS)[2]
    assert acct["net_pnl"].tolist() == pytest.approx([res.daily["net_pnl"].sum()], abs=100.0)
    assert btc.crosscheck_trades([planned], LEGS, cut)["max_abs_diff"] < 1e-12


def test_ea3_what_still_does_not_go_through(daily):
    """Guards of the rule: only a leg that stops BEFORE another leg closes a trade early."""
    planned = trade("2024-02-05", "2024-03-05")
    # the whole price file ends while the trade is open: nothing says how it ended, so it stays skipped
    cut = daily[daily["date"] <= pd.Timestamp("2024-02-20")]
    res = run_trades([planned], LEGS, store(cut), COSTS)
    assert res.skip_counts == {"exit_beyond_data": 1} and len(res.daily) == 0
    assert res.trades.iloc[0]["d1"] == pd.Timestamp("2024-03-05")
    # a hole while the trade is open is broken data, whether or not that leg (or another one) stops later
    for frame in (hole(daily, "RRR", "2024-02-13"), hole(ends(daily, "RRR", "2024-02-20"), "RRR", "2024-02-13"),
                  hole(ends(daily, "RRR", "2024-02-20"), "MGM", "2024-02-13")):
        res = run_trades([planned], LEGS, store(frame), COSTS)
        assert res.skip_counts == {"missing_price_data": 1} and len(res.daily) == 0
        assert res.trades["exit_at"].tolist() == [""]
    # ... but a hole after the early exit does not matter
    res = run_trades([planned], LEGS, store(hole(ends(daily, "RRR", "2024-02-20"), "MGM", "2024-02-22")), COSTS)
    assert res.skip_counts == {} and res.trades.iloc[0]["d1"] == pd.Timestamp("2024-02-20")
    # a leg that stopped before the entry cannot be traded at all, even if minute bars still give it a fill
    minute = {s: pd.DataFrame([{"ts": et("2024-02-05 09:30"), "open": 50.0, "high": 50.0, "low": 50.0, "close": 50.0,
                                "volume": 100.0, "rth": True}]) for s in SYMS}
    for bars in (None, minute):
        res = run_trades([planned], LEGS, store(ends(daily, "RRR", "2024-02-02"), bars), COSTS)
        assert res.skip_counts == {"missing_price_data": 1}


def test_ea3_an_early_exit_is_announced(daily):
    """skip_counts used to show such a trade. Now it is an executed one, so a price file that is cut short for one stock
    would pass unnoticed without the warning."""
    planned = trade("2024-02-05", "2024-03-05")
    with pytest.warns(UserWarning, match="A m1 is closed on 2024-02-20 instead of 2024-03-05, because WYNN has no prices"):
        run_trades([planned], LEGS, store(ends(ends(daily, "WYNN", "2024-02-20"), "MGM", "2024-02-26")), COSTS)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                                   # a normal and a skipped trade say nothing
        run_trades([planned], LEGS, store(daily), COSTS)
        run_trades([planned], LEGS, store(daily[daily["date"] <= pd.Timestamp("2024-02-20")]), COSTS)


def test_ea3_the_sample_is_decided_on_the_planned_exit(monkeypatch):
    """A trade planned to run into 2025 is a holdout trade even if one leg stops trading in December 2024."""
    days = cal.trading_days("2024-11-01", "2025-01-31")
    px = pd.concat([pd.DataFrame({"date": days, "ticker": s, "open": 50.0, "high": 51.0, "low": 49.0, "close": 50.5,
                                  "adj_close": 50.5, "volume": 1e6, "dollar_volume": 5e7}) for s in SYMS])
    prices, t = store(ends(px, "MGM", "2024-12-20")), trade("2024-12-10", "2025-01-15")
    assert run_trades([t], LEGS, prices, COSTS, sample="dev").skip_counts == {"straddles_holdout": 1}
    monkeypatch.setenv("RUN_HOLDOUT", "1")
    res = run_trades([t], LEGS, prices, COSTS, sample="holdout")
    assert res.skip_counts == {} and res.trades["exit_at"].tolist() == ["last_bar"]


def test_ea3_ledger_and_crosscheck_follow_the_early_exit(daily):
    """The ledger sells every leg on the early exit day and keeps running although RRR has no bars any more; its P&L is the
    engine's up to whole-share rounding. The backtrader check agrees on the same trades."""
    cut = ends(daily, "RRR", "2024-02-20")
    only_early = LegSpec(LEGS.long_basket, LEGS.hedge, "dollar", universe_filter=lambda s, d: s != "RRR" or d < pd.Timestamp("2024-02-21"))
    trades = [trade("2024-02-05", "2024-03-05"), trade("2024-04-01", "2024-04-19", -1.0, month="m2")]
    res = run_trades(trades, only_early, store(cut), COSTS)
    assert res.skip_counts == {} and res.trades["exit_at"].tolist() == ["last_bar", "close"]
    fills, _pos, acct = L.build_ledger(res, only_early, store(cut), COSTS, corporate_actions=NO_ACTIONS)
    first = fills[(fills["trade_id"] == 1) & fills["fill_id"].str.endswith("-close")]
    assert len(first) == 4 and (first["ts"] == et("2024-02-20 16:00")).all()
    assert acct["net_pnl"].iloc[-1] == pytest.approx(res.daily["net_pnl"].sum(), abs=100.0)          # whole shares, $1M a side
    xc = btc.crosscheck_trades(trades, only_early, cut)
    assert xc["n_trades"] == 2 and xc["max_abs_diff"] < 1e-12


# =================================================================================================
# EA-4 -- the dividend file
# =================================================================================================
def _one_trade_ledger(daily, **kwargs):
    res = run_trades([trade("2024-02-05", "2024-03-05")], LEGS, store(daily), COSTS)
    return L.build_ledger(res, LEGS, store(daily), COSTS, **kwargs)


def _dividend_file(path, *dates):
    pd.DataFrame({"date": dates, "ticker": "WYNN", "dividend": 0.25, "split_ratio": 0.0}).to_csv(path, index=False)


def test_ea4_prices_without_the_dividend_file_are_an_error(daily, tmp_path, monkeypatch):
    path = tmp_path / "corporate_actions.csv"
    monkeypatch.setattr(L, "_CORP_ACTIONS_CSV", path)
    assert len(L.load_corporate_actions()) == 0                          # neither file: synthetic prices, no dividends
    daily.to_csv(tmp_path / "ohlcv_daily.csv", index=False)
    for text in (None, "date,ticker,dividend,split_ratio\n"):            # no file, then a file without a single row
        if text:
            path.write_text(text)
        for call in (L.load_corporate_actions, lambda: _one_trade_ledger(daily), lambda: PaperBroker(store(daily), COSTS, out_dir=tmp_path)):
            with pytest.raises(FileNotFoundError, match="step0f_market_data"):
                call()
    assert _one_trade_ledger(daily, corporate_actions=NO_ACTIONS)[2]["dividends"].eq(0).all()      # left out on purpose
    _dividend_file(path, "2024-02-22")
    assert _one_trade_ledger(daily)[2]["dividends"].iloc[-1] > 0


def test_ea4_an_old_dividend_file_is_reported(daily, tmp_path, monkeypatch):
    path = tmp_path / "corporate_actions.csv"
    monkeypatch.setattr(L, "_CORP_ACTIONS_CSV", path)
    _dividend_file(path, "2023-05-25", "2023-08-24")                     # the ledger's last day is 2024-03-05
    with pytest.warns(UserWarning, match="2023-08-24"):
        _one_trade_ledger(daily)
    old = L.load_corporate_actions()
    _dividend_file(path, "2023-08-24", "2023-11-27")                     # 99 days before the last day
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _one_trade_ledger(daily)
        _one_trade_ledger(daily, corporate_actions=old)                  # a table the caller chose is not questioned


def test_ea4_the_paper_account_is_told_about_an_old_dividend_file(daily, tmp_path, monkeypatch):
    """The paper broker reads the same file, but has no last trade to compare it with: the newest price next to it counts."""
    path = tmp_path / "corporate_actions.csv"
    monkeypatch.setattr(L, "_CORP_ACTIONS_CSV", path)
    daily.to_csv(tmp_path / "ohlcv_daily.csv", index=False)              # prices to 2024-06-28
    _dividend_file(path, "2023-12-14", "2024-03-14")                     # 106 days before that
    with pytest.warns(UserWarning, match="2024-03-14.* 2024-06-28"):
        PaperBroker(store(daily), COSTS, out_dir=tmp_path)
    _dividend_file(path, "2023-12-14", "2024-03-21")                     # 99 days
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        PaperBroker(store(daily), COSTS, out_dir=tmp_path)
        daily.iloc[:0].to_csv(tmp_path / "ohlcv_daily.csv", index=False)     # no prices: no dividend can be missing
        assert len(L.load_corporate_actions()) == 2


# =================================================================================================
# EA-5 -- a forced exit at the open
# =================================================================================================
@pytest.mark.parametrize("with_minute_bars", [False, True])
def test_ea5_the_ledger_sells_a_forced_exit_at_the_open(daily, with_minute_bars):
    day = pd.Timestamp("2024-02-20")
    minute = {}
    if with_minute_bars:                                                 # first bar of the exit day at 09:31, 1% above the daily open
        for s in SYMS:
            bars = [(d, daily.loc[(daily["ticker"] == s) & (daily["date"] == d), "open"].iloc[0])
                    for d in (pd.Timestamp("2024-02-05"), day)]
            minute[s] = pd.DataFrame([{"ts": et(f"{d.date()} {t}"), "open": o * k, "high": o * k, "low": o * k, "close": o * k,
                                       "volume": 100.0, "rth": True} for (d, o), t, k in zip(bars, ("09:30", "09:31"), (1.0, 1.01))])
    prices = store(daily, minute)
    res = run_trades([trade("2024-02-05", day, rule="open_on")], LEGS, prices, COSTS)
    fills, pos, acct = L.build_ledger(res, LEGS, prices, COSTS, corporate_actions=NO_ACTIONS)
    exits = fills[fills["fill_id"].str.endswith("-close")].set_index("symbol")
    opens = daily[daily["date"] == day].set_index("ticker")["open"]
    for s in SYMS:
        want = (opens[s] * 1.01, et("2024-02-20 09:31"), "1m") if with_minute_bars else (opens[s], et("2024-02-20 09:30"), "daily_open")
        assert exits.loc[s, "price"] == pytest.approx(want[0], rel=1e-12)
        assert (exits.loc[s, "ts"], exits.loc[s, "liquidity_source"]) == want[1:]
    assert (pos[pos["date"] == day]["shares"] == 0).all()                # flat at that day's close
    assert res.trades["exit_at"].tolist() == ["open"]
    if not with_minute_bars:                                             # same prices as the engine: only share rounding is left
        assert acct["net_pnl"].iloc[-1] == pytest.approx(res.daily["net_pnl"].sum(), abs=100.0)


# =================================================================================================
# EA-6 / bot-v1-07 -- no price is needed for a stock that is not held
# =================================================================================================
def test_ea6_a_missing_bar_of_a_flat_stock_does_not_stop_the_ledger(daily):
    trades = [trade("2024-02-05", "2024-02-20"), trade("2024-04-01", "2024-04-19", -1.0, month="m2")]
    full = store(daily)
    res = run_trades(trades, LEGS, full, COSTS)
    fills, pos, acct = L.build_ledger(res, LEGS, full, COSTS, corporate_actions=NO_ACTIONS)
    # RRR has no bar on 03-13, between the two trades
    f2, p2, a2 = L.build_ledger(res, LEGS, _NoClose(full, "RRR", "2024-03-13"), COSTS, corporate_actions=NO_ACTIONS)
    pd.testing.assert_frame_equal(fills, f2)
    pd.testing.assert_frame_equal(acct, a2)
    pd.testing.assert_frame_equal(pos, p2)
    assert not acct.isna().any().any()
    flat = pos[pos["shares"] == 0]
    assert len(flat) and flat["close_px"].isna().all() and (flat["market_value"] == 0).all()
    # a missing price of a stock that IS held stays a loud error
    with pytest.raises(KeyError, match="RRR"):
        L.build_ledger(res, LEGS, _NoClose(full, "RRR", "2024-02-13"), COSTS, corporate_actions=NO_ACTIONS)


class _NoClose:
    """A price store without the daily bar of one symbol on one day."""
    def __init__(self, inner, sym, day):
        self._inner, self._sym, self._day = inner, sym, pd.Timestamp(day)

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def close(self, sym, d):
        if (sym, pd.Timestamp(d)) == (self._sym, self._day):
            raise KeyError(f"No daily bar for {sym} on {d.date()}")
        return self._inner.close(sym, d)


# =================================================================================================
# EA-7 / bot-v1-08 -- drawdown from the starting capital
# =================================================================================================
def test_ea7_the_drawdown_counts_a_loss_on_the_first_day():
    """MGM is bought at 40 and closes at 36, 37, 38 ...: the account never sees its starting capital again."""
    days = cal.trading_days("2024-03-01", "2024-03-08")
    close = [36.0, 37.0, 38.0, 37.0, 38.0, 39.0]
    px = pd.DataFrame({"date": days, "ticker": "MGM", "open": 40.0, "high": 41.0, "low": 35.0, "close": close,
                       "adj_close": close, "volume": 1e6, "dollar_volume": 4e7})
    legs = LegSpec(["MGM"], [], "none")
    res = run_trades([trade("2024-03-01", "2024-03-08")], legs, store(px), CostModel.zero())
    _f, _p, acct = L.build_ledger(res, legs, store(px), CostModel.zero(), start_capital=1e6, corporate_actions=NO_ACTIONS)
    assert acct["equity"].tolist() == [900_000.0, 925_000.0, 950_000.0, 925_000.0, 950_000.0, 975_000.0]
    assert acct["drawdown"].tolist() == pytest.approx([-0.10, -0.075, -0.05, -0.075, -0.05, -0.025])
    ret = acct["equity"].pct_change()
    ret.iloc[0] = acct["equity"].iloc[0] / 1e6 - 1
    assert acct["drawdown"].to_numpy() == pytest.approx(metrics.drawdown_series(ret).to_numpy())   # the project's own rule


# =================================================================================================
# EA-8 -- the backtrader cross-check on forced open exits
# =================================================================================================
def test_ea8_the_crosscheck_agrees_with_a_correct_open_exit(daily, monkeypatch):
    trades = [trade("2024-02-05", "2024-02-20", 1.0, "open_on"), trade("2024-03-04", "2024-03-21", -1.5, "open_on", "m2"),
              trade("2024-04-01", "2024-04-19", 0.5, month="m3")]
    xc = btc.crosscheck_trades(trades, LEGS, daily)
    assert xc["n_trades"] == 3 and xc["max_abs_diff"] < 1e-12
    mgm = daily[daily["ticker"] == "MGM"]
    out = btc.bt_round_trip("MGM", mgm, "2024-02-05", "2024-02-20", exit_at_open=True)
    assert out["bt_exit_fill"] == out["expected_exit_fill"] == mgm.set_index("date").loc["2024-02-20", "open"]
    # not vacuous: an engine that marks the forced exit at the close is reported
    real = btc.run_trades
    wrong = [Trade(t.sleeve, t.signal_month, t.info_ts, ("close_on", t.exit_rule[1]), t.weight, t.meta) for t in trades]

    def marks_at_the_close(ts, *args, **kwargs):
        res = real(wrong, *args, **kwargs)
        res.trades["exit_at"] = ["open", "open", "close"]
        return res

    monkeypatch.setattr(btc, "run_trades", marks_at_the_close)
    assert btc.crosscheck_trades(trades, LEGS, daily)["max_abs_diff"] > 1e-4


def test_ea8_a_round_trip_cannot_start_and_end_at_the_same_open(daily):
    """An open exit on the entry day used to be filled at that day's close without a word."""
    mgm = daily[daily["ticker"] == "MGM"]
    with pytest.raises(ValueError, match="same open"):
        btc.bt_round_trip("MGM", mgm, "2024-02-05", "2024-02-05", exit_at_open=True)


# =================================================================================================
# A guard, right before and after the repair: no test noticed an adj_open() without the adjustment factor
# =================================================================================================
@pytest.mark.parametrize("rule", ["close_on", "open_on"])
def test_a_dividend_paid_after_the_exit_changes_nothing(daily, rule):
    """Yahoo lowers all earlier adjusted closes by the same factor when a dividend is paid later."""
    later = daily.assign(adj_close=0.97 * daily["adj_close"])
    a, b = (run_trades([trade("2024-02-05", "2024-02-20", rule=rule)], LEGS, store(f), COSTS).daily for f in (daily, later))
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-9)
