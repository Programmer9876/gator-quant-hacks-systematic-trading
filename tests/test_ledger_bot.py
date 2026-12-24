"""
test_ledger_bot.py -- tests for the ledger_bot job's files:
    src/lib/ledger.py, src/bot/{strategy,paper_broker,run_bot}.py

Per PROJECT CONTEXT: engine.py/prices.py/costs.py/calendar.py are "still being fixed" by another
workflow. This file therefore:
  - uses the REAL `src.lib.prices.PriceStore`, `src.lib.costs.CostModel` and `src.lib.calendar`
    (data-layer/cost-model modules, stable per notes/ENGINE_SPEC.md's documented contracts) with
    entirely SYNTHETIC, hand-typed price data -- nothing here reads a real data/ file.
  - uses the REAL `src.lib.sleeves` (already built and verified importable) with a small synthetic
    `model_data`-shaped DataFrame -- no real data/model_data.csv is read.
  - does NOT import `src.lib.engine.run_trades` (the part of engine.py most actively "still being
    fixed"). Instead, `fake_run_trades` below is an independent, from-the-spec re-implementation
    of notes/ENGINE_SPEC.md's documented accounting (same spirit as tests/test_lib_core_smoke.py's
    and tests/test_engine_accounting.py's own hand references), used only as this test file's
    stand-in "fake engine" -- exactly what the task asked for. `src.lib.engine.Trade`/`LegSpec`
    (plain dataclasses, not accounting logic) ARE imported, same as sleeves.py itself does.

Every dollar figure asserted below is computed by hand in the test itself (plain arithmetic), not
copied from the module under test.

Section 8 ("FIXES FOR THE ROUND-3/4 REVIEW FINDINGS") pins every defect the independent reviewer
found in tests/test_ledger_bot_review.py with this file's OWN data, and adds two integration checks
against the REAL src.lib.engine.run_trades (run on SYNTHETIC prices only -- no price file from data/
is read by any test here; sleeves.py itself still reads the small data/corporate_events.csv for the
MGM-bid flag): replay parity fill for fill, ledger-vs-engine reconciliation, and the engine's
leg_fill_mismatch voiding (owner decision #1). Each fix was also mutation-checked: putting the
defect back makes the named test fail.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.config import TZ
from src.lib import calendar as calendar_lib
from src.lib.costs import CostModel
from src.lib.engine import LegSpec, Trade
from src.lib.prices import PriceStore

from src.lib import ledger as L
from src.bot import strategy as strat
from src.bot.paper_broker import PaperBroker
from src.bot import run_bot

TOL = 1e-6


# =================================================================================================
# Fake engine (see module docstring) -- independent re-implementation of notes/ENGINE_SPEC.md's
# documented run_trades contract, restricted to what this test file exercises: dollar-neutral
# hedge (or none), close_on / hold_days exit rules, no universe filter edge cases beyond what
# src.bot.strategy.DEFAULT_LEGS itself already applies.
# =================================================================================================
class FakeResult:
    def __init__(self, trades: pd.DataFrame, daily: pd.DataFrame):
        self.trades = trades
        self.daily = daily


def fake_run_trades(trades: list, legs: LegSpec, prices: PriceStore, costs: CostModel,
                     base_notional: float = 1_000_000.0, sample: str = "all") -> FakeResult:
    rows = []
    daily_acc: dict = {}
    for trade in trades:
        active_basket = [s for s in legs.long_basket
                          if legs.universe_filter is None or legs.universe_filter(s, trade.info_ts)]
        active_hedge = [] if legs.hedge_mode == "none" else [
            s for s in legs.hedge if legs.universe_filter is None or legs.universe_filter(s, trade.info_ts)
        ]
        fills = {sym: prices.entry_price(sym, trade.info_ts) for sym in active_basket + active_hedge}
        anchor_px, anchor_ts, anchor_src = fills[active_basket[0]]
        d0 = pd.Timestamp(anchor_ts).tz_localize(None).normalize()
        if trade.exit_rule[0] == "close_on":
            d1 = calendar_lib.next_trading_day(trade.exit_rule[1], include_self=True)
        else:
            d1 = calendar_lib.shift_trading_days(d0, int(trade.exit_rule[1]))
        row = {"sleeve": trade.sleeve, "signal_month": trade.signal_month, "info_ts": trade.info_ts,
               "entry_ts": anchor_ts, "d0": d0, "d1": d1, "weight": trade.weight,
               "fill_source": anchor_src, "skipped_reason": ""}
        if d1 <= d0:
            row["skipped_reason"] = "exit_before_entry"
            row.update(hedge_ratio=np.nan, gross_ret=np.nan, cost_ret=np.nan, net_ret=np.nan)
            rows.append(row)
            continue

        hedge_ratio = 1.0 if (active_hedge and legs.hedge_mode == "dollar") else 0.0
        leg_notional = {s: trade.weight * base_notional / len(active_basket) for s in active_basket}
        if active_hedge:
            hedge_total = -trade.weight * hedge_ratio * base_notional
            for s in active_hedge:
                leg_notional[s] = hedge_total / len(active_hedge)

        gross_total, cost_total = 0.0, 0.0
        sessions = calendar_lib.trading_days(d0, d1)
        for sym in active_basket + active_hedge:
            px, ts, _src = fills[sym]
            notional = leg_notional[sym]
            value, prev = notional, None
            for d in sessions:
                r = prices.close(sym, d) / px - 1.0 if prev is None else prices.adj_close(sym, d) / prices.adj_close(sym, prev) - 1.0
                pnl = value * r
                gross_total += pnl
                daily_acc.setdefault(d, [0.0, 0.0])[0] += pnl
                value *= (1.0 + r)
                prev = d
            sigma, adv = prices.sigma_adv(sym, d0)
            side_frac = costs.side_cost(sym, abs(notional), sigma, adv)
            c = 2 * side_frac * abs(notional)
            cost_total += c
            daily_acc.setdefault(d0, [0.0, 0.0])[1] -= side_frac * abs(notional)
            daily_acc.setdefault(d1, [0.0, 0.0])[1] -= side_frac * abs(notional)
            if notional < 0:
                borrow = costs.borrow_cost(abs(notional), (d1 - d0).days)
                cost_total += borrow
                daily_acc.setdefault(d1, [0.0, 0.0])[1] -= borrow

        base_total = abs(trade.weight) * base_notional
        row.update(hedge_ratio=hedge_ratio, gross_ret=gross_total / base_total,
                    cost_ret=-cost_total / base_total, net_ret=(gross_total - cost_total) / base_total)
        rows.append(row)

    trades_df = pd.DataFrame(rows)
    daily_rows = [{"date": d, "gross_pnl": g, "cost_pnl": c, "net_pnl": g + c} for d, (g, c) in sorted(daily_acc.items())]
    daily_df = pd.DataFrame(daily_rows).set_index("date") if daily_rows else pd.DataFrame(
        columns=["gross_pnl", "cost_pnl", "net_pnl"])
    return FakeResult(trades_df, daily_df)


# =================================================================================================
# Shared tiny synthetic PriceStore / CostModel helpers
# =================================================================================================
def et(s):
    return pd.Timestamp(s, tz=TZ)


def make_daily(symbol_closes: dict) -> pd.DataFrame:
    """symbol_closes = {sym: {date: close}}. open=close (daily_open fallback path only, no minute
    data), adj_close=close (no dividends baked into price moves -- dividends are injected
    separately via corporate_actions in the tests that need them), dollar_volume big & constant."""
    rows = []
    for sym, by_d in symbol_closes.items():
        for d, px in by_d.items():
            rows.append({"date": pd.Timestamp(d), "ticker": sym, "open": px, "high": px, "low": px,
                         "close": px, "adj_close": px, "volume": 1e6, "dollar_volume": 5e7})
    return pd.DataFrame(rows)


def store(symbol_closes):
    return PriceStore(daily=make_daily(symbol_closes), minute={})


class FakeLegSpec:
    """Duck-typed stand-in for src.lib.engine.LegSpec (same 4 attributes) -- used where a test
    wants to be independent of the real dataclass identity."""
    def __init__(self, long_basket, hedge, hedge_mode, universe_filter=None):
        self.long_basket, self.hedge = long_basket, hedge
        self.hedge_mode, self.universe_filter = hedge_mode, universe_filter


ZERO_CORP_ACTIONS = pd.DataFrame(columns=["date", "ticker", "dividend", "split_ratio"])


# =================================================================================================
# 1. build_ledger -- hand-checked single long trade (no hedge)
# =================================================================================================
def test_build_ledger_hand_checked_long_only():
    days = [pd.Timestamp(x) for x in ["2024-03-01", "2024-03-04", "2024-03-05", "2024-03-06", "2024-03-07"]]
    d0, d1 = days[0], days[-1]
    closes = {d: c for d, c in zip(days, [40.0, 41.0, 42.0, 43.0, 45.0])}
    prices = store({"MGM": closes})
    costs = CostModel(fee_bps=1.0, half_spread_bps={"MGM": 3.0}, default_half_spread_bps=3.0,
                       spread_mult=1.0, impact_k=0.0, borrow_annual=0.0)
    legs = FakeLegSpec(["MGM"], [], "none")

    info_ts = et("2024-03-01 09:30")
    trades_df = pd.DataFrame([{
        "sleeve": "A", "signal_month": "2024-02", "info_ts": info_ts, "entry_ts": info_ts,
        "d0": d0, "d1": d1, "weight": 1.0, "gross_ret": np.nan, "cost_ret": np.nan, "net_ret": np.nan,
        "hedge_ratio": 0.0, "fill_source": "daily_open", "skipped_reason": "",
    }])
    result = FakeResult(trades_df, pd.DataFrame(columns=["net_pnl"]))

    fills, positions, account = L.build_ledger(result, legs, prices, costs, base_notional=1_000_000.0,
                                                start_capital=10_000_000.0, corporate_actions=ZERO_CORP_ACTIONS)

    shares = int(1_000_000 / 40.0)
    assert len(fills) == 2
    open_fill, close_fill = fills.iloc[0], fills.iloc[1]
    assert open_fill["side"] == "BUY" and open_fill["shares"] == shares and open_fill["price"] == 40.0
    assert close_fill["side"] == "SELL" and close_fill["shares"] == -shares and close_fill["price"] == 45.0

    expected_entry_fee = (1.0 + 3.0) * 1e-4 * (shares * 40.0)   # fee_bps + half_spread, impact_k=0
    assert open_fill["fee_commission"] == pytest.approx(1.0 * 1e-4 * shares * 40.0, abs=TOL)
    assert open_fill["fee_spread"] == pytest.approx(3.0 * 1e-4 * shares * 40.0, abs=TOL)
    assert open_fill["fee_impact"] == pytest.approx(0.0, abs=TOL)
    assert open_fill["fee_total"] == pytest.approx(expected_entry_fee, abs=TOL)

    expected_gross = shares * (45.0 - 40.0)
    expected_fees = open_fill["fee_total"] + close_fill["fee_total"]
    expected_net = expected_gross - expected_fees
    assert account["net_pnl"].iloc[-1] == pytest.approx(expected_net, abs=TOL)
    assert account["equity"].iloc[-1] == pytest.approx(10_000_000.0 + expected_net, abs=TOL)
    assert account["realized_pnl"].iloc[-1] == pytest.approx(expected_gross, abs=TOL)
    # flat after exit
    assert account["long_mv"].iloc[-1] == 0.0 and account["short_mv"].iloc[-1] == 0.0

    rc = L.reconcile((fills, positions, account), result)
    assert rc["equity_change_matches_net_pnl"] is True
    assert rc["n_fills"] == 2


# =================================================================================================
# 2. build_ledger -- short hedge leg + borrow + dividend (hand-checked)
# =================================================================================================
def test_build_ledger_hedge_borrow_dividend():
    days = [pd.Timestamp(x) for x in ["2024-03-01", "2024-03-04", "2024-03-05"]]
    d0, d1 = days[0], days[-1]
    prices = store({
        "MGM": {days[0]: 40.0, days[1]: 41.0, days[2]: 39.0},
        "RRR": {days[0]: 50.0, days[1]: 50.0, days[2]: 50.0},
    })
    costs = CostModel(fee_bps=1.0, half_spread_bps={}, default_half_spread_bps=3.0, spread_mult=1.0,
                       impact_k=0.0, borrow_annual=0.10)
    legs = FakeLegSpec(["MGM"], ["RRR"], "dollar")
    info_ts = et("2024-03-01 09:30")
    trades_df = pd.DataFrame([{
        "sleeve": "A", "signal_month": "2024-02", "info_ts": info_ts, "entry_ts": info_ts,
        "d0": d0, "d1": d1, "weight": 1.0, "gross_ret": np.nan, "cost_ret": np.nan, "net_ret": np.nan,
        "hedge_ratio": 1.0, "fill_source": "daily_open", "skipped_reason": "",
    }])
    result = FakeResult(trades_df, pd.DataFrame(columns=["net_pnl"]))

    corp_actions = pd.DataFrame([{"date": days[1], "ticker": "MGM", "dividend": 0.50, "split_ratio": 0.0}])
    fills, positions, account = L.build_ledger(result, legs, prices, costs, base_notional=1_000_000.0,
                                                start_capital=10_000_000.0, corporate_actions=corp_actions)

    mgm_shares = int(1_000_000 / 40.0)
    rrr_shares = int(-1_000_000 / 50.0)
    expected_div = mgm_shares * 0.50
    expected_borrow = abs(rrr_shares * 50.0) * 0.10 * ((d1 - d0).days / 365.0)
    expected_realized = mgm_shares * (39.0 - 40.0) + 0.0   # RRR shorted and covered at the same price -> 0

    last = account.iloc[-1]
    assert last["dividends"] == pytest.approx(expected_div, abs=TOL)
    assert last["borrow_cost"] == pytest.approx(expected_borrow, abs=TOL)
    assert last["realized_pnl"] == pytest.approx(expected_realized, abs=TOL)

    total_fees = fills["fee_total"].sum()
    expected_net = expected_realized + expected_div - total_fees - expected_borrow
    assert last["net_pnl"] == pytest.approx(expected_net, abs=TOL)
    assert L.reconcile((fills, positions, account), result)["equity_change_matches_net_pnl"] is True


# =================================================================================================
# 3. reconcile() against a fake-engine result -- residual is pure share-rounding noise
# =================================================================================================
def test_reconcile_matches_fake_engine_within_rounding():
    days = list(calendar_lib.trading_days("2024-03-01", "2024-03-15"))
    closes = {d: 40.0 + 0.3 * i for i, d in enumerate(days)}
    prices = store({"MGM": closes, "WYNN": {d: 100.0 + 0.1 * i for i, d in enumerate(days)}})
    costs = CostModel(fee_bps=1.0, half_spread_bps={}, default_half_spread_bps=2.0, spread_mult=1.0,
                       impact_k=0.0, borrow_annual=0.0)
    legs = FakeLegSpec(["MGM", "WYNN"], [], "none")
    info_ts = et(f"{days[0].date()} 09:30")
    trade = Trade(sleeve="A", signal_month="2024-02", info_ts=info_ts,
                  exit_rule=("close_on", days[-1]), weight=1.0, meta={})

    result = fake_run_trades([trade], legs, prices, costs, base_notional=1_000_000.0)
    fills, positions, account = L.build_ledger(result, legs, prices, costs, base_notional=1_000_000.0,
                                                start_capital=10_000_000.0, corporate_actions=ZERO_CORP_ACTIONS)
    rc = L.reconcile((fills, positions, account), result)
    assert rc["equity_change_matches_net_pnl"] is True
    # No dividends in this fixture -> the only source of residual is integer-share rounding,
    # which on a $2M (2-leg) book is tiny relative to $10M starting capital.
    assert abs(rc["residual_bps_of_capital"]) < 5.0, rc


# =================================================================================================
# 4. RiskLimits / check_risk
# =================================================================================================
def test_check_risk():
    assert L.check_risk({"MGM": 1_000_000.0, "RRR": -1_000_000.0}, base_notional=1_000_000.0) == []
    v = L.check_risk({"MGM": 5_000_000.0}, base_notional=1_000_000.0)
    assert any("gross exposure" in s for s in v)
    assert any("per-name cap" in s for s in v)


# =================================================================================================
# 5. src.bot.strategy -- live_trades / target_positions on a small synthetic model_data
# =================================================================================================
def _synthetic_model_data(n_months: int = 18) -> pd.DataFrame:
    """A tiny model_data.csv-shaped frame: n_months of history, non-COVID, with real NYSE release
    dates (rolled via calendar_lib so timing matches docs/DECISIONS.md D3 exactly)."""
    months = pd.period_range("2023-01", periods=n_months, freq="M")
    rows = []
    rng = np.random.default_rng(42)
    for i, m in enumerate(months):
        month_str = str(m)
        opsnet_pub = calendar_lib.next_trading_day(pd.Timestamp(m.end_time) + pd.Timedelta(days=20))
        ngcb_pub = calendar_lib.next_trading_day(pd.Timestamp(m.end_time) + pd.Timedelta(days=27))
        tfmsc_live_pub = calendar_lib.next_trading_day(pd.Timestamp(m.end_time) + pd.Timedelta(days=1))
        tfmsc_cons_pub = calendar_lib.next_trading_day(pd.Timestamp(m.end_time) + pd.Timedelta(days=31))
        rows.append({
            "month": month_str, "covid_flag": 0,
            "excess_natl": rng.normal(0, 1), "longrange_excess_natl": rng.normal(0, 1),
            "lr_share_chg": rng.normal(0, 1), "hold_luck": rng.normal(0, 2),
            "opsnet_public": opsnet_pub, "ngcb_public": ngcb_pub,
            "tfmsc_live_public": tfmsc_live_pub, "tfmsc_conservative_public": tfmsc_cons_pub,
        })
    df = pd.DataFrame(rows)
    # Make the LAST month's signal an obvious, strong long (z will be large and positive) so the
    # tests below have a guaranteed live trade to find.
    df.loc[df.index[-1], ["excess_natl", "longrange_excess_natl"]] = 10.0
    return df


def _synthetic_closes_for(model_data: pd.DataFrame) -> dict:
    """{sym: {date: close}} random-walk closes covering model_data's whole release calendar."""
    start = calendar_lib.prev_trading_day(pd.Timestamp(model_data["opsnet_public"].min()) - pd.Timedelta(days=5))
    end = calendar_lib.next_trading_day(pd.Timestamp(model_data["ngcb_public"].max()) + pd.Timedelta(days=40))
    days = calendar_lib.trading_days(start, end)
    rng = np.random.default_rng(7)
    return {
        sym: {d: base + 0.05 * i + rng.normal(0, 0.1) for i, d in enumerate(days)}
        for sym, base in [("MGM", 40.0), ("WYNN", 100.0), ("RRR", 50.0), ("BYD", 60.0)]
    }


def _synthetic_price_store_for(model_data: pd.DataFrame) -> PriceStore:
    return store(_synthetic_closes_for(model_data))


def test_live_trades_finds_the_strong_signal_month():
    from src.lib.sleeves import build_sleeve_A

    md = _synthetic_model_data()
    last_row = md.iloc[-1]
    [strong_trade] = [tr for tr in build_sleeve_A(md) if tr.signal_month == last_row["month"]]
    # Query right at the trade's own entry_session open -- info_ts (17:00 the day before) is
    # already public by then, and we're still on/before its exit_session.
    as_of = pd.Timestamp(f"{strong_trade.meta['entry_session'].date()} 09:30", tz=TZ)
    trades = strat.live_trades(as_of, md)
    assert any(tr.sleeve == "A" and tr.signal_month == last_row["month"] for tr in trades)


def test_target_positions_pricing_is_fixed_at_trade_info_ts_not_as_of_ts():
    """Calling target_positions on two DIFFERENT days while the same trade stays open must return
    the SAME share counts (idempotent) -- a regression test for the bug where sizing used to be
    re-priced off 'today's' price instead of the trade's own fixed info_ts."""
    md = _synthetic_model_data()
    prices = _synthetic_price_store_for(md)
    snapshot = {"model_data": md, "prices": prices}

    entry_session = None
    for tr in strat.live_trades(pd.Timestamp(md["ngcb_public"].max()).tz_localize(TZ), md):
        if tr.sleeve == "A":
            entry_session = tr.meta["entry_session"]
            exit_session = tr.meta["exit_session"]
    assert entry_session is not None

    day1 = pd.Timestamp(f"{entry_session.date()} 09:30", tz=TZ)
    day2 = calendar_lib.next_trading_day(entry_session)
    day2 = pd.Timestamp(f"{day2.date()} 09:30", tz=TZ)
    assert day2 <= pd.Timestamp(f"{exit_session.date()} 09:30", tz=TZ)

    targets1 = strat.target_positions(day1, snapshot)
    targets2 = strat.target_positions(day2, snapshot)
    assert targets1 == targets2, (targets1, targets2)


# =================================================================================================
# 6. PaperBroker -- rebalance, risk blocking, stale-data blocking
# =================================================================================================
def test_paper_broker_open_then_close_matches_hand_calc(tmp_path):
    days = [pd.Timestamp(x) for x in ["2024-03-01", "2024-03-04"]]
    prices = store({"MGM": {days[0]: 40.0, days[1]: 44.0}})
    costs = CostModel(fee_bps=1.0, half_spread_bps={}, default_half_spread_bps=0.0, spread_mult=1.0,
                       impact_k=0.0, borrow_annual=0.0)
    broker = PaperBroker(prices, costs, base_notional=1_000_000.0, start_capital=10_000_000.0,
                          out_dir=tmp_path)

    ts0 = et("2024-03-01 09:30")
    fills0 = broker.rebalance(ts0, {"MGM": 25000}, sleeve_tag="test")
    assert len(fills0) == 1 and fills0.iloc[0]["side"] == "BUY" and fills0.iloc[0]["shares"] == 25000

    ts1 = et("2024-03-04 09:30")
    fills1 = broker.rebalance(ts1, {}, sleeve_tag="test")   # flatten (not mentioned -> target 0)
    assert len(fills1) == 1 and fills1.iloc[0]["side"] == "SELL" and fills1.iloc[0]["shares"] == -25000

    expected_gross = 25000 * (44.0 - 40.0)
    expected_fee = 1e-4 * (25000 * 40.0) + 1e-4 * (25000 * 44.0)
    assert broker.current_shares() == {}
    last_acct = broker._account_history[-1]
    assert last_acct["net_pnl"] == pytest.approx(expected_gross - expected_fee, abs=TOL)


def test_paper_broker_risk_limit_blocks_oversized_order(tmp_path):
    days = [pd.Timestamp("2024-03-01")]
    prices = store({"MGM": {days[0]: 40.0}})
    costs = CostModel.zero()
    broker = PaperBroker(prices, costs, base_notional=1_000_000.0, out_dir=tmp_path)
    ts0 = et("2024-03-01 09:30")
    # 5x base notional on one name -> violates both gross (4x) and per-name (2x) caps.
    fills = broker.rebalance(ts0, {"MGM": int(5_000_000 / 40.0)}, sleeve_tag="test")
    assert len(fills) == 0
    assert broker.current_shares() == {}


def test_paper_broker_stale_data_blocks_new_entry_but_allows_flatten(tmp_path):
    days = [pd.Timestamp("2024-03-01"), pd.Timestamp("2024-03-04")]
    prices = store({"MGM": {days[0]: 40.0, days[1]: 41.0}})
    costs = CostModel.zero()
    broker = PaperBroker(prices, costs, base_notional=1_000_000.0, out_dir=tmp_path)
    ts0 = et("2024-03-01 09:30")
    broker.rebalance(ts0, {"MGM": 1000}, sleeve_tag="test", data_is_stale=False)
    assert broker.current_shares() == {"MGM": 1000}

    ts1 = et("2024-03-04 09:30")
    # Increasing the position while stale is blocked...
    broker.rebalance(ts1, {"MGM": 2000}, sleeve_tag="test", data_is_stale=True)
    assert broker.current_shares() == {"MGM": 1000}
    # ...but flattening while stale is allowed.
    broker.rebalance(ts1, {}, sleeve_tag="test", data_is_stale=True)
    assert broker.current_shares() == {}


# =================================================================================================
# 7. run_bot --mode replay parity, and --mode live refusal
# =================================================================================================
def test_run_bot_replay_matches_fake_backtest(tmp_path):
    md = _synthetic_model_data(n_months=16)
    prices = _synthetic_price_store_for(md)
    costs = CostModel(fee_bps=1.0, half_spread_bps={}, default_half_spread_bps=2.0, spread_mult=1.0,
                       impact_k=0.0, borrow_annual=0.01)
    legs = strat.DEFAULT_LEGS

    start = calendar_lib.next_trading_day(pd.Timestamp(md["opsnet_public"].min()) - pd.Timedelta(days=3))
    end = calendar_lib.next_trading_day(pd.Timestamp(md["ngcb_public"].max()) + pd.Timedelta(days=35))

    report = run_bot.run_replay(start, end, md, prices, costs, legs=legs, base_notional=1_000_000.0,
                                 start_capital=10_000_000.0, run_trades_fn=fake_run_trades,
                                 sample="all", out_dir=tmp_path / "replay")
    assert report["ok"], report


def test_run_bot_live_mode_refuses_without_credentials():
    with pytest.raises(run_bot.LiveTradingRefused):
        run_bot.run_live(True, env={})
    with pytest.raises(run_bot.LiveTradingRefused):
        run_bot.run_live(False, env={"WEBULL_APP_KEY": "x", "WEBULL_APP_SECRET": "y"})


def test_run_bot_cli_live_refuses_cleanly(monkeypatch, capsys):
    monkeypatch.delenv("WEBULL_APP_KEY", raising=False)
    monkeypatch.delenv("WEBULL_APP_SECRET", raising=False)
    rc = run_bot.main(["--mode", "live", "--i-understand-real-money"])
    assert rc == 2
    assert "REFUSED" in capsys.readouterr().out


# =================================================================================================
# 8. FIXES FOR THE ROUND-3/4 REVIEW FINDINGS (tests/test_ledger_bot_review.py has the tester's own
#    strict-xfail versions; each test below pins the same fix with this file's own data)
# =================================================================================================
SYMS = ["MGM", "WYNN", "RRR", "BYD"]
LINEAR = CostModel(fee_bps=1.0, half_spread_bps={}, default_half_spread_bps=2.0, spread_mult=1.0,
                   impact_k=0.0, borrow_annual=0.0)       # every fill pays exactly 3 bps of its notional


def store_oc(bars: dict) -> PriceStore:
    """bars = {sym: {"YYYY-MM-DD": (open, close)}} -> daily-only PriceStore. Open != close, so a
    test can tell an open fill from a close fill."""
    rows = []
    for sym, by_day in bars.items():
        for d, (o, c) in by_day.items():
            rows.append({"date": pd.Timestamp(d), "ticker": sym, "open": o, "high": max(o, c),
                         "low": min(o, c), "close": c, "adj_close": c, "volume": 1e6, "dollar_volume": 5e7})
    return PriceStore(daily=pd.DataFrame(rows), minute={})


def _truncate(closes: dict, last_day) -> PriceStore:
    """A daily-only store holding only the bars up to and including `last_day` (end-of-day data)."""
    last_day = pd.Timestamp(last_day)
    return store({sym: {d: px for d, px in by.items() if d <= last_day} for sym, by in closes.items()})


# ---- 8a. quotes ---------------------------------------------------------------------------------
def test_last_completed_session_and_quote_as_of_only_look_backwards():
    # Thanksgiving week 2023: 11-23 closed, 11-24 is a 13:00 early close.
    d = pd.Timestamp
    assert L.last_completed_session(et("2023-11-22 15:59")) == d("2023-11-21")
    assert L.last_completed_session(et("2023-11-22 16:00")) == d("2023-11-22")
    assert L.last_completed_session(et("2023-11-24 12:59")) == d("2023-11-22")
    assert L.last_completed_session(et("2023-11-24 13:00")) == d("2023-11-24")     # early close counts
    assert L.last_completed_session(et("2023-11-25 10:00")) == d("2023-11-24")     # Saturday
    assert L.last_completed_session("2023-11-27 08:00") == d("2023-11-24")         # naive = ET wall time

    prices = store({"MGM": {d("2023-11-21"): 10.0, d("2023-11-22"): 11.0, d("2023-11-27"): 99.0}})
    assert L.quote_as_of(prices, "MGM", et("2023-11-22 10:00")) == 10.0             # today's close not out yet
    assert L.quote_as_of(prices, "MGM", et("2023-11-22 17:00")) == 11.0
    assert L.quote_as_of(prices, "MGM", et("2023-11-27 10:00")) == 11.0             # 11-24 has no bar: steps back
    assert L.quote_as_of(prices, "MGM", et("2023-11-27 17:00")) == 99.0
    with pytest.raises(ValueError):
        L.quote_as_of(prices, "MGM", et("2023-11-21 10:00"), max_back=2)            # nothing earlier
    # reference_price: the same, plus ONE fallback to the date's own close when there is no history
    assert L.reference_price(prices, "MGM", et("2023-11-21 10:00")) == 10.0
    with pytest.raises(ValueError):
        L.reference_price(prices, "MGM", et("2023-11-20 10:00"))


# ---- 8b. paper broker ---------------------------------------------------------------------------
BARS_OC = {"2024-03-01": (40.0, 40.5), "2024-03-04": (40.6, 41.0),
           "2024-03-05": (41.2, 43.0), "2024-03-06": (43.5, 44.0)}


@pytest.mark.parametrize("now,last_bar,quote", [("2024-03-05 10:00", "2024-03-04", 41.0),
                                                ("2024-03-05 17:00", "2024-03-05", 43.0)])
def test_paper_new_order_fills_at_the_last_published_close(tmp_path, now, last_bar, quote):
    """REVIEW R3 (blocking): on realistic end-of-day data the forward-looking entry_price search finds
    no bar, and a day --mode paper really had to trade used to crash with ValueError. The order now
    fills at the last close PUBLISHED at `now` (yesterday's at 10:00, today's at 17:00)."""
    known = {d: v for d, v in BARS_OC.items() if d <= last_bar}
    b = PaperBroker(store_oc({"MGM": known}), CostModel.zero(), out_dir=tmp_path,
                    corporate_actions=ZERO_CORP_ACTIONS)
    fills = b.rebalance(et(now), {"MGM": 100})
    assert len(fills) == 1
    f = fills.iloc[0]
    assert (f["side"], f["shares"], f["price"], f["liquidity_source"]) == ("BUY", 100, quote, "quote")
    assert pd.Timestamp(f["ts"]) == et(now)
    acct = b._account_history[-1]
    assert acct["long_mv"] == pytest.approx(100 * quote) and acct["unrealized_pnl"] == 0.0
    # a new process on the same folder sees the position and has nothing left to do
    b2 = PaperBroker(store_oc({"MGM": known}), CostModel.zero(), out_dir=tmp_path,
                     corporate_actions=ZERO_CORP_ACTIONS)
    assert b2.current_shares() == {"MGM": 100}
    assert len(b2.rebalance(et(now), {"MGM": 100})) == 0


def test_price_modes_quote_never_peeks_at_a_later_bar(tmp_path):
    b = PaperBroker(store_oc({"MGM": BARS_OC}), CostModel.zero(), out_dir=tmp_path,
                    corporate_actions=ZERO_CORP_ACTIONS)
    ts = et("2024-03-05 10:00")        # every bar through 03-06 exists in this (historical) store
    assert b.rebalance(ts, {"MGM": 10}, price_mode="quote").iloc[0]["price"] == 41.0    # 03-04 close
    b.rebalance(ts, {})                                                                  # flat again
    assert b.rebalance(ts, {"MGM": 10}, price_mode="entry").iloc[0]["price"] == 43.5    # next open: replay rule
    b.rebalance(ts, {})
    assert b.rebalance(ts, {"MGM": 10}).iloc[0]["price"] == 43.5                         # "auto" = entry when it exists
    b.rebalance(ts, {})
    close_ts = et("2024-03-05 16:00")
    assert b.rebalance(close_ts, {"MGM": 10}, price_mode="close").iloc[0]["price"] == 43.0
    with pytest.raises(ValueError):
        b.rebalance(ts, {"MGM": 0}, price_mode="vwap")


def test_flip_through_zero_is_two_orders_but_one_net_fill(tmp_path):
    """REVIEW R4: long 100 -> short 50 is SELL 100 + SHORT 50 for a broker adapter; the blotter keeps
    ONE net fill per symbol (so it still nets against the backtest ledger one-for-one)."""
    bars = {"MGM": {"2024-03-01": (40.0, 40.0), "2024-03-04": (42.0, 42.0), "2024-03-05": (41.0, 41.0)}}
    b = PaperBroker(store_oc(bars), LINEAR, out_dir=tmp_path, corporate_actions=ZERO_CORP_ACTIONS)
    b.rebalance(et("2024-03-01 09:30"), {"MGM": 100})
    orders = b.rebalance(et("2024-03-04 09:30"), {"MGM": -50})
    assert sorted(zip(orders["side"], orders["shares"])) == [("SELL", -100), ("SHORT", -50)]
    assert (orders["price"] == 42.0).all()
    assert orders["fee_total"].sum() == pytest.approx(3e-4 * 150 * 42.0)           # fee on the COMBINED notional
    assert orders.set_index("side").loc["SELL", "fee_total"] == pytest.approx(3e-4 * 100 * 42.0)
    assert len(b._fills_history) == 2
    net = b._fills_history[-1]
    assert (net["side"], net["shares"], net["price"]) == ("SELL+SHORT", -150, 42.0)
    assert net["fee_total"] == pytest.approx(3e-4 * 150 * 42.0)
    a = b._account_history[-1]
    assert a["realized_pnl"] == pytest.approx(100 * (42.0 - 40.0))                 # the old lot realized...
    pos = b.positions_snapshot(et("2024-03-04 09:30")).set_index("symbol").loc["MGM"]
    assert pos["shares"] == -50 and pos["avg_cost"] == pytest.approx(42.0)          # ...a new lot at 42
    assert a["cash"] == pytest.approx(10e6 - 100 * 40.0 - 3e-4 * 100 * 40.0 + 150 * 42.0 - 3e-4 * 150 * 42.0)
    assert a["fees_total"] == pytest.approx(3e-4 * 100 * 40.0 + 3e-4 * 150 * 42.0)
    # and back the other way: short 50 -> long 20 is COVER 50 + BUY 20
    orders2 = b.rebalance(et("2024-03-05 09:30"), {"MGM": 20})
    assert sorted(zip(orders2["side"], orders2["shares"])) == [("BUY", 20), ("COVER", 50)]
    assert b._fills_history[-1]["side"] == "COVER+BUY" and b._fills_history[-1]["shares"] == 70


def test_flip_fee_is_charged_on_the_combined_notional_not_per_half(tmp_path):
    """Impact is superlinear in size, so costing SELL 400k and SHORT 200k separately would undercharge."""
    days = list(calendar_lib.trading_days("2023-11-01", "2024-03-05"))
    rng = np.random.default_rng(3)
    px, bars = 40.0, {}
    for d in days:
        o = px * (1 + rng.normal(0, 0.004))
        c = o * (1 + rng.normal(0, 0.012))
        px = c
        bars[str(d.date())] = (o, c)
    costs = CostModel(fee_bps=1.0, half_spread_bps={}, default_half_spread_bps=2.0, spread_mult=1.0,
                      impact_k=0.7, borrow_annual=0.0)
    prices = store_oc({"MGM": bars})
    b = PaperBroker(prices, costs, out_dir=tmp_path, corporate_actions=ZERO_CORP_ACTIONS)
    b.rebalance(et("2024-03-01 09:30"), {"MGM": 400_000}, allow_risk_violations=True)
    orders = b.rebalance(et("2024-03-04 09:30"), {"MGM": -200_000}, allow_risk_violations=True)
    sigma, adv = prices.sigma_adv("MGM", pd.Timestamp("2024-03-04"))
    price = bars["2024-03-04"][0]
    combined = L.leg_fee_breakdown(costs, "MGM", 600_000 * price, sigma, adv)[3]
    halves = (L.leg_fee_breakdown(costs, "MGM", 400_000 * price, sigma, adv)[3]
              + L.leg_fee_breakdown(costs, "MGM", 200_000 * price, sigma, adv)[3])
    assert combined > halves * 1.0001, "fixture must have a visible impact term"
    assert orders["fee_total"].sum() == pytest.approx(combined, rel=1e-12)
    assert orders["fee_impact"].sum() > 0


def test_risk_limits_are_checked_on_the_plan_not_on_overnight_price_drift(tmp_path):
    """A lone weight-2 sleeve is exactly 4x base notional gross: a mark-to-market check would block it
    after a 2% overnight move. With the plan's own notionals (what run_paper passes) it goes through."""
    bars = {s: {"2024-03-01": (100.0, 100.0), "2024-03-04": (102.0, 102.0)} for s in SYMS}
    targets = {"MGM": 10_000, "WYNN": 10_000, "RRR": -10_000, "BYD": -10_000}
    plan = {sym: sh * 100.0 for sym, sh in targets.items()}             # 4.0M gross at the sizing price
    now = et("2024-03-04 17:00")                                         # quote = 102 -> 4.08M marked
    blocked = PaperBroker(store_oc(bars), LINEAR, out_dir=tmp_path / "a", corporate_actions=ZERO_CORP_ACTIONS)
    assert len(blocked.rebalance(now, targets, price_mode="quote")) == 0
    assert any("gross exposure" in v for v in blocked.last_violations)
    ok = PaperBroker(store_oc(bars), LINEAR, out_dir=tmp_path / "b", corporate_actions=ZERO_CORP_ACTIONS)
    assert len(ok.rebalance(now, targets, price_mode="quote", planned_notionals=plan)) == 4
    assert ok.last_violations == []
    # the limit is still a limit: a PLAN over 4x is blocked
    over = {sym: n * 1.5 for sym, n in plan.items()}
    still = PaperBroker(store_oc(bars), LINEAR, out_dir=tmp_path / "c", corporate_actions=ZERO_CORP_ACTIONS)
    assert len(still.rebalance(now, targets, price_mode="quote", planned_notionals=over)) == 0


def test_a_symbol_with_no_price_data_is_blocked_not_a_crash(tmp_path):
    b = PaperBroker(store_oc({"MGM": BARS_OC}), CostModel.zero(), out_dir=tmp_path,
                    corporate_actions=ZERO_CORP_ACTIONS)
    fills = b.rebalance(et("2024-03-05 17:00"), {"MGM": 10, "XYZ": 5})
    assert list(fills["symbol"]) == ["MGM"]
    assert any(v.startswith("XYZ: no price data") for v in b.last_violations)
    assert b.current_shares() == {"MGM": 10}


def test_account_table_has_one_row_per_date_with_a_running_drawdown(tmp_path):
    bars = {"MGM": {"2024-03-01": (40.0, 40.0), "2024-03-04": (40.0, 36.0), "2024-03-05": (36.0, 38.0)}}
    b = PaperBroker(store_oc(bars), CostModel.zero(), out_dir=tmp_path, corporate_actions=ZERO_CORP_ACTIONS)
    for d in bars["MGM"]:
        o_ts, c_ts = calendar_lib.session_open_close(pd.Timestamp(d))
        b.rebalance(o_ts, {"MGM": 1000})
        b.rebalance(c_ts, {"MGM": 1000}, price_mode="close")
    acct = pd.read_csv(tmp_path / "paper_ledger_account.csv", parse_dates=["date"])
    assert len(acct) == 3 and acct["date"].is_unique                       # the close call replaced the open call
    assert list(acct["equity"].round(6)) == [10e6, 10e6 - 4000.0, 10e6 - 2000.0]
    assert np.allclose(acct["drawdown"], acct["equity"] / acct["equity"].cummax() - 1.0)
    assert acct["drawdown"].iloc[-1] == pytest.approx(-2000.0 / 10e6)
    # a restarted bot carries the peak forward: the next day's drawdown is still against the 10M peak
    b2 = PaperBroker(store_oc({"MGM": {**bars["MGM"], "2024-03-06": (38.0, 39.0)}}), CostModel.zero(),
                     out_dir=tmp_path, corporate_actions=ZERO_CORP_ACTIONS)
    b2.rebalance(calendar_lib.session_open_close(pd.Timestamp("2024-03-06"))[1], {"MGM": 1000}, price_mode="close")
    assert b2._account_history[-1]["drawdown"] == pytest.approx(-1000.0 / 10e6)


# ---- 8c. strategy: exit close, owner decision #1, sizing, model hook --------------------------------
def _key(tr):
    return (tr.sleeve, tr.signal_month)


def test_a_trade_is_flat_from_the_close_of_its_exit_session():
    """REVIEW R3: the old date-only rule kept a trade live through its WHOLE exit date, so a 17:00 paper
    run still targeted a position the backtest closed at 16:00."""
    md = _synthetic_model_data()
    prices = _synthetic_price_store_for(md)
    tr = strat.sleeves.build_sleeve_A(md)[-1]
    xs = tr.meta["exit_session"]
    open_ts, close_ts = calendar_lib.session_open_close(xs)

    def live(ts):
        return {_key(t) for t in strat.live_trades(ts, md)}

    assert _key(tr) in live(open_ts) and _key(tr) in live(close_ts - pd.Timedelta(minutes=1))
    assert _key(tr) not in live(close_ts) and _key(tr) not in live(close_ts + pd.Timedelta(hours=1))
    snap = {"model_data": md, "prices": prices}
    # what a 17:00 paper run holds == what the replay's own close-of-day call holds
    assert strat.target_positions(close_ts + pd.Timedelta(hours=1), snap) == \
        strat.shares_held_through(xs, md, strat.DEFAULT_LEGS, prices)
    assert strat.target_positions(open_ts, snap) != strat.target_positions(close_ts, snap)


def test_target_positions_skip_trades_voided_by_leg_fill_mismatch():
    """OWNER DECISION #1 (REVIEW R3, blocking): the engine voids a trade whose legs fill via different
    sources/sessions; the bot must not take it either (replay parity on real minute data)."""
    md = _synthetic_model_data()
    closes = _synthetic_closes_for(md)
    victim = [t for t in strat.sleeves.build_sleeve_A(md) if t.signal_month == md["month"].iloc[-1]][0]
    day = victim.meta["entry_session"]
    o_ts = calendar_lib.session_open_close(day)[0]
    # ONE 1-minute bar, MGM only, at the victim's open: MGM fills "1m", every other leg "daily_open"
    minute = {"MGM": pd.DataFrame([{"ts": o_ts, "open": closes["MGM"][day], "high": 1e9, "low": 0.0,
                                    "close": 1.0, "volume": 1, "rth": True}])}
    prices = PriceStore(daily=make_daily(closes), minute=minute)
    legs = strat.DEFAULT_LEGS
    assert [prices.entry_price(s, victim.info_ts)[2] for s in SYMS] == ["1m", "daily_open", "daily_open", "daily_open"]
    assert strat.trade_executable(victim, legs, prices) is False
    assert strat.trade_executable(victim, legs, _synthetic_price_store_for(md)) is True

    live = strat.live_trades(o_ts, md)
    assert _key(victim) in {_key(t) for t in live}, "live_trades still lists every candidate"
    others = [t for t in live if _key(t) != _key(victim)]
    got = strat.target_positions(o_ts, {"model_data": md, "prices": prices})
    assert got == strat.shares_for_trades(others, legs, prices)
    taken = strat.target_positions(o_ts, {"model_data": md, "prices": _synthetic_price_store_for(md)})
    assert taken != got                                   # ...and with consistent fills it IS traded
    # shares_held_through (the replay's close-of-day call) applies the same rule
    assert strat.shares_held_through(day, md, legs, prices) != \
        strat.shares_held_through(day, md, legs, _synthetic_price_store_for(md))


def test_a_trade_whose_fills_are_not_known_yet_is_not_voided():
    """Live, the entry bar has not printed: legs cannot be compared, so nothing is voided and nothing crashes."""
    md = _synthetic_model_data()
    closes = _synthetic_closes_for(md)
    tr = strat.sleeves.build_sleeve_A(md)[-1]
    day = tr.meta["entry_session"]
    prices = _truncate(closes, calendar_lib.prev_trading_day(day))        # nothing for the entry day yet
    assert strat.trade_executable(tr, strat.DEFAULT_LEGS, prices) is True
    o_ts = calendar_lib.session_open_close(day)[0]
    targets = strat.target_positions(o_ts, {"model_data": md, "prices": prices})      # must not raise
    assert targets
    with pytest.raises(ValueError):                                       # "fill" sizing needs the bar: fails loudly
        strat.target_positions(o_ts, {"model_data": md, "prices": prices}, sizing="fill")


def test_quote_sizing_is_hand_checked_and_ignores_later_minute_bars():
    """REVIEW R4: sizing used the first 1-minute bar at/after 09:30 -- a print 10 minutes AFTER as_of.
    Default sizing now uses only the last close published before the signal's info_ts."""
    md = _synthetic_model_data()
    closes = _synthetic_closes_for(md)
    tr = [t for t in strat.sleeves.build_sleeve_A(md) if t.signal_month == md["month"].iloc[-1]][0]
    day = tr.meta["entry_session"]
    o_ts = calendar_lib.session_open_close(day)[0]
    info_day = pd.Timestamp(tr.info_ts.date())                           # opsnet_public, 17:00 -> its close is out

    def world(mult):
        minute = {s: pd.DataFrame([{"ts": o_ts + pd.Timedelta(minutes=10), "open": closes[s][day] * mult,
                                    "high": 1e9, "low": 0.0, "close": 1.0, "volume": 1, "rth": True}])
                  for s in SYMS}
        return PriceStore(daily=make_daily(closes), minute=minute)

    legs = strat.DEFAULT_LEGS
    one = strat._trade_leg_shares(tr, legs, world(1.0), 1_000_000.0)
    assert one == {"MGM": int(tr.weight * 500_000 / closes["MGM"][info_day]),
                   "WYNN": int(tr.weight * 500_000 / closes["WYNN"][info_day]),
                   "RRR": int(-tr.weight * 500_000 / closes["RRR"][info_day]),
                   "BYD": int(-tr.weight * 500_000 / closes["BYD"][info_day])}

    def snap(mult):
        return {"model_data": md, "prices": world(mult)}

    base = strat.target_positions(o_ts, snap(1.0))
    assert base and strat.target_positions(o_ts, snap(1.3)) == base
    # "fill" sizing (the replay's) DOES read that print -- so the line above can really tell
    assert strat.target_positions(o_ts, snap(1.0), sizing="fill") != \
        strat.target_positions(o_ts, snap(1.3), sizing="fill")
    with pytest.raises(ValueError):
        strat.target_positions(o_ts, snap(1.0), sizing="vwap")


def test_fill_sizing_equals_the_ledgers_share_counts():
    """Replay parity rests on this: sizing="fill" and build_ledger round the SAME notional at the SAME
    entry fill, leg by leg."""
    md = _synthetic_model_data()
    prices = _synthetic_price_store_for(md)
    legs = strat.DEFAULT_LEGS
    trades = run_bot.build_reference_trades(md)
    checked = 0
    for tr in trades[-8:]:
        result = fake_run_trades([tr], legs, prices, LINEAR)
        fills, _p, _a = L.build_ledger(result, legs, prices, LINEAR, corporate_actions=ZERO_CORP_ACTIONS)
        ledger_shares = {r.symbol: int(r.shares) for r in fills.itertuples() if r.side in ("BUY", "SHORT")}
        assert strat._trade_leg_shares(tr, legs, prices, 1_000_000.0, "fill") == ledger_shares
        checked += 1
    assert checked >= 5


def _real_run_trades():
    try:
        from src.lib.engine import run_trades
    except Exception as exc:                               # pragma: no cover
        pytest.skip(f"real engine not importable: {exc}")
    return run_trades


def test_beta_hedge_ratio_and_shares_match_the_real_engine_and_ledger():
    """Open issue from the first build: the bot's beta used a different cut-off date than the engine's.
    In "fill" sizing both end strictly before the entry session d0, so hedge_ratio and shares agree."""
    days = calendar_lib.trading_days("2023-01-03", "2024-06-28")
    rng = np.random.default_rng(11)
    mkt = rng.normal(0, 0.01, len(days))
    closes = {"SPY": {}, "MGM": {}, "WYNN": {}}
    levels = {"SPY": 400.0, "MGM": 40.0, "WYNN": 100.0}
    loads = {"SPY": 1.0, "MGM": 1.4, "WYNN": 0.7}
    for i, d in enumerate(days):
        for s in closes:
            levels[s] *= 1 + loads[s] * mkt[i] + rng.normal(0, 0.006)
            closes[s][d] = levels[s]
    prices = store(closes)
    legs = LegSpec(long_basket=["MGM", "WYNN"], hedge=["SPY"], hedge_mode="beta")
    tr = Trade("A", "2024-04", et("2024-05-15 17:00"), ("close_on", pd.Timestamp("2024-05-24")), 1.2, meta={})
    result = _real_run_trades()([tr], legs, prices, LINEAR, sample="dev")
    row = result.trades.iloc[0]
    assert row["skipped_reason"] == "" and 0.2 < row["hedge_ratio"] < 3.0
    basket, hedge, _fills = strat._entry_fills(tr, legs, prices)
    assert strat._hedge_ratio(tr, legs, prices, basket, hedge, "fill") == pytest.approx(row["hedge_ratio"], abs=1e-12)
    ledger_fills, _p, _a = L.build_ledger(result, legs, prices, LINEAR, corporate_actions=ZERO_CORP_ACTIONS)
    ledger_shares = {r.symbol: int(r.shares) for r in ledger_fills.itertuples() if r.side in ("BUY", "SHORT")}
    assert strat._trade_leg_shares(tr, legs, prices, 1_000_000.0, "fill") == ledger_shares
    # live ("quote") sizing uses history before the INFO date only -- never a later one
    live_ratio = strat._hedge_ratio(tr, legs, prices, basket, hedge, "quote")
    assert live_ratio == pytest.approx(
        strat._ew_beta(prices, basket, hedge, pd.Timestamp("2024-05-15")), abs=1e-12)


class _Model:
    """A stand-in trained model: records the factors it is shown and predicts a fixed weight."""
    trained_through = pd.Timestamp("2015-12-31")              # the hook requires it (audit ST-02)

    def __init__(self, weight):
        self.weight, self.seen = weight, []

    def predict_weight(self, factors):
        self.seen.append(factors)
        return self.weight


@pytest.fixture
def fake_factors(monkeypatch):
    import src.lib.factors as F
    fake = pd.DataFrame({"month": pd.to_datetime(["2024-01-01", "2024-02-01"]), "x": [1.0, 999.0],
                         "x__public": pd.to_datetime(["2024-02-10", "2030-01-01"])})
    monkeypatch.setattr(F, "_load", lambda: fake)
    return F


def test_model_hook_runs_with_a_tz_aware_as_of_and_sees_only_public_factors(fake_factors, monkeypatch):
    """REVIEW R3: factors.as_of compares tz-NAIVE public dates, so the tz-aware as_of every bot caller
    passes raised TypeError and target_positions(model=...) could never run."""
    md = _synthetic_model_data()
    prices = _synthetic_price_store_for(md)
    tr = strat.sleeves.build_sleeve_A(md)[-1]
    as_of = calendar_lib.session_open_close(tr.meta["entry_session"])[0]
    assert as_of.tzinfo is not None
    model = _Model(0.5)
    snap = {"model_data": md, "prices": prices}
    plain = strat.plan_targets(as_of, snap)
    with_model = strat.plan_targets(as_of, snap, model=model)
    assert model.seen and all(s.get("x") == 1.0 for s in model.seen)     # the 2030-public value is never seen
    row = [r for r in with_model["trades"] if r["sleeve"] == "A" and r["signal_month"] == tr.signal_month][0]
    assert row["model_weight"] == 0.5 and row["weight"] == 0.5 and row["rule_weight"] == tr.weight
    assert with_model["targets"] != plain["targets"]
    # D3: a factor made public on date D counts as known from 17:00 ET on D, not before
    d = pd.Timestamp
    assert strat._factor_decision_ts(et("2024-03-06 16:59")) == d("2024-03-05")
    assert strat._factor_decision_ts(et("2024-03-06 17:00")) == d("2024-03-06")
    same_day = pd.DataFrame({"month": pd.to_datetime(["2024-01-01", "2024-02-01"]), "x": [1.0, 999.0],
                             "x__public": pd.to_datetime(["2024-02-10", "2024-03-06"])})
    monkeypatch.setattr(fake_factors, "_load", lambda: same_day)
    assert fake_factors.as_of(strat._factor_decision_ts(et("2024-03-06 16:59")))["x"] == 1.0
    assert fake_factors.as_of(strat._factor_decision_ts(et("2024-03-06 17:00")))["x"] == 999.0


def test_a_model_that_predicts_zero_or_nan_means_no_trade_and_cached_trades_are_not_mutated(fake_factors):
    md = _synthetic_model_data()
    prices = _synthetic_price_store_for(md)
    tr = strat.sleeves.build_sleeve_A(md)[-1]
    as_of = calendar_lib.session_open_close(tr.meta["entry_session"])[0]
    trades = strat.build_trades(md)
    before = [(t.sleeve, t.signal_month, t.weight) for t in trades]
    snap = {"model_data": md, "prices": prices, "trades": trades}
    base = strat.target_positions(as_of, snap)
    assert strat.target_positions(as_of, {"model_data": md, "prices": prices}) == base     # cache == rebuilt
    for w in (0.0, float("nan")):
        info = strat.plan_targets(as_of, snap, model=_Model(w))["trades"]
        assert not [r for r in info if r["sleeve"] == "A"]                                  # sleeve A dropped
    strat.target_positions(as_of, snap, model=_Model(0.5))
    assert [(t.sleeve, t.signal_month, t.weight) for t in trades] == before                 # never mutated
    assert strat.target_positions(as_of, snap) == base


def test_plan_targets_reports_what_the_daily_report_needs():
    md = _synthetic_model_data()
    prices = _synthetic_price_store_for(md)
    tr = [t for t in strat.sleeves.build_sleeve_A(md) if t.signal_month == md["month"].iloc[-1]][0]
    as_of = calendar_lib.session_open_close(tr.meta["entry_session"])[0]
    plan = strat.plan_targets(as_of, {"model_data": md, "prices": prices})
    assert plan["targets"] == strat.target_positions(as_of, {"model_data": md, "prices": prices})
    row = [r for r in plan["trades"] if r["sleeve"] == "A"][0]
    assert row["signal_month"] == tr.signal_month and row["z"] == tr.meta["z"] and row["weight"] == tr.weight
    assert row["executable"] is True and row["model_weight"] is None
    assert row["entry_session"] == tr.meta["entry_session"] and row["exit_session"] == tr.meta["exit_session"]
    # planned dollars = shares x the price each trade was sized at; same symbols, same signs
    assert set(plan["notionals"]) == set(plan["targets"])
    for sym, n in plan["notionals"].items():
        assert np.sign(n) == np.sign(plan["targets"][sym])


# ---- 8d. ledger -----------------------------------------------------------------------------------
def test_residual_cash_is_noted_on_opening_fills():
    """ENGINE_SPEC addendum: 'shares (integer, rounded toward zero; residual cash noted)'."""
    d1, d2 = pd.Timestamp("2024-03-01"), pd.Timestamp("2024-03-04")
    prices = store_oc({"MGM": {"2024-03-01": (42.0, 42.0), "2024-03-04": (43.0, 43.0)},
                       "RRR": {"2024-03-01": (49.0, 49.0), "2024-03-04": (50.0, 50.0)}})
    legs = FakeLegSpec(["MGM"], ["RRR"], "dollar")
    row = {"sleeve": "A", "signal_month": "2024-02", "info_ts": et("2024-03-01 09:30"),
           "entry_ts": et("2024-03-01 09:30"), "d0": d1, "d1": d2, "weight": 0.5, "gross_ret": np.nan,
           "cost_ret": np.nan, "net_ret": np.nan, "hedge_ratio": 1.0, "fill_source": "daily_open",
           "skipped_reason": ""}
    result = FakeResult(pd.DataFrame([row]), pd.DataFrame(columns=["net_pnl"]))
    fills, _p, _a = L.build_ledger(result, legs, prices, LINEAR, corporate_actions=ZERO_CORP_ACTIONS)
    assert list(fills.columns) == L.FILLS_COLUMNS and L.FILLS_COLUMNS[-1] == "residual_cash"
    by = {(r.symbol, r.side): r for r in fills.itertuples()}
    assert by[("MGM", "BUY")].shares == 11904
    assert by[("MGM", "BUY")].residual_cash == pytest.approx(500_000 - 11904 * 42.0) == pytest.approx(32.0)
    assert by[("RRR", "SHORT")].shares == -10204
    assert by[("RRR", "SHORT")].residual_cash == pytest.approx(500_000 - 10204 * 49.0)
    assert by[("MGM", "SELL")].residual_cash == 0.0 and by[("RRR", "COVER")].residual_cash == 0.0
    assert (fills["residual_cash"] >= 0).all()


# ---- 8e. replay: fill-by-fill parity, mid-position windows, owner decision #1, the real engine -----
REPLAY_COSTS = CostModel(fee_bps=1.0, half_spread_bps={}, default_half_spread_bps=2.0, spread_mult=1.0,
                         impact_k=0.0, borrow_annual=0.01)


@pytest.fixture(scope="module")
def replay_world():
    md = _synthetic_model_data(n_months=16)
    closes = _synthetic_closes_for(md)
    prices = store(closes)
    end = calendar_lib.next_trading_day(pd.Timestamp(md["ngcb_public"].max()) + pd.Timedelta(days=35))
    legs = strat.DEFAULT_LEGS
    result = fake_run_trades(run_bot.build_reference_trades(md), legs, prices, REPLAY_COSTS)
    fills, _p, _a = L.build_ledger(result, legs, prices, REPLAY_COSTS, corporate_actions=ZERO_CORP_ACTIONS)
    # the first 12 months only build the z-score history -- start the replay just before the first trade
    start = calendar_lib.prev_trading_day(fills["ts"].apply(run_bot._to_date).min(), include_self=False)
    return {"md": md, "closes": closes, "prices": prices, "start": start, "end": end, "legs": legs, "fills": fills}


def _replay(world, out_dir, start=None, end=None, prices=None, run_trades_fn=fake_run_trades):
    kw = {} if run_trades_fn is None else {"sample": "all"}
    return run_bot.run_replay(world["start"] if start is None else start, world["end"] if end is None else end,
                              world["md"], world["prices"] if prices is None else prices, REPLAY_COSTS,
                              legs=world["legs"], run_trades_fn=run_trades_fn, out_dir=out_dir,
                              corporate_actions=ZERO_CORP_ACTIONS, **kw)


def test_replay_parity_is_fill_by_fill_and_never_touches_the_paper_ledger(replay_world, tmp_path, monkeypatch):
    w = replay_world
    # the replay's default folder is results/bot/replay/, not the paper account's results/bot/
    monkeypatch.setattr(run_bot, "BOT_DIR", tmp_path / "bot")
    (tmp_path / "bot").mkdir()
    sentinel = tmp_path / "bot" / "paper_ledger_fills.csv"
    sentinel.write_text("paper account stays untouched")
    rep = run_bot.run_replay(w["start"], w["end"], w["md"], w["prices"], REPLAY_COSTS, legs=w["legs"],
                             run_trades_fn=fake_run_trades, sample="all", corporate_actions=ZERO_CORP_ACTIONS)
    assert rep["ok"] is True and rep["fills_match"] is True and rep["fill_mismatches"] == []
    assert rep["carried_in"] == {} and 0 < rep["n_replay_fills"] <= rep["n_backtest_fills"]
    assert sentinel.read_text() == "paper account stays untouched"
    assert (tmp_path / "bot" / "replay" / "paper_ledger_fills.csv").exists()
    # a second replay starts from an empty book again (it never reloads its own earlier ledger)
    again = run_bot.run_replay(w["start"], w["end"], w["md"], w["prices"], REPLAY_COSTS, legs=w["legs"],
                               run_trades_fn=fake_run_trades, sample="all", corporate_actions=ZERO_CORP_ACTIONS)
    assert again["ok"] is True and again["replay_net_pnl"] == pytest.approx(rep["replay_net_pnl"], abs=1e-9)


def test_replay_started_mid_position_reports_ok(replay_world, tmp_path):
    """REVIEW R3 (blocking): a window that starts while the backtest already holds something has the
    bot buy that book at the first open; the reference used to keep the EXIT but drop the earlier
    ENTRY, so a correct replay reported ok=False."""
    w = replay_world
    sessions = calendar_lib.trading_days(w["start"], w["end"])
    held = run_bot._eod_holdings(w["fills"], sessions)
    fill_days = w["fills"]["ts"].apply(run_bot._to_date)
    cand = [i for i in range(1, len(sessions))
            if (held.iloc[i - 1] != 0).any() and not (fill_days == sessions[i]).any()
            and (fill_days > sessions[i]).sum() >= 6]
    assert cand, "fixture needs a session that opens mid-position with no backtest fill of its own"
    i = cand[len(cand) // 2]
    rep = _replay(w, tmp_path / "mid", start=sessions[i])
    assert rep["ok"] is True and rep["fills_match"] is True, {k: rep[k] for k in ("per_symbol_diff", "fill_mismatches")}
    assert rep["carried_in"] == {sym: int(sh) for sym, sh in held.iloc[i - 1].items() if sh != 0}
    assert rep["carried_in"], "the bot really bought a carried-in book at the first open"
    assert rep["replay_shares"] == rep["backtest_shares"]
    assert rep["netting_aware_pnl_gap"] < 1e-4


def test_replay_parity_catches_a_fill_price_error_even_when_the_pnl_nets_out(replay_world, tmp_path, monkeypatch):
    """REVIEW R4: entries filled 20 bps dearer on BOTH legs of a dollar-neutral book cancel out of the
    P&L check and leave the holdings untouched; only comparing the fills themselves sees it."""
    w = replay_world
    clean = _replay(w, tmp_path / "clean")
    assert clean["ok"] is True and clean["n_replay_fills"] > 10
    real = PaperBroker._fill_price

    def dear(self, sym, as_of_ts, price_mode):
        px, ts, src = real(self, sym, as_of_ts, price_mode)
        return (px * 1.002 if price_mode == "entry" else px), ts, src

    monkeypatch.setattr(PaperBroker, "_fill_price", dear)
    rep = _replay(w, tmp_path / "dear")
    assert rep["ok"] is False and rep["fills_match"] is False
    first = rep["fill_mismatches"][0]
    assert first["price_replay"] / first["price_backtest"] == pytest.approx(1.002)
    assert first["shares_replay"] == first["shares_backtest"]            # same shares: only the price differs


def test_replay_matches_the_real_engine_on_synthetic_prices(replay_world, tmp_path):
    """Integration with the REAL src.lib.engine.run_trades (synthetic prices, nothing from data/): the
    bot, build_ledger and the engine agree fill for fill, and the ledger reconciles to the engine."""
    real = _real_run_trades()
    w = replay_world
    rep = _replay(w, tmp_path / "real", run_trades_fn=None)
    assert rep["ok"] is True and rep["fills_match"] is True, {k: rep[k] for k in ("per_symbol_diff", "fill_mismatches")}
    assert rep["n_replay_fills"] > 20
    result = real(run_bot.build_reference_trades(w["md"]), w["legs"], w["prices"], REPLAY_COSTS, sample="dev")
    executed = result.trades[result.trades["skipped_reason"] == ""]
    assert len(executed) >= 5
    ledger = L.build_ledger(result, w["legs"], w["prices"], REPLAY_COSTS, corporate_actions=ZERO_CORP_ACTIONS)
    rc = L.reconcile(ledger, result)
    assert rc["equity_change_matches_net_pnl"] is True and abs(rc["residual_bps_of_capital"]) < 5.0, rc


def test_replay_skips_the_trades_the_real_engine_voids(replay_world, tmp_path, monkeypatch):
    """OWNER DECISION #1 end to end: one trade's legs fill via different sources, so the REAL engine
    voids it (leg_fill_mismatch); the replay stays in parity only because the bot skips it too."""
    real = _real_run_trades()
    w = replay_world
    victim = [t for t in strat.sleeves.build_sleeve_A(w["md"]) if t.signal_month == w["md"]["month"].iloc[-1]][0]
    day = victim.meta["entry_session"]
    o_ts = calendar_lib.session_open_close(day)[0]
    minute = {"MGM": pd.DataFrame([{"ts": o_ts, "open": w["closes"]["MGM"][day], "high": 1e9, "low": 0.0,
                                    "close": 1.0, "volume": 1, "rth": True}])}
    prices = PriceStore(daily=make_daily(w["closes"]), minute=minute)
    result = real(run_bot.build_reference_trades(w["md"]), w["legs"], prices, REPLAY_COSTS, sample="dev")
    voided = result.trades[result.trades["skipped_reason"] == "leg_fill_mismatch"]
    assert len(voided) >= 1 and "A" in set(voided["sleeve"])

    rep = _replay(w, tmp_path / "voided", prices=prices, run_trades_fn=None)
    assert rep["ok"] is True and rep["fills_match"] is True, {k: rep[k] for k in ("per_symbol_diff", "fill_mismatches")}
    # control: a bot that ignored owner decision #1 would trade what the engine voided -> parity fails
    monkeypatch.setattr(strat, "_fills_agree", lambda *a, **k: True)
    bad = _replay(w, tmp_path / "ignores_rule1", prices=prices, run_trades_fn=None)
    assert bad["ok"] is False


# ---- 8f. --mode paper: the whole life of a position on end-of-day data, the report, the CLI -------
PAPER_COSTS = CostModel(fee_bps=1.0, half_spread_bps={}, default_half_spread_bps=2.0, spread_mult=1.0,
                        impact_k=0.0, borrow_annual=0.05)


@pytest.fixture(scope="module")
def paper_world():
    """One lone sleeve-A trade at weight +1.5 (z = 1.5 exactly), sleeve B at z = 0 (no trade) and sleeve
    C never triggering -- so the only live book is the one trade and its planned gross is 3x base."""
    md = _synthetic_model_data()
    hist = md["excess_natl"].iloc[:-1]
    md.loc[md.index[-1], "excess_natl"] = hist.mean() + 1.5 * hist.std(ddof=1)
    md.loc[md.index[-1], "longrange_excess_natl"] = md["longrange_excess_natl"].iloc[:-1].mean()
    md["hold_luck"] = 0.0
    tr = [t for t in strat.sleeves.build_sleeve_A(md) if t.signal_month == md["month"].iloc[-1]][0]
    assert tr.weight == pytest.approx(1.5)
    last_month = [t for t in strat.build_trades(md) if t.signal_month == md["month"].iloc[-1] and abs(t.weight) > 1e-6]
    assert last_month == [tr]
    return {"md": md, "closes": _synthetic_closes_for(md), "tr": tr}


def test_paper_mode_life_of_a_position_on_end_of_day_data(paper_world, tmp_path, capsys):
    """REVIEW R3 (blocking, end to end): the evening of an entry day with data through that day used to
    crash. Enter at the day's close quote, hold without re-trading, exit at the exit session's close."""
    md, closes, tr = paper_world["md"], paper_world["closes"], paper_world["tr"]
    out = tmp_path / "paper"
    d_in = pd.Timestamp(tr.meta["entry_session"])
    d_next = calendar_lib.next_trading_day(d_in)
    d_out = pd.Timestamp(tr.meta["exit_session"])
    info_day = pd.Timestamp(tr.info_ts.date())
    per_name = tr.weight * 1_000_000.0 / 2

    def run(day, hhmm="17:00"):
        return run_bot.run_paper(now=pd.Timestamp(f"{day.date()} {hhmm}", tz=TZ), model_data=md,
                                 prices=_truncate(closes, day), costs=PAPER_COSTS, out_dir=out,
                                 corporate_actions=ZERO_CORP_ACTIONS)

    # ---- entry evening: sized off the close published before the signal, filled at today's close
    rep = run(d_in)
    text = capsys.readouterr().out
    want = {"MGM": int(per_name / closes["MGM"][info_day]), "WYNN": int(per_name / closes["WYNN"][info_day]),
            "RRR": int(-per_name / closes["RRR"][info_day]), "BYD": int(-per_name / closes["BYD"][info_day])}
    assert rep["targets"] == want and rep["data_stale"] is False and rep["risk_violations"] == []
    orders = rep["orders"].set_index("symbol")
    assert set(orders.index) == set(SYMS) and (orders["liquidity_source"] == "quote").all()
    assert {s: orders.loc[s, "side"] for s in SYMS} == {"MGM": "BUY", "WYNN": "BUY", "RRR": "SHORT", "BYD": "SHORT"}
    for s in SYMS:
        assert orders.loc[s, "price"] == closes[s][d_in]
        assert orders.loc[s, "shares"] == want[s]
        assert orders.loc[s, "fee_total"] == pytest.approx(3e-4 * abs(want[s] * closes[s][d_in]))
    fees_in = float(orders["fee_total"].sum())
    assert rep["account"]["fees_total"] == pytest.approx(fees_in)
    assert rep["account"]["equity"] == pytest.approx(10e6 - fees_in)        # marked at the price it filled at
    gross_plan = sum(abs(v) for v in rep["planned_notionals"].values())
    assert 2_990_000 < gross_plan <= 3_000_000 + 1e-6                          # weight 1.5 x 4 legs x $0.5M = 3x base
    # the daily report names the signal, its z and weight, the risk checks and the cumulative costs
    low = text.lower()
    for needle in ("live signals", "signal_month", "weight", "risk checks", "ok, nothing blocked",
                   "fees_total", "borrow_cost", "dividends", "target positions", "today's orders"):
        assert needle in low, needle
    assert "1.5" in text and tr.signal_month in text

    # ---- next evening: nothing to do -- an open trade is NOT re-sized because the stock moved
    rep2 = run(d_next)
    assert rep2["targets"] == want and len(rep2["orders"]) == 0
    days = (d_next - d_in).days
    shorts = sum(abs(want[s]) * closes[s][d_in] for s in ("RRR", "BYD"))
    assert rep2["account"]["borrow_cost"] == pytest.approx(shorts * 0.05 * days / 365)
    # ...and running it again for the same evening changes nothing (one account row per date)
    rows_before = len(pd.read_csv(out / "paper_ledger_account.csv"))
    rep2b = run(d_next)
    assert len(rep2b["orders"]) == 0 and rep2b["account"]["equity"] == pytest.approx(rep2["account"]["equity"])
    assert len(pd.read_csv(out / "paper_ledger_account.csv")) == rows_before

    # ---- exit evening: flat at the exit session's close, exactly like the backtest's exit
    rep3 = run(d_out)
    assert rep3["targets"] == {} and rep3["data_stale"] is False
    exits = rep3["orders"].set_index("symbol")
    assert {s: exits.loc[s, "side"] for s in SYMS} == {"MGM": "SELL", "WYNN": "SELL", "RRR": "COVER", "BYD": "COVER"}
    for s in SYMS:
        assert exits.loc[s, "price"] == closes[s][d_out] and exits.loc[s, "shares"] == -want[s]
    a = rep3["account"]
    realized = sum(want[s] * (closes[s][d_out] - closes[s][d_in]) for s in SYMS)
    borrow = shorts * 0.05 * (d_out - d_in).days / 365
    fees = fees_in + sum(3e-4 * abs(want[s] * closes[s][d_out]) for s in SYMS)
    assert a["realized_pnl"] == pytest.approx(realized) and a["unrealized_pnl"] == 0.0
    assert a["fees_total"] == pytest.approx(fees) and a["borrow_cost"] == pytest.approx(borrow)
    assert a["net_pnl"] == pytest.approx(realized - fees - borrow) and a["long_mv"] == 0.0 and a["short_mv"] == 0.0
    acct = pd.read_csv(out / "paper_ledger_account.csv", parse_dates=["date"])
    assert list(acct["date"]) == [d_in, d_next, d_out] and acct["date"].is_unique


def test_paper_mode_before_the_close_holds_the_order_back_and_pre_open_does_not_enter(paper_world, tmp_path):
    """ROUND-5 review finding (fixed in the bot_demo pass): a morning run on end-of-day data used to fill the
    new entry at YESTERDAY's close -- a price printed before the 17:00 signal the trade is built on, so the
    paper P&L booked the overnight reaction to the release itself. Now the order is held back (the trade
    stays in the targets, the report says what it is waiting for) and goes out on the first run after a
    close at/after the signal has printed: the evening run, at that day's own close."""
    md, closes, tr = paper_world["md"], paper_world["closes"], paper_world["tr"]
    d_in = pd.Timestamp(tr.meta["entry_session"])
    prev = calendar_lib.prev_trading_day(d_in)
    store_through_prev = _truncate(closes, prev)            # a morning run: today's bar does not exist yet
    out = tmp_path / "paper"                                # ONE ledger for the whole day, like the owner's

    def run(hhmm, prices):
        return run_bot.run_paper(now=pd.Timestamp(f"{d_in.date()} {hhmm}", tz=TZ), model_data=md,
                                 prices=prices, costs=PAPER_COSTS, out_dir=out, corporate_actions=ZERO_CORP_ACTIONS)

    pre = run("08:00", store_through_prev)                   # before the 09:30 open the trade cannot have filled
    assert pre["targets"] == {} and len(pre["orders"]) == 0
    morning = run("10:00", store_through_prev)               # morning run on end-of-day data: must not raise...
    assert morning["data_stale"] is False and morning["targets"], "the strategy still wants the trade"
    assert len(morning["orders"]) == 0, "...but no order may use the close that printed before the signal"
    assert morning["positions"].empty
    assert len(morning["deferred"]) >= 1 and "waiting for the first close" in morning["deferred"][0]
    assert tr.signal_month in morning["deferred"][0]
    assert not (out / "paper_ledger_fills.csv").exists() or len(pd.read_csv(out / "paper_ledger_fills.csv")) == 0

    evening = run("17:00", _truncate(closes, d_in))          # today's close has printed, after the signal
    assert len(evening["orders"]) == 4 and evening["deferred"] == []
    for s in SYMS:
        assert evening["orders"].set_index("symbol").loc[s, "price"] == closes[s][d_in]
    assert tr.info_ts < calendar_lib.session_open_close(d_in)[1]          # that close is after the signal


def test_paper_report_explains_a_flat_book_after_the_development_sample(paper_world, tmp_path, capsys):
    md = paper_world["md"]
    rep = run_bot.run_paper(now=pd.Timestamp("2025-06-20 17:00", tz=TZ), model_data=md,
                            prices=_synthetic_price_store_for(md), costs=PAPER_COSTS, out_dir=tmp_path,
                            corporate_actions=ZERO_CORP_ACTIONS)
    assert rep["targets"] == {} and "holdout is locked" in rep["note"]
    assert "NOTE: " in capsys.readouterr().out


def test_cli_does_not_accept_abbreviated_options(monkeypatch, capsys):
    """REVIEW R4: argparse's default allow_abbrev accepted `--i` as --i-understand-real-money."""
    monkeypatch.setenv("WEBULL_APP_KEY", "k")
    monkeypatch.setenv("WEBULL_APP_SECRET", "s")
    hit = []
    monkeypatch.setattr(run_bot, "run_paper", lambda **k: hit.append("paper") or {"targets": {}})
    monkeypatch.setattr(run_bot, "_place_live_orders", lambda t: hit.append("orders"))
    for argv in (["--mode", "live", "--i"], ["--mode", "live", "--i-understand"], ["--mo", "live"]):
        with pytest.raises(SystemExit) as exc:
            run_bot.main(argv)
        assert exc.value.code == 2
    assert hit == []
    assert run_bot.main(["--mode", "live", "--i-understand-real-money"]) == 0     # the full flag + creds: reaches the stub
    assert hit == ["paper", "orders"]


def test_replay_windows_with_no_sessions_no_trades_or_weekend_bounds(replay_world, tmp_path):
    w = replay_world
    fill_days = w["fills"]["ts"].apply(run_bot._to_date)
    first, last = fill_days.min(), fill_days.max()
    day = pd.Timedelta(days=1)
    # a window with no session in it at all (a Saturday and a Sunday)
    sat = first - pd.Timedelta(days=first.dayofweek + 2)
    assert sat.dayofweek == 5
    nothing = _replay(w, tmp_path / "weekend_only", start=sat, end=sat + day)
    assert nothing["ok"] is True and nothing["n_replay_fills"] == 0 and nothing["replay_shares"] == {}
    # entirely before the first trade / entirely after the last exit: flat and in parity
    before = _replay(w, tmp_path / "before", start=first - 20 * day, end=first - 2 * day)
    after = _replay(w, tmp_path / "after", start=last + day, end=last + 10 * day)
    for rep in (before, after):
        assert rep["ok"] is True and rep["n_replay_fills"] == 0 and rep["carried_in"] == {}
    # bounds that are weekend days give exactly the same replay as the sessions inside them
    sun_after = last + pd.Timedelta(days=(6 - last.dayofweek) % 7)
    assert sun_after.dayofweek == 6
    loose = _replay(w, tmp_path / "loose", start=sat, end=sun_after)
    tight = _replay(w, tmp_path / "tight", start=calendar_lib.next_trading_day(sat), end=calendar_lib.prev_trading_day(sun_after))
    assert loose["ok"] is True and tight["ok"] is True
    assert loose["replay_net_pnl"] == pytest.approx(tight["replay_net_pnl"], abs=1e-9)
    assert loose["n_replay_fills"] == tight["n_replay_fills"] > 10


def test_paper_mode_blocks_new_entries_on_stale_data_but_does_not_crash(paper_world, tmp_path):
    md, closes, tr = paper_world["md"], paper_world["closes"], paper_world["tr"]
    d_in = pd.Timestamp(tr.meta["entry_session"])
    old = calendar_lib.shift_trading_days(d_in, -8)               # the data feed stopped 8 sessions ago
    rep = run_bot.run_paper(now=pd.Timestamp(f"{d_in.date()} 17:00", tz=TZ), model_data=md,
                            prices=_truncate(closes, old), costs=PAPER_COSTS, out_dir=tmp_path,
                            corporate_actions=ZERO_CORP_ACTIONS)
    assert rep["data_stale"] is True and rep["targets"] and len(rep["orders"]) == 0
    assert any("data is stale" in v for v in rep["risk_violations"])
    assert rep["positions"].empty


def test_risk_limits_can_be_set_from_the_cli_and_from_run_paper(paper_world, tmp_path, monkeypatch):
    """The 4x gross default binds whenever sleeves A and B overlap with combined |weight| > 2 (real 2024-11
    data: 4.47x), and the bot then refuses the later entry; the limits are now settable."""
    seen = {}
    monkeypatch.setattr(run_bot, "run_paper", lambda **k: seen.update(k) or {"targets": {}})
    assert run_bot.main(["--mode", "paper", "--max-gross-mult", "7", "--per-name-cap-mult", "3"]) == 0
    assert (seen["limits"].max_gross_exposure_mult, seen["limits"].per_name_cap_mult) == (7.0, 3.0)
    seen.clear()
    assert run_bot.main(["--mode", "paper"]) == 0 and seen == {}                 # no flags -> the defaults
    monkeypatch.undo()

    md, closes, tr = paper_world["md"], paper_world["closes"], paper_world["tr"]
    d_in = pd.Timestamp(tr.meta["entry_session"])
    now = pd.Timestamp(f"{d_in.date()} 17:00", tz=TZ)

    def run(limits, sub):
        return run_bot.run_paper(now=now, model_data=md, prices=_truncate(closes, d_in), costs=PAPER_COSTS,
                                 out_dir=tmp_path / sub, corporate_actions=ZERO_CORP_ACTIONS, limits=limits)

    tight = run(L.RiskLimits(max_gross_exposure_mult=2.0), "tight")              # plan is 3x base -> over a 2x cap
    assert len(tight["orders"]) == 0 and any("exceeds 2.0x base notional" in v for v in tight["risk_violations"])
    assert len(run(L.RiskLimits(max_gross_exposure_mult=3.5), "loose")["orders"]) == 4


def test_reconcile_reports_the_share_rounding_cash_left_undeployed():
    prices = store_oc({"MGM": {"2024-03-01": (42.0, 42.0), "2024-03-04": (43.0, 43.0)}})
    legs = FakeLegSpec(["MGM"], [], "none")
    row = {"sleeve": "A", "signal_month": "2024-02", "info_ts": et("2024-03-01 09:30"),
           "entry_ts": et("2024-03-01 09:30"), "d0": pd.Timestamp("2024-03-01"), "d1": pd.Timestamp("2024-03-04"),
           "weight": 0.5, "gross_ret": np.nan, "cost_ret": np.nan, "net_ret": np.nan, "hedge_ratio": 0.0,
           "fill_source": "daily_open", "skipped_reason": ""}
    result = FakeResult(pd.DataFrame([row]), pd.DataFrame(columns=["net_pnl"]))
    ledger = L.build_ledger(result, legs, prices, LINEAR, corporate_actions=ZERO_CORP_ACTIONS)
    rc = L.reconcile(ledger, result)
    assert rc["residual_cash_total"] == pytest.approx(500_000 - 11904 * 42.0) == pytest.approx(32.0)
    assert L.reconcile((pd.DataFrame(columns=L.FILLS_COLUMNS), pd.DataFrame(), pd.DataFrame(columns=L.ACCOUNT_COLUMNS)),
                       result)["residual_cash_total"] == 0.0


def test_dates_are_new_york_dates_for_utc_stamped_input(tmp_path):
    """20:30 ET on 03-05 is 01:30 UTC on 03-06: the book's date, the quote and the borrow/dividend
    accrual must all follow the New York date."""
    b = PaperBroker(store_oc({"MGM": BARS_OC}), CostModel.zero(), out_dir=tmp_path, corporate_actions=ZERO_CORP_ACTIONS)
    stamp = pd.Timestamp("2024-03-06 01:30", tz="UTC")
    assert stamp.tz_convert(TZ).date() == pd.Timestamp("2024-03-05").date()
    fills = b.rebalance(stamp, {"MGM": 10}, price_mode="quote")
    assert fills.iloc[0]["price"] == 43.0                       # 03-05's close: that session is over at 20:30 ET
    assert b._account_history[-1]["date"] == pd.Timestamp("2024-03-05")
    assert L.last_completed_session(stamp) == pd.Timestamp("2024-03-05")


def test_default_costs_are_the_projects_standard_cost_model(paper_world, tmp_path, monkeypatch):
    """The bot must charge the backtest's fees: measured half-spreads for MGM/WYNN (not the bare 3 bps)."""
    monkeypatch.setattr(run_bot, "load_half_spreads", lambda *a, **k: {"MGM": 1.25, "WYNN": 1.5})
    cm = run_bot.default_costs()
    assert cm.half_spread_bps == {"MGM": 1.25, "WYNN": 1.5}
    assert (cm.fee_bps, cm.default_half_spread_bps, cm.spread_mult, cm.impact_k, cm.borrow_annual) == \
        (1.0, 3.0, 1.0, 0.7, 0.005)
    md, closes, tr = paper_world["md"], paper_world["closes"], paper_world["tr"]
    d_in = pd.Timestamp(tr.meta["entry_session"])
    rep = run_bot.run_paper(now=pd.Timestamp(f"{d_in.date()} 17:00", tz=TZ), model_data=md,
                            prices=_truncate(closes, d_in), out_dir=tmp_path, corporate_actions=ZERO_CORP_ACTIONS)
    o = rep["orders"].set_index("symbol")
    for sym, bps in (("MGM", 1.25), ("WYNN", 1.5), ("RRR", 3.0), ("BYD", 3.0)):
        assert o.loc[sym, "fee_spread"] == pytest.approx(bps * 1e-4 * abs(o.loc[sym, "notional"]))
        assert o.loc[sym, "fee_commission"] == pytest.approx(1e-4 * abs(o.loc[sym, "notional"]))


def test_cli_now_option_is_paper_only(monkeypatch):
    seen = {}
    monkeypatch.setattr(run_bot, "run_paper", lambda **k: seen.update(k) or {"targets": {}})
    assert run_bot.main(["--mode", "paper", "--now", "2024-03-21 17:00"]) == 0
    assert seen == {"now": "2024-03-21 17:00"}
    for argv in (["--mode", "live", "--now", "2024-03-21"],
                 ["--mode", "replay", "--start", "2024-01-02", "--end", "2024-01-31", "--now", "2024-03-21"]):
        with pytest.raises(SystemExit) as exc:
            run_bot.main(argv)
        assert exc.value.code == 2
