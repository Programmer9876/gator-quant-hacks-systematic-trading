"""
test_engine_crosscheck.py -- independent, adversarial tests of src/lib (round 1, "crosscheck" lens).

What this file checks (all with PURE SYNTHETIC data -- never reads data/ or the real parquet files,
except ONE round-5 end-to-end test that read-only loads data/ohlcv_daily.csv and skips if it is absent):
  1. backtrader fill mechanics: bt_crosscheck.bt_round_trip really fills the entry at the entry
     session's OPEN and the exit at the exit session's CLOSE. Every synthetic bar has a UNIQUE
     open/high/low/close (price encodes the bar), and we also record backtrader's own
     order.executed.dt, so a fill on the wrong bar or wrong field cannot pass by coincidence.
  2. engine vs backtrader vs a THIRD hand calculation, per trade, on >= 20 trades (longs, shorts,
     |weight| != 1, hold_days and close_on exits, dollar / beta / no hedge), with overnight gaps
     (open != previous close) so an open-vs-previous-close mixup would show up.
  3. Line-by-line review items turned into tests: hold_days off-by-one across holidays, short-trade
     signs, borrow sign/size, beta hedge sizing (strictly pre-entry), daily P&L == trade P&L,
     overlapping trades add, holdout guard, NaN propagation, look-ahead in entry fills, tz handling.

Round 2 (appended at the bottom): an independent multi-leg backtrader book where backtrader itself
executes the SHORT sales (bt_crosscheck only ever goes long in backtrader), order-level inspection of
every fill crosscheck_trades submits, the end-to-end examples/synthetic_demo.py run, and new edge cases.

Tests marked xfail(strict=True) document a known, reported problem that is NOT a spec violation
(spec silent/ambiguous) -- they will start "XPASS -> fail" once someone fixes the code, which is
the cue to remove the marker. Plain failing tests are blocking bugs (see the tester report).

Run:  python -m pytest tests/test_engine_crosscheck.py -q
"""
import numpy as np
import pandas as pd
import pytest
import backtrader as bt

from src.config import DEV_END
from src.lib import calendar as cal
from src.lib import bt_crosscheck as btc
from src.lib.costs import CostModel
from src.lib.engine import LegSpec, Trade, run_trades
from src.lib.metrics import summarize
from src.lib.prices import PriceStore

TZ = "America/New_York"
SYMS = ["AAA", "BBB", "HHH", "GGG", "SPY"]


# ------------------------------------------------------------------------------------------------
# synthetic data
# ------------------------------------------------------------------------------------------------
def _sessions():
    return cal.trading_days("2022-01-03", "2025-03-31")


def make_daily(seed=11, adj_equals_close=True):
    """Long-format daily OHLCV. Random walk WITH overnight gaps (open != prev close).
    AAA/BBB/HHH/GGG load on SPY so beta hedging has something real to estimate."""
    rng = np.random.default_rng(seed)
    days = _sessions()
    n = len(days)
    mkt = rng.normal(0.0003, 0.01, n)
    start = {"AAA": 40.0, "BBB": 95.0, "HHH": 45.0, "GGG": 60.0, "SPY": 400.0}
    load = {"AAA": 1.4, "BBB": 1.2, "HHH": 0.9, "GGG": 0.7, "SPY": 1.0}
    frames = []
    for s in SYMS:
        idio = 0.0 if s == "SPY" else rng.normal(0, 0.012, n)
        r = load[s] * mkt + idio
        gap = rng.normal(0, 0.006, n)                         # overnight gap
        intraday = (1 + r) / (1 + gap) - 1                     # so close/prev_close = 1 + r
        close = start[s] * np.cumprod(1 + r)
        prev_close = np.r_[start[s], close[:-1]]
        open_ = prev_close * (1 + gap)
        assert np.allclose(close, open_ * (1 + intraday))
        adj = close.copy() if adj_equals_close else close * np.linspace(0.97, 1.0, n)
        vol = rng.integers(1_000_000, 4_000_000, n).astype(float)
        frames.append(pd.DataFrame({
            "date": days, "ticker": s, "open": open_, "high": np.maximum(open_, close) * 1.01,
            "low": np.minimum(open_, close) * 0.99, "close": close, "adj_close": adj,
            "volume": vol, "dollar_volume": vol * close,
        }))
    return pd.concat(frames, ignore_index=True)


def make_encoded_bars():
    """Single-symbol OHLC where every price uniquely identifies (bar index, field):
    open = 1000+i+0.25, high = +0.9, low = +0.1, close = +0.75."""
    days = cal.trading_days("2023-01-03", "2023-06-30")
    i = np.arange(len(days))
    return pd.DataFrame({"open": 1000 + i + 0.25, "high": 1000 + i + 0.9, "low": 1000 + i + 0.1,
                         "close": 1000 + i + 0.75, "volume": 1e6}, index=days)


@pytest.fixture(scope="module")
def daily():
    return make_daily()


def px(daily_df, sym, d, col):
    row = daily_df.loc[(daily_df["ticker"] == sym) & (daily_df["date"] == pd.Timestamp(d))]
    assert len(row) == 1, (sym, d)
    return float(row[col].iloc[0])


def info_at_17(day):
    d = cal.next_trading_day(pd.Timestamp(day), include_self=True)
    return pd.Timestamp(year=d.year, month=d.month, day=d.day, hour=17, tz=TZ)


def build_trades():
    """24 dev trades: alternating long/short, varied |weight|, both exit-rule kinds."""
    weights = [1.0, -1.0, 0.5, -2.0, 1.7, -0.3]
    trades = []
    months = pd.period_range("2023-01", "2024-12", freq="M")
    for k, m in enumerate(months):
        info = info_at_17(pd.Timestamp(year=m.year, month=m.month, day=10))
        if k % 2 == 0:
            rule = ("hold_days", 1 + (k % 9))
        else:
            rule = ("close_on", (info.tz_localize(None).normalize() + pd.Timedelta(days=9 + k % 5)))
        trades.append(Trade(sleeve="X", signal_month=str(m), info_ts=info,
                            exit_rule=rule, weight=weights[k % len(weights)]))
    return trades


# ------------------------------------------------------------------------------------------------
# 1. backtrader fill mechanics, inspected at the order level
# ------------------------------------------------------------------------------------------------
@pytest.fixture
def record_bt_orders(monkeypatch):
    """Wrap every strategy backtrader is given so we capture (isbuy, executed date, executed
    price, size) for every COMPLETED order -- straight from backtrader, not from bt_round_trip."""
    records = []
    orig = bt.Cerebro.addstrategy

    def addstrategy(self, strategy, *args, **kwargs):
        class _Recorder(strategy):
            def notify_order(self, order):
                if order.status == order.Completed:
                    records.append({
                        "isbuy": order.isbuy(),
                        "date": pd.Timestamp(bt.num2date(order.executed.dt).date()),
                        "price": float(order.executed.price),
                        "size": float(order.executed.size),
                        "comm": float(order.executed.comm),
                    })
                super().notify_order(order)
        return orig(self, _Recorder, *args, **kwargs)

    monkeypatch.setattr(bt.Cerebro, "addstrategy", addstrategy)
    return records


@pytest.mark.parametrize("entry_i,exit_i", [(1, 2), (5, 6), (10, 30), (40, 41), (3, 100)])
def test_bt_fills_at_entry_open_and_exit_close(record_bt_orders, entry_i, exit_i):
    bars = make_encoded_bars()
    d0, d1 = bars.index[entry_i], bars.index[exit_i]
    out = btc.bt_round_trip("ZZZ", bars, d0, d1, size=7)

    buys = [r for r in record_bt_orders if r["isbuy"]]
    sells = [r for r in record_bt_orders if not r["isbuy"]]
    assert len(buys) == 1 and len(sells) == 1
    # executed ON the right session...
    assert buys[0]["date"] == d0
    assert sells[0]["date"] == d1
    # ...at the right field (unique encoding: .25 = open, .75 = close)
    assert buys[0]["price"] == bars.loc[d0, "open"]
    assert sells[0]["price"] == bars.loc[d1, "close"]
    assert buys[0]["size"] == 7 and sells[0]["size"] == -7
    assert buys[0]["comm"] == 0 and sells[0]["comm"] == 0
    # and bt_round_trip reports exactly those numbers
    assert out["bt_entry_fill"] == buys[0]["price"] == out["expected_entry_fill"]
    assert out["bt_exit_fill"] == sells[0]["price"] == out["expected_exit_fill"]
    assert out["bt_gross_ret"] == pytest.approx(bars.loc[d1, "close"] / bars.loc[d0, "open"] - 1, abs=1e-15)


def test_bt_round_trip_high_priced_symbol_fills():
    """Integration fix #2 regression: big price * default size must not margin-reject."""
    bars = make_encoded_bars() * 50.0   # ~$50,000/share
    out = btc.bt_round_trip("BIG", bars, bars.index[3], bars.index[9])
    assert out["bt_entry_fill"] == bars.iloc[3]["open"]
    assert out["bt_exit_fill"] == bars.iloc[9]["close"]


def test_bt_round_trip_rejects_missing_padding_bars():
    bars = make_encoded_bars()
    with pytest.raises(ValueError):
        btc.bt_round_trip("ZZZ", bars, bars.index[0], bars.index[3])        # no bar before entry
    with pytest.raises(ValueError):
        btc.bt_round_trip("ZZZ", bars, bars.index[3], bars.index[-1])       # no bar after exit


# ------------------------------------------------------------------------------------------------
# 2. engine == backtrader == hand calculation, per trade
# ------------------------------------------------------------------------------------------------
def _hand_gross(daily_df, row, basket, hedge, ratio):
    """Independent gross return: positions drift (no rebalancing) and adj==close, so each leg's
    P&L telescopes to notional*(close(d1)/open(d0)-1)."""
    side = 1.0 if row["weight"] >= 0 else -1.0
    leg = lambda s: px(daily_df, s, row["d1"], "close") / px(daily_df, s, row["d0"], "open") - 1
    b = np.mean([leg(s) for s in basket])
    h = np.mean([leg(s) for s in hedge]) if hedge else 0.0
    return side * b - side * ratio * h


@pytest.mark.parametrize("legs", [
    LegSpec(long_basket=["AAA", "BBB"], hedge=["HHH", "GGG"], hedge_mode="dollar"),
    LegSpec(long_basket=["AAA", "BBB"], hedge=["SPY"], hedge_mode="beta"),
    LegSpec(long_basket=["AAA"], hedge=["HHH"], hedge_mode="none"),
], ids=["dollar", "beta", "none"])
def test_engine_vs_backtrader_vs_hand(daily, legs):
    trades = build_trades()
    xc = btc.crosscheck_trades(trades, legs, daily, sample="dev")
    per = xc["per_trade"]
    assert xc["n_trades"] >= 20
    assert (per["weight"] < 0).sum() >= 8, "need plenty of short trades"
    assert xc["max_abs_diff"] < 1e-6, per.sort_values("abs_diff").tail()

    eng = run_trades(trades, legs, PriceStore(daily=daily, minute={}), CostModel.zero()).trades
    eng = eng.loc[eng["skipped_reason"] == ""].reset_index(drop=True)
    assert len(eng) == len(per)
    hedge = [] if legs.hedge_mode == "none" else legs.hedge
    for i, row in eng.iterrows():
        # d0 = session after the 17:00 info day (no minute data -> daily open fallback)
        exp_d0 = cal.next_trading_day(row["info_ts"].tz_localize(None), include_self=False)
        assert row["d0"] == exp_d0
        assert row["fill_source"] == "daily_open"
        assert row["entry_ts"] == cal.session_open_close(exp_d0)[0]
        hand = _hand_gross(daily, row, legs.long_basket, hedge, row["hedge_ratio"])
        assert row["gross_ret"] == pytest.approx(hand, abs=1e-12)
        assert per.loc[i, "bt_gross_ret"] == pytest.approx(hand, abs=1e-12)
        assert row["gross_ret"] == pytest.approx(row["basket_ret"] + row["hedge_ret"], abs=1e-15)
        if legs.hedge_mode == "dollar":
            assert row["hedge_ratio"] == 1.0
        if legs.hedge_mode == "none":
            assert row["hedge_ratio"] == 0.0 and row["hedge_ret"] == 0.0


def test_crosscheck_detects_adjustment_residual():
    """With adj_close != close the engine (spec: day0 unadjusted, later days adj_close ratios) and
    backtrader (unadjusted close(d1)/open(d0)) legitimately differ; crosscheck must SEE that (i.e.
    it's not vacuous) and the residual must be exactly the adjustment-factor drift."""
    d = make_daily(adj_equals_close=False)
    legs = LegSpec(long_basket=["AAA"], hedge=[], hedge_mode="none")
    trades = build_trades()[:6]
    xc = btc.crosscheck_trades(trades, legs, d)
    assert xc["max_abs_diff"] > 1e-6
    for _, r in xc["per_trade"].iterrows():
        side = 1.0 if r["weight"] >= 0 else -1.0
        expected = side * (px(d, "AAA", r["d0"], "close") / px(d, "AAA", r["d0"], "open")
                           * px(d, "AAA", r["d1"], "adj_close") / px(d, "AAA", r["d0"], "adj_close") - 1)
        assert r["engine_gross_ret"] == pytest.approx(expected, abs=1e-12)


# ------------------------------------------------------------------------------------------------
# 3. engine accounting review items
# ------------------------------------------------------------------------------------------------
def _store(d):
    return PriceStore(daily=d, minute={})


def test_hold_days_off_by_one_across_holiday(daily):
    # info Fri 2023-06-30 17:00 -> d0 Mon 2023-07-03 (early close) ; July 4 holiday.
    legs = LegSpec(["AAA"], [], "none")
    t = Trade("X", "2023-05", pd.Timestamp("2023-06-30 17:00", tz=TZ), ("hold_days", 1), 1.0)
    res = run_trades([t], legs, _store(daily), CostModel.zero())
    row = res.trades.iloc[0]
    assert row["d0"] == pd.Timestamp("2023-07-03")
    assert row["d1"] == pd.Timestamp("2023-07-05")
    assert list(res.daily.index) == [pd.Timestamp("2023-07-03"), pd.Timestamp("2023-07-05")]
    assert (res.daily["exposure"] == 1.0).all()
    # hold_days=0 must be skipped (d1 == d0)
    t0 = Trade("X", "2023-05", pd.Timestamp("2023-06-30 17:00", tz=TZ), ("hold_days", 0), 1.0)
    assert run_trades([t0], legs, _store(daily), CostModel.zero()).trades.iloc[0]["skipped_reason"] == "exit_before_entry"


def test_close_on_weekend_rolls_forward_and_same_day_skips(daily):
    legs = LegSpec(["AAA"], [], "none")
    info = pd.Timestamp("2023-03-08 17:00", tz=TZ)            # d0 = Thu 2023-03-09
    r = run_trades([Trade("X", "m", info, ("close_on", "2023-03-11"), 1.0)], legs, _store(daily), CostModel.zero())
    assert r.trades.iloc[0]["d1"] == pd.Timestamp("2023-03-13")
    r = run_trades([Trade("X", "m", info, ("close_on", "2023-03-09"), 1.0)], legs, _store(daily), CostModel.zero())
    assert r.trades.iloc[0]["skipped_reason"] == "exit_before_entry"


def test_early_close_info_rolls_to_next_session(daily):
    # 2023-11-24 closes 13:00 -> 13:30 info is after the close -> next session Mon 11-27
    p = _store(daily)
    price, fill_ts, src = p.entry_price("AAA", pd.Timestamp("2023-11-24 13:30", tz=TZ))
    assert fill_ts == pd.Timestamp("2023-11-27 09:30", tz=TZ)
    assert price == px(daily, "AAA", "2023-11-27", "open") and src == "daily_open"


def test_short_signs_and_daily_mtm_hand_check(daily):
    """weight=-1, dollar hedge: basket legs short, hedge long. Check every day's P&L by hand
    with drifting notionals, and that daily sums equal trade P&L."""
    legs = LegSpec(["AAA", "BBB"], ["HHH"], "dollar")
    N = 2_000_000.0
    t = Trade("X", "m", pd.Timestamp("2023-09-12 17:00", tz=TZ), ("hold_days", 4), -1.0)
    res = run_trades([t], legs, _store(daily), CostModel.zero(), base_notional=N)
    row = res.trades.iloc[0]
    days = cal.trading_days(row["d0"], row["d1"])
    assert len(days) == 5
    signed = {"AAA": -N / 2, "BBB": -N / 2, "HHH": +N}
    exp_daily = pd.Series(0.0, index=days)
    for s, notional in signed.items():
        val = notional
        for j, d in enumerate(days):
            r = (px(daily, s, d, "close") / px(daily, s, d, "open") - 1 if j == 0
                 else px(daily, s, d, "adj_close") / px(daily, s, days[j - 1], "adj_close") - 1)
            exp_daily[d] += val * r
            val *= 1 + r
    assert np.allclose(res.daily["gross_pnl"].values, exp_daily.values, atol=1e-6)
    assert res.daily["gross_pnl"].sum() == pytest.approx(row["gross_ret"] * N, abs=1e-6)
    # a short basket that went up must lose money on the basket leg
    basket_move = np.mean([px(daily, s, row["d1"], "close") / px(daily, s, row["d0"], "open") - 1 for s in ["AAA", "BBB"]])
    assert np.sign(row["basket_ret"]) == -np.sign(basket_move)


def test_borrow_charged_only_on_short_legs_with_correct_size_and_sign(daily):
    only_borrow = CostModel(fee_bps=0, half_spread_bps={}, default_half_spread_bps=0, spread_mult=0,
                            impact_k=0, borrow_annual=0.05)
    info = pd.Timestamp("2023-04-05 17:00", tz=TZ)   # d0 Thu 04-06 (Good Friday 04-07)
    N = 1_000_000.0
    for w, short_notional in [(1.0, N), (-1.0, N), (-2.0, 2 * N), (0.5, 0.5 * N)]:
        legs = LegSpec(["AAA", "BBB"], ["HHH", "GGG"], "dollar")
        res = run_trades([Trade("X", "m", info, ("hold_days", 3), w)], legs, _store(daily), only_borrow, base_notional=N)
        row = res.trades.iloc[0]
        cal_days = (row["d1"] - row["d0"]).days
        exp_borrow = short_notional * 0.05 * cal_days / 365
        assert row["cost_ret"] == pytest.approx(-exp_borrow / (abs(w) * N), rel=1e-12)
        assert row["net_ret"] < row["gross_ret"]
        # borrow posted on exit day, as a negative cost
        assert res.daily.loc[row["d1"], "cost_pnl"] == pytest.approx(-exp_borrow, rel=1e-12)
        assert res.daily["net_pnl"].sum() == pytest.approx(row["net_ret"] * abs(w) * N, rel=1e-9)


def test_side_cost_uses_only_pre_entry_data(daily):
    legs = LegSpec(["AAA"], ["HHH"], "dollar")
    t = Trade("X", "m", pd.Timestamp("2023-08-14 17:00", tz=TZ), ("hold_days", 2), 1.0)
    base = run_trades([t], legs, _store(daily), CostModel()).trades.iloc[0]
    d0 = base["d0"]
    d2 = daily.copy()
    after = d2["date"] >= d0
    d2.loc[after, "dollar_volume"] = d2.loc[after, "dollar_volume"] * 1000   # look-ahead bait
    alt = run_trades([t], legs, _store(d2), CostModel()).trades.iloc[0]
    assert alt["cost_ret"] == pytest.approx(base["cost_ret"], rel=1e-12)
    assert base["cost_ret"] < 0


def test_beta_hedge_ratio_is_pre_entry_ols(daily):
    legs = LegSpec(["AAA", "BBB"], ["SPY"], "beta")
    t = Trade("X", "m", pd.Timestamp("2024-03-12 17:00", tz=TZ), ("hold_days", 3), -1.0)
    row = run_trades([t], legs, _store(daily), CostModel.zero()).trades.iloc[0]
    d0 = row["d0"]
    wide = daily.pivot(index="date", columns="ticker", values="adj_close").pct_change()
    hist = wide.loc[wide.index < d0].dropna().tail(252)
    basket = hist[["AAA", "BBB"]].mean(axis=1)
    beta = np.polyfit(hist["SPY"].values, basket.values, 1)[0]
    assert row["hedge_ratio"] == pytest.approx(beta, rel=1e-9)
    assert 0.8 < row["hedge_ratio"] < 1.8                 # synthetic loadings 1.4/1.2
    # hedge is LONG SPY for a short-basket trade, sized ratio * base notional
    spy = px(daily, "SPY", row["d1"], "close") / px(daily, "SPY", d0, "open") - 1
    assert row["hedge_ret"] == pytest.approx(+row["hedge_ratio"] * spy, abs=1e-12)
    # post-entry data must not change the beta
    d2 = daily.copy()
    d2.loc[(d2["date"] >= d0) & (d2["ticker"] == "SPY"), "adj_close"] *= 3.0
    row2 = run_trades([t], legs, _store(d2), CostModel.zero()).trades.iloc[0]
    assert row2["hedge_ratio"] == pytest.approx(row["hedge_ratio"], rel=1e-12)


def test_overlapping_trades_add(daily):
    legs = LegSpec(["AAA", "BBB"], ["HHH", "GGG"], "dollar")
    t = Trade("X", "m", pd.Timestamp("2023-10-03 17:00", tz=TZ), ("hold_days", 5), 1.0)
    one = run_trades([t], legs, _store(daily), CostModel())
    two = run_trades([t, t], legs, _store(daily), CostModel())
    assert np.allclose(two.daily["net_pnl"], 2 * one.daily["net_pnl"])
    assert np.allclose(two.daily["exposure"], 2 * one.daily["exposure"])


def test_daily_covers_gaps_between_trades_with_zeros(daily):
    legs = LegSpec(["AAA"], [], "none")
    ta = Trade("X", "a", pd.Timestamp("2023-01-10 17:00", tz=TZ), ("hold_days", 2), 1.0)
    tb = Trade("X", "b", pd.Timestamp("2023-02-10 17:00", tz=TZ), ("hold_days", 2), 1.0)
    res = run_trades([ta, tb], legs, _store(daily), CostModel())
    full = cal.trading_days(res.trades["d0"].min(), res.trades["d1"].max())
    assert list(res.daily.index) == list(full)
    assert not res.daily.isna().any().any()
    flat = res.daily["exposure"] == 0
    assert flat.sum() > 10 and (res.daily.loc[flat, "net_pnl"] == 0).all()


def test_full_run_daily_equals_trade_totals(daily):
    legs = LegSpec(["AAA", "BBB"], ["HHH", "GGG"], "dollar")
    N = 1_000_000.0
    res = run_trades(build_trades(), legs, _store(daily), CostModel(), base_notional=N)
    tr = res.trades.loc[res.trades["skipped_reason"] == ""]
    w = tr["weight"].abs()
    assert res.daily["gross_pnl"].sum() == pytest.approx((tr["gross_ret"] * w * N).sum(), rel=1e-9)
    assert res.daily["net_pnl"].sum() == pytest.approx((tr["net_ret"] * w * N).sum(), rel=1e-9)
    assert (tr["cost_ret"] < 0).all()
    assert np.allclose(res.daily["net_ret"], res.daily["net_pnl"] / N)


# ------------------------------------------------------------------------------------------------
# holdout guard
# ------------------------------------------------------------------------------------------------
def _straddle_trades():
    legs = LegSpec(["AAA"], ["HHH"], "dollar")
    dev_t = Trade("X", "2024-11", pd.Timestamp("2024-12-27 17:00", tz=TZ), ("hold_days", 5), 1.0)  # exits Jan 2025
    edge_t = Trade("X", "2024-12", pd.Timestamp("2024-12-31 17:00", tz=TZ), ("hold_days", 2), 1.0)  # d0 = 2025-01-02
    hold_t = Trade("X", "2025-01", pd.Timestamp("2025-02-10 17:00", tz=TZ), ("hold_days", 2), 1.0)
    return legs, [dev_t, edge_t, hold_t]


def test_holdout_trades_absent_from_dev_and_locked(daily, monkeypatch):
    """UPDATED (round 3, OWNER DECISIONS item 6, supersedes the old "a dev trade whose exit spills
    into Jan 2025 is allowed to complete" expectation this test used to assert): a trade is dev only
    if its WHOLE window (entry..exit) is <= DEV_END. dev_t's exit spills into Jan 2025, so a 'dev'
    run drops it (counted, skipped_reason='straddles_holdout', no P&L) instead of letting it
    complete on 2025 prices; edge_t/hold_t's entries are themselves already past DEV_END, so they
    still leave NO row at all in dev (unchanged rule). Under 'holdout', dev_t now belongs there too
    (its window isn't fully inside dev), alongside edge_t/hold_t -- all 3 trades appear."""
    monkeypatch.delenv("RUN_HOLDOUT", raising=False)
    legs, trades = _straddle_trades()
    res = run_trades(trades, legs, _store(daily), CostModel())
    assert len(res.trades) == 1
    assert res.trades.iloc[0]["skipped_reason"] == "straddles_holdout"
    assert res.trades.iloc[0]["d0"] <= pd.Timestamp(DEV_END)
    assert pd.isna(res.trades.iloc[0]["gross_ret"])
    for s in ("holdout", "all"):
        with pytest.raises(PermissionError):
            run_trades(trades, legs, _store(daily), CostModel(), sample=s)
        with pytest.raises(PermissionError):
            btc.crosscheck_trades(trades, legs, daily, sample=s)
    monkeypatch.setenv("RUN_HOLDOUT", "1")
    hold_res = run_trades(trades, legs, _store(daily), CostModel(), sample="holdout")
    assert len(hold_res.trades) == 3
    assert (hold_res.trades["skipped_reason"] == "").all()


def test_dev_result_has_no_rows_entering_after_dev_end(daily, monkeypatch):
    # FIXED: run_trades now applies the dev/holdout sample filter as soon as d0 is known, before
    # appending even a skipped (e.g. exit_before_entry) row.
    monkeypatch.delenv("RUN_HOLDOUT", raising=False)
    legs = LegSpec(["AAA"], ["HHH"], "dollar")
    t = Trade("X", "2025-01", pd.Timestamp("2025-02-10 17:00", tz=TZ), ("close_on", "2025-02-01"), 1.0)
    res = run_trades([t], legs, _store(daily), CostModel())
    assert (res.trades["d0"].dropna() <= pd.Timestamp(DEV_END)).all()


# ------------------------------------------------------------------------------------------------
# entry-price timing (look-ahead) -- BLOCKING if these fail
# ------------------------------------------------------------------------------------------------
def _minute_bars(day, start="09:30", end="15:59", price=50.0):
    o, _ = cal.session_open_close(day)
    ts = pd.date_range(pd.Timestamp(f"{pd.Timestamp(day).date()} {start}", tz=TZ),
                       pd.Timestamp(f"{pd.Timestamp(day).date()} {end}", tz=TZ), freq="1min")
    return pd.DataFrame({"ts": ts, "open": price, "high": price, "low": price, "close": price,
                         "volume": 100, "rth": True})


@pytest.mark.parametrize("info", ["2023-02-01 11:00", "2023-02-01 15:30"])
def test_daily_fallback_never_fills_before_info_ts(daily, info):
    """No minute data at all (true for every trade before 2018-05, and for crosscheck runs):
    an intraday info_ts must NOT be filled at that same morning's 09:30 open."""
    ts = pd.Timestamp(info, tz=TZ)
    _, fill_ts, _ = _store(daily).entry_price("AAA", ts)
    assert fill_ts >= ts, f"look-ahead: filled at {fill_ts} for info at {ts}"


def test_minute_gap_fallback_never_fills_before_info_ts(daily):
    """Minute bars exist but the last one starts before ts (e.g. info 15:59:30) -> the >30-min gap
    fallback must not return the same day's 09:30 open."""
    p = PriceStore(daily=daily, minute={"AAA": pd.concat([_minute_bars("2023-02-01"), _minute_bars("2023-02-02")])})
    ts = pd.Timestamp("2023-02-01 15:59:30", tz=TZ)
    _, fill_ts, _ = p.entry_price("AAA", ts)
    assert fill_ts >= ts, f"look-ahead: filled at {fill_ts} for info at {ts}"


def test_premarket_info_rolls_to_0930_minute_bar(daily):
    """Spec: 'If ts is outside RTH roll to next session 09:30' -> pre-market 08:00 on a session must
    use that session's 09:30 1-minute bar, not the >30-min-gap daily fallback."""
    p = PriceStore(daily=daily, minute={"AAA": _minute_bars("2023-02-01", price=55.5)})
    price, fill_ts, src = p.entry_price("AAA", pd.Timestamp("2023-02-01 08:00", tz=TZ))
    assert fill_ts == pd.Timestamp("2023-02-01 09:30", tz=TZ)
    assert (price, src) == (55.5, "1m")


def test_minute_entry_respects_info_time_and_tz(daily):
    bars = _minute_bars("2023-02-01")
    bars.loc[:, "open"] = np.arange(len(bars), dtype=float)
    p = PriceStore(daily=daily, minute={"AAA": bars})
    price, fill_ts, src = p.entry_price("AAA", pd.Timestamp("2023-02-01 15:15:30", tz="UTC"))  # = 10:15:30 ET
    assert fill_ts == pd.Timestamp("2023-02-01 10:16", tz=TZ) and src == "1m"
    assert price == float((fill_ts - pd.Timestamp("2023-02-01 09:30", tz=TZ)).seconds // 60)
    # naive info_ts is interpreted as ET
    _, f2, _ = p.entry_price("AAA", pd.Timestamp("2023-02-01 10:15:30"))
    assert f2 == fill_ts


# FIXED (round 4): PriceStore._minute_rth now replaces the ts column with assign() (ET-aware) instead
# of writing into the existing column's dtype -- naive ts is read as ET, a UTC column is converted.
def test_minute_ts_naive_or_utc_input_handled(daily):
    bars = _minute_bars("2023-02-01")
    naive = bars.copy()
    naive["ts"] = naive["ts"].dt.tz_localize(None)
    _, f1, _ = PriceStore(daily=daily, minute={"AAA": naive}).entry_price("AAA", pd.Timestamp("2023-02-01 10:00", tz=TZ))
    utc = bars.copy()
    utc["ts"] = utc["ts"].dt.tz_convert("UTC")
    _, f2, _ = PriceStore(daily=daily, minute={"AAA": utc}).entry_price("AAA", pd.Timestamp("2023-02-01 10:00", tz=TZ))
    assert str(f1.tz) == TZ and str(f2.tz) == TZ


# ------------------------------------------------------------------------------------------------
# NaN propagation / universe filter consistency (notes, spec silent)
# ------------------------------------------------------------------------------------------------
# FIXED (round 4): engine._leg_daily_pnl raises ValueError on a NaN/0/inf day-ratio (blank close,
# adj_close or fill price) instead of booking a NaN P&L that metrics.summarize would silently drop.
def test_nan_price_is_not_silently_propagated(daily):
    d = daily.copy()
    d.loc[(d["ticker"] == "AAA") & (d["date"] == pd.Timestamp("2023-02-06")), "adj_close"] = np.nan
    legs = LegSpec(["AAA"], ["HHH"], "dollar")
    t = Trade("X", "m", pd.Timestamp("2023-02-01 17:00", tz=TZ), ("hold_days", 5), 1.0)
    try:
        res = run_trades([t], legs, _store(d), CostModel())
    except (ValueError, KeyError):
        return  # raising loudly is an acceptable fix
    row = res.trades.iloc[0]
    assert pd.notna(row["gross_ret"]) or row["skipped_reason"] != ""
    assert not res.daily["net_pnl"].isna().any()


def test_nan_daily_rows_silently_shrink_metrics(daily):
    """Used to document the consequence of the NaN issue above (summarize() silently dropped the
    NaN days, so the trade vanished from n_trades). FIXED (round 4): the engine now refuses to book
    the trade at all -- a loud ValueError naming the symbol and day -- so no NaN row can reach
    summarize() in the first place."""
    d = daily.copy()
    d.loc[(d["ticker"] == "AAA") & (d["date"] == pd.Timestamp("2023-02-06")), "adj_close"] = np.nan
    with pytest.raises(ValueError, match="AAA.*2023-02-06"):
        run_trades([Trade("X", "m", pd.Timestamp("2023-02-01 17:00", tz=TZ), ("hold_days", 5), 1.0)],
                   LegSpec(["AAA"], ["HHH"], "dollar"), _store(d), CostModel())


# FIXED (round 4): crosscheck_trades now evaluates universe_filter on the same date the engine does
# (the info_ts date in ET), not on d0, so the two sides always drop the same symbols.
def test_universe_filter_date_consistent_engine_vs_crosscheck(daily):
    cutoff = pd.Timestamp("2023-03-09")      # info Wed 03-08 17:00, d0 Thu 03-09
    uf = lambda s, dt: not (s == "GGG" and pd.Timestamp(dt) >= cutoff)
    legs = LegSpec(["AAA", "BBB"], ["HHH", "GGG"], "dollar", universe_filter=uf)
    t = Trade("X", "m", pd.Timestamp("2023-03-08 17:00", tz=TZ), ("hold_days", 3), 1.0)
    xc = btc.crosscheck_trades([t], legs, daily)
    assert xc["max_abs_diff"] < 1e-6


# ================================================================================================
# ROUND 2 (crosscheck lens): an INDEPENDENT backtrader book with REAL shorts, order-level fill
# inspection inside crosscheck_trades itself, the end-to-end synthetic demo, and new edge cases
# found by reading src/lib line by line. Same rules as above: plain failing test = blocking code
# bug; xfail(strict=True) = documented note where the spec is silent/ambiguous.
# ================================================================================================
import os
import re
import subprocess
import sys

from src.config import ROOT, RUNS_CSV


def _independent_signed_notionals(daily_df, trade_row, legs, N):
    """Signed dollar notional per leg, computed WITHOUT engine/bt_crosscheck code: basket gets
    weight*N/len(basket) each, hedge gets -weight*ratio*N/len(hedge) each, where ratio is 1 for
    "dollar", 0 for "none", and an np.polyfit OLS slope of the EW basket on the EW hedge over the
    252 sessions strictly before d0 for "beta"."""
    w, d0 = float(trade_row["weight"]), trade_row["d0"]
    out = {s: w * N / len(legs.long_basket) for s in legs.long_basket}
    if legs.hedge_mode == "none" or not legs.hedge:
        return out, 0.0
    if legs.hedge_mode == "dollar":
        ratio = 1.0
    else:
        wide = daily_df.pivot(index="date", columns="ticker", values="adj_close").pct_change()
        hist = wide.loc[wide.index < d0].dropna().tail(252)
        ratio = float(np.polyfit(hist[legs.hedge].mean(axis=1).values,
                                 hist[legs.long_basket].mean(axis=1).values, 1)[0])
    for s in legs.hedge:
        out[s] = -w * ratio * N / len(legs.hedge)
    return out, ratio


def bt_book(daily_df, signed_notional, d0, d1):
    """ONE backtrader Cerebro holding EVERY leg of one trade at once, with backtrader itself
    executing the shorts (sell to open / buy to cover) -- unlike bt_crosscheck, which always goes
    long in backtrader and applies the side in plain python. Share size = |notional| / that
    session's OPEN (read inside next_open, i.e. only the open is known). Returns
    (pnl_from_fills, broker_value_change, completed_orders)."""
    d0, d1 = pd.Timestamp(d0), pd.Timestamp(d1)
    window = cal.trading_days(cal.prev_trading_day(d0), cal.next_trading_day(d1))
    cerebro = bt.Cerebro(stdstats=False, cheat_on_open=True)
    cerebro.broker.set_coc(True)
    cerebro.broker.setcommission(commission=0.0)
    start_cash = 1e12
    cerebro.broker.setcash(start_cash)
    for sym in signed_notional:
        sub = daily_df.loc[daily_df["ticker"] == sym].set_index("date").loc[window[0]:window[-1]]
        sub = sub[["open", "high", "low", "close", "volume"]].copy()
        assert list(sub.index) == list(window), sym
        sub["openinterest"] = 0.0
        cerebro.adddata(bt.feeds.PandasData(dataname=sub, name=sym))

    orders = []

    class Book(bt.Strategy):
        def next_open(self):
            if self.datas[0].datetime.date(0) == d0.date():
                for data in self.datas:
                    n = signed_notional[data._name]
                    if n == 0:
                        continue
                    size = abs(n) / data.open[0]
                    if n > 0:
                        self.buy(data=data, size=size, coc=False)
                    else:
                        self.sell(data=data, size=size, coc=False)

        def next(self):
            if self.datas[0].datetime.date(0) == d1.date():
                for data in self.datas:
                    if self.getposition(data).size != 0:
                        self.close(data=data)

        def notify_order(self, o):
            if o.status == o.Completed:
                orders.append({"sym": o.data._name, "isbuy": o.isbuy(),
                               "date": pd.Timestamp(bt.num2date(o.executed.dt).date()),
                               "price": float(o.executed.price), "size": float(o.executed.size)})

    cerebro.addstrategy(Book)
    strat = cerebro.run()[0]
    pnl = sum(-o["size"] * o["price"] for o in orders)
    return pnl, strat.broker.getvalue() - start_cash, orders


def _same_px(a, b):
    """backtrader's executed.price can differ from the bar value by 1 ulp (it is a size-weighted
    average internally); anything beyond ~1e-12 relative would be a genuinely different price."""
    return abs(a - b) <= 1e-12 * abs(b)


LEGSPECS = [
    LegSpec(long_basket=["AAA", "BBB"], hedge=["HHH", "GGG"], hedge_mode="dollar"),
    LegSpec(long_basket=["AAA", "BBB"], hedge=["SPY"], hedge_mode="beta"),
    LegSpec(long_basket=["AAA"], hedge=["HHH"], hedge_mode="none"),
]


@pytest.mark.parametrize("legs", LEGSPECS, ids=["dollar", "beta", "none"])
def test_independent_bt_book_with_real_shorts_matches_engine(daily, legs):
    """>=20 trades incl. shorts: backtrader's own multi-leg book (real short sales) must give the
    same dollar P&L as engine.run_trades, and every fill must be at open(d0) / close(d1)."""
    N = 1_000_000.0
    res = run_trades(build_trades(), legs, _store(daily), CostModel.zero(), base_notional=N)
    tr = res.trades.loc[res.trades["skipped_reason"] == ""]
    assert len(tr) >= 20 and (tr["weight"] < 0).sum() >= 8
    for _, row in tr.iterrows():
        signed, ratio = _independent_signed_notionals(daily, row, legs, N)
        assert row["hedge_ratio"] == pytest.approx(ratio, rel=1e-9, abs=1e-12)
        pnl, value_chg, orders = bt_book(daily, signed, row["d0"], row["d1"])
        n_live = sum(1 for v in signed.values() if v != 0)
        assert len(orders) == 2 * n_live
        for o in orders:
            n = signed[o["sym"]]
            opening = (o["isbuy"] == (n > 0))
            if opening:
                assert o["date"] == row["d0"] and _same_px(o["price"], px(daily, o["sym"], row["d0"], "open"))
                assert np.sign(o["size"]) == np.sign(n)                    # short legs really SOLD
            else:
                assert o["date"] == row["d1"] and _same_px(o["price"], px(daily, o["sym"], row["d1"], "close"))
        assert value_chg == pytest.approx(pnl, abs=1e-3)                   # broker agrees with fills
        bt_ret = pnl / (abs(row["weight"]) * N)
        assert abs(bt_ret - row["gross_ret"]) < 1e-9, (row["signal_month"], bt_ret, row["gross_ret"])


def test_crosscheck_trades_backtrader_orders_fill_at_open_and_close(daily, record_bt_orders):
    """Inspect EVERY backtrader order crosscheck_trades itself submits on a 24-trade run: one buy
    at open(d0) and one sell at close(d1) per leg, nothing else, zero commission."""
    legs = LEGSPECS[0]
    xc = btc.crosscheck_trades(build_trades(), legs, daily)
    assert xc["n_trades"] >= 20 and xc["max_abs_diff"] < 1e-6
    assert len(record_bt_orders) == 2 * xc["n_legs"] == 2 * 4 * xc["n_trades"]
    # records arrive in (trade, leg) order: buy then sell for each isolated Cerebro
    pairs = list(zip(record_bt_orders[0::2], record_bt_orders[1::2]))
    assert all(b["isbuy"] and not s["isbuy"] for b, s in pairs)
    per = xc["per_trade"].reset_index(drop=True)
    k = 0
    for _, row in per.iterrows():
        opens = {px(daily, sym, row["d0"], "open"): sym for sym in ["AAA", "BBB", "HHH", "GGG"]}
        closes = {px(daily, sym, row["d1"], "close"): sym for sym in ["AAA", "BBB", "HHH", "GGG"]}
        seen = set()
        for _leg in range(4):
            b, s = pairs[k]
            k += 1
            assert b["date"] == row["d0"] and s["date"] == row["d1"]
            assert b["comm"] == 0 and s["comm"] == 0
            # entry = THIS leg's open(d0), exit = the SAME leg's close(d1)
            b_sym = [v for kpx, v in opens.items() if _same_px(b["price"], kpx)]
            s_sym = [v for kpx, v in closes.items() if _same_px(s["price"], kpx)]
            assert len(b_sym) == 1 and b_sym == s_sym, (b, s, opens, closes)
            seen.add(b_sym[0])
        assert seen == {"AAA", "BBB", "HHH", "GGG"}


def test_crosscheck_is_not_vacuous_for_short_sign_bugs(daily, monkeypatch):
    """If the engine had a short-side sign bug, crosscheck_trades must flag it."""
    real = btc.run_trades

    def buggy(*a, **k):
        r = real(*a, **k)
        t = r.trades.copy()
        short = t["weight"] < 0
        t.loc[short, "gross_ret"] = -t.loc[short, "gross_ret"]
        r.trades = t
        return r

    monkeypatch.setattr(btc, "run_trades", buggy)
    xc = btc.crosscheck_trades(build_trades(), LEGSPECS[0], daily)
    assert xc["max_abs_diff"] > 1e-4


def test_minute_fills_equal_to_daily_open_give_identical_engine_results(daily):
    """The demo's crosscheck runs with minute={} while its reported numbers use 1m fills. When the
    09:30 1m bar opens at the daily open (as in the demo) both runs must agree exactly, so the
    crosscheck really covers the reported P&L; also checks the 1m branch picks the 09:30 bar."""
    legs = LEGSPECS[0]
    trades = build_trades()
    base = run_trades(trades, legs, _store(daily), CostModel()).trades
    minute = {}
    for sym in ["AAA", "BBB", "HHH", "GGG"]:
        frames = []
        for d0 in base["d0"].dropna().unique():
            o = px(daily, sym, d0, "open")
            b = _minute_bars(pd.Timestamp(d0), end="10:00", price=o)
            b.loc[1:, "open"] = o * 1.5          # bait: any bar other than 09:30 is very wrong
            frames.append(b)
        minute[sym] = pd.concat(frames, ignore_index=True)
    m = run_trades(trades, legs, PriceStore(daily=daily, minute=minute), CostModel()).trades
    ok = base["skipped_reason"] == ""
    assert (m.loc[ok, "fill_source"] == "1m").all()
    assert (m.loc[ok, "d0"] == base.loc[ok, "d0"]).all() and (m.loc[ok, "d1"] == base.loc[ok, "d1"]).all()
    for c in ["gross_ret", "cost_ret", "net_ret", "hedge_ratio"]:
        assert np.allclose(m.loc[ok, c].astype(float), base.loc[ok, c].astype(float), rtol=0, atol=1e-15), c


# ------------------------------------------------------------------------------------------------
# end-to-end: examples/synthetic_demo.py
# ------------------------------------------------------------------------------------------------
def _demo_daily_and_trades():
    from examples import synthetic_demo as demo
    sessions = cal.trading_days(demo._DAILY_START, demo._DAILY_END)
    d = demo.build_daily_prices(sessions)
    z = demo.sig.expanding_z(demo.build_signal(), min_periods=12)
    return demo, d, demo.build_sleeve_a_trades(z)


def test_demo_trades_crosscheck_and_independent_book(record_bt_orders):
    demo, d, trades = _demo_daily_and_trades()
    legs = LegSpec(long_basket=["MGM", "WYNN"], hedge=["RRR", "BYD"], hedge_mode="dollar")
    assert len(trades) >= 20 and sum(t.weight < 0 for t in trades) >= 5
    xc = btc.crosscheck_trades(trades, legs, d)
    assert xc["n_trades"] == len(trades) and xc["max_abs_diff"] < 1e-6
    assert len(record_bt_orders) == 2 * xc["n_legs"]
    for r in record_bt_orders:
        assert r["comm"] == 0
    # independent multi-leg backtrader book (real shorts) on the demo trades too
    N = 1_000_000.0
    res = run_trades(trades, legs, _store(d), CostModel.zero(), base_notional=N).trades
    for _, row in res.loc[res["skipped_reason"] == ""].iterrows():
        signed, _ = _independent_signed_notionals(d, row, legs, N)
        pnl, _, _ = bt_book(d, signed, row["d0"], row["d1"])
        assert abs(pnl / (abs(row["weight"]) * N) - row["gross_ret"]) < 1e-9


def test_demo_script_runs_end_to_end_without_touching_results_runs_csv():
    # results/runs.csv is appended to by OTHER concurrent steps, so compare the demo's own rows
    # (step="demo" / notes mention the demo), not the file's mtime.
    def demo_rows():
        if not RUNS_CSV.exists():
            return 0
        txt = RUNS_CSV.read_text(encoding="utf-8", errors="replace")
        return txt.count("synthetic_demo")
    before = demo_rows()
    env = dict(os.environ)
    env.pop("RUN_HOLDOUT", None)
    # Retry ONLY on this machine's documented Windows flake ("The handle is invalid" while numpy /
    # asyncio load their DLLs under heavy concurrent load) -- any other failure still fails at once.
    for _attempt in range(4):
        p = subprocess.run([sys.executable, "-m", "examples.synthetic_demo"], cwd=str(ROOT), env=env,
                           capture_output=True, text=True, timeout=900)
        if p.returncode == 0 or "handle is invalid" not in p.stderr:
            break
    assert p.returncode == 0, p.stderr[-3000:]
    m = re.search(r"cross-checked (\d+) trades / (\d+) legs; max_abs_diff = ([0-9.eE+-]+) \(PASS\)", p.stdout)
    assert m, p.stdout[-2000:]
    assert int(m.group(1)) >= 20 and float(m.group(3)) < 1e-6
    assert demo_rows() == before == 0, "demo must never write results/runs.csv"


# ------------------------------------------------------------------------------------------------
# new edge cases from the line-by-line review
# ------------------------------------------------------------------------------------------------
def test_crosscheck_zero_weight_trade(daily):
    """OWNER DECISION #5 (notes/ENGINE_SPEC.md "OWNER DECISIONS"): size_from_z(NaN or 0) and
    threshold_position(|z|<=k) both return weight 0 -- not a trade at all any more (owner,
    verbatim: "if its 0 weight why is it a trade"), so run_trades now skips it
    (skipped_reason='zero_weight') instead of recording a flat gross_ret=0.0 row. crosscheck_trades
    must not report a spurious mismatch for it (BLOCKING if this fails: it would compare engine's
    0.0 against side=+1 * per-unit basket return) -- it already ignores every skipped trade, so a
    'zero_weight' skip is covered for free."""
    t = Trade("C", "2023-02", pd.Timestamp("2023-03-08 17:00", tz=TZ), ("hold_days", 3), 0.0)
    eng = run_trades([t], LEGSPECS[0], _store(daily), CostModel.zero()).trades.iloc[0]
    assert eng["skipped_reason"] == "zero_weight" and pd.isna(eng["gross_ret"])
    xc = btc.crosscheck_trades([t], LEGSPECS[0], daily)
    assert xc["n_trades"] == 0
    assert not (xc["max_abs_diff"] > 1e-6), xc["per_trade"]


# FIXED (round 3, OWNER DECISION #5 extended -- owner, verbatim: "if its 0 weight why is it a
# trade"): a non-finite weight (NaN, +-inf) isn't a real trade size either, so run_trades now
# rejects it the same way as weight 0 (skipped_reason="zero_weight") instead of letting a NaN
# silently flow into gross_ret/cost_ret and the daily table.
def test_nan_weight_is_rejected_or_skipped(daily):
    t = Trade("C", "m", pd.Timestamp("2023-03-08 17:00", tz=TZ), ("hold_days", 3), float("nan"))
    try:
        res = run_trades([t], LEGSPECS[0], _store(daily), CostModel())
    except ValueError:
        return
    assert res.trades.iloc[0]["skipped_reason"] != "" or pd.notna(res.trades.iloc[0]["net_ret"])
    assert not res.daily.isna().any().any()


# FIXED (round 4): engine._resolve_exit_date reduces a tz-aware close_on timestamp to its ET
# calendar date before touching the (tz-naive) calendar.
def test_close_on_accepts_tz_aware_timestamp(daily):
    t = Trade("C", "m", pd.Timestamp("2023-03-08 17:00", tz=TZ),
              ("close_on", pd.Timestamp("2023-03-14 16:00", tz=TZ)), 1.0)
    row = run_trades([t], LEGSPECS[0], _store(daily), CostModel.zero()).trades.iloc[0]
    assert row["d1"] == pd.Timestamp("2023-03-14")


# FIXED (round 4): PriceStore._daily_df builds the parsed 'date' column with assign() instead of
# writing datetimes into the injected (possibly string) column.
def test_daily_with_string_dates_is_handled(daily):
    d2 = daily.copy()
    d2["date"] = d2["date"].dt.strftime("%Y-%m-%d")
    t = Trade("C", "m", pd.Timestamp("2023-03-08 17:00", tz=TZ), ("hold_days", 3), 1.0)
    a = run_trades([t], LEGSPECS[0], _store(d2), CostModel.zero()).trades.iloc[0]["gross_ret"]
    b = run_trades([t], LEGSPECS[0], _store(daily), CostModel.zero()).trades.iloc[0]["gross_ret"]
    assert a == pytest.approx(b, abs=1e-15)


# FIXED (round 4): engine._to_naive_date converts a tz-aware timestamp to America/New_York BEFORE
# dropping the tz, so a UTC-stamped info_ts gets its ET calendar date.
def test_universe_filter_date_uses_et_for_utc_info_ts(daily):
    seen = []
    uf = lambda s, dt: seen.append(pd.Timestamp(dt)) or True
    info_utc = pd.Timestamp("2023-03-08 21:00", tz=TZ).tz_convert("UTC")   # 2023-03-09 02:00 UTC
    run_trades([Trade("C", "m", info_utc, ("hold_days", 3), 1.0)],
               LegSpec(["AAA"], [], "none", universe_filter=uf), _store(daily), CostModel.zero())
    assert seen and seen[0] == pd.Timestamp("2023-03-08")


def test_crosscheck_handles_leg_filling_after_anchor_d0(daily):
    """FORMERLY xfail (crosscheck couldn't build a backtrader book for a hedge leg that fills a
    session later than the anchor, which the engine used to allow). OWNER DECISION #1
    (notes/ENGINE_SPEC.md OWNER DECISIONS item (a)) removes the underlying scenario entirely: HHH
    is missing its daily bar on d0, so its daily-open fallback would roll to the NEXT session --
    a different day from AAA's -- which is now a same-moment-fill mismatch, so the engine itself
    skips the trade. crosscheck_trades then has nothing to check (the engine skipped it), which is
    exactly why the old 'entry_date not in bars' crash can no longer happen."""
    d3 = daily.loc[~((daily["ticker"] == "HHH") & (daily["date"] == pd.Timestamp("2023-03-09")))]
    legs = LegSpec(["AAA"], ["HHH"], "dollar")
    t = Trade("C", "m", pd.Timestamp("2023-03-08 17:00", tz=TZ), ("hold_days", 3), 1.0)
    eng = run_trades([t], legs, _store(d3), CostModel.zero()).trades.iloc[0]
    assert eng["skipped_reason"] == "leg_fill_mismatch"
    xc = btc.crosscheck_trades([t], legs, d3)
    assert xc["n_trades"] == 0
    assert not (xc["max_abs_diff"] > 1e-6), xc["per_trade"]


def test_hedge_leg_late_fill_is_a_fill_mismatch(daily):
    """Engine side of the case above: HHH has no daily bar on d0 (so its own fallback would roll to
    the NEXT session, a different day from AAA's) -- under owner decision #1 this voids the whole
    trade instead of marking HHH from its own later fill day."""
    d3 = daily.loc[~((daily["ticker"] == "HHH") & (daily["date"] == pd.Timestamp("2023-03-09")))]
    legs = LegSpec(["AAA"], ["HHH"], "dollar")
    N = 1_000_000.0
    t = Trade("C", "m", pd.Timestamp("2023-03-08 17:00", tz=TZ), ("hold_days", 3), -1.0)
    row = run_trades([t], legs, _store(d3), CostModel.zero(), base_notional=N).trades.iloc[0]
    assert row["skipped_reason"] == "leg_fill_mismatch"
    assert row["d0"] == pd.Timestamp("2023-03-09")   # AAA's (voided) anchor fill
    assert pd.isna(row["hedge_ret"]) and pd.isna(row["basket_ret"])


@pytest.mark.parametrize("d,n,exp", [
    ("2023-07-01", 1, "2023-07-05"),    # Sat -> rolled to Mon 07-03, +1 skips July 4
    ("2023-07-01", 0, "2023-07-03"),
    ("2023-07-01", -1, "2023-06-30"),   # rolled FORWARD first, then back one
    ("2023-12-29", 1, "2024-01-02"),
    ("2024-03-28", 1, "2024-04-01"),    # Good Friday 2024-03-29
    ("2023-11-22", 1, "2023-11-24"),    # Thanksgiving; 11-24 is an early-close session
    ("2023-11-24", -2, "2023-11-21"),
])
def test_shift_trading_days_holidays(d, n, exp):
    assert cal.shift_trading_days(d, n) == pd.Timestamp(exp)


def test_hold_days_counts_sessions_from_d0_for_every_trade(daily):
    """hold_days n -> d1 is exactly n sessions after d0 (across Christmas/New Year), and the daily
    table has exactly n+1 sessions."""
    legs = LegSpec(["AAA"], [], "none")
    for k in range(1, 8):
        t = Trade("X", "m", pd.Timestamp("2023-12-20 17:00", tz=TZ), ("hold_days", k), 1.0)
        res = run_trades([t], legs, _store(daily), CostModel.zero())
        row = res.trades.iloc[0]
        sess = cal.trading_days(row["d0"], row["d1"])
        assert len(sess) == k + 1 and len(res.daily) == k + 1


def test_engine_weight_scaling_and_sign_symmetry(daily):
    """With impact off: doubling |weight| doubles dollar P&L and leaves per-unit returns unchanged;
    flipping the sign negates gross; a dollar hedge shorts N either way so per-unit cost matches."""
    cm = CostModel(impact_k=0.0)
    legs = LEGSPECS[0]
    info = pd.Timestamp("2023-05-10 17:00", tz=TZ)
    r1 = run_trades([Trade("X", "m", info, ("hold_days", 4), 1.0)], legs, _store(daily), cm)
    r2 = run_trades([Trade("X", "m", info, ("hold_days", 4), 2.0)], legs, _store(daily), cm)
    rm = run_trades([Trade("X", "m", info, ("hold_days", 4), -1.0)], legs, _store(daily), cm)
    a, b, c = r1.trades.iloc[0], r2.trades.iloc[0], rm.trades.iloc[0]
    assert b["gross_ret"] == pytest.approx(a["gross_ret"], abs=1e-14)
    assert b["cost_ret"] == pytest.approx(a["cost_ret"], abs=1e-14)
    assert c["gross_ret"] == pytest.approx(-a["gross_ret"], abs=1e-14)
    assert np.allclose(r2.daily["gross_pnl"], 2 * r1.daily["gross_pnl"])
    assert c["cost_ret"] == pytest.approx(a["cost_ret"], abs=1e-14)


# ================================================================================================
# ROUND 3 (crosscheck lens, after the OWNER DECISIONS 1-5 in notes/ENGINE_SPEC.md). Same rules:
# plain failing test = blocking bug; xfail(strict=True) = documented note (spec silent).
# ================================================================================================
from src.lib import signals as sig


def _round3_trades_and_data(daily_df):
    """build_trades() (24 real trades) + two early-close-day trades + four trades the engine must
    SKIP: two weight-0 signals (owner decision 5), one leg_fill_mismatch (owner decision 1: HHH has
    no daily bar on that trade's d0, so its daily-open fallback rolls to the next session) and one
    exit_before_entry. Returns (trades, daily data with that one HHH bar removed)."""
    gap_day = pd.Timestamp("2022-06-09")                       # d0 of the MISMATCH trade below
    d = daily_df.loc[~((daily_df["ticker"] == "HHH") & (daily_df["date"] == gap_day))].reset_index(drop=True)
    trades = build_trades()
    trades += [
        # early-close days: d0 = Mon 2023-07-03 (13:00 close), and an exit ON Fri 2023-11-24 (13:00 close)
        Trade("X", "EC1", pd.Timestamp("2023-06-30 17:00", tz=TZ), ("hold_days", 1), -1.3),
        Trade("X", "EC2", pd.Timestamp("2023-11-20 17:00", tz=TZ), ("close_on", "2023-11-24"), -0.8),
        # must be skipped
        Trade("X", "ZERO1", pd.Timestamp("2023-05-03 17:00", tz=TZ), ("hold_days", 3), 0.0),
        Trade("X", "ZERO2", pd.Timestamp("2024-02-07 17:00", tz=TZ), ("close_on", "2024-02-20"), -0.0),
        Trade("X", "MISMATCH", pd.Timestamp("2022-06-08 17:00", tz=TZ), ("hold_days", 3), 1.0),
        Trade("X", "EXITBEFORE", pd.Timestamp("2023-08-02 17:00", tz=TZ), ("close_on", "2023-08-01"), 1.0),
    ]
    return trades, d


def test_round3_crosscheck_ignores_skipped_trades_and_fills_open_close(daily, record_bt_orders):
    """>= 20 trades incl. shorts, mixed with every kind of skipped trade: crosscheck_trades must
    check exactly the engine's non-skipped trades (< 1e-6 each), submit NO backtrader orders for
    skipped ones, and every backtrader execution must be at open(d0) / close(d1) of the same leg."""
    legs = LEGSPECS[0]
    trades, d = _round3_trades_and_data(daily)
    eng = run_trades(trades, legs, _store(d), CostModel.zero()).trades
    reasons = dict(zip(eng["signal_month"], eng["skipped_reason"]))
    assert reasons["ZERO1"] == reasons["ZERO2"] == "zero_weight"
    assert reasons["MISMATCH"] == "leg_fill_mismatch"
    assert reasons["EXITBEFORE"] == "exit_before_entry"
    ok = eng.loc[eng["skipped_reason"] == ""].reset_index(drop=True)
    assert len(ok) == 26 and (ok["weight"] < 0).sum() >= 9

    xc = btc.crosscheck_trades(trades, legs, d)
    per = xc["per_trade"].reset_index(drop=True)
    assert xc["n_trades"] == len(ok) and xc["n_legs"] == 4 * len(ok)
    assert list(per["signal_month"]) == list(ok["signal_month"])
    assert (per["d0"].values == ok["d0"].values).all() and (per["d1"].values == ok["d1"].values).all()
    assert xc["max_abs_diff"] < 1e-6, per.sort_values("abs_diff").tail()

    # backtrader executions: exactly 2 per checked leg (so none for skipped trades), and each
    # buy/sell pair is open(d0) / close(d1) of ONE and the same leg symbol.
    assert len(record_bt_orders) == 2 * xc["n_legs"]
    pairs = list(zip(record_bt_orders[0::2], record_bt_orders[1::2]))
    k = 0
    for _, row in per.iterrows():
        for _leg in range(4):
            b, s = pairs[k]
            k += 1
            assert b["isbuy"] and not s["isbuy"] and b["comm"] == 0 == s["comm"]
            assert b["date"] == row["d0"] and s["date"] == row["d1"]
            syms = [x for x in ["AAA", "BBB", "HHH", "GGG"]
                    if _same_px(b["price"], px(d, x, row["d0"], "open"))
                    and _same_px(s["price"], px(d, x, row["d1"], "close"))]
            assert len(syms) == 1, (row["signal_month"], b, s)
    assert not any(o["date"] < pd.Timestamp("2023-01-01") for o in record_bt_orders)  # MISMATCH never sent
    # the two early-close-day trades were really cross-checked
    ec = per.set_index("signal_month")
    assert ec.loc["EC1", "d0"] == pd.Timestamp("2023-07-03") and ec.loc["EC2", "d1"] == pd.Timestamp("2023-11-24")


@pytest.mark.parametrize("info", ["2023-02-01 08:00", "2023-01-31 17:00", "2023-02-01 11:00"])
def test_round3_same_session_minute_fills_a_few_minutes_apart_are_not_voided(daily, info):
    """BLOCKING (owner decision 1 as written in notes/ENGINE_SPEC.md): a trade is skipped only "if
    any leg cannot fill intraday (no qualifying 1m bar <= 30 min after the target time, before that
    session's close)". Here every leg CAN fill intraday on the same session via the same "1m" rule
    -- the hedge's first Nasdaq print is just 2 minutes after the basket's (exactly what the real
    BYD/RRR parquet files look like: on real data the exact-timestamp check voids ~30-45% of
    MGM/WYNN vs RRR/BYD trades). Such a trade must go through, each leg at its own first bar."""
    day = pd.Timestamp("2023-02-01")
    aaa = _minute_bars(day, price=40.0)
    hhh = _minute_bars(day, price=45.0)
    hm = hhh["ts"].dt.hour * 100 + hhh["ts"].dt.minute
    hhh = hhh.loc[~hm.isin([930, 931, 1100, 1101])]        # thin name: no print in those minutes
    p = PriceStore(daily=daily, minute={"AAA": aaa, "HHH": hhh})
    t = Trade("A", "2022-12", pd.Timestamp(info, tz=TZ), ("hold_days", 3), 1.0)
    row = run_trades([t], LegSpec(["AAA"], ["HHH"], "dollar"), p, CostModel.zero()).trades.iloc[0]
    _, a_ts, a_src = p.entry_price("AAA", t.info_ts)
    _, h_ts, h_src = p.entry_price("HHH", t.info_ts)
    assert a_src == h_src == "1m" and a_ts.date() == h_ts.date() == day.date()
    assert h_ts - a_ts == pd.Timedelta(minutes=2)          # same session, same rule, 2 minutes apart
    assert row["skipped_reason"] == "", f"voided a same-session/same-rule trade: {row['skipped_reason']}"


def test_round3_yoy_rejects_a_missing_month():
    """BLOCKING (owner decision 3 + spec 'yoy(s) ... (complete index)'; 'Complete-month gaps are
    allowed only if explicitly reindexed by the caller'): a monthly index with a MISSING month is
    in order and duplicate-free, but s.shift(12) then silently compares against the wrong month
    (here 2021-02 vs 2020-01, a 13-month change; 2021-06 vs 2020-05 instead of NaN). yoy must raise
    (or return the true 12-month change), never a wrong lag."""
    idx = [f"{y}-{m:02d}" for y in (2020, 2021) for m in range(1, 13) if not (y == 2020 and m == 6)]
    s = pd.Series(np.arange(len(idx), dtype=float) + 100.0, index=idx)
    try:
        out = sig.yoy(s)
    except ValueError:
        return
    assert pd.isna(out["2021-06"]), "2021-06 YoY needs 2020-06, which does not exist"
    assert out["2021-02"] == pytest.approx(s["2021-02"] / s["2020-02"] - 1)


# FIXED (round 4): run_trades raises ValueError up front when a symbol appears in both long_basket
# and hedge (or twice on one side) -- the engine books one position per symbol per trade.
def test_round3_basket_hedge_overlap_rejected_or_correct(daily):
    legs = LegSpec(["AAA", "BBB"], ["AAA"], "dollar")
    t = Trade("X", "m", pd.Timestamp("2023-03-08 17:00", tz=TZ), ("hold_days", 3), 1.0)
    try:
        xc = btc.crosscheck_trades([t], legs, daily)
    except ValueError:
        return
    assert xc["max_abs_diff"] < 1e-6, xc["per_trade"]


@pytest.mark.xfail(strict=True, reason="NOTE: crosscheck_trades raises ValueError when a trade exits on "
                   "the LAST bar of daily_ohlc (or enters on the first): bt_round_trip needs one padding "
                   "session each side. The engine handles it; pad the backtrader feed instead of raising")
def test_round3_crosscheck_trade_exiting_on_last_bar(daily):
    cut = daily.loc[daily["date"] <= pd.Timestamp("2024-12-31")]
    t = Trade("X", "m", pd.Timestamp("2024-12-20 17:00", tz=TZ), ("close_on", "2024-12-31"), 1.0)
    xc = btc.crosscheck_trades([t], LegSpec(["AAA"], [], "none"), cut)
    assert xc["n_trades"] == 1 and xc["max_abs_diff"] < 1e-6


# ================================================================================================
# ROUND 4 (crosscheck lens, after the round-3 fixes: same-SESSION/same-source fill rule, item-6
# straddle skip, NaN-weight skip). Same rules: plain failing test = blocking bug; xfail(strict=True)
# = documented note where the spec is silent or no current caller is affected.
# ================================================================================================
def _per_trade_nan_count(xc):
    per = xc["per_trade"]
    return int(per["abs_diff"].isna().sum()) if len(per) else 0


def test_round4_crosscheck_does_not_pass_when_engine_returns_nan(daily, monkeypatch):
    """BLOCKING (a cross-check must never report agreement it did not see): crosscheck_trades
    computes max_abs_diff with pandas' .max(), which SKIPS NaN. So if the engine returns
    gross_ret=NaN for a trade that backtrader prices fine, that trade's abs_diff is NaN and simply
    vanishes from the max -- the cross-check reports ~1e-16 ("PASS") although one trade did not
    agree at all. Acceptable fixes: max_abs_diff becomes NaN/inf (or > 1e-6), or crosscheck raises."""
    real = btc.run_trades

    def nan_one(*a, **k):
        r = real(*a, **k)
        t = r.trades.copy()
        t.loc[t.index[3], "gross_ret"] = np.nan        # one completed trade comes back as NaN
        r.trades = t
        return r

    monkeypatch.setattr(btc, "run_trades", nan_one)
    try:
        xc = btc.crosscheck_trades(build_trades(), LEGSPECS[0], daily)
    except (ValueError, RuntimeError):
        return
    assert not (xc["max_abs_diff"] < 1e-6), (
        f"crosscheck reported max_abs_diff={xc['max_abs_diff']:.2e} while "
        f"{_per_trade_nan_count(xc)} trade(s) had a NaN engine/backtrader return")


def test_round4_crosscheck_does_not_pass_on_real_nan_price(daily):
    """Same bug through a REAL data path (no monkeypatch): one NaN adj_close mid-trade gives the
    engine gross_ret=NaN with skipped_reason='' (known engine note above), backtrader (which only
    uses open/close) prices the trade fine, and crosscheck_trades still reports PASS. Either layer
    may fix it: the engine raising/skipping the trade, or crosscheck surfacing the NaN."""
    d = daily.copy()
    d.loc[(d["ticker"] == "AAA") & (d["date"] == pd.Timestamp("2023-02-06")), "adj_close"] = np.nan
    t = Trade("X", "NANPX", pd.Timestamp("2023-02-01 17:00", tz=TZ), ("hold_days", 5), 1.0)
    legs = LegSpec(["AAA"], ["HHH"], "dollar")
    try:
        xc = btc.crosscheck_trades([t] + build_trades(), legs, d)
    except (ValueError, KeyError, RuntimeError):
        return
    per = xc["per_trade"]
    if not (len(per) and "NANPX" in set(per["signal_month"])):
        return                                       # engine skipped it -> nothing to compare
    assert not (xc["max_abs_diff"] < 1e-6), per.loc[per["signal_month"] == "NANPX"]


@pytest.mark.parametrize("info,exp_d0", [
    ("2023-03-08 08:00", "2023-03-08"),   # pre-market -> SAME session's open
    ("2023-03-08 11:00", "2023-03-09"),   # intraday, no minute data -> NEXT session's open (no look-ahead)
    ("2023-03-08 16:00", "2023-03-09"),   # exactly at the close -> next session
    ("2023-03-11 10:00", "2023-03-13"),   # Saturday -> Monday
    ("2023-11-24 13:00", "2023-11-27"),   # at the 13:00 EARLY close -> next session
    ("2023-11-24 12:00", "2023-11-27"),   # intraday on an early-close day -> next session
])
def test_round4_crosscheck_info_time_variants_fill_open_close(daily, record_bt_orders, info, exp_d0):
    """Every info-time shape a sleeve can produce, through the FULL crosscheck path (minute={} so
    every leg uses the daily-open rule together -> a same-rule fill, owner decision 1): engine d0 is
    the right session, the trade is NOT voided, backtrader buys at open(d0) and sells at close(d1)
    for every leg, and engine == backtrader per trade, long and short."""
    legs = LEGSPECS[0]
    trades = [Trade("X", f"L{info}", pd.Timestamp(info, tz=TZ), ("hold_days", 3), 1.3),
              Trade("X", f"S{info}", pd.Timestamp(info, tz=TZ), ("hold_days", 3), -0.7)]
    eng = run_trades(trades, legs, _store(daily), CostModel.zero()).trades
    assert (eng["skipped_reason"] == "").all(), eng[["signal_month", "skipped_reason"]]
    assert (eng["d0"] == pd.Timestamp(exp_d0)).all()
    assert (eng["entry_ts"] >= pd.Timestamp(info, tz=TZ)).all()        # never before the info
    xc = btc.crosscheck_trades(trades, legs, daily)
    assert xc["n_trades"] == 2 and xc["max_abs_diff"] < 1e-6
    d0 = pd.Timestamp(exp_d0)
    d1 = cal.shift_trading_days(d0, 3)
    assert len(record_bt_orders) == 2 * 4 * 2
    for b, s in zip(record_bt_orders[0::2], record_bt_orders[1::2]):
        assert b["isbuy"] and not s["isbuy"]
        assert b["date"] == d0 and s["date"] == d1
        syms = [x for x in ["AAA", "BBB", "HHH", "GGG"]
                if _same_px(b["price"], px(daily, x, d0, "open")) and _same_px(s["price"], px(daily, x, d1, "close"))]
        assert len(syms) == 1


def test_round4_crosscheck_skips_straddle_nanweight_and_mismatch_with_no_bt_orders(daily, record_bt_orders):
    """Owner decisions 1, 5 (+ the NaN/inf extension) and 6 together: a straddling trade
    ('straddles_holdout'), NaN/inf-weight trades ('zero_weight') and a mixed-session fill
    ('leg_fill_mismatch') must all be skipped by the engine AND produce zero backtrader orders,
    while the 24 ordinary trades (incl. >= 8 shorts) still agree < 1e-6."""
    legs = LEGSPECS[0]
    gap_day = pd.Timestamp("2022-06-09")
    d = daily.loc[~((daily["ticker"] == "GGG") & (daily["date"] == gap_day))].reset_index(drop=True)
    extra = [
        Trade("X", "STRADDLE", pd.Timestamp("2024-12-24 17:00", tz=TZ), ("close_on", "2025-01-06"), -1.0),
        Trade("X", "NANW", pd.Timestamp("2023-05-03 17:00", tz=TZ), ("hold_days", 3), float("nan")),
        Trade("X", "INFW", pd.Timestamp("2023-05-03 17:00", tz=TZ), ("hold_days", 3), float("-inf")),
        Trade("X", "MISMATCH", pd.Timestamp("2022-06-08 17:00", tz=TZ), ("hold_days", 3), -1.0),
    ]
    trades = build_trades() + extra
    eng = run_trades(trades, legs, _store(d), CostModel.zero()).trades
    reasons = dict(zip(eng["signal_month"], eng["skipped_reason"]))
    assert reasons["STRADDLE"] == "straddles_holdout"
    assert reasons["NANW"] == reasons["INFW"] == "zero_weight"
    assert reasons["MISMATCH"] == "leg_fill_mismatch"
    xc = btc.crosscheck_trades(trades, legs, d)
    per = xc["per_trade"]
    assert xc["n_trades"] == 24 and (per["weight"] < 0).sum() >= 8
    assert not set(per["signal_month"]) & {e.signal_month for e in extra}
    assert len(record_bt_orders) == 2 * 4 * 24
    assert xc["max_abs_diff"] < 1e-6
    # no backtrader order ever touched the straddle's or the mismatch's dates
    assert not any(o["date"] >= pd.Timestamp("2024-12-24") for o in record_bt_orders)
    assert not any(o["date"] < pd.Timestamp("2023-01-01") for o in record_bt_orders)


def test_round4_mixed_source_same_session_is_a_fill_mismatch(daily):
    """Owner decision 1 / spec item 7 ("skip ... when legs would end up on different sessions or
    different SOURCE rules"): pre-market info, AAA fills on its real 09:30 1-minute bar, HHH has no
    minute data and can only use the daily-open fallback -- SAME session, SAME 09:30 timestamp, but
    a different source rule -> the whole trade is voided, nothing booked."""
    p = PriceStore(daily=daily, minute={"AAA": _minute_bars("2023-02-01", price=40.0)})
    t = Trade("A", "m", pd.Timestamp("2023-02-01 08:00", tz=TZ), ("hold_days", 3), 1.0)
    _, a_ts, a_src = p.entry_price("AAA", t.info_ts)
    _, h_ts, h_src = p.entry_price("HHH", t.info_ts)
    assert a_ts == h_ts and (a_src, h_src) == ("1m", "daily_open")
    res = run_trades([t], LegSpec(["AAA"], ["HHH"], "dollar"), p, CostModel())
    row = res.trades.iloc[0]
    assert row["skipped_reason"] == "leg_fill_mismatch"
    assert pd.isna(row["gross_ret"]) and pd.isna(row["cost_ret"]) and len(res.daily) == 0


def test_round4_minute_fills_minutes_apart_book_each_legs_own_price(daily):
    """Round-3 fix check (same session + same "1m" source, different minutes is NOT a mismatch):
    each leg must book ITS OWN first-bar price (not the anchor's, not the daily open). Hand-check
    the dollar P&L: AAA fills at 09:30 @ 40.00, HHH (thin) at 09:33 @ 45.00; short basket."""
    day = pd.Timestamp("2023-02-01")
    aaa = _minute_bars(day, price=40.0)
    hhh = _minute_bars(day, start="09:33", price=45.0)
    p = PriceStore(daily=daily, minute={"AAA": aaa, "HHH": hhh})
    N = 1_000_000.0
    t = Trade("A", "m", pd.Timestamp("2023-02-01 08:00", tz=TZ), ("hold_days", 2), -1.0)
    row = run_trades([t], LegSpec(["AAA"], ["HHH"], "dollar"), p, CostModel.zero(), base_notional=N).trades.iloc[0]
    assert row["skipped_reason"] == "" and row["fill_source"] == "1m"
    assert row["entry_ts"] == pd.Timestamp("2023-02-01 09:30", tz=TZ)
    days = cal.trading_days(day, cal.shift_trading_days(day, 2))

    def leg(sym, fill, notional):
        val, tot = notional, 0.0
        for j, dd in enumerate(days):
            r = (px(daily, sym, dd, "close") / fill - 1 if j == 0
                 else px(daily, sym, dd, "adj_close") / px(daily, sym, days[j - 1], "adj_close") - 1)
            tot += val * r
            val *= 1 + r
        return tot

    assert row["basket_ret"] == pytest.approx(leg("AAA", 40.0, -N) / N, abs=1e-12)
    assert row["hedge_ret"] == pytest.approx(leg("HHH", 45.0, +N) / N, abs=1e-12)


# FIXED (round 4): run_trades (and so crosscheck_trades) raises ValueError for a base_notional that
# is not a positive finite number -- the reported fix options were "skip as 'zero_weight' or raise";
# both outcomes are accepted here, a $0 'completed' trade is not.
def test_round4_zero_base_notional_is_not_a_completed_trade(daily):
    try:
        xc = btc.crosscheck_trades(build_trades()[:4], LEGSPECS[0], daily, base_notional=0.0)
    except ValueError:
        return
    assert xc["n_trades"] == 0 or xc["max_abs_diff"] < 1e-6


@pytest.mark.xfail(strict=True, reason="NOTE: a beta hedge with < 2 pre-entry return observations gives "
                   "hedge_ratio NaN, which run_trades silently turns into 0.0 -> the trade completes UNHEDGED "
                   "with skipped_reason=''. Owner decision 1's spirit ('default to trade doesn't go thru') "
                   "suggests skipping/flagging instead; there is also no minimum history (5 obs -> a beta is "
                   "used). Only hits trades in the first days of the price history")
def test_round4_beta_hedge_without_history_is_not_silently_unhedged(daily):
    t = Trade("A", "m", pd.Timestamp("2022-01-03 17:00", tz=TZ), ("hold_days", 3), 1.0)
    row = run_trades([t], LegSpec(["AAA", "BBB"], ["SPY"], "beta"), _store(daily), CostModel.zero()).trades.iloc[0]
    assert row["skipped_reason"] != "" or row["hedge_ratio"] != 0.0


# ================================================================================================
# ROUND 5 (crosscheck lens, after the round-4 fix pass: NaN -> abs_diff=inf, ET dates, assign()).
# Same rules: plain failing test = blocking bug; xfail(strict=True) = documented note (spec silent /
# no real caller affected). The ONE real-data test below only READS data/ohlcv_daily.csv (never
# writes) and is skipped when the file is absent; everything else stays pure synthetic.
# ================================================================================================
from src.config import DATA


def _sleeve_like_trades(first_month, last_month):
    """Sleeve-A/C-shaped trades: info = 20th of t+1 at 17:00 ET (rolled to a session), exit the
    session after a ~27th-of-t+1 release (close_on) or 5/20 sessions later (hold_days). Weights
    alternate sign so half the trades are SHORT the basket."""
    out = []
    for k, m in enumerate(pd.period_range(first_month, last_month, freq="M")):
        t1 = m + 1
        info = info_at_17(pd.Timestamp(year=t1.year, month=t1.month, day=20))
        rel = cal.next_trading_day(pd.Timestamp(year=t1.year, month=t1.month, day=27), include_self=True)
        w = [1.0, -1.5, 0.4, -2.0, 0.9][k % 5]
        out.append(Trade("A", str(m), info, ("close_on", cal.shift_trading_days(rel, 1)), w))
        out.append(Trade("C", str(m), info, ("hold_days", 20 if k % 2 else 5), -w))
    return out


_REAL_DAILY = DATA / "ohlcv_daily.csv"


@pytest.mark.skipif(not _REAL_DAILY.exists(), reason="real data/ohlcv_daily.csv not built on this machine")
def test_round5_real_daily_file_engine_equals_backtrader(record_bt_orders):
    """END-TO-END on the REAL daily bars (MGM/WYNN vs RRR/BYD, the primary-spec legs), >= 20 dev
    trades incl. shorts. With adj_close set equal to close (as the crosscheck_trades docstring
    tells callers to do) the engine and backtrader must agree < 1e-6 on every trade, and every
    backtrader execution must be one buy at open(d0) and one sell at close(d1) of the same leg.
    With the real adj_close the documented dividend-adjustment residual appears (non-zero, but
    small: a percent or so at most)."""
    real = pd.read_csv(_REAL_DAILY, parse_dates=["date"])
    real = real.loc[real["ticker"].isin(["MGM", "WYNN", "RRR", "BYD"])].reset_index(drop=True)
    same = real.copy()
    same["adj_close"] = same["close"]
    legs = LegSpec(["MGM", "WYNN"], ["RRR", "BYD"], "dollar")
    trades = _sleeve_like_trades("2019-01", "2020-01") + _sleeve_like_trades("2022-07", "2023-02")
    xc = btc.crosscheck_trades(trades, legs, same)
    per = xc["per_trade"].reset_index(drop=True)
    assert xc["n_trades"] >= 20 and (per["weight"] < 0).sum() >= 10
    assert xc["max_abs_diff"] < 1e-6, per.sort_values("abs_diff").tail()
    assert len(record_bt_orders) == 2 * xc["n_legs"] == 2 * 4 * xc["n_trades"]
    pairs = list(zip(record_bt_orders[0::2], record_bt_orders[1::2]))
    k = 0
    for _, row in per.iterrows():
        for _leg in range(4):
            b, s = pairs[k]
            k += 1
            assert b["isbuy"] and not s["isbuy"] and b["comm"] == 0 == s["comm"]
            assert b["date"] == row["d0"] and s["date"] == row["d1"]
            syms = [x for x in ["MGM", "WYNN", "RRR", "BYD"]
                    if _same_px(b["price"], px(same, x, row["d0"], "open"))
                    and _same_px(s["price"], px(same, x, row["d1"], "close"))]
            assert len(syms) == 1, (row["signal_month"], b, s)
    xr = btc.crosscheck_trades(trades, legs, real)
    assert 1e-6 < xr["max_abs_diff"] < 0.05


def test_round5_crosscheck_invariant_to_row_order_and_constant_adjustment(daily):
    """Shuffled input rows (both sides sort by date) and a CONSTANT adj_close factor (engine's
    adj ratios cancel it, backtrader never reads adj_close) must not change the agreement."""
    trades, legs = build_trades(), LEGSPECS[0]
    shuffled = daily.sample(frac=1.0, random_state=3).reset_index(drop=True)
    scaled = daily.copy()
    scaled["adj_close"] = scaled["close"] * 0.8
    base = btc.crosscheck_trades(trades, legs, daily)["per_trade"]
    for d in (shuffled, scaled):
        xc = btc.crosscheck_trades(trades, legs, d)
        assert xc["n_trades"] == len(base) >= 20 and xc["max_abs_diff"] < 1e-6
        assert np.allclose(xc["per_trade"]["engine_gross_ret"], base["engine_gross_ret"], rtol=0, atol=1e-14)


def test_round5_crosscheck_does_not_mutate_caller_frames(daily):
    """Copy-on-write check: crosscheck_trades (PriceStore + _split_by_symbol + _coerce_ohlc) must
    leave the caller's daily frame untouched -- values, dtypes, index, column order."""
    d = daily.copy()
    before = d.copy()
    btc.crosscheck_trades(build_trades()[:4], LEGSPECS[1], d)
    pd.testing.assert_frame_equal(d, before)


def test_round5_negative_beta_hedge_sign_agrees(daily):
    """A NEGATIVE beta puts the hedge on the SAME side as the basket (-weight * beta * N). The
    engine and backtrader's per-leg combination must agree on that sign, longs and shorts."""
    d = daily.copy()
    aaa = d.loc[d["ticker"] == "AAA"].set_index("date")
    spy = d["ticker"] == "SPY"
    for c in ["open", "close", "adj_close"]:
        d.loc[spy, c] = (4000.0 / aaa[c]).values               # SPY moves inversely to AAA
    d.loc[spy, "high"] = d.loc[spy, ["open", "close"]].max(axis=1) * 1.01
    d.loc[spy, "low"] = d.loc[spy, ["open", "close"]].min(axis=1) * 0.99
    legs = LegSpec(["AAA", "BBB"], ["SPY"], "beta")
    xc = btc.crosscheck_trades(build_trades(), legs, d)
    eng = run_trades(build_trades(), legs, _store(d), CostModel.zero()).trades
    ok = eng.loc[eng["skipped_reason"] == ""]
    assert (ok["hedge_ratio"] < 0).all()
    assert xc["n_trades"] >= 20 and xc["max_abs_diff"] < 1e-6
    for _, r in ok.iterrows():
        spy_ret = px(d, "SPY", r["d1"], "close") / px(d, "SPY", r["d0"], "open") - 1
        side = 1.0 if r["weight"] >= 0 else -1.0
        assert r["hedge_ret"] == pytest.approx(-side * r["hedge_ratio"] * spy_ret, abs=1e-12)


def test_round5_universe_filter_dropping_the_anchor_symbol(daily, record_bt_orders):
    """If universe_filter drops the FIRST basket name, the anchor moves to the next one and the
    basket is re-split over the survivors; both sides must agree and backtrader must never trade
    the dropped name."""
    legs = LegSpec(["AAA", "BBB"], ["HHH", "GGG"], "dollar", universe_filter=lambda s, d: s != "AAA")
    xc = btc.crosscheck_trades(build_trades(), legs, daily)
    assert xc["n_trades"] >= 20 and xc["n_legs"] == 3 * xc["n_trades"] and xc["max_abs_diff"] < 1e-6
    aaa_opens = set(daily.loc[daily["ticker"] == "AAA", "open"])
    assert not any(o["price"] in aaa_opens for o in record_bt_orders if o["isbuy"])


# FIXED (round 5): PriceStore._daily_df raises ValueError on a duplicate (ticker, date) row. Before,
# a duplicate on a fill/mark day raised an opaque TypeError, and one inside the 252/60-session
# lookback silently changed beta/sigma/ADV (an extra row and a fake 0 return) with no error.
def test_round5_duplicate_daily_rows_rejected_not_silently_used(daily):
    t = Trade("X", "DUP", pd.Timestamp("2023-03-08 17:00", tz=TZ), ("hold_days", 3), 1.0)
    dup = daily.loc[(daily["ticker"] == "AAA") & (daily["date"] == pd.Timestamp("2023-02-22"))]
    d = pd.concat([daily, dup], ignore_index=True)           # exact copy of a row 10 sessions pre-entry
    legs = LegSpec(["AAA"], ["SPY"], "beta")
    clean = run_trades([t], legs, _store(daily), CostModel()).trades.iloc[0]
    try:
        dirty = run_trades([t], legs, _store(d), CostModel()).trades.iloc[0]
    except ValueError:
        return
    assert dirty["hedge_ratio"] == pytest.approx(clean["hedge_ratio"], rel=1e-12)
    assert dirty["cost_ret"] == pytest.approx(clean["cost_ret"], rel=1e-12)


# FIXED (round 5): engine._resolve_exit_date raises ValueError unless hold_days is a whole number
# of sessions (it used to int()-truncate 2.9 to 2 sessions silently).
def test_round5_non_integer_hold_days_is_rejected(daily):
    t = Trade("X", "m", pd.Timestamp("2023-03-08 17:00", tz=TZ), ("hold_days", 2.9), 1.0)
    try:
        row = run_trades([t], LegSpec(["AAA"], [], "none"), _store(daily), CostModel.zero()).trades.iloc[0]
    except ValueError:
        return
    assert row["skipped_reason"] != ""
