"""
Tests for src/step8_holdout.py (sizing grid D53 / D54 / D55 / D56 and the holdout run guards).
No network, no real prices: a small synthetic price store stands in for the free Yahoo data.

Run:  python -m pytest tests/test_step8_holdout.py -q
"""
import src  # noqa: F401  (memory guard - project rule)

import json

import numpy as np
import pandas as pd
import pytest

from src.lib import calendar as cal
from src.lib import engine as eng
from src.lib.costs import CostModel
from src.lib.prices import PriceStore
import src.step8_holdout as h

TZ = "America/New_York"
LEGS = eng.LegSpec(long_basket=["MGM", "WYNN"], hedge=["RRR", "BYD"], hedge_mode="dollar")
COSTS = CostModel(fee_bps=1.0, half_spread_bps={"MGM": 1.3, "WYNN": 1.6}, default_half_spread_bps=3.0)


# ------------------------------------------------------------------ synthetic prices
def make_prices(start="2021-01-04", end="2023-06-30", volume=None, seed=1, future_shock_after=None):
    """Four stocks on real NYSE sessions. volume = shares per day per symbol. future_shock_after = date: every return
    after it is replaced by a different random draw (to prove that sizes do not look at the future)."""
    volume = volume or {"MGM": 5_000_000, "WYNN": 2_000_000, "RRR": 1_000_000, "BYD": 1_500_000}
    days = cal.trading_days(start, end)
    rng = np.random.default_rng(seed)
    rng2 = np.random.default_rng(seed + 100)
    frames = []
    for i, sym in enumerate(["MGM", "WYNN", "RRR", "BYD"]):
        ret = rng.normal(0.0003, 0.01 + 0.004 * i, len(days))
        if future_shock_after is not None:
            later = days > pd.Timestamp(future_shock_after)
            ret[later] = rng2.normal(0.0, 0.05, later.sum())
        close = 30.0 * np.cumprod(1 + ret)
        open_ = np.r_[30.0, close[:-1]] * (1 + rng.normal(0, 0.002, len(days)))
        vol = np.full(len(days), float(volume[sym]))
        frames.append(pd.DataFrame({"date": days, "ticker": sym, "open": open_, "high": close * 1.01, "low": close * 0.99,
                                    "close": close, "adj_close": close, "volume": vol, "dollar_volume": close * vol}))
    return PriceStore(daily=pd.concat(frames, ignore_index=True), minute={})


def trade(info="2022-04-20 17:00", exit_rule=("close_on", "2022-04-29"), weight=1.5, month="2022-03"):
    return eng.Trade(sleeve="A", signal_month=month, info_ts=pd.Timestamp(info, tz=TZ),
                     exit_rule=(exit_rule[0], pd.Timestamp(exit_rule[1]) if exit_rule[0] != "hold_days" else exit_rule[1]),
                     weight=weight, meta={})


# ------------------------------------------------------------------ D53: caps, spill-over, dollar-neutral
def test_split_without_cap_is_proportional():
    amt, placed = h.split_with_caps(1000.0, [0.5, 0.5], [np.inf, np.inf])
    assert list(amt) == [500.0, 500.0] and placed == 1000.0


def test_split_spills_the_excess_to_the_other_stock():
    amt, placed = h.split_with_caps(1000.0, [0.5, 0.5], [100.0, 5000.0])
    assert amt[0] == 100.0 and amt[1] == pytest.approx(900.0) and placed == pytest.approx(1000.0)


def test_split_shrinks_only_when_both_are_capped():
    amt, placed = h.split_with_caps(1000.0, [0.5, 0.5], [100.0, 300.0])
    assert list(amt) == [100.0, 300.0] and placed == 400.0


def test_split_respects_weights_when_nothing_binds():
    amt, _ = h.split_with_caps(900.0, [2 / 3, 1 / 3], [np.inf, np.inf])
    assert amt[0] == pytest.approx(600.0) and amt[1] == pytest.approx(300.0)


def test_plain_sizing_ignores_caps():
    amounts, lt, st = h.plan_amounts(400_000.0, ["MGM", "WYNN"], ["RRR", "BYD"], "plain", adv30={"RRR": 1.0, "BYD": 1.0})
    assert all(v == 200_000.0 for v in amounts.values()) and lt == st == 400_000.0


def test_d53_cap_spills_to_the_other_hedge_stock_and_stays_dollar_neutral():
    adv = {"MGM": 1e8, "WYNN": 1e8, "RRR": 1e6, "BYD": 5e6}            # caps: RRR 100k, BYD 500k
    amounts, lt, st = h.plan_amounts(400_000.0, ["MGM", "WYNN"], ["RRR", "BYD"], "D53", adv30=adv)
    assert amounts["RRR"] == pytest.approx(100_000.0) and amounts["BYD"] == pytest.approx(300_000.0)
    assert amounts["MGM"] + amounts["WYNN"] == pytest.approx(amounts["RRR"] + amounts["BYD"]) == pytest.approx(400_000.0)
    assert lt == st == pytest.approx(400_000.0)


def test_d53_side_shrinks_only_when_both_stocks_are_capped_and_the_other_side_follows():
    adv = {"MGM": 1e8, "WYNN": 1e8, "RRR": 1e6, "BYD": 5e6}            # short side can hold at most 100k + 500k = 600k
    amounts, lt, st = h.plan_amounts(1_000_000.0, ["MGM", "WYNN"], ["RRR", "BYD"], "D53", adv30=adv)
    assert lt == st == pytest.approx(600_000.0)
    assert amounts["RRR"] == pytest.approx(100_000.0) and amounts["BYD"] == pytest.approx(500_000.0)
    assert amounts["MGM"] + amounts["WYNN"] == pytest.approx(600_000.0)  # long side shrank to stay neutral
    for s in amounts:
        assert amounts[s] <= h.CAP_SHARE * adv[s] + 1e-6


def test_d53_when_the_long_side_is_the_capped_one():
    adv = {"MGM": 2e6, "WYNN": 2e6, "RRR": 1e9, "BYD": 1e9}            # long caps 200k + 200k = 400k
    amounts, lt, st = h.plan_amounts(1_000_000.0, ["MGM", "WYNN"], ["RRR", "BYD"], "D53", adv30=adv)
    assert lt == st == pytest.approx(400_000.0)
    assert amounts["RRR"] + amounts["BYD"] == pytest.approx(400_000.0)


def test_d54_weights_are_inverse_volatility_and_sides_stay_equal():
    vol = {"MGM": 0.02, "WYNN": 0.02, "RRR": 0.04, "BYD": 0.02}        # RRR twice as volatile as BYD
    amounts, lt, st = h.plan_amounts(900_000.0, ["MGM", "WYNN"], ["RRR", "BYD"], "D54+D53", vol60=vol,
                                     adv30={s: 1e9 for s in vol})
    assert amounts["BYD"] == pytest.approx(600_000.0) and amounts["RRR"] == pytest.approx(300_000.0)
    assert amounts["MGM"] == amounts["WYNN"] == pytest.approx(450_000.0)
    assert lt == st == pytest.approx(900_000.0)


# ------------------------------------------------------------------ D54: volatility multiplier uses only the past
def test_vol_multiplier_clips_and_uses_prior_median():
    idx = cal.trading_days("2021-01-04", "2022-12-30")
    vol = pd.Series(0.02, index=idx)
    d0 = idx[400]
    low = vol.copy(); low.loc[idx[399]] = 0.005                        # current vol far below typical -> clip at 2.0
    high = vol.copy(); high.loc[idx[399]] = 0.2                        # current vol far above typical -> clip at 0.5
    mid = vol.copy(); mid.loc[idx[399]] = 0.016                        # 0.02 / 0.016 = 1.25
    assert h.vol_multiplier(low, d0) == 2.0
    assert h.vol_multiplier(high, d0) == 0.5
    assert h.vol_multiplier(mid, d0) == pytest.approx(1.25, rel=1e-3)


def test_vol_multiplier_ignores_the_entry_day_and_everything_after():
    idx = cal.trading_days("2021-01-04", "2022-12-30")
    rng = np.random.default_rng(3)
    vol = pd.Series(rng.uniform(0.01, 0.03, len(idx)), index=idx)
    d0 = idx[400]
    base = h.vol_multiplier(vol, d0)
    changed = vol.copy()
    changed.loc[idx[400:]] = 99.0                                      # d0 itself and the future
    assert h.vol_multiplier(changed, d0) == base
    earlier = vol.copy()
    earlier.loc[idx[399]] = vol.loc[idx[399]] * 3                      # the session BEFORE d0 does matter
    assert h.vol_multiplier(earlier, d0) != base


def test_vol_multiplier_is_one_without_enough_history():
    idx = cal.trading_days("2021-01-04", "2021-03-31")
    assert h.vol_multiplier(pd.Series(0.02, index=idx), idx[-1]) == 1.0


def test_trade_sizes_do_not_change_when_only_the_future_changes():
    t = trade(info="2022-04-20 17:00", exit_rule=("close_on", "2022-04-29"), weight=1.5)
    a = make_prices()
    b = make_prices(future_shock_after="2022-04-20")                   # same history up to the information time
    ra, la = h.run_cell([t], LEGS, a, COSTS, 1e6, "D54+D53", "open", "dev")
    rb, lb = h.run_cell([t], LEGS, b, COSTS, 1e6, "D54+D53", "open", "dev")
    assert ra.trades.loc[0, "multiplier"] == rb.trades.loc[0, "multiplier"]
    assert list(la["notional"]) == list(lb["notional"])
    assert ra.trades.loc[0, "gross_ret"] != rb.trades.loc[0, "gross_ret"]   # ... but the P&L of course differs


# ------------------------------------------------------------------ D55: close entry never before the information time
@pytest.mark.parametrize("info, expected", [
    ("2022-04-20 17:00", "2022-04-21"),      # after the close -> next session
    ("2022-04-20 09:30", "2022-04-20"),      # morning -> same session close
    ("2022-04-20 16:00", "2022-04-20"),      # exactly at the close -> that close ("at or after")
    ("2022-04-20 16:00:01", "2022-04-21"),   # one second late -> next close
    ("2022-04-23 10:00", "2022-04-25"),      # Saturday -> Monday
    ("2022-04-18 06:00", "2022-04-18"),      # pre-market -> that day's close
    ("2022-11-25 12:59", "2022-11-25"),      # half day (close 13:00)
    ("2022-11-25 13:01", "2022-11-28"),
])
def test_close_entry_session_examples(info, expected):
    assert close_session(info) == pd.Timestamp(expected)


def close_session(info):
    ts = pd.Timestamp(info)
    return h.close_entry_session(ts if ts.tzinfo is not None else ts.tz_localize(TZ))


def test_close_entry_is_never_before_the_information_time_and_is_the_first_such_close():
    for ts in pd.date_range("2022-11-18 00:00", "2022-12-06 00:00", freq="97min", tz=TZ):
        d = close_session(ts)
        assert cal.session_open_close(d)[1] >= ts                      # the fill (close) is not before the information
        prev = cal.prev_trading_day(d)
        assert cal.session_open_close(prev)[1] < ts                    # and no earlier session close qualified


def test_close_entry_run_fills_at_the_close_and_not_before_info():
    t = trade(info="2022-04-20 17:00", exit_rule=("close_on", "2022-04-29"))
    px = make_prices()
    res, legs = h.run_cell([t], LEGS, px, COSTS, 1e6, "plain", "close", "dev")
    row = res.trades.iloc[0]
    assert row["fill_source"] == "daily_close" and row["d0"] == pd.Timestamp("2022-04-21")
    assert pd.Timestamp(row["entry_ts"]) >= pd.Timestamp(t.info_ts)
    assert res.daily.loc["2022-04-21", "gross_pnl"] == pytest.approx(0.0)   # bought at the close: nothing earned that day
    open_res, _ = h.run_cell([t], LEGS, px, COSTS, 1e6, "plain", "open", "dev")
    assert open_res.trades.iloc[0]["fill_source"] == "daily_open"


# ------------------------------------------------------------------ plain / open == the existing engine
@pytest.mark.parametrize("weight", [1.5, -0.8])
def test_plain_open_cell_equals_the_engine(weight):
    trades = [trade(weight=weight), trade(info="2022-05-19 17:00", exit_rule=("close_on", "2022-05-27"), weight=-weight, month="2022-04"),
              eng.Trade(sleeve="C", signal_month="2022-05", info_ts=pd.Timestamp("2022-06-21 17:00", tz=TZ), exit_rule=("hold_days", 10),
                        weight=1.0, meta={})]
    px = make_prices()
    mine, legs = h.run_cell(trades, LEGS, px, COSTS, 1e6, "plain", "open", "dev")
    ref = eng.run_trades(trades, LEGS, px, COSTS, base_notional=1e6, sample="dev")
    pd.testing.assert_series_equal(mine.daily["net_ret"], ref.daily["net_ret"], check_exact=False, rtol=1e-12, atol=1e-15)
    for col in ("gross_ret", "cost_ret", "net_ret"):
        np.testing.assert_allclose(mine.trades[col].to_numpy(float), ref.trades[col].to_numpy(float), rtol=1e-12, atol=1e-15)
    # the legs table: 4 legs per trade, long side equals short side
    assert len(legs) == 12
    for _, g in legs.groupby("trade"):
        assert g.loc[g.side == "long", "notional"].sum() == pytest.approx(g.loc[g.side == "short", "notional"].sum())


def test_d53_binds_in_a_full_run_and_is_dollar_neutral():
    thin = {"MGM": 5_000_000, "WYNN": 2_000_000, "RRR": 20_000, "BYD": 60_000}   # RRR ~ $0.6M/day, BYD ~ $1.8M/day
    px = make_prices(volume=thin)
    t = trade(weight=2.0)
    res, legs = h.run_cell([t], LEGS, px, COSTS, 1e6, "D53", "open", "dev")
    d0 = res.trades.loc[0, "d0"]
    for _, r in legs.iterrows():
        adv30 = px.sigma_adv(r["symbol"], d0, lookback=30)[1]
        assert r["notional"] <= h.CAP_SHARE * adv30 + 1e-6
    assert legs.loc[legs.side == "long", "notional"].sum() == pytest.approx(legs.loc[legs.side == "short", "notional"].sum())
    assert bool(res.trades.loc[0, "capped"]) and res.trades.loc[0, "side_total"] < 2.0 * 1e6


def test_smaller_base_costs_less_per_dollar():
    px = make_prices()
    t = trade(weight=1.5)
    big, _ = h.run_cell([t], LEGS, px, COSTS, 1e6, "plain", "open", "dev")
    small, _ = h.run_cell([t], LEGS, px, COSTS, 2.5e5, "plain", "open", "dev")
    assert small.trades.loc[0, "gross_ret"] == pytest.approx(big.trades.loc[0, "gross_ret"])   # same P&L per dollar
    assert small.trades.loc[0, "cost_ret"] > big.trades.loc[0, "cost_ret"]                      # impact is smaller (cost_ret < 0)


# ------------------------------------------------------------------ the holdout guard and the sample split
def test_holdout_is_locked_without_the_switch(monkeypatch):
    monkeypatch.delenv("RUN_HOLDOUT", raising=False)
    with pytest.raises(PermissionError):
        h.run_cell([], LEGS, make_prices(), COSTS, 1e6, "plain", "open", "holdout")


def test_holdout_keeps_only_trades_not_fully_inside_dev(monkeypatch):
    monkeypatch.setenv("RUN_HOLDOUT", "1")
    px = make_prices(start="2024-01-02", end="2026-12-31")
    dev_t = trade(info="2024-06-20 17:00", exit_rule=("close_on", "2024-06-28"))
    straddle = trade(info="2024-12-20 17:00", exit_rule=("close_on", "2025-01-10"), month="2024-11")
    hold_t = trade(info="2025-03-20 17:00", exit_rule=("close_on", "2025-03-28"), month="2025-02")
    late = trade(info="2026-09-21 17:00", exit_rule=("close_on", "2026-10-06"), month="2026-08")
    res, _ = h.run_cell([dev_t, straddle, hold_t, late], LEGS, px, COSTS, 1e6, "plain", "open", "holdout")
    months = list(res.trades["signal_month"])
    assert "2022-03" not in months                                         # the dev trade leaves no trace
    done = res.trades[res.trades["skipped_reason"] == ""]
    assert sorted(done["signal_month"]) == ["2024-11", "2025-02"]          # D20: the straddler belongs to the holdout
    assert res.trades.loc[res.trades["signal_month"] == "2026-08", "skipped_reason"].iloc[0] == "beyond_holdout_end"
    # the dev run drops the straddler and the holdout trades
    res_dev, _ = h.run_cell([dev_t, straddle, hold_t], LEGS, px, COSTS, 1e6, "plain", "open", "dev")
    assert list(res_dev.trades[res_dev.trades["skipped_reason"] == ""]["signal_month"]) == ["2022-03"] or \
        list(res_dev.trades[res_dev.trades["skipped_reason"] == ""]["signal_month"]) == ["2024-06"]
    assert "straddles_holdout" in set(res_dev.trades["skipped_reason"])


def test_split_by_window_uses_the_d20_rule():
    class T:
        def __init__(self, e, x):
            self.meta = {"entry_session": pd.Timestamp(e), "exit_session": pd.Timestamp(x)}
    inside, straddle, after = T("2024-12-02", "2024-12-20"), T("2024-12-20", "2025-01-08"), T("2025-02-03", "2025-02-12")
    hold, dev = h.split_by_window([inside, straddle, after])
    assert dev == [inside] and hold == [straddle, after]


def test_extended_sample_moves_the_wall_and_puts_it_back():
    from src.lib import sleeves as sl
    old = (sl.DEV_END_MONTH, sl.DEV_END_TS)
    with h.extended_sample("2026-09-30"):
        assert sl.DEV_END_MONTH == "2026-09" and sl.DEV_END_TS == pd.Timestamp("2026-09-30")
    assert (sl.DEV_END_MONTH, sl.DEV_END_TS) == old


# ------------------------------------------------------------------ combined book and the freeze
def test_combined_book_warm_up_gives_a_vol_target_scale_from_the_first_holdout_day():
    dev_idx = cal.trading_days("2024-06-03", "2024-12-31")
    hold_idx = cal.trading_days("2025-01-02", "2025-03-31")
    rng = np.random.default_rng(5)
    warm = {k: pd.Series(rng.normal(0, 0.01, len(dev_idx)), index=dev_idx) for k in h.PRIMARY}
    mine = {k: pd.Series(rng.normal(0, 0.01, len(hold_idx)), index=hold_idx) for k in h.PRIMARY}
    cold = h.combine_book(mine)
    warm_book = h.combine_book(mine, warm=warm)
    assert cold["scale"].isna().sum() == h.VOL_LOOKBACK and warm_book["scale"].isna().sum() == 0
    pd.testing.assert_series_equal(cold["eq"], warm_book["eq"])        # the equal average itself does not use the warm-up
    # the scale at the first holdout day only uses returns before it (lagged one day)
    assert warm_book["scale"].iloc[0] == pytest.approx(
        h.VOL_TARGET / (pd.DataFrame(warm).mean(axis=1).iloc[-h.VOL_LOOKBACK:].std(ddof=1) * np.sqrt(252)), rel=1e-9)


def test_frozen_spec_detects_a_changed_source_file(tmp_path, monkeypatch):
    monkeypatch.setattr(h, "FROZEN_SPEC", tmp_path / "frozen_spec.json")
    spec = h.write_frozen_spec()
    assert "src/step8_holdout.py" in spec["code_sha256"] and "src/lib/engine.py" in spec["code_sha256"]
    assert len(spec["grid"]["cells"]) == 12 and spec["model"]["selections"]
    assert h.check_frozen_code() == []
    tampered = json.loads((tmp_path / "frozen_spec.json").read_text(encoding="utf-8"))
    tampered["code_sha256"]["src/lib/engine.py"] = "0" * 64
    (tmp_path / "frozen_spec.json").write_text(json.dumps(tampered), encoding="utf-8")
    assert h.check_frozen_code() == ["src/lib/engine.py"]


def test_grid_has_twelve_cells_and_the_two_named_cells():
    assert len(h.all_cells()) == 12
    assert h.PRIMARY_CELL in h.all_cells() and h.REALISTIC_CELL in h.all_cells()


# ------------------------------------------------------------------ order-book walk (real 2025 book file, skipped if absent)
def test_book_walk_on_a_real_day():
    from src.config import RAW_DB
    if not (RAW_DB / "book_holdout" / "2025-01-02_XNAS_am.parquet").exists():
        pytest.skip("holdout book not on this machine")
    small, mid, note = h.book_walk("2025-01-02", True, "MGM", 20_000.0, "buy")
    big, _, note_big = h.book_walk("2025-01-02", True, "MGM", 200_000.0, "buy")
    assert note == "ok" and np.isfinite(mid) and small >= 0
    assert (not np.isfinite(big)) or big >= small - 1e-9                # a bigger order never costs less
    end, end_mid, end_note = h.book_walk("2025-01-02", False, "MGM", 20_000.0, "sell")
    assert end_note == "ok" and np.isfinite(end_mid)
    assert h.book_walk("2024-01-02", True, "MGM", 20_000.0, "buy")[2] == "no_book"


# ------------------------------------------------------------------ report helpers
def test_orderbook_summary_weights_by_dollars_and_counts_unfillable():
    ob = pd.DataFrame({"cell": "c", "event": "entry", "symbol": ["RRR", "RRR", "RRR"], "notional": [100.0, 300.0, 50.0],
                       "book_bps": [10.0, 20.0, np.nan], "model_bps": [4.0, 4.0, 4.0],
                       "book_usd": [0.1, 0.6, np.nan], "model_usd": [0.04, 0.12, 0.02]})
    s = h.orderbook_summary(ob)
    r = s[s["symbol"] == "RRR"].iloc[0]
    assert r["book_bps_wavg"] == pytest.approx((10 * 100 + 20 * 300) / 400) and r["n_unfillable"] == 1
    assert r["share_unfillable"] == pytest.approx(1 / 3) and r["book_usd_total"] == pytest.approx(0.7)
    assert (s["symbol"] == "ALL").sum() == 1


def test_side_by_side_puts_insample_and_holdout_in_one_row():
    base = {"sleeve": "A", "base_usd": 1e6, "sizing": "plain", "entry": "open", "n_trades": 5, "sharpe": 0.5, "sharpe_se_approx": 1.0,
            "max_drawdown": -0.1, "ann_return": 0.02, "hit_rate": 0.5, "mean_trade_gross": 0.01, "mean_trade_net": 0.0,
            "turnover": 10.0, "avg_usd_per_stock": 4e5, "byd_share_hedge_side": 0.5}
    a, b = pd.DataFrame([base]), pd.DataFrame([{**base, "sharpe": -0.2, "n_trades": 3}])
    out = h.side_by_side(a, b)
    assert len(out) == 1 and out.loc[0, "sharpe_insample"] == 0.5 and out.loc[0, "sharpe_holdout"] == -0.2 and out.loc[0, "n_trades_holdout"] == 3
