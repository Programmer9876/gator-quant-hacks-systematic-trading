"""
test_step4_execution.py -- D51 half-Kelly, turnover, D46 overlays RM1 / RM2 and the free-data price hook.

Everything runs on tiny synthetic inputs (a scripted fake engine for the overlays, no real data, no network).
The look-ahead canary for the Kelly fraction: change the daily returns AFTER day t and the fraction used on or
before day t must not move.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from src.config import TZ
from src.lib import metrics as M
from src.lib.engine import LegSpec, Trade
from src import step4_execution as X
from src import step4_metrics as S4


# ------------------------------------------------------------------------------------------ D51 half-Kelly
def _book(n=800, seed=1, every=21):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2016-01-04", periods=n)
    r = pd.Series(0.0, index=idx)
    r.iloc[::every] = rng.normal(0.01, 0.02, len(r.iloc[::every]))
    return r


def test_kelly_fraction_hand_value_after_warmup():
    r = _book()
    f = M.half_kelly_scale(r)
    t = 600                                         # well past the warm-up
    past = r.iloc[:t]                               # returns up to t-1
    expected = min(4.0, 0.5 * max(0.0, past.mean()) / past.var(ddof=1))
    assert f.iloc[t] == pytest.approx(expected, rel=1e-12)


def test_kelly_uses_base_sizing_during_the_warmup():
    r = _book()
    f = M.half_kelly_scale(r, warmup_months=12, warmup_trades=10)
    first_year = f[f.index < r.index[0] + pd.Timedelta(days=300)]
    # day 0..~10 trades: warm-up unless 10 trades closed or 12 months elapsed -> exactly 1.0
    assert (first_year.iloc[:100] == 1.0).all()


def test_kelly_is_capped_zero_for_losers_and_zero_for_flat_history():
    idx = pd.bdate_range("2016-01-04", periods=600)
    rng = np.random.default_rng(0)
    winner = pd.Series(rng.normal(0.01, 0.0005, 600), index=idx)       # huge Sharpe -> raw fraction >> 4
    loser = pd.Series(rng.normal(-0.001, 0.01, 600), index=idx)
    flat = pd.Series(0.0, index=idx)
    assert M.half_kelly_scale(winner).iloc[-1] == 4.0
    assert M.half_kelly_scale(loser).iloc[-1] == 0.0
    assert M.half_kelly_scale(flat).iloc[-1] == 0.0
    assert M.half_kelly_scale(winner, cap=2.5).max() == 2.5


@pytest.mark.parametrize("cut", [300, 450, 700])
def test_kelly_canary_returns_after_t_do_not_change_fractions_up_to_t(cut):
    r = _book()
    base = M.half_kelly_scale(r)
    pert = r.copy()
    rng = np.random.default_rng(9)
    pert.iloc[cut:] = rng.normal(-0.05, 0.5, len(pert) - cut)           # scramble everything from `cut` on
    got = M.half_kelly_scale(pert)
    # the fraction for day `cut` itself uses returns up to cut-1 only
    pd.testing.assert_series_equal(base.iloc[:cut + 1], got.iloc[:cut + 1])


def test_kelly_trade_count_warmup_ends_early_with_explicit_close_dates():
    r = _book(n=400)
    closes = list(r.index[[5, 10, 15, 20, 25, 30, 35, 40, 45, 50]])      # 10 trades closed by day 50
    f = M.half_kelly_scale(r, trade_close_dates=closes)
    f_no = M.half_kelly_scale(r, trade_close_dates=[])
    assert (f_no.iloc[:200] == 1.0).all()                                # no trades, <12 months: base sizing
    assert f.iloc[:51].eq(1.0).all()                                     # closes strictly before day t: 10th close is day 50
    assert (f.iloc[51:60] != 1.0).all()                                  # warm-up over: the Kelly fraction takes over


def test_half_kelly_returns_columns_and_product():
    r = _book()
    out = M.half_kelly_returns(r)
    assert list(out.columns) == ["base_ret", "kelly_fraction", "kelly_ret"]
    np.testing.assert_allclose(out["kelly_ret"], out["base_ret"] * out["kelly_fraction"])


def test_implied_kelly_fraction_identity_half_kelly_iff_target_is_half_sharpe():
    assert M.implied_kelly_fraction(0.10, 1.0) == pytest.approx(0.10)
    assert M.implied_kelly_fraction(0.5, 1.0) == pytest.approx(0.5)      # target = Sharpe/2 -> half Kelly
    assert np.isnan(M.implied_kelly_fraction(0.10, 0.0))
    assert np.isnan(M.implied_kelly_fraction(0.10, -0.3))


def test_implied_kelly_series_is_past_only():
    r = _book()
    s = M.implied_kelly_series(r)
    cut = 500
    pert = r.copy()
    pert.iloc[cut:] = 0.123
    pd.testing.assert_series_equal(s.iloc[:cut + 1], M.implied_kelly_series(pert).iloc[:cut + 1])


def test_sizing_comparison_rows_and_columns():
    r = _book(n=900)
    out = S4.sizing_comparison({"combined": r, "A": r * 0.5})
    assert set(out["sizing"]) == {"base", "vol_target", "half_kelly"}
    assert set(out["book"]) == {"combined", "A"}
    assert {"sharpe", "avg_scale", "max_scale", "implied_kelly_fraction"} <= set(out.columns)
    comb = out[(out["book"] == "combined") & (out["sizing"] == "base")].iloc[0]
    sharpe = M.summarize(r)["sharpe"]
    assert comb["implied_kelly_fraction"] == pytest.approx(0.10 / sharpe)
    assert out[out["sizing"] == "half_kelly"]["max_scale"].max() <= 4.0


# ------------------------------------------------------------------------------------------ turnover
def _trades_df(rows):
    return pd.DataFrame(rows, columns=["d0", "d1", "weight", "hedge_ratio", "skipped_reason"])


def test_turnover_formula_by_hand():
    tr = _trades_df([
        (pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-10"), 1.0, 1.0, ""),
        (pd.Timestamp("2020-07-01"), pd.Timestamp("2021-01-02"), -2.0, 0.5, ""),
        (pd.Timestamp("2020-03-01"), pd.Timestamp("2020-03-05"), 1.0, 1.0, "leg_fill_mismatch"),   # not traded
    ])
    out = M.turnover(tr, base_notional=1_000_000.0)
    traded = 2 * 1.0 * 1e6 * 2.0 + 2 * 2.0 * 1e6 * 1.5       # 4e6 + 6e6
    years = (pd.Timestamp("2021-01-02") - pd.Timestamp("2020-01-02")).days / 365.25
    assert out["n_trades"] == 2
    assert out["turnover"] == pytest.approx(traded / years / 1e6)
    assert out["one_sided"] == pytest.approx(out["turnover"] / 2)


def test_turnover_scale_series_is_looked_up_at_entry_day_and_empty_is_nan():
    tr = _trades_df([(pd.Timestamp("2020-01-02"), pd.Timestamp("2020-02-03"), 1.0, 0.0, "")])
    base = M.turnover(tr, years=1.0)["turnover"]
    scale = pd.Series([3.0], index=[pd.Timestamp("2019-12-31")])
    assert M.turnover(tr, years=1.0, scale=scale)["turnover"] == pytest.approx(3.0 * base)
    assert np.isnan(M.turnover(pd.DataFrame(columns=tr.columns))["turnover"])


# ------------------------------------------------------------------------------------------ overlays (fake engine)
@dataclass
class _Res:
    trades: pd.DataFrame
    daily: pd.DataFrame


def _fake_engine(script):
    """script[(signal_month)] = list of daily net returns per UNIT weight (starting at the entry day).
    The fake 'engine' returns daily net_ret = weight * script, on NYSE-ish business days from the entry day."""
    def run(trades, legs, store, costs, base_notional=1e6, sample="dev"):
        rows, daily = [], {}
        for t in trades:
            start = X._entry_day(t)
            vals = script[t.signal_month]
            days = pd.bdate_range(start, periods=len(vals))
            for d, v in zip(days, vals):
                daily[d] = daily.get(d, 0.0) + t.weight * v
            rows.append({"sleeve": t.sleeve, "signal_month": t.signal_month, "d0": days[0], "d1": days[-1],
                         "weight": t.weight, "hedge_ratio": 1.0, "skipped_reason": "", "net_ret": t.weight * sum(vals)})
        return _Res(pd.DataFrame(rows), pd.DataFrame({"net_ret": pd.Series(daily).sort_index()}) if daily
                    else pd.DataFrame(columns=["net_ret"]))
    return run


def _trade(month, info, w=1.0, sleeve="A"):
    return Trade(sleeve=sleeve, signal_month=month, info_ts=pd.Timestamp(info, tz=TZ), exit_rule=("close_on", pd.Timestamp("2030-01-02")),
                 weight=w, meta={})


LEGS = LegSpec(long_basket=["MGM", "WYNN"], hedge=["RRR", "BYD"], hedge_mode="dollar")


def test_rm1_halves_new_positions_only_while_more_than_15pct_under_peak():
    # trade 1 loses ~19% over its first 2 days (drawdown > 15%); trade 3 enters on trade 1's entry day (no drawdown yet)
    script = {"2020-01": [-0.10, -0.10, 0.0, 0.0, 0.0], "2020-02": [0.01] * 5, "2020-03": [0.0] * 5}
    t1 = _trade("2020-01", "2020-01-02 09:30")
    t2 = _trade("2020-02", "2020-01-09 09:30")        # enters while equity is ~19% under the peak -> 50%
    t3 = _trade("2020-03", "2020-01-02 09:30")        # enters the same day as t1 -> drawdown 0 -> full size
    out = X.run_book_with_overlays({"A": [t1, t2, t3]}, LEGS, None, None, rm1=True, run_trades_fn=_fake_engine(script))
    dec = out["decisions"].set_index("signal_month")
    assert dec.loc["2020-01", "rm1_multiplier"] == 1.0
    assert dec.loc["2020-03", "rm1_multiplier"] == 1.0
    assert dec.loc["2020-02", "rm1_multiplier"] == 0.5
    assert dec.loc["2020-02", "book_drawdown"] < -0.15
    w = out["results"]["A"].trades.set_index("signal_month")["weight"]
    assert w["2020-02"] == pytest.approx(0.5) and w["2020-01"] == pytest.approx(1.0)


def test_rm1_threshold_is_strict_and_off_means_untouched():
    script = {"2020-01": [-0.10, 0.0], "2020-02": [0.01, 0.01]}
    t1, t2 = _trade("2020-01", "2020-01-02 09:30"), _trade("2020-02", "2020-01-08 09:30")
    off = X.run_book_with_overlays({"A": [t1, t2]}, LEGS, None, None, rm1=False, run_trades_fn=_fake_engine(script))
    assert (off["decisions"]["rm1_multiplier"] == 1.0).all()
    on10 = X.run_book_with_overlays({"A": [t1, t2]}, LEGS, None, None, rm1=True, rm1_drawdown=0.05,
                                    run_trades_fn=_fake_engine(script))
    assert on10["decisions"].set_index("signal_month").loc["2020-02", "rm1_multiplier"] == 0.5
    on15 = X.run_book_with_overlays({"A": [t1, t2]}, LEGS, None, None, rm1=True, rm1_drawdown=0.15,
                                    run_trades_fn=_fake_engine(script))
    assert on15["decisions"].set_index("signal_month").loc["2020-02", "rm1_multiplier"] == 1.0   # only 10% down


def test_rm1_is_past_only_changing_later_returns_does_not_change_earlier_multipliers():
    base = {"2020-01": [-0.10, -0.10, 0.0], "2020-02": [0.01] * 3, "2020-03": [0.5] * 3}
    t1, t2 = _trade("2020-01", "2020-01-02 09:30"), _trade("2020-02", "2020-01-09 09:30")
    t3 = _trade("2020-03", "2020-02-03 09:30")
    a = X.run_book_with_overlays({"A": [t1, t2, t3]}, LEGS, None, None, rm1=True, run_trades_fn=_fake_engine(base))
    pert = {**base, "2020-03": [-0.9] * 3}                       # only the LAST trade's own returns change
    b = X.run_book_with_overlays({"A": [t1, t2, t3]}, LEGS, None, None, rm1=True, run_trades_fn=_fake_engine(pert))
    cols = ["signal_month", "rm1_multiplier", "book_drawdown"]
    pd.testing.assert_frame_equal(a["decisions"][cols].iloc[:2], b["decisions"][cols].iloc[:2])


def test_rm2_blocks_entry_two_days_before_to_one_day_after_and_only_once_scheduled():
    earn = pd.DataFrame({"ticker": ["MGM", "BYD"], "earnings_date": pd.to_datetime(["2020-02-06", "2020-02-20"]),
                         "announced_date": pd.to_datetime(["2020-01-10", "2020-02-21"])})
    info = pd.Timestamp("2020-02-03 09:30", tz=TZ)
    syms = ["MGM", "WYNN", "RRR", "BYD"]
    # earnings Thu 2020-02-06 -> blackout Tue 02-04 .. Fri 02-07
    assert X.rm2_blocked(pd.Timestamp("2020-02-04"), info, syms, earn)["ticker"] == "MGM"
    assert X.rm2_blocked(pd.Timestamp("2020-02-07"), info, syms, earn) is not None
    assert X.rm2_blocked(pd.Timestamp("2020-02-03"), info, syms, earn) is None       # 3 days before: allowed
    assert X.rm2_blocked(pd.Timestamp("2020-02-10"), info, syms, earn) is None       # 2 days after: allowed
    # BYD's date was announced AFTER the trade was decided -> not usable
    assert X.rm2_blocked(pd.Timestamp("2020-02-19"), pd.Timestamp("2020-02-18 09:30", tz=TZ), syms, earn) is None
    # a name the trade does not hold never blocks
    assert X.rm2_blocked(pd.Timestamp("2020-02-05"), info, ["WYNN"], earn) is None


def test_rm2_vetoed_trade_never_reaches_the_engine_and_missing_calendar_raises(tmp_path):
    earn = pd.DataFrame({"ticker": ["MGM"], "earnings_date": pd.to_datetime(["2020-02-06"]),
                         "announced_date": pd.to_datetime(["2020-01-10"])})
    script = {"2020-01": [0.01, 0.01]}
    t = _trade("2020-01", "2020-02-04 09:30")
    out = X.run_book_with_overlays({"A": [t]}, LEGS, None, None, rm2=True, earnings=earn, run_trades_fn=_fake_engine(script))
    assert out["decisions"].iloc[0]["rm2_veto"].startswith("MGM@2020-02-06")
    assert len(out["results"]["A"].trades) == 0
    with pytest.raises(FileNotFoundError):
        X.load_earnings(tmp_path / "nope.csv")


def test_make_price_source_free_mode_uses_daily_open_fallback_never_before_info_time():
    days = pd.bdate_range("2024-03-01", periods=4)
    rows = []
    for i, d in enumerate(days):
        for sym in ("MGM", "RRR"):
            rows.append({"date": d, "ticker": sym, "open": 10.0 + i, "high": 12, "low": 9, "close": 11.0 + i,
                         "adj_close_yahoo": 11.0 + i, "volume": 1e6, "dividend": 0.0, "split_ratio": 1.0})
    frame = pd.DataFrame(rows)
    store = X.make_price_source("free", frame=frame)
    px, ts, src = store.entry_price("MGM", pd.Timestamp("2024-03-04 09:30", tz=TZ))
    assert src == "daily_open" and px == 11.0 and ts.date() == pd.Timestamp("2024-03-04").date()
    # information at 10:00 is AFTER the open: the fill must roll to the next session's open, never the elapsed one
    px2, ts2, _ = store.entry_price("MGM", pd.Timestamp("2024-03-04 10:00", tz=TZ))
    assert ts2.date() == pd.Timestamp("2024-03-05").date() and px2 == 12.0
    with pytest.raises(ValueError):
        X.make_price_source("nonsense")
    with pytest.raises(ValueError):
        X.make_price_source("free")
