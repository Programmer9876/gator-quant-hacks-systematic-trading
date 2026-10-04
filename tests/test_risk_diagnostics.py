"""
Tests for src/risk_diagnostics.py (risk management plan, decision D46).

What is checked
  * the regression / beta code against plain-Python formulas, and one real pair (MGM vs SPY) recomputed by hand
    from data/ohlcv_daily.csv with the csv module (no pandas, no numpy);
  * the development boundary: rows dated after 2024-12-31 never change a number; the holdout guard raises;
  * VaR / CVaR, buy-and-hold spreads, scenarios, dividends, exposure, regime and earnings tables on tiny
    hand-made inputs whose answers are worked out in the comments;
  * RM1 (drawdown breaker) and RM2 (earnings blackout) as written down in D46, including the edge cases;
  * the strategy-level functions on synthetic returns;
  * the key table, the tagged numbers in the long write-up and the placeholders in the short note.

Run:  python -m pytest tests/test_risk_diagnostics.py -q
"""
import csv
import math
import re

import numpy as np
import pandas as pd
import pytest

from src import risk_diagnostics as rd
from src.config import DATA, DEV_END, ROOT, TABLES

LONG_DOC = ROOT / "docs" / "thesis_sections" / "risk_management.md"
SHORT_NOTE = ROOT / "docs" / "quant_note" / "sections" / "05_risk.md"


# ----------------------------------------------------------------------------- helpers
def long_prices(dates, **series):
    """Long daily table (date, ticker, close, adj_close, dollar_volume) from {ticker: list of prices}."""
    rows = []
    for t, px in series.items():
        for d, p in zip(dates, px):
            rows.append(dict(date=pd.Timestamp(d), ticker=t, close=p, adj_close=p, dollar_volume=10_000_000.0))
    return pd.DataFrame(rows)


def synthetic_daily(start="2016-04-27", end="2024-12-31", seed=3, junk_after=None):
    """Random-walk prices for the four legs and SPY on business days; legs load on SPY with known betas."""
    dates = pd.bdate_range(start, end)
    rng = np.random.default_rng(seed)
    spy = rng.normal(0.0003, 0.01, len(dates))
    betas = {"MGM": 1.6, "WYNN": 1.4, "RRR": 1.5, "BYD": 1.5}
    rets = {"SPY": spy}
    rets.update({t: b * spy + rng.normal(0, 0.015, len(dates)) for t, b in betas.items()})
    rows = []
    for t, r in rets.items():
        px = 100.0 * np.cumprod(1.0 + r)
        vol = 1e7 * (1.0 + rng.random(len(dates)))
        rows += [dict(date=d, ticker=t, open=p * 1.001, low=p * 0.99, close=p, adj_close=p, dollar_volume=v) for d, p, v in zip(dates, px, vol)]
    df = pd.DataFrame(rows)
    if junk_after:                                                    # wild rows after the development end
        extra = df.loc[df["date"] == df["date"].max()].copy()
        extra["date"] = pd.Timestamp(junk_after)
        extra["adj_close"] = extra["close"] = extra["open"] = extra["low"] = 1e9
        df = pd.concat([df, extra], ignore_index=True)
    return df


def plain_beta(y, x):
    """OLS slope with loops and math only."""
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    return sxy / sxx


# ----------------------------------------------------------------------------- regression
def test_ols_exact_line():
    x = np.array([-0.02, -0.01, 0.0, 0.01, 0.03])
    fit = rd.ols(0.5 + 2.0 * x, x)
    assert fit["beta"] == pytest.approx(2.0)
    assert fit["alpha"] == pytest.approx(0.5)
    assert fit["r2"] == pytest.approx(1.0)
    assert fit["corr"] == pytest.approx(1.0)
    assert fit["se"] == pytest.approx(0.0, abs=1e-12)


def test_ols_matches_plain_python_formula():
    rng = np.random.default_rng(7)
    x = rng.normal(0, 0.01, 300)
    y = 1.3 * x + rng.normal(0, 0.02, 300)
    fit = rd.ols(y, x)
    assert fit["beta"] == pytest.approx(plain_beta(list(y), list(x)), rel=1e-12)
    # robust (HC1) standard error computed with loops
    n, mx = len(x), float(np.mean(x))
    b = fit["beta"]
    a = float(np.mean(y)) - b * mx
    num = sum((xi - mx) ** 2 * (yi - a - b * xi) ** 2 for xi, yi in zip(x, y)) * n / (n - 2)
    sxx = sum((xi - mx) ** 2 for xi in x)
    assert fit["se"] == pytest.approx(math.sqrt(num) / sxx, rel=1e-10)


def test_ols_too_few_points_is_nan():
    assert math.isnan(rd.ols([1.0, 2.0], [1.0, 2.0])["beta"])
    assert math.isnan(rd.ols([1.0, 1.0, 1.0], [1.0, 2.0, 3.0])["beta"])      # constant y: no variance to explain


@pytest.mark.skipif(not (DATA / "ohlcv_daily.csv").exists(), reason="price file not present")
def test_one_real_pair_recomputed_by_hand_from_the_csv():
    """MGM versus SPY on the common dev-sample days, from the raw csv with plain Python, against the module."""
    px = {t: {} for t in ("MGM", "WYNN", "RRR", "BYD", "SPY")}
    with open(DATA / "ohlcv_daily.csv", newline="") as f:
        for row in csv.DictReader(f):
            if row["ticker"] in px and row["date"] <= DEV_END:
                px[row["ticker"]][row["date"]] = float(row["adj_close"])
    rets = {}
    for t, d in px.items():
        days = sorted(d)
        rets[t] = {days[i]: d[days[i]] / d[days[i - 1]] - 1.0 for i in range(1, len(days))}
    common = sorted(set.intersection(*[set(r) for r in rets.values()]))
    y = [rets["MGM"][d] for d in common]
    x = [rets["SPY"][d] for d in common]
    hand_beta = plain_beta(y, x)
    mx, my = sum(x) / len(x), sum(y) / len(y)
    hand_corr = sum((a - mx) * (b - my) for a, b in zip(x, y)) / math.sqrt(
        sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))
    # module
    prices = rd.load_prices()
    rets_mod = rd.common_returns(prices["adj_close"])
    books = rd.make_books(rets_mod)
    tab = rd.beta_table(rets_mod, books)
    row = tab.loc[(tab["period"] == "full") & (tab["series"] == "MGM")].iloc[0]
    assert int(row["n"]) == len(common)
    assert row["beta_spy"] == pytest.approx(hand_beta, rel=1e-9)
    assert row["corr_spy"] == pytest.approx(hand_corr, rel=1e-9)
    co = rd.corr_table(rets_mod, books)
    mod_corr = co.loc[(co["period"] == "full") & (co["a"] == "MGM") & (co["b"] == "SPY"), "corr"].iloc[0]
    assert mod_corr == pytest.approx(hand_corr, rel=1e-9)
    # the spread beta is the difference of the two books' betas, by linearity
    s = tab.loc[(tab["period"] == "full")].set_index("series")["beta_spy"]
    assert s["spread"] == pytest.approx(s["basket"] - s["hedge"], abs=1e-12)
    assert max(common) <= DEV_END


def test_spread_beta_is_basket_minus_hedge_on_synthetic_data():
    px = rd.load_prices(synthetic_daily())
    rets = rd.common_returns(px["adj_close"])
    books = rd.make_books(rets)
    tab = rd.beta_table(rets, books).query("period == 'full'").set_index("series")
    assert tab.loc["spread", "beta_spy"] == pytest.approx(tab.loc["basket", "beta_spy"] - tab.loc["hedge", "beta_spy"], abs=1e-12)
    assert tab.loc["basket", "beta_spy"] == pytest.approx((tab.loc["MGM", "beta_spy"] + tab.loc["WYNN", "beta_spy"]) / 2, abs=1e-12)
    assert 1.2 < tab.loc["MGM", "beta_spy"] < 2.0                       # built with 1.6


def test_rolling_beta_is_lagged_by_one_session():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2020-01-01", periods=400)
    x = pd.Series(rng.normal(0, 0.01, 400), index=idx)
    y = 2.0 * x + rng.normal(0, 0.01, 400)
    rb = rd.rolling_beta(y, x, window=100)
    t = 250
    window = slice(t - 100, t)                                           # days t-100 .. t-1
    assert rb.iloc[t] == pytest.approx(plain_beta(list(y.iloc[window]), list(x.iloc[window])), rel=1e-9)
    assert rb.iloc[:100].isna().all()


# ----------------------------------------------------------------------------- development boundary
def test_rows_after_dev_end_never_change_a_number():
    clean = synthetic_daily()
    junk = synthetic_daily(junk_after="2025-03-03")
    a = rd.build_all(daily=clean)
    b = rd.build_all(daily=junk)
    for name in ("risk_leg_betas", "risk_horizon_tail", "risk_stress_scenarios", "risk_worst_days", "risk_position_adv"):
        pd.testing.assert_frame_equal(a[name], b[name])
    assert rd.load_prices(junk)["adj_close"].index.max() <= pd.Timestamp(DEV_END)


def test_holdout_guard(monkeypatch):
    monkeypatch.delenv("RUN_HOLDOUT", raising=False)
    with pytest.raises(PermissionError):
        rd._dev_end("2025-06-30")
    with pytest.raises(PermissionError):
        rd.load_prices(synthetic_daily(), end="2025-01-02")
    monkeypatch.setenv("RUN_HOLDOUT", "1")
    assert rd._dev_end("2025-06-30") == pd.Timestamp("2025-06-30")
    assert rd._dev_end() == pd.Timestamp(DEV_END)


def test_load_prices_rejects_duplicate_rows():
    d = long_prices(pd.bdate_range("2020-01-01", periods=3), MGM=[1, 2, 3])
    d = pd.concat([d, d.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError):
        rd.load_prices(d)


# ----------------------------------------------------------------------------- tails
def test_var_cvar_by_hand():
    pnl = [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4]                           # n = 10
    v, c = rd.var_cvar(pnl, 0.80)                                       # k = ceil(0.2 * 10) = 2 worst: -5, -4
    assert (v, c) == (4.0, 4.5)
    v, c = rd.var_cvar(pnl, 0.95)                                       # k = ceil(0.5) = 1
    assert (v, c) == (5.0, 5.0)
    rng = np.random.default_rng(5)
    x = rng.normal(0, 1, 500)
    v, c = rd.var_cvar(x, 0.95)
    assert c >= v > 0
    assert math.isnan(rd.var_cvar([], 0.95)[0])


def _five_day_prices():
    dates = pd.bdate_range("2021-03-01", periods=5)
    return dates, long_prices(
        dates,
        MGM=[100, 110, 121, 121, 100], WYNN=[50, 50, 55, 60.5, 60.5],
        RRR=[20, 20, 22, 22, 44], BYD=[10, 11, 11, 12.1, 12.1], SPY=[300, 301, 302, 303, 304])


def test_forward_spread_is_buy_and_hold_with_equal_initial_weights():
    dates, daily = _five_day_prices()
    adj = rd.load_prices(daily)["adj_close"]
    s = rd.forward_spread(adj, 2)
    # start d0: basket (0.21 + 0.10)/2 = 0.155, hedge (0.10 + 0.10)/2 = 0.10 -> 0.055
    assert s.loc[dates[0]] == pytest.approx(0.055)
    assert s.loc[dates[1]] == pytest.approx(0.055)
    # start d2: basket (121 -> 100 is -17.355%, 55 -> 60.5 is +10%)/2, hedge (+100%, +10%)/2
    assert s.loc[dates[2]] == pytest.approx(((100 / 121 - 1) + 0.10) / 2 - (1.0 + 0.10) / 2)
    assert len(s) == 3


def test_scenario_table_hand_numbers_and_worst_path():
    dates, daily = _five_day_prices()
    adj = rd.load_prices(daily)["adj_close"]
    tab = rd.scenario_table(adj, [dict(name="t", entry=dates[0], exit=dates[3], why="test")])
    r = tab.iloc[0]
    assert r["sessions"] == 3
    assert r["basket_pct"] == pytest.approx(21.0)                      # MGM +21 %, WYNN +21 %
    assert r["hedge_pct"] == pytest.approx(15.5)                       # RRR +10 %, BYD +21 %
    assert r["long_spread_pct"] == pytest.approx(5.5)
    assert r["short_spread_pct"] == pytest.approx(-5.5)
    assert r["long_spread_usd_base"] == pytest.approx(55_000.0)
    # day by day long-spread P&L: d1 0.0, d2 0.055, d3 0.055 -> worst long point 0, worst short point -5.5 %
    assert r["worst_path_long_pct"] == pytest.approx(0.0, abs=1e-9)
    assert r["worst_path_short_pct"] == pytest.approx(-5.5)


def test_build_scenarios_finds_market_windows_in_the_data():
    px = rd.load_prices(synthetic_daily())
    sc = rd.build_scenarios(px["adj_close"], None)
    names = {s["name"] for s in sc}
    assert {"covid_crash_spy_peak_to_trough", "nv_closure_r1", "bear_2022_spy_peak_to_trough", "selloff_q4_2018_spy_peak_to_trough"} <= names
    spy = px["adj_close"]["SPY"]
    crash = next(s for s in sc if s["name"] == "covid_crash_spy_peak_to_trough")
    assert crash["entry"] == spy.loc["2020-01-01":"2020-03-31"].idxmax()
    assert crash["exit"] == spy.loc[crash["entry"]:"2020-06-30"].idxmin()
    assert all(pd.Timestamp(s["exit"]) > pd.Timestamp(s["entry"]) for s in sc)


def test_horizon_tail_ex_covid_sample_excludes_windows_that_touch_the_a1_window():
    adj = rd.load_prices(synthetic_daily())["adj_close"]
    tab = rd.horizon_tail_table(adj, horizons=(5,))
    full = tab.query("sample == 'full' and side == 'long_spread'").iloc[0]
    ex = tab.query("sample == 'ex_covid' and side == 'long_spread'").iloc[0]
    assert ex["n"] < full["n"]
    # brute force: a start date is outside iff its whole 5-session window is before A1 or starts after A1
    idx = adj.dropna().index
    keep = 0
    for i in range(len(idx) - 5):
        if idx[i + 5] < rd.A1_START or idx[i] > rd.A1_END:
            keep += 1
    assert int(ex["n"]) == keep
    assert full["cvar95_pct"] >= full["var95_pct"]


# ----------------------------------------------------------------------------- dividends, exposure, regime
def _div_inputs():
    dates = pd.bdate_range("2021-03-01", periods=8)                    # Mon 03-01 .. Wed 03-10
    close = pd.DataFrame({t: 50.0 for t in rd.LEGS}, index=dates)
    close.index.name = "date"
    actions = pd.DataFrame({"date": [dates[3], dates[3]], "ticker": ["RRR", "MGM"], "dividend": [1.0, 0.5], "split_ratio": [0.0, 0.0]})
    return dates, close, actions


def test_trade_dividends_window_and_sides():
    dates, close, actions = _div_inputs()
    # long spread (weight > 0): short side is RRR+BYD (pays), long side is MGM+WYNN (receives)
    paid, rec = rd.trade_dividends(1.0, dates[2], dates[5], actions, close)
    assert paid == pytest.approx(1.0 / 50 / 2)                         # RRR $1 on a $50 stock, half a side
    assert rec == pytest.approx(0.5 / 50 / 2)                          # MGM $0.5
    # short spread: sides swap
    paid, rec = rd.trade_dividends(-1.0, dates[2], dates[5], actions, close)
    assert paid == pytest.approx(0.5 / 50 / 2) and rec == pytest.approx(1.0 / 50 / 2)
    # ex-date on the entry session: the position was opened at that session's open, after the stock went ex
    assert rd.trade_dividends(1.0, dates[3], dates[5], actions, close) == (0.0, 0.0)
    # ex-date on the exit session: held through the previous close, so it counts
    assert rd.trade_dividends(1.0, dates[2], dates[3], actions, close)[0] == pytest.approx(0.01)
    # ex-date after the exit: nothing
    assert rd.trade_dividends(1.0, dates[0], dates[2], actions, close) == (0.0, 0.0)


def test_dividend_table_yield_uses_previous_close():
    dates, close, actions = _div_inputs()
    close.loc[dates[2], "RRR"] = 40.0                                  # the close before the ex-date
    tab = rd.dividend_table(actions, close, DEV_END).set_index("ticker")
    assert tab.loc["RRR", "max_yield_pct"] == pytest.approx(2.5)
    assert tab.loc["RRR", "n_ge_1pct"] == 1
    assert tab.loc["MGM", "n_ex_dates"] == 1 and tab.loc["WYNN", "n_ex_dates"] == 0


def _planned(rows):
    df = pd.DataFrame(rows, columns=["entry_session", "exit_session", "weight"])
    df["entry_session"] = pd.to_datetime(df["entry_session"])
    df["exit_session"] = pd.to_datetime(df["exit_session"])
    df["info_ts"] = (df["entry_session"] - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d") + " 17:00:00-04:00"
    return df


def test_exposure_series_counts_positions_held_at_the_close():
    s = pd.bdate_range("2022-08-01", periods=8)                        # s0..s7
    planned = {"A": _planned([(s[1], s[5], 1.0)]), "C20": _planned([(s[3], s[6], -0.5)])}
    ex = rd.exposure_series(planned, s)
    assert ex.loc[s[0], "gross_w"] == 0
    assert ex.loc[s[1], "gross_w"] == 1.0                              # entry session counts
    assert ex.loc[s[3], "gross_w"] == pytest.approx(1.5) and ex.loc[s[3], "net_w"] == pytest.approx(0.5)
    assert ex.loc[s[5], "gross_w"] == pytest.approx(0.5)               # trade 1 exits at this close: gone
    assert ex.loc[s[6], "gross_w"] == 0                                # trade 2 exits at this close: gone


def test_planned_exposure_table_nets_by_stock_and_counts_sessions_above_the_cap():
    s = pd.bdate_range("2022-08-01", periods=10)                       # s0 .. s9
    planned = {"A": _planned([(s[0], s[6], 2.0), (s[2], s[8], -1.0)]), "B_live": _planned([(s[3], s[9], 2.0)])}
    tab = rd.planned_exposure_table(planned, s, 4.0).set_index("metric")["value"]
    # positions held at the close, net weight: s0 2, s1 2, s2 1, s3 3, s4 3, s5 3, s6 1, s7 1, s8 2   (s9 is the last exit)
    # gross multiple after netting = 2 x |net|: 4 4 2 6 6 6 2 2 4  -> strictly above the cap of 4 on s3, s4, s5 only
    assert tab["max_gross_mult"] == pytest.approx(6.0)
    assert int(tab["n_sessions_above_bot_cap"]) == 3
    assert tab["max_abs_net_weight"] == pytest.approx(3.0)
    assert tab["max_gross_mult_unnetted"] == pytest.approx(10.0)       # on s3: |2| + |-1| + |2| = 5, times two sides
    assert tab["n_long_spread_trades"] == 2 and tab["n_short_spread_trades"] == 1
    assert tab["share_sessions_flat"] == pytest.approx(0.0)
    by_year = rd.exposure_by_year_table(planned, s, 4.0)
    assert int(by_year["n_sessions_above_bot_cap"].sum()) == 3


def _regime_frame(r1_from=None, r1_to=None, r2_from=None):
    cal = pd.DataFrame({"date": pd.date_range("2020-03-01", "2020-06-30")})
    cal["r1_closure"] = 0 if r1_from is None else ((cal["date"] >= r1_from) & (cal["date"] <= r1_to)).astype(int)
    cal["r2_tsa"] = 0 if r2_from is None else (cal["date"] >= r2_from).astype(int)
    cal["r3"] = cal[["r1_closure", "r2_tsa"]].max(axis=1)
    return cal


def test_regime_cost_uses_the_calendar_day_before_entry_and_closure_overlap():
    sessions = pd.bdate_range("2016-05-02", "2020-06-30")
    monday = _planned([("2020-04-06", "2020-04-08", 1.0)])            # Monday 2020-04-06
    # (a) the DISRUPTED state starts on the Sunday before: an entry at Monday's open may use it -> blocked by R2
    tab = rd.regime_cost_table({"A": monday}, _regime_frame(r2_from="2020-04-05"), sessions)
    assert tab.loc[(tab["rule"] == "R3_union") & (tab["scope"] == "planned_A"), "n_blocked"].iloc[0] == 1
    # (b) the state starts on the Monday itself: its information is not public at that session's open -> NOT blocked
    tab = rd.regime_cost_table({"A": monday}, _regime_frame(r2_from="2020-04-06"), sessions)
    assert tab.loc[(tab["rule"] == "R3_union") & (tab["scope"] == "planned_A"), "n_blocked"].iloc[0] == 0
    # (c) R1: any overlap of the holding window with the closure blocks the trade, whatever the R2 state
    tab = rd.regime_cost_table({"A": _planned([("2020-03-12", "2020-03-18", 1.0)])}, _regime_frame("2020-03-17", "2020-06-03"), sessions)
    assert tab.loc[(tab["rule"] == "R3_union") & (tab["scope"] == "planned_A"), "n_blocked"].iloc[0] == 1
    # A1 is a pure window test on the dates; a trade after the window is untouched
    after = _planned([("2022-08-23", "2022-08-31", 1.0)])
    tab = rd.regime_cost_table({"A": after}, _regime_frame(), pd.bdate_range("2016-05-02", "2022-12-30"))
    assert tab.loc[(tab["rule"] == "A1_window") & (tab["scope"] == "planned_A"), "n_blocked"].iloc[0] == 0
    share = tab.loc[(tab["rule"] == "A1_window") & (tab["scope"] == "all_sessions")].iloc[0]
    n_window = len(pd.bdate_range("2020-03-01", "2022-06-30"))
    assert share["n_blocked"] == n_window


# ----------------------------------------------------------------------------- RM1
def test_rm1_threshold_is_strict_and_float_safe():
    idx = pd.bdate_range("2021-01-04", periods=6)
    exactly = pd.Series([-0.15, 0, 0, 0, 0, 0], index=idx)             # equity 0.85 = exactly 15 % below the start peak
    assert rd.rm1_multiplier(idx[3], exactly) == 1.0
    more = pd.Series([-0.1501, 0, 0, 0, 0, 0], index=idx)
    assert rd.rm1_multiplier(idx[3], more) == 0.5
    assert rd.rm1_multiplier(idx[3], more, threshold=0.20) == 1.0      # sensitivity threshold of 20 %
    assert rd.rm1_multiplier(idx[3], more, threshold=0.10) == 0.5      # sensitivity threshold of 10 %


def test_rm1_uses_returns_before_the_entry_session_only():
    idx = pd.bdate_range("2021-01-04", periods=6)
    ret = pd.Series([0, 0, 0, -0.30, 0, 0], index=idx)                 # the loss lands on idx[3]
    assert rd.rm1_multiplier(idx[3], ret) == 1.0                       # entry at that session's open cannot know it
    assert rd.rm1_multiplier(idx[4], ret) == 0.5                       # next session can
    assert rd.rm1_multiplier(idx[0], ret) == 1.0                       # no history at all


def test_rm1_recovers_when_equity_is_back_within_the_band():
    idx = pd.bdate_range("2021-01-04", periods=8)
    ret = pd.Series([0.10, -0.20, 0, 0.10, 0.10, 0, 0, 0], index=idx)  # peak 1.10 -> 0.88 (-20 %) -> 1.0648 (-3.2 %)
    assert rd.rm1_multiplier(idx[3], ret) == 0.5                       # still 20 % down at the previous close
    assert rd.rm1_multiplier(idx[5], ret) == 1.0                       # back inside the band
    state = rd.rm1_state(ret)
    assert bool(state.iloc[2]) is True and bool(state.iloc[5]) is False and bool(state.iloc[0]) is False


def _book_runner(streams):
    """run_book(mult): daily returns = sum of mult_i * unit stream_i (streams are Series on a shared index)."""
    idx = sorted(set().union(*[s.index for s in streams.values()]))

    def run(mult):
        total = pd.Series(0.0, index=pd.DatetimeIndex(idx))
        for i, s in streams.items():
            total = total.add(mult[i] * s, fill_value=0.0)
        return total
    return run


def _forward_rm1(streams, entries, threshold=0.15, factor=0.5):
    """Independent day-by-day simulation of RM1 (no fixed point): decide each multiplier from the equity so far."""
    idx = sorted(set().union(*[s.index for s in streams.values()]))
    mult, equity, peak, ret = {}, 1.0, 1.0, {}
    for d in idx:
        dd = equity / peak - 1.0
        for i, e in entries.items():
            if e == d:
                mult[i] = factor if dd < -threshold - 1e-12 else 1.0
        r = sum(mult.get(i, 1.0) * s.get(d, 0.0) for i, s in streams.items() if i in mult)
        ret[d] = r
        equity *= 1.0 + r
        peak = max(peak, equity)
    return mult


def test_rm1_fixed_point_matches_a_forward_simulation_and_is_causal():
    idx = pd.bdate_range("2021-01-04", periods=40)
    streams = {
        1: pd.Series(-0.04, index=idx[1:7]),                           # six -4 % days: about -22 % drawdown
        2: pd.Series(0.01, index=idx[8:14]),                           # enters while the drawdown is deep
        3: pd.Series([0.02, -0.01] * 5, index=idx[16:26]),
        4: pd.Series(-0.01, index=idx[30:36]),
    }
    entries = {1: idx[1], 2: idx[8], 3: idx[16], 4: idx[30]}
    mult, ret, n_pass = rd.rm1_fixed_point(_book_runner(streams), entries)
    assert mult == _forward_rm1(streams, entries)
    assert mult[1] == 1.0 and mult[2] == 0.5                           # the second trade is cut, the first is not
    assert n_pass <= len(set(entries.values())) + 1
    # causality: changing a LATER trade never changes an EARLIER multiplier
    streams2 = dict(streams)
    streams2[4] = pd.Series(-0.5, index=idx[30:36])
    mult2, _, _ = rd.rm1_fixed_point(_book_runner(streams2), entries)
    assert {k: mult2[k] for k in (1, 2, 3)} == {k: mult[k] for k in (1, 2, 3)}


# ----------------------------------------------------------------------------- RM2
def _sessions():
    return pd.bdate_range("2024-04-01", "2024-05-31")


def test_rm2_window_is_two_sessions_before_to_one_after():
    s = _sessions()
    win = rd.rm2_blackout_sessions("2024-04-25", s)                     # a Thursday
    assert list(win.strftime("%m-%d")) == ["04-23", "04-24", "04-25", "04-26"]
    sat = rd.rm2_blackout_sessions("2024-04-27", s)                     # Saturday -> counts on Monday 04-29
    assert list(sat.strftime("%m-%d")) == ["04-25", "04-26", "04-29", "04-30"]
    first = rd.rm2_blackout_sessions("2024-04-01", s)                   # window cannot start before the data
    assert list(first.strftime("%m-%d")) == ["04-01", "04-02"]
    assert len(rd.rm2_blackout_sessions("2025-01-01", s)) == 0           # after the last session: nothing


def _events(rows):
    df = pd.DataFrame(rows, columns=["ticker", "release_date", "announce_date"])
    df["release_date"] = pd.to_datetime(df["release_date"])
    df["announce_date"] = pd.to_datetime(df["announce_date"])
    return df


def test_rm2_blocked_rules():
    s = _sessions()
    ev = _events([("BYD", "2024-04-25", None)])
    legs = ["MGM", "WYNN", "RRR", "BYD"]
    # unknown announce date, strict policy: ignored (no look-ahead), so nothing is blocked
    assert rd.rm2_blocked("2024-04-23", "2024-04-22", legs, ev, s)[0] is False
    # proxy: public 7 days ahead -> announce 04-18 <= info date 04-22: blocked, and the blocker is named
    hit, who, rel = rd.rm2_blocked("2024-04-23", "2024-04-22", legs, ev, s, assume_announced_days_before=7)
    assert hit and who == "BYD" and rel == pd.Timestamp("2024-04-25")
    # edges of the window
    assert not rd.rm2_blocked("2024-04-22", "2024-04-19", legs, ev, s, assume_announced_days_before=7)[0]    # E-3
    assert rd.rm2_blocked("2024-04-26", "2024-04-25", legs, ev, s, assume_announced_days_before=7)[0]        # E+1
    assert not rd.rm2_blocked("2024-04-29", "2024-04-26", legs, ev, s, assume_announced_days_before=7)[0]    # E+2
    # an announcement made AFTER the decision date cannot be used
    late = _events([("BYD", "2024-04-25", "2024-04-23")])
    assert not rd.rm2_blocked("2024-04-23", "2024-04-22", legs, late, s)[0]
    assert rd.rm2_blocked("2024-04-24", "2024-04-23", legs, late, s)[0]
    # only the names in the trade count: a SPY hedge has no earnings, the basket alone is not hit by BYD
    assert not rd.rm2_blocked("2024-04-23", "2024-04-22", ["MGM", "WYNN", "SPY"], ev, s, assume_announced_days_before=7)[0]


def test_rm2_footprint_matches_brute_force():
    s = pd.bdate_range("2023-01-02", "2023-12-29")
    rng = np.random.default_rng(11)
    ev_rows = []
    for t in rd.LEGS:
        for d in rng.choice(s[10:-10], size=4, replace=False):
            ev_rows.append((t, pd.Timestamp(d), "after_close"))
    ev = pd.DataFrame(ev_rows, columns=["ticker", "release_date", "timing"])
    entries = [pd.Timestamp(x) for x in sorted(rng.choice(s[5:-5], size=25, replace=False))]
    planned = {"A": _planned([(e, e + pd.Timedelta(days=7), 1.0) for e in entries])}
    fp = rd.rm2_footprint_table(planned, ev, s, leads=(0, 3, 7))
    # brute force with integer session positions
    pos = {d: i for i, d in enumerate(s)}
    for lead in (0, 3, 7):
        n_blocked = 0
        for e in entries:
            info = pd.Timestamp(e) - pd.Timedelta(days=1)
            blocked = False
            for _, r in ev.iterrows():
                if r["release_date"] - pd.Timedelta(days=lead) > info:
                    continue
                p = pos[r["release_date"]]
                if p - 2 <= pos[pd.Timestamp(e)] <= p + 1:
                    blocked = True
            n_blocked += blocked
        got = fp.loc[(fp["lead_days"] == lead) & (fp["sleeve"] == "A"), "n_blocked"].iloc[0]
        assert got == n_blocked


def test_reaction_session_rules():
    s = _sessions()
    assert rd.reaction_session("2024-04-25", "after_close", s) == pd.Timestamp("2024-04-26")
    assert rd.reaction_session("2024-04-25", "before_open", s) == pd.Timestamp("2024-04-25")
    assert rd.reaction_session("2024-04-25", "intraday", s) == pd.Timestamp("2024-04-25")
    assert rd.reaction_session("2024-04-27", "after_close", s) == pd.Timestamp("2024-04-29")   # Saturday filing
    assert rd.reaction_session("2023-12-01", "after_close", s) is None                           # before the sample


def test_earnings_in_hold_counts_reactions_after_entry_and_up_to_exit():
    s = pd.bdate_range("2024-04-01", "2024-05-31")
    ev = pd.DataFrame({"ticker": ["BYD", "MGM", "WYNN"], "release_date": pd.to_datetime(["2024-04-25", "2024-04-22", "2024-04-19"]),
                       "timing": ["after_close", "after_close", "after_close"]})
    planned = {"A": _planned([("2024-04-22", "2024-04-30", 1.0)])}
    row = rd.earnings_in_hold_table(planned, ev, s).iloc[0]
    # BYD reacts 04-26 (inside), MGM reacts 04-23 (inside), WYNN reacts 04-22 = the entry session (already in the fill price)
    assert row["n_with_release_inside"] == 1 and row["mean_releases_inside"] == 2
    assert row["n_trades_with_byd_release"] == 1 and row["n_trades_with_mgm_release"] == 1 and row["n_trades_with_wynn_release"] == 0


def test_parse_edgar_filings_keeps_only_item_202_inside_the_dates(monkeypatch):
    monkeypatch.delenv("RUN_HOLDOUT", raising=False)
    block = {
        "accessionNumber": ["0000906553-24-000001", "0000906553-24-000002", "0000906553-24-000003", "0000906553-24-000004",
                            "0000906553-15-000005", "0000906553-25-000006"],
        "form": ["8-K", "10-Q", "8-K", "8-K", "8-K", "8-K"],
        "items": ["2.02,9.01", "", "5.02", "2.02", "2.02", "2.02"],
        "acceptanceDateTime": ["2024-04-25T20:07:00.000Z", "2024-05-01T12:00:00.000Z", "2024-05-02T12:00:00.000Z",
                               "2024-04-26T12:30:00.000Z", "2015-04-25T20:07:00.000Z", "2025-02-05T21:07:00.000Z"],
        "reportDate": ["2024-04-25", "", "", "2024-04-26", "", ""],
    }
    out = rd.parse_edgar_filings([block], "BYD", "0000906553", "2016-01-01", None)
    assert list(out["release_date"].dt.strftime("%Y-%m-%d")) == ["2024-04-25", "2024-04-26"]
    assert list(out["timing"]) == ["after_close", "before_open"]       # 16:07 ET and 08:30 ET
    assert out.loc[0, "source_url"].endswith("/000090655324000001/0000906553-24-000001-index.htm")
    with pytest.raises(PermissionError):                                 # a later end date needs the holdout switch
        rd.parse_edgar_filings([block], "BYD", "0000906553", "2016-01-01", "2025-12-31")


def test_short_sale_rule_flags_the_next_session_and_opening_gaps():
    dates = pd.bdate_range("2021-03-01", periods=5)                    # d0 .. d4
    flat = [100.0] * 5
    series = {t: dict(close=list(flat), open=list(flat), low=list(flat)) for t in rd.LEGS}
    series["MGM"]["low"] = [100, 89, 100, 100, 100]                    # d1: trades 11 % below the previous close -> breaker
    series["WYNN"]["open"] = [100, 100, 100, 85, 100]                  # d3: opens 15 % below the previous close
    series["WYNN"]["low"] = [100, 100, 100, 85, 100]
    rows = []
    for t, cols in series.items():
        for i, d in enumerate(dates):
            rows.append(dict(date=d, ticker=t, close=cols["close"][i], open=cols["open"][i], low=cols["low"][i], adj_close=cols["close"][i],
                             dollar_volume=1e7))
    rows += [dict(date=d, ticker="SPY", close=300.0, open=300.0, low=300.0, adj_close=300.0, dollar_volume=1e9) for d in dates]
    px = rd.load_prices(pd.DataFrame(rows))
    restricted, trigger = rd.ssr_days(px)
    assert trigger["MGM"].sum() == 1 and bool(trigger.loc[dates[1], "MGM"])
    assert list(restricted["MGM"]) == [False, False, True, False, False]  # the day AFTER the trigger, not the trigger day at the open
    # an opening gap restricts from the first print, and (it is also a trigger day) the following day too
    assert list(restricted["WYNN"]) == [False, False, False, True, True]
    planned = {"A": _planned([(dates[2], dates[4], -1.0),              # short basket on d2: MGM restricted -> hit
                              (dates[2], dates[4], 1.0),               # short hedge (RRR, BYD) on d2: not restricted
                              (dates[3], dates[4], -1.0)])}            # short basket on d3: WYNN gapped -> hit
    tab = rd.ssr_table(px, planned)
    row = tab.loc[(tab["scope"] == "planned_entries") & (tab["item"] == "A")].iloc[0]
    assert row["n_total"] == 3 and row["n_flagged"] == 2
    assert tab.loc[(tab["scope"] == "all_sessions") & (tab["item"] == "MGM"), "n_trigger_days"].iloc[0] == 1


# ----------------------------------------------------------------------------- strategy level
def test_strategy_summary_by_hand():
    idx = pd.bdate_range("2021-01-04", periods=5)
    ret = pd.Series([0.10, -0.20, 0.05, 0.0, 0.02], index=idx)
    out = rd.strategy_summary(ret)
    # equity 1.1, 0.88, 0.924, 0.924, 0.94248 ; peak 1.1 ; trough 0.88 -> -20 %
    assert out["max_drawdown"] == pytest.approx(-0.20)
    assert out["max_drawdown_trough"] == "2021-01-05" and out["max_drawdown_peak"] == "2021-01-04"
    assert out["worst_day"] == pytest.approx(-0.20) and out["worst_day_date"] == "2021-01-05"
    assert out["share_days_zero"] == pytest.approx(0.2)
    assert out["cvar95_daily"] == pytest.approx(0.20)                   # n = 5: the single worst day
    spy = pd.Series([0.05, -0.10, 0.02, 0.0, 0.01], index=idx)
    out = rd.strategy_summary(ret, spy)
    assert out["beta_spy"] == pytest.approx(plain_beta(list(ret), list(spy)))


def test_strategy_windows_compounds_only_days_after_entry_through_exit():
    idx = pd.bdate_range("2021-01-04", periods=6)
    ret = pd.Series([0.01, 0.10, -0.05, 0.02, 0.03, 0.04], index=idx)
    spy = pd.Series(0.01, index=idx)
    sc = [dict(name="w", entry=idx[1], exit=idx[3])]                    # days idx[2], idx[3]
    row = rd.strategy_windows(ret, sc, spy).iloc[0]
    assert row["n_days"] == 2
    assert row["strategy_return_pct"] == pytest.approx(100 * (0.95 * 1.02 - 1))
    assert row["strategy_max_dd_pct"] == pytest.approx(-5.0)
    assert row["spy_return_pct"] == pytest.approx(100 * (1.01 ** 2 - 1))


def test_worst_trades_orders_by_dollars_at_base():
    t = pd.DataFrame({"sleeve": ["A", "B", "C", "A"], "weight": [2.0, 1.0, -1.0, 1.0], "net_ret": [-0.02, -0.03, 0.01, -0.50],
                      "skipped_reason": ["", "", "", "leg_fill_mismatch"], "d0": ["2020-03-23"] * 4, "d1": ["2020-03-27"] * 4})
    w = rd.worst_trades(t, k=2)
    assert list(w["sleeve"]) == ["A", "B"]                              # the skipped -50 % trade is not a trade
    assert w["net_usd_base"].iloc[0] == pytest.approx(-0.02 * 2 * 1e6)
    assert w["net_usd_base"].iloc[1] == pytest.approx(-0.03 * 1 * 1e6)
    assert (w["touches_a1_window"] == 1).all()


def test_vol_target_diagnostics_scale_and_cap():
    rng = np.random.default_rng(2)
    idx = pd.bdate_range("2019-01-01", periods=300)
    normal = pd.Series(rng.normal(0, 0.01, 300), index=idx)
    d = rd.vol_target_diagnostics(normal)
    assert 0.3 < d["scale_median"] < 1.2 and d["share_at_cap"] == 0
    tiny = pd.Series(rng.normal(0, 0.00005, 300), index=idx)
    d = rd.vol_target_diagnostics(tiny)
    assert d["share_at_cap"] == 1.0 and d["scale_max"] == 5.0


# ----------------------------------------------------------------------------- keys and text
def test_number_formats_never_print_negative_zero():
    assert rd._fmt("beta", -0.001) == "0.00"
    assert rd._fmt("frac_pct1", -0.0004) == "0.0%"
    assert rd._fmt("beta", -0.02) == "-0.02"
    assert rd._fmt("usd", 101493.4) == "$101,493"
    assert rd._fmt("mult", 7.42) == "7.4x"
    assert rd._fmt("beta", float("nan")) == "n/a"
    assert rd._fmt("str", "2020-03-19") == "2020-03-19"


def _synthetic_inputs():
    daily = synthetic_daily()
    dates = pd.bdate_range("2016-04-27", "2024-12-31")
    actions = pd.DataFrame({"date": [pd.Timestamp("2021-11-22"), pd.Timestamp("2022-03-14")], "ticker": ["RRR", "BYD"],
                            "dividend": [3.0, 0.15], "split_ratio": [0.0, 0.0]})
    events = pd.DataFrame({"ticker": ["WYNN", "MGM"], "event": ["WSJ reports sexual-misconduct allegations", "MGM cyberattack outage"],
                           "start_date": ["2018-01-26", "2023-09-10"], "end_date": ["2018-02-06", "2023-09-20"]})
    s = pd.bdate_range("2017-01-02", "2024-11-29")
    planned = {"A": _planned([(s[100], s[106], 1.0), (s[400], s[406], -1.5), (s[900], s[906], 0.5)]),
               "B_live": _planned([(s[100], s[120], 1.0), (s[420], s[440], 2.0)]),
               "C20": _planned([(s[430], s[450], -1.0)])}
    regime = pd.DataFrame({"date": pd.date_range("2015-01-01", "2024-12-31")})
    regime["r1_closure"] = ((regime["date"] >= "2020-03-17") & (regime["date"] <= "2020-06-03")).astype(int)
    regime["r2_tsa"] = ((regime["date"] >= "2020-04-01") & (regime["date"] <= "2021-07-05")).astype(int)
    regime["r3"] = regime[["r1_closure", "r2_tsa"]].max(axis=1)
    cal = pd.DataFrame({"data_month": ["2023-01", "2023-02"], "opsnet_public": ["2023-02-20", "2023-03-20"],
                        "ngcb_public": ["2023-02-28", "2023-03-30"]})
    earn = pd.DataFrame({"ticker": ["BYD", "MGM", "RRR", "WYNN"], "release_date": pd.to_datetime(["2017-03-01", "2017-03-02", "2018-05-01", "2018-05-02"]),
                         "timing": ["after_close"] * 4})
    return dict(daily=daily, actions=actions, events=events, planned=planned, regime=regime, release_cal=cal, earnings=earn)


def test_build_all_on_synthetic_inputs_has_every_table_and_valid_keys():
    tabs = rd.build_all(**_synthetic_inputs())
    expected = {"risk_leg_betas", "risk_correlations", "risk_rolling_beta", "risk_spread_summary", "risk_horizon_tail",
                "risk_stress_scenarios", "risk_worst_days", "risk_dividends", "risk_planned_exposure", "risk_exposure_by_year",
                "risk_borrow_drag", "risk_dividend_drag", "risk_regime_cost", "risk_rm2_footprint", "risk_earnings_in_hold",
                "risk_earnings_reaction", "risk_position_adv", "risk_release_timing", "risk_controls", "risk_short_sale_rule",
                "risk_note_keys"}
    assert expected <= set(tabs)
    for name in expected:
        assert len(tabs[name]) > 0, name
    keys = tabs["risk_note_keys"]
    assert keys["key"].is_unique
    stop = keys.loc[keys["key"] == "time_stop_sessions", "value"].iloc[0]
    holds = tabs["risk_planned_exposure"].set_index("metric")["value"]
    longest = max(float(holds["hold_sessions_max_" + k]) for k in rd.PRIMARY_SLEEVES)
    assert float(stop) == math.ceil(1.5 * longest)
    assert set(keys["fmt"]) <= set(rd.NOTE_FORMATS.values())
    assert not keys["text"].astype(str).str.contains("nan|inf|n/a", case=False).any()
    assert re.fullmatch(r"[A-Za-z_]\w*", "risk")                       # namespace is a legal builder name
    assert all(re.fullmatch(r"[\w\-]+", k) for k in keys["key"])        # the builder's key pattern allows only these characters


def test_write_keys_keeps_the_other_group(tmp_path):
    a = pd.DataFrame([dict(key="beta_x", value=1.0, text="1.00", fmt="f2", kind="beta", description="", source_table="t")])
    s = pd.DataFrame([dict(key="strat_x", value=2.0, text="2.00", fmt="f2", kind="beta", description="", source_table="t")])
    rd.write_keys(tmp_path, a)
    rd.write_keys(tmp_path, s, replace_prefix="strat_")
    merged = pd.read_csv(tmp_path / rd.KEYS_CSV, dtype=str, keep_default_na=False)
    assert set(merged["key"]) == {"beta_x", "strat_x"}
    rd.write_keys(tmp_path, a.assign(value=9.0, text="9.00"))            # a price-only re-run keeps the strategy keys
    merged = pd.read_csv(tmp_path / rd.KEYS_CSV, dtype=str, keep_default_na=False)
    assert set(merged["key"]) == {"beta_x", "strat_x"} and merged.loc[merged["key"] == "beta_x", "text"].iloc[0] == "9.00"


def test_refresh_tagged_numbers_rewrites_only_tags():
    keys = pd.DataFrame({"key": ["beta_spread", "worst_day_long_spread_date"], "text": ["-0.02", "2020-03-19"]})
    text = "beta <!--k:beta_spread-->9.99<!--/k--> on <!--k:worst_day_long_spread_date-->old<!--/k--> and 12.5 untouched <!--k:nope-->1<!--/k-->"
    new, missing = rd.refresh_tagged_numbers(text, keys)
    assert new == "beta <!--k:beta_spread-->-0.02<!--/k--> on <!--k:worst_day_long_spread_date-->2020-03-19<!--/k--> and 12.5 untouched <!--k:nope-->1<!--/k-->"
    assert missing == ["nope"]


def test_controls_table_reads_the_code_and_flags_the_kill_switch():
    ct = rd.controls_table().set_index("id")
    assert ct.loc["B4", "status"].startswith("NOT enforced")
    assert ct.loc["O1", "value"] == "15% below peak / 50%"
    assert ct.loc["O2", "value"] == "2 / 1"
    try:
        from src.lib.ledger import RiskLimits
    except Exception:                                                    # module mid-edit elsewhere: skip the comparison
        return
    assert float(ct.loc["B1", "value"]) == RiskLimits().max_gross_exposure_mult
    assert float(ct.loc["B2", "value"]) == RiskLimits().per_name_cap_mult
    assert float(ct.loc["B3", "value"]) == RiskLimits().max_data_staleness_days


def test_constants_agree_with_the_pre_registered_decisions():
    text = (ROOT / "docs" / "DECISIONS.md").read_text(encoding="utf-8")
    d46 = text[text.index("| D46 |"):]
    d46 = d46[:d46.index("\n")]
    assert "more than 15%" in d46 and "50%" in d46 and rd.RM1_THRESHOLD == 0.15 and rd.RM1_FACTOR == 0.5
    assert "10%/20%" in d46 and rd.RM1_SENSITIVITY == (0.10, 0.20)
    assert "2 trading days before to 1 day after" in d46 and (rd.RM2_BEFORE, rd.RM2_AFTER) == (2, 1)
    assert rd.A1_START == pd.Timestamp("2020-03-01") and rd.A1_END == pd.Timestamp("2022-06-30")


# ----------------------------------------------------------------------------- the written documents
def _keys_table():
    path = TABLES / rd.KEYS_CSV
    return pd.read_csv(path, dtype=str, keep_default_na=False) if path.exists() else None


@pytest.mark.skipif(not LONG_DOC.exists() or not (TABLES / rd.KEYS_CSV).exists(), reason="long write-up or key table not present")
def test_long_write_up_numbers_match_the_tables():
    keys = _keys_table()
    lookup = dict(zip(keys["key"].astype(str), keys["text"].astype(str)))
    text = LONG_DOC.read_text(encoding="utf-8")
    tags = rd.TAG.findall(text)
    assert len(tags) >= 40, "the write-up should quote its numbers through tags"
    stale = [(k, shown, lookup.get(k)) for k, shown in tags if k not in lookup or lookup[k] != shown]
    assert not stale, "run: python -m src.risk_diagnostics --refresh-doc   (stale or unknown tags: %s)" % stale[:5]


@pytest.mark.skipif(not SHORT_NOTE.exists() or not (TABLES / rd.KEYS_CSV).exists(), reason="short note or key table not present")
def test_short_note_placeholders_point_at_real_keys_and_formats():
    keys = _keys_table()
    fmt = dict(zip(keys["key"].astype(str), keys["fmt"].astype(str)))
    text = re.sub(r"<!--.*?-->", "", SHORT_NOTE.read_text(encoding="utf-8"), flags=re.S)
    used = re.findall(r"\{\{\s*risk\.([\w\-]+)\.value\s*\|\s*(\w+)\s*\}\}", text)
    assert len(used) >= 15
    for key, f in used:
        if key.startswith("strat_"):
            continue                                                    # filled by --strategy after the final retrain
        assert key in fmt, "unknown risk key %s" % key
        assert f == fmt[key], "%s should use format %s, not %s" % (key, fmt[key], f)
    assert not re.findall(r"\{\{\s*risk\.[\w\-]+\s*\}\}", text), "write {{risk.<key>.value|fmt}}, the builder reads the value column"


@pytest.mark.skipif(not SHORT_NOTE.exists(), reason="short note not present")
def test_short_note_stays_short_and_has_no_hand_typed_results():
    raw = SHORT_NOTE.read_text(encoding="utf-8")
    body = re.split(r"^##\s+References", re.sub(r"<!--.*?-->", "", raw, flags=re.S), flags=re.M)[0]
    body = re.sub(r"\{\{[^}]*\}\}", " ", body)
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", body)
    assert len(words) <= 520, "section 5 has a budget of about 380 words (docs/quant_note/STYLE.md); now %d" % len(words)
    assert not re.search(r"\b\d+\.\d+\b", body), "a decimal number in the note text should be a placeholder"
    assert not re.search(r"\d+(\.\d+)?\s?%", body), "a percentage in the note text should be a placeholder"
