"""
test_engine_accounting.py -- adversarial P&L ACCOUNTING tests for src/lib/engine.run_trades.

Every expected number here is computed BY HAND from tiny, hand-typed price tables (plain Python
arithmetic on dicts -- never PriceStore/CostModel/engine helpers), then compared to run_trades()
to 1e-9. The fixture is pure synthetic data (PriceStore(daily=..., minute={...})), so nothing on
disk is read.

What is covered (see notes/ENGINE_SPEC.md "Accounting (must be exactly this...)"):
  long weight +1, short weight -1.5, weight cap (size_from_z), dollar hedge, beta hedge,
  intraday 1-minute entry fill vs daily_open fallback, dividends (adj_close vs unadjusted close),
  overlapping trades, hold_days rule, close_on rolling to the next session, exit_before_entry
  skip, universe_filter (LVS never, CZR after 2026-02-25) and basket re-weighting, holdout guard,
  and the daily table (gross/cost/net pnl, returns, exposure, zero rows when flat).

Interpretations picked where ENGINE_SPEC.md is silent (documented, not asserted as "the" truth):
  - exit-side cost and borrow are charged on the ENTRY leg notional (not the drifted value at d1).
  - the universe_filter is evaluated with the info_ts date.
"""
import math
import statistics

import pandas as pd
import pytest

from src.config import CZR_LAST_DAY, TZ
from src.lib.costs import CostModel
from src.lib.engine import LegSpec, Trade, run_trades
from src.lib.prices import PriceStore
from src.lib.signals import size_from_z

TOL = 1e-9

# ------------------------------------------------------------------------------------------------
# Hand-typed fixture: 10 consecutive NYSE sessions (Mon 2024-02-26 .. Fri 2024-03-08).
# H1..H4 are pre-entry history (for sigma/ADV/beta); D0 = Fri 2024-03-01 is the usual entry day,
# then the weekend, then D1 = Mon 2024-03-04 ...
# ------------------------------------------------------------------------------------------------
DAYS = [pd.Timestamp(x) for x in [
    "2024-02-26", "2024-02-27", "2024-02-28", "2024-02-29",            # H1..H4
    "2024-03-01", "2024-03-04", "2024-03-05", "2024-03-06",            # D0..D3
    "2024-03-07", "2024-03-08",                                        # D4..D5
]]
H1, H2, H3, H4, D0, D1, D2, D3, D4, D5 = DAYS

CLOSES = {
    "MGM":  [40.0, 41.0, 40.5, 42.0, 43.0, 44.0, 43.5, 45.0, 44.2, 46.0],
    "WYNN": [100.0, 102.0, 101.0, 103.0, 105.0, 103.0, 106.0, 107.0, 108.5, 107.3],
    "RRR":  [50.0, 49.0, 51.0, 50.0, 51.0, 52.0, 51.5, 53.0, 52.2, 52.9],
    "BYD":  [60.0, 61.0, 60.0, 62.0, 61.5, 63.0, 62.0, 64.0, 63.3, 65.1],
    "SPY":  [500.0, 505.0, 502.0, 508.0, 510.0, 512.0, 508.0, 515.0, 517.0, 514.0],
    "CZR":  [38.0, 39.0, 38.5, 39.5, 40.0, 41.0, 40.2, 41.5, 42.0, 41.1],
    "LVS":  [52.0, 53.0, 52.5, 54.0, 55.0, 54.4, 56.0, 55.1, 57.0, 56.6],
}
# dollar volume on day i = base * (i + 1)   -> ADV over H1..H4 = base * 2.5
DV_BASE = {"MGM": 1e8, "WYNN": 8e7, "RRR": 3e7, "BYD": 4e7, "SPY": 2e10, "CZR": 5e7, "LVS": 6e7}


def make_raw(days, closes, adj=None, dv_base=DV_BASE):
    """raw[sym][date] = {open, close, adj, dv}. open = previous close + 0.5 (first day: = close)."""
    raw = {}
    for sym, cl in closes.items():
        raw[sym] = {}
        for i, d in enumerate(days):
            op = cl[i] if i == 0 else cl[i - 1] + 0.5
            a = cl[i] if adj is None or sym not in adj else adj[sym][i]
            raw[sym][d] = {"open": op, "close": cl[i], "adj": a, "dv": dv_base[sym] * (i + 1)}
    return raw


def raw_to_df(raw):
    rows = []
    for sym, by_day in raw.items():
        for d, r in by_day.items():
            rows.append({"date": d, "ticker": sym, "open": r["open"], "high": r["close"], "low": r["close"],
                         "close": r["close"], "adj_close": r["adj"], "volume": r["dv"] / r["close"],
                         "dollar_volume": r["dv"]})
    return pd.DataFrame(rows)


RAW = make_raw(DAYS, CLOSES)


def store(raw=RAW, minute=None):
    # minute={} (never None) so PriceStore cannot lazily read the real parquet files.
    return PriceStore(daily=raw_to_df(raw), minute=minute if minute is not None else {})


def et(s):
    return pd.Timestamp(s, tz=TZ)


# Non-default cost parameters so a hard-coded default inside the engine would be caught.
CP = dict(fee_bps=1.5, hs={"MGM": 2.0, "WYNN": 2.5}, hs_default=3.0, mult=2.0, k=1.0, borrow=0.02)


def cost_model():
    return CostModel(fee_bps=CP["fee_bps"], half_spread_bps=dict(CP["hs"]), default_half_spread_bps=CP["hs_default"],
                     spread_mult=CP["mult"], impact_k=CP["k"], borrow_annual=CP["borrow"])


# ------------------------------------------------------------------------------------------------
# Independent hand-reference helpers (plain arithmetic on the raw dicts)
# ------------------------------------------------------------------------------------------------
def ref_sigma_adv(raw, sym, d0, lookback=60):
    """sigma = stdev(ddof=1) of adj-close returns, ADV = mean dollar volume, last `lookback` sessions < d0."""
    dates = sorted(d for d in raw[sym] if d < d0)
    adj = [raw[sym][d]["adj"] for d in dates]
    rets = [None] + [adj[i] / adj[i - 1] - 1 for i in range(1, len(adj))]
    rets = [r for r in rets[-lookback:] if r is not None]
    dvs = [raw[sym][d]["dv"] for d in dates][-lookback:]
    return statistics.stdev(rets), sum(dvs) / len(dvs)


def ref_side_frac(raw, sym, notional, d0):
    sigma, adv = ref_sigma_adv(raw, sym, d0)
    hs = CP["hs"].get(sym, CP["hs_default"])
    return CP["fee_bps"] * 1e-4 + CP["mult"] * hs * 1e-4 + CP["k"] * sigma * math.sqrt(notional / adv)


def ref_leg_pnls(raw, sym, d0, d1, fill, directional):
    """{day: dollar pnl}. d0: close_unadj/fill; later days: adj ratio on the drifted value."""
    days = [d for d in sorted(raw[sym]) if d0 <= d <= d1]
    out, value, prev = {}, directional, None
    for d in days:
        r = raw[sym][d]["close"] / fill - 1 if d == d0 else raw[sym][d]["adj"] / raw[sym][prev]["adj"] - 1
        out[d] = value * r
        value = value * (1 + r)
        prev = d
    return out


def ref_beta(raw, ysyms, xsyms, d0):
    """OLS beta (ddof=1) of the EW return of ysyms on the EW return of xsyms, dates strictly < d0."""
    dates = sorted(d for d in raw[ysyms[0]] if d < d0)

    def ew(syms):
        return [sum(raw[s][dates[i]]["adj"] / raw[s][dates[i - 1]]["adj"] - 1 for s in syms) / len(syms)
                for i in range(1, len(dates))]
    y, x = ew(ysyms), ew(xsyms)
    my, mx = sum(y) / len(y), sum(x) / len(x)
    cov = sum((a - my) * (b - mx) for a, b in zip(y, x)) / (len(y) - 1)
    var = sum((b - mx) ** 2 for b in x) / (len(x) - 1)
    return cov / var


def ref_trade(raw, basket, hedge, weight, d0, d1, fills, hedge_ratio=1.0, base=1_000_000.0, with_costs=True):
    """Full hand reference of one trade. Returns dict with per-day gross/cost and per-trade returns."""
    notional = {s: weight * base / len(basket) for s in basket}
    for s in hedge:
        notional[s] = -weight * hedge_ratio * base / len(hedge)
    gross_by_day, cost_by_day = {}, {}
    basket_pnl = hedge_pnl = total_cost = 0.0
    for s, n in notional.items():
        pnls = ref_leg_pnls(raw, s, d0, d1, fills[s], n)
        for d, p in pnls.items():
            gross_by_day[d] = gross_by_day.get(d, 0.0) + p
        if s in basket:
            basket_pnl += sum(pnls.values())
        else:
            hedge_pnl += sum(pnls.values())
        if with_costs:
            side = ref_side_frac(raw, s, abs(n), d0) * abs(n)
            cost_by_day[d0] = cost_by_day.get(d0, 0.0) + side
            cost_by_day[d1] = cost_by_day.get(d1, 0.0) + side
            total_cost += 2 * side
            if n < 0:
                borrow = abs(n) * CP["borrow"] * (d1 - d0).days / 365.0
                cost_by_day[d1] += borrow
                total_cost += borrow
    bt = abs(weight) * base
    return dict(gross_by_day=gross_by_day, cost_by_day=cost_by_day,
                gross_ret=(basket_pnl + hedge_pnl) / bt, cost_ret=-total_cost / bt,
                net_ret=(basket_pnl + hedge_pnl - total_cost) / bt,
                basket_ret=basket_pnl / bt, hedge_ret=hedge_pnl / bt)


def open_fills(raw, syms, d):
    return {s: raw[s][d]["open"] for s in syms}


def assert_trade_row(row, ref):
    for k in ("gross_ret", "cost_ret", "net_ret", "basket_ret", "hedge_ret"):
        assert row[k] == pytest.approx(ref[k], abs=TOL), k


def assert_daily(daily, gross_by_day, cost_by_day, exposure_by_day, base=1_000_000.0):
    for d in daily.index:
        g = gross_by_day.get(d, 0.0)
        c = -cost_by_day.get(d, 0.0)
        assert daily.loc[d, "gross_pnl"] == pytest.approx(g, abs=TOL), ("gross_pnl", d)
        assert daily.loc[d, "cost_pnl"] == pytest.approx(c, abs=TOL), ("cost_pnl", d)
        assert daily.loc[d, "net_pnl"] == pytest.approx(g + c, abs=TOL), ("net_pnl", d)
        assert daily.loc[d, "gross_ret"] == pytest.approx(g / base, abs=TOL), ("gross_ret", d)
        assert daily.loc[d, "net_ret"] == pytest.approx((g + c) / base, abs=TOL), ("net_ret", d)
        assert daily.loc[d, "exposure"] == pytest.approx(exposure_by_day.get(d, 0.0), abs=TOL), ("exposure", d)


# ------------------------------------------------------------------------------------------------
# Fixture sanity
# ------------------------------------------------------------------------------------------------
def test_fixture_days_are_consecutive_nyse_sessions():
    from src.lib.calendar import trading_days
    assert list(trading_days(DAYS[0], DAYS[-1])) == DAYS


# ------------------------------------------------------------------------------------------------
# 1) long weight +1, single name, no hedge, zero cost -- fully literal arithmetic
# ------------------------------------------------------------------------------------------------
def test_long_weight_plus1_literal():
    legs = LegSpec(long_basket=["MGM"], hedge=[], hedge_mode="none")
    tr = Trade("A", "2024-01", et("2024-03-01 08:00"), ("hold_days", 2), 1.0)
    res = run_trades([tr], legs, store(), CostModel.zero(), base_notional=1_000_000.0)
    row = res.trades.iloc[0]
    # fill = MGM daily open on Fri 2024-03-01 = prev close 42.0 + 0.5 = 42.5; exit close Tue 03-05 = 43.5
    assert row["skipped_reason"] == ""
    assert row["fill_source"] == "daily_open"
    assert row["d0"] == D0 and row["d1"] == D2
    assert row["gross_ret"] == pytest.approx(43.5 / 42.5 - 1, abs=TOL)
    assert row["cost_ret"] == pytest.approx(0.0, abs=TOL)
    day0 = 1e6 * (43.0 / 42.5 - 1)
    day1 = 1e6 * (43.0 / 42.5) * (44.0 / 43.0 - 1)
    day2 = 1e6 * (44.0 / 42.5) * (43.5 / 44.0 - 1)
    d = res.daily
    assert list(d.index) == [D0, D1, D2]
    assert d.loc[D0, "gross_pnl"] == pytest.approx(day0, abs=TOL)
    assert d.loc[D1, "gross_pnl"] == pytest.approx(day1, abs=TOL)
    assert d.loc[D2, "gross_pnl"] == pytest.approx(day2, abs=TOL)
    assert d["gross_pnl"].sum() == pytest.approx(1e6 * (43.5 / 42.5 - 1), abs=1e-6)
    assert (d["exposure"] == 1.0).all()


def test_long_weight_plus1_literal_with_costs():
    """Same trade with costs; every cost term typed out by hand."""
    legs = LegSpec(long_basket=["MGM"], hedge=[], hedge_mode="none")
    tr = Trade("A", "2024-01", et("2024-03-01 08:00"), ("hold_days", 2), 1.0)
    res = run_trades([tr], legs, store(), cost_model(), base_notional=1_000_000.0)
    row = res.trades.iloc[0]
    r = [41 / 40 - 1, 40.5 / 41 - 1, 42 / 40.5 - 1]           # MGM returns H2..H4
    m = sum(r) / 3
    sigma = math.sqrt(sum((x - m) ** 2 for x in r) / 2)
    adv = 1e8 * (1 + 2 + 3 + 4) / 4
    frac = 1.5e-4 + 2.0 * 2.0e-4 + 1.0 * sigma * math.sqrt(1e6 / adv)
    cost = 2 * frac * 1e6                                    # entry + exit, long -> no borrow
    assert row["cost_ret"] == pytest.approx(-cost / 1e6, abs=TOL)
    assert row["net_ret"] == pytest.approx(43.5 / 42.5 - 1 - cost / 1e6, abs=TOL)
    assert res.daily.loc[D0, "cost_pnl"] == pytest.approx(-frac * 1e6, abs=TOL)
    assert res.daily.loc[D1, "cost_pnl"] == pytest.approx(0.0, abs=TOL)
    assert res.daily.loc[D2, "cost_pnl"] == pytest.approx(-frac * 1e6, abs=TOL)


# ------------------------------------------------------------------------------------------------
# 2) dollar hedge, weight +1, two-name basket, full costs
# ------------------------------------------------------------------------------------------------
def test_dollar_hedge_weight_plus1_with_costs():
    legs = LegSpec(long_basket=["MGM", "WYNN"], hedge=["RRR", "BYD"], hedge_mode="dollar")
    tr = Trade("A", "2024-01", et("2024-03-01 08:00"), ("hold_days", 3), 1.0)
    res = run_trades([tr], legs, store(), cost_model())
    row = res.trades.iloc[0]
    syms = ["MGM", "WYNN", "RRR", "BYD"]
    ref = ref_trade(RAW, ["MGM", "WYNN"], ["RRR", "BYD"], 1.0, D0, D3, open_fills(RAW, syms, D0))
    assert row["d1"] == D3
    assert row["hedge_ratio"] == pytest.approx(1.0)
    assert_trade_row(row, ref)
    assert_daily(res.daily, ref["gross_by_day"], ref["cost_by_day"], {d: 1.0 for d in (D0, D1, D2, D3)})
    # borrow on the two $500k hedge shorts for 5 calendar days (Fri -> Wed) is part of the D3 cost
    borrow = 2 * 500_000 * 0.02 * 5 / 365
    assert borrow > 0 and ref["cost_by_day"][D3] > ref["cost_by_day"][D0]


# ------------------------------------------------------------------------------------------------
# 3) short weight -1.5: basket legs SHORT (pay borrow), hedge legs LONG (no borrow)
# ------------------------------------------------------------------------------------------------
def test_short_weight_minus_1p5_dollar_hedge():
    legs = LegSpec(long_basket=["MGM", "WYNN"], hedge=["RRR", "BYD"], hedge_mode="dollar")
    tr = Trade("A", "2024-01", et("2024-03-01 08:00"), ("hold_days", 2), -1.5)
    res = run_trades([tr], legs, store(), cost_model())
    row = res.trades.iloc[0]
    syms = ["MGM", "WYNN", "RRR", "BYD"]
    ref = ref_trade(RAW, ["MGM", "WYNN"], ["RRR", "BYD"], -1.5, D0, D2, open_fills(RAW, syms, D0))
    assert_trade_row(row, ref)
    assert_daily(res.daily, ref["gross_by_day"], ref["cost_by_day"], {d: 1.5 for d in (D0, D1, D2)})
    # literal spot-check of the MGM short leg: -$750k * (43.5/42.5 - 1)
    mgm = -750_000 * (43.5 / 42.5 - 1)
    wynn = -750_000 * (106.0 / 103.5 - 1)
    assert row["basket_ret"] == pytest.approx((mgm + wynn) / 1.5e6, abs=TOL)
    # borrow: two $750k basket shorts, Fri->Tue = 4 calendar days; hedge legs are long -> none
    borrow = 2 * 750_000 * 0.02 * 4 / 365
    sides = sum(ref_side_frac(RAW, s, 750_000, D0) * 750_000 * 2 for s in syms)
    assert row["cost_ret"] == pytest.approx(-(sides + borrow) / 1.5e6, abs=TOL)


# ------------------------------------------------------------------------------------------------
# 4) weight cap via size_from_z; returns are per-unit, dollars scale, impact scales with sqrt
# ------------------------------------------------------------------------------------------------
def test_weight_cap_from_size_from_z():
    w = size_from_z(3.7, cap=2.0)
    assert w == 2.0
    legs = LegSpec(long_basket=["MGM", "WYNN"], hedge=["SPY"], hedge_mode="dollar")
    tr2 = Trade("A", "2024-01", et("2024-03-01 08:00"), ("hold_days", 2), w)
    res = run_trades([tr2], legs, store(), cost_model())
    row = res.trades.iloc[0]
    ref = ref_trade(RAW, ["MGM", "WYNN"], ["SPY"], 2.0, D0, D2, open_fills(RAW, ["MGM", "WYNN", "SPY"], D0))
    assert_trade_row(row, ref)
    assert_daily(res.daily, ref["gross_by_day"], ref["cost_by_day"], {d: 2.0 for d in (D0, D1, D2)})
    # gross per-unit return is identical to weight 1; the cost per unit is NOT (impact ~ sqrt(notional))
    ref1 = ref_trade(RAW, ["MGM", "WYNN"], ["SPY"], 1.0, D0, D2, open_fills(RAW, ["MGM", "WYNN", "SPY"], D0))
    assert row["gross_ret"] == pytest.approx(ref1["gross_ret"], abs=TOL)
    assert row["cost_ret"] < ref1["cost_ret"]
    # OWNER DECISION #5 (notes/ENGINE_SPEC.md "OWNER DECISIONS"): a NaN z sizes to 0 -> that is not
    # a trade at all any more (owner, verbatim: "if its 0 weight why is it a trade") -- run_trades
    # skips it with skipped_reason="zero_weight" instead of recording a flat, zero-P&L row.
    tr0 = Trade("A", "2024-02", et("2024-03-01 08:00"), ("hold_days", 2), size_from_z(float("nan")))
    res0 = run_trades([tr0], legs, store(), cost_model())
    assert res0.trades.iloc[0]["skipped_reason"] == "zero_weight"
    assert pd.isna(res0.trades.iloc[0]["net_ret"])
    assert len(res0.daily) == 0


# ------------------------------------------------------------------------------------------------
# 5) beta hedge (single hedge name and EW basket), beta from sessions strictly before d0
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("basket", [["MGM"], ["MGM", "WYNN"]])
def test_beta_hedge(basket):
    legs = LegSpec(long_basket=basket, hedge=["SPY"], hedge_mode="beta")
    tr = Trade("A", "2024-01", et("2024-03-01 08:00"), ("hold_days", 2), 1.0)
    res = run_trades([tr], legs, store(), cost_model())
    row = res.trades.iloc[0]
    beta = ref_beta(RAW, basket, ["SPY"], D0)
    assert row["hedge_ratio"] == pytest.approx(beta, abs=TOL)
    ref = ref_trade(RAW, basket, ["SPY"], 1.0, D0, D2, open_fills(RAW, basket + ["SPY"], D0), hedge_ratio=beta)
    assert_trade_row(row, ref)
    assert_daily(res.daily, ref["gross_by_day"], ref["cost_by_day"], {d: 1.0 for d in (D0, D1, D2)})


def test_beta_hedge_uses_only_pre_entry_returns():
    """Changing prices ON/AFTER d0 must not change the beta (no look-ahead)."""
    closes = {k: list(v) for k, v in CLOSES.items()}
    closes["SPY"][4:] = [600.0, 300.0, 650.0, 200.0, 700.0, 100.0]
    raw2 = make_raw(DAYS, closes)
    legs = LegSpec(long_basket=["MGM"], hedge=["SPY"], hedge_mode="beta")
    tr = Trade("A", "2024-01", et("2024-03-01 08:00"), ("hold_days", 2), 1.0)
    r1 = run_trades([tr], legs, store(), CostModel.zero()).trades.iloc[0]["hedge_ratio"]
    r2 = run_trades([tr], legs, store(raw2), CostModel.zero()).trades.iloc[0]["hedge_ratio"]
    assert r1 == pytest.approx(r2, abs=TOL)


# ------------------------------------------------------------------------------------------------
# 6) intraday 1-minute entry fill vs daily_open fallback
# ------------------------------------------------------------------------------------------------
def minute_bars(sym, day, start="09:30", n=61, base=42.5, step=0.01):
    ts = pd.date_range(et(f"{day.date()} {start}"), periods=n, freq="1min")
    opens = [base + step * i for i in range(n)]
    return pd.DataFrame({"ts": ts, "open": opens, "high": opens, "low": opens, "close": opens,
                         "volume": 1000, "rth": True})


def test_intraday_1m_entry_fill():
    minute = {"MGM": minute_bars("MGM", D0)}           # 09:30 .. 10:30 on D0, open = 42.5 + 0.01*i
    legs = LegSpec(long_basket=["MGM"], hedge=[], hedge_mode="none")
    tr = Trade("A", "2024-01", et("2024-03-01 10:00:30"), ("hold_days", 1), 1.0)
    res = run_trades([tr], legs, store(minute=minute), CostModel.zero())
    row = res.trades.iloc[0]
    fill = 42.5 + 0.01 * 31                             # first bar with open time >= 10:00:30 is 10:01
    assert row["fill_source"] == "1m"
    assert row["entry_ts"] == et("2024-03-01 10:01")
    assert row["d0"] == D0 and row["d1"] == D1
    assert row["gross_ret"] == pytest.approx(44.0 / fill - 1, abs=TOL)
    assert res.daily.loc[D0, "gross_pnl"] == pytest.approx(1e6 * (43.0 / fill - 1), abs=TOL)
    assert res.daily.loc[D1, "gross_pnl"] == pytest.approx(1e6 * (43.0 / fill) * (44.0 / 43.0 - 1), abs=TOL)


def test_after_close_info_rolls_to_next_session_open_both_sources():
    """info at 17:00 Fri -> fill Mon 09:30, both legs sharing a 1m bar there (OWNER DECISION #1:
    MGM and WYNN must share the same (fill_ts, source); a mismatched source like 'MGM via 1m, WYNN
    via daily-open' -- even landing on the identical timestamp -- voids the trade instead)."""
    minute = {"MGM": minute_bars("MGM", D1, base=44.1), "WYNN": minute_bars("WYNN", D1, base=105.5)}
    legs = LegSpec(long_basket=["MGM", "WYNN"], hedge=[], hedge_mode="none")
    tr = Trade("A", "2024-01", et("2024-03-01 17:00"), ("hold_days", 1), 1.0)
    res = run_trades([tr], legs, store(minute=minute), CostModel.zero())
    row = res.trades.iloc[0]
    assert row["fill_source"] == "1m" and row["d0"] == D1 and row["d1"] == D2
    mgm = 500_000 * (43.5 / 44.1 - 1)                    # 1m fill 44.1, exit close Tue 43.5
    wynn = 500_000 * (106.0 / 105.5 - 1)                 # 1m fill 105.5 (== what the daily open would be)
    assert row["gross_ret"] == pytest.approx((mgm + wynn) / 1e6, abs=TOL)


def test_minute_gap_over_30min_falls_back_to_daily_open():
    """MGM has bars only from 11:00 on D0; info at 10:00 -> gap 60min > 30 -> daily_open source."""
    minute = {"MGM": minute_bars("MGM", D0, start="11:00", n=10, base=43.9)}
    legs = LegSpec(long_basket=["MGM"], hedge=[], hedge_mode="none")
    tr = Trade("A", "2024-01", et("2024-03-01 10:00"), ("hold_days", 1), 1.0)
    res = run_trades([tr], legs, store(minute=minute), CostModel.zero())
    row = res.trades.iloc[0]
    assert row["fill_source"] == "daily_open"
    # whatever daily open it uses, the fill can never be stamped BEFORE the information is public
    assert row["entry_ts"] >= tr.info_ts, (
        f"look-ahead: filled at {row['entry_ts']} for info released at {tr.info_ts}")


def test_no_minute_data_intraday_info_never_fills_before_info_ts():
    """Hedge leg without minute data, info during RTH: fallback must not use that morning's 09:30 open."""
    minute = {"MGM": minute_bars("MGM", D0, start="13:00", n=60, base=43.0)}
    legs = LegSpec(long_basket=["MGM"], hedge=["SPY"], hedge_mode="dollar")
    tr = Trade("A", "2024-01", et("2024-03-01 13:15"), ("hold_days", 1), 1.0)
    st = store(minute=minute)
    px, fill_ts, src = st.entry_price("SPY", tr.info_ts)
    assert fill_ts >= tr.info_ts, (
        f"look-ahead: SPY fallback filled at {fill_ts} (open {px}) for info at {tr.info_ts}")


# ------------------------------------------------------------------------------------------------
# 7) dividends: adj_close drives d0+1..d1, unadjusted close/fill drives day d0
# ------------------------------------------------------------------------------------------------
def dividend_raw():
    """WYNN pays $1.00, ex-date D2 (Tue 03-05). Back-adjusted adj_close = close * f before D2."""
    f = 1 - 1.0 / CLOSES["WYNN"][5]                      # 1 - div / close on the day before ex-date
    adj = {"WYNN": [c * f if i < 6 else c for i, c in enumerate(CLOSES["WYNN"])]}
    return make_raw(DAYS, CLOSES, adj=adj), f


@pytest.mark.parametrize("weight", [1.0, -1.0])
def test_dividend_adjclose_drift(weight):
    raw, f = dividend_raw()
    legs = LegSpec(long_basket=["WYNN"], hedge=[], hedge_mode="none")
    tr = Trade("A", "2024-01", et("2024-03-01 08:00"), ("hold_days", 3), weight)
    res = run_trades([tr], legs, store(raw), CostModel.zero())
    row = res.trades.iloc[0]
    fill = 103.5                                          # D0 open = 103.0 + 0.5 (unadjusted)
    # total return includes the dividend: (105/103.5) * (103/105) * (106/(103 f)) * (107/106) = 107/(103.5 f)
    expected = 107.0 / (103.5 * f) - 1
    assert row["gross_ret"] == pytest.approx(weight * expected / abs(weight), abs=TOL)
    # sanity: the unadjusted (price-only) return would be different
    assert abs(expected - (107.0 / 103.5 - 1)) > 1e-3
    n = weight * 1e6
    v0 = n
    p0 = v0 * (105.0 / fill - 1); v1 = v0 * 105.0 / fill               # day d0 uses UNADJUSTED close / fill
    p1 = v1 * (103.0 / 105.0 - 1); v2 = v1 * 103.0 / 105.0             # (adj ratio == unadj ratio here)
    p2 = v2 * (106.0 / (103.0 * f) - 1); v3 = v2 * 106.0 / (103.0 * f)  # ex-date: dividend in adj ratio
    p3 = v3 * (107.0 / 106.0 - 1)
    for d, p in zip((D0, D1, D2, D3), (p0, p1, p2, p3)):
        assert res.daily.loc[d, "gross_pnl"] == pytest.approx(p, abs=TOL), d


def test_day0_uses_unadjusted_close_not_adj_close():
    """A back-adjusted series (later dividend) has adj != close on d0; day-0 P&L must use close/fill."""
    f = 0.97
    adj = {"MGM": [c * f for c in CLOSES["MGM"]]}        # constant factor -> adj ratios == close ratios
    raw = make_raw(DAYS, CLOSES, adj=adj)
    legs = LegSpec(long_basket=["MGM"], hedge=[], hedge_mode="none")
    tr = Trade("A", "2024-01", et("2024-03-01 08:00"), ("hold_days", 1), 1.0)
    res = run_trades([tr], legs, store(raw), CostModel.zero())
    assert res.daily.loc[D0, "gross_pnl"] == pytest.approx(1e6 * (43.0 / 42.5 - 1), abs=TOL)
    assert res.trades.iloc[0]["gross_ret"] == pytest.approx(44.0 / 42.5 - 1, abs=TOL)


# ------------------------------------------------------------------------------------------------
# 8) exit rules: hold_days, close_on rolling over a weekend, exit_before_entry skip
# ------------------------------------------------------------------------------------------------
def test_close_on_weekend_rolls_to_monday_and_borrow_uses_calendar_days():
    legs = LegSpec(long_basket=["MGM"], hedge=["RRR"], hedge_mode="dollar")
    tr = Trade("A", "2024-01", et("2024-03-01 08:00"), ("close_on", pd.Timestamp("2024-03-02")), 1.0)
    res = run_trades([tr], legs, store(), cost_model())
    row = res.trades.iloc[0]
    assert row["d1"] == D1                                 # Sat 03-02 -> Mon 03-04
    ref = ref_trade(RAW, ["MGM"], ["RRR"], 1.0, D0, D1, open_fills(RAW, ["MGM", "RRR"], D0))
    assert_trade_row(row, ref)
    # Fri -> Mon = 3 calendar days of borrow on the $1M RRR short
    borrow = 1e6 * 0.02 * 3 / 365
    exit_side = ref_side_frac(RAW, "MGM", 1e6, D0) * 1e6 + ref_side_frac(RAW, "RRR", 1e6, D0) * 1e6
    assert res.daily.loc[D1, "cost_pnl"] == pytest.approx(-(exit_side + borrow), abs=TOL)
    assert list(res.daily.index) == [D0, D1]


def test_hold_days_counts_sessions_not_calendar_days():
    legs = LegSpec(long_basket=["MGM"], hedge=[], hedge_mode="none")
    tr = Trade("A", "2024-01", et("2024-03-01 08:00"), ("hold_days", 4), 1.0)
    row = run_trades([tr], legs, store(), CostModel.zero()).trades.iloc[0]
    assert row["d1"] == D4                                  # Fri + 4 sessions = Thu 03-07
    assert row["gross_ret"] == pytest.approx(44.2 / 42.5 - 1, abs=TOL)


@pytest.mark.parametrize("exit_rule", [("close_on", pd.Timestamp("2024-03-01")),
                                       ("close_on", pd.Timestamp("2024-02-28")),
                                       ("close_on", pd.Timestamp("2024-03-02"))])
def test_exit_before_entry_skipped(exit_rule):
    """info after Fri close -> d0 = Mon; close_on Fri/earlier/Sat->Mon are all <= d0 -> skipped."""
    legs = LegSpec(long_basket=["MGM"], hedge=["RRR"], hedge_mode="dollar")
    bad = Trade("A", "2024-01", et("2024-03-01 17:00"), exit_rule, 1.0)
    good = Trade("A", "2024-02", et("2024-03-05 08:00"), ("hold_days", 1), 1.0)
    res = run_trades([bad, good], legs, store(), cost_model())
    t = res.trades.set_index("signal_month")
    assert t.loc["2024-01", "skipped_reason"] == "exit_before_entry"
    assert pd.isna(t.loc["2024-01", "net_ret"])
    # the skipped trade contributes nothing: daily only spans the good trade (D2..D3)
    assert list(res.daily.index) == [D2, D3]
    ref = ref_trade(RAW, ["MGM"], ["RRR"], 1.0, D2, D3, open_fills(RAW, ["MGM", "RRR"], D2))
    assert_daily(res.daily, ref["gross_by_day"], ref["cost_by_day"], {D2: 1.0, D3: 1.0})


# ------------------------------------------------------------------------------------------------
# 9) overlapping trades add; flat sessions in between are zero rows
# ------------------------------------------------------------------------------------------------
def test_overlapping_trades_add_and_flat_days_are_zero():
    legs = LegSpec(long_basket=["MGM", "WYNN"], hedge=["RRR", "BYD"], hedge_mode="dollar")
    syms = ["MGM", "WYNN", "RRR", "BYD"]
    t1 = Trade("A", "2024-01", et("2024-03-01 08:00"), ("hold_days", 2), 1.0)          # D0..D2
    t2 = Trade("B", "2024-01", et("2024-03-01 17:00"), ("hold_days", 1), -0.5)         # D1..D2
    t3 = Trade("C", "2024-01", et("2024-03-07 09:00"), ("close_on", "2024-03-08"), 2.0)  # D4..D5
    res = run_trades([t1, t2, t3], legs, store(), cost_model())
    r1 = ref_trade(RAW, ["MGM", "WYNN"], ["RRR", "BYD"], 1.0, D0, D2, open_fills(RAW, syms, D0))
    r2 = ref_trade(RAW, ["MGM", "WYNN"], ["RRR", "BYD"], -0.5, D1, D2, open_fills(RAW, syms, D1))
    r3 = ref_trade(RAW, ["MGM", "WYNN"], ["RRR", "BYD"], 2.0, D4, D5, open_fills(RAW, syms, D4))
    for i, r in enumerate((r1, r2, r3)):
        assert_trade_row(res.trades.iloc[i], r)
    gross, cost = {}, {}
    for r in (r1, r2, r3):
        for d, v in r["gross_by_day"].items():
            gross[d] = gross.get(d, 0.0) + v
        for d, v in r["cost_by_day"].items():
            cost[d] = cost.get(d, 0.0) + v
    expo = {D0: 1.0, D1: 1.5, D2: 1.5, D3: 0.0, D4: 2.0, D5: 2.0}
    assert list(res.daily.index) == [D0, D1, D2, D3, D4, D5]
    assert_daily(res.daily, gross, cost, expo)
    assert res.daily.loc[D3, ["gross_pnl", "cost_pnl", "net_pnl", "exposure"]].abs().sum() == 0.0
    # whole-book reconciliation: sum of daily net pnl == sum over trades of net_ret * |w| * base
    book = sum(res.trades.iloc[i]["net_ret"] * abs(w) * 1e6 for i, w in enumerate((1.0, -0.5, 2.0)))
    assert res.daily["net_pnl"].sum() == pytest.approx(book, abs=1e-6)


# ------------------------------------------------------------------------------------------------
# 10) universe_filter: LVS never; CZR dropped after 2026-02-25; basket re-weights equally
# ------------------------------------------------------------------------------------------------
def vegas_filter(sym, d):
    if sym == "LVS":
        return False
    if sym == "CZR" and pd.Timestamp(d) > pd.Timestamp(CZR_LAST_DAY):
        return False
    return True


def test_universe_filter_drops_lvs_and_reweights_basket():
    legs = LegSpec(long_basket=["MGM", "WYNN", "LVS"], hedge=["RRR", "BYD"], hedge_mode="dollar",
                   universe_filter=vegas_filter)
    tr = Trade("A", "2024-01", et("2024-03-01 08:00"), ("hold_days", 2), 1.0)
    res = run_trades([tr], legs, store(), cost_model())
    syms = ["MGM", "WYNN", "RRR", "BYD"]
    # LVS gone -> MGM/WYNN each $500k (not $333k); hedge still $1M split $500k/$500k
    ref = ref_trade(RAW, ["MGM", "WYNN"], ["RRR", "BYD"], 1.0, D0, D2, open_fills(RAW, syms, D0))
    assert_trade_row(res.trades.iloc[0], ref)
    assert_daily(res.daily, ref["gross_by_day"], ref["cost_by_day"], {d: 1.0 for d in (D0, D1, D2)})


DAYS26 = [pd.Timestamp(x) for x in ["2026-02-18", "2026-02-19", "2026-02-20", "2026-02-23", "2026-02-24",
                                    "2026-02-25", "2026-02-26", "2026-02-27", "2026-03-02", "2026-03-03"]]
RAW26 = make_raw(DAYS26, CLOSES)


def test_universe_filter_czr_cutoff_2026(monkeypatch):
    """Synthetic 2026 prices (holdout era) -> needs RUN_HOLDOUT=1 and sample='holdout'."""
    monkeypatch.setenv("RUN_HOLDOUT", "1")
    legs = LegSpec(long_basket=["MGM", "WYNN", "CZR"], hedge=["RRR", "BYD"], hedge_mode="dollar",
                   universe_filter=vegas_filter)
    before = Trade("A", "2026-01", et("2026-02-24 08:00"), ("hold_days", 1), 1.0)   # d0 = 02-24
    after = Trade("A", "2026-02", et("2026-02-27 08:00"), ("hold_days", 1), 1.0)    # d0 = 02-27
    res = run_trades([before, after], legs, store(RAW26), cost_model(), sample="holdout")
    d24, d25, d27, d02 = DAYS26[4], DAYS26[5], DAYS26[7], DAYS26[8]
    b = ["MGM", "WYNN", "CZR"]
    r_before = ref_trade(RAW26, b, ["RRR", "BYD"], 1.0, d24, d25, open_fills(RAW26, b + ["RRR", "BYD"], d24))
    r_after = ref_trade(RAW26, ["MGM", "WYNN"], ["RRR", "BYD"], 1.0, d27, d02,
                        open_fills(RAW26, ["MGM", "WYNN", "RRR", "BYD"], d27))
    assert_trade_row(res.trades.iloc[0], r_before)   # CZR in at 1/3
    assert_trade_row(res.trades.iloc[1], r_after)    # CZR out, MGM/WYNN at 1/2 each
    # basket weight literal check for the 'after' trade: two $500k longs
    mgm = 500_000 * (RAW26["MGM"][d02]["close"] / RAW26["MGM"][d27]["open"] - 1)
    wynn = 500_000 * (RAW26["WYNN"][d02]["close"] / RAW26["WYNN"][d27]["open"] - 1)
    assert res.trades.iloc[1]["basket_ret"] == pytest.approx((mgm + wynn) / 1e6, abs=TOL)


def test_universe_filter_everything_dropped_is_skipped():
    legs = LegSpec(long_basket=["LVS"], hedge=["SPY"], hedge_mode="dollar", universe_filter=vegas_filter)
    tr = Trade("A", "2024-01", et("2024-03-01 08:00"), ("hold_days", 1), 1.0)
    res = run_trades([tr], legs, store(), cost_model())
    assert res.trades.iloc[0]["skipped_reason"] != ""
    assert len(res.daily) == 0


# ------------------------------------------------------------------------------------------------
# 11) holdout guard
# ------------------------------------------------------------------------------------------------
def holdout_raw():
    days = [pd.Timestamp(x) for x in ["2024-12-20", "2024-12-23", "2024-12-24", "2024-12-26", "2024-12-27",
                                      "2024-12-30", "2024-12-31", "2025-01-02", "2025-01-03", "2025-01-06"]]
    return days, make_raw(days, CLOSES)


def test_holdout_guard(monkeypatch):
    """
    UPDATED (round 3 accounting tester) to OWNER DECISIONS item 6 in notes/ENGINE_SPEC.md (binding,
    supersedes the old "a dev trade whose exit spills into Jan 2025 is allowed to complete" note
    this test used to assert): a trade is DEV only if its WHOLE window (entry fill .. exit close) is
    <= DEV_END. run_trades(sample="dev") must drop (and count, reason "straddles_holdout") a trade
    whose exit session is after DEV_END -- so it contributes NO P&L, and no Jan-2025 price ever
    reaches a dev result.
    """
    monkeypatch.delenv("RUN_HOLDOUT", raising=False)
    days, raw = holdout_raw()
    legs = LegSpec(long_basket=["MGM"], hedge=[], hedge_mode="none")
    in_tr = Trade("A", "2024-10", et("2024-12-20 08:00"), ("hold_days", 2), 1.0)    # 12-20 .. 12-24: pure dev
    dev_tr = Trade("A", "2024-11", et("2024-12-30 08:00"), ("hold_days", 3), 1.0)   # d0 12-30, exits 01-03
    ho_tr = Trade("A", "2024-12", et("2024-12-31 17:00"), ("hold_days", 1), 1.0)    # d0 = 2025-01-02
    for s in ("holdout", "all"):
        with pytest.raises(PermissionError):
            run_trades([in_tr, dev_tr, ho_tr], legs, store(raw), CostModel.zero(), sample=s)
    res = run_trades([in_tr, dev_tr, ho_tr], legs, store(raw), CostModel.zero(), sample="dev")
    t = res.trades.set_index("signal_month")
    # the holdout-entry trade leaves no row at all (unchanged rule)
    assert "2024-12" not in t.index
    # the pure-dev trade is untouched: open 12-20 (= first-day close 40.0) -> close 12-24 (40.5)
    assert t.loc["2024-10", "skipped_reason"] == ""
    assert t.loc["2024-10", "gross_ret"] == pytest.approx(40.5 / 40.0 - 1, abs=TOL)
    # the straddler: either no row, or a counted skip row with reason "straddles_holdout" and no P&L
    if "2024-11" in t.index:
        assert t.loc["2024-11", "skipped_reason"] == "straddles_holdout"
        assert pd.isna(t.loc["2024-11", "gross_ret"])
    # and nothing dated after DEV_END reaches the dev daily table
    assert res.daily.index.max() <= pd.Timestamp("2024-12-31"), list(res.daily.index)
    assert (res.daily["exposure"] <= 1.0).all()


def test_holdout_trade_leaves_no_row_even_when_skipped(monkeypatch):
    """A holdout-entry trade must not appear in a dev result at all, skipped or not."""
    monkeypatch.delenv("RUN_HOLDOUT", raising=False)
    days, raw = holdout_raw()
    legs = LegSpec(long_basket=["MGM"], hedge=[], hedge_mode="none")
    ho_bad = Trade("A", "2024-12", et("2024-12-31 17:00"), ("close_on", "2024-12-31"), 1.0)  # d0 2025-01-02
    res = run_trades([ho_bad], legs, store(raw), CostModel.zero(), sample="dev")
    assert len(res.trades) == 0, res.trades[["d0", "d1", "skipped_reason"]].to_dict("records")


# ================================================================================================
# ROUND 2 (adversarial accounting lens). New cases not covered above:
#   - legs filling on DIFFERENT sessions than the anchor d0 (earlier AND later), with dividends
#   - universe_filter dropping the FIRST basket name (anchor moves) and which date it is fed
#   - negative beta (hedge flips long -> no borrow), beta vs a 2-name EW hedge, beta unavailable
#   - holiday close_on roll, early-close info time, extended-hours (rth=False) bars ignored
#   - fractional weight with a non-default base_notional, unsorted overlapping trades sharing a day
#   - hedge_mode="none" with a non-empty hedge list, dividend on a SHORT leg, hold_days=0
# Expected numbers are again plain arithmetic on the raw dicts (ref_* helpers above are pure
# Python written in this test file, they never call engine/PriceStore/CostModel code).
# ================================================================================================
def leg_ref(raw, sym, start, d1, fill, directional):
    """Hand MTM for one leg that fills on `start`: (pnl_by_day, total)."""
    p = ref_leg_pnls(raw, sym, start, d1, fill, directional)
    return p, sum(p.values())


def add_into(acc, by_day):
    for d, v in by_day.items():
        acc[d] = acc.get(d, 0.0) + v
    return acc


def test_r2_later_filling_hedge_leg_is_a_fill_mismatch():
    """
    OWNER DECISION #1 supersedes the old round-2 expectation here (notes/ENGINE_SPEC.md OWNER
    DECISIONS item (a)): info 13:15 on D0, MGM (anchor) has 1m bars -> would fill D0 13:15. RRR
    (hedge) has NO 1m bars, so its no-look-ahead fallback would be the NEXT session's open (D1) --
    a DIFFERENT day from MGM. That is no longer "RRR's P&L starts on its own later fill day"; it is
    a same-moment-fill mismatch, so the WHOLE trade is voided (skipped_reason='leg_fill_mismatch'),
    with no P&L and no cost at all (not even MGM's).
    """
    minute = {"MGM": minute_bars("MGM", D0, start="13:00", n=60, base=43.0)}
    legs = LegSpec(long_basket=["MGM"], hedge=["RRR"], hedge_mode="dollar")
    tr = Trade("A", "2024-01", et("2024-03-01 13:15"), ("hold_days", 2), 1.0)
    res = run_trades([tr], legs, store(minute=minute), cost_model())
    row = res.trades.iloc[0]
    assert row["skipped_reason"] == "leg_fill_mismatch"
    assert row["d0"] == D0 and row["fill_source"] == "1m"   # anchor's own fill is still recorded
    assert pd.isna(row["net_ret"]) and pd.isna(row["cost_ret"])
    assert len(res.daily) == 0


def wynn_div_on_D1_raw():
    """WYNN goes ex-div $1.00 on D1 (Mon 03-04): adj = close*f for days before D1."""
    f = 1 - 1.0 / CLOSES["WYNN"][4]        # div / close on D0 (day before ex-date)
    adj = {"WYNN": [c * f if i < 5 else c for i, c in enumerate(CLOSES["WYNN"])]}
    return make_raw(DAYS, CLOSES, adj=adj), f


def test_r2_earlier_filling_basket_leg_is_a_fill_mismatch():
    """
    OWNER DECISION #1 supersedes the old round-2 expectation here (mirror image of the case above;
    notes/ENGINE_SPEC.md OWNER DECISIONS item (a)). Info 13:15 on D0. The ANCHOR (first basket name,
    MGM) has no 1m data -> its own no-look-ahead fallback would be D1's open. WYNN (second basket
    name) HAS a 13:15 1m bar on D0 and would fill there -- a DIFFERENT day from the anchor. Round 2
    used to require WYNN be marked from its own earlier fill day (so its D1 ex-dividend wasn't lost);
    now the trade is simply voided instead, so there is no WYNN P&L, dividend or otherwise, to get
    wrong.
    """
    raw, f = wynn_div_on_D1_raw()
    minute = {"WYNN": minute_bars("WYNN", D0, start="13:00", n=60, base=104.0)}
    legs = LegSpec(long_basket=["MGM", "WYNN"], hedge=[], hedge_mode="none")
    tr = Trade("A", "2024-01", et("2024-03-01 13:15"), ("hold_days", 2), 1.0)
    res = run_trades([tr], legs, store(raw, minute=minute), CostModel.zero())
    row = res.trades.iloc[0]
    assert row["skipped_reason"] == "leg_fill_mismatch"
    assert row["d0"] == D1 and row["fill_source"] == "daily_open"   # the anchor's own (voided) fill
    assert pd.isna(row["gross_ret"])
    assert len(res.daily) == 0


def test_r2_filter_drops_first_basket_name_anchor_moves_to_next():
    """LVS (listed first) is filtered -> anchor = MGM, whose 1m fill defines entry_ts/fill_source.
    WYNN and SPY are ALSO given a 1m bar at exactly D0's 09:30 open (OWNER DECISION #1: every leg
    must share the anchor's (fill_ts, source) -- an info_ts this early already rolls every symbol's
    target to the SAME session open, so giving every leg a matching 1m bar there, rather than
    leaving them on the (same-timestamp-but-different-source) daily-open fallback, is what makes
    this a legitimate same-moment fill instead of a leg_fill_mismatch)."""
    calls = []

    def flt(sym, d):
        calls.append((sym, pd.Timestamp(d)))
        return vegas_filter(sym, d)

    minute = {
        "MGM": minute_bars("MGM", D0, start="09:30", n=61, base=42.6),
        "WYNN": minute_bars("WYNN", D0, start="09:30", n=61, base=RAW["WYNN"][D0]["open"]),
        "SPY": minute_bars("SPY", D0, start="09:30", n=61, base=RAW["SPY"][D0]["open"]),
    }
    legs = LegSpec(long_basket=["LVS", "MGM", "WYNN"], hedge=["SPY"], hedge_mode="dollar", universe_filter=flt)
    tr = Trade("A", "2024-01", et("2024-03-01 08:00"), ("hold_days", 1), 1.0)
    res = run_trades([tr], legs, store(minute=minute), cost_model())
    row = res.trades.iloc[0]
    assert row["fill_source"] == "1m" and row["entry_ts"] == et("2024-03-01 09:30")
    fills = {"MGM": 42.6, "WYNN": RAW["WYNN"][D0]["open"], "SPY": RAW["SPY"][D0]["open"]}
    ref = ref_trade(RAW, ["MGM", "WYNN"], ["SPY"], 1.0, D0, D1, fills)
    assert_trade_row(row, ref)
    # MGM/WYNN at $500k each (re-weighted from 1/3 to 1/2), SPY short $1M
    assert row["basket_ret"] == pytest.approx(
        (500_000 * (44.0 / 42.6 - 1) + 500_000 * (103.0 / 103.5 - 1)) / 1e6, abs=TOL)
    # every name (basket and hedge) went through the filter, all with the same date
    assert {s for s, _ in calls} == {"LVS", "MGM", "WYNN", "SPY"}
    assert len({d for _, d in calls}) == 1


def test_r2_filter_is_fed_info_date_czr_bought_day_after_cutoff(monkeypatch):
    """
    CHARACTERIZATION + NOTE (spec silent on WHICH date universe_filter receives). Info at 17:00 on
    the CZR cutoff day 2026-02-25 -> the trade enters 2026-02-26 (after CZR_LAST_DAY). The engine
    feeds the filter the info_ts date (02-25), so CZR is KEPT and bought on 02-26 -- i.e. a fresh
    CZR position is opened after the 'drop CZR after 2026-02-25' date. We pin the engine's current
    (info-date) behaviour so a change is visible, and assert the accounting is right for it.
    """
    monkeypatch.setenv("RUN_HOLDOUT", "1")
    seen = []

    def flt(sym, d):
        seen.append(pd.Timestamp(d))
        return vegas_filter(sym, d)

    legs = LegSpec(long_basket=["MGM", "WYNN", "CZR"], hedge=[], hedge_mode="none", universe_filter=flt)
    tr = Trade("A", "2026-01", et("2026-02-25 17:00"), ("hold_days", 1), 1.0)
    res = run_trades([tr], legs, store(RAW26), CostModel.zero(), sample="holdout")
    row = res.trades.iloc[0]
    d26, d27 = DAYS26[6], DAYS26[7]
    assert row["d0"] == d26 and set(seen) == {pd.Timestamp("2026-02-25")}
    b = ["MGM", "WYNN", "CZR"]
    ref = ref_trade(RAW26, b, [], 1.0, d26, d27, open_fills(RAW26, b, d26), with_costs=False)
    assert row["gross_ret"] == pytest.approx(ref["gross_ret"], abs=TOL)   # CZR held at 1/3


def anti_spy_raw():
    """SPY moves exactly opposite to MGM before D0 -> beta(MGM on SPY) is negative."""
    closes = {k: list(v) for k, v in CLOSES.items()}
    spy = [500.0]
    for i in range(1, 5):
        r = closes["MGM"][i] / closes["MGM"][i - 1] - 1
        spy.append(spy[-1] * (1 - 0.5 * r))          # SPY ret = -0.5 * MGM ret -> beta = -2
    closes["SPY"][:5] = spy
    return make_raw(DAYS, closes)


@pytest.mark.parametrize("weight", [1.0, -1.0])
def test_r2_negative_beta_hedge_flips_side_and_borrow(weight):
    raw = anti_spy_raw()
    legs = LegSpec(long_basket=["MGM"], hedge=["SPY"], hedge_mode="beta")
    tr = Trade("A", "2024-01", et("2024-03-01 08:00"), ("hold_days", 2), weight)
    res = run_trades([tr], legs, store(raw), cost_model())
    row = res.trades.iloc[0]
    beta = ref_beta(raw, ["MGM"], ["SPY"], D0)
    assert beta == pytest.approx(-2.0, abs=1e-9)
    assert row["hedge_ratio"] == pytest.approx(beta, abs=TOL)
    ref = ref_trade(raw, ["MGM"], ["SPY"], weight, D0, D2, open_fills(raw, ["MGM", "SPY"], D0), hedge_ratio=beta)
    assert_trade_row(row, ref)
    # literal borrow: weight +1 -> MGM long, SPY LONG $2M (no borrow at all);
    #                 weight -1 -> MGM short $1M (borrow), SPY short $2M (borrow)
    sides = (ref_side_frac(raw, "MGM", 1e6, D0) * 1e6 + ref_side_frac(raw, "SPY", 2e6, D0) * 2e6) * 2
    borrow = 0.0 if weight > 0 else 3e6 * CP["borrow"] * 4 / 365
    assert row["cost_ret"] == pytest.approx(-(sides + borrow) / 1e6, abs=TOL)


def test_r2_beta_hedge_two_name_ew_hedge_short_basket():
    legs = LegSpec(long_basket=["MGM", "WYNN"], hedge=["RRR", "BYD"], hedge_mode="beta")
    tr = Trade("A", "2024-01", et("2024-03-01 08:00"), ("hold_days", 3), -1.0)
    res = run_trades([tr], legs, store(), cost_model())
    row = res.trades.iloc[0]
    beta = ref_beta(RAW, ["MGM", "WYNN"], ["RRR", "BYD"], D0)
    assert row["hedge_ratio"] == pytest.approx(beta, abs=TOL)
    syms = ["MGM", "WYNN", "RRR", "BYD"]
    ref = ref_trade(RAW, ["MGM", "WYNN"], ["RRR", "BYD"], -1.0, D0, D3, open_fills(RAW, syms, D0), hedge_ratio=beta)
    assert_trade_row(row, ref)
    assert_daily(res.daily, ref["gross_by_day"], ref["cost_by_day"], {d: 1.0 for d in (D0, D1, D2, D3)})


def test_r2_beta_unavailable_gives_zero_hedge():
    """Entry on H2: only one pre-entry return -> beta undefined. Engine sets hedge_ratio 0 (note)."""
    legs = LegSpec(long_basket=["MGM"], hedge=["SPY"], hedge_mode="beta")
    tr = Trade("A", "2023-12", et("2024-02-27 08:00"), ("hold_days", 2), 1.0)
    res = run_trades([tr], legs, store(), CostModel.zero())
    row = res.trades.iloc[0]
    assert row["hedge_ratio"] == 0.0 and row["hedge_ret"] == 0.0
    assert row["gross_ret"] == pytest.approx(42.0 / 40.5 - 1, abs=TOL)   # open H2 = 40.0+0.5, close H4 = 42.0


def test_r2_hedge_mode_none_ignores_hedge_list():
    legs = LegSpec(long_basket=["MGM"], hedge=["SPY", "RRR"], hedge_mode="none")
    tr = Trade("A", "2024-01", et("2024-03-01 08:00"), ("hold_days", 1), 1.0)
    res = run_trades([tr], legs, store(), cost_model())
    ref = ref_trade(RAW, ["MGM"], [], 1.0, D0, D1, open_fills(RAW, ["MGM"], D0))
    assert_trade_row(res.trades.iloc[0], ref)
    assert res.trades.iloc[0]["hedge_ratio"] == 0.0


def test_r2_dividend_on_short_hedge_leg_is_paid():
    """RRR (short hedge) goes ex-div $2 on D1: adj ratio makes the short PAY it. Hand-typed."""
    g = 1 - 2.0 / CLOSES["RRR"][4]                      # 1 - 2/51
    adj = {"RRR": [c * g if i < 5 else c for i, c in enumerate(CLOSES["RRR"])]}
    raw = make_raw(DAYS, CLOSES, adj=adj)
    legs = LegSpec(long_basket=["MGM"], hedge=["RRR"], hedge_mode="dollar")
    tr = Trade("A", "2024-01", et("2024-03-01 08:00"), ("hold_days", 2), 1.0)
    res = run_trades([tr], legs, store(raw), CostModel.zero())
    row = res.trades.iloc[0]
    v = -1e6
    p0 = v * (51.0 / 50.5 - 1); v *= 51.0 / 50.5        # D0: unadjusted close / fill (open 50.0+0.5)
    p1 = v * (52.0 / (51.0 * g) - 1); v *= 52.0 / (51.0 * g)   # D1 ex-date: total return incl. $2
    p2 = v * (51.5 / 52.0 - 1)
    assert row["hedge_ret"] == pytest.approx((p0 + p1 + p2) / 1e6, abs=TOL)
    # the short leg is worse off than the price-only path by ~ the dividend on ~19.8k shares
    price_only = -1e6 * (51.5 / 50.5 - 1)
    assert (p0 + p1 + p2) < price_only - 30_000
    mgm = 1e6 * (43.5 / 42.5 - 1)
    assert row["gross_ret"] == pytest.approx((mgm + p0 + p1 + p2) / 1e6, abs=TOL)


# ---------------- Thanksgiving 2024 fixture: holiday close_on roll + early-close info time
DAYS_TG = [pd.Timestamp(x) for x in ["2024-11-20", "2024-11-21", "2024-11-22", "2024-11-25", "2024-11-26",
                                     "2024-11-27", "2024-11-29", "2024-12-02", "2024-12-03", "2024-12-04"]]
RAW_TG = make_raw(DAYS_TG, CLOSES)


def test_r2_thanksgiving_fixture_is_sessions():
    from src.lib.calendar import trading_days
    assert list(trading_days(DAYS_TG[0], DAYS_TG[-1])) == DAYS_TG


def test_r2_close_on_holiday_rolls_forward_and_borrow_calendar_days():
    """Enter Wed 11-27 open, close_on Thanksgiving 11-28 -> exit Fri 11-29 (2 calendar days of borrow)."""
    legs = LegSpec(long_basket=["MGM"], hedge=["BYD"], hedge_mode="dollar")
    tr = Trade("A", "2024-10", et("2024-11-27 06:00"), ("close_on", "2024-11-28"), 1.0)
    res = run_trades([tr], legs, store(RAW_TG), cost_model())
    row = res.trades.iloc[0]
    d0, d1 = DAYS_TG[5], DAYS_TG[6]
    assert row["d0"] == d0 and row["d1"] == d1
    ref = ref_trade(RAW_TG, ["MGM"], ["BYD"], 1.0, d0, d1, open_fills(RAW_TG, ["MGM", "BYD"], d0))
    assert_trade_row(row, ref)
    borrow = 1e6 * CP["borrow"] * 2 / 365
    exit_side = sum(ref_side_frac(RAW_TG, s, 1e6, d0) * 1e6 for s in ("MGM", "BYD"))
    assert res.daily.loc[d1, "cost_pnl"] == pytest.approx(-(exit_side + borrow), abs=TOL)
    assert list(res.daily.index) == [d0, d1]


def test_r2_info_after_early_close_rolls_to_next_session():
    """Fri 11-29 closes at 13:00. Info at 13:30 is AFTER the close -> fill Mon 12-02 09:30 (both
    legs, sharing a 1m bar there -- OWNER DECISION #1 requires the same (fill_ts, source), so SPY
    gets its own 1m bar at the same 09:30 open rather than being left on the daily-open fallback)."""
    mon = DAYS_TG[7]
    spy_fill = RAW_TG["SPY"][mon]["open"]
    minute = {
        "MGM": minute_bars("MGM", mon, start="09:30", n=10, base=44.25),
        "SPY": minute_bars("SPY", mon, start="09:30", n=10, base=spy_fill),
    }
    legs = LegSpec(long_basket=["MGM"], hedge=["SPY"], hedge_mode="dollar")
    tr = Trade("A", "2024-10", et("2024-11-29 13:30"), ("hold_days", 1), 1.0)
    res = run_trades([tr], legs, store(RAW_TG, minute=minute), CostModel.zero())
    row = res.trades.iloc[0]
    assert row["d0"] == mon and row["entry_ts"] == et("2024-12-02 09:30") and row["fill_source"] == "1m"
    mgm = 1e6 * (RAW_TG["MGM"][DAYS_TG[8]]["close"] / 44.25 - 1)
    spy = -1e6 * (RAW_TG["SPY"][DAYS_TG[8]]["close"] / spy_fill - 1)
    assert row["gross_ret"] == pytest.approx((mgm + spy) / 1e6, abs=TOL)


def test_r2_extended_hours_bars_are_ignored():
    """rth=False bars at 16:30 D0 and 08:00 D1 with crazy prices must never be used for a fill."""
    eth = pd.DataFrame({"ts": [et("2024-03-01 16:30"), et("2024-03-04 08:00")], "open": [999.0, 888.0],
                        "high": 999.0, "low": 1.0, "close": 999.0, "volume": 5, "rth": False})
    rth = minute_bars("MGM", D1, start="09:30", n=5, base=43.7)
    minute = {"MGM": pd.concat([eth, rth], ignore_index=True)}
    legs = LegSpec(long_basket=["MGM"], hedge=[], hedge_mode="none")
    tr = Trade("A", "2024-01", et("2024-03-01 16:30"), ("hold_days", 1), 1.0)
    row = run_trades([tr], legs, store(minute=minute), CostModel.zero()).trades.iloc[0]
    assert row["entry_ts"] == et("2024-03-04 09:30") and row["fill_source"] == "1m"
    assert row["gross_ret"] == pytest.approx(43.5 / 43.7 - 1, abs=TOL)


def test_r2_fractional_weight_nondefault_base_notional():
    """weight 0.37, base $250k: legs $92.5k; daily *_ret = pnl / base_notional (NOT / |w|*base)."""
    base = 250_000.0
    legs = LegSpec(long_basket=["MGM", "WYNN"], hedge=["SPY"], hedge_mode="dollar")
    tr = Trade("A", "2024-01", et("2024-03-01 08:00"), ("hold_days", 2), 0.37)
    res = run_trades([tr], legs, store(), cost_model(), base_notional=base)
    ref = ref_trade(RAW, ["MGM", "WYNN"], ["SPY"], 0.37, D0, D2, open_fills(RAW, ["MGM", "WYNN", "SPY"], D0), base=base)
    assert_trade_row(res.trades.iloc[0], ref)
    assert_daily(res.daily, ref["gross_by_day"], ref["cost_by_day"], {d: 0.37 for d in (D0, D1, D2)}, base=base)
    # literal: MGM/WYNN leg notional is 0.37*250k/2 = 46,250; SPY short 92,500
    assert ref["gross_by_day"][D0] == pytest.approx(
        46_250 * (43.0 / 42.5 - 1) + 46_250 * (105.0 / 103.5 - 1) - 92_500 * (510.0 / 508.5 - 1), abs=TOL)


def test_r2_unsorted_trades_exit_and_entry_same_day_costs_stack():
    """t_late listed first. t_early exits at D2 close; t_late enters at D2 open: D2 carries both costs."""
    legs = LegSpec(long_basket=["MGM"], hedge=["RRR"], hedge_mode="dollar")
    t_late = Trade("B", "2024-02", et("2024-03-05 07:00"), ("close_on", "2024-03-07"), -2.0)   # D2..D4
    t_early = Trade("A", "2024-01", et("2024-03-01 08:00"), ("close_on", "2024-03-05"), 1.0)   # D0..D2
    res = run_trades([t_late, t_early], legs, store(), cost_model())
    r_late = ref_trade(RAW, ["MGM"], ["RRR"], -2.0, D2, D4, open_fills(RAW, ["MGM", "RRR"], D2))
    r_early = ref_trade(RAW, ["MGM"], ["RRR"], 1.0, D0, D2, open_fills(RAW, ["MGM", "RRR"], D0))
    assert_trade_row(res.trades.iloc[0], r_late)       # output rows keep the INPUT order
    assert_trade_row(res.trades.iloc[1], r_early)
    gross = add_into(add_into({}, r_late["gross_by_day"]), r_early["gross_by_day"])
    cost = add_into(add_into({}, r_late["cost_by_day"]), r_early["cost_by_day"])
    assert list(res.daily.index) == [D0, D1, D2, D3, D4]
    assert_daily(res.daily, gross, cost, {D0: 1.0, D1: 1.0, D2: 3.0, D3: 2.0, D4: 2.0})
    book = r_late["net_ret"] * 2e6 + r_early["net_ret"] * 1e6
    assert res.daily["net_pnl"].sum() == pytest.approx(book, abs=1e-6)


def test_r2_hold_days_zero_is_skipped():
    """hold_days 0 -> d1 == d0 (exit at the entry session's close). Engine skips it (spec only
    defines the skip for close_on; documented as a note)."""
    legs = LegSpec(long_basket=["MGM"], hedge=[], hedge_mode="none")
    tr = Trade("A", "2024-01", et("2024-03-01 08:00"), ("hold_days", 0), 1.0)
    res = run_trades([tr], legs, store(), CostModel.zero())
    assert res.trades.iloc[0]["skipped_reason"] == "exit_before_entry"
    assert len(res.daily) == 0


# ---------------- long-history fixture: the 60-session sigma/ADV window and the 252-session beta window
def long_raw():
    """300 sessions ending Fri 2024-03-01 + 3 after. The first ~50 sessions are wildly volatile and
    have huge volume, so any window longer than 60 (sigma/ADV) or 252 (beta) shows up in the numbers."""
    from src.lib.calendar import trading_days   # only used to lay out fixture dates
    days = list(trading_days("2022-12-01", "2024-03-06"))
    i0 = days.index(pd.Timestamp("2024-03-01"))
    days = days[i0 - 300: i0 + 4]
    closes = {"MGM": [50.0], "SPY": [400.0]}
    for i in range(1, len(days)):
        wild = 8.0 if i < 50 else 1.0
        rs = 0.006 * math.sin(0.7 * i) + 0.003 * math.cos(1.9 * i)
        rm = wild * (1.4 * rs + 0.004 * math.sin(2.3 * i + 1.0)) if i < 50 else 1.4 * rs + 0.004 * math.sin(2.3 * i + 1.0)
        if i < 50:
            rm = -rm                                   # early regime: NEGATIVE co-movement
        closes["MGM"].append(closes["MGM"][-1] * (1 + rm))
        closes["SPY"].append(closes["SPY"][-1] * (1 + rs))
    raw = {}
    for sym, cl in closes.items():
        raw[sym] = {}
        for i, d in enumerate(days):
            dv = (5e9 if i < 50 else 1e8 + 1e6 * i) * (100 if sym == "SPY" else 1)
            raw[sym][d] = {"open": cl[i] if i == 0 else cl[i - 1] * 1.001, "close": cl[i], "adj": cl[i], "dv": dv}
    return days, 300, raw           # days[300] == Fri 2024-03-01 (the entry day)


def ref_beta_lb(raw, ysym, xsym, d0, lookback):
    dates = sorted(d for d in raw[ysym] if d < d0)
    y = [raw[ysym][dates[i]]["adj"] / raw[ysym][dates[i - 1]]["adj"] - 1 for i in range(1, len(dates))][-lookback:]
    x = [raw[xsym][dates[i]]["adj"] / raw[xsym][dates[i - 1]]["adj"] - 1 for i in range(1, len(dates))][-lookback:]
    my, mx = sum(y) / len(y), sum(x) / len(x)
    return (sum((a - my) * (b - mx) for a, b in zip(y, x)) / (len(y) - 1)) / (sum((b - mx) ** 2 for b in x) / (len(x) - 1))


def test_r2_cost_window_60_and_beta_window_252():
    days, k, raw = long_raw()
    d0, d1 = days[k], days[k + 2]
    assert d0 == pd.Timestamp("2024-03-01")
    legs = LegSpec(long_basket=["MGM"], hedge=["SPY"], hedge_mode="beta")
    tr = Trade("A", "2024-01", et("2024-03-01 08:00"), ("hold_days", 2), 1.0)
    res = run_trades([tr], legs, PriceStore(daily=raw_to_df(raw), minute={}), cost_model())
    row = res.trades.iloc[0]
    beta252 = ref_beta_lb(raw, "MGM", "SPY", d0, 252)
    beta_all = ref_beta_lb(raw, "MGM", "SPY", d0, 10_000)
    assert abs(beta252 - beta_all) > 0.05                       # fixture really is window-sensitive
    assert row["hedge_ratio"] == pytest.approx(beta252, abs=1e-9)
    s60, a60 = ref_sigma_adv(raw, "MGM", d0, lookback=60)
    s_all, a_all = ref_sigma_adv(raw, "MGM", d0, lookback=10_000)
    assert a_all > 2 * a60 and s_all > 1.5 * s60                # ditto for the cost window
    ref = ref_trade(raw, ["MGM"], ["SPY"], 1.0, d0, d1, open_fills(raw, ["MGM", "SPY"], d0), hedge_ratio=beta252)
    assert_trade_row(row, ref)
    # literal impact term for the MGM leg: k * sigma60 * sqrt(1e6 / adv60)
    mgm_side = (1.5e-4 + 2.0 * 2.0e-4 + 1.0 * s60 * math.sqrt(1e6 / a60)) * 1e6
    assert mgm_side == pytest.approx(ref_side_frac(raw, "MGM", 1e6, d0) * 1e6, abs=TOL)


# ================================================================================================
# ROUND 3 (adversarial accounting lens, after the OWNER DECISIONS pass). New cases:
#   - OWNER DECISION #1 "same-moment fills or no trade": what counts as a mismatch. The owner's
#     skip trigger is "If any leg cannot fill intraday (no qualifying 1m bar <= 30 min after the
#     target time, before that session's close)". A leg whose first Nasdaq 1m bar is a minute or
#     two after the anchor's CAN fill intraday under the same rule, on the same session, so it is
#     NOT a reason to void the trade. (Real data: BYD's first XNAS bar is often 09:31-09:33.)
#   - early-close day: a hedge bar mislabelled rth=True after 13:00 can't be used -> mismatch skip
#   - a book mixing filled trades with leg_fill_mismatch / zero_weight / exit_before_entry
#     trades: the skipped ones contribute NOTHING (P&L, cost, exposure, dates)
#   - zero weight (0, -0.0, numpy 0) never touches PriceStore
#   - hedge_mode="none" / universe-filtered hedge names can't cause a mismatch
#   - intraday 1m fills, hedged SHORT with full costs and a dividend, and a beta hedge sized
#     strictly from sessions before d0 even when the fill is intraday on d0
#   - beta unavailable -> $0 hedge -> the hedge leg costs nothing and pays no borrow
# ================================================================================================
import numpy as np  # noqa: E402  (only used by the round-3 tests below)


def bars_on(day, start, base, n=40):
    """RTH 1-minute bars on `day` from `start`, open = base + 0.01*i (same shape as minute_bars)."""
    return minute_bars("X", day, start=start, n=n, base=base)


@pytest.mark.parametrize("byd_start", ["09:31", "09:32", "09:45", "09:59"])
def test_r3_leg_first_bar_minutes_later_same_session_is_not_a_mismatch(byd_start):
    """
    OWNER DECISION #1: info 17:00 Fri -> every leg targets Mon (D1) 09:30. MGM/WYNN/RRR have a
    09:30 bar; BYD's first bar is a few minutes later (still <= 30 min, still before the close).
    Every leg fills INTRADAY on the SAME session via the SAME 1m rule, so the owner's skip
    trigger ("a leg cannot fill intraday") is not met and the trade must go through, each leg at
    its own 1m open. On the real data this exact shape voids ~half the primary-spec trades.
    """
    minute = {"MGM": bars_on(D1, "09:30", 44.1), "WYNN": bars_on(D1, "09:30", 105.5),
              "RRR": bars_on(D1, "09:30", 51.6), "BYD": bars_on(D1, byd_start, 62.4)}
    legs = LegSpec(long_basket=["MGM", "WYNN"], hedge=["RRR", "BYD"], hedge_mode="dollar")
    tr = Trade("A", "2024-01", et("2024-03-01 17:00"), ("hold_days", 2), 1.0)
    res = run_trades([tr], legs, store(minute=minute), cost_model())
    row = res.trades.iloc[0]
    assert row["skipped_reason"] == "", (
        f"BYD fills intraday at {byd_start} on the same session as the anchor (09:30) via the "
        f"same 1m rule -> not 'cannot fill intraday'; trade was voided as {row['skipped_reason']!r}")
    assert row["d0"] == D1 and row["d1"] == D3 and row["fill_source"] == "1m"
    fills = {"MGM": 44.1, "WYNN": 105.5, "RRR": 51.6, "BYD": 62.4}
    ref = ref_trade(RAW, ["MGM", "WYNN"], ["RRR", "BYD"], 1.0, D1, D3, fills)
    assert_trade_row(row, ref)
    assert_daily(res.daily, ref["gross_by_day"], ref["cost_by_day"], {D1: 1.0, D2: 1.0, D3: 1.0})
    # literal: the BYD short leg is marked off ITS OWN 1m fill (62.4), not the anchor's price/time
    assert ref["hedge_ret"] == pytest.approx((-500_000 * (64.0 / 62.4 - 1) - 500_000 * (53.0 / 51.6 - 1)) / 1e6,
                                             abs=TOL)


def test_r3_leg_with_no_bar_within_30min_is_a_mismatch():
    """Counterpart: BYD's first bar is 31 min after the target -> BYD cannot fill intraday ->
    daily-open fallback (a different rule) -> the whole trade is voided, no P&L, no cost."""
    minute = {"MGM": bars_on(D1, "09:30", 44.1), "WYNN": bars_on(D1, "09:30", 105.5),
              "RRR": bars_on(D1, "09:30", 51.6), "BYD": bars_on(D1, "10:01", 62.4)}
    legs = LegSpec(long_basket=["MGM", "WYNN"], hedge=["RRR", "BYD"], hedge_mode="dollar")
    tr = Trade("A", "2024-01", et("2024-03-01 17:00"), ("hold_days", 2), 1.0)
    res = run_trades([tr], legs, store(minute=minute), cost_model())
    row = res.trades.iloc[0]
    assert row["skipped_reason"] == "leg_fill_mismatch"
    assert pd.isna(row["gross_ret"]) and pd.isna(row["cost_ret"]) and pd.isna(row["net_ret"])
    assert len(res.daily) == 0


def test_r3_early_close_mislabelled_hedge_bar_voids_trade():
    """Fri 2024-11-29 closes 13:00. Info 12:50. MGM fills on its 12:50 bar. RRR's only bars are
    13:00..13:19 flagged rth=True (clock-based flag) -> post-close prints, unusable -> RRR cannot
    fill intraday -> leg_fill_mismatch (never a fill on a 13:00+ bar, never a partial trade)."""
    fri = DAYS_TG[6]
    minute = {"MGM": bars_on(fri, "12:30", 44.0, n=60), "RRR": bars_on(fri, "13:00", 51.0, n=20)}
    legs = LegSpec(long_basket=["MGM"], hedge=["RRR"], hedge_mode="dollar")
    tr = Trade("A", "2024-10", et("2024-11-29 12:50"), ("hold_days", 1), 1.0)
    res = run_trades([tr], legs, store(RAW_TG, minute=minute), cost_model())
    row = res.trades.iloc[0]
    assert row["skipped_reason"] == "leg_fill_mismatch"
    assert pd.isna(row["net_ret"]) and len(res.daily) == 0


def test_r3_early_close_both_legs_fill_before_1300_accounting():
    """Same day, RRR now has bars from 12:40 -> both legs fill at 12:50 on the early-close day.
    d0 = 11-29 (day-0 P&L = unadjusted 11-29 close / fill), exit Mon 12-02 close, full costs."""
    fri, mon = DAYS_TG[6], DAYS_TG[7]
    minute = {"MGM": bars_on(fri, "12:30", 44.0, n=60), "RRR": bars_on(fri, "12:40", 51.0, n=40)}
    legs = LegSpec(long_basket=["MGM"], hedge=["RRR"], hedge_mode="dollar")
    tr = Trade("A", "2024-10", et("2024-11-29 12:50"), ("hold_days", 1), 1.0)
    res = run_trades([tr], legs, store(RAW_TG, minute=minute), cost_model())
    row = res.trades.iloc[0]
    assert row["skipped_reason"] == "" and row["entry_ts"] == et("2024-11-29 12:50")
    assert row["d0"] == fri and row["d1"] == mon
    fills = {"MGM": 44.0 + 0.20, "RRR": 51.0 + 0.10}       # 12:50 bar = index 20 / index 10
    ref = ref_trade(RAW_TG, ["MGM"], ["RRR"], 1.0, fri, mon, fills)
    assert_trade_row(row, ref)
    assert_daily(res.daily, ref["gross_by_day"], ref["cost_by_day"], {fri: 1.0, mon: 1.0})
    # literal day 0: MGM +$1M * (close/44.2 - 1); RRR -$1M * (close/51.1 - 1)  (11-29 closes)
    assert res.daily.loc[fri, "gross_pnl"] == pytest.approx(
        1e6 * (RAW_TG["MGM"][fri]["close"] / 44.2 - 1) - 1e6 * (RAW_TG["RRR"][fri]["close"] / 51.1 - 1), abs=TOL)


def test_r3_skipped_trades_contribute_nothing_to_a_mixed_book():
    """One good trade + one of every skip kind, overlapping it. The result's daily table must be
    EXACTLY the good trade's (P&L, costs, exposure, and date range) -- skipped trades add nothing."""
    minute = {"MGM": bars_on(D1, "13:00", 44.0, n=60)}      # MGM 1m only on D1 afternoon; RRR none
    legs = LegSpec(long_basket=["MGM"], hedge=["RRR"], hedge_mode="dollar", universe_filter=vegas_filter)
    good = Trade("A", "2024-01", et("2024-03-01 08:00"), ("hold_days", 3), 1.0)               # D0..D3
    mism = Trade("B", "2024-01", et("2024-03-04 13:15"), ("hold_days", 1), 2.0)               # MGM 1m D1, RRR -> D2 open
    zero = Trade("C", "2024-01", et("2024-03-04 08:00"), ("hold_days", 2), 0.0)
    ebe = Trade("D", "2024-01", et("2024-03-06 17:00"), ("close_on", "2024-03-06"), -1.0)     # d0 D4 > d1 D3
    late = Trade("E", "2024-01", et("2024-03-07 17:00"), ("close_on", "2024-03-07"), 1.0)     # d0 D5, d1 D4
    res = run_trades([mism, good, zero, ebe, late], legs, store(minute=minute), cost_model())
    t = res.trades.set_index("sleeve")
    assert t.loc["B", "skipped_reason"] == "leg_fill_mismatch"
    assert t.loc["C", "skipped_reason"] == "zero_weight"
    assert t.loc["D", "skipped_reason"] == "exit_before_entry"
    assert t.loc["E", "skipped_reason"] == "exit_before_entry"
    for s in "BCDE":
        for k in ("gross_ret", "cost_ret", "net_ret", "basket_ret", "hedge_ret"):
            assert pd.isna(t.loc[s, k]), (s, k)
    ref = ref_trade(RAW, ["MGM"], ["RRR"], 1.0, D0, D3, open_fills(RAW, ["MGM", "RRR"], D0))
    assert_trade_row(t.loc["A"], ref)
    # skipped trades' d0s (D1, D4, D5) must not stretch the daily table past the good trade
    assert list(res.daily.index) == [D0, D1, D2, D3]
    assert_daily(res.daily, ref["gross_by_day"], ref["cost_by_day"], {d: 1.0 for d in (D0, D1, D2, D3)})
    assert res.daily["net_pnl"].sum() == pytest.approx(ref["net_ret"] * 1e6, abs=1e-6)


@pytest.mark.parametrize("w", [0, 0.0, -0.0, np.float64(0.0)])
def test_r3_zero_weight_never_touches_prices(w):
    """Symbols that do not exist anywhere in the data: if run_trades touched PriceStore for a
    zero-weight trade it would raise. It must just record skipped_reason='zero_weight'."""
    legs = LegSpec(long_basket=["NOPE1", "NOPE2"], hedge=["NOPE3"], hedge_mode="beta")
    tr = Trade("A", "2024-01", et("2024-03-01 08:00"), ("hold_days", 2), w)
    res = run_trades([tr], legs, store(), cost_model())
    assert list(res.trades["skipped_reason"]) == ["zero_weight"]
    assert pd.isna(res.trades.iloc[0]["d0"]) and len(res.daily) == 0


def test_r3_zero_weight_holdout_info_leaves_no_dev_row(monkeypatch):
    monkeypatch.delenv("RUN_HOLDOUT", raising=False)
    legs = LegSpec(long_basket=["MGM"], hedge=[], hedge_mode="none")
    tr = Trade("A", "2025-01", et("2025-02-20 17:00"), ("hold_days", 2), 0.0)
    res = run_trades([tr], legs, store(), cost_model(), sample="dev")
    assert len(res.trades) == 0


def test_r3_hedge_mode_none_hedge_names_cannot_cause_a_mismatch():
    """hedge_mode='none': RRR (listed as hedge, no minute data) is not traded, so its would-be
    next-session fallback must not void the intraday MGM trade."""
    minute = {"MGM": minute_bars("MGM", D0)}
    legs = LegSpec(long_basket=["MGM"], hedge=["RRR"], hedge_mode="none")
    tr = Trade("A", "2024-01", et("2024-03-01 10:00:30"), ("hold_days", 1), 1.0)
    row = run_trades([tr], legs, store(minute=minute), CostModel.zero()).trades.iloc[0]
    assert row["skipped_reason"] == "" and row["fill_source"] == "1m"
    assert row["gross_ret"] == pytest.approx(44.0 / (42.5 + 0.31) - 1, abs=TOL)


def test_r3_filtered_hedge_name_reweights_hedge_and_cannot_cause_mismatch():
    """Hedge [RRR, LVS]; LVS is filtered out (and has no minute data) -> RRR carries the whole $1M
    short, and LVS's would-be fallback fill does not void the trade."""
    minute = {"MGM": minute_bars("MGM", D0), "RRR": bars_on(D0, "09:30", 50.4, n=61)}
    legs = LegSpec(long_basket=["MGM"], hedge=["RRR", "LVS"], hedge_mode="dollar", universe_filter=vegas_filter)
    tr = Trade("A", "2024-01", et("2024-03-01 10:00:30"), ("hold_days", 1), 1.0)
    res = run_trades([tr], legs, store(minute=minute), cost_model())
    row = res.trades.iloc[0]
    assert row["skipped_reason"] == ""
    fills = {"MGM": 42.5 + 0.31, "RRR": 50.4 + 0.31}
    ref = ref_trade(RAW, ["MGM"], ["RRR"], 1.0, D0, D1, fills)
    assert_trade_row(row, ref)
    assert row["hedge_ret"] == pytest.approx(-1e6 * (52.0 / 50.71 - 1) / 1e6, abs=TOL)


def test_r3_intraday_hedged_short_with_costs_and_dividend():
    """All four legs 1m at 10:01 on D0 (each its own price), weight -0.8, WYNN ex-div on D1,
    full costs (basket shorts pay borrow, hedge longs don't). Every number by hand."""
    raw, f = wynn_div_on_D1_raw()
    minute = {"MGM": bars_on(D0, "09:30", 42.5, n=61), "WYNN": bars_on(D0, "09:30", 104.0, n=61),
              "RRR": bars_on(D0, "09:30", 50.4, n=61), "BYD": bars_on(D0, "09:30", 61.0, n=61)}
    legs = LegSpec(long_basket=["MGM", "WYNN"], hedge=["RRR", "BYD"], hedge_mode="dollar")
    tr = Trade("A", "2024-01", et("2024-03-01 10:00:30"), ("hold_days", 2), -0.8)
    res = run_trades([tr], legs, store(raw, minute=minute), cost_model())
    row = res.trades.iloc[0]
    assert row["skipped_reason"] == "" and row["entry_ts"] == et("2024-03-01 10:01")
    fills = {"MGM": 42.81, "WYNN": 104.31, "RRR": 50.71, "BYD": 61.31}
    ref = ref_trade(raw, ["MGM", "WYNN"], ["RRR", "BYD"], -0.8, D0, D2, fills)
    assert_trade_row(row, ref)
    assert_daily(res.daily, ref["gross_by_day"], ref["cost_by_day"], {D0: 0.8, D1: 0.8, D2: 0.8})
    # literal WYNN short leg (-$400k): D0 close/fill, D1 ex-div adj ratio, D2 adj ratio
    v = -400_000.0
    p0 = v * (105.0 / 104.31 - 1); v *= 105.0 / 104.31
    p1 = v * (103.0 / (105.0 * f) - 1); v *= 103.0 / (105.0 * f)
    p2 = v * (106.0 / 103.0 - 1)
    mgm = -400_000 * (43.5 / 42.81 - 1)
    assert row["basket_ret"] == pytest.approx((mgm + p0 + p1 + p2) / 8e5, abs=TOL)
    # borrow: only the two $400k basket shorts, Fri -> Tue = 4 calendar days
    borrow = 2 * 400_000 * CP["borrow"] * 4 / 365
    sides = sum(ref_side_frac(raw, s, 400_000, D0) * 400_000 * 2 for s in fills)
    assert row["cost_ret"] == pytest.approx(-(sides + borrow) / 8e5, abs=TOL)


def test_r3_beta_hedge_intraday_fill_uses_sessions_strictly_before_d0():
    """Fill at 10:01 on D0: D0's own close is not known yet, so beta must use H1..H4 only."""
    minute = {"MGM": bars_on(D0, "09:30", 42.5, n=61), "WYNN": bars_on(D0, "09:30", 104.0, n=61),
              "SPY": bars_on(D0, "09:30", 509.0, n=61)}
    legs = LegSpec(long_basket=["MGM", "WYNN"], hedge=["SPY"], hedge_mode="beta")
    tr = Trade("A", "2024-01", et("2024-03-01 10:00:30"), ("hold_days", 1), 1.0)
    res = run_trades([tr], legs, store(minute=minute), cost_model())
    row = res.trades.iloc[0]
    beta = ref_beta(RAW, ["MGM", "WYNN"], ["SPY"], D0)
    assert row["hedge_ratio"] == pytest.approx(beta, abs=TOL)
    fills = {"MGM": 42.81, "WYNN": 104.31, "SPY": 509.31}
    ref = ref_trade(RAW, ["MGM", "WYNN"], ["SPY"], 1.0, D0, D1, fills, hedge_ratio=beta)
    assert_trade_row(row, ref)


@pytest.mark.parametrize("weight", [1.0, -1.0])
def test_r3_beta_unavailable_zero_hedge_costs_nothing(weight):
    """Entry on H2 (one pre-entry return): beta undefined -> hedge_ratio 0 -> $0 SPY leg: no
    side cost, no borrow. MGM's sigma is undefined too (1 return) -> impact 0. Literal costs:
    MGM side = fee 1.5bp + 2.0 * 2.0bp = 5.5bp of $1M, twice; borrow only if MGM is short."""
    legs = LegSpec(long_basket=["MGM"], hedge=["SPY"], hedge_mode="beta")
    tr = Trade("A", "2023-12", et("2024-02-27 08:00"), ("hold_days", 2), weight)
    row = run_trades([tr], legs, store(), cost_model()).trades.iloc[0]
    assert row["hedge_ratio"] == 0.0 and row["hedge_ret"] == 0.0
    borrow = 0.0 if weight > 0 else 1e6 * CP["borrow"] * 2 / 365     # Tue H2 -> Thu H4
    assert row["cost_ret"] == pytest.approx(-(2 * 5.5e-4 * 1e6 + borrow) / 1e6, abs=TOL)



# ================================================================================================
# ROUND 4 (adversarial accounting lens, after the round-3 engine fix pass). New cases:
#   - NaN / +-inf weights are rejected like weight 0 (owner decision #5 extension): no prices
#     touched, nothing in the daily table, even inside a mixed book
#   - same SESSION but different SOURCE (1m vs daily_open at the very same 09:30 stamp) is still a
#     leg_fill_mismatch (owner decision #1 / item 7: "different source rules" -> skip)
#   - intraday info with NO minute data for any leg: every leg rolls to the NEXT session's daily
#     open together (same session, same source) -> trade goes through, never filled before info_ts
#   - dividends at the window edges: ex-date ON d0 (buyer at the open is not owed it), ex-date ON
#     d1 (holder into the exit close is owed it), ex-date the day AFTER d1 (not owed it)
#   - sample="holdout" accounting: a straddling trade runs normally there with full P&L across
#     Dec 2024 / Jan 2025, a fully-dev trade leaves no trace; every trade's P&L lands in exactly
#     one of dev / holdout
#   - the multi-name beta path: PriceStore's O(1) cached _basket_cov_for vs the duck-typed pandas
#     fallback give identical trades
#   - a seeded random book (intraday + after-close + pre-market + late-day fallback fills, every
#     hedge mode, both exit rules, overlaps, and every skip kind sprinkled in) reconciled trade by
#     trade AND day by day against the plain-Python reference
# ================================================================================================
import random  # noqa: E402


@pytest.mark.parametrize("w", [float("nan"), float("inf"), float("-inf"), np.nan])
def test_r4_non_finite_weight_is_rejected_like_zero(w):
    """Symbols that don't exist: touching PriceStore would raise. NaN/inf -> 'zero_weight' row,
    no d0, no P&L, empty daily table."""
    legs = LegSpec(long_basket=["NOPE1"], hedge=["NOPE2"], hedge_mode="beta")
    tr = Trade("A", "2024-01", et("2024-03-01 08:00"), ("hold_days", 2), w)
    res = run_trades([tr], legs, store(), cost_model())
    assert list(res.trades["skipped_reason"]) == ["zero_weight"]
    assert pd.isna(res.trades.iloc[0]["d0"]) and pd.isna(res.trades.iloc[0]["net_ret"])
    assert len(res.daily) == 0


def test_r4_non_finite_weight_contributes_nothing_to_a_book():
    legs = LegSpec(long_basket=["MGM"], hedge=["RRR"], hedge_mode="dollar")
    good = Trade("A", "2024-01", et("2024-03-01 08:00"), ("hold_days", 2), 1.0)
    bad = [Trade(s, "2024-01", et("2024-03-01 08:00"), ("hold_days", 3), w)
           for s, w in (("N", float("nan")), ("P", float("inf")), ("M", float("-inf")))]
    res = run_trades(bad + [good], legs, store(), cost_model())
    ref = ref_trade(RAW, ["MGM"], ["RRR"], 1.0, D0, D2, open_fills(RAW, ["MGM", "RRR"], D0))
    assert list(res.daily.index) == [D0, D1, D2]                 # the NaN/inf trades' D3 never appears
    assert_daily(res.daily, ref["gross_by_day"], ref["cost_by_day"], {D0: 1.0, D1: 1.0, D2: 1.0})
    assert not res.daily.isna().any().any()                       # a NaN weight never poisons the table


@pytest.mark.parametrize("which_1m", ["anchor", "hedge"])
def test_r4_same_session_same_stamp_different_source_is_mismatch(which_1m):
    """Pre-market info on D0: every leg targets D0 09:30. One leg has a 09:30 1m bar (source '1m'),
    the other has no minute data (daily open, ALSO stamped D0 09:30, source 'daily_open'). Same day,
    same timestamp, different SOURCE RULE -> ENGINE_SPEC item 7: skip with leg_fill_mismatch."""
    sym = "MGM" if which_1m == "anchor" else "RRR"
    minute = {sym: bars_on(D0, "09:30", RAW[sym][D0]["open"], n=61)}
    legs = LegSpec(long_basket=["MGM"], hedge=["RRR"], hedge_mode="dollar")
    tr = Trade("A", "2024-01", et("2024-03-01 08:00"), ("hold_days", 2), 1.0)
    res = run_trades([tr], legs, store(minute=minute), cost_model())
    row = res.trades.iloc[0]
    assert row["skipped_reason"] == "leg_fill_mismatch"
    assert row["d0"] == D0 and row["entry_ts"] == et("2024-03-01 09:30")
    assert pd.isna(row["gross_ret"]) and pd.isna(row["cost_ret"]) and len(res.daily) == 0


def test_r4_intraday_info_no_minute_data_all_legs_roll_to_next_open_together():
    """Info 13:15 on D0, NO minute data for any symbol. Each leg's no-look-ahead fallback is D1's
    daily open (D0's open already elapsed) -> same session, same source -> the trade goes through
    from D1, every leg at its own D1 open, never stamped before info_ts. Full costs, by hand."""
    legs = LegSpec(long_basket=["MGM", "WYNN"], hedge=["RRR", "BYD"], hedge_mode="dollar")
    tr = Trade("A", "2024-01", et("2024-03-01 13:15"), ("hold_days", 2), -1.0)
    res = run_trades([tr], legs, store(), cost_model())
    row = res.trades.iloc[0]
    assert row["skipped_reason"] == "" and row["fill_source"] == "daily_open"
    assert row["d0"] == D1 and row["entry_ts"] == et("2024-03-04 09:30") > tr.info_ts
    syms = ["MGM", "WYNN", "RRR", "BYD"]
    ref = ref_trade(RAW, ["MGM", "WYNN"], ["RRR", "BYD"], -1.0, D1, D3, open_fills(RAW, syms, D1))
    assert_trade_row(row, ref)
    assert_daily(res.daily, ref["gross_by_day"], ref["cost_by_day"], {D1: 1.0, D2: 1.0, D3: 1.0})
    # literal day-1 P&L: basket SHORT $500k each from D1 opens (43.5, 105.5), hedge LONG $500k each
    # from D1 opens (51.5, 62.0), marked to the D1 closes.
    assert res.daily.loc[D1, "gross_pnl"] == pytest.approx(
        -500_000 * (44.0 / 43.5 - 1) - 500_000 * (103.0 / 105.5 - 1)
        + 500_000 * (52.0 / 51.5 - 1) + 500_000 * (63.0 / 62.0 - 1), abs=TOL)


def _mgm_exdiv_raw(ex_idx, div=1.0):
    """MGM goes ex-div `div` on DAYS[ex_idx]: adj = close * f for every day BEFORE the ex-date."""
    f = 1 - div / CLOSES["MGM"][ex_idx - 1]
    adj = {"MGM": [c * f if i < ex_idx else c for i, c in enumerate(CLOSES["MGM"])]}
    return make_raw(DAYS, CLOSES, adj=adj), f


def test_r4_exdiv_on_entry_day_is_not_received():
    """MGM ex-div $1 on D0 itself. A buyer at D0's open buys ex-dividend, so the long is owed
    NOTHING: total P&L must equal the plain price path open(D0) -> close(D2), not a cent more."""
    raw, _f = _mgm_exdiv_raw(4)
    legs = LegSpec(long_basket=["MGM"], hedge=[], hedge_mode="none")
    tr = Trade("A", "2024-01", et("2024-03-01 08:00"), ("hold_days", 2), 1.0)
    row = run_trades([tr], legs, store(raw), CostModel.zero()).trades.iloc[0]
    assert row["gross_ret"] == pytest.approx(43.5 / 42.5 - 1, abs=TOL)


def test_r4_exdiv_on_exit_day_is_received():
    """MGM ex-div $1 on D1 = the exit session (held from D0 open through the D1 close, so the
    position was owned at the D0 close -> entitled). P&L = price path + the dividend on the shares."""
    raw, f = _mgm_exdiv_raw(5)
    legs = LegSpec(long_basket=["MGM"], hedge=[], hedge_mode="none")
    tr = Trade("A", "2024-01", et("2024-03-01 08:00"), ("hold_days", 1), 1.0)
    row = run_trades([tr], legs, store(raw), CostModel.zero()).trades.iloc[0]
    v0 = 1e6 * 43.0 / 42.5                                  # value at D0 close
    total = (v0 - 1e6) + v0 * (44.0 / (43.0 * f) - 1)
    assert row["gross_ret"] == pytest.approx(total / 1e6, abs=TOL)
    # adj-close marking is TOTAL return with the $1 REINVESTED at the ex-date's (ex-div) price:
    # 43.0*f = 42.0, so each share becomes 44/42 of a share-value -> shares * (43*44/42 - 42.5),
    # which is the price move + $1 cash + the $1's own 42 -> 44 move (~$0.0476/share).
    shares = 1e6 / 42.5
    assert 43.0 * f == pytest.approx(42.0, abs=1e-12)
    assert total == pytest.approx(shares * (43.0 * 44.0 / 42.0 - 42.5), abs=1e-6)
    assert total > shares * (44.0 - 42.5 + 1.0)                     # strictly more than price + cash div


def test_r4_exdiv_day_after_exit_is_not_received():
    """MGM ex-div on D2, trade exits at the D1 close: the (back-adjusted) history before D2 is
    scaled by the same factor, so the adj ratio over D0..D1 is the plain price ratio -- no
    future dividend leaks into an already-closed trade."""
    raw, _f = _mgm_exdiv_raw(6)
    legs = LegSpec(long_basket=["MGM"], hedge=[], hedge_mode="none")
    tr = Trade("A", "2024-01", et("2024-03-01 08:00"), ("hold_days", 1), -1.0)
    row = run_trades([tr], legs, store(raw), CostModel.zero()).trades.iloc[0]
    assert row["gross_ret"] == pytest.approx(-(44.0 / 42.5 - 1), abs=TOL)


def test_r4_holdout_sample_accounts_straddler_fully_and_partitions_with_dev(monkeypatch):
    """sample='holdout' (unlocked): the straddler (d0 12-30, d1 01-03) runs normally with every day
    of P&L, Dec AND Jan; the fully-dev trade leaves no trace; the pure holdout trade is booked.
    And across the two samples every trade's P&L lands in exactly one of them."""
    monkeypatch.setenv("RUN_HOLDOUT", "1")
    days, raw = holdout_raw()
    legs = LegSpec(long_basket=["MGM"], hedge=["RRR"], hedge_mode="dollar")
    in_tr = Trade("A", "2024-10", et("2024-12-20 08:00"), ("hold_days", 2), 1.0)     # 12-20..12-24
    st_tr = Trade("A", "2024-11", et("2024-12-30 08:00"), ("hold_days", 3), -1.0)    # 12-30..01-03
    ho_tr = Trade("A", "2024-12", et("2024-12-31 17:00"), ("hold_days", 1), 0.5)     # 01-02..01-03
    trades = [in_tr, st_tr, ho_tr]
    ho = run_trades(trades, legs, store(raw), cost_model(), sample="holdout")
    t = ho.trades.set_index("signal_month")
    assert list(t.index) == ["2024-11", "2024-12"]
    r_st = ref_trade(raw, ["MGM"], ["RRR"], -1.0, days[5], days[8], open_fills(raw, ["MGM", "RRR"], days[5]))
    r_ho = ref_trade(raw, ["MGM"], ["RRR"], 0.5, days[7], days[8], open_fills(raw, ["MGM", "RRR"], days[7]))
    assert_trade_row(t.loc["2024-11"], r_st)
    assert_trade_row(t.loc["2024-12"], r_ho)
    gross = add_into(add_into({}, r_st["gross_by_day"]), r_ho["gross_by_day"])
    cost = add_into(add_into({}, r_st["cost_by_day"]), r_ho["cost_by_day"])
    assert list(ho.daily.index) == days[5:9]
    assert_daily(ho.daily, gross, cost, {days[5]: 1.0, days[6]: 1.0, days[7]: 1.5, days[8]: 1.5})
    # partition: dev books only in_tr, holdout books only st_tr + ho_tr, 'all' books all three
    dev = run_trades(trades, legs, store(raw), cost_model(), sample="dev")
    allr = run_trades(trades, legs, store(raw), cost_model(), sample="all")
    assert dev.daily["net_pnl"].sum() + ho.daily["net_pnl"].sum() == pytest.approx(
        allr.daily["net_pnl"].sum(), abs=1e-6)

    def booked(r):
        return set(r.trades.loc[r.trades["skipped_reason"] == "", "signal_month"])
    assert booked(dev) == {"2024-10"} and booked(ho) == {"2024-11", "2024-12"}
    assert booked(allr) == {"2024-10", "2024-11", "2024-12"}


class _NoCachePrices:
    """Duck-typed price source WITHOUT PriceStore._basket_cov_for (e.g. a test stand-in), so the
    engine must take its documented pandas fallback for a multi-name beta."""

    def __init__(self, ps):
        self._ps = ps

    def __getattr__(self, name):
        if name == "_basket_cov_for":
            raise AttributeError(name)
        return getattr(self._ps, name)


@pytest.mark.parametrize("hedge", [["SPY"], ["RRR", "BYD"]])
def test_r4_multi_name_beta_cached_path_equals_fallback_and_hand(hedge):
    legs = LegSpec(long_basket=["MGM", "WYNN"], hedge=hedge, hedge_mode="beta")
    trs = [Trade("A", "2024-01", et("2024-03-01 08:00"), ("hold_days", 2), 1.0),
           Trade("B", "2024-02", et("2024-03-05 08:00"), ("hold_days", 2), -0.6)]   # later d0, same cache
    a = run_trades(trs, legs, store(), cost_model())
    b = run_trades(trs, legs, _NoCachePrices(store()), cost_model())
    assert not hasattr(_NoCachePrices(store()), "_basket_cov_for")
    for (_, ra), (_, rb), d0 in zip(a.trades.iterrows(), b.trades.iterrows(), (D0, D2)):
        beta = ref_beta(RAW, ["MGM", "WYNN"], hedge, d0)
        assert ra["hedge_ratio"] == pytest.approx(beta, abs=1e-9)
        assert rb["hedge_ratio"] == pytest.approx(beta, abs=1e-9)
        for k in ("gross_ret", "cost_ret", "net_ret", "basket_ret", "hedge_ret"):
            assert ra[k] == pytest.approx(rb[k], abs=1e-9), k
    pd.testing.assert_frame_equal(a.daily, b.daily, atol=1e-6)


# ---------------- seeded random book, reconciled trade by trade and day by day
def _all_minute_bars(raw):
    """Every symbol gets a full RTH 1-minute tape on every fixture day: 09:30..15:59 (390 bars),
    bar i open = that day's daily open + 0.01*i. So a 1m fill price is predictable by hand."""
    out = {}
    for sym, by_day in raw.items():
        out[sym] = pd.concat([minute_bars(sym, d, start="09:30", n=390, base=by_day[d]["open"])
                              for d in sorted(by_day)], ignore_index=True)
    return out


def _ref_fill(raw, sym, info):
    """Independent fill rule for the all-bars fixture: (price, session, source)."""
    days = sorted(raw[sym])
    day = pd.Timestamp(info.date())
    t_open = et(f"{day.date()} 09:30")
    t_close = et(f"{day.date()} 16:00")
    if day in raw[sym] and info <= t_open:                       # pre-market / exactly 09:30
        return raw[sym][day]["open"], day, "1m"
    if day in raw[sym] and info < t_close:                       # intraday
        m = math.ceil((info - t_open) / pd.Timedelta(minutes=1))
        if m <= 389:
            return raw[sym][day]["open"] + 0.01 * m, day, "1m"
        nxt = days[days.index(day) + 1]                         # after the 15:59 bar: next bar > 30 min away
        return raw[sym][nxt]["open"], nxt, "daily_open"
    nxt = next(d for d in days if d > day)                       # after the close / non-session day
    return raw[sym][nxt]["open"], nxt, "1m"


def _random_book(rng):
    trades = []
    for k in range(1, 15):
        i0 = rng.randint(3, 8)                       # entry day index H4..D4 (>= 2 pre-entry returns)
        kind = rng.choice(["pre", "intra", "late", "after"])
        if kind == "pre":
            info = et(f"{DAYS[i0].date()} 0{rng.randint(4, 9)}:{rng.randint(0, 29):02d}")
        elif kind == "intra":
            info = et(f"{DAYS[i0].date()} 09:30") + pd.Timedelta(seconds=rng.randint(1, 389 * 60))
        elif kind == "late":                         # past the last 15:59 bar -> next session daily open
            info = et(f"{DAYS[i0 - 1].date()} 15:59:30")
        else:                                        # after the close of the previous session
            info = et(f"{DAYS[i0 - 1].date()} 1{rng.randint(6, 9)}:05")
        hold = rng.randint(1, 9 - i0)                # exit at most D5
        if rng.random() < 0.3:
            rule = ("close_on", DAYS[i0 + hold].strftime("%Y-%m-%d"))
        else:
            rule = ("hold_days", hold)
        w = round(rng.uniform(-2.0, 2.0), 3) or 0.5
        trades.append(Trade(f"S{k}", "2024-01", info, rule, w))
    # every skip kind, which must contribute nothing
    trades.append(Trade("Z0", "2024-01", et("2024-03-04 08:00"), ("hold_days", 2), 0.0))
    trades.append(Trade("ZN", "2024-01", et("2024-03-04 08:00"), ("hold_days", 2), float("nan")))
    trades.append(Trade("EB", "2024-01", et("2024-03-05 08:00"), ("close_on", "2024-03-04"), 1.0))
    rng.shuffle(trades)
    return trades


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("hedge,mode", [(["RRR", "BYD"], "dollar"), (["SPY"], "beta"),
                                        (["RRR", "BYD"], "beta"), ([], "none")])
def test_r4_random_book_reconciles_by_hand(seed, hedge, mode):
    rng = random.Random(seed * 101 + len(hedge) + len(mode))
    trades = _random_book(rng)
    minute = _all_minute_bars(RAW)
    basket = ["MGM", "WYNN"]
    legs = LegSpec(long_basket=basket, hedge=hedge, hedge_mode=mode)
    res = run_trades(trades, legs, store(minute=minute), cost_model(), base_notional=750_000.0)
    rows = res.trades.set_index("sleeve")
    assert len(rows) == len(trades)
    gross, cost, expo = {}, {}, {}
    for tr in trades:
        row = rows.loc[tr.sleeve]
        if tr.sleeve in ("Z0", "ZN"):
            assert row["skipped_reason"] == "zero_weight"
            continue
        legs_syms = basket + hedge
        f = {s: _ref_fill(RAW, s, tr.info_ts) for s in legs_syms}
        _px, d0, src = f["MGM"]
        assert row["d0"] == d0 and row["fill_source"] == src, tr
        assert row["entry_ts"] >= tr.info_ts
        if tr.exit_rule[0] == "close_on":
            d1 = pd.Timestamp(tr.exit_rule[1])
        else:
            d1 = DAYS[DAYS.index(d0) + tr.exit_rule[1]] if DAYS.index(d0) + tr.exit_rule[1] < len(DAYS) else None
            assert d1 is not None, ("fixture too short for", tr)
        if d1 <= d0:
            assert row["skipped_reason"] == "exit_before_entry", tr
            continue
        assert row["skipped_reason"] == "" and row["d1"] == d1, tr
        hr = ref_beta(RAW, basket, hedge, d0) if mode == "beta" else 1.0
        assert row["hedge_ratio"] == pytest.approx(hr if hedge else 0.0, abs=1e-9)
        ref = ref_trade(RAW, basket, hedge, tr.weight, d0, d1, {s: f[s][0] for s in legs_syms},
                        hedge_ratio=hr, base=750_000.0)
        assert_trade_row(row, ref)
        add_into(gross, ref["gross_by_day"])
        add_into(cost, ref["cost_by_day"])
        for d in DAYS:
            if d0 <= d <= d1:
                expo[d] = expo.get(d, 0.0) + abs(tr.weight)
    assert list(res.daily.index) == [d for d in DAYS if min(expo) <= d <= max(expo)]
    assert_daily(res.daily, gross, cost, expo, base=750_000.0)
