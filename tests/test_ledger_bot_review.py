"""
test_ledger_bot_review.py -- independent skeptical TESTER review (rounds 1-5; round 5 at the bottom) of the ledger_bot job:
    src/lib/ledger.py, src/bot/{strategy,paper_broker,run_bot}.py

Round 2 (bottom of the file, section "ROUND 2") re-checks the round-1 fixes and adds:
  - a hand-checked 2-trade PAPER-BROKER book (borrow / dividends / fees vs the ledger),
  - an exact, netting-aware replay-parity check (fill by fill, dollar for dollar),
  - a mutation test proving the parity report is no longer vacuous,
  - new findings (xfail strict): parity report false negatives (default costs; window that ends
    before the full backtest ends), pre-market look-ahead in target_positions, --mode paper
    crashing on realistic end-of-day data, reconcile() never looking at the fills.
The replay fixtures are module-scoped and isolated from the real data/corporate_actions.csv.

Everything here is synthetic: hand-typed prices, a hand-typed model_data frame, and this file's
OWN small fake engine (`review_fake_run_trades`, written from notes/ENGINE_SPEC.md, independent of
the builder's fake in tests/test_ledger_bot.py). The real src.lib.engine.run_trades is never run.

Plain tests = behaviour the review confirmed is correct.
`xfail(strict=True)` tests = DEFECTS found by this review: they are expected to fail against the
current code. When a defect is fixed the test XPASSes, which (strict=True) turns into a failure as
a reminder to delete the xfail marker.

Review focus (from the task):
  1. hand-check a 2-trade ledger (shares, cash, fees, borrow, dividend, realized/unrealized)
  2. reconciliation invariant
  3. replay parity on synthetic data
  4. live mode cannot send orders without BOTH the flag and creds
  5. strategy.target_positions only uses data public as of as_of_ts (perturb future data)
"""
from __future__ import annotations

import socket
import sys
import types

import numpy as np
import pandas as pd
import pytest

from src.config import TZ
from src.lib import calendar as cal
from src.lib import ledger as L
from src.lib.costs import CostModel
from src.lib.engine import LegSpec
from src.lib.prices import PriceStore
from src.bot import run_bot
from src.bot import strategy as strat
from src.bot.paper_broker import PaperBroker

TOL = 1e-6
NO_ACTIONS = pd.DataFrame(columns=["date", "ticker", "dividend", "split_ratio"])


# =================================================================================================
# Small helpers (independent of the builder's test file)
# =================================================================================================
def et(s):
    """'2024-03-01 09:30' -> tz-aware America/New_York timestamp."""
    return pd.Timestamp(s, tz=TZ)


def make_store(bars: dict) -> PriceStore:
    """bars = {sym: {date_str: (open, close)}} -> PriceStore with daily data only (minute={} means
    'no minute data', so every fill uses the daily-open fallback)."""
    rows = []
    for sym, by_day in bars.items():
        for d, (o, c) in by_day.items():
            rows.append({"date": pd.Timestamp(d), "ticker": sym, "open": o, "high": max(o, c),
                         "low": min(o, c), "close": c, "adj_close": c, "volume": 1e6,
                         "dollar_volume": 5e7})
    return PriceStore(daily=pd.DataFrame(rows), minute={})


class Res:
    """Duck-typed BacktestResult (only .trades and .daily are read by ledger.py)."""
    def __init__(self, trades, daily):
        self.trades, self.daily = trades, daily


def trade_row(sleeve, info_ts, d0, d1, weight, hedge_ratio=1.0):
    return {"sleeve": sleeve, "signal_month": "2024-02", "info_ts": info_ts, "entry_ts": info_ts,
            "d0": pd.Timestamp(d0), "d1": pd.Timestamp(d1), "weight": weight, "gross_ret": np.nan,
            "cost_ret": np.nan, "net_ret": np.nan, "basket_ret": np.nan, "hedge_ret": np.nan,
            "hedge_ratio": hedge_ratio, "fill_source": "daily_open", "skipped_reason": ""}


def review_fake_run_trades(trades, legs, prices, costs, base_notional=1_000_000.0, sample="all"):
    """
    Minimal from-spec fake of engine.run_trades (ENGINE_SPEC "Accounting"), dollar/none hedge only:
    entry = prices.entry_price(sym, info_ts); d0 = first basket leg's fill date; exit at the
    unadjusted close of d1; daily MTM (first day close/fill-1, then adj_close ratios); side_cost
    at d0 and d1 using sigma/ADV before d0; borrow on short legs for calendar days d0->d1 at d1.
    """
    rows, daily = [], {}
    for tr in trades:
        uf = legs.universe_filter
        basket = [s for s in legs.long_basket if uf is None or uf(s, tr.info_ts)]
        hedge = [] if legs.hedge_mode == "none" else [s for s in legs.hedge if uf is None or uf(s, tr.info_ts)]
        fills = {s: prices.entry_price(s, tr.info_ts) for s in basket + hedge}
        d0 = pd.Timestamp(fills[basket[0]][1]).tz_localize(None).normalize()
        if tr.exit_rule[0] == "close_on":
            d1 = cal.next_trading_day(tr.exit_rule[1], include_self=True)
        else:
            d1 = cal.shift_trading_days(d0, int(tr.exit_rule[1]))
        row = trade_row(tr.sleeve, tr.info_ts, d0, d1, tr.weight, 1.0 if hedge else 0.0)
        row["signal_month"] = tr.signal_month
        if d1 <= d0:
            row["skipped_reason"] = "exit_before_entry"
            rows.append(row)
            continue
        notional = {s: tr.weight * base_notional / len(basket) for s in basket}
        for s in hedge:
            notional[s] = -tr.weight * base_notional / len(hedge)
        for s, n in notional.items():
            px = fills[s][0]
            value, prev = n, None
            for d in cal.trading_days(d0, d1):
                r = prices.close(s, d) / px - 1 if prev is None else prices.adj_close(s, d) / prices.adj_close(s, prev) - 1
                daily[d] = daily.get(d, 0.0) + value * r
                value *= 1 + r
                prev = d
            sig, adv = prices.sigma_adv(s, d0)
            side = costs.side_cost(s, abs(n), sig, adv) * abs(n)
            daily[d0] = daily.get(d0, 0.0) - side
            daily[d1] = daily.get(d1, 0.0) - side
            if n < 0:
                daily[d1] -= costs.borrow_cost(abs(n), (d1 - d0).days)
        rows.append(row)
    daily_df = pd.DataFrame({"net_pnl": pd.Series(daily)}).sort_index()
    return Res(pd.DataFrame(rows), daily_df)


# --- synthetic model_data + prices for strategy / replay tests -----------------------------------
def synthetic_model_data(n_months=20, seed=3) -> pd.DataFrame:
    """model_data.csv-shaped frame with real NYSE-session release dates (same lags as D3)."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in pd.period_range("2022-09", periods=n_months, freq="M"):
        end = pd.Timestamp(m.end_time).normalize()
        rows.append({
            "month": str(m), "covid_flag": 0,
            "excess_natl": rng.normal(0, 1), "longrange_excess_natl": rng.normal(0, 1),
            "lr_share_chg": rng.normal(0, 1), "hold_luck": rng.normal(0, 1.5),
            "opsnet_public": cal.next_trading_day(end + pd.Timedelta(days=20)),
            "ngcb_public": cal.next_trading_day(end + pd.Timedelta(days=27)),
            "tfmsc_live_public": cal.next_trading_day(end, include_self=False),
            "tfmsc_conservative_public": cal.next_trading_day(end + pd.Timedelta(days=31)),
        })
    df = pd.DataFrame(rows)
    # force a few strong signals in the tradeable tail so there are guaranteed live trades
    df.loc[df.index[-4], "excess_natl"] = 6.0
    df.loc[df.index[-3], "longrange_excess_natl"] = -6.0
    df.loc[df.index[-2], "hold_luck"] = 9.0
    return df


def synthetic_prices(md: pd.DataFrame, seed=11, bump_after=None, bump_seed=99) -> PriceStore:
    """Random-walk OHLC for CORE + HEDGE_PRIMARY. If `bump_after` (a date) is given, every bar
    strictly AFTER that date is replaced by unrelated random numbers (future perturbation), and
    the bump_after session's own close (not its open) is also perturbed."""
    start = cal.prev_trading_day(pd.Timestamp(md["tfmsc_live_public"].min()) - pd.Timedelta(days=120))
    end = cal.next_trading_day(pd.Timestamp(md["ngcb_public"].max()) + pd.Timedelta(days=60))
    days = cal.trading_days(start, end)
    rng = np.random.default_rng(seed)
    rng_b = np.random.default_rng(bump_seed)
    bars = {}
    for sym, base in [("MGM", 40.0), ("WYNN", 100.0), ("RRR", 50.0), ("BYD", 60.0)]:
        px, by = base, {}
        for d in days:
            o = px * (1 + rng.normal(0, 0.004))
            c = o * (1 + rng.normal(0, 0.01))
            px = c
            if bump_after is not None:
                ba = pd.Timestamp(bump_after).normalize()
                if d > ba:
                    o, c = base * rng_b.uniform(0.3, 3.0), base * rng_b.uniform(0.3, 3.0)
                elif d == ba:
                    c = c * rng_b.uniform(0.3, 3.0)
            by[str(d.date())] = (o, c)
        bars[sym] = by
    return make_store(bars)


# =================================================================================================
# 1. Hand-checked 2-trade ledger
# =================================================================================================
# Two overlapping dollar-hedged trades on the same names (long MGM / short RRR):
#   T1 sleeve A, weight 1.0, enters 2024-03-01 open, exits 2024-03-07 close
#   T2 sleeve B, weight 0.5, enters 2024-03-04 open, exits 2024-03-06 close
# Opens differ from closes so the test proves entries use the OPEN and exits / marks the CLOSE.
DAYS = ["2024-03-01", "2024-03-04", "2024-03-05", "2024-03-06", "2024-03-07"]
MGM_OC = [(40.0, 40.5), (42.0, 41.5), (41.2, 41.0), (43.5, 44.0), (43.8, 43.0)]
RRR_OC = [(50.0, 50.2), (49.0, 49.5), (50.5, 51.0), (50.2, 50.0), (51.5, 52.0)]
# Dividends: MGM ex 2024-03-04 $0.30 (T1 holds it; T2 enters ON the ex-date at the open -> none)
#            RRR ex 2024-03-06 $0.20 (both are short through it -> both are debited)
ACTIONS = pd.DataFrame([
    {"date": pd.Timestamp("2024-03-04"), "ticker": "MGM", "dividend": 0.30, "split_ratio": 0.0},
    {"date": pd.Timestamp("2024-03-06"), "ticker": "RRR", "dividend": 0.20, "split_ratio": 0.0},
])
FEE_FRAC = 3e-4          # 1 bp commission + 2 bps half-spread, impact_k = 0
BORROW = 0.10            # 10%/yr so borrow is visible


def _two_trade_ledger():
    prices = make_store({"MGM": dict(zip(DAYS, MGM_OC)), "RRR": dict(zip(DAYS, RRR_OC))})
    costs = CostModel(fee_bps=1.0, half_spread_bps={}, default_half_spread_bps=2.0, spread_mult=1.0,
                      impact_k=0.0, borrow_annual=BORROW)
    legs = LegSpec(long_basket=["MGM"], hedge=["RRR"], hedge_mode="dollar")
    trades = pd.DataFrame([
        trade_row("A", et("2024-03-01 09:30"), "2024-03-01", "2024-03-07", 1.0),
        trade_row("B", et("2024-03-04 09:30"), "2024-03-04", "2024-03-06", 0.5),
        # a skipped trade must leave no fills at all
        {**trade_row("C", et("2024-03-05 09:30"), "2024-03-05", "2024-03-05", 1.0),
         "skipped_reason": "exit_before_entry"},
    ])
    res = Res(trades, pd.DataFrame(columns=["net_pnl"]))
    ledger = L.build_ledger(res, legs, prices, costs, base_notional=1_000_000.0,
                            start_capital=10_000_000.0, corporate_actions=ACTIONS)
    return ledger, res


# ---- hand arithmetic (no module code) -----------------------------------------------------------
T1_MGM, T1_RRR = int(1_000_000 / 40.0), int(-1_000_000 / 50.0)    # 25000, -20000
T2_MGM, T2_RRR = int(500_000 / 42.0), int(-500_000 / 49.0)        # 11904, -10204 (toward zero)
ENTRY_NOTIONALS = [T1_MGM * 40.0, T1_RRR * 50.0, T2_MGM * 42.0, T2_RRR * 49.0]
EXIT_NOTIONALS = [T2_MGM * 44.0, T2_RRR * 50.0, T1_MGM * 43.0, T1_RRR * 52.0]
ENTRY_FEES = FEE_FRAC * sum(abs(n) for n in ENTRY_NOTIONALS)
EXIT_FEES = FEE_FRAC * sum(abs(n) for n in EXIT_NOTIONALS)
BORROW_T1 = abs(T1_RRR * 50.0) * BORROW * 6 / 365        # 03-01 -> 03-07 = 6 calendar days
BORROW_T2 = abs(T2_RRR * 49.0) * BORROW * 2 / 365        # 03-04 -> 03-06 = 2 calendar days
DIV_MGM = T1_MGM * 0.30                                  # only T1 (T2 bought ON the ex-date)
DIV_RRR = (T1_RRR + T2_RRR) * 0.20                       # negative: shorts pay
REALIZED = (T1_MGM * (43 - 40) + T2_MGM * (44 - 42)      # per-trade P&L == avg-cost total once flat
            + T1_RRR * (52 - 50) + T2_RRR * (50 - 49))


def test_hand_ledger_shares_sides_and_fees():
    (fills, _pos, _acct), _ = _two_trade_ledger()
    assert T2_MGM == 11904 and T2_RRR == -10204  # truncation toward zero (not round-half)
    assert len(fills) == 8, "2 trades x 2 legs x (open, close); the skipped trade must add none"
    got = {(r.sleeve, r.symbol, r.side): (r.shares, r.price) for r in fills.itertuples()}
    assert got[("A", "MGM", "BUY")] == (T1_MGM, 40.0)
    assert got[("A", "RRR", "SHORT")] == (T1_RRR, 50.0)
    assert got[("A", "MGM", "SELL")] == (-T1_MGM, 43.0)
    assert got[("A", "RRR", "COVER")] == (-T1_RRR, 52.0)
    assert got[("B", "MGM", "BUY")] == (T2_MGM, 42.0)
    assert got[("B", "RRR", "SHORT")] == (T2_RRR, 49.0)
    assert got[("B", "MGM", "SELL")] == (-T2_MGM, 44.0)
    assert got[("B", "RRR", "COVER")] == (-T2_RRR, 50.0)
    # fee split: commission 1bp, spread 2bp, impact 0 -- each fill
    for r in fills.itertuples():
        assert r.fee_commission == pytest.approx(1e-4 * abs(r.notional), abs=TOL)
        assert r.fee_spread == pytest.approx(2e-4 * abs(r.notional), abs=TOL)
        assert r.fee_impact == 0.0
        assert r.fee_total == pytest.approx(r.fee_commission + r.fee_spread + r.fee_impact, abs=TOL)
        assert isinstance(r.shares, (int, np.integer))
    assert fills["fee_total"].sum() == pytest.approx(ENTRY_FEES + EXIT_FEES, abs=TOL)
    # exits are stamped at the session close of d1; entries at the 09:30 open
    exits = fills[fills["side"].isin(["SELL", "COVER"])]
    assert all(pd.Timestamp(t).hour == 16 for t in exits["ts"])


def test_hand_ledger_mid_trade_snapshot_2024_03_05():
    (_f, pos, acct), _ = _two_trade_ledger()
    a = acct.set_index("date").loc[pd.Timestamp("2024-03-05")]
    mgm_sh, rrr_sh = T1_MGM + T2_MGM, T1_RRR + T2_RRR
    mgm_cost, rrr_cost = T1_MGM * 40.0 + T2_MGM * 42.0, T1_RRR * 50.0 + T2_RRR * 49.0
    long_mv, short_mv = mgm_sh * 41.0, -rrr_sh * 51.0
    unreal = (mgm_sh * 41.0 - mgm_cost) + (rrr_sh * 51.0 - rrr_cost)
    cash = 10_000_000.0 - sum(ENTRY_NOTIONALS) - ENTRY_FEES + DIV_MGM
    assert a["cash"] == pytest.approx(cash, abs=TOL)
    assert a["long_mv"] == pytest.approx(long_mv, abs=TOL)
    assert a["short_mv"] == pytest.approx(short_mv, abs=TOL)
    assert a["gross_exposure"] == pytest.approx(long_mv + short_mv, abs=TOL)
    assert a["net_exposure"] == pytest.approx(long_mv - short_mv, abs=TOL)
    assert a["unrealized_pnl"] == pytest.approx(unreal, abs=TOL)
    assert a["realized_pnl"] == pytest.approx(0.0, abs=TOL)
    assert a["dividends"] == pytest.approx(DIV_MGM, abs=TOL)
    assert a["borrow_cost"] == pytest.approx(0.0, abs=TOL)     # booked at each trade's d1
    equity = cash + long_mv - short_mv
    assert a["equity"] == pytest.approx(equity, abs=TOL)
    assert a["leverage"] == pytest.approx((long_mv + short_mv) / equity, rel=1e-12)
    assert a["net_pnl"] == pytest.approx(equity - 10_000_000.0, abs=TOL)
    # moving-average cost on the ALL book; per-sleeve attribution books keep each trade's own cost
    p = pos[pos["date"] == pd.Timestamp("2024-03-05")].set_index(["symbol", "sleeve"])
    assert p.loc[("MGM", "ALL"), "shares"] == mgm_sh
    assert p.loc[("MGM", "ALL"), "avg_cost"] == pytest.approx(mgm_cost / mgm_sh, rel=1e-12)
    assert p.loc[("RRR", "ALL"), "avg_cost"] == pytest.approx(rrr_cost / rrr_sh, rel=1e-12)
    assert p.loc[("MGM", "A"), "shares"] == T1_MGM and p.loc[("MGM", "A"), "avg_cost"] == 40.0
    assert p.loc[("MGM", "B"), "shares"] == T2_MGM and p.loc[("MGM", "B"), "avg_cost"] == 42.0
    # drawdown is equity vs its running max
    eq = acct["equity"]
    assert np.allclose(acct["drawdown"], eq / eq.cummax() - 1.0)


def test_hand_ledger_after_T2_exit_partial_realization_2024_03_06():
    """After T2 closes on 03-06 the ALL book realizes T2's slice at the BLENDED average cost."""
    (_f, _pos, acct), _ = _two_trade_ledger()
    a = acct.set_index("date").loc[pd.Timestamp("2024-03-06")]
    mgm_avg = (T1_MGM * 40.0 + T2_MGM * 42.0) / (T1_MGM + T2_MGM)
    rrr_avg = (T1_RRR * 50.0 + T2_RRR * 49.0) / (T1_RRR + T2_RRR)
    realized = T2_MGM * (44.0 - mgm_avg) + T2_RRR * (50.0 - rrr_avg)
    unreal = T1_MGM * (44.0 - mgm_avg) + T1_RRR * (50.0 - rrr_avg)
    assert a["realized_pnl"] == pytest.approx(realized, abs=1e-6)
    assert a["unrealized_pnl"] == pytest.approx(unreal, abs=1e-6)
    assert a["borrow_cost"] == pytest.approx(BORROW_T2, abs=TOL)
    assert a["dividends"] == pytest.approx(DIV_MGM + DIV_RRR, abs=TOL)


def test_hand_ledger_final_totals():
    (fills, _pos, acct), _ = _two_trade_ledger()
    last = acct.iloc[-1]
    assert last["date"] == pd.Timestamp("2024-03-07")
    assert last["long_mv"] == 0.0 and last["short_mv"] == 0.0 and last["unrealized_pnl"] == 0.0
    assert last["realized_pnl"] == pytest.approx(REALIZED, abs=1e-6)
    assert last["fees_total"] == pytest.approx(ENTRY_FEES + EXIT_FEES, abs=TOL)
    assert last["borrow_cost"] == pytest.approx(BORROW_T1 + BORROW_T2, abs=TOL)
    assert last["dividends"] == pytest.approx(DIV_MGM + DIV_RRR, abs=TOL)
    net = REALIZED - (ENTRY_FEES + EXIT_FEES) - (BORROW_T1 + BORROW_T2) + DIV_MGM + DIV_RRR
    assert last["net_pnl"] == pytest.approx(net, abs=1e-6)
    assert last["cash"] == pytest.approx(10_000_000.0 + net, abs=1e-6)   # flat -> equity == cash


# =================================================================================================
# 2. Reconciliation invariant
# =================================================================================================
def test_reconcile_identity_every_day_and_from_fills_alone():
    """equity_t - equity_0 == net_pnl == realized + unrealized - fees - borrow + dividends (every
    row), and -- independently of the PositionBook -- the flat end state equals pure fill cash flows."""
    (fills, pos, acct), res = _two_trade_ledger()
    lhs = acct["equity"] - 10_000_000.0
    rhs = acct["realized_pnl"] + acct["unrealized_pnl"] - acct["fees_total"] - acct["borrow_cost"] + acct["dividends"]
    assert np.allclose(lhs, acct["net_pnl"], atol=1e-6)
    assert np.allclose(rhs, acct["net_pnl"], atol=1e-6)
    from_fills = (-fills["notional"].sum() - fills["fee_total"].sum()
                  - acct["borrow_cost"].iloc[-1] + acct["dividends"].iloc[-1])
    assert acct["net_pnl"].iloc[-1] == pytest.approx(from_fills, abs=1e-6)
    rc = L.reconcile((fills, pos, acct), res)
    assert rc["equity_change_matches_net_pnl"] is True and rc["n_fills"] == 8


def test_reconcile_daily_path_vs_fake_engine_within_share_rounding_bound():
    """With a short hedge + borrow and no dividends, the ledger's cumulative net P&L must track the
    (continuous-notional) engine's cumulative daily net P&L on EVERY day, not only at the end,
    within a share-rounding bound: each leg's rounding leftover is < 1 share's price."""
    from src.lib.engine import Trade
    days = cal.trading_days("2024-03-01", "2024-04-15")
    rng = np.random.default_rng(5)
    bars = {}
    for sym, base in [("MGM", 41.37), ("WYNN", 97.13), ("RRR", 53.71), ("BYD", 61.9)]:
        px, by = base, {}
        for d in days:
            o = px * (1 + rng.normal(0, 0.003)); c = o * (1 + rng.normal(0, 0.012)); px = c
            by[str(d.date())] = (o, c)
        bars[sym] = by
    prices = make_store(bars)
    costs = CostModel(fee_bps=1.0, half_spread_bps={}, default_half_spread_bps=3.0, spread_mult=1.0,
                      impact_k=0.0, borrow_annual=0.05)
    legs = LegSpec(long_basket=["MGM", "WYNN"], hedge=["RRR", "BYD"], hedge_mode="dollar")
    trades = [
        Trade("A", "2024-02", et("2024-03-04 17:00"), ("close_on", pd.Timestamp("2024-03-28")), 1.37),
        Trade("C", "2024-02", et("2024-03-12 17:00"), ("hold_days", 10), -1.0),
    ]
    res = review_fake_run_trades(trades, legs, prices, costs)
    fills, pos, acct = L.build_ledger(res, legs, prices, costs, corporate_actions=NO_ACTIONS)
    eng_cum = res.daily["net_pnl"].cumsum()
    led = acct.set_index("date")["net_pnl"]
    common = eng_cum.index.intersection(led.index)
    assert len(common) == len(eng_cum)
    # bound: per leg, leftover notional < price; it can earn at most |max cum move| + 2 fees + borrow
    bound = 0.0
    for sym in ["MGM", "WYNN", "RRR", "BYD"]:
        closes = np.array([v[1] for v in bars[sym].values()])
        bound += 2 * closes.max() * (np.abs(closes / closes.min() - 1).max() + 2 * 4e-4 + 0.01)
    worst = (led.loc[common] - eng_cum.loc[common]).abs().max()
    assert worst < bound, (worst, bound)
    rc = L.reconcile((fills, pos, acct), res)
    assert abs(rc["residual_dollars"]) < bound
    assert abs(rc["residual_dollars"] - (led.iloc[-1] - eng_cum.iloc[-1])) < 1e-6


# =================================================================================================
# 3. Replay parity on synthetic data
# =================================================================================================
LINEAR_COSTS = CostModel(fee_bps=1.0, half_spread_bps={}, default_half_spread_bps=2.0, spread_mult=1.0,
                         impact_k=0.0, borrow_annual=0.01)


def _run_replay_isolated(out_dir, costs, start=None, end=None, md=None, prices=None):
    """run_bot.run_replay on the synthetic fixture with the review's fake engine. run_replay has no
    corporate_actions argument, so both build_ledger and PaperBroker would otherwise read the REAL
    data/corporate_actions.csv (real MGM/RRR dividends leaking into a synthetic test); they are
    patched to 'no corporate actions' here."""
    md = synthetic_model_data() if md is None else md
    prices = synthetic_prices(md) if prices is None else prices
    start = cal.next_trading_day(pd.Timestamp(md["tfmsc_live_public"].min())) if start is None else start
    end = cal.next_trading_day(pd.Timestamp(md["ngcb_public"].max()) + pd.Timedelta(days=45)) if end is None else end
    import src.bot.paper_broker as pb
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(L, "load_corporate_actions", lambda path=None: NO_ACTIONS.copy())
        mp.setattr(pb, "load_corporate_actions", lambda path=None: NO_ACTIONS.copy())
        report = run_bot.run_replay(start, end, md, prices, costs, legs=strat.DEFAULT_LEGS,
                                    run_trades_fn=review_fake_run_trades, sample="all", out_dir=out_dir)
    trades = run_bot.build_reference_trades(md)
    res = review_fake_run_trades(trades, strat.DEFAULT_LEGS, prices, costs)
    ledger = L.build_ledger(res, strat.DEFAULT_LEGS, prices, costs, corporate_actions=NO_ACTIONS)
    broker_fills = pd.read_csv(out_dir / "paper_ledger_fills.csv")
    broker_acct = pd.read_csv(out_dir / "paper_ledger_account.csv", parse_dates=["date"])
    return report, ledger, broker_fills, broker_acct, trades, start, end


@pytest.fixture(scope="module")
def base_replay(tmp_path_factory):
    """ONE replay of the round-1 fixture (linear costs, 1% borrow), shared by every test that only
    reads it -- a replay costs ~2 minutes on this machine."""
    return _run_replay_isolated(tmp_path_factory.mktemp("replay_base"), LINEAR_COSTS)



def _eod_holdings(fills: pd.DataFrame, sessions) -> pd.DataFrame:
    """End-of-session signed share holdings per symbol, from a fills blotter."""
    f = fills.copy()
    f["d"] = pd.to_datetime(f["ts"], utc=True).dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()
    daily = f.groupby(["d", "symbol"])["shares"].sum().unstack(fill_value=0)
    return daily.reindex(sessions, fill_value=0).cumsum().fillna(0).astype(int)


def test_replay_entries_match_backtest_entry_fills(base_replay):
    """What DOES match: every backtest entry fill (session, symbol, signed shares, price) shows up in
    the replay's blotter on the same session at the same price whenever no risk limit interfered.
    This is checked on the FIRST trade only (before any overlap), where nothing can interfere."""
    report, (lfills, _p, _a), bfills, _ba, trades, *_ = base_replay
    assert len(trades) >= 6, "fixture must generate a real multi-trade book"
    first = lfills[lfills["trade_id"] == lfills["trade_id"].min()]
    first_open = first[first["side"].isin(["BUY", "SHORT"])]
    bf = bfills.copy()
    bf["ts"] = pd.to_datetime(bf["ts"], utc=True)
    for r in first_open.itertuples():
        hit = bf[(bf["symbol"] == r.symbol) & (bf["ts"] == pd.Timestamp(r.ts).tz_convert("UTC"))]
        assert len(hit) == 1 and hit.iloc[0]["shares"] == r.shares
        assert hit.iloc[0]["price"] == pytest.approx(r.price, rel=1e-12)


def test_replay_end_of_day_holdings_match_backtest_every_session(base_replay):
    # FIXED (was a REVIEW FINDING, xfail strict). Both causes are addressed: (a) run_replay now
    # makes an explicit CLOSE-time call each session (`shares_held_through` + PaperBroker's
    # price_mode="close"), flattening an exit AT that session's close instead of waiting for the
    # next session's open; (b) run_replay passes `allow_risk_violations=True` -- the backtest it
    # must reproduce never applies a risk limit, so replay no longer enforces one either.
    report, (lfills, _p, _a), bfills, _ba, _t, start, end = base_replay
    sessions = cal.trading_days(start, cal.shift_trading_days(end, 1))
    led = _eod_holdings(lfills, sessions)
    bro = _eod_holdings(bfills, sessions)
    cols = sorted(set(led.columns) | set(bro.columns))
    led, bro = led.reindex(columns=cols, fill_value=0), bro.reindex(columns=cols, fill_value=0)
    mismatched_days = (led != bro).any(axis=1)
    assert not mismatched_days.any(), led[mismatched_days].join(bro[mismatched_days], rsuffix="_replay").head()


# Round-1 test `test_replay_parity_report_is_not_a_false_positive` was REPLACED in round 2 by
# `test_r2_replay_fills_equal_netted_backtest_fills_exactly` + `test_r2_parity_report_catches_a_
# one_day_divergence` (see ROUND 2). Its premise (raw fill COUNTS must be equal) is wrong for a
# net-position bot; but the builder's xfail reason also claimed the replay's net P&L "agrees
# within $1" -- on this fixture the gap is ~$4.2k (all of it explained by same-timestamp netting of
# fees and borrow, which the round-2 test proves exactly).


# =================================================================================================
# 4. Live mode cannot send orders without BOTH the flag and creds
# =================================================================================================
@pytest.fixture
def no_network_no_paper(monkeypatch):
    """Block sockets and replace run_paper so nothing real (data/network) can happen; record calls."""
    calls = {"paper": 0, "connect": 0}

    def fake_paper(**kw):
        calls["paper"] += 1
        return {"targets": {"MGM": 100}}

    def boom(*a, **k):
        calls["connect"] += 1
        raise RuntimeError("network blocked by test")

    monkeypatch.setattr(run_bot, "run_paper", fake_paper)
    monkeypatch.setattr(socket.socket, "connect", boom)
    monkeypatch.delenv("WEBULL_APP_KEY", raising=False)
    monkeypatch.delenv("WEBULL_APP_SECRET", raising=False)
    return calls


@pytest.mark.parametrize("flag,env", [
    (False, {}),
    (True, {}),
    (False, {"WEBULL_APP_KEY": "k", "WEBULL_APP_SECRET": "s"}),
    (True, {"WEBULL_APP_KEY": "k"}),
    (True, {"WEBULL_APP_SECRET": "s"}),
    (True, {"WEBULL_APP_KEY": "", "WEBULL_APP_SECRET": ""}),
])
def test_live_refuses_unless_flag_and_both_creds(no_network_no_paper, flag, env):
    with pytest.raises(run_bot.LiveTradingRefused):
        run_bot.run_live(flag, env=env)
    assert no_network_no_paper["paper"] == 0, "refusal must happen BEFORE any planning/data access"
    assert no_network_no_paper["connect"] == 0


def test_live_with_flag_and_creds_still_never_routes_an_order(no_network_no_paper):
    before = set(sys.modules)
    with pytest.raises(NotImplementedError):
        run_bot.run_live(True, env={"WEBULL_APP_KEY": "k", "WEBULL_APP_SECRET": "s"})
    new_mods = set(sys.modules) - before
    assert not [m for m in new_mods if "webull" in m.lower()], new_mods
    assert no_network_no_paper["connect"] == 0


def test_live_cli_exit_codes(no_network_no_paper, monkeypatch, capsys):
    assert run_bot.main(["--mode", "live"]) == 2                                   # nothing set
    assert run_bot.main(["--mode", "live", "--i-understand-real-money"]) == 2       # flag only
    monkeypatch.setenv("WEBULL_APP_KEY", "k")
    monkeypatch.setenv("WEBULL_APP_SECRET", "s")
    assert run_bot.main(["--mode", "live"]) == 2                                   # creds only
    assert no_network_no_paper["paper"] == 0
    assert run_bot.main(["--mode", "live", "--i-understand-real-money"]) == 3      # stub, no order
    out = capsys.readouterr().out
    assert out.count("REFUSED") == 3 and "NOT IMPLEMENTED" in out


def test_run_bot_source_has_no_live_broker_import():
    import inspect
    src = inspect.getsource(run_bot)
    code_lines = [ln for ln in src.splitlines() if ln.strip().startswith(("import ", "from "))]
    assert not [ln for ln in code_lines if "webull" in ln.lower()], code_lines


# =================================================================================================
# 5. target_positions only uses data public as of as_of_ts
# =================================================================================================
# column -> (release-calendar column, time of day it becomes public) per docs/DECISIONS.md D3
PUBLIC_RULES = {
    "excess_natl": ("opsnet_public", "17:00"),
    "longrange_excess_natl": ("tfmsc_live_public", "09:30"),
    "lr_share_chg": ("tfmsc_live_public", "09:30"),
    "hold_luck": ("ngcb_public", "17:00"),
}


def _perturb_future_rows(md: pd.DataFrame, as_of: pd.Timestamp, seed=0) -> pd.DataFrame:
    """Replace every value not yet public at as_of with garbage, and append 3 fully-future months."""
    rng = np.random.default_rng(seed)
    out = md.copy()
    for col, (pub_col, hhmm) in PUBLIC_RULES.items():
        pub_ts = pd.to_datetime(out[pub_col]).apply(lambda d: pd.Timestamp(f"{d.date()} {hhmm}", tz=TZ))
        future = pub_ts > as_of
        out.loc[future, col] = rng.normal(0, 25, future.sum())
    last = pd.Period(out["month"].iloc[-1], freq="M")
    extra = []
    for k in range(1, 4):
        m = last + k
        end = pd.Timestamp(m.end_time).normalize()
        extra.append({"month": str(m), "covid_flag": 0, "excess_natl": 50.0,
                      "longrange_excess_natl": -50.0, "lr_share_chg": 9.0, "hold_luck": -50.0,
                      "opsnet_public": cal.next_trading_day(end + pd.Timedelta(days=20)),
                      "ngcb_public": cal.next_trading_day(end + pd.Timedelta(days=27)),
                      "tfmsc_live_public": cal.next_trading_day(end, include_self=False),
                      "tfmsc_conservative_public": cal.next_trading_day(end + pd.Timedelta(days=31))})
    return pd.concat([out, pd.DataFrame(extra)], ignore_index=True)


def _as_of_points(md):
    """Decision moments around every release: 09:30 and 12:00 on each public date and the next
    session, plus 17:00 on the public date itself."""
    pts = set()
    for col in ["opsnet_public", "ngcb_public", "tfmsc_live_public"]:
        for d in pd.to_datetime(md[col]).iloc[-8:]:
            nxt = cal.next_trading_day(d)
            for day, hhmm in [(d, "09:30"), (d, "12:00"), (d, "17:00"), (nxt, "09:30"), (nxt, "12:00")]:
                pts.add(pd.Timestamp(f"{day.date()} {hhmm}", tz=TZ))
    return sorted(pts)


def test_target_positions_unchanged_when_future_data_is_perturbed():
    md = synthetic_model_data()
    points = _as_of_points(md)
    n_nonempty = 0
    for as_of in points:
        base_prices = synthetic_prices(md)
        tgt = strat.target_positions(as_of, {"model_data": md, "prices": base_prices})
        n_nonempty += bool(tgt)
        md_p = _perturb_future_rows(md, as_of)
        prices_p = synthetic_prices(md, bump_after=as_of.tz_localize(None).normalize())
        tgt_p = strat.target_positions(as_of, {"model_data": md_p, "prices": prices_p})
        assert tgt == tgt_p, f"look-ahead at {as_of}: {tgt} vs {tgt_p}"
    assert n_nonempty >= 5, "fixture must exercise real (non-empty) targets"


def test_target_positions_ignores_trade_whose_info_ts_is_later_today():
    """Sleeve C's info_ts is ngcb_public 17:00: at 12:00 that day its trade must not appear, and
    the strong hold_luck row is already garbage-perturbed above; here check the positive case too:
    the trade appears only from the next session's open."""
    md = synthetic_model_data()
    prices = synthetic_prices(md)
    c_trades = [t for t in strat.sleeves.build_sleeve_C(md)]
    assert c_trades, "fixture must contain a sleeve C trade"
    tr = c_trades[-1]
    ngcb_day = tr.info_ts.tz_localize(None).normalize()
    noon = pd.Timestamp(f"{ngcb_day.date()} 12:00", tz=TZ)
    nxt_open = pd.Timestamp(f"{cal.next_trading_day(ngcb_day).date()} 09:30", tz=TZ)
    live_noon = [t for t in strat.live_trades(noon, md) if t.sleeve == "C" and t.signal_month == tr.signal_month]
    live_next = [t for t in strat.live_trades(nxt_open, md) if t.sleeve == "C" and t.signal_month == tr.signal_month]
    assert live_noon == [] and len(live_next) == 1


# =================================================================================================
# 6. Paper broker / risk details found during review
# =================================================================================================
def _broker(tmp_path, bars, costs=None, **kw):
    kw.setdefault("corporate_actions", NO_ACTIONS)   # round 2: never read the real data/ file
    return PaperBroker(make_store(bars), costs or CostModel.zero(), base_notional=1_000_000.0,
                       start_capital=10_000_000.0, out_dir=tmp_path, **kw)


def test_paper_broker_short_side_labels(tmp_path):
    # FIXED (was a REVIEW FINDING, xfail strict): PaperBroker.rebalance now derives side from
    # (prev_shares, delta) directly -- flat->short is SHORT, short->more-short is SHORT, and
    # short->flat is COVER -- instead of the old `'COVER' if current < 0 else 'SELL'` guess.
    days = ["2024-03-01", "2024-03-04", "2024-03-05"]
    b = _broker(tmp_path, {"RRR": {d: (50.0, 50.0) for d in days}})
    s1 = b.rebalance(et("2024-03-01 09:30"), {"RRR": -100})["side"].tolist()
    s2 = b.rebalance(et("2024-03-04 09:30"), {"RRR": -200})["side"].tolist()
    s3 = b.rebalance(et("2024-03-05 09:30"), {})["side"].tolist()
    assert (s1, s2, s3) == (["SHORT"], ["SHORT"], ["COVER"])


def test_paper_broker_charges_borrow_on_shorts(tmp_path):
    # FIXED (was a REVIEW FINDING, xfail strict): PaperBroker now accrues borrow (and dividends)
    # on every short position via `_accrue_calendar_costs`, called at the top of `rebalance`, for
    # the calendar days elapsed since the previous call -- see paper_broker.py's docstring there.
    days = ["2024-03-01", "2024-03-08"]
    costs = CostModel(fee_bps=0.0, half_spread_bps={}, default_half_spread_bps=0.0, spread_mult=0.0,
                      impact_k=0.0, borrow_annual=0.10)
    b = _broker(tmp_path, {"RRR": {d: (50.0, 50.0) for d in days}}, costs=costs)
    b.rebalance(et("2024-03-01 09:30"), {"RRR": -20000})
    b.rebalance(et("2024-03-08 09:30"), {})
    expected = 1_000_000.0 * 0.10 * 7 / 365
    assert b._account_history[-1]["borrow_cost"] == pytest.approx(expected, rel=1e-9)
    assert b._account_history[-1]["net_pnl"] == pytest.approx(-expected, rel=1e-9)


def test_paper_broker_gross_limit_holds_when_a_per_name_cap_also_trips(tmp_path):
    # FIXED (was a REVIEW FINDING, xfail strict): rebalance() now ALSO blocks every remaining
    # increasing order whenever a "gross exposure" violation string is present, even when a
    # per-name violation already named a different symbol (it used to skip that branch whenever
    # blocked_syms was non-empty).
    d = "2024-03-01"
    bars = {s: {d: (100.0, 100.0)} for s in ["MGM", "WYNN", "RRR", "BYD"]}
    b = _broker(tmp_path, bars)
    # MGM 2.5x (per-name breach) + three names at 1.5x each -> after dropping MGM still 4.5x gross
    b.rebalance(et(f"{d} 09:30"), {"MGM": 25000, "WYNN": 15000, "RRR": -15000, "BYD": -15000})
    gross = sum(abs(sh) * 100.0 for sh in b.current_shares().values())
    assert gross <= 4.0 * 1_000_000.0 + 1e-6, gross


def test_paper_broker_gross_limit_alone_blocks_increases(tmp_path):
    d = "2024-03-01"
    bars = {s: {d: (100.0, 100.0)} for s in ["MGM", "WYNN", "RRR"]}
    b = _broker(tmp_path, bars)
    b.rebalance(et(f"{d} 09:30"), {"MGM": 15000, "WYNN": 15000, "RRR": -15000})   # 4.5x, no per-name
    assert b.current_shares() == {}


def test_is_data_stale_tolerates_data_through_previous_session():
    # FIXED (was a REVIEW FINDING, xfail strict): is_data_stale now treats "today" as the latest
    # COMPLETED session only once as_of_ts is at/after today's own close; before that it checks
    # the tolerance window ending with the PREVIOUS session instead of KeyError-ing on today.
    days = ["2024-02-29", "2024-03-01", "2024-03-04"]
    prices = make_store({"MGM": {d: (40.0, 40.0) for d in days}})
    # data through Monday 03-04; asking Tuesday 03-05 at 09:35 (before today's close exists)
    assert run_bot.is_data_stale(prices, ["MGM"], et("2024-03-05 09:35")) is False


def test_is_data_stale_true_when_data_is_old():
    prices = make_store({"MGM": {"2024-02-01": (40.0, 40.0)}})
    assert run_bot.is_data_stale(prices, ["MGM"], et("2024-03-05 17:00")) is True



# #################################################################################################
# ROUND 2
# #################################################################################################
import copy  # noqa: E402  (round-2 helpers only)


def bars_for(md, seed=11):
    """Same random-walk bars as synthetic_prices(md) (same seed / draw order), but returned as the
    plain {sym: {date_str: (open, close)}} dict so a test can edit single bars."""
    start = cal.prev_trading_day(pd.Timestamp(md["tfmsc_live_public"].min()) - pd.Timedelta(days=120))
    end = cal.next_trading_day(pd.Timestamp(md["ngcb_public"].max()) + pd.Timedelta(days=60))
    rng = np.random.default_rng(seed)
    bars = {}
    for sym, base in [("MGM", 40.0), ("WYNN", 100.0), ("RRR", 50.0), ("BYD", 60.0)]:
        px, by = base, {}
        for d in cal.trading_days(start, end):
            o = px * (1 + rng.normal(0, 0.004))
            c = o * (1 + rng.normal(0, 0.01))
            px = c
            by[str(d.date())] = (o, c)
        bars[sym] = by
    return bars


def _utc(ts_col):
    return pd.to_datetime(ts_col, utc=True)


def _netted(fills: pd.DataFrame) -> pd.DataFrame:
    """Backtest-ledger fills netted per (timestamp, symbol): what a NET-position bot should send.
    Asserts every fill sharing a (ts, symbol) has one price (they are the same print)."""
    f = fills.copy()
    f["ts"] = _utc(f["ts"])
    g = f.groupby(["ts", "symbol"]).agg(shares=("shares", "sum"), price=("price", "first"),
                                        pmin=("price", "min"), pmax=("price", "max")).reset_index()
    assert ((g["pmax"] - g["pmin"]).abs() < 1e-12).all()
    return g[g["shares"] != 0].drop(columns=["pmin", "pmax"]).reset_index(drop=True)


def _match_netted(lfills, bfills):
    net = _netted(lfills)
    b = bfills.copy()
    b["ts"] = _utc(b["ts"])
    m = net.merge(b[["ts", "symbol", "shares", "price", "fee_total", "side"]], on=["ts", "symbol"],
                  how="outer", suffixes=("_bt", "_bot"), indicator=True)
    return net, m


# -------------------------------------------------------------------------------------------------
# R2-1  Hand-checked 2-trade PAPER-BROKER book (same two trades as section 1, driven by hand)
# -------------------------------------------------------------------------------------------------
def test_r2_paper_broker_two_trade_book_by_hand(tmp_path):
    """Drive PaperBroker exactly like run_replay does (open call, then close call, each session)
    through the section-1 trades T1 (A, 03-01 open -> 03-07 close) and T2 (B, 03-04 open -> 03-06
    close). Fees, dividends, realized P&L and the flat end must equal the ledger's hand numbers
    exactly. Borrow is accrued per calendar gap on the moving-AVERAGE cost basis, so after T2's
    partial cover the remaining T1 short is charged on the blended average (49.66), not T1's own 50
    -- an exact, hand-computed ~$1.85 deviation from the ledger's per-trade borrow (the builder's
    "sums to exactly the same total" claim is not exact; immaterial in size)."""
    bars = {"MGM": dict(zip(DAYS, MGM_OC)), "RRR": dict(zip(DAYS, RRR_OC))}
    # a 03-08 bar is needed only because the close-time risk check prices orders at the NEXT
    # session's open (see R2-5); its values never enter any fill.
    bars["MGM"]["2024-03-08"] = (43.0, 43.0)
    bars["RRR"]["2024-03-08"] = (52.0, 52.0)
    costs = CostModel(fee_bps=1.0, half_spread_bps={}, default_half_spread_bps=2.0, spread_mult=1.0,
                      impact_k=0.0, borrow_annual=BORROW)
    b = PaperBroker(make_store(bars), costs, base_notional=1_000_000.0, start_capital=10_000_000.0,
                    out_dir=tmp_path, corporate_actions=ACTIONS)
    T1 = {"MGM": T1_MGM, "RRR": T1_RRR}
    T12 = {"MGM": T1_MGM + T2_MGM, "RRR": T1_RRR + T2_RRR}
    schedule = [("2024-03-01", T1, T1), ("2024-03-04", T12, T12), ("2024-03-05", T12, T12),
                ("2024-03-06", T12, T1), ("2024-03-07", T1, {})]
    sides = []
    for d, open_t, close_t in schedule:
        o_ts, c_ts = cal.session_open_close(pd.Timestamp(d))
        sides += b.rebalance(o_ts, open_t)["side"].tolist()
        sides += b.rebalance(c_ts, close_t, price_mode="close")["side"].tolist()
    assert sorted(sides) == sorted(["BUY", "SHORT", "BUY", "SHORT", "SELL", "COVER", "SELL", "COVER"])

    fills = pd.DataFrame(b._fills_history)
    got = sorted((r.symbol, int(r.shares), float(r.price)) for r in fills.itertuples())
    want = sorted([("MGM", T1_MGM, 40.0), ("RRR", T1_RRR, 50.0), ("MGM", T2_MGM, 42.0), ("RRR", T2_RRR, 49.0),
                   ("MGM", -T2_MGM, 44.0), ("RRR", -T2_RRR, 50.0), ("MGM", -T1_MGM, 43.0), ("RRR", -T1_RRR, 52.0)])
    assert got == want

    last = b._account_history[-1]
    blended = (T1_RRR * 50.0 + T2_RRR * 49.0) / (T1_RRR + T2_RRR)
    rate = BORROW / 365
    borrow_bot = rate * (3 * abs(T1_RRR * 50.0)                          # 03-01 -> 03-04
                         + 2 * abs(T1_RRR * 50.0 + T2_RRR * 49.0)        # 03-04 -> 03-06
                         + 1 * abs(T1_RRR) * blended)                    # 03-06 -> 03-07 (avg cost!)
    assert last["fees_total"] == pytest.approx(ENTRY_FEES + EXIT_FEES, abs=TOL)
    assert last["dividends"] == pytest.approx(DIV_MGM + DIV_RRR, abs=TOL)
    assert last["realized_pnl"] == pytest.approx(REALIZED, abs=1e-6)
    assert last["borrow_cost"] == pytest.approx(borrow_bot, abs=1e-9)
    gap = (BORROW_T1 + BORROW_T2) - borrow_bot
    assert gap == pytest.approx(rate * abs(T1_RRR) * (50.0 - blended), abs=1e-9)
    assert 0 < abs(gap) < 5.0                                           # ~$1.85: documented, small
    net = REALIZED - (ENTRY_FEES + EXIT_FEES) - borrow_bot + DIV_MGM + DIV_RRR
    assert last["net_pnl"] == pytest.approx(net, abs=1e-6)
    assert last["cash"] == pytest.approx(10_000_000.0 + net, abs=1e-6)
    assert last["long_mv"] == 0.0 and last["short_mv"] == 0.0 and b.current_shares() == {}

    # restart persistence: a NEW broker on the same folder restores cash/borrow/dividends exactly
    b2 = PaperBroker(make_store(bars), costs, out_dir=tmp_path, corporate_actions=ACTIONS)
    assert b2.cash == pytest.approx(last["cash"], abs=1e-6)
    assert b2.borrow_cum == pytest.approx(borrow_bot, abs=1e-9)
    assert b2.div_cum == pytest.approx(DIV_MGM + DIV_RRR, abs=1e-9)


# -------------------------------------------------------------------------------------------------
# R2-2  Exact (netting-aware) replay parity on the base fixture
# -------------------------------------------------------------------------------------------------
def test_r2_replay_fills_equal_netted_backtest_fills_exactly(base_replay):
    """Every replay fill == the backtest ledger's fills netted per (timestamp, symbol): same ts,
    symbol, signed shares and price, nothing extra, nothing missing. With linear fees each bot fill
    pays exactly 3 bps of its own notional."""
    report, (lfills, _p, lacct), bfills, bacct, _t, start, end = base_replay
    ld = _utc(lfills["ts"]).dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()
    assert ld.min() >= pd.Timestamp(start) and ld.max() <= pd.Timestamp(end), "window must cover the whole backtest"
    net, m = _match_netted(lfills, bfills)
    assert (m["_merge"] == "both").all(), m[m["_merge"] != "both"].head(10)
    assert (m["shares_bt"] == m["shares_bot"]).all()
    assert np.allclose(m["price_bt"], m["price_bot"], rtol=0, atol=1e-12)
    assert np.allclose(m["fee_total"], 3e-4 * (m["shares_bot"] * m["price_bot"]).abs(), atol=1e-9)
    assert len(bfills) < len(lfills), "fixture must actually exercise same-timestamp netting"


def test_r2_replay_pnl_gap_is_exactly_the_netting_saving(base_replay):
    """The report's pnl_gap is NOT rounding noise: it is exactly (fees saved by netting) + (borrow
    saved by netting opposite-signed shorts across sleeves / avg-cost basis). Realized P&L is
    identical to the cent. Proves the replay is economically exact and that the remaining gap is
    design, not a bug."""
    report, (lfills, _p, lacct), bfills, bacct, *_ = base_replay
    L_, B_ = lacct.iloc[-1], bacct.iloc[-1]
    assert B_["realized_pnl"] == pytest.approx(L_["realized_pnl"], abs=1e-6)
    assert B_["dividends"] == 0.0 and L_["dividends"] == 0.0      # isolated from data/corporate_actions.csv
    explained = (L_["fees_total"] - B_["fees_total"]) + (L_["borrow_cost"] - B_["borrow_cost"])
    assert report["pnl_gap"] == pytest.approx(abs(explained), abs=1e-6)
    assert report["backtest_net_pnl"] == pytest.approx(L_["net_pnl"], abs=1e-6)
    assert report["replay_net_pnl"] == pytest.approx(B_["net_pnl"], abs=1e-6)
    # cash identity of the bot's own book, from its fills alone
    assert B_["net_pnl"] == pytest.approx(-bfills["notional"].sum() - bfills["fee_total"].sum()
                                          - B_["borrow_cost"] + B_["dividends"], abs=1e-6)
    assert report["ok"] is True and report["pnl_gap"] > 1_000.0     # ~$4.2k: NOT "within $1"


def test_r2_parity_report_catches_a_one_day_late_exit(tmp_path, monkeypatch):
    """Mutation test (the round-1 'vacuous ok' finding): make the bot hold ONE exit a session too
    long. The report must say ok=False."""
    md = synthetic_model_data()
    trades = run_bot.build_reference_trades(md)
    victim = sorted(t.meta["exit_session"] for t in trades if t.sleeve == "C")[0]
    real = run_bot.shares_held_through

    def late(end_date, *a, **k):
        if pd.Timestamp(end_date).normalize() == pd.Timestamp(victim).normalize():
            return real(cal.prev_trading_day(victim), *a, **k)   # do not exit today
        return real(end_date, *a, **k)

    monkeypatch.setattr(run_bot, "shares_held_through", late)
    report, *_ = _run_replay_isolated(tmp_path / "mut", LINEAR_COSTS, md=md)
    assert report["ok"] is False, report


# -------------------------------------------------------------------------------------------------
# R2-3  Parity-report FALSE NEGATIVES (correct replay reported as a failure)
# -------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def default_cost_replay(tmp_path_factory):
    """Same fixture, but the DEFAULT CostModel (impact_k=0.7, 3 bps half-spread, 0.5% borrow) --
    i.e. what `python -m src.bot.run_bot --mode replay` actually uses."""
    return _run_replay_isolated(tmp_path_factory.mktemp("replay_default"), CostModel())


def test_r2_default_costs_replay_trades_exactly_like_backtest(default_cost_replay):
    """Precondition for the xfail below: with default costs the replay's trading is still exact
    (fills == netted backtest fills; holdings match every session)."""
    report, (lfills, _p, _a), bfills, _ba, _t, start, end = default_cost_replay
    _net, m = _match_netted(lfills, bfills)
    assert (m["_merge"] == "both").all() and (m["shares_bt"] == m["shares_bot"]).all()
    assert np.allclose(m["price_bt"], m["price_bot"], rtol=0, atol=1e-12)
    sessions = cal.trading_days(start, end)
    led, bot = _eod_holdings(lfills, sessions), _eod_holdings(bfills, sessions)
    cols = sorted(set(led.columns) | set(bot.columns))
    assert (led.reindex(columns=cols, fill_value=0) == bot.reindex(columns=cols, fill_value=0)).all().all()


# FIXED (was a REVIEW FINDING r2, blocking, xfail strict): `ok`'s P&L leg no longer compares
# `pnl_gap` (replay vs the raw per-trade ledger) against a flat dollar tolerance. It now compares
# the replay against `_netting_aware_backtest_pnl`'s recomputation (netted backtest fills; fees via
# `leg_fee_breakdown` on each net fill's own notional; borrow accrued on the net book) with a
# cents-level tolerance -- see that helper's docstring. `pnl_gap`/`backtest_net_pnl` themselves are
# UNCHANGED (still the raw-ledger comparison) and still reported, for diagnostics.
def test_r2_default_costs_replay_reports_ok(default_cost_replay):
    report = default_cost_replay[0]
    assert report["ok"] is True, {k: report[k] for k in ("pnl_gap", "replay_net_pnl", "backtest_net_pnl")}


def _flat_session_mid_backtest(lfills, start, end):
    """A session on which the backtest book is flat at the close, with fills both before AND after."""
    sessions = cal.trading_days(start, end)
    h = _eod_holdings(lfills, sessions)
    flat = h.index[(h == 0).all(axis=1)]
    d = _utc(lfills["ts"]).dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()
    cand = [s for s in flat if (d <= s).sum() >= 8 and (d > s).sum() >= 8]
    assert cand, "fixture has no flat session in the middle of the backtest"
    return cand[len(cand) // 2]


@pytest.fixture(scope="module")
def end_cut_replay(tmp_path_factory, base_replay):
    _r, (lfills, _p, _a), _bf, _ba, _t, start, end = base_replay
    cut = _flat_session_mid_backtest(lfills, start, end)
    return cut, _run_replay_isolated(tmp_path_factory.mktemp("replay_cut"), LINEAR_COSTS, start=start, end=cut)


def test_r2_window_ending_on_a_flat_day_trades_exactly(end_cut_replay):
    """Precondition for the xfail below: replaying [start, cut] where the backtest book is FLAT at
    `cut`'s close gives fills identical to the backtest's (netted) fills inside the window."""
    cut, (report, (lfills, _p, _a), bfills, _ba, _t, start, _end) = end_cut_replay
    d = _utc(lfills["ts"]).dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()
    _net, m = _match_netted(lfills[d <= cut], bfills)
    assert (m["_merge"] == "both").all() and (m["shares_bt"] == m["shares_bot"]).all()
    assert report["replay_shares"] == {} and report["backtest_shares"] == {}


# FIXED (was a REVIEW FINDING r2, blocking, xfail strict): `_netting_aware_backtest_pnl` is
# computed purely from `fills_in_window` (already filtered to [start, end]), so it never reaches
# outside the replay's own window the way the raw ledger's `account['net_pnl'].iloc[-1]` (the FULL
# backtest's lifetime total) did -- fixed by the same change as the xfail above.
def test_r2_window_ending_on_a_flat_day_reports_ok(end_cut_replay):
    cut, (report, *_rest) = end_cut_replay
    assert report["ok"] is True, {k: report[k] for k in ("pnl_gap", "replay_net_pnl", "backtest_net_pnl")}


# -------------------------------------------------------------------------------------------------
# R2-4  Point-in-time: pre-market as_of on an entry day
# -------------------------------------------------------------------------------------------------
def _premarket_cases(md):
    return [tr for tr in strat.sleeves.build_sleeve_A(md)][-4:]


# FIXED (was a REVIEW FINDING r2, blocking, xfail strict): strategy._is_live now tightens its lower
# bound with the new `_earliest_possible_fill(trade.info_ts)` (a calendar-only replica of
# PriceStore.entry_price's session-rolling rule, so it never touches price data and can't raise on
# a data gap) -- a trade only counts as live once `as_of_ts` has reached that timestamp, not merely
# once its entry_session DATE has started. `target_positions` passes `as_of_ts` through to
# `live_trades`/`_is_live` for exactly this reason.
def test_r2_target_positions_premarket_does_not_use_todays_open():
    md = synthetic_model_data()
    bars = bars_for(md)
    for tr in _premarket_cases(md):
        day = str(tr.meta["entry_session"].date())
        as_of = pd.Timestamp(f"{day} 08:00", tz=TZ)
        base = strat.target_positions(as_of, {"model_data": md, "prices": make_store(bars)})
        bumped = copy.deepcopy(bars)
        for s in bumped:
            o, c = bumped[s][day]
            bumped[s][day] = (o * 1.5, c)                    # perturb ONLY the not-yet-printed open
        assert strat.target_positions(as_of, {"model_data": md, "prices": make_store(bumped)}) == base, day
        known = {s: {d: v for d, v in by.items() if d < day} for s, by in bars.items()}
        strat.target_positions(as_of, {"model_data": md, "prices": make_store(known)})   # must not raise


def test_r2_target_positions_at_the_open_ignores_everything_after_the_open():
    """Positive companion: at 09:30 on the same entry sessions, perturbing that day's CLOSE and every
    later bar leaves the targets unchanged (the replay calls at exactly this moment)."""
    md = synthetic_model_data()
    bars = bars_for(md)
    for tr in _premarket_cases(md):
        day = str(tr.meta["entry_session"].date())
        as_of = pd.Timestamp(f"{day} 09:30", tz=TZ)
        base = strat.target_positions(as_of, {"model_data": md, "prices": make_store(bars)})
        assert base, "fixture must produce a live trade here"
        bumped = {s: {d: ((o, c * 3.0) if d == day else (o * 2.0, c * 0.5) if d > day else (o, c))
                      for d, (o, c) in by.items()} for s, by in bars.items()}
        assert strat.target_positions(as_of, {"model_data": md, "prices": make_store(bumped)}) == base


# -------------------------------------------------------------------------------------------------
# R2-5  --mode paper on realistic end-of-day data
# -------------------------------------------------------------------------------------------------
# FIXED (was a REVIEW FINDING r2, blocking for --mode paper, xfail strict): added
# `paper_broker._quote_price` (last known CLOSE, rolling back over a data/calendar gap -- the
# "quoted price" ENGINE_SPEC's addendum calls for in live paper trading) and switched
# `_risk_check`, `_record_account_snapshot` and `positions_snapshot` to it instead of
# `PriceStore.entry_price`, which is a forward-looking "next tradeable print" search that always
# needs data that doesn't exist yet on a realistic end-of-day load. An ACTUAL new fill still prices
# through `entry_price` in `rebalance()`. The same fix covers `run_bot.run_replay`'s close-time risk
# check (its `_risk_check` call is the same code path).
@pytest.mark.parametrize("now,last_bar", [("2024-03-05 10:00", "2024-03-04"), ("2024-03-05 17:00", "2024-03-05")])
def test_r2_paper_rebalance_works_with_end_of_day_data(tmp_path, now, last_bar):
    days = ["2024-03-01", "2024-03-04", "2024-03-05"]
    full = {"MGM": {d: (40.0, 41.0) for d in days}}
    b = _broker(tmp_path, full)
    b.rebalance(et("2024-03-01 09:30"), {"MGM": 100})
    known = {"MGM": {d: v for d, v in full["MGM"].items() if d <= last_bar}}
    b2 = _broker(tmp_path, known)                               # next day's process, data as of `now`
    assert run_bot.is_data_stale(b2.prices, ["MGM"], et(now)) is False
    fills = b2.rebalance(et(now), {"MGM": 100})                 # unchanged target -> no order
    assert len(fills) == 0 and b2.current_shares() == {"MGM": 100}


# -------------------------------------------------------------------------------------------------
# R2-6  reconcile() and isolation details (non-blocking)
# -------------------------------------------------------------------------------------------------
# FIXED (was a REVIEW FINDING r2, non-blocking, xfail strict): reconcile() now independently
# recomputes `fills["fee_total"].sum()` and cross-checks it against `account["fees_total"].iloc[-1]`
# as part of `equity_change_matches_net_pnl`, instead of relying solely on the equity/net_pnl
# identity (which held by construction and so could never catch a fills/account mismatch).
def test_r2_reconcile_detects_fills_that_disagree_with_account():
    (fills, pos, acct), res = _two_trade_ledger()
    bad = fills.copy()
    bad["fee_total"] = bad["fee_total"] * 2
    rc = L.reconcile((bad, pos, acct), res)
    assert rc["equity_change_matches_net_pnl"] is False


# FIXED (was a REVIEW FINDING r2, non-blocking, xfail strict): run_replay now takes
# `corporate_actions=None`, forwarded to both PaperBroker and build_ledger (default None keeps the
# old behaviour of each independently loading the real data/corporate_actions.csv).
def test_r2_run_replay_accepts_corporate_actions():
    import inspect
    assert "corporate_actions" in inspect.signature(run_bot.run_replay).parameters


def test_r2_paper_targets_are_empty_after_dev_end_note():
    """NOTE (documented behaviour, not a failure): sleeves.py truncates model_data to the dev sample,
    so target_positions returns {} for any date after 2024-12 no matter how strong the signal --
    --mode paper today is silently always flat. Consistent with the holdout guard, but the daily
    report should say so instead of printing an empty target list."""
    md = synthetic_model_data(n_months=36, seed=4)              # 2022-09 .. 2025-08
    md.loc[md["month"] >= "2025-01", ["excess_natl", "longrange_excess_natl"]] = 8.0
    assert strat.live_trades(et("2025-06-20 12:00"), md) == []
    assert strat.target_positions(et("2025-06-20 12:00"), {"model_data": md, "prices": synthetic_prices(md)}) == {}


# -------------------------------------------------------------------------------------------------
# R2-7  Live gate: refusal happens before ANY data / broker object is touched
# -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("flag,env", [(True, {}), (False, {"WEBULL_APP_KEY": "k", "WEBULL_APP_SECRET": "s"}),
                                      (True, {"WEBULL_APP_KEY": "k", "WEBULL_APP_SECRET": ""})])
def test_r2_live_refusal_touches_no_data_and_no_broker(monkeypatch, flag, env):
    def boom(*a, **k):
        raise AssertionError("refusal must happen before this is called")
    for name in ("PaperBroker", "PriceStore", "CostModel", "load_model_data", "target_positions",
                 "_place_live_orders", "run_paper"):
        monkeypatch.setattr(run_bot, name, boom)
    with pytest.raises(run_bot.LiveTradingRefused):
        run_bot.run_live(flag, env=env)


def test_r2_live_default_env_is_os_environ(monkeypatch):
    """run_live(env=None) must read os.environ: with the flag but no env vars set -> refused."""
    monkeypatch.delenv("WEBULL_APP_KEY", raising=False)
    monkeypatch.delenv("WEBULL_APP_SECRET", raising=False)

    def no_paper(**k):
        raise AssertionError("must not plan/paper-trade when refused")
    monkeypatch.setattr(run_bot, "run_paper", no_paper)
    with pytest.raises(run_bot.LiveTradingRefused):
        run_bot.run_live(True)



# #################################################################################################
# ROUND 3
# #################################################################################################
# Re-checks the round-2 fixes and probes what they did NOT cover:
#   R3-1  hand-checked SHORT-basket ledger (negative weight; rounding toward zero for negatives;
#         ex-date == d0 vs ex-date == d1; borrow on the basket leg; a 0-share leg)
#   R3-2  the new netting-aware parity "ok" is still SENSITIVE (mutations: fill price, fees, borrow)
#   R3-3  replay windows that START or END while the backtest holds a position
#   R3-4  _earliest_possible_fill never claims a fill earlier than PriceStore.entry_price really gives
#   R3-5  point-in-time / backtest-consistency gaps in target_positions (exit close, owner rule #1,
#         the optional model hook)
#   R3-6  --mode paper with realistic end-of-day data when an order IS needed
#   R3-7  live gate through the real CLI parser + os.environ
# xfail(strict=True) = defect found this round (delete the marker once fixed).


class _ProxyPrices:
    """Delegates everything to a real PriceStore; `entry_mult` scales ONLY entry_price (the price a
    new fill gets), so share sizing done elsewhere through the un-wrapped store is unchanged."""
    def __init__(self, inner, entry_mult=1.0):
        self._inner, self._mult = inner, entry_mult

    def entry_price(self, sym, ts):
        px, fts, src = self._inner.entry_price(sym, ts)
        return px * self._mult, fts, src

    def __getattr__(self, name):
        return getattr(self._inner, name)


# -------------------------------------------------------------------------------------------------
# R3-1  Hand-checked SHORT-basket trade
# -------------------------------------------------------------------------------------------------
R3_DAYS = ["2024-03-01", "2024-03-04", "2024-03-05", "2024-03-06"]
R3_MGM = [(41.3, 41.0), (40.2, 40.5), (39.5, 39.8), (39.4, 39.0)]
R3_RRR = [(50.7, 51.0), (51.5, 51.2), (51.6, 51.9), (52.3, 52.0)]
R3_ACTIONS = pd.DataFrame([
    {"date": pd.Timestamp("2024-03-01"), "ticker": "MGM", "dividend": 0.10, "split_ratio": 0.0},  # == d0: none
    {"date": pd.Timestamp("2024-03-05"), "ticker": "RRR", "dividend": 0.40, "split_ratio": 0.0},  # long gets it
    {"date": pd.Timestamp("2024-03-06"), "ticker": "MGM", "dividend": 0.25, "split_ratio": 0.0},  # == d1: short pays
])


def _short_basket_ledger():
    prices = make_store({"MGM": dict(zip(R3_DAYS, R3_MGM)), "RRR": dict(zip(R3_DAYS, R3_RRR))})
    costs = CostModel(fee_bps=1.0, half_spread_bps={}, default_half_spread_bps=2.0, spread_mult=1.0,
                      impact_k=0.0, borrow_annual=0.08)
    legs = LegSpec(long_basket=["MGM"], hedge=["RRR"], hedge_mode="dollar")
    trades = pd.DataFrame([
        trade_row("C", et("2024-03-01 09:30"), "2024-03-01", "2024-03-06", -0.5),
        # $10 per leg < one share of either name -> rounds to 0 shares -> no fills at all
        trade_row("A", et("2024-03-04 09:30"), "2024-03-04", "2024-03-05", 1e-5),
    ])
    res = Res(trades, pd.DataFrame(columns=["net_pnl"]))
    return L.build_ledger(res, legs, prices, costs, corporate_actions=R3_ACTIONS), res


def test_r3_hand_ledger_short_basket_trade():
    (fills, pos, acct), res = _short_basket_ledger()
    mgm, rrr = int(-500_000 / 41.3), int(500_000 / 50.7)
    assert (mgm, rrr) == (-12106, 9861)                       # toward zero: -12106.5 -> -12106, not -12107
    assert len(fills) == 4, "the 1e-5 trade rounds to 0 shares and must leave no fills"
    got = {(r.symbol, r.side): (r.shares, r.price) for r in fills.itertuples()}
    assert got == {("MGM", "SHORT"): (mgm, 41.3), ("MGM", "COVER"): (-mgm, 39.0),
                   ("RRR", "BUY"): (rrr, 50.7), ("RRR", "SELL"): (-rrr, 52.0)}

    def fee(n):
        return 3e-4 * abs(n)                                  # 1 bp + 2 bp half-spread, no impact
    entry_n, exit_n = [mgm * 41.3, rrr * 50.7], [-mgm * 39.0, -rrr * 52.0]
    fees = sum(fee(n) for n in entry_n + exit_n)
    borrow = abs(mgm * 41.3) * 0.08 * 5 / 365                  # 03-01 -> 03-06 = 5 calendar days, MGM only
    div = rrr * 0.40 + mgm * 0.25                              # MGM 03-01 (== d0) excluded; 03-06 (== d1) included
    realized = mgm * (39.0 - 41.3) + rrr * (52.0 - 50.7)
    a = acct.set_index("date")
    # mid-trade (03-04): marks at the close, no realization, nothing accrued yet
    m = a.loc[pd.Timestamp("2024-03-04")]
    cash = 10_000_000.0 - sum(entry_n) - sum(fee(n) for n in entry_n)
    assert m["cash"] == pytest.approx(cash, abs=TOL)
    assert m["long_mv"] == pytest.approx(rrr * 51.2, abs=TOL)
    assert m["short_mv"] == pytest.approx(-mgm * 40.5, abs=TOL)
    assert m["unrealized_pnl"] == pytest.approx(mgm * (40.5 - 41.3) + rrr * (51.2 - 50.7), abs=TOL)
    assert m["realized_pnl"] == 0.0 and m["dividends"] == 0.0 and m["borrow_cost"] == 0.0
    assert m["net_exposure"] == pytest.approx(rrr * 51.2 + mgm * 40.5, abs=TOL)
    assert a.loc[pd.Timestamp("2024-03-05"), "dividends"] == pytest.approx(rrr * 0.40, abs=TOL)
    last = acct.iloc[-1]
    assert last["realized_pnl"] == pytest.approx(realized, abs=1e-6)
    assert last["fees_total"] == pytest.approx(fees, abs=1e-6)
    assert last["borrow_cost"] == pytest.approx(borrow, abs=1e-6)
    assert last["dividends"] == pytest.approx(div, abs=1e-6)
    assert last["net_pnl"] == pytest.approx(realized - fees - borrow + div, abs=1e-6)
    assert last["cash"] == pytest.approx(10_000_000.0 + realized - fees - borrow + div, abs=1e-6)
    assert np.allclose(acct["drawdown"], acct["equity"] / acct["equity"].cummax() - 1.0)
    assert L.reconcile((fills, pos, acct), res)["equity_change_matches_net_pnl"] is True


# -------------------------------------------------------------------------------------------------
# R3-2  The netting-aware "ok" is not vacuous: break the replay's economics, holdings unchanged
# -------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def r3_window(base_replay):
    """[start, cut] -- a shorter window (ends flat) to keep the mutation replays affordable."""
    _r, (lfills, _p, _a), _bf, _ba, _t, start, end = base_replay
    return start, _flat_session_mid_backtest(lfills, start, end)


def _mutant_replay(tmp_path, monkeypatch, r3_window, mutate):
    import src.bot.paper_broker as pb
    mutate(pb, monkeypatch)
    start, cut = r3_window
    report, (lfills, *_), bfills, *_ = _run_replay_isolated(tmp_path / "m", LINEAR_COSTS, start=start, end=cut)
    sessions = cal.trading_days(start, cut)
    d = _utc(lfills["ts"]).dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()
    led, bot = _eod_holdings(lfills[d <= cut], sessions), _eod_holdings(bfills, sessions)
    cols = sorted(set(led.columns) | set(bot.columns))
    same = (led.reindex(columns=cols, fill_value=0) == bot.reindex(columns=cols, fill_value=0)).all().all()
    return report, same


def _mut_price(pb, mp):
    real_init = pb.PaperBroker.__init__

    def init(self, prices, *a, **k):
        real_init(self, prices, *a, **k)
        self.prices = _ProxyPrices(prices, entry_mult=1.002)   # entries fill 20 bps worse
    mp.setattr(pb.PaperBroker, "__init__", init)


def _mut_fees(pb, mp):
    real = pb.leg_fee_breakdown
    mp.setattr(pb, "leg_fee_breakdown", lambda *a, **k: tuple(1.5 * x for x in real(*a, **k)))


def _mut_borrow(pb, mp):
    def no_borrow(self, as_of_ts):
        self._last_accrual_date = pb._to_date(as_of_ts)        # forget to charge anything
    mp.setattr(pb.PaperBroker, "_accrue_calendar_costs", no_borrow)


# R4 FINDING (fixed in round 5): the 'price' mutation (entries 20 bps dearer on BOTH legs of a
# dollar-neutral book) used to cancel out of the P&L check; run_replay now also compares the
# netted fills (ts, symbol, shares, price) exactly, so it is caught.


@pytest.mark.parametrize("mutate", [_mut_price, _mut_fees, _mut_borrow],
                         ids=["price", "fees", "borrow"])
def test_r3_parity_ok_catches_wrong_economics_with_identical_holdings(tmp_path, monkeypatch, r3_window, mutate):
    report, same_holdings = _mutant_replay(tmp_path, monkeypatch, r3_window, mutate)
    assert same_holdings, "precondition: the mutation must not change the shares traded"
    assert report["ok"] is False, report["netting_aware_pnl_gap"]


# -------------------------------------------------------------------------------------------------
# R3-3  Replay windows cut while a position is open
# -------------------------------------------------------------------------------------------------
def _held_sessions(lfills, start, end):
    sessions = cal.trading_days(start, end)
    h = _eod_holdings(lfills, sessions)
    return h, h.index[(h != 0).any(axis=1)]


@pytest.fixture(scope="module")
def mid_start_replay(tmp_path_factory, base_replay):
    """Start the replay on a session whose OPEN finds the backtest already holding a position
    (entered before the window) and with no backtest fill on that first session itself."""
    _r, (lfills, _p, _a), _bf, _ba, _t, start, end = base_replay
    h, held = _held_sessions(lfills, start, end)
    d = _utc(lfills["ts"]).dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()
    cand = [cal.next_trading_day(s, include_self=False) for s in held]
    cand = [s for s in cand if s <= end and (d == s).sum() == 0 and (d > s).sum() >= 8]
    assert cand, "fixture has no mid-position session to start on"
    s = cand[len(cand) // 2]
    return s, h, _run_replay_isolated(tmp_path_factory.mktemp("replay_midstart"), LINEAR_COSTS, start=s, end=end)


def test_r3_replay_started_mid_position_holds_exactly_what_the_backtest_holds(mid_start_replay):
    """Precondition for the xfail below: from the window's first close onward the bot's ABSOLUTE
    holdings equal the backtest's absolute holdings on every session (it simply buys the already-
    open trade at the window's first open, sized at the trade's own info_ts like the backtest)."""
    s, h_full, (report, (lfills, *_), bfills, _ba, _t, _start, end) = mid_start_replay
    sessions = cal.trading_days(s, end)
    bot = _eod_holdings(bfills, sessions)
    full = h_full.reindex(sessions)
    cols = sorted(set(bot.columns) | set(full.columns))
    assert (full.reindex(columns=cols, fill_value=0) == bot.reindex(columns=cols, fill_value=0)).all().all()
    assert (full.iloc[0] != 0).any(), "precondition: the backtest really is holding at the window start"


# FIXED in round 5 (was: strict=True, reason="R3 FINDING: run_replay compares the replay's holdings (which " "includ...)
def test_r3_replay_started_mid_position_reports_ok(mid_start_replay):
    report = mid_start_replay[2][0]
    assert report["ok"] is True, {k: report[k] for k in ("per_symbol_diff", "netting_aware_pnl_gap")}


@pytest.fixture(scope="module")
def mid_end_replay(tmp_path_factory, base_replay):
    _r, (lfills, _p, _a), _bf, _ba, _t, start, end = base_replay
    _h, held = _held_sessions(lfills, start, end)
    d = _utc(lfills["ts"]).dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()
    cand = [s for s in held if (d <= s).sum() >= 8 and (d > s).sum() >= 8]
    e = cand[len(cand) // 2]
    return e, _run_replay_isolated(tmp_path_factory.mktemp("replay_midend"), LINEAR_COSTS, start=start, end=e)


def test_r3_replay_ending_mid_position_reports_ok_and_marks_open_book(mid_end_replay):
    """Window ends while positions are open: holdings and the marked-to-close P&L must still agree."""
    e, (report, *_rest) = mid_end_replay
    assert report["replay_shares"] and report["replay_shares"] == report["backtest_shares"]
    assert report["ok"] is True, report["netting_aware_pnl_gap"]
    assert report["netting_aware_pnl_gap"] < 1e-4


# -------------------------------------------------------------------------------------------------
# R3-4  _earliest_possible_fill is a true lower bound of PriceStore.entry_price
# -------------------------------------------------------------------------------------------------
def test_r3_earliest_possible_fill_is_a_lower_bound_of_the_real_fill():
    days = cal.trading_days("2023-11-20", "2023-12-05")       # Thanksgiving + the 11-24 early close
    daily = {"MGM": {str(d.date()): (40.0, 40.0) for d in days}}
    rows = []
    for d in days:                                           # a minute bar every 7 min through RTH
        o, c = cal.session_open_close(d)
        for t in pd.date_range(o, c - pd.Timedelta(minutes=1), freq="7min"):
            rows.append({"ts": t, "open": 40.0, "high": 40.0, "low": 40.0, "close": 40.0,
                         "volume": 1, "rth": True})
    with_min = PriceStore(daily=make_store(daily)._daily_raw, minute={"MGM": pd.DataFrame(rows)})
    daily_only = make_store(daily)
    for day in ["2023-11-22", "2023-11-23", "2023-11-24", "2023-11-25", "2023-11-27"]:
        for hhmm in ["04:00", "09:29", "09:30", "09:31", "12:58", "13:00", "13:05", "15:59", "16:00", "17:00"]:
            ts = pd.Timestamp(f"{day} {hhmm}", tz=TZ)
            lb = strat._earliest_possible_fill(ts)
            assert lb >= ts, (ts, lb)
            for store in (with_min, daily_only):
                _px, fill_ts, _src = store.entry_price("MGM", ts)
                assert lb <= fill_ts, (ts, lb, fill_ts)
    # 13:00 on the 11-24 early-close day is already AFTER that session's close -> next session's open
    assert strat._earliest_possible_fill(et("2023-11-24 13:00")) == et("2023-11-27 09:30")


# -------------------------------------------------------------------------------------------------
# R3-5  target_positions vs the backtest's own timing / skip rules
# -------------------------------------------------------------------------------------------------
# FIXED in round 5 (was: strict=True, reason="R3 FINDING: _is_live keeps a trade live for the WHOLE " "exit_session...)
def test_r3_target_positions_after_the_exit_close_is_flat_for_that_trade():
    md = synthetic_model_data()
    prices = synthetic_prices(md)
    checked = 0
    for tr in run_bot.build_reference_trades(md)[-6:]:
        xs = pd.Timestamp(tr.meta["exit_session"]).normalize()
        after_close = cal.session_open_close(xs)[1] + pd.Timedelta(hours=1)
        want = strat.shares_held_through(xs, md, strat.DEFAULT_LEGS, prices)   # the replay's own close rule
        got = strat.target_positions(after_close, {"model_data": md, "prices": prices})
        assert got == want, (tr.sleeve, tr.signal_month, str(xs.date()), got, want)
        checked += 1
    assert checked >= 3


def _owner_rule1_ok(trade, legs, prices):
    """ENGINE_SPEC OWNER DECISION #1 (independent re-implementation): every active leg must fill on
    the anchor (first basket symbol)'s session with the same source, or the trade is voided."""
    fdate = trade.info_ts.tz_convert(TZ).tz_localize(None).normalize()
    syms = [s for s in legs.long_basket + legs.hedge
            if legs.universe_filter is None or legs.universe_filter(s, fdate)]
    fills = [prices.entry_price(s, trade.info_ts) for s in syms]

    def key(f):
        return pd.Timestamp(f[1]).tz_convert(TZ).date(), f[2]
    return all(key(f) == key(fills[0]) for f in fills)


# FIXED in round 5 (was: strict=True, reason="R3 FINDING: strategy does not apply OWNER DECISION #1 " "(leg_fill_mis...)
def test_r3_target_positions_skips_trades_the_engine_voids_for_leg_fill_mismatch():
    md = synthetic_model_data()
    bars = bars_for(md)
    victim = strat.sleeves.build_sleeve_A(md)[-1]
    day = pd.Timestamp(victim.meta["entry_session"]).normalize()
    o_ts = cal.session_open_close(day)[0]
    # ONE 1-minute bar for MGM at that session's open; every other leg only has daily data
    minute = {"MGM": pd.DataFrame([{"ts": o_ts, "open": bars["MGM"][str(day.date())][0], "high": 1e9,
                                    "low": 0.0, "close": 1.0, "volume": 1, "rth": True}])}
    prices = PriceStore(daily=make_store(bars)._daily_raw, minute=minute)
    legs = strat.DEFAULT_LEGS
    assert not _owner_rule1_ok(victim, legs, prices), "precondition: MGM fills '1m', the others 'daily_open'"
    live = strat.live_trades(o_ts, md)
    assert any(t.sleeve == victim.sleeve and t.signal_month == victim.signal_month for t in live)
    want = strat.shares_for_trades([t for t in live if _owner_rule1_ok(t, legs, prices)], legs, prices)
    got = strat.target_positions(o_ts, {"model_data": md, "prices": prices})
    assert got == want, (got, want)


# FIXED in round 5 (was: strict=True, raises=TypeError, reason="R3 FINDING: the optional model hook calls " "factors...)
def test_r3_target_positions_model_hook_runs_and_sees_only_public_factors(monkeypatch):
    import src.lib.factors as F
    fake = pd.DataFrame({"month": pd.to_datetime(["2024-01-01", "2024-02-01"]),
                         "x": [1.0, 999.0],
                         "x__public": pd.to_datetime(["2024-02-10", "2030-01-01"])})
    monkeypatch.setattr(F, "_load", lambda: fake)
    seen = []

    class Model:
        trained_through = pd.Timestamp("2015-12-31")          # the hook requires it (audit ST-02)

        def predict_weight(self, factors):
            seen.append(factors)
            return 0.5
    md = synthetic_model_data()
    prices = synthetic_prices(md)
    tr = strat.sleeves.build_sleeve_A(md)[-1]
    as_of = cal.session_open_close(pd.Timestamp(tr.meta["entry_session"]))[0]
    strat.target_positions(as_of, {"model_data": md, "prices": prices}, model=Model())
    assert seen and all(s.get("x") == 1.0 for s in seen)      # the 2030-public value is never seen


# -------------------------------------------------------------------------------------------------
# R3-6  --mode paper with realistic end-of-day data when an order IS needed
# -------------------------------------------------------------------------------------------------
# FIXED in round 5 (was: strict=True, raises=ValueError, reason="R3 FINDING (round-2 fix incomplete): " "rebalance()...)
@pytest.mark.parametrize("now,last_bar", [("2024-03-05 10:00", "2024-03-04"), ("2024-03-05 17:00", "2024-03-05")])
def test_r3_paper_new_order_fills_at_a_quote_with_end_of_day_data(tmp_path, now, last_bar):
    days = ["2024-03-01", "2024-03-04", "2024-03-05"]
    known = {"MGM": {d: (40.0, 41.0) for d in days if d <= last_bar}}
    b = _broker(tmp_path, known)
    fills = b.rebalance(et(now), {"MGM": 100})
    assert len(fills) == 1 and fills.iloc[0]["shares"] == 100
    assert fills.iloc[0]["price"] == 41.0                     # last known close = the quote


# FIXED in round 5 (was: strict=True, raises=ValueError, reason="R3 FINDING: same root cause, end to end -- " "run_p...)
def test_r3_run_paper_end_to_end_on_an_entry_day_with_end_of_day_data(tmp_path, capsys):
    md = synthetic_model_data()
    bars = bars_for(md)
    tr = strat.sleeves.build_sleeve_A(md)[-1]
    day = str(pd.Timestamp(tr.meta["entry_session"]).date())
    now = pd.Timestamp(f"{day} 17:00", tz=TZ)
    known = make_store({s: {d: v for d, v in by.items() if d <= day} for s, by in bars.items()})
    rep = run_bot.run_paper(now=now, model_data=md, prices=known, costs=LINEAR_COSTS, out_dir=tmp_path)
    assert rep["targets"] and len(rep["orders"]) > 0 and rep["data_stale"] is False


# -------------------------------------------------------------------------------------------------
# R3-7  Live gate once more, through the real CLI parser and os.environ
# -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("argv,env", [
    (["--mode", "live", "--i-understand-real-money"], {"WEBULL_APP_KEY": "k"}),
    (["--mode", "live", "--i-understand-real-money"], {"WEBULL_APP_SECRET": "s"}),
    (["--mode", "live"], {"WEBULL_APP_KEY": "k", "WEBULL_APP_SECRET": "s"}),
])
def test_r3_live_cli_refuses_and_never_reaches_order_routing(monkeypatch, capsys, argv, env):
    monkeypatch.delenv("WEBULL_APP_KEY", raising=False)
    monkeypatch.delenv("WEBULL_APP_SECRET", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    hit = []
    monkeypatch.setattr(run_bot, "_place_live_orders", lambda t: hit.append(t))
    monkeypatch.setattr(run_bot, "run_paper", lambda **k: hit.append("paper") or {"targets": {}})
    assert run_bot.main(argv) == 2
    assert hit == [] and "REFUSED" in capsys.readouterr().out



# #################################################################################################
# ROUND 4 -- fresh independent pass (workflow re-run, "round 1" tester for ledger_bot)
# #################################################################################################
# Rounds 1-3 above are kept unchanged. This pass adds what they did not cover:
#   R4-1  hand-checked 2-trade ledger where opposite-signed trades on ONE symbol FLIP the net book
#         through zero (hedge_mode "none"; ex-date == d0 vs inside; borrow; per-sleeve attribution)
#         -- and the same two trades driven through PaperBroker by hand
#   R4-2  reconcile(): the reported residual equals a closed-form per-leg share-rounding formula
#   R4-3  replay parity WITH dividends (explicit corporate_actions, no monkeypatching)
#   R4-4  look-ahead: perturb a minute bar AFTER as_of_ts / every bar after a position is open
#   R4-5  PaperBroker restart across a DST change == one uninterrupted run
#   R4-6  live gate: exhaustive flag x key x secret grid; argparse prefix-abbreviation of the flag
#   R4-7  paper report / side labels (non-blocking)
# xfail(strict=True) = defect found this round (delete the marker once fixed).

# -------------------------------------------------------------------------------------------------
# R4-1  Hand-checked FLIP ledger: T1 long MGM (A), T2 bigger short MGM (C), overlapping
# -------------------------------------------------------------------------------------------------
R4_DAYS = ["2024-04-01", "2024-04-02", "2024-04-03", "2024-04-04"]
R4_MGM = [(40.0, 40.4), (42.0, 41.6), (41.2, 41.0), (41.5, 43.0)]
R4_ACTIONS = pd.DataFrame([
    {"date": pd.Timestamp("2024-04-02"), "ticker": "MGM", "dividend": 0.10, "split_ratio": 0.0},  # == T2's d0
    {"date": pd.Timestamp("2024-04-03"), "ticker": "MGM", "dividend": 0.50, "split_ratio": 0.0},  # both hold
])
R4_COSTS = CostModel(fee_bps=1.0, half_spread_bps={}, default_half_spread_bps=2.0, spread_mult=1.0,
                     impact_k=0.0, borrow_annual=0.08)
R4_LEGS = LegSpec(long_basket=["MGM"], hedge=[], hedge_mode="none")
R4_FEE = 3e-4    # 1 bp commission + 2 bps half-spread, no impact
# hand arithmetic only (no module code):
#   T1  A, weight +1, 04-01 open 40.0 -> 04-03 close 41.0 : int(1e6/40)  = +25000 shares
#   T2  C, weight -2, 04-02 open 42.0 -> 04-04 close 43.0 : int(-2e6/42) = -47619 (toward zero)


def _r4_store():
    return make_store({"MGM": dict(zip(R4_DAYS, R4_MGM))})


def _r4_ledger():
    trades = pd.DataFrame([
        trade_row("A", et("2024-04-01 09:30"), "2024-04-01", "2024-04-03", 1.0, hedge_ratio=0.0),
        trade_row("C", et("2024-04-02 09:30"), "2024-04-02", "2024-04-04", -2.0, hedge_ratio=0.0),
    ])
    res = Res(trades, pd.DataFrame(columns=["net_pnl"]))
    return L.build_ledger(res, R4_LEGS, _r4_store(), R4_COSTS, corporate_actions=R4_ACTIONS), res


def test_r4_flip_ledger_fills_and_sides():
    (fills, _pos, _acct), _ = _r4_ledger()
    assert int(-2_000_000 / 42.0) == -47619
    got = sorted((r.sleeve, r.side, int(r.shares), float(r.price)) for r in fills.itertuples())
    assert got == sorted([("A", "BUY", 25000, 40.0), ("A", "SELL", -25000, 41.0),
                          ("C", "SHORT", -47619, 42.0), ("C", "COVER", 47619, 43.0)])
    for r in fills.itertuples():
        assert r.notional == pytest.approx(r.shares * r.price, abs=1e-9)
        assert r.fee_commission == pytest.approx(1e-4 * abs(r.notional), abs=TOL)
        assert r.fee_spread == pytest.approx(2e-4 * abs(r.notional), abs=TOL)
        assert r.fee_impact == 0.0 and r.liquidity_source in ("daily_open", "close")


def test_r4_flip_ledger_day_by_day_by_hand():
    (_fills, pos, acct), _ = _r4_ledger()
    a = acct.set_index("date")

    def fee(n):
        return R4_FEE * abs(n)
    # 04-01: long 25000 @ 40, marked at the 40.4 close
    d1 = a.loc[pd.Timestamp("2024-04-01")]
    assert d1["cash"] == pytest.approx(10e6 - 1_000_000 - fee(1_000_000), abs=TOL)
    assert d1["unrealized_pnl"] == pytest.approx(25000 * 0.4, abs=TOL) and d1["realized_pnl"] == 0.0
    # 04-02: T2 shorts 47619 @ 42 -> the ALL book FLIPS: realizes 25000*(42-40), new lot -22619 @ 42.
    #        Dividend 0.10 ex 04-02: T1 held through it (+2500); T2 entered ON the ex-date (none).
    d2 = a.loc[pd.Timestamp("2024-04-02")]
    cash2 = 10e6 - 1_000_000 - fee(1_000_000) + 47619 * 42.0 - fee(47619 * 42.0) + 2500.0
    assert d2["cash"] == pytest.approx(cash2, abs=TOL)
    assert d2["realized_pnl"] == pytest.approx(50_000.0, abs=TOL)
    assert d2["unrealized_pnl"] == pytest.approx(-22619 * (41.6 - 42.0), abs=TOL)
    assert d2["long_mv"] == 0.0 and d2["short_mv"] == pytest.approx(22619 * 41.6, abs=TOL)
    assert d2["dividends"] == pytest.approx(2500.0, abs=TOL)
    p2 = pos[pos["date"] == pd.Timestamp("2024-04-02")].set_index("sleeve")
    assert p2.loc["ALL", "shares"] == -22619 and p2.loc["ALL", "avg_cost"] == pytest.approx(42.0)
    assert p2.loc["A", "shares"] == 25000 and p2.loc["C", "shares"] == -47619   # attribution keeps lots
    # 04-03: T1 sells 25000 @ 41 close -> ADDS to the net short; avg cost blends; nothing realized.
    #        Dividend 0.50 ex 04-03 on the NET position (25000 - 47619 = -22619) -> -11309.5
    d3 = a.loc[pd.Timestamp("2024-04-03")]
    basis = -22619 * 42.0 - 25000 * 41.0
    assert d3["realized_pnl"] == pytest.approx(50_000.0, abs=TOL)
    assert d3["unrealized_pnl"] == pytest.approx(-47619 * 41.0 - basis, abs=1e-6)
    assert d3["dividends"] == pytest.approx(2500.0 - 22619 * 0.5, abs=TOL)
    # 04-04: T2 covers @ 43 -> realized at the blended average; borrow for T2 (2 calendar days)
    last = acct.iloc[-1]
    assert last["date"] == pd.Timestamp("2024-04-04")
    realized = 25000 * (41.0 - 40.0) + (-47619) * (43.0 - 42.0)        # per-trade sum == -22619
    assert realized == -22619 and last["realized_pnl"] == pytest.approx(realized, abs=1e-6)
    fees = fee(25000 * 40.0) + fee(47619 * 42.0) + fee(25000 * 41.0) + fee(47619 * 43.0)
    borrow = 47619 * 42.0 * 0.08 * 2 / 365
    divs = 2500.0 - 22619 * 0.5
    assert last["fees_total"] == pytest.approx(fees, abs=1e-6)
    assert last["borrow_cost"] == pytest.approx(borrow, abs=1e-6)
    assert last["dividends"] == pytest.approx(divs, abs=1e-6)
    assert last["net_pnl"] == pytest.approx(realized - fees - borrow + divs, abs=1e-6)
    assert last["cash"] == pytest.approx(10e6 + realized - fees - borrow + divs, abs=1e-6)
    assert last["unrealized_pnl"] == 0.0 and last["gross_exposure"] == 0.0
    # per-sleeve attribution: each sleeve realizes its own trade's P&L
    pl = pos[pos["date"] == pd.Timestamp("2024-04-04")].set_index("sleeve")
    assert pl.loc["A", "realized_pnl_cum"] == pytest.approx(25000.0, abs=1e-6)
    assert pl.loc["C", "realized_pnl_cum"] == pytest.approx(-47619.0, abs=1e-6)
    # identity on every row
    rhs = acct["realized_pnl"] + acct["unrealized_pnl"] - acct["fees_total"] - acct["borrow_cost"] + acct["dividends"]
    assert np.allclose(acct["equity"] - 10e6, rhs, atol=1e-6)
    assert np.allclose(acct["drawdown"], acct["equity"] / acct["equity"].cummax() - 1.0)


def test_r4_flip_paper_broker_by_hand(tmp_path):
    """Same two trades through PaperBroker (open call then close call per session, as run_replay
    does). Fills, fees, dividends and realized P&L equal the ledger's EXACTLY (no same-timestamp
    netting happens here). Borrow legitimately differs: the bot borrows only on its NET short at
    its average cost; the per-trade ledger charges T2's full short for both days."""
    b = PaperBroker(_r4_store(), R4_COSTS, out_dir=tmp_path, corporate_actions=R4_ACTIONS)
    sched = [("2024-04-01", {"MGM": 25000}, {"MGM": 25000}),
             ("2024-04-02", {"MGM": 25000 - 47619}, {"MGM": 25000 - 47619}),
             ("2024-04-03", {"MGM": 25000 - 47619}, {"MGM": -47619}),
             ("2024-04-04", {"MGM": -47619}, {})]
    for d, o_t, c_t in sched:
        o_ts, c_ts = cal.session_open_close(pd.Timestamp(d))
        b.rebalance(o_ts, o_t, allow_risk_violations=True)
        b.rebalance(c_ts, c_t, allow_risk_violations=True, price_mode="close")
    got = [(int(f["shares"]), float(f["price"])) for f in b._fills_history]
    assert got == [(25000, 40.0), (-47619, 42.0), (-25000, 41.0), (47619, 43.0)]
    (_lf, _lp, lacct), _ = _r4_ledger()
    led, bot = lacct.iloc[-1], b._account_history[-1]
    assert bot["realized_pnl"] == pytest.approx(led["realized_pnl"], abs=1e-6)
    assert bot["fees_total"] == pytest.approx(led["fees_total"], abs=1e-6)
    assert bot["dividends"] == pytest.approx(led["dividends"], abs=1e-6)
    avg = (22619 * 42.0 + 25000 * 41.0) / 47619
    borrow_bot = 0.08 / 365 * (22619 * 42.0 * 1 + 47619 * avg * 1)     # 04-02->03 net, 04-03->04 net
    assert bot["borrow_cost"] == pytest.approx(borrow_bot, abs=1e-6)
    assert bot["net_pnl"] == pytest.approx(led["net_pnl"] + led["borrow_cost"] - borrow_bot, abs=1e-6)
    assert b.current_shares() == {}


# -------------------------------------------------------------------------------------------------
# R4-2  reconcile(): residual == closed-form share-rounding effect, leg by leg
# -------------------------------------------------------------------------------------------------
def test_r4_reconcile_residual_equals_closed_form_rounding_effect():
    """Against this file's fake engine (continuous notional n per leg; fees on |n| both sides;
    borrow on |n|; adj_close == close so engine leg P&L = n*(P1/P0-1)), the ledger (s = int(n/P0)
    shares) differs leg by leg by exactly:
        s*(P1-P0) - n*(P1/P0-1) - f*(|s*P0|-|n|) - f*(|s*P1|-|n|) - [n<0]*(borrow(|s*P0|)-borrow(|n|))
    reconcile() must report that sum as residual_dollars (to 1e-6) and in bps of start capital."""
    from src.lib.engine import Trade
    days = cal.trading_days("2024-05-01", "2024-06-28")
    rng = np.random.default_rng(21)
    bars = {}
    for sym, base in [("MGM", 38.71), ("WYNN", 93.17), ("RRR", 47.29), ("BYD", 63.03)]:
        px, by = base, {}
        for d in days:
            o = px * (1 + rng.normal(0, 0.004))
            c = o * (1 + rng.normal(0, 0.015))
            px = c
            by[str(d.date())] = (o, c)
        bars[sym] = by
    prices = make_store(bars)
    costs = CostModel(fee_bps=1.0, half_spread_bps={}, default_half_spread_bps=3.0, spread_mult=1.0,
                      impact_k=0.0, borrow_annual=0.05)
    f = 4e-4
    legs = LegSpec(long_basket=["MGM", "WYNN"], hedge=["RRR", "BYD"], hedge_mode="dollar")
    trades = [Trade("A", "2024-04", et("2024-05-03 17:00"), ("close_on", pd.Timestamp("2024-05-24")), 0.731),
              Trade("B", "2024-04", et("2024-05-10 09:30"), ("hold_days", 7), -1.29),
              Trade("C", "2024-04", et("2024-05-20 17:00"), ("hold_days", 20), 2.05)]
    res = review_fake_run_trades(trades, legs, prices, costs)
    ledger = L.build_ledger(res, legs, prices, costs, corporate_actions=NO_ACTIONS)
    expected = 0.0
    for tr, row in zip(trades, res.trades.itertuples()):
        d1 = pd.Timestamp(row.d1)
        days_held = (d1 - pd.Timestamp(row.d0)).days
        for sym, n in [("MGM", tr.weight * 5e5), ("WYNN", tr.weight * 5e5),
                       ("RRR", -tr.weight * 5e5), ("BYD", -tr.weight * 5e5)]:
            p0 = prices.entry_price(sym, tr.info_ts)[0]
            p1 = prices.close(sym, d1)
            s = int(n / p0)
            expected += s * (p1 - p0) - n * (p1 / p0 - 1)
            expected -= f * (abs(s * p0) - abs(n)) + f * (abs(s * p1) - abs(n))
            if n < 0:
                expected -= costs.borrow_cost(abs(s * p0), days_held) - costs.borrow_cost(abs(n), days_held)
    rc = L.reconcile(ledger, res)
    assert rc["residual_dollars"] == pytest.approx(expected, abs=1e-6)
    assert rc["residual_bps_of_capital"] == pytest.approx(1e4 * expected / 10e6, abs=1e-9)
    assert rc["equity_change_matches_net_pnl"] is True and rc["n_fills"] == 3 * 4 * 2
    assert 0 < abs(expected) < 3 * 4 * 100.0      # well under $100 per leg: pure share-rounding noise


# -------------------------------------------------------------------------------------------------
# R4-3  Replay parity WITH dividends (explicit corporate_actions -- nothing monkeypatched)
# -------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def dividend_replay(tmp_path_factory, base_replay):
    """Ex-dates on every symbol at: the first trade's ENTRY session (that trade must NOT get it),
    a session inside it, its EXIT session (must get it), and the 2nd trade's entry session."""
    _r, (lfills, _p, _a), _bf, _ba, _t, start, end = base_replay
    d = _utc(lfills["ts"]).dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()
    lf = lfills.assign(_d=d)
    tids = sorted(lf["trade_id"].unique())[:2]
    t1 = lf[lf["trade_id"] == tids[0]]
    t1_d0, t1_d1 = t1["_d"].min(), t1["_d"].max()
    t2_d0 = lf[lf["trade_id"] == tids[1]]["_d"].min()
    mid = cal.trading_days(t1_d0, t1_d1)[1]
    rows = []
    for k, ex in enumerate(sorted({t1_d0, mid, t1_d1, t2_d0})):
        for j, sym in enumerate(["MGM", "WYNN", "RRR", "BYD"]):
            rows.append({"date": ex, "ticker": sym, "dividend": 0.11 + 0.07 * k + 0.013 * j, "split_ratio": 0.0})
    actions = pd.DataFrame(rows)
    md = synthetic_model_data()
    prices = synthetic_prices(md)
    out = tmp_path_factory.mktemp("replay_div")
    report = run_bot.run_replay(start, end, md, prices, LINEAR_COSTS, legs=strat.DEFAULT_LEGS,
                                run_trades_fn=review_fake_run_trades, sample="all", out_dir=out,
                                corporate_actions=actions)
    bacct = pd.read_csv(out / "paper_ledger_account.csv", parse_dates=["date"])
    res = review_fake_run_trades(run_bot.build_reference_trades(md), strat.DEFAULT_LEGS, prices, LINEAR_COSTS)
    ledger = L.build_ledger(res, strat.DEFAULT_LEGS, prices, LINEAR_COSTS, corporate_actions=actions)
    return report, ledger, bacct, actions, lf


def test_r4_replay_with_dividends_reports_ok_and_dividends_match_exactly(dividend_replay):
    report, (_lf, _lp, lacct), bacct, actions, lf = dividend_replay
    # independent expected dividends from the backtest's own fills: shares held through each ex-date
    # (entered strictly before it, exited on/after it)
    expected = 0.0
    for _tid, g in lf.groupby("trade_id"):
        for sym, gs in g.groupby("symbol"):
            sh = int(gs.loc[gs["side"].isin(["BUY", "SHORT"]), "shares"].sum())
            d0, d1 = gs["_d"].min(), gs["_d"].max()
            a = actions[(actions["ticker"] == sym) & (actions["date"] > d0) & (actions["date"] <= d1)]
            expected += sh * a["dividend"].sum()
    assert expected != 0.0, "fixture must actually pay dividends"
    assert lacct["dividends"].iloc[-1] == pytest.approx(expected, abs=1e-6)
    assert bacct["dividends"].iloc[-1] == pytest.approx(expected, abs=1e-6)
    assert report["ok"] is True, {k: report[k] for k in ("per_symbol_diff", "netting_aware_pnl_gap")}


# -------------------------------------------------------------------------------------------------
# R4-4  Look-ahead: perturb prices printed AFTER as_of_ts
# -------------------------------------------------------------------------------------------------
# FIXED in round 5 (was: strict=True, reason="R4 FINDING (non-blocking, look-ahead in SIZING only): at " "as_of_ts =...)
def test_r4_target_positions_ignores_minute_bars_after_as_of():
    md = synthetic_model_data()
    bars = bars_for(md)
    tr = strat.sleeves.build_sleeve_A(md)[-1]
    day = pd.Timestamp(tr.meta["entry_session"]).normalize()
    o_ts = cal.session_open_close(day)[0]

    def store(mult):
        minute = {s: pd.DataFrame([{"ts": o_ts + pd.Timedelta(minutes=10),
                                    "open": bars[s][str(day.date())][0] * mult, "high": 1e9, "low": 0.0,
                                    "close": 1.0, "volume": 1, "rth": True}])
                  for s in ["MGM", "WYNN", "RRR", "BYD"]}
        return PriceStore(daily=make_store(bars)._daily_raw, minute=minute)
    base = strat.target_positions(o_ts, {"model_data": md, "prices": store(1.0)})
    assert base, "precondition: a trade is live at this open"
    assert strat.target_positions(o_ts, {"model_data": md, "prices": store(1.3)}) == base


def test_r4_target_positions_mid_hold_ignores_prices_after_as_of():
    """Positive companion: at noon two sessions after a trade's entry, replacing today's (not yet
    printed) close and every later bar leaves the targets unchanged (positions are sized once, at
    their own entry). Today's 09:30 open is already public at noon (another trade may enter on it)."""
    md = synthetic_model_data()
    bars = bars_for(md)
    checked = 0
    for tr in run_bot.build_reference_trades(md)[-5:]:
        es, xs = pd.Timestamp(tr.meta["entry_session"]), pd.Timestamp(tr.meta["exit_session"])
        d = cal.shift_trading_days(es, 2)
        if d >= xs:
            continue
        as_of = pd.Timestamp(f"{d.date()} 12:00", tz=TZ)
        base = strat.target_positions(as_of, {"model_data": md, "prices": make_store(bars)})
        cut = str(d.date())
        junk = {s: {dd: ((o * 7.0, c * 0.2) if dd > cut else (o, c * 0.2) if dd == cut else (o, c))
                    for dd, (o, c) in by.items()} for s, by in bars.items()}
        assert strat.target_positions(as_of, {"model_data": md, "prices": make_store(junk)}) == base
        checked += 1
    assert checked >= 2


# -------------------------------------------------------------------------------------------------
# R4-5  PaperBroker restart across the March DST change == one uninterrupted broker
# -------------------------------------------------------------------------------------------------
def test_r4_paper_broker_restart_across_dst_equals_single_run(tmp_path):
    days = ["2024-03-07", "2024-03-08", "2024-03-11", "2024-03-12", "2024-03-13"]
    bars = {"MGM": {d: (40.0 + i, 40.5 + i) for i, d in enumerate(days)},
            "RRR": {d: (50.0 - i, 50.2 - i) for i, d in enumerate(days)}}
    costs = CostModel(fee_bps=1.0, half_spread_bps={}, default_half_spread_bps=2.0, spread_mult=1.0,
                      impact_k=0.0, borrow_annual=0.06)
    acts = pd.DataFrame([{"date": pd.Timestamp("2024-03-12"), "ticker": "RRR", "dividend": 0.3, "split_ratio": 0.0}])
    plan = [("2024-03-07 09:30", {"MGM": 1000, "RRR": -800}), ("2024-03-11 09:30", {"MGM": 3000, "RRR": -800}),
            ("2024-03-12 09:30", {"MGM": 500, "RRR": -1600}), ("2024-03-13 09:30", {})]
    one = PaperBroker(make_store(bars), costs, out_dir=tmp_path / "one", corporate_actions=acts)
    for ts, tgt in plan:
        one.rebalance(et(ts), tgt)
    for ts, tgt in plan:                       # a brand-new process every day (state from CSV only)
        PaperBroker(make_store(bars), costs, out_dir=tmp_path / "many", corporate_actions=acts).rebalance(et(ts), tgt)
    many = PaperBroker(make_store(bars), costs, out_dir=tmp_path / "many", corporate_actions=acts)
    a1, a2 = one._account_history[-1], many._account_history[-1]
    for k in ("cash", "equity", "realized_pnl", "fees_total", "borrow_cost", "dividends", "net_pnl"):
        assert float(a2[k]) == pytest.approx(float(a1[k]), abs=1e-6), k
    assert a1["borrow_cost"] > 0 and a1["dividends"] < 0 and many.current_shares() == {}


# -------------------------------------------------------------------------------------------------
# R4-6  Live gate
# -------------------------------------------------------------------------------------------------
def test_r4_live_gate_reaches_order_routing_only_with_flag_and_both_creds(monkeypatch):
    """Exhaustive 2x2x2 grid (flag x key x secret): the order-routing stub is reached ONLY with all three."""
    import itertools
    calls = []
    monkeypatch.setattr(run_bot, "run_paper", lambda **k: {"targets": {"MGM": 1}})
    monkeypatch.setattr(run_bot, "_place_live_orders", lambda t: calls.append(t))
    for flag, key, sec in itertools.product([False, True], ["", "k"], ["", "s"]):
        env = {"WEBULL_APP_KEY": key, "WEBULL_APP_SECRET": sec}
        before = len(calls)
        if flag and key and sec:
            run_bot.run_live(flag, env=env)
            assert len(calls) == before + 1
        else:
            with pytest.raises(run_bot.LiveTradingRefused):
                run_bot.run_live(flag, env=env)
            assert len(calls) == before


# FIXED in round 5 (was: strict=True, reason="R4 FINDING (non-blocking, safety hardening): argparse's default " "all...)
def test_r4_live_flag_cannot_be_abbreviated(monkeypatch, capsys):
    monkeypatch.setenv("WEBULL_APP_KEY", "k")
    monkeypatch.setenv("WEBULL_APP_SECRET", "s")
    hit = []
    monkeypatch.setattr(run_bot, "run_paper", lambda **k: hit.append("paper") or {"targets": {}})
    monkeypatch.setattr(run_bot, "_place_live_orders", lambda t: hit.append("orders"))
    try:
        rc = run_bot.main(["--mode", "live", "--i"])
    except SystemExit as e:                    # an argparse rejection is also acceptable
        rc = 2 if e.code else 0
    assert rc == 2 and hit == []


# -------------------------------------------------------------------------------------------------
# R4-7  Paper report / side labels (non-blocking)
# -------------------------------------------------------------------------------------------------
# FIXED in round 5 (was: strict=True, reason="R4 FINDING (non-blocking): a target that crosses zero (long 100 " "->...)
def test_r4_paper_broker_splits_or_labels_a_flip(tmp_path):
    days = ["2024-03-01", "2024-03-04"]
    b = _broker(tmp_path, {"MGM": {d: (40.0, 40.0) for d in days}})
    b.rebalance(et("2024-03-01 09:30"), {"MGM": 100})
    f = b.rebalance(et("2024-03-04 09:30"), {"MGM": -50})
    assert sorted(zip(f["side"], f["shares"])) == [("SELL", -100), ("SHORT", -50)]


# FIXED in round 5 (was: strict=True, reason="R4 FINDING (non-blocking): the --mode paper daily report prints " "tar...)
def test_r4_daily_report_shows_signal_and_cost_totals(tmp_path, capsys):
    md = synthetic_model_data()
    bars = bars_for(md)
    tr = strat.sleeves.build_sleeve_A(md)[-1]
    o_ts = cal.session_open_close(pd.Timestamp(tr.meta["entry_session"]))[0]
    run_bot.run_paper(now=o_ts, model_data=md, prices=make_store(bars), costs=LINEAR_COSTS, out_dir=tmp_path)
    out = capsys.readouterr().out.lower()
    assert ("signal" in out or "weight" in out) and "fees" in out and "borrow" in out



# #################################################################################################
# ROUND 5 -- re-check of the builder's fix pass
# #################################################################################################
# All 12 strict-xfail tests above now pass for real, so their markers were removed (each one is
# marked "FIXED in round 5" in a comment). This round adds:
#   R5-1  hand-check of the new `residual_cash` column + reconcile()'s residual_cash_total
#   R5-2  replay parity: a fill stamped one minute late (same price, same shares) is caught;
#         owner decision #1 voiding reproduced end to end against a rule-1-aware fake engine
#   R5-3  look-ahead sweep: every bar printed after as_of_ts perturbed OR deleted -> same targets
#   R5-4  look-ahead probes the builder's fixes did not cover (model weight mid-hold, rule-1
#         voiding judged on not-yet-printed bars, paper fills priced before the signal existed)
#   R5-5  live gate: a refused / unimplemented live attempt must not book anything anywhere
#   R5-6  paper: calling twice on one day is idempotent
# xfail(strict=True) = defect found this round (delete the marker once fixed).

# -------------------------------------------------------------------------------------------------
# R5-1  residual_cash by hand (section-1 two-trade ledger)
# -------------------------------------------------------------------------------------------------
def test_r5_residual_cash_by_hand_and_in_reconcile():
    (fills, pos, acct), res = _two_trade_ledger()
    rc = {(r.sleeve, r.symbol, r.side): r.residual_cash for r in fills.itertuples()}
    # opens: |intended| - |shares x price|  (T1 divides exactly; T2 leaves cash undeployed)
    assert rc[("A", "MGM", "BUY")] == pytest.approx(1_000_000 - 25_000 * 40.0, abs=TOL)      # 0
    assert rc[("A", "RRR", "SHORT")] == pytest.approx(1_000_000 - 20_000 * 50.0, abs=TOL)    # 0
    assert rc[("B", "MGM", "BUY")] == pytest.approx(500_000 - 11_904 * 42.0, abs=TOL)        # 32
    assert rc[("B", "RRR", "SHORT")] == pytest.approx(500_000 - 10_204 * 49.0, abs=TOL)      # 4
    for side in ("SELL", "COVER"):                                                          # closes: 0
        assert all(v == 0.0 for k, v in rc.items() if k[2] == side)
    assert L.reconcile((fills, pos, acct), res)["residual_cash_total"] == pytest.approx(36.0, abs=TOL)
    # liquidity_source: daily-only data -> entries 'daily_open', exits at the close
    src = {(r.symbol, r.side): r.liquidity_source for r in fills.itertuples()}
    assert {v for (s, side), v in src.items() if side in ("BUY", "SHORT")} == {"daily_open"}
    assert {v for (s, side), v in src.items() if side in ("SELL", "COVER")} == {"close"}


# -------------------------------------------------------------------------------------------------
# R5-2  Replay parity sensitivity + owner decision #1 end to end
# -------------------------------------------------------------------------------------------------
class _LateStampPrices(_ProxyPrices):
    """entry_price returns the SAME price but a fill timestamp one minute later."""
    def entry_price(self, sym, ts):
        px, fts, src = self._inner.entry_price(sym, ts)
        return px, fts + pd.Timedelta(minutes=1), src


def _mut_late_stamp(pb, mp):
    real_init = pb.PaperBroker.__init__

    def init(self, prices, *a, **k):
        real_init(self, prices, *a, **k)
        self.prices = _LateStampPrices(prices)
    mp.setattr(pb.PaperBroker, "__init__", init)


def test_r5_parity_catches_a_fill_stamped_one_minute_late(tmp_path, monkeypatch, r3_window):
    """Same shares, same prices, same day -> holdings and P&L identical; only the fill-by-fill
    timestamp comparison can see it."""
    report, same_holdings = _mutant_replay(tmp_path, monkeypatch, r3_window, _mut_late_stamp)
    assert same_holdings
    assert report["netting_aware_pnl_gap"] < 1.0
    assert report["fills_match"] is False and report["ok"] is False


def _rule1_fake_run_trades(trades, legs, prices, costs, base_notional=1_000_000.0, sample="all"):
    """review_fake_run_trades + OWNER DECISION #1 (independent `_owner_rule1_ok`): a trade whose
    legs fill on different sessions/sources is recorded as skipped with no P&L."""
    ok = [t for t in trades if _owner_rule1_ok(t, legs, prices)]
    res = review_fake_run_trades(ok, legs, prices, costs, base_notional=base_notional, sample=sample)
    skipped = [{**trade_row(t.sleeve, t.info_ts, pd.NaT, pd.NaT, t.weight), "signal_month": t.signal_month,
                "skipped_reason": "leg_fill_mismatch"} for t in trades if not any(t is o for o in ok)]
    res.trades = pd.concat([res.trades, pd.DataFrame(skipped)], ignore_index=True)
    return res


@pytest.fixture(scope="module")
def rule1_world():
    """Synthetic world where the LAST sleeve-A trade is voided by owner decision #1 (MGM has one
    1-minute bar at that entry open, every other leg only daily data)."""
    md = synthetic_model_data()
    bars = bars_for(md)
    victim = strat.sleeves.build_sleeve_A(md)[-1]
    day = pd.Timestamp(victim.meta["entry_session"]).normalize()
    o_ts = cal.session_open_close(day)[0]
    minute = {"MGM": pd.DataFrame([{"ts": o_ts, "open": bars["MGM"][str(day.date())][0], "high": 1e9,
                                    "low": 0.0, "close": 1.0, "volume": 1, "rth": True}])}
    prices = PriceStore(daily=make_store(bars)._daily_raw, minute=minute)
    assert not _owner_rule1_ok(victim, strat.DEFAULT_LEGS, prices)
    start = cal.shift_trading_days(day, -15)
    end = cal.next_trading_day(pd.Timestamp(victim.meta["exit_session"]) + pd.Timedelta(days=10))
    return md, prices, victim, day, start, end


def _rule1_replay(tmp_path, world, engine):
    md, prices, _v, _d, start, end = world
    return run_bot.run_replay(start, end, md, prices, LINEAR_COSTS, legs=strat.DEFAULT_LEGS,
                              run_trades_fn=engine, sample="all", out_dir=tmp_path,
                              corporate_actions=NO_ACTIONS)


def test_r5_replay_reproduces_owner_rule1_voiding(tmp_path, rule1_world):
    report = _rule1_replay(tmp_path, rule1_world, _rule1_fake_run_trades)
    assert report["ok"] is True, report["fill_mismatches"]
    fills = pd.read_csv(tmp_path / "paper_ledger_fills.csv")
    d = _utc(fills["ts"]).dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()
    assert not (d == rule1_world[3]).any(), "the voided trade's entry must not be traded by the bot"


def test_r5_replay_flags_an_engine_that_ignores_owner_rule1(tmp_path, rule1_world):
    """Sensitivity: against an engine that does NOT void, the (voiding) bot must report a mismatch."""
    report = _rule1_replay(tmp_path, rule1_world, review_fake_run_trades)
    assert report["ok"] is False and report["fills_match"] is False


# -------------------------------------------------------------------------------------------------
# R5-3  Look-ahead sweep: perturb / delete everything printed after as_of_ts
# -------------------------------------------------------------------------------------------------
def _future_variant(bars, as_of, mode):
    """bars with every price printed AFTER `as_of` changed ('perturb': x7 / x0.2) or removed
    ('delete': only sessions whose close is <= as_of are kept). A session's open counts as printed
    at 09:30, its close at the session close."""
    out = {}
    for s, by in bars.items():
        new = {}
        for dd, (o, c) in by.items():
            op, cl = cal.session_open_close(pd.Timestamp(dd))
            if mode == "delete":
                if cl <= as_of:
                    new[dd] = (o, c)
            else:
                new[dd] = (o if op <= as_of else o * 7.0, c if cl <= as_of else c * 0.2)
        out[s] = new
    return out


def test_r5_target_positions_sweep_ignores_everything_after_as_of():
    md = synthetic_model_data()
    bars = bars_for(md)
    trades = run_bot.build_reference_trades(md)
    full = make_store(bars)
    days = set()
    for tr in trades[-8:]:
        for key in ("entry_session", "exit_session"):
            s = pd.Timestamp(tr.meta[key]).normalize()
            days |= {cal.shift_trading_days(s, k) for k in (-1, 0, 1)}
    checked = nonempty = 0
    for d in sorted(days):
        for hhmm in ("09:00", "09:30", "12:00", "16:00", "17:00"):
            as_of = pd.Timestamp(f"{d.date()} {hhmm}", tz=TZ)
            base = strat.target_positions(as_of, {"model_data": md, "prices": full, "trades": trades})
            for mode in ("perturb", "delete"):
                alt = make_store(_future_variant(bars, as_of, mode))
                got = strat.target_positions(as_of, {"model_data": md, "prices": alt, "trades": trades})
                assert got == base, (str(as_of), mode, got, base)
            checked += 1
            nonempty += bool(base)
    assert checked >= 50 and nonempty >= 15


# -------------------------------------------------------------------------------------------------
# R5-4  Look-ahead probes the fixes did not cover
# -------------------------------------------------------------------------------------------------
# FIXED in the bot_demo pass (was strict xfail): R5 FINDING (non-blocking, model variant only): _apply_model re-predicted sleeve A's weight from factors.as_of(as_of_ts) on EVERY call, so a factor published while a trade was held re-sized that open trade mid-hold. Fixed: the weight is predicted from the factors public at the trade's own info_ts.
def test_r5_model_weight_is_fixed_at_the_trades_info_ts(monkeypatch):
    import src.lib.factors as F
    md = synthetic_model_data()
    prices = synthetic_prices(md)
    tr = strat.sleeves.build_sleeve_A(md)[-1]
    es, xs = pd.Timestamp(tr.meta["entry_session"]), pd.Timestamp(tr.meta["exit_session"])
    late = cal.prev_trading_day(xs, include_self=False)
    pub_mid = cal.next_trading_day(es, include_self=False)        # published while the trade is held
    assert es < pub_mid <= late < xs, "precondition: at least three sessions held"
    fake = pd.DataFrame({"month": pd.to_datetime(["2020-01-01", "2020-02-01"]), "x": [1.0, 2.0],
                         "x__public": [pd.Timestamp("2020-02-10"), pd.Timestamp(pub_mid)]})
    monkeypatch.setattr(F, "_load", lambda: fake)

    class Model:
        trained_through = pd.Timestamp("2015-12-31")          # the hook requires it (audit ST-02)

        def predict_weight(self, factors):
            return float(factors["x"])
    snap = {"model_data": md, "prices": prices}
    at_entry = strat.target_positions(pd.Timestamp(f"{es.date()} 12:00", tz=TZ), snap, model=Model())
    later = strat.target_positions(pd.Timestamp(f"{late.date()} 12:00", tz=TZ), snap, model=Model())
    assert at_entry, "precondition: the trade is on"
    assert later == at_entry, (at_entry, later)


def test_r5_model_sees_a_factor_only_from_17_00_on_its_public_date(monkeypatch):
    """Positive companion (D3 '17:00 ET on the public date'): 16:59 -> not yet, 17:00 -> known,
    also for a UTC-stamped as_of (2024-03-05 is EST, so 22:00 UTC = 17:00 ET)."""
    import src.lib.factors as F
    pub = pd.Timestamp("2024-03-05")
    fake = pd.DataFrame({"month": pd.to_datetime(["2024-01-01", "2024-02-01"]), "x": [1.0, 2.0],
                         "x__public": [pd.Timestamp("2024-02-01"), pub]})
    monkeypatch.setattr(F, "_load", lambda: fake)
    assert float(F.as_of(strat._factor_decision_ts(et("2024-03-05 16:59")))["x"]) == 1.0
    assert float(F.as_of(strat._factor_decision_ts(et("2024-03-05 17:00")))["x"]) == 2.0
    assert float(F.as_of(strat._factor_decision_ts(pd.Timestamp("2024-03-05 22:00", tz="UTC")))["x"]) == 2.0
    assert float(F.as_of(strat._factor_decision_ts(pd.Timestamp("2024-03-05 21:59", tz="UTC")))["x"]) == 1.0


# FIXED in the bot_demo pass (was strict xfail): R5 FINDING (non-blocking): owner decision #1 was judged with
# PriceStore.entry_price over the WHOLE store, so at 09:31 the void/keep decision depended on whether a leg's
# first 1-minute bar would print at 09:50 (kept) or 10:05 (voided: > 30 min -> daily_open fallback). Fixed:
# on the live "quote" path a leg's fill counts as known only once its bar has printed, or once the whole
# 30-minute search window has gone by (strategy._fill_is_knowable); the replay's "fill" path is unchanged.
def test_r5_rule1_voiding_does_not_depend_on_bars_after_as_of():
    md = synthetic_model_data()
    bars = bars_for(md)
    victim = strat.sleeves.build_sleeve_A(md)[-1]
    day = pd.Timestamp(victim.meta["entry_session"]).normalize()
    o_ts = cal.session_open_close(day)[0]

    def store(rrr_minutes):
        def bar(s, ts):
            return {"ts": ts, "open": bars[s][str(day.date())][0], "high": 1e9, "low": 0.0,
                    "close": 1.0, "volume": 1, "rth": True}
        minute = {s: pd.DataFrame([bar(s, o_ts)]) for s in ["MGM", "WYNN", "BYD"]}
        minute["RRR"] = pd.DataFrame([bar("RRR", o_ts + pd.Timedelta(minutes=rrr_minutes))])
        return PriceStore(daily=make_store(bars)._daily_raw, minute=minute)
    as_of = o_ts + pd.Timedelta(minutes=1)
    a = strat.target_positions(as_of, {"model_data": md, "prices": store(20)})
    b = strat.target_positions(as_of, {"model_data": md, "prices": store(35)})
    assert a, "precondition: kept when RRR's bar prints 20 minutes after the open"
    assert b == a, (a, b)


# FIXED in the bot_demo pass (was strict xfail): R5 FINDING (non-blocking, paper P&L only): run_paper before the close on an entry session filled a NEW entry at the previous session's close, a price printed BEFORE the trade's own info_ts. Fixed: the trade is held back (plan_targets 'priced' / PaperBroker not_before) until a close at/after info_ts has printed.
def test_r5_paper_entry_is_never_priced_before_the_signal_existed(tmp_path, capsys):
    md = synthetic_model_data()
    bars = bars_for(md)
    tr = strat.sleeves.build_sleeve_A(md)[-1]
    day = pd.Timestamp(tr.meta["entry_session"]).normalize()
    prev = cal.prev_trading_day(day, include_self=False)
    assert cal.session_open_close(prev)[1] < tr.info_ts, "precondition: prev close predates the signal"
    known = make_store({s: {d: v for d, v in by.items() if d <= str(prev.date())} for s, by in bars.items()})
    now = pd.Timestamp(f"{day.date()} 10:00", tz=TZ)
    rep = run_bot.run_paper(now=now, model_data=md, prices=known, costs=LINEAR_COSTS, out_dir=tmp_path,
                            corporate_actions=NO_ACTIONS)
    assert rep["targets"], "precondition: the trade is live at 10:00"
    stale_prices = {round(bars[s][str(prev.date())][1], 9) for s in bars}
    bad = [r for r in rep["orders"].itertuples() if round(r.price, 9) in stale_prices]
    assert bad == [], f"{len(bad)} orders priced at the {prev.date()} close, before info_ts {tr.info_ts}"


# -------------------------------------------------------------------------------------------------
# R5-5  Live gate: nothing is booked anywhere by an attempt that does not reach a real broker
# -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("env", [{}, {"WEBULL_APP_KEY": "k"}, {"WEBULL_APP_SECRET": "s"},
                                 {"WEBULL_APP_KEY": "k", "WEBULL_APP_SECRET": "s"}],
                         ids=["no-creds", "key-only", "secret-only", "both-creds"])
@pytest.mark.parametrize("flag", [False, True], ids=["no-flag", "flag"])
def test_r5_live_gate_grid_with_the_real_run_paper(tmp_path, monkeypatch, flag, env):
    """run_paper NOT stubbed: refused unless flag AND both creds (and then nothing is written); with
    all three the stub adapter raises NotImplementedError. No network connection is ever opened."""
    for k in ("WEBULL_APP_KEY", "WEBULL_APP_SECRET"):
        monkeypatch.delenv(k, raising=False)
    sent = []

    def no_connect(*a, **k):
        sent.append(a)
        raise OSError("network disabled in test")
    monkeypatch.setattr(socket.socket, "connect", no_connect)
    md = synthetic_model_data()
    kw = dict(now=pd.Timestamp("2024-03-05 17:00", tz=TZ), model_data=md, prices=synthetic_prices(md),
              costs=LINEAR_COSTS, out_dir=tmp_path, corporate_actions=NO_ACTIONS)
    if flag and len(env) == 2:
        with pytest.raises(NotImplementedError):
            run_bot.run_live(flag, env=env, **kw)
    else:
        with pytest.raises(run_bot.LiveTradingRefused):
            run_bot.run_live(flag, env=env, **kw)
        assert not (tmp_path / "paper_ledger_fills.csv").exists()
        assert not (tmp_path / "paper_ledger_account.csv").exists()
    assert sent == []


# FIXED in the bot_demo pass (was strict xfail): R5 FINDING (non-blocking): run_live called run_paper, which REBALANCED and SAVED the paper account before the stub raised NotImplementedError. Fixed: run_live plans only (run_paper(plan_only=True)): no broker, no ledger.
def test_r5_unimplemented_live_attempt_books_nothing_in_the_paper_ledger(tmp_path, capsys):
    md = synthetic_model_data()
    bars = bars_for(md)
    tr = strat.sleeves.build_sleeve_A(md)[-1]
    day = str(pd.Timestamp(tr.meta["entry_session"]).date())
    now = pd.Timestamp(f"{day} 17:00", tz=TZ)
    with pytest.raises(NotImplementedError):
        run_bot.run_live(True, env={"WEBULL_APP_KEY": "k", "WEBULL_APP_SECRET": "s"}, now=now, model_data=md,
                         prices=make_store(bars), costs=LINEAR_COSTS, out_dir=tmp_path, corporate_actions=NO_ACTIONS)
    f = tmp_path / "paper_ledger_fills.csv"
    assert not f.exists() or len(pd.read_csv(f)) == 0


# -------------------------------------------------------------------------------------------------
# R5-6  Paper: a second call on the same day changes nothing
# -------------------------------------------------------------------------------------------------
def test_r5_run_paper_twice_same_day_is_idempotent(tmp_path, capsys):
    md = synthetic_model_data()
    bars = bars_for(md)
    tr = strat.sleeves.build_sleeve_A(md)[-1]
    day = str(pd.Timestamp(tr.meta["entry_session"]).date())
    known = make_store({s: {d: v for d, v in by.items() if d <= day} for s, by in bars.items()})
    now = pd.Timestamp(f"{day} 17:00", tz=TZ)
    kw = dict(model_data=md, prices=known, costs=LINEAR_COSTS, out_dir=tmp_path, corporate_actions=NO_ACTIONS)
    first = run_bot.run_paper(now=now, **kw)
    assert len(first["orders"]) > 0
    second = run_bot.run_paper(now=now + pd.Timedelta(minutes=30), **kw)
    assert len(second["orders"]) == 0
    acct = pd.read_csv(tmp_path / "paper_ledger_account.csv")
    assert len(acct) == 1
    assert acct.iloc[0]["cash"] == pytest.approx(first["account"]["cash"], abs=1e-6)   # CSV round trip
    # entry at 17:00 fills at that day's own close (printed after the 17:00-previous-day signal)
    closes = {round(bars[s][day][1], 9) for s in bars}
    assert all(round(p, 9) in closes for p in first["orders"]["price"])
