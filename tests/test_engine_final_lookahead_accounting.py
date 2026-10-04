"""
test_engine_final_lookahead_accounting.py -- independent adversarial tester, round 1 after the
engine round-6 fix pass. Lens: LOOK-AHEAD + ACCOUNTING regression.

What this file checks (plain words):
  Part A  look-ahead canaries -- change ("scramble") data the engine is NOT allowed to use (the
          future, or the past for P&L) and check that nothing that was already computed moves.
          Also: beta / sigma / ADV use only sessions strictly before d0, no fill is ever earlier
          than the information time, vol_target is lagged by one day, and the holdout guard
          (D20 / OWNER DECISIONS item 6) incl. straddlers and skipped rows.
  Part B  hand-computed P&L -- small worked examples with literal prices (long, short, the size
          cap, dollar and beta hedge, intraday 1-minute vs daily-open entry, a dividend, two
          overlapping trades, costs and borrow), checked against numbers worked out by hand.
  Part C  the round-6 "skip instead of crash" paths never leave a partial P&L behind, and the
          up-front configuration checks (base_notional, duplicate symbols) raise.

Pure synthetic data: PriceStore always gets daily=... and minute={...} or minute={} (never
minute=None, which would lazy-load the real parquet files).
Run:  python -m pytest tests/test_engine_final_lookahead_accounting.py -q
"""
import src  # noqa: F401  -- FIRST: installs the per-process memory guard (docs/DECISIONS.md D31)

import math

import numpy as np
import pandas as pd
import pytest

from src.config import DEV_END, TZ
from src.lib import engine as engine_mod
from src.lib.calendar import session_open_close, shift_trading_days, trading_days
from src.lib.costs import CostModel
from src.lib.engine import LegSpec, Trade, run_trades
from src.lib.metrics import vol_target
from src.lib.prices import MissingPriceData, PriceStore
from src.lib.signals import size_from_z

# Only plain helpers are imported from the older canary file (importing its test_* functions
# would make pytest run them twice).
from tests.test_engine_lookahead import make_daily, make_minute, scramble

DEV_END_TS = pd.Timestamp(DEV_END)
ALL_COLS = list(engine_mod.TRADE_COLUMNS)
PNL_COLS = ["gross_ret", "cost_ret", "net_ret", "basket_ret", "hedge_ret", "hedge_ratio"]


def et(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz=TZ)


@pytest.fixture(autouse=True)
def _no_holdout(monkeypatch):
    """Every test starts with the holdout LOCKED, whatever the shell environment says."""
    monkeypatch.delenv("RUN_HOLDOUT", raising=False)


@pytest.fixture(scope="module")
def daily():
    return make_daily()          # 2023-06-01 .. 2025-03-31, MGM WYNN RRR BYD SPY


DOLLAR = LegSpec(["MGM", "WYNN"], ["RRR", "BYD"], "dollar")
BETA = LegSpec(["MGM", "WYNN"], ["SPY"], "beta")
BETA2 = LegSpec(["MGM", "WYNN"], ["RRR", "BYD"], "beta")


class _ExplodingStore:
    """A price store that fails the test if the engine touches it at all."""

    def __getattr__(self, name):
        raise AssertionError(f"PriceStore.{name} was called but must not be")


class _RecordingStore(PriceStore):
    """A real PriceStore that also writes down every entry fill it hands out."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.fills = []

    def entry_price(self, sym, ts):
        out = super().entry_price(sym, ts)
        self.fills.append((sym, pd.Timestamp(ts), out))
        return out


def _mixed_trades():
    """Long, short, capped size, close_on over a weekend, a dividend-adjustment step (2024-06-14 in
    make_daily), Thanksgiving + early close, intraday info, overlapping windows."""
    return [
        Trade("A", "2024-01", et("2024-02-20 17:00"), ("hold_days", 5), 1.0),
        Trade("A", "2024-02", et("2024-02-22 11:41"), ("hold_days", 4), -0.6),       # overlaps the first
        Trade("A", "2024-03", et("2024-04-19 17:00"), ("close_on", pd.Timestamp("2024-04-27")), -1.5),
        Trade("B", "2024-05", et("2024-06-12 17:00"), ("hold_days", 3), 0.7),       # spans the adj step
        Trade("C", "2024-08", et("2024-09-20 08:15"), ("close_on", pd.Timestamp("2024-10-04")), 2.0),
        Trade("A", "2024-10", et("2024-11-26 17:00"), ("hold_days", 4), 1.2),       # Thanksgiving
    ]


def _minute_world(daily, trades, syms, drop_frac=0.0, seed=0):
    """1-minute bars for `syms` on every session from each trade's info day to 3 sessions later."""
    sessions = set()
    for t in trades:
        d = pd.Timestamp(t.info_ts.date())
        sessions.update(trading_days(d, d + pd.Timedelta(days=6)))
    sessions = sorted(sessions)
    return {s: make_minute(daily, s, sessions, seed=seed + i, drop_frac=drop_frac) for i, s in enumerate(syms)}


# =================================================================================================
# PART A -- look-ahead canaries
# =================================================================================================
@pytest.mark.parametrize("legs", [DOLLAR, BETA, BETA2], ids=["dollar", "beta_spy", "beta_basket"])
@pytest.mark.parametrize("use_minute", [False, True], ids=["daily_open", "minute"])
def test_a1_scrambling_everything_after_the_last_exit_changes_nothing(daily, legs, use_minute):
    """Prices after the last exit are the future for every trade: the whole result (trades table
    and daily table) must be bit-identical when they are scrambled (daily AND minute data)."""
    trades = _mixed_trades()
    syms = legs.long_basket + legs.hedge
    minute = _minute_world(daily, trades, syms) if use_minute else {}
    base = run_trades(trades, legs, PriceStore(daily=daily, minute=minute), CostModel())
    assert (base.trades["skipped_reason"] == "").sum() >= 4, base.trades.to_string()
    last = base.daily.index.max()
    d2 = scramble(daily, daily["date"] > last, seed=3)
    m2 = {s: scramble(df, df["ts"] >= et(f"{(last + pd.Timedelta(days=1)).date()} 00:00"), seed=4)
          for s, df in minute.items()}
    res = run_trades(trades, legs, PriceStore(daily=d2, minute=m2), CostModel())
    pd.testing.assert_frame_equal(base.trades, res.trades, check_exact=True)
    pd.testing.assert_frame_equal(base.daily, res.daily, check_exact=True)


@pytest.mark.parametrize("k", range(6))
def test_a2_each_trade_is_unchanged_by_prices_after_its_own_exit(daily, k):
    """Per trade: scramble everything after THAT trade's exit (not just after the last one)."""
    tr = _mixed_trades()[k]
    base = run_trades([tr], BETA2, PriceStore(daily=daily, minute={}), CostModel())
    d1 = base.trades["d1"].iloc[0]
    res = run_trades([tr], BETA2, PriceStore(daily=scramble(daily, daily["date"] > d1, seed=k), minute={}),
                     CostModel())
    pd.testing.assert_frame_equal(base.trades, res.trades, check_exact=True)
    pd.testing.assert_frame_equal(base.daily, res.daily, check_exact=True)


@pytest.mark.parametrize("legs", [BETA, BETA2], ids=["beta_spy", "beta_basket"])
def test_a3_hedge_ratio_and_costs_ignore_every_price_on_and_after_d0(daily, legs):
    """beta / sigma / ADV must use sessions STRICTLY before d0. Costs are side_cost(notional at the
    fill, sigma, ADV) + borrow(calendar days), so cost_ret and hedge_ratio may not move at all when
    every price/volume from d0 onward is scrambled (bit-exact: no value outside the window may
    enter the arithmetic -- ENGINE_SPEC note 9(b))."""
    for k, tr in enumerate(_mixed_trades()):
        base = run_trades([tr], legs, PriceStore(daily=daily, minute={}), CostModel())
        r = base.trades.iloc[0]
        assert r["skipped_reason"] == ""
        assert r["hedge_ratio"] != 0.0 and np.isfinite(r["hedge_ratio"])
        d2 = scramble(daily, daily["date"] >= r["d0"], seed=40 + k)
        r2 = run_trades([tr], legs, PriceStore(daily=d2, minute={}), CostModel()).trades.iloc[0]
        assert r2["hedge_ratio"] == r["hedge_ratio"], (k, r2["hedge_ratio"], r["hedge_ratio"])
        assert r2["cost_ret"] == r["cost_ret"], (k, r2["cost_ret"], r["cost_ret"])
        assert r2["d0"] == r["d0"] and r2["d1"] == r["d1"]


def test_a4_beta_sigma_adv_equal_a_naive_recompute_strictly_before_d0(daily):
    """Independent recompute from the raw frame: the last L rows dated < d (pandas tail)."""
    ps = PriceStore(daily=daily, minute={})
    for d in pd.to_datetime(["2023-09-05", "2024-03-11", "2024-06-14", "2024-12-31"]):
        for sym in ["MGM", "BYD"]:
            sub = daily.loc[daily["ticker"] == sym].set_index("date").sort_index()
            r = sub["adj_close"].pct_change()
            hist_r = r.loc[r.index < d].tail(60)
            hist_dv = sub["dollar_volume"].loc[sub.index < d].tail(60)
            sigma, adv = ps.sigma_adv(sym, d)
            assert sigma == pytest.approx(hist_r.std(ddof=1), rel=1e-12, abs=1e-15)
            assert adv == pytest.approx(hist_dv.mean(), rel=1e-12)
        # basket-vs-basket beta (EW returns), as the engine sizes it
        ew = lambda syms: pd.concat(  # noqa: E731
            [daily.loc[daily["ticker"] == s].set_index("date").sort_index()["adj_close"].pct_change()
             for s in syms], axis=1).mean(axis=1)
        both = pd.concat([ew(["MGM", "WYNN"]), ew(["RRR", "BYD"])], axis=1, keys=["y", "x"]).dropna()
        hist = both.loc[both.index < d].tail(252)
        naive = hist["y"].cov(hist["x"]) / hist["x"].var(ddof=1)
        got = engine_mod._basket_hedge_beta(ps, ["MGM", "WYNN"], ["RRR", "BYD"], d)
        assert got == pytest.approx(naive, rel=1e-12)


def _info_sweep(n=40, seed=11):
    """Random info times in 2024: pre-market, the open, intraday, 15:59, the close, after hours,
    weekends, the 13:00 early close of 2024-11-29, DST change weeks."""
    rng = np.random.default_rng(seed)
    out = [et("2024-11-29 12:59"), et("2024-11-29 13:00"), et("2024-11-29 12:45"),
           et("2024-03-08 15:59"), et("2024-03-11 09:30"), et("2024-11-01 16:00"),
           et("2024-11-04 09:29"), et("2024-06-15 11:00")]
    days = pd.date_range("2024-01-02", "2024-11-30", freq="D")
    for _ in range(n):
        d = days[rng.integers(len(days))]
        out.append(pd.Timestamp(d.date()).tz_localize(TZ) + pd.Timedelta(minutes=int(rng.integers(6 * 60, 20 * 60))))
    return out


@pytest.mark.parametrize("drop_frac", [0.0, 0.9], ids=["full_bars", "sparse_bars"])
def test_a5_no_leg_ever_fills_before_the_information_time(daily, drop_frac):
    """Every leg's fill (recorded at PriceStore level) is >= info_ts; for executed trades all legs
    fill on ONE session, entry_ts >= info_ts and no P&L or cost is booked before d0."""
    infos = _info_sweep()
    trades = [Trade("A", "2024-01", t, ("hold_days", 3), 1.0) for t in infos]
    # minute data for the basket only on some symbols -> mixes 1m / daily_open / mismatch cases
    minute = _minute_world(daily, trades, ["MGM", "WYNN", "RRR", "BYD"], drop_frac=drop_frac, seed=7)
    ps = _RecordingStore(daily=daily, minute=minute)
    res = run_trades(trades, DOLLAR, ps, CostModel())
    assert ps.fills, "no fills recorded"
    for sym, ts, (px, fill_ts, src) in ps.fills:
        assert fill_ts >= ts, (sym, ts, fill_ts, src)
        assert np.isfinite(px) and px > 0
        assert fill_ts < session_open_close(pd.Timestamp(fill_ts.date()))[1], (sym, fill_ts)  # before the close
    done = res.trades.loc[res.trades["skipped_reason"] == ""]
    assert len(done) >= 10, res.trades["skipped_reason"].value_counts()
    assert (done["entry_ts"] >= done["info_ts"]).all()
    first_entry = done["d0"].min()
    assert res.daily.index.min() == first_entry
    # per-trade: the trade alone books nothing before its own d0
    for _, r in done.iterrows():
        tr = trades[int(r.name)]
        one = run_trades([tr], DOLLAR, PriceStore(daily=daily, minute=minute), CostModel())
        assert one.daily.index.min() == r["d0"] and one.daily.index.max() == r["d1"]


def test_a6_intraday_info_with_no_minute_bar_never_uses_the_same_days_open(daily):
    """Info at 10:17 with no 1m data: the daily-open fallback must roll to the NEXT session's open
    (today's open is already in the past)."""
    tr = Trade("A", "2024-03", et("2024-03-11 10:17"), ("hold_days", 2), 1.0)
    r = run_trades([tr], DOLLAR, PriceStore(daily=daily, minute={}), CostModel()).trades.iloc[0]
    assert r["d0"] == pd.Timestamp("2024-03-12") and r["entry_ts"] == et("2024-03-12 09:30")
    assert r["fill_source"] == "daily_open"


def test_a7_vol_target_scale_uses_returns_through_t_minus_1_only():
    rng = np.random.default_rng(5)
    idx = pd.bdate_range("2020-01-01", periods=400)
    r = pd.Series(rng.normal(0, 0.01, 400), index=idx)
    base = vol_target(r, lookback=60)
    for t in [60, 61, 200, 399]:
        r2 = r.copy()
        r2.iloc[t:] = rng.normal(0, 0.5, 400 - t)          # perturb t and everything after
        s2 = vol_target(r2, lookback=60)
        pd.testing.assert_series_equal(base.iloc[: t + 1], s2.iloc[: t + 1], check_exact=True)
        if t >= 60:
            manual = min(0.10 / (r.iloc[t - 60:t].std(ddof=1) * math.sqrt(252)), 5.0)
            assert base.iloc[t] == pytest.approx(manual, rel=1e-12)
    assert base.iloc[:60].isna().all()


def test_a8_vol_target_cap():
    r = pd.Series([1e-6, -1e-6] * 100, index=pd.bdate_range("2020-01-01", periods=200))
    s = vol_target(r, target=0.10, lookback=20, cap=5.0)
    assert s.dropna().max() == 5.0


# ---------------------------------------------------------------------------- holdout guard
@pytest.mark.parametrize("sample", ["holdout", "all"])
def test_a9_holdout_and_all_are_locked(sample):
    with pytest.raises(PermissionError):
        run_trades([], DOLLAR, _ExplodingStore(), CostModel(), sample=sample)


def _boundary_trades():
    return [
        Trade("A", "2024-10", et("2024-11-20 17:00"), ("hold_days", 5), 1.0),                         # clean dev
        Trade("A", "2024-11", et("2024-12-26 17:00"), ("hold_days", 2), 1.0),                         # 12-27..12-31: dev
        Trade("C", "2024-11", et("2024-12-23 17:00"), ("hold_days", 20), -1.0),                       # straddler
        Trade("B", "2024-11", et("2024-12-30 15:10"), ("close_on", pd.Timestamp("2025-01-03")), 0.8),  # straddler
        Trade("B", "2024-11", et("2024-12-31 15:59"), ("hold_days", 1), 1.0),                          # rolls to 2025
        Trade("B", "2024-12", et("2024-12-31 16:00"), ("hold_days", 1), 1.0),                          # at the close
        Trade("B", "2024-12", et("2024-12-31 17:00"), ("hold_days", 1), 1.0),
        Trade("A", "2025-01", et("2025-02-03 10:15"), ("hold_days", 5), -1.0),                        # holdout
    ]


def test_a10_dev_result_has_no_trace_after_dev_end_and_ignores_2025_prices(daily):
    res = run_trades(_boundary_trades(), BETA2, PriceStore(daily=daily, minute={}), CostModel(), sample="dev")
    t = res.trades
    assert list(t["skipped_reason"]) == ["", "", "straddles_holdout", "straddles_holdout"], t.to_string()
    assert (t["d0"].dropna() <= DEV_END_TS).all(), t[["d0"]]
    # d1 of an EXECUTED dev trade is <= DEV_END; a straddle row's d1 is past it by definition --
    # that is calendar arithmetic (d0 + exit rule), not price data, so it leaks nothing.
    assert (t.loc[t["skipped_reason"] == "", "d1"] <= DEV_END_TS).all()
    assert (t["entry_ts"].dropna() < et("2025-01-01 00:00")).all()
    assert res.daily.index.max() <= DEV_END_TS
    straddle = t.loc[t["skipped_reason"] == "straddles_holdout"]
    assert straddle[PNL_COLS].isna().all().all()                          # no P&L on a straddle row
    # bit-identical whatever the 2025 prices are
    d2 = scramble(daily, daily["date"] > DEV_END_TS, seed=909)
    res2 = run_trades(_boundary_trades(), BETA2, PriceStore(daily=d2, minute={}), CostModel(), sample="dev")
    pd.testing.assert_frame_equal(res.trades, res2.trades, check_exact=True)
    pd.testing.assert_frame_equal(res.daily, res2.daily, check_exact=True)


def test_a11_after_the_last_dev_close_no_pricestore_call_at_all():
    for info in ["2024-12-31 16:00", "2024-12-31 17:00", "2025-01-01 09:00", "2024-12-31 21:30"]:
        res = run_trades([Trade("B", "2024-12", et(info), ("hold_days", 1), 1.0)], DOLLAR,
                         _ExplodingStore(), CostModel(), sample="dev")
        assert len(res.trades) == 0
    # the same moment written in UTC
    res = run_trades([Trade("B", "2024-12", pd.Timestamp("2024-12-31 21:00", tz="UTC"), ("hold_days", 1), 1.0)],
                     DOLLAR, _ExplodingStore(), CostModel(), sample="dev")
    assert len(res.trades) == 0


def test_a12_holdout_is_the_exact_mirror_of_dev(monkeypatch, daily):
    """Unlocked: dev rows + holdout rows partition the 'all' rows (by signal/info), holdout carries
    no fully-dev trade, and the dev result is identical whether or not the holdout is unlocked."""
    trades = _boundary_trades()
    ps = PriceStore(daily=daily, minute={})
    dev_locked = run_trades(trades, BETA2, ps, CostModel(), sample="dev")
    monkeypatch.setenv("RUN_HOLDOUT", "1")
    dev = run_trades(trades, BETA2, ps, CostModel(), sample="dev")
    hold = run_trades(trades, BETA2, ps, CostModel(), sample="holdout")
    allr = run_trades(trades, BETA2, ps, CostModel(), sample="all")
    pd.testing.assert_frame_equal(dev_locked.trades, dev.trades, check_exact=True)
    pd.testing.assert_frame_equal(dev_locked.daily, dev.daily, check_exact=True)
    executed_hold = hold.trades.loc[hold.trades["skipped_reason"] == ""]
    assert ((executed_hold["d0"] > DEV_END_TS) | (executed_hold["d1"] > DEV_END_TS)).all()
    # every executed trade of 'all' is executed in exactly one of dev / holdout
    key = ["info_ts", "signal_month"]
    ex_all = allr.trades.loc[allr.trades["skipped_reason"] == "", key].astype(str).apply(tuple, axis=1)
    ex_dev = dev.trades.loc[dev.trades["skipped_reason"] == "", key].astype(str).apply(tuple, axis=1)
    ex_hold = executed_hold[key].astype(str).apply(tuple, axis=1)
    assert sorted(ex_all) == sorted(list(ex_dev) + list(ex_hold))
    assert not set(ex_dev) & set(ex_hold)
    # the straddlers that dev counted are executed by the holdout run
    n_straddle = (dev.trades["skipped_reason"] == "straddles_holdout").sum()
    assert n_straddle == 2 and len(executed_hold) >= n_straddle


def test_a13_every_kind_of_skipped_dev_row_carries_only_dev_dates(daily):
    """All seven skip reasons, each for a trade near / across the boundary: whatever row a dev
    result keeps must carry no date after DEV_END and no P&L."""
    hole = daily.loc[~((daily["ticker"] == "BYD") & (daily["date"] == pd.Timestamp("2024-12-18")))]
    ps = PriceStore(daily=hole, minute={})
    trades = [
        Trade("Z", "2024-11", et("2024-12-31 17:00"), ("hold_days", 1), 0.0),                        # zero_weight
        Trade("X", "2024-11", et("2024-12-16 17:00"), ("close_on", pd.Timestamp("2024-12-01")), 1.0), # exit_before_entry
        Trade("H", "2024-11", et("2024-12-16 17:00"), ("hold_days", 3), 1.0),                         # hole -> missing
        Trade("S", "2024-11", et("2024-12-27 17:00"), ("hold_days", 5), 1.0),                         # straddles
    ]
    res = run_trades(trades, DOLLAR, ps, CostModel(), sample="dev")
    t = res.trades
    assert set(t["skipped_reason"]) == {"zero_weight", "exit_before_entry", "missing_price_data", "straddles_holdout"}
    assert (t["d0"].dropna() <= DEV_END_TS).all()
    assert (t.loc[t["skipped_reason"] != "straddles_holdout", "d1"].dropna() <= DEV_END_TS).all()
    assert (t["entry_ts"].dropna() < et("2025-01-01 00:00")).all()
    assert t[PNL_COLS].isna().all().all()
    assert len(res.daily) == 0


# ---- PROBE: the round-6 entry-fill skip is gated on the info DATE, not on the fills it already has
@pytest.mark.xfail(strict=True, reason=(
    "NON-BLOCKING spec gap (round-6 skip path): run_trades' missing_price_data branch at ENTRY "
    "gates dev/holdout on the info DATE only. When the anchor leg has ALREADY filled after "
    "DEV_END (here MGM rolls to 2025-01-02 because 2024-12-31 10:00 is intraday with no 1m bar) "
    "and a later leg has no data, the dev result still gets a 'missing_price_data' row for a trade "
    "whose entry is holdout-period -- ENGINE_SPEC: 'A trade whose ENTRY is already past DEV_END "
    "leaves no row at all in a dev result'. The row carries NaT dates and no P&L (no number leaks), "
    "and the mirror holdout run drops it (info date <= DEV_END), so the trade is counted in the "
    "wrong sample. Fix: in the entry loop, if an already-computed fill is past DEV_END in a dev run "
    "(or before it in a holdout run), drop the trade instead of recording the skip."))
def test_a14_dev_run_leaves_no_row_for_a_trade_whose_anchor_already_filled_in_2025(daily):
    legs_bad = LegSpec(["MGM"], ["ZZZ"], "dollar")             # ZZZ: unknown to the store
    tr = Trade("B", "2024-11", et("2024-12-31 10:00"), ("hold_days", 1), 1.0)
    ps = PriceStore(daily=daily, minute={})
    assert ps.entry_price("MGM", tr.info_ts)[1] == et("2025-01-02 09:30")      # anchor's real fill: 2025
    good = run_trades([tr], LegSpec(["MGM"], ["RRR"], "dollar"), ps, CostModel(), sample="dev")
    assert len(good.trades) == 0                                            # with a priceable hedge: no row
    res = run_trades([tr], legs_bad, ps, CostModel(), sample="dev")
    assert len(res.trades) == 0, res.trades.to_string()


@pytest.mark.xfail(strict=True, reason=(
    "NON-BLOCKING canary failure (same root cause as test_a14): a dev run's trades table depends on "
    "whether 2025 prices EXIST. Info 2024-12-31 10:00 with no 1m bar rolls the fill to 2025-01-02: "
    "with 2025 data the trade is dropped (d0 > DEV_END, no row); on a file truncated at DEV_END the "
    "fallback raises MissingPriceData and the dev result gets a 'missing_price_data' row. No P&L / "
    "metric changes (the row is skipped, NaT dates) -- only len(trades) and skip_counts -- so this "
    "is a holdout-boundary bookkeeping leak, not a P&L look-ahead."))
def test_a15_dev_trades_table_identical_with_or_without_2025_prices(daily):
    trunc = daily.loc[daily["date"] <= DEV_END_TS]
    trades = [Trade("A", "2024-10", et("2024-11-20 17:00"), ("hold_days", 5), 1.0),
              Trade("B", "2024-11", et("2024-12-31 10:00"), ("hold_days", 1), 1.0)]
    full = run_trades(trades, DOLLAR, PriceStore(daily=daily, minute={}), CostModel(), sample="dev")
    cut = run_trades(trades, DOLLAR, PriceStore(daily=trunc, minute={}), CostModel(), sample="dev")
    pd.testing.assert_frame_equal(full.daily, cut.daily, check_exact=True)   # P&L side: identical
    pd.testing.assert_frame_equal(full.trades, cut.trades, check_exact=True)  # table: differs (xfail)


def test_a15b_dev_pnl_identical_with_or_without_2025_prices(daily):
    """The P&L half of a15 holds today: removing every 2025 row changes no number."""
    trunc = daily.loc[daily["date"] <= DEV_END_TS]
    trades = _boundary_trades()
    full = run_trades(trades, BETA2, PriceStore(daily=daily, minute={}), CostModel(), sample="dev")
    cut = run_trades(trades, BETA2, PriceStore(daily=trunc, minute={}), CostModel(), sample="dev")
    pd.testing.assert_frame_equal(full.daily, cut.daily, check_exact=True)
    f = full.trades.loc[full.trades["skipped_reason"] == ""].reset_index(drop=True)
    c = cut.trades.loc[cut.trades["skipped_reason"] == ""].reset_index(drop=True)
    pd.testing.assert_frame_equal(f, c, check_exact=True)


# =================================================================================================
# PART B -- hand-computed P&L (literal prices)
# =================================================================================================
# Worked example used below. One basket name (MGM) and one hedge name (RRR), $1,000,000 base.
# Info Fri 2024-03-08 17:00 -> both legs fill at the Mon 2024-03-11 09:30 open. hold_days=2 ->
# exit at the close of Wed 2024-03-13.
#   MGM: open 100, closes 102 / 105.06 / 99.807   (adj_close = close * 0.985, a constant factor)
#   RRR: open  50, closes  49 /  53.9  / 48.51
# Long MGM $1M:  day1 1e6*(102/100-1)=+20,000 -> value 1,020,000
#                day2 1,020,000*(+3%) = +30,600 -> 1,050,600 ; day3 1,050,600*(-5%) = -52,530
#                MGM total -1,930
# Short RRR $1M: day1 -1e6*(49/50-1)=+20,000 -> value -980,000
#                day2 -980,000*(+10%) = -98,000 -> -1,078,000 ; day3 -1,078,000*(-10%) = +107,800
#                RRR total +29,800
# Gross +27,870 -> gross_ret 0.02787, basket_ret -0.00193, hedge_ret 0.0298.
D0, D_MID, D1 = pd.Timestamp("2024-03-11"), pd.Timestamp("2024-03-12"), pd.Timestamp("2024-03-13")
LITERAL = {
    "MGM": {D0: (100.0, 102.0), D_MID: (101.0, 105.06), D1: (104.0, 99.807)},
    "RRR": {D0: (50.0, 49.0), D_MID: (49.5, 53.9), D1: (53.0, 48.51)},
}


def _literal_daily(daily, literal=LITERAL, adj_factor=0.985, adj_override=None):
    """make_daily() history with the worked-example rows written in by hand."""
    out = daily.copy()
    for sym, rows in literal.items():
        for d, (o, c) in rows.items():
            m = (out["ticker"] == sym) & (out["date"] == d)
            assert m.sum() == 1
            out.loc[m, "open"] = o
            out.loc[m, "close"] = c
            out.loc[m, "adj_close"] = c * adj_factor
            out.loc[m, "high"] = max(o, c) * 1.01
            out.loc[m, "low"] = min(o, c) * 0.99
    for (sym, d), adj in (adj_override or {}).items():
        out.loc[(out["ticker"] == sym) & (out["date"] == d), "adj_close"] = adj
    return out


LEGS_1x1 = LegSpec(["MGM"], ["RRR"], "dollar")
INFO_FRI = et("2024-03-08 17:00")


def test_b1_long_dollar_hedge_literal(daily):
    ps = PriceStore(daily=_literal_daily(daily), minute={})
    res = run_trades([Trade("A", "2024-01", INFO_FRI, ("hold_days", 2), 1.0)], LEGS_1x1, ps, CostModel.zero())
    r = res.trades.iloc[0]
    assert r["skipped_reason"] == "" and r["fill_source"] == "daily_open"
    assert r["d0"] == D0 and r["d1"] == D1 and r["entry_ts"] == et("2024-03-11 09:30")
    assert r["gross_ret"] == pytest.approx(0.02787, abs=1e-12)
    assert r["basket_ret"] == pytest.approx(-0.00193, abs=1e-12)
    assert r["hedge_ret"] == pytest.approx(0.0298, abs=1e-12)
    assert r["hedge_ratio"] == 1.0 and r["cost_ret"] == 0.0 and r["net_ret"] == r["gross_ret"]
    dl = res.daily
    assert list(dl.index) == [D0, D_MID, D1]
    assert dl.loc[D0, "gross_pnl"] == pytest.approx(40_000.0, abs=1e-6)
    assert dl.loc[D_MID, "gross_pnl"] == pytest.approx(30_600.0 - 98_000.0, abs=1e-6)
    assert dl.loc[D1, "gross_pnl"] == pytest.approx(-52_530.0 + 107_800.0, abs=1e-6)
    assert (dl["exposure"] == 1.0).all()
    assert dl["gross_ret"].tolist() == (dl["gross_pnl"] / 1e6).tolist()


def test_b2_short_and_capped_weight_scale_linearly(daily):
    """weight -0.5 flips every sign and halves the dollars; size_from_z caps a z of 3.7 at 2.0, which
    doubles the dollars. The per-unit returns (gross_ret etc.) are the same number either way."""
    ps = PriceStore(daily=_literal_daily(daily), minute={})
    w_cap = size_from_z(3.7, cap=2.0)
    assert w_cap == 2.0 and size_from_z(-9.0, cap=2.0) == -2.0
    out = {}
    for w in (1.0, -0.5, w_cap):
        out[w] = run_trades([Trade("A", "2024-01", INFO_FRI, ("hold_days", 2), w)], LEGS_1x1, ps, CostModel.zero())
    r_short = out[-0.5].trades.iloc[0]
    assert r_short["gross_ret"] == pytest.approx(-0.02787, abs=1e-12)
    assert r_short["basket_ret"] == pytest.approx(0.00193, abs=1e-12)
    assert r_short["hedge_ret"] == pytest.approx(-0.0298, abs=1e-12)
    assert out[-0.5].daily["gross_pnl"].sum() == pytest.approx(-13_935.0, abs=1e-6)
    assert out[2.0].daily["gross_pnl"].sum() == pytest.approx(55_740.0, abs=1e-6)
    assert out[2.0].trades.iloc[0]["gross_ret"] == pytest.approx(0.02787, abs=1e-12)
    assert (out[-0.5].daily["exposure"] == 0.5).all() and (out[2.0].daily["exposure"] == 2.0).all()


def test_b3_costs_and_borrow_literal(daily):
    """No impact (impact_k=0): side cost = fee 1bp + half-spread 3bp = 4bp of each leg's notional,
    paid at entry (d0) and exit (d1). Borrow 0.5%/yr on the SHORT leg's notional for the calendar
    days d0 -> d1 (Mon -> Wed = 2), booked on d1."""
    ps = PriceStore(daily=_literal_daily(daily), minute={})
    cm = CostModel(fee_bps=1.0, default_half_spread_bps=3.0, impact_k=0.0, borrow_annual=0.005)
    for w, short_notional in ((1.0, 1e6), (-0.5, 0.5e6)):
        res = run_trades([Trade("A", "2024-01", INFO_FRI, ("hold_days", 2), w)], LEGS_1x1, ps, cm)
        legs_notional = abs(w) * 1e6                      # each of the two legs
        side = 4e-4 * legs_notional
        borrow = short_notional * 0.005 * 2 / 365
        dl = res.daily
        assert dl.loc[D0, "cost_pnl"] == pytest.approx(-2 * side, abs=1e-9)
        assert dl.loc[D_MID, "cost_pnl"] == 0.0
        assert dl.loc[D1, "cost_pnl"] == pytest.approx(-2 * side - borrow, abs=1e-9)
        r = res.trades.iloc[0]
        assert r["cost_ret"] == pytest.approx(-(4 * side + borrow) / (abs(w) * 1e6), abs=1e-15)
        assert r["net_ret"] == pytest.approx(r["gross_ret"] + r["cost_ret"], abs=1e-15)
        assert (dl["net_pnl"] == dl["gross_pnl"] + dl["cost_pnl"]).all()


def test_b4_impact_cost_uses_sigma_adv_strictly_before_d0(daily):
    """impact = k * sigma * sqrt(notional / ADV), sigma/ADV from the 60 rows dated < d0, read
    straight off the raw frame; the d0 row's own (huge) volume must not count."""
    lit = _literal_daily(daily)
    lit.loc[(lit["ticker"] == "MGM") & (lit["date"] == D0), "dollar_volume"] = 1e15   # on d0: ignored
    ps = PriceStore(daily=lit, minute={})
    cm = CostModel(fee_bps=0.0, default_half_spread_bps=0.0, impact_k=0.7, borrow_annual=0.0)
    res = run_trades([Trade("A", "2024-01", INFO_FRI, ("hold_days", 2), 1.0)], LEGS_1x1, ps, cm)
    expected = 0.0
    for sym in ("MGM", "RRR"):
        sub = lit.loc[lit["ticker"] == sym].set_index("date").sort_index()
        sigma = sub["adj_close"].pct_change().loc[sub.index < D0].tail(60).std(ddof=1)
        adv = sub["dollar_volume"].loc[sub.index < D0].tail(60).mean()
        expected += 2 * 1e6 * 0.7 * sigma * math.sqrt(1e6 / adv)
    assert res.trades.iloc[0]["cost_ret"] == pytest.approx(-expected / 1e6, rel=1e-11)


def test_b5_dividend_long_receives_short_pays(daily):
    """MGM pays $2, ex-date 2024-03-12. Unadjusted closes 102 (d0), 103, 103; adj_close (Yahoo
    style, earlier rows scaled by 1 - 2/102) is 100, 103, 103. Long MGM $1M, no hedge:
      d0: 1e6*(102/100 - 1)          = +20,000  (first day: unadjusted close vs fill)
      d1: 1,020,000*(103/100 - 1)    = +30,600  (adj ratio: price move + the dividend)
      d2: 0
    = +50,600. Using unadjusted closes on day 2 would give only +10,000; the 20,600 difference is the
    dividend on 1,020,000 of stock (2/102 * ... ). A short pays it: -50,600."""
    lit = {"MGM": {D0: (100.0, 102.0), D_MID: (101.0, 103.0), D1: (103.5, 103.0)}}
    over = {("MGM", D0): 100.0, ("MGM", D_MID): 103.0, ("MGM", D1): 103.0}
    ps = PriceStore(daily=_literal_daily(daily, literal=lit, adj_override=over), minute={})
    none = LegSpec(["MGM"], [], "none")
    for w, total in ((1.0, 50_600.0), (-1.0, -50_600.0)):
        res = run_trades([Trade("A", "2024-01", INFO_FRI, ("hold_days", 2), w)], none, ps, CostModel.zero())
        assert res.daily["gross_pnl"].tolist() == pytest.approx([20_000.0 * w, 30_600.0 * w, 0.0], abs=1e-6)
        assert res.daily["gross_pnl"].sum() == pytest.approx(total, abs=1e-6)
        assert res.trades.iloc[0]["hedge_ratio"] == 0.0


def _hand_minute(sym, day, base, missing=None):
    """Literal 1m bars for one session: the bar opening i minutes after 09:30 has open base+0.01*i.
    `missing` = (start, end) clock strings of bars that do not exist."""
    o, c = session_open_close(day)
    ts = pd.date_range(o, c - pd.Timedelta(minutes=1), freq="1min")
    i = np.arange(len(ts))
    df = pd.DataFrame({"ts": ts, "open": base + 0.01 * i, "high": base + 0.01 * i + 0.05,
                       "low": base + 0.01 * i - 0.05, "close": base + 0.01 * i, "volume": 100.0, "rth": True})
    if missing is not None:
        g0, g1 = (pd.Timestamp(f"{day.date()} {x}", tz=TZ) for x in missing)
        df = df.loc[~((df["ts"] >= g0) & (df["ts"] < g1))]
    return df


def test_b6_intraday_minute_fill_vs_daily_open_literal(daily):
    """Info Mon 2024-03-11 10:17. MGM fills on the 10:17 bar (open 100.47); RRR has no bars
    10:00-10:20, so its first bar at/after 10:17 is 10:21 (open 50.51) -- same session, same source,
    4 minutes later: still a fill (ENGINE_SPEC note 7). Each leg books its OWN fill price:
      MGM d0: 1e6*(102/100.47 - 1);  RRR d0: -1e6*(49/50.51 - 1); later days as in the worked example.
    Pre-market info (09:00) fills both on the 09:30 bar (opens 100 / 50) = the daily-open numbers."""
    lit = _literal_daily(daily)
    minute = {"MGM": _hand_minute("MGM", D0, 100.0), "RRR": _hand_minute("RRR", D0, 50.0, missing=("10:00", "10:21"))}
    ps = PriceStore(daily=lit, minute=minute)
    res = run_trades([Trade("A", "2024-01", et("2024-03-11 10:17"), ("hold_days", 2), 1.0)], LEGS_1x1, ps,
                     CostModel.zero())
    r = res.trades.iloc[0]
    assert r["skipped_reason"] == "" and r["fill_source"] == "1m"
    assert r["entry_ts"] == et("2024-03-11 10:17") and r["d0"] == D0 and r["d1"] == D1
    mgm_d0 = 1e6 * (102.0 / 100.47 - 1.0)
    rrr_d0 = -1e6 * (49.0 / 50.51 - 1.0)
    mgm_v, rrr_v = 1e6 + mgm_d0, -1e6 + rrr_d0
    mgm_rest = mgm_v * 0.03 + mgm_v * 1.03 * (-0.05)
    rrr_rest = rrr_v * 0.10 + rrr_v * 1.10 * (-0.10)
    assert res.daily.loc[D0, "gross_pnl"] == pytest.approx(mgm_d0 + rrr_d0, abs=1e-6)
    assert r["basket_ret"] == pytest.approx((mgm_d0 + mgm_rest) / 1e6, abs=1e-12)
    assert r["hedge_ret"] == pytest.approx((rrr_d0 + rrr_rest) / 1e6, abs=1e-12)
    # pre-market info -> 09:30 bars -> identical to the daily-open worked example
    pre = run_trades([Trade("A", "2024-01", et("2024-03-11 09:00"), ("hold_days", 2), 1.0)], LEGS_1x1, ps,
                     CostModel.zero()).trades.iloc[0]
    assert pre["fill_source"] == "1m" and pre["entry_ts"] == et("2024-03-11 09:30")
    assert pre["gross_ret"] == pytest.approx(0.02787, abs=1e-12)
    # a leg with no bar within 30 minutes -> whole trade voided, nothing booked
    minute_late = {"MGM": minute["MGM"], "RRR": _hand_minute("RRR", D0, 50.0, missing=("10:00", "10:48"))}
    late = run_trades([Trade("A", "2024-01", et("2024-03-11 10:17"), ("hold_days", 2), 1.0)], LEGS_1x1,
                      PriceStore(daily=lit, minute=minute_late), CostModel.zero())
    assert late.trades.iloc[0]["skipped_reason"] == "leg_fill_mismatch" and len(late.daily) == 0


def test_b7_beta_hedge_literal_ratio_and_linearity(daily):
    """Beta hedge: hedge notional = beta * basket notional, beta = OLS slope of MGM's daily returns on
    RRR's over the 252 rows dated < d0, computed here straight from the frame. Because the hedge leg
    is linear in its notional, beta-hedged hedge_ret = beta * (dollar-hedged hedge_ret)."""
    lit = _literal_daily(daily)
    ps = PriceStore(daily=lit, minute={})
    tr = Trade("A", "2024-01", INFO_FRI, ("hold_days", 2), 1.0)
    rb = run_trades([tr], LegSpec(["MGM"], ["RRR"], "beta"), ps, CostModel.zero()).trades.iloc[0]
    rd = run_trades([tr], LEGS_1x1, ps, CostModel.zero()).trades.iloc[0]
    ret = {s: lit.loc[lit["ticker"] == s].set_index("date").sort_index()["adj_close"].pct_change() for s in ("MGM", "RRR")}
    both = pd.concat([ret["MGM"], ret["RRR"]], axis=1, keys=["y", "x"]).dropna()
    hist = both.loc[both.index < D0].tail(252)
    beta = float(np.cov(hist["y"], hist["x"], ddof=1)[0, 1] / np.var(hist["x"], ddof=1))
    assert rb["hedge_ratio"] == pytest.approx(beta, rel=1e-12)
    assert rb["basket_ret"] == rd["basket_ret"]
    assert rb["hedge_ret"] == pytest.approx(beta * rd["hedge_ret"], rel=1e-12)
    assert rb["gross_ret"] == pytest.approx(rb["basket_ret"] + rb["hedge_ret"], abs=1e-15)
    # borrow follows the SIGN of each leg: basket notional w*1e6, hedge notional -w*beta*1e6; only
    # legs with a negative notional pay borrow. With beta < 0 (as in this data) and w=+1 neither leg
    # is short... the hedge is LONG (-1*beta > 0) and the basket long; with w=-1 BOTH are short.
    cm = CostModel(fee_bps=0.0, default_half_spread_bps=0.0, impact_k=0.0, borrow_annual=0.01)
    for w in (1.0, -1.0):
        rs = run_trades([Trade("A", "2024-01", INFO_FRI, ("hold_days", 2), w)], LegSpec(["MGM"], ["RRR"], "beta"),
                        ps, cm).trades.iloc[0]
        legs_n = [w * 1e6, -w * beta * 1e6]
        borrow = sum(-n * 0.01 * 2 / 365 for n in legs_n if n < 0)
        assert rs["cost_ret"] == pytest.approx(-borrow / 1e6, rel=1e-12, abs=1e-18), (w, beta)


def test_b8_overlapping_trades_simply_add(daily):
    """Daily table of a portfolio == the sum of each trade's own daily table (aligned, zero where
    flat), and exposure == sum of |weight| of the trades open that day."""
    trades = _mixed_trades()
    ps = PriceStore(daily=daily, minute={})
    port = run_trades(trades, BETA2, ps, CostModel())
    total = None
    for tr in trades:
        one = run_trades([tr], BETA2, ps, CostModel()).daily
        if len(one) == 0:
            continue
        total = one if total is None else total.add(one, fill_value=0.0)
    total = total.reindex(port.daily.index, fill_value=0.0)
    for c in ["gross_pnl", "cost_pnl", "net_pnl", "exposure"]:
        np.testing.assert_allclose(port.daily[c].to_numpy(), total[c].to_numpy(), rtol=0, atol=1e-7, err_msg=c)
    # the first two trades really overlap
    t = port.trades
    assert t.loc[1, "d0"] <= t.loc[0, "d1"] and t.loc[1, "skipped_reason"] == ""
    assert port.daily.loc[t.loc[1, "d0"], "exposure"] == pytest.approx(1.6)
    # every session between the first entry and the last exit is present (zeros when flat)
    assert list(port.daily.index) == list(trading_days(t["d0"].min(), t["d1"].max()))


def test_b9_trades_table_reconciles_with_daily_table(daily):
    trades = _mixed_trades()
    port = run_trades(trades, BETA2, PriceStore(daily=daily, minute={}), CostModel(), base_notional=2.5e6)
    t = port.trades.loc[port.trades["skipped_reason"] == ""]
    scale = t["weight"].abs() * 2.5e6
    assert (t["gross_ret"] * scale).sum() == pytest.approx(port.daily["gross_pnl"].sum(), rel=1e-12)
    assert (t["cost_ret"] * scale).sum() == pytest.approx(port.daily["cost_pnl"].sum(), rel=1e-12)
    assert (t["net_ret"] * scale).sum() == pytest.approx(port.daily["net_pnl"].sum(), rel=1e-12)
    assert (port.daily["net_ret"] * 2.5e6).to_numpy() == pytest.approx(port.daily["net_pnl"].to_numpy(), rel=1e-12)
    assert ((t["basket_ret"] + t["hedge_ret"]) - t["gross_ret"]).abs().max() < 1e-15
    assert (t["cost_ret"] < 0).all()


def test_b10_borrow_counts_calendar_days_over_a_weekend(daily):
    """d0 Fri 2024-03-15 -> d1 Mon 2024-03-18: 3 calendar days of borrow on the short leg."""
    ps = PriceStore(daily=daily, minute={})
    cm = CostModel(fee_bps=0.0, default_half_spread_bps=0.0, impact_k=0.0, borrow_annual=0.0365)
    r = run_trades([Trade("A", "2024-03", et("2024-03-14 17:00"), ("hold_days", 1), 1.0)], LEGS_1x1, ps, cm)
    t = r.trades.iloc[0]
    assert t["d0"] == pd.Timestamp("2024-03-15") and t["d1"] == pd.Timestamp("2024-03-18")
    assert t["cost_ret"] == pytest.approx(-1e6 * 0.0365 * 3 / 365 / 1e6, rel=1e-12)
    assert r.daily.loc[pd.Timestamp("2024-03-18"), "cost_pnl"] == pytest.approx(-300.0, rel=1e-12)


# =================================================================================================
# PART C -- skip-instead-of-crash paths leave no partial P&L; configuration checks raise
# =================================================================================================
def _assert_skip_row_is_clean(row):
    for c in PNL_COLS:
        assert pd.isna(row[c]), (c, row[c])


def _drop(daily, sym, dates):
    dates = pd.to_datetime(dates)
    return daily.loc[~((daily["ticker"] == sym) & daily["date"].isin(dates))]


@pytest.mark.parametrize("bad_sym", ["MGM", "WYNN", "RRR", "BYD"])
@pytest.mark.parametrize("kind", ["hole", "ends_before_exit", "ends_before_entry", "absent"])
def test_c1_a_skipped_trade_adds_nothing_to_the_daily_table(daily, bad_sym, kind):
    """A trade the store cannot price, OVERLAPPING a good trade, whichever leg is broken (the first
    basket leg, the last hedge leg, or one in between): the portfolio's daily table must equal the
    good trade's alone -- any P&L or cost from the broken trade's other legs would show up here."""
    good = Trade("G", "2024-03", et("2024-03-08 17:00"), ("hold_days", 6), 1.0)          # 03-11 .. 03-19
    bad = Trade("B", "2024-03", et("2024-03-11 17:00"), ("hold_days", 4), -1.3)          # 03-12 .. 03-18
    if kind == "hole":
        data = _drop(daily, bad_sym, ["2024-03-14"])
        want = "missing_price_data"
    elif kind == "ends_before_exit":
        data = daily.loc[~((daily["ticker"] == bad_sym) & (daily["date"] > pd.Timestamp("2024-03-14")))]
        want = "exit_beyond_data"
    elif kind == "ends_before_entry":
        data = daily.loc[~((daily["ticker"] == bad_sym) & (daily["date"] > pd.Timestamp("2024-03-08")))]
        want = "missing_price_data"
    else:
        data = daily.loc[daily["ticker"] != bad_sym]
        want = "missing_price_data"
    ps = PriceStore(daily=data, minute={})
    # (1) the broken trade on its own: one clean skip row, no daily rows at all
    res = run_trades([bad], DOLLAR, ps, CostModel())
    r = res.trades.iloc[0]
    assert r["skipped_reason"] == want, (kind, bad_sym, r["skipped_reason"])
    _assert_skip_row_is_clean(r)
    assert len(res.daily) == 0 and res.skip_counts == {want: 1}
    if kind in ("ends_before_entry", "absent"):
        assert pd.isna(r["d0"]) and pd.isna(r["entry_ts"]) and r["fill_source"] == ""
    # (2) alongside an overlapping GOOD trade in one run: universe_filter turns bad_sym off for the
    # good trade only (its info date is 2024-03-08), so the good trade completes on the same store.
    # The portfolio's daily table must be bit-identical to the good trade's alone.
    gdate = pd.Timestamp("2024-03-08")
    legs_mixed = LegSpec(["MGM", "WYNN"], ["RRR", "BYD"], "dollar",
                         universe_filter=lambda s, d: not (s == bad_sym and d == gdate))
    port = run_trades([good, bad], legs_mixed, ps, CostModel())
    solo = run_trades([good], legs_mixed, ps, CostModel())
    assert port.trades.iloc[0]["skipped_reason"] == "" and len(solo.daily) == 7
    assert port.trades.iloc[1]["skipped_reason"] == want
    _assert_skip_row_is_clean(port.trades.iloc[1])
    pd.testing.assert_frame_equal(port.daily, solo.daily, check_exact=True)
    pd.testing.assert_frame_equal(port.trades.iloc[[0]], solo.trades, check_exact=True)


def test_c2_minute_fill_but_no_daily_bar_on_d0_is_skipped_cleanly(daily):
    """A leg that fills on a real 1m bar but has no DAILY bar on d0 (so no close to mark at): the
    trade is skipped with no P&L, not crashed, and nothing reaches the daily table."""
    data = _drop(daily, "RRR", ["2024-03-11"])
    minute = {"MGM": _hand_minute("MGM", D0, 100.0), "RRR": _hand_minute("RRR", D0, 50.0)}
    res = run_trades([Trade("A", "2024-01", et("2024-03-11 10:17"), ("hold_days", 2), 1.0)], LEGS_1x1,
                     PriceStore(daily=data, minute=minute), CostModel())
    r = res.trades.iloc[0]
    assert r["skipped_reason"] == "missing_price_data" and r["d0"] == D0
    _assert_skip_row_is_clean(r)
    assert len(res.daily) == 0


def test_c3_a_blank_present_bar_still_raises_not_skips(daily):
    blank = daily.copy()
    blank.loc[(blank["ticker"] == "BYD") & (blank["date"] == pd.Timestamp("2024-03-13")), "close"] = np.nan
    blank.loc[(blank["ticker"] == "BYD") & (blank["date"] == pd.Timestamp("2024-03-13")), "adj_close"] = np.nan
    with pytest.raises(ValueError, match="BYD"):
        run_trades([Trade("A", "2024-03", et("2024-03-11 17:00"), ("hold_days", 3), 1.0)], DOLLAR,
                   PriceStore(daily=blank, minute={}), CostModel())


def test_c4_missing_price_data_is_both_keyerror_and_valueerror(daily):
    ps = PriceStore(daily=daily, minute={})
    with pytest.raises(MissingPriceData):
        ps.close("ZZZ", pd.Timestamp("2024-03-11"))
    assert issubclass(MissingPriceData, KeyError) and issubclass(MissingPriceData, ValueError)
    assert issubclass(MissingPriceData, LookupError)


def test_c5_holdout_gating_of_a_missing_data_skip(monkeypatch, daily):
    """A missing-data row for a holdout-period trade never appears in a dev result, and a dev one
    never in a holdout result."""
    data = daily.loc[daily["ticker"] != "BYD"]
    ps = PriceStore(daily=data, minute={})
    trades = [Trade("D", "2024-03", et("2024-03-11 17:00"), ("hold_days", 3), 1.0),
              Trade("H", "2025-01", et("2025-02-10 17:00"), ("hold_days", 3), 1.0)]
    dev = run_trades(trades, DOLLAR, ps, CostModel(), sample="dev")
    assert list(dev.trades["sleeve"]) == ["D"] and dev.skip_counts == {"missing_price_data": 1}
    monkeypatch.setenv("RUN_HOLDOUT", "1")
    hold = run_trades(trades, DOLLAR, ps, CostModel(), sample="holdout")
    assert list(hold.trades["sleeve"]) == ["H"] and hold.skip_counts == {"missing_price_data": 1}


# ---------------------------------------------------------------------- configuration checks
@pytest.mark.parametrize("bn", [0, 0.0, -1.0, -1e6, float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("trades", ["empty", "one"])
def test_c6_bad_base_notional_raises_before_any_price_lookup(bn, trades):
    tl = [] if trades == "empty" else [Trade("A", "2024-01", et("2024-03-08 17:00"), ("hold_days", 2), 1.0)]
    with pytest.raises(ValueError, match="base_notional"):
        run_trades(tl, DOLLAR, _ExplodingStore(), CostModel(), base_notional=bn)


@pytest.mark.parametrize("legs", [
    LegSpec(["MGM", "MGM"], ["RRR"], "dollar"),
    LegSpec(["MGM"], ["RRR", "RRR"], "dollar"),
    LegSpec(["MGM", "WYNN"], ["WYNN", "RRR"], "dollar"),
    LegSpec(["MGM", "WYNN"], ["MGM"], "beta"),
    LegSpec(["MGM", "WYNN", "MGM"], [], "none"),
], ids=["dup_basket", "dup_hedge", "both_sides", "both_sides_beta", "dup_basket_nohedge"])
@pytest.mark.parametrize("trades", ["empty", "one"])
def test_c7_duplicate_symbols_raise_before_any_price_lookup(legs, trades):
    tl = [] if trades == "empty" else [Trade("A", "2024-01", et("2024-03-08 17:00"), ("hold_days", 2), 1.0)]
    with pytest.raises(ValueError, match="more than once|BOTH"):
        run_trades(tl, legs, _ExplodingStore(), CostModel())


def test_c8_good_base_notional_scales_dollars_not_returns(daily):
    ps = PriceStore(daily=daily, minute={})
    tr = [Trade("A", "2024-01", et("2024-03-08 17:00"), ("hold_days", 2), 1.0)]
    a = run_trades(tr, DOLLAR, ps, CostModel.zero(), base_notional=1e6)
    b = run_trades(tr, DOLLAR, ps, CostModel.zero(), base_notional=3e6)
    assert b.trades.iloc[0]["gross_ret"] == pytest.approx(a.trades.iloc[0]["gross_ret"], rel=1e-13)
    np.testing.assert_allclose(b.daily["gross_pnl"].to_numpy(), 3 * a.daily["gross_pnl"].to_numpy(), rtol=1e-13)
    pd.testing.assert_series_equal(a.daily["gross_ret"], b.daily["gross_ret"], check_exact=False, rtol=1e-13)
