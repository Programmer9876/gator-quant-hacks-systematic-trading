"""
test_engine_lookahead.py -- adversarial LOOK-AHEAD / LEAKAGE canary tests for src/lib.

Idea of every "canary" test here: build a fully synthetic world, compute something, then
SCRAMBLE the data the computation is NOT allowed to see (the future, or the pre-entry past
for P&L) and assert the answer did not move by a single bit. If it moves, information leaked.

Sections:
  1. signals.expanding_z / yoy       -- future values never change past z; COVID months never enter mean/std
  2. PriceStore.sigma_adv / beta     -- prices on/after d never change the estimate
  3. engine.run_trades               -- prices after the exit session (and before entry) never change a trade
  4. PriceStore.entry_price          -- a fill is NEVER timestamped before the information time
  5. metrics.vol_target              -- scale_t only uses returns through t-1
  6. holdout guard                   -- holdout/all locked without RUN_HOLDOUT=1; dev = entry date <= DEV_END

Pure synthetic data: no file under data/ is ever read (PriceStore always gets daily=... and
minute={...} or minute={} -- never minute=None, which would lazy-load real parquet files).
Run:  python -m pytest tests/test_engine_lookahead.py -q
"""
import numpy as np
import pandas as pd
import pytest

from src.config import DEV_END, TZ
from src.lib import bt_crosscheck
from src.lib import engine as engine_mod
from src.lib.calendar import session_open_close, trading_days
from src.lib.costs import CostModel
from src.lib.engine import LegSpec, Trade, run_trades
from src.lib.metrics import vol_target
from src.lib.prices import PriceStore
from src.lib.signals import expanding_z, yoy

SYMS = ["MGM", "WYNN", "RRR", "BYD", "SPY"]
PRICE_COLS = ["open", "high", "low", "close", "adj_close"]
VOL_COLS = ["volume", "dollar_volume"]
TRADE_CHECK_COLS = ["entry_ts", "d0", "d1", "gross_ret", "cost_ret", "net_ret",
                    "basket_ret", "hedge_ret", "hedge_ratio", "fill_source", "skipped_reason"]


# =============================================================================================
# Synthetic data builders
# =============================================================================================
def make_daily(start="2023-06-01", end="2025-03-31", syms=SYMS, seed=0) -> pd.DataFrame:
    """Long-format daily OHLCV (PriceStore 'daily' shape). adj_close != close before a fake
    dividend on 2024-06-14 so adjusted and unadjusted prices are genuinely different series."""
    rng = np.random.default_rng(seed)
    days = trading_days(start, end)
    rows = []
    for k, sym in enumerate(syms):
        p0 = 40.0 + 30.0 * k
        rets = rng.normal(0.0004, 0.015, len(days))
        close = p0 * np.cumprod(1 + rets)
        prev_close = np.concatenate([[p0], close[:-1]])
        open_ = prev_close * (1 + rng.normal(0, 0.006, len(days)))
        adj_factor = np.where(days < pd.Timestamp("2024-06-14"), 0.985, 1.0)
        vol = rng.integers(1_000_000, 5_000_000, len(days)).astype(float)
        for i, d in enumerate(days):
            rows.append({
                "date": d, "ticker": sym, "open": open_[i],
                "high": max(open_[i], close[i]) * 1.004, "low": min(open_[i], close[i]) * 0.996,
                "close": close[i], "adj_close": close[i] * adj_factor[i],
                "volume": vol[i], "dollar_volume": vol[i] * close[i],
            })
    return pd.DataFrame(rows)


def make_minute(daily: pd.DataFrame, sym: str, sessions, seed=1, drop_frac=0.0, gap=None) -> pd.DataFrame:
    """1-minute bars for `sym` on each session in `sessions`: RTH bars (rth=True) from the session
    open up to the close, plus pre-market 08:00-09:29 and after-hours 16:00-16:59 bars (rth=False)
    that must NEVER be used for fills. drop_frac randomly removes RTH bars; gap=(start,end) clock
    strings removes a block of RTH bars (e.g. a halt)."""
    rng = np.random.default_rng(seed)
    dsub = daily.loc[daily["ticker"] == sym].set_index("date")
    frames = []
    for d in sessions:
        d = pd.Timestamp(d)
        o, c = session_open_close(d)
        rth_ts = pd.date_range(o, c - pd.Timedelta(minutes=1), freq="1min")
        pre_ts = pd.date_range(o.normalize() + pd.Timedelta(hours=8), o - pd.Timedelta(minutes=1), freq="1min")
        post_ts = pd.date_range(c, c + pd.Timedelta(minutes=59), freq="1min")
        px0 = float(dsub.loc[d, "open"]) if d in dsub.index else 100.0
        for ts_idx, is_rth in ((pre_ts, False), (rth_ts, True), (post_ts, False)):
            n = len(ts_idx)
            px = px0 * np.cumprod(1 + rng.normal(0, 0.0005, n))
            df = pd.DataFrame({"ts": ts_idx, "open": px, "high": px * 1.0005, "low": px * 0.9995,
                               "close": px, "volume": 1000.0, "rth": is_rth})
            if is_rth:
                keep = rng.random(n) >= drop_frac
                keep[0] = True  # keep the 09:30 bar so pre-market tests have something to hit
                if gap is not None:
                    g0 = pd.Timestamp(f"{d.date()} {gap[0]}", tz=TZ)
                    g1 = pd.Timestamp(f"{d.date()} {gap[1]}", tz=TZ)
                    keep &= ~((df["ts"] >= g0) & (df["ts"] < g1)).to_numpy()
                df = df.loc[keep]
            frames.append(df)
    return pd.concat(frames, ignore_index=True)


def scramble(df: pd.DataFrame, mask, seed=99) -> pd.DataFrame:
    """Return a copy of a daily or minute frame with every price/volume column on rows `mask`
    multiplied by an independent random factor (so returns, closes, opens, volumes all change)."""
    out = df.copy()
    rng = np.random.default_rng(seed)
    mask = np.asarray(mask, dtype=bool)
    n = int(mask.sum())
    if n == 0:
        return out
    for col in PRICE_COLS + VOL_COLS:
        if col in out.columns:
            out.loc[mask, col] = out.loc[mask, col].to_numpy() * rng.uniform(0.5, 1.7, n)
    return out


def et(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz=TZ)


@pytest.fixture(scope="module")
def daily():
    return make_daily()


@pytest.fixture(autouse=True)
def _no_holdout(monkeypatch):
    """Every test starts with the holdout LOCKED, regardless of the caller's shell env."""
    monkeypatch.delenv("RUN_HOLDOUT", raising=False)


# =============================================================================================
# 1. signals.expanding_z / yoy
# =============================================================================================
def _monthly(n=120, seed=3) -> pd.Series:
    idx = pd.period_range("2015-01", periods=n, freq="M").strftime("%Y-%m")
    return pd.Series(np.random.default_rng(seed).normal(0.02, 0.05, n), index=idx)


def _covid_flag(index) -> pd.Series:
    return pd.Series([1 if "2020-03" <= m <= "2022-06" else 0 for m in index], index=index)


@pytest.mark.parametrize("past_only", [True, False])
@pytest.mark.parametrize("use_exclude", [False, True])
def test_expanding_z_future_values_never_change_past_z(past_only, use_exclude):
    s = _monthly()
    excl = _covid_flag(s.index) if use_exclude else None
    base = expanding_z(s, min_periods=12, exclude=excl, past_only=past_only)
    rng = np.random.default_rng(7)
    for T in (13, 30, 61, 64, 90, 119):
        s2 = s.copy()
        s2.iloc[T:] = rng.normal(5.0, 50.0, len(s) - T)       # wild future values
        z2 = expanding_z(s2, min_periods=12, exclude=excl, past_only=past_only)
        pd.testing.assert_series_equal(base.iloc[:T], z2.iloc[:T], check_exact=True,
                                       obj=f"z[:T] after perturbing s[T:] (T={T})")


def test_expanding_z_past_only_zT_depends_on_xT_only_through_numerator():
    """past_only=True: changing x_T must leave mean/std(hist) untouched, i.e.
    z_T' - z_T == (x_T' - x_T) / std(hist) exactly, with std(hist) from x_<T only."""
    s = _monthly()
    excl = _covid_flag(s.index)
    z = expanding_z(s, exclude=excl, past_only=True)
    for T in (20, 45, 80, 110):
        hist = s.iloc[:T][excl.iloc[:T] == 0]
        mu, sd = hist.mean(), hist.std(ddof=1)
        assert z.iloc[T] == pytest.approx((s.iloc[T] - mu) / sd, rel=1e-9, abs=1e-12)
        s2 = s.copy()
        s2.iloc[T] = s.iloc[T] + 3.0
        z2 = expanding_z(s2, exclude=excl, past_only=True)
        assert z2.iloc[T] - z.iloc[T] == pytest.approx(3.0 / sd, rel=1e-9)


def test_expanding_z_past_only_false_includes_xt_and_matches_manual():
    s = _monthly()
    z = expanding_z(s, past_only=False)
    for T in (15, 50, 100):
        hist = s.iloc[: T + 1]
        assert z.iloc[T] == pytest.approx((s.iloc[T] - hist.mean()) / hist.std(ddof=1), rel=1e-9)


def test_expanding_z_covid_months_never_enter_mean_or_std():
    s = _monthly()
    excl = _covid_flag(s.index)
    base = expanding_z(s, exclude=excl)
    # (a) Blow the COVID values up: every NON-covid z must be bit-identical.
    s2 = s.copy()
    s2.loc[excl == 1] = 1e6
    z2 = expanding_z(s2, exclude=excl)
    non = excl == 0
    pd.testing.assert_series_equal(base[non], z2[non], check_exact=True)
    # (b) Same as computing z with the COVID rows deleted from the series entirely.
    z_dropped = expanding_z(s[non], exclude=None)
    pd.testing.assert_series_equal(base[non], z_dropped, rtol=1e-12, atol=1e-12, check_names=False)
    # (c) A COVID row's own z is still produced, from pre-COVID-only history.
    T = list(s.index).index("2021-06")
    hist = s.iloc[:T][excl.iloc[:T] == 0]
    assert base.iloc[T] == pytest.approx((s.iloc[T] - hist.mean()) / hist.std(ddof=1), rel=1e-9)
    # (d) The first post-COVID month's history excludes all 28 COVID months.
    T2 = list(s.index).index("2022-07")
    hist2 = s.iloc[:T2][excl.iloc[:T2] == 0]
    assert len(hist2) == T2 - 28
    assert base.iloc[T2] == pytest.approx((s.iloc[T2] - hist2.mean()) / hist2.std(ddof=1), rel=1e-9)


def test_expanding_z_min_periods_counts_only_usable_history():
    """NaN until >= min_periods NON-excluded, non-NaN values strictly before t."""
    s = _monthly(n=40)
    excl = pd.Series(0, index=s.index)
    excl.iloc[2:8] = 1          # 6 excluded months early on
    s.iloc[9] = np.nan           # and one missing value
    z = expanding_z(s, min_periods=12, exclude=excl)
    for t in range(len(s)):
        n_hist = int(((excl.iloc[:t] == 0) & s.iloc[:t].notna()).sum())
        if n_hist < 12:
            assert pd.isna(z.iloc[t]), f"t={t} has only {n_hist} usable history values"
    first_valid = next(t for t in range(len(s)) if pd.notna(z.iloc[t]))
    assert int(((excl.iloc[:first_valid] == 0) & s.iloc[:first_valid].notna()).sum()) == 12


def test_yoy_future_values_never_change_past():
    s = _monthly().abs() + 1.0
    base = yoy(s)
    s2 = s.copy()
    s2.iloc[60:] = 999.0
    pd.testing.assert_series_equal(base.iloc[:60], yoy(s2).iloc[:60], check_exact=True)


# =============================================================================================
# 2. PriceStore.sigma_adv / beta
# =============================================================================================
@pytest.mark.parametrize("d", ["2024-03-01", "2024-06-14", "2024-12-02"])
def test_sigma_adv_and_beta_ignore_prices_on_and_after_d(daily, d):
    d = pd.Timestamp(d)
    ps = PriceStore(daily=daily, minute={})
    base_sa = {s: ps.sigma_adv(s, d) for s in SYMS}
    base_beta = {s: ps.beta(s, "SPY", d) for s in ["MGM", "WYNN", "RRR", "BYD"]}
    base_bb = engine_mod._basket_hedge_beta(ps, ["MGM", "WYNN"], ["RRR", "BYD"], d)

    for mask_name, mask in (("on_and_after", daily["date"] >= d), ("on_only", daily["date"] == d)):
        ps2 = PriceStore(daily=scramble(daily, mask), minute={})
        for s in SYMS:
            assert ps2.sigma_adv(s, d) == base_sa[s], f"sigma_adv({s}) moved when scrambling {mask_name} {d.date()}"
        for s in base_beta:
            assert ps2.beta(s, "SPY", d) == base_beta[s], f"beta({s}) moved when scrambling {mask_name}"
        assert engine_mod._basket_hedge_beta(ps2, ["MGM", "WYNN"], ["RRR", "BYD"], d) == base_bb


def test_sigma_adv_matches_manual_strictly_before_d(daily):
    d = pd.Timestamp("2024-09-10")
    ps = PriceStore(daily=daily, minute={})
    sub = daily.loc[daily["ticker"] == "MGM"].set_index("date").sort_index()
    rets = sub["adj_close"].pct_change()
    exp_sigma = rets.loc[rets.index < d].tail(60).std(ddof=1)
    exp_adv = sub.loc[sub.index < d, "dollar_volume"].tail(60).mean()
    sigma, adv = ps.sigma_adv("MGM", d)
    assert sigma == pytest.approx(exp_sigma, rel=1e-12)
    assert adv == pytest.approx(exp_adv, rel=1e-12)
    # the window's last return is the one ENDING on the previous session, not on d
    last_used = rets.loc[rets.index < d].index[-1]
    assert last_used < d


# =============================================================================================
# 3. engine.run_trades
# =============================================================================================
DOLLAR_LEGS = LegSpec(long_basket=["MGM", "WYNN"], hedge=["RRR", "BYD"], hedge_mode="dollar")
BETA_LEGS = LegSpec(long_basket=["MGM", "WYNN"], hedge=["SPY"], hedge_mode="beta")


def _sample_trades():
    return [
        Trade("A", "2024-01", et("2024-02-20 17:00"), ("hold_days", 5), 1.0),
        Trade("A", "2024-03", et("2024-04-19 17:00"), ("close_on", pd.Timestamp("2024-04-27")), -1.5),  # Sat -> Mon
        Trade("B", "2024-05", et("2024-06-12 17:00"), ("hold_days", 3), 0.7),     # spans the adj_close step
        Trade("C", "2024-08", et("2024-09-20 17:00"), ("close_on", pd.Timestamp("2024-10-04")), -0.4),
        Trade("A", "2024-10", et("2024-11-26 17:00"), ("hold_days", 4), 2.0),     # Thanksgiving + early close
    ]


def _row(res, i):
    return res.trades.iloc[i][TRADE_CHECK_COLS]


@pytest.mark.parametrize("legs", [DOLLAR_LEGS, BETA_LEGS], ids=["dollar", "beta"])
@pytest.mark.parametrize("costs", [CostModel.zero(), CostModel()], ids=["gross", "net"])
def test_engine_trade_unchanged_when_prices_after_exit_scrambled(daily, legs, costs):
    for k, tr in enumerate(_sample_trades()):
        base = run_trades([tr], legs, PriceStore(daily=daily, minute={}), costs)
        d1 = base.trades["d1"].iloc[0]
        assert base.trades["skipped_reason"].iloc[0] == ""
        ps2 = PriceStore(daily=scramble(daily, daily["date"] > d1, seed=k), minute={})
        res2 = run_trades([tr], legs, ps2, costs)
        pd.testing.assert_series_equal(_row(base, 0), _row(res2, 0), check_exact=True,
                                       obj=f"trade {k} after scrambling prices > d1={d1.date()}")
        pd.testing.assert_frame_equal(base.daily, res2.daily, check_exact=True)


def test_engine_daily_table_unchanged_when_prices_after_last_exit_scrambled(daily):
    trades = _sample_trades()
    base = run_trades(trades, DOLLAR_LEGS, PriceStore(daily=daily, minute={}), CostModel())
    last = base.daily.index.max()
    res2 = run_trades(trades, DOLLAR_LEGS, PriceStore(daily=scramble(daily, daily["date"] > last), minute={}),
                      CostModel())
    pd.testing.assert_frame_equal(base.daily, res2.daily, check_exact=True)
    pd.testing.assert_frame_equal(base.trades, res2.trades, check_exact=True)


@pytest.mark.parametrize("legs", [DOLLAR_LEGS, LegSpec(["MGM", "WYNN"], [], "none")], ids=["dollar", "none"])
def test_engine_gross_pnl_unchanged_when_all_prices_before_entry_scrambled(daily, legs):
    """Gross P&L with a dollar (or no) hedge uses NOTHING before d0 (no sigma/ADV/beta dependency)."""
    for k, tr in enumerate(_sample_trades()):
        base = run_trades([tr], legs, PriceStore(daily=daily, minute={}), CostModel.zero())
        d0 = base.trades["d0"].iloc[0]
        ps2 = PriceStore(daily=scramble(daily, daily["date"] < d0, seed=10 + k), minute={})
        res2 = run_trades([tr], legs, ps2, CostModel.zero())
        pd.testing.assert_series_equal(_row(base, 0), _row(res2, 0), check_exact=True,
                                       obj=f"trade {k} after scrambling prices < d0={d0.date()}")
        pd.testing.assert_frame_equal(base.daily, res2.daily, check_exact=True)


def test_engine_net_beta_pnl_unchanged_when_prices_older_than_lookbacks_scrambled(daily):
    """With costs (sigma/ADV, 60 sessions) and beta hedge (252 sessions) the only legitimate
    pre-entry dependency is those windows. Scramble everything older than 260 sessions before
    d0 -> nothing may change (proves the windows really are bounded, not expanding).

    check_exact=False, rtol=1e-9 (not the usual bit-exact check): OWNER DECISION #4
    (notes/ENGINE_SPEC.md "OWNER DECISIONS") switched sigma/ADV/beta to O(1) prefix-sum windows
    (src/lib/rolling.py), whose own bar is "equal the straightforward recomputation within 1e-12"
    -- not bit-identical. A prefix-sum window is `cum[pos] - cum[lo]`: mathematically independent
    of anything before `lo`, but in FLOATING POINT, changing a value far before `lo` can shift the
    rounding of every cumulative sum computed after it by a few ULPs, so the subtraction doesn't
    cancel perfectly bit-for-bit (observed here: ~1e-13 relative on cost_ret). That is numerical
    noise from the summation order, not a look-ahead leak -- a real leak would change the window's
    VALUE outright (the scrambled prices are multiplied by a random factor in [0.5, 1.7]), many
    orders of magnitude bigger than this tolerance."""
    tr = Trade("A", "2024-11", et("2024-12-10 17:00"), ("hold_days", 5), 1.0)
    base = run_trades([tr], BETA_LEGS, PriceStore(daily=daily, minute={}), CostModel())
    d0 = base.trades["d0"].iloc[0]
    sessions = trading_days(daily["date"].min(), d0)
    cutoff = sessions[-1 - 260]
    assert base.trades["hedge_ratio"].iloc[0] != 0.0
    ps2 = PriceStore(daily=scramble(daily, daily["date"] < cutoff, seed=5), minute={})
    res2 = run_trades([tr], BETA_LEGS, ps2, CostModel())
    pd.testing.assert_series_equal(_row(base, 0), _row(res2, 0), check_exact=False, rtol=1e-9, atol=1e-12)


def test_engine_intraday_entry_all_legs_minute_unchanged_by_pre_info_data(daily):
    """info_ts 11:00 ET intraday, every leg has 1m data: scramble every minute bar BEFORE info_ts,
    every daily row before d0 AND the daily OPEN of d0 (09:30, before the info) -> gross P&L identical."""
    d = pd.Timestamp("2024-07-16")
    info = et("2024-07-16 11:00")
    minute = {s: make_minute(daily, s, [d], seed=i) for i, s in enumerate(SYMS)}
    tr = Trade("A", "2024-06", info, ("hold_days", 3), 1.0)
    base = run_trades([tr], DOLLAR_LEGS, PriceStore(daily=daily, minute=minute), CostModel.zero())
    assert base.trades["fill_source"].iloc[0] == "1m"
    assert base.trades["entry_ts"].iloc[0] >= info

    minute2 = {s: scramble(m, (m["ts"] < info).to_numpy(), seed=20 + i) for i, (s, m) in enumerate(minute.items())}
    daily2 = scramble(daily, daily["date"] < d, seed=30)
    on_d0 = (daily2["date"] == d).to_numpy()
    daily2.loc[on_d0, "open"] = daily2.loc[on_d0, "open"].to_numpy() * 1.37
    res2 = run_trades([tr], DOLLAR_LEGS, PriceStore(daily=daily2, minute=minute2), CostModel.zero())
    pd.testing.assert_series_equal(_row(base, 0), _row(res2, 0), check_exact=True)


def test_engine_hedge_leg_without_minute_data_does_not_fill_before_info(daily):
    """FORMERLY a blocking look-ahead canary; now checks that OWNER DECISION #1 eliminates the bug
    structurally instead of needing per-leg date-marking logic to get it right. info_ts 14:00 ET;
    basket legs have 1m data (fill same-day, intraday), hedge legs have none (would otherwise fall
    back to that day's 09:30 open -- 4.5 hours BEFORE the information was public, or, per the
    no-look-ahead fallback rule, roll to the NEXT session's open instead). Either way the hedge
    legs' fill cannot match the basket legs' same-day intraday fill, so under the same-moment-fill
    rule the WHOLE trade is voided (skipped_reason='leg_fill_mismatch') -- there is no hedge P&L at
    all for a pre-info print to leak into, scrambling it or not changes nothing."""
    d = pd.Timestamp("2024-07-16")
    info = et("2024-07-16 14:00")
    minute = {s: make_minute(daily, s, [d], seed=i) for i, s in enumerate(["MGM", "WYNN"])}
    tr = Trade("A", "2024-06", info, ("hold_days", 3), 1.0)
    base = run_trades([tr], DOLLAR_LEGS, PriceStore(daily=daily, minute=minute), CostModel.zero())
    assert base.trades["skipped_reason"].iloc[0] == "leg_fill_mismatch"
    assert pd.isna(base.trades["hedge_ret"].iloc[0])

    daily2 = daily.copy()
    hit = ((daily2["date"] == d) & daily2["ticker"].isin(["RRR", "BYD"])).to_numpy()
    daily2.loc[hit, "open"] = daily2.loc[hit, "open"].to_numpy() * 0.8   # a 20% different pre-info print
    res2 = run_trades([tr], DOLLAR_LEGS, PriceStore(daily=daily2, minute=minute), CostModel.zero())
    assert res2.trades["skipped_reason"].iloc[0] == "leg_fill_mismatch"
    pd.testing.assert_frame_equal(base.trades, res2.trades, check_exact=True)
    assert len(base.daily) == 0 and len(res2.daily) == 0


# =============================================================================================
# 4. PriceStore.entry_price: fill_ts >= info_ts, always
# =============================================================================================
SWEEP_DAYS = pd.date_range("2024-11-26", "2024-12-03", freq="D")   # Thanksgiving, 13:00 early close, weekend


def _sweep_ts():
    out = []
    for day in SWEEP_DAYS:
        for minutes in range(0, 24 * 60, 7):
            out.append(et(str(day.date())) + pd.Timedelta(minutes=minutes))
    # a few exact boundaries, seconds-offsets, and a UTC-zoned input
    out += [et("2024-11-29 13:00"), et("2024-11-29 12:59:30"), et("2024-12-02 09:30"),
            et("2024-12-02 09:30:01"), et("2024-12-02 15:59:59"), et("2024-12-02 16:00"),
            pd.Timestamp("2024-12-02 20:45", tz="UTC")]
    return out


def _stores(daily):
    sess = trading_days(SWEEP_DAYS[0] - pd.Timedelta(days=3), SWEEP_DAYS[-1] + pd.Timedelta(days=7))
    full = {"MGM": make_minute(daily, "MGM", sess, seed=1)}
    sparse = {"MGM": make_minute(daily, "MGM", sess, seed=2, drop_frac=0.6, gap=("11:00", "12:15"))}
    return {"no_minute": PriceStore(daily=daily, minute={}),
            "full_minute": PriceStore(daily=daily, minute=full),
            "sparse_minute": PriceStore(daily=daily, minute=sparse)}, {"full_minute": full, "sparse_minute": sparse}


@pytest.mark.parametrize("store_name", ["full_minute", "sparse_minute", "no_minute"])
def test_entry_price_never_fills_before_info_ts(daily, store_name):
    stores, minutes = _stores(daily)
    ps = stores[store_name]
    dsub = daily.loc[daily["ticker"] == "MGM"].set_index("date")
    bad = []
    for ts in _sweep_ts():
        px, fill_ts, src = ps.entry_price("MGM", ts)
        if fill_ts < ts:
            bad.append((ts, fill_ts, src))
            continue
        # the price must be the price AT fill_ts (no earlier bar's price smuggled in)
        if src == "1m":
            m = minutes[store_name]["MGM"]
            row = m.loc[m["ts"] == fill_ts]
            assert len(row) == 1 and bool(row["rth"].iloc[0]), f"1m fill on a non-RTH/unknown bar {fill_ts}"
            assert px == float(row["open"].iloc[0])
        else:
            fd = pd.Timestamp(fill_ts.date())
            assert fill_ts == session_open_close(fd)[0]
            assert px == float(dsub.loc[fd, "open"])
    assert not bad, (f"{len(bad)} fills timestamped BEFORE info_ts ({store_name}); first few: "
                     + "; ".join(f"info={a} fill={b} src={c}" for a, b, c in bad[:4]))


def test_entry_price_premarket_info_uses_0930_minute_bar(daily):
    """Spec: 'If ts is outside RTH roll to next session 09:30' -- pre-market is outside RTH, so an
    08:00 ET info_ts with full minute data should fill on the 09:30 1m bar (source '1m')."""
    stores, minutes = _stores(daily)
    px, fill_ts, src = stores["full_minute"].entry_price("MGM", et("2024-12-02 08:00"))
    assert fill_ts == et("2024-12-02 09:30")
    assert src == "1m", f"pre-market info fell back to {src!r} instead of the 09:30 1m bar"


# =============================================================================================
# 5. metrics.vol_target
# =============================================================================================
def test_vol_target_scale_uses_only_returns_through_t_minus_1():
    idx = trading_days("2023-01-01", "2024-06-30")
    r = pd.Series(np.random.default_rng(11).normal(0, 0.01, len(idx)), index=idx)
    base = vol_target(r, target=0.10, lookback=60, cap=5.0)
    for T in (60, 61, 100, 250, len(r) - 1):
        r2 = r.copy()
        r2.iloc[T:] = r2.iloc[T:] * 25.0 + 0.3         # perturb r_T and everything after
        s2 = vol_target(r2, target=0.10, lookback=60, cap=5.0)
        pd.testing.assert_series_equal(base.iloc[: T + 1], s2.iloc[: T + 1], check_exact=True,
                                       obj=f"scale[:T] incl. scale_T after perturbing r[T:] (T={T})")
        exp = min(0.10 / (r.iloc[T - 60:T].std(ddof=1) * np.sqrt(252)), 5.0)
        assert base.iloc[T] == pytest.approx(exp, rel=1e-10)
    assert base.iloc[:60].isna().all()


# =============================================================================================
# 6. holdout guard
# =============================================================================================
class _ExplodingStore:
    """A PriceStore stand-in that fails the test if ANY data is touched."""
    def __getattr__(self, name):
        raise AssertionError(f"holdout guard let the engine touch prices ({name}) before raising")


@pytest.mark.parametrize("sample", ["holdout", "all"])
@pytest.mark.parametrize("env", [None, "0", "", "true", "yes"])
def test_holdout_and_all_locked_without_run_holdout(monkeypatch, sample, env):
    if env is not None:
        monkeypatch.setenv("RUN_HOLDOUT", env)
    tr = Trade("A", "2025-02", et("2025-02-20 17:00"), ("hold_days", 3), 1.0)
    with pytest.raises(PermissionError):
        run_trades([tr], DOLLAR_LEGS, _ExplodingStore(), CostModel(), sample=sample)
    with pytest.raises(PermissionError):
        run_trades([], DOLLAR_LEGS, _ExplodingStore(), CostModel(), sample=sample)


@pytest.mark.parametrize("sample", ["holdout", "all"])
def test_bt_crosscheck_respects_holdout_lock(daily, sample):
    tr = Trade("A", "2025-01", et("2025-02-20 17:00"), ("hold_days", 3), 1.0)
    with pytest.raises(PermissionError):
        bt_crosscheck.crosscheck_trades([tr], DOLLAR_LEGS, daily, sample=sample)


def _boundary_trades():
    return [
        Trade("A", "2024-11", et("2024-12-20 17:00"), ("hold_days", 2), 1.0),   # d0 12-23: plain dev
        Trade("A", "2024-11", et("2024-12-30 17:00"), ("hold_days", 3), 1.0),   # d0 12-31, exits Jan-2025: dev
        Trade("A", "2024-12", et("2024-12-31 17:00"), ("hold_days", 3), 1.0),   # info in 2024, d0 2025-01-02: HOLDOUT
        Trade("A", "2025-01", et("2025-02-20 17:00"), ("hold_days", 3), 1.0),   # holdout
    ]


def test_dev_sample_excludes_trades_entering_after_dev_end(daily):
    ps = PriceStore(daily=daily, minute={})
    res = run_trades(_boundary_trades(), DOLLAR_LEGS, ps, CostModel(), sample="dev")
    dev_end = pd.Timestamp(DEV_END)
    t = res.trades
    # ROUND 3 UPDATE (notes/ENGINE_SPEC.md OWNER DECISIONS item 6, which supersedes the old
    # "a dev trade may finish in Jan 2025" note this test used to assert): trade #2 (d0 2024-12-31,
    # exit in Jan 2025) STRADDLES DEV_END, so it is not a dev trade -- it may at most leave a
    # skipped "straddles_holdout" row (no P&L). Only trade #1 actually executes in a dev run.
    assert (t["d0"] <= dev_end).all()
    executed = t.loc[t["skipped_reason"] == ""]
    assert len(executed) == 1 and executed["d0"].iloc[0] == pd.Timestamp("2024-12-23")
    assert set(t.loc[t["skipped_reason"] != "", "skipped_reason"]) <= {"straddles_holdout"}
    # Daily P&L must equal the one clean dev trade run alone -- straddling/holdout trades add nothing.
    alone = run_trades(_boundary_trades()[:1], DOLLAR_LEGS, ps, CostModel(), sample="dev")
    pd.testing.assert_frame_equal(res.daily, alone.daily, check_exact=True)
    assert res.daily.index.max() <= dev_end

    # Scrambling every price after DEV_END cannot change a dev result.
    ps2 = PriceStore(daily=scramble(daily, daily["date"] > dev_end), minute={})
    res2 = run_trades(_boundary_trades(), DOLLAR_LEGS, ps2, CostModel(), sample="dev")
    pd.testing.assert_frame_equal(res.trades, res2.trades, check_exact=True)
    pd.testing.assert_frame_equal(res.daily, res2.daily, check_exact=True)


def test_holdout_unlocked_splits_by_entry_date(monkeypatch, daily):
    monkeypatch.setenv("RUN_HOLDOUT", "1")
    ps = PriceStore(daily=daily, minute={})
    hold = run_trades(_boundary_trades(), DOLLAR_LEGS, ps, CostModel(), sample="holdout")
    allr = run_trades(_boundary_trades(), DOLLAR_LEGS, ps, CostModel(), sample="all")
    # ROUND 3 UPDATE (OWNER DECISIONS item 6): the straddling trade (d0 2024-12-31, exit Jan 2025)
    # "belongs to the holdout", so the holdout sample now holds 3 trades, not 2.
    executed = hold.trades.loc[hold.trades["skipped_reason"] == ""]
    assert len(executed) == 3 and (executed["d1"] > pd.Timestamp(DEV_END)).all()
    assert len(allr.trades) == 4


def test_dev_trades_table_has_no_holdout_rows_even_when_skipped(daily):
    # FIXED: run_trades now applies the dev/holdout sample filter as soon as d0 is known, before
    # appending even a skipped row -- a holdout-period trade leaves no trace in a dev result.
    tr = Trade("A", "2025-01", et("2025-02-20 17:00"), ("close_on", pd.Timestamp("2025-02-01")), 1.0)
    res = run_trades([tr], DOLLAR_LEGS, PriceStore(daily=daily, minute={}), CostModel(), sample="dev")
    assert len(res.trades) == 0, res.trades[["d0", "d1", "skipped_reason"]].to_string()


# #############################################################################################
# ROUND 2 (adversarial tester, lens: look-ahead) -- extra canaries for gaps round 1 did not
# cover: unsorted/malformed monthly inputs, bounded look-back windows, intraday minute data beyond
# the fill bar, a portfolio-level "running P&L is causal" check, per-leg fill/mark spying, DST /
# timezone edge cases, and factors.as_of. A few tests in this section originally covered "a leg
# that fills on a different session than the anchor" -- OWNER DECISION #1 (notes/ENGINE_SPEC.md
# "OWNER DECISIONS") made that scenario impossible (such a trade is now skipped,
# skipped_reason="leg_fill_mismatch", never partially filled), so those tests now assert the skip
# instead of the old per-leg accounting.
# #############################################################################################

# ---------------------------------------------------------------------------- 1. signals (r2)
# OWNER DECISION #3 (notes/ENGINE_SPEC.md "OWNER DECISIONS"): months must be in order, checked by
# VALIDATING and raising ValueError -- never by silently re-sorting. This supersedes the old
# round-2 expectation ("expanding_z on a shuffled series re-sorted gives the right answer"): a
# shuffled/unsorted index is now a hard error, by design (fail loudly rather than risk computing
# a wrong, possibly look-ahead-leaking, answer on data nobody actually checked was in order).
def test_r2_expanding_z_unsorted_input_raises_value_error():
    """'hist = values strictly BEFORE t' is a statement about TIME, not row position -- so an
    out-of-order "YYYY-MM" index (e.g. built from a dict or a merge) is rejected outright instead
    of being silently re-sorted (owner decision #3)."""
    s = _monthly()
    excl = _covid_flag(s.index)
    shuffled = s.sample(frac=1.0, random_state=4)                  # same data, rows out of order
    with pytest.raises(ValueError, match="sorted|order"):
        expanding_z(shuffled, exclude=excl)


def test_r2_yoy_unsorted_input_raises_value_error():
    s = _monthly().abs() + 1.0
    with pytest.raises(ValueError, match="sorted|order"):
        yoy(s.sample(frac=1.0, random_state=1))


def test_r2_expanding_z_duplicate_month_raises_value_error():
    s = _monthly(n=20)
    dup = pd.concat([s, s.iloc[[5]]])          # "2015-06" appears twice
    with pytest.raises(ValueError, match="duplicate"):
        expanding_z(dup)


def test_r2_expanding_z_unparseable_month_raises_value_error():
    s = _monthly(n=20)
    bad = s.copy()
    bad.index = list(bad.index[:-1]) + ["2016-13"]       # not a real month
    with pytest.raises(ValueError, match="YYYY-MM"):
        expanding_z(bad)
    bad2 = s.copy()
    bad2.index = pd.to_datetime(list(bad2.index), format="%Y-%m")   # Timestamps, not "YYYY-MM" strings
    with pytest.raises(ValueError, match="YYYY-MM"):
        expanding_z(bad2)
    bad3 = s.copy()
    bad3.index = list(bad3.index[:-1]) + ["2016-1"]      # not zero-padded
    with pytest.raises(ValueError, match="YYYY-MM"):
        yoy(bad3)


@pytest.mark.parametrize("past_only", [True, False])
def test_r2_expanding_z_covid_values_never_reach_noncovid_rows(past_only):
    """Round 1 checked this for the default past_only=True only."""
    s = _monthly()
    excl = _covid_flag(s.index)
    base = expanding_z(s, exclude=excl, past_only=past_only)
    s2 = s.copy()
    s2.loc[excl == 1] = -7e5
    z2 = expanding_z(s2, exclude=excl, past_only=past_only)
    non = excl == 0
    pd.testing.assert_series_equal(base[non], z2[non], check_exact=True)


def test_r2_expanding_z_bool_exclude_and_partial_index():
    """exclude given as bool, or only covering some months (others count as 'not excluded')."""
    s = _monthly()
    excl_bool = _covid_flag(s.index).astype(bool)
    pd.testing.assert_series_equal(expanding_z(s, exclude=excl_bool),
                                   expanding_z(s, exclude=_covid_flag(s.index)), check_exact=True)
    partial = _covid_flag(s.index).loc["2019-01":"2023-12"]       # flags only cover 2019..2023
    pd.testing.assert_series_equal(expanding_z(s, exclude=partial),
                                   expanding_z(s, exclude=_covid_flag(s.index)), check_exact=True)


# ---------------------------------------------------------------------------- 2. PriceStore (r2)
@pytest.mark.parametrize("d", ["2024-03-02", "2024-07-04", "2024-12-25"])   # Sat, holiday, holiday
def test_r2_sigma_adv_beta_on_non_session_d_equal_next_session_and_ignore_d_onward(daily, d):
    d = pd.Timestamp(d)
    nxt = pd.Timestamp(trading_days(d, d + pd.Timedelta(days=10))[0])
    ps = PriceStore(daily=daily, minute={})
    for s in SYMS:
        assert ps.sigma_adv(s, d) == ps.sigma_adv(s, nxt)
    assert ps.beta("MGM", "SPY", d) == ps.beta("MGM", "SPY", nxt)
    ps2 = PriceStore(daily=scramble(daily, daily["date"] >= d, seed=3), minute={})
    for s in SYMS:
        assert ps2.sigma_adv(s, d) == ps.sigma_adv(s, d)
    assert ps2.beta("WYNN", "SPY", d) == ps.beta("WYNN", "SPY", d)


def test_r2_sigma_adv_beta_windows_are_bounded_and_row_order_irrelevant(daily):
    """sigma (60 returns -> needs 61 prices) / ADV (60 sessions) / beta (252 returns -> 253 prices):
    scrambling everything older than that must not move the estimate. Feeding the same daily
    frame with its rows shuffled must not change anything either.

    The two `cut_*`-scrambled comparisons use pytest.approx(rel=1e-9) rather than bit-exact `==`:
    OWNER DECISION #4 (notes/ENGINE_SPEC.md) moved sigma/ADV/beta to O(1) prefix-sum windows
    (src/lib/rolling.py), whose own bar is "within 1e-12" of a straightforward recomputation, not
    bit-identical. A window is `cum[pos] - cum[lo]`: changing a value strictly before `lo` shifts
    the floating-point ROUNDING of every cumulative sum from that point on by a few ULPs (even
    though the window is mathematically independent of it), so the subtraction doesn't cancel
    perfectly bit-for-bit -- that's summation-order noise, not a look-ahead leak (an actual leak
    would move the value by the scramble's ~50-70% random factor, not ~1e-13 relative). The
    row-SHUFFLED comparisons stay bit-exact `==`: PriceStore sorts by date before building the
    prefix arrays, so a shuffled-then-resorted frame is bit-identical input, not just approximately
    so -- there's nothing for a shuffle to perturb."""
    d = pd.Timestamp("2025-02-03")
    ps = PriceStore(daily=daily, minute={})
    sess = trading_days(daily["date"].min(), d - pd.Timedelta(days=1))
    cut_sigma = sess[-61]          # oldest price the 60-return window may touch
    cut_beta = sess[-253]
    ps_s = PriceStore(daily=scramble(daily, daily["date"] < cut_sigma, seed=8), minute={})
    ps_b = PriceStore(daily=scramble(daily, daily["date"] < cut_beta, seed=9), minute={})
    ps_shuf = PriceStore(daily=daily.sample(frac=1.0, random_state=1), minute={})
    for s in SYMS:
        assert ps_s.sigma_adv(s, d) == pytest.approx(ps.sigma_adv(s, d), rel=1e-9), \
            f"sigma/ADV({s}) not bounded to 60 sessions"
        assert ps_shuf.sigma_adv(s, d) == ps.sigma_adv(s, d)
    for s in ["MGM", "WYNN", "RRR", "BYD"]:
        assert ps_b.beta(s, "SPY", d) == pytest.approx(ps.beta(s, "SPY", d), rel=1e-9), \
            f"beta({s}) not bounded to 252 sessions"
        assert ps_shuf.beta(s, "SPY", d) == ps.beta(s, "SPY", d)
    # ...and the window is not SHORTER than claimed: touching the oldest in-window price moves sigma
    ps_edge = PriceStore(daily=scramble(daily, daily["date"] == cut_sigma, seed=10), minute={})
    assert ps_edge.sigma_adv("MGM", d)[0] != ps.sigma_adv("MGM", d)[0]


# ---------------------------------------------------------------------------- 3. engine (r2)
def _random_info_ts(n=30, seed=21):
    """Info timestamps spread over Feb-Nov 2024: after-close, pre-market, intraday, weekends,
    holidays, the 13:00 early close and DST-change days."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2024-02-01", "2024-11-30", freq="D")
    out = [et("2024-03-10 03:00"), et("2024-03-11 09:31"), et("2024-11-03 23:30"),
           et("2024-11-04 15:45"), et("2024-07-03 12:59"), et("2024-07-03 13:00"),
           et("2024-07-04 10:00"), et("2024-11-29 12:30")]
    for _ in range(n - len(out)):
        day = days[rng.integers(len(days))]
        out.append(et(str(day.date())) + pd.Timedelta(minutes=int(rng.integers(0, 24 * 60))))
    return out


def _minute_for(daily, info_list, syms, drop_frac=0.0):
    """Minute bars for each sym on every session within a few days of each info time. drop_frac=0.0
    by default (every symbol has the SAME minute coverage) so that, under OWNER DECISION #1
    (same-moment fills or skip), legs normally agree and most trades actually execute -- a test
    that wants to exercise genuine per-symbol data gaps passes a nonzero drop_frac explicitly."""
    sess = set()
    for ts in info_list:
        d = pd.Timestamp(ts.date())
        sess.update(trading_days(d - pd.Timedelta(days=1), d + pd.Timedelta(days=5)))
    sess = sorted(sess)
    return {s: make_minute(daily, s, sess, seed=40 + i, drop_frac=drop_frac) for i, s in enumerate(syms)}


def _portfolio(info_list, seed=5):
    rng = np.random.default_rng(seed)
    out = []
    for i, ts in enumerate(info_list):
        if i % 3:
            rule = ("hold_days", int(rng.integers(1, 8)))
        else:
            rule = ("close_on", pd.Timestamp(ts.date()) + pd.Timedelta(days=int(rng.integers(3, 20))))
        w = float(rng.choice([-2, -1, -0.5, 0.5, 1, 2]))
        out.append(Trade("A", f"{ts.year}-{ts.month:02d}", ts, rule, w))
    return out


@pytest.fixture(scope="module")
def r2_world(daily):
    info = _random_info_ts()
    # OWNER DECISION #1 (same-moment fills or skip): give every traded symbol minute data over the
    # same sessions, so legs normally CAN agree on a fill moment and most of this portfolio's
    # trades actually go through (a handful still land on "leg_fill_mismatch" from the small
    # drop_frac, which is fine -- the causality/look-ahead invariants below must hold whether a
    # trade executes or is skipped).
    minute = _minute_for(daily, info, SYMS)
    return info, minute


@pytest.mark.parametrize("legs", [DOLLAR_LEGS, BETA_LEGS], ids=["dollar", "beta"])
def test_r2_portfolio_running_pnl_is_causal(daily, r2_world, legs):
    """For any cut date D: every row of the daily table on or before D must be bit-identical
    when ALL prices after D (daily rows and minute bars) are scrambled. The strongest statement
    of 'no look-ahead' for a whole overlapping portfolio, with costs and beta hedging."""
    info, minute = r2_world
    trades = _portfolio(info)
    base = run_trades(trades, legs, PriceStore(daily=daily, minute=minute), CostModel())
    ok = base.trades["skipped_reason"] == ""
    assert ok.sum() >= 20
    cuts = pd.to_datetime(["2024-03-12", "2024-05-20", "2024-07-03", "2024-08-30", "2024-11-04", "2024-11-29"])
    for k, D in enumerate(cuts):
        daily2 = scramble(daily, daily["date"] > D, seed=100 + k)
        cut_ts = et(str(D.date())) + pd.Timedelta(days=1)
        minute2 = {s: scramble(m, (m["ts"] >= cut_ts).to_numpy(), seed=200 + k) for s, m in minute.items()}
        res2 = run_trades(trades, legs, PriceStore(daily=daily2, minute=minute2), CostModel())
        pd.testing.assert_frame_equal(base.daily.loc[:D], res2.daily.loc[:D], check_exact=True,
                                      obj=f"daily table through D={D.date()} after scrambling > D")
        done = ok & (base.trades["d1"] <= D)
        pd.testing.assert_frame_equal(base.trades.loc[done], res2.trades.loc[done], check_exact=True,
                                      obj=f"trades exited by D={D.date()}")


def test_r2_engine_uses_only_the_fill_bar_of_minute_data(daily, r2_world):
    """P&L marks on daily closes; the ONLY minute bar that may matter is each leg's fill bar.
    Scramble every other minute bar (before AND after the fill, any day) -> identical result."""
    info, minute = r2_world
    trades = _portfolio(info)
    ps = PriceStore(daily=daily, minute=minute)
    base = run_trades(trades, DOLLAR_LEGS, ps, CostModel())
    fill_ts = {s: set() for s in minute}
    for tr in trades:
        for s in minute:
            fill_ts[s].add(ps.entry_price(s, tr.info_ts)[1])
    minute2 = {s: scramble(m, (~m["ts"].isin(fill_ts[s])).to_numpy(), seed=7) for s, m in minute.items()}
    res2 = run_trades(trades, DOLLAR_LEGS, PriceStore(daily=daily, minute=minute2), CostModel())
    pd.testing.assert_frame_equal(base.trades, res2.trades, check_exact=True)
    pd.testing.assert_frame_equal(base.daily, res2.daily, check_exact=True)


def test_r2_every_leg_fills_at_or_after_info_and_is_marked_only_from_its_own_fill_day(daily, r2_world, monkeypatch):
    """Spy on every PriceStore.entry_price call and every per-leg mark-to-market call the engine
    makes: each leg's fill_ts >= info_ts, and the first session that leg is marked on is exactly
    its own fill session. Under OWNER DECISION #1 this is now true trivially for every EXECUTED
    trade (every leg shares the identical d0 by construction -- a mismatched trade is skipped
    before any mark is ever recorded), but it's still worth spying on directly as a regression
    guard against a future change accidentally reintroducing per-leg date drift."""
    info, minute = r2_world
    trades = _portfolio(info)
    ps = PriceStore(daily=daily, minute=minute)
    fills = []                       # (sym, info_ts, price, fill_ts)
    marks = []                       # (sym, fill_px, session_days)
    real_entry = ps.entry_price
    real_mark = engine_mod._leg_daily_pnl

    def spy_entry(sym, ts):
        out = real_entry(sym, ts)
        fills.append((sym, ts, out[0], out[1]))
        return out

    def spy_mark(prices, sym, fill_px, notional, session_days):
        marks.append((sym, fill_px, list(session_days)))
        return real_mark(prices, sym, fill_px, notional, session_days)

    monkeypatch.setattr(ps, "entry_price", spy_entry)
    monkeypatch.setattr(engine_mod, "_leg_daily_pnl", spy_mark)
    res = run_trades(trades, BETA_LEGS, ps, CostModel())
    assert fills and marks
    for sym, ts, px, fts in fills:
        assert fts >= ts, f"{sym}: fill {fts} before info {ts}"
    for sym, fill_px, days in marks:
        fts = next(f for (s, _, p, f) in fills if s == sym and p == fill_px)
        fill_day = pd.Timestamp(fts.date())
        if days:
            assert days[0] == fill_day, f"{sym} marked from {days[0].date()} but filled {fill_day.date()}"
    has = res.trades["entry_ts"].notna()
    assert (res.trades.loc[has, "entry_ts"] >= res.trades.loc[has, "info_ts"]).all()


def test_r2_anchor_without_minute_data_and_other_legs_with_minute_data_is_a_mismatch(daily):
    """FORMERLY: anchor (MGM) has no 1m data and an intraday info time -> MGM rolls to the NEXT
    session's open, while WYNN/RRR/BYD have 1m data and fill right after the info, one session
    EARLIER -- round-2 checked that gross P&L still ignored pre-info prints despite the mismatched
    fill days. OWNER DECISION #1 makes that whole scenario impossible instead: legs that would fill
    on different sessions/sources no longer partially fill at all -- the trade is void
    ('leg_fill_mismatch'), so there is no gross P&L for a pre-info print to leak into."""
    d = pd.Timestamp("2024-07-16")
    info = et("2024-07-16 11:00")
    minute = {s: make_minute(daily, s, trading_days(d, d + pd.Timedelta(days=3)), seed=i)
              for i, s in enumerate(["WYNN", "RRR", "BYD"])}
    tr = Trade("A", "2024-06", info, ("hold_days", 3), 1.0)
    base = run_trades([tr], DOLLAR_LEGS, PriceStore(daily=daily, minute=minute), CostModel.zero())
    assert base.trades["skipped_reason"].iloc[0] == "leg_fill_mismatch"
    assert pd.isna(base.trades["gross_ret"].iloc[0])
    assert len(base.daily) == 0

    minute2 = {s: scramble(m, (m["ts"] < info).to_numpy(), seed=50 + i) for i, (s, m) in enumerate(minute.items())}
    daily2 = scramble(daily, daily["date"] < d, seed=51)
    on_d = (daily2["date"] == d).to_numpy()
    daily2.loc[on_d, "open"] = daily2.loc[on_d, "open"].to_numpy() * 1.25     # 09:30 print, pre-info
    res2 = run_trades([tr], DOLLAR_LEGS, PriceStore(daily=daily2, minute=minute2), CostModel.zero())
    pd.testing.assert_series_equal(_row(base, 0), _row(res2, 0), check_exact=True)
    pd.testing.assert_frame_equal(base.daily, res2.daily, check_exact=True)


def test_r2_no_pnl_booked_before_entry_session(daily, r2_world):
    """No daily row before a trade's own entry session can carry that trade's P&L/cost/exposure,
    and the entry session is never before the info date."""
    info, minute = r2_world
    for tr in _portfolio(info)[:12]:
        res = run_trades([tr], BETA_LEGS, PriceStore(daily=daily, minute=minute), CostModel())
        if res.trades["skipped_reason"].iloc[0] != "":
            continue
        d0 = res.trades["d0"].iloc[0]
        assert res.daily.index.min() == d0
        assert d0 >= pd.Timestamp(tr.info_ts.tz_convert(TZ).date())


# ---------------------------------------------------------------------------- 4. entry_price (r2)
def test_r2_entry_price_timezone_and_dst_edges(daily):
    """Same instants expressed as ET, UTC, US/Pacific and tz-naive (= ET wall clock) must give the
    same fill (same price, same instant), always >= the info instant; minute data stored in UTC too.
    (tz-NAIVE minute data is not covered: PriceStore._minute_rth crashes on it under pandas 3 --
    reported as a non-blocking note; the real parquet files are tz-aware ET.)"""
    sess = trading_days("2024-03-07", "2024-03-14").append(trading_days("2024-10-31", "2024-11-07"))
    m_et = make_minute(daily, "MGM", sess, seed=3, drop_frac=0.3)
    m_utc = m_et.assign(ts=m_et["ts"].dt.tz_convert("UTC"))
    stores = [PriceStore(daily=daily, minute={"MGM": m}) for m in (m_et, m_utc)]
    stamps = [et("2024-03-08 16:30"), et("2024-03-10 03:30"), et("2024-03-11 09:29"),
              et("2024-03-11 09:30"), et("2024-03-11 13:17:45"), et("2024-11-01 20:00"),
              et("2024-11-03 00:30"), et("2024-11-04 08:00"), et("2024-11-04 15:59:59"),
              et("2024-11-05 10:00:00.5")]
    for ts in stamps:
        variants = [ts, ts.tz_convert("UTC"), ts.tz_convert("US/Pacific"), ts.tz_localize(None)]
        results = [ps.entry_price("MGM", v) for ps in stores for v in variants]
        for px, fts, src in results:
            assert fts >= ts, f"info {ts}: fill {fts} ({src}) is before the info"
            o, c = session_open_close(pd.Timestamp(fts.tz_convert(TZ).date()))
            assert o <= fts < c, f"fill {fts} outside its session's RTH"
        first = results[0]
        for r in results[1:]:
            assert r[0] == first[0] and r[1] == first[1] and r[2] == first[2],                 f"tz representation changed the fill for {ts}: {first} vs {r}"


def test_r2_entry_price_fill_never_after_calendar_close_even_if_rth_flag_is_wrong(daily):
    """ROUND 3: was xfail(non-blocking); OWNER DECISION #2 (hard-coded EARLY_CLOSES, "no fill on any
    bar with open time >= that session's close ... regardless of the parquet rth column") makes it a
    hard requirement, so the xfail marker was removed.
    REAL-DATA SHAPE: data/raw/databento/ohlcv-1m/*.parquet flags rth=True on bars AFTER a 13:00
    early close (e.g. MGM 2024-11-29 rth bars run to 15:26). A gap right before 13:00 then makes the
    'first RTH bar >= ts' search land on a post-close bar. RTH = the session per the NYSE calendar,
    so the fill should not be stamped after that session's close. (fill_ts >= info_ts still holds,
    so this is a fill-realism issue, not a look-ahead one.)"""
    d = pd.Timestamp("2024-11-29")
    m = make_minute(daily, "MGM", [d, pd.Timestamp("2024-12-02")], seed=6, gap=("12:40", "13:00"))
    o, c = session_open_close(d)
    extra_ts = pd.date_range(c, c + pd.Timedelta(minutes=59), freq="1min")       # mislabeled 'RTH'
    m = m.loc[~m["ts"].isin(extra_ts)]
    extra = pd.DataFrame({"ts": extra_ts, "open": 999.0, "high": 999.0, "low": 999.0, "close": 999.0,
                          "volume": 1.0, "rth": True})
    m = pd.concat([m, extra], ignore_index=True)
    px, fts, src = PriceStore(daily=daily, minute={"MGM": m}).entry_price("MGM", et("2024-11-29 12:45"))
    assert fts >= et("2024-11-29 12:45")
    assert fts < c or pd.Timestamp(fts.date()) > d, f"filled at {fts} ({src}, px={px}) after the 13:00 close"


# ---------------------------------------------------------------------------- 5. vol_target (r2)
def test_r2_vol_target_never_uses_r_t_even_with_nan_and_inf_at_t():
    idx = trading_days("2023-01-01", "2023-12-31")
    r = pd.Series(np.random.default_rng(12).normal(0, 0.01, len(idx)), index=idx)
    base = vol_target(r, lookback=20)
    for bad in (np.nan, np.inf, 1e6):
        r2 = r.copy()
        r2.iloc[150] = bad
        s2 = vol_target(r2, lookback=20)
        pd.testing.assert_series_equal(base.iloc[:151], s2.iloc[:151], check_exact=True)


# ---------------------------------------------------------------------------- 6. holdout (r2)
# FIXED (round 3, OWNER DECISIONS item 6): run_trades now short-circuits a 'dev' trade whose
# info_ts date is already past DEV_END before touching PriceStore at all (entry_price's own
# no-look-ahead invariant guarantees the real fill can only be later still), so a dev run no
# longer needs -- or crashes on missing -- any holdout-period price data.
def test_r2_dev_run_ignores_holdout_trades_whose_prices_do_not_exist(daily):
    """A dev run should not need holdout-period data at all for trades whose info is already past
    DEV_END (their entry date can only be later still). Before the round-3 fix the engine asked
    PriceStore for their fill BEFORE discarding them, so a holdout trade beyond the data end crashed
    the dev run. (Still open, non-blocking: info_ts <= DEV_END whose fill ROLLS into 2025 -- see
    test_r4_dev_run_with_prices_truncated_at_dev_end_does_not_crash below.)"""
    dev_tr = Trade("A", "2024-05", et("2024-06-20 17:00"), ("hold_days", 3), 1.0)
    hold_tr = Trade("A", "2025-08", et("2025-09-19 17:00"), ("hold_days", 3), 1.0)   # data ends 2025-03-31
    ps = PriceStore(daily=daily, minute={})
    alone = run_trades([dev_tr], DOLLAR_LEGS, ps, CostModel(), sample="dev")
    res = run_trades([dev_tr, hold_tr], DOLLAR_LEGS, ps, CostModel(), sample="dev")
    pd.testing.assert_frame_equal(res.trades, alone.trades, check_exact=True)
    pd.testing.assert_frame_equal(res.daily, alone.daily, check_exact=True)


def test_r2_dev_result_identical_whatever_the_holdout_prices_are(daily):
    """Scramble EVERY price after the last dev trade's exit, run a mixed dev+holdout trade list in
    dev mode with beta hedge + costs: the dev result must be bit-identical."""
    trades = _boundary_trades() + [Trade("B", "2025-01", et("2025-02-03 10:15"), ("hold_days", 5), -1.0)]
    ps = PriceStore(daily=daily, minute={})
    res = run_trades(trades, BETA_LEGS, ps, CostModel(), sample="dev")
    last = res.trades["d1"].max()
    ps2 = PriceStore(daily=scramble(daily, daily["date"] > last, seed=77), minute={})
    res2 = run_trades(trades, BETA_LEGS, ps2, CostModel(), sample="dev")
    pd.testing.assert_frame_equal(res.trades, res2.trades, check_exact=True)
    pd.testing.assert_frame_equal(res.daily, res2.daily, check_exact=True)
    assert (res.trades["d0"] <= pd.Timestamp(DEV_END)).all()


def test_r2_bad_sample_value_rejected():
    with pytest.raises(ValueError):
        run_trades([], DOLLAR_LEGS, _ExplodingStore(), CostModel(), sample="Dev")


# ---------------------------------------------------------------------------- 7. factors.as_of (r2)
def test_r2_factors_as_of_never_returns_unpublished_values(tmp_path, monkeypatch):
    """Synthetic factors_monthly.csv (no real file read): as_of(dec) returns, per factor, exactly the
    latest value whose __public date <= dec, and nothing published later."""
    from src.lib import factors
    months = pd.period_range("2023-01", periods=24, freq="M").to_timestamp()
    fast_pub = months + pd.offsets.MonthEnd(0)
    slow_pub = fast_pub + pd.Timedelta(days=55)
    df = pd.DataFrame({"month": months.strftime("%Y-%m-%d"),
                       "fast": np.arange(24.0), "fast__public": fast_pub.strftime("%Y-%m-%d"),
                       "slow": 100 + np.arange(24.0), "slow__public": slow_pub.strftime("%Y-%m-%d")})
    p = tmp_path / "factors_monthly.csv"
    df.to_csv(p, index=False)
    monkeypatch.setattr(factors, "_FACTORS_CSV", p)
    monkeypatch.setattr(factors, "_cache", None)
    for dec in pd.date_range("2023-01-15", "2024-12-31", freq="9D"):
        got = factors.as_of(dec)
        for f, pub in (("fast", fast_pub), ("slow", slow_pub)):
            known = df.loc[pub <= dec, f]
            if len(known):
                assert got[f] == known.iloc[-1]
            else:
                assert f not in got.index


def test_r2_mixed_minute_availability_basket_leg_is_a_fill_mismatch(daily):
    """FORMERLY a blocking canary about the beta-hedge window using a post-fill price (rules 1+4
    resolve this structurally -- see notes/ENGINE_SPEC.md OWNER DECISIONS item (d)): anchor MGM has
    no 1m data (would roll to the NEXT session's open, d0=07-17), while WYNN (the other basket
    name) and the SPY hedge have 1m data and would fill at ~11:01 on 07-16, one session EARLIER.
    Under owner decision #1 that basket-internal disagreement alone voids the trade before hedge
    sizing is even reached -- there is no hedge_ratio computed at all, let alone one that could be
    sized off a post-fill price."""
    d = pd.Timestamp("2024-07-16")
    info = et("2024-07-16 11:00")
    minute = {s: make_minute(daily, s, trading_days(d, d + pd.Timedelta(days=3)), seed=i)
              for i, s in enumerate(["WYNN", "SPY"])}
    tr = Trade("A", "2024-06", info, ("hold_days", 3), 1.0)
    base = run_trades([tr], BETA_LEGS, PriceStore(daily=daily, minute=minute), CostModel.zero())
    assert base.trades["skipped_reason"].iloc[0] == "leg_fill_mismatch"
    assert pd.isna(base.trades["hedge_ratio"].iloc[0])

    daily2 = daily.copy()
    on_d = (daily2["date"] == d).to_numpy()
    for col in ("close", "adj_close", "dollar_volume"):
        daily2.loc[on_d, col] = daily2.loc[on_d, col].to_numpy() * 1.3
    res2 = run_trades([tr], BETA_LEGS, PriceStore(daily=daily2, minute=minute), CostModel.zero())
    pd.testing.assert_frame_equal(base.trades, res2.trades, check_exact=True)


# #############################################################################################
# ROUND 3 (adversarial tester, lens: look-ahead) -- canaries for the five OWNER DECISIONS
# (notes/ENGINE_SPEC.md, final section, binding) plus item 6 (development-sample boundary).
# #############################################################################################
def _all_leg_minute(daily, sessions, late=None):
    """1-minute bars for every symbol over `sessions`. `late` = {sym: (gap_start, gap_end)} removes
    a block of that symbol's RTH bars, e.g. ("09:30", "09:33") -> its first bar of the day is 09:33
    (the REAL-DATA shape: Nasdaq-venue-only BYD/RRR bars often start a few minutes after 09:30)."""
    late = late or {}
    return {s: make_minute(daily, s, sessions, seed=60 + i, gap=late.get(s)) for i, s in enumerate(SYMS)}


# ---------------------------------------------------------------- decision 1: same-moment fills
@pytest.mark.parametrize("info_str,late", [
    ("2024-07-15 17:00", ("09:30", "09:33")),     # after-close info -> 09:30 target; BYD first bar 09:33
    ("2024-07-16 10:00", ("10:00", "10:01")),     # intraday 10:00 target; BYD first bar 10:01
], ids=["0930_target_byd_0933", "1000_target_byd_1001"])
def test_r3_leg_with_a_few_minutes_late_first_bar_still_trades(daily, info_str, late):
    """OWNER DECISION #1 (spec text): the WHOLE trade is skipped only "If any leg cannot fill
    intraday (no qualifying 1m bar <= 30 min after the target time, before that session's close)".
    Here EVERY leg CAN fill intraday on the same session (BYD's first Nasdaq bar is 1-3 minutes
    after the others, well inside the 30-minute tolerance), so the trade must go through.

    FIXED (round-3 fix pass; was BLOCKING): engine.run_trades used to require the exact same fill_ts
    for every leg, so this trade was voided as "leg_fill_mismatch"; it now compares (fill session,
    source), per ENGINE_SPEC OWNER DECISIONS item 1 ROUND-3 CORRECTION + item 7. On REAL data that is the common case, not an edge case:
    for the primary dollar hedge (MGM+WYNN vs RRR+BYD) 42.7% of 09:30 targets (2018-05..2024-12,
    every 3rd session) and 28.7% of 10:00 targets mismatch, all with source '1m' on both sides
    (typically BYD at 09:33); running the real Sleeve A trade list (sleeves.build_all_sleeves) in
    dev voids 34 of its 51 post-2018-05 trades (B_live 21/51, C20 12/25). The void decision also
    depends on bars printed AFTER the target time (up to 30 min later), i.e. trades are selected out
    on post-information opening liquidity -- a sample-selection leak, not just a lower trade count."""
    info = et(info_str)
    d = pd.Timestamp("2024-07-16")
    sess = trading_days(d, d + pd.Timedelta(days=7))
    minute = _all_leg_minute(daily, sess, late={"BYD": late})
    tr = Trade("A", "2024-06", info, ("hold_days", 3), 1.0)
    res = run_trades([tr], DOLLAR_LEGS, PriceStore(daily=daily, minute=minute), CostModel.zero())
    row = res.trades.iloc[0]
    assert row["skipped_reason"] == "", (
        f"trade voided ({row['skipped_reason']}) although every leg has a 1m bar within 30 min of the "
        f"target on the same session")
    assert row["d0"] == d and row["fill_source"] == "1m"
    assert row["entry_ts"] >= info


def test_r3_mismatch_skip_is_recorded_and_books_nothing(daily):
    """A genuine mismatch (hedge legs have NO minute data at all, intraday info -> they would roll
    to the next session's open) -> one row, skipped_reason='leg_fill_mismatch', no P&L/cost/exposure,
    and no fill timestamp earlier than info_ts anywhere in the row."""
    d = pd.Timestamp("2024-07-16")
    info = et("2024-07-16 11:00")
    sess = trading_days(d, d + pd.Timedelta(days=7))
    minute = {s: make_minute(daily, s, sess, seed=i) for i, s in enumerate(["MGM", "WYNN"])}
    tr = Trade("A", "2024-06", info, ("hold_days", 3), 1.0)
    res = run_trades([tr], DOLLAR_LEGS, PriceStore(daily=daily, minute=minute), CostModel())
    row = res.trades.iloc[0]
    assert row["skipped_reason"] == "leg_fill_mismatch"
    for c in ("gross_ret", "cost_ret", "net_ret", "basket_ret", "hedge_ret", "hedge_ratio"):
        assert pd.isna(row[c]), c
    assert len(res.daily) == 0
    assert pd.isna(row["entry_ts"]) or row["entry_ts"] >= info


def test_r3_executed_trade_every_leg_fills_at_or_after_info_on_one_session(daily, r2_world, monkeypatch):
    """Spy on every entry_price call: for every EXECUTED trade all legs' fills are >= info_ts and on
    the trade's single d0 (owner decision #1: d0 identical for all legs)."""
    info, minute = r2_world
    trades = _portfolio(info)
    ps = PriceStore(daily=daily, minute=minute)
    calls = {}
    real = ps.entry_price

    def spy(sym, ts):
        out = real(sym, ts)
        calls.setdefault(ts, []).append((sym, out))
        return out
    monkeypatch.setattr(ps, "entry_price", spy)
    res = run_trades(trades, DOLLAR_LEGS, ps, CostModel())
    executed = res.trades.loc[res.trades["skipped_reason"] == ""]
    assert len(executed) > 0
    for _, row in executed.iterrows():
        for sym, (px, fts, src) in calls[row["info_ts"]]:
            assert fts >= row["info_ts"], f"{sym} filled {fts} before info {row['info_ts']}"
            assert pd.Timestamp(fts.date()) == row["d0"], f"{sym} filled on {fts.date()} != d0 {row['d0'].date()}"


# ---------------------------------------------- decision 2: hard-coded early closes, rth flag ignored
@pytest.mark.parametrize("day", ["2024-07-03", "2024-11-29", "2024-12-24"])
def test_r3_no_fill_at_or_after_early_close_with_mislabeled_rth_bars(daily, day):
    """Every 2024 early-close day: minute data flags bars 13:00-15:59 as rth=True (clock-based flag,
    the real step0g shape). For info times sweeping 12:00..16:30, a fill must never be on a
    post-13:00 bar of that day, and never before info_ts."""
    d = pd.Timestamp(day)
    o, c = session_open_close(d)
    assert c.hour == 13, f"{day} should be a 13:00 early close"
    nxt = trading_days(d + pd.Timedelta(days=1), d + pd.Timedelta(days=7))[0]
    m = make_minute(daily, "MGM", [d, nxt], seed=8, drop_frac=0.5)
    bogus_ts = pd.date_range(c, et(f"{day} 15:59"), freq="1min")
    m = m.loc[~m["ts"].isin(bogus_ts)]
    bogus = pd.DataFrame({"ts": bogus_ts, "open": 999.0, "high": 999.0, "low": 999.0, "close": 999.0,
                          "volume": 1.0, "rth": True})
    ps = PriceStore(daily=daily, minute={"MGM": pd.concat([m, bogus], ignore_index=True)})
    for minutes in range(0, 4 * 60 + 31, 3):
        ts = et(f"{day} 12:00") + pd.Timedelta(minutes=minutes)
        px, fts, src = ps.entry_price("MGM", ts)
        assert fts >= ts
        assert px != 999.0, f"info {ts}: filled on a post-13:00 'rth' bar at {fts}"
        if pd.Timestamp(fts.date()) == d:
            assert fts < c, f"info {ts}: fill {fts} at/after the {c.time()} early close"


# ------------------------------------------------------- decision 3: months in order (z / yoy)
def test_r3_expanding_z_valid_sorted_input_still_past_only_after_validation():
    """Validation must not change the past-only property: perturb x_T (and all later) -> z_t for
    t < T bit-identical; and z_T equals the hand formula on rows strictly before T."""
    s = _monthly()
    excl = _covid_flag(s.index)
    base = expanding_z(s, exclude=excl)
    for T in (12, 40, 90, 119):
        s2 = s.copy()
        s2.iloc[T:] = 50.0
        z2 = expanding_z(s2, exclude=excl)
        pd.testing.assert_series_equal(base.iloc[:T], z2.iloc[:T], check_exact=True)
        hist = s.iloc[:T][(excl.iloc[:T] == 0).to_numpy()]
        if len(hist) >= 12:
            assert base.iloc[T] == pytest.approx((s.iloc[T] - hist.mean()) / hist.std(ddof=1), rel=1e-9)


# FIXED (round 3, OWNER DECISION #3): yoy() now validates the index has no missing month
# (require_consecutive=True in _validate_monthly_index), so a gap raises ValueError instead of
# shift(12) silently comparing against the wrong month.
def test_r3_yoy_gapped_month_index_is_rejected():
    s = _monthly().abs() + 1.0
    gapped = s.drop("2016-05")
    with pytest.raises(ValueError):
        yoy(gapped)


# ------------------------------------------------ decision 4: windows strictly before d0's fill
@pytest.mark.parametrize("legs", [BETA_LEGS, LegSpec(["MGM"], ["SPY"], "beta")], ids=["ew_basket", "single"])
def test_r3_hedge_ratio_and_costs_ignore_all_prices_on_and_after_d0(daily, legs):
    """Intraday same-moment fill on d0 (all legs have 1m data). hedge_ratio (beta, 252 sessions) and
    cost_ret (sigma/ADV 60 sessions + borrow) may only use sessions STRICTLY before d0: scrambling
    every daily row on/after d0 (incl. d0's own close/volume) must leave both bit-identical."""
    d = pd.Timestamp("2024-09-17")
    info = et("2024-09-17 10:30")
    minute = _all_leg_minute(daily, trading_days(d, d + pd.Timedelta(days=10)))
    tr = Trade("A", "2024-08", info, ("hold_days", 5), -1.3)
    base = run_trades([tr], legs, PriceStore(daily=daily, minute=minute), CostModel())
    assert base.trades["skipped_reason"].iloc[0] == "" and base.trades["d0"].iloc[0] == d
    assert base.trades["hedge_ratio"].iloc[0] != 0.0
    for k in range(3):
        ps2 = PriceStore(daily=scramble(daily, daily["date"] >= d, seed=300 + k), minute=minute)
        res2 = run_trades([tr], legs, ps2, CostModel())
        assert res2.trades["hedge_ratio"].iloc[0] == base.trades["hedge_ratio"].iloc[0]
        assert res2.trades["cost_ret"].iloc[0] == base.trades["cost_ret"].iloc[0]


def test_r3_prefix_windows_match_naive_recompute_and_ignore_d_onward(daily):
    """PriceStore.sigma_adv / beta (prefix sums + date->row dict) == straightforward pandas
    recomputation on sessions strictly before d, within 1e-12 (beta 1e-10), for many d incl.
    non-sessions."""
    ps = PriceStore(daily=daily, minute={})
    ds = list(trading_days("2023-09-01", "2025-03-28")[::17]) + [pd.Timestamp("2024-07-04"), pd.Timestamp("2024-03-02")]
    spy = daily.loc[daily["ticker"] == "SPY"].set_index("date").sort_index()["adj_close"].pct_change()
    for sym in ["MGM", "BYD"]:
        sub = daily.loc[daily["ticker"] == sym].set_index("date").sort_index()
        r = sub["adj_close"].pct_change()
        both = pd.concat([r, spy], axis=1, keys=["y", "x"]).dropna()
        for d in ds:
            sig, adv = ps.sigma_adv(sym, d)
            rr = r.loc[r.index < d].tail(60)
            dv = sub["dollar_volume"].loc[sub.index < d].tail(60)
            assert sig == pytest.approx(rr.std(ddof=1), rel=1e-12, abs=1e-15, nan_ok=True)
            assert adv == pytest.approx(dv.mean(), rel=1e-12, nan_ok=True)
            h = both.loc[both.index < d].tail(252)
            exp = h["y"].cov(h["x"]) / h["x"].var(ddof=1) if len(h) >= 2 else float("nan")
            assert ps.beta(sym, "SPY", d) == pytest.approx(exp, rel=1e-10, nan_ok=True)


# ----------------------------------------------------------- decision 5: weight 0 is not a trade
@pytest.mark.parametrize("w", [0.0, -0.0, 0])
def test_r3_zero_weight_never_touches_prices_and_books_nothing(w):
    """weight 0 -> skipped_reason='zero_weight', checked BEFORE any PriceStore call (an exploding
    store proves no price -- past or future -- was even looked at)."""
    tr = Trade("A", "2024-05", et("2024-06-20 17:00"), ("hold_days", 3), w)
    res = run_trades([tr], DOLLAR_LEGS, _ExplodingStore(), CostModel(), sample="dev")
    assert list(res.trades["skipped_reason"]) == ["zero_weight"]
    assert res.trades[["entry_ts", "d0", "d1"]].isna().all(axis=None)
    assert len(res.daily) == 0


def test_r3_zero_weight_holdout_trade_leaves_no_row_in_dev_and_adds_nothing(daily):
    ps = PriceStore(daily=daily, minute={})
    real = Trade("A", "2024-05", et("2024-06-20 17:00"), ("hold_days", 3), 1.0)
    z_dev = Trade("A", "2024-06", et("2024-07-19 17:00"), ("hold_days", 3), 0.0)
    z_hold = Trade("A", "2025-01", et("2025-02-20 17:00"), ("hold_days", 3), 0.0)
    alone = run_trades([real], DOLLAR_LEGS, ps, CostModel(), sample="dev")
    res = run_trades([real, z_dev, z_hold], DOLLAR_LEGS, ps, CostModel(), sample="dev")
    assert list(res.trades["skipped_reason"]) == ["", "zero_weight"]
    assert (res.trades["signal_month"] != "2025-01").all()
    pd.testing.assert_frame_equal(res.daily, alone.daily, check_exact=True)


# ------------------------------------------ item 6: development-sample boundary (straddles_holdout)
def test_r3_dev_result_contains_no_2025_session_and_ignores_all_post_dev_end_prices(daily):
    """OWNER DECISIONS item 6 (binding section of notes/ENGINE_SPEC.md; HANDOFF ground rule 3
    "develop on data through 2024-12"): run_trades(sample='dev') must DROP any trade whose exit
    session is > DEV_END (count it, reason 'straddles_holdout'). So a dev result may contain no
    executed trade with d1 > DEV_END, no daily row dated after DEV_END, and must be bit-identical
    when EVERY price after DEV_END is scrambled.

    FIXED (round-3 fix pass; was BLOCKING): trades exiting in Jan 2025 used to execute in dev, with
    their Jan-2025 P&L in res.daily; run_trades now records them as 'straddles_holdout' (no P&L)."""
    dev_end = pd.Timestamp(DEV_END)
    trades = [
        Trade("A", "2024-10", et("2024-11-20 17:00"), ("hold_days", 5), 1.0),                         # clean dev
        Trade("C", "2024-11", et("2024-12-23 17:00"), ("hold_days", 20), -1.0),                       # exits Jan 2025
        Trade("A", "2024-11", et("2024-12-20 17:00"), ("close_on", pd.Timestamp("2025-01-03")), 0.8),  # exits Jan 2025
    ]
    ps = PriceStore(daily=daily, minute={})
    res = run_trades(trades, DOLLAR_LEGS, ps, CostModel(), sample="dev")
    t = res.trades
    executed = t.loc[t["skipped_reason"] == ""]
    assert (executed["d1"] <= dev_end).all(), executed[["d0", "d1"]].to_string()
    assert set(t.loc[t["skipped_reason"] != "", "skipped_reason"]) <= {"straddles_holdout"}
    assert len(res.daily) == 0 or res.daily.index.max() <= dev_end
    ps2 = PriceStore(daily=scramble(daily, daily["date"] > dev_end, seed=606), minute={})
    res2 = run_trades(trades, DOLLAR_LEGS, ps2, CostModel(), sample="dev")
    pd.testing.assert_frame_equal(res.trades, res2.trades, check_exact=True)
    pd.testing.assert_frame_equal(res.daily, res2.daily, check_exact=True)


def test_r3_dev_skipped_rows_never_carry_holdout_dates(daily):
    """Skipped rows of every kind (zero_weight, exit_before_entry, leg_fill_mismatch,
    no_active_basket) for holdout-period trades must not appear in a dev result at all."""
    universe_until_jan = LegSpec(["MGM", "WYNN"], ["RRR", "BYD"], "dollar",
                                 universe_filter=lambda s, dt: dt <= pd.Timestamp("2025-01-15"))
    d = pd.Timestamp("2025-02-11")
    minute = {s: make_minute(daily, s, trading_days(d, d + pd.Timedelta(days=3)), seed=i)
              for i, s in enumerate(["MGM", "WYNN"])}
    ps = PriceStore(daily=daily, minute=minute)
    hold = [
        Trade("A", "2025-01", et("2025-02-20 17:00"), ("hold_days", 3), 0.0),                          # zero_weight
        Trade("A", "2025-01", et("2025-02-20 17:00"), ("close_on", pd.Timestamp("2025-02-01")), 1.0),  # exit_before_entry
        Trade("A", "2025-01", et("2025-02-11 11:00"), ("hold_days", 3), 1.0),                          # leg_fill_mismatch
    ]
    res = run_trades(hold, DOLLAR_LEGS, ps, CostModel(), sample="dev")
    assert len(res.trades) == 0, res.trades.to_string()
    res_nb = run_trades([Trade("A", "2025-01", et("2025-02-20 17:00"), ("hold_days", 3), 1.0)],
                        universe_until_jan, ps, CostModel(), sample="dev")                           # no_active_basket
    assert len(res_nb.trades) == 0, res_nb.trades.to_string()



# #############################################################################################
# ROUND 4 (adversarial tester round 2 after the owner-decision rewrite, lens: look-ahead).
# Re-checks the round-3 fixes from a look-ahead angle: legs that now fill a few MINUTES apart on
# the same session (owner decision #1 as clarified in ENGINE_SPEC item 7), minute-filled trades
# with beta hedge + costs, the dev/holdout boundary (item 6) from odd angles (time zones, the
# RUN_HOLDOUT env var, straddle rows, the holdout mirror image), and past-only z-scores when the
# exclude flags change in the future. Two xfail(strict=True) tests at the end record NON-blocking
# gaps (no look-ahead leaks into any result; see each docstring).
# #############################################################################################
def _late_byd_world(daily, late_gap=("10:00", "10:07")):
    """Every symbol has 1m bars around 2024-07-16, but BYD's bars inside `late_gap` are missing, so
    with a 10:00 info time BYD's first qualifying bar is 10:07 while the others fill at 10:00."""
    d = pd.Timestamp("2024-07-16")
    sess = trading_days(d, d + pd.Timedelta(days=10))
    return d, et("2024-07-16 10:00"), _all_leg_minute(daily, sess, late={"BYD": late_gap})


def test_r4_late_leg_books_its_own_fill_bar_never_the_anchor_minute(daily):
    """Same session + same source, different minutes (now a VALID fill under owner decision #1).
    The late leg (BYD, first bar 10:07) must be priced off ITS OWN 10:07 bar: moving that bar's
    open changes the hedge P&L, while scrambling every other minute bar of every symbol (including
    the 10:00-10:06 bars of the other legs, i.e. the anchor's moment) changes nothing."""
    d, info, minute = _late_byd_world(daily)
    tr = Trade("A", "2024-06", info, ("hold_days", 3), 1.0)
    ps = PriceStore(daily=daily, minute=minute)
    base = run_trades([tr], DOLLAR_LEGS, ps, CostModel.zero())
    row = base.trades.iloc[0]
    assert row["skipped_reason"] == "" and row["d0"] == d and row["fill_source"] == "1m"
    fills = {s: ps.entry_price(s, info) for s in SYMS}
    assert fills["BYD"][1] == et("2024-07-16 10:07")
    assert all(f[1] >= info and pd.Timestamp(f[1].date()) == d for f in fills.values())

    # (a) BYD's own fill bar matters (proves it is not priced at the anchor's minute).
    m_byd = minute["BYD"].copy()
    hit = (m_byd["ts"] == fills["BYD"][1]).to_numpy()
    m_byd.loc[hit, "open"] = m_byd.loc[hit, "open"].to_numpy() * 1.10
    res_a = run_trades([tr], DOLLAR_LEGS, PriceStore(daily=daily, minute={**minute, "BYD": m_byd}), CostModel.zero())
    assert res_a.trades["hedge_ret"].iloc[0] != row["hedge_ret"]
    assert res_a.trades["basket_ret"].iloc[0] == row["basket_ret"]

    # (b) every non-fill minute bar of every symbol is irrelevant.
    minute2 = {s: scramble(m, (m["ts"] != fills[s][1]).to_numpy(), seed=400 + i)
               for i, (s, m) in enumerate(minute.items())}
    res_b = run_trades([tr], DOLLAR_LEGS, PriceStore(daily=daily, minute=minute2), CostModel.zero())
    pd.testing.assert_frame_equal(base.trades, res_b.trades, check_exact=True)
    pd.testing.assert_frame_equal(base.daily, res_b.daily, check_exact=True)


@pytest.mark.parametrize("legs", [DOLLAR_LEGS, BETA_LEGS], ids=["dollar", "beta"])
def test_r4_minute_filled_trade_unchanged_when_all_data_after_exit_scrambled(daily, legs):
    """The round-1 'after exit' canary only used minute={} (daily-open fills). Repeat it for an
    intraday 1m fill with a late leg, costs and (beta) hedge: scramble every daily row after d1 and
    every minute bar from d1's close on -> bit-identical trade row and daily table."""
    d, _info, minute = _late_byd_world(daily, late_gap=("10:30", "10:34"))
    tr = Trade("A", "2024-06", et("2024-07-16 10:30"), ("hold_days", 5), -1.3)
    base = run_trades([tr], legs, PriceStore(daily=daily, minute=minute), CostModel())
    row = base.trades.iloc[0]
    assert row["skipped_reason"] == "" and row["fill_source"] == "1m" and row["d0"] == d
    d1 = row["d1"]
    after = session_open_close(d1)[1]
    minute2 = {s: scramble(m, (m["ts"] >= after).to_numpy(), seed=410 + i) for i, (s, m) in enumerate(minute.items())}
    res2 = run_trades([tr], legs, PriceStore(daily=scramble(daily, daily["date"] > d1, seed=420), minute=minute2),
                      CostModel())
    pd.testing.assert_frame_equal(base.trades, res2.trades, check_exact=True)
    pd.testing.assert_frame_equal(base.daily, res2.daily, check_exact=True)


def test_r4_dev_result_identical_whether_or_not_holdout_is_unlocked(monkeypatch, daily):
    """RUN_HOLDOUT=1 unlocks 'holdout'/'all'; it must NOT widen what sample='dev' returns."""
    trades = _boundary_trades() + [Trade("A", "2024-11", et("2024-12-20 17:00"), ("hold_days", 10), 1.0)]
    ps = PriceStore(daily=daily, minute={})
    locked = run_trades(trades, DOLLAR_LEGS, ps, CostModel(), sample="dev")
    monkeypatch.setenv("RUN_HOLDOUT", "1")
    unlocked = run_trades(trades, DOLLAR_LEGS, ps, CostModel(), sample="dev")
    pd.testing.assert_frame_equal(locked.trades, unlocked.trades, check_exact=True)
    pd.testing.assert_frame_equal(locked.daily, unlocked.daily, check_exact=True)


@pytest.mark.parametrize("info", [
    pd.Timestamp("2025-01-01 01:00", tz="UTC"),          # = 2024-12-31 20:00 ET
    pd.Timestamp("2024-12-31 23:30", tz="US/Pacific"),   # = 2025-01-01 02:30 ET (own date looks like 2024)
    pd.Timestamp("2025-01-01 05:00", tz="Asia/Tokyo"),   # = 2024-12-31 15:00 ET (intraday on the last dev day)
], ids=["utc", "pacific", "tokyo"])
def test_r4_info_ts_in_other_timezones_near_dev_end_leave_no_dev_trace(monkeypatch, daily, info):
    """Info instants around the year boundary, expressed in non-ET zones (the engine's info_ts
    short-circuit uses the info_ts's OWN calendar date). In dev they must leave no executed row, no
    2025 d0 and no daily P&L; unlocked 'all' shows where they really go (2025 entry, or a straddle)."""
    tr = Trade("A", "2024-12", info, ("hold_days", 2), 1.0)
    ps = PriceStore(daily=daily, minute={})
    dev = run_trades([tr], DOLLAR_LEGS, ps, CostModel(), sample="dev")
    executed = dev.trades.loc[dev.trades["skipped_reason"] == ""]
    assert len(executed) == 0, dev.trades.to_string()
    assert (dev.trades["d0"].dropna() <= pd.Timestamp(DEV_END)).all()
    assert len(dev.daily) == 0
    monkeypatch.setenv("RUN_HOLDOUT", "1")
    allr = run_trades([tr], DOLLAR_LEGS, ps, CostModel(), sample="all")
    assert allr.trades["d1"].iloc[0] > pd.Timestamp(DEV_END)   # really is a (partly) 2025 trade
    assert allr.trades["entry_ts"].iloc[0] >= info


def test_r4_straddle_rows_carry_no_pnl_and_holdout_mirror_has_no_dev_rows(monkeypatch, daily):
    """Item 6 both ways. dev: a straddling trade's row has NO P&L/cost numbers and its d0/entry_ts
    are dev dates; the daily table equals the clean dev trade alone. holdout (unlocked): NO fully-dev
    trade leaves any row, skipped kinds included (zero_weight, exit_before_entry, leg_fill_mismatch)."""
    clean = Trade("A", "2024-10", et("2024-11-20 17:00"), ("hold_days", 5), 1.0)
    straddle = Trade("C", "2024-11", et("2024-12-23 17:00"), ("hold_days", 20), -1.0)
    ps = PriceStore(daily=daily, minute={})
    dev = run_trades([clean, straddle], DOLLAR_LEGS, ps, CostModel(), sample="dev")
    srow = dev.trades.loc[dev.trades["skipped_reason"] == "straddles_holdout"]
    assert len(srow) == 1
    for c in ("gross_ret", "cost_ret", "net_ret", "basket_ret", "hedge_ret", "hedge_ratio"):
        assert pd.isna(srow[c].iloc[0]), c
    assert srow["d0"].iloc[0] <= pd.Timestamp(DEV_END)
    assert srow["entry_ts"].iloc[0] < et("2025-01-01 00:00")
    alone = run_trades([clean], DOLLAR_LEGS, ps, CostModel(), sample="dev")
    pd.testing.assert_frame_equal(dev.daily, alone.daily, check_exact=True)

    d = pd.Timestamp("2024-07-16")
    minute = {s: make_minute(daily, s, trading_days(d, d + pd.Timedelta(days=3)), seed=i)
              for i, s in enumerate(["MGM", "WYNN"])}
    dev_only = [
        clean,
        Trade("A", "2024-06", et("2024-07-19 17:00"), ("hold_days", 3), 0.0),                          # zero_weight
        Trade("A", "2024-06", et("2024-07-19 17:00"), ("close_on", pd.Timestamp("2024-07-01")), 1.0),  # exit_before_entry
        Trade("A", "2024-06", et("2024-07-16 11:00"), ("hold_days", 3), 1.0),                          # leg_fill_mismatch
    ]
    monkeypatch.setenv("RUN_HOLDOUT", "1")
    hold = run_trades(dev_only + [straddle], DOLLAR_LEGS, PriceStore(daily=daily, minute=minute), CostModel(),
                      sample="holdout")
    assert len(hold.trades) == 1 and hold.trades["signal_month"].iloc[0] == "2024-11", hold.trades.to_string()
    assert hold.trades["skipped_reason"].iloc[0] == ""        # the straddle executes in the holdout


@pytest.mark.parametrize("past_only", [True, False])
def test_r4_expanding_z_future_exclude_flags_never_change_past_z(past_only):
    """Flipping the exclude (covid) flag of rows >= T must not move z_t for t < T (and with
    past_only=True not z_T either: its history is strictly before T)."""
    s = _monthly()
    excl = _covid_flag(s.index)
    base = expanding_z(s, exclude=excl, past_only=past_only)
    rng = np.random.default_rng(31)
    for T in (15, 50, 100):
        e2 = excl.copy()
        e2.iloc[T:] = rng.integers(0, 2, len(e2) - T)
        z2 = expanding_z(s, exclude=e2, past_only=past_only)
        upto = T + 1 if past_only else T
        pd.testing.assert_series_equal(base.iloc[:upto], z2.iloc[:upto], check_exact=True)


# ------------------------------------------------------------------ NON-blocking gaps (xfail strict)
# FIXED (round 4): the dev short-circuit now keys on the EARLIEST session the trade could possibly
# fill on (engine._earliest_fill_session: the info day if the information arrives before that
# session's close, else the next session), so a trade whose info arrives after the last dev close
# is dropped before any PriceStore call.
def test_r4_dev_run_with_prices_truncated_at_dev_end_does_not_crash(daily):
    """The round-3 short-circuit only skips trades whose info_ts DATE is past DEV_END. A trade with
    info 2024-12-31 17:00 ET (after the last dev close -- e.g. a Sleeve B_cons month-2024-11 trade,
    public 31 days after month end = Dec 31) still calls entry_price for every leg; the fill rolls to
    2025-01-02, so a dev run on a price file truncated at DEV_END raises 'No daily price data ...
    on/after 2025-01-02'. No number leaks into the dev result (the trade is dropped once d0 > DEV_END,
    and the scramble canaries above pass), so this is not a look-ahead -- but a dev run should not
    need holdout-period data at all. Possible fix: also short-circuit when info_ts is at/after the
    close of the last session <= DEV_END, or catch the missing-data error for such a trade."""
    dev_end = pd.Timestamp(DEV_END)
    trunc = daily.loc[daily["date"] <= dev_end]
    ok = Trade("A", "2024-10", et("2024-11-20 17:00"), ("hold_days", 5), 1.0)
    rolls = Trade("B_cons", "2024-11", et("2024-12-31 17:00"), ("hold_days", 3), 1.0)
    ps = PriceStore(daily=trunc, minute={})
    alone = run_trades([ok], DOLLAR_LEGS, ps, CostModel(), sample="dev")
    res = run_trades([ok, rolls], DOLLAR_LEGS, ps, CostModel(), sample="dev")
    pd.testing.assert_frame_equal(res.trades, alone.trades, check_exact=True)


# FIXED (round 4): expanding_z raises ValueError unless exclude is indexed by valid 'YYYY-MM' month
# labels (a partial cover of s's months is fine -- see test_r2_expanding_z_bool_exclude_and_partial_index
# above -- a RangeIndex / dates / 'YYYY-MM-DD' strings are not).
def test_r4_expanding_z_misaligned_exclude_is_rejected_not_ignored():
    """exclude.reindex(s.index).fillna(0) turns a misaligned exclude (e.g. a RangeIndex covid_flag
    column taken straight from a DataFrame without its 'month' index) into "exclude nothing", so
    COVID-month values silently enter every later mean/std. Not a look-ahead (only past rows are
    used), but it silently breaks the spec's 'COVID months never enter the mean/std'. Expected: raise
    ValueError (or exclude correctly). Current callers (sleeves._z_series, step7_features) pass an
    aligned index, so nothing is wrong today."""
    s = _monthly()
    covid = (s.index >= "2020-03") & (s.index <= "2022-06")
    s = s.where(~covid, 50.0)                                 # huge COVID values
    good = expanding_z(s, exclude=pd.Series(covid.astype(int), index=s.index))
    misaligned = pd.Series(covid.astype(int))                 # RangeIndex 0..n-1
    try:
        got = expanding_z(s, exclude=misaligned)
    except ValueError:
        return
    pd.testing.assert_series_equal(good, got, check_exact=True)
