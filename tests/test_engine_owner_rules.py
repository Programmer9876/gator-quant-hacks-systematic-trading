"""
test_engine_owner_rules.py -- adversarial conformance tests for the five binding
"OWNER DECISIONS on engine edge cases" in notes/ENGINE_SPEC.md.

Owner (verbatim): "1. default to trade doesn't go thru 2. hardcode that for certain days and make
a note into that 3. check for months in order 4. use a linked list + dictionary/hashset for
sorting and access O(1) for recency stuff 5. if its 0 weight why is it a trade"

One section per rule. Every test builds its own small synthetic data (PriceStore(daily=...,
minute={...})) so nothing on disk is read. Expected values are computed independently here
(plain pandas / statistics), never by calling the helper under test.

  Rule 1  same-moment fills or no trade      -> skipped_reason="leg_fill_mismatch", no P&L/cost
  Rule 2  hard-coded NYSE early closes       -> no fill on any bar at/after 13:00 on those days,
                                                 even when the minute file's rth flag says True
  Rule 3  months must be in order            -> shuffled / duplicate / unparseable -> ValueError
  Rule 4  O(1) recency structures            -> equal naive recomputation within 1e-12 AND the
                                                 per-query time does not grow with series length
  Rule 5  weight 0 is not a trade            -> skipped_reason="zero_weight", nothing touched
"""
import math
import re
import statistics
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import pytest

from src.config import TZ
from src.lib import calendar as cal
from src.lib import engine as engine_mod
from src.lib.bt_crosscheck import crosscheck_trades
from src.lib.calendar import is_trading_day, session_open_close, trading_days
from src.lib.costs import CostModel
from src.lib.engine import LegSpec, Trade, run_trades
from src.lib.prices import PriceStore
from src.lib.rolling import RunningWindow, _RollingCov, _RollingPrefix
from src.lib.signals import expanding_z, yoy

ROOT = Path(__file__).resolve().parents[1]
SYMS = ["MGM", "WYNN", "RRR", "BYD", "SPY"]
TOL = 1e-12


# =================================================================================================
# Synthetic data builders
# =================================================================================================
def make_daily(start="2023-01-03", end="2024-12-31", syms=SYMS, seed=0) -> pd.DataFrame:
    """Long-format daily OHLCV on real NYSE sessions (random-walk closes, open near prev close)."""
    rng = np.random.default_rng(seed)
    days = trading_days(start, end)
    frames = []
    for k, sym in enumerate(syms):
        p0 = 30.0 + 25.0 * k
        close = p0 * np.cumprod(1 + rng.normal(0.0003, 0.018, len(days)))
        prev = np.concatenate([[p0], close[:-1]])
        open_ = prev * (1 + rng.normal(0, 0.005, len(days)))
        vol = rng.integers(500_000, 4_000_000, len(days)).astype(float)
        frames.append(pd.DataFrame({
            "date": days, "ticker": sym, "open": open_, "high": np.maximum(open_, close) * 1.003,
            "low": np.minimum(open_, close) * 0.997, "close": close, "adj_close": close,
            "volume": vol, "dollar_volume": vol * close,
        }))
    return pd.concat(frames, ignore_index=True)


def make_minute(sessions, px=50.0, drop=None, clock_end="15:59") -> pd.DataFrame:
    """1-minute bars for each session, flagged rth=True BY THE CLOCK from 09:30 to `clock_end`
    (exactly like step0g's flag -- i.e. WRONG on a 13:00 early-close day, which is the point).
    `drop` = list of (session, "HH:MM", "HH:MM") half-open clock ranges with no bars (a gap)."""
    frames = []
    for d in sessions:
        d = pd.Timestamp(d)
        ts = pd.date_range(pd.Timestamp(f"{d.date()} 09:30", tz=TZ),
                           pd.Timestamp(f"{d.date()} {clock_end}", tz=TZ), freq="1min")
        keep = np.ones(len(ts), dtype=bool)
        for dd, a, b in (drop or []):
            if pd.Timestamp(dd) == d:
                lo = pd.Timestamp(f"{d.date()} {a}", tz=TZ)
                hi = pd.Timestamp(f"{d.date()} {b}", tz=TZ)
                keep &= ~((ts >= lo) & (ts < hi))
        ts = ts[keep]
        # price encodes the minute so a test can see WHICH bar was used
        opens = px + (ts.hour * 60 + ts.minute) / 1000.0
        frames.append(pd.DataFrame({"ts": ts, "open": opens, "high": opens, "low": opens,
                                    "close": opens, "volume": 100.0, "rth": True}))
    return pd.concat(frames, ignore_index=True)


def et(s):
    return pd.Timestamp(s, tz=TZ)


@pytest.fixture(scope="module")
def daily():
    return make_daily()


def basket_legs(hedge=("RRR", "BYD"), mode="dollar", uf=None):
    return LegSpec(long_basket=["MGM", "WYNN"], hedge=list(hedge), hedge_mode=mode, universe_filter=uf)


def one_trade(info, weight=1.0, hold=3, month="2024-02"):
    return Trade(sleeve="T", signal_month=month, info_ts=info, exit_rule=("hold_days", hold), weight=weight)


INTRADAY_DAY = pd.Timestamp("2024-03-05")       # a normal Tuesday session
INTRADAY_INFO = et("2024-03-05 11:00")


def all_minute(sessions, syms=SYMS, drop_for=None):
    """minute dict with bars for every sym; drop_for = {sym: drop-list} to punch gaps."""
    drop_for = drop_for or {}
    return {s: make_minute(sessions, px=40.0 + i, drop=drop_for.get(s)) for i, s in enumerate(syms)}


def assert_voided(res, reason="leg_fill_mismatch"):
    t = res.trades
    assert len(t) == 1
    assert t.iloc[0]["skipped_reason"] == reason
    for col in ("gross_ret", "cost_ret", "net_ret", "basket_ret", "hedge_ret"):
        assert pd.isna(t.iloc[0][col]), f"{col} should be NaN on a voided trade, got {t.iloc[0][col]}"
    assert len(res.daily) == 0, "a voided trade must not create any daily P&L/cost/exposure rows"


# =================================================================================================
# RULE 1 -- same-moment fills, or the trade doesn't go through
# =================================================================================================
def test_rule1_hedge_leg_without_minute_data_voids_the_whole_trade(daily):
    # RRR has no 1m data at all -> its fill would be the NEXT session's daily open; the basket
    # fills at 11:00 today. Mixed -> whole trade skipped, nothing charged (real, non-zero costs).
    minute = all_minute([INTRADAY_DAY], syms=["MGM", "WYNN", "BYD", "SPY"])
    res = run_trades([one_trade(INTRADAY_INFO)], basket_legs(), PriceStore(daily=daily, minute=minute), CostModel())
    assert_voided(res)


def test_rule1_anchor_leg_without_minute_data_also_voids(daily):
    # The anchor (first basket name) is the odd one out this time -- must still void, not
    # silently treat the anchor's later fill as the trade's and mark the others from it.
    minute = all_minute([INTRADAY_DAY], syms=["WYNN", "RRR", "BYD"])
    res = run_trades([one_trade(INTRADAY_INFO)], basket_legs(), PriceStore(daily=daily, minute=minute), CostModel())
    assert_voided(res)


def test_rule1_hedge_bar_beyond_30min_tolerance_voids(daily):
    # BYD is halted 11:00-11:45 -> first bar after info is 45 min late (> 30 min tolerance) ->
    # BYD can't fill intraday -> trade skipped.
    minute = all_minute([INTRADAY_DAY], drop_for={"BYD": [(INTRADAY_DAY, "11:00", "11:45")]})
    res = run_trades([one_trade(INTRADAY_INFO)], basket_legs(), PriceStore(daily=daily, minute=minute), CostModel())
    assert_voided(res)


def test_rule1_every_leg_fills_intraday_same_session_is_not_a_mismatch(daily):
    # BYD's first bar is 11:07: inside the 30-min tolerance, same session, same "1m" rule. The
    # spec's skip trigger is "any leg CANNOT fill intraday (no qualifying 1m bar <= 30 min after
    # the target time, before that session's close)" -- BYD CAN, so the trade must go through
    # (d0 identical for all legs, as the rule's stated consequence requires).
    # Why this matters: on the REAL Databento files, requiring the identical MINUTE voids ~45% of
    # 09:30-target trades for MGM+WYNN vs RRR+BYD (BYD/RRR often first print at 09:31-09:37),
    # every one of them a same-session fill, i.e. not the cross-day problem the rule fixes.
    minute = all_minute([INTRADAY_DAY], drop_for={"BYD": [(INTRADAY_DAY, "11:00", "11:07")]})
    res = run_trades([one_trade(INTRADAY_INFO)], basket_legs(), PriceStore(daily=daily, minute=minute), CostModel())
    row = res.trades.iloc[0]
    assert row["skipped_reason"] == "", "all legs fill intraday in the same session -> trade must go through"
    assert row["d0"] == INTRADAY_DAY and row["fill_source"] == "1m"
    assert np.isfinite(row["gross_ret"])


def test_rule1_all_legs_same_minute_fill_normally(daily):
    minute = all_minute([INTRADAY_DAY])
    res = run_trades([one_trade(INTRADAY_INFO)], basket_legs(), PriceStore(daily=daily, minute=minute), CostModel())
    row = res.trades.iloc[0]
    assert row["skipped_reason"] == ""
    assert row["fill_source"] == "1m"
    assert row["entry_ts"] == INTRADAY_INFO
    assert row["d0"] == INTRADAY_DAY
    assert np.isfinite(row["gross_ret"]) and row["cost_ret"] < 0
    assert len(res.daily) == 4  # d0 + 3 sessions


@pytest.mark.parametrize("info", ["2024-03-05 11:00", "2024-03-05 17:00", "2024-03-09 12:00"])
def test_rule1_pre2018_style_all_legs_daily_open_is_a_same_rule_fill(daily, info):
    # No minute data for ANY name (like pre-2018-05) -> every leg uses the next session's daily
    # open together -> allowed, and it must NOT be the already-elapsed open of the info day.
    res = run_trades([one_trade(et(info))], basket_legs(), PriceStore(daily=daily, minute={}), CostModel())
    row = res.trades.iloc[0]
    assert row["skipped_reason"] == ""
    assert row["fill_source"] == "daily_open"
    assert row["entry_ts"] > et(info)
    expected_d0 = pd.Timestamp("2024-03-06") if info.startswith("2024-03-05") else pd.Timestamp("2024-03-11")
    assert row["d0"] == expected_d0


def test_rule1_symbol_specific_daily_gap_without_minute_data_voids(daily):
    # Pre-2018 style (no minute data), but RRR has no daily bar on 2024-03-06 -> its daily-open
    # fallback rolls to 03-07 while the basket opens 03-06 -> different moments -> skipped.
    d = daily.loc[~((daily["ticker"] == "RRR") & (daily["date"] == pd.Timestamp("2024-03-06")))]
    res = run_trades([one_trade(et("2024-03-05 17:00"))], basket_legs(), PriceStore(daily=d, minute={}), CostModel())
    assert_voided(res)


def test_rule1_voided_trade_leaves_no_trace_next_to_a_good_trade(daily):
    minute = all_minute([INTRADAY_DAY], syms=["MGM", "WYNN", "BYD"])           # RRR missing
    good = one_trade(et("2024-03-11 17:00"), month="2024-03")                  # daily-open, all legs agree
    bad = one_trade(INTRADAY_INFO)
    ps = lambda: PriceStore(daily=daily, minute=minute)  # noqa: E731
    both = run_trades([bad, good], basket_legs(), ps(), CostModel())
    only_good = run_trades([good], basket_legs(), ps(), CostModel())
    assert list(both.trades["skipped_reason"]) == ["leg_fill_mismatch", ""]
    pd.testing.assert_frame_equal(both.daily, only_good.daily)


def test_rule1_hedge_mode_none_does_not_require_hedge_fill(daily):
    # hedge_mode "none" -> hedge names are not legs, so their missing data must not void the trade.
    minute = all_minute([INTRADAY_DAY], syms=["MGM", "WYNN"])
    res = run_trades([one_trade(INTRADAY_INFO)], basket_legs(mode="none"),
                     PriceStore(daily=daily, minute=minute), CostModel())
    assert res.trades.iloc[0]["skipped_reason"] == ""
    assert res.trades.iloc[0]["fill_source"] == "1m"


def test_rule1_universe_filtered_leg_is_not_required_to_fill(daily):
    # RRR filtered out of the universe -> not a leg -> its missing minute data is irrelevant.
    minute = all_minute([INTRADAY_DAY], syms=["MGM", "WYNN", "BYD"])
    uf = lambda s, d: s != "RRR"  # noqa: E731
    res = run_trades([one_trade(INTRADAY_INFO)], basket_legs(uf=uf), PriceStore(daily=daily, minute=minute), CostModel())
    assert res.trades.iloc[0]["skipped_reason"] == ""


@pytest.mark.parametrize("hedge", [("SPY",), ("RRR", "BYD")])
def test_rule1_beta_hedge_window_ends_strictly_before_shared_d0(daily, hedge):
    # Scramble EVERY price on/after d0 for every symbol: hedge_ratio (beta) must not move. Covers
    # both the multi-symbol engine path and the single-vs-single PriceStore.beta path.
    info = et("2024-06-10 17:00")   # -> d0 = 2024-06-11 (daily open, all legs)
    d0 = pd.Timestamp("2024-06-11")
    legs = basket_legs(hedge=hedge, mode="beta")
    base = run_trades([one_trade(info)], legs, PriceStore(daily=daily, minute={}), CostModel.zero())
    rng = np.random.default_rng(7)
    scr = daily.copy()
    m = (scr["date"] >= d0).to_numpy()
    for c in ("open", "high", "low", "close", "adj_close", "dollar_volume"):
        scr.loc[m, c] = scr.loc[m, c].to_numpy() * rng.uniform(0.5, 1.7, int(m.sum()))
    after = run_trades([one_trade(info)], legs, PriceStore(daily=scr, minute={}), CostModel.zero())
    assert base.trades.iloc[0]["d0"] == d0
    b0, b1 = base.trades.iloc[0]["hedge_ratio"], after.trades.iloc[0]["hedge_ratio"]
    assert b0 != 0.0 and math.isclose(b0, b1, rel_tol=1e-12, abs_tol=1e-15)


# =================================================================================================
# RULE 2 -- hard-coded NYSE early closes
# =================================================================================================
def _pmc_early_closes(start="2015-01-01", end="2026-12-31") -> set:
    """Independent recomputation: sessions whose pandas_market_calendars close (ET) isn't 16:00."""
    sched = mcal.get_calendar("NYSE").schedule(start_date=start, end_date=end)
    closes = sched["market_close"].dt.tz_convert(TZ)
    return {d.strftime("%Y-%m-%d") for d, c in closes.items() if (c.hour, c.minute) != (16, 0)}


def test_rule2_table_is_a_literal_dict_equal_to_exchange_calendar():
    assert isinstance(cal.EARLY_CLOSES, dict)
    assert set(cal.EARLY_CLOSES) == _pmc_early_closes()
    assert set(cal.EARLY_CLOSES.values()) == {"13:00"}
    assert len(cal.EARLY_CLOSES) == 25
    for k in cal.EARLY_CLOSES:  # literal "YYYY-MM-DD" keys, all real sessions
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", k) and is_trading_day(k)


def test_rule2_table_source_has_a_citation_comment():
    src = (ROOT / "src" / "lib" / "calendar.py").read_text(encoding="utf-8")
    head = src[: src.index("EARLY_CLOSES = {")]
    assert "nyse.com" in head.lower()


@pytest.mark.parametrize("day", sorted(cal.EARLY_CLOSES))
def test_rule2_session_close_is_1300_on_every_early_close(day):
    o, c = session_open_close(day)
    assert (o.hour, o.minute) == (9, 30) and (c.hour, c.minute) == (13, 0)
    assert str(c.tz) == TZ


@pytest.mark.parametrize("day", ["2018-12-05", "2025-01-09", "2024-11-28", "2024-07-04"])
def test_rule2_full_closures_are_not_sessions(day):
    # National days of mourning (Bush 2018, Carter 2025) and holidays: no session at all.
    assert not is_trading_day(day)


def test_rule2_engine_reads_the_hardcoded_table_not_just_the_library(daily, monkeypatch):
    # Inject a FAKE early close on a normal day. If PriceStore/session_open_close honour it, the
    # table (not the library) is what drives fills. Info at 13:10 that day -> after the (fake)
    # close -> must roll to the next session's 09:30, NOT fill on the clock-flagged 13:10 bar.
    monkeypatch.setitem(cal.EARLY_CLOSES, "2024-03-05", "13:00")
    assert session_open_close("2024-03-05")[1] == et("2024-03-05 13:00")
    nxt = pd.Timestamp("2024-03-06")
    ps = PriceStore(daily=daily, minute={"MGM": make_minute([INTRADAY_DAY, nxt])})
    px, fts, src = ps.entry_price("MGM", et("2024-03-05 13:10"))
    assert (fts, src) == (et("2024-03-06 09:30"), "1m")
    # and a 12:40 info that day finds its bar normally
    assert ps.entry_price("MGM", et("2024-03-05 12:40"))[1] == et("2024-03-05 12:40")


@pytest.mark.parametrize("day,nextday", [("2024-11-29", "2024-12-02"), ("2024-12-24", "2024-12-26"),
                                         ("2024-07-03", "2024-07-05")])
def test_rule2_no_fill_at_or_after_1300_even_if_rth_flag_says_true(daily, day, nextday):
    d, n = pd.Timestamp(day), pd.Timestamp(nextday)
    # clock-flagged bars 09:30-15:59 (the step0g limitation), with a hole 12:45-13:00
    m = make_minute([d, n], drop=[(d, "12:45", "13:00")])
    ps = PriceStore(daily=daily, minute={"MGM": m})
    # 12:30 -> normal intraday fill
    assert ps.entry_price("MGM", et(f"{day} 12:30"))[1:] == (et(f"{day} 12:30"), "1m")
    # 12:50 -> only bars inside 30 min are 13:00..13:20, all post-close -> never fill there; the
    # fallback must be the NEXT session (not today's elapsed open, not a 13:xx bar)
    _, fts, _ = ps.entry_price("MGM", et(f"{day} 12:50"))
    assert fts >= et(f"{nextday} 09:30")
    # 13:00 and 14:30 (after the early close) -> next session's 09:30 bar
    for t in ("13:00", "14:30"):
        assert ps.entry_price("MGM", et(f"{day} {t}"))[1:] == (et(f"{nextday} 09:30"), "1m")


def test_rule2_engine_early_close_hedge_leg_post_close_bars_void_trade(daily):
    # Christmas Eve 2024, info 12:55: basket + BYD have 12:55 bars; RRR's only bars within 30 min
    # are 13:00+ (clock-flagged rth=True, but after the real close). RRR can't fill intraday ->
    # whole trade skipped, never a 13:xx fill.
    d = pd.Timestamp("2024-12-24")
    minute = all_minute([d, pd.Timestamp("2024-12-26")], drop_for={"RRR": [(d, "12:50", "13:00")]})
    res = run_trades([one_trade(et("2024-12-24 12:55"), month="2024-10")], basket_legs(),
                     PriceStore(daily=daily, minute=minute), CostModel())
    assert_voided(res)


def test_rule2_engine_never_reports_an_entry_after_the_early_close(daily):
    # every leg has clock-flagged bars through 15:59 on 2024-11-29; info at 13:30 -> all legs must
    # fill together on 2024-12-02 09:30 (never 13:30 on the early-close day).
    d, n = pd.Timestamp("2024-11-29"), pd.Timestamp("2024-12-02")
    res = run_trades([one_trade(et("2024-11-29 13:30"), month="2024-09")], basket_legs(),
                     PriceStore(daily=daily, minute=all_minute([d, n])), CostModel())
    row = res.trades.iloc[0]
    assert row["skipped_reason"] == ""
    assert row["entry_ts"] == et("2024-12-02 09:30") and row["d0"] == n


def test_rule2_docs_note_exists():
    eng = (ROOT / "docs" / "engine.md").read_text(encoding="utf-8")
    dec = (ROOT / "docs" / "DECISIONS.md").read_text(encoding="utf-8")
    spec = (ROOT / "notes" / "ENGINE_SPEC.md").read_text(encoding="utf-8")
    assert "EARLY_CLOSES" in eng and "rth" in eng and "13:00" in eng
    assert re.search(r"early close", dec, re.I)
    notes = spec[spec.index("# Implementation notes (owner decisions)"):]
    for n in range(1, 6):
        assert re.search(rf"^{n}\. \*\*", notes, re.M), f"implementation note for decision {n} missing"
    assert "EARLY_CLOSES" in notes


# =================================================================================================
# RULE 3 -- months must be in order (fail loudly)
# =================================================================================================
def _months(n=40, start="2019-01"):
    return [str(p) for p in pd.period_range(start, periods=n, freq="M")]


def _series(idx, seed=0):
    return pd.Series(np.random.default_rng(seed).normal(100, 10, len(idx)), index=idx, dtype=float)


FNS = [("yoy", yoy), ("expanding_z", expanding_z)]


@pytest.mark.parametrize("name,fn", FNS)
def test_rule3_sorted_complete_index_is_accepted(name, fn):
    out = fn(_series(_months()))
    assert len(out) == 40


@pytest.mark.parametrize("name,fn", FNS)
@pytest.mark.parametrize("seed", range(5))
def test_rule3_shuffled_months_raise(name, fn, seed):
    idx = _months()
    perm = list(np.random.default_rng(seed).permutation(idx))
    if perm == idx:
        perm = perm[::-1]
    with pytest.raises(ValueError):
        fn(_series(perm))


@pytest.mark.parametrize("name,fn", FNS)
def test_rule3_single_adjacent_swap_and_reversed_raise(name, fn):
    idx = _months()
    swapped = idx.copy()
    swapped[20], swapped[21] = swapped[21], swapped[20]
    for bad in (swapped, idx[::-1]):
        with pytest.raises(ValueError):
            fn(_series(bad))


@pytest.mark.parametrize("name,fn", FNS)
def test_rule3_duplicate_months_raise(name, fn):
    idx = _months()
    dup = idx[:10] + [idx[9]] + idx[10:]          # sorted, but "2019-10" twice
    with pytest.raises(ValueError, match="duplicate"):
        fn(_series(dup))


@pytest.mark.parametrize("name,fn", FNS)
@pytest.mark.parametrize("bad_label", ["2020-13", "2020-00", "2020-1", "2020/01", "2020-01-01",
                                       " 2020-01", "2020-01 ", "Jan-2020", "", None, 202001])
def test_rule3_unparseable_month_raises(name, fn, bad_label):
    idx = _months()
    idx = idx[:15] + [bad_label] + idx[16:]
    with pytest.raises(ValueError):
        fn(pd.Series(np.arange(len(idx), dtype=float) + 1.0, index=pd.Index(idx, dtype=object)))


@pytest.mark.parametrize("name,fn", FNS)
def test_rule3_non_string_month_indexes_raise(name, fn):
    for idx in (pd.period_range("2019-01", periods=30, freq="M"),
                pd.date_range("2019-01-01", periods=30, freq="MS")):
        with pytest.raises(ValueError):
            fn(_series(idx))


def test_rule3_yoy_with_a_missing_month_raises():
    # ENGINE_SPEC rule 3: "Complete-month gaps are allowed only if explicitly reindexed by the
    # caller." A series that simply skips a month (2019-07 absent) is NOT reindexed: yoy's
    # shift(12) would then silently compare 2020-08 against 2019-07's neighbour (13 months back)
    # -- the exact "compute on a bad index" failure the rule exists to stop.
    idx = [m for m in _months() if m != "2019-07"]
    with pytest.raises(ValueError):
        yoy(_series(idx))


def test_rule3_yoy_accepts_an_explicitly_reindexed_gap():
    idx = _months()
    s = _series(idx)
    s.loc["2019-07"] = np.nan   # caller reindexed: the row exists, value missing
    out = yoy(s)
    assert pd.isna(out.loc["2020-07"])
    assert math.isclose(out.loc["2020-08"], s.loc["2020-08"] / s.loc["2019-08"] - 1, rel_tol=1e-15)


@pytest.mark.parametrize("name,fn", FNS)
def test_rule3_validation_never_mutates_caller_series(name, fn):
    idx = _months()
    perm = idx[::-1]
    s = _series(perm)
    before = s.copy()
    with pytest.raises(ValueError):
        fn(s)
    pd.testing.assert_series_equal(s, before)


# =================================================================================================
# RULE 4 -- O(1) recency structures (correctness to 1e-12 AND O(1) timing)
# =================================================================================================
def _naive_window(series: pd.Series, d, lookback):
    """Plain recomputation: the `lookback` rows strictly before d (NaNs skipped within it)."""
    w = series[series.index < d].tail(lookback).dropna()
    vals = list(w.to_numpy())
    mean = statistics.fmean(vals) if vals else float("nan")
    sd = statistics.stdev(vals) if len(vals) >= 2 else float("nan")
    return mean, sd, len(vals)


def _close(a, b, rel=False):
    if pd.isna(a) or pd.isna(b):
        return pd.isna(a) and pd.isna(b)
    return abs(a - b) <= (TOL * max(1.0, abs(b)) if rel else TOL)


def test_rule4_prefix_window_equals_naive_on_random_data():
    rng = np.random.default_rng(11)
    n = 3000
    dates = pd.bdate_range("2010-01-04", periods=n)
    rets = rng.normal(4e-4, 0.02, n)
    rets[rng.random(n) < 0.02] = np.nan                     # sprinkle missing returns
    dv = rng.lognormal(18, 0.6, n)                         # ~1e8 dollar volumes
    pr, pd_ = _RollingPrefix(dates, rets), _RollingPrefix(dates, dv)
    sr, sd = pd.Series(rets, index=dates), pd.Series(dv, index=dates)
    qdates = list(dates[rng.integers(0, n, 400)]) + list(pd.date_range("2010-01-02", periods=60, freq="7D"))
    for d in qdates:  # includes weekends (non-member dates -> bisect path) and very early dates
        for L in (1, 2, 20, 60, 252):
            m, s, k = pr.window(d, L)
            em, es, ek = _naive_window(sr, d, L)
            assert k == ek and _close(m, em) and _close(s, es), (d, L, m, em, s, es)
            m2, _s2, _k2 = pd_.window(d, L)
            assert _close(m2, _naive_window(sd, d, L)[0], rel=True)


def _cov_case():
    rng = np.random.default_rng(12)
    n = 3000
    dates = pd.bdate_range("2010-01-04", periods=n)
    x = rng.normal(3e-4, 0.012, n)
    y = 1.3 * x + rng.normal(0, 0.01, n)
    y[rng.random(n) < 0.03] = np.nan
    x[rng.random(n) < 0.03] = np.nan
    ys, xs = pd.Series(y, index=dates), pd.Series(x, index=dates)
    both = pd.concat([ys, xs], axis=1, keys=["y", "x"], sort=True).dropna()
    return rng, dates, _RollingCov(ys, xs), both


def _naive_beta(both, d, L):
    h = both[both.index < d].tail(L)
    if len(h) < 2:
        return float("nan")
    return statistics.covariance(list(h["y"]), list(h["x"])) / statistics.variance(list(h["x"]))


def test_rule4_cov_beta_equals_naive_on_random_data():
    # Realistic windows (the engine always asks for 252; partial windows near the start of a
    # series are included via the early dates).
    rng, dates, rc, both = _cov_case()
    for d in list(dates[rng.integers(0, len(dates), 300)]) + list(dates[[0, 1, 2, 12, 40]]):
        for L in (30, 60, 252):
            assert _close(rc.beta(d, L), _naive_beta(both, d, L)), (d, L)


# FIXED (round 4): windows of <= rolling._DIRECT_MAX_ROWS (16) rows are now summed directly from
# the stored values (a fixed, tiny amount of work -- still O(1)) instead of as a difference of two
# large prefix sums, which cancelled catastrophically for 2-10 row windows (beta off by ~1e-7).
def test_rule4_cov_beta_equals_naive_for_tiny_windows():
    rng, dates, rc, both = _cov_case()
    for d in dates[rng.integers(300, len(dates), 300)]:
        for L in (2, 3, 5, 10):
            assert _close(rc.beta(d, L), _naive_beta(both, d, L)), (d, L)


def test_rule4_pricestore_sigma_adv_beta_equal_naive_pandas(daily):
    # The public PriceStore API (what the engine actually calls), against a from-scratch pandas
    # recomputation, including a symbol with a missing day (RRR) to stress alignment.
    d_ = daily.loc[~((daily["ticker"] == "RRR") & (daily["date"].isin(pd.to_datetime(["2024-05-01", "2024-05-02"]))))]
    ps = PriceStore(daily=d_, minute={})
    rng = np.random.default_rng(3)
    sessions = trading_days("2023-01-03", "2024-12-31")
    for d in list(sessions[rng.integers(0, len(sessions), 60)]) + [pd.Timestamp("2024-05-04")]:
        for sym in ("MGM", "RRR"):
            sub = d_.loc[d_["ticker"] == sym].set_index("date").sort_index()
            r = sub["adj_close"].pct_change()
            sig, adv = ps.sigma_adv(sym, d)
            _m, es, _k = _naive_window(r, d, 60)
            ea = _naive_window(sub["dollar_volume"], d, 60)[0]
            assert _close(sig, es) and _close(adv, ea, rel=True), (sym, d)
        rb = d_.loc[d_["ticker"] == "RRR"].set_index("date")["adj_close"].sort_index().pct_change()
        rs = d_.loc[d_["ticker"] == "SPY"].set_index("date")["adj_close"].sort_index().pct_change()
        both = pd.concat([rb, rs], axis=1, keys=["y", "x"], sort=True).dropna()
        h = both[both.index < d].tail(252)
        exp = float("nan") if len(h) < 2 else h["y"].cov(h["x"]) / h["x"].var()
        assert _close(ps.beta("RRR", "SPY", d), exp), d


def test_rule4_running_window_is_an_ordereddict_and_equals_naive_on_long_stream():
    rng = np.random.default_rng(5)
    vals = rng.normal(5e-4, 0.02, 50_000)
    w = RunningWindow(60)
    assert isinstance(w._data, OrderedDict)  # hash map + doubly linked list, per the owner's ask
    for i, v in enumerate(vals):
        w.push(pd.Timestamp("1900-01-01") + pd.Timedelta(days=i), v)
        if i % 487 == 0 or i == len(vals) - 1:
            win = list(vals[max(0, i - 59): i + 1])
            assert len(w) == len(win)
            assert abs(w.mean - statistics.fmean(win)) <= TOL
            if len(win) >= 2:
                assert abs(w.std() - statistics.stdev(win)) <= TOL
    assert w.values() == list(vals[-60:])


# ---- timing: per-query cost must not grow with the series length ---------------------------
N_SMALL, N_BIG, N_Q = 2_000, 200_000, 10_000
MAX_RATIO = 4.0   # 100x more data must cost < 4x per query (O(1)); generous for a loaded machine


def _best_of(fn, repeats=3):
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def _ratio(make_query):
    """make_query(n) -> zero-arg callable running N_Q queries on a length-n structure."""
    small, big = make_query(N_SMALL), make_query(N_BIG)
    t_small, t_big = _best_of(small), _best_of(big)
    return t_big / t_small, t_small, t_big


def _dates(n):
    return pd.date_range("1700-01-01", periods=n, freq="D")


def test_rule4_rolling_prefix_query_time_is_independent_of_length():
    def make(n):
        rng = np.random.default_rng(n)
        dates = _dates(n)
        rp = _RollingPrefix(dates, rng.normal(0, 0.02, n))
        q = list(dates[rng.integers(300, n, N_Q)])
        return lambda: [rp.window(d, 60) for d in q]
    ratio, ts, tb = _ratio(make)
    assert ratio < MAX_RATIO, f"window(): {ts:.3f}s @ n={N_SMALL} vs {tb:.3f}s @ n={N_BIG} (x{ratio:.1f})"


def test_rule4_rolling_cov_query_time_is_independent_of_length():
    def make(n):
        rng = np.random.default_rng(n)
        dates = _dates(n)
        rc = _RollingCov(pd.Series(rng.normal(0, 0.02, n), index=dates), pd.Series(rng.normal(0, 0.02, n), index=dates))
        q = list(dates[rng.integers(300, n, N_Q)])
        return lambda: [rc.beta(d, 252) for d in q]
    ratio, ts, tb = _ratio(make)
    assert ratio < MAX_RATIO, f"beta(): {ts:.3f}s @ n={N_SMALL} vs {tb:.3f}s @ n={N_BIG} (x{ratio:.1f})"


def _long_store(n, syms=("AAA", "BBB", "CCC", "DDD")):
    rng = np.random.default_rng(n)
    dates = _dates(n)
    frames = []
    for s in syms:
        c = 50 * np.cumprod(1 + rng.normal(0, 0.01, n))
        frames.append(pd.DataFrame({"date": dates, "ticker": s, "open": c, "high": c, "low": c, "close": c,
                                    "adj_close": c, "volume": 1e6, "dollar_volume": 1e6 * c}))
    return PriceStore(daily=pd.concat(frames, ignore_index=True), minute={}), dates, rng


def test_rule4_pricestore_sigma_adv_and_beta_query_time_is_independent_of_length():
    def make(n):
        ps, dates, rng = _long_store(n)
        ps.sigma_adv("AAA", dates[400]); ps.beta("AAA", "BBB", dates[400])  # build caches (one-off O(n))
        q = list(dates[rng.integers(300, n, N_Q)])
        return lambda: [(ps.sigma_adv("AAA", d), ps.beta("AAA", "BBB", d)) for d in q]
    ratio, ts, tb = _ratio(make)
    assert ratio < MAX_RATIO, f"PriceStore: {ts:.3f}s @ n={N_SMALL} vs {tb:.3f}s @ n={N_BIG} (x{ratio:.1f})"


def test_rule4_running_window_push_time_is_independent_of_window_size():
    def make(maxlen):
        vals = np.random.default_rng(1).normal(0, 0.02, N_Q + maxlen).tolist()

        def run():
            w = RunningWindow(maxlen)
            for i, v in enumerate(vals[:maxlen]):     # pre-fill (not timed separately; same for both)
                w.push(i, v)
            t0 = time.perf_counter()
            for i, v in enumerate(vals[maxlen:], start=maxlen):
                w.push(i, v)                           # each push also evicts the oldest
            return time.perf_counter() - t0
        return run
    small = min(make(60)() for _ in range(3))
    big = min(make(100_000)() for _ in range(3))
    assert big / small < MAX_RATIO, f"push: {small:.4f}s @ maxlen 60 vs {big:.4f}s @ maxlen 100000"


def test_rule4_engine_multi_symbol_beta_query_time_is_independent_of_length():
    # The engine's beta for a MULTI-name basket and/or hedge (MGM+WYNN vs SPY, or vs RRR+BYD -- i.e.
    # every real beta-hedged configuration) goes through engine._basket_hedge_beta, not
    # PriceStore.beta. Rule 4 says beta windows are O(1) per query too. Fewer queries here (the
    # O(n) path would otherwise take minutes); we compare per-query time.
    nq = 100

    def make(n):
        ps, dates, rng = _long_store(n)
        engine_mod._basket_hedge_beta(ps, ["AAA", "BBB"], ["CCC", "DDD"], dates[400])  # warm caches
        q = list(dates[rng.integers(300, n, nq)])
        return lambda: [engine_mod._basket_hedge_beta(ps, ["AAA", "BBB"], ["CCC", "DDD"], d) for d in q]
    small, big = make(N_SMALL), make(N_BIG)
    ts, tb = _best_of(small, 2), _best_of(big, 2)
    assert tb / ts < MAX_RATIO, (
        f"engine._basket_hedge_beta is O(n) per query: {ts / nq * 1e3:.2f} ms @ n={N_SMALL} vs "
        f"{tb / nq * 1e3:.2f} ms @ n={N_BIG} (x{tb / ts:.1f}) -- it re-concats/re-slices the whole "
        f"return history with pandas on every call instead of using prefix sums")


# =================================================================================================
# RULE 5 -- weight 0 is not a trade
# =================================================================================================
class _ExplodingStore:
    """Any PriceStore access raises -> proves a zero-weight trade never touches prices."""

    def __getattr__(self, name):
        raise AssertionError(f"zero-weight trade touched PriceStore.{name}")


@pytest.mark.parametrize("w", [0, 0.0, -0.0, np.float64(0.0), np.int64(0)])
def test_rule5_zero_weight_is_skipped_before_any_price_lookup(w):
    calls = []
    uf = lambda s, d: calls.append(s) or True  # noqa: E731
    res = run_trades([one_trade(INTRADAY_INFO, weight=w)], basket_legs(uf=uf), _ExplodingStore(), CostModel())
    assert calls == [], "universe_filter must not even be consulted for a weight-0 trade"
    assert_voided(res, reason="zero_weight")


def test_rule5_zero_weight_contributes_nothing_next_to_real_trades(daily):
    good1 = one_trade(et("2024-03-11 17:00"), weight=1.0, month="2024-01")
    zero = one_trade(et("2024-03-12 17:00"), weight=0.0, month="2024-02")
    good2 = one_trade(et("2024-03-13 17:00"), weight=-0.5, month="2024-03")
    ps = lambda: PriceStore(daily=daily, minute={})  # noqa: E731
    with_zero = run_trades([good1, zero, good2], basket_legs(), ps(), CostModel())
    without = run_trades([good1, good2], basket_legs(), ps(), CostModel())
    assert list(with_zero.trades["skipped_reason"]) == ["", "zero_weight", ""]
    pd.testing.assert_frame_equal(with_zero.daily, without.daily)
    pd.testing.assert_frame_equal(with_zero.trades.iloc[[0, 2]].reset_index(drop=True),
                                  without.trades.reset_index(drop=True))


def test_rule5_zero_weight_in_holdout_leaves_no_row_in_dev():
    res = run_trades([one_trade(et("2025-02-03 17:00"), weight=0.0, month="2024-12")], basket_legs(),
                     _ExplodingStore(), CostModel(), sample="dev")
    assert len(res.trades) == 0


def test_rule5_crosscheck_ignores_zero_weight_trades(daily):
    trades = [one_trade(et("2024-03-11 17:00"), weight=1.0, month="2024-01"),
              one_trade(et("2024-03-12 17:00"), weight=0.0, month="2024-02")]
    out = crosscheck_trades(trades, basket_legs(), daily)
    assert out["n_trades"] == 1
    assert list(out["per_trade"]["weight"]) == [1.0]
    assert out["max_abs_diff"] < 1e-9


# =================================================================================================
# ROUND-2 TESTER ADDITIONS (owner_rules lens, after the round-3 engine fix pass)
# Each test below targets an input shape the sections above did not cover. Bugs that src/lib still
# has are marked xfail(strict=True) with the reason text that was reported, so the moment the code
# is fixed the xfail turns into an XPASS failure and the marker must be removed.
# =================================================================================================

# ---- Rule 1: "same SESSION + same SOURCE" -- source mismatch on the SAME session ---------------
PREMARKET_INFO = et("2024-03-05 08:00")   # pre-market -> every leg's target is 09:30 that same day


@pytest.mark.parametrize("case", ["hedge_no_minute", "anchor_no_minute", "hedge_first_bar_35min_late"])
def test_rule1_same_session_but_different_source_voids(daily, case):
    # Pre-market info: a leg with no usable 1m bar falls back to TODAY's daily open (09:30, the
    # SAME session and even the same timestamp as the 1m legs). The session agrees but the source
    # does not ("1m" vs "daily_open") -> spec item 1 / implementation note 1: still a mismatch.
    if case == "hedge_no_minute":
        minute = all_minute([INTRADAY_DAY], syms=["MGM", "WYNN", "BYD", "SPY"])
    elif case == "anchor_no_minute":
        minute = all_minute([INTRADAY_DAY], syms=["WYNN", "RRR", "BYD"])
    else:  # BYD's first bar at 10:05 = 35 min after the 09:30 target -> can't fill intraday
        minute = all_minute([INTRADAY_DAY], drop_for={"BYD": [(INTRADAY_DAY, "09:30", "10:05")]})
    res = run_trades([one_trade(PREMARKET_INFO)], basket_legs(), PriceStore(daily=daily, minute=minute), CostModel())
    assert_voided(res)


@pytest.mark.parametrize("gap_end,ok", [("11:30", True), ("11:31", False)])
def test_rule1_thirty_minute_tolerance_boundary(daily, gap_end, ok):
    # BYD's first bar exactly 30 min after info is still "<= 30 min" -> same session, fills; one
    # minute later it can't fill intraday -> whole trade voided.
    minute = all_minute([INTRADAY_DAY], drop_for={"BYD": [(INTRADAY_DAY, "11:00", gap_end)]})
    res = run_trades([one_trade(INTRADAY_INFO)], basket_legs(), PriceStore(daily=daily, minute=minute), CostModel())
    if ok:
        row = res.trades.iloc[0]
        assert row["skipped_reason"] == "" and row["fill_source"] == "1m" and row["d0"] == INTRADAY_DAY
    else:
        assert_voided(res)


def test_rule1_each_leg_books_its_own_same_session_fill_price(daily):
    # Legs fill at different minutes of the same session -> each leg's first-day P&L must use ITS
    # OWN bar's open, not the anchor's. Recompute the trade's gross P&L by hand (zero costs).
    minute = all_minute([INTRADAY_DAY], drop_for={"BYD": [(INTRADAY_DAY, "11:00", "11:20")]})
    ps = PriceStore(daily=daily, minute=minute)
    res = run_trades([one_trade(INTRADAY_INFO, hold=2)], basket_legs(), ps, CostModel.zero(), base_notional=1.0)
    row = res.trades.iloc[0]
    assert row["skipped_reason"] == ""
    sub = {s: daily.loc[daily["ticker"] == s].set_index("date") for s in SYMS}
    days = trading_days(INTRADAY_DAY, row["d1"])
    # fill opens: make_minute encodes the minute in the price (px + (h*60+m)/1000); BYD fills 11:20
    fill = {s: 40.0 + i + (11 * 60 + (20 if s == "BYD" else 0)) / 1000.0 for i, s in enumerate(SYMS)}
    notional = {"MGM": 0.5, "WYNN": 0.5, "RRR": -0.5, "BYD": -0.5}   # dollar hedge, ratio 1
    gross = 0.0
    for s, n in notional.items():
        v = n
        for k, d in enumerate(days):
            if k == 0:
                r = sub[s].loc[d, "close"] / fill[s] - 1
            else:
                r = sub[s].loc[d, "adj_close"] / sub[s].loc[days[k - 1], "adj_close"] - 1
            gross += v * r
            v *= 1 + r
    assert math.isclose(row["gross_ret"], gross, rel_tol=1e-12, abs_tol=1e-15)


def test_rule1_crosscheck_ignores_leg_fill_mismatch_trades(daily):
    # bt_crosscheck must not compare a voided (leg_fill_mismatch) trade against backtrader.
    d = daily.loc[~((daily["ticker"] == "RRR") & (daily["date"] == pd.Timestamp("2024-03-06")))]
    trades = [one_trade(et("2024-03-05 17:00"), month="2024-01"),     # RRR gap -> voided
              one_trade(et("2024-03-11 17:00"), month="2024-02")]     # normal
    out = crosscheck_trades(trades, basket_legs(), d)
    assert out["n_trades"] == 1
    assert list(out["per_trade"]["signal_month"]) == ["2024-02"]
    assert out["max_abs_diff"] < 1e-9


# ---- Rule 2: the last valid minute before an early close; the table is authoritative ----------
def test_rule2_all_legs_fill_on_1259_bar_of_early_close_day(daily):
    d = pd.Timestamp("2024-12-24")
    res = run_trades([one_trade(et("2024-12-24 12:59"), month="2024-10", hold=1)], basket_legs(),
                     PriceStore(daily=daily, minute=all_minute([d, pd.Timestamp("2024-12-26")])), CostModel())
    row = res.trades.iloc[0]
    assert row["skipped_reason"] == "" and row["entry_ts"] == et("2024-12-24 12:59") and row["d0"] == d


def test_rule2_early_close_table_wins_even_if_library_disagrees(monkeypatch):
    # "Hard-coded" means the table wins: fake the library's close on a real early-close day to
    # 16:00 -- session_open_close must still say 13:00.
    day = "2024-11-29"
    sched = cal._get_schedule().copy()
    sched.loc[pd.Timestamp(day), "market_close"] = pd.Timestamp(f"{day} 16:00", tz=TZ).tz_convert("UTC")
    monkeypatch.setattr(cal, "_schedule", sched)
    assert session_open_close(day)[1] == et(f"{day} 13:00")


# ---- Rule 3: adversarial month labels -----------------------------------------------------------
def test_rule3_yoy_whole_missing_year_raises():
    idx = _months(12, "2019-01") + _months(12, "2021-01")   # all of 2020 missing
    with pytest.raises(ValueError):
        yoy(_series(idx))


@pytest.mark.parametrize("name,fn", FNS)
def test_rule3_numpy_and_pandas_string_labels_are_accepted(name, fn):
    idx = _months()
    for index in (pd.Index(np.array(idx)), pd.Index(idx, dtype=object), pd.Index(idx, dtype="string")):
        out = fn(pd.Series(np.arange(1.0, 41.0), index=index))
        assert len(out) == 40


# FIXED (round 4): signals._MONTH_RE is now [0-9]-only and applied with .fullmatch(), so a
# trailing newline ('2019-10\n') is no longer a valid month label.
def test_rule3_trailing_newline_duplicate_month_raises():
    idx = _months()
    dup = idx[:10] + [idx[9] + "\n"] + idx[10:]
    with pytest.raises(ValueError):
        expanding_z(pd.Series(np.arange(1.0, 42.0), index=pd.Index(dup, dtype=object)))


# FIXED (round 4): same fix as above -- [0-9] instead of \d rejects non-ASCII (e.g. fullwidth)
# digits, which would otherwise sort after every ASCII label and slip past the order check.
def test_rule3_non_ascii_digit_month_raises():
    idx = _months(30) + ["２０１８-01"]           # fullwidth "2018-01" after 2021-06
    with pytest.raises(ValueError):
        expanding_z(pd.Series(np.arange(1.0, 32.0), index=pd.Index(idx, dtype=object)))


# FIXED (round 4): expanding_z now validates exclude's own index as 'YYYY-MM' labels (an exclude on
# month-end dates / 'YYYY-MM-DD' strings / a RangeIndex used to reindex to all-NaN -> fillna(0) ->
# nothing excluded, silently). A partial cover of s's months is still allowed (round-2 test).
@pytest.mark.parametrize("ix", ["month_end", "ymd"])
def test_rule3_expanding_z_rejects_misaligned_exclude_index(ix):
    idx = _months(30)
    s = _series(idx)
    flags = [1.0 if i in (20, 21) else 0.0 for i in range(30)]
    other = (pd.date_range("2019-01-31", periods=30, freq="ME") if ix == "month_end" else [m + "-01" for m in idx])
    with pytest.raises(ValueError):
        expanding_z(s, min_periods=2, exclude=pd.Series(flags, index=other))


# ---- Rule 4: multi-symbol beta (every real beta hedge) vs naive; streaming NaN handling --------
@pytest.mark.parametrize("basket,hedge", [(["MGM", "WYNN"], ["RRR", "BYD"]), (["MGM", "WYNN"], ["SPY"]),
                                          (["MGM"], ["RRR", "BYD"])])
def test_rule4_engine_multi_symbol_beta_equals_naive(daily, basket, hedge):
    # Independent recomputation: equal-weight mean of each side's adj_close pct_change (skipping a
    # member with no bar that day), align, drop NaN, last 252 rows strictly before d,
    # statistics.covariance / statistics.variance. WYNN has two missing days to stress alignment.
    d_ = daily.loc[~((daily["ticker"] == "WYNN") & (daily["date"].isin(pd.to_datetime(["2024-02-01", "2024-08-15"]))))]
    ps = PriceStore(daily=d_, minute={})

    def ew(syms):
        cols = [d_.loc[d_["ticker"] == s].set_index("date")["adj_close"].sort_index().pct_change() for s in syms]
        return pd.concat(cols, axis=1, sort=True).mean(axis=1)
    both = pd.concat([ew(basket), ew(hedge)], axis=1, keys=["y", "x"], sort=True).dropna()
    rng = np.random.default_rng(21)
    sess = trading_days("2023-01-10", "2024-12-31")
    for d in list(sess[rng.integers(0, len(sess), 80)]) + [pd.Timestamp("2024-02-01"), pd.Timestamp("2024-08-15")]:
        got = engine_mod._basket_hedge_beta(ps, basket, hedge, d)
        assert _close(got, _naive_beta(both, d, 252)), (d, got)


# FIXED (round 4): RunningWindow.push keeps a NaN/inf as a row of the window but never adds it to
# the running sums or the valid count (same rule as _RollingPrefix), so mean/std stay finite and
# the window is back to normal once that row is evicted.
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_rule4_running_window_recovers_after_non_finite_value_is_evicted(bad):
    w = RunningWindow(3)
    for i, v in enumerate([1.0, bad, 2.0, 3.0, 4.0, 5.0]):
        try:
            w.push(i, v)
        except ValueError:
            assert not np.isfinite(v), "only a non-finite value may be rejected"
    # current window = the last 3 finite pushes [3, 4, 5]
    assert abs(w.mean - 4.0) <= TOL and abs(w.std() - 1.0) <= TOL


# ---- Rule 5: non-finite and non-numeric weights; real sleeve generators -----------------------
@pytest.mark.parametrize("w", [float("nan"), float("inf"), -float("inf"), np.float64("nan")])
def test_rule5_non_finite_weight_is_skipped_before_any_price_lookup(w):
    res = run_trades([one_trade(INTRADAY_INFO, weight=w)], basket_legs(), _ExplodingStore(), CostModel())
    assert_voided(res, reason="zero_weight")


@pytest.mark.parametrize("w", [None, "0", "1.0"])
def test_rule5_non_numeric_weight_fails_loudly_not_silently_trades(w):
    with pytest.raises((TypeError, ValueError)):
        run_trades([one_trade(INTRADAY_INFO, weight=w)], basket_legs(), _ExplodingStore(), CostModel())


def test_rule5_real_sleeve_generators_emit_no_zero_or_non_finite_weights():
    # Spec item 5: "Sleeve generators must not emit weight-0 trades" (on the real model_data.csv).
    if not (ROOT / "data" / "model_data.csv").exists():
        pytest.skip("data/model_data.csv not present")
    from src.lib import sleeves
    out = sleeves.build_all_sleeves(sleeves.load_model_data())
    by_key = out[0] if isinstance(out, tuple) else out
    weights = [t.weight for ts in by_key.values() for t in ts]
    assert weights, "expected some planned trades"
    assert all(w != 0 and np.isfinite(w) for w in weights)


# ---- Docs / spec note requirement ---------------------------------------------------------------
def test_owner_decisions_are_recorded_in_spec_docs_and_decisions():
    spec = (ROOT / "notes" / "ENGINE_SPEC.md").read_text(encoding="utf-8")
    eng = (ROOT / "docs" / "engine.md").read_text(encoding="utf-8")
    dec = (ROOT / "docs" / "DECISIONS.md").read_text(encoding="utf-8")
    notes = spec[spec.index("# Implementation notes (owner decisions)"):]
    for n in range(1, 7):   # items 1-6 (6 = dev/holdout boundary) each have an implementation note
        assert re.search(rf"^{n}\. \*\*", notes, re.M), f"implementation note {n} missing"
    assert "if its 0 weight why is it a trade" in spec          # owner's verbatim words kept
    for word in ("leg_fill_mismatch", "zero_weight", "OrderedDict", "ValueError", "13:00"):
        assert word in eng, f"docs/engine.md should explain {word}"
    assert "leg_fill_mismatch" in dec and "zero_weight" in dec and "OrderedDict" in dec


# =================================================================================================
# ROUND-3 TESTER ADDITIONS (owner_rules lens, after the round-4 engine fix pass)
# Same convention as above: a bug src/lib still has is marked xfail(strict=True) with the reason
# that was reported, so the fix turns it into an XPASS failure and the marker must come off.
# =================================================================================================

# ---- Rule 1: mixed fill availability, property-style -------------------------------------------
@pytest.mark.parametrize("seed", range(12))
def test_rule1_random_per_leg_gaps_void_iff_some_leg_cannot_fill_within_30min(daily, seed):
    # Each of the 4 legs gets a random "first bar after info" delay (0..60 min). The owner rule:
    # the trade goes through (all "1m", same session) iff EVERY leg has a bar <= 30 min after the
    # info time; one leg past 30 min -> the whole trade is skipped with leg_fill_mismatch.
    rng = np.random.default_rng(100 + seed)
    delays = {s: int(rng.choice([0, 1, 7, 29, 30, 31, 45, 60])) for s in ["MGM", "WYNN", "RRR", "BYD"]}
    drop_for = {s: [(INTRADAY_DAY, "11:00", f"11:{g:02d}" if g < 60 else "12:00")]
                for s, g in delays.items() if g > 0}
    minute = all_minute([INTRADAY_DAY, pd.Timestamp("2024-03-06")], drop_for=drop_for)
    res = run_trades([one_trade(INTRADAY_INFO)], basket_legs(), PriceStore(daily=daily, minute=minute), CostModel())
    if all(g <= 30 for g in delays.values()):
        row = res.trades.iloc[0]
        assert row["skipped_reason"] == "", delays
        assert row["d0"] == INTRADAY_DAY and row["fill_source"] == "1m", delays
    else:
        assert_voided(res)


def test_rule1_leg_with_no_bars_left_in_session_voids(daily):
    # Info 15:45; BYD prints nothing from 15:45 to the close -> BYD can't fill intraday today (its
    # next bar is tomorrow's 09:30, far beyond 30 min) -> the other legs' 15:45 fills don't count.
    nxt = pd.Timestamp("2024-03-06")
    minute = all_minute([INTRADAY_DAY, nxt], drop_for={"BYD": [(INTRADAY_DAY, "15:45", "16:00")]})
    res = run_trades([one_trade(et("2024-03-05 15:45"))], basket_legs(),
                     PriceStore(daily=daily, minute=minute), CostModel())
    assert_voided(res)


@pytest.mark.parametrize("missing", [None, "RRR"])
def test_rule1_utc_info_ts_gives_identical_result_to_et(daily, missing):
    # 16:00 UTC == 11:00 ET (EST in March 2024). Same instant -> same decision and same numbers.
    syms = [s for s in SYMS if s != missing]
    minute = all_minute([INTRADAY_DAY], syms=syms)
    a = run_trades([one_trade(INTRADAY_INFO)], basket_legs(), PriceStore(daily=daily, minute=minute), CostModel())
    b = run_trades([one_trade(pd.Timestamp("2024-03-05 16:00", tz="UTC"))], basket_legs(),
                   PriceStore(daily=daily, minute=minute), CostModel())
    cols = [c for c in a.trades.columns if c != "info_ts"]
    pd.testing.assert_frame_equal(a.trades[cols], b.trades[cols])
    pd.testing.assert_frame_equal(a.daily, b.daily)
    if missing:
        assert_voided(b)


def test_rule1_filtered_out_anchor_with_no_data_is_irrelevant(daily):
    # MGM (normally the anchor) has no minute data, but it is filtered out of the universe ->
    # not a leg; WYNN becomes the anchor and every remaining leg fills intraday together.
    minute = all_minute([INTRADAY_DAY], syms=["WYNN", "RRR", "BYD"])
    uf = lambda s, d: s != "MGM"  # noqa: E731
    res = run_trades([one_trade(INTRADAY_INFO)], basket_legs(uf=uf), PriceStore(daily=daily, minute=minute), CostModel())
    row = res.trades.iloc[0]
    assert row["skipped_reason"] == "" and row["fill_source"] == "1m" and row["d0"] == INTRADAY_DAY


def test_rule1_cost_window_ends_strictly_before_shared_d0(daily):
    # Rule 1 + 4: sigma/ADV (which drive the impact cost) use data strictly before d0. Scramble
    # every price and volume on/after d0 -> P&L changes, but cost_ret must not move at all
    # (dollar hedge -> leg notionals don't depend on prices either).
    info, d0 = et("2024-06-10 17:00"), pd.Timestamp("2024-06-11")
    base = run_trades([one_trade(info)], basket_legs(), PriceStore(daily=daily, minute={}), CostModel())
    scr = daily.copy()
    m = (scr["date"] >= d0).to_numpy()
    rng = np.random.default_rng(9)
    for c in ("open", "high", "low", "close", "adj_close", "volume", "dollar_volume"):
        scr.loc[m, c] = scr.loc[m, c].to_numpy() * rng.uniform(0.3, 3.0, int(m.sum()))
    after = run_trades([one_trade(info)], basket_legs(), PriceStore(daily=scr, minute={}), CostModel())
    assert base.trades.iloc[0]["d0"] == d0 and base.trades.iloc[0]["cost_ret"] < 0
    assert base.trades.iloc[0]["cost_ret"] == after.trades.iloc[0]["cost_ret"]
    assert base.trades.iloc[0]["gross_ret"] != after.trades.iloc[0]["gross_ret"]


# ---- Rule 2: early-close bars ------------------------------------------------------------------
@pytest.mark.parametrize("day,nextday", [("2024-11-29", "2024-12-02"), ("2023-07-03", "2023-07-05"),
                                         ("2019-12-24", "2019-12-26")])
def test_rule2_all_legs_only_post_close_bars_fall_back_together_to_next_session(day, nextday):
    # Every leg has a hole 12:45-13:00 and clock-flagged rth=True bars 13:00-15:59 (post-close
    # prints). Info 12:45 -> no leg may fill on a 13:xx bar; every leg falls back to the NEXT
    # session's daily open together (same session + same rule) -> the trade goes through there.
    d, n = pd.Timestamp(day), pd.Timestamp(nextday)
    dly = make_daily(start=str((d - pd.Timedelta(days=400)).date()), end=str((n + pd.Timedelta(days=30)).date()))
    minute = {s: make_minute([d], px=40.0 + i, drop=[(d, "12:45", "13:00")]) for i, s in enumerate(SYMS)}
    res = run_trades([one_trade(et(f"{day} 12:45"), hold=1)], basket_legs(), PriceStore(daily=dly, minute=minute), CostModel())
    row = res.trades.iloc[0]
    assert row["skipped_reason"] == ""
    assert row["fill_source"] == "daily_open" and row["d0"] == n
    assert row["entry_ts"] == et(f"{nextday} 09:30")


def test_rule2_utc_info_after_early_close_rolls_to_next_session(daily):
    # 18:30 UTC on 2024-11-29 == 13:30 ET, i.e. after that day's 13:00 early close.
    d, n = pd.Timestamp("2024-11-29"), pd.Timestamp("2024-12-02")
    res = run_trades([one_trade(pd.Timestamp("2024-11-29 18:30", tz="UTC"), month="2024-09")], basket_legs(),
                     PriceStore(daily=daily, minute=all_minute([d, n])), CostModel())
    row = res.trades.iloc[0]
    assert row["skipped_reason"] == "" and row["entry_ts"] == et("2024-12-02 09:30") and row["d0"] == n


def test_rule2_early_close_entry_never_at_or_after_1300_on_any_table_day():
    # Every hard-coded early-close day: info 12:59:30 with clock-flagged bars through 15:59 -> the
    # first bar >= target is 13:00 (post-close) -> must never be returned as a fill.
    for day in sorted(cal.EARLY_CLOSES):
        d = pd.Timestamp(day)
        ps = PriceStore(daily=make_daily(start=day, end=str((d + pd.Timedelta(days=10)).date()), syms=["MGM"]),
                        minute={"MGM": make_minute([d])})
        _px, fts, _src = ps.entry_price("MGM", et(f"{day} 12:59:30"))
        assert fts.date() != d.date() or fts < et(f"{day} 13:00"), (day, fts)


# ---- Rule 3: more unparseable / adversarial labels ----------------------------------------------
@pytest.mark.parametrize("name,fn", FNS)
@pytest.mark.parametrize("bad_label", ["2020‐01", "2020－01", b"2020-01", pd.NA, float("nan"),
                                       "2020-01\t", "​2020-01", "2020-1O"])
def test_rule3_more_unparseable_month_labels_raise(name, fn, bad_label):
    idx = _months()
    idx = idx[:15] + [bad_label] + idx[16:]
    with pytest.raises(ValueError):
        fn(pd.Series(np.arange(len(idx), dtype=float) + 1.0, index=pd.Index(idx, dtype=object)))


def test_rule3_yoy_gap_across_year_boundary_raises_but_rollover_is_fine():
    ok = _months(30, "2019-06")                       # crosses 2019-12 -> 2020-01 normally
    assert len(yoy(_series(ok))) == 30
    gap = [m for m in ok if m != "2020-01"]           # Dec -> Feb across the year boundary
    with pytest.raises(ValueError):
        yoy(_series(gap))


@pytest.mark.parametrize("kind", ["shuffled", "duplicate", "rangeindex"])
def test_rule3_expanding_z_bad_exclude_index_raises(kind):
    idx = _months(30)
    s = _series(idx)
    flags = pd.Series([1.0 if i in (20, 21) else 0.0 for i in range(30)], index=idx)
    if kind == "shuffled":
        bad = flags.iloc[list(np.random.default_rng(0).permutation(30))]
    elif kind == "duplicate":
        bad = pd.concat([flags.iloc[:10], flags.iloc[9:10], flags.iloc[10:]])
    else:
        bad = flags.reset_index(drop=True)
    with pytest.raises(ValueError):
        expanding_z(s, min_periods=2, exclude=bad)


def test_rule3_expanding_z_equals_naive_on_random_data_with_exclusions():
    # The monthly helper's own running sums vs. a straight recomputation of "history strictly
    # before t, excluded months skipped".
    idx = _months(120, "2010-01")
    rng = np.random.default_rng(4)
    s = pd.Series(rng.normal(100, 10, 120), index=idx)
    s.iloc[rng.integers(0, 120, 6)] = np.nan
    ex = pd.Series((rng.random(120) < 0.1).astype(float), index=idx)
    z = expanding_z(s, min_periods=12, exclude=ex)
    for t in range(120):
        hist = [s.iloc[k] for k in range(t) if ex.iloc[k] == 0 and not pd.isna(s.iloc[k])]
        if len(hist) < 12 or pd.isna(s.iloc[t]):
            assert pd.isna(z.iloc[t]), t
            continue
        exp = (s.iloc[t] - statistics.fmean(hist)) / statistics.stdev(hist)
        assert abs(z.iloc[t] - exp) <= 1e-9, (t, z.iloc[t], exp)


# ---- Rule 4: non-finite values, outliers, long realistic histories -----------------------------
def test_rule4_running_window_equals_naive_with_random_nan_and_inf():
    rng = np.random.default_rng(31)
    vals = rng.normal(5e-4, 0.02, 20_000)
    bad = rng.random(len(vals))
    vals[bad < 0.03] = np.nan
    vals[(bad >= 0.03) & (bad < 0.04)] = np.inf
    vals[(bad >= 0.04) & (bad < 0.05)] = -np.inf
    w = RunningWindow(60)
    for i, v in enumerate(vals):
        w.push(i, v)
        if i % 97 == 0 or i == len(vals) - 1:
            win = [x for x in vals[max(0, i - 59): i + 1] if np.isfinite(x)]
            assert len(w) == min(i + 1, 60) and w.n_valid == len(win)
            assert _close(w.mean, statistics.fmean(win) if win else float("nan"))
            assert _close(w.std(), statistics.stdev(win) if len(win) >= 2 else float("nan"))


def test_rule4_prefix_window_with_inf_equals_naive():
    rng = np.random.default_rng(32)
    n = 2000
    dates = pd.bdate_range("2012-01-02", periods=n)
    r = rng.normal(4e-4, 0.02, n)
    r[rng.random(n) < 0.02] = np.inf
    r[rng.random(n) < 0.02] = -np.inf
    r[rng.random(n) < 0.02] = np.nan
    rp = _RollingPrefix(dates, r)
    sr = pd.Series(np.where(np.isfinite(r), r, np.nan), index=dates)
    for d in dates[rng.integers(0, n, 300)]:
        for L in (5, 16, 17, 60):
            m, s, k = rp.window(d, L)
            em, es, ek = _naive_window(sr, d, L)
            assert k == ek and _close(m, em) and _close(s, es), (d, L)


def test_rule4_cov_beta_equals_naive_on_realistic_length_history():
    # ~40 years of daily sessions (10k rows): longer than any real file; engine lookback 252 and
    # the short-window region just above the direct-sum cut-off (17-30 rows).
    rng = np.random.default_rng(33)
    n = 10_000
    dates = pd.bdate_range("1985-01-01", periods=n)
    x = rng.normal(3e-4, 0.012, n)
    y = 1.3 * x + rng.normal(0, 0.01, n)
    rc = _RollingCov(pd.Series(y, index=dates), pd.Series(x, index=dates))
    both = pd.DataFrame({"y": y, "x": x}, index=dates)
    for d in dates[rng.integers(300, n, 150)]:
        for L in (17, 30, 252):
            assert _close(rc.beta(d, L), _naive_beta(both, d, L)), (d, L)


# FIXED (round 5): RunningWindow used to keep ONE-PASS running sums (sum, sum of squares) that were
# never re-anchored, so a single large value permanently lost the low-order bits of _sumsq and
# std() stayed wrong for the rest of the stream after it was evicted (measured: 1e2 -> 2e-12,
# 1e4 -> 6e-9, 1e6 -> 2.9e-4, 1e8 -> 7e-3 = 35% of a 0.02 sigma). The sums are now measured from an
# anchor near the window mean and recomputed from the stored values every `maxlen` pushes AND the
# moment an evicted value turns out to have carried most of the squared sum (amortized O(1)); see
# src/lib/rolling.py (third rule in the module docstring) and tests/test_lib_rolling.py for the
# every-tick and price-level versions of this check.
@pytest.mark.parametrize("outlier", [1e2, 1e4, 1e6, 1e8])
def test_rule4_running_window_equals_naive_after_outlier_is_evicted(outlier):
    rng = np.random.default_rng(34)
    vals = list(rng.normal(5e-4, 0.02, 400))
    vals[10] = outlier                       # e.g. a bad tick; gone from the window after 60 more pushes
    w = RunningWindow(60)
    for i, v in enumerate(vals):
        w.push(i, v)
    win = vals[-60:]
    assert abs(w.mean - statistics.fmean(win)) <= TOL
    assert abs(w.std() - statistics.stdev(win)) <= TOL


def test_rule4_running_window_query_time_is_independent_of_stream_length():
    # push + mean/std on a window that has already seen 1k vs 200k values: same per-tick cost.
    def make(n):
        vals = np.random.default_rng(2).normal(0, 0.02, n + N_Q).tolist()
        w = RunningWindow(60)
        for i, v in enumerate(vals[:n]):
            w.push(i, v)

        def run():
            ww = RunningWindow(60)
            ww._data, ww._n_valid, ww._sum, ww._sumsq = OrderedDict(w._data), w._n_valid, w._sum, w._sumsq
            t0 = time.perf_counter()
            for i, v in enumerate(vals[n:], start=n):
                ww.push(i, v)
                _ = ww.mean, ww.std()
            return time.perf_counter() - t0
        return run
    small = min(make(1_000)() for _ in range(3))
    big = min(make(200_000)() for _ in range(3))
    assert big / small < MAX_RATIO, f"{small:.4f}s vs {big:.4f}s"


# ---- Rule 5: weight 0 -------------------------------------------------------------------------
def test_rule5_all_zero_weight_trades_never_reach_crosscheck_comparison(daily):
    trades = [one_trade(et("2024-03-11 17:00"), weight=0.0, month="2024-01"),
              one_trade(et("2024-03-12 17:00"), weight=-0.0, month="2024-02")]
    out = crosscheck_trades(trades, basket_legs(), daily)
    assert out["n_trades"] == 0 and out["n_legs"] == 0


@pytest.mark.parametrize("mode", ["dollar", "beta", "none"])
def test_rule5_zero_weight_skipped_for_every_hedge_mode(mode):
    res = run_trades([one_trade(INTRADAY_INFO, weight=0.0)], basket_legs(mode=mode), _ExplodingStore(), CostModel())
    assert_voided(res, reason="zero_weight")


# ---- Docs / spec note requirement (rule 2's "make a note into that") ---------------------------
def test_rule2_note_is_captured_in_spec_implementation_notes_and_decisions():
    spec = (ROOT / "notes" / "ENGINE_SPEC.md").read_text(encoding="utf-8")
    dec = (ROOT / "docs" / "DECISIONS.md").read_text(encoding="utf-8")
    notes = spec[spec.index("# Implementation notes (owner decisions)"):]
    note2 = notes[notes.index("2. **Hard-coded"):notes.index("3. **Month-order")]
    for word in ("EARLY_CLOSES", "13:00", "rth", "pandas_market_calendars"):
        assert word in note2, f"implementation note 2 should mention {word}"
    d19 = next(line for line in dec.splitlines() if line.startswith("| D19 "))
    assert "13:00" in d19 and "rth" in d19 and "calendar.py" in d19


# =================================================================================================
# ROUND-4 TESTER ADDITIONS (owner_rules lens, after the round-5 fix pass)
# Same convention: a bug src/lib still has is marked xfail(strict=True) with the reason reported,
# so a fix turns it into an XPASS failure and the marker must come off.
# =================================================================================================
def _running_window_worst_error(vals, L=60, only_small=True):
    """Push `vals` one at a time; after EVERY push compare mean/std to an exact from-scratch
    recomputation (statistics module) of the last L finite values. With only_small=True, ticks
    whose window still holds a big value are skipped (no float64 can be within 1e-12 absolute of
    a ~1e4 std while the big values are still inside). Returns (worst error, tick)."""
    w = RunningWindow(L)
    worst = (0.0, None)
    for i, v in enumerate(vals):
        w.push(i, v)
        win = [x for x in vals[max(0, i - L + 1): i + 1] if np.isfinite(x)]
        if len(win) < 2 or (only_small and max(abs(x) for x in win) >= 1.0):
            continue
        err = max(abs(w.mean - statistics.fmean(win)), abs(w.std() - statistics.stdev(win)))
        if err > worst[0]:
            worst = (err, i)
    return worst


# Rule 4b. FIXED (round 6): RunningWindow no longer approximates anything. The round-5 design
# re-summed when ONE evicted value held most of the squared sum, and every `maxlen` pushes; a BURST
# of bad ticks defeated both (if the periodic re-sum landed while the burst was inside, the anchor K
# jumped to ~burst_size*outlier/60; when the burst left, each evicted value was close to K, so no
# re-sum fired, while the small values left in the window were all ~K away from it -> the "sum of
# squares minus sum^2/n" cancellation was back, and std() stayed wrong until the next periodic
# re-sum). Measured then: 10 x 1e4 -> ~1e-7, 40 x 1e4 -> ~2e-6, 1e8 regime -> 0.72 absolute (36x a
# 0.02 sigma). Now the running sums are exact integers (every float is a whole number times
# 2**-1074, see src/lib/rolling.py), so mean/std are the correctly rounded exact answer at every
# tick; tests/test_lib_rolling.py checks that EXACT equality, this file keeps the 1e-12 bar.
@pytest.mark.parametrize("outlier", [1e4, 1e8])
def test_rule4_running_window_equals_naive_after_a_burst_of_outliers_leaves(outlier):
    worst = (0.0, None)
    for seed in range(3):
        for burst in (10, 40):
            for start in (10, 55, 100, 117):
                vals = list(np.random.default_rng(seed).normal(5e-4, 0.02, 400))
                vals[start:start + burst] = [outlier] * burst
                worst = max(worst, _running_window_worst_error(vals), key=lambda t: t[0])
    assert worst[0] <= TOL, worst


# FIXED (round 6): same exact-integer design -- a level regime (prices pushed instead of returns)
# leaves no stale anchor behind because there is no anchor.
@pytest.mark.parametrize("level", [1e2, 1e4, 1e8])
def test_rule4_running_window_equals_naive_after_a_level_regime_change(level):
    rng = np.random.default_rng(7)
    vals = list(level + rng.normal(0, 1, 90)) + list(rng.normal(5e-4, 0.02, 300))   # 90 = 60 + 30
    assert _running_window_worst_error(vals)[0] <= TOL


# FIXED (round 6). Under the round-5 design the anchor K was 0 until the FIRST periodic re-sum, so
# the first window of a price-LEVEL stream got the classic cancellation (~100-level prices ->
# 3e-12, ~1000-level -> 3e-10) even though the round-5 notes called the price-level issue closed.
# Exact integer sums have no warm-up: the first push is as exact as the millionth.
def test_rule4_running_window_first_window_of_price_levels_equals_naive():
    rng = np.random.default_rng(8)
    vals = list(1000.0 + rng.normal(0, 1, 59))          # fewer than maxlen pushes: no re-sum yet
    assert _running_window_worst_error(vals, only_small=False)[0] <= TOL


# Rule 4a. The batch structures must equal the exact recomputation for EVERY query date, including
# right after a BLOCK of outliers (the case RunningWindow misses above), off-session query times
# (the searchsorted path) and dates past the end of the history, at chunk-boundary lookbacks.
def test_rule4_prefix_window_exact_after_outlier_blocks_and_off_session_queries():
    rng = np.random.default_rng(41)
    n = 700
    dates = pd.bdate_range("2010-01-04", periods=n)
    r = rng.normal(5e-4, 0.02, n)
    r[100:160] = 1e8                                    # a whole window of bad values
    r[300:330] = -1e6
    r[450] = np.nan
    r[451:455] = np.inf
    rp = _RollingPrefix(dates, r)
    sr = pd.Series(np.where(np.isfinite(r), r, np.nan), index=dates)
    worst = 0.0
    for i in range(n + 3):
        d = dates[i] if i < n else dates[-1] + pd.Timedelta(days=i - n + 1)
        for q in (d, d + pd.Timedelta(hours=5)):        # a session date, and a time inside it
            for L in (1, 2, 16, 17, 32, 33, 60, 252):
                m, s, k = rp.window(q, L)
                win = sr[sr.index < q].tail(L).dropna().tolist()
                assert k == len(win), (q, L)
                if len(win) >= 2 and max(abs(x) for x in win) < 1.0:
                    worst = max(worst, abs(m - statistics.fmean(win)), abs(s - statistics.stdev(win)))
    assert worst <= TOL, worst


def test_rule4_cov_beta_exact_after_outlier_blocks_on_either_side():
    from fractions import Fraction
    rng = np.random.default_rng(42)
    n = 600
    dates = pd.bdate_range("2010-01-04", periods=n)
    x = rng.normal(3e-4, 0.012, n)
    y = 1.3 * x + rng.normal(0, 0.01, n)
    x[100:160] = 1e6
    y[300:320] = 1e8
    rc = _RollingCov(pd.Series(y, index=dates), pd.Series(x, index=dates))
    for i in range(0, n, 3):
        for L in (17, 33, 60, 252):
            lo = max(0, i - L)
            xs, ys = x[lo:i], y[lo:i]
            if len(xs) < 2 or max(np.abs(xs).max(), np.abs(ys).max()) >= 1.0:
                continue
            fx, fy = [Fraction(v) for v in xs], [Fraction(v) for v in ys]     # exact arithmetic
            mx, my = sum(fx) / len(fx), sum(fy) / len(fy)
            exact = float(sum((a - mx) * (b - my) for a, b in zip(fx, fy)) / sum((a - mx) ** 2 for a in fx))
            assert abs(rc.beta(dates[i], L) - exact) <= TOL, (i, L)


# Rule 4b, O(1) side (round 6): there is no re-sum any more -- the integer sums are exact at every
# tick, so there is nothing to amortize and no trigger that a GARCH-like decaying volatility spike
# could fool. Checked here: bit-exact sums at every one of 6000 ticks, and the integers never grow
# past the fixed bound set by the float range (a value's whole number has <= 1024 + 1074 bits, its
# square twice that, a window of 60 adds 6 more), which is what keeps every push O(1).
def test_rule4_running_window_sums_are_exact_integers_through_a_decaying_vol_spike():
    from fractions import Fraction

    from src.lib.rolling import _exact_int
    rng = np.random.default_rng(43)
    vol = np.array([0.02 * (1 + 50 * 0.8 ** (i % 300)) for i in range(6000)])
    vals = list(rng.normal(0, 1, 6000) * vol)
    w = RunningWindow(60)
    assert not hasattr(w, "_resum") and not hasattr(w, "_shift")   # no re-sum, no anchor
    for i, v in enumerate(vals):
        w.push(i, v)
        win = vals[max(0, i - 59): i + 1]
        assert w._sum == sum(_exact_int(x) for x in win), i
        assert w._sumsq == sum(_exact_int(x) ** 2 for x in win), i
        if i % 7 == 0:
            assert w.mean == float(sum(Fraction(x) for x in win) / len(win)), i
            if len(win) >= 2:
                assert w.std() == statistics.stdev(win), i
        assert abs(w._sum).bit_length() <= 1024 + 1074 + 6
        assert abs(w._sumsq).bit_length() <= 2 * (1024 + 1074) + 6


# =================================================================================================
# ROUND-6 FIX PASS -- owner decision #1's default ("trade doesn't go thru") applied to MISSING price
# data; item 6 extended to every leg's fill; BacktestResult.skip_counts.
# A trade the store cannot price is skipped with a clear reason and the run carries on, instead of
# one KeyError/ValueError killing every other trade in the list.
# =================================================================================================
def _r6_legs():
    return LegSpec(long_basket=["MGM", "WYNN"], hedge=["RRR"], hedge_mode="dollar")


def _without(daily, sym, cond):
    """daily minus the rows of `sym` for which cond(date-Series) is True."""
    drop = (daily["ticker"] == sym) & cond(daily["date"])
    return daily.loc[~drop]


def test_round6_symbol_whose_data_ends_before_the_fill_is_skipped_not_raised(daily):
    # RRR's daily data stops at 2024-06-28; the second trade's fill session is 2024-07-11.
    cut = _without(daily, "RRR", lambda d: d > pd.Timestamp("2024-06-28"))
    ps = PriceStore(daily=cut, minute={})
    ok = one_trade(et("2024-03-11 17:00"), month="2024-01")
    bad = one_trade(et("2024-07-10 17:00"), month="2024-05")
    res = run_trades([ok, bad], _r6_legs(), ps, CostModel())
    t = res.trades.set_index("signal_month")
    assert t.loc["2024-05", "skipped_reason"] == "missing_price_data"
    assert pd.isna(t.loc["2024-05", "d0"]) and pd.isna(t.loc["2024-05", "entry_ts"])   # no fill info kept
    assert pd.isna(t.loc["2024-05", "gross_ret"]) and pd.isna(t.loc["2024-05", "cost_ret"])
    assert t.loc["2024-01", "skipped_reason"] == ""
    alone = run_trades([ok], _r6_legs(), ps, CostModel())        # the other trade is untouched
    pd.testing.assert_frame_equal(res.daily, alone.daily, check_exact=True)
    assert res.skip_counts == {"missing_price_data": 1} and alone.skip_counts == {}


def test_round6_symbol_unknown_to_the_store_is_skipped_not_raised(daily):
    legs = LegSpec(long_basket=["MGM"], hedge=["ZZZ"], hedge_mode="dollar")       # ZZZ: no data at all
    res = run_trades([one_trade(et("2024-03-11 17:00"))], legs, PriceStore(daily=daily, minute={}), CostModel())
    assert_voided(res, reason="missing_price_data")


def test_round6_hole_inside_the_holding_window_voids_the_trade_with_no_partial_pnl(daily):
    # WYNN has no bar on 2024-03-13, inside a 03-12 .. 03-15 window. MGM is marked before WYNN, so
    # MGM's P&L already existed when WYNN failed -- none of it may reach the daily table.
    hole = _without(daily, "WYNN", lambda d: d == pd.Timestamp("2024-03-13"))
    ps = PriceStore(daily=hole, minute={})
    res = run_trades([one_trade(et("2024-03-11 17:00"), hold=3)], _r6_legs(), ps, CostModel())   # 03-12 .. 03-15
    assert_voided(res, reason="missing_price_data")
    assert res.trades.iloc[0]["d0"] == pd.Timestamp("2024-03-12")           # the fill itself was fine
    # a trade whose window avoids the hole is untouched
    res2 = run_trades([one_trade(et("2024-03-14 17:00"), hold=3)], _r6_legs(), ps, CostModel())   # 03-15 .. 03-20
    assert res2.trades.iloc[0]["skipped_reason"] == "" and len(res2.daily) == 4 and res2.skip_counts == {}


def test_round6_exit_beyond_the_end_of_a_legs_data_gets_its_own_reason(daily):
    # The price file ends 2024-06-28; a trade filled 06-26 with a 5-session hold exits 07-03. (If only one leg's
    # data ends there, the trade is closed at its last bar: audit EA-3, tests/test_repair_engine_ledger.py.)
    cut = daily.loc[daily["date"] <= pd.Timestamp("2024-06-28")]
    ps = PriceStore(daily=cut, minute={})
    res = run_trades([one_trade(et("2024-06-25 17:00"), hold=5)], _r6_legs(), ps, CostModel())
    assert_voided(res, reason="exit_beyond_data")
    assert res.trades.iloc[0]["d0"] == pd.Timestamp("2024-06-26")
    assert res.trades.iloc[0]["d1"] == pd.Timestamp("2024-07-03")
    assert res.skip_counts == {"exit_beyond_data": 1}
    # the same trade on the full data completes normally
    full = run_trades([one_trade(et("2024-06-25 17:00"), hold=5)], _r6_legs(), PriceStore(daily=daily, minute={}), CostModel())
    assert full.trades.iloc[0]["skipped_reason"] == "" and len(full.daily) == 6


def test_round6_a_blank_bar_is_still_a_loud_error_not_a_skip(daily):
    # A bar that is PRESENT but NaN is broken data (round-4 rule), not a gap to step around.
    blank = daily.copy()
    blank.loc[(blank["ticker"] == "WYNN") & (blank["date"] == pd.Timestamp("2024-03-13")), "adj_close"] = np.nan
    with pytest.raises(ValueError, match="WYNN.*2024-03-13"):
        run_trades([one_trade(et("2024-03-11 17:00"), hold=3)], _r6_legs(), PriceStore(daily=blank, minute={}), CostModel())


def test_round6_a_leg_filling_after_dev_end_makes_the_trade_a_straddler(monkeypatch):
    # Data runs into 2025. RRR (hedge) has no bars on 12-30 and 12-31, so with the daily-open
    # fallback its fill rolls to 2025-01-02 while MGM/WYNN fill 12-30; with a 1-session hold the
    # anchor's own window (12-30 .. 12-31) is inside dev. The trade still straddles: a fill after
    # DEV_END is holdout-period information. The row carries only the anchor's (dev) dates.
    monkeypatch.delenv("RUN_HOLDOUT", raising=False)
    full = make_daily(end="2025-01-31")
    gap = _without(full, "RRR", lambda d: d.isin([pd.Timestamp("2024-12-30"), pd.Timestamp("2024-12-31")]))
    ps = PriceStore(daily=gap, minute={})
    res = run_trades([one_trade(et("2024-12-27 17:00"), hold=1, month="2024-11")], _r6_legs(), ps, CostModel(), sample="dev")
    assert_voided(res, reason="straddles_holdout")
    r = res.trades.iloc[0]
    assert r["d0"] == pd.Timestamp("2024-12-30") and r["d1"] == pd.Timestamp("2024-12-31")
    assert r["entry_ts"] < et("2025-01-01 00:00")
    # with the gap closed the very same trade is a clean dev trade
    clean = run_trades([one_trade(et("2024-12-27 17:00"), hold=1, month="2024-11")], _r6_legs(),
                       PriceStore(daily=full, minute={}), CostModel(), sample="dev")
    assert clean.trades.iloc[0]["skipped_reason"] == "" and clean.daily.index.max() == pd.Timestamp("2024-12-31")


def test_round6_dev_run_on_data_truncated_at_dev_end_never_crashes_on_a_gap(monkeypatch):
    # Same gap, but the file ends at DEV_END: RRR has no bar on/after its fill session at all.
    # A dev run must not crash, and gives the same row as with the prices of 2025 on the disk (test above).
    monkeypatch.delenv("RUN_HOLDOUT", raising=False)
    gap = _without(make_daily(), "RRR", lambda d: d >= pd.Timestamp("2024-12-30"))
    res = run_trades([one_trade(et("2024-12-27 17:00"), hold=1, month="2024-11")], _r6_legs(),
                     PriceStore(daily=gap, minute={}), CostModel(), sample="dev")
    assert_voided(res, reason="straddles_holdout")
    assert res.trades.iloc[0]["d0"] == pd.Timestamp("2024-12-30")


def test_round6_skip_counts_tallies_every_reason(daily):
    ps = PriceStore(daily=daily, minute={})
    trades = [one_trade(et("2024-03-11 17:00"), month="2024-01"),                                  # completes
              one_trade(et("2024-03-11 17:00"), weight=0.0, month="2024-02"),                      # zero_weight
              one_trade(et("2024-03-11 17:00"), weight=float("nan"), month="2024-03"),             # zero_weight
              Trade("T", "2024-04", et("2024-03-11 17:00"), ("close_on", "2024-03-12"), 1.0)]      # exit_before_entry
    res = run_trades(trades, _r6_legs(), ps, CostModel())
    assert res.skip_counts == {"zero_weight": 2, "exit_before_entry": 1}
    assert sum(res.skip_counts.values()) == (res.trades["skipped_reason"] != "").sum()
    assert run_trades([trades[0]], _r6_legs(), ps, CostModel()).skip_counts == {}
    assert engine_mod._empty_result().skip_counts == {}
