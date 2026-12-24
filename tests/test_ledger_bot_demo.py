"""
test_ledger_bot_demo.py -- tests for the bot_demo pass (the paper/live/replay hardening and the 2024
replay demo). Files under test: src/lib/ledger.py, src/bot/{strategy,paper_broker,run_bot,replay_report}.py.

What this file pins:
  A. the new quote helpers (`quote_with_ts`, `first_close_at_or_after`);
  B. ROUND-5 FINDING 1 -- a paper order never fills at a close that printed BEFORE the signal behind it
     (plan-level hold-back, broker-level `not_before`, data gaps, flips, sleeve B's 09:30 signals);
  C. ROUND-5 FINDING 2 -- a model-sized trade's weight is decided from the factors public at its own info_ts;
  D. ROUND-5 FINDING 3 -- a live attempt only plans (no broker, no ledger), and paper/live are LOCKED after
     the development sample (D37) while the replay refuses a window that ends after it (D20);
  E. the replay's owner-facing outputs (daily report, HTML report, CSV ledger with the positions history,
     summary JSON) on the synthetic world, and the engine -> ledger -> bot RECONCILIATION arithmetic;
  F. a hand-checked decomposition of the engine -> ledger gap against the REAL engine and ledger;
  F2. D48 forced exits ("open_on": the position is closed at the OPEN of its exit session): the live window, the engine ->
     ledger decomposition (hand-checked against the real engine) and a whole replay, each with a control that fails
     without the fix; plus the holdout gating of the replay (RUN_HOLDOUT, the sleeve wall, the 2026-09-30 limit);
  G. short REAL-data replays (2024-02..03 entry to exit; the March 2020 forced exit), skipped when the data files are
     not on this machine.

Everything except G is synthetic (hand-typed or seeded random prices); nothing here reads the 2025+ holdout.
"""
from __future__ import annotations

import json
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.config import TZ
from src.lib import calendar as cal
from src.lib import ledger as L
from src.lib.costs import CostModel
from src.lib.engine import LegSpec, Trade, run_trades
from src.lib.prices import PriceStore
from src.bot import replay_report as RR
from src.bot import run_bot
from src.bot import strategy as strat
from src.bot.paper_broker import PaperBroker
from tests.test_ledger_bot import (
    LINEAR, PAPER_COSTS, REPLAY_COSTS, SYMS, ZERO_CORP_ACTIONS, _synthetic_closes_for, _synthetic_model_data,
    _truncate, fake_run_trades, store, store_oc,
)

CREDS = {"WEBULL_APP_KEY": "k", "WEBULL_APP_SECRET": "s"}


def et(s):
    return pd.Timestamp(s, tz=TZ)


@pytest.fixture(autouse=True)
def _never_write_the_published_bot_folder(tmp_path, monkeypatch):
    """A replay call with no out_dir would write into results/bot/replay/ (the published demo). Point the default at a
    scratch folder so no test in this file can ever overwrite it."""
    monkeypatch.setattr(run_bot, "BOT_DIR", tmp_path / "default_bot_dir")


@pytest.fixture(scope="module")
def paper_world():
    """One lone sleeve-A trade at weight +1.5 (the same fixture the builder's paper tests use)."""
    md = _synthetic_model_data()
    hist = md["excess_natl"].iloc[:-1]
    md.loc[md.index[-1], "excess_natl"] = hist.mean() + 1.5 * hist.std(ddof=1)
    md.loc[md.index[-1], "longrange_excess_natl"] = md["longrange_excess_natl"].iloc[:-1].mean()
    md["hold_luck"] = 0.0
    tr = [t for t in strat.sleeves.build_sleeve_A(md) if t.signal_month == md["month"].iloc[-1]][0]
    return {"md": md, "closes": _synthetic_closes_for(md), "tr": tr}


# =================================================================================================
# A. quote helpers
# =================================================================================================
def test_first_close_at_or_after_is_the_first_close_that_printed_after_the_signal():
    # 17:00 on a session day: the same day's 16:00 close printed an hour BEFORE the signal -> next session
    assert L.first_close_at_or_after(et("2024-03-05 17:00")) == et("2024-03-06 16:00")
    # 09:30 (sleeve B's live signal): that day's own close is the first one after it
    assert L.first_close_at_or_after(et("2024-03-05 09:30")) == et("2024-03-05 16:00")
    assert L.first_close_at_or_after(et("2024-03-05 15:59")) == et("2024-03-05 16:00")
    assert L.first_close_at_or_after(et("2024-03-05 16:00")) == et("2024-03-05 16:00")      # "at" counts
    assert L.first_close_at_or_after(et("2024-03-05 16:01")) == et("2024-03-06 16:00")
    # Friday evening / a weekend: Monday's close
    assert L.first_close_at_or_after(et("2024-03-08 17:00")) == et("2024-03-11 16:00")
    assert L.first_close_at_or_after(et("2024-03-09 12:00")) == et("2024-03-11 16:00")
    # early close (day after Thanksgiving, 13:00): 12:59 -> that day; 13:01 -> next session's regular close
    assert L.first_close_at_or_after(et("2023-11-24 12:59")) == et("2023-11-24 13:00")
    assert L.first_close_at_or_after(et("2023-11-24 13:01")) == et("2023-11-27 16:00")
    assert L.first_close_at_or_after("2024-03-05 09:30") == et("2024-03-05 16:00")          # naive = ET wall time
    assert L.first_close_at_or_after(pd.Timestamp("2024-03-05 14:30", tz="UTC")) == et("2024-03-05 16:00")  # 09:30 ET


def test_quote_with_ts_returns_the_price_and_when_it_printed():
    d = pd.Timestamp
    prices = store({"MGM": {d("2023-11-21"): 10.0, d("2023-11-22"): 11.0, d("2023-11-27"): 99.0}})
    assert L.quote_with_ts(prices, "MGM", et("2023-11-22 10:00")) == (10.0, et("2023-11-21 16:00"))
    assert L.quote_with_ts(prices, "MGM", et("2023-11-22 17:00")) == (11.0, et("2023-11-22 16:00"))
    # steps back over the 11-24 gap (a 13:00 early close with no bar): the print time is the bar it really used
    assert L.quote_with_ts(prices, "MGM", et("2023-11-27 10:00")) == (11.0, et("2023-11-22 16:00"))
    for ts in ("2023-11-22 10:00", "2023-11-27 17:00", "2023-11-21 17:00"):
        assert L.quote_as_of(prices, "MGM", et(ts)) == L.quote_with_ts(prices, "MGM", et(ts))[0]
    with pytest.raises(ValueError):
        L.quote_with_ts(prices, "MGM", et("2023-11-21 10:00"), max_back=2)


# =================================================================================================
# B. paper orders never use a price printed before the signal
# =================================================================================================
def test_plan_targets_holds_a_trade_back_until_a_close_after_its_signal_has_printed(paper_world):
    md, closes, tr = paper_world["md"], paper_world["closes"], paper_world["tr"]
    d_in = pd.Timestamp(tr.meta["entry_session"])
    prev = cal.prev_trading_day(d_in)
    first_print = cal.session_open_close(d_in)[1]
    assert tr.info_ts > cal.session_open_close(prev)[1], "fixture: sleeve A's signal is public AFTER the previous close"

    morning = strat.plan_targets(et(f"{d_in.date()} 10:00"), {"model_data": md, "prices": _truncate(closes, prev)})
    row = [r for r in morning["trades"] if (r["sleeve"], r["signal_month"]) == (tr.sleeve, tr.signal_month)][0]
    assert row["executable"] and row["priced"] is False and row["first_print"] == first_print
    assert morning["targets"], "the strategy still WANTS the trade (it is only held back)"
    assert morning["fillable_targets"] == {} and morning["fillable_notionals"] == {}
    assert morning["floors"] and all(v == tr.info_ts for v in morning["floors"].values())

    evening = strat.plan_targets(et(f"{d_in.date()} 17:00"), {"model_data": md, "prices": _truncate(closes, d_in)})
    row = [r for r in evening["trades"] if (r["sleeve"], r["signal_month"]) == (tr.sleeve, tr.signal_month)][0]
    assert row["priced"] is True
    assert evening["fillable_targets"] == evening["targets"] == morning["targets"]      # same shares, sized at info_ts
    assert evening["fillable_notionals"] == evening["notionals"]


def test_sleeve_b_live_signal_at_0930_waits_for_that_days_own_close():
    """Sleeve B (live) is public at 09:30 on its entry session: the previous close predates it, so a 10:00
    run holds it back, and the first close after it is the SAME day's 16:00 close (the 17:00 run)."""
    md = _synthetic_model_data()
    closes = _synthetic_closes_for(md)
    tr = strat.sleeves.build_sleeve_B(md, version="live")[-1]
    day = pd.Timestamp(tr.meta["entry_session"])
    prev = cal.prev_trading_day(day)
    assert tr.info_ts == et(f"{day.date()} 09:30")
    morning = strat.plan_targets(et(f"{day.date()} 10:00"), {"model_data": md, "prices": _truncate(closes, prev)})
    row = [r for r in morning["trades"] if (r["sleeve"], r["signal_month"]) == (tr.sleeve, tr.signal_month)][0]
    assert row["priced"] is False and row["first_print"] == cal.session_open_close(day)[1]
    evening = strat.plan_targets(et(f"{day.date()} 17:00"), {"model_data": md, "prices": _truncate(closes, day)})
    row = [r for r in evening["trades"] if (r["sleeve"], r["signal_month"]) == (tr.sleeve, tr.signal_month)][0]
    assert row["priced"] is True


BARS = {"2024-03-04": (40.6, 41.0), "2024-03-05": (41.2, 43.0), "2024-03-06": (43.5, 44.0)}


def test_broker_not_before_holds_back_only_orders_that_open_or_add(tmp_path):
    """`not_before` = the moment of the signal. 03-04's close printed 16:00; a signal at 17:00 is newer."""
    b = PaperBroker(store_oc({"MGM": BARS}), CostModel.zero(), out_dir=tmp_path, corporate_actions=ZERO_CORP_ACTIONS)
    floor = {"MGM": et("2024-03-04 17:00")}
    now = et("2024-03-05 10:00")                                  # the last close on file is 03-04's (16:00)
    held = b.rebalance(now, {"MGM": 100}, price_mode="quote", not_before=floor)
    assert len(held) == 0 and b.current_shares() == {}
    assert len(b.last_deferred) == 1 and "MGM: order held back" in b.last_deferred[0]
    assert "2024-03-04 16:00" in b.last_deferred[0] and "2024-03-04 17:00" in b.last_deferred[0]
    assert b._fills_history == [] and not (tmp_path / "paper_ledger_fills.csv").exists()

    # a close printed after the signal is fine: 03-05 16:00 > 03-04 17:00
    ok = b.rebalance(et("2024-03-05 17:00"), {"MGM": 100}, price_mode="quote", not_before=floor)
    assert len(ok) == 1 and ok.iloc[0]["price"] == 43.0 and b.last_deferred == []

    # adding to the position is an "open" too -> held back with a newer signal; REDUCING is never held back
    newer = {"MGM": et("2024-03-06 09:30")}
    assert len(b.rebalance(et("2024-03-06 10:00"), {"MGM": 150}, price_mode="quote", not_before=newer)) == 0
    assert b.current_shares() == {"MGM": 100}
    cut = b.rebalance(et("2024-03-06 10:00"), {"MGM": 40}, price_mode="quote", not_before=newer)
    assert len(cut) == 1 and cut.iloc[0]["shares"] == -60 and b.current_shares() == {"MGM": 40}
    exit_ = b.rebalance(et("2024-03-06 10:00"), {}, price_mode="quote", not_before=newer)
    assert len(exit_) == 1 and b.current_shares() == {}

    # without a floor (or in another price mode) nothing changes: the legacy behaviour
    assert len(b.rebalance(now, {"MGM": 10}, price_mode="quote")) == 1


def test_fills_and_targets_come_out_in_the_same_order_in_every_python_process(tmp_path):
    """Python randomizes the iteration order of a set of strings per process (hash seed), so an unsorted
    `set(current) | set(targets)` reordered the fills within a call -- and with them the daily report, the
    blotter and the last digits of the sums -- from run to run. Symbols are now processed in sorted order."""
    import os
    import subprocess
    import sys
    from src.config import ROOT
    probe = tmp_path / "order_probe.py"
    probe.write_text("\n".join([
        "import pandas as pd",
        "from src.config import TZ",
        "from src.lib.costs import CostModel",
        "from src.lib.prices import PriceStore",
        "from src.bot.paper_broker import PaperBroker",
        "rows = []",
        "for sym in ['WYNN', 'MGM', 'RRR', 'BYD']:",
        "    for d in ['2024-03-04', '2024-03-05']:",
        "        rows.append({'date': pd.Timestamp(d), 'ticker': sym, 'open': 40.0, 'high': 41.0, 'low': 39.0, 'close': 40.5,",
        "                     'adj_close': 40.5, 'volume': 1e6, 'dollar_volume': 5e7})",
        "import sys",
        "b = PaperBroker(PriceStore(daily=pd.DataFrame(rows), minute={}), CostModel.zero(), out_dir=sys.argv[1],",
        "                corporate_actions=pd.DataFrame(columns=['date', 'ticker', 'dividend', 'split_ratio']))",
        "fills = b.rebalance(pd.Timestamp('2024-03-05 17:00', tz=TZ), {'WYNN': -10, 'MGM': 20, 'RRR': 30, 'BYD': -40}, price_mode='quote')",
        "print(','.join(fills['symbol']))",
    ]), encoding="utf-8")
    seen = set()
    for seed in ("0", "1", "2"):
        out = subprocess.run([sys.executable, str(probe), str(tmp_path / f"ledger_{seed}")],      # a fresh ledger per run
                             env={**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(ROOT)}, cwd=str(ROOT),
                             capture_output=True, text=True, timeout=300)
        assert out.returncode == 0, out.stderr[-800:]
        seen.add(out.stdout.strip().splitlines()[-1])
    assert seen == {"BYD,MGM,RRR,WYNN"}, seen
    # and the plan's own dicts are sorted (they feed the broker and the printed "Target positions")
    md = _synthetic_model_data()
    plan = strat.plan_targets(et("2024-07-24 12:00"), {"model_data": md, "prices": store(_synthetic_closes_for(md))})
    assert list(plan["targets"]) == sorted(plan["targets"]) and list(plan["notionals"]) == sorted(plan["notionals"])


def test_broker_counts_a_flip_through_zero_as_opening_the_other_side(tmp_path):
    bars = {"MGM": {"2024-03-04": (40.0, 40.0), "2024-03-05": (41.0, 41.0)}}
    b = PaperBroker(store_oc(bars), CostModel.zero(), out_dir=tmp_path, corporate_actions=ZERO_CORP_ACTIONS)
    b.rebalance(et("2024-03-05 17:00"), {"MGM": 100}, price_mode="quote")
    flip = b.rebalance(et("2024-03-05 17:00"), {"MGM": -30}, price_mode="quote", not_before={"MGM": et("2024-03-05 17:00")})
    assert len(flip) == 0 and b.current_shares() == {"MGM": 100}, "the new short side is a new signal: held back"
    assert len(b.last_deferred) == 1


def test_a_symbol_with_a_data_gap_cannot_slip_an_old_close_past_the_signal(tmp_path):
    """BYD has no 03-05 bar (a data gap): its newest quote is 03-04's 16:00 close, older than the 17:00
    signal on 03-04. MGM has today's bar. Only BYD is held back."""
    bars = {"MGM": {"2024-03-04": (40.0, 40.0), "2024-03-05": (41.0, 41.0)}, "BYD": {"2024-03-04": (60.0, 60.0)}}
    b = PaperBroker(store_oc(bars), CostModel.zero(), out_dir=tmp_path, corporate_actions=ZERO_CORP_ACTIONS)
    floor = {"MGM": et("2024-03-04 17:00"), "BYD": et("2024-03-04 17:00")}
    fills = b.rebalance(et("2024-03-05 17:00"), {"MGM": 100, "BYD": -50}, price_mode="quote", not_before=floor)
    assert list(fills["symbol"]) == ["MGM"] and b.current_shares() == {"MGM": 100}
    assert len(b.last_deferred) == 1 and b.last_deferred[0].startswith("BYD: order held back")


def test_morning_catch_up_with_older_trades_is_held_back_with_the_new_signal(tmp_path):
    """The ROUND-5 test world: sleeve A is new, B and C were already live. A fresh paper book at 10:00 must not
    buy ANY of it at the close that printed before A's signal (one net order per symbol never mixes a stale
    price into a fresh signal); the 17:00 run buys all of it at that day's close."""
    md = _synthetic_model_data(n_months=20)
    closes = _synthetic_closes_for(md)
    tr = strat.sleeves.build_sleeve_A(md)[-1]
    day = pd.Timestamp(tr.meta["entry_session"])
    prev = cal.prev_trading_day(day)
    live = {(t.sleeve, t.signal_month) for t in strat.live_trades(et(f"{day.date()} 10:00"), md)}
    assert len({s for s, _m in live}) >= 2, "fixture: older trades are live next to the new A trade"
    out = tmp_path / "paper"
    wide = L.RiskLimits(max_gross_exposure_mult=100.0, per_name_cap_mult=100.0)     # only the price rule may hold orders
    morning = run_bot.run_paper(now=et(f"{day.date()} 10:00"), model_data=md, prices=_truncate(closes, prev),
                                costs=LINEAR, out_dir=out, corporate_actions=ZERO_CORP_ACTIONS, limits=wide)
    assert morning["targets"] and len(morning["orders"]) == 0 and morning["positions"].empty
    assert any("waiting for the first close" in line for line in morning["deferred"])
    assert any("order held back" in line for line in morning["deferred"])
    evening = run_bot.run_paper(now=et(f"{day.date()} 17:00"), model_data=md, prices=_truncate(closes, day),
                                costs=LINEAR, out_dir=out, corporate_actions=ZERO_CORP_ACTIONS, limits=wide)
    assert len(evening["orders"]) == 4 and evening["deferred"] == []
    for s in SYMS:
        assert evening["orders"].set_index("symbol").loc[s, "price"] == closes[s][day]


def _minute_world(rrr_minutes):
    """Sleeve A's last trade; every leg has ONE 1-minute bar at the entry open except RRR, whose single bar prints
    `rrr_minutes` minutes after it (20 -> inside the 30-minute search window, 35 -> outside it)."""
    md = _synthetic_model_data()
    closes = _synthetic_closes_for(md)
    tr = strat.sleeves.build_sleeve_A(md)[-1]
    day = pd.Timestamp(tr.meta["entry_session"])
    o_ts = cal.session_open_close(day)[0]

    def bar(sym, ts):
        return pd.DataFrame([{"ts": ts, "open": closes[sym][day], "high": 1e9, "low": 0.0, "close": 1.0, "volume": 1,
                              "rth": True}])
    minute = {s: bar(s, o_ts) for s in ("MGM", "WYNN", "BYD")}
    minute["RRR"] = bar("RRR", o_ts + pd.Timedelta(minutes=rrr_minutes))
    return md, PriceStore(daily=store(closes)._daily_raw, minute=minute), tr, o_ts


def test_fill_knowability_follows_the_clock_not_the_future_bars():
    """ROUND-5 finding 4: owner decision #1 (void a trade whose legs fill via different sources) is judged only
    on what has printed. RRR's bar at +20 min leaves it a '1m' fill (trade kept); at +35 min it is outside the 30-minute
    window, so RRR falls back to 'daily_open' and the engine voids the trade. A live caller at 09:31 cannot know which."""
    md20, p20, tr, o_ts = _minute_world(20)
    md35, p35, _tr, _o = _minute_world(35)
    legs = strat.DEFAULT_LEGS
    assert strat.trade_executable(tr, legs, p20) is True and strat.trade_executable(tr, legs, p35) is False  # whole store
    at = lambda mins: o_ts + pd.Timedelta(minutes=mins)                                                       # noqa: E731
    for mins in (0, 1, 5, 19):                    # RRR's 09:50 bar has not printed, the window has not run out: unknown
        assert strat.trade_executable(tr, legs, p20, at(mins)) is True, mins
        assert strat.trade_executable(tr, legs, p35, at(mins)) is True, mins
    assert strat.trade_executable(tr, legs, p20, at(20)) is True        # the bar printed: all '1m', same session
    assert strat.trade_executable(tr, legs, p35, at(29)) is True        # still inside the window: a bar could come
    assert strat.trade_executable(tr, legs, p35, at(30)) is False       # window over, no bar: 'daily_open' vs '1m' -> void
    assert strat.trade_executable(tr, legs, p35, at(90)) is False
    # the planned book follows: at 09:31 both stores plan the same trade; at 10:01 only the 20-minute store keeps it
    snap = lambda prices, md: {"model_data": md, "prices": prices}                                            # noqa: E731
    assert strat.target_positions(at(1), snap(p20, md20)) == strat.target_positions(at(1), snap(p35, md35)) != {}
    assert strat.target_positions(at(31), snap(p20, md20)) != strat.target_positions(at(31), snap(p35, md35))
    # the replay's "fill" sizing keeps the whole-store decision (it must reproduce the backtest bar for bar)
    assert strat.target_positions(at(1), snap(p35, md35), sizing="fill") \
        != strat.target_positions(at(1), snap(p20, md20), sizing="fill")


def test_a_store_without_minute_bars_has_a_certain_daily_open_fill():
    """No minute bars for a symbol at all: its 'daily_open' fill is a fact immediately, so a mixed trade (MGM on a
    minute bar, the rest daily-only) is void at the open itself -- the builder's rule-1 test relies on this."""
    md = _synthetic_model_data()
    closes = _synthetic_closes_for(md)
    victim = strat.sleeves.build_sleeve_A(md)[-1]
    day = pd.Timestamp(victim.meta["entry_session"])
    o_ts = cal.session_open_close(day)[0]
    minute = {"MGM": pd.DataFrame([{"ts": o_ts, "open": closes["MGM"][day], "high": 1e9, "low": 0.0, "close": 1.0,
                                    "volume": 1, "rth": True}])}
    prices = PriceStore(daily=store(closes)._daily_raw, minute=minute)
    assert strat.trade_executable(victim, strat.DEFAULT_LEGS, prices, o_ts) is False
    # one minute earlier MGM's 09:30 bar has not printed, so nothing is known yet and nothing is voided
    assert strat.trade_executable(victim, strat.DEFAULT_LEGS, prices, o_ts - pd.Timedelta(minutes=1)) is True


# =================================================================================================
# C. a model-sized trade's weight is fixed at its own info_ts
# =================================================================================================
def _factor_world(monkeypatch, x_public):
    import src.lib.factors as F
    fake = pd.DataFrame({"month": pd.to_datetime(["2020-01-01", "2020-02-01"]), "x": [1.0, 2.0],
                         "x__public": pd.to_datetime(x_public)})
    monkeypatch.setattr(F, "_load", lambda: fake)


class _RecordingModel:
    trained_through = pd.Timestamp("2015-12-31")              # the hook requires it (audit ST-02)

    def __init__(self):
        self.seen = []

    def predict_weight(self, factors):
        self.seen.append(float(factors["x"]))
        return float(factors["x"])


def test_model_sees_the_factors_public_at_the_trades_info_ts_on_every_call(monkeypatch):
    md = _synthetic_model_data()
    prices = store(_synthetic_closes_for(md))
    tr = strat.sleeves.build_sleeve_A(md)[-1]
    es, xs = pd.Timestamp(tr.meta["entry_session"]), pd.Timestamp(tr.meta["exit_session"])
    mid = cal.next_trading_day(es)                                      # a factor published DURING the hold
    assert es < mid < xs
    _factor_world(monkeypatch, ["2020-02-10", mid])
    model = _RecordingModel()
    snap = {"model_data": md, "prices": prices}
    for ts in (f"{es.date()} 12:00", f"{mid.date()} 09:31", f"{mid.date()} 18:00",
               f"{cal.prev_trading_day(xs).date()} 12:00"):
        plan = strat.plan_targets(et(ts), snap, model=model)
        row = [r for r in plan["trades"] if r["sleeve"] == "A" and r["signal_month"] == tr.signal_month][0]
        assert row["model_weight"] == 1.0 and row["weight"] == 1.0
    assert set(model.seen) == {1.0}, "the value published mid-hold (2.0) must never reach the model"

    # ...but a factor that was already public when the signal arrived IS used (the date is the trade's, not a constant)
    _factor_world(monkeypatch, ["2020-02-10", cal.prev_trading_day(es)])
    model2 = _RecordingModel()
    plan = strat.plan_targets(et(f"{es.date()} 12:00"), snap, model=model2)
    assert set(model2.seen) == {2.0}


# =================================================================================================
# D. live attempt plans only; paper / live are locked after the development sample; replay refuses 2025+
# =================================================================================================
def test_live_attempt_plans_only_and_never_touches_the_paper_ledger(paper_world, tmp_path, monkeypatch):
    md, closes, tr = paper_world["md"], paper_world["closes"], paper_world["tr"]
    day = pd.Timestamp(tr.meta["entry_session"])

    def boom(*a, **k):
        raise AssertionError("a live attempt must not create a paper broker")
    monkeypatch.setattr(run_bot, "PaperBroker", boom)
    ledger_dir = tmp_path / "never_created"
    with pytest.raises(NotImplementedError):
        run_bot.run_live(True, env=CREDS, now=et(f"{day.date()} 17:00"), model_data=md,
                         prices=_truncate(closes, day), costs=PAPER_COSTS, out_dir=ledger_dir,
                         corporate_actions=ZERO_CORP_ACTIONS)
    assert not ledger_dir.exists(), "no folder, no CSV: the paper account is exactly as it was"


def test_plan_only_report_has_the_plan_but_no_orders_positions_or_account(paper_world, capsys):
    md, closes, tr = paper_world["md"], paper_world["closes"], paper_world["tr"]
    day = pd.Timestamp(tr.meta["entry_session"])
    rep = run_bot.run_paper(now=et(f"{day.date()} 17:00"), model_data=md, prices=_truncate(closes, day),
                            costs=PAPER_COSTS, plan_only=True)
    assert rep["plan_only"] is True and rep["targets"] and len(rep["orders"]) == 0
    assert rep["positions"].empty and rep["account"] == {}
    out = capsys.readouterr().out
    assert "plan only" in out and "no paper broker was created" in out


def test_paper_mode_after_the_development_sample_is_locked_and_does_nothing(tmp_path, monkeypatch, capsys):
    def boom(*a, **k):
        raise AssertionError("a locked run must not plan, load data or create a broker")
    for name in ("plan_targets", "PaperBroker", "PriceStore", "load_model_data", "target_positions"):
        monkeypatch.setattr(run_bot, name, boom)
    out_dir = tmp_path / "locked"
    for now in ("2026-10-03 10:00", "2025-01-02 09:30", "2025-06-20 17:00"):
        rep = run_bot.run_paper(now=et(now), out_dir=out_dir)
        assert rep["locked"] is True and rep["targets"] == {} and len(rep["orders"]) == 0 and rep["account"] == {}
        assert "holdout is locked" in rep["note"] and "D37" in rep["note"]
    text = capsys.readouterr().out
    assert text.count("PAPER / LIVE MODES ARE LOCKED") == 3 and "(LOCKED)" in text
    assert not out_dir.exists(), "nothing written, not even an empty ledger"
    assert run_bot.paper_is_locked(et("2025-01-02 09:30")) and not run_bot.paper_is_locked(et("2024-12-31 17:00"))


def test_paper_mode_today_through_the_cli_is_locked(tmp_path, monkeypatch, capsys):
    def boom(*a, **k):
        raise AssertionError("locked")
    monkeypatch.setattr(run_bot, "PriceStore", boom)
    monkeypatch.setattr(run_bot, "load_model_data", boom)
    assert run_bot.main(["--mode", "paper", "--out-dir", str(tmp_path / "cli")]) == 0
    out = capsys.readouterr().out
    assert "LOCKED" in out and "replay --start 2024-01-01 --end 2024-12-31" in out
    assert not (tmp_path / "cli").exists()
    # live with the flag and the creds is locked too: it reaches the stub with an EMPTY plan, books nothing
    monkeypatch.setenv("WEBULL_APP_KEY", "k")
    monkeypatch.setenv("WEBULL_APP_SECRET", "s")
    assert run_bot.main(["--mode", "live", "--i-understand-real-money"]) == 3
    assert "NOT IMPLEMENTED" in capsys.readouterr().out


def test_the_lock_follows_the_holdout_switch_and_the_book_stays_flat(paper_world, tmp_path, monkeypatch):
    md = paper_world["md"]
    monkeypatch.setattr(run_bot, "allow_holdout", lambda: True)
    rep = run_bot.run_paper(now=et("2025-06-20 17:00"), model_data=md, prices=store(_synthetic_closes_for(md)),
                            costs=PAPER_COSTS, out_dir=tmp_path / "unlocked", corporate_actions=ZERO_CORP_ACTIONS)
    assert rep["locked"] is False and rep["targets"] == {} and "holdout is locked" in rep["note"]


def test_replay_window_past_the_development_sample_is_refused(paper_world, tmp_path, capsys):
    md = paper_world["md"]
    prices = store(_synthetic_closes_for(md))
    out = tmp_path / "refused"
    with pytest.raises(PermissionError, match="holdout is locked"):
        run_bot.run_replay("2024-06-03", "2025-01-06", md, prices, REPLAY_COSTS, out_dir=out)
    assert not out.exists()
    # through the CLI: a clear REFUSED line and exit code 2, before any price file is read
    assert run_bot.main(["--mode", "replay", "--start", "2024-06-03", "--end", "2025-03-31",
                         "--out-dir", str(out)]) == 2
    assert "REFUSED" in capsys.readouterr().out and not out.exists()
    # the last development day itself is allowed (an empty window here: no data needed)
    assert run_bot.run_replay("2024-12-31", "2024-12-31", md, prices, REPLAY_COSTS, out_dir=out,
                              run_trades_fn=fake_run_trades, sample="all", corporate_actions=ZERO_CORP_ACTIONS)["ok"]


def test_holdout_window_moves_the_sleeve_wall_only_inside_the_call_and_never_past_2026_09(monkeypatch):
    """`load_model_data_for(end)`: development sample by default; a 2025-26 end needs RUN_HOLDOUT=1, moves the sleeve wall
    out to the window end for that one read only, and never goes past the holdout's end (D44)."""
    wall = lambda: (strat.sleeves.DEV_END_MONTH, strat.sleeves.DEV_END_TS)            # noqa: E731
    before, seen = wall(), []
    monkeypatch.setattr(run_bot, "load_model_data", lambda: seen.append(wall()) or pd.DataFrame())
    monkeypatch.setattr(run_bot, "allow_holdout", lambda: False)
    run_bot.load_model_data_for("2024-12-31")                                          # development: no switch needed
    assert seen == [before]
    with pytest.raises(PermissionError, match="holdout is locked"):
        run_bot.load_model_data_for("2025-06-30")
    monkeypatch.setattr(run_bot, "allow_holdout", lambda: True)
    run_bot.load_model_data_for("2026-09-30")
    assert seen[-1] == ("2026-09", pd.Timestamp("2026-09-30")) and wall() == before    # moved for the read, then put back
    with pytest.raises(PermissionError, match="after the holdout"):
        run_bot.load_model_data_for("2026-10-01")
    assert wall() == before


def test_a_replay_that_runs_into_2025_asks_the_engine_for_the_holdout_sample(paper_world, tmp_path, monkeypatch):
    """With the holdout unlocked, a window past 2024-12-31 is run with sample="all" (the engine's "dev" sample would drop every
    2025-26 trade and the replay would have nothing to compare); a window inside 2024 keeps "dev". Later than 2026-09-30: refused."""
    md = paper_world["md"]
    prices = store(_synthetic_closes_for(md))
    seen = []

    def recorder(trades, legs, prices_, costs, base_notional=1_000_000.0, sample="all"):
        seen.append(sample)
        return fake_run_trades(trades, legs, prices_, costs, base_notional=base_notional, sample=sample)

    monkeypatch.setattr(run_bot, "allow_holdout", lambda: True)
    run_bot.run_replay("2025-01-02", "2025-01-10", md, prices, REPLAY_COSTS, run_trades_fn=recorder, out_dir=tmp_path / "a",
                       corporate_actions=ZERO_CORP_ACTIONS)
    run_bot.run_replay("2024-12-02", "2024-12-31", md, prices, REPLAY_COSTS, run_trades_fn=recorder, out_dir=tmp_path / "b",
                       corporate_actions=ZERO_CORP_ACTIONS)
    assert seen == ["all", "dev"]
    with pytest.raises(PermissionError, match="after the holdout"):
        run_bot.run_replay("2026-09-01", "2026-10-02", md, prices, REPLAY_COSTS, run_trades_fn=recorder, out_dir=tmp_path / "c")
    assert not (tmp_path / "c").exists()


# =================================================================================================
# E. the replay's owner-facing outputs and the reconciliation arithmetic
# =================================================================================================
@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    md = _synthetic_model_data(n_months=16)
    closes = _synthetic_closes_for(md)
    prices = store(closes)
    end = cal.next_trading_day(pd.Timestamp(md["ngcb_public"].max()) + pd.Timedelta(days=35))
    legs = strat.DEFAULT_LEGS
    res = fake_run_trades(run_bot.build_reference_trades(md), legs, prices, REPLAY_COSTS)
    fills, _p, _a = L.build_ledger(res, legs, prices, REPLAY_COSTS, corporate_actions=ZERO_CORP_ACTIONS)
    start = cal.prev_trading_day(fills["ts"].apply(run_bot._to_date).min(), include_self=False)
    out = tmp_path_factory.mktemp("demo_replay")
    seen = []
    report = run_bot.run_replay(start, end, md, prices, REPLAY_COSTS, legs=legs, run_trades_fn=fake_run_trades,
                                sample="all", out_dir=out, corporate_actions=ZERO_CORP_ACTIONS,
                                write_reports=True, progress=seen.append)
    return {"md": md, "prices": prices, "start": start, "end": end, "out": out, "report": report, "seen": seen,
            "result": res, "ledger": (fills, _p, _a)}


def test_replay_writes_every_owner_facing_file(demo):
    out, rep = demo["out"], demo["report"]
    assert rep["ok"] is True and rep["fills_match"] is True and rep["holdings_match"] is True
    for name in ("daily_report.txt", "replay_report.html", "replay_summary.json", "replay_trades.csv",
                 "reconciliation_by_leg.csv", "paper_ledger_fills.csv", "paper_ledger_account.csv",
                 "paper_ledger_positions.csv", "paper_ledger_positions_history.csv"):
        assert (out / name).exists() and (out / name).stat().st_size > 0, name
    assert set(rep["files"]) == set(RR.FILE_NAMES) and all(str(out) in v for v in rep["files"].values())
    assert len(demo["seen"]) == len(cal.trading_days(demo["start"], demo["end"])), "progress() fires once per session"
    summary = json.loads((out / "replay_summary.json").read_text())
    assert summary["parity_ok"] is True and summary["fills_match"] is True


def test_daily_report_lists_signals_orders_with_the_fee_split_positions_and_the_account(demo):
    text = (demo["out"] / "daily_report.txt").read_text(encoding="utf-8")
    for needle in ("BOT REPLAY - DAILY REPORT", "Costs per side: commission", "Risk limits (shown, not enforced",
                   "Live signals:", "Orders (open call", "commission spread", "impact fee_total", "priced_by",
                   "Positions at the close:", "Account at the close:", "net P&L after costs", "fees to date",
                   "exposure: gross", "drawdown", "enters today", "exits today"):
        assert needle in text, needle
    log = demo["report"]["day_log"]
    day_lines = re.findall(r"^\d{4}-\d{2}-\d{2} (?:Mon|Tue|Wed|Thu|Fri)", text, flags=re.M)
    assert len(log) == len(demo["seen"]) == len(day_lines), "every session has its own block in the file"
    busy = [d for d in log if len(d["orders"])]
    assert busy and len(busy) < len(log)
    quiet = RR.day_block([d for d in log if not len(d["orders"])][0], 1_000_000.0, log[0]["date"], full=False)
    assert "no orders" in quiet and "equity" in quiet and "\n" not in quiet
    # one order row: the fee columns add up
    o = RR.orders_table(busy[0]["orders"])
    assert np.allclose(o["commission"] + o["spread"] + o["impact"], o["fee_total"], atol=1e-9)


def _html_has(html: str, text: str) -> bool:
    """`text` appears in the page raw, HTML-escaped, or as plotly writes it inside its JSON (u0026 for &, u003e for >)."""
    return any(v in html for v in (text, text.replace("&", "&amp;").replace(">", "&gt;"),
                                   text.replace("&", "\\u0026").replace(">", "\\u003e")))


def test_html_report_has_the_kpis_the_charts_and_the_parity_tables(demo):
    html = (demo["out"] / "replay_report.html").read_text(encoding="utf-8")
    for needle in ("Casino jets bot - replay report", "Net P&L after all costs", "Parity with the backtest", "PASS",
                   "Cumulative net P&L after all costs", "Drawdown of account equity", "Exposure in multiples",
                   "Cumulative costs", "Net P&L after costs by month", "Every fill the bot made",
                   "Does the bot reproduce the backtest?", "Engine P&L vs share-level ledger P&L",
                   "Ledger -> bot, line by line", "plotly"):
        assert _html_has(html, needle), needle
    assert html.count("plotly-graph-div") >= 8, "KPI strip + 5 charts + 6 tables are separate plotly divs"
    k = demo["report"]["kpis"]
    assert f"{k['sessions']} sessions" in html


def test_positions_history_is_the_book_at_every_close(demo):
    hist = pd.read_csv(demo["out"] / "paper_ledger_positions_history.csv", parse_dates=["date"])
    assert list(hist.columns) == L.POSITIONS_COLUMNS
    assert (hist["shares"] != 0).all(), "flat symbols are not listed"
    log = demo["report"]["day_log"]
    held_days = [d for d in log if len(d["positions"])]
    assert set(hist["date"].unique()) == {pd.Timestamp(d["date"]) for d in held_days}
    last_held = held_days[-1]
    got = hist[hist["date"] == pd.Timestamp(last_held["date"])].set_index("symbol")["shares"].to_dict()
    assert got == {r.symbol: int(r.shares) for r in last_held["positions"].itertuples()}
    # exposure on the account table is the sum of |market value| of that day's rows
    acct = pd.read_csv(demo["out"] / "paper_ledger_account.csv", parse_dates=["date"]).set_index("date")
    day = hist.groupby("date")["market_value"].apply(lambda s: s.abs().sum())
    assert np.allclose(acct.loc[day.index, "gross_exposure"], day, atol=1e-6)


def test_kpis_add_up_to_the_ledger(demo):
    k, rep = demo["report"]["kpis"], demo["report"]
    acct = pd.read_csv(demo["out"] / "paper_ledger_account.csv")
    fills = pd.read_csv(demo["out"] / "paper_ledger_fills.csv")
    last = acct.iloc[-1]
    assert k["net_pnl"] == pytest.approx(last["net_pnl"], abs=1e-6)
    assert k["net_pnl"] == pytest.approx(rep["replay_net_pnl"], abs=1e-6)
    assert k["net_pnl"] == pytest.approx(k["trading_pnl_before_costs"] - k["fees_total"] - k["borrow_cost"] + k["dividends"], abs=1e-6)
    assert k["fees_total"] == pytest.approx(fills["fee_total"].sum(), abs=1e-6)
    assert k["fees_total"] == pytest.approx(k["fees_commission"] + k["fees_spread"] + k["fees_impact"], abs=1e-6)
    assert k["sessions"] == len(acct) and k["n_net_fills"] == len(fills) == rep["n_replay_fills"]
    assert k["max_drawdown"] == pytest.approx(acct["drawdown"].min(), abs=1e-12)
    assert k["peak_gross_x_base"] == pytest.approx(acct["gross_exposure"].max() / 1_000_000.0, abs=1e-9)
    assert k["days_over_gross_limit"] == int((acct["gross_exposure"] > 4_000_000.0 + 1e-6).sum())
    monthly = rep["written"]["monthly"]
    assert monthly["net_pnl"].sum() == pytest.approx(k["net_pnl"], abs=1e-6)
    assert monthly["fees"].sum() == pytest.approx(k["fees_total"], abs=1e-6)
    assert monthly["fills"].sum() == len(fills)
    # the cumulative-cost chart's pieces are the fill CSV's own columns
    assert fills["fee_commission"].sum() == pytest.approx(k["fees_commission"], abs=1e-6)


def test_reconciliation_engine_to_ledger_is_fully_explained(demo):
    rec = demo["report"]["reconciliation"]
    ls = rec["trades_closed_in_window"]
    assert ls["trades"] >= 5 and ls["legs"] == 4 * ls["trades"]
    whole = rec["all_dev_trades"]                      # the same split over every executed trade of the sample
    assert whole["trades"] == ls["trades"] and whole["unexplained"] < 1e-6      # (this fixture's window covers them all)
    assert whole["ledger_minus_engine"] == pytest.approx(ls["ledger_minus_engine"], abs=1e-9)
    assert ls["unexplained"] < 1e-6, "rounding + fees/borrow + dividend parts add up to the gap, leg by leg"
    assert ls["ledger_minus_engine"] == pytest.approx(ls["part_rounding_pnl"] + ls["part_dividend_method"]
                                                      + ls["part_fees_borrow"], abs=1e-6)
    assert abs(ls["part_dividend_method"]) < 1e-6, "no dividends and adj_close == close in the synthetic world"
    assert rec["checks"]["engine_trade_pnl_max_abs_diff"] < 1e-6      # my legs re-add to the ENGINE's own per-trade P&L...
    assert rec["checks"]["ledger_costs_diff"] < 1e-6                  # ...and to the LEDGER's own fills, fees, borrow
    assert rec["checks"]["ledger_gross_diff"] < 1e-6
    # the same thing straight from the leg table
    legs_csv = pd.read_csv(demo["out"] / "reconciliation_by_leg.csv")
    assert (legs_csv["unexplained"].abs() < 1e-6).all()
    assert (legs_csv["undeployed"] >= -1e-9).all(), "whole shares never deploy MORE than the target notional"
    # the engine's own P&L for the trades in the window equals the legs' engine column
    res = demo["result"]
    ex = res.trades[(res.trades["skipped_reason"] == "")]
    assert legs_csv.groupby("trade_id")["engine_net"].sum().sum() == pytest.approx(
        (ex["net_ret"] * ex["weight"].abs() * 1_000_000.0).sum(), abs=1e-6)


def test_reconciliation_bridge_ledger_to_bot_adds_up_and_the_bot_equals_the_netted_fills(demo):
    rec, rep = demo["report"]["reconciliation"], demo["report"]
    bridge = rep["written"]["bridge"].set_index("line")
    net = bridge.loc["Net P&L after all costs"]
    parts = (bridge.loc["Trading P&L (realized + unrealized)", "bot_minus_ledger"]
             - bridge.loc["Fees (commission + spread + impact)", "bot_minus_ledger"]
             - bridge.loc["Borrow on shorts", "bot_minus_ledger"]
             + bridge.loc["Dividends received / paid", "bot_minus_ledger"])
    assert net["bot_minus_ledger"] == pytest.approx(parts, abs=1e-6)
    assert net["bot_replay"] == pytest.approx(rep["replay_net_pnl"], abs=1e-6)
    # window starts flat in this fixture -> the bot trades exactly the ledger's gross P&L; the gap is netting
    assert rep["carried_in"] == {}
    assert bridge.loc["Trading P&L (realized + unrealized)", "bot_minus_ledger"] == pytest.approx(0.0, abs=1e-6)
    assert bridge.loc["Fees (commission + spread + impact)", "bot_minus_ledger"] < 0, "netting saves fees"
    assert rec["bot_minus_netted_backtest_fills"] == pytest.approx(0.0, abs=1e-6)       # this is run_replay's `ok`
    assert rec["bot_minus_ledger_window"] == pytest.approx(net["bot_minus_ledger"], abs=1e-6)


def test_reports_for_a_flat_window_and_an_empty_window_do_not_crash(demo, tmp_path):
    """A window before the first trade (flat, no fills) still gets every file; one with no session at all gets
    the plain parity dict (nothing to report)."""
    first = pd.Timestamp(demo["report"]["day_log"][0]["date"])
    flat = run_bot.run_replay(first - pd.Timedelta(days=21), first - pd.Timedelta(days=3), demo["md"], demo["prices"],
                              REPLAY_COSTS, run_trades_fn=fake_run_trades, sample="all", out_dir=tmp_path / "flat",
                              corporate_actions=ZERO_CORP_ACTIONS, write_reports=True)
    assert flat["ok"] is True and flat["kpis"]["n_net_fills"] == 0 and flat["kpis"]["net_pnl"] == 0.0
    assert flat["reconciliation"]["trades_closed_in_window"]["trades"] == 0
    for name in ("daily_report.txt", "replay_report.html", "replay_summary.json", "paper_ledger_account.csv"):
        assert (tmp_path / "flat" / name).stat().st_size > 0, name
    text = (tmp_path / "flat" / "daily_report.txt").read_text(encoding="utf-8")
    assert "(no signal is live)" in text and "(none)" in text and "(flat - no position held)" in text
    # a Saturday + Sunday: no session -> nothing replayed, nothing written
    sat = first - pd.Timedelta(days=first.dayofweek + 2)
    empty = run_bot.run_replay(sat, sat + pd.Timedelta(days=1), demo["md"], demo["prices"], REPLAY_COSTS,
                               run_trades_fn=fake_run_trades, sample="all", out_dir=tmp_path / "weekend",
                               corporate_actions=ZERO_CORP_ACTIONS, write_reports=True)
    assert empty["ok"] is True and "written" not in empty and empty["n_replay_fills"] == 0


def test_trade_table_has_one_row_per_signal_with_the_engine_verdict(demo):
    t = pd.read_csv(demo["out"] / "replay_trades.csv")
    assert list(t.columns[:2]) == ["sleeve", "signal_month"] and {"engine_status", "engine_net_pnl", "carried_in"} <= set(t.columns)
    assert not t.duplicated(["sleeve", "signal_month"]).any() and len(t) >= 8
    assert (t["engine_status"] == "executed").all() and t["bot_takes_it"].all()
    assert t["engine_net_pnl"].abs().sum() > 0


def test_console_summary_names_the_numbers_and_the_files(demo):
    text = RR.console_summary(demo["report"], demo["report"]["written"])
    for needle in ("REPLAY RESULT", "Net P&L after all costs", "fees $", "= commission", "half-spread", "impact",
                   "PARITY WITH THE BACKTEST  ->  PASS", "RECONCILIATION  engine -> ledger", "whole-share rounding",
                   "FILES", "daily_report", "replay_report.html"):
        assert needle in text, needle


def test_cli_replay_end_to_end_on_the_synthetic_world(demo, tmp_path, monkeypatch, capsys):
    """`python -m src.bot.run_bot --mode replay ...` with the REAL engine (the synthetic prices stand in for the
    data files): header, one block per busy day, the summary, the files, exit code 0."""
    monkeypatch.setattr(run_bot, "load_model_data", lambda: demo["md"])
    monkeypatch.setattr(run_bot, "PriceStore", lambda: demo["prices"])
    monkeypatch.setattr(run_bot, "default_costs", lambda: REPLAY_COSTS)
    import src.bot.paper_broker as pb
    monkeypatch.setattr(pb, "load_corporate_actions", lambda path=None: ZERO_CORP_ACTIONS.copy())
    monkeypatch.setattr(L, "load_corporate_actions", lambda path=None: ZERO_CORP_ACTIONS.copy())
    out = tmp_path / "cli_replay"
    rc = run_bot.main(["--mode", "replay", "--start", str(demo["start"].date()), "--end", str(demo["end"].date()),
                       "--out-dir", str(out), "--all-days"])
    text = capsys.readouterr().out
    assert rc == 0, text[-2000:]
    for needle in ("replaying 2024-", "BOT REPLAY - DAILY REPORT", "Live signals:", "REPLAY RESULT",
                   "PARITY WITH THE BACKTEST  ->  PASS", "no orders |", f"every session is in {out}"):
        assert needle in text, needle
    assert (out / "replay_report.html").exists() and (out / "daily_report.txt").exists()


# =================================================================================================
# F. hand-checked decomposition against the REAL engine and ledger
# =================================================================================================
def _hand_world():
    """One trade, long MGM (open 40.3 -> 12406 shares of $500k) hedged short RRR, held 03-01 open -> 03-07 close.
    MGM pays $0.30 with ex-date 03-05 and its adj_close is back-adjusted for it (the yfinance convention)."""
    days = ["2024-03-01", "2024-03-04", "2024-03-05", "2024-03-06", "2024-03-07", "2024-03-08"]
    mgm_close = [41.0, 41.5, 42.0, 42.6, 43.0, 43.5]
    f = 1.0 - 0.30 / mgm_close[1]                          # adjustment factor for sessions BEFORE the ex-date (03-05)
    mgm_adj = [c * f if d < "2024-03-05" else c for c, d in zip(mgm_close, days)]
    rrr_close = [50.0, 50.4, 50.1, 50.9, 51.2, 51.0]
    rows = []
    for sym, opens, closes, adj in (("MGM", [40.3, 41.2, 41.7, 42.2, 42.8, 43.0], mgm_close, mgm_adj),
                                    ("RRR", [49.5, 50.2, 50.3, 50.5, 51.0, 51.1], rrr_close, rrr_close)):
        for d, o, c, a in zip(days, opens, closes, adj):
            rows.append({"date": pd.Timestamp(d), "ticker": sym, "open": o, "high": max(o, c), "low": min(o, c),
                         "close": c, "adj_close": a, "volume": 1e6, "dollar_volume": 5e7})
    prices = PriceStore(daily=pd.DataFrame(rows), minute={})
    actions = pd.DataFrame([{"date": pd.Timestamp("2024-03-05"), "ticker": "MGM", "dividend": 0.30, "split_ratio": 0.0}])
    costs = CostModel(fee_bps=1.0, half_spread_bps={}, default_half_spread_bps=2.0, spread_mult=1.0,
                      impact_k=0.0, borrow_annual=0.10)
    legs = LegSpec(long_basket=["MGM"], hedge=["RRR"], hedge_mode="dollar")
    trade = Trade("A", "2024-02", et("2024-03-01 09:30"), ("close_on", pd.Timestamp("2024-03-07")), 0.5, meta={})
    return prices, actions, costs, legs, trade


def test_decompose_ledger_vs_engine_by_hand_against_the_real_engine_and_ledger():
    prices, actions, costs, legs, trade = _hand_world()
    res = run_trades([trade], legs, prices, costs, base_notional=1_000_000.0, sample="dev")
    assert res.trades.iloc[0]["skipped_reason"] == ""
    fills, pos, acct = L.build_ledger(res, legs, prices, costs, corporate_actions=actions)
    legs_df = RR.decompose_ledger_vs_engine(res, legs, prices, costs, 1_000_000.0, actions).set_index("symbol")

    # ---- MGM leg by hand: n = +500,000 at the 40.30 open -> int(12406.95) = 12,406 shares
    n, p0, s = 500_000.0, 40.3, int(500_000 / 40.3)
    assert s == 12406 and legs_df.loc["MGM", "shares"] == s
    p1 = 43.0
    adj0, adj1 = 41.0 * (1 - 0.30 / 41.5), 43.0                           # adj_close(03-01), adj_close(03-07)
    growth = (41.0 / p0) * (adj1 / adj0)                                    # close(d0)/fill x adj_close(d1)/adj_close(d0)
    assert legs_df.loc["MGM", "growth_G"] == pytest.approx(growth, rel=1e-12)
    assert legs_df.loc["MGM", "engine_gross"] == pytest.approx(n * (growth - 1), rel=1e-12)
    assert legs_df.loc["MGM", "ledger_gross"] == pytest.approx(s * (p1 - p0), rel=1e-12)
    assert legs_df.loc["MGM", "ledger_dividends"] == pytest.approx(s * 0.30, rel=1e-12)       # held through the 03-05 ex-date
    assert legs_df.loc["MGM", "part_rounding_pnl"] == pytest.approx((s * p0 - n) * (growth - 1), rel=1e-12)
    assert legs_df.loc["MGM", "part_dividend_method"] == pytest.approx(s * p0 * (p1 / p0 - growth) + s * 0.30, rel=1e-12)
    f = 3e-4                                                                 # 1 bp commission + 2 bp half-spread
    fee_gap = f * abs(s * p0) + f * abs(s * p1) - 2 * f * n                  # ledger's two fees vs the engine's two
    assert legs_df.loc["MGM", "part_fees_borrow"] == pytest.approx(-fee_gap, rel=1e-9)
    # ---- RRR short leg: borrow is charged on s*p0 (ledger) vs n (engine)
    r_n, r_p0 = -500_000.0, 49.5
    r_s = int(r_n / r_p0)
    assert r_s == -10101 and legs_df.loc["RRR", "shares"] == r_s
    borrow_gap = costs.borrow_cost(abs(r_s * r_p0), 6) - costs.borrow_cost(abs(r_n), 6)
    fee_gap_r = f * abs(r_s * r_p0) + f * abs(r_s * 51.2) - 2 * f * abs(r_n)
    assert legs_df.loc["RRR", "part_fees_borrow"] == pytest.approx(-(fee_gap_r + borrow_gap), rel=1e-9)

    # ---- the two independent anchors: the legs re-add to the REAL engine and to the REAL ledger
    row = res.trades.iloc[0]
    assert legs_df["engine_net"].sum() == pytest.approx(row["net_ret"] * abs(row["weight"]) * 1_000_000.0, abs=1e-6)
    assert legs_df["ledger_net"].sum() == pytest.approx(acct["net_pnl"].iloc[-1], abs=1e-6)
    gap = legs_df["ledger_net"].sum() - legs_df["engine_net"].sum()
    assert gap == pytest.approx(legs_df[["part_rounding_pnl", "part_dividend_method", "part_fees_borrow"]].to_numpy().sum(), abs=1e-9)
    assert legs_df["unexplained"].abs().max() < 1e-9
    checks = RR.reconcile_checks(legs_df.reset_index(), res, fills, acct, 1_000_000.0)
    assert max(checks["engine_trade_pnl_max_abs_diff"], checks["ledger_costs_diff"], checks["ledger_gross_diff"]) < 1e-6
    # and the library's own reconcile() reports the same gap
    assert L.reconcile((fills, pos, acct), res)["residual_dollars"] == pytest.approx(gap, abs=1e-6)


def test_a_leg_too_small_to_trade_is_a_row_with_zero_shares_not_a_crash():
    prices, actions, costs, legs, _t = _hand_world()
    tiny = Trade("A", "2024-02", et("2024-03-01 09:30"), ("close_on", pd.Timestamp("2024-03-07")), 1e-5, meta={})
    res = run_trades([tiny], legs, prices, costs, base_notional=1_000_000.0, sample="dev")
    fills, pos, acct = L.build_ledger(res, legs, prices, costs, corporate_actions=actions)
    legs_df = RR.decompose_ledger_vs_engine(res, legs, prices, costs, 1_000_000.0, actions)
    assert len(fills) == 0 and len(legs_df) == 2 and (legs_df["shares"] == 0).all()
    assert (legs_df["ledger_net"] == 0).all() and legs_df["unexplained"].abs().max() < 1e-12
    assert legs_df["engine_net"].sum() == pytest.approx(res.trades.iloc[0]["net_ret"] * 1e-5 * 1_000_000.0, abs=1e-9)


def test_money_never_prints_negative_zero():
    assert RR._money(-1e-12, signed=True) == "+$0" and RR._money(-0.4) == "$0" and RR._money(-0.6) == "-$1"
    assert RR._money(1234.5, signed=True, decimals=2) == "+$1,234.50" and RR._money(float("nan")) == "n/a"
    pos = pd.DataFrame([{"symbol": "MGM", "shares": -796, "avg_cost": 42.3, "close_px": 42.3,
                         "market_value": -33670.8, "unrealized_pnl": -1e-12},
                        {"symbol": "RRR", "shares": 0, "avg_cost": float("nan"), "close_px": 57.6,
                         "market_value": 0.0, "unrealized_pnl": 0.0}])
    text = RR.positions_text(pos)
    assert "-0" not in text.replace("-796", "").replace("-33,671", "") and "RRR" not in text, text   # flat symbols are not listed
    assert RR.positions_text(pos.iloc[0:0]).strip() == "(flat - no position held)"
    assert RR.orders_text(pd.DataFrame(columns=L.FILLS_COLUMNS)).strip() == "(none)"


# =================================================================================================
# F2. D48 forced exits: ("open_on", day) closes the position at the OPEN of `day`
# =================================================================================================
def _open_exit_trade(rule="open_on"):
    """The _hand_world trade, but with a D48 forced exit at the OPEN of 03-07 (meta as sleeves.py writes it)."""
    return Trade("A", "2024-02", et("2024-03-01 09:30"), (rule, pd.Timestamp("2024-03-07")), 0.5,
                 meta={"entry_session": pd.Timestamp("2024-03-01"), "exit_session": pd.Timestamp("2024-03-07")})


def test_a_forced_exit_trade_is_flat_from_the_open_of_its_exit_session_a_normal_one_from_the_close():
    forced, normal = _open_exit_trade("open_on"), _open_exit_trade("close_on")
    live = lambda t, ts: strat._is_live(t, pd.Timestamp(ts).normalize(), as_of_ts=et(ts))   # noqa: E731
    for ts in ("2024-03-01 09:30", "2024-03-06 15:59", "2024-03-07 09:29"):
        assert live(forced, ts) and live(normal, ts), ts
    assert live(forced, "2024-03-07 09:30") is False                  # D48: closed at the open
    assert live(normal, "2024-03-07 09:30") and live(normal, "2024-03-07 15:59")
    assert live(normal, "2024-03-07 16:00") is False                  # unchanged: the close
    assert strat._resolve_exit_date(pd.Timestamp("2024-03-01"), ("open_on", pd.Timestamp("2024-03-07"))) == pd.Timestamp("2024-03-07")
    assert strat.is_open_exit(forced) and not strat.is_open_exit(normal)


def test_decompose_handles_a_forced_open_exit_and_needs_to_be_told_about_it():
    """Real engine, hand-checked: the engine's growth ends at adj_open(d1) = 42.80, not at the 43.00 close. The ledger sells
    at that open too (audit EA-5; it used to book the close). Without the keys the legs no longer add up to the engine's
    P&L (the old failure on the 2020-03 trade)."""
    prices, actions, costs, legs, _t = _hand_world()
    trade = _open_exit_trade()
    res = run_trades([trade], legs, prices, costs, base_notional=1_000_000.0, sample="dev")
    assert res.trades.iloc[0]["skipped_reason"] == ""
    fills, pos, acct = L.build_ledger(res, legs, prices, costs, corporate_actions=actions)
    keys = {("A", "2024-02", pd.Timestamp(trade.info_ts))}
    legs_df = RR.decompose_ledger_vs_engine(res, legs, prices, costs, 1_000_000.0, actions, open_exit_keys=keys).set_index("symbol")
    n, p0 = 500_000.0, 40.3
    adj0 = 41.0 * (1 - 0.30 / 41.5)                                                   # adj_close(03-01)
    assert legs_df.loc["MGM", "growth_G"] == pytest.approx((41.0 / p0) * (42.8 / adj0), rel=1e-12)    # adj_open(03-07) = 42.80
    assert legs_df.loc["MGM", "engine_gross"] == pytest.approx(n * ((41.0 / p0) * (42.8 / adj0) - 1), rel=1e-12)
    row = res.trades.iloc[0]
    assert legs_df["engine_net"].sum() == pytest.approx(row["net_ret"] * abs(row["weight"]) * 1_000_000.0, abs=1e-6)
    assert legs_df["unexplained"].abs().max() < 1e-9
    checks = RR.reconcile_checks(legs_df.reset_index(), res, fills, acct, 1_000_000.0)
    assert max(checks["engine_trade_pnl_max_abs_diff"], checks["ledger_costs_diff"], checks["ledger_gross_diff"]) < 1e-6
    # control: assume the usual close exit and the legs miss the engine's P&L by hundreds of dollars
    blind = RR.decompose_ledger_vs_engine(res, legs, prices, costs, 1_000_000.0, actions)
    wrong = RR.reconcile_checks(blind, res, fills, acct, 1_000_000.0)["engine_trade_pnl_max_abs_diff"]
    assert wrong > 100.0, wrong


def test_replay_of_a_forced_open_exit_is_in_parity_with_the_real_engine(tmp_path, monkeypatch):
    """The bot sells at the 03-07 OPEN (daily open 42.80 / 51.00 here: no minute bars), the ledger books the same open, and
    the whole replay + report reconciles. Control: a ledger that books the exit at the close fails parity."""
    prices, actions, costs, legs, _t = _hand_world()
    trade = _open_exit_trade()
    monkeypatch.setattr(run_bot, "build_reference_trades", lambda md, sleeve_params=None: [trade])
    rep = run_bot.run_replay("2024-03-01", "2024-03-08", pd.DataFrame(), prices, costs, legs=legs, corporate_actions=actions,
                             out_dir=tmp_path / "forced", write_reports=True)
    assert rep["ok"] is True and rep["fills_match"] and rep["holdings_match"], {k: rep[k] for k in ("per_symbol_diff", "fill_mismatches")}
    blotter = pd.read_csv(tmp_path / "forced" / "paper_ledger_fills.csv")
    sells = blotter[(blotter["symbol"] == "MGM") & (blotter["shares"] < 0)]
    assert len(sells) == 1 and sells["ts"].iloc[0].startswith("2024-03-07 09:30"), blotter
    assert sells["price"].iloc[0] == 42.8 and sells["liquidity_source"].iloc[0] == "daily_open"
    assert float(blotter[(blotter["symbol"] == "RRR") & (blotter["shares"] > 0)]["price"].iloc[0]) == 51.0       # the short is covered at the open
    assert rep["reconciliation"]["checks"]["engine_trade_pnl_max_abs_diff"] < 1e-6
    assert rep["reconciliation"]["trades_closed_in_window"]["unexplained"] < 1e-9
    # the position is flat before the 03-07 close: the 03-07 positions-history rows hold nothing
    hist = pd.read_csv(tmp_path / "forced" / "paper_ledger_positions_history.csv")
    assert (hist[hist["date"].astype(str).str.startswith("2024-03-07")]["shares"].abs().sum()) == 0

    def books_the_close(result, *args, **kwargs):            # without the exit_at column the ledger sells at the close
        return L.build_ledger(SimpleNamespace(trades=result.trades.drop(columns="exit_at"), daily=result.daily), *args, **kwargs)

    monkeypatch.setattr(run_bot, "build_ledger", books_the_close)
    bad = run_bot.run_replay("2024-03-01", "2024-03-08", pd.DataFrame(), prices, costs, legs=legs, corporate_actions=actions,
                             out_dir=tmp_path / "bad")
    assert bad["ok"] is False and bad["fills_match"] is False


# =================================================================================================
# G. a short REAL-data replay (skipped when the data files are not on this machine)
# =================================================================================================
def _real_data_present() -> bool:
    from src.config import DATA, RAW_DB
    need = [DATA / "model_data.csv", DATA / "ohlcv_daily.csv", DATA / "half_spread.csv"] + \
           [RAW_DB / "ohlcv-1m" / f"{s}.parquet" for s in ("MGM", "WYNN", "RRR", "BYD")]
    return all(p.exists() for p in need)


@pytest.mark.skipif(not _real_data_present(), reason="real price/minute files are not on this machine")
def test_real_data_replay_of_one_entry_to_exit_is_in_parity_with_the_real_engine(tmp_path):
    """Real Databento minute bars + yfinance dailies, real engine: 2024-02-15 .. 2024-03-04 contains sleeve A's
    entry (02-21), sleeve B's (03-01) and the exits at 03-01's close. Parity must hold fill for fill."""
    from src.lib.sleeves import load_model_data
    rep = run_bot.run_replay("2024-02-15", "2024-03-04", load_model_data(), PriceStore(), run_bot.default_costs(),
                             out_dir=tmp_path, write_reports=True)
    assert rep["ok"] is True, {k: rep[k] for k in ("per_symbol_diff", "fill_mismatches", "netting_aware_pnl_gap")}
    assert rep["fills_match"] and rep["holdings_match"] and rep["n_replay_fills"] > 0
    sources = pd.read_csv(tmp_path / "paper_ledger_fills.csv")["liquidity_source"]
    assert {"1m", "close"} <= set(sources), "entries on real minute bars, exits at the close"
    rec = rep["reconciliation"]
    assert rec["trades_closed_in_window"]["unexplained"] < 1e-6 and rec["checks"]["engine_trade_pnl_max_abs_diff"] < 1e-6
    assert (tmp_path / "replay_report.html").stat().st_size > 50_000


@pytest.mark.skipif(not _real_data_present(), reason="real price/minute files are not on this machine")
def test_real_data_replay_across_the_march_2020_forced_exit_is_in_parity_with_the_real_engine(tmp_path):
    """D48 on real data: the sleeve-B trade entered 2020-03-02 is still open when Nevada's closure order is announced and is
    closed at the OPEN of 2020-03-18 (exit rule open_on). The bot must sell at that open (a 09:30 minute-bar fill, not the
    16:00 close the frozen ledger books), stay in parity fill for fill, and the reconciliation must still add up."""
    from src.lib.sleeves import load_model_data
    rep = run_bot.run_replay("2020-02-24", "2020-03-24", load_model_data(), PriceStore(), run_bot.default_costs(),
                             out_dir=tmp_path, write_reports=True)
    assert rep["ok"] is True and rep["fills_match"] and rep["holdings_match"], {k: rep[k] for k in ("per_symbol_diff", "fill_mismatches")}
    fills = pd.read_csv(tmp_path / "paper_ledger_fills.csv")
    day = fills[fills["ts"].str.startswith("2020-03-18")]
    assert len(day) == 4 and day["ts"].str[11:16].eq("09:30").all() and day["liquidity_source"].eq("1m").all(), day
    assert set(day["symbol"]) == {"MGM", "WYNN", "RRR", "BYD"}
    assert rep["reconciliation"]["checks"]["engine_trade_pnl_max_abs_diff"] < 1e-6
    assert rep["reconciliation"]["trades_closed_in_window"]["unexplained"] < 1e-6
