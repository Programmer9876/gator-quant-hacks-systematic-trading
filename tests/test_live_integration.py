"""
Integration tests of the live pieces: loop (src/live/loop.py) <-> inventory step <-> executor <-> broker <-> dashboard.

Everything runs offline on a pretend clock (no real waiting) against the FakeBroker, or against WebullBroker with a small
in-memory stand-in for the Webull SDK. The fix list these tests pin down (notes/context/03_OPEN_ISSUES.md):
  (a) the loop checks the exchange calendar: no orders on weekends / holidays / early-close afternoons / a broken calendar;
  (b) the executor window outlasts the loop's last run (15:30 + 5 min, 12:30 + 5 on an early close), so a whole run sends;
  (c) a real broker gets max_quote_age_secs = 15 (loop check and executor);
  (d) the dashboard shows only the latest run's account_key;
  (e) WebullBroker.fills_since works from the order-detail call (and falls back to an estimate, clearly marked);
and then a whole scripted day on the FakeBroker (--replay) and the dashboard built from its log.
"""
import json
from types import SimpleNamespace

import pandas as pd
import pytest

import src  # noqa: F401
from src.config import ROOT
from src.live import dashboard as dash
from src.live import executor, loop
from src.live.broker import FakeBroker, WebullBroker

NYC = "America/New_York"
DAY = "2026-10-05"                  # a Monday
PAST = "2024-02-06"                 # a development-period Tuesday (replays refuse the 2025+ holdout)
MID = {"MGM": 40.01, "WYNN": 100.025, "RRR": 60.02, "BYD": 70.02}
BASE = {"MGM": (40.00, 40.02), "WYNN": (100.00, 100.05), "RRR": (60.00, 60.04), "BYD": (70.00, 70.04)}
ORDERS = [{"stock": "MGM", "usd": 40_100.0}, {"stock": "WYNN", "usd": -50_010.0}]       # BUY 1001 MGM @40.02, SELL 500 WYNN @100.00


def ny(text):
    return pd.Timestamp(text, tz=NYC)


def book():
    return {s: {"bid": b, "ask": a} for s, (b, a) in BASE.items()}


def always(orders):
    """A fake inventory.step that returns the same dollar orders at every call."""
    def step(state, inputs, params=None):
        return state, [dict(o) for o in orders], {"scripted": True}
    return step


def make_deps(step=None, kill=None, executor_fn=executor.execute, load_events=None, vol=None):
    return loop.make_deps(step=step or always(ORDERS), hour_volume=vol or (lambda s, ts: 10_000_000.0),
                          kill_active=kill or (lambda s, ts: False), executor=executor_fn,
                          daily_vol=lambda s, ts: 0.02, load_events=load_events or (lambda variant, path: pd.DataFrame()))


class Tick:
    """A pretend clock for single steps: sleep() moves time and re-quotes the broker (quote time = clock time)."""

    def __init__(self, broker, start):
        self.t, self.broker = ny(start), broker
        self.sleep(0)

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.t += pd.Timedelta(seconds=seconds)
        self.broker.set_quotes(book(), self.t)


def make_step_loop(tmp_path, when, deps=None, exec_params=None, positions=None, tick_cls=Tick, **cfg):
    """(LiveLoop, FakeBroker, Tick) ready to step() at `when`. exec_params default = what the CLI uses for a fake broker."""
    broker = FakeBroker(cash=1_000_000.0, positions=positions)
    tick = tick_cls(broker, when)
    params = loop.live_executor_params("fake") if exec_params is None else exec_params
    config = loop.Config(log_dir=tmp_path, send=cfg.pop("send", True), executor_params=params, **cfg)
    log = loop.DayLog(tmp_path / "day.jsonl")
    return loop.LiveLoop(broker, config, deps or make_deps(), log, now_fn=tick.now, sleep_fn=tick.sleep), broker, tick


# ---------------------------------------------------------------------------------------------
# (b) the executor window and the loop's last run
# ---------------------------------------------------------------------------------------------
def test_executor_window_end_inclusive_covers_the_whole_15_30_minute():
    inc = {"window_end_inclusive": True}
    assert executor.in_window(ny(DAY + " 15:30:00"), inc) and executor.in_window(ny(DAY + " 15:30:59"), inc)
    assert not executor.in_window(ny(DAY + " 15:31:00"), inc) and not executor.in_window(ny(DAY + " 09:59:59"), inc)
    assert executor.in_window(ny(DAY + " 10:00:00"), inc)
    assert not executor.in_window(ny(DAY + " 15:30:00"))                       # the plain executor keeps its strict end
    assert executor.window_bounds(ny(DAY + " 11:00"), inc)[1].tz_convert(NYC) == ny(DAY + " 15:31")


def test_the_last_run_at_15_30_sends_with_the_live_executor_params(tmp_path):
    lp, broker, _ = make_step_loop(tmp_path, DAY + " 15:30:10")
    rec = lp.step(ny(DAY + " 15:30:10"))
    assert rec["errors"] == [] and rec["market"] == "open"
    assert [(r["stock"], r["status"], r["filled"]) for r in rec["exec"]] == [("WYNN", "filled", 500), ("MGM", "filled", 1001)]
    assert broker.positions() == {"MGM": 1001, "WYNN": -500}


def test_a_strict_owner_window_end_still_wins_and_the_drop_is_loud(tmp_path):
    # the owner can pin the executor's end at 15:30 (strict): the 15:30:10 run then sends nothing, and says so as DROPPED
    lp, broker, _ = make_step_loop(tmp_path, DAY + " 15:30:10", exec_params={"window_end": "15:30"})
    rec = lp.step(ny(DAY + " 15:30:10"))
    assert broker.positions() == {} and sum("outside_window" in n and "DROPPED" in n for n in rec["notes"]) == 2


def test_a_bare_executor_keeps_its_strict_15_30_end():
    broker = FakeBroker(cash=1_000_000.0)
    tick = Tick(broker, DAY + " 15:30:10")
    res = executor.execute(broker, "MGM", "BUY", 10, {"now_fn": tick.now, "sleep_fn": tick.sleep})
    assert res["status"] == "outside_window" and broker.positions() == {}


def test_the_executor_window_is_last_run_plus_the_step_budget(tmp_path):
    """Normal day: 15:30 + 5 min = 15:35 (close - 25 min). Early close (13:00): 12:30 + 5 = 12:35. The owner's setting wins."""
    lp, _, _ = make_step_loop(tmp_path, "2026-11-27 12:30")
    assert lp._exec_params(ny("2026-11-27 12:30"))["window_end"] == "12:35"      # day after Thanksgiving, closes 13:00
    assert lp._exec_params(ny(DAY + " 12:30"))["window_end"] == "15:35"
    assert lp._exec_params(ny(DAY + " 12:30"))["window_end_inclusive"] is True
    explicit, _, _ = make_step_loop(tmp_path / "x", "2026-11-27 12:30", exec_params={"window_end": "12:15"})
    assert explicit._exec_params(ny("2026-11-27 12:30"))["window_end"] == "12:15"   # the owner's setting wins


class SlowTick(Tick):
    """Tick whose quotes show 1 share at the touch: every order fills a little and waits its full touch_wait_secs (30 s)."""

    def sleep(self, seconds):
        self.t += pd.Timedelta(seconds=seconds)
        self.broker.set_quotes({s: {**q, "bid_size": 1, "ask_size": 1} for s, q in book().items()}, self.t)


@pytest.mark.parametrize("when", [DAY + " 15:30:00", DAY + " 15:30:59", "2026-11-27 12:30:00"])
def test_slow_fills_at_the_last_run_still_place_every_order(tmp_path, when):
    """Defect (b): four slow buys at the last run (30 s each) used to run past the window end and lose orders 3 and 4."""
    four = [{"stock": s, "usd": 20_000.0} for s in ("MGM", "WYNN", "RRR", "BYD")]
    lp, broker, _ = make_step_loop(tmp_path, when, deps=make_deps(step=always(four)), tick_cls=SlowTick)
    rec = lp.step(ny(when))
    assert sorted(c[1] for c in broker.calls if c[0] == "place_limit") == ["BYD", "MGM", "RRR", "WYNN"]
    assert not rec["errors"] and not any("outside_window" in n for n in rec["notes"])


# ---------------------------------------------------------------------------------------------
# (a) the exchange calendar
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("when,why", [
    ("2026-10-03 11:00", "not an NYSE trading day"),       # Saturday
    ("2026-10-04 11:00", "not an NYSE trading day"),       # Sunday
    ("2026-11-26 11:00", "not an NYSE trading day"),       # Thanksgiving
    ("2026-12-25 11:00", "not an NYSE trading day"),       # Christmas
    ("2026-11-27 12:45", "10:00-12:30"),                   # early close (13:00): after the last run
    ("2026-11-27 14:00", "10:00-12:30"),                   # early close: after the close
    (DAY + " 09:45", "10:00-15:30"),
    (DAY + " 15:31", "10:00-15:30"),
])
def test_nothing_is_sent_when_the_calendar_says_no(tmp_path, when, why):
    lp, broker, _ = make_step_loop(tmp_path, when)
    rec = lp.step(ny(when))
    assert rec["errors"] == [] and why in rec["market"]
    assert broker.calls == [] and broker.positions() == {} and "exec" not in rec
    assert any("nothing sent" in n for n in rec["notes"])
    assert [r["usd"] for r in rec["orders"]] == [40_100.0, -50_010.0]            # it still plans and logs
    assert loop.order_gate(ny(when)) == rec["market"]


@pytest.mark.parametrize("when", [DAY + " 10:00", DAY + " 15:30:10", "2026-11-27 10:00", "2026-11-27 12:30:10"])
def test_orders_go_out_inside_the_order_window_incl_early_close_last_run(tmp_path, when):
    lp, broker, _ = make_step_loop(tmp_path, when)
    rec = lp.step(ny(when))
    assert rec["errors"] == [] and rec["market"] == "open"
    assert broker.positions() == {"MGM": 1001, "WYNN": -500}


def test_schedule_and_gate_agree_on_normal_and_early_close_days():
    assert [t.strftime("%H:%M") for t in loop.scheduled_times(DAY)][-1] == "15:30"
    assert [t.strftime("%H:%M") for t in loop.scheduled_times("2026-11-27")][-1] == "12:30"
    assert loop.scheduled_times("2026-11-26") == [] and loop.scheduled_times("2026-10-03") == []
    assert loop.last_run_time(DAY) == (15, 30) and loop.last_run_time("2026-12-24") == (12, 30)
    assert loop.last_run_time("2026-10-03") is None
    for t in loop.scheduled_times("2026-11-27"):
        assert loop.order_gate(t) == ""
    assert loop.order_gate(ny(DAY + " 15:30:59")) == "" and loop.order_gate(ny(DAY + " 15:31:00")) != ""


def test_an_unreadable_calendar_fails_closed(tmp_path, monkeypatch):
    import src.lib.calendar as cal

    def boom(day):
        raise RuntimeError("calendar library broke")
    monkeypatch.setattr(cal, "is_trading_day", boom)
    assert "could not be read" in loop.order_gate(ny(DAY + " 11:00"))
    lp, broker, _ = make_step_loop(tmp_path, DAY + " 11:00")
    rec = lp.step(ny(DAY + " 11:00"))
    assert broker.calls == [] and "could not be read" in rec["market"]


def test_ignore_hours_lifts_the_gate_for_smoke_tests(tmp_path):
    lp, broker, _ = make_step_loop(tmp_path, "2026-10-03 11:00", ignore_hours=True)      # a Saturday
    rec = lp.step(ny("2026-10-03 11:00"))
    assert rec["errors"] == [] and rec["market"] == "open"
    assert broker.positions() == {"MGM": 1001, "WYNN": -500}                            # the executor's window was lifted too


def test_the_kill_switch_flatten_waits_for_the_market(tmp_path):
    kill = lambda s, ts: s == "MGM"                                                      # noqa: E731
    lp, broker, _ = make_step_loop(tmp_path, "2026-10-03 11:00", deps=make_deps(kill=kill), positions={"MGM": 100})
    rec = lp.step(ny("2026-10-03 11:00"))                                                # Saturday
    assert "market closed" in rec["flatten_left"]["MGM"]["why"] and "flatten" not in rec and rec["halted"] is None
    assert broker.positions() == {"MGM": 100} and "100 shares are still held" in rec["alerts"][0][1]
    lp2, broker2, _ = make_step_loop(tmp_path / "mon", DAY + " 11:00", deps=make_deps(kill=kill), positions={"MGM": 100})
    lp2.step(ny(DAY + " 11:00"))                                                         # Monday: flattened, and the BUY of MGM in ORDERS is not sent
    assert broker2.positions() == {"WYNN": -500}


def test_a_whole_early_close_day_runs_six_steps_and_the_last_one_sends(tmp_path):
    rep = loop.ReplayDay("2026-11-27", price_fn=lambda s, ts: MID[s])
    cfg = loop.Config(log_dir=tmp_path, send=True, executor_params=loop.live_executor_params("fake"))
    code = loop.run_day(cfg, rep.broker, make_deps(step=always([{"stock": "MGM", "usd": 5_000.0}])), rep.now, rep.sleep, say=lambda m: None)
    recs = loop.DayLog(tmp_path / "2026-11-27.jsonl").read()
    steps = [r for r in recs if r["kind"] == "step"]
    assert code == 0 and [r["ts"][11:16] for r in steps] == ["10:00", "10:30", "11:00", "11:30", "12:00", "12:30"]
    assert all(r["market"] == "open" and r["errors"] == [] for r in steps)
    assert all(r["exec"][0]["status"] == "filled" for r in steps)                       # incl. 12:30 (window end 12:30 inclusive)
    assert rep.broker.positions() == {"MGM": 6 * int(5_000 // 40.02)}


def test_run_day_does_nothing_on_a_holiday(tmp_path):
    broker = FakeBroker(cash=1_000_000.0)
    out = []
    code = loop.run_day(loop.Config(log_dir=tmp_path, send=True), broker, make_deps(), lambda: ny("2026-11-26 10:00"),
                        lambda s: None, say=out.append)
    assert code == loop.EXIT_OK and "not a trading day" in out[0] and broker.calls == []


# ---------------------------------------------------------------------------------------------
# (c) quote age
# ---------------------------------------------------------------------------------------------
def test_live_executor_params_and_the_cli_wiring(tmp_path):
    assert loop.live_executor_params("fake") == {"window_end_inclusive": True}
    assert loop.live_executor_params("webull") == {"window_end_inclusive": True, "max_quote_age_secs": 15.0}
    seen = []

    def spy(broker, stock, side, shares, params=None):
        seen.append(params)
        return {"stock": stock, "side": side, "status": "filled", "error": None}
    broker = FakeBroker(cash=1_000_000.0)
    broker.set_quotes(book(), ny(DAY + " 11:00"))
    code = loop.main(["--paper", "--once", "--log-dir", str(tmp_path)], broker=broker, deps=make_deps(executor_fn=spy),
                     now_fn=lambda: ny(DAY + " 11:00"), sleep_fn=lambda s: None)
    assert code == 0 and seen[0]["max_quote_age_secs"] == 15.0 and seen[0]["window_end_inclusive"] is True


def test_a_stale_quote_is_stopped_by_the_loop_check_and_by_the_executor(tmp_path):
    stale = {s: {"bid": b, "ask": a, "ts": ny(DAY + " 10:00:00")} for s, (b, a) in BASE.items()}     # 20 s old at 10:00:20
    # (1) the loop's own check (15 s on a live broker) skips the stock
    lp, broker, tick = make_step_loop(tmp_path / "a", DAY + " 10:00:20", max_quote_age_s=15.0)
    broker.set_quotes(stale, ny(DAY + " 10:00:20"))
    rec = lp.step(ny(DAY + " 10:00:20"))
    assert "20 s old" in rec["quotes"]["MGM"]["problem"] and broker.calls == [] and rec["errors"] == []
    # (2) loop check off, executor limit 15 s (as main() sets for Webull): the executor refuses and nothing is sent
    lp2, broker2, _ = make_step_loop(tmp_path / "b", DAY + " 10:00:20", exec_params=loop.live_executor_params("webull"),
                                     max_quote_age_s=float("inf"))
    broker2.set_quotes(stale, ny(DAY + " 10:00:20"))
    rec2 = lp2.step(ny(DAY + " 10:00:20"))
    assert broker2.calls == [] and sum("executor status no_quote" in n for n in rec2["notes"]) == 2
    # (3) a fresh quote passes both
    lp3, broker3, _ = make_step_loop(tmp_path / "c", DAY + " 10:00:20", exec_params=loop.live_executor_params("webull"),
                                     max_quote_age_s=15.0)
    assert lp3.step(ny(DAY + " 10:00:20"))["errors"] == [] and broker3.positions() == {"MGM": 1001, "WYNN": -500}


# ---------------------------------------------------------------------------------------------
# the executor's orders are written to the day log
# ---------------------------------------------------------------------------------------------
def test_orders_and_cancels_placed_by_the_executor_are_logged_and_the_broker_is_restored(tmp_path):
    def resting(broker, stock, side, shares, params=None):
        oid = broker.place_limit(stock, side, shares, 20.0 if side == "BUY" else 500.0, "rest")        # never fills
        broker.cancel(oid)
        return {"stock": stock, "side": side, "status": "unfilled", "error": None}
    lp, broker, _ = make_step_loop(tmp_path, DAY + " 10:00", deps=make_deps(executor_fn=resting))
    lp.step(ny(DAY + " 10:00"))
    recs = lp.log.read()
    orders, cancels = [r for r in recs if r["kind"] == "order"], [r for r in recs if r["kind"] == "cancel"]
    assert [(o["stock"], o["side"], o["shares"], o["tag"]) for o in orders] == [("WYNN", "SELL", 500, "rest"), ("MGM", "BUY", 1001, "rest")]
    assert {c["order_id"] for c in cancels} == {o["order_id"] for o in orders} and all(o["ref_price"] for o in orders)
    assert "place_limit" not in vars(broker) and "cancel" not in vars(broker)                       # patched only while the executor works

    def broken(broker, stock, side, shares, params=None):
        raise RuntimeError("executor bug")
    lp2, broker2, _ = make_step_loop(tmp_path / "x", DAY + " 10:00", deps=make_deps(executor_fn=broken))
    rec = lp2.step(ny(DAY + " 10:00"))
    assert "executor bug" in rec["errors"][0] and "place_limit" not in vars(broker2)


# ---------------------------------------------------------------------------------------------
# (d) the dashboard shows only the latest run's account
# ---------------------------------------------------------------------------------------------
A, B = "fakebroker:paper|dry-run", "webull:paper:ab12cd34|paper"


def put(directory, name, lines):
    (directory / name).write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")


def two_runs():
    q = {"MGM": {"bid": 40.0, "ask": 40.02}}
    return [
        {"kind": "account", "ts": "2026-10-05T13:00:00Z", "cash": 111.0, "positions": {"MGM": 1}},        # before any begin
        {"kind": "begin", "ts": "2026-10-05T14:00:00Z", "account_key": A, "mode": "dry-run"},
        {"kind": "account", "ts": "2026-10-05T14:00:01Z", "cash": 1_000_000.0, "positions": {"MGM": 0}},
        {"kind": "step", "ts": "2026-10-05T14:00:02Z", "orders": [], "quotes": q, "market": "open"},
        {"kind": "end", "ts": "2026-10-05T14:00:03Z", "reason": "once_done"},
        {"kind": "begin", "ts": "2026-10-05T15:00:00Z", "account_key": B, "mode": "paper"},
        {"kind": "account", "ts": "2026-10-05T15:00:01Z", "cash": 500_000.0, "positions": {"MGM": 10}},
        {"kind": "step", "ts": "2026-10-05T15:00:02Z", "orders": [{"stock": "MGM", "usd": 400.0}], "quotes": q, "market": "open"},
        {"kind": "fill", "ts": "2026-10-05T15:00:03Z", "order_id": "x1", "stock": "MGM", "side": "BUY", "shares": 10, "price": 40.02,
         "fee": 0.0},
    ]


def view(directory, now="2026-10-05T16:00:00Z"):
    return dash.build(directory, directory / "d.html", None, now=now, kill_lookup=None)


def row_of(v, stock):
    return [r for r in v["rows"] if r["stock"] == stock][0]


def test_dashboard_shows_only_the_latest_runs_account(tmp_path):
    put(tmp_path, "2026-10-05.jsonl", two_runs())
    v = view(tmp_path)
    assert v["account"] == B and v["cash"] == 500_000.0 and row_of(v, "MGM")["shares"] == 10
    assert len(v["fills"]) == 1 and v["hidden"] == 5                          # 1 line before any begin + the 4 of the dry run
    assert any("left out" in t for _, t in v["alerts"])
    assert B in (tmp_path / "d.html").read_text(encoding="utf-8")
    # the dry run is the NEWEST begin (later time, although it sits earlier in the file): its numbers, none of the paper account's
    later = [dict(r, ts=r["ts"].replace("T14:", "T17:")) if "T14:" in r["ts"] else r for r in two_runs()]
    put(tmp_path, "2026-10-05.jsonl", later)
    v2 = view(tmp_path, "2026-10-05T18:00:00Z")
    assert v2["account"] == A and v2["cash"] == 1_000_000.0 and row_of(v2, "MGM")["shares"] == 0 and v2["fills"] == []


def test_dashboard_picks_the_newest_begin_across_files_and_ignores_unlabelled_logs(tmp_path):
    put(tmp_path, "2026-10-02.jsonl", [{"kind": "begin", "ts": "2026-10-02T14:00:00Z", "account_key": A},
                                      {"kind": "account", "ts": "2026-10-02T14:00:01Z", "cash": 7.0, "positions": {}}])
    put(tmp_path, "2026-10-05.jsonl", [{"kind": "begin", "ts": "2026-10-05T14:00:00Z", "account_key": B},
                                      {"kind": "account", "ts": "2026-10-05T14:00:01Z", "cash": 9.0, "positions": {}}])
    v = view(tmp_path)
    assert v["account"] == B and v["cash"] == 9.0 and v["hidden"] == 2
    old = tmp_path / "old"
    old.mkdir()
    put(old, "x.jsonl", [{"type": "account", "ts": "2026-10-05T14:00:01Z", "cash": 5.0, "positions": {}}])    # no begin at all
    v2 = view(old)
    assert v2["account"] is None and v2["hidden"] == 0 and v2["cash"] == 5.0


def test_dashboard_halt_alert_until_a_newer_begin(tmp_path):
    lines = two_runs() + [{"kind": "halt", "ts": "2026-10-05T15:30:00Z", "reason": "kill_switch", "detail": "active for MGM",
                           "account_key": B}]
    put(tmp_path, "2026-10-05.jsonl", lines)
    crit = [t for lvl, t in view(tmp_path)["alerts"] if lvl == "crit"]
    assert any("HALTED" in t and "kill_switch" in t and "active for MGM" in t for t in crit)
    put(tmp_path, "2026-10-05.jsonl", lines + [{"kind": "begin", "ts": "2026-10-05T15:45:00Z", "account_key": B}])
    assert not any("HALTED" in t for _, t in view(tmp_path)["alerts"])


def test_dashboard_reports_errors_and_a_closed_market_from_the_last_step(tmp_path):
    q = {"MGM": {"bid": 40.0, "ask": 40.02}}
    put(tmp_path, "2026-10-03.jsonl", [
        {"kind": "begin", "ts": "2026-10-03T15:00:00Z", "account_key": A},
        {"kind": "step", "ts": "2026-10-03T15:00:02Z", "orders": [{"stock": "MGM", "usd": 400.0}], "quotes": q,
         "market": "Sat 2026-10-03 is not an NYSE trading day (weekend or holiday)", "errors": ["broker: positions failed"]}])
    texts = [t for _, t in view(tmp_path, "2026-10-03T15:01:00Z")["alerts"]]
    assert any("Last step had errors" in t and "positions failed" in t for t in texts)
    assert any("cannot be sent" in t and "not an NYSE trading day" in t for t in texts)


def test_dashboard_market_open_knows_holidays_and_early_closes():
    assert dash.market_open_now(pd.Timestamp("2026-10-05 14:00", tz="UTC"))              # Monday 10:00 EDT
    assert not dash.market_open_now(pd.Timestamp("2026-11-26 15:00", tz="UTC"))          # Thanksgiving 10:00 EST
    assert dash.market_open_now(pd.Timestamp("2026-11-27 16:00", tz="UTC"))              # 11:00 on the early close
    assert not dash.market_open_now(pd.Timestamp("2026-11-27 18:30", tz="UTC"))          # 13:30: closed at 13:00
    assert not dash.market_open_now(pd.Timestamp("2026-10-03 15:00", tz="UTC"))          # Saturday


def test_two_loop_runs_of_one_day_do_not_mix_in_the_dashboard(tmp_path):
    # a dry run and then a --paper run (same fake broker class, same date, same file): the page shows only the second
    deps = make_deps()
    for send, when in ((False, "11:00"), (True, "11:30")):
        broker = FakeBroker(cash=1_000_000.0)
        broker.set_quotes(book(), ny(DAY + " " + when))
        cfg = loop.Config(log_dir=tmp_path, send=send, once=True, executor_params=loop.live_executor_params("fake"))
        t = ny(DAY + " " + when)
        assert loop.run_day(cfg, broker, deps, lambda t=t: t, lambda s: None, say=lambda m: None) == 0
    v = view(tmp_path, "2026-10-05T16:00:00Z")
    assert v["account"] == "fakebroker:paper|paper" and v["hidden"] > 0
    assert row_of(v, "MGM")["shares"] == 1001 and len(v["fills"]) == 2


# ---------------------------------------------------------------------------------------------
# (e) WebullBroker.fills_since on a stand-in for the Webull SDK
# ---------------------------------------------------------------------------------------------
class Resp:
    def __init__(self, data, status=200):
        self._data, self.status_code, self.text = data, status, json.dumps(data)

    def json(self):
        return self._data


class WebullSim:
    """A pretend Webull paper account behind the SDK call names WebullBroker uses. Orders fill when you call fill()
    (or on their first order-detail call with auto_fill). detail: 'standard' field names, 'odd' (unknown names) or None."""

    def __init__(self, detail="standard", auto_fill=False):
        self.detail, self.auto_fill = detail, auto_fill
        self.orders, self.pos, self.detail_calls = {}, {}, []
        order_v3 = {"place_order": self.place_order, "cancel_order": self.cancel_order, "get_order_open": self.get_order_open}
        if detail:
            order_v3["get_order_detail"] = self.get_order_detail
        self.trade = SimpleNamespace(
            account_v2=SimpleNamespace(get_account_position=self.get_account_position,
                                       get_account_balance=lambda acct: Resp({"total_cash_balance": "1000000"})),
            order_v3=SimpleNamespace(**order_v3))
        self.data = SimpleNamespace(market_data=SimpleNamespace(get_snapshot=self.get_snapshot))

    def clients(self):
        return self.trade, self.data, "ACC1"

    def get_snapshot(self, symbols, category):
        return Resp([{"symbol": s, "bid": str(BASE[s][0]), "ask": str(BASE[s][1]), "bid_size": "100000", "ask_size": "100000",
                      "price": str(MID[s])} for s in symbols])

    def get_account_position(self, acct):
        return Resp([{"symbol": s, "quantity": str(q), "market_value": str(q * 40.0)} for s, q in self.pos.items() if q])

    def place_order(self, acct, orders):
        o = orders[0]
        self.orders[o["client_order_id"]] = {"symbol": o["symbol"], "side": o["side"], "quantity": int(o["quantity"]),
                                             "limit_price": float(o["limit_price"]), "filled": 0, "avg": None, "status": "WORKING"}
        return Resp({"order_id": "W" + o["client_order_id"][:6]})

    def fill(self, cid, qty, price):
        o = self.orders[cid]
        o["avg"] = price if o["avg"] is None else (o["avg"] * o["filled"] + price * qty) / (o["filled"] + qty)
        o["filled"] += qty
        o["status"] = "FILLED" if o["filled"] >= o["quantity"] else "PARTIAL_FILLED"
        self.pos[o["symbol"]] = self.pos.get(o["symbol"], 0) + (qty if o["side"] == "BUY" else -qty)

    def cancel_order(self, acct, cid):
        o = self.orders.get(cid)
        if o is None or o["status"] == "FILLED":
            raise RuntimeError("order cannot be cancelled")
        o["status"] = "CANCELED"
        return Resp({"ok": 1})

    def get_order_open(self, acct):
        return Resp({"orders": [{"client_order_id": c, "symbol": o["symbol"], "side": o["side"],
                                 "quantity": str(o["quantity"] - o["filled"]), "limit_price": str(o["limit_price"])}
                                for c, o in self.orders.items() if o["status"] in ("WORKING", "PARTIAL_FILLED")]})

    def get_order_detail(self, acct, cid):
        self.detail_calls.append(cid)
        o = self.orders[cid]
        if self.auto_fill and o["status"] == "WORKING":
            self.fill(cid, o["quantity"], o["limit_price"])
            o = self.orders[cid]
        if self.detail == "odd":
            return Resp({"orders": [{"client_order_id": cid, "status": o["status"], "qty_done": str(o["filled"])}]})
        row = {"client_order_id": cid, "symbol": o["symbol"], "side": o["side"], "status": o["status"],
               "quantity": str(o["quantity"]), "filled_quantity": str(o["filled"])}
        if o["avg"] is not None:
            row["filled_price"] = str(o["avg"])
        return Resp({"orders": [row]})


def webull(tmp_path, sim, confirmed=False, now_fn=None):
    env = tmp_path / ".env"                                    # never the owner's real .env
    env.write_text("WEBULL_ACCOUNT_TYPE=paper\n" + ("WEBULL_FILLS_CONFIRMED=yes\n" if confirmed else ""), encoding="utf-8")
    return WebullBroker(env_path=env, clients=sim.clients(), paper=True, pause_s=0, now_fn=now_fn)


def test_webull_fills_from_order_details_partial_then_full(tmp_path):
    sim = WebullSim()
    b = webull(tmp_path, sim)
    oid = b.place_limit("MGM", "BUY", 10, 40.05, "t1")
    assert b.fills_since(None) == []                                           # nothing filled yet
    sim.fill(oid, 4, 40.00)
    [f1] = b.fills_since(None)
    assert (f1["order_id"], f1["stock"], f1["side"], f1["shares"], f1["price"], f1["tag"]) == (oid, "MGM", "BUY", 4, 40.0, "t1")
    assert f1["fee"] == 0.0 and f1["estimated"] is False and isinstance(f1["ts"], pd.Timestamp)
    assert b.fills_since(None) == [f1]                                         # nothing new: not counted twice
    sim.fill(oid, 6, 40.05)                                                    # average of 10 is now 40.03
    fills = b.fills_since(None)
    assert [f["shares"] for f in fills] == [4, 6] and fills[1]["price"] == pytest.approx(40.05)   # price of just the new part
    assert b.fills_since(fills[0]["ts"]) == [fills[1]]                         # strictly after
    n = len(sim.detail_calls)
    b.fills_since(None)
    assert len(sim.detail_calls) == n                                          # a FILLED order is not asked about again
    assert "needs paper-account check" in b.fills_note and b.fills_confirmed is False


def test_webull_cancelled_order_gets_one_last_look_then_is_final(tmp_path):
    sim = WebullSim()
    b = webull(tmp_path, sim)
    oid = b.place_limit("MGM", "BUY", 10, 40.05, "t")
    sim.fill(oid, 3, 40.0)
    assert b.cancel(oid) is True
    assert [f["shares"] for f in b.fills_since(None)] == [3]
    n = len(sim.detail_calls)
    b.fills_since(None)
    assert len(sim.detail_calls) == n


def test_webull_fills_fall_back_to_a_marked_estimate_when_the_reply_has_unknown_fields(tmp_path):
    sim = WebullSim(detail="odd")
    b = webull(tmp_path, sim)
    buy = b.place_limit("MGM", "BUY", 10, 40.05, "b")
    sim.fill(buy, 4, 40.00)
    [f] = b.fills_since(None)
    assert (f["order_id"], f["shares"], f["price"], f["estimated"]) == (buy, 4, 40.05, True)      # priced at the limit
    assert "ESTIMATED" in b.fills_note and "needs paper-account check" in b.fills_note
    sim.fill(buy, 6, 40.00)
    assert [(x["order_id"], x["shares"]) for x in b.fills_since(None)] == [(buy, 4), (buy, 6)]
    sell = b.place_limit("MGM", "SELL", 3, 40.0, "s")
    sim.fill(sell, 3, 40.0)
    got = [(x["order_id"], x["shares"]) for x in b.fills_since(None)]
    assert got == [(buy, 4), (buy, 6), (sell, 3)]                              # first-in-first-out per side, nothing double counted
    assert [(x["order_id"], x["shares"]) for x in b.fills_since(None)] == got


def test_webull_without_an_order_detail_call_says_not_implemented(tmp_path):
    sim = WebullSim(detail=None)
    b = webull(tmp_path, sim)
    b.place_limit("MGM", "BUY", 10, 40.05, "b")
    with pytest.raises(NotImplementedError, match="paper-account check"):
        b.fills_since(None)


def test_webull_fills_confirmed_flag_comes_from_the_env_file(tmp_path):
    assert webull(tmp_path, WebullSim()).fills_confirmed is False
    ok = tmp_path / "ok"
    ok.mkdir()
    assert webull(ok, WebullSim(), confirmed=True).fills_confirmed is True
    assert FakeBroker().fills_confirmed is True


def test_executor_touch_order_through_webull_broker_end_to_end(tmp_path):
    sim = WebullSim(auto_fill=True)
    b = webull(tmp_path, sim)
    t = SimpleNamespace(t=ny(DAY + " 11:00"))
    res = executor.execute(b, "MGM", "BUY", 10, {"enforce_window": False, "now_fn": lambda: t.t,
                                                 "sleep_fn": lambda s: setattr(t, "t", t.t + pd.Timedelta(seconds=s))})
    assert res["status"] == "filled" and res["filled"] == 10 and res["error"] is None and res["avg_price"] == 40.02
    assert sim.pos == {"MGM": 10} and b.open_orders() == []


def test_the_loop_runs_a_paper_step_on_the_webull_stand_in(tmp_path):
    t = SimpleNamespace(t=ny(DAY + " 10:30"))
    now = lambda: t.t                                                           # noqa: E731
    sim = WebullSim(auto_fill=True)
    b = webull(tmp_path, sim, now_fn=now)                                       # quotes / fills are stamped with the pretend clock
    cfg = loop.Config(log_dir=tmp_path, send=True, once=True, max_quote_age_s=loop.LIVE_QUOTE_AGE_S,
                      executor_params={"window_end_inclusive": True, "touch_wait_secs": 10.0})
    sleep = lambda s: setattr(t, "t", t.t + pd.Timedelta(seconds=s))            # noqa: E731
    assert loop.run_day(cfg, b, make_deps(), now, sleep, say=lambda m: None) == 0
    recs = loop.DayLog(tmp_path / (DAY + ".jsonl")).read()
    [step] = [r for r in recs if r["kind"] == "step"]
    assert step["errors"] == [] and sim.pos == {"MGM": 1001, "WYNN": -500}
    assert [(r["stock"], r["side"], r["filled"]) for r in step["exec"]] == [("WYNN", "SELL", 500), ("MGM", "BUY", 1001)]
    assert any("fills are a best guess" in n for n in step["notes"])            # not confirmed -> the log says so
    assert sorted(r["shares"] for r in recs if r["kind"] == "fill") == [500, 1001]
    assert len([r for r in recs if r["kind"] == "order"]) == 2 and [r for r in recs if r["kind"] == "snapshot"][0]["positions"]["MGM"] == 1001
    assert recs[0]["account_key"].startswith("webull:paper:") and recs[0]["account_key"].endswith("|paper")


def test_preflight_allows_only_the_touch_executor_until_fills_are_confirmed(tmp_path):
    log = loop.DayLog(tmp_path / "d.jsonl")
    now = ny(DAY + " 11:00")
    twap = loop.Config(log_dir=tmp_path, send=True, executor_params={"mode": "twap"})
    touch = loop.Config(log_dir=tmp_path, send=True, executor_params={"mode": "touch"})
    unconfirmed = webull(tmp_path, WebullSim())
    why = loop.preflight(twap, unconfirmed, make_deps(), log, now)
    assert len(why) == 1 and "not confirmed" in why[0] and "--executor-mode touch" in why[0]
    assert loop.preflight(touch, unconfirmed, make_deps(), log, now) == []
    sub = tmp_path / "ok"
    sub.mkdir()
    assert loop.preflight(twap, webull(sub, WebullSim(), confirmed=True), make_deps(), log, now) == []
    assert loop.preflight(twap, FakeBroker(), make_deps(), log, now) == []
    once = loop.Config(log_dir=tmp_path, send=True, once=True)
    why = loop.preflight(once, FakeBroker(), make_deps(), log, ny("2026-11-26 11:00"))      # Thanksgiving
    assert len(why) == 1 and "10:00-15:30" in why[0] and "not an NYSE trading day" in why[0]


# ---------------------------------------------------------------------------------------------
# a whole scripted day on the FakeBroker (--replay) with the real inventory step, executor and dashboard
# ---------------------------------------------------------------------------------------------
def drift(stock, ts):
    """A made-up price path: +0.5% over the session, the same shape for every stock."""
    t = loop.as_ny(ts)
    return MID[stock] * (1 + 0.005 * max(0, min(390, t.hour * 60 + t.minute - 570)) / 390)


def abc_events():
    """One monthly-sleeve event per stock, public at the previous close: long MGM+WYNN, short RRR+BYD (balanced)."""
    rows = [("A", "e%d" % i, pd.Timestamp("2024-02-05 21:00", tz="UTC"), s, d, 1.0)
            for i, (s, d) in enumerate([("MGM", 1), ("WYNN", 1), ("RRR", -1), ("BYD", -1)])]
    return pd.DataFrame(rows, columns=["source", "event_id", "info_ts", "stock", "direction", "strength"])


def real_inventory_deps(events):
    inventory = pytest.importorskip("src.bot.inventory")
    return make_deps(step=inventory.step, load_events=lambda variant, path: events)


def play(tmp_path, deps, day=PAST, price_fn=drift, send=True, **cfg):
    rep = loop.ReplayDay(day, price_fn=price_fn)
    config = loop.Config(log_dir=tmp_path, send=send, executor_params=loop.live_executor_params("live"),
                         max_quote_age_s=loop.LIVE_QUOTE_AGE_S, **cfg)
    out = []
    code = loop.run_day(config, rep.broker, deps, rep.now, rep.sleep, say=out.append)
    return code, loop.DayLog(tmp_path / (day + ".jsonl")).read(), rep, out


def test_full_scripted_day_with_the_real_inventory_step(tmp_path):
    code, recs, rep, out = play(tmp_path, real_inventory_deps(abc_events()))
    steps = [r for r in recs if r["kind"] == "step"]
    assert code == 0 and out[-1].startswith("END: day_complete after 12 step")
    assert [r["ts"][11:16] for r in steps] == ["10:00", "10:30", "11:00", "11:30", "12:00", "12:30", "13:00", "13:30",
                                               "14:00", "14:30", "15:00", "15:30"]
    assert all(r["errors"] == [] and r["market"] == "open" and r["kill_active"] == dict.fromkeys(loop.STOCKS, False) for r in steps)
    # the first step: the inventory asks for ~$99k in each stock (signal 0.5 ** (0.0769 / 6) = 0.991 x $100k), balanced long / short
    first = {r["stock"]: r for r in steps[0]["share_orders"]}
    assert [first[s]["side"] for s in loop.STOCKS] == ["BUY", "BUY", "SELL", "SELL"]
    assert all(abs(r["usd"]) == pytest.approx(99_110, rel=0.01) for r in first.values())
    assert all(e["status"] == "filled" for r in steps for e in r.get("exec", []))
    # every order has exactly one fill, inside the order window, and the executor's orders carry the loop's arrival mid
    orders, fills = [r for r in recs if r["kind"] == "order"], [r for r in recs if r["kind"] == "fill"]
    assert len(orders) == len(fills) > 12 and {o["order_id"] for o in orders} == {f["order_id"] for f in fills}
    for o in orders:
        t = pd.Timestamp(o["ts"]).tz_convert(NYC)
        assert (10, 0) <= (t.hour, t.minute) <= (15, 30) and o["ref_price"] > 0
    # the log's last snapshot is the fake account's real state
    snap = [r for r in recs if r["kind"] == "snapshot"][-1]
    summary = rep.summary()
    assert {s: int(n) for s, n in snap["positions"].items() if n} == summary["positions"]
    assert snap["equity"] == pytest.approx(summary["equity"]) and summary["gross"] <= 800_000.0
    assert recs[0]["kind"] == "begin" and recs[0]["account_key"] == "fakebroker:replay-2024-02-06:paper|paper" and recs[-1]["reason"] == "day_complete"
    # ... and the dashboard built from that log tells the same story
    v = dash.build(tmp_path, tmp_path / "dashboard.html", None, now="2024-02-06T21:00:00Z", kill_lookup=None)
    assert v["alerts"] == [] and v["account"] == "fakebroker:replay-2024-02-06:paper|paper" and len(v["fills"]) == len(fills)
    assert v["equity"] == pytest.approx(summary["equity"]) and v["gross"] == pytest.approx(summary["gross"], rel=0.02)
    assert (tmp_path / "dashboard.html").read_text(encoding="utf-8").count("<tr>") > 10


def test_full_scripted_day_dry_run_sends_nothing(tmp_path):
    code, recs, rep, out = play(tmp_path, real_inventory_deps(abc_events()), send=False)
    steps = [r for r in recs if r["kind"] == "step"]
    assert code == 0 and len(steps) == 12 and rep.broker.calls == [] and rep.broker.positions() == {}
    assert all("exec" not in r and r["errors"] == [] for r in steps) and recs[0]["account_key"] == "fakebroker:replay-2024-02-06:paper|dry-run"
    assert not [r for r in recs if r["kind"] in ("order", "fill", "snapshot")]
    assert any("dry run" in n for n in steps[0]["notes"])


def test_the_loss_limit_stops_a_replayed_day_and_the_kill_switch_only_its_stock(tmp_path):
    fall = lambda s, ts: drift(s, ts) * (0.8 if loop.as_ny(ts) >= ny(PAST + " 11:00") else 1.0)       # noqa: E731
    code, recs, rep, _ = play(tmp_path / "loss", real_inventory_deps(abc_events()), price_fn=fall)
    halt = [r for r in recs if r["kind"] == "halt"]
    # the book is balanced, so a 20% fall of EVERYTHING nets out: no loss stop, a sanity check of the neutral book
    assert code == 0 and not halt
    one_way = lambda s, ts: drift(s, ts) * ((0.5 if s in ("MGM", "WYNN") else 1.0) if loop.as_ny(ts) >= ny(PAST + " 11:00") else 1.0)  # noqa: E731
    code2, recs2, rep2, _ = play(tmp_path / "loss2", real_inventory_deps(abc_events()), price_fn=one_way)
    halt2 = [r for r in recs2 if r["kind"] == "halt"]
    assert code2 == loop.EXIT_RISK and halt2[0]["reason"] == "daily_loss_limit" and halt2[0]["account_key"] == "fakebroker:replay-2024-02-06:paper|paper"
    v = dash.build(tmp_path / "loss2", tmp_path / "loss2.html", None, now="2024-02-06T21:00:00Z", kill_lookup=None)
    assert any("daily_loss_limit" in text for _, text in v["alerts"])                                  # the page says that trading stopped
    kill_from_noon = lambda s, ts: s == "BYD" and loop.as_ny(ts) >= ny(PAST + " 12:00")                # noqa: E731
    deps = real_inventory_deps(abc_events())
    deps.kill_active = kill_from_noon
    code3, recs3, rep3, _ = play(tmp_path / "kill", deps)
    steps3 = [r for r in recs3 if r["kind"] == "step"]
    assert code3 == 0 and len(steps3) == 12 and not [r for r in recs3 if r["kind"] == "halt"]
    assert steps3[4]["ts"][11:16] == "12:00" and [f["status"] for f in steps3[4]["flatten"]] == ["filled"]     # through the executor
    v = dash.build(tmp_path / "kill", tmp_path / "kill.html", None, now="2024-02-06T21:00:00Z", kill_lookup=None)
    assert [s for s in loop.STOCKS if row_of(v, s)["kill"]] == ["BYD"] and row_of(v, "MGM")["limit"] > 0
    held = rep3.broker.positions()
    assert set(held) == {"MGM", "WYNN", "RRR"} and abs(steps3[-1]["log"]["long"] - steps3[-1]["log"]["short"]) < 1.0   # the rest is balanced


def test_two_replayed_days_in_one_folder_do_not_mix_in_the_dashboard(tmp_path):
    deps = make_deps(step=always([{"stock": "MGM", "usd": 5_000.0}]))
    play(tmp_path, deps, day="2024-02-06")
    _, _, rep2, _ = play(tmp_path, deps, day="2024-02-07")
    v = dash.build(tmp_path, tmp_path / "d.html", None, now="2024-02-07T21:00:00Z", kill_lookup=None)
    assert v["account"] == "fakebroker:replay-2024-02-07:paper|paper" and v["hidden"] > 0
    assert v["alerts"][0][1].startswith("Showing account") and len(v["fills"]) == 12
    assert row_of(v, "MGM")["shares"] == rep2.broker.positions()["MGM"] and v["equity"] == pytest.approx(rep2.summary()["equity"])


def test_replay_refusals(tmp_path, capsys):
    deps = make_deps()
    assert loop.main(["--replay", "2025-03-03", "--log-dir", str(tmp_path)], deps=deps) == loop.EXIT_REFUSED
    assert "frozen holdout" in capsys.readouterr().out
    assert loop.main(["--replay", "2024-02-03", "--log-dir", str(tmp_path)], deps=deps, replay_prices=drift) == loop.EXIT_REFUSED
    assert "not an NYSE trading day" in capsys.readouterr().out
    assert loop.main(["--replay", "1999-01-04", "--log-dir", str(tmp_path)], deps=deps) == loop.EXIT_REFUSED      # no stored bars
    assert "REFUSED" in capsys.readouterr().out
    assert loop.main(["--replay", "2025-03-03", "--allow-holdout-replay", "--log-dir", str(tmp_path)], deps=deps,
                     replay_prices=drift) == 0


def test_replay_quotes_are_sane_and_summary_adds_up():
    rep = loop.ReplayDay(PAST, price_fn=drift)
    q = rep.broker.quotes(loop.STOCKS)
    assert all(0 < v["bid"] < v["ask"] and v["ask_size"] == 100_000 for v in q.values())
    assert rep.now() == ny(PAST + " 09:30") and q["MGM"]["ts"] == rep.now().tz_convert("UTC")
    rep.sleep(3600)
    assert rep.now() == ny(PAST + " 10:30") and rep.broker.quotes(["MGM"])["MGM"]["ts"] == rep.now().tz_convert("UTC")
    rep.broker.place_limit("MGM", "BUY", 100, 99.0, "t")
    s = rep.summary()
    assert s["positions"] == {"MGM": 100} and s["n_fills"] == 1
    assert s["equity"] == pytest.approx(1_000_000.0 + 100 * (drift("MGM", rep.now()) - rep.broker.fills_since(None)[0]["price"]), abs=1.0)
    with pytest.raises(ValueError, match="not an NYSE trading day"):
        loop.ReplayDay("2024-02-03", price_fn=drift)


def test_stale_hour_volumes_are_noted_once(tmp_path):
    def run_two_steps(sub, last_day):
        deps = make_deps()
        deps.last_data_day = lambda: pd.Timestamp(last_day)
        lp, _, _ = make_step_loop(tmp_path / sub, DAY + " 10:00", deps=deps, send=False)
        return [lp.step(ny(DAY + " 10:00")), lp.step(ny(DAY + " 10:30"))]
    # bars end Tue 2026-09-29, today is Mon 10-05: Wed, Thu, Fri are missing = 3 sessions, the allowed lag -> no note
    assert not any("stale" in n for r in run_two_steps("a", "2026-09-29") for n in r["notes"])
    # bars end Thu 09-24: 6 sessions missing -> one note, in the first step only
    r1, r2 = run_two_steps("b", "2026-09-24")
    assert sum("hour volumes are stale" in n and "6 session(s) before today" in n for n in r1["notes"]) == 1
    assert not any("stale" in n for n in r2["notes"])
    # a replay of the past: the data is newer than the day, nothing to say
    assert not any("stale" in n for r in run_two_steps("c", "2026-10-30") for n in r["notes"])


def test_dry_run_once_on_the_fake_broker_from_the_command_line(tmp_path):
    out_dir = str(tmp_path)
    code = loop.main(["--broker", "fake", "--once", "--log-dir", out_dir], deps=make_deps(),
                     now_fn=lambda: ny(DAY + " 11:00"), sleep_fn=lambda s: None)
    recs = loop.DayLog(tmp_path / (DAY + ".jsonl")).read()
    assert code == 0 and [r["kind"] for r in recs] == ["begin", "start", "account", "step", "end"]
    assert recs[0]["account_key"] == "fakebroker:paper|dry-run" and recs[3]["errors"] == []
    assert recs[3]["market"] == "open" and any("dry run" in n for n in recs[3]["notes"])
    assert [r["side"] for r in recs[3]["share_orders"]] == ["BUY", "SELL"]
    # on a Sunday the dry run still plans, and says the market is shut
    code2 = loop.main(["--broker", "fake", "--once", "--log-dir", str(tmp_path / "sun")], deps=make_deps(),
                      now_fn=lambda: ny("2026-10-04 11:00"), sleep_fn=lambda s: None)
    sun = [r for r in loop.DayLog(tmp_path / "sun" / "2026-10-04.jsonl").read() if r["kind"] == "step"][0]
    assert code2 == 0 and "not an NYSE trading day" in sun["market"] and sun["errors"] == []


_DATA_OK = all((ROOT / p).exists() for p in ("data/raw/databento/ohlcv-1m/MGM.parquet", "sandbox/mft/events/signal_events.parquet",
                                              "sandbox/mft/data"))


@pytest.mark.skipif(not _DATA_OK, reason="stored minute bars / signal events are not on this machine")
def test_replay_of_a_real_day_with_all_the_real_modules(tmp_path, capsys):
    """Real stored 1-minute prices, the real events table, kill switch, hour volumes, inventory.step and executor."""
    code = loop.main(["--replay", PAST, "--paper", "--log-dir", str(tmp_path)])
    printed = capsys.readouterr().out
    recs = loop.DayLog(tmp_path / (PAST + ".jsonl")).read()
    steps = [r for r in recs if r["kind"] == "step"]
    assert code == 0 and len(steps) == 12 and "REPLAY 2024-02-06" in printed, printed
    assert all(r["errors"] == [] and r["market"] == "open" for r in steps), [r["errors"] for r in steps]
    orders, fills = [r for r in recs if r["kind"] == "order"], [r for r in recs if r["kind"] == "fill"]
    assert len(orders) == len(fills) > 0 and {o["order_id"] for o in orders} == {f["order_id"] for f in fills}
    assert steps[0]["log"]["limits"]["MGM"] > 0 and steps[0]["gross_cap_usd"] == 800_000.0
    snap = [r for r in recs if r["kind"] == "snapshot"][-1]
    v = dash.build(tmp_path, tmp_path / "dashboard.html", None, now="2024-02-06T21:00:00Z")
    assert v["alerts"] == [] and v["equity"] == pytest.approx(snap["equity"]) and len(v["fills"]) == len(fills)


def test_replay_with_slow_fills_sends_every_order_of_the_last_run(tmp_path, capsys):
    """A whole replayed day with a 1-share touch: every order waits its full touch time, yet the 15:30 run places all of
    its orders (no DROPPED note, no error; with the old 15:30 window end orders 3 and 4 were dropped) - the defect (b) the instant-fill replay could not show."""
    (ROOT / "data" / "raw" / "databento" / "ohlcv-1m").stat()        # FileNotFoundError: skipped without the private files (tests/conftest.py)
    code = loop.main(["--replay", PAST, "--paper", "--replay-depth", "1", "--log-dir", str(tmp_path)])
    recs = loop.DayLog(tmp_path / (PAST + ".jsonl")).read()
    steps = [r for r in recs if r["kind"] == "step"]
    assert code == 0 and len(steps) == 12, capsys.readouterr().out
    assert all(r["errors"] == [] for r in steps)
    assert not any("DROPPED" in n or "outside_window" in n for r in steps for n in r["notes"])
    last = steps[-1]
    assert last["ts"][11:16] == "15:30" and last["exec"] and all(e["status"] != "outside_window" for e in last["exec"])
    assert len(last["exec"]) == len([x for x in last["share_orders"] if x["shares"] >= 1])
