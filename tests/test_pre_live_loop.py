"""
test_pre_live_loop.py -- independent verifier tests for src/live/broker.py (contract K1) and src/live/loop.py.

Focus: safe defaults (dry run, paper only), the stops (kill switch, daily loss, error streak, STOP file), K1 exactness,
no look-ahead in the decisions, and determinism. Everything runs on a FakeBroker with a pretend clock (no network,
no SDK, no real clock). One test is marked xfail: it documents a defect the verifier found (see its docstring).

Run:  python -m pytest tests/test_pre_live_loop.py -q
"""
import pandas as pd
import pytest

from src.live import loop
from src.live.broker import Broker, BrokerError, FakeBroker, WebullBroker

NY = "America/New_York"
DAY = "2026-10-05"                                   # a Monday, normal 16:00 close
BASE = {"MGM": (40.00, 40.02), "WYNN": (100.00, 100.05), "RRR": (60.00, 60.04), "BYD": (70.00, 70.04)}


def ny(text):
    return pd.Timestamp(text, tz=NY)


def book(**changes):
    """Quotes for the four stocks; changes: STOCK=(bid, ask)."""
    return {s: {"bid": changes.get(s, ba)[0], "ask": changes.get(s, ba)[1]} for s, ba in BASE.items()}


class RecordingBroker(FakeBroker):
    """A FakeBroker that remembers every call that could change the account (place_limit, cancel)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.mutations = []

    def place_limit(self, stock, side, shares, limit, tag):
        self.mutations.append(("place_limit", stock, side, shares))
        return super().place_limit(stock, side, shares, limit, tag)

    def cancel(self, order_id):
        self.mutations.append(("cancel", order_id))
        return super().cancel(order_id)


def scripted(script):
    """Fake inventory.step: the dollar orders listed for the clock time 'HH:MM'."""
    def step(state, inputs, params=None):
        return state, [dict(o) for o in script.get(inputs["now_ts"].strftime("%H:%M"), [])], {}
    return step


def deps_for(step=None, kill=None, vol=None, executor=None, events=None):
    return loop.make_deps(step=step or scripted({}), hour_volume=vol or (lambda s, ts: 10_000_000.0),
                          kill_active=kill or (lambda s, ts: False), executor=executor,
                          load_events=lambda variant, path: events if events is not None else pd.DataFrame())


class Clock:
    """Pretend clock; every sleep moves time and re-quotes the FakeBroker."""

    def __init__(self, start, broker, prices=None, on_tick=None):
        self.t, self.broker, self.prices, self.on_tick = ny(start), broker, prices or (lambda t: book()), on_tick
        self.tick()

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += pd.Timedelta(seconds=s)
        self.tick()

    def tick(self):
        self.broker.set_quotes(self.prices(self.t), self.t)
        if self.on_tick:
            self.on_tick(self.t)


def run_day(tmp_path, broker, deps, start=DAY + " 09:58", prices=None, on_tick=None, **cfg):
    clock = Clock(start, broker, prices, on_tick)
    out = []
    code = loop.run_day(loop.Config(log_dir=tmp_path, **cfg), broker, deps, clock.now, clock.sleep, say=out.append)
    return code, loop.DayLog(tmp_path / (DAY + ".jsonl")).read(), out


def steps(records):
    return [r for r in records if r["kind"] == "step"]


# ---------------------------------------------------------------------------------------------
# K1 exactness
# ---------------------------------------------------------------------------------------------
def test_k1_shapes_of_every_fake_broker_reply():
    b = FakeBroker(quotes=book(), cash=50_000.0, fee_per_share=0.005, now=ny(DAY + " 10:00"))
    q = b.quotes(["MGM", "WYNN"])
    assert set(q) == {"MGM", "WYNN"}
    for row in q.values():
        assert set(row) == {"bid", "ask", "bid_size", "ask_size", "last", "ts"}       # exactly the K1 keys
        assert isinstance(row["ts"], pd.Timestamp) and str(row["ts"].tz) == "UTC"
    oid = b.place_limit("MGM", "BUY", 10, 40.02, "t")
    assert isinstance(oid, str)
    assert b.positions() == {"MGM": 10} and isinstance(b.positions()["MGM"], int)
    assert isinstance(b.cash(), float)
    [f] = b.fills_since(None)
    assert set(f) >= {"order_id", "stock", "side", "shares", "price", "fee", "ts"}
    assert (f["side"], f["shares"], f["price"], f["fee"]) == ("BUY", 10, 40.02, pytest.approx(0.05))
    rest = b.place_limit("MGM", "SELL", 3, 99.0, "r")                     # not marketable -> rests
    [o] = b.open_orders()
    assert set(o) >= {"order_id", "stock", "side", "shares"} and o["order_id"] == rest and o["shares"] == 3
    assert b.cancel(rest) is True and b.cancel(rest) is False             # bool, and a second cancel is False
    assert Broker.is_paper is True and FakeBroker(paper=False).is_paper is False


def test_k1_fake_broker_never_fills_worse_than_the_limit_and_side_is_case_insensitive():
    b = FakeBroker(quotes=book(), now=ny(DAY + " 10:00"))
    b.place_limit("WYNN", "buy", 5, 100.04, "x")                          # ask 100.05 > limit 100.04 -> no fill
    b.place_limit("WYNN", "sell", 5, 100.01, "y")                         # bid 100.00 < limit 100.01 -> no fill
    assert b.positions() == {} and len(b.open_orders()) == 2
    assert {o["side"] for o in b.open_orders()} == {"BUY", "SELL"}


def test_k1_fills_since_uses_a_strict_cut_and_accepts_any_timezone():
    b = FakeBroker(quotes=book(), now=ny(DAY + " 10:00"))
    b.place_limit("MGM", "BUY", 1, 41.0, "a")
    assert b.fills_since(ny(DAY + " 10:00")) == []                        # same instant, NY clock -> not after
    assert len(b.fills_since(pd.Timestamp(DAY + " 13:59:59", tz="UTC"))) == 1     # 10:00 NY = 14:00 UTC


def test_webull_broker_import_is_lazy_and_real_money_is_blocked_without_allow_real(tmp_path):
    env = tmp_path / ".env"
    env.write_text("WEBULL_APP_KEY=k1234567\nWEBULL_APP_SECRET=s7654321\nWEBULL_ACCOUNT_TYPE=cash\n", encoding="utf-8")
    loaded = []
    b = WebullBroker(env_path=env, pause_s=0, sdk_loader=lambda: (loaded.append(1), (None, "x"))[1])
    assert b.is_paper is False
    for call in (lambda: b.quotes(["MGM"]), b.positions, b.cash, lambda: b.place_limit("MGM", "BUY", 1, 40.0, "t")):
        with pytest.raises(BrokerError, match="REFUSED"):
            call()
    assert loaded == []                                                   # refused before even loading the SDK


def test_make_broker_passes_allow_real_only_with_the_flag():
    assert loop.make_broker("webull", loop.Config()).allow_real is False
    assert loop.make_broker("webull", loop.Config(real_money_ok=True)).allow_real is True
    assert loop.make_broker("fake", loop.Config()).is_paper is True


# ---------------------------------------------------------------------------------------------
# safe defaults
# ---------------------------------------------------------------------------------------------
def test_cli_default_is_a_dry_run_and_sends_nothing(tmp_path):
    broker = RecordingBroker(cash=1_000_000.0)
    broker.set_quotes(book(), ny(DAY + " 11:00"))
    deps = deps_for(step=scripted({"11:00": [{"stock": "MGM", "usd": 40_100.0}]}))
    code = loop.main(["--once", "--log-dir", str(tmp_path)], broker=broker, deps=deps,
                     now_fn=lambda: ny(DAY + " 11:00"), sleep_fn=lambda s: None)
    assert code == 0 and broker.mutations == []
    rec = steps(loop.DayLog(tmp_path / (DAY + ".jsonl")).read())[0]
    assert rec["mode"] == "dry-run" and rec["share_orders"][0]["shares"] == 1001


def test_cli_paper_and_dry_run_are_mutually_exclusive():
    with pytest.raises(SystemExit):
        loop.parse_args(["--paper", "--dry-run"])


def test_real_money_refused_even_with_paper_flag_unless_acknowledged(tmp_path, capsys):
    real = RecordingBroker(cash=1_000_000.0, paper=False)
    real.set_quotes(book(), ny(DAY + " 11:00"))
    deps = deps_for(step=scripted({"11:00": [{"stock": "MGM", "usd": 40_100.0}]}))
    args = ["--paper", "--once", "--log-dir", str(tmp_path / "a")]
    assert loop.main(args, broker=real, deps=deps, now_fn=lambda: ny(DAY + " 11:00"), sleep_fn=lambda s: None) \
        == loop.EXIT_REFUSED
    assert real.mutations == [] and "REAL-MONEY" in capsys.readouterr().out
    # with the explicit flag the (fake) real-money account trades, and the banner says REAL MONEY
    args = ["--paper", "--once", "--i-understand-real-money", "--log-dir", str(tmp_path / "b")]
    assert loop.main(args, broker=real, deps=deps, now_fn=lambda: ny(DAY + " 11:00"), sleep_fn=lambda s: None) == 0
    assert "REAL MONEY" in capsys.readouterr().out and real.positions() == {"MGM": 1001}


def test_dry_run_never_mutates_the_broker_on_any_stop(tmp_path):
    """Kill switch, loss limit, error streak, STOP file: in a dry run none of them may place or cancel anything."""
    cases = {
        "kill": dict(deps=deps_for(kill=lambda s, ts: s == "WYNN"), positions={"WYNN": -100}),
        "loss": dict(deps=deps_for(), positions={"MGM": 10_000},
                     prices=lambda t: book(MGM=(30.0, 30.02)) if t >= ny(DAY + " 10:30") else book()),
        "errors": dict(deps=deps_for(vol=lambda s, ts: float("nan")), positions={}),
    }
    for name, c in cases.items():
        broker = RecordingBroker(cash=1_000_000.0, positions=c["positions"])
        code, recs, out = run_day(tmp_path / name, broker, c["deps"], prices=c.get("prices"), send=False)
        assert code in (loop.EXIT_RISK, loop.EXIT_ERROR), name
        assert broker.mutations == [], name
    # STOP file mid-day with an order resting at the broker from someone else: a dry run leaves it alone
    broker = RecordingBroker(cash=1_000_000.0)
    broker.set_quotes(book(), ny(DAY + " 09:58"))
    FakeBroker.place_limit(broker, "MGM", "BUY", 5, 20.0, "manual")
    broker.mutations.clear()

    def stop(t):
        if t >= ny(DAY + " 10:15"):
            (tmp_path / "s" / "STOP").parent.mkdir(exist_ok=True)
            (tmp_path / "s" / "STOP").write_text("x", encoding="utf-8")

    code, recs, out = run_day(tmp_path / "s", broker, deps_for(), on_tick=stop, send=False)
    assert code == 0 and broker.mutations == [] and len(broker.open_orders()) == 1
    assert [r["reason"] for r in recs if r["kind"] == "halt"] == ["stop_file"]


# ---------------------------------------------------------------------------------------------
# the stops in paper mode
# ---------------------------------------------------------------------------------------------
def test_kill_switch_beats_the_inventory_orders_of_the_same_step(tmp_path):
    broker = RecordingBroker(cash=1_000_000.0)
    deps = deps_for(step=scripted({"10:00": [{"stock": "MGM", "usd": 40_100.0}, {"stock": "RRR", "usd": 6_004.0}]}),
                    kill=lambda s, ts: s == "RRR")
    code, recs, out = run_day(tmp_path, broker, deps, send=True)
    assert code == loop.EXIT_RISK and broker.mutations == []              # nothing held -> nothing to flatten, no trade
    assert len(steps(recs)) == 1 and steps(recs)[0]["halted"] == "kill_switch"


def test_kill_switch_that_cannot_be_read_sends_nothing_and_stops_after_the_streak(tmp_path):
    def broken(s, ts):
        raise RuntimeError("kill table missing")
    broker = RecordingBroker(cash=1_000_000.0)
    deps = deps_for(step=scripted({h: [{"stock": "MGM", "usd": 40_100.0}] for h in ("10:00", "10:30", "11:00")}),
                    kill=broken)
    code, recs, out = run_day(tmp_path, broker, deps, send=True)
    assert code == loop.EXIT_ERROR and broker.mutations == []
    assert [r["input_error_streak"] for r in steps(recs)] == [1, 2, 3]


def test_loss_limit_halt_cancels_orders_left_working(tmp_path):
    broker = RecordingBroker(cash=1_000_000.0, positions={"MGM": 10_000})

    def rest(b, stock, side, shares, params=None):                         # executor that leaves an order resting
        b.place_limit(stock, side, shares, 1.0 if side == "BUY" else 999.0, "rest")
        return {"status": "unfilled", "error": None}

    prices = lambda t: book(MGM=(38.0, 38.02)) if t >= ny(DAY + " 10:30") else book()
    deps = deps_for(step=scripted({"10:00": [{"stock": "WYNN", "usd": 10_005.0}]}), executor=rest)
    code, recs, out = run_day(tmp_path, broker, deps, prices=prices, send=True)
    assert code == loop.EXIT_RISK
    assert broker.open_orders() == []
    assert [s["halted"] for s in steps(recs)] == [None, "daily_loss_limit"]


def test_loss_limit_exactly_at_the_boundary_stops_and_just_inside_does_not(tmp_path):
    for pnl_loss, should_stop in [(10_000.0, True), (9_999.0, False)]:
        broker = FakeBroker(cash=1_000_000.0)
        lp = loop.LiveLoop(broker, loop.Config(log_dir=tmp_path / str(pnl_loss), send=True), deps_for(),
                           loop.DayLog(tmp_path / str(pnl_loss) / "d.jsonl"))
        broker.set_quotes(book(), ny(DAY + " 10:00"))
        lp.step(ny(DAY + " 10:00"))
        broker._cash -= pnl_loss
        broker.set_quotes(book(), ny(DAY + " 10:30"))
        lp.step(ny(DAY + " 10:30"))
        assert (lp.halted == "daily_loss_limit") is should_stop, pnl_loss


def test_stop_file_appearing_exactly_at_a_slot_prevents_that_step(tmp_path):
    broker = RecordingBroker(cash=1_000_000.0)

    def stop(t):
        if t >= ny(DAY + " 10:30"):
            (tmp_path / "STOP").write_text("x", encoding="utf-8")

    deps = deps_for(step=scripted({"10:30": [{"stock": "MGM", "usd": 40_100.0}]}))
    code, recs, out = run_day(tmp_path, broker, deps, on_tick=stop, send=True)
    assert code == 0 and [pd.Timestamp(r["ts"]).strftime("%H:%M") for r in steps(recs)] == ["10:00"]
    assert [m for m in broker.mutations if m[0] == "place_limit"] == []


def test_executor_error_results_count_towards_the_broker_streak(tmp_path):
    broker = RecordingBroker(cash=1_000_000.0)
    bad = lambda b, stock, side, shares, params=None: {"status": "error", "error": "fills_since not implemented"}
    script = {h: [{"stock": "MGM", "usd": 40_100.0}] for h in ("10:00", "10:30", "11:00", "11:30")}
    code, recs, out = run_day(tmp_path, broker, deps_for(step=scripted(script), executor=bad), send=True)
    assert code == loop.EXIT_ERROR and len(steps(recs)) == 3


# ---------------------------------------------------------------------------------------------
# no look-ahead
# ---------------------------------------------------------------------------------------------
def test_outside_functions_are_asked_at_the_step_time_never_later(tmp_path):
    seen = []
    deps = loop.make_deps(
        step=lambda state, inputs, params=None: (seen.append(("step", inputs["now_ts"])), (state, [], {}))[1],
        hour_volume=lambda s, ts: (seen.append(("vol", ts)), 1e7)[1],
        kill_active=lambda s, ts: (seen.append(("kill", ts)), False)[1],
        load_events=lambda v, p: pd.DataFrame())
    broker = FakeBroker(cash=1_000_000.0)
    code, recs, out = run_day(tmp_path, broker, deps, send=True)
    step_times = [pd.Timestamp(r["ts"]) for r in steps(recs)]
    # every outside call carries a time that equals one of the step times (the time the step ran), never a later one
    assert {t for _, t in seen} == set(step_times)
    for kind, t in seen:
        assert t.tzinfo is not None


def test_real_inventory_ignores_events_not_yet_public(tmp_path):
    inventory = pytest.importorskip("src.bot.inventory")
    now = ny(DAY + " 10:00")
    events = pd.DataFrame([
        {"source": "A", "event_id": "same", "info_ts": now.tz_convert("UTC"), "stock": "MGM", "direction": 1, "strength": 1.0},
        {"source": "A", "event_id": "late", "info_ts": (now + pd.Timedelta(minutes=1)).tz_convert("UTC"),
         "stock": "WYNN", "direction": -1, "strength": 1.0}])
    deps = loop.make_deps(step=inventory.step, hour_volume=lambda s, ts: 1e7, kill_active=lambda s, ts: False,
                          load_events=lambda v, p: events)
    broker = FakeBroker(cash=1_000_000.0)
    lp = loop.LiveLoop(broker, loop.Config(log_dir=tmp_path, send=True, params={"neutral_tol": 1.0}), deps,
                       loop.DayLog(tmp_path / "d.jsonl"))
    broker.set_quotes(book(), now)
    rec = lp.step(now)
    assert rec["errors"] == [] and rec["orders"] == [] and broker.positions() == {}     # info_ts == now is not public yet
    broker.set_quotes(book(), now + pd.Timedelta(minutes=30))
    rec = lp.step(now + pd.Timedelta(minutes=30))
    assert {o["stock"] for o in rec["orders"]} == {"MGM", "WYNN"}                      # both public by 10:30


# ---------------------------------------------------------------------------------------------
# determinism
# ---------------------------------------------------------------------------------------------
def test_a_scripted_paper_day_is_deterministic(tmp_path):
    script = {"10:00": [{"stock": "MGM", "usd": 40_100.0}, {"stock": "WYNN", "usd": -50_010.0}],
              "13:00": [{"stock": "MGM", "usd": -20_010.0}], "15:30": [{"stock": "BYD", "usd": 7_004.0}]}
    prices = lambda t: book(MGM=(40.0 + 0.01 * t.hour, 40.02 + 0.01 * t.hour))

    def once(d):
        broker = FakeBroker(cash=1_000_000.0)
        code, recs, out = run_day(tmp_path / d, broker, deps_for(step=scripted(script)), prices=prices, send=True)
        return code, recs, broker.positions(), broker.cash()

    assert once("a") == once("b")


# ---------------------------------------------------------------------------------------------
# DEFECT found by the verifier
# ---------------------------------------------------------------------------------------------
@pytest.mark.xfail(strict=False, reason="DEFECT: the day log (and so equity0 / the loss limit) is shared by every broker "
                                        "and mode; a same-day smoke test on another account sets the start equity")
def test_loss_limit_baseline_is_not_taken_from_another_accounts_run(tmp_path):
    """Owner runs the documented smoke test (--broker fake, $1,000,000) and later the paper loop on the real paper
    account ($1,100,000) with the same log dir on the same day. The paper run reuses equity0 = 1,000,000 from the
    smoke test, so its P&L starts at +100,000 and a real 5% loss (55,000) never trips the 1% limit."""
    smoke = FakeBroker(cash=1_000_000.0)
    smoke.set_quotes(book(), ny(DAY + " 10:00"))
    assert loop.run_day(loop.Config(log_dir=tmp_path, once=True), smoke, deps_for(),
                        lambda: ny(DAY + " 10:00"), lambda s: None, say=lambda *_: None) == 0
    paper = FakeBroker(cash=1_100_000.0)
    lp = loop.LiveLoop(paper, loop.Config(log_dir=tmp_path, send=True), deps_for(),
                       loop.DayLog(tmp_path / (DAY + ".jsonl")))
    paper.set_quotes(book(), ny(DAY + " 10:30"))
    lp.step(ny(DAY + " 10:30"))
    paper._cash -= 55_000.0                                                # a 5% loss on the paper account
    paper.set_quotes(book(), ny(DAY + " 11:00"))
    lp.step(ny(DAY + " 11:00"))
    assert lp.halted == "daily_loss_limit"
