"""
Verifier tests (ww2) for the live integration: loop <-> inventory step <-> executor <-> FakeBroker <-> dashboard.
Offline, pretend clock, nothing is sent anywhere real.
"""
import pandas as pd
import pytest

import src  # noqa: F401
from src.config import ROOT
from src.live import executor, loop
from src.live.broker import FakeBroker

NYC = "America/New_York"
BASE = {"MGM": (40.00, 40.02), "WYNN": (100.00, 100.05), "RRR": (60.00, 60.04), "BYD": (70.00, 70.04)}
FOUR_BUYS = [{"stock": s, "usd": 20_000.0} for s in ("MGM", "WYNN", "RRR", "BYD")]


def ny(text):
    return pd.Timestamp(text, tz=NYC)


class ThinTick:
    """Pretend clock; every re-quote shows only `size` shares at the touch, so a big order fills a little and the
    touch executor waits its full touch_wait_secs (what a partly filled / slow real order does)."""

    def __init__(self, broker, start, size=1, quote_age_s=0.0):
        self.t, self.broker, self.size, self.age = ny(start), broker, size, quote_age_s
        self.sleep(0)

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.t += pd.Timedelta(seconds=seconds)
        q = {s: {"bid": b, "ask": a, "bid_size": self.size, "ask_size": self.size,
                 "ts": self.t - pd.Timedelta(seconds=self.age)} for s, (b, a) in BASE.items()}
        self.broker.set_quotes(q, self.t)


def deps_for(orders):
    step = lambda state, inputs, params=None: (state, [dict(o) for o in orders], {})      # noqa: E731
    return loop.make_deps(step=step, hour_volume=lambda s, ts: 10_000_000.0, kill_active=lambda s, ts: False,
                          executor=executor.execute, daily_vol=lambda s, ts: 0.02, load_events=lambda v, p: pd.DataFrame())


def one_step(tmp_path, when, orders=FOUR_BUYS, size=1, quote_age_s=0.0, broker_kind="fake", max_age=loop.MAX_QUOTE_AGE_S,
             send=True):
    broker = FakeBroker(cash=1_000_000.0)
    tick = ThinTick(broker, when, size=size, quote_age_s=quote_age_s)
    cfg = loop.Config(log_dir=tmp_path, send=send, executor_params=loop.live_executor_params(broker_kind),
                      max_quote_age_s=max_age)
    lp = loop.LiveLoop(broker, cfg, deps_for(orders), loop.DayLog(tmp_path / "d.jsonl"), now_fn=tick.now, sleep_fn=tick.sleep)
    return lp.step(ny(when)), broker


def placed_stocks(broker):
    return [c[1] for c in broker.calls if c[0] == "place_limit"]


# ---------------------------------------------------------------- (b) the last run's quiet window
def test_slow_fills_at_10_00_every_order_is_placed(tmp_path):
    """Control: mid-day, four slow orders (30 s each) all go out."""
    rec, broker = one_step(tmp_path, "2024-02-06 10:00:00")
    assert sorted(placed_stocks(broker)) == ["BYD", "MGM", "RRR", "WYNN"]
    assert not rec["errors"]


def test_slow_fills_at_the_15_30_last_run_every_order_is_placed(tmp_path):
    """Fixed (b): the loop's executor window ends at last run + 5 min, so all four 30-second orders start."""
    rec, broker = one_step(tmp_path, "2024-02-06 15:30:00")
    assert sorted(placed_stocks(broker)) == ["BYD", "MGM", "RRR", "WYNN"]
    assert not rec["errors"] and not any("outside_window" in n for n in rec["notes"])


def test_early_close_last_run_also_places_every_order(tmp_path):
    """2023-11-24 (13:00 close): the 12:30 run also sends all four slow orders."""
    rec, broker = one_step(tmp_path, "2023-11-24 12:30:00")
    assert sorted(placed_stocks(broker)) == ["BYD", "MGM", "RRR", "WYNN"]


def test_a_run_that_overshoots_the_window_is_loud(tmp_path):
    """If the owner pins a strict 15:30 end, the dropped orders are written as DROPPED (the old silent behaviour)."""
    broker = FakeBroker(cash=1_000_000.0)
    tick = ThinTick(broker, "2024-02-06 15:30:00")
    cfg = loop.Config(log_dir=tmp_path, send=True, executor_params={"window_end": "15:30", "window_end_inclusive": True})
    lp = loop.LiveLoop(broker, cfg, deps_for(FOUR_BUYS), loop.DayLog(tmp_path / "d.jsonl"), now_fn=tick.now, sleep_fn=tick.sleep)
    rec = lp.step(ny("2024-02-06 15:30:00"))
    assert len(placed_stocks(broker)) == 2 and sum("DROPPED" in n for n in rec["notes"]) == 2


def test_fast_fills_at_15_30_all_go(tmp_path):
    """With instant fills (deep touch) the whole 15:30 run goes out, as in the builder's replay."""
    rec, broker = one_step(tmp_path, "2024-02-06 15:30:00", size=1_000_000)
    assert sorted(placed_stocks(broker)) == ["BYD", "MGM", "RRR", "WYNN"]
    assert all(r["status"] == "filled" for r in rec["exec"])


# ---------------------------------------------------------------- (a) calendar gate
@pytest.mark.parametrize("when", ["2024-03-29 11:00",       # Good Friday
                                  "2024-07-04 11:00",       # Independence Day
                                  "2024-02-10 11:00",       # Saturday
                                  "2023-11-24 12:31",       # early-close afternoon, after the 12:30 last run
                                  "2024-12-24 13:30",       # Christmas Eve early close
                                  "2024-02-06 09:59",       # before the first run
                                  "2024-02-06 15:31"])      # after the last run
def test_gate_blocks_and_nothing_reaches_the_broker(tmp_path, when):
    assert loop.order_gate(ny(when)) != ""
    rec, broker = one_step(tmp_path, when, size=1_000_000)
    assert placed_stocks(broker) == []
    assert rec["market"] != "open"


@pytest.mark.parametrize("when", ["2024-02-06 10:00", "2024-02-06 15:30:59", "2023-11-24 12:30:59", "2024-12-24 12:30"])
def test_gate_opens_inside_the_window(when):
    assert loop.order_gate(ny(when)) == ""


def test_gate_handles_a_utc_timestamp_across_dst():
    # 2024-03-11 (first Monday after the US DST switch): 14:00 UTC = 10:00 New York
    assert loop.order_gate(pd.Timestamp("2024-03-11 14:00", tz="UTC")) == ""
    assert loop.order_gate(pd.Timestamp("2024-03-11 13:59", tz="UTC")) != ""


# ---------------------------------------------------------------- (c) quote age for a real broker
def test_live_quote_age_15s_loop_check(tmp_path):
    """A 'live' (non-fake) config skips a 20 s old quote in the loop's own check; a 10 s old quote trades."""
    rec, broker = one_step(tmp_path / "a", "2024-02-06 11:00", size=1_000_000, quote_age_s=20, broker_kind="live",
                           max_age=loop.LIVE_QUOTE_AGE_S)
    assert placed_stocks(broker) == []
    assert all("old" in r["note"] for r in rec["share_orders"])
    rec, broker = one_step(tmp_path / "b", "2024-02-06 11:00", size=1_000_000, quote_age_s=10, broker_kind="live",
                           max_age=loop.LIVE_QUOTE_AGE_S)
    assert len(placed_stocks(broker)) == 4


def test_cli_gives_a_webull_run_15s_quote_age(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(loop, "run_day", lambda cfg, *a, **k: seen.setdefault("cfg", cfg) and 0)
    fake = FakeBroker(cash=1.0)
    loop.main(["--log-dir", str(tmp_path)], broker=fake, deps=deps_for([]))
    cfg = seen["cfg"]
    assert cfg.max_quote_age_s == 15 and cfg.executor_params["max_quote_age_secs"] == 15
    assert cfg.executor_params["window_end_inclusive"] is True and cfg.send is False      # default = dry run


# ---------------------------------------------------------------- nothing sends in a dry run
def test_dry_run_inside_the_window_touches_nothing_at_the_broker(tmp_path):
    broker = FakeBroker(cash=1_000_000.0)
    tick = ThinTick(broker, "2024-02-06 11:00", size=1_000_000)
    broker.place_limit("MGM", "BUY", 10, 30.0, "resting")                       # an old resting order must stay alone
    broker.calls.clear()
    cfg = loop.Config(log_dir=tmp_path, send=False, executor_params=loop.live_executor_params("fake"))
    lp = loop.LiveLoop(broker, cfg, deps_for(FOUR_BUYS), loop.DayLog(tmp_path / "d.jsonl"), now_fn=tick.now, sleep_fn=tick.sleep)
    rec = lp.step(tick.now())
    assert broker.calls == [] and len(broker.open_orders()) == 1
    assert rec["market"] == "open" and "exec" not in rec


def test_replay_dry_run_full_day_sends_nothing(tmp_path, capsys):
    """Whole replayed day without --paper on the real modules: no broker order calls at all."""
    (ROOT / "data" / "raw" / "databento" / "ohlcv-1m").stat()        # FileNotFoundError: skipped without the private files (tests/conftest.py)
    holder = {}
    real = loop.ReplayDay

    class Spy(real):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            holder["rep"] = self
    loop.ReplayDay = Spy
    try:
        code = loop.main(["--replay", "2024-02-06", "--log-dir", str(tmp_path)])
    finally:
        loop.ReplayDay = real
    assert code == 0
    assert holder["rep"].broker.calls == [] and holder["rep"].broker.positions() == {}
