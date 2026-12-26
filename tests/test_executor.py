"""
tests/test_executor.py -- tests for src/live/executor.py (order slicing: touch / twap / participation).

Run:  python -m pytest tests/test_executor.py -q

The real FakeBroker (src/live/broker.py) may not exist yet, so these tests use `ScriptedBroker` below: a tiny
in-memory broker that follows contract K1 and replays a SCRIPTED QUOTE PATH against a fake clock.
  * path = list of (seconds_since_start, bid, ask, bid_size, ask_size); each quote holds until the next one.
  * an order fills when it is marketable (BUY limit >= ask, SELL limit <= bid), at the touch price, for at
    most the size displayed at the touch (so partial fills happen), and the displayed size is used up.
  * a passive order therefore fills only when the scripted path moves through it.
The fake clock only moves when the executor calls sleep, so every run is deterministic and instant.
"""
import pandas as pd
import pytest

from src.live import executor as ex

# Monday 2026-10-05 10:30 New York (EDT = UTC-4), comfortably inside the 10:00-15:30 window.
START = "2026-10-05T14:30:00Z"


# ------------------------------------------------------------------------------------------- test doubles
class Clock:
    """Fake wall clock: now() reads it, sleep() advances it."""

    def __init__(self, start=START):
        self.t = pd.Timestamp(start)

    def now(self):
        return self.t

    def sleep(self, secs):
        self.t = self.t + pd.Timedelta(seconds=secs)


class ScriptedBroker:
    """K1-shaped broker with scripted quotes (see module docstring).  Options for the nasty cases:
    fill_on_cancel   cancel() first fills the order completely and returns False (the cancel-race)
    stubborn         cancel() never removes anything and returns False
    fail_quotes_at   the Nth call to quotes() raises RuntimeError
    ts_lag_secs      quote timestamps are this many seconds old
    fee_per_share    fee booked on every fill row"""

    def __init__(self, clock, path, fill_on_cancel=False, stubborn=False, fail_quotes_at=None,
                 ts_lag_secs=0.0, fee_per_share=0.0):
        self.clock, self.path = clock, path
        self.t0 = clock.now()
        self.fill_on_cancel, self.stubborn = fill_on_cancel, stubborn
        self.fail_quotes_at, self.ts_lag_secs, self.fee_per_share = fail_quotes_at, ts_lag_secs, fee_per_share
        self.orders = {}          # order_id -> dict(stock, side, shares left, limit, tag)
        self.fill_rows = []
        self.avail = {}           # (segment index, 'bid'/'ask') -> displayed shares not yet used
        self.placed = []          # log: dict(secs, stock, side, shares, limit, tag)
        self.n_quote_calls = 0
        self.n = 0

    # -- helpers --
    def secs(self):
        return (self.clock.now() - self.t0).total_seconds()

    def segment(self):
        idx = 0
        for i, row in enumerate(self.path):
            if row[0] <= self.secs():
                idx = i
        return idx, self.path[idx]

    def _fill(self, oid, shares, price):
        o = self.orders[oid]
        self.fill_rows.append({"order_id": oid, "stock": o["stock"], "side": o["side"], "shares": shares,
                               "price": price, "fee": shares * self.fee_per_share, "ts": self.clock.now()})
        o["shares"] -= shares
        if o["shares"] <= 0:
            del self.orders[oid]

    def match(self):
        idx, (_, bid, ask, bid_size, ask_size) = self.segment()
        for oid in list(self.orders):
            o = self.orders[oid]
            book, price, shown = ("ask", ask, ask_size) if o["side"] == "BUY" else ("bid", bid, bid_size)
            marketable = o["limit"] >= ask if o["side"] == "BUY" else o["limit"] <= bid
            if not marketable:
                continue
            left = self.avail.setdefault((idx, book), shown)
            take = min(o["shares"], left)
            if take > 0:
                self.avail[(idx, book)] = left - take
                self._fill(oid, take, price)

    # -- K1 --
    def quotes(self, stocks):
        self.n_quote_calls += 1
        if self.fail_quotes_at and self.n_quote_calls == self.fail_quotes_at:
            raise RuntimeError("quote feed died")
        self.match()
        _, (_, bid, ask, bid_size, ask_size) = self.segment()
        ts = self.clock.now() - pd.Timedelta(seconds=self.ts_lag_secs)
        return {s: {"bid": bid, "ask": ask, "bid_size": bid_size, "ask_size": ask_size,
                    "last": (bid + ask) / 2, "ts": ts} for s in stocks}

    def positions(self):
        return {}

    def cash(self):
        return 0.0

    def place_limit(self, stock, side, shares, limit, tag):
        self.n += 1
        oid = f"o{self.n}"
        self.orders[oid] = {"stock": stock, "side": side, "shares": shares, "limit": limit, "tag": tag}
        self.placed.append({"secs": self.secs(), "stock": stock, "side": side, "shares": shares,
                            "limit": limit, "tag": tag})
        self.match()
        return oid

    def cancel(self, order_id):
        self.match()
        if self.stubborn:
            return False
        if self.fill_on_cancel and order_id in self.orders:
            self._fill(order_id, self.orders[order_id]["shares"], self.path[0][2])
            return False
        return self.orders.pop(order_id, None) is not None

    def open_orders(self):
        self.match()
        return [{"order_id": oid, **o} for oid, o in self.orders.items()]

    def fills_since(self, ts):
        self.match()
        return [dict(f) for f in self.fill_rows if f["ts"] >= ts]


def static(bid=100.00, ask=100.02, bid_size=1000, ask_size=1000):
    """A quote path that never changes."""
    return [(0, bid, ask, bid_size, ask_size)]


def setup(path, start=START, **broker_kwargs):
    clock = Clock(start)
    return clock, ScriptedBroker(clock, path, **broker_kwargs)


def params(clock, **kw):
    """Executor params wired to the fake clock; poll every 5 s, quiet drift guard unless a test sets it."""
    p = {"now_fn": clock.now, "sleep_fn": clock.sleep, "poll_secs": 5.0, "max_drift_bps": 15.0}
    p.update(kw)
    return p


# =============================================================================================== pure helpers
def test_in_window_edges_summer_and_winter():
    # summer (EDT): 10:00 ET = 14:00Z, 15:30 ET = 19:30Z.  Start inclusive, end exclusive.
    assert not ex.in_window("2026-10-05T13:59:59Z")
    assert ex.in_window("2026-10-05T14:00:00Z")
    assert ex.in_window("2026-10-05T19:29:59Z")
    assert not ex.in_window("2026-10-05T19:30:00Z")
    # winter (EST): 10:00 ET = 15:00Z, 15:30 ET = 20:30Z
    assert not ex.in_window("2026-01-12T14:59:59Z")
    assert ex.in_window("2026-01-12T15:00:00Z")
    assert not ex.in_window("2026-01-12T20:30:00Z")


def test_in_window_naive_is_utc_and_custom_window():
    assert ex.in_window(pd.Timestamp("2026-10-05 14:30"))                     # naive -> UTC -> 10:30 ET
    custom = {"window_start": "09:45", "window_end": "10:15"}
    assert ex.in_window("2026-10-05T13:50:00Z", custom)                        # 09:50 ET
    assert not ex.in_window("2026-10-05T14:30:00Z", custom)


def test_limit_price_near_and_far():
    assert ex.limit_price("BUY", 100.00, 100.02, "far") == 100.02
    assert ex.limit_price("SELL", 100.00, 100.02, "far") == 100.00
    assert ex.limit_price("BUY", 100.00, 100.02, "near") == 100.00
    assert ex.limit_price("SELL", 100.00, 100.02, "near") == 100.02


def test_adverse_drift_sign_convention():
    # BUY: ask rising is against us, ask falling is in our favour
    assert ex.adverse_drift_bps("BUY", 100.00, 100.00, 100.10, 100.10) == pytest.approx(10.0)
    assert ex.adverse_drift_bps("BUY", 100.00, 100.00, 99.70, 99.70) == pytest.approx(-30.0)
    # SELL: bid falling is against us
    assert ex.adverse_drift_bps("SELL", 100.00, 100.00, 99.90, 99.90) == pytest.approx(10.0)
    assert ex.adverse_drift_bps("SELL", 100.00, 100.00, 100.30, 100.30) == pytest.approx(-30.0)


def test_slippage_sign_convention():
    assert ex.slippage_bps("BUY", 100.05, 100.00) == pytest.approx(5.0)       # paid more than mid
    assert ex.slippage_bps("BUY", 99.95, 100.00) == pytest.approx(-5.0)       # price improvement
    assert ex.slippage_bps("SELL", 99.95, 100.00) == pytest.approx(5.0)       # received less than mid
    assert ex.slippage_bps("SELL", 100.05, 100.00) == pytest.approx(-5.0)


def test_twap_target_reaches_total_and_never_decreases():
    for total, n in [(500, 5), (7, 3), (1, 5), (1000, 7)]:
        targets = [ex.twap_target(total, n, i) for i in range(n)]
        assert targets == sorted(targets)
        assert targets[-1] == total
    assert [ex.twap_target(500, 5, i) for i in range(5)] == [100, 200, 300, 400, 500]
    assert ex.twap_target(500, 5, 99) == 500                                  # index past the end is clamped


def test_participation_child_rules():
    assert ex.participation_child(1000, 1000, 0.05) == 50                     # p x volume
    assert ex.participation_child(1000, 1999, 0.05) == 99                     # rounds down
    assert ex.participation_child(30, 1000, 0.05) == 30                       # capped at what is left
    assert ex.participation_child(1000, 1000, 0.05, max_child=20) == 20
    assert ex.participation_child(1000, 100, 0.05, min_child=10) == 0         # 5 < min child -> skip
    assert ex.participation_child(3, 100, 0.05, min_child=10) == 3            # ...unless it finishes the order
    assert ex.participation_child(1000, 0, 0.05) == 0                         # no volume, no trade


def test_summarize_fills_and_usd_to_trade_and_good_quote():
    fills = [{"shares": 100, "price": 10.0, "fee": 0.5}, {"shares": 300, "price": 10.4, "fee": 1.5}]
    shares, avg, fees = ex.summarize_fills(fills)
    assert (shares, fees) == (400, 2.0)
    assert avg == pytest.approx(10.3)
    assert ex.summarize_fills([]) == (0, None, 0.0)

    quote = {"bid": 100.0, "ask": 100.02}
    assert ex.usd_to_trade(10_000, quote) == ("BUY", 99)                      # priced at the ask, rounded down
    assert ex.usd_to_trade(-10_000, quote) == ("SELL", 100)                   # priced at the bid
    assert ex.usd_to_trade(50, quote) == ("BUY", 0)

    assert ex.good_quote(quote)
    assert not ex.good_quote(None)
    assert not ex.good_quote({"bid": 100.0, "ask": 99.0})                     # crossed
    assert not ex.good_quote({"bid": float("nan"), "ask": 100.0})
    assert not ex.good_quote({"bid": 0.0, "ask": 100.0})
    assert not ex.good_quote({"bid": 100.0})                                  # missing ask


# ===================================================================================================== touch
def test_touch_buy_full_fill_prices_slippage_and_fees():
    clock, b = setup(static(), fee_per_share=0.005)
    b.fill_rows.append({"order_id": "someone_else", "stock": "WYNN", "side": "BUY", "shares": 9999,
                        "price": 1.0, "fee": 0.0, "ts": clock.now()})       # another order's fill: must be ignored
    r = ex.execute(b, "WYNN", "BUY", 300, params(clock, mode="touch"))
    assert r["status"] == "filled" and r["filled"] == 300 and r["remaining"] == 0
    assert r["avg_price"] == pytest.approx(100.02)                           # paid the ask
    assert r["arrival_mid"] == pytest.approx(100.01)
    assert r["slippage_bps"] == pytest.approx((100.02 / 100.01 - 1) * 1e4)   # about 1 bp
    assert r["fees"] == pytest.approx(1.5)
    assert r["notional"] == pytest.approx(300 * 100.02)
    assert r["n_orders"] == 1 and b.placed[0]["limit"] == 100.02 and b.placed[0]["tag"] == "touch"
    assert b.open_orders() == []


def test_touch_sell_hits_the_bid():
    clock, b = setup(static())
    r = ex.execute(b, "MGM", "sell", 250, params(clock, mode="touch"))     # lower-case side is accepted
    assert r["status"] == "filled" and r["side"] == "SELL"
    assert r["avg_price"] == pytest.approx(100.00)
    assert r["slippage_bps"] == pytest.approx((1 - 100.00 / 100.01) * 1e4)
    assert b.placed[0]["limit"] == 100.00


def test_touch_partial_fill_reports_leftover_and_cancels_it():
    clock, b = setup(static(ask_size=200))                                   # only 200 shown at the ask
    r = ex.execute(b, "WYNN", "BUY", 500, params(clock, mode="touch"))
    assert r["status"] == "partial"
    assert r["filled"] == 200 and r["remaining"] == 300
    assert b.open_orders() == []                                             # the rest was cancelled, not left behind
    assert clock.now() - pd.Timestamp(START) >= pd.Timedelta(seconds=30)   # waited the full touch_wait_secs


def test_touch_unfilled_when_nothing_displayed():
    clock, b = setup(static(ask_size=0))
    r = ex.execute(b, "WYNN", "BUY", 100, params(clock, mode="touch"))
    assert r["status"] == "unfilled" and r["filled"] == 0
    assert r["avg_price"] is None and r["slippage_bps"] is None
    assert b.open_orders() == []


def test_touch_waits_only_until_filled():
    clock, b = setup(static())
    ex.execute(b, "WYNN", "BUY", 100, params(clock, mode="touch", touch_wait_secs=300))
    assert (clock.now() - pd.Timestamp(START)).total_seconds() <= 5          # first poll sees the fill, stops


# ============================================================================================ quiet hours etc
def test_outside_window_sends_nothing():
    clock, b = setup(static(), start="2026-10-05T13:00:00Z")                  # 09:00 ET
    for mode in ("touch", "twap", "participation"):
        r = ex.execute(b, "WYNN", "BUY", 100, params(clock, mode=mode))
        assert r["status"] == "outside_window" and r["filled"] == 0
    assert b.placed == []
    assert any("outside" in n for n in r["notes"])


def test_enforce_window_false_trades_anyway():
    clock, b = setup(static(), start="2026-10-05T13:00:00Z")
    r = ex.execute(b, "WYNN", "BUY", 100, params(clock, mode="touch", enforce_window=False))
    assert r["status"] == "filled"


def test_window_end_exclusive_at_1530():
    clock, b = setup(static(), start="2026-10-05T19:30:00Z")
    assert ex.execute(b, "WYNN", "BUY", 100, params(clock, mode="touch"))["status"] == "outside_window"


def test_no_quote_and_stale_quote_send_nothing():
    clock, b = setup([(0, 100.05, 100.00, 100, 100)])                         # crossed book
    r = ex.execute(b, "WYNN", "BUY", 100, params(clock, mode="touch"))
    assert r["status"] == "no_quote" and b.placed == []

    clock, b = setup(static(), ts_lag_secs=120)
    r = ex.execute(b, "WYNN", "BUY", 100, params(clock, mode="touch", max_quote_age_secs=30))
    assert r["status"] == "no_quote" and b.placed == []
    r = ex.execute(b, "WYNN", "BUY", 100, params(clock, mode="touch"))        # check off by default
    assert r["status"] == "filled"


def test_zero_shares_is_empty_and_bad_inputs_raise():
    clock, b = setup(static())
    assert ex.execute(b, "WYNN", "BUY", 0, params(clock))["status"] == "empty"
    assert b.placed == []
    for bad in [dict(side="HOLD", shares=10), dict(side="BUY", shares=-5), dict(side="BUY", shares=2.5)]:
        with pytest.raises(ValueError):
            ex.execute(b, "WYNN", bad["side"], bad["shares"], params(clock))
    with pytest.raises(ValueError):
        ex.execute(b, "WYNN", "BUY", 10, params(clock, mode="vwap"))
    with pytest.raises(ValueError):
        ex.execute(b, "WYNN", "BUY", 10, params(clock, mode="twap", peg="mid"))
    with pytest.raises(ValueError):
        ex.execute(b, "WYNN", "BUY", 10, params(clock, mode="participation", participation=0))


# ===================================================================================================== twap
def test_twap_partial_fills_roll_forward_and_final_sweep_crosses():
    # Resting BUY at the bid (100.00) does not fill at first.  At t=190s the ask dips to 100.00 with only
    # 40 shares showing -> a PARTIAL fill of 40.  The shortfall is made up in later slices, and the last
    # tick sweeps the remainder at the ask.
    path = [(0, 100.00, 100.02, 1000, 1000), (190, 99.98, 100.00, 1000, 40), (200, 100.00, 100.02, 1000, 1000)]
    clock, b = setup(path)
    r = ex.execute(b, "WYNN", "BUY", 500,
                   params(clock, mode="twap", twap_children=5, twap_minutes=10, replace_secs=60))
    sizes = [o["shares"] for o in b.placed]
    assert sizes == [100, 100, 200, 200, 260, 260, 360, 360, 460, 460]    # cancel/replace each minute, catching up
    assert [o["limit"] for o in b.placed[:-1]] == [100.00] * 9              # pegged at our own side of the touch
    assert b.placed[-1]["limit"] == 100.02                                  # final tick crosses the spread
    assert r["status"] == "filled" and r["filled"] == 500
    expected_avg = (40 * 100.00 + 460 * 100.02) / 500
    assert r["avg_price"] == pytest.approx(expected_avg)
    assert r["slippage_bps"] == pytest.approx((expected_avg / 100.01 - 1) * 1e4)
    assert r["n_orders"] == 10
    assert b.open_orders() == []
    assert (clock.now() - pd.Timestamp(START)).total_seconds() <= 10 * 60 + 5   # never runs past twap_minutes


class SlowBroker(ScriptedBroker):
    """Every call takes time, as at a real broker."""
    def __init__(self, clock, path, takes, **kw):
        super().__init__(clock, path, **kw)
        self.takes = takes


for _name in ("quotes", "place_limit", "cancel", "open_orders", "fills_since"):
    def _slow(self, *a, _name=_name):
        self.clock.sleep(self.takes())
        return getattr(ScriptedBroker, _name)(self, *a)
    setattr(SlowBroker, _name, _slow)


def test_twap_sends_the_final_cross_however_long_the_calls_take():
    """The rest goes out at the far side also when the calls eat up the time in which the last look should have come."""
    import random
    missed = []
    waits = [lambda s=i / 100: s for i in range(0, 300, 7)]
    waits += [lambda r=random.Random(k), m=m: 0.5 + r.expovariate(1 / m) for k in range(20) for m in (0.1, 0.6, 1.0)]
    for i, takes in enumerate(waits):
        clock = Clock(START)
        b = SlowBroker(clock, [(0, 100.00, 100.05, 1000, 1000)], takes)
        r = ex.execute(b, "WYNN", "BUY", 500, params(clock, mode="twap", twap_children=5, twap_minutes=10, replace_secs=60))
        if r["filled"] != 500 or b.placed[-1]["limit"] != 100.05 or r["notes"]:
            missed.append((i, r["filled"], r["notes"]))
        late = [o for o in b.placed if o["secs"] < 0.8 * 600 and o["limit"] != 100.00]
        assert not late, "the far side is for the end only"
    assert not missed


@pytest.mark.parametrize("hang", [30, 120, 240])
def test_one_call_that_hangs_does_not_send_everything_to_the_far_side_early(hang):
    clock = Clock(START)
    calls = iter([0.0] * 4 + [float(hang)])
    b = SlowBroker(clock, [(0, 100.00, 100.05, 1000, 1000)], lambda: next(calls, 0.0))
    ex.execute(b, "WYNN", "BUY", 1000, params(clock, mode="twap", twap_children=10, twap_minutes=30, replace_secs=60))
    assert min(o["secs"] for o in b.placed if o["limit"] == 100.05) >= 1800 - 2 * 60


def test_a_final_cross_that_could_not_be_sent_is_in_the_notes():
    clock = Clock(START)
    calls = iter([0.0] * 60)
    b = SlowBroker(clock, static(), lambda: next(calls, 200.0))            # the line dies slowly after the first minutes
    r = ex.execute(b, "WYNN", "BUY", 500, params(clock, mode="twap", twap_children=5, twap_minutes=10, replace_secs=60))
    assert r["filled"] == 500 or any("final cross" in n for n in r["notes"])


def test_twap_without_cross_at_end_can_end_unfilled_but_leaves_nothing_open():
    clock, b = setup(static())
    r = ex.execute(b, "WYNN", "BUY", 100,
                   params(clock, mode="twap", twap_children=2, twap_minutes=4, cross_at_end=False))
    assert r["status"] == "unfilled" and r["filled"] == 0 and r["remaining"] == 100
    assert all(o["limit"] == 100.00 for o in b.placed)
    assert b.open_orders() == []


def test_twap_peg_far_fills_each_slice_at_the_touch():
    clock, b = setup(static())
    r = ex.execute(b, "WYNN", "SELL", 100,
                   params(clock, mode="twap", twap_children=4, twap_minutes=4, peg="far"))
    assert [o["shares"] for o in b.placed] == [25, 25, 25, 25]               # one marketable child per minute
    assert r["status"] == "filled" and r["avg_price"] == pytest.approx(100.00)


def test_twap_drift_cancel_buy():
    # a small partial fill, then at t=130s the touch jumps up about 38 bps -> the next tick (180s) must
    # cancel everything and stop, keeping the fill.
    path = [(0, 100.00, 100.02, 1000, 1000),
            (70, 99.98, 100.00, 1000, 30), (80, 100.00, 100.02, 1000, 1000),
            (130, 100.38, 100.40, 1000, 1000)]
    clock, b = setup(path)
    r = ex.execute(b, "WYNN", "BUY", 500,
                   params(clock, mode="twap", twap_children=5, twap_minutes=10, max_drift_bps=15))
    assert r["status"] == "cancelled_drift"
    assert r["filled"] == 30 and r["remaining"] == 470
    assert r["max_drift_bps"] == pytest.approx((100.40 / 100.02 - 1) * 1e4)
    assert max(o["secs"] for o in b.placed) < 180                            # nothing sent after the drift tick
    assert r["n_orders"] == 3
    assert b.open_orders() == []
    assert any("drift" in n for n in r["notes"])
    assert (clock.now() - pd.Timestamp(START)).total_seconds() == 180        # stopped right at the drift tick


def test_twap_drift_cancel_sell():
    path = [(0, 100.00, 100.02, 1000, 1000), (65, 99.60, 99.62, 1000, 1000)]  # bid falls 40 bps
    clock, b = setup(path)
    r = ex.execute(b, "WYNN", "SELL", 300,
                   params(clock, mode="twap", twap_children=3, twap_minutes=6, max_drift_bps=15))
    assert r["status"] == "cancelled_drift" and r["filled"] == 0
    assert b.open_orders() == []
    assert r["max_drift_bps"] == pytest.approx((1 - 99.60 / 100.00) * 1e4)


def test_favourable_move_does_not_trigger_drift_guard():
    path = [(0, 100.00, 100.02, 1000, 1000), (65, 99.60, 99.62, 1000, 1000)]  # price falls, we are BUYING
    clock, b = setup(path)
    r = ex.execute(b, "WYNN", "BUY", 300,
                   params(clock, mode="twap", twap_children=3, twap_minutes=6, max_drift_bps=15))
    assert r["status"] == "filled"                                            # final sweep, at the lower ask
    assert r["max_drift_bps"] <= 0
    assert r["slippage_bps"] < 0                                               # bought below the arrival mid


def test_drift_guard_can_be_switched_off():
    path = [(0, 100.00, 100.02, 1000, 1000), (65, 100.38, 100.40, 1000, 1000)]
    clock, b = setup(path)
    r = ex.execute(b, "WYNN", "BUY", 300,
                   params(clock, mode="twap", twap_children=3, twap_minutes=6, max_drift_bps=None))
    assert r["status"] == "filled"


def test_twap_clipped_to_window_end():
    clock, b = setup(static(), start="2026-10-05T19:25:00Z")                  # 15:25 ET, window closes in 5 min
    r = ex.execute(b, "WYNN", "BUY", 100, params(clock, mode="twap", twap_children=5, twap_minutes=10))
    end = pd.Timestamp("2026-10-05T19:30:00Z")
    assert all(pd.Timestamp("2026-10-05T19:25:00Z") + pd.Timedelta(seconds=o["secs"]) < end for o in b.placed)
    assert clock.now() <= end + pd.Timedelta(seconds=5)
    assert r["status"] == "filled"                                           # the final sweep fits inside the window
    assert b.open_orders() == []


def test_unusable_quote_mid_run_is_skipped_not_traded():
    path = [(0, 100.00, 100.02, 1000, 1000), (50, 100.10, 100.00, 1000, 1000), (130, 100.00, 100.02, 1000, 1000)]
    clock, b = setup(path)
    r = ex.execute(b, "WYNN", "BUY", 100,
                   params(clock, mode="twap", twap_children=2, twap_minutes=4, peg="far"))
    assert all(not (50 <= o["secs"] < 130) for o in b.placed)                # no order while the book was crossed
    assert r["status"] == "filled"
    assert any("unusable" in n for n in r["notes"])


def test_cancel_race_fill_is_counted_not_doubled():
    # the cancel() at the second tick finds the order already filled (returns False); the executor must book
    # that fill and stop, not send another child.
    clock, b = setup(static(), fill_on_cancel=True)
    r = ex.execute(b, "WYNN", "BUY", 100, params(clock, mode="twap", twap_children=1, twap_minutes=2))
    assert r["status"] == "filled" and r["filled"] == 100
    assert r["n_orders"] == 1


# ============================================================================================= participation
def test_participation_child_is_p_times_recent_volume():
    clock, b = setup(static())
    seen = []

    def volume_fn(stock, now, lookback_secs):
        seen.append((stock, lookback_secs))
        return 1000.0                                                        # 1000 shares traded last minute

    r = ex.execute(b, "WYNN", "BUY", 175,
                   params(clock, mode="participation", participation=0.05, peg="far", volume_fn=volume_fn))
    assert [o["shares"] for o in b.placed] == [50, 50, 50, 25]               # 5% of 1000, last child = what is left
    assert seen[0] == ("WYNN", 60.0)
    assert r["status"] == "filled" and r["avg_price"] == pytest.approx(100.02)


def test_participation_skips_quiet_minutes_and_follows_volume():
    clock, b = setup(static())
    t0 = clock.now()
    volume_by_minute = {0: 1000, 1: 0, 2: 2000, 3: 1000}

    def volume_fn(stock, now, lookback_secs):
        return volume_by_minute[int((now - t0).total_seconds() // 60)]

    r = ex.execute(b, "WYNN", "BUY", 200,
                   params(clock, mode="participation", participation=0.05, peg="far", volume_fn=volume_fn))
    assert [o["shares"] for o in b.placed] == [50, 100, 50]                   # minute 1 had no volume: no child
    assert r["status"] == "filled"


def test_participation_without_volume_source_uses_flagged_proxy_and_flat_guess():
    clock, b = setup(static(ask_size=400))
    r = ex.execute(b, "WYNN", "BUY", 60, params(clock, mode="participation", participation=0.05, peg="far"))
    assert b.placed[0]["shares"] == 20                                        # 5% of the displayed 400
    assert any("proxy" in n for n in r["notes"])

    clock, b = setup(static())
    ex.execute(b, "WYNN", "BUY", 60,
               params(clock, mode="participation", participation=0.1, peg="far", volume_per_min=300))
    assert b.placed[0]["shares"] == 30


def test_participation_ends_on_time_without_crossing_and_leaves_nothing_open():
    clock, b = setup(static())
    r = ex.execute(b, "WYNN", "BUY", 1000,
                   params(clock, mode="participation", participation_minutes=3, volume_per_min=2000))
    assert r["status"] == "unfilled"                                          # passive children never traded
    assert all(o["limit"] == 100.00 for o in b.placed)                        # cross_at_end is off for participation
    assert b.open_orders() == []
    assert (clock.now() - pd.Timestamp(START)).total_seconds() <= 3 * 60 + 5


def test_participation_drift_guard():
    path = [(0, 100.00, 100.02, 1000, 1000), (60, 100.38, 100.40, 1000, 1000)]
    clock, b = setup(path)
    r = ex.execute(b, "WYNN", "BUY", 1000, params(clock, mode="participation", volume_per_min=2000))
    assert r["status"] == "cancelled_drift" and b.open_orders() == []


# ===================================================================================== failures stay clean
def test_exception_in_broker_cancels_open_orders_and_reports_error():
    clock, b = setup(static(), fail_quotes_at=3)       # arrival quote, tick-0 quote, then the feed dies
    r = ex.execute(b, "WYNN", "BUY", 100, params(clock, mode="twap", twap_children=2, twap_minutes=4))
    assert r["status"] == "error" and "quote feed died" in r["error"]
    assert b.placed and b.open_orders() == []                                 # the live child was cancelled anyway


def test_uncancellable_order_is_reported_loudly():
    clock, b = setup(static(), stubborn=True)
    r = ex.execute(b, "WYNN", "BUY", 100, params(clock, mode="twap", twap_children=2, twap_minutes=4))
    assert r["status"] == "error" and "could not cancel" in r["error"]
    assert any("WARNING" in n for n in r["notes"])
    assert r["n_orders"] == 1                                                 # it did not pile more orders on top


# ===================================================================================== batch of inventory orders
def test_execute_orders_sells_first_and_sizes_from_usd():
    clock, b = setup(static())
    orders = [{"stock": "WYNN", "usd": 10_000.0}, {"stock": "MGM", "usd": -5_000.0}]
    results = ex.execute_orders(b, orders, params(clock, mode="touch"))
    assert [r["stock"] for r in results] == ["MGM", "WYNN"]                   # sell first
    assert results[0]["side"] == "SELL" and results[0]["requested"] == 50     # 5000 / 100.00
    assert results[1]["side"] == "BUY" and results[1]["requested"] == 99      # 10000 / 100.02, rounded down
    assert all(r["status"] == "filled" for r in results)


def test_execute_orders_bad_quote_is_reported_not_traded():
    clock, b = setup([(0, 100.05, 100.00, 100, 100)])
    results = ex.execute_orders(b, [{"stock": "WYNN", "usd": 1000.0}], params(clock, mode="touch"))
    assert results[0]["status"] == "no_quote" and b.placed == []


# ===================================================================== integration with the real FakeBroker (K1)
# The live loop owns src/live/broker.py.  These tests check that the executor works against ITS FakeBroker.
# FakeBroker has no clock of its own: a replay driver moves time forward in sleep() and pushes the scripted
# quote into the broker with set_quotes() whenever the scripted path changes.
class ReplayClock:
    def __init__(self, broker, stock, path, start=START):
        self.broker, self.stock, self.path = broker, stock, path
        self.t0 = pd.Timestamp(start)
        self.t = self.t0
        self.segment = None
        self.push()

    def now(self):
        return self.t

    def push(self):
        secs = (self.t - self.t0).total_seconds()
        idx = max(i for i, row in enumerate(self.path) if row[0] <= secs)
        if idx != self.segment:
            self.segment = idx
            _, bid, ask, bid_size, ask_size = self.path[idx]
            self.broker.set_quotes({self.stock: {"bid": bid, "ask": ask, "bid_size": bid_size,
                                                 "ask_size": ask_size}}, ts=self.t)

    def sleep(self, secs):
        self.t = self.t + pd.Timedelta(seconds=secs)
        self.push()


def test_works_with_the_real_fakebroker_twap_and_touch():
    broker_mod = pytest.importorskip("src.live.broker")
    path = [(0, 100.00, 100.02, 1000, 1000), (190, 99.98, 100.00, 1000, 40), (200, 100.00, 100.02, 1000, 1000)]

    fb = broker_mod.FakeBroker(fee_per_share=0.005, now=START)
    clock = ReplayClock(fb, "WYNN", path)
    r = ex.execute(fb, "WYNN", "BUY", 500, params(clock, mode="twap", twap_children=5, twap_minutes=10))
    assert [c[3] for c in fb.calls if c[0] == "place_limit"] == [100, 100, 200, 200, 260, 260, 360, 360, 460, 460]
    assert r["status"] == "filled" and r["filled"] == 500
    assert r["avg_price"] == pytest.approx((40 * 100.00 + 460 * 100.02) / 500)
    assert r["fees"] == pytest.approx(500 * 0.005)
    assert fb.open_orders() == []
    assert fb.positions()["WYNN"] == 500

    fb = broker_mod.FakeBroker(now=START)                                     # touch with only 200 shares showing
    clock = ReplayClock(fb, "WYNN", [(0, 100.00, 100.02, 1000, 200)])
    r = ex.execute(fb, "WYNN", "BUY", 500, params(clock, mode="touch"))
    assert r["status"] == "partial" and r["filled"] == 200
    assert fb.open_orders() == []
