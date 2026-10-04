"""
tests/test_pre_executor.py -- independent verifier tests for src/live/executor.py.

Run:  python -m pytest tests/test_pre_executor.py -q

Focus: (1) child orders never exceed the parent, (2) cancel/replace is correct (one child at a time, re-pegged
at the current touch), (3) the drift guard (threshold edges, creep measured from ARRIVAL, both sides, all
sliced modes), (4) slippage math re-derived by hand from the fills, (5) it works with the real K1 FakeBroker.
Also characterises two live hazards (late fill reports, a broker without fills_since) so they stay visible.

Everything runs against src.live.broker.FakeBroker driven by a replay clock (time moves only in sleep()).
"""
import os
import random

import pandas as pd
import pytest

from src.live import executor as ex

broker_mod = pytest.importorskip("src.live.broker")

START = "2026-10-05T14:30:00Z"          # Monday 10:30 New York, inside the quiet-hours window
STOCK = "WYNN"
N_SEEDS = int(os.environ.get("PRE_EXEC_SEEDS", "40"))   # set higher for a longer random soak


# ------------------------------------------------------------------------------------------- test doubles
class GuardBroker(broker_mod.FakeBroker):
    """FakeBroker that checks the executor's promises at the moment every child is sent:
      * no other order of ours on this stock is still working  (cancel/replace, one child at a time)
      * filled so far + the new child <= the parent size       (a child can never overshoot the parent)
    and records the touch at each placement so tests can check the peg."""

    def __init__(self, parent_shares, **kw):
        super().__init__(**kw)
        self.parent = parent_shares
        self.placements = []         # dict(shares, limit, bid, ask, open_before, filled_before)

    def place_limit(self, stock, side, shares, limit, tag):
        open_before = [o for o in self._orders.values() if o["stock"] == stock]
        filled_before = sum(f["shares"] for f in self._fills if f["stock"] == stock)
        q = self._quotes[stock]
        self.placements.append({"shares": shares, "limit": limit, "bid": q["bid"], "ask": q["ask"],
                                "open_before": len(open_before), "filled_before": filled_before})
        assert not open_before, f"child sent while {open_before} still working"
        assert filled_before + shares <= self.parent, (filled_before, shares, self.parent)
        return super().place_limit(stock, side, shares, limit, tag)


class ReplayClock:
    """Fake clock that pushes the scripted quote path into the FakeBroker whenever the segment changes.
    path = list of (secs_from_start, bid, ask, bid_size, ask_size)."""

    def __init__(self, broker, path, start=START):
        self.broker, self.path = broker, path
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
            self.broker.set_quotes({STOCK: {"bid": bid, "ask": ask, "bid_size": bid_size,
                                            "ask_size": ask_size}}, ts=self.t)

    def sleep(self, secs):
        self.t = self.t + pd.Timedelta(seconds=secs)
        self.broker.now = self.t          # keep the broker's pretend clock in step (fill timestamps)
        self.push()


def params(clock, **kw):
    p = {"now_fn": clock.now, "sleep_fn": clock.sleep, "poll_secs": 5.0, "max_drift_bps": 15.0}
    p.update(kw)
    return p


def random_path(rng, minutes=35, step=20):
    """A wandering quote path: a new quote every `step` seconds, tick-sized moves, thin random sizes."""
    path, mid = [], 100.0
    for k in range(int(minutes * 60 / step) + 1):
        mid = round(mid + rng.choice([-0.02, -0.01, 0.0, 0.0, 0.01, 0.02]), 2)
        spread = rng.choice([0.01, 0.02, 0.03])
        bid = round(mid - spread / 2, 2)
        ask = round(bid + spread, 2)
        path.append((k * step, bid, ask, rng.randint(0, 300), rng.randint(0, 300)))
    return path


# ================================================================== 1+2. children never exceed the parent
@pytest.mark.parametrize("seed", range(N_SEEDS))
def test_random_paths_never_overfill_and_one_child_at_a_time(seed):
    rng = random.Random(seed)
    mode = rng.choice(["touch", "twap", "participation"])
    side = rng.choice(["BUY", "SELL"])
    peg = rng.choice(["near", "far"])
    shares = rng.randint(1, 2000)
    fb = GuardBroker(shares, now=START, fee_per_share=0.003)
    clock = ReplayClock(fb, random_path(rng))
    kw = dict(mode=mode, peg=peg, max_drift_bps=rng.choice([None, 5.0, 15.0]),
              twap_children=rng.randint(1, 12), twap_minutes=rng.choice([2, 5, 10]),
              replace_secs=rng.choice([30.0, 60.0]), participation=rng.choice([0.05, 0.2, 1.0]),
              participation_minutes=rng.choice([5, 30]), cross_at_end=rng.choice([None, True, False]),
              volume_per_min=rng.choice([None, 500, 5000]))
    r = ex.execute(fb, STOCK, side, shares, params(clock, **kw))

    assert r["error"] is None, r
    assert 0 <= r["filled"] <= shares
    assert r["filled"] + r["remaining"] == shares
    assert fb.open_orders() == []                                     # nothing left working
    assert abs(fb.positions().get(STOCK, 0)) == r["filled"]           # broker agrees with the report
    assert all(p["shares"] >= 1 for p in fb.placements)
    assert r["n_orders"] == len(fb.placements)
    if r["status"] == "filled":
        assert r["filled"] == shares


def test_twap_rolls_unfilled_slice_forward_without_exceeding_target():
    # first two minutes show only 7 shares at the ask, so passive near-peg children barely fill.
    path = [(0, 100.00, 100.02, 1000, 7)]
    fb = GuardBroker(300, now=START)
    clock = ReplayClock(fb, path)
    r = ex.execute(fb, STOCK, "BUY", 300, params(clock, mode="twap", twap_children=3, twap_minutes=3, peg="far"))
    # far peg: slice 0 asks 100, gets 7; slice 1 target 200 -> child 193, gets 0 (size used up only per quote
    # moment, no new quote pushed) ... every child obeys filled + child <= 300 (GuardBroker asserts it)
    assert r["filled"] <= 300
    for p in fb.placements:
        assert p["filled_before"] + p["shares"] <= 300
    assert fb.open_orders() == []


# =========================================================================== 2. cancel / replace re-pegs
def test_near_peg_follows_the_touch_each_minute():
    # the bid steps up 1 cent per minute and nothing ever trades against our resting bid
    path = [(60 * k, 100.00 + 0.01 * k, 100.05 + 0.01 * k, 1000, 0) for k in range(12)]
    fb = GuardBroker(500, now=START)
    clock = ReplayClock(fb, path)
    r = ex.execute(fb, STOCK, "BUY", 500, params(clock, mode="twap", twap_children=5, twap_minutes=10,
                                                 cross_at_end=False, max_drift_bps=None))
    assert r["status"] == "unfilled" and r["filled"] == 0
    assert len(fb.placements) == 10                                   # one child per minute
    for p in fb.placements:
        assert p["limit"] == pytest.approx(p["bid"])                  # pegged at the CURRENT bid, not the old one
        assert p["open_before"] == 0
    # every child but the last was cancelled before the next one went out
    cancels = [c for c in fb.calls if c[0] == "cancel"]
    assert len(cancels) >= 9
    assert fb.open_orders() == []


def test_sell_near_peg_sits_on_the_ask():
    path = [(0, 100.00, 100.04, 0, 0)]
    fb = GuardBroker(100, now=START)
    clock = ReplayClock(fb, path)
    ex.execute(fb, STOCK, "SELL", 100, params(clock, mode="twap", twap_children=2, twap_minutes=2,
                                              cross_at_end=False))
    assert all(p["limit"] == pytest.approx(100.04) for p in fb.placements)


# ===================================================================================== 3. drift guard
def _drift_run(side, new_bid, new_ask, limit_bps, mode="twap"):
    path = [(0, 100.00, 100.02, 1000, 0), (30, new_bid, new_ask, 1000, 0)]   # nothing displayed: no fills
    fb = GuardBroker(100, now=START)
    clock = ReplayClock(fb, path)
    kw = dict(mode=mode, twap_children=2, twap_minutes=5, max_drift_bps=limit_bps, cross_at_end=False,
              volume_per_min=1000)
    return ex.execute(fb, STOCK, side, 100, params(clock, **kw)), fb


def test_drift_threshold_is_strict_greater_than():
    move = (100.17 / 100.02 - 1) * 1e4                                   # ~15.0 bps on the ask
    r, _ = _drift_run("BUY", 100.15, 100.17, limit_bps=move + 0.01)
    assert r["status"] != "cancelled_drift"
    r, fb = _drift_run("BUY", 100.15, 100.17, limit_bps=move - 0.01)
    assert r["status"] == "cancelled_drift"
    assert fb.open_orders() == []
    assert r["max_drift_bps"] == pytest.approx(move)


@pytest.mark.parametrize("mode", ["twap", "participation"])
def test_drift_guard_sell_uses_the_bid_and_buy_uses_the_ask(mode):
    # bid drops 30 bps but the ask is unchanged: bad for a SELL, irrelevant for a BUY
    r, _ = _drift_run("SELL", 99.70, 100.02, 15.0, mode)
    assert r["status"] == "cancelled_drift"
    r, _ = _drift_run("BUY", 99.70, 100.02, 15.0, mode)
    assert r["status"] != "cancelled_drift"
    # ask rises 30 bps, bid unchanged: bad for BUY only
    r, _ = _drift_run("BUY", 100.00, 100.32, 15.0, mode)
    assert r["status"] == "cancelled_drift"
    r, _ = _drift_run("SELL", 100.00, 100.32, 15.0, mode)
    assert r["status"] != "cancelled_drift"


def test_slow_creep_is_measured_from_arrival_not_from_last_tick():
    # ask creeps up 8 bps per minute: no single step is > 15 bps, but by the 2nd minute it is 16 bps from arrival
    path = [(60 * k, 100.00 + 0.08 * k, 100.02 + 0.08 * k, 1000, 0) for k in range(10)]
    fb = GuardBroker(100, now=START)
    clock = ReplayClock(fb, path)
    r = ex.execute(fb, STOCK, "BUY", 100, params(clock, mode="twap", twap_children=5, twap_minutes=10))
    assert r["status"] == "cancelled_drift"
    assert (clock.now() - pd.Timestamp(START)).total_seconds() == 120
    assert fb.open_orders() == []


def test_drift_cancel_keeps_earlier_fills_and_reports_them():
    path = [(0, 100.00, 100.02, 1000, 1000), (90, 100.40, 100.42, 1000, 1000)]
    fb = GuardBroker(500, now=START)
    clock = ReplayClock(fb, path)
    r = ex.execute(fb, STOCK, "BUY", 500, params(clock, mode="twap", twap_children=5, twap_minutes=10, peg="far"))
    assert r["status"] == "cancelled_drift"
    assert r["filled"] == 100 and r["remaining"] == 400                  # the first slice filled at 100.02
    assert fb.positions()[STOCK] == 100


# ===================================================================================== 4. slippage math
@pytest.mark.parametrize("side", ["BUY", "SELL"])
def test_slippage_and_avg_price_recomputed_by_hand(side):
    path = [(0, 100.00, 100.04, 120, 120), (60, 99.90, 99.94, 120, 120), (120, 100.10, 100.14, 1000, 1000)]
    fb = GuardBroker(300, now=START, fee_per_share=0.01)
    clock = ReplayClock(fb, path)
    r = ex.execute(fb, STOCK, side, 300, params(clock, mode="twap", twap_children=3, twap_minutes=3,
                                                peg="far", max_drift_bps=None))
    fills = [f for f in fb.fills_since(None) if f["stock"] == STOCK]
    n = sum(f["shares"] for f in fills)
    vwap = sum(f["shares"] * f["price"] for f in fills) / n
    arrival_mid = (100.00 + 100.04) / 2
    expected = (vwap / arrival_mid - 1) * 1e4 if side == "BUY" else (1 - vwap / arrival_mid) * 1e4
    assert r["filled"] == n
    assert r["arrival_mid"] == pytest.approx(arrival_mid)
    assert r["avg_price"] == pytest.approx(vwap)
    assert r["slippage_bps"] == pytest.approx(expected)
    assert r["fees"] == pytest.approx(0.01 * n)                          # fees reported separately ...
    assert r["notional"] == pytest.approx(vwap * n)                      # ... and not inside the notional


def test_touch_buy_at_ask_costs_half_spread():
    fb = GuardBroker(10, now=START)
    clock = ReplayClock(fb, [(0, 100.00, 100.10, 1000, 1000)])
    r = ex.execute(fb, STOCK, "BUY", 10, params(clock, mode="touch"))
    assert r["slippage_bps"] == pytest.approx((100.10 / 100.05 - 1) * 1e4)   # ~ +5 bps
    fb = GuardBroker(10, now=START)
    clock = ReplayClock(fb, [(0, 100.00, 100.10, 1000, 1000)])
    r = ex.execute(fb, STOCK, "SELL", 10, params(clock, mode="touch"))
    assert r["slippage_bps"] == pytest.approx((1 - 100.00 / 100.05) * 1e4)   # also ~ +5 bps (a cost)


def test_no_fill_means_no_slippage_number():
    fb = GuardBroker(10, now=START)
    clock = ReplayClock(fb, [(0, 100.00, 100.10, 1000, 0)])
    r = ex.execute(fb, STOCK, "BUY", 10, params(clock, mode="touch"))
    assert r["status"] == "unfilled" and r["slippage_bps"] is None and r["avg_price"] is None


# ============================================================================ 5. real FakeBroker plumbing
def test_second_run_does_not_count_the_first_runs_fills():
    fb = broker_mod.FakeBroker(now=START)
    clock = ReplayClock(fb, [(0, 100.00, 100.02, 1000, 1000)])
    r1 = ex.execute(fb, STOCK, "BUY", 50, params(clock, mode="touch"))
    r2 = ex.execute(fb, STOCK, "BUY", 70, params(clock, mode="touch"))
    assert r1["filled"] == 50 and r2["filled"] == 70
    assert {f["order_id"] for f in r1["fills"]}.isdisjoint({f["order_id"] for f in r2["fills"]})
    assert fb.positions()[STOCK] == 120


def test_other_stocks_orders_are_left_alone():
    fb = broker_mod.FakeBroker(now=START)
    fb.set_quotes({"MGM": {"bid": 40.0, "ask": 40.02, "bid_size": 0, "ask_size": 0}}, ts=START)
    other = fb.place_limit("MGM", "BUY", 10, 39.0, "someone-else")          # resting, not ours
    clock = ReplayClock(fb, [(0, 100.00, 100.02, 1000, 1000)])
    r = ex.execute(fb, STOCK, "BUY", 20, params(clock, mode="twap", twap_children=2, twap_minutes=2))
    assert r["status"] == "filled"
    assert [o["order_id"] for o in fb.open_orders()] == [other]             # the executor did not cancel it


def test_execute_orders_with_fakebroker_sizes_down_and_sells_first():
    fb = broker_mod.FakeBroker(now=START, positions={"MGM": 100})
    fb.set_quotes({"MGM": {"bid": 40.0, "ask": 40.02}, STOCK: {"bid": 100.0, "ask": 100.02}}, ts=START)
    clock_t = [pd.Timestamp(START)]
    p = {"now_fn": lambda: clock_t[0], "sleep_fn": lambda s: None, "mode": "touch", "touch_wait_secs": 0}
    res = ex.execute_orders(fb, [{"stock": STOCK, "usd": 1000.0}, {"stock": "MGM", "usd": -399.0}], p)
    assert [r["stock"] for r in res] == ["MGM", STOCK]
    assert res[0]["side"] == "SELL" and res[0]["requested"] == 9            # 399 // 40.0
    assert res[1]["side"] == "BUY" and res[1]["requested"] == 9             # 1000 // 100.02 (never overspend)
    assert res[1]["requested"] * 100.02 <= 1000.0


# ================================================================== characterised live hazards (documented)
class LateFillBroker(GuardBroker):
    """Like a real broker: a fill is only visible through fills_since() some seconds after it happened,
    and cancel() of an order that already filled still says True.  Guard on overfill is switched off here
    because the point is to SEE what the executor does."""

    def __init__(self, parent_shares, lag_secs, **kw):
        super().__init__(parent_shares, **kw)
        self.lag = pd.Timedelta(seconds=lag_secs)

    def place_limit(self, stock, side, shares, limit, tag):
        return broker_mod.FakeBroker.place_limit(self, stock, side, shares, limit, tag)

    def fills_since(self, ts):
        rows = super().fills_since(ts)
        return [f for f in rows if f["ts"] <= self.now - self.lag]


def test_late_fill_reports_can_overfill_and_the_result_says_so():
    # The executor trusts fills_since() to be complete right after a cancel.  If a fill shows up late, the
    # next child is sized too big.  With FakeBroker this cannot happen; with a real broker it can.  This test
    # pins down that the overshoot is at least REPORTED (filled > requested -> WARNING note).
    path = [(0, 100.00, 100.02, 1000, 0), (55, 100.00, 100.02, 1000, 1000)]
    fb = LateFillBroker(100, lag_secs=30, now=START)
    clock = ReplayClock(fb, path)
    r = ex.execute(fb, STOCK, "BUY", 100, params(clock, mode="twap", twap_children=2, twap_minutes=2,
                                                 peg="far", max_drift_bps=None))
    # t=0: child 50 @ ask, nothing shown.  t=55: it fills, but fills_since hides it for 30 s.  t=60: the
    # executor cancels (already filled), sees 0 filled, sends 100 more -> 150 bought for a 100-share parent.
    broker_total = fb.positions().get(STOCK, 0)
    assert broker_total == 150                                              # the hazard is real
    assert r["filled"] == 150 and r["status"] == "filled"
    assert any("WARNING" in n and "150 > requested 100" in n for n in r["notes"])


class NoFillsBroker(broker_mod.FakeBroker):
    """WebullBroker today: fills_since() raises NotImplementedError."""

    def fills_since(self, ts):
        raise NotImplementedError("not confirmed yet")


def test_broker_without_fills_since_errors_out_and_leaves_nothing_open():
    fb = NoFillsBroker(now=START)
    clock = ReplayClock(fb, [(0, 100.00, 100.02, 1000, 1000)])
    r = ex.execute(fb, STOCK, "BUY", 100, params(clock, mode="touch"))
    assert r["status"] == "error" and "NotImplementedError" in r["error"]
    assert fb.open_orders() == []
    # the broker DID fill the order, but the executor cannot see it -> reports 0. The live loop must
    # reconcile from positions() when status == 'error'.
    assert fb.positions()[STOCK] == 100 and r["filled"] == 0
