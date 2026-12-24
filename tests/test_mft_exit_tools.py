"""
Tests of the D58 exit tools (E1 fair-value take-profit, E2 tiered stop, E3 time stop) in src/mft/backtest.py.

  * DEFAULT OFF: a one-month default run is byte-identical to a reference saved BEFORE the edit
    (sandbox/mft/exit_tools/reference_default.pkl, made by make_reference.py from the pre-edit file); explicit
    e1=False / e2=0 / e3=None change nothing either.
  * each tool fires exactly at the step where it should, on a scripted synthetic price path (a stub Market with one event;
    the real inventory.step, allocation and order chain run on it), for a long and a short signal, and does not fire one
    tick earlier; E1 scales with the event strength; E2 halves, then exits; E3 fires at 3 sessions of age.
  * the effect goes through inventory.step: the target halves at the first E2 tier, goes to 0 at the exit and stays 0
    (sticky) until a newer event re-arms the tools.
  * independent brute-force recomputation on real data (E1, E2, E3 firing steps).
  * NO LOOK-AHEAD: scrambling every price/volume/sigma after step K, and dropping the events published after K, leaves
    every fill, every target and every exit event up to K unchanged.
  * the horizon constants equal the medians of planned_exit - info_ts on the C3 table; bad switches are refused.
Real-data parts need the Databento cache (skipped if missing).
"""
import src  # noqa: F401  (always first: puts this process under the memory cap)

import copy
import math
import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.bot import inventory as inv
from src.mft import backtest as bt
from src.mft import data, events as mft_events

REF = bt.ROOT / "sandbox" / "mft" / "exit_tools" / "reference_default.pkl"
STOCKS = bt.STOCKS
SIGMA = 0.02                                   # daily sigma of the stub market
SIG_H_A = SIGMA * math.sqrt(bt.EXIT_HORIZON_SESSIONS["A"])        # sigma_h of source A


# ------------------------------------------------------------------------------------------------
# Synthetic market: 15 sessions x 12 steps, one MGM event, scripted MGM price path
# ------------------------------------------------------------------------------------------------
def make_stub(mgm_marks, direction=1, strength=1.0, info_ts="2024-03-01 21:00", source="A", extra_events=()):
    """Stub with the attributes run() reads. mgm_marks: array of 180 marks (last close before each decision); the fill
    price of a step equals its mark. Other stocks sit at 50. Returns (mkt, prepared)."""
    days = pd.bdate_range("2024-03-04", "2024-03-22")
    stamps = []
    for d in days:
        for m in bt.decision_minutes(960):
            stamps.append(d + pd.Timedelta(minutes=m))
    ts = pd.DatetimeIndex(stamps).tz_localize("America/New_York")
    n = len(ts)
    assert n == 180 and len(mgm_marks) == n
    mark = np.full((n, 4), 50.0)
    mark[:, 0] = mgm_marks
    mkt = SimpleNamespace(
        n_steps=n, vol_avg=np.full((n, 4), 1e9), vol_now=np.full((n, 4), 1e9), mark_before=mark,
        vol_day=np.full((n, 4), 6.5e9), step_sess=np.repeat(np.arange(len(days)), n // len(days)), paid=np.zeros((len(days), 4)),
        step_ts=ts, step_ts_list=list(ts), kill=np.zeros((n, 4), dtype=bool),
        sigma_stop=np.full((n, 4), SIGMA), sigma_cost=np.full((n, 4), SIGMA), half_bps=np.full((n, 4), 5.0),
        step_ns=ts.tz_convert("UTC").as_unit("ns").asi8, stock_index={s: j for j, s in enumerate(STOCKS)},
        fill_idx=np.tile(np.arange(n)[:, None], (1, 4)).astype(np.int64), fill_px=mark.copy())
    rows = [{"source": source, "stock": "MGM", "info_ts": pd.Timestamp(info_ts, tz="UTC"), "direction": direction,
             "strength": strength}] + list(extra_events)
    prepared = inv.prepare_events(pd.DataFrame(rows))
    return mkt, prepared


def run_stub(mkt, prepared, **kw):
    kw.setdefault("use_stops", False)
    kw.setdefault("use_kill", False)
    return bt.run(mkt, prepared, {"base_usd": 100000.0}, "unhedged", **kw)


def position_after(res, k, j=0):
    """Shares of stock j held after the orders of step k."""
    return sum(f[2] for f in res["fills"] if f[1] == j and f[5] <= k)


def path(changes):
    """Flat 100 with {step_from: price} overrides applied from that step to the next override."""
    x = np.full(180, 100.0)
    steps = sorted(changes)
    for i, s0 in enumerate(steps):
        s1 = steps[i + 1] if i + 1 < len(steps) else 180
        x[s0:s1] = changes[s0]
    return x


def sign_path(x, direction):
    """Mirror a long path for a short signal: the price moves the opposite way."""
    return 100.0 + direction * (x - 100.0)


# ------------------------------------------------------------------------------------------------
# 1. default off
# ------------------------------------------------------------------------------------------------
@pytest.mark.skipif(not REF.exists(), reason="pre-edit reference missing")
def test_default_run_is_byte_identical_to_pre_edit_reference():
    ref = pickle.load(open(REF, "rb"))
    mkt = bt.Market("2024-03-01", "2024-03-29")
    for variant, params in (("hedged", None), ("unhedged", {"theta": 0.25, "k_stop": 1.5, "tier": 0.02, "part_cap": 0.02})):
        r = ref[variant]
        res = bt.run(mkt, bt.load_prepared(variant), params, variant)
        ac = bt.account(mkt, res)
        sm = bt.summarize(mkt, res, ac)
        assert res["fills"] == r["fills"] and len(res["fills"]) > 100
        assert res["unfilled"] == r["unfilled"] and res["skipped_steps"] == r["skipped"]
        assert set(res["diag"]) == set(r["diag"])
        for k in r["diag"]:
            assert np.array_equal(res["diag"][k], r["diag"][k], equal_nan=True), k
        assert ac["daily"].equals(r["daily"]) and np.array_equal(ac["equity_min"], r["equity_min"])
        assert pickle.dumps(sm) == pickle.dumps(r["summary"])
        assert "exits" not in res and "exit_events" not in res and not any(k.startswith("exit") for k in sm)


def test_explicit_off_switches_change_nothing():
    mkt, prep = make_stub(path({0: 100.0, 20: 90.0}))
    a = run_stub(mkt, prep)
    b = run_stub(mkt, prep, e1=False, e2=0, e3=None)
    c = run_stub(mkt, prep, e1=0.0, e2=False, e3=0)
    assert a["fills"] == b["fills"] == c["fills"] and len(a["fills"]) > 0
    assert "exits" not in b and "exits" not in c


def test_switch_normalisation_and_refusals():
    assert bt._exit_config() is None and bt._exit_config(False, 0, None) is None
    assert bt._exit_config(True, True, True) == {"e1": 1.0, "e2": (1.0, 2.0), "e3": 3.0}
    assert bt._exit_config(2.0, 1.5, 5) == {"e1": 2.0, "e2": (1.5, 3.0), "e3": 5.0}
    assert bt._exit_config(e2=(0.5, 1.5))["e2"] == (0.5, 1.5)
    for bad in (dict(e1=-1), dict(e2=-0.5), dict(e3=float("nan")), dict(e2=(2.0, 1.0)), dict(e3=float("inf"))):
        with pytest.raises(ValueError):
            bt._exit_config(**bad)
    mkt, prep = make_stub(path({0: 100.0}))

    class Custom(inv.PreparedEvents):
        pass
    cust = Custom([])
    cust.groups = dict(prep.groups)
    run_stub(mkt, cust, e3=True)                       # a PreparedEvents subclass (sizing views) is accepted
    run_stub(mkt, cust)
    foreign = SimpleNamespace(groups=dict(prep.groups))     # not a PreparedEvents (e.g. an ML signal): refused with a tool on
    with pytest.raises(ValueError):
        run_stub(mkt, foreign, e3=True)


# ------------------------------------------------------------------------------------------------
# 2. each tool fires exactly where expected (synthetic path), long and short
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("direction", [1, -1])
def test_e1_fires_exactly_at_the_signal_implied_move(direction):
    # threshold = 1 x strength 1 x sigma_h = 5.2915%.  Step 29: +5.28% (no), step 30: +5.30% (yes).
    x = sign_path(path({0: 100.0, 29: 105.28, 30: 105.30, 40: 100.0}), direction)
    mkt, prep = make_stub(x, direction=direction)
    res = run_stub(mkt, prep, e1=True)
    assert res["exit_events"] == [(30, "A", "MGM", "E1")]
    assert abs(position_after(res, 29)) > 0 and position_after(res, 30) == pytest.approx(0, abs=1e-9)
    # sticky: the price is back at 100 from step 40 and the signal is unchanged, still flat
    assert position_after(res, 179) == pytest.approx(0, abs=1e-9)
    assert res["diag"]["target"][29, 0] != 0 and res["diag"]["target"][31, 0] == 0
    # without the tool the position stays on
    assert abs(position_after(run_stub(mkt, prep), 179)) > 0


def test_e1_scales_with_strength_and_multiplier_and_ignores_adverse_moves():
    # strength 0.5 -> threshold 2.6458%: +2.60% no, +2.70% yes
    x = path({0: 100.0, 10: 102.6, 11: 102.7})
    mkt, prep = make_stub(x, strength=0.5)
    assert run_stub(mkt, prep, e1=True)["exit_events"] == [(11, "A", "MGM", "E1")]
    # multiplier 2 doubles the threshold (5.2915% for strength 0.5)
    assert run_stub(mkt, prep, e1=2.0)["exit_events"] == []
    x2 = path({0: 100.0, 10: 105.2, 11: 105.4})
    mkt2, prep2 = make_stub(x2, strength=0.5)
    assert run_stub(mkt2, prep2, e1=2.0)["exit_events"] == [(11, "A", "MGM", "E1")]
    # an adverse move of any size never triggers E1
    mkt3, prep3 = make_stub(path({0: 100.0, 10: 80.0}))
    assert run_stub(mkt3, prep3, e1=True)["exit_events"] == []


@pytest.mark.parametrize("direction", [1, -1])
def test_e2_halves_at_one_sigma_h_then_exits_at_two(direction):
    # tiers at 5.2915% and 10.583% adverse. step 20: -5.28% (no), 21: -5.30% (half); step 49: -10.55% (no), 50: -10.60% (exit)
    x = sign_path(path({0: 100.0, 20: 94.72, 21: 94.70, 49: 89.45, 50: 89.40}), direction)
    mkt, prep = make_stub(x, direction=direction)
    res = run_stub(mkt, prep, e2=True)
    assert res["exit_events"] == [(21, "A", "MGM", "E2a"), (50, "A", "MGM", "E2b")]
    p = inv.with_defaults({"base_usd": 100000.0})
    tgt = res["diag"]["target"][:, 0]
    for k in (19, 20, 21, 22, 49):
        want = direction * 1e5 * abs(inv.decayed_signal(prep, mkt.step_ts_list[k], p)[("A", "MGM")])
        want *= 0.5 if 21 <= k < 50 else 1.0
        assert tgt[k] == pytest.approx(want, rel=1e-12), k
    assert np.all(tgt[50:] == 0) and position_after(res, 50) == pytest.approx(0, abs=1e-9)
    # half the position was cut at step 21: the order sells about half of what was held at step 20
    held20 = position_after(res, 20) * mkt.mark_before[20, 0]
    held21 = position_after(res, 21) * mkt.mark_before[21, 0]
    assert held21 / held20 == pytest.approx(0.5, rel=0.05)


def test_e2_custom_tiers_and_favourable_moves_do_nothing():
    x = path({0: 100.0, 10: 97.0})                       # -3.0% = 1.5 x 0.02 x ... first tier 0.5 x sigma_h = 2.6458%
    mkt, prep = make_stub(x)
    assert run_stub(mkt, prep, e2=(0.5, 1.5))["exit_events"] == [(10, "A", "MGM", "E2a")]
    mkt2, prep2 = make_stub(path({0: 100.0, 10: 120.0}))
    assert run_stub(mkt2, prep2, e2=True)["exit_events"] == []


def test_e2_gap_through_both_tiers_fires_both_at_once_and_exit_wins():
    mkt, prep = make_stub(path({0: 100.0, 15: 80.0}))
    res = run_stub(mkt, prep, e2=True)
    assert [(e[0], e[3]) for e in res["exit_events"]] == [(15, "E2a"), (15, "E2b")]
    assert np.all(res["diag"]["target"][15:, 0] == 0)


def test_e3_fires_when_the_event_is_three_sessions_old():
    # event at Fri 2024-03-01 16:00 ET (= Mon 09:30 on the session clock). Age 3 sessions at Thu 03-07 09:30; the first
    # decision at or after that is 10:00 on 03-07 = step 3 x 12 = 36 (03-06 15:30 is 2.92 sessions old).
    mkt, prep = make_stub(path({0: 100.0}))
    res = run_stub(mkt, prep, e3=True)
    assert res["exit_events"] == [(36, "A", "MGM", "E3")]
    assert abs(position_after(res, 35)) > 0 and position_after(res, 36) == pytest.approx(0, abs=1e-9)
    assert position_after(res, 179) == pytest.approx(0, abs=1e-9)
    # N sessions: e3=5 -> Mon-event, age 5 at 03-11 09:30 -> first decision 10:00 on the 6th session day = step 60
    assert run_stub(mkt, prep, e3=5)["exit_events"] == [(60, "A", "MGM", "E3")]
    # the age is measured with the session clock: a weekend adds nothing (event Thursday close, 3 sessions -> Tue 03-12 09:30
    # is NOT right; sessions 03-04 (Mon) ... : checked by brute force below on real data)


def test_a_newer_event_rearms_all_tools():
    ev2 = {"source": "A", "stock": "MGM", "info_ts": pd.Timestamp("2024-03-08 21:00", tz="UTC"), "direction": 1, "strength": 1.0}
    mkt, prep = make_stub(path({0: 100.0, 70: 100.0}), extra_events=[ev2])
    res = run_stub(mkt, prep, e3=True)
    steps = [e[0] for e in res["exit_events"]]
    assert steps[0] == 36 and len(steps) == 2 and steps[1] > 60        # second event (Fri 03-08 close) times out 3 sessions later
    # between the first exit and the new event the target is 0; after the new event it is positive again
    t = res["diag"]["target"][:, 0]
    new_visible = int(np.argmax(np.array([ts.tz_convert("UTC") for ts in mkt.step_ts_list]) > pd.Timestamp("2024-03-08 21:00", tz="UTC")))
    assert np.all(t[36:new_visible] == 0) and t[new_visible] > 0


def test_tools_work_next_to_k_stop_and_without_use_stops():
    mkt, prep = make_stub(path({0: 100.0, 20: 94.0}))            # -6% = 3 daily sigmas: the k_stop = 2 stop fires at step 20
    both = run_stub(mkt, prep, e3=True, use_stops=True)
    exits_only = run_stub(mkt, prep, e3=True, use_stops=False)
    stop_only = run_stub(mkt, prep, use_stops=True)
    assert both["diag"]["stops_on"][25] == 1 and exits_only["diag"]["stops_on"].sum() == 0
    assert both["diag"]["target"][25, 0] == 0 and exits_only["diag"]["target"][25, 0] > 0     # the stop still acts as before
    assert np.array_equal(both["diag"]["target"], stop_only["diag"]["target"])                # E3 adds nothing once stopped
    assert both["exit_events"] == exits_only["exit_events"] == [(36, "A", "MGM", "E3")]       # tools fire with or without the stop
    assert exits_only["diag"]["target"][36, 0] == 0


# ------------------------------------------------------------------------------------------------
# 3. no look-ahead (synthetic and real)
# ------------------------------------------------------------------------------------------------
def test_synthetic_future_prices_do_not_change_earlier_exits():
    rng = np.random.default_rng(7)
    base = 100 + np.cumsum(rng.normal(0, 0.4, 180))
    K = 70
    mkt, prep = make_stub(base)
    res = run_stub(mkt, prep, e1=0.5, e2=True, e3=True)
    pert = base.copy()
    pert[K + 1:] = base[K + 1:] * rng.uniform(0.5, 1.5, 180 - K - 1)
    mkt2, prep2 = make_stub(pert)
    res2 = run_stub(mkt2, prep2, e1=0.5, e2=True, e3=True)
    ev1 = [e for e in res["exit_events"] if e[0] <= K]
    ev2 = [e for e in res2["exit_events"] if e[0] <= K]
    assert ev1 == ev2 and len(ev1) > 0
    assert [f for f in res["fills"] if f[5] <= K] == [f for f in res2["fills"] if f[5] <= K]
    assert np.array_equal(res["diag"]["target"][:K + 1], res2["diag"]["target"][:K + 1])
    assert res["exit_events"] != res2["exit_events"] or res["fills"] != res2["fills"]       # the perturbation did matter later


@pytest.fixture(scope="module")
def real():
    try:
        mkt = bt.Market("2024-02-01", "2024-04-30")
        prep = bt.load_prepared("hedged")
    except Exception as exc:                                  # pragma: no cover
        pytest.skip(f"market data missing: {exc}")
    return mkt, prep


def test_real_future_prices_and_events_do_not_change_earlier_exits(real):
    mkt, prep = real
    kw = dict(e1=True, e2=True, e3=True)
    res = bt.run(mkt, prep, None, "hedged", **kw)
    K = mkt.n_steps // 2
    assert len([e for e in res["exit_events"] if e[0] <= K]) > 5
    rng = np.random.default_rng(3)
    m2 = copy.copy(mkt)
    for name in ("mark_before", "fill_px", "sigma_stop", "sigma_cost", "vol_now", "vol_avg", "half_bps"):
        a = np.array(getattr(mkt, name), dtype=float)
        a[K + 1:] = a[K + 1:] * rng.uniform(0.5, 1.5, a[K + 1:].shape)
        setattr(m2, name, a)
    ev = mft_events.load_events(variant="hedged", sources=list(bt.SOURCES))
    cut = mkt.step_ts_list[K]
    prep2 = inv.prepare_events(ev[ev["info_ts"] < cut])
    res2 = bt.run(m2, prep2, None, "hedged", **kw)
    assert [e for e in res["exit_events"] if e[0] <= K] == [e for e in res2["exit_events"] if e[0] <= K]
    assert [f for f in res["fills"] if f[5] <= K] == [f for f in res2["fills"] if f[5] <= K]
    assert np.array_equal(res["diag"]["target"][:K + 1], res2["diag"]["target"][:K + 1])


# ------------------------------------------------------------------------------------------------
# 4. independent brute force on real data
# ------------------------------------------------------------------------------------------------
def _brute(mkt, prep, p, mult1=None, tiers=None, sessions=None):
    """Recompute the first-firing steps of the tools with plain loops from the raw inputs. A dividend gone ex since the
    reference price is added back: it is cash for the holder, not a loss."""
    out = []
    state = {}
    div = bt._dividends()
    ex = {s: [(d.toordinal(), a) for d, tk, a in zip(div["date"], div["ticker"], div["dividend"]) if tk == s] for s in STOCKS}
    for k in range(mkt.n_steps):
        if not np.all(np.isfinite(mkt.mark_before[k])):
            continue
        ts = mkt.step_ts_list[k]
        now_ns = int(mkt.step_ns[k])
        now_pos = inv.session_position(ts)
        day = ts.toordinal()
        sig = inv.decayed_signal(prep, ts, p)
        for key, (ns, pos, signed) in prep.groups.items():
            vis = [i for i in range(len(ns)) if ns[i] < now_ns]
            if not vis:
                continue
            j = vis[-1]
            stock = key[1]
            sj = mkt.stock_index[stock]
            st = state.get(key)
            if st is None or st["j"] != j:
                st = state[key] = {"j": j, "ref": mkt.mark_before[k, sj], "day": day, "done": set()}
            side = np.sign(sig.get(key, 0.0))
            sg = mkt.sigma_stop[k, sj]
            h = bt.EXIT_HORIZON_SESSIONS[key[0]]
            if side != 0 and np.isfinite(sg):
                paid = sum(a for d, a in ex[stock] if st["day"] < d <= day)
                gain = side * ((mkt.mark_before[k, sj] + paid) / st["ref"] - 1.0)
                sh = sg * math.sqrt(h)
                if mult1 is not None and "E1" not in st["done"] and gain >= mult1 * abs(signed[j]) * sh:
                    st["done"].add("E1")
                    out.append((k, key[0], stock, "E1"))
                if tiers is not None:
                    for name, t in (("E2a", tiers[0]), ("E2b", tiers[1])):
                        if name not in st["done"] and gain <= -t * sh:
                            st["done"].add(name)
                            out.append((k, key[0], stock, name))
            if sessions is not None and "E3" not in st["done"] and now_pos - pos[j] >= sessions:
                st["done"].add("E3")
                out.append((k, key[0], stock, "E3"))
    return out


@pytest.mark.parametrize("switches,brute", [
    (dict(e1=True), dict(mult1=1.0)),
    (dict(e1=0.5), dict(mult1=0.5)),
    (dict(e2=True), dict(tiers=(1.0, 2.0))),
    (dict(e3=True), dict(sessions=3.0)),
    (dict(e3=5), dict(sessions=5.0)),
    (dict(e1=True, e2=(0.75, 1.5), e3=3), dict(mult1=1.0, tiers=(0.75, 1.5), sessions=3.0)),
])
def test_real_data_firing_steps_match_brute_force(real, switches, brute):
    mkt, prep = real
    p = inv.with_defaults(None)
    res = bt.run(mkt, prep, None, "hedged", use_stops=False, **switches)
    want = _brute(mkt, prep, p, **brute)
    assert sorted(res["exit_events"]) == sorted(want)
    assert len(want) > 0
    sm = bt.summarize(mkt, res, bt.account(mkt, res))
    assert sum(sm[f"exit_fires_{t}"] for t in ("E1", "E2a", "E2b", "E3")) == len(want)


def test_exits_change_the_book_through_the_normal_chain(real):
    mkt, prep = real
    base = bt.run(mkt, prep, None, "hedged")
    ex = bt.run(mkt, prep, None, "hedged", e3=True)
    assert ex["fills"] != base["fills"]
    # E3 caps the age of what the book holds: no (source, stock) is kept after 3 sessions, so net targets shrink
    assert np.abs(ex["diag"]["target"]).sum() < np.abs(base["diag"]["target"]).sum()
    assert ex["diag"]["exits_on"].max() > 0


# ------------------------------------------------------------------------------------------------
# 5. constants and the engine self-test
# ------------------------------------------------------------------------------------------------
def test_horizon_constants_equal_the_c3_table_medians():
    ev = mft_events.load_events(variant="hedged", sources=list(bt.SOURCES))
    h = (inv.session_position(pd.DatetimeIndex(ev["planned_exit"])) - inv.session_position(pd.DatetimeIndex(ev["info_ts"])))
    med = pd.Series(h).groupby(ev["source"].to_numpy()).median()
    for s, v in bt.EXIT_HORIZON_SESSIONS.items():
        assert abs(med[s] - v) <= 1.0, (s, med[s], v)
    assert set(bt.EXIT_HORIZON_SESSIONS) == set(bt.SOURCES)


def test_engine_selftest_still_passes():
    assert bt.selftest() == 0


# ------------------------------------------------------------------------------------------------
# 6. the exit tools on the %ADV sizing configs (sandbox/mft/sizing ScaledEvents, a PreparedEvents subclass)
# ------------------------------------------------------------------------------------------------
def _sizing_core():
    import sys
    d = str(bt.ROOT / "sandbox" / "mft" / "sizing")
    if d not in sys.path:
        sys.path.insert(0, d)
    import sizing_core
    return sizing_core


def test_exit_tools_run_on_an_adv_config_and_fire_like_the_brute_force_on_raw_groups(real):
    sc = _sizing_core()
    mkt, prep = real
    cfg = sc.make_config("adv", b=0.001, W="20", tier=0.05, part_cap=0.05, e1=True, e2=True, e3=True,
                         period=("2024-02-01", "2024-04-30"))
    res, _acct, used = sc.run_config_arrays(mkt, prep, cfg, "kwargs")        # used to raise ValueError (type() guard)
    assert isinstance(used.step_ts_list, list) and res["exits"]["e1"] == 1.0
    # the sizing view really scales: its groups differ from the raw ones, and E1 must not see the scaled numbers
    probe = sc.ScaledEvents(prep, sc.adv_per_session(mkt, "20") * 0.001 / sc.BASE_REF)
    probe.set_session(40)
    key = next(iter(prep.groups))
    assert not np.allclose(probe.groups[key][2], prep.groups[key][2]) and probe.raw_groups is prep.groups
    p = inv.with_defaults(None)
    want = _brute(mkt, prep, p, mult1=1.0, tiers=(1.0, 2.0), sessions=3.0)
    assert len(want) > 0 and {e[3] for e in want} >= {"E1", "E3"}
    assert sorted(res["exit_events"]) == sorted(want)
    # the same tools on the fixed-dollar reference give the same firing steps (they do not depend on the size)
    cfg_f = sc.make_config("fixed", base_usd=100000.0, e1=True, e2=True, e3=True, period=("2024-02-01", "2024-04-30"))
    res_f, _a, _m = sc.run_config_arrays(mkt, prep, cfg_f, "kwargs")
    assert sorted(res_f["exit_events"]) == sorted(want)


def test_scaled_events_memo_never_serves_a_stale_array_after_ids_are_reused():
    key = ("A", "MGM")
    cache = {}
    for i in range(3000):                     # fresh arrays each round, old ones freed: id() values get reused
        arr = np.array([1.0 + i, -2.0 - i])
        base = SimpleNamespace(groups={key: (np.array([1, 2]), np.array([0.0, 1.0]), arr)})
        got = bt._ScaledEvents(base, {key: 0.5}, cache).groups[key][2]
        assert np.array_equal(got, arr * 0.5), i
        assert len(cache) == 1                # bounded: one entry per (group, factor)
