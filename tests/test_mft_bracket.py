"""Tests of the 1:1 bracket labeller (sandbox/mft/bracket/labels.py) on SYNTHETIC price paths. No real data is read."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("bracket_labels", ROOT / "sandbox" / "mft" / "bracket" / "labels.py")
L = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L)

T0 = pd.Timestamp("2022-03-01 14:30", tz="UTC")       # a bar start (UTC ns) to hang synthetic minutes on


def make_bars(rows, sess_len=5):
    """rows = list of (open, high, low, close); bar j is minute j, sessions of `sess_len` bars each."""
    a = np.array(rows, float)
    n = len(a)
    idx = np.arange(n)
    ts = (T0 + pd.to_timedelta(idx, unit="m")).as_unit("ns").asi8
    return L.Bars(ts_ns=ts, op=a[:, 0], hi=a[:, 1], lo=a[:, 2], cl=a[:, 3], sidx=idx // sess_len, gidx=idx.copy())


def flat(p, n):
    return [(p, p, p, p)] * n


def secs(minute_index, items):
    """1-second frame for minute `minute_index`; items = list of (second, open, high, low)."""
    base = T0 + pd.Timedelta(minutes=minute_index)
    return pd.DataFrame({"ts": [base + pd.Timedelta(seconds=s) for s, *_ in items],
                         "open": [x[1] for x in items], "high": [x[2] for x in items], "low": [x[3] for x in items]})


# entry price 100, d = 0.02 -> target 102, stop 98 (long)
def run_scan(rows, side=1, d=0.02, last=99, timeout="close", resolver=None):
    bars = make_bars(rows)
    return L.scan_bracket(bars, "MGM", 0, side, d, last, timeout, resolver)


def test_target_first():
    r = run_scan([(100, 100, 100, 100), (100, 101, 99.5, 100.5), (100.5, 102.2, 100, 102), (102, 102, 97, 97)])
    assert r["outcome"] == "target" and r["exit_i"] == 2 and r["exit_px"] == pytest.approx(102.0)
    assert r["gross_ret"] == pytest.approx(0.02) and not r["tiebreak_used"] and not r["gap_fill"]
    assert r["bars_to_exit"] == 2


def test_stop_first():
    r = run_scan([(100, 100, 100, 100), (100, 100.5, 97.9, 98), (98, 103, 98, 103)])
    assert r["outcome"] == "stop" and r["exit_i"] == 1 and r["exit_px"] == pytest.approx(98.0)
    assert r["gross_ret"] == pytest.approx(-0.02)


def test_entry_bar_own_range_is_ignored():
    # the entry bar (index 0) spans both levels, but it happened before the fill at its close
    r = run_scan([(100, 105, 95, 100), (100, 101, 99, 100), (100, 101, 99, 100.2)], last=0)
    assert r["outcome"] == "timeout"


def test_both_in_one_minute_resolved_by_seconds_target_first():
    rows = [(100, 100, 100, 100), (100, 103, 97, 100)]
    res = FrameSecondsFor(secs(1, [(5, 100, 100.5, 99.5), (20, 100.5, 102.5, 100), (40, 100, 100, 97.5)]))
    r = run_scan(rows, resolver=res)
    assert r["outcome"] == "target" and r["tiebreak_used"] and not r["same_second"] and not r["tie_fallback"]
    assert r["exit_px"] == pytest.approx(102.0)


def test_both_in_one_minute_resolved_by_seconds_stop_first():
    rows = [(100, 100, 100, 100), (100, 103, 97, 100)]
    res = FrameSecondsFor(secs(1, [(5, 100, 100.5, 97.8), (30, 98.5, 102.5, 98.4)]))
    r = run_scan(rows, resolver=res)
    assert r["outcome"] == "stop" and r["tiebreak_used"] and r["exit_px"] == pytest.approx(98.0)


def test_same_second_counts_as_stop():
    rows = [(100, 100, 100, 100), (100, 103, 97, 100)]
    res = FrameSecondsFor(secs(1, [(10, 100, 102.5, 97.5)]))
    r = run_scan(rows, resolver=res)
    assert r["outcome"] == "stop" and r["same_second"] and r["tiebreak_used"] and r["exit_px"] == pytest.approx(98.0)


def test_seconds_missing_falls_back_to_stop_and_is_flagged():
    rows = [(100, 100, 100, 100), (100, 103, 97, 100)]
    res = FrameSecondsFor(secs(7, [(10, 100, 101, 99)]))        # seconds of some other minute
    r = run_scan(rows, resolver=res)
    assert r["outcome"] == "stop" and r["tie_fallback"]


def test_tie_without_resolver_raises():
    with pytest.raises(RuntimeError):
        run_scan([(100, 100, 100, 100), (100, 103, 97, 100)])


def test_seconds_outside_the_minute_are_not_used():
    rows = [(100, 100, 100, 100), (100, 103, 97, 100)]
    sec = pd.concat([secs(0, [(50, 100, 100, 97)]),                     # a stop-touching second in the PREVIOUS minute
                     secs(1, [(20, 100, 102.5, 100)]),                  # target in the right minute
                     secs(2, [(1, 100, 100, 97)])])
    r = run_scan(rows, resolver=FrameSecondsFor(sec))
    assert r["outcome"] == "target"


def test_gap_through_stop_fills_at_open():
    # session 0 = bars 0..4; bar 5 opens session 1 at 95, far below the stop 98
    rows = flat(100, 5) + [(95, 96, 94, 95.5), (95.5, 99, 95, 98)]
    r = run_scan(rows)
    assert r["outcome"] == "stop" and r["exit_i"] == 5 and r["exit_px"] == pytest.approx(95.0)
    assert r["gap_fill"] and r["gap_size"] == pytest.approx(3 / 100)
    assert r["gross_ret"] == pytest.approx(-0.05) and r["gross_ret"] < -0.02


def test_gap_through_target_fills_at_open():
    rows = flat(100, 5) + [(104, 105, 103.5, 104.5)]
    r = run_scan(rows)
    assert r["outcome"] == "target" and r["exit_px"] == pytest.approx(104.0) and r["gap_fill"]
    assert r["gap_size"] == pytest.approx(0.02) and r["gross_ret"] == pytest.approx(0.04)


def test_gap_open_beyond_stop_with_bar_also_reaching_target_is_a_stop():
    rows = [(100, 100, 100, 100), (96, 103, 95, 102)]
    r = run_scan(rows)
    assert r["outcome"] == "stop" and r["exit_px"] == pytest.approx(96.0) and not r["tiebreak_used"]


def test_timeout_marks_to_market_at_last_session_close():
    # sessions of 5 bars; last session = 1 -> exit at the close of bar 9
    rows = flat(100, 1) + [(100, 101, 99, 100.5)] * 8 + [(100.5, 101, 99, 101.0)] + [(101, 150, 50, 101)] * 3
    r = run_scan(rows, last=1)
    assert r["outcome"] == "timeout" and r["exit_i"] == 9 and r["exit_px"] == pytest.approx(101.0)
    assert r["gross_ret"] == pytest.approx(0.01) and r["sessions_held"] == 2 and r["bars_to_exit"] == 9


def test_timeout_at_open_of_exit_session():
    rows = flat(100, 5) + [(100.8, 101, 100.5, 100.9)] * 3
    r = run_scan(rows, last=1, timeout="open")
    assert r["outcome"] == "timeout" and r["exit_i"] == 5 and r["exit_px"] == pytest.approx(100.8)


def test_scan_stops_at_last_session():
    # the target is only reached AFTER the last session, so it is a timeout
    rows = flat(100, 5) + [(100, 100.5, 99.5, 100)] * 5 + [(100, 103, 100, 103)] * 5
    r = run_scan(rows, last=1)
    assert r["outcome"] == "timeout" and r["exit_i"] == 9


def test_short_side_mirrors_long():
    path_up = [(100, 100, 100, 100), (100, 101, 99.5, 100.5), (100.5, 102.2, 100, 102)]
    long = run_scan(path_up, side=1)
    # mirror every price p -> 200 - p (so the move is the same in dollars, opposite in direction) for a short
    mir = [(200 - o, 200 - lo, 200 - hi, 200 - c) for o, hi, lo, c in path_up]
    short = run_scan(mir, side=-1)
    assert long["outcome"] == short["outcome"] == "target"
    assert short["target_px"] == pytest.approx(98.0) and short["stop_px"] == pytest.approx(102.0)
    # a short loses when price rises
    up = [(100, 100, 100, 100), (100, 102.5, 100, 102.4)]
    s = run_scan(up, side=-1)
    assert s["outcome"] == "stop" and s["exit_px"] == pytest.approx(102.0) and s["gross_ret"] == pytest.approx(-0.02)
    # a short hits its target when price falls
    dn = [(100, 100, 100, 100), (100, 100, 97.9, 98.0)]
    s = run_scan(dn, side=-1)
    assert s["outcome"] == "target" and s["exit_px"] == pytest.approx(98.0) and s["gross_ret"] == pytest.approx(0.02)


def test_short_gap_and_tie_mirror():
    rows = flat(100, 5) + [(105, 106, 104, 105)]                 # gap UP through a short's stop (102)
    s = run_scan(rows, side=-1)
    assert s["outcome"] == "stop" and s["exit_px"] == pytest.approx(105.0) and s["gap_fill"]
    assert s["gap_size"] == pytest.approx(0.03) and s["gross_ret"] == pytest.approx(-0.05)
    both = [(100, 100, 100, 100), (100, 103, 97, 100)]
    res = FrameSecondsFor(secs(1, [(5, 100, 100.2, 97.5), (30, 99, 102.5, 99)]))     # price falls first = a short's target
    s = run_scan(both, side=-1, resolver=res)
    assert s["outcome"] == "target" and s["tiebreak_used"] and s["exit_px"] == pytest.approx(98.0)


def test_touching_a_level_counts():
    r = run_scan([(100, 100, 100, 100), (100, 102, 100, 101)])
    assert r["outcome"] == "target"


# ------------------------------------------------------------------------------------------------ sigma
def test_sigma_uses_only_data_before_the_entry_day():
    rng = np.random.default_rng(3)
    closes = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, 200)))
    s = 120
    base = L.sigma_before(closes, s)
    changed = closes.copy()
    changed[s:] = changed[s:] * 7 + 1000                            # destroy everything from the entry day onward
    assert L.sigma_before(changed, s) == base
    # also the close of the day before is used (the prior close), but not the entry day's own close
    changed2 = closes.copy()
    changed2[s - 1] *= 1.5
    assert L.sigma_before(changed2, s) != base
    # vectorised version agrees
    ser = L.sigma_series(closes)
    assert ser[s] == pytest.approx(base) and np.isnan(ser[10])
    # a manual computation: the last 60 log returns up to the prior close
    r = np.diff(np.log(closes[:s]))[-60:]
    assert base == pytest.approx(np.std(r, ddof=1))


def test_sigma_needs_enough_history():
    closes = np.linspace(10, 11, 40)
    assert np.isnan(L.sigma_before(closes, 20))                     # 19 returns < 30
    assert np.isfinite(L.sigma_before(closes, 35))


def test_d_scales_with_sqrt_h_and_k():
    sigma_d = 0.02
    d = lambda k, h: k * sigma_d * np.sqrt(h)                       # noqa: E731  the definition used in run()
    assert d(1, 3) == pytest.approx(0.02 * np.sqrt(3)) and d(1.5, 3) == pytest.approx(1.5 * d(1, 3))


# ------------------------------------------------------------------------------------------------ decision minute
def test_decision_minute_rules():
    dates = pd.to_datetime(["2022-03-01", "2022-03-02", "2022-03-04"]).to_numpy("datetime64[ns]")   # no session on 03-03
    close_min = np.array([960, 960, 780])
    f = lambda ts: L.decision_session_minute(pd.Timestamp(ts, tz=L.NY), dates, close_min)      # noqa: E731
    assert f("2022-03-01 17:00") == (1, 600)                         # evening release -> next session 10:00
    assert f("2022-03-02 09:30") == (1, 600)                         # B_live 09:30 -> 10:00 the same day
    assert f("2022-03-02 10:00") == (1, 600)                         # exactly on a decision minute -> that minute
    assert f("2022-03-02 10:00:30") == (1, 630)
    assert f("2022-03-02 15:31") == (2, 600)                         # after the last decision -> next session
    assert f("2022-03-03 12:00") == (2, 600)                         # a day without a session
    assert f("2022-03-04 12:31") is None or f("2022-03-04 12:31")[0] > 2   # early close: last decision 12:30


class FrameSecondsFor(L.FrameSeconds):
    """FrameSeconds that ignores the stock argument (the synthetic bars are 'MGM')."""


# ============================================================================================ calibrate.py (D61 job 2)
_spec_c = importlib.util.spec_from_file_location("bracket_calibrate", ROOT / "sandbox" / "mft" / "bracket" / "calibrate.py")
C = importlib.util.module_from_spec(_spec_c)
_spec_c.loader.exec_module(C)


def test_kelly_hand_numbers():
    # p 0.7, d 5 %, c 1 %: win +4 %, loss -6 %  ->  x* = 0.7/0.06 - 0.3/0.04 = 11.6667 - 7.5
    assert C.kelly_fraction(0.7, 0.05, 0.01) == pytest.approx(0.7 / 0.06 - 0.3 / 0.04)
    assert C.kelly_fraction(0.7, 0.05, 0.01) == pytest.approx(4.166666667, rel=1e-9)
    # no cost: x* = (2p - 1)/d
    assert C.kelly_fraction(0.55, 0.05, 0.0) == pytest.approx(2.0)
    # x* is exactly 0 at the hurdle p = 0.5 + c/(2d)
    assert C.kelly_fraction(0.6, 0.05, 0.01) == pytest.approx(0.0, abs=1e-12)
    # d <= c: a win would not even pay the cost
    assert np.isnan(C.kelly_fraction(0.9, 0.01, 0.01))
    assert np.isnan(C.kelly_fraction(0.9, 0.01, 0.02))
    # a coin flip with a cost is a losing bet
    assert C.kelly_fraction(0.5, 0.05, 0.01) < 0


def test_hurdle_hand_numbers():
    assert C.hurdle_p(0.05, 0.01) == pytest.approx(0.6)
    assert C.hurdle_p(0.03, 0.0) == pytest.approx(0.5)
    assert C.hurdle_p(0.04, 0.02) == pytest.approx(0.75)
    assert C.hurdle_p(0.01, 0.02) == 1.0                      # d <= c -> never
    assert C.clears_hurdle(0.61, 0.05, 0.01)
    assert not C.clears_hurdle(0.60, 0.05, 0.01)              # strict inequality: p == hurdle does not trade
    assert not C.clears_hurdle(0.59, 0.05, 0.01)
    assert not C.clears_hurdle(0.99, 0.01, 0.02)


def test_plan_size_half_kelly_and_cap():
    const_cost = lambda usd: 0.01                              # 1 % round trip at any size
    # p 0.7, d 5 %: x* = 4.1667; half-Kelly 2.0833 x capacity 1e6 = 2.08e6 (cap far away)
    r = C.plan_size(0.7, 0.05, const_cost, 1e6, 1e9)
    assert r["trade"] and r["size"] == pytest.approx(0.5 * 4.1666666667 * 1e6) and not r["capped"]
    assert r["hurdle"] == pytest.approx(0.6) and r["c"] == pytest.approx(0.01)
    # same bet, the stock only has room for 300k -> capped at the room
    r = C.plan_size(0.7, 0.05, const_cost, 1e6, 3e5)
    assert r["trade"] and r["size"] == pytest.approx(3e5) and r["capped"]
    # below the hurdle -> no trade
    r = C.plan_size(0.59, 0.05, const_cost, 1e6, 1e9)
    assert (not r["trade"]) and r["why"] == "below_hurdle" and r["size"] == 0.0
    # no room left
    r = C.plan_size(0.9, 0.05, const_cost, 1e6, 500.0)
    assert (not r["trade"]) and r["why"] == "no_room"
    # a position too small to bother with
    r = C.plan_size(0.6001, 0.05, const_cost, 1e5, 1e9)           # 0.5 x 0.0042 x 1e5 = about 210 dollars
    assert (not r["trade"]) and r["why"] == "too_small"


def test_plan_size_iterates_cost_with_size():
    # cost grows with size: c(usd) = 1 % + usd * 1e-9. Hand iteration for p 0.7, d 5 %, capacity 1e6, base 1e5, n_iter 1:
    #   c0 = 0.0101 -> x0 = 0.7/0.0601 - 0.3/0.0399 ; size1 = 0.5 x0 1e6 (cap not binding)
    #   c1 = 0.01 + size1 e-9 -> x1 ; size2 = 0.5 x1 1e6
    cost = lambda usd: 0.01 + usd * 1e-9
    x0 = 0.7 / (0.05 + 0.0101) - 0.3 / (0.05 - 0.0101)
    s1 = 0.5 * x0 * 1e6
    c1 = 0.01 + s1 * 1e-9
    x1 = 0.7 / (0.05 + c1) - 0.3 / (0.05 - c1)
    r = C.plan_size(0.7, 0.05, cost, 1e6, 1e12, base_usd=1e5, n_iter=1)
    assert r["trade"] and r["size"] == pytest.approx(0.5 * x1 * 1e6, rel=1e-9)
    assert r["c"] == pytest.approx(c1, rel=1e-9)
    # a trade that clears the hurdle at the small base size but not at the size it asks for is dropped on the second look
    big = lambda usd: 0.0005 + usd * 4e-8
    r = C.plan_size(0.56, 0.05, big, 1e7, 1e12, base_usd=1e5, n_iter=1)
    assert not r["trade"] and r["why"] == "below_hurdle"


def test_win_flag_timeout_rule():
    out = C.win_flag(["target", "stop", "timeout", "timeout", "timeout"], [0.05, -0.05, 0.01, -0.01, 0.0])
    assert out.tolist() == [1.0, 0.0, 1.0, 0.0, 0.0]


def _toy_frame(seed=0, n_per_year=120, years=(2019, 2020, 2021, 2022)):
    rng = np.random.default_rng(seed)
    rows = []
    for y in years:
        s = rng.uniform(0, 3, n_per_year)
        w = (rng.uniform(size=n_per_year) < 0.4 + 0.1 * s).astype(float)
        es = pd.to_datetime([f"{y}-{1 + i % 12:02d}-10" for i in range(n_per_year)])
        rows.append(pd.DataFrame({"entry_session": es, "exit_ts": (es + pd.Timedelta(days=5)).tz_localize("America/New_York"),
                                  "s1": s, "win": w}))
    return pd.concat(rows, ignore_index=True)


def test_isotonic_is_monotone_and_in_range():
    f = C.fit_isotonic([1, 2, 3, 4, 5, 6], [0, 1, 0, 1, 1, 1])
    p = f(np.linspace(0, 7, 50))
    assert (np.diff(p) >= -1e-12).all() and p.min() >= 0 and p.max() <= 1
    # the pooled block of (2, 3) is 0.5 each
    assert f([2.0])[0] == pytest.approx(0.5) and f([3.0])[0] == pytest.approx(0.5)


def test_walk_forward_uses_only_past_years():
    df = _toy_frame()
    p1, info1, _ = C.walk_forward_p(df, "s1", (2021, 2022))
    # rows of the test year only
    assert p1[df["entry_session"].dt.year < 2021].isna().all() and p1[df["entry_session"].dt.year >= 2021].notna().all()
    # 1) scrambling the labels of the TEST year and later years must not change that year's p
    df2 = df.copy()
    late = df2["entry_session"].dt.year >= 2021
    df2.loc[late, "win"] = 1.0 - df2.loc[late, "win"]
    p2, _, _ = C.walk_forward_p(df2, "s1", (2021,))
    m = df["entry_session"].dt.year == 2021
    assert np.allclose(p1[m], p2[m])
    # 2) for 2022 the 2021 labels matter (a different fit) but the 2022 labels do not
    df3 = df.copy()
    y22 = df3["entry_session"].dt.year == 2022
    df3.loc[y22, "win"] = 0.0
    p3, _, _ = C.walk_forward_p(df3, "s1", (2022,))
    assert np.allclose(p1[y22], p3[y22])
    df4 = df.copy()
    y21 = df4["entry_session"].dt.year == 2021
    df4.loc[y21, "win"] = 1.0 - df4.loc[y21, "win"]
    p4, _, _ = C.walk_forward_p(df4, "s1", (2022,))
    assert not np.allclose(p1[y22], p4[y22])
    # training sizes are all earlier years
    assert info1[2021][0] == 240 and info1[2022][0] == 360


def test_walk_forward_embargo_drops_holds_running_into_the_test_year():
    df = _toy_frame(n_per_year=60)
    # a December-2020 entry whose bracket only closes in 2021: its label is not known on 1 Jan 2021 and must not be used
    i = df.index[(df["entry_session"].dt.year == 2020)][-1]
    df.loc[i, "exit_ts"] = pd.Timestamp("2021-01-20", tz="America/New_York")
    p1, info1, _ = C.walk_forward_p(df, "s1", (2021,))
    assert info1[2021][0] == 60 + 60 - 1                                   # 2019 + 2020 minus the one that exits in 2021
    df2 = df.copy()
    df2.loc[i, "win"] = 1.0 - df2.loc[i, "win"]
    df2.loc[i, "s1"] = 99.0
    p2, _, _ = C.walk_forward_p(df2, "s1", (2021,))
    assert np.allclose(p1.dropna(), p2.dropna())


def test_brier_and_skill_hand_numbers():
    assert C.brier([0.5, 0.5], [1, 0]) == pytest.approx(0.25)
    assert C.brier_skill([0.5, 0.5], [1, 0], [0.5, 0.5]) == pytest.approx(0.0)
    assert C.brier_skill([1.0, 0.0], [1, 0], [0.5, 0.5]) == pytest.approx(1.0)
    # worse than the base rate -> negative
    assert C.brier_skill([0.0, 1.0], [1, 0], [0.5, 0.5]) == pytest.approx(-3.0)


def test_reliability_bins_and_auc():
    p = np.linspace(0.1, 0.9, 100)
    y = (np.arange(100) % 2).astype(float)
    r = C.reliability(p, y)
    assert len(r) == 10 and (r["n"] == 10).all() and r["mean_p"].is_monotonic_increasing
    assert r["mean_p"].iloc[0] == pytest.approx(p[:10].mean())
    auc, se = C.auc_and_se(np.arange(40), np.r_[np.zeros(20), np.ones(20)])
    assert auc == pytest.approx(1.0)
    auc, _ = C.auc_and_se(np.arange(40), np.r_[np.ones(20), np.zeros(20)])
    assert auc == pytest.approx(0.0)


class _FakeMkt:
    def __init__(self, adv=1e8, one_way=0.0005):
        self.adv_v, self.ow = adv, one_way

    def adv_on(self, date):
        return pd.Series({s: self.adv_v for s in C.STOCKS})

    def one_way_frac(self, stock, ts, usd, done=0.0):
        return self.ow

    def carry_frac(self, stock, side, entry_px, entry_day, exit_day):
        return 0.0


def _toy_entries(specs):
    rows = []
    for i, (ent, ext, stock) in enumerate(specs):
        e, x = pd.Timestamp(ent, tz="UTC"), pd.Timestamp(ext, tz="UTC")
        rows.append(dict(event_id=f"e{i}", stock=stock, source="A", side=1, k=1.0, h_kind="3s", h_sessions=3, entry_ts=e, exit_ts=x,
                         entry_session=e.tz_convert("America/New_York").tz_localize(None).normalize(), decision_ts=e, d=0.05,
                         outcome="target", gross_ret=0.05, bars_to_exit=390, exit_px=105.0, entry_px=100.0))
    return pd.DataFrame(rows)


def test_simulate_caps_per_stock_including_open_brackets():
    df = _toy_entries([("2023-03-01 15:00", "2023-03-03 20:00", "MGM"),      # first: takes the whole cap
                       ("2023-03-02 15:00", "2023-03-04 20:00", "MGM"),      # overlaps -> no room left
                       ("2023-03-02 15:00", "2023-03-04 20:00", "WYNN"),     # other stock: its own cap
                       ("2023-03-06 15:00", "2023-03-08 20:00", "MGM")])     # first is closed -> full cap again
    p = pd.Series(0.95, index=df.index)
    tr = C.simulate(df, _FakeMkt(), p=p, tier=0.05)
    cap = 0.05 * 1e8
    assert tr["trade"].tolist() == [True, False, True, True]
    assert tr["why"].tolist() == ["traded", "no_room", "traded", "traded"]
    assert tr.loc[0, "size"] == pytest.approx(cap) and tr.loc[0, "capped"]
    assert tr.loc[2, "size"] == pytest.approx(cap) and tr.loc[3, "size"] == pytest.approx(cap)
    # P&L of a 5 % winner: size x 5 % minus 2 legs of 5 bp on (about) the same dollars
    assert tr.loc[0, "gross_pnl"] == pytest.approx(cap * 0.05)
    assert tr.loc[0, "cost"] == pytest.approx(cap * 0.0005 + cap * 1.05 * 0.0005)
    assert tr.loc[0, "pnl"] == pytest.approx(tr.loc[0, "gross_pnl"] - tr.loc[0, "cost"])


def test_simulate_capacity_scales_the_size_below_the_cap():
    # capacity C = tier x sum(ADV) = 0.05 x 4e8 = 2e7. p 0.52, d 5 %, c = 2 x 5 bp = 0.001: x* = 0.52/0.051 - 0.48/0.049
    df = _toy_entries([("2023-03-01 15:00", "2023-03-03 20:00", "MGM")])
    tr = C.simulate(df, _FakeMkt(), p=pd.Series(0.52, index=df.index), tier=0.05)
    x = 0.52 / 0.051 - 0.48 / 0.049
    assert tr.loc[0, "kelly"] == pytest.approx(x)
    assert tr.loc[0, "size"] == pytest.approx(0.5 * x * 2e7) and not tr.loc[0, "capped"]
    assert tr.loc[0, "hurdle"] == pytest.approx(0.5 + 0.001 / 0.1)


def test_simulate_fixed_size_trades_everything():
    df = _toy_entries([("2023-03-01 15:00", "2023-03-03 20:00", "MGM"), ("2023-03-01 15:00", "2023-03-03 20:00", "MGM")])
    tr = C.simulate(df, _FakeMkt(), fixed_usd=20_000.0)
    assert tr["trade"].all() and (tr["size"] == 20_000.0).all()
