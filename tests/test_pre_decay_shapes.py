"""
tests/test_pre_decay_shapes.py -- independent verifier tests for src/mft/decay_shapes.py.

Focus (complements tests/test_decay_shapes.py):
  1. shape formulas checked against hand-written reference formulas
  2. continuity at the switch points (release / peak), and box's intended jump
  3. only events strictly before now_ts count (no look-ahead from future rows)
  4. vectorisation: one array call == a loop of scalar calls; input order does not matter;
     per-event release ages stay aligned with their rows after the internal sort
"""
import math

import numpy as np
import pandas as pd
import pytest

from src.mft.decay_shapes import SHAPES, decayed_signal_shaped, weight

EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


def fake_clock(ts):
    """1 session = 1 calendar day (days since 1970). Scalar in -> float out, array in -> ndarray."""
    scalar = not hasattr(ts, "__len__") or isinstance(ts, str)
    ix = pd.DatetimeIndex([ts] if scalar else ts)
    if ix.tz is None:
        ix = ix.tz_localize("UTC")
    days = np.asarray((ix - EPOCH) / pd.Timedelta(days=1), dtype=float)
    return float(days[0]) if scalar else days


def T(s):
    return pd.Timestamp(s, tz="UTC")


def ev(source, stock, info, strength=1.0, direction=1, exit_=None):
    row = {"source": source, "stock": stock, "info_ts": T(info), "strength": strength,
           "direction": direction}
    if exit_ is not None:
        row["planned_exit"] = T(exit_)
    return row


# ---------------------------------------------------------------------------------------------
# 1. formulas against independent references
# ---------------------------------------------------------------------------------------------
def ref_weight(a, shape, tau=None, rel=None, tau_after=None, peak=None):
    """Plain-python reference of the spec."""
    if a < 0:
        return 0.0
    if shape == "exp":
        return 0.5 ** (a / tau)
    if shape == "step_then_exp":
        return 1.0 if a <= rel else 0.5 ** ((a - rel) / tau_after)
    if shape == "hump":
        pk = peak if peak is not None else rel
        return (a / pk) * math.exp(1 - a / pk)
    if shape == "box":
        return 1.0 if a < rel else 0.0
    raise AssertionError


@pytest.mark.parametrize("shape", SHAPES)
def test_formula_matches_reference(shape):
    rng = np.random.default_rng(1)
    ages = rng.uniform(-3, 40, 500)
    tau, rel, ta = 5.0, 7.3, 2.5
    got = weight(ages, shape, {"tau": tau, "release": rel, "tau_after": ta})
    want = [ref_weight(a, shape, tau=tau, rel=rel, tau_after=ta) for a in ages]
    assert got == pytest.approx(want, rel=1e-12, abs=1e-15)


def test_all_shapes_bounded_0_1():
    ages = np.linspace(-5, 200, 4001)
    for shape in SHAPES:
        w = weight(ages, shape, {"tau": 3.0, "release": 6.0, "tau_after": 2.0})
        assert np.all(w >= 0.0) and np.all(w <= 1.0 + 1e-15), shape


# ---------------------------------------------------------------------------------------------
# 2. continuity at the switch points
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("rel", [0.5, 3.0, 21.0])
def test_step_then_exp_continuous_at_release(rel):
    p = {"release": rel, "tau_after": 3.0}
    eps = 1e-9
    left, at, right = weight(np.array([rel - eps, rel, rel + eps]), "step_then_exp", p)
    assert left == 1.0 and at == 1.0
    assert right == pytest.approx(1.0, abs=1e-9)
    # right derivative ~ -ln2/tau_after (a kink, not a jump)
    h = 1e-6
    d = (weight(rel + h, "step_then_exp", p) - 1.0) / h
    assert d == pytest.approx(-math.log(2) / 3.0, rel=1e-4)


@pytest.mark.parametrize("peak", [0.05, 1.0, 7.0, 21.0])
def test_hump_smooth_max_at_peak(peak):
    eps = 1e-6 * peak
    l, m, r = weight(np.array([peak - eps, peak, peak + eps]), "hump", {"release": peak})
    assert m == pytest.approx(1.0, abs=1e-15)
    assert l == pytest.approx(1.0, abs=1e-9) and r == pytest.approx(1.0, abs=1e-9)
    assert l <= m and r <= m                                   # true maximum, flat tangent


def test_box_jump_exactly_at_release():
    p = {"release": 4.0}
    assert weight(np.nextafter(4.0, 0), "box", p) == 1.0
    assert weight(4.0, "box", p) == 0.0


def test_age_zero_boundary_each_shape():
    p = {"tau": 3.0, "release": 5.0, "tau_after": 2.0}
    assert weight(0.0, "exp", p) == 1.0
    assert weight(0.0, "step_then_exp", p) == 1.0
    assert weight(0.0, "hump", p) == 0.0
    assert weight(0.0, "box", p) == 1.0
    for shape in SHAPES:
        assert weight(-1e-12, shape, p) == 0.0


# ---------------------------------------------------------------------------------------------
# 3. no look-ahead
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("shape", SHAPES)
def test_event_at_now_is_excluded_and_just_before_is_included(shape):
    events = [ev("A", "MGM", "2024-01-10 12:00", exit_="2024-01-15 12:00")]
    p = {"clock": fake_clock, "tau_sessions": {"A": 2.0}}
    assert decayed_signal_shaped(events, T("2024-01-10 12:00"), {"A": shape}, p) == {}
    out = decayed_signal_shaped(events, T("2024-01-10 12:00:00.000001"), {"A": shape}, p)
    assert ("A", "MGM") in out


@pytest.mark.parametrize("shape", SHAPES)
def test_future_events_do_not_change_output(shape):
    past = [ev("A", "MGM", "2024-01-02", 1.0, 1, "2024-01-09"),
            ev("A", "WYNN", "2024-01-04", 0.7, -1, "2024-01-12"),
            ev("weekly", "MGM", "2024-01-05", 0.4, 1, "2024-01-10")]
    future = [ev("A", "MGM", "2024-01-20", 9.0, 1, "2024-01-30"),          # new key after now
              ev("C20", "BYD", "2024-02-01", 5.0, -1, "2024-03-01"),         # unseen source
              ev("weekly", "MGM", "2024-01-08 00:00:01", 3.0, -1, "2024-01-15")]
    now = T("2024-01-08")
    shp = {"A": shape, "weekly": shape, "C20": shape}
    p = {"clock": fake_clock}
    a = decayed_signal_shaped(past, now, shp, p)
    b = decayed_signal_shaped(past + future, now, shp, p)
    assert a == b


def test_naive_now_treated_as_utc_and_tz_aware_info_converted():
    events = [{"source": "A", "stock": "MGM", "info_ts": pd.Timestamp("2024-01-10 07:00", tz="US/Eastern"),
               "strength": 1.0, "direction": 1}]                         # = 12:00 UTC
    p = {"clock": fake_clock, "tau_sessions": {"A": 1.0}}
    assert decayed_signal_shaped(events, pd.Timestamp("2024-01-10 12:00"), "exp", p) == {}
    out = decayed_signal_shaped(events, pd.Timestamp("2024-01-11 12:00"), "exp", p)
    assert out[("A", "MGM")] == pytest.approx(0.5)


# ---------------------------------------------------------------------------------------------
# 4. vectorisation
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("shape", SHAPES)
def test_array_call_equals_scalar_loop_with_per_event_params(shape):
    rng = np.random.default_rng(7)
    n = 300
    ages = rng.uniform(-2, 30, n)
    params = {"tau": rng.uniform(0.5, 20, n), "release": rng.uniform(0, 25, n),
              "tau_after": rng.uniform(0.5, 10, n)}
    vec = weight(ages, shape, params)
    loop = [weight(ages[i], shape, {k: v[i] for k, v in params.items()}) for i in range(n)]
    assert vec == pytest.approx(loop, rel=1e-14, abs=0)


def _random_events(n, seed):
    rng = np.random.default_rng(seed)
    base = T("2024-01-01")
    rows = []
    for _ in range(n):
        info = base + pd.Timedelta(hours=float(rng.uniform(0, 24 * 40)))
        rows.append({"source": rng.choice(["A", "B_live", "C20", "weekly"]),
                     "stock": rng.choice(["MGM", "WYNN", "RRR", "BYD"]),
                     "info_ts": info,
                     "planned_exit": info + pd.Timedelta(hours=float(rng.uniform(0, 24 * 25))),
                     "strength": float(rng.uniform(0.1, 2)), "direction": int(rng.choice([-1, 1]))})
    return pd.DataFrame(rows)


def _brute_force(df, now, shape_by_source, tau_map, tau_after=None):
    """Row-by-row reference: one scalar weight() per event, using the fake clock."""
    out = {}
    nowp = fake_clock(now)
    for r in df.itertuples():
        if not r.info_ts < now:
            continue
        a = nowp - fake_clock(r.info_ts)
        rel = max(fake_clock(r.planned_exit) - fake_clock(r.info_ts), 0.0)
        tau = tau_map[r.source]
        w = ref_weight(a, shape_by_source.get(r.source, "exp"), tau=tau, rel=rel,
                       tau_after=tau_after if tau_after is not None else tau)
        out[(r.source, r.stock)] = out.get((r.source, r.stock), 0.0) + r.strength * r.direction * w
    return dict(sorted(out.items()))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_signal_equals_row_by_row_reference_mixed_shapes(seed):
    df = _random_events(400, seed)
    shp = {"A": "box", "B_live": "hump", "C20": "step_then_exp"}     # weekly -> default exp
    tau_map = {"A": 6, "B_live": 6, "C20": 20, "weekly": 3}
    p = {"clock": fake_clock, "tau_sessions": tau_map, "tau_after": 2.0}
    for now in [T("2024-01-15"), T("2024-01-29 13:37"), T("2024-03-01")]:
        got = decayed_signal_shaped(df, now, shp, p)
        want = _brute_force(df, now, shp, tau_map, tau_after=None)
        # tau_after=2.0 applies to step_then_exp only; recompute C20 with it
        want_c20 = _brute_force(df[df.source == "C20"], now, shp, tau_map, tau_after=2.0)
        want.update(want_c20)
        assert got.keys() == want.keys()
        for k in want:
            assert got[k] == pytest.approx(want[k], rel=1e-10, abs=1e-12), k


def test_shuffled_input_and_duplicate_index_give_same_result():
    df = _random_events(200, 5)
    shp = {"A": "box", "B_live": "hump", "C20": "step_then_exp", "weekly": "step_then_exp"}
    p = {"clock": fake_clock}
    now = T("2024-01-25")
    a = decayed_signal_shaped(df, now, shp, p)
    shuffled = df.sample(frac=1.0, random_state=3)
    b = decayed_signal_shaped(shuffled, now, shp, p)
    dup = pd.concat([df.iloc[:100], df.iloc[100:]]).set_axis([0] * len(df))   # every index label 0
    c = decayed_signal_shaped(dup, now, shp, p)
    lst = decayed_signal_shaped(df.to_dict("records"), now, shp, p)
    for other in (b, c, lst):
        assert other.keys() == a.keys()
        for k in a:
            assert other[k] == pytest.approx(a[k], rel=1e-12, abs=1e-14)


def test_release_age_stays_with_its_row_after_sort():
    # Given in REVERSE info order with very different releases: if the release array were
    # misaligned after the internal sort the box values would swap.
    events = [ev("A", "WYNN", "2024-01-05", 1.0, 1, "2024-01-06"),   # release 1 -> expired at now
              ev("A", "MGM", "2024-01-01", 1.0, 1, "2024-01-30")]    # release 29 -> alive
    out = decayed_signal_shaped(events, T("2024-01-08"), {"A": "box"},
                                {"clock": fake_clock, "tau_sessions": {"A": 1.0}})
    assert out == {("A", "MGM"): 1.0, ("A", "WYNN"): 0.0}


def test_planned_exit_before_info_clamped_to_zero_release():
    events = [ev("A", "MGM", "2024-01-05", 1.0, 1, "2024-01-01")]
    p = {"clock": fake_clock, "tau_sessions": {"A": 2.0}}
    now = T("2024-01-07")
    assert decayed_signal_shaped(events, now, {"A": "box"}, p)[("A", "MGM")] == 0.0
    # step with release 0 == plain exp with tau_after (= tau by default)
    assert decayed_signal_shaped(events, now, {"A": "step_then_exp"}, p)[("A", "MGM")] == pytest.approx(0.5)


def test_exp_everywhere_matches_k2_on_random_events_real_clock():
    inv = pytest.importorskip("src.bot.inventory")
    df = _random_events(150, 11)
    for now in [T("2024-01-20 15:00"), T("2024-02-10 21:00")]:
        mine = decayed_signal_shaped(df, now, "exp", {})
        theirs = inv.decayed_signal(df, now, {})
        assert mine.keys() == theirs.keys()
        for k in theirs:
            assert mine[k] == pytest.approx(theirs[k], rel=1e-12, abs=1e-14)
