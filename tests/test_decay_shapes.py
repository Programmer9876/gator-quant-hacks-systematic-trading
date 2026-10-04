"""
tests/test_decay_shapes.py -- tests for src/mft/decay_shapes.py (event-shaped decay curves).

Sections
  1. weight(): the limits and key values of each shape ('exp', 'step_then_exp', 'hump', 'box')
  2. weight(): shared rules (negative age, NaN, scalar vs array, per-event parameters, errors)
  3. decayed_signal_shaped(): small hand-checked cases on a fake clock (1 session = 1 calendar day)
  4. decayed_signal_shaped(): against the real K2 module / session clock / real event table
     (skipped automatically if src.bot.inventory or the events parquet is missing)
  5. ascii_curve()
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.mft import decay_shapes as ds
from src.mft.decay_shapes import SHAPES, decayed_signal_shaped, weight

ROOT = Path(__file__).resolve().parents[1]
EVENTS_PARQUET = ROOT / "sandbox" / "mft" / "events" / "signal_events.parquet"


# ---------------------------------------------------------------------------------------------
# 1. weight(): each shape's limits
# ---------------------------------------------------------------------------------------------
def test_exp_limits():
    p = {"tau": 4.0}
    assert weight(0.0, "exp", p) == 1.0                       # fresh event: full weight
    assert weight(4.0, "exp", p) == pytest.approx(0.5)        # one half-life: half
    assert weight(8.0, "exp", p) == pytest.approx(0.25)
    assert weight(400.0, "exp", p) < 1e-20                    # far out: ~0
    grid = weight(np.linspace(0, 30, 301), "exp", p)
    assert np.all(np.diff(grid) < 0)                          # strictly decreasing


def test_exp_is_e_to_minus_b_age():
    tau = 6.0
    b = math.log(2) / tau
    ages = np.array([0.0, 0.3, 1.0, 5.5, 20.0])
    assert weight(ages, "exp", {"tau": tau}) == pytest.approx(np.exp(-b * ages), rel=1e-12)


def test_step_then_exp_limits():
    p = {"release": 5.0, "tau_after": 3.0}
    assert weight(0.0, "step_then_exp", p) == 1.0
    assert weight(4.99, "step_then_exp", p) == 1.0            # flat before the release
    assert weight(5.0, "step_then_exp", p) == 1.0             # still 1 AT the release (continuous)
    assert weight(8.0, "step_then_exp", p) == pytest.approx(0.5)     # release + tau_after
    assert weight(11.0, "step_then_exp", p) == pytest.approx(0.25)
    assert weight(500.0, "step_then_exp", p) < 1e-20
    grid = weight(np.linspace(0, 30, 601), "step_then_exp", p)
    assert np.all(np.diff(grid) <= 0)                         # never goes up


def test_step_then_exp_with_release_zero_is_plain_exp():
    ages = np.linspace(0, 20, 41)
    step = weight(ages, "step_then_exp", {"release": 0.0, "tau_after": 3.0})
    assert step == pytest.approx(weight(ages, "exp", {"tau": 3.0}), rel=1e-12)


def test_hump_limits():
    p = {"release": 4.0}                                      # peak defaults to the release
    assert weight(0.0, "hump", p) == 0.0                      # zero when the event is public
    assert weight(4.0, "hump", p) == pytest.approx(1.0)       # exactly 1 at the peak
    assert weight(8.0, "hump", p) == pytest.approx(2 * math.exp(-1))     # 0.7358 at 2 x peak
    assert weight(16.0, "hump", p) == pytest.approx(4 * math.exp(-3))    # 0.1991 at 4 x peak
    assert weight(4000.0, "hump", p) == pytest.approx(0.0, abs=1e-12)    # decays to 0
    ages = np.linspace(0, 40, 4001)
    w = weight(ages, "hump", p)
    assert w.max() <= 1.0 + 1e-12                             # never above 1 ...
    assert ages[np.argmax(w)] == pytest.approx(4.0, abs=0.02)   # ... and the max sits at the peak
    before, after = w[ages <= 4.0], w[ages >= 4.0]
    assert np.all(np.diff(before) > 0)                        # rises up to the peak
    assert np.all(np.diff(after) < 0)                         # falls after it


def test_hump_explicit_peak_overrides_release_and_tiny_peak_is_safe():
    # an explicit peak wins over the release
    assert weight(2.0, "hump", {"release": 10.0, "peak": 2.0}) == pytest.approx(1.0)
    # peak only, no release is enough
    assert weight(3.0, "hump", {"peak": 3.0}) == pytest.approx(1.0)
    # release 0 (or tiny) must not give NaN / inf: the peak is floored at PEAK_FLOOR
    w = weight(np.array([0.0, 0.01, 0.05, 1.0]), "hump", {"release": 0.0})
    assert np.all(np.isfinite(w))
    assert w[2] == pytest.approx(1.0)                         # peak sits at the floor


def test_box_limits():
    p = {"release": 5.0}
    assert weight(0.0, "box", p) == 1.0
    assert weight(4.999, "box", p) == 1.0
    assert weight(5.0, "box", p) == 0.0                       # flat as soon as the exit is reached
    assert weight(50.0, "box", p) == 0.0
    assert weight(0.0, "box", {"release": 0.0}) == 0.0        # exit at the same moment: never counts


# ---------------------------------------------------------------------------------------------
# 2. weight(): shared rules
# ---------------------------------------------------------------------------------------------
PARAMS = {"tau": 3.0, "release": 5.0, "tau_after": 2.0}


@pytest.mark.parametrize("shape", SHAPES)
def test_negative_age_is_zero(shape):
    assert weight(-0.001, shape, PARAMS) == 0.0
    assert np.all(weight(np.array([-5.0, -1e9]), shape, PARAMS) == 0.0)


@pytest.mark.parametrize("shape", SHAPES)
def test_nan_in_nan_out(shape):
    assert math.isnan(weight(float("nan"), shape, PARAMS))
    out = weight(np.array([1.0, np.nan, 2.0]), shape, PARAMS)
    assert np.isnan(out[1]) and not np.isnan(out[0]) and not np.isnan(out[2])


@pytest.mark.parametrize("shape", SHAPES)
def test_weights_stay_between_0_and_1(shape):
    w = weight(np.linspace(-3, 80, 2001), shape, PARAMS)
    assert np.all(w >= 0.0) and np.all(w <= 1.0 + 1e-12)


@pytest.mark.parametrize("shape", SHAPES)
def test_scalar_in_float_out_array_in_array_out(shape):
    assert isinstance(weight(2.0, shape, PARAMS), float)
    out = weight([1.0, 2.0, 3.0], shape, PARAMS)              # a plain list works too
    assert isinstance(out, np.ndarray) and out.shape == (3,)


def test_per_event_parameters_broadcast():
    # four events with their own release / tau_after, all looked at when they are 6 sessions old
    age = np.full(4, 6.0)
    release = np.array([2.0, 6.0, 8.0, 10.0])
    tau_after = np.array([4.0, 4.0, 4.0, 4.0])
    step = weight(age, "step_then_exp", {"release": release, "tau_after": tau_after})
    assert step == pytest.approx([0.5 ** (4 / 4), 1.0, 1.0, 1.0])
    box = weight(age, "box", {"release": release})
    assert list(box) == [0.0, 0.0, 1.0, 1.0]
    # same answer as one-by-one calls
    one_by_one = [weight(6.0, "step_then_exp", {"release": r, "tau_after": 4.0}) for r in release]
    assert step == pytest.approx(one_by_one)


def test_unknown_shape_and_bad_parameters_raise():
    with pytest.raises(ValueError, match="unknown shape"):
        weight(1.0, "triangle", {})
    with pytest.raises(ValueError, match="needs params"):
        weight(1.0, "exp", {})                                # no tau
    with pytest.raises(ValueError, match="needs params"):
        weight(1.0, "box", None)                              # no release
    with pytest.raises(ValueError, match="needs params"):
        weight(1.0, "step_then_exp", {"release": 3.0})        # no tau_after
    with pytest.raises(ValueError, match="needs params"):
        weight(1.0, "hump", {})                               # neither release nor peak
    with pytest.raises(ValueError, match="> 0"):
        weight(1.0, "exp", {"tau": 0.0})
    with pytest.raises(ValueError, match="> 0"):
        weight(1.0, "step_then_exp", {"release": 1.0, "tau_after": -2.0})


# ---------------------------------------------------------------------------------------------
# 3. decayed_signal_shaped() on a fake clock: 1 session = 1 calendar day, so ages are easy by hand
# ---------------------------------------------------------------------------------------------
EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


def fake_clock(ts):
    """Stand-in for the session clock: position = days since 1970 (float). Scalar in -> float out."""
    scalar = not hasattr(ts, "__len__") or isinstance(ts, str)
    ix = pd.DatetimeIndex([ts] if scalar else ts)
    if ix.tz is None:
        ix = ix.tz_localize("UTC")
    days = np.asarray((ix - EPOCH) / pd.Timedelta(days=1), dtype=float)
    return float(days[0]) if scalar else days


def event(source, stock, info, strength=1.0, direction=1, exit_=None, variant=None):
    """One C3-style row. info / exit_ are date strings ('2024-01-01' = midnight UTC)."""
    row = {"source": source, "stock": stock, "info_ts": pd.Timestamp(info, tz="UTC"),
           "strength": strength, "direction": direction,
           "planned_exit": None if exit_ is None else pd.Timestamp(exit_, tz="UTC")}
    if variant is not None:
        row["variant"] = variant
    return row


def sig(events, now, shapes=None, **params):
    """decayed_signal_shaped on the fake clock with the given extra params."""
    return decayed_signal_shaped(events, pd.Timestamp(now, tz="UTC"), shapes,
                                 {"clock": fake_clock, **params})


def test_exp_signal_matches_hand_calculation_and_stacks():
    events = [event("A", "MGM", "2024-01-01", strength=1.5, direction=-1),   # age 2 -> 0.5 -> -0.75
              event("A", "MGM", "2024-01-02", strength=1.0, direction=+1)]   # age 1 -> 0.7071
    out = sig(events, "2024-01-03", tau_sessions={"A": 2.0})
    assert list(out) == [("A", "MGM")]
    assert out[("A", "MGM")] == pytest.approx(-0.75 + 0.5 ** 0.5, rel=1e-12)


def test_only_events_strictly_before_now_count():
    events = [event("A", "MGM", "2024-01-03")]                # stamped exactly at now
    assert sig(events, "2024-01-03") == {}
    assert sig(events, "2024-01-02") == {}                    # in the future
    assert sig(events, "2024-01-03 00:00:01") != {}


def test_empty_events_give_empty_dict():
    assert sig([], "2024-01-03") == {}
    assert sig(pd.DataFrame(columns=["source", "stock", "info_ts"]), "2024-01-03") == {}


def test_step_then_exp_signal():
    events = [event("A", "MGM", "2024-01-01", strength=2.0, direction=-1, exit_="2024-01-06")]
    shapes, kw = {"A": "step_then_exp"}, {"tau_after": 3.0}   # release = 5 days
    assert sig(events, "2024-01-04", shapes, **kw)[("A", "MGM")] == pytest.approx(-2.0)   # before
    assert sig(events, "2024-01-06", shapes, **kw)[("A", "MGM")] == pytest.approx(-2.0)   # at release
    assert sig(events, "2024-01-09", shapes, **kw)[("A", "MGM")] == pytest.approx(-1.0)   # +tau_after
    assert sig(events, "2024-01-12", shapes, **kw)[("A", "MGM")] == pytest.approx(-0.5)   # +2 tau_after
    assert sig(events, "2024-01-15", shapes, **kw)[("A", "MGM")] == pytest.approx(-0.25)  # +3 tau_after


def test_step_then_exp_tau_after_defaults_to_tau_sessions_and_can_be_per_source():
    events = [event("A", "MGM", "2024-01-01", exit_="2024-01-06"),
              event("C20", "MGM", "2024-01-01", exit_="2024-01-06")]
    out = sig(events, "2024-01-10", "step_then_exp",           # one string = every source
              tau_sessions={"A": 4.0, "C20": 20.0}, tau_after={"C20": 2.0})
    assert out[("A", "MGM")] == pytest.approx(0.5)             # tau_after = tau_sessions['A'] = 4, 4 days past
    assert out[("C20", "MGM")] == pytest.approx(0.25)          # tau_after = 2, 4 days past


def test_box_signal_keeps_key_with_zero_after_expiry():
    events = [event("A", "MGM", "2024-01-01", strength=1.0, direction=1, exit_="2024-01-06")]
    assert sig(events, "2024-01-05", {"A": "box"})[("A", "MGM")] == 1.0
    assert sig(events, "2024-01-06", {"A": "box"})[("A", "MGM")] == 0.0
    assert sig(events, "2024-02-01", {"A": "box"})[("A", "MGM")] == 0.0


def test_hump_signal_peaks_at_release():
    events = [event("A", "WYNN", "2024-01-01", strength=1.2, direction=1, exit_="2024-01-05")]  # release 4
    peak = sig(events, "2024-01-05", {"A": "hump"})[("A", "WYNN")]
    early = sig(events, "2024-01-03", {"A": "hump"})[("A", "WYNN")]           # age 2 = half the peak age
    assert peak == pytest.approx(1.2)
    assert early == pytest.approx(1.2 * 0.5 * math.exp(0.5))
    fixed = sig(events, "2024-01-04", {"A": "hump"}, peak=3.0)[("A", "WYNN")]  # explicit peak, age 3
    assert fixed == pytest.approx(1.2)


def test_different_shapes_for_different_sources_and_unlisted_sources_default_to_exp():
    events = [event("A", "MGM", "2024-01-01", exit_="2024-01-03"),
              event("C20", "MGM", "2024-01-01", exit_="2024-01-03"),
              event("weekly", "MGM", "2024-01-01", exit_="2024-01-03")]
    out = sig(events, "2024-01-04", {"A": "box", "C20": "step_then_exp"},
              tau_sessions={"weekly": 3.0, "C20": 20.0}, tau_after={"C20": 1.0})
    assert out[("A", "MGM")] == 0.0                            # box: expired
    assert out[("C20", "MGM")] == pytest.approx(0.5)           # 1 day past release, tau_after 1
    assert out[("weekly", "MGM")] == pytest.approx(0.5 ** (3 / 3))   # exp, age 3
    assert list(out) == sorted(out)                            # keys come back sorted


def test_opposite_directions_cancel_and_stocks_are_separate():
    events = [event("A", "MGM", "2024-01-01", strength=1.0, direction=1),
              event("A", "MGM", "2024-01-01", strength=1.0, direction=-1),
              event("A", "WYNN", "2024-01-01", strength=1.0, direction=1)]
    out = sig(events, "2024-01-05")
    assert out[("A", "MGM")] == pytest.approx(0.0, abs=1e-15)
    assert out[("A", "WYNN")] > 0


def test_variant_filter_and_dataframe_input():
    rows = [event("A", "MGM", "2024-01-01", variant="hedged"),
            event("A", "MGM", "2024-01-01", variant="unhedged")]
    both = sig(pd.DataFrame(rows), "2024-01-03", tau_sessions={"A": 2.0})
    one = sig(pd.DataFrame(rows), "2024-01-03", tau_sessions={"A": 2.0}, variant="hedged")
    assert both[("A", "MGM")] == pytest.approx(2 * one[("A", "MGM")])    # counted twice without the filter
    with pytest.raises(ValueError, match="variant"):
        sig([event("A", "MGM", "2024-01-01")], "2024-01-03", variant="hedged")


def test_missing_planned_exit():
    no_exit = [event("A", "MGM", "2024-01-01")]
    with pytest.raises(ValueError, match="release_sessions"):
        sig(no_exit, "2024-01-05", {"A": "box"})
    # fallback release age of 10 sessions: still inside the box at day 4
    assert sig(no_exit, "2024-01-05", {"A": "box"}, release_sessions=10)[("A", "MGM")] == 1.0
    assert sig(no_exit, "2024-01-12", {"A": "box"}, release_sessions={"A": 10})[("A", "MGM")] == 0.0
    # a mix: one row with an exit, one without
    mixed = no_exit + [event("A", "WYNN", "2024-01-01", exit_="2024-01-03")]
    out = sig(mixed, "2024-01-05", {"A": "box"}, release_sessions=10)
    assert out[("A", "MGM")] == 1.0 and out[("A", "WYNN")] == 0.0
    # the exp shape never needs planned_exit (not even a column)
    plain = [{k: v for k, v in no_exit[0].items() if k != "planned_exit"}]
    assert sig(plain, "2024-01-05")[("A", "MGM")] > 0


def test_unknown_source_and_unknown_shape_raise():
    with pytest.raises(ValueError, match="no half-life"):
        sig([event("ZZ", "MGM", "2024-01-01")], "2024-01-03")
    assert sig([event("ZZ", "MGM", "2024-01-01")], "2024-01-03", tau_sessions={"ZZ": 1.0})   # fine when given
    with pytest.raises(ValueError, match="unknown shape"):
        sig([event("A", "MGM", "2024-01-01")], "2024-01-03", {"A": "triangle"})
    with pytest.raises(ValueError, match="unknown shape"):
        sig([event("A", "MGM", "2024-01-01")], "2024-01-03", "triangle")


def test_weekly_lag30_borrows_the_weekly_half_life():
    events = [event("weekly_lag30", "MGM", "2024-01-01"), event("weekly", "MGM", "2024-01-01")]
    out = sig(events, "2024-01-04", tau_sessions={"weekly": 3.0})
    assert out[("weekly_lag30", "MGM")] == pytest.approx(out[("weekly", "MGM")])


def test_inputs_are_not_mutated():
    rows = pd.DataFrame([event("A", "MGM", "2024-01-01", exit_="2024-01-05")])
    before = rows.copy()
    shapes, params = {"A": "box"}, {"clock": fake_clock, "tau_sessions": {"A": 2.0}}
    shapes_before, params_before = dict(shapes), dict(params)
    decayed_signal_shaped(rows, pd.Timestamp("2024-01-09", tz="UTC"), shapes, params)
    pd.testing.assert_frame_equal(rows, before)
    assert shapes == shapes_before and params == params_before


# ---------------------------------------------------------------------------------------------
# 4. against the real K2 module, the real session clock and the real event table
# ---------------------------------------------------------------------------------------------
def test_exp_everywhere_equals_k2_decayed_signal_on_synthetic_events():
    inv = pytest.importorskip("src.bot.inventory")
    events = [event("A", "MGM", "2024-03-04 22:00", strength=1.3, direction=1),
              event("A", "RRR", "2024-03-04 22:00", strength=1.3, direction=-1),
              event("C20", "MGM", "2024-02-20 22:00", strength=1.0, direction=-1),
              event("weekly", "WYNN", "2024-03-11 14:00", strength=0.7, direction=1),
              event("B_live", "BYD", "2024-03-01 14:30", strength=2.0, direction=-1)]
    now = pd.Timestamp("2024-03-12 17:00", tz="UTC")
    mine = decayed_signal_shaped(events, now, {})              # no clock given -> the real session clock
    k2 = inv.decayed_signal(events, now)
    assert mine.keys() == k2.keys()
    for key in k2:
        assert mine[key] == pytest.approx(k2[key], rel=1e-12, abs=1e-15)


def test_release_age_uses_the_real_session_clock():
    pytest.importorskip("src.bot.inventory")
    # info Friday 2024-03-08 close (16:00 EST = 21:00 UTC); planned exit Tuesday 03-12 close (16:00 EDT = 20:00 UTC)
    # Mon + Tue = 2 sessions; the weekend adds nothing.
    events = [{"source": "A", "stock": "MGM", "info_ts": pd.Timestamp("2024-03-08 21:00", tz="UTC"),
               "strength": 1.0, "direction": 1, "planned_exit": pd.Timestamp("2024-03-12 20:00", tz="UTC")}]
    at = lambda s: pd.Timestamp(s, tz="UTC")                   # noqa: E731
    box = lambda s: decayed_signal_shaped(events, at(s), {"A": "box"})[("A", "MGM")]   # noqa: E731
    assert box("2024-03-11 20:00") == 1.0                      # Monday close: 1 session old
    assert box("2024-03-12 19:59") == 1.0                      # a minute before the planned exit
    assert box("2024-03-12 20:00") == 0.0                      # Tuesday close: the exit is reached
    step = lambda s: decayed_signal_shaped(events, at(s), {"A": "step_then_exp"},   # noqa: E731
                                           {"tau_after": 1.0})[("A", "MGM")]
    assert step("2024-03-12 20:00") == pytest.approx(1.0)      # age 2 == release
    assert step("2024-03-13 20:00") == pytest.approx(0.5)      # Wednesday close: 1 session = tau_after later


@pytest.mark.skipif(not EVENTS_PARQUET.exists(), reason="signal_events.parquet not built")
def test_real_event_table_smoke_and_exp_parity():
    inv = pytest.importorskip("src.bot.inventory")
    ev = pd.read_parquet(EVENTS_PARQUET)
    ev = ev[(ev["variant"] == "hedged") & ev["source"].isin(list(inv.DEFAULTS["tau_sessions"]))]
    for now in ["2019-06-14 20:00", "2022-11-30 15:30", "2024-12-20 19:00"]:
        now = pd.Timestamp(now, tz="UTC")
        k2 = inv.decayed_signal(ev, now)
        mine = decayed_signal_shaped(ev, now, {})
        assert mine.keys() == k2.keys() and len(k2) > 0
        for key in k2:
            assert mine[key] == pytest.approx(k2[key], rel=1e-9, abs=1e-12)
        for shape in SHAPES:                                   # every shape runs and is finite
            out = decayed_signal_shaped(ev, now, shape, {"tau_after": 3.0})
            assert out.keys() == k2.keys()
            assert all(np.isfinite(v) for v in out.values())
        # box can never be bigger than the sum of strengths of the events still inside their window
        box = decayed_signal_shaped(ev, now, "box")
        assert all(abs(box[k]) <= abs(ev[(ev["source"] == k[0]) & (ev["stock"] == k[1])
                                         & (pd.to_datetime(ev["info_ts"], utc=True) < now)]["strength"]).sum() + 1e-9
                   for k in box)


@pytest.mark.skipif(not EVENTS_PARQUET.exists(), reason="signal_events.parquet not built")
def test_real_event_table_with_weekly_lag30_source():
    pytest.importorskip("src.bot.inventory")
    ev = pd.read_parquet(EVENTS_PARQUET)
    ev = ev[(ev["variant"] == "hedged") & (ev["source"] == "weekly_lag30")]
    out = decayed_signal_shaped(ev, pd.Timestamp("2023-05-10 15:00", tz="UTC"), "step_then_exp")
    assert out and all(k[0] == "weekly_lag30" for k in out)


# ---------------------------------------------------------------------------------------------
# 5. ascii_curve()
# ---------------------------------------------------------------------------------------------
def test_ascii_curve_shape_of_the_text():
    text = ds.ascii_curve("box", {"release": 5.0}, 20, width=40, height=5)
    lines = text.split("\n")
    assert len(lines) == 5 + 2                                 # 5 rows + axis + labels
    assert lines[0].startswith("1.00 |") and lines[4].startswith("0.00 |")
    assert lines[0][6:].startswith("*") and lines[0].count("*") > 0     # box starts at the top ...
    assert lines[4].rstrip().endswith("*")                              # ... and ends at the bottom
    assert lines[1].count("*") == 0                                     # nothing in between
    exp_lines = ds.ascii_curve("exp", {"tau": 5.0}, 20, width=40, height=5).split("\n")
    assert exp_lines[0][6] == "*"                                       # exp starts at 1.00
    assert sum(line.count("*") for line in exp_lines) == 40             # exactly one star per column
