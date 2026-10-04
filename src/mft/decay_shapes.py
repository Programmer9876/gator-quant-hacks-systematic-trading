"""
decay_shapes.py -- event-shaped decay curves, an alternative to the plain exponential e^(-b*age).

WHY
  The inventory strategy (src/bot/inventory.py, contract K2) weights every old signal event by
  0.5 ** (age / tau): the signal starts at full strength and fades from the first minute. But our
  edge may be tied to an EVENT (the NGCB revenue release / the planned exit of the v1 trade), not
  to a smooth fade. These curves let the decay-sweep ask that question: is "full strength until the
  planned exit, then fade" (or a hump, or a plain on/off box) better than the plain exponential?

AGE AND RELEASE
  age     = how old the event is, in TRADING SESSIONS (decimals allowed). Same clock as the inventory
            module: weekends, holidays and nights add nothing (src.bot.inventory.session_position).
  release = the event's planned_exit expressed as an age: position(planned_exit) - position(info_ts).
            Typical values in the real event table: A about 7 sessions, B_live about 21, C20 21, weekly 5.
  tau     = half-life in sessions: 0.5 ** (age / tau)  ==  e ** (-b * age) with b = ln 2 / tau.

THE FOUR SHAPES  (w = weight, 1.0 = event counts fully, 0.0 = event counts nothing)
  Plots below: tau 5, release 8, tau_after 4, hump peak = release, ages 0..24 sessions.

  'exp'            w = 0.5 ** (age / tau)                       needs: tau
      Plain half-life decay, identical to the K2 module. Starts at 1 and falls from minute one.

          1.00 |**
          0.80 |  ****
          0.60 |      ****
          0.40 |          ********
          0.20 |                  ***************
          0.00 |                                 ***************
               +------------------------------------------------> age (sessions)
                0                                             24

  'step_then_exp'  w = 1                                  for age <= release     needs: release, tau_after
                   w = 0.5 ** ((age - release) / tau_after) for age >  release
      Full strength until the planned release / exit, then a half-life fade of tau_after.
      Continuous at the release. With release = 0 it is the plain exponential with tau_after.

          1.00 |*****************
          0.80 |                 ***
          0.60 |                    ****
          0.40 |                        ******
          0.20 |                              ************
          0.00 |                                          ******
               +------------------------------------------------> age (sessions)
                               ^ release / planned exit (age 8)
                0                                             24

  'hump'           w = (age / peak) * exp(1 - age / peak)       needs: release (or the optional peak)
      Zero at the moment the event is public, rises to exactly 1.0 at the peak, then decays.
      peak = params['peak'] if given (a fixed number of sessions), else the event's release age.
      A peak below PEAK_FLOOR (0.05 sessions) is raised to PEAK_FLOOR so the formula never divides
      by zero. The decay AFTER the peak is tied to the peak: at 2*peak w = 0.74, at 4*peak w = 0.15.

          1.00 |          **************
          0.80 |      ****              *********
          0.60 |    **                           *********
          0.40 |  **                                      ******
          0.20 | *
          0.00 |*
               +------------------------------------------------> age (sessions)
                               ^ release / planned exit (age 8)
                0                                             24

  'box'            w = 1 for age < release, 0 for age >= release       needs: release
      On/off: the event counts fully until its planned exit, then not at all. This is the v1 trade
      expressed as a weight. At age == release the weight is already 0 (the position is flat).

          1.00 |****************
          0.80 |
          0.60 |
          0.40 |
          0.20 |
          0.00 |                ********************************
               +------------------------------------------------> age (sessions)
                               ^ release / planned exit (age 8)
                0                                             24

  Any age < 0 (event not public yet) gives w = 0 for every shape. NaN in -> NaN out.
  (Plots made by ascii_curve(); run  python -m src.mft.decay_shapes  to redraw them.)

PARAMETER NAMES for weight(age, shape, params):
  'tau' (exp), 'release' (step_then_exp, box, hump), 'tau_after' (step_then_exp), 'peak' (hump, optional).
  Each may be a scalar or an array of the same length as `age` (one value per event), so a whole
  event table is weighted in one call.

decayed_signal_shaped(events, now_ts, shape_by_source, params) mirrors src.bot.inventory.decayed_signal:
  sig[(s, k)] = sum over events (source s, stock k, info_ts < now_ts) of
                (strength * direction) * weight(age, shape of s, parameters of s)
  and returns {(source, stock): value}, keys sorted, {} if nothing is known yet. With every source on
  'exp' it gives the same numbers as the K2 function (tested). A box event that has expired keeps
  its key with value 0.0. Extra params keys are listed in that function's docstring.

STATUS: complete for the four shapes and the signal function. NOT yet wired into the sweep or into
inventory.step() -- that is integration work (swap decayed_signal for decayed_signal_shaped).
"""
import src  # noqa: F401  (always first: puts this process under the memory cap)

import numpy as np
import pandas as pd

SHAPES = ("exp", "step_then_exp", "hump", "box")
PEAK_FLOOR = 0.05          # sessions; smallest hump peak (avoids dividing by zero)

# Used only if src.bot.inventory cannot be imported (it is being edited by other people).
_FALLBACK_TAU = {"A": 6, "B_live": 6, "C20": 20, "weekly": 3}
# Sources that are the same signal as another one, just delayed: borrow its half-life.
_TAU_ALIAS = {"weekly_lag30": "weekly"}


# ---------------------------------------------------------------------------------------------
# The weight curves (pure maths, vectorised)
# ---------------------------------------------------------------------------------------------
def _need(params, key, shape):
    """params[key] or a clear error naming the shape that needs it."""
    if not params or params.get(key) is None:
        raise ValueError(f"shape '{shape}' needs params['{key}']")
    return np.asarray(params[key], dtype=float)


def _positive(x, name):
    """x as float array, error unless every entry is > 0 (a half-life of 0 or less is meaningless)."""
    if not np.all(x > 0):
        raise ValueError(f"{name} must be > 0, got {x}")
    return x


def weight(age, shape, params=None):
    """
    Weight (0..1) of an event that is `age` trading sessions old. Vectorised: `age` may be a
    scalar or an array; any parameter in `params` may be a scalar or an array broadcastable to it.
    Returns a float for scalar input, else an ndarray. See the module docstring for the formulas.
    """
    if shape not in SHAPES:
        raise ValueError(f"unknown shape '{shape}', use one of {SHAPES}")
    a = np.asarray(age, dtype=float)
    a0 = np.maximum(a, 0.0)                    # negative ages are zeroed at the end
    used = [a]                                 # arrays to check for NaN

    if shape == "exp":
        tau = _positive(_need(params, "tau", shape), "tau")
        w = 0.5 ** (a0 / tau)
        used.append(tau)
    elif shape == "step_then_exp":
        rel = np.maximum(_need(params, "release", shape), 0.0)
        tau_after = _positive(_need(params, "tau_after", shape), "tau_after")
        # max(age - release, 0) is 0 up to the release, so the weight is exactly 1 there
        w = 0.5 ** (np.maximum(a0 - rel, 0.0) / tau_after)
        used += [rel, tau_after]
    elif shape == "hump":
        if params and params.get("peak") is not None:
            peak = np.asarray(params["peak"], dtype=float)
        else:
            peak = _need(params, "release", shape)     # default: peak at the release
        peak = np.maximum(peak, PEAK_FLOOR)
        x = a0 / peak
        w = x * np.exp(1.0 - x)                        # 0 at x=0, exactly 1 at x=1
        used.append(peak)
    else:  # box
        rel = np.maximum(_need(params, "release", shape), 0.0)
        w = np.where(a0 < rel, 1.0, 0.0)
        used.append(rel)

    w = np.where(a < 0, 0.0, w)                # not public yet
    bad = np.zeros(np.shape(w), dtype=bool)
    for arr in used:
        bad = bad | np.isnan(arr)
    w = np.where(bad, np.nan, w)               # NaN in -> NaN out (for every shape)
    return float(w) if w.ndim == 0 else w


# ---------------------------------------------------------------------------------------------
# Signal per (source, stock), mirroring src.bot.inventory.decayed_signal
# ---------------------------------------------------------------------------------------------
def _default_tau():
    """Half-lives of the K2 module (A 6, B_live 6, C20 20, weekly 3); a local copy if it won't import."""
    try:
        from src.bot.inventory import DEFAULTS
        return dict(DEFAULTS["tau_sessions"])
    except Exception:       # K2 module may be mid-edit; fall back rather than break the sweep
        return dict(_FALLBACK_TAU)


def _get_clock(p):
    """The session clock: params['clock'] (for tests) or src.bot.inventory.session_position."""
    if p.get("clock") is not None:
        return p["clock"]
    from src.bot.inventory import session_position
    return session_position


def _per_source(value, src, default=None):
    """A parameter given as one number for all sources, or a dict by source (missing -> default)."""
    if isinstance(value, dict):
        return value.get(src, default)
    return default if value is None else value


def _release_ages(sub, info_pos, clock, fallback, src):
    """
    Release age in sessions of each event row: position(planned_exit) - position(info_ts), at least 0.
    A row without a planned_exit uses `fallback` (params['release_sessions']); no fallback -> error.
    """
    have = np.zeros(len(sub), dtype=bool)
    if "planned_exit" in sub.columns:
        exit_ts = pd.to_datetime(sub["planned_exit"], utc=True)
        have = exit_ts.notna().to_numpy()
    out = np.full(len(sub), np.nan)
    if have.any():
        out[have] = np.asarray(clock(exit_ts[have].values), dtype=float) - info_pos[have]
    if not have.all():
        if fallback is None:
            raise ValueError(f"source '{src}' has events without planned_exit; "
                             f"give params['release_sessions'] (sessions) as a fallback")
        out[~have] = fallback
    return np.maximum(out, 0.0)


def decayed_signal_shaped(events, now_ts, shape_by_source=None, params=None):
    """
    Decayed signal per (source, stock) with an event-shaped weight per source:
        sig[(s, k)] = sum over events e (source s, stock k, info_ts < now_ts) of
                      (strength * direction) * weight(age_sessions, shape_by_source[s], ...)
    Same signature idea, input rows and output as src.bot.inventory.decayed_signal:
    `events` = C3 rows (DataFrame or list of dicts: source, stock, info_ts, direction, strength and,
    for the shapes that need a release, planned_exit). Only events strictly before now_ts count.
    Sums run in info_ts order (ties in the order given). Keys with no known event are absent.

    shape_by_source: dict source -> 'exp' | 'step_then_exp' | 'hump' | 'box'. A source not in it
        uses 'exp'. A single string applies to every source.
    params (all optional):
        'tau_sessions'    dict source -> half-life, merged over the K2 defaults (weekly_lag30 borrows
                          weekly's). Used by 'exp'; also the default tau_after of 'step_then_exp'.
        'tau_after'       number, or dict source -> half-life after the release ('step_then_exp').
        'peak'            number, or dict source -> fixed hump peak in sessions (else the release age).
        'release_sessions' number, or dict source -> release age used for events with no planned_exit.
        'variant'         keep only that C3 variant ('hedged' / 'unhedged'), as in K2.
        'clock'           function(timestamps) -> session positions; default is the K2 session clock
                          (scalar in -> float out, array in -> ndarray out). Mostly for tests.
    """
    shapes = shape_by_source if shape_by_source is not None else {}
    all_named = [shapes] if isinstance(shapes, str) else list(shapes.values())
    for name in all_named:
        if name not in SHAPES:
            raise ValueError(f"unknown shape '{name}', use one of {SHAPES}")

    def shape_of(src):
        return shapes if isinstance(shapes, str) else shapes.get(src, "exp")

    p = dict(params or {})
    df = events if isinstance(events, pd.DataFrame) else pd.DataFrame(list(events))
    if len(df) == 0:
        return {}
    if p.get("variant") is not None:
        if "variant" not in df.columns:
            raise ValueError("params['variant'] set but the events have no 'variant' column")
        df = df[df["variant"] == p["variant"]]
    now = pd.Timestamp(now_ts)
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    info = pd.to_datetime(df["info_ts"], utc=True)
    known = np.asarray(info < now)                       # strictly before now
    df, info = df[known], info[known]
    if len(df) == 0:
        return {}
    order = np.argsort(info.values, kind="stable")       # sum in info_ts order
    df, info = df.iloc[order], info.iloc[order]

    clock = _get_clock(p)
    info_pos = np.asarray(clock(info.values), dtype=float)
    age = float(clock(now)) - info_pos

    tau_map = _default_tau()
    tau_map.update(p.get("tau_sessions") or {})
    sources = df["source"].to_numpy()
    w = np.zeros(len(df))
    for src in dict.fromkeys(sources.tolist()):          # each source once, in order of appearance
        rows = np.flatnonzero(sources == src)
        shape = shape_of(src)
        tau = tau_map.get(src, tau_map.get(_TAU_ALIAS.get(src)))
        if tau is None:
            raise ValueError(f"no half-life for source '{src}': give params['tau_sessions']['{src}']")
        wp = {"tau": tau, "tau_after": _per_source(p.get("tau_after"), src, tau)}
        fixed_peak = _per_source(p.get("peak"), src)
        needs_release = shape in ("step_then_exp", "box") or (shape == "hump" and fixed_peak is None)
        if needs_release:
            fallback = _per_source(p.get("release_sessions"), src)
            wp["release"] = _release_ages(df.iloc[rows], info_pos[rows], clock, fallback, src)
        if fixed_peak is not None:
            wp["peak"] = fixed_peak
        w[rows] = weight(age[rows], shape, wp)

    strength_dir = df["strength"].to_numpy(dtype=float) * df["direction"].to_numpy(dtype=float)
    out = {}
    for src, stock, term in zip(sources.tolist(), df["stock"].tolist(), (strength_dir * w).tolist()):
        out[(src, stock)] = out.get((src, stock), 0.0) + term
    return dict(sorted(out.items()))


# ---------------------------------------------------------------------------------------------
# Tiny text plot (used to draw the plots in the docs; handy when reviewing a sweep)
# ---------------------------------------------------------------------------------------------
def ascii_curve(shape, params, max_age, width=56, height=9):
    """A text plot of weight(age) for age 0..max_age. Rows go from 1.00 (top) to 0.00 (bottom)."""
    ages = np.linspace(0.0, max_age, width)
    level = np.rint(weight(ages, shape, params) * (height - 1)).astype(int)
    lines = []
    for row in range(height - 1, -1, -1):
        cells = "".join("*" if lv == row else " " for lv in level)
        lines.append(f"{row / (height - 1):4.2f} |{cells}")
    lines.append("     +" + "-" * width + "> age (sessions)")
    lines.append(f"      0{max_age:>{width - 1}g}")
    return "\n".join(lines)


if __name__ == "__main__":
    # The plots of the module docstring: tau 5, release 8, tau_after 4, hump peak = release.
    demo = {"tau": 5, "release": 8, "tau_after": 4}
    for name in SHAPES:
        print(f"--- {name}  (tau 5, release 8, tau_after 4, peak = release)")
        print(ascii_curve(name, demo, 24, width=48, height=6))
        print()
