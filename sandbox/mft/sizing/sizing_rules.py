"""
sizing_rules.py -- the pure selection logic of the D59 search under the D60 comparison rule (no engine, no I/O, so it can be
unit-tested on hand tables).

* sharpe / se_sharpe       annualised Sharpe of daily P&L and its standard error (used at the END, to judge the pick, not to select)
  (the D60 scorecard itself - expectancy bps with its SE, profit factor, hold, drawdown, cost share, skew, the gates - is
  src/mft/scorecard.py; sizing_select.py feeds it and this file only compares the cards)
* select_d60               the D60 COMPARISON RULE: (i) gates, (ii) rank by expectancy bps, (iii) within one SE of the best take
                           the LARGEST mean gross exposure; tiebreaks higher profit factor, then shorter p90 hold; if no setting
                           passes the gates apply (ii)-(iii) to all and label the pick NOT DEPLOYABLE (+ the gate failing most often)
* eligible_test_years      test years = years with enough days and enough earlier history
* refine_axes / converged  the round-to-round refinement grid and the stopping rule (pick repeats in two rounds, max 4)
"""
import math

import numpy as np
import pandas as pd

PERIODS = 252
W_ORDER = ("5", "20", "60", "mix")
GATE_NAMES = ("expectancy", "profit_factor", "cost_share", "p90_hold")


# ------------------------------------------------------------------------------------------------
# Sharpe and its standard error (reported at the END, D60 amendment)
# ------------------------------------------------------------------------------------------------
def sharpe(x, periods=PERIODS) -> float:
    """Annualised Sharpe of a daily P&L / return series (ddof 1); NaN if fewer than 2 values or no variation."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float("nan")
    sd = x.std(ddof=1)
    return float(x.mean() / sd * math.sqrt(periods)) if sd > 1e-12 else float("nan")


def se_sharpe(sr_annual: float, n: int, periods=PERIODS) -> float:
    """SE of an annualised Sharpe from n daily returns: sqrt((1 + SR_d^2 / 2) / n) x sqrt(periods), SR_d = SR / sqrt(periods)."""
    if not (n > 0 and np.isfinite(sr_annual)):
        return float("nan")
    sr_d = sr_annual / math.sqrt(periods)
    return math.sqrt((1.0 + sr_d * sr_d / 2.0) / n) * math.sqrt(periods)



# ------------------------------------------------------------------------------------------------
# The D60 comparison rule
# ------------------------------------------------------------------------------------------------
def fails_by_gate(rows: pd.DataFrame) -> dict:
    """How many rows fail each gate (rows carry boolean columns gate_<name>)."""
    return {g: int((~rows[f"gate_{g}"].astype(bool)).sum()) for g in GATE_NAMES}


def select_d60(rows: pd.DataFrame, n_se: float = 1.0, prefer_fewer_tools: bool = False) -> dict:
    """The D60 COMPARISON RULE on a table with one row per config and the columns
         gate_expectancy, gate_profit_factor, gate_cost_share, gate_p90_hold (bool), exp_bps, se_bps, mean_gross,
         profit_factor, p90_hold [, tools]
    (i) keep configs passing all four gates; (ii) the best after-cost expectancy in bps; (iii) among configs within n_se standard errors of
    the best (se_bps of the best config = the card's expectancy_bps_se_nw, see src/mft/scorecard.py) take the LARGEST mean gross
    exposure; ties: higher profit factor, then shorter p90 hold, then the
    lower row number.  If no config passes the gates the same (ii)-(iii) runs on all configs with a finite expectancy and the result is
    labelled NOT DEPLOYABLE with the gate that fails most often.  prefer_fewer_tools (exit alternation): the same rule, and when two configs
    tie on capacity, profit factor and p90 hold the one with FEWER switched-on exit tools wins (D60: 'preferring fewer tools on ties').
    Returns dict(pick = row position or None, deployable, label, best, se, candidates, fails, worst_gate, n_pass)."""
    rows = rows.reset_index(drop=True)
    n = len(rows)
    fails = fails_by_gate(rows) if n else {g: 0 for g in GATE_NAMES}
    worst_gate = max(fails, key=lambda g: (fails[g], -GATE_NAMES.index(g))) if n else None
    exp = rows["exp_bps"].to_numpy(float) if n else np.array([])
    passed = np.array([all(bool(rows.loc[i, f"gate_{g}"]) for g in GATE_NAMES) for i in range(n)], dtype=bool)
    finite = np.isfinite(exp)
    pool = passed & finite
    deployable = bool(pool.any())
    if not deployable:
        pool = finite
    out = {"pick": None, "deployable": False, "label": "NO RESULT", "best": None, "se": float("nan"), "candidates": [],
           "fails": fails, "worst_gate": worst_gate, "n_pass": int(passed.sum())}
    if not pool.any():
        return out
    idx = np.where(pool)[0]
    best = int(idx[np.argmax(exp[idx])])
    se = float(rows.loc[best, "se_bps"])
    se = se if np.isfinite(se) else 0.0
    cand = [int(i) for i in idx if exp[i] >= exp[best] - n_se * se - 1e-12]
    gross = rows["mean_gross"].to_numpy(float)
    pf = rows["profit_factor"].to_numpy(float)
    p90 = rows["p90_hold"].to_numpy(float)
    tools = rows["tools"].to_numpy(float) if "tools" in rows.columns else np.zeros(n)

    def key(i):
        g = gross[i] if np.isfinite(gross[i]) else -np.inf
        f = pf[i] if np.isfinite(pf[i]) else (np.inf if pf[i] == np.inf else -np.inf)
        h = p90[i] if np.isfinite(p90[i]) else np.inf
        # D60: the exit alternation 'uses the same rule, preferring fewer tools ON TIES': capacity, profit factor and p90 hold decide
        # first; the tool count only breaks a tie on all three (it is NOT placed ahead of capacity)
        return ((-g, -f, h, tools[i], i) if prefer_fewer_tools else (-g, -f, h, i))

    pick = sorted(cand, key=key)[0]
    out.update(pick=int(pick), deployable=deployable, best=best, se=se, candidates=cand,
               label="DEPLOYABLE" if deployable else f"NOT DEPLOYABLE (gate failing most often: {worst_gate}, {fails[worst_gate]} of {n} configs)")
    return out


# ------------------------------------------------------------------------------------------------
# Test years
# ------------------------------------------------------------------------------------------------
def eligible_test_years(dates, valid=None, min_test_days: int = 200, min_train_days: int = 600) -> list:
    """Years usable as out-of-sample test years: at least min_test_days valid sessions in the year AND at least min_train_days valid
    sessions in earlier years.  `valid` = False marks the days an engine mask removes; default all valid.  With the dev period
    2018-05..2024-12 and min_train_days 600 the test years are 2021..2024 (D59)."""
    dates = pd.DatetimeIndex(dates)
    valid = np.ones(len(dates), dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    years = np.asarray(dates.year)
    out = []
    for Y in sorted(set(years.tolist())):
        n_test = int(((years == Y) & valid).sum())
        n_train = int(((years < Y) & valid).sum())
        if n_test >= min_test_days and n_train >= min_train_days:
            out.append(int(Y))
    return out


# ------------------------------------------------------------------------------------------------
# Refinement grid and the stopping rule
# ------------------------------------------------------------------------------------------------
def _clean(vals, nd=8):
    return sorted({round(float(v), nd) for v in vals})


def refine_numeric(pick: float, tried, extend_edges: bool, lower_bound: float = 0.0) -> list:
    """The pick plus the midpoints to its neighbours among the values tried so far ('halve the step on each side').
    At the edge of the tried range: with extend_edges, one extra point a full step beyond the edge (the optimum may
    lie outside the grid); otherwise nothing beyond."""
    t = _clean(list(tried) + [pick])
    i = t.index(round(float(pick), 8))
    out = [t[i]]
    if i > 0:
        out.append((t[i] + t[i - 1]) / 2.0)
    elif extend_edges and len(t) > 1:
        lo = t[i] - (t[i + 1] - t[i])
        out.append(lo if lo > lower_bound else t[i] / 2.0)
    if i < len(t) - 1:
        out.append((t[i] + t[i + 1]) / 2.0)
    elif extend_edges and len(t) > 1:
        out.append(t[i] + (t[i] - t[i - 1]))
    return _clean(out)


def refine_W(pick: str) -> list:
    """The pick and its neighbours in the order 5, 20, 60, mix."""
    i = W_ORDER.index(str(pick))
    return [W_ORDER[k] for k in range(max(0, i - 1), min(len(W_ORDER), i + 2))]


def refine_axes(pick: dict, tried: dict) -> dict:
    """Axes of the next round, around `pick` = dict(b, W, tier, part_cap).  tried = dict(b=[...], tier=[...], part_cap=[...])
    of every value run so far.  b: halve the step on each side (extending past an edge); W: the pick and its neighbours;
    tier and part_cap: the pick and the midpoints to its neighbours (no extension)."""
    return {"b": refine_numeric(pick["b"], tried["b"], True),
            "W": refine_W(pick["W"]),
            "tier": refine_numeric(pick["tier"], tried["tier"], False),
            "part_cap": refine_numeric(pick["part_cap"], tried["part_cap"], False)}


def converged(history: list, max_rounds: int = 4) -> tuple:
    """history: one dict per finished round with 'pick' (any comparable).  Stop when the deployment pick of this round equals the pick
    of the round before (it repeated in two consecutive rounds), or after max_rounds.  Returns (stop, reason)."""
    r = len(history)
    if r == 0:
        return False, "no round yet"
    if r >= 2 and history[-1]["pick"] == history[-2]["pick"]:
        return True, f"pick unchanged in rounds {r - 1} and {r}"
    if r >= max_rounds:
        return True, f"reached the maximum of {max_rounds} rounds"
    return False, "pick changed"
