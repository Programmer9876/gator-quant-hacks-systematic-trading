"""
scorecard.py -- the D60 MFT scorecard: is a trading setting a real strategy, or a thin edge eaten by costs?

PLAIN ENGLISH
-------------
Sharpe ratio hides three things: an edge that costs eat, positions that never exit, and a few huge losers.  The scorecard
looks at the round trips ("lots") one by one and reports seven things (docs/DECISIONS.md D60):

  1 expectancy after costs         dollars per round trip, and basis points (bps) of the notional entered.  Two bps
                                   numbers are given: SUM of pnl / SUM of notional (the one used for ranking, "traded-
                                   notional bps") and the MEAN of the per-lot bps (every lot counts equally).
  2 profit factor                  money made on winning lots / money lost on losing lots (after costs).
  3 win rate, payoff, break-even   win rate; payoff = average win / average loss; break-even win rate = 1/(1+payoff)
                                   (the win rate you need just to break even at that payoff).
  4 hold time                      median and 90th percentile (p90) in sessions, and p90 over the intended horizon.
  5 drawdown                       max drawdown depth in dollars; its duration (peak to recovery, or to the end of the
                                   sample if never recovered - flagged); and the longest time under water.
  6 cost share of the gross edge   trade costs / P&L before costs.  If P&L before costs <= 0 there is no gross edge
                                   (NaN + flag 'no_gross_edge'; the gate fails).
  7 skew and tail                  skewness of lot P&L; worst lot / average win.

GATES (a setting is "deployable" only if it passes all four; judge them on the selection years only):
    expectancy > 0 | profit factor >= 1.2 | cost share <= 50% (and a gross edge exists) | p90 hold <= 3 x intended horizon
FLAGS (reported, not gated): drawdown longer than 365 days, skew < -1.

COMPARISON RULE (D60, amended by the owner 03:58; Sharpe is NOT the selection criterion - it is used at the END):
    (i) keep the settings that pass every gate; (ii) rank by after-cost expectancy in bps of traded notional
    (sum lot pnl / sum entry notional x 1e4) with the standard error of that ratio (expectancy_bps_se_nw); (iii) among settings
    within one SE of the best, take the one with the largest mean gross exposure (capacity); ties: higher profit factor,
    then shorter p90 hold.  If none passes, the same rule picks among all and the pick is labelled NOT DEPLOYABLE with
    the gate that fails most often.  -> pick_setting().  Sharpe and drawdown (depth + duration) are computed for every
    setting (cards carry them) and judged at the end next to the scorecard.

    AMENDED December 2026: which standard error (ii) and (iii) use. Until then it was expectancy_bps_se = std(daily bps) /
    sqrt(days). That is the error of the plain mean of the daily bps, where a quiet day counts as much as a busy one, and it
    treats neighbouring exit days as independent although round trips last for weeks. For the v2 book it was 1.6 to 2.5 times
    too small (measured on simulated prices). The old error stays on the card, and pick_setting() names the setting it
    would have picked (pick_old_se).

INPUTS
    lots   dict or DataFrame with columns
              pnl       P&L of the closed lot, NET of its trade costs (USD); without dividends and short borrow, which are
                        only in `daily` (for the v2 book about 1 bp at most)
              notional  entry notional of the lot (USD, positive)
              hold      holding time in MINUTES OF TRADING TIME (390 per session)
              gross_pnl (optional) pnl before costs
              exit_date (needed for the day-clustered SE and for the `years` filter; entry_date optional)
    daily  DataFrame with  date, pnl (net), pnl_before_costs, cost (trade costs, positive = money paid);
           optional  gross  (gross exposure, USD) for the capacity tie-break.
    intended_horizon_sessions  the planned holding period of the strategy, in sessions.

CONVENTIONS (stated so nobody has to guess)
    * skew is the population (biased) Fisher-Pearson coefficient m3 / m2^1.5, as scipy.stats.skew(bias=True).
    * avg_loss is reported as a positive magnitude.
    * profit_factor is +inf when there are wins and no losses (it then passes the gate), NaN when there are no lots.
    * drawdown is on the cumulative daily net P&L starting from 0 on the day before the first date; durations are in
      calendar days between the date of the last peak and the first date the curve is back at or above that peak.
    * sharpe is the annualised (x sqrt(252)) Sharpe of the daily net P&L, sample std (same formula as backtest.sharpe).
    * years filters lots by the calendar year of exit_date and daily rows by date.
    * start / end (inclusive dates) keep only lots ENTERED on or after start and EXITED on or before end (lots['entry_date'] and
      ['exit_date'] needed) and daily rows dated inside [start, end].  Use these, not `years`, to score a window such as the
      2025-26 holdout: `years` keeps a lot that was entered in December 2024 and exits in January 2025.  The daily rows must
      then already exclude the dropped lots' P&L (the filter cannot attribute daily rows to lots).
"""
import src  # noqa: F401  (memory guard - first import in every process)

import math
from collections import deque

import numpy as np
import pandas as pd

SESSION_MIN = 390.0
EPS = 1e-12

GATE_NAMES = ("g_expectancy", "g_profit_factor", "g_cost_share", "g_hold")
PF_MIN = 1.2
COST_SHARE_MAX = 0.5
HOLD_MULT_MAX = 3.0
DD_DURATION_FLAG_DAYS = 365
NW_LAGS = 20                   # sessions: about the longest planned hold, so exit days this close can share the same price moves
SKEW_FLAG = -1.0


# ------------------------------------------------------------------------------------------------ inputs
def _lots_frame(lots) -> pd.DataFrame:
    if lots is None:
        return pd.DataFrame({"pnl": [], "notional": [], "hold": []})
    df = pd.DataFrame(lots).copy()
    for c in ("pnl", "notional", "hold"):
        if c not in df.columns:
            raise ValueError(f"lots needs a '{c}' column")
    if "exit_date" in df.columns:
        df["exit_date"] = pd.to_datetime(df["exit_date"])
    return df.reset_index(drop=True)


def _daily_frame(daily) -> pd.DataFrame:
    if daily is None:
        return pd.DataFrame({"date": pd.to_datetime([]), "pnl": [], "pnl_before_costs": [], "cost": []})
    df = pd.DataFrame(daily).copy()
    if "date" not in df.columns:
        df = df.reset_index().rename(columns={df.index.name or "index": "date"})
    df["date"] = pd.to_datetime(df["date"])
    if "cost" not in df.columns:
        df["cost"] = 0.0
    if "pnl_before_costs" not in df.columns:
        df["pnl_before_costs"] = df["pnl"] + df["cost"]
    agg = {c: "sum" for c in df.columns if c != "date"}
    return df.groupby("date", as_index=False).agg(agg).sort_values("date").reset_index(drop=True)


# ------------------------------------------------------------------------------------------------ pieces
def sharpe_daily(x, periods=252) -> float:
    """Annualised Sharpe of a daily P&L series (sample std); NaN without variation. Same formula as backtest.sharpe."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float("nan")
    sd = x.std(ddof=1)
    return float(x.mean() / sd * math.sqrt(periods)) if sd > 1e-12 else float("nan")


def drawdown_stats(dates, pnl) -> dict:
    """Depth and duration of drawdowns of the cumulative daily P&L (starts at 0 the day before the first date).
    Returns max_dd_usd (<= 0), max_dd_duration_days (peak -> recovery of the deepest drawdown, or -> last date if it never
    recovered), max_dd_unrecovered, longest_underwater_days (longest peak -> recovery over all drawdowns, an open one
    counted to the last date) and underwater_unrecovered (the longest one is still open at the end)."""
    out = {"max_dd_usd": 0.0, "max_dd_duration_days": 0.0, "max_dd_unrecovered": False,
           "longest_underwater_days": 0.0, "underwater_unrecovered": False}
    dates = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    pnl = np.asarray(pnl, dtype=float)
    if len(pnl) == 0:
        return out
    t = pd.DatetimeIndex([dates.iloc[0] - pd.Timedelta(days=1)]).append(pd.DatetimeIndex(dates))
    cum = np.concatenate([[0.0], np.cumsum(pnl)])
    peak_val = -np.inf
    peak_i = 0
    # per-drawdown bookkeeping: episode opens when cum < running peak, closes when cum >= that peak again
    ep_start = None          # index of the peak the open episode hangs from
    ep_depth = 0.0
    episodes = []            # (peak_i, end_i, depth, recovered)
    for i, v in enumerate(cum):
        if v >= peak_val - EPS:
            if ep_start is not None:           # back at (or above) the peak: the episode ends here
                episodes.append((ep_start, i, ep_depth, True))
                ep_start, ep_depth = None, 0.0
            peak_val, peak_i = max(peak_val, v), i       # the latest date at the running maximum
        else:
            if ep_start is None:
                ep_start, ep_depth = peak_i, 0.0
            ep_depth = min(ep_depth, v - peak_val)
    if ep_start is not None:
        episodes.append((ep_start, len(cum) - 1, ep_depth, False))
    if not episodes:
        return out
    days = lambda a, b: float((t[b] - t[a]).days)
    deepest = min(episodes, key=lambda e: e[2])
    longest = max(episodes, key=lambda e: days(e[0], e[1]))
    out.update(max_dd_usd=float(deepest[2]), max_dd_duration_days=days(deepest[0], deepest[1]),
               max_dd_unrecovered=not deepest[3], longest_underwater_days=days(longest[0], longest[1]),
               underwater_unrecovered=not longest[3])
    return out


def _skew(x) -> float:
    x = np.asarray(x, dtype=float)
    if len(x) < 3:
        return float("nan")
    d = x - x.mean()
    m2 = float((d ** 2).mean())
    if m2 <= EPS ** 2:
        return float("nan")
    return float((d ** 3).mean() / m2 ** 1.5)


def _clustered_bps(df: pd.DataFrame, sessions=()) -> dict:
    """Standard errors of the expectancy r = sum(pnl) / sum(notional), lots grouped by exit day d (G days with exits):
    se_nw     the one the comparison rule uses. u_d = p_d - r n_d for every session (0 without exits); the variance of sum(u) is
              the Newey-West (Bartlett) sum sum(u_d^2) + 2 sum_l (1 - l / (NW_LAGS + 1)) sum(u_d u_(d-l)), l = 1 .. NW_LAGS
              sessions. Never below se_ratio: with few exit days the sum over the lags can come out near zero by chance.
    se_ratio  the same with exit days taken as independent: sqrt(G/(G-1)) x sqrt(sum(u_d^2)) / sum(n)
    se        std(daily bps, ddof 1) / sqrt(G), used by the rule until December 2026: the error of the mean of the daily bps.
    sessions = all trading days of the book (the exit days are added), so that a lag is a number of sessions."""
    nan = {"expectancy_bps_se_nw": float("nan"), "expectancy_bps_se": float("nan"), "expectancy_bps_se_ratio": float("nan"), "n_exit_days": 0}
    if "exit_date" not in df.columns or len(df) == 0 or df["exit_date"].isna().all():
        return nan
    g = df.assign(day=df["exit_date"].dt.normalize()).groupby("day")[["pnl", "notional"]].sum()
    g = g[g["notional"] > 0]
    p, n = g["pnl"].to_numpy(), g["notional"].to_numpy()
    G = len(p)
    out = {**nan, "n_exit_days": int(G)}
    if G >= 2:
        daily_bps = p / n * 1e4
        out["expectancy_bps_se"] = float(daily_bps.std(ddof=1) / math.sqrt(G))
        r = p.sum() / n.sum()
        out["expectancy_bps_se_ratio"] = float(math.sqrt(G / (G - 1.0)) * math.sqrt(((p - r * n) ** 2).sum()) / n.sum() * 1e4)
        cal = g.index.union(pd.DatetimeIndex(sessions).normalize().unique())
        u = np.zeros(len(cal))
        u[cal.get_indexer(g.index)] = p - r * n
        v0 = float((u * u).sum())
        v = v0 + 2.0 * sum((1.0 - k / (NW_LAGS + 1.0)) * float((u[k:] * u[:-k]).sum()) for k in range(1, NW_LAGS + 1))
        out["expectancy_bps_se_nw"] = float(math.sqrt(G / (G - 1.0)) * math.sqrt(max(v, v0)) / n.sum() * 1e4)
    return out


# ------------------------------------------------------------------------------------------------ the card
def compute_scorecard(lots, daily, intended_horizon_sessions, years=None, start=None, end=None) -> dict:
    """The seven D60 metrics (+ Sharpe, capacity and bookkeeping) of one setting. See the module docstring."""
    L, D = _lots_frame(lots), _daily_frame(daily)
    if start is not None or end is not None:
        if len(L):
            if "entry_date" not in L.columns or "exit_date" not in L.columns:
                raise ValueError("start/end filter needs lots['entry_date'] and lots['exit_date']")
            L["entry_date"] = pd.to_datetime(L["entry_date"])
            keep = np.ones(len(L), dtype=bool)
            if start is not None:
                keep &= (L["entry_date"] >= pd.Timestamp(start)).to_numpy()
            if end is not None:
                keep &= (L["exit_date"] <= pd.Timestamp(end)).to_numpy()
            L = L[keep].reset_index(drop=True)
        if start is not None:
            D = D[D["date"] >= pd.Timestamp(start)]
        if end is not None:
            D = D[D["date"] <= pd.Timestamp(end)]
        D = D.reset_index(drop=True)
    if years is not None:
        years = [int(y) for y in (years if hasattr(years, "__iter__") else [years])]
        if len(L):
            if "exit_date" not in L.columns:
                raise ValueError("years filter needs lots['exit_date']")
            L = L[L["exit_date"].dt.year.isin(years)].reset_index(drop=True)
        D = D[D["date"].dt.year.isin(years)].reset_index(drop=True)
    card = {"intended_horizon_sessions": float(intended_horizon_sessions), "years": None if years is None else list(years)}
    card["start"] = None if start is None else str(pd.Timestamp(start).date())
    card["end"] = None if end is None else str(pd.Timestamp(end).date())
    pnl = L["pnl"].to_numpy(dtype=float)
    notional = L["notional"].to_numpy(dtype=float)
    hold_sess = L["hold"].to_numpy(dtype=float) / SESSION_MIN
    n = len(L)
    card["n_trades"] = int(n)
    nan = float("nan")
    # (1) expectancy
    card["total_pnl_usd"] = float(pnl.sum()) if n else 0.0
    card["total_notional_usd"] = float(notional.sum()) if n else 0.0
    card["expectancy_usd"] = float(pnl.mean()) if n else nan
    card["expectancy_bps"] = float(pnl.sum() / notional.sum() * 1e4) if n and notional.sum() > 0 else nan
    with np.errstate(divide="ignore", invalid="ignore"):
        lot_bps = pnl / notional * 1e4
    card["expectancy_bps_mean_of_lots"] = float(np.nanmean(lot_bps)) if n else nan
    card.update(_clustered_bps(L, D["date"]))
    # (2) profit factor
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    gw, gl = float(wins.sum()), float(-losses.sum())
    if n == 0:
        pf = nan
    elif gl > 0:
        pf = gw / gl
    else:
        pf = math.inf if gw > 0 else nan
    card["profit_factor"] = float(pf)
    # (3) win rate, payoff, break-even
    card["win_rate"] = float(len(wins) / n) if n else nan
    card["avg_win"] = float(wins.mean()) if len(wins) else nan
    card["avg_loss"] = float(-losses.mean()) if len(losses) else nan          # positive magnitude
    if len(wins) and len(losses):
        payoff = card["avg_win"] / card["avg_loss"]
    elif len(wins):
        payoff = math.inf
    elif len(losses):
        payoff = 0.0
    else:
        payoff = nan
    card["payoff_ratio"] = float(payoff)
    card["breakeven_win_rate"] = float(1.0 / (1.0 + payoff)) if np.isfinite(payoff) else (0.0 if payoff == math.inf else nan)
    # (4) hold time
    card["hold_median_sessions"] = float(np.median(hold_sess)) if n else nan
    card["hold_p90_sessions"] = float(np.percentile(hold_sess, 90)) if n else nan
    card["hold_p90_over_intended"] = float(card["hold_p90_sessions"] / intended_horizon_sessions) if n and intended_horizon_sessions > 0 else nan
    # (5) drawdown
    card.update(drawdown_stats(D["date"], D["pnl"].to_numpy(dtype=float)))
    card["sharpe_net"] = sharpe_daily(D["pnl"].to_numpy(dtype=float))
    card["sharpe_before_costs"] = sharpe_daily(D["pnl_before_costs"].to_numpy(dtype=float))
    card["n_days"] = int(len(D))
    card["daily_net_pnl_usd"] = float(D["pnl"].sum()) if len(D) else 0.0
    card["mean_gross_exposure_usd"] = float(D["gross"].mean()) if "gross" in D.columns and len(D) else nan
    # (6) cost share of the gross edge
    pre = float(D["pnl_before_costs"].sum()) if len(D) else 0.0
    cost = abs(float(D["cost"].sum())) if len(D) else 0.0
    card["pnl_before_costs_usd"] = pre
    card["trade_costs_usd"] = cost
    card["no_gross_edge"] = bool(pre <= 0)
    card["cost_share_of_gross_edge"] = float(cost / pre) if pre > 0 else nan
    # (7) skew and tail
    card["skew_lot_pnl"] = _skew(pnl)
    card["worst_lot_usd"] = float(pnl.min()) if n else nan
    card["worst_lot_over_avg_win"] = float(abs(pnl.min()) / card["avg_win"]) if n and np.isfinite(card["avg_win"]) and card["avg_win"] > 0 else nan
    card.update(gates(card))
    return card


def gates(card: dict) -> dict:
    """The four gates, the two flags and the verdict. NaN fails a gate. Boundaries are inclusive (>= 1.2, <= 50%, <= 3x)."""
    def ok(cond):
        return bool(cond)

    ex = card.get("expectancy_bps", float("nan"))
    ex_usd = card.get("expectancy_usd", float("nan"))
    pf = card.get("profit_factor", float("nan"))
    cs = card.get("cost_share_of_gross_edge", float("nan"))
    ph = card.get("hold_p90_over_intended", float("nan"))
    sk = card.get("skew_lot_pnl", float("nan"))
    g = {
        "g_expectancy": ok(np.isfinite(ex_usd) and ex_usd > 0 and (not np.isfinite(ex) or ex > 0)),
        "g_profit_factor": ok(pf >= PF_MIN - EPS),                       # +inf passes, NaN fails
        "g_cost_share": ok(np.isfinite(cs) and not card.get("no_gross_edge", False) and cs <= COST_SHARE_MAX + EPS),
        "g_hold": ok(np.isfinite(ph) and ph <= HOLD_MULT_MAX + EPS),
        "flag_dd_duration": ok(max(card.get("max_dd_duration_days", 0.0), card.get("longest_underwater_days", 0.0)) > DD_DURATION_FLAG_DAYS),
        "flag_skew": ok(np.isfinite(sk) and sk < SKEW_FLAG),
    }
    g["deployable"] = all(g[k] for k in GATE_NAMES)
    g["failed_gates"] = ",".join(k for k in GATE_NAMES if not g[k])
    return g


# ------------------------------------------------------------------------------------------------ comparison rule
def pick_setting(cards, label_col="label"):
    """D60 comparison rule over a list/DataFrame of scorecards (one row per setting, with `label_col` and the card keys).
    Returns dict: pick (row as dict), deployable (bool), n_pass, candidates (DataFrame ranked), best_bps, best_se,
    within_one_se (labels), most_failed_gate (gate failing most often over ALL settings), note, and pick_old_se = the label of
    the pick with the standard error used until December 2026."""
    df = pd.DataFrame(cards).reset_index(drop=True)
    if df.empty:
        raise ValueError("no settings to compare")
    fail_counts = {k: int((~df[k].astype(bool)).sum()) for k in GATE_NAMES}
    most_failed = max(fail_counts, key=lambda k: fail_counts[k]) if any(fail_counts.values()) else None
    passing = df[df["deployable"].astype(bool)]
    pool = passing if len(passing) else df
    pool = pool[np.isfinite(pool["expectancy_bps"])]
    if pool.empty:
        raise ValueError("no setting has a finite expectancy_bps")
    best = pool.sort_values(["expectancy_bps", "profit_factor"], ascending=False).iloc[0]

    def within(se):
        near = pool[pool["expectancy_bps"] >= best["expectancy_bps"] - se - EPS].copy()
        near["_cap"] = near["mean_gross_exposure_usd"].fillna(-np.inf)
        near["_pf"] = near["profit_factor"].fillna(-np.inf)
        return near.sort_values(["_cap", "_pf", "hold_p90_sessions"], ascending=[False, False, True])

    se, se_old = (float(best[k]) if np.isfinite(best[k]) else 0.0 for k in ("expectancy_bps_se_nw", "expectancy_bps_se"))
    near, near_old = within(se), within(se_old)
    pick = near.iloc[0]
    return {"pick": pick.drop(["_cap", "_pf"]).to_dict(), "deployable": bool(len(passing) > 0), "n_pass": int(len(passing)),
            "best_bps": float(best["expectancy_bps"]), "best_se": se,
            "within_one_se": near[label_col].tolist() if label_col in near.columns else near.index.tolist(),
            "pick_old_se": near_old[label_col].iloc[0] if label_col in near.columns else near_old.index[0],
            "candidates": near.drop(columns=["_cap", "_pf"]), "gate_fail_counts": fail_counts, "most_failed_gate": most_failed,
            "note": "deployable: passes all four gates" if len(passing) else
                    f"NOT DEPLOYABLE: no setting passes all gates; gate failing most often = {most_failed} ({fail_counts.get(most_failed)} of {len(df)})"}


# ------------------------------------------------------------------------------------------------ v2 engine glue
def fifo_lots_with_dates(fills):
    """Same FIFO matching as backtest.lot_stats (copied so it can also record the EXIT minute; test_mft_scorecard asserts the
    two agree lot for lot).  fills: tuples (minute_index, stock_index, signed_shares, price, cost, tag).
    Returns dict of arrays pnl, notional, hold (minutes), exit_minute, entry_minute."""
    lots = {}
    pnl, notional, hold, exit_min, entry_min = [], [], [], [], []
    for fi, j, nsh, px, cost, _k in sorted(fills, key=lambda f: (f[0], f[1])):
        cps = cost / abs(nsh)
        q = lots.setdefault(j, deque())
        rem = nsh
        while rem != 0 and q and q[0][0] * rem < 0:
            lot = q[0]
            m = min(abs(rem), abs(lot[0]))
            sign = 1.0 if lot[0] > 0 else -1.0
            pnl.append(sign * m * (px - lot[1]) - m * lot[3] - m * cps)
            notional.append(m * lot[1])
            hold.append(fi - lot[2])
            exit_min.append(fi)
            entry_min.append(lot[2])
            lot[0] -= sign * m
            rem += sign * m
            if abs(lot[0]) < 1e-9:
                q.popleft()
        if abs(rem) > 1e-9:
            q.append([rem, px, fi, cps])
    return {"pnl": np.array(pnl), "notional": np.array(notional), "hold": np.array(hold, dtype=float),
            "exit_minute": np.array(exit_min, dtype=np.int64), "entry_minute": np.array(entry_min, dtype=np.int64)}


def lots_from_fills(fills, mkt) -> pd.DataFrame:
    """Lots of a v2 backtest run (res['fills']) with entry/exit dates, for compute_scorecard.  mkt is the backtest Market
    (needs sess_offs = first minute index of each session and sess_dates).  Only lots that CLOSED inside the run exist
    (open inventory at the end of the sample is not a round trip yet)."""
    ls = fifo_lots_with_dates(fills)
    offs = np.asarray(mkt.sess_offs)
    dates = pd.DatetimeIndex(mkt.sess_dates)
    xi = np.searchsorted(offs, ls["exit_minute"], side="right") - 1
    ei = np.searchsorted(offs, ls["entry_minute"], side="right") - 1
    return pd.DataFrame({"pnl": ls["pnl"], "notional": ls["notional"], "hold": ls["hold"],
                         "exit_date": dates[xi] if len(xi) else pd.DatetimeIndex([]),
                         "entry_date": dates[ei] if len(ei) else pd.DatetimeIndex([])})


def card_from_run(res, acct, mkt, intended_horizon_sessions, years=None) -> dict:
    """Scorecard of one backtest run: res = backtest.run(...), acct = backtest.account(...), mkt = its Market."""
    lots = lots_from_fills(res["fills"], mkt)
    return compute_scorecard(lots, acct["daily"], intended_horizon_sessions, years=years)
