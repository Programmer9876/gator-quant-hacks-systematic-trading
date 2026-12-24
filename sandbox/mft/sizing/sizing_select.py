"""
sizing_select.py -- cached configs -> D60 scorecards -> the D60 comparison rule -> the walk-forward.   (no engine runs here)

* scorecard_for        the D60 scorecard of a set of lots + daily P&L = src/mft/scorecard.py compute_scorecard(lots, daily,
                       intended_horizon_sessions, years=None) (gates(card) is merged into the card by that module: g_expectancy,
                       g_profit_factor, g_cost_share, g_hold, deployable, flag_dd_duration, flag_skew).  The slicing by YEARS is
                       done here (daily by calendar year of the day, lots by calendar year of their EXIT day, the same convention
                       as the module's `years`) so the module is called with years=None.
* Pool                 the cached daily P&L + closed lots of a list of configs, aligned; rows(years) = one selection row per config.
* walk_forward_d60     expanding window: test year Y is picked on days/lots of years < Y ONLY, then year Y is the out-of-sample slice.
"""
import src  # noqa: F401  (memory guard)

import numpy as np
import pandas as pd

import sizing_core as sc
import sizing_rules as sr
from src.mft import scorecard as card_mod

SESSION_MIN = 390.0
# the selection-row gate column (my names) -> the scorecard module's key
GATE_KEY = {"expectancy": "g_expectancy", "profit_factor": "g_profit_factor", "cost_share": "g_cost_share", "p90_hold": "g_hold"}


def scorecard_for(lots: pd.DataFrame, daily: pd.DataFrame, horizon: float) -> dict:
    """The D60 card of `lots` (columns pnl, notional, hold in MINUTES of trading time, exit_date) and `daily` (date, pnl, pnl_before_costs,
    cost, gross) for the intended horizon `horizon` (sessions)."""
    return card_mod.compute_scorecard(lots, daily, horizon, years=None)


class Pool:
    """Daily P&L and closed lots of a list of configs (same period), in memory."""

    def __init__(self, cfgs, dailies, lots, scalars=None, horizons=None):
        self.cfgs = list(cfgs)
        self.daily = list(dailies)
        self.lots = list(lots)
        self.scalars = list(scalars) if scalars is not None else [{} for _ in self.cfgs]
        self.horizon = list(horizons) if horizons is not None else [20.0] * len(self.cfgs)
        self.hashes = [sc.config_hash(c) for c in self.cfgs]
        self.dates = pd.DatetimeIndex(self.daily[0]["date"]) if self.cfgs else pd.DatetimeIndex([])
        self.years = np.asarray(self.dates.year)
        self._row_cache = {}

    @classmethod
    def from_cache(cls, cfgs, cache_dir, horizons=None):
        ok, daily, lots, scal, hz = [], [], [], [], []
        base = None
        h = horizons or sc.planned_horizons()
        for c in cfgs:
            if not sc.is_cached(c, cache_dir):
                continue
            d, s_ = sc.read_cache(c, cache_dir)
            if base is None:
                base = len(d)
            elif len(d) != base:
                continue
            ok.append(c)
            daily.append(d)
            lots.append(sc.read_lots(c, cache_dir)[["pnl", "gross_pnl", "notional", "hold", "entry_date", "exit_date"]])
            scal.append(s_)
            hz.append(sc.intended_horizon(c, h))
        return cls(ok, daily, lots, scal, hz)

    def __len__(self):
        return len(self.cfgs)

    def slice(self, i, years):
        """(lots, daily) of config i restricted to calendar `years` (daily by the day's year, lots by the EXIT day's year)."""
        ys = list(years)
        d, l_ = self.daily[i], self.lots[i]
        dm = np.isin(self.years, ys)
        lm = np.isin(l_["exit_date"].dt.year.to_numpy(), ys) if len(l_) else np.zeros(0, dtype=bool)
        return l_[lm], d[dm]

    def card(self, i, years) -> dict:
        return self.row(i, years)["_card"]

    def row(self, i, years) -> dict:
        """Everything the selection and the tables need for config i on `years`; '_card' = the full scorecard dict."""
        key = (i, tuple(sorted(years)))
        if key in self._row_cache:
            return self._row_cache[key]
        lots, daily = self.slice(i, years)
        card = scorecard_for(lots, daily, self.horizon[i])
        c = self.cfgs[i]
        row = {"exp_bps": card["expectancy_bps"], "se_bps": card["expectancy_bps_se_nw"], "se_bps_old": card["expectancy_bps_se"], "n_lots": card["n_trades"],
               "n_exit_days": card["n_exit_days"], "mean_gross": card["mean_gross_exposure_usd"], "profit_factor": card["profit_factor"],
               "p90_hold": card["hold_p90_sessions"], "median_hold": card["hold_median_sessions"], "intended_horizon": self.horizon[i],
               "net_pnl": card["daily_net_pnl_usd"], "sharpe": card["sharpe_net"], "max_dd_usd": card["max_dd_usd"],
               "max_dd_days": card["max_dd_duration_days"], "longest_underwater_days": card["longest_underwater_days"],
               "cost_share": card["cost_share_of_gross_edge"], "skew": card["skew_lot_pnl"],
               "tools": int(c["e1"]) + int(c["e2"]) + int(c["e3"]) + int(abs(c["k_stop"] - 2.0) > 1e-9),   # non-default exit settings (parsimony)
               **{f"gate_{k}": bool(card[v]) for k, v in GATE_KEY.items()}, "deployable": bool(card["deployable"]),
               "flag_dd_duration": bool(card["flag_dd_duration"]), "flag_skew": bool(card["flag_skew"]), "_card": card}
        self._row_cache[key] = row
        return row

    def rows(self, years, idx=None) -> pd.DataFrame:
        """One selection row per config (pool_index = position in the pool) for the calendar years `years`."""
        idx = range(len(self)) if idx is None else list(idx)
        recs = []
        for i in idx:
            r = dict(self.row(i, years))
            r.pop("_card")
            r["pool_index"] = i
            recs.append(r)
        return pd.DataFrame(recs)


# ------------------------------------------------------------------------------------------------
def select(pool: Pool, years, idx=None, prefer_fewer_tools=False, n_se=1.0) -> dict:
    """The D60 comparison rule on `years` for the configs `idx` of the pool.  Returns select_d60's dict plus rows, pool_pick
    (index into the pool) and pool_pick_old_se (the pick with the standard error used until December 2026)."""
    rows = pool.rows(years, idx)
    if len(rows) == 0:
        return {"pick": None, "pool_pick": None, "pool_pick_old_se": None, "rows": rows, "deployable": False, "label": "NO RESULT", "fails": {}, "worst_gate": None,
                "candidates": [], "n_pass": 0}
    out = sr.select_d60(rows, n_se=n_se, prefer_fewer_tools=prefer_fewer_tools)
    old = sr.select_d60(rows.assign(se_bps=rows["se_bps_old"]), n_se=n_se, prefer_fewer_tools=prefer_fewer_tools)
    out["rows"] = rows
    out["pool_pick"], out["pool_pick_old_se"] = (int(rows.loc[o["pick"], "pool_index"]) if o["pick"] is not None else None for o in (out, old))
    return out


def walk_forward_d60(pool: Pool, test_years, idx=None, n_se=1.0, prefer_fewer_tools=False) -> dict:
    """Expanding-window walk-forward under the D60 rule.  For each test year Y: select on the years < Y that exist in the pool (days
    and lots EXITING in those years), then take year Y's days and lots of the pick as the out-of-sample slice.  Returns
    dict(folds DataFrame, oos_daily, oos_lots, card = scorecard of the concatenated OOS slice, sharpe, net_pnl, mean_gross, exp_bps, se_bps,
    max_dd_usd, max_dd_days, longest_underwater_days)."""
    all_years = sorted(set(pool.years.tolist()))
    folds, dparts, lparts, horizons = [], [], [], []
    for Y in test_years:
        train = [y for y in all_years if y < Y]
        sel = select(pool, train, idx, prefer_fewer_tools, n_se)
        i = sel["pool_pick"]
        if i is None:
            folds.append({"test_year": int(Y), "pick_hash": None, "pick_label": "(no pick)"})
            continue
        lots, daily = pool.slice(i, [Y])
        r = sel["rows"].loc[sel["pick"]]
        tc = scorecard_for(lots, daily, pool.horizon[i])
        folds.append({"test_year": int(Y), "pick_hash": pool.hashes[i], "pick_label": sc.label(pool.cfgs[i]), "label": sel["label"],
                      "train_years": f"{train[0]}-{train[-1]}", "n_pass_gates": sel["n_pass"], "n_candidates": len(sel["candidates"]),
                      "train_exp_bps": float(r["exp_bps"]), "train_se_bps": float(r["se_bps"]), "train_mean_gross": float(r["mean_gross"]),
                      "train_profit_factor": float(r["profit_factor"]), "train_p90_hold": float(r["p90_hold"]),
                      "test_exp_bps": tc["expectancy_bps"], "test_se_bps": tc["expectancy_bps_se_nw"], "test_lots": tc["n_trades"],
                      "test_net_pnl": tc["daily_net_pnl_usd"], "test_sharpe": tc["sharpe_net"], "test_mean_gross": tc["mean_gross_exposure_usd"],
                      "test_profit_factor": tc["profit_factor"], "test_deployable": bool(tc["deployable"])})
        dparts.append(daily)
        lparts.append(lots)
        horizons.append(pool.horizon[i])
    out = {"folds": pd.DataFrame(folds)}
    if not dparts:
        nan = float("nan")
        out.update(oos_daily=pd.DataFrame(), oos_lots=sc.empty_lots(), card=None, sharpe=nan, net_pnl=nan, mean_gross=nan, exp_bps=nan, se_bps=nan,
                   max_dd_usd=nan, max_dd_days=nan, longest_underwater_days=nan)
        return out
    daily = pd.concat(dparts, ignore_index=True)
    lots = pd.concat(lparts, ignore_index=True)
    card = scorecard_for(lots, daily, max(horizons))
    out.update(oos_daily=daily, oos_lots=lots, card=card, sharpe=card["sharpe_net"], net_pnl=card["daily_net_pnl_usd"],
               mean_gross=card["mean_gross_exposure_usd"], exp_bps=card["expectancy_bps"], se_bps=card["expectancy_bps_se_nw"],
               max_dd_usd=card["max_dd_usd"], max_dd_days=card["max_dd_duration_days"], longest_underwater_days=card["longest_underwater_days"])
    return out
