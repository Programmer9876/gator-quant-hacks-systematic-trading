"""
step4_final.py -- run HANDOFF Steps 2-4 ONCE on the development sample (<= 2024-12-31) with the corrected
code (D47 B_live control at its public date, D48 policy-based COVID rule as the primary mask).

This is a thin driver. It adds NO new strategy logic: it calls src.step2_sleeves (gross), src.step3_costs
(cost ladder and sensitivities) and src.step4_metrics / src.step4_execution (metrics, D51 half-Kelly, RM1/RM2),
once for each EXECUTION SOURCE:

    free      HEADLINE (D45): FREE daily Yahoo prices; every order fills at the next session's OPEN
              (src.lib.free_prices).  One command reproduces it.   -> results/tables/*.csv
    databento REALISM check: Databento 1-minute bars (first RTH minute at/after the information time) and the
              measured effective half-spreads.  Licensed data, never published. -> results/tables/execution_databento/

Stages (run one per python process, memory guard):
    python -m src.step4_final --source free
    python -m src.step4_final --source databento
    python -m src.step4_final --stage blend        (framework blend + the cross-source comparison + checkpoint)

What each source stage writes (headline file names; the databento run uses the same names inside
results/tables/execution_databento/):
    trades_<cfg>.csv, daily_<cfg>.csv, sleeves_gross.csv        (step2: gross)
    sleeves_net.csv, cost_breakdown.csv                          (step3: costs, cost sensitivities)
    results_summary.csv   one row per config: Sharpe, max drawdown, turnover, Calmar, hit rate, n trades, mean trade
                          gross/net, t and Newey-West t, primary_spec flag, 2x spread / impact 1.0 Sharpes
    daily_net_all_configs.csv
    combined_daily_returns.csv, combined_sizing.csv              (equal average, 10% vol target, D51 half-Kelly;
                                                                  as registered, and with the scaling costs charged)
    combined_overlays.csv                                        (RM1 at 10/15/20%, RM2, RM1+RM2)
    capacity_curve.csv                                           (single price and participation-capped VWAP)
Every strategy row is logged to results/runs.csv with step='step2_4'.

Participation-capped VWAP capacity (own model; the engine is not changed): a trade of base notional N puts
N x |w| / n_names into each leg; the trade is scaled down by the smallest ratio  cap x ADV60$ / leg notional
(ADV60$ = the 60 sessions before the fill, same rule as the cost model) so that no leg trades more than `cap`
(5 / 10 / 20 %) of its average daily dollar volume.  Returns are on the capital N, so the capped curve shows return
on capital falling while the dollar P&L plateaus.  Fills still use the next-session open (the open-vs-VWAP price
difference is not modelled); impact is the same square-root model as everywhere else.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CORE, DATA, DEV_END, HEDGE_PRIMARY, HEDGE_ROBUST, PLOTS, RESULTS, TABLES
from src.lib import engine as engine_mod
from src.lib import metrics as metrics_mod
from src.lib import overfit
from src.lib.costs import CostModel
from src.lib.runlog import log_run
from src.lib.sleeves import load_model_data
from src import step2_sleeves as s2
from src import step3_costs as s3
from src import step4_execution as s4x
from src import step4_metrics as s4m

PRIMARY = ("A", "B_live", "C20")
BASE_NOTIONAL = 1_000_000.0
NOTIONALS = (1e5, 2.5e5, 5e5, 1e6, 2e6, 5e6, 1e7, 2e7)
CAPS = (0.05, 0.10, 0.20)
RM1_GRID = (0.10, 0.15, 0.20)
MIN_TRADES = overfit.MIN_TRADES         # ratios of a config with fewer trades are noise (B_cons has 1 trade)
NW_MIN_TRADES = 50                      # below this read the plain t and its p-value (metrics.trade_p_value)
EARNINGS_ANNOUNCE_LEAD_DAYS = 14        # ASSUMPTION (see build_earnings_calendar)
STEP = "step2_4"


def out_dirs(source: str) -> dict:
    """Where this source writes: the free-price run is the headline (top-level folders)."""
    if source == "free":
        return {"tables": TABLES, "plots": PLOTS,
                "cp2": RESULTS / "checkpoint_step2.md", "cp3": RESULTS / "checkpoint_step3.md"}
    t = TABLES / "execution_databento"
    p = PLOTS / "execution_databento"
    return {"tables": t, "plots": p,
            "cp2": RESULTS / "checkpoint_step2_databento.md", "cp3": RESULTS / "checkpoint_step3_databento.md"}


def make_store(source: str):
    tickers = sorted(set(CORE) | set(HEDGE_PRIMARY) | set(HEDGE_ROBUST))
    return s4x.make_price_source(source, tickers=tickers, last_date=DEV_END)


def build_earnings_calendar() -> Path:
    """data/earnings_calendar.csv for RM2 from the SEC 8-K (item 2.02) release dates already collected by
    src.risk_diagnostics (results/tables/risk_earnings_calendar.csv; source: SEC EDGAR, accessed 2026-10-03).
    The date a release was publicly SCHEDULED is not in EDGAR, so ASSUMPTION: companies announce the call date
    about two weeks ahead, i.e. announced_date = earnings_date - 14 calendar days (stated in the checkpoint)."""
    path = TABLES / "risk_earnings_calendar.csv"
    if not path.exists():
        raise SystemExit(f"{path} is missing (the release dates for the overlay RM2): run  python -m src.risk_diagnostics --fetch-earnings")
    src = pd.read_csv(path)
    cal = pd.DataFrame({"ticker": src["ticker"], "earnings_date": pd.to_datetime(src["release_date"])})
    cal["announced_date"] = cal["earnings_date"] - pd.Timedelta(days=EARNINGS_ANNOUNCE_LEAD_DAYS)
    cal = cal.sort_values(["ticker", "earnings_date"]).drop_duplicates()
    path = DATA / "earnings_calendar.csv"
    cal.to_csv(path, index=False)
    return path


# -------------------------------------------------------------------------------------------------
# small helpers
# -------------------------------------------------------------------------------------------------
def nw_daily(daily_net: pd.Series, lags: int = 5) -> float:
    return metrics_mod.newey_west_t(daily_net, lags=lags)


def result_row(result, cfg: dict, source: str) -> dict:
    """One results_summary row (net, base cost model) from a BacktestResult."""
    row = s4m.sleeve_metrics_row(result, sleeve=cfg["sleeve"], variant=cfg["name"], primary=cfg["primary"])
    row["config"] = row.pop("variant")
    row["primary_spec"] = bool(cfg["primary"])
    row["exec_source"] = source
    daily = result.daily["net_ret"] if len(result.daily) else pd.Series(dtype=float)
    row["nw_t_daily"] = nw_daily(daily)
    row.pop("primary", None)
    row["n_skipped"] = int(sum(result.skip_counts.values()))
    return row


def book_legs(results: dict, legs_by_key: dict, store) -> pd.DataFrame:
    """metrics.trade_legs of every sleeve of a book {key: BacktestResult}, stacked."""
    return pd.concat([metrics_mod.trade_legs(r.trades, legs_by_key[k], store, BASE_NOTIONAL) for k, r in results.items()], ignore_index=True)


def sizing_with_turnover(daily: pd.Series, trades_list: list, base_notional: float = BASE_NOTIONAL,
                         target: float = 0.10, leg_table: pd.DataFrame | None = None, costs: CostModel | None = None) -> pd.DataFrame:
    """base / vol_target / half_kelly for one book: return, vol, Sharpe, MDD, Calmar and TURNOVER.
    `trades_list` = the trade tables of the sleeves that make the book (each carries 1/n of the capital).
    `turnover` counts the scaled entries and exits and the daily re-sizing of open positions, as src.reproduce does;
    `turnover_without_resizing` takes the factor of the entry day only (src.step8_holdout's column).
    The returns are as registered: the costs of the scaling are not charged. With `leg_table` (book_legs of the same
    trades) and the cost model, sharpe / ann_return / max_drawdown are repeated as *_scaling_costs_charged."""
    from src.reproduce import book_turnover
    n = max(len(trades_list), 1)
    all_trades = pd.concat(trades_list, ignore_index=True) if trades_list else pd.DataFrame()
    closes = None
    if trades_list:
        allt = pd.concat([t[t["skipped_reason"].fillna("") == ""] for t in trades_list if len(t)], ignore_index=True)
        if len(allt):
            closes = pd.to_datetime(allt["d1"])
            years = (pd.to_datetime(allt["d1"]).max() - pd.to_datetime(allt["d0"]).min()).days / 365.25
        else:
            years = np.nan
    else:
        years = np.nan
    daily = daily.astype(float).fillna(0.0)
    scales = {"base": pd.Series(1.0, index=daily.index),
              "vol_target": metrics_mod.vol_target(daily, target=target, lookback=60),
              "half_kelly": metrics_mod.half_kelly_scale(daily, trade_close_dates=closes)}
    base_sharpe = metrics_mod.summarize(daily)["sharpe"]
    rows = []
    for rule, sc in scales.items():
        scaled = (daily * sc).dropna()
        st = metrics_mod.summarize(scaled)
        tv = 0.0
        for t in trades_list:
            tv += metrics_mod.turnover(t, base_notional, years=years, scale=None if rule == "base" else sc)["turnover"]
        paid = {}
        if leg_table is not None:
            p = metrics_mod.summarize((daily * sc - metrics_mod.scaling_costs(leg_table, sc, costs, n * base_notional)).dropna())
            paid = {f"{k}_scaling_costs_charged": p[k] for k in ("sharpe", "ann_return", "max_drawdown")}
        rows.append({"sizing": rule, "n_days": len(scaled), "ann_return": st["ann_return"], "ann_vol": st["ann_vol"],
                     "sharpe": st["sharpe"], "max_drawdown": st["max_drawdown"], "calmar": st["calmar"], **paid,
                     "turnover": book_turnover(all_trades, daily.index, n * base_notional, None if rule == "base" else sc,
                                               base_notional)["two_way_x_per_year"],
                     "turnover_without_resizing": tv / n if np.isfinite(tv) else np.nan,
                     "avg_scale": float(sc.dropna().mean()) if sc.notna().any() else np.nan,
                     "max_scale": float(sc.max()) if sc.notna().any() else np.nan,
                     "implied_kelly_fraction": metrics_mod.implied_kelly_fraction(target, base_sharpe)})
    return pd.DataFrame(rows)


# -------------------------------------------------------------------------------------------------
# capacity
# -------------------------------------------------------------------------------------------------
def liquidity_annotation() -> dict:
    """Median deployable base notional per side from results/liquidity_study.md's table (liquidity_deployable_strategy.csv)."""
    p = TABLES / "liquidity_deployable_strategy.csv"
    out = {}
    if p.exists():
        d = pd.read_csv(p)
        d = d[(d["group_type"] == "all_dev")]
        for _, r in d.iterrows():
            out[str(r["criterion"])] = float(r["max_strategy_per_side_usd_median"])
    return out


def cap_trades(trades: list, legs, store, notional: float, cap: float) -> tuple:
    """Scale every trade so no leg exceeds `cap` x ADV60$ of that name (see module docstring)."""
    out, fills = [], []
    for t in trades:
        scale = 1.0
        try:
            d0 = engine_mod._earliest_fill_session(t.info_ts)
            ok = (lambda s: legs.universe_filter is None or legs.universe_filter(s, d0))
            basket = [s for s in legs.long_basket if ok(s)]
            hedge = [] if legs.hedge_mode == "none" else [s for s in legs.hedge if ok(s)]
            if basket and abs(t.weight) > 0:
                leg_b = notional * abs(t.weight) / len(basket)
                leg_h = notional * abs(t.weight) / len(hedge) if hedge else 0.0
                for s, leg in [(s, leg_b) for s in basket] + [(s, leg_h) for s in hedge]:
                    _sig, adv = store.sigma_adv(s, d0)
                    if leg > 0 and adv is not None and np.isfinite(adv) and adv > 0:
                        scale = min(scale, cap * adv / leg)
        except Exception:                      # no ADV available -> leave uncapped (the engine will skip a trade it cannot price)
            scale = 1.0
        out.append(replace(t, weight=t.weight * scale, meta={**t.meta, "cap_scale": scale}))
        fills.append(scale)
    return out, (float(np.mean(fills)) if fills else np.nan)


def capacity_table(trades_by_key: dict, legs_by_key: dict, store, costs: CostModel) -> pd.DataFrame:
    ann = liquidity_annotation()
    rows = []
    methods = [("single_price", None)] + [(f"vwap_cap_{int(c * 100)}pct", c) for c in CAPS]
    for method, cap in methods:
        for n in NOTIONALS:
            daily_by_key = {}
            for key in PRIMARY:
                tr, fill = trades_by_key[key], np.nan
                if cap is not None:
                    tr, fill = cap_trades(tr, legs_by_key[key], store, n, cap)
                res = engine_mod.run_trades(tr, legs_by_key[key], store, costs, base_notional=n, sample="dev")
                d = res.daily["net_ret"] if len(res.daily) else pd.Series(dtype=float)
                daily_by_key[key] = d
                ok = res.trades[res.trades["skipped_reason"] == ""] if len(res.trades) else res.trades
                st = metrics_mod.summarize(d, ok["net_ret"] if len(ok) else None)
                rows.append({"book": key, "method": method, "notional": n, "sharpe": st["sharpe"],
                             "ann_return": st["ann_return"], "max_drawdown": st["max_drawdown"],
                             "n_trades": len(ok), "fill_fraction": fill,
                             "net_pnl_per_year_usd": st["ann_return"] * n})
            comb = pd.DataFrame(daily_by_key).sort_index().fillna(0.0).mean(axis=1)
            st = metrics_mod.summarize(comb)
            fills = [r["fill_fraction"] for r in rows[-3:]]
            rows.append({"book": "combined", "method": method, "notional": n, "sharpe": st["sharpe"],
                         "ann_return": st["ann_return"], "max_drawdown": st["max_drawdown"],
                         "n_trades": sum(r["n_trades"] for r in rows[-3:]),
                         "fill_fraction": float(np.nanmean(fills)) if cap is not None else np.nan,
                         "net_pnl_per_year_usd": st["ann_return"] * n * len(PRIMARY)})        # every sleeve trades n per side
    t = pd.DataFrame(rows)
    # annotate with the liquidity study (results/liquidity_study.md): median deployable base $ per side, dev days
    t["liq_study_auctions_usd"] = ann.get("entry_open_10pct", np.nan)
    t["liq_study_worked_ends_usd"] = ann.get("entry_vwap_10pct", np.nan)
    t["liq_study_exit_vwap_usd"] = ann.get("exit_vwap_10pct", np.nan)
    t["above_worked_ends_limit"] = t["notional"] > t["liq_study_worked_ends_usd"]
    return t


# -------------------------------------------------------------------------------------------------
# one execution source
# -------------------------------------------------------------------------------------------------
def run_source(source: str, skip_step3: bool = False) -> None:
    t0 = time.time()
    d = out_dirs(source)
    d["tables"].mkdir(parents=True, exist_ok=True)
    d["plots"].mkdir(parents=True, exist_ok=True)
    earnings = s4x.load_earnings(build_earnings_calendar())      # first: a missing file must not show up after minutes of work
    store = make_store(source)
    md = load_model_data()
    base_cost = s3.default_cost_model()
    configs = s2.CONFIGS
    print(f"[{source}] {len(configs)} configs; store ready {time.time() - t0:.0f}s", flush=True)

    # ---- Step 2: gross ----------------------------------------------------------------------------------
    s2.run_configs(configs, md, price_store=store, cost_model=CostModel.zero(), log_run_fn=lambda **kw: "",
                   tables_dir=d["tables"], plots_dir=d["plots"], checkpoint_path=d["cp2"])
    print(f"[{source}] step2 done {time.time() - t0:.0f}s", flush=True)

    # ---- Step 3: costs, ladder, sensitivities ---------------------------------------------------------------
    if not skip_step3:
        s3.main(prices=store, output_dir=d["tables"], checkpoint_path=d["cp3"], log_runs=False)
        print(f"[{source}] step3 done {time.time() - t0:.0f}s", flush=True)
    sn = pd.read_csv(d["tables"] / "sleeves_net.csv")

    # ---- net runs for every config (base cost model): the rows of results_summary --------------------------
    rows, daily_all, results = [], {}, {}
    trades_by_key, legs_by_key = {}, {}
    for cfg in configs:
        trades = s2.build_trades(cfg, md)
        legs = s2.build_legs(cfg)
        res = engine_mod.run_trades(trades, legs, store, base_cost, base_notional=BASE_NOTIONAL, sample="dev")
        results[cfg["name"]] = res
        trades_by_key[cfg["name"]], legs_by_key[cfg["name"]] = trades, legs
        rows.append(result_row(res, cfg, source))
        daily_all[cfg["name"]] = res.daily["net_ret"] if len(res.daily) else pd.Series(dtype=float)
    summ = pd.DataFrame(rows)
    # attach gross + cost-sensitivity Sharpes from step 3's table
    piv = sn.pivot_table(index="config", columns="cost_variant", values="sharpe", aggfunc="first")
    for col, new in [("gross", "sharpe_gross"), ("net_spread2x", "sharpe_net_spread2x"),
                     ("net_impact1", "sharpe_net_impact1"), ("net_multivenue", "sharpe_net_multivenue")]:
        if col in piv.columns:
            summ[new] = summ["config"].map(piv[col])
    summ["cost_settings"] = s3._describe_cost_model(base_cost)
    summ.to_csv(d["tables"] / "results_summary.csv", index=False)
    pd.DataFrame(daily_all).sort_index().to_csv(d["tables"] / "daily_net_all_configs.csv", index_label="date")
    print(f"[{source}] net rows done {time.time() - t0:.0f}s", flush=True)

    # ---- combination + sizing (equal average, 10% vol target with 60-day lag, D51 half-Kelly) --------------
    prim_daily = {k: daily_all[k] for k in PRIMARY}
    prim_trades = {k: results[k].trades for k in PRIMARY}
    comb = s4m.combined_portfolio(prim_daily)
    leg_table = book_legs({k: results[k] for k in PRIMARY}, legs_by_key, store)
    vt_paid = comb["daily_vol_targeted"] - metrics_mod.scaling_costs(leg_table, comb["scale"], base_cost, len(PRIMARY) * BASE_NOTIONAL)
    pd.DataFrame({"daily_equal_avg": comb["daily_equal_avg"], "daily_vol_targeted": comb["daily_vol_targeted"],
                  "daily_vol_targeted_scaling_costs_charged": vt_paid}
                 ).to_csv(d["tables"] / "combined_daily_returns.csv", index_label="date")
    comb["correlation"].to_csv(d["tables"] / "sleeve_correlation.csv")
    sz = [sizing_with_turnover(comb["daily_equal_avg"], list(prim_trades.values()), leg_table=leg_table, costs=base_cost).assign(book="combined")]
    for k in PRIMARY:
        sz.append(sizing_with_turnover(prim_daily[k], [prim_trades[k]], leg_table=book_legs({k: results[k]}, legs_by_key, store),
                                       costs=base_cost).assign(book=k))
    sizing = pd.concat(sz, ignore_index=True)
    sizing.insert(0, "exec_source", source)
    sizing.to_csv(d["tables"] / "combined_sizing.csv", index=False)

    # ---- overlays RM1 / RM2 on the combined book -----------------------------------------------------------
    legs_p = {k: legs_by_key[k] for k in PRIMARY}
    trades_p = {k: trades_by_key[k] for k in PRIMARY}
    ov_specs = [("none", {}), ("RM1_10pct", dict(rm1=True, rm1_drawdown=0.10)), ("RM1_15pct", dict(rm1=True, rm1_drawdown=0.15)),
                ("RM1_20pct", dict(rm1=True, rm1_drawdown=0.20)), ("RM2", dict(rm2=True, earnings=earnings)),
                ("RM1_15pct+RM2", dict(rm1=True, rm1_drawdown=0.15, rm2=True, earnings=earnings))]
    ov_rows, ov_daily = [], {}
    for name, kw in ov_specs:
        run = s4x.run_book_with_overlays(trades_p, legs_p, store, base_cost, **kw)
        dec = run["decisions"]
        sz_o = sizing_with_turnover(run["combined_daily"], [r.trades for r in run["results"].values()],
                                    leg_table=book_legs(run["results"], legs_p, store), costs=base_cost)
        for _, r in sz_o.iterrows():
            ov_rows.append({"exec_source": source, "overlay": name, **r.to_dict(),
                            "n_trades_kept": int(dec["kept"].sum()), "n_trades_vetoed_rm2": int((dec["rm2_veto"] != "").sum()),
                            "n_trades_downsized_rm1": int((dec["rm1_multiplier"] < 1).sum()),
                            "pct_trades_downsized": float((dec["rm1_multiplier"] < 1).mean()) if len(dec) else np.nan})
        ov_daily[name] = run["combined_daily"]
    overlays = pd.DataFrame(ov_rows)
    overlays.to_csv(d["tables"] / "combined_overlays.csv", index=False)
    pd.DataFrame(ov_daily).to_csv(d["tables"] / "combined_overlays_daily.csv", index_label="date")
    print(f"[{source}] sizing + overlays done {time.time() - t0:.0f}s", flush=True)

    # ---- capacity ------------------------------------------------------------------------------------------
    cap = capacity_table(trades_p, legs_p, store, base_cost)
    cap.insert(0, "exec_source", source)
    cap.to_csv(d["tables"] / "capacity_curve.csv", index=False)
    try:
        from src.lib import plots
        for key in list(PRIMARY) + ["combined"]:
            for method in ("single_price", "vwap_cap_10pct"):
                sub = cap[(cap["book"] == key) & (cap["method"] == method)]
                plots.capacity(sub, d["plots"] / f"step4_capacity_{key}_{method}.png", title=f"{key}: net Sharpe vs notional ({method}, {source})")
        plots.equity_and_drawdown({"combined (equal average)": comb["daily_equal_avg"].dropna(),
                                   "10% vol target, up to 5x, scaling costs not charged": comb["daily_vol_targeted"].dropna(),
                                   "10% vol target, up to 5x, scaling costs charged": vt_paid.dropna()},
                                  f"Combined book, net ({source} fills)", d["plots"] / "step4_combined_equity_drawdown.png")
    except Exception as exc:                    # plots never block the numbers
        print("plot failed:", repr(exc))

    # ---- deflated Sharpe for the primary rows + log everything to runs.csv ----------------------------------
    # One Sharpe per sleeve. The other configs are near-copies of these three: with them in, the spread of the trials
    # mostly measures the edge of the good sleeve, the hurdle grows as fast as the edge and no edge could ever pass.
    trial_sr = summ.loc[summ["primary_spec"] & (summ["n_trades"] >= MIN_TRADES), "sharpe"].dropna().to_numpy(dtype=float)
    n_variants = int(len(trial_sr))
    for _, r in summ.iterrows():
        k = r["config"]
        dret = daily_all[k].dropna()
        dsr = np.nan
        if len(dret) > 30 and np.isfinite(r["sharpe"]):
            from scipy import stats as sps
            try:
                dsr = overfit.deflated_sharpe_ratio(r["sharpe"], len(dret), float(sps.skew(dret)),
                                                    float(sps.kurtosis(dret, fisher=False)), trial_sr, periods_per_year=252).dsr
            except Exception:
                dsr = np.nan
        summ.loc[summ["config"] == k, "deflated_sharpe_prob"] = dsr
    summ["n_variants_in_deflation"] = n_variants
    summ.to_csv(d["tables"] / "results_summary.csv", index=False)

    for _, r in summ.iterrows():
        m = {k: r.get(k) for k in ("n_trades", "sharpe", "max_drawdown", "calmar", "hit_rate", "mean_trade_gross",
                                   "mean_trade_net", "trade_t_stat", "ann_return", "ann_vol")}
        if r["n_trades"] < MIN_TRADES:                       # not a trial: later readers of runs.csv must not deflate with it
            m["sharpe"] = m["calmar"] = np.nan
        log_run(step=STEP, sleeve=r["sleeve"], variant=f"{r['config']}|{source}",
                params={"config": r["config"], "exec_source": source, "costs": "1bp+half_spread+0.7sig_sqrtN_ADV+0.5%borrow",
                        "turnover": r["turnover"], "nw_t_daily": r["nw_t_daily"], "nw_t_trade": r["trade_t_stat_nw"],
                        "deflated_sharpe_prob": r.get("deflated_sharpe_prob"), "regime": "D48 policy mask unless the name says otherwise"},
                sample="dev", metrics=m, primary=bool(r["primary_spec"] and source == "free"),
                notes=f"Steps 2-4 final, net, {source} fills; {len(configs)} strategy configs run, one per sleeve ({n_variants}) in the deflation set")
    for _, r in sizing[sizing["book"] == "combined"].iterrows():
        log_run(step=STEP, sleeve="combined", variant=f"combined|{r['sizing']}|{source}", params={"exec_source": source, "turnover": r["turnover"]},
                sample="dev", metrics={"sharpe": r["sharpe"], "max_drawdown": r["max_drawdown"], "calmar": r["calmar"],
                                       "ann_return": r["ann_return"], "ann_vol": r["ann_vol"]},
                notes="combined book of A+B_live+C20, equal average then sizing rule; as registered, scaling costs not charged", primary=False)
    for _, r in overlays[overlays["sizing"] == "base"].iterrows():
        log_run(step=STEP, sleeve="combined", variant=f"overlay|{r['overlay']}|{source}", params={"exec_source": source, "turnover": r["turnover"]},
                sample="dev", metrics={"sharpe": r["sharpe"], "max_drawdown": r["max_drawdown"], "calmar": r["calmar"],
                                       "ann_return": r["ann_return"], "ann_vol": r["ann_vol"]},
                notes="D46 overlay on the combined book", primary=False)
    print(f"[{source}] ALL DONE {time.time() - t0:.0f}s", flush=True)


# -------------------------------------------------------------------------------------------------
# blend with the owner's framework + cross-source comparison + checkpoint
# -------------------------------------------------------------------------------------------------
BLEND_BASKET = ("AAPL", "MSFT", "GOOG", "AMZN")      # the framework README's default basket (WEBULL_SYMBOLS=AAPL,MSFT,GOOG,AMZN)


def run_blend() -> dict:
    from src.lib import free_prices
    from src import step4_blend_framework as bf
    tick = sorted(set(BLEND_BASKET) | {"SPY"})
    frame = free_prices.fetch_prices(tick, need_through=DEV_END)
    long_ = free_prices.price_store_frame(frame, last_date=DEV_END)    # adj_close = our own total-return rebuild
    long_ = long_.rename(columns={"ticker": "ticker"})
    long_.to_csv(DATA / "blend_prices.csv", index=False)               # Yahoo Finance daily prices, dev sample only
    dual = bf.run_dual_ma(long_, "SPY")
    port = bf.run_portfolio_momentum(long_, symbols=list(BLEND_BASKET))
    existing = bf.existing_portfolio_returns(dual, port)
    pd.DataFrame({"dual_ma_spy": dual, "portfolio_momentum_4": port, "existing_portfolio": existing}
                 ).to_csv(TABLES / "blend_framework_returns.csv", index_label="date")
    ours = pd.read_csv(TABLES / "combined_daily_returns.csv", index_col=0, parse_dates=True)
    rows = []
    for ours_name in ("daily_equal_avg", "daily_vol_targeted", "daily_vol_targeted_scaling_costs_charged"):
        o = ours[ours_name].dropna()
        o = o[o.index <= pd.Timestamp(DEV_END)]
        for other_name, other in (("dual_ma_spy", dual), ("portfolio_momentum_4", port), ("existing_portfolio", existing)):
            for w in (0.25, 0.5):
                rep = bf.blend_report(o, other, weight_ours=w)
                alone = metrics_mod.summarize(other.reindex(o.index).dropna())      # on the days of the blend
                rows.append({"ours": ours_name, "other": other_name, "weight_ours": w, **rep,
                             "other_alone_sharpe": alone["sharpe"], "other_alone_max_drawdown": alone["max_drawdown"]})
    rep = pd.DataFrame(rows)
    rep.to_csv(TABLES / "blend_framework_report.csv", index=False)
    return {"report": rep, "dual": metrics_mod.summarize(dual), "port": metrics_mod.summarize(port)}


def f(x, n=2):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{n}f}"


def md_table(df: pd.DataFrame, cols: list, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append(f(v, fmt.get(c, 2)))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def finalize() -> None:
    """Cross-source comparison, blend, checkpoint_step4.md and the top-level results_summary note."""
    from src import step3d_holdout_liquidity as liq
    if "sharpe_scaling_costs_charged" not in pd.read_csv(TABLES / "combined_sizing.csv", nrows=0).columns:
        raise SystemExit("the tables in results/tables are from before the scaling costs were charged: run python -m src.step4_final --source free first")
    blend = run_blend()
    # turnover from fewer than 5 trades is an artefact of a tiny holding span (B_cons has 1 trade): blank it, and say so
    for p in (TABLES / "results_summary.csv", TABLES / "execution_databento" / "results_summary.csv"):
        if p.exists():
            t = pd.read_csv(p)
            ratios = ["turnover", "calmar", "sharpe", "sharpe_gross", "sharpe_net_spread2x", "sharpe_net_impact1", "sharpe_net_multivenue"]
            t.loc[t["n_trades"] < MIN_TRADES, [c for c in ratios if c in t.columns]] = np.nan
            t["note"] = np.where(t["n_trades"] < MIN_TRADES, "fewer than 5 trades: ratios blanked", "")
            if "trade_p_value" not in t.columns:             # a source that was run before this column existed
                t["trade_p_value"] = [metrics_mod.trade_p_value(a, b) for a, b in zip(t["trade_t_stat"], t["n_trades"])]
            t.to_csv(p, index=False)
    free = pd.read_csv(TABLES / "results_summary.csv")
    dbn = pd.read_csv(TABLES / "execution_databento" / "results_summary.csv") if (TABLES / "execution_databento" / "results_summary.csv").exists() else pd.DataFrame()
    cmp_cols = ["config", "primary_spec", "n_trades", "sharpe", "max_drawdown", "turnover", "calmar", "hit_rate",
                "mean_trade_gross", "mean_trade_net", "trade_t_stat", "trade_p_value", "trade_t_stat_nw", "nw_t_daily"]
    if len(dbn) and dbn.get("cost_settings", pd.Series([None])).iloc[0] != free.get("cost_settings", pd.Series([None])).iloc[0]:
        print("the Databento results were made with other cost settings than the free ones and are left out: "
              "run python -m src.step4_final --source databento, then --stage blend again")
        dbn = pd.DataFrame()
        (TABLES / "execution_comparison.csv").unlink(missing_ok=True)
    if len(dbn):
        c = free[cmp_cols].merge(dbn[cmp_cols], on="config", suffixes=("_free", "_databento"))
        c.to_csv(TABLES / "execution_comparison.csv", index=False)
    for t in (free, dbn):                                # the checkpoint shows the Newey-West t only where it can be trusted
        if len(t):
            t.loc[t["n_trades"] < NW_MIN_TRADES, "trade_t_stat_nw"] = np.nan
    sizing = pd.read_csv(TABLES / "combined_sizing.csv")
    over = pd.read_csv(TABLES / "combined_overlays.csv")
    cap = pd.read_csv(TABLES / "capacity_curve.csv")
    runs = pd.read_csv(RESULTS / "runs.csv")
    n_runs_rows = int((runs["step"] == STEP).sum())
    n_variants = int(runs.loc[runs["step"] == STEP, "variant"].str.split("|").str[0].nunique())
    n_total_distinct = int(runs.drop_duplicates(["step", "sleeve", "variant"]).shape[0])

    L = ["# Checkpoint Step 4 (final run): metrics, combination, capacity, overlays, blend", "",
         f"Development sample only (<= {DEV_END}); one run of the corrected code (D47 B_live control at its public date, D48 policy-based "
         "COVID rule as the primary mask). HEADLINE = free daily Yahoo prices, next-session-open fills (D45). Databento minute fills = "
         "execution realism (`results/tables/execution_databento/`, not publishable). Costs: 1 bp fee + half-spread (measured: MGM 1.26, WYNN 1.59 bp; "
         "3 bp default for the hedge names) + 0.7 sigma60 sqrt(N/ADV60$) + 0.5%/yr borrow. Base notional $1M per side at weight 1.", "",
         f"Variants tested in this job: {len(free)} strategy configs (3 primary + {len(free) - 3} variants) + 5 overlay variants (RM1 at 10/15/20%, RM2, RM1+RM2) "
         f"+ 2 non-base sizing rules (10% vol target, half-Kelly) = {len(free) + 7}; each is run on 2 execution sources (free opens = headline, Databento minute fills). "
         f"Cost-model sensitivities (2x spread, impact 1.0, multi-venue spreads) are scenarios, not extra variants. runs.csv rows logged by this job (step '{STEP}'): {n_runs_rows}; "
         f"distinct logged runs of every kind in runs.csv: {n_total_distinct}.", "",
         "## Primary spec, net (headline, free daily opens)", ""]
    prim = free[free["primary_spec"]]
    multivenue = [c for c in ("sharpe_net_multivenue",) if c in prim.columns]           # step 3 has it only when the liquidity study's tables exist
    L.append(md_table(prim, ["config", "n_trades", "sharpe", "max_drawdown", "turnover", "calmar", "hit_rate", "mean_trade_gross",
                              "mean_trade_net", "trade_t_stat", "trade_p_value", "trade_t_stat_nw", "nw_t_daily", "sharpe_gross", "sharpe_net_spread2x",
                              "sharpe_net_impact1", *multivenue, "deflated_sharpe_prob"],
                       {"mean_trade_gross": 4, "mean_trade_net": 4, "trade_p_value": 3}))
    L += ["", f"trade_p_value belongs to the plain trade_t_stat (Student's t). The Newey-West t of the trades is shown from {NW_MIN_TRADES} trades on; with fewer it finds "
          "significance far too often. deflated_sharpe_prob deflates by one trial per sleeve, not by the near-copies of each sleeve.",
          "", ("sharpe_net_multivenue charges the half-spreads the project's own liquidity study measured. " if multivenue else
               "sharpe_net_multivenue (the half-spreads the project's own liquidity study measured) is not available: step 3 found no results/tables/liquidity_*.csv. ")
          + f"The same study says 10% of the opening and closing auctions fits ${liq.DEV['auction_base']:,} per side and 10% of the first and last hour ${liq.DEV['worked_base']:,}; "
          f"the numbers above trade ${BASE_NOTIONAL:,.0f} per side at weight 1."]
    if len(dbn):
        L += ["", "## Same, Databento minute fills (realism)", "",
              md_table(dbn[dbn["primary_spec"]], ["config", "n_trades", "sharpe", "max_drawdown", "turnover", "calmar", "hit_rate",
                                                  "mean_trade_gross", "mean_trade_net", "trade_t_stat", "trade_p_value", "trade_t_stat_nw", "nw_t_daily"],
                       {"mean_trade_gross": 4, "mean_trade_net": 4, "trade_p_value": 3})]
    L += ["", "## Combined book (A + B_live + C20, equal average): sizing side by side (free fills)", "",
          md_table(sizing[sizing["book"] == "combined"], ["sizing", "ann_return", "ann_vol", "sharpe", "max_drawdown", "calmar", "turnover",
                                                          "avg_scale", "implied_kelly_fraction", "sharpe_scaling_costs_charged"],
                   {"ann_return": 3, "ann_vol": 3, "max_drawdown": 3, "turnover": 1}),
          "", "base = unscaled equal average. vol_target = 10% volatility target, leverage up to 5x. half_kelly = leverage up to 4x. Both scaled rows are as registered: "
          "scaling costs not charged. sharpe_scaling_costs_charged also pays for the larger orders and the daily re-sizing.",
          "", "The volatility target counts flat sessions as returns of 0, so after a long flat spell (2022-01-03, after the COVID pause) the book restarts at the full 5x and runs "
          "far above 10% volatility for about two months."]
    L += ["", "## D46 overlays on the combined book (base sizing)", "",
          md_table(over[over["sizing"] == "base"], ["overlay", "ann_return", "sharpe", "max_drawdown", "turnover", "n_trades_kept",
                                                    "n_trades_vetoed_rm2", "n_trades_downsized_rm1"], {"ann_return": 3, "max_drawdown": 3, "turnover": 1}),
          "", f"RM2 uses SEC 8-K item 2.02 release dates; ASSUMPTION: the date was public {EARNINGS_ANNOUNCE_LEAD_DAYS} days before the release (EDGAR has no announcement date)."]
    cc = cap[(cap["book"] == "combined")]
    L += ["", "## Capacity, combined book, net Sharpe / net P&L per year (free fills); notional = dollars per side of EACH sleeve", "",
          md_table(cc.pivot_table(index="notional", columns="method", values="sharpe").reset_index(), ["notional"] + [c for c in cc["method"].unique()], {"notional": 0}),
          "", md_table(cc.pivot_table(index="notional", columns="method", values="net_pnl_per_year_usd").reset_index(), ["notional"] + [c for c in cc["method"].unique()], {"notional": 0}),
          "", "Liquidity study (results/liquidity_study.md, median development day): largest base $ per side that fits "
          f"{f(cc['liq_study_auctions_usd'].iloc[0], 0)} using only the opening auction at 10%, {f(cc['liq_study_worked_ends_usd'].iloc[0], 0)} worked over the first hour at 10%."]
    rep = blend["report"]
    L += ["", "## Blend with the owner's framework strategies (Yahoo Finance daily prices, accessed 2026-10-03)", "",
          "dual_ma on SPY and the momentum-rotation portfolio on AAPL, MSFT, GOOG, AMZN, both from `_framework/.../examples/strategies`, unmodified.", "",
          md_table(rep[rep["ours"] != "daily_equal_avg"], ["ours", "other", "weight_ours", "correlation", "sharpe", "max_drawdown", "other_alone_sharpe", "other_alone_max_drawdown"]),
          "", "daily_vol_targeted = as registered, scaling costs not charged. The other_alone columns use the days of the blend.", ""]
    L += ["", "## Notes", "",
          "- B_cons has 1 trade (its TFMSC date lands after the NGCB exit): an expected non-result; its ratios are blanked in results_summary.csv.",
          "- Databento minute bars start 2018-05, so earlier entries fall back to the daily open in that run (see trades_*.csv `fill_source`).",
          "- vol_target rows start after the 60-day warm-up, so n_days is smaller than for base sizing; half-Kelly uses past data only (D51), base sizing during warm-up.",
          "- capacity: each sleeve trades N per side; net_pnl_per_year_usd = ann_return x N for a sleeve and x 3N for the combined book. The VWAP-capped rows scale trades down when a leg would exceed the cap of ADV60$; fills still at the open.",
          "- src/step4_metrics.main() (older entry point) is superseded by this driver for the final numbers; its pure functions are reused."]
    (RESULTS / "checkpoint_step4.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", RESULTS / "checkpoint_step4.md")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=("free", "databento"))
    ap.add_argument("--stage", choices=("source", "blend"), default="source")
    ap.add_argument("--skip-step3", action="store_true")
    a = ap.parse_args(argv)
    if a.stage == "blend":
        finalize()
    elif a.source is None:
        ap.error("three runs in this order: --source free, --source databento, --stage blend")
    else:
        run_source(a.source, skip_step3=a.skip_step3)


if __name__ == "__main__":
    main()
