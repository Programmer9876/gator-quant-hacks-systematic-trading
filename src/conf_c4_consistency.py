"""
conf_c4_consistency.py -- CONFIDENCE PACK item C4, CONSISTENCY GRID (notes/ANALYSIS_PLAN.md "CONFIDENCE
PACK", docs/DECISIONS.md D22): does each primary sleeve point the same way when the sample, the legs, the
hedge or the rules are changed one at a time?

PREPARED AHEAD OF THE REAL RUN. This code was written and tested on synthetic data only, before the
real Step 2-4 results exist (the final wave's confidence job runs it once, after Steps 2-4). No real
P&L, signal or trade was computed while writing it and nothing was written to results/. The engine
backend it uses is shared with src/conf_c3_permutation.py.

PLAIN-ENGLISH OVERVIEW (read this first)
------------------------------------------------------------------------------------
A result that only appears in one slice of the data, for one choice of legs or one choice of rule, is
fragile. For each primary sleeve (A, B_live, C20) this builds a grid of NET results, every cell
changing exactly one thing relative to the primary spec, and reports for each cell the SIGN and the
t statistic of the average trade, then counts how many cells point the same way as the primary:

  cell                         what changes
  ---------------------------  ---------------------------------------------------------------------
  p2016_19, p2022_24           only trades whose signal month is in 2016-2019 / 2022-2024
  mgm_only, wynn_only          the long leg is MGM alone / WYNN alone (same hedge, same weights)
  hedge_spy                    SPY beta-neutral hedge instead of EW(RRR, BYD) dollar-neutral
                               (the primary is the RRR+BYD reference cell)
  regime_*                     the COVID rule replaced by one variant (D48/D43): casino-reopen-only, R3 real-time
                               detector, policy mask + base-effect guard, flat to 2021-12-31, OLD covid_flag mask
  skip_covid_base              also skip the COVID base-effect signal months (D21, hindsight)
  skip_covid_window_trades     also drop trades held inside 2020-03-01 .. 2022-06-30 (D32 / A1, hindsight)
  inperson_scaled              trade weight scaled by the in-person share of gaming revenue (D39)

The last cells are Step 2 configs named "<sleeve>_<suffix>" (e.g. A_regime_r3). The PRIMARY is the D48 policy-based
mask. Price source: the free daily-open headline by default (D45; --source databento for minute fills). If a config
is missing the cell is listed as "config not found" and left out of the counts (nothing is invented).

WHAT IS REPORTED PER CELL (all NET of costs: Step 3's primary cost model; development sample only)
------------------------------------------------------------------------------------
  mean_pnl_bp, t_pnl    mean and t statistic of the trade's net P&L as a fraction of the base notional,
                        |weight| x net return, in basis points. This is what the sleeve actually earns
                        per trade (so it follows the signal's sizing). The SIGN column uses this.
  mean_unit_bp, t_unit  the same for the net return per unit of weight (src/lib/metrics.summarize's
                        mean_trade and trade_t_stat), so the numbers tie back to the Step 4 table.
  sharpe_daily          the cell's daily net Sharpe where the cell has its own engine run (blank for
                        the two sub-period cells, whose trades are a slice of the primary run).
  same_sign             sign(mean_pnl_bp) equals the primary's. Counts exclude the reference cell and
                        any cell that is not available or has no trades.
  flag                  "n<10": fewer than 10 trades, do not read the t statistic.

HOW TO READ THE COUNT (and how not to)
------------------------------------------------------------------------------------
The cells are NOT independent tests: the sub-period cells are slices of the primary sample, MGM-only and
WYNN-only are halves of the primary basket, and every variant re-uses mostly the same trades. So the
count of same-sign cells is a description of how fragile the primary result is, not a significance test,
and no p-value is attached. Consistent signs with tiny t statistics mean "points the same way, cannot
be told from noise"; a sign flip in a cell with only a handful of trades means very little. The grid is
in the spirit of specification-curve and multiverse robustness reporting (Simonsohn, Simmons & Nelson
2020; Steegen et al. 2016) without their joint inference step.

HOW TO RUN (the final wave's confidence job; about 1-3 minutes of compute: 3 x (1 + 2 + 5) engine runs)
------------------------------------------------------------------------------------
    python -m src.conf_c4_consistency              # full run (engine + real data), writes results
    python -m src.conf_c4_consistency --dry-run    # lists the grid, runs nothing
    python -m src.conf_c4_consistency --no-log     # re-render without appending to runs.csv
Outputs: results/tables/conf_c4_consistency.csv (every cell), results/tables/conf_c4_summary.csv (counts per
sleeve), results/conf_c4_consistency.md; one results/runs.csv row per sleeve (step "confidence", variant
"c4_consistency_<config>", no Sharpe value logged so these rows never count as strategy trials). With --source
databento: results/tables/execution_databento/ and results/conf_c4_consistency_databento.md (conf_c3_permutation.out_paths).

REFERENCES (accessed 2026-10-03)
------------------------------------------------------------------------------------
  Simonsohn, U., Simmons, J.P. & Nelson, L.D. (2020). "Specification curve analysis." Nature Human
      Behaviour 4, 1208-1214. https://doi.org/10.1038/s41562-020-0912-z
  Steegen, S., Tuerlinckx, F., Gelman, A. & Vanpaemel, W. (2016). "Increasing transparency through a
      multiverse analysis." Perspectives on Psychological Science 11(5), 702-712.
      https://doi.org/10.1177/1745691616658637
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from src.conf_c3_permutation import (Backend, PRIMARY_SLEEVES, SLEEVES_NET_CSV, SOURCE_LABEL, count_range, default_backend,
                                     md_table, out_paths, sharpe_ratio, step3_crosscheck, t_stat)
from src.config import DEV_END, RESULTS, TABLES

DEV_END_TS = pd.Timestamp(DEV_END)
MIN_TRADES = 10                    # the Step 2 convention (MIN_TRADES_FOR_RESULT): fewer trades, no verdict
T_SIGNIFICANT = 2.0                # |t| at or above this counts as "clear" in the summary (descriptive only)

# (cell id, label, kind, argument). 'reference' = the primary spec itself; 'period' = signal-month window
# (inclusive "YYYY-MM" bounds) cut out of the primary trades; 'legs' = new long basket, same trades and
# hedge; 'config' = the Step 2 config "<sleeve config name>_<argument>".
CELLS = [
    ("full", "primary spec (EW RRR+BYD hedge)", "reference", None),
    ("p2016_19", "signal months 2016-2019", "period", ("2016-01", "2019-12")),
    ("p2022_24", "signal months 2022-2024 (primary D48 policy mask: no entries while RESTRICTED, to 2021-11-08)", "period", ("2022-01", "2024-12")),
    ("mgm_only", "MGM-only long leg", "legs", ["MGM"]),
    ("wynn_only", "WYNN-only long leg", "legs", ["WYNN"]),
    ("hedge_spy", "SPY beta-neutral hedge", "config", "spy_beta"),
    # regime variants (D48/D43; each REPLACES the primary policy mask; names as in src/step2_sleeves.py)
    ("regime_casino_reopen", "regime: casino-reopen-only mask (D48)", "config", "regime_casino_reopen"),
    ("regime_r3", "regime: R3 real-time closure OR TSA detector (D48/D38)", "config", "regime_r3"),
    ("regime_base_guard", "regime: policy mask + real-time base-effect guard (D48)", "config", "regime_base_guard"),
    ("regime_covid_flat_to_2021", "regime: flat to 2021-12-31 (D43 sensitivity, hindsight)", "config", "regime_covid_flat_to_2021"),
    ("regime_d4_old", "regime: OLD covid_flag mask (pre-D48, hindsight)", "config", "regime_d4_old"),
    ("skip_covid_base", "skip_covid_base (D21, hindsight)", "config", "skip_covid_base"),
    ("skip_covid_window_trades", "skip_covid_window_trades (D32/A1, hindsight)", "config", "skip_covid_window_trades"),
    ("inperson_scaled", "inperson_scaled (D39 online offset)", "config", "inperson_scaled"),
]
COLUMNS = ["sleeve", "cell", "label", "kind", "config_run", "status", "n_trades", "mean_pnl_bp", "t_pnl",
           "mean_unit_bp", "t_unit", "hit_rate", "sign", "same_sign", "positive", "sharpe_daily", "step3_check",
           "flag", "note"]
SUMMARY_COLUMNS = ["sleeve", "ref_n_trades", "ref_mean_pnl_bp", "ref_t_pnl", "ref_sign", "n_cells", "n_same_sign",
                   "n_positive", "n_clear_same_sign", "n_unavailable", "unavailable"]

OUT_CSV = TABLES / "conf_c4_consistency.csv"
OUT_SUMMARY_CSV = TABLES / "conf_c4_summary.csv"
OUT_MD = RESULTS / "conf_c4_consistency.md"


# =================================================================================================
# 1. Cell arithmetic (pure pandas / numpy; unit-tested on synthetic trade tables)
# =================================================================================================
def cell_stats(trades: pd.DataFrame) -> dict:
    """Statistics of the EXECUTED trades (skipped_reason blank) of an engine trade table: count, mean and
    t of the net P&L per trade (|weight| x net_ret, basis points of the base notional) and of the net
    return per unit weight, hit rate, and the sign of the mean P&L (+1 / -1 / 0; 0 if undefined)."""
    if trades is None or len(trades) == 0:
        ok = pd.DataFrame(columns=["weight", "net_ret"])
    else:
        ok = trades[trades["skipped_reason"].fillna("") == ""]
    net = pd.to_numeric(ok["net_ret"], errors="coerce").to_numpy(dtype=float)
    weight = pd.to_numeric(ok["weight"], errors="coerce").to_numpy(dtype=float)
    keep = np.isfinite(net) & np.isfinite(weight)
    net, weight = net[keep], weight[keep]
    pnl = np.abs(weight) * net
    n = int(net.size)
    mean_pnl = float(1e4 * pnl.mean()) if n else float("nan")
    return {"n_trades": n, "mean_pnl_bp": mean_pnl, "t_pnl": t_stat(pnl),
            "mean_unit_bp": float(1e4 * net.mean()) if n else float("nan"), "t_unit": t_stat(net),
            "hit_rate": float((net > 0).mean()) if n else float("nan"),
            "sign": int(np.sign(mean_pnl)) if n and math.isfinite(mean_pnl) else 0}


def period_slice(trades: pd.DataFrame, first_month: str, last_month: str) -> pd.DataFrame:
    """Rows whose signal month lies in [first_month, last_month] ("YYYY-MM" strings sort chronologically)."""
    month = trades["signal_month"].astype(str)
    return trades[(month >= first_month) & (month <= last_month)]


def apply_reference(cells: pd.DataFrame) -> pd.DataFrame:
    """Fill in same_sign / positive for one sleeve's cells, relative to its reference ('full') cell.
    same_sign is True/False for an available non-reference cell with trades, None otherwise (including the
    reference itself, which is not counted against itself)."""
    cells = cells.copy()
    ref = cells[cells["kind"] == "reference"]
    ref_sign = int(ref["sign"].iloc[0]) if len(ref) and pd.notna(ref["sign"].iloc[0]) else 0
    usable = (cells["kind"] != "reference") & (cells["status"] == "ok") & (cells["n_trades"] > 0)
    cells["same_sign"] = None
    cells["positive"] = None
    cells.loc[usable, "same_sign"] = (cells.loc[usable, "sign"] == ref_sign) & (ref_sign != 0)
    cells.loc[usable, "positive"] = cells.loc[usable, "mean_pnl_bp"] > 0
    return cells


def summarize_grid(cells: pd.DataFrame) -> pd.DataFrame:
    """One row per sleeve (plus an 'ALL' row): the reference result and how many of the other cells share
    its sign / are positive / share its sign with |t| >= T_SIGNIFICANT. Unavailable cells are listed and
    left out of every count."""
    rows = []
    for sleeve, g in cells.groupby("sleeve", sort=False):
        ref = g[g["kind"] == "reference"].iloc[0]
        other = g[g["kind"] != "reference"]
        used = other[other["status"].eq("ok") & (other["n_trades"] > 0)]
        same = used["same_sign"].astype(bool)
        gone = other[~other.index.isin(used.index)]
        rows.append({"sleeve": sleeve, "ref_n_trades": int(ref["n_trades"]), "ref_mean_pnl_bp": ref["mean_pnl_bp"],
                     "ref_t_pnl": ref["t_pnl"], "ref_sign": int(ref["sign"]), "n_cells": int(len(used)),
                     "n_same_sign": int(same.sum()), "n_positive": int(used["positive"].astype(bool).sum()),
                     "n_clear_same_sign": int((same & (used["t_pnl"].abs() >= T_SIGNIFICANT)).sum()),
                     "n_unavailable": int(len(gone)), "unavailable": "; ".join(f"{r.cell} ({r.status})" for r in gone.itertuples())})
    out = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    if len(out):
        total = {c: int(out[c].sum()) for c in ("n_cells", "n_same_sign", "n_positive", "n_clear_same_sign", "n_unavailable")}
        out = pd.concat([out, pd.DataFrame([{"sleeve": "ALL", **total}], columns=SUMMARY_COLUMNS)], ignore_index=True)
    for col in ("ref_n_trades", "ref_sign", "n_cells", "n_same_sign", "n_positive", "n_clear_same_sign", "n_unavailable"):
        out[col] = out[col].astype("Int64")          # whole numbers (blank for the ALL row's reference figures)
    return out


# =================================================================================================
# 2. Running the grid for one sleeve
# =================================================================================================
def _executed_dev_check(res, label: str) -> None:
    ok = res.trades[res.trades["skipped_reason"] == ""]
    if len(ok) and pd.to_datetime(ok["d1"]).max() > DEV_END_TS:
        raise RuntimeError(f"D20 violated in {label}: a trade ends after {DEV_END}")


def _cell_row(sleeve: str, cell: str, label: str, kind: str, config_run: str, trades: Optional[pd.DataFrame],
              daily: Optional[pd.DataFrame] = None, status: str = "ok", note: str = "",
              sleeves_net_path: Optional[Path] = None, check_step3: bool = False) -> dict:
    row = {c: None for c in COLUMNS}
    row.update(sleeve=sleeve, cell=cell, label=label, kind=kind, config_run=config_run, status=status, note=note)
    if status != "ok":
        row.update(n_trades=0, sign=0)
        return row
    stats = cell_stats(trades)
    row.update(stats)
    if daily is not None and len(daily):
        row["sharpe_daily"] = sharpe_ratio(daily["net_ret"].to_numpy(dtype=float))
        if check_step3:
            row["step3_check"] = step3_crosscheck(config_run, row["sharpe_daily"], stats["n_trades"], sleeves_net_path)["status"]
    if stats["n_trades"] == 0:
        row["status"], row["note"] = "no trades", (note + " no executed trades").strip()
    elif stats["n_trades"] < MIN_TRADES:
        row["flag"] = f"n<{MIN_TRADES}"
    return row


def _brief(row: dict) -> str:
    """'12 trades, mean +3.4 bp' for the progress line."""
    mean = row.get("mean_pnl_bp")
    shown = "n/a" if mean is None or mean != mean else f"{mean:+.1f}"
    return f"{row['n_trades']} trades, mean {shown} bp"


def run_sleeve_grid(backend: Backend, sleeve_cfg: str, say: Callable = print,
                    sleeves_net_path: Optional[Path] = None) -> pd.DataFrame:
    """The grid for one primary sleeve config. The reference run must succeed; any other cell that cannot
    be computed is reported with its reason instead of stopping the run."""
    cfg = backend.configs[sleeve_cfg]
    legs = backend.build_legs(cfg)
    trades = backend.build_trades(cfg, backend.md)

    def run(trade_list, legs_):
        res = backend.run_trades(trade_list, legs_, backend.prices, backend.cost_model,
                                 base_notional=backend.base_notional, sample="dev")
        _executed_dev_check(res, sleeve_cfg)
        return res

    rows, ref_res = [], None
    for cell, label, kind, arg in CELLS:
        t0 = time.time()
        try:
            if kind == "reference":
                ref_res = run(trades, legs)
                rows.append(_cell_row(sleeve_cfg, cell, label, kind, sleeve_cfg, ref_res.trades, ref_res.daily,
                                      sleeves_net_path=sleeves_net_path, check_step3=True))
            elif kind == "period":
                rows.append(_cell_row(sleeve_cfg, cell, label, kind, sleeve_cfg, period_slice(ref_res.trades, *arg),
                                      note=f"signal months {arg[0]}..{arg[1]} of the primary run"))
            elif kind == "legs":
                res = run(trades, dataclasses.replace(legs, long_basket=list(arg)))
                rows.append(_cell_row(sleeve_cfg, cell, label, kind, f"{sleeve_cfg}[long={'+'.join(arg)}]", res.trades, res.daily))
            else:                                                       # a Step 2 config "<sleeve>_<suffix>"
                name = f"{sleeve_cfg}_{arg}"
                if name not in backend.configs:
                    rows.append(_cell_row(sleeve_cfg, cell, label, kind, name, None, status="config not found",
                                          note=f"Step 2 has no config {name!r}"))
                    say(f"    {cell}: config {name} not found")
                    continue
                cfg2 = backend.configs[name]
                res = run(backend.build_trades(cfg2, backend.md), backend.build_legs(cfg2))
                rows.append(_cell_row(sleeve_cfg, cell, label, kind, name, res.trades, res.daily,
                                      sleeves_net_path=sleeves_net_path, check_step3=True))
        except Exception as exc:                                        # noqa: BLE001 -- one bad cell must not hide the others
            if kind == "reference":
                raise
            rows.append(_cell_row(sleeve_cfg, cell, label, kind, "", None, status="error",
                                  note=f"{type(exc).__name__}: {exc}"))
            say(f"    {cell}: ERROR {type(exc).__name__}: {exc}")
        else:
            say(f"    {cell}: {_brief(rows[-1])} ({time.time() - t0:.1f} s)")
    df = pd.DataFrame(rows, columns=COLUMNS)
    for col in ("mean_pnl_bp", "t_pnl", "mean_unit_bp", "t_unit", "hit_rate", "sharpe_daily"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ("n_trades", "sign"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    return apply_reference(df)


def run_c4(backend: Backend, sleeves=PRIMARY_SLEEVES, say: Callable = print,
           sleeves_net_path: Optional[Path] = None) -> tuple:
    """(cells table, summary table) for the primary sleeves."""
    parts = []
    for name in sleeves:
        say(f"  {name}:")
        parts.append(run_sleeve_grid(backend, name, say=say, sleeves_net_path=sleeves_net_path))
    cells = pd.concat(parts, ignore_index=True)
    return cells, summarize_grid(cells)


# =================================================================================================
# 3. Report
# =================================================================================================
def _f(v, nd: int = 2) -> str:
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}"


def _signword(s) -> str:
    return {1: "positive", -1: "negative", 0: "zero/undefined"}[int(s)]


def write_markdown(cells: pd.DataFrame, summary: pd.DataFrame, path: Path, seconds: float = float("nan"),
                   source: str = "free") -> Path:
    """results/conf_c4_consistency.md -- plain-English write-up built from the tables."""
    net_csv = out_paths(source)["folder"] + "/" + SLEEVES_NET_CSV.name
    per = summary[summary["sleeve"] != "ALL"].to_dict("records")
    total = summary[summary["sleeve"] == "ALL"].iloc[0] if (summary["sleeve"] == "ALL").any() else None
    L = ["# C4 -- consistency grid: sign and t of each primary sleeve across sub-periods, legs, hedges and rules "
         "(confidence pack)", "",
         "Development sample only (every trade window ends on or before " + DEV_END + "; D20); all numbers NET of costs "
         "(Step 3 primary cost model). Pre-registered in notes/ANALYSIS_PLAN.md (CONFIDENCE PACK, C4) before any backtest "
         "P&L existed; reported whatever the outcome. None of this can change the primary spec.", "",
         f"Price source: {SOURCE_LABEL[source]}.", "",
         "## Bottom line", ""]
    for r in per:
        unavailable = f" {r['n_unavailable']} cell(s) not available ({r['unavailable']})." if r["n_unavailable"] else ""
        L.append(f"- **{r['sleeve']}**: the primary spec's average net P&L per trade is {_f(r['ref_mean_pnl_bp'], 1)} bp of the base "
                 f"notional (t = {_f(r['ref_t_pnl'])}, {int(r['ref_n_trades'])} trades, {_signword(r['ref_sign'])}). "
                 f"{r['n_same_sign']} of {r['n_cells']} other cells have the same sign; {r['n_positive']} of {r['n_cells']} are "
                 f"positive; {r['n_clear_same_sign']} share the sign with |t| >= {T_SIGNIFICANT:g}.{unavailable}")
    if total is not None:
        L += ["", f"Across the three sleeves: {int(total['n_same_sign'])} of {int(total['n_cells'])} cells share the primary's sign, "
                  f"{int(total['n_positive'])} of {int(total['n_cells'])} are positive. The cells overlap heavily (sub-periods are slices "
                  "of the primary sample, MGM-only and WYNN-only are halves of its basket, and the variants re-use mostly the same trades), "
                  "so this is a description of fragility, not a count of independent confirmations and carries no p-value."]
    L += ["", "## The grid, sleeve by sleeve", ""]
    show = ["label", "config_run", "status", "n_trades", "mean_pnl_bp", "t_pnl", "mean_unit_bp", "t_unit", "sharpe_daily",
            "same_sign", "flag"]
    for sleeve, g in cells.groupby("sleeve", sort=False):
        L += [f"### {sleeve}", "", md_table(g.to_dict("records"), show, 2), ""]
    L += ["`mean_pnl_bp` / `t_pnl` = mean and t statistic of the net P&L per trade (|weight| x net return, basis points of the base "
          "notional); the sign and `same_sign` use these. `mean_unit_bp` / `t_unit` = the same per unit of weight (Step 4's mean "
          "trade and trade t-stat). `sharpe_daily` = the cell's own daily net Sharpe (blank for the two sub-period cells). "
          "`same_sign` is blank for the reference row and for cells that are unavailable or have no trades. `flag` n<10 = too few "
          "trades to read the t statistic.", "",
          "## Counts", "", md_table(summary.to_dict("records"), SUMMARY_COLUMNS[:-1], 2), "",
          "## Caveats", "",
          "- **Not independent.** See above: the count of same-sign cells describes robustness, it is not a test.",
          f"- **Few trades in the slices.** Each sub-period holds a fraction of the {count_range(r['ref_n_trades'] for r in per)} trades; "
          "rows flagged n<10 should not be read for their t statistic (results/conf_c5_power.md).",
          "- **Same weights, different legs.** MGM-only and WYNN-only reuse the primary signal weights and hedge; the hedge "
          "and rule cells are the Step 2 configs of the same name, re-run through the engine here with Step 3's cost model.",
          "- **Config cells** are Step 2 configs `<sleeve>_<suffix>`; a missing config is reported as such and excluded from the counts.", ""]
    checked = cells[cells["step3_check"].notna()]
    if len(checked):
        L += ["## Integrity check against Step 3", "",
              md_table(checked.to_dict("records"), ["sleeve", "config_run", "n_trades", "sharpe_daily", "step3_check"], 4), "",
              f"`step3_check` compares each re-run cell with its row in {net_csv} (cost_variant = net): "
              "same trade count and net Sharpe, or 'not checked' if the file or row is absent.", ""]
    read = ("Step 2's sleeve configs and trade builders (`src/step2_sleeves.py`), the real engine and price store, Step 3's primary "
            "cost model (`src/step3_costs.default_cost_model`), `data/model_data.csv` (development months only) and "
            f"`{net_csv}` for the integrity check. Price source: {SOURCE_LABEL[source]}. No 2025+ signal, trade or price is used.")
    if seconds == seconds:
        read += f" Compute: {seconds:.0f} s."
    L += ["## Methods and citations (accessed 2026-10-03)", "",
          "- Robustness grids in the spirit of specification-curve and multiverse analysis: Simonsohn, U., Simmons, J.P. & Nelson, "
          "L.D. (2020), \"Specification curve analysis,\" *Nature Human Behaviour* 4, 1208-1214, "
          "https://doi.org/10.1038/s41562-020-0912-z; Steegen, S., Tuerlinckx, F., Gelman, A. & Vanpaemel, W. (2016), \"Increasing "
          "transparency through a multiverse analysis,\" *Perspectives on Psychological Science* 11(5), 702-712, "
          "https://doi.org/10.1177/1745691616658637.",
          "- t statistic of a mean: mean / (sd / sqrt(n)), ddof = 1, as in `src/lib/metrics.summarize`.", "",
          "## What was read", "", read, ""]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path


def _log_rows(summary: pd.DataFrame, log_run_fn: Callable, source: str = "free") -> int:
    """One runs.csv row per sleeve. No Sharpe value is logged (a confidence check is not a strategy trial)."""
    n = 0
    for r in summary[summary["sleeve"] != "ALL"].to_dict("records"):
        log_run_fn(step="confidence", sleeve=r["sleeve"], variant=f"c4_consistency_{r['sleeve']}",
                   params={"cells": [c[0] for c in CELLS], "min_trades": MIN_TRADES, "t_clear": T_SIGNIFICANT, "exec_source": source},
                   sample="dev", metrics={"n_trades": int(r["ref_n_trades"])}, primary=False,
                   notes=(f"C4 consistency grid ({r['sleeve']}): {r['n_same_sign']} of {r['n_cells']} cells share the primary's sign "
                          f"(primary mean net P&L {r['ref_mean_pnl_bp']:.1f} bp/trade, t {r['ref_t_pnl']:.2f}); {r['n_positive']} positive; "
                          f"{r['n_unavailable']} unavailable; {source} prices. See results/{OUT_MD.stem}{out_paths(source)['suffix']}.md."))
        n += 1
    return n


def main(argv=None, *, backend: Optional[Backend] = None, out_dir: Optional[Path] = None,
         results_dir: Optional[Path] = None, log_run_fn: Optional[Callable] = None,
         sleeves_net_path: Optional[Path] = None) -> Optional[tuple]:
    parser = argparse.ArgumentParser(description="C4: consistency grid for the primary sleeves.")
    parser.add_argument("--dry-run", action="store_true", help="list the grid; run nothing")
    parser.add_argument("--no-log", action="store_true", help="do not append rows to results/runs.csv")
    parser.add_argument("--source", choices=("free", "databento"), default="free",
                        help="price source: free daily opens (headline, default) or Databento minute fills")
    args = parser.parse_args(argv)
    paths = out_paths(args.source)
    md_name = f"{OUT_MD.stem}{paths['suffix']}.md"

    if args.dry_run:
        n_cfg = sum(1 for c in CELLS if c[2] == "config")
        n_legs = sum(1 for c in CELLS if c[2] == "legs")
        print(f"C4 plan: sleeves {', '.join(PRIMARY_SLEEVES)}; cells (net of costs, development sample only):")
        for cell, label, kind, arg in CELLS:
            if kind == "period":
                extra = f" months {arg[0]}..{arg[1]}"
            elif kind == "legs":
                extra = f" long basket {'+'.join(arg)}"
            elif kind == "config":
                extra = f" Step 2 config <sleeve>_{arg}"
            else:
                extra = ""
            print(f"  {cell:26s} {label} [{kind}{extra}]")
        print(f"  engine runs: {len(PRIMARY_SLEEVES) * (1 + n_legs + n_cfg)} (1 reference + {n_legs} leg cells + {n_cfg} config cells per sleeve); "
              f"the two period cells slice the reference run.\n  outputs: {paths['tables'] / OUT_CSV.name}, "
              f"{paths['tables'] / OUT_SUMMARY_CSV.name}, {RESULTS / md_name}")
        return None

    t0 = time.time()
    backend = backend if backend is not None else default_backend(args.source)
    print("C4 consistency grid -- development sample only ...")
    cells, summary = run_c4(backend, sleeves_net_path=sleeves_net_path if sleeves_net_path is not None else paths["sleeves_net"])
    out_dir = Path(out_dir) if out_dir is not None else paths["tables"]
    results_dir = Path(results_dir) if results_dir is not None else RESULTS
    out_dir.mkdir(parents=True, exist_ok=True)
    cells.to_csv(out_dir / OUT_CSV.name, index=False)
    summary.to_csv(out_dir / OUT_SUMMARY_CSV.name, index=False)
    md_path = write_markdown(cells, summary, results_dir / md_name, seconds=time.time() - t0, source=args.source)
    print(f"Wrote {out_dir / OUT_CSV.name}\nWrote {out_dir / OUT_SUMMARY_CSV.name}\nWrote {md_path}")
    if not args.no_log:
        if log_run_fn is None:
            from src.lib.runlog import log_run as log_run_fn
        print(f"Logged {_log_rows(summary, log_run_fn, args.source)} rows to results/runs.csv (step=confidence).")
    print(f"Done in {time.time() - t0:.0f} s.")
    return cells, summary


if __name__ == "__main__":
    main()
