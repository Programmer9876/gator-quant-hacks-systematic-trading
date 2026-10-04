"""
runlog.py -- append-only experiment log.

Every variant tried (the primary spec and every robustness check) gets one row in
results/runs.csv via log_run(). Rows are only ever appended, never edited or deleted, so the
file is a full paper trail of everything tried (HANDOFF.md ground rule #2).
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

import pandas as pd

from src.config import RUNS_CSV

COLUMNS = [
    "run_id", "timestamp_utc", "step", "sleeve", "variant", "primary", "sample",
    "params_json", "n_trades", "sharpe", "max_drawdown", "calmar", "hit_rate",
    "mean_trade_gross", "mean_trade_net", "trade_t_stat", "ann_return", "ann_vol", "notes",
]


def log_run(step, sleeve, variant, params: dict, sample, metrics: dict, notes: str = "", primary: bool = False) -> str:
    """
    Append one row to results/runs.csv, creating the file with a header if it doesn't exist yet.
    `metrics` is whatever dict the caller already computed (typically via
    src.lib.metrics.summarize(), called once on gross trade returns and once on net, then merged
    into one dict with keys mean_trade_gross/mean_trade_net) -- any of the columns above missing
    from it are written blank. Returns the new row's run_id.
    """
    run_id = uuid.uuid4().hex[:12]
    row = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "step": step,
        "sleeve": sleeve,
        "variant": variant,
        "primary": bool(primary),
        "sample": sample,
        "params_json": json.dumps(params, default=str),
        "n_trades": metrics.get("n_trades", ""),
        "sharpe": metrics.get("sharpe", ""),
        "max_drawdown": metrics.get("max_drawdown", ""),
        "calmar": metrics.get("calmar", ""),
        "hit_rate": metrics.get("hit_rate", ""),
        "mean_trade_gross": metrics.get("mean_trade_gross", ""),
        "mean_trade_net": metrics.get("mean_trade_net", ""),
        "trade_t_stat": metrics.get("trade_t_stat", ""),
        "ann_return": metrics.get("ann_return", ""),
        "ann_vol": metrics.get("ann_vol", ""),
        "notes": notes,
    }
    RUNS_CSV.parent.mkdir(parents=True, exist_ok=True)
    write_header = not RUNS_CSV.exists()
    pd.DataFrame([row], columns=COLUMNS).to_csv(RUNS_CSV, mode="a", header=write_header, index=False)
    return run_id
