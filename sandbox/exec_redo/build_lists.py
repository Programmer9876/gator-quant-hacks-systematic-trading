"""
build_lists.py -- POST-HOLDOUT EXPLORATORY (exec_redo). Write ONE tidy trade list per sleeve and sample, to be used by Rule X.

Nothing here makes a signal. It only COPIES planned trades (signal month, information time, weight, entry session, exit session):
  * in-sample A / B_live / C20   : results/tables/trades_<sleeve>.csv  (the saved lists the project reported; d0 = entry session, d1 = exit session)
  * holdout   A / B_live / C20   : the holdout planned lists were never saved to disk, so they are rebuilt with the project's OWN frozen
                                   builder (src.step8_holdout.holdout_trades) - read only, no change to src/.  The in-sample part of that
                                   rebuild is compared with the saved in-sample lists as a check (must match exactly).
  * weekly jets (live, cons30)   : sandbox/weekly_jets/trades_{dev,holdout}_<timing>_skip_2020-03_2021-11_z_40bp.csv  (entry, exit, weight)
The exit kind ('close' = exit at that session's close, 'open' = D48 forced exit at that session's open) is read from the Trade objects.
Output: sandbox/exec_redo/lists/planned_<sleeve>_<sample>.csv with columns
  sleeve, sample, key, info_ts, d0, d1, weight, exit_kind
"""
import sys; sys.path.insert(0, r'C:/Users/ftc16/Downloads/backtesting for casino jets'); import src  # noqa: E401,F401
import os
os.environ["RUN_HOLDOUT"] = "1"           # lets the project's builder run the 2025+ months; this process only READS and copies
from pathlib import Path

import pandas as pd

from src.config import RESULTS, ROOT
from src import step8_holdout as h8
from src import step2_sleeves as s2

OUT = ROOT / "sandbox" / "exec_redo" / "lists"
WEEKLY = ROOT / "sandbox" / "weekly_jets"


def trade_rows(trades, sleeve, sample):
    rows = []
    for t in trades:
        rows.append(dict(sleeve=sleeve, sample=sample, key=t.signal_month, info_ts=str(t.info_ts), d0=str(t.meta["entry_session"])[:10],
                         d1=str(t.meta["exit_session"])[:10], weight=float(t.weight), exit_kind="open" if t.exit_rule[0] == "open_on" else "close"))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hold, dev_part, _ = h8.holdout_trades()                    # holdout lists + the in-sample part of the same rebuild
    md = None
    cfgs = h8.primary_configs()
    for k in h8.PRIMARY:
        # in-sample: saved list from Steps 2-4 (d0/d1 already resolved by the engine); exit kind from the builder's Trade objects
        saved = pd.read_csv(RESULTS / "tables" / f"trades_{k}.csv")
        built_dev = trade_rows(dev_part[k], k, "insample")
        # check: the rebuild's in-sample part must equal the saved list (same signal months and weights)
        a = saved[["signal_month", "weight"]].reset_index(drop=True)
        b = built_dev[["key", "weight"]].rename(columns={"key": "signal_month"}).reset_index(drop=True)
        merged = a.merge(b, on="signal_month", how="outer", suffixes=("_saved", "_rebuilt"), indicator=True)
        both = merged[merged["_merge"] == "both"]
        ok = len(both) == len(a) == len(b) and ((both["weight_saved"] - both["weight_rebuilt"]).abs() < 1e-9).all()
        print(f"{k}: saved in-sample {len(a)}, rebuilt in-sample part {len(b)}, identical = {ok}")
        ins = saved[["signal_month", "info_ts", "d0", "d1", "weight"]].rename(columns={"signal_month": "key"})
        ins = ins.merge(built_dev[["key", "exit_kind"]], on="key", how="left")
        ins["exit_kind"] = ins["exit_kind"].fillna("close")
        ins.insert(0, "sample", "insample"); ins.insert(0, "sleeve", k)
        ins.to_csv(OUT / f"planned_{k}_insample.csv", index=False)
        ho = trade_rows(hold[k], k, "holdout")
        ho.to_csv(OUT / f"planned_{k}_holdout.csv", index=False)
        print(f"   holdout planned trades: {len(ho)}  (exit kinds {ho['exit_kind'].value_counts().to_dict()})")
    # weekly jets: the saved trade lists (entry/exit are session dates; exit at that session's close)
    for timing in ("live", "cons30"):
        for sample, tag in (("insample", "dev"), ("holdout", "holdout")):
            w = pd.read_csv(WEEKLY / f"trades_{tag}_{timing}_skip_2020-03_2021-11_z_40bp.csv")
            out = pd.DataFrame({"sleeve": f"weekly_{timing}", "sample": sample, "key": w["week"], "info_ts": "", "d0": w["entry"], "d1": w["exit"],
                                "weight": w["weight"], "exit_kind": "close"})
            out.to_csv(OUT / f"planned_weekly_{timing}_{sample}.csv", index=False)
            print(f"weekly_{timing} {sample}: {len(out)} trades")


if __name__ == "__main__":
    main()
