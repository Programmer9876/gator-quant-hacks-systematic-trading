"""
build_lists.py -- POST-HOLDOUT EXPLORATORY (exec_redo). Write ONE tidy trade list per sleeve and sample, to be used by Rule X.

Nothing here makes a signal. It only COPIES planned trades (signal month, information time, weight, entry session, exit session):
  * in-sample A / B_live / C20   : results/tables/trades_<sleeve>.csv  (the saved lists the project reported; d0 = entry session, d1 = exit session)
  * holdout   A / B_live / C20   : the holdout planned lists were never saved to disk, so they are rebuilt with the project's OWN frozen
                                   builder (src.step8_holdout.holdout_trades) - read only, no change to src/.  The in-sample part of that
                                   rebuild is compared with the saved in-sample lists as a check (must match exactly, else nothing is written).
  * weekly jets (3 timings)      : sandbox/weekly_jets/trades_{dev,holdout}_<timing>_skip_2020-03_2021-11_z_40bp.csv  (entry, exit, weight),
                                   without the rows marked skipped (not traded: held in the COVID window).  weekly_official waits for the FAA
                                   releases; weekly_live and weekly_cons30 need a live feed, not tradable with the public data (weekly.py).
The exit kind ('close' = exit at that session's close, 'open' = D48 forced exit at that session's open) is read from the Trade objects.
Output: sandbox/exec_redo/lists/planned_<sleeve>_<sample>.csv with columns
  sleeve, sample, key, info_ts, d0, d1, weight, exit_kind
and lists/made_from.txt, by which src/mft/events.py notices that the lists are older than the data.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2])); import src  # noqa: E401,F401
import os
os.environ["RUN_HOLDOUT"] = "1"           # lets the project's builder run the 2025+ months; this process only READS and copies
from pathlib import Path

import pandas as pd

from src.config import RESULTS, ROOT
from src.mft import events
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
    made_from = events.lists_stamp()                           # taken before the data are read
    hold, dev_part, _ = h8.holdout_trades()                    # holdout lists + the in-sample part of the same rebuild
    md = None
    cfgs = h8.primary_configs()
    lists = {}                                                 # file name -> list; written at the end, when every check has passed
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
        if not ok:
            raise SystemExit(f"{k}: the rebuilt in-sample trades are not the saved ones (results/tables/trades_{k}.csv): nothing was written. "
                             "Bring the saved list and the sleeve code to the same state first.")
        ins = saved[["signal_month", "info_ts", "d0", "d1", "weight"]].rename(columns={"signal_month": "key"})
        ins = ins.merge(built_dev[["key", "exit_kind"]], on="key", how="left")
        if ins["exit_kind"].isna().any():
            raise SystemExit(f"{k}: no exit kind for {ins.loc[ins['exit_kind'].isna(), 'key'].tolist()}: nothing was written")
        ins.insert(0, "sample", "insample"); ins.insert(0, "sleeve", k)
        lists[f"planned_{k}_insample.csv"] = ins
        ho = trade_rows(hold[k], k, "holdout")
        lists[f"planned_{k}_holdout.csv"] = ho
        print(f"   holdout planned trades: {len(ho)}  (exit kinds {ho['exit_kind'].value_counts().to_dict()})")
    # weekly jets: the saved trade lists (entry/exit are session dates; exit at that session's close)
    for timing in ("official", "live", "cons30"):
        for sample, tag in (("insample", "dev"), ("holdout", "holdout")):
            w = pd.read_csv(WEEKLY / f"trades_{tag}_{timing}_skip_2020-03_2021-11_z_40bp.csv")
            w = w[~w["skipped"]]
            out = pd.DataFrame({"sleeve": f"weekly_{timing}", "sample": sample, "key": w["week"], "info_ts": "", "d0": w["entry"], "d1": w["exit"],
                                "weight": w["weight"], "exit_kind": "close"})
            lists[f"planned_weekly_{timing}_{sample}.csv"] = out
            print(f"weekly_{timing} {sample}: {len(out)} trades")
    events.LISTS_FROM.unlink(missing_ok=True)
    for name, df in lists.items():
        df.to_csv(OUT / name, index=False)
    events.LISTS_FROM.write_text(made_from, encoding="utf-8")   # last: src/mft/events.py uses the lists only with it


if __name__ == "__main__":
    main()
