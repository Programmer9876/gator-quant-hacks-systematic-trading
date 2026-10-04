# Source ablation of the chosen v2 configuration (descriptive sensitivity; nothing is selected from it).
# Reads project code and data, writes only to the scratchpad.
import src  # noqa: F401  (memory guard first)
import json, sys, time
import pandas as pd
from src.mft import backtest as bt, events as E
from src.bot import inventory as inv

PARAMS = {"tier": 0.02, "part_cap": 0.02, "theta": 0.0, "k_stop": 1.5}   # chosen config c072 (unhedged)
SETS = {
    "all_four": ["A", "B_live", "C20", "weekly"],
    "no_weekly": ["A", "B_live", "C20"],
    "weekly_only": ["weekly"],
    "A_only": ["A"], "B_live_only": ["B_live"], "C20_only": ["C20"],
}
mk = {"dev": bt.Market(*bt.DEV), "test": bt.Market(*bt.TEST)}
rows = []
for name, srcs in SETS.items():
    ev = E.load_events(variant="unhedged", sources=srcs)
    prep = inv.prepare_events(ev)
    for per in ("dev", "test"):
        t0 = time.time()
        res = bt.run(mk[per], prep, PARAMS, "unhedged")
        sm = bt.summarize(mk[per], res, bt.account(mk[per], res))
        rows.append(dict(name=name, period=per, sharpe_net=sm["sharpe_net"], sharpe_gross=sm["sharpe_before_costs"],
                         net_pnl=sm["net_pnl"], pnl_gross=sm["pnl_before_costs"], costs=sm["trade_costs"],
                         fills=sm["fills"], max_dd=sm["max_dd_usd"], avg_gross=sm["avg_gross"]))
        print(name, per, round(rows[-1]["sharpe_net"], 3), round(rows[-1]["net_pnl"]), f"{time.time()-t0:.0f}s", flush=True)
out = pd.DataFrame(rows)
out.to_csv(sys.argv[1], index=False)
print(out.to_string())
