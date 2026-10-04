"""Pre-edit reference of default one-month runs (hedged + unhedged) of src/mft/backtest.py -> reference_default.pkl"""
import src  # noqa
import pickle, sys, time
import numpy as np
from src.mft import backtest as bt
out = sys.argv[1]
ref = {}
t0 = time.time()
mkt = bt.Market("2024-03-01", "2024-03-29")
for variant, params in (("hedged", None), ("unhedged", {"theta": 0.25, "k_stop": 1.5, "tier": 0.02, "part_cap": 0.02})):
    prep = bt.load_prepared(variant)
    res = bt.run(mkt, prep, params, variant)
    ac = bt.account(mkt, res)
    sm = bt.summarize(mkt, res, ac)
    ref[variant] = {"fills": res["fills"], "unfilled": res["unfilled"], "skipped": res["skipped_steps"],
                    "diag": res["diag"], "daily": ac["daily"], "equity_min": ac["equity_min"], "summary": sm}
    print(variant, len(res["fills"]), sm["net_pnl"])
with open(out, "wb") as f:
    pickle.dump(ref, f)
print("done", time.time() - t0)
