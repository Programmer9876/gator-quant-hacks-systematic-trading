"""Re-run the default one-month runs and compare byte-for-byte with reference_default.pkl (made BEFORE the edit)."""
import src  # noqa
import pickle, sys
import numpy as np, pandas as pd
from src.mft import backtest as bt
ref = pickle.load(open(sys.argv[1], "rb"))
mkt = bt.Market("2024-03-01", "2024-03-29")
ok = True
for variant, params in (("hedged", None), ("unhedged", {"theta": 0.25, "k_stop": 1.5, "tier": 0.02, "part_cap": 0.02})):
    r = ref[variant]
    res = bt.run(mkt, bt.load_prepared(variant), params, variant)
    ac = bt.account(mkt, res)
    sm = bt.summarize(mkt, res, ac)
    same = (res["fills"] == r["fills"] and res["unfilled"] == r["unfilled"] and res["skipped_steps"] == r["skipped"]
            and all(np.array_equal(res["diag"][k], r["diag"][k], equal_nan=True) for k in r["diag"])
            and set(res["diag"]) == set(r["diag"])
            and ac["daily"].equals(r["daily"]) and np.array_equal(ac["equity_min"], r["equity_min"])
            and pickle.dumps(sm) == pickle.dumps(r["summary"]))
    print(variant, "identical" if same else "DIFFERENT", len(res["fills"]))
    ok &= same
sys.exit(0 if ok else 1)
