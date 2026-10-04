import src
import pandas as pd, numpy as np
from src.lib.sleeves import load_model_data
from src.lib.prices import PriceStore
from src.lib.engine import run_trades
from src.bot import run_bot, replay_report as RR
from src.bot.strategy import DEFAULT_LEGS, build_trades
md = load_model_data(); prices = PriceStore(); costs = run_bot.default_costs()
trades = build_trades(md)
res = run_trades(trades, DEFAULT_LEGS, prices, costs, base_notional=1_000_000.0, sample="dev")
t = res.trades
print(t.columns.tolist())
ex = t[(t["skipped_reason"] == "") & t["d0"].notna() & (t["weight"] != 0)].reset_index(drop=True)
legs_df = RR.decompose_ledger_vs_engine(res, DEFAULT_LEGS, prices, costs, 1_000_000.0, pd.read_csv("data/corporate_actions.csv") if False else __import__("src.lib.ledger",fromlist=["x"]).load_corporate_actions())
eng = (ex["net_ret"] * ex["weight"].abs() * 1e6)
per = legs_df.groupby("trade_id")["engine_net"].sum().reindex(range(1, len(ex)+1))
d = (per.to_numpy() - eng.to_numpy())
ex["diff"] = d
ex["eng"] = eng
ex["per"] = per.to_numpy()
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
bad = ex[np.abs(ex["diff"]) > 1e-3]
print(len(ex), len(bad))
print(bad[["sleeve","signal_month","d0","d1","weight","net_ret","eng","per","diff"]].head(30))
