# Cross-check: the bot's v1 trade list on the 42 holdout trades, engine with DAILY-OPEN fills (no minute bars) vs minute-bar fills.
import os
os.environ["RUN_HOLDOUT"] = "1"
import src
import pandas as pd
from src.lib.prices import PriceStore
from src.lib.engine import run_trades
from src.bot import run_bot
from src.bot.strategy import DEFAULT_LEGS, build_trades, extended_wall

md = run_bot.load_model_data_for("2026-09-30")
with extended_wall("2026-09-30"):
    trades = build_trades(md)
costs = run_bot.default_costs()
for name, prices in (("daily-open fills", PriceStore(minute={})), ("1-minute fills", PriceStore())):
    res = run_trades(trades, DEFAULT_LEGS, prices, costs, base_notional=1_000_000.0, sample="holdout")
    t = res.trades
    ex = t[(t["skipped_reason"] == "") & t["d0"].notna()]
    pnl = ex["net_ret"] * ex["weight"].abs() * 1e6
    print(name, "trades", len(ex), "net $", round(pnl.sum()), ex.assign(p=pnl).groupby("sleeve")["p"].sum().round(0).to_dict())
