# Where does the bot pay more/less in fees than the per-trade ledger? (2025-26 window) -- by date
import os
os.environ["RUN_HOLDOUT"] = "1"
import src
import pandas as pd
from src.lib.prices import PriceStore
from src.lib.engine import run_trades
from src.lib.ledger import build_ledger
from src.bot import run_bot
from src.bot.strategy import DEFAULT_LEGS, build_trades, extended_wall

md = run_bot.load_model_data_for("2026-09-30")
with extended_wall("2026-09-30"):
    trades = build_trades(md)
prices, costs = PriceStore(), run_bot.default_costs()
res = run_trades(trades, DEFAULT_LEGS, prices, costs, base_notional=1_000_000.0, sample="all")
fills, _p, _a = build_ledger(res, DEFAULT_LEGS, prices, costs)
fills["d"] = fills["ts"].apply(run_bot._to_date)
led = fills[fills["d"] >= "2025-01-02"].groupby("d")["fee_total"].sum()
bot = pd.read_csv("results/bot/replay_2025_26/paper_ledger_fills.csv")
bot["d"] = pd.to_datetime(bot["ts"].str[:10])
b = bot.groupby("d")["fee_total"].sum()
df = pd.concat([led.rename("ledger"), b.rename("bot")], axis=1).fillna(0)
df["bot_minus_ledger"] = df["bot"] - df["ledger"]
print(df.sum().round(0).to_dict())
print(df.sort_values("bot_minus_ledger", ascending=False).head(8).round(0))
print(df.sort_values("bot_minus_ledger").head(4).round(0))
