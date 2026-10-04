# does the bot's trade list (extended wall) equal the one-time holdout's primary trade lists?
import os
os.environ["RUN_HOLDOUT"] = "1"
import src
import pandas as pd
from src.lib import sleeves
from src.bot import strategy as st
from src import step8_holdout as h8
with st.extended_wall("2026-09-30"):
    md = sleeves.load_model_data()
    bot = st.build_trades(md)
print("model months", md["month"].min(), md["month"].max())
hold, dev, skips = h8.holdout_trades()
def key(t): return (t.sleeve, t.signal_month, str(t.info_ts), round(t.weight, 12), str(t.exit_rule))
bk = sorted(key(t) for t in bot)
hk = sorted(key(t) for k in h8.PRIMARY for t in hold[k] + dev[k])
print(len(bk), len(hk), bk == hk)
if bk != hk:
    sb, sh = set(bk), set(hk)
    print("only bot", sorted(sb - sh)[:8]); print("only h8", sorted(sh - sb)[:8])
print("holdout trades", {k: len(hold[k]) for k in hold})
ho = [t for t in bot if pd.Timestamp(t.meta["exit_session"]) > pd.Timestamp("2024-12-31")]
print("bot trades with exit after 2024:", len(ho), pd.Timestamp(min(t.meta['entry_session'] for t in ho)).date(), max(pd.Timestamp(t.meta['exit_session']) for t in ho).date())
