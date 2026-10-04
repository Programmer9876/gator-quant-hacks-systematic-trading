# Facts for docs/DEMO.md and results/bot/README.md, read from the replay output folders (nothing is recomputed from prices).
import json
import sys
import pandas as pd

folder = sys.argv[1]
fills = pd.read_csv(f"{folder}/paper_ledger_fills.csv")
acct = pd.read_csv(f"{folder}/paper_ledger_account.csv", parse_dates=["date"])
trades = pd.read_csv(f"{folder}/replay_trades.csv")
summ = json.load(open(f"{folder}/replay_summary.json"))
k = summ["kpis"]
print("window", summ["window"], "sessions", k["sessions"], "net_pnl", round(k["net_pnl"]), "ret", round(100 * k["return_on_start_capital"], 2))
print("trading", round(k["trading_pnl_before_costs"]), "fees", round(k["fees_total"]), "comm", round(k["fees_commission"]),
      "spread", round(k["fees_spread"]), "impact", round(k["fees_impact"]), "borrow", round(k["borrow_cost"]), "div", round(k["dividends"]))
print("maxdd", round(100 * k["max_drawdown"], 3), round(k["max_drawdown_dollars"]), "peak gross x", round(k["peak_gross_x_base"], 2),
      "days>limit", k["days_over_gross_limit"], "avg gross when invested", round(k["avg_gross_x_base_when_invested"], 2),
      "days invested", k["days_invested"], "sharpe", round(k["sharpe_daily_annualized"], 2))
print("net fills", len(fills), fills["liquidity_source"].value_counts().to_dict())
fills["date"] = pd.to_datetime(fills["ts"].str[:10])
print("fill days", fills["date"].nunique())
# per symbol fee in bp of notional
g = fills.groupby("symbol").agg(n=("shares", "size"), notional=("notional", lambda x: x.abs().sum()), fee=("fee_total", "sum"),
                                impact=("fee_impact", "sum"), spread=("fee_spread", "sum"))
g["fee_bp"] = 1e4 * g["fee"] / g["notional"]
g["impact_bp"] = 1e4 * g["impact"] / g["notional"]
print(g.round(2))
# trades by sleeve
print("signals", trades.groupby("sleeve").size().to_dict(), "engine status", trades["engine_status"].value_counts().to_dict())
# gross exposure
a = acct.set_index("date")
over = a[a["gross_exposure"] > 4e6 + 1e-6]
print("sessions over 4x:", len(over))
if len(over):
    # runs of consecutive over-limit sessions
    idx = list(over.index)
    runs, start, prev = [], idx[0], idx[0]
    sess = list(a.index)
    for d in idx[1:]:
        if sess.index(d) != sess.index(prev) + 1:
            runs.append((start, prev)); start = d
        prev = d
    runs.append((start, prev))
    for s, e in runs:
        print("  over-limit run", s.date(), e.date(), "peak x", round(a.loc[s:e, "gross_exposure"].max() / 1e6, 2))
peak = a["gross_exposure"].idxmax()
print("peak gross day", peak.date(), round(a.loc[peak, "gross_exposure"] / 1e6, 2))
dd = a["drawdown"].idxmin()
print("max drawdown day", dd.date(), round(100 * a.loc[dd, "drawdown"], 2), "equity", round(a.loc[dd, "equity"]))
daily = a["equity"].diff().fillna(a["equity"].iloc[0] - 1e7)
print("worst day", daily.idxmin().date(), round(daily.min()), "best day", daily.idxmax().date(), round(daily.max()))
print("flat from", a[a["gross_exposure"] > 0].index.max().date())
print("bridge")
for r in summ["bridge"]:
    print("  ", r["line"], round(r["backtest_ledger"]), round(r["bot_replay"]), round(r["bot_minus_ledger"]))
rc = summ["reconciliation"]
print("engine window", round(rc["engine_net_pnl_window"]), "ledger window", round(rc["ledger_net_pnl_window"]), "bot", round(rc["bot_net_pnl"]))
for name in ("trades_closed_in_window", "all_dev_trades"):
    t = rc[name]
    print(name, {kk: (round(v, 2) if isinstance(v, float) else v) for kk, v in t.items()})
print("checks", rc["checks"])
print("fills match", summ["fills_match"], "bot fills", summ["n_replay_fills"], "ledger fills", summ["n_backtest_fills"], "gap", summ["netting_aware_pnl_gap"])
print("carried_in", summ["carried_in"])
# busiest day in terms of orders and gross
busy = fills.groupby("date")["notional"].apply(lambda x: x.abs().sum()).idxmax()
print("busiest fills day", busy.date())
