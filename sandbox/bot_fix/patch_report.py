# One-off patch script (bot_fix): edits src/bot/replay_report.py for D48 open exits and the strategy label.
p = "src/bot/replay_report.py"
s = open(p, encoding="utf-8").read()


def sub(old, new, count=1):
    global s
    assert old in s, old[:80]
    s = s.replace(old, new, count)


# ---- imports + label helpers
sub("""from src.lib.ledger import (
    FILLS_COLUMNS, _active_symbols, _dividend_events_for_leg, _to_date, leg_fee_breakdown, leg_notionals,
)
""", """from src.config import DEV_END
from src.lib.ledger import (
    FILLS_COLUMNS, _active_symbols, _dividend_events_for_leg, _to_date, leg_fee_breakdown, leg_notionals,
)
""")
sub('''# =================================================================================================
# small formatting helpers
# =================================================================================================
''', '''# What a strategy label means in the reports. v1 = the pre-registered strategy (owner, 2026-10-03): its 2016-2024
# development sample and its one-time 2025-26 holdout were fixed before any result was seen.
LABELS = {"v1": "v1 = the pre-registered strategy (sleeves A, B_live, C20; $1M base per side; rules frozen before the holdout)"}


def label_text(label: str) -> str:
    return LABELS.get(label, str(label))


def is_holdout_window(end) -> bool:
    """True when the window runs past the development sample (2024-12-31), i.e. into the 2025-26 holdout."""
    return pd.Timestamp(end).normalize() > pd.Timestamp(DEV_END)


# =================================================================================================
# small formatting helpers
# =================================================================================================
''')

# ---- header_text
sub('''def header_text(start, end, n_sessions: int, start_capital: float, base_notional: float, costs, limits) -> str:
    spreads = ", ".join(f"{k} {v:.2f} bp" for k, v in sorted(costs.half_spread_bps.items())) or "none measured"
    return "\\n".join([
        "BOT REPLAY - DAILY REPORT  (development sample only; real prices, fills, fees, positions and P&L)",''',
    '''def header_text(start, end, n_sessions: int, start_capital: float, base_notional: float, costs, limits,
                label: str = "v1") -> str:
    spreads = ", ".join(f"{k} {v:.2f} bp" for k, v in sorted(costs.half_spread_bps.items())) or "none measured"
    sample = ("2025-26 holdout window: the frozen rules, nothing tuned on it" if is_holdout_window(end)
              else "development sample only")
    return "\\n".join([
        f"BOT REPLAY - DAILY REPORT  ({sample}; real prices, fills, fees, positions and P&L)",
        f"Strategy {label_text(label)}",''')

# ---- decompose with open exits
sub('''def decompose_ledger_vs_engine(result, legs, prices, costs, base_notional: float,
                               corp_actions: pd.DataFrame) -> pd.DataFrame:''',
    '''def decompose_ledger_vs_engine(result, legs, prices, costs, base_notional: float,
                               corp_actions: pd.DataFrame, open_exit_keys=None) -> pd.DataFrame:''')
sub('''    This is an algebraic identity; `unexplained` (should be ~1e-9) proves the three parts were computed
    from the same legs. The independent checks are in `reconcile_checks`.
    """''', '''    This is an algebraic identity; `unexplained` (should be ~1e-9) proves the three parts were computed
    from the same legs. The independent checks are in `reconcile_checks`.

    D48 forced exits (`open_exit_keys` = {(sleeve, signal_month, info_ts)} of the trades whose exit rule is
    ("open_on", day)): the engine closes them at the OPEN of d1, so its growth is
    close(d0)/P0 x adj_open(d1)/adj_close(d0); the ledger (src.lib.ledger, frozen) still books the CLOSE of d1.
    That exit-timing difference lands in `part_dividend_method` (the price method), so the identity holds.
    """
    open_exit_keys = open_exit_keys or set()''')
sub('''        days_held = (d1 - d0).days
        for sym in active_basket + active_hedge:
            n = float(notional[sym])
            p0, _ts, _src = prices.entry_price(sym, row["info_ts"])
            s = int(n / p0)                       # 0 shares = a leg too small to trade: no ledger fill at all
            p1 = float(prices.close(sym, d1))
            growth = (prices.close(sym, d0) / p0) * (prices.adj_close(sym, d1) / prices.adj_close(sym, d0))''',
    '''        days_held = (d1 - d0).days
        open_exit = (row["sleeve"], row["signal_month"], pd.Timestamp(row["info_ts"])) in open_exit_keys
        for sym in active_basket + active_hedge:
            n = float(notional[sym])
            p0, _ts, _src = prices.entry_price(sym, row["info_ts"])
            s = int(n / p0)                       # 0 shares = a leg too small to trade: no ledger fill at all
            p1 = float(prices.close(sym, d1))
            exit_adj = prices.adj_open(sym, d1) if open_exit else prices.adj_close(sym, d1)   # D48: engine exits at the open
            growth = (prices.close(sym, d0) / p0) * (exit_adj / prices.adj_close(sym, d0))''')

# ---- write_all: pass keys, label
sub('''    legs_all = decompose_ledger_vs_engine(art["result"], art["legs"], art["prices"], art["costs"], base, art["corp_actions"])''',
    '''    label = art.get("label", "v1")
    open_keys = {(t.sleeve, t.signal_month, pd.Timestamp(t.info_ts)) for t in art.get("trades", []) if t.exit_rule[0] == "open_on"}
    legs_all = decompose_ledger_vs_engine(art["result"], art["legs"], art["prices"], art["costs"], base, art["corp_actions"],
                                          open_exit_keys=open_keys)''')
sub('''    header = header_text(first, last, len(sessions), kpi["start_capital"], base, art["costs"], art["limits"])''',
    '''    header = header_text(first, last, len(sessions), kpi["start_capital"], base, art["costs"], art["limits"], label)''')
sub('''        k("Window", f"{_date_str(first)} to {_date_str(last)}"), k("Sessions replayed", f"{kpi['sessions']} sessions"),''',
    '''        k("Strategy", label), k("Window", f"{_date_str(first)} to {_date_str(last)}"),
        k("Sessions replayed", f"{kpi['sessions']} sessions"),''')
sub('''k("Sharpe (daily, annualized; one year)", f"{_num(kpi['sharpe_daily_annualized'])} (one year)"),''',
    '''k("Sharpe (daily, annualized)", f"{_num(kpi['sharpe_daily_annualized'])} (a demonstration, not evidence)"),''')
sub('''        f"Made by: python -m src.bot.run_bot --mode replay --start {_date_str(first)} --end {_date_str(last)} "
        f"(development sample only; how to read it: docs/DEMO.md).",''',
    '''        f"Strategy {label_text(label)}.",
        f"Made by: python -m src.bot.run_bot --mode replay --start {_date_str(first)} --end {_date_str(last)} --label {label} "
        + ("(2025-26 holdout window, RUN_HOLDOUT=1: the same frozen v1 rules, nothing tuned on it; the official v1 holdout "
           "numbers are in results/checkpoint_holdout.md); " if is_holdout_window(last) else "(development sample only); ")
        + "how to read it: docs/DEMO.md.",''')
sub('''        "One year of trades demonstrates the machinery; it is not evidence of an edge (see docs/THESIS.md for the statistics).",''',
    '''        "A replay demonstrates the machinery (orders, fills, fees, positions, P&L); it is not evidence of an edge "
        "(see docs/THESIS.md and results/checkpoint_holdout.md for the statistics).",''')
sub('''    build_html(out_dir / FILE_NAMES["html"], "Casino jets bot - replay report", kpi_cards,''',
    '''    build_html(out_dir / FILE_NAMES["html"], f"Casino jets bot - replay report ({label})", kpi_cards,''')
sub('''    summary = {"parity_ok": bool(report["ok"]), "kpis": kpi,''',
    '''    summary = {"label": label, "window": [_date_str(first), _date_str(last)], "parity_ok": bool(report["ok"]), "kpis": kpi,''')

# ---- console summary
sub('''        f"REPLAY RESULT  {r['window'][0]} .. {r['window'][1]}   ({k['sessions']} sessions, {k['n_net_fills']} net fills)",''',
    '''        f"REPLAY RESULT [{report.get('label', 'v1')}]  {r['window'][0]} .. {r['window'][1]}   ({k['sessions']} sessions, {k['n_net_fills']} net fills)",''')
sub('''        f"  Sharpe of daily equity changes, annualized: {_num(k['sharpe_daily_annualized'])} (one year - a demonstration, not evidence)",''',
    '''        f"  Sharpe of daily equity changes, annualized: {_num(k['sharpe_daily_annualized'])} (a demonstration, not evidence)",''')
open(p, "w", encoding="utf-8").write(s)
print("patched")
