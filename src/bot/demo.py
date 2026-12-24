"""
demo.py -- the one-command DEMO of the whole project on SYNTHETIC data.   *** NOT REAL RESULTS ***

    python -m src.bot.demo                       # about a minute; writes demo_output/
    python -m src.bot.demo --seed 7 --days 756   # another random market, three years long
    python -m src.bot.demo --out-dir some\\folder

Why this exists
---------------
The repository is code only: the real data (FAA aircraft counts, Nevada casino revenue, Databento prices) cannot
be published. This script lets anybody see the machinery work without any of it:

  1. It MAKES UP a market: four casino stocks (MGM, WYNN, RRR, BYD) as correlated random walks with daily
     open / high / low / close / volume, plus a made-up monthly "jets" signal with a release date every month
     (the NGCB-like release, the FAA releases, as in the real model_data table).
  2. It builds in a SMALL edge: after each monthly release the Strip stocks (MGM, WYNN) beat the locals names
     (RRR, BYD) a little, in proportion to a hidden revenue surprise that the jets signal measures with noise.
     So this demo can show a profit - but a profit on made-up data proves nothing about real markets.
  3. It then runs the REAL project code on that market, with no copy of the logic:
        src.lib.sleeves      the three pre-registered sleeves (A crowd, B whales, C hold-luck reversal)
        src.bot.strategy     which trades are open each day, and how many shares
        src.bot.paper_broker the paper broker: fills at the open / close, commission + half-spread + impact + borrow
        src.lib.engine       the event-trade backtester, which the bot is checked against fill by fill
        src.lib.ledger       the share-level ledger, src.lib.costs the cost model, src.lib.metrics the Sharpe etc.
        src.bot.replay_report the HTML report and the CSV ledger
     (all of it through run_bot.run_replay, the same function `python -m src.bot.run_bot --mode replay` uses).

What this file adds is only the data side (the random market) and the printing. Nothing in the other modules was
changed. Three small things need a data FILE in the real pipeline and are redirected here to tiny synthetic files in
a temporary folder (see `_synthetic_data_files`): the regime table (no COVID-style closure here: all zeros), the
corporate-events table (no take-over bid here: empty) and the dividend table (none: no dividends).

Prices are plain DAILY bars, so every fill is the daily open (entries) or the daily close (exits), exactly like the
real pipeline does before 2018 when it has no 1-minute bars ("priced_by = daily_open" in the order tables).

Everything printed or written is labelled SYNTHETIC. The outputs go to demo_output/ (ignored by git).
"""
from __future__ import annotations

import argparse
import functools
import json
import re
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CORE, DEV_END, HEDGE_PRIMARY, ROOT
from src.lib import calendar as calendar_lib
from src.lib import sleeves
from src.lib.costs import CostModel
from src.lib.engine import run_trades
from src.lib import ledger
from src.lib.ledger import RiskLimits
from src.lib.metrics import summarize, turnover
from src.lib.prices import PriceStore
from src.bot import replay_report, run_bot, strategy

LABEL = "SYNTHETIC DATA - NOT REAL RESULTS"
DEFAULT_OUT_DIR = ROOT / "demo_output"
DEFAULT_SEED = 49              # picked because its result is close to the middle of the 12 seeds 42..53 (see README)
DEFAULT_DAYS = 1008            # trading sessions: four years, 2021-01 .. 2024-12 (the demo ends on DEV_END)
MIN_DAYS = 400                 # the z-scores need 12 months of history before the first trade
MAX_DAYS = 2000                # about eight years; more only makes the run longer
BASE_NOTIONAL = 1_000_000.0    # dollars per side at weight 1 (the project's standard, DECISIONS D6)
START_CAPITAL = 10_000_000.0

# ---- the made-up market ---------------------------------------------------------------------------
# symbol: (start price, beta to the casino-sector factor, typical shares traded per day)
STOCKS = {
    "MGM": (40.0, 1.00, 4_000_000),
    "WYNN": (100.0, 1.10, 1_300_000),
    "RRR": (50.0, 0.90, 600_000),
    "BYD": (60.0, 0.90, 1_100_000),
}
EDGE_AB = 0.008    # Strip beats locals by 0.8% on the reaction day to a +1 sigma revenue surprise (sleeves A and B)
EDGE_C = 0.012     # ... and by 1.2% over the next 20 sessions per +1 sigma of "hold luck" reversal (sleeve C)
DAILY_DRIFT = 0.0002
FACTOR_VOL = (0.006, 0.010)    # daily volatility of the common casino-sector factor: (overnight gap, trading day)
OWN_VOL = (0.005, 0.010)       # daily volatility of each stock's own noise: (overnight gap, trading day)


# =================================================================================================
# 1. The synthetic market
# =================================================================================================
def make_synthetic_market(seed: int, days: int) -> dict:
    """Return {"prices": long daily OHLCV table, "model_data": monthly signal table, "sessions": [dates]}.

    `prices` has exactly the columns of the real data/ohlcv_daily.csv and `model_data` the columns the sleeves
    read from the real data/model_data.csv, so the real code accepts them unchanged."""
    rng = np.random.default_rng(seed)
    all_days = calendar_lib.trading_days("2015-01-01", DEV_END)
    days = int(min(max(days, MIN_DAYS), MAX_DAYS, len(all_days)))
    sessions = all_days[-days:]                         # the last `days` NYSE sessions up to DEV_END
    n = len(sessions)
    row_of = {d: i for i, d in enumerate(sessions)}     # session date -> row number

    by_month = {}                                       # Period("2022-03") -> its sessions
    for d in sessions:
        by_month.setdefault(d.to_period("M"), []).append(d)

    # ---- monthly signals and release dates -------------------------------------------------------
    # Signal month t is released in month t+1: FAA OPSNET around the 3rd-5th session, the NGCB casino revenue
    # around the 9th-12th session, the FAA TFMSC "live" figure on the 1st session (same convention as the real table).
    rows, drift_gap, drift_day = [], np.zeros(n), np.zeros(n)
    natl_prev = 0.03
    for t in pd.period_range(sessions[0].to_period("M"), pd.Period(DEV_END[:7], "M"), freq="M"):
        nxt = by_month.get(t + 1, [])
        if len(nxt) < 19:                               # next month missing or cut short: no release, no row
            continue
        surprise = rng.normal()                         # hidden: how far casino revenue beat expectations (sigma)
        luck = rng.normal()                             # hidden: how lucky the casinos were on hold (sigma)
        natl = 0.03 + 0.6 * (natl_prev - 0.03) + rng.normal(0, 0.03)       # national air traffic growth (control)
        longrange = 0.5 * natl + 0.05 * surprise + rng.normal(0, 0.04)     # long-range jets, growth vs year ago
        i_ops, i_ngcb = int(rng.integers(2, 5)), int(rng.integers(8, 12))
        i_cons = int(rng.integers(14, 18))
        ngcb_public = nxt[i_ngcb]
        rows.append({
            "month": str(t),
            "opsnet_public": nxt[i_ops], "ngcb_public": ngcb_public,
            "tfmsc_live_public": nxt[0], "tfmsc_conservative_public": nxt[i_cons],
            "excess_natl": 0.05 * surprise + rng.normal(0, 0.05),          # sleeve A signal (noisy view of the surprise)
            "natl_control_yoy": natl, "longrange_yoy": longrange, "longrange_excess_natl": longrange - natl_prev,
            "lr_share_chg": 0.01 * surprise + rng.normal(0, 0.01),
            "hold_luck": -0.02 * (0.6 * luck + 0.8 * rng.normal()),         # sleeve C signal (low luck -> expect a bounce)
            "covid_flag": 0,
        })
        natl_prev = natl

        # ---- where the built-in edge sits in the price series -----------------------------------
        react = row_of[nxt[i_ngcb + 1]]                 # the session after the NGCB release: the market reacts (A, B exit at its close)
        drift_gap[react] += 0.4 * EDGE_AB * surprise    # 40% of the move happens overnight, before the open ...
        drift_day[react] += 0.6 * EDGE_AB * surprise    # ... and 60% during the day
        last = min(react + 20, n)                       # sleeve C holds the 20 sessions from the same session on
        drift_day[react:last] += EDGE_C * luck / 20.0
    model_data = pd.DataFrame(rows)
    for col in ("opsnet_public", "ngcb_public", "tfmsc_live_public", "tfmsc_conservative_public"):
        model_data[col] = pd.to_datetime(model_data[col])

    # ---- prices: a common casino-sector factor + each stock's own noise (+ the edge) -----------------
    f_gap, f_day = rng.normal(0, FACTOR_VOL[0], n), rng.normal(0, FACTOR_VOL[1], n)     # sector factor: overnight gap, trading day
    frames = []
    for sym, (p0, beta, shares) in STOCKS.items():
        sign = 1.0 if sym in CORE else -1.0             # Strip names gain the edge, locals names lose it (half each)
        gap = beta * f_gap + rng.normal(0, OWN_VOL[0], n) + sign * 0.5 * drift_gap
        day = beta * f_day + rng.normal(0, OWN_VOL[1], n) + sign * 0.5 * drift_day + DAILY_DRIFT
        log_close = np.log(p0) + np.cumsum(gap + day)
        log_prev_close = np.concatenate([[np.log(p0)], log_close[:-1]])
        open_ = np.round(np.exp(log_prev_close + gap), 2)
        close = np.round(np.exp(log_close), 2)
        high = np.round(np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.004, n))), 2)
        low = np.round(np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.004, n))), 2)
        volume = (shares * np.exp(rng.normal(0, 0.25, n)) * (1 + 15 * np.abs(gap + day))).astype(int)
        frames.append(pd.DataFrame({
            "date": sessions, "ticker": sym, "open": open_, "high": high, "low": low, "close": close,
            "adj_close": close, "volume": volume, "dollar_volume": close * volume,
        }))
    prices = pd.concat(frames, ignore_index=True)
    return {"prices": prices, "model_data": model_data, "sessions": list(sessions)}


# =================================================================================================
# 2. The three data files the real code insists on (tiny, synthetic, temporary)
# =================================================================================================
@contextmanager
def _synthetic_data_files(tmp_dir: Path, sessions: list):
    """Point the sleeves module at synthetic stand-ins for data/regime/regime_daily.csv and
    data/corporate_events.csv for the duration of the run, then put the real paths back.

    * regime_daily.csv: one row per calendar day with the three flags the sleeves read, all 0 (no closure);
    * corporate_events.csv: the right header and no rows (no MGM take-over bid in this made-up world)."""
    regime_path, events_path = Path(tmp_dir) / "regime_daily.csv", Path(tmp_dir) / "corporate_events.csv"
    days = pd.date_range(sessions[0] - pd.Timedelta(days=5), sessions[-1] + pd.Timedelta(days=5), freq="D")
    pd.DataFrame({"date": days, "restricted": 0, "restricted_casino_only": 0, "r3": 0}).to_csv(regime_path, index=False)
    pd.DataFrame(columns=["ticker", "start_date", "end_date", "exclude_flag"]).to_csv(events_path, index=False)

    old = (sleeves.REGIME_DAILY_CSV, sleeves.CORPORATE_EVENTS_CSV)
    sleeves.REGIME_DAILY_CSV, sleeves.CORPORATE_EVENTS_CSV = regime_path, events_path
    try:
        yield
    finally:
        sleeves.REGIME_DAILY_CSV, sleeves.CORPORATE_EVENTS_CSV = old
        sleeves._REGIME_CACHE.pop(str(regime_path), None)       # forget the temporary table


# =================================================================================================
# 2b. Speed-ups only: remember answers that never change
# =================================================================================================
class _RememberingPriceStore(PriceStore):
    """The real PriceStore, except that it remembers the answer to each (symbol, time) question.

    The daily replay asks the same fill-price and close-price questions again and again (each takes about 2 ms in
    pandas). The answers never change, so this saves them. Same numbers, about twice as fast."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._remembered = {}

    def _ask(self, method, sym, when):
        key = (method, sym, when)
        if key not in self._remembered:
            self._remembered[key] = getattr(PriceStore, method)(self, sym, when)
        return self._remembered[key]

    def entry_price(self, sym, ts):
        return self._ask("entry_price", sym, pd.Timestamp(ts))

    def close(self, sym, d):
        return self._ask("close", sym, pd.Timestamp(d).normalize())


@contextmanager
def _remembered_calendar():
    """Make the run faster WITHOUT changing a single number.

    The NYSE calendar functions of src.lib.calendar (and two tiny date helpers) are called hundreds of thousands of
    times by the daily replay with the same few hundred dates, each call costing up to a millisecond. They are pure
    functions (same date in, same answer out), so this keeps the answers (functools.lru_cache) for the duration of
    the run and then puts the original functions back."""
    wanted = [(calendar_lib, name) for name in
              ("session_open_close", "is_trading_day", "next_trading_day", "prev_trading_day", "shift_trading_days")]
    wanted += [(strategy, "_as_naive_date"), (ledger, "as_et")]
    cached = {}                                         # original function -> its remembering twin
    for module, name in wanted:
        func = getattr(module, name)
        cached[func] = functools.lru_cache(maxsize=None)(func)
    swaps = []                                          # (module, name, original) for every place we replaced a function
    for module in list(sys.modules.values()):           # every src module that uses one of them, by name or via calendar_lib
        if module is None or not getattr(module, "__name__", "").startswith("src."):
            continue
        for name, value in list(vars(module).items()):
            try:
                twin = cached.get(value)
            except TypeError:                           # an unhashable module variable: not a function
                continue
            if twin is not None:
                setattr(module, name, twin)
                swaps.append((module, name, value))
    try:
        yield
    finally:
        for module, name, original in swaps:
            setattr(module, name, original)


# =================================================================================================
# 3. Labelling the files the report module wrote (it was written for the real data)
# =================================================================================================
def _label_outputs(out_dir: Path, seed: int, days: int, first, last) -> None:
    """Put the SYNTHETIC label on every file replay_report wrote, fix the few sentences that talk about real
    prices or one year, and make the HTML report work offline (plotly.js copied into the file)."""
    banner = (f"{LABEL}.  Prices, signals and release dates are random numbers made by src/bot/demo.py "
              f"(seed {seed}, {days} sessions, {first:%Y-%m-%d} to {last:%Y-%m-%d}); a small edge is built into them on purpose. "
              f"The code that trades them is the real project code. Nothing here says anything about real markets.")

    # --- the HTML report
    html_path = out_dir / replay_report.FILE_NAMES["html"]
    html = html_path.read_text(encoding="utf-8")
    html = html.replace("Casino jets bot - replay report", "SYNTHETIC DEMO - Casino jets bot replay report")
    box = ('<div style="background:#b3261e;color:#fff;padding:14px 18px;margin:0 0 18px;border-radius:8px;'
           f'font-weight:600;font-size:15px;line-height:1.4">{banner}</div>')
    html = html.replace('<div class="report-title">', box + '<div class="report-title">', 1)
    html = html.replace("how to read it: docs/DEMO.md", "SYNTHETIC data from src.bot.demo, not real prices")
    html = html.replace("(see docs/THESIS.md for the statistics)", "(and this run uses SYNTHETIC data)")
    html = html.replace("Made by: python -m src.bot.run_bot --mode replay", "Made by: python -m src.bot.demo (calls the replay of src.bot.run_bot)")
    html = html.replace("; one year)", ")").replace(" (one year)", "")
    try:                                                # plotly.js normally comes from a CDN: copy it in so the file works offline
        from plotly.offline import get_plotlyjs
        js = get_plotlyjs()
        html = re.sub(r'<script[^>]*src="https://cdn\.plot\.ly/[^"]*"[^>]*></script>',
                      lambda m: '<script type="text/javascript">' + js + "</script>", html, count=1)
    except Exception:                                   # keep the CDN link if plotly's bundled copy is not available
        pass
    html_path.write_text(html, encoding="utf-8")

    # --- the day-by-day text report
    txt_path = out_dir / replay_report.FILE_NAMES["daily_report"]
    txt = txt_path.read_text(encoding="utf-8")
    txt = txt.replace("real prices, fills, fees, positions and P&L", "SYNTHETIC prices; real engine, bot and cost model")
    txt_path.write_text("*** " + banner + " ***\n\n" + txt, encoding="utf-8")

    # --- the machine-readable summary and a marker file
    json_path = out_dir / replay_report.FILE_NAMES["summary"]
    summary = json.loads(json_path.read_text(encoding="utf-8"))
    json_path.write_text(json.dumps({"data": LABEL, **summary}, indent=2), encoding="utf-8")
    (out_dir / "SYNTHETIC_DATA_NOT_REAL_RESULTS.txt").write_text(
        banner + "\n\nFiles: replay_report.html (open this), daily_report.txt (every day), "
        "paper_ledger_fills.csv / paper_ledger_account.csv / paper_ledger_positions_history.csv (the bot's CSV ledger), "
        "replay_trades.csv, reconciliation_by_leg.csv, replay_summary.json, "
        "synthetic_inputs/ (the made-up prices and signal table the run used).\n", encoding="utf-8")


# =================================================================================================
# 4. Printing
# =================================================================================================
def _usd(x: float, signed: bool = False, decimals: int = 0) -> str:
    sign = ("+" if x >= 0 else "-") if signed else ("-" if x < 0 else "")
    return f"{sign}${abs(x):,.{decimals}f}"


def _banner(text: str) -> None:
    line = "=" * 100
    print(f"{line}\n  {text}\n{line}")


def _year_progress():
    """A progress callback for run_replay: one line per calendar year."""
    state = {"year": None}

    def tick(session) -> None:
        if session.year != state["year"]:
            state["year"] = session.year
            print(f"  replaying {session.year} ...", flush=True)
    return tick


def _print_report(report: dict, engine_result, out_dir: Path, base: float) -> None:
    """The console summary: a few days of orders, the book at its largest, then the numbers."""
    k, files = report["kpis"], report["files"]
    log = report["day_log"]
    first = log[0]["date"]

    order_days = [d for d in log if len(d["orders"]) > 0]
    print()
    print(f"--- The bot's orders: the first {min(3, len(order_days))} days with orders "
          f"({len(order_days)} such days; every day is in {Path(files['daily_report']).name}) ---")
    print("    price = fill price; fee split = commission / half-spread / market impact; shares: + buy, - short or sell")
    for day in order_days[:3]:
        print(replay_report.day_block(day, base, first, full=True))

    peak = max(log, key=lambda d: d["account"]["gross_exposure"])
    print()
    print(f"--- The book on its busiest day, {peak['date']:%Y-%m-%d}: positions, cash, exposure ---")
    print("  Positions at the close:")
    print(replay_report.positions_text(peak["positions"]))
    print("  Account at the close:")
    print("\n".join(replay_report._account_line(peak["account"], base)))

    # ---- the backtest engine's own view of the same trades (src.lib.engine + src.lib.metrics) ----
    done = engine_result.trades[engine_result.trades["skipped_reason"].fillna("") == ""]
    net = summarize(engine_result.daily["net_ret"], done["net_ret"])
    gross = summarize(engine_result.daily["gross_ret"])
    # in dollars: the engine trades a fixed notional and does not compound, so the drawdown is the largest fall of the summed P&L
    engine_pnl = engine_result.daily["net_pnl"].cumsum()
    engine_drawdown = float((engine_pnl - engine_pnl.cummax().clip(lower=0.0)).min())
    turn = turnover(engine_result.trades, base_notional=base)
    by_sleeve = done.groupby("sleeve").size().to_dict()
    years = k["sessions"] / 252.0
    traded = float(pd.read_csv(out_dir / "paper_ledger_fills.csv")["notional"].abs().sum())    # the bot's CSV ledger

    print()
    _banner(f"RESULT ON {LABEL}")
    print(f"  Window {log[0]['date']:%Y-%m-%d} .. {log[-1]['date']:%Y-%m-%d} ({k['sessions']} sessions, {years:.1f} years) | "
          f"start capital {_usd(k['start_capital'])} | base notional {_usd(base)} per side at weight 1")
    print(f"  Trades taken by sleeve (the backtest engine): {by_sleeve}  | net fills made by the bot: {k['n_net_fills']}")
    print()
    print("  P&L (the bot's paper account, after all costs)")
    print(f"    trading P&L before costs   {_usd(k['trading_pnl_before_costs'], True):>14}   (realized {_usd(k['realized_pnl'], True)} + unrealized {_usd(k['unrealized_pnl'], True)})")
    print(f"    commission                 {_usd(-k['fees_commission']):>14}")
    print(f"    half-spread                {_usd(-k['fees_spread']):>14}")
    print(f"    market impact              {_usd(-k['fees_impact']):>14}")
    print(f"    borrow on shorts           {_usd(-k['borrow_cost']):>14}")
    print(f"    NET P&L AFTER COSTS        {_usd(k['net_pnl'], True):>14}   = {100 * k['return_on_start_capital']:+.2f}% of start capital; "
          f"costs took {_usd(k['fees_total'] + k['borrow_cost'])}")
    last_acct = log[-1]["account"]
    print(f"    final cash / equity        {_usd(last_acct['cash']):>14} cash | {_usd(last_acct['equity'])} equity (start {_usd(k['start_capital'])})")
    print()
    print("  Risk and activity")
    print(f"    Sharpe, annualized         bot account (daily equity) {k['sharpe_daily_annualized']:+.2f} | backtest engine, net {net['sharpe']:+.2f}, gross {gross['sharpe']:+.2f}")
    print(f"    max drawdown               bot account {100 * k['max_drawdown']:.2f}% of equity ({_usd(k['max_drawdown_dollars'])}) | "
          f"backtest engine, net {_usd(engine_drawdown)} ({100 * engine_drawdown / base:.1f}% of the base notional)")
    print(f"    exposure                   peak gross {k['peak_gross_x_base']:.2f}x base (paper-mode limit {k['limit_gross_x_base']:g}x, only shown in a replay); "
          f"average {k['avg_gross_x_base_when_invested']:.2f}x when invested; invested on {k['days_invested']} of {k['sessions']} days "
          f"({100 * k['days_invested'] / k['sessions']:.0f}%)")
    print(f"    turnover                   {turn['turnover']:.1f}x base notional per year, buys + sells (src.lib.metrics.turnover); "
          f"the bot traded {_usd(traded)} in total = {traded / k['start_capital'] / years:.1f}x start capital per year")
    print()
    print(f"  PARITY WITH THE BACKTEST: {'PASS' if report['ok'] else 'FAIL'}  "
          f"(the bot's fills equal the backtest engine's fills, one by one: {report['fills_match']}; "
          f"P&L gap to the netted backtest fills {_usd(report['netting_aware_pnl_gap'], decimals=4)})")
    print()
    print("  FILES (open the first one in a browser)")
    print(f"    {files['html']}")
    for name in ("paper_ledger_fills.csv", "paper_ledger_account.csv", "paper_ledger_positions_history.csv"):
        print(f"    {out_dir / name}   (CSV ledger)")
    print(f"    {files['daily_report']}   (every day: signals, orders, positions, account)")
    print()
    print(f"  {LABEL}: random prices with a small edge built in on purpose. A profit or a loss here says nothing about real markets.")


# =================================================================================================
# 5. main
# =================================================================================================
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Run the whole project on a SYNTHETIC market (no data files needed)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"random seed of the made-up market (default {DEFAULT_SEED})")
    p.add_argument("--days", type=int, default=DEFAULT_DAYS,
                   help=f"trading sessions to simulate, ending {DEV_END} (default {DEFAULT_DAYS} = four years; between {MIN_DAYS} and {MAX_DAYS})")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="where the report and the CSV ledger go (default demo_output/)")
    args = p.parse_args(argv)
    out_dir = Path(args.out_dir)
    t0 = time.time()

    _banner(f"{LABEL}  -  src.bot.demo")
    print("  Made-up prices and a made-up jets signal, traded by the REAL project code. A small edge is built in on purpose.")
    print()

    # ---- 1. the synthetic market
    market = make_synthetic_market(args.seed, args.days)
    prices_df, model_data, sessions = market["prices"], market["model_data"], market["sessions"]
    inputs = out_dir / "synthetic_inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    prices_df.to_csv(inputs / "ohlcv_daily.csv", index=False)
    model_data.to_csv(inputs / "model_data.csv", index=False)
    print(f"[1/3] Synthetic market: {', '.join(STOCKS)} x {len(sessions)} sessions ({sessions[0]:%Y-%m-%d} .. {sessions[-1]:%Y-%m-%d}), "
          f"{len(model_data)} monthly jets signals with release dates, seed {args.seed}  ({time.time() - t0:.1f} s)")
    print(f"      Built-in edge: the Strip pair ({', '.join(CORE)}) beats the locals pair ({', '.join(HEDGE_PRIMARY)}) by {100 * EDGE_AB:.1f}% on the day after "
          f"each NGCB release per 1 sigma of revenue surprise (sleeves A, B), and by {100 * EDGE_C:.1f}% over the next 20 sessions per 1 sigma of hold luck (sleeve C).")
    print(f"      The jets signal sees the surprise only through noise, and the trades pay commission, spread, impact and borrow.")
    print()

    # ---- 2. the real code
    print("[2/3] Running the real code: sleeves -> strategy -> paper broker -> cost model -> ledger, checked against the backtest engine ...")
    costs = CostModel()                                                   # fee 1 bp, half-spread 3 bp, impact 0.7 x sigma x sqrt(size / ADV), borrow 0.5% a year
    prices = _RememberingPriceStore(daily=prices_df, minute={})           # daily bars only, and never look for minute files on disk
    no_dividends = pd.DataFrame(columns=["date", "ticker", "dividend", "split_ratio"])
    with tempfile.TemporaryDirectory() as tmp, _synthetic_data_files(Path(tmp), sessions), _remembered_calendar():
        report = run_bot.run_replay(
            sessions[0], sessions[-1], model_data, prices, costs, base_notional=BASE_NOTIONAL, start_capital=START_CAPITAL,
            out_dir=out_dir, corporate_actions=no_dividends, write_reports=True, limits=RiskLimits(), progress=_year_progress())
        trades = strategy.build_trades(model_data)                        # the same trade list, for the engine's own numbers
        engine_result = run_trades(trades, strategy.DEFAULT_LEGS, prices, costs, base_notional=BASE_NOTIONAL, sample="dev")
    print(f"      done ({time.time() - t0:.1f} s)")
    print()

    # ---- 3. reports
    print("[3/3] Writing the report and the CSV ledger ...")
    report["files"] = {k: str(v) for k, v in report["files"].items()}
    _label_outputs(out_dir, args.seed, len(sessions), sessions[0], sessions[-1])
    _print_report(report, engine_result, out_dir, BASE_NOTIONAL)
    print(f"  (finished in {time.time() - t0:.0f} seconds)")
    if not report["ok"]:
        print("  DIFF:", report["per_symbol_diff"], report["fill_mismatches"][:3])
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
