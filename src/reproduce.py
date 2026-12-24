"""
reproduce.py -- ONE COMMAND that reproduces the headline numbers (hackathon checklist item 8).

    python -m src.reproduce                    # in-sample 2016-2024 headline, about 1-3 minutes, writes results/headline/
    python -m src.reproduce --check            # ... then compare with docs/quant_note/expected_numbers.json (PASS / DIFF)
    python -m src.reproduce --refresh          # download the Yahoo prices again instead of reading the cache
    python -m src.reproduce --write-expected   # ... and write docs/quant_note/expected_numbers.json from this run
    python -m src.reproduce --inputs           # list every input file, where it comes from, and which are present
    python -m src.reproduce --default-half-spreads   # no Databento file: 3 bp for every name (NOT the note's costs)
    python -m src.reproduce --variant skip_covid_window_trades   # same three sleeves, a Step-2 variant config
    RUN_HOLDOUT=1 python -m src.reproduce      # ALSO the out-of-sample section (owner-approved, run ONCE; D44).
                                               # Primary spec only: --variant is refused while the holdout is unlocked

Exit codes: 0 = done (and --check passed, or there is no expected file), 1 = --check found a DIFF or compared nothing,
2 = an input file is missing (the command printed what to build) or --variant was asked for with the holdout unlocked.

Inputs. The public repository is CODE ONLY (docs/DECISIONS.md D49 / D50): no data file is published. This command
downloads the one input that is free and tiny -- Yahoo Finance daily prices of MGM, WYNN, RRR and BYD (4 downloads, about
15 seconds, cached in data/public_prices/) -- and, for every other input, checks that the file exists and otherwise prints
what it is, where it comes from and the exact commands that build it, then stops with exit code 2:
data/model_data.csv (FAA + NGCB monthly table), data/corporate_events.csv, data/regime/regime_daily.csv,
data/half_spread.csv (see INPUTS below).
`python -m src.reproduce --inputs` shows that list and which files are present.

What "headline" means (docs/DECISIONS.md D45)
---------------------------------------------
* the PRIMARY spec only: Sleeve A (crowd), Sleeve B live (whales), Sleeve C20 (hold-luck reversal), built by
  EXACTLY the code of Steps 2-4 (src/step2_sleeves.py configs -> src/lib/sleeves.py -> src/lib/engine.py),
  plus the combined book (equal average of the sleeves' daily net returns, vol-targeted to 10% with a 60-day
  trailing volatility lagged one day: src/lib/metrics.vol_target, same rule as src/step4_metrics.py). The
  volatility target means leverage of up to 5x; the unscaled equal average is shown as well;
* every order is filled at the NEXT-SESSION OPEN: the open of the first session that starts at/after the moment
  the information is public. The prices are FREE daily prices from Yahoo Finance (yfinance) downloaded at run
  time (src/lib/free_prices.py) -- no Databento file, no API key. Yahoo prices are never committed;
* costs: src/lib/costs.py CostModel -- 1 bp fee + measured half-spread (data/half_spread.csv, MGM / WYNN, built
  from 2018-2024 days only, D40; 3 bp default for RRR / BYD) + 0.7 x sigma60 x sqrt(notional / ADV60$) per side
  per leg + 0.5% a year borrow on short legs;
* every number is NET of those costs and also shown GROSS (CostModel.zero(), same trades, same fills);
* the volatility-targeted book has two net rows. "As registered" multiplies the sleeves' net returns by the factor,
  which charges costs only in proportion to it. "Scaling costs charged" also pays the cost model for the larger
  orders (impact grows faster than the size) and for the daily re-sizing (src/lib/metrics.scaling_costs).

Where the "no look-ahead" evidence is
-------------------------------------
* the in-sample run hands the engine ONLY prices up to config.DEV_END (2024-12-31), and the engine itself drops
  any trade whose window ends later (sample="dev", D20): a 2025+ price cannot reach an in-sample number;
* after the run, assert_fills_after_information() re-checks every executed trade: its fill time is never before
  its information time, every fill is a daily open, every window ends inside the sample;
* the out-of-sample section is computed ONLY when the environment variable RUN_HOLDOUT=1 (src.config.
  allow_holdout()). Without it that section says "not run" and no 2025+ strategy number exists anywhere.

Outputs (results/headline/)
---------------------------
  headline.json    every number, with its definition and the data fingerprint (deterministic: same prices -> same bytes)
  headline.csv     the same numbers as a flat table, one row per (section, book, cost)
  equity_*.png     growth of $1 + drawdown, net and gross, per sleeve and for the combined book
  trades_<sleeve>.csv, daily_<sleeve>.csv, daily_combined.csv   the engine's own tables (audit trail)
  holdout_looks.csv   one line for every run with RUN_HOLDOUT=1, added before the holdout is computed, never overwritten
  run_info.json    machine / package versions / timings / data-quality details (changes from run to run)

Turnover (stated here because the rubric asks for the formula)
----------------------------------------------------------------
  trade size       S_i = |weight_i| x base_notional x (1 + hedge_ratio_i)      (long leg + hedge leg, dollars at entry)
  traded notional  every entry and every exit counts once: two-way traded notional = sum_i 2 x S_i
  turnover         = traded notional per year / capital, in "times capital per year"
                     (years = number of daily-return rows / 252; capital = base_notional for one sleeve,
                     number of sleeves x base_notional for the combined book). The one-way figure is half of it.
  vol-targeted book: positions are scaled day by day by the volatility-target factor, so on top of the scaled
                     entries and exits the book also trades |scale_t - scale_(t-1)| x (positions that stay open).
  The main figure values each position at its entry notional; two_way_x_per_year_with_price_drift (unscaled books)
  values the exit at the leg's realised price move instead, so the effect of price drift is visible next to it.

Plain-Python style on purpose: short functions, comments in words, no clever tricks.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from src import step2_sleeves
from src import step4_execution            # the injectable price source (free-data mode hook)
from src.config import CORE, DATA, DEV_END, HOLDOUT_START, RESULTS, ROOT, allow_holdout
from src.lib import engine as engine_lib
from src.lib import free_prices
from src.lib import metrics as metrics_lib
from src.lib import sleeves as sleeves_lib
from src.lib.costs import CostModel
from src.lib.engine import run_trades

# ----------------------------------------------------------------------------------------------- settings
PRIMARY_NAMES = ("A", "B_live", "C20")          # the HANDOFF sleeves, names as in src/step2_sleeves.CONFIGS
BASE_NOTIONAL = 1_000_000.0                      # D6: $1M per side at weight 1
VOL_TARGET, VOL_LOOKBACK, VOL_CAP = 0.10, 60, 5.0   # HANDOFF Step 4 (cap = src.lib.metrics.vol_target's default)
VOL_TARGET_LABEL = f"Combined book, {VOL_TARGET:.0%} volatility target, leverage up to {VOL_CAP:g}x"
PERIODS = 252
IN_SAMPLE_NOMINAL = ("2016-01-01", DEV_END)      # first YoY exists in 2016-01; the first trade is later
HOLDOUT_END = "2026-09-30"                       # D44: the holdout is January 2025 - September 2026; later prices are never used
OUT_DIR = RESULTS / "headline"
EXPECTED_JSON = ROOT / "docs" / "quant_note" / "expected_numbers.json"
SCHEMA_VERSION = 1

DEFINITIONS = {
    "return_unit": ("Every return is P&L divided by the $1,000,000 base notional of ONE sleeve (long leg at |weight| = 1; "
                    "the hedge leg is the same size, opposite sign). The combined book divides by number of sleeves x base notional."),
    "sharpe": ("mean / standard deviation (ddof=1) of the DAILY return series x sqrt(252). The series has one row per NYSE "
               "session from the first entry to the last exit; days with no open position count as 0."),
    "max_drawdown": "worst peak-to-trough fall of the growth-of-$1 curve cumprod(1 + daily return), starting from 1.0 (a negative number).",
    "ann_return": "mean daily return x 252 (arithmetic).",
    "calmar": "ann_return / |max_drawdown|.",
    "n_trades": "trades the engine executed (a trade it could not fill or price is skipped and counted in 'skipped').",
    "hit_rate": "share of executed trades with a positive net return.",
    "mean_trade": "mean return per executed trade, per unit of the trade's own long-leg notional (|weight| x base notional).",
    "trade_t_stat": ("mean_trade / (standard deviation / sqrt(n)); trade_p_value is its two-sided p-value (Student's t with n - 1 "
                     "degrees of freedom). trade_t_stat_nw is the Newey-West (5 lags) version: with 33 trades it calls a true zero "
                     "significant 2 times too often, with 7 trades 6 times, so below about 50 trades use trade_p_value."),
    "turnover": ("traded notional per year / capital, 'times capital per year'. Trade size S = |weight| x base_notional x "
                 "(1 + hedge_ratio) (long leg + hedge leg at entry); two-way traded notional = sum over trades of 2 x S "
                 "(each entry and each exit counted once); years = daily rows / 252; capital = base notional for a sleeve, "
                 "number of sleeves x base notional for the combined book; one-way = two-way / 2. The vol-targeted book also "
                 "trades |scale_t - scale_(t-1)| x (positions that stay open) every day. The main figure ignores price drift while a "
                 "position is held; two_way_x_per_year_with_price_drift (unscaled books) includes it."),
    "gross_vs_net": "gross = same trades and fills with CostModel.zero(); the vol-targeted gross book uses the NET book's leverage path.",
    "volatility_target": ("combined book only: equal average of the sleeves x min(5, 10% / its trailing 60-session volatility), lagged "
                          "one day. Every sleeve then trades up to 5 x its base notional. Sessions without a position count as returns of "
                          "0, so after a long flat spell the measured volatility is 0 and the book restarts at the full 5x (on "
                          "2022-01-03, after the COVID pause) and runs far above 10% volatility for about two months. "
                          "vol_targeted_without_flat_days shows what this changes: the same book with the volatility of the last 60 "
                          "sessions that HAD a position (so it starts later, see its span), scaling costs charged. It is a sensitivity, "
                          "not a registered number."),
    "scaling_costs": ("vol_targeted is the pre-registered number: the average NET return x the factor, so costs grow only in proportion "
                      "to the factor (scaling costs not charged). vol_targeted_scaling_costs_charged also pays the cost model for what "
                      "is really traded: entries and exits at factor x notional, and |change of the factor| x notional on every session "
                      "a position stays open (src/lib/metrics.scaling_costs)."),
    "fills": ("next-session open: the open of the first session that starts at/after the information time. "
              "Information stamped after the close, on a weekend or on a holiday fills at the next session's open; "
              "information stamped exactly 09:30 (Sleeve B live) fills at that same session's open; a time during the "
              "session fills at the next session's open (an elapsed open is never used)."),
}


# ----------------------------------------------------------------------------------------------- inputs the repo does not ship
INPUT_ROOT = ROOT           # the folder that holds data/ (tests point this at a temporary folder)

# Every input file the in-sample headline needs besides the Yahoo prices (which are downloaded). The public repository is
# code only (D49 / D50), so on a fresh clone these are missing and the command says how to obtain each one.
INPUTS = (
    {"file": "data/model_data.csv",
     "what": ("the monthly master table: FAA OPSNET and TFMSC aircraft counts at Las Vegas, NGCB Las Vegas Strip gaming "
              "revenue, and the date each month became public (built from public sources)"),
     "build": ["python -m src.step0a_opsnet", "python -m src.step0c_tfmsc", "python -m src.step0d_strip_gaming",
               "python -m src.step0e_release_dates", "python -m src.step0i_events", "python -m src.step0h_build_model_data"],
     "needs": ["step0a: the two FAA OPSNET reports 'OPSNET Report.pdf' and 'OPSNET Report all planes.pdf' in the project "
               "folder (FAA Airport Operations Standard Report, LAS HND VGT TEB PBI plus all facilities, daily "
               "2015-01-01..2026-08-31; https://aspm.faa.gov/opsnet/sys/)",
               "step0c: the FAA TFMSC Airport report 'TFMSC-Report-98189.xls' in the project folder (LAS HND VGT, daily by "
               "aircraft type, same dates; https://www.aspm.faa.gov/tfms/sys/Airport.asp, free ASPM account)",
               "step0d and step0e download the Nevada Gaming Control Board reports from www.gaming.nv.gov themselves"],
     "docs": "docs/data/model_data.md, docs/data/tfmsc_manual_download.md, docs/SOURCES.md"},
    {"file": "data/corporate_events.csv",
     "what": "ticker events such as the MGM take-private bid window; used only to flag trades that overlap such a window",
     "build": ["python -m src.step0i_events"],
     "needs": ["nothing: the events are written in the script (no network)"],
     "docs": "docs/SOURCES.md"},
    {"file": "data/regime/regime_daily.csv",
     "what": "what was known on each day about closed casinos (COVID): no trade is opened or held while they are closed",
     "build": ["python -m src.step0s_alfred_first_release", "python -m src.step0s_extra_factors", "python -m src.step0q_harry_reid",
               "python -m src.step0x_regime"],
     "needs": ["nothing by hand: the first three download public series (Federal Reserve ALFRED, TSA, Harry Reid airport)"],
     "docs": "docs/SOURCES.md"},
    {"file": "data/half_spread.csv",
     "what": "measured effective half-spreads of MGM and WYNN (median over 20 random 2018-2024 trading days)",
     "build": ["python -m src.step0g_databento"],
     "needs": ["a Databento account and the DATABENTO_API_KEY environment variable (licensed exchange data, a few dollars; "
               "the whole Databento job runs, it is not limited to this file)"],
     "alternative": ("python -m src.reproduce --default-half-spreads  (the HANDOFF fallback of 3 bp for every name: costs a "
                     "little different from the note, so the numbers will not match it exactly)"),
     "docs": "docs/SOURCES.md"},
)


def missing_inputs(root=None, default_half_spreads: bool = False) -> list:
    """The INPUTS entries whose file does not exist under `root` (data/half_spread.csv is not needed with
    default_half_spreads=True)."""
    root = Path(INPUT_ROOT if root is None else root)
    out = []
    for item in INPUTS:
        if item["file"] == "data/half_spread.csv" and default_half_spreads:
            continue
        if not (root / item["file"]).exists():
            out.append(item)
    return out


def inputs_report(root=None, only_missing: bool = False) -> str:
    """Plain-text list of the input files: what each is, whether it is present, and how to build it."""
    root = Path(INPUT_ROOT if root is None else root)
    lines = []
    for item in INPUTS:
        present = (root / item["file"]).exists()
        if only_missing and present:
            continue
        lines.append(f"  [{'present' if present else 'MISSING'}] {item['file']}")
        lines.append(f"      what : {item['what']}")
        lines.append(f"      build: {' ; '.join(item['build'])}")
        for need in item["needs"]:
            lines.append(f"      needs: {need}")
        if item.get("alternative"):
            lines.append(f"      or   : {item['alternative']}")
        lines.append(f"      docs : {item['docs']}")
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------- small helpers
class Clock:
    """Prints 'elapsed seconds + message' so a long run shows progress."""

    def __init__(self, quiet: bool = False):
        self.t0 = time.time()
        self.quiet = quiet

    def __call__(self, message: str) -> None:
        if not self.quiet:
            print(f"[{time.time() - self.t0:7.1f}s] {message}", flush=True)

    def seconds(self) -> float:
        return time.time() - self.t0


def jsonable(obj, digits: int = 8):
    """Turn numpy / pandas values into plain JSON values. Floats are rounded (so tiny platform noise cannot change the
    file) and NaN / inf become null."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v, digits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v, digits) for v in obj]
    if isinstance(obj, (pd.Timestamp,)):
        return str(obj.date())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        x = float(obj)
        return round(x, digits) if math.isfinite(x) else None
    return obj


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(obj), indent=2) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------------------------- costs
def load_measured_half_spreads(path=None) -> dict:
    """{SYMBOL: half-spread in bps} from data/half_spread.csv, matching the column BY NAME (never by position).

    HANDOFF Step 3 defines the half-spread as the measured median |price - mid| / mid = the EFFECTIVE half-spread,
    so `median_eff_half_spread_bps` is preferred. D40: only days up to config.DEV_END may feed the cost model, so if
    the file lists its sample days (`days_used`) any later day stops the run."""
    path = Path(path) if path is not None else DATA / "half_spread.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. It holds the measured MGM / WYNN half-spreads (docs/DECISIONS.md D7) and "
                                f"the cost model cannot be built without it; restore it from the repository.")
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    bps_col = (cols.get("median_eff_half_spread_bps") or cols.get("half_spread_bps")
               or cols.get("median_quoted_half_spread_bps"))
    if bps_col is None:
        raise ValueError(f"{path}: no half-spread column among {list(df.columns)}")
    sym_col = cols.get("symbol", df.columns[0])
    out = {}
    for _, row in df.iterrows():
        bps = float(row[bps_col])
        if not (0.01 <= bps <= 50.0):
            raise ValueError(f"{path}: {row[sym_col]} half-spread {bps} bps is outside the plausible 0.01-50 bps range")
        out[str(row[sym_col]).strip().upper()] = bps
        if "days_used" in cols and isinstance(row[cols["days_used"]], str):
            late = [d for d in row[cols["days_used"]].split(";") if d.strip() > DEV_END]
            if late:
                raise ValueError(f"{path}: {row[sym_col]} spread uses days after {DEV_END} ({late[:3]}); D40 forbids it")
    return out


def headline_cost_model(half_spreads: dict | None = None) -> CostModel:
    """The Step 3 base cost model: fee 1 bp, measured half-spreads (3 bp default), impact_k 0.7, borrow 0.5% a year."""
    hs = load_measured_half_spreads() if half_spreads is None else half_spreads
    return CostModel(fee_bps=1.0, half_spread_bps=hs, default_half_spread_bps=3.0, spread_mult=1.0,
                     impact_k=0.7, borrow_annual=0.005)


def describe_costs(cm: CostModel, source: str = "data/half_spread.csv (measured)") -> dict:
    return {
        "half_spread_source": source,
        "fee_bps_per_side_per_leg": cm.fee_bps,
        "half_spread_bps_measured": dict(sorted(cm.half_spread_bps.items())),
        "half_spread_bps_default": cm.default_half_spread_bps,
        "spread_multiplier": cm.spread_mult,
        "impact": f"{cm.impact_k} x sigma_daily(60 sessions before entry) x sqrt(leg notional / ADV$(60 sessions before entry))",
        "borrow_per_year_on_short_legs": cm.borrow_annual,
    }


# ----------------------------------------------------------------------------------------------- trades
def primary_configs(variant: str | None = None) -> list:
    """The three HANDOFF sleeves, read from src/step2_sleeves.CONFIGS (that file is only read, never edited).

    variant=None -> the PRIMARY spec (A, B_live, C20), the headline. variant='skip_covid_window_trades' (any suffix
    Step 2 defines) -> the same three sleeves' variant configs, e.g. 'A_skip_covid_window_trades': the same code and the
    same data with one documented change, written to a separate folder."""
    by_name = {c["name"]: c for c in step2_sleeves.CONFIGS}
    configs = []
    for name in PRIMARY_NAMES:
        wanted = name if variant is None else f"{name}_{variant}"
        cfg = by_name.get(wanted)
        if cfg is None or (variant is None and not cfg.get("primary")):
            raise RuntimeError(f"src/step2_sleeves.CONFIGS has no {'primary ' if variant is None else ''}config called "
                               f"{wanted!r}; the reproduction expects {PRIMARY_NAMES}. Update PRIMARY_NAMES if Step 2 "
                               f"renamed them.")
        configs.append(cfg)
    return configs


def build_dev_trades(configs: list, md: pd.DataFrame) -> tuple[dict, dict]:
    """({name: [Trade]}, {name: LegSpec}) -- the same builders Steps 2-4 use (development months only)."""
    trades = {cfg["name"]: step2_sleeves.build_trades(cfg, md) for cfg in configs}
    legs = {cfg["name"]: step2_sleeves.build_legs(cfg) for cfg in configs}
    return trades, legs


def build_unlocked_trades(configs: list) -> dict:
    """Trade lists for the HOLDOUT section. Only callable when RUN_HOLDOUT=1.

    src/lib/sleeves.py cuts every model table off at config.DEV_END, so it cannot build a holdout trade by itself.
    Without editing that file we lift its two cut-off constants for the duration of the build (mock.patch restores
    them afterwards). The z-scores still use only past months, so no look-ahead is added. A proper `dev_end`
    argument in src/lib/sleeves.py would make this adapter unnecessary (see the open issue in the hand-over)."""
    if not allow_holdout():
        raise PermissionError("holdout trades are locked until RUN_HOLDOUT=1 (src.config.allow_holdout())")
    far = "2099-12"
    with mock.patch.object(sleeves_lib, "DEV_END_MONTH", far), \
            mock.patch.object(sleeves_lib, "DEV_END_TS", pd.Timestamp("2099-12-31")):
        md_all = sleeves_lib._dev_slice(pd.read_csv(sleeves_lib.MODEL_DATA_CSV))   # now sorted + dates parsed, NOT cut
        return {cfg["name"]: step2_sleeves.build_trades(cfg, md_all) for cfg in configs}


# ----------------------------------------------------------------------------------------------- engine runs
def run_sample(names, trades_by_name: dict, legs_by_name: dict, store, costs: CostModel, sample: str,
               base_notional: float = BASE_NOTIONAL) -> dict:
    """Run every sleeve twice through the SAME engine on the SAME trades: net of costs and gross (CostModel.zero()).
    Returns {name: (net_result, gross_result)}. `sample` is the engine's own guard ("dev" or, with RUN_HOLDOUT=1,
    "holdout")."""
    runs = {}
    for name in names:
        net = run_trades(trades_by_name[name], legs_by_name[name], store, costs,
                         base_notional=base_notional, sample=sample)
        gross = run_trades(trades_by_name[name], legs_by_name[name], store, CostModel.zero(),
                           base_notional=base_notional, sample=sample)
        runs[name] = (net, gross)
    return runs


def executed(result) -> pd.DataFrame:
    """The rows of a BacktestResult.trades table that really traded."""
    t = result.trades
    if len(t) == 0:
        return t
    return t[t["skipped_reason"].fillna("") == ""]


def assert_fills_after_information(runs: dict, sample: str) -> dict:
    """Re-check the engine's output (the evidence behind 'no look-ahead'). For every executed trade:
      * the fill time is not before the information time;
      * the fill came from a daily open (this reproduction has no minute bars);
      * in-sample only: the exit session is on or before DEV_END;
      * the gross run executed exactly the same trades as the net run.
    Raises AssertionError on the first violation; returns counts for the output file."""
    n_checked, sources = 0, {}
    for name, (net, gross) in runs.items():
        ex = executed(net)
        if len(ex):
            fill = pd.to_datetime(ex["entry_ts"], utc=True)
            info = pd.to_datetime(ex["info_ts"], utc=True)
            early = ex.loc[fill < info, "signal_month"].tolist()
            assert not early, f"{name}: fill before the information time for signal months {early}"
            if sample == "dev":
                late = ex.loc[pd.to_datetime(ex["d1"]) > pd.Timestamp(DEV_END), "signal_month"].tolist()
                assert not late, f"{name}: trades extend past {DEV_END}: {late}"
            for src, n in ex["fill_source"].value_counts().items():
                sources[src] = sources.get(src, 0) + int(n)
            n_checked += len(ex)
        same = (list(executed(gross)["signal_month"]) == list(ex["signal_month"])) if len(ex) else True
        assert same, f"{name}: the gross run traded different trades than the net run"
    assert set(sources) <= {"daily_open"}, f"unexpected fill sources {sources}: this run must use daily opens only"
    return {"trades_checked": n_checked, "fill_sources": sources, "fills_before_information_time": 0}


# ----------------------------------------------------------------------------------------------- metrics
STAT_KEYS = ["sharpe", "ann_return", "ann_vol", "max_drawdown", "calmar", "n_trades", "hit_rate",
             "mean_trade", "trade_t_stat", "trade_p_value", "trade_t_stat_nw"]


def stats_block(daily: pd.Series, trade_ret: pd.Series) -> dict:
    """The headline statistics of one daily return series and one series of per-trade returns."""
    trade_ret = trade_ret.dropna()
    s = metrics_lib.summarize(daily, trade_ret)
    s["trade_p_value"] = metrics_lib.trade_p_value(s["trade_t_stat"], len(trade_ret))
    s["trade_t_stat_nw"] = metrics_lib.newey_west_t(trade_ret, lags=5) if len(trade_ret) > 1 else float("nan")
    return {k: s.get(k, float("nan")) for k in STAT_KEYS}


def book_turnover(trades: pd.DataFrame, index, capital: float, scale: pd.Series | None = None,
                  base_notional: float = BASE_NOTIONAL, periods: int = PERIODS) -> dict:
    """Turnover as defined in the module docstring.

    trades  : engine trade tables (any mix of sleeves) with columns skipped_reason, weight, hedge_ratio, d0, d1.
    index   : the sessions of the return series (every session from first entry to last exit).
    capital : the dollar base the returns are divided by.
    scale   : None for an unscaled book; otherwise the daily volatility-target factor (NaN days are outside the book).
    Returns traded notional, years, and turnover in times capital per year (two-way and one-way)."""
    idx = pd.DatetimeIndex(index)
    ok = trades[trades["skipped_reason"].fillna("") == ""] if len(trades) else trades
    if len(ok) == 0:
        return {"traded_notional_usd": 0.0, "years": len(idx) / periods, "capital_usd": capital,
                "two_way_x_per_year": 0.0, "one_way_x_per_year": 0.0}
    size = ok["weight"].abs() * base_notional * (1.0 + ok["hedge_ratio"].fillna(0.0))
    entries = size.groupby(pd.to_datetime(ok["d0"])).sum().reindex(idx, fill_value=0.0)
    exits = size.groupby(pd.to_datetime(ok["d1"])).sum().reindex(idx, fill_value=0.0)
    assert abs(entries.sum() - size.sum()) < 1e-6 * max(1.0, size.sum()), "a trade entry date is outside the return series"
    assert abs(exits.sum() - size.sum()) < 1e-6 * max(1.0, size.sum()), "a trade exit date is outside the return series"
    # positions open during session t: entered on or before t and not yet exited before t
    active = entries.cumsum() - exits.cumsum().shift(1, fill_value=0.0)
    if scale is None:
        traded = entries + exits
        n_days = len(idx)
        rebalance = 0.0
    else:
        s = scale.reindex(idx)
        in_book = s.notna()
        s_now = s.fillna(0.0)
        s_before = s.shift(1).fillna(0.0)               # before the book starts the factor is 0: day one buys everything
        resize = (s_now - s_before).abs() * (active - entries)
        traded = (s_now * (entries + exits) + resize).where(in_book, 0.0)
        n_days = int(in_book.sum())
        rebalance = float(resize.where(in_book, 0.0).sum())
    total = float(traded.sum())
    years = n_days / periods
    two_way = total / years / capital if years > 0 and capital > 0 else float("nan")
    out = {"traded_notional_usd": total, "rebalance_part_usd": rebalance, "years": years, "capital_usd": capital,
           "two_way_x_per_year": two_way, "one_way_x_per_year": two_way / 2.0}
    if scale is None and {"basket_ret", "hedge_ret"} <= set(ok.columns) and years > 0 and capital > 0:
        # Same count, but each exit is valued at the legs' realised price move. basket_ret / hedge_ret are the legs' P&L
        # per unit of |weight| x base_notional; with the long / short signs the pair is worth
        # 1 + hedge_ratio + sign(weight) x (basket_ret - hedge_ret) at the exit.
        drift = np.sign(ok["weight"]) * (ok["basket_ret"] - ok["hedge_ret"].fillna(0.0))
        exact = (ok["weight"].abs() * base_notional * (2.0 * (1.0 + ok["hedge_ratio"].fillna(0.0)) + drift)).sum()
        out["two_way_x_per_year_with_price_drift"] = float(exact) / years / capital
    return out


def combine_sleeves(daily_net: dict, daily_gross: dict | None = None, history_net: dict | None = None,
                    target: float = VOL_TARGET, lookback: int = VOL_LOOKBACK) -> dict:
    """The combined book of src/step4_metrics.combined_portfolio(): equal average of the sleeves' daily net
    returns (a sleeve with no row that day was flat: 0), times the volatility-target factor from
    src.lib.metrics.vol_target (trailing 60-day volatility of the equal average, lagged one day, capped).

    history_net (out-of-sample only): the sleeves' earlier daily net returns from OTHER trades. The factor is then
    estimated on history + this sample (so it is not starved of history) and only applied to this sample.
    daily_gross: the same sleeves before costs; they use the NET book's factor ('same leverage path').
    scale_without_flat_days: the factor when only sessions with an open position count (a sensitivity, see DEFINITIONS)."""
    def table(daily):                                    # a sleeve without a trade has no dates at all: flat on the days of the others
        traded = {name: s for name, s in daily.items() if len(s)}
        return pd.DataFrame(traded, index=None if traded else pd.DatetimeIndex([])).sort_index().reindex(columns=list(daily)).fillna(0.0).astype(float)
    aligned = table(daily_net)
    equal_avg = aligned.mean(axis=1)
    full = pd.DataFrame(history_net).sort_index().fillna(0.0).add(aligned, fill_value=0.0) if history_net else aligned
    scale = metrics_lib.vol_target(full.mean(axis=1), target=target, lookback=lookback).reindex(equal_avg.index)
    held = full.ne(0.0).any(axis=1)                      # a flat session has a return of exactly 0 in every sleeve
    out = {"aligned_net": aligned, "equal_avg_net": equal_avg, "scale": scale, "vol_targeted_net": equal_avg * scale,
           "scale_without_flat_days": metrics_lib.vol_target(full.mean(axis=1), target=target, lookback=lookback,
                                                             in_position=held).reindex(equal_avg.index)}
    if daily_gross is not None:
        aligned_g = table(daily_gross).reindex(aligned.index).fillna(0.0)
        out["equal_avg_gross"] = aligned_g.mean(axis=1)
        out["vol_targeted_gross"] = out["equal_avg_gross"] * scale
    return out


def summarize_sample(runs: dict, names, legs_by_name: dict, store, costs: CostModel, base_notional: float = BASE_NOTIONAL,
                     history_net: dict | None = None) -> tuple:
    """Everything the headline file says about one sample. Returns (block, series):
    block  - nested dict of numbers (goes into headline.json);
    series - the daily return series behind them (for the PNGs / CSVs).
    legs_by_name, store and costs are those of the runs; they price the orders the volatility target adds."""
    block = {"sleeves": {}}
    series = {"net": {}, "gross": {}}
    all_trades_net = []
    exposures = {}                                       # per sleeve: sum of |weight| of the positions open each session
    for name in names:
        net, gross = runs[name]
        ex_net, ex_gross = executed(net), executed(gross)
        daily_net = net.daily["net_ret"] if len(net.daily) else pd.Series(dtype=float)
        daily_gross = gross.daily["gross_ret"] if len(gross.daily) else pd.Series(dtype=float)
        series["net"][name], series["gross"][name] = daily_net, daily_gross
        exposures[name] = net.daily["exposure"] if len(net.daily) else pd.Series(dtype=float)
        tn = ex_net["net_ret"] if len(ex_net) else pd.Series(dtype=float)
        tg = ex_gross["gross_ret"] if len(ex_gross) else pd.Series(dtype=float)
        net_stats, gross_stats = stats_block(daily_net, tn), stats_block(daily_gross, tg)
        idx = net.daily.index if len(net.daily) else pd.DatetimeIndex([])
        turnover = book_turnover(net.trades, idx, capital=base_notional, base_notional=base_notional)
        n_built = int(len(net.trades))
        all_trades_net.append(net.trades.assign(sleeve_key=name))
        block["sleeves"][name] = {
            "span": {"first_day": idx.min() if len(idx) else None, "last_day": idx.max() if len(idx) else None,
                     "n_sessions": int(len(idx))},
            "trades": {"rows_from_engine": n_built, "executed": int(len(ex_net)), "skipped": dict(sorted(net.skip_counts.items())),
                       "share_long_basket": float((ex_net["weight"] > 0).mean()) if len(ex_net) else float("nan"),
                       "mean_abs_weight": float(ex_net["weight"].abs().mean()) if len(ex_net) else float("nan")},
            "net": net_stats,
            "gross": gross_stats,
            "costs": {
                "ann_return_drag": gross_stats["ann_return"] - net_stats["ann_return"],
                "mean_cost_per_trade_bps_of_long_leg": (-float(ex_net["cost_ret"].mean()) * 1e4) if len(ex_net) else float("nan"),
                "total_cost_usd_on_base_notional": float(-net.daily["cost_pnl"].sum()) if len(net.daily) else 0.0,
            },
            "turnover": turnover,
            "invested_share_of_sessions": float((net.daily["exposure"] > 0).mean()) if len(net.daily) else float("nan"),
        }
    trades_all = pd.concat(all_trades_net, ignore_index=True) if all_trades_net else pd.DataFrame()
    pooled_ex = executed_frame(trades_all)

    comb = combine_sleeves(series["net"], series["gross"], history_net=history_net)
    n_sleeves = len(list(names))
    capital = n_sleeves * base_notional
    full_idx = comb["equal_avg_net"].index
    leg_table = pd.concat([metrics_lib.trade_legs(runs[name][0].trades, legs_by_name[name], store, base_notional) for name in names],
                          ignore_index=True)
    scaling = metrics_lib.scaling_costs(leg_table, comb["scale"], costs, capital)
    comb["vol_targeted_net_scaling_costs_charged"] = comb["vol_targeted_net"] - scaling
    no_flat = comb["scale_without_flat_days"]
    comb["vol_targeted_net_without_flat_days"] = comb["equal_avg_net"] * no_flat - metrics_lib.scaling_costs(leg_table, no_flat, costs, capital)
    vt_net, vt_gross = comb["vol_targeted_net"].dropna(), comb["vol_targeted_gross"].dropna()
    pooled_net = pooled_ex["net_ret"] if len(pooled_ex) else pd.Series(dtype=float)
    pooled_gross = pooled_ex["gross_ret"] if len(pooled_ex) else pd.Series(dtype=float)
    scale_valid = comb["scale"].dropna()
    book_exposure = pd.DataFrame(exposures).sort_index().fillna(0.0).sum(axis=1)       # > 0: at least one position is open

    def invested_share(index) -> float:
        return float((book_exposure.reindex(index).fillna(0.0) > 0).mean()) if len(index) else float("nan")

    def cost_block(net_stats: dict, gross_stats: dict) -> dict:
        """Same keys as a sleeve's 'costs' block. The gross book uses the net book's leverage path, so the drag is the cost
        that was charged (for 'vol_targeted' that is without the scaling costs)."""
        return {"ann_return_drag": gross_stats["ann_return"] - net_stats["ann_return"],
                "mean_cost_per_trade_bps_of_long_leg": (-float(pooled_ex["cost_ret"].mean()) * 1e4) if len(pooled_ex) else float("nan")}

    vt_net_stats, vt_gross_stats = stats_block(vt_net, pooled_net), stats_block(vt_gross, pooled_gross)
    vt_paid_stats = stats_block(comb["vol_targeted_net_scaling_costs_charged"].dropna(), pooled_net)
    ea_net_stats, ea_gross_stats = stats_block(comb["equal_avg_net"], pooled_net), stats_block(comb["equal_avg_gross"], pooled_gross)
    block["combined"] = {
        "sleeves": list(names),
        "note": ("trade statistics (n_trades, hit_rate, mean_trade, t-stats) pool the executed trades of all sleeves, "
                 "unscaled; Sharpe / drawdown / return statistics are on the daily book"),
        "vol_targeted": {
            "label": f"{VOL_TARGET_LABEL}; net as registered, scaling costs not charged",
            "span": {"first_day": vt_net.index.min() if len(vt_net) else None,
                     "last_day": vt_net.index.max() if len(vt_net) else None, "n_sessions": int(len(vt_net))},
            "net": vt_net_stats,
            "gross": vt_gross_stats,
            "costs": cost_block(vt_net_stats, vt_gross_stats),
            "turnover": book_turnover(trades_all, full_idx, capital=capital, scale=comb["scale"], base_notional=base_notional),
            "invested_share_of_sessions": invested_share(vt_net.index),
            "leverage_factor": {
                "target_annual_vol": VOL_TARGET, "lookback_sessions": VOL_LOOKBACK, "cap": VOL_CAP,
                "mean": float(scale_valid.mean()) if len(scale_valid) else float("nan"),
                "median": float(scale_valid.median()) if len(scale_valid) else float("nan"),
                "min": float(scale_valid.min()) if len(scale_valid) else float("nan"),
                "max": float(scale_valid.max()) if len(scale_valid) else float("nan"),
                "share_of_days_at_cap": float((scale_valid >= VOL_CAP - 1e-9).mean()) if len(scale_valid) else float("nan"),
            },
        },
        "equal_average_unscaled": {
            "label": "Combined book, unscaled equal average",
            "span": {"first_day": full_idx.min() if len(full_idx) else None,
                     "last_day": full_idx.max() if len(full_idx) else None, "n_sessions": int(len(full_idx))},
            "net": ea_net_stats,
            "gross": ea_gross_stats,
            "costs": cost_block(ea_net_stats, ea_gross_stats),
            "turnover": book_turnover(trades_all, full_idx, capital=capital, base_notional=base_notional),
            "invested_share_of_sessions": invested_share(full_idx),
        },
        "sleeve_correlation_net_daily": comb["aligned_net"].corr().round(6).to_dict(),
    }
    vt = block["combined"]["vol_targeted"]
    block["combined"]["vol_targeted_scaling_costs_charged"] = {
        "label": f"{VOL_TARGET_LABEL}; net with the scaling costs charged",
        "span": vt["span"], "net": vt_paid_stats, "gross": vt_gross_stats, "costs": cost_block(vt_paid_stats, vt_gross_stats),
        "scaling_costs_ann_return": float(scaling.reindex(vt_net.index).mean() * PERIODS) if len(vt_net) else float("nan"),
        "turnover": vt["turnover"], "invested_share_of_sessions": vt["invested_share_of_sessions"],
    }
    nf_net = comb["vol_targeted_net_without_flat_days"].dropna()
    block["combined"]["vol_targeted_without_flat_days"] = {
        "label": f"{VOL_TARGET_LABEL}; volatility of the sessions with a position only (sensitivity, not registered), scaling costs charged",
        "span": {"first_day": nf_net.index.min() if len(nf_net) else None, "last_day": nf_net.index.max() if len(nf_net) else None,
                 "n_sessions": int(len(nf_net))},
        "net": stats_block(nf_net, pooled_net),
        "turnover": book_turnover(trades_all, full_idx, capital=capital, scale=no_flat, base_notional=base_notional),
    }
    series["combined"] = comb
    return block, series


def executed_frame(trades: pd.DataFrame) -> pd.DataFrame:
    if len(trades) == 0:
        return trades
    return trades[trades["skipped_reason"].fillna("") == ""]


# ----------------------------------------------------------------------------------------------- is the price file long enough?
def last_price_day(frame: pd.DataFrame, last_date: str) -> str:
    """The last day, at most `last_date`, up to which EVERY ticker has prices."""
    used = frame[frame["date"] <= pd.Timestamp(last_date)]
    return str(used.groupby("ticker")["date"].max().min().date())


def require_prices(frame: pd.DataFrame, trades_by_name: dict, legs_by_name: dict, last_date: str) -> None:
    """Stop when a ticker's prices end before the last session a trade needs. The engine would only skip those trades or
    close them early, so an old price file would quietly change the sample. A trade that runs past `last_date` is skipped
    by rule and needs nothing."""
    needed = {}                                                              # symbol -> last session a trade needs it
    for name, trades in trades_by_name.items():
        legs = legs_by_name[name]
        symbols = list(legs.long_basket) + ([] if legs.hedge_mode == "none" else list(legs.hedge))
        for t in trades:
            exit_day = step2_sleeves.trade_window(t)[1]
            if exit_day <= pd.Timestamp(last_date) and t.weight:
                for sym in engine_lib._active_symbols(symbols, legs.universe_filter, engine_lib._to_naive_date(t.info_ts)):
                    needed[sym] = max(exit_day, needed.get(sym, exit_day))
    have = frame.groupby("ticker")["date"].max()
    short = [f"{sym}: prices end {have[sym].date() if sym in have else 'nowhere (no rows)'}, a trade needs {day.date()}"
             for sym, day in sorted(needed.items()) if sym not in have or have[sym] < day]
    if short:
        raise RuntimeError("the price data stop too early, so trades would drop out of the sample or be closed early:\n  "
                           + "\n  ".join(short) + "\n  Run again with --refresh to download the prices again.")


# ----------------------------------------------------------------------------------------------- the liquidity study, next to the headline
def liquidity_check(runs: dict, names, trades_by_name: dict, legs_by_name: dict, store, costs: CostModel, sample: str,
                    base_notional: float = BASE_NOTIONAL, history_net: dict | None = None) -> dict:
    """What the project's own liquidity study says about the headline: the size it found room for, and the net Sharpe of
    the SAME trades with the half-spreads it measured (Step 3's net_multivenue). For information: the registered numbers
    do not change. The spreads need results/tables/liquidity_*.csv."""
    from src.step3_costs import build_multivenue_cost_model
    from src.step3d_holdout_liquidity import DEV as study
    out = {"usd_per_side": {"traded_at_weight_1": base_notional, "fits_10pct_of_opening_and_closing_auctions": study["auction_base"],
                            "fits_10pct_of_first_and_last_hour": study["worked_base"]}}
    try:
        measured = build_multivenue_cost_model(costs)
    except ValueError as exc:                                # an implausible spread table never stops the headline
        measured, out["net_multivenue"] = None, f"not available: {exc}"
    else:
        if measured is None:
            out["net_multivenue"] = "not available: no liquidity-study spreads in results/tables/liquidity_*.csv"
    if measured is None:
        return out
    recosted = {name: (run_trades(trades_by_name[name], legs_by_name[name], store, measured, base_notional=base_notional,
                                  sample=sample), runs[name][1]) for name in names}
    block, _series = summarize_sample(recosted, names, legs_by_name, store, measured, base_notional, history_net)
    comb = block["combined"]
    out["net_multivenue"] = {
        "half_spread_bps": dict(sorted(measured.half_spread_bps.items())),
        "sharpe": {**{name: block["sleeves"][name]["net"]["sharpe"] for name in names},
                   "combined_unscaled": comb["equal_average_unscaled"]["net"]["sharpe"],
                   "combined_vol_targeted": comb["vol_targeted"]["net"]["sharpe"],
                   "combined_vol_targeted_scaling_costs_charged": comb["vol_targeted_scaling_costs_charged"]["net"]["sharpe"]}}
    return out


def liquidity_text(check: dict) -> str:
    """liquidity_check() in plain words, printed under the headline table."""
    usd, mv = check["usd_per_side"], check["net_multivenue"]
    lines = ["Size and spread check with the project's own liquidity study (2018-2024 days):",
             f"  size  : ${usd['traded_at_weight_1']:,.0f} per side at weight 1 is traded above. 10% of the opening and closing auctions fits "
             f"${usd['fits_10pct_of_opening_and_closing_auctions']:,.0f}, 10% of the first and last hour ${usd['fits_10pct_of_first_and_last_hour']:,.0f}."]
    if isinstance(mv, str):
        lines.append(f"  spread: net Sharpe with the study's half-spreads (net_multivenue) {mv}")
    else:
        lines.append("  spread: net Sharpe with the study's half-spreads (net_multivenue; "
                     + ", ".join(f"{k} {v:.1f} bp" for k, v in mv["half_spread_bps"].items()) + "): "
                     + ", ".join(f"{k} {v:.2f}" for k, v in mv["sharpe"].items()))
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------- out of sample
def files_changed_since_freeze() -> list | None:
    """Data and code files that differ from the freeze behind the one holdout run (src/step8_holdout.py); None when there
    is no freeze file here (a fresh clone). Data first: the warning shows five names, and a changed input table moves the
    numbers."""
    from src import step8_holdout as step8
    if not step8.FROZEN_SPEC.exists():
        return None
    return step8.check_frozen_data() + step8.check_frozen_code()


def log_holdout_look(out_dir: Path, arguments: list) -> None:
    """Add one line to <output folder>/holdout_looks.csv. Called BEFORE the holdout is computed: every run overwrites
    headline.json, and without this list nobody could say how often the holdout was looked at."""
    changed = files_changed_since_freeze()
    path = out_dir / "holdout_looks.csv"
    pd.DataFrame([{"started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "arguments": " ".join(arguments),
                   "files_changed_since_the_holdout_freeze": "no freeze file here" if changed is None else "; ".join(changed)}]
                 ).to_csv(path, mode="a", header=not path.exists(), index=False, lineterminator="\n")


def run_out_of_sample(configs: list, frame: pd.DataFrame, costs: CostModel, dev_series_net: dict, log) -> tuple:
    """The out-of-sample (holdout) section: trades that are NOT fully inside the development sample (D20), run once.
    LOCKED: raises PermissionError unless RUN_HOLDOUT=1. Prices are not cut off at DEV_END here (the holdout is
    allowed to see them); signals still use only past months. Returns (block, series, runs, liquidity check), the same
    four things run_in_sample() returns."""
    if not allow_holdout():
        raise PermissionError("The out-of-sample section is locked: set RUN_HOLDOUT=1 (src.config.allow_holdout()) "
                              "after ALL training is finished (docs/DECISIONS.md D44). It runs once.")
    names = [c["name"] for c in configs]
    log(f"OUT-OF-SAMPLE (holdout) is UNLOCKED: building trades for signal months after {DEV_END[:7]} ...")
    trades = build_unlocked_trades(configs)
    legs = {cfg["name"]: step2_sleeves.build_legs(cfg) for cfg in configs}
    require_prices(frame, trades, legs, HOLDOUT_END)
    store = step4_execution.make_price_source("free", frame=frame, last_date=HOLDOUT_END)       # a fixed window: same numbers whenever it is run
    runs = run_sample(names, trades, legs, store, costs, sample="holdout")
    checks = assert_fills_after_information(runs, sample="holdout")
    block, series = summarize_sample(runs, names, legs, store, costs, history_net=dev_series_net)
    block["period"] = (f"trades not fully inside the development sample (window reaching {HOLDOUT_START} or later), "
                       f"priced with data up to {HOLDOUT_END}; a trade still open on {HOLDOUT_END} is skipped, not guessed")
    block["data"] = {"prices_used_through": last_price_day(frame, HOLDOUT_END),
                     "price_data_sha256": free_prices.data_fingerprint(frame, HOLDOUT_END)}
    block["integrity_checks"] = checks
    changed = files_changed_since_freeze()
    block["files_changed_since_the_holdout_freeze"] = "no freeze file here" if changed is None else changed
    if changed:                                              # print, not log: --quiet must not hide it
        print("WARNING: this is NOT the frozen holdout run. Files that differ from results/frozen_spec.json or are not in it: " + ", ".join(changed[:5])
              + (f" and {len(changed) - 5} more (all are listed in headline.json)" if len(changed) > 5 else ""))
    return block, series, runs, liquidity_check(runs, names, trades, legs, store, costs, "holdout", history_net=dev_series_net)


# ----------------------------------------------------------------------------------------------- tables for the files
def flat_rows(section: str, block: dict) -> list:
    """headline.csv rows: one per (section, book, cost)."""
    rows = []

    def add(book, cost, stats, turnover, span, extra=None):
        rows.append({"section": section, "book": book, "cost": cost,
                     "sharpe": stats["sharpe"], "max_drawdown": stats["max_drawdown"],
                     "ann_return": stats["ann_return"], "ann_vol": stats["ann_vol"], "calmar": stats["calmar"],
                     "turnover_two_way_x_per_year": turnover["two_way_x_per_year"],
                     "turnover_one_way_x_per_year": turnover["one_way_x_per_year"],
                     "n_trades": stats["n_trades"], "hit_rate": stats["hit_rate"], "mean_trade": stats["mean_trade"],
                     "trade_t_stat": stats["trade_t_stat"], "first_day": span["first_day"], "last_day": span["last_day"],
                     "n_sessions": span["n_sessions"], **(extra or {})})

    for name, sleeve in block["sleeves"].items():
        for cost in ("net", "gross"):
            add(name, cost, sleeve[cost], sleeve["turnover"], sleeve["span"])
    vt = block["combined"]["vol_targeted"]
    ea = block["combined"]["equal_average_unscaled"]
    for cost in ("net", "gross"):
        add("combined_vol_targeted", cost, vt[cost], vt["turnover"], vt["span"])
    for key in ("vol_targeted_scaling_costs_charged", "vol_targeted_without_flat_days"):
        variant = block["combined"][key]
        add(f"combined_{key}", "net", variant["net"], variant["turnover"], variant["span"])
    for cost in ("net", "gross"):
        add("combined_equal_average", cost, ea[cost], ea["turnover"], ea["span"])
    return rows


def write_tables(out_dir: Path, tag: str, runs: dict, series: dict) -> None:
    """The engine's own tables (audit trail). tag is '' for in-sample or 'oos_' for the holdout."""
    for name, (net, _gross) in runs.items():
        net.trades.to_csv(out_dir / f"{tag}trades_{name}.csv", index=False)
        pd.DataFrame({"net_ret": net.daily["net_ret"], "gross_ret": runs[name][1].daily["gross_ret"],
                      "exposure": net.daily["exposure"]}).to_csv(out_dir / f"{tag}daily_{name}.csv", index_label="date")
    comb = series["combined"]
    pd.DataFrame({
        "equal_avg_net": comb["equal_avg_net"], "equal_avg_gross": comb["equal_avg_gross"],
        "leverage_factor": comb["scale"], "vol_targeted_net": comb["vol_targeted_net"],
        "vol_targeted_gross": comb["vol_targeted_gross"],
        "vol_targeted_net_scaling_costs_charged": comb["vol_targeted_net_scaling_costs_charged"],
        "leverage_factor_without_flat_days": comb["scale_without_flat_days"],
        "vol_targeted_net_without_flat_days": comb["vol_targeted_net_without_flat_days"],
    }).to_csv(out_dir / f"{tag}daily_combined.csv", index_label="date", float_format="%.10g")


def flat_runs(ret: pd.Series, min_sessions: int = 60) -> list:
    """[(first_day, last_day), ...] of every stretch of at least `min_sessions` sessions in a row where the return is
    exactly 0, i.e. no position was open (the engine writes 0 on days a book is flat)."""
    zero = (ret.fillna(0.0) == 0.0).to_numpy()
    runs, start = [], None
    for i, is_zero in enumerate(zero):
        if is_zero and start is None:
            start = i
        if start is not None and (not is_zero or i == len(zero) - 1):
            end = i if is_zero else i - 1
            if end - start + 1 >= min_sessions:
                runs.append((ret.index[start], ret.index[end]))
            start = None
    return runs


def plot_equity(series: dict, title: str, path: Path, shade_flat_of=None) -> Path:
    """Growth of $1 (top) and drawdown (bottom) for one or more daily return series; same palette and chrome as
    src/lib/plots.py (the project's validated chart style). The FIRST series is the main one: its drawdown is filled,
    the others get a thin line only. Long stretches with no open position (taken from `shade_flat_of`, a daily return
    series) are shaded and the longest one is labelled, so a flat curve is never mistaken for missing data.
    The legend gives each curve's final value."""
    import matplotlib.pyplot as plt                    # (Agg backend is already set by src.lib.plots)
    from src.lib import plots as P

    fig, (ax, ax_dd) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    for i, (label, ret) in enumerate(series.items()):
        ret = ret.fillna(0.0).sort_index()
        curve = (1.0 + ret).cumprod()
        drawdown = curve / curve.cummax().clip(lower=1.0) - 1.0       # the start value 1.0 counts as a peak
        color = P.CATEGORICAL[i % len(P.CATEGORICAL)]
        ax.plot(curve.index, curve.values, color=color, linewidth=1.6, label=f"{label} (ends at {curve.iloc[-1]:.2f})")
        ax_dd.plot(drawdown.index, 100 * drawdown.values, color=color, linewidth=1.0)
        if i == 0:
            ax_dd.fill_between(drawdown.index, 100 * drawdown.values, 0.0, color=color, alpha=0.25, linewidth=0)
    flat = flat_runs(shade_flat_of) if shade_flat_of is not None else []
    for k, (first, last) in enumerate(flat):
        for panel in (ax, ax_dd):
            panel.axvspan(first, last, color=P.GRID, alpha=0.55, linewidth=0, zorder=0)
    if flat:
        first, last = max(flat, key=lambda run: run[1] - run[0])
        ax.text(first + (last - first) / 2, ax.get_ylim()[1], "no open position", ha="center", va="top",
                fontsize=8, color=P.INK_MUTED)
    ax.axhline(1.0, color=P.BASELINE, linewidth=0.8)
    ax.set_ylabel("Growth of $1")
    ax.set_title(title, fontsize=10.5)
    if len(series) > 1:
        ax.legend(loc="best", frameon=False, labelcolor=P.INK_SECONDARY, fontsize=9)       # "best" keeps it off the curves
    ax_dd.set_ylabel("Drawdown %")
    ax_dd.set_xlabel("Date")
    for panel in (ax, ax_dd):
        panel.set_facecolor(P.SURFACE)
        panel.grid(True, color=P.GRID, linewidth=0.8, zorder=0)
        panel.set_axisbelow(True)
        for side in ("top", "right"):
            panel.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            panel.spines[side].set_color(P.BASELINE)
        panel.tick_params(colors=P.INK_SECONDARY, labelsize=9)
        panel.xaxis.label.set_color(P.INK_SECONDARY)
        panel.yaxis.label.set_color(P.INK_SECONDARY)
    ax.title.set_color(P.INK)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor(P.SURFACE)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=P.SURFACE)
    plt.close(fig)
    return path


def plot_outputs(out_dir: Path, tag: str, block: dict, series: dict, log) -> list:
    """The equity-curve PNGs: one per sleeve (net vs gross), one with the three sleeves, one for the combined book.
    A plotting problem never stops the numbers; it is reported."""
    written = []

    def fmt(stats, turnover):
        return (f"Sharpe {stats['sharpe']:.2f}, max DD {100 * stats['max_drawdown']:.1f}%, "
                f"turnover {turnover['two_way_x_per_year']:.1f}x/yr, {int(stats['n_trades'])} trades (net)")

    try:
        for name, sleeve in block["sleeves"].items():
            path = out_dir / f"equity_{tag}{name}.png"
            plot_equity({"net of costs": series["net"][name], "gross": series["gross"][name]},
                        f"Sleeve {name}: {fmt(sleeve['net'], sleeve['turnover'])}", path, shade_flat_of=series["net"][name])
            written.append(path)
        comb, vt = series["combined"], block["combined"]["vol_targeted"]
        path = out_dir / f"equity_{tag}sleeves.png"
        plot_equity({name: series["net"][name] for name in block["sleeves"]},
                    "Primary sleeves, net of costs (each on its own $1M base notional)", path,
                    shade_flat_of=comb["equal_avg_net"])
        written.append(path)
        path = out_dir / f"equity_{tag}combined.png"
        plot_equity({"net, scaling costs not charged": comb["vol_targeted_net"].dropna(), "gross": comb["vol_targeted_gross"].dropna(),
                     "net, scaling costs charged": comb["vol_targeted_net_scaling_costs_charged"].dropna()},
                    f"{VOL_TARGET_LABEL}, as registered:\n{fmt(vt['net'], vt['turnover'])}", path,
                    shade_flat_of=comb["vol_targeted_net"].dropna())
        written.append(path)
    except Exception as exc:                      # a chart problem must not hide the numbers
        log(f"WARNING: plotting failed ({exc!r}); the numbers were still written")
    return written


# ----------------------------------------------------------------------------------------------- compare with the note
# (key fragment, kind, tolerance): the first fragment found in the last part of a number's path decides.
# kind "abs" = absolute difference, "rel" = relative difference. Counts must match exactly.
TOLERANCES = [
    ("n_trades", "abs", 0.0), ("executed", "abs", 0.0), ("n_sessions", "abs", 0.0), ("rows_from_engine", "abs", 0.0),
    ("hit_rate", "abs", 0.02),
    ("max_drawdown", "abs", 0.01),
    ("sharpe", "abs", 0.05),
    ("ann_return", "abs", 0.005), ("ann_vol", "abs", 0.005), ("ann_return_drag", "abs", 0.005),
    ("calmar", "abs", 0.15),
    ("t_stat", "abs", 0.2), ("p_value", "abs", 0.1),
    ("mean_trade", "abs", 0.0005),
    ("turnover", "rel", 0.03), ("x_per_year", "rel", 0.03),
]
DEFAULT_TOLERANCE = ("rel", 0.01)


def flatten_numbers(obj, prefix: str = "") -> dict:
    """{'in_sample.sleeves.A.net.sharpe': 0.41, ...} for every numeric leaf."""
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten_numbers(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out.update(flatten_numbers(v, f"{prefix}[{i}]"))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool) and obj is not None:
        out[prefix] = float(obj)
    return out


def tolerance_for(path: str) -> tuple:
    last = path.split(".")[-1]
    for fragment, kind, tol in TOLERANCES:
        if fragment in last:
            return kind, tol
    return DEFAULT_TOLERANCE


def compare_to_expected(actual: dict, expected: dict, tol_scale: float = 1.0) -> tuple[list, bool]:
    """Compare every numeric leaf under 'in_sample' / 'out_of_sample' that the expected file contains.
    Returns (rows, passed). A row is (path, expected, actual, difference, tolerance text, status) with status
    PASS, DIFF, or SKIP. SKIP is only for an out-of-sample number when this run did not compute the out-of-sample
    section; any other number that is missing from the run (a renamed sleeve, a number that became NaN) is a DIFF.
    A comparison of nothing at all does not pass."""
    wanted = {p: v for p, v in flatten_numbers(expected).items() if p.startswith(("in_sample.", "out_of_sample."))}
    have = flatten_numbers(actual)
    oos_computed = "sleeves" in (actual.get("out_of_sample") or {})
    rows, passed = [], True
    for path, exp in sorted(wanted.items()):
        if path not in have:
            if path.startswith("out_of_sample.") and not oos_computed:
                rows.append((path, exp, None, None, "", "SKIP"))
            else:
                rows.append((path, exp, None, None, "number missing from this run", "DIFF"))
                passed = False
            continue
        act = have[path]
        kind, tol = tolerance_for(path)
        tol = tol * tol_scale
        diff = abs(act - exp) if kind == "abs" else abs(act - exp) / max(abs(exp), 1e-12)
        ok = diff <= tol + 1e-12
        passed = passed and ok
        rows.append((path, exp, act, diff, f"{kind} <= {tol:g}", "PASS" if ok else "DIFF"))
    compared = any(row[5] != "SKIP" for row in rows)
    return rows, passed and compared


def print_check(rows: list, passed: bool, expected: dict, actual: dict, tol_scale: float) -> None:
    """Print the --check verdict. Always printed (even with --quiet): PASS / DIFF is the point of the command."""
    n_diff = sum(1 for r in rows if r[5] == "DIFF")
    n_skip = sum(1 for r in rows if r[5] == "SKIP")
    for path, exp, act, diff, tol, status in rows:
        if status != "PASS":
            shown = "not in this run" if act is None else f"actual {act:.6g}, difference {diff:.3g}, tolerance {tol}"
            print(f"  {status:4s} {path}: expected {exp:.6g}, {shown}")
    exp_hash = expected.get("data", {}).get("price_data_sha256") if isinstance(expected.get("data"), dict) else None
    act_hash = actual.get("data", {}).get("price_data_sha256")
    if exp_hash and act_hash and exp_hash != act_hash:
        print("  NOTE: the Yahoo price data of this run differs from the data the expected numbers were made with "
              "(price_data_sha256 differs): small DIFFs can come from Yahoo revising old prices")
    exp_costs = ((expected.get("spec") or {}).get("costs") or {}).get("half_spread_source")
    act_costs = ((actual.get("spec") or {}).get("costs") or {}).get("half_spread_source")
    if exp_costs and act_costs and exp_costs != act_costs:
        print(f"  NOTE: cost model differs from the one behind the expected numbers (expected: {exp_costs}; this run: {act_costs})")
    tol_text = "; ".join(f"{frag} {kind} {tol:g}" for frag, kind, tol in TOLERANCES) + f"; other numbers rel {DEFAULT_TOLERANCE[1]:g}"
    print(f"  tolerances (x{tol_scale:g}): {tol_text}")
    n_compared = len(rows) - n_skip
    if passed:
        print(f"CHECK PASS: {n_compared} numbers compared with the expected numbers, all within tolerance"
              + (f" ({n_skip} skipped: not part of this run)" if n_skip else ""))
    elif n_compared == 0:
        print("CHECK FAILED: nothing was compared. The expected file has no in_sample / out_of_sample number that this run computed")
    else:
        print(f"CHECK DIFF: {n_diff} of {n_compared} numbers are outside tolerance")


# ----------------------------------------------------------------------------------------------- the whole pipeline
def spec_block(configs: list, costs: CostModel, half_spread_source: str = "data/half_spread.csv (measured)") -> dict:
    return {
        "sleeves": {c["name"]: {"sleeve": c["sleeve"], "basket": list(CORE), "hedge": list(c["hedge"]),
                                "hedge_mode": c["hedge_mode"], "description": c["notes"]} for c in configs},
        "fills": DEFINITIONS["fills"],
        "base_notional_usd": BASE_NOTIONAL,
        "costs": describe_costs(costs, half_spread_source),
        "combination": (f"equal average of the sleeves' daily net returns, then x min(cap, target / trailing realized vol): "
                        f"target {VOL_TARGET:.0%} a year, {VOL_LOOKBACK}-session volatility lagged one day, cap {VOL_CAP:g}"),
        "assumption_sleeve_B": ("B_live assumes live ADS-B tracking reproduces the FAA TFMSC long-range count on the first "
                                "trading day of the next month (HANDOFF Sleeve B note (i)); an assumption, not a measured fact"),
        "regime": ("primary spec: D48 policy-based COVID mask (Nevada closure order -> later of Nevada lifting its limits / "
                   "US lifting its air-travel bans; no entries while RESTRICTED; open positions exit at the next open after "
                   "the closure announcement; RESTRICTED months leave the z history as they occur); B_live's national "
                   "control enters at its own public date (D47). Variants REPLACE the mask and are reported elsewhere"),
    }


def data_block(frame: pd.DataFrame, last_date: str) -> tuple[dict, dict]:
    """(deterministic block for headline.json, volatile details for run_info.json)."""
    dev = frame[frame["date"] <= pd.Timestamp(last_date)]
    report = free_prices.validate_prices(dev)
    adj = {t: free_prices.adj_close_check(g.sort_values("date").reset_index(drop=True))
           for t, g in dev.groupby("ticker", sort=True)}
    worst = max((v["max_rel_diff"] for v in adj.values() if math.isfinite(v["max_rel_diff"])), default=float("nan"))
    block = {
        "source": free_prices.SOURCE_TEXT,
        "tickers": sorted(frame["ticker"].unique()),
        "prices_used_through": last_price_day(frame, last_date),
        "price_data_sha256": free_prices.data_fingerprint(frame, last_date),
        "rows_per_ticker_in_sample": {t: v["rows"] for t, v in report["per_ticker"].items()},
        "price_quality_issues_in_sample": report["issues"],
        "adjusted_close_rebuild_matches_yahoo_within_1e-4": bool(worst <= 1e-4) if math.isfinite(worst) else None,
        "splits_and_dividends": ("open/high/low/close/volume/dividends are AS TRADED (Yahoo's split adjustment is undone, "
                                 "src/lib/free_prices.unsplit); the engine's adj_close is rebuilt from as-traded closes, "
                                 "as-paid dividends and splits (total return) and checked against Yahoo's own"),
    }
    volatile = {"adjusted_close_check_vs_yahoo": adj, "price_report": report["per_ticker"]}
    return block, volatile


def run_in_sample(configs: list, trades_by_name: dict, legs_by_name: dict, frame: pd.DataFrame, costs: CostModel,
                  log, base_notional: float = BASE_NOTIONAL) -> tuple:
    """Prices cut at DEV_END -> engine(sample='dev') for every sleeve, net and gross -> checks -> summary."""
    names = [c["name"] for c in configs]
    require_prices(frame, trades_by_name, legs_by_name, DEV_END)
    store = step4_execution.make_price_source("free", frame=frame, last_date=DEV_END)
    runs = run_sample(names, trades_by_name, legs_by_name, store, costs, sample="dev", base_notional=base_notional)
    checks = assert_fills_after_information(runs, sample="dev")
    block, series = summarize_sample(runs, names, legs_by_name, store, costs, base_notional=base_notional)
    covid_hits = getattr(step2_sleeves, "covid_window_hits", None)         # Step 2's own count of D32-affected trades
    for name in names:
        counts = block["sleeves"][name]["trades"]
        hits = covid_hits(runs[name][0].trades) if covid_hits is not None else []
        counts["overlapping_covid_window_n"] = len(hits)
        counts["overlapping_covid_window_signal_months"] = hits
        counts["overlapping_mgm_bid_window_n"] = sum(
            1 for tr in trades_by_name[name] if tr.meta.get("flags", {}).get("mgm_bid_overlap"))
    block["period"] = {"nominal": f"{IN_SAMPLE_NOMINAL[0]}..{IN_SAMPLE_NOMINAL[1]}",
                       "rule": f"a trade is in-sample only if its whole window (entry fill to exit close) is on or before {DEV_END} (D20)"}
    block["integrity_checks"] = checks
    return block, series, runs, liquidity_check(runs, names, trades_by_name, legs_by_name, store, costs, "dev", base_notional)


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="python -m src.reproduce", description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--refresh", action="store_true", help="download the Yahoo prices again (default: use data/public_prices/)")
    p.add_argument("--check", action="store_true", help="compare with docs/quant_note/expected_numbers.json and print PASS / DIFF")
    p.add_argument("--expected", default=str(EXPECTED_JSON), help="file for --check (default: %(default)s)")
    p.add_argument("--tol-scale", type=float, default=1.0, help="multiply every --check tolerance by this (default 1)")
    p.add_argument("--write-expected", nargs="?", const=str(EXPECTED_JSON), default=None, metavar="PATH",
                   help="write this run's in-sample numbers as the expected-numbers file (the note build uses this)")
    p.add_argument("--variant", default=None, metavar="SUFFIX",
                   help="run the same three sleeves' variant configs of src/step2_sleeves.py instead (e.g. "
                        "skip_covid_window_trades); written to <out>/variant_<SUFFIX>/. Default: the primary spec")
    p.add_argument("--out", default=str(OUT_DIR), help="output folder (default: %(default)s)")
    p.add_argument("--cache", default=str(free_prices.CACHE_DIR), help="price cache folder (default: %(default)s)")
    p.add_argument("--inputs", action="store_true", help="list the input files this command needs, where each comes from, "
                                                         "and which are present; then stop")
    p.add_argument("--default-half-spreads", action="store_true",
                   help="no data/half_spread.csv (Databento): use the HANDOFF fallback of 3 bp for every name. NOT the note's costs")
    p.add_argument("--no-plots", action="store_true", help="skip the PNG charts")
    p.add_argument("--quiet", action="store_true", help="print only the final table")
    return p.parse_args(argv)


def format_table(block: dict) -> str:
    """The plain-text headline table printed at the end."""
    width = max(len(f"{VOL_TARGET_LABEL}:"), *[len(f"{name} (net)") for name in block["sleeves"]])
    head = f"{'book':{width}s} {'trades':>6s} {'hit':>6s} {'Sharpe':>7s} {'maxDD':>8s} {'annRet':>8s} {'turnover':>9s} {'meanTrade':>10s}"
    lines = [head, "-" * len(head)]

    def line(label, stats, turnover):
        lines.append(f"{label:{width}s} {int(stats['n_trades']):6d} {100 * stats['hit_rate']:5.1f}% {stats['sharpe']:7.2f} "
                     f"{100 * stats['max_drawdown']:7.1f}% {100 * stats['ann_return']:7.1f}% {turnover['two_way_x_per_year']:8.1f}x "
                     f"{1e4 * stats['mean_trade']:8.1f}bp")

    for name, s in block["sleeves"].items():
        line(f"{name} (net)", s["net"], s["turnover"])
    ea = block["combined"]["equal_average_unscaled"]
    line("Combined book, unscaled equal average (net)", ea["net"], ea["turnover"])
    vt, paid = block["combined"]["vol_targeted"], block["combined"]["vol_targeted_scaling_costs_charged"]
    lines.append(f"{VOL_TARGET_LABEL}:")
    line("  net, as registered (scaling costs not charged)", vt["net"], vt["turnover"])
    line("  net, scaling costs charged", paid["net"], paid["turnover"])
    no_flat = block["combined"]["vol_targeted_without_flat_days"]
    line("  same, volatility without flat days (not registered)", no_flat["net"], no_flat["turnover"])
    if no_flat["span"]["first_day"] not in (None, vt["span"]["first_day"]):        # not the same days as the rows above
        lines[-1] += f"  from {pd.Timestamp(no_flat['span']['first_day']).date()} on"
    line("  gross", vt["gross"], vt["turnover"])
    return "\n".join(lines)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.inputs:
        print("Input files for the in-sample headline (the Yahoo prices are downloaded by this command itself):")
        print(inputs_report())
        return 0
    if args.variant and allow_holdout():
        print("reproduce: refused. The holdout is unlocked (RUN_HOLDOUT=1) and it may be computed for the frozen primary spec only, "
              "not for a variant. Unset RUN_HOLDOUT to run the variant in-sample.")
        return 2
    missing = missing_inputs(default_half_spreads=args.default_half_spreads)
    if missing:
        print("reproduce: cannot run yet. The public repository is code only (docs/DECISIONS.md D50), so "
              f"{len(missing)} input file(s) must be built first:\n")
        print(inputs_report(only_missing=True))
        print("\nThe free Yahoo Finance prices are the only input this command fetches for you. "
              "Run `python -m src.reproduce --inputs` to see this list again.")
        return 2
    log = Clock(args.quiet)
    out_dir = Path(args.out) / (f"variant_{args.variant}" if args.variant else "")
    out_dir.mkdir(parents=True, exist_ok=True)

    what = "primary spec" if args.variant is None else f"VARIANT {args.variant} of the primary sleeves"
    log(f"reproduce: {what} (A, B_live, C20), next-session-open fills, free daily prices, net of costs")
    log("step 1/6  trade lists from the pre-registered sleeve code (src/step2_sleeves.py -> src/lib/sleeves.py)")
    configs = primary_configs(args.variant)
    md = sleeves_lib.load_model_data()                        # development months only (<= 2024-12)
    trades_by_name, legs_by_name = build_dev_trades(configs, md)
    log("          " + ", ".join(f"{n}: {len(t)} planned trades" for n, t in trades_by_name.items()))

    log("step 2/6  free daily prices (Yahoo Finance via yfinance, cached in data/public_prices/)")
    tickers = sorted(set(CORE) | {h for c in configs for h in c["hedge"]})
    frame = free_prices.fetch_prices(tickers, cache_dir=args.cache, refresh=args.refresh,
                                     need_through=HOLDOUT_END if allow_holdout() else DEV_END, log=log)
    data, volatile_data = data_block(frame, DEV_END)
    for issue in data["price_quality_issues_in_sample"]:
        log(f"          price QC: {issue}")

    log("step 3/6  cost model (src/lib/costs.py + measured half-spreads, data/half_spread.csv)")
    if args.default_half_spreads:
        costs = headline_cost_model(half_spreads={})
        half_spread_source = "NOT the headline costs: 3 bp default for every name (--default-half-spreads)"
        log("          --default-half-spreads: every name pays the 3 bp default half-spread; the note's numbers use the "
            "measured MGM / WYNN values, so expect small differences")
    else:
        costs = headline_cost_model()
        half_spread_source = "data/half_spread.csv (measured)"

    log("step 4/6  engine: every sleeve net and gross, in-sample only (prices cut at " + DEV_END + ")")
    in_block, in_series, in_runs, in_liquidity = run_in_sample(configs, trades_by_name, legs_by_name, frame, costs, log)
    log(f"          integrity checks passed for {in_block['integrity_checks']['trades_checked']} executed trades "
        f"(no fill before its information time; fills = {in_block['integrity_checks']['fill_sources']})")

    out_block = {"status": "not run: RUN_HOLDOUT is not 1 (docs/DECISIONS.md D44 - the holdout is run once, after all training)"}
    out_series = out_runs = out_liquidity = None
    if allow_holdout():
        log("step 5/6  out-of-sample (holdout) section")
        log_holdout_look(out_dir, sys.argv[1:] if argv is None else list(argv))
        out_block, out_series, out_runs, out_liquidity = run_out_of_sample(configs, frame, costs, in_series["net"], log)
    else:
        log("step 5/6  out-of-sample section: locked (RUN_HOLDOUT is not 1) -- not computed")

    log("step 6/6  writing results/headline/")
    headline = {
        "schema_version": SCHEMA_VERSION,
        "title": "Headline reproduction: primary spec, next-session-open fills, free daily prices, net of costs"
                 if args.variant is None else
                 f"Variant '{args.variant}' of the primary sleeves: next-session-open fills, free daily prices, net of costs",
        "variant": args.variant,
        "spec": spec_block(configs, costs, half_spread_source),
        "data": data,
        "in_sample": in_block,
        "out_of_sample": out_block,
        # outside in_sample on purpose: --check must not depend on whether the liquidity study's tables are on this machine
        "liquidity_check": {"in_sample": in_liquidity, "out_of_sample": out_liquidity},
        "definitions": DEFINITIONS,
    }
    write_json(out_dir / "headline.json", headline)
    rows = flat_rows("in_sample", in_block)
    if out_series is not None:
        rows += flat_rows("out_of_sample", out_block)
    pd.DataFrame(rows).to_csv(out_dir / "headline.csv", index=False, float_format="%.8g", lineterminator="\n")
    write_tables(out_dir, "", in_runs, in_series)
    if out_series is not None:
        write_tables(out_dir, "oos_", out_runs, out_series)
    if not args.no_plots:
        plot_outputs(out_dir, "", in_block, in_series, log)
        if out_series is not None:
            plot_outputs(out_dir, "oos_", out_block, out_series, log)
    write_json(out_dir / "run_info.json", {
        "python": sys.version.split()[0], "platform": platform.platform(), "pandas": pd.__version__, "numpy": np.__version__,
        "seconds": round(log.seconds(), 1), "arguments": sys.argv[1:] if argv is None else list(argv),
        "data_details": volatile_data, "holdout_unlocked": allow_holdout(),
    })

    print()
    print("IN-SAMPLE (trades fully inside " + f"{IN_SAMPLE_NOMINAL[0]}..{IN_SAMPLE_NOMINAL[1]}), net of costs unless marked gross")
    print(format_table(in_block))
    print()
    print(liquidity_text(in_liquidity))
    print(f"\nWrote {out_dir / 'headline.json'}, headline.csv, equity_*.png, trades_*.csv, daily_*.csv")

    status = 0
    if args.write_expected:
        target = Path(args.write_expected)
        write_json(target, {"schema_version": SCHEMA_VERSION, "data": {"price_data_sha256": data["price_data_sha256"]},
                            "spec": {"costs": {"half_spread_source": half_spread_source}}, "in_sample": in_block})
        log(f"wrote the expected numbers to {target}")
    if args.check:
        expected_path = Path(args.expected)
        if not expected_path.exists():
            print(f"CHECK: {expected_path} does not exist yet (the quant-note build writes it from results/headline/headline.json) "
                  "-- nothing to compare")
        else:
            expected = json.loads(expected_path.read_text(encoding="utf-8"))
            actual = jsonable(headline)
            rows_check, passed = compare_to_expected(actual, expected, args.tol_scale)
            print_check(rows_check, passed, expected, actual, args.tol_scale)
            status = 0 if passed else 1
    log(f"done in {log.seconds():.0f} s")
    return status


if __name__ == "__main__":
    sys.exit(main())
