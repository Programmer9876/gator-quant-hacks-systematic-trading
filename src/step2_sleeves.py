"""
step2_sleeves.py -- Step 2: build the HANDOFF sleeves and run them GROSS through the real engine.

Owned files (per the job spec): this script, tests/test_step2_sleeves.py,
results/tables/trades_<config>.csv, results/tables/daily_<config>.csv,
results/tables/sleeves_gross.csv, results/plots/step2_<config>.png,
results/checkpoint_step2.md.

What this does, in plain language
----------------------------------
For each sleeve config in CONFIGS (3 primary + variants -- see HANDOFF.md "Step 2" and
notes/ANALYSIS_PLAN.md "Step 2"):
  1. build its trade list with src.lib.sleeves.build_sleeve_A/B/C (another job's module, used
     as-is -- it already does the z-scoring, timing and MGM-bid tagging per notes/DECISIONS.md D3/D4),
     then apply this config's own filters (MGM-bid, COVID -- see below),
  2. run those trades through src.lib.engine.run_trades with CostModel.zero() (GROSS -- Step 3
     adds real costs), base_notional $1,000,000, sample="dev" (RULES: development sample only),
  3. summarize the daily/trade returns with src.lib.metrics.summarize(),
  4. write the trade list, the daily P&L series and an equity/drawdown plot, and
  5. log the run (primary or variant) to results/runs.csv via src.lib.runlog.log_run()
     (HANDOFF ground rule #2: log every variant you try, not just the primary spec).

GROSS only. Step 2's checkpoint is "per-sleeve gross results" -- costs (Step 3) would otherwise
hide whether a sleeve has any edge at all before fees/spread/impact are applied.

The variants (primary=False; the 3 PRIMARY configs A, B_live, C20 are the HANDOFF spec, untouched)
--------------------------------------------------------------------------------------------------
  * B_cons, B_lrshare, C5, A_timing_opt, A_timing_cons, A_past_only_false, A_minp24: one setting
    changed (Sleeve B timing / signal, Sleeve C hold, Sleeve A z-score + timing robustness).
  * <sleeve>_spy_beta: SPY beta-neutral hedge instead of EW(RRR,BYD) dollar-neutral (HANDOFF
    "Robustness: SPY hedge, beta-neutral"), for A, B_live and C20.
  * <sleeve>_ex_mgm_bid: drop trades overlapping MGM's People Inc. bid window (HANDOFF rule 5).
  * REGIME masks (D48, decided before any real P&L). The PRIMARY spec uses the policy-based RESTRICTED state
    (data/regime/regime_daily.csv; real time). Each variant REPLACES that mask (never layered): <sleeve>_regime_
    casino_reopen, _regime_r3, _regime_base_guard, _regime_covid_flat_to_2021 (D43), _skip_covid_window_trades
    (= A1: HANDOFF window, D32/D43), and the old hindsight masks _regime_d4_old and _skip_covid_base (D21).
  * B_live_control_as_implemented (D47): B_live with the national control of month t used at decision time
    (the pre-audit timing); the primary B_live uses the latest national control already PUBLISHED.
Counts of trades each mask affects are reported (sleeves_gross.csv columns n_dropped_by_filters /
n_covid_window_trades, and the checkpoint's regime section).

Re-running: results/runs.csv is append-only, so every run of this script appends one row per
config. Run it once per final engine version (or filter runs.csv by timestamp / run_id).

Why this script takes its engine/prices/cost-model/log_run as INJECTABLE keyword arguments
--------------------------------------------------------------------------------------------
src/lib/engine.py, prices.py, costs.py, metrics.py, calendar.py, signals.py and runlog.py are a
different job's files (notes/ENGINE_SPEC.md) and are still being iterated on elsewhere -- this
script imports every one of them by its documented spec name and NEVER edits them. But
tests/test_step2_sleeves.py must be able to verify this script's OWN logic (which configs get
built, the MGM-bid and COVID filters, the output tables/plot/checkpoint, the runlog calls) without
needing real price data or a finished engine. So `run_configs()` below takes `run_trades_fn`
(default: the real `src.lib.engine.run_trades`), `price_store` (default: a real `PriceStore()`),
`cost_model` (default: `CostModel.zero()`) and `log_run_fn` (default: the real
`src.lib.runlog.log_run`) as keyword arguments -- the tests swap in a fake run_trades + a
synthetic price-store stand-in, and everything else in this file runs completely unchanged. When
the real engine/data are ready, running `python -m src.step2_sleeves` with no arguments uses the
real ones automatically.

Run with:  python -m src.step2_sleeves            (full run: real engine, real data, real output)
           python -m src.step2_sleeves --dry-run   (just list the configs; builds/runs nothing)
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import pandas as pd

from src.config import (CORE, COVID_END, COVID_START, CZR_LAST_DAY, DEV_END, HEDGE_PRIMARY, HEDGE_ROBUST,
                        PLOTS, RESULTS, TABLES, TZ)
from src.lib import calendar as calendar_lib
from src.lib import sleeves as sleeves_lib
from src.lib.costs import CostModel
from src.lib.engine import LegSpec
from src.lib.engine import run_trades as _real_run_trades
from src.lib.metrics import summarize
from src.lib.plots import equity_and_drawdown
from src.lib.prices import PriceStore
from src.lib.runlog import log_run as _real_log_run
from src.lib.sleeves import build_sleeve_A, build_sleeve_B, build_sleeve_C, load_model_data

BASE_NOTIONAL = 1_000_000.0
CHECKPOINT_PATH = RESULTS / "checkpoint_step2.md"

# Fewer EXECUTED trades than this and the checkpoint flags the row NON-RESULT (a Sharpe or drawdown
# from a handful of trades is not evidence). A rule of thumb, not a statistical test -- see
# results/conf_c5_power.md for what the real sample sizes can and cannot detect.
MIN_TRADES_FOR_RESULT = 10

# COVID window used by the D21 / D32 variants. One source of truth: config.COVID_START / COVID_END
# ("2020-03" / "2022-06") -> the whole of those months, 2020-03-01 .. 2022-06-30 (D32's wording).
COVID_START_MONTH = pd.Period(COVID_START, freq="M")
COVID_END_MONTH = pd.Period(COVID_END, freq="M")
COVID_WINDOW_START = COVID_START_MONTH.start_time.normalize()   # 2020-03-01
COVID_WINDOW_END = COVID_END_MONTH.end_time.normalize()         # 2022-06-30


# =================================================================================================
# Universe filter (notes/ENGINE_SPEC.md "Integration notes": no shared helper exists yet there --
# built here directly from the two config.py constants, as that note suggests for "whoever writes
# the sleeve-building scripts next"). Step 2's universe (MGM/WYNN basket; RRR/BYD or SPY hedge)
# never actually contains CZR or LVS, so this is defensive/future-proofing, not load-bearing today.
# =================================================================================================
def universe_filter(sym: str, date) -> bool:
    """False drops `sym` from a trade's active legs on `date` (see engine.LegSpec.universe_filter).
    CZR: drop once the Fertitta cash takeover freeze window starts (config.CZR_LAST_DAY).
    LVS: always drop -- no Vegas properties since 2022-02-23 (HANDOFF rule 5 / config.LVS_NO_VEGAS_FROM)."""
    if sym == "CZR" and pd.Timestamp(date) > pd.Timestamp(CZR_LAST_DAY):
        return False
    if sym == "LVS":
        return False
    return True


def exclude_mgm_bid(trades: list) -> list:
    """Drop every trade build_sleeve_A/B/C flagged as overlapping the MGM People Inc. take-private
    bid window (HANDOFF rule 5: "report results with and without it"; data/corporate_events.csv,
    tagged into trade.meta['flags']['mgm_bid_overlap'] by src.lib.sleeves._tag_mgm_bid)."""
    return [t for t in trades if not t.meta.get("flags", {}).get("mgm_bid_overlap", False)]


# =================================================================================================
# COVID variants (owner decisions D21 and D32) -- both leave the PRIMARY spec untouched.
# =================================================================================================
def covid_base_flags(md: pd.DataFrame) -> pd.Series:
    """1 for signal months whose year-over-year BASE month (t-12) lies inside the COVID window.

    Uses data/model_data.csv's own `covid_base_flag` column when it is there (single source of
    truth, built in step0h). Without the column (small synthetic tables) it is worked out from the
    month labels with the same definition -- checked equal to the real column in the tests."""
    if "covid_base_flag" in md.columns:
        return md["covid_base_flag"].fillna(0).astype(int)
    base_month = pd.PeriodIndex(md["month"], freq="M") - 12
    in_window = (base_month >= COVID_START_MONTH) & (base_month <= COVID_END_MONTH)
    return pd.Series(in_window.astype(int), index=md.index)


def skip_covid_base_months(md: pd.DataFrame) -> pd.DataFrame:
    """D21: a COPY of `md` where covid_flag is also 1 for the covid-base months (2022-07..2023-06).

    sleeves.py skips every covid_flag==1 signal month AND leaves it out of the expanding z-score's
    mean/std, so flagging these months here gives the variant both effects with no change to
    sleeves.py. The caller's table is never modified."""
    if "covid_flag" not in md.columns:       # nothing to flag (e.g. an empty stand-in table)
        return md
    out = md.copy()
    out["covid_flag"] = ((md["covid_flag"].fillna(0).astype(int) == 1) | (covid_base_flags(md) == 1)).astype(int)
    return out


def trade_window(trade) -> tuple:
    """(first_day, last_day): the sessions a trade is held = the engine's entry day d0 and exit day d1,
    worked out from the trade alone (no prices needed).

    Entry: information arriving before that session's close fills in the same session (09:30 / 10:00
    ET), anything later -- or on a weekend / holiday -- fills at the next session's open (the 17:00
    rule). Exit: ("close_on", date) -> that date rolled forward to a session; ("hold_days", n) ->
    n sessions after entry. Same rules as engine.run_trades / prices.entry_price; the tests check
    them against the sessions sleeves.py stores in trade.meta."""
    ts = pd.Timestamp(trade.info_ts)
    ts = ts.tz_localize(TZ) if ts.tzinfo is None else ts.tz_convert(TZ)
    day = ts.tz_localize(None).normalize()
    if calendar_lib.is_trading_day(day) and ts < calendar_lib.session_open_close(day)[1]:
        first_day = day
    else:
        first_day = calendar_lib.next_trading_day(day)
    kind, value = trade.exit_rule
    if kind in ("close_on", "open_on"):          # open_on = D48 forced exit at that session's open
        last_day = calendar_lib.next_trading_day(value, include_self=True)
    elif kind == "hold_days":
        last_day = calendar_lib.shift_trading_days(first_day, int(value))
    else:
        raise ValueError(f"Trade.exit_rule: unknown kind {kind!r} (expected 'close_on', 'open_on' or 'hold_days')")
    return pd.Timestamp(first_day), pd.Timestamp(last_day)


def overlaps_covid_window(first_day, last_day) -> bool:
    """True if the closed interval [first_day, last_day] touches 2020-03-01 .. 2022-06-30."""
    return pd.Timestamp(first_day) <= COVID_WINDOW_END and pd.Timestamp(last_day) >= COVID_WINDOW_START


def drop_covid_window_trades(trades: list) -> list:
    """D32: drop every trade whose holding window overlaps the COVID window (z-scores unchanged)."""
    return [t for t in trades if not overlaps_covid_window(*trade_window(t))]


def covid_window_hits(trades_df) -> list:
    """Signal months of the trades the ENGINE actually executed whose real entry day (d0) .. exit day
    (d1) overlaps the COVID window. For a primary config this is the number of trades D32 affects;
    for a skip_covid_window_trades config it must be empty (a built-in cross-check on the filter)."""
    needed = {"d0", "d1", "signal_month", "skipped_reason"}
    if trades_df is None or len(trades_df) == 0 or not needed <= set(trades_df.columns):
        return []
    ok = trades_df[trades_df["skipped_reason"].fillna("") == ""]
    d0 = pd.to_datetime(ok["d0"], errors="coerce")
    d1 = pd.to_datetime(ok["d1"], errors="coerce")
    hit = (d0 <= COVID_WINDOW_END) & (d1 >= COVID_WINDOW_START)
    return [str(m) for m in ok.loc[hit, "signal_month"]]


# =================================================================================================
# CONFIGS: 3 PRIMARY (HANDOFF Step 2 spec, exactly) + variants (notes/ANALYSIS_PLAN.md "Step 2").
# Each entry: which sleeve builder + kwargs to call, which hedge basket/mode to run it through, and
# which filters to apply (MGM-bid exclusion, COVID variants). Config/output names reuse
# src.lib.sleeves's own stems (A, B_live, B_cons, B_lrshare, C20, C5) so files mean the same thing
# across the project.
# =================================================================================================
CONFIGS = [
    # ---- PRIMARY (HANDOFF Step 2) -------------------------------------------------------------
    {"name": "A", "primary": True, "sleeve": "A", "build": build_sleeve_A, "build_kwargs": {},
     "hedge": HEDGE_PRIMARY, "hedge_mode": "dollar", "exclude_mgm_bid": False,
     "notes": "PRIMARY Sleeve A (crowd): z(excess_natl), EW(RRR,BYD) dollar-neutral hedge."},
    {"name": "B_live", "primary": True, "sleeve": "B", "build": build_sleeve_B,
     "build_kwargs": {"version": "live", "signal": "longrange_excess_natl"},
     "hedge": HEDGE_PRIMARY, "hedge_mode": "dollar", "exclude_mgm_bid": False,
     "notes": "PRIMARY Sleeve B (whales) live: z(longrange_excess_natl), info day-1 of month t+1."},
    {"name": "C20", "primary": True, "sleeve": "C", "build": build_sleeve_C,
     "build_kwargs": {"hold_days": 20},
     "hedge": HEDGE_PRIMARY, "hedge_mode": "dollar", "exclude_mgm_bid": False,
     "notes": "PRIMARY Sleeve C (hold-luck reversal): z(hold_luck) threshold +/-1, 20-day hold."},

    # ---- VARIANTS (primary=False; all logged to results/runs.csv) ----------------------------
    {"name": "B_cons", "primary": False, "sleeve": "B", "build": build_sleeve_B,
     "build_kwargs": {"version": "conservative", "signal": "longrange_excess_natl"},
     "hedge": HEDGE_PRIMARY, "hedge_mode": "dollar", "exclude_mgm_bid": False,
     "notes": "Variant: Sleeve B conservative timing (TFMSC availability 31 days after month end). "
              "Expected NON-RESULT: that date lands after the NGCB-based exit, so almost nothing trades."},
    {"name": "B_lrshare", "primary": False, "sleeve": "B", "build": build_sleeve_B,
     "build_kwargs": {"version": "live", "signal": "lr_share_chg"},
     "hedge": HEDGE_PRIMARY, "hedge_mode": "dollar", "exclude_mgm_bid": False,
     "notes": "Variant: Sleeve B robustness signal z(lr_share_chg) instead of longrange_excess_natl."},
    {"name": "C5", "primary": False, "sleeve": "C", "build": build_sleeve_C,
     "build_kwargs": {"hold_days": 5},
     "hedge": HEDGE_PRIMARY, "hedge_mode": "dollar", "exclude_mgm_bid": False,
     "notes": "Variant: Sleeve C robustness hold of 5 trading days (primary is 20)."},
    {"name": "A_timing_opt", "primary": False, "sleeve": "A", "build": build_sleeve_A,
     "build_kwargs": {"params": {"timing": "optimistic"}},
     "hedge": HEDGE_PRIMARY, "hedge_mode": "dollar", "exclude_mgm_bid": False,
     "notes": "Variant (UPPER BOUND, look-ahead-ish): Sleeve A optimistic timing -- enters at 09:30 ET on the "
              "OPSNET public date, before the 17:00 rule the primary uses."},
    {"name": "A_timing_cons", "primary": False, "sleeve": "A", "build": build_sleeve_A,
     "build_kwargs": {"params": {"timing": "conservative"}},
     "hedge": HEDGE_PRIMARY, "hedge_mode": "dollar", "exclude_mgm_bid": False,
     "notes": "Variant: Sleeve A conservative timing (next-session 10:00 ET entry)."},
    {"name": "A_past_only_false", "primary": False, "sleeve": "A", "build": build_sleeve_A,
     "build_kwargs": {"params": {"past_only": False}},
     "hedge": HEDGE_PRIMARY, "hedge_mode": "dollar", "exclude_mgm_bid": False,
     "notes": "Variant: expanding_z(past_only=False) -- includes the current month in its own mean/std."},
    {"name": "A_minp24", "primary": False, "sleeve": "A", "build": build_sleeve_A,
     "build_kwargs": {"params": {"min_periods": 24}},
     "hedge": HEDGE_PRIMARY, "hedge_mode": "dollar", "exclude_mgm_bid": False,
     "notes": "Variant: expanding_z(min_periods=24) instead of the primary's 12."},
    {"name": "A_spy_beta", "primary": False, "sleeve": "A", "build": build_sleeve_A,
     "build_kwargs": {},
     "hedge": HEDGE_ROBUST, "hedge_mode": "beta", "exclude_mgm_bid": False,
     "notes": "Variant: SPY beta-neutral hedge instead of the primary EW(RRR,BYD) dollar-neutral hedge."},
    {"name": "A_ex_mgm_bid", "primary": False, "sleeve": "A", "build": build_sleeve_A,
     "build_kwargs": {},
     "hedge": HEDGE_PRIMARY, "hedge_mode": "dollar", "exclude_mgm_bid": True,
     "notes": "Variant: PRIMARY Sleeve A excluding trades overlapping the MGM bid window (HANDOFF rule 5)."},
    {"name": "B_live_ex_mgm_bid", "primary": False, "sleeve": "B", "build": build_sleeve_B,
     "build_kwargs": {"version": "live", "signal": "longrange_excess_natl"},
     "hedge": HEDGE_PRIMARY, "hedge_mode": "dollar", "exclude_mgm_bid": True,
     "notes": "Variant: PRIMARY Sleeve B live excluding trades overlapping the MGM bid window."},
    {"name": "C20_ex_mgm_bid", "primary": False, "sleeve": "C", "build": build_sleeve_C,
     "build_kwargs": {"hold_days": 20},
     "hedge": HEDGE_PRIMARY, "hedge_mode": "dollar", "exclude_mgm_bid": True,
     "notes": "Variant: PRIMARY Sleeve C20 excluding trades overlapping the MGM bid window."},
]


def _variant(base_name: str, suffix: str, notes: str, **changes) -> dict:
    """A new primary=False config: a copy of the config called `base_name` with `changes` applied,
    named <base_name>_<suffix>. Used below so each family of variants is one short loop."""
    base = next(c for c in CONFIGS if c["name"] == base_name)
    return {**base, "name": f"{base_name}_{suffix}", "primary": False, "notes": notes, **changes}


# ---- REGIME variants for EVERY primary sleeve (D48; D21/D32/D43 kept as disclosed hindsight variants) ------
# The PRIMARY mask is D48's policy-based RESTRICTED state (the builders' default).  Each variant below REPLACES
# the mask (it is never layered on the primary one -- audit LA-signals_engine-3).  The two old names are kept so
# runs.csv / reproduce.py keep working: skip_covid_window_trades = A1 (HANDOFF window, D32/D43),
# skip_covid_base = the old D21 mask (covid_flag OR covid_base_flag).
REGIME_VARIANTS = (
    ("regime_casino_reopen", "casino_reopen", "Variant (D48): casino-reopen-only mask (closure -> 2020-06-04)."),
    ("regime_r3", "r3", "Variant (D48/D38): R3 = closure OR TSA detector, read at the decision date (real time)."),
    ("regime_base_guard", "base_effect_guard",
     "Variant (D48): policy mask + skip signal months whose year-ago month was RESTRICTED (real-time D21)."),
    ("regime_covid_flat_to_2021", "covid_flat_to_2021",
     "Variant (D43, HINDSIGHT): trade = 0 if the holding window touches 2020-03-01..2021-12-31."),
    ("regime_d4_old", "d4_old",
     "Disclosed OLD mask (D4 as implemented, HINDSIGHT end): skip covid_flag signal months 2020-03..2022-06 only."),
)
for _base in ("A", "B_live", "C20"):
    for _suffix, _regime, _note in REGIME_VARIANTS:
        CONFIGS.append(_variant(_base, _suffix, _note, regime=_regime))
    CONFIGS.append(_variant(
        _base, "skip_covid_base",
        "Disclosed OLD mask (D21, HINDSIGHT): skip signal months with covid_flag==1 OR covid_base_flag==1 "
        "(2020-03..2023-06), left out of the expanding mean/std.",
        skip_covid_base=True, regime="d21_covid_base"))
    CONFIGS.append(_variant(
        _base, "skip_covid_window_trades",
        "Variant A1 (D32/D43, HINDSIGHT): HANDOFF window -- trade = 0 if the holding window (entry..exit session) "
        "touches 2020-03-01..2022-06-30; covid_flag months are also left out of the z history.",
        skip_covid_window_trades=True, regime="a1_handoff_window"))
# D39/D43 `inperson_scaled`: weight x basket/hedge in-person share (online offset), primary mask otherwise
for _base in ("A", "B_live", "C20"):
    CONFIGS.append(_variant(
        _base, "inperson_scaled",
        "Variant (D39/D43): trade weight x mean in-person share of the basket / of the hedge (capped 0.5-1.5), "
        "read as of the decision date (no fitted parameter).",
        build_kwargs={**next(c for c in CONFIGS if c["name"] == _base)["build_kwargs"],
                      "params": {"inperson_scaled": True, "inperson_hedge": "rrr_byd"}}))
# D47: the old B_live timing (national control of month t used 11-21 days before its release) as a DISCLOSED variant
CONFIGS.append(_variant(
    "B_live", "control_as_implemented",
    "Disclosed OLD timing (D47): B_live's national control of month t enters at decision time although it is "
    "published 11-21 days later (as implemented before the audit).",
    build_kwargs={"version": "live", "signal": "longrange_excess_natl", "params": {"control_timing": "as_implemented"}}))

# ---- SPY beta-neutral hedge for the other two primary sleeves (A_spy_beta is defined above) -----
# HANDOFF: "Robustness: SPY hedge, beta-neutral" applies to the whole trade structure, and the
# confidence pack's C4 consistency grid needs RRR+BYD-vs-SPY for each primary sleeve.
for _base in ("B_live", "C20"):
    CONFIGS.append(_variant(
        _base, "spy_beta",
        "Variant: SPY beta-neutral hedge instead of the primary EW(RRR,BYD) dollar-neutral hedge.",
        hedge=HEDGE_ROBUST, hedge_mode="beta"))

# Every config carries the same set of keys (so code and tests can read them without .get).
for _cfg in CONFIGS:
    _cfg.setdefault("skip_covid_base", False)
    _cfg.setdefault("skip_covid_window_trades", False)
    _cfg.setdefault("regime", "policy")            # D48 PRIMARY mask unless the config names another one
del _base, _cfg, _suffix, _regime, _note     # loop variables, not part of the module's API


def build_legs(cfg: dict) -> LegSpec:
    """engine.LegSpec for one config: always the MGM+WYNN basket, hedge/hedge_mode per cfg."""
    return LegSpec(long_basket=CORE, hedge=cfg["hedge"], hedge_mode=cfg["hedge_mode"],
                   universe_filter=universe_filter)


def _config_build_kwargs(cfg: dict, regime: Optional[str] = None) -> dict:
    """The config's build_kwargs with its regime mask (D48) merged into params.  `regime` overrides the config's own
    (used to build the unfiltered PRIMARY comparison)."""
    kwargs = dict(cfg.get("build_kwargs", {}))
    params = dict(kwargs.get("params", {}))
    params["regime"] = regime if regime is not None else cfg.get("regime", "policy")
    kwargs["params"] = params
    return kwargs


def build_trades(cfg: dict, md: pd.DataFrame, info: Optional[dict] = None) -> list:
    """Build one config's trade list via src.lib.sleeves with the config's OWN regime mask (D48: a variant mask
    REPLACES the primary one, it is not layered on it), then drop MGM-bid trades if the config asks.
    Step 3 calls this too, so costs are applied to exactly the same trades.

    `info` (optional dict, filled in place) says what the config changed versus the same spec built with the
    PRIMARY mask (policy) and the primary B control timing: info["dropped_months"] = signal months the primary
    trades but this config does not; info["added_months"] = months only this config trades."""
    trades = cfg["build"](md, **_config_build_kwargs(cfg))
    if cfg.get("exclude_mgm_bid"):
        trades = exclude_mgm_bid(trades)
    if info is not None:
        base_kwargs = _config_build_kwargs(cfg, regime="policy")
        base_kwargs["params"].pop("control_timing", None)
        reference = cfg["build"](md, **base_kwargs)
        before = [t.signal_month for t in reference]
        after = {t.signal_month for t in trades}
        info["dropped_months"] = [m for m in before if m not in after]
        info["added_months"] = sorted(after - set(before))
    return trades


def run_one_config(cfg: dict, md: pd.DataFrame, *, run_trades_fn, price_store, cost_model,
                    base_notional: float = BASE_NOTIONAL, info: Optional[dict] = None):
    """Build + run one config. Returns (trades, BacktestResult-shaped result).
    `info` is passed on to build_trades (see there) so the caller can report what the filters did."""
    trades = build_trades(cfg, md) if info is None else build_trades(cfg, md, info)
    legs = build_legs(cfg)
    result = run_trades_fn(trades, legs, price_store, cost_model,
                            base_notional=base_notional, sample="dev")
    return trades, result


def _ok_trade_returns(trades_df: pd.DataFrame, col: str) -> pd.Series:
    """trades_df[col] for rows with no skipped_reason (engine.run_trades's "actually traded" rows),
    or an empty float Series if there are none / no trades at all."""
    if trades_df is None or len(trades_df) == 0 or col not in trades_df.columns:
        return pd.Series(dtype=float)
    ok = trades_df["skipped_reason"] == ""
    return trades_df.loc[ok, col]


def summarize_result(result) -> dict:
    """src.lib.metrics.summarize() on this config's GROSS daily + trade returns.

    This run uses CostModel.zero(), so net_ret == gross_ret by construction; mean_trade_gross and
    mean_trade_net (both expected by runlog.log_run's columns) are therefore the same number here
    -- Step 3 reruns with real costs and logs a genuinely different net."""
    daily_gross = result.daily["gross_ret"] if len(result.daily) else pd.Series(dtype=float)
    trade_gross = _ok_trade_returns(result.trades, "gross_ret")
    stats = summarize(daily_gross, trade_gross)
    stats["mean_trade_gross"] = stats.get("mean_trade", float("nan"))
    stats["mean_trade_net"] = stats.get("mean_trade", float("nan"))
    return stats


def _config_params(cfg: dict, base_notional: float) -> dict:
    """What gets logged to results/runs.csv's params_json for this config."""
    return {
        "build_kwargs": cfg.get("build_kwargs", {}),
        "hedge": cfg["hedge"],
        "hedge_mode": cfg["hedge_mode"],
        "exclude_mgm_bid": cfg.get("exclude_mgm_bid", False),
        "skip_covid_base": cfg.get("skip_covid_base", False),
        "skip_covid_window_trades": cfg.get("skip_covid_window_trades", False),
        "regime": cfg.get("regime", "policy"),
        "base_notional": base_notional,
        "cost_model": "zero_gross",
    }


def reading_flags(cfg: dict, n_trades) -> str:
    """Short warning tags for the checkpoint's `flag` column (explained under 'Reading notes').
      NON-RESULT (n=..)   fewer than MIN_TRADES_FOR_RESULT executed trades -> do not read the numbers
      UPPER BOUND         optimistic timing: enters before the information is assumed public
      assumes live ADS-B  Sleeve B 'live' rests on HANDOFF's Sleeve B assumption (label it, per the note)"""
    flags = []
    kwargs = cfg.get("build_kwargs", {})
    if cfg.get("sleeve") == "B" and kwargs.get("version", "live") == "live":
        flags.append("assumes live ADS-B")
    if kwargs.get("params", {}).get("timing") == "optimistic":
        flags.append("UPPER BOUND")
    if n_trades is not None and pd.notna(n_trades) and n_trades < MIN_TRADES_FOR_RESULT:
        flags.append(f"NON-RESULT (n={int(n_trades)})")
    return "; ".join(flags)


def skipped_reason_counts(trades_df) -> dict:
    """{reason: count} for the engine rows that did NOT execute (skipped_reason != ''), e.g.
    {'leg_fill_mismatch': 2}. D19 asks for skipped-trade counts by reason; the engine records them per
    trade in trades_<config>.csv, this just adds them up (reasons sorted, so the output is stable)."""
    if trades_df is None or len(trades_df) == 0 or "skipped_reason" not in trades_df.columns:
        return {}
    reasons = trades_df["skipped_reason"].fillna("")
    return {str(k): int(v) for k, v in reasons[reasons != ""].value_counts().sort_index().items()}


def _span_of(result) -> tuple:
    """(first_day, last_day) of the engine's daily table as 'YYYY-MM-DD' strings ('' if it is empty).
    Sharpe, drawdown etc. are computed over exactly this span, so it differs between configs."""
    idx = result.daily.index
    if len(idx) == 0:
        return "", ""
    return str(pd.Timestamp(idx.min()).date()), str(pd.Timestamp(idx.max()).date())


def _fmt(v) -> str:
    if isinstance(v, float):
        return "" if pd.isna(v) else f"{v:.4f}"
    if isinstance(v, bool):
        return "yes" if v else "no"
    return str(v)


def _md_table(rows: list, columns: list) -> str:
    """Tiny manual markdown-table builder (avoids an extra dependency on `tabulate`)."""
    if not rows:
        return "(none)"
    head = "| " + " | ".join(columns) + " |"
    sep = "|" + "|".join(["---"] * len(columns)) + "|"
    body = ["| " + " | ".join(_fmt(row.get(c, "")) for c in columns) + " |" for row in rows]
    return "\n".join([head, sep, *body])


def _compact_months(months) -> str:
    """['2020-01','2020-02'] (or '2020-01;2020-02') -> '2 (2020-01, 2020-02)'.
    A run of more than 4 CONSECUTIVE months is shown as a range: '12 (2022-07..2023-06)'. A gappy list is
    always spelled out in full, so a range is never mistaken for 'every month in between'."""
    if isinstance(months, str):
        months = [m for m in months.split(";") if m]
    months = list(months or [])
    if not months:
        return "0"
    ordinals = [pd.Period(m, freq="M").ordinal for m in months]       # a month's ordinal goes up by 1 per month
    consecutive = all(b - a == 1 for a, b in zip(ordinals, ordinals[1:]))
    shown = f"{months[0]}..{months[-1]}" if consecutive and len(months) > 4 else ", ".join(months)
    return f"{len(months)} ({shown})"


def _vs_primary(row: dict) -> str:
    """'-' if the config trades the same months as its unfiltered spec, else '-N (months) / +M (months)'."""
    dropped, added = row.get("dropped_months", ""), row.get("added_months", "")
    if not dropped and not added:
        return "-"
    parts = []
    if dropped:
        parts.append("-" + _compact_months(dropped))
    if added:
        parts.append("+" + _compact_months(added))
    return " / ".join(parts)


CHECKPOINT_COLUMNS = ["config", "sleeve", "n_trades_built", "n_trades", "skipped_reasons", "sharpe",
                      "ann_return", "max_drawdown", "calmar", "hit_rate", "mean_trade", "flag"]
COVID_COLUMNS = ["config", "n_trades_built", "n_trades", "sharpe", "ann_return", "max_drawdown",
                 "calmar", "hit_rate", "mean_trade", "n_covid_window_trades", "vs_primary"]


def mgm_bid_note(windows: Optional[list] = None) -> str:
    """Checkpoint paragraph on the MGM People Inc. bid window, built from data/corporate_events.csv (via
    sleeves.py) every time so it cannot go stale if that file changes. `windows` = [(start, end)] can be
    passed in (tests do)."""
    if windows is None:
        try:
            windows = sleeves_lib._load_mgm_bid_windows()
        except Exception as exc:          # file missing / unreadable: say so, never crash the checkpoint
            return f"(Could not read the MGM bid window from data/corporate_events.csv: {exc})"
    if not windows:
        return ("No MGM bid window is flagged in data/corporate_events.csv, so every `*_ex_mgm_bid` row "
                "equals its primary row.")
    dev_end = pd.Timestamp(DEV_END)
    span = "; ".join(f"{s.date()} to {'open end' if e == pd.Timestamp.max else e.date()}" for s, e in windows)
    head = f"Bid window: {span} (data/corporate_events.csv)"
    if all(s > dev_end for s, _ in windows):
        return (f"{head} -- entirely after the development sample (dev = the whole trade window on or before "
                f"{dev_end.date()}), so no dev-sample trade can overlap it yet; every `*_ex_mgm_bid` row below "
                "is expected to exactly match its primary row. The filter is still built, wired and logged per "
                "the owner's rule (HANDOFF rule 5), and will start making a difference once the holdout "
                "(2025+, which includes the bid) is run.")
    return (f"{head} -- overlaps the development sample, so each `*_ex_mgm_bid` row drops the trades whose "
            "holding window overlaps it (compare it with the primary row printed just above it).")


# Kept as a module attribute for anything that reads it; write_checkpoint() calls mgm_bid_note() fresh.
MGM_BID_NOTE = mgm_bid_note()


REGIME_SUFFIXES = tuple(sx for sx, _r, _n in REGIME_VARIANTS) + ("skip_covid_base", "skip_covid_window_trades")


def _covid_section(rows: list) -> list:
    """Markdown lines for the regime-variant section: each primary sleeve next to its regime variants."""
    by_name = {r["config"]: r for r in rows}
    table_rows = []
    for r in rows:
        if not r.get("primary"):
            continue
        group = [r] + [by_name[f"{r['config']}_{s}"] for s in REGIME_SUFFIXES if f"{r['config']}_{s}" in by_name]
        if r["config"] == "B_live" and "B_live_control_as_implemented" in by_name:
            group.append(by_name["B_live_control_as_implemented"])
        if len(group) > 1:
            table_rows += [{**g, "vs_primary": _vs_primary(g)} for g in group]
    lines = [
        "## Regime masks (D48) and the B-control timing (D47) -- variants REPLACE the primary mask",
        "",
        "The PRIMARY spec uses D48's policy-based RESTRICTED state (Nevada closure order -> the later of Nevada "
        "lifting its limits and the US lifting its air-travel bans; no new entries while RESTRICTED; a position open "
        "when the closure is announced exits at the next open; RESTRICTED months leave the z history as they occur). "
        "Every row below uses ONE mask instead of it (never the primary mask plus a second filter):",
        "",
        "- `regime_casino_reopen`: restricted from the closure until casinos reopen (2020-06-04) only.",
        "- `regime_r3`: R3 = closure OR TSA detector (D38), read at the decision date.",
        "- `regime_base_guard`: primary mask + skip months whose year-ago month was RESTRICTED (real-time D21).",
        "- `skip_covid_window_trades` = A1 (D32/D43, hindsight): trade = 0 if the holding window touches "
        "2020-03-01..2022-06-30; `regime_covid_flat_to_2021`: same with the window ending 2021-12-31.",
        "- `regime_d4_old` / `skip_covid_base`: the OLD hindsight masks as implemented before D48 (covid_flag months; "
        "D21 also drops covid_base_flag months).",
        "- `B_live_control_as_implemented` (D47): B_live with the old timing of the national control (month t's "
        "control used 11-21 days before it was published). The primary B_live uses the latest published control.",
        "",
        "`n_covid_window_trades` = trades the engine actually executed whose real entry day .. exit day overlaps "
        "2020-03-01..2022-06-30 (it must be 0 for the A1 row). `vs_primary` = trades dropped (-) / added (+) "
        "versus the primary spec, by signal month.",
        "",
        _md_table(table_rows, COVID_COLUMNS) if table_rows else "(no regime variant rows in this run)",
    ]
    for r in rows:
        if r.get("skip_covid_window_trades") and (r.get("n_covid_window_trades") or 0) > 0:
            lines += ["", f"WARNING: {r['config']} still has {r['n_covid_window_trades']} executed trade(s) inside "
                          f"the COVID window ({r.get('covid_window_months', '')}) -- the filter and the engine's "
                          "fills disagree; investigate before using this row."]
    lines.append("")
    return lines


def _reading_notes() -> list:
    return [
        "## Reading notes",
        "",
        "- **Spans differ.** Each config's Sharpe, drawdown etc. are computed over its own span -- first entry day "
        "to last exit day in the engine's daily table (`first_day` / `last_day` in `sleeves_gross.csv`). For "
        "example A_minp24 starts about a year after A (it needs 24 months of z-score history), so Sharpe ratios "
        "are not strictly like-for-like across rows.",
        "- **skipped_reasons** lists the built trades the engine did NOT execute, by reason (n_trades_built minus "
        "n_trades), e.g. `leg_fill_mismatch:3` = three trades voided because a leg could not fill in the same "
        "session as the others (owner decision D19). Empty means every built trade executed.",
        f"- **NON-RESULT (n=..)** in the `flag` column: fewer than {MIN_TRADES_FOR_RESULT} executed trades, so the "
        "Sharpe / drawdown printed for that row are not evidence. B_cons is expected to be one: TFMSC data lands "
        "31 days after month end, which is after the NGCB-based exit, so almost no conservative-timing trade "
        "exists.",
        "- **UPPER BOUND**: A_timing_opt enters at 09:30 ET on the OPSNET public date, before the 17:00 ET rule the "
        "primary uses (look-ahead-ish); read it as a ceiling, not as a tradable result. (09:30 is the time in "
        "notes/ANALYSIS_PLAN.md and src/lib/sleeves.py; docs/DECISIONS.md D3 words the optimistic time as 10:00 "
        "ET -- the docs still need to settle which one is meant.)",
        "- **assumes live ADS-B**: Sleeve B 'live' rows assume daily ADS-B tracking reproduces the TFMSC "
        "long-range count on the first trading day of month t+1 (HANDOFF Sleeve B note (i)). That is an "
        "assumption, not something the data proves. B_cons needs no such assumption, but it is a non-result "
        "(see above).",
        "- **runs.csv is append-only.** Every run of `src/step2_sleeves.py` appends one row per config to "
        "results/runs.csv. Run it once per final engine version, or filter runs.csv by timestamp / by the run_id "
        "column of `sleeves_gross.csv`.",
        "- **Which variants run for which sleeve.** The COVID, MGM-bid and SPY-beta variants run for every primary "
        "sleeve (A, B_live, C20). The z-score and timing robustness variants (past_only=False, min_periods=24, "
        "optimistic / conservative timing) run for Sleeve A only.",
        "",
    ]


def write_checkpoint(rows: list, path: Path) -> Path:
    by_name = {r["config"]: r for r in rows}
    primary_rows = [r for r in rows if r.get("primary")]
    variant_rows = [r for r in rows if not r.get("primary")]
    # with/without the MGM bid window: each *_ex_mgm_bid row printed right below the row it filters
    mgm_rows = []
    for r in rows:
        if r.get("exclude_mgm_bid"):
            base = by_name.get(str(r["config"]).removesuffix("_ex_mgm_bid"))
            mgm_rows += ([base] if base is not None else []) + [r]
    lines = [
        "# Step 2 checkpoint -- sleeve GROSS results (development sample, no costs)",
        "",
        "Built by `src/step2_sleeves.py` -- see HANDOFF.md \"Step 2\" and "
        "notes/ANALYSIS_PLAN.md \"Step 2\". GROSS only: `CostModel.zero()`, "
        f"base_notional ${BASE_NOTIONAL:,.0f}, `sample='dev'`. Costs are added in Step 3. "
        "Read the `flag` column and the 'Reading notes' at the bottom before quoting any number.",
        "",
        "## PRIMARY spec",
        _md_table(primary_rows, CHECKPOINT_COLUMNS),
        "",
        "## Variants (primary=False; every row is also logged to results/runs.csv)",
        _md_table(variant_rows, CHECKPOINT_COLUMNS),
        "",
        *_covid_section(rows),
        "## With vs without the MGM People Inc. bid window (HANDOFF rule 5)",
        mgm_bid_note(),
        "",
        _md_table(mgm_rows, CHECKPOINT_COLUMNS),
        "",
        *_reading_notes(),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run_configs(configs: Optional[list] = None, md: Optional[pd.DataFrame] = None, *,
                 run_trades_fn=None, price_store=None, cost_model=None, log_run_fn=None,
                 tables_dir=None, plots_dir=None, checkpoint_path=None,
                 base_notional: float = BASE_NOTIONAL, dry_run: bool = False) -> pd.DataFrame:
    """Build + run every config, write all Step 2 outputs, and return the sleeves_gross table.

    Every "real thing" this needs (the engine's run_trades, a price store, a cost model, runlog's
    log_run, and the output directories) is a keyword argument with a real-module default, so
    tests can swap in fakes and this production code never has to change -- see the module
    docstring. `dry_run=True` only prints the config list and returns an empty DataFrame.
    """
    configs = configs if configs is not None else CONFIGS

    if dry_run:
        width = max((len(cfg["name"]) for cfg in configs), default=0)
        for cfg in configs:
            tag = "PRIMARY" if cfg["primary"] else "variant"
            print(f"[{tag:7s}] {cfg['name']:{width}s}  sleeve={cfg['sleeve']}  {cfg['notes']}")
        n_primary = sum(1 for cfg in configs if cfg["primary"])
        print(f"\n{len(configs)} configs: {n_primary} primary, {len(configs) - n_primary} variants.")
        return pd.DataFrame()

    md = md if md is not None else load_model_data()
    run_trades_fn = run_trades_fn if run_trades_fn is not None else _real_run_trades
    price_store = price_store if price_store is not None else PriceStore()
    cost_model = cost_model if cost_model is not None else CostModel.zero()
    log_run_fn = log_run_fn if log_run_fn is not None else _real_log_run
    tables_dir = Path(tables_dir) if tables_dir is not None else TABLES
    plots_dir = Path(plots_dir) if plots_dir is not None else PLOTS
    checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else CHECKPOINT_PATH
    tables_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for cfg in configs:
        info = {}
        trades, result = run_one_config(cfg, md, run_trades_fn=run_trades_fn, price_store=price_store,
                                         cost_model=cost_model, base_notional=base_notional, info=info)

        result.trades.to_csv(tables_dir / f"trades_{cfg['name']}.csv", index=False)
        result.daily.to_csv(tables_dir / f"daily_{cfg['name']}.csv", index_label="date")

        stats = summarize_result(result)
        run_id = log_run_fn(step="step2", sleeve=cfg["sleeve"], variant=cfg["name"],
                             params=_config_params(cfg, base_notional), sample="dev", metrics=stats,
                             notes=cfg["notes"], primary=cfg["primary"])

        daily_gross = result.daily["gross_ret"] if len(result.daily) else pd.Series(dtype=float)
        if len(daily_gross) and daily_gross.notna().any():
            equity_and_drawdown({cfg["name"]: daily_gross}, f"Step 2 -- {cfg['name']} (gross)",
                                 plots_dir / f"step2_{cfg['name']}.png")

        hits = covid_window_hits(result.trades)
        skipped = skipped_reason_counts(result.trades)
        first_day, last_day = _span_of(result)
        rows.append({
            "config": cfg["name"], "sleeve": cfg["sleeve"], "primary": cfg["primary"],
            "hedge": "+".join(cfg["hedge"]), "hedge_mode": cfg["hedge_mode"],
            "exclude_mgm_bid": cfg.get("exclude_mgm_bid", False),
            "skip_covid_base": cfg.get("skip_covid_base", False),
            "skip_covid_window_trades": cfg.get("skip_covid_window_trades", False),
            "regime": cfg.get("regime", "policy"),
            "n_trades_built": len(trades),
            "n_skipped": sum(skipped.values()),
            "skipped_reasons": ";".join(f"{k}:{v}" for k, v in skipped.items()),
            "n_dropped_by_filters": len(info.get("dropped_months", [])),
            "n_added_by_filters": len(info.get("added_months", [])),
            "dropped_months": ";".join(info.get("dropped_months", [])),
            "added_months": ";".join(info.get("added_months", [])),
            "n_covid_window_trades": len(hits), "covid_window_months": ";".join(hits),
            "first_day": first_day, "last_day": last_day,
            "run_id": run_id, "notes": cfg["notes"],
            "flag": reading_flags(cfg, stats.get("n_trades")), **stats,
        })

    out = pd.DataFrame(rows)
    out.to_csv(tables_dir / "sleeves_gross.csv", index=False)
    write_checkpoint(rows, checkpoint_path)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2: build + run the HANDOFF sleeve configs (GROSS).")
    parser.add_argument("--dry-run", action="store_true", help="List configs only; build/run nothing.")
    args = parser.parse_args()

    out = run_configs(dry_run=args.dry_run)
    if not args.dry_run:
        sleeves_lib.write_planned_tables(sleeves_lib.build_all_sleeves(load_model_data())[0])   # for src.risk_diagnostics and src.conf_c5_power
        cols = ["config", "sleeve", "primary", "n_trades_built", "n_trades", "sharpe", "ann_return",
                "max_drawdown", "flag"]
        print(out[[c for c in cols if c in out.columns]].to_string(index=False))
        print(f"\nWrote {TABLES / 'sleeves_gross.csv'}")
        print(f"Wrote {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
