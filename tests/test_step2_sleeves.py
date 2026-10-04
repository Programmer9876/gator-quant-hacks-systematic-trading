"""
test_step2_sleeves.py -- tests for src/step2_sleeves.py (Step 2: build + run the HANDOFF sleeves).

TESTING NOW, per the job brief: everything here uses a FAKE `run_trades` + a sentinel price
store/cost model (never the real src.lib.engine / src.lib.prices), so these tests are valid
before the real engine is finished and never touch real price data or results/runs.csv. The fake
`run_trades` below returns an object with the exact `.trades` / `.daily` DataFrame shapes
notes/ENGINE_SPEC.md specifies for `BacktestResult` -- step2_sleeves.py's own code is exercised
exactly as it will be against the real engine later (same call signature, same output shapes).

Trade-building itself (src.lib.sleeves.build_sleeve_A/B/C) is a *different* module ("being built
in parallel by another workflow -- import it; if not importable yet, use a tiny local stub in your
TESTS only" -- job brief). It is already importable, so these tests use it for real on a small
synthetic `model_data` table (never the real data/model_data.csv) to get realistic Trade objects;
the except branch below is only the "tiny local stub" fallback the brief asked for, kept minimal
on purpose (step2_sleeves.py itself does a plain, unconditional import of sleeves.py -- the job
brief says the fallback belongs in tests, not in the production script).

Everything is written under tmp_path -- results/, data/ and results/runs.csv are never touched.

Later sections (marked "FIX ROUND") cover the owner-mandated COVID variants (D21 skip_covid_base,
D32 skip_covid_window_trades), the SPY-beta variants for B and C, the checkpoint's flags / COVID
section / dynamic MGM-bid note, and the new sleeves_gross.csv columns. They use only the fake
engine (one of them takes its entry/exit days from the builder's own meta sessions, an independent
source from the filter under test) and never read prices; the only real file read is
data/model_data.csv's month + covid_base_flag columns (signal inputs).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import pytest

import src.step2_sleeves as step2

try:
    from src.lib.sleeves import build_sleeve_A, build_sleeve_B, build_sleeve_C
    SLEEVES_FALLBACK_ACTIVE = False
except Exception:  # pragma: no cover -- exercised only if src.lib.sleeves is broken
    SLEEVES_FALLBACK_ACTIVE = True

    @dataclass
    class _StubTrade:
        sleeve: str
        signal_month: str
        info_ts: pd.Timestamp
        exit_rule: tuple
        weight: float
        meta: dict = field(default_factory=dict)

    def _stub_build(sleeve_name, md, signal_col):
        trades = []
        for _, row in md.iterrows():
            if int(row["covid_flag"]) == 1 or pd.isna(row.get(signal_col)):
                continue
            info_ts = pd.Timestamp(row["opsnet_public"])
            info_ts = info_ts.tz_localize("America/New_York") if info_ts.tz is None else info_ts
            trades.append(_StubTrade(
                sleeve=sleeve_name, signal_month=row["month"], info_ts=info_ts,
                exit_rule=("close_on", row["ngcb_public"]), weight=1.0,
                meta={"flags": {"mgm_bid_overlap": False}},
            ))
        return trades

    def build_sleeve_A(md, params=None, skip_log=None):
        return _stub_build("A", md, "excess_natl")

    def build_sleeve_B(md, version="live", signal="longrange_excess_natl", params=None, skip_log=None):
        return _stub_build("B", md, signal)

    def build_sleeve_C(md, hold_days=20, params=None, skip_log=None):
        return _stub_build("C", md, "hold_luck")


# =================================================================================================
# Fake engine.run_trades / BacktestResult (ENGINE_SPEC shape), plus sentinel prices/costs.
# =================================================================================================
TRADE_COLUMNS = ["sleeve", "signal_month", "info_ts", "entry_ts", "d0", "d1", "weight",
                 "gross_ret", "cost_ret", "net_ret", "basket_ret", "hedge_ret", "hedge_ratio",
                 "fill_source", "skipped_reason"]
DAILY_COLUMNS = ["gross_pnl", "cost_pnl", "net_pnl", "gross_ret", "net_ret", "exposure"]


@dataclass
class FakeBacktestResult:
    trades: pd.DataFrame
    daily: pd.DataFrame


def make_fake_run_trades(calls: list):
    """A fake `run_trades(trades, legs, prices, costs, base_notional=..., sample=...)` that never
    touches real prices: trade i's gross return is a deterministic function of its own weight, and
    each trade gets its own session day so the daily table has one row per trade. Records every
    call's arguments in `calls` so tests can check what step2_sleeves.py actually passed in."""
    def fake_run_trades(trades, legs, prices, costs, base_notional=1_000_000.0, sample="dev"):
        calls.append({"trades": trades, "legs": legs, "prices": prices, "costs": costs,
                       "base_notional": base_notional, "sample": sample})
        if not trades:
            return FakeBacktestResult(trades=pd.DataFrame(columns=TRADE_COLUMNS),
                                       daily=pd.DataFrame(columns=DAILY_COLUMNS))
        rows, daily_acc = [], {}
        for i, t in enumerate(trades):
            d0 = pd.Timestamp("2016-01-04") + pd.Timedelta(days=i)
            d1 = d0 + pd.Timedelta(days=3)
            gross = 0.01 * t.weight
            rows.append({"sleeve": t.sleeve, "signal_month": t.signal_month, "info_ts": t.info_ts,
                         "entry_ts": t.info_ts, "d0": d0, "d1": d1, "weight": t.weight,
                         "gross_ret": gross, "cost_ret": 0.0, "net_ret": gross,
                         "basket_ret": gross, "hedge_ret": 0.0, "hedge_ratio": 0.0,
                         "fill_source": "1m", "skipped_reason": ""})
            daily_acc[d0] = daily_acc.get(d0, 0.0) + gross * base_notional * abs(t.weight)
        trades_df = pd.DataFrame(rows, columns=TRADE_COLUMNS)
        idx = pd.DatetimeIndex(sorted(daily_acc))
        daily_df = pd.DataFrame(index=idx, columns=DAILY_COLUMNS, dtype=float)
        for d in idx:
            daily_df.loc[d, "gross_pnl"] = daily_acc[d]
        daily_df["cost_pnl"] = 0.0
        daily_df["net_pnl"] = daily_df["gross_pnl"]
        daily_df["gross_ret"] = daily_df["gross_pnl"] / base_notional
        daily_df["net_ret"] = daily_df["gross_ret"]
        daily_df["exposure"] = 1.0
        return FakeBacktestResult(trades=trades_df, daily=daily_df[DAILY_COLUMNS])
    return fake_run_trades


def make_recording_log_run(calls: list):
    def fake_log_run(**kwargs):
        calls.append(kwargs)
        return f"run{len(calls):04d}"
    return fake_log_run


PRICES_SENTINEL = object()   # fake run_trades never touches these -- identity-checked below
COSTS_SENTINEL = object()


# =================================================================================================
# Synthetic model_data fixture -- never reads data/model_data.csv. 30 consecutive non-COVID dev
# months, real NYSE sessions for every release-date column (sleeves.py assumes these are already
# rolled to a session, per its own module docstring).
# =================================================================================================
@pytest.fixture(scope="module")
def sessions():
    nyse = mcal.get_calendar("NYSE")
    return pd.DatetimeIndex(nyse.schedule(start_date="2015-10-01", end_date="2019-06-30").index).normalize()


def _roll_fwd(sessions, d):
    d = pd.Timestamp(d).normalize()
    pos = sessions.searchsorted(d, side="left")
    return sessions[pos]


@pytest.fixture(scope="module")
def synthetic_md(sessions):
    """30 months (2016-01 .. 2018-06), covid_flag=0 throughout, enough history for both the
    primary min_periods=12 z-score and the min_periods=24 variant to produce non-NaN z's."""
    months = pd.period_range("2016-01", periods=30, freq="M")
    rng = np.random.default_rng(7)
    rows = []
    for p in months:
        t1 = p + 1  # month t+1 (Period)
        month_end_t = p.end_time.normalize()
        opsnet_pub = _roll_fwd(sessions, pd.Timestamp(year=t1.year, month=t1.month, day=20))
        ngcb_pub = _roll_fwd(sessions, pd.Timestamp(year=t1.year, month=t1.month, day=27))
        tfmsc_live_pub = _roll_fwd(sessions, pd.Timestamp(year=t1.year, month=t1.month, day=1))
        # Simplification for this synthetic fixture only (real release_calendar.csv does the exact
        # "31 days after month end" math): conservative is a few days before the NGCB release --
        # i.e. later in month t+1 than "live" (1st) but still before the exit trigger, which is all
        # these tests need to exercise the conservative-timing code path without a skipped trade.
        tfmsc_cons_pub = _roll_fwd(sessions, ngcb_pub - pd.Timedelta(days=5))
        rows.append({
            "month": str(p),
            "excess_natl": float(rng.normal(0, 1.0)),
            "longrange_excess_natl": float(rng.normal(0, 1.0)),
            "lr_share_chg": float(rng.normal(0, 0.5)),
            "hold_luck": float(rng.normal(0, 3.0)),
            "covid_flag": 0,
            "opsnet_public": opsnet_pub,
            "ngcb_public": ngcb_pub,
            "tfmsc_live_public": tfmsc_live_pub,
            "tfmsc_conservative_public": tfmsc_cons_pub,
        })
    return pd.DataFrame(rows)


# =================================================================================================
# CONFIGS sanity
# =================================================================================================
def test_configs_have_three_primary_and_unique_names():
    names = [c["name"] for c in step2.CONFIGS]
    assert len(names) == len(set(names)), "duplicate config name"
    primaries = {c["name"] for c in step2.CONFIGS if c["primary"]}
    assert primaries == {"A", "B_live", "C20"}


def test_configs_every_entry_has_required_keys():
    required = {"name", "primary", "sleeve", "build", "build_kwargs", "hedge", "hedge_mode", "notes"}
    for cfg in step2.CONFIGS:
        assert required.issubset(cfg.keys()), cfg["name"]
        assert cfg["sleeve"] in ("A", "B", "C")
        assert cfg["hedge_mode"] in ("dollar", "beta", "none")


def test_configs_params_are_json_serializable():
    for cfg in step2.CONFIGS:
        json.dumps(step2._config_params(cfg, 1_000_000.0))  # must not raise


# =================================================================================================
# universe_filter
# =================================================================================================
def test_universe_filter_drops_lvs_always():
    assert step2.universe_filter("LVS", "2015-01-01") is False
    assert step2.universe_filter("LVS", "2026-06-01") is False


def test_universe_filter_drops_czr_only_after_freeze_date():
    assert step2.universe_filter("CZR", "2020-01-01") is True
    assert step2.universe_filter("CZR", "2026-02-25") is True   # on the freeze date itself: kept
    assert step2.universe_filter("CZR", "2026-03-01") is False  # after: dropped


def test_universe_filter_keeps_everything_else():
    for sym in ("MGM", "WYNN", "RRR", "BYD", "SPY"):
        assert step2.universe_filter(sym, "2020-01-01") is True


# =================================================================================================
# exclude_mgm_bid
# =================================================================================================
class _FakeTrade:
    def __init__(self, overlap):
        self.meta = {"flags": {"mgm_bid_overlap": overlap}}


def test_exclude_mgm_bid_drops_only_overlapping_trades():
    trades = [_FakeTrade(False), _FakeTrade(True), _FakeTrade(False), _FakeTrade(True)]
    kept = step2.exclude_mgm_bid(trades)
    assert len(kept) == 2
    assert all(not t.meta["flags"]["mgm_bid_overlap"] for t in kept)


def test_exclude_mgm_bid_defaults_missing_flag_to_kept():
    class _NoFlags:
        meta = {}
    kept = step2.exclude_mgm_bid([_NoFlags()])
    assert len(kept) == 1


def test_exclude_mgm_bid_empty_list():
    assert step2.exclude_mgm_bid([]) == []


# =================================================================================================
# build_legs
# =================================================================================================
def test_build_legs_primary_is_dollar_neutral_rrr_byd():
    cfg = next(c for c in step2.CONFIGS if c["name"] == "A")
    legs = step2.build_legs(cfg)
    assert legs.long_basket == ["MGM", "WYNN"]
    assert legs.hedge == ["RRR", "BYD"]
    assert legs.hedge_mode == "dollar"
    assert legs.universe_filter is step2.universe_filter


def test_build_legs_spy_variant_is_beta_hedge():
    cfg = next(c for c in step2.CONFIGS if c["name"] == "A_spy_beta")
    legs = step2.build_legs(cfg)
    assert legs.hedge == ["SPY"]
    assert legs.hedge_mode == "beta"


# =================================================================================================
# build_trades (real src.lib.sleeves on the synthetic model_data)
# =================================================================================================
def test_build_trades_primary_configs_produce_trades(synthetic_md):
    for name in ("A", "B_live", "C20"):
        cfg = next(c for c in step2.CONFIGS if c["name"] == name)
        trades = step2.build_trades(cfg, synthetic_md)
        assert len(trades) > 0, f"{name} built zero trades from 30 months of synthetic data"
        assert all(tr.sleeve == cfg["sleeve"] for tr in trades)


def test_build_trades_minp24_variant_still_produces_some_trades(synthetic_md):
    # 30 months, min_periods=24 -> only the last ~6 months can have a non-NaN z.
    cfg = next(c for c in step2.CONFIGS if c["name"] == "A_minp24")
    trades = step2.build_trades(cfg, synthetic_md)
    assert 0 < len(trades) <= 6


def test_build_trades_ex_mgm_bid_never_errors_and_is_subset(synthetic_md):
    # Dev-sample months here never overlap the (2026) MGM bid window, so this should equal the
    # unfiltered count -- but the important thing is it runs cleanly and never grows the list.
    cfg_plain = next(c for c in step2.CONFIGS if c["name"] == "A")
    cfg_ex = next(c for c in step2.CONFIGS if c["name"] == "A_ex_mgm_bid")
    plain = step2.build_trades(cfg_plain, synthetic_md)
    ex = step2.build_trades(cfg_ex, synthetic_md)
    assert len(ex) <= len(plain)


# =================================================================================================
# summarize_result
# =================================================================================================
def test_summarize_result_gross_equals_net_mean_trade():
    idx = pd.date_range("2016-01-04", periods=4, freq="D")
    daily = pd.DataFrame({
        "gross_pnl": [1000.0, -500.0, 2000.0, 0.0], "cost_pnl": [0.0] * 4, "net_pnl": [1000.0, -500.0, 2000.0, 0.0],
        "gross_ret": [0.001, -0.0005, 0.002, 0.0], "net_ret": [0.001, -0.0005, 0.002, 0.0],
        "exposure": [1.0] * 4,
    }, index=idx)
    trades = pd.DataFrame({
        "sleeve": ["A", "A"], "signal_month": ["2016-01", "2016-02"],
        "info_ts": [idx[0], idx[1]], "entry_ts": [idx[0], idx[1]], "d0": [idx[0], idx[1]],
        "d1": [idx[2], idx[3]], "weight": [1.0, -1.0], "gross_ret": [0.01, 0.02],
        "cost_ret": [0.0, 0.0], "net_ret": [0.01, 0.02], "basket_ret": [0.01, 0.02],
        "hedge_ret": [0.0, 0.0], "hedge_ratio": [0.0, 0.0], "fill_source": ["1m", "1m"],
        "skipped_reason": ["", ""],
    })
    result = FakeBacktestResult(trades=trades, daily=daily)
    stats = step2.summarize_result(result)
    assert stats["n_trades"] == 2
    assert stats["mean_trade_gross"] == pytest.approx(stats["mean_trade_net"])
    assert stats["mean_trade_gross"] == pytest.approx(0.015)
    assert np.isfinite(stats["sharpe"])


def test_summarize_result_handles_empty_result():
    result = FakeBacktestResult(trades=pd.DataFrame(columns=TRADE_COLUMNS),
                                 daily=pd.DataFrame(columns=DAILY_COLUMNS))
    stats = step2.summarize_result(result)
    assert stats["n_trades"] == 0
    assert pd.isna(stats["sharpe"])
    assert pd.isna(stats["mean_trade_gross"])


def test_ok_trade_returns_filters_skipped_and_handles_missing_column():
    df = pd.DataFrame({"gross_ret": [0.1, 0.2, 0.3], "skipped_reason": ["", "exit_before_entry", ""]})
    out = step2._ok_trade_returns(df, "gross_ret")
    assert list(out) == [0.1, 0.3]
    assert step2._ok_trade_returns(df, "no_such_col").empty
    assert step2._ok_trade_returns(pd.DataFrame(columns=TRADE_COLUMNS), "gross_ret").empty
    assert step2._ok_trade_returns(None, "gross_ret").empty


# =================================================================================================
# write_checkpoint / _md_table
# =================================================================================================
def test_md_table_formats_floats_bools_and_nan():
    rows = [{"a": 1.23456, "b": True, "c": float("nan")}]
    table = step2._md_table(rows, ["a", "b", "c"])
    assert "1.2346" in table
    assert "yes" in table
    lines = table.splitlines()
    assert lines[-1].split("|")[3].strip() == ""  # NaN -> blank cell


def test_write_checkpoint_sections(tmp_path):
    rows = [
        {"config": "A", "sleeve": "A", "primary": True, "exclude_mgm_bid": False, "n_trades_built": 10,
         "n_trades": 10, "sharpe": 1.1, "ann_return": 0.05, "max_drawdown": -0.1, "calmar": 0.5,
         "hit_rate": 0.6, "mean_trade": 0.01},
        {"config": "A_ex_mgm_bid", "sleeve": "A", "primary": False, "exclude_mgm_bid": True,
         "n_trades_built": 10, "n_trades": 10, "sharpe": 1.1, "ann_return": 0.05, "max_drawdown": -0.1,
         "calmar": 0.5, "hit_rate": 0.6, "mean_trade": 0.01},
    ]
    path = step2.write_checkpoint(rows, tmp_path / "checkpoint_step2.md")
    text = path.read_text(encoding="utf-8")
    assert "# Step 2 checkpoint" in text
    assert "PRIMARY spec" in text
    assert "MGM People Inc. bid window" in text
    assert "A_ex_mgm_bid" in text


# =================================================================================================
# run_configs -- dry run never touches the engine
# =================================================================================================
def test_run_configs_dry_run_never_calls_engine_and_lists_every_config(capsys):
    def boom(*a, **k):
        raise AssertionError("dry-run must not call run_trades")
    out = step2.run_configs(run_trades_fn=boom, dry_run=True)
    assert out.empty
    printed = capsys.readouterr().out
    for cfg in step2.CONFIGS:
        assert cfg["name"] in printed
    assert printed.count("[PRIMARY]") == 3


# =================================================================================================
# run_configs -- full fake-engine run, end to end
# =================================================================================================
def test_run_configs_end_to_end_with_fake_engine(tmp_path, synthetic_md):
    run_calls, log_calls = [], []
    tables_dir = tmp_path / "tables"
    plots_dir = tmp_path / "plots"
    checkpoint_path = tmp_path / "checkpoint_step2.md"

    out = step2.run_configs(
        md=synthetic_md,
        run_trades_fn=make_fake_run_trades(run_calls),
        price_store=PRICES_SENTINEL,
        cost_model=COSTS_SENTINEL,
        log_run_fn=make_recording_log_run(log_calls),
        tables_dir=tables_dir, plots_dir=plots_dir, checkpoint_path=checkpoint_path,
    )

    # --- one row per config, 3 of them primary ---
    assert len(out) == len(step2.CONFIGS)
    assert set(out.loc[out["primary"], "config"]) == {"A", "B_live", "C20"}

    # --- every config actually ran through the fake engine with the right sentinels ---
    assert len(run_calls) == len(step2.CONFIGS)
    for call in run_calls:
        assert call["prices"] is PRICES_SENTINEL
        assert call["costs"] is COSTS_SENTINEL
        assert call["sample"] == "dev"
        assert call["base_notional"] == step2.BASE_NOTIONAL

    # --- hedge wiring reached the fake engine correctly ---
    spy_call = run_calls[[c["name"] for c in step2.CONFIGS].index("A_spy_beta")]
    assert spy_call["legs"].hedge == ["SPY"] and spy_call["legs"].hedge_mode == "beta"
    primary_a_call = run_calls[[c["name"] for c in step2.CONFIGS].index("A")]
    assert primary_a_call["legs"].hedge == ["RRR", "BYD"] and primary_a_call["legs"].hedge_mode == "dollar"

    # --- every config logged exactly once, with the right primary flag and step name ---
    assert len(log_calls) == len(step2.CONFIGS)
    logged_by_variant = {c["variant"]: c for c in log_calls}
    for cfg in step2.CONFIGS:
        logged = logged_by_variant[cfg["name"]]
        assert logged["step"] == "step2"
        assert logged["sample"] == "dev"
        assert logged["sleeve"] == cfg["sleeve"]
        assert logged["primary"] == cfg["primary"]
        assert "sharpe" in logged["metrics"]

    # --- output files written for every config ---
    for cfg in step2.CONFIGS:
        assert (tables_dir / f"trades_{cfg['name']}.csv").exists()
        assert (tables_dir / f"daily_{cfg['name']}.csv").exists()
    gross_csv = tables_dir / "sleeves_gross.csv"
    assert gross_csv.exists()
    gross = pd.read_csv(gross_csv)
    assert len(gross) == len(step2.CONFIGS)
    assert checkpoint_path.exists()

    # --- primary sleeves produced actual trades and a plot ---
    for name in ("A", "B_live", "C20"):
        row = out.loc[out["config"] == name].iloc[0]
        assert row["n_trades_built"] > 0
        assert (plots_dir / f"step2_{name}.png").exists()


def test_run_configs_with_empty_trades_writes_empty_result_without_crashing(tmp_path, synthetic_md):
    empty_config = [{**step2.CONFIGS[0], "name": "A_empty", "build": lambda md, **kw: []}]
    log_calls = []
    out = step2.run_configs(
        configs=empty_config, md=synthetic_md,
        run_trades_fn=make_fake_run_trades([]),
        price_store=PRICES_SENTINEL, cost_model=COSTS_SENTINEL,
        log_run_fn=make_recording_log_run(log_calls),
        tables_dir=tmp_path / "tables", plots_dir=tmp_path / "plots",
        checkpoint_path=tmp_path / "checkpoint_step2.md",
    )
    assert len(out) == 1
    assert out.iloc[0]["n_trades_built"] == 0
    assert pd.isna(out.iloc[0]["sharpe"])
    assert not (tmp_path / "plots" / "step2_A_empty.png").exists()  # nothing to plot
    assert len(log_calls) == 1


# =================================================================================================
# main() / CLI wiring
# =================================================================================================
def test_main_dry_run_flag_reaches_run_configs(monkeypatch, capsys):
    seen = {}
    def fake_run_configs(**kwargs):
        seen.update(kwargs)
        return pd.DataFrame()
    monkeypatch.setattr(step2, "run_configs", fake_run_configs)
    monkeypatch.setattr("sys.argv", ["step2_sleeves.py", "--dry-run"])
    step2.main()
    assert seen.get("dry_run") is True


def test_main_default_run_prints_summary_table(monkeypatch, capsys):
    def fake_run_configs(**kwargs):
        assert kwargs.get("dry_run") is False
        return pd.DataFrame([{"config": "A", "sleeve": "A", "primary": True, "n_trades_built": 5,
                               "n_trades": 5, "sharpe": 1.0, "ann_return": 0.1, "max_drawdown": -0.05}])
    monkeypatch.setattr(step2, "run_configs", fake_run_configs)
    monkeypatch.setattr("sys.argv", ["step2_sleeves.py"])
    step2.main()
    printed = capsys.readouterr().out
    assert "sleeves_gross.csv" in printed
    assert "checkpoint_step2.md" in printed


# =================================================================================================
# FIX ROUND -- fixtures: a 2016-01 .. 2024-12 monthly table with the REAL covid_flag / covid_base_flag
# definitions. The base-effect months (2022-07..2023-06) carry deliberately extreme signal values,
# so leaving them out of the expanding mean/std visibly changes every later z-score. Sleeve C's
# hold_luck is pinned to +/-12 around the COVID start so C trades sit on both sides of the window edge.
# =================================================================================================
import math
import re

import src.lib.sleeves as sleeves_lib
from src.config import DEV_END, TZ
from src.lib.signals import expanding_z, size_from_z, threshold_position
from src.lib.sleeves import Trade

DEV_END_TS = pd.Timestamp(DEV_END)
COVID_LO, COVID_HI = pd.Timestamp("2020-03-01"), pd.Timestamp("2022-06-30")
PINNED_HOLD_LUCK = {"2019-12": -12.0, "2020-01": 12.0, "2020-02": -12.0}


@pytest.fixture(scope="module")
def all_sessions():
    nyse = mcal.get_calendar("NYSE")
    return pd.DatetimeIndex(nyse.schedule(start_date="2016-01-01", end_date="2025-03-31").index).normalize()


@pytest.fixture(scope="module")
def covid_md(all_sessions):
    rng = np.random.default_rng(21)
    rows = []
    for p in pd.period_range("2016-01", "2024-12", freq="M"):
        m, t1 = str(p), p + 1
        covid = int("2020-03" <= m <= "2022-06")
        base = int("2021-03" <= m <= "2023-06")            # YoY base month (t-12) inside the COVID window
        base_only = bool(base and not covid)                # 2022-07 .. 2023-06
        ngcb = _roll_fwd(all_sessions, pd.Timestamp(year=t1.year, month=t1.month, day=26))
        rows.append({
            "month": m,
            "excess_natl": float(rng.normal(0, 1.0)) + (6.0 if base_only else 0.0),
            "longrange_excess_natl": float(rng.normal(0, 1.0)) + (6.0 if base_only else 0.0),
            "lr_share_chg": float(rng.normal(0, 0.5)),
            "hold_luck": PINNED_HOLD_LUCK.get(m, float(rng.normal(0, 3.0)) + (9.0 if base_only else 0.0)),
            "covid_flag": covid, "covid_base_flag": base,
            "opsnet_public": _roll_fwd(all_sessions, pd.Timestamp(year=t1.year, month=t1.month, day=20)),
            "ngcb_public": ngcb,
            "tfmsc_live_public": _roll_fwd(all_sessions, pd.Timestamp(year=t1.year, month=t1.month, day=1)),
            "tfmsc_conservative_public": _roll_fwd(all_sessions, ngcb - pd.Timedelta(days=6)),
        })
    return pd.DataFrame(rows)


def _cfg(name):
    return next(c for c in step2.CONFIGS if c["name"] == name)


def make_meta_session_fake_run_trades(calls: list, skip_every: int = 0):
    """Fake run_trades whose entry / exit days are the sessions sleeves.py stored in each trade's
    meta -- an independent source from step2's own trade_window() -- so the engine-side
    n_covid_window_trades is not computed with the same code as the filter being tested.
    skip_every=N voids every N-th trade the way the real engine does (skipped_reason set, no returns)."""
    def fake(trades, legs, prices, costs, base_notional=1_000_000.0, sample="dev"):
        calls.append({"trades": trades, "legs": legs, "sample": sample})
        rows, acc = [], {}
        for i, t in enumerate(trades):
            d0, d1 = pd.Timestamp(t.meta["entry_session"]), pd.Timestamp(t.meta["exit_session"])
            if skip_every and i % skip_every == skip_every - 1:
                rows.append({"sleeve": t.sleeve, "signal_month": t.signal_month, "info_ts": t.info_ts,
                             "entry_ts": t.info_ts, "d0": d0, "d1": d1, "weight": t.weight,
                             "fill_source": "1m", "skipped_reason": "leg_fill_mismatch"})
                continue
            gross = 0.01 * t.weight
            rows.append({"sleeve": t.sleeve, "signal_month": t.signal_month, "info_ts": t.info_ts,
                         "entry_ts": t.info_ts, "d0": d0, "d1": d1, "weight": t.weight,
                         "gross_ret": gross, "cost_ret": 0.0, "net_ret": gross, "basket_ret": gross,
                         "hedge_ret": 0.0, "hedge_ratio": 1.0, "fill_source": "1m", "skipped_reason": ""})
            acc[d1] = acc.get(d1, 0.0) + gross * base_notional * abs(t.weight)
        trades_df = pd.DataFrame(rows, columns=TRADE_COLUMNS)
        idx = pd.DatetimeIndex(sorted(acc))
        daily = pd.DataFrame(0.0, index=idx, columns=DAILY_COLUMNS)
        for d, pnl in acc.items():
            daily.loc[d, "gross_pnl"] = pnl
        daily["net_pnl"] = daily["gross_pnl"]
        daily["gross_ret"] = daily["gross_pnl"] / base_notional
        daily["net_ret"] = daily["gross_ret"]
        daily["exposure"] = 1.0
        return FakeBacktestResult(trades=trades_df, daily=daily)
    return fake


# =================================================================================================
# FIX ROUND -- the new configs (D21, D32, SPY-beta for B and C)
# =================================================================================================
@pytest.mark.parametrize("base", ["A", "B_live", "C20"])
def test_covid_variants_exist_for_every_primary_sleeve_and_differ_only_in_their_switch(base):
    b = _cfg(base)
    for key in ("skip_covid_base", "skip_covid_window_trades"):
        v = _cfg(f"{base}_{key}")
        assert v["primary"] is False and v["sleeve"] == b["sleeve"]
        assert v[key] is True and b[key] is False
        ignore = {"name", "primary", "notes"}
        diff = {k for k in set(v) | set(b) if k not in ignore and v.get(k) != b.get(k)}
        assert diff == {key, "regime"}, (v["name"], diff)          # D48: the switch also names its (replacing) mask
        assert v["regime"] == {"skip_covid_base": "d21_covid_base", "skip_covid_window_trades": "a1_handoff_window"}[key]
        assert b["regime"] == "policy"


@pytest.mark.parametrize("base", ["B_live", "C20"])
def test_spy_beta_variants_for_b_and_c(base):
    b, v = _cfg(base), _cfg(f"{base}_spy_beta")
    assert v["primary"] is False and v["sleeve"] == b["sleeve"]
    legs = step2.build_legs(v)
    assert legs.long_basket == ["MGM", "WYNN"] and legs.hedge == ["SPY"] and legs.hedge_mode == "beta"
    diff = {k for k in set(v) | set(b) if k not in {"name", "primary", "notes"} and v.get(k) != b.get(k)}
    assert diff == {"hedge", "hedge_mode"}


def test_every_config_carries_the_two_covid_switches_as_bools():
    for cfg in step2.CONFIGS:
        assert isinstance(cfg["skip_covid_base"], bool) and isinstance(cfg["skip_covid_window_trades"], bool)
    # only the six COVID variants switch anything on, and never together
    on = [c["name"] for c in step2.CONFIGS if c["skip_covid_base"] or c["skip_covid_window_trades"]]
    assert sorted(on) == sorted(f"{b}_skip_covid_{s}" for b in ("A", "B_live", "C20")
                                for s in ("base", "window_trades"))
    assert not any(c["skip_covid_base"] and c["skip_covid_window_trades"] for c in step2.CONFIGS)


def test_primaries_are_untouched_by_the_covid_switches():
    for name in ("A", "B_live", "C20"):
        c = _cfg(name)
        assert c["primary"] is True and c["skip_covid_base"] is False and c["skip_covid_window_trades"] is False
        assert c["exclude_mgm_bid"] is False


def test_config_params_log_the_covid_switches():
    p = step2._config_params(_cfg("A_skip_covid_window_trades"), 1e6)
    assert p["skip_covid_window_trades"] is True and p["skip_covid_base"] is False
    json.dumps(p)


def test_covid_window_constants_follow_config():
    assert step2.COVID_WINDOW_START == COVID_LO and step2.COVID_WINDOW_END == COVID_HI


# =================================================================================================
# FIX ROUND -- D21 skip_covid_base: covid_base_flag, the md copy, and the resulting trades
# =================================================================================================
def test_covid_base_flags_use_the_column_when_present():
    md = pd.DataFrame({"month": ["2016-01", "2016-02"], "covid_base_flag": [1, 0]})
    assert step2.covid_base_flags(md).tolist() == [1, 0]        # the column wins, whatever the months say


def test_covid_base_flags_derived_from_month_labels_when_no_column():
    months = [str(p) for p in pd.period_range("2020-01", "2023-12", freq="M")]
    flags = step2.covid_base_flags(pd.DataFrame({"month": months})).set_axis(months)
    assert flags["2021-02"] == 0                                 # base month 2020-02: still pre-COVID
    assert flags["2021-03"] == 1                                 # base month 2020-03: first COVID month
    assert flags["2022-06"] == 1 and flags["2022-07"] == 1       # base months 2021-06 / 2021-07
    assert flags["2023-06"] == 1                                 # base month 2022-06: last COVID month
    assert flags["2023-07"] == 0                                 # base month 2022-07: clean again
    assert int(flags.sum()) == 28                                # 2021-03 .. 2023-06


def test_derived_covid_base_flags_equal_the_real_model_data_column():
    path = sleeves_lib.MODEL_DATA_CSV
    if not path.exists():
        pytest.skip("data/model_data.csv not built")
    real = pd.read_csv(path, usecols=["month", "covid_base_flag"])
    derived = step2.covid_base_flags(real[["month"]])
    assert derived.to_numpy().tolist() == real["covid_base_flag"].astype(int).tolist()


def test_skip_covid_base_months_is_the_union_and_does_not_mutate_its_input(covid_md):
    before = covid_md.copy(deep=True)
    out = step2.skip_covid_base_months(covid_md)
    pd.testing.assert_frame_equal(covid_md, before)              # caller's table untouched
    flagged = set(out.loc[out["covid_flag"] == 1, "month"])
    assert flagged == {str(p) for p in pd.period_range("2020-03", "2023-06", freq="M")}
    assert set(out.columns) == set(covid_md.columns)


def test_skip_covid_base_months_works_without_the_column_and_on_an_empty_stand_in():
    months = [str(p) for p in pd.period_range("2022-01", "2023-12", freq="M")]
    md = pd.DataFrame({"month": months, "covid_flag": [int(m <= "2022-06") for m in months]})
    out = step2.skip_covid_base_months(md)
    assert out.loc[out["month"] == "2023-06", "covid_flag"].item() == 1
    assert out.loc[out["month"] == "2023-07", "covid_flag"].item() == 0
    empty = pd.DataFrame()
    assert step2.skip_covid_base_months(empty) is empty          # nothing to flag, nothing to crash


@pytest.mark.parametrize("name", ["A", "B_live", "C20"])
def test_skip_covid_base_never_trades_the_flagged_months(name, covid_md):
    prim = step2.build_trades(_cfg(name), covid_md)
    var = step2.build_trades(_cfg(f"{name}_skip_covid_base"), covid_md)
    base_months = {str(p) for p in pd.period_range("2022-07", "2023-06", freq="M")}
    assert any(t.signal_month in base_months for t in prim), "fixture should make the primary trade them"
    assert not any("2020-03" <= t.signal_month <= "2023-06" for t in var)
    # months before the first flagged one are built from an identical history -> identical trades
    pre = lambda ts: [(t.signal_month, t.weight) for t in ts if t.signal_month < "2020-01"]   # before any mask difference
    assert pre(var) == pre(prim) and len(pre(var)) > 5


@pytest.mark.parametrize("name,col,kind", [("A", "excess_natl", "size"),
                                            ("B_live", "longrange_excess_natl", "size"),
                                            ("C20", "hold_luck", "threshold")])
def test_skip_covid_base_leaves_flagged_months_out_of_the_zscore_history(name, col, kind, covid_md):
    """Independent recomputation: expanding_z with exclude = covid_flag OR covid_base_flag."""
    union = ((covid_md["covid_flag"] == 1) | (covid_md["covid_base_flag"] == 1)).astype(float)
    raw = pd.Series(covid_md[col].to_numpy(float), index=covid_md["month"].to_numpy())
    z = expanding_z(raw, min_periods=12, exclude=pd.Series(union.to_numpy(), index=raw.index), past_only=True)
    var = step2.build_trades(_cfg(f"{name}_skip_covid_base"), covid_md)
    prim = step2.build_trades(_cfg(name), covid_md)
    late = [t for t in var if t.signal_month >= "2023-07"]
    assert len(late) >= 2
    for t in late:
        want = size_from_z(z[t.signal_month], cap=2.0) if kind == "size" else threshold_position(z[t.signal_month], k=1.0)
        assert t.weight == pytest.approx(want), (name, t.signal_month)
        assert t.meta["z"] == pytest.approx(z[t.signal_month])
    # ... which really is different from leaving the extreme base-effect months in the history: after
    # 2023-06 the variant trades different months (Sleeve C's threshold) or sizes them from different z's
    prim_late = {t.signal_month: t.meta["z"] for t in prim if t.signal_month >= "2023-07"}
    var_late = {t.signal_month: t.meta["z"] for t in late}
    assert set(prim_late) != set(var_late) or any(
        not math.isclose(var_late[m], prim_late[m], rel_tol=1e-6) for m in var_late)


def test_build_trades_without_info_still_returns_a_plain_list(covid_md):
    trades = step2.build_trades(_cfg("A"), covid_md)
    assert isinstance(trades, list) and all(hasattr(t, "signal_month") for t in trades)


@pytest.mark.parametrize("name,builder,kwargs", [
    ("A", build_sleeve_A, {}),
    ("B_live", build_sleeve_B, {"version": "live", "signal": "longrange_excess_natl"}),
    ("C20", build_sleeve_C, {"hold_days": 20}),
])
def test_primary_trades_are_exactly_what_sleeves_py_builds(name, builder, kwargs, covid_md):
    """The primary spec must not be touched by any of the new switches: build_trades() on a primary
    config returns the same trades as calling the sleeve builder directly."""
    direct = builder(covid_md, **kwargs)
    via_step2 = step2.build_trades(_cfg(name), covid_md)
    key = lambda ts: [(t.signal_month, t.info_ts, t.exit_rule, t.weight) for t in ts]
    assert key(via_step2) == key(direct) and len(direct) > 20


def test_build_trades_with_a_stand_in_builder_and_an_empty_model_data_table():
    """step3's tests swap every config's `build` for a fake and pass an EMPTY md.  Since D48 the regime mask is a
    PARAMETER of the builder (params['regime']), not a filter step2 applies afterwards: the stand-in's trades come
    back untouched and the builder is handed the config's own mask."""
    seen = []

    def fake_build(md, **kw):
        seen.append(kw)
        return [Trade(sleeve="X", signal_month=m, info_ts=pd.Timestamp(f"{m}-10 10:00", tz=TZ),
                      exit_rule=("hold_days", 5), weight=1.0, meta={"flags": {"mgm_bid_overlap": False}})
                for m in ("2019-06", "2020-04", "2023-02")]
    for cfg in step2.CONFIGS:
        info, seen[:] = {}, []
        trades = step2.build_trades({**cfg, "build": fake_build}, pd.DataFrame(), info)
        assert [t.signal_month for t in trades] == ["2019-06", "2020-04", "2023-02"], cfg["name"]
        assert seen[0]["params"]["regime"] == cfg["regime"], cfg["name"]
        assert info["added_months"] == [] and info["dropped_months"] == [], cfg["name"]


# =================================================================================================
# FIX ROUND -- D32 skip_covid_window_trades: the holding-window arithmetic
# =================================================================================================
def _trade(info, exit_rule, weight=1.0):
    return Trade(sleeve="A", signal_month="2020-01", info_ts=pd.Timestamp(info, tz=TZ),
                 exit_rule=exit_rule, weight=weight, meta={})


# (info_ts, exit_rule, expected first_day, expected last_day, overlaps 2020-03-01..2022-06-30?)
WINDOW_CASES = [
    ("2020-02-26 17:00", ("close_on", pd.Timestamp("2020-02-28")), "2020-02-27", "2020-02-28", False),  # ends the day before
    ("2020-02-26 17:00", ("close_on", pd.Timestamp("2020-03-02")), "2020-02-27", "2020-03-02", True),   # exits on the 1st session in
    ("2020-02-26 17:00", ("close_on", pd.Timestamp("2020-03-01")), "2020-02-27", "2020-03-02", True),   # Sunday exit rolls to Monday
    ("2020-02-14 17:00", ("hold_days", 5), "2020-02-18", "2020-02-25", False),    # Presidents Day skipped; 5 sessions
    ("2020-02-14 17:00", ("hold_days", 10), "2020-02-18", "2020-03-03", True),    # 10 sessions reaches into March
    ("2022-06-29 17:00", ("close_on", pd.Timestamp("2022-07-05")), "2022-06-30", "2022-07-05", True),   # enters on the last day
    ("2022-06-30 09:30", ("hold_days", 3), "2022-06-30", "2022-07-06", True),     # 09:30 info fills the same session
    ("2022-06-30 17:00", ("close_on", pd.Timestamp("2022-07-06")), "2022-07-01", "2022-07-06", False),  # enters the day after
    ("2022-07-02 10:00", ("hold_days", 2), "2022-07-05", "2022-07-07", False),    # Saturday info -> Tue (Jul 4 closed)
    ("2022-06-24 17:00", ("hold_days", 3), "2022-06-27", "2022-06-30", True),     # exits on the last day
    ("2021-03-10 17:00", ("hold_days", 5), "2021-03-11", "2021-03-18", True),     # wholly inside
    ("2023-01-10 17:00", ("hold_days", 20), "2023-01-11", "2023-02-09", False),   # wholly after
    ("2019-12-02 10:00", ("hold_days", 20), "2019-12-02", "2019-12-31", False),   # wholly before (10:00 fills same session)
]


@pytest.mark.parametrize("info,rule,first,last,overlap", WINDOW_CASES)
def test_trade_window_and_overlap_edges(info, rule, first, last, overlap):
    t = _trade(info, rule)
    assert step2.trade_window(t) == (pd.Timestamp(first), pd.Timestamp(last))
    assert step2.overlaps_covid_window(*step2.trade_window(t)) is overlap
    assert (step2.drop_covid_window_trades([t]) == []) is overlap


def test_trade_window_rejects_an_unknown_exit_rule():
    with pytest.raises(ValueError):
        step2.trade_window(_trade("2020-02-26 17:00", ("hold_weeks", 2)))


def test_trade_window_treats_a_naive_info_ts_as_new_york_time():
    t = Trade(sleeve="A", signal_month="2020-01", info_ts=pd.Timestamp("2020-02-26 17:00"),
              exit_rule=("hold_days", 1), weight=1.0, meta={})
    assert step2.trade_window(t)[0] == pd.Timestamp("2020-02-27")


def test_drop_covid_window_trades_keeps_order_and_handles_empty():
    keep1 = _trade("2019-12-02 10:00", ("hold_days", 20))
    gone = _trade("2021-03-10 17:00", ("hold_days", 5))
    keep2 = _trade("2023-01-10 17:00", ("hold_days", 20))
    assert step2.drop_covid_window_trades([keep1, gone, keep2]) == [keep1, keep2]
    assert step2.drop_covid_window_trades([]) == []


@pytest.mark.parametrize("cfg_name", [c["name"] for c in step2.CONFIGS])
def test_trade_window_matches_the_sessions_sleeves_py_stores_in_meta(cfg_name, covid_md):
    """Independent cross-check of step2's window arithmetic against sleeves.py's own entry / exit
    session proxies, for every config (base, optimistic and conservative timing; A, B and C)."""
    trades = step2.build_trades(_cfg(cfg_name), covid_md)
    assert trades, cfg_name
    for t in trades:
        got = step2.trade_window(t)
        assert got == (pd.Timestamp(t.meta["entry_session"]), pd.Timestamp(t.meta["exit_session"])), \
            (cfg_name, t.signal_month)


@pytest.mark.parametrize("name", ["A", "B_live", "C20"])
def test_window_variant_drops_exactly_the_overlapping_trades(name, covid_md):
    """A1 (D48: it REPLACES the primary mask): the D4 signal-month skip + any trade whose holding window touches
    2020-03-01..2022-06-30.  = the old-D4 trades minus the overlapping ones, weights unchanged."""
    info = {}
    var = step2.build_trades(_cfg(f"{name}_skip_covid_window_trades"), covid_md, info)
    d4 = step2.build_trades(_cfg(f"{name}_regime_d4_old"), covid_md)
    prim = step2.build_trades(_cfg(name), covid_md)
    overlaps = lambda t: (pd.Timestamp(t.meta["entry_session"]) <= COVID_HI      # noqa: E731
                          and pd.Timestamp(t.meta["exit_session"]) >= COVID_LO)
    expect_gone = [t.signal_month for t in d4 if overlaps(t)]
    assert len(expect_gone) >= 1                              # not a no-op on this fixture
    assert [t.signal_month for t in var] == [t.signal_month for t in d4 if not overlaps(t)]
    assert not any(overlaps(t) for t in var)
    assert {t.signal_month: t.weight for t in var} == {t.signal_month: t.weight for t in d4 if not overlaps(t)}
    # the info dict compares with the PRIMARY (policy) spec
    assert info["dropped_months"] == [t.signal_month for t in prim if t.signal_month not in {v.signal_month for v in var}]
    assert info["added_months"] == sorted({v.signal_month for v in var} - {t.signal_month for t in prim})


def test_build_trades_info_for_plain_base_and_mgm_configs(covid_md, monkeypatch):
    info = {}
    step2.build_trades(_cfg("A"), covid_md, info)
    assert info == {"dropped_months": [], "added_months": []}
    info = {}
    var = step2.build_trades(_cfg("A_skip_covid_base"), covid_md, info)
    prim = step2.build_trades(_cfg("A"), covid_md)
    in_base = [t.signal_month for t in prim if "2022-07" <= t.signal_month <= "2023-06"]
    assert len(in_base) == 12 and set(in_base) <= set(info["dropped_months"])
    # the OLD D21 mask is a hindsight mask that REPLACES the primary: it also drops the primary's 2021-12..2022-06 months
    # (covid_flag until 2022-06) and may admit months the primary blocks (2020-02 enters after the closure order)
    assert set(info["dropped_months"]) == {t.signal_month for t in prim} - {t.signal_month for t in var}
    assert set(info["added_months"]) == {t.signal_month for t in var} - {t.signal_month for t in prim}
    assert all(m <= "2022-06" for m in info["dropped_months"] if m not in in_base)
    # inject a dev-period MGM bid window: the ex_mgm_bid config reports the trades it removed
    monkeypatch.setattr(sleeves_lib, "_load_mgm_bid_windows",
                        lambda path=None: [(pd.Timestamp("2018-01-01"), pd.Timestamp("2018-12-31"))])
    info = {}
    ex = step2.build_trades(_cfg("A_ex_mgm_bid"), covid_md, info)
    assert len(info["dropped_months"]) > 0
    assert len(ex) == len(step2.build_trades(_cfg("A"), covid_md)) - len(info["dropped_months"])


def test_run_one_config_passes_info_through(covid_md):
    info, calls = {}, []
    trades, result = step2.run_one_config(_cfg("A_skip_covid_window_trades"), covid_md,
                                          run_trades_fn=make_meta_session_fake_run_trades(calls),
                                          price_store=PRICES_SENTINEL, cost_model=COSTS_SENTINEL, info=info)
    assert len(calls) == 1 and calls[0]["sample"] == "dev"       # exactly one engine call per config
    assert calls[0]["trades"] is trades and len(info["dropped_months"]) >= 1


@pytest.mark.parametrize("df,expect", [
    (None, []),
    (pd.DataFrame(columns=TRADE_COLUMNS), []),
    (pd.DataFrame({"gross_ret": [0.1]}), []),                                   # no d0/d1 columns at all
    (pd.DataFrame({"signal_month": ["a", "b", "c", "d", "e", "f"],
                   "d0": pd.to_datetime(["2020-02-20", "2020-02-27", "2022-06-30", "2022-07-01", "2021-05-03", pd.NaT]),
                   "d1": pd.to_datetime(["2020-02-28", "2020-03-02", "2022-07-06", "2022-07-06", "2021-05-10", pd.NaT]),
                   "skipped_reason": ["", "", "", "", "straddles_holdout", ""]}),
     ["b", "c"]),                      # a: ends before; b: exits 03-02; c: enters 06-30; d: enters after; e: skipped; f: NaT
])
def test_covid_window_hits_counts_only_executed_overlapping_trades(df, expect):
    assert step2.covid_window_hits(df) == expect


# =================================================================================================
# FIX ROUND -- run_configs end to end: new sleeves_gross.csv columns, runs.csv, checkpoint
# =================================================================================================
def _subset(*names):
    return [_cfg(n) for n in names]


COVID_SUBSET = ("A", "A_skip_covid_base", "A_skip_covid_window_trades",
                "B_live", "B_live_skip_covid_base", "B_live_skip_covid_window_trades",
                "C20", "C20_skip_covid_base", "C20_skip_covid_window_trades")


@pytest.fixture(scope="module")
def covid_run(covid_md, tmp_path_factory):
    out = tmp_path_factory.mktemp("covid_run")
    mp = pytest.MonkeyPatch()
    mp.setattr(step2, "equity_and_drawdown", lambda *a, **k: None)     # plots are covered elsewhere; keep this fast
    logged, calls = [], []
    try:
        table = step2.run_configs(
            _subset(*COVID_SUBSET), md=covid_md, run_trades_fn=make_meta_session_fake_run_trades(calls),
            price_store=PRICES_SENTINEL, cost_model=COSTS_SENTINEL,
            log_run_fn=lambda **kw: logged.append(kw) or f"id{len(logged)}",
            tables_dir=out / "t", plots_dir=out / "p", checkpoint_path=out / "ck.md")
    finally:
        mp.undo()
    return dict(out=out, table=table.set_index("config"), logged=logged, calls=calls,
                text=(out / "ck.md").read_text(encoding="utf-8"))


def test_covid_run_logs_each_config_once_with_the_right_primary_flag(covid_run):
    logged = covid_run["logged"]
    assert [kw["variant"] for kw in logged] == list(COVID_SUBSET)
    assert [kw["primary"] for kw in logged] == [name in ("A", "B_live", "C20") for name in COVID_SUBSET]
    assert all(kw["step"] == "step2" and kw["sample"] == "dev" for kw in logged)
    assert len(covid_run["calls"]) == len(COVID_SUBSET)           # one engine call per config, no extras
    by_variant = {kw["variant"]: kw["params"] for kw in logged}
    assert by_variant["B_live_skip_covid_base"]["skip_covid_base"] is True
    assert by_variant["B_live"]["skip_covid_base"] is False


def _overlapping_months(cfg_name, covid_md):
    return [t.signal_month for t in step2.build_trades(_cfg(cfg_name), covid_md)
            if pd.Timestamp(t.meta["entry_session"]) <= COVID_HI and pd.Timestamp(t.meta["exit_session"]) >= COVID_LO]


@pytest.mark.parametrize("name", ["A", "B_live", "C20"])
def test_window_trades_counted_per_sleeve_and_removed_by_the_variant(name, covid_run, covid_md):
    g = covid_run["table"]
    for cfg_name in (name, f"{name}_skip_covid_base", f"{name}_skip_covid_window_trades"):
        expect = _overlapping_months(cfg_name, covid_md)       # from sleeves.py's own entry/exit sessions
        assert g.loc[cfg_name, "n_covid_window_trades"] == len(expect), cfg_name
        got = g.loc[cfg_name, "covid_window_months"]
        assert (str(got).split(";") if len(expect) else []) == expect or (not expect and pd.isna(got)), cfg_name
    assert len(_overlapping_months(name, covid_md)) >= 1            # the primary has trades D32 would drop
    v = g.loc[f"{name}_skip_covid_window_trades"]
    assert v["n_covid_window_trades"] == 0 and (pd.isna(v["covid_window_months"]) or v["covid_window_months"] == "")
    # everything the primary trades inside the window is among the dropped months
    assert set(_overlapping_months(name, covid_md)) <= set(v["dropped_months"].split(";"))
    prim = step2.build_trades(_cfg(name), covid_md)
    assert v["n_trades_built"] == g.loc[name, "n_trades_built"] - v["n_dropped_by_filters"] + v["n_added_by_filters"]
    assert len(prim) == g.loc[name, "n_trades_built"]


@pytest.mark.parametrize("name", ["A", "B_live", "C20"])
def test_base_variant_reports_the_months_it_removed(name, covid_run, covid_md):
    g = covid_run["table"]
    prim = step2.build_trades(_cfg(name), covid_md)
    var = step2.build_trades(_cfg(f"{name}_skip_covid_base"), covid_md)
    in_base = [t.signal_month for t in prim if "2022-07" <= t.signal_month <= "2023-06"]
    v = g.loc[f"{name}_skip_covid_base"]
    assert len(in_base) >= 1
    dropped = v["dropped_months"].split(";")
    assert set(in_base) <= set(dropped) and v["n_dropped_by_filters"] == len(dropped)
    assert set(dropped) == {t.signal_month for t in prim} - {t.signal_month for t in var}
    added = [m for m in str(v["added_months"]).split(";") if m and m != "nan"]
    assert set(added) == {t.signal_month for t in var} - {t.signal_month for t in prim}
    assert g.loc[name, "n_dropped_by_filters"] == 0 and g.loc[name, "n_added_by_filters"] == 0


def test_sleeves_gross_csv_has_the_new_columns_and_a_span_per_config(covid_run):
    gross = pd.read_csv(covid_run["out"] / "t" / "sleeves_gross.csv")
    for col in ("skip_covid_base", "skip_covid_window_trades", "n_dropped_by_filters", "n_added_by_filters",
                "dropped_months", "added_months", "n_covid_window_trades", "covid_window_months",
                "first_day", "last_day", "flag", "run_id"):
        assert col in gross.columns, col
    assert gross["config"].tolist() == list(COVID_SUBSET)
    assert (pd.to_datetime(gross["first_day"]) <= pd.to_datetime(gross["last_day"])).all()
    by = gross.set_index("config")
    assert bool(by.loc["A_skip_covid_base", "skip_covid_base"]) is True
    assert bool(by.loc["A", "skip_covid_base"]) is False
    # Sharpe is computed over the config's own span -> first/last day are the daily table's own ends
    for name in COVID_SUBSET:
        d = pd.read_csv(covid_run["out"] / "t" / f"daily_{name}.csv", index_col="date", parse_dates=True)
        assert str(d.index.min().date()) == by.loc[name, "first_day"]
        assert str(d.index.max().date()) == by.loc[name, "last_day"]


def test_checkpoint_has_a_covid_section_with_every_primary_next_to_its_variants(covid_run):
    text = covid_run["text"]
    assert "## Regime masks (D48)" in text
    sec = text.split("## Regime masks")[1].split("## With vs without the MGM")[0]
    for name in COVID_SUBSET:
        assert f"| {name} |" in sec, name
    assert "n_covid_window_trades" in sec and "vs_primary" in sec
    assert "WARNING" not in text                                    # engine fills agree with the filter
    # the dropped trades are named by signal month in the vs_primary column
    a_row = next(l for l in sec.splitlines() if l.startswith("| A_skip_covid_window_trades |"))
    assert re.search(r"-\d+ \(20", a_row), a_row
    base_row = next(l for l in sec.splitlines() if l.startswith("| A_skip_covid_base |"))
    assert "-19 (2021-12..2023-06)" in base_row and "+1 (2020-02)" in base_row
    # primaries stay in their own section, variants out of it
    prim_sec = text.split("## PRIMARY spec")[1].split("## Variants")[0]
    assert "| A |" in prim_sec and "skip_covid" not in prim_sec
    var_sec = text.split("## Variants")[1].split("## Regime masks")[0]
    assert "| A_skip_covid_base |" in var_sec and "| A_skip_covid_window_trades |" in var_sec


def test_checkpoint_warns_if_a_window_variant_still_has_trades_in_the_window(tmp_path):
    rows = [{"config": "A", "sleeve": "A", "primary": True, "n_trades_built": 3, "n_trades": 3,
             "n_covid_window_trades": 1, "covid_window_months": "2020-02"},
            {"config": "A_skip_covid_window_trades", "sleeve": "A", "primary": False,
             "skip_covid_window_trades": True, "n_trades_built": 2, "n_trades": 3,
             "n_covid_window_trades": 1, "covid_window_months": "2020-02"}]
    text = step2.write_checkpoint(rows, tmp_path / "ck.md").read_text(encoding="utf-8")
    assert "WARNING: A_skip_covid_window_trades still has 1 executed trade(s)" in text


def test_checkpoint_covid_section_without_variant_rows_says_so(tmp_path):
    rows = [{"config": "A", "sleeve": "A", "primary": True, "n_trades_built": 3, "n_trades": 3}]
    text = step2.write_checkpoint(rows, tmp_path / "ck.md").read_text(encoding="utf-8")
    assert "(no regime variant rows in this run)" in text


# =================================================================================================
# FIX ROUND -- reading flags (NON-RESULT, UPPER BOUND, assumes live ADS-B) and the checkpoint notes
# =================================================================================================
@pytest.mark.parametrize("df,expect", [
    (None, {}),
    (pd.DataFrame(columns=TRADE_COLUMNS), {}),
    (pd.DataFrame({"gross_ret": [0.1]}), {}),                                    # no skipped_reason column
    (pd.DataFrame({"skipped_reason": ["", "leg_fill_mismatch", None, "exit_before_entry", "leg_fill_mismatch"]}),
     {"exit_before_entry": 1, "leg_fill_mismatch": 2}),                          # sorted by reason, '' / None = executed
    (pd.DataFrame({"skipped_reason": ["", ""]}), {}),
])
def test_skipped_reason_counts(df, expect):
    assert step2.skipped_reason_counts(df) == expect


def test_run_configs_reports_engine_skips_per_reason(covid_md, tmp_path, monkeypatch):
    monkeypatch.setattr(step2, "equity_and_drawdown", lambda *a, **k: None)
    out = step2.run_configs(_subset("A", "C20"), md=covid_md,
                            run_trades_fn=make_meta_session_fake_run_trades([], skip_every=4),
                            price_store=PRICES_SENTINEL, cost_model=COSTS_SENTINEL, log_run_fn=lambda **kw: "id",
                            tables_dir=tmp_path / "t", plots_dir=tmp_path / "p", checkpoint_path=tmp_path / "ck.md")
    g = out.set_index("config")
    for name in ("A", "C20"):
        built = int(g.loc[name, "n_trades_built"])
        n_skip = built // 4
        assert n_skip >= 1
        assert g.loc[name, "n_skipped"] == n_skip and g.loc[name, "n_trades"] == built - n_skip
        assert g.loc[name, "skipped_reasons"] == f"leg_fill_mismatch:{n_skip}"
    text = (tmp_path / "ck.md").read_text(encoding="utf-8")
    n_a = int(g.loc["A", "n_trades_built"]) // 4
    assert f"| A | A | {g.loc['A', 'n_trades_built']} | {g.loc['A', 'n_trades']} | leg_fill_mismatch:{n_a} |" in text
    assert "skipped_reasons" in text.split("## Reading notes")[1]
    gross = pd.read_csv(tmp_path / "t" / "sleeves_gross.csv").set_index("config")
    assert gross.loc["A", "skipped_reasons"] == f"leg_fill_mismatch:{n_a}"


def test_run_configs_leaves_skipped_reasons_blank_when_nothing_is_skipped(covid_run):
    g = covid_run["table"]
    assert (g["n_skipped"] == 0).all() and (g["skipped_reasons"] == "").all()


def test_compact_months_uses_a_range_only_for_a_consecutive_run():
    assert step2._compact_months([]) == "0" and step2._compact_months("") == "0"
    assert step2._compact_months("2020-01;2020-02") == "2 (2020-01, 2020-02)"
    assert step2._compact_months(["2022-07", "2022-08", "2022-09", "2022-10"]) == \
        "4 (2022-07, 2022-08, 2022-09, 2022-10)"                       # 4 or fewer: always spelled out
    run = [f"2022-{m:02d}" for m in range(7, 13)] + ["2023-01"]
    assert step2._compact_months(run) == "7 (2022-07..2023-01)"        # consecutive run of more than 4
    gap_in_run = run[:3] + run[4:]                                      # 2022-10 missing -> spelled out
    assert step2._compact_months(gap_in_run) == "6 (" + ", ".join(gap_in_run) + ")"
    gappy =["2022-09", "2022-11", "2022-12", "2023-01", "2023-03", "2023-04", "2023-05"]
    assert step2._compact_months(gappy) == "7 (" + ", ".join(gappy) + ")"   # a gap -> never shown as a range


def test_vs_primary_formats_dropped_and_added_months():
    assert step2._vs_primary({}) == "-"
    assert step2._vs_primary({"dropped_months": "", "added_months": ""}) == "-"
    assert step2._vs_primary({"dropped_months": "2020-01;2020-02", "added_months": ""}) == "-2 (2020-01, 2020-02)"
    assert step2._vs_primary({"dropped_months": "", "added_months": "2023-08"}) == "+1 (2023-08)"
    assert step2._vs_primary({"dropped_months": "2022-07", "added_months": "2023-08"}) == "-1 (2022-07) / +1 (2023-08)"


def test_reading_flags():
    assert step2.reading_flags(_cfg("A"), 66) == ""
    assert step2.reading_flags(_cfg("C20"), 31) == ""
    assert step2.reading_flags(_cfg("B_live"), 66) == "assumes live ADS-B"
    assert step2.reading_flags(_cfg("B_lrshare"), 66) == "assumes live ADS-B"
    assert step2.reading_flags(_cfg("B_live_skip_covid_base"), 54) == "assumes live ADS-B"
    assert step2.reading_flags(_cfg("A_timing_opt"), 66) == "UPPER BOUND"
    assert step2.reading_flags(_cfg("A_timing_cons"), 66) == ""
    # B conservative does NOT rest on the live-ADS-B assumption; with one trade it is a non-result
    assert step2.reading_flags(_cfg("B_cons"), 1) == "NON-RESULT (n=1)"
    assert step2.reading_flags(_cfg("B_cons"), 0) == "NON-RESULT (n=0)"
    assert step2.reading_flags(_cfg("B_live"), 3) == "assumes live ADS-B; NON-RESULT (n=3)"
    # the threshold: MIN_TRADES_FOR_RESULT executed trades is enough
    assert "NON-RESULT" not in step2.reading_flags(_cfg("A"), step2.MIN_TRADES_FOR_RESULT)
    assert "NON-RESULT" in step2.reading_flags(_cfg("A"), step2.MIN_TRADES_FOR_RESULT - 1)
    assert step2.reading_flags(_cfg("A"), None) == "" and step2.reading_flags(_cfg("A"), float("nan")) == ""


def test_checkpoint_flags_rows_and_explains_them(tmp_path):
    base = {"sleeve": "B", "primary": False, "sharpe": 9.9, "ann_return": 0.1, "max_drawdown": -0.1}
    rows = [{"config": "B_live", "primary": True, "n_trades_built": 66, "n_trades": 66, "sleeve": "B",
             "flag": "assumes live ADS-B"},
            {"config": "B_cons", "n_trades_built": 1, "n_trades": 1, "flag": "NON-RESULT (n=1)", **base},
            {"config": "A_timing_opt", "n_trades_built": 66, "n_trades": 66, "flag": "UPPER BOUND", **base}]
    text = step2.write_checkpoint(rows, tmp_path / "ck.md").read_text(encoding="utf-8")
    var_sec = text.split("## Variants")[1].split("## COVID")[0]
    assert "| B_cons |" in var_sec and "NON-RESULT (n=1)" in var_sec and "UPPER BOUND" in var_sec
    prim_sec = text.split("## PRIMARY spec")[1].split("## Variants")[0]
    assert "| B_live | B | 66 | 66 |" in prim_sec and "assumes live ADS-B" in prim_sec
    notes = text.split("## Reading notes")[1]
    for needle in ("Spans differ", "NON-RESULT", "UPPER BOUND", "assumes live ADS-B", "append-only",
                   "DECISIONS.md D3", "Sleeve A only"):
        assert needle in notes, needle


def test_run_configs_flags_a_non_result_in_the_csv_and_the_checkpoint(covid_md, tmp_path, monkeypatch):
    monkeypatch.setattr(step2, "equity_and_drawdown", lambda *a, **k: None)
    tiny = {**_cfg("A"), "name": "A_tiny", "primary": False,
            "build": lambda md, **kw: step2.build_sleeve_A(md, **kw)[:3]}
    out = step2.run_configs([_cfg("A"), tiny, _cfg("B_live")], md=covid_md,
                            run_trades_fn=make_meta_session_fake_run_trades([]), price_store=PRICES_SENTINEL,
                            cost_model=COSTS_SENTINEL, log_run_fn=lambda **kw: "id",
                            tables_dir=tmp_path / "t", plots_dir=tmp_path / "p", checkpoint_path=tmp_path / "ck.md")
    g = out.set_index("config")
    assert g.loc["A_tiny", "flag"] == "NON-RESULT (n=3)"
    assert g.loc["A", "flag"] == ""
    assert g.loc["B_live", "flag"] == "assumes live ADS-B"
    text = (tmp_path / "ck.md").read_text(encoding="utf-8")
    assert "| A_tiny | A | 3 | 3 |" in text and "NON-RESULT (n=3)" in text


# =================================================================================================
# FIX ROUND -- MGM-bid note is built from data/corporate_events.csv (cannot go stale)
# =================================================================================================
def test_mgm_bid_note_after_the_dev_sample():
    note = step2.mgm_bid_note([(pd.Timestamp("2026-06-01"), pd.Timestamp("2026-09-23"))])
    assert "Bid window: 2026-06-01 to 2026-09-23" in note and "entirely after the development sample" in note
    assert "2024-12-31" in note and "exactly match its primary row" in note


def test_mgm_bid_note_overlapping_the_dev_sample_says_so():
    note = step2.mgm_bid_note([(pd.Timestamp("2019-01-01"), pd.Timestamp("2019-12-31"))])
    assert "Bid window: 2019-01-01 to 2019-12-31" in note and "overlaps the development sample" in note
    assert "entirely after" not in note


def test_mgm_bid_note_open_ended_and_empty_and_unreadable(monkeypatch):
    assert "open end" in step2.mgm_bid_note([(pd.Timestamp("2026-06-01"), pd.Timestamp.max)])
    assert "No MGM bid window" in step2.mgm_bid_note([])

    def boom(path=None):
        raise FileNotFoundError("corporate_events.csv")
    monkeypatch.setattr(sleeves_lib, "_load_mgm_bid_windows", boom)
    assert "Could not read the MGM bid window" in step2.mgm_bid_note()


def test_mgm_bid_note_follows_the_events_file_at_call_time(monkeypatch):
    monkeypatch.setattr(sleeves_lib, "_load_mgm_bid_windows",
                        lambda path=None: [(pd.Timestamp("2017-02-01"), pd.Timestamp("2017-03-01"))])
    assert "Bid window: 2017-02-01 to 2017-03-01" in step2.mgm_bid_note()
    assert "2017-02-01" not in step2.MGM_BID_NOTE                  # the import-time copy is not what the checkpoint uses


def test_module_constant_matches_the_real_events_file():
    wins = [(s, e) for s, e in sleeves_lib._load_mgm_bid_windows() if e != pd.Timestamp.max]
    assert wins and all(f"{s.date()} to {e.date()}" in step2.MGM_BID_NOTE for s, e in wins)


def test_checkpoint_mgm_section_prints_each_primary_right_above_its_ex_row(tmp_path):
    def mk(name, ex):
        return {"config": name, "sleeve": "A", "primary": not ex, "exclude_mgm_bid": ex,
                "n_trades_built": 5, "n_trades": 5}
    rows = [mk("A", False), mk("B_live", False), mk("A_ex_mgm_bid", True), mk("B_live_ex_mgm_bid", True)]
    text = step2.write_checkpoint(rows, tmp_path / "ck.md").read_text(encoding="utf-8")
    sec = text.split("## With vs without the MGM")[1].split("## Reading notes")[0]
    order = [l.split("|")[1].strip() for l in sec.splitlines() if l.startswith("| ") and "config" not in l]
    assert order == ["A", "A_ex_mgm_bid", "B_live", "B_live_ex_mgm_bid"]


# =================================================================================================
# FIX ROUND -- dry run / CLI
# =================================================================================================
def test_dry_run_lists_the_new_variants_and_a_summary_line(capsys):
    step2.run_configs(dry_run=True)
    printed = capsys.readouterr().out
    for name in ("A_skip_covid_base", "B_live_skip_covid_window_trades", "C20_skip_covid_base", "B_live_spy_beta",
                 "C20_spy_beta"):
        assert name in printed
    tagged = [l for l in printed.splitlines() if l.startswith("[")]
    assert len(tagged) == len(step2.CONFIGS)                       # one tagged line per config, nothing else tagged
    assert f"{len(step2.CONFIGS)} configs: 3 primary, {len(step2.CONFIGS) - 3} variants." in printed


def test_main_prints_the_flag_column_when_present(monkeypatch, capsys):
    monkeypatch.setattr(step2, "run_configs", lambda **kw: pd.DataFrame(
        [{"config": "B_cons", "sleeve": "B", "primary": False, "n_trades_built": 1, "n_trades": 1,
          "sharpe": float("nan"), "ann_return": 0.0, "max_drawdown": 0.0, "flag": "NON-RESULT (n=1)"}]))
    monkeypatch.setattr("sys.argv", ["step2_sleeves.py"])
    step2.main()
    assert "NON-RESULT (n=1)" in capsys.readouterr().out
