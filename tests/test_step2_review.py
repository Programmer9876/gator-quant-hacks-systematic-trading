"""
test_step2_review.py -- independent skeptical review (rounds 1 and 2) of src/step2_sleeves.py.
(Round 2, section 8 at the bottom: the 22-config list, D21/D32 COVID variants, SPY-beta variants,
new sleeves_gross.csv columns and checkpoint flags.)

What this checks (beyond the builder's own tests/test_step2_sleeves.py):
  1. The 3 PRIMARY configs match HANDOFF Step 2 exactly (sleeve builder + params, MGM+WYNN basket,
     RRR+BYD dollar-neutral hedge, GROSS costs, $1M base notional, sample="dev").
  2. Every variant is primary=False and differs from its primary in ONLY the intended dimension.
  3. Dev-only guard: holdout rows in model_data never become signals, and every result row the
     engine returns has an entry date <= DEV_END.
  4. runs.csv rows written by the REAL runlog.log_run (redirected to tmp_path) are correct.
  5. Every output file exists and its numbers agree with a recomputation from the saved CSVs.
  6. The REAL engine.run_trades runs end-to-end on SYNTHETIC prices (PriceStore with injected
     daily bars, minute={}), so the script's wiring is checked against the real interface.

Nothing here reads real prices or writes to results/ -- all output goes under tmp_path.
Only data/model_data.csv is read (signal inputs only, no prices, no returns) in one test.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import pytest

import src.step2_sleeves as step2
from src.config import DEV_END, TZ
from src.lib import runlog
from src.lib.costs import CostModel
from src.lib.metrics import summarize
from src.lib.sleeves import DEFAULT_PARAMS, build_sleeve_A, build_sleeve_B, build_sleeve_C

DEV_END_TS = pd.Timestamp(DEV_END)
NYSE = mcal.get_calendar("NYSE")
SESSIONS = pd.DatetimeIndex(NYSE.schedule(start_date="2014-01-01", end_date="2025-12-31").index).normalize()
SYMS = ["MGM", "WYNN", "RRR", "BYD", "SPY"]


def _roll(d):
    """Roll a date forward to the first NYSE session on/after it."""
    return SESSIONS[SESSIONS.searchsorted(pd.Timestamp(d).normalize(), side="left")]


# =================================================================================================
# Synthetic model_data: 2015-01 .. 2025-06 (includes HOLDOUT months on purpose), real NYSE dates,
# covid_flag on 2020-03..2022-06 like the real file. Holdout months carry absurd values so any
# leak into a dev z-score/trade would be obvious.
# =================================================================================================
@pytest.fixture(scope="module")
def md_full():
    rng = np.random.default_rng(11)
    rows = []
    for p in pd.period_range("2015-01", "2025-06", freq="M"):
        t1 = p + 1
        ngcb = _roll(pd.Timestamp(year=t1.year, month=t1.month, day=26))
        holdout = str(p) > "2024-12"
        rows.append({
            "month": str(p),
            "excess_natl": 1e6 if holdout else float(rng.normal(0, 1)),
            "longrange_excess_natl": 1e6 if holdout else float(rng.normal(0, 1)),
            "lr_share_chg": 1e6 if holdout else float(rng.normal(0, 0.5)),
            "hold_luck": 1e6 if holdout else float(rng.normal(0, 3)),
            "covid_flag": int("2020-03" <= str(p) <= "2022-06"),
            "opsnet_public": _roll(pd.Timestamp(year=t1.year, month=t1.month, day=20)),
            "ngcb_public": ngcb,
            "tfmsc_live_public": _roll(pd.Timestamp(year=t1.year, month=t1.month, day=1)),
            # early enough in t+1 that conservative-B trades are not all skipped in this fixture
            "tfmsc_conservative_public": _roll(ngcb - pd.Timedelta(days=6)),
        })
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def synth_daily():
    """Long-format daily bars (ENGINE_SPEC PriceStore schema) for the 5 symbols, GBM, no splits
    (so adj_close == close)."""
    rng = np.random.default_rng(3)
    frames = []
    for i, sym in enumerate(SYMS):
        rets = rng.normal(0.0002, 0.015, len(SESSIONS))
        close = 50.0 * (1 + i) * np.cumprod(1 + rets)
        open_ = close / (1 + rng.normal(0, 0.003, len(SESSIONS)))
        frames.append(pd.DataFrame({
            "date": SESSIONS, "ticker": sym, "open": open_, "high": np.maximum(open_, close) * 1.002,
            "low": np.minimum(open_, close) * 0.998, "close": close, "adj_close": close,
            "volume": 5e6, "dollar_volume": 5e6 * close,
        }))
    return pd.concat(frames, ignore_index=True)


# =================================================================================================
# A spec-faithful-lite fake engine: real entry-session logic (17:00 -> next session; 09:30 ->
# same session), real exit rules, the DEV guard on entry date, and the BacktestResult shape.
# =================================================================================================
TRADE_COLUMNS = ["sleeve", "signal_month", "info_ts", "entry_ts", "d0", "d1", "weight",
                 "gross_ret", "cost_ret", "net_ret", "basket_ret", "hedge_ret", "hedge_ratio",
                 "fill_source", "skipped_reason"]
DAILY_COLUMNS = ["gross_pnl", "cost_pnl", "net_pnl", "gross_ret", "net_ret", "exposure"]


@dataclass
class _Result:
    trades: pd.DataFrame
    daily: pd.DataFrame


def make_fake_engine(calls):
    def fake(trades, legs, prices, costs, base_notional=1_000_000.0, sample="dev"):
        calls.append(dict(trades=list(trades), legs=legs, prices=prices, costs=costs,
                          base_notional=base_notional, sample=sample))
        rows, daily = [], {}
        for t in trades:
            ts = pd.Timestamp(t.info_ts).tz_convert(TZ)
            day = ts.tz_localize(None).normalize()
            minutes = ts.hour * 60 + ts.minute
            d0 = day if (day in SESSIONS and minutes <= 9 * 60 + 30) else SESSIONS[SESSIONS.searchsorted(day, "right")]
            if sample == "dev" and d0 > DEV_END_TS:
                continue                      # holdout trade: no row at all (ENGINE_SPEC)
            kind, val = t.exit_rule
            d1 = _roll(val) if kind in ("close_on", "open_on") else SESSIONS[SESSIONS.get_loc(d0) + int(val)]
            row = dict(sleeve=t.sleeve, signal_month=t.signal_month, info_ts=t.info_ts, entry_ts=ts,
                       d0=d0, d1=d1, weight=t.weight, fill_source="1m", skipped_reason="")
            if d1 <= d0:
                row.update(skipped_reason="exit_before_entry")
                rows.append(row)
                continue
            # deterministic pseudo-return from the signal month so different configs differ
            g = 0.002 * np.sign(t.weight) * ((int(t.signal_month[-2:]) % 7) - 3) * abs(t.weight)
            row.update(gross_ret=g, cost_ret=0.0, net_ret=g, basket_ret=g, hedge_ret=0.0, hedge_ratio=1.0)
            rows.append(row)
            daily[d1] = daily.get(d1, 0.0) + g * abs(t.weight) * base_notional
        tdf = pd.DataFrame(rows, columns=TRADE_COLUMNS)
        ok = tdf[tdf["skipped_reason"] == ""]
        if ok.empty:
            return _Result(tdf, pd.DataFrame(columns=DAILY_COLUMNS))
        idx = SESSIONS[(SESSIONS >= ok["d0"].min()) & (SESSIONS <= ok["d1"].max())]
        ddf = pd.DataFrame(0.0, index=idx, columns=DAILY_COLUMNS)
        for d, pnl in daily.items():
            ddf.loc[d, "gross_pnl"] = pnl
        ddf["net_pnl"] = ddf["gross_pnl"]
        ddf["gross_ret"] = ddf["gross_pnl"] / base_notional
        ddf["net_ret"] = ddf["gross_ret"]
        ddf["exposure"] = 1.0
        return _Result(tdf, ddf)
    return fake


PRICES_SENTINEL = object()


@pytest.fixture(scope="module")
def fake_run(md_full, tmp_path_factory):
    """Run ALL configs once through the fake engine with the REAL runlog.log_run redirected to a
    temp runs.csv and the DEFAULT cost model (cost_model=None -> must be CostModel.zero())."""
    out = tmp_path_factory.mktemp("step2_review")
    runs_csv = out / "runs.csv"
    mp = pytest.MonkeyPatch()
    mp.setattr(runlog, "RUNS_CSV", runs_csv)
    calls = []
    try:
        table = step2.run_configs(md=md_full, run_trades_fn=make_fake_engine(calls),
                                  price_store=PRICES_SENTINEL, cost_model=None,
                                  log_run_fn=runlog.log_run, tables_dir=out / "tables",
                                  plots_dir=out / "plots", checkpoint_path=out / "checkpoint_step2.md")
    finally:
        mp.undo()
    return dict(out=out, table=table, calls=calls, runs=pd.read_csv(runs_csv))


def _cfg(name):
    return next(c for c in step2.CONFIGS if c["name"] == name)


# =================================================================================================
# 1. PRIMARY spec exactness
# =================================================================================================
def test_exactly_three_primaries_named_A_Blive_C20():
    prim = [c["name"] for c in step2.CONFIGS if c["primary"]]
    assert prim == ["A", "B_live", "C20"]
    assert all(c["primary"] is False for c in step2.CONFIGS if c["name"] not in prim)


def test_sleeves_module_defaults_are_the_handoff_rules():
    # expanding z, past-only, min 12, size capped at +/-2, C threshold +/-1, base timing (D3/D4)
    assert {k: DEFAULT_PARAMS[k] for k in ("min_periods", "past_only", "z_cap", "threshold_k", "timing")} == \
        {"min_periods": 12, "past_only": True, "z_cap": 2.0, "threshold_k": 1.0, "timing": "base"}
    # audit fixes: D48 policy mask is the primary regime, D47 public-date control, no in-person scaling
    assert DEFAULT_PARAMS["regime"] == "policy" and DEFAULT_PARAMS["control_timing"] == "public_date"
    assert DEFAULT_PARAMS["inperson_scaled"] is False


@pytest.mark.parametrize("name,builder,kwargs", [
    ("A", build_sleeve_A, {}),
    ("B_live", build_sleeve_B, {"version": "live", "signal": "longrange_excess_natl"}),
    ("C20", build_sleeve_C, {"hold_days": 20}),
])
def test_primary_builder_and_kwargs(name, builder, kwargs):
    c = _cfg(name)
    assert c["build"] is builder
    assert c["build_kwargs"] == kwargs           # no params override -> HANDOFF defaults
    assert c["hedge"] == ["RRR", "BYD"] and c["hedge_mode"] == "dollar"
    assert c["exclude_mgm_bid"] is False
    legs = step2.build_legs(c)
    assert legs.long_basket == ["MGM", "WYNN"] and legs.hedge == ["RRR", "BYD"]
    assert legs.hedge_mode == "dollar"


def test_primary_trades_follow_handoff_rules(md_full):
    A = step2.build_trades(_cfg("A"), md_full)
    B = step2.build_trades(_cfg("B_live"), md_full)
    C = step2.build_trades(_cfg("C20"), md_full)
    md = md_full.set_index("month")
    for t in A:   # A: OPSNET public 17:00 ET, exit close of session after NGCB, |w| <= 2
        r = md.loc[t.signal_month]
        assert t.info_ts == pd.Timestamp(f"{r.opsnet_public.date()} 17:00", tz=TZ)
        assert t.exit_rule == ("close_on", SESSIONS[SESSIONS.searchsorted(r.ngcb_public, "right")])
        assert abs(t.weight) <= 2.0 and t.weight != 0
        assert np.sign(t.weight) == np.sign(t.meta["z"])
    for t in B:   # B live: first session of t+1 at 09:30 ET (the ADS-B assumption)
        r = md.loc[t.signal_month]
        assert t.info_ts == pd.Timestamp(f"{r.tfmsc_live_public.date()} 09:30", tz=TZ)
        # this synthetic table has no YoY legs -> the builder falls back (loudly) to the column; the real-data D47
        # re-timing is checked in tests/test_engine_d47_d48.py
        assert t.meta["raw_signal"] == r.longrange_excess_natl
        assert t.meta["control_timing"] == "as_implemented_columns_missing"
    for t in C:   # C: contrarian +/-1 at |z|>1, 20-session hold
        assert t.exit_rule == ("hold_days", 20)
        assert (t.weight == 1.0 and t.meta["z"] < -1) or (t.weight == -1.0 and t.meta["z"] > 1)
    assert len(A) > 20 and len(B) > 20 and len(C) > 3


# =================================================================================================
# 2. Variants: primary=False and ONE intended difference from their primary
# =================================================================================================
EXPECTED_DIFF = {
    "B_cons": ("B_live", {"build_kwargs"}),
    "B_lrshare": ("B_live", {"build_kwargs"}),
    "C5": ("C20", {"build_kwargs"}),
    "A_timing_opt": ("A", {"build_kwargs"}),
    "A_timing_cons": ("A", {"build_kwargs"}),
    "A_past_only_false": ("A", {"build_kwargs"}),
    "A_minp24": ("A", {"build_kwargs"}),
    "A_spy_beta": ("A", {"hedge", "hedge_mode"}),
    "A_ex_mgm_bid": ("A", {"exclude_mgm_bid"}),
    "B_live_ex_mgm_bid": ("B_live", {"exclude_mgm_bid"}),
    "C20_ex_mgm_bid": ("C20", {"exclude_mgm_bid"}),
}


def test_every_analysis_plan_variant_present():
    assert set(EXPECTED_DIFF) <= {c["name"] for c in step2.CONFIGS if not c["primary"]}  # D21/D32 variants may be added


@pytest.mark.parametrize("variant", sorted(EXPECTED_DIFF))
def test_variant_differs_from_primary_only_where_intended(variant):
    base_name, keys = EXPECTED_DIFF[variant]
    v, b = _cfg(variant), _cfg(base_name)
    ignore = {"name", "primary", "notes"}
    diff = {k for k in set(v) | set(b) if k not in ignore and v.get(k) != b.get(k)}
    assert diff == keys, f"{variant} differs from {base_name} in {diff}"
    assert v["primary"] is False and v["sleeve"] == b["sleeve"]


def test_variant_kwargs_values():
    assert _cfg("B_cons")["build_kwargs"] == {"version": "conservative", "signal": "longrange_excess_natl"}
    assert _cfg("B_lrshare")["build_kwargs"] == {"version": "live", "signal": "lr_share_chg"}
    assert _cfg("C5")["build_kwargs"] == {"hold_days": 5}
    assert _cfg("A_timing_opt")["build_kwargs"] == {"params": {"timing": "optimistic"}}
    assert _cfg("A_timing_cons")["build_kwargs"] == {"params": {"timing": "conservative"}}
    assert _cfg("A_past_only_false")["build_kwargs"] == {"params": {"past_only": False}}
    assert _cfg("A_minp24")["build_kwargs"] == {"params": {"min_periods": 24}}
    legs = step2.build_legs(_cfg("A_spy_beta"))
    assert legs.hedge == ["SPY"] and legs.hedge_mode == "beta" and legs.long_basket == ["MGM", "WYNN"]


def test_variants_actually_change_the_trades(md_full):
    A = step2.build_trades(_cfg("A"), md_full)
    opt = step2.build_trades(_cfg("A_timing_opt"), md_full)
    cons = step2.build_trades(_cfg("A_timing_cons"), md_full)
    assert [t.info_ts for t in opt] != [t.info_ts for t in A]
    assert all(o.info_ts < a.info_ts < c.info_ts for o, a, c in zip(opt, A, cons))
    assert len(step2.build_trades(_cfg("A_minp24"), md_full)) < len(A)
    assert [t.weight for t in step2.build_trades(_cfg("A_past_only_false"), md_full)] != [t.weight for t in A]


# =================================================================================================
# 3. Dev-only guard
# =================================================================================================
def test_holdout_months_never_become_signals(md_full):
    for c in step2.CONFIGS:
        trades = step2.build_trades(c, md_full)
        assert all(t.signal_month <= "2024-12" for t in trades), c["name"]
        assert all(abs(t.meta["z"]) < 50 for t in trades), c["name"]   # 1e6 poison never reached
        # dev z-scores identical with or without the holdout rows
        dev_only = step2.build_trades(c, md_full[md_full["month"] <= "2024-12"])
        assert [(t.signal_month, t.weight) for t in trades] == [(t.signal_month, t.weight) for t in dev_only]


def test_engine_always_called_dev_gross_1m(fake_run):
    calls = fake_run["calls"]
    assert len(calls) == len(step2.CONFIGS)
    for call in calls:
        assert call["sample"] == "dev"
        assert call["base_notional"] == 1_000_000.0
        assert call["prices"] is PRICES_SENTINEL
        assert isinstance(call["costs"], CostModel)
        z = CostModel.zero()
        assert (call["costs"].fee_bps, call["costs"].default_half_spread_bps, call["costs"].impact_k,
                call["costs"].borrow_annual) == (z.fee_bps, z.default_half_spread_bps, z.impact_k, z.borrow_annual) \
            == (0.0, 0.0, 0.0, 0.0)


def test_saved_trades_are_dev_entries_only(fake_run):
    tables = fake_run["out"] / "tables"
    for c in step2.CONFIGS:
        t = pd.read_csv(tables / f"trades_{c['name']}.csv", parse_dates=["d0"])
        assert (t["d0"] <= DEV_END_TS).all(), c["name"]


# =================================================================================================
# 4. runs.csv rows (REAL log_run, tmp file)
# =================================================================================================
def test_runs_csv_one_row_per_config(fake_run):
    runs = fake_run["runs"]
    assert list(runs.columns) == runlog.COLUMNS
    assert len(runs) == len(step2.CONFIGS)
    assert (runs["step"] == "step2").all() and (runs["sample"] == "dev").all()
    assert runs["variant"].tolist() == [c["name"] for c in step2.CONFIGS]
    prim = dict(zip(runs["variant"], runs["primary"].astype(str)))
    assert {k for k, v in prim.items() if v == "True"} == {"A", "B_live", "C20"}
    assert runs["run_id"].is_unique
    assert set(runs["run_id"]) == set(fake_run["table"]["run_id"])


def test_runs_csv_params_and_metrics(fake_run):
    runs = fake_run["runs"].set_index("variant")
    tables = fake_run["out"] / "tables"
    for c in step2.CONFIGS:
        r = runs.loc[c["name"]]
        p = json.loads(r["params_json"])
        assert p["hedge"] == c["hedge"] and p["hedge_mode"] == c["hedge_mode"]
        assert p["cost_model"] == "zero_gross" and p["base_notional"] == 1_000_000.0
        assert p["exclude_mgm_bid"] == c["exclude_mgm_bid"]
        assert r["sleeve"] == c["sleeve"]
        t = pd.read_csv(tables / f"trades_{c['name']}.csv", keep_default_na=False, na_values=[])
        ok = t[t["skipped_reason"] == ""]
        assert int(r["n_trades"]) == len(ok)
        if len(ok):
            assert r["mean_trade_gross"] == pytest.approx(r["mean_trade_net"])
            assert r["mean_trade_gross"] == pytest.approx(ok["gross_ret"].astype(float).mean())


# =================================================================================================
# 5. Output files + recomputation from saved CSVs
# =================================================================================================
def test_all_output_files_exist(fake_run):
    out = fake_run["out"]
    for c in step2.CONFIGS:
        assert (out / "tables" / f"trades_{c['name']}.csv").exists()
        assert (out / "tables" / f"daily_{c['name']}.csv").exists()
        if len(pd.read_csv(out / "tables" / f"daily_{c['name']}.csv")):
            assert (out / "plots" / f"step2_{c['name']}.png").stat().st_size > 1000
    g = pd.read_csv(out / "tables" / "sleeves_gross.csv")
    assert g["config"].tolist() == [c["name"] for c in step2.CONFIGS]
    assert g.loc[g["primary"], "config"].tolist() == ["A", "B_live", "C20"]


def test_sleeves_gross_sharpe_recomputes_from_daily_csv(fake_run):
    out = fake_run["out"] / "tables"
    g = pd.read_csv(out / "sleeves_gross.csv").set_index("config")
    for c in step2.CONFIGS:
        d = pd.read_csv(out / f"daily_{c['name']}.csv", index_col="date", parse_dates=True)
        if d.empty:
            continue
        s = summarize(d["gross_ret"])
        assert g.loc[c["name"], "sharpe"] == pytest.approx(s["sharpe"], nan_ok=True)
        assert g.loc[c["name"], "max_drawdown"] == pytest.approx(s["max_drawdown"], nan_ok=True)


def test_ex_mgm_bid_equals_primary_in_dev(fake_run):
    g = fake_run["table"].set_index("config")
    for base in ("A", "B_live", "C20"):
        assert g.loc[f"{base}_ex_mgm_bid", "n_trades"] == g.loc[base, "n_trades"]
        assert g.loc[f"{base}_ex_mgm_bid", "sharpe"] == pytest.approx(g.loc[base, "sharpe"], nan_ok=True)


def test_checkpoint_highlights_primary_and_has_mgm_section(fake_run):
    text = (fake_run["out"] / "checkpoint_step2.md").read_text(encoding="utf-8")
    prim = text.split("## PRIMARY spec")[1].split("## Variants")[0]
    for name in ("A", "B_live", "C20"):
        assert f"| {name} |" in prim
    assert "| B_cons |" not in prim and "| A_spy_beta |" not in prim
    mgm = text.split("## With vs without the MGM")[1]
    for name in ("A_ex_mgm_bid", "B_live_ex_mgm_bid", "C20_ex_mgm_bid"):
        assert f"| {name} |" in mgm
    assert "GROSS" in text


def test_dry_run_lists_all_configs_and_writes_nothing(tmp_path, capsys):
    def boom(*a, **k):
        raise AssertionError("dry run must not run anything")
    out = step2.run_configs(dry_run=True, run_trades_fn=boom, log_run_fn=boom, tables_dir=tmp_path)
    printed = capsys.readouterr().out
    assert out.empty and not any(tmp_path.iterdir())
    assert printed.count("[PRIMARY]") == 3
    assert printed.count("[variant]") == sum(not c["primary"] for c in step2.CONFIGS)


# =================================================================================================
# 6. REAL engine.run_trades on SYNTHETIC prices (wiring against the real interface)
# =================================================================================================
def test_real_engine_on_synthetic_prices(md_full, synth_daily, tmp_path):
    from src.lib.engine import run_trades
    from src.lib.prices import PriceStore
    logged = []
    ps = PriceStore(daily=synth_daily, minute={})   # minute={} -> daily-open fills, no disk reads
    table = step2.run_configs(md=md_full, run_trades_fn=run_trades, price_store=ps, cost_model=None,
                              log_run_fn=lambda **kw: logged.append(kw) or f"r{len(logged)}",
                              tables_dir=tmp_path / "t", plots_dir=tmp_path / "p",
                              checkpoint_path=tmp_path / "ck.md")
    assert len(table) == len(step2.CONFIGS) == len(logged)
    assert all(kw["sample"] == "dev" and kw["step"] == "step2" for kw in logged)
    for c in step2.CONFIGS:
        t = pd.read_csv(tmp_path / "t" / f"trades_{c['name']}.csv", parse_dates=["d0"],
                        keep_default_na=False, na_values=[""])
        ok = t[t["skipped_reason"].fillna("") == ""]
        assert (t["d0"].dropna() <= DEV_END_TS).all(), c["name"]
        # GROSS: zero costs -> net == gross per trade and per day
        assert np.allclose(ok["gross_ret"], ok["net_ret"]), c["name"]
        assert (ok["cost_ret"].abs() < 1e-15).all(), c["name"]
        d = pd.read_csv(tmp_path / "t" / f"daily_{c['name']}.csv", index_col="date", parse_dates=True)
        if len(d):
            assert np.allclose(d["gross_ret"], d["net_ret"])
            # dollar P&L / $1M base notional
            assert np.allclose(d["gross_ret"] * 1e6, d["gross_pnl"])
    g = table.set_index("config")
    assert g.loc["A", "n_trades"] > 20 and g.loc["C20", "n_trades"] > 3
    # SPY beta variant really used a beta hedge ratio (not the dollar-neutral 1.0)
    spy = pd.read_csv(tmp_path / "t" / "trades_A_spy_beta.csv")
    rrr = pd.read_csv(tmp_path / "t" / "trades_A.csv")
    assert (rrr["hedge_ratio"].dropna() == 1.0).all()
    assert not (spy["hedge_ratio"].dropna() == 1.0).all()


# =================================================================================================
# 7. Round-1 extra skeptical probes (added by the round-1 tester, 07:45)
#    - whole-window dev guard (D20) and exact exit-session rules through the REAL engine
#    - MGM-bid filter actually removes overlapping trades when a window IS in the sample
#    - real data/model_data.csv (signal inputs only -- NO prices, NO P&L): trade counts, dev-only
#    - owner-mandated variants D21 (skip_covid_base) and D32 (skip_covid_window_trades)
#    - CLI --dry-run as a real subprocess leaves results/ untouched
# =================================================================================================
import subprocess
import sys
from pathlib import Path

import src.lib.sleeves as sleeves_mod
from src.config import RUNS_CSV

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def real_engine_primaries(md_full, synth_daily, tmp_path_factory):
    """Primary configs only, through the REAL engine on SYNTHETIC prices (no disk reads)."""
    from src.lib.engine import run_trades
    from src.lib.prices import PriceStore
    out = tmp_path_factory.mktemp("step2_real_prim")
    prim = [c for c in step2.CONFIGS if c["primary"]]
    table = step2.run_configs(prim, md=md_full, run_trades_fn=run_trades,
                              price_store=PriceStore(daily=synth_daily, minute={}), cost_model=None,
                              log_run_fn=lambda **kw: "x", tables_dir=out / "t", plots_dir=out / "p",
                              checkpoint_path=out / "ck.md")
    return out, table


def _read_trades(path):
    t = pd.read_csv(path, keep_default_na=False, na_values=[""])
    for col in ("d0", "d1"):
        t[col] = pd.to_datetime(t[col])
    t["skipped_reason"] = t["skipped_reason"].fillna("")
    return t


def test_real_engine_whole_window_is_dev(real_engine_primaries):
    """D20: dev = entry fill AND exit close <= 2024-12-31 (not just the entry)."""
    out, _ = real_engine_primaries
    for name in ("A", "B_live", "C20"):
        t = _read_trades(out / "t" / f"trades_{name}.csv")
        ok = t[t["skipped_reason"] == ""]
        assert len(ok) > 0, name
        assert (ok["d1"] <= DEV_END_TS).all(), name
        assert (ok["d0"] < ok["d1"]).all(), name
        d = pd.read_csv(out / "t" / f"daily_{name}.csv", index_col="date", parse_dates=True)
        assert d.index.max() <= DEV_END_TS, name


def test_real_engine_exit_rules_match_handoff(real_engine_primaries, md_full):
    """A/B exit = close of the session AFTER the NGCB release for the same month; C20 = d0 + 20 sessions."""
    out, _ = real_engine_primaries
    md = md_full.set_index("month")
    for name in ("A", "B_live"):
        t = _read_trades(out / "t" / f"trades_{name}.csv")
        for _, r in t[t["skipped_reason"] == ""].iterrows():
            ngcb = pd.Timestamp(md.loc[r["signal_month"], "ngcb_public"])
            if (name, r["signal_month"]) == ("B_live", "2020-02"):
                # D48: still open when Nevada ordered the closure (2020-03-17 17:00) -> out at the next open
                assert r["d1"] == pd.Timestamp("2020-03-18")
                continue
            assert r["d1"] == SESSIONS[SESSIONS.searchsorted(ngcb, "right")], (name, r["signal_month"])
    t = _read_trades(out / "t" / "trades_C20.csv")
    for _, r in t[t["skipped_reason"] == ""].iterrows():
        assert SESSIONS.get_loc(r["d1"]) - SESSIONS.get_loc(r["d0"]) == 20, r["signal_month"]


def test_real_engine_entry_timing(real_engine_primaries, md_full):
    """A: OPSNET public @17:00 (D3) -> entry the NEXT session; B live: day-1 of t+1 @09:30 -> SAME session."""
    out, _ = real_engine_primaries
    md = md_full.set_index("month")
    a = _read_trades(out / "t" / "trades_A.csv")
    for _, r in a[a["skipped_reason"] == ""].iterrows():
        pub = pd.Timestamp(md.loc[r["signal_month"], "opsnet_public"])
        assert r["d0"] == SESSIONS[SESSIONS.searchsorted(pub, "right")]
    b = _read_trades(out / "t" / "trades_B_live.csv")
    for _, r in b[b["skipped_reason"] == ""].iterrows():
        assert r["d0"] == pd.Timestamp(md.loc[r["signal_month"], "tfmsc_live_public"])


def test_no_covid_flag_signal_month_traded(real_engine_primaries, md_full):
    """D48: no signal month with a RESTRICTED day is traded (the primary mask; the old covid_flag set is a superset
    only from 2021-12 on, those months are traded now)."""
    out, _ = real_engine_primaries
    reg = pd.read_csv(sleeves_mod.REGIME_DAILY_CSV, parse_dates=["date"])
    covid = set(reg.loc[reg["restricted"] == 1, "date"].dt.strftime("%Y-%m"))
    for name in ("A", "B_live", "C20"):
        t = _read_trades(out / "t" / f"trades_{name}.csv")
        assert not (set(t["signal_month"]) & covid), name


def test_gross_table_n_trades_matches_csv_and_checkpoint(real_engine_primaries):
    out, table = real_engine_primaries
    text = (out / "ck.md").read_text(encoding="utf-8")
    for _, row in table.iterrows():
        t = _read_trades(out / "t" / f"trades_{row['config']}.csv")
        assert row["n_trades"] == (t["skipped_reason"] == "").sum()
        assert row["n_trades_built"] >= row["n_trades"]
        assert f"| {row['config']} | {row['sleeve']} | {row['n_trades_built']} | {row['n_trades']} |" in text


def test_skipped_engine_rows_do_not_count_as_trades():
    """A straddles_holdout / zero_weight row (no P&L) must not enter n_trades or mean_trade."""
    tr = pd.DataFrame({"gross_ret": [0.01, np.nan, 0.03], "skipped_reason": ["", "straddles_holdout", ""]})
    daily = pd.DataFrame({"gross_ret": [0.0, 0.01, 0.0, 0.03]},
                         index=pd.bdate_range("2024-01-01", periods=4))
    stats = step2.summarize_result(_Result(tr, daily))
    assert stats["n_trades"] == 2
    assert stats["mean_trade_gross"] == pytest.approx(0.02) == stats["mean_trade_net"]


def test_mgm_bid_filter_bites_when_window_is_in_sample(md_full, monkeypatch, tmp_path):
    """Inject a DEV-period bid window: *_ex_mgm_bid must drop exactly the overlapping trades, the
    primary must keep them, and both must still be logged (primary flag correct)."""
    win = [(pd.Timestamp("2019-01-01"), pd.Timestamp("2019-12-31"))]
    monkeypatch.setattr(sleeves_mod, "_load_mgm_bid_windows", lambda path=None: win)
    for base in ("A", "B_live", "C20"):
        prim = step2.build_trades(_cfg(base), md_full)
        ex = step2.build_trades(_cfg(f"{base}_ex_mgm_bid"), md_full)
        hit = [t for t in prim if t.meta["flags"]["mgm_bid_overlap"]]
        assert len(hit) > 0, base
        assert len(ex) == len(prim) - len(hit), base
        assert not any(t.meta["flags"]["mgm_bid_overlap"] for t in ex), base
        assert all(not ("2019-01" <= t.signal_month <= "2019-11") for t in ex), base
    logged = []
    cfgs = [_cfg("A"), _cfg("A_ex_mgm_bid")]
    tbl = step2.run_configs(cfgs, md=md_full, run_trades_fn=make_fake_engine([]), price_store=PRICES_SENTINEL,
                            log_run_fn=lambda **kw: logged.append(kw) or str(len(logged)),
                            tables_dir=tmp_path / "t", plots_dir=tmp_path / "p", checkpoint_path=tmp_path / "ck.md")
    g = tbl.set_index("config")
    assert g.loc["A_ex_mgm_bid", "n_trades_built"] < g.loc["A", "n_trades_built"]
    assert [kw["primary"] for kw in logged] == [True, False]


def test_mgm_bid_note_matches_corporate_events():
    """The checkpoint's hard-coded bid-window text must agree with data/corporate_events.csv."""
    wins = sleeves_mod._load_mgm_bid_windows()
    assert len(wins) == 1
    s, e = wins[0]
    assert f"{s.date()} to {e.date()}" in step2.MGM_BID_NOTE
    assert s > DEV_END_TS     # -> ex_mgm_bid rows are expected to equal primaries in dev


# ---- real data/model_data.csv: SIGNAL INPUTS ONLY (no prices / no P&L / no engine) ----------
@pytest.fixture(scope="module")
def real_trades():
    md = step2.load_model_data()
    assert md["month"].max() <= "2024-12"
    return md, {c["name"]: step2.build_trades(c, md) for c in step2.CONFIGS}


def test_real_model_data_trade_counts_and_dev_only(real_trades):
    md, tr = real_trades
    # ANALYSIS_PLAN C5 pre-registered counts (old D4 mask): A~66, B_live~66, C20~31 -> still the d4_old variants (A 66,
    # B_live 65 after D47, C20 31).  The D48 policy-mask PRIMARY trades 72 / 72 / 33 (it re-admits 2021-12..2022-06).
    assert len(tr["A"]) == 72 and len(tr["B_live"]) == 72 and len(tr["C20"]) == 33
    assert (len(tr["A_regime_d4_old"]), len(tr["B_live_regime_d4_old"]), len(tr["C20_regime_d4_old"])) == (66, 65, 31)
    reg = pd.read_csv(sleeves_mod.REGIME_DAILY_CSV, parse_dates=["date"])
    covid = set(reg.loc[reg["restricted"] == 1, "date"].dt.strftime("%Y-%m"))
    old_masks = ("_regime_casino_reopen", "_regime_r3", "_regime_covid_flat_to_2021", "_regime_d4_old",
                 "_skip_covid_base", "_skip_covid_window_trades")
    for name, trades in tr.items():
        assert all(t.signal_month <= "2024-12" for t in trades), name
        assert all(pd.Timestamp(t.meta["exit_session"]) <= DEV_END_TS for t in trades), name
        assert all(t.weight != 0 for t in trades), name
        if not name.endswith(old_masks):          # every config on the primary (policy) mask
            assert not ({t.signal_month for t in trades} & covid), name
    for base in ("A", "B_live", "C20"):   # bid window is 2026 -> identical in dev
        assert [(t.signal_month, t.weight) for t in tr[f"{base}_ex_mgm_bid"]] == \
               [(t.signal_month, t.weight) for t in tr[base]]


def test_real_B_conservative_is_a_non_result(real_trades):
    """Documents a spec-level fact: TFMSC +31 days lands after the NGCB-based exit, so B(ii)
    almost never trades. The Step 2 checkpoint must not present its metrics as a real result."""
    _, tr = real_trades
    assert len(tr["B_cons"]) <= 2


# ---- owner-mandated variants (docs/DECISIONS.md D21 03:55 and D32 07:15) ----------------------
@pytest.mark.parametrize("tag", ["covid_base", "covid_window"])
@pytest.mark.parametrize("base", ["A", "B_live", "C20"])
def test_owner_mandated_covid_variants_present(base, tag):
    """D21: variant skip_covid_base for EVERY sleeve (Steps 2-4); D32: skip_covid_window_trades for
    EVERY sleeve (Steps 2-4). Both must exist as primary=False configs of each primary sleeve."""
    sleeve = _cfg(base)["sleeve"]
    hits = [c for c in step2.CONFIGS if not c["primary"] and c["sleeve"] == sleeve and tag in c["name"]]
    assert hits, f"no {tag} variant for sleeve {base} (D21/D32)"


def test_covid_variants_would_change_results(real_trades):
    """Shows the missing variants are not no-ops on the real dev sample."""
    md, tr = real_trades
    base_flag = set(md.loc[md["covid_base_flag"] == 1, "month"])
    w0, w1 = pd.Timestamp("2020-03-01"), pd.Timestamp("2022-06-30")
    for base in ("A", "B_live", "C20"):
        n_base = sum(t.signal_month in base_flag for t in tr[base])
        n_win = sum(pd.Timestamp(t.meta["entry_session"]) <= w1 and pd.Timestamp(t.meta["exit_session"]) >= w0
                    for t in tr[base])
        assert n_base > 0, base
        assert n_win > 0, base


# ---- CLI ---------------------------------------------------------------------------------------
def test_cli_dry_run_subprocess_touches_nothing():
    runs_before = RUNS_CSV.stat().st_mtime_ns if RUNS_CSV.exists() else None
    ck = step2.CHECKPOINT_PATH
    ck_before = ck.stat().st_mtime_ns if ck.exists() else None
    p = subprocess.run([sys.executable, "-m", "src.step2_sleeves", "--dry-run"], cwd=ROOT,
                       capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr
    lines = [l for l in p.stdout.splitlines() if l.startswith("[")]
    assert len(lines) == len(step2.CONFIGS)
    assert sum("[PRIMARY]" in l for l in lines) == 3
    assert (RUNS_CSV.stat().st_mtime_ns if RUNS_CSV.exists() else None) == runs_before
    assert (ck.stat().st_mtime_ns if ck.exists() else None) == ck_before


# =================================================================================================
# 8. ROUND-2 skeptical probes (round-2 tester). Focus: the 22-config CONFIGS list, the new D21 /
#    D32 COVID variants and SPY-beta variants, the new sleeves_gross.csv columns and checkpoint
#    flags. Still fake/synthetic only -- nothing reads real prices or writes to results/.
# =================================================================================================
from src.lib.engine import Trade

PRIMARIES = ("A", "B_live", "C20")
W0, W1 = pd.Timestamp("2020-03-01"), pd.Timestamp("2022-06-30")     # D32 window, inclusive

# every variant -> (its primary, the ONLY config keys allowed to differ from it)
R2_EXPECTED_DIFF = dict(EXPECTED_DIFF)
for _b in PRIMARIES:
    R2_EXPECTED_DIFF[f"{_b}_skip_covid_base"] = (_b, {"skip_covid_base", "regime"})
    R2_EXPECTED_DIFF[f"{_b}_skip_covid_window_trades"] = (_b, {"skip_covid_window_trades", "regime"})
    for _sx in ("regime_casino_reopen", "regime_r3", "regime_base_guard", "regime_covid_flat_to_2021", "regime_d4_old"):
        R2_EXPECTED_DIFF[f"{_b}_{_sx}"] = (_b, {"regime"})
    R2_EXPECTED_DIFF[f"{_b}_inperson_scaled"] = (_b, {"build_kwargs"})
R2_EXPECTED_DIFF["B_live_control_as_implemented"] = ("B_live", {"build_kwargs"})
for _b in ("B_live", "C20"):
    R2_EXPECTED_DIFF[f"{_b}_spy_beta"] = (_b, {"hedge", "hedge_mode"})


def test_r2_config_list_is_exactly_3_primaries_plus_38_known_variants():
    names = [c["name"] for c in step2.CONFIGS]
    assert len(names) == len(set(names)) == 41
    assert set(names) == set(PRIMARIES) | set(R2_EXPECTED_DIFF)
    assert len({frozenset(c) for c in step2.CONFIGS}) == 1, "every config must carry the same keys"
    for c in step2.CONFIGS:
        assert isinstance(c["primary"], bool)
        assert c["primary"] == (c["name"] in PRIMARIES)


@pytest.mark.parametrize("name", PRIMARIES)
def test_r2_primaries_have_no_filters_switched_on(name):
    c = _cfg(name)
    assert c["exclude_mgm_bid"] is False
    assert c["skip_covid_base"] is False
    assert c["skip_covid_window_trades"] is False
    assert c["hedge"] == ["RRR", "BYD"] and c["hedge_mode"] == "dollar"


@pytest.mark.parametrize("variant", sorted(set(R2_EXPECTED_DIFF) - set(EXPECTED_DIFF)))
def test_r2_new_variants_differ_only_where_intended(variant):
    base_name, keys = R2_EXPECTED_DIFF[variant]
    v, b = _cfg(variant), _cfg(base_name)
    diff = {k for k in set(v) | set(b) if k not in {"name", "primary", "notes"} and v.get(k) != b.get(k)}
    assert diff == keys, f"{variant} differs from {base_name} in {diff}"
    assert v["primary"] is False and v["build"] is b["build"]
    for k in keys & {"skip_covid_base", "skip_covid_window_trades"}:
        assert v[k] is True
    if "regime" in keys:                        # a variant mask REPLACES the primary one (never layered)
        assert v["regime"] != b["regime"] == "policy" and v["regime"] in sleeves_mod.REGIMES
    if "hedge" in keys:
        legs = step2.build_legs(v)
        assert legs.hedge == ["SPY"] and legs.hedge_mode == "beta" and legs.long_basket == ["MGM", "WYNN"]


def test_r2_building_every_config_leaves_primary_kwargs_and_input_untouched(md_full):
    """_variant() makes SHALLOW copies (build_kwargs dicts are shared with the primary); make sure
    no build path mutates them, nor the caller's model_data table."""
    before_md = md_full.copy(deep=True)
    before_kw = {c["name"]: json.dumps(c["build_kwargs"], sort_keys=True) for c in step2.CONFIGS}
    for c in step2.CONFIGS:
        step2.build_trades(c, md_full, {})
    pd.testing.assert_frame_equal(md_full, before_md)
    assert before_kw == {c["name"]: json.dumps(c["build_kwargs"], sort_keys=True) for c in step2.CONFIGS}
    assert _cfg("A")["build_kwargs"] == {} and _cfg("C20")["build_kwargs"] == {"hold_days": 20}


# ---- D21 skip_covid_base: independent re-derivation of the z-scores ----------------------------
def _indep_z(x, excl, minp=12):
    """Plain-loop expanding z (past-only, ddof=1, excluded months never enter the history)."""
    out = []
    for i in range(len(x)):
        hist = [x[j] for j in range(i) if not excl[j] and not np.isnan(x[j])]
        out.append((x[i] - np.mean(hist)) / np.std(hist, ddof=1) if len(hist) >= minp else np.nan)
    return np.array(out)


@pytest.mark.parametrize("base,col", [("A", "excess_natl"), ("C20", "hold_luck")])
def test_r2_d21_matches_independent_zscores(md_full, base, col):
    """The OLD D21 mask (covid_flag OR covid_base_flag, hindsight) as a REPLACING variant, and the D48 primary mask
    (months with a RESTRICTED day), each against a plain-loop expanding z (B_live is covered in test_engine_d47_d48:
    its signal is no longer a model_data column)."""
    md = md_full[md_full["month"] <= "2024-12"].reset_index(drop=True)
    x = md[col].to_numpy(float)
    months = md["month"].to_numpy()
    covid = md["covid_flag"].to_numpy() == 1
    base_m = np.array([("2022-07" <= m <= "2023-06") for m in months])   # t-12 inside 2020-03..2022-06
    reg = pd.read_csv(sleeves_mod.REGIME_DAILY_CSV, parse_dates=["date"])
    restricted_months = set(reg.loc[reg["restricted"] == 1, "date"].dt.strftime("%Y-%m"))
    restricted = np.array([m in restricted_months for m in months])
    z_prim = dict(zip(months, _indep_z(x, restricted)))
    z_var = dict(zip(months, _indep_z(x, covid | base_m)))
    prim = step2.build_trades(_cfg(base), md_full)
    var = step2.build_trades(_cfg(f"{base}_skip_covid_base"), md_full)
    for t in prim:                                  # sanity: my calc reproduces the D48 primary spec
        assert t.meta["z"] == pytest.approx(z_prim[t.signal_month], rel=1e-9, abs=1e-12)
    for t in var:
        assert not ("2020-03" <= t.signal_month <= "2023-06"), (base, t.signal_month)
        assert t.meta["z"] == pytest.approx(z_var[t.signal_month], rel=1e-9, abs=1e-12), t.signal_month

    def tradable(zmap, skip):                       # months that SHOULD trade, re-derived independently
        # (stops at 2024-09: later months' exits can straddle the holdout and are skipped per D20)
        ms = [m for m, s in zip(months, skip) if not s and not np.isnan(zmap[m]) and m <= "2024-09"]
        return [m for m in ms if abs(zmap[m]) > 1.0] if base == "C20" else ms
    upto = lambda ts: [t.signal_month for t in ts if t.signal_month <= "2024-09"]
    assert upto(var) == tradable(z_var, covid | base_m)
    # the primary trades the unrestricted months except those whose ENTRY falls in the restricted period
    assert set(upto(prim)) <= set(tradable(z_prim, restricted))
    assert set(tradable(z_prim, restricted)) - set(upto(prim)) <= {"2020-02"}


def test_r2_d21_fallback_flag_equals_real_column():
    md = step2.load_model_data()
    fallback = step2.covid_base_flags(md.drop(columns=["covid_base_flag"]))
    assert (fallback.to_numpy() == md["covid_base_flag"].fillna(0).astype(int).to_numpy()).all()
    newly = md.loc[(md["covid_base_flag"] == 1) & (md["covid_flag"] == 0), "month"].tolist()
    assert newly == [str(p) for p in pd.period_range("2022-07", "2023-06", freq="M")]


# ---- D32 skip_covid_window_trades: boundary semantics ------------------------------------------
def _mk(info, exit_rule, month="2019-01"):
    return Trade(sleeve="A", signal_month=month, info_ts=pd.Timestamp(info, tz=TZ), exit_rule=exit_rule,
                 weight=1.0, meta={"flags": {"mgm_bid_overlap": False}})


@pytest.mark.parametrize("info,exit_rule,dropped", [
    ("2020-02-20 17:00", ("close_on", pd.Timestamp("2020-02-28")), False),  # ends Fri before window
    ("2020-02-20 17:00", ("close_on", pd.Timestamp("2020-02-29")), True),   # Sat -> rolls to Mon 03-02
    ("2020-02-20 17:00", ("close_on", pd.Timestamp("2020-03-02")), True),   # first window session
    ("2020-01-30 17:00", ("hold_days", 20), True),     # d0 01-31; +20 sessions (Presidents Day) = 03-02
    ("2020-01-29 17:00", ("hold_days", 20), False),    # d0 01-30; +20 sessions = 02-28
    ("2022-06-29 17:00", ("close_on", pd.Timestamp("2022-07-15")), True),   # enters 06-30 (in window)
    ("2022-06-30 17:00", ("close_on", pd.Timestamp("2022-07-15")), False),  # enters 07-01 (after window)
    ("2022-06-30 09:30", ("close_on", pd.Timestamp("2022-07-15")), True),   # same-session open fill 06-30
    ("2019-06-03 17:00", ("hold_days", 5), False),
    ("2021-01-04 09:30", ("hold_days", 5), True),
])
def test_r2_d32_boundaries(info, exit_rule, dropped):
    t = _mk(info, exit_rule)
    d0, d1 = step2.trade_window(t)
    # independent calendar check of the window itself (pandas_market_calendars, not src.lib.calendar)
    day = pd.Timestamp(info[:10])
    exp_d0 = day if (day in SESSIONS and info.endswith("09:30")) else SESSIONS[SESSIONS.searchsorted(day, "right")]
    exp_d1 = SESSIONS[SESSIONS.get_loc(exp_d0) + exit_rule[1]] if exit_rule[0] == "hold_days" else _roll(exit_rule[1])
    assert (d0, d1) == (exp_d0, exp_d1)
    assert step2.overlaps_covid_window(d0, d1) is dropped
    assert (len(step2.drop_covid_window_trades([t])) == 0) is dropped


def test_r2_d32_trade_window_agrees_with_real_engine(md_full, synth_daily, tmp_path):
    """COVID flags switched OFF so trades sit all through 2020-03..2022-06, then the REAL engine's
    d0/d1 (synthetic daily prices) must equal step2.trade_window for every config D32 is applied to,
    and the skip_covid_window_trades variants must drop exactly the engine-overlapping trades."""
    from src.lib.engine import run_trades
    from src.lib.prices import PriceStore
    md = md_full.copy()
    md["covid_flag"] = 0
    names = [*PRIMARIES, *(f"{b}_skip_covid_window_trades" for b in PRIMARIES), "A_timing_opt",
             "A_timing_cons", "C5"]
    table = step2.run_configs([_cfg(n) for n in names], md=md, run_trades_fn=run_trades,
                              price_store=PriceStore(daily=synth_daily, minute={}), cost_model=None,
                              log_run_fn=lambda **kw: "x", tables_dir=tmp_path / "t", plots_dir=tmp_path / "p",
                              checkpoint_path=tmp_path / "ck.md")
    g = table.set_index("config")
    for n in names:
        built = {t.signal_month: step2.trade_window(t) for t in step2.build_trades(_cfg(n), md)}
        t = _read_trades(tmp_path / "t" / f"trades_{n}.csv")
        assert len(t) == len(built), n
        for _, r in t.iterrows():
            d0, d1 = built[r["signal_month"]]
            if n == "A_timing_cons":
                # 10:00 ET info + no minute bars -> the engine falls back to the NEXT open, so
                # trade_window is only a lower bound for intraday info times (no COVID variant uses one)
                assert d0 <= r["d0"], (n, r["signal_month"])
            else:
                assert (d0, d1) == (r["d0"], r["d1"]), (n, r["signal_month"])
    for b in PRIMARIES:
        v = f"{b}_skip_covid_window_trades"
        assert g.loc[v, "n_covid_window_trades"] == 0, v
        assert g.loc[b, "n_covid_window_trades"] >= 1, b          # in-window trades on the policy mask (2021-12..2022-06)
        # A1 REPLACES the mask: everything the primary holds inside the window is among its dropped months
        assert set(str(g.loc[b, "covid_window_months"]).split(";")) <= set(str(g.loc[v, "dropped_months"]).split(";")), b
        assert g.loc[v, "n_trades_built"] == g.loc[b, "n_trades_built"] - g.loc[v, "n_dropped_by_filters"] + g.loc[v, "n_added_by_filters"], b
    assert "WARNING" not in (tmp_path / "ck.md").read_text(encoding="utf-8")


def test_r2_d32_warning_fires_when_engine_fills_inside_window(md_full, tmp_path):
    """If the engine's real fills land in the window for a skip_covid_window_trades config, the
    checkpoint must say so (the built-in cross-check)."""
    inner = make_fake_engine([])

    def shifted(trades, legs, prices, costs, base_notional=1e6, sample="dev"):
        res = inner(trades, legs, prices, costs, base_notional=base_notional, sample=sample)
        res.trades["d0"] = pd.Timestamp("2021-01-04")
        res.trades["d1"] = pd.Timestamp("2021-01-29")
        return res
    tbl = step2.run_configs([_cfg("A"), _cfg("A_skip_covid_window_trades")], md=md_full, run_trades_fn=shifted,
                            price_store=PRICES_SENTINEL, log_run_fn=lambda **kw: "x",
                            tables_dir=tmp_path / "t", plots_dir=tmp_path / "p", checkpoint_path=tmp_path / "ck.md")
    g = tbl.set_index("config")
    v = "A_skip_covid_window_trades"
    assert g.loc[v, "n_covid_window_trades"] == g.loc[v, "n_trades"] > 0
    assert f"WARNING: {v}" in (tmp_path / "ck.md").read_text(encoding="utf-8")


# ---- real model_data (SIGNAL INPUTS ONLY): D21 / D32 counts ------------------------------------
def test_r2_real_covid_variant_counts(real_trades):
    md, tr = real_trades
    base_months = set(md.loc[md["covid_base_flag"] == 1, "month"])
    # (primary D48 policy mask, old D21 mask, A1 HANDOFF window)
    expect = {"A": (72, 54, 64), "B_live": (72, 53, 63), "C20": (33, 24, 30)}
    for b, (n_p, n_base, n_win) in expect.items():
        prim, vb, vw = tr[b], tr[f"{b}_skip_covid_base"], tr[f"{b}_skip_covid_window_trades"]
        d4 = tr[f"{b}_regime_d4_old"]
        assert (len(prim), len(vb), len(vw)) == (n_p, n_base, n_win), b
        # D21 (a REPLACING hindsight mask): drops the primary's covid-base months and 2021-12..2022-06, may add months the
        # primary blocks at entry
        info = {}
        step2.build_trades(_cfg(f"{b}_skip_covid_base"), md, info)
        pm, vm = {t.signal_month for t in prim}, {t.signal_month for t in vb}
        assert set(info["dropped_months"]) == pm - vm, b
        assert pm & base_months <= set(info["dropped_months"]), b
        assert set(info["added_months"]) == vm - pm and set(info["added_months"]) <= {"2020-02"}, b
        # A1: the old-D4 trades minus those whose sleeves.py entry..exit sessions overlap the window
        hit = {t.signal_month for t in d4
               if pd.Timestamp(t.meta["entry_session"]) <= W1 and pd.Timestamp(t.meta["exit_session"]) >= W0}
        assert {t.signal_month for t in d4} - {t.signal_month for t in vw} == hit, b
        dm = {t.signal_month: (t.weight, t.info_ts, t.exit_rule) for t in d4}
        assert all(dm[t.signal_month] == (t.weight, t.info_ts, t.exit_rule) for t in vw), b
        # the SPY-beta variant trades exactly the primary's trades
        if f"{b}_spy_beta" in tr:
            assert [(t.signal_month, t.weight) for t in tr[f"{b}_spy_beta"]] == [(t.signal_month, t.weight) for t in prim]


# ---- runs.csv / sleeves_gross.csv / checkpoint from the 22-config fake run ---------------------
def test_r2_runs_csv_records_every_filter_and_hedge(fake_run):
    runs = fake_run["runs"].set_index("variant")
    assert len(runs) == 41
    for c in step2.CONFIGS:
        r = runs.loc[c["name"]]
        p = json.loads(r["params_json"])
        assert str(r["primary"]) == str(c["primary"]), c["name"]
        assert p["skip_covid_base"] is c["skip_covid_base"], c["name"]
        assert p["skip_covid_window_trades"] is c["skip_covid_window_trades"], c["name"]
        assert p["exclude_mgm_bid"] is c["exclude_mgm_bid"], c["name"]
        assert p["build_kwargs"] == c["build_kwargs"], c["name"]
        assert r["sample"] == "dev" and r["step"] == "step2"
    assert all(json.loads(runs.loc[c["name"], "params_json"])["regime"] == c["regime"] for c in step2.CONFIGS)
    spy = sorted(n for n in runs.index if json.loads(runs.loc[n, "params_json"])["hedge"] == ["SPY"])
    assert spy == ["A_spy_beta", "B_live_spy_beta", "C20_spy_beta"]


def test_r2_engine_gets_right_legs_and_trades_for_every_config(fake_run, md_full):
    for c, call in zip(step2.CONFIGS, fake_run["calls"]):
        assert call["legs"].hedge == c["hedge"] and call["legs"].hedge_mode == c["hedge_mode"], c["name"]
        assert call["legs"].long_basket == ["MGM", "WYNN"]
        assert call["legs"].universe_filter is step2.universe_filter
        assert [t.signal_month for t in call["trades"]] == \
               [t.signal_month for t in step2.build_trades(c, md_full)], c["name"]


def test_r2_sleeves_gross_new_columns_consistent(fake_run):
    tables = fake_run["out"] / "tables"
    g = pd.read_csv(tables / "sleeves_gross.csv", keep_default_na=False, na_values=[""])
    for col in ("first_day", "last_day", "n_skipped", "skipped_reasons", "dropped_months", "added_months",
                "n_covid_window_trades", "covid_window_months", "flag", "n_trades_built", "run_id"):
        assert col in g.columns, col
    for _, r in g.iterrows():
        t = _read_trades(tables / f"trades_{r['config']}.csv")
        d = pd.read_csv(tables / f"daily_{r['config']}.csv", index_col="date", parse_dates=True)
        assert r["n_skipped"] == (t["skipped_reason"] != "").sum(), r["config"]
        reasons = str(r["skipped_reasons"]) if pd.notna(r["skipped_reasons"]) else ""
        assert sum(int(x.split(":")[1]) for x in reasons.split(";") if x) == r["n_skipped"]
        assert r["n_trades_built"] == len(t), r["config"]      # no built trade vanishes silently in dev
        assert r["n_trades"] + r["n_skipped"] == r["n_trades_built"], r["config"]
        if len(d):
            assert str(r["first_day"]) == str(d.index.min().date()), r["config"]
            assert str(r["last_day"]) == str(d.index.max().date()), r["config"]
        dm = [m for m in (str(r["dropped_months"]) if pd.notna(r["dropped_months"]) else "").split(";") if m]
        assert len(dm) == r["n_dropped_by_filters"], r["config"]
        assert r["mean_trade_gross"] == pytest.approx(r["mean_trade_net"], nan_ok=True)
        if r["config"] in PRIMARIES:
            assert dm == [] and r["n_added_by_filters"] == 0


def _table_names(section):
    return [l.split("|")[1].strip() for l in section.splitlines()
            if l.startswith("| ") and not l.startswith("| config")]


def test_r2_checkpoint_sections_and_flags(fake_run):
    text = (fake_run["out"] / "checkpoint_step2.md").read_text(encoding="utf-8")
    prim = text.split("## PRIMARY spec")[1].split("## Variants")[0]
    assert _table_names(prim) == list(PRIMARIES)
    assert "assumes live ADS-B" in [l for l in prim.splitlines() if l.startswith("| B_live |")][0]
    var = text.split("## Variants")[1].split("## Regime masks")[0]
    assert sorted(_table_names(var)) == sorted(R2_EXPECTED_DIFF)
    assert "UPPER BOUND" in [l for l in var.splitlines() if l.startswith("| A_timing_opt |")][0]
    covid = text.split("## Regime masks")[1].split("## With vs without")[0]
    sfx = [*[x[0] for x in step2.REGIME_VARIANTS], "skip_covid_base", "skip_covid_window_trades"]
    assert _table_names(covid) == [n for b in PRIMARIES
                                   for n in (b, *[f"{b}_{x}" for x in sfx],
                                             *(["B_live_control_as_implemented"] if b == "B_live" else []))]
    mgm = text.split("## With vs without the MGM")[1].split("## Reading notes")[0]
    assert _table_names(mgm) == [n for b in PRIMARIES for n in (b, f"{b}_ex_mgm_bid")]
    assert "## Reading notes" in text and "append-only" in text


@pytest.mark.parametrize("name,n,expect_in,expect_not", [
    ("B_cons", 1, ["NON-RESULT (n=1)"], ["assumes live ADS-B"]),
    ("B_cons", 0, ["NON-RESULT (n=0)"], []),
    ("B_live", 66, ["assumes live ADS-B"], ["NON-RESULT"]),
    ("B_lrshare", 66, ["assumes live ADS-B"], []),
    ("B_live_spy_beta", 66, ["assumes live ADS-B"], []),
    ("A_timing_opt", 66, ["UPPER BOUND"], ["NON-RESULT"]),
    ("A", 66, [], ["UPPER BOUND", "ADS-B", "NON-RESULT"]),
    ("C20", 9, ["NON-RESULT (n=9)"], []),
    ("C20", 10, [], ["NON-RESULT"]),
])
def test_r2_reading_flags(name, n, expect_in, expect_not):
    f = step2.reading_flags(_cfg(name), n)
    for s in expect_in:
        assert s in f, (name, f)
    for s in expect_not:
        assert s not in f, (name, f)


def test_r2_config_with_zero_executed_trades_is_flagged_not_crashing(md_full, tmp_path):
    def empty_engine(trades, legs, prices, costs, base_notional=1e6, sample="dev"):
        return _Result(pd.DataFrame(columns=TRADE_COLUMNS), pd.DataFrame(columns=DAILY_COLUMNS))
    logged = []
    tbl = step2.run_configs([_cfg("B_cons")], md=md_full, run_trades_fn=empty_engine, price_store=PRICES_SENTINEL,
                            log_run_fn=lambda **kw: logged.append(kw) or "x", tables_dir=tmp_path / "t",
                            plots_dir=tmp_path / "p", checkpoint_path=tmp_path / "ck.md")
    assert tbl.loc[0, "n_trades"] == 0 and "NON-RESULT (n=0)" in tbl.loc[0, "flag"]
    assert logged[0]["primary"] is False and logged[0]["sample"] == "dev"
    assert not (tmp_path / "p" / "step2_B_cons.png").exists()


def test_r2_dry_run_summary_line(capsys):
    step2.run_configs(dry_run=True)
    assert "41 configs: 3 primary, 38 variants." in capsys.readouterr().out


def test_r2_default_paths_point_into_results():
    """The no-argument CLI run must write where the job spec says (results/tables, results/plots,
    results/checkpoint_step2.md) -- checked by path only, nothing is written."""
    from src.config import PLOTS, RESULTS, TABLES
    assert step2.CHECKPOINT_PATH == RESULTS / "checkpoint_step2.md"
    assert TABLES.parent == RESULTS and PLOTS.parent == RESULTS
