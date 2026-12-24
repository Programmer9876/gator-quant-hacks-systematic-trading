"""
tests/test_step3_review.py -- independent skeptical review tests for src/step3_costs.py.

Written by the round-1 reviewer (not the builder). Uses a FAKE, per-leg engine (ENGINE_SPEC
accounting: MGM+WYNN basket, RRR+BYD dollar hedge, entry+exit side cost on every leg, borrow on
short legs) with synthetic per-symbol sigma/ADV, so every cost bucket can be checked against a
hand-derived formula. Never calls the real engine / PriceStore, never writes results/runs.csv.

Focus (per the review brief):
  * cost model parameters exactly as HANDOFF (fee 1bp, measured/default-3bp half-spread,
    impact 0.7*sigma*sqrt(N/ADV), borrow 0.5%/yr) and the two sensitivities;
  * gross vs net use the identical trades;
  * the multi-venue liquidity variant never alters the primary results.
"""
import copy
import inspect
import math
from dataclasses import dataclass, fields

import pandas as pd
import pytest

import src.step3_costs as step3
from src.config import DATA, RUNS_CSV
from src.lib.costs import CostModel
from src.lib.engine import Trade

TRADE_COLUMNS = ["sleeve", "signal_month", "info_ts", "entry_ts", "d0", "d1", "weight",
                 "gross_ret", "cost_ret", "net_ret", "basket_ret", "hedge_ret", "hedge_ratio",
                 "fill_source", "skipped_reason"]
DAILY_COLUMNS = ["gross_pnl", "cost_pnl", "net_pnl", "gross_ret", "net_ret", "exposure"]

# synthetic per-symbol (sigma_daily, ADV$) -- different per name so a "first leg only" shortcut fails
SIGMA_ADV = {"MGM": (0.020, 200e6), "WYNN": (0.025, 150e6), "RRR": (0.030, 20e6), "BYD": (0.022, 40e6)}
HALF_SPREADS = {"MGM": 1.26, "WYNN": 1.59}          # RRR/BYD fall back to the 3 bp default
DAYS_HELD = 14                                      # calendar days, for borrow
BASE = 1_000_000.0


@dataclass
class FakeResult:
    trades: pd.DataFrame
    daily: pd.DataFrame


class FakeEngine:
    """Per-leg fake of engine.run_trades. Records every call for 'same trades' checks."""

    def __init__(self, gross_by_month):
        self.gross_by_month = gross_by_month
        self.calls = []

    def __call__(self, trades, legs, prices, cost_model, base_notional=BASE, sample="dev"):
        self.calls.append({"trades": trades, "legs": legs, "cost_model": cost_model,
                           "base_notional": base_notional, "sample": sample})
        rows, daily = [], {}
        for i, tr in enumerate(trades):
            base_total = abs(tr.weight) * base_notional
            leg_n = {s: tr.weight * base_notional / len(legs.long_basket) for s in legs.long_basket}
            for s in legs.hedge:
                leg_n[s] = -tr.weight * base_notional / len(legs.hedge)
            cost = 0.0
            for s, n in leg_n.items():
                sig, adv = SIGMA_ADV[s]
                cost += 2 * cost_model.side_cost(s, abs(n), sig, adv) * abs(n)
                if n < 0:
                    cost += cost_model.borrow_cost(abs(n), DAYS_HELD)
            gross = self.gross_by_month[tr.signal_month]
            d0 = pd.Timestamp("2019-01-02") + pd.Timedelta(days=30 * i)
            d1 = d0 + pd.Timedelta(days=DAYS_HELD)
            rows.append({"sleeve": tr.sleeve, "signal_month": tr.signal_month, "info_ts": tr.info_ts,
                         "entry_ts": tr.info_ts, "d0": d0, "d1": d1, "weight": tr.weight,
                         "gross_ret": gross, "cost_ret": -cost / base_total,
                         "net_ret": gross - cost / base_total, "basket_ret": gross, "hedge_ret": 0.0,
                         "hedge_ratio": 1.0, "fill_source": "1m", "skipped_reason": ""})
            daily[d0] = [0.0, 0.0]
            daily[d1] = [gross * base_total, -cost]
        tdf = pd.DataFrame(rows, columns=TRADE_COLUMNS)
        idx = sorted(daily)
        ddf = pd.DataFrame(index=idx)
        ddf["gross_pnl"] = [daily[d][0] for d in idx]
        ddf["cost_pnl"] = [daily[d][1] for d in idx]
        ddf["net_pnl"] = ddf["gross_pnl"] + ddf["cost_pnl"]
        ddf["gross_ret"] = ddf["gross_pnl"] / base_notional
        ddf["net_ret"] = ddf["net_pnl"] / base_notional
        ddf["exposure"] = 1.0
        return FakeResult(trades=tdf, daily=ddf[DAILY_COLUMNS])


def _trades(sleeve="A", n=6):
    out = []
    for i in range(n):
        m = f"2019-{i + 1:02d}"
        out.append(Trade(sleeve=sleeve, signal_month=m,
                         info_ts=pd.Timestamp(f"{m}-15 10:00", tz="America/New_York"),
                         exit_rule=("hold_days", 10), weight=(1.0 if i % 2 == 0 else -1.0), meta={}))
    return out


def _gross(trades):
    return {t.signal_month: 0.01 * ((k % 3) - 1) + 0.002 for k, t in enumerate(trades)}


def _expected_bps(cm: CostModel):
    """Hand-derived per-trade cost buckets (bps of |weight|*base) for the 4-leg dollar hedge."""
    legs = {"MGM": 0.5, "WYNN": 0.5, "RRR": 0.5, "BYD": 0.5}  # fraction of base per leg
    fee = sum(2 * 1.0 * w for w in legs.values())                                  # 4 bp
    spread = sum(2 * cm.spread_mult * HALF_SPREADS.get(s, 3.0) * w for s, w in legs.items())
    impact = sum(2 * cm.impact_k * SIGMA_ADV[s][0] * math.sqrt(w * BASE / SIGMA_ADV[s][1]) * w * 1e4
                 for s, w in legs.items())
    borrow = 0.005 * DAYS_HELD / 365.0 * 1.0 * 1e4                                # hedge = 1x base
    return fee, spread, impact, borrow


# ===============================================================================================
# 1. Cost-model parameters exactly as HANDOFF
# ===============================================================================================
def test_default_cost_model_handoff_parameters():
    cm = step3.default_cost_model(half_spreads=dict(HALF_SPREADS))
    assert cm.fee_bps == 1.0
    assert cm.default_half_spread_bps == 3.0
    assert cm.spread_mult == 1.0
    assert cm.impact_k == 0.7
    assert cm.borrow_annual == 0.005
    # impact formula: 0.7 * sigma * sqrt(N/ADV), no hidden scaling
    sig, adv = 0.02, 100e6
    side = cm.side_cost("MGM", 1e6, sig, adv)
    assert side == pytest.approx(1e-4 + 1.26e-4 + 0.7 * sig * math.sqrt(1e6 / adv), rel=1e-12)
    # unmeasured names use the 3 bp default
    assert cm.side_cost("RRR", 1e6, float("nan"), float("nan")) == pytest.approx(1e-4 + 3e-4)


def test_default_cost_model_reads_measured_effective_half_spread_from_real_file():
    """HANDOFF: half-spread = median |price - mid| / mid (the EFFECTIVE half-spread). The real
    data/half_spread.csv is (symbol, n_days, n_trades, median_eff_half_spread_bps, ...); the
    primary cost model must pick up median_eff_half_spread_bps, not some other column."""
    path = DATA / "half_spread.csv"
    if not path.exists():
        pytest.skip("data/half_spread.csv not built yet")
    df = pd.read_csv(path)
    col = next((c for c in df.columns if "eff" in c.lower() and "half_spread" in c.lower()), None)
    if col is None:
        col = "half_spread_bps"
    expected = {str(s).upper(): float(v) for s, v in zip(df["symbol"], df[col])}
    cm = step3.default_cost_model()   # real load_half_spreads()
    for sym, bps in expected.items():
        got = cm.half_spread_bps.get(sym, cm.default_half_spread_bps)
        assert got == pytest.approx(bps), (
            f"{sym}: primary cost model half-spread {got} bps != measured {col}={bps} bps "
            f"(columns in file: {list(df.columns)})")


def test_sensitivities_change_exactly_one_field_to_handoff_values():
    base = step3.default_cost_model(half_spreads=dict(HALF_SPREADS))
    sens = step3._sensitivity_models(base)
    assert set(sens) == {"spread2x", "impact1"}
    for name, field_name, value in (("spread2x", "spread_mult", 2.0), ("impact1", "impact_k", 1.0)):
        cm = sens[name]
        for f in fields(CostModel):
            if f.name == field_name:
                assert getattr(cm, f.name) == value
            else:
                assert getattr(cm, f.name) == getattr(base, f.name), (name, f.name)


# ===============================================================================================
# 2. evaluate_config: identical trades, exact buckets, sensitivities
# ===============================================================================================
@pytest.fixture
def run():
    trades = _trades()
    eng = FakeEngine(_gross(trades))
    base = step3.default_cost_model(half_spreads=dict(HALF_SPREADS))
    base_before = copy.deepcopy(base)
    out = step3.evaluate_config("A", trades, step3.primary_legs(), object(), base, run_trades_fn=eng)
    return {"trades": trades, "eng": eng, "base": base, "base_before": base_before, "out": out}


def test_every_cost_scenario_gets_identical_trades_dev_sample_and_notional(run):
    calls = run["eng"].calls
    assert len(calls) >= 7   # 5 ladder rungs + 2 sensitivities
    for c in calls:
        assert c["trades"] is run["trades"] or c["trades"] == run["trades"]
        assert c["sample"] == "dev"
        assert c["base_notional"] == 1_000_000.0
        assert c["legs"].long_basket == ["MGM", "WYNN"] and c["legs"].hedge == ["RRR", "BYD"]
        assert c["legs"].hedge_mode == "dollar"
    # gross rung really is zero-cost
    gross_cm = [c["cost_model"] for c in calls if c["cost_model"] == CostModel.zero()]
    assert len(gross_cm) == 1


def test_base_cost_model_not_mutated(run):
    assert run["base"] == run["base_before"]


def test_gross_and_net_rows_same_trade_count_and_net_equals_gross_minus_cost(run):
    rows = {r["cost_variant"]: r for r in run["out"]["sleeves_net_rows"]}
    assert {"gross", "net", "net_spread2x", "net_impact1"} <= set(rows)
    n = {r["n_trades"] for r in rows.values()}
    assert n == {len(run["trades"])}
    fee, spread, impact, borrow = _expected_bps(run["base"])
    # borrow only accrues when the hedge leg is short, i.e. every trade (long or short weight
    # one of the 4 legs is short: weight>0 -> hedge short; weight<0 -> basket short).
    total = (fee + spread + impact + borrow) * 1e-4
    assert rows["gross"]["mean_trade"] - rows["net"]["mean_trade"] == pytest.approx(total, rel=1e-9)


def test_cost_breakdown_matches_hand_formula(run):
    cb = run["out"]["cost_breakdown_row"]
    fee, spread, impact, borrow = _expected_bps(run["base"])
    assert cb["fee_bps"] == pytest.approx(fee, rel=1e-9)
    assert cb["spread_bps"] == pytest.approx(spread, rel=1e-9)
    assert cb["impact_bps"] == pytest.approx(impact, rel=1e-9)
    assert cb["borrow_bps"] == pytest.approx(borrow, rel=1e-9)
    assert cb["total_cost_bps"] == pytest.approx(fee + spread + impact + borrow, rel=1e-9)
    n = len(run["trades"])
    assert cb["total_cost_usd"] == pytest.approx((fee + spread + impact + borrow) * 1e-4 * BASE * n, rel=1e-9)


def test_sensitivity_rows_match_hand_formula(run):
    rows = {r["cost_variant"]: r for r in run["out"]["sleeves_net_rows"]}
    fee, spread, impact, borrow = _expected_bps(run["base"])
    g = rows["gross"]["mean_trade"]
    assert g - rows["net_spread2x"]["mean_trade"] == pytest.approx((fee + 2 * spread + impact + borrow) * 1e-4, rel=1e-9)
    assert g - rows["net_impact1"]["mean_trade"] == pytest.approx((fee + spread + impact / 0.7 + borrow) * 1e-4, rel=1e-9)


# ===============================================================================================
# 3. Multi-venue liquidity variant must not alter the primary
# ===============================================================================================
def _write_liquidity(tmp_path):
    d = tmp_path / "liq"
    d.mkdir()
    pd.DataFrame({"symbol": ["MGM", "WYNN", "RRR", "BYD"],
                  "eff_half_spread_bps": [0.6, 0.8, 4.0, 2.0]}).to_csv(d / "liquidity_spreads.csv", index=False)
    pd.DataFrame({"symbol": ["MGM", "MGM", "WYNN"], "notional": [1e5, 5e6, 1e6],
                  "walk_cost_bps": [0.9, 3.5, 1.8]}).to_csv(d / "liquidity_walk_the_book.csv", index=False)
    return d


def test_multivenue_model_changes_only_half_spreads(tmp_path):
    base = step3.default_cost_model(half_spreads=dict(HALF_SPREADS))
    before = copy.deepcopy(base)
    mv = step3.build_multivenue_cost_model(base, tables_dir=_write_liquidity(tmp_path))
    assert mv is not None
    assert base == before
    assert mv.half_spread_bps == {"MGM": 0.6, "WYNN": 0.8, "RRR": 4.0, "BYD": 2.0}
    for f in fields(CostModel):
        if f.name != "half_spread_bps":
            assert getattr(mv, f.name) == getattr(base, f.name), f.name


def test_liquidity_variant_does_not_change_primary_rows_or_breakdown(tmp_path):
    trades = _trades()
    base = step3.default_cost_model(half_spreads=dict(HALF_SPREADS))
    mv = step3.build_multivenue_cost_model(base, tables_dir=_write_liquidity(tmp_path))
    without = step3.evaluate_config("A", trades, step3.primary_legs(), object(), base,
                                    run_trades_fn=FakeEngine(_gross(trades)))
    with_mv = step3.evaluate_config("A", trades, step3.primary_legs(), object(), base,
                                    run_trades_fn=FakeEngine(_gross(trades)), multivenue_cost_model=mv)
    a = {r["cost_variant"]: r for r in without["sleeves_net_rows"]}
    b = {r["cost_variant"]: r for r in with_mv["sleeves_net_rows"]}
    assert set(b) - set(a) == {"net_multivenue"}
    for k in a:
        pd.testing.assert_series_equal(pd.Series(a[k]), pd.Series(b[k]), check_names=False)
    assert without["cost_breakdown_row"] == with_mv["cost_breakdown_row"]
    # MV row actually uses the MV spreads (lower MGM/WYNN, higher RRR -> differs from net)
    assert b["net_multivenue"]["mean_trade"] != pytest.approx(b["net"]["mean_trade"])


# ===============================================================================================
# 4. main(): logging, primary flags, liquidity outputs, Step-2 config coverage
# ===============================================================================================
def _run_main(tmp_path, monkeypatch, tables_dir, trades_by_key=None):
    trades_by_key = trades_by_key or {"A": _trades("A"), "B_live": _trades("B"), "C5": _trades("C")}
    monkeypatch.setattr(step3, "load_model_data", lambda p=None: pd.DataFrame())
    monkeypatch.setattr(step3, "build_all_sleeves", lambda md: (trades_by_key, []))
    monkeypatch.setattr(step3, "load_half_spreads", lambda *a, **k: dict(HALF_SPREADS))
    logged = []
    monkeypatch.setattr(step3, "log_run", lambda **k: (logged.append(k), "id")[1])
    allg = {}
    for t in trades_by_key.values():
        allg.update(_gross(t))
    eng = FakeEngine(allg)
    out_dir = tmp_path / "out"
    res = step3.main(run_trades_fn=eng, prices=object(), output_dir=out_dir, tables_dir=tables_dir,
                     checkpoint_path=tmp_path / "cp.md", log_runs=True)
    return res, logged, out_dir, eng


def test_main_runs_log_step3_dev_and_primary_only_on_primary_net(tmp_path, monkeypatch):
    runs_size_before = RUNS_CSV.stat().st_size if RUNS_CSV.exists() else None
    res, logged, out_dir, _ = _run_main(tmp_path, monkeypatch, tmp_path / "none")
    assert (out_dir / "sleeves_net.csv").exists() and (out_dir / "cost_breakdown.csv").exists()
    assert len(logged) == 3 * 4   # 3 configs x {gross, net, spread2x, impact1}
    for k in logged:
        assert k["step"] == "step3" and k["sample"] == "dev"
        is_primary_net = k["params"]["config"] in {"A", "B_live", "C20"} and k["params"]["cost_variant"] == "net"
        assert k["primary"] is is_primary_net
        if k["params"]["cost_variant"] == "gross":
            assert k["metrics"]["mean_trade_gross"] != "" and k["metrics"]["mean_trade_net"] == ""
        else:
            assert k["metrics"]["mean_trade_net"] != "" and k["metrics"]["mean_trade_gross"] == ""
    cb = pd.read_csv(out_dir / "cost_breakdown.csv")
    assert {"fee_bps", "spread_bps", "impact_bps", "borrow_bps", "sleeve", "config"} <= set(cb.columns)
    assert (RUNS_CSV.stat().st_size if RUNS_CSV.exists() else None) == runs_size_before


def test_main_liquidity_present_primary_unchanged_and_mv_logged_as_nonprimary(tmp_path, monkeypatch):
    res0, logged0, _, _ = _run_main(tmp_path / "a", monkeypatch, tmp_path / "none")
    liq = _write_liquidity(tmp_path)
    res1, logged1, _, _ = _run_main(tmp_path / "b", monkeypatch, liq)
    n0 = res0["sleeves_net"]
    n1 = res1["sleeves_net"]
    n1_primary = n1[n1["cost_variant"] != "net_multivenue"].reset_index(drop=True)
    pd.testing.assert_frame_equal(n0.reset_index(drop=True), n1_primary[n0.columns])
    pd.testing.assert_frame_equal(res0["cost_breakdown"], res1["cost_breakdown"])
    mv_logs = [k for k in logged1 if k["params"]["cost_variant"] == "net_multivenue"]
    assert len(mv_logs) == 3 and all(k["primary"] is False for k in mv_logs)


def test_main_reports_cost_model_vs_walk_the_book_when_liquidity_tables_exist(tmp_path, monkeypatch):
    """Spec: if results/tables/liquidity_*.csv exist, ALSO report the cost-model-vs-walk-the-book
    comparison. A per-(symbol, notional) walk-the-book table is present here, so main() must
    write the comparison (WALK_COMPARE_CSV name or anything mentioning walk-the-book) somewhere."""
    liq = _write_liquidity(tmp_path)
    res, _, out_dir, _ = _run_main(tmp_path, monkeypatch, liq)
    written = [p.name for p in out_dir.glob("*.csv")]
    cp = (tmp_path / "cp.md").read_text(encoding="utf-8").lower()
    has_table = any("walk" in n for n in written)
    has_numbers = "model_cost_bps" in cp or "measured_cost_bps" in cp
    assert has_table or has_numbers, (
        f"walk-the-book comparison never produced; outputs={written}; "
        f"compare_cost_model_vs_walk_the_book() is defined but main() never calls it")


def test_main_covers_every_step2_config_with_its_own_legs():
    """Spec: 'For every Step-2 config: gross vs net'. src/step2_sleeves.py now exists and defines
    CONFIGS; step3 must cover each of them (including A_spy_beta's SPY beta hedge and the
    MGM-bid exclusion variants), not only src.lib.sleeves.build_all_sleeves()'s 6 keys."""
    step2 = pytest.importorskip("src.step2_sleeves")
    step2_names = {c["name"] for c in step2.CONFIGS}
    src = inspect.getsource(step3.main)
    uses_step2 = "CONFIGS" in src or "step2" in src
    # keys main() would iterate: build_all_sleeves keys (from sleeves._PLANNED_SPECS)
    import src.lib.sleeves as sleeves
    step3_keys = {k for k, _b, _kw in sleeves._PLANNED_SPECS}
    missing = sorted(step2_names - step3_keys)
    assert uses_step2 or not missing, f"Step-2 configs not costed by step3: {missing}"
    # and the legs: step3 hard-codes primary_legs() for every config
    assert "primary_legs()" not in src or not any(c["hedge_mode"] != "dollar" for c in step2.CONFIGS), \
        "step3 runs every config on primary_legs(); A_spy_beta (SPY beta hedge) would be mis-costed"


# ===============================================================================================
# 5. Impact inputs: 60 prior sessions (spec), consumed by the engine (static check only)
# ===============================================================================================
def test_sigma_adv_default_lookback_is_60_and_engine_uses_default():
    from src.lib.prices import PriceStore
    from src.lib import engine
    sig = inspect.signature(PriceStore.sigma_adv)
    assert sig.parameters["lookback"].default == 60
    assert "prices.sigma_adv(sym, d0)" in inspect.getsource(engine.run_trades)



# ===============================================================================================
# ROUND 2 (independent re-review after the builder's round-1 fixes)
# -----------------------------------------------------------------------------------------------
# Adds behavioural checks of the three round-1 fixes, and runs evaluate_config through the REAL
# src.lib.engine.run_trades accounting on a SYNTHETIC price store (no real data, no real
# backtest) so the ladder attribution / identical-trades / dev-sample claims are verified against
# the actual BacktestResult the engine produces, including a SPY beta hedge.
# ===============================================================================================
import numpy as np

from src import step2_sleeves
from src.lib import calendar as calendar_lib
from src.lib import engine as real_engine

R2_SIGMA_ADV = {"MGM": (0.020, 200e6), "WYNN": (0.025, 150e6), "RRR": (0.030, 20e6),
                "BYD": (0.022, 40e6), "SPY": (0.010, 30e9)}


class SyntheticPrices:
    """Stand-in for PriceStore with only the methods engine.run_trades touches. Deterministic
    seeded random-walk prices; every leg fills at the next session's open (same ts for all legs,
    so no leg_fill_mismatch); sigma/ADV are fixed per symbol so costs are hand-derivable."""

    def __init__(self, seed=7):
        rng = np.random.default_rng(seed)
        self.sessions = calendar_lib.trading_days("2018-01-02", "2025-12-31")
        self.px, self.rets = {}, {}
        mkt = rng.normal(0.0003, 0.01, len(self.sessions))
        for i, s in enumerate(R2_SIGMA_ADV):
            r = 0.8 * mkt + rng.normal(0.0, 0.012 + 0.002 * i, len(self.sessions))
            self.rets[s] = pd.Series(r, index=self.sessions)
            self.px[s] = pd.Series(50.0 * np.cumprod(1 + r), index=self.sessions)
        self.sigma_adv_calls = []

    def entry_price(self, sym, info_ts):
        d = calendar_lib.next_trading_day(real_engine._to_naive_date(info_ts))
        open_ts = pd.Timestamp(d).tz_localize("America/New_York") + pd.Timedelta(hours=9, minutes=30)
        prev = calendar_lib.prev_trading_day(d)
        return float(self.px[sym].loc[prev]), open_ts, "daily_open"

    def close(self, sym, d):
        return float(self.px[sym].loc[pd.Timestamp(d)])

    adj_close = close

    def daily_returns(self, sym):
        return self.rets[sym]

    def beta(self, sym, bench, d, lookback=252):
        a = self.rets[sym][self.rets[sym].index < d].tail(lookback)
        b = self.rets[bench][self.rets[bench].index < d].tail(lookback)
        return float(a.cov(b) / b.var())

    def sigma_adv(self, sym, d, lookback=60):
        self.sigma_adv_calls.append((sym, pd.Timestamp(d)))
        return R2_SIGMA_ADV[sym]


def _r2_trades(sleeve="A"):
    """Continuous (z-sized) weights like the real sleeves, plus one trade whose ENTRY lands in
    2025 (info 2024-12-31 evening -> fills 2025-01-02) that the dev sample must drop."""
    out = []
    weights = [1.0, -0.5, 2.0, -1.5, 0.75, -2.0]
    for i, w in enumerate(weights):
        m = f"20{19 + i}-0{i + 1}"
        out.append(Trade(sleeve=sleeve, signal_month=m,
                         info_ts=pd.Timestamp(f"{m}-15 16:30", tz="America/New_York"),
                         exit_rule=("hold_days", 10), weight=w, meta={}))
    out.append(Trade(sleeve=sleeve, signal_month="2024-11",
                     info_ts=pd.Timestamp("2024-12-31 18:00", tz="America/New_York"),
                     exit_rule=("hold_days", 10), weight=1.0, meta={}))
    return out


def _r2_hand_costs(trades_df, legs, cm):
    """Hand-derived (fee, spread, impact, borrow) mean bps per trade from the REAL engine's own
    d0/d1/hedge_ratio, using the HANDOFF formulas leg by leg."""
    per = {"fee": [], "spread": [], "impact": [], "borrow": []}
    for _, r in trades_df[trades_df["skipped_reason"] == ""].iterrows():
        base_total = abs(r["weight"]) * BASE
        legs_n = {s: abs(r["weight"]) * BASE / len(legs.long_basket) for s in legs.long_basket}
        for s in legs.hedge:
            legs_n[s] = abs(r["weight"]) * abs(r["hedge_ratio"]) * BASE / len(legs.hedge)
        basket_short = r["weight"] < 0
        hedge_short = (r["weight"] * r["hedge_ratio"]) > 0
        days = (pd.Timestamp(r["d1"]) - pd.Timestamp(r["d0"])).days
        f = sp = im = bo = 0.0
        for s, n in legs_n.items():
            sig, adv = R2_SIGMA_ADV[s]
            f += 2 * 1e-4 * n
            sp += 2 * cm.spread_mult * cm.half_spread_bps.get(s, 3.0) * 1e-4 * n
            im += 2 * cm.impact_k * sig * math.sqrt(n / adv) * n
            short = basket_short if s in legs.long_basket else hedge_short
            if short:
                bo += n * 0.005 * days / 365.0
        for k, v in zip(per, (f, sp, im, bo)):
            per[k].append(v / base_total * 1e4)
    return {k: float(np.mean(v)) for k, v in per.items()}


class RecordingRealEngine:
    """Wraps the REAL engine.run_trades, recording each call's inputs and output."""

    def __init__(self):
        self.calls = []

    def __call__(self, trades, legs, prices, cost_model, base_notional=BASE, sample="dev"):
        res = real_engine.run_trades(trades, legs, prices, cost_model, base_notional=base_notional, sample=sample)
        self.calls.append({"trades": trades, "legs": legs, "cm": cost_model, "sample": sample, "res": res})
        return res


@pytest.fixture(scope="module")
def r2_prices():
    return SyntheticPrices()


@pytest.mark.parametrize("cfg_name", ["A", "A_spy_beta"])
def test_r2_real_engine_ladder_attribution_exact_and_trades_identical(cfg_name, r2_prices):
    cfg = next(c for c in step2_sleeves.CONFIGS if c["name"] == cfg_name)
    legs = step2_sleeves.build_legs(cfg)
    trades = _r2_trades()
    base = step3.default_cost_model(half_spreads=dict(HALF_SPREADS))
    eng = RecordingRealEngine()
    out = step3.evaluate_config(cfg_name, trades, legs, r2_prices, base, run_trades_fn=eng)

    # every scenario: same trade list object, same legs, dev sample
    assert len(eng.calls) == 7
    for c in eng.calls:
        assert c["trades"] is trades and c["legs"] is legs and c["sample"] == "dev"

    # gross_ret per trade identical in every rung (costs never move fills / prices), and the
    # 2025-entry trade is dropped from EVERY rung, not just some
    ref = eng.calls[0]["res"].trades
    assert len(ref) == len(trades) - 1
    assert (ref["skipped_reason"] == "").all()
    assert (pd.to_datetime(ref["d0"]) <= pd.Timestamp("2024-12-31")).all()
    for c in eng.calls[1:]:
        t = c["res"].trades
        assert list(t["signal_month"]) == list(ref["signal_month"])
        np.testing.assert_allclose(t["gross_ret"].to_numpy(float), ref["gross_ret"].to_numpy(float), rtol=0, atol=1e-15)

    # gross rung really is cost-free
    gross_res = next(c["res"] for c in eng.calls if c["cm"] == CostModel.zero())
    assert (gross_res.trades["cost_ret"] == 0).all()

    # ladder buckets == HANDOFF formulas applied leg by leg (incl. beta-sized SPY hedge)
    full_res = next(c["res"] for c in eng.calls if c["cm"] is base)
    exp = _r2_hand_costs(full_res.trades, legs, base)
    cb = out["cost_breakdown_row"]
    for k in ("fee", "spread", "impact", "borrow"):
        assert cb[f"{k}_bps"] == pytest.approx(exp[k], rel=1e-9, abs=1e-9), k
    assert cb["n_trades"] == len(trades) - 1
    # total bucket == the engine's own full-model cost_ret (attribution sums to the real cost)
    assert cb["total_cost_bps"] == pytest.approx(-full_res.trades["cost_ret"].mean() * 1e4, rel=1e-9)
    usd = (-full_res.trades["cost_ret"] * full_res.trades["weight"].abs() * BASE).sum()
    assert cb["total_cost_usd"] == pytest.approx(usd, rel=1e-9)
    if cfg_name == "A_spy_beta":
        assert not np.allclose(full_res.trades["hedge_ratio"].to_numpy(float), 1.0)   # really beta-sized

    # sleeves_net rows: gross row == gross engine, net row == full model, sensitivities consistent
    rows = {r["cost_variant"]: r for r in out["sleeves_net_rows"]}
    assert rows["gross"]["mean_trade"] == pytest.approx(ref["gross_ret"].mean(), rel=1e-12)
    assert rows["net"]["mean_trade"] == pytest.approx(full_res.trades["net_ret"].mean(), rel=1e-12)
    assert rows["gross"]["mean_trade"] - rows["net"]["mean_trade"] == pytest.approx(cb["total_cost_bps"] * 1e-4, rel=1e-9)
    assert rows["net_spread2x"]["mean_trade"] == pytest.approx(rows["net"]["mean_trade"] - cb["spread_bps"] * 1e-4, rel=1e-9)
    assert rows["net_impact1"]["mean_trade"] == pytest.approx(
        rows["net"]["mean_trade"] - cb["impact_bps"] * (1.0 / 0.7 - 1.0) * 1e-4, rel=1e-9)

    # impact inputs requested at each trade's d0 (PriceStore then uses the 60 sessions before it)
    d0s = set(pd.to_datetime(full_res.trades["d0"]))
    assert {d for _s, d in r2_prices.sigma_adv_calls} >= d0s


def test_r2_load_half_spreads_prefers_effective_over_other_columns(tmp_path):
    p = tmp_path / "hs.csv"
    pd.DataFrame({"symbol": ["mgm"], "half_spread_bps": [9.0], "n_days": [20],
                  "median_eff_half_spread_bps": [1.1], "median_quoted_half_spread_bps": [1.4]}).to_csv(p, index=False)
    assert step3.load_half_spreads(p) == {"MGM": 1.1}


def test_r2_real_half_spread_file_values_and_defaults():
    if not (DATA / "half_spread.csv").exists():
        pytest.skip("data/half_spread.csv not built yet")
    cm = step3.default_cost_model()
    assert cm.half_spread_bps["MGM"] == pytest.approx(1.2606)
    assert cm.half_spread_bps["WYNN"] == pytest.approx(1.5896)
    # HANDOFF measures only MGM/WYNN; hedge legs must use the 3 bp default (fee 1 + spread 3)
    for s in ("RRR", "BYD", "SPY"):
        assert cm.side_cost(s, 1e6, float("nan"), float("nan")) == pytest.approx(4e-4)


def _fake_build(md, **kw):
    """Fake sleeve builder: 4 trades, two flagged as overlapping the MGM bid window."""
    out = []
    for i in range(4):
        m = f"2020-0{i + 1}"
        out.append(Trade(sleeve="X", signal_month=m, info_ts=pd.Timestamp(f"{m}-10 10:00", tz="America/New_York"),
                         exit_rule=("hold_days", 5), weight=(1.0 if i % 2 else -1.0),
                         meta={"flags": {"mgm_bid_overlap": i >= 2}}))
    return out


def _tiny_engine(calls):
    def fake_engine(trades, legs, prices, cm, base_notional=BASE, sample="dev"):
        calls.append((trades, legs, cm, sample))
        c = cm.side_cost("MGM", 1e6, 0.02, 1e8)
        tdf = pd.DataFrame([{"sleeve": t.sleeve, "signal_month": t.signal_month, "weight": t.weight,
                             "gross_ret": 0.01, "cost_ret": -c, "net_ret": 0.01 - c, "skipped_reason": ""}
                            for t in trades])
        daily = pd.DataFrame({"net_ret": tdf["net_ret"].to_numpy() if len(tdf) else []},
                             index=pd.bdate_range("2020-01-02", periods=len(tdf)))
        return FakeResult(trades=tdf, daily=daily)
    return fake_engine


def test_r2_main_costs_every_live_step2_config_with_own_legs_and_filters(tmp_path, monkeypatch):
    """(Round-2 tester: generalised -- Step 2 now has more than the original 14 configs, so the
    expected counts come from src.step2_sleeves itself, never hard-coded.)"""
    for cfg in step2_sleeves.CONFIGS:
        monkeypatch.setitem(cfg, "build", _fake_build)
    monkeypatch.setattr(step3, "load_model_data", lambda p=None: pd.DataFrame())
    monkeypatch.setattr(step3, "load_half_spreads", lambda *a, **k: dict(HALF_SPREADS))
    logged = []
    monkeypatch.setattr(step3, "log_run", lambda **k: (logged.append(k), "id")[1])
    calls = []
    res = step3.main(run_trades_fn=_tiny_engine(calls), prices=object(), output_dir=tmp_path / "o",
                     tables_dir=tmp_path / "none", checkpoint_path=tmp_path / "cp.md")
    names = [c["name"] for c in step2_sleeves.CONFIGS]
    n_cfg = len(names)
    sn, cb = res["sleeves_net"], res["cost_breakdown"]
    assert n_cfg >= 14 and len(set(names)) == n_cfg
    assert sorted(set(sn["config"])) == sorted(names)
    assert sorted(cb["config"]) == sorted(names)
    # primary flag straight from step2 CONFIGS; runs.csv primary=True only on those configs' net row
    prim = set(cb.loc[cb["primary"], "config"])
    assert prim == {c["name"] for c in step2_sleeves.CONFIGS if c["primary"]} == {"A", "B_live", "C20"}
    assert {k["params"]["config"] for k in logged if k["primary"]} == prim
    assert all(k["params"]["cost_variant"] == "net" for k in logged if k["primary"])
    assert all(k["step"] == "step3" and k["sample"] == "dev" for k in logged)
    # each config is costed on EXACTLY the trades step2_sleeves.build_trades() gives it
    n_by = dict(zip(cb["config"], cb["n_trades"]))
    for cfg in step2_sleeves.CONFIGS:
        expected = step2_sleeves.build_trades(cfg, pd.DataFrame())
        assert n_by[cfg["name"]] == len(expected), cfg["name"]
        if cfg["name"].endswith("_ex_mgm_bid"):
            assert n_by[cfg["name"]] == 2
    # 7 scenarios per config, each config's scenarios share one trade list + one LegSpec
    assert len(calls) == n_cfg * 7
    for i in range(n_cfg):
        grp = calls[i * 7:(i + 1) * 7]
        assert all(g[0] is grp[0][0] and g[1] is grp[0][1] and g[3] == "dev" for g in grp)
    # legs per config == step2_sleeves.build_legs(cfg)
    for i, cfg in enumerate(step2_sleeves.CONFIGS):
        exp_legs = step2_sleeves.build_legs(cfg)
        got = calls[i * 7][1]
        assert (list(got.long_basket), list(got.hedge), got.hedge_mode) ==             (list(exp_legs.long_basket), list(exp_legs.hedge), exp_legs.hedge_mode), cfg["name"]


def test_r2_main_configs_subset_is_respected(tmp_path, monkeypatch):
    monkeypatch.setattr(step3, "load_model_data", lambda p=None: pd.DataFrame())
    monkeypatch.setattr(step3, "load_half_spreads", lambda *a, **k: dict(HALF_SPREADS))
    for cfg in step2_sleeves.CONFIGS:
        monkeypatch.setitem(cfg, "build", _fake_build)
    subset = [c for c in step2_sleeves.CONFIGS if c["name"] in ("A", "A_spy_beta")]
    res = step3.main(run_trades_fn=_tiny_engine([]), prices=object(), output_dir=tmp_path / "o",
                     tables_dir=tmp_path / "none", checkpoint_path=tmp_path / "cp.md",
                     log_runs=False, configs=subset)
    assert set(res["cost_breakdown"]["config"]) == {"A", "A_spy_beta"}


def test_r2_walk_the_book_comparison_uses_primary_model_and_side_cost_formula(tmp_path, monkeypatch):
    liq = _write_liquidity(tmp_path)
    sa = {"MGM": (0.02, 2e8), "WYNN": (0.025, 1.5e8)}
    monkeypatch.setattr(step3, "load_model_data", lambda p=None: pd.DataFrame())
    monkeypatch.setattr(step3, "build_all_sleeves", lambda md: ({"A": _trades("A")}, []))
    monkeypatch.setattr(step3, "load_half_spreads", lambda *a, **k: dict(HALF_SPREADS))
    res = step3.main(run_trades_fn=FakeEngine(_gross(_trades("A"))), prices=object(),
                     output_dir=tmp_path / "o", tables_dir=liq, checkpoint_path=tmp_path / "cp.md",
                     log_runs=False, sigma_adv_fn=lambda s: sa[s])
    wc = res["walk_compare"]
    assert wc is not None and len(wc) == 3
    for _, r in wc.iterrows():
        sig, adv = sa[r["symbol"]]
        # PRIMARY model (data/half_spread.csv spreads), not the multi-venue spreads
        exp = (1e-4 + HALF_SPREADS[r["symbol"]] * 1e-4 + 0.7 * sig * math.sqrt(r["notional"] / adv)) * 1e4
        assert r["model_cost_bps"] == pytest.approx(exp, rel=1e-12)
        assert r["diff_bps"] == pytest.approx(r["model_cost_bps"] - r["measured_cost_bps"])
    assert (tmp_path / "o" / "cost_model_vs_walk_the_book.csv").exists()
    # primary 'net' row unchanged by liquidity tables; multi-venue only in its own row
    rows = res["sleeves_net"].set_index("cost_variant")
    assert rows.loc["net", "mean_trade"] != pytest.approx(rows.loc["net_multivenue", "mean_trade"])


# ===============================================================================================
# ROUND 1 RE-RUN (fresh independent tester, 2026-10-03)
# -----------------------------------------------------------------------------------------------
# Focus: the multi-venue liquidity variant against the schema the liquidity-study job is
# actually told to write (notes/workflow_scripts/liquidity-study-wf_*.js, ANALYZE: "per symbol
# (MGM, WYNN, RRR, BYD), per day type and per year"; quoted AND effective half-spreads; walk-the-
# book cost per size, plus XNAS-only / XNYS-only contrast). Fake engine + synthetic tables only.
# ===============================================================================================
def _liq_dir(tmp_path, name="liq3"):
    d = tmp_path / name
    d.mkdir()
    return d


def test_r3_multivenue_spread_per_name_is_row_order_independent(tmp_path):
    """The study writes several rows per name (per day type x per year, incl. the 2026 'recent'
    liquidity-only days). The per-name half-spread the variant uses must be an aggregate of those
    rows, not whichever row happens to come last in the file (currently: last row wins)."""
    rows = pd.DataFrame({
        "symbol": ["MGM"] * 4 + ["RRR"] * 4,
        "day_type": ["trade", "random", "trade", "recent"] * 2,
        "year": [2019, 2021, 2023, 2026] * 2,
        "eff_half_spread_bps": [1.0, 1.2, 1.4, 9.0, 3.0, 3.5, 4.0, 0.5],
    })
    d1, d2 = _liq_dir(tmp_path, "fwd"), _liq_dir(tmp_path, "rev")
    rows.to_csv(d1 / "liquidity_spreads.csv", index=False)
    rows.iloc[::-1].to_csv(d2 / "liquidity_spreads.csv", index=False)
    fwd = step3.load_multivenue_half_spreads(step3.find_liquidity_tables(d1))
    rev = step3.load_multivenue_half_spreads(step3.find_liquidity_tables(d2))
    assert fwd == pytest.approx(rev), (
        f"multi-venue half-spread per name depends on row order: {fwd} vs {rev} -- "
        "load_multivenue_half_spreads() keeps the LAST row per symbol instead of aggregating")


def test_r3_multivenue_prefers_effective_over_quoted_across_files(tmp_path):
    """Spec: 'measured multi-venue EFFECTIVE half-spreads per name'. If the study writes the
    effective spreads in one file and quoted spreads in another, the quoted file (sorted later
    alphabetically) must not overwrite the effective values."""
    d = _liq_dir(tmp_path)
    pd.DataFrame({"symbol": ["MGM", "WYNN"], "eff_half_spread_bps": [0.9, 1.1]}).to_csv(
        d / "liquidity_effective_spread.csv", index=False)
    pd.DataFrame({"symbol": ["MGM", "WYNN"], "quoted_half_spread_bps_0930": [6.0, 7.5]}).to_csv(
        d / "liquidity_quoted_spread.csv", index=False)
    got = step3.load_multivenue_half_spreads(step3.find_liquidity_tables(d))
    assert got == pytest.approx({"MGM": 0.9, "WYNN": 1.1}), (
        f"quoted half-spreads overrode effective ones: {got}")


def test_r3_walk_compare_keeps_extra_key_columns():
    walk = pd.DataFrame({"symbol": ["MGM", "MGM"], "notional": [1e6, 1e6],
                         "scope": ["all_venues", "xnas_only"], "measured_cost_bps": [2.0, 6.0]})
    cm = step3.default_cost_model(half_spreads=dict(HALF_SPREADS))
    out = step3.compare_cost_model_vs_walk_the_book(cm, walk, {"MGM": (0.02, 2e8)})
    assert "scope" in out.columns


def test_r3_multivenue_scenario_gets_identical_trades_and_only_spreads_differ(tmp_path):
    trades = _trades()
    base = step3.default_cost_model(half_spreads=dict(HALF_SPREADS))
    mv = step3.build_multivenue_cost_model(base, tables_dir=_write_liquidity(tmp_path))
    eng = FakeEngine(_gross(trades))
    out = step3.evaluate_config("A", trades, step3.primary_legs(), object(), base,
                                run_trades_fn=eng, multivenue_cost_model=mv)
    assert len(eng.calls) == 8                               # 5 ladder + 2 sensitivities + MV
    assert all(c["trades"] is trades and c["sample"] == "dev" for c in eng.calls)
    mv_call = [c for c in eng.calls if c["cost_model"] is mv]
    assert len(mv_call) == 1
    rows = {r["cost_variant"]: r for r in out["sleeves_net_rows"]}
    # MV net == hand formula with MV spreads (fee/impact/borrow identical to primary)
    fee, _sp, impact, borrow = _expected_bps(base)
    mv_spread = sum(2 * 0.5 * mv.half_spread_bps[s] for s in ("MGM", "WYNN", "RRR", "BYD"))
    exp = (fee + mv_spread + impact + borrow) * 1e-4
    assert rows["gross"]["mean_trade"] - rows["net_multivenue"]["mean_trade"] == pytest.approx(exp, rel=1e-9)


def test_r3_partial_multivenue_keeps_measured_base_spreads_for_unmeasured_names(tmp_path):
    d = _liq_dir(tmp_path)
    pd.DataFrame({"symbol": ["RRR"], "eff_half_spread_bps": [4.2]}).to_csv(d / "liquidity_x.csv", index=False)
    base = step3.default_cost_model(half_spreads=dict(HALF_SPREADS))
    mv = step3.build_multivenue_cost_model(base, tables_dir=d)
    assert mv.half_spread_bps == {"MGM": 1.26, "WYNN": 1.59, "RRR": 4.2}
    assert base.half_spread_bps == HALF_SPREADS


def test_r3_no_liquidity_tables_means_no_mv_rows_and_identical_primary(tmp_path):
    base = step3.default_cost_model(half_spreads=dict(HALF_SPREADS))
    empty = _liq_dir(tmp_path)
    pd.DataFrame({"symbol": ["MGM"], "depth_usd_5bps": [1e6]}).to_csv(empty / "liquidity_depth.csv", index=False)
    assert step3.build_multivenue_cost_model(base, tables_dir=tmp_path / "missing") is None
    assert step3.build_multivenue_cost_model(base, tables_dir=empty) is None   # no spread column
    assert step3.find_walk_the_book_table(empty) is None


def test_r3_checkpoint_and_tables_cover_every_config_and_bucket(tmp_path, monkeypatch):
    res, logged, out_dir, _ = _run_main(tmp_path, monkeypatch, tmp_path / "none")
    sn = pd.read_csv(out_dir / "sleeves_net.csv")
    cb = pd.read_csv(out_dir / "cost_breakdown.csv")
    for col in ("config", "sleeve", "primary", "cost_variant", "sharpe", "mean_trade", "n_trades"):
        assert col in sn.columns, col
    assert set(sn["cost_variant"]) == {"gross", "net", "net_spread2x", "net_impact1"}
    # gross and net rows of each config: identical trade counts
    for cfg, g in sn.groupby("config"):
        assert g["n_trades"].nunique() == 1, cfg
    # buckets add up and are all non-negative costs
    for _, r in cb.iterrows():
        assert min(r["fee_bps"], r["spread_bps"], r["impact_bps"], r["borrow_bps"]) >= 0
        assert r["total_cost_bps"] == pytest.approx(r["fee_bps"] + r["spread_bps"] + r["impact_bps"] + r["borrow_bps"])
    cp = (tmp_path / "cp.md").read_text(encoding="utf-8")
    for cfg in ("A", "B_live", "C5"):
        assert cfg in cp
    assert "pending" in cp.lower()   # liquidity comparison honestly reported as not yet run


# ===============================================================================================
# ROUND 2 TESTER (independent, 2026-10-03) -- after the builder's round-3 fixes
# -----------------------------------------------------------------------------------------------
# Focus: (1) the cost model main() ACTUALLY passes to every scenario is HANDOFF's, field by field;
# (2) gross vs net (and every sensitivity) run on the identical trade list, end to end through
# main() and the REAL engine accounting on synthetic prices (no real data, no real backtest);
# (3) the multi-venue liquidity variant, fed tables in the study's own schema (day_type entry|exit|
# random_dev|current_snapshot, per-year rows, all-venue vs single-venue scope), never moves a
# primary number, and when its table is bad the primary outputs are still written unchanged.
# Nothing here writes results/runs.csv or results/tables (log_run is stubbed, outputs go to tmp).
# ===============================================================================================
import warnings as _warnings
from dataclasses import replace as _replace

from src.config import DEV_END


def _handoff_primary(hs):
    return CostModel(fee_bps=1.0, half_spread_bps=dict(hs), default_half_spread_bps=3.0,
                     spread_mult=1.0, impact_k=0.7, borrow_annual=0.005)


def test_t2_module_constants_are_handoff_values():
    assert step3.BASE_NOTIONAL == 1_000_000.0
    assert step3.SPREAD_MULT_SENSITIVITY == 2.0
    assert step3.IMPACT_K_SENSITIVITY == 1.0
    assert CostModel.zero() == CostModel(0.0, {}, 0.0, 0.0, 0.0, 0.0)


def test_t2_side_cost_formula_grid_for_primary_and_sensitivities():
    """fee 1bp + spread_mult*half-spread + impact_k*sigma*sqrt(N/ADV), for measured (MGM) and
    default-3bp (BYD) names, over a grid of sizes -- for primary, 2x spread and impact_k=1."""
    base = step3.default_cost_model(half_spreads=dict(HALF_SPREADS))
    sens = step3._sensitivity_models(base)
    for name, cm, sm, k in (("primary", base, 1.0, 0.7), ("spread2x", sens["spread2x"], 2.0, 0.7),
                            ("impact1", sens["impact1"], 1.0, 1.0)):
        for sym, hs in (("MGM", 1.26), ("mgm", 1.26), ("BYD", 3.0)):
            for n in (1e5, 1e6, 2e7):
                for sig, adv in ((0.015, 5e7), (0.04, 2e8)):
                    exp = 1e-4 + sm * hs * 1e-4 + k * sig * math.sqrt(n / adv)
                    assert cm.side_cost(sym, n, sig, adv) == pytest.approx(exp, rel=1e-12), (name, sym, n)
        # borrow: 0.5%/yr on short notional, calendar days / 365, same in every scenario
        assert cm.borrow_cost(-2e6, 73) == pytest.approx(2e6 * 0.005 * 73 / 365)


def test_t2_pricestore_sigma_adv_uses_60_sessions_strictly_before_date():
    """HANDOFF: sigma from 60-day daily returns, ADV from 60-day dollar volume -- known BEFORE the
    trade (the engine asks at d0). Real PriceStore on an injected synthetic daily table."""
    from src.lib.prices import PriceStore
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2020-01-01", periods=200)
    px = 40 * np.cumprod(1 + rng.normal(0, 0.02, len(dates)))
    dv = rng.uniform(5e7, 2e8, len(dates))
    daily = pd.DataFrame({"date": dates, "ticker": "MGM", "open": px, "high": px, "low": px,
                          "close": px, "adj_close": px, "volume": dv / px, "dollar_volume": dv})
    ps = PriceStore(daily=daily, minute={})
    d = dates[150]
    sigma, adv = ps.sigma_adv("MGM", d)
    rets = pd.Series(px, index=dates).pct_change()
    prior = rets[rets.index < d].tail(60)
    assert sigma == pytest.approx(prior.std(ddof=1), rel=1e-9)
    assert adv == pytest.approx(pd.Series(dv, index=dates)[dates < d].tail(60).mean(), rel=1e-9)
    # nothing from d itself leaks in: changing d's own row does not change the answer
    daily2 = daily.copy()
    daily2.loc[150, ["adj_close", "dollar_volume"]] = [px[150] * 3, 1e12]
    s2, a2 = PriceStore(daily=daily2, minute={}).sigma_adv("MGM", d)
    assert (s2, a2) == pytest.approx((sigma, adv), rel=1e-12)


class _RecordingFake:
    """Fake run_trades recording each call; per-trade cost = HANDOFF side cost on one $1M leg."""

    def __init__(self):
        self.calls = []

    def __call__(self, trades, legs, prices, cm, base_notional=BASE, sample="dev"):
        self.calls.append({"trades": trades, "legs": legs, "cm": cm, "base_notional": base_notional,
                           "sample": sample})
        return _tiny_engine([])(trades, legs, prices, cm, base_notional, sample)


def _subset(names):
    return [c for c in step2_sleeves.CONFIGS if c["name"] in names]


def test_t2_main_passes_exact_handoff_cost_models_to_every_scenario(tmp_path, monkeypatch):
    for cfg in step2_sleeves.CONFIGS:
        monkeypatch.setitem(cfg, "build", _fake_build)
    monkeypatch.setattr(step3, "load_model_data", lambda p=None: pd.DataFrame())
    monkeypatch.setattr(step3, "load_half_spreads", lambda *a, **k: dict(HALF_SPREADS))
    eng = _RecordingFake()
    names = ("A", "B_live", "C20", "A_spy_beta")
    step3.main(run_trades_fn=eng, prices=object(), output_dir=tmp_path / "o", tables_dir=tmp_path / "none",
               checkpoint_path=tmp_path / "cp.md", log_runs=False, configs=_subset(names))
    assert len(eng.calls) == 4 * 7
    primary = _handoff_primary(HALF_SPREADS)
    expected = [CostModel.zero(),
                CostModel(1.0, {}, 0.0, 0.0, 0.0, 0.0),                       # +fee
                CostModel(1.0, dict(HALF_SPREADS), 3.0, 1.0, 0.0, 0.0),       # +spread
                CostModel(1.0, dict(HALF_SPREADS), 3.0, 1.0, 0.7, 0.0),       # +impact
                primary,                                                      # full (= net)
                _replace(primary, spread_mult=2.0),                           # 2x spread
                _replace(primary, impact_k=1.0)]                              # impact_k 1.0
    for i in range(4):
        grp = eng.calls[i * 7:(i + 1) * 7]
        got = [c["cm"] for c in grp]
        for e in expected:
            assert got.count(e) == 1, (names[i], e, got)
        for c in grp:
            assert c["trades"] is grp[0]["trades"] and c["legs"] is grp[0]["legs"]
            assert c["base_notional"] == 1_000_000.0 and c["sample"] == "dev"


# ---- real engine accounting, synthetic prices, through main() ---------------------------------
def _t2_build(md, **kw):
    """Z-sized trades like the real sleeves, plus: a weight-0 signal (not a trade), a trade whose
    entry is in 2025 (left out of dev), one that straddles DEV_END (dev entry, 2025 exit), and two
    MGM-bid-flagged trades."""
    out = []
    weights = [1.0, -0.5, 2.0, -1.5, 0.75, -2.0, 0.0, 1.25]
    for i, w in enumerate(weights):
        m = f"20{19 + (i % 6)}-{i + 1:02d}"
        out.append(Trade(sleeve="A", signal_month=m, info_ts=pd.Timestamp(f"{m}-12 16:30", tz="America/New_York"),
                         exit_rule=("hold_days", 10), weight=w, meta={"flags": {"mgm_bid_overlap": i in (2, 5)}}))
    out.append(Trade(sleeve="A", signal_month="2024-12", info_ts=pd.Timestamp("2024-12-24 16:30", tz="America/New_York"),
                     exit_rule=("hold_days", 10), weight=1.0, meta={"flags": {}}))       # straddles
    out.append(Trade(sleeve="A", signal_month="2024-11", info_ts=pd.Timestamp("2024-12-31 18:00", tz="America/New_York"),
                     exit_rule=("hold_days", 10), weight=1.0, meta={"flags": {}}))       # 2025 entry
    return out


def _t2_study_tables(d):
    """Liquidity-study-shaped tables (notes/workflow_scripts/liquidity-study-wf_*.js schema)."""
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for sym, vals in {"MGM": (0.8, 1.0, 1.2), "WYNN": (1.4, 1.5, 1.6), "BYD": (2.0, 2.2, 2.2)}.items():
        for (dt, yr), v in zip((("entry", 2019), ("exit", 2021), ("random_dev", 2023)), vals):
            rows.append({"symbol": sym, "day_type": dt, "year": yr, "scope": "all_venues",
                         "eff_half_spread_bps": v, "quoted_half_spread_bps_0930": 10 * v})
            rows.append({"symbol": sym, "day_type": dt, "year": yr, "scope": "xnas_only",
                         "eff_half_spread_bps": 40.0, "quoted_half_spread_bps_0930": 45.0})
        rows.append({"symbol": sym, "day_type": "current_snapshot", "year": 2026, "scope": "all_venues",
                     "eff_half_spread_bps": 25.0, "quoted_half_spread_bps_0930": 30.0})
    # a 2025 (holdout-year) row that is NOT labelled as a snapshot: only the year filter drops it
    rows.append({"symbol": "MGM", "day_type": "entry", "year": 2025, "scope": "all_venues",
                 "eff_half_spread_bps": 30.0, "quoted_half_spread_bps_0930": 31.0})
    # RRR: quoted only -> labelled fallback
    for yr, v in ((2019, 4.0), (2022, 5.0), (2026, 0.1)):
        rows.append({"symbol": "RRR", "day_type": "current_snapshot" if yr == 2026 else "entry", "year": yr,
                     "scope": "all_venues", "eff_half_spread_bps": float("nan"), "quoted_half_spread_bps_0930": v})
    pd.DataFrame(rows).to_csv(d / "liquidity_spreads_by_daytype_year.csv", index=False)
    pd.DataFrame({"symbol": ["MGM", "MGM", "WYNN", "MGM"], "notional": ["$100k", "$5M", "1000000", "$1M"],
                  "scope": ["all_venues", "all_venues", "all_venues", "xnas_only"],
                  "date": ["2019-03-14", "2023-06-08", "2021-05-03", "2019-03-14"],
                  "walk_cost_bps": [0.9, 3.5, 1.8, 7.0]}).to_csv(d / "liquidity_walk_the_book.csv", index=False)
    return d, {"MGM": 1.0, "WYNN": 1.5, "BYD": 2.2, "RRR": 4.5}


def test_t2_study_schema_multivenue_spreads_dev_all_venue_effective_median(tmp_path):
    d, expected = _t2_study_tables(tmp_path / "liq")
    table, notes = step3.summarize_multivenue_half_spreads(step3.find_liquidity_tables(d))
    got = dict(zip(table["symbol"], table["half_spread_bps"]))
    assert got == pytest.approx(expected)
    kinds = dict(zip(table["symbol"], table["kind"]))
    assert kinds == {"MGM": "effective", "WYNN": "effective", "BYD": "effective", "RRR": "quoted"}
    # file order / row order irrelevant
    d2 = tmp_path / "rev"
    d2.mkdir()
    for p in d.glob("*.csv"):
        pd.read_csv(p).iloc[::-1].to_csv(d2 / p.name, index=False)
    assert step3.load_multivenue_half_spreads(step3.find_liquidity_tables(d2)) == pytest.approx(expected)


T2_CONFIGS = ("A", "B_live", "C20", "A_spy_beta", "A_ex_mgm_bid")


@pytest.fixture(scope="module")
def t2_runs(tmp_path_factory):
    """main() twice through the REAL engine on synthetic prices: once with no liquidity tables, once
    with study-shaped tables. Fake trade builder; log_run stubbed; outputs to tmp."""
    mp = pytest.MonkeyPatch()
    tmp = tmp_path_factory.mktemp("t2")
    try:
        for cfg in step2_sleeves.CONFIGS:
            mp.setitem(cfg, "build", _t2_build)
        mp.setattr(step3, "load_model_data", lambda p=None: pd.DataFrame())
        mp.setattr(step3, "load_half_spreads", lambda *a, **k: dict(HALF_SPREADS))
        liq_dir, expected_mv = _t2_study_tables(tmp / "liq")
        out = {}
        for tag, tdir in (("none", tmp / "nothing"), ("liq", liq_dir)):
            logged = []
            mp.setattr(step3, "log_run", lambda _l=logged, **k: (_l.append(k), "id")[1])
            eng = RecordingRealEngine()
            prices = SyntheticPrices()
            with _warnings.catch_warnings(record=True) as w:
                _warnings.simplefilter("always")
                res = step3.main(run_trades_fn=eng, prices=prices, output_dir=tmp / tag, tables_dir=tdir,
                                 checkpoint_path=tmp / f"cp_{tag}.md", configs=_subset(T2_CONFIGS))
            out[tag] = {"res": res, "eng": eng, "prices": prices, "logged": logged,
                        "warn": [str(x.message) for x in w if "step3" in str(x.message)],
                        "cp": (tmp / f"cp_{tag}.md").read_text(encoding="utf-8"), "dir": tmp / tag}
        out["expected_mv"] = expected_mv
        yield out
    finally:
        mp.undo()


def test_t2_real_engine_every_scenario_same_trades_dev_only(t2_runs):
    for tag in ("none", "liq"):
        eng = t2_runs[tag]["eng"]
        per_cfg = 8 if tag == "liq" else 7
        assert len(eng.calls) == len(T2_CONFIGS) * per_cfg
        for i in range(len(T2_CONFIGS)):
            grp = eng.calls[i * per_cfg:(i + 1) * per_cfg]
            ref = grp[0]["res"].trades
            assert all(c["trades"] is grp[0]["trades"] and c["legs"] is grp[0]["legs"] for c in grp)
            for c in grp:
                assert c["sample"] == "dev"
                t = c["res"].trades
                assert list(t["signal_month"]) == list(ref["signal_month"])
                assert list(t["skipped_reason"]) == list(ref["skipped_reason"])
                ok = t["skipped_reason"] == ""
                np.testing.assert_allclose(t.loc[ok, "gross_ret"].to_numpy(float),
                                           ref.loc[ok, "gross_ret"].to_numpy(float), rtol=0, atol=1e-15)
                # holdout guard: every trade that counts lies wholly inside the development sample
                assert (pd.to_datetime(t.loc[ok, "d0"]) <= pd.Timestamp(DEV_END)).all()
                assert (pd.to_datetime(t.loc[ok, "d1"]) <= pd.Timestamp(DEV_END)).all()
                assert "2024-11" not in set(t.loc[ok, "signal_month"])
                assert "2024-12" not in set(t.loc[ok, "signal_month"])
                d = c["res"].daily
                if len(d):
                    assert pd.to_datetime(d.index).max() <= pd.Timestamp(DEV_END)


def test_t2_real_engine_gross_net_rows_tie_to_engine_and_breakdown(t2_runs):
    res, eng = t2_runs["none"]["res"], t2_runs["none"]["eng"]
    sn = res["sleeves_net"].set_index(["config", "cost_variant"])
    cb = res["cost_breakdown"].set_index("config")
    primary = _handoff_primary(HALF_SPREADS)
    for i, cfg in enumerate(T2_CONFIGS):
        grp = eng.calls[i * 7:(i + 1) * 7]
        full = next(c["res"].trades for c in grp if c["cm"] == primary)
        ok = full[full["skipped_reason"] == ""]
        assert sn.loc[(cfg, "gross"), "n_trades"] == sn.loc[(cfg, "net"), "n_trades"] == len(ok) == cb.loc[cfg, "n_trades"]
        assert len(ok) == (5 if cfg == "A_ex_mgm_bid" else 7)      # 7 real dev trades, 2 MGM-bid flagged
        assert sn.loc[(cfg, "gross"), "mean_trade"] == pytest.approx(ok["gross_ret"].mean(), rel=1e-12)
        assert sn.loc[(cfg, "net"), "mean_trade"] == pytest.approx(ok["net_ret"].mean(), rel=1e-12)
        exp = _r2_hand_costs(full, grp[0]["legs"], primary)
        for k in ("fee", "spread", "impact", "borrow"):
            assert cb.loc[cfg, f"{k}_bps"] == pytest.approx(exp[k], rel=1e-9, abs=1e-9), (cfg, k)
        total = cb.loc[cfg, "total_cost_bps"] * 1e-4
        assert sn.loc[(cfg, "gross"), "mean_trade"] - sn.loc[(cfg, "net"), "mean_trade"] == pytest.approx(total, rel=1e-9)
        assert sn.loc[(cfg, "net_spread2x"), "mean_trade"] == pytest.approx(
            sn.loc[(cfg, "net"), "mean_trade"] - cb.loc[cfg, "spread_bps"] * 1e-4, rel=1e-9)
        assert sn.loc[(cfg, "net_impact1"), "mean_trade"] == pytest.approx(
            sn.loc[(cfg, "net"), "mean_trade"] - cb.loc[cfg, "impact_bps"] * (1 / 0.7 - 1) * 1e-4, rel=1e-9)
        # sensitivities make costs worse, never better
        assert sn.loc[(cfg, "net_spread2x"), "mean_trade"] < sn.loc[(cfg, "net"), "mean_trade"]
        assert sn.loc[(cfg, "net_impact1"), "mean_trade"] < sn.loc[(cfg, "net"), "mean_trade"]


def test_t2_liquidity_variant_never_moves_primary_numbers(t2_runs):
    a, b = t2_runs["none"], t2_runs["liq"]
    n0 = a["res"]["sleeves_net"].reset_index(drop=True)
    n1 = b["res"]["sleeves_net"]
    assert set(n1["cost_variant"]) - set(n0["cost_variant"]) == {"net_multivenue"}
    pd.testing.assert_frame_equal(n0, n1[n1["cost_variant"] != "net_multivenue"].reset_index(drop=True)[n0.columns])
    pd.testing.assert_frame_equal(a["res"]["cost_breakdown"], b["res"]["cost_breakdown"])
    # files on disk agree too
    pd.testing.assert_frame_equal(pd.read_csv(a["dir"] / "cost_breakdown.csv"), pd.read_csv(b["dir"] / "cost_breakdown.csv"))
    # runs.csv: identical primary rows; the multi-venue rows are never primary
    prim0 = [(k["variant"], k["metrics"]["sharpe"]) for k in a["logged"] if k["primary"]]
    prim1 = [(k["variant"], k["metrics"]["sharpe"]) for k in b["logged"] if k["primary"]]
    assert prim0 == prim1 and len(prim0) == 3
    mv = [k for k in b["logged"] if k["params"]["cost_variant"] == "net_multivenue"]
    assert len(mv) == len(T2_CONFIGS) and not any(k["primary"] for k in mv)
    assert all(k["step"] == "step3" and k["sample"] == "dev" for k in b["logged"])


def test_t2_liquidity_variant_changes_only_half_spreads_exactly(t2_runs):
    """net_multivenue - net must equal the half-spread change alone (fee, impact, borrow identical),
    using the dev/all-venue/effective-preferred medians; SPY (unmeasured everywhere) stays 3 bp."""
    b = t2_runs["liq"]
    eng, sn = b["eng"], b["res"]["sleeves_net"].set_index(["config", "cost_variant"])
    primary = _handoff_primary(HALF_SPREADS)
    mv_cm = _replace(primary, half_spread_bps={**HALF_SPREADS, **t2_runs["expected_mv"]})
    assert sum(1 for c in eng.calls if c["cm"] == mv_cm) == len(T2_CONFIGS)
    for i, cfg in enumerate(T2_CONFIGS):
        grp = eng.calls[i * 8:(i + 1) * 8]
        full = next(c["res"].trades for c in grp if c["cm"] == primary)
        legs = grp[0]["legs"]
        d_spread = _r2_hand_costs(full, legs, mv_cm)["spread"] - _r2_hand_costs(full, legs, primary)["spread"]
        assert sn.loc[(cfg, "net_multivenue"), "mean_trade"] == pytest.approx(
            sn.loc[(cfg, "net"), "mean_trade"] - d_spread * 1e-4, rel=1e-9, abs=1e-12), cfg
    tbl = b["res"]["multivenue_spreads"].set_index("symbol")
    assert tbl.loc["RRR", "kind"] == "quoted"
    assert "quoted (fallback)" in b["cp"]
    assert "net_multivenue" in b["cp"]


def test_t2_walk_compare_uses_primary_model_and_measured_dates(t2_runs):
    b = t2_runs["liq"]
    wc = b["res"]["walk_compare"]
    assert wc is not None and len(wc) == 4
    assert {"scope", "date"} <= set(wc.columns)
    assert sorted(wc["notional"]) == [1e5, 1e6, 1e6, 5e6]
    for _, r in wc.iterrows():
        sig, adv = R2_SIGMA_ADV[r["symbol"]]
        exp = (1e-4 + HALF_SPREADS[r["symbol"]] * 1e-4 + 0.7 * sig * math.sqrt(r["notional"] / adv)) * 1e4
        assert r["model_cost_bps"] == pytest.approx(exp, rel=1e-12)       # primary spreads, not multi-venue
        assert r["diff_ex_fee_bps"] == pytest.approx(r["diff_bps"] - 1.0)
        assert pd.Timestamp(r["sigma_adv_asof"]) == pd.Timestamp(r["date"])
    asked = {d for _s, d in b["prices"].sigma_adv_calls}
    assert {pd.Timestamp(x) for x in wc["date"]} <= asked
    assert (b["dir"] / "cost_model_vs_walk_the_book.csv").exists()
    assert not b["warn"], b["warn"]


def test_t2_checkpoint_reports_gross_vs_net_and_cost_model(t2_runs):
    cp = t2_runs["none"]["cp"]
    assert "Gross vs net" in cp and "Cost breakdown" in cp
    assert "fee 1 bp" in cp and "0.7 x sigma60" in cp and "0.50%/yr" in cp and "3 bp default" in cp
    for cfg in T2_CONFIGS:
        assert cfg in cp
    assert "pending" in cp.lower()


def test_t2_bad_liquidity_table_skips_variant_and_leaves_primary_identical(tmp_path, monkeypatch):
    bad = tmp_path / "bad"
    bad.mkdir()
    pd.DataFrame({"symbol": ["MGM", "WYNN"], "eff_half_spread_bps": [1.1, 500.0]}).to_csv(
        bad / "liquidity_spreads.csv", index=False)
    r0, l0, d0, _ = _run_main(tmp_path / "a", monkeypatch, tmp_path / "none")
    with pytest.warns(UserWarning, match="multi-venue"):
        r1, l1, d1, _ = _run_main(tmp_path / "b", monkeypatch, bad)
    assert r1["multivenue_error"] and "500" in r1["multivenue_error"]
    pd.testing.assert_frame_equal(r0["sleeves_net"], r1["sleeves_net"])
    pd.testing.assert_frame_equal(r0["cost_breakdown"], r1["cost_breakdown"])
    assert [k["variant"] for k in l0] == [k["variant"] for k in l1]
    assert "NOT run" in (tmp_path / "b" / "cp.md").read_text(encoding="utf-8")
    assert not (d1 / "step3_multivenue_half_spreads.csv").exists()


class _SkippingFake(FakeEngine):
    """FakeEngine that marks trade #1 skipped (with 0.0, not NaN, in its return columns -- so a
    breakdown that forgets the skipped_reason filter would be pulled toward zero)."""

    def __call__(self, trades, legs, prices, cost_model, base_notional=BASE, sample="dev"):
        res = super().__call__(trades, legs, prices, cost_model, base_notional, sample)
        t = res.trades.copy()
        t.loc[1, ["gross_ret", "cost_ret", "net_ret"]] = 0.0
        t.loc[1, "skipped_reason"] = "missing_price"
        return FakeResult(trades=t, daily=res.daily)


def test_t2_skipped_trades_excluded_from_every_bucket_and_count():
    trades = _trades()
    base = step3.default_cost_model(half_spreads=dict(HALF_SPREADS))
    out = step3.evaluate_config("A", trades, step3.primary_legs(), object(), base,
                                run_trades_fn=_SkippingFake(_gross(trades)))
    cb = out["cost_breakdown_row"]
    fee, spread, impact, borrow = _expected_bps(base)
    assert cb["n_trades"] == len(trades) - 1
    for k, v in (("fee", fee), ("spread", spread), ("impact", impact), ("borrow", borrow)):
        assert cb[f"{k}_bps"] == pytest.approx(v, rel=1e-9), k
    assert cb["total_cost_usd"] == pytest.approx((fee + spread + impact + borrow) * 1e-4 * BASE * (len(trades) - 1), rel=1e-9)
    rows = {r["cost_variant"]: r for r in out["sleeves_net_rows"]}
    assert {r["n_trades"] for r in rows.values()} == {len(trades) - 1}


def test_t2_config_with_no_trades_does_not_crash_real_engine(r2_prices):
    base = step3.default_cost_model(half_spreads=dict(HALF_SPREADS))
    out = step3.evaluate_config("A", [], step3.primary_legs(), r2_prices, base, run_trades_fn=RecordingRealEngine())
    assert out["cost_breakdown_row"]["n_trades"] == 0
    assert {r["cost_variant"] for r in out["sleeves_net_rows"]} == {"gross", "net", "net_spread2x", "net_impact1"}


def test_t2_tests_did_not_touch_real_outputs():
    """Belt and braces: nothing in this file wrote step3 rows into results/runs.csv."""
    if not RUNS_CSV.exists():
        pytest.skip("no run log")
    runs = pd.read_csv(RUNS_CSV, usecols=["step"])
    assert not (runs["step"] == "step3").any()
