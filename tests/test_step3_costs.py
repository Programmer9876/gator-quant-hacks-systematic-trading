"""
tests/test_step3_costs.py -- tests for src/step3_costs.py.

Per the brief this job was given ("use a FAKE engine/prices in your tests ... so everything is
verified before the real engine passes"): nothing here calls the real `src.lib.engine.run_trades`
or touches real price data. A local `fake_run_trades` (deterministic, hand-computable) stands in
for the engine, injected via step3_costs.py's `run_trades_fn` parameter; `prices` is an unused
sentinel object everywhere. `Trade`/`LegSpec` ARE imported from src.lib.engine -- they are plain
dataclasses (the trade/leg SHAPE notes/ENGINE_SPEC.md fixes), not the engine logic under test.
`log_run` (results/runs.csv) is monkeypatched so no test ever writes to the real project file.
"""
import math
from dataclasses import dataclass

import pandas as pd
import pytest

import src.step3_costs as step3
from src import step2_sleeves
from src.config import CORE, HEDGE_PRIMARY, CZR_LAST_DAY, LVS_NO_VEGAS_FROM, DATA, DEV_END
from src.lib.costs import CostModel
from src.lib.engine import LegSpec, Trade

# ---------------------------------------------------------------------------------------------
# FAKE engine -- shape per notes/ENGINE_SPEC.md ("Module: src/lib/engine.py" BacktestResult),
# but with a trivial, hand-computable cost formula so step3_costs.py's ablation-difference math
# can be checked against an independent, known-correct expectation (see module docstring).
# ---------------------------------------------------------------------------------------------
TRADE_COLUMNS = ["sleeve", "signal_month", "info_ts", "entry_ts", "d0", "d1", "weight",
                 "gross_ret", "cost_ret", "net_ret", "basket_ret", "hedge_ret", "hedge_ratio",
                 "fill_source", "skipped_reason"]
DAILY_COLUMNS = ["gross_pnl", "cost_pnl", "net_pnl", "gross_ret", "net_ret", "exposure"]

SIGMA, ADV = 0.02, 10_000_000.0   # fixed sigma/ADV so impact is deterministic
DAYS_HELD = 10                    # fixed holding period so borrow is deterministic


@dataclass
class FakeBacktestResult:
    trades: pd.DataFrame
    daily: pd.DataFrame


def expected_side_cost(cost_model: CostModel, sym: str, notional: float) -> float:
    """Independent (test-side) reference for one side's cost fraction -- mirrors
    CostModel.side_cost's documented formula, computed here from scratch (not by calling it)."""
    fee = cost_model.fee_bps * 1e-4
    half_spread = cost_model.half_spread_bps.get(sym.upper(), cost_model.default_half_spread_bps) * 1e-4
    impact = cost_model.impact_k * SIGMA * math.sqrt(notional / ADV)
    return fee + cost_model.spread_mult * half_spread + impact


def make_fake_run_trades(gross_by_month: dict):
    """Build a fake run_trades(trades, legs, prices, cost_model, base_notional, sample) using
    `gross_by_month` (signal_month -> gross_ret, INDEPENDENT of cost_model, as in reality) and the
    fixed SIGMA/ADV/DAYS_HELD above. Borrow only applies to short (weight < 0) trades."""

    def fake_run_trades(trades, legs, prices, cost_model, base_notional=1_000_000.0, sample="dev"):
        sym = legs.long_basket[0]
        rows, daily = [], {}
        for tr in trades:
            gross = gross_by_month[tr.signal_month]
            notional = abs(tr.weight) * base_notional
            side = expected_side_cost(cost_model, sym, notional)
            borrow_frac = (cost_model.borrow_annual * (DAYS_HELD / 365.0)) if tr.weight < 0 else 0.0
            cost_ret = -(2 * side + borrow_frac)
            net = gross + cost_ret
            d0 = pd.Timestamp(f"{tr.signal_month}-05")
            d1 = d0 + pd.Timedelta(days=DAYS_HELD)
            rows.append({
                "sleeve": tr.sleeve, "signal_month": tr.signal_month, "info_ts": tr.info_ts,
                "entry_ts": tr.info_ts, "d0": d0, "d1": d1, "weight": tr.weight,
                "gross_ret": gross, "cost_ret": cost_ret, "net_ret": net,
                "basket_ret": gross, "hedge_ret": 0.0, "hedge_ratio": 1.0,
                "fill_source": "1m", "skipped_reason": "",
            })
            abs_w = abs(tr.weight)
            daily[d0] = [gross * abs_w * base_notional, cost_ret * abs_w * base_notional, abs_w]
        trades_df = pd.DataFrame(rows, columns=TRADE_COLUMNS) if rows else pd.DataFrame(columns=TRADE_COLUMNS)
        if daily:
            idx = sorted(daily)
            daily_df = pd.DataFrame(
                [[daily[d][0], daily[d][1], daily[d][0] + daily[d][1],
                  daily[d][0] / base_notional, (daily[d][0] + daily[d][1]) / base_notional, daily[d][2]]
                 for d in idx], index=idx, columns=DAILY_COLUMNS)
        else:
            daily_df = pd.DataFrame(columns=DAILY_COLUMNS)
        return FakeBacktestResult(trades=trades_df, daily=daily_df)

    return fake_run_trades


def fake_run_trades_always_empty(trades, legs, prices, cost_model, base_notional=1_000_000.0, sample="dev"):
    return FakeBacktestResult(trades=pd.DataFrame(columns=TRADE_COLUMNS),
                               daily=pd.DataFrame(columns=DAILY_COLUMNS))


def make_trade(sleeve: str, month: str, weight: float) -> Trade:
    return Trade(sleeve=sleeve, signal_month=month,
                 info_ts=pd.Timestamp(f"{month}-01 17:00", tz="America/New_York"),
                 exit_rule=("hold_days", DAYS_HELD), weight=weight, meta={})


SENTINEL_PRICES = object()   # never touched by fake_run_trades; stands in for a real PriceStore


# ===============================================================================================
# LegSpec / CostModel builders
# ===============================================================================================
def test_build_universe_filter_drops_czr_after_cutoff_and_lvs_from_cutoff():
    f = step3.build_universe_filter()
    before_czr = pd.Timestamp(CZR_LAST_DAY) - pd.Timedelta(days=1)
    after_czr = pd.Timestamp(CZR_LAST_DAY) + pd.Timedelta(days=1)
    assert f("CZR", before_czr) is True
    assert f("CZR", after_czr) is False
    before_lvs = pd.Timestamp(LVS_NO_VEGAS_FROM) - pd.Timedelta(days=1)
    on_lvs = pd.Timestamp(LVS_NO_VEGAS_FROM)
    assert f("LVS", before_lvs) is True
    assert f("LVS", on_lvs) is False
    # Unrelated symbols are never filtered, at any date.
    assert f("MGM", after_czr) is True and f("MGM", on_lvs) is True


def test_primary_legs_matches_handoff_primary_spec():
    legs = step3.primary_legs()
    assert legs.long_basket == list(CORE)
    assert legs.hedge == list(HEDGE_PRIMARY)
    assert legs.hedge_mode == "dollar"
    assert callable(legs.universe_filter)


def test_default_cost_model_fields_and_injectable_half_spreads():
    cm = step3.default_cost_model(half_spreads={"MGM": 2.0})
    assert cm.fee_bps == 1.0
    assert cm.default_half_spread_bps == 3.0
    assert cm.spread_mult == 1.0
    assert cm.impact_k == 0.7
    assert cm.borrow_annual == 0.005
    assert cm.half_spread_bps == {"MGM": 2.0}


def test_ablation_ladder_telescopes_additively():
    base = CostModel(fee_bps=1.0, half_spread_bps={"MGM": 2.0}, default_half_spread_bps=3.0,
                      spread_mult=1.0, impact_k=0.7, borrow_annual=0.005)
    ladder = step3._ablation_ladder(base)
    assert set(ladder) == {"gross", "fee", "fee_spread", "fee_spread_impact", "full"}
    assert ladder["gross"].fee_bps == 0.0 and ladder["gross"].impact_k == 0.0
    assert ladder["fee"].fee_bps == 1.0 and ladder["fee"].spread_mult == 0.0 and ladder["fee"].impact_k == 0.0
    assert ladder["fee_spread"].half_spread_bps == {"MGM": 2.0} and ladder["fee_spread"].impact_k == 0.0
    assert ladder["fee_spread_impact"].impact_k == 0.7 and ladder["fee_spread_impact"].borrow_annual == 0.0
    assert ladder["full"] == base


def test_sensitivity_models_change_exactly_one_field():
    base = step3.default_cost_model(half_spreads={})
    sens = step3._sensitivity_models(base)
    assert sens["spread2x"].spread_mult == 2.0
    assert sens["spread2x"].impact_k == base.impact_k and sens["spread2x"].fee_bps == base.fee_bps
    assert sens["impact1"].impact_k == 1.0
    assert sens["impact1"].spread_mult == base.spread_mult and sens["impact1"].fee_bps == base.fee_bps


# ===============================================================================================
# Multi-venue liquidity study (optional)
# ===============================================================================================
def test_find_liquidity_tables_empty_when_dir_has_none(tmp_path):
    assert step3.find_liquidity_tables(tmp_path) == []
    missing = tmp_path / "does_not_exist"
    assert step3.find_liquidity_tables(missing) == []


def test_load_multivenue_half_spreads_forgiving_column_names(tmp_path):
    (tmp_path / "liquidity_half_spreads.csv").write_text(
        "Symbol,measured_effective_half_spread_bps\nMGM,1.1\nWYNN,1.4\n", encoding="utf-8"
    )
    # A liquidity_*.csv with neither a symbol nor a spread column should just be skipped, not raise.
    (tmp_path / "liquidity_other.csv").write_text("foo,bar\n1,2\n", encoding="utf-8")
    spreads = step3.load_multivenue_half_spreads(step3.find_liquidity_tables(tmp_path))
    assert spreads == {"MGM": 1.1, "WYNN": 1.4}


def test_build_multivenue_cost_model_none_when_absent_and_swaps_spreads_when_present(tmp_path):
    base = step3.default_cost_model(half_spreads={"MGM": 3.0, "WYNN": 3.0})
    assert step3.build_multivenue_cost_model(base, tables_dir=tmp_path) is None

    (tmp_path / "liquidity_half_spreads.csv").write_text(
        "symbol,eff_half_spread_bps\nMGM,1.2\nWYNN,1.6\n", encoding="utf-8"
    )
    mv = step3.build_multivenue_cost_model(base, tables_dir=tmp_path)
    assert mv is not None
    assert mv.half_spread_bps == {"MGM": 1.2, "WYNN": 1.6}
    # Everything else about the primary cost model is unchanged (D14: "do not change the primary
    # cost model").
    assert mv.fee_bps == base.fee_bps and mv.impact_k == base.impact_k and mv.borrow_annual == base.borrow_annual


def test_build_multivenue_cost_model_merges_not_replaces_unmeasured_names_keep_base_spread(tmp_path):
    """Round-1 review note: a liquidity study that only measures SOME names must not silently
    reset every other name to the 3 bp default -- RRR here isn't in the liquidity table and must
    keep its base (data/half_spread.csv-derived) value."""
    base = step3.default_cost_model(half_spreads={"MGM": 3.0, "WYNN": 3.0, "RRR": 2.1})
    (tmp_path / "liquidity_half_spreads.csv").write_text(
        "symbol,eff_half_spread_bps\nMGM,1.2\nWYNN,1.6\n", encoding="utf-8"
    )
    mv = step3.build_multivenue_cost_model(base, tables_dir=tmp_path)
    assert mv.half_spread_bps == {"MGM": 1.2, "WYNN": 1.6, "RRR": 2.1}


def test_walk_the_book_detection_and_comparison(tmp_path):
    assert step3.find_walk_the_book_table(tmp_path) is None
    (tmp_path / "liquidity_walk_the_book.csv").write_text(
        "symbol,notional,walk_cost_bps\nMGM,1000000,4.0\nMGM,5000000,9.0\n", encoding="utf-8"
    )
    walk_df = step3.find_walk_the_book_table(tmp_path)
    assert walk_df is not None
    assert list(walk_df["symbol"]) == ["MGM", "MGM"]

    cm = CostModel(fee_bps=1.0, half_spread_bps={"MGM": 1.5}, default_half_spread_bps=3.0,
                   spread_mult=1.0, impact_k=0.7, borrow_annual=0.005)
    sigma_adv = {"MGM": (SIGMA, ADV)}
    cmp_df = step3.compare_cost_model_vs_walk_the_book(cm, walk_df, sigma_adv)
    expected0 = expected_side_cost(cm, "MGM", 1_000_000) * 1e4
    assert cmp_df.loc[0, "model_cost_bps"] == pytest.approx(expected0, rel=1e-9)
    assert cmp_df.loc[0, "measured_cost_bps"] == 4.0
    assert cmp_df.loc[0, "diff_bps"] == pytest.approx(expected0 - 4.0, rel=1e-9)


# ===============================================================================================
# evaluate_config -- the core cost-attribution logic, against the fake engine
# ===============================================================================================
@pytest.fixture
def four_trades():
    # 2 long, 2 short, 4 distinct months -> distinct gross returns and a nonzero borrow bucket.
    months = ["2016-01", "2016-02", "2016-03", "2016-04"]
    weights = [2.0, -1.0, 1.5, -0.5]
    gross = {"2016-01": 0.03, "2016-02": -0.02, "2016-03": 0.01, "2016-04": 0.04}
    trades = [make_trade("A", m, w) for m, w in zip(months, weights)]
    return trades, gross


def test_evaluate_config_sleeves_net_rows_match_fake_engine(four_trades):
    trades, gross = four_trades
    legs = LegSpec(long_basket=list(CORE), hedge=list(HEDGE_PRIMARY), hedge_mode="dollar", universe_filter=None)
    base = CostModel(fee_bps=1.0, half_spread_bps={"MGM": 2.0}, default_half_spread_bps=3.0,
                      spread_mult=1.0, impact_k=0.7, borrow_annual=0.005)
    fake = make_fake_run_trades(gross)

    out = step3.evaluate_config("A", trades, legs, SENTINEL_PRICES, base, run_trades_fn=fake)
    rows = {r["cost_variant"]: r for r in out["sleeves_net_rows"]}
    assert set(rows) == {"gross", "net", "net_spread2x", "net_impact1"}
    for r in rows.values():
        assert r["n_trades"] == 4

    # Gross mean trade return must equal the plain average of the canned gross returns (the fake
    # engine's gross_ret never depends on the cost model).
    assert rows["gross"]["mean_trade"] == pytest.approx(sum(gross.values()) / 4, rel=1e-9)

    # Net mean trade return: independently recompute via expected_side_cost/borrow and compare.
    def hand_net_mean(cost_model):
        total = 0.0
        for tr in trades:
            side = expected_side_cost(cost_model, "MGM", abs(tr.weight) * 1_000_000.0)
            borrow = cost_model.borrow_annual * (DAYS_HELD / 365.0) if tr.weight < 0 else 0.0
            total += gross[tr.signal_month] - (2 * side + borrow)
        return total / len(trades)

    assert rows["net"]["mean_trade"] == pytest.approx(hand_net_mean(base), rel=1e-9)
    spread2x = step3._sensitivity_models(base)["spread2x"]
    assert rows["net_spread2x"]["mean_trade"] == pytest.approx(hand_net_mean(spread2x), rel=1e-9)
    impact1 = step3._sensitivity_models(base)["impact1"]
    assert rows["net_impact1"]["mean_trade"] == pytest.approx(hand_net_mean(impact1), rel=1e-9)


def test_evaluate_config_cost_breakdown_is_exact_attribution(four_trades):
    trades, gross = four_trades
    legs = LegSpec(long_basket=list(CORE), hedge=list(HEDGE_PRIMARY), hedge_mode="dollar", universe_filter=None)
    base = CostModel(fee_bps=1.0, half_spread_bps={"MGM": 2.0}, default_half_spread_bps=3.0,
                      spread_mult=1.0, impact_k=0.7, borrow_annual=0.005)
    fake = make_fake_run_trades(gross)

    out = step3.evaluate_config("A", trades, legs, SENTINEL_PRICES, base, run_trades_fn=fake)
    bd = out["cost_breakdown_row"]
    assert bd["n_trades"] == 4

    # Hand-derive each bucket from the fake engine's own formula.
    fee_only = CostModel(fee_bps=1.0)  # spread_mult=0 default? no -- CostModel defaults spread_mult=1.0
    # Build the exact zero-ablation rungs by hand instead of relying on CostModel's own defaults.
    zero = CostModel.zero()
    fee_cm = CostModel(fee_bps=1.0, spread_mult=0.0, impact_k=0.0, borrow_annual=0.0)
    fee_spread_cm = CostModel(fee_bps=1.0, half_spread_bps={"MGM": 2.0}, default_half_spread_bps=3.0,
                               spread_mult=1.0, impact_k=0.0, borrow_annual=0.0)
    fee_spread_impact_cm = CostModel(fee_bps=1.0, half_spread_bps={"MGM": 2.0}, default_half_spread_bps=3.0,
                                      spread_mult=1.0, impact_k=0.7, borrow_annual=0.0)

    def mean_two_sided(cm):
        return sum(2 * expected_side_cost(cm, "MGM", abs(tr.weight) * 1_000_000.0) for tr in trades) / len(trades)

    def mean_borrow():
        return sum((base.borrow_annual * (DAYS_HELD / 365.0)) if tr.weight < 0 else 0.0 for tr in trades) / len(trades)

    expected_fee_bps = mean_two_sided(fee_cm) * 1e4
    expected_spread_bps = (mean_two_sided(fee_spread_cm) - mean_two_sided(fee_cm)) * 1e4
    expected_impact_bps = (mean_two_sided(fee_spread_impact_cm) - mean_two_sided(fee_spread_cm)) * 1e4
    expected_borrow_bps = mean_borrow() * 1e4

    assert bd["fee_bps"] == pytest.approx(expected_fee_bps, rel=1e-9)
    assert bd["spread_bps"] == pytest.approx(expected_spread_bps, rel=1e-9)
    assert bd["impact_bps"] == pytest.approx(expected_impact_bps, rel=1e-9)
    assert bd["borrow_bps"] == pytest.approx(expected_borrow_bps, rel=1e-9)
    assert bd["total_cost_bps"] == pytest.approx(
        expected_fee_bps + expected_spread_bps + expected_impact_bps + expected_borrow_bps, rel=1e-9
    )
    # total_cost_bps must also equal minus the FULL rung's own mean cost_ret (no leakage/overlap
    # between the four buckets -- see module docstring on additive attribution).
    full_mean_cost_ret = -(mean_two_sided(base) + mean_borrow())
    assert bd["total_cost_bps"] == pytest.approx(-full_mean_cost_ret * 1e4, rel=1e-9)

    # Dollar totals, hand-derived per trade (weights differ, so this isn't a flat scaling of bps).
    def hand_dollar(cm_a, cm_b=None):
        total = 0.0
        for tr in trades:
            side_a = expected_side_cost(cm_a, "MGM", abs(tr.weight) * 1_000_000.0)
            val_a = 2 * side_a * abs(tr.weight) * 1_000_000.0
            if cm_b is not None:
                side_b = expected_side_cost(cm_b, "MGM", abs(tr.weight) * 1_000_000.0)
                val_b = 2 * side_b * abs(tr.weight) * 1_000_000.0
                total += val_a - val_b
            else:
                total += val_a
        return total

    assert bd["fee_usd"] == pytest.approx(hand_dollar(fee_cm), rel=1e-9)
    assert bd["spread_usd"] == pytest.approx(hand_dollar(fee_spread_cm, fee_cm), rel=1e-9)
    assert bd["impact_usd"] == pytest.approx(hand_dollar(fee_spread_impact_cm, fee_spread_cm), rel=1e-9)
    borrow_usd_hand = sum(
        (base.borrow_annual * (DAYS_HELD / 365.0)) * abs(tr.weight) * 1_000_000.0 if tr.weight < 0 else 0.0
        for tr in trades
    )
    assert bd["borrow_usd"] == pytest.approx(borrow_usd_hand, rel=1e-9)


def test_evaluate_config_includes_multivenue_variant_when_given(four_trades):
    trades, gross = four_trades
    legs = LegSpec(long_basket=list(CORE), hedge=list(HEDGE_PRIMARY), hedge_mode="dollar", universe_filter=None)
    base = CostModel(fee_bps=1.0, half_spread_bps={"MGM": 2.0}, default_half_spread_bps=3.0,
                      spread_mult=1.0, impact_k=0.7, borrow_annual=0.005)
    mv = CostModel(fee_bps=1.0, half_spread_bps={"MGM": 0.9}, default_half_spread_bps=3.0,
                   spread_mult=1.0, impact_k=0.7, borrow_annual=0.005)
    fake = make_fake_run_trades(gross)
    out = step3.evaluate_config("A", trades, legs, SENTINEL_PRICES, base, run_trades_fn=fake,
                                 multivenue_cost_model=mv)
    rows = {r["cost_variant"]: r for r in out["sleeves_net_rows"]}
    assert "net_multivenue" in rows
    # A tighter multi-venue half-spread (0.9 < 2.0 bps) must show up as a LESS negative cost drag.
    assert rows["net_multivenue"]["mean_trade"] > rows["net"]["mean_trade"]


def test_evaluate_config_handles_zero_trades_without_crashing():
    legs = LegSpec(long_basket=list(CORE), hedge=list(HEDGE_PRIMARY), hedge_mode="dollar", universe_filter=None)
    base = step3.default_cost_model(half_spreads={})
    out = step3.evaluate_config("A", [], legs, SENTINEL_PRICES, base, run_trades_fn=fake_run_trades_always_empty)
    for row in out["sleeves_net_rows"]:
        assert row["n_trades"] == 0
    bd = out["cost_breakdown_row"]
    assert bd["n_trades"] == 0
    assert bd["fee_usd"] == 0.0 and bd["spread_usd"] == 0.0 and bd["impact_usd"] == 0.0 and bd["borrow_usd"] == 0.0


# ===============================================================================================
# runs.csv logging -- monkeypatched so no test ever writes to the real results/runs.csv
# ===============================================================================================
def test_log_rows_maps_gross_vs_net_and_primary_flag(monkeypatch, four_trades):
    trades, gross = four_trades
    legs = LegSpec(long_basket=list(CORE), hedge=list(HEDGE_PRIMARY), hedge_mode="dollar", universe_filter=None)
    base = step3.default_cost_model(half_spreads={"MGM": 2.0})
    fake = make_fake_run_trades(gross)
    out = step3.evaluate_config("A", trades, legs, SENTINEL_PRICES, base, run_trades_fn=fake)

    logged = []

    def fake_log_run(step, sleeve, variant, params, sample, metrics, notes="", primary=False):
        logged.append(dict(step=step, sleeve=sleeve, variant=variant, sample=sample,
                            metrics=metrics, primary=primary))
        return "fake_run_id"

    monkeypatch.setattr(step3, "log_run", fake_log_run)
    step3._log_rows("A", "A", True, out["sleeves_net_rows"])

    assert len(logged) == len(out["sleeves_net_rows"]) == 4
    by_variant = {r["variant"]: r for r in logged}
    assert by_variant["A:gross"]["metrics"]["mean_trade_gross"] != ""
    assert by_variant["A:gross"]["metrics"]["mean_trade_net"] == ""
    assert by_variant["A:net"]["metrics"]["mean_trade_net"] != ""
    assert by_variant["A:net"]["metrics"]["mean_trade_gross"] == ""
    # Only the "net" row of a primary config is itself flagged primary in runs.csv.
    assert by_variant["A:net"]["primary"] is True
    assert by_variant["A:gross"]["primary"] is False
    assert by_variant["A:net_spread2x"]["primary"] is False
    for step, sleeve, sample in ((r["step"], r["sleeve"], r["sample"]) for r in logged):
        assert step == "step3" and sleeve == "A" and sample == "dev"


# ===============================================================================================
# write_checkpoint
# ===============================================================================================
def test_write_checkpoint_contains_primary_spec_and_tables(tmp_path, four_trades):
    trades, gross = four_trades
    legs = LegSpec(long_basket=list(CORE), hedge=list(HEDGE_PRIMARY), hedge_mode="dollar", universe_filter=None)
    base = step3.default_cost_model(half_spreads={"MGM": 2.0})
    fake = make_fake_run_trades(gross)
    out = step3.evaluate_config("A", trades, legs, SENTINEL_PRICES, base, run_trades_fn=fake)
    for row in out["sleeves_net_rows"]:
        row.update(sleeve="A", config="A", primary=True)
    sleeves_net_df = pd.DataFrame(out["sleeves_net_rows"])
    out["cost_breakdown_row"].update(sleeve="A", config="A", primary=True)
    cost_breakdown_df = pd.DataFrame([out["cost_breakdown_row"]])

    out_path = tmp_path / "checkpoint_step3.md"
    result_path = step3.write_checkpoint(sleeves_net_df, cost_breakdown_df, has_multivenue=False, out_path=out_path)
    assert result_path == out_path
    text = out_path.read_text(encoding="utf-8")
    assert "Step 3 checkpoint" in text
    assert "A" in text
    assert "No results/tables/liquidity_*.csv yet" in text


def test_write_checkpoint_handles_empty_inputs(tmp_path):
    out_path = tmp_path / "checkpoint_step3.md"
    step3.write_checkpoint(pd.DataFrame(), pd.DataFrame(), has_multivenue=False, out_path=out_path)
    assert "no configs evaluated" in out_path.read_text(encoding="utf-8")


# ===============================================================================================
# main() -- full wiring, fully hermetic (tmp paths + fake engine + sentinel prices + no logging
# to the real results/runs.csv)
# ===============================================================================================
def _synthetic_model_data(n_months: int = 16) -> pd.DataFrame:
    """Small, self-contained model_data.csv replacement -- enough non-COVID history for
    expanding_z(min_periods=12) to produce real (non-NaN) z-scores for most months, covering
    every column src.lib.sleeves.build_sleeve_{A,B,C} reads."""
    months = pd.period_range("2016-01", periods=n_months, freq="M").astype(str)
    rows = []
    for i, m in enumerate(months):
        pub = pd.Timestamp(f"{m}-01") + pd.Timedelta(days=25)
        rows.append({
            "month": m, "covid_flag": 0,
            "excess_natl": 0.01 * ((i % 5) - 2),
            "longrange_excess_natl": 0.02 * ((i % 4) - 1.5),
            "lr_share_chg": 0.001 * ((i % 3) - 1),
            "hold_luck": 0.5 * ((i % 7) - 3),
            "opsnet_public": pub, "ngcb_public": pub + pd.Timedelta(days=5),
            "tfmsc_live_public": pd.Timestamp(f"{m}-01") + pd.Timedelta(days=1),
            "tfmsc_conservative_public": pub,
        })
    return pd.DataFrame(rows)


def test_main_end_to_end_with_fake_engine_and_tmp_paths(tmp_path, monkeypatch):
    md_path = tmp_path / "model_data.csv"
    _synthetic_model_data().to_csv(md_path, index=False)

    gross_by_month = {}

    def fake_run_trades(trades, legs, prices, cost_model, base_notional=1_000_000.0, sample="dev"):
        for tr in trades:
            gross_by_month.setdefault(tr.signal_month, 0.01)
        return make_fake_run_trades(gross_by_month)(trades, legs, prices, cost_model,
                                                      base_notional=base_notional, sample=sample)

    logged = []
    monkeypatch.setattr(step3, "log_run",
                         lambda *a, **k: (logged.append((a, k)), "fake_id")[1])

    out_dir = tmp_path / "results" / "tables"
    cp_path = tmp_path / "results" / "checkpoint_step3.md"
    result = step3.main(model_data_path=md_path, run_trades_fn=fake_run_trades,
                         prices=SENTINEL_PRICES, output_dir=out_dir, tables_dir=tmp_path / "no_liquidity_here",
                         checkpoint_path=cp_path, log_runs=True)

    assert (out_dir / "sleeves_net.csv").exists()
    assert (out_dir / "cost_breakdown.csv").exists()
    assert cp_path.exists()
    # Fix #3: every src.step2_sleeves.CONFIGS entry is costed now (however many Step 2 defines, not
    # just the old 6 src.lib.sleeves.build_all_sleeves() keys) -- exact equality, not a subset check.
    assert set(result["sleeves_net"]["config"]) == {c["name"] for c in step2_sleeves.CONFIGS}
    assert len(logged) > 0  # log_run was called (and never touched the real results/runs.csv)

    sleeves_net_df = pd.read_csv(out_dir / "sleeves_net.csv")
    assert {"gross", "net", "net_spread2x", "net_impact1"} <= set(sleeves_net_df["cost_variant"])
    # Primary flag now comes straight from step2_sleeves.CONFIGS's own "primary" field, not a
    # separate step3 judgment call -- exactly {"A", "B_live", "C20"}.
    primary_configs = set(sleeves_net_df.loc[sleeves_net_df["primary"], "config"])
    assert primary_configs == {"A", "B_live", "C20"}


# ===============================================================================================
# FIX #1 -- half-spread bug: src.lib.costs.load_half_spreads() falls back to reading a half-spread
# value BY COLUMN POSITION when it can't find a literal "half_spread_bps" column; the real
# data/half_spread.csv has no such column (it has median_eff_half_spread_bps /
# median_quoted_half_spread_bps instead), so that fallback silently read "n_days" (~20) as if it
# were a ~1.3-1.6 bps spread. step3_costs.load_half_spreads() is step3's own corrected loader.
# ===============================================================================================
def test_load_half_spreads_reads_measured_effective_column_by_name_not_position(tmp_path):
    (tmp_path / "half_spread.csv").write_text(
        "symbol,n_days,n_trades,median_eff_half_spread_bps,median_quoted_half_spread_bps,days_used\n"
        "MGM,20,200442,1.2606,1.2995,2018-11-21\n"
        "WYNN,20,219320,1.5896,1.8317,2018-11-21\n",
        encoding="utf-8",
    )
    out = step3.load_half_spreads(tmp_path / "half_spread.csv")
    assert out == pytest.approx({"MGM": 1.2606, "WYNN": 1.5896})
    # The bug this works around would have returned column[1] ("n_days") == 20.0 for both.
    assert out["MGM"] != pytest.approx(20.0) and out["WYNN"] != pytest.approx(20.0)


def test_load_half_spreads_falls_back_to_quoted_when_effective_column_absent(tmp_path):
    (tmp_path / "half_spread.csv").write_text(
        "symbol,median_quoted_half_spread_bps\nMGM,2.5\n", encoding="utf-8"
    )
    assert step3.load_half_spreads(tmp_path / "half_spread.csv") == pytest.approx({"MGM": 2.5})


def test_load_half_spreads_still_accepts_the_originally_documented_schema(tmp_path):
    (tmp_path / "half_spread.csv").write_text(
        "symbol,half_spread_bps\nMGM,3.1\n", encoding="utf-8"
    )
    assert step3.load_half_spreads(tmp_path / "half_spread.csv") == pytest.approx({"MGM": 3.1})


def test_load_half_spreads_empty_dict_when_file_missing(tmp_path):
    assert step3.load_half_spreads(tmp_path / "does_not_exist.csv") == {}


def test_load_half_spreads_raises_on_unrecognized_columns_instead_of_guessing(tmp_path):
    (tmp_path / "half_spread.csv").write_text("symbol,n_days,n_trades\nMGM,20,200442\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no recognizable half-spread column"):
        step3.load_half_spreads(tmp_path / "half_spread.csv")


def test_load_half_spreads_raises_on_implausible_value_instead_of_trusting_it(tmp_path):
    # A plausible-looking column name, but a value no single-name US equity half-spread would be
    # (this is exactly the shape of the original bug: a day/trade count landing in the bps field).
    (tmp_path / "half_spread.csv").write_text(
        "symbol,median_eff_half_spread_bps\nMGM,200442\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="outside the plausible range"):
        step3.load_half_spreads(tmp_path / "half_spread.csv")


def test_default_cost_model_reads_measured_effective_half_spread_from_real_file():
    """Against the REAL data/half_spread.csv (symbol, n_days, n_trades,
    median_eff_half_spread_bps, median_quoted_half_spread_bps, days_used): the primary cost model
    must use the measured ~1.26 / 1.59 bps effective half-spread, not the ~20 (n_days) the old
    load_half_spreads()-by-position bug would have produced."""
    path = DATA / "half_spread.csv"
    if not path.exists():
        pytest.skip("data/half_spread.csv not built yet")
    df = pd.read_csv(path)
    expected = {str(s).upper(): float(v) for s, v in zip(df["symbol"], df["median_eff_half_spread_bps"])}
    cm = step3.default_cost_model()   # no override -- exercises the real file via load_half_spreads()
    for sym, bps in expected.items():
        got = cm.half_spread_bps.get(sym, cm.default_half_spread_bps)
        assert got == pytest.approx(bps), f"{sym}: cost model has {got} bps, file has {bps} bps"
        assert got < 10.0, f"{sym}: {got} bps looks like the old by-position bug (~20 = n_days), not a spread"


# ===============================================================================================
# FIX #2 -- compare_cost_model_vs_walk_the_book()/find_walk_the_book_table() were defined but
# main() never called them, so the HANDOFF "ALSO run the cost-model-vs-walk-the-book comparison"
# requirement was silently skipped even when results/tables/liquidity_*.csv existed.
# ===============================================================================================
def test_build_sigma_adv_lookup_uses_fn_and_tolerates_failures():
    looked_up = step3.build_sigma_adv_lookup(["MGM", "RRR"], object(), pd.Timestamp("2024-01-02"),
                                              sigma_adv_fn=lambda sym: (0.02, 1e8) if sym == "MGM" else (_ for _ in ()).throw(KeyError(sym)))
    assert looked_up["MGM"] == (0.02, 1e8)
    assert looked_up["RRR"][0] != looked_up["RRR"][0]  # nan != nan -- failure -> (nan, nan), no crash


def test_main_reports_cost_model_vs_walk_the_book_when_liquidity_tables_exist(tmp_path, monkeypatch):
    md_path = tmp_path / "model_data.csv"
    _synthetic_model_data().to_csv(md_path, index=False)
    liq_dir = tmp_path / "liq"
    liq_dir.mkdir()
    pd.DataFrame({"symbol": ["MGM", "MGM"], "notional": [1e5, 5e6],
                  "walk_cost_bps": [0.9, 3.5]}).to_csv(liq_dir / "liquidity_walk_the_book.csv", index=False)

    def fake_run_trades(trades, legs, prices, cost_model, base_notional=1_000_000.0, sample="dev"):
        gross = {tr.signal_month: 0.01 for tr in trades}
        return make_fake_run_trades(gross)(trades, legs, prices, cost_model,
                                            base_notional=base_notional, sample=sample)

    monkeypatch.setattr(step3, "log_run", lambda **k: "fake_id")
    out_dir = tmp_path / "out"
    result = step3.main(model_data_path=md_path, run_trades_fn=fake_run_trades, prices=SENTINEL_PRICES,
                         output_dir=out_dir, tables_dir=liq_dir, checkpoint_path=tmp_path / "cp.md",
                         sigma_adv_fn=lambda sym: (SIGMA, ADV))

    assert result["walk_compare"] is not None and len(result["walk_compare"]) == 2
    assert {"symbol", "notional", "model_cost_bps", "measured_cost_bps", "diff_bps"} <= set(result["walk_compare"].columns)
    out_csv = out_dir / "cost_model_vs_walk_the_book.csv"
    assert out_csv.exists()
    on_disk = pd.read_csv(out_csv)
    assert list(on_disk["measured_cost_bps"]) == [0.9, 3.5]

    cp_text = (tmp_path / "cp.md").read_text(encoding="utf-8").lower()
    assert "model_cost_bps" in cp_text or "measured_cost_bps" in cp_text


def test_main_skips_walk_the_book_output_when_no_liquidity_tables(tmp_path, monkeypatch):
    md_path = tmp_path / "model_data.csv"
    _synthetic_model_data().to_csv(md_path, index=False)

    def fake_run_trades(trades, legs, prices, cost_model, base_notional=1_000_000.0, sample="dev"):
        gross = {tr.signal_month: 0.01 for tr in trades}
        return make_fake_run_trades(gross)(trades, legs, prices, cost_model,
                                            base_notional=base_notional, sample=sample)

    monkeypatch.setattr(step3, "log_run", lambda **k: "fake_id")
    out_dir = tmp_path / "out"
    result = step3.main(model_data_path=md_path, run_trades_fn=fake_run_trades, prices=SENTINEL_PRICES,
                         output_dir=out_dir, tables_dir=tmp_path / "no_liquidity_here",
                         checkpoint_path=tmp_path / "cp.md")
    assert result["walk_compare"] is None
    assert not (out_dir / "cost_model_vs_walk_the_book.csv").exists()


# ===============================================================================================
# FIX #3 -- step3 used to iterate only the 6 keys of src.lib.sleeves.build_all_sleeves() and
# hard-code the primary EW(RRR,BYD) dollar hedge for every one of them. Now it iterates every
# src.step2_sleeves.CONFIGS entry via step2_sleeves.build_trades()/build_legs(), so e.g.
# A_spy_beta gets costed with its own SPY beta-neutral hedge, not the primary dollar hedge.
# ===============================================================================================
def test_main_covers_every_step2_config_with_its_own_legs(tmp_path, monkeypatch):
    md_path = tmp_path / "model_data.csv"
    _synthetic_model_data().to_csv(md_path, index=False)

    calls = []

    def fake_run_trades(trades, legs, prices, cost_model, base_notional=1_000_000.0, sample="dev"):
        calls.append(legs)
        gross = {tr.signal_month: 0.01 for tr in trades}
        return make_fake_run_trades(gross)(trades, legs, prices, cost_model,
                                            base_notional=base_notional, sample=sample)

    monkeypatch.setattr(step3, "log_run", lambda **k: "fake_id")
    out_dir = tmp_path / "out"
    result = step3.main(model_data_path=md_path, run_trades_fn=fake_run_trades, prices=SENTINEL_PRICES,
                         output_dir=out_dir, tables_dir=tmp_path / "no_liquidity_here",
                         checkpoint_path=tmp_path / "cp.md")

    expected_names = {c["name"] for c in step2_sleeves.CONFIGS}
    assert set(result["sleeves_net"]["config"]) == expected_names
    assert len(expected_names) > 6  # sanity: this really is more than the old 6-key coverage

    # A_spy_beta must have been run with ITS OWN SPY beta-neutral hedge, not the primary dollar
    # hedge every config used to get regardless of its actual Step 2 spec.
    hedge_shapes = {(tuple(c.hedge), c.hedge_mode) for c in calls}
    assert (("SPY",), "beta") in hedge_shapes
    assert (("RRR", "BYD"), "dollar") in hedge_shapes

    # The *_ex_mgm_bid variants are present and distinct configs from their un-filtered primaries
    # (same trade-count expectation per MGM_BID_NOTE: dev sample predates the 2026 bid window, so
    # their row counts should match the config they're filtering -- just confirm they were costed
    # at all here; step2_sleeves.py's own tests cover the filter's trade-level behavior).
    assert {"A_ex_mgm_bid", "B_live_ex_mgm_bid", "C20_ex_mgm_bid"} <= set(result["sleeves_net"]["config"])


def test_build_all_sleeves_covers_every_step2_config_by_default():
    md = _synthetic_model_data()
    trades_by_key, skip_log = step3.build_all_sleeves(md)
    assert set(trades_by_key) == {c["name"] for c in step2_sleeves.CONFIGS}
    assert skip_log == []


def test_legs_for_key_uses_step2_build_legs_and_falls_back_for_unknown_key():
    config_by_name = {c["name"]: c for c in step2_sleeves.CONFIGS}
    legs_a = step3._legs_for_key("A", config_by_name)
    assert legs_a.hedge == ["RRR", "BYD"] and legs_a.hedge_mode == "dollar"
    legs_spy = step3._legs_for_key("A_spy_beta", config_by_name)
    assert legs_spy.hedge == ["SPY"] and legs_spy.hedge_mode == "beta"
    # A key with no matching step2_sleeves.CONFIGS entry falls back to the HANDOFF primary legs.
    legs_unknown = step3._legs_for_key("not_a_real_config", config_by_name)
    assert legs_unknown.hedge == list(HEDGE_PRIMARY) and legs_unknown.hedge_mode == "dollar"


# ===============================================================================================
# ROUND-3 REVIEW FIXES
# -----------------------------------------------------------------------------------------------
# (a) multi-venue half-spreads: median over development-period, all-venue rows (not "last row
#     wins"); effective beats quoted across files; plausible-range check;
# (b) walk-the-book comparison: extra key columns kept, wide tables labelled, fee-bias columns,
#     sigma/ADV as of each row's date (never "today");
# (c) main(configs=subset) builds only the subset; optional extras never block primary outputs.
# Everything is hermetic: fake engine, synthetic tables, results/runs.csv monkeypatched.
# ===============================================================================================


def _liq_dir(tmp_path, name="liq"):
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def _spreads(d, rows, fname="liquidity_spreads.csv"):
    """Write a liquidity table from a dict of columns; return the folder."""
    pd.DataFrame(rows).to_csv(d / fname, index=False)
    return d


def _mv(d):
    """summarize_multivenue_half_spreads on every liquidity_*.csv in folder `d` -> (table, notes)."""
    return step3.summarize_multivenue_half_spreads(step3.find_liquidity_tables(d))


# ---- (a) aggregation ------------------------------------------------------------------------
def test_multivenue_spread_is_median_of_dev_rows_whatever_the_row_order(tmp_path):
    """The reviewer's table: several rows per name, incl. a 2026 'recent' liquidity-only day. The
    per-name value is the median of the DEVELOPMENT rows, the same forward or reversed."""
    rows = pd.DataFrame({
        "symbol": ["MGM"] * 4 + ["RRR"] * 4,
        "day_type": ["trade", "random", "trade", "recent"] * 2,
        "year": [2019, 2021, 2023, 2026] * 2,
        "eff_half_spread_bps": [1.0, 1.2, 1.4, 9.0, 3.0, 3.5, 4.0, 0.5],
    })
    fwd, rev = _liq_dir(tmp_path, "fwd"), _liq_dir(tmp_path, "rev")
    rows.to_csv(fwd / "liquidity_spreads.csv", index=False)
    rows.iloc[::-1].to_csv(rev / "liquidity_spreads.csv", index=False)
    for d in (fwd, rev):
        assert step3.load_multivenue_half_spreads(step3.find_liquidity_tables(d)) == pytest.approx(
            {"MGM": 1.2, "RRR": 3.5})        # the 2026 rows (9.0 and 0.5) are not in the median


def test_multivenue_spread_does_not_depend_on_the_order_of_the_paths_argument(tmp_path):
    d = _liq_dir(tmp_path)
    _spreads(d, {"symbol": ["MGM", "WYNN"], "eff_half_spread_bps": [0.9, 1.1]}, "liquidity_a.csv")
    _spreads(d, {"symbol": ["MGM", "WYNN"], "quoted_half_spread_bps": [5.0, 6.0]}, "liquidity_b.csv")
    paths = step3.find_liquidity_tables(d)
    assert step3.load_multivenue_half_spreads(paths) == step3.load_multivenue_half_spreads(paths[::-1])


def test_multivenue_uses_only_development_rows_by_year_date_and_day_type(tmp_path):
    # year column: 2025/2026 rows (holdout / current snapshot) carry absurd values that must not leak in
    d = _liq_dir(tmp_path, "by_year")
    _spreads(d, {"symbol": ["MGM"] * 5, "year": [2018, 2022, 2024, 2025, 2026],
                 "eff_half_spread_bps": [1.0, 2.0, 3.0, 40.0, 45.0]})
    assert _mv(d)[0].set_index("symbol").loc["MGM", "half_spread_bps"] == pytest.approx(2.0)
    # date column, incl. a timezone-aware stamp and the exact dev boundary
    d = _liq_dir(tmp_path, "by_date")
    _spreads(d, {"symbol": ["WYNN"] * 4,
                 "date": ["2019-03-08", "2024-12-31", "2025-01-02", "2026-07-15T09:30:00-04:00"],
                 "eff_half_spread_bps": [1.0, 3.0, 40.0, 45.0]})
    assert _mv(d)[0].set_index("symbol").loc["WYNN", "half_spread_bps"] == pytest.approx(2.0)
    # day_type alone ('current_snapshot' is the study's 2026 liquidity-only label)
    d = _liq_dir(tmp_path, "by_daytype")
    _spreads(d, {"symbol": ["RRR"] * 3, "day_type": ["entry", "exit", "current_snapshot"],
                 "eff_half_spread_bps": [3.0, 5.0, 40.0]})
    assert _mv(d)[0].set_index("symbol").loc["RRR", "half_spread_bps"] == pytest.approx(4.0)


def test_multivenue_dev_filter_matches_the_real_sample_plan_layout(tmp_path):
    """data/liquidity/sample_plan.csv is date, day_type (entry|exit|random_dev|current_snapshot),
    reason, year -- the study's own sample. Its 2025 holdout days and 20 snapshot days must go."""
    plan = pd.DataFrame({"date": ["2018-06-01", "2019-07-02", "2025-03-03", "2026-07-07"],
                         "day_type": ["entry", "exit", "exit", "current_snapshot"],
                         "year": [2018, 2019, 2025, 2026]})
    plan["symbol"] = "BYD"
    plan["eff_half_spread_bps"] = [2.0, 4.0, 30.0, 35.0]
    d = _spreads(_liq_dir(tmp_path), plan.to_dict("list"))
    table, notes = _mv(d)
    assert table.loc[0, "half_spread_bps"] == pytest.approx(3.0) and table.loc[0, "n_values"] == 2
    assert "2 of 4 rows kept" in notes[0]


def test_multivenue_effective_beats_quoted_across_files_in_either_name_order(tmp_path):
    for i, (eff_name, quo_name) in enumerate((("liquidity_a_effective.csv", "liquidity_z_quoted.csv"),
                                              ("liquidity_z_effective.csv", "liquidity_a_quoted.csv"))):
        d = _liq_dir(tmp_path, f"order{i}")
        _spreads(d, {"symbol": ["MGM", "WYNN"], "eff_half_spread_bps": [0.9, 1.1]}, eff_name)
        _spreads(d, {"symbol": ["MGM", "WYNN", "RRR"], "quoted_half_spread_bps_0930": [6.0, 7.5, 4.0]}, quo_name)
        table = _mv(d)[0].set_index("symbol")
        assert table.loc["MGM", "half_spread_bps"] == pytest.approx(0.9) and table.loc["MGM", "kind"] == "effective"
        assert table.loc["WYNN", "half_spread_bps"] == pytest.approx(1.1) and table.loc["WYNN", "kind"] == "effective"
        # RRR has no effective value anywhere -> the quoted one is used, and labelled as a fallback
        assert table.loc["RRR", "half_spread_bps"] == pytest.approx(4.0) and table.loc["RRR", "kind"] == "quoted"
        assert step3.load_multivenue_half_spreads(step3.find_liquidity_tables(d))["MGM"] == pytest.approx(0.9)


def test_multivenue_quoted_columns_are_pooled_and_statistic_columns_ignored(tmp_path):
    d = _liq_dir(tmp_path)
    _spreads(d, {"symbol": ["MGM", "MGM", "WYNN"], "year": [2019, 2020, 2019],
                 "quoted_half_spread_bps_0930": [2.0, 2.2, 3.0],
                 "quoted_half_spread_bps_1559": [1.0, 1.4, 2.0],
                 "quoted_half_spread_bps_0930_p90": [50.0] * 3,      # a statistic about the column above
                 "quoted_half_spread_bps_std": [99.0] * 3,
                 "quoted_half_spread_bps_xnas_only": [30.0] * 3})    # one venue, not the all-venue NBBO
    table = _mv(d)[0].set_index("symbol")
    assert table.loc["MGM", "half_spread_bps"] == pytest.approx(1.7)     # median of 2.0, 2.2, 1.0, 1.4
    assert table.loc["WYNN", "half_spread_bps"] == pytest.approx(2.5)
    assert set(table["kind"]) == {"quoted"} and table.loc["MGM", "n_values"] == 4


def test_multivenue_unlabelled_half_spread_column_ranks_between_effective_and_quoted(tmp_path):
    nan = float("nan")
    d = _spreads(_liq_dir(tmp_path), {"symbol": ["MGM", "WYNN", "RRR"],
                                      "eff_half_spread_bps": [0.8, nan, nan],
                                      "half_spread_bps": [1.5, 2.0, nan],
                                      "quoted_half_spread_bps": [9.0, 9.0, 4.0]})
    table = _mv(d)[0].set_index("symbol")
    assert table["kind"].to_dict() == {"MGM": "effective", "WYNN": "generic", "RRR": "quoted"}
    assert table["half_spread_bps"].to_dict() == pytest.approx({"MGM": 0.8, "WYNN": 2.0, "RRR": 4.0})


def test_multivenue_scope_column_keeps_only_all_venue_rows(tmp_path):
    d = _liq_dir(tmp_path)
    _spreads(d, {"symbol": ["MGM"] * 4 + ["WYNN"],
                 "scope": ["all_venues", "xnas_only", "xnys_only", "NBBO", "consolidated"],
                 "eff_half_spread_bps": [1.0, 20.0, 25.0, 2.0, 1.8]})
    table = _mv(d)[0].set_index("symbol")
    assert table.loc["MGM", "half_spread_bps"] == pytest.approx(1.5)     # median of 1.0 and 2.0 only
    assert table.loc["WYNN", "half_spread_bps"] == pytest.approx(1.8)


def test_multivenue_table_with_no_all_venue_rows_is_skipped_with_a_note(tmp_path):
    d = _liq_dir(tmp_path)
    _spreads(d, {"symbol": ["MGM", "MGM"], "venue": ["XNAS", "XNYS"], "eff_half_spread_bps": [1.0, 2.0]})
    table, notes = _mv(d)
    assert table.empty and "no all-venue rows" in notes[0]
    base = step3.default_cost_model(half_spreads={})
    assert step3.build_multivenue_cost_model(base, tables_dir=d) is None


def test_multivenue_drops_bad_rows_but_not_good_ones(tmp_path):
    d = _liq_dir(tmp_path)
    _spreads(d, {"symbol": ["MGM", "mgm", " MGM ", None, "", "WYNN", "WYNN"],
                 "eff_half_spread_bps": [1.0, 3.0, -0.4, 7.0, 7.0, 0.0, "n/a"]})   # crossed, blank, locked, text
    table = _mv(d)[0].set_index("symbol")
    assert list(table.index) == ["MGM"]                       # WYNN has no valid value; blank symbols never become 'NAN'
    assert table.loc["MGM", "half_spread_bps"] == pytest.approx(2.0) and table.loc["MGM", "n_values"] == 2


@pytest.mark.parametrize("bad", [0.0099, 50.01, 200442.0])
def test_multivenue_implausible_per_name_value_is_refused_like_load_half_spreads(tmp_path, bad):
    d = _spreads(_liq_dir(tmp_path), {"symbol": ["MGM", "WYNN"], "eff_half_spread_bps": [bad, 1.5]})
    with pytest.raises(ValueError, match="plausible range"):
        step3.load_multivenue_half_spreads(step3.find_liquidity_tables(d))
    with pytest.raises(ValueError, match="MGM"):
        step3.build_multivenue_cost_model(step3.default_cost_model(half_spreads={}), tables_dir=d)


@pytest.mark.parametrize("ok", [0.01, 1.0, 50.0])
def test_multivenue_range_boundaries_are_inclusive(tmp_path, ok):
    d = _spreads(_liq_dir(tmp_path), {"symbol": ["MGM"], "eff_half_spread_bps": [ok]})
    assert step3.load_multivenue_half_spreads(step3.find_liquidity_tables(d)) == pytest.approx({"MGM": ok})


def test_multivenue_one_wild_row_does_not_poison_a_sane_median(tmp_path):
    """The range check is on the per-name aggregate (what the cost model would use), so a single
    odd day among many does not reject the whole variant."""
    d = _spreads(_liq_dir(tmp_path), {"symbol": ["MGM"] * 5, "eff_half_spread_bps": [1.0, 1.1, 1.2, 1.3, 400.0]})
    assert step3.load_multivenue_half_spreads(step3.find_liquidity_tables(d)) == pytest.approx({"MGM": 1.2})


def test_multivenue_unreadable_and_empty_tables_are_skipped_with_notes(tmp_path):
    d = _liq_dir(tmp_path)
    (d / "liquidity_empty.csv").write_text("")
    (d / "liquidity_header_only.csv").write_text("symbol,eff_half_spread_bps\n")
    (d / "liquidity_depth.csv").write_text("symbol,depth_usd_5bps\nMGM,1000000\n")      # not a spread table
    (d / "liquidity_ok.csv").write_text("symbol,eff_half_spread_bps\nMGM,1.5\n")
    table, notes = _mv(d)
    assert table["symbol"].tolist() == ["MGM"] and table.loc[0, "files"] == "liquidity_ok.csv"
    assert any("liquidity_empty.csv: skipped" in n for n in notes)


def test_multivenue_note_says_when_the_table_cannot_be_restricted_to_the_dev_period(tmp_path):
    d = _spreads(_liq_dir(tmp_path), {"symbol": ["MGM"], "eff_half_spread_bps": [1.5]})
    assert "NO year/date/day_type column" in _mv(d)[1][0]


@pytest.mark.parametrize("name, tier", [
    ("eff_half_spread_bps", "effective"), ("median_eff_half_spread_bps", "effective"),
    ("Effective_Half_Spread_BPS", "effective"), ("measured_effective_half_spread_bps", "effective"),
    ("quoted_half_spread_bps_0930", "quoted"), ("quote_half_spread_bps", "quoted"),
    ("half_spread_bps", "generic"), ("nbbo_half_spread_bps", "generic"),
    ("eff_half_spread_bps_p90", None), ("eff_half_spread_bps_std", None), ("n_half_spread_bps", None),
    ("eff_half_spread_bps_xnas_only", None), ("quoted_minus_eff_half_spread_bps", None),
    ("model_half_spread_bps", None), ("eff_spread_bps", None), ("eff_half_spread_pct", None),
    ("depth_usd_5bps", None), ("symbol", None)])
def test_spread_column_tier_recognition(name, tier):
    assert step3._spread_column_tier(name) == tier


@pytest.mark.parametrize("label, kind", [
    ("all_venues", "multi"), ("ALL", "multi"), ("NBBO", "multi"), ("consolidated", "multi"),
    ("multi_venue", "multi"), ("xnas_only", "single"), ("XNYS", "single"), ("nasdaq", "single"),
    ("lit", "unknown"), ("", "unknown")])
def test_venue_scope_kind(label, kind):
    assert step3._venue_scope_kind(label) == kind


def test_build_multivenue_cost_model_merges_the_dev_median_into_base_and_leaves_base_alone(tmp_path):
    base = step3.default_cost_model(half_spreads={"MGM": 3.0, "RRR": 2.1, "BYD": 2.4})
    d = _spreads(_liq_dir(tmp_path), {"symbol": ["MGM", "MGM", "MGM", "WYNN"], "year": [2019, 2020, 2026, 2019],
                                      "eff_half_spread_bps": [1.0, 1.4, 99.0, 1.6]})
    mv = step3.build_multivenue_cost_model(base, tables_dir=d)
    assert mv.half_spread_bps == pytest.approx({"MGM": 1.2, "WYNN": 1.6, "RRR": 2.1, "BYD": 2.4})
    assert base.half_spread_bps == {"MGM": 3.0, "RRR": 2.1, "BYD": 2.4}      # primary untouched


# ---- main(): hermetic runner ----------------------------------------------------------------
def _hermetic_main(tmp_path, monkeypatch, tables_dir, trades_by_key=None, **main_kwargs):
    """Run step3.main() with NO real data: patched model-data loader, trade builder and
    half-spread file; fake engine; sentinel prices (unless given); outputs under tmp_path.
    Returns (result, logged_run_kwargs)."""
    if trades_by_key is None:
        months = ["2016-01", "2016-02", "2016-03", "2016-04"]
        trades_by_key = {"A": [make_trade("A", m, w) for m, w in zip(months, [2.0, -1.0, 1.5, -0.5])],
                         "C5": [make_trade("C", m, w) for m, w in zip(months, [1.0, 1.0, -1.0, -2.0])]}
    gross = {t.signal_month: 0.01 + 0.004 * i for i, t in enumerate(trades_by_key["A"])}
    monkeypatch.setattr(step3, "load_model_data", lambda p=None: pd.DataFrame())
    monkeypatch.setattr(step3, "build_all_sleeves", lambda md: (trades_by_key, []))
    monkeypatch.setattr(step3, "load_half_spreads", lambda *a, **k: {"MGM": 1.26, "WYNN": 1.59})
    logged = []
    monkeypatch.setattr(step3, "log_run", lambda **k: (logged.append(k), "id")[1])
    main_kwargs.setdefault("prices", SENTINEL_PRICES)
    out_dir = main_kwargs.pop("output_dir", tmp_path / "out")
    cp = main_kwargs.pop("checkpoint_path", tmp_path / "cp.md")
    res = step3.main(run_trades_fn=make_fake_run_trades(gross), output_dir=out_dir, tables_dir=tables_dir,
                     checkpoint_path=cp, **main_kwargs)
    return res, logged


def test_main_survives_an_implausible_multivenue_table_and_says_why(tmp_path, monkeypatch):
    clean, _ = _hermetic_main(tmp_path / "clean", monkeypatch, tmp_path / "none")
    liq = _spreads(_liq_dir(tmp_path), {"symbol": ["MGM"], "eff_half_spread_bps": [200442.0]})
    with pytest.warns(UserWarning, match="multi-venue half-spread variant NOT run"):
        res, logged = _hermetic_main(tmp_path / "bad", monkeypatch, liq)
    assert "net_multivenue" not in set(res["sleeves_net"]["cost_variant"])
    assert res["multivenue_spreads"] is None and "plausible range" in res["multivenue_error"]
    pd.testing.assert_frame_equal(clean["sleeves_net"], res["sleeves_net"])           # primary outputs unchanged
    pd.testing.assert_frame_equal(clean["cost_breakdown"], res["cost_breakdown"])
    cp = (tmp_path / "bad" / "cp.md").read_text(encoding="utf-8")
    assert "multi-venue variant was NOT run" in cp and "plausible range" in cp
    assert not any(k["params"]["cost_variant"] == "net_multivenue" for k in logged)


def test_main_writes_multivenue_table_checkpoint_and_run_log_with_labels(tmp_path, monkeypatch):
    liq = _liq_dir(tmp_path)
    _spreads(liq, {"symbol": ["MGM", "WYNN"], "year": [2019, 2019], "eff_half_spread_bps": [0.9, 1.1]}, "liquidity_effective.csv")
    _spreads(liq, {"symbol": ["MGM", "RRR"], "quoted_half_spread_bps_0930": [6.0, 4.0]}, "liquidity_quoted.csv")
    res, logged = _hermetic_main(tmp_path, monkeypatch, liq)
    table = res["multivenue_spreads"].set_index("symbol")
    assert table.loc["MGM", "half_spread_bps"] == pytest.approx(0.9) and table.loc["MGM", "kind"] == "effective"
    assert table.loc["RRR", "half_spread_bps"] == pytest.approx(4.0) and table.loc["RRR", "kind"] == "quoted"
    assert table.loc["MGM", "primary_bps"] == pytest.approx(1.26)       # what the primary model used for MGM
    assert table.loc["RRR", "primary_bps"] == pytest.approx(3.0)        # ... and the 3 bp default for RRR
    on_disk = pd.read_csv(tmp_path / "out" / "step3_multivenue_half_spreads.csv")
    assert set(on_disk["symbol"]) == {"MGM", "WYNN", "RRR"}
    cp = (tmp_path / "cp.md").read_text(encoding="utf-8")
    assert "quoted (fallback)" in cp and "effective" in cp and "net_multivenue" in cp
    # runs.csv rows: the multi-venue row says which spreads it used; no other row carries them
    mv_logs = [k for k in logged if k["params"]["cost_variant"] == "net_multivenue"]
    assert len(mv_logs) == 2 and all(k["primary"] is False for k in mv_logs)
    assert mv_logs[0]["params"]["half_spread_bps"]["MGM"] == pytest.approx(0.9)
    assert "RRR 4.00 (quoted fallback)" in mv_logs[0]["notes"]
    assert all("half_spread_bps" not in k["params"] for k in logged if k["params"]["cost_variant"] != "net_multivenue")
    # the fake engine costs MGM, whose multi-venue half-spread (0.9) is tighter than the primary's (1.26)
    sn = res["sleeves_net"]
    for cfg in ("A", "C5"):
        mean_trade = sn[sn["config"] == cfg].set_index("cost_variant")["mean_trade"]
        assert mean_trade["net_multivenue"] > mean_trade["net"]


def test_main_output_files_never_look_like_liquidity_tables_so_reruns_are_stable(tmp_path, monkeypatch):
    liq = _liq_dir(tmp_path)
    _spreads(liq, {"symbol": ["MGM", "WYNN"], "eff_half_spread_bps": [0.9, 1.1]})
    pd.DataFrame({"symbol": ["MGM"], "notional": [1e6], "walk_cost_bps": [3.0]}).to_csv(liq / "liquidity_walk.csv", index=False)
    before = [p.name for p in step3.find_liquidity_tables(liq)]
    # write this script's outputs INTO the liquidity folder, twice
    first, _ = _hermetic_main(tmp_path, monkeypatch, liq, output_dir=liq, sigma_adv_fn=lambda s: (SIGMA, ADV))
    assert [p.name for p in step3.find_liquidity_tables(liq)] == before
    assert (liq / "step3_multivenue_half_spreads.csv").exists() and (liq / "cost_model_vs_walk_the_book.csv").exists()
    second, _ = _hermetic_main(tmp_path, monkeypatch, liq, output_dir=liq, sigma_adv_fn=lambda s: (SIGMA, ADV))
    pd.testing.assert_frame_equal(first["sleeves_net"], second["sleeves_net"])
    pd.testing.assert_frame_equal(first["walk_compare"], second["walk_compare"])


def test_main_reports_liquidity_tables_without_a_usable_spread_column(tmp_path, monkeypatch):
    liq = _liq_dir(tmp_path)
    pd.DataFrame({"symbol": ["MGM"], "depth_usd_5bps": [1e6]}).to_csv(liq / "liquidity_depth.csv", index=False)
    res, _ = _hermetic_main(tmp_path, monkeypatch, liq)
    cp = (tmp_path / "cp.md").read_text(encoding="utf-8")
    assert "liquidity_depth.csv" in cp and "none has a usable multi-venue half-spread column" in cp
    assert "No results/tables/liquidity_*.csv yet" not in cp                 # the tables DO exist; do not claim otherwise
    assert res["multivenue_spreads"] is None and res["walk_compare"] is None


# ---- (b) walk-the-book ----------------------------------------------------------------------
def test_walk_compare_keeps_extra_key_columns_and_never_overwrites_its_own():
    walk = pd.DataFrame({"symbol": ["MGM", "MGM"], "notional": [1e6, 1e6], "scope": ["all_venues", "xnas_only"],
                         "year": [2021, 2021], "diff_bps": ["theirs", "theirs"], "measured_cost_bps": [2.0, 6.0]})
    cm = step3.default_cost_model(half_spreads={"MGM": 1.5})
    out = step3.compare_cost_model_vs_walk_the_book(cm, walk, {"MGM": (SIGMA, ADV)})
    assert list(out["scope"]) == ["all_venues", "xnas_only"] and list(out["year"]) == [2021, 2021]
    assert list(out["src_diff_bps"]) == ["theirs", "theirs"]                  # their column renamed, ours intact
    assert (out["diff_bps"] == out["model_cost_bps"] - out["measured_cost_bps"]).all()
    assert list(out.columns[:6]) == ["symbol", "notional", "scope", "year", "src_diff_bps", "model_cost_bps"]


def test_walk_compare_has_like_for_like_ex_fee_columns():
    cm = step3.default_cost_model(half_spreads={"MGM": 1.5})
    walk = pd.DataFrame({"symbol": ["MGM"], "notional": [1e6], "measured_cost_bps": [4.0]})
    out = step3.compare_cost_model_vs_walk_the_book(cm, walk, {"MGM": (SIGMA, ADV)})
    r = out.iloc[0]
    assert r["model_cost_ex_fee_bps"] == pytest.approx(r["model_cost_bps"] - 1.0)            # the 1 bp fee
    assert r["diff_ex_fee_bps"] == pytest.approx(r["diff_bps"] - 1.0)
    assert r["model_cost_ex_fee_bps"] == pytest.approx(1.5 + 0.7 * SIGMA * math.sqrt(1e6 / ADV) * 1e4)
    assert r["sigma_daily"] == SIGMA and r["adv_dollars"] == ADV


def test_walk_compare_skips_rows_it_cannot_compare():
    cm = step3.default_cost_model(half_spreads={})
    walk = pd.DataFrame({"symbol": ["MGM", "MGM", "MGM"], "notional": [1e6, float("nan"), 2e6],
                         "measured_cost_bps": [3.0, 3.0, float("nan")]})
    assert len(step3.compare_cost_model_vs_walk_the_book(cm, walk, {})) == 1
    empty = step3.compare_cost_model_vs_walk_the_book(cm, walk.iloc[0:0], {})
    assert len(empty) == 0 and "model_cost_bps" in empty.columns


def test_walk_compare_reads_sigma_adv_as_of_each_rows_own_date_then_year_then_fallback():
    seen = []

    def at(sym, when):
        seen.append((sym, when))
        return (0.01 * when.year / 2000, 1e8)             # sigma depends on the date asked for

    cm = step3.default_cost_model(half_spreads={"MGM": 1.5})
    walk = pd.DataFrame({
        "symbol": ["MGM"] * 4, "notional": [1e6] * 4,
        "date": ["2019-03-08", None, None, None], "year": [2019, 2021, 2026, None],
        "measured_cost_bps": [3.0] * 4})
    out = step3.compare_cost_model_vs_walk_the_book(cm, walk, {"MGM": (0.5, 1e8)}, sigma_adv_at=at)
    assert seen == [("MGM", pd.Timestamp("2019-03-08")), ("MGM", pd.Timestamp("2021-07-01")),
                    ("MGM", pd.Timestamp("2026-07-01"))]                      # one lookup per distinct (name, date)
    assert list(out["sigma_daily"].iloc[:3]) == pytest.approx([0.01 * 2019 / 2000, 0.01 * 2021 / 2000, 0.01 * 2026 / 2000])
    assert out["sigma_daily"].iloc[3] == 0.5 and pd.isna(out["sigma_adv_asof"].iloc[3])   # neither date nor year: fallback dict
    assert out["sigma_adv_asof"].iloc[0] == pd.Timestamp("2019-03-08")


class RecordingPrices:
    """Stand-in PriceStore that only records the dates sigma_adv() is asked about."""

    def __init__(self):
        self.asked = []

    def sigma_adv(self, sym, d, lookback=60):
        self.asked.append((sym, pd.Timestamp(d)))
        return (SIGMA, ADV)


def _walk_table(d, rows, fname="liquidity_walk_the_book.csv"):
    pd.DataFrame(rows).to_csv(d / fname, index=False)
    return d


def test_main_walk_compare_defaults_to_the_end_of_the_dev_sample_never_today(tmp_path, monkeypatch):
    liq = _walk_table(_liq_dir(tmp_path), {"symbol": ["MGM", "WYNN"], "notional": [1e6, 1e6], "walk_cost_bps": [3.0, 4.0]})
    prices = RecordingPrices()
    res, _ = _hermetic_main(tmp_path, monkeypatch, liq, prices=prices)
    assert prices.asked and {d for _s, d in prices.asked} == {pd.Timestamp(DEV_END)}
    assert pd.Timestamp.today().normalize() > pd.Timestamp(DEV_END)       # i.e. NOT today's date
    assert len(res["walk_compare"]) == 2
    cp = (tmp_path / "cp.md").read_text(encoding="utf-8")
    assert "never today" in cp and DEV_END in cp


def test_main_walk_compare_uses_each_rows_year_and_date(tmp_path, monkeypatch):
    liq = _walk_table(_liq_dir(tmp_path), {"symbol": ["MGM", "MGM", "MGM"], "notional": [1e6] * 3,
                                           "year": [2019, 2024, 2026], "walk_cost_bps": [3.0, 3.5, 2.0]})
    prices = RecordingPrices()
    res, _ = _hermetic_main(tmp_path, monkeypatch, liq, prices=prices)
    asked = {d for _s, d in prices.asked}
    july = {pd.Timestamp("2019-07-01"), pd.Timestamp("2024-07-01"), pd.Timestamp("2026-07-01")}
    assert july <= asked and asked <= july | {pd.Timestamp(DEV_END)}
    assert list(res["walk_compare"]["sigma_adv_asof"]) == sorted(july)
    liq2 = _walk_table(_liq_dir(tmp_path, "liq2"), {"symbol": ["MGM", "MGM"], "notional": [1e6] * 2,
                                                    "date": ["2018-06-01", "2023-05-02"], "walk_cost_bps": [3.0, 3.5]})
    prices2 = RecordingPrices()
    res2, _ = _hermetic_main(tmp_path / "second", monkeypatch, liq2, prices=prices2)
    assert {pd.Timestamp("2018-06-01"), pd.Timestamp("2023-05-02")} <= {d for _s, d in prices2.asked}
    assert list(res2["walk_compare"]["sigma_adv_asof"]) == [pd.Timestamp("2018-06-01"), pd.Timestamp("2023-05-02")]


def test_main_walk_compare_explicit_reference_date_applies_to_every_row(tmp_path, monkeypatch):
    liq = _walk_table(_liq_dir(tmp_path), {"symbol": ["MGM", "MGM"], "notional": [1e6] * 2,
                                           "year": [2019, 2024], "walk_cost_bps": [3.0, 3.5]})
    prices = RecordingPrices()
    res, _ = _hermetic_main(tmp_path, monkeypatch, liq, prices=prices, walk_compare_reference_date="2021-06-30")
    assert {d for _s, d in prices.asked} == {pd.Timestamp("2021-06-30")}
    assert res["walk_compare"]["sigma_adv_asof"].isna().all()


def test_main_walk_compare_accepts_one_or_two_argument_sigma_adv_functions(tmp_path, monkeypatch):
    liq = _walk_table(_liq_dir(tmp_path), {"symbol": ["MGM", "MGM"], "notional": [1e6] * 2,
                                           "year": [2019, 2024], "walk_cost_bps": [3.0, 3.5]})
    one, _ = _hermetic_main(tmp_path / "one", monkeypatch, liq, sigma_adv_fn=lambda s: (0.03, 1e8))
    two, _ = _hermetic_main(tmp_path / "two", monkeypatch, liq, sigma_adv_fn=lambda s, d: (0.01 * (d.year - 2000), 1e8))
    assert list(one["walk_compare"]["sigma_daily"]) == [0.03, 0.03]
    assert list(two["walk_compare"]["sigma_daily"]) == pytest.approx([0.19, 0.24])


def test_main_walk_compare_counts_rows_without_sigma_adv(tmp_path, monkeypatch):
    liq = _walk_table(_liq_dir(tmp_path), {"symbol": ["MGM", "RRR"], "notional": [1e6] * 2, "walk_cost_bps": [3.0, 3.5]})

    def partial(sym):
        if sym == "RRR":
            raise KeyError(sym)
        return (SIGMA, ADV)

    res, _ = _hermetic_main(tmp_path, monkeypatch, liq, sigma_adv_fn=partial)
    assert res["walk_compare"]["sigma_daily"].isna().tolist() == [False, True]
    assert "1 of 2 rows had no sigma/ADV" in (tmp_path / "cp.md").read_text(encoding="utf-8")


def test_checkpoint_states_the_fee_bias_and_summarizes_big_comparisons(tmp_path, monkeypatch):
    rows = [{"symbol": s, "notional": n, "scope": sc, "year": y, "day_type": "entry" if y < 2026 else "current_snapshot",
             "walk_cost_bps": 1.0 + n / 1e6 + (0 if sc == "all_venues" else 2.0)}
            for s in ("MGM", "WYNN", "RRR", "BYD") for n in (1e5, 2.5e5, 5e5, 1e6, 2e6, 5e6)
            for sc in ("all_venues", "xnas_only", "xnys_only") for y in range(2018, 2027)]
    liq = _walk_table(_liq_dir(tmp_path), rows)
    res, _ = _hermetic_main(tmp_path, monkeypatch, liq, sigma_adv_fn=lambda s, d: (SIGMA, ADV))
    assert len(res["walk_compare"]) == len(rows) == 648
    cp = (tmp_path / "cp.md").read_text(encoding="utf-8")
    assert len(cp.splitlines()) < 200                                          # medians per group, not 648 rows
    low = cp.lower()
    assert "includes the 1 bp fee" in low and "diff_ex_fee_bps" in low and "no fee" in low
    assert "cost_model_vs_walk_the_book.csv" in cp
    summary = step3.summarize_walk_compare(res["walk_compare"])
    assert len(summary) == 4 * 6 * 3 and set(summary["n_rows"]) == {7}         # 7 dev years (2018-2024) behind every line
    assert {"scope", "n_rows", "diff_ex_fee_bps"} <= set(summary.columns)


def test_summarize_walk_compare_has_no_all_rows_fallback_when_none_is_dev_period():
    """FX-E5 / D40: a table whose rows are all 2025-26 has NO development check -- the old 'all rows' fallback
    pooled holdout-period days into the checkpoint's development cost-model comparison."""
    df = pd.DataFrame({"symbol": ["MGM", "MGM"], "notional": [1e6, 1e6], "year": [2026, 2026],
                       "model_cost_bps": [5.0, 7.0], "measured_cost_bps": [2.0, 4.0], "diff_bps": [3.0, 3.0],
                       "diff_ex_fee_bps": [2.0, 2.0]})
    assert step3.summarize_walk_compare(df).empty
    dev = df.assign(year=[2019, 2026])
    out = step3.summarize_walk_compare(dev)
    assert out.loc[0, "n_rows"] == 1 and out.loc[0, "model_cost_bps"] == pytest.approx(5.0)
    assert step3.summarize_walk_compare(df.iloc[0:0]).empty


def test_dev_mask_reads_the_liquidity_studys_group_columns():
    g = pd.DataFrame({"group_type": ["all_dev", "year", "year", "day_type", "post_dev", "year"],
                      "group": ["2018-2024", "2024", "2025", "current_snapshot", "2025-2026", "2026"]})
    assert step3._dev_mask(g).tolist() == [True, True, False, False, False, False]
    assert step3._dev_mask(pd.DataFrame({"period": ["dev", "post_dev"]})).tolist() == [True, False]


def test_walk_table_long_format_keeps_context_and_ignores_model_and_statistic_columns(tmp_path):
    d = _walk_table(_liq_dir(tmp_path), {
        "Symbol": ["MGM", "MGM"], "Year": [2019, 2026], "Day_Type": ["entry", "current_snapshot"],
        "Venue_Scope": ["all_venues", "xnas_only"], "Order_USD": [1e6, 1e6],
        "walk_cost_bps": [2.0, 6.0], "walk_cost_bps_p90": [50.0, 60.0], "model_minus_walk_bps": [9.0, 9.0],
        "frac_book_exhausted": [0.1, 0.2]})
    walk = step3.find_walk_the_book_table(d)
    assert list(walk["measured_cost_bps"]) == [2.0, 6.0]                      # walk_cost_bps only, not _p90 / model_minus_walk
    assert list(walk.columns[:2]) == ["symbol", "notional"] and walk.columns[-1] == "measured_cost_bps"
    assert {"year", "day_type", "venue_scope", "frac_book_exhausted"} <= set(walk.columns)


def test_walk_table_wide_format_becomes_labelled_rows_not_a_silent_first_column(tmp_path):
    d = _walk_table(_liq_dir(tmp_path), {
        "symbol": ["MGM", "RRR"], "notional": [1e6, 2e6], "year": [2021, 2022],
        "walk_cost_bps_xnas_only": [6.0, 11.0], "walk_cost_bps_all_venues": [2.0, 9.0]})
    walk = step3.find_walk_the_book_table(d)
    assert len(walk) == 4
    got = {(r.symbol, r.cost_basis): r.measured_cost_bps for r in walk.itertuples()}
    assert got == {("MGM", "walk_cost_bps_xnas_only"): 6.0, ("MGM", "walk_cost_bps_all_venues"): 2.0,
                   ("RRR", "walk_cost_bps_xnas_only"): 11.0, ("RRR", "walk_cost_bps_all_venues"): 9.0}
    assert list(walk["symbol"]) == ["MGM", "MGM", "RRR", "RRR"]               # rows of one input row stay together
    cm = step3.default_cost_model(half_spreads={"MGM": 1.5})
    cmp_df = step3.compare_cost_model_vs_walk_the_book(cm, walk, {"MGM": (SIGMA, ADV), "RRR": (SIGMA, ADV)})
    assert "cost_basis" in cmp_df.columns and len(cmp_df) == 4


def test_walk_table_detection_prefers_walk_named_file_and_needs_notional_and_cost(tmp_path):
    d = _liq_dir(tmp_path)
    pd.DataFrame({"symbol": ["MGM"], "notional": [1e6], "walk_cost_bps": [99.0]}).to_csv(d / "liquidity_cost_model_check.csv", index=False)
    pd.DataFrame({"symbol": ["MGM"], "notional": [1e6], "walk_cost_bps": [5.0]}).to_csv(d / "liquidity_walk_the_book.csv", index=False)
    assert list(step3.find_walk_the_book_table(d)["measured_cost_bps"]) == [5.0]
    nothing = _liq_dir(tmp_path, "nothing")
    pd.DataFrame({"symbol": ["MGM"], "walk_cost_bps": [5.0]}).to_csv(nothing / "liquidity_a.csv", index=False)          # no notional
    pd.DataFrame({"symbol": ["MGM"], "notional": [1e6], "model_cost_bps": [5.0]}).to_csv(nothing / "liquidity_b.csv", index=False)  # no measured cost
    pd.DataFrame({"symbol": ["MGM"], "notional": [1e6], "walk_cost_bps": [float("nan")]}).to_csv(nothing / "liquidity_c.csv", index=False)  # nothing measured
    assert step3.find_walk_the_book_table(nothing) is None


def test_main_survives_a_broken_walk_table_and_still_writes_primary_outputs(tmp_path, monkeypatch):
    liq = _walk_table(_liq_dir(tmp_path), {"symbol": ["MGM"], "notional": [1e6], "walk_cost_bps": [3.0]})

    def boom(*a, **k):
        raise RuntimeError("simulated comparison failure")

    monkeypatch.setattr(step3, "compare_cost_model_vs_walk_the_book", boom)
    with pytest.warns(UserWarning, match="comparison FAILED"):
        res, _ = _hermetic_main(tmp_path, monkeypatch, liq)
    assert res["walk_compare"] is None and (tmp_path / "out" / "sleeves_net.csv").exists()
    assert "comparison FAILED: RuntimeError: simulated comparison failure" in (tmp_path / "cp.md").read_text(encoding="utf-8")


def test_accepts_date_distinguishes_one_and_two_argument_callables():
    assert step3._accepts_date(lambda s: 0) is False
    assert step3._accepts_date(lambda s, d: 0) is True
    assert step3._accepts_date(lambda s, d=None: 0) is True
    assert step3._accepts_date(lambda *a: 0) is True


# ---- (c) configs subset, checkpoint robustness ---------------------------------------------
def test_main_configs_subset_builds_and_costs_only_those_configs(tmp_path, monkeypatch):
    built = []

    def counting_build(md, **kw):
        built.append(1)
        return [make_trade("A", "2016-01", 1.0), make_trade("A", "2016-02", -1.0)]

    for cfg in step2_sleeves.CONFIGS:
        monkeypatch.setitem(cfg, "build", counting_build)
    monkeypatch.setattr(step3, "load_model_data", lambda p=None: pd.DataFrame())
    monkeypatch.setattr(step3, "load_half_spreads", lambda *a, **k: {"MGM": 1.26})
    calls = []

    def engine(trades, legs, prices, cm, base_notional=1_000_000.0, sample="dev"):
        calls.append(legs)
        return make_fake_run_trades({"2016-01": 0.01, "2016-02": 0.02})(
            trades, legs, prices, cm, base_notional=base_notional, sample=sample)

    subset = [c for c in step2_sleeves.CONFIGS if c["name"] in ("A", "A_spy_beta")]
    res = step3.main(run_trades_fn=engine, prices=SENTINEL_PRICES, output_dir=tmp_path / "o",
                     tables_dir=tmp_path / "none", checkpoint_path=tmp_path / "cp.md", log_runs=False, configs=subset)
    assert len(built) == 2                                                    # the other 12 configs were never even built
    assert set(res["cost_breakdown"]["config"]) == {"A", "A_spy_beta"} == set(res["sleeves_net"]["config"])
    assert len(calls) == 2 * 7
    assert sorted({(tuple(lg.hedge), lg.hedge_mode) for lg in calls}) == [(("RRR", "BYD"), "dollar"), (("SPY",), "beta")]


def test_main_configs_subset_still_filters_a_one_argument_build_all_sleeves_stand_in(tmp_path, monkeypatch):
    stand_in = {"A": [make_trade("A", "2016-01", 1.0)], "B_live": [make_trade("B", "2016-01", 1.0)],
                "C20": [make_trade("C", "2016-01", 1.0)]}
    monkeypatch.setattr(step3, "load_model_data", lambda p=None: pd.DataFrame())
    monkeypatch.setattr(step3, "build_all_sleeves", lambda md: (stand_in, []))          # cannot take `configs`
    monkeypatch.setattr(step3, "load_half_spreads", lambda *a, **k: {})
    subset = [c for c in step2_sleeves.CONFIGS if c["name"] in ("A", "C20")]
    res = step3.main(run_trades_fn=make_fake_run_trades({"2016-01": 0.01}), prices=SENTINEL_PRICES,
                     output_dir=tmp_path / "o", tables_dir=tmp_path / "none", checkpoint_path=tmp_path / "cp.md",
                     log_runs=False, configs=subset)
    assert set(res["cost_breakdown"]["config"]) == {"A", "C20"}


def test_build_all_sleeves_builds_only_the_configs_it_is_given():
    md = _synthetic_model_data()
    subset = [c for c in step2_sleeves.CONFIGS if c["name"] in ("A", "C5")]
    trades_by_key, skip_log = step3.build_all_sleeves(md, configs=subset)
    assert set(trades_by_key) == {"A", "C5"} and skip_log == []


def test_checkpoint_keeps_a_config_whose_sharpe_is_nan(tmp_path):
    def row(config, variant, sharpe):
        return {"sleeve": "A", "config": config, "primary": config == "A", "cost_variant": variant, "sharpe": sharpe}

    sleeves_net = pd.DataFrame([row("A", v, 0.5) for v in ("gross", "net")]
                               + [row("TOO_FEW_TRADES", v, float("nan")) for v in ("gross", "net")])
    breakdown = pd.DataFrame([{"sleeve": "A", "config": c, "primary": c == "A", "n_trades": 1, "fee_bps": 4.0,
                               "spread_bps": 5.0, "impact_bps": 1.0, "borrow_bps": 0.1, "total_cost_bps": 10.1}
                              for c in ("A", "TOO_FEW_TRADES")])
    path = step3.write_checkpoint(sleeves_net, breakdown, has_multivenue=False, out_path=tmp_path / "cp.md")
    section = path.read_text(encoding="utf-8").split("## Gross vs net per config (Sharpe)")[1].split("## ")[0]
    assert "TOO_FEW_TRADES" in section and "NaN" in section


def test_checkpoint_describes_the_cost_model_and_dev_sample(tmp_path, monkeypatch):
    _hermetic_main(tmp_path, monkeypatch, tmp_path / "none")
    cp = (tmp_path / "cp.md").read_text(encoding="utf-8")
    assert "fee 1 bp" in cp and "MGM 1.26" in cp and "WYNN 1.59" in cp and "3 bp default" in cp
    assert "0.7 x sigma60" in cp and "0.50%/yr" in cp and f"<= {DEV_END}" in cp
    assert "No results/tables/liquidity_*.csv yet" in cp and "pending" in cp.lower()


# ---- round-3 follow-ups: date parsing, order-size labels, column-name variants ----------------
def test_dev_mask_reads_dates_safely_and_never_warns():
    import warnings
    nan = float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("error")                           # pandas deprecation warnings count as failures
        empty = pd.DataFrame({"day_type": pd.Series([], dtype="str"), "year": pd.Series([], dtype="float64"),
                              "date": pd.Series([], dtype="str")})
        assert step3._dev_mask(empty).tolist() == []
        # a bare number is YYYYMMDD, never an epoch count that would read 2025 as 1970
        assert step3._dev_mask(pd.DataFrame({"date": [20190308, 20250102]})).tolist() == [True, False]
        assert step3._dev_mask(pd.DataFrame({"date": [20190308.0, 20250102.0, nan, 1.5]})).tolist() == [True, False, False, False]
        # unreadable / blank year or date means "cannot place it in the dev period" -> excluded
        assert step3._dev_mask(pd.DataFrame({"date": [nan, nan], "year": [nan, nan]})).tolist() == [False, False]
        assert step3._dev_mask(pd.DataFrame({"date": ["2019-03-08", "03/08/2019", "garbage", "2025-01-02"]})).tolist() \
            == [True, True, False, False]
        tz = pd.DataFrame({"date": pd.to_datetime(["2019-03-08", "2025-01-02"]).tz_localize("America/New_York")})
        assert step3._dev_mask(tz).tolist() == [True, False]
        labels = ["entry", "exit", "random_dev", "current_snapshot", "Recent", "HOLDOUT"]
        assert step3._dev_mask(pd.DataFrame({"day_type": labels})).tolist() == [True, True, True, False, False, False]


def test_multivenue_numeric_yyyymmdd_dates_cannot_leak_holdout_rows(tmp_path):
    d = _spreads(_liq_dir(tmp_path), {"symbol": ["MGM"] * 3, "date": [20190308, 20230504, 20250102],
                                      "eff_half_spread_bps": [1.0, 2.0, 40.0]})
    assert _mv(d)[0].loc[0, "half_spread_bps"] == pytest.approx(1.5)


@pytest.mark.parametrize("value, dollars", [("$100k", 1e5), ("250K", 2.5e5), ("1M", 1e6), ("2,000,000", 2e6),
                                            ("$ 2.5 m", 2.5e6), (5e6, 5e6), ("1B", 1e9)])
def test_order_sizes_may_be_labels_like_100k_or_1m(value, dollars):
    assert step3._to_dollars(pd.Series([value])).iloc[0] == pytest.approx(dollars)


def test_order_sizes_that_cannot_be_read_are_missing_not_zero():
    out = step3._to_dollars(pd.Series(["n/a", None, "garbage", ""]))
    assert out.isna().all()


def test_walk_table_with_labelled_order_sizes_is_understood(tmp_path):
    d = _walk_table(_liq_dir(tmp_path), {"symbol": ["MGM", "MGM"], "order_size": ["$100k", "$5M"], "walk_cost_bps": [1.0, 9.0]})
    walk = step3.find_walk_the_book_table(d)
    assert list(walk["notional"]) == [1e5, 5e6] and walk["notional"].dtype == float


def test_plain_cost_bps_columns_count_only_inside_a_walk_named_file():
    df = pd.DataFrame({"symbol": ["MGM", "MGM"], "order_usd": [1e5, 5e6], "cost_bps_all_venues": [1.0, 9.0],
                       "cost_bps_xnas_only": [3.0, 20.0], "model_cost_bps": [2.0, 2.0]})
    walk = step3._parse_walk_table(df, file_name="liquidity_walk_the_book.csv")
    assert len(walk) == 4 and set(walk["cost_basis"]) == {"cost_bps_all_venues", "cost_bps_xnas_only"}   # model_cost_bps left out
    assert step3._parse_walk_table(df, file_name="liquidity_depth.csv") is None                       # not a walk-named file


def test_bp_spelling_is_accepted_for_spread_and_cost_columns():
    assert step3._spread_column_tier("eff_half_spread_bp") == "effective"
    df = pd.DataFrame({"symbol": ["MGM"], "notional": [1e6], "walk_cost_bp": [3.0]})
    assert list(step3._parse_walk_table(df)["measured_cost_bps"]) == [3.0]


@pytest.mark.parametrize("bad", [None, 5, (1,), ("a", "b")])
def test_malformed_sigma_adv_results_become_nan_not_crashes(bad):
    sigma, adv = step3._sigma_adv_getter(None, lambda sym: bad)("MGM", pd.Timestamp("2020-01-01"))
    assert sigma != sigma and adv != adv


def test_main_costs_every_live_step2_config_on_exactly_step2s_trades_and_legs(tmp_path, monkeypatch):
    """Nothing here hard-codes how many configs Step 2 defines (it has grown before): expectations
    come from the LIVE step2_sleeves.CONFIGS and step2_sleeves.build_trades(), which Step 3 must
    use so that costs land on exactly the trades Step 2 reports (incl. the MGM-bid and COVID
    variants, which change the trade list)."""
    def fake_build(md, **kw):
        out = []
        for i in range(4):
            m = f"2020-0{i + 1}"          # 2020-03/04 trades sit inside the COVID window; 3/4 are 'MGM bid' flagged
            out.append(Trade(sleeve="X", signal_month=m, info_ts=pd.Timestamp(f"{m}-10 10:00", tz="America/New_York"),
                             exit_rule=("hold_days", 5), weight=(1.0 if i % 2 else -1.0),
                             meta={"flags": {"mgm_bid_overlap": i >= 2}}))
        return out

    for cfg in step2_sleeves.CONFIGS:
        monkeypatch.setitem(cfg, "build", fake_build)
    monkeypatch.setattr(step3, "load_model_data", lambda p=None: pd.DataFrame())
    monkeypatch.setattr(step3, "load_half_spreads", lambda *a, **k: {"MGM": 1.26})
    logged, calls = [], []
    monkeypatch.setattr(step3, "log_run", lambda **k: (logged.append(k), "id")[1])

    def engine(trades, legs, prices, cm, base_notional=1_000_000.0, sample="dev"):
        calls.append((trades, legs, sample))
        return make_fake_run_trades({f"2020-0{i}": 0.01 * i for i in range(1, 5)})(
            trades, legs, prices, cm, base_notional=base_notional, sample=sample)

    res = step3.main(run_trades_fn=engine, prices=SENTINEL_PRICES, output_dir=tmp_path / "o",
                     tables_dir=tmp_path / "none", checkpoint_path=tmp_path / "cp.md")
    configs = step2_sleeves.CONFIGS
    names = [c["name"] for c in configs]
    cb = res["cost_breakdown"].set_index("config")
    assert len(names) == len(set(names)) and sorted(cb.index) == sorted(names)
    assert {c for c in cb.index if cb.loc[c, "primary"]} == {"A", "B_live", "C20"} == {c["name"] for c in configs if c["primary"]}
    for cfg in configs:                                        # costed on exactly step2's trade list
        assert cb.loc[cfg["name"], "n_trades"] == len(step2_sleeves.build_trades(cfg, pd.DataFrame())), cfg["name"]
    assert len({int(n) for n in cb["n_trades"]}) > 1           # ... and the filters really do change the lists
    assert len(calls) == 7 * len(configs)
    for i, cfg in enumerate(configs):                          # 7 cost scenarios per config share one trade list + one LegSpec
        group = calls[7 * i:7 * i + 7]
        assert all(g[0] is group[0][0] and g[1] is group[0][1] and g[2] == "dev" for g in group)
        assert list(group[0][1].hedge) == list(cfg["hedge"]) and group[0][1].hedge_mode == cfg["hedge_mode"]
    assert len(logged) == 4 * len(configs)                     # gross, net, spread2x, impact1 per config
    assert {k["params"]["config"] for k in logged if k["primary"]} == {"A", "B_live", "C20"}
    assert all(k["params"]["cost_variant"] == "net" for k in logged if k["primary"])


def test_a_day_column_of_dates_filters_the_dev_period_but_a_numeric_day_number_is_ignored():
    dates = pd.DataFrame({"day": ["2019-03-08", "2025-01-02", "2026-07-07"]})
    assert step3._dev_mask(dates).tolist() == [True, False, False]
    numbers = pd.DataFrame({"day": [1, 2, 3, 4, 5], "year": [2019, 2020, 2021, 2025, 2026]})   # day-of-week, not dates
    assert step3._dev_mask(numbers).tolist() == [True, True, True, False, False]               # year still decides
    assert step3._dev_mask(pd.DataFrame({"date": [float("nan")] * 2})).tolist() == [True, True]  # an all-blank date column says nothing
