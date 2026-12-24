"""
Regression tests for the repaired sizing, cost, statistics and holdout-guard code (strategy audit, December 2026).

Small made-up prices, no private data, no network. Every test fails on the code before the repair, except
test_step4_metrics_still_runs_when_no_sleeve_trades, which guards something the repair itself could break.
The names in brackets are the audit's finding numbers.

Run:  python -m pytest tests/test_repair_sizing.py -q
"""
import src  # noqa: F401  (memory guard - project rule)

import json
import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from src import reproduce as rp
from src import step4_blend_framework as bf
from src import step4_execution as s4x
from src import step4_final as s4f
from src import step4_metrics as s4m
from src import step8_holdout as s8
from src.lib import metrics as met
from src.lib import overfit
from src.lib.calendar import trading_days
from src.lib.costs import CostModel
from src.lib.engine import LegSpec, run_trades
from src.lib.free_prices import make_price_store
from tests.test_reproduce import FAKE_CONFIGS, make_cache_frame, make_trade, run_main

SLEEVES = ("A", "B_live", "C20")
LEGS = LegSpec(long_basket=["MGM", "WYNN"], hedge=["RRR", "BYD"], hedge_mode="dollar")
COSTS = CostModel(fee_bps=1.0, half_spread_bps={"MGM": 1.26, "WYNN": 1.59}, default_half_spread_bps=3.0, impact_k=0.7, borrow_annual=0.005)
STUDY = CostModel(fee_bps=1.0, half_spread_bps={"MGM": 4.5, "WYNN": 6.9, "RRR": 30.2, "BYD": 17.3}, impact_k=0.7, borrow_annual=0.005)
BASE = 1_000_000.0


# ---------------------------------------------------------------------------------------------
# a small market, three sleeves, and a second, independent pricing of a scaled book
# ---------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def market():
    """Four tickers from 2022-03 to 2025-03 and three sleeves with a trade every second month (development sample), plus
    two trades per sleeve in 2025."""
    frame = make_cache_frame(start="2022-03-01", end="2025-03-31")
    rng = np.random.default_rng(5)
    dev, everything = {}, {}
    for name, (clock, hold) in {"A": ("20 17:00", 6), "B_live": ("01 09:30", 15), "C20": ("25 17:00", 20)}.items():
        dev[name] = [make_trade(name, str(m), f"{m}-{clock}", ("hold_days", hold), float(rng.choice([-1, 1]) * rng.uniform(0.3, 2.0)))
                     for m in pd.period_range("2022-09", "2024-09", freq="2M")]
        everything[name] = dev[name] + [make_trade(name, "2025-01", "2025-01-21 17:00", ("hold_days", 10), -0.7),
                                        make_trade(name, "2025-02", "2025-02-20 17:00", ("close_on", pd.Timestamp("2025-02-28")), 0.5)]
    store = make_price_store(frame, last_date="2024-12-31")
    results = {k: run_trades(t, LEGS, store, COSTS, base_notional=BASE) for k, t in dev.items()}
    daily = {k: r.daily["net_ret"] for k, r in results.items()}
    equal_avg = pd.DataFrame(daily).sort_index().fillna(0.0).mean(axis=1)
    factor = met.vol_target(equal_avg)                                         # the registered 10% volatility target
    return SimpleNamespace(frame=frame, trades=dev, all_trades=everything, store=store, results=results, daily=daily, equal_avg=equal_avg,
                           factor=factor, registered=equal_avg * factor, true=priced_order_by_order(dev, store, factor))


def priced_order_by_order(trades_by_sleeve, store, factor, base=BASE):
    """Daily net return of a book whose positions follow `factor`: every order (entry, daily re-sizing, exit) goes through
    the cost model at its real size. Written without src.lib.metrics.scaling_costs, as the reference for it."""
    f, net = factor.fillna(0.0), pd.Series(0.0, index=factor.index)
    for trades in trades_by_sleeve.values():
        for t in trades:
            free = run_trades([t], LEGS, store, CostModel.zero(), base_notional=base)
            net = net.add(free.daily["gross_pnl"] * f.reindex(free.daily.index), fill_value=0.0)
            d0, d1 = free.trades["d0"].iloc[0], free.trades["d1"].iloc[0]
            for sym in LEGS.long_basket + LEGS.hedge:
                size, held = abs(t.weight) * base / 2, 0.0
                sigma, adv = store.sigma_adv(sym, d0)
                for day in trading_days(d0, d1):
                    orders = [abs(f[day] * size - held)] + ([f[day] * size] if day == d1 else [])
                    held = f[day] * size
                    net[day] -= sum(COSTS.side_cost(sym, usd, sigma, adv) * usd for usd in orders)
                if (t.weight > 0) == (sym in LEGS.hedge):                      # a short leg pays borrow
                    net[d1] -= COSTS.borrow_cost(f[d1] * size, (d1 - d0).days)
    return (net / (len(trades_by_sleeve) * base)).where(factor.notna())


# ---------------------------------------------------------------------------------------------
# [SS-1, EA-1, HEB-2, SO-01] a scaled book pays for its larger orders and for the daily re-sizing
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("k", [0.5, 1.0, 5.0])
def test_a_constant_factor_costs_what_the_engine_charges_at_that_size(market, k):
    res = market.results["A"]
    factor = pd.Series(k, index=res.daily.index)
    charged = met.scaling_costs(met.trade_legs(res.trades, LEGS, market.store, BASE), factor, COSTS, BASE)
    at_that_size = run_trades(market.trades["A"], LEGS, market.store, COSTS, base_notional=k * BASE).daily["net_pnl"] / BASE
    assert (res.daily["net_ret"] * k - charged - at_that_size).abs().max() < 1e-15
    assert (charged.sum() > 0) == (k > 1) and (k != 1.0 or (charged == 0).all())      # below 1x the engine had charged too much


def test_scaling_costs_by_hand():
    days = trading_days("2024-03-04", "2024-03-08")
    legs = pd.DataFrame([{"symbol": "MGM", "notional": 1e6, "sigma_daily": 0.02, "adv_dollars": 1e8, "d0": days[1], "d1": days[4]},
                         {"symbol": "RRR", "notional": 4e5, "sigma_daily": 0.03, "adv_dollars": 2e7, "d0": days[0], "d1": days[2]}])
    factor = pd.Series([np.nan, 1.0, 2.0, 2.0, 0.5], index=days)

    def usd(sym, sigma, adv, order):
        half_spread = {"MGM": 1.26, "RRR": 3.0}[sym]
        return order * ((1.0 + half_spread) * 1e-4 + 0.7 * sigma * np.sqrt(order / adv))
    mgm = lambda order: usd("MGM", 0.02, 1e8, order)
    rrr = lambda order: usd("RRR", 0.03, 2e7, order)
    expected = [0.0,                                                  # no factor yet: outside the book
                rrr(4e5),                                             # MGM enters at 1x (nothing extra); RRR, already open, is bought
                mgm(1e6) + rrr(4e5) + rrr(8e5) - 2 * rrr(4e5),        # both doubled; RRR leaves at 2x (the engine booked 2 x its 1x exit)
                0.0,                                                  # factor unchanged
                mgm(1.5e6) + mgm(0.5e6) - 0.5 * mgm(1e6)]             # cut from 2x to 0.5x, then sold at 0.5x
    np.testing.assert_allclose(met.scaling_costs(legs, factor, COSTS, 2e6), np.array(expected) / 2e6, rtol=1e-12, atol=1e-18)


def test_the_headline_shows_the_corrected_book_next_to_the_registered_one(market, tmp_path, monkeypatch, capsys):
    world = {"frame": market.frame, "dev_trades": market.trades, "all_trades": market.all_trades, "legs": {k: LEGS for k in SLEEVES},
             "costs": COSTS, "configs": FAKE_CONFIGS}
    monkeypatch.setattr("src.step3_costs.build_multivenue_cost_model", lambda base: STUDY)
    code, head = run_main(monkeypatch, tmp_path, world)
    assert code == 0 and not (tmp_path / "holdout_looks.csv").exists()                       # locked: nobody looked at the holdout
    daily = pd.read_csv(tmp_path / "daily_combined.csv", index_col=0, parse_dates=True)
    np.testing.assert_allclose(daily["vol_targeted_net"], market.registered, atol=1e-10)     # the pre-registered number did not move
    np.testing.assert_allclose(daily["vol_targeted_net_scaling_costs_charged"], market.true, atol=1e-10)
    combined = head["in_sample"]["combined"]
    assert combined["vol_targeted"]["net"]["sharpe"] == pytest.approx(met.summarize(market.registered.dropna())["sharpe"], rel=1e-5)
    assert combined["vol_targeted_scaling_costs_charged"]["net"]["sharpe"] == pytest.approx(met.summarize(market.true.dropna())["sharpe"], rel=1e-5)
    assert "scaling costs not charged" in combined["vol_targeted"]["label"]

    # [SS-2] the table says what the book is, and shows it without the leverage as well
    text = capsys.readouterr().out
    line = {l.strip().split("  ")[0]: l for l in text.splitlines()}
    assert "Combined book, 10% volatility target, leverage up to 5x:" in text
    assert f"{combined['equal_average_unscaled']['net']['sharpe']:.2f}" in line["Combined book, unscaled equal average (net)"]
    assert f"{combined['vol_targeted']['net']['sharpe']:.2f}" in line["net, as registered (scaling costs not charged)"]
    assert f"{combined['vol_targeted_scaling_costs_charged']['net']['sharpe']:.2f}" in line["net, scaling costs charged"]

    # [HEB-1] next to the headline: the size the liquidity study found room for, and the same trades at its half-spreads
    check = head["liquidity_check"]["in_sample"]
    assert check["usd_per_side"] == {"traded_at_weight_1": 1_000_000, "fits_10pct_of_opening_and_closing_auctions": 18_000,
                                     "fits_10pct_of_first_and_last_hour": 411_000}
    study_a = run_trades(market.trades["A"], LEGS, market.store, STUDY, base_notional=BASE).daily["net_ret"]
    assert check["net_multivenue"]["sharpe"]["A"] == pytest.approx(met.summarize(study_a)["sharpe"], rel=1e-5)
    assert check["net_multivenue"]["sharpe"]["A"] < head["in_sample"]["sleeves"]["A"]["net"]["sharpe"]
    assert "$18,000" in text and "$411,000" in text and "net_multivenue" in text

    # [SO-07] the p-value of the plain t-statistic
    trades_a = market.results["A"].trades["net_ret"]
    assert head["in_sample"]["sleeves"]["A"]["net"]["trade_p_value"] == pytest.approx(sps.ttest_1samp(trades_a, 0.0).pvalue, rel=1e-5)


def run_step4_metrics(monkeypatch, tmp_path, store, trades):
    monkeypatch.setattr(s4m, "prices_mod", SimpleNamespace(PriceStore=lambda: store))
    monkeypatch.setattr(s4m, "costs_mod", SimpleNamespace(CostModel=lambda half_spread_bps: COSTS, load_half_spreads=dict))
    monkeypatch.setattr(s4m, "sleeves_mod", SimpleNamespace(load_model_data=pd.DataFrame, build_all_sleeves=lambda md: (trades, [])))
    monkeypatch.setattr(s4m, "runlog_mod", SimpleNamespace(log_run=lambda **kw: "id"))
    monkeypatch.setattr(s4m, "capacity_table_for_sleeve", lambda run_fn, **kw: pd.DataFrame({"notional": [1e6], "sharpe": [0.0]}))
    for name, path in (("RESULTS", tmp_path), ("TABLES", tmp_path / "tables"), ("PLOTS", tmp_path / "plots")):
        monkeypatch.setattr(s4m, name, path)
    s4m.main()


def test_step4_metrics_writes_the_corrected_book(market, tmp_path, monkeypatch):
    run_step4_metrics(monkeypatch, tmp_path, market.store, market.trades)
    daily = pd.read_csv(tmp_path / "tables" / "combined_daily_returns.csv", index_col=0, parse_dates=True)
    np.testing.assert_allclose(daily["daily_vol_targeted_scaling_costs_charged"], market.true, atol=1e-12)
    np.testing.assert_allclose(daily["daily_vol_targeted"], market.registered, atol=1e-12)

    # half-Kelly pays as well; the unscaled book has nothing extra to pay
    sizing = pd.read_csv(tmp_path / "tables" / "sizing_comparison.csv").set_index(["book", "sizing"])
    kelly = met.half_kelly_scale(market.daily["A"], trade_close_dates=market.results["A"].trades["d1"])
    assert sizing.loc[("A", "half_kelly"), "sharpe_scaling_costs_charged"] == pytest.approx(
        met.summarize(priced_order_by_order({"A": market.trades["A"]}, market.store, kelly))["sharpe"], rel=1e-9)
    assert sizing.loc[("A", "base"), "sharpe_scaling_costs_charged"] == pytest.approx(sizing.loc[("A", "base"), "sharpe"], rel=1e-12)
    text = (tmp_path / "checkpoint_step4.md").read_text(encoding="utf-8")
    assert "As registered, scaling costs not charged" in text and "Scaling costs charged" in text and "leverage up to 5x" in text


def test_step4_metrics_still_runs_when_no_sleeve_trades(market, tmp_path, monkeypatch):
    run_step4_metrics(monkeypatch, tmp_path, market.store, {k: [] for k in SLEEVES})
    assert (pd.read_csv(tmp_path / "tables" / "sizing_comparison.csv")["n_days"] == 0).all()


def test_step4_execution_summary_charges_the_scaling(market):
    out = s4x.summarize_book(market.results, market.equal_avg, legs=LEGS, price_source=market.store, cost_model=COSTS).set_index("book")
    assert out.loc["combined", "sharpe_vol_target_scaling_costs_charged"] == pytest.approx(met.summarize(market.true.dropna())["sharpe"], rel=1e-9)
    assert out.loc["combined", "sharpe_vol_target"] == pytest.approx(met.summarize(market.registered.dropna())["sharpe"], rel=1e-12)


def test_step8_grid_charges_the_scaling_and_keeps_the_registered_columns(market):
    rows, daily, _res, _legs = s8.run_grid(market.trades, {k: LEGS for k in SLEEVES}, market.store, COSTS, "dev",
                                           cells=[s8.PRIMARY_CELL], log=lambda *a: None)
    book = daily[s8.cell_name(*s8.PRIMARY_CELL)]
    np.testing.assert_allclose(book["combined_vt"], market.registered, atol=1e-12)
    np.testing.assert_allclose(book["combined_vt_scaling_costs_charged"], market.true, atol=1e-12)
    assert rows[-1]["sharpe_scaling_costs_charged"] == pytest.approx(met.summarize(market.true.dropna())["sharpe"], rel=1e-9)


# ---------------------------------------------------------------------------------------------
# src/step4_final.py on the small market
# ---------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def step4_final_run(market, tmp_path_factory):
    """run_source('free') and finalize() with two extra configs: a near-copy of A and one with a single trade."""
    tmp = tmp_path_factory.mktemp("step4_final")
    logged = []
    trades = {**market.trades, "A_copy": market.trades["A"][1:], "one_trade": market.trades["A"][:1]}
    configs = [{"name": n, "sleeve": n[0], "primary": n in SLEEVES} for n in trades]
    overlay = {"results": market.results, "combined_daily": market.equal_avg,
               "decisions": pd.DataFrame({"kept": [True], "rm2_veto": [""], "rm1_multiplier": [1.0]})}
    capacity = pd.DataFrame({"book": ["combined"], "method": ["single_price"], "notional": [1e6], "sharpe": [0.1], "net_pnl_per_year_usd": [1.0],
                             "liq_study_auctions_usd": [18_000.0], "liq_study_worked_ends_usd": [411_000.0]})
    blend = pd.DataFrame({"ours": ["daily_vol_targeted"], "other": ["x"], "weight_ours": [0.5], "correlation": [0.0], "sharpe": [0.0], "max_drawdown": [0.0],
                          "other_alone_sharpe": [0.0], "other_alone_max_drawdown": [0.0]})
    with pytest.MonkeyPatch.context() as mp:
        for name, value in {"RESULTS": tmp, "TABLES": tmp / "tables", "PLOTS": tmp / "plots", "make_store": lambda source: market.store,
                            "load_model_data": pd.DataFrame, "build_earnings_calendar": lambda: None, "capacity_table": lambda *a: capacity.copy(),
                            "run_blend": lambda: {"report": blend}}.items():
            mp.setattr(s4f, name, value)
        mp.setattr(s4f, "log_run", lambda **kw: logged.append(kw))
        mp.setattr(s4f.s3, "default_cost_model", lambda: COSTS)
        mp.setattr(s4f.s2, "CONFIGS", configs)
        mp.setattr(s4f.s2, "run_configs", lambda *a, **kw: None)
        mp.setattr(s4f.s2, "build_trades", lambda cfg, md: trades[cfg["name"]])
        mp.setattr(s4f.s2, "build_legs", lambda cfg: LEGS)
        mp.setattr(s4f.s4x, "load_earnings", lambda path: None)
        mp.setattr(s4f.s4x, "run_book_with_overlays", lambda *a, **kw: overlay)
        (tmp / "tables").mkdir()
        pd.DataFrame([{"config": n, "cost_variant": v, "sharpe": 0.123} for n in trades for v in ("gross", "net_spread2x", "net_impact1", "net_multivenue")]
                     ).to_csv(tmp / "tables" / "sleeves_net.csv", index=False)
        s4f.run_source("free", skip_step3=True)
        summary = pd.read_csv(tmp / "tables" / "results_summary.csv").set_index("config")
        pd.DataFrame([{"step": kw["step"], "sleeve": kw["sleeve"], "variant": kw["variant"], "sharpe": kw["metrics"]["sharpe"]} for kw in logged]
                     ).to_csv(tmp / "runs.csv", index=False)
        s4f.finalize()
    return SimpleNamespace(tmp=tmp, logged=logged, summary=summary, blend=blend, checkpoint=(tmp / "checkpoint_step4.md").read_text(encoding="utf-8"))


def test_step4_asks_for_the_earnings_dates_before_the_long_work(tmp_path, monkeypatch):
    for name in ("RESULTS", "TABLES", "PLOTS"):
        monkeypatch.setattr(s4f, name, tmp_path)
    monkeypatch.setattr(s4f, "make_store", lambda source: pytest.fail("the long work has started"))
    with pytest.raises(SystemExit, match="--fetch-earnings"):
        s4f.run_source("free")


def test_step4_final_charges_the_scaling_and_counts_the_resizing(market, step4_final_run):
    daily = pd.read_csv(step4_final_run.tmp / "tables" / "combined_daily_returns.csv", index_col=0, parse_dates=True)
    np.testing.assert_allclose(daily["daily_vol_targeted_scaling_costs_charged"], market.true, atol=1e-12)
    sizing = pd.read_csv(step4_final_run.tmp / "tables" / "combined_sizing.csv").set_index(["book", "sizing"])
    row = sizing.loc[("combined", "vol_target")]
    assert row["sharpe_scaling_costs_charged"] == pytest.approx(met.summarize(market.true.dropna())["sharpe"], rel=1e-9)
    kelly = met.half_kelly_scale(market.equal_avg, trade_close_dates=pd.concat([r.trades["d1"] for r in market.results.values()]))
    assert sizing.loc[("combined", "half_kelly"), "sharpe_scaling_costs_charged"] == pytest.approx(
        met.summarize(priced_order_by_order(market.trades, market.store, kelly))["sharpe"], rel=1e-9)

    # [SS-7] the same turnover as src.reproduce for the same book, the daily re-sizing included
    pooled = pd.concat([r.trades for r in market.results.values()], ignore_index=True)
    book = rp.book_turnover(pooled, market.equal_avg.index, 3 * BASE, scale=market.factor)
    assert row["turnover"] == pytest.approx(book["two_way_x_per_year"], rel=1e-9)
    assert book["rebalance_part_usd"] > 0


def test_deflated_sharpe_uses_one_trial_per_sleeve(market, step4_final_run):
    """[SO-02, SO-05, HEB-10] near-copies and one-trade configs are not trials."""
    summary = step4_final_run.summary
    trials = [met.summarize(market.daily[k])["sharpe"] for k in SLEEVES]
    a = market.daily["A"]
    expected = overfit.deflated_sharpe_ratio(trials[0], len(a), float(sps.skew(a)), float(sps.kurtosis(a, fisher=False)), trials, periods_per_year=252)
    assert summary.loc["A", "deflated_sharpe_prob"] == pytest.approx(expected.dsr, rel=1e-9)
    assert (summary["n_variants_in_deflation"] == 3).all()
    logged = {kw["variant"]: kw["metrics"] for kw in step4_final_run.logged}
    assert np.isnan(logged["one_trade|free"]["sharpe"]) and np.isfinite(logged["A_copy|free"]["sharpe"])


def test_step4_checkpoint_puts_the_caveats_next_to_the_numbers(step4_final_run):
    text = step4_final_run.checkpoint
    assert "$18,000" in text and "$411,000" in text                                                             # [HEB-1]
    assert "leverage up to 5x" in text and "scaling costs not charged" in text                                  # [SS-1, SS-2]
    assert "restarts at the full 5x" in text                                                                    # [SS-3, HEB-3, SO-06]
    header = next(l for l in text.splitlines() if l.startswith("| config | n_trades"))
    cells = dict(zip(header.split(" | "), next(l for l in text.splitlines() if l.startswith("| A |")).split(" | ")))
    assert cells["sharpe_net_multivenue"] == "0.12"                                                             # [HEB-1]
    assert cells["trade_t_stat_nw"] == "n/a" and cells["trade_p_value"] != "n/a"                                # [SO-07] 13 trades
    # the corrected Sharpe is the last column: tests/test_fr_steps_2_4.py reads the registered ones by their position
    sizing = pd.read_csv(step4_final_run.tmp / "tables" / "combined_sizing.csv").set_index(["book", "sizing"]).loc[("combined", "vol_target")]
    row = next(l for l in text.splitlines() if l.startswith("| vol_target |")).strip("|").split("|")
    assert [float(row[k]) for k in (3, 4, -1)] == pytest.approx(sizing[["sharpe", "max_drawdown", "sharpe_scaling_costs_charged"]].tolist(), abs=0.006)


def test_step4_checkpoint_accepts_a_databento_table_from_before_the_repair(step4_final_run, tmp_path, monkeypatch):
    """After a new run of the free source alone the other source's table has no p-value column yet."""
    shutil.copytree(step4_final_run.tmp / "tables", tmp_path / "tables")
    shutil.copy(step4_final_run.tmp / "runs.csv", tmp_path / "runs.csv")
    old = tmp_path / "tables" / "execution_databento" / "results_summary.csv"
    old.parent.mkdir()
    step4_final_run.summary.reset_index().drop(columns="trade_p_value").to_csv(old, index=False)
    monkeypatch.setattr(s4f, "RESULTS", tmp_path)
    monkeypatch.setattr(s4f, "TABLES", tmp_path / "tables")
    monkeypatch.setattr(s4f, "run_blend", lambda: {"report": step4_final_run.blend})
    s4f.finalize()
    assert "Databento minute fills (realism)" in (tmp_path / "checkpoint_step4.md").read_text(encoding="utf-8")
    both = pd.read_csv(tmp_path / "tables" / "execution_comparison.csv").set_index("config")
    assert both.loc["A", "trade_p_value_databento"] == pytest.approx(step4_final_run.summary.loc["A", "trade_p_value"], rel=1e-9)
    # the free source's own tables must be new: the checkpoint is about their corrected numbers
    sizing = pd.read_csv(tmp_path / "tables" / "combined_sizing.csv")
    sizing[[c for c in sizing if "scaling_costs" not in c]].to_csv(tmp_path / "tables" / "combined_sizing.csv", index=False)
    with pytest.raises(SystemExit, match="--source free first"):
        s4f.finalize()


def test_capacity_table_adds_up_the_sleeves(market, monkeypatch):
    """[HEB-8, SO-10] three sleeves of $N per side make three times the dollars of one, not the same."""
    monkeypatch.setattr(s4f, "NOTIONALS", (BASE,))
    monkeypatch.setattr(s4f, "CAPS", ())
    t = s4f.capacity_table({k: market.trades["A"] for k in SLEEVES}, {k: LEGS for k in SLEEVES}, market.store, COSTS)
    usd = t.set_index("book")["net_pnl_per_year_usd"]
    assert usd["combined"] == pytest.approx(usd["A"] + usd["B_live"] + usd["C20"], rel=1e-9)


def test_blending_with_a_book_that_never_trades_changes_nothing(tmp_path, monkeypatch):
    """[HEB-9] the other portfolio alone is measured on the days of the blend."""
    from src.lib import free_prices
    days = trading_days("2015-01-02", "2017-12-29")
    rng = np.random.default_rng(2)
    other = pd.Series(np.r_[rng.normal(0.004, 0.01, 300), rng.normal(0.0, 0.01, len(days) - 300)], index=days)       # a strong start
    ours = pd.DataFrame(0.0, index=days[300:], columns=["daily_equal_avg", "daily_vol_targeted", "daily_vol_targeted_scaling_costs_charged"])
    ours.to_csv(tmp_path / "combined_daily_returns.csv", index_label="date")
    monkeypatch.setattr(s4f, "TABLES", tmp_path)
    monkeypatch.setattr(s4f, "DATA", tmp_path)
    monkeypatch.setattr(free_prices, "fetch_prices", lambda *a, **kw: None)
    monkeypatch.setattr(free_prices, "price_store_frame", lambda *a, **kw: pd.DataFrame({"ticker": []}))
    monkeypatch.setattr(bf, "run_dual_ma", lambda *a: other)
    monkeypatch.setattr(bf, "run_portfolio_momentum", lambda *a, **kw: other)
    rep = s4f.run_blend()["report"]
    np.testing.assert_allclose(rep["other_alone_sharpe"], rep["sharpe"], rtol=1e-9)
    assert set(rep["ours"]) == set(ours.columns)


# ---------------------------------------------------------------------------------------------
# [SS-3, HEB-3, SO-06] the volatility target after a long flat spell
# ---------------------------------------------------------------------------------------------
def test_vol_target_can_measure_the_days_with_a_position_only():
    days = pd.bdate_range("2019-01-01", periods=500)
    held = pd.Series(True, index=days)
    held.iloc[200:400] = False
    ret = pd.Series(np.random.default_rng(1).normal(0.0, 0.012, 500), index=days).where(held, 0.0)
    back = days[400]
    assert met.vol_target(ret)[back] == 5.0                                   # the registered rule: 200 flat days read as "no risk"
    factor = met.vol_target(ret, in_position=held)
    assert factor[back] == pytest.approx(0.10 / (ret.iloc[140:200].std(ddof=1) * np.sqrt(252)), rel=1e-12)
    later = ret.copy()
    later.iloc[400:] *= 9.0
    pd.testing.assert_series_equal(met.vol_target(later, in_position=held).iloc[:401], factor.iloc[:401])      # never looks ahead


def test_the_headline_has_a_row_without_the_flat_days(market):
    """What the restart at 5x does to the result, next to the registered book and named as a sensitivity."""
    runs = {k: (r, r) for k, r in market.results.items()}
    block, series = rp.summarize_sample(runs, SLEEVES, {k: LEGS for k in SLEEVES}, market.store, COSTS)
    factor = met.vol_target(market.equal_avg, in_position=pd.DataFrame({k: r.daily["exposure"] for k, r in market.results.items()}).sum(axis=1) > 0)
    book = priced_order_by_order(market.trades, market.store, factor)
    assert (factor - market.factor).abs().max() > 0.1                          # this market has flat days, so the two factors differ
    np.testing.assert_allclose(series["combined"]["vol_targeted_net_without_flat_days"], book, atol=1e-12)
    np.testing.assert_allclose(series["combined"]["vol_targeted_net"], market.registered, atol=1e-15)
    got = block["combined"]["vol_targeted_without_flat_days"]
    assert got["net"]["sharpe"] == pytest.approx(met.summarize(book.dropna())["sharpe"], rel=1e-9) and "not registered" in got["label"]
    row = next(l for l in rp.format_table(block).splitlines() if "without flat days (not registered)" in l)
    assert f"{got['net']['sharpe']:.2f}" in row
    first = factor.first_valid_index()                                         # it needs 60 sessions with a position: other days than the registered row
    assert got["span"]["first_day"] == first > market.factor.first_valid_index() and row.endswith(f"from {first.date()} on")
    assert "combined_vol_targeted_without_flat_days" in [r["book"] for r in rp.flat_rows("in_sample", block)]

    # the holdout goes on from the sessions of the development sample: the same factor as in one long record
    cut = market.equal_avg.index[400]
    whole = rp.combine_sleeves(market.daily)["scale_without_flat_days"]
    later = rp.combine_sleeves({k: d[d.index >= cut] for k, d in market.daily.items()}, history_net={k: d[d.index < cut] for k, d in market.daily.items()})
    pd.testing.assert_series_equal(later["scale_without_flat_days"], whole[cut:])


# ---------------------------------------------------------------------------------------------
# [EA-2] a price file that ends too early
# ---------------------------------------------------------------------------------------------
def test_a_ticker_that_stops_too_early_is_an_error(market, tmp_path, monkeypatch):
    world = {"frame": market.frame, "dev_trades": market.trades, "all_trades": market.all_trades, "legs": {k: LEGS for k in SLEEVES},
             "costs": COSTS, "configs": FAKE_CONFIGS}
    short = market.frame[(market.frame["ticker"] != "WYNN") | (market.frame["date"] <= "2024-06-28")]
    with pytest.raises(RuntimeError, match="WYNN: prices end 2024-06-28, a trade needs 2024-10-"):
        run_main(monkeypatch, tmp_path, world, frame=short)


def test_an_unlocked_run_asks_for_prices_to_the_holdout_end_and_reports_the_real_last_day(market, tmp_path, monkeypatch, capsys):
    world = {"frame": market.frame, "dev_trades": market.trades, "all_trades": market.all_trades, "legs": {k: LEGS for k in SLEEVES},
             "costs": COSTS, "configs": FAKE_CONFIGS}
    frozen = tmp_path / "frozen_spec.json"
    frozen.write_text(json.dumps({"code_sha256": {"src/reproduce.py": "not this file"}, "data_sha256": {"data/model_data.csv": "not this file"}}),
                      encoding="utf-8")
    monkeypatch.setattr(s8, "FROZEN_SPEC", frozen)
    asked = {}

    def fetch(tickers, **kw):
        asked.update(kw)
        return market.frame[market.frame["ticker"].isin(tickers)].copy()
    real_setattr = monkeypatch.setattr
    monkeypatch.setattr = lambda target, name, *value, **kw: real_setattr(target, name, *((fetch,) if name == "fetch_prices" else value), **kw)
    code, head = run_main(monkeypatch, tmp_path, world, holdout=True)
    assert code == 0 and asked["need_through"] == rp.HOLDOUT_END
    assert head["out_of_sample"]["data"]["prices_used_through"] == "2025-03-31"          # the last bar there is, not HOLDOUT_END
    assert head["data"]["prices_used_through"] == "2024-12-31"
    # [HEB-4] code that is not the frozen code is named, in the file and on the screen (--quiet does not hide it)
    assert "src/reproduce.py" in head["out_of_sample"]["files_changed_since_the_holdout_freeze"]
    warning = next(line for line in capsys.readouterr().out.splitlines() if "this is NOT the frozen holdout run" in line)
    assert "data/model_data.csv" in warning                       # only five names are shown: a changed input table comes before the code files
    assert "src/reproduce.py" in pd.read_csv(tmp_path / "holdout_looks.csv")["files_changed_since_the_holdout_freeze"].item()


def test_every_look_at_the_holdout_is_written_down_before_it_happens(market, tmp_path, monkeypatch):
    """[HEB-4] headline.json shows only the last run; this list shows how many there were."""
    world = {"frame": market.frame, "dev_trades": market.trades, "all_trades": market.all_trades, "legs": {k: LEGS for k in SLEEVES},
             "costs": COSTS, "configs": FAKE_CONFIGS}
    monkeypatch.setattr(s8, "FROZEN_SPEC", tmp_path / "no_freeze_here.json")

    def crash(*args, **kwargs):
        raise OSError("stopped")
    monkeypatch.setattr(rp, "run_out_of_sample", crash)
    with pytest.raises(OSError, match="stopped"):
        run_main(monkeypatch, tmp_path, world, holdout=True)
    assert len(pd.read_csv(tmp_path / "holdout_looks.csv")) == 1                             # it was written although the run did not finish
    rp.log_holdout_look(tmp_path, ["--refresh"])                                             # the next run adds its line
    rows = pd.read_csv(tmp_path / "holdout_looks.csv")
    assert "--no-plots" in rows["arguments"].iloc[0] and rows["arguments"].iloc[1] == "--refresh"
    assert rows["files_changed_since_the_holdout_freeze"].tolist() == ["no freeze file here"] * 2


def test_no_variant_while_the_holdout_is_unlocked(tmp_path, monkeypatch, capsys):
    """[HEB-4]"""
    monkeypatch.setenv("RUN_HOLDOUT", "1")
    monkeypatch.setattr(rp, "missing_inputs", lambda *a, **kw: pytest.fail("the run went on"))
    assert rp.main(["--variant", "regime_r3", "--out", str(tmp_path)]) == 2
    assert "refused" in capsys.readouterr().out and not list(tmp_path.iterdir())


# ---------------------------------------------------------------------------------------------
# [HEB-14] --check
# ---------------------------------------------------------------------------------------------
def test_check_does_not_skip_a_lost_holdout_number_and_does_not_pass_on_nothing():
    expected = {"in_sample": {"a": {"sharpe": 0.3}}, "out_of_sample": {"sleeves": {"C20": {"net": {"sharpe": 0.1}}}}}
    lost = {"in_sample": {"a": {"sharpe": 0.3}}, "out_of_sample": {"sleeves": {"C20": {"net": {"sharpe": None}}}}}
    rows, passed = rp.compare_to_expected(lost, expected)
    assert {r[0]: r[5] for r in rows} == {"in_sample.a.sharpe": "PASS", "out_of_sample.sleeves.C20.net.sharpe": "DIFF"} and not passed
    locked = {"in_sample": {"a": {"sharpe": 0.3}}, "out_of_sample": {"status": "locked"}}
    rows, passed = rp.compare_to_expected(locked, expected)
    assert sorted(r[5] for r in rows) == ["PASS", "SKIP"] and passed
    for nothing in ({}, {"headline": expected}, {"out_of_sample": expected["out_of_sample"]}):
        assert rp.compare_to_expected(locked, nothing)[1] is False


# ---------------------------------------------------------------------------------------------
# src/step8_holdout.py: the locks of the one holdout run, and small statistics
# ---------------------------------------------------------------------------------------------
@pytest.fixture
def holdout_folder(tmp_path, monkeypatch):
    """A frozen, unlocked holdout in a temporary folder; the pipeline itself is replaced by the tests."""
    out = tmp_path / "results" / "holdout"
    out.mkdir(parents=True)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "model_data.csv").write_text("month,signal\n2025-01,1.0\n")
    pd.DataFrame({"step": ["step2_4"]}).to_csv(tmp_path / "results" / "runs.csv", index=False)
    (tmp_path / "results" / "frozen_model_v1.json").write_text(json.dumps({"selections": {}}))
    days = trading_days("2024-12-02", "2024-12-31")
    pd.DataFrame({f"{s8.cell_name(*c)}::{k}": 0.0 for c in s8.all_cells() for k in SLEEVES}, index=days).to_csv(out / "insample_daily_net.csv", index_label="date")
    for name, value in {"ROOT": tmp_path, "DATA": tmp_path / "data", "RESULTS": tmp_path / "results", "OUT_DIR": out, "GRID_HOLDOUT": out / "grid_holdout.csv",
                        "INSAMPLE_DAILY": out / "insample_daily_net.csv", "FROZEN_SPEC": tmp_path / "results" / "frozen_spec.json",
                        "HOLDOUT_STARTED": out / "holdout_started.json", "make_store": lambda last: None, "primary_configs": lambda: {k: None for k in SLEEVES},
                        "holdout_trades": lambda: ({k: [] for k in SLEEVES},) * 2 + ({k: [] for k in SLEEVES},),
                        "dev_trades": lambda md: ({k: [] for k in SLEEVES}, None)}.items():
        monkeypatch.setattr(s8, name, value, raising=False)
    monkeypatch.setattr("src.step3_costs.default_cost_model", lambda: COSTS)
    monkeypatch.setattr("src.step2_sleeves.build_legs", lambda cfg: LEGS)
    monkeypatch.setattr("src.lib.sleeves.load_model_data", pd.DataFrame)
    monkeypatch.setenv("RUN_HOLDOUT", "1")
    s8.stage_freeze()
    return tmp_path


def test_a_crashed_holdout_run_is_not_forgotten(holdout_folder, monkeypatch):
    """[HEB-5] the grid prints its results first; a crash after that must not leave the holdout looking unused."""
    runs = []

    def crash(*args, **kwargs):
        runs.append(1)
        raise OSError("disk full after the results were printed")
    monkeypatch.setattr(s8, "holdout_pipeline", crash)
    with pytest.raises(OSError):
        s8.stage_holdout()
    with pytest.raises(RuntimeError, match="started before"):
        s8.stage_holdout()
    assert runs == [1]
    assert len(pd.read_csv(holdout_folder / "results" / "runs.csv")) == 1                 # no row: runs.csv holds only the 48 results


def test_the_holdout_refuses_changed_data_before_it_reads_a_price(holdout_folder, monkeypatch):
    """[HEB-6, ML-10]"""
    monkeypatch.setattr(s8, "make_store", lambda last: pytest.fail("prices were loaded"))
    (holdout_folder / "data" / "model_data.csv").write_text("month,signal\n2025-01,-1.0\n")
    with pytest.raises(RuntimeError, match="data/model_data.csv"):
        s8.stage_holdout()
    (holdout_folder / "data" / "half_spread.csv").write_text("symbol,half_spread_bps\nMGM,0.1\n")       # a file the freeze did not have
    s8.stage_freeze()                                                                                   # nothing was run: a new freeze is fine
    (holdout_folder / "data" / "half_spread.csv").unlink()
    with pytest.raises(RuntimeError, match="data/half_spread.csv"):
        s8.stage_holdout()


def test_the_holdout_refuses_an_edited_price_file(holdout_folder, monkeypatch):
    """[HEB-6, ML-10] the manifest next to the prices does not change when a price file is edited."""
    prices = holdout_folder / "data" / "public_prices"
    prices.mkdir()
    (prices / "manifest.json").write_text('{"tickers": {}}')
    (prices / "MGM.csv").write_text("date,close\n2025-01-02,34.0\n")
    s8.stage_freeze()
    (prices / "MGM.csv").write_text("date,close\n2025-01-02,43.0\n")
    monkeypatch.setattr(s8, "make_store", lambda last: pytest.fail("prices were loaded"))
    with pytest.raises(RuntimeError, match="data/public_prices/MGM.csv"):
        s8.stage_holdout()


@pytest.mark.parametrize("marker", ["GRID_HOLDOUT", "HOLDOUT_STARTED"])
def test_no_new_freeze_after_the_holdout(holdout_folder, marker):
    """[HEB-6] nor after a run that was started and did not finish: the freeze says what that run used."""
    before = s8.FROZEN_SPEC.read_text(encoding="utf-8")
    getattr(s8, marker).write_text("cell\n")
    with pytest.raises(RuntimeError, match="already been run"):
        s8.stage_freeze()
    assert s8.FROZEN_SPEC.read_text(encoding="utf-8") == before


def test_sharpe_standard_error_uses_the_daily_sharpe():
    """[HEB-13, SO-19] simulated: the spread of the annual Sharpe of 436 days whose true value is 2."""
    r = np.random.default_rng(0).normal(2.0 / np.sqrt(252) * 0.01, 0.01, (4000, 436))
    simulated = (r.mean(axis=1) / r.std(axis=1, ddof=1) * np.sqrt(252)).std()
    assert s8.approx_sharpe_se(2.0, 436) == pytest.approx(simulated, rel=0.04)
    assert s8.approx_sharpe_se(-0.64, 436) == pytest.approx(0.7606, abs=1e-4)


def test_the_volume_cap_is_labelled_per_sleeve_and_before_leverage():
    """[HEB-11]"""
    assert "per sleeve and before the combined book's vol-target factor" in s8.grid_definition()["D53"]


def test_step8_closes_a_trade_like_the_engine_when_a_leg_stops_trading(market):
    """Follows the engine's rule for a take-over or delisting (audit EA-3)."""
    trade = make_trade("A", "2024-01", "2024-02-20 17:00", ("hold_days", 10), 1.0)
    stop = pd.Timestamp("2024-02-28")
    store = make_price_store(market.frame[(market.frame["ticker"] != "WYNN") | (market.frame["date"] <= stop)])
    with pytest.warns(UserWarning, match="A 2024-01 is closed on 2024-02-28"):
        mine, legs = s8.run_cell([trade], LEGS, store, COSTS, BASE, "plain", "open", "dev")
    with pytest.warns(UserWarning, match="WYNN has no prices after that day"):
        engine = run_trades([trade], LEGS, store, COSTS, base_notional=BASE)
    assert mine.trades["exit_at"].tolist() == ["last_bar"] and mine.trades["d1"].iloc[0] == stop and (legs["d1"] == stop).all()
    pd.testing.assert_frame_equal(mine.daily, engine.daily, check_exact=False, atol=1e-9, rtol=1e-12)


# ---------------------------------------------------------------------------------------------
# src/lib/overfit.py
# ---------------------------------------------------------------------------------------------
def test_pbo_ignores_variants_that_never_traded():
    """[SO-09] noise has a PBO near one half; flat variants next to it must not turn that into 0."""
    noise = np.random.default_rng(0).normal(0.0, 0.01, (400, 12))
    alone = overfit.pbo(noise, S=8, backend="python")
    padded = overfit.pbo(np.hstack([np.zeros((400, 6)), noise, np.zeros((400, 6))]), S=8, backend="python")
    assert padded.pbo == alone.pbo > 0.4
    with pytest.warns(UserWarning, match="fewer than two variants"):
        assert np.isnan(overfit.pbo(np.hstack([np.zeros((400, 3)), noise[:, :1]]), S=8, backend="python").pbo)


def test_trial_count_leaves_out_holdout_and_monthly_rows():
    """[SO-14]"""
    rows = [("step2_4", "A|free", "dev", {}, 0.3), ("step2_4", "A2|free", "dev (<=2024-12)", {}, 0.1), ("old", "x", None, None, 0.2),
            ("step8_holdout", "$1000k|plain|open", "holdout", {}, -0.7), ("step7_train", "ridge", "dev_primary", {"freq": "monthly"}, 0.9),
            ("step7_train", "legacy", "dev", {}, 0.8)]
    runs = pd.DataFrame([{"step": s, "sleeve": "A", "variant": v, "sample": sample, "params_json": None if p is None else json.dumps(p), "sharpe": sr}
                         for s, v, sample, p, sr in rows])
    daily = overfit.n_trials_from_runs(runs, periods_per_year=252)
    assert daily.n_trials == 3 and sorted(np.round(daily.sharpes * np.sqrt(252), 12)) == [0.1, 0.2, 0.3]
    assert overfit.n_trials_from_runs(runs.drop(columns="params_json"), periods_per_year=252).n_trials == 3
    assert overfit.n_trials_from_runs(runs).n_trials == 5                         # no frequency given: every development row
    # [SO-05] a log is only ever appended to: the old Sharpe of a one-trade variant stays in it, and a later blank does not undo it
    old_log = pd.DataFrame([{"step": "step2_4", "sleeve": "B", "variant": "B_cons|free", "sample": "dev", "n_trades": 1, "sharpe": s} for s in (8.4, None)])
    assert overfit.n_trials_from_runs(pd.concat([runs, old_log]), periods_per_year=252).n_trials == 3


def test_trial_variance_can_be_capped_at_the_luck_of_a_skilless_trial():
    """[ML-1]"""
    trials = np.r_[np.zeros(20), np.full(20, 0.25)]                               # half of the trials really work: their spread is not luck
    args = (0.25, 400, 0.0, 3.0, trials)
    paper, capped = overfit.deflated_sharpe_ratio(*args), overfit.deflated_sharpe_ratio(*args, cap_trial_variance=True)
    assert paper.variance_sr == pytest.approx(np.var(trials, ddof=1)) and paper.dsr < 0.5          # the published formula, unchanged
    assert capped.variance_sr == pytest.approx(1 / 399) and capped.dsr > 0.95
    luck = np.random.default_rng(1).normal(0.0, 0.01, 40)                         # less spread than luck would give: nothing to cap
    assert overfit.deflated_sharpe_ratio(0.1, 400, 0.0, 3.0, luck, cap_trial_variance=True) == overfit.deflated_sharpe_ratio(0.1, 400, 0.0, 3.0, luck)


def test_trade_p_value_is_the_plain_t_test():
    """[SO-07]"""
    for n in (2, 7, 33):
        x = np.random.default_rng(n).normal(0.3, 1.0, n)
        t = met.summarize(pd.Series([0.0, 0.0]), pd.Series(x))["trade_t_stat"]
        assert met.trade_p_value(t, n) == pytest.approx(sps.ttest_1samp(x, 0.0).pvalue, rel=1e-9)
    assert np.isnan(met.trade_p_value(np.nan, 1))


def test_blend_report_has_a_row_for_the_corrected_book(tmp_path, monkeypatch):
    days = trading_days("2023-01-03", "2023-12-29")
    rng = np.random.default_rng(8)
    other = pd.Series(rng.normal(0, 0.01, len(days)), index=days)
    ours = pd.DataFrame({"daily_vol_targeted": rng.normal(0, 0.01, len(days))}, index=days)
    ours["daily_vol_targeted_scaling_costs_charged"] = ours["daily_vol_targeted"] - 1e-4
    ours.to_csv(tmp_path / "combined_daily_returns.csv", index_label="date")
    pd.DataFrame({"date": days, "ticker": "SPY"}).to_csv(tmp_path / "ohlcv_daily.csv", index=False)
    monkeypatch.setattr(bf, "TABLES", tmp_path)
    monkeypatch.setattr(bf, "DATA", tmp_path)
    monkeypatch.setattr(bf, "run_dual_ma", lambda *a, **kw: other)
    monkeypatch.setattr(bf, "run_portfolio_momentum", lambda *a, **kw: other)
    bf.main()
    rep = pd.read_csv(tmp_path / "blend_framework_report.csv")
    assert rep["ours"].tolist() == ["daily_vol_targeted", "daily_vol_targeted_scaling_costs_charged"]
    assert rep["sharpe"].iloc[1] < rep["sharpe"].iloc[0]
