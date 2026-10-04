"""
tests/test_conf_c4_consistency.py -- tests for src/conf_c4_consistency.py (CONFIDENCE PACK item C4: the
consistency grid of sign and t for each primary sleeve).

All SYNTHETIC: no real results file, signal or price is read. The synthetic world comes from
tests/test_conf_c3_permutation.py. What is checked:

  1. Cell arithmetic on hand-built trade tables: mean and t of the net P&L per trade (|weight| x net return)
     and per unit of weight against scipy / src.lib.metrics.summarize, skipped rows ignored, the signal-month
     window of the sub-period cells (inclusive bounds), the sign convention.
  2. Same-sign counting: positive and negative references, a zero cell, unavailable / erroring / empty cells
     excluded from the counts, the |t| >= 2 count, the ALL row.
  3. The grid on a synthetic backend with the REAL engine: every cell is what its definition says (sub-periods
     slice the primary run, leg cells change only the long basket, config cells run their own trades), a
     missing config is reported rather than invented, one broken cell does not hide the others, the primary
     must succeed, and nothing after the development sample is accepted.
  4. The report wording and main() end to end (outputs to tmp_path, run-log calls recorded not performed).

Run:  python -m pytest tests/test_conf_c4_consistency.py -q
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src import conf_c3_permutation as c3
from src import conf_c4_consistency as c4
from src.lib.metrics import summarize
from tests.test_conf_c3_permutation import make_backend

@pytest.fixture(autouse=True, scope="module")
def _few_blas_threads():
    """Keep numpy's BLAS pool small on the shared machine (the arrays here are tiny)."""
    with c3.limit_threads():
        yield


# =================================================================================================
# 1. Cell arithmetic
# =================================================================================================
def trade_table(weights, nets, months=None, skipped=None) -> pd.DataFrame:
    n = len(weights)
    months = months or [str(m) for m in pd.period_range("2022-01", periods=n, freq="M")]
    return pd.DataFrame({"signal_month": months, "weight": weights, "net_ret": nets,
                         "skipped_reason": skipped or [""] * n,
                         "d1": pd.Timestamp("2023-06-01")})


def test_cell_stats_by_hand():
    w = [1.0, 0.5, 2.0, 1.5]
    net = [0.010, -0.004, 0.003, -0.002]
    s = c4.cell_stats(trade_table(w, net))
    pnl = np.abs(w) * np.array(net)                                     # [0.010, -0.002, 0.006, -0.003]
    assert s["n_trades"] == 4
    assert s["mean_pnl_bp"] == pytest.approx(27.5)                      # (0.010 - 0.002 + 0.006 - 0.003) / 4 = 2.75e-3
    assert s["mean_pnl_bp"] == pytest.approx(1e4 * pnl.mean())
    assert s["t_pnl"] == pytest.approx(stats.ttest_1samp(pnl, 0.0).statistic)
    assert s["mean_unit_bp"] == pytest.approx(17.5)                     # (0.010 - 0.004 + 0.003 - 0.002) / 4 = 1.75e-3
    assert s["t_unit"] == pytest.approx(stats.ttest_1samp(net, 0.0).statistic)
    assert s["hit_rate"] == pytest.approx(0.5) and s["sign"] == 1
    # the project's own summary agrees on the per-unit numbers
    ref = summarize(pd.Series(dtype=float), pd.Series(net))
    assert s["mean_unit_bp"] == pytest.approx(1e4 * ref["mean_trade"]) and s["t_unit"] == pytest.approx(ref["trade_t_stat"])


def test_cell_stats_ignores_skipped_and_non_finite_rows_and_handles_empty():
    t = trade_table([1.0, 1.0, 1.0, 1.0], [0.01, 0.99, np.nan, -0.01],
                    skipped=["", "leg_fill_mismatch", "", ""])
    s = c4.cell_stats(t)
    assert s["n_trades"] == 2                                           # the skipped row and the NaN row are out
    assert s["mean_pnl_bp"] == pytest.approx(0.0) and s["sign"] == 0
    empty = c4.cell_stats(trade_table([], []))
    assert empty["n_trades"] == 0 and math.isnan(empty["mean_pnl_bp"]) and empty["sign"] == 0
    assert c4.cell_stats(None)["n_trades"] == 0
    neg = c4.cell_stats(trade_table([2.0, 1.0], [-0.01, -0.02]))
    assert neg["sign"] == -1 and neg["mean_pnl_bp"] == pytest.approx(-200.0) and neg["hit_rate"] == 0.0
    one = c4.cell_stats(trade_table([1.0], [0.01]))
    assert one["n_trades"] == 1 and math.isnan(one["t_pnl"]) and one["sign"] == 1      # no t statistic from one trade


def test_pnl_follows_the_weight_but_unit_return_does_not():
    # same net return per unit, very different sizing: the P&L view weights by |w|, the unit view does not
    small = c4.cell_stats(trade_table([0.1, 0.1, 2.0], [-0.02, -0.02, 0.01]))
    assert small["mean_unit_bp"] < 0 and small["mean_pnl_bp"] > 0          # unit: negative on average; P&L: the big trade wins


def test_period_slice_bounds_are_inclusive_and_chronological():
    months = ["2015-12", "2016-01", "2019-12", "2020-01", "2021-12", "2022-01", "2024-12", "2025-01"]
    t = trade_table([1.0] * 8, [0.01] * 8, months=months)
    assert list(c4.period_slice(t, "2016-01", "2019-12")["signal_month"]) == ["2016-01", "2019-12"]
    assert list(c4.period_slice(t, "2022-01", "2024-12")["signal_month"]) == ["2022-01", "2024-12"]
    assert len(c4.period_slice(t, "2030-01", "2030-12")) == 0


# =================================================================================================
# 2. Same-sign counting
# =================================================================================================
def cell(sleeve, name, kind, mean, t, n=20, status="ok"):
    row = {c: None for c in c4.COLUMNS}
    row.update(sleeve=sleeve, cell=name, label=name, kind=kind, config_run=name, status=status, n_trades=n,
               mean_pnl_bp=mean, t_pnl=t, mean_unit_bp=mean, t_unit=t, sign=int(np.sign(mean)) if mean == mean else 0)
    return row


def grid(rows) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=c4.COLUMNS)
    for col in ("n_trades", "mean_pnl_bp", "t_pnl", "mean_unit_bp", "t_unit", "sign"):
        df[col] = pd.to_numeric(df[col])
    return c4.apply_reference(df)


def test_same_sign_counts_positive_reference():
    cells = grid([
        cell("A", "full", "reference", 10.0, 1.5),
        cell("A", "p2016_19", "period", 5.0, 0.8),                      # same sign
        cell("A", "p2022_24", "period", -3.0, -0.4),                    # opposite
        cell("A", "mgm_only", "legs", 8.0, 2.5),                        # same sign and clear
        cell("A", "wynn_only", "legs", 0.0, 0.0),                       # exactly zero: not the same sign, not positive
        cell("A", "hedge_spy", "config", 4.0, 2.2, status="config not found"),   # unavailable
        cell("A", "skip_covid_base", "config", 6.0, 1.0, status="error"),         # unavailable
        cell("A", "skip_covid_window_trades", "config", 7.0, 1.0, n=0, status="no trades"),   # no trades: unavailable
        cell("A", "skip_regime_rt", "config", 9.0, -2.4),                          # same sign, |t| >= 2 counts as clear
        cell("A", "inperson_scaled", "config", -1.0, -0.2),
    ])
    assert cells.loc[cells["cell"] == "full", "same_sign"].iloc[0] is None           # the reference is not counted against itself
    assert cells.set_index("cell")["same_sign"].to_dict() == {
        "full": None, "p2016_19": True, "p2022_24": False, "mgm_only": True, "wynn_only": False, "hedge_spy": None,
        "skip_covid_base": None, "skip_covid_window_trades": None, "skip_regime_rt": True, "inperson_scaled": False}
    summ = c4.summarize_grid(cells)
    a = summ[summ["sleeve"] == "A"].iloc[0]
    # used: p2016_19, p2022_24, mgm_only, wynn_only, skip_regime_rt, inperson_scaled; same sign: p2016, mgm, regime;
    # positive: p2016, mgm, regime (wynn's 0.0 is not positive); clear (|t| >= 2) and same sign: mgm, regime
    assert (a["n_cells"], a["n_same_sign"], a["n_positive"], a["n_clear_same_sign"], a["n_unavailable"]) == (6, 3, 3, 2, 3)
    assert a["ref_sign"] == 1 and a["ref_mean_pnl_bp"] == 10.0 and a["ref_n_trades"] == 20
    assert "hedge_spy (config not found)" in a["unavailable"] and "skip_covid_base (error)" in a["unavailable"]
    assert "skip_covid_window_trades (no trades)" in a["unavailable"]


def test_same_sign_counts_negative_and_zero_references():
    neg = grid([cell("B_live", "full", "reference", -6.0, -1.0), cell("B_live", "p2016_19", "period", -2.0, -0.3),
                cell("B_live", "p2022_24", "period", 4.0, 0.5), cell("B_live", "mgm_only", "legs", -9.0, -2.6)])
    a = c4.summarize_grid(neg).iloc[0]
    assert (a["n_cells"], a["n_same_sign"], a["n_positive"], a["n_clear_same_sign"]) == (3, 2, 1, 1)
    zero = grid([cell("C20", "full", "reference", 0.0, 0.0), cell("C20", "p2016_19", "period", 2.0, 0.3),
                 cell("C20", "p2022_24", "period", -2.0, -0.3)])
    z = c4.summarize_grid(zero).iloc[0]
    assert z["ref_sign"] == 0 and z["n_same_sign"] == 0 and z["n_cells"] == 2 and z["n_positive"] == 1


def test_all_row_sums_the_sleeves():
    cells = pd.concat([
        grid([cell("A", "full", "reference", 10.0, 1.0), cell("A", "p2016_19", "period", 5.0, 0.5), cell("A", "p2022_24", "period", -1.0, -0.1)]),
        grid([cell("C20", "full", "reference", -4.0, -0.9), cell("C20", "p2016_19", "period", -2.0, -0.3),
              cell("C20", "p2022_24", "period", -3.0, -2.2), cell("C20", "mgm_only", "legs", 1.0, 0.1, status="config not found")])],
        ignore_index=True)
    summ = c4.summarize_grid(cells)
    assert list(summ["sleeve"]) == ["A", "C20", "ALL"]
    allrow = summ[summ["sleeve"] == "ALL"].iloc[0]
    assert (allrow["n_cells"], allrow["n_same_sign"], allrow["n_positive"], allrow["n_clear_same_sign"], allrow["n_unavailable"]) == (4, 3, 1, 1, 1)


# =================================================================================================
# 3. The grid on a synthetic backend with the real engine
# =================================================================================================
Z = np.array([-1.8, 0.3, 1.4, -0.2, 2.1, -1.3, 0.9, -0.5, 1.1, 0.1])
SYNTH_CELLS = [
    ("full", "primary spec", "reference", None),
    ("p2016_19", "first half", "period", ("2022-02", "2022-07")),
    ("p2022_24", "second half", "period", ("2022-08", "2022-12")),
    ("mgm_only", "AAA-only long leg", "legs", ["AAA"]),
    ("wynn_only", "BBB-only long leg", "legs", ["BBB"]),
    ("hedge_spy", "SPY beta-neutral hedge", "config", "spy_beta"),
    ("skip_covid_base", "skip_covid_base", "config", "skip_covid_base"),
    ("skip_covid_window_trades", "skip_covid_window_trades", "config", "skip_covid_window_trades"),
    ("skip_regime_rt", "skip_regime_rt", "config", "skip_regime_rt"),
    ("inperson_scaled", "inperson_scaled", "config", "inperson_scaled"),
]


def grid_backend(with_regime: bool = False):
    """Configs A / B_live / C20 over the synthetic world, plus variants with their own trades and legs:
    <name>_spy_beta (SPY beta hedge), <name>_skip_covid_base (drops two months), <name>_skip_covid_window_trades
    (drops four). The regime / in-person configs exist only if with_regime."""
    base = make_backend(z=Z, n_months=10)
    inner = base.build_trades

    def build_trades(cfg, md):
        return [t for t in inner(cfg, md) if t.signal_month not in cfg.get("drop", ())]

    configs = {}
    for name, sleeve in (("A", "A"), ("B_live", "B"), ("C20", "C")):
        configs[name] = {**base.configs["S"], "name": name, "sleeve": sleeve}
        configs[f"{name}_spy_beta"] = {**configs[name], "name": f"{name}_spy_beta", "primary": False, "hedge": ["SPY"], "hedge_mode": "beta"}
        configs[f"{name}_skip_covid_base"] = {**configs[name], "name": f"{name}_skip_covid_base", "primary": False, "drop": ("2022-03", "2022-04")}
        configs[f"{name}_skip_covid_window_trades"] = {**configs[name], "name": f"{name}_skip_covid_window_trades", "primary": False,
                                                       "drop": ("2022-02", "2022-03", "2022-04", "2022-05")}
        if with_regime:
            configs[f"{name}_skip_regime_rt"] = {**configs[name], "name": f"{name}_skip_regime_rt", "primary": False, "drop": ("2022-06",)}
            configs[f"{name}_inperson_scaled"] = {**configs[name], "name": f"{name}_inperson_scaled", "primary": False}
    return dataclasses.replace(base, configs=configs, build_trades=build_trades)


@pytest.fixture(scope="module")
def grid_a():
    """Sleeve A's grid, computed once (the synthetic cells defined above)."""
    backend = grid_backend()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(c4, "CELLS", SYNTH_CELLS)
        cells = c4.run_sleeve_grid(backend, "A", say=lambda *_: None)
    return backend, cells


def test_grid_cells_are_what_their_definitions_say(grid_a):
    backend, cells = grid_a
    assert list(cells["cell"]) == [c[0] for c in SYNTH_CELLS] and set(cells["sleeve"]) == {"A"}
    by = cells.set_index("cell")
    cfg = backend.configs["A"]
    legs = backend.build_legs(cfg)
    trades = backend.build_trades(cfg, backend.md)
    res = backend.run_trades(trades, legs, backend.prices, backend.cost_model, base_notional=backend.base_notional, sample="dev")
    ok = res.trades[res.trades["skipped_reason"] == ""]
    # reference cell = the primary run, numbers recomputed here through the project's own summarize()
    ref = summarize(res.daily["net_ret"], ok["net_ret"])
    assert by.loc["full", "n_trades"] == 10 == len(ok)
    assert by.loc["full", "mean_unit_bp"] == pytest.approx(1e4 * ref["mean_trade"]) and by.loc["full", "t_unit"] == pytest.approx(ref["trade_t_stat"])
    assert by.loc["full", "sharpe_daily"] == pytest.approx(ref["sharpe"], abs=1e-9)
    pnl = (ok["weight"].abs() * ok["net_ret"]).to_numpy()
    assert by.loc["full", "mean_pnl_bp"] == pytest.approx(1e4 * pnl.mean()) and by.loc["full", "t_pnl"] == pytest.approx(stats.ttest_1samp(pnl, 0.0).statistic)
    # sub-period cells slice the primary run by signal month; no daily Sharpe of their own
    months = ok["signal_month"].astype(str)
    assert by.loc["p2016_19", "n_trades"] == int(((months >= "2022-02") & (months <= "2022-07")).sum()) == 6
    assert by.loc["p2022_24", "n_trades"] == 4 and pd.isna(by.loc["p2016_19", "sharpe_daily"])
    first = ok[(months >= "2022-02") & (months <= "2022-07")]
    assert by.loc["p2016_19", "mean_unit_bp"] == pytest.approx(1e4 * first["net_ret"].mean())
    # leg cells: same trades and hedge, one name only -> different results, same trade count
    for name, sym in (("mgm_only", "AAA"), ("wynn_only", "BBB")):
        res2 = backend.run_trades(trades, dataclasses.replace(legs, long_basket=[sym]), backend.prices, backend.cost_model,
                                  base_notional=backend.base_notional, sample="dev")
        assert by.loc[name, "n_trades"] == int((res2.trades["skipped_reason"] == "").sum()) == 10
        assert by.loc[name, "mean_unit_bp"] == pytest.approx(1e4 * res2.trades["net_ret"].mean())
        assert by.loc[name, "mean_unit_bp"] != pytest.approx(by.loc["full", "mean_unit_bp"])
        assert by.loc[name, "config_run"] == f"A[long={sym}]"
    # config cells run their own trades / legs
    assert by.loc["hedge_spy", "n_trades"] == 10 and by.loc["hedge_spy", "config_run"] == "A_spy_beta"
    assert by.loc["skip_covid_base", "n_trades"] == 8 and by.loc["skip_covid_window_trades", "n_trades"] == 6
    spy_res = backend.run_trades(trades, backend.build_legs(backend.configs["A_spy_beta"]), backend.prices, backend.cost_model,
                                 base_notional=backend.base_notional, sample="dev")
    assert by.loc["hedge_spy", "mean_unit_bp"] == pytest.approx(1e4 * spy_res.trades["net_ret"].mean())
    # configs Step 2 does not have are reported, not invented
    for name in ("skip_regime_rt", "inperson_scaled"):
        assert by.loc[name, "status"] == "config not found" and by.loc[name, "n_trades"] == 0
        assert by.loc[name, "config_run"] == f"A_{name}" and by.loc[name, "same_sign"] is None
    # same_sign agrees with the means
    ref_sign = int(by.loc["full", "sign"])
    for name in ("p2016_19", "p2022_24", "mgm_only", "wynn_only", "hedge_spy", "skip_covid_base", "skip_covid_window_trades"):
        assert bool(by.loc[name, "same_sign"]) == (int(np.sign(by.loc[name, "mean_pnl_bp"])) == ref_sign)
    small = by[(by["status"] == "ok") & (by["n_trades"] < c4.MIN_TRADES)]          # fewer than 10 trades -> flagged
    assert len(small) >= 3 and (small["flag"] == f"n<{c4.MIN_TRADES}").all()
    assert pd.isna(by.loc["full", "flag"]) or by.loc["full", "flag"] in ("", None)    # exactly 10 trades is enough


def test_grid_with_regime_configs_runs_them_like_any_other_cell():
    backend = grid_backend(with_regime=True)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(c4, "CELLS", SYNTH_CELLS[:1] + SYNTH_CELLS[-2:])
        cells = c4.run_sleeve_grid(backend, "A", say=lambda *_: None)
    by = cells.set_index("cell")
    assert by.loc["skip_regime_rt", "status"] == "ok" and by.loc["skip_regime_rt", "n_trades"] == 9
    assert by.loc["inperson_scaled", "status"] == "ok" and by.loc["inperson_scaled", "n_trades"] == 10


def test_one_broken_cell_does_not_hide_the_others_but_the_reference_must_work():
    backend = grid_backend()
    real_build = backend.build_trades

    def build(cfg, md):
        if cfg["name"] == "A_spy_beta":
            raise ValueError("boom in the builder")
        return real_build(cfg, md)

    broken = dataclasses.replace(backend, build_trades=build)
    lines = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(c4, "CELLS", SYNTH_CELLS[:1] + SYNTH_CELLS[3:7])
        cells = c4.run_sleeve_grid(broken, "A", say=lines.append)
    by = cells.set_index("cell")
    assert by.loc["hedge_spy", "status"] == "error" and "boom in the builder" in by.loc["hedge_spy", "note"]
    assert by.loc["full", "status"] == "ok" and by.loc["mgm_only", "status"] == "ok" and by.loc["skip_covid_base", "status"] == "ok"
    assert any("ERROR ValueError: boom in the builder" in line for line in lines)
    # ... but a broken PRIMARY run stops the whole grid
    def build_primary_broken(cfg, md):
        if cfg["name"] == "A":
            raise ValueError("primary broke")
        return real_build(cfg, md)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(c4, "CELLS", SYNTH_CELLS)
        with pytest.raises(ValueError, match="primary broke"):
            c4.run_sleeve_grid(dataclasses.replace(backend, build_trades=build_primary_broken), "A", say=lambda *_: None)


def test_a_trade_ending_after_the_dev_sample_is_refused():
    backend = grid_backend()

    class Res:
        def __init__(self):
            self.trades = pd.DataFrame({"skipped_reason": [""], "signal_month": ["2024-12"], "weight": [1.0], "net_ret": [0.01],
                                        "d1": [pd.Timestamp("2025-01-06")]})
            self.daily = pd.DataFrame({"net_ret": [0.001, -0.001]})

    late = dataclasses.replace(backend, run_trades=lambda *a, **k: Res())
    with pytest.raises(RuntimeError, match="D20"):
        c4.run_sleeve_grid(late, "A", say=lambda *_: None)


def test_config_cells_are_compared_with_the_step3_table(grid_a, tmp_path):
    backend, cells = grid_a
    full = cells[cells["cell"] == "full"].iloc[0]
    p = tmp_path / "sleeves_net.csv"
    pd.DataFrame({"config": ["A", "A_spy_beta"], "cost_variant": ["net", "net"],
                  "sharpe": [full["sharpe_daily"], 123.0], "n_trades": [10, 10]}).to_csv(p, index=False)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(c4, "CELLS", SYNTH_CELLS[:1] + SYNTH_CELLS[5:6])
        again = c4.run_sleeve_grid(backend, "A", say=lambda *_: None, sleeves_net_path=p)
    by = again.set_index("cell")
    assert by.loc["full", "step3_check"] == "match"
    assert by.loc["hedge_spy", "step3_check"].startswith("MISMATCH")        # deliberately wrong Sharpe in the file


def test_run_c4_covers_every_primary_sleeve_and_the_all_row():
    backend = grid_backend()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(c4, "CELLS", SYNTH_CELLS[:5])
        cells, summ = c4.run_c4(backend, say=lambda *_: None)
    assert list(summ["sleeve"]) == ["A", "B_live", "C20", "ALL"]
    assert set(cells["sleeve"]) == {"A", "B_live", "C20"} and len(cells) == 15
    assert int(summ[summ["sleeve"] == "ALL"]["n_cells"].iloc[0]) == int(summ[summ["sleeve"] != "ALL"]["n_cells"].sum()) == 12


# =================================================================================================
# 4. Report and main()
# =================================================================================================
# the config cells of the real grid after the D47/D48 retrain (names as in src/step2_sleeves.py)
ALL_CONFIG_SUFFIXES = ("spy_beta", "regime_casino_reopen", "regime_r3", "regime_base_guard", "regime_covid_flat_to_2021",
                       "regime_d4_old", "skip_covid_base", "skip_covid_window_trades", "inperson_scaled")


def test_grid_names_match_step2_configs_that_exist_today():
    """The config cells are looked up as '<sleeve config>_<suffix>'. Check the three suffixes Step 2 already
    defines really exist for every primary sleeve (read-only look at the module; the regime / in-person
    configs are added later by the final wave and are optional here)."""
    try:
        from src import step2_sleeves
    except Exception as exc:                                              # another job may be mid-edit
        pytest.skip(f"src.step2_sleeves not importable right now: {exc}")
    names = {cfg["name"] for cfg in step2_sleeves.CONFIGS}
    for sleeve in c4.PRIMARY_SLEEVES:
        assert sleeve in names
        for suffix in ALL_CONFIG_SUFFIXES:
            assert f"{sleeve}_{suffix}" in names, f"{sleeve}_{suffix} missing from Step 2"
    wanted = {arg for _c, _l, kind, arg in c4.CELLS if kind == "config"}
    assert wanted == set(ALL_CONFIG_SUFFIXES)


def test_pre_registered_cells_are_all_there():
    ids = [c[0] for c in c4.CELLS]
    assert ids == ["full", "p2016_19", "p2022_24", "mgm_only", "wynn_only", "hedge_spy", "regime_casino_reopen",
                   "regime_r3", "regime_base_guard", "regime_covid_flat_to_2021", "regime_d4_old", "skip_covid_base",
                   "skip_covid_window_trades", "inperson_scaled"]
    assert dict((c[0], c[3]) for c in c4.CELLS if c[2] == "period") == {"p2016_19": ("2016-01", "2019-12"), "p2022_24": ("2022-01", "2024-12")}
    assert dict((c[0], c[3]) for c in c4.CELLS if c[2] == "legs") == {"mgm_only": ["MGM"], "wynn_only": ["WYNN"]}


def test_markdown_wording_follows_the_numbers(tmp_path):
    cells = pd.concat([
        grid([cell("A", "full", "reference", 12.0, 1.4), cell("A", "p2016_19", "period", 6.0, 0.7), cell("A", "p2022_24", "period", -2.0, -0.2),
              cell("A", "skip_regime_rt", "config", 0.0, 0.0, n=0, status="config not found")]),
        grid([cell("C20", "full", "reference", -5.0, -1.1), cell("C20", "p2016_19", "period", -3.0, -2.5, n=8)])], ignore_index=True)
    cells.loc[(cells["sleeve"] == "C20") & (cells["cell"] == "p2016_19"), "flag"] = "n<10"
    summ = c4.summarize_grid(cells)
    text = c4.write_markdown(cells, summ, tmp_path / "c4.md", seconds=7).read_text(encoding="utf-8")
    assert "1 of 2 other cells have the same sign; 1 of 2 are positive; 0 share the sign with |t| >= 2" in text
    assert "1 of 1 other cells have the same sign; 0 of 1 are positive; 1 share the sign with |t| >= 2" in text
    assert "1 cell(s) not available (skip_regime_rt (config not found))" in text
    assert "no p-value" in text and "Simonsohn" in text and "10.1038/s41562-020-0912-z" in text and "Steegen" in text
    assert "Compute: 7 s" in text and "### A" in text and "### C20" in text and "n<10" in text


def test_main_dry_run_and_end_to_end(tmp_path, capsys, monkeypatch):
    class Boom:
        def __getattr__(self, name):
            raise AssertionError("dry run must not touch the backend")

    assert c4.main(["--dry-run"], backend=Boom(), out_dir=tmp_path, results_dir=tmp_path) is None
    text = capsys.readouterr().out
    assert "engine runs: 36 (1 reference + 2 leg cells + 9 config cells per sleeve)" in text and "months 2016-01..2019-12" in text
    assert list(tmp_path.iterdir()) == []

    monkeypatch.setattr(c4, "CELLS", SYNTH_CELLS)
    logged = []
    out = c4.main([], backend=grid_backend(with_regime=True), out_dir=tmp_path, results_dir=tmp_path,
                  log_run_fn=lambda **kw: logged.append(kw) or "id", sleeves_net_path=tmp_path / "none.csv")
    cells, summ = out
    csv = pd.read_csv(tmp_path / "conf_c4_consistency.csv")
    assert list(csv.columns) == c4.COLUMNS and len(csv) == 30 and len(cells) == 30
    s = pd.read_csv(tmp_path / "conf_c4_summary.csv")
    assert list(s["sleeve"]) == ["A", "B_live", "C20", "ALL"] and (s[s["sleeve"] != "ALL"]["n_cells"] == 9).all()
    md = (tmp_path / "conf_c4_consistency.md").read_text(encoding="utf-8")
    assert "## Bottom line" in md and "### B_live" in md and "Specification curve analysis" in md
    assert [k["variant"] for k in logged] == ["c4_consistency_A", "c4_consistency_B_live", "c4_consistency_C20"]
    assert all(k["step"] == "confidence" and k["primary"] is False and k["sample"] == "dev" for k in logged)
    assert all(set(k["metrics"]) == {"n_trades"} for k in logged)             # no Sharpe in the run log
