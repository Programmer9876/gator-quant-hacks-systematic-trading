"""
test_step7_v1_core.py -- model v1: effective n (active months only), the common window, IC on the same window,
the Deflated Sharpe Ratio inputs, PBO on active rows, the verdict line, and the B1-equals-Sleeve-A canary.

Code prepared AHEAD of the real run; tested on SYNTHETIC trade tables (tests/test_step7_support.py: tables
written by the real Step 2 / Step 3 code over a fake engine whose true returns are known). The walk-forward
uses the numpy ORACLE trainer (same purge + embargo protocol, ridge) so these tests need no trainer binary;
the real trainers are exercised in tests/test_step7_v1_leakage.py and tests/test_step7_v1_parity_cli.py.
Every recomputation below is done from the published PREDICTIONS table with independent code (pandas /
scipy / src.lib.overfit), not by calling the functions under test.

Run: python -m pytest -q tests/test_step7_v1_core.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import rankdata, spearmanr

import src.step7_train as s7
from src.lib import overfit, runlog
from tests.test_step7_support import make_world, oracle_walkforward

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")

REPS = dict(boot_reps=60, boot_block=4, perm_reps=300, seed=7)


def _seed_runs(path: Path) -> list:
    """runs.csv as it looks mid-project: v0 monthly rows (legacy: plain names, no freq tag), daily-return
    sleeves of Steps 2-4 (no freq tag / freq=daily), another step's explicitly monthly row, a row with no Sharpe."""
    rows = []

    def add(step, sleeve, variant, sharpe, params):
        r = {c: "" for c in runlog.COLUMNS}
        r.update(run_id=f"x{len(rows)}", step=step, sleeve=sleeve, variant=variant, sharpe=sharpe,
                 params_json=json.dumps(params))
        rows.append(r)

    for k, sh in enumerate([0.10, -0.20, 0.30]):                           # legacy v0 (target_proxy)
        add("step7_train", "model", f"ridge_F{k}", sh, {"model": "ridge", "target": "target_proxy", "tag": "v0"})
    for k in range(5):                                                      # daily-return sleeves (other frequency)
        add("step2", "A", f"cfg{k}", 0.7 + 0.1 * k, {"cost_model": "zero_gross"})
    add("step3", "A", "A:net", 0.9, {"freq": "daily"})
    add("step9_other", "x", "monthly_thing", 0.40, {"freq": "monthly"})     # explicitly monthly, other step
    add("step1_event_study", "x", "no_sharpe", "", {})                      # not scored at all
    pd.DataFrame(rows, columns=runlog.COLUMNS).to_csv(path, index=False)
    return [0.10, -0.20, 0.30, 0.40]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return make_world(tmp_path_factory.mktemp("core_world"))


@pytest.fixture(scope="module")
def core(world, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("core_run")
    old = (s7.TMP_DIR, s7.HEAVY_BACKEND, runlog.RUNS_CSV)
    s7.TMP_DIR, s7.HEAVY_BACKEND, runlog.RUNS_CSV = tmp / "tmp_ml", "python", tmp / "runs.csv"
    seeded = _seed_runs(tmp / "runs.csv")
    captured = {}
    orig_pbo = s7.run_pbo

    def spy(matrix_df, s):
        captured.setdefault("matrices", []).append((matrix_df.copy(), s))
        return orig_pbo(matrix_df, s)

    s7.run_pbo = spy
    try:
        res = s7.run_step7(world.features_csv, world.catalog_csv, s7.ENGINE_NET, "core", tables_dir=world.tables_dir,
                           model_data_csv=world.model_data_csv,
                           casino_index_csv=world.casino_csv, models=["ridge"], walkforward_fn=oracle_walkforward,
                           backend="python", parity="none", out_tables=tmp / "tables", out_plots=tmp / "plots",
                           out_results=tmp / "results", **REPS)
    finally:
        s7.run_pbo = orig_pbo
        s7.TMP_DIR, s7.HEAVY_BACKEND, runlog.RUNS_CSV = old
    res["_tmp"], res["_seeded"], res["_pbo"] = tmp, seeded, captured
    return res


def _windowed(core):
    p = core["predictions_df"]
    return p[p["in_window"]]


# ----------------------------------------------------------------------------------------------
# small pure functions, by hand
# ----------------------------------------------------------------------------------------------
def test_first_active_and_common_window_start():
    assert s7.first_active_index([np.nan, np.nan, 0.3, 1.0]) == 2
    assert s7.first_active_index([np.nan, np.nan]) is None
    assert s7.common_window_start({"a": 3, "b": 7, "c": None}) == 7
    assert s7.common_window_start({"a": None}) is None
    realised = np.array([True, False, True, True, True, False])
    np.testing.assert_array_equal(s7.window_mask(6, 2, realised), [False, False, True, True, True, False])
    assert not s7.window_mask(6, None, realised).any()


def test_compute_trial_metrics_counts_only_the_masked_months():
    y = np.array([0.02, -0.01, 0.03, 0.00, 0.01, np.nan])
    weight = np.array([1.0, -1.0, 1.0, 0.0, 2.0, 1.0])
    pred = np.array([0.5, -0.2, 0.9, 0.0, 0.1, 0.3])
    mask = np.array([False, False, True, True, True, True])           # window starts at row 2; row 5 has no target
    m = s7.compute_trial_metrics(y, pred, weight, mask=mask)
    pnl = np.array([0.03, 0.0, 0.02])                                  # rows 2, 3, 4
    assert m["n_obs"] == 3 and m["n_flat"] == 1                        # the flat month INSIDE the window counts
    assert m["mean"] == pytest.approx(pnl.mean())
    assert m["sharpe"] == pytest.approx(pnl.mean() / pnl.std(ddof=1) * math.sqrt(12))
    assert m["hit_rate"] == pytest.approx(1.0)                         # traded months only: rows 2 and 4, both > 0
    assert m["ic"] == pytest.approx(spearmanr(pred[2:5], y[2:5]).correlation)
    assert m["pnl"].iloc[:2].isna().all() and m["pnl"].iloc[5] != m["pnl"].iloc[5]    # NaN outside the mask, never 0


def test_zero_padding_would_have_changed_the_numbers_so_it_is_gone():
    y = np.array([0.01, 0.02, -0.01, 0.03, 0.02, -0.02])
    w = np.array([0.0, 0.0, 1.0, 1.0, -1.0, 1.0])                      # warm-up zeros, then 4 active months
    active = s7.compute_trial_metrics(y, y, w, mask=np.array([False, False, True, True, True, True]))
    padded = s7.compute_trial_metrics(y, y, w)                         # the v0 way: warm-up zeros counted as months
    assert active["n_obs"] == 4 and padded["n_obs"] == 6
    assert active["sharpe"] != pytest.approx(padded["sharpe"])
    pnl = np.array([-0.01, 0.03, -0.02, -0.02])
    assert active["sharpe"] == pytest.approx(pnl.mean() / pnl.std(ddof=1) * math.sqrt(12))


def test_min_detectable_sharpe_and_standard_error_formulae():
    assert s7.min_detectable_sharpe(66) == pytest.approx((1.959964 + 0.841621) / math.sqrt(66 / 12), rel=1e-5)
    assert s7.min_detectable_sharpe(16) > 2.3 > s7.min_detectable_sharpe(66)
    assert np.isnan(s7.min_detectable_sharpe(1))
    assert s7.sharpe_standard_error(0.0, 48) == pytest.approx(math.sqrt(12 / 48))        # Lo (2002), SR = 0
    assert s7.sharpe_standard_error(1.0, 48) > s7.sharpe_standard_error(0.0, 48)


@pytest.mark.parametrize("n_rows,expected", [(200, 16), (60, 14), (20, 4), (18, 4), (15, 2)])
def test_choose_pbo_s(n_rows, expected):
    assert s7.choose_pbo_s(n_rows) == expected


# ----------------------------------------------------------------------------------------------
# effective n and the common window
# ----------------------------------------------------------------------------------------------
def test_every_trial_reports_the_same_effective_n_equal_to_the_active_window(core):
    td = core["trials_df"].query("status == 'ok'")
    assert {"B1", "B2"} <= set(td["trial_id"]) and len(td) == 8
    w = _windowed(core)
    n_window = w[w["trial_id"] == "B1"]["y"].notna().sum()
    assert n_window == core["n_active"] > 0
    assert (td["n_obs"] == n_window).all()
    # the headline n is NOT the number of months with a target: far fewer, because of the warm-up
    all_realised = core["predictions_df"].query("trial_id == 'B1'")["y"].notna().sum()
    assert core["n_active"] < all_realised - 20


def test_common_window_starts_at_the_latest_first_active_month(core):
    p = core["predictions_df"]
    first_active = {}
    for tid, g in p.groupby("trial_id"):
        g = g.reset_index(drop=True)
        first_active[tid] = g.index[g["z"].notna()][0]
    start_row = max(first_active.values())
    g = p[p["trial_id"] == "B1"].reset_index(drop=True)
    assert g.loc[start_row, "data_month"] == core["common_start_month"]
    in_window = g["in_window"].to_numpy()
    assert not in_window[:start_row].any()
    assert (in_window[start_row:] == g["y"].notna().to_numpy()[start_row:]).all()
    # the model (36 training months + 12 predictions for its z) is the slow starter, not the rule
    assert first_active["ridge_F0"] == start_row and first_active["B1"] < start_row


def test_pnl_is_the_net_accounting_formula_and_missing_outside_the_window(core):
    p = core["predictions_df"]
    w = p[p["in_window"]]
    expected = w["weight"] * w["y_gross"] - w["weight"].abs() * w["cost_unit"]
    np.testing.assert_allclose(w["pnl"].to_numpy(float), expected.to_numpy(float), atol=1e-15)
    assert p.loc[~p["in_window"], "pnl"].isna().all()                      # not zero-padded
    assert (w["cost_unit"] > 0).all()                                      # the net target carries real costs
    # y (training target) is the NET unit-weight return: y_gross - cost
    np.testing.assert_allclose(w["y"].to_numpy(float), (w["y_gross"] - w["cost_unit"]).to_numpy(float), atol=1e-15)


def test_sharpe_mean_t_and_hit_rate_recomputed_from_the_published_window_pnl(core):
    w = _windowed(core)
    td = core["trials_df"].set_index("trial_id")
    for tid, g in w.groupby("trial_id"):
        pnl = g["pnl"].to_numpy(float)
        assert len(pnl) == td.loc[tid, "n_obs"]
        assert td.loc[tid, "mean"] == pytest.approx(pnl.mean())
        assert td.loc[tid, "sharpe"] == pytest.approx(pnl.mean() / pnl.std(ddof=1) * math.sqrt(12))
        assert td.loc[tid, "t_stat"] == pytest.approx(pnl.mean() / (pnl.std(ddof=1) / math.sqrt(len(pnl))))
        traded = g["weight"].to_numpy(float) != 0
        assert td.loc[tid, "hit_rate"] == pytest.approx((pnl[traded] > 0).mean())
        assert td.loc[tid, "n_flat"] == (~traded).sum()


def test_baselines_keep_their_own_long_history_as_secondary_columns(core):
    td = core["trials_df"].set_index("trial_id")
    assert td.loc["B1", "n_obs_own"] > td.loc["B1", "n_obs"] + 30          # Sleeve A's whole record
    assert td.loc["ridge_F0", "n_obs_own"] == td.loc["ridge_F0", "n_obs"]  # a model has no earlier history
    p = core["predictions_df"]
    own = p[(p["trial_id"] == "B1") & p["pnl_own"].notna()]
    assert len(own) == td.loc["B1", "n_obs_own"]
    assert td.loc["B1", "sharpe_own"] == pytest.approx(own["pnl_own"].mean() / own["pnl_own"].std(ddof=1) * math.sqrt(12))


def test_B1_is_the_sleeve_a_rule_and_reproduces_the_engines_own_net_return(core, world):
    cn = core["canary"]
    assert cn["n_compared"] == len(world.trades)
    assert cn["weight_max_abs_diff"] < 1e-12 and cn["n_weight_mismatch"] == 0
    assert cn["pnl_max_abs_diff"] < 1e-12
    # independent check straight from the Step 3 file: B1's own-window P&L == |weight| * the engine's net_ret
    net = pd.read_csv(world.tables_dir / "trades_A_net.csv")
    net = net[net["skipped_reason"].isna()].set_index("signal_month")
    p = core["predictions_df"]
    b1 = p[(p["trial_id"] == "B1") & p["pnl_own"].notna()].set_index("data_month")
    np.testing.assert_allclose(b1["pnl_own"].to_numpy(float), (net["weight"].abs() * net["net_ret"]).loc[b1.index].to_numpy(float),
                               atol=1e-12)


# ----------------------------------------------------------------------------------------------
# IC and its permutation p on the SAME common window
# ----------------------------------------------------------------------------------------------
def test_ic_and_its_permutation_p_use_the_same_months_for_every_trial_and_baseline(core):
    w = _windowed(core)
    td = core["trials_df"].set_index("trial_id")
    od = core["overfit_df"].set_index("trial_id")
    for tid, g in w.groupby("trial_id"):
        signal, y = g["ic_signal"].to_numpy(float), g["y"].to_numpy(float)          # a model's: prediction minus training mean
        assert len(signal) == core["n_active"] and td.loc[tid, "n_ic"] == core["n_active"]
        rho = spearmanr(signal, y).correlation
        assert td.loc[tid, "ic"] == pytest.approx(rho)
        assert od.loc[tid, "ic_perm_r"] == pytest.approx(rho, abs=1e-9)             # permtest saw the same pairs
        ref = overfit.permtest(rankdata(signal), rankdata(y), reps=REPS["perm_reps"], seed=REPS["seed"], backend="python")
        one_sided = (1 + (ref.r_perms >= ref.r_obs - 1e-12).sum()) / (REPS["perm_reps"] + 1)
        assert od.loc[tid, "ic_perm_p"] == pytest.approx(one_sided)
        assert 0 < od.loc[tid, "ic_perm_p"] <= 1


def test_the_bootstrap_interval_is_computed_on_the_window_pnl(core):
    w = _windowed(core)
    od = core["overfit_df"].set_index("trial_id")
    g = w[w["trial_id"] == "ridge_F1"]
    b = overfit.block_bootstrap(g["pnl"].to_numpy(float), block=REPS["boot_block"], reps=REPS["boot_reps"],
                                seed=REPS["seed"], backend="python")
    scale = math.sqrt(12.0 / 252.0)
    assert od.loc["ridge_F1", "sharpe_ci_low90"] == pytest.approx(b.sharpe_quantiles[0.05] * scale)
    assert od.loc["ridge_F1", "sharpe_ci_high90"] == pytest.approx(b.sharpe_quantiles[0.95] * scale)


# ----------------------------------------------------------------------------------------------
# Deflated Sharpe Ratio: which trials count, which units
# ----------------------------------------------------------------------------------------------
def test_dsr_trial_universe_is_distinct_monthly_trials_only(core):
    ts = core["trial_stats"]
    this_run = int(core["trials_df"].query("status == 'ok'")["sharpe"].notna().sum())
    assert this_run == 8
    # 3 legacy v0 rows + 1 explicitly monthly row from another step + this run's 7; the 5 + 1 daily-return rows are NOT counted
    assert ts.n_trials == 3 + 1 + this_run
    assert ts.n_from_runs_csv == 4 and ts.n_this_run == this_run
    assert ts.n_excluded_other_freq == 6
    expected = sorted(core["_seeded"] + core["trials_df"].query("status == 'ok'")["sharpe"].tolist())
    np.testing.assert_allclose(np.sort(ts.sharpes), expected)
    od = core["overfit_df"]
    assert (od["dsr_n_trials"] == ts.n_trials).all() and (od["dsr_n_excluded_other_freq"] == 6).all()


def test_dsr_equals_the_library_function_with_monthly_units_and_the_active_n(core):
    w = _windowed(core)
    td = core["trials_df"].set_index("trial_id")
    od = core["overfit_df"].set_index("trial_id")
    trial_srs = core["trial_stats"].sharpes
    for tid, g in w.groupby("trial_id"):
        pnl = pd.Series(g["pnl"].to_numpy(float))
        ref = overfit.deflated_sharpe_ratio(td.loc[tid, "sharpe"], len(pnl), float(pnl.skew()), float(pnl.kurt()) + 3.0,
                                            trial_srs, periods_per_year=12, cap_trial_variance=True)
        assert od.loc[tid, "dsr"] == pytest.approx(ref.dsr, rel=1e-12, abs=1e-12)
        assert od.loc[tid, "dsr_sr0_annual"] == pytest.approx(ref.sr0 * math.sqrt(12))


def test_dsr_units_trap_annualised_inputs_without_periods_per_year_would_give_a_different_answer(core):
    td = core["trials_df"].set_index("trial_id")
    od = core["overfit_df"].set_index("trial_id")
    w = _windowed(core)
    gaps = []
    for tid in td.index[td["status"] == "ok"]:
        pnl = pd.Series(w.query("trial_id == @tid")["pnl"].to_numpy(float))
        if len(pnl) < 4 or not np.isfinite(td.loc[tid, "sharpe"]):
            continue
        wrong = overfit.deflated_sharpe_ratio(td.loc[tid, "sharpe"], len(pnl), float(pnl.skew()), float(pnl.kurt()) + 3.0,
                                              core["trial_stats"].sharpes)           # periods_per_year left None: the trap
        gaps.append(abs(wrong.dsr - od.loc[tid, "dsr"]))
    assert max(gaps) > 1e-3          # for at least one trial the missing de-annualisation changes the answer


def _runs_frame(rows):
    return pd.DataFrame([{c: r.get(c, "") for c in runlog.COLUMNS} for r in rows], columns=runlog.COLUMNS)


def test_trial_identity_includes_target_and_sample_variant_but_not_the_run_tag(tmp_path):
    def row(label, sharpe, **params):
        return dict(step="step7_train", sleeve="model", variant=label, sharpe=sharpe, params_json=json.dumps(params))
    runs = _runs_frame([
        row("ridge_F0", 0.1, target="target_proxy", tag="v0"),                                           # legacy v0
        row("ridge_F0|net|primary", 0.2, target="engine_net", target_key="net", variant="primary", tag="v1", freq="monthly"),
        row("ridge_F0|net|primary", 0.9, target="engine_net", target_key="net", variant="primary", tag="v1b", freq="monthly"),   # re-run: same trial
        row("ridge_F0|net|skip_covid_base", 0.3, target="engine_net", target_key="net", variant="skip_covid_base", freq="monthly"),
        row("ridge_F0|gross|primary", 0.4, target="engine_gross", target_key="gross", variant="primary", freq="monthly"),
    ])
    p = tmp_path / "runs.csv"
    runs.to_csv(p, index=False)
    ts = s7.monthly_trial_stats(p)
    assert ts.n_trials == 4                                             # v0, net/primary (last value wins), net/skip_covid_base, gross
    assert sorted(ts.sharpes.tolist()) == [0.1, 0.3, 0.4, 0.9]          # the re-run's 0.9 replaced 0.2
    # this run's rows replace logged rows with the same key and add new ones, whether or not they were logged yet
    cur = [dict(step="step7_train", sleeve="model", variant="ridge_F0|net|primary", sharpe=0.5,
                params=dict(target="engine_net", target_key="net", variant="primary")),
           dict(step="step7_train", sleeve="model", variant="gbm_F0|net|primary", sharpe=0.6,
                params=dict(target="engine_net", target_key="net", variant="primary"))]
    ts2 = s7.monthly_trial_stats(p, cur)
    assert ts2.n_trials == 5 and 0.9 not in ts2.sharpes.tolist() and 0.5 in ts2.sharpes.tolist()


def test_the_dsr_universe_does_not_depend_on_whether_trials_were_logged_yet(world, tmp_path):
    kw = dict(tables_dir=world.tables_dir, casino_index_csv=world.casino_csv, models=["ridge"], walkforward_fn=oracle_walkforward,
              model_data_csv=world.model_data_csv,
              backend="python", parity="none", out_tables=tmp_path / "t", out_plots=tmp_path / "p", out_results=tmp_path / "r", **REPS)
    old = (s7.TMP_DIR, s7.HEAVY_BACKEND, runlog.RUNS_CSV)
    s7.TMP_DIR, s7.HEAVY_BACKEND = tmp_path / "tmp_ml", "python"
    try:
        runlog.RUNS_CSV = tmp_path / "runs_a.csv"
        a = s7.run_step7(world.features_csv, world.catalog_csv, s7.ENGINE_NET, "a", log_runs=False, **kw)
        assert not (tmp_path / "runs_a.csv").exists()                   # nothing logged ...
        runlog.RUNS_CSV = tmp_path / "runs_b.csv"
        b = s7.run_step7(world.features_csv, world.catalog_csv, s7.ENGINE_NET, "b", log_runs=True, **kw)
        # ... yet the same DSR as a run that logged its trials first
        assert a["n_trials_dsr"] == b["n_trials_dsr"] == 8
        np.testing.assert_allclose(a["overfit_df"]["dsr"].to_numpy(float), b["overfit_df"]["dsr"].to_numpy(float))
        logged = pd.read_csv(tmp_path / "runs_b.csv")
        assert len(logged) == 8 and set(logged["step"]) == {"step7_train"}
        # and re-running into the SAME runs.csv does not inflate N (same trial keys, last value wins)
        c = s7.run_step7(world.features_csv, world.catalog_csv, s7.ENGINE_NET, "c", log_runs=True, **kw)
        assert c["n_trials_dsr"] == 8 and len(pd.read_csv(tmp_path / "runs_b.csv")) == 16
    finally:
        s7.TMP_DIR, s7.HEAVY_BACKEND, runlog.RUNS_CSV = old


def test_logged_rows_carry_the_frequency_tag_the_target_and_the_variant(core, world):
    # (the module fixture ran with the seeded runs.csv; read what the run appended to it)
    runs = pd.read_csv(core["_tmp"] / "runs.csv")
    mine = runs[(runs["step"] == "step7_train") & runs["variant"].astype(str).str.contains("|net|", regex=False)]
    assert len(mine) == 8
    p0 = json.loads(mine.iloc[0]["params_json"])
    assert p0["freq"] == "monthly" and p0["periods_per_year"] == 12 and p0["target"] == "engine_net"
    assert p0["variant"] == "primary" and p0["embargo_days"] == 30 and p0["engine_config"] == "A"
    assert set(mine["sleeve"]) == {"model", "baseline"} and (mine["primary"].astype(str) == "False").all()
    assert (mine["n_trades"] == core["n_active"]).all()


# ----------------------------------------------------------------------------------------------
# PBO on active rows only
# ----------------------------------------------------------------------------------------------
def test_pbo_matrix_is_active_months_by_trained_trials_without_zero_rows(core):
    (matrix, s), (matrix_all, s_all) = core["_pbo"]["matrices"][0], core["_pbo"]["matrices"][1]
    trained = [t.trial_id for t in core["trials"] if t.kind == "model" and t.status == "ok"]
    assert list(matrix.columns) == trained and matrix.shape == (core["n_active"], len(trained))
    assert not (matrix == 0).all(axis=1).any()                           # no padded rows
    assert list(matrix_all.columns) == trained + ["B1", "B2"]            # the second PBO adds the two rules
    assert s == s7.choose_pbo_s(core["n_active"]) == core["pbo_s"]
    # reproduce the value from the published predictions with the Python reference
    w = _windowed(core)
    piv = w.pivot(index="data_month", columns="trial_id", values="pnl")[trained]
    assert overfit.pbo(piv.to_numpy(float), S=s, backend="python").pbo == pytest.approx(core["pbo_value"], abs=0)


# ----------------------------------------------------------------------------------------------
# verdict, checkpoint, decoy, holdout
# ----------------------------------------------------------------------------------------------
def test_checkpoint_first_line_answers_ml_versus_rules_and_states_n_and_power(core):
    text = Path(core["checkpoint_path"]).read_text(encoding="utf-8")
    first = text.splitlines()[0]
    assert first.split(" -- ")[0] in ("VERDICT: NO", "VERDICT: NOT SHOWN", "VERDICT: YES", "VERDICT: NO RESULT")
    assert core["verdict"]["code"] in s7.VERDICT_CODES
    assert f"{core['n_active']} active months" in first or core["verdict"]["code"] == "NO_RESULT"
    assert f"Active months in the common window: {core['n_active']}" in text
    assert "can and cannot show" in text and "Lo 2002" in text
    assert "NOT counted" in text and "distinct MONTHLY trials" in text
    assert "Python / C++ parity" in text


def test_verdict_logic_on_hand_built_trials():
    def trial(tid, kind, sharpe, dsr=np.nan, p=np.nan, fs="F0"):
        t = s7.TrialResult(trial_id=tid, kind=kind, model="m", feature_set=fs, status="ok", lookahead=s7.trial_labels(tid, fs, kind)[1])
        t.metrics = dict(sharpe=sharpe, dsr=dsr, ic=0.3, ic_perm_p=p)
        own = np.random.default_rng(sum(tid.encode())).normal(size=40)              # months all trials share + some noise of their own
        pnl = np.random.default_rng(0).normal(size=40) + 0.3 * own
        t.pnl = pd.Series((pnl - pnl.mean()) / pnl.std(ddof=1) + sharpe / math.sqrt(12))         # exactly this Sharpe
        return t
    rules = [trial("B1", "baseline", 1.0), trial("B2", "baseline", 0.5)]
    lose = s7.ml_vs_rules_verdict(rules + [trial("m1", "model", 0.9)], 30, 0.2, False)
    assert lose["code"] == "NO" and lose["text"].startswith("VERDICT: NO")
    weak = s7.ml_vs_rules_verdict(rules + [trial("m1", "model", 1.6, dsr=0.7, p=0.2)], 30, 0.3, False)
    assert weak["code"] == "NOT_SHOWN" and "DSR 0.70 < 0.95" in weak["text"]
    short = s7.ml_vs_rules_verdict(rules + [trial("m1", "model", 3.0, dsr=0.99, p=0.01)], 9, 0.1, False)
    assert short["code"] == "NOT_SHOWN" and "only 9 active months" in short["text"]
    good = s7.ml_vs_rules_verdict(rules + [trial("m1", "model", 3.0, dsr=0.99, p=0.01)], 40, 0.1, False)
    assert good["code"] == "YES"
    f4 = s7.ml_vs_rules_verdict(rules + [trial("m1", "model", 3.0, dsr=0.99, p=0.01, fs="F4")], 40, 0.1, False)
    assert "look-ahead" in f4["text"]
    nores = s7.ml_vs_rules_verdict(rules + [trial("m1", "model", 3.0)], 2, 0.1, False)
    assert nores["code"] == "NO_RESULT"
    assert s7.ml_vs_rules_verdict(rules + [trial("m1", "model", 0.2)], 30, 0.2, True)["text"].startswith("PRELIMINARY")


def test_the_features_files_proxy_target_is_never_a_feature_for_an_engine_target(core, world):
    for t in core["trials"]:
        assert "target_proxy" not in t.feature_cols
    full = core["full"]
    assert "target_proxy" not in full.attrs["all_feature_cols"]
    for p in (core["_tmp"] / "tmp_ml").rglob("dataset_*.csv"):
        assert "target_proxy" not in pd.read_csv(p, nrows=1).columns


def test_holdout_rows_are_dropped_unseen(world, tmp_path):
    """Rows whose decision is after 2024-12-31 carry absurd values; nothing may change when they change."""
    kw = dict(tables_dir=world.tables_dir, casino_index_csv=world.casino_csv, models=["ridge"], walkforward_fn=oracle_walkforward,
              model_data_csv=world.model_data_csv,
              backend="python", parity="none", log_runs=False, out_plots=tmp_path / "p", out_results=tmp_path / "r", **REPS)
    feats = pd.read_csv(world.features_csv)
    late = pd.to_datetime(feats["decision_ts"]) > pd.Timestamp("2024-12-31")
    assert late.sum() >= 3
    poisoned = feats.copy()
    for c in poisoned.columns:
        if poisoned[c].dtype.kind == "f":
            poisoned.loc[late, c] = 1e9
    f2 = tmp_path / "poisoned.csv"
    poisoned.to_csv(f2, index=False)
    old = (s7.TMP_DIR, s7.HEAVY_BACKEND, runlog.RUNS_CSV)
    s7.TMP_DIR, s7.HEAVY_BACKEND, runlog.RUNS_CSV = tmp_path / "tmp_ml", "python", tmp_path / "runs.csv"
    try:
        a = s7.run_step7(world.features_csv, world.catalog_csv, s7.ENGINE_NET, "clean", out_tables=tmp_path / "ta", **kw)
        b = s7.run_step7(f2, world.catalog_csv, s7.ENGINE_NET, "poison", out_tables=tmp_path / "tb", **kw)
    finally:
        s7.TMP_DIR, s7.HEAVY_BACKEND, runlog.RUNS_CSV = old
    assert b["full"].attrs["resolved"]["n_rows_after_dev_end_dropped"] == int(late.sum())
    pd.testing.assert_frame_equal(a["trials_df"].drop(columns=["feature_cols"]), b["trials_df"].drop(columns=["feature_cols"]))
    assert (pd.to_datetime(b["full"]["target_end"]) <= pd.Timestamp("2024-12-31")).all()


def test_proxy_target_runs_are_labelled_preliminary_and_use_the_old_accounting(world, tmp_path):
    old = (s7.TMP_DIR, s7.HEAVY_BACKEND, runlog.RUNS_CSV)
    s7.TMP_DIR, s7.HEAVY_BACKEND, runlog.RUNS_CSV = tmp_path / "tmp_ml", "python", tmp_path / "runs.csv"
    try:
        r = s7.run_step7(world.features_csv, world.catalog_csv, "target_proxy", "prox", models=["ridge"],
                         walkforward_fn=oracle_walkforward, backend="python", parity="none", log_runs=False,
                         out_tables=tmp_path / "t", out_plots=tmp_path / "p", out_results=tmp_path / "r", **REPS)
    finally:
        s7.TMP_DIR, s7.HEAVY_BACKEND, runlog.RUNS_CSV = old
    first = Path(r["checkpoint_path"]).read_text(encoding="utf-8").splitlines()[0]
    assert first.startswith("PRELIMINARY") and "VERDICT" in first
    p = r["predictions_df"]
    w = p[p["in_window"]]
    np.testing.assert_allclose(w["pnl"].to_numpy(float), (w["weight"] * w["y"]).to_numpy(float), atol=1e-15)   # no cost term
    assert (p["cost_unit"] == 0).all()
