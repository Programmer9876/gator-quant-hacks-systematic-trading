"""
Regression tests for the repaired machine-learning step: src/step7_train.py, src/step7_features.py, src/ml and
cpp/ml_trainer (strategy audit, December 2026).

Small made-up inputs, no private data, no network. Every test fails on the code before the repair.
The names in brackets are the audit's finding numbers. Tests of the C++ program are skipped when it is not built.

Run:  python -m pytest tests/test_repair_ml.py -q
"""
import src  # noqa: F401  (memory guard - project rule)

import math
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm, spearmanr

import src.step2_sleeves as step2
import src.step7_features as feat
import src.step7_train as s7
from src.config import ROOT
from src.lib import factors as factors_lib
from src.lib import runlog
from src.lib.costs import CostModel
from src.ml import compare_py_cpp as cmp
from src.ml import trainer_py
from tests.test_features import _build_synthetic_from, make_synthetic_model_data
from tests.test_step7_support import TRADE_COLUMNS, make_md
from tests.test_step7_train import _write_synthetic_inputs

CPP = cmp.find_cpp_binary()
needs_cpp = pytest.mark.skipif(CPP is None, reason="C++ trainer not built")


# ---------------------------------------------------------------------------------------------
# a small step 7 run with a made-up trainer
# ---------------------------------------------------------------------------------------------
def made_up_trainer(signal=None, slope=None):
    """A stand-in for the walk-forward trainer. Row i gets the mean of its own training targets (what every real model
    starts from) plus signal[i]; the coefficient table holds slope[i] for every feature (None: no table, as for gbm)."""
    def walkforward(dataset_csv, cfg, out_dir, name, backend="python", timeout=180):
        d = pd.read_csv(dataset_csv)
        decision, end, y = pd.to_datetime(d["decision_ts"]), pd.to_datetime(d["target_end"]), d["y"].to_numpy(float)
        n_train, pred = np.zeros(len(d), dtype=int), np.full(len(d), np.nan)
        for i in range(len(d)):
            train = np.isfinite(y) & (end + pd.Timedelta(days=cfg["embargo_days"]) < decision[i]).to_numpy()
            n_train[i] = train.sum()
            if n_train[i] >= s7.MIN_TRAIN:
                pred[i] = trainer_py.seq_mean(y[train]) + (0.0 if signal is None else signal[i])
        fitted = np.isfinite(pred)
        preds = pd.DataFrame({"row_id": d["row_id"], "n_train": n_train, "pred": pred, "status": np.where(fitted, "ok", "too_few")})
        coefs = None
        if slope is not None:
            coefs = pd.DataFrame({"row_id": d["row_id"], "b0": pred, **{c: np.where(fitted, slope, np.nan) for c in d.columns[4:]}})
        return preds, coefs, {"out_preds": out_dir / "p.csv", "out_coefs": out_dir / "c.csv", "wall_s": 0.0, "backend": backend}
    return walkforward


@pytest.fixture
def run(tmp_path, monkeypatch):
    """run(trainer, target) = step 7 on 90 made-up months, with one model (ridge) trained by `trainer`."""
    monkeypatch.setattr(s7, "TMP_DIR", tmp_path / "ml")
    monkeypatch.setattr(s7, "HEAVY_BACKEND", "python")
    monkeypatch.setattr(runlog, "RUNS_CSV", tmp_path / "runs.csv")
    monkeypatch.setattr(s7, "DEFAULT_MODEL_DATA_CSV", tmp_path / "no_model_data.csv")       # never the project's own file
    features, catalog = _write_synthetic_inputs(tmp_path, n_months=90)

    def go(trainer, target="target_proxy", **kw):
        return s7.run_step7(features, catalog, target, "t", walkforward_fn=trainer, models=["ridge"], backend="python", parity="none",
                            boot_reps=50, boot_block=3, perm_reps=200, seed=5, log_runs=False, make_plots=False,
                            out_tables=tmp_path / "t", out_plots=tmp_path / "p", out_results=tmp_path / "r", **kw)
    go.features = pd.read_csv(features)
    go.features_csv, go.catalog_csv = features, catalog
    return go


def rows_of(result, trial_id="ridge_F0"):
    p = result["predictions_df"]
    return p[p["trial_id"] == trial_id].reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# positions and costs
# ---------------------------------------------------------------------------------------------
def test_a_linear_model_without_any_feature_has_no_position(run):
    """[ML-5] An elastic net that dropped every feature only predicts the mean of its training targets. The old code traded
    the drift of that mean and paid costs for it."""
    slope = np.where(np.arange(200) % 2 == 0, 0.0, 0.3)                    # every other month: no feature left
    signal = np.random.default_rng(3).normal(0.0, 0.01, 200)
    n = len(s7.load_dataset(run.features_csv, "target_proxy"))
    p = rows_of(run(made_up_trainer(signal[:n], slope[:n])))
    started = p["z"].notna()
    empty = started & (slope[:n] == 0.0)
    assert empty.sum() > 10 and (p.loc[empty, "weight"] == 0.0).all()
    other = p[started & ~empty]
    np.testing.assert_allclose(other["weight"], other["z"].clip(-2, 2))     # the other months trade as before
    # no table (gradient boosting): nothing changes
    np.testing.assert_allclose(rows_of(run(made_up_trainer(signal[:n])))["weight"], p["z"].clip(-2, 2).fillna(0.0))


def fake_engine(fixed=0.0017, impact=0.0075):
    """An engine whose cost per $1 is known: a fixed part plus impact x k x sqrt(size)."""
    def run_trades(trades, legs, prices, costs, base_notional=1e6, sample="dev"):
        rows = []
        for t in trades:
            cost = fixed + impact * costs.impact_k * math.sqrt(abs(t.weight))
            gross = math.copysign(1.0, t.weight) * t.spread
            rows.append({c: "" for c in TRADE_COLUMNS} | dict(
                sleeve="A", signal_month=t.signal_month, d0=t.d0, d1=t.d1, weight=t.weight, gross_ret=gross, cost_ret=-cost,
                net_ret=gross - cost))
        return SimpleNamespace(trades=pd.DataFrame(rows, columns=TRADE_COLUMNS), daily=pd.DataFrame())
    return run_trades


def test_a_position_pays_the_market_impact_of_its_own_size(run, tmp_path, monkeypatch):
    """[ML-7] The engine's cost holds for sleeve A's own size. Impact per $1 grows with the square root of the size, so a
    larger position pays more per $1 and a smaller one less."""
    rng = np.random.default_rng(8)
    trades = [SimpleNamespace(signal_month=m, d0=pd.Timestamp(a), d1=pd.Timestamp(b), weight=float(rng.choice([-1, 1]) * rng.uniform(0.1, 2.0)),
                              spread=float(rng.normal(0.0, 0.02)))
              for m, a, b in zip(run.features["month"], run.features["decision_ts"], run.features["target_end"]) if a < b <= s7.DEV_END]
    monkeypatch.setattr(step2, "build_trades", lambda cfg, md: trades)
    model = CostModel(impact_k=0.7)
    targets = s7.resolve_engine_targets("primary", net_from_step3=True, step3_kwargs=dict(
        md=pd.DataFrame(), prices=object(), run_trades_fn=fake_engine(), cost_model=model))
    monkeypatch.setattr(s7, "variant_z_exclude_months", lambda variant, md: [])             # needs a private file
    make_md().to_csv(tmp_path / "model_data.csv", index=False)
    r = run(made_up_trainer(rng.normal(0.0, 0.01, 200)[:88]), s7.ENGINE_NET, targets=targets, model_data_csv=tmp_path / "model_data.csv")
    for trial in ("ridge_F0", "B1"):
        p = rows_of(r, trial)
        p = p[p["in_window"]]
        size = p["weight"].abs()
        paid = p["weight"] * p["y_gross"] - p["pnl"]
        assert len(p) > 20 and size.max() > 1.5 and size.min() < 0.5
        np.testing.assert_allclose(paid, size * (0.0017 + 0.0075 * 0.7 * np.sqrt(size)), atol=1e-12)
        np.testing.assert_allclose(paid, size * p["cost_unit"], atol=1e-12)                # the published table agrees
    # a table from a file cannot be split: sleeve A's cost per $1 stays, and the run says so
    plain = fake_engine()(trades, None, None, model).trades
    from_file = s7.load_engine_targets(gross_df=plain, net_df=plain)
    assert any("market impact" in n for n in from_file.notes)
    assert (from_file.table["cost_unit"] > 0).all()


# ---------------------------------------------------------------------------------------------
# information coefficient and its permutation test
# ---------------------------------------------------------------------------------------------
def test_the_ic_measures_the_signal_not_the_drift_of_the_training_mean(run):
    """[ML-6] Every prediction contains the mean of the training targets, which moves against the months still to come. A model
    with no signal at all had an IC (mostly below 0) and a p-value."""
    empty = run(made_up_trainer())["trials_df"].set_index("trial_id").loc["ridge_F0"]
    assert pd.isna(empty["ic"])
    n = len(s7.load_dataset(run.features_csv, "target_proxy"))
    signal = np.random.default_rng(1).normal(0.0, 1e-5, n)                 # far smaller than the drift of the mean
    r = run(made_up_trainer(signal))
    p = rows_of(r)
    p = p[p["in_window"]]
    trial = r["trials_df"].set_index("trial_id").loc["ridge_F0"]
    assert trial["ic"] == pytest.approx(spearmanr(signal[p.index], p["y"]).correlation)


def test_a_wrong_way_ic_gets_no_small_p_value(monkeypatch):
    """[ML-6] The test asks whether the model is better than chance. A forecast that is always wrong is not."""
    monkeypatch.setattr(s7, "HEAVY_BACKEND", "python")
    y = np.random.default_rng(0).normal(size=40)
    assert s7.permtest_ic(-y, y, reps=200, seed=1) == (pytest.approx(-1.0), 1.0)
    assert s7.permtest_ic(y, y, reps=200, seed=1) == (pytest.approx(1.0), pytest.approx(1 / 201))
    assert np.isnan(s7.permtest_ic(np.full(40, 0.1), y, reps=200, seed=1)).all()             # a constant has no IC


def test_the_checkpoint_says_that_the_sharpe_interval_is_too_narrow(run):
    """[SO-13] With 25 to 60 months the "90%" bootstrap interval holds the true Sharpe in about 75-85% of cases. The report called
    it a 90% interval and said nothing."""
    text = run(made_up_trainer())["checkpoint_path"].read_text(encoding="utf-8")
    assert "about 75-85% of cases, not 90%" in text
    rng = np.random.default_rng(0)                                         # and the number in the report is right
    intervals = [s7.bootstrap_sharpe_ci90(rng.normal(size=30), reps=200, seed=i) for i in range(200)]
    assert 0.70 < np.mean([lo <= 0.0 <= hi for lo, hi in intervals]) < 0.87


# ---------------------------------------------------------------------------------------------
# the verdict: does the best model beat the best rule?
# ---------------------------------------------------------------------------------------------
def test_real_differences_between_the_trials_do_not_raise_the_dsr_hurdle(monkeypatch):
    """[ML-1] A zoo of good and bad models has widely spread Sharpes. That spread is skill, not luck: luck alone gives a
    variance of 1 / (n - 1)."""
    trials = [2.6, 2.4, 0.1, -0.4, -1.5, 0.3, 2.0, -2.2]
    euler, q = 0.5772156649015329, norm.ppf
    hurdle = math.sqrt(1 / 47) * ((1 - euler) * q(1 - 1 / 8) + euler * q(1 - 1 / (8 * math.e)))      # the best of 8 lucky trials, 48 months
    sr = 2.6 / math.sqrt(12)
    want = norm.cdf((sr - hurdle) * math.sqrt(47) / math.sqrt(1 + sr * sr / 2))
    for with_library in (True, False):                                     # and the built-in copy of the formula
        monkeypatch.setattr(s7, "USED_OVERFIT_LIB", with_library)
        got = s7.deflated_sharpe_detail(2.6, 48, 0.0, 3.0, trials)
        assert got["sr0_annual"] == pytest.approx(hurdle * math.sqrt(12)) and got["dsr"] == pytest.approx(want) and want > 0.95
    similar = [0.50, 0.55, 0.45, 0.52]                                     # a spread below the cap counts as it is
    assert s7.deflated_sharpe_detail(0.55, 48, 0.0, 3.0, similar)["variance_sr_period"] == pytest.approx(np.var(similar, ddof=1) / 12)


def trial(tid, kind, pnl, **metrics):
    t = s7.TrialResult(trial_id=tid, kind=kind, model="ridge", feature_set="F0", status="ok", pnl=pd.Series(pnl))
    t.metrics = dict(sharpe=pnl.mean() / pnl.std(ddof=1) * math.sqrt(12), dsr=0.99, ic=0.4, ic_perm_p=0.001) | metrics
    return t


def verdict(models, rule, pbo=0.1):
    rules = [trial("B1", "baseline", rule), trial("B2", "baseline", rule - 0.05)]
    return s7.ml_vs_rules_verdict(rules + models, len(rule), pbo, False)


def test_a_model_that_only_copies_the_rule_is_not_better_than_the_rule():
    """[ML-2, SO-04] All screens compared the model with zero, never with the rule. The rule plus noise passes them all and
    has the higher Sharpe in half of the samples."""
    rng = np.random.default_rng(2)
    rule = rng.normal(1.0, 1.0, 60)                                        # a very good rule
    copy = rule + rng.normal(0.0, 0.3, 60)
    copy += 1.02 * rule.mean() * copy.std() / rule.std() - copy.mean()     # Sharpe 2% above the rule's
    v = verdict([trial("copy", "model", copy)], rule)
    assert v["code"] == "NOT_SHOWN" and "paired test" in v["text"]
    assert 0 < v["sharpe_gap"] < 0.2 and v["sharpe_gap_low95"] < 0
    better = rule + 1.0 + rng.normal(0.0, 0.3, 60)                         # truly better: still a YES
    v = verdict([trial("copy", "model", copy), trial("better", "model", better)], rule)
    assert v["code"] == "YES" and v["best_model"] == "better" and v["sharpe_gap_low95"] > 0


def test_picking_the_best_of_many_models_is_part_of_the_luck():
    """[SO-04] Twenty models exactly as good as the rule: the best one nearly always looks better. The paired test must allow
    for the choice; testing the best model alone says YES in about half of such samples."""
    false_yes = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        common = rng.normal(0.3, 1.0, 48)
        models = [trial(f"m{k}", "model", common + rng.normal(0.0, 0.7, 48)) for k in range(20)]
        false_yes += verdict(models, common + rng.normal(0.0, 0.7, 48))["code"] == "YES"
    assert false_yes <= 4                                                  # a 5% test: 2 expected


def test_a_screen_that_could_not_be_computed_is_not_passed():
    """[pbo-missing-passes, ML-6] With 12 to 15 months the PBO cannot be computed; it counted as passed. So did a negative IC."""
    rng = np.random.default_rng(4)
    rule = rng.normal(0.3, 1.0, 60)
    better = rule + 1.0 + rng.normal(0.0, 0.3, 60)
    assert verdict([trial("m", "model", better)], rule)["code"] == "YES"
    v = verdict([trial("m", "model", better)], rule, pbo=float("nan"))
    assert v["code"] == "NOT_SHOWN" and "PBO n/a" in v["text"]
    v = verdict([trial("m", "model", better, ic=-0.4)], rule)
    assert v["code"] == "NOT_SHOWN" and "not above 0" in v["text"]
    t = trial("m", "model", better)
    t.pnl = None                                                           # no P&L, no paired test
    assert verdict([t], rule)["code"] == "NOT_SHOWN"


def test_the_verdict_names_the_feature_set_that_looks_ahead():
    """[ML-15] F4c also holds the look-ahead flagged column, but only F4 was named."""
    rng = np.random.default_rng(4)
    rule = rng.normal(0.3, 1.0, 60)
    t = trial("ridge_F4c", "model", rule + 1.0)
    t.feature_set, t.lookahead = "F4c", s7.trial_labels("ridge_F4c", "F4c", "model")[1]
    assert "uses F4c" in verdict([t], rule)["text"]
    t.feature_set, t.lookahead = "F4a", s7.trial_labels("ridge_F4a", "F4a", "model")[1]
    assert "look-ahead" not in verdict([t], rule)["text"]


# ---------------------------------------------------------------------------------------------
# inputs: missing files, stale values, infinite values
# ---------------------------------------------------------------------------------------------
def test_a_missing_model_data_file_is_an_error_or_a_loud_warning(run, tmp_path, capsys):
    """[ML-9] Without data/model_data.csv the restricted (COVID) months stay in the z history. The old code went on and wrote
    '0 signal months are left out' as if the mask had been applied."""
    full = s7.load_dataset(run.features_csv, "target_proxy")
    with pytest.raises(s7.VariantUnavailable, match="nope.csv"):            # a path that was asked for
        s7.apply_variant(full, "primary", model_data_csv=tmp_path / "nope.csv")
    full.attrs["targets"] = object()                                       # an engine target: the published study
    with pytest.raises(s7.VariantUnavailable, match="model data file not found"):
        s7.apply_variant(full, "primary")
    args = ["--target", "target_proxy", "--features-csv", str(run.features_csv), "--feature-catalog", str(run.catalog_csv), "--no-casino-index",
            "--no-log", "--no-plots", "--out-root", str(tmp_path / "cli"), "--model-data", str(tmp_path / "nope.csv")]
    assert s7.main(args) == s7.main(args + ["--variant", "all"]) == 3       # and not "success" from the command line
    capsys.readouterr()
    r = run(made_up_trainer())                                             # a quick proxy run may go on, but says so
    assert "WARNING: the D48 policy mask was NOT applied" in capsys.readouterr().err
    with open(r["checkpoint_path"], encoding="utf-8") as f:
        assert "WARNING: the D48 policy mask was NOT applied" in f.read()


def test_the_readiness_check_uses_the_model_data_file_it_was_given(tmp_path, monkeypatch):
    """[ML-9, sibling] --check --model-data X looked for data/model_data.csv all the same: it called an existing file missing, and
    called a run ready that is then refused."""
    default, named, regime = tmp_path / "default.csv", tmp_path / "named.csv", tmp_path / "regime_daily.csv"
    monkeypatch.setattr(s7, "DEFAULT_MODEL_DATA_CSV", default)
    regime.write_text("date\n", encoding="utf-8")
    for only in (default, named):                                          # the only model data file that exists
        only.write_text("month\n", encoding="utf-8")
        rep = s7.readiness_report(model_data_csv=named, regime_csv=regime)
        assert rep["model_data_csv"] == rep["regime_monthly_csv"] == (only == named), rep["regime_note"]
        only.unlink()


def test_the_model_file_named_in_the_holdout_spec_is_not_replaced(tmp_path, monkeypatch):
    """[ML-10] The frozen holdout spec holds the hash of frozen_model_v1.json. A later --freeze replaced that file without a word."""
    monkeypatch.setattr(s7, "RESULTS", tmp_path)
    monkeypatch.setattr(s7, "FROZEN_JSON", tmp_path / "frozen_model_v1.json")
    monkeypatch.setattr(s7, "run_step7", lambda *a, **k: dict(
        trials=[], full=[], months=[], n_active=0, window_first="", pbo_value=float("nan"), n_trials_dsr=0,
        verdict=dict(code="NO", text=""), checkpoint_path=tmp_path / "checkpoint.md"))
    (tmp_path / "checkpoint.md").write_text("VERDICT: NO\n", encoding="utf-8")
    (tmp_path / "features.csv").write_text("", encoding="utf-8")
    args = ["--freeze", "--no-casino-index", "--features-csv", str(tmp_path / "features.csv")]
    assert s7.main(args) == 0                                              # before the holdout spec exists: as always
    frozen = s7.FROZEN_JSON.read_bytes()
    (tmp_path / "frozen_spec.json").write_text("{}", encoding="utf-8")
    for same_folder in ([], ["--out-root", str(tmp_path / "x" / "..")]):
        with pytest.raises(SystemExit, match="frozen_spec.json"):
            s7.main(args + ["--tag", "v2"] + same_folder)
    assert s7.FROZEN_JSON.read_bytes() == frozen
    assert s7.main(args + ["--out-root", str(tmp_path / "again")]) == 0 and (tmp_path / "again" / "frozen_model_v1.json").exists()


def test_a_series_that_stopped_is_blank_not_carried_forward(tmp_path, capsys):
    """[ML-13] The newest released value was used however old it was."""
    md = make_synthetic_model_data(n_months=22)                            # 2020-01 .. 2021-10
    paths = _build_synthetic_from(tmp_path, md)
    factors = pd.read_csv(paths[2], parse_dates=["month"])
    monthly, share = "macau_macau_ggr_yoy", "online_us_online_share_q"
    factors.loc[factors["month"] > "2020-08-01", [monthly, monthly + "__public"]] = np.nan                   # stops: last release 2020-09-25
    factors[share], factors[share + "__public"] = 0.2, "2020-06-10"                                          # one quarter only
    factors.to_csv(paths[2], index=False)
    out = feat.build_features(*paths, regime_inputs={}).set_index("decision_ts")
    age = lambda release: (pd.to_datetime(out.index) - pd.Timestamp(release)).days      # noqa: E731
    got, got_q = out["ctrl_macau_ggr_yoy"], out["reg_online_us_share_q"]
    assert (got[(age("2020-09-25") > 0) & (age("2020-09-25") <= 120)] == 8.0).all() and got[age("2020-09-25") > 120].isna().all()
    assert (out.loc[got.isna(), "ctrl_macau_ggr_yoy__public"] == "").all()
    assert got_q[(age("2020-06-10") > 0) & (age("2020-06-10") <= 270)].notna().all() and got_q[age("2020-06-10") > 270].isna().all()
    assert age("2020-06-10").max() > 400 and "left blank" in capsys.readouterr().out


def test_the_check_against_the_shared_reader_looks_at_the_finished_table(tmp_path, monkeypatch):
    """[ML-13] main() compares the last row of the finished table with factors.as_of(), which has no age limit. A blank is right
    only past the limit; a wrong number, or a blank where a fresh value exists, must still stop the build."""
    paths = _build_synthetic_from(tmp_path, make_synthetic_model_data(n_months=22))
    factors = pd.read_csv(paths[2], parse_dates=["month"])
    factors["extra_sp500_index_yoy"], factors["extra_sp500_index_yoy__public"] = 0.1, factors["macau_macau_ggr_yoy__public"]
    factors.loc[factors["month"] > "2020-08-01", ["macau_macau_ggr_yoy", "macau_macau_ggr_yoy__public"]] = np.nan       # stopped
    factors.to_csv(paths[2], index=False)
    for name, value in (("_FACTORS_CSV", paths[2]), ("_cache", None), ("_cache_mtime", None)):
        monkeypatch.setattr(factors_lib, name, value)
    load = feat.load_factors_raw
    monkeypatch.setattr(feat, "load_factors_raw", lambda path=None: load(path or paths[2]))
    table = feat.build_features(*paths, regime_inputs={})
    last = table.index[-1]
    assert np.isnan(table.loc[last, "ctrl_macau_ggr_yoy"]) and np.isfinite(table.loc[last, "ctrl_sp500_yoy"])
    feat._spot_check_controls_against_sanctioned_reader(table)
    for column, wrong in (("ctrl_sp500_yoy", 99.0), ("ctrl_sp500_yoy", np.nan), ("ctrl_macau_ggr_yoy", 8.0)):
        with pytest.raises(AssertionError, match=column):
            feat._spot_check_controls_against_sanctioned_reader(table.assign(**{column: table[column].where(table.index != last, wrong)}))
    monkeypatch.setattr(feat, "factors_as_of", lambda ts: pd.Series({"macau_macau_ggr_yoy": 8.0, "extra_sp500_index_yoy": 0.2}))
    with pytest.raises(AssertionError, match="ctrl_sp500_yoy"):           # the reader of this file differs from the shared one
        feat._spot_check_controls_against_sanctioned_reader(table)


def walkforward_files(folder, value, row=49):
    """50 months with two features; the first feature holds `value` in `row`."""
    rng = np.random.default_rng(6)
    x = rng.normal(size=(50, 2))
    d = pd.DataFrame({"row_id": range(50), "decision_ts": pd.date_range("2015-01-01", periods=50, freq="MS").strftime("%Y-%m-%d")})
    d["target_end"] = (pd.to_datetime(d["decision_ts"]) + pd.Timedelta(days=20)).dt.strftime("%Y-%m-%d")
    d["y"] = 0.02 * x[:, 0] + rng.normal(0, 0.01, 50)
    d["f0"], d["f1"] = x[:, 0].astype(object), x[:, 1]
    d.loc[row, "f0"] = value
    d.to_csv(folder / "d.csv", index=False)
    return folder / "d.csv"


def walkforward_output(program, folder, value, row, **config):
    """The predictions of one trainer (Python or C++) on these files."""
    cmp.write_config(folder / "c.txt", **config)
    args = cmp.walkforward_args(walkforward_files(folder, value, row), folder / "c.txt", folder / "p.csv", folder / "k.csv")
    if program == "cpp":
        subprocess.run([str(CPP), *args], check=True, capture_output=True)
    else:
        trainer_py.main(args)
    return pd.read_csv(folder / "p.csv")


@pytest.mark.parametrize("program", ["python", pytest.param("cpp", marks=needs_cpp)])
def test_an_infinite_value_in_the_row_to_predict_counts_as_missing(tmp_path, program):
    """[inf-feature] A ratio that was divided by zero made the prediction infinite."""
    for model in ("ridge", "enet", "logit", "gbm"):
        last = {name: walkforward_output(program, tmp_path, value, 49, model=model, **{"lambda": 0.001})["pred"].iloc[-1]
                for name, value in (("inf", "inf"), ("minus", "-inf"), ("blank", ""))}
        assert np.isfinite(last["blank"]) and last["inf"] == last["minus"] == last["blank"], (model, last)


@pytest.mark.parametrize("program", ["python", pytest.param("cpp", marks=needs_cpp)])
def test_an_infinite_value_does_not_spoil_the_choice_of_the_penalty(tmp_path, program):
    """[inf-feature] Row 44 is a validation row of the penalty search of every later month. One infinite value there made the
    error of every penalty infinite, and the search took the largest one."""
    for model in ("ridge", "enet", "logit"):
        used = {value: walkforward_output(program, tmp_path, value, 44, model=model, inner_cv=1, lambda_grid="0.0001,0.01,1,100")["lambda_used"]
                for value in ("inf", "")}
        assert (used[""].iloc[45:] < 100).all() and used["inf"].equals(used[""]), (model, used)


# ---------------------------------------------------------------------------------------------
# the C++ program: starting, reading, building
# ---------------------------------------------------------------------------------------------
def test_a_program_that_cannot_run_is_reported_not_raised(tmp_path):
    """[unrunnable-exe-crash] A program for another system, or without permission to run, crashed the caller."""
    exe = tmp_path / "ml_trainer.exe"
    exe.write_bytes(b"\x01not a program\x00" * 20)
    exe.chmod(0o755)
    r = cmp._run_subprocess([str(exe), "walkforward"], timeout=30)
    assert not r["ok"] and r["returncode"] is None and "could not launch" in r["note"]


def test_a_timeout_says_so_even_when_the_program_printed_something(tmp_path, monkeypatch):
    """[timeout-typeerror] The text of a timed-out program is bytes on Linux and macOS. That raised a TypeError, and the
    message never named the time limit."""
    chatty = [sys.executable, "-c", "import sys, time; print('hello', flush=True); print('busy', file=sys.stderr, flush=True); time.sleep(60)"]
    real = subprocess.run
    monkeypatch.setattr(cmp.subprocess, "run", lambda argv, **kw: real(chatty, **kw))
    r = cmp.run_python_trainer(["walkforward"], timeout=3)
    assert not r["ok"] and isinstance(r["stdout"], str) and isinstance(r["stderr"], str) and "timed out" in r["note"]
    assert "timed out" in cmp._case_outcome(r, r)[1]
    monkeypatch.setattr(s7, "run_python_trainer", lambda args, timeout: r)
    with pytest.raises(RuntimeError, match="timed out"):
        s7.run_walkforward(walkforward_files(tmp_path, "1.0"), {"model": "ridge"}, tmp_path / "o", "x", "python")


def test_a_comparison_that_compared_nothing_is_not_a_success(tmp_path, monkeypatch, capsys):
    """[ML-11, SO-12, launcher-exe-name] Without the C++ program every case is skipped, but the exit code said 'all equal'."""
    monkeypatch.setattr(cmp, "find_cpp_binary", lambda: None)
    monkeypatch.setattr(cmp, "TABLES", tmp_path)
    monkeypatch.setattr(sys, "argv", ["compare_py_cpp", "--quick"])
    with pytest.raises(SystemExit) as stop:
        cmp.main()
    assert stop.value.code == 3 and "NOTHING was compared" in capsys.readouterr().out


@needs_cpp
@pytest.mark.skipif(os.name == "nt", reason="Windows refuses to open a folder in the first place")
def test_a_file_that_cannot_be_read_to_the_end_stops_the_program(tmp_path):
    """[read-error] A read that fails part-way looked like a shorter (here: empty) file. A folder opens but cannot be read."""
    r = subprocess.run([str(CPP), "bootstrap", "--series", str(tmp_path), "--block", "2", "--reps", "5", "--seed", "1",
                        "--out", str(tmp_path / "o.csv")], capture_output=True, text=True)
    assert r.returncode != 0 and "error while reading file" in r.stderr


@pytest.mark.skipif(not shutil.which("cmake") or not (shutil.which("make") or shutil.which("ninja")), reason="cmake not installed")
def test_apples_compiler_gets_the_flag_that_keeps_both_trainers_equal(tmp_path):
    """[appleclang-fma] CMake calls Apple's compiler 'AppleClang'. An exact comparison with 'Clang' left the flag out."""
    (tmp_path / "id.cmake").write_text("set(CMAKE_CXX_COMPILER_ID AppleClang)\n", encoding="utf-8")
    r = subprocess.run(["cmake", "-S", str(ROOT / "cpp" / "ml_trainer"), "-B", str(tmp_path / "b"),
                        f"-DCMAKE_PROJECT_ml_trainer_INCLUDE={(tmp_path / 'id.cmake').as_posix()}"], capture_output=True, text=True)
    if r.returncode != 0 and "CMAKE_CXX_COMPILER" in r.stderr:
        pytest.skip("no C++ compiler")
    assert r.returncode == 0, r.stderr[-1500:]
    made = [f for pattern in ("**/flags.make", "build.ninja", "*.vcxproj") for f in (tmp_path / "b").glob(pattern)]
    assert any("-ffp-contract=off" in f.read_text(encoding="utf-8", errors="replace") for f in made)
