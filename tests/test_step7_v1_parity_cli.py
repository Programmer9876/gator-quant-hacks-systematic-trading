"""
test_step7_v1_parity_cli.py -- strict Python/C++ parity hooks and the command line of src/step7_train.py (v1).

The parity hooks only READ src/ml (trainer_py, compare_py_cpp) and cpp/ml_trainer/build/ml_trainer.exe -- another job is
fixing the C++ logit while these were written, so the real-binary tests use RIDGE only (the logit parity is that job's
own test) and skip when the binary is missing. The command-line tests swap the trainer for the numpy oracle, so they
need no binary. Synthetic data only; every output goes under pytest's tmp_path (--out-root), never under results/.

Run: python -m pytest -q tests/test_step7_v1_parity_cli.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.step7_train as s7
from src.config import ROOT
from src.lib import runlog
from tests.test_step7_support import make_world, oracle_walkforward

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")

CPP_BIN = ROOT / "cpp" / "ml_trainer" / "build" / "ml_trainer.exe"
needs_cpp = pytest.mark.skipif(not CPP_BIN.exists(), reason="C++ trainer binary not built")
FAST = dict(boot_reps=40, boot_block=3, perm_reps=100, seed=5)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return make_world(tmp_path_factory.mktemp("parity_world"), end="2023-12")


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(s7, "TMP_DIR", tmp_path / "ml")
    monkeypatch.setattr(s7, "HEAVY_BACKEND", "python")
    monkeypatch.setattr(runlog, "RUNS_CSV", tmp_path / "runs.csv")
    monkeypatch.setattr(s7, "MODEL_CONFIGS", {"ridge": dict(model="ridge", inner_cv=0)})      # fast Python reference


def _run(world, tmp_path, tag="par", **kw):
    args = dict(tables_dir=world.tables_dir, casino_index_csv=world.casino_csv, model_data_csv=world.model_data_csv,
                make_plots=False, log_runs=False, out_tables=tmp_path / "t", out_plots=tmp_path / "p", out_results=tmp_path / "r", **FAST)
    args.update(kw)
    return s7.run_step7(world.features_csv, world.catalog_csv, s7.ENGINE_NET, tag, **args)


# ----------------------------------------------------------------------------------------------
# which trials get re-run: the FINAL SELECTIONS
# ----------------------------------------------------------------------------------------------
def _model(tid, sharpe, dsr, ic):
    t = s7.TrialResult(trial_id=tid, kind="model", model="ridge", feature_set="F0", status="ok")
    t.metrics = dict(sharpe=sharpe, dsr=dsr, ic=ic)
    return t


def test_parity_scope_selected_picks_the_best_by_sharpe_dsr_and_ic_once_each():
    trials = [_model("a", 1.0, 0.5, 0.1), _model("b", 2.0, 0.9, 0.2), _model("c", 1.5, 0.99, 0.05), _model("d", 0.1, 0.1, 0.4),
              s7.TrialResult(trial_id="B1", kind="baseline", model="rule", feature_set="n/a", status="ok"),
              s7.TrialResult(trial_id="x", kind="model", model="ridge", feature_set="F1", status="FAIL")]
    assert [t.trial_id for t in s7._parity_select(trials, "selected")] == ["b", "c", "d"]        # Sharpe b, DSR c, IC d
    assert [t.trial_id for t in s7._parity_select(trials, "best")] == ["b"]                      # the cheap scope: best Sharpe only
    assert [t.trial_id for t in s7._parity_select(trials, "all")] == ["a", "b", "c", "d"]        # every trained model
    assert s7._parity_select(trials, "none") == []
    one = [_model("a", 1.0, 0.9, 0.3), _model("b", 0.5, 0.1, 0.0)]
    assert [t.trial_id for t in s7._parity_select(one, "selected")] == ["a"]                     # one trial is best on all three
    nothing = [_model("a", np.nan, np.nan, np.nan)]
    assert [t.trial_id for t in s7._parity_select(nothing, "selected")] == ["a"]                 # unscored: still check the first


# ----------------------------------------------------------------------------------------------
# the real C++ vs Python reference
# ----------------------------------------------------------------------------------------------
@needs_cpp
def test_strict_parity_passes_for_the_final_selections_and_checks_the_decisions_not_just_the_predictions(world, tmp_path):
    r = _run(world, tmp_path, backend="cpp", parity="selected", strict_parity=True)
    rows = r["parity_rows"]
    assert 1 <= len(rows) <= 3
    for row in rows:
        assert row["status"] == "PASS" and row["max_abs_diff"] <= 1e-9
        assert row["weight_max_abs_diff"] <= 1e-6                                   # the positions agree
        assert row["sharpe_cpp"] == pytest.approx(row["sharpe_py"], abs=1e-6)       # and so does the window Sharpe
    selected = {row["trial_id"] for row in rows}
    best = max((t for t in r["trials"] if t.kind == "model" and t.status == "ok" and pd.notna(t.metrics["sharpe"])),
               key=lambda t: t.metrics["sharpe"])
    assert best.trial_id in selected
    assert "Python / C++ parity" in Path(r["checkpoint_path"]).read_text(encoding="utf-8")
    # the Python re-run really wrote its own preds file next to the C++ one
    assert list((tmp_path / "ml").rglob("*_parity_python_preds.csv"))


@needs_cpp
def test_a_tampered_python_prediction_fails_strict_parity_and_is_only_recorded_when_not_strict(world, tmp_path, monkeypatch):
    real = s7.run_python_trainer

    def tampered(args, timeout):
        out = real(args, timeout)
        path = Path(args[args.index("--out") + 1])
        d = pd.read_csv(path, float_precision="round_trip")
        k = d["pred"].last_valid_index()
        d.loc[k, "pred"] = d.loc[k, "pred"] + 1e-3
        d.to_csv(path, index=False, float_format="%.17g")
        return out

    monkeypatch.setattr(s7, "run_python_trainer", tampered)
    with pytest.raises(RuntimeError, match="PARITY FAIL"):
        _run(world, tmp_path, backend="cpp", parity="selected", strict_parity=True)
    r = _run(world, tmp_path, backend="cpp", parity="selected", strict_parity=False)
    assert r["parity_rows"] and all(row["status"] == "FAIL" for row in r["parity_rows"])
    assert any("FAIL" in line for line in Path(r["checkpoint_path"]).read_text(encoding="utf-8").splitlines() if line.startswith("- `"))


def test_without_the_cpp_binary_parity_is_skipped_loudly_and_strict_mode_refuses(world, tmp_path, monkeypatch):
    monkeypatch.setattr(s7, "find_cpp_binary", lambda: None)
    assert s7.resolve_backend("auto") == "python"
    r = _run(world, tmp_path, backend="auto", parity="selected", walkforward_fn=oracle_walkforward)
    assert r["parity_rows"] and all(row["status"] == "SKIP" and "C++ trainer not built" in row["note"] for row in r["parity_rows"])
    with pytest.raises(RuntimeError, match="strict parity requested but C\\+\\+ trainer not built"):
        _run(world, tmp_path, backend="auto", parity="selected", strict_parity=True, walkforward_fn=oracle_walkforward)
    with pytest.raises(ValueError, match="backend must be"):
        s7.resolve_backend("fortran")


def test_parity_none_runs_nothing(world, tmp_path):
    r = _run(world, tmp_path, backend="python", parity="none", walkforward_fn=oracle_walkforward)
    assert r["parity_rows"] == []


# ----------------------------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------------------------
def _argv(world, tmp_path, *extra):
    return ["--features-csv", str(world.features_csv), "--feature-catalog", str(world.catalog_csv),
            "--tables-dir", str(world.tables_dir), "--casino-index", str(world.casino_csv),
            "--model-data", str(world.model_data_csv), "--regime-csv", str(tmp_path / "no_regime.csv"),
            "--models", "ridge", "--backend", "python", "--parity", "none", "--boot-reps", "40", "--boot-block", "3",
            "--perm-reps", "100", "--runs-csv", str(tmp_path / "runs.csv"), "--out-root", str(tmp_path / "out"),
            "--no-plots", *extra]


def test_check_lists_the_inputs_and_writes_nothing(world, tmp_path, capsys):
    before = {p for p in tmp_path.rglob("*")}
    code = s7.main(["--check", "--features-csv", str(world.features_csv), "--tables-dir", str(world.tables_dir),
                    "--regime-csv", str(tmp_path / "no_regime.csv"), "--casino-index", str(world.casino_csv),
                    "--model-data", str(world.model_data_csv)])
    out = capsys.readouterr().out
    assert code == 0
    for key in ("features_csv", "gross_trade_table", "net_trade_table", "regime_monthly_csv", "cpp_trainer", "net_possible_from_files"):
        assert key in out
    rep = s7.readiness_report(features_csv=world.features_csv, tables_dir=world.tables_dir, regime_csv=tmp_path / "no_regime.csv",
                              casino_index_csv=world.casino_csv, model_data_csv=world.model_data_csv)
    assert rep["gross_trade_table"] and rep["net_trade_table"] and rep["net_possible_from_files"]
    assert rep["regime_monthly_csv"] is False and "regime file not found" in rep["regime_note"]
    assert {p for p in tmp_path.rglob("*")} == before                                    # nothing written


def test_readiness_says_net_is_impossible_from_a_gross_only_folder(world, tmp_path):
    d = tmp_path / "only_gross"
    d.mkdir()
    (d / "trades_A.csv").write_bytes((world.tables_dir / "trades_A.csv").read_bytes())
    rep = s7.readiness_report(features_csv=world.features_csv, tables_dir=d)
    assert rep["gross_trade_table"] and not rep["net_trade_table"] and rep["net_possible_from_files"] is False


def test_cli_single_run_writes_under_out_root_only_and_logs_to_the_given_runs_csv(world, tmp_path, monkeypatch):
    monkeypatch.setattr(s7, "run_walkforward", oracle_walkforward)
    tag = "clitest_single"
    code = s7.main(_argv(world, tmp_path, "--tag", tag, "--target", "engine_net"))
    assert code == 0
    out = tmp_path / "out"
    assert (out / f"checkpoint_model_{tag}.md").exists()
    assert (out / "tables" / f"model_{tag}_trials.csv").exists() and (out / "tables" / f"model_{tag}_overfit.csv").exists()
    assert not (ROOT / "results" / f"checkpoint_model_{tag}.md").exists()                # the real results tree is untouched
    assert not (ROOT / "results" / "tables" / f"model_{tag}_trials.csv").exists()
    assert len(pd.read_csv(tmp_path / "runs.csv")) == 8                                    # F0-F4 + F4a ridge + B1 + B2
    first = (out / f"checkpoint_model_{tag}.md").read_text(encoding="utf-8").splitlines()[0]
    assert first.startswith("VERDICT:")


def test_cli_variant_all_runs_what_it_can_skips_what_it_cannot_and_gives_every_variant_the_same_dsr_universe(world, tmp_path, monkeypatch):
    monkeypatch.setattr(s7, "run_walkforward", oracle_walkforward)
    tag = "clitest_all"
    code = s7.main(_argv(world, tmp_path, "--tag", tag, "--variant", "all"))
    assert code == 0                                                                       # a missing regime file is reported, not fatal
    out = tmp_path / "out"
    summary = pd.read_csv(out / "tables" / f"model_{tag}_variants.csv").set_index("variant")
    assert summary.loc["skip_regime_rt", "status"] == "unavailable" and "regime file not found" in summary.loc["skip_regime_rt", "note"]
    ok_variants = ["primary", "skip_covid_base", "skip_covid_window_trades", "a2_all_months"]
    assert (summary.loc[ok_variants, "status"] == "ok").all()
    # outputs per variant tag
    tags = {v: (tag if v == "primary" else f"{tag}_{v}") for v in ok_variants}
    for v, t in tags.items():
        assert (out / f"checkpoint_model_{t}.md").exists(), v
    assert not (out / f"checkpoint_model_{tag}_skip_regime_rt.md").exists()
    # the second pass: ALL variants' scored trials are in every variant's DSR universe, whatever the run order
    scored = [int(pd.read_csv(out / "tables" / f"model_{t}_trials.csv")["sharpe"].notna().sum()) for t in tags.values()]
    assert scored[0] == scored[2] == 8 and scored[1] == 2 and scored[3] == 3   # D21 leaves the models no active month in this short sample; a2 runs F4a only (no F5 columns) + B1 + B2
    ns = [pd.read_csv(out / "tables" / f"model_{t}_overfit.csv")["dsr_n_trials"].iloc[0] for t in tags.values()]
    assert ns == [sum(scored)] * 4
    assert len(pd.read_csv(tmp_path / "runs.csv")) == sum(scored)                          # and nothing was logged twice


def test_cli_single_unavailable_variant_or_target_returns_exit_code_3(world, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(s7, "run_walkforward", oracle_walkforward)
    assert s7.main(_argv(world, tmp_path, "--tag", "x", "--variant", "skip_regime_rt")) == 3
    assert "SKIPPED" in capsys.readouterr().err
    empty = tmp_path / "empty_tables"
    empty.mkdir()
    argv = _argv(world, tmp_path, "--tag", "y")
    argv[argv.index("--tables-dir") + 1] = str(empty)
    assert s7.main(argv) == 3
    assert "no engine trade table" in capsys.readouterr().err


def test_cli_missing_features_file_exits_with_a_clear_message(tmp_path):
    with pytest.raises(SystemExit, match="features file not found"):
        s7.main(["--features-csv", str(tmp_path / "nope.csv")])


def test_net_target_without_a_net_table_explains_what_to_do(world, tmp_path):
    d = tmp_path / "only_gross"
    d.mkdir()
    (d / "trades_A.csv").write_bytes((world.tables_dir / "trades_A.csv").read_bytes())
    with pytest.raises(s7.TargetUnavailable, match="--net-from-step3"):
        s7.run_step7(world.features_csv, world.catalog_csv, s7.ENGINE_NET, "nonet", tables_dir=d, models=["ridge"],
                     model_data_csv=world.model_data_csv, walkforward_fn=oracle_walkforward, backend="python", parity="none", log_runs=False, make_plots=False,
                     out_tables=tmp_path / "t", out_plots=tmp_path / "p", out_results=tmp_path / "r", **FAST)
    # the GROSS target needs nothing but the Step 2 table
    r = s7.run_step7(world.features_csv, world.catalog_csv, s7.ENGINE_GROSS, "gross", tables_dir=d, models=["ridge"],
                     model_data_csv=world.model_data_csv, walkforward_fn=oracle_walkforward, backend="python", parity="none", log_runs=False, make_plots=False,
                     out_tables=tmp_path / "t", out_plots=tmp_path / "p", out_results=tmp_path / "r", **FAST)
    p = r["predictions_df"]
    w = p[p["in_window"]]
    np.testing.assert_allclose(w["pnl"].to_numpy(float), (w["weight"] * w["y_gross"]).to_numpy(float), atol=1e-15)    # gross: no cost
    assert (w["cost_unit"] == 0).all()
    assert not Path(r["checkpoint_path"]).read_text(encoding="utf-8").startswith("PRELIMINARY")
