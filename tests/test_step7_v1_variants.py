"""
test_step7_v1_variants.py -- the sample VARIANT hooks of model v1 (D48 rewrite).

A variant is a REGIME MASK (src.lib.sleeves.RegimeMask), not a row filter: the variant's own engine trade table gives
a month without a trade a NaN target, and the z-score columns are rebuilt with the mask's months left out of the
expanding history. primary = D48 policy mask, skip_covid_window_trades = A1, skip_regime_rt = R3 (closure OR TSA,
read at the entry date), skip_covid_base = D21, a2_all_months = A2 (no mask).

Tested on SYNTHETIC data (tests/test_step7_support.py); the z rebuilds are cross-checked against the REAL Step 2
sleeve builder (src/lib/sleeves.build_sleeve_A with the same regime), an independent code path.

Run: python -m pytest -q tests/test_step7_v1_variants.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.step7_train as s7
from src.lib import runlog
from src.lib.signals import expanding_z
from src.lib.sleeves import build_sleeve_A
from tests.test_step7_support import make_world, oracle_walkforward

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return make_world(tmp_path_factory.mktemp("variants_world"), end="2024-12")


@pytest.fixture(scope="module")
def loaded(world, tmp_path_factory):
    old = s7.TMP_DIR
    s7.TMP_DIR = tmp_path_factory.mktemp("variants_tmp") / "ml"
    try:
        tg = s7.load_engine_targets("A", tables_dir=world.tables_dir)
        f = s7.load_dataset(world.features_csv, s7.ENGINE_NET, targets=tg, casino_index_csv=world.casino_csv,
                            covid_filter="none")
    finally:
        s7.TMP_DIR = old
    return f


@pytest.fixture(autouse=True)
def _tmp_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(s7, "TMP_DIR", tmp_path / "ml")
    monkeypatch.setattr(s7, "HEAVY_BACKEND", "python")
    monkeypatch.setattr(runlog, "RUNS_CSV", tmp_path / "runs.csv")


def _excl(world, regime):
    """Independent expectation: the months the engine's own RegimeMask leaves out of the z history."""
    md = world.md.set_index("month")
    md = md.loc[md.index <= "2024-12"]
    return s7._feat.regime_exclude_months(md, regime), md


# ----------------------------------------------------------------------------------------------
# registry / primary
# ----------------------------------------------------------------------------------------------
def test_registry_primary_is_untouched_and_carries_the_d48_exclusion(loaded, world):
    assert s7.VARIANTS == ("primary", "skip_covid_window_trades", "a2_all_months", "skip_regime_rt", "skip_covid_base")
    assert set(s7.VARIANT_ENGINE_CONFIG) == set(s7.VARIANTS) == set(s7.VARIANT_Z_REGIME) == set(s7.VARIANT_FEATURE_SETS)
    assert s7.VARIANT_ENGINE_CONFIG["skip_regime_rt"] == "A_regime_r3"            # FX-E3: R3 comes from the entry-date config
    out, info = s7.apply_variant(loaded, "primary", model_data_csv=world.model_data_csv)
    assert out is loaded and info["n_before"] == info["n_after"] == len(loaded) and info["dropped_months"] == []
    expected, _ = _excl(world, "policy")
    assert out.attrs["z_exclude_months"] == expected and "2020-03" in expected and "2021-11" in expected
    with pytest.raises(ValueError, match="unknown variant"):
        s7.apply_variant(loaded, "skip_everything")


# ----------------------------------------------------------------------------------------------
# z rebuilds: every non-primary variant, against an independent expanding z and the real sleeve builder
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("variant,regime", [("skip_covid_base", "d21_covid_base"),
                                            ("skip_covid_window_trades", "a1_handoff_window"),
                                            ("skip_regime_rt", "r3"), ("a2_all_months", "none")])
def test_variant_rebuilds_the_z_scores_with_its_own_mask_and_keeps_every_row(loaded, world, variant, regime):
    before = loaded.copy()
    new, info = s7.apply_variant(loaded, variant, model_data_csv=world.model_data_csv, casino_index_csv=world.casino_csv)
    assert info["n_after"] == info["n_before"] == len(loaded) and info["dropped_months"] == [] and info["z_regime"] == regime
    pd.testing.assert_frame_equal(loaded, before)                                        # the caller's frame is untouched
    excl, md = _excl(world, regime)
    assert new.attrs["z_exclude_months"] == excl
    flags = pd.Series([1.0 if m in set(excl) else 0.0 for m in md.index], index=md.index)
    expected = expanding_z(md["excess_natl"], exclude=flags, past_only=True, min_periods=12)
    got = new.set_index("row_id")["excess_natl"]
    np.testing.assert_allclose(got.to_numpy(float), expected.loc[got.index].to_numpy(float), equal_nan=True, atol=1e-12)
    assert {"excess_natl", "avi_excess_natl_z", "cji_excess_natl_z", "cji_apriori_excess_natl_z"} <= set(info["recomputed_columns"])
    # the casino-index z follows the same mask
    ci = pd.read_csv(world.casino_csv).set_index("month")
    cflags = pd.Series([1.0 if m in set(excl) else 0.0 for m in ci.index], index=ci.index)
    cexp = expanding_z(ci["casino_jet_index_apriori_excess_natl"], exclude=cflags, past_only=True)
    cgot = new.set_index("row_id")["cji_apriori_excess_natl_z"]
    np.testing.assert_allclose(cgot.to_numpy(float), cexp.loc[cgot.index].to_numpy(float), equal_nan=True, atol=1e-12)


@pytest.mark.parametrize("variant,regime", [("skip_covid_base", "d21_covid_base"),
                                            ("skip_covid_window_trades", "a1_handoff_window"),
                                            ("skip_regime_rt", "r3"), ("a2_all_months", "none")])
def test_b1_weights_equal_the_real_sleeve_a_weights_of_the_same_regime(loaded, world, variant, regime):
    new, _ = s7.apply_variant(loaded, variant, model_data_csv=world.model_data_csv, casino_index_csv=world.casino_csv)
    sleeve = {t.signal_month: t.weight for t in build_sleeve_A(world.md, params={"regime": regime})}
    w_b1, _z = s7.baseline_weight_and_signal({k: k for k in ("excess_natl", "longrange_excess_natl", "lr_share_chg")}, new, "B1",
                                             s7.signal_month_index(new), already_z=new.attrs["resolved"]["aviation_already_z"])
    b1 = pd.Series(w_b1.to_numpy(float), index=new["row_id"].to_numpy())
    traded = b1.index.intersection(list(sleeve))
    assert len(traded) > 20
    np.testing.assert_allclose(b1.loc[traded].to_numpy(float), np.array([sleeve[m] for m in traded]), atol=1e-12)


def test_the_models_prediction_z_leaves_the_masked_months_out_of_its_history():
    months = pd.Index([str(m) for m in pd.period_range("2017-01", "2019-12", freq="M")])
    rng = np.random.default_rng(1)
    pred = pd.Series(rng.normal(size=len(months)))
    pred.iloc[20:24] = 50.0                                   # huge predictions in four masked months
    w_all, z_all = s7.predictions_to_weight(pred, months)
    w_ex, z_ex = s7.predictions_to_weight(pred, months, exclude_months=list(months[20:24]))
    np.testing.assert_allclose(z_ex.iloc[:20].to_numpy(float), z_all.iloc[:20].to_numpy(float), equal_nan=True)   # same before the mask
    assert z_ex.iloc[26] != z_all.iloc[26]                                                                   # the masked outliers no longer sit in the history
    assert (w_ex.abs() <= s7.WEIGHT_CAP + 1e-12).all()


def test_variants_need_the_model_data_and_the_casino_index_they_rebuild_from(loaded, world, tmp_path):
    with pytest.raises(s7.VariantUnavailable, match="model data file not found"):
        s7.apply_variant(loaded, "skip_covid_base", model_data_csv=tmp_path / "nope.csv", casino_index_csv=world.casino_csv)
    with pytest.raises(s7.VariantUnavailable, match="casino-jet-index"):
        s7.apply_variant(loaded, "skip_covid_base", model_data_csv=world.model_data_csv, casino_index_csv=None)
    ok, why = s7.variant_status("skip_covid_base", model_data_csv=tmp_path / "nope.csv")
    assert not ok and "not found" in why
    assert s7.variant_status("skip_covid_base", model_data_csv=world.model_data_csv)[0]
    assert s7.variant_status("primary")[0]


def test_covid_base_months_helper_matches_the_flag_and_the_calendar_rule(world):
    md = world.md.set_index("month")
    from_flag = s7.covid_base_months(md)
    from_rule = s7.covid_base_months(md.drop(columns=["covid_base_flag"]))
    assert from_flag == from_rule and from_flag[0] == "2021-03" and from_flag[-1] == "2023-06" and len(from_flag) == 28


def test_r3_is_reported_unavailable_when_the_regime_file_is_missing(world, tmp_path):
    ok, why = s7.variant_status("skip_regime_rt", model_data_csv=world.model_data_csv, regime_csv=tmp_path / "regime_daily.csv")
    assert not ok and "regime file not found" in why
    assert s7.variant_status("skip_regime_rt", model_data_csv=world.model_data_csv)[0]


# ----------------------------------------------------------------------------------------------
# end to end: every variant runs, is labelled, and is logged as its own trial
# ----------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def runs_by_variant(world, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("variants_runs")
    out = {}
    old = (s7.TMP_DIR, s7.HEAVY_BACKEND, runlog.RUNS_CSV)
    s7.TMP_DIR, s7.HEAVY_BACKEND, runlog.RUNS_CSV = tmp / "ml", "python", tmp / "runs.csv"
    try:
        for v in s7.VARIANTS:
            out[v] = s7.run_step7(world.features_csv, world.catalog_csv, s7.ENGINE_NET, f"v_{v}", tables_dir=world.tables_dir, variant=v,
                                  model_data_csv=world.model_data_csv, casino_index_csv=world.casino_csv,
                                  models=["ridge"], walkforward_fn=oracle_walkforward, backend="python", parity="none",
                                  out_tables=tmp / "t", out_plots=tmp / "p", out_results=tmp / "r",
                                  boot_reps=40, boot_block=3, perm_reps=100, seed=3)
    finally:
        s7.TMP_DIR, s7.HEAVY_BACKEND, runlog.RUNS_CSV = old
    out["_runs"] = pd.read_csv(tmp / "runs.csv")
    out["_runs_csv"] = tmp / "runs.csv"
    return out


def test_every_variant_runs_keeps_all_rows_and_is_labelled(runs_by_variant):
    prim = runs_by_variant["primary"]
    for v in s7.VARIANTS:
        r = runs_by_variant[v]
        assert r["variant"] == v and r["verdict"]["code"] in s7.VERDICT_CODES
        assert r["purge_failures"] == [] and len(r["full"]) == len(prim["full"])            # a mask never drops rows
        first = Path(r["checkpoint_path"]).read_text(encoding="utf-8").splitlines()[0]
        assert first.startswith("VERDICT:")
    text = Path(runs_by_variant["skip_covid_base"]["checkpoint_path"]).read_text(encoding="utf-8")
    assert "Variant `skip_covid_base`" in text and "Rebuilt z-score columns" in text
    assert "Labels and disclosures (model v1)" in text and "ABANDONED" in text


def test_a2_runs_only_its_own_feature_sets(runs_by_variant):
    ids = {t.trial_id for t in runs_by_variant["a2_all_months"]["trials"]}
    assert not any(i.endswith(("_F0", "_F1", "_F2", "_F3", "_F4")) for i in ids)
    assert "ridge_F4a" in ids
    assert not any(i.endswith("c") for i in ids if i.startswith("ridge_"))                    # no conservative twins off the primary sample


def test_each_variant_is_a_distinct_logged_trial(runs_by_variant):
    runs = runs_by_variant["_runs"]
    labels = runs["variant"].astype(str)
    total = 0
    for v in s7.VARIANTS:
        n_ok = sum(1 for t in runs_by_variant[v]["trials"] if t.status == "ok")
        assert labels.str.endswith(f"|net|{v}").sum() == n_ok
        total += n_ok
        assert runs.loc[labels.str.endswith(f"|net|{v}"), "sample"].eq(f"dev_{v}").all()     # FX-M2: dev rows only, labelled
    assert len(set(labels)) == total and s7.monthly_trial_stats(runs_by_variant["_runs_csv"]).n_trials == total


def test_holdout_rows_never_enter_the_dsr_universe(runs_by_variant, tmp_path):
    runs = runs_by_variant["_runs"].copy()
    n0 = s7.monthly_trial_stats(runs_by_variant["_runs_csv"]).n_trials
    extra = runs.iloc[[0]].copy()
    extra["variant"] = "ridge_F0|net|holdout_x"
    extra["sample"] = "holdout"
    p = tmp_path / "runs_with_holdout.csv"
    pd.concat([runs, extra]).to_csv(p, index=False)
    assert s7.monthly_trial_stats(p).n_trials == n0
