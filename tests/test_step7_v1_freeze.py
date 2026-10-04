"""
test_step7_v1_freeze.py -- model-v1 additions that the real run relies on (FX-M1, FX-M3, FX-D1, FX-D7, A2/F5, the
frozen selections for the holdout).  Small and fast; the real-file checks skip when the files are not built.

Run: python -m pytest -q tests/test_step7_v1_freeze.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import src.step7_features as feat
import src.step7_train as s7
from src.config import DATA, RESULTS

FEATURES = DATA / "ml" / "features_monthly.csv"
CATALOG = DATA / "ml" / "feature_catalog.csv"
FROZEN = RESULTS / "frozen_model_v1.json"
needs_real = pytest.mark.skipif(not (FEATURES.exists() and CATALOG.exists()), reason="real features file not built")


@needs_real
def test_feature_sets_f4a_f5_and_the_conservative_twins_are_built_from_the_real_columns():
    raw = pd.read_csv(FEATURES, low_memory=False)
    df, _notes, _z = s7.canonicalize_real_column_names(raw)
    df, _t1 = s7.add_t1_lags(df, s7.GAMING_T1_SOURCE)
    sets, notes = s7.select_feature_sets(df, pd.read_csv(CATALOG))
    assert set(sets) == {"F0", "F1", "F2", "F3", "F4", "F4a", "F5", "F1c", "F2c", "F3c", "F4c"}
    learned, apriori = "cji_excess_natl_z", "cji_apriori_excess_natl_z"
    assert learned in sets["F4"] and apriori in sets["F4"]
    assert sets["F4a"] == sets["F3"] + [apriori] and learned not in sets["F4a"]             # FX-M1: the clean F4
    assert learned not in sets["F5"] and apriori in sets["F5"]                               # F5 is built on the a-priori index
    assert set(s7.F5_REGIME_FEATURES) <= set(sets["F5"]) and len(s7.F5_REGIME_FEATURES) == 7
    for k in ("F1c", "F2c", "F3c", "F4c"):                                                   # FX-M3: month t-1 TFMSC z-scores
        assert set(s7.CONS_AVIATION.values()) <= set(sets[k])
        assert "longrange_excess_natl" not in sets[k] and "lr_share_chg" not in sets[k]
    assert set(s7.CJI_LAG1) <= set(sets["F4c"]) and not (set(s7.CJI_LAG1) & set(sets["F4"]))
    assert "F4a" in notes and "F5" in notes


def test_trial_labels_for_the_live_adsb_assumption_and_the_look_ahead_flag():
    assert s7.trial_labels("B2", "n/a", "baseline") == ("live_adsb_assumption", "")
    assert s7.trial_labels("B2c", "n/a", "baseline") == ("conservative", "")
    assert s7.trial_labels("B1", "n/a", "baseline") == ("", "")
    assert s7.trial_labels("ridge_F1", "F1", "model") == ("live_adsb_assumption", "")
    assert s7.trial_labels("ridge_F0", "F0", "model") == ("", "")
    assert s7.trial_labels("gbm_F4", "F4", "model") == ("live_adsb_assumption", "cji_learned_propensities")
    assert s7.trial_labels("gbm_F4c", "F4c", "model") == ("conservative", "cji_learned_propensities")
    assert s7.trial_labels("gbm_F4a", "F4a", "model")[1] == ""


def test_the_twins_are_counted_on_the_primary_sample_only():
    assert {"F1c", "F2c", "F3c", "F4c"} <= set(s7.VARIANT_FEATURE_SETS["primary"])
    for v in ("skip_covid_window_trades", "skip_regime_rt", "skip_covid_base"):
        assert not any(k.endswith("c") for k in s7.VARIANT_FEATURE_SETS[v])
    assert s7.VARIANT_FEATURE_SETS["a2_all_months"] == ["F4a", "F5"]


def test_daily_regime_inputs_are_read_strictly_before_the_decision_day():
    idx = pd.to_datetime(["2020-05-01", "2020-05-04", "2020-05-05"])
    d = pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=idx)
    val, day = feat.daily_value_strictly_before(d, "x", pd.Timestamp("2020-05-05"))
    assert val == 2.0 and day == pd.Timestamp("2020-05-04")                 # the row dated D is public only from 17:00 ET on D
    val, _ = feat.daily_value_strictly_before(d, "x", pd.Timestamp("2020-06-30"))
    assert np.isnan(val)                                                    # a file that stopped long ago is NaN, not carried forward
    assert np.isnan(feat.daily_value_strictly_before(d, "x", pd.Timestamp("2020-05-01"))[0])


def test_control_reader_is_strict_for_date_only_decisions():
    fac = pd.DataFrame({"month": pd.to_datetime(["2020-01-01", "2020-02-01"]), "c": [1.0, 2.0],
                        "c__public": pd.to_datetime(["2020-02-10", "2020-03-10"])})
    assert feat.control_value_and_public(fac, pd.Timestamp("2020-03-10"), "c")[0] == 1.0       # released that day: not yet usable
    assert feat.control_value_and_public(fac, pd.Timestamp("2020-03-11"), "c")[0] == 2.0


@needs_real
def test_real_features_file_fx_d7_holdout_proxy_is_nan_and_stamps_never_exceed_the_decision():
    f = pd.read_csv(FEATURES)
    assert f.loc[~f["dev_sample"].astype(bool), "target_proxy"].isna().all()
    assert f.loc[f["dev_sample"].astype(bool), "target_proxy"].notna().mean() > 0.95
    dec = pd.to_datetime(f["decision_ts"])
    for c in [c for c in f.columns if c.endswith("__public") and c != "cny_month__public"]:
        pub = pd.to_datetime(f[c].replace("", pd.NA))
        assert not (pub.notna() & (pub >= dec)).any(), c                   # strict D3 rule for every stamp
    assert {"reg_inperson_share", "reg_tsa_level_vs_baseline", "cji_apriori_excess_natl_z_lag1"} <= set(f.columns)


@pytest.mark.skipif(not FROZEN.exists(), reason="model v1 not run yet")
def test_frozen_selection_has_everything_the_holdout_needs():
    d = json.loads(FROZEN.read_text(encoding="utf-8"))
    assert d["schema"] == "frozen_model_v1" and d["target"] == "engine_net" and d["dev_end"].startswith("2024-12-31")
    assert d["walk_forward"]["min_train"] == 36 and d["walk_forward"]["embargo_days"] == 30
    assert d["features_csv_sha256"] and d["ml_beats_rules_primary"] in s7.VERDICT_CODES
    variants = {s["variant"] for s in d["selections"]}
    assert variants == set(s7.VARIANTS)
    for sel in d["selections"]:
        assert sel["role"] in ("best_sharpe", "best_dsr", "best_ic", "rule") and sel["position_rule"]
        if sel["kind"] == "model":
            assert sel["feature_cols"] and sel["model_config"]["embargo_days"] == 30
    assert any(s["role"] == "rule" and s["trial_id"] == "B1" for s in d["selections"])
    assert "ONCE" in d["holdout_protocol"]


def test_variants_section_replaces_itself_and_keeps_the_first_line(tmp_path):
    p = tmp_path / "checkpoint.md"
    p.write_text("VERDICT: NOT SHOWN -- x\n\n# body\n", encoding="utf-8")
    row = dict(status="ok", n_rows=10, n_active=5, window_first="2022-01", best_model="m", best_model_sharpe=0.5,
               best_model_dsr=0.1, best_rule="B1", best_rule_sharpe=0.2, pbo=0.4, verdict="NOT_SHOWN")
    for _ in range(2):
        s7.append_variants_section(p, {"primary": row, "skip_regime_rt": dict(status="unavailable", note="no file")}, {})
    text = p.read_text(encoding="utf-8")
    assert text.splitlines()[0].startswith("VERDICT:") and text.count("## Sample variants side by side") == 1
    assert "| primary | D48 primary | ok |" in text and "unavailable" in text
