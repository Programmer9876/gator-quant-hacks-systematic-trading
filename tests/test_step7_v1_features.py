"""
test_step7_v1_features.py -- the model-v1 additions to src/step7_features.py (F4 casino-jet-index columns with
their look-ahead flag, and the D21/D36 hook of the z-score tables) plus the load-time F4 merge of
src/step7_train.py.

SYNTHETIC inputs only (the builders of tests/test_features.py and tests/test_step7_support.py); nothing is written
to data/ml/ and the real casino-index file is never read.

Run: python -m pytest -q tests/test_step7_v1_features.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import src.step7_features as feat
import src.step7_train as s7
from src.lib.signals import expanding_z
from tests.test_features import _build_synthetic
from tests.test_step7_support import make_casino_index, make_md, make_world

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


@pytest.fixture(scope="module")
def md():
    return make_md(end="2024-12")


@pytest.fixture(scope="module")
def ci(md, tmp_path_factory):
    p = tmp_path_factory.mktemp("ci") / "casino_jet_index_monthly.csv"
    make_casino_index(md).to_csv(p, index=False)
    return feat.load_casino_jet_index(p)


def test_the_f4_column_list_is_fixed_a_priori_and_flags_the_learned_one():
    assert tuple(feat.CASINO_INDEX_FEATURES) == ("cji_excess_natl_z", "cji_apriori_excess_natl_z")
    assert feat.CASINO_INDEX_LEARNED == ("cji_excess_natl_z",)
    assert feat.CASINO_INDEX_LOOKAHEAD_COL.startswith("meta_")                   # meta_ prefix: never a model input
    assert s7.CASINO_JET_INDEX_FEATURES == tuple(feat.CASINO_INDEX_FEATURES)


def test_casino_index_z_is_the_expanding_past_only_z_with_covid_months_left_out(ci, md):
    mdi = md.set_index("month")
    cols = feat.casino_index_columns(ci, mdi["covid_flag"], ["2017-03", "2019-06", "2024-10"])
    for fname, src in feat.CASINO_INDEX_FEATURES.items():
        expected = expanding_z(ci[src].astype(float), exclude=mdi["covid_flag"].reindex(ci.index), past_only=True)
        for m in cols.index:
            assert cols.loc[m, fname] == pytest.approx(expected[m])
        # public stamps are copied from the index file, one per value, never after the OPSNET public date
        assert cols.loc["2019-06", fname + "__public"] == ci[src + "__public"]["2019-06"].strftime("%Y-%m-%d")
    assert list(cols[feat.CASINO_INDEX_LOOKAHEAD_COL]) == ["lookahead_full", "lookahead_partial", "after_training_clean"]


def test_months_the_index_does_not_cover_get_nan_and_blank_stamps(ci, md):
    cols = feat.casino_index_columns(ci, md.set_index("month")["covid_flag"], ["2014-01", "2030-01"])
    assert cols[list(feat.CASINO_INDEX_FEATURES)].isna().all().all()
    assert (cols["cji_excess_natl_z__public"] == "").all() and (cols[feat.CASINO_INDEX_LOOKAHEAD_COL] == "").all()


def test_extra_exclude_is_the_d21_hook_and_the_default_call_is_unchanged(md, ci):
    mdi = md.set_index("month")
    base = [m for m in mdi.index[mdi["covid_base_flag"] == 1]]
    default = feat.aviation_z_tables(mdi)
    with_none = feat.aviation_z_tables(mdi, extra_exclude=None)
    for c in feat.AVIATION_COLS:
        pd.testing.assert_series_equal(default[c], with_none[c])
        pd.testing.assert_series_equal(default[c], expanding_z(mdi[c], exclude=mdi["covid_flag"], past_only=True))
    d21 = feat.aviation_z_tables(mdi, extra_exclude=base)
    excl = ((mdi["covid_flag"] == 1) | (mdi["covid_base_flag"] == 1)).astype(int)
    pd.testing.assert_series_equal(d21["excess_natl"], expanding_z(mdi["excess_natl"], exclude=excl, past_only=True))
    # months before the excluded block are untouched, months after it move
    early = [m for m in mdi.index if "2016-01" <= m <= "2021-02"]
    np.testing.assert_allclose(d21["excess_natl"].loc[early].to_numpy(float), default["excess_natl"].loc[early].to_numpy(float), equal_nan=True)
    assert np.nanmax(np.abs(d21["excess_natl"].loc["2023-07":].to_numpy(float) - default["excess_natl"].loc["2023-07":].to_numpy(float))) > 0.1
    # the casino-index tables take the same hook
    z_def = feat.casino_index_z_tables(ci, mdi["covid_flag"])
    z_d21 = feat.casino_index_z_tables(ci, mdi["covid_flag"], extra_exclude=base)
    assert not np.allclose(z_def["cji_excess_natl_z"].loc["2023-07":].to_numpy(float), z_d21["cji_excess_natl_z"].loc["2023-07":].to_numpy(float), equal_nan=True)


def test_build_features_is_unchanged_by_default_and_adds_exactly_the_f4_columns_when_asked(tmp_path, monkeypatch):
    import src.lib.factors as factors_mod
    model_data_path, prices_path, factors_path, corp_events_path = _build_synthetic(tmp_path)
    monkeypatch.setattr(factors_mod, "_FACTORS_CSV", factors_path)
    monkeypatch.setattr(factors_mod, "_cache", None)
    monkeypatch.setattr(feat, "MONTH_START", "2020-01")
    monkeypatch.setattr(feat, "MONTH_END", "2021-12")
    base = feat.build_features(model_data_path, prices_path, factors_path, corp_events_path)
    ci_path = tmp_path / "casino_jet_index_monthly.csv"
    make_casino_index(make_md(start="2019-01", end="2021-12")).to_csv(ci_path, index=False)
    with_f4 = feat.build_features(model_data_path, prices_path, factors_path, corp_events_path, casino_index_path=ci_path)
    added = [c for c in with_f4.columns if c not in base.columns]
    lag1 = list(feat.CASINO_INDEX_LAG1)                                              # FX-M3 conservative twins (previous month's z)
    assert sorted(added) == sorted(list(feat.CASINO_INDEX_FEATURES) + [f + "__public" for f in feat.CASINO_INDEX_FEATURES]
                                   + lag1 + [f + "__public" for f in lag1] + [feat.CASINO_INDEX_LOOKAHEAD_COL])
    pd.testing.assert_frame_equal(with_f4[list(base.columns)], base)                 # nothing else moved
    # no look-ahead: every new __public date is on or before the row's decision_ts (build_features asserts it too)
    dec = pd.to_datetime(with_f4["decision_ts"])
    for f in feat.CASINO_INDEX_FEATURES:
        pub = pd.to_datetime(with_f4[f + "__public"].replace("", pd.NA))
        assert not (pub.notna() & (pub > dec)).any()
    # the catalog documents every written column when the F4 rows are requested
    cat = feat.build_feature_catalog(include_casino_index=True)
    assert set(c for c in with_f4.columns if not c.endswith("__public")) <= set(cat["feature"])
    assert set(feat.build_feature_catalog()["feature"]).isdisjoint(feat.CASINO_INDEX_FEATURES)        # default catalog: no F4 rows
    learned = cat.set_index("feature").loc["cji_excess_natl_z", "rationale"]
    assert "LOOK-AHEAD" in learned and "no look-ahead" in cat.set_index("feature").loc["cji_apriori_excess_natl_z", "rationale"]


def test_a_casino_index_stamp_after_the_decision_would_be_caught_by_the_no_lookahead_assert(tmp_path, monkeypatch):
    import src.lib.factors as factors_mod
    model_data_path, prices_path, factors_path, corp_events_path = _build_synthetic(tmp_path)
    monkeypatch.setattr(factors_mod, "_FACTORS_CSV", factors_path)
    monkeypatch.setattr(factors_mod, "_cache", None)
    monkeypatch.setattr(feat, "MONTH_START", "2020-01")
    monkeypatch.setattr(feat, "MONTH_END", "2021-12")
    bad = make_casino_index(make_md(start="2019-01", end="2021-12"))
    bad["casino_jet_index_excess_natl__public"] = "2030-01-01"
    p = tmp_path / "bad_ci.csv"
    bad.to_csv(p, index=False)
    with pytest.raises(AssertionError, match="Look-ahead"):
        feat.build_features(model_data_path, prices_path, factors_path, corp_events_path, casino_index_path=p)


# ----------------------------------------------------------------------------------------------
# the load-time F4 merge of step7_train (used when features_monthly.csv has no F4 columns yet)
# ----------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return make_world(tmp_path_factory.mktemp("f4_world"), end="2022-12")


def test_load_dataset_merges_f4_when_the_features_file_has_none_and_f4_then_differs_from_f3(world, tmp_path, monkeypatch):
    monkeypatch.setattr(s7, "TMP_DIR", tmp_path / "ml")
    plain = s7.load_dataset(world.features_csv, "target_proxy")
    assert not any(c in plain.columns for c in s7.CASINO_JET_INDEX_FEATURES)
    sets, notes = s7.select_feature_sets(plain, pd.read_csv(world.catalog_csv))
    assert sets["F4"] == sets["F3"] and "F4 == F3" in notes["F4"]

    merged = s7.load_dataset(world.features_csv, "target_proxy", casino_index_csv=world.casino_csv)
    assert "merged 2 casino-jet-index column(s)" in merged.attrs["resolved"]["casino_merge_note"]
    sets, notes = s7.select_feature_sets(merged, pd.read_csv(world.catalog_csv))
    assert sets["F4"] == sets["F3"] + list(s7.CASINO_JET_INDEX_FEATURES)
    assert "LOOK-AHEAD CAVEAT" in notes["F4"] and "cji_excess_natl_z" in notes["F4"]
    # the look-ahead text is carried as a meta column, never a feature, and the public stamps stay out of the dataset file
    assert merged[s7.CASINO_LOOKAHEAD_COL].isin(["lookahead_full", "lookahead_partial", "after_training_clean"]).all()
    assert s7.CASINO_LOOKAHEAD_COL not in merged.attrs["all_feature_cols"]
    written = pd.read_csv(merged.attrs["dataset_csv"])
    assert "cji_excess_natl_z" in written.columns and not any(c.endswith("__public") for c in written.columns)
    # same recipe as the feature builder: the merged z equals the expanding z of the file's own series
    ci = pd.read_csv(world.casino_csv).set_index("month")
    mdi = world.md.set_index("month")
    expected = expanding_z(ci["casino_jet_index_excess_natl"], exclude=mdi["covid_flag"].reindex(ci.index).fillna(0), past_only=True)
    got = merged.set_index("row_id")["cji_excess_natl_z"]
    np.testing.assert_allclose(got.to_numpy(float), expected.loc[got.index].to_numpy(float), equal_nan=True, atol=1e-12)
    # the merged public stamps are not after any decision (the check the harness runs on every feature)
    assert merged.attrs["leak_report"] == {}


def test_a_missing_casino_file_degrades_to_f4_equals_f3_with_a_note(world, tmp_path, monkeypatch):
    monkeypatch.setattr(s7, "TMP_DIR", tmp_path / "ml")
    f = s7.load_dataset(world.features_csv, "target_proxy", casino_index_csv=tmp_path / "nope.csv")
    assert "not found" in f.attrs["resolved"]["casino_merge_note"]
    sets, _ = s7.select_feature_sets(f, pd.read_csv(world.catalog_csv))
    assert sets["F4"] == sets["F3"]


def test_the_merge_never_reads_index_months_after_the_development_end(world, tmp_path, monkeypatch):
    """D20: no signal is computed for 2025+. The casino-index rows after 2024-12 are cut before any z-score is built."""
    monkeypatch.setattr(s7, "TMP_DIR", tmp_path / "ml")
    p = tmp_path / "ci_to_2025.csv"
    make_casino_index(make_md(end="2025-06")).to_csv(p, index=False)
    seen = {}
    real = feat.casino_index_columns

    def spy(ci, covid, months, extra_exclude=None):
        seen["last_month"] = ci.index.max()
        return real(ci, covid, months, extra_exclude)

    monkeypatch.setattr(feat, "casino_index_columns", spy)
    s7.load_dataset(world.features_csv, "target_proxy", casino_index_csv=p)
    assert seen["last_month"] <= "2024-12"
