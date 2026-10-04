"""
Look-ahead audit, lens "casino_plane_samples" (results/lookahead_audit/casino_plane_samples.md).

Scope: src/step0j_adsb_visits.py, src/step0k_dwell_model.py, src/step0l_casino_plane_model.py,
src/step0m_reference_data.py, src/step0n_opensky_visits.py, src/step0n2_opensky_extra_fetch.py and their
outputs (data/adsb, data/dwell, data/casino_plane, data/ref, data/opensky).

Plain tests confirm a no-look-ahead property that holds today. Tests marked
xfail(strict=True, reason="LA-casino_plane_samples-<n>: ...") DEMONSTRATE a finding: they assert the
correct (point-in-time) behaviour, fail on the current code/data, and keep the shared suite green. When a
finding is fixed the xfail turns into an XPASS, which strict mode reports as a failure -- remove the marker then.

Read-only: nothing here writes to the project. Memory: each test reads at most a few columns of one file
(largest: the 94 MB OpenSky aircraft database, read in 200k-row chunks). About 90 s in all.

Run:  python -m pytest tests/test_lookahead_casino_plane_samples.py -q
"""
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DEV_END = pd.Timestamp("2024-12-31")

ADSB_VISITS = DATA / "adsb" / "visits.csv"
OPENSKY_VISITS = DATA / "opensky" / "visits.csv"
VISIT_LABELS = DATA / "casino_plane" / "visit_labels.csv"
INDEX_CSV = DATA / "casino_plane" / "casino_jet_index_monthly.csv"
MARGINAL_CSV = DATA / "casino_plane" / "type_propensity_marginal.csv"
DWELL_PARAMS = DATA / "dwell" / "dwell_params.csv"
DWELL_FEATURES = DATA / "dwell" / "dwell_features_monthly.csv"
FAA_REGISTRY = DATA / "ref" / "faa_registry.csv"
FAA_ZIP = DATA / "raw" / "web" / "faa_releasable_aircraft.zip"
OPENSKY_DB = DATA / "raw" / "opensky" / "aircraftDatabase.csv"
EXTRA_WINDOWS = DATA / "raw" / "opensky" / "_extra_windows.json"


def _need(*paths):
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        pytest.skip(f"input not built: {missing}")


def _training_visits():
    _need(VISIT_LABELS)
    v = pd.read_csv(VISIT_LABELS, dtype={"icao24": str})
    v["arr"] = pd.to_datetime(v["arr_time_utc"], utc=True).dt.tz_localize(None)
    return v


# ============================================================================ correctness (plain tests)
def test_sample_windows_all_end_on_or_before_dev_end():
    """(5) No 2025+ sample week: every visit of both raw sample files, and every pre-registered window in
    the fetch scripts, ends on or before 2024-12-31 (D20)."""
    _need(ADSB_VISITS, OPENSKY_VISITS)
    for path in (ADSB_VISITS, OPENSKY_VISITS):
        t = pd.read_csv(path, usecols=["arr_time_utc", "dep_time_utc"])
        last = pd.concat([pd.to_datetime(t["arr_time_utc"], utc=True), pd.to_datetime(t["dep_time_utc"], utc=True)]).max()
        assert last.tz_localize(None) < DEV_END + pd.Timedelta(days=1), f"{path.name}: last timestamp {last}"
    from src.step0j_adsb_visits import WINDOWS
    for wid, (s, e, _) in WINDOWS.items():
        assert pd.Timestamp(e) <= DEV_END, f"ADS-B window {wid} ends {e}"
    if EXTRA_WINDOWS.exists():
        for w in json.loads(EXTRA_WINDOWS.read_text())["windows"]:
            assert pd.Timestamp(w["end"]) <= DEV_END, f"OpenSky extra window {w['window_id']} ends {w['end']}"


def test_training_labels_contain_no_2025_arrivals():
    """(5) The rows the label model and classifiers were fitted on (visit_labels.csv) are all 2019-2024."""
    v = _training_visits()
    assert v["arr"].max() <= DEV_END + pd.Timedelta(days=1)
    assert set(v["arr"].dt.year) <= {2019, 2023, 2024}


def test_dwell_fit_window_ends_before_the_feature_year():
    """(4) The dwell model for feature year Y is fitted on data through min(Y-1 Dec 31, DEV_END) only."""
    _need(DWELL_PARAMS)
    p = pd.read_csv(DWELL_PARAMS, usecols=["year", "fit_window_end"])
    end = pd.to_datetime(p["fit_window_end"])
    expected = pd.to_datetime((p["year"] - 1).astype(str) + "-12-31").where(p["year"] <= 2025, DEV_END)
    assert (end == expected).all(), p[end != expected]
    assert (end <= DEV_END).all()
    assert (end < pd.to_datetime(p["year"].astype(str) + "-01-01")).all()


def test_dwell_features_use_the_prior_year_fit_only():
    """(4) Every monthly dwell feature row says fit_year == its own calendar year (whose fit ends Y-1)."""
    _need(DWELL_FEATURES)
    f = pd.read_csv(DWELL_FEATURES, usecols=["month", "fit_year"])
    assert (f["month"].str[:4].astype(int) == f["fit_year"]).all()
    assert f["month"].min() >= "2016-01"


def test_index_lookahead_flag_present_and_no_dev_month_called_clean():
    """(3) The learned-weights look-ahead is flagged on every row; no development month is labelled clean;
    every month before the first sample week (2019-01-07) is 'lookahead_full'."""
    _need(INDEX_CSV)
    ci = pd.read_csv(INDEX_CSV, dtype={"month": str})
    assert ci["lookahead_flag"].notna().all() and (ci["lookahead_flag"] != "").all()
    assert set(ci["lookahead_flag"]) <= {"lookahead_full", "lookahead_partial", "in_sample_month", "after_training_clean"}
    assert not ((ci["period"] == "dev") & (ci["lookahead_flag"] == "after_training_clean")).any()
    assert (ci.loc[ci["month"] < "2019-01", "lookahead_flag"] == "lookahead_full").all()
    assert (ci.loc[ci["month"] <= "2024-11", "lookahead_flag"] != "after_training_clean").all()
    assert (ci["apriori_note"] == "apriori_columns_never_use_the_samples").all()


def test_apriori_marginal_is_reproduced_from_the_constants_alone():
    """(3) The 'unlearned' comparator really is unlearned: p_marginal_apriori_fixedmix in
    type_propensity_marginal.csv equals the APRIORI_* constants combined with the fixed 45/45/10 mix, with
    no input from the sample weeks."""
    _need(MARGINAL_CSV)
    from src import step0l_casino_plane_model as L
    m = pd.read_csv(MARGINAL_CSV)
    rows = []
    for b, sh in L.APRIORI_BIN_SHARES.items():
        g = m[["airport", "type_class", "arr_dow", "flight_type"]].copy()
        g["dwell_bin"] = b
        rows.append(sh * L.apriori_prob(g))
    expect = np.sum(rows, axis=0)
    assert np.allclose(m["p_marginal_apriori_fixedmix"].to_numpy(float), expect, atol=1e-12)


def test_step7_marks_the_learned_casino_feature_and_keeps_the_flag_out_of_the_model():
    """(3) The model's F4 knows which casino-index column uses learned weights, maps it to the learned
    source column, and carries the flag only as a meta_ (never-a-feature) text column."""
    from src import step7_features as F
    assert F.CASINO_INDEX_LEARNED == ("cji_excess_natl_z",)
    assert F.CASINO_INDEX_FEATURES["cji_excess_natl_z"] == "casino_jet_index_excess_natl"
    assert "apriori" in F.CASINO_INDEX_FEATURES["cji_apriori_excess_natl_z"]
    assert F.CASINO_INDEX_LOOKAHEAD_COL.startswith("meta_")


def test_casino_operator_label_is_not_driven_by_later_registrations():
    """(2) Casino-operator LF: of the 226 positive training visits only 7 visits by 2 aircraft carry a current
    registration certificate dated after the visit (aa759b, ownOp 'NETJETS ... CAESARS ENTERTAINMENT' from the
    contemporaneous ADS-B database; a3b0db 'LAS VEGAS SANDS CORP', certificate re-issued 2025-09-30, same name
    in the OpenSky metadata). MASTER.txt cannot tell a renewal from a purchase, so this is a bound, not a
    proof. Guard: no more than 2 such aircraft."""
    v = _training_visits()
    _need(FAA_ZIP)
    with zipfile.ZipFile(FAA_ZIP) as z, z.open("MASTER.txt") as f:
        m = pd.read_csv(f, dtype=str, encoding="utf-8-sig",
                        usecols=lambda c: c.strip() in {"CERT ISSUE DATE", "MODE S CODE HEX"})
    m.columns = [c.strip() for c in m.columns]
    m["icao24"] = m["MODE S CODE HEX"].str.strip().str.lower()
    m["cert"] = pd.to_datetime(m["CERT ISSUE DATE"].str.strip(), format="%Y%m%d", errors="coerce")
    pos = v[v["lf_casino_operator_aircraft"] == 1].merge(m[["icao24", "cert"]].drop_duplicates("icao24"), on="icao24", how="left")
    assert len(pos) > 0
    assert pos.loc[pos["cert"] > pos["arr"], "icao24"].nunique() <= 2


# ============================================================================ findings (xfail strict)
@pytest.mark.xfail(strict=True, reason="LA-casino_plane_samples-1: 2026-10-01 FAA registry snapshot joined to "
                                       "2019-2024 visits by Mode-S hex; reassigned N-numbers attach a LATER airframe's owner")
def test_registry_rows_describe_the_airframe_that_flew_the_visit():
    """Point-in-time requirement: the FAA registrant fields attached to a training visit must describe an
    aircraft that existed at the visit. Today 121 training visits (71 hexes; 81 of them in the 2019 OpenSky
    weeks) carry the registrant of an airframe built AFTER the visit year (N-number/Mode-S reassigned)."""
    v = _training_visits()
    _need(FAA_REGISTRY)
    r = pd.read_csv(FAA_REGISTRY, usecols=["mode_s_code_hex", "year_mfr"], dtype=str)
    r["icao24"] = r["mode_s_code_hex"].str.lower()
    x = v.merge(r.drop_duplicates("icao24"), on="icao24", how="left")
    later = pd.to_numeric(x["year_mfr"], errors="coerce") > x["arr"].dt.year
    assert int(later.sum()) == 0, f"{int(later.sum())} training visits use a later airframe's registry row"


@pytest.mark.xfail(strict=True, reason="LA-casino_plane_samples-1: deregistered-since aircraft lose all registry "
                                       "facts (survivorship); DEREG.txt is in the cached zip but unused")
def test_registry_facts_exist_for_us_aircraft_registered_at_visit_time():
    """Every US-hex training visit should carry registrant facts as of the visit (MASTER now, or a DEREG row
    whose [cert, cancel) interval covers the visit). Today 964 US-hex training visits (540 aircraft) have
    none, because data/ref/faa_registry.csv is built from MASTER.txt (current registrations) only."""
    v = _training_visits()
    _need(FAA_REGISTRY)
    hexv = v["icao24"].str.lower()
    iv = hexv.apply(lambda h: int(h, 16) if isinstance(h, str) and all(c in "0123456789abcdef" for c in h) else -1)
    us = (iv >= 0xA00001) & (iv <= 0xADF7C7)
    r = pd.read_csv(FAA_REGISTRY, usecols=["mode_s_code_hex"], dtype=str)
    in_master = hexv.isin(set(r["mode_s_code_hex"].str.lower()))
    assert int((us & ~in_master & v["faa_registrant_name"].isna()).sum()) == 0


@pytest.mark.xfail(strict=True, reason="LA-casino_plane_samples-2: OpenSky aircraftDatabase.csv is a later snapshot "
                                       "(file has registrations to 2025-09-21); 2019 visits get type/owner of later airframes")
def test_opensky_metadata_describes_the_airframe_that_flew_the_visit():
    """The OpenSky visits take type_code (a classifier feature), registration and owner/operator (ownOp, an
    input of the operator labeling functions) from data/raw/opensky/aircraftDatabase.csv, one snapshot
    downloaded 2026-10-03 whose newest registration is 2025-09-21. Point-in-time requirement: the metadata row
    must describe an airframe that existed at the visit. Today 23 OpenSky training visits (all 2019, 16
    aircraft) use the row of an airframe built after the visit year (Mode-S code re-assigned with the N-number)."""
    v = _training_visits()
    _need(OPENSKY_DB)
    os_ = v[v["source"] == "opensky"]
    hexes = set(os_["icao24"].str.lower())
    parts = []
    for ch in pd.read_csv(OPENSKY_DB, usecols=["icao24", "built"], dtype=str, chunksize=200_000):
        ch["icao24"] = ch["icao24"].str.lower()
        parts.append(ch[ch["icao24"].isin(hexes)])
    db = pd.concat(parts).drop_duplicates("icao24")
    x = os_.merge(db, on="icao24", how="left")
    built = pd.to_datetime(x["built"], errors="coerce")
    later = built.dt.year > x["arr"].dt.year
    assert int(later.sum()) == 0, f"{int(later.sum())} OpenSky training visits use a later airframe's metadata"


@pytest.mark.xfail(strict=True, reason="LA-casino_plane_samples-3: holdout months are labelled 'after_training_clean' "
                                       "but the labels used a 2026-10-01 registry snapshot")
def test_after_training_clean_months_predate_none_of_the_label_inputs():
    """A month may be called clean only if every input of the learned weights was public before it. The FAA
    registry snapshot used for the labels is dated 2026-10-01 (MASTER.txt inside the cached zip)."""
    _need(INDEX_CSV, FAA_ZIP)
    with zipfile.ZipFile(FAA_ZIP) as z:
        snap = pd.Timestamp(*z.getinfo("MASTER.txt").date_time[:3])
    ci = pd.read_csv(INDEX_CSV, dtype={"month": str})
    clean = ci.loc[ci["lookahead_flag"] == "after_training_clean", "month"]
    bad = [m for m in clean if pd.Period(m, "M").start_time < snap]
    assert not bad, f"{len(bad)} 'clean' months precede the {snap:%Y-%m-%d} registry snapshot (first {bad[:1]})"


@pytest.mark.xfail(strict=True, reason="LA-casino_plane_samples-4: step5 auto-includes the 6 learned-weight casino "
                                       "index columns with no look-ahead marker")
def test_sweep_does_not_take_learned_casino_columns_unmarked():
    """src/step5_correlation_sweep.build_casino_jet_index takes every numeric column of the index file. The
    six learned-weight columns enter the sweep as ordinary 'vegas_jets' signals whose cells will show
    lookahead_gated=True; the file's lookahead_flag text is dropped. Correct: a priori columns only, or a
    category / basis that carries the look-ahead flag."""
    _need(INDEX_CSV)
    from src import step5_correlation_sweep as S5
    md = pd.DataFrame({"opsnet_public": pd.Series(dtype="datetime64[ns]")})
    x, pub, cat, basis = S5.build_casino_jet_index(md)
    learned = [c for c in x.columns if "apriori" not in c]
    unmarked = [c for c in learned if "lookahead" not in (str(cat.get(c, "")) + str(basis.get(c, ""))).lower()]
    assert not unmarked, f"learned columns swept without a look-ahead marker: {unmarked}"


@pytest.mark.xfail(strict=True, reason="LA-casino_plane_samples-5: no model feature set uses the a-priori casino "
                                       "index without the learned one (F4 mixes both; D43 F5 = F4 + regime)")
def test_a_clean_casino_feature_set_exists():
    """Point-in-time comparator for the model: some pre-registered feature set should contain the a-priori
    casino feature WITHOUT the learned (look-ahead) one. Today F4 = F3 + both, and the planned A2 model F5
    is defined on top of F4, so every casino-index trial carries the learned weights."""
    from src import step7_train as T
    cols = ["excess_natl", "longrange_excess_natl", "lr_share_chg",
            "strip_total_win_yoy_t1", "bacc_handle_yoy_t1", "slot_handle_yoy_t1", "hold_luck_t1",
            "cji_excess_natl_z", "cji_apriori_excess_natl_z"]
    sets, _ = T.select_feature_sets(pd.DataFrame(columns=cols), None)
    clean = [k for k, s in sets.items() if "cji_apriori_excess_natl_z" in s and "cji_excess_natl_z" not in s]
    assert clean, f"feature sets: { {k: [c for c in s if c.startswith('cji')] for k, s in sets.items()} }"


# FIXED by job fix_data: LA-casino_plane_samples-6 (TRAINING_WINDOWS allowlist)
def test_classifier_ignores_unregistered_opensky_windows(monkeypatch):
    """step0l reads every window_id it finds in data/opensky/visits.csv. A D42 round-2 window (e.g. P7, Apr
    2020) added to that file would enter the label model and classifiers on the next run, change the learned
    weights and move the look-ahead flags (months back to 2018-05 would become 'in-sample'). Correct: a fixed
    allowlist of the 11 pre-registered training windows."""
    from src import step0l_casino_plane_model as L
    fake = pd.DataFrame({
        "match_status": ["matched"], "window_id": ["P7_apr2020_closure"], "airport": ["LAS"], "icao24": ["a00001"],
        "registration": ["N1"], "type_code": ["GLF5"], "ownOp": [None], "flight_callsign": ["N1"],
        "arr_time_utc": ["2020-04-16T18:00:00Z"], "dep_time_utc": ["2020-04-18T18:00:00Z"],
        "origin_airport": ["KTEB"], "origin_distance_km": [3500.0], "suspect_flag": [""], "coverage_flag": [""],
    })
    monkeypatch.setattr(L, "load_opensky_visits", lambda *a, **k: fake.copy())
    out = L._opensky_frame()
    assert "P7_apr2020_closure" not in set(out["window_id"])
