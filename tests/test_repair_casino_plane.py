"""
tests/test_repair_casino_plane.py -- regression tests for the repaired casino-plane modules: the ADS-B visit builder
(step0j), the dwell model (step0k) and the casino-plane classifier with its monthly index (step0l).

Every test fails on the code before the repair, except the lines that pin something the repair must NOT change (marked
"unchanged"). Findings: CP-01 (January step in the multi-night yearly change), CP-02 (label model: several solutions, no
gate), CP-03 (p-values assume independent months), CP-06 (origin without an age limit), STALE-06 (dwell model never
recomputed a row), STALE-10 (refused request stored as "no release", limited run stored as complete).
All inputs are made up here: no private data, no network (the web session is a fake).

Run:  python -m pytest tests/test_repair_casino_plane.py -q
"""
from __future__ import annotations

import functools
import gzip
import io
import json
import tarfile
from datetime import date

import numpy as np
import pandas as pd
import pytest

import src.step0j_adsb_visits as adsb
import src.step0k_dwell_model as dwell
import src.step0l_casino_plane_model as m


# =================================================================================================
# 1. CP-01: the yearly change of the multi-night index
# =================================================================================================
def daily_arrivals(per_day, start="2016-01-01", end="2018-12-31"):
    """FAA daily counts in the form build_index wants: per_day(year, class) arrivals at LAS on every day."""
    days = pd.date_range(start, end, freq="D")
    t = pd.concat([pd.DataFrame({"date": days, "airport": "LAS", "flight_type": "Domestic", "type_class": c,
                                 "arrivals": [per_day(y, c) for y in days.year]}) for c in ("large_bizjet", "light_jet")])
    return t.assign(arr_dow=t["date"].dt.day_name(), month=t["date"].dt.to_period("M")).reset_index(drop=True)


P = {"large_bizjet": 0.6, "light_jet": 0.1}                                                      # propensity of the 1-4 night bin
SHARE = {2016: {"large_bizjet": 0.40, "light_jet": 0.30}, 2017: {"large_bizjet": 0.48, "light_jet": 0.33},   # refit every year,
         2018: {"large_bizjet": 0.51, "light_jet": 0.45}}                                                    # early fits too low


def index_inputs(per_day):
    tf = daily_arrivals(per_day)
    marg = pd.DataFrame([{"airport": "LAS", "type_class": c, "arr_dow": d, "flight_type": "Domestic", "p_marginal_learned": p / 2,
                          "p_1_4_nights_learned": p, "p_marginal_apriori_fixedmix": p / 3, "p_1_4_nights_apriori": p / 4}
                         for c, p in P.items() for d in m.DOWS])
    months = pd.period_range("2016-01", "2018-12", freq="M")
    share14 = pd.DataFrame([{"month": x, "airport": "LAS", "type_class": c, "est_share_1to4_nights": SHARE[x.year][c]} for x in months for c in P])
    md = pd.DataFrame({"natl_control_yoy": 1.5}, index=months)
    return tf, marg, share14, md


def test_cp01_no_growth_when_only_the_yearly_fit_moves():
    """The same traffic every day and unchanged stay lengths: every yearly change must be 0. Only the yearly refit of the
    dwell model moves (0.40 -> 0.48 -> 0.51 for the big jets); the old code reported it as +19% and +9% growth, month after month."""
    idx = m.build_index(*index_inputs(lambda year, cls: 10))
    same_length = [x for x in idx.index if x.month != 2 and x.year > 2016]                       # February 2016 had 29 days
    for fam, (_, uses_dwell) in m.INDEX_FAMILIES.items():
        assert np.allclose(idx.loc[same_length, f"{fam}_yoy"], 0.0, atol=1e-9), fam
        assert np.allclose(idx.loc[same_length, f"{fam}_excess_natl"], -1.5, atol=1e-9), fam
        assert idx.loc["2016", f"{fam}_yoy"].isna().all()                                        # no year before the first one
        # unchanged: the LEVEL uses each month's own fit, so it still steps in January
        step = idx.loc["2017-01", fam] / idx.loc["2016-12", fam]
        assert (step > 1.15) if uses_dwell else step == pytest.approx(1.0)


def test_cp01_yearly_change_by_hand_with_growth_and_two_classes():
    """Real growth stays visible: big jets +20% a year, light jets -10%. By hand: both months with the shares of the LATER year."""
    per_day = {"large_bizjet": {2016: 10, 2017: 12, 2018: 14.4}, "light_jet": {2016: 20, 2017: 18, 2018: 16.2}}
    idx = m.build_index(*index_inputs(lambda year, cls: per_day[cls][year]))
    for month in ("2017-03", "2017-12", "2018-01"):
        year, days = int(month[:4]), pd.Period(month, "M").days_in_month
        level = lambda arrivals_of, shares_of: days * sum(per_day[c][arrivals_of] * P[c] * SHARE[shares_of][c] for c in P)
        by_hand = (level(year, year) / level(year - 1, year) - 1) * 100
        assert idx.loc[month, "casino_jet_index_multinight_yoy"] == pytest.approx(by_hand, rel=1e-9)
        assert idx.loc[month, "casino_jet_index_apriori_multinight_yoy"] == pytest.approx(by_hand, rel=1e-9)
        assert idx.loc[month, "casino_jet_index_multinight"] == pytest.approx(level(year, year), rel=1e-9)      # unchanged

    # a class without a share in the later month is left out of BOTH months (the old code left it in the earlier one)
    tf, marg, share14, md = index_inputs(lambda year, cls: per_day[cls][year])
    gap = (share14["month"] == pd.Period("2018-05", "M")) & (share14["type_class"] == "light_jet")
    idx = m.build_index(tf, marg, share14[~gap], md)
    assert idx.loc["2018-05", "casino_jet_index_multinight_yoy"] == pytest.approx(20.0, rel=1e-9)


def test_cp01_the_texts_say_that_it_is_not_the_ratio_of_the_levels():
    doc = " ".join(m.__doc__.split())
    assert "but not its year-over-year change" not in doc
    assert "it is not level(t) / level(t-12)" in doc
    assert "not the ratio of the two levels" in m.DATA_DICTIONARY["casino_jet_index_monthly.csv"][1]["<index>_yoy"]


# =================================================================================================
# 2. CP-02: the label model has more than one solution, and a failed self-check must stop the run in time
# =================================================================================================
WEEKS = {"P2_ces2019": "2019-01-09", "W1": "2023-11-15", "W2": "2024-02-07", "W4": "2024-07-10", "P5_jul2024_baseline": "2024-07-10",
         "P4_apr2019_baseline": "2019-04-10", "P3_sep2019_baseline": "2019-09-11", "P1_nov2019_baseline": "2019-11-06",
         "W6": "2023-06-14", "W3": "2024-04-10", "W5": "2024-11-13"}                              # all start on a Wednesday
CODE = {"longrange_bizjet": "GLF6", "large_bizjet": "CL60", "midsize_bizjet": "C56X", "light_jet": "C25A", "turboprop": "B350"}
OLD_FILES = ("casino_jet_index_monthly.csv", "casino_jet_index_detail_monthly.csv", "type_propensity.csv",
             "type_propensity_apriori.csv", "type_propensity_marginal.csv")


def made_up_visits(kind, n_weeks, n):
    """`n` visits a week. The TRIP fact shows in stay, weekday and cabin, the OWNER fact in registrant, origin and operator.
    "healthy": both are the same fact. "two_meanings": they are independent, so the label model can follow only one of them, and
    the first week (perfect trip hints, useless owner hints) decides which. "reversed_stays": the casino trips are the short ones."""
    r = np.random.default_rng(0)
    out = []
    for week in list(WEEKS)[:n_weeks]:
        trip = r.random(n) < 0.45
        owner = r.random(n) < 0.45 if kind == "two_meanings" else trip
        hit_trip, hit_owner = (0.97, 0.5) if kind == "two_meanings" and week == "P2_ces2019" else (0.85, 0.90)
        shows = lambda fact, hit: np.where(r.random(n) < hit, fact, ~fact)
        stay, weekend, large = (shows(trip, hit_trip) for _ in range(3))
        trust, far, no_tour = (shows(owner, hit_owner) for _ in range(3))
        if kind == "reversed_stays":
            stay = ~stay
        day = np.where(weekend, r.integers(1, 4, n), r.integers(4, 6, n))                          # Thu-Sat or Sun-Mon
        arr = pd.Timestamp(WEEKS[week], tz="UTC") + pd.to_timedelta(24 * day + r.uniform(17, 23, n), unit="h")
        out.append(pd.DataFrame({
            "window_id": week, "airport": r.choice(m.AIRPORTS, n, p=[0.6, 0.3, 0.1]), "registration": "N1", "flight_callsign": "",
            "type_code": [CODE[c] for c in np.where(large, r.choice(m.PRIVATE_CLASSES[:2], n), r.choice(m.PRIVATE_CLASSES[2:], n))],
            "ownOp": np.where(no_tour, "", "AIR TOUR ") + np.where(trust, "OWNER TRUST", "ACME INC"), "state": np.where(trust, "NY", "NV"),
            "arr_time_utc": arr, "dep_time_utc": arr + pd.to_timedelta(np.where(stay, r.uniform(20, 40, n), 0.5), unit="h"),
            "origin_airport": np.where(far, "TEB", "unknown")}))
    v = pd.concat(out, ignore_index=True)
    return v.assign(icao24=[f"a{i:05x}" for i in range(len(v))])


def made_up_world(path, mp, kind="healthy", n_weeks=5, n=100):
    """Write every input file of step0l into `path`, point the module there and put old result files in place."""
    for d in ("casino_plane", "dwell", "ref", "tables", "plots"):
        (path / d).mkdir(parents=True)
    v = made_up_visits(kind, n_weeks, n)
    adsb = v["window_id"].isin(["W1", "W2", "W3", "W4", "W5", "W6"])
    v[adsb].assign(censored_left=False, censored_right=False, is_touch_and_go=False,
                   has_ground_evidence=True).to_csv(path / "adsb.csv", index=False)
    sky = v[~adsb].assign(match_status="matched", suspect_flag="", coverage_flag="",
                          origin_distance_km=np.where(v.loc[~adsb, "origin_airport"] == "TEB", 3600.0, np.nan))
    v.assign(mode_s_code_hex=v["icao24"], type_registrant="Corporation",
             registrant_name=v["ownOp"]).to_csv(path / "ref/faa_registry.csv", index=False)
    pattern = {"individual/trust": "TRUST", "air_tour": "AIR TOUR"}
    pd.DataFrame([{"category": c, "match_field": "ownOp", "pattern": pattern.get(c, "NOBODY")} for c in (
        "individual/trust", "air_tour", "fractional_charter", "casino_operator", "cargo_feeder", "airline", "medical", "flight_school",
        "government_military")]).to_csv(path / "ref/operator_categories.csv", index=False)
    pd.DataFrame({"ac_code": CODE.values(), "type_class": CODE.keys()}).to_csv(path / "ref/type_class_map.csv", index=False)
    (path / "events.csv").write_text("start_date,end_date,expected_whale_draw\n2024-06-01,2024-06-02,high\n")       # in no sample week

    r = np.random.default_rng(1)
    table = lambda name, values: pd.MultiIndex.from_product([values, m.AIRPORTS, m.PRIVATE_CLASSES],
                                                            names=[name, "airport", "type_class"]).to_frame(index=False)
    months = pd.period_range("2016-01", "2019-12", freq="M")
    faa = table("date", pd.date_range("2016-01-01", "2019-12-31"))
    faa.assign(flight_type="Domestic", arrivals=r.poisson(6, len(faa)) + 1).to_parquet(path / "tfmsc.parquet")
    table("month", months.astype(str)).assign(est_share_1to4_nights=0.4).to_csv(path / "dwell/features.csv", index=False)
    table("year", [2019, 2023, 2024]).assign(insufficient_data=False, **{f"p_{k}": 0.05 for k in range(15)},
                                             **{f"se_p_{k}": 0.01 for k in range(15)}).to_csv(path / "dwell/params.csv", index=False)
    noise = ("natl_control_yoy", "bacc_handle_yoy", "slot_handle_yoy", "strip_total_win_yoy", "excess_natl", "bizjet_excess_natl",
             "longrange_excess_natl", "bizjet_yoy")
    public = ("opsnet_public", "tfmsc_live_public", "tfmsc_conservative_public", "ngcb_public")
    pd.DataFrame({"month": months.astype(str), "covid_flag": 0, "covid_base_flag": 0, **{c: r.normal(0, 5, len(months)) for c in noise},
                  **{c: (months + 1).end_time.strftime("%Y-%m-%d") for c in public}}).to_csv(path / "model_data.csv", index=False)

    for name, target in dict(CP_DIR="casino_plane", DWELL_DIR="dwell", REF_DIR="ref", ADSB_VISITS_CSV="adsb.csv", TFMSC_DAILY_PARQUET="tfmsc.parquet",
                             MODEL_DATA_CSV="model_data.csv", EVENTS_CSV="events.csv", DWELL_PARAMS_CSV="dwell/params.csv",
                             DWELL_FEATURES_CSV="dwell/features.csv", LOG_PATH="run.log", TABLES="tables", PLOTS="plots").items():
        mp.setattr(m, name, path / target)
    mp.setattr(m, "load_opensky_visits", lambda: sky.copy())
    mp.setattr(m, "complete_months", functools.partial(m.complete_months, path / "tfmsc.parquet"))      # its default is fixed at import
    mp.setattr(m, "legacy_adsb_crosscheck", lambda params: "")
    mp.setattr(m, "GBM_PARAMS", {**m.GBM_PARAMS, "max_iter": 2})                                         # only for speed
    for name in OLD_FILES:
        (path / "casino_plane" / name).write_text("file of the last good run")


def run_step0l(path):
    return m.main(["--no-plots"]), (path / "run.log").read_text(encoding="utf-8")


def assert_old_files_kept(path):
    for name in OLD_FILES:
        assert (path / "casino_plane" / name).read_text() == "file of the last good run", f"{name} was replaced by a run that failed"


@pytest.fixture(scope="module")
def healthy(tmp_path_factory):
    """One complete run on 11 healthy weeks; it also records which label models were fitted from a given start."""
    path, fits = tmp_path_factory.mktemp("healthy"), []
    with pytest.MonkeyPatch.context() as mp:
        made_up_world(path, mp, "healthy", n_weeks=11, n=30)
        fit = m.dawid_skene
        mp.setattr(m, "dawid_skene", lambda codes, *a, **kw: fits.append((len(codes), "init_q" in kw)) or fit(codes, *a, **kw))
        rc, log = run_step0l(path)
    return path, rc, log, fits


def test_cp02_control_a_healthy_run_passes_every_check_and_writes_the_index(healthy):
    path, rc, log, fits = healthy
    assert rc == 0 and "[FAIL]" not in log and "STOPPED" not in log and "WARNING" not in log
    assert "EM converged in " in log
    idx = pd.read_csv(path / "casino_plane" / "casino_jet_index_monthly.csv")
    assert len(idx) == 48 and idx["casino_jet_index"].notna().all()
    # the new self-check, and its number for every fold in the folds table
    assert "[PASS] every fold's label model means the same as the all-weeks one" in log
    folds = pd.read_csv(path / "tables" / "casino_plane_lowo_label_model_folds.csv")
    assert sorted(folds["held_out"]) == sorted(WEEKS)
    assert folds["mean_label_change_vs_all_weeks"].between(0, 0.05).all()
    # a fold may not start from the all-weeks solution: the held-out week would then choose its own meaning
    assert len({n for n, _ in fits}) > 1 and not any(given for n, given in fits if n < 330)


def test_cp02_stops_before_the_index_when_a_label_model_check_fails(tmp_path, monkeypatch):
    """Here the visits that look like casino trips in every other way are the short ones, so the self-check "1-4 night stays
    score higher" fails. The old code printed FAIL at the very end, after it had replaced the index file."""
    made_up_world(tmp_path, monkeypatch, "reversed_stays")
    rc, log = run_step0l(tmp_path)
    assert rc == 1 and "[FAIL] orientation" in log
    assert_old_files_kept(tmp_path)
    assert not (tmp_path / "casino_plane" / "visit_labels.csv").exists()
    assert "STOPPED: the label model failed a self-check" in log


@pytest.fixture(scope="module")
def two_meanings(tmp_path_factory):
    path = tmp_path_factory.mktemp("two_meanings")
    with pytest.MonkeyPatch.context() as mp:
        made_up_world(path, mp, "two_meanings")
        return path, *run_step0l(path)


def test_cp02_stops_when_one_week_decides_what_a_casino_trip_is(two_meanings):
    """The all-weeks label model passes its own checks, but without the first week EM ends in the other solution, so that week was
    scored against labels with another meaning. No old check looked at this."""
    path, rc, log = two_meanings
    assert rc == 1 and "[PASS] orientation" in log
    assert_old_files_kept(path)
    assert not (path / "tables" / "casino_plane_lowo_metrics.csv").exists()
    assert "[FAIL] every fold's label model means the same as the all-weeks one" in log
    assert "STOPPED: without P2_ces2019 the label model settles on another meaning" in log


def test_cp02_sensitivity_table_lists_other_starts(two_meanings):
    """Some random starts end in the other solution: the table shows it and the log warns. (A start that collapsed into one single
    class is listed too, but it is no rival meaning: the healthy world has such a start and no warning.)"""
    path, _, log = two_meanings
    s = pd.read_csv(path / "tables" / "casino_plane_label_model_sensitivity.csv")
    assert list(s["variant"][:5]) == ["default: monotone constraint, evidence unbounded", "evidence bounded to x3 per annotator",
                                      "evidence bounded to x5 per annotator", "evidence bounded to x10 per annotator", "monotone constraint OFF"]
    starts = s[s["variant"].str.startswith("random start")]
    assert len(starts) == m.N_RANDOM_STARTS and s["mean_label_change_vs_default"].iloc[0] == 0.0
    rival = (starts["mean_label_change_vs_default"] > 0.3) & starts["mean_posterior"].between(0.03, 0.97)
    assert 0 < rival.sum() < (starts["mean_label_change_vs_default"] > 0.3).sum() < len(starts)
    assert f"WARNING: {rival.sum()} of {len(starts)} random EM starts end in ANOTHER solution" in log


def test_cp02_does_not_say_converged_at_the_step_limit(tmp_path, monkeypatch):
    made_up_world(tmp_path, monkeypatch, "reversed_stays")
    monkeypatch.setattr(m, "dawid_skene", functools.partial(m.dawid_skene, n_iter=5))
    _, log = run_step0l(tmp_path)
    assert "converged in" not in log
    assert "EM did NOT converge, stopped at the limit of 5 iterations" in log


def test_cp02_fold_label_change_by_hand():
    train = pd.DataFrame({"window_id": ["W1", "W1", "W4", "P5_jul2024_baseline"]}, index=[7, 3, 9, 1])
    q_all, w = np.array([0.2, 0.9, 0.5, 0.4]), np.array([1.0, 3.0, 2.0, 6.0])
    pred = pd.DataFrame({"q_fold": [0.4, 0.8, 0.5, 0.1]}, index=train.index)
    extra = pd.DataFrame({"q_fold": [0.9, 0.3]}, index=[9, 1])                                      # W4 and P5 held out together
    change = m.fold_label_change(train, pred, extra, q_all, w)
    assert change == pytest.approx({"W1": (1 * 0.2 + 3 * 0.1) / 4, "W4": 0.0, "P5_jul2024_baseline": 0.3,
                                    "W4+P5_together": (2 * 0.4 + 6 * 0.1) / 8})


# =================================================================================================
# 3. CP-03: p-values and intervals that assume independent months must say so
# =================================================================================================
def test_cp03_tables_say_what_the_p_values_assume_and_how_many_there_are(healthy):
    path, *_ = healthy
    sc = pd.read_csv(path / "tables" / "casino_plane_sanity_correlations.csv")
    pb = pd.read_csv(path / "tables" / "casino_plane_sanity_paired_bootstrap.csv")
    assert (len(sc), len(pb)) == (144, 24)
    assert sc["p_values_assume_independent_months"].str.contains("too small.*144 correlations tested, not corrected").all()
    assert pb["ci_assumes_independent_6_month_blocks"].str.contains("too narrow.*24 pairs tested, not corrected").all()
    doc = " ".join(m.__doc__.split())
    assert "THE p-VALUES AND INTERVALS ARE TOO OPTIMISTIC" in doc and "144 correlations" in doc and "24 pairs" in doc


def test_cp03_figure_says_that_the_whiskers_are_too_narrow(healthy, tmp_path, monkeypatch):
    sc = pd.read_csv(healthy[0] / "tables" / "casino_plane_sanity_correlations.csv")
    said, header = [], m._header
    monkeypatch.setattr(m, "PLOTS", tmp_path)
    monkeypatch.setattr(m, "_header", lambda fig, title, subtitle=None, **kw: said.append(subtitle) or header(fig, title, subtitle, **kw))
    assert m.plot_sanity(sc).stat().st_size > 10_000
    assert "assume independent months, so they are too narrow" in said[0]
    assert "36 correlations shown, not corrected for that number" in said[0]


# =================================================================================================
# 4. CP-06: the origin of an ADS-B visit has no age limit (documented, on purpose not changed)
# =================================================================================================
def test_cp06_a_stop_from_days_ago_still_counts_as_the_origin_and_both_files_say_so(tmp_path, monkeypatch):
    """Teterboro on day 1, then nothing until the aircraft lands at LAS on day 5. An age limit would change the training labels,
    and the classifier is not refitted (D42), so the rule must stay and must be written down where the origin is described."""
    t0, day = pd.Timestamp("2024-07-10", tz="UTC").timestamp(), 86400.0
    fixes = [(0, "TEB", 0.5, None, True), (600, "TEB", 40.0, 9000.0, False), (4 * day, "LAS", 40.0, 9000.0, False),
             (4 * day + 900, "LAS", 0.5, None, True), (5 * day, "LAS", 0.5, None, True), (5 * day + 900, "LAS", 40.0, 9000.0, False)]
    track = pd.DataFrame([{"icao24": "c0ffee", "registration": "C-GABC", "type_code": "GLF6", "desc": "", "ownOp": None, "t_utc": t0 + t,
                           "lat": 0.0, "lon": 0.0, "alt_ft": alt, "on_ground": ground, "gs": None, "nearest_airport": code,
                           "nearest_dist_km": km, "flight_callsign": None} for t, code, km, alt, ground in fixes])
    rows = pd.DataFrame(adsb.derive_visits_for_window("W4", track))
    assert list(zip(rows["airport"], rows["origin_airport"])) == [("TEB", "unknown"), ("LAS", "TEB")]        # unchanged

    # what step0l makes of it: "came from far away", and a Canadian aircraft on a "Domestic" flight                 (unchanged)
    made_up_world(tmp_path, monkeypatch, n=1)
    rows.to_csv(tmp_path / "adsb.csv", index=False)
    vt = m.build_visit_table({"GLF6": "longrange_bizjet"})
    las = vt[vt["icao24"] == "c0ffee"].iloc[0]
    assert las["origin_km"] > m.FAR_ORIGIN_KM and las["flight_type"] == "Domestic"

    for text in (adsb.derive_visits_for_window.__doc__, m.__doc__):
        assert "KNOWN LIMIT" in text and "however long ago" in " ".join(text.lower().split()) and "D42" in text


# =================================================================================================
# 5. STALE-06: the dwell model must not keep the rows of an earlier run
# =================================================================================================
def faa_daily(end, counts_2016=1.0):
    """Daily arrivals of two LAS classes up to `end`; the departures are the arrivals of the same day and of two days before."""
    r, days = np.random.default_rng(5), pd.date_range("2015-01-01", "2017-12-31")
    out = []
    for cls, rate in (("large_bizjet", 8), ("light_jet", 14)):
        arr = r.poisson(rate, len(days))
        dep = arr // 2 + np.r_[0, 0, (arr - arr // 2)[:-2]]
        factor = np.where(days.year == 2016, counts_2016, 1.0)
        out.append(pd.DataFrame({"date": days, "airport": "LAS", "type_class": cls, "flight_type": "Domestic",
                                 "arrivals": (arr * factor).astype(int), "departures": (dep * factor).astype(int)}))
    t = pd.concat(out, ignore_index=True)
    return t[t["date"] <= end]


def run_step0k(folder, faa, mp):
    folder.mkdir(exist_ok=True)
    faa.to_parquet(folder / "tfmsc.parquet")
    for name, target in dict(DAILY_PARQUET="tfmsc.parquet", PARAMS_CSV="params.csv", FEATURES_CSV="features.csv", SIM_CSV="sim.csv",
                             LOG_PATH="run.log", ADSB_VISITS_CSV="no_adsb_file.csv").items():
        mp.setattr(dwell, name, folder / target)
    mp.setattr(dwell, "N_BOOT", 2)                                                                 # only for speed
    mp.setattr(dwell, "run_validation", lambda log: None)
    dwell.main()
    return (folder / "params.csv").read_text(), (folder / "features.csv").read_text()


def test_stale06_a_rerun_equals_a_run_in_an_empty_folder(tmp_path, monkeypatch):
    """First the file ends in the middle of August 2017, then the next download adds the rest of the year, then the FAA corrects
    2016. The old code kept half of August as the whole month, and every year and month it had once written."""
    first = run_step0k(tmp_path / "rerun", faa_daily("2017-08-14"), monkeypatch)
    for empty, faa in (("empty1", faa_daily("2017-12-31")), ("empty2", faa_daily("2017-12-31", counts_2016=0.7))):
        again = run_step0k(tmp_path / "rerun", faa, monkeypatch)
        fresh = run_step0k(tmp_path / empty, faa, monkeypatch)
        assert again == fresh
        assert again != first
    f = pd.read_csv(tmp_path / "rerun" / "features.csv")
    total = f[f["airport"] == "VEGAS_TOTAL"].set_index("month")["observed_arrivals"]
    assert total["2017-08"] > 0.8 * total["2017-07"]


# =================================================================================================
# 6. STALE-10: an ADS-B day is "missing" only after HTTP 404, and a cut test run stores nothing
# =================================================================================================
DAY = date(2024, 11, 18)


def day_archive(n):
    """The tar file of one ADSB.lol day with n aircraft that taxi at LAS."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for i in range(n):
            raw = gzip.compress(json.dumps({"icao": f"a{i:05x}", "r": f"N{i}", "t": "GLF5", "timestamp": 1_731_900_000,
                                            "trace": [[30.0 * k, 36.0833, -115.1518, "ground", 5.0, 0, 0, 0, None] for k in range(3)]}).encode())
            info = tarfile.TarInfo(f"./traces/{i % 16:02x}/trace_full_a{i:05x}.json")
            info.size = len(raw)
            tar.addfile(info, io.BytesIO(raw))
    return buf.getvalue()


class FakeAnswer:
    def __init__(self, status_code, body=b""):
        self.status_code, self.raw = status_code, io.BytesIO(body)

    def raise_for_status(self):
        assert self.status_code < 400

    def close(self):
        pass


class FakeWeb:
    """Stands in for the web session: `answers` = {end of the URL: HTTP status of a HEAD request}, every other file is a 404."""
    def __init__(self, answers, default=404):
        self.answers, self.default, self.body, self.asked = answers, default, day_archive(40), 0

    def head(self, url, **kw):
        self.asked += 1
        return FakeAnswer(next((code for end, code in self.answers.items() if url.endswith(end)), self.default))

    def get(self, url, **kw):
        return FakeAnswer(200, self.body)


class OneProcess:
    """Stands in for the process pool."""
    @staticmethod
    def imap_unordered(func, items, chunksize=1):
        return map(func, items)


@pytest.fixture
def adsb_folder(tmp_path, monkeypatch):
    for name in ("points", "_status"):
        (tmp_path / name).mkdir()
    monkeypatch.setattr(adsb, "POINTS_DIR", tmp_path / "points")
    monkeypatch.setattr(adsb, "STATUS_DIR", tmp_path / "_status")
    monkeypatch.setattr(adsb, "PROGRESS_LOG", tmp_path / "progress.jsonl")
    monkeypatch.setattr(adsb, "SESSION", FakeWeb({"prod-0.tar": 200}))
    return tmp_path


def stored(folder):
    """(number of aircraft on file or None, stored status or None) of DAY."""
    points, status = folder / "points" / f"{DAY}.parquet", folder / "_status" / f"{DAY}.json"
    return (pd.read_parquet(points)["icao24"].nunique() if points.exists() else None,
            json.loads(status.read_text())["status"] if status.exists() else None)


@pytest.mark.parametrize("answers, default", [({}, 403), ({}, 451), ({"prod-0.tar": 404, "prod-0.tar.aa": 200, "prod-0.tar.ab": 403}, 404)],
                         ids=["403", "451", "403 for the second part"])
def test_stale10_a_refused_request_stops_the_run_and_stores_nothing(adsb_folder, monkeypatch, answers, default):
    good = adsb.SESSION
    monkeypatch.setattr(adsb, "SESSION", FakeWeb(answers, default))
    with pytest.raises(RuntimeError, match="HTTP 4(03|51) .*refused"):
        adsb.process_day(DAY, OneProcess)
    assert stored(adsb_folder) == (None, None)
    monkeypatch.setattr(adsb, "SESSION", good)                                                     # later the server answers again
    adsb.process_day(DAY, OneProcess)
    assert stored(adsb_folder) == (40, "ok")


def test_stale10_only_404_means_missing(adsb_folder, monkeypatch):
    web = FakeWeb({})
    monkeypatch.setattr(adsb, "SESSION", web)
    for _ in range(2):                                                                             # unchanged: asked once, then skipped
        assert adsb.process_day(DAY, OneProcess)["status"] == "missing_release"
        assert web.asked == 4 and stored(adsb_folder) == (None, "missing_release")
    with pytest.raises(ValueError, match="2031"):                                                  # no archive is known for that year
        adsb.process_day(date(2031, 1, 1), OneProcess)
    assert not (adsb_folder / "_status" / "2031-01-01.json").exists()


def test_stale10_a_limited_run_stores_nothing(adsb_folder):
    said = adsb.process_day(DAY, OneProcess, limit_members=5)
    assert stored(adsb_folder) == (None, None) and said["status"] == "limited"
    adsb.process_day(DAY, OneProcess)                                                              # the next normal run does the day
    assert stored(adsb_folder) == (40, "ok")
    adsb.process_day(DAY, OneProcess, force=True, limit_members=5)                                 # and a test run cannot cut it again
    assert stored(adsb_folder) == (40, "ok")
    adsb.process_day(DAY, OneProcess, force=True, limit_members=1000)                              # a limit that was not reached
    assert stored(adsb_folder) == (40, "ok")
