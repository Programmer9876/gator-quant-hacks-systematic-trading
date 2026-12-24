"""
Independent VERIFIER tests (round 1) for job "casino_classifier": src/step0l_casino_plane_model.py
(Dawid-Skene label model -> calibrated logistic + shallow GBM -> type propensity -> monthly casino_jet_index).

Run:  python -m pytest tests/test_recovery_casino_classifier.py -q

What this file checks, in plain words:
  A. LABEL MODEL MATH on made-up (toy) data, against MY OWN Dawid-Skene EM written below from the paper
     (Dawid & Skene 1979, https://doi.org/10.2307/2346806), not copied from the builder:
     1. the E-step (Bayes' rule) on a hand-computed example,
     2. unconstrained EM: same posterior / prior / confusion tables as my EM (different starting point),
     3. when the true model already points every response the way it was written, the monotone constraint
        changes nothing, and the fit recovers the true parameters,
     4. when one 'casino' response really points the other way, the constraint switches it off (LR = 1),
     5. a visit weight of 2 is exactly the same as the visit appearing twice.
  B. LEAVE-ONE-WINDOW-OUT on toy data: nothing about the held-out rows (their labeling-function votes or their
     weights) can change the held-out predictions; every row is predicted once; one fold per window.
  C. CALIBRATION helpers: Platt recalibration recovers a known distortion; Brier / ECE by hand.
  D. REAL OUTPUTS (read-only, small files only -- never data/adsb/points):
     6. every sample window ends on or before 2024-12-31 (D20), straight from the raw visit files,
     7. suspect OpenSky rows are dropped, low-coverage rows count half, touch-and-go / low passes dropped:
        I recompute every training visit's weight (censoring weight x coverage x same-week share) myself,
     8. the fitted label model is a fixed point of MY OWN EM step on the real LF votes (and matches the
        published likelihood-ratio table),
     9. one real fold (W3) re-fitted with the builder's fold function reproduces the published score, and
        changing the held-out window's votes does not change its predictions (no leakage),
    10. the LOWO tables cover all 11 windows, every training row once, ECE recomputed from the reliability table,
    11. the monthly index for 2017-11 and 2023-07 recomputed BY HAND from the FAA TFMSC parquet (levels, yoy,
        excess vs natl_control_yoy; a-priori weights rebuilt from the documented constants),
    12. look-ahead caveat columns are present and every month's flag / period / public date is right,
    13. propensity tables: gated classes 0, bin-averaged marginal = shares x cell propensities.

Memory: toy tests use a few MB; real-data tests read only the visit CSVs (~25 MB), the small casino_plane outputs
and 5 columns of the 575k-row TFMSC parquet. `import src` installs the 4 GB memory guard (project rule).
"""
import src  # noqa: F401  (installs the memory guard for this test process - project rule)

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.step0l_casino_plane_model as m

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CP = DATA / "casino_plane"
TABLES = ROOT / "results" / "tables"

# Window start dates (UTC) of the 11 sample week-blocks, written down from data/adsb + data/opensky docs.
WINDOW_START = {
    "W1": "2024-01-07", "W2": "2024-02-07", "W3": "2024-04-17", "W4": "2024-07-10", "W5": "2024-11-18",
    "W6": "2023-10-11", "P1_nov2019_baseline": "2019-11-13", "P2_ces2019": "2019-01-07",
    "P3_sep2019_baseline": "2019-09-11", "P4_apr2019_baseline": "2019-04-24", "P5_jul2024_baseline": "2024-07-10",
}
PRIVATE = ["longrange_bizjet", "large_bizjet", "midsize_bizjet", "light_jet", "turboprop"]

needs_real = pytest.mark.skipif(not (CP / "visit_labels.csv").exists(), reason="builder outputs not present")


# =====================================================================================================
# My own Dawid-Skene EM (independent implementation, plain loops, used as the reference)
# =====================================================================================================
def my_m_step(codes, w, q, n_codes, dirs, alpha=1.0, constrain=True):
    """Weighted M-step: prior and one confusion table per annotator, Laplace smoothing alpha.
    Constraint (as documented by the builder): a response written to point to 'casino' (+1) may not be less likely
    under casino than under not-casino (and the reverse for -1); if it is, both get the POOLED estimate.
    The 'nothing fired' response 0 takes the remainder (kept >= 0.001)."""
    pi = float(np.sum(w * q) / np.sum(w))
    pi = min(max(pi, 1e-3), 1 - 1e-3)
    tables = []
    for g in range(codes.shape[1]):
        R = n_codes[g]
        n1 = np.array([np.sum((w * q)[codes[:, g] == r]) for r in range(R)])
        n0 = np.array([np.sum((w * (1 - q))[codes[:, g] == r]) for r in range(R)])
        t1 = (n1 + alpha) / (n1.sum() + alpha * R)
        t0 = (n0 + alpha) / (n0.sum() + alpha * R)
        for r in range(1, R):
            wrong_way = (dirs[g][r] > 0 and t1[r] < t0[r]) or (dirs[g][r] < 0 and t1[r] > t0[r])
            if constrain and wrong_way:
                pooled = (n1[r] + n0[r] + 2 * alpha) / (n1.sum() + n0.sum() + 2 * alpha * R)
                t1[r] = pooled
                t0[r] = pooled
        for t in (t1, t0):
            s = t[1:].sum()
            if s > 0.999:
                t[1:] = t[1:] * 0.999 / s
                s = 0.999
            t[0] = 1 - s
        tables.append((t0, t1))
    return pi, tables


def my_e_step(codes, pi, tables):
    """Bayes' rule, one visit at a time (slow but obviously right)."""
    q = np.empty(len(codes))
    for i in range(len(codes)):
        p1, p0 = pi, 1 - pi
        for g, (t0, t1) in enumerate(tables):
            p1 *= t1[codes[i, g]]
            p0 *= t0[codes[i, g]]
        q[i] = p1 / (p1 + p0)
    return q


def my_em(codes, w, n_codes, dirs, q0, constrain=True, iters=4000, tol=1e-11):
    q = q0.copy()
    for _ in range(iters):
        pi, tables = my_m_step(codes, w, q, n_codes, dirs, constrain=constrain)
        q_new = my_e_step(codes, pi, tables)
        done = np.max(np.abs(q_new - q)) < tol
        q = q_new
        if done:
            break
    return q, pi, tables


def toy_data(n=2500, seed=1, flip_group=None):
    """Draw visits from a KNOWN Dawid-Skene model with the builder's 7 annotator groups. Every response points the
    way the builder wrote it, unless flip_group is given (then that group's +1 responses are made anti-casino)."""
    rng = np.random.default_rng(seed)
    pi = 0.4
    n_codes = m.GROUP_NCODES
    dirs = m.GROUP_DIRS
    t1s, t0s = [], []
    for g, R in enumerate(n_codes):
        t1 = np.full(R, 1.0)
        t0 = np.full(R, 1.0)
        for r in range(1, R):
            strong = 0.9 + 0.5 * g / 7
            if dirs[g][r] > 0:
                t1[r], t0[r] = 1.0 * strong, 0.25
            else:
                t1[r], t0[r] = 0.2, 1.0 * strong
        if flip_group is not None and g == flip_group:
            t1, t0 = t0.copy(), t1.copy()
        t1[0] = 1.2
        t0[0] = 1.2
        t1s.append(t1 / t1.sum())
        t0s.append(t0 / t0.sum())
    y = rng.random(n) < pi
    codes = np.zeros((n, len(n_codes)), dtype=np.int64)
    for g, R in enumerate(n_codes):
        for i in range(n):
            p = t1s[g] if y[i] else t0s[g]
            codes[i, g] = rng.choice(R, p=p)
    return codes, y, pi, t1s, t0s


# =====================================================================================================
# A. label model math
# =====================================================================================================
def test_ds_e_step_hand_example():
    """Posterior for two visits computed by hand with Bayes' rule."""
    G = len(m.GROUPS)
    pi = 0.3
    theta = []
    for g in range(G):
        R = m.GROUP_NCODES[g]
        t0 = np.full(R, 1.0 / R)
        t1 = np.full(R, 1.0 / R)
        theta.append(np.vstack([t0, t1]))
    # make only the 'cabin' group (index 2) informative: P(large | casino) = 0.6, P(large | not) = 0.1
    theta[2] = np.array([[0.9, 0.1], [0.4, 0.6]])
    codes = np.zeros((2, G), dtype=np.int64)
    codes[0, 2] = 1          # visit 0: large cabin fired
    q = m._ds_posterior(pi, theta, codes)
    # by hand: odds = 0.3/0.7 * 0.6/0.1 = 2.5714 -> q = 0.72;  visit 1: odds = 0.3/0.7 * 0.4/0.9 -> q = 0.16
    assert q[0] == pytest.approx((0.3 * 0.6) / (0.3 * 0.6 + 0.7 * 0.1), abs=1e-12)
    assert q[1] == pytest.approx((0.3 * 0.4) / (0.3 * 0.4 + 0.7 * 0.9), abs=1e-12)


def test_ds_unconstrained_matches_my_em():
    codes, y, _, _, _ = toy_data(n=1500, seed=3)
    w = np.ones(len(codes))
    ds = m.dawid_skene(codes, w, constrain=False, tol=1e-11, n_iter=5000)
    # my EM starts from a DIFFERENT point (simple vote share) than the builder's start
    score = sum(np.asarray(m.GROUP_DIRS[g])[codes[:, g]] for g in range(codes.shape[1]))
    q0 = np.clip(0.5 + 0.15 * score, 0.05, 0.95)
    q, pi, tables = my_em(codes, w, m.GROUP_NCODES, m.GROUP_DIRS, q0, constrain=False)
    assert not ds["flipped"]
    assert np.max(np.abs(ds["q"] - q)) < 1e-6
    assert ds["pi"] == pytest.approx(pi, abs=1e-7)
    for g, (t0, t1) in enumerate(tables):
        assert np.allclose(ds["theta"][g][0], t0, atol=1e-7)
        assert np.allclose(ds["theta"][g][1], t1, atol=1e-7)


def test_ds_constraint_not_binding_and_recovers_truth():
    codes, y, pi_true, t1s, t0s = toy_data(n=6000, seed=5)
    w = np.ones(len(codes))
    a = m.dawid_skene(codes, w, constrain=True, tol=1e-10)
    b = m.dawid_skene(codes, w, constrain=False, tol=1e-10)
    assert np.max(np.abs(a["q"] - b["q"])) < 1e-6
    assert a["pi"] == pytest.approx(pi_true, abs=0.03)
    for g in range(len(t1s)):
        assert np.allclose(a["theta"][g][1], t1s[g], atol=0.04)
        assert np.allclose(a["theta"][g][0], t0s[g], atol=0.04)
    # the posterior separates the true classes
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(y, a["q"]) > 0.9


def test_ds_constraint_switches_off_a_wrong_way_rule():
    """Group 1 ('weekend', written as +1) is made anti-casino in the toy truth: with the constraint its LR must be 1,
    and the constrained fit must be a fixed point of MY constrained EM step."""
    codes, y, _, _, _ = toy_data(n=4000, seed=7, flip_group=1)
    w = np.ones(len(codes))
    ds = m.dawid_skene(codes, w, constrain=True, tol=1e-11, n_iter=5000)
    th = ds["theta"][1]
    assert th[1, 1] == pytest.approx(th[0, 1], abs=1e-12)          # LR exactly 1: rule ignored
    pi, tables = my_m_step(codes, w, ds["q"], m.GROUP_NCODES, m.GROUP_DIRS, constrain=True)
    q_again = my_e_step(codes, pi, tables)
    assert np.max(np.abs(q_again - ds["q"])) < 1e-6
    # every other response still points the way it was written
    for g in range(len(m.GROUPS)):
        for r in range(1, m.GROUP_NCODES[g]):
            d = m.GROUP_DIRS[g][r]
            t = ds["theta"][g]
            assert (d > 0 and t[1, r] >= t[0, r] - 1e-9) or (d < 0 and t[1, r] <= t[0, r] + 1e-9)


def test_ds_weight_two_equals_duplicate_rows():
    codes, _, _, _, _ = toy_data(n=600, seed=11)
    w = np.ones(len(codes))
    w[:200] = 2.0
    a = m.dawid_skene(codes, w, tol=1e-11, n_iter=5000)
    dup = np.vstack([codes, codes[:200]])
    b = m.dawid_skene(dup, np.ones(len(dup)), tol=1e-11, n_iter=5000)
    assert a["pi"] == pytest.approx(b["pi"], abs=1e-7)
    assert np.max(np.abs(a["q"] - b["q"][:600])) < 1e-6


# =====================================================================================================
# B. leave-one-window-out on toy data
# =====================================================================================================
def toy_train(seed=0, n_per=300, windows=("W1", "W4", "P5_jul2024_baseline", "P2_ces2019")):
    rng = np.random.default_rng(seed)
    rows = []
    for wid in windows:
        for _ in range(n_per):
            rows.append({"window_id": wid, "airport": rng.choice(m.AIRPORTS), "type_class": rng.choice(PRIVATE),
                         "arr_dow": rng.choice(m.DOWS), "dwell_bin": rng.choice(m.DWELL_BINS, p=[0.45, 0.45, 0.10]),
                         "flight_type": rng.choice(m.FLIGHT_TYPES, p=[0.9, 0.1])})
    train = pd.DataFrame(rows)
    codes = np.zeros((len(train), len(m.GROUPS)), dtype=np.int64)
    big = train["type_class"].isin(["longrange_bizjet", "large_bizjet"]).to_numpy()
    codes[:, 2] = big.astype(int)
    codes[:, 0] = train["dwell_bin"].map({"same_day": 2, "1_4_nights": 1, "5plus_nights": 3}).to_numpy()
    codes[:, 1] = train["arr_dow"].isin(["Thursday", "Friday", "Saturday"]).to_numpy().astype(int)
    codes[:, 3] = rng.choice(5, size=len(train), p=[0.4, 0.1, 0.3, 0.05, 0.15])
    codes[:, 4] = rng.random(len(train)) < 0.2
    codes[:, 5] = np.where(train["flight_type"] == "Foreign to US", 2, (rng.random(len(train)) < 0.3).astype(int))
    codes[:, 6] = rng.choice(3, size=len(train), p=[0.85, 0.1, 0.05])
    w = rng.uniform(0.5, 2.0, len(train))
    X1, X2 = m.design_logit(train), m.design_gbm(train)
    return train, codes, w, X1, X2


def test_fit_fold_no_leakage_toy():
    train, codes, w, X1, X2 = toy_train()
    X = {"logit": X1, "gbm": X2}
    grid_X = {"logit": m.design_logit(m._GRID), "gbm": m.design_gbm(m._GRID)}
    te = (train["window_id"] == "W1").to_numpy()
    a = m.fit_fold(~te, te, train, codes, X, w, grid_X)
    # scramble EVERYTHING about the held-out rows except the features we predict from
    codes2 = codes.copy()
    rng = np.random.default_rng(99)
    for g in range(codes.shape[1]):
        codes2[te, g] = rng.integers(0, m.GROUP_NCODES[g], te.sum())
    w2 = w.copy()
    w2[te] = rng.uniform(0.1, 9.0, te.sum())
    b = m.fit_fold(~te, te, train, codes2, X, w2, grid_X)
    for c in ("logit_raw", "logit_cal", "gbm_raw", "gbm_cal", "ens", "const", "class_mean", "apriori", "grid_ens"):
        assert np.allclose(a[c], b[c], atol=1e-12, rtol=0), c
    assert not np.allclose(a["q_fold"], b["q_fold"])       # the held-out LABELS do change (they are the scoring target)


def test_run_lowo_toy_covers_every_row_once():
    train, codes, w, X1, X2 = toy_train(seed=2, n_per=200)
    pred, folds, grids, extra = m.run_lowo(train, codes, X1, X2, w, log_prefix="    ")
    assert sorted(f["held_out"] for f in folds) == sorted(train["window_id"].unique())
    assert pred[m.PRED_COLS].notna().all().all()
    assert grids.shape == (4, len(m._GRID))
    assert set(train.loc[extra.index, "window_id"]) == {"W4", "P5_jul2024_baseline"}


# =====================================================================================================
# C. calibration helpers
# =====================================================================================================
def test_platt_recovers_known_distortion():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 1.5, 20000)
    p_true = 1 / (1 + np.exp(-z))
    p_bad = 1 / (1 + np.exp(-2.0 * z + 0.5))          # over-confident and shifted
    cal = m.PlattCalibrator().fit(p_bad, p_true, np.ones_like(z))   # soft labels = the true probability
    # p_bad logit = 2z - 0.5  ->  z = 0.5*logit + 0.25
    assert cal.a == pytest.approx(0.5, abs=0.01)
    assert cal.b == pytest.approx(0.25, abs=0.01)
    assert np.max(np.abs(cal.predict(p_bad) - p_true)) < 0.01


def test_score_block_by_hand():
    p = np.array([0.1, 0.8, 0.85, 0.4])
    q = np.array([0.0, 1.0, 0.5, 0.6])
    w = np.array([1.0, 2.0, 1.0, 1.0])
    s = m.score_block(p, q, w)
    assert s["brier_soft"] == pytest.approx((0.01 + 2 * 0.04 + 0.1225 + 0.04) / 5, abs=1e-12)
    # hard labels 0,1,1,1 -> brier_hard
    assert s["brier_hard"] == pytest.approx((0.01 + 2 * 0.04 + 0.0225 + 0.36) / 5, abs=1e-12)
    # ECE with 10 equal bins: bins {0.1}, {0.4}, {0.8, 0.85}
    ece = (1 * abs(0.1 - 0.0) + 1 * abs(0.4 - 0.6) + 3 * abs((2 * 0.8 + 0.85) / 3 - (2 * 1.0 + 0.5) / 3)) / 5
    assert s["ece"] == pytest.approx(ece, abs=1e-12)


# =====================================================================================================
# D. real outputs (read-only)
# =====================================================================================================
@pytest.fixture(scope="module")
def labels():
    return pd.read_csv(CP / "visit_labels.csv", dtype={"icao24": str})


@pytest.fixture(scope="module")
def raw_visits():
    """Both raw visit files, Vegas airports only, with the columns needed to rebuild the weights myself."""
    a = pd.read_csv(DATA / "adsb" / "visits.csv", dtype={"icao24": str})
    a = a[a["airport"].isin(["LAS", "HND", "VGT"])].copy()
    a["source"] = "adsb"
    a["keep"] = ~a["is_touch_and_go"].astype(bool) & a["has_ground_evidence"].astype(bool)
    a["arrival_seen"] = ~a["censored_left"].astype(bool)
    a["complete"] = ~a["censored_left"].astype(bool) & ~a["censored_right"].astype(bool)
    a["cov_w"] = 1.0
    a["suspect"] = False
    from src.step0n_opensky_visits import load_visits
    o = load_visits()
    o = o[o["airport"].isin(["LAS", "HND", "VGT"])].copy()
    o["source"] = "opensky"
    o["suspect"] = o["suspect_flag"] != ""
    o["keep"] = ~o["suspect"]                 # no OpenSky row is a touch-and-go (checked: none under 10 min)
    o["arrival_seen"] = o["match_status"].isin(["matched", "window_end", "missing_departure"])
    o["complete"] = o["match_status"] == "matched"
    o["cov_w"] = np.where(o["coverage_flag"] == "low", 0.5, 1.0)
    cols = ["source", "window_id", "airport", "icao24", "arr_time_utc", "dep_time_utc", "keep", "arrival_seen",
            "complete", "cov_w", "suspect"]
    v = pd.concat([a[cols], o[cols + ["coverage_flag"]]], ignore_index=True)
    v["arr"] = pd.to_datetime(v["arr_time_utc"], utc=True)
    v["dep"] = pd.to_datetime(v["dep_time_utc"], utc=True)
    return v


@needs_real
def test_no_window_after_dev_end(raw_visits, labels):
    """D20: every sample window (and every training arrival) is on or before 2024-12-31."""
    assert m.DEV_END_TS == pd.Timestamp("2024-12-31")
    assert set(raw_visits["window_id"]) == set(WINDOW_START)
    limit = pd.Timestamp("2025-01-01", tz="UTC")
    assert raw_visits[["arr", "dep"]].max().max() < limit
    for wid, start in WINDOW_START.items():
        g = raw_visits[raw_visits["window_id"] == wid]
        lo = pd.Timestamp(start, tz="UTC")
        assert g[["arr", "dep"]].min().min() >= lo
        assert g[["arr", "dep"]].max().max() < lo + pd.Timedelta(days=8)
    assert set(labels["window_id"]) == set(WINDOW_START)
    assert pd.to_datetime(labels["arr_time_utc"], utc=True).max() < pd.Timestamp("2024-11-26", tz="UTC")


@needs_real
def test_weights_suspect_and_low_coverage_rebuilt_independently(raw_visits, labels):
    """Recompute every training visit's weight: IPCW 1/G(d) (capped at 10) from the window's kept observed arrivals,
    x 0.5 on low-coverage OpenSky rows, x 0.5 for the same-week twins W4 / P5. Suspect rows must be absent."""
    v = raw_visits[raw_visits["keep"]].copy()
    v["w_mine"] = np.nan
    for wid, start in WINDOW_START.items():
        g = v[v["window_id"] == wid]
        end = pd.Timestamp(start, tz="UTC") + pd.Timedelta(days=8)
        arrivals = np.sort(g.loc[g["arrival_seen"], "arr"].to_numpy())
        comp = g[g["complete"]]
        latest_ok_arrival = end - (comp["dep"] - comp["arr"])          # arrived by then -> could have left in time
        G = np.searchsorted(arrivals, latest_ok_arrival.to_numpy(), side="right") / len(arrivals)
        w_ipcw = 1.0 / np.maximum(G, 0.1)
        week = 0.5 if wid in ("W4", "P5_jul2024_baseline") else 1.0
        v.loc[comp.index, "w_mine"] = w_ipcw * comp["cov_w"].to_numpy() * week
    key = ["source", "window_id", "airport", "icao24", "arr_time_utc"]
    # training rows are complete stays, so only complete raw rows can match (rows with no arrival time are not keys)
    j = labels[key + ["w"]].merge(v.loc[v["complete"], key + ["w_mine", "suspect", "complete"]], on=key, how="left",
                                  validate="1:1")
    assert j["w_mine"].notna().all(), "a training visit is not a kept, complete raw visit"
    assert np.allclose(j["w"], j["w_mine"], rtol=1e-9, atol=1e-12)
    # suspect rows never enter training; touch-and-go / low passes are dropped by `keep`
    sus = raw_visits[raw_visits["suspect"]]
    assert len(sus) > 0
    assert sus.merge(labels[key], on=key).empty
    # low-coverage OpenSky rows that are in training carry exactly half their censoring weight
    low = raw_visits[(raw_visits["source"] == "opensky") & (raw_visits["coverage_flag"] == "low")]
    jl = labels.merge(low[key], on=key)
    jm = j.merge(low[key], on=key)
    assert len(jl) == len(jm)
    print(f"low-coverage OpenSky rows in training: {len(jl)}; suspect rows in raw file: {len(sus)}")


def my_group_codes(lab):
    """The builder's documented merge of the 14 LF votes into 7 annotator codes, rebuilt from visit_labels.csv."""
    n = len(lab)
    c = np.zeros((n, 7), dtype=np.int64)
    stay = lab["lf_stay_1to4_nights"] == 1
    day = lab["lf_day_trip"] == 0
    park = lab["lf_long_parked"] == 0
    c[:, 0] = np.select([stay, day, park], [1, 2, 3], 0)
    c[:, 1] = (lab["lf_thu_sat_arrival"] == 1).astype(int)
    c[:, 2] = (lab["lf_large_cabin"] == 1).astype(int)
    # registry priority: casino operator > charter > Nevada-registered > anonymous owner
    c[:, 3] = np.select([lab["lf_casino_operator_aircraft"] == 1, lab["lf_charter_fractional"] == 1,
                         lab["lf_nv_based_registrant"] == 0, lab["lf_anonymous_owner"] == 1], [3, 1, 4, 2], 0)
    c[:, 4] = (lab["lf_event_weekend"] == 1).astype(int)
    c[:, 5] = (lab["lf_long_distance_origin"] == 1).astype(int) + 2 * (lab["lf_international_arrival"] == 1).astype(int)
    c[:, 6] = np.select([lab["lf_commercial_operator"] == 0, lab["lf_training_government"] == 0], [1, 2], 0)
    return c


@needs_real
def test_real_label_model_is_fixed_point_of_my_em(labels):
    codes = my_group_codes(labels)
    V = labels[m.LF_NAMES].to_numpy(np.int8)
    assert np.array_equal(codes, m.lf_group_codes(V))
    w = labels["w"].to_numpy(float)
    q = labels["q_casino"].to_numpy(float)
    pi, tables = my_m_step(codes, w, q, m.GROUP_NCODES, m.GROUP_DIRS, constrain=True)
    q_again = my_e_step(codes, pi, tables)
    assert np.max(np.abs(q_again - q)) < 1e-6          # EM stopped at max change 1e-8
    assert pi == pytest.approx(0.461, abs=0.001)
    pub = pd.read_csv(CP / "label_model_dawid_skene.csv")
    for g, (t0, t1) in enumerate(tables):
        gname = m.GROUPS[g][0]
        rows = pub[pub["group"] == gname].sort_values("response_code")
        assert np.allclose(rows["p_response_given_casino"], t1, atol=1e-6)
        assert np.allclose(rows["p_response_given_not_casino"], t0, atol=1e-6)


@needs_real
def test_real_fold_w3_reproduced_and_leak_free(labels):
    """Re-fit the W3 fold with the builder's fold function on the published training rows; its ensemble Brier must
    equal the published one, and scrambling W3's votes must not change W3's classifier predictions."""
    train = labels.reset_index(drop=True)
    codes = m.lf_group_codes(train[m.LF_NAMES].to_numpy(np.int8))
    w = train["w"].to_numpy(float)
    X = {"logit": m.design_logit(train), "gbm": m.design_gbm(train)}
    grid_X = {"logit": m.design_logit(m._GRID), "gbm": m.design_gbm(m._GRID)}
    te = (train["window_id"] == "W3").to_numpy()
    a = m.fit_fold(~te, te, train, codes, X, w, grid_X)
    s = m.score_block(a["ens"], a["q_fold"], w[te])
    pub = pd.read_csv(TABLES / "casino_plane_lowo_metrics.csv")
    row = pub[(pub["window_id"] == "W3") & (pub["model"] == "ens")].iloc[0]
    assert s["brier_soft"] == pytest.approx(row["brier_soft"], abs=1e-10)
    rng = np.random.default_rng(1)
    codes2 = codes.copy()
    for g in range(codes.shape[1]):
        codes2[te, g] = rng.integers(0, m.GROUP_NCODES[g], te.sum())
    b = m.fit_fold(~te, te, train, codes2, X, w, grid_X)
    assert np.allclose(a["ens"], b["ens"], atol=1e-12, rtol=0)


@needs_real
def test_lowo_tables_complete_and_ece_consistent(labels):
    lowo = pd.read_csv(TABLES / "casino_plane_lowo_metrics.csv")
    folds = pd.read_csv(TABLES / "casino_plane_lowo_label_model_folds.csv")
    assert sorted(folds["held_out"]) == sorted(WINDOW_START)
    ens = lowo[lowo["model"] == "ens"].set_index("window_id")
    counts = labels["window_id"].value_counts()
    for wid in WINDOW_START:
        assert int(ens.loc[wid, "n_rows"]) == int(counts[wid])
    assert int(ens.loc["POOLED", "n_rows"]) == len(labels)
    assert int(ens.loc["W4+P5_together", "n_rows"]) == int(counts["W4"] + counts["P5_jul2024_baseline"])
    # ECE recomputed from the published reliability table
    cal = pd.read_csv(TABLES / "casino_plane_calibration_bins.csv")
    e = cal[cal["model"] == "ens"]
    ece = float((e["weight"] / e["weight"].sum() * (e["mean_pred"] - e["mean_label"]).abs()).sum())
    assert ece == pytest.approx(float(ens.loc["POOLED", "ece"]), abs=1e-10)
    assert ens.loc["POOLED", "brier_skill_vs_const"] > 0.5
    # calibration-in-the-large of the out-of-sample ensemble
    assert abs(ens.loc["POOLED", "mean_pred"] - ens.loc["POOLED", "mean_label"]) < 0.01


def my_apriori(airport, cls, dow, dwell_bin, ftype):
    """The documented a-priori constants (module docstring), typed in again here."""
    base = {"longrange_bizjet": 0.50, "large_bizjet": 0.40, "midsize_bizjet": 0.30, "light_jet": 0.15, "turboprop": 0.08}
    dw = {"Monday": 0.8, "Tuesday": 0.7, "Wednesday": 0.8, "Thursday": 1.2, "Friday": 1.2, "Saturday": 1.1, "Sunday": 0.8}
    st = {"same_day": 0.35, "1_4_nights": 1.5, "5plus_nights": 0.25}
    ap = {"LAS": 1.0, "HND": 0.9, "VGT": 0.7}
    p = base[cls] * dw[dow] * st[dwell_bin] * (1.3 if ftype == "Foreign to US" else 1.0) * ap[airport]
    return min(p, 0.95)


def hand_index(month, tf, marg, dwell, share_month=None):
    """All four index levels of one month, by hand from the daily TFMSC rows. share_month = the month whose dwell-model
    shares are used (default: the month itself)."""
    d = tf[tf["date"].dt.to_period("M") == pd.Period(month, "M")].copy()
    d["arr_dow"] = d["date"].dt.day_name()
    d = d.merge(marg, on=["airport", "type_class", "arr_dow", "flight_type"], how="left")
    assert d["p_marginal_learned"].notna().all()
    s = dwell[dwell["month"] == (share_month or month)].set_index(["airport", "type_class"])["est_share_1to4_nights"]
    d["s14"] = [s.loc[(a, c)] for a, c in zip(d["airport"], d["type_class"])]
    d["p_apr_mix"] = [0.45 * my_apriori(a, c, w, "same_day", f) + 0.45 * my_apriori(a, c, w, "1_4_nights", f)
                      + 0.10 * my_apriori(a, c, w, "5plus_nights", f)
                      for a, c, w, f in zip(d["airport"], d["type_class"], d["arr_dow"], d["flight_type"])]
    d["p_apr_14"] = [my_apriori(a, c, w, "1_4_nights", f)
                     for a, c, w, f in zip(d["airport"], d["type_class"], d["arr_dow"], d["flight_type"])]
    return {"casino_jet_index": (d["arrivals"] * d["p_marginal_learned"]).sum(),
            "casino_jet_index_multinight": (d["arrivals"] * d["s14"] * d["p_1_4_nights_learned"]).sum(),
            "casino_jet_index_apriori": (d["arrivals"] * d["p_apr_mix"]).sum(),
            "casino_jet_index_apriori_multinight": (d["arrivals"] * d["s14"] * d["p_apr_14"]).sum(),
            "raw": d["arrivals"].sum()}


@needs_real
@pytest.mark.parametrize("month", ["2017-11", "2023-07"])
def test_index_by_hand_from_tfmsc(month):
    tf = pd.read_parquet(DATA / "tfmsc_daily_by_class.parquet",
                         columns=["date", "airport", "flight_type", "type_class", "arrivals"])
    # rows with 0 arrivals (e.g. the 'US to Foreign' departure rows) add nothing to an arrival count
    tf = tf[tf["type_class"].isin(PRIVATE) & tf["airport"].isin(["LAS", "HND", "VGT"]) & (tf["arrivals"] > 0)]
    assert set(tf["flight_type"]) <= {"Domestic", "Foreign to US"}
    tf = tf.groupby(["date", "airport", "flight_type", "type_class"], as_index=False)["arrivals"].sum()
    marg = pd.read_csv(CP / "type_propensity_marginal.csv")
    dwell = pd.read_csv(DATA / "dwell" / "dwell_features_monthly.csv")
    idx = pd.read_csv(CP / "casino_jet_index_monthly.csv").set_index("month")
    det = pd.read_csv(CP / "casino_jet_index_detail_monthly.csv").set_index("month")
    md = pd.read_csv(DATA / "model_data.csv").set_index("month")
    prev = str(pd.Period(month, "M") - 12)
    # yearly change: the shares of `month` for BOTH months, because the dwell model is fitted again every year (CP-01)
    now, before = hand_index(month, tf, marg, dwell), hand_index(prev, tf, marg, dwell, share_month=month)
    assert det.loc[month, "raw_private_arrivals"] == now["raw"]
    for fam in m.INDEX_FAMILIES:
        assert idx.loc[month, fam] == pytest.approx(now[fam], rel=1e-9), fam
        yoy = (now[fam] / before[fam] - 1) * 100
        assert idx.loc[month, f"{fam}_yoy"] == pytest.approx(yoy, rel=1e-8), fam
        assert idx.loc[month, f"{fam}_excess_natl"] == pytest.approx(yoy - md.loc[month, "natl_control_yoy"], rel=1e-8, abs=1e-9)
    print(month, {k: round(v, 2) for k, v in now.items()})


@needs_real
def test_lookahead_caveats_and_public_dates():
    idx = pd.read_csv(CP / "casino_jet_index_monthly.csv")
    md = pd.read_csv(DATA / "model_data.csv").set_index("month")
    for c in ("period", "lookahead_flag", "weights_note", "dwell_share_note", "apriori_note"):
        assert c in idx.columns and idx[c].notna().all()
    numeric = [c for c in idx.columns if not c.endswith("__public") and c != "month"
               and pd.to_numeric(idx[c], errors="coerce").notna().any()]
    assert len(numeric) == 12 and all(c.startswith("casino_jet_index") for c in numeric)
    first = pd.Timestamp("2019-01-07")
    last_end = pd.Timestamp("2024-11-26")                      # W5 ends 2024-11-25 23:59 UTC
    window_months = {str(pd.Period(s, "M")) for s in WINDOW_START.values()} | {"2019-05"}   # P4 runs into May
    for _, r in idx.iterrows():
        p = pd.Period(r["month"], "M")
        if p.end_time < first:
            exp = "lookahead_full"
        elif p.start_time >= last_end:
            exp = "after_training_clean"
        elif r["month"] in window_months:
            exp = "in_sample_month"
        else:
            exp = "lookahead_partial"
        assert r["lookahead_flag"] == exp, r["month"]
        assert (r["weights_note"] == "learned_weights_from_past_only") == (exp == "after_training_clean")
        live = pd.Timestamp(md.loc[r["month"], "tfmsc_live_public"])
        ops = pd.Timestamp(md.loc[r["month"], "opsnet_public"])
        assert pd.Timestamp(r["casino_jet_index__public"]) == live
        assert pd.Timestamp(r["casino_jet_index_excess_natl__public"]) == max(live, ops)
        assert pd.Timestamp(r["casino_jet_index__public"]) > p.end_time        # never known before the month ends
        assert r["period"] == ("dev" if live <= pd.Timestamp("2024-12-31") else "holdout")
    # no holdout month is marked as anything but clean, and every 2025+ month is holdout
    assert (idx.loc[idx["month"] >= "2025-01", "period"] == "holdout").all()


@needs_real
def test_propensity_tables_consistent():
    tp = pd.read_csv(CP / "type_propensity.csv")
    marg = pd.read_csv(CP / "type_propensity_marginal.csv")
    apr = pd.read_csv(CP / "type_propensity_apriori.csv")
    assert len(tp) == 1512 and len(apr) == 1512
    assert (tp.loc[tp["gated_rule"], "p_casino"] == 0).all()
    assert tp["p_casino"].between(0, 1).all()
    assert set(tp.loc[~tp["gated_rule"], "type_class"]) == set(PRIVATE)
    # a-priori grid equals the documented constants
    mine = [0.0 if g else my_apriori(a, c, d, b, f) for a, c, d, b, f, g in
            zip(apr["airport"], apr["type_class"], apr["arr_dow"], apr["dwell_bin"], apr["flight_type"], apr["gated_rule"])]
    assert np.allclose(apr["p_apriori"], mine, atol=1e-12)
    # learned marginal = sum over stay bins of share x cell propensity
    cell = tp[~tp["gated_rule"]].set_index(["airport", "type_class", "arr_dow", "flight_type", "dwell_bin"])["p_casino"]
    for _, r in marg.iterrows():
        k = (r["airport"], r["type_class"], r["arr_dow"], r["flight_type"])
        v = sum(r[f"share_{b}"] * cell.loc[k + (b,)] for b in m.DWELL_BINS)
        assert v == pytest.approx(r["p_marginal_learned"], abs=1e-12)
        assert cell.loc[k + ("1_4_nights",)] == pytest.approx(r["p_1_4_nights_learned"], abs=1e-12)
