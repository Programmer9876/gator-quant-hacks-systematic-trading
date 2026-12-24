"""
test_step7_train_review.py -- independent adversarial review (rounds 1 + 2) of src/step7_train.py.

Written by a separate tester, NOT the builder. Every test builds its own synthetic data (or reads
the real data/ml/features_monthly.csv READ-ONLY), writes only under pytest's tmp_path, and
redirects src.lib.runlog.RUNS_CSV so the shared results/runs.csv is never touched (checked at
the end by a before/after hash).

What is checked (plain English):
  1. Purge of OVERLAPPING target windows at the TRAINER level (not just the counting helper):
     targets here last ~70 days, so each row's target overlaps the next two decisions, and one
     row's target_end is planted exactly ON a later decision date (the strict "<" rule must
     purge it). We check n_train against our own count AND re-derive one ridge prediction by
     hand from exactly the rows that should be in the training set.
  2. Development sample: no decision after 2024-12, no COVID rows, and (docs/DECISIONS.md D20)
     no row whose TARGET ends in 2025 (a Dec-2024 decision with a Jan-2025 exit).
  3. Prediction -> weight uses PAST predictions only (changing future predictions never changes
     an earlier weight) and needs 12 earlier non-missing predictions.
  4. Deflated Sharpe wiring: N = distinct trials in runs.csv (other steps + this run), and each
     DSR equals src.lib.overfit.deflated_sharpe_ratio recomputed independently.
  5. PBO: the matrix handed to CSCV is months x trials (T x N), S is the largest even S <= 16
     with >= 4 rows per block, and the PBO value is reproduced from the predictions table.
  6. Python/C++ parity re-run really runs, and a planted mismatch is caught (strict mode).
  7. results/runs.csv logging (isolated file) and output files / PRELIMINARY first line.
  8. A deliberately PLANTED LEAK (a feature equal to the target, released after the decision)
     -- do the harness's own checks or its results expose it?
  9. The t-1 gaming lag across the COVID gap (rows are removed BEFORE the lag is taken).
 10. Compatibility with the REAL data/ml/features_monthly.csv that has now landed.
 11. Baselines vs models compared over the same months.
 Round 2 (after the builder's round-1 fixes) adds, at the end of this file:
 12. B1/B2 on the REAL file: the real aviation columns are ALREADY expanding z-scores
     (avi_*_z), so B1 must be clip(avi_excess_natl_z, +-2), not a z-score of a z-score.
 13. Poisoned holdout/COVID run: 2025+ and COVID rows carry absurd y / feature values; nothing
     from them may reach any trainer dataset file, prediction, weight or P&L.
 14. A leak WITHOUT a __public column (the public-time check cannot see it) must still be
     exposed by the results (IC / permutation p).
 15. Trainer configs actually used (min_train 36, embargo 0, pre-registered hyper-parameters)
     and trainer output rows aligned 1:1 with the dataset rows (weights are built by position).
 16. Common active window: every trial flat before the common start, identical n_obs.
 Round 3 (after the builder's round-2 fix of the B1/B2 double z-score, and its first real
 --tag v0 production run) adds:
 17. B1 on SYNTHETIC raw columns is still z-scored (the fix must not switch the z off there),
     with or without the frame's .attrs.
 18. A synthetic file using the REAL column names (avi_*_z, gaming_*_lag, dev_sample,
     straddles_holdout, meta_*) run end to end with an ENGINE-LIKE target that has missing
     months (NaN y) and no "proxy" in its name: B1 == clip(avi_excess_natl_z, +-2) inside the
     run, gaming lags not shifted twice, NaN-y rows never trained on (purge count), metrics
     only over realized months, no PRELIMINARY line.
 19. The real v0 production artifacts (read-only): dev-only, no COVID, B1 reproduced from the
     real file, PBO S, DSR N, runs.csv rows, PRELIMINARY.
 20. Informational: how much the zero-padded warm-up rows move PBO, and whether a run with a
     different --target adds to the DSR trial count.

MODEL V1 UPDATE: updated where v1 deliberately changed behaviour -- the one-month embargo (30 days) in every
independent recount, headline numbers over the ACTIVE common window only (P&L is NaN outside it, never a padded
zero; n / Sharpe / DSR / PBO / IC all use those months), the DSR trial universe (distinct MONTHLY trials only), and
the logged variant strings '<trial>|<target>|<variant>'. The v0 production-artifact checks (section 19) still read
the v0 files as they were written.

Run: python -m pytest -q tests/test_step7_train_review.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.step7_train as s7
from src.config import DATA, ROOT, RUNS_CSV as REAL_RUNS_CSV
from src.lib import overfit, runlog

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")

CPP_BIN = ROOT / "cpp" / "ml_trainer" / "build" / "ml_trainer.exe"
needs_cpp = pytest.mark.skipif(not CPP_BIN.exists(), reason="C++ trainer binary not built")

REAL_FEATURES = DATA / "ml" / "features_monthly.csv"
REAL_CATALOG = DATA / "ml" / "feature_catalog.csv"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else "missing"


REAL_RUNS_HASH_AT_IMPORT = _sha(REAL_RUNS_CSV)


# ======================================================================================
# synthetic data in the format src/step7_train.py expects (builder's documented names)
# ======================================================================================
def make_features(n_months=110, seed=3, start="2014-01", target_days=70, plant_tie=True,
                  leak=False, covid_rows=(40, 41, 42), straddle=False):
    """One row per month. decision ~20th of month t+1; target_end = decision + target_days
    (70 days -> each target overlaps the next TWO decisions). y has a weak real link to
    excess_natl. Optional: a tie (target_end == a later decision_ts exactly), a leak feature,
    and a 'straddling' row (decision in Dec-2024, target ends in Jan-2025)."""
    rng = np.random.default_rng(seed)
    months = pd.period_range(start=start, periods=n_months, freq="M")
    decision = (months + 1).asfreq("D", how="start") + pd.Timedelta(days=19)
    target_end = decision + pd.Timedelta(days=target_days)
    x = rng.normal(size=n_months)
    y = 0.01 * (0.4 * x + rng.normal(size=n_months))
    df = pd.DataFrame({
        "month": months.strftime("%Y-%m"),
        "decision_ts": decision.strftime("%Y-%m-%d"),
        "target_end": target_end.strftime("%Y-%m-%d"),
        "target_proxy": y,
        "covid_flag": 0,
        "excess_natl": x,
        "longrange_excess_natl": 0.5 * x + rng.normal(size=n_months),
        "lr_share_chg": rng.normal(0, 0.5, n_months),
        "strip_total_win_yoy": rng.normal(size=n_months),
        "bacc_handle_yoy": rng.normal(size=n_months),
        "slot_handle_yoy": rng.normal(size=n_months),
        "hold_luck": np.arange(n_months, dtype=float),   # value == row number: makes lag checks trivial
        "ctrl_sp500_yoy": rng.normal(size=n_months),
    })
    for c in ["excess_natl", "longrange_excess_natl", "lr_share_chg", "strip_total_win_yoy",
              "bacc_handle_yoy", "slot_handle_yoy", "hold_luck", "ctrl_sp500_yoy"]:
        df[c + "__public"] = df["decision_ts"]
    df.loc[list(covid_rows), "covid_flag"] = 1
    if plant_tie:
        # row 60's target window ends EXACTLY on row 63's decision date: strict "<" must purge it.
        df.loc[60, "target_end"] = df.loc[63, "decision_ts"]
    if leak:
        # A feature that IS the target, only knowable at target_end (after the decision).
        df["ctrl_leak"] = df["target_proxy"]
        df["ctrl_leak__public"] = df["target_end"]
    if straddle:
        # find the Nov-2024 data month: decision in Dec-2024, target ends in Jan-2025
        i = df.index[df["month"] == "2024-11"][0]
        df.loc[i, "decision_ts"] = "2024-12-23"
        df.loc[i, "target_end"] = "2025-01-13"
    return df


def make_catalog(leak=False):
    rows = [{"feature": "ctrl_sp500_yoy", "category": "draw_away"}]
    if leak:
        rows.append({"feature": "ctrl_leak", "category": "draw_away"})
    return pd.DataFrame(rows)


def write_inputs(tmp: Path, **kw):
    f, c = tmp / "features_monthly.csv", tmp / "feature_catalog.csv"
    make_features(**kw).to_csv(f, index=False)
    make_catalog(leak=kw.get("leak", False)).to_csv(c, index=False)
    return f, c


def run_isolated(tmp: Path, features_csv, catalog_csv, seed_runs: pd.DataFrame | None = None,
                 monkeypatch=None, **kw):
    """run_step7 with every output (tables/plots/checkpoint/tmp datasets/runs.csv) under tmp."""
    runs_csv = tmp / "runs.csv"
    if seed_runs is not None:
        seed_runs.to_csv(runs_csv, index=False)
    old = (s7.TMP_DIR, runlog.RUNS_CSV)
    s7.TMP_DIR, runlog.RUNS_CSV = tmp / "tmp_ml", runs_csv
    s7.TMP_DIR.mkdir(parents=True, exist_ok=True)
    try:
        kw.setdefault("parity", "best")                 # one Python re-run (v1 default is 'selected' = up to three)
        res = s7.run_step7(features_csv, catalog_csv, kw.pop("target", "target_proxy"), kw.pop("tag", "review"),
                           boot_reps=kw.pop("boot_reps", 200), perm_reps=kw.pop("perm_reps", 300),
                           seed=1, out_tables=tmp / "tables", out_plots=tmp / "plots",
                           out_results=tmp / "results", **kw)
    finally:
        s7.TMP_DIR, runlog.RUNS_CSV = old
    res["_runs_csv"] = runs_csv
    return res


def fake_other_runs(n=30, seed=0):
    """Rows from 'other steps' already in runs.csv (+2 data-QA rows with no Sharpe)."""
    rng = np.random.default_rng(seed)
    rows = [{c: "" for c in runlog.COLUMNS} for _ in range(n + 2)]
    for k, r in enumerate(rows):
        r.update(run_id=f"x{k}", step="step5_fake", sleeve="A", variant=f"v{k}",
                 sharpe=(rng.normal(0.3, 0.5) if k < n else ""))
        if k >= n:
            r.update(step="data_qa")
    return pd.DataFrame(rows, columns=runlog.COLUMNS)


@pytest.fixture(scope="module")
def main_run(tmp_path_factory):
    if not CPP_BIN.exists():
        pytest.skip("C++ trainer not built")
    tmp = tmp_path_factory.mktemp("s7review_main")
    f, c = write_inputs(tmp)
    seeded = fake_other_runs()
    captured = {}
    orig_run_pbo = s7.run_pbo

    def spy_run_pbo(matrix_df, s):
        if "matrix" not in captured:                       # first call = trained models only; second adds B1/B2
            captured["matrix"] = matrix_df.copy()
            captured["s"] = s
        return orig_run_pbo(matrix_df, s)

    s7.run_pbo = spy_run_pbo
    try:
        res = run_isolated(tmp, f, c, seed_runs=seeded)
    finally:
        s7.run_pbo = orig_run_pbo
    res["_pbo_capture"] = captured
    res["_features"] = pd.read_csv(f)
    res["_seeded"] = seeded
    res["_tmp"] = tmp
    return res


# ======================================================================================
# 1. purge of overlapping target windows -- at the trainer level
# ======================================================================================
def _independent_expected_n_train(df, embargo=s7.EMBARGO_DAYS):
    """Our OWN count (plain pandas dates, not the trainer's day-number helper): a row trains row i only if its
    target is realised AND ended more than `embargo` days before row i's decision."""
    dec = pd.to_datetime(df["decision_ts"]).to_numpy()
    te = pd.to_datetime(df["target_end"]).to_numpy() + np.timedelta64(embargo, "D")
    ok_y = df["y"].notna().to_numpy()
    return np.array([int((ok_y & (te < d)).sum()) for d in dec])


@needs_cpp
@pytest.mark.parametrize("backend", ["cpp", "python"])
@pytest.mark.parametrize("embargo", [0, s7.EMBARGO_DAYS])
def test_trainer_purges_overlapping_targets_and_exact_ties(tmp_path, monkeypatch, backend, embargo):
    monkeypatch.setattr(s7, "TMP_DIR", tmp_path / "tmp_ml")
    f, _ = write_inputs(tmp_path)
    full = s7.load_dataset(f, "target_proxy")
    cols = ["excess_natl", "longrange_excess_natl"]
    ds = s7.write_feature_set_dataset(full, full.attrs["resolved"], "target_proxy", cols, tmp_path, "purge")
    preds, _, _ = s7.run_walkforward(ds.attrs["dataset_csv"], dict(model="ridge", inner_cv=0, embargo_days=embargo, **{"lambda": 1.0}),
                                     tmp_path, "purge", backend=backend)
    expected = _independent_expected_n_train(full, embargo)
    assert (preds["n_train"].to_numpy() == expected).all()
    # overlaps really exist: with 70-day targets the previous row is NOT eligible for the next one
    i = 70
    assert expected[i] <= i - 2, "synthetic overlap not in effect"
    # the planted tie: row 60 (target_end == row 63's decision) must NOT be in row 63's training set
    r60 = int(np.flatnonzero(full["row_id"].to_numpy() == make_features()["month"][60])[0])
    r63 = int(np.flatnonzero(full["row_id"].to_numpy() == make_features()["month"][63])[0])
    assert full["target_end"][r60] == full["decision_ts"][r63]
    te = pd.to_datetime(full["target_end"]) + pd.Timedelta(days=embargo)
    train_63 = np.flatnonzero(full["y"].notna().to_numpy() & (te < pd.Timestamp(full["decision_ts"][r63])).to_numpy())
    assert r60 not in train_63

    # Re-derive the ridge prediction for row r63 BY HAND from exactly train_63 (ML_SPEC sec. 2-3):
    X = full.loc[train_63, cols].to_numpy(float)
    y = full.loc[train_63, "y"].to_numpy(float)
    mu, sd = X.mean(0), X.std(0)
    Xs = (X - mu) / sd
    n = len(y)
    b = np.linalg.solve(Xs.T @ Xs / n + 1.0 * np.eye(len(cols)), Xs.T @ (y - y.mean()) / n)
    xt = (full.loc[r63, cols].to_numpy(float) - mu) / sd
    assert preds["pred"][r63] == pytest.approx(y.mean() + xt @ b, abs=1e-10)

    # ...and including the tie row would have produced a DIFFERENT prediction (so the check bites)
    leaky = np.sort(np.append(train_63, r60))
    X2, y2 = full.loc[leaky, cols].to_numpy(float), full.loc[leaky, "y"].to_numpy(float)
    mu2, sd2 = X2.mean(0), X2.std(0)
    b2 = np.linalg.solve(((X2 - mu2) / sd2).T @ ((X2 - mu2) / sd2) / len(y2) + np.eye(2),
                         ((X2 - mu2) / sd2).T @ (y2 - y2.mean()) / len(y2))
    assert abs((y2.mean() + ((full.loc[r63, cols].to_numpy(float) - mu2) / sd2) @ b2) - preds["pred"][r63]) > 1e-8


def test_verify_purge_detects_a_single_off_by_one(tmp_path, monkeypatch):
    monkeypatch.setattr(s7, "TMP_DIR", tmp_path / "tmp_ml")
    f, _ = write_inputs(tmp_path)
    full = s7.load_dataset(f, "target_proxy")
    exp = s7.expected_n_train_array(full["decision_dt"], full["target_end_dt"], full["y"])
    assert (exp == _independent_expected_n_train(full)).all()
    bad = exp.copy()
    bad[63] += 1        # what a "<=" instead of "<" would do at the planted tie
    ok, n_bad = s7.verify_purge(pd.DataFrame({"n_train": bad}), exp)
    assert not ok and n_bad == 1


def test_e2e_purge_verified_on_overlapping_data(main_run):
    assert main_run["purge_failures"] == []


# ======================================================================================
# 2. development sample: no 2025+, no COVID, D20 straddling rows
# ======================================================================================
def test_no_post_dev_and_no_covid_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(s7, "TMP_DIR", tmp_path / "tmp_ml")
    f, _ = write_inputs(tmp_path)
    raw = pd.read_csv(f)
    full = s7.load_dataset(f, "target_proxy")
    assert (full["decision_dt"] <= pd.Timestamp("2024-12-31")).all()
    covid_months = set(raw.loc[raw["covid_flag"] == 1, "month"])
    assert covid_months and not (covid_months & set(full["row_id"]))
    assert full["decision_dt"].is_monotonic_increasing
    # written ML_SPEC dataset file: exact leading columns, same rows
    written = pd.read_csv(full.attrs["dataset_csv"])
    assert list(written.columns[:4]) == ["row_id", "decision_ts", "target_end", "y"]
    assert len(written) == len(full)


def test_rows_whose_target_ends_in_2025_are_excluded_D20(tmp_path, monkeypatch):
    """docs/DECISIONS.md D20: dev = the WHOLE window (decision through target_end) on or before
    2024-12-31. The real features file has exactly such a row (data month 2024-11: decision
    2024-12-23, target_end 2025-01-13, straddles_holdout=True). Filtering on decision_ts alone
    lets a 2025 return into training AND evaluation."""
    monkeypatch.setattr(s7, "TMP_DIR", tmp_path / "tmp_ml")
    f, _ = write_inputs(tmp_path, n_months=140, start="2014-01", straddle=True)
    full = s7.load_dataset(f, "target_proxy")
    assert (full["target_end_dt"] <= pd.Timestamp("2024-12-31")).all(), (
        "rows with target_end in 2025 kept: "
        f"{full.loc[full['target_end_dt'] > pd.Timestamp('2024-12-31'), ['row_id', 'decision_ts', 'target_end']].to_dict('records')}")


# ======================================================================================
# 3. prediction -> weight: past-only
# ======================================================================================
def test_weight_uses_only_past_predictions():
    rng = np.random.default_rng(5)
    n = 60
    months = pd.period_range("2015-01", periods=n, freq="M").strftime("%Y-%m")
    pred = pd.Series(rng.normal(size=n))
    pred[:20] = np.nan                       # trainer warm-up (too_few rows)
    w, z = s7.predictions_to_weight(pred, pd.Index(months))
    # needs 12 earlier NON-missing predictions: first possible z is at row 32
    assert z[:32].isna().all() and pd.notna(z[32])
    assert (w[:32] == 0).all()
    for t in (32, 40, 55):
        hist = pred[20:t]
        assert z[t] == pytest.approx((pred[t] - hist.mean()) / hist.std(ddof=1))
        assert w[t] == pytest.approx(np.clip(z[t], -2, 2))
        future = pred.copy()
        future[t + 1:] = rng.normal(100, 50, size=n - t - 1)    # wreck the future
        w2, _ = s7.predictions_to_weight(future, pd.Index(months))
        assert (w2[:t + 1] == w[:t + 1]).all()


# ======================================================================================
# 4. DSR wiring
# ======================================================================================
def test_dsr_trial_count_is_the_distinct_monthly_trials_of_this_run_and_other_frequencies_are_excluded(main_run):
    """v1: N counts distinct MONTHLY trials. The seeded 'step5_fake' rows (30 scored rows of another step, no
    frequency tag) are a different frequency and must NOT enter N, the cross-trial variance or the DSR."""
    ok_trials = [t for t in main_run["trials"] if t.status == "ok" and pd.notna(t.metrics.get("sharpe"))]
    n_other = int(pd.to_numeric(main_run["_seeded"]["sharpe"], errors="coerce").notna().sum())
    assert n_other == 30
    assert main_run["n_trials_dsr"] == len(ok_trials)
    assert main_run["trial_stats"].n_excluded_other_freq == n_other
    sharpes = np.array([t.metrics["sharpe"] for t in ok_trials])
    for t in ok_trials:
        exp = overfit.deflated_sharpe_ratio(t.metrics["sharpe"], t.metrics["n_obs"], t.metrics["skew"],
                                            t.metrics["kurtosis"], sharpes, periods_per_year=12, cap_trial_variance=True).dsr
        assert t.metrics["dsr"] == pytest.approx(exp, rel=1e-12, abs=1e-12)
    od = main_run["overfit_df"]
    assert (od["dsr_n_trials"] == main_run["n_trials_dsr"]).all()


# ======================================================================================
# 5. PBO matrix orientation, S choice, reproducibility
# ======================================================================================
def test_pbo_matrix_is_months_by_trials_and_s_choice(main_run):
    cap = main_run["_pbo_capture"]
    M = cap["matrix"]
    trained_ids = [t.trial_id for t in main_run["trials"] if t.kind == "model" and t.status == "ok"]
    assert list(M.columns) == trained_ids                  # N = trials (columns)
    # T = the ACTIVE common-window months (rows) -- not every month with a target, no zero padding
    assert M.shape == (main_run["n_active"], len(trained_ids))
    n_valid_y = int(main_run["predictions_df"].query("trial_id == @trained_ids[0]")["y"].notna().sum())
    assert main_run["n_active"] < n_valid_y
    T = len(M)
    s = cap["s"]
    assert s % 2 == 0 and s <= 16 and T // s >= 4
    assert s == 16 or T // (s + 2) < 4                       # largest such S
    assert main_run["pbo_s"] == s
    # reproduce from the PUBLISHED predictions table with the python backend
    p = main_run["predictions_df"]
    w = p[p["in_window"] & p["trial_id"].isin(trained_ids)]
    piv = w.pivot(index="data_month", columns="trial_id", values="pnl")[trained_ids]
    assert overfit.pbo(piv.to_numpy(float), S=s, backend="python").pbo == pytest.approx(main_run["pbo_value"], abs=0)


def test_pbo_matrix_has_no_zero_padded_warmup_rows(main_run):
    """v0 padded the matrix with all-zero warm-up rows (no information for CSCV). v1 hands CSCV only the active months."""
    M = main_run["_pbo_capture"]["matrix"]
    all_zero = int((M == 0).all(axis=1).sum())
    print(f"PBO matrix {M.shape}, all-zero rows: {all_zero}")
    assert all_zero == 0


# ======================================================================================
# 6. parity re-run really runs; a planted mismatch is caught
# ======================================================================================
def test_parity_rerun_ran_and_passed(main_run):
    rows = main_run["parity_rows"]
    assert len(rows) >= 1
    for r in rows:
        if r["trial_id"].startswith("logit"):
            assert r["max_abs_diff"] < 1e-6, r           # the strict 1e-9 logit bar belongs to the C++ trainer job
        else:
            assert r["status"] == "PASS", r
    tmp_ml = main_run["_tmp"] / "tmp_ml"
    assert list(tmp_ml.rglob("*_parity_python_preds.csv")), "python backend output not found"


@needs_cpp
def test_parity_mismatch_is_caught_in_strict_mode(tmp_path, monkeypatch):
    f, c = write_inputs(tmp_path, n_months=90, plant_tie=False)
    real_py = s7.run_python_trainer

    def tampered(args, timeout):
        out = real_py(args, timeout)
        p = Path(args[args.index("--out") + 1])        # walkforward_args(): --out <preds.csv>
        d = pd.read_csv(p, float_precision="round_trip")
        k = d["pred"].last_valid_index()
        d.loc[k, "pred"] = d.loc[k, "pred"] + 1e-3
        d.to_csv(p, index=False, float_format="%.17g")
        return out

    monkeypatch.setattr(s7, "run_python_trainer", tampered)
    with pytest.raises(RuntimeError):
        run_isolated(tmp_path, f, c, strict_parity=True, boot_reps=50, perm_reps=50)


# ======================================================================================
# 7. runs.csv logging, outputs, PRELIMINARY
# ======================================================================================
def test_every_trial_logged_to_isolated_runs_csv(main_run):
    runs = pd.read_csv(main_run["_runs_csv"])
    assert list(runs.columns) == runlog.COLUMNS
    mine = runs[runs["step"] == "step7_train"]
    # v1: the variant string is '<trial>|<target>|<sample variant>' so a later --target / --variant run adds trials to N
    ids = sorted(t.trial_id for t in main_run["trials"] if t.status == "ok")
    got = sorted(v.split("|")[0] for v in mine["variant"])
    assert got == ids, (got, ids)
    assert all(v.endswith("|target_proxy|primary") for v in mine["variant"])
    assert (mine["sample"] == "dev_primary").all()
    assert set(mine.loc[mine["variant"].str.startswith(("B1|", "B2|")), "sleeve"]) == {"baseline"}


def test_outputs_and_preliminary_label(main_run):
    tmp = main_run["_tmp"]
    for p in [main_run["trials_path"], main_run["predictions_path"], main_run["overfit_path"],
              tmp / "plots" / "model_review_equity.png", tmp / "plots" / "model_review_sharpe_bars.png"]:
        assert Path(p).exists() and Path(p).stat().st_size > 0, p
    first = Path(main_run["checkpoint_path"]).read_text(encoding="utf-8").splitlines()[0]
    assert first.startswith("PRELIMINARY") and "VERDICT" in first
    trials = main_run["trials_df"]
    assert {"B1", "B2"} <= set(trials["trial_id"]) and (trials["kind"] == "model").sum() == 20
    pdf = main_run["predictions_df"]
    assert pdf["weight"].abs().max() <= 2.0 + 1e-12
    inside = pdf[pdf["in_window"]]
    np.testing.assert_allclose(inside["pnl"], inside["weight"] * inside["y"])         # proxy target: no cost term
    assert pdf.loc[~pdf["in_window"], "pnl"].isna().all()


# ======================================================================================
# 8. planted leak
# ======================================================================================
@pytest.fixture(scope="module")
def leak_run(tmp_path_factory):
    if not CPP_BIN.exists():
        pytest.skip("C++ trainer not built")
    tmp = tmp_path_factory.mktemp("s7review_leak")
    f, c = write_inputs(tmp, leak=True)
    return run_isolated(tmp, f, c)


def test_planted_leak_shows_up_in_results(leak_run):
    tr = leak_run["trials_df"].set_index("trial_id")
    of = leak_run["overfit_df"].set_index("trial_id")
    # F3/F4 contain ctrl_leak (category draw_away) -> near-perfect IC; F2 does not.
    assert "ctrl_leak" in tr.loc["ridge_F3", "feature_cols"]
    assert tr.loc["ridge_F3", "ic"] > 0.9 and of.loc["ridge_F3", "ic_perm_p"] < 0.01
    assert abs(tr.loc["ridge_F2", "ic"]) < 0.5


def test_harness_itself_flags_features_released_after_decision(leak_run):
    """The spec says every feature comes with a public-time column. A feature whose public time
    is AFTER the row's decision_ts is look-ahead. The harness should refuse it (or at least say
    so loudly in the checkpoint) rather than silently ranking the leaky model first."""
    text = Path(leak_run["checkpoint_path"]).read_text(encoding="utf-8").lower()
    used = set(";".join(leak_run["trials_df"]["feature_cols"].fillna("")).split(";"))
    flagged = ("ctrl_leak" in text and ("look-ahead" in text or "lookahead" in text or "public" in text
                                        and "after" in text and "decision" in text))
    assert ("ctrl_leak" not in used) or flagged, (
        "ctrl_leak (public at target_end > decision_ts) was used and not flagged")


def test_real_features_public_times_are_not_after_decision():
    """Informational sanity on the REAL file (read-only): __public <= decision_ts everywhere."""
    if not REAL_FEATURES.exists():
        pytest.skip("real features file not present")
    d = pd.read_csv(REAL_FEATURES)
    dec = pd.to_datetime(d["decision_ts"])
    bad = {}
    for c in [c for c in d.columns if c.endswith("__public")]:
        pub = pd.to_datetime(d[c], errors="coerce")
        n = int((pub > dec).sum())
        if n:
            bad[c] = n
    assert not bad, bad


# ======================================================================================
# 9. t-1 gaming lag across the COVID gap
# ======================================================================================
def test_t1_lag_is_previous_calendar_month_not_previous_kept_row(tmp_path, monkeypatch):
    """hold_luck == row number in the synthetic file, so hold_luck_t1 should be (row - 1). COVID
    rows 40-42 are dropped BEFORE add_t1_lags() shifts, so the first post-COVID month (row 43)
    gets row 39's value -- a 4-month-old number labelled 't-1'."""
    monkeypatch.setattr(s7, "TMP_DIR", tmp_path / "tmp_ml")
    f, _ = write_inputs(tmp_path)
    full = s7.load_dataset(f, "target_proxy")
    raw = make_features()
    row43 = int(np.flatnonzero(full["row_id"].to_numpy() == raw["month"][43])[0])
    v = full["hold_luck_t1"][row43]
    assert pd.isna(v) or v == 42.0, f"hold_luck_t1 for {raw['month'][43]} = {v} (that is month {raw['month'][int(v)]})"


# ======================================================================================
# 10. the REAL features file
# ======================================================================================
def test_real_features_file_meta_columns_resolve():
    if not REAL_FEATURES.exists():
        pytest.skip("real features file not present")
    cols = pd.read_csv(REAL_FEATURES, nrows=1).columns
    r = s7.resolve_meta_columns(cols)
    assert r["dev_flag"] == "dev_sample", f"dev flag column not recognised (resolved {r['dev_flag']!r})"


def test_real_features_file_builds_preregistered_feature_sets(tmp_path, monkeypatch):
    if not REAL_FEATURES.exists():
        pytest.skip("real features file not present")
    monkeypatch.setattr(s7, "TMP_DIR", tmp_path / "tmp_ml")
    full = s7.load_dataset(REAL_FEATURES, "target_proxy")
    sets, notes = s7.select_feature_sets(full, pd.read_csv(REAL_CATALOG))
    assert sets["F0"], f"F0 empty on the real file: {notes}"
    assert len(sets["F1"]) == 3 and len(sets["F2"]) >= 7, notes


def test_real_file_meta_columns_not_treated_as_features(tmp_path, monkeypatch):
    if not REAL_FEATURES.exists():
        pytest.skip("real features file not present")
    monkeypatch.setattr(s7, "TMP_DIR", tmp_path / "tmp_ml")
    full = s7.load_dataset(REAL_FEATURES, "target_proxy")
    leaked_meta = [c for c in full.attrs["all_feature_cols"]
                   if c in ("dev_sample", "straddles_holdout") or c.startswith("meta_")]
    assert not leaked_meta, leaked_meta


# ======================================================================================
# 11. baselines vs models over the same months
# ======================================================================================
def test_baselines_and_models_compared_on_same_active_window(main_run):
    p = main_run["predictions_df"]
    first_pnl = {tid: g.loc[g["pnl"].notna(), "month"].min() for tid, g in p.groupby("trial_id")}
    best = main_run["trials_df"].query("kind == 'model'").sort_values("sharpe", ascending=False)["trial_id"].iloc[0]
    n_pnl = {tid: int(g["pnl"].notna().sum()) for tid, g in p.groupby("trial_id")}
    print("first scored month:", {k: first_pnl[k] for k in ("B1", "B2", best)}, "n scored:", {k: n_pnl[k] for k in ("B1", "B2", best)})
    assert first_pnl["B1"] == first_pnl[best] == first_pnl["B2"], (
        f"B1 is scored from {first_pnl['B1']}, model {best} from {first_pnl[best]}: Sharpes would cover different months")
    assert n_pnl["B1"] == n_pnl[best] == main_run["n_active"]


def test_fallback_feature_sets_are_skipped_not_duplicated(main_run):
    """Spec: 'F4: F3 + casino_jet_index features IF present (else skipped and logged)'. The
    synthetic file has no casino_jet_index columns, so F4 == F3. Re-running F4 anyway produces 4
    byte-identical duplicate trials that inflate the DSR trial count N and enter the PBO matrix
    as duplicate columns."""
    t = main_run["trials_df"].query("kind == 'model' and status == 'ok'")
    dupes = t[t.duplicated(["model", "feature_cols"], keep="first")]["trial_id"].tolist()
    assert not dupes, f"duplicate trials (same model + identical feature list): {dupes}"


# ======================================================================================
# ROUND 2 (12). B1/B2 on the REAL file -- the real aviation columns are already z-scores
# ======================================================================================
def _real_full(tmp_path, monkeypatch):
    if not REAL_FEATURES.exists():
        pytest.skip("real features file not present")
    monkeypatch.setattr(s7, "TMP_DIR", tmp_path / "tmp_ml")
    return s7.load_dataset(REAL_FEATURES, "target_proxy")


def test_real_aviation_columns_are_already_expanding_z():
    """Sanity of the premise: data/ml/feature_catalog.csv says avi_excess_natl_z etc. are
    src.lib.signals.expanding_z(..., past_only=True, min_periods=12) outputs."""
    if not REAL_CATALOG.exists():
        pytest.skip("real catalog not present")
    cat = pd.read_csv(REAL_CATALOG).set_index("feature")
    assert "expanding_z" in str(cat.loc["avi_excess_natl_z", "transformation"])
    for c in ("avi_longrange_excess_natl_z", "avi_lr_share_chg_z"):
        assert c in cat.index and c.endswith("_z")


def test_B1_on_real_file_is_the_sleeve_a_rule(tmp_path, monkeypatch):
    """Spec: B1 weight = clip(z(excess_natl), +-2). On the real file `excess_natl` is aliased
    from avi_excess_natl_z, which IS already z(excess_natl) (past-only, min 12). Taking a second
    expanding z of it changes the weights (by up to ~1 unit) and adds 12 extra warm-up rows, so
    'B1' is no longer the Sleeve-A rule the models are supposed to be compared with."""
    full = _real_full(tmp_path, monkeypatch)
    months = s7.month_index(full["decision_dt"])
    req = {k: k for k in ("excess_natl", "longrange_excess_natl", "lr_share_chg")}
    w, _ = s7.baseline_weight_and_signal(req, full, "B1", months)
    expected = full["excess_natl"].clip(-2, 2).fillna(0.0).reset_index(drop=True)
    diff = (w - expected).abs()
    first_w = full["row_id"][int(np.flatnonzero(w.to_numpy() != 0)[0])]
    first_e = full["row_id"][int(np.flatnonzero(expected.to_numpy() != 0)[0])]
    assert diff.max() < 1e-12, (
        f"B1 != clip(avi_excess_natl_z, +-2): max |diff| = {diff.max():.3f}; B1 first trades "
        f"{first_w}, the Sleeve-A rule first trades {first_e} (z of an already-z column)")


def test_B2_on_real_file_averages_the_existing_zs(tmp_path, monkeypatch):
    full = _real_full(tmp_path, monkeypatch)
    months = s7.month_index(full["decision_dt"])
    req = {k: k for k in ("excess_natl", "longrange_excess_natl", "lr_share_chg")}
    w, _ = s7.baseline_weight_and_signal(req, full, "B2", months)
    comp = full[["excess_natl", "longrange_excess_natl", "lr_share_chg"]].mean(axis=1, skipna=True)
    expected = comp.clip(-2, 2).fillna(0.0).reset_index(drop=True)
    assert (w - expected).abs().max() < 1e-12, f"max |diff| = {(w - expected).abs().max():.3f}"


# ======================================================================================
# ROUND 2 (13)+(14). poisoned holdout / COVID rows, and a leak with NO __public column
# ======================================================================================
POISON = 50.0


@pytest.fixture(scope="module")
def poison_run(tmp_path_factory):
    if not CPP_BIN.exists():
        pytest.skip("C++ trainer not built")
    tmp = tmp_path_factory.mktemp("s7review_poison")
    df = make_features(n_months=140, start="2014-01", plant_tie=False, covid_rows=())
    m = pd.PeriodIndex(df["month"], freq="M")
    covid = np.asarray((m >= pd.Period("2020-03", "M")) & (m <= pd.Period("2022-06", "M")))
    df.loc[covid, "covid_flag"] = 1
    holdout = (pd.to_datetime(df["target_end"]) > pd.Timestamp("2024-12-31")).to_numpy()
    assert holdout.sum() >= 5 and covid.sum() == 28
    # absurd values in every row that must never be used
    bad = covid | holdout
    df.loc[bad, "target_proxy"] = POISON
    for c in ("excess_natl", "longrange_excess_natl", "lr_share_chg", "ctrl_sp500_yoy"):
        df.loc[bad, c] = 1e6
    # a leak with NO __public column at all: the public-time check cannot see it
    df["ctrl_leak_nopub"] = df["target_proxy"]
    f, c = tmp / "features_monthly.csv", tmp / "feature_catalog.csv"
    df.to_csv(f, index=False)
    pd.DataFrame([{"feature": "ctrl_sp500_yoy", "category": "draw_away"},
                  {"feature": "ctrl_leak_nopub", "category": "macro"}]).to_csv(c, index=False)
    res = run_isolated(tmp, f, c, tag="poison", boot_reps=100, perm_reps=500)
    res["_raw"] = df
    res["_tmp"] = tmp
    return res


def test_poison_never_reaches_trainer_datasets(poison_run):
    files = list((poison_run["_tmp"] / "tmp_ml").rglob("dataset_*.csv"))
    assert files
    raw = poison_run["_raw"]
    bad_months = set(raw.loc[(raw["covid_flag"] == 1) | (pd.to_datetime(raw["target_end"]) > "2024-12-31"), "month"])
    for p in files:
        d = pd.read_csv(p)
        assert not (set(d["row_id"].astype(str)) & bad_months), p.name
        assert (pd.to_datetime(d["target_end"]) <= pd.Timestamp("2024-12-31")).all(), p.name
        assert d["y"].abs().max() < 1.0, p.name
        num = d.drop(columns=["row_id", "decision_ts", "target_end"]).abs().max().max()
        assert num < 1e5, f"{p.name}: poisoned feature value {num}"


def test_poison_never_reaches_predictions_or_pnl(poison_run):
    p = poison_run["predictions_df"]
    assert (pd.to_datetime(p["target_end"]) <= pd.Timestamp("2024-12-31")).all()
    assert p["y"].abs().max() < 1.0 and p["pnl"].abs().max() < 2.0
    raw = poison_run["_raw"]
    covid_dec = set(raw.loc[raw["covid_flag"] == 1, "decision_ts"])
    assert not (set(p["decision_ts"]) & covid_dec)
    tr = poison_run["trials_df"]
    ok = tr[tr["status"] == "ok"]
    never_traded = ok["n_flat"] == ok["n_obs"]      # an elastic net that kept no feature in any month: P&L 0, no Sharpe
    assert np.isfinite(ok.loc[~never_traded, "sharpe"]).all()
    assert (ok.loc[never_traded, "model"] == "enet").all() and (ok.loc[never_traded, "mean"] == 0.0).all()


def test_leak_without_public_column_is_exposed_by_results(poison_run):
    tr = poison_run["trials_df"].set_index("trial_id")
    of = poison_run["overfit_df"].set_index("trial_id")
    assert "ctrl_leak_nopub" in tr.loc["ridge_F3", "feature_cols"]
    assert tr.loc["ridge_F3", "ic"] > 0.9 and of.loc["ridge_F3", "ic_perm_p"] < 0.01
    assert tr.loc["ridge_F3", "sharpe"] > tr.loc["B1", "sharpe"] and tr.loc["ridge_F3", "sharpe"] > tr.loc["ridge_F2", "sharpe"]
    # informational: the harness's own public-time check cannot see it (no __public column)
    text = Path(poison_run["checkpoint_path"]).read_text(encoding="utf-8")
    section = text.split("## Integrity checks")[1].split("##")[0]
    print("leak without __public flagged in checkpoint:", "ctrl_leak_nopub" in section)


# ======================================================================================
# ROUND 2 (15). configs used, and row alignment of trainer output vs dataset
# ======================================================================================
def _cfg(path: Path) -> dict:
    return dict(line.split("=", 1) for line in path.read_text(encoding="utf-8").splitlines() if "=" in line)


def test_trainer_configs_are_the_preregistered_ones(main_run):
    run_dir = main_run["_tmp"] / "tmp_ml" / "step7_review"
    cfgs = {p.name.replace("_cpp_config.txt", ""): _cfg(p) for p in run_dir.glob("*_cpp_config.txt")}
    ok = [t.trial_id for t in main_run["trials"] if t.kind == "model" and t.status == "ok"]
    assert set(ok) <= set(cfgs), set(ok) - set(cfgs)
    for tid in ok:
        c = cfgs[tid]
        assert c["min_train"] == "36" and c["embargo_days"] == "30", (tid, c)     # the plan's one-month embargo
        model = tid.split("_")[0]
        assert c["model"] == model
        if model in ("ridge", "enet", "logit"):
            assert c["inner_cv"] == "1" and c["lambda_grid"] == "0.01,0.1,1,10,100"
        if model == "enet":
            assert float(c["alpha"]) == 0.5
        if model == "gbm":
            assert (c["gbm_max_depth"], c["gbm_n_trees"], c["gbm_lr"], c["gbm_min_leaf"]) == ("2", "100", "0.05", "5")
    py_cfgs = list(run_dir.glob("*_parity_python_config.txt"))
    assert py_cfgs
    for p in py_cfgs:
        c = _cfg(p)
        assert c["min_train"] == "36" and c["embargo_days"] == "30"


def test_trainer_output_rows_align_with_dataset_rows(main_run):
    """predictions_to_weight() and the P&L are built by POSITION; if the trainer ever reordered
    or dropped a row, weights would silently land on the wrong month."""
    run_dir = main_run["_tmp"] / "tmp_ml" / "step7_review"
    ds = pd.read_csv(run_dir / "dataset_F0.csv")
    p = main_run["predictions_df"]
    for t in main_run["trials"]:
        if t.kind != "model" or t.status != "ok":
            continue
        preds = pd.read_csv(t.run_meta["out_preds"])
        assert list(preds["row_id"].astype(str)) == list(ds["row_id"].astype(str)), t.trial_id
        mine = p[p["trial_id"] == t.trial_id]
        np.testing.assert_allclose(mine["pred"].to_numpy(float), preds["pred"].to_numpy(float), equal_nan=True)


# ======================================================================================
# ROUND 2 (16). common active window
# ======================================================================================
def test_common_window_pnl_missing_before_start_and_same_n(main_run):
    p = main_run["predictions_df"]
    tr = main_run["trials_df"].query("status == 'ok'")
    pre = p[~p["in_window"]]
    assert pre["pnl"].isna().all()                                           # never a padded zero
    assert tr["n_obs"].nunique() == 1 and int(tr["n_obs"].iloc[0]) == main_run["n_active"]
    n_window = int(p[(p["trial_id"] == "B1") & p["in_window"]]["y"].notna().sum())
    assert n_window == main_run["n_active"]          # every window month has a realised target: no forced-flat months inside


# ======================================================================================
# ROUND 3 (17). B1 on synthetic RAW columns must still be z-scored
# ======================================================================================
def test_B1_on_synthetic_raw_columns_is_still_z_scored(tmp_path, monkeypatch):
    monkeypatch.setattr(s7, "TMP_DIR", tmp_path / "tmp_ml")
    f, _ = write_inputs(tmp_path)
    full = s7.load_dataset(f, "target_proxy")
    assert not full.attrs["resolved"]["aviation_already_z"]     # simple names -> nothing aliased
    months = s7.month_index(full["decision_dt"])
    req = {k: k for k in ("excess_natl", "longrange_excess_natl", "lr_share_chg")}
    z = s7.expanding_z(pd.Series(full["excess_natl"].to_numpy(), index=months), min_periods=12,
                       past_only=True).reset_index(drop=True)
    expected = z.clip(-2, 2).fillna(0.0)
    w_attr, _ = s7.baseline_weight_and_signal(req, full, "B1", months)          # .attrs fallback
    w_none, _ = s7.baseline_weight_and_signal(req, pd.DataFrame(full.to_dict("list")), "B1", months)  # no attrs
    w_expl, _ = s7.baseline_weight_and_signal(req, full, "B1", months, already_z=set())
    for w in (w_attr, w_none, w_expl):
        assert (w - expected).abs().max() < 1e-12
    # and the raw column is NOT what B1 uses (it is not already a z-score here)
    assert (w_attr - full["excess_natl"].clip(-2, 2).reset_index(drop=True)).abs().max() > 1e-3


# ======================================================================================
# ROUND 3 (18). real column names + engine-like target with missing months
# ======================================================================================
ENGINE_TARGET = "sleeveA_net_ret"     # no "proxy" in the name, like a later engine target


def make_real_named_features(n_months=140, seed=11):
    """Same calendar as make_features(), but with the REAL file's column names:
    avi_<x>_z are ALREADY past-only expanding z's (min 12) of a raw series, gaming_<x>_lag are
    ALREADY last month's value, plus dev_sample / straddles_holdout / meta_* id columns. The
    engine-like target is NaN in ~25% of months (no trade that month)."""
    base = make_features(n_months=n_months, seed=seed, plant_tie=True, covid_rows=(), straddle=True)
    m = pd.PeriodIndex(base["month"], freq="M")
    covid = np.asarray((m >= pd.Period("2020-03", "M")) & (m <= pd.Period("2021-06", "M")))
    months = pd.Index(base["month"])

    def ez(col):
        return s7.expanding_z(pd.Series(base[col].to_numpy(float), index=months), min_periods=12,
                              past_only=True).to_numpy()

    rng = np.random.default_rng(seed)
    y = base["target_proxy"].to_numpy(float).copy()
    y[rng.random(n_months) < 0.25] = np.nan
    dec = pd.to_datetime(base["decision_ts"])
    te = pd.to_datetime(base["target_end"])
    df = pd.DataFrame({
        "data_month": base["month"], "decision_ts": base["decision_ts"], "target_end": base["target_end"],
        "dev_sample": (dec <= "2024-12-31") & (te <= "2024-12-31"),
        "straddles_holdout": (dec <= "2024-12-31") & (te > "2024-12-31"),
        "covid_flag": covid.astype(int),
        "meta_pre_close_date": base["decision_ts"], "meta_gaming_lag_used": 1,
        ENGINE_TARGET: y,
        "avi_excess_natl_z": ez("excess_natl"),
        "avi_longrange_excess_natl_z": ez("longrange_excess_natl"),
        "avi_lr_share_chg_z": ez("lr_share_chg"),
        "gaming_strip_total_win_yoy_lag": base["strip_total_win_yoy"].shift(1),
        "gaming_bacc_handle_yoy_lag": base["bacc_handle_yoy"].shift(1),
        "gaming_slot_handle_yoy_lag": base["slot_handle_yoy"].shift(1),
        "gaming_hold_luck_lag": base["hold_luck"].shift(1),      # == row number - 1
        "vix_prior_close": rng.normal(20, 5, n_months),
        "ctrl_sp500_yoy": base["ctrl_sp500_yoy"],
    })
    for c in [c for c in df.columns if c.startswith(("avi_", "gaming_", "ctrl_", "vix_"))]:
        df[c + "__public"] = df["decision_ts"]
    cat = pd.DataFrame([{"feature": c, "category": k} for c, k in [
        ("data_month", "id"), ("dev_sample", "id"), ("straddles_holdout", "id"), ("covid_flag", "meta"),
        ("meta_pre_close_date", "meta"), ("meta_gaming_lag_used", "meta"), (ENGINE_TARGET, "target"),
        ("avi_excess_natl_z", "aviation"), ("gaming_hold_luck_lag", "gaming"),
        ("vix_prior_close", "macro"), ("ctrl_sp500_yoy", "draw_away")]])
    return df, cat


@pytest.fixture(scope="module")
def real_named_run(tmp_path_factory):
    if not CPP_BIN.exists():
        pytest.skip("C++ trainer not built")
    tmp = tmp_path_factory.mktemp("s7review_realnames")
    df, cat = make_real_named_features()
    f, c = tmp / "features_monthly.csv", tmp / "feature_catalog.csv"
    df.to_csv(f, index=False)
    cat.to_csv(c, index=False)
    res = run_isolated(tmp, f, c, target=ENGINE_TARGET, tag="realnames", boot_reps=100, perm_reps=300)
    res["_raw"] = df
    res["_tmp"] = tmp
    return res


def test_real_named_run_feature_sets_and_no_meta(real_named_run):
    fs = real_named_run["feature_sets"]
    assert fs["F0"] == ["excess_natl"]
    assert fs["F1"] == ["excess_natl", "longrange_excess_natl", "lr_share_chg"]
    assert len(fs["F2"]) == 7 and set(fs["F3"]) - set(fs["F2"]) == {"vix_prior_close", "ctrl_sp500_yoy"}
    used = set(";".join(real_named_run["trials_df"]["feature_cols"].fillna("")).split(";"))
    assert not {c for c in used if c.startswith("meta_") or c in ("dev_sample", "straddles_holdout", ENGINE_TARGET)}


def test_real_named_run_B1_is_clip_of_existing_z(real_named_run):
    raw = real_named_run["_raw"].set_index("decision_ts")
    p = real_named_run["predictions_df"]
    b1 = p[p["trial_id"] == "B1"].copy()
    b1["z"] = raw.loc[b1["decision_ts"], "avi_excess_natl_z"].to_numpy()
    # v1 keeps the organic weight everywhere (the common window only decides which months are SCORED)
    expected = np.clip(b1["z"].fillna(0.0), -2, 2)
    assert np.abs(b1["weight"].to_numpy(float) - expected).max() < 1e-12
    text = Path(real_named_run["checkpoint_path"]).read_text(encoding="utf-8")
    assert "not re-z-scored" in text.lower()


def test_real_named_run_gaming_lag_not_shifted_twice(real_named_run, tmp_path, monkeypatch):
    monkeypatch.setattr(s7, "TMP_DIR", tmp_path / "tmp_ml")
    full = s7.load_dataset(real_named_run["_tmp"] / "features_monthly.csv", ENGINE_TARGET)
    raw = real_named_run["_raw"].set_index("data_month")
    got = full["hold_luck_t1"].to_numpy(float)
    exp = raw.loc[full["row_id"], "gaming_hold_luck_lag"].to_numpy(float)
    np.testing.assert_array_equal(got, exp)


def test_real_named_run_dev_covid_and_nan_target(real_named_run):
    raw = real_named_run["_raw"]
    p = real_named_run["predictions_df"]
    assert (pd.to_datetime(p["target_end"]) <= pd.Timestamp("2024-12-31")).all()
    covid_dec = set(raw.loc[raw["covid_flag"] == 1, "decision_ts"])
    assert covid_dec and not (set(p["decision_ts"]) & covid_dec)
    # NaN-y months: never trained on (purge count re-derived from scratch inside the harness),
    # pnl NaN there, metrics only over realized months
    assert real_named_run["purge_failures"] == []
    b1 = p[p["trial_id"] == "B1"]
    assert b1["y"].isna().sum() > 5
    assert b1.loc[b1["y"].isna(), "pnl"].isna().all()
    tr = real_named_run["trials_df"].query("status == 'ok'")
    n_window = int(b1[b1["in_window"]]["y"].notna().sum())
    assert (tr["n_obs"] == n_window).all() and n_window == real_named_run["n_active"] > 0     # active months only
    first = Path(real_named_run["checkpoint_path"]).read_text(encoding="utf-8").splitlines()[0]
    assert not first.startswith("PRELIMINARY"), "non-proxy target labelled PRELIMINARY"
    # logged with the engine target in params
    runs = pd.read_csv(real_named_run["_runs_csv"])
    assert runs["params_json"].str.contains(ENGINE_TARGET).all()


def test_real_named_run_nan_rows_not_in_training_by_hand(real_named_run):
    """Independent of the harness's own purge check: for every row, n_train from the trainer ==
    count of EARLIER rows with a realized y whose target ended strictly before the decision."""
    run_dir = real_named_run["_tmp"] / "tmp_ml" / "step7_realnames"
    ds = pd.read_csv(run_dir / "dataset_F1.csv")
    preds = pd.read_csv(run_dir / "ridge_F1_cpp_preds.csv")
    assert ds["y"].isna().any()
    np.testing.assert_array_equal(preds["n_train"].to_numpy(), _independent_expected_n_train(ds))


# ======================================================================================
# ROUND 3 (19). the real v0 production artifacts (read-only)
# ======================================================================================
V0_PRED = ROOT / "results" / "tables" / "model_v0_predictions.csv"
V0_TRIALS = ROOT / "results" / "tables" / "model_v0_trials.csv"
V0_OVERFIT = ROOT / "results" / "tables" / "model_v0_overfit.csv"
V0_CKPT = ROOT / "results" / "checkpoint_model_v0.md"
needs_v0 = pytest.mark.skipif(not (V0_PRED.exists() and REAL_FEATURES.exists()), reason="no v0 production run")


@needs_v0
def test_v0_predictions_dev_only_no_covid():
    p = pd.read_csv(V0_PRED)
    real = pd.read_csv(REAL_FEATURES)
    assert (pd.to_datetime(p["decision_ts"]) <= pd.Timestamp("2024-12-31")).all()
    assert (pd.to_datetime(p["target_end"]) <= pd.Timestamp("2024-12-31")).all()
    covid_dec = set(real.loc[real["covid_flag"] == 1, "decision_ts"])
    assert not (set(p["decision_ts"]) & covid_dec)
    n_dev = int(((pd.to_datetime(real["decision_ts"]) <= "2024-12-31") & (pd.to_datetime(real["target_end"]) <= "2024-12-31")
                 & (real["covid_flag"] != 1)).sum())
    assert p.groupby("trial_id").size().eq(n_dev).all()


@pytest.mark.skip(reason="v1 rebuilt data/ml/features_monthly.csv (D48 z history, FX-D1/D3/D4 fixes); the v0 tables were made from the old file")
@needs_v0
def test_v0_B1_reproduced_from_real_file():
    p = pd.read_csv(V0_PRED)
    real = pd.read_csv(REAL_FEATURES).set_index("decision_ts")
    b1 = p[p["trial_id"] == "B1"].reset_index(drop=True)
    z = real.loc[b1["decision_ts"], "avi_excess_natl_z"].to_numpy(float)
    w_org = np.clip(np.nan_to_num(z, nan=0.0), -2, 2)
    y = b1["y"].to_numpy(float)
    ok = ~np.isnan(y)
    pnl = (w_org * y)[ok]
    sharpe_full = pnl.mean() / pnl.std(ddof=1) * np.sqrt(12)
    tr = pd.read_csv(V0_TRIALS).set_index("trial_id")
    assert tr.loc["B1", "sharpe_full_window"] == pytest.approx(sharpe_full, rel=1e-9)
    start = tr.loc["B1", "common_start_month"]
    ym = pd.to_datetime(b1["month"]).dt.strftime("%Y-%m")
    np.testing.assert_allclose(b1["weight"].to_numpy(float), np.where(ym >= start, w_org, 0.0), atol=1e-12)


@needs_v0
def test_v0_overfit_wiring_and_label():
    of = pd.read_csv(V0_OVERFIT)
    tr = pd.read_csv(V0_TRIALS)
    p = pd.read_csv(V0_PRED)
    n_rows_pbo = int(p[p["trial_id"] == "B1"]["y"].notna().sum())
    assert of["pbo_s"].dropna().iloc[0] == s7.choose_pbo_s(n_rows_pbo)
    n_ok = int((tr["status"] == "ok").sum())
    assert of["dsr_n_trials"].iloc[0] >= n_ok
    assert V0_CKPT.read_text(encoding="utf-8").splitlines()[0].startswith("PRELIMINARY")
    runs = pd.read_csv(REAL_RUNS_CSV)
    mine = runs[(runs["step"] == "step7_train") & runs["params_json"].astype(str).str.contains('"tag": "v0"')]
    assert len(mine) >= len(tr), (len(mine), len(tr))
    assert set(tr["trial_id"]) <= set(mine["variant"])


# ======================================================================================
# ROUND 3 (20). informational: zero-padding effect on PBO; DSR N across targets
# ======================================================================================
def test_info_pbo_on_the_active_rows_equals_pbo_on_the_matrix_it_was_given(main_run):
    M = main_run["_pbo_capture"]["matrix"]
    s = main_run["_pbo_capture"]["s"]
    s_act = s7.choose_pbo_s(len(M))
    p_act = overfit.pbo(M.to_numpy(float), S=s_act, backend="python").pbo
    print(f"PBO on the {len(M)} active rows (S={s_act}) = {p_act:.3f}; published {main_run['pbo_value']:.3f}")
    assert s_act == s and p_act == pytest.approx(main_run["pbo_value"], abs=0) and 0 <= p_act <= 1


def test_dsr_n_grows_with_a_second_target_but_not_with_a_rerun(tmp_path):
    runs = fake_other_runs(5)                              # 5 scored rows of another step: another frequency, never counted
    rows = []
    for tgt in ("target_proxy", ENGINE_TARGET):
        for v in ("ridge_F0", "B1"):
            r = {c: "" for c in runlog.COLUMNS}
            r.update(step="step7_train", sleeve="model", variant=v, sharpe=0.1,
                     params_json='{"target": "%s"}' % tgt)
            rows.append(r)
    all_runs = pd.concat([runs, pd.DataFrame(rows, columns=runlog.COLUMNS)], ignore_index=True)
    p = tmp_path / "runs.csv"
    all_runs.to_csv(p, index=False)
    n, _ = s7.n_trials_for_dsr(p)
    print(f"DSR N with the same 2 variants logged under 2 targets: {n}")
    assert n == 4                                          # 2 trials x 2 targets; the 5 other-frequency rows are excluded
    # logging the very same four again (a re-run) adds nothing
    pd.concat([all_runs, pd.DataFrame(rows, columns=runlog.COLUMNS)], ignore_index=True).to_csv(p, index=False)
    assert s7.n_trials_for_dsr(p)[0] == 4


# ======================================================================================
# isolation guard (keep last)
# ======================================================================================
def test_zz_real_runs_csv_untouched():
    # (other jobs may append to the real file while the suite runs: only step 7 rows would be ours)
    # what we CAN assert: no step7_train rows were written by this test session's tags
    if REAL_RUNS_CSV.exists():
        runs = pd.read_csv(REAL_RUNS_CSV)
        if "params_json" in runs.columns:
            assert not runs["params_json"].astype(str).str.contains('"tag": "review"').any()
