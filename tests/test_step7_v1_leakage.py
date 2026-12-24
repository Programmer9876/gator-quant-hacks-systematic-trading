"""
test_step7_v1_leakage.py -- leakage canaries for model v1, run against the REAL trainers (C++ and Python
reference) on SYNTHETIC trade tables / datasets.

The rule being defended (notes/ML_SPEC.md section 2, plus the plan's one-month embargo): a row may be used to
train the prediction for row i only if its target is realised BEFORE row i's decision date, i.e.
    y_j observed AND day(target_end_j) + embargo_days < day(decision_ts_i)        (strict '<', embargo 30)
and a row's target_end must be the LATER of the features file's date and the engine trade's real exit day.

Checks, each against independent code (plain pandas dates), not the trainer's or the harness's own helper:
  * n_train of both backends equals an independent recount, with and without the embargo;
  * a ridge prediction re-derived by hand from exactly the eligible rows matches;
  * "poisoned future": giving every not-yet-realised row an absurd target changes no earlier prediction;
  * "poisoned embargo": rows realised before the decision but inside the embargo cannot move the prediction
    (and DO move it when the embargo is switched off -- the control that proves the poison bites);
  * the engine's later exit day wins over the features file's target_end; an engine entry before the
    decision day is refused.

Run: python -m pytest -q tests/test_step7_v1_leakage.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import src.step7_train as s7
from src.config import ROOT
from tests.test_step7_support import make_world

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")

CPP_BIN = ROOT / "cpp" / "ml_trainer" / "build" / "ml_trainer.exe"
BACKENDS = [pytest.param("cpp", marks=pytest.mark.skipif(not CPP_BIN.exists(), reason="C++ trainer binary not built")),
            "python"]
RIDGE = dict(model="ridge", inner_cv=0, min_train=10, **{"lambda": 1.0})
FEATS = ["excess_natl", "longrange_excess_natl"]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return make_world(tmp_path_factory.mktemp("leak_world"), end="2023-12")


@pytest.fixture(scope="module")
def full(world, tmp_path_factory):
    old = s7.TMP_DIR
    s7.TMP_DIR = tmp_path_factory.mktemp("leak_tmp") / "ml"
    try:
        tg = s7.load_engine_targets("A", tables_dir=world.tables_dir)
        f = s7.load_dataset(world.features_csv, s7.ENGINE_NET, targets=tg)
    finally:
        s7.TMP_DIR = old
    return f


def _dataset(full, tmp_path, name, mutate=None, n_rows=None):
    """Writes a trainer dataset (the sample, two features); `mutate(df)` edits the frame first."""
    sub = full.copy() if n_rows is None else full.iloc[:n_rows].copy()
    if mutate is not None:
        mutate(sub)
    ds = s7.write_feature_set_dataset(sub, full.attrs["resolved"], s7.ENGINE_NET, FEATS, tmp_path, name)
    return sub, ds.attrs["dataset_csv"]


def _independent_n_train(sub, embargo):
    dec = pd.to_datetime(sub["decision_ts"]).to_numpy()
    te = pd.to_datetime(sub["target_end"]).to_numpy()
    ok = sub["y"].notna().to_numpy()
    lag = np.timedelta64(embargo, "D")
    return np.array([int((ok & (te + lag < d)).sum()) for d in dec])


def _by_hand_ridge(sub, i, embargo, lam=1.0):
    """The ML_SPEC ridge prediction for row i from exactly the eligible rows (standardise on them, lambda=1)."""
    dec = pd.to_datetime(sub["decision_ts"]).to_numpy()
    te = pd.to_datetime(sub["target_end"]).to_numpy()
    train = np.flatnonzero(sub["y"].notna().to_numpy() & (te + np.timedelta64(embargo, "D") < dec[i]))
    X = sub.iloc[train][FEATS].to_numpy(float)
    y = sub.iloc[train]["y"].to_numpy(float)
    mu, sd = np.nanmean(X, axis=0), np.nanstd(X, axis=0)
    Xs = np.where(np.isfinite(X), (X - mu) / sd, 0.0)
    n = len(y)
    b = np.linalg.solve(Xs.T @ Xs / n + lam * np.eye(len(FEATS)), Xs.T @ (y - y.mean()) / n)
    xt = np.where(np.isfinite(sub.iloc[i][FEATS].to_numpy(float)), (sub.iloc[i][FEATS].to_numpy(float) - mu) / sd, 0.0)
    return y.mean() + xt @ b


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("embargo", [0, 30])
def test_training_set_is_exactly_the_rows_realised_before_the_decision_plus_the_embargo(full, tmp_path, backend, embargo):
    sub, csv = _dataset(full, tmp_path, f"nt_{embargo}")
    preds, _, _ = s7.run_walkforward(csv, {**RIDGE, "embargo_days": embargo}, tmp_path, f"nt_{embargo}", backend)
    np.testing.assert_array_equal(preds["n_train"].to_numpy(), _independent_n_train(sub, embargo))
    ok, mism = s7.verify_purge(preds, s7.expected_n_train_array(sub["decision_dt"], sub["target_end_dt"], sub["y"], embargo_days=embargo))
    assert ok and mism == 0
    # a prediction re-derived by hand from exactly those rows agrees with the trainer
    i = int(np.flatnonzero(preds["status"].to_numpy() == "ok")[-1])
    assert preds["pred"][i] == pytest.approx(_by_hand_ridge(sub, i, embargo), abs=1e-9)


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_one_month_embargo_removes_training_rows_the_plain_purge_would_keep(full, tmp_path, backend):
    sub, csv0 = _dataset(full, tmp_path, "emb0")
    p0, _, _ = s7.run_walkforward(csv0, {**RIDGE, "embargo_days": 0}, tmp_path, "emb0", backend)
    p30, _, _ = s7.run_walkforward(csv0, {**RIDGE, "embargo_days": 30}, tmp_path, "emb30", backend)
    assert (p30["n_train"] <= p0["n_train"]).all() and (p30["n_train"] < p0["n_train"]).any()
    # in this sample the previous month's target ends ~24 days before the next decision: the embargo
    # takes away exactly that most recent row wherever one exists
    both = p0["n_train"] > 0
    assert (p0.loc[both, "n_train"] - p30.loc[both, "n_train"]).between(0, 2).all()
    assert (p0["pred"] != p30["pred"]).any()


@pytest.mark.parametrize("backend", BACKENDS)
def test_poisoned_future_changes_no_earlier_prediction(full, tmp_path, backend):
    """Every row from index k on gets an absurd target and absurd features; the predictions of rows < k must be
    bit-for-bit what they were (none of those rows was realised at an earlier decision)."""
    k = 55

    def poison(df):
        df.loc[df.index[k:], "y"] = 1e6
        for c in FEATS:
            df.loc[df.index[k:], c] = 1e6

    sub, clean_csv = _dataset(full, tmp_path, "clean")
    _, dirty_csv = _dataset(full, tmp_path, "dirty", mutate=poison)
    a, _, _ = s7.run_walkforward(clean_csv, {**RIDGE, "embargo_days": 30}, tmp_path, "clean", backend)
    b, _, _ = s7.run_walkforward(dirty_csv, {**RIDGE, "embargo_days": 30}, tmp_path, "dirty", backend)
    pd.testing.assert_frame_equal(a.iloc[:k].reset_index(drop=True), b.iloc[:k].reset_index(drop=True))
    assert (a["pred"].iloc[k:].to_numpy() != b["pred"].iloc[k:].to_numpy()).any()      # the poison does bite later rows


@pytest.mark.parametrize("backend", BACKENDS)
def test_rows_inside_the_embargo_cannot_move_a_prediction_but_can_without_it(full, tmp_path, backend):
    sub, _ = _dataset(full, tmp_path, "scan")
    dec = pd.to_datetime(sub["decision_ts"]).to_numpy()
    te = pd.to_datetime(sub["target_end"]).to_numpy()
    lag = np.timedelta64(30, "D")
    # the last predictable row i that has a row j realised before its decision but inside the 30-day embargo
    i = next(r for r in range(len(sub) - 1, 40, -1)
             if sub["y"].iloc[r - 1] == sub["y"].iloc[r - 1] and te[r - 1] < dec[r] <= te[r - 1] + lag)
    inside = [j for j in range(i) if np.isfinite(sub["y"].iloc[j]) and te[j] < dec[i] <= te[j] + lag]
    assert inside, "the synthetic calendar must have a row inside the embargo"

    def poison(df):
        df.loc[df.index[inside], "y"] = 1e6

    _, clean_csv = _dataset(full, tmp_path, "e_clean")
    _, dirty_csv = _dataset(full, tmp_path, "e_dirty", mutate=poison)
    a30, _, _ = s7.run_walkforward(clean_csv, {**RIDGE, "embargo_days": 30}, tmp_path, "a30", backend)
    b30, _, _ = s7.run_walkforward(dirty_csv, {**RIDGE, "embargo_days": 30}, tmp_path, "b30", backend)
    a0, _, _ = s7.run_walkforward(clean_csv, {**RIDGE, "embargo_days": 0}, tmp_path, "a0", backend)
    b0, _, _ = s7.run_walkforward(dirty_csv, {**RIDGE, "embargo_days": 0}, tmp_path, "b0", backend)
    assert a30["pred"][i] == b30["pred"][i]                       # embargo on: untouched
    assert a0["pred"][i] != b0["pred"][i]                         # control: embargo off, the poisoned row leaks in


# ----------------------------------------------------------------------------------------------
# the row's exit day: the later of the features' target_end and the engine trade's d1; entry never before the decision
# ----------------------------------------------------------------------------------------------
def _tables_with(world, tmp_path, month, d0_shift=0, d1_shift=0):
    d = tmp_path / "tables"
    d.mkdir(exist_ok=True)
    for name in ("trades_A.csv", "trades_A_net.csv"):
        t = pd.read_csv(world.tables_dir / name)
        i = t.index[t["signal_month"] == month][0]
        t.loc[i, "d1"] = str((pd.Timestamp(t.loc[i, "d1"]) + pd.Timedelta(days=d1_shift)).date())
        t.loc[i, "d0"] = str((pd.Timestamp(t.loc[i, "d0"]) + pd.Timedelta(days=d0_shift)).date())
        t.to_csv(d / name, index=False)
    return d


def test_the_engines_later_exit_day_replaces_the_features_target_end_for_the_purge(world, tmp_path, monkeypatch):
    monkeypatch.setattr(s7, "TMP_DIR", tmp_path / "ml")
    month = "2018-03"
    d = _tables_with(world, tmp_path, month, d1_shift=40)                       # the trade really ended 40 days later
    tg = s7.load_engine_targets("A", tables_dir=d)
    f = s7.load_dataset(world.features_csv, s7.ENGINE_NET, targets=tg)
    raw = pd.read_csv(world.features_csv).set_index("data_month")
    row = f[f["row_id"] == month].iloc[0]
    assert pd.Timestamp(row["target_end"]) == pd.Timestamp(raw.loc[month, "target_end"]) + pd.Timedelta(days=40)
    assert f.attrs["resolved"]["engine_alignment"]["n_exit_later"] == 1
    assert f.attrs["resolved"]["engine_alignment"]["max_exit_later_days"] == 40
    # the next rows therefore train WITHOUT that month for longer: independent recount from the raw files
    plain = f.copy()
    plain["target_end_dt"] = pd.to_datetime(plain["row_id"].map(raw["target_end"]))
    late = s7.expected_n_train_array(f["decision_dt"], f["target_end_dt"], f["y"])
    early = s7.expected_n_train_array(plain["decision_dt"], plain["target_end_dt"], plain["y"])
    assert (late <= early).all() and (late < early).any()


def test_an_engine_entry_before_the_features_decision_day_is_refused(world, tmp_path, monkeypatch):
    monkeypatch.setattr(s7, "TMP_DIR", tmp_path / "ml")
    d = _tables_with(world, tmp_path, "2018-03", d0_shift=-3)              # the trade "entered" 3 days before the info was public
    tg = s7.load_engine_targets("A", tables_dir=d)
    with pytest.raises(ValueError, match="before the features' decision day"):
        s7.load_dataset(world.features_csv, s7.ENGINE_NET, targets=tg)


def test_leakage_audit_reports_slack_and_the_strict_inequality():
    dec = pd.to_datetime(["2020-01-20", "2020-02-20", "2020-03-20", "2020-04-20"])
    end = pd.to_datetime(["2020-01-27", "2020-02-27", "2020-03-27", "2020-04-27"])
    y = [0.1, 0.2, 0.3, 0.4]
    used = lambda embargo, d=dec, e=end, v=y: s7.expected_n_train_array(d, e, v, embargo_days=embargo)          # noqa: E731
    a = s7.leakage_audit(dec, end, y, used(0), min_train=1)
    assert a["n_violations"] == 0 and a["n_predictions"] == 3
    # slack = decision day minus the latest training exit day: the smallest is Mar 20 - Feb 27 = 22 days
    assert a["min_slack_days"] == min((dec[1] - end[0]).days, (dec[2] - end[1]).days, (dec[3] - end[2]).days) == 22
    b = s7.leakage_audit(dec, end, y, used(30), min_train=1)
    assert b["n_predictions"] == 2                                          # the first predictable row moves two months later
    assert b["min_slack_days"] == (dec[2] - end[0]).days == 53
    # strict '<': a target that ends the day BEFORE the decision is usable (slack 1) ...
    dec, end, y = pd.to_datetime(["2020-02-01", "2020-03-01"]), pd.to_datetime(["2020-02-29", "2020-03-10"]), [1.0, 2.0]
    c = s7.leakage_audit(dec, end, y, used(0, dec, end, y), min_train=1)
    assert c["n_predictions"] == 1 and c["min_slack_days"] == 1 and c["n_violations"] == 0
    # ... but one that ends ON the decision day is not
    end = pd.to_datetime(["2020-03-01", "2020-03-10"])
    d = s7.leakage_audit(dec, end, y, used(0, dec, end, y), min_train=1)
    assert d["n_predictions"] == 0


def test_leakage_audit_finds_a_trainer_that_used_targets_from_the_future():
    """The audit once picked the training rows with the purge rule and then asked whether they obey it: never a violation."""
    dec = pd.date_range("2015-01-20", periods=60, freq="MS") + pd.Timedelta(days=19)
    end = dec + pd.Timedelta(days=9)
    y = np.linspace(-0.1, 0.1, 60)
    honest = s7.expected_n_train_array(dec, end, y, embargo_days=0)
    assert s7.leakage_audit(dec, end, y, honest)["n_violations"] == 0
    for days_ahead in (12, 45, 300):                                        # the trainer also takes targets that end after the decision
        leaky = s7.expected_n_train_array(dec, end, y, embargo_days=-days_ahead)
        found = s7.leakage_audit(dec, end, y, leaky)
        assert found["n_violations"] == found["n_predictions"] > 20 and found["min_slack_days"] < 1
    one = honest.copy()
    one[50] += 1                                                            # its own target, in one row
    assert s7.leakage_audit(dec, end, y, one) == {**s7.leakage_audit(dec, end, y, honest), "n_violations": 1, "min_slack_days": -9}
    assert s7.leakage_audit(dec, end, y, np.full(60, 61))["n_violations"] == 60       # more training rows than there are targets
