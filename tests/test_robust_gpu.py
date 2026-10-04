"""
Tests for src/lib/robust_gpu.py (decision D62): stationary bootstrap metrics, Hansen SPA test, PBO.  All data synthetic.

What is checked
  * GPU and CPU give the same numbers for the same seed (atol 1e-9) for boot_metrics (with lots) and spa_test
  * stationary indices: right mean block length, in range, a replication does not depend on n_reps
  * SPA under a null (50 iid zero-mean configs, 200 simulated datasets): rejects at 5% about 5% of the time
  * SPA with ONE planted config (daily Sharpe 0.15) among 50 nulls: rejects in at least 80% of datasets
  * the 90% bootstrap interval of the mean covers the true mean about 90% of the time for an AR(1) series
  * PBO of pure-noise configs is near 0.5
  * boot_metrics point values agree with an independent recomputation; lots are resampled by exit day
"""
import src  # noqa: F401  (always first: puts this process under the memory cap)

import numpy as np
import pandas as pd
import pytest

from src.lib import robust_gpu as rg
from src.lib import sweep as _sw

HAS_GPU = _sw._gpu() is not None
needs_gpu = pytest.mark.skipif(not HAS_GPU, reason="no working CuPy / CUDA device")


def _panel(T=400, N=12, seed=1):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((T, N)) * 100.0 + rng.uniform(-5, 15, N)
    return X


def _lots(T, N, seed=2):
    rng = np.random.default_rng(seed)
    out = {}
    for j in range(N):
        m = 150
        out[j] = pd.DataFrame({"pnl": rng.standard_normal(m) * 50 + 3, "notional": rng.uniform(5e3, 2e4, m),
                               "exit_day": rng.integers(0, T, m)})
    return out


# ----------------------------------------------------------------------------------------------------------
# indices
# ----------------------------------------------------------------------------------------------------------
def test_stationary_indices_mean_block_and_range():
    T, mb = 2000, 10
    idx = rg.stationary_indices(T, mb, 400, seed=3)
    assert idx.shape == (400, T)
    assert idx.min() >= 0 and idx.max() < T
    # a block continues when the next index is previous + 1 (circular); a restart is a fresh uniform draw (which
    # equals prev+1 by chance with probability 1/T), so blocks per replication ~ 1 + (T-1)/mb
    cont = (idx[:, 1:] == (idx[:, :-1] + 1) % T)
    p_cont = cont.mean()
    p_theory = (1 - 1 / mb) + (1 / mb) * (1 / T)
    assert abs(p_cont - p_theory) < 0.004
    mean_len = 1.0 / (1.0 - p_cont)
    assert abs(mean_len - mb) / mb < 0.05


def test_stationary_indices_do_not_depend_on_n_reps():
    a = rg.stationary_indices(300, 10, 260, seed=5)
    b = rg.stationary_indices(300, 10, 600, seed=5)
    assert np.array_equal(a, b[:260])
    c = rg.stationary_indices(300, 10, 260, seed=6)
    assert not np.array_equal(a, c)


def test_mean_block_one_is_iid_bootstrap():
    idx = rg.stationary_indices(500, 1, 100, seed=1)
    cont = (idx[:, 1:] == (idx[:, :-1] + 1) % 500).mean()
    assert cont < 0.01


# ----------------------------------------------------------------------------------------------------------
# boot_metrics correctness
# ----------------------------------------------------------------------------------------------------------
def test_boot_metrics_point_values_and_intervals_cpu():
    T, N = 300, 5
    X = _panel(T, N)
    lots = _lots(T, N)
    m = rg.boot_metrics(X, lots, n_reps=300, seed=4, backend="cpu")
    assert list(m.index) == [f"c{j:03d}" for j in range(N)]
    # point values recomputed independently
    for j in range(N):
        x = X[:, j]
        assert m["mean_pnl"].iloc[j] == pytest.approx(x.mean())
        assert m["sharpe"].iloc[j] == pytest.approx(x.mean() / x.std(ddof=1) * np.sqrt(252))
        c = np.cumsum(x)
        peak = np.maximum(np.maximum.accumulate(c), 0)
        assert m["max_dd"].iloc[j] == pytest.approx((c - peak).min())
        L = lots[j]
        assert m["expectancy_bps"].iloc[j] == pytest.approx(L.pnl.sum() / L.notional.sum() * 1e4)
        assert m["profit_factor"].iloc[j] == pytest.approx(L.pnl[L.pnl > 0].sum() / -L.pnl[L.pnl < 0].sum())
    for k in ("mean_pnl", "sharpe", "max_dd", "expectancy_bps", "profit_factor"):
        assert (m[k + "_lo"] <= m[k + "_hi"]).all()
    assert (m["max_dd"] <= 0).all() and (m["max_dd_hi"] <= 0).all()


def test_boot_metrics_replication_matches_manual_resample():
    """One replication, recomputed by hand from the same indices (also checks the lots are resampled by exit day)."""
    T, N = 120, 3
    X = _panel(T, N, seed=9)
    lots = _lots(T, N, seed=10)
    idx = rg.stationary_indices(T, 10, 1, seed=11)[0]
    m = rg.boot_metrics(X, lots, n_reps=1, seed=11, backend="cpu", ci=(0.5, 0.5))
    for j in range(N):
        x = X[idx, j]
        assert m["mean_pnl_lo"].iloc[j] == pytest.approx(x.mean())
        assert m["sharpe_lo"].iloc[j] == pytest.approx(x.mean() / x.std(ddof=1) * np.sqrt(252))
        c = np.cumsum(x)
        assert m["max_dd_lo"].iloc[j] == pytest.approx((c - np.maximum(np.maximum.accumulate(c), 0)).min())
        L = lots[j]
        pnl_d = np.bincount(L.exit_day, weights=L.pnl, minlength=T)
        not_d = np.bincount(L.exit_day, weights=L.notional, minlength=T)
        win_d = np.bincount(L.exit_day, weights=L.pnl.clip(lower=0), minlength=T)
        los_d = np.bincount(L.exit_day, weights=(-L.pnl).clip(lower=0), minlength=T)
        assert m["expectancy_bps_lo"].iloc[j] == pytest.approx(pnl_d[idx].sum() / not_d[idx].sum() * 1e4)
        assert m["profit_factor_lo"].iloc[j] == pytest.approx(win_d[idx].sum() / los_d[idx].sum())


def test_boot_metrics_dates_and_chunking_do_not_change_numbers():
    T, N = 260, 4
    days = pd.bdate_range("2020-01-01", periods=T)
    df = pd.DataFrame(_panel(T, N, seed=3), index=days, columns=list("ABCD"))
    lots = {"A": pd.DataFrame({"pnl": [10.0, -4.0, 7.0], "notional": [1e3, 1e3, 2e3],
                               "exit_date": [days[3], days[50], days[50]]})}
    a = rg.boot_metrics(df, lots, n_reps=400, seed=2, backend="cpu", budget_bytes=10_000_000)
    b = rg.boot_metrics(df, lots, n_reps=400, seed=2, backend="cpu", budget_bytes=300_000)   # tiny chunks
    pd.testing.assert_frame_equal(a, b, atol=1e-9, rtol=1e-9)
    assert np.isnan(a.loc["B", "expectancy_bps"]) and np.isfinite(a.loc["A", "expectancy_bps"])


# ----------------------------------------------------------------------------------------------------------
# GPU parity
# ----------------------------------------------------------------------------------------------------------
@needs_gpu
def test_gpu_cpu_parity_boot_metrics():
    T, N = 350, 9
    X = _panel(T, N, seed=21) / 100.0
    lots = _lots(T, N, seed=22)
    a = rg.boot_metrics(X, lots, n_reps=700, seed=8, backend="cpu")
    b = rg.boot_metrics(X, lots, n_reps=700, seed=8, backend="gpu", budget_bytes=2_000_000)   # several GPU chunks
    assert a.attrs["backend"] == "cpu" and b.attrs["backend"] == "gpu"
    np.testing.assert_allclose(a.to_numpy(float), b.to_numpy(float), atol=1e-9, rtol=1e-9, equal_nan=True)


@needs_gpu
def test_gpu_cpu_parity_spa():
    X = _panel(400, 30, seed=31) / 100.0
    bench = np.random.default_rng(32).standard_normal(400) / 100.0
    for b in ("zero", bench):
        r_cpu = rg.spa_test(X, b, n_reps=1000, seed=3, backend="cpu")
        r_gpu = rg.spa_test(X, b, n_reps=1000, seed=3, backend="gpu")
        for k in ("t_spa", "p_consistent", "p_lower", "p_upper"):
            assert getattr(r_cpu, k) == pytest.approx(getattr(r_gpu, k), abs=1e-9)
        assert r_cpu.best_index == r_gpu.best_index
        np.testing.assert_allclose(r_cpu.detail[["dbar", "omega", "t_stat"]].to_numpy(),
                                   r_gpu.detail[["dbar", "omega", "t_stat"]].to_numpy(), atol=1e-9, rtol=1e-9)


@needs_gpu
def test_gpu_oom_retry_gives_same_numbers(monkeypatch):
    """A fake out-of-memory on the first large chunk halves the chunk and redoes the same replications."""
    X = _panel(200, 6, seed=41) / 100.0
    ref = rg.boot_metrics(X, n_reps=200, seed=1, backend="gpu", budget_bytes=50_000_000)
    calls = {"n": 0}
    cp = _sw._gpu()
    orig = cp.take

    def flaky(a, idx, axis=None, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise cp.cuda.memory.OutOfMemoryError(1, 1, 1)
        return orig(a, idx, axis=axis, **kw)

    monkeypatch.setattr(cp, "take", flaky)
    got = rg.boot_metrics(X, n_reps=200, seed=1, backend="gpu", budget_bytes=50_000_000)
    np.testing.assert_allclose(ref.to_numpy(float), got.to_numpy(float), atol=1e-9)
    assert calls["n"] > 1


def test_backend_gpu_without_cupy_raises(monkeypatch):
    monkeypatch.setattr(_sw, "_gpu", lambda: None)
    with pytest.raises(RuntimeError):
        rg.boot_metrics(_panel(50, 2), n_reps=10, backend="gpu")
    r = rg.boot_metrics(_panel(50, 2), n_reps=10, backend="auto")      # auto falls back to numpy
    assert r.attrs["backend"] == "cpu"


# ----------------------------------------------------------------------------------------------------------
# SPA statistical behaviour
# ----------------------------------------------------------------------------------------------------------
def _spa_rate(make, n_data, T, N, reps, seed0):
    rej = 0
    for s in range(n_data):
        X = make(np.random.default_rng(seed0 + s), T, N)
        r = rg.spa_test(X, "zero", n_reps=reps, mean_block=10, seed=s, backend="auto")
        rej += r.p_consistent < 0.05
    return rej / n_data


def test_spa_null_rejection_rate_is_about_five_percent():
    # T = 1400 days is the real use (about 7 years).  With the bootstrap-variance studentisation of Hansen (2005) and a
    # 10-day mean block the test is mildly liberal in short samples (measured: about 10% at T = 500, 6.5% at T = 1400),
    # which is why the null check runs at the production length.
    rate = _spa_rate(lambda rng, T, N: rng.standard_normal((T, N)), n_data=200, T=1400, N=50, reps=400, seed0=1000)
    assert 0.02 <= rate <= 0.09, rate


def test_spa_planted_edge_is_detected():
    def make(rng, T, N):
        X = rng.standard_normal((T, N))
        X[:, 7] += 0.15
        return X
    rate = _spa_rate(make, n_data=100, T=750, N=50, reps=400, seed0=5000)
    assert rate >= 0.80, rate


def test_spa_ordering_of_p_values_and_benchmark_vector():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((600, 20))
    r = rg.spa_test(X, "zero", n_reps=500, seed=1, backend="cpu")
    assert r.p_lower <= r.p_consistent + 1e-12 <= r.p_upper + 1e-12
    # benchmark = config 0 itself: its own difference is 0, so the best of the rest cannot be called better by much
    r2 = rg.spa_test(X[:, 1:], X[:, 0], n_reps=500, seed=1, backend="cpu")
    assert 0.0 <= r2.p_consistent <= 1.0
    with pytest.raises(ValueError):
        rg.spa_test(X, np.zeros(10))


def test_spa_identical_to_benchmark_gives_p_one():
    rng = np.random.default_rng(4)
    b = rng.standard_normal(300)
    X = np.column_stack([b, b])
    r = rg.spa_test(X, b, n_reps=200, seed=1, backend="cpu")
    assert r.t_spa == 0.0 and r.p_consistent == 1.0 and r.p_upper == 1.0


# ----------------------------------------------------------------------------------------------------------
# bootstrap interval coverage
# ----------------------------------------------------------------------------------------------------------
def test_bootstrap_interval_of_mean_covers_about_ninety_percent_for_ar1():
    T, phi, mu, n_series = 1000, 0.4, 0.2, 100
    covered = tot = 0
    for ds in range(4):
        rng = np.random.default_rng(700 + ds)
        e = rng.standard_normal((T + 200, n_series))
        x = np.zeros_like(e)
        for t in range(1, len(e)):
            x[t] = phi * x[t - 1] + e[t]
        x = x[200:] + mu                                  # discard burn-in; true mean = mu
        m = rg.boot_metrics(x, n_reps=500, mean_block=10, seed=ds, backend="auto")
        covered += int(((m["mean_pnl_lo"] <= mu) & (mu <= m["mean_pnl_hi"])).sum())
        tot += n_series
    cov = covered / tot
    assert 0.84 <= cov <= 0.95, cov


# ----------------------------------------------------------------------------------------------------------
# PBO
# ----------------------------------------------------------------------------------------------------------
def test_pbo_near_half_for_noise():
    vals = []
    for s in range(12):
        M = np.random.default_rng(900 + s).standard_normal((256, 20))
        r = rg.pbo_matrix(M, S=16)
        assert len(r["lambdas"]) == 12870 and 0.0 <= r["pbo"] <= 1.0
        vals.append(r["pbo"])
    assert 0.35 <= float(np.mean(vals)) <= 0.65, vals


def test_pbo_low_when_one_config_is_truly_better():
    rng = np.random.default_rng(5)
    M = rng.standard_normal((512, 15))
    M[:, 3] += 0.25
    assert rg.pbo_matrix(M, S=16)["pbo"] < 0.2


# ----------------------------------------------------------------------------------------------------------
# run_on_cache on a synthetic cache
# ----------------------------------------------------------------------------------------------------------
def test_run_on_cache_end_to_end(tmp_path):
    import json
    rng = np.random.default_rng(6)
    days = pd.bdate_range("2018-05-01", "2019-12-31")
    cache = tmp_path / "cache"
    cache.mkdir()
    fixed_cfg = {"kind": "fixed", "base_usd": 100000.0, "e1": False, "e2": False, "e3": False, "k_stop": 2.0}
    for i in range(6):
        cfg = fixed_cfg if i == 0 else {"kind": "adv", "b": 0.01 * i, "W": "20", "tier": 0.02, "part_cap": 0.05,
                                        "e1": False, "e2": False, "e3": False, "k_stop": 2.0}
        d = days if i != 3 else days[5:]                                # config 3 misses its first 5 days
        # a row past the dev end must be ignored (holdout guard)
        d = d.append(pd.DatetimeIndex(["2025-03-03"]))
        df = pd.DataFrame({"date": d, "pnl": rng.standard_normal(len(d)) * 100 + 5, "cost": 0.0})
        df["cfg_json"] = json.dumps(cfg)
        df.to_parquet(cache / f"h{i}.parquet", index=False)
        pd.DataFrame({"pnl": rng.standard_normal(40) * 50, "notional": np.full(40, 1e4),
                      "exit_date": rng.choice(days, 40)}).to_parquet(cache / f"h{i}.lots.parquet", index=False)
    out = tmp_path / "out"
    res = rg.run_on_cache(cache, out, n_reps=300, backend="cpu")
    for f in ("robust_metrics.csv", "spa.csv", "pbo.csv", "REPORT.md"):
        assert (out / f).exists()
    met = pd.read_csv(out / "robust_metrics.csv", index_col=0)
    assert len(met) == 6 and met.loc["h3", "missing_days_filled_0"] == 5
    assert len(res["spa"]) == 2 and "h0" in res["spa"].loc[1, "benchmark"]       # auto-detected fixed-$100k reference
    assert res["metrics"].shape[0] == 6
    # holdout guard: the 2025-03-03 rows in the cache are never read, even when a later end date is asked for
    assert (pd.to_datetime(pd.read_parquet(cache / "h0.parquet")["date"]) == "2025-03-03").any()   # the row is really there
    daily, _lots, _lab, _info = rg.load_cache_dir(cache, end="2026-01-01")
    assert daily.index.max() <= pd.Timestamp("2024-12-31") and pd.Timestamp("2025-03-03") not in daily.index
    leaked = daily.copy()
    leaked.loc[pd.Timestamp("2025-03-03")] = 1e9                       # a huge holdout row passed straight in
    res3 = rg.run_on_matrix(leaked.sort_index(), tmp_path / "out3", n_reps=50, backend="cpu")
    assert res3["metrics"]["mean_pnl"].abs().max() < 1e3                  # ...is dropped, not averaged in
