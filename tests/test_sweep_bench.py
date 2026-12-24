"""Tests for src/bench_sweep.py -- the safe-scale CPU-vs-GPU benchmark of the Monte Carlo sweep engine.

These tests only exercise the benchmark's own logic (workload sizes, the extrapolation arithmetic, the CSV
rows, the Windows memory probes). They never start a real benchmark child process: the actual runs are
slow, need the GPU, and are what produced results/tables/compute_benchmark_sweep.csv (run
`python -m src.bench_sweep --quick` for a one-minute end-to-end smoke test).

Run: python -m pytest -q tests/test_sweep_bench.py
"""
from __future__ import annotations

import pytest

import src.bench_sweep as bs

# Elements (= resampled values) of the full pre-registered sweep: ~1.79e6 (sum of N over cells) x 102,000 reps.
FULL_SWEEP_ELEMENTS = 1_793_736 * (bs.PROD_N_BOOT + bs.PROD_N_PERM)


def spec_elements(spec: dict) -> int:
    """Resampled values one suite entry processes (cells x N x (n_boot + n_perm); the pilot uses the real N list)."""
    if spec["kind"] == "pilot":
        ns = bs.production_n_values() or [78] * (1_793_736 // 78)      # without the private table: its sum in equal cells
        return sum(ns[::spec["stride"]]) * (spec["n_boot"] + spec["n_perm"])
    return spec["cells"] * spec["n"] * (spec["n_boot"] + spec["n_perm"])


@pytest.mark.parametrize("quick", [False, True])
def test_no_suite_entry_is_the_full_sweep(quick):
    """Job rule: do NOT run the full 100,000-permutation sweep in the benchmark. Every entry must be a small
    fraction of it, and no entry may ask for more than the real settings."""
    for spec in bs.suite(quick):
        assert spec["n_perm"] <= bs.PROD_N_PERM and spec["n_boot"] <= bs.PROD_N_BOOT
        assert spec_elements(spec) < FULL_SWEEP_ELEMENTS / 50, spec["id"]
        if spec["kind"] == "pilot":
            assert spec["stride"] >= 10                       # at most 10% of the real sweep's cells
        else:
            assert spec["cells"] <= 2000


def test_suite_covers_the_crash_workload_and_real_permutation_count():
    ids = {s["id"] for s in bs.suite(False)}
    assert "boot_2000x2000_N96" in ids                        # the workload that used 16.3 GB
    assert "perm_64x100000_N76" in ids                        # real n_perm, used for the full-sweep extrapolation
    assert "pilot_prodshape" in ids
    for s in bs.suite(False):
        assert s["backends"] and set(s["backends"]) <= {"cpu", "gpu"}


def test_csv_columns_are_unique_and_cover_a_measured_row():
    assert len(bs.COLUMNS) == len(set(bs.COLUMNS))
    spec = bs.suite(False)[0]
    res = dict(workload=spec["id"], backend="cpu", kind="boot", n_jobs=1, repeats=1, cells=2000, n_months=96.0,
               n_boot=2000, n_perm=0, elements=384_000_000, seconds=20.0, ok=True, peak_commit_mb=850.0,
               baseline_commit_mb=830.0, peak_working_set_mb=180.0, peak_job_commit_mb=850.0, cpu_busy_pct_before=95.0)
    row = bs.to_row(res, spec, {"gpu": "g", "cpu": "c", "python": "3", "numpy": "2", "cupy": None}, "2026-10-03 00:00")
    assert set(row) <= set(bs.COLUMNS)
    assert row["row_kind"] == "measured" and row["component"] == "bootstrap"
    assert row["ns_per_element"] == pytest.approx(20.0 / 384e6 * 1e9, rel=1e-3)
    assert "busy" in row["notes"]                              # a loaded machine is flagged next to the number


def test_an_error_result_becomes_an_error_row_not_a_crash():
    spec = bs.suite(False)[0]
    row = bs.to_row(dict(workload=spec["id"], backend="gpu", n_jobs=1, ok=False, error="child exited 1: boom"),
                    spec, {}, "2026-10-03 00:00")
    assert row["seconds"] is None and "ERROR: child exited 1: boom" in row["notes"]


def _measured(workload, backend, n_jobs, seconds, elements):
    return dict(row_kind="measured", workload=workload, backend=backend, n_jobs=n_jobs, seconds=seconds,
                elements=elements, speedup_vs_cpu=None)


def test_speedups_use_the_one_job_cpu_row_of_the_same_workload():
    rows = [_measured("w", "cpu", 1, 20.0, 100), _measured("w", "gpu", 1, 2.0, 100), _measured("w", "cpu", 3, 8.0, 100)]
    bs.add_speedups(rows)
    assert rows[0]["speedup_vs_cpu"] is None                   # the reference itself
    assert rows[1]["speedup_vs_cpu"] == 10.0 and rows[2]["speedup_vs_cpu"] == 2.5


def test_extrapolation_is_elements_times_measured_seconds_per_element(monkeypatch):
    """Full-sweep estimate = (sum N over cells) x reps x (seconds per resampled value measured on the closest
    row), labelled `extrapolated`; the 3-worker CPU row divides by the pilot's measured 1-vs-3 speed-up."""
    monkeypatch.setattr(bs, "production_n_values", lambda: [76] * 1000)        # 1000 cells, sum N = 76,000
    boot_el, perm_el = 2000 * 2000 * 96, 64 * 100_000 * 76
    rows = [
        _measured("boot_2000x2000_N96", "cpu", 1, 40.0, boot_el), _measured("boot_2000x2000_N96", "gpu", 1, 2.0, boot_el),
        _measured("perm_64x100000_N76", "cpu", 1, 30.0, perm_el), _measured("perm_64x100000_N76", "gpu", 1, 1.5, perm_el),
        _measured("pilot_prodshape", "cpu", 1, 12.0, 1000), _measured("pilot_prodshape", "cpu", 3, 6.0, 1000),
    ]
    out = bs.extrapolation_rows(rows, {}, "2026-10-03 00:00")
    by = {(r["workload"], r["backend"], r["n_jobs"]): r for r in out}
    assert all(r["row_kind"] == "extrapolated" and "EXTRAPOLATION" in r["notes"] for r in out)

    boot_cpu = by[("full_sweep_bootstrap_1000cells", "cpu", 1)]
    assert boot_cpu["elements"] == 76_000 * 2000
    assert boot_cpu["seconds"] == pytest.approx(76_000 * 2000 * 40.0 / boot_el, abs=0.06)
    perm_gpu = by[("full_sweep_permutation_1000cells", "gpu", 1)]
    assert perm_gpu["elements"] == 76_000 * 100_000
    assert perm_gpu["seconds"] == pytest.approx(76_000 * 100_000 * 1.5 / perm_el, abs=0.06)
    # 3 CPU workers: the 1-worker estimate divided by the measured 12 s / 6 s = 2x
    perm_cpu1 = by[("full_sweep_permutation_1000cells", "cpu", 1)]["seconds"]
    perm_cpu3 = by[("full_sweep_permutation_1000cells", "cpu", 3)]["seconds"]
    assert perm_cpu1 > 100 and perm_cpu3 == pytest.approx(perm_cpu1 / 2.0, abs=0.1)
    total = by[("full_sweep_total_1000cells", "gpu", 1)]
    assert total["seconds"] == pytest.approx(by[("full_sweep_bootstrap_1000cells", "gpu", 1)]["seconds"]
                                             + perm_gpu["seconds"], abs=0.2)
    assert total["speedup_vs_cpu"] == pytest.approx(
        by[("full_sweep_total_1000cells", "cpu", 1)]["seconds"] / total["seconds"], rel=0.02)


def test_extrapolation_skips_what_was_not_measured(monkeypatch):
    monkeypatch.setattr(bs, "production_n_values", lambda: [10, 20])
    assert bs.extrapolation_rows([], {}, "now") == []
    monkeypatch.setattr(bs, "production_n_values", lambda: None)
    assert bs.extrapolation_rows([_measured("boot_2000x2000_N96", "cpu", 1, 1.0, 10)], {}, "now") == []


def test_production_shape_matches_the_real_sweep_table():
    """The extrapolations use the real sweep's per-cell N list (63 n-groups, N from 12 to 78)."""
    ns = bs.production_n_values()
    if ns is None:
        pytest.skip("results/tables/corr_sweep.csv not present")
    assert len(ns) > 1000 and 12 <= min(ns) and max(ns) <= 120
    assert len(set(ns)) > 20


def test_memory_probes_return_sane_numbers():
    mem = bs.process_memory_mb()
    assert mem["commit"] > 20 and mem["working_set"] > 10
    assert mem["peak_commit"] >= mem["commit"] - 1 and mem["peak_working_set"] >= mem["working_set"] - 1
    job = bs.job_peak_commit_mb()
    assert job is None or job > 20                             # the memory guard's job object is visible from here
    ram, commit = bs.system_free_gb()
    assert ram is None or (0 < ram < 1024 and 0 <= commit < 4096)
    busy = bs.cpu_busy_pct(0.05)
    assert busy is None or 0 <= busy <= 100


def test_headroom_wait_returns_immediately_when_satisfied_or_hopeless():
    assert bs.wait_for_headroom(0.0, 0.0) is True              # nothing required
    assert bs.wait_for_headroom(1e6, 1e6, max_wait_s=0) is False   # impossible requirement, no waiting allowed
