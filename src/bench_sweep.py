"""
bench_sweep.py -- CPU-vs-GPU benchmark of the Monte Carlo sweep engine, at SAFE scale.

What it measures: src/lib/sweep.py `mc_stats()` -- the bootstrap confidence interval and the permutation
p-value for many correlation cells at once -- on synthetic data, on the CPU (streamed kernel) and on the
GPU (CuPy). It writes results/tables/compute_benchmark_sweep.csv, the "compute table" for the thesis.

Why it exists: the first benchmark (a scratch script run by an agent on 2026-10-03) ran the CPU bootstrap at
2000 cells x 2000 reps x 96 months through the old un-chunked code, used 16.3 GB, and helped crash the
laptop (docs/incidents/2026-10-03_memory_crash.md). This version runs the code in src/ (memory-safe since the
fix) and is itself careful:
  * every workload runs in its OWN child Python process (so its peak memory is its own, and a failure of one
    row cannot take the others down), one child at a time, never in parallel;
  * every process imports `src` first, so the memory guard (src/_memguard.py: 4 GB per process, 8 GB per
    process tree) is active; this script never changes the guard's settings;
  * before each workload it checks that Windows has enough free commit/RAM left, and waits or skips if not;
  * output goes to stdout/stderr (redirect it to a log file; do not pipe through `| tail`);
  * NO full 100,000-permutation sweep is run: the biggest runs are 64 cells at 100,000 permutations (one
    GPU chunk's worth) and 2000 cells at 8000 permutations. The full-sweep figures in the CSV are
    EXTRAPOLATIONS, labelled `extrapolated`, computed from the measured seconds per resampled value.

Run (from the project root, PowerShell or Git Bash; about 5-12 minutes depending on how busy the machine is,
mostly the CPU rows; other programs using the CPU make the timings pessimistic -- the CSV records how busy it was):
    python -m src.bench_sweep > bench_sweep.log 2>&1            (then read bench_sweep.log)
    python -m src.bench_sweep --quick --out C:\\somewhere\\quick.csv    (tiny smoke test, ~1 minute)

CSV columns (one row per measurement):
    row_kind        measured | extrapolated
    workload        short id, e.g. boot_2000x2000_N96, perm_64x100000_N76, pilot_prodshape, full_sweep_...
    component       bootstrap | permutation | bootstrap+permutation
    backend         cpu | gpu
    n_jobs          joblib workers (CPU only; the Monte Carlo pass never uses more than 3)
    cells           number of (signal, target, lag) cells
    n_months        months N per cell (for the production-shape rows: the mean N)
    n_boot, n_perm  replications per cell (0 = that step not run)
    elements        resampled values processed = sum over cells of N * (n_boot + n_perm)
    seconds         wall-clock time of the mc_stats() call (best of `repeats`); extrapolated rows: the estimate
    ns_per_element  seconds / elements * 1e9
    speedup_vs_cpu  CPU seconds / this row's seconds, same workload (GPU rows; 1-job CPU is the reference)
    peak_commit_mb  the child process's peak committed memory ("PeakPagefileUsage"; what the memguard caps)
    baseline_commit_mb  its committed memory after imports (+ GPU start-up) and before the workload
    peak_working_set_mb its peak resident RAM
    peak_job_commit_mb  peak commit of the whole process tree (child + joblib workers); equals the child's when n_jobs=1
    gpu_pool_peak_mb    largest GPU memory-pool size reached (device side; GPU rows)
    cpu_busy_pct_before the machine's total CPU use just before the run (other programs slow timings: see notes)
    repeats, basis, notes, measured_at, gpu, cpu, python, numpy, cupy

Note on memory (measured here, see the *_openblas1 rows): on this Windows/WDDM machine, memory allocated on the
GPU is also charged to the process's committed memory (500 MB on the card = +504 MB commit); `import numpy`
alone commits ~390 MB and `import scipy.stats` another ~395 MB, almost all of it OpenBLAS per-thread buffers
that are reserved but never touched (src/lib/sweep.py therefore imports scipy/statsmodels lazily, so a process
that only runs mc_stats never pays for them); with OPENBLAS_NUM_THREADS=1 set before Python starts, the same
workloads need 0.10 GB (CPU) / 0.85 GB (GPU) instead of 0.46 / 1.21 GB. All of this is included in
peak_commit_mb. peak_working_set_mb is the RAM actually touched.
"""
import argparse
import csv
import ctypes
import json
import os
import platform
import subprocess
import sys
import time
from ctypes import wintypes
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "results" / "tables" / "compute_benchmark_sweep.csv"
SWEEP_TABLE = ROOT / "results" / "tables" / "corr_sweep.csv"     # only read for its per-cell N (production shape)
MB = 1 << 20
PROD_N_PERM = 100_000      # the pre-registered permutation count of the real sweep (notes/ANALYSIS_PLAN.md)
PROD_N_BOOT = 2_000        # the real sweep's bootstrap replications
RESULT_TAG = "RESULT_JSON "


# ===================================================================================================
# Windows memory probes (ctypes; no psutil on this machine)
# ===================================================================================================
class _PMC(ctypes.Structure):          # PROCESS_MEMORY_COUNTERS_EX
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t)]


class _IO(ctypes.Structure):
    _fields_ = [(n, ctypes.c_ulonglong) for n in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                                                  "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]


class _BasicLimits(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]


class _ExtLimits(ctypes.Structure):    # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
    _fields_ = [("BasicLimitInformation", _BasicLimits), ("IoInfo", _IO), ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t)]


class _MemStatus(ctypes.Structure):    # MEMORYSTATUSEX
    _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def _proc_kb(file: str) -> dict:
    """The lines "Name:  123 kB" of a Linux /proc file as {name: kB}."""
    with open(file, encoding="ascii", errors="replace") as f:
        parts = (line.split() for line in f)
        return {p[0].rstrip(":"): int(p[1]) for p in parts if len(p) == 3 and p[2] == "kB"}


def _k32():
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
    k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    k32.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
                                              ctypes.POINTER(wintypes.DWORD)]
    k32.QueryInformationJobObject.restype = wintypes.BOOL
    k32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_MemStatus)]
    k32.GlobalMemoryStatusEx.restype = wintypes.BOOL
    return k32


def process_memory_mb() -> dict:
    """This process's committed memory (now / peak) and resident RAM (now / peak), in MB. Linux does not count committed
    memory per process: its whole address space is given instead, which is larger."""
    if os.name != "nt":
        kb = _proc_kb("/proc/self/status")
        return dict(commit=kb["VmSize"] / 1024, peak_commit=kb["VmPeak"] / 1024, working_set=kb["VmRSS"] / 1024, peak_working_set=kb["VmHWM"] / 1024)
    k32 = _k32()
    pmc = _PMC()
    pmc.cb = ctypes.sizeof(pmc)
    if not k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
        raise OSError(ctypes.get_last_error())
    return dict(commit=pmc.PagefileUsage / MB, peak_commit=pmc.PeakPagefileUsage / MB,
                working_set=pmc.WorkingSetSize / MB, peak_working_set=pmc.PeakWorkingSetSize / MB)


def job_peak_commit_mb():
    """Peak committed memory of every process in this process's Job Object (the memory guard's job: this
    process plus any joblib workers it started). None if unavailable."""
    try:
        info = _ExtLimits()
        if _k32().QueryInformationJobObject(None, 9, ctypes.byref(info), ctypes.sizeof(info), None):
            return info.PeakJobMemoryUsed / MB
    except Exception:
        pass
    return None


def system_free_gb() -> tuple:
    """(free RAM, free commit) in GB for the whole machine: the two numbers that ran out in the crash."""
    if os.name != "nt":
        kb = _proc_kb("/proc/meminfo")
        return kb["MemAvailable"] / 2**20, (kb["MemAvailable"] + kb.get("SwapFree", 0)) / 2**20
    ms = _MemStatus()
    ms.dwLength = ctypes.sizeof(ms)
    if not _k32().GlobalMemoryStatusEx(ctypes.byref(ms)):
        return None, None
    return ms.ullAvailPhys / 2**30, ms.ullAvailPageFile / 2**30


def cpu_busy_pct(window_s: float = 0.5):
    """How busy the whole machine's CPU is right now (percent, sampled over `window_s`). Other programs
    running at the same time make every timing slower, so the CSV records it next to each measurement."""
    if os.name != "nt":
        def ticks():
            with open("/proc/stat", encoding="ascii") as f:
                t = [int(x) for x in f.readline().split()[1:9]]      # user nice system idle iowait irq softirq steal
            return t[3] + t[4], sum(t)
        idle0, all0 = ticks()
        time.sleep(window_s)
        idle1, all1 = ticks()
        return round(100.0 * (1.0 - (idle1 - idle0) / (all1 - all0)), 1) if all1 > all0 else None
    try:
        k32 = _k32()
        ft = lambda: [wintypes.FILETIME() for _ in range(3)]   # noqa: E731 (idle, kernel, user)

        def sample():
            idle, kern, user = ft()
            k32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user))
            to_int = lambda f: (f.dwHighDateTime << 32) | f.dwLowDateTime   # noqa: E731
            return to_int(idle), to_int(kern), to_int(user)

        i0, k0, u0 = sample()
        time.sleep(window_s)
        i1, k1, u1 = sample()
        total = (k1 - k0) + (u1 - u0)          # the kernel time already includes the idle time
        return round(100.0 * (1.0 - (i1 - i0) / total), 1) if total > 0 else None
    except Exception:
        return None


# ===================================================================================================
# The workloads
# ===================================================================================================
def suite(quick: bool) -> list:
    """The measurements to make. Sizes are chosen so that, with the memory-safe kernels, nothing needs more
    than ~1.5 GB of the whole process (see the memory notes in the module docstring)."""
    if quick:     # a smoke test of the plumbing, not a measurement
        return [
            dict(id="boot_200x200_N96", kind="boot", cells=200, n=96, n_boot=200, n_perm=0, backends=["cpu", "gpu"]),
            dict(id="perm_100x1000_N76", kind="perm", cells=100, n=76, n_boot=0, n_perm=1000, backends=["cpu", "gpu"]),
            dict(id="pilot_prodshape", kind="pilot", stride=200, n_boot=100, n_perm=100,
                 backends=["cpu", "gpu"], cpu_jobs=[1, 3]),
        ]
    return [
        # 1. The workload that crashed the laptop: bootstrap 2000 cells x 2000 reps x N=96 (was 16.3 GB).
        dict(id="boot_2000x2000_N96", kind="boot", cells=2000, n=96, n_boot=2000, n_perm=0, backends=["cpu", "gpu"],
             note="the workload that used 16.3 GB in the old un-chunked CPU path (crash 2026-10-03 06:56)"),
        # 2. Permutation scaling points (the old script's workload B; its last point needed ~37 GB).
        dict(id="perm_500x10000_N96", kind="perm", cells=500, n=96, n_boot=0, n_perm=10_000, backends=["cpu", "gpu"],
             note="the audit's suggested 500-cell x 10k-permutation pilot"),
        dict(id="perm_2000x8000_N96", kind="perm", cells=2000, n=96, n_boot=0, n_perm=8_000, backends=["cpu", "gpu"],
             note="the old benchmark's biggest permutation point: ~37 GB in the old kernel"),
        # 3. The real permutation count (100,000) on one GPU-chunk's worth of cells (not the sweep).
        dict(id="perm_64x100000_N76", kind="perm", cells=64, n=76, n_boot=0, n_perm=PROD_N_PERM,
             backends=["cpu", "gpu"], note="real n_perm, 64 cells at N=76 (the biggest n-group's N)"),
        # 4. Production-shaped pilot: the real sweep's per-cell N distribution (63 n-groups), every 20th cell.
        dict(id="pilot_prodshape", kind="pilot", stride=20, n_boot=PROD_N_BOOT, n_perm=2000,
             backends=["cpu", "gpu"], cpu_jobs=[1, 3],
             note="every 20th eligible cell of the real sweep (real N distribution), 2000 reps + 2000 perms"),
        # 5. Memory only: the crash workload again with numpy's OpenBLAS limited to 1 thread. `import numpy` alone
        #    commits ~390 MB of OpenBLAS thread buffers (~820 MB after pandas/scipy); this row shows what a
        #    process would cost if that were switched off. (The sweep itself does no BLAS-heavy work.)
        dict(id="boot_2000x2000_N96_openblas1", kind="boot", cells=2000, n=96, n_boot=2000, n_perm=0,
             backends=["cpu", "gpu"], extra_env={"OPENBLAS_NUM_THREADS": "1"},
             note="same as boot_2000x2000_N96 but OPENBLAS_NUM_THREADS=1: shows the OpenBLAS share of the commit"),
    ]


def production_n_values():
    """N (usable months) of every MC-eligible cell of the real sweep, from the (stale but shape-correct)
    results/tables/corr_sweep.csv: the production shape, 31,758 cells in 63 n-groups. A plain list of ints
    (read with the csv module so the driver process never has to import numpy/pandas); None if the file is missing."""
    if not SWEEP_TABLE.exists():
        return None
    ns = []
    with open(SWEEP_TABLE, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["boot_backend"] in ("gpu", "cpu"):     # blank = the cell was not Monte Carlo eligible
                ns.append(int(row["n"]))
    return ns


def build_cells(kind: str, cells: int, n: int, stride: int):
    """Synthetic (X, Y, mask) for a workload. Single-N workloads: every cell has N months. Pilot: one cell per
    `stride`-th eligible cell of the real sweep, with that cell's own N, left-packed with NaN padding (the
    layout sweep() itself hands to mc_stats)."""
    import numpy as np
    rng = np.random.default_rng(0)
    if kind != "pilot":
        X = rng.normal(size=(cells, n))
        Y = 0.2 * X + rng.normal(size=(cells, n))
        return X, Y, np.ones((cells, n), dtype=bool)
    ns = production_n_values()
    if ns is None:
        raise RuntimeError(f"{SWEEP_TABLE} not found: cannot build the production-shaped pilot")
    ns = np.array(ns[::stride], dtype=int)
    T = int(ns.max())
    X = np.full((len(ns), T), np.nan)
    Y = np.full((len(ns), T), np.nan)
    mask = np.zeros((len(ns), T), dtype=bool)
    for i, k in enumerate(ns):
        x = rng.normal(size=k)
        X[i, :k], Y[i, :k], mask[i, :k] = x, 0.2 * x + rng.normal(size=k), True
    return X, Y, mask


def run_one(a) -> int:
    """Run ONE workload on ONE backend in this process and print a single RESULT_JSON line."""
    import numpy as np
    import src.lib.sweep as sw

    res = dict(workload=a.workload, backend=a.backend, kind=a.kind, n_jobs=a.n_jobs, repeats=a.repeats, ok=False)
    cp = None
    if a.backend == "gpu":
        t0 = time.perf_counter()
        cp = sw._gpu()
        res["gpu_start_seconds"] = round(time.perf_counter() - t0, 2)
        if cp is None:
            res["error"] = "no working CuPy/GPU on this machine"
            print(RESULT_TAG + json.dumps(res), flush=True)
            return 0
    res["baseline_commit_mb"] = round(process_memory_mb()["commit"], 1)

    X, Y, mask = build_cells(a.kind, a.cells, a.n, a.stride)
    n_cells = X.shape[0]
    n_per_cell = mask.sum(axis=1)
    res.update(cells=int(n_cells), n_months=round(float(n_per_cell.mean()), 2), n_boot=a.n_boot, n_perm=a.n_perm,
               elements=int(n_per_cell.sum()) * (a.n_boot + a.n_perm))

    kw = dict(n_perm=a.n_perm, n_boot=a.n_boot, seed=1, backend=a.backend, n_jobs=a.n_jobs)
    if a.backend == "gpu":      # load/compile the GPU kernels once, on 2 cells with the real settings, as a
        t0 = time.perf_counter()  # long sweep amortises it (the first call to a kernel can take seconds)
        sw.mc_stats(X[:2], Y[:2], mask[:2], **kw)
        res["gpu_warmup_seconds"] = round(time.perf_counter() - t0, 2)
    if a.backend == "cpu" and a.n_jobs > 1:   # start the joblib worker processes once (they import numpy, pandas,
        t0 = time.perf_counter()              # scipy, statsmodels: seconds, not throughput) before the timed run
        wx = np.random.default_rng(1).normal(size=(8, 24))
        wmask = np.ones((8, 24), dtype=bool)
        wmask[:4, 20:] = False                # two different N -> two groups -> the worker pool really starts
        sw.mc_stats(wx, wx[::-1], wmask, **{**kw, "n_perm": 20, "n_boot": 20})
        res["pool_startup_seconds"] = round(time.perf_counter() - t0, 2)
    res["cpu_busy_pct_before"] = cpu_busy_pct()

    times = []
    for _ in range(a.repeats):
        t0 = time.perf_counter()
        out = sw.mc_stats(X, Y, mask, **kw)
        times.append(time.perf_counter() - t0)

    # sanity checks on the answers, so a "fast" row that silently computed nothing cannot slip through
    lo, hi = out["ci_lo"].to_numpy(), out["ci_hi"].to_numpy()
    finite = np.isfinite(lo) & np.isfinite(hi)
    ci_ok = bool(a.n_boot == 0 or (finite.mean() > 0.99 and (lo[finite] <= hi[finite]).all()))
    p_ok = bool(a.n_perm == 0 or (out["p_perm"].between(0, 1).mean() > 0.99))
    res.update(seconds=round(min(times), 4), seconds_all=[round(t, 4) for t in times],
               backends_seen=sorted(set(out["backend"])), ok=ci_ok and p_ok, ci_ok=ci_ok, p_ok=p_ok)
    mem = process_memory_mb()
    res.update(peak_commit_mb=round(mem["peak_commit"], 1), peak_working_set_mb=round(mem["peak_working_set"], 1))
    jp = job_peak_commit_mb()
    res["peak_job_commit_mb"] = None if jp is None else round(jp, 1)
    if a.backend == "gpu":
        res["gpu_pool_peak_mb"] = round(sw._GPU_STATS["pool_peak_bytes"] / MB, 1)
    print(RESULT_TAG + json.dumps(res), flush=True)
    return 0


# ===================================================================================================
# The driver
# ===================================================================================================
def wait_for_headroom(min_free_commit_gb: float, min_free_ram_gb: float, max_wait_s: float = 600.0) -> bool:
    """Block until Windows has at least this much free commit and RAM (other agents may be busy), or give up."""
    waited = 0.0
    while True:
        ram, commit = system_free_gb()
        if ram is None or (ram >= min_free_ram_gb and commit >= min_free_commit_gb):
            return True
        if waited >= max_wait_s:
            return False
        print(f"  ... waiting: free RAM {ram:.1f} GB, free commit {commit:.1f} GB "
              f"(need {min_free_ram_gb:.1f} / {min_free_commit_gb:.1f})", flush=True)
        time.sleep(15)
        waited += 15


def wait_for_quiet_cpu(threshold_pct: float = 60.0, max_wait_s: float = 30.0) -> float:
    """Other programs (the other agents) share this CPU and slow every timing. Wait a little (at most
    `max_wait_s`) for them to calm down; return the seconds waited. Never waits forever: the busy
    percentage actually present is recorded in the CSV either way."""
    waited = 0.0
    while waited < max_wait_s:
        busy = cpu_busy_pct(1.0)
        if busy is None or busy < threshold_pct:
            break
        time.sleep(5)
        waited += 6
    return waited


def run_child(spec: dict, backend: str, n_jobs: int, repeats: int, timeout_s: int) -> dict:
    """Start `python -m src.bench_sweep --one ...` for one row and parse its RESULT_JSON line. Retries once on
    the sporadic numpy 'DLL load failed: The handle is invalid' start-up error (seen when launching from Git Bash)."""
    cmd = [sys.executable, "-m", "src.bench_sweep", "--one", "--workload", spec["id"], "--kind", spec["kind"],
           "--backend", backend, "--n-jobs", str(n_jobs), "--repeats", str(repeats),
           "--cells", str(spec.get("cells", 0)), "--n", str(spec.get("n", 0)), "--stride", str(spec.get("stride", 1)),
           "--n-boot", str(spec["n_boot"]), "--n-perm", str(spec["n_perm"])]
    env = dict(os.environ, PYTHONWARNINGS="ignore::UserWarning", **spec.get("extra_env", {}))
    for attempt in (1, 2):
        try:
            proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return dict(workload=spec["id"], backend=backend, n_jobs=n_jobs, ok=False, error=f"timeout after {timeout_s}s")
        lines = [ln for ln in proc.stdout.splitlines() if ln.startswith(RESULT_TAG)]
        if lines:
            return json.loads(lines[-1][len(RESULT_TAG):])
        if attempt == 1 and "DLL load failed" in proc.stderr:
            print("  (numpy DLL start-up flake; retrying once)", flush=True)
            continue
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
        return dict(workload=spec["id"], backend=backend, n_jobs=n_jobs, ok=False,
                    error=f"child exited {proc.returncode}: " + " | ".join(tail))
    return dict(workload=spec["id"], backend=backend, n_jobs=n_jobs, ok=False, error="child failed twice")


def environment() -> dict:
    """numpy / cupy / GPU / CPU identification, collected in a throw-away child so this driver stays light."""
    code = (
        "import src, platform, os, json\n"
        "import numpy as np\n"
        "d = dict(python=platform.python_version(), numpy=np.__version__,\n"
        "         cpu=str(os.cpu_count()) + ' threads, ' + platform.processor())\n"
        "try:\n"
        "    import cupy as cp\n"
        "    d['cupy'] = cp.__version__\n"
        "    d['gpu'] = cp.cuda.runtime.getDeviceProperties(0)['name'].decode()\n"
        "except Exception:\n"
        "    d['cupy'] = None\n"
        "    d['gpu'] = None\n"
        "print(json.dumps(d))\n"
    )
    try:
        out = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True, timeout=120,
                             env=dict(os.environ, PYTHONWARNINGS="ignore::UserWarning"))
        return json.loads(out.stdout.strip().splitlines()[-1])
    except Exception:
        return dict(python=platform.python_version(), numpy=None, cupy=None, gpu=None, cpu=platform.processor())


def to_row(res: dict, spec: dict, env: dict, when: str) -> dict:
    """One measured child result -> one CSV row."""
    comp = {"boot": "bootstrap", "perm": "permutation", "pilot": "bootstrap+permutation"}[spec["kind"]]
    secs = res.get("seconds")
    els = res.get("elements")
    notes = [spec.get("note", "")]
    if res.get("error"):
        notes.append("ERROR: " + str(res["error"]))
    elif not res.get("ok", False):
        notes.append("sanity check failed (ci_ok=%s p_ok=%s)" % (res.get("ci_ok"), res.get("p_ok")))
    if res.get("gpu_warmup_seconds") is not None:
        notes.append(f"GPU start-up {res.get('gpu_start_seconds')} s and kernel warm-up {res['gpu_warmup_seconds']} s excluded from seconds")
    if res.get("pool_startup_seconds") is not None:
        notes.append(f"starting the {res.get('n_jobs')} joblib worker processes took {res['pool_startup_seconds']} s (excluded from seconds)")
    if spec.get("extra_env"):
        notes.append("run with environment " + ", ".join(f"{k}={v}" for k, v in spec["extra_env"].items()))
    if res.get("cpu_busy_pct_before") is not None and res["cpu_busy_pct_before"] > 50:
        notes.append(f"machine was {res['cpu_busy_pct_before']}% busy with other programs: timings are pessimistic")
    if res.get("seconds_all") and len(res["seconds_all"]) > 1:
        notes.append("all repeats (s): " + ", ".join(str(t) for t in res["seconds_all"]))
    return dict(
        row_kind="measured", workload=res["workload"], component=comp, backend=res["backend"],
        n_jobs=res.get("n_jobs", 1), cells=res.get("cells"), n_months=res.get("n_months"),
        n_boot=res.get("n_boot"), n_perm=res.get("n_perm"), elements=els, seconds=secs,
        ns_per_element=(None if not secs or not els else round(secs / els * 1e9, 3)),
        speedup_vs_cpu=None, peak_commit_mb=res.get("peak_commit_mb"), baseline_commit_mb=res.get("baseline_commit_mb"),
        peak_working_set_mb=res.get("peak_working_set_mb"), peak_job_commit_mb=res.get("peak_job_commit_mb"),
        gpu_pool_peak_mb=res.get("gpu_pool_peak_mb"), cpu_busy_pct_before=res.get("cpu_busy_pct_before"),
        repeats=res.get("repeats"), basis="", notes="; ".join(x for x in notes if x), measured_at=when,
        gpu=env.get("gpu"), cpu=env.get("cpu"), python=env.get("python"), numpy=env.get("numpy"), cupy=env.get("cupy"),
    )


def add_speedups(rows: list) -> None:
    """speedup_vs_cpu = (1-job CPU seconds of the same workload) / (this row's seconds), for every row of a workload."""
    ref = {r["workload"]: r["seconds"] for r in rows
           if r["row_kind"] == "measured" and r["backend"] == "cpu" and r["n_jobs"] == 1 and r["seconds"]}
    for r in rows:
        if r["row_kind"] == "measured" and r["seconds"] and r["workload"] in ref and not (r["backend"] == "cpu" and r["n_jobs"] == 1):
            r["speedup_vs_cpu"] = round(ref[r["workload"]] / r["seconds"], 2)


def extrapolation_rows(rows: list, env: dict, when: str) -> list:
    """Full-sweep estimates (31,758 cells, the real N distribution, n_boot=2000, n_perm=100,000), labelled
    `extrapolated`. Method: seconds = (resampled values the full sweep would process) x (measured seconds per
    resampled value on the closest measured row). No full sweep is run."""
    ns = production_n_values()
    if ns is None:
        return []
    sum_n = int(sum(ns))
    n_cells = len(ns)

    def measured(workload, backend, n_jobs=1):
        for r in rows:
            if (r["row_kind"] == "measured" and r["workload"] == workload and r["backend"] == backend
                    and r["n_jobs"] == n_jobs and r["seconds"] and r["elements"]):
                return r
        return None

    out = []
    # CPU parallel efficiency, from the pilot (1 vs 3 workers; workers share the groups, so it is < 3x)
    p1, p3 = measured("pilot_prodshape", "cpu", 1), measured("pilot_prodshape", "cpu", 3)
    par = (p1["seconds"] / p3["seconds"]) if (p1 and p3) else None

    plan = [  # (component, n_boot, n_perm, source workload for the per-element cost)
        ("bootstrap", PROD_N_BOOT, 0, "boot_2000x2000_N96"),
        ("permutation", 0, PROD_N_PERM, "perm_64x100000_N76"),
    ]
    for backend, jobs in (("cpu", 1), ("cpu", 3), ("gpu", 1)):
        total = 0.0
        parts = []
        for comp, nb, npm, src_id in plan:
            src_row = measured(src_id, backend, 1)
            if src_row is None:
                continue
            elements = sum_n * (nb + npm)
            secs = elements * src_row["seconds"] / src_row["elements"]
            if backend == "cpu" and jobs == 3:
                if par is None:
                    continue
                secs /= par
            total += secs
            parts.append(comp)
            out.append(dict(
                row_kind="extrapolated", workload=f"full_sweep_{comp}_{n_cells}cells", component=comp, backend=backend,
                n_jobs=jobs, cells=n_cells, n_months=round(sum_n / n_cells, 2), n_boot=nb, n_perm=npm,
                elements=elements, seconds=round(secs, 1), ns_per_element=round(secs / elements * 1e9, 3),
                basis=(f"elements = sum(N) x reps = {sum_n:,} x {nb + npm:,}; seconds = elements x measured seconds/element "
                       f"of row {src_id} ({backend}, 1 job)" + (f"; divided by the measured 3-worker speedup {par:.2f}x of pilot_prodshape" if (backend == 'cpu' and jobs == 3) else "")),
                notes="EXTRAPOLATION, not a measurement. Real sweep shape from results/tables/corr_sweep.csv "
                      "(31,758 MC-eligible cells, 63 n-groups). Ignores per-group start-up overhead.",
                measured_at=when, gpu=env.get("gpu"), cpu=env.get("cpu"), python=env.get("python"),
                numpy=env.get("numpy"), cupy=env.get("cupy")))
        if len(parts) == len(plan):
            els_total = sum_n * (PROD_N_BOOT + PROD_N_PERM)
            secs_total = sum(r["seconds"] for r in out[-len(plan):])
            out.append(dict(
                row_kind="extrapolated", workload=f"full_sweep_total_{n_cells}cells", component="bootstrap+permutation",
                backend=backend, n_jobs=jobs, cells=n_cells, n_months=round(sum_n / n_cells, 2), n_boot=PROD_N_BOOT,
                n_perm=PROD_N_PERM, elements=els_total, seconds=round(secs_total, 1),
                ns_per_element=round(secs_total / els_total * 1e9, 3),
                basis="sum of the bootstrap and permutation extrapolations above",
                notes="EXTRAPOLATION: the full pre-registered sweep (n_boot=2000, n_perm=100,000) was NOT run in this job",
                measured_at=when, gpu=env.get("gpu"), cpu=env.get("cpu"), python=env.get("python"),
                numpy=env.get("numpy"), cupy=env.get("cupy")))
    # speedups of the extrapolations vs 1-job CPU
    base = {r["workload"]: r["seconds"] for r in out if r["backend"] == "cpu" and r["n_jobs"] == 1}
    for r in out:
        if r["workload"] in base and not (r["backend"] == "cpu" and r["n_jobs"] == 1):
            r["speedup_vs_cpu"] = round(base[r["workload"]] / r["seconds"], 2)
    return out


COLUMNS = ["row_kind", "workload", "component", "backend", "n_jobs", "cells", "n_months", "n_boot", "n_perm",
           "elements", "seconds", "ns_per_element", "speedup_vs_cpu", "peak_commit_mb", "baseline_commit_mb",
           "peak_working_set_mb", "peak_job_commit_mb", "gpu_pool_peak_mb", "cpu_busy_pct_before", "repeats",
           "basis", "notes", "measured_at", "gpu", "cpu", "python", "numpy", "cupy"]


def drive(a) -> int:
    print(f"bench_sweep: {'QUICK ' if a.quick else ''}suite -> {a.out}", flush=True)
    ram, commit = system_free_gb()
    print(f"  machine now: free RAM {ram:.1f} GB, free commit {commit:.1f} GB, CPU busy {cpu_busy_pct()}%", flush=True)
    env = environment()
    print(f"  environment: {env}", flush=True)
    when = datetime.now().strftime("%Y-%m-%d %H:%M")
    t_start = time.time()
    rows, specs = [], {}
    quiet_budget_s = 300.0          # most time to spend, in total, waiting for the machine to calm down
    for spec in suite(a.quick):
        specs[spec["id"]] = spec
        for backend in spec["backends"]:
            for jobs in (spec.get("cpu_jobs", [1]) if backend == "cpu" else [1]):
                if (time.time() - t_start) / 60 > a.max_minutes:
                    print(f"  SKIPPED {spec['id']} {backend}: over the {a.max_minutes}-minute budget", flush=True)
                    continue
                if not wait_for_headroom(a.min_free_commit_gb, a.min_free_ram_gb):
                    print(f"  SKIPPED {spec['id']} {backend}: not enough free memory on the machine", flush=True)
                    rows.append(to_row(dict(workload=spec["id"], backend=backend, n_jobs=jobs, error="skipped: low free memory"), spec, env, when))
                    continue
                if not a.quick and quiet_budget_s > 0:
                    quiet_budget_s -= wait_for_quiet_cpu(max_wait_s=min(30.0, quiet_budget_s))
                print(f"-> {spec['id']} on {backend}" + (f" ({jobs} workers)" if backend == "cpu" else ""), flush=True)
                reps = a.gpu_repeats if backend == "gpu" else 1
                res = run_child(spec, backend, jobs, reps, timeout_s=a.timeout_min * 60)
                print("   " + json.dumps({k: res.get(k) for k in ("seconds", "peak_commit_mb", "peak_working_set_mb",
                                                               "peak_job_commit_mb", "gpu_pool_peak_mb", "ok", "error")}), flush=True)
                rows.append(to_row(res, spec, env, when))
    add_speedups(rows)
    rows += extrapolation_rows(rows, env, when)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, restval="", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in COLUMNS})
    os.replace(tmp, a.out)                      # atomic: a crash can never leave a half-written table
    print(f"wrote {len(rows)} rows to {a.out} in {(time.time() - t_start) / 60:.1f} min", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Safe-scale CPU-vs-GPU benchmark of src/lib/sweep.py mc_stats")
    ap.add_argument("--quick", action="store_true", help="tiny smoke-test sizes (not a measurement)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="CSV to write")
    ap.add_argument("--gpu-repeats", type=int, default=3, help="timed repeats for GPU rows (best is reported)")
    ap.add_argument("--timeout-min", type=int, default=20, help="per-row time limit in minutes")
    ap.add_argument("--max-minutes", type=float, default=30, help="stop starting new rows after this many minutes")
    ap.add_argument("--min-free-commit-gb", type=float, default=3.0, help="wait if Windows has less free commit")
    ap.add_argument("--min-free-ram-gb", type=float, default=2.0, help="wait if Windows has less free RAM")
    # internal: one workload in this process
    ap.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--workload", default="", help=argparse.SUPPRESS)
    ap.add_argument("--kind", default="boot", choices=["boot", "perm", "pilot"], help=argparse.SUPPRESS)
    ap.add_argument("--backend", default="cpu", choices=["cpu", "gpu"], help=argparse.SUPPRESS)
    ap.add_argument("--n-jobs", type=int, default=1, help=argparse.SUPPRESS)
    ap.add_argument("--repeats", type=int, default=1, help=argparse.SUPPRESS)
    ap.add_argument("--cells", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--n", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--stride", type=int, default=1, help=argparse.SUPPRESS)
    ap.add_argument("--n-boot", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--n-perm", type=int, default=0, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    return run_one(a) if a.one else drive(a)


if __name__ == "__main__":
    sys.exit(main())
