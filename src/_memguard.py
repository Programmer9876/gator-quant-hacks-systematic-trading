"""
Memory guard: stop one runaway Python script from crashing the whole computer.

Why this exists
---------------
On 2026-10-03 at 06:56 the laptop ran out of memory (48.47 of 48.50 GB "commit" used). Two agent scripts
had loaded far too much data at once (a CPU bootstrap benchmark at 16.3 GB and an ADS-B "visits" build at
9.8 GB). Windows then killed the desktop (dwm.exe), VS Code and every running job.
See docs/incidents/2026-10-03_memory_crash.md and docs/DECISIONS.md D31.

What it does
------------
When any `src` module is imported (src/__init__.py imports this file), the current Python process is put
inside a Windows "Job Object" with two limits:
  * a PER-PROCESS cap (default 4 GB): one process that tries to use more gets a normal Python MemoryError;
  * a TOTAL cap for this process plus all of its children (default 8 GB): stops e.g. 6 joblib workers x 4 GB
    from adding up to more than the laptop has.
Child processes (joblib/loky workers, multiprocessing, subprocess, the C++ trainer) inherit the job, so they
are covered too. Only that one script fails; the rest of the machine keeps running.

Settings (environment variables, read once at import)
-----------------------------------------------------
MEMGUARD_GB      per-process cap in GB (default 4; allowed 0.25 .. 64)
MEMGUARD_JOB_GB  total cap for this process + children in GB (default 8; allowed 0.5 .. 64)
MEMGUARD_OFF     set to 1 to disable the guard (only works in a top-level process - see note below)

Note on nesting: if this process was started BY an already-guarded process, it already sits inside the
parent's job. Windows applies every enclosing job's limits, so a child can only make its caps TIGHTER, never
looser: MEMGUARD_GB / MEMGUARD_OFF set in a child cannot raise the parent's cap. status() reports the
effective (smallest) cap and says when a parent cap applies.

Limits of this protection
-------------------------
It only covers processes that import `src` (and their children). Scratch scripts should start with
`import src` so they are guarded too. A C++ program that runs out of memory exits with an error code
(it is not a Python MemoryError), and CuPy reports pinned-memory failures as CUDA errors.

On non-Windows systems this file does nothing.
"""
import math
import os
import sys

_JOB_HANDLE = None   # kept alive for the life of the process
_STATUS = {"active": False, "limit_gb": None, "job_limit_gb": None, "nested": False,
           "parent_limit_gb": None, "reason": "not started"}

_GB = 1024 ** 3


def status() -> dict:
    """Return whether the guard is active, the effective per-process cap, the job cap and nesting info."""
    return dict(_STATUS)


def _read_gb(name: str, default: float, lo: float, hi: float) -> float:
    """Read a GB setting from the environment; fall back to the default (with a warning) if it is not sane."""
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        val = float(raw)
    except ValueError:
        val = float("nan")
    if not math.isfinite(val) or val < lo or val > hi:
        _warn(f"{name}={raw!r} is not a number between {lo} and {hi}; using the default {default} GB")
        return default
    return val


def _warn(msg: str) -> None:
    try:
        sys.stderr.write(f"[memguard] WARNING: {msg}\n")
    except Exception:
        pass


def install(limit_gb: float | None = None, job_limit_gb: float | None = None) -> dict:
    """Put this process into a Job Object with per-process and whole-job memory limits. Safe to call twice."""
    global _JOB_HANDLE
    if _STATUS["active"]:
        return status()
    if sys.platform != "win32":
        _STATUS.update(active=False, reason="not Windows")
        return status()

    import ctypes
    from ctypes import wintypes

    # --- Windows structures (layouts from the Win32 API docs for JOBOBJECT_EXTENDED_LIMIT_INFORMATION;
    #     on 64-bit Windows sizeof(EXTENDED_LIMITS) is 144 bytes)
    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [(name, ctypes.c_ulonglong) for name in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class BASIC_LIMITS(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class EXTENDED_LIMITS(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", BASIC_LIMITS),
                    ("IoInfo", IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
    JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
    JobObjectExtendedLimitInformation = 9

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k32.SetInformationJobObject.restype = wintypes.BOOL
    k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.QueryInformationJobObject.restype = wintypes.BOOL
    k32.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
                                              ctypes.POINTER(wintypes.DWORD)]
    k32.AssignProcessToJobObject.restype = wintypes.BOOL
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    k32.IsProcessInJob.restype = wintypes.BOOL
    k32.IsProcessInJob.argtypes = [wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)]
    k32.GetCurrentProcess.restype = wintypes.HANDLE

    # --- 1) Are we already inside a job (e.g. started by a guarded parent)? If so, read its caps.
    in_job = wintypes.BOOL(False)
    parent_proc_gb = parent_job_gb = None
    if k32.IsProcessInJob(k32.GetCurrentProcess(), None, ctypes.byref(in_job)) and in_job.value:
        cur = EXTENDED_LIMITS()
        if k32.QueryInformationJobObject(None, JobObjectExtendedLimitInformation, ctypes.byref(cur),
                                         ctypes.sizeof(cur), None):
            flags = cur.BasicLimitInformation.LimitFlags
            if flags & JOB_OBJECT_LIMIT_PROCESS_MEMORY:
                parent_proc_gb = cur.ProcessMemoryLimit / _GB
            if flags & JOB_OBJECT_LIMIT_JOB_MEMORY:
                parent_job_gb = cur.JobMemoryLimit / _GB

    # --- 2) Opt-out only counts in a top-level process (a child cannot loosen its parent's caps anyway).
    if os.environ.get("MEMGUARD_OFF") == "1":
        if parent_proc_gb is not None:
            _warn(f"MEMGUARD_OFF=1 ignored: this process is inside a parent job capped at {parent_proc_gb:.2f} GB")
            _STATUS.update(active=True, limit_gb=parent_proc_gb, job_limit_gb=parent_job_gb, nested=True,
                           parent_limit_gb=parent_proc_gb, reason="parent cap applies (MEMGUARD_OFF ignored)")
        else:
            _STATUS.update(active=False, reason="disabled by MEMGUARD_OFF=1")
        return status()

    gb = float(limit_gb) if limit_gb is not None else _read_gb("MEMGUARD_GB", 4.0, 0.25, 64.0)
    job_gb = float(job_limit_gb) if job_limit_gb is not None else _read_gb("MEMGUARD_JOB_GB", 8.0, 0.5, 64.0)
    job_gb = max(job_gb, gb)   # the whole-job cap can never be smaller than one process's cap

    # --- 3) Create our own job with both caps and join it (nested inside any parent job).
    job = k32.CreateJobObjectW(None, None)
    if not job:
        _warn(f"could not create the memory-guard job (Windows error {ctypes.get_last_error()}); NOT protected")
        _STATUS.update(active=False, reason=f"CreateJobObject failed ({ctypes.get_last_error()})")
        return status()
    info = EXTENDED_LIMITS()
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY | JOB_OBJECT_LIMIT_JOB_MEMORY
    info.ProcessMemoryLimit = int(gb * _GB)
    info.JobMemoryLimit = int(job_gb * _GB)
    if not k32.SetInformationJobObject(job, JobObjectExtendedLimitInformation, ctypes.byref(info),
                                       ctypes.sizeof(info)):
        err = ctypes.get_last_error()
        _warn(f"could not set memory limits (Windows error {err}); NOT protected")
        _STATUS.update(active=False, reason=f"SetInformationJobObject failed ({err})")
        return status()
    if not k32.AssignProcessToJobObject(job, k32.GetCurrentProcess()):
        err = ctypes.get_last_error()
        if parent_proc_gb is not None:   # cannot nest, but the parent's cap still protects us
            _STATUS.update(active=True, limit_gb=parent_proc_gb, job_limit_gb=parent_job_gb, nested=True,
                           parent_limit_gb=parent_proc_gb, reason=f"own job not assigned ({err}); parent cap applies")
        else:
            _warn(f"could not join the memory-guard job (Windows error {err}); NOT protected")
            _STATUS.update(active=False, reason=f"AssignProcessToJobObject failed ({err})")
        return status()

    _JOB_HANDLE = job
    eff = gb if parent_proc_gb is None else min(gb, parent_proc_gb)
    eff_job = job_gb if parent_job_gb is None else min(job_gb, parent_job_gb)
    reason = "ok" if parent_proc_gb is None else "ok (nested: a parent job's cap also applies; effective = smaller)"
    _STATUS.update(active=True, limit_gb=eff, job_limit_gb=eff_job, nested=parent_proc_gb is not None,
                   parent_limit_gb=parent_proc_gb, reason=reason)
    return status()
