"""
Tests for the memory guard (src/_memguard.py + src/__init__.py), written after the 06:56 crash (D31).

What this file checks, in plain words:
  * Importing `src` really puts the process in a Windows Job Object, and the caps we asked for
    really land in the kernel (we read them back with our OWN copy of the Win32 structure).
  * The per-process cap gives a normal MemoryError, and the process keeps working afterwards.
  * The WHOLE-JOB cap (JOB_OBJECT_LIMIT_JOB_MEMORY) adds up the parent and all its children:
      - a child `subprocess` is refused when parent + child together pass the cap,
      - joblib/loky workers holding memory at the same time are refused the same way.
  * Nesting: a child started by a guarded process can only TIGHTEN the caps, and status()
    must report the EFFECTIVE (smallest) cap, also two levels down.
  * MEMGUARD_GB / MEMGUARD_JOB_GB values that make no sense (inf, nan, -1, 0, 1e30, text, out of
    range) fall back to the defaults (4 GB / 8 GB) and print a warning instead of crashing.
  * MEMGUARD_OFF=1 is ignored (with a warning) in a child of a guarded process.
  * When the guard cannot be installed it says so loudly on stderr.

Safety: every test runs its work in a SMALL child Python process with tiny caps (0.5 to 2 GB) and
allocates at most ~0.7 GB at a time. Allocations use bytearray (no numpy) where possible, because
`import numpy` alone costs ~0.35 GB of commit on this machine (OpenBLAS buffers). The test process
itself is guarded too (`import src` below), so nothing here can grow past 8 GB even if a test is wrong.
Only Windows is tested (the guard does nothing elsewhere).
"""
import src  # noqa: F401  (installs the memory guard for this test process - project rule)

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="memguard only works on Windows")

ROOT = Path(__file__).resolve().parents[1]
GB = 1024 ** 3

# --------------------------------------------------------------------------------------------------
# Helper code that is pasted into every child script. It is written independently of src/_memguard.py
# (own struct definition) so a mistake in the guard's struct layout would show up here.
# --------------------------------------------------------------------------------------------------
PRELUDE = r'''
import ctypes, json, os, sys, time
from ctypes import wintypes

def job_limits():
    """Caps of the INNERMOST job this process is in (QueryInformationJobObject with a NULL handle)."""
    class IO(ctypes.Structure):
        _fields_ = [("f%d" % i, ctypes.c_ulonglong) for i in range(6)]
    class BASIC(ctypes.Structure):
        _fields_ = [("t1", ctypes.c_int64), ("t2", ctypes.c_int64), ("flags", wintypes.DWORD),
                    ("ws1", ctypes.c_size_t), ("ws2", ctypes.c_size_t), ("apl", wintypes.DWORD),
                    ("aff", ctypes.c_size_t), ("prio", wintypes.DWORD), ("sched", wintypes.DWORD)]
    class EXT(ctypes.Structure):
        _fields_ = [("basic", BASIC), ("io", IO), ("proc", ctypes.c_size_t), ("job", ctypes.c_size_t),
                    ("peak_proc", ctypes.c_size_t), ("peak_job", ctypes.c_size_t)]
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                            wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
    e = EXT(); n = wintypes.DWORD(0)
    ok = k.QueryInformationJobObject(None, 9, ctypes.byref(e), ctypes.sizeof(e), ctypes.byref(n))
    return {"ok": bool(ok), "size": n.value, "struct_size": ctypes.sizeof(e), "flags": e.basic.flags,
            "proc_gb": e.proc / 2**30, "job_gb": e.job / 2**30}

def private_gb():
    """This process's committed private memory in GB (what the job caps count)."""
    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + \
                   [("f%d" % i, ctypes.c_size_t) for i in range(9)]
    p = PMC(); p.cb = ctypes.sizeof(p)
    k = ctypes.WinDLL("kernel32"); k.GetCurrentProcess.restype = wintypes.HANDLE
    ps = ctypes.WinDLL("psapi")
    ps.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    ps.GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(p), p.cb)
    return p.f8 / 2**30          # f8 = PrivateUsage

def try_alloc(gb):
    """Try to allocate gb GB with a plain bytearray; return 'ok' or 'MemoryError'."""
    try:
        b = bytearray(int(gb * 2**30)); del b
        return "ok"
    except MemoryError:
        return "MemoryError"

def emit(d):
    print("RESULT=" + json.dumps(d)); sys.stdout.flush()
'''


def _env(**caps):
    """Environment for a child: the project on PYTHONPATH, no inherited MEMGUARD_* settings, plus `caps`."""
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("MEMGUARD_")}
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env.update({k: str(v) for k, v in caps.items()})
    return env


def _run(code, env, timeout=180):
    """Run `code` in a fresh child Python; return (result dict from the RESULT= line, stderr text)."""
    r = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), env=env,
                       capture_output=True, text=True, timeout=timeout)
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT=")]
    assert r.returncode == 0 and lines, f"child failed rc={r.returncode}\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"
    return json.loads(lines[-1][len("RESULT="):]), r.stderr


def _guarded(body):
    """A child script that imports src first (project rule), then the helpers, then `body`."""
    return "import src\n" + PRELUDE + textwrap.dedent(body)


# Code that makes chosen kernel32 calls FAIL inside src/_memguard.install(), to test the failure paths.
# It replaces ctypes.WinDLL just long enough for `import src`; the process is still inside this test
# process's real 4 GB / 8 GB job, so nothing is ever unprotected.
FAKE_K32 = r'''
import ctypes, json, os
_RealWinDLL = ctypes.WinDLL
_FAIL = json.loads(os.environ["TEST_FAIL_CALLS"])      # e.g. {"CreateJobObjectW": 8}

class _FailingCall:
    """Stands in for one kernel32 function: returns 0 (failure) and sets GetLastError."""
    def __init__(self, name, err): self.name, self.err = name, err
    def __call__(self, *args):
        if self.name == "IsProcessInJob":            # pretend we are a top-level process
            args[2]._obj.value = False
            return 1
        ctypes.set_last_error(self.err)
        return 0

class _K32:
    def __init__(self, real): self._real, self._fakes = real, {}
    def __getattr__(self, name):
        if name in _FAIL:
            return self._fakes.setdefault(name, _FailingCall(name, _FAIL[name]))
        return getattr(self._real, name)

def _patched_windll(name, *a, **kw):
    real = _RealWinDLL(name, *a, **kw)
    return _K32(real) if "kernel32" in str(name).lower() else real

ctypes.WinDLL = _patched_windll
import src                                            # memory guard install runs here, with the fakes
ctypes.WinDLL = _RealWinDLL
'''


def _fake_k32(body):
    return FAKE_K32 + PRELUDE + textwrap.dedent(body)


# ==================================================================================================
# 1. The caps land in the kernel
# ==================================================================================================
def test_test_process_itself_is_guarded():
    st = src._memguard.status()
    assert st["active"], st
    assert st["limit_gb"] is not None and st["limit_gb"] <= 4.0 + 1e-9
    assert st["job_limit_gb"] is not None and st["job_limit_gb"] <= 8.0 + 1e-9


def test_caps_read_back_from_kernel():
    res, err = _run(_guarded("""
        import src._memguard as mg
        emit({"status": mg.status(), "job": job_limits()})
    """), _env(MEMGUARD_GB=1, MEMGUARD_JOB_GB=2))
    st, job = res["status"], res["job"]
    assert job["ok"] and job["size"] == 144 and job["struct_size"] == 144     # x64 layout
    assert job["flags"] & 0x300 == 0x300                    # PROCESS_MEMORY (0x100) + JOB_MEMORY (0x200)
    assert job["proc_gb"] == pytest.approx(1.0)
    assert job["job_gb"] == pytest.approx(2.0)
    assert st["active"] and st["limit_gb"] == pytest.approx(1.0) and st["job_limit_gb"] == pytest.approx(2.0)
    assert "WARNING" not in err


def test_defaults_are_4_and_8_gb():
    res, err = _run(_guarded("emit(job_limits())"), _env())
    assert res["proc_gb"] == pytest.approx(4.0) and res["job_gb"] == pytest.approx(8.0)
    assert "WARNING" not in err


# ==================================================================================================
# 2. Per-process cap
# ==================================================================================================
def test_per_process_cap_gives_memoryerror_and_process_recovers():
    res, _ = _run(_guarded("""
        emit({"small": try_alloc(0.2), "big": try_alloc(0.7), "after": try_alloc(0.2)})
    """), _env(MEMGUARD_GB=0.5, MEMGUARD_JOB_GB=1))
    assert res == {"small": "ok", "big": "MemoryError", "after": "ok"}


def test_per_process_cap_numpy():
    # numpy itself costs ~0.35 GB here, so use a 1 GB cap
    res, _ = _run(_guarded("""
        import numpy as np
        out = {}
        for gb in (0.2, 1.2):
            try:
                a = np.ones(int(gb * 2**30), dtype=np.uint8); del a; out[str(gb)] = "ok"
            except MemoryError:
                out[str(gb)] = "MemoryError"
        emit(out)
    """), _env(MEMGUARD_GB=1, MEMGUARD_JOB_GB=2))
    assert res == {"0.2": "ok", "1.2": "MemoryError"}


# ==================================================================================================
# 3. Whole-job cap: parent + children add up
# ==================================================================================================
def test_job_cap_counts_parent_plus_subprocess():
    # per-process 0.75 GB, whole job 1.0 GB. The parent holds 0.6 GB; the child asks for 0.5 GB,
    # which is fine for the child's own per-process cap, but parent + child > 1.0 GB -> refused.
    # Control: the same child request after the parent frees its block succeeds.
    child = _guarded("emit({'alloc': try_alloc(0.5), 'status': __import__('src')._memguard.status()})")
    res, _ = _run(_guarded(f"""
        import subprocess
        CHILD = {child!r}
        def run_child():
            r = subprocess.run([sys.executable, "-c", CHILD], capture_output=True, text=True, timeout=120)
            line = [l for l in r.stdout.splitlines() if l.startswith("RESULT=")][-1]
            return json.loads(line[7:])
        held = bytearray(int(0.6 * 2**30))
        with_held = run_child()
        del held
        without = run_child()
        emit({{"with_held": with_held, "without": without}})
    """), _env(MEMGUARD_GB=0.75, MEMGUARD_JOB_GB=1.0))
    assert res["with_held"]["alloc"] == "MemoryError", res
    assert res["without"]["alloc"] == "ok", res
    st = res["without"]["status"]
    assert st["nested"] and st["limit_gb"] == pytest.approx(0.75) and st["job_limit_gb"] == pytest.approx(1.0)


def test_loky_worker_capped_and_reports_parent_cap():
    res, _ = _run(_guarded("""
        from joblib import Parallel, delayed
        def work(gb):
            import src
            return {"alloc": try_alloc(gb), "status": src._memguard.status(), "pid": os.getpid()}
        out = Parallel(n_jobs=2, backend="loky")(delayed(work)(gb) for gb in (0.2, 1.2))
        emit(out)
    """), _env(MEMGUARD_GB=1, MEMGUARD_JOB_GB=2))
    small, big = res
    assert small["alloc"] == "ok" and big["alloc"] == "MemoryError"
    for w in res:
        st = w["status"]
        assert st["active"] and st["nested"], st
        assert st["limit_gb"] == pytest.approx(1.0) and st["job_limit_gb"] == pytest.approx(2.0), st


def test_loky_workers_share_the_job_cap(tmp_path):
    # per-process 1 GB, whole job 1.5 GB. Three loky workers each try to HOLD 0.55 GB at the same time
    # (they wait for each other via marker files). 3 x 0.55 = 1.65 GB > 1.5 GB, so at least one must be
    # refused - and it must be the JOB cap that refused it (its own usage + 0.55 stays under 1 GB).
    res, _ = _run(_guarded(f"""
        from joblib import Parallel, delayed
        SYNC = {str(tmp_path)!r}
        def work(i):
            import src
            base = private_gb()
            try:
                held = bytearray(int(0.55 * 2**30)); got = "ok"
            except MemoryError:
                held = None; got = "MemoryError"
            open(os.path.join(SYNC, "w%d" % i), "w").close()
            t0 = time.time()
            while len(os.listdir(SYNC)) < 3 and time.time() - t0 < 90:
                time.sleep(0.1)
            del held
            return {{"alloc": got, "base_gb": base}}
        emit(Parallel(n_jobs=3, backend="loky")(delayed(work)(i) for i in range(3)))
    """), _env(MEMGUARD_GB=1, MEMGUARD_JOB_GB=1.5), timeout=300)
    fails = [w for w in res if w["alloc"] == "MemoryError"]
    assert fails, f"all three loky workers got 0.55 GB under a 1.5 GB job cap: {res}"
    for w in fails:
        assert w["base_gb"] + 0.55 < 1.0, f"failure may be the per-process cap, not the job cap: {w}"


# ==================================================================================================
# 4. Nesting: children can only tighten; status() reports the effective cap
# ==================================================================================================
def _child_status_code():
    return _guarded("""
        import src._memguard as mg
        emit({"status": mg.status(), "job": job_limits(), "alloc": try_alloc(0.7)})
    """)


def _parent_runs_child(child_caps):
    """Code for a parent that starts one child with `child_caps` in its environment and emits its result."""
    return _guarded(f"""
        import subprocess
        env = dict(os.environ); env.update({child_caps!r})
        r = subprocess.run([sys.executable, "-c", {_child_status_code()!r}], env=env,
                           capture_output=True, text=True, timeout=120)
        line = [l for l in r.stdout.splitlines() if l.startswith("RESULT=")][-1]
        emit({{"child": json.loads(line[7:]), "child_stderr": r.stderr}})
    """)


def test_child_can_tighten_caps():
    res, _ = _run(_parent_runs_child({"MEMGUARD_GB": "0.5", "MEMGUARD_JOB_GB": "1"}),
                  _env(MEMGUARD_GB=1, MEMGUARD_JOB_GB=2))
    st = res["child"]["status"]
    assert st["nested"] and st["parent_limit_gb"] == pytest.approx(1.0)
    assert st["limit_gb"] == pytest.approx(0.5) and st["job_limit_gb"] == pytest.approx(1.0)
    assert res["child"]["alloc"] == "MemoryError"        # 0.7 GB > the child's own 0.5 GB


def test_child_cannot_loosen_caps_and_reports_effective():
    res, _ = _run(_parent_runs_child({"MEMGUARD_GB": "3", "MEMGUARD_JOB_GB": "6"}),
                  _env(MEMGUARD_GB=0.5, MEMGUARD_JOB_GB=1))
    st = res["child"]["status"]
    assert st["nested"]
    assert st["limit_gb"] == pytest.approx(0.5) and st["job_limit_gb"] == pytest.approx(1.0), st
    assert res["child"]["alloc"] == "MemoryError"        # kernel enforces the parent's 0.5 GB


def test_memguard_off_ignored_in_guarded_child():
    res, _ = _run(_parent_runs_child({"MEMGUARD_OFF": "1"}), _env(MEMGUARD_GB=0.5, MEMGUARD_JOB_GB=1))
    st = res["child"]["status"]
    assert st["active"] and st["nested"], st
    assert st["limit_gb"] == pytest.approx(0.5) and st["job_limit_gb"] == pytest.approx(1.0), st
    assert "MEMGUARD_OFF" in st["reason"]
    assert "WARNING" in res["child_stderr"] and "MEMGUARD_OFF" in res["child_stderr"]
    assert res["child"]["alloc"] == "MemoryError"


@pytest.mark.xfail(strict=True, reason=(
    "DEFECT: install() reads only the IMMEDIATE parent job's caps, and creates its own job with the "
    "REQUESTED caps rather than the effective (smaller) ones. So two levels down (e.g. a loky worker of a "
    "subprocess that set a larger MEMGUARD_GB) status() reports the middle process's requested caps, "
    "not the effective grandparent caps. Fix: create the own job with min(requested, parent) caps."))
def test_grandchild_reports_effective_cap():
    # top: 0.5 / 1 GB.  middle: env 2 / 4 GB (reports 0.5 / 1 correctly).  grandchild: inherits 2 / 4 env.
    middle = _parent_runs_child({})          # the grandchild inherits the middle's env (2 / 4)
    res, _ = _run(_guarded(f"""
        import subprocess
        env = dict(os.environ); env.update({{"MEMGUARD_GB": "2", "MEMGUARD_JOB_GB": "4"}})
        r = subprocess.run([sys.executable, "-c", {middle!r}], env=env, capture_output=True, text=True,
                           timeout=240)
        line = [l for l in r.stdout.splitlines() if l.startswith("RESULT=")][-1]
        emit(json.loads(line[7:]))
    """), _env(MEMGUARD_GB=0.5, MEMGUARD_JOB_GB=1), timeout=300)
    gc = res["child"]
    assert gc["alloc"] == "MemoryError"                  # the kernel DOES enforce 0.5 GB ...
    assert gc["status"]["limit_gb"] == pytest.approx(0.5), gc["status"]       # ... status() should say so
    assert gc["status"]["job_limit_gb"] == pytest.approx(1.0), gc["status"]


# ==================================================================================================
# 5. Bad settings fall back to the defaults with a warning (each child is nested in this test
#    process's 4 / 8 GB job, so we read the child's OWN job back from the kernel, not status()).
# ==================================================================================================
BAD = ["inf", "-inf", "nan", "NaN", "-1", "0", "1e30", "abc", "1e400", "0x10", "100"]


@pytest.mark.parametrize("value", BAD)
def test_bad_memguard_gb_falls_back_to_4(value):
    res, err = _run(_guarded("emit(job_limits())"), _env(MEMGUARD_GB=value))
    assert res["proc_gb"] == pytest.approx(4.0) and res["job_gb"] == pytest.approx(8.0)
    assert "WARNING" in err and "MEMGUARD_GB" in err


@pytest.mark.parametrize("value", BAD + ["0.4"])
def test_bad_memguard_job_gb_falls_back_to_8(value):
    res, err = _run(_guarded("emit(job_limits())"), _env(MEMGUARD_JOB_GB=value))
    assert res["proc_gb"] == pytest.approx(4.0) and res["job_gb"] == pytest.approx(8.0)
    assert "WARNING" in err and "MEMGUARD_JOB_GB" in err


def test_blank_setting_means_default_without_warning():
    res, err = _run(_guarded("emit(job_limits())"), _env(MEMGUARD_GB="  ", MEMGUARD_JOB_GB=""))
    assert res["proc_gb"] == pytest.approx(4.0) and res["job_gb"] == pytest.approx(8.0)
    assert "WARNING" not in err


def test_job_cap_below_process_cap_is_raised_to_process_cap():
    # Documented behaviour: the whole-job cap is never smaller than one process's cap.
    res, _ = _run(_guarded("emit(job_limits())"), _env(MEMGUARD_GB=1, MEMGUARD_JOB_GB=0.5))
    assert res["proc_gb"] == pytest.approx(1.0) and res["job_gb"] == pytest.approx(1.0)


# ==================================================================================================
# 6. Install failures are loud
# ==================================================================================================
def _fail_env(calls):
    return _env(MEMGUARD_GB=1, MEMGUARD_JOB_GB=2, TEST_FAIL_CALLS=json.dumps(calls))


@pytest.mark.parametrize("calls", [
    {"IsProcessInJob": 0, "CreateJobObjectW": 8},
    {"IsProcessInJob": 0, "SetInformationJobObject": 87},
    {"IsProcessInJob": 0, "AssignProcessToJobObject": 5},
], ids=["create", "set", "assign"])
def test_install_failure_top_level_warns_and_reports_inactive(calls):
    res, err = _run(_fake_k32("emit(src._memguard.status())"), _fail_env(calls))
    assert res["active"] is False
    assert "WARNING" in err and "NOT protected" in err


def test_assign_failure_when_nested_falls_back_to_parent_cap():
    res, _ = _run(_fake_k32("emit(src._memguard.status())"), _fail_env({"AssignProcessToJobObject": 5}))
    assert res["active"] and res["nested"]
    assert res["limit_gb"] == pytest.approx(4.0) and res["job_limit_gb"] == pytest.approx(8.0)  # this test process's caps


@pytest.mark.xfail(strict=True, reason=(
    "DEFECT (minor): when CreateJobObject or SetInformationJobObject fails inside a guarded parent, "
    "status() says active=False / limit None and stderr says 'NOT protected', although the parent's cap "
    "still applies. Only the AssignProcessToJobObject failure path falls back to the parent cap."))
@pytest.mark.parametrize("calls", [{"CreateJobObjectW": 8}, {"SetInformationJobObject": 87}],
                         ids=["create", "set"])
def test_create_or_set_failure_when_nested_reports_parent_cap(calls):
    res, _ = _run(_fake_k32("emit(src._memguard.status())"), _fail_env(calls))
    assert res["active"] and res["limit_gb"] == pytest.approx(4.0), res


def test_memguard_off_top_level_disables():
    # Simulated top-level process (IsProcessInJob faked to False). The process is really still inside
    # this test's job, so nothing is unprotected.
    env = _fail_env({"IsProcessInJob": 0})
    env["MEMGUARD_OFF"] = "1"
    res, _ = _run(_fake_k32("emit(src._memguard.status())"), env)
    assert res["active"] is False and "MEMGUARD_OFF" in res["reason"]


# ==================================================================================================
# 7. Misc
# ==================================================================================================
def test_install_twice_is_a_no_op():
    res, _ = _run(_guarded("""
        import src._memguard as mg
        first = mg.status()
        second = mg.install(limit_gb=0.3, job_limit_gb=0.6)   # already active -> ignored
        emit({"first": first, "second": second, "job": job_limits()})
    """), _env(MEMGUARD_GB=1, MEMGUARD_JOB_GB=2))
    assert res["first"] == res["second"]
    assert res["job"]["proc_gb"] == pytest.approx(1.0)


def test_breakaway_from_job_is_refused():
    # A child cannot escape the guard with CREATE_BREAKAWAY_FROM_JOB (the job has no BREAKAWAY_OK flag).
    res, _ = _run(_guarded("""
        import subprocess
        try:
            subprocess.run([sys.executable, "-c", "pass"], creationflags=0x01000000, timeout=60)
            emit({"breakaway": "allowed"})
        except OSError as e:
            emit({"breakaway": "refused", "winerror": getattr(e, "winerror", None)})
    """), _env(MEMGUARD_GB=1, MEMGUARD_JOB_GB=2))
    assert res["breakaway"] == "refused"
