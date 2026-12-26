"""
engine.py -- finds, builds and runs the C++ engine (cpp/cme_engine) from Python.

    from src.cme import engine
    engine.run("rules", panel=stem, out=stem2)            # same as  cme_engine rules --panel stem --out stem2
    table = engine.read_table(file)                        # a days x markets table written by the engine

The program is searched in this order: $CME_ENGINE, cpp/cme_engine/build/cme_engine, the same with .exe (Windows). If it is
missing it is built once with build.sh (needs g++). An engine that is older than its sources is refused: after a pull the old
program would go on with the old traders and nobody would notice.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ROOT

HOME = ROOT / "cpp" / "cme_engine"


def binary(build: bool = True) -> Path | None:
    """Path of the engine; builds it when missing. None when it is missing and cannot be built."""
    # An engine named by hand is used as it is.
    given = os.environ.get("CME_ENGINE")
    if given:
        if not Path(given).is_file():           # never fall back silently to another engine than the one asked for
            raise FileNotFoundError(f"CME_ENGINE={given} is not a file")
        return Path(given)
    for p in (HOME / "build" / "cme_engine", HOME / "build" / "cme_engine.exe"):
        if p.is_file():
            if p.stat().st_mtime < max(f.stat().st_mtime for f in (HOME / "src").iterdir()):
                raise RuntimeError(f"{p} is older than its sources, build it again: bash cpp/cme_engine/build.sh")
            return p
    if not build or not shutil.which("g++") or not shutil.which("bash"):
        return None
    build_engine()
    return binary(build=False)


def build_engine() -> None:
    """Compile the engine from the sources in this repository (again)."""
    r = subprocess.run(["bash", str(HOME / "build.sh")], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"building cme_engine failed:\n{r.stdout[-1500:]}\n{r.stderr[-3000:]}")


def run(command: str, *flags: str, threads: int | None = None, **options) -> str:
    """Run one engine command and return what it prints. Options: name=value -> --name value ('_' becomes '-')."""
    exe = binary()
    if exe is None:
        raise FileNotFoundError("cme_engine is not built: bash cpp/cme_engine/build.sh  (needs g++ with C++20)")
    args = [str(exe), command] + [f"--{f}" for f in flags]
    for k, v in options.items():
        args += ["--" + k.replace("_", "-"), str(v)]
    env = dict(os.environ) | ({"OMP_NUM_THREADS": str(threads)} if threads else {})
    r = subprocess.run(args, capture_output=True, text=True, env=env, cwd=ROOT)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(args)}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return r.stdout


def read_table(path: Path | str, made_from: int | None = None) -> np.ndarray:
    """A days x markets table: two int32 (rows, columns), then doubles row by row. A forecast ends with the fingerprint of the panel it was made from:
    with made_from = panel_id(panel) another one, or none, is an error. A table of another panel has the wrong days, even if it has the same size."""
    n, k = np.fromfile(path, "<i4", 2)
    if made_from is not None and table_id(path) != made_from:
        raise ValueError(f"{path} was not made from this panel")
    return np.fromfile(path, "<f8", int(n) * int(k), offset=8).reshape(n, k)


def table_id(path: Path | str) -> int | None:
    """The fingerprint at the end of a forecast; None for any other table."""
    n, k = np.fromfile(path, "<i4", 2)
    mark = np.fromfile(path, "<u8", 1, offset=8 + 8 * int(n) * int(k))
    return int(mark[0]) if len(mark) else None


def panel_id(p: dict) -> int:
    """The fingerprint that the engine gives a panel (Panel::id in panel.cpp); half a second for a million numbers."""
    from src.cme.data import FIELDS
    letters = [w for names in (p["sym"], p["cls"]) for x in names for w in (*x.encode(), 256)]
    numbers = [np.ascontiguousarray(p[k], "<f8").view("<u8").ravel().tolist() for k in ("mult", "tick", "fee", "hs", *FIELDS)]
    h, full = 1, (1 << 64) - 1
    for part in ([int(d) for d in p["dates"].strftime("%Y%m%d")], letters, *numbers):
        for w in part:
            h = ((h ^ w) + 0x9E3779B97F4A7C15) & full
            h = ((h ^ (h >> 30)) * 0xBF58476D1CE4E5B9) & full
            h = ((h ^ (h >> 27)) * 0x94D049BB133111EB) & full
            h ^= h >> 31
    return h


def write_table(path: Path | str, x: np.ndarray) -> None:
    with open(path, "wb") as f:
        f.write(np.array(x.shape, "<i4").tobytes())
        f.write(np.ascontiguousarray(x, "<f8").tobytes())


def read_series(path: Path | str) -> pd.DataFrame:
    """Daily series written by the engine (first column = date yyyymmdd)."""
    x = pd.read_csv(path)
    return x.set_index(pd.to_datetime(x.pop("date").astype(str), format="%Y%m%d"))
