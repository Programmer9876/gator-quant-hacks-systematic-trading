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
import sys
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
    if r.stderr:                                # warnings
        print(r.stderr, end="", file=sys.stderr)
    return r.stdout


def read_table(path: Path | str) -> np.ndarray:
    """A days x markets table: two int32 (rows, columns), then doubles row by row. (Forecasts end with a fingerprint of the
    panel they were made from, which only the engine uses.)"""
    n, k = np.fromfile(path, "<i4", 2)
    return np.fromfile(path, "<f8", int(n) * int(k), offset=8).reshape(n, k)


def write_table(path: Path | str, x: np.ndarray) -> None:
    with open(path, "wb") as f:
        f.write(np.array(x.shape, "<i4").tobytes())
        f.write(np.ascontiguousarray(x, "<f8").tobytes())


def read_series(path: Path | str) -> pd.DataFrame:
    """Daily series written by the engine (first column = date yyyymmdd)."""
    x = pd.read_csv(path)
    return x.set_index(pd.to_datetime(x.pop("date").astype(str), format="%Y%m%d"))
