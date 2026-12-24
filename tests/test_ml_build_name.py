"""
test_ml_build_name.py -- both ways to build the C++ trainer must give the file name that Python looks for.

The bug this guards against: a CMake build on Linux or macOS was called "ml_trainer", while every caller looks for
"ml_trainer.exe". Nothing failed; the project silently fell back to the slow Python trainer and skipped the parity tests.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CPP = ROOT / "cpp" / "ml_trainer"


def test_build_script_writes_the_name_python_looks_for():
    assert "build/ml_trainer.exe" in (CPP / "build.sh").read_text(encoding="utf-8")


@pytest.mark.skipif(not shutil.which("cmake") or not (shutil.which("make") or shutil.which("ninja")), reason="cmake not installed")
def test_cmake_build_has_the_same_name(tmp_path):
    r = subprocess.run(["cmake", "-S", str(CPP), "-B", str(tmp_path)], capture_output=True, text=True)
    if r.returncode != 0 and "CMAKE_CXX_COMPILER" in r.stderr:
        pytest.skip("no C++ compiler")
    assert r.returncode == 0, r.stderr[-1500:]
    # The link step names the output file; nothing has to be compiled for this test.
    texts = [f.read_text(encoding="utf-8", errors="replace") for pat in ("**/link.txt", "build.ninja", "*.vcxproj") for f in tmp_path.glob(pat)]
    assert any("ml_trainer.exe" in t or "<TargetExt>.exe" in t.replace(" ", "") or ">.exe</TargetExt>" in t for t in texts)
