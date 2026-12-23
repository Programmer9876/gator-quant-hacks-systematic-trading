"""Runs the engine's own checks (cpp/cme_engine/tests, about 6,000 of them) as part of the Python test suite."""
from __future__ import annotations

import subprocess

import pytest

from src.cme import engine


def test_the_engine_passes_its_own_checks():
    if engine.binary() is None:
        pytest.skip("cme_engine is not built and cannot be built here")
    exe = engine.binary().with_name(engine.binary().name.replace("cme_engine", "cme_tests"))
    if not exe.is_file():
        pytest.skip(f"{exe.name} is not built: bash cpp/cme_engine/build.sh")
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=900)
    assert r.returncode == 0 and " 0 failed" in r.stdout, r.stdout + r.stderr
