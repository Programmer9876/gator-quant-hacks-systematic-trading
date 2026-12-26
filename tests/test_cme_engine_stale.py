"""engine.binary() of src/cme/engine.py takes no program that differs from its sources. Made-up files, nothing is compiled."""
import os
from types import SimpleNamespace

import pytest

from src.cme import engine


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Two sources and a header saved at second 100; a build from 200 (first object ready) to 230 (program linked)."""
    monkeypatch.delenv("CME_ENGINE", raising=False)
    monkeypatch.setattr(engine, "HOME", tmp_path)

    def put(name: str, second: int):
        f = tmp_path / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("x")
        os.utime(f, (second, second))
    for name, second in {"src/main.cpp": 100, "src/sim.cpp": 100, "src/sim.hpp": 100, "build/obj/main.o": 200, "build/obj/sim.o": 215, "build/obj/test_sim.o": 90,
                         "build/cme_engine": 230}.items():
        put(name, second)
    return put


def test_a_fresh_engine_is_taken_and_an_old_one_refused(home, tmp_path):
    assert engine.binary() == tmp_path / "build" / "cme_engine"
    home("src/sim.hpp", 231)
    with pytest.raises(RuntimeError, match="older than its sources"):
        engine.binary()


@pytest.mark.parametrize("second", [205, 220])
def test_a_source_saved_during_the_build_makes_the_engine_old(home, second):
    home("src/sim.cpp", second)                                 # while it was compiled, and while the program was put together
    with pytest.raises(RuntimeError, match="was saved"):
        engine.binary()


def test_the_code_of_a_source_that_is_gone_is_refused(home):
    home("build/obj/gone.o", 200)
    with pytest.raises(RuntimeError, match="taken away"):
        engine.binary()


def test_an_engine_without_its_pieces_is_judged_by_its_own_date(home, tmp_path):
    for f in (tmp_path / "build" / "obj").iterdir():            # built in another way
        f.unlink()
    assert engine.binary() is not None


def test_a_build_during_which_a_source_was_saved_is_no_build(home, monkeypatch):
    def build(*a, **k):
        saved()
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(engine.subprocess, "run", build)
    saved = lambda: None                                        # noqa: E731
    engine.build_engine()
    saved = lambda: home("src/sim.cpp", 201)                    # noqa: E731
    with pytest.raises(RuntimeError, match="saved during the build"):
        engine.build_engine()
