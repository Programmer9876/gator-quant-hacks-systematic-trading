"""
Tests that need the owner's private files are SKIPPED on a computer that does not have them, with the name of the file.

The public repository holds code only (.gitignore). Without this file about 1,400 tests of a fresh clone end red for that
reason alone, and a real error is lost among them. Only two causes count, everything else stays red:
  * FileNotFoundError for a file of this project that is private by the rules below and really is not there;
  * a missing optional package (requirements-optional.txt) or a private one of this project.
On the owner's computer (data/model_data.csv is there) nothing is skipped here: a file that is missing there is an error.
"""
import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PRIVATE_FOLDERS = ("data", "results", "docs", "notes", "examples", "_framework")
PRIVATE_TABLES = (".csv", ".parquet", ".json", ".npz", ".txt", ".html", "")    # outputs (and their folders) in sandbox/
PRIVATE_NAMES = ("credentials.json", ".env", "HANDOFF.md", "get_market_data.py")
OPTIONAL_PACKAGES = ("databento",)
PRIVATE_PACKAGES = ("examples", "src.credit")
OWNERS_COMPUTER = (ROOT / "data" / "model_data.csv").exists()


@pytest.fixture(autouse=True)
def lock_as_before():
    """The programs that open the locked years do it for their own run (os.environ). A test that calls one must not leave the lock open for all tests after it."""
    before = os.environ.get("CME_HOLDOUT")
    yield
    if before is None:
        os.environ.pop("CME_HOLDOUT", None)
    else:
        os.environ["CME_HOLDOUT"] = before


def private_file(path) -> str | None:
    """The path inside the project if this is a private file that is not on this computer, else None."""
    full = Path(os.path.abspath(ROOT / os.fsdecode(path)))
    if not full.is_relative_to(ROOT) or full.exists():
        return None
    rel = full.relative_to(ROOT)
    private = rel.parts and (rel.parts[0] in PRIVATE_FOLDERS or rel.name in PRIVATE_NAMES
                             or (rel.parts[0] == "sandbox" and rel.suffix in PRIVATE_TABLES)
                             or rel.as_posix().startswith("tests/fixtures/ml_fail_"))     # saved failing cases: tables
    return rel.as_posix() if private else None


def what_is_missing(error) -> str | None:
    """Walk from the error to its causes; the private file or optional package that is missing, or None."""
    seen = set()
    while error is not None and id(error) not in seen and not OWNERS_COMPUTER:
        seen.add(id(error))
        if isinstance(error, ModuleNotFoundError):
            name = error.name or ""
            if name.split(".")[0] in OPTIONAL_PACKAGES:
                return f"the optional package {name}"
            if any(name == p or name.startswith(p + ".") for p in PRIVATE_PACKAGES):
                return f"the private package {name}"
        if isinstance(error, FileNotFoundError):
            named = [error.filename] if isinstance(error.filename, (str, bytes, os.PathLike)) else []
            for path in named + re.findall(re.escape(str(ROOT)) + r"[/\\][^\s'\",;]+", str(error)):
                if private_file(path):
                    return f"the private file {private_file(path)}"
        error = error.__cause__ or error.__context__
    return None


def _skip(report, error, where, line) -> None:
    missing = what_is_missing(error) if report.outcome == "failed" or hasattr(report, "wasxfail") else None
    if missing:
        report.outcome = "skipped"
        report.longrepr = (str(where), line, f"Skipped: needs {missing}")
        if hasattr(report, "wasxfail"):          # an expected failure that never came to its check proves nothing
            del report.wasxfail


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    if call.excinfo is not None:
        _skip(outcome.get_result(), call.excinfo.value, item.path, (item.location[1] or 0) + 1)


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    outcome = yield
    report = outcome.get_result()
    call = getattr(report, "call", None)
    if call is not None and call.excinfo is not None:
        _skip(report, call.excinfo.value, collector.path, 0)
