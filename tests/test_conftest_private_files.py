"""tests/conftest.py must skip only for missing private files: a real error stays red (checked in small projects of their own)."""
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]
CONFTEST = Path(__file__).with_name("conftest.py").read_text(encoding="utf-8")


def outcomes(pytester, code, **expected):
    pytester.mkpydir("src")
    folder = pytester.mkdir("tests")
    (folder / "conftest.py").write_text(CONFTEST, encoding="utf-8")
    (folder / "test_x.py").write_text("import pathlib, pytest, sys\nROOT = pathlib.Path(__file__).resolve().parents[1]\nsys.path.insert(0, str(ROOT))\n" + code, encoding="utf-8")
    result = pytester.runpytest_subprocess("-q", "-rs", "-p", "no:cacheprovider", "tests/test_x.py")
    result.assert_outcomes(**expected)
    return result


@pytest.mark.parametrize("code", [
    "def test_a(): open(ROOT / 'data/prices.csv')",
    "def test_a(): (ROOT / 'docs/DECISIONS.md').read_text()",
    "def test_a(): open(ROOT / 'sandbox/mft/ml/features.parquet', 'rb')",
    "def test_a(): open(ROOT / '_framework/starter/dual_ma.py')",
    "def test_a(): open(ROOT / 'tests/fixtures/ml_fail_x/data.csv')",
    "def test_a(): raise FileNotFoundError(f'minute files missing in {ROOT}/data/raw')",
    "def test_a():\n    try: open(ROOT / 'results/x.json')\n    except OSError as e: raise ValueError('cannot start') from e",
    "@pytest.fixture\ndef f(): return open(ROOT / 'data/x.csv')\ndef test_a(f): pass",
    "@pytest.mark.xfail(strict=True)\ndef test_a(): open(ROOT / 'data/x.csv')",
])
def test_a_missing_private_file_skips_the_test_and_names_the_file(pytester, code):
    outcomes(pytester, code, skipped=1).stdout.re_match_lines([r".*needs the private file \w+/.*"])


@pytest.mark.parametrize("code", ["TABLE = open(ROOT / 'data/x.csv')\ndef test_a(): pass", "import databento\ndef test_a(): pass",
                                  "import examples.synthetic_demo\ndef test_a(): pass", "from src.credit import x\ndef test_a(): pass"])
def test_a_whole_file_is_skipped_when_it_cannot_be_read_in(pytester, code):
    outcomes(pytester, code, skipped=1).stdout.fnmatch_lines(["*needs the *"])


@pytest.mark.parametrize("code, expected", [
    ("def test_a(): open(ROOT / 'src/engine.py')", {"failed": 1}),                                     # code of the project
    ("def test_a(tmp_path): open(tmp_path / 'data' / 'x.csv')", {"failed": 1}),                        # a file of the test itself
    ("def test_a(): assert (ROOT / 'data/x.csv').exists()", {"failed": 1}),
    ("def test_a(): assert 1 == 2", {"failed": 1}),
    ("def test_a(): raise KeyError('data/x.csv')", {"failed": 1}),
    ("def test_a(): open(ROOT / 'sandbox/mft/core.py')", {"failed": 1}),
    ("def test_a():\n    p = ROOT / 'data/there.csv'; p.parent.mkdir(); p.write_text('x')\n    raise FileNotFoundError(2, 'gone', str(p))", {"failed": 1}),
    ("def test_a(): open(ROOT / 'tests/fixtures/other/data.csv')", {"failed": 1}),
    ("import no_such_package\ndef test_a(): pass", {"errors": 1}),
    ("import src.engine\ndef test_a(): pass", {"errors": 1}),                                          # code of the project
    ("import examples_of_mine\ndef test_a(): pass", {"errors": 1}),
    ("@pytest.mark.xfail\ndef test_a(): assert 0", {"xfailed": 1}),
    ("@pytest.mark.xfail(strict=True)\ndef test_a(): pass", {"failed": 1}),
    ("def test_a(): pass", {"passed": 1}),
])
def test_everything_else_keeps_its_result(pytester, code, expected):
    outcomes(pytester, code, **expected)


def test_on_the_owners_computer_a_missing_file_is_an_error(pytester):
    pytester.mkdir("data").joinpath("model_data.csv").write_text("month\n")
    outcomes(pytester, "def test_a(): open(ROOT / 'data/prices.csv')", failed=1)
