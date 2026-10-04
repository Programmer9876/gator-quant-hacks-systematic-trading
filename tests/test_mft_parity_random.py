"""
test_mft_parity_random.py -- random parity of src/bot/inventory.py (allocate + orders) against the
C++ `ml_trainer inventory` subcommand (contracts C1 / C2).

What is checked (plain words):
  * 20,000 random steps (+ 17 hand-written edge steps per params set, 8 params sets) go through both
    implementations; every target_usd and order_usd must agree BIT FOR BIT (stricter than 1e-9);
  * the random steps really reach the hard branches (zero limits, zero volume, decreases only,
    sign flips, room exhausted in the middle of the serving order, ties, neutrality on both sides...);
  * the order of the rows across steps in the file does not change any answer;
  * the test has teeth: a C++ adder that does not copy CPython's compensated sum disagrees on some
    steps, and deliberately broken copies of cmd_inventory.cpp ("mutants") are caught;
  * the shrinker cuts a failing step down to a minimal case.
The driver lives in sandbox/mft/parity/random/parity_random.py (generator, runner, shrinker).
The C++ program is NOT rebuilt here: a copy of cpp/ml_trainer/build/ml_trainer.exe is used.
"""
import src  # noqa: F401  (project rule: every python process imports src first)

import importlib.util
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "sandbox" / "mft" / "parity" / "random"
EXE = ROOT / "cpp" / "ml_trainer" / "build" / "ml_trainer.exe"

pytestmark = pytest.mark.skipif(
    not EXE.exists() or not (HERE / "parity_random.py").exists(),
    reason="ml_trainer.exe not built or sandbox/mft/parity/random not present")


def load(name):
    """Import sandbox/mft/parity/random/<name>.py by path (sandbox is not a package)."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    spec = importlib.util.spec_from_file_location(f"mft_parity_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def pr():
    return load("parity_random")


@pytest.fixture(scope="module")
def report(pr, tmp_path_factory):
    """One full run: 20,000 random steps over 8 params sets (about 5 seconds)."""
    return pr.run_all(20000, 20261004, tmp_path_factory.mktemp("parity"), sensitivity=True, log=lambda *_: None)


# ---------------------------------------------------------------------------------------------
# the main claim
# ---------------------------------------------------------------------------------------------
def test_python_and_cpp_agree_exactly(report):
    assert report["mismatches"] == [], (
        f"{len(report['mismatches'])} numbers differ; first: {report['mismatches'][:3]}; "
        f"minimal case: {report.get('minimal_case')}")


def test_size_of_the_run(report):
    assert report["random_steps"] == 20000
    assert report["total_steps"] >= 20000 + 8 * 17          # + the hand cases of every params set
    assert report["rows"] >= 20000
    assert [s["set"] for s in report["sets"]] == ["default", "neutral_off", "neutral_zero", "tight_gross",
                                                   "huge_gross", "zero_gross", "part_cap_1", "part_cap_0"]
    assert all(s["mismatching_values"] == 0 for s in report["sets"])


def test_random_steps_reach_the_hard_branches(report):
    need = ["decrease_only", "flip_request", "partial_grant(room_short)", "zero_grant(room_exhausted)",
            "ratio_tie", "room_negative", "neutral_scaled_long", "neutral_scaled_short", "zero_limit",
            "zero_volume", "held_no_signal", "net_clipped_to_limit", "order_capped_by_volume",
            "decrease_partial", "single_stock"]
    cov = report["coverage"]
    thin = {k: cov.get(k, 0) for k in need if cov.get(k, 0) < 100}
    assert not thin, f"branches hit by fewer than 100 steps: {thin}"
    for kind in ("zero_limit", "zero_volume", "all_decrease", "flip", "room_short", "ties", "boundary",
                 "neutral_edge", "extreme", "extra_current", "neg_zero", "many_stocks", "generic", "hand"):
        assert report["kinds"].get(kind, 0) > 0, kind


def test_row_order_across_steps_does_not_matter(report):
    assert report["interleave_identical"] is True


# ---------------------------------------------------------------------------------------------
# does the test have teeth?
# ---------------------------------------------------------------------------------------------
def test_plain_loop_adder_is_detected(report):
    """CPython >= 3.12 sums floats with compensation; a plain C++ loop must disagree on some steps."""
    if report["py_sum"] != 1:
        pytest.skip("python < 3.12: plain sum is the reference")
    assert report["sensitivity_plain_sum_steps_differing"] > 0


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not found")
def test_broken_copies_of_the_cpp_are_caught(tmp_path):
    """Build the unbroken copy and two broken ones; the unbroken must agree, the broken must not."""
    mc = load("mutation_check")
    names = ["none", "tie_reverse", "neutral_ge"]
    with ThreadPoolExecutor(3) as pool:
        res = list(pool.map(lambda n: mc.check_mutant(n, 2000, build_dir=tmp_path), names))
    out = {n: r for n, r in zip(names, res)}
    assert out["none"][0] == 0, "the unbroken copy built by mutation_check must agree exactly"
    assert out["tie_reverse"][0] > 0
    assert out["neutral_ge"][0] > 0


# ---------------------------------------------------------------------------------------------
# the shrinker (what we show if a mismatch is ever found)
# ---------------------------------------------------------------------------------------------
def test_shrinker_on_a_synthetic_failure(pr):
    rows = [["MGM", 111111.0, 5e4, 3e5, 1e8], ["RRR", 77777.7, 0.0, 2e5, 1e7], ["WYNN", -2e5, -1e5, 3e5, 1e8],
            ["BYD", 123456.789, 0.0, 9e5, 1e9], ["LVS", 1.0, 2.0, 3.0, 4.0]]
    # "bad" iff the step has an RRR row with a non-zero net AND a BYD row
    is_bad = lambda rs: any(r[0] == "RRR" and r[1] != 0 for r in rs) and any(r[0] == "BYD" for r in rs)  # noqa: E731
    small, _checks = pr.shrink(rows, is_bad)
    assert sorted(r[0] for r in small) == ["BYD", "RRR"]
    byd = next(r for r in small if r[0] == "BYD")
    assert byd[1:] == [0.0, 0.0, 0.0, 0.0]                  # everything not needed became 0
    rrr = next(r for r in small if r[0] == "RRR")
    assert rrr[1] != 0 and rrr[2:] == [0.0, 0.0, 0.0]


def test_shrinker_on_a_planted_mismatch_through_the_real_cpp(pr, tmp_path, monkeypatch):
    """Plant a wrong Python (every target +1 dollar): the real C++ run flags it and shrink() leaves 1 stock."""
    params = {"gross_cap_usd": 800000.0, "part_cap": 0.05, "neutral_tol": 0.05}
    exe, _info = pr.prepare_exe(tmp_path, EXE)
    rows = [["MGM", 111111.0, 5e4, 3e5, 1e8], ["WYNN", -2e5, -1e5, 3e5, 1e8], ["RRR", 77777.7, 0.0, 2e5, 1e7]]
    assert not pr.mismatch_in_one_step(rows, params, exe, tmp_path)          # the real Python agrees
    real = pr.py_solve
    monkeypatch.setattr(pr, "py_solve", lambda rs, p: [(t + 1.0, o) for t, o in real(rs, p)])
    assert pr.mismatch_in_one_step(rows, params, exe, tmp_path)
    small, checks = pr.shrink(rows, lambda rs: pr.mismatch_in_one_step(rs, params, exe, tmp_path), 100)
    assert len(small) == 1 and checks <= 100
    assert all(x == 0.0 for x in small[0][1:])


def test_hand_cases_are_what_they_say(pr):
    """A few hand cases checked by hand against the contract text (not only 'both programs agree')."""
    p = {"gross_cap_usd": 1000.0, "part_cap": 1.0, "neutral_tol": 1.0}      # neutrality off, orders unclipped
    big = 1e15
    # least allocated first by |current|/limit: RRR 300/3000 = 0.1 is served before WYNN 200/400 = 0.5
    rows = [["WYNN", 400.0, 200.0, 400.0, big], ["RRR", 1000.0, 300.0, 3000.0, big]]
    (w_t, w_o), (r_t, r_o) = pr.py_solve(rows, p)
    # used = 200 + 300 = 500, room = 500; RRR (ratio 0.1) first: wants 700, gets 500 -> 800; WYNN gets 0 -> 200
    assert (r_t, w_t) == (800.0, 200.0) and (r_o, w_o) == (500.0, 0.0)
    # exact tie: equal ratios are served by stock name, so BYD (not MGM) gets the only room
    rows = [["MGM", 400.0, 0.0, 400.0, big], ["BYD", 400.0, 0.0, 400.0, big]]
    (m_t, _), (b_t, _) = pr.py_solve(rows, {"gross_cap_usd": 400.0, "part_cap": 1.0, "neutral_tol": 1.0})
    assert (b_t, m_t) == (400.0, 0.0)
    # a sign flip with no room (WYNN holds the whole 1000 of gross): MGM goes flat, the short is not opened
    rows = [["MGM", -50.0, 600.0, 900.0, big], ["WYNN", 1000.0, 1000.0, 1000.0, big]]
    (m_t, m_o), (w_t, _) = pr.py_solve(rows, {"gross_cap_usd": 1000.0, "part_cap": 1.0, "neutral_tol": 1.0})
    assert m_t == 0.0 and m_o == -600.0 and w_t == 1000.0
    # zero limit: flatten, never open
    rows = [["MGM", 300.0, 200.0, 0.0, big], ["WYNN", 300.0, 0.0, 0.0, big]]
    assert [t for t, _o in pr.py_solve(rows, p)] == [0.0, 0.0]
