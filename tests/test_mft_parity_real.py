"""
Tests for sandbox/mft/parity/real/parity_real.py: the C++ `ml_trainer inventory` command must agree bit for bit with
src/bot/inventory.py (allocate + orders) on the REAL decision steps of the v2 backtest.

What is checked
  * the comparison itself has power: a 1-ulp change, a -0.0 instead of 0.0, a missing row, a changed key are all caught
  * the Python replay gives hand-computed numbers on a tiny step (so the replay is not just agreeing with itself)
  * the C++ exe gives those same numbers on that tiny file
  * the real sets (main, extra_hedged, extra_capacity_x25): C++ == recorded python_out.csv == Python replay, every row
    (skipped when the exe or the input files are missing)
  * the saved report (sandbox/mft/parity/real/report.json), if present, says exact agreement
"""
import src  # noqa: F401  (always first: puts this process under the memory cap)

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
MOD_PATH = ROOT / "sandbox" / "mft" / "parity" / "real" / "parity_real.py"
EXE = ROOT / "cpp" / "ml_trainer" / "build" / "ml_trainer.exe"


def _load():
    spec = importlib.util.spec_from_file_location("parity_real_under_test", MOD_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pr = _load() if MOD_PATH.exists() else None
pytestmark = pytest.mark.skipif(pr is None, reason="sandbox/mft/parity/real/parity_real.py not found")

# one tiny step, hand-computed (part_cap 0.02, gross cap 800k, neutral_tol 1 = off)
#   MGM : net +50,000, holds 0,      limit 30,000, hour volume 1,000,000
#         -> clipped to 30,000; increase 30,000; room 800,000 -> target 30,000; order cap 0.02*1e6 = 20,000 -> order 20,000
#   WYNN: net 0,       holds +10,000, limit 40,000, hour volume 100,000
#         -> decrease to 0; order -10,000 but cap 0.02*1e5 = 2,000 -> order -2,000
#   RRR : net -5,000,  holds 0,      limit 0,      hour volume 500,000
#         -> clipped to 0 by the limit (zero limit means no new risk); target 0, order 0
TINY_STEPS = (
    "step_id,stock,net_usd,current_usd,limit_usd,hour_usd_volume_now\n"
    "s1,MGM,50000,0,30000,1000000\n"
    "s1,WYNN,0,10000,40000,100000\n"
    "s1,RRR,-5000,0,0,500000\n"
)
TINY_PARAMS = "key,value\ngross_cap_usd,800000\npart_cap,0.02\nneutral_tol,1\n"
TINY_EXPECT = {"MGM": (30000.0, 20000.0), "WYNN": (0.0, -2000.0), "RRR": (0.0, 0.0)}


def _write_tiny(tmp_path):
    (tmp_path / "steps.csv").write_text(TINY_STEPS, encoding="utf-8")
    (tmp_path / "params.csv").write_text(TINY_PARAMS, encoding="utf-8")
    return tmp_path / "steps.csv", tmp_path / "params.csv"


# ---------------------------------------------------------------------------------------------
# The comparison has power
# ---------------------------------------------------------------------------------------------
def _pair():
    t = np.array([0.0, 1.5, -2.25, 1e5 / 3.0])
    o = np.array([0.0, 1.5, 0.0, -7.0])
    return t, o


def test_identical_arrays_are_exact():
    t, o = _pair()
    keys = [("s", "A"), ("s", "B"), ("s", "C"), ("s", "D")]
    r = pr.compare_arrays("a", (t, o), "b", (t.copy(), o.copy()), keys, list(keys))
    assert r["exact"] and r["rows_with_any_mismatch"] == 0


def test_one_ulp_difference_is_caught():
    t, o = _pair()
    t2 = t.copy()
    t2[3] = np.nextafter(t2[3], np.inf)                      # smallest possible change
    r = pr.compare_arrays("a", (t, o), "b", (t2, o), None, None)
    assert not r["exact"] and r["target_bit_mismatches"] == 1 and r["order_bit_mismatches"] == 0
    assert r["max_abs_diff_target"] < 1e-10                  # a tolerance test would have passed this


def test_negative_zero_is_caught():
    t, o = _pair()
    o2 = o.copy()
    o2[0] = -0.0
    r = pr.compare_arrays("a", (t, o), "b", (t, o2), None, None)
    assert not r["exact"] and r["order_bit_mismatches"] == 1 and r["max_abs_diff_order"] == 0.0


def test_missing_row_and_changed_key_are_caught():
    t, o = _pair()
    assert not pr.compare_arrays("a", (t, o), "b", (t[:3], o[:3]), None, None)["exact"]
    k1 = [("s", "A"), ("s", "B"), ("s", "C"), ("s", "D")]
    k2 = [("s", "A"), ("s", "B"), ("s", "C"), ("s", "E")]
    assert not pr.compare_arrays("a", (t, o), "b", (t, o), k1, k2)["exact"]


def test_g17_prints_no_negative_zero_and_round_trips():
    assert pr.g17(-0.0) == "0"
    for x in (1e5 / 3.0, 0.1 + 0.2, 123456789.12345679, 5e-324, 1.7976931348623157e308):
        assert float(pr.g17(x)) == x


# ---------------------------------------------------------------------------------------------
# Hand-computed tiny step: Python replay, then the C++ exe
# ---------------------------------------------------------------------------------------------
def test_python_replay_matches_hand_numbers(tmp_path):
    steps, params = _write_tiny(tmp_path)
    ids, stocks, vals, groups = pr.read_steps(steps)
    t, o = pr.python_core(stocks, vals, groups, pr.read_params(params))
    for i, s in enumerate(stocks):
        assert (t[i], o[i]) == TINY_EXPECT[s], s


@pytest.mark.skipif(not EXE.exists(), reason="ml_trainer.exe not built")
def test_cpp_matches_hand_numbers(tmp_path):
    steps, params = _write_tiny(tmp_path)
    out = tmp_path / "out.csv"
    rc, _, err = pr.run_cpp(EXE, steps, params, out)
    assert rc == 0, err
    ids, stocks, t, o = pr.load_out(out)
    assert ids == ["s1"] * 3
    for i, s in enumerate(stocks):
        assert (t[i], o[i]) == TINY_EXPECT[s], s


# ---------------------------------------------------------------------------------------------
# The real sets
# ---------------------------------------------------------------------------------------------
def _have(folder):
    return all((folder / fn).exists() for fn in ("steps.csv", "params.csv", "python_out.csv"))


@pytest.mark.skipif(not EXE.exists(), reason="ml_trainer.exe not built")
@pytest.mark.parametrize("name", ["main", "extra_hedged", "extra_capacity_x25"])
def test_real_set_cpp_equals_python_every_row(name, tmp_path):
    folder = pr.SETS[name]
    if not _have(folder):
        pytest.skip(f"inputs of set {name} not found")
    for fn in ("steps.csv", "params.csv", "python_out.csv"):  # work on copies: another job may rewrite the originals
        shutil.copyfile(folder / fn, tmp_path / fn)
    rc, _, err = pr.run_cpp(EXE, tmp_path / "steps.csv", tmp_path / "params.csv", tmp_path / "cpp_out.csv")
    assert rc == 0, err

    ids, stocks, vals, groups = pr.read_steps(tmp_path / "steps.csv")
    params = pr.read_params(tmp_path / "params.csv")
    assert len(ids) > 1000 and len(groups) > 250             # a real run, not a stub
    c_ids, c_st, c_t, c_o = pr.load_out(tmp_path / "cpp_out.csv")
    r_ids, r_st, r_t, r_o = pr.load_out(tmp_path / "python_out.csv")
    keys = list(zip(ids, stocks))
    assert list(zip(c_ids, c_st)) == keys and list(zip(r_ids, r_st)) == keys

    cmp_cpp = pr.compare_arrays("cpp", (c_t, c_o), "recorded", (r_t, r_o))
    assert cmp_cpp["exact"], cmp_cpp["examples"]
    replay = pr.python_core(stocks, vals, groups, params)    # the Python rules run again, here
    cmp_rep = pr.compare_arrays("replay", replay, "recorded", (r_t, r_o))
    assert cmp_rep["exact"], cmp_rep["examples"]
    assert pr.text_identical(tmp_path / "cpp_out.csv", tmp_path / "python_out.csv")


@pytest.mark.skipif(not EXE.exists(), reason="ml_trainer.exe not built")
def test_real_main_set_exercises_the_hard_branches(tmp_path):
    """'Exact' only means something if the steps are not all trivial: the three sets together must hit the room-sharing,
    neutrality, limit-clip, flip and participation-cap branches many times."""
    tot = {}
    seen = 0
    for name in ("main", "extra_hedged", "extra_capacity_x25"):
        folder = pr.SETS[name]
        if not _have(folder):
            continue
        ids, stocks, vals, groups = pr.read_steps(folder / "steps.csv")
        params = pr.read_params(folder / "params.csv")
        for k, v in pr.coverage(stocks, vals, groups, params).items():
            tot[k] = tot.get(k, 0) + v
        seen += 1
    if seen < 3:
        pytest.skip("not all three real sets are present")
    for branch in ("room_short_partial_or_zero_grant", "two_or_more_compete_for_room", "neutral_side_scaled",
                   "limit_clips_a_net", "flip_through_zero", "decrease_or_flatten", "order_capped_by_volume"):
        assert tot[branch] >= 10, (branch, tot[branch])


# ---------------------------------------------------------------------------------------------
# The saved report
# ---------------------------------------------------------------------------------------------
def test_saved_report_says_exact():
    path = ROOT / "sandbox" / "mft" / "parity" / "real" / "report.json"
    if not path.exists():
        pytest.skip("report.json not written yet (run parity_real.py)")
    rep = json.loads(path.read_text(encoding="utf-8"))
    assert rep["all_exact"] is True
    names = {s["set"] for s in rep["sets"]}
    assert "main" in names
    for s in rep["sets"]:
        assert s["cpp_vs_recorded"]["rows_compared"] == s["rows"] > 0
        assert s["cpp_vs_recorded"]["target_bit_mismatches"] == 0 and s["cpp_vs_recorded"]["order_bit_mismatches"] == 0
        assert s["power_check_one_bit"]["rows_with_any_mismatch"] == 1
