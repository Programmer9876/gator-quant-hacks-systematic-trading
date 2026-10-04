"""
Independent tester checks for job "thesis_draft" (docs/THESIS.md).

Run:  python -m pytest tests/test_thesis_draft_review.py -q

What this does, in plain words:
  Every number the thesis quotes should be traceable to a results/data file.
  Each test below re-reads the SOURCE file (not a cached copy) and checks the
  thesis text against it. So if the source is regenerated (e.g. the event study
  is re-run), these tests will flag the thesis as stale until it is updated.

Offline and read-only: no network, no writes, nothing outside this project.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
THESIS_PATH = ROOT / "docs" / "THESIS.md"


# ---------------------------------------------------------------- helpers
@pytest.fixture(scope="module")
def thesis() -> str:
    if not THESIS_PATH.exists():
        pytest.skip("docs/THESIS.md not written yet")
    return THESIS_PATH.read_text(encoding="utf-8")


def section(text: str, start_heading: str, end_heading: str | None = None) -> str:
    """Return the text between two headings (end exclusive)."""
    i = text.index(start_heading)
    j = text.index(end_heading, i) if end_heading else len(text)
    return text[i:j]


def body_and_refs(text: str) -> tuple[str, str]:
    i = text.index("## References")
    return text[:i], text[i:]


def read_csv(rel: str) -> pd.DataFrame:
    p = ROOT / rel
    if not p.exists():
        pytest.skip(f"{rel} missing")
    return pd.read_csv(p)


def read_quoted(rel: str) -> pd.DataFrame:
    """Round 4: the thesis states its numbers come from the frozen copy in results/thesis_snapshot/ (MANIFEST.md).
    For volatile timing tables, check the thesis against that frozen copy; live drift is reported separately by
    test_live_tables_drifted_from_snapshot (non-blocking)."""
    man = ROOT / "results/thesis_snapshot/MANIFEST.md"
    if man.exists():
        for live, snap in re.findall(r"\| `([^`]+)` \| `([^`]+)` \|", man.read_text(encoding="utf-8")):
            if live == rel and (ROOT / snap).exists():
                return pd.read_csv(ROOT / snap)
    return read_csv(rel)


# ---------------------------------------------------------------- structure
REQUIRED_HEADINGS = [
    "## Abstract", "## 1. Introduction", "## 2. Data", "## 3. Information Timing",
    "## 4. Methodology", "## 5. Casino-Plane ML", "## 6. Factor Library",
    "## 7. Trained Model", "## 8. Results", "## 9. Capacity", "## 10. Holdout",
    "## 11. Limitations", "## 12. Conclusion", "## References",
]


def test_required_sections_present_in_order(thesis):
    pos = [thesis.find(h) for h in REQUIRED_HEADINGS]
    assert all(p >= 0 for p in pos), [h for h, p in zip(REQUIRED_HEADINGS, pos) if p < 0]
    assert pos == sorted(pos), "sections out of order"


def test_placeholders_for_uncomputed_results(thesis):
    # Abstract, sleeves, combined/capacity, trained model, liquidity, holdout, conclusion
    # must be placeholders until those results exist.
    for heading, nxt in [("## Abstract", "## 1."), ("### 8.2", "### 8.3"), ("### 8.3", "### 8.4"),
                         ("## 10. Holdout", "## 11."), ("## 12. Conclusion", "## References")]:
        assert "{{RESULT:" in section(thesis, heading, nxt), f"{heading} has no placeholder"


def test_no_holdout_numbers_reported(thesis):
    # No Sharpe / drawdown number should be attached to any 2025+ period.
    hits = re.findall(r"(?:2025|2026)[^.\n]{0,60}Sharpe[^.\n]{0,20}\d\.\d", thesis)
    assert not hits, hits


# ---------------------------------------------------------------- citations
def test_numbered_citations_complete(thesis):
    body, refs = body_and_refs(thesis)
    cited = {int(n) for grp in re.findall(r"\[(\d+(?:\]\[\d+)*)\]", body) for n in grp.split("][")}
    defined = {int(n) for n in re.findall(r"^\[(\d+)\]", refs, flags=re.M)}
    assert defined == set(range(1, max(defined) + 1)), "gap in reference numbering"
    assert cited <= defined, f"cited but undefined: {sorted(cited - defined)}"
    unused = defined - cited
    # References may be listed for software/methods without an in-text marker,
    # but flag it so the builder can decide.
    if unused:
        pytest.xfail(f"references never cited in body text: {sorted(unused)}")


def test_methods_papers_named_in_plan_are_cited(thesis):
    # notes/ANALYSIS_PLAN.md "FINAL DELIVERABLE - THESIS" names these method papers.
    _, refs = body_and_refs(thesis)
    refs = " ".join(refs.split())  # titles wrap across lines
    must = ["Newey", "Benjamini", "Deflated Sharpe", "Probability of Backtest Overfitting",
            "Dawid", "Snorkel", "Almgren", "Hoerl", "Zou", "Friedman", "Platt", "Zadrozny",
            "Efron", "nsch", "OpenSky"]
    missing = [m for m in must if m not in refs]
    assert not missing, missing
    if "Little" not in refs:
        pytest.xfail("Little (1961) is named in ANALYSIS_PLAN's method list but not cited")


def test_ngcb_source_matches_build_script(thesis):
    """src/step0d_strip_gaming.py downloads NGCB GRI PDFs from gaming.nv.gov directly;
    the thesis should cite that URL, not only 'via UNLV [verify]'."""
    script = (ROOT / "src" / "step0d_strip_gaming.py").read_text(encoding="utf-8")
    assert "gaming.nv.gov" in script
    _, refs = body_and_refs(thesis)
    ref5 = re.search(r"^\[5\].*?(?=^\[6\])", refs, flags=re.M | re.S).group(0)
    assert "gaming.nv.gov" in ref5, "reference [5] does not give the NGCB URL actually used"


def test_verify_markers_not_needed_where_catalog_has_url(thesis):
    """factor_catalog.csv already carries source_url for LVCVA and DICJ; the task said to
    use it, so a [verify] marker there is avoidable (non-blocking)."""
    cat = read_csv("data/factor_catalog.csv")
    _, refs = body_and_refs(thesis)
    avoidable = []
    for ref_no, prefix in [(7, "lvcva_"), (8, "macau_")]:
        urls = cat.loc[cat.factor.str.startswith(prefix), "source_url"].dropna()
        entry = re.search(rf"^\[{ref_no}\].*?(?=^\[{ref_no + 1}\])", refs, flags=re.M | re.S).group(0)
        if len(urls) and "[verify" in entry:
            avoidable.append(ref_no)
    if avoidable:
        pytest.xfail(f"[verify] used although factor_catalog.csv has the URL: refs {avoidable}")


# ---------------------------------------------------------------- data section numbers
def test_reproduced_correlations_match_csv(thesis):
    fr = read_csv("results/tables/findings_reproduction.csv")
    fr = fr[fr.window == "full_available_through_dev_end"]
    for _, r in fr.iterrows():
        if r.signal == "hold_luck":
            assert f"{r.our_value:.4f}" in thesis
            continue
        row = re.search(rf"`{r.signal}` \| `{r.target}` \|[^\n]*\*\*{r.our_value:.4f}\*\* \| {int(r.n)}",
                        thesis)
        assert row, f"reproduction row {r.signal}/{r.target} missing or wrong"


def test_hold_luck_investigation_numbers(thesis):
    txt = (ROOT / "results" / "hold_luck_investigation.md").read_text(encoding="utf-8")
    for s in ["3.4604", "3.8578", "16 combinations"]:
        assert s in txt
    assert "3.4604" in thesis and "3.8578" in thesis and "16-combination" in thesis


def test_vision_parser_numbers(thesis):
    txt = (ROOT / "results" / "vision_vs_parser.md").read_text(encoding="utf-8")
    for n in ["905", "463", "17 ", "6 TFMSC"]:
        assert n in txt
    for n in ["905", "463", "17 cells", "591-page"]:
        assert n in thesis


def test_half_spreads_match_csv(thesis):
    hs = read_csv("data/half_spread.csv").set_index("symbol")
    assert f"{hs.loc['MGM', 'median_eff_half_spread_bps']:.2f} bps for" in thesis
    assert f"{hs.loc['WYNN', 'median_eff_half_spread_bps']:.2f} bps" in thesis


def test_release_calendar_claims(thesis):
    rc = read_csv("data/release_calendar.csv")
    assert len(rc) == 140 and "140" in thesis
    assert int(rc.ngcb_flagged.sum()) == 0
    late = rc.set_index("data_month").ngcb_public
    assert late["2024-10"] == "2024-12-04" and late["2024-11"] == "2025-01-10"
    assert "2024-12-04" in thesis and "2025-01-10" in thesis


def test_factor_group_counts_sum(thesis):
    cat = read_csv("data/factor_catalog.csv")
    assert len(cat) == 195 and "195-factor" in thesis
    groups = {"airport_": 38, "lvcva_": 26, "macau_": 6, "extra_": 71, "mkt_": 54}
    for p, n in groups.items():
        assert (cat.factor.str.startswith(p)).sum() == n, p


def test_databento_spend_is_a_past_snapshot(thesis):
    m = re.search(r"\*\*\$(\d+\.\d\d)\*\* of the owner-approved \$125 cap", thesis)
    assert m
    log = read_csv("data/raw/databento/spend_log.csv")
    assert float(m.group(1)) <= log.cost.sum() + 1e-6 <= 125


# ---------------------------------------------------------------- event study (Step 1)
def _primary(ols: pd.DataFrame) -> pd.DataFrame:
    return ols[(ols.run_family == "real_event") & (ols.window == "close(R-1)->close(R+1)_primary")
               & (ols.regressor_set == "raw")]


def test_event_study_sample_size_matches(thesis):
    ols = read_csv("results/tables/event_study_ols.csv")
    n = int(_primary(ols).n_obs.iloc[0])
    s81 = section(thesis, "### 8.1", "### 8.2")
    assert f"N={n} releases" in s81, f"thesis N does not match event_study_ols.csv N={n}"


def test_event_study_joint_table_matches(thesis):
    ols = read_csv("results/tables/event_study_ols.csv")
    joint = _primary(ols)
    joint = joint[joint.spec == "joint"].set_index("term")
    s81 = section(thesis, "### 8.1", "### 8.2")
    for term in ["strip_total_win_yoy", "bacc_handle_yoy", "hold_luck"]:
        t, p = joint.loc[term, "t_stat"], joint.loc[term, "p_value"]
        assert re.search(rf"`{term}` \|[^|]*\| {t:.2f} \| {p:.3f} \|", s81), \
            f"{term}: expected t={t:.2f}, p={p:.3f}"
    r2 = joint.r_squared.iloc[0]
    # accept 3 or 4 decimals (round 2: thesis writes R² = 0.0256)
    assert f"R² = {r2:.3f}" in s81 or f"R² = {r2:.4f}" in s81, f"expected R² = {r2:.4f}"


def test_event_study_max_t_matches(thesis):
    ols = read_csv("results/tables/event_study_ols.csv")
    prim = _primary(ols)
    prim = prim[prim.term != "const"]
    max_t = prim.t_stat.abs().max()
    assert f"**{max_t:.2f}**" in section(thesis, "### 8.1", "### 8.2"), f"max|t|={max_t:.2f}"


def test_event_study_robustness_claim_is_true(thesis):
    """Thesis says the gate 'held up across every robustness check'. That is only true if
    no robustness-variant slope has |t| >= 1.5 on the primary window."""
    ols = read_csv("results/tables/event_study_ols.csv")
    # Round 3 fix: robustness rows label the primary window "primary_2d", not
    # "close(R-1)->close(R+1)_primary", so the old filter matched nothing (test was vacuous).
    rob = ols[ols.run_family.str.startswith("robust") & (ols.term != "const")
              & ols.window.str.contains("primary")]
    assert len(rob), "no robustness rows found - window label changed again?"
    breaches = rob[rob.t_stat.abs() >= 1.5]
    if "held up across every robustness check" in thesis:
        assert breaches.empty, breaches[["run_family", "term", "t_stat"]].to_string()


def test_variance_ratio_matches_and_caveat_present(thesis):
    vr = read_csv("results/tables/event_study_variance_ratio.csv").set_index("group")
    ratio = float(vr.loc["ratio_release_over_other", "var_hedged_ret"])
    s81 = section(thesis, "### 8.1", "### 8.2")
    assert f"{ratio:.2f}×" in s81, f"variance ratio should be {ratio:.2f}x"
    if "excl_3_largest_release_moves" in vr.index:
        # Source shows the ratio collapses without 3 outliers -> thesis must not call it 'real'.
        assert "outlier" in s81.lower(), "thesis omits the outlier-driven caveat"
        assert "does* show something real" not in s81


# ---------------------------------------------------------------- correlation sweep (Step 5)
def test_sweep_headline_numbers(thesis):
    sw = read_csv("results/tables/corr_sweep.csv")
    elig = sw[(sw.n >= 12) & sw.pearson_r.notna()]
    top = read_csv("results/tables/corr_sweep_top.csv")
    for n in [len(sw), len(elig), len(top), round(0.05 * len(elig))]:
        assert f"{n:,}" in thesis, n
    assert sw.data_mined.all()


def test_sweep_category_table_columns_are_correct(thesis):
    sw = read_csv("results/tables/corr_sweep.csv")
    e = sw[(sw.n >= 12) & sw.pearson_r.notna()]
    s6 = section(thesis, "## 6.", "## 7.")
    for cat, g in e.groupby("category"):
        tested = len(g)
        q10 = int((g.q_bh < 0.10).sum())
        both = int(((g.q_bh < 0.10) & (g.split_half_same_sign == True)).sum())  # noqa: E712
        row = re.search(rf"\| `{cat}` \| ([\d,]+) \| ([\d,]+) \| ([\d,]+) \|", s6)
        assert row, f"category {cat} missing from table"
        got = [int(x.replace(",", "")) for x in row.groups()]
        assert got == [tested, q10, both], f"{cat}: thesis {got} vs source {[tested, q10, both]}"


# ---------------------------------------------------------------- Python vs C++ (Step 7)
def test_ml_parity_case_count_and_status(thesis):
    ml = read_csv("results/tables/ml_py_vs_cpp.csv")
    assert (ml.status == "PASS").all()
    assert f"{len(ml)} test" in thesis or f"{len(ml)}\ntest" in thesis


def test_ml_parity_max_diff_bound_is_true(thesis):
    ml = read_csv("results/tables/ml_py_vs_cpp.csv")
    lin = ml[ml.kind.str.contains("ridge|enet|logit")]
    actual = lin.max_abs_diff.max()
    # exponent is written in superscript digits, which regex \d does not match
    m = re.search(r"agree to at most ~?\**(\d(?:\.\d+)?)×10⁻([⁰¹²³⁴⁵⁶⁷⁸⁹]+)", thesis)
    assert m, "parity bound sentence not found"
    stated = float(m.group(1)) * 10 ** (-int(m.group(2).translate(str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789"))))
    assert actual <= stated * 1.5, f"thesis says ~{stated:g}, actual max is {actual:.3g}"


def test_ml_thread_scaling_numbers(thesis):
    ml = read_quoted("results/tables/ml_py_vs_cpp.csv").set_index("case")
    g = ml.loc["gbm_threads"]
    assert f"{g.cpp_time_s_1thread:.3f}s" in thesis and f"{g.cpp_time_s_allthreads:.3f}s" in thesis


def test_speed_table_placeholder_vs_existing_benchmark(thesis):
    """results/tables/ml_perf_benchmark.csv already holds a Python/C++ 1t/6t/12t table;
    the thesis still shows only a placeholder (non-blocking)."""
    if (ROOT / "results/tables/ml_perf_benchmark.csv").exists() and \
            "ml_perf_benchmark" not in thesis:
        pytest.xfail("ml_perf_benchmark.csv exists but is not referenced in §7.3")


def test_gpu_benchmark_numbers_match_plan(thesis):
    plan = (ROOT / "notes" / "ANALYSIS_PLAN.md").read_text(encoding="utf-8")
    for s in ["10.3 s", "1.04 s", "9.9", "6e-7", "1/32"]:
        assert s in plan
    for s in ["10.3s", "1.04s", "9.9×", "6×10⁻⁷"]:
        assert s in thesis


# ---------------------------------------------------------------- casino-plane ground truth
def test_opensky_numbers_consistent_with_report(thesis):
    rep = (ROOT / "data" / "opensky" / "validation_report.md").read_text(encoding="utf-8")
    matched = re.search(r"fully matched \(dwell known\): (\d+)", rep).group(1)
    assert f"{int(matched):,}" in thesis
    biz = re.search(r"bizjet: OpenSky-2019 n=\d+ median=([\d.]+)h", rep).group(1)
    s52 = section(thesis, "### 5.2", "### 5.3")
    assert f"{float(biz):.2f} hours" in s52 or f"{float(biz):.2f}h" in s52, \
        f"bizjet median for the {matched}-visit sample is {biz}h"


def test_adsb_dwell_flag_matches_current_report(thesis):
    rep = (ROOT / "data" / "opensky" / "validation_report.md").read_text(encoding="utf-8")
    m = re.search(r"ADS-B-2023-24 n=\d+ median=([\d.]+)h", rep)
    if m and float(m.group(1)) > 0.5 and "~0.01h" in thesis:
        pytest.fail(f"thesis quotes ADS-B median ~0.01h; current report shows {m.group(1)}h")


def test_dwell_sim_claims_match_csv(thesis):
    sim = read_csv("data/dwell/sim_validation.csv")
    lo, hi = sim.l1_recovery_error.min(), sim.l1_recovery_error.max()
    assert f"{lo:.2f}–{hi:.2f}" in thesis
    typ = sim[sim.arrival_rate.str.startswith("typical")].fit_share_sameday
    assert 0.28 <= typ.min() and typ.max() <= 0.32 + 1e-9
    if "small-airport-scale\" regime and the long-dwell tail are\nrecovered less precisely" in thesis \
            or "regime and the long-dwell tail are" in thesis:
        thin = sim[sim.arrival_rate.str.startswith("thin")].set_index("years").l1_recovery_error
        typ_l1 = sim[sim.arrival_rate.str.startswith("typical")].set_index("years").l1_recovery_error
        assert (thin >= typ_l1).all(), \
            f"thin regime is NOT uniformly worse: thin={thin.round(3).to_dict()} typical={typ_l1.round(3).to_dict()}"


# ---------------------------------------------------------------- paths
ALLOWED_MISSING = {"docs/SOURCES.md", "results/tables/link_check.csv", "src/lib/ledger.py", "src/bot/"}


def test_backticked_project_paths_exist(thesis):
    paths = set(re.findall(r"`((?:data|docs|results|src|notes|tests|cpp)/[^`\s:]+)`", thesis))
    missing = sorted(p for p in paths if p not in ALLOWED_MISSING and not (ROOT / p).exists()
                     and "<" not in p and "*" not in p
                     and not p.endswith(".as_of"))  # code reference, not a path
    assert not missing, missing


# =====================================================================================
# ROUND 2 checks (independent tester, 2026-10-03).
# Each test re-reads the current source file. "flat()" collapses line wraps so a phrase
# that the markdown splits over two lines still matches.
# Tests that end in pytest.xfail(...) are NON-BLOCKING notes; plain failures are blocking.
# =====================================================================================
def flat(text: str) -> str:
    return " ".join(text.split())


def _num_after(pattern: str, text: str) -> float | None:
    m = re.search(pattern, text)
    return float(m.group(1)) if m else None


# ---------------------------------------------------------------- event study, round 2
def test_placebo_max_t_matches_placebo_table(thesis):
    """§8.1 quotes a placebo 'max |t|'. Compare with the primary-window, raw-regressor
    placebo regressions in results/tables/event_study_placebo_ols.csv (joint + one-at-a-time)."""
    pl = read_csv("results/tables/event_study_placebo_ols.csv")
    prim = pl[(pl.window == "close(R-1)->close(R+1)_primary") & (pl.regressor_set == "raw")
              & (pl.term != "const")]
    actual = prim.t_stat.abs().max()
    s81 = flat(section(thesis, "### 8.1", "### 8.2"))
    stated = _num_after(r"placebo[^.]*?max \|t\| = (\d+\.\d+)", s81)
    assert stated is not None, "placebo max |t| sentence not found"
    assert abs(stated - actual) < 0.006, \
        f"thesis placebo max|t|={stated}, placebo table (primary window, raw) max|t|={actual:.2f}"


def test_regression_count_matches_checkpoint(thesis):
    """§8.1 says 'N separate regressions run across this one script'; the checkpoint states its own count."""
    cp = (ROOT / "results" / "checkpoint_step1.md").read_text(encoding="utf-8")
    src = re.findall(r"with (\d+) regressions run across this script", cp)
    stated = re.findall(r"with (\d+) separate regressions", flat(thesis))
    if not src or not stated:
        pytest.skip("count not stated")
    assert set(stated) <= set(src), f"thesis says {stated} regressions, checkpoint says {sorted(set(src))}"


def test_gate_outlier_sensitivity_disclosed(thesis):
    """event_study_gate_sensitivity.csv: dropping the 3 largest movers pushes max|t| above the 1.5 gate.
    The checkpoint calls the gate conclusion 'SENSITIVE'/'fragile'. The thesis must disclose that."""
    gs = read_csv("results/tables/event_study_gate_sensitivity.csv")
    gs = gs[gs.term != "const"]
    worst = gs.groupby("run_family").t_stat.apply(lambda s: s.abs().max())
    if (worst >= 1.5).any():
        s81 = flat(section(thesis, "### 8.1", "### 8.2")).lower()
        assert ("gate_sensitivity" in s81 or "fragile" in s81 or "sensitive to" in s81
                or f"{worst.max():.2f}" in s81), \
            f"gate sensitivity cut reaches max|t|={worst.max():.2f} (>1.5) but §8.1 does not disclose it"


def test_variance_ratio_robust_numbers_match(thesis):
    vr = read_csv("results/tables/event_study_variance_ratio.csv").set_index("group")
    s81 = flat(section(thesis, "### 8.1", "### 8.2"))
    drop3 = float(vr.loc["excl_3_largest_release_moves", "var_hedged_ret"])
    assert f"{drop3:.2f}×" in s81, f"drop-3-outliers variance ratio is {drop3:.2f}x in the CSV"
    robust = " ".join(str(x) for x in vr.loc["robust_tests"].values)
    w = re.search(r"brown_forsythe_levene_W=([\d.]+), p=([\d.]+)", robust)
    mw = re.search(r"mann_whitney_U=[\d.]+, p=([\d.]+)", robust)
    assert f"W={w.group(1)}" in s81 and f"p={w.group(2)}" in s81, \
        f"Brown-Forsythe should be W={w.group(1)}, p={w.group(2)}"
    assert f"p={mw.group(1)}" in s81, f"Mann-Whitney p should be {mw.group(1)}"


# ---------------------------------------------------------------- holdout definition
def test_dev_sample_definition_is_current(thesis):
    """docs/DECISIONS.md D20 (and notes/ENGINE_SPEC.md rule 6) supersede D8: a DEV window must lie
    ENTIRELY on/before 2024-12-31; trades that straddle into 2025 go to the holdout."""
    dec = (ROOT / "docs" / "DECISIONS.md").read_text(encoding="utf-8")
    if "Supersedes D8" not in dec:
        pytest.skip("D20 not present")
    s36 = flat(section(thesis, "**3.6 The holdout.**", "## 4."))
    assert "allowed to exit into early 2025" not in s36, \
        "§3.6 states the superseded D8 rule (dev trades may exit in 2025); D20 says the whole window must be <= 2024-12-31"


# ---------------------------------------------------------------- sleeve spec fidelity
def test_sleeve_a_entry_rule_vs_handoff(thesis):
    """§4.1 claims the sleeves are 'reproduced exactly as specified in HANDOFF.md'. HANDOFF says
    'next hourly bar open after OPSNET release'; the thesis writes 'one-minute bar' (D3's implementation).
    That is fine only if the thesis says it is a documented deviation/operationalization."""
    handoff = flat((ROOT / "HANDOFF.md").read_text(encoding="utf-8"))
    s41 = flat(section(thesis, "### 4.1", "### 4.2"))
    if "next hourly bar open after OPSNET release" in handoff and "exactly as specified in HANDOFF" in s41:
        assert "hourly" in s41, \
            "§4.1 says 'exactly as HANDOFF' but changes HANDOFF's 'next hourly bar' to 'one-minute bar' without saying so"


# ---------------------------------------------------------------- Python vs C++ timings
def test_cpp_timing_examples_match_parity_csv(thesis):
    """§7.2 quotes 'Xs Python vs. Ys C++' examples from results/tables/ml_py_vs_cpp.csv."""
    ml = read_quoted("results/tables/ml_py_vs_cpp.csv")
    pairs = {(round(a, 2), round(b, 3)) for a, b in zip(ml.py_time_s, ml.cpp_time_s) if pd.notna(a)}
    s72 = flat(section(thesis, "### 7.2", "### 7.3"))
    quoted = re.findall(r"(\d+\.\d+)s (?:Python )?vs\. (\d+\.\d+)s", s72)
    bad = [(a, b) for a, b in quoted
           if not any(abs(float(a) - p) < 0.006 and abs(float(b) - c) < 0.0006 for p, c in pairs)]
    assert not bad, f"timing pairs not in ml_py_vs_cpp.csv: {bad}; csv pairs: {sorted(pairs)}"


def test_cpp_speedup_range_matches_parity_csv(thesis):
    ml = read_quoted("results/tables/ml_py_vs_cpp.csv").dropna(subset=["py_time_s", "cpp_time_s"])
    ratio = ml.py_time_s / ml.cpp_time_s
    m = re.search(r"roughly (\d+)–(\d+)× faster", flat(thesis))
    if not m:
        pytest.skip("no speedup range quoted")
    lo, hi = int(m.group(1)), int(m.group(2))
    assert abs(lo - ratio.min()) <= 0.15 * ratio.min() and abs(hi - ratio.max()) <= 0.15 * ratio.max(), \
        f"thesis says {lo}-{hi}x, csv ratios span {ratio.min():.1f}-{ratio.max():.1f}x"


def test_perf_benchmark_table_matches_csv(thesis):
    b = read_csv("results/tables/ml_perf_benchmark.csv")
    s73 = flat(section(thesis, "### 7.3", "### 7.4"))
    for _, r in b.iterrows():
        if "inner_cv" in r.case:
            continue  # not quoted in the thesis table
        cells = [f"{r.py_s:.3f}s", f"{r.cpp_1t_s:.3f}s", f"{r.cpp_6t_s:.3f}s", f"{r.cpp_12t_s:.3f}s",
                 f"{r.speedup_1t:.1f}×", f"{r.speedup_best:.1f}×"]
        missing = [c for c in cells if c not in s73]
        assert not missing, f"{r.case}: {missing} not found in §7.3"


def test_pbo_exact_match_claim(thesis):
    """ml_perf_benchmark.csv 'outputs_agree' for the PBO grid reports diff_cells=N. If N>0 the thesis
    must not claim an exact 0-cell match for PBO."""
    b = read_csv("results/tables/ml_perf_benchmark.csv").set_index("case")
    row = [c for c in b.index if c.startswith("pbo")]
    if not row:
        pytest.skip("no pbo row")
    n = int(re.search(r"diff_cells=(\d+)", b.loc[row[0], "outputs_agree"]).group(1))
    s73 = flat(section(thesis, "### 7.3", "### 7.4"))
    if n > 0:
        assert "exact 0-cell-difference matches for the PBO grid" not in s73, \
            f"thesis claims exact PBO match; benchmark reports diff_cells={n}"


def test_bootstrap_thread_columns_not_interpreted(thesis):
    """tests/test_ml_perf_determinism.py runs bootstrap/permtest ONCE single-threaded and copies that
    time into the 6t/12t columns. The thesis must not read those copies as a measured thread result."""
    src = (ROOT / "tests" / "test_ml_perf_determinism.py").read_text(encoding="utf-8")
    copied = "record(case, pt, pmb, t1, t1, t1" in src
    s73 = flat(section(thesis, "### 7.3", "### 7.4"))
    if copied:
        assert "thread-saturated" not in s73, \
            "bootstrap/permtest 6t/12t timings are copies of the 1-thread run, not measurements"


# ---------------------------------------------------------------- status claims vs repo
def test_build_status_claims_are_current(thesis):
    t = flat(thesis)
    problems = []
    if (ROOT / "src/lib/ledger.py").exists() and "`src/lib/ledger.py`, not yet built" in t:
        problems.append("says src/lib/ledger.py not yet built, but it exists")
    if any((ROOT / "src/bot").glob("*.py")) and "`src/bot/`, also not yet built" in t:
        problems.append("says src/bot/ not yet built, but it has modules")
    ml_dir = ROOT / "data/ml"
    if ml_dir.exists() and any(ml_dir.iterdir()) and "`data/ml/` is currently empty" in t:
        problems.append(f"says data/ml/ is empty; it contains {sorted(p.name for p in ml_dir.iterdir())}")
    assert not problems, problems


# ---------------------------------------------------------------- ADS-B / OpenSky round 2
def test_adsb_window_coverage_matches_json(thesis):
    import json
    cov = json.loads((ROOT / "data/adsb/_window_coverage.json").read_text(encoding="utf-8"))
    w5 = cov.get("W5", {})
    have, missing = len(w5.get("have", [])), len(w5.get("missing", []))
    s52 = flat(section(thesis, "### 5.2", "### 5.3"))
    m = re.search(r"(\d) of (\d) days fetched", s52)
    if m:
        assert (int(m.group(1)), int(m.group(2))) == (have, have + missing), \
            f"thesis says {m.group(1)}/{m.group(2)} days; _window_coverage.json says {have}/{have + missing}"


def test_adsb_dwell_discrepancy_status_consistent(thesis):
    """§5.2 says the ADS-B vs OpenSky dwell discrepancy is 'now resolved'; §11 calls it 'unresolved';
    data/opensky/validation_report.md labels it PROVISIONAL (bizjet 1.36h vs 15.90h)."""
    t = flat(thesis)
    rep = (ROOT / "data/opensky/validation_report.md").read_text(encoding="utf-8")
    says_resolved = "discrepancy is now resolved" in t
    says_unresolved = "unresolved dwell-time discrepancy" in t
    assert not (says_resolved and says_unresolved), "thesis contradicts itself on the ADS-B dwell discrepancy"
    if "PROVISIONAL" in rep:
        assert not says_resolved, "source report calls the comparison PROVISIONAL; thesis calls it resolved"


def test_opensky_hard_stop_floor_value(thesis):
    doc = flat((ROOT / "docs/data/opensky_adsb_samples.md").read_text(encoding="utf-8"))
    m = re.search(r"its own (\d+)-credit hard-stop floor", doc)
    s52 = flat(section(thesis, "### 5.2", "### 5.3"))
    t = re.search(r"its own (\d+)-credit hard-stop floor", s52)
    if m and t and m.group(1) != t.group(1):
        pytest.xfail(f"non-blocking: thesis says {t.group(1)}-credit floor, source doc says {m.group(1)}")


# ---------------------------------------------------------------- attribution / wording (non-blocking)
def test_vegas_focus_directive_file_attribution(thesis):
    od = (ROOT / "notes/OWNER_DIRECTIVES.md").read_text(encoding="utf-8")
    ap = (ROOT / "notes/ANALYSIS_PLAN.md").read_text(encoding="utf-8")
    t = flat(thesis)
    if ("`notes/OWNER_DIRECTIVES.md`, \"OWNER DIRECTIVE — VEGAS FOCUS\"" in t
            and "VEGAS FOCUS" not in od and "VEGAS FOCUS" in ap):
        pytest.xfail("non-blocking: 'OWNER DIRECTIVE — VEGAS FOCUS' heading is in notes/ANALYSIS_PLAN.md, "
                     "not notes/OWNER_DIRECTIVES.md")


def test_hold_luck_explanation_not_overstated(thesis):
    inv = (ROOT / "results/hold_luck_investigation.md").read_text(encoding="utf-8")
    t = flat(thesis)
    if "4.2403" in inv and "4.24" not in t:
        pytest.xfail("non-blocking: thesis omits the investigation's closest candidate (std of YoY change in "
                     "bacc_hold = 4.24 pts) and calls 'approximate recollection' the 'most likely' explanation, "
                     "which the source lists only as one of several untested candidates")


# ---------------------------------------------------------------- reference traceability
def _project_text_corpus() -> str:
    """All small text files in the project except the thesis itself (for URL traceability)."""
    parts = []
    for sub in ["docs", "notes", "src", "data"]:
        for p in (ROOT / sub).rglob("*"):
            if p.suffix.lower() not in {".md", ".py", ".csv", ".txt", ".json"} or p == THESIS_PATH:
                continue
            try:
                if p.stat().st_size > 3_000_000:
                    continue
                parts.append(p.read_text(encoding="utf-8", errors="ignore"))
            except OSError:
                continue
    parts.append((ROOT / "HANDOFF.md").read_text(encoding="utf-8", errors="ignore"))
    return "\n".join(parts)


def test_reference_urls_traceable_to_project_files(thesis):
    """Every URL in the References list should appear in at least one project file (catalog, script
    header, docs/data/*.md, README_SOURCES...), i.e. not be invented while writing the thesis."""
    _, refs = body_and_refs(thesis)
    urls = set(re.findall(r"`(https?://[^`\s]+)`", refs))
    corpus = _project_text_corpus()
    corpus_nows = re.sub(r"\s+", "", corpus)  # URLs wrapped over two comment lines in script headers
    untraced = []
    for u in sorted(urls):
        core = u.split("{")[0].split("<")[0].rstrip("/").replace("https://www.", "").replace("https://", "")
        if core.endswith("..."):
            core = core[:-3]
        if core and core not in corpus and core not in corpus_nows:
            untraced.append(u)
    assert not untraced, f"reference URLs not found in any project file: {untraced}"


# =====================================================================================
# ROUND 3 checks (independent tester, 2026-10-03 ~04:45).
# Same rules: re-read the live source each run; plain failure = blocking, xfail = note.
# The optional network link check at the bottom only runs with THESIS_LINKCHECK=1.
# =====================================================================================
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight"]


def _s81(thesis: str) -> str:
    return flat(section(thesis, "### 8.1", "### 8.2"))


# ---------------------------------------------------------------- event study, round 3
def test_robustness_variant_numbers_match_ols(thesis):
    """§8.1 quotes SPY-hedge t=1.55 (p=0.122), MGM-only t=1.83 (p=0.067), 'five non-primary variants',
    and 'two individually cross the 1.5 threshold'."""
    ols = read_csv("results/tables/event_study_ols.csv")
    rob = ols[ols.run_family.str.startswith("robust") & (ols.term != "const")]
    s81 = _s81(thesis)
    n_fam = rob.run_family.nunique()
    assert f"Of the {WORDS[n_fam]} non-primary variants" in s81, f"source has {n_fam} robustness families"
    for fam, term in [("robust_spy_beta_hedge", "strip_total_win_yoy"), ("robust_mgm_only_leg", "hold_luck")]:
        r = rob[(rob.run_family == fam) & (rob.term == term)].iloc[0]
        assert f"t={r.t_stat:.2f} (p={r.p_value:.3f})" in s81, f"{fam}/{term}: t={r.t_stat:.2f}, p={r.p_value:.3f}"
    n_cross = int((rob.groupby("run_family").t_stat.apply(lambda s: s.abs().max()) >= 1.5).sum())
    assert f"{WORDS[n_cross]} individually cross" in s81, f"{n_cross} families cross 1.5 in the source"


def test_gate_sensitivity_numbers_match(thesis):
    """1.39 (all 8 primary specs, N=76), 1.49 (drop 2020-02, N=75), 2.05 (drop 3 largest, N=73)."""
    ols = read_csv("results/tables/event_study_ols.csv")
    prim8 = ols[(ols.run_family == "real_event") & (ols.window == "close(R-1)->close(R+1)_primary")
                & (ols.term != "const")]
    gs = read_csv("results/tables/event_study_gate_sensitivity.csv")
    gs = gs[gs.term != "const"]
    mx = gs.groupby("run_family").t_stat.apply(lambda s: s.abs().max())
    s81 = _s81(thesis)
    assert f"max |t| is {prim8.t_stat.abs().max():.2f}" in s81
    assert f"to {mx['gate_sensitivity_drop_2020_02']:.2f}" in s81
    assert f"**{mx['gate_sensitivity_drop_3_largest_moves']:.2f}**" in s81


def test_gate_scope_secondary_window_disclosed(thesis):
    """BLOCKING if missing. checkpoint_step1.md: 'Gate scope -- read this before quoting the gate.'
    ANALYSIS_PLAN's gate is 'if ALL |t| < 1.5'; over all 16 pre-registered regressions (both windows)
    2 reach |t| >= 1.5 on the secondary release-day window close(R-1)->close(R) (1.91, 1.64), so the
    checkpoint calls the gate a CLOSE CALL, 'not a clean null'. §8.1 must disclose this."""
    ols = read_csv("results/tables/event_study_ols.csv")
    sec = ols[(ols.run_family == "real_event") & (ols.window == "close(R-1)->close(R)") & (ols.term != "const")]
    hits = sec[sec.t_stat.abs() >= 1.5]
    if hits.empty:
        pytest.skip("no secondary-window crossing in the current source")
    s81 = _s81(thesis)
    mx = f"{sec.t_stat.abs().max():.2f}"
    assert mx in s81 and ("close(R-1) → close(R)" in s81 or "close(R-1)->close(R)" in s81
                          or "release-day window" in s81), \
        f"§8.1 omits that {len(hits)} pre-registered secondary-window regressions reach |t|>=1.5 (max {mx}); " \
        "checkpoint_step1.md 'Gate scope' says the gate is a close call, not a clean null"


def test_placebo_paragraph_not_self_contradictory(thesis):
    """§8.1 says the surprise-spec placebo reaches 2.01, then 'Both the real and placebo max |t| values sit
    below the 1.5 gate threshold either way' - only true for the raw spec (non-blocking wording)."""
    s81 = _s81(thesis)
    if "2.01" in s81 and "placebo max |t| values sit below the 1.5 gate threshold either way" in s81:
        pytest.xfail("non-blocking: 'below 1.5 either way' sits right after quoting a 2.01 placebo")


def test_section10_crossref_to_81_exists(thesis):
    """§10 says '§8.1 notes this [MGM-bid] split is identical by construction'. True in the data
    (with/without rows identical) but §8.1 never says it (non-blocking broken cross-reference)."""
    if "§8.1 notes this split is identical" in flat(thesis) and "identical" not in _s81(thesis):
        pytest.xfail("non-blocking: §10 points to a statement §8.1 does not contain")


# ---------------------------------------------------------------- correlation sweep (D20 rerun)
def test_sweep_numbers_in_section8_and_limitations(thesis):
    """§8.4 and §11 repeat the sweep headline numbers; they must match the live CSV too."""
    sw = read_csv("results/tables/corr_sweep.csv")
    elig = sw[(sw.n >= 12) & sw.pearson_r.notna()]
    top = read_csv("results/tables/corr_sweep_top.csv")
    s84 = flat(section(thesis, "### 8.4", "### 8.5"))
    s11 = flat(section(thesis, "## 11.", "## 12."))
    assert f"{len(elig):,} with a computable correlation" in s84 and f"{len(top):,} surviving" in s84, \
        f"§8.4 stale: source eligible={len(elig):,}, top={len(top):,}"
    assert f"~{round(0.05 * len(elig)):,} false positives among {len(elig):,}" in s11 and f"{len(top):,}" in s11, \
        f"§11 stale: source eligible={len(elig):,}, top={len(top):,}, 5%={round(0.05 * len(elig)):,}"


def test_sweep_distinct_signal_column_matches(thesis):
    sw = read_csv("results/tables/corr_sweep.csv")
    e = sw[(sw.n >= 12) & sw.pearson_r.notna()]
    s6 = section(thesis, "## 6.", "## 7.")
    for cat, g in e.groupby("category"):
        n_sig = g[(g.q_bh < 0.10) & (g.split_half_same_sign == True)].signal.nunique()  # noqa: E712
        row = re.search(rf"^\| `{cat}` \|.*\| ([\d,]+) \|\s*$", s6, flags=re.M)
        assert row and int(row.group(1)) == n_sig, \
            f"{cat}: distinct surviving signals in source = {n_sig}, thesis = {row.group(1) if row else None}"


def test_sweep_design_counts(thesis):
    sw = read_csv("results/tables/corr_sweep.csv")
    s6 = flat(section(thesis, "## 6.", "## 7."))
    assert f"{sw.signal.nunique()} candidate signals" in s6
    assert f"against {sw.target.nunique()} targets" in s6
    assert f"k = −{abs(sw.lag.min())}..+{sw.lag.max()}" in s6
    assert f"{int(sw.q_bh.notna().sum()):,}" in s6, "BH family size"
    assert set(sw.boot_ci_level.unique()) == {0.9} and "90% confidence interval" in s6


def test_sweep_d20_straddle_drop_disclosed(thesis):
    """The D20 rerun of the sweep drops items as `straddles_holdout` (checkpoint_sweep.md). Non-blocking."""
    cp = (ROOT / "results/checkpoint_sweep.md").read_text(encoding="utf-8")
    m = re.search(r"\*\*(\d+) total items dropped as `straddles_holdout`", cp)
    if m and "straddles_holdout" not in flat(section(thesis, "## 6.", "## 7.")):
        pytest.xfail(f"non-blocking: §6 does not mention the {m.group(1)} sweep items dropped under D20")


# ---------------------------------------------------------------- PBO mismatch explanation
def test_pbo_mismatch_cause_matches_project_tests(thesis):
    """BLOCKING if wrong. tests/test_ml_perf_determinism.py shows (a) C++ pbo output is byte-identical
    for 1/2/6/12 threads, and (b) the Py-vs-C++ lambda differences with 40 strategies are 1-ULP libm
    log(1.05) differences (Windows UCRT vs MinGW), PBO value itself identical. diff_cells counts
    per-combination rows (C(16,8)=12,870) + summary, not cells of the 500x40 input matrix."""
    src = (ROOT / "tests/test_ml_perf_determinism.py").read_text(encoding="utf-8")
    s73 = flat(section(thesis, "### 7.3", "### 7.4"))
    problems = []
    if "test_cpp_pbo_identical_for_1_2_6_12_threads" in src and \
            "summation-order differences across threads" in s73:
        problems.append("attributes PBO diffs to cross-thread summation order; C++ PBO is thread-invariant")
    if "libm_log_ulps" in src and "not yet root-caused" in s73:
        problems.append("says 'not yet root-caused'; test file pins it to 1-ULP libm log(1.05) differences")
    if "of the 500×40-cell grid" in s73:
        problems.append("diff_cells counts per-combination lambda rows (12,870 combos) + summary, "
                        "not 500x40 grid cells")
    assert not problems, problems


def test_benchmark_agreement_range(thesis):
    """'max prediction differences of 4.44e-16 to 1.41e-13' - the GBM row is exactly 0 (non-blocking)."""
    b = read_csv("results/tables/ml_perf_benchmark.csv")
    vals = [float(re.search(r"max\|dpred\|=([\d.e+-]+)", s).group(1)) for s in b.outputs_agree if "dpred" in s]
    s73 = flat(section(thesis, "### 7.3", "### 7.4"))
    assert "1.41×10⁻¹³" in s73 and abs(max(vals) - 1.41e-13) < 1e-15
    if min(vals) == 0 and "4.44×10⁻¹⁶ to 1.41×10⁻¹³" in s73:
        pytest.xfail("non-blocking: GBM max|dpred| is exactly 0, so the range should start at 0")


def test_ml_parity_largest_diff_case(thesis):
    ml = read_csv("results/tables/ml_py_vs_cpp.csv")
    r = ml.loc[ml.max_abs_diff.idxmax()]
    s72 = flat(section(thesis, "### 7.2", "### 7.3"))
    assert f"`{r.case}`" in s72, f"largest diff is now case {r.case}"
    exact = ml[ml.kind.str.contains("gbm|bootstrap|pbo|permtest")]
    assert (exact.max_abs_diff == 0).all(), "§7.2 says gbm/bootstrap/pbo/permtest agree exactly"


# ---------------------------------------------------------------- hardware / GPU
def test_hardware_and_gpu_claims(thesis):
    plan = flat((ROOT / "notes/ANALYSIS_PLAN.md").read_text(encoding="utf-8"))
    for s in ["i7-8750H", "15.5 GB", "Quadro P1000", "1/32"]:
        assert s in plan
    t = flat(thesis)
    for s in ["i7-8750H", "15.5 GB", "P1000", "32× slower"]:
        assert s in t
    sweep_py = ROOT / "src/lib/sweep.py"
    sweep_src = sweep_py.read_text(encoding="utf-8").lower()
    if "cupy" in sweep_src:
        # round 4: the CuPy path landing in sweep.py does not by itself make "the §6 results were produced on CPU"
        # false -- only a sweep RE-RUN after the GPU code landed would. Blocking only in that case.
        out = ROOT / "results/tables/corr_sweep.csv"
        rerun_after_gpu = out.exists() and out.stat().st_mtime > sweep_py.stat().st_mtime
        if rerun_after_gpu:
            assert "were produced on CPU, not GPU" not in t, "sweep re-run after the CuPy path landed; §7.3 says CPU"
        elif "was still pending as of this draft" in t:
            pytest.xfail("non-blocking: src/lib/sweep.py now has its CuPy path (sweep not yet re-run); §7.3's "
                         "'GPU pass ... still pending' should say 'code landed, results not yet re-run'")


# ---------------------------------------------------------------- data section, round 3
def test_corporate_event_claims(thesis):
    ce = read_csv("data/corporate_events.csv")
    t = flat(thesis)
    czr = ce[(ce.ticker == "CZR") & ce.event.str.contains("Fertitta")].iloc[0]
    assert czr.start_date == "2026-02-25" and "$31" in czr.event and "17.6B" in czr.note \
        and "2026-05-28" in czr.note and "2026-02-26" in czr.note
    for s in ["2026-02-25", "2026-02-26", "$31.00/share", "~$17.6B", "2026-05-28"]:
        assert s in t, s
    mgm = ce[(ce.ticker == "MGM") & ce.event.str.contains("People")].iloc[0]
    assert f"{mgm.start_date} to {mgm.end_date}" in t and f"({mgm.start_date}..{mgm.end_date})" in t
    lvs = ce[(ce.ticker == "LVS") & ce.event.str.contains("Venetian")].iloc[0]
    assert lvs.start_date == "2022-02-23" and "on 2022-02-23 [4]" in t


def test_factor_library_shape_and_public_dates(thesis):
    fm = read_csv("data/factors_monthly.csv")
    cat = read_csv("data/factor_catalog.csv")
    t = flat(thesis)
    assert f"{len(fm)} months × {fm.shape[1]} columns" in t
    k = cat.public_date_kind.value_counts()
    assert f"{k['actual']} of {len(cat)} factors have a confirmed `actual` public date" in t
    assert f"remaining {k['rule']} use" in t
    pub = cat.groupby([cat.factor.str.split("_").str[0], cat.source_publisher.str.split(" ").str[0]]).size()
    for (grp, p), n in {("extra", "TSA"): 2, ("extra", "Yahoo!"): 51, ("extra", "FRED"): 18,
                        ("mkt", "Yahoo!"): 44, ("mkt", "FRED"): 10}.items():
        assert pub[(grp, p)] == n, (grp, p, pub[(grp, p)])


def test_databento_spend_snapshot_reconciles(thesis):
    t = flat(thesis)
    m = re.search(r"last timestamp, (\S+) .*?\*\*\$(\d+\.\d\d)\*\* .*?, (\d+) logged requests", t)
    assert m, "spend snapshot sentence not found"
    log = read_csv("data/raw/databento/spend_log.csv")
    upto = log[log.timestamp <= m.group(1)]
    assert len(upto) == int(m.group(3)), f"rows up to {m.group(1)}: {len(upto)}"
    assert abs(upto.cost.sum() - float(m.group(2))) < 0.006, f"spend up to {m.group(1)}: {upto.cost.sum():.4f}"


def test_step0_known_issue_numbers(thesis):
    cp = flat((ROOT / "results/checkpoint_step0.md").read_text(encoding="utf-8"))
    t = flat(thesis)
    for s in ["HND missing 13 scattered days (2025-07..2026-05)", "PBI missing 54 consecutive days through 2026-07-08",
              "34 days after month end", "41 days after month end", "2020-04 and 2020-05 unparseable"]:
        assert s in cp, s
    for s in ["HND missing 13 scattered days 2025-07..2026-05", "PBI missing 54 consecutive days through 2026-07-08",
              "(2020-04, 2020-05)"]:
        assert s in t, s
    # round 4: the 34/41 figures are days AFTER MONTH END (checkpoint wording); accept either phrasing here,
    # test_release_lateness_wording below flags the "late" phrasing separately (non-blocking).
    for n in ("34", "41"):
        assert f"({n} days late)" in t or f"{n} days after month end" in t, n
    cov = read_csv("results/tables/data_coverage.csv")
    assert f"{len(cov)} rows" in t


def test_cost_parameters_match_costs_py(thesis):
    src = (ROOT / "src/lib/costs.py").read_text(encoding="utf-8")
    for s in ["fee_bps: float = 1.0", "default_half_spread_bps: float = 3.0", "impact_k: float = 0.7",
              "borrow_annual: float = 0.005"]:
        assert s in src, s
    s43 = flat(section(thesis, "### 4.3", "### 4.4"))
    for s in ["**fee** (1 bp)", "default to 3 bps", "`impact_k=0.7`", "0.5%/year borrow", "seed 42"]:
        assert s in s43, s


def test_liquidity_figures_traceable(thesis):
    doc = flat((ROOT / "docs/data/liquidity_sources.md").read_text(encoding="utf-8"))
    dec = flat((ROOT / "docs/DECISIONS.md").read_text(encoding="utf-8"))
    for s in ["approximately 45 percent", "50.62%", "10.52%", "12.48%", "almost 10%", "3/5 power law"]:
        assert s in doc, s
    assert "Job cap $40" in dec
    s44 = flat(section(thesis, "### 4.4", "### 4.5"))
    for s in ["~45% in 2023", "~50.6% off-exchange", "10–12.5%", "roughly 10% on Nasdaq", "3/5 power", "$40 job budget"]:
        assert s in s44, s


def test_dwell_long_tail_and_mean_claims(thesis):
    sim = read_csv("data/dwell/sim_validation.csv")
    typ = sim[sim.arrival_rate.str.startswith("typical")].sort_values("years")
    thin = sim[sim.arrival_rate.str.startswith("thin")].sort_values("years")
    s51 = flat(section(thesis, "### 5.1", "### 5.2"))

    def seq(d):
        return "→".join(f"{x:.2f}" for x in d.l1_recovery_error)

    assert seq(typ) in s51 and seq(thin) in s51
    assert f"fitted at {typ.fit_share_long.min():.2f}–{typ.fit_share_long.max():.2f}" in s51
    m = re.search(r"fitted (\d\.\d\d)–(\d\.\d\d) days vs\. a true (\d\.\d\d)", s51)
    assert m, "mean-dwell sentence not found"
    lo, hi, true = (float(x) for x in m.groups())
    assert abs(true - typ.true_mean_dwell_days.iloc[0]) < 0.005
    assert abs(lo - typ.fit_mean_dwell_days.min()) < 0.011 and abs(hi - typ.fit_mean_dwell_days.max()) < 0.011
    exact = f"{typ.fit_mean_dwell_days.min():.2f}–{typ.fit_mean_dwell_days.max():.2f}"
    if f"{m.group(1)}–{m.group(2)}" != exact:
        pytest.xfail(f"non-blocking rounding: thesis says {m.group(1)}–{m.group(2)}, csv rounds to {exact}")


def test_opensky_adsb_detail_numbers(thesis):
    rep = (ROOT / "data/opensky/validation_report.md").read_text(encoding="utf-8")
    s52 = flat(section(thesis, "### 5.2", "### 5.3"))
    med = re.search(r"median matched dwell \(all classes\): ([\d.]+)h", rep).group(1)
    assert f"{med} hours" in s52
    for cls in ["bizjet", "turboprop", "airline"]:
        m = re.search(rf"{cls}: OpenSky-2019 n=(\d+) median=([\d.]+)h\s*\|\s*ADS-B-2023-24 n=(\d+) median=([\d.]+)h",
                      rep)
        assert f"{m.group(4)} hours ({cls}, n={int(m.group(3)):,})" in s52, f"{cls} ADS-B median/n"
        assert f"{m.group(2)}h" in s52 or f"{m.group(2)} hours" in s52, f"{cls} OpenSky median"
    assert "Combined spend (both jobs): **3660 credits**" in rep and "3,660 of 4,000" in s52
    assert "Last known account remaining: 310" in rep and "310 remaining" in s52


# ---------------------------------------------------------------- results must stay placeholders
def test_pending_results_sections_contain_no_numbers(thesis):
    """§8.2, 8.3, 8.5, 8.6 must contain only placeholders - no invented decimal results."""
    for a, b in [("### 8.2", "### 8.3"), ("### 8.3", "### 8.4"), ("### 8.5", "### 8.6"), ("### 8.6", "## 9.")]:
        body = re.sub(r"\{\{RESULT:.*?\}\}", "", section(thesis, a, b), flags=re.S)
        body = body.split("\n", 1)[1]  # drop the heading line
        assert not re.search(r"\d+\.\d+", body), f"{a} has a number outside a placeholder: {body.strip()[:200]}"


# ---------------------------------------------------------------- note: combination rule
def test_combination_rule_vs_handoff(thesis):
    """HANDOFF Step 4: 'average the sleeve z-scores'; ANALYSIS_PLAN pre-registers 'equal-average of sleeve daily
    net returns (each sleeve already ∝ its z)'. The thesis uses the plan's version - fine, but should say it is
    an operationalization of HANDOFF (non-blocking)."""
    h = flat((ROOT / "HANDOFF.md").read_text(encoding="utf-8"))
    s45 = flat(section(thesis, "### 4.5", "## 5."))
    if "average the sleeve z-scores" in h and "HANDOFF" not in s45:
        pytest.xfail("non-blocking: §4.5 combination rule differs in wording from HANDOFF Step 4 without saying so")


# ---------------------------------------------------------------- optional live link check
@pytest.mark.skipif(os.environ.get("THESIS_LINKCHECK") != "1", reason="set THESIS_LINKCHECK=1 for network check")
def test_reference_urls_resolve_live(thesis):
    import urllib.request
    _, refs = body_and_refs(thesis)
    urls = sorted(u for u in set(re.findall(r"`(https?://[^`\s{<]+)`", refs)) if not u.endswith("..."))
    bad = []
    for u in urls:
        req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0 (thesis link check)"})
        try:
            with urllib.request.urlopen(req, timeout=25) as r:
                if r.status >= 400:
                    bad.append((u, r.status))
        except Exception as e:  # noqa: BLE001
            bad.append((u, type(e).__name__))
    assert not bad, bad


# ======================================================================== ROUND 4 (independent tester)
# Each test below re-reads a live project file. "Blocking" tests fail outright; "non-blocking" ones xfail.

def test_engine_d20_status_claim_is_current(thesis):
    """BLOCKING. §3.6 says run_trades 'still implements the older entry-date-only filter' and that its own
    docstring says a spilling dev trade is still included. If engine.py's code now assigns
    skipped_reason="straddles_holdout", that sentence is false."""
    src = (ROOT / "src/lib/engine.py").read_text(encoding="utf-8")
    implemented = re.search(r'row\["skipped_reason"\]\s*=\s*"straddles_holdout"', src) is not None
    t = flat(thesis)
    stale = ["`run_trades` itself still implements the older entry-date-only filter",
             "its own docstring says a dev trade whose exit spills into the holdout period is still included"]
    if implemented:
        bad = [s for s in stale if s in t]
        assert not bad, ("src/lib/engine.py now drops straddling dev trades (skipped_reason='straddles_holdout'); "
                         f"thesis still says: {bad}")


def _dev_noncovid_counts():
    md = read_csv("data/model_data.csv")
    dev = md[(md.month <= "2024-12") & (md.covid_flag == 0)]
    return len(dev), int(dev.excess_natl.notna().sum())


def test_small_sample_upper_bound_traceable(thesis):
    """BLOCKING. The thesis repeatedly says 'roughly 80–94 non-COVID monthly observations'. The dev sample has at
    most 92 non-COVID calendar months (80 with signal data); the only N=94 in the project is
    hold_luck_investigation.md's ALL-months (COVID-included) variant. So '94 non-COVID' is untraceable."""
    n_cal, n_sig = _dev_noncovid_counts()
    for lo, hi in re.findall(r"(\d+)[–-](\d+) non-COVID monthly observations", flat(thesis)):
        assert int(hi) <= n_cal, \
            f"thesis says {lo}–{hi} non-COVID monthly obs; dev has {n_cal} non-COVID months ({n_sig} with signals)"


def test_sleeve_sample_size_claim_vs_planned_trades(thesis):
    """BLOCKING. §11 item 1 says 'every sleeve backtest run[s] on roughly 80–94 non-COVID monthly observations'.
    The Step-2 planned trade lists (12-obs expanding-z warm-up + D20) have far fewer dev trades."""
    s11 = flat(section(thesis, "## 11.", "## 12."))
    m = re.search(r"every sleeve backtest run on roughly (\d+)", s11)
    if not m:
        pytest.skip("no sleeve-sample-size claim in §11")
    counts = {}
    for f in ["A", "B_live", "C20"]:
        p = ROOT / f"results/tables/trades_planned_{f}.csv"
        if p.exists():
            tp = pd.read_csv(p)
            counts[f] = int((tp.signal_month <= "2024-12").sum())
    if not counts:
        pytest.skip("no planned trade lists yet")
    assert min(counts.values()) >= 0.9 * int(m.group(1)), \
        f"§11 says every sleeve runs on ~{m.group(1)}+ obs; planned dev trades per sleeve: {counts}"


def test_release_lateness_wording(thesis):
    """Non-blocking. checkpoint_step0 says 2024-10/2024-11 NGCB releases came '34 and 41 days after month end'.
    Relative to the naive 'last business day of t+1' rule the thesis names, they were only ~5 and ~10 days late,
    so '(34 days late)' misstates what the number measures."""
    if "(34 days late)" in thesis or "(41 days late)" in thesis:
        pytest.xfail("non-blocking: §3.1 says '34/41 days late'; source says '34/41 days after month end'")


def test_no_thesis_reference_url_is_dead(thesis):
    """BLOCKING if any reference URL is a confirmed 404 in src/check_links.py's own results."""
    lc = read_csv("results/tables/link_check.csv")
    _, refs = body_and_refs(thesis)
    urls = {u.rstrip("/") for u in re.findall(r"`(https?://[^`\s]+)`", refs)}
    dead = lc[lc.url.str.rstrip("/").isin(urls) & (lc.classification == "not_found")]
    assert dead.empty, dead[["url", "status_code"]].to_string()


def test_link_check_statement_current(thesis):
    """Non-blocking. results/tables/link_check.csv (src/check_links.py) already scanned docs/THESIS.md; the thesis
    still says the pass 'must still be run' without reporting what it found."""
    lc = read_csv("results/tables/link_check.csv")
    _, refs = body_and_refs(thesis)
    urls = {u.rstrip("/") for u in re.findall(r"`(https?://[^`\s{<]+)`", refs) if not u.endswith("...")}
    checked = urls & set(lc.url.str.rstrip("/"))
    if len(checked) >= 0.8 * len(urls) and "must still be run against every URL" in flat(thesis):
        pytest.xfail(f"non-blocking: {len(checked)}/{len(urls)} reference URLs already in link_check.csv; "
                     "thesis says the pass must still be run")


def test_opensky_class_medians_not_labeled_2019_only(thesis):
    """Non-blocking. validation_report.md's per-class dwell table (bizjet n=2113 etc.) sums to ALL matched visits,
    which include the P5 July-2024 window, so '2019 OpenSky medians' mislabels them."""
    rep = (ROOT / "data/opensky/validation_report.md").read_text(encoding="utf-8")
    counts = [float(x) for x in re.findall(r"^\s*(?:airline|bizjet|other/unknown|turboprop)\s+([\d.]+)", rep, re.M)]
    matched = int(re.search(r"fully matched \(dwell known\): (\d+)", rep).group(1))
    if counts and int(sum(counts)) == matched and "P5" in rep and "2019 OpenSky medians" in flat(thesis):
        pytest.xfail("non-blocking: class medians cover all 5 OpenSky windows incl. P5 (Jul 2024), not 2019 only")


def test_ohlcv_column_groups_are_tickers(thesis):
    """Non-blocking wording: ohlcv_daily.csv is long-format; the '22 column-groups' are 22 tickers."""
    o = read_csv("data/ohlcv_daily.csv")
    n = o.ticker.nunique()
    t = flat(thesis)
    assert f"{n} column-groups" in t or f"{n} tickers" in t
    if f"{n} column-groups" in t:
        pytest.xfail(f"non-blocking: '{n} column-groups' are {n} tickers in a long-format file")


def test_snapshot_copies_match_manifest():
    """The frozen snapshot the thesis cites must be byte-identical to its MANIFEST sha256."""
    import hashlib
    man = ROOT / "results/thesis_snapshot/MANIFEST.md"
    if not man.exists():
        pytest.skip("no snapshot")
    rows = re.findall(r"\| `([^`]+)` \| `([^`]+)` \|[^|]+\|[^|]+\| `([0-9a-f]{64})` \|",
                      man.read_text(encoding="utf-8"))
    assert len(rows) >= 20
    bad = [s for _, s, h in rows if hashlib.sha256((ROOT / s).read_bytes()).hexdigest() != h]
    assert not bad, f"snapshot copies differ from MANIFEST: {bad}"


def test_spot_checked_reference_metadata(thesis):
    """Bibliographic details verified online by the round-4 tester (Crossref API / publisher pages, 2026-10-03)."""
    _, refs = body_and_refs(flat(thesis))
    verified = {
        "Toth (Crossref 10.1103/PhysRevX.1.021006)": ["*Physical Review X*, 1, 021006", "(2011)"],
        "Bouchaud et al. (Crossref 10.1017/9781316659335)": ["Cambridge University Press", "(2018)"],
        "SciPy (Crossref 10.1038/s41592-019-0686-2)": ["*Nature Methods*, 17(3), 261–272"],
        "Little (Crossref 10.1287/opre.9.3.383)": ["*Operations Research*, 9(3), 383–387"],
        "DSR (Crossref 10.3905/jpm.2014.40.5.094)": ["40(5), 94–107"],
        "Kyle (Crossref 10.2307/1913210)": ["*Econometrica*, 53(6), 1315–1335"],
        "PBO (Crossref 10.21314/JCF.2016.322)": ["The Probability of Backtest Overfitting",
                                                 "Journal of Computational Finance"],
        "Gensler SIFMA speech (sec.gov)": ["(2024-10-21)"],
        "MGM/People PR Newswire": ["PR Newswire, 2026-06-01"],
    }
    missing = {k: [s for s in v if s not in refs] for k, v in verified.items()}
    missing = {k: v for k, v in missing.items() if v}
    assert not missing, missing
    t = flat(thesis)
    assert "~45% in 2023" in t          # Gensler: "As of 2023, approximately 45 percent ..."
    assert "roughly 10% on Nasdaq" in t  # Nasdaq FAQ PDF: "Almost 10% of Nasdaq's average daily volume ..."
    ce = read_csv("data/corporate_events.csv")
    assert ce.note.str.contains(r"\$48\.30").any()  # PR Newswire: $48.30/share cash proposal


def test_package_versions_match_environment(thesis):
    import importlib.metadata as md
    refs = flat(body_and_refs(thesis)[1])
    for pkg, label in [("databento", "`databento`"), ("yfinance", "`yfinance`"),
                       ("pandas_market_calendars", "`pandas_market_calendars`"), ("pymupdf", "(PyMuPDF)"),
                       ("backtrader", "`backtrader`"), ("scipy", "SciPy"), ("cupy-cuda12x", "`cupy-cuda12x`")]:
        try:
            v = md.version(pkg)
        except md.PackageNotFoundError:
            continue
        assert re.search(re.escape(label) + r".{0,20}?" + re.escape(v), refs), f"{pkg} {v} not quoted next to {label}"


def test_liquidity_sample_plan_counts(thesis):
    sp = read_csv("data/liquidity/sample_plan.csv")
    k = sp.day_type.value_counts()
    assert k.get("entry", 0) + k.get("exit", 0) == 100
    assert k.get("random_dev", 0) == 20 and k.get("current_snapshot", 0) == 20
    s44 = flat(section(thesis, "### 4.4", "### 4.5"))
    for s in ["roughly 100 actual trade-relevant entry/exit days", "~20 random development-sample days",
              "~20 recent (2026)"]:
        assert s in s44, s


def test_vegas_events_reference_claims(thesis):
    v = read_csv("data/vegas_events.csv")
    assert {"source", "expected_whale_draw"} <= set(v.columns) and v.source.notna().all()
    blob = " ".join(v.astype(str).values.ravel()).lower()
    for s in ["ces", "chinese new year", "las vegas grand prix", "super bowl lviii", "travelchinaguide", "wikipedia"]:
        assert s in blob, s


def test_covid_base_variant_claim(thesis):
    md = read_csv("data/model_data.csv")
    extra = md[(md.covid_base_flag == 1) & (md.covid_flag == 0)].month.tolist()
    assert extra == [f"2022-{m:02d}" for m in range(7, 13)] + [f"2023-{m:02d}" for m in range(1, 7)]
    assert "twelve Jul 2022–Jun 2023 signal months" in flat(thesis)


def test_holdout_guard_code_claims(thesis):
    cfg = (ROOT / "src/config.py").read_text(encoding="utf-8")
    eng = (ROOT / "src/lib/engine.py").read_text(encoding="utf-8")
    assert 'DEV_END = "2024-12-31"' in cfg and 'os.environ.get("RUN_HOLDOUT", "0") == "1"' in cfg
    assert "raise PermissionError" in eng and 'sample in ("holdout", "all") and not allow_holdout()' in eng
    t = flat(thesis)
    assert '`DEV_END = "2024-12-31"`' in t and "RUN_HOLDOUT=1" in t


def test_model_and_engine_spec_claims(thesis):
    ml = (ROOT / "notes/ML_SPEC.md").read_text(encoding="utf-8")
    es = flat((ROOT / "notes/ENGINE_SPEC.md").read_text(encoding="utf-8"))
    assert "gbm_n_trees=100" in ml and "gbm_max_depth=2" in ml
    assert "3-year, 5-symbol, 24-trade" in es and "~4e-16" in es
    t = flat(thesis)
    assert "max depth 2, ≤100 trees" in t and "3-year, 5-symbol, 24-trade" in t and "~4×10⁻¹⁶" in t


def test_live_tables_drifted_from_snapshot(thesis):
    """Non-blocking. Lists live files regenerated since the thesis snapshot; the thesis says to re-check them
    before finalizing. (ml_py_vs_cpp.csv was re-run at 05:39 with ~10x faster timings and gbm_threads ~0.98x,
    which undercuts §7.3's 0.31x 'OpenMP overhead' reading of the 60-row GBM case.)"""
    import hashlib
    man = ROOT / "results/thesis_snapshot/MANIFEST.md"
    if not man.exists():
        pytest.skip("no snapshot")
    rows = re.findall(r"\| `([^`]+)` \| `([^`]+)` \|[^|]+\|[^|]+\| `([0-9a-f]{64})` \|",
                      man.read_text(encoding="utf-8"))
    drift = [live for live, _, h in rows
             if (ROOT / live).exists() and hashlib.sha256((ROOT / live).read_bytes()).hexdigest() != h]
    if drift:
        pytest.xfail(f"non-blocking: live files changed since the thesis snapshot: {drift}")
