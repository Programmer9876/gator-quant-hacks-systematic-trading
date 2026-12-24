"""
test_c5_power_review.py -- independent skeptical review (rounds 1 and 2) of src/conf_c5_power.py
(CONFIDENCE PACK C5 power analysis, notes/ANALYSIS_PLAN.md).

Every number the builder reports is recomputed here by a DIFFERENT route:
  - exact t-test effect size: root-solve scipy's noncentral-t power (both tails) with brentq,
    instead of statsmodels' TTestPower solver;
  - Lo (2002) Sharpe boundary: numeric root of the power function (both tails) instead of the
    builder's closed-form quadratic, plus a Monte Carlo of the actual test;
  - correlation: Monte Carlo of the Pearson test at the reported r_min;
  - trade counts / C1 N: counted straight from the raw files (model_data.ngcb_public), not via
    the builder's helper functions.
It also checks that no P&L / outcome column or results/runs.csv is read as an INPUT.
Read-only: nothing here writes to results/ (main() is never called).
"""
from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd
import pytest
from scipy import optimize, stats

from src.config import DATA, RESULTS, TABLES
import src.conf_c5_power as c5

ALPHA = 0.05
ZA = stats.norm.ppf(1 - ALPHA / 2)
SLEEVES = {"A": 66, "B_live": 66, "C20": 31}


@pytest.fixture(scope="module")
def table():
    return pd.read_csv(TABLES / "conf_c5_power.csv")


def _row(table, check, sleeve, power):
    m = table[(table.check == check) & (table.sleeve == sleeve) & np.isclose(table.power, power)]
    assert len(m) == 1, (check, sleeve, power, len(m))
    return m.iloc[0]


# ---------------------------------------------------------------- independent formulas
def exact_t_power(d, n, alpha=ALPHA):
    """Two-sided one-sample t-test power (both rejection tails), noncentral t."""
    df, nc = n - 1, d * math.sqrt(n)
    tc = stats.t.ppf(1 - alpha / 2, df)
    return stats.nct.sf(tc, df, nc) + stats.nct.cdf(-tc, df, nc)


def lo_power(s, n, alpha=ALPHA):
    """Power of the z-test of H0: SR=0 (null SE sqrt(1/n)) when true per-trade SR = s,
    SR_hat ~ N(s, (1+s^2/2)/n) (Lo 2002, IID normal). Both tails included."""
    crit = stats.norm.ppf(1 - alpha / 2) / math.sqrt(n)
    se1 = math.sqrt((1 + 0.5 * s * s) / n)
    return stats.norm.sf((crit - s) / se1) + stats.norm.cdf((-crit - s) / se1)


def tpy_independent(sleeve):
    t = pd.read_csv(TABLES / f"trades_planned_{sleeve}.csv", parse_dates=["entry_session"])
    span = (t.entry_session.max() - t.entry_session.min()).days / 365.25
    return len(t) / span


# ---------------------------------------------------------------- inputs / counts
@pytest.mark.parametrize("sleeve,n", SLEEVES.items())
def test_trade_counts_match_planned_files(table, sleeve, n):
    raw = pd.read_csv(TABLES / f"trades_planned_{sleeve}.csv")
    assert len(raw) == n
    for p in (0.8, 0.5):
        assert _row(table, "sleeve_power", sleeve, p).n_trades == n


@pytest.mark.parametrize("sleeve", SLEEVES)
def test_planned_trades_are_dev_and_non_covid(sleeve):
    """The counts the power analysis uses must be D20-dev (exit <= 2024-12-31) and covid-free."""
    t = pd.read_csv(TABLES / f"trades_planned_{sleeve}.csv", parse_dates=["entry_session", "exit_session"])
    assert t.exit_session.max() <= pd.Timestamp("2024-12-31")
    assert (t.covid_flag == 0).all()


@pytest.mark.parametrize("sleeve", SLEEVES)
def test_trades_per_year_and_holding(table, sleeve):
    r = _row(table, "sleeve_power", sleeve, 0.8)
    assert r.trades_per_year == pytest.approx(tpy_independent(sleeve), abs=1e-3)
    t = pd.read_csv(TABLES / f"trades_planned_{sleeve}.csv", parse_dates=["entry_session", "exit_session"])
    assert r.mean_holding_days == pytest.approx((t.exit_session - t.entry_session).dt.days.mean(), abs=0.01)


def test_c1_monthly_N_independent_count(table):
    """C1 rule: target month's NGCB release <= 2024-12-31, covid_flag==0, months with jets features."""
    m = pd.read_csv(DATA / "model_data.csv")
    f = pd.read_csv(DATA / "ml" / "features_monthly.csv")
    keep = m[(pd.to_datetime(m.ngcb_public) <= "2024-12-31") & (m.covid_flag == 0)
             & (m.month >= f.data_month.min())]
    assert _row(table, "c1_monthly_correlation_power", "C1_primary", 0.8).n_trades == len(keep) == 78
    assert _row(table, "c1_monthly_correlation_power", "C1_skip_covid_base_D21", 0.8).n_trades == \
        int((keep.covid_base_flag == 0).sum()) == 66


# ---------------------------------------------------------------- effect size d
@pytest.mark.parametrize("sleeve,n", SLEEVES.items())
@pytest.mark.parametrize("power", [0.8, 0.5])
def test_d_normal_and_exact_independent(table, sleeve, n, power):
    r = _row(table, "sleeve_power", sleeve, power)
    assert r.min_detectable_d_normal == pytest.approx((ZA + stats.norm.ppf(power)) / math.sqrt(n), rel=1e-9)
    d_exact = optimize.brentq(lambda d: exact_t_power(d, n) - power, 1e-3, 0.9, xtol=1e-12)
    assert r.min_detectable_d_exact_t == pytest.approx(d_exact, rel=1e-4)
    assert r.min_detectable_d_exact_t > r.min_detectable_d_normal  # t tails are heavier


# ---------------------------------------------------------------- Lo (2002) Sharpe
@pytest.mark.parametrize("sleeve,n", SLEEVES.items())
@pytest.mark.parametrize("power", [0.8, 0.5])
def test_lo_sharpe_boundary_by_numeric_root(table, sleeve, n, power):
    r = _row(table, "sleeve_power", sleeve, power)
    s = optimize.brentq(lambda s: lo_power(s, n) - power, 1e-4, 3.0, xtol=1e-12)
    # builder ignores the (negligible) wrong-sign tail -> allow a tiny tolerance
    assert r.min_detectable_sharpe_ann_lo2002 == pytest.approx(s * math.sqrt(r.trades_per_year), rel=2e-3)


def test_lo_sharpe_monte_carlo_power():
    """Simulate IID normal trade returns at the reported per-trade boundary; the Lo z-test
    (null SE sqrt(1/n)) should reject ~80% of the time."""
    rng = np.random.default_rng(7)
    n, tpy = 66, tpy_independent("A")
    s = c5.min_detectable_sharpe_annualized(n, tpy, ALPHA, 0.8) / math.sqrt(tpy)
    x = rng.standard_normal((40000, n)) + s
    sr = x.mean(1) / x.std(1, ddof=1)
    rej = np.mean(np.abs(sr) * math.sqrt(n) > ZA)
    assert rej == pytest.approx(0.80, abs=0.015)


def test_lo_vs_exact_t_ordering(table):
    """Documented, not a defect: the Lo z-boundary sits between the naive normal shortcut and the
    exact t answer (z critical values are lighter-tailed than t at n=31-66)."""
    for sleeve in SLEEVES:
        r = _row(table, "sleeve_power", sleeve, 0.8)
        root = math.sqrt(r.trades_per_year)
        assert r.min_detectable_d_normal * root < r.min_detectable_sharpe_ann_lo2002 < r.min_detectable_d_exact_t * root


@pytest.mark.parametrize("sleeve", SLEEVES)
def test_trades_needed_round_trip_and_independent(table, sleeve):
    sub = table[(table.check == "trades_needed_for_target_sharpe") & (table.sleeve == sleeve)]
    assert sorted(sub.target_sharpe_ann) == [0.5, 1.0, 1.5]
    for _, r in sub.iterrows():
        s = r.target_sharpe_ann / math.sqrt(r.trades_per_year)
        n_root = optimize.brentq(lambda n: lo_power(s, n) - 0.8, 2, 1e5)
        assert r.trades_needed == pytest.approx(n_root, rel=2e-3)
        assert r.years_needed == pytest.approx(r.trades_needed / r.trades_per_year, rel=1e-4)  # csv tpy rounded to 3dp
        # boundary at n_needed reproduces the target
        assert c5.min_detectable_sharpe_annualized(r.trades_needed, r.trades_per_year, ALPHA, 0.8) == \
            pytest.approx(r.target_sharpe_ann, rel=1e-4)  # csv tpy rounded
    # years needed is essentially pace-independent: ~((za+zp)/SR)^2
    y = sub.set_index("target_sharpe_ann").years_needed
    assert y[1.0] == pytest.approx(((ZA + stats.norm.ppf(0.8)) / 1.0) ** 2, rel=0.05)  # Lo variance term adds a little at low pace


# ---------------------------------------------------------------- correlation
@pytest.mark.parametrize("label,n", [("C1_primary", 78), ("C1_skip_covid_base_D21", 66)])
def test_corr_fisher_and_monte_carlo(table, label, n):
    r80 = _row(table, "c1_monthly_correlation_power", label, 0.8).min_detectable_corr
    assert r80 == pytest.approx(math.tanh((ZA + stats.norm.ppf(0.8)) / math.sqrt(n - 3)), rel=1e-9)
    rng = np.random.default_rng(11)
    reps = 20000
    x = rng.standard_normal((reps, n))
    y = r80 * x + math.sqrt(1 - r80 ** 2) * rng.standard_normal((reps, n))
    xc, yc = x - x.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
    rr = (xc * yc).sum(1) / np.sqrt((xc ** 2).sum(1) * (yc ** 2).sum(1))
    tstat = rr * np.sqrt((n - 2) / (1 - rr ** 2))
    rej = np.mean(np.abs(tstat) > stats.t.ppf(0.975, n - 2))
    assert rej == pytest.approx(0.80, abs=0.02)


# ---------------------------------------------------------------- no P&L read
def test_build_reads_only_counts_and_dates(monkeypatch):
    seen = []
    real = pd.read_csv

    def spy(path, *a, **k):
        seen.append((str(path), tuple(k.get("usecols") or ())))
        return real(path, *a, **k)

    monkeypatch.setattr(c5.pd, "read_csv", spy)
    c5.build_power_table()
    assert seen, "no reads recorded"
    # round 2: signal_month added -- it is a calendar LABEL the D21 variant needs (drop trades whose
    # SIGNAL month has covid_base_flag==1); _d21_sleeve_counts() below reads it too. Still forbidden:
    # weight, z, raw_signal, info_ts, any return/P&L column (see test_r2_forbidden_columns_never_read).
    allowed_cols = {"entry_session", "exit_session", "data_month", "dev_sample", "straddles_holdout",
                    "covid_flag", "month", "covid_base_flag", "signal_month"}
    for path, cols in seen:
        assert cols, f"{path} read without usecols (could pull outcome columns)"
        assert set(cols) <= allowed_cols, (path, cols)
        assert "runs.csv" not in path and "trades_executed" not in path and "engine" not in path.lower()


def test_source_has_no_pnl_reads():
    src = (c5.__file__ and open(c5.__file__, encoding="utf-8").read())
    code = re.sub(r'""".*?"""', "", src, flags=re.S)  # drop docstrings
    for bad in ("RUNS_CSV", "read_parquet", "net_ret", "pnl", "trade_ret", "gross_ret"):
        assert bad not in code, bad


def test_runs_log_rows_carry_no_performance():
    runs = pd.read_csv(RESULTS / "runs.csv")
    c5rows = runs[(runs.step == "confidence") & runs.variant.isin(
        ["c5_power", "c5_power_corr", "c5_power_skip_covid_base", "c5_power_corr_skip_covid_base"])]
    assert set(c5rows.sleeve) == {"A", "B_live", "C20", "C1"}
    assert len(c5rows) >= 4
    perf_cols = ["sharpe", "max_drawdown", "calmar", "hit_rate", "mean_trade_gross", "mean_trade_net",
                 "trade_t_stat", "ann_return", "ann_vol"]
    assert c5rows[perf_cols].isna().all().all()
    assert (~c5rows.primary.astype(bool)).all()


# ---------------------------------------------------------------- plain-English md
def test_markdown_numbers_match_csv(table):
    md = (RESULTS / "conf_c5_power.md").read_text(encoding="utf-8")
    assert "CANNOT" in md
    for sleeve in SLEEVES:
        r80 = _row(table, "sleeve_power", sleeve, 0.8)
        r50 = _row(table, "sleeve_power", sleeve, 0.5)
        assert f"{r80.min_detectable_sharpe_ann_lo2002:.2f} or larger" in md
        assert f"{r80.min_detectable_d_exact_t:.2f} standard deviations" in md
        assert f"{r50.min_detectable_sharpe_ann_lo2002:.2f} or larger" in md
    for _, r in table[table.check == "trades_needed_for_target_sharpe"].iterrows():
        assert f"| {r.sleeve} | {r.target_sharpe_ann:.1f} | {r.trades_needed:.0f} | {r.years_needed:.1f} |" in md
    assert "|r| >= 0.31" in md and "|r| >= 0.34" in md
    for ref in ("Lo, A.W. (2002)", "Cohen, J. (1988)", "Fisher, R.A. (1921)"):
        assert ref in md


def test_markdown_plain_english_claims_are_consistent(table):
    """At 50% power the boundary is ~0.70: a true Sharpe of 0.8 is detected MORE than half the time,
    so 'any edge below ~1.0 looks indistinguishable from zero' would overstate; check the md frames
    it as 'reliably' (80%) rather than 'never'."""
    md = (RESULTS / "conf_c5_power.md").read_text(encoding="utf-8")
    assert "reliably" in md
    tpy = tpy_independent("A")
    p = lo_power(0.8 / math.sqrt(tpy), 66)
    assert 0.5 < p < 0.8


# ================================================================ round-1 skeptical additions
# Task RULES: "Exclude covid_flag==1 months ... also report with covid_base_flag months excluded
# (D21 variant)". docs/DECISIONS.md D21: "Variant skip_covid_base for every sleeve and the model".
def _d21_sleeve_counts():
    md = pd.read_csv(DATA / "model_data.csv", usecols=["month", "covid_base_flag"])
    out = {}
    for s in SLEEVES:
        t = pd.read_csv(TABLES / f"trades_planned_{s}.csv", usecols=["signal_month"])
        m = t.merge(md, left_on="signal_month", right_on="month", how="left")
        assert m.covid_base_flag.notna().all()
        out[s] = int((m.covid_base_flag == 0).sum())
    return out


def test_d21_counts_independent():
    """Independent count: dropping covid_base_flag signal months leaves A=54, B_live=54, C20=24."""
    assert _d21_sleeve_counts() == {"A": 54, "B_live": 54, "C20": 24}


def test_d21_variant_reported_for_every_sleeve(table):
    """BLOCKING if this fails: the builder reports the D21 skip_covid_base variant only for the C1
    correlation N, not for the three trading sleeves (n would drop 66->54, 66->54, 31->24)."""
    counts = _d21_sleeve_counts()
    sp = table[table.check == "sleeve_power"]
    for s, n in counts.items():
        hit = sp[sp.sleeve.astype(str).str.contains(s) & (sp.n_trades == n)]
        assert len(hit) >= 1, f"no D21 (skip_covid_base) sleeve_power row for {s} with n={n}"


def test_annualization_pace_includes_covid_gap():
    """Documented caveat (non-blocking): trades/yr = n / (first..last entry span) counts the
    28-month COVID skip (no trades) as calendar time. This matches src/lib/metrics.summarize, but
    at the in-market pace (span minus 28 months) the 80%-power boundary is ~1.2, not ~1.0."""
    s = c5._min_detectable_sharpe_per_trade(66, 1.0, ALPHA, 0.8)
    t = pd.read_csv(TABLES / "trades_planned_A.csv", parse_dates=["entry_session"])
    span = (t.entry_session.max() - t.entry_session.min()).days / 365.25
    in_market = span - 28 / 12
    assert s * math.sqrt(66 / span) == pytest.approx(1.016, abs=0.005)
    assert s * math.sqrt(66 / in_market) == pytest.approx(1.21, abs=0.02)


def test_trade_independence_assumption():
    """Lo (2002) IID + sqrt(k) annualization assume non-overlapping trades. A and B_live never
    overlap; C20 has a few overlapping holds (documented, minor)."""
    for s, max_ov in (("A", 0), ("B_live", 0), ("C20", 5)):
        t = pd.read_csv(TABLES / f"trades_planned_{s}.csv", parse_dates=["entry_session", "exit_session"])
        t = t.sort_values("entry_session")
        ov = int((t.entry_session.values[1:] < t.exit_session.values[:-1]).sum())
        assert ov <= max_ov, (s, ov)


def test_statsmodels_normal_power_crosscheck(table):
    """Normal-approx d via statsmodels NormalIndPower(ratio=0 -> one-sample) equals the builder."""
    from statsmodels.stats.power import NormalIndPower
    for s, n in SLEEVES.items():
        d = NormalIndPower().solve_power(effect_size=None, nobs1=n, alpha=ALPHA, power=0.8, ratio=0)
        assert _row(table, "sleeve_power", s, 0.8).min_detectable_d_normal == pytest.approx(d, rel=1e-4)  # solver tol


def test_target_sharpe_15_needs_fewer_trades_than_in_hand(table):
    """Wording check (non-blocking): md says how much 'MORE' data is needed, but for Sharpe 1.5 every
    sleeve already has more trades than needed (A/B_live 31 < 66; C20 16 < 31)."""
    sub = table[(table.check == "trades_needed_for_target_sharpe") & (table.target_sharpe_ann == 1.5)]
    assert (sub.trades_needed < sub.n_trades).all()


# ================================================================ round-2 skeptical additions
# Round 2 checks the D21 variant rows, the second annualization clock, the power-at-true-Sharpe rows,
# the new plain-English claims, and that the CSV/md on disk are what the current code produces.
# Independent routes: stdlib csv + datetime for counts/clocks, brentq roots for every boundary,
# Monte Carlo for power, synthetic (made-up) returns for the metrics.summarize clock claim.
import csv
from datetime import date

D21_LABELS = {s: f"{s}_skip_covid_base_D21" for s in SLEEVES}
ALL_LABELS = list(SLEEVES) + list(D21_LABELS.values())


def _stdlib_rows(path):
    """Read a CSV with the standard library only (no pandas) -> list of dicts."""
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _month_flags_stdlib():
    """{month: (covid_flag, covid_base_flag)} from data/model_data.csv, stdlib only."""
    return {r["month"]: (int(float(r["covid_flag"])), int(float(r["covid_base_flag"])))
            for r in _stdlib_rows(DATA / "model_data.csv")}


def _timing_stdlib(sleeve, d21):
    """Independent trade count, calendar-clock pace, skipped-months-off pace and overlaps."""
    flags = _month_flags_stdlib()
    rows = _stdlib_rows(TABLES / f"trades_planned_{sleeve}.csv")
    keep = [r for r in rows if not (d21 and flags[r["signal_month"]][1] == 1)]
    entries = sorted(date.fromisoformat(r["entry_session"][:10]) for r in keep)
    span = (entries[-1] - entries[0]).days / 365.25
    lo, hi = min(r["signal_month"] for r in keep), max(r["signal_month"] for r in keep)
    # primary: the 21 months of the sleeves' policy mask (D48), not the 28 covid_flag months
    skipped = [m for m, (cf, bf) in flags.items()
               if lo <= m <= hi and ((cf == 1 or bf == 1) if d21 else "2020-03" <= m <= "2021-11")]
    pairs = sorted((date.fromisoformat(r["entry_session"][:10]), date.fromisoformat(r["exit_session"][:10]))
                   for r in keep)
    overlaps = sum(1 for (e1, x1), (e2, _) in zip(pairs, pairs[1:]) if e2 < x1)
    return {"n": len(keep), "span": span, "tpy": len(keep) / span, "skipped": len(skipped),
            "tpy_ex": len(keep) / (span - len(skipped) / 12), "overlaps": overlaps,
            "months": {r["signal_month"] for r in keep}}


@pytest.mark.parametrize("sleeve", SLEEVES)
@pytest.mark.parametrize("d21", [False, True])
def test_r2_timing_columns_independent(table, sleeve, d21):
    """n, both clocks, skipped months and overlaps recomputed with the stdlib only."""
    ind = _timing_stdlib(sleeve, d21)
    label = D21_LABELS[sleeve] if d21 else sleeve
    r = _row(table, "sleeve_power", label, 0.8)
    assert r.n_trades == ind["n"]
    assert r.trades_per_year == pytest.approx(ind["tpy"], rel=1e-6)
    assert r.skipped_months_in_span == ind["skipped"] == (40 if d21 else 21)
    assert r.trades_per_year_ex_skipped == pytest.approx(ind["tpy_ex"], rel=1e-6)
    assert r.n_overlapping_trades == ind["overlaps"]
    assert r.scenario == ("skip_covid_base_D21" if d21 else "primary")


def test_r2_d21_extra_months_are_exactly_2022_07_to_2023_06():
    """The calendar flags of model_data.csv: base-effect months outside the 28 covid_flag months (the md names the months
    the variant skips on top of the primary's policy mask, taken from the masks themselves)."""
    flags = _month_flags_stdlib()
    extra = sorted(m for m, (cf, bf) in flags.items() if bf == 1 and cf == 0)
    assert extra == [f"2022-{m:02d}" for m in range(7, 13)] + [f"2023-{m:02d}" for m in range(1, 7)]


@pytest.mark.parametrize("label", ALL_LABELS)
@pytest.mark.parametrize("power", [0.8, 0.5])
def test_r2_every_sleeve_row_by_numeric_root(table, label, power):
    """d (exact t), Lo boundary on BOTH clocks, per-trade boundary and the exact-t annualized
    boundary, each re-derived by brentq on an independently written power function."""
    r = _row(table, "sleeve_power", label, power)
    n = int(r.n_trades)
    d_exact = optimize.brentq(lambda d: exact_t_power(d, n) - power, 1e-3, 1.0, xtol=1e-12)
    s_lo = optimize.brentq(lambda s: lo_power(s, n) - power, 1e-4, 3.0, xtol=1e-12)
    assert r.min_detectable_d_exact_t == pytest.approx(d_exact, rel=1e-4)
    assert r.min_detectable_d_normal == pytest.approx((ZA + stats.norm.ppf(power)) / math.sqrt(n), rel=1e-9)
    assert r.min_detectable_sharpe_per_trade == pytest.approx(s_lo, rel=2e-3)
    assert r.min_detectable_sharpe_ann_lo2002 == pytest.approx(s_lo * math.sqrt(r.trades_per_year), rel=2e-3)
    assert r.min_detectable_sharpe_ann_lo2002_ex_skipped == pytest.approx(
        s_lo * math.sqrt(r.trades_per_year_ex_skipped), rel=2e-3)
    assert r.min_detectable_sharpe_ann_exact_t == pytest.approx(d_exact * math.sqrt(r.trades_per_year), rel=1e-4)


@pytest.mark.parametrize("n", [24, 66])
def test_r2_lo_variance_formula_by_simulation(n):
    """Lo (2002) IID-normal result Var(SR_hat) ~= (1 + SR^2/2)/n is ASYMPTOTIC. Simulation shows the
    true small-sample variance is larger (about n/(n-3) times: ~4-5% at n=66, ~14% at n=24), i.e. the
    Lo-z boundary is slightly optimistic -- consistent with the md's 'z versus t' caveat that the exact
    t answer is the more cautious reading (non-blocking)."""
    rng = np.random.default_rng(3)
    s = 0.5
    x = rng.standard_normal((60000, n)) + s
    sr = x.mean(1) / x.std(1, ddof=1)
    ratio = sr.var() * n / (1 + s * s / 2)
    assert 1.0 < ratio < 1.0 + 4.5 / n  # asymptotic formula understates, but only by ~n/(n-3)


@pytest.mark.parametrize("label", ALL_LABELS)
def test_r2_power_at_true_sharpe_independent(table, label):
    """Closed-form power re-derived; plus a Monte Carlo of the actual z-test on simulated trades."""
    sub = table[(table.check == "power_at_true_sharpe") & (table.sleeve == label)]
    assert sorted(sub.target_sharpe_ann) == [0.5, 1.0, 1.5]
    rng = np.random.default_rng(17)
    for _, r in sub.iterrows():
        n = int(r.n_trades)
        s = r.target_sharpe_ann / math.sqrt(r.trades_per_year)
        assert r.power_achieved == pytest.approx(lo_power(s, n), abs=1e-7)  # csv tpy at 6 dp
        x = rng.standard_normal((20000, n)) + s
        tstat = x.mean(1) / x.std(1, ddof=1) * math.sqrt(n)
        # z critical value on a t-statistic over-rejects at small n (size ~6% at n=24), so the simulated
        # z-test sits ~2 pts ABOVE the asymptotic Lo number there; the valid exact-t test sits ~2 pts below.
        assert np.mean(np.abs(tstat) > ZA) == pytest.approx(r.power_achieved, abs=0.03)


def test_r2_power_table_z_vs_exact_t_gap_is_small(table):
    """NOTE (non-blocking): the power-in-hand table is z-based. The exact one-sample t-test is a few
    points less powerful at Sharpe 0.5/1.0 (worst: C20 D21, 28%->26%, 77%->75%). Pin the gap < 3 pts
    so the md's z-based percentages stay a fair plain-English reading."""
    sub = table[table.check == "power_at_true_sharpe"]
    for _, r in sub.iterrows():
        n = int(r.n_trades)
        d = r.target_sharpe_ann / math.sqrt(r.trades_per_year)
        assert abs(r.power_achieved - exact_t_power(d, n)) < 0.03, (r.sleeve, r.target_sharpe_ann)


@pytest.mark.parametrize("label", ALL_LABELS)
def test_r2_trades_needed_every_row(table, label):
    sub = table[(table.check == "trades_needed_for_target_sharpe") & (table.sleeve == label)]
    assert len(sub) == 3
    for _, r in sub.iterrows():
        s = r.target_sharpe_ann / math.sqrt(r.trades_per_year)
        n_root = optimize.brentq(lambda n: lo_power(s, n) - 0.8, 2, 1e5)
        assert r.trades_needed == pytest.approx(n_root, rel=2e-3)
        assert r.years_needed == pytest.approx(r.trades_needed / r.trades_per_year, rel=1e-6)


def test_r2_years_needed_rule_of_thumb(table):
    """md: years needed ~31.5 / 8.0 / 3.6 and boundary ~2.8/sqrt(calendar years)."""
    k = ZA + stats.norm.ppf(0.8)
    assert f"{k:.1f}" == "2.8"
    sub = table[table.check == "trades_needed_for_target_sharpe"]
    for tg in (0.5, 1.0, 1.5):
        base = (k / tg) ** 2  # pace-free leading term
        y = sub[sub.target_sharpe_ann == tg].years_needed
        assert ((y > base) & (y < base * 1.12)).all(), (tg, list(y))  # Lo variance term grows with SR/trade
    for label in ALL_LABELS:
        r = _row(table, "sleeve_power", label, 0.8)
        assert r.min_detectable_sharpe_ann_lo2002 == pytest.approx(k / math.sqrt(r.span_years), rel=0.06)


def test_r2_c1_rows_and_walk_forward_lookup(table):
    for label, n in (("C1_primary", 78), ("C1_skip_covid_base_D21", 66)):
        for p in (0.8, 0.5):
            r = _row(table, "c1_monthly_correlation_power", label, p)
            assert r.n_trades == n
            # independent: root of the Fisher-z power function (one tail) instead of the closed form
            rr = optimize.brentq(lambda x: stats.norm.sf(ZA - math.atanh(x) * math.sqrt(n - 3)) - p, 1e-4, 0.99)
            assert r.min_detectable_corr == pytest.approx(rr, abs=1e-6)
    md = (RESULTS / "conf_c5_power.md").read_text(encoding="utf-8")
    for n, txt in ((40, "0.43"), (50, "0.39"), (60, "0.35")):
        assert f"N={n}: {txt}" in md
        assert f"{math.tanh((ZA + stats.norm.ppf(0.8)) / math.sqrt(n - 3)):.2f}" == txt
    import pathlib
    txt_c1 = (pathlib.Path(c5.__file__).parent / "conf_c1_nowcast.py").read_text(encoding="utf-8")
    assert re.search(r"^MIN_TRAIN_MONTHS\s*=\s*24\b", txt_c1, flags=re.M)
    assert "at least 24 earlier months" in md


# ---------------------------------------------------------------- claims about the project code
def test_r2_calendar_clock_matches_metrics_summarize():
    """md: the calendar clock is how src/lib/metrics.summarize computes trade_sharpe_ann. Feed it
    MADE-UP trade returns (no P&L read) the way capacity_curve does (RangeIndex trade returns, daily
    series spanning first entry..last exit); its annualizer must be sqrt(n / calendar span) and
    within the md's 0.6% of the builder's entry-to-entry pace."""
    from src.lib import metrics
    t = pd.read_csv(TABLES / "trades_planned_A.csv", usecols=["entry_session", "exit_session"],
                    parse_dates=["entry_session", "exit_session"])
    rng = np.random.default_rng(5)
    fake = pd.Series(rng.standard_normal(len(t)) * 0.02 + 0.004)  # synthetic, not a backtest
    days = pd.bdate_range(t.entry_session.min(), t.exit_session.max())
    daily = pd.Series(0.0, index=days)
    daily.iloc[::7] = 0.001
    out = metrics.summarize(daily, fake)
    per_trade = fake.mean() / fake.std(ddof=1)
    span_exit = (days.max() - days.min()).days / 365.25
    assert out["trade_sharpe_ann"] == pytest.approx(per_trade * math.sqrt(len(t) / span_exit), rel=1e-9)
    span_entry = (t.entry_session.max() - t.entry_session.min()).days / 365.25
    assert 1 - math.sqrt(span_entry / span_exit) < 0.006  # calendar boundary moves < 0.6%


def test_r2_engine_span_bound_claim():
    """md: using first-entry..last-exit instead of entry..entry moves every calendar boundary < 0.6%."""
    worst = 0.0
    for s in SLEEVES:
        t = pd.read_csv(TABLES / f"trades_planned_{s}.csv", usecols=["entry_session", "exit_session"],
                        parse_dates=["entry_session", "exit_session"])
        a = (t.entry_session.max() - t.entry_session.min()).days
        b = (t.exit_session.max() - t.entry_session.min()).days
        worst = max(worst, 1 - math.sqrt(a / b))  # D21 drops mid-window months only: same endpoints
    assert 0 < worst < 0.006
    assert "less than 0.6%" in (RESULTS / "conf_c5_power.md").read_text(encoding="utf-8")


def test_r2_one_experiment_claim():
    """md: A and B_live trade the same 66 signal months; all 31 C20 months are among them."""
    m = {s: _timing_stdlib(s, False)["months"] for s in SLEEVES}
    assert m["A"] == m["B_live"] and len(m["A"]) == 66
    assert m["C20"] <= m["A"] and len(m["C20"]) == 31


def test_r2_overlap_counts_in_md():
    assert _timing_stdlib("C20", False)["overlaps"] == 5
    assert _timing_stdlib("C20", True)["overlaps"] == 3
    assert _timing_stdlib("A", False)["overlaps"] == _timing_stdlib("B_live", False)["overlaps"] == 0
    md = (RESULTS / "conf_c5_power.md").read_text(encoding="utf-8")
    assert "for C20, 5 of its 31 planned holds" in md


# ---------------------------------------------------------------- the files on disk are current
def test_r2_csv_on_disk_equals_fresh_build(table):
    fresh = c5.build_power_table()
    assert list(fresh.columns) == list(table.columns)
    assert len(fresh) == len(table) == 52
    for col in table.columns:
        a, b = fresh[col], table[col]
        if pd.api.types.is_numeric_dtype(b):
            assert np.allclose(a.astype(float), b.astype(float), rtol=1e-9, atol=1e-12, equal_nan=True), col
        else:
            assert (a.astype(str) == b.astype(str)).all(), col


def test_r2_md_on_disk_equals_fresh_render(tmp_path):
    timing, n_sizes = c5.collect_timing(), c5.c1_monthly_sample_sizes()
    out = tmp_path / "c5.md"
    c5.write_markdown(c5.build_power_table(timing, n_sizes), timing, n_sizes, out)
    assert out.read_text(encoding="utf-8") == (RESULTS / "conf_c5_power.md").read_text(encoding="utf-8")


# ---------------------------------------------------------------- plain-English md, round 2
def test_r2_md_clock_table_matches_csv(table):
    md = (RESULTS / "conf_c5_power.md").read_text(encoding="utf-8")
    for s in SLEEVES:
        for label, ver in ((s, "primary"), (D21_LABELS[s], "D21 skip_covid_base")):
            r = _row(table, "sleeve_power", label, 0.8)
            line = (f"| {s} | {ver} | {int(r.n_trades)} | {r.trades_per_year:.2f} | {r.trades_per_year_ex_skipped:.2f} | "
                    f"{r.min_detectable_d_exact_t:.2f} | {r.min_detectable_sharpe_ann_lo2002:.2f} | "
                    f"{r.min_detectable_sharpe_ann_lo2002_ex_skipped:.2f} |")
            assert line in md, line


def test_r2_md_power_and_needed_tables_match_csv(table):
    md = (RESULTS / "conf_c5_power.md").read_text(encoding="utf-8")
    pa = table[table.check == "power_at_true_sharpe"]
    for label in ALL_LABELS:
        p = pa[pa.sleeve == label].sort_values("target_sharpe_ann").power_achieved.tolist()
        n = int(_row(table, "sleeve_power", label, 0.8).n_trades)
        assert f"| {label} | {n} | {p[0]*100:.0f}% | {p[1]*100:.0f}% | {p[2]*100:.0f}% |" in md
    for _, r in table[table.check == "trades_needed_for_target_sharpe"].iterrows():
        assert f"| {r.sleeve} | {r.target_sharpe_ann:.1f} | {r.trades_needed:.0f} | {r.years_needed:.1f} |" in md


def test_r2_md_verdicts_are_true(table):
    """'0.5 not detectable', '1.0 just short', '1.5 already detectable' -- checked against the rows."""
    md = (RESULTS / "conf_c5_power.md").read_text(encoding="utf-8")
    need = table[table.check == "trades_needed_for_target_sharpe"]
    pa = table[table.check == "power_at_true_sharpe"]
    s05 = need[need.target_sharpe_ann == 0.5]
    assert (s05.trades_needed > 2 * s05.n_trades).all()
    assert pa[pa.target_sharpe_ann == 0.5].power_achieved.max() < 0.30
    s10 = need[need.target_sharpe_ann == 1.0]
    assert (s10.trades_needed > s10.n_trades).all()
    assert pa[pa.target_sharpe_ann == 1.0].power_achieved.between(0.75, 0.80).all()
    s15 = need[need.target_sharpe_ann == 1.5]
    assert (s15.trades_needed < s15.n_trades).all()
    assert "Sharpe 0.5: not detectable with the trades in hand" in md
    assert "Sharpe 1.0: just short of the 80% target" in md
    assert "Sharpe 1.5: already detectable at the current sample size" in md
    assert "MORE data" not in md  # round-1 wording note fixed


def test_r2_md_headline_ranges(table):
    md = (RESULTS / "conf_c5_power.md").read_text(encoding="utf-8")
    sp = table[table.check == "sleeve_power"]
    prim80 = sp[(sp.scenario == "primary") & np.isclose(sp.power, 0.8)]
    allex = sp[np.isclose(sp.power, 0.8)].min_detectable_sharpe_ann_lo2002_ex_skipped
    assert f"about {prim80.min_detectable_sharpe_ann_lo2002.min():.1f} or more" in md
    assert f"{allex.min():.1f} to {allex.max():.1f} if the skipped COVID months" in md
    assert "With 31 to 66 trades per sleeve (24 to 54 in the D21 variant)" in md
    assert "2.8 / sqrt(7.7) = 1.01" in md


def test_r2_md_citations_real_and_no_unverifiable_equation_number():
    md = (RESULTS / "conf_c5_power.md").read_text(encoding="utf-8")
    for ref in ('Lo, A.W. (2002), "The Statistics of Sharpe Ratios," *Financial Analysts Journal* 58(4), 36-52',
                "Gelman, A. & Carlin, J. (2014)", "*Perspectives on Psychological Science* 9(6), 641-651",
                "Mertens, E. (2002)", "*Journal of Portfolio Management* 40(5), 94-107",
                "Fisher, R.A. (1921)", "*Metron* 1, 3-32", "Cohen, J. (1988)",
                "Seabold, S. & Perktold, J. (2010)"):
        assert ref in md, ref
    assert "eq. 7" not in md.lower() and "equation 7" not in md.lower()
    assert "realistic range" not in md and "unusual" not in md


# ---------------------------------------------------------------- no P&L, D20 re-check
def test_r2_forbidden_columns_never_read(monkeypatch):
    """Every pandas read in the pipeline avoids signal/weight/outcome columns and only touches the
    three planned-trade files, model_data.csv and features_monthly.csv."""
    seen = []
    real = pd.read_csv

    def spy(path, *a, **k):
        seen.append((str(path), k.get("usecols")))
        return real(path, *a, **k)

    monkeypatch.setattr(c5.pd, "read_csv", spy)
    timing, n_sizes = c5.collect_timing(), c5.c1_monthly_sample_sizes()
    c5.build_power_table(timing, n_sizes)
    forbidden = {"weight", "z", "raw_signal", "info_ts", "net_ret", "gross_ret", "pnl", "trade_ret",
                 "bacc_handle_yoy", "slot_handle_yoy", "strip_total_win_yoy"}
    allowed_files = ("trades_planned_A.csv", "trades_planned_B_live.csv", "trades_planned_C20.csv",
                     "model_data.csv", "features_monthly.csv")
    assert seen
    for path, cols in seen:
        assert cols is not None, path
        assert not (set(cols) & forbidden), (path, cols)
        assert path.replace("\\", "/").split("/")[-1] in allowed_files, path


def test_r2_module_does_not_import_engine_or_metrics():
    src = open(c5.__file__, encoding="utf-8").read()
    imports = "\n".join(ln for ln in src.splitlines() if ln.startswith(("import ", "from ")))
    for bad in ("engine", "metrics", "sleeves", "overfit", "RUNS_CSV"):
        assert bad not in imports, bad


def test_r2_d20_and_covid_recheck_drops_and_counts(tmp_path):
    """read_planned_trades must DROP a holdout-straddling trade and a covid_flag trade, and count both."""
    p = tmp_path / "t.csv"
    p.write_text("signal_month,entry_session,exit_session,covid_flag,weight\n"
                 "2024-10,2024-11-27,2024-12-31,0,9\n"   # exits ON DEV_END -> kept
                 "2024-11,2024-12-27,2025-01-02,0,9\n"   # straddles holdout -> dropped
                 "2020-04,2020-05-27,2020-06-03,1,9\n",  # covid -> dropped
                 encoding="utf-8")
    trades, audit = c5.read_planned_trades(p)
    assert len(trades) == 1 and trades.signal_month.iloc[0] == "2024-10"
    assert audit == {"n_in_file": 3, "dropped_straddles_holdout": 1, "dropped_covid_flag": 1}
    assert "weight" not in trades.columns


def test_r2_runs_rows_round2():
    """Round 2 appended 8 rows: 6 sleeve/scenario + 2 C1; count-only, primary=False, dev sample."""
    runs = pd.read_csv(RESULTS / "runs.csv")
    v = runs[(runs.step == "confidence")
             & runs.variant.isin(["c5_power_skip_covid_base", "c5_power_corr_skip_covid_base"])]
    assert sorted(zip(v.sleeve, v.n_trades.astype(int))) == [("A", 54), ("B_live", 54), ("C1", 66), ("C20", 24)]
    assert (v["sample"] == "dev").all()
    assert (~v.primary.astype(bool)).all()
    perf = ["sharpe", "max_drawdown", "calmar", "hit_rate", "mean_trade_gross", "mean_trade_net",
            "trade_t_stat", "ann_return", "ann_vol"]
    assert v[perf].isna().all().all()
