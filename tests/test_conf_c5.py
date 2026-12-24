"""
tests/test_conf_c5.py -- tests for src/conf_c5_power.py (CONFIDENCE PACK item C5).

Five kinds of check, matching this project's existing test style (see tests/test_overfit.py):

  1. Hand-worked numeric examples for every formula (min detectable d, annualized Sharpe via
     Lo 2002, trades/years needed, power at a true Sharpe, minimum detectable correlation), computed
     independently in each test's own comment/code and checked against what src/conf_c5_power.py
     returns -- plus self-consistency checks (the "minimum detectable Sharpe" really sits on the 80%
     power boundary; trades_and_years_needed() is its algebraic inverse; power_at_sharpe() is its
     forward version, also checked against a Monte Carlo of the actual test).
  2. A standing guard that this job never reads backtest P&L: the real trades_planned_*.csv files
     have no return/P&L-shaped column, every pandas read uses an explicit usecols list drawn from a
     short whitelist of timing/flag columns, and the source contains no P&L-shaped read.
  3. The D21 `skip_covid_base` variant (docs/DECISIONS.md D21) for every sleeve: counts checked
     against an independent count (stdlib csv + sets, not pandas merges), plus filtering logic on
     synthetic fixtures, and both annualization clocks (calendar vs skipped-months-off).
  4. The verified PRIMARY numbers are pinned, so the variant work cannot silently move them.
  5. End-to-end main(): run against the real project trade-list/data files (read-only; this is
     exactly how `python -m src.conf_c5_power` runs), writing outputs to tmp_path and recording
     (not performing) log_run calls, so the test never touches results/runs.csv or the real
     results/tables/conf_c5_power.csv / results/conf_c5_power.md.

Run:  python -m pytest tests/test_conf_c5.py -q
"""
from __future__ import annotations

import csv
import math
import re

import numpy as np
import pandas as pd
import pytest
from scipy import optimize
from scipy.stats import norm, nct

from src import conf_c5_power as c5
from src.config import DATA, ROOT, TABLES

ALPHA = 0.05
SLEEVES = {"A": 66, "B_live": 66, "C20": 31}
D21_COUNTS = {"A": 54, "B_live": 54, "C20": 24}
POLICY_MONTHS = {str(m) for m in pd.period_range("2020-03", "2021-11", freq="M")}   # the 21 months the primary mask skips (D48)


def _lo_power(s, n, alpha=ALPHA):
    """Independent route (not the module's code): power of the z-test of H0: SR=0 when the TRUE
    per-trade Sharpe is s, SR_hat ~ N(s, (1+s^2/2)/n) under H1 (Lo 2002, IID normal), both tails."""
    crit = norm.ppf(1 - alpha / 2) / math.sqrt(n)
    se1 = math.sqrt((1 + 0.5 * s * s) / n)
    return norm.sf((crit - s) / se1) + norm.cdf((-crit - s) / se1)


# ======================================================================================
# 1a. min_detectable_d_normal / min_detectable_d_exact_t (Cohen 1988)
# ======================================================================================
def test_min_detectable_d_normal_hand_worked():
    """alpha=0.05 two-sided, power=0.80, n=66 (Sleeve A/B_live's actual dev trade count).

    z_(1-alpha/2) = Phi^-1(0.975) = 1.9599639845
    z_power       = Phi^-1(0.80)  = 0.8416212336
    k = 1.9599639845 + 0.8416212336 = 2.8015852181
    d_min = k / sqrt(66) = 2.8015852181 / 8.1240384046 = 0.344851...
    """
    za = norm.ppf(0.975)
    zp = norm.ppf(0.80)
    assert za == pytest.approx(1.9599639845, abs=1e-9)
    assert zp == pytest.approx(0.8416212336, abs=1e-9)
    k = za + zp
    expected = k / math.sqrt(66)
    assert expected == pytest.approx(0.34485130160318433, abs=1e-12)

    got = c5.min_detectable_d_normal(66, alpha=0.05, power=0.80)
    assert got == pytest.approx(expected, abs=1e-12)


def test_min_detectable_d_exact_t_matches_noncentral_t_directly():
    """Cross-check statsmodels' TTestPower against scipy's noncentral-t CDF directly (a
    different code path from the module under test): for a one-sample two-sided t-test with
    n=31 (Sleeve C20's trade count), df=30, the exact power at effect size d solves

        power = 1 - nct.cdf(t_crit, df, nc=d*sqrt(n)) + nct.cdf(-t_crit, df, nc=d*sqrt(n))

    where t_crit = t_(1-alpha/2, df). We don't re-derive d from power (that's what the module
    does); instead we take the module's own answer and confirm it reproduces power=0.80 when
    plugged back into the textbook noncentral-t power formula.
    """
    import scipy.stats as stats

    n, alpha, power = 31, 0.05, 0.80
    df = n - 1
    t_crit = stats.t.ppf(1 - alpha / 2, df)

    d = c5.min_detectable_d_exact_t(n, alpha, power)
    nc = d * math.sqrt(n)
    achieved_power = 1.0 - nct.cdf(t_crit, df, nc) + nct.cdf(-t_crit, df, nc)
    assert achieved_power == pytest.approx(power, abs=1e-6)

    # Exact-t effect size must be a bit LARGER than the normal approximation at small n (the
    # t-distribution's heavier tails make small samples harder, not easier, to detect in).
    d_normal = c5.min_detectable_d_normal(n, alpha, power)
    assert d > d_normal


@pytest.mark.parametrize("n", [24, 54])
def test_exact_t_d_reproduces_80_percent_power_at_the_variant_trade_counts(n):
    """Same direct noncentral-t cross-check as above, for the D21 variant's trade counts (54 = A / B_live, 24 = C20):
    the module's d must give exactly 80% two-sided power when plugged into scipy's noncentral-t CDF."""
    import scipy.stats as stats

    df = n - 1
    t_crit = stats.t.ppf(1 - ALPHA / 2, df)
    d = c5.min_detectable_d_exact_t(n, ALPHA, 0.8)
    nc = d * math.sqrt(n)
    # 1e-5: statsmodels' root solver stops at ~1e-6 in power (about 6e-7 in d), well below anything that matters
    assert 1.0 - nct.cdf(t_crit, df, nc) + nct.cdf(-t_crit, df, nc) == pytest.approx(0.8, abs=1e-5)


def test_min_detectable_d_exact_t_converges_to_normal_as_n_grows():
    """At large n the noncentral-t and normal approximations should nearly coincide."""
    d_exact = c5.min_detectable_d_exact_t(5000, alpha=0.05, power=0.80)
    d_normal = c5.min_detectable_d_normal(5000, alpha=0.05, power=0.80)
    assert d_exact == pytest.approx(d_normal, rel=1e-3)


def test_min_detectable_d_grows_as_trades_shrink():
    """The D21 variant's fewer trades must make a per-trade edge HARDER to see (54 < 66, 24 < 31)."""
    for n_primary, n_variant in ((66, 54), (31, 24)):
        assert c5.min_detectable_d_exact_t(n_variant, ALPHA, 0.8) > c5.min_detectable_d_exact_t(n_primary, ALPHA, 0.8)
        assert c5.min_detectable_d_normal(n_variant, ALPHA, 0.8) > c5.min_detectable_d_normal(n_primary, ALPHA, 0.8)


# ======================================================================================
# 1b. Lo (2002) minimum detectable Sharpe -- self-consistency + a hand-worked example
# ======================================================================================
def test_min_detectable_sharpe_at_power_half_equals_the_critical_value():
    """Derivation note in the module: at power=0.5, z_power=0, so the quadratic collapses to
    S = a = z_(1-alpha/2)/sqrt(n) exactly -- no Lo (2002) variance inflation at all, since the
    detection boundary IS the critical value when power is only a coin flip."""
    n = 66
    s = c5._min_detectable_sharpe_per_trade(n, trades_per_year=8.521, alpha=0.05, power=0.5)
    expected = norm.ppf(0.975) / math.sqrt(n)
    assert s == pytest.approx(expected, abs=1e-9)


def test_min_detectable_sharpe_per_trade_hand_worked_n31_power80():
    """n=31 (Sleeve C20), alpha=0.05, power=0.80:
        a = 1.9599639845 / sqrt(31) = 0.351999...
        b = 0.8416212336 / sqrt(31) = 0.151157...
        A = 1 - 0.5*b^2 = 0.988578...
        B = -2a = -0.703998...
        C = a^2 - b^2 = 0.123903... - 0.022848... = 0.101056...
        S = (-B + sqrt(B^2-4AC)) / (2A)
    """
    n = 31
    a = norm.ppf(0.975) / math.sqrt(n)
    b = norm.ppf(0.80) / math.sqrt(n)
    A = 1 - 0.5 * b * b
    B = -2 * a
    C = a * a - b * b
    expected = (-B + math.sqrt(B * B - 4 * A * C)) / (2 * A)
    assert expected == pytest.approx(0.51281053, abs=1e-6)

    got = c5._min_detectable_sharpe_per_trade(n, trades_per_year=4.134, alpha=0.05, power=0.80)
    assert got == pytest.approx(expected, abs=1e-9)


def test_min_detectable_sharpe_satisfies_its_own_defining_equation():
    """For any (n, alpha, power), S = _min_detectable_sharpe_per_trade(...) must satisfy
    S = a + b*sqrt(1+0.5*S^2) by construction (this is the equation it was solved from) --
    checked here independently of the closed-form algebra, as a pure root-consistency test."""
    for n, power in [(24, 0.8), (31, 0.8), (54, 0.8), (66, 0.8), (66, 0.5), (200, 0.8)]:
        alpha = 0.05
        a = norm.ppf(1 - alpha / 2) / math.sqrt(n)
        b = norm.ppf(power) / math.sqrt(n)
        s = c5._min_detectable_sharpe_per_trade(n, trades_per_year=10.0, alpha=alpha, power=power)
        rhs = a + b * math.sqrt(1 + 0.5 * s * s)
        assert s == pytest.approx(rhs, abs=1e-9)


def test_min_detectable_sharpe_matches_numeric_root_of_the_power_function():
    """Same boundary found a different way: root of the two-tailed power function (brentq), the
    way a skeptical reviewer would recompute it, instead of the module's closed-form quadratic."""
    for n in (24, 31, 54, 66):
        for power in (0.8, 0.5):
            root = optimize.brentq(lambda s: _lo_power(s, n) - power, 1e-4, 3.0, xtol=1e-12)
            got = c5._min_detectable_sharpe_per_trade(n, 10.0, ALPHA, power)
            assert got == pytest.approx(root, rel=2e-3)  # module ignores the (negligible) wrong-sign tail


def test_min_detectable_sharpe_annualized_scales_by_sqrt_trades_per_year():
    n, alpha, power = 66, 0.05, 0.80
    per_trade = c5._min_detectable_sharpe_per_trade(n, trades_per_year=8.521, alpha=alpha, power=power)
    ann = c5.min_detectable_sharpe_annualized(n, trades_per_year=8.521, alpha=alpha, power=power)
    assert ann == pytest.approx(per_trade * math.sqrt(8.521), abs=1e-12)


def test_min_detectable_sharpe_decreases_as_n_grows():
    small = c5.min_detectable_sharpe_annualized(31, trades_per_year=4.134, alpha=0.05, power=0.80)
    large = c5.min_detectable_sharpe_annualized(310, trades_per_year=4.134, alpha=0.05, power=0.80)
    assert large < small


# ======================================================================================
# 1c. trades_and_years_needed() is the algebraic inverse of the Sharpe formula above
# ======================================================================================
def test_trades_and_years_needed_round_trips_with_min_detectable_sharpe():
    """If S_ann is exactly the minimum detectable annualized Sharpe at n trades, then asking
    'how many trades to detect S_ann' must give back n (round trip, both directions of the
    same closed-form derivation in the module docstring)."""
    trades_per_year, alpha, power = 8.521, 0.05, 0.80
    for n in (24, 31, 66, 150):
        s_ann = c5.min_detectable_sharpe_annualized(n, trades_per_year, alpha, power)
        n_back, years_back = c5.trades_and_years_needed(s_ann, trades_per_year, alpha, power)
        assert n_back == pytest.approx(n, rel=1e-6)
        assert years_back == pytest.approx(n / trades_per_year, rel=1e-6)


def test_trades_and_years_needed_hand_worked_sleeve_a_sharpe_1():
    """Sleeve A, trades_per_year=8.521208907741253 (its real dev value), target annualized
    Sharpe = 1.0, alpha=0.05, power=0.80:
        S_target (per trade) = 1.0 / sqrt(8.521208907741253) = 0.342571...
        n = [(za + zp*sqrt(1+0.5*S^2)) / S]^2
    """
    tpy = 8.521208907741253
    s_target = 1.0 / math.sqrt(tpy)
    za, zp = norm.ppf(0.975), norm.ppf(0.80)
    n_expected = ((za + zp * math.sqrt(1 + 0.5 * s_target * s_target)) / s_target) ** 2
    n_got, years_got = c5.trades_and_years_needed(1.0, tpy, alpha=0.05, power=0.80)
    assert n_got == pytest.approx(n_expected, rel=1e-9)
    assert n_got == pytest.approx(68.0, abs=0.5)
    assert years_got == pytest.approx(n_expected / tpy, rel=1e-9)


def test_trades_and_years_needed_rejects_nonpositive_target():
    with pytest.raises(ValueError):
        c5.trades_and_years_needed(0.0, trades_per_year=8.0, alpha=0.05, power=0.80)


# ======================================================================================
# 1d. power_at_sharpe(): the forward version of the same Lo (2002) calculation
# ======================================================================================
def test_power_at_sharpe_hand_worked_sleeve_a_sharpe_1():
    """Sleeve A: n=66, tpy=8.5212 (real dev value), true annualized Sharpe 1.0:
        S    = 1/sqrt(8.5212)                 = 0.342571
        crit = 1.959964/sqrt(66)              = 0.241254
        se1  = sqrt((1 + 0.5*S^2)/66)         = 0.126655
        power = P(Z > (crit - S)/se1) = P(Z > -0.80003) = 0.7882   (the other tail is ~1e-9)
    """
    got = c5.power_at_sharpe(66, 8.521208907741253, 1.0, ALPHA)
    assert got == pytest.approx(0.7882, abs=5e-4)
    s = 1.0 / math.sqrt(8.521208907741253)
    assert got == pytest.approx(_lo_power(s, 66), abs=1e-12)


def test_power_at_sharpe_is_the_inverse_of_the_minimum_detectable_sharpe():
    """Plugging the 80% (50%) detection boundary back in must give 80% (50%) power, up to the wrong-sign tail the
    closed-form boundary ignores (~1e-6 at 80% power; up to ~1e-4 at 50% power with n=24, where the boundary
    IS the critical value)."""
    for n, tpy in ((24, 3.2), (31, 4.134), (54, 6.97), (66, 8.521)):
        boundary80 = c5.min_detectable_sharpe_annualized(n, tpy, ALPHA, 0.8)
        assert c5.power_at_sharpe(n, tpy, boundary80, ALPHA) == pytest.approx(0.8, abs=2e-5)
        boundary50 = c5.min_detectable_sharpe_annualized(n, tpy, ALPHA, 0.5)
        got50 = c5.power_at_sharpe(n, tpy, boundary50, ALPHA)
        assert got50 == pytest.approx(0.5, abs=2e-4) and got50 >= 0.5  # the extra tail only ever ADDS power


def test_power_at_sharpe_monotone_in_sharpe_and_in_trades():
    base = c5.power_at_sharpe(54, 6.97, 0.5, ALPHA)
    assert c5.power_at_sharpe(54, 6.97, 1.0, ALPHA) > base
    assert c5.power_at_sharpe(54, 6.97, 1.5, ALPHA) > c5.power_at_sharpe(54, 6.97, 1.0, ALPHA)
    assert c5.power_at_sharpe(66, 6.97, 0.5, ALPHA) > base  # more trades at the same pace -> more power
    # zero true Sharpe: the test rejects only at its false-positive rate (both tails)
    assert c5.power_at_sharpe(66, 8.521, 0.0, ALPHA) == pytest.approx(ALPHA, abs=1e-12)


def test_power_at_sharpe_matches_a_monte_carlo_of_the_actual_test():
    """Simulate IID normal trade returns with a true per-trade Sharpe of 0.5/sqrt(tpy) and run the
    z-test of H0: SR=0 (SE sqrt(1/n)) exactly as defined; the rejection rate must match the formula."""
    n, tpy, target = 66, 8.521208907741253, 0.5
    s = target / math.sqrt(tpy)
    rng = np.random.default_rng(3)
    x = rng.standard_normal((40000, n)) + s
    sr_hat = x.mean(1) / x.std(1, ddof=1)
    rejected = np.mean(np.abs(sr_hat) * math.sqrt(n) > norm.ppf(1 - ALPHA / 2))
    assert rejected == pytest.approx(c5.power_at_sharpe(n, tpy, target, ALPHA), abs=0.015)


def test_power_at_sharpe_rejects_bad_inputs():
    with pytest.raises(ValueError):
        c5.power_at_sharpe(0, 8.0, 1.0, ALPHA)
    with pytest.raises(ValueError):
        c5.power_at_sharpe(10, 0.0, 1.0, ALPHA)


# ======================================================================================
# 1e. Minimum detectable correlation (Fisher 1921 z-transform / Cohen 1988)
# ======================================================================================
def test_min_detectable_corr_hand_worked_n78():
    """N=78 (the real C1 primary dev sample size), alpha=0.05, power=0.80:
        k = 1.9599639845 + 0.8416212336 = 2.8015852181
        z_min = k / sqrt(78-3) = 2.8015852181 / sqrt(75) = 0.323502...
        r_min = tanh(z_min)
    """
    k = norm.ppf(0.975) + norm.ppf(0.80)
    z_min = k / math.sqrt(78 - 3)
    expected = math.tanh(z_min)
    assert expected == pytest.approx(0.31266747746939, abs=1e-9)

    got = c5.min_detectable_corr(78, alpha=0.05, power=0.80)
    assert got == pytest.approx(expected, abs=1e-12)


def test_min_detectable_corr_round_trips_through_fisher_z():
    """atanh(r_min) * sqrt(N-3) must equal the critical+power z-sum exactly (this is the
    definition, checked independently of the module's own algebra)."""
    n, alpha, power = 100, 0.05, 0.80
    r = c5.min_detectable_corr(n, alpha, power)
    z = math.atanh(r) * math.sqrt(n - 3)
    assert z == pytest.approx(norm.ppf(1 - alpha / 2) + norm.ppf(power), abs=1e-9)


def test_min_detectable_corr_requires_n_above_three():
    with pytest.raises(ValueError):
        c5.min_detectable_corr(3, alpha=0.05, power=0.80)


# ======================================================================================
# 2. Guard: this job must never read backtest P&L
# ======================================================================================
FORBIDDEN_SUBSTRINGS = ("ret", "pnl", "p&l", "p_l", "gross", "net_", "profit", "sharpe")
# Every column the module is allowed to read, from any file. signal_month is a CALENDAR LABEL (which
# month's data the signal used), needed to apply the D21 month flags; it is not an outcome.
ALLOWED_INPUT_COLUMNS = {
    "signal_month", "entry_session", "exit_session", "covid_flag",   # trades_planned_*.csv
    "month", "covid_base_flag",                                      # model_data.csv (+ covid_flag)
    "data_month", "dev_sample", "straddles_holdout",                 # features_monthly.csv (+ covid_flag)
}


def test_trade_list_columns_have_no_pnl():
    """The real planned-trade-list files (what read_planned_trades() reads from) must not
    carry any return/P&L-shaped column -- locks in the pre-registration rule that C5 can only
    ever see trade counts and dates, even if someone later adds a column to these files."""
    for path in c5.SLEEVE_TRADE_FILES.values():
        cols = [c.lower() for c in pd.read_csv(path, nrows=0).columns]
        for col in cols:
            for bad in FORBIDDEN_SUBSTRINGS:
                assert bad not in col, f"{path} has a P&L-shaped column {col!r} -- C5 must not read trade outcomes"


def test_only_timing_and_flag_columns_are_read(monkeypatch):
    """Spy on every pandas read made while building the whole results table: each must pass an
    explicit usecols list that is a subset of ALLOWED_INPUT_COLUMNS (plus covid_flag), and none may
    touch runs.csv, executed trades or an engine output."""
    seen = []
    real = pd.read_csv

    def spy(path, *a, **k):
        seen.append((str(path), tuple(k.get("usecols") or ())))
        return real(path, *a, **k)

    monkeypatch.setattr(c5.pd, "read_csv", spy)
    c5.build_power_table()
    assert len(seen) >= 5  # 3 trade lists + model_data (flags) + features_monthly + model_data (C1)
    for path, cols in seen:
        assert cols, f"{path} was read without usecols (could pull outcome columns)"
        assert set(cols) <= ALLOWED_INPUT_COLUMNS, (path, sorted(set(cols) - ALLOWED_INPUT_COLUMNS))
        assert "runs.csv" not in path and "trades_executed" not in path and "engine" not in path.lower()


def test_source_has_no_pnl_shaped_reads():
    """Static scan of the module's CODE (docstrings stripped): none of the names that would give
    access to an outcome column, an executed-trade table or the run log may appear in it."""
    src = open(c5.__file__, encoding="utf-8").read()
    code = re.sub(r'""".*?"""', "", src, flags=re.S)
    for bad in ("RUNS_CSV", "read_parquet", "net_ret", "pnl", "trade_ret", "gross_ret"):
        assert bad not in code, bad


def test_module_docstring_has_no_unverified_equation_number():
    """The IID Sharpe variance is cited WITHOUT an equation number (the number could not be verified)."""
    src = open(c5.__file__, encoding="utf-8").read()
    assert not re.search(r"\beq\.?\s*7\b", src, flags=re.I)


# ======================================================================================
# 3a. read_planned_trades() / trade_timing() -- timing facts, synthetic fixtures
# ======================================================================================
def _write_trades(path, rows):
    pd.DataFrame(rows, columns=["signal_month", "entry_session", "exit_session", "covid_flag"]).to_csv(path, index=False)


def test_trade_timing_hand_worked(tmp_path):
    path = tmp_path / "tiny_trades.csv"
    _write_trades(path, [
        ("2019-12", "2020-01-02", "2020-01-10", 0),
        ("2020-01", "2020-02-03", "2020-02-14", 0),
        ("2020-02", "2020-03-02", "2020-03-11", 0),
        ("2020-03", "2020-04-01", "2020-04-09", 0),
    ])
    out = c5.sleeve_trade_timing(path)
    assert out["n_trades"] == 4
    # Hand check: span = 2020-01-02 -> 2020-04-01 = 90 days = 90/365.25 years
    assert out["span_years"] == pytest.approx(90 / 365.25, rel=1e-12)
    assert out["trades_per_year"] == pytest.approx(4 / (90 / 365.25), rel=1e-9)
    # Hand check: holding days = [8, 11, 9, 8] -> mean 9.0, median 8.5
    assert out["mean_holding_days"] == pytest.approx(9.0, abs=1e-9)
    assert out["median_holding_days"] == pytest.approx(8.5, abs=1e-9)
    assert out["n_overlapping_trades"] == 0
    # span to the LAST EXIT (the engine's daily series): 2020-01-02 -> 2020-04-09 = 98 days
    assert out["span_to_last_exit_years"] == pytest.approx(98 / 365.25, rel=1e-12)
    assert out["signal_months"] == frozenset({"2019-12", "2020-01", "2020-02", "2020-03"})
    # no month flags given -> the skipped-months clock is unknown, not silently zero
    assert math.isnan(out["trades_per_year_ex_skipped"])


def test_trade_timing_counts_overlapping_trades(tmp_path):
    """A trade that starts BEFORE the previous one has exited is an overlap (Lo/IID caveat)."""
    path = tmp_path / "overlap.csv"
    _write_trades(path, [
        ("2020-01", "2020-01-02", "2020-01-30", 0),
        ("2020-02", "2020-01-20", "2020-02-20", 0),   # starts inside trade 1 -> overlap
        ("2020-03", "2020-02-20", "2020-03-20", 0),   # starts the day trade 2 exits -> NOT an overlap
        ("2020-04", "2020-04-01", "2020-04-20", 0),
    ])
    assert c5.sleeve_trade_timing(path)["n_overlapping_trades"] == 1


def test_trade_timing_skipped_months_clock_hand_worked():
    """Four trades, signal months 2020-01..2020-04, span 90 days. Skipped set {2020-02, 2020-03, 2019-05}:
    only the two months between the first and last signal month count (2019-05 is outside the window).
        eligible_years = 90/365.25 - 2/12 ;  trades_per_year_ex_skipped = 4 / eligible_years
    """
    trades = pd.DataFrame({
        "signal_month": ["2020-01", "2020-02", "2020-03", "2020-04"],
        "entry_session": pd.to_datetime(["2020-01-02", "2020-02-03", "2020-03-02", "2020-04-01"]),
        "exit_session": pd.to_datetime(["2020-01-10", "2020-02-14", "2020-03-11", "2020-04-09"]),
    })
    out = c5.trade_timing(trades, skipped_months={"2020-02", "2020-03", "2019-05"})
    assert out["skipped_months_in_span"] == 2
    span = 90 / 365.25
    assert out["eligible_years"] == pytest.approx(span - 2 / 12, abs=1e-12)
    assert out["trades_per_year_ex_skipped"] == pytest.approx(4 / (span - 2 / 12), rel=1e-12)
    # the calendar-clock pace is untouched by the skipped months
    assert out["trades_per_year"] == pytest.approx(4 / span, rel=1e-12)


def test_trade_timing_skipped_months_everything_skipped_is_nan_not_a_crash():
    trades = pd.DataFrame({
        "signal_month": ["2020-01", "2020-02"],
        "entry_session": pd.to_datetime(["2020-02-03", "2020-03-02"]),
        "exit_session": pd.to_datetime(["2020-02-14", "2020-03-11"]),
    })
    # the span is only ~28 days (0.077 y) but the 2 skipped months inside it are 0.167 y -> no eligible time left
    out = c5.trade_timing(trades, skipped_months={"2020-01", "2020-02"})
    assert math.isnan(out["trades_per_year_ex_skipped"])


def test_sleeve_trade_timing_rejects_missing_timing_columns(tmp_path):
    """If signal_month/entry_session/exit_session/covid_flag were ever renamed (or a P&L file handed to this
    function by mistake), pandas' usecols must raise rather than silently reading something else."""
    path = tmp_path / "bad.csv"
    pd.DataFrame({"trade_return": [0.01, 0.02], "date": ["2020-01-01", "2020-01-02"]}).to_csv(path, index=False)
    with pytest.raises(ValueError):
        c5.sleeve_trade_timing(path)


def test_sleeve_trade_timing_needs_at_least_two_trades(tmp_path):
    path = tmp_path / "one_trade.csv"
    _write_trades(path, [("2020-01", "2020-01-01", "2020-01-05", 0)])
    with pytest.raises(ValueError):
        c5.sleeve_trade_timing(path)


def test_read_planned_trades_ignores_extra_columns_and_applies_the_dev_rules(tmp_path):
    """Extra columns (weights, signals -- even a made-up outcome column) are never read; a trade whose
    exit is after DEV_END (D20) or whose covid_flag is 1 is dropped and counted."""
    path = tmp_path / "mixed.csv"
    pd.DataFrame({
        "signal_month": ["2024-08", "2024-09", "2024-10", "2024-11", "2020-04"],
        "entry_session": ["2024-09-03", "2024-10-01", "2024-11-01", "2024-12-02", "2020-05-01"],
        "exit_session": ["2024-09-30", "2024-10-31", "2024-12-31", "2025-01-03", "2020-05-29"],  # 4th exits in 2025
        "covid_flag": [0, 0, 0, 0, 1],                                                          # 5th is a COVID month
        "weight": [1.0] * 5,
        "outcome_should_never_be_read": [123.0] * 5,
    }).to_csv(path, index=False)
    trades, audit = c5.read_planned_trades(path)
    assert list(trades.columns) == ["signal_month", "entry_session", "exit_session", "covid_flag"]
    assert list(trades["signal_month"]) == ["2024-08", "2024-09", "2024-10"]   # exit 2024-12-31 is dev (inclusive)
    assert audit == {"n_in_file": 5, "dropped_straddles_holdout": 1, "dropped_covid_flag": 1}


def test_real_planned_trades_need_no_dev_or_covid_drops():
    """The real planned lists are already dev-only and COVID-free, so the module's own re-check drops nothing."""
    for path in c5.SLEEVE_TRADE_FILES.values():
        trades, audit = c5.read_planned_trades(path)
        assert audit["dropped_straddles_holdout"] == 0 and audit["dropped_covid_flag"] == 0
        assert audit["n_in_file"] == len(trades)


# ======================================================================================
# 3b. D21 skip_covid_base: scenario logic on synthetic fixtures
# ======================================================================================
def _flags(rows):
    return pd.DataFrame(rows, columns=["month", "covid_flag", "covid_base_flag"])


def test_skipped_month_set_primary_vs_d21():
    flags = _flags([("2020-02", 0, 0), ("2020-03", 1, 0), ("2021-03", 1, 1), ("2022-07", 0, 1), ("2023-07", 0, 0)])
    assert c5.skipped_month_set(flags, c5.PRIMARY) == {"2020-03", "2021-03"}
    assert c5.skipped_month_set(flags, c5.D21) == {"2020-03", "2021-03", "2022-07"}
    with pytest.raises(ValueError):
        c5.skipped_month_set(flags, "nonsense")


def test_apply_scenario_d21_drops_trades_by_signal_month_flag():
    flags = _flags([("2022-05", 1, 1), ("2022-07", 0, 1), ("2023-06", 0, 1), ("2023-07", 0, 0), ("2022-04", 0, 0)])
    trades = pd.DataFrame({
        "signal_month": ["2022-04", "2022-07", "2023-06", "2023-07"],
        "entry_session": pd.to_datetime(["2022-05-02", "2022-08-01", "2023-07-03", "2023-08-01"]),
        "exit_session": pd.to_datetime(["2022-05-10", "2022-08-09", "2023-07-11", "2023-08-09"]),
    })
    kept = c5.apply_scenario(trades, flags, c5.D21)
    assert list(kept["signal_month"]) == ["2022-04", "2023-07"]          # the two covid_base months go
    assert len(trades) == 4                                              # input untouched
    assert c5.apply_scenario(trades, flags, c5.PRIMARY) is trades        # primary changes nothing


def test_apply_scenario_d21_refuses_a_signal_month_missing_from_model_data():
    flags = _flags([("2022-04", 0, 0)])
    trades = pd.DataFrame({
        "signal_month": ["2022-04", "2030-01"],
        "entry_session": pd.to_datetime(["2022-05-02", "2030-02-01"]),
        "exit_session": pd.to_datetime(["2022-05-10", "2030-02-09"]),
    })
    with pytest.raises(ValueError, match="2030-01"):
        c5.apply_scenario(trades, flags, c5.D21)
    with pytest.raises(ValueError):
        c5.apply_scenario(trades, flags, "nonsense")


def test_scenario_label():
    assert c5.scenario_label("A", c5.PRIMARY) == "A"
    assert c5.scenario_label("B_live", c5.D21) == "B_live_skip_covid_base_D21"


# ======================================================================================
# 3c. D21 on the REAL files: independent counts (stdlib csv + sets, not the module's pandas merge)
# ======================================================================================
def _independent_d21_counts():
    base_months, covid_months = set(), set()
    with open(DATA / "model_data.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["covid_base_flag"] == "1":
                base_months.add(r["month"])
            if r["covid_flag"] == "1":
                covid_months.add(r["month"])
    out = {}
    for s in SLEEVES:
        with open(TABLES / f"trades_planned_{s}.csv", newline="", encoding="utf-8") as f:
            months = [r["signal_month"] for r in csv.DictReader(f)]
        out[s] = (len(months), sum(m not in base_months for m in months))
    return out, base_months, covid_months


def test_d21_counts_match_an_independent_count_and_the_expected_numbers():
    counts, _, _ = _independent_d21_counts()
    assert {s: c[0] for s, c in counts.items()} == SLEEVES
    assert {s: c[1] for s, c in counts.items()} == D21_COUNTS
    timing = c5.collect_timing()
    for s in SLEEVES:
        assert timing[(s, c5.PRIMARY)]["n_trades"] == counts[s][0]
        assert timing[(s, c5.D21)]["n_trades"] == counts[s][1]


def test_d21_extra_months_are_exactly_2022_07_to_2023_06():
    """The calendar flags of model_data.csv (the md takes its month names from the masks themselves, not from here)."""
    _, base_months, covid_months = _independent_d21_counts()
    extra = sorted(base_months - covid_months)
    assert extra == [f"2022-{m:02d}" for m in range(7, 13)] + [f"2023-{m:02d}" for m in range(1, 7)]
    assert len(extra) == 12
    assert sorted(covid_months)[0] == "2020-03" and sorted(covid_months)[-1] == "2022-06" and len(covid_months) == 28


def test_d21_keeps_the_calendar_span_and_so_lowers_the_calendar_pace():
    """The 12 dropped months sit in the MIDDLE of the window, so the first/last entry (hence span_years) are
    unchanged and trades_per_year falls in proportion to the trade count -- the engine's own convention."""
    timing = c5.collect_timing()
    for s in SLEEVES:
        p, v = timing[(s, c5.PRIMARY)], timing[(s, c5.D21)]
        assert v["span_years"] == pytest.approx(p["span_years"], abs=1e-12)
        assert v["trades_per_year"] == pytest.approx(p["trades_per_year"] * v["n_trades"] / p["n_trades"], rel=1e-12)
        # 21 months skipped by the primary's policy mask (not the 28 covid_flag months); the variant skips 40
        assert p["skipped_months_in_span"] == 21 and v["skipped_months_in_span"] == 40


def test_skipped_months_clock_matches_an_independent_recomputation_from_raw_files(table):
    """trades_per_year, eligible years and the skipped-months-off boundary for every sleeve x scenario, recomputed with
    stdlib csv + datetime + a numeric root of the power function -- nothing from the module's pandas path."""
    import datetime as dt

    _, base_months, covid_months = _independent_d21_counts()
    for sleeve in SLEEVES:
        with open(TABLES / f"trades_planned_{sleeve}.csv", newline="", encoding="utf-8") as f:
            rows = [(r["signal_month"], dt.date.fromisoformat(r["entry_session"])) for r in csv.DictReader(f)]
        for label, skip in ((sleeve, POLICY_MONTHS), (f"{sleeve}_skip_covid_base_D21", covid_months | base_months)):
            kept = [(m, d) for m, d in rows if label == sleeve or m not in base_months]
            n = len(kept)
            span = (max(d for _, d in kept) - min(d for _, d in kept)).days / 365.25
            lo, hi = min(m for m, _ in kept), max(m for m, _ in kept)
            k = sum(lo <= m <= hi for m in skip)
            tpy, tpy_ex = n / span, n / (span - k / 12)
            r = _row(table, "sleeve_power", label, power=0.8)
            assert r["skipped_months_in_span"] == k
            assert r["trades_per_year"] == pytest.approx(tpy, rel=1e-6)
            assert r["trades_per_year_ex_skipped"] == pytest.approx(tpy_ex, rel=1e-6)
            s_root = optimize.brentq(lambda s_: _lo_power(s_, n) - 0.8, 1e-4, 3.0, xtol=1e-12)
            assert r["min_detectable_sharpe_ann_lo2002"] == pytest.approx(s_root * math.sqrt(tpy), rel=2e-3)
            assert r["min_detectable_sharpe_ann_lo2002_ex_skipped"] == pytest.approx(s_root * math.sqrt(tpy_ex), rel=2e-3)


def test_skipped_months_clock_reproduces_the_reviewers_in_market_pace():
    """Sleeve A: the span minus the 21 months its own policy mask skips -> boundary ~1.15, not ~1.0, and not the ~1.21
    of the older clock that took the 28 covid_flag months off (seven of them hold trades)."""
    t = c5.collect_timing()[("A", c5.PRIMARY)]
    assert t["eligible_years"] == pytest.approx(t["span_years"] - 21 / 12, abs=1e-12)
    assert t["trades_per_year_ex_skipped"] == pytest.approx(t["n_trades"] / t["eligible_years"], abs=1e-12)
    boundary = c5.min_detectable_sharpe_annualized(t["n_trades"], t["trades_per_year_ex_skipped"], ALPHA, 0.8)
    assert boundary == pytest.approx(1.15, abs=0.02)


# ======================================================================================
# 4. The assembled table (real files): variant rows exist, primary numbers are unchanged
# ======================================================================================
@pytest.fixture(scope="module")
def table():
    return c5.build_power_table()


def _row(table, check, sleeve, power=None, target=None):
    m = table[(table["check"] == check) & (table["sleeve"] == sleeve)]
    if power is not None:
        m = m[np.isclose(m["power"], power)]
    if target is not None:
        m = m[np.isclose(m["target_sharpe_ann"], target)]
    assert len(m) == 1, (check, sleeve, power, target, len(m))
    return m.iloc[0]


def test_build_power_table_sleeve_rows_match_real_trade_counts(table):
    """The sleeve trade counts used by this job must match the pre-registered counts the
    'c5_power' task itself quotes (A=66, B_live=66, C20=31), read straight from the real
    results/tables/trades_planned_*.csv files -- not hardcoded anywhere in this test or the
    module."""
    counts = table[table["check"] == "sleeve_power"].drop_duplicates("sleeve").set_index("sleeve")["n_trades"]
    for s, n in SLEEVES.items():
        assert counts[s] == n


@pytest.mark.parametrize("sleeve", SLEEVES)
@pytest.mark.parametrize("power", [0.8, 0.5])
def test_d21_variant_rows_exist_and_use_the_variant_trade_count(table, sleeve, power):
    label = f"{sleeve}_skip_covid_base_D21"
    r = _row(table, "sleeve_power", label, power=power)
    n = D21_COUNTS[sleeve]
    assert r["n_trades"] == n and r["scenario"] == "skip_covid_base_D21"
    assert r["min_detectable_d_normal"] == pytest.approx(c5.min_detectable_d_normal(n, ALPHA, power), abs=1e-12)
    assert r["min_detectable_d_exact_t"] == pytest.approx(c5.min_detectable_d_exact_t(n, ALPHA, power), abs=1e-12)
    tpy = r["trades_per_year"]
    assert r["min_detectable_sharpe_ann_lo2002"] == pytest.approx(c5.min_detectable_sharpe_annualized(n, tpy, ALPHA, power), rel=1e-3)
    # the variant is harder to see per trade than the primary (fewer trades) at the same power
    base = _row(table, "sleeve_power", sleeve, power=power)
    assert r["min_detectable_d_exact_t"] > base["min_detectable_d_exact_t"]
    assert r["min_detectable_sharpe_per_trade"] > base["min_detectable_sharpe_per_trade"]
    # ... and on the skipped-months-off clock the annualized boundary rises too
    assert r["min_detectable_sharpe_ann_lo2002_ex_skipped"] > base["min_detectable_sharpe_ann_lo2002_ex_skipped"]


def test_d21_variant_reported_for_every_sleeve(table):
    """Mirror of the reviewer's blocking check: a sleeve_power row whose label names the sleeve with the D21 trade count."""
    sp = table[table["check"] == "sleeve_power"]
    for s, n in D21_COUNTS.items():
        hit = sp[sp["sleeve"].astype(str).str.contains(s) & (sp["n_trades"] == n)]
        assert len(hit) >= 1, f"no D21 (skip_covid_base) sleeve_power row for {s} with n={n}"


@pytest.mark.parametrize("sleeve,expected", [
    # (verified PRIMARY numbers from the first, reviewed run -- the D21 work must not move them)
    ("A", dict(n=66, d_normal=0.34485130160318433, d_exact=0.3500518365245906, sharpe=1.0156773804664991)),
    ("B_live", dict(n=66, d_normal=0.34485130160318433, d_exact=0.3500518365245906, sharpe=1.0154979163109383)),
    ("C20", dict(n=31, d_normal=0.5031795592529278, d_exact=0.5200215915667069, sharpe=1.0426459974965916)),
])
def test_primary_numbers_are_unchanged(table, sleeve, expected):
    r = _row(table, "sleeve_power", sleeve, power=0.8)
    assert r["n_trades"] == expected["n"]
    assert r["min_detectable_d_normal"] == pytest.approx(expected["d_normal"], abs=1e-9)
    assert r["min_detectable_d_exact_t"] == pytest.approx(expected["d_exact"], abs=1e-9)
    assert r["min_detectable_sharpe_ann_lo2002"] == pytest.approx(expected["sharpe"], abs=1e-9)


def test_primary_trades_needed_and_corr_numbers_are_unchanged(table):
    a1 = _row(table, "trades_needed_for_target_sharpe", "A", target=1.0)
    assert a1["trades_needed"] == pytest.approx(68.04912433302762, abs=1e-6)
    assert a1["years_needed"] == pytest.approx(7.985853306707117, abs=1e-6)
    assert _row(table, "c1_monthly_correlation_power", "C1_primary", power=0.8)["min_detectable_corr"] == pytest.approx(0.31266747746939, abs=1e-9)
    assert _row(table, "c1_monthly_correlation_power", "C1_skip_covid_base_D21", power=0.8)["min_detectable_corr"] == pytest.approx(0.33900381226431486, abs=1e-9)


def test_trades_needed_rows_cover_primary_and_variant_and_round_trip(table):
    labels = list(SLEEVES) + [f"{s}_skip_covid_base_D21" for s in SLEEVES]
    for label in labels:
        sub = table[(table["check"] == "trades_needed_for_target_sharpe") & (table["sleeve"] == label)]
        assert sorted(sub["target_sharpe_ann"]) == [0.5, 1.0, 1.5]
        for _, r in sub.iterrows():
            s = r["target_sharpe_ann"] / math.sqrt(r["trades_per_year"])
            n_root = optimize.brentq(lambda n: _lo_power(s, n) - 0.8, 2, 1e5)       # independent numeric root
            assert r["trades_needed"] == pytest.approx(n_root, rel=2e-3)
            assert r["years_needed"] == pytest.approx(r["trades_needed"] / r["trades_per_year"], rel=1e-4)


def test_target_sharpe_1_5_is_already_detectable_with_the_trades_in_hand(table):
    """Wording check for the md: Sharpe 1.5 needs FEWER trades than every sleeve (and variant) already has."""
    sub = table[(table["check"] == "trades_needed_for_target_sharpe") & (table["target_sharpe_ann"] == 1.5)]
    assert len(sub) == 6 and (sub["trades_needed"] < sub["n_trades"]).all()
    # ... while 1.0 is just out of reach and 0.5 far out of reach
    one = table[(table["check"] == "trades_needed_for_target_sharpe") & (table["target_sharpe_ann"] == 1.0)]
    assert (one["trades_needed"] > one["n_trades"]).all()
    half = table[(table["check"] == "trades_needed_for_target_sharpe") & (table["target_sharpe_ann"] == 0.5)]
    assert (half["trades_needed"] > 3 * half["n_trades"]).all()


def test_power_at_true_sharpe_rows(table):
    labels = list(SLEEVES) + [f"{s}_skip_covid_base_D21" for s in SLEEVES]
    for label in labels:
        got = [_row(table, "power_at_true_sharpe", label, target=t) for t in (0.5, 1.0, 1.5)]
        powers = [g["power_achieved"] for g in got]
        assert powers == sorted(powers) and 0.2 < powers[0] < 0.35 and 0.7 < powers[1] < 0.8 and powers[2] > 0.95
        for g in got:
            assert g["power_achieved"] == pytest.approx(
                _lo_power(g["target_sharpe_ann"] / math.sqrt(g["trades_per_year"]), g["n_trades"]), abs=2e-3)


def test_z_versus_t_ordering_is_documented_not_a_defect(table):
    """normal d*sqrt(tpy) < Lo (z-based, variance-corrected) < exact-t d*sqrt(tpy), for every sleeve and variant."""
    for label in list(SLEEVES) + [f"{s}_skip_covid_base_D21" for s in SLEEVES]:
        r = _row(table, "sleeve_power", label, power=0.8)
        root = math.sqrt(r["trades_per_year"])
        assert r["min_detectable_d_normal"] * root < r["min_detectable_sharpe_ann_lo2002"] < r["min_detectable_sharpe_ann_exact_t"]
        # the exact-t column is simply the exact-t effect size annualized (trades_per_year is stored rounded to 3 dp)
        assert r["min_detectable_sharpe_ann_exact_t"] == pytest.approx(r["min_detectable_d_exact_t"] * root, rel=1e-3)


def test_overlap_counts_are_reported(table):
    assert _row(table, "sleeve_power", "A", power=0.8)["n_overlapping_trades"] == 0
    assert _row(table, "sleeve_power", "B_live", power=0.8)["n_overlapping_trades"] == 0
    assert _row(table, "sleeve_power", "C20", power=0.8)["n_overlapping_trades"] == 5


def test_unknown_row_key_is_an_error_not_a_silently_dropped_column(monkeypatch):
    monkeypatch.setattr(c5, "COLUMNS", [c for c in c5.COLUMNS if c != "power_achieved"])
    with pytest.raises(ValueError, match="power_achieved"):
        c5.build_power_table()


# ======================================================================================
# 5. c1_monthly_sample_sizes() -- synthetic dev/holdout/covid filtering
# ======================================================================================
def test_c1_monthly_sample_sizes_filters_correctly(tmp_path, monkeypatch):
    ml_dir = tmp_path / "ml"
    ml_dir.mkdir()
    feat = pd.DataFrame({
        "data_month": ["2016-01", "2016-02", "2020-04", "2024-11", "2024-12"],
        "dev_sample": [True, True, True, True, True],
        "straddles_holdout": [False, False, False, True, False],  # 2024-11 dropped (D20)
        "covid_flag": [0, 0, 1, 0, 0],                             # 2020-04 dropped (COVID)
    })
    feat.to_csv(ml_dir / "features_monthly.csv", index=False)

    md = pd.DataFrame({
        "month": ["2016-01", "2016-02", "2020-04", "2024-11", "2024-12"],
        "covid_base_flag": [0, 1, 0, 0, 0],  # 2016-02 would drop under the D21 variant
    })
    md.to_csv(tmp_path / "model_data.csv", index=False)

    monkeypatch.setattr(c5, "DATA", tmp_path)
    out = c5.c1_monthly_sample_sizes()
    # Survives dev_sample & ~straddles_holdout & covid_flag==0: 2016-01, 2016-02, 2024-12 -> N=3
    assert out["n_primary"] == 3
    # D21 also excludes covid_base_flag==1 (2016-02) -> N=2
    assert out["n_skip_covid_base"] == 2


def test_c1_walk_forward_training_minimum_still_matches_the_md_statement():
    """The md says C1 needs at least 24 earlier months to train on. Check C1's own constant (source text only,
    no import and no result file is read) so the sentence is revisited if C1 changes it."""
    text = (ROOT / "src" / "conf_c1_nowcast.py").read_text(encoding="utf-8")
    assert re.search(r"^MIN_TRAIN_MONTHS\s*=\s*24\b", text, flags=re.M)


# ======================================================================================
# 6. End-to-end main() against the real project files, outputs redirected to tmp_path
# ======================================================================================
@pytest.fixture(scope="module")
def e2e(tmp_path_factory):
    """Run the real main() once (real trades_planned_*.csv / model_data.csv / features_monthly.csv, read-only --
    exactly what `python -m src.conf_c5_power` does), with the two output files redirected to a tmp dir and
    log_run replaced by a recorder, so this never writes to the real results/ directory."""
    tmp = tmp_path_factory.mktemp("c5_e2e")
    out_csv, out_md = tmp / "conf_c5_power.csv", tmp / "conf_c5_power.md"
    logged = []
    mp = pytest.MonkeyPatch()
    mp.setattr(c5, "OUT_CSV", out_csv)
    mp.setattr(c5, "OUT_MD", out_md)
    mp.setattr(c5, "log_run", lambda **kw: (logged.append(kw), "fake_id")[1])
    try:
        c5.main()
    finally:
        mp.undo()
    return {"csv": pd.read_csv(out_csv), "csv_text": out_csv.read_text(encoding="utf-8"),
            "md": out_md.read_text(encoding="utf-8"), "logged": logged}


def test_main_writes_csv_and_md(e2e):
    table = e2e["csv"]
    assert set(table["check"]) == {"sleeve_power", "trades_needed_for_target_sharpe", "power_at_true_sharpe",
                                   "c1_monthly_correlation_power"}
    assert set(table["sleeve"]) == set(SLEEVES) | {f"{s}_skip_covid_base_D21" for s in SLEEVES} | {"C1_primary", "C1_skip_covid_base_D21"}
    assert list(table.columns) == c5.COLUMNS


def test_main_logs_one_row_per_sleeve_scenario_and_c1_scenario_with_counts_only(e2e):
    logged = e2e["logged"]
    # 3 sleeves x 2 scenarios + the C1 correlation check x 2 scenarios
    assert len(logged) == 8
    assert all(call["step"] == "confidence" for call in logged)
    for call in logged:
        # only a trade/month COUNT is ever logged, never a return/Sharpe/P&L-shaped metric (C5 pre-registration rule)
        assert set(call["metrics"].keys()) == {"n_trades"}
        assert call["primary"] is False
        assert call["sample"] == "dev"
    by_variant = {}
    for call in logged:
        by_variant.setdefault(call["variant"], []).append((call["sleeve"], call["metrics"]["n_trades"]))
    assert sorted(by_variant["c5_power"]) == sorted(SLEEVES.items())
    assert sorted(by_variant["c5_power_skip_covid_base"]) == sorted(D21_COUNTS.items())
    assert by_variant["c5_power_corr"] == [("C1", 78)]
    assert by_variant["c5_power_corr_skip_covid_base"] == [("C1", 66)]


def test_csv_whole_number_columns_are_written_as_integers(e2e):
    """skipped_months_in_span / n_overlapping_trades are counts: '21' and '0', not '21.0' / '0.0' (blank on C1 rows)."""
    lines = e2e["csv_text"].splitlines()
    header = lines[0].split(",")
    i_skip, i_ov = header.index("skipped_months_in_span"), header.index("n_overlapping_trades")
    a = next(l for l in lines if l.startswith("sleeve_power,A,primary,66,")).split(",")
    assert a[i_skip] == "21" and a[i_ov] == "0"
    c20_var = next(l for l in lines if l.startswith("sleeve_power,C20_skip_covid_base_D21,")).split(",")
    assert c20_var[i_skip] == "40" and c20_var[i_ov] == "3"
    c1 = next(l for l in lines if l.startswith("c1_monthly_correlation_power,C1_primary,")).split(",")
    assert c1[i_skip] == "" and c1[i_ov] == ""


def test_main_no_log_rewrites_the_outputs_without_touching_the_run_log(tmp_path, monkeypatch):
    """--no-log (main(log=False)) is for wording-only re-renders: same files, zero log_run calls."""
    monkeypatch.setattr(c5, "OUT_CSV", tmp_path / "c5.csv")
    monkeypatch.setattr(c5, "OUT_MD", tmp_path / "c5.md")
    calls = []
    monkeypatch.setattr(c5, "log_run", lambda **kw: calls.append(kw))
    c5.main(log=False)
    assert calls == []
    assert (tmp_path / "c5.csv").exists() and (tmp_path / "c5.md").exists()


def test_md_has_the_required_sections_and_citations(e2e):
    md = e2e["md"]
    for needle in ("CANNOT detect", "Which clock?", "skip_covid_base", "D21", "reliably",
                   "Lo, A.W. (2002)", "Cohen, J. (1988)", "Fisher, R.A. (1921)",
                   "Mertens, E. (2002)", "Bailey, D.H. & Lopez de Prado, M. (2014)",
                   "Gelman, A. & Carlin, J. (2014)", "Seabold, S. & Perktold, J. (2010)"):
        assert needle in md, needle


def test_md_removed_the_unsourced_claims_and_the_more_data_wording(e2e):
    md = e2e["md"]
    assert "realistic range" not in md
    assert "are unusual" not in md
    assert "MORE" not in md
    assert "eq. 7" not in md and "Eq. 7" not in md


def test_md_says_sharpe_1_5_is_already_detectable(e2e):
    md = e2e["md"]
    line = next(l for l in md.splitlines() if l.startswith("- **Sharpe 1.5"))
    assert "already detectable at the current sample size" in line
    assert "A 31 vs 66 (25 vs 54)" in line and "B_live 31 vs 66 (25 vs 54)" in line and "C20 16 vs 31 (12 vs 24)" in line
    assert next(l for l in md.splitlines() if l.startswith("- **Sharpe 1.0")).count("just short") == 1
    assert "not detectable with the trades in hand" in next(l for l in md.splitlines() if l.startswith("- **Sharpe 0.5"))


def test_md_bottom_line_states_the_clock_behind_the_headline(e2e):
    """The reviewer's note: the 'about 1.0' headline depends on the annualization clock, so the FIRST paragraph of
    the bottom line must say so (and give the other clock's range), not only a later section."""
    md = e2e["md"]
    first = md.split("## Bottom line: what this sample size CANNOT detect")[1].strip().splitlines()[0]
    assert "calendar clock the engine uses" in first and "taken off the clock" in first
    assert "about 1.0 or more" in first and "1.2 to 1.4" in first


def test_md_states_both_annualization_clocks_with_the_numbers(e2e):
    md, t = e2e["md"], e2e["csv"]
    assert "Calendar clock" in md and "Skipped months taken off the clock" in md and "src/lib/metrics.summarize" in md
    for s in SLEEVES:
        for label, version in ((s, "primary"), (f"{s}_skip_covid_base_D21", "D21 skip_covid_base")):
            r = _row(t, "sleeve_power", label, power=0.8)
            line = next(l for l in md.splitlines() if l.startswith(f"| {s} | {version} |"))
            assert line.endswith(f"| {r['min_detectable_sharpe_ann_lo2002']:.2f} | "
                                 f"{r['min_detectable_sharpe_ann_lo2002_ex_skipped']:.2f} |")
            assert f"| {int(r['n_trades'])} |" in line


def test_md_engine_span_caveat_matches_an_independent_calculation(e2e):
    """The md bounds how far the headline boundary would move if the span ran to the last EXIT (the engine's daily
    series covers first entry -> last exit, zeros when flat). The boundary is S_trade(n) * sqrt(n / span), and the
    per-trade part does not depend on the span, so its relative change is sqrt(span_entry / span_exit) - 1. Recompute
    that from the raw files (stdlib csv + datetime) and compare with the percentage printed in the md."""
    import datetime as dt

    _, base_months, _ = _independent_d21_counts()
    worst = 0.0
    for sleeve in SLEEVES:
        with open(TABLES / f"trades_planned_{sleeve}.csv", newline="", encoding="utf-8") as f:
            rows = [(r["signal_month"], dt.date.fromisoformat(r["entry_session"]), dt.date.fromisoformat(r["exit_session"]))
                    for r in csv.DictReader(f)]
        for drop_base in (False, True):
            kept = [r for r in rows if not (drop_base and r[0] in base_months)]
            first = min(r[1] for r in kept)
            span_entry = (max(r[1] for r in kept) - first).days / 365.25
            span_exit = (max(r[2] for r in kept) - first).days / 365.25
            worst = max(worst, abs(math.sqrt(span_entry / span_exit) - 1))
    shown = float(re.search(r"by less than ([0-9.]+)% \(bound rounded up\)", e2e["md"]).group(1)) / 100
    assert worst <= shown < worst + 0.001             # a true upper bound, rounded UP to the next 0.1%
    assert 0 < worst < 0.02                          # a ~1% effect at most: the entry-span headline is safe to quote
    assert "every session from the first entry to the last exit with zeros" in e2e["md"]


def test_md_numbers_match_csv(e2e):
    md, t = e2e["md"], e2e["csv"]
    for s in SLEEVES:
        r80, r50 = _row(t, "sleeve_power", s, power=0.8), _row(t, "sleeve_power", s, power=0.5)
        assert f"{r80['min_detectable_sharpe_ann_lo2002']:.2f} or larger" in md
        assert f"{r80['min_detectable_d_exact_t']:.2f} standard deviations" in md
        assert f"{r50['min_detectable_sharpe_ann_lo2002']:.2f} or larger" in md
        v80 = _row(t, "sleeve_power", f"{s}_skip_covid_base_D21", power=0.8)
        assert f"{v80['min_detectable_d_exact_t']:.2f} standard deviations" in md
    for _, r in t[t["check"] == "trades_needed_for_target_sharpe"].iterrows():
        assert f"| {r['sleeve']} | {r['target_sharpe_ann']:.1f} | {r['trades_needed']:.0f} | {r['years_needed']:.1f} |" in md
    assert "|r| >= 0.31" in md and "|r| >= 0.34" in md
    for label in list(SLEEVES) + [f"{s}_skip_covid_base_D21" for s in SLEEVES]:
        pw = [_row(t, "power_at_true_sharpe", label, target=g)["power_achieved"] for g in (0.5, 1.0, 1.5)]
        n = int(_row(t, "power_at_true_sharpe", label, target=0.5)["n_trades"])
        assert f"| {label} | {n} | {100 * pw[0]:.0f}% | {100 * pw[1]:.0f}% | {100 * pw[2]:.0f}% |" in md


def test_md_plain_english_claims_are_consistent(e2e):
    """At 50% power the boundary is ~0.70: a true Sharpe of 0.8 is detected MORE than half the time, so 'any edge
    below ~1.0 is invisible' would overstate; the md frames the boundary as 'reliably' (80%), never as 'never'."""
    md = e2e["md"]
    assert "reliably" in md
    tpy = c5.collect_timing()[("A", c5.PRIMARY)]["trades_per_year"]
    assert 0.5 < c5.power_at_sharpe(66, tpy, 0.8, ALPHA) < 0.8
    # the md lists the same dropped-trade audit it computed (0 holdout-straddling / 0 COVID-flagged per sleeve)
    assert "A 0/0, B_live 0/0, C20 0/0" in md
    # the shared-months and overlap caveats are data-derived
    assert "A and B_live trade the same 66 signal months" in md and "all 31 of C20's signal months" in md
    assert "5 of its 31 planned holds start before the previous hold has ended" in md
