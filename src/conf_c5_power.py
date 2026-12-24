"""
conf_c5_power.py -- CONFIDENCE PACK item C5, power analysis (notes/ANALYSIS_PLAN.md
"CONFIDENCE PACK", docs/DECISIONS.md D22). Pre-registered 2026-10-03 ~05:40, BEFORE any
backtest P&L exists: "improve confidence without cheating" (owner).

PLAIN-ENGLISH OVERVIEW (read this first)
------------------------------------------------------------------------------------
With only 24-66 trades per sleeve over ~7.5 dev years, how SMALL a true edge could this
project possibly have ruled out, even if the backtest had come back showing nothing? That
question has to be answered BEFORE reading any backtest return, or the answer gets
contaminated by exactly the kind of hindsight / data-snooping bias the whole confidence
pack exists to guard against (see notes/ANALYSIS_PLAN.md "Overfitting controls").

This script reads ONLY trade COUNTS and DATES (never a return, P&L, weight-as-performance,
or any other outcome column) from the three primary sleeves' planned-trade lists, plus the
monthly sample size used by the C1 nowcast check, and asks: at this sample size, what is
the SMALLEST true effect (mean per-trade return in units of its own volatility; annualized
Sharpe ratio; monthly correlation) a standard test could reliably (80% of the time, or 50%
of the time) tell apart from zero at the usual 5% false-positive rate? Symmetrically, how
many trades or years would it take to reliably detect a true Sharpe of 0.5, 1.0 or 1.5, and
how often would the trades already in hand catch each of those? The answers are sobering by
design -- results/conf_c5_power.md states plainly what this sample size CANNOT detect,
regardless of what the (separately run) backtest shows.

TWO SCENARIOS PER SLEEVE (docs/DECISIONS.md D21, D48)
------------------------------------------------------------------------------------
  primary              the primary sleeves: skip the signal months of the policy-based RESTRICTED
                       state (D48 regime mask, 2020-03..2021-11).
  skip_covid_base_D21  the owner-approved variant: skip signal months with covid_flag == 1 or
                       covid_base_flag == 1 (2020-03..2023-06, i.e. also the months whose
                       year-over-year base is COVID-depressed). Labelled "<sleeve>_skip_covid_base_D21".
                       Its trades are the primary list without those months: rebuilding step 2's own
                       <sleeve>_skip_covid_base config would mean reading the signals. That config can
                       have one more trade (signal month 2020-02, whose entry only the primary mask blocks).
Both are reported side by side; the primary is never changed by the variant. The skipped months come from
the sleeves' own mask (src/lib/sleeves.RegimeMask).

INPUTS -- deliberately narrow (never opens an engine output, a return column, or runs.csv)
------------------------------------------------------------------------------------
  - results/tables/trades_planned_A.csv, trades_planned_B_live.csv, trades_planned_C20.csv:
    only signal_month (a calendar label), entry_session / exit_session (trade TIMING) and
    covid_flag. These files have no return/P&L column at all -- see tests/test_conf_c5.py::
    test_trade_list_columns_have_no_pnl (a schema check, so this stays true if the files are
    regenerated) and test_only_timing_and_flag_columns_are_read.
    They must be the current lists (python -m src.lib.sleeves, policy mask): lists built with the older
    covid_flag mask have no trades in 2021-12..2022-06, and those months would stay on the clock.
  - data/model_data.csv: only month / covid_flag / covid_base_flag (D21 + skipped-month counts).
  - data/ml/features_monthly.csv: only dev_sample / straddles_holdout / covid_flag (D20 boundary
    + primary COVID exclusion), to count the C1-style monthly sample size N.
  The planned trade lists are re-checked against D20 (exit_session <= DEV_END) and covid_flag == 0;
  anything that fails would be DROPPED and the count reported (today: 0 dropped).

METHODS (full citations repeated in results/conf_c5_power.md)
------------------------------------------------------------------------------------
(i)  One-sample, two-sided t-test minimum detectable effect size d = mean / std of the
     per-trade return (Cohen, J. (1988), "Statistical Power Analysis for the Behavioral
     Sciences," 2nd ed., Lawrence Erlbaum, ch. 2). Two versions are reported: the familiar
     normal (large-sample) approximation d = (z_(1-a/2) + z_power) / sqrt(n), and the exact
     version that uses the noncentral-t distribution for the true (small, n < 70) sample
     size, via statsmodels' TTestPower (itself an implementation of Cohen's framework).

(ii) Annualized Sharpe ratio minimum detectable, using Lo, A.W. (2002), "The Statistics of
     Sharpe Ratios," Financial Analysts Journal 58(4), 36-52: for IID returns the Sharpe ratio
     estimator SR_hat over n observations is asymptotically Normal(SR_true, (1 + 0.5*SR_true^2)/n)
     (the IID result of Lo 2002; for non-normal returns the variance also depends on skewness and
     kurtosis -- Mertens 2002, used by Bailey & Lopez de Prado 2014 -- which is NOT applied here
     because the trade returns are deliberately never read. For normal returns it reduces to
     Lo's formula.) A one-sample z-test of H0: SR=0 uses SE under the NULL, sqrt(1/n); POWER
     against a true SR uses the (larger) SE under that ALTERNATIVE, sqrt((1+0.5*SR^2)/n) -- using
     one SE for both, as a quick approximation would, understates how hard small-sample Sharpe
     ratios are to detect. Solving "reject with probability = power, given true per-trade
     Sharpe S" for the smallest detectable S (full algebra in _min_detectable_sharpe_per_trade's
     docstring) gives a closed-form quadratic; multiplying the per-trade answer by
     sqrt(trades/year) annualizes it (the sqrt rule is valid for IID trades only -- Lo 2002).
     The same equation inverted gives trades/years needed to detect a chosen target annualized
     Sharpe (0.5/1.0/1.5), and evaluated forwards gives the power of the sample in hand.

     ANNUALIZATION CLOCK. trades/year needs a calendar. The HEADLINE uses the project's own
     convention (src/lib/metrics.summarize: trades divided by the calendar years from the first
     to the last trade), so the skipped COVID months count as calendar time with no trades.
     Because that choice moves the headline, a second version divides by the calendar years
     MINUS the skipped months that fall inside the trading window ("_ex_skipped" columns).

(iii) Minimum detectable Pearson correlation for the C1-style monthly nowcast (N ~ 66-78):
     Fisher, R.A. (1921), "On the 'Probable Error' of a Coefficient of Correlation Deduced
     from a Small Sample," Metron 1, 3-32 (the z = atanh(r) variance-stabilizing transform,
     Var(z) = 1/(N-3)), with Cohen (1988) ch. 3's sample-size approximation solved for r
     instead of N.

All of (i)-(iii) are the standard "t-test approximation" the C5 task calls for: a
closed-form power calculation from the TEST's sampling theory, not a simulation and not a
read of any actual trade/forecast outcome.
"""
from __future__ import annotations

import math

import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm
from statsmodels.stats.power import TTestPower

from src.config import DATA, DEV_END, RESULTS, SAMPLE_START, TABLES
from src.lib.runlog import log_run

ALPHA = 0.05
POWER_LEVELS = (0.80, 0.50)
TARGET_SHARPES = (0.5, 1.0, 1.5)
DEV_END_TS = pd.Timestamp(DEV_END)  # D20: the WHOLE trade window must end on/before this date
NEAR_MISS_POWER = 0.70  # md wording only: below the 80% target but at/above this = "just short"

SLEEVE_TRADE_FILES = {
    "A": TABLES / "trades_planned_A.csv",
    "B_live": TABLES / "trades_planned_B_live.csv",
    "C20": TABLES / "trades_planned_C20.csv",
}

# The two scenarios reported for every sleeve (D21). Variant rows are labelled <sleeve>_<scenario>.
PRIMARY = "primary"
D21 = "skip_covid_base_D21"
SCENARIOS = (PRIMARY, D21)
SCENARIO_REGIME = {PRIMARY: "policy", D21: "d21_covid_base"}   # the sleeves' own regime masks (src/lib/sleeves.REGIMES)

OUT_CSV = TABLES / "conf_c5_power.csv"
OUT_MD = RESULTS / "conf_c5_power.md"

# Fixed CSV column order (new columns are appended where they belong; old column names are unchanged).
COLUMNS = [
    "check", "sleeve", "scenario", "n_trades", "span_years", "skipped_months_in_span", "eligible_years",
    "trades_per_year", "trades_per_year_ex_skipped", "mean_holding_days", "n_overlapping_trades",
    "alpha", "power",
    "min_detectable_d_normal", "min_detectable_d_exact_t", "min_detectable_sharpe_per_trade",
    "min_detectable_sharpe_ann_lo2002", "min_detectable_sharpe_ann_exact_t",
    "min_detectable_sharpe_ann_lo2002_ex_skipped",
    "target_sharpe_ann", "trades_needed", "years_needed", "power_achieved",
    "min_detectable_corr",
]


def scenario_label(sleeve: str, scenario: str) -> str:
    """Row label: the bare sleeve name for the primary spec, '<sleeve>_skip_covid_base_D21' for the variant."""
    return sleeve if scenario == PRIMARY else f"{sleeve}_{scenario}"


# ======================================================================================
# Building blocks (Cohen 1988 t-test / correlation power; Lo 2002 Sharpe standard error)
# ======================================================================================
def _z(p: float) -> float:
    """Standard normal quantile (Phi^-1). `_z(1 - alpha/2)` is the two-sided critical value;
    `_z(power)` is the power quantile -- the two pieces every formula below combines."""
    return float(norm.ppf(p))


def min_detectable_d_normal(n: int, alpha: float, power: float) -> float:
    """
    Cohen (1988) ch. 2, normal (large-sample) approximation to the one-sample two-sided
    t-test's minimum detectable effect size d = mean/std:

        d_min = (z_(1-alpha/2) + z_power) / sqrt(n)

    This is the textbook "t-test approximation" -- exact for n -> infinity, a slight
    UNDER-estimate of the true minimum detectable d for the small n (24-66) this project
    has, which is exactly why min_detectable_d_exact_t() below is reported alongside it.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1; got {n}")
    k = _z(1 - alpha / 2.0) + _z(power)
    return k / math.sqrt(n)


def min_detectable_d_exact_t(n: int, alpha: float, power: float) -> float:
    """
    Exact one-sample two-sided t-test minimum detectable effect size: solves Cohen's same
    framework using the actual noncentral-t sampling distribution at n-1 degrees of freedom
    (statsmodels.stats.power.TTestPower), rather than the normal approximation above. Always
    somewhat LARGER than min_detectable_d_normal() at small n, because the t-distribution's
    heavier tails widen the critical region.
    """
    if n < 2:
        raise ValueError(f"n must be >= 2 for the exact t-test; got {n}")
    test = TTestPower()
    d = test.solve_power(effect_size=None, nobs=n, alpha=alpha, power=power, alternative="two-sided")
    if not isinstance(d, float):
        # At some n (73, 87, 92, ...) that solver fails and returns an array, even with the wrong sign: bracket the root instead.
        d0 = min_detectable_d_normal(n, alpha, power)
        d = brentq(lambda x: test.power(x, n, alpha, alternative="two-sided") - power, 0.9 * d0, 1.6 * d0)
    return float(d)


def _min_detectable_sharpe_per_trade(n: int, trades_per_year: float, alpha: float, power: float) -> float:
    """
    Minimum detectable PER-TRADE (non-annualized) Sharpe ratio S, using Lo (2002)'s
    asymptotic variance of the Sharpe-ratio estimator, Var(SR_hat) = (1 + 0.5*SR_true^2) / n
    (IID normal returns). (`trades_per_year` is unused here -- the per-trade answer does not
    depend on the calendar -- and is kept so every caller has one signature.)

    Derivation (the two-standard-error approach a proper power calculation needs: the
    critical value is calibrated under H0, power is evaluated under the alternative, and
    these two variances are NOT the same here):
      - Under H0 (SR=0): SE_0 = sqrt(1/n); reject if |SR_hat| > z_(1-a/2) * SE_0.
      - Under H1 (SR=S, S>0): SR_hat ~ Normal(S, SE_1^2), SE_1 = sqrt((1+0.5*S^2)/n).
        Power = P(SR_hat > z_(1-a/2)*SE_0) = Phi( (S - z_(1-a/2)*SE_0) / SE_1 ).
      - Set that equal to the target power and solve for S. With a = z_(1-a/2)/sqrt(n),
        b = z_power/sqrt(n):
            S = a + b * sqrt(1 + 0.5*S^2)
        Squaring both sides gives a quadratic in S:
            (1 - 0.5*b^2) * S^2  -  2*a*S  +  (a^2 - b^2)  =  0
        whose root with S >= a (the physically meaningful one, since S - a = b*sqrt(...) >= 0)
        is returned below. (Sanity check: at power=0.5, z_power=0 => b=0, and the quadratic
        collapses to S = a exactly -- the detection boundary IS the critical value when power
        is only 50%, which is the expected degenerate case.)
    """
    if n < 1:
        raise ValueError(f"n must be >= 1; got {n}")
    a = _z(1 - alpha / 2.0) / math.sqrt(n)
    b = _z(power) / math.sqrt(n)
    A = 1.0 - 0.5 * b * b
    B = -2.0 * a
    C = a * a - b * b
    disc = B * B - 4.0 * A * C
    if disc < 0 or A <= 0:
        # Not reachable for the alpha/power/n combinations this project uses (b is tiny
        # since power <= 0.8 and n >= 24), but guarded rather than silently returning a
        # wrong number if this is ever called at a much smaller n.
        return float("nan")
    return (-B + math.sqrt(disc)) / (2.0 * A)


def min_detectable_sharpe_annualized(n: int, trades_per_year: float, alpha: float, power: float) -> float:
    """Annualized minimum detectable Sharpe = per-trade minimum detectable Sharpe (Lo 2002
    standard error) * sqrt(trades/year) -- the same sqrt(periods) annualization
    src.lib.metrics.summarize() uses for trade_sharpe_ann, applied to the DETECTION BOUNDARY
    instead of an observed Sharpe."""
    s_trade = _min_detectable_sharpe_per_trade(n, trades_per_year, alpha, power)
    return s_trade * math.sqrt(trades_per_year)


def trades_and_years_needed(target_sharpe_ann: float, trades_per_year: float, alpha: float, power: float) -> tuple[float, float]:
    """
    Inverts _min_detectable_sharpe_per_trade(): given a TARGET annualized Sharpe, how many
    trades (and, at this sleeve's own trade pace, how many years) would be needed for that
    Sharpe to sit exactly at the detection boundary? Converting the annualized target to a
    per-trade target S = target_sharpe_ann / sqrt(trades_per_year) and solving
    S = a + b*sqrt(1+0.5*S^2) (a = z_(1-a/2)/sqrt(n), b = z_power/sqrt(n)) for n directly
    (no quadratic needed this direction -- S is now known, not n):

        sqrt(n) = (z_(1-a/2) + z_power * sqrt(1 + 0.5*S^2)) / S
        n        = [ (z_(1-a/2) + z_power * sqrt(1 + 0.5*S^2)) / S ]^2
    """
    if target_sharpe_ann <= 0:
        raise ValueError(f"target_sharpe_ann must be > 0; got {target_sharpe_ann}")
    s_target = target_sharpe_ann / math.sqrt(trades_per_year)
    za = _z(1 - alpha / 2.0)
    zp = _z(power)
    n_needed = ((za + zp * math.sqrt(1 + 0.5 * s_target * s_target)) / s_target) ** 2
    years_needed = n_needed / trades_per_year
    return n_needed, years_needed


def power_at_sharpe(n: float, trades_per_year: float, target_sharpe_ann: float, alpha: float) -> float:
    """
    The FORWARD version of the same Lo (2002) calculation: if the TRUE annualized Sharpe were
    `target_sharpe_ann`, how often would a two-sided alpha-level test on n trades (arriving at
    `trades_per_year`) call it significant? In per-trade units S = target / sqrt(trades_per_year),
    the test rejects when |SR_hat| > z_(1-a/2)/sqrt(n) (critical value set under H0), while SR_hat
    is Normal(S, (1+0.5*S^2)/n) under the alternative, so

        power = P(SR_hat > crit) + P(SR_hat < -crit)      (the second tail is negligible)

    min_detectable_sharpe_annualized() solves the one-tailed equation (it ignores the wrong-sign tail),
    so power_at_sharpe(n, tpy, min_detectable_sharpe_annualized(n, tpy, a, p), a) returns p plus that tail:
    +~1e-6 at p=0.8, and up to ~1e-4 at p=0.5 with n=24 (where the boundary equals the critical value).
    """
    if n < 1 or trades_per_year <= 0:
        raise ValueError(f"need n >= 1 and trades_per_year > 0; got {n}, {trades_per_year}")
    s = target_sharpe_ann / math.sqrt(trades_per_year)
    crit = _z(1 - alpha / 2.0) / math.sqrt(n)
    se_alt = math.sqrt((1.0 + 0.5 * s * s) / n)
    return float(norm.sf((crit - s) / se_alt) + norm.cdf((-crit - s) / se_alt))


def min_detectable_corr(n: int, alpha: float, power: float) -> float:
    """
    Minimum detectable Pearson correlation |r| at sample size n: Fisher's z = atanh(r)
    transform has Var(z) ~= 1/(n-3) (Fisher 1921); Cohen (1988) ch. 3's sample-size formula
    n = (z_(1-a/2) + z_power)^2 / atanh(r)^2 + 3 solved for r given n instead:

        r_min = tanh( (z_(1-a/2) + z_power) / sqrt(n - 3) )
    """
    if n <= 3:
        raise ValueError(f"n must be > 3 for the Fisher-z correlation test; got {n}")
    k = _z(1 - alpha / 2.0) + _z(power)
    return math.tanh(k / math.sqrt(n - 3))


# ======================================================================================
# Reading trade counts/timing only (no P&L), the D21 scenario, and the C1 monthly sample size
# ======================================================================================
def read_planned_trades(path) -> tuple[pd.DataFrame, dict]:
    """
    Planned trades for one sleeve: ONLY the four timing/flag columns are read (usecols), so an
    outcome column can never leak in. Re-checks the dev rules and DROPS (and counts) any trade that
    breaks them, instead of trusting the upstream file blindly:
      - D20: the whole trade window must end on/before DEV_END (exit_session <= 2024-12-31);
      - primary COVID rule: covid_flag == 0.
    Returns (trades sorted by entry, audit dict with the counts).
    """
    # signal_month is a calendar LABEL (which month's data the signal used), needed to apply D21's month flags;
    # it is not an outcome. Any test that whitelists the columns read here must therefore list it.
    df = pd.read_csv(path, usecols=["signal_month", "entry_session", "exit_session", "covid_flag"],
                     parse_dates=["entry_session", "exit_session"])
    in_dev = df["exit_session"] <= DEV_END_TS
    not_covid = df["covid_flag"] == 0
    audit = {
        "n_in_file": len(df),
        "dropped_straddles_holdout": int((~in_dev).sum()),
        "dropped_covid_flag": int((in_dev & ~not_covid).sum()),
    }
    trades = df[in_dev & not_covid].sort_values("entry_session").reset_index(drop=True)
    return trades, audit


def month_flags() -> pd.DataFrame:
    """One row per month of data/model_data.csv with its two COVID flags (month, covid_flag,
    covid_base_flag) -- calendar flags only, nothing about performance."""
    return pd.read_csv(DATA / "model_data.csv", usecols=["month", "covid_flag", "covid_base_flag"])


def skipped_month_set(flags: pd.DataFrame, scenario: str) -> set:
    """Signal months a scenario SKIPS, as the sleeves' own regime mask has them (src/lib/sleeves.RegimeMask): the
    primary skips the months touched by the policy-based RESTRICTED state (D48), the D21 variant covid_flag == 1 or
    covid_base_flag == 1."""
    if scenario not in SCENARIO_REGIME:
        raise ValueError(f"unknown scenario {scenario!r}")
    from src.lib.sleeves import RegimeMask            # imported here: only this calendar rule is used, no engine output
    from src.step0x_regime import restricted_columns  # the policy dates behind data/regime/regime_daily.csv
    state = restricted_columns(pd.date_range(SAMPLE_START, DEV_END)).set_index("date")
    return set(RegimeMask(flags, {"regime": SCENARIO_REGIME[scenario], "regime_daily": state}).skip)


def apply_scenario(trades: pd.DataFrame, flags: pd.DataFrame, scenario: str) -> pd.DataFrame:
    """
    The planned trades that survive `scenario`. PRIMARY keeps them all (the lists already leave out
    the primary mask's months). The D21 variant drops every trade whose SIGNAL month has covid_base_flag
    == 1 -- the same "skip signal months" rule the sleeves use for covid_flag (HANDOFF rule 4 + D21).
    A signal month missing from model_data raises, rather than being silently treated as unflagged.
    """
    if scenario == PRIMARY:
        return trades
    if scenario != D21:
        raise ValueError(f"unknown scenario {scenario!r}")
    base_flag = trades["signal_month"].map(dict(zip(flags["month"], flags["covid_base_flag"])))
    if base_flag.isna().any():
        missing = sorted(set(trades.loc[base_flag.isna(), "signal_month"]))
        raise ValueError(f"signal months with no covid_base_flag in model_data.csv: {missing}")
    return trades[base_flag == 0].reset_index(drop=True)


def trade_timing(trades: pd.DataFrame, skipped_months=None) -> dict:
    """
    Counts and calendar facts for one scenario's trade list (timing only):
      - n_trades, span_years (first to last ENTRY date, in years of 365.25 days) and, for reference,
        span_to_last_exit_years (first entry to last EXIT: the span of the engine's daily series),
      - trades_per_year = n / span_years -- the CALENDAR clock, as src.lib.metrics.summarize()
        annualizes trade_sharpe_ann (skipped months stay on the clock as time with no trades),
      - mean/median holding days (exit - entry),
      - n_overlapping_trades: trades that start before the previous trade has ended (the IID /
        sqrt(trades) annualization assumes none),
      - if `skipped_months` is given: how many of those months fall between the first and last
        signal month, eligible_years = span_years - skipped/12 and trades_per_year_ex_skipped =
        n / eligible_years -- the same pace with the skipped months taken OFF the clock.
    """
    n = len(trades)
    if n < 2:
        raise ValueError(f"only {n} planned trade(s); need >= 2 to span a trade rate")
    first, last = trades["entry_session"].min(), trades["entry_session"].max()
    span_years = (last - first).days / 365.25
    if span_years <= 0:
        raise ValueError("all trades share the same entry date; can't infer a trade rate")
    ordered = trades.sort_values("entry_session")
    hold_days = (trades["exit_session"] - trades["entry_session"]).dt.days
    out = {
        "n_trades": n,
        "span_years": span_years,
        "span_to_last_exit_years": (trades["exit_session"].max() - first).days / 365.25,
        "trades_per_year": n / span_years,
        "mean_holding_days": float(hold_days.mean()),
        "median_holding_days": float(hold_days.median()),
        "entry_min": first.date().isoformat(),
        "entry_max": last.date().isoformat(),
        "n_overlapping_trades": int((ordered["entry_session"].values[1:] < ordered["exit_session"].values[:-1]).sum()),
        "signal_months": frozenset(trades["signal_month"]),
        "skipped_months": [],
        "skipped_months_in_span": float("nan"),
        "eligible_years": float("nan"),
        "trades_per_year_ex_skipped": float("nan"),
    }
    if skipped_months is not None:
        lo, hi = trades["signal_month"].min(), trades["signal_month"].max()  # "YYYY-MM" sorts as text
        out["skipped_months"] = sorted(m for m in skipped_months if lo <= m <= hi)
        skipped = len(out["skipped_months"])
        eligible = span_years - skipped / 12.0
        out["skipped_months_in_span"] = skipped
        out["eligible_years"] = eligible
        out["trades_per_year_ex_skipped"] = n / eligible if eligible > 0 else float("nan")
    return out


def sleeve_trade_timing(path) -> dict:
    """Timing facts for one planned-trade file under the PRIMARY scenario (no month flags needed)."""
    trades, _ = read_planned_trades(path)
    return trade_timing(trades)


def collect_timing() -> dict:
    """{(sleeve, scenario): timing dict} for every sleeve and both scenarios; each planned-trade
    file and model_data.csv is read exactly once."""
    flags = month_flags()
    out = {}
    for sleeve, path in SLEEVE_TRADE_FILES.items():
        trades, audit = read_planned_trades(path)
        for scenario in SCENARIOS:
            kept = apply_scenario(trades, flags, scenario)
            t = trade_timing(kept, skipped_month_set(flags, scenario))
            t["audit"] = audit
            out[(sleeve, scenario)] = t
    return out


def c1_monthly_sample_sizes() -> dict:
    """N for the C1-style monthly nowcast correlation: dev sample, D20 holdout boundary
    already applied upstream (dev_sample & ~straddles_holdout columns), primary excludes
    covid_flag months; the D21 variant also excludes covid_base_flag months (joined in from
    data/model_data.csv by month, since features_monthly.csv doesn't carry that flag)."""
    feat = pd.read_csv(DATA / "ml" / "features_monthly.csv",
                        usecols=["data_month", "dev_sample", "straddles_holdout", "covid_flag"])
    dev = feat[(feat["dev_sample"]) & (~feat["straddles_holdout"]) & (feat["covid_flag"] == 0)]
    n_primary = len(dev)

    md = pd.read_csv(DATA / "model_data.csv", usecols=["month", "covid_base_flag"])
    merged = dev.merge(md, left_on="data_month", right_on="month", how="left")
    n_skip_covid_base = int((merged["covid_base_flag"] == 0).sum())
    return {"n_primary": n_primary, "n_skip_covid_base": n_skip_covid_base}


# ======================================================================================
# Assemble the results table
# ======================================================================================
def build_power_table(timing: dict | None = None, n_sizes: dict | None = None) -> pd.DataFrame:
    """One long table (see COLUMNS). `check` says what a row is: sleeve_power (min detectable
    d / Sharpe at one power level), trades_needed_for_target_sharpe, power_at_true_sharpe, or
    c1_monthly_correlation_power. Pass `timing` / `n_sizes` to reuse an earlier read."""
    if timing is None:
        timing = collect_timing()
    if n_sizes is None:
        n_sizes = c1_monthly_sample_sizes()
    rows = []

    for (sleeve, scenario), t in timing.items():
        n, tpy, tpy_ex = t["n_trades"], t["trades_per_year"], t["trades_per_year_ex_skipped"]
        common = {
            "sleeve": scenario_label(sleeve, scenario),
            "scenario": scenario,
            "n_trades": n,
            # 6 decimals: keeps years_needed == trades_needed / trades_per_year exact to ~1e-6 even for the
            # slow D21 C20 variant (3.2004/yr), where 3-decimal rounding alone would be a 1e-4 relative error
            "span_years": round(t["span_years"], 6),
            "skipped_months_in_span": t["skipped_months_in_span"],
            "eligible_years": round(t["eligible_years"], 6),
            "trades_per_year": round(tpy, 6),
            "trades_per_year_ex_skipped": round(tpy_ex, 6),
            "mean_holding_days": round(t["mean_holding_days"], 2),
            "n_overlapping_trades": t["n_overlapping_trades"],
            "alpha": ALPHA,
        }
        for power in POWER_LEVELS:
            d_exact = min_detectable_d_exact_t(n, ALPHA, power)
            rows.append({
                "check": "sleeve_power", **common, "power": power,
                "min_detectable_d_normal": min_detectable_d_normal(n, ALPHA, power),
                "min_detectable_d_exact_t": d_exact,
                "min_detectable_sharpe_per_trade": _min_detectable_sharpe_per_trade(n, tpy, ALPHA, power),
                "min_detectable_sharpe_ann_lo2002": min_detectable_sharpe_annualized(n, tpy, ALPHA, power),
                # exact-t version: per-trade Sharpe IS the t-test's d, so annualize d directly
                "min_detectable_sharpe_ann_exact_t": d_exact * math.sqrt(tpy),
                "min_detectable_sharpe_ann_lo2002_ex_skipped": min_detectable_sharpe_annualized(n, tpy_ex, ALPHA, power),
            })
        for target_sr in TARGET_SHARPES:
            n_needed, years_needed = trades_and_years_needed(target_sr, tpy, ALPHA, POWER_LEVELS[0])
            rows.append({
                "check": "trades_needed_for_target_sharpe", **common, "power": POWER_LEVELS[0],
                "target_sharpe_ann": target_sr, "trades_needed": n_needed, "years_needed": years_needed,
            })
        for target_sr in TARGET_SHARPES:
            rows.append({
                "check": "power_at_true_sharpe", **common,
                "target_sharpe_ann": target_sr, "power_achieved": power_at_sharpe(n, tpy, target_sr, ALPHA),
            })

    for scenario, n in ((PRIMARY, n_sizes["n_primary"]), (D21, n_sizes["n_skip_covid_base"])):
        for power in POWER_LEVELS:
            rows.append({
                "check": "c1_monthly_correlation_power",
                "sleeve": f"C1_{scenario}",
                "scenario": scenario,
                "n_trades": n,
                "alpha": ALPHA,
                "power": power,
                "min_detectable_corr": min_detectable_corr(n, ALPHA, power),
            })

    unknown = set().union(*(r.keys() for r in rows)) - set(COLUMNS)
    if unknown:  # pd.DataFrame(columns=...) would silently drop these, so fail loudly instead
        raise ValueError(f"row keys missing from COLUMNS: {sorted(unknown)}")
    df = pd.DataFrame(rows, columns=COLUMNS)
    for col in ("skipped_months_in_span", "n_overlapping_trades"):  # whole numbers (blank on the C1 rows)
        df[col] = df[col].astype("Int64")
    return df


# ======================================================================================
# Plain-English write-up
# ======================================================================================
def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def _range_txt(values, fmt) -> str:
    """'a to b' for a list of numbers, or just 'a' when they all format the same."""
    lo, hi = fmt(min(values)), fmt(max(values))
    return lo if lo == hi else f"{lo} to {hi}"


def write_markdown(table: pd.DataFrame, timing: dict, n_sizes: dict, path) -> None:
    """Plain-English results/conf_c5_power.md. Every number comes from `table` / `timing`, so the
    text cannot drift from the CSV (tests/test_conf_c5.py checks this)."""
    sleeves = list(SLEEVE_TRADE_FILES)
    lab = scenario_label
    main_p, half_p = POWER_LEVELS  # 0.80 headline power, 0.50 coin-flip power

    def row(check, label, power=None, target=None):
        m = table[(table["check"] == check) & (table["sleeve"] == label)]
        if power is not None:
            m = m[m["power"] == power]
        if target is not None:
            m = m[m["target_sharpe_ann"] == target]
        assert len(m) == 1, (check, label, power, target, len(m))
        return m.iloc[0]

    def sp(label, power=main_p):  # a sleeve_power row
        return row("sleeve_power", label, power=power)

    def pa(label, target):  # power the trades in hand have against a true Sharpe of `target`
        return row("power_at_true_sharpe", label, target=target)["power_achieved"]

    # numbers reused in the text
    prim_n = [timing[(s, PRIMARY)]["n_trades"] for s in sleeves]
    var_n = [timing[(s, D21)]["n_trades"] for s in sleeves]
    spans = [timing[(s, PRIMARY)]["span_years"] for s in sleeves]
    sr80 = [sp(s)["min_detectable_sharpe_ann_lo2002"] for s in sleeves]
    d80 = [sp(s)["min_detectable_d_exact_t"] for s in sleeves]
    p05 = [pa(s, 0.5) for s in sleeves]
    skipped_prim = sorted({int(timing[(s, PRIMARY)]["skipped_months_in_span"]) for s in sleeves})
    skipped_extra = sorted({int(timing[(s, D21)]["skipped_months_in_span"]) - int(timing[(s, PRIMARY)]["skipped_months_in_span"])
                            for s in sleeves})
    n_covid_txt = " to ".join(map(str, skipped_prim)) if len(skipped_prim) > 1 else str(skipped_prim[0])
    n_extra_txt = " to ".join(map(str, skipped_extra)) if len(skipped_extra) > 1 else str(skipped_extra[0])
    prim_months = sorted(set().union(*(timing[(s, PRIMARY)]["skipped_months"] for s in sleeves)))
    extra_months = sorted(set().union(*(timing[(s, D21)]["skipped_months"] for s in sleeves)) - set(prim_months))
    prim_rng, extra_rng = (f"{ms[0]}..{ms[-1]}" if ms else "none" for ms in (prim_months, extra_months))
    all_ex = [sp(lab(s, sc))["min_detectable_sharpe_ann_lo2002_ex_skipped"] for s in sleeves for sc in SCENARIOS]

    L = []
    L.append("# C5 -- Power analysis (confidence pack, pre-registered before any backtest P&L)\n")
    L.append(
        "This check never looks at a single trade's return. It only uses how MANY trades each "
        "primary sleeve has in the development sample (dev = the whole trade window ends on or before "
        f"{DEV_END}, decision D20; COVID signal months skipped) and how FAST they trade (from the planned "
        "trade dates), to ask: given only that much data, how small a true edge could a standard "
        "statistical test even have a realistic chance of telling apart from pure noise? The "
        "numbers below are not a verdict on the strategy -- they are the ruler the backtest's own "
        "results (reported separately) have to be read against. Every sleeve is shown twice: as the "
        "primary spec, and as the D21 `skip_covid_base` variant, which also skips "
        f"the {n_extra_txt} signal months {extra_rng} whose year-over-year base is COVID-depressed.\n"
    )

    # ---------------------------------------------------------------- bottom line
    L.append("## Bottom line: what this sample size CANNOT detect\n")
    L.append(
        f"With {_range_txt(prim_n, str)} trades per sleeve ({_range_txt(var_n, str)} in the D21 variant) spread over "
        f"about {_range_txt(spans, lambda v: format(v, '.1f'))} calendar years, a two-sided 5% test catches a true "
        f"edge 80% of the time only if the true annualized Sharpe ratio is about {min(sr80):.1f} or more (on the "
        f"calendar clock the engine uses; {_range_txt(all_ex, lambda v: format(v, '.1f'))} if the skipped COVID months "
        f"are taken off the clock, see \"Which clock?\" below), or the mean trade return is about "
        f"{_range_txt(d80, lambda v: format(v, '.2f'))} standard deviations of a single trade's return (that one "
        f"does not depend on the clock; it varies by sleeve). A true Sharpe of 0.5 would be flagged as significant only about "
        f"{_range_txt(p05, _pct)} of the time. So a backtest that comes back \"not significant\" does NOT show that "
        "there is no edge, and with power this low a result that happens to clear the significance line tends to "
        "overstate the true edge (Gelman & Carlin 2014).\n"
    )
    for s in sleeves:
        r80, r50, v80 = sp(s), sp(s, half_p), sp(lab(s, D21))
        L.append(
            f"- **Sleeve {s}** ({int(r80['n_trades'])} dev trades, "
            f"~{r80['trades_per_year']:.1f} trades/year, ~{r80['mean_holding_days']:.0f} day avg hold): "
            f"an 80%-power test can only reliably catch a true annualized Sharpe ratio of "
            f"**{r80['min_detectable_sharpe_ann_lo2002']:.2f} or larger** (or a mean trade return of "
            f"**{r80['min_detectable_d_exact_t']:.2f} standard deviations or larger**, exact one-sample "
            f"t-test). Even at a coin-flip 50% power it would need a true Sharpe of "
            f"**{r50['min_detectable_sharpe_ann_lo2002']:.2f} or larger**. If the true Sharpe were 0.5 the "
            f"test would flag it only {_pct(pa(s, 0.5))} of the time; if it were 1.0, {_pct(pa(s, 1.0))} of the time."
        )
        L.append(
            f"  - D21 variant `skip_covid_base` ({int(v80['n_trades'])} trades, ~{v80['trades_per_year']:.1f} "
            f"trades/year on the same calendar span): 80% power needs a true Sharpe of "
            f"**{v80['min_detectable_sharpe_ann_lo2002']:.2f}** on the same calendar clock "
            f"(**{v80['min_detectable_sharpe_ann_lo2002_ex_skipped']:.2f}** with the skipped months taken off the "
            f"clock, see below) or a mean trade return of **{v80['min_detectable_d_exact_t']:.2f} standard "
            f"deviations**; a true Sharpe of 0.5 / 1.0 is flagged {_pct(pa(lab(s, D21), 0.5))} / "
            f"{_pct(pa(lab(s, D21), 1.0))} of the time."
        )
    L.append("")

    L.append(
        "For the C1 monthly nowcast correlation (jets signals -> next NGCB gaming numbers, N="
        f"{n_sizes['n_primary']} dev non-COVID months; N={n_sizes['n_skip_covid_base']} under the D21 "
        "skip_covid_base variant):"
    )
    for scen in SCENARIOS:
        r = row("c1_monthly_correlation_power", f"C1_{scen}", power=main_p)
        L.append(
            f"- **{scen}** (N={int(r['n_trades'])}): an 80%-power test can only reliably catch a true monthly "
            f"correlation of **|r| >= {r['min_detectable_corr']:.2f}**. A weaker true correlation would often "
            "fail to reach significance in a sample this size, so a non-significant C1 result must not be "
            "read as \"no relationship\"."
        )
    look = ", ".join(f"N={m}: {min_detectable_corr(m, ALPHA, main_p):.2f}" for m in (40, 50, 60))
    L.append(
        "\nThese N count the dev months that have jets features. C1 is a walk-forward (expanding window) "
        "nowcast that first needs at least 24 earlier months to train on (`MIN_TRAIN_MONTHS` in "
        "`src/conf_c1_nowcast.py`), so its out-of-sample comparison uses fewer months than N and its "
        f"detectable correlation is larger (80% power, same formula: {look}). C1's own report gives the exact "
        "N for each specification.\n"
    )

    # ---------------------------------------------------------------- annualization clock
    L.append("## Which clock? The headline Sharpe boundary depends on how \"per year\" is counted\n")
    L.append(
        "A per-trade Sharpe ratio is annualized by multiplying it by the square root of the number of trades "
        "per year (valid for independent trades; Lo 2002). The only choice is what counts as a year:\n"
    )
    L.append(
        "1. **Calendar clock (the headline everywhere above; this is how `src/lib/metrics.summarize` "
        "computes `trade_sharpe_ann`).** Trades per year = trades / calendar years from the first to the last "
        f"trade. The skipped signal months ({n_covid_txt} COVID months, {prim_rng}, plus {n_extra_txt} more, {extra_rng}, "
        "in the D21 variant) "
        "stay on the clock as time in which the strategy simply earns nothing. The engine's daily series "
        "(`src/lib/engine.py`) likewise covers every session from the first entry to the last exit with zeros "
        "when flat, so the daily-return Sharpe it reports is also measured over calendar time and this is the "
        "column that corresponds to it."
    )
    L.append(
        "2. **Skipped months taken off the clock.** Trades per year = trades / (calendar years minus the skipped "
        "months that fall inside the trading window). The same trades then arrive faster, each is worth more "
        "annualized Sharpe, and the detection boundary is higher.\n"
    )
    L.append(
        "| Sleeve | Version | Trades | Trades/yr (calendar clock) | Trades/yr (skipped months off) | "
        "Min detectable d (80%, exact t) | Min detectable Sharpe (calendar clock) | "
        "Min detectable Sharpe (skipped months off) |"
    )
    L.append("|---|---|---|---|---|---|---|---|")
    for s in sleeves:
        for scen in SCENARIOS:
            r = sp(lab(s, scen))
            L.append(
                f"| {s} | {'primary' if scen == PRIMARY else 'D21 skip_covid_base'} | {int(r['n_trades'])} | "
                f"{r['trades_per_year']:.2f} | {r['trades_per_year_ex_skipped']:.2f} | "
                f"{r['min_detectable_d_exact_t']:.2f} | {r['min_detectable_sharpe_ann_lo2002']:.2f} | "
                f"{r['min_detectable_sharpe_ann_lo2002_ex_skipped']:.2f} |"
            )
    L.append("")
    a_p, a_v = sp("A"), sp(lab("A", D21))
    k_rule = _z(1 - ALPHA / 2.0) + _z(main_p)
    cal_p, cal_v = f"{a_p['min_detectable_sharpe_ann_lo2002']:.2f}", f"{a_v['min_detectable_sharpe_ann_lo2002']:.2f}"
    cal_move = f"{cal_p} in both versions for Sleeve A" if cal_p == cal_v else f"{cal_p} to {cal_v} for Sleeve A"
    L.append(
        "How to read it. The per-trade effect size `d` does not depend on the clock. On the calendar clock the "
        "80%-power Sharpe boundary is roughly "
        f"{k_rule:.1f} divided by the square root of the calendar years of data "
        f"({k_rule:.1f} / sqrt({a_p['span_years']:.1f}) = {k_rule / math.sqrt(a_p['span_years']):.2f} for Sleeve A), "
        "which is why it sits near 1.0 for every sleeve. The D21 variant removes trades from the middle of the "
        "window but not from its ends, so the calendar span is unchanged and that boundary barely moves "
        f"({cal_move}). What the variant costs is trades: a per-trade edge must now be at least "
        f"{a_v['min_detectable_d_exact_t']:.2f} standard deviations rather than {a_p['min_detectable_d_exact_t']:.2f} "
        "to be seen, and with the skipped months taken off the clock the boundary rises from "
        f"{a_p['min_detectable_sharpe_ann_lo2002_ex_skipped']:.2f} to {a_v['min_detectable_sharpe_ann_lo2002_ex_skipped']:.2f}. "
        "Quote the \"about 1.0\" headline only together with the clock it assumes; on the other clock the "
        f"boundary is {_range_txt(all_ex, lambda v: format(v, '.1f'))}.\n"
    )

    # ---------------------------------------------------------------- trades/years needed
    L.append("## How many trades/years would it take to detect a given Sharpe ratio?\n")
    L.append(
        "Using the same test, holding each sleeve's own trade pace fixed (calendar clock), here is how many "
        "trades, and how many calendar years at that pace, a true annualized Sharpe of 0.5 / 1.0 / 1.5 needs to be "
        "detectable 80% of the time at alpha=0.05:\n"
    )
    L.append("| Sleeve | Target annualized Sharpe | Trades needed | Years needed at this sleeve's pace |")
    L.append("|---|---|---|---|")
    needed = table[table["check"] == "trades_needed_for_target_sharpe"]
    for _, r in needed.iterrows():
        L.append(
            f"| {r['sleeve']} | {r['target_sharpe_ann']:.1f} | {r['trades_needed']:.0f} | {r['years_needed']:.1f} |"
        )
    L.append("")
    L.append("Set against the trades actually in hand (needed vs in hand; the D21 variant in brackets):\n")
    for tg in TARGET_SHARPES:
        parts = {}
        for s in sleeves:
            for sc in SCENARIOS:
                r = row("trades_needed_for_target_sharpe", lab(s, sc), target=tg)
                parts[(s, sc)] = (r["trades_needed"], int(r["n_trades"]), pa(lab(s, sc), tg))
        powers = [v[2] for v in parts.values()]
        if all(need <= have for need, have, _ in parts.values()):
            verdict = "already detectable at the current sample size"
        elif max(powers) >= NEAR_MISS_POWER:
            verdict = "just short of the 80% target with the trades in hand"
        else:
            verdict = "not detectable with the trades in hand"
        detail = "; ".join(
            f"{s} {parts[(s, PRIMARY)][0]:.0f} vs {parts[(s, PRIMARY)][1]} "
            f"({parts[(s, D21)][0]:.0f} vs {parts[(s, D21)][1]})" for s in sleeves
        )
        L.append(f"- **Sharpe {tg:.1f}: {verdict}** (power with the trades in hand: {_range_txt(powers, _pct)}). {detail}.")
    L.append("")

    # ---------------------------------------------------------------- power of the sample in hand
    L.append("## What the trades already in hand can and cannot see\n")
    L.append(
        "The same calculation run forwards: if the true annualized Sharpe were exactly this value, how often would a "
        "two-sided 5% test on the trades in hand call it significant? (Calendar clock; 80% is the usual target.)\n"
    )
    L.append("| Sleeve | Trades | True Sharpe 0.5 | True Sharpe 1.0 | True Sharpe 1.5 |")
    L.append("|---|---|---|---|---|")
    for s in sleeves:
        for sc in SCENARIOS:
            pw = [pa(lab(s, sc), tg) for tg in TARGET_SHARPES]
            L.append(f"| {lab(s, sc)} | {timing[(s, sc)]['n_trades']} | {_pct(pw[0])} | {_pct(pw[1])} | {_pct(pw[2])} |")
    L.append("")

    # ---------------------------------------------------------------- caveats
    L.append("## Assumptions and caveats\n")
    c20 = timing[("C20", PRIMARY)]
    ov_ab = max(timing[(s, PRIMARY)]["n_overlapping_trades"] for s in ("A", "B_live"))
    shared = len(timing[("A", PRIMARY)]["signal_months"] & timing[("B_live", PRIMARY)]["signal_months"])
    c20_in_a = len(c20["signal_months"] & timing[("A", PRIMARY)]["signal_months"])
    z_vs_t = ", ".join(
        f"{s} {sp(s)['min_detectable_sharpe_ann_exact_t']:.2f} (z-based {sp(s)['min_detectable_sharpe_ann_lo2002']:.2f})"
        for s in sleeves
    )
    L.append(
        "- **Independent trades.** The t-test and Lo (2002) calculations treat trades as independent draws with "
        f"a common mean and spread. Sleeves A and B_live never overlap in time ({ov_ab} overlapping trades); "
        f"for C20, {c20['n_overlapping_trades']} of its {c20['n_trades']} planned holds start before the previous "
        "hold has ended, so its true uncertainty is somewhat larger than shown."
    )
    c20_in_a_txt = f"all {c20['n_trades']}" if c20_in_a == c20["n_trades"] else f"{c20_in_a} of {c20['n_trades']}"
    L.append(
        f"- **The three sleeves are one experiment, not three.** A and B_live trade the same {shared} signal months, "
        f"and {c20_in_a_txt} of C20's signal months are among them, so pooling the sleeves does not "
        "multiply the evidence."
    )
    L.append(
        "- **Normal returns.** Lo (2002) assumes IID normal returns. Skewed or fat-tailed trade returns change the "
        "standard error of a Sharpe ratio (Mertens 2002; Bailey & Lopez de Prado 2014); that correction is not applied "
        "because the trade returns are deliberately not read here."
    )
    L.append(
        "- **z versus t.** The Sharpe boundary uses normal (z) critical values and Lo's (2002) standard error, which "
        f"is an asymptotic result; with only {min(var_n)} to {max(prim_n)} trades the exact small-sample t-test is "
        "slightly more demanding and is the more cautious reading. Treating the per-trade Sharpe as the t-test "
        f"effect size, the exact-t annualized 80%-power boundaries are {z_vs_t}. Both versions are in the CSV."
    )
    shift = []
    for t in timing.values():  # headline boundary if the span ran to the last EXIT (as the engine's daily series does)
        b_entry = min_detectable_sharpe_annualized(t["n_trades"], t["trades_per_year"], ALPHA, main_p)
        b_exit = min_detectable_sharpe_annualized(t["n_trades"], t["n_trades"] / t["span_to_last_exit_years"], ALPHA, main_p)
        shift.append(abs(b_exit / b_entry - 1))
    L.append(
        f"- **Trade pace.** Trades per year uses the first-to-last planned entry date (Sleeve A: {a_p['span_years']:.2f} "
        "years). The engine's daily series runs from the first entry to the last exit, about one holding period "
        f"longer; using that span instead would move every calendar-clock boundary above by less than "
        f"{math.ceil(max(shift) * 1000) / 10:.1f}% (bound rounded up)."
    )
    L.append("")

    L.append("## Full numbers\n")
    L.append(f"See `results/tables/conf_c5_power.csv` for every row (both power=0.80 and power=0.50, "
             f"both the normal-approximation and exact-t effect sizes, both annualization clocks, and both the primary "
             f"and the D21 variant). alpha={ALPHA} two-sided throughout.\n")

    L.append("## Methods and citations\n")
    L.append(
        "- One-sample two-sided t-test minimum detectable effect size `d` = mean / SD of the "
        "per-trade return: Cohen, J. (1988), *Statistical Power Analysis for the Behavioral "
        "Sciences*, 2nd ed., Lawrence Erlbaum, ch. 2 (normal approximation, and the exact "
        "noncentral-t version via `statsmodels.stats.power.TTestPower`, which implements the same "
        "framework; Seabold, S. & Perktold, J. (2010), \"statsmodels: Econometric and statistical "
        "modeling with python,\" *Proceedings of the 9th Python in Science Conference*)."
    )
    L.append(
        "- Annualized Sharpe ratio minimum detectable: Lo, A.W. (2002), \"The Statistics of Sharpe "
        "Ratios,\" *Financial Analysts Journal* 58(4), 36-52 -- asymptotic standard error of the "
        "Sharpe-ratio estimator under IID returns, SE(SR_hat) = sqrt((1 + 0.5*SR^2) / n), and the "
        "result that the square-root-of-periods annualization is valid for IID returns only; see "
        "`src/conf_c5_power.py`'s `_min_detectable_sharpe_per_trade` docstring for the exact "
        "null-vs-alternative-variance derivation used here. The skewness/kurtosis-general variance is "
        "in Mertens, E. (2002), \"Comments on Variance of the IID Estimator in Lo (2002),\" working paper, "
        "and is used by Bailey, D.H. & Lopez de Prado, M. (2014), \"The Deflated Sharpe Ratio: Correcting for "
        "Selection Bias, Backtest Overfitting, and Non-Normality,\" *Journal of Portfolio Management* 40(5), "
        "94-107 (see `src/lib/overfit.probabilistic_sharpe_ratio`); for normal returns it reduces to Lo's formula."
    )
    L.append(
        "- Minimum detectable Pearson correlation: Fisher, R.A. (1921), \"On the 'Probable Error' "
        "of a Coefficient of Correlation Deduced from a Small Sample,\" *Metron* 1, 3-32 (the "
        "z = atanh(r) variance-stabilizing transform), with the Cohen (1988) ch. 3 sample-size "
        "approximation solved for r given N."
    )
    L.append(
        "- Why a barely significant result in a low-power study tends to overstate the effect: Gelman, A. & "
        "Carlin, J. (2014), \"Beyond Power Calculations: Assessing Type S (Sign) and Type M (Magnitude) "
        "Errors,\" *Perspectives on Psychological Science* 9(6), 641-651."
    )

    # ---------------------------------------------------------------- what was read
    dropped = ", ".join(
        f"{s} {timing[(s, PRIMARY)]['audit']['dropped_straddles_holdout']}/{timing[(s, PRIMARY)]['audit']['dropped_covid_flag']}"
        for s in sleeves
    )
    L.append("\n## What was read\n")
    L.append(
        "Only counts, dates and calendar flags: from `results/tables/trades_planned_{A,B_live,C20}.csv` the columns "
        "`signal_month`, `entry_session`, `exit_session` and `covid_flag` (no weights, signals or returns); from "
        "`data/model_data.csv` the `month`, `covid_flag` and `covid_base_flag` columns; from "
        "`data/ml/features_monthly.csv` the `dev_sample`, `straddles_holdout` and `covid_flag` columns. "
        "No backtest P&L, engine output or `results/runs.csv` row was read to produce any number above, per the C5 "
        "pre-registration rule (notes/ANALYSIS_PLAN.md \"CONFIDENCE PACK\"). Rules applied: D20 (a trade is dev only if "
        f"its exit is on or before {DEV_END}), COVID signal months skipped (the sleeves' policy-based regime mask, D48), "
        "and the D21 variant (`covid_flag` or `covid_base_flag`): the primary list without those months. Step 2's own "
        "`<sleeve>_skip_covid_base` runs can have one more trade (signal month 2020-02, whose entry only the primary mask "
        "blocks). Planned trades dropped by the D20 / COVID re-check (holdout-straddling / COVID-flagged), "
        f"per sleeve: {dropped}.\n"
    )

    path.write_text("\n".join(L), encoding="utf-8")


# ======================================================================================
def main(log: bool = True):
    """Write the CSV and the markdown, and (unless log=False / --no-log) append the run-log rows.
    --no-log is for re-rendering after a wording-only change, so the append-only run log is not padded
    with duplicate rows of numbers that did not change."""
    print("C5 power analysis -- reading trade COUNTS/TIMING only (no P&L) ...")
    timing = collect_timing()
    n_sizes = c1_monthly_sample_sizes()

    table = build_power_table(timing, n_sizes)
    TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_CSV, index=False)
    print(f"Wrote {OUT_CSV} ({len(table)} rows)")

    write_markdown(table, timing, n_sizes, OUT_MD)
    print(f"Wrote {OUT_MD}")

    # One run-log row per sleeve and scenario (+ the C1 correlation check, both scenarios). Only a trade COUNT is logged
    # as a metric -- never a return or Sharpe -- and every row is primary=False (confidence checks cannot change the spec).
    n_logged = 0
    for (sleeve, scenario), t in (timing.items() if log else []):
        r80 = table[(table["check"] == "sleeve_power") & (table["sleeve"] == scenario_label(sleeve, scenario))
                    & (table["power"] == 0.80)].iloc[0]
        log_run(
            step="confidence",
            sleeve=sleeve,
            variant="c5_power" if scenario == PRIMARY else "c5_power_skip_covid_base",
            params={"alpha": ALPHA, "power_levels": POWER_LEVELS, "scenario": scenario,
                    "trades_per_year": t["trades_per_year"], "trades_per_year_ex_skipped": t["trades_per_year_ex_skipped"],
                    "mean_holding_days": t["mean_holding_days"]},
            sample="dev",
            metrics={"n_trades": t["n_trades"]},
            notes=(f"C5 power analysis ({scenario}; no P&L read): min detectable d(exact t, power=0.80)="
                   f"{r80['min_detectable_d_exact_t']:.4f}; min detectable annualized Sharpe "
                   f"(Lo 2002, power=0.80, calendar clock)={r80['min_detectable_sharpe_ann_lo2002']:.4f}. "
                   f"See results/conf_c5_power.md."),
            primary=False,
        )
        n_logged += 1

    for scenario, n in (((PRIMARY, n_sizes["n_primary"]), (D21, n_sizes["n_skip_covid_base"])) if log else ()):
        r80_corr = table[(table["check"] == "c1_monthly_correlation_power") &
                          (table["sleeve"] == f"C1_{scenario}") & (table["power"] == 0.80)].iloc[0]
        log_run(
            step="confidence",
            sleeve="C1",
            variant="c5_power_corr" if scenario == PRIMARY else "c5_power_corr_skip_covid_base",
            params={"alpha": ALPHA, "power_levels": POWER_LEVELS, "scenario": scenario},
            sample="dev",
            metrics={"n_trades": n},
            notes=(f"C5 power analysis for the C1 monthly nowcast ({scenario}; no P&L/forecast read): min detectable "
                   f"|r| (power=0.80)={r80_corr['min_detectable_corr']:.4f}; N={n} "
                   f"(N_primary={n_sizes['n_primary']}, N_skip_covid_base={n_sizes['n_skip_covid_base']}). "
                   f"See results/conf_c5_power.md."),
            primary=False,
        )
        n_logged += 1

    if log:
        print(f"\nDone. Logged {n_logged} rows to results/runs.csv (step=confidence).")
    else:
        print("\nDone. --no-log: results/runs.csv not touched.")
    print("Plain-English summary: results/conf_c5_power.md")


if __name__ == "__main__":
    import sys

    main(log="--no-log" not in sys.argv)
