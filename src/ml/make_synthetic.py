"""
make_synthetic.py -- builds small, fully-deterministic FAKE datasets shaped exactly
like the real files described in notes/ML_SPEC.md, so the Python and C++ ml_trainer
implementations can be built and compared (src/ml/compare_py_cpp.py) before any real
feature data exists (the real data is being assembled by other workflows right now).

Plain-English guide to what is in this file
--------------------------------------------
1. A "dataset" builder (make_dataset): one row per month from 2012 to 2024, a target
   column `y` that is missing (NaN) for the most recent few months -- exactly like real
   life, where this month's outcome hasn't happened yet -- and a handful of feature
   columns. On purpose, two of the feature columns are awkward cases the trainer spec
   explicitly has to handle:
     - a CONSTANT column (every row has the same value) -> spec says: detect zero
       standard deviation, drop the feature, force its coefficient to 0.
     - a NEAR-DUPLICATE column (another column plus a tiny bit of noise) -> this makes
       the X'^T X' matrix nearly singular, a good stress test for the Cholesky solver.
   `y_mode` picks how the target relates to the features:
     - "linear":        y = signal + noise (good for ridge / elastic-net / gbm).
     - "logit_friendly": same idea, but shifted/scaled so roughly half of the rows have
       y > 0 and half y <= 0 (the logit model only looks at sign(y), see ML_SPEC.md s3).
     - "separable":      y's SIGN is a noise-free function of one feature with a big
       margin -- this is the classic case where plain logistic regression's coefficients
       want to blow up to infinity, so it tests the spec's ridge penalty + step-halving
       safety net.

2. Three small generators for the "heavy statistics" commands in ML_SPEC.md section 5:
     - make_return_series  -> one strategy's return history, for `bootstrap`.
     - make_strategy_matrix -> many strategies' returns side by side, for `pbo` (CSCV).
     - make_xy_pair         -> two correlated series (with some NaNs), for `permtest`.

3. CSV writers that keep full floating-point precision (so a value written by this file
   and read back by either the Python or the C++ trainer is bit-for-bit the same number)
   and write missing values as a plain empty cell, per ML_SPEC.md section 1 ("y may be
   empty/NaN. Features may be empty/NaN.").

Everything below uses numpy's `default_rng(seed)` random generator with a fixed seed,
so calling the same function twice always produces an identical file. This is purely a
TEST-DATA generator -- it does NOT need to follow ML_SPEC.md's strict "sequential
summation / splitmix64" rules. Those rules exist so the Python and C++ *trainers* (which
this file is not) compute the same answer from the same data; here we are only inventing
the data itself, and a normal numpy RNG is fine for that.
"""

from pathlib import Path

import numpy as np
import pandas as pd

# Column names used for every dataset this file writes, in the exact order
# ML_SPEC.md section 1 asks for: "row_id,decision_ts,target_end,y,<feature columns...>"
ID_COLUMNS = ["row_id", "decision_ts", "target_end", "y"]


def month_start_dates(start_month: str = "2012-01", end_month: str = "2024-12") -> list[str]:
    """
    One "YYYY-MM-01" string per calendar month, inclusive of both ends.
    e.g. month_start_dates("2012-01", "2012-03") -> ["2012-01-01", "2012-02-01", "2012-03-01"].
    """
    months = pd.period_range(start=start_month, end=end_month, freq="M")
    return [m.strftime("%Y-%m-01") for m in months]


def make_dataset(
    n_features: int = 8,
    seed: int = 0,
    start_month: str = "2012-01",
    end_month: str = "2024-12",
    min_horizon_days: int = 20,
    max_horizon_days: int = 35,
    tail_unrealized: int = 6,
    feature_nan_prob: float = 0.05,
    y_mode: str = "linear",
    noise_sd: float = 1.0,
    signal_strength: float = 1.5,
) -> pd.DataFrame:
    """
    Build one synthetic dataset in the exact ML_SPEC.md layout, sorted by decision_ts
    then row_id (which is automatic here since we build it in month order with
    sequential row ids).

    n_features      -- how many feature columns p (ML_SPEC.md allows p = 3..25; must be
                        >= 3 here because we always reserve two columns for the
                        constant-column and near-duplicate-column test cases below).
    seed            -- fixes every random draw. Same seed -> byte-identical DataFrame,
                        every time, on any machine.
    tail_unrealized -- the LAST this-many rows get y = NaN, like the real pipeline's
                        most recent months whose target hasn't happened yet.
    feature_nan_prob -- chance that any single (row, feature) cell is missing. Applied
                        to every feature column except the constant column, so the two
                        "feature gets dropped" cases in ML_SPEC.md section 2 stay
                        distinguishable: "dropped because constant" vs. "dropped because
                        no non-NaN training values at all" (which a model can still hit
                        by chance on the ordinary noisy columns).
    y_mode          -- "linear" | "logit_friendly" | "separable" (see module docstring).
    noise_sd        -- standard deviation of the noise added on top of the signal.
    signal_strength -- how strongly feature 0 (and, if there are enough columns,
                        feature 1 with the opposite sign) drives y.

    Returns a pandas DataFrame with columns:
        row_id, decision_ts, target_end, y, f0, f1, ..., f{n_features-1}
    """
    if n_features < 3:
        raise ValueError("need at least 3 features: one real signal, one constant, one near-duplicate")

    rng = np.random.default_rng(seed)
    dates = month_start_dates(start_month, end_month)
    n = len(dates)
    p = n_features

    # ---- decision_ts / target_end -------------------------------------------------
    # target_end = decision_ts + a random 20..35 day horizon, drawn once per row.
    decision_ts = pd.to_datetime(dates)
    horizon_days = rng.integers(min_horizon_days, max_horizon_days + 1, size=n)
    target_end = decision_ts + pd.to_timedelta(horizon_days, unit="D")

    # ---- feature matrix -------------------------------------------------------------
    # Start with plain independent noise for every column, then overwrite two of them
    # with the deliberately awkward cases the spec has to handle.
    X = rng.normal(loc=0.0, scale=1.0, size=(n, p))
    const_col = p - 2   # every row the same value -> zero standard deviation
    dup_col = p - 1     # column 0 plus a tiny bit of noise -> near-perfect collinearity
    X[:, const_col] = 7.0
    X[:, dup_col] = X[:, 0] + rng.normal(0.0, 1e-6, size=n)

    # ---- target y ---------------------------------------------------------------
    # The target is generated from the CLEAN features (before we sprinkle in NaNs
    # below) -- in the real world, the outcome does not care whether we later failed to
    # measure one of its drivers.
    true_beta = np.zeros(p)
    true_beta[0] = signal_strength
    if p > 3:
        true_beta[1] = -0.5 * signal_strength
    raw_score = X @ true_beta
    noise = rng.normal(0.0, noise_sd, size=n)

    if y_mode == "linear":
        y = raw_score + noise
    elif y_mode == "logit_friendly":
        # Centre on the median so roughly half the rows end up with y > 0 (the logit
        # model in ML_SPEC.md section 3 only ever looks at sign(y)).
        y = (raw_score - np.median(raw_score)) + 0.3 * noise
    elif y_mode == "separable":
        # No noise at all: y's sign is perfectly determined by feature 0, with a big
        # margin (+-10). Plain (unpenalized) logistic regression has no finite maximum-
        # likelihood solution for data like this -- its coefficients want to grow
        # forever. This exercises the spec's L2 penalty and step-halving safety net.
        y = np.sign(X[:, 0]) * 10.0
    else:
        raise ValueError(f"unknown y_mode {y_mode!r} (want 'linear', 'logit_friendly' or 'separable')")

    if tail_unrealized > 0:
        y[-tail_unrealized:] = np.nan

    # ---- sprinkle missing feature values (after y is computed, see above) ----------
    nan_mask = rng.random(size=(n, p)) < feature_nan_prob
    nan_mask[:, const_col] = False  # keep the constant column 100% clean and constant
    X_with_nan = np.where(nan_mask, np.nan, X)

    # ---- assemble the final DataFrame in the exact spec column order ---------------
    df = pd.DataFrame(X_with_nan, columns=[f"f{k}" for k in range(p)])
    df.insert(0, "y", y)
    df.insert(0, "target_end", target_end.strftime("%Y-%m-%d"))
    df.insert(0, "decision_ts", decision_ts.strftime("%Y-%m-%d"))
    df.insert(0, "row_id", np.arange(n, dtype=np.int64))
    return df


def make_return_series(n: int = 180, seed: int = 1, ar1: float = 0.1, mean: float = 0.0005, sd: float = 0.01) -> np.ndarray:
    """
    One strategy's periodic (e.g. daily) returns, for the `bootstrap` command.

    A touch of AR(1) autocorrelation is mixed in on purpose: pure i.i.d. noise would
    not actually test the "block" part of the moving-block bootstrap in ML_SPEC.md
    section 5 (any block length would look the same), so we give it something with
    real short-range structure to preserve.
    """
    rng = np.random.default_rng(seed)
    r = np.empty(n)
    prev = 0.0
    for i in range(n):
        shock = rng.normal(0.0, sd)
        prev = ar1 * prev + shock
        r[i] = mean + prev
    return r


def make_strategy_matrix(n_rows: int = 160, n_strategies: int = 8, seed: int = 2, skill_strategies=(0,)) -> pd.DataFrame:
    """
    A T-by-N table of strategy returns, for the `pbo` (CSCV) command. A couple of
    "skill_strategies" columns get a small positive real edge baked in; the rest are
    pure noise. A reasonable PBO run on data like this should say that picking the
    best-looking NOISE strategy in-sample is likely to be overfit.
    """
    rng = np.random.default_rng(seed)
    R = rng.normal(0.0, 0.01, size=(n_rows, n_strategies))
    for s in skill_strategies:
        R[:, s] += 0.0006
    columns = [f"strategy_{j}" for j in range(n_strategies)]
    return pd.DataFrame(R, columns=columns)


def make_xy_pair(n: int = 150, seed: int = 3, true_corr: float = 0.4, nan_frac: float = 0.05) -> pd.DataFrame:
    """
    Two series x, y with a known correlation (before NaNs are added), for the
    Pearson-correlation permutation test (`permtest`). NaNs are inserted into x and y
    independently so the "pairwise non-NaN only" rule in ML_SPEC.md section 5 actually
    gets exercised (some rows missing only x, some only y, some both).
    """
    rng = np.random.default_rng(seed)
    z1 = rng.normal(size=n)
    z2 = rng.normal(size=n)
    x = z1.copy()
    y = true_corr * z1 + np.sqrt(max(0.0, 1.0 - true_corr**2)) * z2
    x[rng.random(n) < nan_frac] = np.nan
    y[rng.random(n) < nan_frac] = np.nan
    return pd.DataFrame({"x": x, "y": y})


# ------------------------------------------------------------------ CSV writers ----
def write_csv_full_precision(df: pd.DataFrame, path: Path) -> None:
    """
    Save a DataFrame so that:
      - every float round-trips exactly (repr-level precision, via "%.17g" -- the same
        format ML_SPEC.md section 4 asks the trainers to print their OWN output with,
        so input and output files are both safe to re-read in either language), and
      - a missing value comes out as a plain empty cell (ML_SPEC.md section 1: "y may
        be empty/NaN. Features may be empty/NaN.").
    """
    df.to_csv(path, index=False, na_rep="", float_format="%.17g")


def write_dataset_csv(df: pd.DataFrame, path: Path) -> None:
    write_csv_full_precision(df, path)


def write_series_csv(r: np.ndarray, path: Path, col: str = "r") -> None:
    """
    One column, written BY HAND (not through write_csv_full_precision/pandas) because
    pandas.to_csv has a quirk that matters here: when a row has only one column and
    that value is NaN, the row would otherwise be entirely empty, so pandas writes the
    2-character string '""' instead of a blank line, to tell "an empty row" apart from
    "no row at all". Neither trainer's small CSV reader understands that quoting
    (cpp/ml_trainer's cli_utils.hpp says so explicitly: "No quoting support"), so a
    quoted empty value there is read back as the literal text `""` and fails to parse
    as a number. Writing it ourselves keeps a missing value as a genuinely blank line,
    which is what both trainers' simple single-column readers expect.
    """
    lines = [col]
    for v in r:
        v = float(v)
        lines.append("" if np.isnan(v) else "%.17g" % v)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_matrix_csv(df: pd.DataFrame, path: Path) -> None:
    write_csv_full_precision(df, path)


def write_xy_csv(df: pd.DataFrame, path: Path) -> None:
    write_csv_full_precision(df, path)


# ------------------------------------------------------------------ manual preview -
if __name__ == "__main__":
    # Running `python -m src.ml.make_synthetic` writes a few sample files so a human
    # (or another agent) can open them and eyeball the format -- not used by the
    # automated comparison harness, which calls the functions above directly.
    import argparse

    project_root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(project_root / "results" / "tmp" / "synthetic_samples"))
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    write_dataset_csv(make_dataset(n_features=8, seed=1, y_mode="linear"), out / "sample_linear.csv")
    write_dataset_csv(make_dataset(n_features=8, seed=2, y_mode="logit_friendly"), out / "sample_logit_friendly.csv")
    write_dataset_csv(make_dataset(n_features=6, seed=3, y_mode="separable"), out / "sample_separable.csv")
    write_series_csv(make_return_series(), out / "sample_returns.csv")
    write_matrix_csv(make_strategy_matrix(), out / "sample_strategy_matrix.csv")
    write_xy_csv(make_xy_pair(), out / "sample_xy.csv")
    print(f"wrote 6 sample synthetic files to {out}")
