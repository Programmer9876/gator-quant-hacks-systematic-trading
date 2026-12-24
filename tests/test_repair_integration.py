"""
Regression tests for repairs that touch several parts at once: old factor values, tables after a failed download, months without
data, and the labels of version 1's numbers. Everything runs on small made-up tables; nothing reads data/ or goes online.
"""
import importlib.util
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.lib import factors, sleeves

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    """A script outside the package, as a module."""
    spec = importlib.util.spec_from_file_location("script_" + Path(path).stem, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ============================================================================ values of a series that has stopped
@pytest.fixture
def factor_file(tmp_path, monkeypatch):
    """`fresh` goes on, `stopped` ends in June 2022."""
    months = pd.period_range("2022-01", "2023-12", freq="M")
    df = pd.DataFrame({"month": months.astype(str), "fresh": np.arange(24.0), "stopped": np.where(np.arange(24) < 6, np.arange(24.0), np.nan)})
    for name in ("fresh", "stopped"):
        df[name + "__public"] = (months.end_time.normalize() + pd.Timedelta(days=15)).strftime("%Y-%m-%d")
    df.loc[df["stopped"].isna(), "stopped__public"] = None
    df.to_csv(tmp_path / "factors.csv", index=False)
    monkeypatch.setattr(factors, "_FACTORS_CSV", tmp_path / "factors.csv")
    monkeypatch.setattr(factors, "_cache", None)
    yield
    factors._cache = None


def test_a_stopped_series_is_named_or_left_out(factor_file):
    with pytest.warns(UserWarning, match="stopped"):
        known = factors.as_of("2023-12-20 09:30")
    assert known.to_dict() == {"fresh": 22.0, "stopped": 5.0} and known.attrs["public"]["stopped"] == pd.Timestamp("2022-07-15")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert factors.as_of("2023-12-20 09:30", max_age_days=120).to_dict() == {"fresh": 22.0}
        assert factors.as_of("2022-10-20 09:30").to_dict() == {"fresh": 8.0, "stopped": 5.0}               # three months old: no warning
        assert factors.as_of("2022-11-12 09:30", max_age_days=120).to_dict() == {"fresh": 8.0, "stopped": 5.0}      # 120 days
        assert factors.as_of("2022-11-13 09:30", max_age_days=120).to_dict() == {"fresh": 8.0}                      # 121 days


def test_sleeve_b_says_when_the_national_figure_is_old():
    months = pd.period_range("2019-01", "2019-06", freq="M")
    md = pd.DataFrame({"month": months.astype(str), "longrange_yoy": 0.1, "natl_control_yoy": 0.02,
                       "opsnet_public": months.end_time.normalize() + pd.Timedelta(days=20),
                       "tfmsc_live_public": [sleeves._next_trading_day((m + 1).start_time, include_self=True) for m in months]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        signal, control = sleeves.b_signal_public_control(md, "tfmsc_live_public", "09:30", "base")
    assert control.tolist() == ["", "2019-01", "2019-02", "2019-03", "2019-04", "2019-05"]
    late = md.copy()
    late.loc[2:3, "opsnet_public"] = pd.Timestamp("2019-06-25")                 # March and April came out at the end of June only
    with pytest.warns(UserWarning, match=r"2 month\(s\): 2019-04 \(control of 2019-02\), 2019-05 \(control of 2019-02\)"):
        old_signal, old_control = sleeves.b_signal_public_control(late, "tfmsc_live_public", "09:30", "base")
    assert old_control.tolist() == ["", "2019-01", "2019-02", "2019-02", "2019-02", "2019-05"]
    assert old_signal.equals(signal)                                            # only a message: the rule itself is as registered


# ============================================================================ failed downloads and months without data
def test_a_month_without_counts_is_missing_not_zero(tmp_path, monkeypatch):
    import src.step0s_extra_factors as X
    monkeypatch.setattr(X, "FACTORS_DIR", tmp_path)
    days = pd.date_range("2019-01-01", "2020-03-31")
    days = days[~((days >= "2019-06-01") & (days < "2019-07-01"))]              # June 2019 is missing
    daily = pd.DataFrame({"date": days, "series": "tsa_checkpoint_travelers", "value": 100.0, "public_date": days + pd.Timedelta(days=1),
                          "release_lag_days": 1, "release_lag_is_rule": True})
    monthly = X.build_monthly(daily).set_index("month_end")
    assert pd.Timestamp("2019-06-30") not in monthly.index and len(monthly) == 14 and monthly["value"].min() == 2800.0
    assert monthly.at[pd.Timestamp("2020-01-31"), "yoy_pct"] == 0.0


def test_a_failed_download_keeps_the_older_rows_of_the_extra_factors(tmp_path, monkeypatch):
    import src.step0s_extra_factors as X
    monkeypatch.setattr(X, "FACTORS_DIR", tmp_path)
    monkeypatch.setattr(X, "apply_public_date_fixes", lambda daily: daily)
    lines = []
    monkeypatch.setattr(X, "log", lambda msg="": lines.append(msg))
    tsa = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=3), "value": [1.0, 2.0, 3.0]})
    prices = lambda names: pd.DataFrame([{"date": d, "series": s, "value": 5.0} for s in names for d in tsa["date"]])      # noqa: E731
    none = pd.DataFrame()
    X.build_daily(tsa, prices(["HLT", "JETS"]), none)
    longer = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=5), "value": 9.0})
    X.build_daily(longer, prices(["HLT"]), none)                               # JETS could not be downloaded this time
    saved = pd.read_csv(tmp_path / "extra_daily.csv")
    assert saved.groupby("series").size().to_dict() == {"HLT": 3, "JETS": 3, "tsa_checkpoint_travelers": 5}
    assert saved.loc[saved["series"] == "tsa_checkpoint_travelers", "value"].tolist() == [9.0] * 5
    assert [line for line in lines if "WARNING" in line] == ["  WARNING: JETS not refreshed, kept from the older file (last value 2024-01-03)"]


def test_a_failed_download_keeps_the_older_rows_of_the_macro_table(tmp_path, monkeypatch):
    import src.step0f_market_data as F
    monkeypatch.setattr(F, "DATA", tmp_path)
    monkeypatch.setattr(F.time, "sleep", lambda s: None)
    down, months = set(), pd.date_range("2016-01-01", periods=6, freq="MS")

    def fetch(code):
        if code in down:
            raise ConnectionError("no answer")
        return pd.Series(np.arange(6.0) + len(code), index=months)
    monkeypatch.setattr(F, "fetch_fred_series", fetch)
    days = pd.bdate_range("2016-01-04", "2016-06-30")
    prices = pd.DataFrame({"MGM": 20.0}, index=days)
    first_long, first_wide, _ = F.build_macro(prices)
    down.add("UMCSENT")
    second_long, second_wide, failed = F.build_macro(prices)
    assert failed == ["UMCSENT"] and "consumer_sentiment" in second_wide
    key = ["series_code", "date"]
    pd.testing.assert_frame_equal(first_long.sort_values(key).reset_index(drop=True), second_long.sort_values(key).reset_index(drop=True))
    pd.testing.assert_frame_equal(first_wide, second_wide[first_wide.columns])
    (tmp_path / "macro_daily.csv").unlink()                                      # nothing older to keep: the series is left out, as before
    third_long, third_wide, _ = F.build_macro(prices)
    assert "UMCSENT" not in set(third_long["series_code"]) and "consumer_sentiment" not in third_wide


# ============================================================================ labels, parity scripts
def test_version_1_is_quoted_with_the_book_it_belongs_to():
    from src import build_note
    from src.mft import walkforward as wf
    assert "up to 5x" in wf.V1_BOOK and "not charged" in wf.V1_BOOK
    n_days, year = 438, 252                                                      # sessions 2025-01 to 2026-09
    for v in wf.V1_HOLDOUT.values():                                             # standard error of a Sharpe ratio
        assert v["se"] == pytest.approx(np.sqrt((1 + (v["sharpe"] / np.sqrt(year)) ** 2 / 2) / n_days * year), abs=0.021)
    for row in ("combined", "combined_scaling_costs_charged", "combined_unscaled"):
        assert row in build_note.ROW_PATHS and row in build_note.DAILY_FILES


@pytest.mark.parametrize("script, name", [("sandbox/mft/parity/random/parity_random.py", "SHARED_EXE"), ("sandbox/mft/parity/real/parity_real.py", "EXE")])
def test_the_parity_scripts_find_a_trainer_built_on_any_system(script, name):
    build = ROOT / "cpp" / "ml_trainer" / "build"
    there = [f for f in (build / "ml_trainer.exe", build / "ml_trainer") if f.is_file()]
    if not there:
        pytest.skip("the C++ trainer is not built: bash cpp/ml_trainer/build.sh")
    assert getattr(load(script), name) == max(there, key=lambda f: f.stat().st_mtime)
