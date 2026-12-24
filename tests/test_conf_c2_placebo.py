"""
tests/test_conf_c2_placebo.py -- tests for src/conf_c2_placebo.py (CONFIDENCE PACK item C2: placebo
airports, placebo assets, circular-shift timing shuffle).

All SYNTHETIC: no real results file, signal or price is read. The synthetic world and the random
PathCache builder come from tests/test_conf_c3_permutation.py. What is checked:

  1. Circular shifts: which shifts are allowed (min 6, T - 11 distinct), that a shift is a roll,
     the p-value formulas (+1 correction, Monte Carlo vs exact enumeration, p_decision = max), ties.
  2. The placebo AIRPORT signal is built from its own column only: Las Vegas / gaming columns are
     refused, the builder never even reads another column, and with the placebo column set equal to
     excess_natl it reproduces Sleeve A's real weights exactly (so the placebo is like-for-like).
  3. The placebo ASSET runs: the legs are disjoint from the real casino universe, the trades handed to
     the engine are the REAL Sleeve-A trades (same months and weights), every leg fills at the daily
     open, missing price data means "not run" rather than a crash, HLT/MAR are fetched once, cached
     and never past 2024-12-31.
  4. The decision rule for a placebo, the markdown wording, and main() end to end on a synthetic
     backend (outputs to tmp_path, run-log calls recorded not performed).

Run:  python -m pytest tests/test_conf_c2_placebo.py -q
"""
from __future__ import annotations

import dataclasses
import math
import sys

import numpy as np
import pandas as pd
import pytest

from src import conf_c2_placebo as c2
from src import conf_c3_permutation as c3
from src.lib import calendar as cal
from tests.test_conf_c3_permutation import SYMS, make_backend, make_daily, random_cache, synthetic_cache_with_signal


@pytest.fixture(autouse=True, scope="module")
def _few_blas_threads():
    """The matrices here are tiny; a 12-thread BLAS pool only spins and burns the shared machine's CPU."""
    with c3.limit_threads():
        yield


@pytest.fixture(autouse=True, scope="module")
def _policy_regime_without_private_files():
    """The placebo goes through Sleeve A's own builder, which reads the regime table and the MGM-bid windows from
    disk. Use the policy dates of src/step0x_regime.py and no bid window, so no private file is needed."""
    from src.lib import sleeves
    from src.step0x_regime import restricted_columns
    regime = restricted_columns(pd.date_range("2015-01-01", "2025-06-30")).set_index("date")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sleeves, "load_regime_daily", lambda path=None: regime)
        mp.setattr(sleeves, "_load_mgm_bid_windows", lambda path=None: [])
        yield


def with_release_dates(md: pd.DataFrame) -> pd.DataFrame:
    """OPSNET about the 20th and NGCB about the 27th of the month after the signal month, as in data/model_data.csv."""
    def release(m, day):
        p = pd.Period(m, "M") + 1
        return cal.next_trading_day(pd.Timestamp(year=p.year, month=p.month, day=day), include_self=True)

    return md.assign(opsnet_public=[release(m, 20) for m in md["month"]], ngcb_public=[release(m, 27) for m in md["month"]])


# =================================================================================================
# 1. Circular shifts
# =================================================================================================
def test_allowed_shifts_min_six_and_t_minus_eleven_distinct():
    ks = c2.allowed_shifts(66, 6)
    assert ks[0] == 6 and ks[-1] == 60 and len(ks) == 55 == 66 - 2 * 6 + 1
    assert list(c2.allowed_shifts(13, 6)) == [6, 7]
    assert list(c2.allowed_shifts(20, 3)) == list(range(3, 18))
    with pytest.raises(ValueError):
        c2.allowed_shifts(12, 6)


def test_shift_weights_is_a_circular_roll():
    w = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    got = c2.shift_weights(w, [0, 2, 4])
    assert got[0].tolist() == [1, 2, 3, 4, 5]
    assert got[1].tolist() == [3, 4, 5, 1, 2]                   # month i gets the weight of month i + 2, wrapping
    assert got[2].tolist() == [5, 1, 2, 3, 4]
    rng = np.random.default_rng(0)
    w = rng.normal(size=17)
    for k in (1, 6, 16, 17, 40):
        assert np.array_equal(c2.shift_weights(w, [k])[0], np.roll(w, -k))
    assert got.shape == (3, 5)


def test_shift_test_formulas_and_reproducibility():
    cache, _ = random_cache(T=30, N=120, seed=4)
    res = c2.shift_test(cache, n_draws=400, min_shift=6, seed=5)
    ks = c2.allowed_shifts(30, 6)
    assert res["n_distinct"] == len(ks) == 19 and res["n_draws"] == 400 and res["min_shift"] == 6
    assert set(np.unique(res["shifts"])) <= set(ks) and len(res["shifts"]) == 400
    obs = cache.sharpe(cache.obs_weights)[0]
    assert res["observed"] == pytest.approx(obs)
    # the shifted Sharpes are exactly the Sharpe of the rolled weights
    assert res["null"][:5] == pytest.approx([cache.sharpe(np.roll(cache.obs_weights, -k))[0] for k in res["shifts"][:5]])
    # +1 formulas, by hand
    enum_null = np.array([cache.sharpe(np.roll(cache.obs_weights, -k))[0] for k in ks])
    assert res["p_shift"] == pytest.approx((1 + np.sum(res["null"] >= obs - 1e-10)) / 401)
    assert res["p_shift_enum"] == pytest.approx((1 + np.sum(enum_null >= obs - 1e-10)) / (len(ks) + 1))
    assert res["p_decision"] == max(res["p_shift"], res["p_shift_enum"])
    again = c2.shift_test(cache, n_draws=400, min_shift=6, seed=5)
    assert np.array_equal(res["null"], again["null"]) and np.array_equal(res["shifts"], again["shifts"])
    assert not np.array_equal(res["shifts"], c2.shift_test(cache, n_draws=400, min_shift=6, seed=6)["shifts"])


def test_shift_test_planted_signal_cannot_beat_the_floor_of_the_exact_p_value():
    cache = synthetic_cache_with_signal(strength=0.08, seed=1, T=30, N=200)
    res = c2.shift_test(cache, n_draws=1000, min_shift=6, seed=2)
    distinct = res["n_distinct"]
    assert res["p_shift"] == pytest.approx(1 / 1001)               # beats every draw ...
    assert res["p_shift_enum"] == pytest.approx(1 / (distinct + 1))  # ... but only `distinct` shifts exist
    assert res["p_decision"] == pytest.approx(1 / (distinct + 1)) and res["p_decision"] > res["p_shift"]


def test_shift_test_counts_a_shift_that_reproduces_the_weights_as_a_tie():
    # weights repeat every 12 months, so a shift by 12 hands out the identical vector: same Sharpe, a tie
    cache = synthetic_cache_with_signal(strength=0.08, seed=3, T=24, N=160)
    base = cache.obs_weights[:12].copy()
    cache.obs_weights = np.tile(base, 2)
    res = c2.shift_test(cache, n_draws=500, min_shift=6, seed=1)
    ks = c2.allowed_shifts(24, 6)
    twelve = cache.sharpe(c2.shift_weights(cache.obs_weights, [12]))[0]
    assert twelve == pytest.approx(res["observed"], abs=1e-12)
    assert res["p_shift_enum"] >= (1 + 1) / (len(ks) + 1) - 1e-12        # the shift-by-12 tie counts against the signal


def test_shift_test_nan_observation_has_no_p_value():
    cache, _ = random_cache(T=14, N=60, seed=1)
    res = c2.shift_test(cache, weights=np.zeros(14), n_draws=20, min_shift=3, seed=1)
    assert math.isnan(res["observed"]) and math.isnan(res["p_shift"]) and math.isnan(res["p_decision"])


def test_simulated_cache_has_no_signal_and_is_deterministic():
    cache = c2.simulated_cache(40, 400, 0.5, np.random.default_rng(0))
    assert cache.n_trades == 40 and cache.n_days == 400 and (cache.obs_weights != 0).all()
    assert np.abs(cache.obs_weights).max() <= 2.0
    again = c2.simulated_cache(40, 400, 0.5, np.random.default_rng(0))
    assert np.array_equal(cache.gross, again.gross) and np.array_equal(cache.obs_weights, again.obs_weights)
    x = c2._ar1(40_000, 0.6, np.random.default_rng(1))
    assert np.corrcoef(x[:-1], x[1:])[0, 1] == pytest.approx(0.6, abs=0.03) and x.std() == pytest.approx(1.0, abs=0.03)
    assert c2._ar1(5000, 0.0, np.random.default_rng(1)).std() == pytest.approx(1.0, abs=0.05)


def test_simulate_size_is_near_nominal_without_persistence_and_more_liberal_with_it():
    """The reason the report quotes a calibration: with persistent weights and returns a plain shuffle test cries
    wolf far more than 5% of the time, and the circular-shift test (exact enumeration) much less so."""
    low = c2.simulate_size(0.0, reps=160, T=40, N=300, n_draws=99, seed=3)
    high = c2.simulate_size(0.8, reps=160, T=40, N=300, n_draws=99, seed=3)
    assert low["rho"] == 0.0 and low["reps"] == 160 and low["trades"] == 40
    assert 0.0 <= low["shuffle"] <= 0.13                                  # about the nominal 5%
    assert high["shuffle"] > low["shuffle"] + 0.02                          # persistence inflates the plain shuffle test
    assert high["shift_enum"] < high["shuffle"] and high["shift_enum"] <= high["shift_mc"] + 1e-12
    again = c2.simulate_size(0.8, reps=30, T=40, N=300, n_draws=99, seed=3)
    assert again == c2.simulate_size(0.8, reps=30, T=40, N=300, n_draws=99, seed=3)      # seeded -> reproducible


def test_calibrate_flag_prints_the_table_and_runs_nothing_else(capsys, tmp_path, monkeypatch):
    class Boom:
        def __getattr__(self, name):
            raise AssertionError("calibration must not touch the backend")

    monkeypatch.setattr(c2, "simulate_size", lambda rho, **kw: {"rho": rho, "reps": 5, "trades": 66, "shuffle": 0.1,
                                                                "shift_mc": 0.08, "shift_enum": 0.05})
    assert c2.main(["--calibrate"], backend=Boom(), out_dir=tmp_path, results_dir=tmp_path) is None
    text = capsys.readouterr().out
    assert "rho=0.0" in text and "rho=0.5" in text and "rho=0.8" in text and "shuffle test 0.100" in text
    assert list(tmp_path.iterdir()) == []


# =================================================================================================
# 2. Placebo airport signal
# =================================================================================================
def test_forbidden_columns_are_refused_and_airport_columns_are_allowed():
    for col in ("excess_natl", "vegas_yoy", "vegas_private", "longrange_excess_natl", "lr_share_chg", "bizjet_yoy",
                "excess_tebpbi", "hold_luck", "bacc_handle_yoy", "slot_win_yoy", "strip_total_win_yoy",
                "foreign_arrivals_total", "luck_dollars_k", "nonbacc_table_handle_yoy", "Vegas_YOY"):
        with pytest.raises(ValueError, match="Las Vegas"):
            c2.check_placebo_column(col)
    for col in ("tebpbi_control_yoy", "natl_control_yoy", "tebpbi_private"):
        c2.check_placebo_column(col)                               # no exception
    md = pd.DataFrame({"month": ["2020-01", "2020-02"], "covid_flag": [0, 0], "excess_natl": [1.0, 2.0]})
    with pytest.raises(ValueError):
        c2.placebo_weights(md, ["2020-01"], column="excess_natl")


class SpyFrame:
    """Wraps a DataFrame and records which columns anyone asks for."""

    def __init__(self, df):
        self.df, self.asked = df, []

    def __getitem__(self, key):
        self.asked.extend(key if isinstance(key, list) else [key])
        return self.df[key]


def md_with_vegas_columns(seed: int = 0, start="2016-01", end="2024-12") -> pd.DataFrame:
    months = [str(m) for m in pd.period_range(start, end, freq="M")]
    rng = np.random.default_rng(seed)
    md = pd.DataFrame({"month": months})
    md["excess_natl"] = rng.normal(0, 5, len(months))
    md["vegas_yoy"] = rng.normal(0, 8, len(months))
    md["longrange_excess_natl"] = rng.normal(0, 9, len(months))
    md["hold_luck"] = rng.normal(0, 0.03, len(months))
    md["tebpbi_control_yoy"] = rng.normal(0, 6, len(months))
    md["covid_flag"] = [1 if "2020-03" <= m <= "2022-06" else 0 for m in months]
    return with_release_dates(md)


def test_placebo_weights_read_only_their_own_columns_and_ignore_the_real_signal():
    md = md_with_vegas_columns()
    spy = SpyFrame(md)
    months = list(md["month"])
    w = c2.placebo_weights(spy, months)
    assert set(spy.asked) == {"month", "opsnet_public", "ngcb_public", "tebpbi_control_yoy"}      # nothing else was touched
    # scrambling / deleting every Las Vegas column changes nothing
    scrambled = md.copy()
    for col in ("excess_natl", "vegas_yoy", "longrange_excess_natl", "hold_luck"):
        scrambled[col] = np.random.default_rng(99).permutation(scrambled[col].to_numpy())
    assert np.array_equal(w, c2.placebo_weights(scrambled, months))
    bare = md[["month", "opsnet_public", "ngcb_public", "tebpbi_control_yoy"]]
    assert np.array_equal(w, c2.placebo_weights(bare, months))
    # ... while changing the placebo column does change it
    other = md.copy()
    other["tebpbi_control_yoy"] = np.random.default_rng(5).normal(0, 6, len(md))
    assert not np.array_equal(w, c2.placebo_weights(other, months))


def test_placebo_weights_recipe_by_hand():
    months = [str(m) for m in pd.period_range("2018-01", periods=16, freq="M")]
    x = np.array([3.0, -1.0, 4.0, 1.0, -5.0, 9.0, 2.0, -6.0, 5.0, 3.0, -5.0, 8.0, 12.0, -30.0, 0.5, 2.0])
    md = with_release_dates(pd.DataFrame({"month": months, "tebpbi_control_yoy": x}))
    w = c2.placebo_weights(md, months)
    assert (w[:12] == 0).all()                                    # fewer than 12 prior months -> no z-score -> no trade
    hist = x[:12]
    z12 = (x[12] - hist.mean()) / hist.std(ddof=1)
    assert w[12] == pytest.approx(float(np.clip(z12, -2, 2)))
    z13 = (x[13] - x[:13].mean()) / x[:13].std(ddof=1)
    assert w[13] == pytest.approx(float(np.clip(z13, -2, 2))) and w[13] == -2.0       # clipped at the cap
    # the months Sleeve A's primary mask skips (2020-03 .. 2021-11) get weight 0 and stay out of the history; the
    # months after it (2021-12 on, still marked by the old covid_flag) trade again, as Sleeve A does
    months2 = [str(m) for m in pd.period_range("2018-12", "2022-03", freq="M")]
    x2 = np.random.default_rng(4).normal(0, 5, len(months2))
    md2 = with_release_dates(pd.DataFrame({"month": months2, "tebpbi_control_yoy": x2}))
    w2 = dict(zip(months2, c2.placebo_weights(md2, months2)))
    raw = pd.Series(x2, index=months2)
    assert all(w2[m] == 0.0 for m in months2 if "2020-03" <= m <= "2021-11")
    hist = raw[:"2020-02"]                                        # 15 months; the mask's own months are not in it
    assert w2["2021-12"] == pytest.approx(float(np.clip((raw["2021-12"] - hist.mean()) / hist.std(ddof=1), -2, 2)))
    hist = pd.concat([hist, raw["2021-12":"2022-02"]])
    assert w2["2022-03"] == pytest.approx(float(np.clip((raw["2022-03"] - hist.mean()) / hist.std(ddof=1), -2, 2)))
    assert w2["2021-12"] != 0 and w2["2022-03"] != 0
    # a month the table does not have gets weight 0
    assert c2.placebo_weights(md, ["2030-01"]).tolist() == [0.0]


def test_placebo_recipe_equals_sleeve_a_when_fed_the_same_numbers():
    """With tebpbi_control_yoy := excess_natl the placebo weights must equal build_sleeve_A's weights,
    month by month -- the placebo is the same recipe on a different series, nothing more."""
    from src.lib.sleeves import build_sleeve_A
    md = md_with_vegas_columns(seed=2)
    md["tebpbi_control_yoy"] = md["excess_natl"]
    trades = build_sleeve_A(md)                                   # the primary rules, as the pre-registration asks
    months = [t.signal_month for t in trades]
    assert len(months) > 60 and {"2021-12", "2022-06"} <= set(months)      # Sleeve A trades again from 2021-12
    assert c2.placebo_weights(md, months) == pytest.approx([t.weight for t in trades], abs=1e-12)
    every = c2.placebo_weights(md, list(md["month"]))
    assert int(np.count_nonzero(every)) == len(trades)            # and it trades in no other month


# =================================================================================================
# 3. Placebo assets
# =================================================================================================
def test_placebo_legs_are_disjoint_from_the_real_universe():
    for spec in c2.PLACEBO_ASSETS.values():
        c2.check_placebo_legs(spec)
        assert not ({*spec["long_basket"], *spec["hedge"]} & c2.REAL_UNIVERSE)
        assert spec["hedge_mode"] == "beta" and spec["hedge"] == ["SPY"]
    assert c2.PLACEBO_ASSETS["XLY_vs_SPY"]["long_basket"] == ["XLY"]
    assert c2.PLACEBO_ASSETS["HLT_MAR_vs_SPY"]["long_basket"] == ["HLT", "MAR"]
    for bad in ({"long_basket": ["MGM"], "hedge": ["SPY"]}, {"long_basket": ["XLY"], "hedge": ["RRR", "BYD"]},
                {"long_basket": ["WYNN", "HLT"], "hedge": ["SPY"]}, {"long_basket": ["LVS"], "hedge": ["SPY"]}):
        with pytest.raises(ValueError, match="real casino universe"):
            c2.check_placebo_legs(bad)
    name, control = c2.CONTROL_CASE
    assert name == "real_pair_daily_open" and control["long_basket"] == ["MGM", "WYNN"] and control["hedge"] == ["RRR", "BYD"]


def frame_for(syms):
    return make_daily(syms={s: SYMS[s] for s in syms})


def test_run_asset_case_uses_the_real_trades_daily_open_fills_and_new_legs():
    backend = make_backend(n_months=8)
    real_trades = backend.build_trades(backend.configs["S"], backend.md)
    seen = []
    real_run = backend.run_trades

    def spy(trades, legs, prices, costs, base_notional=1e6, sample="dev"):
        seen.append(([(t.signal_month, t.weight) for t in trades], list(legs.long_basket), list(legs.hedge), legs.hedge_mode))
        return real_run(trades, legs, prices, costs, base_notional=base_notional, sample=sample)

    backend.run_trades = spy
    spec = {"long_basket": ["XXX", "YYY"], "hedge": ["SPY"], "hedge_mode": "beta"}
    cache = c2.run_asset_case(backend, "placebo_x", spec, real_trades, frame_for(["XXX", "YYY", "SPY", "AAA"]))
    first = seen[0]                                                  # the joint run
    assert first[0] == [(t.signal_month, t.weight) for t in real_trades]       # the REAL trades, untouched
    assert first[1:] == (["XXX", "YYY"], ["SPY"], "beta")
    assert not ({"AAA", "BBB", "HHH", "KKK"} & {s for call in seen for s in call[1] + call[2]})    # no real-pair leg anywhere
    assert set(cache.meta["engine_trades"]["fill_source"]) == {"daily_open"}
    assert cache.meta["recon_max_abs_diff"] < 1e-12 and cache.n_trades == 8
    # the weights traded are the real Sleeve-A weights
    assert cache.obs_weights == pytest.approx(backend.md["w"].to_numpy())
    # missing price data -> None, not a crash
    assert c2.run_asset_case(backend, "placebo_x", spec, real_trades, frame_for(["XXX", "SPY"])) is None


def test_load_placebo_daily_filters_to_dev_caches_hlt_mar_and_survives_a_failed_pull(tmp_path):
    base = make_daily(syms={"XLY": 100.0, "SPY": 400.0}, start="2024-11-01", end="2025-02-28")
    base_csv = tmp_path / "ohlcv_daily.csv"
    base.to_csv(base_csv, index=False)
    extra_csv = tmp_path / "placebo" / "extra.csv"
    pulls = []

    def fake_fetch(tickers, **kw):
        pulls.append(list(tickers))
        return make_daily(syms={t: 50.0 for t in tickers}, start="2024-11-01", end="2025-02-28")

    frame, notes = c2.load_placebo_daily(["XLY", "SPY", "HLT", "MAR"], base_csv, extra_csv, fake_fetch)
    assert pulls == [["HLT", "MAR"]]
    assert set(frame["ticker"]) == {"XLY", "SPY", "HLT", "MAR"}
    assert frame["date"].max() <= pd.Timestamp("2024-12-31")                      # D20: nothing past the dev sample
    assert extra_csv.exists() and pd.read_csv(extra_csv, parse_dates=["date"])["date"].max() <= pd.Timestamp("2024-12-31")
    assert any("pulled from Yahoo! Finance via yfinance" in n for n in notes)
    # second call: served from the cache, no new pull
    frame2, notes2 = c2.load_placebo_daily(["XLY", "SPY", "HLT", "MAR"], base_csv, extra_csv, fake_fetch)
    assert pulls == [["HLT", "MAR"]] and len(frame2) == len(frame) and any("read from the cache" in n for n in notes2)

    def broken(tickers, **kw):
        raise ConnectionError("no network")

    frame3, notes3 = c2.load_placebo_daily(["XLY", "SPY", "HLT"], base_csv, tmp_path / "other.csv", broken)
    assert set(frame3["ticker"]) == {"XLY", "SPY"} and any("could not pull HLT" in n for n in notes3)
    # a pull that returns nothing for a name says so
    frame4, notes4 = c2.load_placebo_daily(["XLY", "MAR"], base_csv, tmp_path / "third.csv", lambda t, **kw: pd.DataFrame(
        columns=["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "dollar_volume"]))
    assert set(frame4["ticker"]) == {"XLY"} and any("no price data returned for MAR" in n for n in notes4)


def test_fetch_yfinance_daily_refuses_to_pull_past_the_dev_sample():
    with pytest.raises(ValueError, match="development sample"):
        c2.fetch_yfinance_daily(["HLT"], end_exclusive="2025-06-01")


def test_fetch_yfinance_daily_shapes_the_frame_like_ohlcv_daily_csv(monkeypatch):
    """With a stand-in yfinance (no network): tz-aware exchange-time index -> plain dates, the same nine columns
    as data/ohlcv_daily.csv, dollar volume = close x volume, an empty pull skipped, and the end date passed on is
    the exclusive 2025-01-01."""
    calls = []

    class FakeTicker:
        def __init__(self, sym):
            self.sym = sym

        def history(self, **kw):
            calls.append((self.sym, kw))
            if self.sym == "NONE":
                return pd.DataFrame()
            idx = pd.date_range("2024-12-27", periods=3, freq="B", tz="America/New_York")
            return pd.DataFrame({"Open": [10.0, 11.0, 12.0], "High": [11.0, 12.0, 13.0], "Low": [9.0, 10.0, 11.0],
                                 "Close": [10.5, 11.5, 12.5], "Adj Close": [10.4, 11.4, 12.4],
                                 "Volume": [100.0, 200.0, 300.0]}, index=idx)

    fake = type(sys)("yfinance")
    fake.Ticker = FakeTicker
    monkeypatch.setitem(sys.modules, "yfinance", fake)
    out = c2.fetch_yfinance_daily(["HLT", "NONE", "MAR"])
    assert list(out.columns) == ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "dollar_volume"]
    assert set(out["ticker"]) == {"HLT", "MAR"} and len(out) == 6
    assert out["date"].dt.tz is None and (out["date"] == out["date"].dt.normalize()).all()
    assert list(out[out["ticker"] == "HLT"]["date"].dt.strftime("%Y-%m-%d")) == ["2024-12-27", "2024-12-30", "2024-12-31"]
    assert list(out[out["ticker"] == "HLT"]["dollar_volume"]) == [10.5 * 100, 11.5 * 200, 12.5 * 300]
    assert all(kw["end"] == "2025-01-01" and kw["auto_adjust"] is False for _sym, kw in calls)
    assert c2.fetch_yfinance_daily(["NONE"]).empty


# =================================================================================================
# 4. Decision rule, report, end to end
# =================================================================================================
def test_placebo_verdict_decision_rule():
    assert c2.placebo_verdict(0.8, 0.01).startswith("WARNING")
    assert c2.placebo_verdict(0.8, 0.049).startswith("WARNING")
    assert c2.placebo_verdict(0.8, 0.05).startswith("positive Sharpe")
    assert c2.placebo_verdict(0.8, 0.40).startswith("positive Sharpe")
    assert c2.placebo_verdict(-0.3, 0.001) == "no edge (net Sharpe <= 0)"
    assert c2.placebo_verdict(0.0, 0.001) == "no edge (net Sharpe <= 0)"
    assert c2.placebo_verdict(float("nan"), 0.01) == "n/a" and c2.placebo_verdict(0.5, float("nan")) == "n/a"
    assert c2.real_verdict(0.01) == "real alignment beats the shifted signals"
    assert c2.real_verdict(0.20) == "not distinguishable from shifted signals"


def _table(rows):
    return pd.DataFrame(rows, columns=c2.COLUMNS)


def _ok_row(part, case, sharpe, p, verdict, **kw):
    return c2._row(part=part, case=case, sleeve="A", signal="s", legs="l", status="ok", n_trades=60, sharpe_net=sharpe,
                   mean_pnl_bp=5.0, t_pnl=1.2, null_mean=-0.3, null_sd=0.4, null_p05=-0.9, null_p50=-0.3, null_p95=0.4,
                   p_shift=p, p_shift_enum=p, p_decision=p, n_distinct_shifts=55, n_draws=1000, min_shift=6, seed=1,
                   corr_with_real_weights=0.1, verdict=verdict, note="n", **kw)


def test_markdown_flags_a_surviving_placebo_and_lists_what_did_not_run(tmp_path):
    rows = [_ok_row("timing_shuffle", "A", 0.7, 0.02, c2.real_verdict(0.02)),
            _ok_row("placebo_airport", "TEB_PBI", 0.9, 0.01, c2.placebo_verdict(0.9, 0.01)),
            _ok_row("placebo_asset", "XLY_vs_SPY", -0.2, 0.7, c2.placebo_verdict(-0.2, 0.7)),
            _ok_row("control", "real_pair_daily_open", 0.6, 0.03, "real alignment beats the shifted signals"),
            c2.not_run_row("placebo_asset", "HLT_MAR_vs_SPY", "A", "Sleeve A weights (real signal)", "HLT+MAR vs SPY (beta)",
                           "price data missing for HLT, MAR")]
    text = c2.write_markdown(_table(rows), ["HLT pulled"], tmp_path / "c2.md", seconds=12).read_text(encoding="utf-8")
    assert "WARNING: 1 of 2 placebo(s) show an edge** (TEB_PBI)" in text
    assert "HLT_MAR_vs_SPY: NOT RUN** -- price data missing for HLT, MAR" in text
    assert "Lipsitch" in text and "Yuan, A.E. & Shou, W." in text and "10.1371/journal.pbio.3002758" in text
    assert "- HLT pulled" in text and "Compute: 12 s" in text
    quiet = [_ok_row("timing_shuffle", "A", 0.7, 0.02, c2.real_verdict(0.02)),
             _ok_row("placebo_airport", "TEB_PBI", -0.1, 0.9, c2.placebo_verdict(-0.1, 0.9)),
             _ok_row("placebo_asset", "XLY_vs_SPY", 0.1, 0.4, c2.placebo_verdict(0.1, 0.4))]
    text = c2.write_markdown(_table(quiet), [], tmp_path / "c2b.md").read_text(encoding="utf-8")
    assert "None of the 2 placebo(s) shows an edge" in text and "as pre-registered" in text and "WARNING" not in text


SYNTH_PLACEBO_ASSETS = {"XXX_YYY_vs_SPY": {"long_basket": ["XXX", "YYY"], "hedge": ["SPY"], "hedge_mode": "beta"}}
SYNTH_CONTROL = ("real_pair_daily_open", {"long_basket": ["AAA", "BBB"], "hedge": ["HHH", "KKK"], "hedge_mode": "dollar"})
SYNTH_REAL_UNIVERSE = frozenset({"AAA", "BBB", "HHH", "KKK"})


def use_synthetic_universe(monkeypatch):
    """Point the module at the synthetic symbols (the real names MGM/XLY/... have no prices here)."""
    monkeypatch.setattr(c2, "PLACEBO_ASSETS", SYNTH_PLACEBO_ASSETS)
    monkeypatch.setattr(c2, "CONTROL_CASE", SYNTH_CONTROL)
    monkeypatch.setattr(c2, "REAL_UNIVERSE", SYNTH_REAL_UNIVERSE)


@pytest.fixture(scope="module")
def e2e_world():
    """A 24-month synthetic world: Sleeve A weights in md['w'], a placebo airport column, no month under the mask.
    Prices run to mid-2024 so every trade can be priced."""
    from src.lib.prices import PriceStore
    prices = PriceStore(daily=make_daily(seed=3, end="2024-06-28"), minute={})
    backend = make_backend(n_months=24, prices=prices)
    rng = np.random.default_rng(8)
    md = with_release_dates(backend.md.assign(tebpbi_control_yoy=rng.normal(0, 6, 24), excess_natl=rng.normal(0, 5, 24)))
    backend = dataclasses.replace(backend, md=md, configs={"A": {**backend.configs["S"], "name": "A"}})
    return backend, make_daily(seed=11, end="2024-06-28")


@pytest.fixture(scope="module")
def c2_result(e2e_world):
    """run_c2 once on the synthetic world (the expensive part); several tests read different aspects of it."""
    backend, frame = e2e_world
    lines = []
    with pytest.MonkeyPatch.context() as mp:
        use_synthetic_universe(mp)
        out = c2.run_c2(backend, sleeves=("A",), n_shifts=300, min_shift=3, seed=7, daily_frame=frame, say=lines.append)
    return out + (lines,)


def test_run_c2_rows_match_what_the_real_engine_books(e2e_world, c2_result):
    from src.lib.metrics import summarize
    backend, _ = e2e_world
    table, draws, notes, lines = c2_result
    assert list(table["part"]) == ["timing_shuffle", "placebo_airport", "placebo_asset", "control"]
    assert (table["status"] == "ok").all() and list(table.columns) == c2.COLUMNS
    ta, air, asset, ctrl = (table.iloc[i] for i in range(4))

    cfg = backend.configs["A"]
    legs = backend.build_legs(cfg)
    real = sorted(backend.build_trades(cfg, backend.md), key=lambda t: t.signal_month)
    joint = backend.run_trades(real, legs, backend.prices, backend.cost_model, base_notional=backend.base_notional, sample="dev")
    assert (joint.trades["skipped_reason"] == "").all() and len(joint.trades) == 24
    # timing-shuffle row: the sleeve's own net Sharpe, and the shifted-signal bookkeeping
    assert ta["sharpe_net"] == pytest.approx(summarize(joint.daily["net_ret"])["sharpe"], abs=1e-9)
    assert ta["sharpe_engine"] == pytest.approx(ta["sharpe_net"], abs=1e-9)
    assert ta["n_distinct_shifts"] == 24 - 2 * 3 + 1 and ta["n_draws"] == 300 and ta["min_shift"] == 3

    # placebo airport: the TEB/PBI weights re-weight the SAME Sleeve-A trades. Check against the real
    # engine run with those weights (months 13..24 have a z-score, the other 12 are flat).
    w_p = c2.placebo_weights(backend.md, [t.signal_month for t in real])
    assert int(air["n_trades"]) == int(np.count_nonzero(w_p)) == 12
    placebo_trades = [dataclasses.replace(t, weight=float(w)) for t, w in zip(real, w_p) if w != 0]
    eng = backend.run_trades(placebo_trades, legs, backend.prices, backend.cost_model, base_notional=backend.base_notional, sample="dev")
    net = eng.daily["net_ret"].reindex(joint.daily.index, fill_value=0.0)             # same session span as the cache
    assert air["sharpe_net"] == pytest.approx(summarize(net)["sharpe"], abs=1e-9)
    assert air["signal"] == "tebpbi_control_yoy" and -1.0 <= air["corr_with_real_weights"] <= 1.0
    # placebo asset and control: new legs, same 24 trades
    assert asset["legs"] == "XXX+YYY vs SPY (beta)" and ctrl["legs"] == "AAA+BBB vs HHH+KKK (dollar)"
    assert asset["n_trades"] == 24 and ctrl["n_trades"] == 24
    assert np.isfinite(table["sharpe_net"]).all() and (table["p_decision"] >= 1 / 301).all()
    assert (table["p_decision"] >= table[["p_shift", "p_shift_enum"]].max(axis=1) - 1e-12).all()


def test_run_c2_shift_draws_are_complete_and_in_range(c2_result):
    table, draws, notes, lines = c2_result
    assert len(draws) == 4 * 300 and set(draws["case"]) == {"timing_shuffle:A", "placebo_airport:TEB_PBI",
                                                            "placebo_asset:XXX_YYY_vs_SPY", "control:real_pair_daily_open"}
    assert draws["shift"].between(3, 21).all() and draws["sharpe"].notna().all()
    assert any("placebo airports" in line for line in lines)


def test_run_c2_reports_a_missing_placebo_instead_of_crashing(e2e_world, monkeypatch):
    backend, frame = e2e_world
    use_synthetic_universe(monkeypatch)
    short = frame[~frame["ticker"].isin(["YYY"])]                       # YYY has no prices
    table, draws, notes = c2.run_c2(backend, sleeves=("A",), n_shifts=50, min_shift=3, daily_frame=short, say=lambda *_: None)
    row = table[table["case"] == "XXX_YYY_vs_SPY"].iloc[0]
    assert row["status"] == "not run" and "price data missing for YYY" in row["note"]
    assert (table[table["case"] != "XXX_YYY_vs_SPY"]["status"] == "ok").all()


def test_main_dry_run_and_end_to_end(c2_result, tmp_path, monkeypatch, capsys):
    class Boom:
        def __getattr__(self, name):
            raise AssertionError("dry run must not touch the backend")

    assert c2.main(["--dry-run"], backend=Boom(), out_dir=tmp_path, results_dir=tmp_path) is None
    text = capsys.readouterr().out
    assert "1,000 random circular shifts of at least 6 months" in text and "tebpbi_control_yoy" in text
    assert "XLY vs SPY (beta)" in text and "HLT+MAR vs SPY (beta)" in text and list(tmp_path.iterdir()) == []

    table, draws, notes, _lines = c2_result
    seen = {}
    monkeypatch.setattr(c2, "run_c2", lambda backend, **kw: seen.update(kw) or (table, draws, ["a note"]))
    logged = []
    out = c2.main(["--n-shifts", "300", "--min-shift", "3", "--skip-assets"], backend=object(), out_dir=tmp_path,
                  results_dir=tmp_path, log_run_fn=lambda **kw: logged.append(kw) or "id")
    assert seen["n_shifts"] == 300 and seen["min_shift"] == 3 and seen["include_assets"] is False
    csv = pd.read_csv(tmp_path / "conf_c2_placebo.csv")
    assert list(csv.columns) == c2.COLUMNS and len(csv) == 4 and out is table
    assert len(pd.read_csv(tmp_path / "conf_c2_shift_null.csv")) == 4 * 300
    md = (tmp_path / "conf_c2_placebo.md").read_text(encoding="utf-8")
    assert "## Bottom line" in md and "Timing shuffle, A" in md and "Placebo airports" in md and "- a note" in md
    assert sorted(k["variant"] for k in logged) == sorted(["c2_timing_shuffle_A", "c2_placebo_airport_tebpbi",
                                                           "c2_placebo_asset_XXX_YYY_vs_SPY", "c2_control_real_pair_daily_open"])
    assert all(k["step"] == "confidence" and k["primary"] is False and k["sample"] == "dev" for k in logged)
    assert all(set(k["metrics"]) == {"n_trades"} for k in logged)             # no Sharpe in the run log


def test_run_c2_without_assets_runs_only_the_timing_shuffle_and_the_airport_placebo(e2e_world):
    backend, _ = e2e_world
    table, draws, notes = c2.run_c2(backend, sleeves=("A",), n_shifts=40, min_shift=3, include_assets=False, say=lambda *_: None)
    assert list(table["part"]) == ["timing_shuffle", "placebo_airport"] and notes == []
