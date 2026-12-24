"""
tests/test_lookahead_sweep_conf_bot.py -- look-ahead audit, lens "sweep_conf_bot"
(results/lookahead_audit/sweep_conf_bot.md).

Scope: src/step5_correlation_sweep.py, src/lib/sweep.py, src/conf_c1_nowcast.py,
src/conf_c5_power.py, src/bot/*.

Two kinds of test:
  * plain tests confirm a timing rule that IS implemented correctly (they must stay green);
  * @pytest.mark.xfail(strict=True, reason="LA-sweep_conf_bot-<n>: ...") tests DEMONSTRATE a
    finding. They fail today (so xfail keeps the shared suite green). When the owning job fixes
    the finding the test starts passing, strict=True turns that XPASS into a failure, and the
    fixer must remove the xfail marker -- that is the hand-off.

Everything here is cheap: no sweep run, no Monte Carlo, no minute-bar PriceStore.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import DEV_END
from src.lib.sweep import sweep

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
DEV_END_TS = pd.Timestamp(DEV_END)


# =============================================================================================
# Correlation sweep (src/step5_correlation_sweep.py + src/lib/sweep.py)
# =============================================================================================
def _gate_setup(n=60):
    """A tiny synthetic sweep input: one signal, one tradeable target. x_t is public on the 20th of
    t+1; the target month t is decided on the 25th of t+1 (so lag 0 is usable, ties are explicit)."""
    idx = pd.period_range("2015-01", periods=n, freq="M")
    rng = np.random.default_rng(7)
    X = pd.DataFrame({"x": rng.normal(size=n)}, index=idx)
    Y = pd.DataFrame({"trade": rng.normal(size=n)}, index=idx)
    pub = pd.Series([(m + 1).to_timestamp() + pd.Timedelta(days=19) for m in idx], index=idx)
    dec = pd.Series([(m + 1).to_timestamp() + pd.Timedelta(days=24) for m in idx], index=idx)
    meta = dict(category={"x": "vegas_jets"}, target_type={"trade": "tradeable"},
                public_date=pd.DataFrame({"x": pub}), decision_time=pd.DataFrame({"trade": dec}),
                n_boot=50, n_perm=0, use_gpu=False, n_jobs=1, min_n=12)
    return X, Y, meta, pub, dec


def _one(out, k):
    r = out[(out.signal == "x") & (out.target == "trade") & (out.lag == k)]
    assert len(r) == 1
    return r.iloc[0]


def test_sweep_gate_drops_a_value_published_after_the_decision():
    """A value published one day AFTER its target's decision time never enters a tradeable cell."""
    X, Y, meta, pub, dec = _gate_setup()
    pub2 = pub.copy()
    late = X.index[30]
    pub2[late] = dec[late] + pd.Timedelta(days=1)
    out = sweep(X, Y, [0], dict(meta, public_date=pd.DataFrame({"x": pub2})))
    assert _one(out, 0).n == 59


def test_sweep_gate_excludes_same_day_release_under_D3():
    """LA-sweep_conf_bot-1: an unknown-time release is public at 17:00 ET, after the 16:00 close the tradeable targets enter at."""
    X, Y, meta, pub, dec = _gate_setup()
    pub2 = pub.copy()
    tie = X.index[30]
    pub2[tie] = dec[tie]           # released on the entry day itself, time of day unknown -> 17:00 ET (D3)
    out = sweep(X, Y, [0], dict(meta, public_date=pd.DataFrame({"x": pub2})))
    assert _one(out, 0).n == 59    # D3-consistent: the tie must be excluded


def test_sweep_descriptive_surprise_targets_are_past_only():
    """surprise_<c>(t) = c(t) - mean(c(t-12..t-1)): changing any LATER month leaves month t unchanged."""
    from src import step5_correlation_sweep as s5
    md = s5.load_model_data()
    md = md.loc[md.index <= s5.DEV_END_MONTH]
    y0, _ = s5.build_descriptive_targets(md)
    md2 = md.copy()
    cut = pd.Period("2019-06", "M")
    for c in s5.GAMING_YOY_COLS + ["hold_luck"]:
        md2.loc[md2.index > cut, c] = 1e6
    y1, _ = s5.build_descriptive_targets(md2)
    upto = y0.index <= cut
    pd.testing.assert_frame_equal(y0.loc[upto], y1.loc[upto])


def test_sweep_next_month_target_starts_after_month_t_return_ends():
    """hedged_next_month(t) enters at the LAST session close of month t, so a month-t return signal
    (lag 0) never overlaps the target's own return window."""
    from src import step5_correlation_sweep as s5
    from src.lib import calendar as cal
    md = s5.load_model_data()
    md = md.loc[(md.index >= pd.Period("2016-01", "M")) & (md.index <= s5.DEV_END_MONTH)]
    _, dec, _ = s5.build_tradeable_targets(md, s5.load_prices())
    d = dec["hedged_next_month"].dropna()
    for m, entry in d.items():
        assert entry == cal.prev_trading_day(m.end_time, include_self=True)
        assert entry.to_period("M") == m


def test_sweep_tfmsc_signals_use_the_live_public_date():
    """Confirms the code matches the documented B_live assumption (the finding LA-2 is that the
    sweep's OUTPUT does not say so)."""
    from src import step5_correlation_sweep as s5
    md = s5.load_model_data()
    _, pub, _, _ = s5.build_vegas_jets(md)
    for c in s5.VEGAS_JETS_TFMSC:
        assert pub[c].equals(md["tfmsc_live_public"].rename(c))
    for c in s5.VEGAS_JETS_OPSNET:
        assert pub[c].equals(md["opsnet_public"].rename(c))


@pytest.mark.xfail(strict=True, reason="LA-sweep_conf_bot-2: results/checkpoint_sweep.md never says the TFMSC "
                                       "vegas_jets signals are gated on tfmsc_live_public (live-ADS-B assumption); "
                                       "both vegas_jets tradeable survivors depend on it")
def test_sweep_checkpoint_labels_the_live_adsb_assumption():
    text = (RESULTS / "checkpoint_sweep.md").read_text(encoding="utf-8")
    assert re.search(r"tfmsc_live_public|live[- ]ADS-B|live ADS-B", text, flags=re.I)


# FIXED: LA-sweep_conf_bot-3 (the learned-weight columns carry a LOOK-AHEAD mark in the basis audit trail)
def test_sweep_casino_index_carries_its_lookahead_flag():
    from src import step5_correlation_sweep as s5
    if not s5.CASINO_JET_INDEX_PATH.exists():
        pytest.skip("casino_jet_index_monthly.csv not present")
    md = s5.load_model_data()
    x, _pub, _cat, basis = s5.build_casino_jet_index(md)
    learned = [c for c in x.columns if "apriori" not in c]
    assert learned, "expected learned-weight columns"
    for c in learned:
        assert "lookahead" in basis[c].lower() or "look-ahead" in basis[c].lower(), (c, basis[c])


@pytest.mark.xfail(strict=True, reason="LA-sweep_conf_bot-4: mkt_*_level factors are yfinance split+DIVIDEND "
                                       "adjusted closes (back-adjusted with later dividends), not the price "
                                       "observable at month end")
def test_market_level_factors_are_as_traded_prices():
    fm = pd.read_csv(DATA / "factors_monthly.csv", usecols=["month", "mkt_RRR_level"])
    fm["month"] = fm["month"].astype(str).str[:7]
    lvl = float(fm.loc[fm["month"] == "2018-01", "mkt_RRR_level"].iloc[0])
    o = pd.read_csv(DATA / "ohlcv_daily.csv", usecols=["date", "ticker", "close"])
    traded = float(o.loc[(o["ticker"] == "RRR") & (o["date"] == "2018-01-31"), "close"].iloc[0])
    assert lvl == pytest.approx(traded, rel=0.01)   # today: 26.37 adjusted vs 34.73 traded


# =============================================================================================
# C1 nowcast (src/conf_c1_nowcast.py)
# =============================================================================================
@pytest.fixture(scope="module")
def c1_panel():
    from src.conf_c1_nowcast import load_panel
    return load_panel()


def test_c1_training_rows_are_released_before_each_forecast(c1_panel):
    from src import conf_c1_nowcast as c1
    p = c1_panel
    for target, _spec, signals in c1.SPEC_DEFS:
        for tv in ("live", "cons"):
            cols = [c1.signal_col(s, tv) for s in signals]
            y = p[target].to_numpy(float)
            X = p[cols].to_numpy(float)
            plan = c1.build_plan(p, y, X, None)
            assert plan
            for i, train in plan:
                assert (train < i).all()
                assert (p["ngcb_public"].iloc[train] < p["decision_ts"].iloc[i]).all()
                assert p["decision_ts"].iloc[i] < p["ngcb_public"].iloc[i]
                assert bool(p["dev_sample"].iloc[i])


def test_c1_signal_public_dates_vs_decision_time(c1_panel):
    """excess_natl (OPSNET) is public before the decision; month t's OFFICIAL TFMSC is not (so the
    'live' variant really is an assumption) while month t-1's is (so 'cons' is genuinely feasible)."""
    p = c1_panel
    ev = p[p["dev_sample"].astype(bool) & (p["covid_flag"] == 0)]
    assert (ev["opsnet_public"] < ev["decision_ts"]).all()
    assert (ev["tfmsc_live_public"] <= ev["decision_ts"]).all()
    assert (ev["tfmsc_conservative_public"] >= ev["decision_ts"]).all()
    prev_cons = p["tfmsc_conservative_public"].shift(1).reindex(ev.index).dropna()
    assert (prev_cons < ev.loc[prev_cons.index, "decision_ts"]).all()


def test_c1_report_labels_the_live_adsb_assumption():
    text = (RESULTS / "conf_c1_nowcast.md").read_text(encoding="utf-8")
    assert "live-ADS-B assumption" in text or "live ADS-B" in text
    assert "conservative" in text.lower()


@pytest.mark.xfail(strict=True, reason="LA-sweep_conf_bot-5: results/conf_c1_nowcast.md does not disclose that the "
                                       "FAA/NGCB inputs are current (revised) vintages, nor that the COVID "
                                       "exclusion window is a hindsight choice (D4)")
def test_c1_report_discloses_vintage_and_covid_window_hindsight():
    text = (RESULTS / "conf_c1_nowcast.md").read_text(encoding="utf-8").lower()
    assert ("vintage" in text or "revision" in text) and "hindsight" in text


# =============================================================================================
# C5 power (src/conf_c5_power.py)
# =============================================================================================
def test_c5_drops_trades_whose_exit_is_after_dev_end(tmp_path):
    from src.conf_c5_power import read_planned_trades
    f = tmp_path / "planned.csv"
    pd.DataFrame({
        "signal_month": ["2024-10", "2024-11"],
        "entry_session": ["2024-11-25", "2024-12-23"],
        "exit_session": ["2024-12-10", "2025-01-13"],
        "covid_flag": [0, 0],
        "z": [1.0, 2.0],                       # an extra column C5 must never read
    }).to_csv(f, index=False)
    trades, audit = read_planned_trades(f)
    assert len(trades) == 1 and audit["dropped_straddles_holdout"] == 1
    assert "z" not in trades.columns
    assert (trades["exit_session"] <= DEV_END_TS).all()


# =============================================================================================
# Bot (src/bot/*) -- files being edited by the final wave at audit time; tests are provisional
# =============================================================================================
def test_bot_factor_reads_follow_D3_17h_rule():
    from src.bot.strategy import _factor_decision_ts
    assert _factor_decision_ts(pd.Timestamp("2024-03-21 16:59", tz="America/New_York")) == pd.Timestamp("2024-03-20")
    assert _factor_decision_ts(pd.Timestamp("2024-03-21 17:00", tz="America/New_York")) == pd.Timestamp("2024-03-21")


def test_bot_paper_fill_after_17h_signal_waits_for_next_close():
    from src.lib.ledger import first_close_at_or_after
    fc = first_close_at_or_after(pd.Timestamp("2024-03-21 17:00", tz="America/New_York"))
    assert fc == pd.Timestamp("2024-03-22 16:00", tz="America/New_York")


def test_bot_replay_refuses_a_window_past_dev_end(monkeypatch):
    monkeypatch.delenv("RUN_HOLDOUT", raising=False)
    from src.bot.run_bot import run_replay, paper_is_locked
    with pytest.raises(PermissionError):
        run_replay("2024-12-02", "2025-01-10", model_data=None, prices=None, costs=None)
    assert paper_is_locked(pd.Timestamp("2025-01-02 17:00", tz="America/New_York"))
    assert not paper_is_locked(pd.Timestamp("2024-12-31 17:00", tz="America/New_York"))


def test_bot_trade_list_is_entirely_inside_the_dev_sample():
    """The single-source-of-truth trade list the replay/paper bot trades is fully <= DEV_END (D20),
    so no replay can need a 2025+ price."""
    from src.lib.sleeves import load_model_data
    from src.bot.strategy import build_trades
    trades = build_trades(load_model_data())
    assert trades
    for tr in trades:
        assert pd.Timestamp(tr.info_ts).tz_convert("America/New_York").tz_localize(None) <= DEV_END_TS + pd.Timedelta(days=1)
        assert pd.Timestamp(tr.meta["entry_session"]) <= DEV_END_TS
        assert pd.Timestamp(tr.meta["exit_session"]) <= DEV_END_TS


# FIXED: LA-sweep_conf_bot-6 (strategy._apply_model accepted any trained model with no check that it was fitted only on data
# before the trade's info_ts, so a full-dev-sample Step-7 model attached to the 2024 replay would have been in-sample). The
# test used to pass without the factor file: pytest.raises(Exception) took the FileNotFoundError for a refusal.
def test_bot_model_hook_refuses_a_model_trained_after_the_trade(monkeypatch):
    import src.lib.factors as F
    from src.bot.strategy import _apply_model
    from src.lib.engine import Trade

    monkeypatch.setattr(F, "_load", lambda: pd.DataFrame({
        "month": pd.to_datetime(["2019-04-01"]), "x": [1.0], "x__public": pd.to_datetime(["2019-05-10"])}))

    class Model:
        def __init__(self, trained_through):
            self.trained_through = pd.Timestamp(trained_through)

        def predict_weight(self, factors):
            assert factors["x"] == 1.0
            return 1.0

    tr = Trade(sleeve="A", signal_month="2019-05",
               info_ts=pd.Timestamp("2019-06-20 17:00", tz="America/New_York"),
               exit_rule=("hold_days", 5), weight=0.5, meta={})
    for too_late in ("2024-12-31", "2019-06-20"):
        with pytest.raises(ValueError, match="trained_through"):
            _apply_model([tr], tr.info_ts, Model(too_late))
    trades, weights = _apply_model([tr], tr.info_ts, Model("2019-06-19"))       # trained on earlier targets only: fine
    assert [t.weight for t in trades] == [1.0] and weights == {("A", "2019-05"): 1.0}
