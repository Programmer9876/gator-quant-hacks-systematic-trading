"""
tests/test_reproduce.py -- tests for src/reproduce.py (the one-command headline reproduction) and
src/lib/free_prices.py (free daily prices), on SYNTHETIC prices only: no network, no Databento, no real result.

What is pinned down here
------------------------
1. next-session-open fills are NEVER before the information time (property test over 400 random clock times,
   plus a hand-computed trade) and the fill price really is that session's open;
2. the holdout gate: without RUN_HOLDOUT=1 no out-of-sample number is computed, with it the in-sample numbers do
   not change; changing every price after 2024-12-31 cannot move an in-sample number;
3. deterministic output (same inputs -> identical bytes);
4. the turnover formula, by hand;
5. splits and dividends: undone / rebuilt correctly, cache behaviour, data-quality checks;
6. "same code as Steps 2-4": the three primary configs, the cost model and the combined book agree with
   src/step2_sleeves.py, src/step3_costs.py and src/step4_metrics.py (those checks skip if a file cannot be imported);
7. the --check comparison and the --write-expected round trip.
"""
import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import reproduce as rp
from src.config import DATA, DEV_END, TZ
from src.lib import free_prices as fp
from src.lib import sleeves as sleeves_lib
from src.lib.calendar import prev_trading_day, session_open_close, trading_days
from src.lib.costs import CostModel
from src.lib.engine import LegSpec, Trade, run_trades

TICKERS = ["MGM", "WYNN", "RRR", "BYD"]
BASKET, HEDGE = ["MGM", "WYNN"], ["RRR", "BYD"]


# ---------------------------------------------------------------------------------------------
# a synthetic world: 4 tickers, 2016-06 .. 2025-03 (so there are prices AFTER the development sample)
# ---------------------------------------------------------------------------------------------
def make_cache_frame(start="2016-06-01", end="2025-03-31", seed=7) -> pd.DataFrame:
    """A table in the free_prices cache layout (as-traded prices, no splits, no dividends)."""
    days = trading_days(start, end)
    rng = np.random.default_rng(seed)
    parts = []
    for k, ticker in enumerate(TICKERS):
        n = len(days)
        close = 20.0 * (k + 1) * np.cumprod(1.0 + rng.normal(0.0002, 0.015, n))
        open_ = np.empty(n)
        open_[0] = close[0]
        open_[1:] = close[:-1] * (1.0 + rng.normal(0.0, 0.004, n - 1))
        high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.003, n)))
        low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.003, n)))
        parts.append(pd.DataFrame({
            "date": days, "ticker": ticker, "open": open_, "high": high, "low": low, "close": close,
            "adj_close_yahoo": close, "volume": rng.integers(800_000, 1_200_000, n).astype(float),
            "dividend": 0.0, "split_ratio": 0.0}))
    return pd.concat(parts, ignore_index=True)


def make_trade(sleeve, month, info, exit_rule, weight):
    return Trade(sleeve=sleeve, signal_month=month, info_ts=pd.Timestamp(info, tz=TZ), exit_rule=exit_rule,
                 weight=weight, meta={})


def make_trades():
    """({sleeve: dev trades}, {sleeve: dev + holdout trades}). Every sleeve has ~28 dev trades, ONE trade that
    straddles 2024-12-31 and two trades that live entirely in 2025."""
    rng = np.random.default_rng(3)
    dev, everything = {}, {}
    months = pd.period_range("2017-03", "2024-09", freq="M")[::3]                    # every third month
    for name in ("A", "B_live", "C20"):
        trades = []
        for m in months:
            sign = 1.0 if rng.random() < 0.5 else -1.0
            weight = sign * float(rng.uniform(0.2, 2.0))
            if name == "A":                                          # info 17:00, exit 8 calendar days later
                info = pd.Timestamp(f"{m.year}-{m.month:02d}-20 17:00")
                rule = ("close_on", (info + pd.Timedelta(days=8)).normalize())
            elif name == "B_live":                                   # info 09:30 on the 1st (same-day open fill)
                info = pd.Timestamp(f"{m.year}-{m.month:02d}-01 09:30")
                rule = ("close_on", (info + pd.Timedelta(days=27)).normalize())
            else:                                                    # info 17:00, hold 20 sessions
                info = pd.Timestamp(f"{m.year}-{m.month:02d}-25 17:00")
                rule = ("hold_days", 20)
            trades.append(make_trade(name, str(m), info.strftime("%Y-%m-%d %H:%M"), rule, weight))
        dev[name] = list(trades)
        straddler = {"A": ("2024-12-23 17:00", ("close_on", pd.Timestamp("2025-01-06"))),
                     "B_live": ("2024-12-02 09:30", ("close_on", pd.Timestamp("2025-01-03"))),
                     "C20": ("2024-12-20 17:00", ("hold_days", 20))}[name]
        holdout = [make_trade(name, "2024-12", straddler[0], straddler[1], 1.0),
                   make_trade(name, "2025-01", "2025-01-21 17:00", ("hold_days", 10), -0.7),
                   make_trade(name, "2025-02", "2025-02-20 17:00", ("close_on", pd.Timestamp("2025-02-28")), 0.5)]
        dev[name] = dev[name] + holdout[:1]        # the engine must drop the straddler from a dev run on its own
        everything[name] = list(trades) + holdout
    return dev, everything


FAKE_CONFIGS = [{"name": n, "primary": True, "sleeve": n[0], "hedge": list(HEDGE), "hedge_mode": "dollar",
                 "notes": f"synthetic sleeve {n}"} for n in ("A", "B_live", "C20")]


@pytest.fixture(scope="module")
def world():
    dev, everything = make_trades()
    legs = {n: LegSpec(long_basket=list(BASKET), hedge=list(HEDGE), hedge_mode="dollar") for n in dev}
    costs = CostModel(fee_bps=1.0, half_spread_bps={"MGM": 1.26, "WYNN": 1.59}, default_half_spread_bps=3.0,
                      impact_k=0.7, borrow_annual=0.005)
    return {"frame": make_cache_frame(), "dev_trades": dev, "all_trades": everything, "legs": legs,
            "costs": costs, "configs": FAKE_CONFIGS}


def run_main(monkeypatch, out_dir, world, frame=None, args=(), holdout=False, variant=None):
    """python -m src.reproduce on the synthetic world. Returns (exit code, parsed headline.json)."""
    frame = world["frame"] if frame is None else frame
    world["seen_variants"] = []
    monkeypatch.setattr(rp, "primary_configs", lambda variant=None: world["seen_variants"].append(variant) or world["configs"])
    monkeypatch.setattr(rp.sleeves_lib, "load_model_data", lambda: pd.DataFrame())
    monkeypatch.setattr(rp, "build_dev_trades", lambda configs, md: (world["dev_trades"], world["legs"]))
    monkeypatch.setattr(rp, "build_unlocked_trades", lambda configs: world["all_trades"])
    monkeypatch.setattr(rp.free_prices, "fetch_prices",
                        lambda tickers, **kw: frame[frame["ticker"].isin(tickers)].copy())
    monkeypatch.setattr(rp, "missing_inputs", lambda *args, **kw: [])         # the synthetic world needs no data/ files
    monkeypatch.setattr(rp, "headline_cost_model", lambda half_spreads=None: world["costs"] if half_spreads is None
                        else dataclasses.replace(world["costs"], half_spread_bps=half_spreads))
    if holdout:
        monkeypatch.setenv("RUN_HOLDOUT", "1")
    else:
        monkeypatch.delenv("RUN_HOLDOUT", raising=False)
    out_dir = Path(out_dir)
    argv = ["--out", str(out_dir), "--cache", str(out_dir / "cache"), "--quiet", "--no-plots", *args]
    if variant:
        argv += ["--variant", variant]
    code = rp.main(argv)
    folder = out_dir / f"variant_{variant}" if variant else out_dir
    return code, json.loads((folder / "headline.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------------
# 1. next-session-open fills
# ---------------------------------------------------------------------------------------------
def test_fill_is_never_before_the_information_time(world):
    """400 random clock times on and around random sessions (weekends, holidays, early closes, pre-market, after the
    close): the fill is a daily open, at or after the information time, on the FIRST session whose open is >= the
    information time, at that session's open price."""
    store = fp.make_price_store(world["frame"], last_date=DEV_END)
    opens = world["frame"].set_index(["ticker", "date"])["open"]
    days = trading_days("2017-01-02", "2024-11-29")
    rng = np.random.default_rng(1)
    for _ in range(400):
        day = days[int(rng.integers(len(days)))]
        naive = day + pd.Timedelta(days=int(rng.integers(-2, 3))) + pd.Timedelta(minutes=int(rng.integers(0, 24 * 60)))
        ts = naive.tz_localize(TZ, ambiguous=False, nonexistent="shift_forward")
        price, fill_ts, source = store.entry_price("MGM", ts)
        assert source == "daily_open"
        assert fill_ts >= ts, f"fill {fill_ts} is before the information time {ts}"
        assert (fill_ts.hour, fill_ts.minute) == (9, 30)
        fill_day = pd.Timestamp(fill_ts.date())
        assert price == pytest.approx(opens[("MGM", fill_day)])
        # it is the FIRST session open at/after ts: the previous session's open is strictly earlier than ts
        assert session_open_close(prev_trading_day(fill_day))[0] < ts


@pytest.mark.parametrize("info, expected_session", [
    ("2019-03-20 17:00", "2019-03-21"),      # Wednesday after the close -> Thursday's open
    ("2019-03-22 17:00", "2019-03-25"),      # Friday after the close -> Monday's open
    ("2019-03-23 12:00", "2019-03-25"),      # Saturday -> Monday's open
    ("2019-03-25 09:30", "2019-03-25"),      # exactly at the open: that session's own open (fill time == info time)
    ("2019-03-25 10:00", "2019-03-26"),      # the open already passed: never the elapsed open
    ("2019-04-18 17:00", "2019-04-22"),      # Good Friday (closed) in between
    ("2019-11-29 12:00", "2019-12-02"),      # early-close day, open elapsed
])
def test_next_open_session_for_typical_information_times(world, info, expected_session):
    store = fp.make_price_store(world["frame"], last_date=DEV_END)
    ts = pd.Timestamp(info, tz=TZ)
    _price, fill_ts, source = store.entry_price("WYNN", ts)
    assert source == "daily_open"
    assert str(fill_ts.date()) == expected_session
    assert fill_ts >= ts


def test_hand_computed_trade_fills_at_next_open(world):
    """One trade, information Wednesday 2019-03-20 17:00, exit Friday 2019-03-22 close, weight 1, dollar-neutral.
    The engine must fill at Thursday's OPEN; the gross return is recomputed here from the raw table."""
    frame = world["frame"].set_index(["ticker", "date"])
    store = fp.make_price_store(world["frame"], last_date=DEV_END)
    trade = make_trade("A", "2019-02", "2019-03-20 17:00", ("close_on", pd.Timestamp("2019-03-22")), 1.0)
    result = run_trades([trade], world["legs"]["A"], store, CostModel.zero(), base_notional=1_000_000.0, sample="dev")
    row = result.trades.iloc[0]
    assert row["skipped_reason"] == ""
    assert pd.Timestamp(row["d0"]) == pd.Timestamp("2019-03-21")
    assert pd.Timestamp(row["entry_ts"]) == pd.Timestamp("2019-03-21 09:30", tz=TZ)
    assert pd.Timestamp(row["entry_ts"]) >= pd.Timestamp(row["info_ts"])
    d0, d1 = pd.Timestamp("2019-03-21"), pd.Timestamp("2019-03-22")
    total = 0.0
    for sym, notional in [("MGM", 5e5), ("WYNN", 5e5), ("RRR", -5e5), ("BYD", -5e5)]:
        first = notional * (frame.loc[(sym, d0), "close"] / frame.loc[(sym, d0), "open"] - 1.0)       # open -> close
        grown = notional * frame.loc[(sym, d0), "close"] / frame.loc[(sym, d0), "open"]
        second = grown * (frame.loc[(sym, d1), "close"] / frame.loc[(sym, d0), "close"] - 1.0)       # no dividends: adj == close
        total += first + second
    assert row["gross_ret"] == pytest.approx(total / 1_000_000.0, rel=1e-9, abs=1e-12)


def test_integrity_check_is_not_vacuous(world):
    """assert_fills_after_information must actually raise on a fill before the information time."""
    store = fp.make_price_store(world["frame"], last_date=DEV_END)
    trade = make_trade("A", "2019-02", "2019-03-20 17:00", ("close_on", pd.Timestamp("2019-03-22")), 1.0)
    net = run_trades([trade], world["legs"]["A"], store, world["costs"], sample="dev")
    gross = run_trades([trade], world["legs"]["A"], store, CostModel.zero(), sample="dev")
    ok = rp.assert_fills_after_information({"A": (net, gross)}, sample="dev")
    assert ok["trades_checked"] == 1 and ok["fills_before_information_time"] == 0
    bad = net.trades.copy()
    bad["entry_ts"] = pd.to_datetime(bad["info_ts"], utc=True) - pd.Timedelta(minutes=1)
    net_bad = type(net)(trades=bad, daily=net.daily)
    with pytest.raises(AssertionError, match="before the information time"):
        rp.assert_fills_after_information({"A": (net_bad, gross)}, sample="dev")


# ---------------------------------------------------------------------------------------------
# 2. holdout gate and "no 2025 price can reach an in-sample number"
# ---------------------------------------------------------------------------------------------
def test_out_of_sample_is_locked_without_run_holdout(monkeypatch, world, tmp_path):
    monkeypatch.delenv("RUN_HOLDOUT", raising=False)
    with pytest.raises(PermissionError):
        rp.run_out_of_sample(world["configs"], world["frame"], world["costs"], {}, print)
    with pytest.raises(PermissionError):
        rp.build_unlocked_trades(world["configs"])
    store = fp.make_price_store(world["frame"])
    with pytest.raises(PermissionError):                         # the engine's own guard behind it
        rp.run_sample(["A"], world["all_trades"], world["legs"], store, world["costs"], sample="holdout")
    code, head = run_main(monkeypatch, tmp_path / "locked", world)
    assert code == 0
    assert head["out_of_sample"]["status"].startswith("not run")
    assert set(head["out_of_sample"]) == {"status"}
    assert not list((tmp_path / "locked").glob("oos_*")), "no out-of-sample file may exist when the holdout is locked"
    assert head["data"]["prices_used_through"] == DEV_END


def test_unlocking_adds_out_of_sample_and_leaves_in_sample_unchanged(monkeypatch, world, tmp_path):
    _, locked = run_main(monkeypatch, tmp_path / "locked", world)
    _, unlocked = run_main(monkeypatch, tmp_path / "unlocked", world, holdout=True)
    assert unlocked["in_sample"] == locked["in_sample"]
    oos = unlocked["out_of_sample"]
    assert "sleeves" in oos and "status" not in oos
    for name in ("A", "B_live", "C20"):
        # holdout trades: the straddler + the two 2025 trades -- never an in-sample trade
        assert oos["sleeves"][name]["trades"]["executed"] == 3
        assert oos["sleeves"][name]["net"]["n_trades"] == 3
    assert (tmp_path / "unlocked" / "oos_daily_combined.csv").exists()
    for name in ("A", "B_live", "C20"):                          # every OOS trade really touches 2025
        t = pd.read_csv(tmp_path / "unlocked" / f"oos_trades_{name}.csv", parse_dates=["d0", "d1"])
        t = t[t["skipped_reason"].isna()]
        assert (t["d1"] > pd.Timestamp(DEV_END)).all()


def test_out_of_sample_window_is_fixed_by_holdout_end(monkeypatch, world, tmp_path):
    """A trade still open at HOLDOUT_END is skipped, whatever later prices exist (the numbers must not depend on the
    day the holdout is run)."""
    monkeypatch.setattr(rp, "HOLDOUT_END", "2025-02-25")
    _, head = run_main(monkeypatch, tmp_path / "out", world, holdout=True)
    oos = head["out_of_sample"]
    assert oos["data"]["prices_used_through"] == "2025-02-25" and len(oos["data"]["price_data_sha256"]) == 64
    for name in ("A", "B_live", "C20"):
        trades = oos["sleeves"][name]["trades"]
        assert trades["executed"] == 2 and trades["skipped"] == {"exit_beyond_data": 1}      # the 2025-02 trade enters 02-21, exits 02-28
        assert oos["sleeves"][name]["span"]["last_day"] <= "2025-02-25"
    monkeypatch.setattr(rp, "HOLDOUT_END", "2026-09-30")
    _, full = run_main(monkeypatch, tmp_path / "full", world, holdout=True)
    assert full["out_of_sample"]["sleeves"]["A"]["trades"]["executed"] == 3


def test_in_sample_ignores_every_price_after_dev_end(monkeypatch, world, tmp_path):
    """Perturb the future: rescale every price and volume after 2024-12-31 (and blank a few). Not one byte of the
    in-sample output may change -- including headline.json's price fingerprint."""
    frame = world["frame"]
    future = frame["date"] > pd.Timestamp(DEV_END)
    wild = frame.copy()
    rng = np.random.default_rng(11)
    factor = rng.uniform(0.2, 5.0, int(future.sum()))
    for col in ("open", "high", "low", "close", "adj_close_yahoo", "volume"):
        wild.loc[future, col] = wild.loc[future, col].to_numpy() * factor
    wild.loc[future & (wild["ticker"] == "RRR") & (wild["date"] > pd.Timestamp("2025-02-15")), "open"] = np.nan
    _, base = run_main(monkeypatch, tmp_path / "base", world)
    _, moved = run_main(monkeypatch, tmp_path / "moved", world, frame=wild)
    assert moved == base
    for name in ("headline.json", "headline.csv", "daily_combined.csv", "trades_A.csv", "daily_C20.csv"):
        assert (tmp_path / "base" / name).read_bytes() == (tmp_path / "moved" / name).read_bytes(), name


def test_straddling_trade_is_not_an_in_sample_trade(monkeypatch, world, tmp_path):
    _, head = run_main(monkeypatch, tmp_path / "out", world)
    for name in ("A", "B_live", "C20"):
        block = head["in_sample"]["sleeves"][name]
        assert block["trades"]["skipped"] == {"straddles_holdout": 1}
        assert block["trades"]["executed"] == len(world["dev_trades"][name]) - 1
        assert block["span"]["last_day"] <= DEV_END


def test_combined_books_have_the_same_keys_as_a_sleeve_block(monkeypatch, world, tmp_path):
    """The quant-note builder reads the same relative paths for a sleeve and for the combined books."""
    _, head = run_main(monkeypatch, tmp_path / "out", world)
    sleeve_keys = set(head["in_sample"]["sleeves"]["A"])
    for book in ("vol_targeted", "equal_average_unscaled"):
        block = head["in_sample"]["combined"][book]
        assert {"span", "net", "gross", "costs", "turnover", "invested_share_of_sessions"} <= set(block)
        assert {"span", "net", "gross", "costs", "turnover", "invested_share_of_sessions"} <= sleeve_keys
        assert block["costs"]["ann_return_drag"] == pytest.approx(block["gross"]["ann_return"] - block["net"]["ann_return"], abs=1e-7)
        assert block["costs"]["mean_cost_per_trade_bps_of_long_leg"] > 0
        assert 0.0 < block["invested_share_of_sessions"] <= 1.0


def test_regime_disclosures_count_trades_inside_the_covid_window(monkeypatch, world, tmp_path):
    _, head = run_main(monkeypatch, tmp_path / "out", world)
    covid_start, covid_end = pd.Timestamp("2020-03-01"), pd.Timestamp("2022-06-30")
    for name in ("A", "B_live", "C20"):
        t = pd.read_csv(tmp_path / "out" / f"trades_{name}.csv", parse_dates=["d0", "d1"])
        t = t[t["skipped_reason"].isna()]
        inside = t[(t["d0"] <= covid_end) & (t["d1"] >= covid_start)]
        counts = head["in_sample"]["sleeves"][name]["trades"]
        assert counts["overlapping_covid_window_n"] == len(inside) > 0
        assert counts["overlapping_covid_window_signal_months"] == sorted(inside["signal_month"]) or             set(counts["overlapping_covid_window_signal_months"]) == set(inside["signal_month"])
        assert counts["overlapping_mgm_bid_window_n"] == 0


# ---------------------------------------------------------------------------------------------
# 3. deterministic output
# ---------------------------------------------------------------------------------------------
def test_output_is_deterministic(monkeypatch, world, tmp_path, capsys):
    code1, h1 = run_main(monkeypatch, tmp_path / "one", world)
    code2, h2 = run_main(monkeypatch, tmp_path / "two", world)
    assert code1 == code2 == 0 and h1 == h2
    for name in ("headline.json", "headline.csv", "daily_combined.csv", "daily_A.csv", "daily_B_live.csv",
                 "daily_C20.csv", "trades_A.csv", "trades_B_live.csv", "trades_C20.csv"):
        assert (tmp_path / "one" / name).read_bytes() == (tmp_path / "two" / name).read_bytes(), name
    # the volatile facts live in run_info.json only
    info = json.loads((tmp_path / "one" / "run_info.json").read_text(encoding="utf-8"))
    assert "seconds" in info and "seconds" not in h1
    assert "headline.json" in capsys.readouterr().out


def test_plots_are_written(monkeypatch, world, tmp_path):
    out = tmp_path / "plots"
    monkeypatch.setattr(rp, "primary_configs", lambda variant=None: world["configs"])
    monkeypatch.setattr(rp.sleeves_lib, "load_model_data", lambda: pd.DataFrame())
    monkeypatch.setattr(rp, "build_dev_trades", lambda configs, md: (world["dev_trades"], world["legs"]))
    monkeypatch.setattr(rp.free_prices, "fetch_prices", lambda tickers, **kw: world["frame"][world["frame"]["ticker"].isin(tickers)].copy())
    monkeypatch.setattr(rp, "missing_inputs", lambda *args, **kw: [])
    monkeypatch.setattr(rp, "headline_cost_model", lambda half_spreads=None: world["costs"])
    monkeypatch.delenv("RUN_HOLDOUT", raising=False)
    rp.main(["--out", str(out), "--cache", str(out / "cache"), "--quiet"])
    for name in ("equity_A.png", "equity_B_live.png", "equity_C20.png", "equity_sleeves.png", "equity_combined.png"):
        assert (out / name).stat().st_size > 5_000, name


# ---------------------------------------------------------------------------------------------
# 4. turnover formula
# ---------------------------------------------------------------------------------------------
def _trade_table(rows):
    """rows: (weight, hedge_ratio, d0 index, d1 index); sessions are numbered 0.. on a 252-session index."""
    idx = pd.bdate_range("2020-01-01", periods=252)
    return idx, pd.DataFrame({
        "weight": [r[0] for r in rows], "hedge_ratio": [r[1] for r in rows],
        "d0": [idx[r[2]] for r in rows], "d1": [idx[r[3]] for r in rows], "skipped_reason": [""] * len(rows)})


def test_turnover_one_trade_by_hand():
    idx, trades = _trade_table([(0.5, 1.0, 10, 12)])
    out = rp.book_turnover(trades, idx, capital=1_000_000.0, base_notional=1_000_000.0)
    # size = 0.5 x 1,000,000 x (1 + 1) = 1,000,000 ; entry + exit = 2,000,000 ; years = 252 / 252 = 1
    assert out["traded_notional_usd"] == pytest.approx(2_000_000.0)
    assert out["years"] == pytest.approx(1.0)
    assert out["two_way_x_per_year"] == pytest.approx(2.0)
    assert out["one_way_x_per_year"] == pytest.approx(1.0)


def test_turnover_two_sleeves_beta_hedge_and_skipped_rows():
    idx, trades = _trade_table([(0.5, 1.0, 10, 12), (-2.0, 0.5, 20, 30), (1.0, 1.0, 40, 41)])
    trades.loc[2, "skipped_reason"] = "leg_fill_mismatch"         # a skipped trade never trades
    out = rp.book_turnover(trades, idx, capital=2_000_000.0, base_notional=1_000_000.0)
    # sizes: 1,000,000 and 2 x 1,000,000 x 1.5 = 3,000,000 -> two-way 8,000,000 ; / 1 year / 2,000,000 capital
    assert out["traded_notional_usd"] == pytest.approx(8_000_000.0)
    assert out["two_way_x_per_year"] == pytest.approx(4.0)


def test_turnover_half_year_is_annualised():
    idx = pd.bdate_range("2020-01-01", periods=126)               # half a year of sessions
    trades = pd.DataFrame({"weight": [1.0], "hedge_ratio": [1.0], "d0": [idx[5]], "d1": [idx[9]], "skipped_reason": [""]})
    out = rp.book_turnover(trades, idx, capital=1_000_000.0, base_notional=1_000_000.0)
    assert out["years"] == pytest.approx(0.5)
    assert out["two_way_x_per_year"] == pytest.approx(4_000_000.0 / 0.5 / 1_000_000.0)      # = 8.0


def test_turnover_vol_targeted_book_counts_scaled_entries_exits_and_resizing():
    idx, trades = _trade_table([(0.5, 1.0, 12, 25)])               # size 1,000,000, open on sessions 12..25
    scale = pd.Series(np.nan, index=idx)
    scale.iloc[10:20] = 1.0
    scale.iloc[20:] = 3.0
    out = rp.book_turnover(trades, idx, capital=1_000_000.0, scale=scale, base_notional=1_000_000.0)
    # entry on session 12 at factor 1: 1,000,000 ; resize on session 20 from 1 to 3: 2 x 1,000,000 ;
    # exit on session 25 at factor 3: 3,000,000 ; years = 242 in-book sessions / 252
    assert out["traded_notional_usd"] == pytest.approx(6_000_000.0)
    assert out["rebalance_part_usd"] == pytest.approx(2_000_000.0)
    assert out["years"] == pytest.approx(242 / 252)
    assert out["two_way_x_per_year"] == pytest.approx(6.0 / (242 / 252))


def test_turnover_position_open_when_the_book_starts_counts_as_entered_then():
    idx, trades = _trade_table([(0.5, 1.0, 5, 30)])                # already open on the first in-book session (10)
    scale = pd.Series(np.nan, index=idx)
    scale.iloc[10:] = 2.0
    out = rp.book_turnover(trades, idx, capital=1_000_000.0, scale=scale, base_notional=1_000_000.0)
    assert out["traded_notional_usd"] == pytest.approx(2 * 1_000_000.0 + 2 * 1_000_000.0)   # start-up buy + exit


def test_turnover_with_price_drift_by_hand():
    idx, trades = _trade_table([(0.5, 1.0, 10, 12), (-0.5, 1.0, 20, 22)])
    trades["basket_ret"] = [0.02, 0.02]                       # P&L per unit of |weight| x base notional
    trades["hedge_ret"] = [-0.01, -0.01]
    out = rp.book_turnover(trades, idx, capital=1_000_000.0, base_notional=1_000_000.0)
    # long basket / short hedge: entries 0.5M + 0.5M, exits 0.5M x 1.02 + 0.5M x 1.01        = 2,015,000
    # short basket / long hedge: entries 0.5M + 0.5M, exits 0.5M x (1 - 0.02) + 0.5M x 0.99  = 1,985,000
    assert out["two_way_x_per_year_with_price_drift"] == pytest.approx(4_000_000.0 / 1_000_000.0)
    assert out["two_way_x_per_year"] == pytest.approx(4.0)             # the main figure ignores drift (also 4.0 here: they cancel)
    one = rp.book_turnover(trades.iloc[:1], idx, capital=1_000_000.0, base_notional=1_000_000.0)
    assert one["two_way_x_per_year_with_price_drift"] == pytest.approx(2.015)
    scaled = rp.book_turnover(trades, idx, capital=1_000_000.0, scale=pd.Series(1.0, index=idx), base_notional=1_000_000.0)
    assert "two_way_x_per_year_with_price_drift" not in scaled          # only defined for unscaled books


def test_missing_half_spread_file_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="half-spreads"):
        rp.load_measured_half_spreads(tmp_path / "nope.csv")


def test_turnover_no_trades_is_zero():
    idx = pd.bdate_range("2020-01-01", periods=10)
    empty = pd.DataFrame(columns=["weight", "hedge_ratio", "d0", "d1", "skipped_reason"])
    assert rp.book_turnover(empty, idx, capital=1.0)["two_way_x_per_year"] == 0.0


def test_turnover_reported_by_the_pipeline_matches_the_trade_table(monkeypatch, world, tmp_path):
    _, head = run_main(monkeypatch, tmp_path / "out", world)
    t = pd.read_csv(tmp_path / "out" / "trades_A.csv")
    ok = t[t["skipped_reason"].isna()]
    size = (ok["weight"].abs() * 1_000_000.0 * (1.0 + ok["hedge_ratio"])).sum()
    block = head["in_sample"]["sleeves"]["A"]
    years = block["span"]["n_sessions"] / 252
    assert block["turnover"]["two_way_x_per_year"] == pytest.approx(2 * size / years / 1_000_000.0, rel=1e-6)
    assert block["turnover"]["one_way_x_per_year"] == pytest.approx(size / years / 1_000_000.0, rel=1e-6)
    drift = block["turnover"]["two_way_x_per_year_with_price_drift"]
    assert abs(drift / block["turnover"]["two_way_x_per_year"] - 1.0) < 0.10      # price drift is a small correction


# ---------------------------------------------------------------------------------------------
# 5. free prices: splits, dividends, cache, checks
# ---------------------------------------------------------------------------------------------
def _yahoo_like(true_df, splits, dividends):
    """Turn an AS-TRADED table into what yfinance returns with auto_adjust=False: prices and dividends divided by the
    ratio of every LATER split, volume multiplied, a tz-aware index, capitalised column names, and Yahoo's Adj Close
    (split + dividend adjusted, computed here with a plain backward loop)."""
    n = len(true_df)
    ratio = np.zeros(n)
    for i, r in splits.items():
        ratio[i] = r
    divs = np.zeros(n)
    for i, d in dividends.items():
        divs[i] = d
    later = np.ones(n)                                       # product of the split ratios strictly after each row
    for i in range(n - 2, -1, -1):
        later[i] = later[i + 1] * (ratio[i + 1] if ratio[i + 1] else 1.0)
    out = pd.DataFrame({"Open": true_df["open"] / later, "High": true_df["high"] / later, "Low": true_df["low"] / later,
                        "Close": true_df["close"] / later, "Volume": true_df["volume"] * later,
                        "Dividends": divs / later, "Stock Splits": ratio})
    cum, adj = 1.0, np.zeros(n)
    close = true_df["close"].to_numpy()
    for i in range(n - 1, -1, -1):
        adj[i] = close[i] / later[i] * cum
        s = ratio[i] if ratio[i] else 1.0
        f = 1.0 - divs[i] / (close[i - 1] / s) if (divs[i] > 0 and i > 0) else 1.0
        cum *= f
    out["Adj Close"] = adj
    out.index = pd.DatetimeIndex(true_df["date"]).tz_localize("America/New_York")
    out.index.name = "Date"
    return out[["Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits"]]


def _true_table(n=40, seed=5):
    days = trading_days("2021-03-01", "2021-12-31")[:n]
    rng = np.random.default_rng(seed)
    close = 50.0 * np.cumprod(1.0 + rng.normal(0, 0.01, n))
    return pd.DataFrame({"date": days, "open": close * 0.998, "high": close * 1.01, "low": close * 0.99, "close": close,
                         "volume": rng.integers(1_000_000, 2_000_000, n).astype(float)})


def test_clean_history_recovers_as_traded_prices_after_a_split_and_dividends():
    true_df = _true_table()
    raw = _yahoo_like(true_df, splits={25: 3.0}, dividends={10: 0.40, 25: 0.30})
    assert raw["Close"].iloc[0] == pytest.approx(true_df["close"].iloc[0] / 3.0)        # Yahoo's quirk is present
    clean = fp.clean_history(raw)
    for col in ("open", "high", "low", "close", "volume"):
        np.testing.assert_allclose(clean[col].to_numpy(), true_df[col].to_numpy(), rtol=1e-12)
    np.testing.assert_allclose(clean.loc[[10, 25], "dividend"].to_numpy(), [0.40, 0.30], rtol=1e-12)   # as paid
    assert list(clean.columns) == fp.CACHE_COLUMNS
    assert (clean["split_ratio"] != 0).sum() == 1


def test_rebuilt_adjusted_close_matches_a_plain_loop_and_yahoo():
    true_df = _true_table()
    raw = _yahoo_like(true_df, splits={25: 3.0}, dividends={10: 0.40, 25: 0.30, 33: 0.55})
    clean = fp.clean_history(raw)
    rebuilt = fp.adjusted_close_from_actions(clean)
    np.testing.assert_allclose(rebuilt.to_numpy(), raw["Adj Close"].to_numpy(), rtol=1e-12)
    check = fp.adj_close_check(clean)
    assert check["max_rel_diff"] < 1e-12 and check["n_dividends"] == 3 and check["n_splits"] == 1
    # the last row is never adjusted
    assert rebuilt.iloc[-1] == pytest.approx(clean["close"].iloc[-1])


def test_adjusted_close_check_flags_a_dividend_yahoo_does_not_list():
    true_df = _true_table()
    raw = _yahoo_like(true_df, splits={}, dividends={10: 0.40})
    clean = fp.clean_history(raw)
    clean.loc[10, "dividend"] = 0.0                                  # the Dividends column "forgets" the payment
    assert fp.adj_close_check(clean)["max_rel_diff"] > 5e-3


def test_unsplit_agrees_with_the_projects_step0f_implementation():
    step0f = pytest.importorskip("src.step0f_market_data")
    true_df = _true_table()
    raw = _yahoo_like(true_df, splits={12: 2.0, 30: 0.5}, dividends={5: 0.2})
    mine = fp.clean_history(raw)
    theirs_in = raw.copy()
    theirs_in.index = theirs_in.index.tz_localize(None)
    theirs_in = theirs_in.reset_index().rename(columns={"Date": "date"})
    theirs_in.columns = [c.lower().replace(" ", "_") for c in theirs_in.columns]
    theirs_in = theirs_in.rename(columns={"stock_splits": "split_ratio"})
    theirs = step0f.apply_split_unadjustment(theirs_in)
    for col, col_theirs in (("open", "open"), ("high", "high"), ("low", "low"), ("close", "close"),
                            ("volume", "volume"), ("dividend", "dividends")):
        np.testing.assert_allclose(mine[col].to_numpy(), theirs[col_theirs].to_numpy(), rtol=1e-12)


def test_price_store_frame_uses_the_rebuilt_adjusted_close_and_cuts_at_last_date():
    true_df = _true_table()
    clean = fp.clean_history(_yahoo_like(true_df, splits={}, dividends={10: 0.40}))
    clean = clean.assign(ticker="MGM")
    full = fp.price_store_frame(clean)
    assert list(full.columns) == fp.STORE_COLUMNS
    assert full["dollar_volume"].iloc[3] == pytest.approx(clean["close"].iloc[3] * clean["volume"].iloc[3])
    cut_date = clean["date"].iloc[20]
    cut = fp.price_store_frame(clean, last_date=cut_date)
    assert cut["date"].max() == cut_date and len(cut) == 21
    # only RATIOS of adj_close matter, and cutting the history leaves them unchanged
    np.testing.assert_allclose(cut["adj_close"].pct_change().dropna().to_numpy(),
                               full["adj_close"].iloc[:21].pct_change().dropna().to_numpy(), rtol=1e-12)
    # the 0.40 dividend shows up as a total-return step on its ex-date (row 10), not as a price drop
    ratio = full["adj_close"] / full["adj_close"].shift(1)
    assert ratio.iloc[10] == pytest.approx(clean["close"].iloc[10] / (clean["close"].iloc[9] - 0.40))


def test_cache_is_used_and_refresh_downloads_again(tmp_path):
    true_df = _true_table()
    raw = _yahoo_like(true_df, splits={}, dividends={10: 0.40})
    calls = []

    def downloader(ticker, start, end):
        calls.append((ticker, start, end))
        return raw

    logs = []
    first = fp.fetch_prices(["MGM", "WYNN"], start="2021-01-01", end="2022-01-01", cache_dir=tmp_path,
                            downloader=downloader, log=logs.append)
    assert [c[0] for c in calls] == ["MGM", "WYNN"] and calls[0][1:] == ("2021-01-01", "2022-01-01")
    assert (tmp_path / "MGM.csv").exists() and (tmp_path / "manifest.json").exists()
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["tickers"]) == {"MGM", "WYNN"} and manifest["tickers"]["MGM"]["rows"] == len(true_df)
    second = fp.fetch_prices(["MGM", "WYNN"], start="2021-01-01", end="2022-01-01", cache_dir=tmp_path,
                             downloader=downloader, log=logs.append)
    assert len(calls) == 2, "the second call must read the cache, not download"
    pd.testing.assert_frame_equal(first, second, check_exact=True)       # a cached run sees EXACTLY the downloaded numbers
    fp.fetch_prices(["MGM"], cache_dir=tmp_path, downloader=downloader, refresh=True, end="2022-01-01", log=logs.append)
    assert len(calls) == 3
    # a cache file in an old column layout is not trusted
    pd.DataFrame({"date": ["2021-03-01"], "adj_close": [1.0]}).to_csv(tmp_path / "WYNN.csv", index=False)
    fp.fetch_prices(["WYNN"], cache_dir=tmp_path, downloader=downloader, end="2022-01-01", log=logs.append)
    assert len(calls) == 4


def test_stale_cache_is_downloaded_again_and_the_offline_error_is_helpful(tmp_path):
    raw = _yahoo_like(_true_table(), splits={}, dividends={})          # 40 sessions, 2021-03-01 .. 2021-04-26
    calls = []

    def downloader(ticker, start, end):
        calls.append(ticker)
        return raw

    quiet = lambda message: None
    fp.fetch_prices(["MGM"], cache_dir=tmp_path, downloader=downloader, end="2021-12-31", log=quiet)
    assert len(calls) == 1
    fp.fetch_prices(["MGM"], cache_dir=tmp_path, downloader=downloader, end="2021-12-31", need_through="2021-04-30", log=quiet)
    assert len(calls) == 1, "a cache that ends within a week of the needed date is fine"
    fp.fetch_prices(["MGM"], cache_dir=tmp_path, downloader=downloader, end="2021-12-31", need_through="2024-12-31", log=quiet)
    assert len(calls) == 2, "a cache that stops years before the needed date is stale"

    def offline(ticker, start, end):
        raise ConnectionError("no network")

    with pytest.raises(RuntimeError, match="No usable cache for WYNN"):
        fp.fetch_prices(["WYNN"], cache_dir=tmp_path, downloader=offline, end="2021-12-31", log=quiet)


def test_validate_prices_reports_the_problems_it_should():
    frame = make_cache_frame("2021-03-01", "2021-06-30")
    frame = frame[frame["ticker"] == "MGM"].reset_index(drop=True)
    assert fp.validate_prices(frame)["issues"] == []
    broken = frame.drop(index=[10]).reset_index(drop=True)                      # one missing session
    broken = pd.concat([broken, broken.iloc[[3]]], ignore_index=True)           # one duplicated date
    broken.loc[5, "close"] = -1.0                                               # a non-positive price
    issues = " | ".join(fp.validate_prices(broken)["issues"])
    assert "duplicate" in issues and "non-positive" in issues and "no bar" in issues


def test_fingerprint_depends_only_on_market_facts_before_last_date():
    frame = make_cache_frame("2021-03-01", "2021-06-30")
    base = fp.data_fingerprint(frame, "2021-05-31")
    other_adj = frame.assign(adj_close_yahoo=frame["adj_close_yahoo"] * 0.9)
    assert fp.data_fingerprint(other_adj, "2021-05-31") == base                   # Yahoo's adjusted close is not a fact
    later = frame.copy()
    later.loc[later["date"] > pd.Timestamp("2021-05-31"), "close"] *= 2.0
    assert fp.data_fingerprint(later, "2021-05-31") == base                       # later days do not matter
    changed = frame.copy()
    changed.loc[changed.index[5], "open"] += 0.01
    assert fp.data_fingerprint(changed, "2021-05-31") != base


# ---------------------------------------------------------------------------------------------
# 6. same code as Steps 2-4
# ---------------------------------------------------------------------------------------------
def test_primary_configs_are_the_handoff_spec():
    configs = rp.primary_configs()
    assert [c["name"] for c in configs] == ["A", "B_live", "C20"]
    for c in configs:
        assert c["primary"] is True and c["hedge"] == ["RRR", "BYD"] and c["hedge_mode"] == "dollar"
    by_name = {c["name"]: c for c in configs}
    assert by_name["A"]["build"] is sleeves_lib.build_sleeve_A and by_name["A"]["build_kwargs"] == {}
    assert by_name["B_live"]["build"] is sleeves_lib.build_sleeve_B
    assert by_name["B_live"]["build_kwargs"] == {"version": "live", "signal": "longrange_excess_natl"}
    assert by_name["C20"]["build"] is sleeves_lib.build_sleeve_C and by_name["C20"]["build_kwargs"] == {"hold_days": 20}
    assert not any(c.get("skip_covid_base") or c.get("skip_covid_window_trades") or c.get("exclude_mgm_bid") for c in configs)


def test_variant_configs_come_from_step2():
    variants = rp.primary_configs("skip_covid_window_trades")
    assert [c["name"] for c in variants] == ["A_skip_covid_window_trades", "B_live_skip_covid_window_trades",
                                             "C20_skip_covid_window_trades"]
    assert all(c["skip_covid_window_trades"] and not c["primary"] for c in variants)
    with pytest.raises(RuntimeError, match="no config called"):
        rp.primary_configs("no_such_variant")


def test_variant_option_writes_to_its_own_folder(monkeypatch, world, tmp_path):
    code, head = run_main(monkeypatch, tmp_path / "out", world, variant="skip_covid_window_trades")
    assert code == 0 and world["seen_variants"] == ["skip_covid_window_trades"]
    assert head["variant"] == "skip_covid_window_trades" and "Variant" in head["title"]
    assert (tmp_path / "out" / "variant_skip_covid_window_trades" / "headline.csv").exists()
    assert not (tmp_path / "out" / "headline.json").exists(), "a variant must never overwrite the primary headline"
    _, primary = run_main(monkeypatch, tmp_path / "out2", world)
    assert primary["variant"] is None and world["seen_variants"] == [None]


@pytest.mark.skipif(not (DATA / "half_spread.csv").exists(), reason="data/half_spread.csv is not part of the code-only repository")
def test_cost_model_is_the_step3_base_model():
    step3 = pytest.importorskip("src.step3_costs")
    mine = rp.headline_cost_model()
    assert mine == step3.default_cost_model()
    assert (mine.fee_bps, mine.default_half_spread_bps, mine.spread_mult, mine.impact_k, mine.borrow_annual) == \
        (1.0, 3.0, 1.0, 0.7, 0.005)
    assert set(mine.half_spread_bps) == {"MGM", "WYNN"}


def test_combined_book_is_the_step4_combined_portfolio():
    step4 = pytest.importorskip("src.step4_metrics")
    rng = np.random.default_rng(2)
    idx = pd.bdate_range("2018-01-01", periods=400)
    daily = {}
    for i, name in enumerate("ABC"):                              # sleeves that start on different days, mostly flat
        days = idx[i * 20:]
        daily[name] = pd.Series(rng.normal(0, 0.01, len(days)) * (rng.random(len(days)) < 0.3), index=days)
    theirs = step4.combined_portfolio(daily)
    mine = rp.combine_sleeves(daily)
    pd.testing.assert_series_equal(mine["equal_avg_net"], theirs["daily_equal_avg"], check_names=False)
    pd.testing.assert_series_equal(mine["vol_targeted_net"], theirs["daily_vol_targeted"], check_names=False)


def test_combined_book_with_history_uses_the_full_timeline_for_the_factor():
    rng = np.random.default_rng(4)
    idx = pd.bdate_range("2018-01-01", periods=300)
    history = {n: pd.Series(rng.normal(0, 0.01, 200), index=idx[:200]) for n in "AB"}
    sample = {n: pd.Series(rng.normal(0, 0.01, 100), index=idx[200:]) for n in "AB"}
    alone = rp.combine_sleeves(sample)
    with_hist = rp.combine_sleeves(sample, history_net=history)
    assert alone["scale"].iloc[:60].isna().all()                  # no history: the factor starts 60 sessions in
    assert with_hist["scale"].notna().all()                      # with history it exists from the first session
    full = pd.DataFrame({n: pd.concat([history[n], sample[n]]) for n in "AB"}).mean(axis=1)
    expected = rp.metrics_lib.vol_target(full).iloc[200:]
    np.testing.assert_allclose(with_hist["scale"].to_numpy(), expected.to_numpy(), rtol=1e-12)


def test_combined_gross_uses_the_net_leverage_path():
    idx = pd.bdate_range("2018-01-01", periods=200)
    rng = np.random.default_rng(6)
    net = {"A": pd.Series(rng.normal(0, 0.01, 200), index=idx), "B": pd.Series(rng.normal(0, 0.01, 200), index=idx)}
    gross = {k: v + 0.0005 for k, v in net.items()}
    out = rp.combine_sleeves(net, gross)
    np.testing.assert_allclose(out["vol_targeted_gross"].dropna().to_numpy(),
                               (out["equal_avg_gross"] * out["scale"]).dropna().to_numpy(), rtol=1e-12)
    diff = (out["vol_targeted_gross"] - out["vol_targeted_net"]).dropna()
    np.testing.assert_allclose(diff.to_numpy(), (0.0005 * out["scale"]).dropna().to_numpy(), rtol=1e-9)


def test_build_unlocked_trades_lifts_the_dev_cutoff_only_while_building(monkeypatch, tmp_path):
    monkeypatch.setenv("RUN_HOLDOUT", "1")
    csv = tmp_path / "model_data.csv"
    pd.DataFrame({"month": pd.period_range("2024-10", "2026-08", freq="M").astype(str)}).to_csv(csv, index=False)
    monkeypatch.setattr(sleeves_lib, "MODEL_DATA_CSV", csv)
    seen = {}

    def fake_builder(md, **kwargs):
        seen["last_month"] = md["month"].iloc[-1]
        seen["cutoff_inside"] = sleeves_lib.DEV_END_MONTH
        return []

    out = rp.build_unlocked_trades([{"name": "X", "build": fake_builder, "build_kwargs": {}}])
    assert out == {"X": []}
    assert seen["last_month"] == "2026-08" and seen["cutoff_inside"] == "2099-12"
    assert sleeves_lib.DEV_END_MONTH == "2024-12"                  # restored afterwards
    assert sleeves_lib.DEV_END_TS == pd.Timestamp(DEV_END)


def test_half_spread_loader_reads_by_name_and_enforces_d40(tmp_path):
    good = tmp_path / "hs.csv"
    pd.DataFrame({"symbol": ["mgm", "WYNN"], "half_spread_bps": [1.2, 1.6], "n_days": [20, 20],
                  "median_eff_half_spread_bps": [1.25, 1.65],
                  "days_used": ["2018-11-21;2024-10-22", "2019-03-08;2024-01-04"]}).to_csv(good, index=False)
    assert rp.load_measured_half_spreads(good) == {"MGM": 1.25, "WYNN": 1.65}        # effective column preferred
    late = tmp_path / "late.csv"
    pd.DataFrame({"symbol": ["MGM"], "half_spread_bps": [1.2], "days_used": ["2018-11-21;2026-03-02"]}).to_csv(late, index=False)
    with pytest.raises(ValueError, match="D40"):
        rp.load_measured_half_spreads(late)
    wrong = tmp_path / "wrong.csv"
    pd.DataFrame({"symbol": ["MGM"], "n_days": [20]}).to_csv(wrong, index=False)             # no spread column at all
    with pytest.raises(ValueError, match="half-spread column"):
        rp.load_measured_half_spreads(wrong)
    huge = tmp_path / "huge.csv"
    pd.DataFrame({"symbol": ["MGM"], "half_spread_bps": [400.0]}).to_csv(huge, index=False)
    with pytest.raises(ValueError, match="plausible"):
        rp.load_measured_half_spreads(huge)


@pytest.mark.skipif(not (DATA / "half_spread.csv").exists(), reason="data/half_spread.csv is not part of the code-only repository")
def test_real_half_spread_file_is_development_only():
    hs = rp.load_measured_half_spreads()
    assert set(hs) >= {"MGM", "WYNN"} and all(0.01 <= v <= 50 for v in hs.values())


# ---------------------------------------------------------------------------------------------
# 6b. the public repository is code only: missing inputs are explained, not a stack trace
# ---------------------------------------------------------------------------------------------
def _fake_root(tmp_path, present=()):
    root = tmp_path / "project"
    (root / "data").mkdir(parents=True)
    for name in present:
        (root / "data" / name).parent.mkdir(exist_ok=True)
        (root / "data" / name).write_text("x\n", encoding="utf-8")
    return root


def test_missing_inputs_lists_what_is_not_there(tmp_path):
    root = _fake_root(tmp_path)
    assert [m["file"] for m in rp.missing_inputs(root)] == ["data/model_data.csv", "data/corporate_events.csv", "data/regime/regime_daily.csv",
                                                              "data/half_spread.csv"]
    assert [m["file"] for m in rp.missing_inputs(root, default_half_spreads=True)] == ["data/model_data.csv", "data/corporate_events.csv",
                                                                                         "data/regime/regime_daily.csv"]
    root = _fake_root(tmp_path / "again", present=("model_data.csv", "corporate_events.csv", "regime/regime_daily.csv", "half_spread.csv"))
    assert rp.missing_inputs(root) == []
    report = rp.inputs_report(root)
    assert report.count("[present]") == 4 and "MISSING" not in report


def test_every_input_says_where_it_comes_from_and_how_to_build_it():
    for item in rp.INPUTS:
        assert item["file"].startswith("data/") and item["what"] and item["build"] and item["needs"] and item["docs"]
        for command in item["build"]:
            module = command.removeprefix("python -m ")
            assert (Path(__file__).resolve().parents[1] / (module.replace(".", "/") + ".py")).exists(), command


def test_main_stops_with_exit_code_2_and_explains_missing_inputs(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(rp, "INPUT_ROOT", _fake_root(tmp_path))
    monkeypatch.setattr(rp.free_prices, "fetch_prices", lambda *a, **k: pytest.fail("must not download before the inputs exist"))
    code = rp.main(["--out", str(tmp_path / "out"), "--quiet"])
    out = capsys.readouterr().out
    assert code == 2
    assert "code only" in out and "data/model_data.csv" in out and "python -m src.step0h_build_model_data" in out
    assert "--default-half-spreads" in out and "OPSNET Report.pdf" in out and "TFMSC-Report-98189.xls" in out
    assert not (tmp_path / "out" / "headline.json").exists()


def test_inputs_flag_lists_the_files_and_exits_cleanly(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(rp, "INPUT_ROOT", _fake_root(tmp_path, present=("half_spread.csv",)))
    assert rp.main(["--inputs"]) == 0
    out = capsys.readouterr().out
    assert "[MISSING] data/model_data.csv" in out and "[present] data/half_spread.csv" in out


def test_default_half_spreads_runs_without_the_databento_file_and_says_so(monkeypatch, world, tmp_path, capsys):
    _, measured = run_main(monkeypatch, tmp_path / "measured", world)
    code, default = run_main(monkeypatch, tmp_path / "default", world, args=("--default-half-spreads",))
    assert code == 0
    assert measured["spec"]["costs"]["half_spread_bps_measured"] == {"MGM": 1.26, "WYNN": 1.59}
    assert default["spec"]["costs"]["half_spread_bps_measured"] == {}
    assert "NOT the headline costs" in default["spec"]["costs"]["half_spread_source"]
    assert measured["spec"]["costs"]["half_spread_source"] == "data/half_spread.csv (measured)"
    # the only change is the cost model: same trades, same fills, a little more cost for MGM and WYNN
    a, b = measured["in_sample"]["sleeves"]["A"], default["in_sample"]["sleeves"]["A"]
    assert a["trades"]["executed"] == b["trades"]["executed"] and a["gross"] == b["gross"]
    assert b["costs"]["mean_cost_per_trade_bps_of_long_leg"] > a["costs"]["mean_cost_per_trade_bps_of_long_leg"]
    # the check says why a DIFF may appear
    expected = tmp_path / "expected.json"
    run_main(monkeypatch, tmp_path / "w", world, args=("--write-expected", str(expected)))
    capsys.readouterr()
    run_main(monkeypatch, tmp_path / "c", world, args=("--default-half-spreads", "--check", "--expected", str(expected)))
    assert "cost model differs" in capsys.readouterr().out


# ---------------------------------------------------------------------------------------------
# 7. --check / --write-expected, json helpers, chart helper
# ---------------------------------------------------------------------------------------------
def test_compare_to_expected_pass_diff_and_skip():
    actual = {"in_sample": {"sleeves": {"A": {"net": {"sharpe": 0.40, "max_drawdown": -0.30, "n_trades": 66,
                                                      "hit_rate": 0.53}}}}}
    expected = {"in_sample": {"sleeves": {"A": {"net": {"sharpe": 0.42, "max_drawdown": -0.305, "n_trades": 66,
                                                       "hit_rate": 0.53}}}},
                "out_of_sample": {"sleeves": {"A": {"net": {"sharpe": 1.0}}}}, "data": {"price_data_sha256": "x"}}
    rows, passed = rp.compare_to_expected(actual, expected)
    status = {r[0]: r[5] for r in rows}
    assert passed
    assert status["in_sample.sleeves.A.net.sharpe"] == "PASS" and status["out_of_sample.sleeves.A.net.sharpe"] == "SKIP"
    assert not any(p.startswith("data.") for p in status)
    worse = {"in_sample": {"sleeves": {"A": {"net": {"sharpe": 0.60, "max_drawdown": -0.30, "n_trades": 65, "hit_rate": 0.53}}}}}
    rows, passed = rp.compare_to_expected(worse, expected)
    status = {r[0]: r[5] for r in rows}
    assert not passed
    assert status["in_sample.sleeves.A.net.sharpe"] == "DIFF" and status["in_sample.sleeves.A.net.n_trades"] == "DIFF"
    rows, passed = rp.compare_to_expected(worse, expected, tol_scale=10.0)        # sharpe now within 0.5, trade count still exact
    assert {r[0]: r[5] for r in rows}["in_sample.sleeves.A.net.sharpe"] == "PASS"
    # an in-sample number the run does not have (renamed sleeve, number turned NaN) must not pass silently
    renamed = {"in_sample": {"sleeves": {"A_other": {"net": {"sharpe": 0.40}}}}}
    rows, passed = rp.compare_to_expected(renamed, expected)
    assert not passed and {r[0]: r[5] for r in rows}["in_sample.sleeves.A.net.sharpe"] == "DIFF"


def test_write_expected_then_check_round_trip(monkeypatch, world, tmp_path, capsys):
    expected = tmp_path / "expected_numbers.json"
    code, head = run_main(monkeypatch, tmp_path / "run1", world, args=("--write-expected", str(expected)))
    assert code == 0 and expected.exists()
    code, _ = run_main(monkeypatch, tmp_path / "run2", world, args=("--check", "--expected", str(expected)))
    out = capsys.readouterr().out
    assert code == 0 and "CHECK PASS" in out
    doc = json.loads(expected.read_text(encoding="utf-8"))
    doc["in_sample"]["sleeves"]["A"]["net"]["sharpe"] += 1.0
    expected.write_text(json.dumps(doc), encoding="utf-8")
    code, _ = run_main(monkeypatch, tmp_path / "run3", world, args=("--check", "--expected", str(expected)))
    out = capsys.readouterr().out
    assert code == 1 and "CHECK DIFF" in out and "tolerances" in out


def test_check_without_an_expected_file_is_not_a_failure(monkeypatch, world, tmp_path, capsys):
    code, _ = run_main(monkeypatch, tmp_path / "run", world, args=("--check", "--expected", str(tmp_path / "nope.json")))
    assert code == 0 and "nothing to compare" in capsys.readouterr().out


def test_jsonable_rounds_and_cleans():
    obj = {"a": np.float64(0.123456789123), "b": float("nan"), "c": np.int64(3), "d": [np.bool_(True), float("inf")],
           "e": pd.Timestamp("2020-01-02"), 3: None}
    out = rp.jsonable(obj)
    assert out == {"a": 0.12345679, "b": None, "c": 3, "d": [True, None], "e": "2020-01-02", "3": None}
    json.dumps(out)


def test_flat_runs_finds_only_long_stretches():
    idx = pd.bdate_range("2020-01-01", periods=300)
    ret = pd.Series(0.001, index=idx)
    ret.iloc[10:20] = 0.0                       # 10 flat sessions: too short
    ret.iloc[100:200] = 0.0                     # 100 flat sessions
    ret.iloc[230:] = 0.0                        # 70 flat sessions that run to the end of the series
    runs = rp.flat_runs(ret, min_sessions=60)
    assert runs == [(idx[100], idx[199]), (idx[230], idx[299])]
    assert rp.flat_runs(pd.Series(0.001, index=idx)) == []


def test_help_text_mentions_the_one_command(capsys):
    with pytest.raises(SystemExit) as exc:
        rp.parse_args(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--check" in out and "--refresh" in out and "src.reproduce" in out
