"""Repairs of the price store and the engine: late fills, unknown hedge, wrong columns, the edge of the development years."""
import numpy as np
import pandas as pd
import pytest

from src.bot import strategy
from src.lib.costs import CostModel
from src.lib.engine import LegSpec, Trade, run_trades
from src.lib.prices import MissingPriceData, PriceStore
from src.lib.rolling import _RollingCov, _RollingPrefix

TZ = "America/New_York"


def et(text):
    return pd.Timestamp(text, tz=TZ)


def daily(start="2024-01-02", end="2025-01-31", syms=("AAA", "BBB")):
    days = pd.bdate_range(start, end)
    rng = np.random.default_rng(4)
    rows = []
    for s in syms:
        px = 50 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days))))
        rows.append(pd.DataFrame({"date": days, "ticker": s, "open": px * 0.999, "high": px * 1.01, "low": px * 0.99, "close": px,
                                  "adj_close": px, "volume": 1e6, "dollar_volume": px * 1e6}))
    return pd.concat(rows, ignore_index=True)


@pytest.mark.parametrize("hole,filled", [(5, True), (6, False)])
def test_the_daily_open_steps_over_a_short_hole_only(hole, filled):
    d = daily()
    days = [x for x in d["date"].unique() if x >= pd.Timestamp("2024-04-01")][:hole]
    ps = PriceStore(daily=d[~((d["ticker"] == "AAA") & d["date"].isin(days))], minute={})
    after = pd.Timestamp([x for x in d["date"].unique() if x > days[-1]][0])
    if filled:
        assert ps.entry_price("AAA", et("2024-03-29 17:00"))[1].date() == after.date()
        assert ps.entry_session("AAA", et("2024-03-29 17:00"), pd.Timestamp("2024-12-31")) == after
    else:
        with pytest.raises(MissingPriceData, match="from 2024-04-01 to 2024-04-08"):
            ps.entry_price("AAA", et("2024-03-29 17:00"))
        assert ps.entry_session("AAA", et("2024-03-29 17:00"), pd.Timestamp("2024-12-31")) is None


def test_entry_session_agrees_with_entry_price_and_never_looks_past_the_last_day():
    d = daily()
    ps = PriceStore(daily=d, minute={})
    cut = PriceStore(daily=d[d["date"] <= "2024-12-31"], minute={})
    last = pd.Timestamp("2024-12-31")
    for t in ("2024-05-03 08:00", "2024-05-03 10:00", "2024-05-03 16:00", "2024-05-04 12:00", "2024-12-30 17:00"):
        assert ps.entry_session("AAA", et(t), last) == pd.Timestamp(ps.entry_price("AAA", et(t))[1].date())
        assert ps.entry_session("AAA", et(t), last) == cut.entry_session("AAA", et(t), last)
    for t in ("2024-12-31 10:00", "2024-12-31 17:00"):
        assert ps.entry_session("AAA", et(t), last) == cut.entry_session("AAA", et(t), last) == pd.Timestamp("2025-01-02")


def test_minute_bars_with_and_without_an_offset_in_one_file_are_refused():
    m = pd.DataFrame({"ts": ["2024-03-08 09:30:00-05:00", "2024-03-11 09:30:00"], "open": 1.0, "rth": True})
    with pytest.raises(ValueError, match="UTC offset"):
        PriceStore(daily=daily(), minute={"AAA": m}).entry_price("AAA", et("2024-03-08 17:00"))


def test_a_price_store_that_only_knows_the_documented_calls_still_works():
    class Plain:
        def __init__(self, inner):
            self.entry_price, self.close, self.adj_close = inner.entry_price, inner.close, inner.adj_close
            self.daily_returns, self.sigma_adv, self.beta = inner.daily_returns, inner.sigma_adv, inner.beta
    ps = PriceStore(daily=daily(), minute={})
    trades = [Trade("A", "2024-03", et("2024-04-19 17:00"), ("hold_days", 3), 1.0),
              Trade("A", "2024-11", et("2024-12-31 10:00"), ("hold_days", 1), 1.0)]
    legs = LegSpec(["AAA"], ["BBB"], "beta")
    a, b = (run_trades(trades, legs, p, CostModel(), sample="dev") for p in (ps, Plain(ps)))
    pd.testing.assert_frame_equal(a.trades, b.trades)
    assert len(a.trades) == 1


def test_the_bot_does_not_take_a_trade_whose_hedge_is_not_known():
    ps = PriceStore(daily=daily(), minute={})
    legs = LegSpec(["AAA"], ["BBB"], "beta")
    early = Trade("A", "2023-12", et("2024-01-02 17:00"), ("hold_days", 3), 1.0)       # no return before 3 January
    late = Trade("A", "2024-03", et("2024-04-19 17:00"), ("hold_days", 3), 1.0)
    assert run_trades([early, late], legs, ps, CostModel.zero()).trades["skipped_reason"].tolist() == ["no_hedge_ratio", ""]
    assert strategy.executable_trades([early, late], legs, ps) == [late]
    for sizing in ("quote", "fill"):
        assert strategy.shares_for_trades([early], legs, ps, sizing=sizing) == {}
        assert set(strategy.shares_for_trades([late], legs, ps, sizing=sizing)) == {"AAA", "BBB"}


def test_the_holdout_runner_treats_the_edge_of_the_development_years_like_the_engine():
    """src/step8_holdout.py has its own runner (other sizes, close entries). Same fills, same rows, no look at 2025."""
    from src import step8_holdout as s8
    d = daily()
    trades = [Trade("A", "2024-09", et("2024-11-29 17:00"), ("hold_days", 3), 1.0),
              Trade("A", "2024-11", et("2024-12-31 10:00"), ("hold_days", 1), 1.0),          # fills on 2 January
              Trade("A", "2024-10", et("2024-12-27 17:00"), ("hold_days", 1), 1.0)]          # BBB fills on 2 January
    hole = (d["ticker"] == "BBB") & d["date"].isin(pd.to_datetime(["2024-12-30", "2024-12-31"]))
    legs = LegSpec(["AAA"], ["BBB"], "dollar")
    seen = []
    for data in (d[~hole], d[~hole & (d["date"] <= "2024-12-31")]):
        ps = PriceStore(daily=data, minute={})
        mine, _ = s8.run_cell(trades, legs, ps, CostModel(), 1e6, "plain", "open", "dev")
        theirs = run_trades(trades, legs, ps, CostModel(), sample="dev")
        assert mine.trades["skipped_reason"].tolist() == theirs.trades["skipped_reason"].tolist() == ["", "straddles_holdout"]
        pd.testing.assert_series_equal(mine.trades["net_ret"], theirs.trades["net_ret"])
        seen.append(mine.trades)
    pd.testing.assert_frame_equal(*seen)
    renamed = PriceStore(daily=d.rename(columns={"close": "Close"}), minute={})
    for entry in s8.ENTRIES:
        with pytest.raises(KeyError):
            s8.run_cell(trades[:1], legs, renamed, CostModel(), 1e6, "plain", entry, "dev")


def test_the_freeze_covers_the_warm_up_returns_and_the_model(tmp_path, monkeypatch):
    import json
    from src import step8_holdout as s8
    monkeypatch.setattr(s8, "ROOT", tmp_path)
    monkeypatch.setattr(s8, "DATA", tmp_path / "data")
    monkeypatch.setattr(s8, "INSAMPLE_DAILY", tmp_path / "insample_daily_net.csv")
    monkeypatch.setattr(s8, "FROZEN_SPEC", tmp_path / "frozen_spec.json")
    s8.INSAMPLE_DAILY.write_text("date,x\n2024-01-02,0.1\n")
    model = tmp_path / "model.json"
    model.write_text("{}")
    s8.FROZEN_SPEC.write_text(json.dumps({"data_sha256": s8.data_hashes(), "model": {"file": "model.json", "file_sha256": s8.sha256_file(model)}}))
    assert s8.check_frozen_data() == []
    s8.INSAMPLE_DAILY.write_text("date,x\n2024-01-02,0.2\n")
    model.write_text('{"changed": 1}')
    assert s8.check_frozen_data() == ["insample_daily_net.csv", "model.json"]


def test_a_sleeve_without_a_trade_is_flat_in_the_combined_book():
    from src import reproduce as rp
    days = pd.bdate_range("2020-01-02", periods=80)
    r = pd.Series(np.random.default_rng(3).normal(0, 0.01, 80), days)
    empty = pd.Series(dtype=float)
    book = rp.combine_sleeves({"A": r, "B": empty}, {"A": r + 0.001, "B": empty})
    np.testing.assert_allclose(book["equal_avg_net"], r / 2)
    np.testing.assert_allclose(book["equal_avg_gross"], (r + 0.001) / 2)
    assert list(book["aligned_net"].columns) == ["A", "B"]
    assert rp.combine_sleeves({"A": empty, "B": empty})["equal_avg_net"].empty


def test_the_paper_broker_says_once_that_the_dividends_are_old(tmp_path):
    import warnings
    from src.bot.paper_broker import PaperBroker
    ps = PriceStore(daily=daily(), minute={})
    old = pd.DataFrame({"date": [pd.Timestamp("2022-03-01")], "ticker": ["AAA"], "dividend": [0.1], "split_ratio": [0.0]})
    broker = PaperBroker(ps, CostModel(), out_dir=tmp_path, corporate_actions=old, autosave=False, load_state=False)
    broker.book.apply("AAA", 100, 50.0)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        for day in ("2024-06-03", "2024-06-04", "2024-06-05"):
            broker._accrue_calendar_costs(et(f"{day} 17:00"))
    assert len(said) == 1 and "dividends paid since then" in str(said[0].message)


def test_nearly_constant_windows_keep_their_digits():
    n, rng = 300, np.random.default_rng(1)
    dates = pd.bdate_range("2010-01-04", periods=n)
    x = 0.01 + rng.normal(0, 1e-10, n)                       # the subtraction of two sums has no digits left here
    y = 3.0 * (x - 0.01) + 0.002
    for i in (100, 250):
        w = x[i - 60:i]
        assert _RollingPrefix(dates, x).window(dates[i], 60)[1] == pytest.approx(w.std(ddof=1), rel=1e-6)
        assert _RollingCov(pd.Series(y, dates), pd.Series(x, dates)).beta(dates[i], 60) == pytest.approx(3.0, rel=1e-5)
    flat = pd.Series(np.full(n, 0.001), dates)
    for lookback in (10, 60):                                # ten rows are added up directly
        assert np.isnan(_RollingCov(pd.Series(y, dates), flat).beta(dates[200], lookback))
