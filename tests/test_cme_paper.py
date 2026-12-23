"""
test_cme_paper.py -- the paper account (src/cme/paper.py) must act exactly like the back-test, day by day.

This is also the strongest look-ahead test of the whole chain: every step sees a panel that is cut off at its own date, so
it cannot know anything about later days, and still has to end up with the same dollars as the back-test over all data.
Needs the C++ engine (bash cpp/cme_engine/build.sh); made-up prices only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.cme import engine, paper
from src.cme.synthetic import make_panel

pytestmark = pytest.mark.skipif(engine.binary() is None, reason="cme_engine is not built and cannot be built here")


@pytest.fixture(scope="module")
def market():
    return make_panel(n_days=850, per_group=3, groups=3, seed=3, trend=1.0, missing=0.05, start="2004-06-01")


@pytest.fixture(scope="module")
def ran(market, tmp_path_factory):
    folder = tmp_path_factory.mktemp("account") / "a"
    return folder, paper.replay(market, 12, folder, "human_mix", 1e8, **{"from": 20050601})


def test_day_by_day_equals_backtest(ran):
    _, x = ran
    assert len(x) == 12 and (x["paper"] != 0).sum() >= 10          # it really traded
    np.testing.assert_allclose(x["paper"], x["backtest"], atol=1e-6)


def test_order_book_is_complete_and_dated_before_the_fill(ran, market):
    folder, _ = ran
    o = pd.read_csv(folder / "orders.csv")
    assert o.groupby("data_until")["sym"].nunique().eq(len(market["sym"])).all()       # one line per market and step, also zeros
    assert o["data_until"].is_monotonic_increasing and o["data_id"].nunique() == o["data_until"].nunique()
    a = paper.Account(folder)
    assert (a.days()["date"].dt.date.astype(str).to_numpy() == o["data_until"].unique()[1:]).all()      # filled one session later


def test_second_step_on_the_same_day_does_nothing(market, tmp_path):
    a = paper.Account(tmp_path / "b", capital=1e8)
    assert a.step(market) is not None
    before = (tmp_path / "b" / "orders.csv").read_bytes()
    assert a.step(market) is None and (tmp_path / "b" / "orders.csv").read_bytes() == before


def test_missed_days_get_no_new_orders(market, tmp_path):
    a, T = paper.Account(tmp_path / "c", capital=1e8), len(market["dates"])
    first = a.step(paper.cut(market, T - 6)).set_index("sym")["order"]
    a.step(market)                                                      # five sessions later: only the first orders were live
    ok = market["ok"][T - 5] == 1
    want = np.where(ok, first.reindex(market["sym"]).to_numpy(), 0.0)
    assert (want != 0).any()
    np.testing.assert_allclose([a.positions()[s] for s in market["sym"]], want)
    assert len(a.days()) == 5


def test_wrong_data_set_is_refused(market, tmp_path):
    a = paper.Account(tmp_path / "d", capital=1e8)
    a.step(paper.cut(market, 700))
    for other in (market | {"dates": market["dates"] + pd.Timedelta(days=1)}, market | {"price": market["price"] * 1.01},
                  market | {"sym": market["sym"][::-1]}):
        with pytest.raises(RuntimeError, match="not the data set"):
            a.step(other)
    one = market | {"price": market["price"].copy()}
    one["price"][690, 0] *= 1.01                                       # a single corrected close is fine
    assert a.check_history(one) == 1


def test_replay_never_overwrites_an_account(market, tmp_path):
    paper.Account(tmp_path / "e")
    with pytest.raises(FileExistsError):
        paper.replay(market, 5, tmp_path / "e")
