"""Topics with a back-test of their own hand their positions to the peek test as well: a rule that looks one day ahead earns only after the date of the junk,
so its returns up to that date look clean and only its positions give it away. Made-up prices."""
import numpy as np
import pandas as pd
import pytest

from src.cme import alpha_lab as lab
from src.cme import hourly_bars
from src.cme.alpha import crypto, funds, margin, option_income

DAYS, CUT = pd.bdate_range("2012-01-02", periods=700), "2014-03-14"


def moves(name: str, columns) -> pd.DataFrame:
    """Daily moves that the junk of a peek test reaches, signs included."""
    x = np.random.default_rng(len(name)).normal(0, 0.01, (len(DAYS), len(columns)))
    return lab._spoil(pd.DataFrame(x, DAYS, columns), name=name, signs=True)


def view(x):
    return np.tanh(100 * x)                                                     # the size of a move counts, not only its sign: half of all signs survive the junk


def funds_run(ahead: int) -> pd.Series:
    r = moves("funds", ["AAA", "BBB"])
    one = pd.DataFrame(1.0, DAYS, r.columns)
    p = {"seen": one > 0, "good_open": one > 0, "night": r / 2, "day": r / 2, "total": r, "side": one * 0.001, "bill": pd.Series(0.0, DAYS)}
    return funds.account(p, view(r.shift(-ahead)))["net"]


def funds_by_day(ahead: int) -> pd.Series:
    r = moves("by day", ["AAA", "BBB"])
    one = pd.DataFrame(1.0, DAYS, r.columns)
    p = {"seen": one > 0, "good_open": one > 0, "night": r / 2, "day": r / 2, "total": r, "side": one * 0.001, "bill": pd.Series(0.0, DAYS)}
    return funds.account(p, one * 0.0, view(r.shift(-ahead)))["net"]


def margin_run(ahead: int) -> pd.Series:
    r = moves("margin", ["A", "B"])
    price = 100 * (1 + r).cumprod()
    d = {"price": price, "chg": price.diff().fillna(0.0), "side": price * 0 + 0.0001, "roll": price * 0}
    return margin.hold(view(r.shift(-ahead)), d)


def spread_run(ahead: int) -> pd.Series:
    r = moves("spread", ["A"])["A"]
    return r * option_income.spread(view(r.shift(-ahead)))


def coin_table() -> pd.DataFrame:
    price = 100 * (1 + moves("coin", ["A"])["A"]).cumprod()
    return pd.DataFrame({"coin": price, "fut": price * 1.01, "back": (price * 1.01).shift(), "change": 0.0, "gap": price.pct_change(), "bill": 0.0})


def ride_run(ahead: int) -> pd.Series:
    d = coin_table()
    return crypto.ride(view(d["fut"].pct_change().shift(-ahead)), d)["net"]


def basis_run(ahead: int) -> pd.Series:
    d = coin_table()
    return crypto.basis(d.assign(gap=d["gap"].shift(-ahead)), 0.0, 0.0)["net"]


def hourly_run(ahead: int) -> pd.Series:
    S, r = len(hourly_bars.SLOTS), moves("hourly", ["A", "B"])
    one = np.ones((len(DAYS), S, 2))
    g = {"ok": one > 0, "unit": np.ones((len(DAYS), 2)), "trade": np.array([True, True]), "r": one * r.to_numpy()[:, None] / S, "roll": one * 0, "cost": one * 1e-5, "days": DAYS}
    wish = np.full(one.shape, np.nan)
    wish[:, S - 1] = view(r.shift(-ahead))
    return hourly_bars.simulate(wish, g)["net"]


@pytest.mark.parametrize("rule", [funds_run, funds_by_day, margin_run, spread_run, ride_run, basis_run, hourly_run])
def test_a_look_one_day_ahead_shows_in_the_positions(rule):
    def found(ahead):
        return lab.peek(lambda end: pd.DataFrame({"x": rule(ahead)}).fillna(0.0), cuts=(CUT,))[CUT]
    honest, liar = found(0), found(1)
    assert not [x for x in honest if "did not reach" not in x]
    assert any(x.startswith("positions in") for x in liar) and "x" not in liar
