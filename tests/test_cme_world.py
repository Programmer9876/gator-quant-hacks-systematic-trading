"""
test_cme_world.py -- the list of futures outside CME (src/cme/world.py): its own rules, the contract terms, and the check of the dates on made-up files.
Run:  python -m pytest tests/test_cme_world.py -q
"""
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from src.cme import world
from src.cme.universe import BY_SYM, CLASSES, UNIVERSE
from tests.test_cme_data import HEAD, NONE, row

# value of the smallest step in local money, from the contract specifications of the exchanges (DAX, Topix, Nikkei: the small contract)
STEP = {"GILT": 10, "BUND": 10, "BOBL": 10, "SHATZ": 5, "BTP": 10, "BTP3": 10, "OAT": 10, "EURIBOR": 12.5, "CGB": 10, "CGF": 10, "JGB": 10000,
        "FTSE": 5, "DAX": 2.5, "CAC": 5, "AEX": 10, "IBEX": 50, "SMI": 10, "ESTX": 10, "STXE": 5, "HSI": 50, "SIMSCI": 5, "TOPIX": 250, "NIKKEI": 500, "KOSPI": 12500,
        "A50": 1, "BRENT": 10, "GASOIL": 25, "SUGAR": 11.2, "WSUGAR": 5, "COTTON": 5, "COCOA": 10, "LCOCOA": 10, "COFFEE": 18.75, "ROBUSTA": 10, "CANOLA": 2, "EWHEAT": 12.5}
CURRENCY = {"GBP": "GILT FTSE LCOCOA", "JPY": "JGB TOPIX NIKKEI", "CHF": "SMI", "CAD": "CGB CGF CANOLA", "HKD": "HSI", "SGD": "SIMSCI", "KRW": "KOSPI",
            "USD": "A50 BRENT GASOIL SUGAR WSUGAR COTTON COCOA COFFEE ROBUSTA"}


def test_the_list_keeps_its_own_rules():
    syms = [c.sym for c in world.WORLD]
    assert len(set(syms)) == len(syms) == 36 and len({c.pst for c in world.WORLD}) == 36
    assert not set(syms) & set(BY_SYM) and not {c.pst for c in world.WORLD} & {c.pst for c in UNIVERSE}
    groups = Counter(c.cls for c in world.WORLD)
    assert set(groups) <= set(CLASSES) and min(groups.values()) >= 2
    assert len(world.SETS["both"]) == len({c.sym for c in world.SETS["both"]})


def test_contract_terms():
    money = {s: m for m, names in CURRENCY.items() for s in names.split()}
    assert set(STEP) == {c.sym for c in world.WORLD}
    for c in world.WORLD:
        assert c.mult * c.tick == pytest.approx(STEP[c.sym] * world.MONEY[money.get(c.sym, "EUR")]), c.sym
        assert 2.5 <= c.fee <= 24.0, c.sym


def test_later_years_are_locked(monkeypatch):
    monkeypatch.delenv("CME_HOLDOUT", raising=False)
    with pytest.raises(PermissionError):
        world.build("world", "2019-06-28")


@pytest.mark.parametrize("late", [0, 1])
def test_a_file_with_yesterdays_prices_under_todays_date_is_noticed(tmp_path, monkeypatch, late):
    """Hong Kong follows the American day before. In a file that is one day late it seems to follow the one two days before."""
    folder = tmp_path / "data" / "futures"
    for d in ("multiple_prices_csv", "csvconfig"):
        (folder / d).mkdir(parents=True)
    (folder / "csvconfig" / "spreadcosts.csv").write_text("Instrument,SpreadCost\nHANG,1.5\n")
    monkeypatch.setenv("CME_PST_DIR", str(tmp_path))
    rng, days = np.random.default_rng(3), pd.bdate_range("2012-01-02", periods=700)
    us = rng.normal(0, 10, 700)
    asia = np.r_[0.0, us[:-1]] * 0.7 + rng.normal(0, 7, 700)
    hsi = next(c for c in world.WORLD if c.sym == "HSI")
    for pst, level, moves in ((BY_SYM["ES"].pst, 2000, us), (hsi.pst, 20000, np.roll(asia, late) * 10)):
        rows = [row(d, 23, p, 20180300, carry=NONE) for d, p in zip(days, level + np.cumsum(moves))]
        pd.DataFrame(rows, columns=HEAD).to_csv(folder / "multiple_prices_csv" / f"{pst}.csv", index=False)
    monkeypatch.setattr(world, "WORLD", [hsi])
    monkeypatch.setattr(world, "PARTNER", {"EQUITY": "ES"})
    x = world.audit(workers=1).loc["HSI"]
    same, one, two = x["US same day"], x["one before"], x["two before"]
    assert (two if late else one) > 0.5 and abs(one if late else two) < 0.2 and abs(same) < 0.2
    assert x["days"] == round(700 / np.busday_count("2012-01-02", "2018-12-31"), 2) and x["round trip %"] == pytest.approx(100 * 2 * (1.5 + hsi.fee / hsi.mult) / 99.0, rel=0.15)
