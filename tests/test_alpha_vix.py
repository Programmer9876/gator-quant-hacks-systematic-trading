"""VIX futures (src/cme/alpha/vix.py) on made-up prices: the right contract is followed, costs and delays bite, nothing looks ahead."""
import numpy as np
import pandas as pd
import pytest

from src.cme import alpha_lab as lab
from src.cme.alpha import vix as v

DAYS = pd.bdate_range("2011-01-03", periods=1200)


def leg(seed: int, price: float = 20.0, vol: float = 0.5, drift: float = 0.0, contract: bool = False) -> pd.DataFrame:
    chg = np.random.default_rng(seed).normal(drift, vol, len(DAYS))
    d = pd.DataFrame({"price": price, "chg": chg, "roll": 0.0, "ok": True, "side": 0.025, "fee": 0.0025}, index=DAYS)
    return d.assign(contract=[(t + pd.DateOffset(months=2)).strftime("%Y%m00") for t in DAYS]).astype({"contract": float}) if contract else d


@pytest.fixture
def world() -> dict:
    old = pd.bdate_range("1995-01-02", DAYS[-1])
    x, e = np.zeros(len(old)), np.random.default_rng(5).normal(0, 0.05, len(old))
    for t in range(1, len(old)):
        x[t] = 0.98 * x[t - 1] + e[t]
    return {"end": str(DAYS[-1].date()), "days": DAYS, "legs": {"vx_mid": leg(1, contract=True), "es": leg(2, 2000.0, 15.0)}, "vix_all": pd.Series(20 * np.exp(x), index=old),
            "spx_all": pd.Series(1000 * np.exp(np.cumsum(np.random.default_rng(6).normal(0, 0.01, len(old)))), index=old)}


def test_the_curve_follows_one_contract_through_a_roll():
    days = pd.bdate_range("2015-01-05", periods=4)
    x = pd.DataFrame({"CARRY": [15.0, 16.0, 18.0, 18.5], "CARRY_CONTRACT": [20150200, 20150200, 20150300, 20150300],
                      "PRICE": [16.0, 17.0, 19.0, 19.2], "PRICE_CONTRACT": [20150300, 20150300, 20150400, 20150400],
                      "FORWARD": [17.0, 18.5, 20.0, 20.5], "FORWARD_CONTRACT": [20150400, 20150400, 20150500, 20150500]}, index=days)
    c = v.curve(x, days)
    assert c["chg"]["mid"].round(6).tolist() == [0.0, 1.0, 1.0, 0.2]            # third day: the March contract went from 17 to 18, shown as near by then
    assert c["roll"]["mid"].tolist() == [0.0, 0.0, 1.0, 0.0]
    assert c["chg"]["near"].tolist() == [0.0, 1.0, 0.0, 0.5]                    # February is not quoted any more: no invented profit


def test_a_position_trades_one_session_late_and_pays(world):
    want = pd.Series(1.0, index=DAYS)
    r = v.trade({"vx_mid": want}, world)
    chg = world["legs"]["vx_mid"]["chg"]
    assert abs(r.iloc[200:].corr(chg.iloc[200:]) - 1) < 0.02 and 0.08 < r.std() * 252**0.5 < 0.12
    seer = np.sign(chg)                                                         # knows today's move only: worth nothing tomorrow
    cheat = np.sign(chg.shift(-2)).fillna(0.0)                                  # knows the day it is held: must earn a lot, so the timing is as described
    assert v.trade({"vx_mid": seer}, world).mean() < 0 < v.trade({"vx_mid": cheat}, world).mean()
    with lab.stressed(delay=1):
        assert v.trade({"vx_mid": cheat}, world).mean() < 0


def test_double_cost_costs_twice(world):
    x = {"vx_mid": pd.Series(np.where(np.arange(len(DAYS)) // 5 % 2, 1.0, -1.0), index=DAYS)}
    r = {}
    for k in (0, 1, 2):
        with lab.stressed(cost=k):
            r[k] = v.trade(x, world)
    paid = (r[0] - r[1]).sum()
    assert paid > 0 and abs((r[0] - r[2]).sum() - 2 * paid) < 1e-9


def test_a_roll_is_paid_for(world):
    a = v.trade({"vx_mid": pd.Series(1.0, index=DAYS)}, world)
    world["legs"]["vx_mid"].loc[DAYS[::21], "roll"] = 1.0
    b = v.trade({"vx_mid": pd.Series(1.0, index=DAYS)}, world)
    assert b.sum() < a.sum() and np.allclose(a[~np.isin(DAYS, DAYS[::21])], b[~np.isin(DAYS, DAYS[::21])])


def test_no_trade_without_a_quote(world):
    want = pd.Series(np.where(DAYS < DAYS[600], 1.0, 0.0), index=DAYS)
    world["legs"]["vx_mid"].loc[DAYS[600:620], "ok"] = False
    r = v.trade({"vx_mid": want}, world)
    assert (r.iloc[602:620] != 0).all() and (r.iloc[622:] == 0).all()           # stuck until there is a price again


@pytest.mark.parametrize("f", [v.expected_vix, v.expected_har])
def test_forecasts_do_not_know_the_future(world, f):
    a = f(world)
    cut = DAYS[700]
    z = {**world, "vix_all": world["vix_all"].where(world["vix_all"].index <= cut, 77.0), "spx_all": world["spx_all"] * np.where(world["spx_all"].index <= cut, 1.0, 3.0)}
    b = f(z)
    assert np.allclose(a.loc[:cut], b.loc[:cut], equal_nan=True) and not np.allclose(a.loc[cut:].iloc[1:], b.loc[cut:].iloc[1:])


def test_the_forecast_pulls_towards_the_average(world):
    e, now = v.expected_vix(world), world["vix_all"].reindex(DAYS)
    high, low = now > 27, now < 15
    assert (e[high] < now[high]).all() and (e[low] > now[low]).all()


def test_expiry_is_the_third_wednesday():
    c = pd.Series([20180200.0, np.nan], index=pd.to_datetime(["2018-02-05", "2018-02-06"]))
    n = v.to_expiry(c)
    assert n.iloc[0] == np.busday_count("2018-02-05", "2018-02-21") and np.isnan(n.iloc[1])


def test_the_switch_enters_and_leaves_where_it_says():
    r = pd.Series([0.0, -0.11, -0.07, -0.04, 0.08, 0.12, 0.06, np.nan, 0.06])
    assert v.switch(r).fillna(9).tolist() == [0, -1, -1, 0, 0, 1, 1, 9, 0]


def test_the_hedge_takes_out_the_stock_market(world):
    L = world["legs"]
    L["vx_mid"]["chg"] = -0.03 * L["es"]["chg"] + 0.1 * L["vx_mid"]["chg"]
    p = v.outright(pd.Series(1.0, index=DAYS), world)
    ratio = (p["es"] / p["vx_mid"]).iloc[200:]
    assert abs(ratio.mean() - 0.03) < 0.003


def test_the_locked_years_stay_locked(monkeypatch):
    monkeypatch.delenv("CME_HOLDOUT", raising=False)
    with pytest.raises(PermissionError):
        v.run("2019-06-28")


def test_the_limit_cuts_what_a_crash_would_take():
    x, px = np.array([[-0.02, -0.0001], [-0.001, 0.0], [0.02, 0.0002]]), np.array([[15.0, 2500.0]] * 3)
    loss = v.crash(x, px)
    assert loss == pytest.approx([0.30, 0.015, -0.30 + 0.025])          # short 30% of the capital; a small short; long volatility and stocks
    assert v.crash(x[:, :1], px[:, :1]) == pytest.approx([0.30, 0.015, -0.30])
