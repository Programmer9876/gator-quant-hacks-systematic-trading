"""VIX futures (src/cme/alpha/vix.py) on made-up prices: the right contract is followed, costs and delays bite, nothing looks ahead, and every main
opinion has the right sign in a world whose premium we know. First the rules of group A, then those of group B."""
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


def test_settlement_days():
    """The Wednesday thirty days before the third Friday of the next month: in February 2018 the 14th, not the third Wednesday."""
    for contract, day in ((20180200, "2018-02-14"), (20180300, "2018-03-21"), (20181200, "2018-12-19"), (20190100, "2019-01-16")):
        assert v.settlement(contract) == pd.Timestamp(day)
    n = v.to_expiry(pd.Series([20180200.0, 20180200.0, np.nan, 20180200.0], index=pd.to_datetime(["2018-02-09", "2018-02-12", "2018-02-13", "2018-02-16"])))
    assert n.iloc[[0, 1, 3]].tolist() == [3, 2, 0] and np.isnan(n.iloc[2])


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

# ================================================================================================ group B
OLD = pd.bdate_range("2003-01-01", periods=2300)
COLUMNS = tuple(v.MONTHS.values())


# ------------------------------------------------------------------------------------------------ calendar and rolls
def test_fed_days_reach_to_the_end_of_2026():
    d = pd.to_datetime(v.FED.split())
    assert d.is_monotonic_increasing and d.is_unique and (d.dayofweek < 5).all() and d[0].year == 2007 and d[-1] == pd.Timestamp("2026-12-09")
    assert (d.year.value_counts() >= 7).all()


def test_roll_by_hand():
    x = pd.DataFrame({"CARRY": [9.0, 9.2, 11.0], "PRICE": [10.0, 10.5, 12.0], "FORWARD": [11.0, 11.4, 13.0], "CARRY_CONTRACT": [1, 1, 2],
                      "PRICE_CONTRACT": [2, 2, 3], "FORWARD_CONTRACT": [3, 3, 4]}, index=OLD[:3])
    r = v.one_month(x, "PRICE")
    assert r["chg"].tolist() == pytest.approx([0, 0.5, 12.0 - 11.4]) and r["roll"].tolist() == [0, 1, 0]          # the new contract had a price yesterday
    x.loc[OLD[1], "FORWARD"] = np.nan
    r = v.one_month(x, "PRICE")
    assert r["chg"].tolist() == pytest.approx([0, 0.5, 11.0 - 10.5]) and r["roll"].tolist() == [0, 0, 1]          # it had none: a day longer in the old one


# ------------------------------------------------------------------------------------------------ building blocks
def test_expanding_fit_waits_for_the_answer():
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"x": rng.normal(size=900)}, index=OLD[:900])
    y = 2 + 3 * X["x"]
    b = v.expanding_fit(y, X, 5)
    assert b.iloc[:504].isna().all().all() and np.allclose(b.iloc[504:], [2, 3])
    late = y.copy()
    late.iloc[600:] = -99.0                                                              # answers of day 600 and later are known on day 605 and later
    c = v.expanding_fit(late, X, 5)
    assert np.allclose(c.iloc[504:605], b.iloc[504:605]) and not np.allclose(c.iloc[605], b.iloc[605])
    w = v.expanding_fit(late, X, 5, window=250)
    assert np.allclose(w.iloc[860:], [-99, 0], atol=1e-6)                                # the old answers have left the window


def test_way_back_to_the_mean():
    back = pd.DataFrame({"speed": [0.8], "mean": [20.0]}, index=OLD[:1])
    now = pd.Series([30.0], index=OLD[:1])
    assert [round(float(v.expected(now, back, h).iloc[0]), 6) for h in (0, 21, 42, 2100)] == [30, 28, 26.4, 20]


def test_steady_and_after_spike():
    w = pd.DataFrame({"a": [1.0] * 30 + [1.05] * 5 + [1.2] * 5}, index=OLD[:40])
    assert v.steady(w)["a"].tolist() == [1.0] * 35 + [1.2] * 5
    s = v.after_spike(pd.Series([10.0] * 60 + [20, 19, 17] + [12.0] * 60, index=OLD[:123]))
    assert s.iloc[:62].sum() == 0 and s.iloc[62:83].eq(1).all() and s.iloc[83:].sum() == 0


# ------------------------------------------------------------------------------------------------ within the day
def hours(mid: list[list[float]], near: list[list[float]]) -> pd.DataFrame:
    n = len(mid[0])
    d = pd.DataFrame({"day": np.repeat(OLD[: len(mid)], n), "hour": list(range(17 - n, 17)) * len(mid), "PRICE": np.ravel(mid), "CARRY": np.ravel(near)})
    return d.assign(FORWARD=np.nan, PRICE_CONTRACT=2, CARRY_CONTRACT=1, FORWARD_CONTRACT=3)


def test_two_trades_a_day_by_hand():
    first, second = [15.0] * 8, [16.0, 16.0, 16.5, 16.8, 17.0, 17.1, 17.5, 18.0]         # hours 9 to 16
    d = v.day_trades(hours([first, second], [first, second]), pd.Series(1.0, index=OLD[:2]), side=1.0) / v.DAY_RISK
    assert d["overnight"].tolist() == pytest.approx([0, -(16.0 - 15.0) - 2 * v.SIDE])
    assert d["last_hour"].tolist() == pytest.approx([0, (18.0 - 17.1) - 2 * v.SIDE])   # 17 at 14:00 is a big day: bought at 15:00, sold at 17:00
    small = v.day_trades(hours([first, second], [first, second]), pd.Series(3.0, index=OLD[:2]), side=1.0)
    assert small["last_hour"].eq(0).all()


def test_fast_switch_trades_one_hour_later():
    mid = [15.0, 15.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0]
    near = [x + (h >= 2) for h, x in enumerate(mid)]                                     # the curve turns over at the end of the third hour
    p = v.fast_switch(hours([[15.0] * 8, mid], [[15.0] * 8, near]), pd.Series(1.0, index=OLD[:2])) / v.DAY_RISK
    size = 12 / 252**0.5
    assert p.tolist() == pytest.approx([0, size * (20 - 16) - size * v.SIDE])          # bought at the end of the fourth hour


# ------------------------------------------------------------------------------------------------ the opinions, in a world whose premium we know
LONG = pd.bdate_range("1990-01-01", periods=6200)                                        # the index is older than its futures, as in reality
FIRST, TURN = 3900, 5400                                                                 # first day of the futures; from day TURN on they are cheap


def known_world(junk_after: pd.Timestamp | None = None) -> tuple[dict, dict, pd.Series]:
    """The index returns to 20; the futures stand 3 points above its expected value, from day TURN on as much below it."""
    rng, n = np.random.default_rng(5), len(LONG)
    e, vix = rng.normal(0, 0.9, n), np.full(n, 20.0)
    for t in range(1, n):
        vix[t] = max(20 + 0.985 * (vix[t - 1] - 20) + e[t], 9)
    vix = pd.Series(vix, index=LONG)
    es = pd.Series(1000 * np.exp(np.cumsum(-0.006 * e + rng.normal(0, 0.006, n))), index=LONG)
    days = LONG[FIRST:]
    rich = pd.Series(np.where(np.arange(FIRST, n) < TURN, 3.0, -3.0), index=days)          # more than the doubt about the mean, which is a point after 15 years
    month = pd.PeriodIndex(days, freq="M")
    con = {k: pd.Series([(p + i).year * 10000 + (p + i).month * 100 for p in month], index=days) for i, k in enumerate(COLUMNS, 1)}
    raw = pd.DataFrame({f"{k}_CONTRACT": c for k, c in con.items()}).assign(src="L")
    for k in COLUMNS:
        h = v.to_expiry(con[k])
        raw[k] = 20 + 0.985**h * (vix[days] - 20) + rich * h / 50
    if junk_after is not None:
        junk = pd.Series(np.where(LONG > junk_after, np.exp(rng.normal(0, 0.3, n)), 1.0), index=LONG)
        vix, es = vix * junk, es * junk
        for k in COLUMNS:
            raw[k] *= junk[days]
    legs = {"VXN": "CARRY", "VX": "PRICE", "VXF": "FORWARD", "V2N": "CARRY", "V2X": "PRICE", "V2F": "FORWARD"}
    m = {k: v.one_month(raw, c) for k, c in legs.items()} | {"ES": pd.DataFrame({"price": es, "chg": es.diff().fillna(0), "roll": 0.0})}
    p = {f: pd.DataFrame({k: x[f] for k, x in m.items()}) for f in ("price", "chg")}
    p |= {"ok": p["price"].notna().astype(float), "carry": pd.DataFrame({k: 12 * (raw["CARRY"] - raw["PRICE"]) for k in m}).reindex(LONG)}
    index = {"^VIX": vix, "^VIX3M": 0.6 * vix + 8.5, "^VIX6M": 0.4 * vix + 12.8, "^VIX9D": 1.1 * vix - 2, "^VVIX": 3 * vix + 30, "^SKEW": 120 + vix}
    return {"p": p, "raw": {"VX": raw, "V2X": raw}}, index, rich


def ask(monkeypatch, junk_after=None) -> tuple[dict, pd.Series]:
    w, index, rich = known_world(junk_after)
    monkeypatch.setattr(v, "tables", lambda end: (w["p"], w["raw"]))
    monkeypatch.setattr(v.lab, "yahoo", lambda t, end=None: pd.DataFrame({"close": index[t]}))
    return v.questions("2018-12-31"), rich


def test_dear_insurance_is_sold_and_cheap_insurance_is_bought(monkeypatch):
    q, rich = ask(monkeypatch)
    for k in ("fair", "fair_rich", "fair_near", "excess", "rich_near", *v.NEIGHBOURS):
        x = q[k].dropna()
        dear, cheap = x[rich.reindex(x.index) > 0], x[rich.reindex(x.index) < 0]
        assert dear.mean() < -0.25 and (dear < 0).mean() > 0.6 and cheap.mean() > 0.9 and (cheap > 0).mean() > 0.95, k
    b = pd.DataFrame(v.hedged(q["fair_rich"], q)).dropna()
    assert len(b) > 2100 and (np.sign(b["ES"]) == np.sign(b["VX"]))[b["VX"].abs() > 0.1].all()       # they move against each other: sold together


def test_opinions_do_not_know_the_future(monkeypatch):
    cut = LONG[5700]
    a, b = ask(monkeypatch)[0], ask(monkeypatch, cut)[0]
    names = [*v.QUESTIONS, *v.NEIGHBOURS, "vote", "kinds", "agree", "fair_near", "fair_rich", "excess", "exact", "plain", "rich_near"]
    for k in names:
        pd.testing.assert_series_equal(a[k].loc[:cut], b[k].loc[:cut])
        assert not np.allclose(a[k].loc[cut:].iloc[1:], b[k].loc[cut:].iloc[1:], equal_nan=True), k
    x, y = v.learned(a), v.learned(b)
    pd.testing.assert_series_equal(x.loc[:cut], y.loc[:cut])


# ------------------------------------------------------------------------------------------------ the rows of the file, and the dials of the lab
def file_of(days: pd.DatetimeIndex, close: np.ndarray, hourly: int, stale: int) -> pd.DataFrame:
    """Hourly rows on the first `hourly` days; a 23:00 row every day, on the first `stale` days with the price of the day before."""
    t, p = [], []
    for i, d in enumerate(days):
        for h, x in ([(h, close[i]) for h in (15, 17, 20)] if i < hourly else []) + [(23, close[max(i - (i < stale), 0)])]:
            t.append(d + pd.Timedelta(hours=h)), p.append(x)
    return pd.DataFrame({k: np.array(p) + i for i, k in enumerate(COLUMNS)} | {f"{k}_CONTRACT": 20300100 + 100 * i for i, k in enumerate(COLUMNS)}, index=pd.DatetimeIndex(t))


def test_rows_take_the_last_row_there_is_and_then_the_newer_file(monkeypatch):
    days = pd.bdate_range("2023-06-01", "2024-06-28")
    close = 20 + np.random.default_rng(0).normal(0, 0.3, len(days)).cumsum()
    main, n = file_of(days, close, 100, 100), int((days <= v.HOLDOUT_END).sum())
    newer = file_of(days, close + 50, len(days), 0)                                      # other prices, to see where a row comes from
    monkeypatch.setattr(v, "read_raw", lambda c, path=None: (newer if path else main).copy())
    monkeypatch.setattr(v, "newer_file", lambda c: "newer")
    v.rows.cache_clear()
    a, b = v.rows(v.V2X, "2024-01-31"), v.rows(v.V2X, "2024-06-28")
    v.rows.cache_clear()
    assert a.index.equals(days[days <= "2024-01-31"]) and np.allclose(a["PRICE"].iloc[80:], close[80:len(a)] + 1)      # hours first, then the lone 23:00 rows
    assert b.index.equals(days) and np.allclose(b["PRICE"].iloc[80:n], close[80:n] + 1) and np.allclose(b["PRICE"].iloc[n:], close[n:] + 51)
    pd.testing.assert_frame_equal(a, b.loc[a.index])


def test_a_neighbour_that_leaps_alone_is_no_quote(monkeypatch):
    days = pd.bdate_range("2014-06-02", periods=60)
    m = file_of(days, np.full(60, 15.0) + np.arange(60) * 0.01, 60, 0)
    m.loc[m.index.normalize() == days[30], "CARRY"] = 45.0
    monkeypatch.setattr(v, "read_raw", lambda c, path=None: m.copy())
    v.rows.cache_clear()
    x = v.rows(v.V2X, "2018-12-31")
    v.rows.cache_clear()
    assert np.isnan(x["CARRY"].iloc[30]) and x["CARRY"].notna().sum() >= 58 and x["PRICE"].notna().all()


def test_from_the_switch_day_on_the_rows_are_those_of_the_panel(monkeypatch):
    """The main file goes on with false prices for the near month; the panel has the closes of the newer file."""
    days = pd.bdate_range("2018-09-03", "2018-12-31")
    k, n = days.get_loc(pd.Timestamp(v.SWITCH["VX"])), len(days)
    m = file_of(days, np.full(n, 15.0), n, 0)
    for i, c in enumerate(COLUMNS):
        m[f"{c}_CONTRACT"] = [20181100, 20181200, 20190100][i]
    m.loc[m.index.normalize() > days[k], list(COLUMNS)] = 99.0
    roll, ok = np.zeros((n, 2)), np.ones((n, 2))
    roll[[k, k + 20], 1], ok[k + 3, 1] = 1, 0
    p = {"dates": days, "sym": ["ES", "VX"], "price": np.full((n, 2), 20.0), "carry": np.full((n, 2), 12 * 0.5), "ok": ok, "roll": roll}
    monkeypatch.setattr(v, "read_raw", lambda c, path=None: m.copy())
    monkeypatch.setattr(v, "load_panel", lambda stem: p)
    monkeypatch.setattr(v.lab, "_stem", lambda end: end)
    v.rows.cache_clear()
    x = v.rows(v.VIX, "2018-12-31")
    v.rows.cache_clear()
    assert x.index.equals(days.delete(k + 3)) and x["PRICE"].tolist() == [16.0] * (k + 1) + [20.0] * (n - k - 2)
    late = x.loc[days[k + 1]:]
    assert late["CARRY"].eq(20.5).all() and late["FORWARD"].isna().all()
    first, then = late.loc[:days[k + 20]], late.loc[days[k + 21]:]                          # the roll is made at the end of its day; December to January to February
    assert first["PRICE_CONTRACT"].eq(20190100).all() and first["CARRY_CONTRACT"].eq(20181200).all()
    assert then["PRICE_CONTRACT"].eq(20190200).all() and then["CARRY_CONTRACT"].eq(20190100).all()


def test_borrowed_shares_cost_twice_as_well(monkeypatch, world):
    seen = []
    monkeypatch.setattr(lab, "funds", lambda x, end, borrow: seen.append(borrow) or pd.DataFrame({"net": 0.001}, index=DAYS))
    for cost in (1, 2):
        with lab.stressed(cost=cost):
            v.fund({"VIXY": pd.Series(-0.2, index=DAYS)}, world)
    assert seen == [0.03, 0.06]


def test_the_dials_and_the_look_ahead_test_reach_the_books(monkeypatch, tmp_path):
    from src.cme import engine
    seen = []
    p = {"dates": OLD[:300], "sym": ["ES", "VX"], "ok": np.ones((300, 2))}
    monkeypatch.setattr(v, "load_panel", lambda stem: p)
    monkeypatch.setattr(engine, "write_table", lambda path, x: None)

    def sim(*a, out, **k):
        seen.append(k)
        pd.DataFrame({"net": 0.0}, index=OLD[:300].strftime("%Y%m%d")).to_csv(f"{out}.csv")
    monkeypatch.setattr(engine, "run", sim)
    monkeypatch.setattr(lab, "_decided", [])
    book = {"one": {"VX": pd.Series(1.0, index=OLD[:300]), "ES": pd.Series(0.5, index=OLD[:300]).where(OLD[:300] != OLD[50])}}
    v.simulate(book, "2018-12-31", tmp_path / "panel")
    with lab.stressed(cost=2, delay=1):
        v.simulate(book, "2018-12-31", tmp_path / "panel")
    assert [(k["cost"], k["lag"]) for k in seen] == [(1, 1), (2, 2)]
    assert len(lab._decided) == 2 and np.isnan(lab._decided[0].loc[OLD[50], "VX"])       # a leg without a number: the whole package is out


def test_the_dials_reach_the_trades_within_the_day():
    mid = [15.0, 15.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0]
    b, one = hours([[15.0] * 8, mid, mid], [[15.0] * 8, [x + 1 for x in mid], [x + 1 for x in mid]]), pd.Series(1.0, index=OLD[:3])
    r = {}
    for k in ((1, 0), (2, 0), (1, 1)):
        with lab.stressed(*k):
            r[k] = v.day_trades(b, one, side=1.0) / v.DAY_RISK, v.fast_switch(b, one) / v.DAY_RISK
    trades = r[1, 0][0]["last_hour"].ne(0)
    assert trades.any() and np.allclose((r[1, 0][0] - r[2, 0][0])["last_hour"], 2 * v.SIDE * trades)
    assert r[2, 0][1].sum() < r[1, 0][1].sum() and r[1, 1][0]["last_hour"].iloc[1] == 0 and r[1, 1][1].iloc[1] == 0 != r[1, 0][1].iloc[1]
