"""Discounts of closed-end funds on made-up prices and asset values whose truth is known."""
import json

import numpy as np
import pandas as pd
import pytest

from src.cme.alpha import discounts as D
from src.cme.alpha import events as E
from src.cme.alpha import funds as F


def world(n=2200, seed=0, pull=0.02, spread=0.03, kinds=D.GROUPS, start="2003-01-06"):
    """Assets wander; the discount of every fund wanders round -5% and comes back by `pull` a day. Dividends once a month, in price and value alike."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, periods=n)
    index = ["IEF", "MUB", "HYG", "SPY", "IWM", *sorted(set(F.CLOSED_COUNTRY.values()))]
    x = [t for g in kinds for t in D.GROUPS[g][:15]]
    names = index + x
    r = pd.DataFrame(rng.normal(0, 0.003, (n, len(names))), days, names)
    nav = 20 * np.exp(r[x].cumsum())
    gap = np.zeros((n, len(x)))
    kick = rng.normal(0, spread * (2 * pull) ** 0.5, gap.shape)
    for i in range(1, n):
        gap[i] = gap[i - 1] * (1 - pull) + kick[i]
    gap = pd.DataFrame(gap - 0.05, days, x)
    close = pd.concat([50 * np.exp(r[index].cumsum()), nav * np.exp(gap)], axis=1)
    div = pd.DataFrame(0.0, days, names)
    ones = pd.DataFrame(1.0, days, names)
    total = (close / close.shift() - 1).fillna(0.0)
    return {"close": close, "seen": ones > 0, "good_open": ones > 0, "night": total, "day": total * 0, "total": total, "div": div, "side": ones * 0.001, "money": ones * 1e6,
            "bill": pd.Series(0.0, days), "nav": nav, "gap": gap}


def test_the_widest_discounts_are_bought_and_earn_more_than_their_assets():
    p = world()
    w = D.pick(p, "muni", "group")
    day, x = w.index[600], D.members(p, "muni")
    assert set(w.loc[day].nlargest(5).index) == set(p["gap"].loc[day, x].nsmallest(5).index) and np.isclose(w.loc[day].sum(), 1)
    for how in ("own", "group"):
        table = F.every(D.cover(p, D.pick(p, "muni", how), "muni"), 20)
        q = D.parts(p, table).iloc[300:].mean() * 252
        assert q["discount"] > 0.03 and abs(q["price"] - q["assets"] - q["discount"]) < 1e-12
    q = D.parts(p, F.every(D.pick(p, "muni", "all"), 20)).iloc[300:].mean() * 252
    assert abs(q["discount"]) < 0.02
    calm = world(pull=1e-9, spread=0.0)                                            # without a way back nothing is earned
    assert abs(D.parts(calm, F.every(D.pick(calm, "muni", "group"), 20))["discount"].sum()) < 1e-6


def test_parts_hold_what_the_account_holds():
    p = world(600)
    w = F.every(D.pick(p, "stock", "group"), 20)
    assert np.allclose(D.parts(p, w)["price"], F.account(p, w)["gross"])


def test_no_design_knows_the_future():
    p, cut = world(1500, seed=3), 1100
    q = {k: v.copy() for k, v in p.items()}
    rng = np.random.default_rng(9)
    for k in ("close", "total", "nav", "gap"):
        q[k].iloc[cut:] *= rng.normal(-1 if k != "close" else 3, 0.2, q[k].iloc[cut:].shape)
    a, b = {**D.designs(p), **D.second(p)}, {**D.designs(q), **D.second(q)}
    assert len(a) == 29
    for name in a:
        for u, v in zip(a[name], b[name]):
            pd.testing.assert_frame_equal(u.iloc[:cut], v.iloc[:cut])
        assert any(u.iloc[:cut].fillna(0).abs().sum().sum() > 0 for u in a[name]), name


def test_only_the_index_fund_is_sold():
    p = world(1500, seed=4)
    for name, tables in D.designs(p).items():
        for w in tables:
            assert (w.reindex(columns=[t for t in w if t in D.FUNDS]).fillna(0.0) >= 0).all().all(), name


def test_hedge_changes_to_the_municipal_fund_when_it_is_old_enough():
    p = world(900, seed=5)
    p["seen"].loc[p["seen"].index[:500], "MUB"] = False
    w = D.cover(p, D.pick(p, "muni", "all"), "muni")
    assert w["MUB"].iloc[:629].eq(0).all() and w["IEF"].iloc[629:].eq(0).all()
    assert w.iloc[:129].eq(0).all().all()


def test_january_by_discount_changes_the_funds_and_nothing_else():
    p = world(2200, seed=6)
    x = D.members(p, "muni")
    z = D.own(p["gap"][x])
    a, b = D.january(p, x, z), F.january(p, x, "IEF")
    assert a.index[a.notna().any(axis=1)].equals(b.index[b.notna().any(axis=1)])
    first = b.index[(b[x].sum(axis=1) > 0)]
    assert len(first) >= 5
    for d in first:
        chosen = set(a.columns[a.loc[d] > 0]) & set(x)
        assert chosen == set(z.loc[d].nsmallest(len(chosen)).index) and np.isclose(a.loc[d, x].sum(), 1)
    s = D.seasons(p, "muni")
    assert len(s) >= 5 and np.allclose(s["price"], s["assets"] + s["discount"])


def test_mood_is_high_when_discounts_are_wide():
    p = world(700, seed=7)
    p["gap"].iloc[650:] -= 0.3
    m = D.mood(p, ["muni"])
    assert m.iloc[660] == 2 and D.against(p, m, "MUB", "IEF")["MUB"].iloc[650:].max() == 2


def test_a_wrong_value_of_one_day_does_not_count_as_a_return():
    p = world(500, seed=8, kinds=["muni"])
    before = D.assets(p)
    t = p["nav"].columns[0]
    p["nav"].iloc[300, 0] *= 1.25
    after = D.assets(p)
    assert before[t].abs().max() < 0.02 and after[t].abs().max() < 0.02


def test_reading_asset_values(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "folder", lambda: tmp_path)
    days = pd.to_datetime(["2018-12-28 14:30", "2018-12-31 14:30", "2019-01-02 14:30"], utc=True)
    r = {"meta": {"exchangeTimezoneName": "America/New_York"}, "timestamp": [int(d.timestamp()) for d in days], "indicators": {"quote": [{"close": [10.0, 11.0, 12.0]}]}}
    (tmp_path / "XNUVX.json").write_text(json.dumps({"chart": {"result": [r]}}))
    v = D.asset_value("NUV")
    assert list(v) == [10, 11] and v.index[-1] == pd.Timestamp("2018-12-31")
    with pytest.raises(PermissionError):
        D.run("2019-06-28")
    with pytest.raises(FileNotFoundError):
        D.asset_value("NEA")


def test_no_funds_in_autumn():
    p = world(1500, seed=10)
    for w in D.second(p)["own_no_autumn"]:
        held = w.ffill().fillna(0.0).abs().sum(axis=1)
        at = held.index.month * 100 + held.index.day
        assert held[(at >= 901) & (at <= 1214)].eq(0).all() and held[(at > 1215) & (held.index.year > 2004)].gt(0).all()


def test_a_season_counts_only_funds_with_asset_values():
    p = world(2200, seed=11)
    x = D.members(p, "muni")
    p["nav"].loc[:"2006-06-30", x] = np.nan
    s = D.seasons(p, "muni", True)
    assert s.index[0] == 2008                                                      # a year of asset values first


def test_january_goes_on_when_the_asset_values_have_ended():
    """The files with asset values end with 2018. The candidate needs only the list of the funds; without this it would never trade in the locked years."""
    p = world(1300, seed=12, start="2016-01-04", kinds=["muni", "taxable"])
    x = D.members(p, "muni")
    p["nav"].loc["2019-01-01":] = np.nan
    p["nav"].loc["2018-06-01":, x[0]] = np.nan                                      # this fund had lost its values before
    for w, g in zip(D.second(p)["january_all"], ("muni", "taxable")):
        for day in ("2017-12-15", "2018-12-17", "2019-12-16"):
            assert (w.loc[day, D.members(p, g)] > 0).sum() == 15 - (g == "muni" and day > "2018-06"), day
    assert D.valued({**p, "seen": p["seen"].loc[:"2018-12-31"], "nav": p["nav"].loc[:"2018-12-31"]}, x)["seen"].equals(D.valued(p, x)["seen"].loc[:"2018-12-31"])


def test_asset_values_beside_the_prices_are_found(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "folder", lambda: tmp_path / "nav")
    (tmp_path / "XNUVX.json").write_text("beside")
    assert D.file_of("NUV") == tmp_path / "XNUVX.json" and D.file_of("NEA") == tmp_path / "nav" / "XNEAX.json"
    (tmp_path / "nav").mkdir()
    (tmp_path / "nav" / "XNUVX.json").write_text("own")
    assert D.file_of("NUV") == tmp_path / "nav" / "XNUVX.json"


def test_the_january_trade_in_closed_end_funds_has_one_line_in_the_book():
    """Three topics found it. Beside it only the book of the calendar rules and the partnerships of tax_selling.py may stand for election."""
    assert list(D.CANDIDATES) == ["january_all"] and not F.CANDIDATES and not E.CANDIDATES


def answer(symbol: str, days: pd.DatetimeIndex, close, **chart) -> str:
    stamp = [int(d.timestamp()) + 14 * 3600 for d in days]
    quote = {"close": [float(v) for v in close], "volume": [1000] * len(days)} | {k: [float(v) for v in close] for k in ("open", "high", "low")}
    return json.dumps({"chart": {"result": [{"meta": {"exchangeTimezoneName": "America/New_York"}, "timestamp": stamp, "indicators": {"quote": [quote]}} | chart], "error": None}})


@pytest.fixture
def years_after_2018(tmp_path, monkeypatch):
    """Made-up prices of 14 municipal and 14 taxable funds to 2021, on disk; their asset values as Yahoo would send them, also later ones. -> the days Yahoo was asked for."""
    from src.cme import holdout, yahoo
    days, rng = pd.bdate_range("2012-01-02", "2021-12-31"), np.random.default_rng(4)
    names = [*D.GROUPS["muni"][:14], *D.GROUPS["taxable"][:14]]
    monkeypatch.setenv("CME_YAHOO_RAW", str(tmp_path))
    monkeypatch.setattr(D, "FUNDS", names)
    monkeypatch.setattr(D.time, "sleep", lambda s: None)
    monkeypatch.setattr(holdout, "FOLDER", tmp_path / "holdout")
    price = {t: 20 * np.exp(np.cumsum(rng.normal(0, 0.004, len(days)))) for t in [*names, "IEF", "MUB", "HYG", "SPY", "IWM", "EWW", "_IRX"]}
    for t, p in price.items():
        (tmp_path / f"{t}.json").write_text(answer(t, days, p if t != "_IRX" else np.full(len(days), 1.0)))
    asked, split = [], {names[0]: "2020-06-15"}

    def get(url):
        name, stop = url.split("/chart/")[1].split("?")[0], pd.Timestamp(int(url.split("period2=")[1].split("&")[0]), unit="s")
        asked.append(stop.strftime("%Y-%m-%d"))
        t = next(t for t in names if D.symbol(t) == name)
        v = np.where(days < split.get(t, "1900"), 1, 0.5) * 2 * price[t] * 1.05 if t in split else price[t] * 1.05          # the value of a share before the split is not changed afterwards
        there = days < stop
        return answer(name, days[there], v[there]).encode()
    monkeypatch.setattr(yahoo, "_get", get)
    f = tmp_path / f"{names[0]}.json"
    a = json.loads(f.read_text())
    a["chart"]["result"][0]["events"] = {"splits": {"x": {"date": int(pd.Timestamp(split[names[0]]).timestamp()) + 14 * 3600, "numerator": 2, "denominator": 1}}}
    f.write_text(json.dumps(a))
    return asked, names


def test_the_january_rule_goes_on_in_the_locked_years(years_after_2018, monkeypatch):
    asked, names = years_after_2018
    monkeypatch.delenv("CME_HOLDOUT", raising=False)
    assert D.behind("2018-12-31") == [D.symbol(t) for t in names]                  # never asked for
    assert D.fetch() == [] and set(asked) == {"2018-12-31"} and D.behind("2018-12-31") == []
    with pytest.raises(PermissionError):
        D.fetch("2021-12-31")
    assert set(asked) == {"2018-12-31"}                                              # not one question about the locked years
    january = lambda end: sum(F.sized(p, w) for p in [D.table(end)] for w in D.second(p)["january_all"])      # noqa: E731
    old = january("2018-12-31")
    monkeypatch.setenv("CME_HOLDOUT", "1")
    monkeypatch.setenv("CME_BOOK", "main")
    assert len(D.behind("2021-12-31")) == len(names)
    assert D.fetch("2021-12-31") == [] and D.behind("2021-12-31") == [] and max(asked) == "2021-12-31"
    new = january("2021-12-31")
    assert np.allclose(old.iloc[:-1], new.loc[:"2018-12-31"].iloc[:-1], atol=1e-13)
    assert all((new.loc[f"{y}-01"] != 0).sum() > 10 for y in range(2016, 2022))      # the first size needs two seasons
    # A split in 2020 is in the old prices, not in the old values: the discount is the same 5% on both sides of it.
    gap = D.table("2021-12-31")["gap"][names[0]].dropna()
    assert np.allclose(gap, -np.log(1.05), atol=1e-6)


def test_an_empty_answer_does_not_take_the_place_of_asset_values(years_after_2018, monkeypatch):
    from src.cme import yahoo
    _, names = years_after_2018
    D.fetch()
    monkeypatch.setenv("CME_HOLDOUT", "1")
    monkeypatch.setenv("CME_BOOK", "main")
    monkeypatch.setattr(yahoo, "_get", lambda url: b'{"chart": {"result": null, "error": {"code": "Not Found"}}}')
    assert D.fetch("2021-12-31") == [] and len(D.behind("2021-12-31")) == len(names) and len(D.asset_value(names[1])) > 1000
