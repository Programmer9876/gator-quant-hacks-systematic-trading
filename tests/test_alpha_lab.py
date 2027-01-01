"""The yardstick for new ideas (src/cme/alpha_lab.py) on made-up numbers: it finds what is there, and nothing where nothing is."""
import numpy as np
import pandas as pd
import pytest

from src.cme import alpha_lab as lab
from src.cme.data import DEV_END

DAYS = pd.bdate_range("2000-01-03", periods=3000)


def noise(k: int, seed: int = 0) -> pd.DataFrame:
    return pd.DataFrame(np.random.default_rng(seed).normal(0, 0.006, (len(DAYS), k)), index=DAYS)


@pytest.fixture
def base() -> pd.DataFrame:
    return noise(len(lab.KNOWN), 99).set_axis(lab.KNOWN, axis=1)


def test_judge_separates_new_from_known(base):
    x = pd.DataFrame({"new": noise(1, 1)[0] + 0.0004, "old": base["stocks"] + 0.0004 * 0 + 0.2 * noise(1, 2)[0], "nothing": noise(1, 3)[0] - noise(1, 3)[0].mean()})
    d = lab.judge(x, base=base)
    assert d.index[0] == "new" and d.loc["new", "t"] > 2.5 and d.loc["new", "p_luck"] < 0.05
    assert abs(d.loc["old", "stocks"] - 0.98) < 0.02 and abs(d.loc["old", "t"]) < 2.5
    assert d.loc["nothing", "p_luck"] > 0.2
    assert abs(d.loc["new", "sharpe"] - x["new"].mean() / x["new"].std() * 252**0.5) < 1e-12


def test_more_tries_make_luck_more_likely(base):
    x = noise(3, 5) + 0.0002
    few, many = lab.judge(x, base=base)["p_luck"], lab.judge(x, tried=300, base=base)["p_luck"]
    assert (many >= few).all() and many.min() > few.min()


def test_copies_of_the_winner_do_not_hide_the_other_tries(base):
    """Twelve near-copies of the best of 120 independent tries are one try, not twelve: the other 119 must count in full."""
    one = noise(1, 6)[0]
    one = one - one.mean() + 2.6 * one.std() / len(one) ** 0.5                     # t = 2.6: the best of 120 without an edge is better in 43% of cases
    x = pd.concat([one + 0.02 * noise(1, 50 + k)[0] for k in range(12)], axis=1).set_axis(range(12), axis=1)
    alone, many = lab.judge(x, base=base)["p_luck"].min(), lab.judge(x, tried=120, base=base)["p_luck"].min()
    assert alone < 0.03 and 0.25 < many < 0.65


def test_luck_is_honest():
    """Among columns without any edge the best one looks significant in about one of twenty cases, not more."""
    hits = [lab.luck(noise(8, 1000 + i).iloc[:600], draws=200, seed=i).min() < 0.05 for i in range(60)]
    assert sum(hits) <= 9                       # 3 expected; more than 9 has a chance of 0.1%


def test_steady_losers_do_not_make_a_good_one_look_like_luck():
    """Variants whose bad days come in rows have wide draws of their own; they say nothing about the others."""
    x = noise(1, 31).iloc[:2000] + 0.0007
    x.columns = ["good"]
    runs = np.sign(noise(6, 32).iloc[:2000:20]).loc[lambda d: d.index.repeat(20)].to_numpy()[:2000]
    bad = pd.DataFrame(runs * 0.006 - 0.004, index=x.index).add_prefix("bad") + noise(6, 33).iloc[:2000].to_numpy() * 0.1
    alone, together = lab.luck(x, draws=1000)["good"], lab.luck(x.join(bad), draws=1000)["good"]
    assert alone < 0.01 and together < 0.05


def test_luck_is_honest_when_days_hang_together():
    hits = []
    for i in range(60):
        x = noise(8, 2000 + i).iloc[:600]
        hits.append(lab.luck(x + 0.5 * x.shift(1).fillna(0) + 0.3 * x.shift(2).fillna(0), draws=200, seed=i).min() < 0.05)
    assert sum(hits) <= 9


def test_years_before_the_yardstick_do_not_count_as_one_day(base):
    days = pd.bdate_range("1985-01-01", DAYS[-1])
    x = pd.Series(np.random.default_rng(5).normal(0.0004, 0.006, len(days)), index=days)
    a, b = lab.judge(x.to_frame("x"), base=base), lab.judge(x.loc[DAYS[0]:].to_frame("x"), base=base)
    assert a.equals(b) and a.loc["x", "vol"] < 0.11


def test_late_starter_is_judged_on_its_own_life(base):
    x = (noise(1, 8)[0] + 0.0005).where(DAYS >= "2006-01-02", 0.0)
    d = lab.judge(x.to_frame("late"), base=base)
    assert d.loc["late", "from"] == pd.Timestamp("2006-01-02").date() and d.loc["late", "sharpe"] > 1


def test_target_volatility_uses_the_past_only():
    r = noise(1, 4)[0] * np.linspace(1, 3, len(DAYS))
    a, b = lab.target_volatility(r), lab.target_volatility(pd.concat([r.iloc[:2000], r.iloc[2000:] * 50]))
    assert a.iloc[:2000].equals(b.iloc[:2000]) and abs(a.std() * 252**0.5 - 0.10) < 0.02


def test_calm_years_do_not_blow_up_the_size():
    """Ten calm years, then the first wild day: the position must not be larger than the whole history allows."""
    r = noise(1, 4)[0].where(DAYS < "2002", noise(1, 5)[0] * 0.1)
    size = (lab.target_volatility(r) / r).iloc[-1]
    assert size < 1.05 * 0.10 / 252**0.5 / (r**2).mean() ** 0.5


@pytest.mark.parametrize("share", [0.002, 0.01, 0.05])
def test_a_rule_that_rarely_trades_does_not_blow_up(share):
    """A few small trades say little about the size of the next one: no day may cost more than three usual days of 10% volatility would."""
    for seed in range(10):
        rng = np.random.default_rng(seed)
        r = pd.Series(np.where(rng.random(len(DAYS)) < share, rng.normal(0, 0.006, len(DAYS)), 0.0), index=DAYS)
        x = lab.target_volatility(r[r.ne(0).cumsum() > 0])
        assert x.fillna(0.0).abs().max() < 3 * 5 * 0.10 / 252**0.5


def test_rounding_rests_are_no_days_with_a_profit():
    """An idle option account earns 1e-16 a day. Forty such days once set the size of the first trade: 48,000,000,000 times the capital."""
    r = noise(1, 4)[0]
    r.iloc[:100] = 0.0
    dusty = r.copy()
    dusty.iloc[:100] = np.random.default_rng(1).choice([-1e-16, 1e-16], 100)
    a, b = lab.target_volatility(r), lab.target_volatility(dusty)
    assert b.iloc[:139].isna().equals(a.iloc[:139].isna()) and np.allclose(a.iloc[100:], b.iloc[100:], equal_nan=True) and b.abs().max() < 0.1


def test_one_tiny_day_does_not_set_the_size():
    r = noise(1, 4)[0]
    r.iloc[:100] = 0.0
    r.iloc[0] = 1e-6
    assert lab.target_volatility(r).abs().max() < 0.05


def test_no_day_of_profit_or_loss_is_lost(base):
    """A coin trades on Saturdays, the calendar of the known does not: the losses of the weekend count on Monday."""
    days = pd.date_range(DAYS[0], DAYS[-1])
    x = pd.Series(np.random.default_rng(3).normal(0.0008, 0.006, len(days)), index=days)
    x[days.dayofweek > 4] -= 0.004
    d = lab.judge(x.to_frame("coin"), base=base)
    y = x.groupby(DAYS.searchsorted(x.index)).sum()
    assert d.loc["coin", "sharpe"] == pytest.approx(y.mean() / y.std() * 252**0.5) and d.loc["coin", "sharpe"] < 0


def test_a_table_of_newcomers_has_an_empty_verdict(base):
    assert lab.judge(noise(2, 1).iloc[:200], base=base).empty


# ------------------------------------------------------------------------------------------------ funds and peeking, on made-up quotes
@pytest.fixture
def market(monkeypatch):
    """Two funds and a bill rate of 3.6% a year. A pays a dividend of 1 on day 10 and splits 2 for 1 on day 20."""
    d = pd.DataFrame({k: 10.0 + 0.1 * np.sin(np.arange(len(DAYS))) for k in ("open", "high", "low", "close")}, index=DAYS)
    a = d.assign(dividend=0.0, split=1.0)
    a.iloc[10, a.columns.get_loc("dividend")] = 1.0
    a.iloc[20, a.columns.get_loc("split")] = 2.0
    quotes = {"A": a, "B": d.assign(dividend=0.0, split=1.0), "^IRX": d.assign(open=3.6, high=3.6, low=3.6, close=3.6, dividend=0.0, split=1.0)}
    monkeypatch.setattr("src.cme.option_data.daily", lambda t: quotes[t])
    return quotes


def test_funds_by_hand(market):
    w = pd.DataFrame({"A": [1.0, np.nan]}, index=DAYS[[4, 5]]).dropna()
    f = lab.funds(w)
    c = market["A"]["close"]
    assert (f["gross"].iloc[:6] == 0).all() and f["cost"].iloc[:5].sum() == 0
    # Decided at the close of day 4, bought at the close of day 5: one cent on a quote of twice the later price (the split is still to come).
    assert f["cost"].iloc[5] == pytest.approx(max(0.01 / (c.iloc[5] * 2), 0.0002)) and f["cost"].iloc[6:].sum() == pytest.approx(0, abs=1e-15)
    nights = (DAYS[10] - DAYS[9]).days
    assert f["gross"].iloc[10] == pytest.approx((c.iloc[10] + 1) / c.iloc[9] - 1 - 0.036 * nights / 360)
    assert f["gross"].iloc[20] == pytest.approx(c.iloc[20] / c.iloc[19] - 1 - 0.036 * (DAYS[20] - DAYS[19]).days / 360)      # Yahoo's prices are after splits
    assert lab.funds(w, end=str(DAYS[15].date()))["cost"].iloc[5] == f["cost"].iloc[5]      # a table that ends before the split knows the true quote, too
    short = lab.funds(-w, borrow=0.02)
    assert short["gross"].iloc[10] == pytest.approx(-f["gross"].iloc[10] - 0.02 / 252)
    with lab.stressed(cost=2):                                                   # at double cost the borrowed shares are twice as dear as well
        twice = lab.funds(-w, borrow=0.02)
    assert twice["gross"].iloc[10] == pytest.approx(-f["gross"].iloc[10] - 0.04 / 252) and twice["cost"].iloc[5] == pytest.approx(2 * short["cost"].iloc[5])


def test_the_last_day_of_every_price_is_noted(market):
    """A fund held beyond its last price stands still, but still pays interest: no count of idle days shows that, so the report of the book names the fund."""
    lab.price_ends.clear()
    lab.yahoo("A", str(DAYS[700].date()))
    assert lab.price_ends == {"A": DAYS[700]}


def test_peek_catches_a_look_into_the_future(market):
    cut = [str(DAYS[1500].date())]
    honest = lambda end: lab.yahoo("A", end)[["close"]].pct_change().fillna(0)                       # noqa: E731
    cheat = lambda end: lab.yahoo("A", end)[["close"]].pct_change().shift(-1).fillna(0)              # noqa: E731
    blind = lambda end: pd.DataFrame({"close": np.ones(len(DAYS))}, index=DAYS)                      # noqa: E731
    day = str(DAYS[1500].date())
    assert lab.peek(honest, cut) == {day: []} and lab.peek(cheat, cut) == {day: ["close"]}
    assert "did not reach" in lab.peek(blind, cut)[day][0]
    assert lab._junk_after is None and lab._decided is None


def test_in_a_peek_test_the_engine_reads_the_junk_too(tmp_path, monkeypatch):
    """Whoever reads the panel file himself, as the engine does, gets the same junk as prices(). A rule that knows five days early which market falls silent was missed
    while the engine read the true file."""
    from src.cme import cross_data, engine
    from src.cme.data import load_panel, save_panel
    from src.cme.synthetic import make_panel
    if engine.binary() is None:
        pytest.skip("cme_engine is not built")
    monkeypatch.setattr(cross_data, "stem", lambda end: tmp_path / "cross_dev")
    p = make_panel(900, 3, 2, start="2001-01-01", seed=5)
    cut, seen = p["dates"][700], []
    for k in ("ok", "chg", "roll"):
        p[k][695:, 0] = 0.0
    p["price"][695:, 0] = p["price"][694, 0]
    save_panel(p, tmp_path / "cross_dev")

    def rule(end, ahead=0):
        seen.append(lab._stem(end))
        q, t = load_panel(seen[-1]), lab.prices(end)
        assert all(np.array_equal(q[k], t[k], equal_nan=True) for k in t)
        engine.run("dump", panel=seen[-1], what="live", out=f"{tmp_path}/live")
        live = pd.DataFrame(engine.read_table(f"{tmp_path}/live"), q["dates"], q["sym"])
        return lab.futures(live.shift(-ahead).fillna(0) * 10, end, direct=False, start="2001-01-01")[["net"]]
    day = str(cut.date())
    assert lab.peek(rule, [cut]) == {day: []}
    assert seen[0] == tmp_path / "cross_dev" and seen[1] != seen[0] and not seen[1].parent.exists() and not lab._junk_files
    assert lab.peek(lambda end: rule(end, 5), [cut])[day]


@pytest.mark.parametrize("ahead", [0, 1, 2, 3])
def test_peek_sees_a_look_one_day_ahead_in_the_weights(market, ahead):
    """The profit of a decision comes two days later. A look one or two days ahead at the cut therefore shows in the weights, not in the profit."""
    cut = str(DAYS[1500].date())
    r = np.random.default_rng(4).normal(0, 0.01, len(DAYS))
    market["A"]["close"] = 10 * np.exp(np.cumsum(r))

    def run(end: str) -> pd.DataFrame:
        up = np.sign(lab.yahoo("A", end)["close"].pct_change()).shift(-ahead).fillna(0)
        return pd.DataFrame({"x": lab.funds(pd.DataFrame({"A": up}), end)["net"]})
    found = lab.peek(run, [cut])[cut]
    assert ("positions in A" in found) == (ahead > 0), found


def test_junk_turns_moves_around_and_differs_between_tables(monkeypatch):
    """A rule that knows only the sign of tomorrow's move was invisible while the junk kept the sign."""
    one = np.ones((len(DAYS), 2))
    monkeypatch.setattr(lab, "load_panel", lambda stem: {"dates": DAYS, "sym": ["ES", "ZN"], **{k: one for k in ("price", "chg", "carry", "ok", "roll")}})
    monkeypatch.setattr(lab, "_junk_after", DAYS[1500])
    monkeypatch.setattr(lab, "_junk_files", {})
    monkeypatch.setattr(lab, "_stem", lambda end: lab.FOLDER / "nothing")
    p = lab.prices()
    late = {k: t.iloc[1501:] for k, t in p.items()}
    assert all((t.iloc[:1501] == 1).all().all() for t in p.values())
    assert (late["price"] > 0).all().all() and 0.4 < (late["chg"] < 0).to_numpy().mean() < 0.6 and 0.7 < late["ok"].to_numpy().mean() < 0.9
    assert abs(np.corrcoef(late["price"]["ES"], late["chg"]["ES"].abs())[0, 1]) < 0.1


def test_the_locked_years_stay_locked(monkeypatch):
    monkeypatch.delenv("CME_HOLDOUT", raising=False)
    for f in (lab.prices, lambda e: lab.yahoo("SPY", e), lambda e: lab.chain("SPY", e), lab.known, lambda e: lab.futures(pd.DataFrame(), e),
              lambda e: lab.funds(pd.DataFrame(), e), lambda e: lab.options("a: stock=1", end=e)):
        with pytest.raises(PermissionError):
            f("2019-01-31")
    assert DEV_END == "2018-12-31"


def test_a_file_that_goes_on_after_its_name_is_refused(tmp_path, monkeypatch):
    """cross_dev and SPY_dev are only names. A file that somebody built further must not show the locked years to a topic."""
    from src.cme import cross_data, option_data as od
    from src.cme.data import save_panel
    from src.cme.synthetic import make_panel
    for m in (cross_data, od):
        monkeypatch.setattr(m, "CME_DATA", tmp_path)
    save_panel(make_panel(300, 2, 2, start="2018-01-02"), tmp_path / "cross_dev")
    (tmp_path / "options").mkdir()
    (tmp_path / "options" / "SPY_dev.txt").write_text("CMECHAIN 1\nSPY\n2 0 1\nclose\n20181231 20190102\n")
    for look in (lambda: lab.prices(), lambda: lab.known(), lambda: lab.futures(pd.DataFrame()), lambda: lab.chain("SPY"), lambda: lab.options("x: stock=1")):
        with pytest.raises(ValueError, match="after 2018-12-31"):
            look()
    save_panel(make_panel(200, 2, 2, start="2018-01-02"), tmp_path / "cross_dev")
    assert lab.prices()["chg"].shape == (200, 4)


def test_build_makes_every_file_that_a_later_end_needs(tmp_path, monkeypatch):
    """countries.py reads the panel of 79 markets: without its file the one test of the book would break off after it was opened."""
    from src.cme import cross_data, option_data as od, world
    from src.cme.synthetic import make_panel
    monkeypatch.setattr(world, "CME_DATA", tmp_path)
    monkeypatch.setattr(cross_data, "main", lambda argv: 0)
    monkeypatch.setattr(od, "build", lambda sym, end: None)
    monkeypatch.setattr(od, "save", lambda c, stem: None)
    monkeypatch.setattr(world, "build", lambda which, end: make_panel(50, 1, 2))
    lab.build("2016-12-30")
    assert (tmp_path / "both_2016-12-30.bin").is_file()


def test_ready_asks_for_the_newer_prices(monkeypatch, capsys, tmp_path):
    """Two markets of the development years end early without them, so two computers would work on different data."""
    monkeypatch.setenv("CME_NEW_DIR", str(tmp_path / "nothing"))
    assert lab.ready() == 1
    line = next(x for x in capsys.readouterr().out.splitlines() if "newer futures prices" in x)
    assert line.startswith("MISSING") and "SR3 from 2017" in line and "not needed" not in line
def test_a_loss_on_the_first_day_is_a_drawdown(base):
    x = noise(1, 12)[0] * 0.01 + 0.0001
    x.iloc[0] = -0.10
    assert lab.judge(x.to_frame("x"), base=base).loc["x", "drawdown"] >= 0.10
def test_double_cost_doubles_every_cost_of_an_option_deal(tmp_path, monkeypatch):
    """Bid-ask gap, commission and the cent for the shares: with stressed(cost=2) all three, and a fee that the module names itself as well."""
    from src.cme import engine, option_data as od
    if engine.binary() is None:
        pytest.skip("cme_engine is not built")
    days = pd.bdate_range("2018-01-02", periods=5, name="date")
    table = pd.DataFrame({k: 100.0 for k in od.DAY_COLUMNS}, index=days).assign(dividend=0.0, rate=0.0, vix=20.0)
    quotes = {"expiry": 20180108, "strike": 100000, "put": 1, "bid": 19800, "ask": 20200, "oi": 5, "volume": 5}
    monkeypatch.setattr(od, "CME_DATA", tmp_path)
    od.save({"sym": "SPY", "days": table, "first": np.arange(6), **{k: np.full(5, v, "<i4") for k, v in quotes.items()}}, od.stem("SPY"))
    paid = lambda **k: -lab.options("a: stock=1 legs=-1P:atm dte=6", "SPY", **k)["a"].iloc[0]       # noqa: E731
    # A million at 100 dollars: 10,000 shares and as many puts. Two cents half gap, 0.65 a hundred, half a cent a share.
    once, named = paid(), paid(fee=1.0)
    assert once == pytest.approx((0.02 + 0.0065 + 0.005) / 100, rel=1e-6)
    full = lab.options("a: stock=1 legs=-1P:atm dte=6", "SPY", days=True)
    assert -full["a"].iloc[0] == once and {"fund", "a.cost", "a.delta", "a.vega", "a.equity"} <= set(full)
    with lab.stressed(cost=2):
        assert paid() == pytest.approx(2 * once, rel=1e-6) and paid(fee=1.0) == pytest.approx(2 * named, rel=1e-6)


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A made-up panel and Yahoo's two files: all that known() needs."""
    import json
    from src.cme import cross_data, engine, option_data
    from src.cme.data import save_panel
    from src.cme.synthetic import make_panel
    if engine.binary() is None:
        pytest.skip("cme_engine is not built")
    p = make_panel(n_days=900, per_group=2, groups=2, seed=4, start="2003-01-01")
    p["sym"][:2] = ["ES", "ZN"]
    for module in (cross_data, option_data):
        monkeypatch.setattr(module, "CME_DATA", tmp_path)
    monkeypatch.setattr(lab, "FOLDER", tmp_path / "alpha")
    monkeypatch.setenv("CME_YAHOO_RAW", str(tmp_path / "raw"))
    monkeypatch.delenv("CME_HOLDOUT", raising=False)
    (tmp_path / "raw").mkdir()

    def put(seed: int) -> None:
        x = (100 * np.exp(np.random.default_rng(seed).normal(0, 0.005, len(p["dates"])).cumsum())).tolist()
        r = {"meta": {"exchangeTimezoneName": "UTC"}, "timestamp": [int(t.timestamp()) for t in p["dates"]], "indicators": {"quote": [{k: x for k in ("open", "high", "low", "close")}]}}
        for name in ("_PUT", "_IRX"):
            (tmp_path / "raw" / f"{name}.json").write_text(json.dumps({"chart": {"result": [r]}}))
    put(1)
    save_panel(p, cross_data.stem())
    return p, put, lambda q: save_panel(q, cross_data.stem())


def test_the_kept_yardstick_is_made_again_when_anything_it_was_made_from_changed(home, monkeypatch):
    p, put, save = home
    f, made, known = lab.FOLDER / f"known_{DEV_END}.csv", [], lab.known
    monkeypatch.setattr(lab, "known", lambda *a: made.append(1) or known(*a))
    x = noise(2, 3).set_axis(["a", "b"], axis=1).loc[p["dates"][0]:p["dates"][-1]]

    def right() -> int:
        """Judges, checks the verdict against a fresh known(), and says how often that was worked out for it."""
        before = len(made)
        pd.testing.assert_frame_equal(lab.judge(x), lab.judge(x, base=known()), rtol=1e-9)
        return len(made) - before
    assert right() == 1 and right() == 0 and list(lab.FOLDER.iterdir()) == [f]          # nothing else is left there
    put(2)                                                                              # other closes of the put index
    assert right() == 1 and right() == 0
    save(p | {"chg": p["chg"][::-1].copy()})                                            # another panel
    assert right() == 1 and right() == 0
    d = pd.read_csv(f, index_col=0)
    d.drop(columns="put_plain").to_csv(f)                                               # a column is missing
    assert right() == 1 and right() == 0
    d.rename_axis("date").to_csv(f)                                                     # a file from before there were fingerprints
    assert right() == 1 and right() == 0
    monkeypatch.setattr(lab, "__file__", __file__)                                      # other code
    assert right() == 1 and right() == 0


def test_programs_that_ask_for_the_known_at_the_same_time_do_not_meet(home, monkeypatch):
    """While one waits for the engine another one runs to its end, with other prices: each must get its own answer, and no file is shared."""
    p, _, save = home
    want, run, asked = lab.known(), lab.subprocess.run, []

    def engine_of_two(args, **k):
        r = run(args, **k)
        if not asked:
            asked.append(1)
            save(p | {"chg": p["chg"][::-1].copy()})
            assert not np.allclose(lab.known()["trend"], want["trend"])
            save(p)
        return r
    monkeypatch.setattr(lab.subprocess, "run", engine_of_two)
    pd.testing.assert_frame_equal(lab.known(), want)


def test_a_short_hedge_pays_for_its_shares_and_twice_at_double_cost(monkeypatch, tmp_path):
    from src.cme import engine
    seen = []
    monkeypatch.setattr(lab, "_chain_stem", lambda sym, end: tmp_path / "x")

    def run(what, chain, specs, out, **settings):
        seen.append(settings)
        pd.DataFrame({"a": [0.1], "fund": [0.0]}, index=[20150105]).to_csv(f"{out}.csv")
    monkeypatch.setattr(engine, "run", run)
    lab.options("a: legs=-1P:atm dte=30 hedge=daily")
    with lab.stressed(cost=2):
        lab.options("a: legs=-1P:atm dte=30 hedge=daily")
        lab.options("a: legs=-1P:atm dte=30 hedge=daily", borrow=0.03)
    assert [s["borrow"] for s in seen] == [0.01, 0.02, 0.06] and seen[1]["stock_half"] == 0.01
