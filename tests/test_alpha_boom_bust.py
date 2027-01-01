"""boom_bust.py on made-up data: clocks, timing, neutrality, and no look into the future. First the tools and rules of group one, then those of group two."""
import numpy as np
import pandas as pd
import pytest

from src.cme import alpha_lab as lab
from src.cme.alpha import boom_bust as B


def days(n):
    return pd.bdate_range("1995-01-02", periods=n)


def made_up(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    names = [*B.CLASS, "VX", "_VIX"]
    d = days(n)
    common = rng.normal(size=(n, 1))
    z = pd.DataFrame(0.5 * common + rng.normal(size=(n, len(names))), d, names)
    line = z.cumsum()
    vix = 20 * np.exp(0.02 * z["_VIX"].ewm(span=40).mean().cumsum().sub(0) / 5)
    price = (1000 + line).assign(_VIX=vix)
    sd = pd.DataFrame(np.tile(1.0 + 0.3 * np.sin(np.arange(n) / 90)[:, None], (1, len(names))), d, names)
    return {"price": price, "chg": z, "ok": z * 0 + 1, "sd": sd, "z": z, "line": line, "roll": pd.DataFrame(rng.normal(size=z.shape), d, names).rolling(20, min_periods=1).mean()}


def cut(b, t):
    return {k: v.iloc[:t] for k, v in b.items()}


def test_hold_counts_restarts_and_stops():
    s = pd.DataFrame({"a": [0, 1, 0, 0, 0, 1, 1, 0]}, dtype=bool)
    e = pd.DataFrame({"a": [0, 0, 0, 0, 0, 0, 0, 1]}, dtype=bool)
    assert B.hold(s, e, 2)["a"].tolist() == [0, 1, 1, 0, 0, 1, 1, 0]


def test_panic_is_over_once_and_only_after_a_peak_above_30():
    calm = pd.Series([15.0] * 30 + [28.0] * 5 + [15.0] * 30)
    storm = pd.Series([15.0] * 30 + [45.0] * 5 + [31.0, 29.0, 28.0] + [27.0] * 10)
    assert not B.panic_over(calm).any()
    assert np.flatnonzero(B.panic_over(storm)).tolist() == [36]              # 29 is the first close below two thirds of 45


def test_drawdown_sizes():
    r = pd.Series([0.01, -0.05, -0.05, 0.03, 0.04, 0.05, 0.0])
    assert B.dd_half(r, 0.08, 0.04).tolist() == [1, 1, 0.5, 0.5, 1, 1, 1]
    assert np.isclose(B.dd_slope(r).iloc[2], 1 - 0.75 * 0.10 / 0.15)
    assert B.dd_slope(pd.Series([-0.5])).iloc[0] == 0.25


def test_overlay_trades_one_day_after_the_decision():
    r = pd.Series(0.01, days(6))
    size = pd.Series([1, 1, 0.5, 0.5, 0.5, 0.5], r.index)                  # decided on day 2, traded at the close of day 3, earns from day 4
    got = B.overlay(r, size)
    assert np.allclose(got, [0.01, 0.01, 0.01, 0.01 - 0.5 * B.SIZE_COST, 0.005, 0.005])
    with lab.stressed(cost=2, delay=1):
        assert np.allclose(B.overlay(r, size), [0.01, 0.01, 0.01, 0.01, 0.01 - B.SIZE_COST, 0.005])


def test_sizing_starts_at_the_first_real_trade():
    rng = np.random.default_rng(1)
    r = pd.Series(np.r_[np.full(100, 1e-8), rng.normal(0, 0.01, 400)], days(500))
    x = B.started(r)
    assert x.index[0] == r.index[100]
    assert x.abs().max() < 0.05


def test_vix_forecast_returns_to_the_mean_and_does_not_look_ahead():
    rng, n = np.random.default_rng(3), 2600
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = 0.97 * x[t - 1] + rng.normal(0, 0.06)
    v = pd.Series(20 * np.exp(x), days(n))
    f = B.vix_forecast(v)
    high = f.notna() & (v > 28)
    assert high.sum() > 20 and (f[high] < v[high]).mean() > 0.95
    w = v.copy()
    w.iloc[1800:] *= 3
    assert np.allclose(B.vix_forecast(w).iloc[:1800], f.iloc[:1800], equal_nan=True)


@pytest.mark.parametrize("build", [B.paid_hedge, B.boom, B.pairs, B.panics, B.cycle_turn, B.cheapest_shield, B.crisis_trend, B.regimes])
def test_books_do_not_change_when_the_data_stop_earlier(build):
    b = made_up()
    full, part = build(b), build(cut(b, 1300))
    if not isinstance(full, dict):
        full, part = {"x": full}, {"x": part}
    for k in full:
        assert np.allclose(full[k].iloc[:1300].astype(float), part[k].astype(float), equal_nan=True), k


def test_pairs_are_as_long_as_short_in_every_class():
    for x in B.pairs(made_up()).values():
        assert x.abs().to_numpy().max() > 0
        for c, t in B.CLASSES.items():
            assert np.allclose(x[t.split()].sum(axis=1), 0, atol=1e-9)


def test_paid_hedge_is_paid_and_protects():
    b = made_up()
    x = B.paid_hedge(b)
    c = B.corr_with(b["z"], "ES", 504)[list(x)]
    held = (x.fillna(0) != 0).to_numpy()
    assert held.any()
    assert ((x * c).to_numpy()[held] < 0).all() and ((x * b["roll"][list(x)]).to_numpy()[held] > 0).all()


def test_absorption_rises_when_markets_move_as_one():
    rng, n = np.random.default_rng(5), 900
    one, own = rng.normal(size=(n, 1)), rng.normal(size=(n, 20))
    z = pd.DataFrame(np.where(np.arange(n)[:, None] < 450, own, 0.9 * one + 0.4 * own), days(n))
    a = B.absorption(z)
    assert a.iloc[440] < 0.45 and a.iloc[-1] > 0.8


def test_locked_years_are_refused():
    with pytest.raises(PermissionError):
        B.run("2024-01-31")


# ------------------------------------------------------------------------------------------------ group two
DAYS = pd.bdate_range("2000-01-03", periods=2000)


def noise(n: int = len(DAYS), seed: int = 0, size: float = 0.01) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, size, n)


def frame(x, name: str = "a") -> pd.DataFrame:
    return pd.Series(x, DAYS[:len(x)], dtype=float).to_frame(name)


# ------------------------------------------------------------------------------------------------ small tools
def test_first_session_of_a_period_is_known_on_the_day_itself():
    days = DAYS.delete([5, 20])                                                             # a Monday and the last day of January are holidays
    w, m = B.first_of(days, "W"), B.first_of(days, "M")
    assert w[pd.Timestamp("2000-01-11")] and not w[pd.Timestamp("2000-01-12")]
    assert m[pd.Timestamp("2000-02-01")] and m["2000-02"].sum() == 1
    for n in (17, 400):
        assert B.first_of(days[:n], "M").equals(m.iloc[:n]) and B.first_of(days[:n], "W").equals(w.iloc[:n])


def test_positions_change_on_decision_days_only():
    x = frame(np.arange(1.0, 101))
    h = B.held(x, B.first_of(x.index, "M"))["a"]
    assert h.iloc[0] == 1 and h["2000-01"].nunique() == 1 and h["2000-02-01"] == x["a"]["2000-02-01"] == h["2000-02-29"]


def test_hold_without_a_clock_and_with_one_that_starts_once():
    enter, leave = frame([0, 1, 0, 0, 0, 1, 0, 0]) > 0, frame([0, 0, 0, 1, 0, 0, 0, 0]) > 0
    assert B.hold(enter, leave)["a"].tolist() == [0, 1, 1, 0, 0, 1, 1, 1]
    assert B.hold(B.fresh(enter), leave, 5)["a"].tolist() == [0, 1, 1, 0, 0, 1, 1, 1]
    long = frame([0, 1, 1, 1, 1, 0, 1, 0]) > 0                                              # the clock runs from the first of the true days
    assert B.hold(B.fresh(long), long & False, 2)["a"].tolist() == [0, 1, 1, 0, 0, 0, 1, 1]
    assert B.hold(long, long & False, 2)["a"].tolist() == [0, 1, 1, 1, 1, 1, 1, 1]


def test_thirds_need_enough_members():
    x = pd.DataFrame([np.arange(9.0), [1, 2, 3, 4, 5] + [np.nan] * 4])
    t = B.thirds(x)
    assert t.iloc[0].tolist() == [-1] * 3 + [0] * 3 + [1] * 3 and (t.iloc[1] == 0).all()


def test_size_reaches_ten_per_cent_and_never_explodes():
    r = pd.Series(noise(size=0.004), DAYS)
    s = B.started(r)
    assert abs(s.iloc[300:].std() * 252**0.5 - 0.10) < 0.01
    r.iloc[500:1500] = 0.0                                                                    # four years without a position
    assert B.started(r).abs().max() < 0.05
    late = r.copy(); late.iloc[1800:] *= 9
    assert B.started(late).iloc[:1800].equals(B.started(r).iloc[:1800])


def test_explosive_root_finds_a_bubble_and_little_else():
    walks = pd.DataFrame(np.random.default_rng(3).normal(size=(600, 40))).cumsum()
    false_alarms = (B.sup_adf(walks).iloc[210:] > 0.5).to_numpy().mean()
    x = [0.0]
    for k in range(599):
        x.append(x[-1] * (1.04 if k > 500 else 1.0) + float(walks[0].diff().iloc[k + 1]) * 0.3 + (0.3 if k > 480 else 0))
    assert false_alarms < 0.12 and B.sup_adf(pd.DataFrame({"a": x}))["a"].iloc[-1] > 0.5


def test_channel_buys_a_new_high_and_leaves_below_the_stop():
    up, down = 100 * 1.004 ** np.arange(200), 100 * 1.004**199 * 0.985 ** np.arange(1, 100)
    p = frame(np.r_[np.full(60, 100.0) + 0.3 * np.sin(np.arange(60)), up, down])
    on = B.channel(p, p.pct_change())["a"]
    assert on.iloc[90:255].all() and not on.iloc[285:].any()
    q = p.copy(); q.iloc[200:] *= 2
    assert B.channel(q, q.pct_change())["a"].iloc[:200].equals(on.iloc[:200])


def test_drawdown_control_cuts_and_comes_back(monkeypatch):
    r = pd.Series(np.r_[np.full(100, 0.001), np.full(100, -0.002), np.full(300, 0.001)], DAYS[:500])
    monkeypatch.setattr(B, "sources", lambda d: r.to_frame())
    monkeypatch.setattr(B, "started", lambda x: x)
    c = B.drawdown_control(None)
    assert c.iloc[50] == pytest.approx(0.001) and c.iloc[195] > r.iloc[195] * 0.3 and c.iloc[-1] == pytest.approx(0.001)
    assert c.iloc[100:200].sum() > r.iloc[100:200].sum()
    size = B.dd_slope(r, deep=0.75 * 0.15)                                                    # 10% below the peak: a third is left, and never less than a quarter
    assert size.iloc[149] == pytest.approx(1 / 3) and size.min() == 0.25
    with lab.stressed(cost=2, delay=1):
        assert B.drawdown_control(None).iloc[100:200].sum() < c.iloc[100:200].sum()


# ------------------------------------------------------------------------------------------------ rules on made-up markets
@pytest.fixture
def world():
    """A run without its files: futures A and B that move together (B starts later), the VIX future with a hole at the end, a VIX that comes back to 20."""
    d = object.__new__(B.Data)
    a = noise(seed=1)
    v = [20.0]
    for e in noise(seed=2, size=0.9)[1:]:
        v.append(20 + 0.98 * (v[-1] - 20) + e)
    d.days, d.end = DAYS, "2018-12-31"
    d.z = pd.DataFrame({"A": a / 0.01, "B": 0.8 * a / 0.01 + 0.6 * noise(seed=3) / 0.01, "VX": noise(seed=4) / 0.01}, DAYS)
    d.z.loc[DAYS[:300], "B"] = np.nan
    d.price = pd.DataFrame({"_VIX": v, "VX": np.array(v) + 2, "_IRX": np.interp(np.arange(len(DAYS)), [0, 500, 900, 1200, 2000], [5, 5, 2, 2, 4])}, DAYS)
    d.quoted = d.z.notna()
    d.quoted.loc[DAYS[1900:], "VX"] = False
    d.price.loc[DAYS[1900:], "VX"] = d.price["VX"].iloc[1899]                                   # the panel repeats the last price
    d.live = (d.quoted.cumsum() > 252) & (d.quoted.rolling(6, min_periods=1).max() > 0)
    d.month = B.first_of(DAYS, "M")
    d.units = lambda x: pd.DataFrame(x, index=DAYS)                                          # the positions instead of their profit
    return d


def test_a_pair_waits_for_both_legs_and_hedges_the_common_move(world):
    x = world.spread((pd.Series(1.0, DAYS), "A", "B"))
    start = 300 + 252
    assert x.iloc[:start].isna().all().all() and x["A"].iloc[start] == 1                      # missing, not zero: at zero a small rest may stay
    assert (x["B"].iloc[start:] / -0.8).between(0.75, 1.25).all()
    two = world.spread((pd.Series(1.0, DAYS), "A", "B"), (pd.Series(1.0, DAYS), "B", "A"))
    assert (two["A"].iloc[start:] - 1 - x["B"].iloc[start:]).abs().max() < 1e-9                 # legs that two pairs share are added up
    assert world.spread((pd.Series(1.0, DAYS), "VX", "A")).iloc[1905:].isna().all().all()     # no quotes for a week: the hedge goes too


def test_vix_premium_is_missing_without_a_quote(world):
    q = B.premium(world)
    assert q.iloc[:1000].isna().all() and q.iloc[1100:1900].notna().all() and q.iloc[1905:].isna().all()


def test_vix_level_forecast_goes_back_to_the_average_and_uses_the_past_only(world):
    f, v = B.vix_level_forecast(world), world.price["_VIX"]
    high = v.iloc[1200:] > 23
    assert high.sum() > 20 and (f.iloc[1200:][high] < v.iloc[1200:][high]).mean() > 0.95
    world.price.loc[DAYS[1500:], "_VIX"] *= 3
    assert B.vix_level_forecast(world).iloc[:1500].equals(f.iloc[:1500])


def test_the_central_bank_alarms(world):
    e, h = B.easing(world), B.hiking(world)
    assert e.iloc[:530].sum() == 0 and e.iloc[560:940].all() and e.iloc[970:].sum() == 0
    assert h.iloc[:1200].sum() == 0 and h.iloc[1400:].sum() == 0                              # 2 points in 800 days: slower than 0.25 in 63
    assert (e * h).sum() == 0


@pytest.fixture
def credit(monkeypatch):
    """A fund that rises for 600 days, falls for 200 and rises again; the bill yields nothing."""
    r = np.r_[np.full(600, 0.0004), np.full(200, -0.001), np.full(1200, 0.0004)] + noise(seed=5, size=0.001)
    quote = lambda c: pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "dividend": 0.0, "split": 1.0}, DAYS)          # noqa: E731
    q = {"F": quote(10 * np.cumprod(1 + r)), "^IRX": quote(np.full(len(DAYS), 1e-9))}
    monkeypatch.setattr("src.cme.option_data.daily", lambda t: q[t])
    monkeypatch.setattr(B, "START", "2000-01-01")
    d = object.__new__(B.Data)
    d.end = "2018-12-31"
    return d, q


def test_credit_is_held_in_good_times_only(credit, monkeypatch):
    d, _ = credit
    seen = []
    true = lab.funds
    monkeypatch.setattr(lab, "funds", lambda w, *a, **k: seen.append(w) or true(w, *a, **k))
    r = B.credit_fund(d, ["F"]).reindex(DAYS)
    w = seen[0]["F"].reindex(DAYS).ffill()
    assert w.iloc[:200].fillna(0).sum() == 0 and (w.iloc[250:600] > 0).all() and (w.iloc[720:800] == 0).all() and (w.iloc[1100:] > 0).all()
    assert B.first_of(DAYS, "M")[seen[0].index[1:]].all()                                    # decisions on the first session of a month
    assert r.iloc[250:600].sum() > 0 and abs(r.iloc[720:800].sum()) < 1e-9


def test_every_cost_and_delay_of_group_two_comes_from_stressed(credit):
    """The credit rules, the industries and the channel pay by lab.funds(); before, they had dials of their own that the book did not know."""
    d, _ = credit
    plain = lab.funds
    seen = {}
    for name, dial in (("normal", {}), ("dear", {"cost": 2}), ("late", {"delay": 1})):
        with lab.stressed(**dial):
            lab.funds = lambda w, *a, **k: seen.setdefault(name, plain(w, *a, **k))           # noqa: B023
            try:
                B.credit_fund(d, ["F"])
            finally:
                lab.funds = plain
    assert seen["dear"]["cost"].sum() == pytest.approx(2 * seen["normal"]["cost"].sum(), rel=0.01) and np.allclose(seen["dear"]["gross"], seen["normal"]["gross"])
    first = {k: np.flatnonzero(x["gross"])[0] for k, x in seen.items()}
    assert first["late"] == first["normal"] + 1


def test_total_return_counts_the_dividend(credit):
    _, q = credit
    q["F"].iloc[100, q["F"].columns.get_loc("dividend")] = 0.5
    c = q["F"]["close"]
    assert B.total_return("F", "2018-12-31").iloc[99] == pytest.approx((c.iloc[100] + 0.5) / c.iloc[99] - 1)


def test_rules_are_chosen_by_their_past_only():
    days = pd.bdate_range("2000-01-03", "2011-12-30")
    n = len(days)
    base = pd.DataFrame(np.random.default_rng(1).normal(0, 0.006, (n, 2)), days, ["stocks", "trend"])
    good = np.random.default_rng(2).normal(0.0008, 0.006, n)
    x = pd.DataFrame({"good": good, "bad": np.random.default_rng(3).normal(-0.0005, 0.006, n), "copy": base["stocks"] + 1e-4 * np.random.default_rng(4).normal(size=n)}, days)
    r = B.chosen_by_past(x, base)
    assert (r.loc[:"2004-12-31"] == 0).all() and np.corrcoef(r.loc["2006":], x["good"].loc["2006":])[0, 1] > 0.95
    y = x.copy(); y.loc["2009":] = 0.001
    assert B.chosen_by_past(y, base).loc[:"2008"].equals(r.loc[:"2008"])


def test_a_stale_price_is_not_taken_for_skill():
    base = pd.DataFrame({"stocks": 0.0008 + noise(seed=7, size=0.006), "bonds": noise(seed=8, size=0.006)}, DAYS)
    fund = base["stocks"].rolling(10).mean().fillna(0.0) + noise(seed=9, size=0.0002)        # a net asset value that takes ten days to follow
    b, error, _ = lab.regression(fund.to_numpy(), base.to_numpy())
    skill = 0.0007 + noise(seed=10, size=0.004) + 0.3 * base["stocks"]
    assert b[0] / error[0] > 2.5 and abs(B.t_with_late_market(fund, base)) < 2.5 and B.t_with_late_market(skill, base) > 2.5


def test_lists_have_no_name_twice_and_candidates_a_reason():
    names = [f.__name__ for f in B.FIRST + B.SECOND] + list(B.NEIGHBOURS)
    assert len(names) == len(set(names)) and all(len(text) > 20 for text in B.CANDIDATES.values())


def test_run_puts_both_groups_side_by_side(monkeypatch):
    monkeypatch.setattr(B, "group_one", lambda end: pd.DataFrame({"a": 1.0}, DAYS[:5]))
    monkeypatch.setattr(B, "group_two", lambda end: pd.DataFrame({"b": 2.0}, DAYS[2:8]))
    r = B.run("2000-01-11")
    assert list(r) == ["a", "b"] and r.index.equals(DAYS[:7]) and r["b"].isna().sum() == 2


def test_missing_files_are_named_before_a_test_of_later_years(monkeypatch, tmp_path):
    monkeypatch.setattr("src.cme.option_data.raw_folder", lambda: tmp_path)
    monkeypatch.setattr(B, "newer_file", lambda c: None)
    lost = B.missing("2024-03-28")
    assert {"SPY", "^VIX", "TUR", "VWEHX", "HYG"} < set(lost) and lost[-1].startswith("VX") and len(lost) == len(set(lost))
    for t in lost[:-1]:
        (tmp_path / f"{t.replace('^', '_')}.json").touch()
    assert B.missing("2024-03-28") == lost[-1:] and B.missing("2018-10-30") == []
    monkeypatch.setattr(B, "newer_file", lambda c: tmp_path)
    assert B.missing("2024-03-28") == []
