"""Classic rules on made-up markets that do something rare. The answer is known without the engine, or it is that nothing else may change."""
import numpy as np
import pandas as pd
import pytest

from src.cme import engine
from src.cme import reference as ref
from src.cme.data import save_panel
from src.cme.synthetic import make_panel


@pytest.fixture(scope="module", autouse=True)
def program():
    if engine.binary() is None:
        pytest.skip("cme_engine is not built and there is no bash or g++ here to build it")


def forecast(folder, panel, rule):
    save_panel(panel, folder / "p")
    engine.run("dump", panel=folder / "p", what=rule, out=folder / "o", **{"from": panel["dates"][0].strftime("%Y%m%d")})
    return engine.read_table(folder / "o")


def silence(panel, markets, first, last):
    """No quote of these markets from `first` to `last`."""
    d = panel["dates"]
    rows = (d >= first) & (d <= last)
    for j in markets:
        for k in ("ok", "chg", "roll"):
            panel[k][rows, j] = 0.0
    return panel


def test_same_month_after_a_stop_of_almost_a_year(tmp_path):
    """The market stops in March 2004 and is back in March 2005: two different months of March, not one."""
    p = silence(make_panel(2900, 1, 1, seed=11, missing=0.0, start="1998-01-02"), [0], "2004-03-26", "2005-03-04")
    sig, d = ref.volatility(p), p["dates"]
    z = pd.Series(ref.scaled_moves(p, sig)[0][:, 0], d).dropna()
    months = z.groupby(z.index.to_period("M")).agg(["sum", "size"])
    months = months[months["size"] >= 15]
    assert pd.Period("2004-03") in months.index and pd.Period("2005-03") in months.index
    raw = pd.DataFrame(np.nan, d, [0])
    for t in d[p["ok"][:, 0] == 1]:
        ahead = (t + pd.offsets.BDay(2)).month                              # two weekdays on: the day a decision of today first earns
        old = months[(months.index < t.to_period("M")) & (months.index.month == ahead)]
        raw.loc[t] = old["sum"].mean() if len(old) >= 5 else np.nan
    raw = raw.ffill(limit=5).to_numpy()
    want = ref.scale_forecast(raw, ref.live(p, sig))
    got = forecast(tmp_path, p, "same_month")
    assert np.isfinite(want).sum() > 500
    np.testing.assert_allclose(got, want, atol=1e-8)


@pytest.mark.parametrize("rule", ["trend_t_63", "trend_t_252"])
def test_a_steady_market_does_not_silence_the_others(tmp_path, rule):
    """One price climbs by the same step every day for 300 days: a perfect line. Its t-value has no limit, and the average size by which ALL forecasts
    are divided never forgets it."""
    plain, steady = make_panel(1500, 3, 4, seed=11, missing=0.0), make_panel(1500, 3, 4, seed=11, missing=0.0)
    steady["chg"][600:900, 0] = np.abs(steady["chg"][:600, 0]).mean()
    a, b = (np.nanmean(np.abs(forecast(tmp_path, p, rule)[1000:, 1:])) for p in (plain, steady))
    assert b > 0.5 * a


def test_cross_asset_when_the_bonds_have_no_quotes_for_more_than_a_year(tmp_path):
    """No news from bonds is not a loss of bonds: rising stocks alone are a reason to buy stocks."""
    p = make_panel(1500, 3, 2, seed=5, missing=0.0)
    assert p["cls"] == ["EQUITY"] * 3 + ["RATES"] * 3
    p["chg"][600:, :3] += 0.4 * np.abs(p["chg"][:600, :3]).mean(axis=0)
    silence(p, [3, 4, 5], p["dates"][800], p["dates"][-1])
    f = forecast(tmp_path, p, "cross_asset")[1100:, :3]
    assert np.isfinite(f).any() and (f[np.isfinite(f)] > 0).all()
