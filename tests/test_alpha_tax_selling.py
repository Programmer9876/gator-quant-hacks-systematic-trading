"""The tax-selling rule on made-up papers whose truth is known."""
import numpy as np
import pandas as pd

from src.cme import alpha_lab as lab
from src.cme.alpha import tax_selling as T


def made_up(bump=0.0, years=8, papers=9, seed=1, month=7):
    """Papers without drift; every paper gains `bump` spread over the first sessions of `month`."""
    d = pd.bdate_range("2004-01-01", periods=261 * years)
    rng = np.random.default_rng(seed)
    r = pd.DataFrame(rng.normal(0, 0.003, (len(d), papers + 1)), d, [*(f"p{i}" for i in range(papers)), "hedge"])
    inside = (d.month == month) & (d.day <= 14)
    r.iloc[inside, :papers] += bump / 10
    return {"close": 100 * (1 + r).cumprod(), "total": r, "money": pd.DataFrame(1e7, d, r.columns)}


ZERO = pd.Series(0.0, pd.bdate_range("2003-01-01", "2013-01-01"))


def test_finds_the_bump_only_at_the_right_time():
    p = made_up(0.05)
    s = T.seasons(p, ZERO, tax=(6, 30))[1]
    assert abs(s["gross"].mean() - 0.05) < 0.01 and len(s) == 7
    assert abs(T.seasons(p, ZERO, tax=(6, 30), shift=5)[1]["gross"].mean()) < 0.01


def test_costs_and_dates():
    p = made_up()
    out, s = T.seasons(p, ZERO, tax=(6, 30), stamp=0.005)
    beta = s["beta"].iloc[0]
    assert np.isclose(s["cost"].iloc[0], 0.002 + 0.005 + 0.001 * beta)
    held = out[out != 0].loc["2005"]
    assert pd.Timestamp("2005-06-14") < held.index[0] <= pd.Timestamp("2005-06-16")            # decided on the 14th, bought on the next close
    assert held.index[-1] == pd.Timestamp("2005-08-01")                                        # the first close after 29 July
    assert np.isclose(out.sum(), (s["size"] * s["net"]).sum())
    with lab.stressed(cost=2, delay=1):
        late, z = T.seasons(p, ZERO, tax=(6, 30), stamp=0.005)
    assert np.isclose(z["cost"].iloc[0], 2 * s["cost"].iloc[0]) and late[late != 0].index[0] == held.index[0] + pd.offsets.BDay(1)


def test_losers_are_the_fallen_and_nothing_later_counts():
    p = made_up()
    p["total"].loc["2006-01-01":"2006-06-01", "p3"] -= 0.004
    p["close"] = 100 * (1 + p["total"]).cumprod()
    seen = []
    lab_note, lab._note = lab._note, seen.append
    try:
        T.seasons(p, ZERO, "losers", (6, 30))
        cut = pd.Timestamp("2006-06-14")
        q = {k: v.copy() for k, v in p.items()}
        for k in q:
            q[k].loc[q[k].index > cut] *= 1.5
        T.seasons(q, ZERO, "losers", (6, 30))
    finally:
        lab._note = lab_note
    assert seen[0].loc["2006"]["p3"].iloc[0] > 0 and (seen[0].loc["2006"].iloc[0] > 0).sum() == 3
    pd.testing.assert_frame_equal(seen[0].loc[:cut], seen[1].loc[:cut])


def test_thin_papers_stay_out():
    p = made_up()
    p["money"].iloc[:, :5] = 1000.0
    assert T.seasons(p, ZERO, tax=(6, 30))[1].empty


def test_clean_takes_out_a_wrong_unit_but_not_a_crash():
    d = pd.DataFrame({"close": [100.0] * 30}, pd.bdate_range("2010-01-01", periods=30))
    d.iloc[10] = 1.0
    d.iloc[20:] = 60.0
    c = T.clean(d)
    assert len(c) == 29 and c["close"].iloc[-1] == 60 and d.index[10] not in c.index


def test_rebase_cancels_units_but_no_crash():
    i = pd.bdate_range("2008-10-01", periods=200)
    p = np.where(np.arange(200) < 100, 56.0, 565.0)
    p[150:] = 300.0
    d = pd.DataFrame({"close": p, "dividend": 0.0}, i)
    d.iloc[50, 1], d.iloc[120, 1] = 12.0, 12.0                    # the first is in another unit than the price
    x = T.rebase(d)
    r = x["close"].pct_change()
    assert r.iloc[100] == 0 and np.isclose(r.iloc[150], 300 / 565 - 1) and np.isclose(x["close"].iloc[-1], 300)
    assert x["dividend"].iloc[50] == 0 and np.isclose(x["dividend"].iloc[120], 12)
