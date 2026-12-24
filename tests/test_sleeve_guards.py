"""
Look-ahead guards of the sleeves on a made-up table: these tests run without any private file.

Sleeve B compares long-range flights with the national count of private flights (OPSNET). On the first session of month
t+1 the national count of month t is not out yet (it comes about the 20th), so the count of month t-1 must be used.
"""
import numpy as np
import pandas as pd
import pytest

from src.config import TZ
from src.lib import sleeves as S


@pytest.fixture(autouse=True)
def no_private_files(monkeypatch):
    monkeypatch.setattr(S, "_load_mgm_bid_windows", lambda path=None: [])


def table(first="2015-01", last="2019-12", seed=5):
    """One row per signal month, all release dates NYSE sessions. OPSNET normally comes about the 20th of the next month; every
    seventh month it is out before sleeve B decides, every eleventh month it is a month late, every thirteenth month it comes
    on the day of the live decision itself (09:30; a figure without a time of day counts from 17:00)."""
    months = pd.period_range(first, last, freq="M")
    rng = np.random.default_rng(seed)
    session = lambda d: S._next_trading_day(pd.Timestamp(d), include_self=True)          # noqa: E731
    rows = []
    for i, m in enumerate(months):
        after = (m + 1).start_time
        opsnet = after + pd.Timedelta(days=19) if i % 11 != 5 else (m + 2).start_time + pd.Timedelta(days=19)
        if i % 7 == 3:
            opsnet = m.end_time.normalize() - pd.Timedelta(days=4)
        if i % 13 == 8:
            opsnet = after
        rows.append({"month": str(m), "longrange_yoy": rng.normal(0, 0.1), "natl_control_yoy": rng.normal(0, 0.1), "lr_share_chg": rng.normal(0, 0.1),
                     "excess_natl": rng.normal(0, 0.1), "opsnet_public": session(opsnet), "ngcb_public": session(after + pd.Timedelta(days=27)),
                     "tfmsc_live_public": session(after), "tfmsc_conservative_public": session(after + pd.Timedelta(days=9))})
    md = pd.DataFrame(rows)
    md["longrange_excess_natl"] = md["longrange_yoy"] - md["natl_control_yoy"]
    return md


def built(md, version="live", **params):
    trades = S.build_sleeve_B(md, version=version, params={"regime": "none", **params})
    return {t.signal_month: t for t in trades}


@pytest.mark.parametrize("version", ["live", "conservative"])
def test_sleeve_b_uses_the_newest_national_figure_that_was_public(version):
    md = table()
    trades = built(md, version)
    public = {m: pd.Timestamp(f"{d.date()} 17:00", tz=TZ) for m, d in zip(md["month"], md["opsnet_public"])}
    lags = []
    for month, t in trades.items():
        newest = max(m for m in md["month"] if m <= month and public[m] <= t.info_ts)
        assert t.meta["control_month"] == newest
        lags.append((pd.Period(month, "M") - pd.Period(newest, "M")).n)
        row = md.set_index("month")
        assert t.meta["raw_signal"] == pytest.approx(row.at[month, "longrange_yoy"] - row.at[newest, "natl_control_yoy"], abs=1e-15)
    assert len(trades) > 40 and set(lags) == {0, 1, 2} and np.mean(np.array(lags) == 1) > 0.6      # all three cases occur


@pytest.mark.parametrize("version", ["live", "conservative"])
def test_figures_published_after_the_decision_change_no_position(version):
    """Replace, for one decision after another, everything that came out later by noise."""
    md = table()
    base = built(md, version)
    assert len(base) > 40
    for month in list(base)[::4]:
        decided = base[month].info_ts.tz_localize(None)
        noise = md.copy()
        late_ops = pd.to_datetime(noise["opsnet_public"]) + pd.Timedelta(hours=17) > decided
        noise.loc[late_ops, "natl_control_yoy"] = np.random.default_rng(1).normal(0, 5, int(late_ops.sum()))
        later = noise["month"] > month
        noise.loc[later, ["longrange_yoy", "excess_natl", "lr_share_chg", "longrange_excess_natl"]] = 9.0
        got = built(noise, version)
        for m in [m for m in base if m <= month]:
            assert (got[m].weight, got[m].info_ts, got[m].exit_rule) == (base[m].weight, base[m].info_ts, base[m].exit_rule), (month, m)


def regime_table(first_flagged, last_flagged):
    days = pd.date_range("2014-01-01", "2020-12-31")
    flag = ((days >= pd.Timestamp(first_flagged)) & (days <= pd.Timestamp(last_flagged))).astype(int)
    return pd.DataFrame({"restricted": flag, "restricted_casino_only": flag, "r3": flag}, index=days)


def test_a_closure_known_the_evening_before_the_last_session_forces_the_exit_at_its_open():
    """The exit is planned for the close of session X. Closed casinos become known on the calendar day before X: out at the open
    of X. Known only on X itself: the planned exit at the close of X stays."""
    md = table()
    plain = built(md)
    month = [m for m in plain if m >= "2018-01"][0]
    last = pd.Timestamp(plain[month].exit_rule[1])
    evening_before = regime_table(last - pd.Timedelta(days=1), last + pd.Timedelta(days=3))
    same_day = regime_table(last, last + pd.Timedelta(days=3))
    # the months that touch the closure get no trade at all: look only at the trade of `month`, decided long before
    for table_, rule in ((evening_before, ("open_on", last)), (same_day, ("close_on", last))):
        got = built(md, regime="policy", regime_daily=table_)
        touched = {str(p) for p in pd.PeriodIndex(table_.index[table_["restricted"] == 1], freq="M")}
        assert month not in touched and got[month].exit_rule == rule
        assert got[month].meta["forced_exit"] is (rule[0] == "open_on")


def test_no_entry_when_the_closure_was_known_the_evening_before():
    md = table()
    plain = built(md, "conservative")                        # enters about the 10th, so the evening before is not in the signal month
    month = [m for m in plain if m >= "2018-01"][0]
    entry = plain[month].meta["entry_session"]
    evening = entry - pd.Timedelta(days=1)
    assert str(pd.Period(evening, "M")) != month
    skipped = []
    S.build_sleeve_B(md, version="conservative", params={"regime": "policy", "regime_daily": regime_table(evening, evening)}, skip_log=skipped)
    assert {r["signal_month"]: r["reason"] for r in skipped}[month] == "restricted_entry_blocked"
    free = built(md, "conservative", regime="policy", regime_daily=regime_table(entry, entry))
    assert free[month].exit_rule == ("open_on", S._next_trading_day(entry))    # known on the entry day: out at the next open


def test_the_base_effect_variant_looks_twelve_months_back():
    md = table()
    closed = regime_table("2017-03-10", "2017-05-20")
    skipped = []
    S.build_sleeve_B(md, params={"regime": "base_effect_guard", "regime_daily": closed}, skip_log=skipped)
    reasons = {r["signal_month"]: r["reason"] for r in skipped}
    assert [m for m, why in reasons.items() if why == "restricted_month"] == ["2017-03", "2017-04", "2017-05"]
    assert [m for m, why in reasons.items() if why == "base_effect_month"] == ["2018-03", "2018-04", "2018-05"]


@pytest.mark.parametrize("sleeve", ["A", "B live", "B conservative", "C"])
def test_the_z_score_compares_a_month_with_the_months_before_it_only(sleeve):
    """Mean and standard deviation (n - 1) of all EARLIER months, none before twelve of them; the month itself is not in them."""
    md = table()
    md["hold_luck"] = np.random.default_rng(3).normal(0, 1, len(md))
    if sleeve == "A":
        trades = {t.signal_month: t for t in S.build_sleeve_A(md, params={"regime": "none"})}
        raw = dict(zip(md["month"], md["excess_natl"]))
    elif sleeve == "C":
        trades = {t.signal_month: t for t in S.build_sleeve_C(md, params={"regime": "none"})}
        raw = dict(zip(md["month"], md["hold_luck"]))
    else:
        trades = built(md, sleeve.split()[1])
        raw = {}                                            # every figure as it was usable in its own month
        for i, m in enumerate(md["month"]):
            decided, _ = S._timing_info_ts(md.loc[i, "tfmsc_live_public" if "live" in sleeve else "tfmsc_conservative_public"],
                                           "09:30" if "live" in sleeve else "17:00", "base")
            seen = [j for j in range(i + 1) if pd.Timestamp(f"{md.loc[j, 'opsnet_public'].date()} 17:00", tz=TZ) <= decided]
            if seen:
                raw[m] = md.loc[i, "longrange_yoy"] - md.loc[seen[-1], "natl_control_yoy"]
    months = list(raw)
    assert len(trades) > 5 and min(trades) >= months[12]                     # twelve months of history are needed
    for i, month in enumerate(months[12:], start=12):
        before = [raw[m] for m in months[:i]]
        mean = sum(before) / i
        std = (sum((v - mean) ** 2 for v in before) / (i - 1)) ** 0.5
        z = (raw[month] - mean) / std
        if sleeve == "C":
            assert (month in trades) == (abs(z) > 1)                         # trades against an unusual win or loss only
        if month in trades:
            assert trades[month].meta["z"] == pytest.approx(z, abs=1e-9)
            want = max(-2.0, min(2.0, z)) if sleeve != "C" else -1.0 if z > 1 else 1.0
            assert trades[month].weight == pytest.approx(want, abs=1e-9)
    too_late = set(md.loc[md["opsnet_public"] > md["ngcb_public"], "month"]) if sleeve == "A" else set()      # out after the planned exit
    assert sleeve == "C" or list(trades) == [m for m in months[12:] if m not in too_late]
