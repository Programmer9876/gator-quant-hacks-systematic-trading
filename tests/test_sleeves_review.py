"""
test_sleeves_review.py -- independent reviewer tests for src/lib/sleeves.py (rounds 1-3; round-2 and round-3 tests are at the bottom).

What this checks, WITHOUT reusing sleeves.py's own helpers:
  * 6 random dev months (seed 2024): trade dates rebuilt by hand from data/release_calendar.csv
    (not model_data's copy of the dates), an NYSE calendar taken straight from
    pandas_market_calendars (not src.lib.calendar), and a plain-numpy z-score (not src.lib.signals).
  * z is past-only and never uses COVID months; skips add up; weights are capped; dev-only;
    meta flags; Trade fields match notes/ENGINE_SPEC.md.

Run:  python -m pytest tests/test_sleeves_review.py -q
"""
import dataclasses

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import pytest

from src.config import DATA, DEV_END, TABLES
from src.lib import sleeves

TZ = "America/New_York"
DEV_MONTH = "2024-12"

# ---------------------------------------------------------------------------------------------
# Independent helpers
# ---------------------------------------------------------------------------------------------
_SESSIONS = mcal.get_calendar("NYSE").schedule("2014-12-01", "2025-12-31").index.normalize()

@pytest.fixture(autouse=True, scope="module")
def _legacy_d4_mask_and_as_implemented_control():
    """These hand-rule tests describe the pre-audit builders: D4 covid_flag mask + B's control of month t as implemented.
    The audit fixes (D47 public-date control, D48 policy mask = the new DEFAULT_PARAMS) are tested in
    tests/test_engine_d47_d48.py, so this module pins the two defaults back for its own cases."""
    from src.lib import sleeves as _sl
    mp = pytest.MonkeyPatch()
    mp.setitem(_sl.DEFAULT_PARAMS, "regime", "d4_old")
    mp.setitem(_sl.DEFAULT_PARAMS, "control_timing", "as_implemented")
    yield
    mp.undo()



def next_session(d):
    """First NYSE session strictly after d."""
    d = pd.Timestamp(d).normalize()
    return _SESSIONS[_SESSIONS.searchsorted(d, side="right")]


def shift_sessions(d, n):
    """Session n steps after session d (d must already be a session)."""
    d = pd.Timestamp(d).normalize()
    return _SESSIONS[_SESSIONS.get_loc(d) + n]


def hand_z(md, col, month, min_periods=12):
    """z_t = (x_t - mean(hist)) / std(hist, ddof=1); hist = non-COVID, non-NaN values strictly before t."""
    hist = md.loc[(md["month"] < month) & (md["covid_flag"] == 0), col].dropna().to_numpy(float)
    if len(hist) < min_periods:
        return np.nan
    x = float(md.loc[md["month"] == month, col].iloc[0])
    return (x - hist.mean()) / hist.std(ddof=1)


@pytest.fixture(scope="module")
def md():
    return pd.read_csv(DATA / "model_data.csv")


@pytest.fixture(scope="module")
def rc():
    rc = pd.read_csv(DATA / "release_calendar.csv")
    for c in ("opsnet_public", "ngcb_public", "tfmsc_live_public", "tfmsc_conservative_public"):
        rc[c] = pd.to_datetime(rc[c])
    return rc.set_index("data_month")


@pytest.fixture(scope="module")
def built(md):
    return sleeves.build_all_sleeves(md)


def _by_month(trades):
    return {t.signal_month: t for t in trades}


# ---------------------------------------------------------------------------------------------
# 1. Hand rebuild of 6 random months, every sleeve
# ---------------------------------------------------------------------------------------------
def _random_months(md):
    dev = md[(md["month"] >= "2017-01") & (md["month"] <= DEV_MONTH) & (md["covid_flag"] == 0)]
    return sorted(dev["month"].sample(6, random_state=2024).tolist())


def test_hand_rebuild_six_random_months(md, rc, built):
    trades_by_key, skip_log = built
    months = _random_months(md)
    checked = 0
    for m in months:
        r = rc.loc[m]
        ngcb_exit = next_session(r["ngcb_public"])  # close of session after NGCB release

        # --- Sleeve A
        zA = hand_z(md, "excess_natl", m)
        entry = next_session(r["opsnet_public"])  # 17:00 info -> next session open
        tA = _by_month(trades_by_key["A"]).get(m)
        if ngcb_exit <= entry:
            assert tA is None
        else:
            assert tA.info_ts == pd.Timestamp(f"{r['opsnet_public'].date()} 17:00", tz=TZ)
            assert tA.exit_rule == ("close_on", ngcb_exit)
            assert tA.meta["entry_session"] == entry
            assert tA.meta["z"] == pytest.approx(zA, abs=1e-9)
            assert tA.weight == pytest.approx(np.clip(zA, -2, 2), abs=1e-9)
            checked += 1

        # --- Sleeve B live (primary signal + lr_share_chg robustness)
        for key, col in (("B_live", "longrange_excess_natl"), ("B_lrshare", "lr_share_chg")):
            zB = hand_z(md, col, m)
            tB = _by_month(trades_by_key[key]).get(m)
            live = r["tfmsc_live_public"]
            # first NYSE session of month t+1
            assert live == _SESSIONS[_SESSIONS >= (pd.Period(m, "M") + 1).to_timestamp()][0]
            assert tB.info_ts == pd.Timestamp(f"{live.date()} 09:30", tz=TZ)
            assert tB.exit_rule == ("close_on", ngcb_exit)
            assert tB.meta["z"] == pytest.approx(zB, abs=1e-9)
            assert tB.weight == pytest.approx(np.clip(zB, -2, 2), abs=1e-9)
            checked += 1

        # --- Sleeve B conservative
        cons_entry = next_session(r["tfmsc_conservative_public"])
        tBc = _by_month(trades_by_key["B_cons"]).get(m)
        if ngcb_exit <= cons_entry:
            assert tBc is None
            assert {"sleeve": "B", "variant": "conservative_longrange_excess_natl",
                    "signal_month": m, "reason": "exit_before_entry"} in skip_log
        else:
            assert tBc.info_ts == pd.Timestamp(f"{r['tfmsc_conservative_public'].date()} 17:00", tz=TZ)
            checked += 1

        # --- Sleeve C (20 and 5 days)
        zC = hand_z(md, "hold_luck", m)
        c_entry = next_session(r["ngcb_public"])
        for key, n in (("C20", 20), ("C5", 5)):
            tC = _by_month(trades_by_key[key]).get(m)
            if np.isnan(zC) or abs(zC) <= 1:
                assert tC is None
            else:
                assert tC.weight == (1.0 if zC < -1 else -1.0)
                assert tC.info_ts == pd.Timestamp(f"{r['ngcb_public'].date()} 17:00", tz=TZ)
                assert tC.exit_rule == ("hold_days", n)
                assert tC.meta["entry_session"] == c_entry
                assert tC.meta["exit_session"] == shift_sessions(c_entry, n)
                checked += 1
    assert checked >= 18  # we actually verified a meaningful number of trades


def test_model_data_dates_match_release_calendar(md, rc):
    dev = md[md["month"] <= DEV_MONTH]
    for c in ("opsnet_public", "ngcb_public", "tfmsc_live_public", "tfmsc_conservative_public"):
        assert (pd.to_datetime(dev[c]).to_numpy() == rc.loc[dev["month"], c].to_numpy()).all(), c


def test_every_trade_z_matches_hand_z(md, built):
    trades_by_key, _ = built
    col = {"A": "excess_natl", "B_live": "longrange_excess_natl", "B_cons": "longrange_excess_natl",
           "B_lrshare": "lr_share_chg", "C20": "hold_luck", "C5": "hold_luck"}
    for key, trades in trades_by_key.items():
        for t in trades:
            assert t.meta["z"] == pytest.approx(hand_z(md, col[key], t.signal_month), abs=1e-9), (key, t.signal_month)
            raw = float(md.loc[md["month"] == t.signal_month, col[key]].iloc[0])
            assert t.meta["raw_signal"] == pytest.approx(raw)


# ---------------------------------------------------------------------------------------------
# 2. z is past-only and excludes COVID
# ---------------------------------------------------------------------------------------------
def test_future_values_do_not_change_earlier_trades(md):
    """Corrupt everything from 2021-01 onward: trades for months < 2021-01 must be identical."""
    base = sleeves.build_sleeve_A(md)
    bad = md.copy()
    bad.loc[bad["month"] >= "2021-01", "excess_natl"] = 1e6
    after = sleeves.build_sleeve_A(bad)
    early = lambda tr: [(t.signal_month, t.weight, t.meta["z"]) for t in tr if t.signal_month < "2021-01"]
    assert early(base) == early(after)


def test_own_month_value_not_in_its_history(md):
    """past_only: shifting x_t by +d moves z_t by exactly d/std(hist) (hist excludes x_t)."""
    m = "2019-06"
    base = _by_month(sleeves.build_sleeve_A(md))[m].meta["z"]
    bumped = md.copy()
    bumped.loc[bumped["month"] == m, "excess_natl"] += 5.0
    z2 = _by_month(sleeves.build_sleeve_A(bumped))[m].meta["z"]
    hist = md.loc[(md["month"] < m) & (md["covid_flag"] == 0), "excess_natl"].dropna()
    assert z2 - base == pytest.approx(5.0 / hist.std(ddof=1), abs=1e-9)


def test_covid_values_never_enter_z(md, built):
    trades_by_key, _ = built
    bad = md.copy()
    covid = bad["covid_flag"] == 1
    for c in ("excess_natl", "longrange_excess_natl", "lr_share_chg", "hold_luck"):
        bad.loc[covid, c] = 1e9
    rebuilt, _ = sleeves.build_all_sleeves(bad)
    for key in trades_by_key:
        a = [(t.signal_month, t.weight, round(t.meta["z"], 12)) for t in trades_by_key[key]]
        b = [(t.signal_month, t.weight, round(t.meta["z"], 12)) for t in rebuilt[key]]
        assert a == b, key
    covid_months = set(md.loc[covid, "month"])
    for trades in trades_by_key.values():
        assert not covid_months & {t.signal_month for t in trades}


# ---------------------------------------------------------------------------------------------
# 3. Skips, weights, dev-only, flags, Trade contract
# ---------------------------------------------------------------------------------------------
def test_trades_plus_skips_cover_all_dev_months(md, built):
    trades_by_key, skip_log = built
    skips = pd.DataFrame(skip_log)
    n_dev = (md["month"] <= DEV_MONTH).sum()
    variant = {"A": ("A", "base"), "B_live": ("B", "live_longrange_excess_natl"),
               "B_cons": ("B", "conservative_longrange_excess_natl"), "B_lrshare": ("B", "live_lr_share_chg"),
               "C20": ("C", "hold20"), "C5": ("C", "hold5")}
    for key, (sl, var) in variant.items():
        s = skips[(skips["sleeve"] == sl) & (skips["variant"] == var)]
        assert len(s) + len(trades_by_key[key]) == n_dev, key
        assert not set(s["signal_month"]) & {t.signal_month for t in trades_by_key[key]}
        # COVID skip count = all 28 dev COVID months; z_nan = 2015 + 2016 (24 months: 12 NaN raw + 12 warm-up)
        assert (s["reason"] == "covid_month").sum() == int(md.loc[md["month"] <= DEV_MONTH, "covid_flag"].sum())
        assert (s["reason"] == "z_nan").sum() == 24, key


def test_weights_capped_and_c_is_contrarian(built):
    trades_by_key, _ = built
    for key in ("A", "B_live", "B_cons", "B_lrshare"):
        for t in trades_by_key[key]:
            assert abs(t.weight) <= 2.0
            assert t.weight == pytest.approx(max(-2.0, min(2.0, t.meta["z"])))
    assert any(abs(t.weight) == 2.0 for t in trades_by_key["B_lrshare"])  # cap actually exercised
    for key in ("C20", "C5"):
        for t in trades_by_key[key]:
            assert abs(t.meta["z"]) > 1 and t.weight == -np.sign(t.meta["z"])


def test_no_zero_weight_trades_real_data(built):
    for trades in built[0].values():
        assert all(t.weight != 0 for t in trades)


# Round 1 finding (fixed in round 2): ENGINE_SPEC decision 5 'Weight 0 is not a trade'.
def test_exact_zero_z_is_not_emitted_as_trade(md):
    syn = md[md["month"] <= "2016-12"].copy().reset_index(drop=True)
    syn["covid_flag"] = 0
    syn["excess_natl"] = [np.nan] * 12 + [1.0, -1.0] * 6 + [0.0] * 0  # 2016: 12 values mean 0
    extra = md[md["month"] == "2017-01"].copy()
    extra["covid_flag"] = 0
    extra["excess_natl"] = 0.0  # z = (0 - 0)/std = 0 exactly
    syn = pd.concat([syn, extra], ignore_index=True)
    trades = sleeves.build_sleeve_A(syn)
    assert all(t.weight != 0 for t in trades)


def test_signal_months_dev_only(built):
    for trades in built[0].values():
        assert max(t.signal_month for t in trades) <= DEV_MONTH


# Round 1 finding (fixed in round 2): no planned trade may ENTER after DEV_END.
def test_entry_sessions_dev_only(built):
    for key, trades in built[0].items():
        late = [t.signal_month for t in trades if t.meta["entry_session"] > pd.Timestamp(DEV_END)]
        assert not late, (key, late)


def test_trade_fields_match_engine_spec(built):
    from src.lib.engine import Trade
    assert [f.name for f in dataclasses.fields(Trade)] == ["sleeve", "signal_month", "info_ts", "exit_rule", "weight", "meta"]
    for key, trades in built[0].items():
        for t in trades:
            assert isinstance(t, Trade)
            assert str(t.info_ts.tz) == TZ
            assert t.info_ts.strftime("%H:%M") in ("09:30", "17:00")
            assert isinstance(t.weight, float) and np.isfinite(t.weight)
            kind, val = t.exit_rule
            if key.startswith("C"):
                assert kind == "hold_days" and val in (5, 20)
            else:
                assert kind == "close_on" and isinstance(val, pd.Timestamp) and val.tz is None
                assert val == t.meta["exit_session"] > t.meta["entry_session"]
            assert t.meta["signal_month"] == t.signal_month
            assert {"z", "raw_signal", "flags"} <= set(t.meta)
            assert t.meta["flags"]["covid_month"] is False
            assert t.meta["flags"]["mgm_bid_overlap"] in (True, False)
            # info must be public no later than the planned entry session open
            assert t.info_ts.tz_localize(None).normalize() <= t.meta["entry_session"]


def test_mgm_bid_flag(md, built, monkeypatch):
    # Real bid window is 2026-06..2026-09 -> no dev trade can overlap it.
    for trades in built[0].values():
        assert not any(t.meta["flags"]["mgm_bid_overlap"] for t in trades)
    # Synthetic window [2019-04-25, 2019-04-26]: overlap must be closed-interval on [entry, exit].
    win = [(pd.Timestamp("2019-04-25"), pd.Timestamp("2019-04-26"))]
    monkeypatch.setattr(sleeves, "_load_mgm_bid_windows", lambda path=None: win)
    for t in sleeves.build_sleeve_A(md):
        e, x = t.meta["entry_session"], t.meta["exit_session"]
        assert t.meta["flags"]["mgm_bid_overlap"] == (e <= win[0][1] and x >= win[0][0])
    assert any(t.meta["flags"]["mgm_bid_overlap"] for t in sleeves.build_sleeve_A(md))


def test_timing_variants_sleeve_A(md, rc):
    m = "2018-09"
    r = rc.loc[m]
    opt = _by_month(sleeves.build_sleeve_A(md, {"timing": "optimistic"}))[m]
    con = _by_month(sleeves.build_sleeve_A(md, {"timing": "conservative"}))[m]
    assert opt.info_ts == pd.Timestamp(f"{r['opsnet_public'].date()} 09:30", tz=TZ)
    assert opt.meta["entry_session"] == r["opsnet_public"]
    nxt = next_session(r["opsnet_public"])
    assert con.info_ts == pd.Timestamp(f"{nxt.date()} 10:00", tz=TZ)
    assert con.meta["entry_session"] == nxt
    assert opt.weight == con.weight  # timing does not change the signal


def test_planned_csvs_on_disk_match_rebuild(built):
    trades_by_key, _ = built
    for key, trades in trades_by_key.items():
        df = pd.read_csv(TABLES / f"trades_planned_{key}.csv")
        assert len(df) == len(trades), key
        assert not [c for c in df.columns if "ret" in c.lower() or "pnl" in c.lower()]
        assert df["signal_month"].tolist() == [t.signal_month for t in trades]
        assert np.allclose(df["weight"], [t.weight for t in trades])
        assert pd.to_datetime(df["exit_session"]).tolist() == [t.meta["exit_session"] for t in trades]



# =============================================================================================
# ROUND 2 -- independent re-check after the round-1 fixes
# =============================================================================================
# Each planned table: (sleeve, builder variant label, signal column, date column, base clock, exit kind)
KEYS = {
    "A":         ("A", "base",                               "excess_natl",           "opsnet_public",             "17:00", "close_on"),
    "B_live":    ("B", "live_longrange_excess_natl",         "longrange_excess_natl", "tfmsc_live_public",         "09:30", "close_on"),
    "B_cons":    ("B", "conservative_longrange_excess_natl", "longrange_excess_natl", "tfmsc_conservative_public", "17:00", "close_on"),
    "B_lrshare": ("B", "live_lr_share_chg",                  "lr_share_chg",          "tfmsc_live_public",         "09:30", "close_on"),
    "C20":       ("C", "hold20",                             "hold_luck",             "ngcb_public",               "17:00", 20),
    "C5":        ("C", "hold5",                              "hold_luck",             "ngcb_public",               "17:00", 5),
}
DEV_END_TS = pd.Timestamp(DEV_END)


def _build(md, key, params=None):
    """Call the builder behind one planned-table key (same kwargs as the CLI)."""
    if key == "A":
        return sleeves.build_sleeve_A(md, params)
    if key.startswith("B"):
        version = "conservative" if key == "B_cons" else "live"
        signal = "lr_share_chg" if key == "B_lrshare" else "longrange_excess_natl"
        return sleeves.build_sleeve_B(md, version=version, signal=signal, params=params)
    return sleeves.build_sleeve_C(md, hold_days=KEYS[key][5], params=params)


def hand_trade(md, rc, key, m, timing="base"):
    """
    Rebuild one trade purely from the written rules (ANALYSIS_PLAN 'Timing conventions' + 'Step 2').
    Returns (reason, None) for a skipped month or (None, dict) for a trade. The skip ORDER follows the
    builder's documented order, but every date / z / weight is computed here independently.
    """
    _, _, col, date_col, clock, exit_kind = KEYS[key]
    row = md.loc[md["month"] == m].iloc[0]
    if int(row["covid_flag"]) == 1:
        return "covid_month", None
    z = hand_z(md, col, m)
    if np.isnan(z):
        return "z_nan", None
    pub = rc.loc[m, date_col]
    if exit_kind != "close_on":                         # Sleeve C: discrete contrarian position
        if abs(z) <= 1:
            return "no_signal", None
        weight = 1.0 if z < -1 else -1.0
    # info_ts and entry session (17:00 info -> next session open; 09:30 info -> that session)
    if timing == "optimistic":
        info, entry = pd.Timestamp(f"{pub.date()} 09:30", tz=TZ), pub
    elif timing == "conservative":
        entry = next_session(pub)
        info = pd.Timestamp(f"{entry.date()} 10:00", tz=TZ)
    elif clock == "17:00":
        info, entry = pd.Timestamp(f"{pub.date()} 17:00", tz=TZ), next_session(pub)
    else:
        info, entry = pd.Timestamp(f"{pub.date()} 09:30", tz=TZ), pub
    if entry > DEV_END_TS:
        return "entry_after_dev_end", None
    if exit_kind == "close_on":
        exit_s = next_session(rc.loc[m, "ngcb_public"])
        if exit_s <= entry:
            return "exit_before_entry", None
        if exit_s > DEV_END_TS:                          # D20: whole window must be dev
            return "straddles_holdout", None
        weight = float(np.clip(z, -2, 2))
        if weight == 0.0:
            return "zero_weight", None
        rule = ("close_on", exit_s)
    else:
        exit_s = shift_sessions(entry, exit_kind)
        if exit_s > DEV_END_TS:                          # D20: whole window must be dev
            return "straddles_holdout", None
        rule = ("hold_days", exit_kind)
    return None, dict(info_ts=info, entry=entry, exit=exit_s, rule=rule, weight=weight, z=z)


def _round2_months(md):
    """6 random dev months (different seed from round 1) from the tradeable dev range."""
    dev = md[(md["month"] >= "2017-01") & (md["month"] <= DEV_MONTH) & (md["covid_flag"] == 0)]
    return sorted(dev["month"].sample(6, random_state=777).tolist())


@pytest.mark.parametrize("timing", ["base", "optimistic", "conservative"])
def test_r2_hand_rebuild_six_random_months_all_sleeves_all_timings(md, rc, timing):
    months = _round2_months(md) + ["2024-10", "2024-11", "2024-12"]   # + the dev/holdout boundary
    n_trades = 0
    for key in KEYS:
        got = _by_month(_build(md, key, {"timing": timing}))
        for m in months:
            reason, exp = hand_trade(md, rc, key, m, timing)
            t = got.get(m)
            if exp is None:
                assert t is None, (key, m, timing, reason)
                continue
            assert t is not None, (key, m, timing)
            assert t.info_ts == exp["info_ts"], (key, m, timing)
            assert t.meta["entry_session"] == exp["entry"], (key, m, timing)
            assert t.meta["exit_session"] == exp["exit"], (key, m, timing)
            assert t.exit_rule == exp["rule"], (key, m, timing)
            assert t.weight == pytest.approx(exp["weight"], abs=1e-9)
            assert t.meta["z"] == pytest.approx(exp["z"], abs=1e-9)
            n_trades += 1
    assert n_trades >= 25  # really exercised (not a vacuous loop)


def test_r2_public_dates_are_sessions_and_after_month_end(rc):
    dev = rc.loc[rc.index <= DEV_MONTH]
    month_end = pd.PeriodIndex(dev.index, freq="M").to_timestamp(how="end").normalize()
    for c in ("opsnet_public", "ngcb_public", "tfmsc_live_public", "tfmsc_conservative_public"):
        assert dev[c].isin(_SESSIONS).all(), c
        assert (dev[c].to_numpy() > month_end.to_numpy()).all(), c   # no look-ahead in the calendar


def test_r2_skip_reasons_match_hand_rules_exactly(md, rc):
    """Every dev month lands in exactly one bucket (trade or one reason) and it agrees with hand_trade."""
    dev_months = md.loc[md["month"] <= DEV_MONTH, "month"].tolist()
    _, skip_log = sleeves.build_all_sleeves(md)
    skips = pd.DataFrame(skip_log)
    for key, (sl, var, *_rest) in KEYS.items():
        got = skips[(skips["sleeve"] == sl) & (skips["variant"] == var)].set_index("signal_month")["reason"]
        assert got.index.is_unique, key
        for m in dev_months:
            reason, _ = hand_trade(md, rc, key, m)
            assert got.get(m) == reason, (key, m, got.get(m), reason)


def test_r2_known_counts(built):
    """Pin counts so a silent change shows up. Round 3: D20-corrected (was A/B_live/B_lrshare 67, C20 32)."""
    trades_by_key, skip_log = built
    assert {k: len(v) for k, v in trades_by_key.items()} == {
        "A": 66, "B_live": 66, "B_cons": 1, "B_lrshare": 66, "C20": 31, "C5": 32}
    s = pd.DataFrame(skip_log)
    assert (s["reason"] == "zero_weight").sum() == 0       # real data never hits z == 0 exactly
    assert set(s["reason"]) <= {"covid_month", "z_nan", "missing_release_date", "no_signal",
                                "entry_after_dev_end", "exit_before_entry", "zero_weight",
                                "straddles_holdout"}


def test_r2_entry_boundary_is_inclusive(md):
    """Round 3 (D20) rewrite: entry 2024-12-30 + exit 2024-12-31 is kept (both ends inclusive);
    exit 2025-01-02 -> straddles_holdout; entry 2025-01-02 -> entry_after_dev_end."""
    syn = md.copy()
    m = "2024-10"
    syn.loc[syn["month"] == m, "opsnet_public"] = "2024-12-27"   # 17:00 -> entry 2024-12-30
    syn.loc[syn["month"] == m, "ngcb_public"] = "2024-12-30"     # exit = close of 2024-12-31
    t = _by_month(sleeves.build_sleeve_A(syn)).get(m)
    assert t is not None and t.meta["entry_session"] == pd.Timestamp("2024-12-30")
    assert t.meta["exit_session"] == pd.Timestamp("2024-12-31")
    syn.loc[syn["month"] == m, "ngcb_public"] = "2024-12-31"     # exit 2025-01-02 -> straddles
    log = []
    assert m not in _by_month(sleeves.build_sleeve_A(syn, skip_log=log))
    assert {"sleeve": "A", "variant": "base", "signal_month": m, "reason": "straddles_holdout"} in log
    syn.loc[syn["month"] == m, "opsnet_public"] = "2024-12-31"   # 17:00 -> entry 2025-01-02
    syn.loc[syn["month"] == m, "ngcb_public"] = "2025-01-10"
    log = []
    assert m not in _by_month(sleeves.build_sleeve_A(syn, skip_log=log))
    assert {"sleeve": "A", "variant": "base", "signal_month": m, "reason": "entry_after_dev_end"} in log


def test_r2_params_plumb_through(md):
    m = "2019-06"
    # min_periods=24: 2015 has NaN yoy, then 24 warm-up months -> first z in 2018-01
    tr24 = sleeves.build_sleeve_A(md, {"min_periods": 24})
    assert min(t.signal_month for t in tr24) == "2018-01"
    assert _by_month(tr24)[m].meta["z"] == pytest.approx(hand_z(md, "excess_natl", m, min_periods=24), abs=1e-12)
    # past_only=False: x_t is part of its own history
    hist = md.loc[(md["month"] <= m) & (md["covid_flag"] == 0), "excess_natl"].dropna().to_numpy(float)
    x = float(md.loc[md["month"] == m, "excess_natl"].iloc[0])
    z_incl = (x - hist.mean()) / hist.std(ddof=1)
    assert _by_month(sleeves.build_sleeve_A(md, {"past_only": False}))[m].meta["z"] == pytest.approx(z_incl, abs=1e-12)
    # z_cap and threshold_k
    assert all(abs(t.weight) <= 0.5 for t in sleeves.build_sleeve_A(md, {"z_cap": 0.5}))
    for t in sleeves.build_sleeve_C(md, 20, {"threshold_k": 1.5}):
        assert abs(t.meta["z"]) > 1.5


def test_r2_builders_do_not_mutate_input(md):
    before = md.copy(deep=True)
    sleeves.build_all_sleeves(md)
    pd.testing.assert_frame_equal(md, before)


def test_r2_planned_csv_round_trip(built):
    """CSV info_ts keeps the ET offset; CSV entry sessions equal the in-memory trades and are dev."""
    for key, trades in built[0].items():
        df = pd.read_csv(TABLES / f"trades_planned_{key}.csv")
        ts = pd.to_datetime(df["info_ts"], utc=True).dt.tz_convert(TZ)
        assert ts.tolist() == [t.info_ts for t in trades], key
        assert pd.to_datetime(df["entry_session"]).tolist() == [t.meta["entry_session"] for t in trades]
        assert (pd.to_datetime(df["entry_session"]) <= DEV_END_TS).all()
        assert (df["weight"] != 0).all() and (df["covid_flag"] == 0).all()


def test_r2_weight_signs(built):
    for key, trades in built[0].items():
        for t in trades:
            if key.startswith("C"):
                assert t.weight in (1.0, -1.0)
            else:
                assert np.sign(t.weight) == np.sign(t.meta["z"])   # long if z>0, short if z<0 (HANDOFF A)


# ---------------------------------------------------------------------------------------------
# ROUND 2 FINDING -- decision D20 (docs/DECISIONS.md; notes/ANALYSIS_PLAN.md 'DEV/HOLDOUT BOUNDARY';
# notes/ENGINE_SPEC.md item 6; all written 03:15, binding, and naming "sleeve trade lists"):
# a trade is dev only if its ENTIRE window (entry through exit close) is <= 2024-12-31; straddlers
# must be dropped and counted as 'straddles_holdout'. sleeves.py checks only the ENTRY session.
# ---------------------------------------------------------------------------------------------
# Round 3: fixed by the builder -> xfail markers removed, these are now ordinary regression tests.
def test_r2_whole_window_dev_only_D20(built):
    late = {k: [t.signal_month for t in tr if t.meta["exit_session"] > DEV_END_TS] for k, tr in built[0].items()}
    assert not any(late.values()), late


def test_r2_straddles_are_counted_D20(built):
    assert "straddles_holdout" in {s["reason"] for s in built[1]}


def test_r2_document_which_trades_straddle(built):
    """Round 2 recorded the straddlers (A/B_live/B_lrshare 2024-11, C20 2024-10). Round 3: they must be gone
    from the trades AND be logged as straddles_holdout -- exactly those four, nothing more."""
    late = {k: sorted(t.signal_month for t in tr if t.meta["exit_session"] > DEV_END_TS) for k, tr in built[0].items()}
    assert not any(late.values()), late
    got = sorted((s["variant"], s["signal_month"]) for s in built[1] if s["reason"] == "straddles_holdout")
    assert got == sorted([("base", "2024-11"), ("live_longrange_excess_natl", "2024-11"),
                          ("live_lr_share_chg", "2024-11"), ("hold20", "2024-10")])


# =============================================================================================
# ROUND 3 -- re-check after the D20 fix (exit session must also be <= DEV_END)
# =============================================================================================
TIMINGS = ["base", "optimistic", "conservative"]


def _skip_variant(key, timing):
    """Label the builder writes in the skip log (Sleeve A uses the timing name; B/C use their own label)."""
    return timing if key == "A" else KEYS[key][1]


def _build_logged(md, key, params, log):
    """Like _build, but also collects the skip log."""
    if key == "A":
        return sleeves.build_sleeve_A(md, params, skip_log=log)
    if key.startswith("B"):
        version = "conservative" if key == "B_cons" else "live"
        signal = "lr_share_chg" if key == "B_lrshare" else "longrange_excess_natl"
        return sleeves.build_sleeve_B(md, version=version, signal=signal, params=params, skip_log=log)
    return sleeves.build_sleeve_C(md, hold_days=KEYS[key][5], params=params, skip_log=log)


def _round3_months(md):
    """6 fresh random dev months (new seed) + the last 3 dev months, where D20 bites."""
    dev = md[(md["month"] >= "2017-01") & (md["month"] <= DEV_MONTH) & (md["covid_flag"] == 0)]
    return sorted(dev["month"].sample(6, random_state=31337).tolist()) + ["2024-10", "2024-11", "2024-12"]


@pytest.mark.parametrize("timing", TIMINGS)
def test_r3_every_dev_month_every_sleeve_matches_hand_rules(md, rc, timing):
    """ALL 120 dev months x 6 tables: the builder's trade (dates, rule, weight, z) or its skip reason
    must equal the independent hand rebuild. Covers the 6 random months and much more."""
    dev_months = md.loc[md["month"] <= DEV_MONTH, "month"].tolist()
    for key in KEYS:
        log = []
        got = _by_month(_build_logged(md, key, {"timing": timing}, log))
        reasons = {s["signal_month"]: s["reason"] for s in log}
        assert len(reasons) == len(log), key                         # one skip per month at most
        assert {s["variant"] for s in log} <= {_skip_variant(key, timing)}
        for m in dev_months:
            reason, exp = hand_trade(md, rc, key, m, timing)
            t = got.get(m)
            if exp is None:
                assert t is None and reasons.get(m) == reason, (key, m, timing, reasons.get(m), reason)
                continue
            assert m not in reasons and t is not None, (key, m, timing)
            assert (t.info_ts, t.meta["entry_session"], t.meta["exit_session"], t.exit_rule) == \
                   (exp["info_ts"], exp["entry"], exp["exit"], exp["rule"]), (key, m, timing)
            assert t.weight == pytest.approx(exp["weight"], abs=1e-9)
            assert t.meta["z"] == pytest.approx(exp["z"], abs=1e-9)


def test_r3_six_random_months_printed_by_hand(md, rc):
    """Spell out the hand rebuild for 6 fresh random months (base timing) so a reader can eyeball it."""
    lines = []
    for m in _round3_months(md):
        for key in KEYS:
            reason, exp = hand_trade(md, rc, key, m)
            t = _by_month(_build(md, key)).get(m)
            if exp is None:
                assert t is None, (key, m)
                lines.append(f"{m} {key:9s} SKIP {reason}")
            else:
                assert t.meta["entry_session"] == exp["entry"] and t.meta["exit_session"] == exp["exit"]
                lines.append(f"{m} {key:9s} info={exp['info_ts']} entry={exp['entry'].date()} "
                             f"exit={exp['exit'].date()} w={exp['weight']:+.3f} z={exp['z']:+.3f}")
    print("\n" + "\n".join(lines))
    assert any("SKIP straddles_holdout" in ln for ln in lines)   # boundary months really hit D20


@pytest.mark.parametrize("params", [{"timing": t} for t in TIMINGS] +
                         [{"min_periods": 24}, {"past_only": False}, {"threshold_k": 1.5}, {"z_cap": 1.0}])
def test_r3_whole_window_dev_only_for_every_variant(md, params):
    """D20 under every timing / parameter variant: entry AND exit sessions <= 2024-12-31."""
    trades_by_key, skip_log = sleeves.build_all_sleeves(md, params)
    for key, trades in trades_by_key.items():
        for t in trades:
            assert t.meta["entry_session"] <= DEV_END_TS and t.meta["exit_session"] <= DEV_END_TS, (key, t.signal_month)
            assert t.meta["exit_session"] > t.meta["entry_session"]
            assert t.signal_month <= DEV_MONTH
    assert all(s["signal_month"] <= DEV_MONTH for s in skip_log)


def test_r3_C_exit_is_n_sessions_after_entry_and_matches_engine_calendar(built):
    """hold_days exit: the engine resolves shift_trading_days(d0, n); sleeves' planned exit must agree,
    and also agree with a plain count of NYSE sessions (independent calendar)."""
    from src.lib import calendar as cal
    for key, n in (("C20", 20), ("C5", 5)):
        for t in built[0][key]:
            e = t.meta["entry_session"]
            assert t.meta["exit_session"] == cal.shift_trading_days(e, n) == shift_sessions(e, n)
            assert ((_SESSIONS > e) & (_SESSIONS <= t.meta["exit_session"])).sum() == n


def test_r3_info_never_after_entry_open_and_never_before_release(built, rc):
    """No look-ahead: info_ts is on/after the release date that feeds it, and the planned entry is the
    first session whose open is at/after info_ts (17:00 -> next session; 09:30 -> same session)."""
    col = {k: v[3] for k, v in KEYS.items()}
    for key, trades in built[0].items():
        for t in trades:
            pub = rc.loc[t.signal_month, col[key]]
            assert t.info_ts.tz_localize(None).normalize() >= pub, (key, t.signal_month)
            open_ts = pd.Timestamp(f"{t.meta['entry_session'].date()} 09:30", tz=TZ)
            assert open_ts >= t.info_ts, (key, t.signal_month)
            prev = _SESSIONS[_SESSIONS.get_loc(t.meta["entry_session"]) - 1]   # no needless delay
            assert pd.Timestamp(f"{prev.date()} 09:30", tz=TZ) < t.info_ts, (key, t.signal_month)


def test_r3_mgm_flag_closed_interval_on_C_exit_boundary(md, monkeypatch):
    """MGM-bid overlap for a hold_days trade: a window starting ON the planned exit session overlaps,
    one starting the next session does not (closed [entry, exit])."""
    trades = sleeves.build_sleeve_C(md, 20)
    t0 = trades[len(trades) // 2]
    ex = t0.meta["exit_session"]
    for start, expect in ((ex, True), (next_session(ex), False)):
        monkeypatch.setattr(sleeves, "_load_mgm_bid_windows", lambda path=None, s=start: [(s, pd.Timestamp.max)])
        t = _by_month(sleeves.build_sleeve_C(md, 20))[t0.signal_month]
        assert t.meta["flags"]["mgm_bid_overlap"] is expect, (start, expect)


def test_r3_real_corporate_events_mgm_window_outside_dev():
    """The real MGM exclude window (data/corporate_events.csv) starts after DEV_END, so the dev flag is
    always False -- recorded so nobody claims a with/without-MGM-bid comparison on dev data."""
    ev = pd.read_csv(DATA / "corporate_events.csv")
    mgm = ev[(ev["ticker"] == "MGM") & (ev["exclude_flag"] == 1)]
    assert len(mgm) >= 1
    assert (pd.to_datetime(mgm["start_date"]) > DEV_END_TS).all()


def test_r3_skip_reason_counts_report(built):
    """Pin the per-table skip-reason counts (base timing) -- the 'how many skipped for each reason' report."""
    got = pd.DataFrame(built[1]).groupby(["variant", "reason"]).size().to_dict()
    exp = {}
    for var in ("base", "live_longrange_excess_natl", "live_lr_share_chg"):
        exp.update({(var, "covid_month"): 28, (var, "z_nan"): 24, (var, "entry_after_dev_end"): 1,
                    (var, "straddles_holdout"): 1})
    cons = "conservative_longrange_excess_natl"
    exp.update({(cons, "covid_month"): 28, (cons, "z_nan"): 24, (cons, "entry_after_dev_end"): 2,
                (cons, "exit_before_entry"): 65})
    exp.update({("hold20", "covid_month"): 28, ("hold20", "z_nan"): 24, ("hold20", "no_signal"): 35,
                ("hold20", "entry_after_dev_end"): 1, ("hold20", "straddles_holdout"): 1})
    exp.update({("hold5", "covid_month"): 28, ("hold5", "z_nan"): 24, ("hold5", "no_signal"): 35,
                ("hold5", "entry_after_dev_end"): 1})
    assert got == exp


def test_r3_planned_csvs_whole_window_dev_and_no_returns():
    """On-disk tables: every entry AND exit session <= 2024-12-31, required columns present, no returns."""
    need = {"signal_month", "info_ts", "entry_session", "exit_session", "weight", "z"}
    exp_n = {"A": 66, "B_live": 66, "B_cons": 1, "B_lrshare": 66, "C20": 31, "C5": 32}
    for key, n in exp_n.items():
        df = pd.read_csv(TABLES / f"trades_planned_{key}.csv")
        assert need <= set(df.columns) and len(df) == n, key
        assert (pd.to_datetime(df["entry_session"]) <= DEV_END_TS).all(), key
        assert (pd.to_datetime(df["exit_session"]) <= DEV_END_TS).all(), key
        assert (df["signal_month"] <= DEV_MONTH).all() and df["signal_month"].is_unique, key
        assert not [c for c in df.columns if any(w in c.lower() for w in ("ret", "pnl", "price"))], key
        assert (df["weight"].abs() <= 2.0).all() and (df["weight"] != 0).all(), key


def test_r3_weight_cap_binds_where_hand_z_exceeds_two(md):
    """Every month whose hand z is beyond +/-2 becomes a trade with weight exactly +/-2 (cap, not drop)."""
    n = 0
    for key in ("A", "B_live", "B_lrshare"):
        col = KEYS[key][2]
        for t in _build(md, key):
            z = hand_z(md, col, t.signal_month)
            if abs(z) > 2:
                assert t.weight == 2.0 * np.sign(z)
                n += 1
    assert n >= 1
