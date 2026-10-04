"""
Independent verifier tests for contract C3 (sandbox/mft/events/signal_events.parquet, built by src/mft/events.py).

Focus: (1) info_ts is exactly the public time the v1 engine used, for every source;
       (2) direction / strength carry the sign of the sleeve weight correctly (long MGM+WYNN, short RRR+BYD when weight > 0);
       (3) period labels follow D20 (dev = entry AND exit on or before 2024-12-31);
       (4) no look-ahead (public before entry, before planned exit);
       (5) the saved file is reproducible from the builder.
Everything is recomputed from the RAW v1 trade files (read-only), not from the builder's own helpers, except the frozen
NYSE calendar in src.lib.calendar (which the v1 engine itself used).

Run:  python -m pytest tests/test_mft_mft_events.py -q
"""
import src  # noqa: F401  (always first: memory cap)

import numpy as np
import pandas as pd
import pytest

from src.config import RESULTS, ROOT, TZ
from src.lib.calendar import next_trading_day, session_open_close, shift_trading_days

EV_FILE = ROOT / "sandbox" / "mft" / "events" / "signal_events.parquet"
LISTS = ROOT / "sandbox" / "exec_redo" / "lists"
WEEKLY = ROOT / "sandbox" / "weekly_jets"
DEV_END = pd.Timestamp("2024-12-31")
LEG_SIGN = {"MGM": 1, "WYNN": 1, "RRR": -1, "BYD": -1}

pytestmark = pytest.mark.skipif(not EV_FILE.exists(), reason="signal_events.parquet not built yet")


# ------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def ev():
    return pd.read_parquet(EV_FILE)


@pytest.fixture(scope="module")
def one(ev):
    """One row per signal: the hedged MGM row (its direction = sign of the weight)."""
    return ev[(ev["variant"] == "hedged") & (ev["stock"] == "MGM")].set_index("event_id")


def _monthly_raw(sleeve):
    """v1 trades for a monthly sleeve straight from the saved files: dev list + rebuilt holdout list."""
    dev = pd.read_csv(RESULTS / "tables" / f"trades_{sleeve}.csv")
    dev = dev.rename(columns={"signal_month": "key"})[["key", "info_ts", "d0", "d1", "weight"]].assign(file="dev")
    hold = pd.read_csv(LISTS / f"planned_{sleeve}_holdout.csv")[["key", "info_ts", "d0", "d1", "weight"]].assign(file="holdout")
    raw = pd.concat([dev, hold], ignore_index=True)
    raw["event_id"] = sleeve + ":" + raw["key"].astype(str)
    raw["info_ts"] = pd.to_datetime(raw["info_ts"], utc=True)
    return raw.set_index("event_id")


def _weekly_raw(timing):
    parts = []
    for tag in ("dev", "holdout"):
        w = pd.read_csv(WEEKLY / f"trades_{tag}_{timing}_skip_2020-03_2021-11_z_40bp.csv").assign(file=tag)
        parts.append(w)
    w = pd.concat(parts, ignore_index=True)
    src_name = "weekly" if timing == "live" else "weekly_lag30"
    w["event_id"] = src_name + ":" + w["week"].astype(str)
    return w.set_index("event_id")


# ------------------------------------------------------------------ contract shape
def test_contract_columns_and_types(ev):
    req = ["source", "event_id", "info_ts", "stock", "direction", "strength", "planned_exit", "period", "variant"]
    assert all(c in ev.columns for c in req)
    assert ev[req].notna().all().all()
    assert str(ev["info_ts"].dt.tz) == "UTC" and str(ev["planned_exit"].dt.tz) == "UTC"
    assert set(ev["direction"].unique()) == {-1, 1}
    assert set(ev["period"].unique()) == {"dev", "test2025"}
    assert set(ev["variant"].unique()) == {"hedged", "unhedged"}
    assert set(ev["source"].unique()) == {"A", "B_live", "C20", "weekly", "weekly_lag30"}
    assert set(ev["stock"].unique()) == {"MGM", "WYNN", "RRR", "BYD"}
    assert not ev.duplicated(["event_id", "stock", "variant"]).any()


def test_rows_per_event(ev):
    h = ev[ev["variant"] == "hedged"]
    u = ev[ev["variant"] == "unhedged"]
    assert (h.groupby("event_id")["stock"].apply(lambda s: sorted(s)) .apply(tuple) == ("BYD", "MGM", "RRR", "WYNN")).all()
    assert (u.groupby("event_id")["stock"].apply(lambda s: sorted(s)).apply(tuple) == ("MGM", "WYNN")).all()
    assert set(h["event_id"]) == set(u["event_id"])
    assert h["event_id"].nunique() == 1040 and len(ev) == 6240


# ------------------------------------------------------------------ info_ts = the v1 engine's public time
@pytest.mark.parametrize("sleeve", ["A", "B_live", "C20"])
def test_monthly_info_ts_weight_entry_match_v1_files(one, sleeve):
    raw = _monthly_raw(sleeve)
    mine = one[one["source"] == sleeve]
    assert set(mine.index) == set(raw.index), "event set differs from the v1 trade lists"
    raw = raw.loc[mine.index]
    assert (mine["info_ts"] == raw["info_ts"]).all(), "info_ts differs from the v1 trade list"
    assert np.allclose(mine["weight"].values, raw["weight"].values, rtol=0, atol=1e-12)
    assert (mine["entry_session"] == pd.to_datetime(raw["d0"])).all()


@pytest.mark.parametrize("sleeve", ["A", "C20"])
def test_release_sleeves_public_1700_and_enter_next_session(one, sleeve):
    """D3 rule: date-only release is public from 17:00 ET; v1 enters at the NEXT session's open."""
    mine = one[one["source"] == sleeve]
    et = mine["info_ts"].dt.tz_convert(TZ)
    assert (et.dt.strftime("%H:%M") == "17:00").all()
    nxt = [next_trading_day(d.tz_localize(None).normalize()) for d in et]
    assert (pd.DatetimeIndex(nxt) == pd.DatetimeIndex(mine["entry_session"])).all()


def test_b_live_public_at_open_of_first_session_of_next_month(one):
    """B_live (live timing): public 09:30 ET on the first session of the month after the signal month; entry = that open."""
    mine = one[one["source"] == "B_live"]
    et = mine["info_ts"].dt.tz_convert(TZ)
    assert (et.dt.strftime("%H:%M") == "09:30").all()
    key = pd.to_datetime(mine.index.str.split(":").str[1] + "-01")
    first = [next_trading_day(k + pd.DateOffset(months=1), include_self=True) for k in key]
    assert (pd.DatetimeIndex(first) == pd.DatetimeIndex(et.dt.tz_localize(None).dt.normalize())).all()
    # the open of that session equals info_ts (contract decayed_signal uses info_ts < now, so it counts from 09:31 on)
    opens = [session_open_close(d)[0].tz_convert("UTC") for d in mine["entry_session"]]
    assert (pd.DatetimeIndex(opens) == pd.DatetimeIndex(mine["info_ts"])).all()


@pytest.mark.parametrize("timing,src_name,lag", [("live", "weekly", 1), ("cons30", "weekly_lag30", 30)])
def test_weekly_info_ts_matches_engine_rule(one, timing, src_name, lag):
    """weekly.py: pub = Sunday S + lag days, public from 17:00 ET; entry = first session strictly after pub; exit = 5th session."""
    raw = _weekly_raw(timing)
    mine = one[one["source"] == src_name]
    assert set(mine.index) == set(raw.index)
    raw = raw.loc[mine.index]
    pub = pd.to_datetime(raw["week"]) + pd.Timedelta(days=lag)
    want = (pub + pd.Timedelta(hours=17)).dt.tz_localize(TZ).dt.tz_convert("UTC")
    assert (mine["info_ts"].values == want.values).all()
    assert np.allclose(mine["weight"].values, raw["weight"].values, rtol=0, atol=1e-12)
    # the engine's entry is the first session strictly after the public DATE (17:00 => next open)
    nxt = pd.DatetimeIndex([next_trading_day(d) for d in pub])
    assert (nxt == pd.DatetimeIndex(pd.to_datetime(raw["entry"]))).all()
    assert (pd.DatetimeIndex(mine["entry_session"]) == pd.DatetimeIndex(pd.to_datetime(raw["entry"]))).all()
    # planned exit = close of the 5th session (entry + 4)
    ex = [shift_trading_days(d, 4) for d in pd.to_datetime(raw["entry"])]
    assert (pd.DatetimeIndex(ex) == pd.DatetimeIndex(pd.to_datetime(raw["exit"]))).all()
    closes = [session_open_close(d)[1].tz_convert("UTC") for d in pd.to_datetime(raw["exit"])]
    assert (pd.DatetimeIndex(closes) == pd.DatetimeIndex(mine["planned_exit"])).all()


def test_weekly_live_flag(one):
    assert one.loc[one["source"] == "weekly", "live_assumed"].all()
    assert not one.loc[one["source"] != "weekly", "live_assumed"].any()


def test_weekly_missing_weeks_only_at_dev_holdout_seam(one):
    """Documents a known gap: v1's weekly dev run drops trades needing 2025 prices and its holdout run keeps only
    entries >= 2025-01-01, so the one week whose 5-session hold straddles 2024-12-31 is absent from both files
    (live: week 2024-12-29; lag30: week 2024-11-24). No other non-COVID week is missing."""
    gaps = {}
    for s in ("weekly", "weekly_lag30"):
        wk = pd.to_datetime(one[one["source"] == s].index.str.split(":").str[1])
        full = pd.date_range(wk.min(), wk.max(), freq="7D")
        miss = [d for d in full.difference(wk) if not (pd.Timestamp("2020-03-01") <= d <= pd.Timestamp("2021-11-30"))]
        gaps[s] = [str(d.date()) for d in miss]
    assert gaps == {"weekly": ["2024-12-29"], "weekly_lag30": ["2024-11-24"]}


# ------------------------------------------------------------------ sign and strength
def test_direction_strength_signed_by_weight(ev):
    """Positive sleeve weight => long MGM, WYNN, short RRR, BYD; direction*strength = leg_sign * weight; strength = |weight|."""
    h = ev[ev["variant"] == "hedged"]
    leg = h["stock"].map(LEG_SIGN)
    assert np.allclose(h["direction"] * h["strength"], leg * h["weight"], rtol=0, atol=1e-12)
    assert np.allclose(h["strength"], h["weight"].abs(), rtol=0, atol=0)
    pos = h[h["weight"] > 0]
    assert (pos.loc[pos["stock"].isin(["MGM", "WYNN"]), "direction"] == 1).all()
    assert (pos.loc[pos["stock"].isin(["RRR", "BYD"]), "direction"] == -1).all()
    neg = h[h["weight"] < 0]
    assert (neg.loc[neg["stock"].isin(["MGM", "WYNN"]), "direction"] == -1).all()
    assert (neg.loc[neg["stock"].isin(["RRR", "BYD"]), "direction"] == 1).all()


def test_strength_ranges(one):
    for s in ("A", "B_live", "weekly", "weekly_lag30"):
        st = one.loc[one["source"] == s, "strength"]
        assert (st > 0).all() and (st <= 2.0).all()
    assert (one.loc[one["source"] == "C20", "strength"] == 1.0).all()


def test_holdout_sides_match_real_holdout_run(ev):
    """results/holdout/orderbook_costs.csv was written by the real one-time holdout run: same stocks and sides."""
    ob = pd.read_csv(RESULTS / "holdout" / "orderbook_costs.csv")
    ob = ob[(ob["cell"] == ob["cell"].iloc[0]) & (ob["event"] == "entry")]
    h = ev[(ev["variant"] == "hedged") & (ev["period"] == "test2025")]
    for sleeve in ("A", "B_live", "C20"):
        theirs = ob[ob["sleeve"] == sleeve].drop_duplicates(["signal_month", "symbol"])
        theirs = {(f"{sleeve}:{m}", s): (1 if side == "long" else -1)
                  for m, s, side in zip(theirs["signal_month"], theirs["symbol"], theirs["leg_side"])}
        mine = h[h["source"] == sleeve]
        mine = {(e, s): int(d) for e, s, d in zip(mine["event_id"], mine["stock"], mine["direction"])}
        assert mine == theirs, sleeve


def test_unhedged_equals_hedged_basket(ev):
    h = ev[(ev["variant"] == "hedged") & ev["stock"].isin(["MGM", "WYNN"])].set_index(["event_id", "stock"]).sort_index()
    u = ev[ev["variant"] == "unhedged"].set_index(["event_id", "stock"]).sort_index()
    cols = ["source", "info_ts", "direction", "strength", "planned_exit", "period", "weight"]
    pd.testing.assert_frame_equal(h[cols], u[cols])


# ------------------------------------------------------------------ periods (D20)
def test_period_d20_rule(one):
    exit_day = one["planned_exit"].dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()
    dev = (one["entry_session"] <= DEV_END) & (exit_day <= DEV_END)
    assert ((one["period"] == "dev") == dev).all()


def test_period_matches_source_file(one):
    """dev-file trades are 'dev'; holdout-file trades are 'test2025' (monthly lists include the D20 straddlers)."""
    for sleeve in ("A", "B_live", "C20"):
        raw = _monthly_raw(sleeve)
        lab = one.loc[raw.index, "period"]
        assert (lab[raw["file"] == "dev"] == "dev").all() and (lab[raw["file"] == "holdout"] == "test2025").all()
    for timing in ("live", "cons30"):
        raw = _weekly_raw(timing)
        lab = one.loc[raw.index, "period"]
        assert (lab[raw["file"] == "dev"] == "dev").all() and (lab[raw["file"] == "holdout"] == "test2025").all()


def test_period_counts(one):
    got = one.groupby(["source", "period"]).size().to_dict()
    assert got == {("A", "dev"): 72, ("A", "test2025"): 14, ("B_live", "dev"): 72, ("B_live", "test2025"): 21,
                   ("C20", "dev"): 33, ("C20", "test2025"): 7, ("weekly", "dev"): 324, ("weekly", "test2025"): 87,
                   ("weekly_lag30", "dev"): 319, ("weekly_lag30", "test2025"): 91}


def test_straddle_flag(one):
    info_day = one["info_ts"].dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()
    want = (info_day <= DEV_END) & (one["period"] == "test2025")
    assert (one["straddles_holdout"] == want).all()
    assert int(want.sum()) == 4


def test_mgm_bid_overlap_only_in_test(one):
    assert (one.loc[one["mgm_bid_overlap"], "period"] == "test2025").all()


# ------------------------------------------------------------------ look-ahead
def test_no_lookahead(ev, one):
    assert (ev["info_ts"] < ev["planned_exit"]).all()
    opens = pd.DatetimeIndex([session_open_close(d)[0].tz_convert("UTC") for d in one["entry_session"]])
    assert (one["info_ts"].values <= opens.values).all()
    # nothing public after the data end (minute bars end 2026-09-29), and nothing in the future of 'now'
    assert ev["info_ts"].max() < pd.Timestamp("2026-09-30", tz="UTC")
    assert ev["planned_exit"].max() <= pd.Timestamp("2026-09-30", tz="UTC")


def test_planned_exit_is_a_session_close_or_d48_open(one):
    for eid, row in one.iterrows():
        d = row["planned_exit"].tz_convert(TZ).tz_localize(None).normalize()
        o, c = session_open_close(d)
        want = o if row["exit_kind"] == "open" else c
        assert row["planned_exit"] == want.tz_convert("UTC"), eid
    assert one.loc[one["exit_kind"] == "open"].index.tolist() == ["B_live:2020-02"]


# ------------------------------------------------------------------ loader and reproducibility
def test_load_events_filters():
    from src.mft.events import load_events
    a = load_events("unhedged", "dev", ["A"])
    assert set(a["variant"]) == {"unhedged"} and set(a["period"]) == {"dev"} and set(a["source"]) == {"A"}
    assert len(a) == 72 * 2


def test_saved_file_is_reproducible(ev):
    from src.mft.events import build_events
    fresh = build_events()
    pd.testing.assert_frame_equal(fresh.reset_index(drop=True), ev.reset_index(drop=True), check_dtype=False)
