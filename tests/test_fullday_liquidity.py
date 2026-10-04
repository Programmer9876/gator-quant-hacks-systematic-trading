"""
Tests for the full-day liquidity work: src/step3c_holdout_book_pull.py (midday + trades windows) and
src/step3e_fullday_liquidity.py (worked orders, profile, D57 tiers).
No network and no money: Databento is replaced by a fake client, every file goes to pytest's tmp_path.

Run:  python -m pytest tests/test_fullday_liquidity.py -q
"""
import src  # noqa: F401  (memory guard - project rule)

import numpy as np
import pandas as pd
import pytest

import src.step3c_holdout_book_pull as pull
import src.step3e_fullday_liquidity as fd


# ------------------------------------------------------------------ step3c: windows, budget, trades
def _utc(w):
    return [t.strftime("%Y-%m-%d %H:%M") for t in w]


def test_midday_and_full_windows_fill_the_gap_between_am_and_pm():
    w = pull.day_windows("2025-06-10")                         # EDT = UTC-4
    assert _utc(w["midday"]) == ["2025-06-10 14:30", "2025-06-10 19:00"]            # 10:30-15:00 New York
    assert _utc(w["full"]) == ["2025-06-10 13:30", "2025-06-10 20:00"]              # 09:30-16:00
    assert w["am"][1] == w["midday"][0] and w["midday"][1] == w["pm"][0]            # no gap, no overlap
    w = pull.day_windows("2025-11-28", close_ny="13:00")       # early close, EST = UTC-5
    assert _utc(w["midday"]) == ["2025-11-28 15:30", "2025-11-28 17:00"]            # 10:30-12:00: the day is then complete
    assert w["am"][1] == w["midday"][0] and w["midday"][1] == w["pm"][0] and w["pm"][1] == w["full"][1]
    w = pull.day_windows("2025-03-10")                         # first day after the spring clock change
    assert _utc(w["midday"])[0] == "2025-03-10 14:30" and _utc(w["midday"])[1] == "2025-03-10 19:00"


def test_default_pull_is_still_am_and_pm_only():
    s = pull.session_table().iloc[:4]
    assert {t["window"] for t in pull.build_tasks(s)} == {"am", "pm"}
    assert {t["window"] for t in pull.build_tasks(s, pull.JOBS["midday"])} == {"midday"}
    assert {t["window"] for t in pull.build_tasks(s, pull.JOBS["trades"])} == {"am_trades", "pm_trades"}
    assert pull.JOBS["ampm"] == ("am", "pm")


def test_midday_prefix_is_a_separate_ledger(tmp_path):
    """'holdout_book_midday ' rows must not count against the first job's $15 cap, and vice versa."""
    log = tmp_path / "spend_log.csv"
    pd.DataFrame([{"timestamp": "t", "request": "holdout_book XNAS.ITCH mbp-10 2025-01-02 am", "cost": 10.0},
                  {"timestamp": "t", "request": "holdout_book_midday XNAS.ITCH mbp-10 2025-01-02 midday", "cost": 3.0},
                  {"timestamp": "t", "request": "holdout_book_midday trades XNAS.ITCH trades 2025-01-02 am_trades", "cost": 1.0}
                  ]).to_csv(log, index=False)
    first = pull.Budget(spend_log=log, job_cap=15.0, project_cap=125.0)
    mid = pull.Budget(spend_log=log, job_cap=20.0, project_cap=125.0, prefix=pull.MIDDAY_PREFIX)
    assert first.job_spent == pytest.approx(10.0)
    assert mid.job_spent == pytest.approx(4.0)                     # midday AND the trades pull share one job cap
    assert pull.MIDDAY_JOB_BUDGET_USD == 20.0 and pull.WINDOW_SPEC["am_trades"]["prefix"].startswith(pull.MIDDAY_PREFIX)
    assert not pull.MIDDAY_PREFIX.startswith(pull.LABEL_PREFIX)


def _fake_stream_frame(n_per_chunk=4):
    """mbp-10-like events with book columns, an 'action' column and trades; 3 chunks of 4 events. The 2nd/3rd chunk share a second."""
    ts = pd.to_datetime(["2025-06-10 11:00:00.1", "2025-06-10 11:00:00.2", "2025-06-10 11:00:01.5", "2025-06-10 11:00:01.6",
                         "2025-06-10 11:00:01.7", "2025-06-10 11:00:02.1", "2025-06-10 11:00:02.2", "2025-06-10 11:00:03.0",
                         "2025-06-10 11:00:03.1", "2025-06-10 11:00:03.2", "2025-06-10 11:00:04.0", "2025-06-10 11:00:04.9"])
    df = pd.DataFrame({"ts_event": ts.tz_localize("America/New_York"), "symbol": ["MGM"] * 12,
                       "action": list("ATACTACCTTAC"), "price": 30.0, "size": [0, 100, 0, 0, 50, 0, 0, 0, 200, 25, 0, 0]})
    for i in range(10):
        df[f"bid_px_{i:02d}"] = 30.0 - 0.01 * (i + 1) + np.arange(12) * 0.001
        df[f"ask_px_{i:02d}"] = 30.0 + 0.01 * (i + 1) + np.arange(12) * 0.001
        df[f"bid_sz_{i:02d}"] = 100 + np.arange(12)
        df[f"ask_sz_{i:02d}"] = 100 + np.arange(12)
    return df


def test_trade_seconds_counts_only_trade_records():
    t = pull.trade_seconds(_fake_stream_frame())
    # trades: event1 (100 @ 11:00:00), event4 (50 @ 11:00:01), event8 (200 @ 11:00:03), event9 (25 @ 11:00:03)
    assert list(t["tr_n"]) == [1, 1, 2] and list(t["tr_sh"]) == [100, 50, 225]
    assert t["tr_usd"].tolist() == pytest.approx([3000.0, 1500.0, 6750.0])
    assert str(t["tr_n"].dtype) == "int32" and str(t["tr_sh"].dtype) == "int64"


def test_snapshots_with_trades_add_columns_and_keep_old_format_without():
    df = _fake_stream_frame()
    plain = pull.to_snapshots(df)
    assert "tr_n" not in plain.columns                              # default format untouched
    snap = pull.to_snapshots(df, with_trades=True)
    assert list(snap.columns[:2]) == ["symbol", "ts_1s"] and list(snap.columns[-3:]) == ["tr_n", "tr_sh", "tr_usd"]
    assert len(snap) == len(plain) == 5 and snap["tr_sh"].sum() == 375
    assert (snap.drop(columns=pull.TRADE_COLS).reset_index(drop=True) == plain.reset_index(drop=True)).all().all()


def test_combine_parts_adds_trades_and_keeps_last_book_across_chunks():
    df = _fake_stream_frame()
    whole = pull.to_snapshots(df, with_trades=True)
    parts = [pull.to_snapshots(df.iloc[a:b], with_trades=True) for a, b in ((0, 3), (3, 7), (7, 12))]   # cut inside seconds
    joined = pull.combine_parts(parts)
    assert len(joined) == len(whole)
    pd.testing.assert_frame_equal(joined.reset_index(drop=True), whole.reset_index(drop=True), check_dtype=False)


class _StreamStore:
    def __init__(self, df):
        self.df = df

    def to_df(self, price_type="float", tz=None, count=None):
        assert count and count > 0                                    # long windows are always read in pieces
        return iter([self.df.iloc[i:i + 5].set_index("ts_event") for i in range(0, len(self.df), 5)])


class _StreamClient:
    """get_range(path=...) is the streaming path used by midday / trades windows."""

    def __init__(self, price, df, schema_seen):
        self.price, self.df, self.seen, self.n_cost, self.n_range = price, df, schema_seen, 0, 0
        outer = self

        class _Meta:
            def get_cost(self, **kw):
                outer.n_cost += 1
                outer.seen.append(("cost", kw["schema"], kw["start"], kw["end"]))
                return outer.price

        class _TS:
            def get_range(self, **kw):
                outer.n_range += 1
                assert kw.get("path") is not None               # goes straight to disk
                return _StreamStore(outer.df)

        self.metadata, self.timeseries = _Meta(), _TS()


def test_pull_midday_streams_logs_label_and_keeps_trades(tmp_path):
    seen = []
    client = _StreamClient(0.25, _fake_stream_frame(), seen)
    log = tmp_path / "spend_log.csv"
    budget = pull.Budget(spend_log=log, job_cap=20.0, project_cap=125.0, prefix=pull.MIDDAY_PREFIX)
    task = {"date": "2025-06-10", "close_ny": "16:00", "venue": "XNAS", "window": "midday"}
    assert pull.pull_one(client, budget, task, out_dir=tmp_path) == "ok"
    assert seen[0][0] == "cost" and seen[0][1] == "mbp-10"            # priced before downloading
    assert _utc((seen[0][2], seen[0][3])) == ["2025-06-10 14:30", "2025-06-10 19:00"]
    led = pd.read_csv(log)
    assert led["request"].iloc[0] == "holdout_book_midday XNAS.ITCH mbp-10 2025-06-10 midday"
    out = pd.read_parquet(pull.out_path("2025-06-10", "XNAS", "midday", tmp_path))
    assert out["tr_sh"].sum() == 375 and list(out.columns[-3:]) == ["tr_n", "tr_sh", "tr_usd"]
    assert not list(tmp_path.glob("*.dbn.zst"))                        # temporary download removed
    assert pull.pull_one(client, budget, task, out_dir=tmp_path) == "cached" and client.n_range == 1   # resumable


def test_pull_trades_window_uses_trades_schema_and_small_file(tmp_path):
    seen = []
    df = _fake_stream_frame()
    client = _StreamClient(0.01, df, seen)
    budget = pull.Budget(spend_log=tmp_path / "s.csv", job_cap=20.0, project_cap=125.0, prefix=pull.MIDDAY_PREFIX)
    task = {"date": "2025-06-10", "close_ny": "16:00", "venue": "XNYS", "window": "pm_trades"}
    pull.pull_one(client, budget, task, out_dir=tmp_path)
    assert seen[0][1] == "trades" and _utc((seen[0][2], seen[0][3])) == ["2025-06-10 19:00", "2025-06-10 20:00"]
    out = pd.read_parquet(pull.out_path("2025-06-10", "XNYS", "pm_trades", tmp_path))
    assert list(out.columns) == ["symbol", "ts_1s", "tr_n", "tr_sh", "tr_usd"]
    assert pd.read_csv(tmp_path / "s.csv")["request"].iloc[0].startswith("holdout_book_midday trades ")


def test_midday_job_cap_blocks_before_download(tmp_path):
    client = _StreamClient(25.0, _fake_stream_frame(), [])
    budget = pull.Budget(spend_log=tmp_path / "s.csv", job_cap=20.0, project_cap=125.0, prefix=pull.MIDDAY_PREFIX)
    task = {"date": "2025-06-10", "close_ny": "16:00", "venue": "XNAS", "window": "midday"}
    with pytest.raises(pull.BudgetError):
        pull.pull_one(client, budget, task, out_dir=tmp_path)
    assert client.n_range == 0


# ------------------------------------------------------------------ step3e: small helpers
def test_session_minutes_and_minute_volume():
    assert fd.session_minutes("16:00") == 390 and fd.session_minutes("13:00") == 210
    open_ns = pd.Timestamp("2025-06-10 09:30", tz="America/New_York").value
    ts = np.array([open_ns, open_ns + 59 * 10**9, open_ns + 60 * 10**9, open_ns + 5 * 60 * 10**9, open_ns - 10**9])
    v = fd.minute_volume(ts, np.array([1.0, 2.0, 4.0, 8.0, 100.0]), open_ns, 6)
    assert v.tolist() == [3.0, 4.0, 0.0, 0.0, 0.0, 8.0]              # the second before 09:30 is ignored


def test_state_at_uses_only_snapshots_that_ended_before_the_minute():
    ts = np.array([10, 20, 30], dtype="int64") * 10**9
    bp = np.array([[1.0], [2.0], [3.0]]); bs = np.array([[5.0], [6.0], [7.0]])
    book = (ts, bp, bs, bp + 1, bs)
    t = np.array([5, 11, 21, 31]) * 10**9
    b_px, b_sz, a_px, a_sz = fd.state_at(book, t)
    # at t=5 nothing yet; at t=11 the bucket 10 (ends at 11) is known; at t=21 bucket 20; at t=31 bucket 30
    assert np.isnan(b_px[0, 0]) and b_sz[0, 0] == 0
    assert b_px[:, 0][1:].tolist() == [1.0, 2.0, 3.0]
    # a snapshot labelled 20 ends at 21: at exactly t=20 it is NOT yet known
    assert fd.state_at(book, np.array([20 * 10**9]))[0][0, 0] == 1.0
    assert fd.state_at(None, t)[1].sum() == 0


def _book_rows(n, bid=(9.99, 9.98), ask=(10.01, 10.02), size=100):
    """n identical minutes of a 20-level two-venue book: venue 0 holds the levels, venue 1 is empty."""
    def arr(levels, fill):
        a = np.full((n, 20), fill, dtype=float)
        for i, p in enumerate(levels):
            a[:, i] = p
        return a
    bpx, apx = arr(bid, np.nan), arr(ask, np.nan)
    bsz = np.zeros((n, 20)); asz = np.zeros((n, 20))
    bsz[:, :len(bid)], asz[:, :len(ask)] = size, size
    return bpx, bsz, apx, asz


def test_book_metrics_spread_depth_and_crossed_minutes():
    bpx, bsz, apx, asz = _book_rows(3, bid=(9.995, 9.98), ask=(10.005, 10.02))
    apx[2, 0] = 9.95                                                # minute 2: the best ask is below the best bid -> crossed
    m = fd.book_metrics(bpx, bsz, apx, asz)
    assert m["valid"].tolist() == [True, True, False]
    assert m["mid"][0] == pytest.approx(10.0)
    assert m["hs_bps"][0] == pytest.approx(5.0)                     # (10.005 - 9.995) / 2 / 10 = 0.05% = 5 bps
    assert m["d10"][0] == pytest.approx((9.995 * 100 + 10.005 * 100) / 2)   # 9.98 / 10.02 are 20 bps away: outside 10 bps
    assert m["d25"][0] == pytest.approx((9.995 * 100 + 9.98 * 100 + 10.005 * 100 + 10.02 * 100) / 2)
    assert np.isnan(m["hs_bps"][2])


# ------------------------------------------------------------------ step3e: Side, POV, TWAP on a toy book
def _toy_side(n=4, valid=None, size=100, asks=(10.00, 10.02, 10.50), bids=(10.00, 9.98, 9.50), mid=10.0, sell=False):
    """n minutes of a one-venue book with a mid of 10: asks 10.00 / 10.02 / 10.50 x `size`; 25 bps limit = 10.025."""
    bpx, bsz, apx, asz = _book_rows(n, bid=bids, ask=asks, size=size)
    valid = np.ones(n, dtype=bool) if valid is None else np.asarray(valid)
    midv = np.full(n, mid)
    if sell:
        return fd.Side(bpx, bsz, midv, valid, "sell")
    return fd.Side(apx, asz, midv, valid, "buy")


def test_side_availability_respects_the_25bps_limit():
    s = _toy_side()
    assert s.avail[0] == pytest.approx(100 * 10.00 + 100 * 10.02)      # 10.50 is outside mid x 1.0025 = 10.025
    sell = _toy_side(sell=True)
    assert sell.avail[0] == pytest.approx(100 * 10.00 + 100 * 9.98)    # 9.50 is outside; sell side mirrors the buy side
    inv = _toy_side(valid=[False, True, True, True])
    assert inv.avail[0] == 0.0 and inv.avail[1] > 0                    # an untradable minute fills nothing


def test_shares_for_walks_best_prices_first():
    s = _toy_side()
    sh = s.shares_for(np.array([0, 1, 2]), np.array([1500.0, 1000.0, 0.0]))
    assert sh[0] == pytest.approx(100 + 500 / 10.02)                   # $1000 at 10.00, then $500 at 10.02
    assert sh[1] == pytest.approx(100.0) and sh[2] == 0.0
    assert fd._cost_bps(True, 1500.0, sh[0], 10.0) == pytest.approx((1500 / (sh[0] * 10.0) - 1) * 1e4)
    sell = _toy_side(sell=True)
    shs = sell.shares_for(np.array([0]), np.array([1500.0]))[0]
    assert shs == pytest.approx(100 + 500 / 9.98)
    assert fd._cost_bps(False, 1500.0, shs, 10.0) > 0                  # selling below the mid costs money too


def test_pov_completion_time_and_cost():
    s = _toy_side(n=4)
    vol = np.full(4, 10_000.0)
    rows = np.arange(4)
    path = fd.pov_path(s, vol, rows, 0.10)                             # $1000 per minute; the book offers $2002
    assert path["f"].tolist() == pytest.approx([1000.0] * 4) and path["cum_f"][-1] == pytest.approx(4000.0)
    r = fd.pov_order(s, path, 2500.0, arrival_mid=10.0)
    assert r["completed"] and r["ttc_min"] == 3                        # 1000 + 1000 + 500
    assert r["impact_bps"] == pytest.approx(0.0, abs=1e-6)             # $1000 slices fit in the first level at 10.00 = the mid
    big = fd.pov_order(s, path, 4001.0, arrival_mid=10.0)             # more than the volume cap allows
    assert not big["completed"] and big["done_usd"] == pytest.approx(4000.0) and np.isnan(big["impact_bps"])
    # a higher cap walks into the second level: bigger slices cost more
    p20 = fd.pov_path(s, vol, rows, 0.15)                              # $1500 per minute -> $500 at 10.02 each slice
    r2 = fd.pov_order(s, p20, 3000.0, arrival_mid=10.0)
    assert r2["completed"] and r2["ttc_min"] == 2 and r2["impact_bps"] > 0
    expect = (1500 / (100 + 500 / 10.02) / 10.0 - 1) * 1e4
    assert r2["impact_bps"] == pytest.approx(expect)


def test_pov_capped_by_the_book_when_volume_is_huge():
    s = _toy_side(n=3)
    path = fd.pov_path(s, np.full(3, 1e9), np.arange(3), 0.10)         # volume cap is huge: the book (inside the limit) binds
    assert path["f"].tolist() == pytest.approx([s.avail[0]] * 3)


def test_twap_carries_what_the_book_could_not_take():
    s = _toy_side(n=4, valid=[False, True, True, True])                # minute 0 untradable
    f = fd.twap_fills(s, np.arange(4), 2000.0)
    assert f.tolist() == pytest.approx([0.0, 1000.0, 500.0, 500.0])    # 500 carried from minute 0 into minute 1
    r = fd.twap_order(s, np.arange(4), 2000.0, arrival_mid=10.0)
    assert r["completed"] and r["ttc_min"] == 4 and r["done_usd"] == pytest.approx(2000.0)
    # nothing can be filled in a dead book
    dead = _toy_side(n=4, valid=[False] * 4)
    assert not fd.twap_order(dead, np.arange(4), 1000.0, 10.0)["completed"]
    assert np.isnan(fd.first_valid_mid(dead, np.arange(4)))
    assert fd.first_valid_mid(s, np.arange(4)) == 10.0


def test_twap_never_overfills_after_rounding():
    s = _toy_side(n=7)
    f = fd.twap_fills(s, np.arange(7), 1000.0)
    assert f.sum() == pytest.approx(1000.0) and (f >= 0).all()


# ------------------------------------------------------------------ step3e: summaries
def test_paired_shortfall_cancels_the_price_move():
    done = pd.DataFrame({"date": ["d1", "d1", "d2", "d2"], "shortfall_bps": [105.0, -95.0, -48.0, 52.0]})
    mean, median = fd.shortfall_stats(done, paired=True)
    assert mean == pytest.approx(((105 - 95) / 2 + (-48 + 52) / 2) / 2) and mean == pytest.approx(3.5)
    assert fd.shortfall_stats(done, paired=False)[0] == pytest.approx(3.5)        # same here, but only paired removes day noise
    lonely = done.iloc[[0, 2, 3]]                                                # d1 has no sell: that day is dropped when paired
    assert fd.shortfall_stats(lonely, paired=True)[0] == pytest.approx(2.0)


def test_trailing_table_excludes_the_day_itself():
    rows = [{"date": f"2025-01-{d:02d}", "symbol": "MGM", "vol_lasthour_usd": float(d), "vol_day_usd": 10.0 * d} for d in range(1, 9)]
    t = fd.trailing_table(pd.DataFrame(rows)).set_index("date")
    assert np.isnan(t.loc["2025-01-05", "trail5_lasthour"])                      # needs five earlier days
    assert t.loc["2025-01-06", "trail5_lasthour"] == pytest.approx((1 + 2 + 3 + 4 + 5) / 5)   # days 1-5, not day 6
    assert t.loc["2025-01-08", "trail5_day"] == pytest.approx(10 * (3 + 4 + 5 + 6 + 7) / 5)


def test_max_size_table_takes_the_biggest_size_meeting_the_bar():
    rows = []
    for size, share in ((10_000, 1.0), (20_000, 0.95), (50_000, 0.9), (100_000, 0.6), (200_000, 0.2)):
        rows.append({"symbol": "MGM", "side": "both", "algo": "POV5", "window": "day", "kind": "grid", "size": float(size),
                     "completed_share": share, "impact_bps_mean": size / 10_000, "shortfall_bps_mean": 0.0, "ttc_min_median": 30.0})
    mt = fd.max_size_table(pd.DataFrame(rows)).iloc[0]
    assert mt["max_size_p90"] == 50_000 and mt["max_size_p50"] == 100_000
    assert mt["impact_bps_p90"] == pytest.approx(5.0)
    none = fd.max_size_table(pd.DataFrame([{**rows[-1], "completed_share": 0.1}])).iloc[0]
    assert none["max_size_p90"] == 0.0 and none["max_size_p50"] == 0.0


# ------------------------------------------------------------------ step3e: one whole synthetic day through the files
def _write_day(tmp_path, date="2025-06-10"):
    """Book files for am / midday / pm and trade files for both venues, MGM only, constant book, steady trading."""
    def snaps(t0, t1, with_trades):
        secs = pd.date_range(f"{date} {t0}", f"{date} {t1}", freq="1s", tz="America/New_York", inclusive="left")
        out = pd.DataFrame({"symbol": "MGM", "ts_1s": secs})
        for i in range(10):
            out[f"bid_px_{i:02d}"] = np.float32(29.99 - 0.01 * i); out[f"ask_px_{i:02d}"] = np.float32(30.01 + 0.01 * i)
            out[f"bid_sz_{i:02d}"] = np.int32(500); out[f"ask_sz_{i:02d}"] = np.int32(500)
        if with_trades:
            out["tr_n"] = np.int32(1); out["tr_sh"] = np.int64(100); out["tr_usd"] = 3000.0
        return out
    for venue in fd.VENUES:
        for w, (a, b) in (("am", ("09:30", "10:30")), ("midday", ("10:30", "15:00")), ("pm", ("15:00", "16:00"))):
            snaps(a, b, w == "midday").to_parquet(pull.out_path(date, venue, w, tmp_path), index=False)
        for w, (a, b) in (("am_trades", ("09:30", "10:30")), ("pm_trades", ("15:00", "16:00"))):
            s = snaps(a, b, True)[["symbol", "ts_1s", "tr_n", "tr_sh", "tr_usd"]]
            s.to_parquet(pull.out_path(date, venue, w, tmp_path), index=False)


def test_whole_day_from_files(tmp_path, monkeypatch):
    monkeypatch.setattr(pull, "OUT_DIR", tmp_path)
    _write_day(tmp_path)
    vol = fd.day_volumes(("2025-06-10", "16:00"))
    mgm = [r for r in vol if r["symbol"] == "MGM"][0]
    assert mgm["n_min"] == 390
    per_min = 2 * 60 * 3000.0                                          # two venues x 60 seconds x $3000
    assert mgm["vol_day_usd"] == pytest.approx(389 * per_min) and mgm["vol_lasthour_usd"] == pytest.approx(60 * per_min)
    prof, orders, day = fd.analyse_day(("2025-06-10", "16:00", {"MGM": (1e6, 1e7)}))
    d = day[day.symbol == "MGM"].iloc[0]
    assert d["valid_share"] == pytest.approx(1.0)
    assert d["cap_buy_day_pov10"] == pytest.approx(0.1 * 389 * per_min, rel=1e-6)     # the book (500 sh x 30 x 2 venues) is deeper than $36k/min
    # profile: 13 half-hour buckets, bucket 0 holds 29 working minutes scaled to 30
    p = prof[prof.symbol == "MGM"]
    assert len(p) == 13 and p.iloc[0]["n_minutes"] == 29
    assert p["vol_usd_30min"].tolist() == pytest.approx([30 * per_min] * 13)
    assert p["hs_bps"].iloc[0] == pytest.approx(3.33, abs=0.01)                      # 0.02 / 2 / 30 = 3.33 bps
    # a $100k POV2 order finishes after ceil(100000 / (0.02 * per_min)) = 14 minutes, at about the half-spread
    r = orders[(orders.symbol == "MGM") & (orders.side == "buy") & (orders.algo == "POV2") & (orders.window == "day") & (orders["size"] == 100_000)].iloc[0]
    assert r["completed"] and r["ttc_min"] == int(np.ceil(100_000 / (0.02 * per_min)))
    assert r["impact_bps"] == pytest.approx(3.33, abs=0.1)
    # the other three names have no data: their orders simply do not complete, nothing crashes
    assert not orders[(orders.symbol == "BYD")].completed.any()
    # tier rows exist only for names with a trailing average
    assert set(orders[orders.kind.str.startswith("tier")].symbol) == {"MGM"}
