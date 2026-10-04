"""
Tester (round 1) for job "pull" -- src/step3a_liquidity_pull.py (multi-venue order-book sample).

Two kinds of tests:
  * OFFLINE unit tests with a FAKE Databento client (no network, no money): budget guard,
    get_cost-before-get_range, resumability, DST-correct request windows, key-minute slicing,
    1-second snapshot correctness, trades bars, shrink order.
  * Checks on the files the builder already wrote (read-only): spend ledger, sample plan,
    coverage, timestamps, price scaling, storage.

Makes ZERO paid Databento requests. Never writes into the builder's files (every write is
redirected into pytest's tmp_path via monkeypatch).

Run:  python -m pytest tests/test_liquidity_pull.py -q
"""
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import pytest

import src.step3a_liquidity_pull as m
from src.config import DATA, RAW_DB, TZ

PLAN_CSV = DATA / "liquidity" / "sample_plan.csv"
SPEND_CSV = RAW_DB / "spend_log.csv"
BOOK = RAW_DB / "book"
COVERAGE = BOOK / "_coverage.csv"
JOB_LABEL = r"^(book|trades|imbalance) "      # this job's spend_log labels
SYMS4 = {"MGM", "WYNN", "RRR", "BYD"}


# =================================================================== fake Databento client
class _Store:
    def __init__(self, df):
        self._df = df

    def to_df(self, price_type="float", tz=None):
        assert price_type == "float"            # dollars, not 1e-9 fixed-point ints
        return self._df.copy()


class FakeClient:
    """Records every call in order. get_cost returns `cost`; get_range returns `df`."""

    def __init__(self, df=None, cost=0.01):
        self.calls = []
        self.cost = cost
        self.df = df if df is not None else pd.DataFrame()
        outer = self

        class _Meta:
            def get_cost(self, **kw):
                outer.calls.append(("get_cost", kw))
                return outer.cost

        class _TS:
            def get_range(self, **kw):
                outer.calls.append(("get_range", kw))
                return _Store(outer.df)

        self.metadata = _Meta()
        self.timeseries = _TS()


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Redirect every output path + reset the in-memory spend counters."""
    for name, sub in [("BOOK_DIR", "book"), ("TRADES_DIR", "venue_trades"),
                      ("IMBALANCE_DIR", "imbalance")]:
        p = tmp_path / sub
        p.mkdir()
        monkeypatch.setattr(m, name, p)
    monkeypatch.setattr(m, "SPEND_LOG", tmp_path / "spend_log.csv")
    monkeypatch.setattr(m, "COVERAGE_CSV", tmp_path / "book" / "_coverage.csv")
    monkeypatch.setattr(m, "SAMPLE_PLAN_CSV", tmp_path / "sample_plan.csv")
    monkeypatch.setattr(m, "CUTS_TXT", tmp_path / "sample_plan_cuts.txt")
    monkeypatch.setattr(m, "_job_spent", 0.0)
    monkeypatch.setattr(m, "_project_spent", 0.0)
    monkeypatch.setattr(m, "_new_bytes", 0)
    return tmp_path


def _ny(ts):
    """`ts` as a New York timestamp. A naive value (text or Timestamp) is localised; one that is already tz-aware
    is converted.  pandas refuses pd.Timestamp(<tz-aware>, tz=...) with a ValueError, which is what broke
    test_r2_1s_snapshot_respects_feed_order_on_tied_ts_event (it passes base + Timedelta, which is tz-aware)."""
    t = pd.Timestamp(ts)
    return t.tz_localize(TZ) if t.tzinfo is None else t.tz_convert(TZ)


def _book_row(ts, sym, bid0=10.0, ask0=10.02, nan_level=None):
    """One synthetic mbp-10 record (full top-10 state). nan_level -> that bid level empty.
    `ts` may be naive (taken as New York time) or already tz-aware."""
    r = {"ts_event": _ny(ts), "symbol": sym}
    for lvl in range(10):
        r[f"bid_px_{lvl:02d}"] = bid0 - 0.01 * lvl
        r[f"ask_px_{lvl:02d}"] = ask0 + 0.01 * lvl
        for side in ("bid", "ask"):
            r[f"{side}_sz_{lvl:02d}"] = 100.0
            r[f"{side}_ct_{lvl:02d}"] = 1.0
    if nan_level is not None:
        r[f"bid_px_{nan_level:02d}"] = np.nan        # Databento UNDEF_PRICE -> NaN
        r[f"bid_sz_{nan_level:02d}"] = 0.0
        r[f"bid_ct_{nan_level:02d}"] = 0.0
    return r


# =================================================================== budget guard (offline)
def test_get_cost_precedes_every_get_range_and_is_logged(sandbox):
    df = pd.DataFrame([_book_row("2024-01-10 09:30:00.5", "MGM")])
    c = FakeClient(df, cost=0.0123)
    r = m.process_book_task(c, "2024-01-10", "XNYS", "am", *m.AM_WINDOW)
    assert r["status"] == "ok"
    kinds = [k for k, _ in c.calls]
    assert kinds == ["get_cost", "get_range"]
    assert c.calls[0][1] == c.calls[1][1]               # priced exactly what was pulled
    log = pd.read_csv(m.SPEND_LOG)
    assert list(log.columns) == ["timestamp", "request", "cost"]
    assert len(log) == 1 and log["cost"].iloc[0] == pytest.approx(0.0123)


def test_job_cap_stops_before_get_range(sandbox, monkeypatch):
    monkeypatch.setattr(m, "_job_spent", 39.995)
    c = FakeClient(cost=0.01)
    r = m.process_book_task(c, "2024-01-10", "XNAS", "am", *m.AM_WINDOW)
    assert r["status"].startswith("BUDGET_STOP")
    assert [k for k, _ in c.calls] == ["get_cost"]      # nothing paid
    assert not m.SPEND_LOG.exists()


def test_project_cap_stops_before_get_range(sandbox, monkeypatch):
    monkeypatch.setattr(m, "_project_spent", 124.999)
    c = FakeClient(cost=0.01)
    r = m.process_trades_task(c, "2024-01-10", "XNAS")
    assert r["status"].startswith("BUDGET_STOP")
    assert [k for k, _ in c.calls] == ["get_cost"]


def test_job_cap_counts_spend_from_earlier_runs():
    """The job is designed to be resumed ('rerun the same command'). The $40 is a JOB cap, so
    a fresh process must start from what this job already spent in spend_log.csv -- otherwise
    every resume gets a brand-new $40. (Builder's run 1 spent ~$0.50, run 2 reported only its
    own $4.59; the ledger shows $5.09 of this job's rows.)"""
    log = pd.read_csv(SPEND_CSV)
    already = log.loc[log["request"].str.match(JOB_LABEL), "cost"].sum()
    assert already > 0
    assert m._job_spent >= already - 1e-9, (
        f"fresh import starts _job_spent at ${m._job_spent:.2f} although this job's rows in "
        f"the ledger already total ${already:.2f}: the $40 job cap resets on every resume")


# =================================================================== resumability (offline)
def test_valid_cached_files_are_skipped_without_get_cost(sandbox):
    d = m.BOOK_DIR / "2024-01-10"
    d.mkdir()
    for suffix in ("1s", "keyminute"):
        pd.DataFrame({"a": [1]}).to_parquet(d / f"XNAS_am_{suffix}.parquet")
    c = FakeClient()
    r = m.process_book_task(c, "2024-01-10", "XNAS", "am", *m.AM_WINDOW)
    assert r["status"] == "skipped_cached" and c.calls == []


def test_truncated_cached_file_is_repulled(sandbox):
    d = m.BOOK_DIR / "2024-01-10"
    d.mkdir()
    pd.DataFrame({"a": [1]}).to_parquet(d / "XNAS_am_1s.parquet")
    (d / "XNAS_am_keyminute.parquet").write_bytes(b"PAR1 truncated")
    c = FakeClient(pd.DataFrame([_book_row("2024-01-10 09:30:00.5", "MGM")]))
    r = m.process_book_task(c, "2024-01-10", "XNAS", "am", *m.AM_WINDOW)
    assert r["status"] == "ok"
    assert [k for k, _ in c.calls] == ["get_cost", "get_range"]
    assert m._parquet_ok(d / "XNAS_am_keyminute.parquet")


def test_task_lists_dedupe_dates_respect_venue_start_and_tier_order():
    plan = pd.DataFrame({"date": ["2020-01-31", "2020-01-31", "2024-01-10"]})
    book = list(m.iter_book_tasks(plan))
    keys = [(t[1], t[2], t[3]) for t in book]
    assert len(keys) == len(set(keys))                           # no double pulls
    assert not any(t[1] < "2023-03-28" and t[2] in ("MEMX", "XCHI", "EPRL", "IEXG", "XCIS") for t in book)
    first_tier = {t[2] for t in book[: 2 * 3 * 2]}               # 2 dates x 3 venues x 2 windows
    assert first_tier == {"XNAS", "XNYS", "ARCX"}
    assert len(list(m.iter_imbalance_tasks(plan))) == 2 * 3 * 2
    trades = list(m.iter_trades_tasks(plan))
    # pre-2023: 10 venues; 2024: 15 (the 14 depth venues + NYSE National XCIS, trades+BBO only, from 2023-03-28)
    assert len(trades) == 10 + 15
    assert ("trades", "2024-01-10", "XCIS") in trades
    assert not any(t[2] == "XCIS" and t[1] < "2023-03-28" for t in trades)


# =================================================================== timezone / DST (offline)
@pytest.mark.parametrize("date_str, utc_open, utc_pm_end", [
    ("2024-01-10", "2024-01-10 14:30", "2024-01-10 21:05"),     # EST (UTC-5)
    ("2024-07-10", "2024-07-10 13:30", "2024-07-10 20:05"),     # EDT (UTC-4)
    ("2024-03-11", "2024-03-11 13:30", "2024-03-11 20:05"),     # first Monday after spring-forward
    ("2024-11-04", "2024-11-04 14:30", "2024-11-04 21:05"),     # first Monday after fall-back
])
def test_request_windows_are_new_york_time_in_both_dst_regimes(sandbox, date_str, utc_open, utc_pm_end):
    c = FakeClient(pd.DataFrame())
    m.process_book_task(c, date_str, "XNAS", "am", *m.AM_WINDOW)
    m.process_book_task(c, date_str, "XNAS", "pm", *m.PM_WINDOW)
    am_kw = c.calls[0][1]
    pm_kw = c.calls[2][1]
    assert pd.Timestamp(am_kw["start"]).tz_convert("UTC") == pd.Timestamp(utc_open, tz="UTC")
    assert pd.Timestamp(am_kw["end"]) - pd.Timestamp(am_kw["start"]) == pd.Timedelta("1h")
    assert pd.Timestamp(pm_kw["end"]).tz_convert("UTC") == pd.Timestamp(utc_pm_end, tz="UTC")


def test_keyminute_is_exactly_the_fill_minute_and_last_minute_before_close(sandbox):
    am = pd.DataFrame([_book_row(f"2024-07-10 {t}", "WYNN") for t in
                       ("09:29:59.999", "09:30:00.000", "09:30:59.999", "09:31:00.000", "09:45:00")])
    m.process_book_task(FakeClient(am), "2024-07-10", "XNAS", "am", *m.AM_WINDOW)
    k = pd.read_parquet(m.BOOK_DIR / "2024-07-10" / "XNAS_am_keyminute.parquet")
    assert [t.strftime("%H:%M:%S.%f")[:12] for t in k["ts_event"]] == ["09:30:00.000", "09:30:59.999"]
    pm = pd.DataFrame([_book_row(f"2024-07-10 {t}", "WYNN") for t in
                       ("15:58:59.999", "15:59:00.000", "15:59:59.999", "16:00:00.000")])
    m.process_book_task(FakeClient(pm), "2024-07-10", "XNAS", "pm", *m.PM_WINDOW)
    k = pd.read_parquet(m.BOOK_DIR / "2024-07-10" / "XNAS_pm_keyminute.parquet")
    assert len(k) == 2 and str(k["ts_event"].dt.tz) == TZ


# =================================================================== 1-second snapshots (offline)
def test_1s_snapshot_is_the_last_book_state_not_a_mix_of_rows(sandbox):
    """Two updates in the same second: the LAST one has bid level 3 empty (price NaN, size 0).
    The snapshot must equal that last row. pandas groupby().last() skips NaN per column, so it
    silently fills the empty level with the OLDER row's price while taking size 0 from the newer
    one -- a stale price that never existed together with that size."""
    rows = [_book_row("2024-07-10 09:30:05.100", "MGM", bid0=40.00),
            _book_row("2024-07-10 09:30:05.900", "MGM", bid0=40.00, nan_level=3)]
    m.process_book_task(FakeClient(pd.DataFrame(rows)), "2024-07-10", "XNYS", "am", *m.AM_WINDOW)
    snap = pd.read_parquet(m.BOOK_DIR / "2024-07-10" / "XNYS_am_1s.parquet")
    assert len(snap) == 1
    assert snap["bid_sz_03"].iloc[0] == 0
    assert pd.isna(snap["bid_px_03"].iloc[0]), (
        f"empty level shows stale price {snap['bid_px_03'].iloc[0]} (row-mixing in groupby.last)")


# =================================================================== trades (offline)
def test_trades_bars_and_close_slice(sandbox):
    ts = ["09:30:00.1", "09:30:30", "09:31:10", "15:59:40", "16:00:00.0", "16:03:00"]
    df = pd.DataFrame({
        "ts_event": [pd.Timestamp(f"2024-01-10 {t}", tz=TZ) for t in ts],
        "symbol": "BYD", "price": [60.0, 61.0, 59.5, 62.0, 62.5, 63.0],
        "size": [100, 200, 50, 10, 5000, 1], "action": "T", "side": "N", "flags": 0})
    m.process_trades_task(FakeClient(df), "2024-01-10", "XNYS")
    bars = pd.read_parquet(m.TRADES_DIR / "2024-01-10" / "XNYS_1m.parquet")
    b0 = bars.iloc[0]
    assert (b0["open"], b0["high"], b0["low"], b0["close"], b0["volume"], b0["n_trades"]) == \
        (60.0, 61.0, 60.0, 61.0, 300, 2)
    assert bars["volume"].sum() == df["size"].sum()
    auc = pd.read_parquet(m.TRADES_DIR / "2024-01-10" / "XNYS_auction.parquet")
    assert auc["size"].tolist() == [10, 5000]          # 15:59:30..16:02:00 only


# =================================================================== shrink order (offline)
def _fake_calib(unit_book, unit_trades=0.01, unit_imb=0.001):
    def _calib(client, plan):
        out = {}
        for era, day in (("pre2023", "2019-01-02"), ("post2023", "2024-01-10")):
            vs = m._eligible_venues(day)
            out[era] = {"day": day,
                        "book_am": {v: unit_book for v in vs}, "book_pm": {v: unit_book for v in vs},
                        "trades": {v: unit_trades for v in vs},
                        "imb_am": {v: unit_imb for v in m.IMBALANCE_VENUES},
                        "imb_pm": {v: unit_imb for v in m.IMBALANCE_VENUES}}
        return out
    return _calib


def test_no_cut_when_under_cap(sandbox, monkeypatch):
    plan = pd.read_csv(PLAN_CSV)
    monkeypatch.setattr(m, "calibrate_unit_costs", _fake_calib(0.001))
    out, est, drop, cuts = m.price_and_maybe_shrink(None, plan)
    assert cuts == [] and drop == () and len(out) == len(plan)
    assert not m.CUTS_TXT.exists()


def test_shrink_follows_owner_order_and_is_logged(sandbox, monkeypatch):
    plan = pd.read_csv(PLAN_CSV)
    monkeypatch.setattr(m, "calibrate_unit_costs", _fake_calib(1.0))   # absurdly expensive
    out, est, drop, cuts = m.price_and_maybe_shrink(None, plan)
    assert cuts == ["drop book pulls for IEXG/EPRL/XASE/XBOS/XPSX (keep their trades)",
                    "reduce random_dev to 10", "reduce stratified sample to 80"]
    assert set(drop) == {"IEXG", "EPRL", "XASE", "XBOS", "XPSX"}
    vc = out["day_type"].value_counts()
    assert vc["random_dev"] == 10 and vc["entry"] + vc["exit"] == 80 and vc["current_snapshot"] == 20
    assert m.CUTS_TXT.exists() and "reduce stratified sample to 80" in m.CUTS_TXT.read_text()
    # cut 1 keeps the dropped venues' trades
    tasks = list(m.iter_book_tasks(out, drop))
    assert not any(t[2] in drop for t in tasks)


def test_real_run_made_no_silent_cuts():
    plan = pd.read_csv(PLAN_CSV)
    assert not (DATA / "liquidity" / "sample_plan_cuts.txt").exists()
    assert plan["day_type"].value_counts().to_dict() == \
        {"entry": 50, "exit": 50, "random_dev": 20, "current_snapshot": 20}


# =================================================================== sample plan (seeded, no returns)
def test_sample_plan_is_reproducible(sandbox):
    rebuilt = m.build_sample_plan()                    # writes into tmp (monkeypatched)
    saved = pd.read_csv(PLAN_CSV)
    pd.testing.assert_frame_equal(rebuilt.reset_index(drop=True), saved, check_dtype=False)


def test_sample_plan_uses_no_returns_or_prices():
    src = "".join(inspect.getsource(f) for f in (
        m.build_sample_plan, m._build_entry_exit_candidates, m._stratified_sample))
    # the only data file read is the release calendar (no prices / returns / bars / P&L)
    for bad in ("ohlcv", "yfinance", "read_parquet", "get_range", "pnl", "_ret"):
        assert bad not in src.lower(), bad
    assert src.count("read_csv(") == 1 and "release_calendar.csv" in src


def test_entry_exit_days_come_from_candidate_pools_and_are_sessions():
    plan = pd.read_csv(PLAN_CSV)
    entry_df, exit_df = m._build_entry_exit_candidates()
    pools = {"entry": set(entry_df["date"].dt.strftime("%Y-%m-%d")),
             "exit": set(exit_df["date"].dt.strftime("%Y-%m-%d"))}
    sessions = set(mcal.get_calendar("NYSE").valid_days("2018-05-01", "2026-09-30")
                   .strftime("%Y-%m-%d"))
    for _, r in plan.iterrows():
        assert r["date"] in sessions, r["date"]
        assert int(r["date"][:4]) == r["year"]
        if r["day_type"] in pools:
            assert r["date"] in pools[r["day_type"]], (r["date"], r["day_type"])
    rd = plan[plan["day_type"] == "random_dev"]["date"]
    cs = plan[plan["day_type"] == "current_snapshot"]["date"]
    assert rd.between("2018-05-01", "2024-12-31").all()
    assert cs.between("2026-06-01", "2026-09-30").all()


def test_covid_signal_months_excluded_from_pools():
    rc = pd.read_csv(DATA / "release_calendar.csv")
    covid = rc[(rc["data_month"] >= "2020-03") & (rc["data_month"] <= "2022-06")]
    entry_df, exit_df = m._build_entry_exit_candidates()
    pool = set(entry_df["date"]) | set(exit_df["date"])
    from src.lib.calendar import next_trading_day
    clean = rc[(rc["data_month"] >= "2018-05") & (rc["data_month"] <= "2024-12")
               & ~rc["data_month"].isin(covid["data_month"])]
    clean_dates = set(clean["opsnet_public"].map(next_trading_day)) | \
        set(clean["ngcb_public"].map(next_trading_day))
    for d in covid["ngcb_public"].map(next_trading_day):
        assert d not in pool or d in clean_dates


def test_main_sample_is_stratified_by_year():
    """Every calendar year with candidates is represented, and no year is starved."""
    plan = pd.read_csv(PLAN_CSV)
    main = plan[plan["day_type"].isin(["entry", "exit"])]
    entry_df, exit_df = m._build_entry_exit_candidates()
    pool_years = set(pd.concat([entry_df, exit_df])["date"].dt.year)
    assert set(main["year"]) == pool_years
    big = main.groupby("year").size()
    assert big.drop([y for y in (2020, 2021, 2025) if y in big.index]).min() >= 10


# =================================================================== ledger on disk
def test_ledger_job_rows_under_40_and_project_under_125():
    log = pd.read_csv(SPEND_CSV)
    assert list(log.columns) == ["timestamp", "request", "cost"]
    job = log[log["request"].str.match(JOB_LABEL)]
    assert job["cost"].sum() <= 40.0
    assert log["cost"].sum() <= 125.0
    assert (log["cost"] >= 0).all()


def test_every_coverage_pull_has_a_priced_ledger_row():
    cov = pd.read_csv(COVERAGE)
    log = pd.read_csv(SPEND_CSV)
    labels = set(log["request"])
    pulled = cov[cov["status"].isin(["ok", "empty"])]
    for _, r in pulled.iterrows():
        if r["kind"] == "book":
            schema = m.VENUES[r["venue"]][1]
            lab = f"book {r['venue']} {schema} {r['date']} {r['window']}"
        elif r["kind"] == "trades":
            lab = f"trades {r['venue']} {r['date']}"
        else:
            lab = f"imbalance {r['venue']} {r['date']} {r['window']}"
        assert lab in labels, lab


# =================================================================== persisted book data
def _book_files(pattern):
    return sorted(BOOK.glob(f"*/{pattern}"))


def test_all_written_parquet_files_are_readable():
    files = list(RAW_DB.glob("book/*/*.parquet")) + list(RAW_DB.glob("venue_trades/*/*.parquet")) \
        + list(RAW_DB.glob("imbalance/*/*.parquet"))
    assert files
    bad = [f for f in files if not m._parquet_ok(f)]
    assert bad == []


def test_new_storage_under_3gb():
    total = sum(f.stat().st_size for sub in ("book", "venue_trades", "imbalance")
                for f in (RAW_DB / sub).rglob("*") if f.is_file())
    assert total < 3e9


def test_snapshot_timestamps_in_window_new_york_both_dst_regimes():
    offsets = set()
    for f in _book_files("*_1s.parquet"):
        d = pd.read_parquet(f, columns=["ts_1s"])
        if d.empty:
            continue
        date_str, window = f.parent.name, f.stem.split("_")[1]
        a, b = m.AM_WINDOW if window == "am" else m.PM_WINDOW
        lo = pd.Timestamp(f"{date_str} {a}", tz=TZ) - pd.Timedelta("1s")   # ts_event vs ts_recv filter
        hi = pd.Timestamp(f"{date_str} {b}", tz=TZ)
        assert str(d["ts_1s"].dt.tz) == TZ, f
        assert d["ts_1s"].min() >= lo and d["ts_1s"].max() < hi, f
        offsets.add(d["ts_1s"].iloc[0].utcoffset())
    assert offsets == {pd.Timedelta(hours=-5), pd.Timedelta(hours=-4)}


@pytest.mark.parametrize("sym, lo, hi", [("MGM", 5, 80), ("WYNN", 30, 200),
                                         ("RRR", 5, 80), ("BYD", 5, 120)])
def test_book_prices_are_dollars(sym, lo, hi):
    meds = []
    for f in _book_files("XNAS_am_keyminute.parquet"):
        d = pd.read_parquet(f, columns=["symbol", "bid_px_00", "ask_px_00"])
        d = d[d["symbol"] == sym]
        if len(d):
            meds.append(d["bid_px_00"].median())
            assert d[["bid_px_00", "ask_px_00"]].max().max() < 1e4, f   # not 1e-9 fixed-point
    assert meds and lo <= np.nanmin(meds) and np.nanmax(meds) <= hi


def test_keyminute_files_have_no_mixed_row_signature():
    """Control for the 1s test below: in RAW rows an empty level is (price NaN, size 0)."""
    n = 0
    for f in _book_files("*_keyminute.parquet"):
        d = pd.read_parquet(f)
        for lvl in range(10):
            for s in ("bid", "ask"):
                n += int(((d[f"{s}_sz_{lvl:02d}"] == 0) & d[f"{s}_px_{lvl:02d}"].notna()).sum())
    assert n == 0


def test_1s_files_have_no_stale_price_on_empty_levels():
    n, files = 0, set()
    for f in _book_files("*_1s.parquet"):
        d = pd.read_parquet(f)
        for lvl in range(10):
            for s in ("bid", "ask"):
                k = int(((d[f"{s}_sz_{lvl:02d}"] == 0) & d[f"{s}_px_{lvl:02d}"].notna()).sum())
                if k:
                    n += k
                    files.add(f.parent.name + "/" + f.name)
    assert n == 0, f"{n} level-cells in {len(files)} 1s files show size 0 with a carried-over price"


def _crossed_files(threshold=0.05):
    """{(date, venue, window): crossed fraction} for every 1s file crossed in > threshold of rows."""
    out = {}
    for f in _book_files("*_1s.parquet"):
        d = pd.read_parquet(f, columns=["symbol", "bid_px_00", "ask_px_00"])
        if len(d):
            frac = float((d["bid_px_00"] > d["ask_px_00"]).mean())
            if frac > threshold:
                venue, window = f.stem.split("_")[:2]
                out[(f.parent.name, venue, window)] = round(frac, 3)
    return out


def test_books_are_rarely_crossed():
    """bid_px_00 > ask_px_00 should be rare on a single venue's book.
    ROUND 2 change: the builder is right NOT to alter real exchange data, so a heavily crossed
    file is acceptable IF the coverage ledger says so (status not 'ok'). An 'ok' row for a file
    whose top of book is crossed most of the window is what is not acceptable."""
    cov = pd.read_csv(COVERAGE)
    bad = {}
    for (d, v, w), frac in _crossed_files().items():
        st = cov[(cov["date"] == d) & (cov["venue"] == v) & (cov["window"] == w)
                 & (cov["kind"] == "book")]["status"]
        if len(st) == 0 or (st == "ok").any():
            bad[f"{d}/{v}_{w}"] = frac
    assert bad == {}, f"crossed top-of-book >5% of snapshots but coverage says 'ok': {bad}"


# =================================================================== coverage completeness
def test_coverage_ledger_columns_and_status():
    cov = pd.read_csv(COVERAGE)
    assert {"date", "venue", "window", "n_records", "status"} <= set(cov.columns)
    assert cov["status"].isin(["ok", "empty"]).all() or \
        cov.loc[~cov["status"].isin(["ok", "empty"]), "status"].str.match("BUDGET_STOP|ERROR").all()


def test_xnas_files_have_all_four_symbols():
    for f in _book_files("XNAS_*_1s.parquet"):
        assert set(pd.read_parquet(f, columns=["symbol"])["symbol"]) == SYMS4, f


def test_missing_symbols_are_visible_in_coverage_ledger():
    """XNYS has no WYNN/RRR (Nasdaq-listed) before ~2019-11 and ARCX has symbol gaps on
    2022-11-30 / 2022-12-01, yet _coverage.csv only says 'ok'. A per-file symbol gap must be
    visible in the ledger, or a reader will count those days as 'complete multi-venue depth'."""
    cov = pd.read_csv(COVERAGE)
    gaps = []
    for f in _book_files("*_1s.parquet"):
        syms = set(pd.read_parquet(f, columns=["symbol"])["symbol"])
        if syms != SYMS4:
            venue, window = f.stem.split("_")[:2]
            st = cov[(cov["date"] == f.parent.name) & (cov["venue"] == venue)
                     & (cov["window"] == window)]["status"]
            if (st == "ok").all():
                gaps.append(f"{f.parent.name}/{venue}_{window} missing {sorted(SYMS4 - syms)}")
    assert gaps == [], f"{len(gaps)} files silently missing symbols, e.g. {gaps[:4]}"


def test_full_plan_pulled_tier1_book():
    plan = pd.read_csv(PLAN_CSV)
    missing = [(d, v, w) for d in sorted(plan["date"].unique()) for v in m.VENUE_TIERS[0]
               for w in ("am", "pm") if not (BOOK / d / f"{v}_{w}_1s.parquet").exists()]
    days = {d for d, _, _ in missing}
    assert not missing, f"{len(days)} of {plan['date'].nunique()} plan days lack XNAS/XNYS/ARCX book"


def test_full_plan_pulled_other_venues_trades_imbalance():
    plan = pd.read_csv(PLAN_CSV)
    dates = sorted(plan["date"].unique())
    need = {"book (tiers 2-4)": sum(1 for t in m.iter_book_tasks(plan) if t[2] not in m.VENUE_TIERS[0]),
            "trades": len(list(m.iter_trades_tasks(plan))),
            "imbalance": len(list(m.iter_imbalance_tasks(plan)))}
    have = {"book (tiers 2-4)": sum(1 for f in _book_files("*_1s.parquet")
                                    if f.stem.split("_")[0] not in m.VENUE_TIERS[0]),
            "trades": len(list((RAW_DB / "venue_trades").glob("*/*_1m.parquet"))),
            "imbalance": len(list((RAW_DB / "imbalance").glob("*/*.parquet")))}
    assert have == need, f"pulled {have} of required {need} over {len(dates)} dates"


# ###################################################################################################
# ROUND 2 (independent skeptical tester). Same rules: zero paid Databento requests (one test uses the
# FREE metadata.get_dataset_condition and skips itself if the network/key is unavailable), every write
# goes to tmp_path, the builder's files are only read.
# ###################################################################################################
import json

LIQ = DATA / "liquidity"
CALIB_JSON = LIQ / "calibration_costs.json"


def _job_rows(log):
    return log[log["request"].str.match(JOB_LABEL)]


# ------------------------------------------------------------------ budget ledger
def test_r2_job_spend_seed_equals_this_jobs_ledger_rows_exactly():
    """Fresh-process seed must equal (not merely exceed) this job's ledger total -- an over-count
    (another job's rows swept in) would cut the sample early for no reason."""
    log = pd.read_csv(SPEND_CSV)
    assert m._job_spent_so_far() == pytest.approx(_job_rows(log)["cost"].sum(), abs=1e-9)
    assert m._project_spent_so_far() == pytest.approx(log["cost"].sum(), abs=1e-9)


def test_r2_job_label_regex_captures_only_this_jobs_rows():
    """Every row the regex claims must parse as one of this job's three label shapes with a known
    venue; every other job's rows (tbbo, ohlcv, tester, CZR...) must be left out."""
    log = pd.read_csv(SPEND_CSV)
    for req in _job_rows(log)["request"]:
        t = req.split()
        if t[0] == "book":
            assert len(t) == 5 and t[1] in m.VENUES and t[2] == m.VENUES[t[1]][1] and t[4] in ("am", "pm"), req
        elif t[0] == "trades":
            assert len(t) == 3 and t[1] in m.VENUES, req
        else:
            assert len(t) == 4 and t[1] in m.IMBALANCE_VENUES and t[3] in ("am", "pm"), req
        pd.Timestamp(t[3] if t[0] == "book" else t[2])           # date parses


def test_r2_resume_carries_cap_forward_offline(sandbox, monkeypatch):
    """Simulate a restart: ledger already holds $39.995 of THIS job's rows plus $50 of other jobs'.
    The re-seeded counters must refuse a $0.01 pull (job cap) before any get_range."""
    pd.DataFrame({"timestamp": ["t"] * 3,
                  "request": ["book XNAS mbp-10 2019-01-02 am", "trades XNYS 2019-01-02", "tbbo MGM+WYNN x"],
                  "cost": [30.0, 9.995, 50.0]}).to_csv(m.SPEND_LOG, index=False)
    monkeypatch.setattr(m, "_job_spent", m._job_spent_so_far())
    monkeypatch.setattr(m, "_project_spent", m._project_spent_so_far())
    assert m._job_spent == pytest.approx(39.995) and m._project_spent == pytest.approx(89.995)
    c = FakeClient(cost=0.01)
    r = m.process_imbalance_task(c, "2024-01-10", "XNYS", "am", *m.IMB_AM_WINDOW)
    assert r["status"].startswith("BUDGET_STOP") and [k for k, _ in c.calls] == ["get_cost"]


def test_r2_disk_counter_is_seeded_from_existing_files(sandbox):
    (m.BOOK_DIR / "d").mkdir()
    (m.BOOK_DIR / "d" / "x.parquet").write_bytes(b"x" * 1000)
    (m.TRADES_DIR / "y.bin").write_bytes(b"y" * 234)
    assert m._new_bytes_so_far() == 1234


def test_r2_paid_pulls_without_any_trace_are_only_in_flight_losses():
    """A ledger row with no output file AND no coverage row is money spent with nothing to show
    and nothing in the coverage ledger saying so. That can only legitimately happen to tasks that
    were in flight when a run was killed (<= the in-flight queue), and must be tiny."""
    log = _job_rows(pd.read_csv(SPEND_CSV))
    cov = pd.read_csv(COVERAGE)
    cov_keys = set(zip(cov["kind"], cov["venue"], cov["date"], cov["window"]))
    lost = []
    for r in log.itertuples():
        t = r.request.split()
        if t[0] == "book":
            key, out = ("book", t[1], t[3], t[4]), BOOK / t[3] / f"{t[1]}_{t[4]}_1s.parquet"
        elif t[0] == "trades":
            key, out = ("trades", t[1], t[2], "rth"), RAW_DB / "venue_trades" / t[2] / f"{t[1]}_1m.parquet"
        else:
            key, out = ("imbalance", t[1], t[2], t[3]), RAW_DB / "imbalance" / t[2] / f"{t[1]}_{t[3]}.parquet"
        if not out.exists() and key not in cov_keys:
            lost.append((r.request, r.cost))
    print("paid but untraced:", lost)
    assert len(lost) <= m.MAX_WORKERS * 4 and sum(c for _, c in lost) < 0.05, lost


def test_r2_projected_job_total_stays_under_cap():
    """The printed estimate comes from 2 calibration days. Re-scale the REMAINING estimate by the
    observed actual/estimate ratio on the pulls already made; the projected job total must still
    fit in $40 (otherwise trades/imbalance -- pulled LAST -- would be the part a budget stop cuts,
    the reverse of the owner's shrink order)."""
    calib = json.loads(CALIB_JSON.read_text())
    plan = pd.read_csv(PLAN_CSV)
    est = {}
    for d in sorted(plan["date"].unique()):
        u = calib["post2023" if d >= "2023-03-28" else "pre2023"]
        for v in m._eligible_venues(d):
            for w in ("am", "pm"):
                est[f"book {v} {m.VENUES[v][1]} {d} {w}"] = u["book_" + w].get(v, 0.0)
            est[f"trades {v} {d}"] = u["trades"].get(v, 0.0)
        for v in m.IMBALANCE_VENUES:
            for w in ("am", "pm"):
                est[f"imbalance {v} {d} {w}"] = u["imb_" + w].get(v, 0.0)
    log = _job_rows(pd.read_csv(SPEND_CSV))
    paid = log.drop_duplicates("request", keep="last").set_index("request")["cost"]
    done = [k for k in est if k in paid.index]
    ratio = paid[done].sum() / sum(est[k] for k in done)
    remaining = sum(v for k, v in est.items() if k not in paid.index)
    projected = log["cost"].sum() + ratio * remaining
    print(f"actual/estimate ratio {ratio:.2f}; projected job total ${projected:.2f}")
    assert 0.5 < ratio < 3.0
    assert projected < m.JOB_BUDGET_USD


# ------------------------------------------------------------------ sample plan
def test_r2_sample_plan_seed_is_actually_used(sandbox):
    """Reproducible with seeds 42/43/44 (round 1) AND sensitive to them: a different seed must
    give a different draw (guards against a plan that is 'seeded' but deterministic by sort)."""
    saved = pd.read_csv(PLAN_CSV)
    other = m.build_sample_plan(seed_main=7, seed_control=8, seed_snapshot=9)
    for t in ("entry", "exit", "random_dev", "current_snapshot"):
        a = set(saved.loc[saved["day_type"] == t, "date"])
        b = set(other.loc[other["day_type"] == t, "date"])
        assert a != b, t


def test_r2_snapshot_days_are_past_sessions_and_disjoint_from_dev():
    plan = pd.read_csv(PLAN_CSV)
    cs = plan[plan["day_type"] == "current_snapshot"]["date"]
    assert len(cs) == 20 and cs.is_unique
    assert (cs < "2026-10-03").all()                       # data exists (today is 2026-10-03)
    dev = plan[plan["day_type"] != "current_snapshot"]["date"]
    assert (dev <= "2025-12-31").all() and not set(cs) & set(dev)


# ------------------------------------------------------------------ 1-second snapshot ordering
def test_r2_1s_snapshot_respects_feed_order_on_tied_ts_event(sandbox):
    """mbp-10 often emits several records with the SAME ts_event (one aggressive order sweeping
    levels); the book state after the LAST of them, in feed order, is the real one. pandas'
    default sort_values (quicksort) is not stable, so on a realistic-size frame it reorders tied
    rows and the per-second 'last' row becomes an intermediate state. Feed-order position is
    encoded in bid_sz_00 here."""
    n = 30_000
    rng = np.random.default_rng(0)
    ms = np.sort(rng.integers(0, 3_000, n))                 # ~10 rows per ms -> many ties
    base = pd.Timestamp("2024-07-10 09:30:00", tz=TZ)
    rows = []
    for i, off in enumerate(ms):
        r = _book_row(base + pd.Timedelta(milliseconds=int(off)), "MGM")
        r["bid_sz_00"] = float(i + 1)
        rows.append(r)
    df = pd.DataFrame(rows)
    m.process_book_task(FakeClient(df), "2024-07-10", "XNAS", "am", *m.AM_WINDOW)
    snap = pd.read_parquet(m.BOOK_DIR / "2024-07-10" / "XNAS_am_1s.parquet")
    df["ts_1s"] = df["ts_event"].dt.floor("1s")
    truth = df.groupby("ts_1s")["bid_sz_00"].last().astype(int)
    got = snap.set_index("ts_1s")["bid_sz_00"]
    wrong = int((got.reindex(truth.index) != truth).sum())
    assert wrong == 0, f"{wrong} of {len(truth)} 1s snapshots are not the last row in feed order"


def test_r2_written_1s_snapshots_match_feed_order_in_key_minutes():
    """Real-data check of the above, using the key-minute files (which keep raw rows in feed
    order): each 1s snapshot inside 09:30-09:31 / 15:59-16:00 must equal the last raw row of that
    (symbol, second)."""
    cols = [f"{s}_{f}_{l:02d}" for l in range(10) for s in ("bid", "ask") for f in ("px", "sz")]
    tot = bad = 0
    for kf in _book_files("*_keyminute.parquet"):
        k = pd.read_parquet(kf)
        if k.empty:
            continue
        s = pd.read_parquet(kf.with_name(kf.name.replace("_keyminute", "_1s")))
        k["ts_1s"] = k["ts_event"].dt.floor("1s")
        mm = k.groupby(["symbol", "ts_1s"]).tail(1).merge(s, on=["symbol", "ts_1s"], suffixes=("_r", "_s"))
        cc = [c for c in cols if c + "_r" in mm.columns]
        a = mm[[c + "_r" for c in cc]].to_numpy(float)
        b = mm[[c + "_s" for c in cc]].to_numpy(float)
        tot += len(mm)
        bad += int((~((a == b) | (np.isnan(a) & np.isnan(b)))).any(axis=1).sum())
    assert tot > 0
    assert bad == 0, f"{bad} of {tot} key-minute 1s snapshots ({bad/tot:.2%}) are an intermediate state"


# ------------------------------------------------------------------ units, scaling, windows (all venues)
def test_r2_prices_are_dollars_and_agree_across_venues():
    """Every venue (not just XNAS): per (date, window, symbol) the median uncrossed quote in the key
    minute must be dollars (3..300), its mid within 10% of the cross-venue median mid, and its
    bid/ask must straddle that median (3% slack) -- a 1e-9 scaling slip or a wrong-symbol mapping
    on any one venue shows up here. (Thin venues -- RRR on XNYS/EDGX/BATY, WYNN on XNYS pre-2020 --
    legitimately post 100x100 placeholder quotes 500-3500 bps wide, so their MID can sit 2-8% off;
    that is market structure, not a units bug, hence no tight mid tolerance.)"""
    recs = []
    for f in _book_files("*_keyminute.parquet"):
        d = pd.read_parquet(f, columns=["symbol", "bid_px_00", "ask_px_00"])
        d = d[(d["bid_px_00"] < d["ask_px_00"])]
        if d.empty:
            continue
        g = d.groupby("symbol")[["bid_px_00", "ask_px_00"]].median()
        venue, window = f.stem.split("_")[:2]
        for sym, q in g.iterrows():
            recs.append((f.parent.name, window, sym, venue, float(q["bid_px_00"]), float(q["ask_px_00"])))
    r = pd.DataFrame(recs, columns=["date", "window", "sym", "venue", "bid", "ask"])
    r["mid"] = (r["bid"] + r["ask"]) / 2
    assert len(r) > 1000
    assert r["mid"].between(3, 300).all(), r[~r["mid"].between(3, 300)].head()
    ref = r.groupby(["date", "window", "sym"])["mid"].transform("median")
    off = (r["mid"] / ref - 1).abs()
    assert (off < 0.10).all(), r[off >= 0.10].head(10)
    straddle = (r["bid"] <= ref * 1.03) & (r["ask"] >= ref * 0.97)
    assert straddle.all(), r[~straddle].head(10)


def test_r2_sizes_are_shares_and_order_counts_consistent():
    """size >= order count >= 0 on every level (each displayed order is >= 1 share); top-of-book
    size medians in a plausible share range (not lots, not 1e9-scaled)."""
    meds = []
    for f in _book_files("*_keyminute.parquet"):
        d = pd.read_parquet(f)
        if d.empty:
            continue
        for lvl in range(10):
            for s in ("bid", "ask"):
                sz, ct = d.get(f"{s}_sz_{lvl:02d}"), d.get(f"{s}_ct_{lvl:02d}")
                if sz is None:
                    continue
                assert (sz >= 0).all() and (ct >= 0).all(), f
                assert (ct <= sz).all(), (f, lvl, s)
                assert ((sz == 0) == (ct == 0)).all(), (f, lvl, s)
        meds.append(d["bid_sz_00"].median())
    assert 10 <= np.median(meds) <= 50_000


def test_r2_pm_window_reaches_the_closing_cross():
    """PM book must run past 16:00:00 (spec 15:30-16:05, to include the closing cross) on the
    listing venues; AM must start at 09:30 local in both DST regimes."""
    late = []
    for v in ("XNAS", "XNYS"):
        for f in _book_files(f"{v}_pm_1s.parquet"):
            d = pd.read_parquet(f, columns=["ts_1s"])
            if len(d):
                late.append(d["ts_1s"].max().strftime("%H:%M:%S") >= "16:00:00")
    assert late and np.mean(late) > 0.9
    for f in _book_files("XNAS_am_1s.parquet"):
        d = pd.read_parquet(f, columns=["ts_1s"])
        assert d["ts_1s"].min().strftime("%H:%M") == "09:30", f


def test_r2_imbalance_and_trades_outputs_keep_ny_timestamps_and_dollars(sandbox):
    imb = pd.DataFrame({"ts_event": [pd.Timestamp("2024-03-11 15:50:01", tz=TZ)], "symbol": ["MGM"],
                        "ref_price": [42.17], "paired_qty": [12000], "total_imbalance_qty": [3400],
                        "side": ["B"]})
    r = m.process_imbalance_task(FakeClient(imb), "2024-03-11", "XNYS", "pm", *m.IMB_PM_WINDOW)
    assert r["status"] == "ok"
    out = pd.read_parquet(m.IMBALANCE_DIR / "2024-03-11" / "XNYS_pm.parquet")
    assert str(out["ts_event"].dt.tz) == TZ and out["ref_price"].iloc[0] == pytest.approx(42.17)
    # empty trades response -> 'empty', both files written, resumable
    c = FakeClient(pd.DataFrame())
    assert m.process_trades_task(c, "2024-03-11", "XNAS")["status"] == "empty"
    assert m.process_trades_task(c, "2024-03-11", "XNAS")["status"] == "skipped_cached"


# ------------------------------------------------------------------ storage
def test_r2_projected_storage_at_completion_under_3gb():
    """Extrapolate current bytes per finished book task to the full task list (+ generous trades
    and imbalance allowance): the completed job must fit the owner's 3 GB rule."""
    plan = pd.read_csv(PLAN_CSV)
    files = _book_files("*_1s.parquet")
    per_task = sum(f.stat().st_size + f.with_name(f.name.replace("_1s", "_keyminute")).stat().st_size
                   for f in files) / len(files)
    n_book = len(list(m.iter_book_tasks(plan)))
    projected = per_task * n_book + 1_642 * 2e5 + 834 * 5e4
    print(f"{per_task/1e6:.2f} MB/book task -> projected {projected/1e9:.2f} GB")
    assert projected < 3e9


# ------------------------------------------------------------------ data quality must be visible in coverage
def test_r2_databento_degraded_days_are_flagged_in_coverage():
    """Databento's own dataset-condition endpoint (FREE metadata) marks some (dataset, day) pairs
    'degraded'; the pull only printed a BentoWarning to stderr. Any such pulled file must not be
    an unqualified 'ok' in _coverage.csv."""
    try:
        import databento as db
        from src.config import databento_key
        client = db.Historical(key=databento_key())
        plan_dates = set(pd.read_csv(PLAN_CSV)["date"])
        flagged = []
        for v, (ds, _, _) in m.VENUES.items():
            cond = pd.DataFrame(client.metadata.get_dataset_condition(
                dataset=ds, start_date="2018-05-01", end_date="2026-09-30"))
            bad = cond[cond["date"].isin(plan_dates) & (cond["condition"] != "available")]
            flagged += [(v, d) for d in bad["date"]]
    except Exception as e:                                   # no network / key: cannot check
        pytest.skip(f"dataset condition unavailable: {e}")
    cov = pd.read_csv(COVERAGE)
    silent = []
    for v, d in flagged:
        st = cov[(cov["venue"] == v) & (cov["date"] == d)]["status"]
        if len(st) and (st == "ok").any():
            silent.append((v, d))
    assert silent == [], f"degraded Databento days recorded as plain 'ok': {silent}"
