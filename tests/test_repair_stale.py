"""
A second run must not report old results as new ones (findings STALE-01, 03, 04, 05 and ST-19 of the audit, and the two-step studies).
Everything here is invented data: no network, no private file.
"""
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import requests

from src import step0p_lvcva as lvcva, step0q_harry_reid as airport, step0r_macau as macau, step4_blend_framework as blend
from src.mft import data, features, kill_switch as ks, ml

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def older(path, reference):
    """Give a file a date long before that of another one, like a corrected copy that keeps its old date."""
    t = Path(reference).stat().st_mtime - 1e6
    os.utime(path, (t, t))


# ---------------------------------------------------------------------------------------------
# derived price files
# ---------------------------------------------------------------------------------------------
def bars(price=40.0):
    ts = pd.date_range("2024-01-08 09:30", periods=390, freq="min", tz="America/New_York").tz_convert("UTC")
    return pd.DataFrame({"open": price, "high": price, "low": price, "close": price, "volume": 100, "rth": True}, index=ts.rename("ts_event"))


def test_a_corrected_minute_file_with_an_older_date_rebuilds_the_cache(tmp_path, monkeypatch):
    raw, cache = tmp_path / "raw", tmp_path / "cache"
    raw.mkdir()
    cache.mkdir()
    monkeypatch.setattr(data, "RAW_DIR", raw)
    monkeypatch.setattr(data, "CACHE_DIR", cache)
    monkeypatch.setattr(data, "_MARKER", cache / "sessions_v1.parquet")
    for s in data.STOCKS:
        (raw / f"{s}.parquet").write_bytes(b"first version")
    built = []
    empty = pd.DataFrame({"x": [1]})

    def derive(frames):
        built.append(frames["MGM"])
        return {k: {s: empty for s in frames} for k in ("minutes", "hourly", "daily")} | {"sessions": empty}
    monkeypatch.setattr(data, "_derive", derive)
    monkeypatch.setattr(data, "_read_raw", lambda s: (raw / f"{s}.parquet").read_bytes())
    data.build_cache()
    data.build_cache()
    assert built == [b"first version"]                                      # nothing changed, nothing rebuilt
    (raw / "MGM.parquet").write_bytes(b"corrected version")
    older(raw / "MGM.parquet", cache / "sessions_v1.parquet")
    data.build_cache()
    assert built == [b"first version", b"corrected version"]               # was: the old cache again
    (cache / "sessions_v1.json").unlink()                                   # a cache of the older program, or a build that was cut off
    assert not data._cache_fresh()


def test_a_corrected_second_file_with_an_older_date_is_combined_again(tmp_path, monkeypatch):
    cv = load("combine_venues_for_test", "sandbox/exec_redo/seconds/combine_venues.py")
    monkeypatch.setattr(cv, "RAW", tmp_path)
    monkeypatch.setattr(cv, "COMBINED", tmp_path / "combined")

    def write(price):
        ts = pd.date_range("2024-01-08 10:00", periods=3, freq="s", tz="America/New_York").tz_convert("UTC").rename("ts_event")
        for v in ("XNAS", "XNYS"):
            pd.DataFrame({"open": price, "high": price, "low": price, "close": price, "volume": 10}, index=ts).to_parquet(tmp_path / f"MGM_{v}_2024-01.parquet")
    write(40.0)
    f = cv.ensure_combined("MGM", "2024-01")
    before = f.stat().st_mtime_ns
    assert cv.is_fresh("MGM", "2024-01") and cv.ensure_combined("MGM", "2024-01").stat().st_mtime_ns == before
    write(41.0)
    for v in ("XNAS", "XNYS"):
        older(tmp_path / f"MGM_{v}_2024-01.parquet", f)
    assert not cv.is_fresh("MGM", "2024-01")
    assert (pd.read_parquet(cv.ensure_combined("MGM", "2024-01"))["close"] == 41.0).all()                    # was: still 40


# ---------------------------------------------------------------------------------------------
# tables and predictions of the first step of a study
# ---------------------------------------------------------------------------------------------
def test_the_feature_tables_are_built_and_not_read(tmp_path, monkeypatch):
    for name in ("TABLE_FILE", "SPREAD_FILE"):
        monkeypatch.setattr(features, name, tmp_path / (name + ".parquet"))
        pd.DataFrame({"old": [1]}).to_parquet(tmp_path / (name + ".parquet"))
    seen = []
    monkeypatch.setattr(features, "build_tables", lambda verbose=True, save=True: seen.append(save) or ("stocks", "spread"))
    assert features.load_tables() == ("stocks", "spread") and seen == [False]         # was: the two old files


def test_predictions_of_other_code_or_data_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(ml, "stamp", lambda: "today")
    oof = tmp_path / "oof_predictions.parquet"
    for meta in (None, {}, {"stamp": "yesterday"}):
        if meta is not None:
            (tmp_path / "oof_meta.json").write_text(json.dumps(meta))
        with pytest.raises(RuntimeError, match="python -m src.mft.ml"):
            ml.check_oof(oof)
    (tmp_path / "oof_meta.json").write_text(json.dumps({"stamp": "today"}))
    ml.check_oof(oof)


def test_labels_of_other_code_or_data_are_refused(tmp_path, monkeypatch):
    calibrate = load("bracket_calibrate_for_test", "sandbox/mft/bracket/calibrate.py")
    monkeypatch.setattr(calibrate.labels, "stamp", lambda: "today")
    f = tmp_path / "labels.parquet"
    for table in (pd.DataFrame({"k": [1.0]}), pd.DataFrame({"k": [1.0], "stamp": "yesterday"}), pd.DataFrame({"k": [1.0, 2.0], "stamp": ["today", "yesterday"]})):
        table.to_parquet(f)
        with pytest.raises(RuntimeError, match="labels.py --period test2025"):
            calibrate.read_labels(f, " --period test2025")
    pd.DataFrame({"k": [1.0, 2.0], "stamp": "today"}).to_parquet(f)
    assert calibrate.read_labels(f).to_dict("list") == {"k": [1.0, 2.0]}


# ---------------------------------------------------------------------------------------------
# the kill switch follows its list in the code
# ---------------------------------------------------------------------------------------------
NEW = {"event_id": "TEST_BID", "stocks": ["BYD"], "event": "a bid", "kind": "takeover_bid", "announce": "2026-11-30 08:00", "announce_basis": "test",
       "resolution": None, "clear_rule": "after_next_full_session", "source_url": "https://example.com", "extra_sources": "", "note": ""}


def ny(text):
    return pd.Timestamp(text, tz="America/New_York")


@pytest.fixture
def kill(tmp_path, monkeypatch):
    monkeypatch.setattr(ks, "KILL_CSV", tmp_path / "kill_events.csv")
    monkeypatch.setattr(ks, "MANUAL_CSV", tmp_path / "kill_manual.csv")
    monkeypatch.setattr(ks, "_cache", {})
    ks.build_table().to_csv(ks.KILL_CSV, index=False)                       # the written copy of today's list
    return tmp_path


def test_an_incident_added_to_the_list_counts_without_another_command(kill, monkeypatch, capsys):
    assert not ks.active("BYD", ny("2026-12-01 11:00")) and capsys.readouterr().err == ""
    monkeypatch.setattr(ks, "EVENTS", ks.EVENTS + [{**ks.EVENTS[0], **NEW}])
    monkeypatch.setattr(ks, "_cache", {})                                   # the next program start
    assert ks.active("BYD", ny("2026-12-01 11:00")) and ks.active("BYD", ny("2027-12-01 11:00"))             # no all-clear yet
    assert not ks.active("BYD", ny("2026-11-30 07:59"))
    assert "is not a copy of the EVENTS list" in capsys.readouterr().err


def test_a_corrected_time_counts_and_a_line_only_in_the_copy_still_kills(kill, monkeypatch, capsys):
    first = ks.EVENTS[0]
    earlier = str(pd.Timestamp(first["announce"]) - pd.Timedelta(days=3))[:16]
    stock = first["stocks"][0]
    assert not ks.active(stock, ny(earlier) + pd.Timedelta(hours=1))
    monkeypatch.setattr(ks, "EVENTS", [{**first, "announce": earlier}] + ks.EVENTS[2:])            # one time corrected, one event removed
    monkeypatch.setattr(ks, "_cache", {})
    assert ks.active(stock, ny(earlier) + pd.Timedelta(hours=1))            # was: only after `python -m src.mft.kill_switch`
    left = {e["event_id"] for e in ks.EVENTS}
    second = [r for r in pd.read_csv(ks.KILL_CSV).itertuples() if r.event_id not in left][0]
    assert ks.active(second.stock, ny(second.announce_ts_et) + pd.Timedelta(minutes=5))            # in doubt a stock counts as killed
    assert "Only in the file" in capsys.readouterr().err


def test_a_window_flipped_by_hand_survives_a_change_of_the_list(kill, monkeypatch):
    ks.MANUAL_CSV.write_text("stock,announce_ts_et,clear_ts_et\nMGM,2026-12-23 10:40,\n")
    monkeypatch.setattr(ks, "EVENTS", ks.EVENTS + [{**ks.EVENTS[0], **NEW}])
    assert ks.active("MGM", ny("2026-12-23 10:41")) and ks.active("BYD", ny("2026-12-23 10:41"))


# ---------------------------------------------------------------------------------------------
# downloads of a year that is not over
# ---------------------------------------------------------------------------------------------
class Web:
    """Answers requests.get from a dict {part of the url: text, bytes or exception} and counts the calls."""

    def __init__(self, monkeypatch, **pages):
        self.pages, self.calls = pages, []
        monkeypatch.setattr(requests, "get", self.get)

    def get(self, url, **kw):
        self.calls.append(url)
        page = next((p for key, p in self.pages.items() if key.strip("_") in url), requests.ConnectionError("no such page"))
        if isinstance(page, Exception):
            raise page
        body = page if isinstance(page, bytes) else page.encode()
        return SimpleNamespace(text=body.decode("utf-8", "replace"), content=body, status_code=200, raise_for_status=lambda: None)


def macau_xml(year, months):
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sept", "Oct", "Nov", "Dec"]
    rows = "".join(f"<RECORD><DATA>{m}</DATA><DATA>{1000 + i}</DATA></RECORD>" for i, m in enumerate(names[:months]))
    return f"<R><TITLE>Gross revenue in {year} and {year - 1}</TITLE><DATA>{rows}</DATA></R>"


def test_the_macau_file_of_an_unfinished_year_is_loaded_again(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(macau, "RAW_DIR", tmp_path)
    web = Web(monkeypatch, _2026=macau_xml(2026, 5), _2025=macau_xml(2025, 12))
    assert len(macau.months_in(macau.fetch_year(2026))) == 5 and len(macau.months_in(macau.fetch_year(2025))) == 12
    web.pages["_2026"] = macau_xml(2026, 6)
    assert len(macau.months_in(macau.fetch_year(2026))) == 6                # was: five months for ever
    n = len(web.calls)
    macau.fetch_year(2025)
    assert len(web.calls) == n                                              # a finished year is not loaded again
    for bad in (macau_xml(2026, 2), "<html>maintenance", requests.ConnectionError("down")):
        web.pages["_2026"] = bad
        assert len(macau.months_in(macau.fetch_year(2026))) == 6 and "Using the saved one" in capsys.readouterr().out
        assert len(macau.months_in((tmp_path / "report_en_2026.xml").read_text())) == 6
    with pytest.raises(Exception):
        macau.fetch_year(2024)                                              # nothing saved and nothing there: not an empty year


def test_the_visitor_workbook_is_reused_only_when_it_is_complete_and_the_same(tmp_path, monkeypatch, capsys):
    def table(months):
        return pd.DataFrame({"visitor_volume": [1.0] * months + [np.nan] * (12 - months)}, index=pd.period_range("2026-01", periods=12, freq="M"))
    monkeypatch.setattr(lvcva, "parse_workbook", lambda src, year: table(int((src.read_bytes() if isinstance(src, Path) else src.read()).decode())))
    web, dest = Web(monkeypatch, ytd="5", end="12"), tmp_path / "YTD_2026.xlsx"

    def months(url, saved_from):
        t, came_from = lvcva.load_year(2026, url, dest, saved_from)
        return int(t.notna().sum().iloc[0]), came_from
    assert months("https://x/ytd", None) == (5, "https://x/ytd")
    web.pages["ytd"] = "6"
    assert months("https://x/ytd", "https://x/ytd") == (6, "https://x/ytd")            # was: five months for ever
    web.pages["ytd"] = "4"
    assert months("https://x/ytd", "https://x/ytd") == (6, "https://x/ytd") and "Using the saved one" in capsys.readouterr().out
    assert months("https://x/end", "https://x/ytd") == (12, "https://x/end")           # the Year-End edition replaces it
    n = len(web.calls)
    assert months("https://x/end", "https://x/end") == (12, "https://x/end") and len(web.calls) == n


def test_the_airport_pages_of_an_unfinished_year_are_loaded_again(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(airport, "HTML_DIR", tmp_path)
    monkeypatch.setattr(airport, "FIRST_YEAR", 2025)
    monkeypatch.setattr(airport, "LAST_YEAR", 2026)

    def page(year, months):
        text = "".join(airport_link(year, m) for m in range(1, months + 1))
        return text + " " * 40_000                                    # a shorter page is the site's "not found" page
    web = Web(monkeypatch, _2025=page(2025, 12), _2026=page(2026, 3))
    found, unfinished = airport.find_month_pdfs()
    assert len(found) == 15 and unfinished == {2025, 2026}                  # first run: nothing was saved yet
    web.pages["_2026"], web.calls = page(2026, 4), []
    found, unfinished = airport.find_month_pdfs()
    assert (2026, 4) in found and unfinished == {2026} and len(web.calls) == 1         # was: three months for ever
    web.pages["_2026"] = page(2026, 1)
    assert len(airport.find_month_pdfs()[0]) == 16 and "using the saved one" in capsys.readouterr().out


def airport_link(year, month):
    """A link as the airport's pages write it."""
    name = pd.Timestamp(year, month, 1).strftime("%B")
    return f'<a href="//assets.ctfassets.net/abc/Traffic_Summary_Report_-_{name}_{year}.pdf">'


# ---------------------------------------------------------------------------------------------
# ST-19  a strategy file that fails to load
# ---------------------------------------------------------------------------------------------
def test_a_failed_load_does_not_hide_the_error_of_the_next_one(tmp_path, monkeypatch):
    monkeypatch.setattr(blend, "FRAMEWORK_STRATEGIES_DIR", tmp_path)
    monkeypatch.setattr(blend, "_install_webull_bt_stub", lambda: None)
    f = tmp_path / "broken.py"
    f.write_text("import a_library_nobody_has\n")
    for _ in range(2):                                                      # was: the second call said "no attribute STRATEGY_CLASS"
        with pytest.raises(ModuleNotFoundError, match="a_library_nobody_has"):
            blend._load_strategy_class("broken.py", "blend_broken_for_test")
    f.write_text("STRATEGY_CLASS = int\n")
    try:
        assert blend._load_strategy_class("broken.py", "blend_broken_for_test") is int
    finally:
        sys.modules.pop("blend_broken_for_test", None)


# ---------------------------------------------------------------------------------------------
# STALE-02, 07, 08, 09, 14  tables that another program has written
# ---------------------------------------------------------------------------------------------
def test_an_outdated_signal_table_is_moved_aside(tmp_path, monkeypatch, capsys):
    from src.mft import events
    for name in ("LISTS_FROM", "OUT_FILE"):
        monkeypatch.setattr(events, name, tmp_path / name)
    monkeypatch.setattr(events, "lists_stamp", lambda: "today")
    monkeypatch.setattr(events, "build_events", lambda: "table")
    monkeypatch.setattr(events, "check_against_orderbook_file", lambda ev: [])
    monkeypatch.setattr(events, "verify", lambda ev: ["checked"])

    def failed_check(ev):
        raise AssertionError("counts")
    for stamp, verify, error in ((None, None, ValueError), ("yesterday", None, ValueError), ("today", failed_check, AssertionError)):
        events.OUT_FILE.write_text("old signals")
        if stamp:
            events.LISTS_FROM.write_text(stamp)
        with monkeypatch.context() as m, pytest.raises(error):              # was: an assertion at most, and the live loop read the old table
            if verify:
                m.setattr(events, "verify", verify)
            events.checked_events()
        assert not events.OUT_FILE.exists() and (tmp_path / "signal_events_outdated.parquet").read_text() == "old signals"
    events.OUT_FILE.write_text("old signals")
    assert events.checked_events() == ("table", ["checked"]) and events.OUT_FILE.exists()


def test_the_number_of_signals_may_only_grow_after_2024(monkeypatch):
    from src.mft import events
    rows = []
    for source in events.EXPECTED_SIGNALS:
        for week, period in (("2024-03-03", "dev"), ("2025-03-02", "test2025")):
            day = pd.Timestamp(week) + pd.Timedelta(days=30 if source == "weekly_lag30" else 1)
            clock = pd.Timedelta(hours=9.5 if source == "B_live" else 17)
            for variant, stocks in (("hedged", events.STOCKS), ("unhedged", events.STOCKS[:2])):
                rows += [dict(source=source, event_id=f"{source}:{week}", info_ts=(day + clock).tz_localize("America/New_York").tz_convert("UTC"), stock=stock,
                              direction=sign, strength=1.0, planned_exit=(day + pd.Timedelta(days=9)).tz_localize("UTC"), period=period, variant=variant,
                              leg=leg, weight=1.0, entry_session=day) for stock, sign, leg in stocks]
    table = pd.DataFrame(rows).sort_values("info_ts", ignore_index=True)
    for counts, fine in (((1, 1), True), ((1, 0), True), ((1, 2), False), ((2, 1), False), ((0, 1), False)):
        monkeypatch.setattr(events, "EXPECTED_SIGNALS", dict.fromkeys(events.EXPECTED_SIGNALS, counts))
        if fine:
            assert "all checks passed" in events.verify(table)[-1]
        else:
            with pytest.raises(AssertionError, match="A: 1 signals up to 2024 and 1 later ones.*EXPECTED_SIGNALS"):
                events.verify(table)


def test_the_stamp_of_the_lists_follows_the_model_data(tmp_path, monkeypatch):
    from src.mft import events
    monkeypatch.setattr(events, "DATA", tmp_path)
    (tmp_path / "model_data.csv").write_text("month,flights\n2025-03,100\n")
    a = events.lists_stamp()
    (tmp_path / "model_data.csv").write_text("month,flights\n2025-03,104\n")
    assert len(a) == 64 and a != events.lists_stamp()


def test_a_short_replay_leaves_no_table_of_an_older_one(tmp_path, monkeypatch):
    from src.bot import run_bot
    monkeypatch.setattr(run_bot, "inventory_summary_text", lambda res, meta: "text")
    monkeypatch.setattr(run_bot, "_inventory_html", lambda path, res, meta: path.write_text("html") and path)
    frame = pd.DataFrame({"x": [1]})
    res = {"orders": frame, "steps": frame, "daily": frame, "start": "", "end": "", "variant": "", "params": {}, "use_kill": True, "use_stops": True,
           "min_order_usd": 0, "first_step": "", "summary": {"net_pnl": 1.0}}
    meta = {"label": "x", "sample": "dev"}
    assert len(run_bot.write_inventory_outputs(tmp_path, res, meta)) == 6 and len(list(tmp_path.iterdir())) == 6
    assert len(run_bot.write_inventory_outputs(tmp_path, res, meta, summary_only=True)) == 2
    assert sorted(f.name for f in tmp_path.iterdir()) == ["replay_summary.json", "replay_summary.txt"]       # was: all six


def test_step_2_writes_the_planned_trades_as_well(tmp_path, monkeypatch):
    from src import step2_sleeves as step2
    written = []
    monkeypatch.setattr(step2, "run_configs", lambda dry_run: pd.DataFrame({"config": ["A"]}))
    monkeypatch.setattr(step2, "load_model_data", lambda: "data of today")
    monkeypatch.setattr(step2.sleeves_lib, "build_all_sleeves", lambda md: ({"A": md}, []))
    monkeypatch.setattr(step2.sleeves_lib, "write_planned_tables", written.append)
    monkeypatch.setattr(sys, "argv", ["step2"])
    step2.main()
    assert written == [{"A": "data of today"}]
    monkeypatch.setattr(sys, "argv", ["step2", "--dry-run"])
    step2.main()
    assert len(written) == 1


def test_step_4_names_the_order_of_its_runs(capsys):
    from src import step4_final
    with pytest.raises(SystemExit):
        step4_final.main([])                                                # was: a ValueError about the price source None
    assert "--source free, --source databento, --stage blend" in capsys.readouterr().err
