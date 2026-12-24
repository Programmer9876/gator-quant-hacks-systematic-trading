"""
Offline tests for OpenSky round 2 (decision D42):
    src/step0n3_opensky_round2.py   the metered fetcher (plans, caps, floors, 429 stop)
    src/step0n4_opensky_coverage.py the FAA-vs-OpenSky coverage and COVID snapshot tables

NO real OpenSky call is ever made here: requests.get / requests.post are patched to fail
loudly in every test, and the fetcher is driven through its injectable HTTP layer.

Run:  python -m pytest tests/test_opensky_round2.py -q
"""
from __future__ import annotations

import csv
import dataclasses
import json
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

from src import step0n2_opensky_extra_fetch as step0n2
from src import step0n3_opensky_round2 as r2

ROOT = Path(__file__).resolve().parents[1]
CUTOFF = date(2024, 12, 31)                      # D20 / D37
FAKE_TOKEN = "TOKEN-for-tests-" + "9f8e7d6c"            # in two pieces: src/check_secrets.py must not take them for real keys
FAKE_SECRET = "SECRET-for-tests-" + "1a2b3c4d"


# --------------------------------------------------------------------------------- #
# Fixtures and fakes
# --------------------------------------------------------------------------------- #
@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Any attempt to use requests directly fails the test."""
    def boom(*a, **k):
        raise AssertionError("a test tried to make a real HTTP request")
    monkeypatch.setattr(requests, "get", boom)
    monkeypatch.setattr(requests, "post", boom)


class FakeResp:
    def __init__(self, status=200, payload=None, headers=None, bad_json=False):
        self.status_code = status
        self._payload = [] if payload is None else payload
        self.headers = headers or {}
        self._bad_json = bad_json
        self.text = ""

    def json(self):
        if self._bad_json:
            raise ValueError("not json")
        return self._payload


class FakeHttp:
    """Stands in for requests.get.  Every 200 lowers the account balance by `cost`;
    `script` maps a 1-based call number to a ready-made FakeResp or an exception."""

    def __init__(self, start_remaining=280, cost=30, script=None, rows_per_call=3):
        self.remaining = start_remaining
        self.cost = cost
        self.script = script or {}
        self.rows_per_call = rows_per_call
        self.calls = []

    def __call__(self, url, headers, params, timeout):
        self.calls.append({"url": url, "headers": dict(headers), "params": dict(params)})
        n = len(self.calls)
        item = self.script.get(n)
        if isinstance(item, Exception):
            raise item
        if item is not None:
            return item
        self.remaining -= self.cost
        payload = [{"icao24": f"abc{n:03d}", "firstSeen": params["begin"] + 10,
                    "lastSeen": params["begin"] + 20, "estArrivalAirport": params["airport"]}
                   for _ in range(self.rows_per_call)]
        return FakeResp(200, payload, {"X-Rate-Limit-Remaining": str(self.remaining)})


class FakeTokenManager:
    def __init__(self):
        self.refreshes = 0

    def get_token(self, force_refresh=False):
        if force_refresh:
            self.refreshes += 1
        return FAKE_TOKEN


NOW = datetime(2026, 10, 3, 17, 0, tzinfo=timezone.utc)
LEDGER_FIELDS = r2.LEDGER_FIELDS


def seed_ledger(path: Path, rows):
    """rows: list of dicts with at least note, cost, remaining_after, utc_time (datetime)."""
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LEDGER_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({"utc_time": r.get("utc_time", NOW - timedelta(minutes=30)).isoformat(),
                        "endpoint": "arrival", "airport": "KVGT", "begin": "2024-07-16",
                        "end": "2024-07-17", "status": 200, "n_rows": 1,
                        "remaining_after": r["remaining_after"], "cost": r.get("cost", 30),
                        "note": r.get("note", "")})


def read_ledger(path: Path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def run(plan, tmp_path, http, *, remaining_in_ledger=280, ledger_rows=None, now=NOW, dry_run=False,
        assume_refilled=False, token_mgr=None, lines=None):
    """Run a plan against a tmp cache dir and tmp ledger; returns (result, ledger, cache_dir, ledger_path)."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(exist_ok=True)
    ledger_path = tmp_path / "credit_log.csv"
    if not ledger_path.exists():
        seed_ledger(ledger_path, ledger_rows if ledger_rows is not None
                    else [{"remaining_after": remaining_in_ledger, "note": "step0n2_extra seeded"}])
    ledger = r2.Ledger(ledger_path, plan.note_tag)
    out = (lines.append) if lines is not None else (lambda s: None)
    res = r2.run_plan(plan, ledger, token_mgr or FakeTokenManager(), dry_run=dry_run, cache_dir=cache_dir,
                      http_get=http, now_fn=lambda: now, assume_refilled=assume_refilled, out=out)
    return res, ledger, cache_dir, ledger_path


def expected_today_calls():
    p7 = (date(2020, 4, 15), date(2020, 4, 16))
    p8 = (date(2020, 6, 4), date(2020, 6, 5))
    out = set()
    for a in ["KLAS", "KHND", "KVGT"]:
        out.add(("P7_apr2020_closed", a, "arrival") + p7)
        out.add(("P7_apr2020_closed", a, "departure") + p7)
        out.add(("P8_jun2020_reopening", a, "arrival") + p8)
    return out


# --------------------------------------------------------------------------------- #
# Plan contents equal D42
# --------------------------------------------------------------------------------- #
def test_plan_today_is_exactly_the_d42_nine_calls():
    plan = r2.build_plan("today")
    assert len(plan.calls) == 9
    assert {tuple(c) for c in plan.calls} == expected_today_calls()
    assert len(set(plan.calls)) == 9                           # no duplicate call
    assert plan.job_cap == 280 and plan.account_floor == 0
    assert len(plan.calls) * r2.EST_COST_PER_CALL == 270       # "expect about 270 credits"
    # P8 departures are NOT part of today's plan
    assert not [c for c in plan.calls if c.window_id.startswith("P8") and c.endpoint == "departure"]
    # arrivals are fetched before departures (they feed the snapshot)
    first_departure = min(i for i, c in enumerate(plan.calls) if c.endpoint == "departure")
    assert all(c.endpoint == "arrival" for c in plan.calls[:first_departure])


def test_plan_p6_p10_is_exactly_the_d42_full_windows():
    plan = r2.build_plan("p6_p10")
    assert plan.job_cap == 3600 and plan.account_floor == 300
    assert len(plan.calls) == 120                               # 5 windows x 4 chunks x 3 airports x 2 endpoints
    assert len(plan.calls) * r2.EST_COST_PER_CALL == 3600
    expected_windows = {
        "P6_may2018_coverage": (date(2018, 5, 9), date(2018, 5, 16)),
        "P7_apr2020_closed": (date(2020, 4, 15), date(2020, 4, 22)),
        "P8_jun2020_reopening": (date(2020, 6, 4), date(2020, 6, 11)),
        "P9_nov2021_intl_reopen": (date(2021, 11, 8), date(2021, 11, 15)),
        "P10_aug2022_normal": (date(2022, 8, 10), date(2022, 8, 17)),
    }
    assert [w.window_id for w in r2.WINDOWS] == list(expected_windows)      # D42 priority order
    for wid, (s, e) in expected_windows.items():
        calls = [c for c in plan.calls if c.window_id == wid]
        assert len(calls) == 24                                  # 720 credits per window
        for airport in ["KLAS", "KHND", "KVGT"]:
            for endpoint in ["arrival", "departure"]:
                chunks = sorted((c.start, c.end) for c in calls if c.airport == airport and c.endpoint == endpoint)
                assert chunks == [(s + timedelta(days=2 * i), s + timedelta(days=2 * i + 1)) for i in range(4)]
                assert chunks[-1][1] == e
    # today's nine calls are a subset of the full plan
    assert {tuple(c) for c in r2.build_plan("today").calls} <= {tuple(c) for c in plan.calls}


def test_plans_match_the_d42_text_in_decisions_md():
    """Guards against drift between the pre-registration (docs/DECISIONS.md D42) and the code."""
    text = (ROOT / "docs" / "DECISIONS.md").read_text(encoding="utf-8")
    line = next((ln for ln in text.splitlines() if ln.startswith("| D42 ")), None)
    if line is None:
        pytest.skip("D42 row not found in docs/DECISIONS.md")
    found = re.findall(r"P(\d+) (\d{4})-(\d{2})-(\d{2})\.\.(\d{2})", line)
    assert len(found) == 5, "expected the five D42 windows P6..P10 in the decision text"
    from_text = {int(n): (date(int(y), int(m), int(d)), date(int(y), int(m), int(e)))
                 for n, y, m, d, e in found}
    from_code = {int(w.window_id.split("_")[0][1:]): (w.start, w.end) for w in r2.WINDOWS}
    assert from_text == from_code
    assert "3,600" in line and "floor 300" in line
    assert "6 calls" in line and "3 calls" in line


def test_no_date_after_2024_12_31_in_any_plan_or_window():
    for w in r2.WINDOWS:
        assert w.start <= w.end <= CUTOFF
    for name in ("today", "p6_p10"):
        for c in r2.build_plan(name).calls:
            assert c.start <= c.end <= CUTOFF
    with pytest.raises(ValueError):
        r2.check_dates([r2.Call("X", "KLAS", "arrival", date(2025, 1, 1), date(2025, 1, 2))])
    with pytest.raises(ValueError):                              # straddling the holdout boundary
        r2.check_dates([r2.Call("X", "KLAS", "arrival", date(2024, 12, 31), date(2025, 1, 1))])
    with pytest.raises(ValueError):                              # more than 2 days
        r2.check_dates([r2.Call("X", "KLAS", "arrival", date(2020, 4, 15), date(2020, 4, 17))])
    with pytest.raises(ValueError):
        r2.build_plan("nonsense")


def test_cache_naming_chunking_and_ledger_columns_identical_to_step0n2(tmp_path):
    assert r2.LEDGER_FIELDS == step0n2.LEDGER_FIELDS and len(r2.LEDGER_FIELDS) == 10
    assert (r2.AIRPORTS, r2.ENDPOINTS, r2.WINDOW_DAYS) == (step0n2.AIRPORTS, step0n2.ENDPOINTS, step0n2.WINDOW_DAYS)
    assert (r2.TOKEN_URL, r2.API_BASE) == (step0n2.TOKEN_URL, step0n2.API_BASE)
    assert r2.RAW_OPENSKY == step0n2.RAW_OPENSKY
    starts = [date(2018, 5, 9), date(2020, 2, 28), date(2020, 4, 15), date(2024, 7, 10), date(2024, 12, 30)]
    for s in starts:
        for length in (1, 2, 3, 7, 8):
            e = s + timedelta(days=length - 1)
            assert list(r2.chunk_date_range(s, e, 2)) == list(step0n2.chunk_date_range(s, e, 2))
            assert r2.epoch_bounds(s, e) == step0n2.epoch_bounds(s, e)
            for ep in ("arrival", "departure"):
                for ap in ("KLAS", "KHND", "KVGT"):
                    assert r2.cache_path(ep, ap, s, e) == step0n2.cache_path(ep, ap, s, e)
    assert r2.cache_path("arrival", "KLAS", date(2020, 4, 15), date(2020, 4, 16)).name == \
        "arrival_KLAS_2020-04-15_2020-04-16.json"


# --------------------------------------------------------------------------------- #
# Caps, floor, 429 / 403 stop (mocked HTTP)
# --------------------------------------------------------------------------------- #
def test_today_plan_runs_nine_calls_logs_every_row_and_ends_at_10_credits(tmp_path):
    plan = r2.build_plan("today")
    http = FakeHttp(start_remaining=280)
    res, ledger, cache_dir, ledger_path = run(plan, tmp_path, http)
    assert res.stopped is None and res.fetched == 9 and len(http.calls) == 9
    assert res.credits_this_run == 270 and ledger.last_remaining == 10 and ledger.job_spent == 270
    rows = read_ledger(ledger_path)
    assert len(rows) == 1 + 9                                           # seeded row + 9 new
    new = rows[1:]
    assert all(list(r.keys()) == LEDGER_FIELDS for r in new)           # same 10 columns
    assert all(r["status"] == "200" and r["cost"] == "30" for r in new)
    assert all(r["note"].startswith("step0n3_round2 plan=today") for r in new)
    assert [int(r["remaining_after"]) for r in new] == [250, 220, 190, 160, 130, 100, 70, 40, 10]
    for c in plan.calls:                                                # step0n2 file names, JSON list inside
        p = r2.cache_path(c.endpoint, c.airport, c.start, c.end, cache_dir)
        assert p.exists() and isinstance(json.loads(p.read_text()), list)
    assert len(list(cache_dir.glob("*.json"))) == 9 and not list(cache_dir.glob("*.tmp"))
    # request details: the right endpoint, airport and [begin, end) epochs, bearer header present
    first = http.calls[0]
    assert first["url"] == "https://opensky-network.org/api/flights/arrival"
    assert first["params"] == {"airport": "KLAS", "begin": 1586908800, "end": 1587081600}
    assert first["headers"] == {"Authorization": f"Bearer {FAKE_TOKEN}"}
    assert http.calls[-1]["url"].endswith("/flights/departure")
    # a 10th call would be refused by the plan's own floor 0 (10 - 30 < 0)
    ok, why = r2.can_afford(job_spent=ledger.job_spent, job_cap=plan.job_cap, balance=10,
                            account_floor=plan.account_floor)
    assert not ok
    # re-running makes no further request: every chunk is cached
    http2 = FakeHttp(start_remaining=10)
    res2, _, _, ledger_path2 = run(plan, tmp_path, http2)
    assert http2.calls == [] and res2.cached == 9 and res2.fetched == 0
    assert len(read_ledger(ledger_path2)) == 10


def test_job_cap_stops_before_the_call_that_would_exceed_it(tmp_path):
    plan = dataclasses.replace(r2.build_plan("today"), job_cap=60)
    http = FakeHttp(start_remaining=280)
    res, ledger, cache_dir, _ = run(plan, tmp_path, http)
    assert len(http.calls) == 2 and res.fetched == 2
    assert res.stopped and res.stopped.kind == "job_cap"
    assert ledger.job_spent == 60
    assert len(list(cache_dir.glob("*.json"))) == 2


def test_job_cap_counts_only_this_plans_rows_across_reruns(tmp_path):
    """Spend under the same tag from an earlier run counts; other jobs' rows do not."""
    plan = r2.build_plan("today")                                       # cap 280
    seeded = [
        {"remaining_after": 3000, "cost": 1470, "note": "step0n2_extra P4/P5 scatter-across-seasons fetch"},
        {"remaining_after": 2000, "cost": 1000, "note": "step0n3_round2 plan=p6_p10 (D42 ...)"},   # other plan
        {"remaining_after": 280, "cost": 240, "note": "step0n3_round2 plan=today (D42 ...)"},      # own earlier run
    ]
    http = FakeHttp(start_remaining=280)
    res, ledger, _, _ = run(plan, tmp_path, http, ledger_rows=seeded)
    assert ledger.job_spent == 240 + 30                                  # own 240 + this run's one call
    assert len(http.calls) == 1                                          # 270 + 30 > 280 -> stop
    assert res.stopped and res.stopped.kind == "job_cap"


def test_account_floor_stops_before_the_call_that_would_break_it(tmp_path):
    plan = dataclasses.replace(r2.build_plan("p6_p10"), account_floor=100)
    http = FakeHttp(start_remaining=160)
    res, ledger, _, _ = run(plan, tmp_path, http, remaining_in_ledger=160)
    assert len(http.calls) == 2                                          # 160 -> 130 -> 100, then 100-30 < 100
    assert res.stopped and res.stopped.kind == "account_floor"
    assert ledger.last_remaining == 100


def test_p6_p10_refuses_to_start_today_with_ten_credits_left(tmp_path):
    plan = r2.build_plan("p6_p10")                                       # floor 300
    http = FakeHttp(start_remaining=10)
    res, _, cache_dir, _ = run(plan, tmp_path, http, remaining_in_ledger=10)
    assert http.calls == [] and res.fetched == 0
    assert res.stopped and res.stopped.kind == "account_floor"
    assert list(cache_dir.glob("*.json")) == []


@pytest.mark.parametrize("code", [429, 403])
def test_http_429_or_403_stops_immediately_and_is_logged(tmp_path, code):
    plan = r2.build_plan("today")
    blocked = FakeResp(code, headers={"X-Rate-Limit-Retry-After-Seconds": "3600"})
    http = FakeHttp(start_remaining=280, script={3: blocked})
    res, ledger, cache_dir, ledger_path = run(plan, tmp_path, http)
    assert len(http.calls) == 3                                          # nothing is requested after the stop
    assert res.fetched == 2 and res.stopped and res.stopped.kind == f"http_{code}"
    rows = read_ledger(ledger_path)
    last = rows[-1]
    assert last["status"] == str(code) and last["n_rows"] == "0" and "stopping" in last["note"]
    assert "3600" in last["note"] or code == 403
    assert len(list(cache_dir.glob("*.json"))) == 2                      # the blocked chunk is not cached
    assert ledger.job_spent == 60                                        # a blocked call costs nothing


def test_remaining_below_floor_after_a_call_caches_that_chunk_then_stops(tmp_path):
    plan = dataclasses.replace(r2.build_plan("p6_p10"), account_floor=100)
    # second response reports 99 remaining (somebody else used credits): below the floor of 100
    low = FakeResp(200, [{"icao24": "aaaaaa"}], {"X-Rate-Limit-Remaining": "99"})
    http = FakeHttp(start_remaining=400, script={2: low})
    res, _, cache_dir, ledger_path = run(plan, tmp_path, http, remaining_in_ledger=400)
    assert len(http.calls) == 2 and res.stopped and res.stopped.kind == "account_floor"
    assert len(list(cache_dir.glob("*.json"))) == 2                      # data already paid for is kept
    assert read_ledger(ledger_path)[-1]["remaining_after"] == "99"


def test_404_means_empty_chunk_and_the_run_continues(tmp_path):
    plan = r2.build_plan("today")
    empty = FakeResp(404, headers={"X-Rate-Limit-Remaining": "250"})
    http = FakeHttp(start_remaining=280, script={1: empty})
    # after the scripted 404 the fake still has 280 internally; make it consistent with the header
    http.remaining = 250
    res, _, cache_dir, ledger_path = run(plan, tmp_path, http)
    assert res.stopped is None and len(http.calls) == 9
    rows = read_ledger(ledger_path)
    assert rows[1]["status"] == "404" and rows[1]["n_rows"] == "0" and rows[1]["cost"] == "30"
    assert len(list(cache_dir.glob("*.json"))) == 8                      # the 404 chunk is not cached


def sub(tmp_path: Path, name: str) -> Path:
    d = tmp_path / name
    d.mkdir()
    return d


def test_unexpected_status_network_error_and_missing_header_all_stop(tmp_path):
    plan = r2.build_plan("today")
    # 500: logged, then stop
    http = FakeHttp(script={2: FakeResp(500, headers={"X-Rate-Limit-Remaining": "250"})})
    res, _, _, ledger_path = run(plan, sub(tmp_path, "a"), http)
    assert res.stopped.kind == "http_error" and len(http.calls) == 2
    assert read_ledger(ledger_path)[-1]["status"] == "500"
    # network error: the attempt is logged (cost unknown) and nothing is cached for it
    http = FakeHttp(script={2: requests.ConnectionError("boom")})
    res, _, cache_dir, ledger_path = run(plan, sub(tmp_path, "b"), http)
    assert res.stopped.kind == "network" and len(http.calls) == 2
    assert read_ledger(ledger_path)[-1]["status"].startswith("network_error")
    assert len(list(cache_dir.glob("*.json"))) == 1
    # 200 without the balance header: cache + log it, then stop (the floor cannot be enforced)
    http = FakeHttp(script={2: FakeResp(200, [{"icao24": "bbbbbb"}], {})})
    res, _, cache_dir, _ = run(plan, sub(tmp_path, "c"), http)
    assert res.stopped.kind == "no_header" and len(http.calls) == 2
    assert len(list(cache_dir.glob("*.json"))) == 2
    # 200 whose body is not JSON: logged, not cached, stop
    http = FakeHttp(script={1: FakeResp(200, headers={"X-Rate-Limit-Remaining": "250"}, bad_json=True)})
    res, _, cache_dir, ledger_path = run(plan, sub(tmp_path, "d"), http)
    assert res.stopped.kind == "bad_json" and list(cache_dir.glob("*.json")) == []
    assert read_ledger(ledger_path)[-1]["status"] == "200(bad_json)"
    # 200 with valid JSON that is not a list of flights (for example an error object): logged, not cached, stop
    http = FakeHttp(script={1: FakeResp(200, {"error": "something"}, {"X-Rate-Limit-Remaining": "250"})})
    res, _, cache_dir, ledger_path = run(plan, sub(tmp_path, "e"), http)
    assert res.stopped.kind == "bad_json" and list(cache_dir.glob("*.json")) == []
    assert read_ledger(ledger_path)[-1]["status"] == "200(unexpected_json)"


def test_401_refreshes_the_token_once_and_retries_once(tmp_path):
    plan = r2.build_plan("today")
    http = FakeHttp(script={1: FakeResp(401)})
    tm = FakeTokenManager()
    res, _, _, ledger_path = run(plan, tmp_path, http, token_mgr=tm)
    assert tm.refreshes == 1
    assert len(http.calls) == 10                                         # 9 calls + one 401 retry
    assert len(read_ledger(ledger_path)) == 10 and res.stopped is None


def test_dry_run_touches_nothing(tmp_path):
    plan = r2.build_plan("today")

    def never(*a, **k):
        raise AssertionError("dry-run must not call the API")

    class NoToken:
        def get_token(self, force_refresh=False):
            raise AssertionError("dry-run must not ask for a token")

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    ledger_path = tmp_path / "credit_log.csv"
    seed_ledger(ledger_path, [{"remaining_after": 280, "note": "x"}])
    before = ledger_path.read_text()
    ledger = r2.Ledger(ledger_path, plan.note_tag)
    res = r2.run_plan(plan, ledger, NoToken(), dry_run=True, cache_dir=cache_dir, http_get=never,
                      now_fn=lambda: NOW, out=lambda s: None)
    assert res.would_fetch == 9 and res.fetched == 0 and res.stopped is None
    assert ledger_path.read_text() == before and list(cache_dir.iterdir()) == []


def test_stale_ledger_balance_is_unknown_and_the_first_header_decides(tmp_path):
    """After the daily refill the ledger still says 10: the run must not refuse to start,
    and the first call's cost is inferred (never negative)."""
    plan = r2.build_plan("p6_p10")
    last_night = NOW - timedelta(hours=12)                               # an earlier UTC day
    next_day = datetime(2026, 10, 4, 0, 30, tzinfo=timezone.utc)
    seeded = [{"remaining_after": 10, "note": "step0n3_round2 plan=today (D42 ...)",
               "utc_time": last_night}]
    ledger_path = tmp_path / "credit_log.csv"
    seed_ledger(ledger_path, seeded)
    led = r2.Ledger(ledger_path, plan.note_tag)
    led.reload()
    bal, why = led.balance(next_day)
    assert bal is None and "earlier UTC day" in why
    assert led.balance(last_night + timedelta(hours=1))[0] == 10         # same UTC day: trusted
    assert led.balance(next_day, assume_refilled=True)[0] == 4000
    # drive 3 calls on the new day (cap lowered so the test stays short)
    short = dataclasses.replace(plan, job_cap=90)
    http = FakeHttp(start_remaining=4000)
    res, ledger, _, ledger_path = run(short, tmp_path, http, now=next_day, ledger_rows=seeded)
    assert len(http.calls) == 3 and res.stopped.kind == "job_cap"
    rows = read_ledger(ledger_path)
    costs = [int(r["cost"]) for r in rows[1:]]
    assert costs == [30, 30, 30] and rows[1]["remaining_after"] == "3970"
    assert "inferred" in rows[1]["note"]


def test_ledger_cost_is_never_negative_after_a_refill(tmp_path):
    p = tmp_path / "credit_log.csv"
    seed_ledger(p, [{"remaining_after": 10, "note": "x"}])
    led = r2.Ledger(p, "step0n3_round2 plan=today")
    led.reload()
    cost = led.append(endpoint="arrival", airport="KLAS", begin="2020-04-15", end="2020-04-16", status=200,
                      n_rows=1, remaining_after=3970, note="step0n3_round2 plan=today", now=NOW)
    assert cost == 30


def test_simulate_budget():
    s = r2.simulate_budget(9, 280, 0, 280, 0)
    assert (s["calls_allowed"], s["stop_reason"], s["balance_after"]) == (9, None, 10)
    s = r2.simulate_budget(111, 10, 270, 3600, 300)
    assert s["calls_allowed"] == 0 and "account floor" in s["stop_reason"]
    s = r2.simulate_budget(111, 4000, 270, 3600, 300)
    assert (s["calls_allowed"], s["balance_after"]) == (111, 670)
    s = r2.simulate_budget(10, 4000, 0, 120, 0)
    assert s["calls_allowed"] == 4 and "job cap" in s["stop_reason"]
    assert r2.simulate_budget(5, None, 0, 3600, 300)["calls_allowed"] == 5   # unknown balance: only the cap bites


def test_dry_run_numbers_for_p6_p10_with_todays_nine_chunks_cached(tmp_path):
    plan = r2.build_plan("p6_p10")
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    for c in r2.build_plan("today").calls:                               # pretend today's fetch happened
        r2.cache_path(c.endpoint, c.airport, c.start, c.end, cache_dir).write_text("[]")
    ledger_path = tmp_path / "credit_log.csv"
    seed_ledger(ledger_path, [
        {"remaining_after": 10, "cost": 270, "note": "step0n3_round2 plan=today (D42 ...)"}])
    ledger = r2.Ledger(ledger_path, plan.note_tag)
    lines = []
    res = r2.run_plan(plan, ledger, FakeTokenManager(), dry_run=True, cache_dir=cache_dir,
                      http_get=lambda *a: (_ for _ in ()).throw(AssertionError("no call")),
                      now_fn=lambda: NOW, out=lines.append)
    assert res.cached == 9 and res.would_fetch == 111
    r2.print_dry_run_report(plan, ledger, res, NOW, False, out=lines.append)
    text = "\n".join(lines)
    assert "111 would be requested = 3330 credits" in text
    assert "job cap 3600: OK" in text
    assert "if run NOW: 0 of 111 calls allowed" in text and "account floor" in text
    assert "111 of 111 calls allowed, account would end at 670" in text


def test_windows_file_describes_both_plans_and_stays_inside_the_development_period(tmp_path):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    ledger_path = tmp_path / "credit_log.csv"
    seed_ledger(ledger_path, [{"remaining_after": 10, "cost": 270, "note": "step0n3_round2 plan=today (D42)"}])
    path = tmp_path / "_round2_windows.json"
    payload = r2.write_windows_file(path, cache_dir, ledger_path)
    assert json.loads(path.read_text()) == json.loads(json.dumps(payload))
    assert payload["plans"]["today"]["calls"] == 9 and payload["plans"]["today"]["credits_if_all_requested"] == 270
    assert payload["plans"]["p6_p10"]["calls"] == 120 and payload["plans"]["p6_p10"]["job_cap"] == 3600
    assert payload["plans"]["today"]["spent_so_far_per_ledger"] == 270
    assert payload["plans"]["p6_p10"]["spent_so_far_per_ledger"] == 0
    assert payload["plans"]["today"]["coverage"]["chunks_present"] == 0
    for w in payload["windows"]:
        assert date.fromisoformat(w["end"]) <= CUTOFF
    for p in payload["plans"].values():
        for m in p["coverage"]["missing_chunks"]:
            assert date.fromisoformat(m["chunk_end"]) <= CUTOFF


def test_token_and_secret_never_reach_files_or_printed_output(tmp_path, capsys):
    creds = tmp_path / "credentials.json"
    creds.write_text(json.dumps({"clientId": "client-for-tests", "clientSecret": FAKE_SECRET}))
    seen = {}

    def fake_post(url, data=None, timeout=None):
        seen["url"], seen["data"] = url, dict(data)
        return FakeResp(200, {"access_token": FAKE_TOKEN, "expires_in": 1800})

    tm = r2.TokenManager(creds, http_post=fake_post)
    plan = r2.build_plan("today")
    lines = []
    http = FakeHttp(start_remaining=280)
    res, _, cache_dir, ledger_path = run(plan, tmp_path, http, token_mgr=tm, lines=lines)
    assert res.stopped is None and seen["url"] == r2.TOKEN_URL and seen["data"]["client_secret"] == FAKE_SECRET
    r2.write_windows_file(tmp_path / "_round2_windows.json", cache_dir, ledger_path)
    everything = "\n".join(lines) + capsys.readouterr().out
    for p in tmp_path.rglob("*"):
        if p.is_file() and p.name != "credentials.json":
            everything += p.read_text(errors="ignore")
    assert FAKE_SECRET not in everything and FAKE_TOKEN not in everything
    # a failed token request does not leak the secret either
    bad = r2.TokenManager(creds, http_post=lambda *a, **k: FakeResp(401))
    with pytest.raises(r2.StopRun) as e:
        bad.get_token()
    assert FAKE_SECRET not in str(e.value)


# --------------------------------------------------------------------------------- #
# Command line (paths pointed at a temp folder, HTTP and token faked)
# --------------------------------------------------------------------------------- #
def point_module_at(tmp_path, monkeypatch, http=None, remaining=280):
    """Redirect step0n3's file locations to tmp_path and fake the network; returns the paths used."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    ledger_path = tmp_path / "credit_log.csv"
    seed_ledger(ledger_path, [{"remaining_after": remaining, "note": "step0n2_extra seeded",
                               "utc_time": datetime.now(timezone.utc) - timedelta(minutes=5)}])
    monkeypatch.setattr(r2, "RAW_OPENSKY", cache_dir)
    monkeypatch.setattr(r2, "CREDIT_LOG_PATH", ledger_path)
    monkeypatch.setattr(r2, "ROUND2_WINDOWS_PATH", tmp_path / "_round2_windows.json")
    monkeypatch.setattr(r2, "CREDENTIALS_PATH", tmp_path / "no_credentials_needed.json")
    monkeypatch.setattr(r2, "TokenManager", lambda *a, **k: FakeTokenManager())
    if http is not None:
        monkeypatch.setattr(r2, "default_http_get", http)
    return cache_dir, ledger_path


def test_cli_dry_run_p6_p10_reports_the_plan_and_touches_nothing_real(tmp_path, monkeypatch, capsys):
    real_ledger, real_windows = r2.CREDIT_LOG_PATH, r2.ROUND2_WINDOWS_PATH
    before = (real_ledger.read_bytes() if real_ledger.exists() else b"",
              real_windows.read_bytes() if real_windows.exists() else b"")

    def no_call(*a):
        raise AssertionError("no API call in a dry run")

    cache_dir, ledger_path = point_module_at(tmp_path, monkeypatch, remaining=10, http=no_call)
    rc = r2.main(["--plan", "p6_p10", "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "120 chunk-calls in the plan, 0 already cached, 120 would be requested = 3600 credits" in out
    assert "if run NOW: 0 of 120 calls allowed" in out and "account floor" in out
    assert "120 of 120 calls allowed, account would end at 400" in out          # 4000 - 3600, above the floor of 300
    assert (tmp_path / "_round2_windows.json").exists() and list(cache_dir.iterdir()) == []
    assert len(read_ledger(ledger_path)) == 1                                    # still only the seeded row
    after = (real_ledger.read_bytes() if real_ledger.exists() else b"",
             real_windows.read_bytes() if real_windows.exists() else b"")
    assert before == after, "the test touched the real ledger or the real _round2_windows.json"


def test_cli_real_run_of_the_today_plan_with_faked_http(tmp_path, monkeypatch, capsys):
    http = FakeHttp(start_remaining=280)
    cache_dir, ledger_path = point_module_at(tmp_path, monkeypatch, http=http)
    rc = r2.main(["--plan", "today"])
    out = capsys.readouterr().out
    assert rc == 0 and len(http.calls) == 9
    assert "9 calls fetched, 0 already cached, 270 credits spent" in out
    assert "plan lifetime: 270/280" in out and "last X-Rate-Limit-Remaining: 10" in out
    assert len(list(cache_dir.glob("*.json"))) == 9
    http2 = FakeHttp(start_remaining=10)
    monkeypatch.setattr(r2, "default_http_get", http2)
    assert r2.main(["--plan", "today"]) == 0 and http2.calls == []               # second run: all cached


def test_cli_exit_code_is_1_when_the_run_stops_early(tmp_path, monkeypatch, capsys):
    http = FakeHttp(start_remaining=280, script={2: FakeResp(429)})
    point_module_at(tmp_path, monkeypatch, http=http)
    assert r2.main(["--plan", "today"]) == 1
    assert "[STOPPED] http_429" in capsys.readouterr().out and len(http.calls) == 2


def test_note_tags_are_distinct_and_do_not_pose_as_step0n2_rows():
    today, full = r2.build_plan("today"), r2.build_plan("p6_p10")
    assert today.note_tag != full.note_tag
    assert not today.note_tag.startswith(full.note_tag) and not full.note_tag.startswith(today.note_tag)
    for p in (today, full):
        assert p.note_tag.startswith("step0n3_round2") and not p.note_tag.startswith("step0n2_extra")


# --------------------------------------------------------------------------------- #
# Coverage analysis: pure functions on toy data with hand-computed answers
# --------------------------------------------------------------------------------- #
from src import step0n_opensky_visits as visits_builder      # noqa: E402
from src import step0n4_opensky_coverage as cov4             # noqa: E402


def utc_ts(y, m, d, hh=0, mm=0):
    return int(datetime(y, m, d, hh, mm, tzinfo=timezone.utc).timestamp())


def toy_records(rows):
    """rows: (airport, direction, ts, typecode) -> records frame shaped like read_cached + add_classes."""
    df = pd.DataFrame([{"window_id": "W", "airport": a, "direction": d, "icao24": f"x{i:05d}", "ts": ts,
                        "callsign": "", "typecode": tc} for i, (a, d, ts, tc) in enumerate(rows)])
    df["cls"] = df["typecode"].map(lambda t: cov4.CLASS_NAME[visits_builder.classify_aircraft(t)])
    return df


def toy_spans(window, airport, direction, start, end, n_planned=1):
    return pd.DataFrame([(window, airport, direction, start, end, n_planned)],
                        columns=["window_id", "airport", "direction", "chunk_start", "chunk_end", "n_planned"])


def test_the_aircraft_type_mapping_is_the_visits_builders_own_function():
    assert cov4.classify_aircraft is visits_builder.classify_aircraft
    assert cov4.BIZJET_TYPECODES is visits_builder.BIZJET_TYPECODES

    def fake_lookup(icaos, allow_network):
        return pd.DataFrame({"typecode": ["GLF5", "B738", "C172", None, "PC12"]},
                            index=pd.Index(["a1", "a2", "a3", "a4", "a5"], name="icao24"))

    recs = pd.DataFrame({"icao24": ["a1", "a2", "a3", "a4", "a5", "zz"], "ts": 1})
    out = cov4.add_classes(recs, lookup_fn=fake_lookup)
    assert out["cls"].tolist() == ["bizjet", "airline", "other_unknown", "other_unknown", "turboprop", "other_unknown"]
    assert out["typecode"].isna().tolist() == [False, False, False, True, False, True]


def test_local_day_needs_every_utc_date_it_touches():
    covered = {date(2019, 11, 13), date(2019, 11, 14)}
    assert cov4.local_day_is_covered(date(2019, 11, 13), covered)          # PST: 11-13 08:00Z .. 11-14 08:00Z
    assert not cov4.local_day_is_covered(date(2019, 11, 14), covered)      # reaches into 11-15
    assert not cov4.local_day_is_covered(date(2019, 11, 12), covered)      # starts on 11-12
    assert cov4.local_day_is_covered(date(2019, 7, 1), {date(2019, 7, 1), date(2019, 7, 2)})        # PDT
    assert cov4.local_day_is_covered(date(2019, 3, 10), {date(2019, 3, 10), date(2019, 3, 11)})     # 23-hour DST day


def test_opensky_daily_counts_utc_days_and_complete_local_days():
    # one 2-day chunk 2020-04-15..16 (PDT: local = UTC - 7)
    recs = toy_records([
        ("KLAS", "arrival", utc_ts(2020, 4, 15, 3), "GLF5"),      # UTC 04-15, local 04-14 20:00 (outside the chunk's complete local days)
        ("KLAS", "arrival", utc_ts(2020, 4, 15, 12), "B738"),     # UTC 04-15, local 04-15
        ("KLAS", "arrival", utc_ts(2020, 4, 15, 23), "B738"),     # UTC 04-15, local 04-15 16:00
        ("KLAS", "arrival", utc_ts(2020, 4, 16, 8), "GLF5"),      # UTC 04-16, local 04-16 01:00
        ("KLAS", "arrival", utc_ts(2020, 4, 16, 23, 30), None),   # UTC 04-16, local 04-16 16:30, no type -> other_unknown
    ])
    daily, known = cov4.opensky_daily(recs, toy_spans("W", "KLAS", "arrival", date(2020, 4, 15), date(2020, 4, 16)))
    got = {(r["date"], r["class"]): (r["opensky_utc"], r["opensky_local"]) for _, r in daily.iterrows()}
    d15, d16 = date(2020, 4, 15), date(2020, 4, 16)
    assert got[(d15, "airline")] == (2, 2)
    assert got[(d15, "bizjet")][0] == 1 and got[(d15, "bizjet")][1] == 0       # the 03:00Z jet belongs to local 04-14
    assert got[(d15, "turboprop")] == (0, 0) and got[(d15, "other_unknown")] == (0, 0)
    assert got[(d16, "bizjet")][0] == 1 and got[(d16, "other_unknown")][0] == 1
    assert all(np.isnan(got[(d16, k)][1]) for k in cov4.BASIC_CLASSES)      # local 04-16 runs into 04-17, which was not fetched
    assert known == {("KLAS", "arrival", d15): 3, ("KLAS", "arrival", d16): 1}   # records with a type code per UTC day
    assert set(daily["window_chunks"]) == {"1/1"}


def test_records_outside_their_chunk_are_not_counted_twice(tmp_path):
    """read_cached keeps only records inside [begin, end) of their own chunk."""
    lo, hi = r2.epoch_bounds(date(2020, 4, 15), date(2020, 4, 16))
    payload = [{"icao24": "AAA111", "lastSeen": lo, "callsign": "N1 "},        # first second: kept
               {"icao24": "BBB222", "lastSeen": hi - 1},                        # last second: kept
               {"icao24": "CCC333", "lastSeen": hi},                            # belongs to the next chunk: dropped
               {"icao24": "DDD444", "lastSeen": None}]                          # no timestamp: dropped
    (tmp_path / "arrival_KLAS_2020-04-15_2020-04-16.json").write_text(json.dumps(payload))
    recs, spans = cov4.read_cached([("W", date(2020, 4, 15), date(2020, 4, 16))], tmp_path)
    assert recs["icao24"].tolist() == ["aaa111", "bbb222"] and recs["callsign"].tolist() == ["N1", ""]
    assert len(spans) == 1 and spans.iloc[0]["n_planned"] == 1


def test_safe_ratio_is_nan_when_the_faa_count_is_zero():
    r = cov4.safe_ratio(pd.Series([90, 5, 0, 7]), pd.Series([100, 0, 10, np.nan]))
    assert r.iloc[0] == pytest.approx(0.9) and np.isnan(r.iloc[1]) and r.iloc[2] == 0.0 and np.isnan(r.iloc[3])


def test_pooled_ratio_is_sum_over_sum_not_the_mean_of_daily_ratios():
    base = {"airport": "KLAS", "direction": "arrival", "class": "airline", "year": 2019, "opensky_local": np.nan,
            "tfmsc_local_basis": np.nan, "n_known_type": np.nan, "ratio_local": np.nan, "coverage_flag": ""}
    day = pd.DataFrame([{**base, "opensky_utc": 10, "tfmsc": 10, "ratio_utc": 1.0},
                        {**base, "opensky_utc": 100, "tfmsc": 50, "ratio_utc": 2.0}])
    s = cov4.summarize(day)
    row = s[(s["year"] == 2019) & (~s["low_cov_days_excluded"].astype(bool))].iloc[0]
    assert row["opensky_utc"] == 110 and row["tfmsc"] == 60
    assert row["ratio_utc"] == pytest.approx(110 / 60)               # 1.8333, not (1.0 + 2.0) / 2
    assert np.isnan(row["ratio_local"])                              # no complete local days in this toy


def test_tfmsc_classes_use_the_same_mapping_and_the_dates_are_capped(tmp_path):
    rows = [  # date, airport, flight_type, type_class, ac_code, arrivals, departures
        (pd.Timestamp("2020-04-15"), "LAS", "Domestic", "longrange_bizjet", "GLF5", 3, 1),
        (pd.Timestamp("2020-04-15"), "LAS", "Domestic", "light_jet", "C510", 2, 2),       # a business jet, but not in the builder's list
        (pd.Timestamp("2020-04-15"), "LAS", "Domestic", "airline_narrowbody", "B738", 10, 9),
        (pd.Timestamp("2020-04-15"), "LAS", "Domestic", "piston", "C172", 4, 4),
        (pd.Timestamp("2020-04-15"), "LAS", "Domestic", "turboprop", "PC12", 1, 1),
        (pd.Timestamp("2024-12-31"), "LAS", "Domestic", "airline_narrowbody", "B738", 7, 7),
        (pd.Timestamp("2025-01-01"), "LAS", "Domestic", "airline_narrowbody", "B738", 999, 999),   # holdout: must never load
    ]
    path = tmp_path / "tfmsc.parquet"
    pd.DataFrame(rows, columns=["date", "airport", "flight_type", "type_class", "ac_code", "arrivals", "departures"]).to_parquet(path)
    tf = cov4.load_tfmsc(path)
    assert max(tf["date"]) <= CUTOFF and 999 not in set(tf["arrivals"])
    daily = cov4.tfmsc_daily(tf, {date(2020, 4, 15)})

    def g(cls, direction="arrival", ap="KLAS"):
        sel = daily[(daily["airport"] == ap) & (daily["direction"] == direction) & (daily["class"] == cls)]
        return int(sel["tfmsc"].iloc[0])

    assert (g("bizjet"), g("airline"), g("turboprop"), g("other_unknown")) == (3, 10, 1, 6)     # C510 + C172 are 'other'
    assert g("all") == 20 and g("bizjet_turboprop") == 4
    assert g(cov4.TFMSC_ONLY) == 5                                   # GLF5 + C510 sit in TFMSC's business-jet buckets
    assert g("bizjet", "departure") == 1 and g("all", "departure") == 17
    assert g("all", ap="KHND") == 0                                  # airports without rows get zeros, not gaps


def build_toy_world():
    """Baseline window WB (2019-04-24..05-01) and event window WE (2020-04-15..16), airline-type arrivals at KLAS only."""
    wb_counts = {date(2019, 4, 24): 10, date(2019, 4, 25): 20, date(2019, 4, 26): 30, date(2019, 4, 27): 5,
                 date(2019, 4, 28): 1, date(2019, 4, 29): 5, date(2019, 4, 30): 5, date(2019, 5, 1): 14}
    we_counts = {date(2020, 4, 15): 3, date(2020, 4, 16): 5}
    rows, spans = [], []
    for window, counts in (("WB", wb_counts), ("WE", we_counts)):
        days = sorted(counts)
        for i in range(0, len(days), 2):
            spans.append((window, "KLAS", "arrival", days[i], days[i + 1], len(days) // 2))
        for d, n in counts.items():
            rows += [(window, "KLAS", "arrival", utc_ts(d.year, d.month, d.day, 12), "B738")] * n
    recs = pd.DataFrame([{"window_id": w, "airport": a, "direction": di, "icao24": f"x{i:06d}", "ts": ts, "callsign": "",
                          "typecode": tc} for i, (w, a, di, ts, tc) in enumerate(rows)])
    recs["cls"] = "airline"
    spans = pd.DataFrame(spans, columns=["window_id", "airport", "direction", "chunk_start", "chunk_end", "n_planned"])
    tf_counts = {**wb_counts, date(2020, 4, 15): 4, date(2020, 4, 16): 4, date(2019, 4, 17): 20, date(2019, 4, 18): 20}
    tf = pd.DataFrame([(d, "LAS", "Domestic", "airline_narrowbody", "B738", n, n, "airline") for d, n in tf_counts.items()],
                      columns=["date", "airport", "flight_type", "type_class", "ac_code", "arrivals", "departures", "cls"])
    return recs, spans, tf


def test_day_table_flags_summary_and_snapshot_on_a_toy_world():
    recs, spans, tf = build_toy_world()
    events = [("WE", "toy event", [date(2020, 4, 15), date(2020, 4, 16)])]
    os_daily, known = cov4.opensky_daily(recs, spans)
    day = cov4.build_day_table(os_daily, known, cov4.tfmsc_daily(tf, set(os_daily["date"])))
    air = day[(day["class"] == "airline") & (day["airport"] == "KLAS") & (day["direction"] == "arrival")].set_index("date")
    assert air.loc[date(2019, 4, 24), "ratio_utc"] == pytest.approx(1.0)
    assert air.loc[date(2020, 4, 15), "opensky_utc"] == 3 and air.loc[date(2020, 4, 15), "tfmsc"] == 4
    assert air.loc[date(2020, 4, 15), "ratio_utc"] == pytest.approx(0.75)
    # 'all' equals the sum of the four basic classes (every other class is zero in this toy)
    allrow = day[(day["class"] == "all") & (day["airport"] == "KLAS") & (day["date"] == date(2019, 4, 26))].iloc[0]
    assert allrow["opensky_utc"] == 30 and allrow["tfmsc"] == 30
    # local days: the last UTC day of a window has no complete local day, the others do
    assert np.isnan(air.loc[date(2019, 5, 1), "opensky_local"]) and air.loc[date(2019, 4, 24), "opensky_local"] == 10
    # low-coverage flag: 2019-04-28 has 1 arrival, the window's median day is 7.5, 25% of that is 1.875;
    # the 2-day event window has too few days to evaluate
    flags = day[(day["class"] == "all") & (day["airport"] == "KLAS")].set_index("date")["coverage_flag"]
    assert flags[date(2019, 4, 28)] == "low_coverage" and flags[date(2019, 4, 24)] == ""
    assert flags[date(2020, 4, 15)] == "not_evaluated"
    # snapshot: a Wednesday event day is compared with BOTH baseline Wednesdays (mean of 10 and 14), the Thursday with the one Thursday
    assert cov4.prior_year_dates(events) == {date(2019, 4, 17), date(2019, 4, 18)}          # same weekday, 364 days earlier
    tf_prior = cov4.tfmsc_daily(tf, cov4.prior_year_dates(events))
    snap = cov4.build_snapshot(day, tf_prior, events=events, baseline_window="WB")

    def pick(period):
        return snap[(snap["airport"] == "LAS") & (snap["class"] == "airline") & (snap["period"] == period)].iloc[0]

    wed, thu, both = pick("2020-04-15"), pick("2020-04-16"), pick("both days")
    assert (wed["opensky_event"], wed["opensky_baseline"], wed["opensky_change_pct"]) == (3, 12.0, -75.0)
    assert wed["baseline_dates"] == "2019-04-24;2019-05-01" and wed["n_baseline_days"] == 2
    assert (thu["opensky_event"], thu["opensky_baseline"], thu["baseline_dates"]) == (5, 20.0, "2019-04-25")
    assert (both["opensky_event"], both["opensky_baseline"], both["opensky_change_pct"]) == (8, 32.0, -75.0)
    assert both["n_baseline_days"] == 3 and both["baseline_dates"] == "2019-04-24;2019-05-01 | 2019-04-25"
    assert (both["tfmsc_event"], both["tfmsc_baseline"], both["tfmsc_change_pct"]) == (8, 32.0, -75.0)
    assert (both["tfmsc_prior_year"], both["tfmsc_change_pct_vs_prior_year"]) == (40, -80.0)
    assert both["ratio_event"] == pytest.approx(1.0) and both["ratio_baseline"] == pytest.approx(1.0)
    assert wed["tfmsc_change_pct"] == pytest.approx(-66.7)
    assert wed["prior_year_dates"] == "2019-04-17"


def test_outputs_stay_inside_the_development_period_and_agree_with_each_other():
    cov_csv = ROOT / "results" / "tables" / "opensky_faa_coverage.csv"
    snap_csv = ROOT / "results" / "tables" / "opensky_covid_snapshot.csv"
    report = ROOT / "results" / "opensky_round2.md"
    windows_json = ROOT / "data" / "raw" / "opensky" / "_round2_windows.json"
    if not (cov_csv.exists() and snap_csv.exists() and report.exists()):
        pytest.skip("run python -m src.step0n4_opensky_coverage first")
    cov = pd.read_csv(cov_csv, dtype={"year": str})
    snap = pd.read_csv(snap_csv)
    text = report.read_text(encoding="utf-8")
    days = pd.to_datetime(cov.loc[cov["level"] == "day", "date"])
    assert days.notna().all() and days.max() <= pd.Timestamp(CUTOFF)
    for col in ("baseline_dates", "prior_year_dates"):
        for cell_text in snap[col].dropna():
            for d in re.findall(r"\d{4}-\d{2}-\d{2}", cell_text):
                assert date.fromisoformat(d) <= CUTOFF
    assert all(date.fromisoformat(d) <= CUTOFF for d in snap["period"].str.extract(r"(\d{4}-\d{2}-\d{2})")[0].dropna())
    # in the report only today's non-data dates (generation / access / ledger time) may be after the cutoff
    late = {d for d in re.findall(r"\d{4}-\d{2}-\d{2}", text) if date.fromisoformat(d) > CUTOFF}
    assert late <= {"2026-10-03"}, late
    if windows_json.exists():
        w = json.loads(windows_json.read_text())
        assert all(date.fromisoformat(x["end"]) <= CUTOFF for x in w["windows"])
    # one number cross-checked between the CSV and the prose
    s = cov[(cov["level"] == "airport_year") & (cov["year"] == "2019") & (cov["airport"] == "LAS") & (cov["class"] == "airline") &
            (cov["direction"] == "arrival") & (cov["low_cov_days_excluded"] == False)].iloc[0]       # noqa: E712
    assert f"{s['ratio_local']:.3f}" in text
    # the credit figure in the prose matches the ledger
    mine = [r for r in read_ledger(ROOT / "data" / "raw" / "opensky" / "credit_log.csv")
            if r["note"].startswith("step0n3_round2 plan=today")]
    assert f"{sum(int(r['cost']) for r in mine):,} credits" in text


def test_the_cached_d42_chunks_are_logged_in_the_ledger_and_inside_their_windows():
    """Every cache file of a D42 window has a 200 row in the shared ledger and timestamps inside its own [begin, end]."""
    raw = ROOT / "data" / "raw" / "opensky"
    if not (raw / "credit_log.csv").exists():
        pytest.skip("no ledger")
    logged = {(r["endpoint"], r["airport"], r["begin"], r["end"]) for r in read_ledger(raw / "credit_log.csv") if r["status"] == "200"}
    n = 0
    for c in r2.build_plan("p6_p10").calls:
        p = r2.cache_path(c.endpoint, c.airport, c.start, c.end)
        if not p.exists():
            continue
        n += 1
        assert (c.endpoint, c.airport, c.start.isoformat(), c.end.isoformat()) in logged, p.name
        lo, hi = r2.epoch_bounds(c.start, c.end)
        key = "lastSeen" if c.endpoint == "arrival" else "firstSeen"
        apkey = "estArrivalAirport" if c.endpoint == "arrival" else "estDepartureAirport"
        data = json.loads(p.read_text())
        assert all(lo <= f[key] <= hi and f[apkey] == c.airport for f in data), p.name
    if n == 0:
        pytest.skip("no D42 chunk fetched yet")


def test_real_ledger_rows_of_this_job_respect_its_own_caps_and_the_plan():
    """The rows this job really wrote: right calls, no duplicates, flat cost, inside each plan's cap and floor."""
    ledger = ROOT / "data" / "raw" / "opensky" / "credit_log.csv"
    if not ledger.exists():
        pytest.skip("no ledger")
    rows = read_ledger(ledger)
    for name in ("today", "p6_p10"):
        plan = r2.build_plan(name)
        mine = [r for r in rows if r["note"].startswith(plan.note_tag)]
        if not mine:
            continue
        keys = [(r["endpoint"], r["airport"], r["begin"], r["end"]) for r in mine if r["status"] == "200"]
        assert len(keys) == len(set(keys)), "a chunk was fetched twice"
        planned = {(c.endpoint, c.airport, c.start.isoformat(), c.end.isoformat()) for c in plan.calls}
        assert set(keys) <= planned, "a call outside the pre-registered plan"
        costs = [int(float(r["cost"])) for r in mine if r["cost"] not in ("", "None")]
        assert sum(costs) <= plan.job_cap
        assert all(c == r2.EST_COST_PER_CALL for c in costs), "every call should cost the flat 30 credits"
        assert min(int(r["remaining_after"]) for r in mine if r["remaining_after"]) >= plan.account_floor
        assert not any(r["status"] in ("429", "403") for r in mine)
        assert all(date.fromisoformat(r["end"]) <= CUTOFF for r in mine)
    today_rows = [r for r in rows if r["note"].startswith(r2.build_plan("today").note_tag)]
    if today_rows:                                           # the real run: 9 calls, 270 credits, account 280 -> 10
        assert len(today_rows) == 9 and sum(int(r["cost"]) for r in today_rows) == 270
        assert int(today_rows[-1]["remaining_after"]) == 10


def test_pipeline_survives_the_full_p6_p10_windows(tmp_path):
    """Smoke test for the day the rest of D42 is fetched: synthetic chunks for every P6-P10 call plus the real P4
    chunks must flow through tables and report without an error, and the new years must show up."""
    import random
    import shutil
    rng = random.Random(7)
    cache = tmp_path / "cache"
    cache.mkdir()
    p4 = ("P4_apr2019_baseline", date(2019, 4, 24), date(2019, 5, 1))
    for ep in r2.ENDPOINTS:
        for ap in r2.AIRPORTS:
            for cs, ce in r2.chunk_date_range(p4[1], p4[2]):
                src_file = r2.cache_path(ep, ap, cs, ce)
                if not src_file.exists():
                    pytest.skip("P4 cache not available")
                shutil.copy(src_file, cache / src_file.name)
    size = {"KLAS": 300, "KHND": 40, "KVGT": 60}
    for c in r2.build_plan("p6_p10").calls:
        lo, hi = r2.epoch_bounds(c.start, c.end)
        key = "lastSeen" if c.endpoint == "arrival" else "firstSeen"
        flights = [{"icao24": f"{rng.randrange(16 ** 6):06x}", key: rng.randrange(lo, hi), "callsign": "N1 "} for _ in range(size[c.airport])]
        r2.cache_path(c.endpoint, c.airport, c.start, c.end, cache).write_text(json.dumps(flights))
    codes = ["B738", "GLF5", "PC12", "C172", None]
    lookup = lambda icaos, allow_network: pd.DataFrame(                    # noqa: E731
        {"typecode": [codes[int(i, 16) % 5] for i in sorted(icaos)]}, index=pd.Index(sorted(icaos), name="icao24"))
    wins = [p4] + [(w.window_id, w.start, w.end) for w in r2.WINDOWS]
    records, spans = cov4.read_cached(wins, cache)
    records = cov4.add_classes(records, lookup_fn=lookup)
    os_daily, known = cov4.opensky_daily(records, spans)
    dates = set(os_daily["date"])
    assert max(dates) <= CUTOFF and {d.year for d in dates} >= {2018, 2019, 2020, 2021, 2022}
    tf = cov4.load_tfmsc()
    day = cov4.build_day_table(os_daily, known, cov4.tfmsc_daily(tf, dates))
    cov = cov4.coverage_table(day)
    snap = cov4.build_snapshot(day, tf_prior=cov4.tfmsc_daily(tf, cov4.prior_year_dates()))
    assert {"2018", "2020", "2021", "2022"} <= set(cov["year"])
    assert len(snap[snap["period"] == "both days"]) > 0
    # full 8-day windows give seven complete local days each
    p7 = cov[(cov["level"] == "day") & (cov["window_id"] == "P7_apr2020_closed") & (cov["airport"] == "LAS") &
             (cov["direction"] == "arrival") & (cov["class"] == "all")]
    assert len(p7) == 8 and p7["opensky_local"].notna().sum() == 7
    text = cov4.build_report(day, cov, snap, records, cov4.plan_facts(cache_dir=cache))
    assert "## Bottom line" in text and "P9_nov2021_intl_reopen" in text and "2018" in text


def test_a_new_ledger_gets_the_same_ten_column_header(tmp_path):
    path = tmp_path / "fresh" / "credit_log.csv"
    led = r2.Ledger(path, "step0n3_round2 plan=today")
    led.reload()                                              # missing file: nothing known yet
    assert led.last_remaining is None and led.job_spent == 0
    cost = led.append(endpoint="arrival", airport="KLAS", begin="2020-04-15", end="2020-04-16", status=200, n_rows=3,
                      remaining_after=3970, note="step0n3_round2 plan=today", now=NOW)
    assert cost == 30                                         # first row ever: inferred from the 4,000 daily allowance
    rows = read_ledger(path)
    assert path.read_text().splitlines()[0] == ",".join(step0n2.LEDGER_FIELDS)
    assert len(rows) == 1 and rows[0]["remaining_after"] == "3970" and rows[0]["utc_time"] == NOW.isoformat()


def test_the_token_is_reused_until_it_is_about_to_expire(tmp_path):
    creds = tmp_path / "credentials.json"
    creds.write_text(json.dumps({"clientId": "id-for-tests", "clientSecret": FAKE_SECRET}))
    posts = []

    def fake_post(url, data=None, timeout=None):
        posts.append(url)
        return FakeResp(200, {"access_token": f"{FAKE_TOKEN}-{len(posts)}", "expires_in": 1800})

    tm = r2.TokenManager(creds, http_post=fake_post)
    first = tm.get_token()
    assert tm.get_token() == first and len(posts) == 1        # cached
    assert tm.get_token(force_refresh=True) != first and len(posts) == 2
