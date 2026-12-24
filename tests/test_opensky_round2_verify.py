"""
Independent verifier tests for OpenSky round 2 (D42), round 1.

These tests re-check the REAL outputs of the round-2 job with plain-Python loops that do
not reuse the builder's counting code:
  * the shared ledger rows of plan "today" (<= 280 credits, costs = remaining_after deltas,
    no p6_p10 rows), and the 9 cache files (names, row counts, nothing extra),
  * the aircraft-type mapping is the visits builder's own function,
  * three airport-days of the coverage table recomputed by hand from the raw JSON,
    the OpenSky aircraft database CSV and the TFMSC parquet,
  * the LAS COVID snapshot rows recomputed by hand,
  * D20 (no date after 2024-12-31), no secret in any output, protected files untouched.

NO network call is made (requests.get/post are patched to fail).  Run:
    python -m pytest tests/test_opensky_round2_verify.py -q
"""
from __future__ import annotations

import csv
import json
import os
import re
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pyarrow.parquet as pq
import pytest
import requests

import src  # noqa: F401  (memory guard first)
from src import step0n_opensky_visits as visits
from src import step0n2_opensky_extra_fetch as step0n2
from src import step0n3_opensky_round2 as r2
from src import step0n4_opensky_coverage as cov

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "opensky"
LEDGER = RAW / "credit_log.csv"
COVERAGE_CSV = ROOT / "results" / "tables" / "opensky_faa_coverage.csv"
SNAPSHOT_CSV = ROOT / "results" / "tables" / "opensky_covid_snapshot.csv"
REPORT_MD = ROOT / "results" / "opensky_round2.md"
CUTOFF = date(2024, 12, 31)
LV = ZoneInfo("America/Los_Angeles")
FAA = {"KLAS": "LAS", "KHND": "HND", "KVGT": "VGT"}

TODAY_FILES = [
    ("arrival", "KLAS", "2020-04-15", "2020-04-16"), ("arrival", "KHND", "2020-04-15", "2020-04-16"),
    ("arrival", "KVGT", "2020-04-15", "2020-04-16"), ("arrival", "KLAS", "2020-06-04", "2020-06-05"),
    ("arrival", "KHND", "2020-06-04", "2020-06-05"), ("arrival", "KVGT", "2020-06-04", "2020-06-05"),
    ("departure", "KLAS", "2020-04-15", "2020-04-16"), ("departure", "KHND", "2020-04-15", "2020-04-16"),
    ("departure", "KVGT", "2020-04-15", "2020-04-16"),
]


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("a verifier test tried to make a real HTTP request")
    monkeypatch.setattr(requests, "get", boom)
    monkeypatch.setattr(requests, "post", boom)


def ledger_rows():
    with open(LEDGER, newline="") as f:
        return list(csv.DictReader(f))


# --------------------------------------------------------------------------------- #
# 1. Ledger and cache
# --------------------------------------------------------------------------------- #
def test_ledger_today_rows_are_nine_calls_within_cap_and_costs_match_deltas():
    rows = ledger_rows()
    assert list(rows[0].keys()) == step0n2.LEDGER_FIELDS          # same 10 columns
    idx = [i for i, r in enumerate(rows) if r["note"].startswith("step0n3_round2")]
    assert len(idx) == 9
    assert all(rows[i]["note"].startswith("step0n3_round2 plan=today") for i in idx)
    assert not any("p6_p10" in r["note"] for r in rows), "p6_p10 must not have run for real"
    total = 0
    for i in idx:
        r, prev = rows[i], rows[i - 1]
        assert r["status"] == "200"
        cost = int(r["cost"])
        assert cost == int(prev["remaining_after"]) - int(r["remaining_after"]) == 30
        total += cost
    assert total == 270 <= 280
    assert int(rows[idx[0] - 1]["remaining_after"]) == 280
    assert int(rows[idx[-1]]["remaining_after"]) == 10
    # the ledger rows are exactly the 9 planned calls, in order, and n_rows = rows cached
    got = [(rows[i]["endpoint"], rows[i]["airport"], rows[i]["begin"], rows[i]["end"]) for i in idx]
    assert got == TODAY_FILES
    for i, (e, a, b, en) in zip(idx, TODAY_FILES):
        data = json.loads((RAW / f"{e}_{a}_{b}_{en}.json").read_text())
        assert int(rows[i]["n_rows"]) == len(data)


def test_cache_files_match_plan_and_step0n2_naming_and_nothing_extra():
    plan = r2.build_plan("today")
    for c in plan.calls:
        assert r2.cache_path(c.endpoint, c.airport, c.start, c.end).name == \
            step0n2.cache_path(c.endpoint, c.airport, c.start, c.end).name
    names = {f"{e}_{a}_{b}_{en}.json" for e, a, b, en in TODAY_FILES}
    RAW.stat()        # FileNotFoundError: skipped without the private files (tests/conftest.py)
    assert {r2.cache_path(c.endpoint, c.airport, c.start, c.end).name for c in plan.calls} == names
    # no other cache file inside any D42 window, and no half-written temp files
    d42_years = ("2018-", "2020-", "2021-", "2022-")
    d42_files = {p.name for p in RAW.glob("*.json") if re.match(r"(arrival|departure)_K", p.name)
                 and p.name.split("_")[2].startswith(d42_years)}
    assert d42_files == names
    assert not list(RAW.glob("*.tmp"))
    # every record of a cached chunk lies inside the chunk's UTC bounds (key timestamp)
    for e, a, b, en in TODAY_FILES:
        lo, hi = r2.epoch_bounds(date.fromisoformat(b), date.fromisoformat(en))
        key = "lastSeen" if e == "arrival" else "firstSeen"
        data = json.loads((RAW / f"{e}_{a}_{b}_{en}.json").read_text())
        assert sum(1 for f in data if f.get(key) is not None and lo <= f[key] < hi) == len(data)


def test_p6_p10_dry_run_numbers():
    p = r2.build_plan("p6_p10")
    RAW.stat()        # FileNotFoundError: skipped without the private files (tests/conftest.py)
    missing = r2.coverage_of(p.calls)["missing_chunks"]
    assert len(p.calls) == 120 and len(missing) == 111
    assert p.job_cap == 3600 and p.account_floor == 300
    assert len(missing) * 30 == 3330 <= p.job_cap
    # with today's 10 credits left, the floor blocks the very first call
    assert r2.simulate_budget(111, 10, 0, p.job_cap, p.account_floor)["calls_allowed"] == 0


# --------------------------------------------------------------------------------- #
# 2. Secrets, D20, protected files
# --------------------------------------------------------------------------------- #
def test_no_secret_or_token_in_any_owned_output():
    creds = ROOT / "credentials.json"
    if not creds.exists():
        pytest.skip("no credentials.json")
    secret = json.loads(creds.read_text())["clientSecret"]
    owned = [ROOT / "src" / "step0n3_opensky_round2.py", ROOT / "src" / "step0n4_opensky_coverage.py",
             ROOT / "tests" / "test_opensky_round2.py", RAW / "_round2_windows.json", LEDGER,
             COVERAGE_CSV, SNAPSHOT_CSV, REPORT_MD, ROOT / "docs" / "data" / "opensky_adsb_samples.md"]
    owned += [RAW / f"{e}_{a}_{b}_{en}.json" for e, a, b, en in TODAY_FILES]
    for p in owned:
        t = p.read_text(encoding="utf-8", errors="ignore")
        assert secret not in t, f"client secret found in {p.name}"
        assert "access_token" not in t or p.suffix == ".py", f"token field in {p.name}"
        assert not re.search(r"eyJ[A-Za-z0-9_-]{20,}\.", t), f"JWT-like token in {p.name}"


def test_no_date_after_2024_in_outputs_or_plans():
    for path in (COVERAGE_CSV, SNAPSHOT_CSV):
        text = path.read_text()
        for y in re.findall(r"\b(20\d\d)-\d\d-\d\d\b", text):
            assert int(y) <= 2024, f"{path.name} has a date in {y}"
    for name in ("today", "p6_p10"):
        assert all(c.end <= CUTOFF for c in r2.build_plan(name).calls)
    w = json.loads((RAW / "_round2_windows.json").read_text())
    assert all(x["end"] <= "2024-12-31" for x in w["windows"])


def test_protected_files_not_modified_by_this_job():
    rows = [r for r in ledger_rows() if r["note"].startswith("step0n3_round2")]
    job_start = datetime.fromisoformat(rows[0]["utc_time"]).timestamp() - 3600   # an hour of slack
    # visits.csv / coverage.csv are rebuilt on purpose by the separate fix_data job once P5's last chunk
    # was cached (python -m src.step0n_opensky_visits --rebuild-visits-only). The round-2 job itself
    # must not have touched them, so the check is that they hold no round-2 window.
    protected = list((ROOT / "data" / "casino_plane").glob("*"))
    for p in protected:
        assert os.path.getmtime(p) < job_start, f"{p} modified during the round-2 job"
    import pandas as pd
    in_visits = set(pd.read_csv(ROOT / "data" / "opensky" / "visits.csv", usecols=["window_id"])["window_id"])
    assert not in_visits & {w.window_id for w in r2.WINDOWS}, "round-2 windows leaked into visits.csv"
    # the round-2 windows were NOT added to the visits builder's window list
    ids = {w[0] for w in visits.ALL_WINDOWS}
    assert not ids & {w.window_id for w in r2.WINDOWS}


# --------------------------------------------------------------------------------- #
# 3. Aircraft-type mapping
# --------------------------------------------------------------------------------- #
def test_mapping_is_the_visits_builders_own_function_and_sets():
    assert cov.classify_aircraft is visits.classify_aircraft
    assert cov.AIRLINE_TYPECODES is visits.AIRLINE_TYPECODES
    assert cov.BIZJET_TYPECODES is visits.BIZJET_TYPECODES
    assert cov.TURBOPROP_TYPECODES is visits.TURBOPROP_TYPECODES
    assert cov.load_aircraft_lookup is visits.load_aircraft_lookup


# --------------------------------------------------------------------------------- #
# 4. Hand recomputation of three airport-days and the LAS snapshot
# --------------------------------------------------------------------------------- #
CHECK_DAYS = [  # (window first..last chunk files to read, airport, day)
    ("P4_apr2019_baseline", "KLAS", date(2019, 4, 25)),
    ("P7_apr2020_closed", "KHND", date(2020, 4, 15)),
    ("P5_jul2024_baseline", "KVGT", date(2024, 7, 12)),
]


def hand_class(code):
    """Re-typed from the builder's classify_aircraft (src/step0n_opensky_visits.py ~line 229)."""
    if code is None or not str(code).strip():
        return "other_unknown"
    t = str(code).strip().upper()
    if t in visits.AIRLINE_TYPECODES:
        return "airline"
    if t in visits.BIZJET_TYPECODES:
        return "bizjet"
    if t in visits.TURBOPROP_TYPECODES:
        return "turboprop"
    return "other_unknown"


def arrivals_from_cache(airport, chunk_starts):
    """[(icao24, lastSeen)] from the given 2-day arrival chunks, each kept inside its own bounds."""
    out = []
    for s in chunk_starts:
        e = s + timedelta(days=1)
        p = RAW / f"arrival_{airport}_{s.isoformat()}_{e.isoformat()}.json"
        if not p.exists():
            continue
        lo, hi = r2.epoch_bounds(s, e)
        for f in json.loads(p.read_text()):
            if f.get("icao24") and f.get("lastSeen") is not None and lo <= f["lastSeen"] < hi:
                out.append((f["icao24"].lower(), f["lastSeen"]))
    return out


# All arrival chunks needed below (check days, snapshot events and P4 baseline).
NEEDED = {
    "KLAS": [date(2019, 4, 24), date(2019, 4, 26), date(2019, 4, 28), date(2019, 4, 30),
             date(2020, 4, 15), date(2020, 6, 4)],
    "KHND": [date(2020, 4, 15)],
    "KVGT": [date(2024, 7, 12)],
}


@pytest.fixture(scope="module")
def world():
    recs = {a: arrivals_from_cache(a, starts) for a, starts in NEEDED.items()}
    want = {i for lst in recs.values() for i, _ in lst}
    types = {}
    with open(RAW / "aircraftDatabase.csv", newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            k = (row.get("icao24") or "").lower().strip()
            if k in want and k not in types:          # first row wins, as in the builder
                types[k] = row.get("typecode") or None
    tf = pq.read_table(ROOT / "data" / "tfmsc_daily_by_class.parquet",
                       filters=[("date", "<=", datetime(2024, 12, 31))]).to_pylist()
    tf_counts = Counter()
    for r in tf:
        d = r["date"].date()
        assert d <= CUTOFF
        cls = hand_class(r["ac_code"])
        for cl in (cls, "all") + (("bizjet_turboprop",) if cls in ("bizjet", "turboprop") else ()):
            tf_counts[(r["airport"], d, cl)] += r["arrivals"]
    return recs, types, tf_counts


def os_count(world, airport, day, basis):
    recs, types, _ = world
    c = Counter()
    for icao, ts in recs[airport]:
        t = datetime.fromtimestamp(ts, timezone.utc)
        d = t.date() if basis == "utc" else t.astimezone(LV).date()
        if d != day:
            continue
        cls = hand_class(types.get(icao))
        c[cls] += 1
        c["all"] += 1
        if cls in ("bizjet", "turboprop"):
            c["bizjet_turboprop"] += 1
    return c


def coverage_rows():
    with open(COVERAGE_CSV, newline="") as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize("window,airport,day", CHECK_DAYS)
def test_three_airport_days_recomputed_by_hand(world, window, airport, day):
    rows = {r["class"]: r for r in coverage_rows() if r["level"] == "day" and r["window_id"] == window
            and r["airport"] == FAA[airport] and r["direction"] == "arrival" and r["date"] == day.isoformat()}
    utc, loc = os_count(world, airport, day, "utc"), os_count(world, airport, day, "local")
    tf = world[2]
    for cls in ("all", "airline", "bizjet", "turboprop", "bizjet_turboprop", "other_unknown"):
        r = rows[cls]
        assert int(r["opensky_utc"]) == utc[cls], (cls, r["opensky_utc"], utc[cls])
        assert int(r["opensky_local"]) == loc[cls], (cls, r["opensky_local"], loc[cls])
        t = tf[(FAA[airport], day, cls)]
        assert int(r["tfmsc"]) == t
        if t > 0:
            assert abs(float(r["ratio_local"]) - round(loc[cls] / t, 4)) < 1e-4
            assert abs(float(r["ratio_utc"]) - round(utc[cls] / t, 4)) < 1e-4
        else:
            assert r["ratio_local"] == "" and r["ratio_utc"] == ""


def test_las_2019_airline_summary_is_sum_over_sum_of_day_rows():
    rows = coverage_rows()
    days = [r for r in rows if r["level"] == "day" and r["year"] == "2019" and r["airport"] == "LAS"
            and r["direction"] == "arrival" and r["class"] == "airline" and r["opensky_local"] != ""]
    num = sum(int(r["opensky_local"]) for r in days)
    den = sum(int(r["tfmsc_local_basis"]) for r in days)
    s = [r for r in rows if r["level"] == "airport_year" and r["year"] == "2019" and r["airport"] == "LAS"
         and r["direction"] == "arrival" and r["class"] == "airline" and r["low_cov_days_excluded"] == "False"][0]
    assert (num, den, len(days)) == (int(s["opensky_local"]), int(s["tfmsc_local_basis"]), int(s["n_days_local"]))
    assert abs(float(s["ratio_local"]) - num / den) < 1e-4
    assert (num, den) == (14031, 14142)       # the figures quoted in the builder's report


SNAP_CASES = [  # (event window, event days, baseline days per event day, prior-year days)
    ("P7_apr2020_closed", [date(2020, 4, 15), date(2020, 4, 16)],
     [[date(2019, 4, 24), date(2019, 5, 1)], [date(2019, 4, 25)]], [date(2019, 4, 17), date(2019, 4, 18)]),
    ("P8_jun2020_reopening", [date(2020, 6, 4), date(2020, 6, 5)],
     [[date(2019, 4, 25)], [date(2019, 4, 26)]], [date(2019, 6, 6), date(2019, 6, 7)]),
]


@pytest.mark.parametrize("window,ev_days,base_days,prior_days", SNAP_CASES)
@pytest.mark.parametrize("cls", ["all", "airline", "bizjet", "bizjet_turboprop"])
def test_las_covid_snapshot_both_days_recomputed_by_hand(world, window, ev_days, base_days, prior_days, cls):
    # baseline weekday matches the event weekday
    for d, bs in zip(ev_days, base_days):
        assert all(b.weekday() == d.weekday() for b in bs)
    tf = world[2]
    os_ev = sum(os_count(world, "KLAS", d, "utc")[cls] for d in ev_days)
    os_bs = sum(sum(os_count(world, "KLAS", b, "utc")[cls] for b in bs) / len(bs) for bs in base_days)
    tf_ev = sum(tf[("LAS", d, cls)] for d in ev_days)
    tf_bs = sum(sum(tf[("LAS", b, cls)] for b in bs) / len(bs) for bs in base_days)
    tf_pr = sum(tf[("LAS", d, cls)] for d in prior_days)
    with open(SNAPSHOT_CSV, newline="") as f:
        r = [x for x in csv.DictReader(f) if x["event_window"] == window and x["airport"] == "LAS"
             and x["direction"] == "arrival" and x["class"] == cls and x["period"] == "both days"][0]
    assert int(r["opensky_event"]) == os_ev
    assert abs(float(r["opensky_baseline"]) - os_bs) < 0.01
    assert int(r["tfmsc_event"]) == tf_ev
    assert abs(float(r["tfmsc_baseline"]) - tf_bs) < 0.01
    assert int(r["tfmsc_prior_year"]) == tf_pr
    assert abs(float(r["opensky_change_pct"]) - round((os_ev / os_bs - 1) * 100, 1)) < 0.051
    assert abs(float(r["tfmsc_change_pct"]) - round((tf_ev / tf_bs - 1) * 100, 1)) < 0.051
    assert abs(float(r["tfmsc_change_pct_vs_prior_year"]) - round((tf_ev / tf_pr - 1) * 100, 1)) < 0.051


def test_headline_snapshot_numbers_in_the_report_match_the_table():
    md = REPORT_MD.read_text(encoding="utf-8")
    # closure: LAS all flights fell 79% (OpenSky) and 78% (TFMSC); reopening jets+turboprops -19% / -33%
    assert "LAS arrivals fell 79% in OpenSky and 78% in TFMSC" in md
    assert "jets + turboprops -19% / -33%" in md
    assert "270 credits" in md
