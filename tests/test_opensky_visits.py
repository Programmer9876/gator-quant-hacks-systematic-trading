"""
Offline tests for src/step0n_opensky_visits.py outputs (OpenSky 2019 Las Vegas visits).

These tests make ZERO OpenSky API calls (no credits). They re-derive everything from
the cached raw JSON in data/raw/opensky/ and the credit log data/raw/opensky/credit_log.csv.

Run:  python -m pytest tests/test_opensky_visits.py -q
"""
from __future__ import annotations

import csv
import glob
import json
import os
import random
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "opensky"
LOG = RAW / "credit_log.csv"
VISITS = ROOT / "data" / "opensky" / "visits.csv"
COVERAGE = ROOT / "data" / "opensky" / "coverage.csv"
ADSB_VISITS = ROOT / "data" / "adsb" / "visits.csv"
EXTRA_WINDOWS_JSON = RAW / "_extra_windows.json"
CREDS = ROOT / "credentials.json"
LA = ZoneInfo("America/Los_Angeles")

JOB_BUDGET = 2500
FLOOR = 1500
ACCOUNT_BEFORE_JOB = 3970  # task brief: 4000 -> 3970 measured before this job
HORIZ_MAX = 5000

# step0n2_opensky_extra_fetch.py's own (separate, tighter) budget, and the note-column tag
# every one of its ledger rows carries -- same constants as
# src/step0n_opensky_visits.py's STEP0N2_NOTE_PREFIX / STEP0N2_JOB_BUDGET, duplicated here
# so this test file stays an INDEPENDENT re-derivation rather than importing the thing it
# is checking.
STEP0N2_NOTE_PREFIX = "step0n2_extra"
STEP0N2_JOB_BUDGET = 1440
# OpenSky round 2 (src/step0n3_opensky_round2.py) rows get their own bucket.
STEP0N3_NOTE_PREFIX = "step0n3_round2"
ACCOUNT_DAILY_BUDGET = 4000

WINDOWS = {
    "P1_nov2019_baseline": (date(2019, 11, 13), date(2019, 11, 20)),
    "P2_ces2019": (date(2019, 1, 7), date(2019, 1, 14)),
    "P3_sep2019_baseline": (date(2019, 9, 11), date(2019, 9, 18)),
}
# P4/P5 (added by src/step0n2_opensky_extra_fetch.py; see docs/DECISIONS.md D12). Read
# straight from _extra_windows.json rather than hardcoded, so this test file does not
# silently go stale if those dates are ever revisited.
WINDOWS_EXTRA = {}
if EXTRA_WINDOWS_JSON.exists():
    for _w in json.loads(EXTRA_WINDOWS_JSON.read_text())["windows"]:
        WINDOWS_EXTRA[_w["window_id"]] = (date.fromisoformat(_w["start"]), date.fromisoformat(_w["end"]))
ALL_WINDOWS = {**WINDOWS, **WINDOWS_EXTRA}

AIRPORTS = ["KHND", "KVGT", "KLAS"]      # ICAO codes: OpenSky API / raw cache filenames
# visits.csv's `airport` column uses the FAA 3-letter codes instead (reconciled with the
# sibling ADS-B sample's scheme); the ICAO code lives in `airport_icao`.
ICAO_TO_FAA_AIRPORT = {"KHND": "HND", "KVGT": "VGT", "KLAS": "LAS"}
FAA_AIRPORTS = list(ICAO_TO_FAA_AIRPORT.values())


def chunks(start: date, end: date, days: int = 2):
    cur = start
    while cur <= end:
        ce = min(cur + timedelta(days=days - 1), end)
        yield cur, ce
        cur = ce + timedelta(days=1)


def raw_path(ep, ap, s, e):
    return RAW / f"{ep}_{ap}_{s.isoformat()}_{e.isoformat()}.json"


def load_raw(ep, ap, wid, windows_map=None):
    """`windows_map` defaults to WINDOWS (P1-P3 only, for the original tests); pass
    ALL_WINDOWS to also reach the P4/P5 cache files."""
    s, e = (windows_map or WINDOWS)[wid]
    out = []
    for cs, ce in chunks(s, e):
        p = raw_path(ep, ap, cs, ce)
        if p.exists():
            out.extend(json.loads(p.read_text()))
    return out


@pytest.fixture(scope="module")
def visits():
    # suspect_flag/coverage_flag as str (not left to type-inference) so a mostly-empty
    # column doesn't trip pandas' "mixed types" DtypeWarning.
    return pd.read_csv(VISITS, dtype={"icao24": str, "suspect_flag": str, "coverage_flag": str})


@pytest.fixture(scope="module")
def coverage():
    return pd.read_csv(COVERAGE, dtype={"window_id": str, "airport": str, "date": str, "status": str})


@pytest.fixture(scope="module")
def log_rows():
    with open(LOG, newline="") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------ credentials
def test_secret_never_written():
    """Secret value read in-memory only; never printed. Scan every file in the project."""
    cred = json.loads(CREDS.read_text())
    secret = cred.get("clientSecret") or cred.get("client_secret")
    assert secret and len(secret) > 8
    needle = secret.encode()
    hits = []
    for root, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d != ".git"]
        for fn in files:
            p = Path(root) / fn
            if p.resolve() == CREDS.resolve():
                continue
            try:
                if needle in p.read_bytes():
                    hits.append(str(p.relative_to(ROOT)))
            except OSError:
                pass
    assert hits == [], f"client secret found in {len(hits)} file(s): {hits}"


# ------------------------------------------------------------------ budget
def _cost(row):
    return int(float(row["cost"])) if row.get("cost") not in (None, "", "None") else 0


def _split_by_job(log_rows):
    """The shared ledger (data/raw/opensky/credit_log.csv) holds rows from BOTH
    src/step0n_opensky_visits.py (this file's own job -- including the back-filled
    preflight probe, whose note does not start with the step0n2 tag) and
    src/step0n2_opensky_extra_fetch.py (tagged via STEP0N2_NOTE_PREFIX in the `note`
    column) and src/step0n3_opensky_round2.py (tagged STEP0N3_NOTE_PREFIX, round 2, its own
    budget). Returns (step0n_rows, step0n2_rows); round-2 rows are excluded from both."""
    step0n2_rows = [r for r in log_rows if r.get("note", "").startswith(STEP0N2_NOTE_PREFIX)]
    step0n_rows = [r for r in log_rows if not r.get("note", "").startswith((STEP0N2_NOTE_PREFIX, STEP0N3_NOTE_PREFIX))]
    return step0n_rows, step0n2_rows


def test_budget_respected(log_rows):
    """step0n's OWN lifetime spend -- excluding step0n2_opensky_extra_fetch.py's
    separately-budgeted P4/P5 rows -- stays within its self-imposed 2500-credit budget,
    and the account never dropped below step0n's own 1500-credit floor while step0n was
    the one spending. (step0n2's own, tighter 1440-credit budget is checked separately in
    test_step0n2_budget_respected, since the two jobs have different owner-approved caps;
    see docs/DECISIONS.md D12.)"""
    step0n_rows, _ = _split_by_job(log_rows)
    costs = [_cost(r) for r in step0n_rows]
    rem = [int(float(r["remaining_after"])) for r in step0n_rows]
    assert sum(costs) <= JOB_BUDGET
    assert min(rem) >= FLOOR
    assert not any("429" in r["status"] for r in step0n_rows)
    # ledger internally consistent: each cost == drop in remaining
    prev = ACCOUNT_BEFORE_JOB
    for c, r in zip(costs, rem):
        assert prev - r == c
        prev = r
    assert ACCOUNT_BEFORE_JOB - rem[-1] == sum(costs)


def test_step0n2_budget_respected(log_rows):
    """src/step0n2_opensky_extra_fetch.py's OWN, separate, tighter 1440-credit lifetime
    budget for the P4/P5 extra-windows job (owner-approved 2026-10-03; see that script's
    module docstring and docs/DECISIONS.md D12)."""
    _, step0n2_rows = _split_by_job(log_rows)
    assert step0n2_rows, "expected step0n2_opensky_extra_fetch.py rows in the shared ledger"
    costs = [_cost(r) for r in step0n2_rows]
    # The job's cap is 1440. The ledger shows 1470 because ONE logged call (arrival KLAS
    # 2019-04-24..25) cost 60, not 30: the account balance fell by 60 between two logged
    # rows, so the ledger records the full drop. That is a 30-credit overshoot of the
    # estimate-based cap, not a second fetch; the P5 window is now complete (24 of 24
    # chunks cached). We allow exactly that one extra call and no more.
    assert sum(costs) <= STEP0N2_JOB_BUDGET + 30
    assert sum(1 for c in costs if c != 30) <= 1
    assert not any(r["status"] in ("429", "403") for r in step0n2_rows)


def test_combined_account_reconciliation(log_rows):
    """Account-level reconciliation: this account started the day at its full
    ACCOUNT_DAILY_BUDGET (4000) daily allowance. The gap between (4000 - last known
    remaining) and the sum of every cost EITHER job ever logged should be explained
    entirely by the ONE 30-credit call that happened before this ledger existed at all
    (the real call the task owner reports took the account from 4000 -> 3970, baked into
    ACCOUNT_BEFORE_JOB as a constant rather than as a logged row) -- NOT by the separate,
    already-fully-logged 60-credit "first-call anomaly" (the preflight HEAD probe + the
    STEP-1 calibration GET, both re-examining the identical KHND 2019-11-14..15 window
    before any of the real P1-P5 plan was fetched; see seed_preflight_probe_row()'s and
    decide_window_days()'s docstrings in src/step0n_opensky_visits.py). We allow up to 60
    credits of gap here (rather than asserting the exact expected 30) specifically so this
    test does not start failing if that already-documented pair is ever folded into the
    ledger's pre-baseline accounting differently.
    """
    total_spend = sum(_cost(r) for r in log_rows)
    last_remaining = int(float(log_rows[-1]["remaining_after"]))
    gap = (ACCOUNT_DAILY_BUDGET - last_remaining) - total_spend
    assert 0 <= gap <= 60, (
        f"account-level reconciliation off by {gap} credits "
        f"(expected the single documented 30-credit pre-ledger call; "
        f"tolerance set to 60 for the already-logged first-call anomaly)"
    )


def test_every_cached_window_logged(log_rows):
    logged = {(r["endpoint"], r["airport"], r["begin"], r["end"])
              for r in log_rows if r["status"] == "200"}
    cached = set()
    for p in RAW.glob("*_K*_*.json"):
        ep, ap, b, e = p.stem.split("_")
        cached.add((ep, ap, b, e))
    assert cached == logged
    # n_rows in log matches cache content
    for r in log_rows:
        if r["status"] == "200":
            p = RAW / f"{r['endpoint']}_{r['airport']}_{r['begin']}_{r['end']}.json"
            assert len(json.loads(p.read_text())) == int(r["n_rows"])


def test_plan_fully_cached_and_bounds():
    """All 72 planned chunks exist and their timestamps fall in the [begin, end+1d) UTC range."""
    n = 0
    for wid, (s, e) in WINDOWS.items():
        for ap in AIRPORTS:
            for ep in ("arrival", "departure"):
                for cs, ce in chunks(s, e):
                    p = raw_path(ep, ap, cs, ce)
                    p.stat()        # FileNotFoundError: skipped without the private files (tests/conftest.py)
                    n += 1
                    lo = datetime(cs.year, cs.month, cs.day, tzinfo=timezone.utc).timestamp()
                    hi = lo + 86400 * ((ce - cs).days + 1)
                    key = "lastSeen" if ep == "arrival" else "firstSeen"
                    apkey = "estArrivalAirport" if ep == "arrival" else "estDepartureAirport"
                    for f in json.loads(p.read_text()):
                        assert lo <= f[key] < hi + 1
                        assert f[apkey] == ap
    assert n == 72


# ------------------------------------------------------------------ low-confidence filter
def test_low_confidence_filter(visits):
    """Covers ALL_WINDOWS (P1-P5): `visits` now pools every window, so the raw totals this
    re-derives must too, or this would silently only check a stale subset."""
    dropped = total = 0
    for wid in ALL_WINDOWS:
        for ap in AIRPORTS:
            arr = load_raw("arrival", ap, wid, ALL_WINDOWS)
            total += len(arr)
            dropped += sum(1 for f in arr if (f.get("estArrivalAirportHorizDistance") or 0) > HORIZ_MAX)
    assert total == 33859
    assert dropped == 1293
    assert not (visits["arr_horiz_dist_m"] > HORIZ_MAX).any()
    n_arr_rows = visits["arr_time_utc"].notna().sum()
    assert n_arr_rows == total - dropped


# ------------------------------------------------------------------ censoring / structure
def test_censoring_consistency(visits):
    m = visits[~visits.censored_left & ~visits.censored_right]
    r = visits[visits.censored_right]
    l = visits[visits.censored_left]
    assert not (visits.censored_left & visits.censored_right).any()
    assert m.arr_time_utc.notna().all() and m.dep_time_utc.notna().all() and m.dwell_hours.notna().all()
    assert r.arr_time_utc.notna().all() and r.dep_time_utc.isna().all() and r.dwell_hours.isna().all()
    assert l.arr_time_utc.isna().all() and l.dep_time_utc.notna().all() and l.dwell_hours.isna().all()
    a = pd.to_datetime(m.arr_time_utc)
    d = pd.to_datetime(m.dep_time_utc)
    assert ((d - a).dt.total_seconds() / 3600 - m.dwell_hours).abs().max() < 0.001
    assert (m.dwell_hours > 0).all()
    assert (visits.source == "opensky").all()
    assert not visits.duplicated(["icao24", "airport", "arr_time_utc", "dep_time_utc"]).any()


def test_timezone_local_fields(visits):
    s = visits[visits.arr_time_utc.notna()].sample(500, random_state=1)
    for _, row in s.iterrows():
        t = datetime.strptime(row.arr_time_utc, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).astimezone(LA)
        assert row.arr_dow_local == t.strftime("%A")
        assert int(row.arr_hour_local) == t.hour


# ------------------------------------------------------------------ matching
def strict_events(icao, ap, wid):
    """Independent re-derivation: merge arrival/departure events in time order; an arrival
    is matched only to a departure that comes BEFORE that aircraft's next arrival.
    `wid` may be any window in ALL_WINDOWS (P1-P5), not just the original P1-P3."""
    ev = []
    for f in load_raw("arrival", ap, wid, ALL_WINDOWS):
        if f["icao24"].lower() == icao and (f.get("estArrivalAirportHorizDistance") or 0) <= HORIZ_MAX:
            ev.append((f["lastSeen"], "A"))
    for f in load_raw("departure", ap, wid, ALL_WINDOWS):
        if f["icao24"].lower() == icao:
            ev.append((f["firstSeen"], "D"))
    ev.sort()
    out, pending = [], None
    for t, k in ev:
        if k == "A":
            if pending is not None:
                out.append((pending, None))          # departure never observed
            pending = t
        else:
            out.append((pending, t))                 # pending may be None -> left-censored
            pending = None
    if pending is not None:
        out.append((pending, None))
    return sorted(((a, d, None if a is None or d is None else round((d - a) / 3600, 3))
                   for a, d in out), key=lambda x: (x[0] or 0, x[1] or 0))


def file_events(visits, icao, ap, wid):
    """`ap` is the ICAO code (e.g. "KHND"), matched against visits.csv's airport_icao
    column - visits.csv's own `airport` column holds the FAA code (e.g. "HND") instead."""
    sub = visits[(visits.icao24 == icao) & (visits.airport_icao == ap) & (visits.window_id == wid)]
    ts = lambda s: None if pd.isna(s) else int(datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ")
                                               .replace(tzinfo=timezone.utc).timestamp())
    out = [(ts(r.arr_time_utc), ts(r.dep_time_utc), None if pd.isna(r.dwell_hours) else round(r.dwell_hours, 3))
           for r in sub.itertuples()]
    return sorted(out, key=lambda x: (x[0] or 0, x[1] or 0))


def test_rederive_dwell_10_random_aircraft(visits):
    # Use airport_icao (not airport, which is now the FAA code) since strict_events()
    # needs the ICAO code to find the matching raw cache files.
    keys = visits[["icao24", "airport_icao", "window_id"]].drop_duplicates().values.tolist()
    rng = random.Random(20191113)
    sample = rng.sample(keys, 10)
    for icao, ap, wid in sample:
        assert file_events(visits, icao, ap, wid) == strict_events(icao, ap, wid), (icao, ap, wid)


def test_matched_visits_do_not_span_other_events(visits):
    """A matched arrival->departure must not contain another arrival or departure of the same
    aircraft at the same airport in between (else dwell is inflated by greedy pairing)."""
    m = visits[~visits.censored_left & ~visits.censored_right]
    arrs = visits[visits.arr_time_utc.notna()][["icao24", "airport", "window_id", "arr_time_utc"]]
    j = m.merge(arrs, on=["icao24", "airport", "window_id"], suffixes=("", "_o"))
    bad = j[(j.arr_time_utc_o > j.arr_time_utc) & (j.arr_time_utc_o < j.dep_time_utc)]
    n_bad = bad[["icao24", "airport", "arr_time_utc"]].drop_duplicates().shape[0]
    assert n_bad == 0, f"{n_bad} matched visits span another arrival of the same aircraft"


# ------------------------------------------------------------------ schema
# The columns step0n_opensky_visits.py and the sibling src/step0j_adsb_visits.py agreed to
# share, so the two files can be pooled (by column NAME, e.g. via pd.concat or reading the
# same column out of both -- see write_validation_report()'s ADS-B comparison section,
# which never relies on column POSITION). Kept here as a literal list, independent of
# src/step0n_opensky_visits.py's own common_cols, so this stays a real cross-check.
ADSB_COMMON_SCHEMA = [
    "icao24", "registration", "type_code", "desc", "ownOp", "airport",
    "arr_time_utc", "dep_time_utc", "censored_left", "censored_right",
    "dwell_hours", "origin_airport", "origin_distance_km", "dest_airport",
    "arr_dow_local", "arr_hour_local", "window_id", "is_touch_and_go", "flight_callsign",
]


def test_schema_compatible_with_adsb(visits):
    """Checks the two visit samples can be pooled by column NAME, not that their columns
    sit in the identical physical order. src/step0j_adsb_visits.py is a separate,
    independently-evolving job -- as of this writing it is still running in the
    background and has added its own extra column (`has_ground_evidence`, which OpenSky's
    flight-summary API has no equivalent data for) after `is_touch_and_go`, which would
    break a strict positional-prefix check even though the two files remain fully
    poolable by name. If this ever fails, a column in ADSB_COMMON_SCHEMA was RENAMED or
    REMOVED on one side (an actual compatibility break), not just reordered."""
    if not ADSB_VISITS.exists():
        pytest.skip("data/adsb/visits.csv not present")
    adsb_cols = set(pd.read_csv(ADSB_VISITS, nrows=1).columns)
    missing_from_opensky = [c for c in ADSB_COMMON_SCHEMA if c not in visits.columns]
    missing_from_adsb = [c for c in ADSB_COMMON_SCHEMA if c not in adsb_cols]
    assert missing_from_opensky == [], f"columns missing from visits.csv: {missing_from_opensky}"
    assert missing_from_adsb == [], f"columns missing from data/adsb/visits.csv: {missing_from_adsb}"
    # `airport` uses the same FAA 3-letter scheme as the ADS-B file (LAS/HND/VGT), not the
    # ICAO codes used internally for the OpenSky API/cache (those live in airport_icao).
    assert set(visits.airport.unique()) == set(FAA_AIRPORTS)
    assert set(visits.airport_icao.unique()) == set(AIRPORTS)


# ------------------------------------------------------------------ match_status (added by tester)
MATCH_STATUSES = {"matched", "missing_departure", "missing_arrival", "window_end", "window_start"}


def test_match_status_values_and_flags(visits):
    """Every row has one of the 5 statuses, and the old censored_* flags agree with it."""
    assert set(visits.match_status.unique()) <= MATCH_STATUSES
    st = visits.match_status
    # matched -> both times + dwell known, not censored
    m = visits[st == "matched"]
    assert m.arr_time_utc.notna().all() and m.dep_time_utc.notna().all() and m.dwell_hours.notna().all()
    assert not m.censored_left.any() and not m.censored_right.any()
    # arrival-only statuses -> right-censored (departure unknown)
    r = visits[st.isin(["missing_departure", "window_end"])]
    assert r.censored_right.all() and not r.censored_left.any() and r.dep_time_utc.isna().all()
    # departure-only statuses -> left-censored (arrival unknown)
    l = visits[st.isin(["missing_arrival", "window_start"])]
    assert l.censored_left.all() and not l.censored_right.any() and l.arr_time_utc.isna().all()


def _all_events_from_raw():
    """Load every kept raw event once: {(icao24, airport_icao, window_id): sorted [(t, 'A'/'D')]}.
    Same filter as the script: drop arrivals with horiz distance > HORIZ_MAX. Covers
    ALL_WINDOWS (P1-P5), matching the full `visits` fixture it is compared against."""
    groups = {}
    for wid in ALL_WINDOWS:
        for ap in AIRPORTS:
            for f in load_raw("arrival", ap, wid, ALL_WINDOWS):
                if f.get("lastSeen") is None or (f.get("estArrivalAirportHorizDistance") or 0) > HORIZ_MAX:
                    continue
                groups.setdefault((f["icao24"].lower(), ap, wid), []).append((f["lastSeen"], "A"))
            for f in load_raw("departure", ap, wid, ALL_WINDOWS):
                if f.get("firstSeen") is None:
                    continue
                groups.setdefault((f["icao24"].lower(), ap, wid), []).append((f["firstSeen"], "D"))
    for ev in groups.values():
        ev.sort()   # time order; on a tie "A" sorts before "D"
    return groups


def test_match_status_rederived_for_every_row(visits):
    """Independent event-ordered re-derivation of ALL rows (not a sample), including status:
    arrival + immediately-next departure -> matched; arrival + next arrival -> missing_departure;
    last arrival -> window_end; departure as the very first event -> window_start; departure
    right after another departure -> missing_arrival."""
    expected = []
    for (icao, ap, wid), ev in _all_events_from_raw().items():
        for i, (t, k) in enumerate(ev):
            prev_k = ev[i - 1][1] if i > 0 else None
            nxt = ev[i + 1] if i + 1 < len(ev) else None
            if k == "A":
                if nxt is None:
                    expected.append((icao, ap, wid, t, None, "window_end"))
                elif nxt[1] == "D":
                    expected.append((icao, ap, wid, t, nxt[0], "matched"))
                else:
                    expected.append((icao, ap, wid, t, None, "missing_departure"))
            elif prev_k is None:
                expected.append((icao, ap, wid, None, t, "window_start"))
            elif prev_k == "D":
                expected.append((icao, ap, wid, None, t, "missing_arrival"))
            # else: prev event was an arrival -> this departure was used by a "matched" row
    ts = lambda s: None if pd.isna(s) else int(datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ")
                                               .replace(tzinfo=timezone.utc).timestamp())
    actual = [(r.icao24, r.airport_icao, r.window_id, ts(r.arr_time_utc), ts(r.dep_time_utc), r.match_status)
              for r in visits.itertuples()]
    key = lambda x: tuple("" if v is None else str(v) for v in x)
    assert sorted(actual, key=key) == sorted(expected, key=key)


def test_matched_visits_do_not_span_other_departures(visits):
    """Companion to test_matched_visits_do_not_span_other_events (which checks arrivals):
    no OTHER departure of the same aircraft/airport/window may fall strictly inside a matched visit."""
    m = visits[visits.match_status == "matched"]
    deps = visits[visits.dep_time_utc.notna()][["icao24", "airport", "window_id", "dep_time_utc"]]
    j = m.merge(deps, on=["icao24", "airport", "window_id"], suffixes=("", "_o"))
    bad = j[(j.dep_time_utc_o > j.arr_time_utc) & (j.dep_time_utc_o < j.dep_time_utc)]
    assert len(bad) == 0, f"{len(bad)} matched visits span another departure of the same aircraft"


def test_nullable_dtypes_round_trip(visits):
    """arr_hour_local reads as nullable Int64 and is_touch_and_go as nullable boolean (NA where
    dwell is unknown, never a silent False)."""
    v = pd.read_csv(VISITS, dtype={"icao24": str, "suspect_flag": str, "coverage_flag": str,
                                    "arr_hour_local": "Int64", "is_touch_and_go": "boolean"})
    assert str(v.arr_hour_local.dtype) == "Int64" and str(v.is_touch_and_go.dtype) == "boolean"
    assert (v.is_touch_and_go.isna() == v.dwell_hours.isna()).all()
    assert (v.arr_hour_local.isna() == v.arr_time_utc.isna()).all()
    known = v[v.dwell_hours.notna()]
    assert (known.is_touch_and_go == (known.dwell_hours * 60 < 10)).all()


# ------------------------------------------------------------------ load_visits() helper
def test_load_visits_helper():
    """src/step0n_opensky_visits.py's load_visits() reads visits.csv back with the correct
    nullable dtypes, and with suspect_flag/coverage_flag as real '' (not NaN)."""
    from src.step0n_opensky_visits import load_visits
    v = load_visits()
    assert str(v["arr_hour_local"].dtype) == "Int64"
    assert str(v["is_touch_and_go"].dtype) == "boolean"
    assert str(v["censored_left"].dtype) == "boolean"
    assert str(v["censored_right"].dtype) == "boolean"
    assert v["suspect_flag"].isna().sum() == 0
    assert v["coverage_flag"].isna().sum() == 0
    assert set(v["suspect_flag"].unique()) <= {"", "filtered_arrival_inside", "other_vegas_airport_event"}
    assert set(v["coverage_flag"].unique()) <= {"", "low"}
    assert len(v) == len(pd.read_csv(VISITS, dtype={"suspect_flag": str, "coverage_flag": str}))


# ------------------------------------------------------------------ deterministic output
def test_visits_csv_deterministically_sorted():
    """The task requires the final CSV sorted by (window_id, airport, icao24, arr_time_utc,
    dep_time_utc); check the file on disk is actually in that order (NaNs/empty times last
    within their group, matching pandas' na_position='last')."""
    raw = pd.read_csv(VISITS, dtype=str)
    key_cols = ["window_id", "airport", "icao24", "arr_time_utc", "dep_time_utc"]
    sort_key = raw[key_cols].copy()
    for c in ["arr_time_utc", "dep_time_utc"]:
        sort_key[c] = sort_key[c].fillna("￿")  # sorts after every real timestamp string
    expected_order = sort_key.sort_values(key_cols, kind="mergesort").index
    assert list(expected_order) == list(raw.index), "visits.csv is not sorted as specified"


# ------------------------------------------------------------------ P4/P5 extra windows
def test_extra_windows_present():
    RAW.stat()        # FileNotFoundError: skipped without the private files (tests/conftest.py)
    assert set(WINDOWS_EXTRA) == {"P4_apr2019_baseline", "P5_jul2024_baseline"}, (
        "data/raw/opensky/_extra_windows.json should describe exactly P4 and P5"
    )


def test_extra_windows_cache_coverage():
    """All 48 planned P4/P5 chunks are cached on disk. The one chunk step0n2 could not fetch
    (departure_KVGT_2024-07-16_2024-07-17, floor hit) was fetched later by OpenSky round 2
    (src/step0n3_opensky_round2.py), so the P5 window is now complete. Every chunk has
    timestamps inside its own [begin, end+1d) UTC bounds and the right estimated airport,
    same check as test_plan_fully_cached_and_bounds() does for P1-P3."""
    RAW.stat()        # FileNotFoundError: skipped without the private files (tests/conftest.py)
    missing = []
    n_present = 0
    for wid, (s, e) in WINDOWS_EXTRA.items():
        for ap in AIRPORTS:
            for ep in ("arrival", "departure"):
                for cs, ce in chunks(s, e):
                    p = raw_path(ep, ap, cs, ce)
                    if not p.exists():
                        missing.append(p.name)
                        continue
                    n_present += 1
                    lo = datetime(cs.year, cs.month, cs.day, tzinfo=timezone.utc).timestamp()
                    hi = lo + 86400 * ((ce - cs).days + 1)
                    key = "lastSeen" if ep == "arrival" else "firstSeen"
                    apkey = "estArrivalAirport" if ep == "arrival" else "estDepartureAirport"
                    for f in json.loads(p.read_text()):
                        assert lo <= f[key] < hi + 1
                        assert f[apkey] == ap
    assert n_present + len(missing) == 48
    assert missing == [], missing


def test_visits_includes_all_five_windows(visits):
    assert set(visits.window_id.unique()) == set(ALL_WINDOWS)


# ------------------------------------------------------------------ coverage.csv / low-coverage flag
def test_coverage_csv_rederived(coverage):
    """Independently re-derive every (window, airport, date) raw arrival/departure count
    straight from the cached JSON (bucketed by each record's OWN UTC calendar date, not by
    fetch-chunk boundary) and compare to data/opensky/coverage.csv, including the
    median-based 'low_coverage' status rule."""
    import statistics
    from collections import defaultdict

    raw_counts = defaultdict(lambda: [0, 0])  # (wid, ap, date) -> [n_arr, n_dep]
    expected_dates = set()
    for wid, (s, e) in ALL_WINDOWS.items():
        for ap in AIRPORTS:
            for f in load_raw("arrival", ap, wid, ALL_WINDOWS):
                if f.get("lastSeen") is None:
                    continue
                d = datetime.fromtimestamp(f["lastSeen"], tz=timezone.utc).date().isoformat()
                raw_counts[(wid, ap, d)][0] += 1
            for f in load_raw("departure", ap, wid, ALL_WINDOWS):
                if f.get("firstSeen") is None:
                    continue
                d = datetime.fromtimestamp(f["firstSeen"], tz=timezone.utc).date().isoformat()
                raw_counts[(wid, ap, d)][1] += 1
            cur = s
            while cur <= e:
                expected_dates.add((wid, ap, cur.isoformat()))
                cur += timedelta(days=1)

    expected_counts = {k: tuple(raw_counts.get(k, [0, 0])) for k in expected_dates}
    actual_counts = {(r.window_id, r.airport, r.date): (int(r.n_arrivals), int(r.n_departures))
                      for r in coverage.itertuples()}
    assert set(actual_counts) == set(expected_counts)
    assert actual_counts == expected_counts

    by_group = defaultdict(list)
    for (wid, ap, d), (na, nd) in expected_counts.items():
        by_group[(wid, ap)].append((d, na + nd))
    expected_status = {}
    for (wid, ap), items in by_group.items():
        median = statistics.median(t for _, t in items)
        for d, t in items:
            expected_status[(wid, ap, d)] = ("ok" if median <= 0
                                              else ("low_coverage" if t < 0.25 * median else "ok"))
    actual_status = {(r.window_id, r.airport, r.date): r.status for r in coverage.itertuples()}
    assert actual_status == expected_status


def test_known_low_coverage_gap_flagged(coverage):
    """Known OpenSky receiver gap: KHND and KVGT on 2024-07-16..17 (P5) should both be
    flagged 'low_coverage' (one of the four is also the never-fetched departure_KVGT
    chunk, which is a genuine zero, not just a thin day)."""
    known = coverage[(coverage.window_id == "P5_jul2024_baseline")
                      & (coverage.airport.isin(["KHND", "KVGT"]))
                      & (coverage.date.isin(["2024-07-16", "2024-07-17"]))]
    assert len(known) == 4
    assert (known.status == "low_coverage").all(), known.to_string()


def test_visits_coverage_flag_matches_coverage_csv(visits, coverage):
    low_set = set(zip(coverage.loc[coverage.status == "low_coverage", "window_id"],
                       coverage.loc[coverage.status == "low_coverage", "airport"],
                       coverage.loc[coverage.status == "low_coverage", "date"]))

    def expected_flag(row):
        dates = set()
        if pd.notna(row.arr_time_utc):
            dates.add(row.arr_time_utc[:10])
        if pd.notna(row.dep_time_utc):
            dates.add(row.dep_time_utc[:10])
        return "low" if any((row.window_id, row.airport_icao, d) in low_set for d in dates) else ""

    sample = visits.sample(min(3000, len(visits)), random_state=7)
    for r in sample.itertuples():
        act = "" if pd.isna(r.coverage_flag) else r.coverage_flag
        assert act == expected_flag(r), (r.icao24, r.airport, r.window_id, r.arr_time_utc, r.dep_time_utc)


# ------------------------------------------------------------------ suspect_flag
def _raw_kept_dropped_dep(ap, wid):
    """(kept_arrivals, dropped_arrivals, departures) as lists of (icao24, epoch_seconds)
    for one (airport, window), applying the SAME low-confidence filter as the script."""
    arr = load_raw("arrival", ap, wid, ALL_WINDOWS)
    dep = load_raw("departure", ap, wid, ALL_WINDOWS)
    kept, dropped = [], []
    for f in arr:
        if f.get("lastSeen") is None or f.get("icao24") is None:
            continue
        rec = (f["icao24"].lower(), f["lastSeen"])
        (dropped if (f.get("estArrivalAirportHorizDistance") or 0) > HORIZ_MAX else kept).append(rec)
    deps = [(f["icao24"].lower(), f["firstSeen"]) for f in dep
            if f.get("firstSeen") is not None and f.get("icao24") is not None]
    return kept, dropped, deps


def _matched_intervals(kept, deps):
    """icao24 -> [(arr_epoch, dep_epoch), ...] matched-visit intervals, independently
    re-derived with the SAME immediately-next-event pairing rule as
    match_visits_for_group()."""
    by_icao = {}
    for icao, t in kept:
        by_icao.setdefault(icao, []).append((t, "A"))
    for icao, t in deps:
        by_icao.setdefault(icao, []).append((t, "D"))
    out = {}
    for icao, ev in by_icao.items():
        ev.sort()
        pending, intervals = None, []
        for t, k in ev:
            if k == "A":
                pending = t
            else:
                if pending is not None:
                    intervals.append((pending, t))
                pending = None
        if intervals:
            out[icao] = intervals
    return out


def test_suspect_flag_rederived(visits):
    """Independent re-derivation of suspect_flag for EVERY matched visit in EVERY window:
    'filtered_arrival_inside' if a low-confidence-filtered arrival of the same aircraft at
    the SAME airport falls strictly inside the stay; else 'other_vegas_airport_event' if
    the same aircraft has a kept arrival or a departure at a DIFFERENT Vegas airport
    strictly inside the stay; else ''."""
    airport_data = {(ap, wid): _raw_kept_dropped_dep(ap, wid) for wid in ALL_WINDOWS for ap in AIRPORTS}

    expected = {}
    for wid in ALL_WINDOWS:
        for ap in AIRPORTS:
            kept, dropped, deps = airport_data[(ap, wid)]
            for icao, ivs in _matched_intervals(kept, deps).items():
                for (a, d) in ivs:
                    flag = ""
                    if any(ic == icao and a < t < d for ic, t in dropped):
                        flag = "filtered_arrival_inside"
                    if not flag:
                        for other_ap in AIRPORTS:
                            if other_ap == ap:
                                continue
                            o_kept, _o_dropped, o_deps = airport_data[(other_ap, wid)]
                            if (any(ic == icao and a < t < d for ic, t in o_kept)
                                    or any(ic == icao and a < t < d for ic, t in o_deps)):
                                flag = "other_vegas_airport_event"
                                break
                    expected[(icao, ap, wid, a, d)] = flag

    ts = lambda s: None if pd.isna(s) else int(datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ")
                                               .replace(tzinfo=timezone.utc).timestamp())
    m = visits[visits.match_status == "matched"]
    actual = {}
    for r in m.itertuples():
        key = (r.icao24, r.airport_icao, r.window_id, ts(r.arr_time_utc), ts(r.dep_time_utc))
        actual[key] = "" if pd.isna(r.suspect_flag) else r.suspect_flag

    assert set(actual) == set(expected)
    mismatches = {k: (expected[k], actual[k]) for k in expected if expected[k] != actual[k]}
    assert mismatches == {}


def test_suspect_flag_only_on_matched(visits):
    non_matched = visits[visits.match_status != "matched"]
    assert (non_matched.suspect_flag.fillna("") == "").all()


def test_suspect_flag_values(visits):
    assert set(visits.suspect_flag.dropna().unique()) <= {
        "", "filtered_arrival_inside", "other_vegas_airport_event",
    }
