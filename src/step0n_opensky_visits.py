"""
step0n_opensky_visits.py
=========================
Tail-level ground-truth sample of PRIVATE-AIRCRAFT visits to the three Las Vegas-area
airports (KLAS, KHND, KVGT) in 2019 (pre-COVID development period), built from the
OpenSky Network's historical "flights by airport" REST API.

This complements the 2023-24 ADS-B.lol sample being built by a separate job into
data/adsb/visits.csv. src/step0j_adsb_visits.py (the ADS-B.lol builder) did not exist
yet at the time this script was written, so the output column schema below was defined
directly from the task spec; it has since been reconciled with step0j_adsb_visits.py:
`airport` is written using the same FAA 3-letter codes (LAS/HND/VGT) as that file, with
the original ICAO code (KLAS/KHND/KVGT, needed for the OpenSky API/cache) kept in a new
`airport_icao` column, and `arr_hour_local` / `is_touch_and_go` use the same nullable
Int64 / BooleanDtype as that file so an unknown value is a real NA, not a silent False.

MATCHING FIX (2026-10): an earlier version of match_visits_for_group() paired each
arrival with the first unused LATER departure anywhere in the window, which could skip
over an intervening arrival of the same aircraft and silently inflate a "dwell" to span
that aircraft's entire stay (or even produce crossed pairs). It now merges each
aircraft's arrivals and departures into one time-ordered sequence and only pairs an
arrival with the departure that is the IMMEDIATELY NEXT event for that aircraft. A new
`match_status` column ({matched, missing_departure, missing_arrival, window_end,
window_start}) keeps genuine window-edge censoring distinct from a missing-event data
gap. See match_visits_for_group()'s own docstring for the full explanation, and
tests/test_opensky_visits.py::test_matched_visits_do_not_span_other_events.

WHY THIS SCRIPT IS CAREFUL ABOUT CREDITS
-----------------------------------------
The OpenSky "trino" historical flights API (POST-OAuth2, /api/flights/arrival and
/api/flights/departure) is metered in "credits" against a small daily account budget
(4000 credits/day for this account; see ACCOUNT_DAILY_BUDGET). This job is capped at a
self-imposed budget of JOB_CREDIT_BUDGET credits for its ENTIRE lifetime (across however
many times it is re-run), tracked cumulatively in data/raw/opensky/credit_log.csv -- a
ledger SHARED with the separate src/step0n2_opensky_extra_fetch.py job (its own rows are
distinguished by a `note` column tag, STEP0N2_NOTE_PREFIX; see credit_summary_by_job()).
Every single HTTP call that could cost credits is logged there (utc time, endpoint,
airport, begin, end, http status, rows returned, X-Rate-Limit-Remaining header after the
call, computed marginal cost, free-text note). The script also hard-stops if the
account's own X-Rate-Limit-Remaining ever drops below MIN_ACCOUNT_REMAINING, or on any
HTTP 429.

ABSOLUTE RULE (as of 2026-10): the account has only 310 credits left and the owner has
approved NO further spending, by either this script or step0n2_opensky_extra_fetch.py.
The only mode that is safe to run right now is `--rebuild-visits-only` (see
run_fetch_plan_from_cache()), which is architecturally incapable of making a network
call -- it never constructs a TokenManager and never references the `requests` library.
Running this script WITHOUT that flag still cannot actually spend any more credits today
(MIN_ACCOUNT_REMAINING=1500 is already far above the real remaining balance of 310, so
can_afford() would refuse the very first non-cached call before any HTTP request is
made), but `--rebuild-visits-only` is the intended, explicit way to regenerate outputs
from cache alone and does not rely on that budget check as its only safeguard.

RESUMABILITY
------------
- Every raw API response is cached verbatim to
  data/raw/opensky/<endpoint>_<airport>_<startdate>_<enddate>.json and is NEVER
  re-requested if that file already exists (checked before spending any credits).
- The "does cost scale with window length" calibration (STEP 1 in the task) is run
  once and its conclusion is frozen to data/raw/opensky/_window_size_decision.json;
  later runs read that file back instead of re-measuring.
- Because the cumulative spend is read back from credit_log.csv at every start-up,
  re-running this script after it stopped (budget reached, 429, or a crash) will
  simply continue from where it left off and will never exceed JOB_CREDIT_BUDGET
  summed across all runs.

DATE-WINDOW CONVENTION
-----------------------
Every (start_date, end_date) pair used in this file is a CALENDAR-DATE-INCLUSIVE, UTC
pair: the request covers [start_date 00:00:00 UTC, (end_date + 1 day) 00:00:00 UTC).
E.g. window(2019-11-13, 2019-11-20) is the 8 UTC calendar days Nov 13..Nov 20
inclusive, matching the task's "(8 days)" annotation for that range. For the STEP 1
"2-day window" calibration call the task's own text literally says "2-day window", so
it is built as window(2019-11-14, 2019-11-15) inclusive -> exactly 2 UTC days
(Nov 14 + Nov 15), rather than the 3-day span a literal read of "2019-11-14..2019-11-16"
would give under this same inclusive convention. This is noted here explicitly because
the task text is not fully self-consistent on this point.

CREDENTIAL HANDLING
--------------------
credentials.json (clientId/clientSecret, OAuth2 client-credentials) is read ONLY to
obtain a bearer token. The client secret and the bearer token are NEVER printed,
logged, written to any cache file, or included in any exception message in this
script. Review any change to this file with that invariant in mind.

Run with:  python -m src.step0n_opensky_visits [--dry-run] [--rebuild-visits-only]
(run from the project root so the `src` package import works).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

# --------------------------------------------------------------------------------- #
# Paths & constants
# --------------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW_OPENSKY = DATA / "raw" / "opensky"
OUT_DIR = DATA / "opensky"
REF_DIR = DATA / "ref"
ADSB_VISITS_PATH = DATA / "adsb" / "visits.csv"          # built by the sibling job (may not exist yet)
STEP0J_PATH = ROOT / "src" / "step0j_adsb_visits.py"     # sibling job's script (may not exist yet)

CREDENTIALS_PATH = ROOT / "credentials.json"
CREDIT_LOG_PATH = RAW_OPENSKY / "credit_log.csv"
WINDOW_DECISION_PATH = RAW_OPENSKY / "_window_size_decision.json"
AIRCRAFT_DB_PATH = RAW_OPENSKY / "aircraftDatabase.csv"
OURAIRPORTS_PATH = REF_DIR / "airports.csv"
FAA_REGISTRY_PATH = REF_DIR / "faa_registry.csv"         # optional, joined only if present

VISITS_OUT_PATH = OUT_DIR / "visits.csv"
VALIDATION_OUT_PATH = OUT_DIR / "validation_report.md"
COVERAGE_OUT_PATH = OUT_DIR / "coverage.csv"

# Written by src/step0n2_opensky_extra_fetch.py (P4/P5 extra seasonal-baseline windows).
# Read-only from here: this script only ever reads it to learn what extra windows exist
# and to find their cache files -- it never writes to it and never calls the API itself.
EXTRA_WINDOWS_PATH = RAW_OPENSKY / "_extra_windows.json"

TOKEN_URL = "https://auth.opensky-network.org/auth/realms/opensky-network/protocol/openid-connect/token"
API_BASE = "https://opensky-network.org/api"

AIRPORTS = ["KHND", "KVGT", "KLAS"]
ENDPOINTS = ["arrival", "departure"]
LOCAL_TZ = ZoneInfo("America/Los_Angeles")

# The OpenSky API (and this script's own cache filenames / credit log) use the 4-letter
# ICAO airport codes above. The sibling ADS-B sample (src/step0j_adsb_visits.py) uses the
# plain FAA 3-letter codes instead (LAS/HND/VGT). So the two files can be pooled directly,
# visits.csv's `airport` column is written using these FAA codes, with the original ICAO
# code kept alongside in a new `airport_icao` column (see finalize_visits_schema()).
ICAO_TO_FAA_AIRPORT = {"KHND": "HND", "KVGT": "VGT", "KLAS": "LAS"}

JOB_CREDIT_BUDGET = 2500          # hard cap on THIS job's lifetime spend (owner rule)
MIN_ACCOUNT_REMAINING = 1500      # stop immediately if the account's remaining balance drops below this
ARR_HORIZ_DIST_MAX_M = 5000       # drop arrivals with estArrivalAirportHorizDistance > this (low confidence)

# Starting account balance BEFORE this job made any calls, as stated by the task owner
# ("Measured: ... for a 1-day window cost 30 credits (header X-Rate-Limit-Remaining
# went 4000 -> 3970)"). Used only to compute the marginal cost of the very first row
# this script logs, if credit_log.csv is empty.
ACCOUNT_REMAINING_BEFORE_JOB = 3970

# Pre-registered plan, in priority order. Each tuple: (window_id, start_date, end_date_inclusive).
PRIORITY_WINDOWS = [
    ("P1_nov2019_baseline", date(2019, 11, 13), date(2019, 11, 20)),   # 8 days, baseline pre-COVID week
    ("P2_ces2019", date(2019, 1, 7), date(2019, 1, 14)),               # CES 2019
    ("P3_sep2019_baseline", date(2019, 9, 11), date(2019, 9, 18)),     # baseline
]


def load_extra_windows() -> list[tuple[str, date, date]]:
    """
    Load the extra seasonal-baseline windows (P4 spring-2019, P5 summer-2024) that
    src/step0n2_opensky_extra_fetch.py fetched into the SAME data/raw/opensky/ cache (see
    docs/DECISIONS.md D12 for why: the original P1-P3 were all event-heavy 2019 weeks with
    no spring/summer baseline). Returns [] if that script has never been run (its
    _extra_windows.json doesn't exist yet), so this builder still works stand-alone.
    Tuple shape matches PRIORITY_WINDOWS exactly, so it can just be appended.
    """
    if not EXTRA_WINDOWS_PATH.exists():
        return []
    payload = json.loads(EXTRA_WINDOWS_PATH.read_text())
    return [
        (w["window_id"], date.fromisoformat(w["start"]), date.fromisoformat(w["end"]))
        for w in payload.get("windows", [])
    ]


# The full window list this builder actually uses everywhere below: the original
# pre-registered P1-P3 plan plus any extra windows (P4, P5, ...) on record in
# _extra_windows.json. PRIORITY_WINDOWS itself is left untouched above so it still reads
# as exactly the plan this script originally pre-registered.
ALL_WINDOWS = PRIORITY_WINDOWS + load_extra_windows()

# ----------------------------------------------------------------------------------- #
# Credit-ledger job accounting (step0n vs step0n2 share ONE ledger file; see CreditLedger
# and SharedLedger in src/step0n2_opensky_extra_fetch.py). Every row step0n2 writes tags
# its `note` column with this exact prefix (its own JOB_NOTE_TAG starts with it), so rows
# can be split by job for separate budget checks and an honest combined reconciliation.
# ----------------------------------------------------------------------------------- #
STEP0N2_NOTE_PREFIX = "step0n2_extra"
# OpenSky round 2 (src/step0n3_opensky_round2.py) tags every ledger row it writes with this
# note prefix; it has its own bucket in credit_summary_by_job() so it is not counted as step0n.
STEP0N3_NOTE_PREFIX = "step0n3_round2"
STEP0N2_JOB_BUDGET = 1440          # step0n2_opensky_extra_fetch.py's OWN owner-approved cap
                                    # (duplicated here, not imported, for the same reason
                                    # that script doesn't import from this one: see both
                                    # scripts' module docstrings)
ACCOUNT_DAILY_BUDGET = 4000        # the account's full daily credit allowance (task brief)

# The one calibration call mandated by the task ("STEP 1"): KHND arrivals, 2-day window.
CALIBRATION_AIRPORT = "KHND"
CALIBRATION_ENDPOINT = "arrival"
CALIBRATION_START = date(2019, 11, 14)
CALIBRATION_END_INCLUSIVE = date(2019, 11, 15)   # 2019-11-14 + 2019-11-15 = exactly 2 UTC days

# A rough aircraft-class lookup (ICAO type codes) used ONLY for the validation report's
# "bizjet vs airline vs turboprop" dwell-distribution breakdown. Not exhaustive; anything
# not matched falls into "other/unknown". This is informational only and is not written
# into visits.csv.
AIRLINE_TYPECODES = {
    "B737", "B738", "B739", "B38M", "B39M", "B752", "B753", "B763", "B764", "B772",
    "B773", "B77W", "B788", "B789", "A319", "A320", "A321", "A20N", "A21N", "A332",
    "A333", "A359", "E170", "E175", "E190", "E75L", "E75S", "CRJ2", "CRJ7", "CRJ9",
    "DH8D", "MD82", "MD83",
}
BIZJET_TYPECODES = {
    "C25A", "C25B", "C25C", "C56X", "C680", "C68A", "C700", "C750", "C525", "C560",
    "GLF4", "GLF5", "GLF6", "GLEX", "GL5T", "GL6T", "CL30", "CL35", "CL60", "CRJ2BIZ",
    "FA7X", "FA50", "FA8X", "FA20", "F2TH", "F900", "E50P", "E55P", "LJ45", "LJ60",
    "LJ75", "H25B", "H25C", "BE40", "PRM1", "ASTR", "WW24", "G150", "G280", "GALX",
}
TURBOPROP_TYPECODES = {
    "B350", "BE20", "PC12", "TBM7", "TBM8", "TBM9", "C208", "C208B", "SF34", "SW4",
    "JS41", "BE9L", "PAY2", "PAY3", "C25M",
}


def classify_aircraft(type_code) -> str:
    if type_code is None or pd.isna(type_code) or not str(type_code).strip():
        return "other/unknown"
    t = type_code.strip().upper()
    if t in AIRLINE_TYPECODES:
        return "airline"
    if t in BIZJET_TYPECODES:
        return "bizjet"
    if t in TURBOPROP_TYPECODES:
        return "turboprop"
    return "other/unknown"


# --------------------------------------------------------------------------------- #
# Small utilities
# --------------------------------------------------------------------------------- #
def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def epoch_bounds(start_date: date, end_date_inclusive: date) -> tuple[int, int]:
    """UTC-midnight [begin, end) epoch-second bounds for an inclusive calendar-date range."""
    begin_dt = datetime(start_date.year, start_date.month, start_date.day, tzinfo=timezone.utc)
    end_dt = datetime(end_date_inclusive.year, end_date_inclusive.month, end_date_inclusive.day,
                       tzinfo=timezone.utc) + timedelta(days=1)
    return int(begin_dt.timestamp()), int(end_dt.timestamp())


def chunk_date_range(start_date: date, end_date_inclusive: date, window_days: int):
    """Yield (chunk_start, chunk_end_inclusive) covering the full inclusive range."""
    cur = start_date
    while cur <= end_date_inclusive:
        chunk_end = min(cur + timedelta(days=window_days - 1), end_date_inclusive)
        yield cur, chunk_end
        cur = chunk_end + timedelta(days=1)


class StopBudget(Exception):
    """Raised to unwind immediately out of the fetch loop when a stop condition is hit."""


# --------------------------------------------------------------------------------- #
# OAuth2 token manager (never logs the secret or the token)
# --------------------------------------------------------------------------------- #
class TokenManager:
    def __init__(self, credentials_path: Path):
        self._credentials_path = credentials_path
        self._token: str | None = None
        self._expiry_epoch: float = 0.0

    def _load_credentials(self) -> tuple[str, str]:
        with open(self._credentials_path) as f:
            creds = json.load(f)
        return creds["clientId"], creds["clientSecret"]

    def get_token(self, force_refresh: bool = False) -> str:
        now = time.time()
        if self._token and now < self._expiry_epoch - 60 and not force_refresh:
            return self._token
        client_id, client_secret = self._load_credentials()
        resp = requests.post(
            TOKEN_URL,
            data={
                "grant_type": "client_credentials",
                "client_id": client_id,
                "client_secret": client_secret,
            },
            timeout=30,
        )
        resp.raise_for_status()
        tok = resp.json()
        self._token = tok["access_token"]
        self._expiry_epoch = now + float(tok.get("expires_in", 1800))
        return self._token


# --------------------------------------------------------------------------------- #
# Credit ledger: persists cumulative spend + last known remaining-balance to CSV
# --------------------------------------------------------------------------------- #
class CreditLedger:
    FIELDS = ["utc_time", "endpoint", "airport", "begin", "end", "status", "n_rows",
              "remaining_after", "cost", "note"]

    def __init__(self, path: Path):
        self.path = path
        self.total_spent = 0
        self.last_known_remaining: int | None = None
        self._load()

    def _load(self):
        if not self.path.exists():
            return
        with open(self.path, newline="") as f:
            for row in csv.DictReader(f):
                cost = row.get("cost")
                if cost not in (None, "", "None"):
                    try:
                        self.total_spent += int(float(cost))
                    except ValueError:
                        pass
                rem = row.get("remaining_after")
                if rem not in (None, "", "None"):
                    try:
                        self.last_known_remaining = int(float(rem))
                    except ValueError:
                        pass

    def append(self, *, endpoint: str, airport: str, begin: str, end: str, status,
               n_rows: int, remaining_after: int | None, note: str = "") -> int | None:
        cost = None
        if remaining_after is not None:
            baseline = self.last_known_remaining if self.last_known_remaining is not None \
                else ACCOUNT_REMAINING_BEFORE_JOB
            cost = baseline - remaining_after
            self.last_known_remaining = remaining_after
            if cost and cost > 0:
                self.total_spent += cost
        is_new = not self.path.exists()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.FIELDS)
            if is_new:
                w.writeheader()
            w.writerow({
                "utc_time": utc_now_iso(), "endpoint": endpoint, "airport": airport,
                "begin": begin, "end": end, "status": status, "n_rows": n_rows,
                "remaining_after": remaining_after, "cost": cost, "note": note,
            })
        return cost

    def can_afford(self, estimated_cost: int) -> tuple[bool, str]:
        if self.total_spent + estimated_cost > JOB_CREDIT_BUDGET:
            return False, (f"job budget would be exceeded "
                            f"({self.total_spent} + {estimated_cost} > {JOB_CREDIT_BUDGET})")
        if self.last_known_remaining is not None and self.last_known_remaining < MIN_ACCOUNT_REMAINING:
            return False, f"account remaining already below floor ({self.last_known_remaining} < {MIN_ACCOUNT_REMAINING})"
        if (self.last_known_remaining is not None
                and self.last_known_remaining - estimated_cost < MIN_ACCOUNT_REMAINING):
            return False, (f"next call would push remaining below floor "
                            f"({self.last_known_remaining} - {estimated_cost} < {MIN_ACCOUNT_REMAINING})")
        return True, ""


def load_ledger_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _row_cost(row: dict) -> int:
    c = row.get("cost")
    if c in (None, "", "None"):
        return 0
    try:
        return int(float(c))
    except ValueError:
        return 0


def credit_summary_by_job(path: Path = CREDIT_LOG_PATH) -> dict:
    """
    Split the ONE shared credit_log.csv (written to by both this script and
    src/step0n2_opensky_extra_fetch.py) by job, using the `note` column tag
    (STEP0N2_NOTE_PREFIX) that every step0n2 row carries, and reconcile the total against
    the account's full daily allowance (ACCOUNT_DAILY_BUDGET).

    HONEST ACCOUNTING NOTE ("the 60-credit first call"): the very first TWO real rows this
    ledger ever logged both re-examined the IDENTICAL KHND 2019-11-14..15 window before any
    of the pre-registered P1-P5 plan was fetched: (1) seed_preflight_probe_row()'s
    back-filled preflight HEAD probe (30 credits, baseline 3970 -> 3940) and (2)
    decide_window_days()'s own STEP-1 calibration GET of that same window (30 credits,
    3940 -> 3910). Together these are 60 credits spent on methodology/calibration, not on
    new data -- fully logged as ordinary rows, not hidden. Separately, and NOT part of
    those 60, there is exactly ONE 30-credit gap between this ledger's own total and the
    account's true full-day start: ACCOUNT_REMAINING_BEFORE_JOB (3970) is itself a
    constant taken from the task owner's report of a 1-day reference call that took the
    account from 4000 -> 3970 BEFORE this ledger (or this script) existed at all, so that
    one 30-credit event is never itself a logged row. `account_gap` below should equal
    exactly that one undocumented 30-credit event; see
    tests/test_opensky_visits.py::test_combined_account_reconciliation, which allows up to
    60 credits of gap so it does not fail if that pair is ever folded into the baseline
    differently.
    """
    rows = load_ledger_rows(path)
    step0n2_rows = [r for r in rows if r.get("note", "").startswith(STEP0N2_NOTE_PREFIX)]
    step0n3_rows = [r for r in rows if r.get("note", "").startswith(STEP0N3_NOTE_PREFIX)]
    step0n_rows = [r for r in rows if not r.get("note", "").startswith((STEP0N2_NOTE_PREFIX, STEP0N3_NOTE_PREFIX))]
    step0n_spend = sum(_row_cost(r) for r in step0n_rows)
    step0n2_spend = sum(_row_cost(r) for r in step0n2_rows)
    step0n3_spend = sum(_row_cost(r) for r in step0n3_rows)
    last_remaining = None
    for r in rows:
        rem = r.get("remaining_after")
        if rem not in (None, "", "None"):
            try:
                last_remaining = int(float(rem))
            except ValueError:
                pass
    combined_spend = step0n_spend + step0n2_spend + step0n3_spend
    account_gap = (ACCOUNT_DAILY_BUDGET - last_remaining - combined_spend) if last_remaining is not None else None
    return {
        "step0n_spend": step0n_spend, "step0n_budget": JOB_CREDIT_BUDGET,
        "step0n2_spend": step0n2_spend, "step0n2_budget": STEP0N2_JOB_BUDGET,
        "step0n3_spend": step0n3_spend,
        "combined_spend": combined_spend, "last_remaining": last_remaining,
        "account_daily_budget": ACCOUNT_DAILY_BUDGET, "account_gap": account_gap,
    }


def seed_preflight_probe_row(ledger: CreditLedger):
    """
    HONESTY NOTE (read this before trusting credit_log.csv's first row as "live" data):
    before this script existed, a single diagnostic HEAD request was made BY HAND against
    /api/flights/arrival?airport=KHND (~2019-11-14..15), purely to confirm the
    X-Rate-Limit-Remaining header behaviour before committing to a design. That request
    was never logged in real time (there was no logging code yet). This function
    BACK-FILLS that one row into credit_log.csv after the fact, from the owner's memory of
    what the response said (HTTP 200, X-Rate-Limit-Remaining: 3940, no body / not cached -
    it was a HEAD request, so it carries no flight data and is not a window this script
    will ever treat as fetched). This is done so credit_log.csv is a complete, honest
    record of every call made against the account, matching the task's "Log EVERY call"
    requirement - but it means this one row, unlike every other row in the file, was not
    captured programmatically at request time. Per the owner's instruction the ledger
    itself is left exactly as-is; this is also called out in data/opensky/validation_report.md.
    This function is a no-op if the log already has rows (i.e. on every run after the
    very first).
    """
    if ledger.path.exists():
        return
    ledger.append(
        endpoint="arrival", airport="KHND", begin="2019-11-14", end="2019-11-15",
        status="200(HEAD)", n_rows=0, remaining_after=3940,
        note=("preflight HEAD probe made while designing this script, to confirm the "
              "X-Rate-Limit-Remaining header is returned; no response body was requested "
              "(HEAD), nothing was cached, and this is not counted as a fetched window. "
              "Cost attributed against the account-start baseline of "
              f"{ACCOUNT_REMAINING_BEFORE_JOB} stated in the task brief."),
    )


# --------------------------------------------------------------------------------- #
# Fetch (with on-disk JSON cache) for one endpoint/airport/date-chunk
# --------------------------------------------------------------------------------- #
def cache_path(endpoint: str, airport: str, start_date: date, end_date_inclusive: date) -> Path:
    return RAW_OPENSKY / f"{endpoint}_{airport}_{start_date.isoformat()}_{end_date_inclusive.isoformat()}.json"


def fetch_window(endpoint: str, airport: str, start_date: date, end_date_inclusive: date,
                  token_mgr: TokenManager, ledger: CreditLedger, est_cost: int,
                  dry_run: bool = False) -> tuple[list, str]:
    """
    Returns (flight_records, status_label) where status_label in
    {"cached", "fetched", "skipped_budget", "dry_run"}.
    Raises StopBudget if a 429 is received (after logging it).
    """
    cpath = cache_path(endpoint, airport, start_date, end_date_inclusive)
    if cpath.exists():
        return json.loads(cpath.read_text()), "cached"

    ok, reason = ledger.can_afford(est_cost)
    if not ok:
        raise StopBudget(reason)

    if dry_run:
        return [], "dry_run"

    begin_epoch, end_epoch = epoch_bounds(start_date, end_date_inclusive)
    url = f"{API_BASE}/flights/{endpoint}"
    params = {"airport": airport, "begin": begin_epoch, "end": end_epoch}

    token = token_mgr.get_token()
    resp = requests.get(url, headers={"Authorization": f"Bearer {token}"}, params=params, timeout=60)
    if resp.status_code == 401:
        token = token_mgr.get_token(force_refresh=True)
        resp = requests.get(url, headers={"Authorization": f"Bearer {token}"}, params=params, timeout=60)

    remaining_hdr = resp.headers.get("X-Rate-Limit-Remaining")
    remaining_after = int(remaining_hdr) if remaining_hdr is not None else None

    if resp.status_code == 429:
        ledger.append(endpoint=endpoint, airport=airport, begin=start_date.isoformat(),
                       end=end_date_inclusive.isoformat(), status=429, n_rows=0,
                       remaining_after=remaining_after, note="HTTP 429 - stopping immediately per policy")
        raise StopBudget("received HTTP 429 from OpenSky")

    if resp.status_code != 200:
        ledger.append(endpoint=endpoint, airport=airport, begin=start_date.isoformat(),
                       end=end_date_inclusive.isoformat(), status=resp.status_code, n_rows=0,
                       remaining_after=remaining_after, note=f"error body: {resp.text[:200]!r}")
        # Non-429 errors (e.g. a transient 5xx, or "no flights found" style 404 on some
        # deployments) are logged and treated as an empty result for this window rather
        # than aborting the whole job.
        return [], "fetched"

    data = resp.json()
    if data is None:
        data = []
    cpath.parent.mkdir(parents=True, exist_ok=True)
    cpath.write_text(json.dumps(data))

    cost = ledger.append(endpoint=endpoint, airport=airport, begin=start_date.isoformat(),
                          end=end_date_inclusive.isoformat(), status=200, n_rows=len(data),
                          remaining_after=remaining_after, note="")

    if remaining_after is not None and remaining_after < MIN_ACCOUNT_REMAINING:
        # We already have this window's data (and it's cached), but do not attempt any
        # further calls after this one.
        raise StopBudget(f"remaining_after={remaining_after} < floor {MIN_ACCOUNT_REMAINING}; "
                          f"this window's data was still fetched and cached.")
    return data, "fetched"


# --------------------------------------------------------------------------------- #
# STEP 1: learn whether cost scales with window length
# --------------------------------------------------------------------------------- #
def decide_window_days(token_mgr: TokenManager, ledger: CreditLedger, dry_run: bool = False) -> dict:
    if WINDOW_DECISION_PATH.exists():
        return json.loads(WINDOW_DECISION_PATH.read_text())

    if dry_run:
        decision = {"window_days": 2, "basis": "dry-run placeholder, not measured"}
        return decision

    # Reference point, as stated by the task owner: a 1-day KLAS arrivals window cost
    # 30 credits. We do not re-spend credits reproducing that; we just compare our own
    # 2-day measurement against it.
    reference_1day_cost = 30

    data, status = fetch_window(CALIBRATION_ENDPOINT, CALIBRATION_AIRPORT,
                                 CALIBRATION_START, CALIBRATION_END_INCLUSIVE,
                                 token_mgr, ledger, est_cost=70, dry_run=dry_run)
    # Marginal cost of the call we just made is the last row's cost in the ledger
    # (fetch_window already appended it, unless this came back "cached" from a partial
    # earlier run, in which case we cannot re-measure and fall back to the literal task
    # instruction "if the API rejects 2 days, use 1 day" -> since it clearly didn't
    # reject it (it's cached from a prior successful fetch), assume flat-cost/2-day).
    measured_cost_2day = ledger.last_known_remaining  # placeholder, corrected below
    # Re-derive the true marginal cost from the CSV we just wrote (robust against the
    # "cached" edge case above, where append() was never called this run).
    measured_cost_2day = None
    if CREDIT_LOG_PATH.exists():
        with open(CREDIT_LOG_PATH, newline="") as f:
            rows = list(csv.DictReader(f))
        for row in reversed(rows):
            if (row["endpoint"] == CALIBRATION_ENDPOINT and row["airport"] == CALIBRATION_AIRPORT
                    and row["begin"] == CALIBRATION_START.isoformat()
                    and row["end"] == CALIBRATION_END_INCLUSIVE.isoformat()
                    and row["cost"] not in (None, "", "None")):
                measured_cost_2day = int(float(row["cost"]))
                break

    if measured_cost_2day is None:
        # Could not measure (e.g. ran out of budget on the very first call, or the cached
        # window pre-dates credit_log.csv). Fall back to the conservative 1-day default.
        window_days = 1
        basis = "could not measure marginal cost directly; defaulted to 1-day windows (conservative)"
    elif measured_cost_2day <= reference_1day_cost * 1.5:
        # Roughly flat (not ~2x the 1-day cost) -> cost does not scale with window length.
        window_days = 2
        basis = (f"measured 2-day KHND arrival cost = {measured_cost_2day} credits, close to the "
                 f"stated 1-day reference cost of {reference_1day_cost} -> treated as flat per-request "
                 f"pricing, so 2-day windows (the task's stated max) are used throughout.")
    else:
        window_days = 1
        basis = (f"measured 2-day KHND arrival cost = {measured_cost_2day} credits, materially more than "
                 f"the stated 1-day reference cost of {reference_1day_cost} ({measured_cost_2day / reference_1day_cost:.2f}x) "
                 f"-> treated as scaling with window length, so 1-day windows are used throughout.")

    decision = {
        "window_days": window_days,
        "measured_cost_2day_khnd_arrival": measured_cost_2day,
        "reference_cost_1day_klas_arrival": reference_1day_cost,
        "basis": basis,
        "decided_at_utc": utc_now_iso(),
    }
    WINDOW_DECISION_PATH.write_text(json.dumps(decision, indent=2))
    return decision


# --------------------------------------------------------------------------------- #
# STEP 2: fetch the pre-registered plan, priority order, budget-guarded
# --------------------------------------------------------------------------------- #
@dataclass
class FetchPlanResult:
    completed: list = field(default_factory=list)   # list of dicts: window_id, airport, endpoint, chunk, status
    stopped_reason: str | None = None
    raw_by_window_airport_endpoint: dict = field(default_factory=dict)  # (window_id,airport,endpoint) -> list[flight dict]
    missing_chunks: list = field(default_factory=list)  # chunks not found in cache (cache-only rebuild path only)


def run_fetch_plan(token_mgr: TokenManager, ledger: CreditLedger, window_days: int,
                    dry_run: bool = False) -> FetchPlanResult:
    result = FetchPlanResult()
    try:
        for window_id, start_date, end_date_inclusive in ALL_WINDOWS:
            for airport in AIRPORTS:
                for endpoint in ENDPOINTS:
                    key = (window_id, airport, endpoint)
                    bucket = result.raw_by_window_airport_endpoint.setdefault(key, [])
                    for chunk_start, chunk_end in chunk_date_range(start_date, end_date_inclusive, window_days):
                        data, status = fetch_window(endpoint, airport, chunk_start, chunk_end,
                                                     token_mgr, ledger, est_cost=35, dry_run=dry_run)
                        bucket.extend(data)
                        result.completed.append({
                            "window_id": window_id, "airport": airport, "endpoint": endpoint,
                            "chunk_start": chunk_start.isoformat(), "chunk_end": chunk_end.isoformat(),
                            "status": status, "n_rows": len(data),
                        })
    except StopBudget as e:
        result.stopped_reason = str(e)
    return result


def run_fetch_plan_from_cache(window_days: int) -> FetchPlanResult:
    """
    The --rebuild-visits-only path: rebuilds the fetch-plan result ENTIRELY from the
    on-disk JSON cache, with NO network capability whatsoever -- this function never
    constructs a TokenManager and never references `requests`, so it is impossible for it
    to make an HTTP call, let alone spend a credit. This is the only path safe to run
    while the account has no credit budget left (see the ABSOLUTE RULE in this module's
    docstring).

    Any (window, airport, endpoint) chunk that is NOT already cached is simply SKIPPED and
    recorded in result.missing_chunks (also logged per-chunk in result.completed with
    status "missing_cache") rather than fetched or treated as an error. The one known gap
    at the time of writing is departure_KVGT_2024-07-16_2024-07-17 (this job's own budget
    floor was hit before that single chunk could be fetched; see
    src/step0n2_opensky_extra_fetch.py's docstring), which also overlaps the suspected
    OpenSky receiver gap at KHND/KVGT on 2024-07-16..17 that compute_daily_coverage()
    below flags independently from actual record counts.
    """
    result = FetchPlanResult()
    for window_id, start_date, end_date_inclusive in ALL_WINDOWS:
        for airport in AIRPORTS:
            for endpoint in ENDPOINTS:
                key = (window_id, airport, endpoint)
                bucket = result.raw_by_window_airport_endpoint.setdefault(key, [])
                for chunk_start, chunk_end in chunk_date_range(start_date, end_date_inclusive, window_days):
                    cpath = cache_path(endpoint, airport, chunk_start, chunk_end)
                    chunk_info = {
                        "window_id": window_id, "airport": airport, "endpoint": endpoint,
                        "chunk_start": chunk_start.isoformat(), "chunk_end": chunk_end.isoformat(),
                    }
                    if cpath.exists():
                        data = json.loads(cpath.read_text())
                        bucket.extend(data)
                        result.completed.append({**chunk_info, "status": "cached", "n_rows": len(data)})
                    else:
                        result.missing_chunks.append(dict(chunk_info))
                        result.completed.append({**chunk_info, "status": "missing_cache", "n_rows": 0})
    return result


# --------------------------------------------------------------------------------- #
# Free reference data: OpenSky aircraft database + OurAirports coordinates
# --------------------------------------------------------------------------------- #
def ensure_aircraft_database(allow_network: bool = True) -> Path:
    if AIRCRAFT_DB_PATH.exists():
        return AIRCRAFT_DB_PATH
    if not allow_network:
        raise RuntimeError(
            f"{AIRCRAFT_DB_PATH} is not cached and allow_network=False (--rebuild-visits-only "
            "makes zero network calls by design); fetch it with a normal run first."
        )
    url = "https://opensky-network.org/datasets/metadata/aircraftDatabase.csv"
    AIRCRAFT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(AIRCRAFT_DB_PATH, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    return AIRCRAFT_DB_PATH


def load_aircraft_lookup(icao24_set: set[str], allow_network: bool = True) -> pd.DataFrame:
    """Chunk-read the (large) aircraft DB CSV and keep only icao24s we actually saw."""
    path = ensure_aircraft_database(allow_network=allow_network)
    keep_cols = ["icao24", "registration", "manufacturername", "model", "typecode",
                 "operator", "operatorcallsign", "owner"]
    frames = []
    for chunk in pd.read_csv(path, usecols=lambda c: c in keep_cols, dtype=str,
                              chunksize=200_000, keep_default_na=False, na_values=[""]):
        chunk["icao24"] = chunk["icao24"].str.lower().str.strip()
        hit = chunk[chunk["icao24"].isin(icao24_set)]
        if len(hit):
            frames.append(hit)
    if frames:
        out = pd.concat(frames, ignore_index=True).drop_duplicates(subset="icao24", keep="first")
    else:
        out = pd.DataFrame(columns=keep_cols)
    for c in keep_cols:
        if c not in out.columns:
            out[c] = pd.NA
    return out.set_index("icao24")


def load_faa_registry_lookup(icao24_set: set[str]) -> pd.DataFrame:
    """
    Optional enrichment, only used if data/ref/faa_registry.csv exists (it is NOT
    downloaded by this script - the task says "join ... if it exists"). Keyed on
    mode_s_code_hex, which is the FAA's hex transponder code == OpenSky's icao24 for
    US-registered aircraft. Used as a fallback for ownOp (registrant_name) when the
    OpenSky aircraft database has neither operator nor owner, and exposed as two extra
    columns (faa_type_registrant, faa_registrant_name) for the casino-plane weak-
    supervision work in notes/ANALYSIS_PLAN.md (registrant type individual/LLC/corp/govt
    is one of its labeling-function inputs).
    """
    cols = ["mode_s_code_hex", "type_registrant", "registrant_name"]
    if not FAA_REGISTRY_PATH.exists():
        return pd.DataFrame(columns=cols).set_index("mode_s_code_hex")
    df = pd.read_csv(FAA_REGISTRY_PATH, usecols=lambda c: c in cols, dtype=str, keep_default_na=False, na_values=[""])
    df["mode_s_code_hex"] = df["mode_s_code_hex"].str.lower().str.strip()
    df = df[df["mode_s_code_hex"].isin(icao24_set)].drop_duplicates(subset="mode_s_code_hex", keep="first")
    for c in cols:
        if c not in df.columns:
            df[c] = pd.NA
    return df.set_index("mode_s_code_hex")


def ensure_ourairports(allow_network: bool = True) -> Path:
    if OURAIRPORTS_PATH.exists():
        return OURAIRPORTS_PATH
    if not allow_network:
        raise RuntimeError(
            f"{OURAIRPORTS_PATH} is not cached and allow_network=False (--rebuild-visits-only "
            "makes zero network calls by design); fetch it with a normal run first."
        )
    url = "https://davidmegginson.github.io/ourairports-data/airports.csv"
    OURAIRPORTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    OURAIRPORTS_PATH.write_bytes(resp.content)
    return OURAIRPORTS_PATH


def load_airport_coords(allow_network: bool = True) -> dict:
    """
    Load ICAO ident -> (lat, lon) from data/ref/airports.csv (OurAirports schema).
    The sibling ADS-B job (src/step0j_adsb_visits.py) writes its own trimmed copy of
    OurAirports to this same path with columns [ident, iata, type, name, lat, lon,
    iso_country, municipality]; the canonical OurAirports download instead uses
    [ident, ..., latitude_deg, longitude_deg, ...]. Support both so that whichever one
    got there first (this job never overwrites an existing data/ref/airports.csv) works.
    """
    path = ensure_ourairports(allow_network=allow_network)
    header = pd.read_csv(path, nrows=0).columns
    if "latitude_deg" in header and "longitude_deg" in header:
        lat_col, lon_col = "latitude_deg", "longitude_deg"
    elif "lat" in header and "lon" in header:
        lat_col, lon_col = "lat", "lon"
    else:
        raise ValueError(f"{path} has neither (latitude_deg, longitude_deg) nor (lat, lon) columns; "
                          f"found: {list(header)}")
    df = pd.read_csv(path, usecols=["ident", lat_col, lon_col], dtype={"ident": str})
    df = df.dropna(subset=[lat_col, lon_col])
    return {row.ident: (getattr(row, lat_col), getattr(row, lon_col)) for row in df.itertuples()}


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlambda / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


# --------------------------------------------------------------------------------- #
# Visit construction: arrival -> next departure matching per icao24 per airport/window
# --------------------------------------------------------------------------------- #
def flights_to_frames(raw_arrivals: list, raw_departures: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    arr_rows = []
    for f in raw_arrivals:
        if f.get("lastSeen") is None or f.get("icao24") is None:
            continue
        arr_rows.append({
            "icao24": f["icao24"].lower(),
            "arr_time_utc": datetime.fromtimestamp(f["lastSeen"], tz=timezone.utc),
            "origin_airport": f.get("estDepartureAirport"),
            "origin_horiz_dist_m": f.get("estDepartureAirportHorizDistance"),
            "origin_vert_dist_m": f.get("estDepartureAirportVertDistance"),
            "arr_horiz_dist_m": f.get("estArrivalAirportHorizDistance"),
            "arr_vert_dist_m": f.get("estArrivalAirportVertDistance"),
            "callsign": (f.get("callsign") or "").strip(),
        })
    dep_rows = []
    for f in raw_departures:
        if f.get("firstSeen") is None or f.get("icao24") is None:
            continue
        dep_rows.append({
            "icao24": f["icao24"].lower(),
            "dep_time_utc": datetime.fromtimestamp(f["firstSeen"], tz=timezone.utc),
            "dest_airport": f.get("estArrivalAirport"),
            "dep_horiz_dist_m": f.get("estDepartureAirportHorizDistance"),
            "dep_vert_dist_m": f.get("estDepartureAirportVertDistance"),
            "callsign": (f.get("callsign") or "").strip(),
        })
    arr_df = pd.DataFrame(arr_rows)
    dep_df = pd.DataFrame(dep_rows)
    return arr_df, dep_df


def _matched_row(icao, airport, window_id, a, d) -> dict:
    """One arrival immediately followed by one departure (same icao24): dwell is known."""
    dwell_hours = (d.dep_time_utc - a.arr_time_utc).total_seconds() / 3600.0
    return {
        "icao24": icao, "airport": airport, "window_id": window_id,
        "arr_time_utc": a.arr_time_utc, "dep_time_utc": d.dep_time_utc,
        "dwell_hours": dwell_hours, "censored_left": False, "censored_right": False,
        "origin_airport": a.origin_airport, "dest_airport": d.dest_airport,
        "origin_horiz_dist_m": a.origin_horiz_dist_m, "origin_vert_dist_m": a.origin_vert_dist_m,
        "arr_horiz_dist_m": a.arr_horiz_dist_m, "arr_vert_dist_m": a.arr_vert_dist_m,
        "dep_horiz_dist_m": d.dep_horiz_dist_m, "dep_vert_dist_m": d.dep_vert_dist_m,
        "flight_callsign": a.callsign or d.callsign,
        "match_status": "matched",
    }


def _right_censored_row(icao, airport, window_id, a, match_status: str) -> dict:
    """An arrival with no departure paired to it (dep/dwell unknown). match_status says
    WHY: 'missing_departure' (another arrival of the same aircraft followed, so a
    departure must have happened but OpenSky never reported it - a missing-EVENT gap) or
    'window_end' (nothing at all follows it in this fetch window - genuine right-censoring
    by the window boundary)."""
    return {
        "icao24": icao, "airport": airport, "window_id": window_id,
        "arr_time_utc": a.arr_time_utc, "dep_time_utc": None,
        "dwell_hours": None, "censored_left": False, "censored_right": True,
        "origin_airport": a.origin_airport, "dest_airport": None,
        "origin_horiz_dist_m": a.origin_horiz_dist_m, "origin_vert_dist_m": a.origin_vert_dist_m,
        "arr_horiz_dist_m": a.arr_horiz_dist_m, "arr_vert_dist_m": a.arr_vert_dist_m,
        "dep_horiz_dist_m": None, "dep_vert_dist_m": None,
        "flight_callsign": a.callsign,
        "match_status": match_status,
    }


def _left_censored_row(icao, airport, window_id, d, match_status: str) -> dict:
    """A departure with no arrival paired to it (arr/dwell unknown). match_status says
    WHY: 'missing_arrival' (another departure of the same aircraft came right before it,
    with no arrival in between - an arrival event must have happened but was never
    reported - a missing-EVENT gap) or 'window_start' (this is the very first event seen
    for this aircraft at this airport in the whole fetch window - genuine left-censoring:
    it was presumably already parked when the window opened)."""
    return {
        "icao24": icao, "airport": airport, "window_id": window_id,
        "arr_time_utc": None, "dep_time_utc": d.dep_time_utc,
        "dwell_hours": None, "censored_left": True, "censored_right": False,
        "origin_airport": None, "dest_airport": d.dest_airport,
        "origin_horiz_dist_m": None, "origin_vert_dist_m": None,
        "arr_horiz_dist_m": None, "arr_vert_dist_m": None,
        "dep_horiz_dist_m": d.dep_horiz_dist_m, "dep_vert_dist_m": d.dep_vert_dist_m,
        "flight_callsign": d.callsign,
        "match_status": match_status,
    }


def match_visits_for_group(arr_df: pd.DataFrame, dep_df: pd.DataFrame, airport: str,
                            window_id: str) -> list[dict]:
    """
    For each aircraft (icao24), merge its arrivals and departures at this airport/window
    into ONE time-ordered event sequence and walk it in order, pairing an arrival only
    with a departure that is the IMMEDIATELY NEXT event for that same aircraft.

    BUG THIS REPLACES: the previous version paired each arrival with the first *unused*
    departure anywhere later in the window, without checking whether the same aircraft
    arrived again before that departure. Given arrivals A1 < A2 and a single departure D1
    with A1 < A2 < D1 (A1's own departure was never observed), the old code matched
    A1 -> D1, giving a "dwell" that silently spans all of A2's separate visit, while A2
    was wrongly left as a plain right-censored arrival. It could also produce CROSSED
    pairs: A0 < A1 < D1 < D2 matched as A0-D1 / A1-D2 instead of the correct A0-(gap),
    A1-D1, (gap)-D2. See tests/test_opensky_visits.py::
    test_matched_visits_do_not_span_other_events.

    Walking the merged sequence in order fixes this: an arrival can only ever be matched
    to the very next event, so a matched visit can never contain another arrival or
    departure of the same aircraft in between. Un-paired events are still kept (as
    censored_left / censored_right, exactly as before) but are now split into four
    sub-cases via the new `match_status` column so a genuine window-edge truncation
    (window_start / window_end) is never confused with a missing-event data gap
    (missing_arrival / missing_departure):
      matched            - arrival immediately followed by a departure; dwell known.
      missing_departure  - arrival immediately followed by ANOTHER arrival (no departure
                            in between): a departure must have happened but wasn't
                            reported. censored_right=True.
      window_end         - the LAST event for this aircraft in the whole window is an
                            unmatched arrival (nothing follows it at all): real
                            right-censoring by the window boundary. censored_right=True.
      missing_arrival    - departure immediately preceded by ANOTHER departure (no
                            arrival in between): an arrival must have happened but wasn't
                            reported. censored_left=True.
      window_start       - the FIRST event for this aircraft in the whole window is an
                            unmatched departure: real left-censoring by the window
                            boundary. censored_left=True.
    """
    visits = []
    icaos = set(arr_df["icao24"]).union(set(dep_df["icao24"])) if len(arr_df) or len(dep_df) else set()
    # Deterministic iteration order (output row order should not depend on Python's
    # per-process set/hash ordering), even though the final CSV is also explicitly
    # re-sorted by finalize_visits_schema() before being written.
    for icao in sorted(icaos):
        a_sub = arr_df[arr_df["icao24"] == icao] if len(arr_df) else arr_df
        d_sub = dep_df[dep_df["icao24"] == icao] if len(dep_df) else dep_df

        # Merge into one time-ordered list. kind 0 = arrival sorts before kind 1 =
        # departure on an exact timestamp tie (arbitrary but deterministic).
        events = [(a.arr_time_utc, 0, a) for a in a_sub.itertuples()]
        events += [(d.dep_time_utc, 1, d) for d in d_sub.itertuples()]
        events.sort(key=lambda e: (e[0], e[1]))

        pending_arr = None   # most recent arrival still waiting for its departure
        for i, (_ts, kind, row) in enumerate(events):
            if kind == 0:   # arrival
                if pending_arr is not None:
                    # a new arrival showed up before the previous one's departure did
                    visits.append(_right_censored_row(icao, airport, window_id, pending_arr,
                                                        "missing_departure"))
                pending_arr = row
            else:           # departure
                if pending_arr is not None:
                    visits.append(_matched_row(icao, airport, window_id, pending_arr, row))
                    pending_arr = None
                else:
                    status = "window_start" if i == 0 else "missing_arrival"
                    visits.append(_left_censored_row(icao, airport, window_id, row, status))
        if pending_arr is not None:
            # nothing followed this arrival at all in the whole window
            visits.append(_right_censored_row(icao, airport, window_id, pending_arr, "window_end"))
    return visits


def compute_daily_coverage(fetch_result: FetchPlanResult) -> pd.DataFrame:
    """
    Per (window_id, airport_icao, date) raw record counts, used to flag low-coverage
    airport-days (STEP 2 of the task): n_arrivals / n_departures are bucketed by each raw
    record's OWN UTC calendar date (lastSeen for arrivals, firstSeen for departures) -- NOT
    by which 2-day fetch chunk it happened to come from, so a chunk's two days are split
    apart correctly. Counts are the RAW record counts (before the low-confidence-arrival
    filter in build_visits()), since coverage is about what OpenSky's receivers actually
    reported that day, not about this script's own confidence filtering.

    Every calendar date in every window's span gets a row (even one with zero records at
    all, e.g. a chunk that was never fetched -- see run_fetch_plan_from_cache()'s
    missing_chunks), because an all-zero day IS a coverage gap, not an absence of
    something to flag.

    A day is flagged `status='low_coverage'` when its TOTAL (n_arrivals + n_departures) is
    < 25% of that (window, airport)'s MEDIAN day total. Combined arrivals+departures (not
    checked separately) because that is exactly what visits.csv's own `coverage_flag`
    needs: a visit's arrival or departure date at this airport is "on a low-coverage day"
    regardless of which direction was thin.
    """
    event_rows = []
    for (window_id, airport, endpoint), records in fetch_result.raw_by_window_airport_endpoint.items():
        key_field = "lastSeen" if endpoint == "arrival" else "firstSeen"
        for f in records:
            ts = f.get(key_field)
            if ts is None:
                continue
            d = datetime.fromtimestamp(ts, tz=timezone.utc).date()
            event_rows.append((window_id, airport, d, endpoint))

    window_span = {wid: (s, e) for wid, s, e in ALL_WINDOWS}
    full_index = []
    for window_id, (s, e) in window_span.items():
        cur = s
        while cur <= e:
            for airport in AIRPORTS:
                full_index.append((window_id, airport, cur))
            cur += timedelta(days=1)
    base = pd.DataFrame(full_index, columns=["window_id", "airport", "date"])

    if event_rows:
        ev = pd.DataFrame(event_rows, columns=["window_id", "airport", "date", "endpoint"])
        counts = ev.groupby(["window_id", "airport", "date", "endpoint"]).size().unstack(fill_value=0)
        counts = counts.reindex(columns=["arrival", "departure"], fill_value=0).reset_index()
    else:
        counts = pd.DataFrame(columns=["window_id", "airport", "date", "arrival", "departure"])

    merged = base.merge(counts, on=["window_id", "airport", "date"], how="left")
    merged["arrival"] = merged["arrival"].fillna(0).astype(int)
    merged["departure"] = merged["departure"].fillna(0).astype(int)
    merged = merged.rename(columns={"arrival": "n_arrivals", "departure": "n_departures"})
    merged["day_total"] = merged["n_arrivals"] + merged["n_departures"]
    # Use transform (not groupby(...).apply(), whose handling of the grouping columns in
    # the returned frame has changed across pandas versions) so this stays robust: each
    # row gets its OWN (window_id, airport) group's median day_total alongside it.
    group_median = merged.groupby(["window_id", "airport"])["day_total"].transform("median")
    low_mask = (group_median > 0) & (merged["day_total"] < 0.25 * group_median)
    merged["status"] = "ok"
    merged.loc[low_mask, "status"] = "low_coverage"
    merged = merged.drop(columns=["day_total"])
    merged["date"] = merged["date"].apply(lambda d: d.isoformat())
    merged = merged.sort_values(["window_id", "airport", "date"], kind="mergesort").reset_index(drop=True)
    return merged[["window_id", "airport", "date", "n_arrivals", "n_departures", "status"]]


def tag_suspect_flags(visits: list[dict], airport: str, window_id: str,
                       dropped_arr_df: pd.DataFrame, frames_for_window: dict) -> None:
    """
    Mutates each visit dict in `visits` IN PLACE, adding a `suspect_flag` key (checked in
    this priority order, else ''):
      'filtered_arrival_inside'   - a low-confidence-filtered arrival (dropped by the
                                     ARR_HORIZ_DIST_MAX_M check in build_visits()) of the
                                     SAME aircraft at the SAME airport falls strictly
                                     inside this visit's [arr_time, dep_time] stay.
      'other_vegas_airport_event' - the SAME aircraft has a kept arrival or a departure at
                                     a DIFFERENT Las Vegas-area airport in this same
                                     window, strictly inside this visit's stay (OpenSky's
                                     airport-matching is itself only an estimate, so the
                                     "stay" may actually be contaminated by the aircraft
                                     having moved between Vegas-area fields).
      ''                           - neither condition holds.
    Only applied to `match_status == "matched"` rows (the task scopes this column to
    matched visits, since an un-matched row has no known stay interval to check anything
    against). `frames_for_window` is this window's {airport: {"kept_arr", "dropped_arr",
    "dep"}} dict (see build_visits()), used to look at OTHER airports' events.
    """
    for v in visits:
        if v.get("match_status") != "matched":
            v["suspect_flag"] = ""
            continue
        icao, a, d = v["icao24"], v["arr_time_utc"], v["dep_time_utc"]
        flag = ""
        if len(dropped_arr_df):
            same_ac = dropped_arr_df[dropped_arr_df["icao24"] == icao]
            if len(same_ac) and ((same_ac["arr_time_utc"] > a) & (same_ac["arr_time_utc"] < d)).any():
                flag = "filtered_arrival_inside"
        if not flag:
            for other_airport, fr in frames_for_window.items():
                if other_airport == airport:
                    continue
                ka = fr["kept_arr"]
                if len(ka):
                    sub = ka[ka["icao24"] == icao]
                    if len(sub) and ((sub["arr_time_utc"] > a) & (sub["arr_time_utc"] < d)).any():
                        flag = "other_vegas_airport_event"
                        break
                dp = fr["dep"]
                if len(dp):
                    sub = dp[dp["icao24"] == icao]
                    if len(sub) and ((sub["dep_time_utc"] > a) & (sub["dep_time_utc"] < d)).any():
                        flag = "other_vegas_airport_event"
                        break
        v["suspect_flag"] = flag


def build_visits(fetch_result: FetchPlanResult) -> tuple[pd.DataFrame, dict]:
    stats = {"dropped_low_confidence_arrivals": 0, "total_raw_arrivals": 0, "total_raw_departures": 0}
    all_visit_rows = []
    all_icaos: set[str] = set()

    # window_id -> airport -> {"kept_arr": df, "dropped_arr": df, "dep": df}. Built in one
    # pass per window BEFORE matching so that, when matching/suspect-tagging airport X, the
    # other two Vegas airports' frames for the SAME window are already available (needed
    # for the 'other_vegas_airport_event' suspect_flag check).
    frames_by_window: dict[str, dict[str, dict[str, pd.DataFrame]]] = {}

    for window_id, _, _ in ALL_WINDOWS:
        frames_by_window[window_id] = {}
        for airport in AIRPORTS:
            raw_arr = fetch_result.raw_by_window_airport_endpoint.get((window_id, airport, "arrival"), [])
            raw_dep = fetch_result.raw_by_window_airport_endpoint.get((window_id, airport, "departure"), [])
            stats["total_raw_arrivals"] += len(raw_arr)
            stats["total_raw_departures"] += len(raw_dep)
            arr_df, dep_df = flights_to_frames(raw_arr, raw_dep)

            if len(arr_df):
                low_conf = arr_df["arr_horiz_dist_m"].apply(
                    lambda v: v is not None and not pd.isna(v) and v > ARR_HORIZ_DIST_MAX_M)
                stats["dropped_low_confidence_arrivals"] += int(low_conf.sum())
                dropped_arr_df = arr_df[low_conf]
                kept_arr_df = arr_df[~low_conf]
            else:
                dropped_arr_df = arr_df
                kept_arr_df = arr_df

            frames_by_window[window_id][airport] = {
                "kept_arr": kept_arr_df, "dropped_arr": dropped_arr_df, "dep": dep_df,
            }
            if len(kept_arr_df) or len(dep_df):
                for icao in pd.concat([kept_arr_df["icao24"], dep_df["icao24"]]).unique():
                    all_icaos.add(icao)

    for window_id in sorted(frames_by_window):
        airports_frames = frames_by_window[window_id]
        for airport in AIRPORTS:
            fr = airports_frames[airport]
            if not len(fr["kept_arr"]) and not len(fr["dep"]):
                continue
            visits = match_visits_for_group(fr["kept_arr"], fr["dep"], airport, window_id)
            tag_suspect_flags(visits, airport, window_id, fr["dropped_arr"], airports_frames)
            all_visit_rows.extend(visits)

    visits_df = pd.DataFrame(all_visit_rows)
    return visits_df, {**stats, "all_icaos": all_icaos}


def finalize_visits_schema(visits_df: pd.DataFrame, aircraft_lookup: pd.DataFrame,
                            airport_coords: dict, faa_lookup: pd.DataFrame | None = None,
                            coverage_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Produces data/opensky/visits.csv with the core columns laid out identically to
    the sibling ADS-B sample (src/step0j_adsb_visits.py's visits.csv), so the two CSVs
    can be concatenated directly for the dwell-distribution comparison:
      icao24, registration, type_code, desc, ownOp, airport (FAA 3-letter code, e.g.
      "LAS" - same scheme as the ADS-B file), arr_time_utc, dep_time_utc,
      censored_left, censored_right, dwell_hours, origin_airport, origin_distance_km,
      dest_airport, arr_dow_local (weekday NAME, e.g. "Tuesday"), arr_hour_local
      (nullable Int64), window_id, is_touch_and_go (nullable boolean), flight_callsign
    plus columns specific to this OpenSky sample, kept per the task spec:
      airport_icao       - the original 4-letter ICAO code (e.g. "KLAS") this script
                            used for the OpenSky API/cache, since `airport` above is now
                            the FAA code to match the ADS-B file.
      match_status        - one of {matched, missing_departure, missing_arrival,
                            window_end, window_start}; see match_visits_for_group()'s
                            docstring for exactly what each means.
      origin_horiz_dist_m, origin_vert_dist_m, arr_horiz_dist_m, arr_vert_dist_m,
      dep_horiz_dist_m, dep_vert_dist_m - OpenSky's estimated (not directly observed)
                            airport-matching confidence distances ("keep the horiz/vert
                            distance columns" per the task spec).
      suspect_flag        - matched visits only: 'filtered_arrival_inside' or
                            'other_vegas_airport_event' (see tag_suspect_flags()), else
                            ''. Downstream models should drop or down-weight suspect rows.
      coverage_flag       - 'low' if this visit's arrival or departure date falls on a
                            low-coverage airport-day (see compute_daily_coverage() /
                            data/opensky/coverage.csv), else ''.
    and a trailing `source` column ('opensky') so the two files stay distinguishable
    once combined.
    """
    common_cols = ["icao24", "registration", "type_code", "desc", "ownOp", "airport",
                   "arr_time_utc", "dep_time_utc", "censored_left", "censored_right",
                   "dwell_hours", "origin_airport", "origin_distance_km", "dest_airport",
                   "arr_dow_local", "arr_hour_local", "window_id", "is_touch_and_go",
                   "flight_callsign"]
    osk_extra_cols = ["airport_icao", "match_status", "origin_horiz_dist_m",
                       "origin_vert_dist_m", "arr_horiz_dist_m", "arr_vert_dist_m",
                       "dep_horiz_dist_m", "dep_vert_dist_m", "faa_type_registrant",
                       "faa_registrant_name", "suspect_flag", "coverage_flag", "source"]
    out_cols = common_cols + osk_extra_cols
    faa_lookup = faa_lookup if faa_lookup is not None else pd.DataFrame(
        columns=["type_registrant", "registrant_name"])
    if visits_df.empty:
        return pd.DataFrame(columns=out_cols)

    df = visits_df.copy()

    def lookup(icao, col, default=None):
        if icao in aircraft_lookup.index:
            v = aircraft_lookup.loc[icao, col]
            if isinstance(v, pd.Series):
                v = v.iloc[0]
            if pd.isna(v) or v == "":
                return default
            return v
        return default

    df["registration"] = df["icao24"].apply(lambda i: lookup(i, "registration"))
    df["type_code"] = df["icao24"].apply(lambda i: lookup(i, "typecode"))
    model = df["icao24"].apply(lambda i: lookup(i, "model"))
    manuf = df["icao24"].apply(lambda i: lookup(i, "manufacturername"))
    df["desc"] = model.where(model.notna(), manuf)
    operator = df["icao24"].apply(lambda i: lookup(i, "operator"))
    owner = df["icao24"].apply(lambda i: lookup(i, "owner"))

    def faa_lookup_fn(icao, col, default=None):
        if icao in faa_lookup.index:
            v = faa_lookup.loc[icao, col]
            if isinstance(v, pd.Series):
                v = v.iloc[0]
            if pd.isna(v) or v == "":
                return default
            return v
        return default

    df["faa_type_registrant"] = df["icao24"].apply(lambda i: faa_lookup_fn(i, "type_registrant"))
    df["faa_registrant_name"] = df["icao24"].apply(lambda i: faa_lookup_fn(i, "registrant_name"))
    # ownOp preference: OpenSky operator > OpenSky owner > FAA registrant_name (fallback
    # only used when the OpenSky aircraft database had neither field for this icao24).
    own_op = operator.where(operator.notna(), owner)
    df["ownOp"] = own_op.where(own_op.notna(), df["faa_registrant_name"])

    def dist_km(row):
        orig = row["origin_airport"]
        if not orig or orig not in airport_coords or row["airport"] not in airport_coords:
            return None
        lat1, lon1 = airport_coords[orig]
        lat2, lon2 = airport_coords[row["airport"]]
        try:
            return round(haversine_km(lat1, lon1, lat2, lon2), 2)
        except (TypeError, ValueError):
            return None

    df["origin_distance_km"] = df.apply(dist_km, axis=1)

    # Keep the ICAO code (used above for the airport_coords lookup, keyed by OurAirports'
    # ICAO `ident`) in its own column, then switch `airport` itself to the FAA 3-letter
    # code so it matches the ADS-B sample's scheme. Do this AFTER dist_km() above, which
    # still needs the ICAO code to look up airport_coords.
    df["airport_icao"] = df["airport"]
    df["airport"] = df["airport_icao"].map(ICAO_TO_FAA_AIRPORT)

    def local_parts(ts):
        if ts is None or pd.isna(ts):
            return (None, None)
        local = ts.astimezone(LOCAL_TZ)
        return local.strftime("%A"), local.hour  # weekday NAME, matching step0j_adsb_visits.py

    dow_hour = df["arr_time_utc"].apply(local_parts)
    df["arr_dow_local"] = dow_hour.apply(lambda t: t[0])
    df["arr_hour_local"] = dow_hour.apply(lambda t: t[1])

    df["is_touch_and_go"] = df["dwell_hours"].apply(lambda h: None if h is None or pd.isna(h) else h * 60.0 < 10.0)
    df["dwell_hours"] = df["dwell_hours"].apply(lambda h: None if h is None or pd.isna(h) else round(float(h), 3))

    # Nullable extension dtypes, matching the ADS-B file's conventions, so an unknown
    # value is a real NA (not a silent "False"/float-NaN) when the two files are pooled.
    df["arr_hour_local"] = df["arr_hour_local"].astype("Int64")
    df["is_touch_and_go"] = df["is_touch_and_go"].astype("boolean")

    # ISO-8601 UTC strings, matching step0j_adsb_visits.py's "%Y-%m-%dT%H:%M:%SZ" format.
    def fmt_ts(ts):
        return None if ts is None or pd.isna(ts) else ts.strftime("%Y-%m-%dT%H:%M:%SZ")

    df["arr_time_utc"] = df["arr_time_utc"].apply(fmt_ts)
    df["dep_time_utc"] = df["dep_time_utc"].apply(fmt_ts)

    df["origin_airport"] = df["origin_airport"].fillna("unknown")
    df["dest_airport"] = df["dest_airport"].fillna("unknown")
    df["source"] = "opensky"

    # suspect_flag comes in already set (per-row, by tag_suspect_flags() in build_visits());
    # guard only in case a caller passes visits without it (defensive, not expected in
    # normal use).
    if "suspect_flag" not in df.columns:
        df["suspect_flag"] = ""
    df["suspect_flag"] = df["suspect_flag"].fillna("")

    # coverage_flag: 'low' if this visit's arrival or departure date is a low-coverage
    # airport-day for this airport_icao/window (see compute_daily_coverage()).
    if coverage_df is not None and len(coverage_df):
        low_set = set(zip(
            coverage_df.loc[coverage_df.status == "low_coverage", "window_id"],
            coverage_df.loc[coverage_df.status == "low_coverage", "airport"],
            coverage_df.loc[coverage_df.status == "low_coverage", "date"],
        ))
    else:
        low_set = set()

    def cov_flag(row) -> str:
        # NOTE: df.apply(..., axis=1) rebuilds each row as its own Series across ALL
        # columns, and a missing arr_time_utc/dep_time_utc (Python None in the column)
        # can come back as a float NaN in that row Series instead of None (a well-known
        # pandas quirk) -- NaN is truthy in a plain `if row[...]:` check, so this uses
        # isinstance(..., str) instead, which is correct either way.
        dates = set()
        a, d = row["arr_time_utc"], row["dep_time_utc"]
        if isinstance(a, str):
            dates.add(a[:10])
        if isinstance(d, str):
            dates.add(d[:10])
        return "low" if any((row["window_id"], row["airport_icao"], dt) in low_set for dt in dates) else ""

    df["coverage_flag"] = df.apply(cov_flag, axis=1)

    # Deterministic final ordering, independent of dict/set iteration order anywhere
    # upstream (mergesort is a stable sort, so ties are broken reproducibly too).
    df = df.sort_values(
        by=["window_id", "airport", "icao24", "arr_time_utc", "dep_time_utc"],
        na_position="last", kind="mergesort",
    ).reset_index(drop=True)

    return df[out_cols]


def load_visits(path: Path = VISITS_OUT_PATH) -> pd.DataFrame:
    """
    Read data/opensky/visits.csv back with the correct nullable dtypes, so an unknown
    value round-trips as a real missing value instead of a silent False / 0 / NaN:
      - icao24, airport, airport_icao, window_id, match_status  : plain str
      - arr_hour_local                                          : nullable Int64
      - is_touch_and_go, censored_left, censored_right          : nullable boolean
      - suspect_flag, coverage_flag                             : '' (not NaN) when empty
                                                                    -- these are meaningful
                                                                    empty-string categories,
                                                                    not missing values, but
                                                                    pandas' default CSV
                                                                    reader treats "" as NaN,
                                                                    so it is explicitly
                                                                    turned back into '' here.
    Every other column (dwell_hours, the *_time_utc strings, etc.) is left to pandas'
    ordinary type inference.
    """
    df = pd.read_csv(
        path,
        dtype={
            "icao24": str, "airport": str, "airport_icao": str, "window_id": str,
            "match_status": str, "suspect_flag": str, "coverage_flag": str,
            "arr_hour_local": "Int64", "is_touch_and_go": "boolean",
            "censored_left": "boolean", "censored_right": "boolean",
        },
    )
    for col in ("suspect_flag", "coverage_flag"):
        if col in df.columns:
            df[col] = df[col].fillna("")
    return df


# --------------------------------------------------------------------------------- #
# Validation report
# --------------------------------------------------------------------------------- #
def write_validation_report(visits_df: pd.DataFrame, stats: dict, ledger: CreditLedger,
                             window_decision: dict, fetch_result: FetchPlanResult,
                             coverage_df: pd.DataFrame | None = None) -> str:
    lines = []
    lines.append("# OpenSky visits - validation report\n")
    lines.append("(2019 P1-P3 baseline/event weeks + P4 spring-2019 baseline + P5 summer-2024 "
                  "baseline; see docs/DECISIONS.md D12)\n")
    lines.append(f"Generated: {utc_now_iso()}\n")

    lines.append("## Window-size calibration (STEP 1)\n")
    lines.append(f"- Decision: **{window_decision['window_days']}-day windows**\n")
    lines.append(f"- {window_decision.get('basis', '')}\n")

    lines.append("\n## Credits\n")
    cj = credit_summary_by_job()
    lines.append(f"- Spent by THIS job (step0n only, cumulative, all runs): "
                  f"**{cj['step0n_spend']} credits** "
                  f"(self-imposed budget: {cj['step0n_budget']})\n")
    lines.append(f"- Combined spend, this job + step0n2 (shared ledger, see 'Credits by job' "
                  f"below): **{ledger.total_spent} credits**\n")
    lines.append(f"- Last known account remaining: {ledger.last_known_remaining}\n")
    lines.append("- HONESTY NOTE: the very first row of data/raw/opensky/credit_log.csv (the "
                 "\"preflight HEAD probe\", 2019-11-14..15 KHND arrival) was BACK-FILLED BY HAND "
                 "after the fact, from the owner's memory of a diagnostic request made before "
                 "this script (and its logging code) existed - it was not captured "
                 "programmatically at request time like every other row. See "
                 "seed_preflight_probe_row() in src/step0n_opensky_visits.py. Per the owner's "
                 "instruction, the ledger file itself is left exactly as-is; this note exists so "
                 "it is read honestly rather than assumed to be a live-logged record.\n")
    if fetch_result.stopped_reason:
        lines.append(f"- **STOPPED EARLY**: {fetch_result.stopped_reason}\n")
    else:
        lines.append("- Full pre-registered plan (P1-P5) completed within budget "
                      "(or rebuilt entirely from cache; see below).\n")

    lines.append("\n### Credits by job (shared ledger split by `note` column tag)\n")
    lines.append(f"- step0n (src/step0n_opensky_visits.py, P1-P3 + any live P4/P5 fetch): "
                  f"**{cj['step0n_spend']} / {cj['step0n_budget']} credits**\n")
    lines.append(f"- step0n2 (src/step0n2_opensky_extra_fetch.py, P4/P5 extra-windows job): "
                  f"**{cj['step0n2_spend']} / {cj['step0n2_budget']} credits**\n")
    lines.append(f"- Combined spend (both jobs): **{cj['combined_spend']} credits**\n")
    lines.append(f"- Account-level reconciliation: {ACCOUNT_DAILY_BUDGET} (daily allowance) - "
                  f"{cj['last_remaining']} (last known remaining) = {ACCOUNT_DAILY_BUDGET - cj['last_remaining'] if cj['last_remaining'] is not None else '?'}"
                  f", vs {cj['combined_spend']} logged -> gap = {cj['account_gap']} credits.\n")
    lines.append("- THE '60-CREDIT FIRST CALL', DOCUMENTED HONESTLY: the ledger's very first two "
                  "real rows both re-examined the IDENTICAL KHND 2019-11-14..15 window before any "
                  "of the real P1-P5 plan was fetched - (1) the back-filled preflight HEAD probe "
                  "(30 credits, 3970->3940, see seed_preflight_probe_row()) and (2) the STEP-1 "
                  "window-size calibration GET of that same window (30 credits, 3940->3910, see "
                  "decide_window_days()). That is 60 credits spent on methodology/calibration, "
                  "not on new data - fully logged as ordinary rows, not hidden or netted out "
                  "anywhere. Separately, the reconciliation gap above is expected to be exactly "
                  "30 credits: ACCOUNT_REMAINING_BEFORE_JOB (3970) is itself a constant quoting "
                  "the task owner's own report of a 1-day reference call that took the account "
                  "from 4000->3970 BEFORE this ledger (or this script) existed, so that one "
                  "30-credit event is the sole thing never itself a logged row.\n")

    lines.append("\n## Coverage (what was actually fetched)\n")
    if fetch_result.completed:
        cov = pd.DataFrame(fetch_result.completed)
        summary = cov.groupby(["window_id", "airport", "endpoint"]).agg(
            n_chunks=("status", "size"),
            n_rows=("n_rows", "sum"),
            any_cached=("status", lambda s: (s == "cached").any()),
            any_fetched=("status", lambda s: (s == "fetched").any()),
            any_missing=("status", lambda s: (s == "missing_cache").any()),
        ).reset_index()
        lines.append(summary.to_string(index=False))
        lines.append("\n")
    else:
        lines.append("(nothing fetched)\n")

    if fetch_result.missing_chunks:
        lines.append(f"\n- **{len(fetch_result.missing_chunks)} chunk(s) never fetched / not in "
                      f"cache** (--rebuild-visits-only skips these rather than calling the API):\n")
        for c in fetch_result.missing_chunks:
            lines.append(f"    - {c['endpoint']}_{c['airport']}_{c['chunk_start']}_{c['chunk_end']}"
                          f" (window {c['window_id']})\n")

    lines.append(f"\n## Low-confidence arrival filter\n")
    lines.append(f"- Dropped {stats['dropped_low_confidence_arrivals']} of {stats['total_raw_arrivals']} "
                  f"raw arrival records for estArrivalAirportHorizDistance > {ARR_HORIZ_DIST_MAX_M} m.\n")

    lines.append("\n## Low-coverage airport-days\n")
    if coverage_df is not None and len(coverage_df):
        low = coverage_df[coverage_df["status"] == "low_coverage"]
        lines.append(f"- {len(low)} of {len(coverage_df)} airport-days flagged 'low_coverage' "
                      f"(day total < 25% of that airport's median day in the same window).\n")
        if len(low):
            lines.append(low.to_string(index=False))
            lines.append("\n")
        lines.append("- Known suspected cause: an apparent OpenSky receiver gap around KHND/KVGT "
                      "on 2024-07-16..17 (P5) - departure_KVGT_2024-07-16_2024-07-17 was never "
                      "fetched at all (see missing chunks above), and the chunks that WERE fetched "
                      "for KHND/KVGT on those same two days show unusually few records compared to "
                      "every other day in P5, consistent with a real coverage gap rather than "
                      "genuinely quiet days.\n")
    else:
        lines.append("(coverage not computed - no raw data available)\n")

    if not visits_df.empty:
        lines.append("\n## Visit counts by airport / window\n")
        counts = visits_df.groupby(["airport", "window_id"]).size().reset_index(name="n_visits")
        lines.append(counts.to_string(index=False))

        lines.append("\n\n## Censoring\n")
        lines.append(f"- censored_right total (arrival, no matched departure): "
                      f"{int(visits_df['censored_right'].sum())}\n")
        lines.append(f"- censored_left total (departure, no matched prior arrival): "
                      f"{int(visits_df['censored_left'].sum())}\n")
        lines.append("- breakdown by match_status (matching ONLY the immediately-next event "
                      "for each aircraft, so these are no longer inflated by crossed/skipped "
                      "pairs - see match_visits_for_group() docstring):\n")
        if "match_status" in visits_df.columns:
            status_counts = visits_df["match_status"].value_counts()
            for name in ["matched", "missing_departure", "window_end", "missing_arrival", "window_start"]:
                lines.append(f"    - {name}: {int(status_counts.get(name, 0))}\n")
        matched = visits_df.dropna(subset=["dwell_hours"])
        lines.append(f"- fully matched (dwell known): {len(matched)}\n")
        if len(matched):
            n_over_24h = int((matched["dwell_hours"] > 24).sum())
            lines.append(f"- matched dwells > 24h: {n_over_24h} of {len(matched)} "
                          f"({100.0 * n_over_24h / len(matched):.1f}%)\n")
            lines.append(f"- median matched dwell (all classes): {matched['dwell_hours'].median():.2f}h\n")

        lines.append("\n## Suspect flags (matched visits only)\n")
        if "suspect_flag" in visits_df.columns and len(matched):
            sflag_counts = matched["suspect_flag"].fillna("").value_counts()
            lines.append(f"- filtered_arrival_inside: {int(sflag_counts.get('filtered_arrival_inside', 0))}\n")
            lines.append(f"- other_vegas_airport_event: {int(sflag_counts.get('other_vegas_airport_event', 0))}\n")
            n_clean = int(sflag_counts.get('', 0))
            lines.append(f"- clean (no suspect flag): {n_clean} of {len(matched)}\n")
            lines.append("- Downstream models should drop or down-weight any row with a non-empty "
                          "suspect_flag (see tag_suspect_flags() docstring for exactly what each "
                          "flag means).\n")
        else:
            lines.append("(no matched visits to flag)\n")

        if "coverage_flag" in visits_df.columns:
            n_low_cov = int((visits_df["coverage_flag"] == "low").sum())
            lines.append(f"\n- {n_low_cov} of {len(visits_df)} visits fall on a low-coverage "
                          f"airport-day (coverage_flag='low'); see Low-coverage airport-days above.\n")

        lines.append("\n## Dwell-hours distribution by rough aircraft class\n")
        if len(matched):
            cls = matched["type_code"].apply(classify_aircraft)
            tmp = matched.assign(aircraft_class=cls)
            desc = tmp.groupby("aircraft_class")["dwell_hours"].describe(
                percentiles=[0.25, 0.5, 0.75]).reset_index()
            lines.append(desc.to_string(index=False))
        else:
            lines.append("(no fully matched visits yet)\n")

        if ADSB_VISITS_PATH.exists():
            lines.append("\n## Comparison with 2023-24 ADS-B.lol sample (data/adsb/visits.csv)\n")
            try:
                adsb = pd.read_csv(ADSB_VISITS_PATH)
                if "dwell_hours" in adsb.columns and "type_code" in adsb.columns and "airport" in adsb.columns:
                    # The ADS-B sample also covers five non-Vegas control airports
                    # (TEB/PBI/VNY/SDL/OPF) that this OpenSky sample does not touch at
                    # all - use ONLY its LAS/HND/VGT rows so this is a like-for-like
                    # same-airports comparison, not Vegas-vs-everywhere.
                    adsb_vegas = adsb[adsb["airport"].isin(["LAS", "HND", "VGT"])]
                    adsb_matched = adsb_vegas.dropna(subset=["dwell_hours"])
                    lines.append(f"- (using only the {len(adsb_vegas)} LAS/HND/VGT rows of "
                                 f"data/adsb/visits.csv, out of {len(adsb)} total rows across all "
                                 f"8 airports in that file)\n")
                    # Apply the SAME rough classifier to both samples (same typecode
                    # tables) for a like-for-like bizjet-vs-bizjet comparison, rather
                    # than comparing OpenSky bizjets to the ADS-B sample's all-rows mix.
                    adsb_cls = adsb_matched["type_code"].apply(classify_aircraft)
                    for cls_name in ["bizjet", "turboprop", "airline"]:
                        osk_sub = matched[matched["type_code"].apply(classify_aircraft) == cls_name]["dwell_hours"]
                        adsb_sub = adsb_matched[adsb_cls == cls_name]["dwell_hours"]
                        osk_med = osk_sub.median() if len(osk_sub) else float("nan")
                        adsb_med = adsb_sub.median() if len(adsb_sub) else float("nan")
                        lines.append(f"- {cls_name}: OpenSky-2019 n={len(osk_sub)} median={osk_med:.2f}h  |  "
                                     f"ADS-B-2023-24 n={len(adsb_sub)} median={adsb_med:.2f}h\n")
                    # Is the ADS-B sample still being built? Check its own window-coverage
                    # ledger (src/step0j_adsb_visits.py's data/adsb/_window_coverage.json)
                    # for any window with days still "missing"; fall back to the median-dwell
                    # heuristic below if that file isn't there.
                    coverage_path = ADSB_VISITS_PATH.parent / "_window_coverage.json"
                    still_building = False
                    coverage_detail = ""
                    if coverage_path.exists():
                        cov = json.loads(coverage_path.read_text())
                        missing_counts = {w: len(v.get("missing", [])) for w, v in cov.items()}
                        still_building = any(n > 0 for n in missing_counts.values())
                        if still_building:
                            coverage_detail = (" data/adsb/_window_coverage.json shows days still "
                                               f"missing per window: {missing_counts}.")
                    elif len(adsb_matched) and adsb_matched["dwell_hours"].median() < 0.5:
                        still_building = True
                        coverage_detail = (" (inferred from an overall median dwell under an hour, "
                                           "typical of a sample still dominated by partial-day "
                                           "touch-and-go coverage - no _window_coverage.json found "
                                           "to check directly).")
                    if still_building:
                        lines.append("- PROVISIONAL: data/adsb/visits.csv looks like a partial/"
                                     "early build (that sibling job is still running) - treat this "
                                     f"comparison as provisional and re-run this script once it "
                                     f"finishes.{coverage_detail}\n")
                else:
                    lines.append("- data/adsb/visits.csv exists but is missing dwell_hours/type_code/airport; skipped.\n")
            except Exception as e:
                lines.append(f"- Could not compare: {e}\n")
        else:
            lines.append("\n## Comparison with 2023-24 ADS-B.lol sample\n")
            lines.append("- data/adsb/visits.csv does not exist yet (sibling job not finished) - skipped.\n")
    else:
        lines.append("\n(no visits constructed - no data fetched yet)\n")

    lines.append("\n## Reference data used\n")
    lines.append(f"- Aircraft metadata: OpenSky aircraft database "
                  f"({'cached at ' + str(AIRCRAFT_DB_PATH) if AIRCRAFT_DB_PATH.exists() else 'not downloaded'})\n")
    lines.append(f"- Airport coordinates: OurAirports "
                  f"({'cached at ' + str(OURAIRPORTS_PATH) if OURAIRPORTS_PATH.exists() else 'not downloaded'})\n")
    lines.append(f"- FAA registry join: {'used (' + str(FAA_REGISTRY_PATH) + ')' if FAA_REGISTRY_PATH.exists() else 'NOT used - data/ref/faa_registry.csv not found'}\n")
    lines.append(f"- step0j_adsb_visits.py (sibling schema reference): "
                 f"{'found, schema cross-checked' if STEP0J_PATH.exists() else 'NOT found at script-write time - schema defined independently from the task spec'}\n")

    report = "\n".join(lines)
    VALIDATION_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    VALIDATION_OUT_PATH.write_text(report, encoding="utf-8")
    return report


# --------------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="Plan every call (dates/chunks/counts) without hitting the network or spending credits.")
    parser.add_argument("--rebuild-visits-only", action="store_true",
                        help="Rebuild data/opensky/visits.csv, data/opensky/coverage.csv and "
                             "data/opensky/validation_report.md strictly from the existing on-disk "
                             "JSON cache. Makes ZERO network calls and spends ZERO credits, even "
                             "if some chunks are missing from the cache (those are skipped and "
                             "recorded, not fetched). Use this whenever new cache files have been "
                             "added (e.g. by step0n2_opensky_extra_fetch.py's P4/P5 windows) and "
                             "the outputs just need regenerating, not re-fetching -- this is the "
                             "only mode safe to run once the account has no credit budget left.")
    args = parser.parse_args()
    if args.dry_run and args.rebuild_visits_only:
        parser.error("--dry-run and --rebuild-visits-only are mutually exclusive")

    for p in (RAW_OPENSKY, OUT_DIR, REF_DIR):
        p.mkdir(parents=True, exist_ok=True)

    if args.rebuild_visits_only:
        print("[rebuild-visits-only] cache-only mode: zero network calls, zero credits spent.")
        ledger = CreditLedger(CREDIT_LOG_PATH)   # read-only use here: only for the report's totals
        if not WINDOW_DECISION_PATH.exists():
            raise SystemExit(
                f"{WINDOW_DECISION_PATH} is missing -- cannot rebuild from cache alone without a "
                "previously-decided window size, and --rebuild-visits-only makes zero network "
                "calls by design (it will not run the STEP 1 calibration call to produce one)."
            )
        window_decision = json.loads(WINDOW_DECISION_PATH.read_text())
        print(f"[step1] window_days (from cache): {window_decision['window_days']} "
              f"({window_decision.get('basis', '')})")
        fetch_result = run_fetch_plan_from_cache(window_decision["window_days"])
    else:
        ledger = CreditLedger(CREDIT_LOG_PATH)
        seed_preflight_probe_row(ledger)
        ledger = CreditLedger(CREDIT_LOG_PATH)  # reload so the seeded row (if any) is reflected in totals

        token_mgr = TokenManager(CREDENTIALS_PATH)

        _cj = credit_summary_by_job()
        print(f"[credits] this job (step0n) cumulative spend so far: "
              f"{_cj['step0n_spend']} / {_cj['step0n_budget']}; "
              f"combined (step0n + step0n2) spend: {ledger.total_spent}; "
              f"last known account remaining: {ledger.last_known_remaining}")

        window_decision = decide_window_days(token_mgr, ledger, dry_run=args.dry_run)
        print(f"[step1] window_days decision: {window_decision['window_days']} "
              f"({window_decision.get('basis', '')})")

        fetch_result = run_fetch_plan(token_mgr, ledger, window_decision["window_days"], dry_run=args.dry_run)

    if fetch_result.stopped_reason:
        print(f"[step2] STOPPED: {fetch_result.stopped_reason}")
    else:
        print("[step2] pre-registered plan completed within budget (or fully resolved from cache).")

    n_chunks = len(fetch_result.completed)
    n_fetched = sum(1 for c in fetch_result.completed if c["status"] == "fetched")
    n_cached = sum(1 for c in fetch_result.completed if c["status"] == "cached")
    n_missing = sum(1 for c in fetch_result.completed if c["status"] == "missing_cache")
    print(f"[step2] {n_chunks} chunk-calls planned/attempted this run: {n_fetched} fetched, "
          f"{n_cached} from cache, {n_missing} missing from cache (skipped, not fetched).")
    for c in fetch_result.missing_chunks:
        print(f"[step2]   MISSING: {c['endpoint']}_{c['airport']}_{c['chunk_start']}_{c['chunk_end']}"
              f" (window {c['window_id']})")

    if args.dry_run:
        print("[dry-run] no visits built, no reference data downloaded.")
        return

    visits_raw, stats = build_visits(fetch_result)
    print(f"[visits] {len(visits_raw)} raw visit rows from {len(stats['all_icaos'])} distinct icao24s; "
          f"dropped {stats['dropped_low_confidence_arrivals']} low-confidence arrivals "
          f"(of {stats['total_raw_arrivals']}).")

    coverage_df = compute_daily_coverage(fetch_result)
    COVERAGE_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    coverage_df.to_csv(COVERAGE_OUT_PATH, index=False)
    n_low_cov = int((coverage_df["status"] == "low_coverage").sum()) if len(coverage_df) else 0
    print(f"[output] wrote {len(coverage_df)} airport-day rows to {COVERAGE_OUT_PATH} "
          f"({n_low_cov} flagged low_coverage)")

    allow_network = not args.rebuild_visits_only
    aircraft_lookup = (load_aircraft_lookup(stats["all_icaos"], allow_network=allow_network)
                       if stats["all_icaos"] else pd.DataFrame())
    faa_lookup = (load_faa_registry_lookup(stats["all_icaos"])
                 if stats["all_icaos"] else pd.DataFrame())
    airport_coords = load_airport_coords(allow_network=allow_network)

    visits_final = finalize_visits_schema(visits_raw, aircraft_lookup, airport_coords, faa_lookup,
                                           coverage_df=coverage_df)
    VISITS_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    visits_final.to_csv(VISITS_OUT_PATH, index=False)
    print(f"[output] wrote {len(visits_final)} rows to {VISITS_OUT_PATH}")

    report = write_validation_report(visits_final, stats, ledger, window_decision, fetch_result,
                                      coverage_df=coverage_df)
    print(f"[output] wrote validation report to {VALIDATION_OUT_PATH}")
    print("\n" + report)


if __name__ == "__main__":
    main()
