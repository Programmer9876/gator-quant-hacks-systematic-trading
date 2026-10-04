"""
step0n2_opensky_extra_fetch.py
================================
Adds TWO extra one-week-ish OpenSky ground-truth windows that were missing from the
original 5-week sample (step0n_opensky_visits.py's P1/P2/P3 in 2019, plus the ADS-B
archive's 2 event weeks in 2024): a spring 2019 baseline week and a summer 2024
baseline week. Those original 5 weeks were event-heavy (CES, Super Bowl/CNY, F1 GP)
with no spring/summer baseline at all, so the per-plane classifier's ground truth was
not scattered across the year. This script fixes that (see docs/DECISIONS.md D12).

    P4_apr2019_baseline: 2019-04-24 .. 2019-05-01  (spring 2019 baseline)
    P5_jul2024_baseline: 2024-07-10 .. 2024-07-17  (summer 2024 baseline)

This is a SEPARATE, SMALL script on purpose: src/step0n_opensky_visits.py (the P1-P3
builder) is being edited by someone else right now, so this file does not import from
it or touch it or its data/opensky/ output. It only:
  - reads the SAME OAuth2 credentials (credentials.json) to fetch from the OpenSky API,
  - appends rows to the SAME shared ledger (data/raw/opensky/credit_log.csv, same 10
    columns, so the one ledger stays a complete record of every call on the account),
  - writes new cache files into data/raw/opensky/ using the EXACT SAME naming scheme
    and 2-day UTC chunking convention as step0n_opensky_visits.py, so that script (or a
    later rebuild of it) can pick these up as just two more pre-registered windows.
  - writes data/raw/opensky/_extra_windows.json describing P4/P5 so the visits builder
    can add them to its own window list later.

It does NOT build visits.csv itself -- that stays step0n_opensky_visits.py's job.

BUDGET (this job's own, separate from step0n_opensky_visits.py's 2500-credit budget)
--------------------------------------------------------------------------------------
Owner-approved for THIS job only: at most 1,440 of today's leftover OpenSky credits
(account had 1,750 remaining when this job started). Each call is a flat 30 credits
(measured already in data/raw/opensky/_window_size_decision.json). Two windows x 3
airports (KLAS, KHND, KVGT) x 2 endpoints (arrival, departure) x 4 two-day chunks each
= 48 calls = 1,440 credits if every single call has to be made (fewer, or free, if some
chunks are already cached).

Hard stop conditions, checked BEFORE every single call:
  - this job's own cumulative spend (summed from credit_log.csv rows tagged with this
    job's note, so it is correct across re-runs) would exceed 1,440 credits, or
  - the ACCOUNT's last known X-Rate-Limit-Remaining (read fresh from the shared
    credit_log.csv, which step0n_opensky_visits.py also writes to) is below 330, or
  - any call comes back HTTP 429 or 403 (stops immediately, no retry).
Every raw response is cached to disk first, so a chunk already fetched (by this script
or by a prior run of it) is never re-requested -- re-running after a stop just resumes.

CREDENTIAL HANDLING: credentials.json (clientId/clientSecret) is read only to get a
bearer token. The secret and the token are never printed, logged, or cached.

Run with:  python -m src.step0n2_opensky_extra_fetch [--dry-run]
(run from the project root so the `src` package import works).
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests

# --------------------------------------------------------------------------------- #
# Paths & constants (kept in sync BY HAND with step0n_opensky_visits.py's naming /
# chunking conventions -- see that file's own docstring for why this script copies
# rather than imports: it is being edited by someone else right now).
# --------------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[1]
RAW_OPENSKY = ROOT / "data" / "raw" / "opensky"
CREDENTIALS_PATH = ROOT / "credentials.json"
CREDIT_LOG_PATH = RAW_OPENSKY / "credit_log.csv"
WINDOW_DECISION_PATH = RAW_OPENSKY / "_window_size_decision.json"
EXTRA_WINDOWS_PATH = RAW_OPENSKY / "_extra_windows.json"

TOKEN_URL = "https://auth.opensky-network.org/auth/realms/opensky-network/protocol/openid-connect/token"
API_BASE = "https://opensky-network.org/api"

AIRPORTS = ["KLAS", "KHND", "KVGT"]
ENDPOINTS = ["arrival", "departure"]
WINDOW_DAYS = 2  # same 2-day chunking step0n_opensky_visits.py settled on (flat per-call cost)

# This job's own rules (separate from, and much tighter than, step0n's 2500/1500):
JOB_CREDIT_BUDGET = 1440          # owner-approved cap for THIS job, lifetime (all re-runs)
MIN_ACCOUNT_REMAINING = 330       # stop before any call if the account is already below this
EST_COST_PER_CALL = 30            # flat per-call cost, as measured in _window_size_decision.json
JOB_NOTE_TAG = "step0n2_extra P4/P5 scatter-across-seasons fetch (owner-approved 2026-10-03)"

# Pre-registered, priority order: (window_id, start_date, end_date_inclusive, purpose).
EXTRA_WINDOWS = [
    ("P4_apr2019_baseline", date(2019, 4, 24), date(2019, 5, 1), "spring 2019 baseline"),
    ("P5_jul2024_baseline", date(2024, 7, 10), date(2024, 7, 17), "summer 2024 baseline"),
]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def epoch_bounds(start_date: date, end_date_inclusive: date) -> tuple[int, int]:
    """UTC-midnight [begin, end) epoch-second bounds for an inclusive calendar-date range.
    Same convention as step0n_opensky_visits.py: end_date_inclusive's whole day is included."""
    begin_dt = datetime(start_date.year, start_date.month, start_date.day, tzinfo=timezone.utc)
    end_dt = datetime(end_date_inclusive.year, end_date_inclusive.month, end_date_inclusive.day,
                       tzinfo=timezone.utc) + timedelta(days=1)
    return int(begin_dt.timestamp()), int(end_dt.timestamp())


def chunk_date_range(start_date: date, end_date_inclusive: date, window_days: int):
    """Yield (chunk_start, chunk_end_inclusive) 2-day chunks covering the full range.
    Identical logic to step0n_opensky_visits.py's chunk_date_range()."""
    cur = start_date
    while cur <= end_date_inclusive:
        chunk_end = min(cur + timedelta(days=window_days - 1), end_date_inclusive)
        yield cur, chunk_end
        cur = chunk_end + timedelta(days=1)


def cache_path(endpoint: str, airport: str, start_date: date, end_date_inclusive: date) -> Path:
    """EXACT same naming scheme as step0n_opensky_visits.py's cache_path(), so these
    files drop into data/raw/opensky/ looking just like P1-P3's own cache files
    (e.g. arrival_KHND_2019-11-14_2019-11-15.json)."""
    return RAW_OPENSKY / f"{endpoint}_{airport}_{start_date.isoformat()}_{end_date_inclusive.isoformat()}.json"


class StopBudget(Exception):
    """Raised to unwind out of the fetch loop the moment a stop condition is hit."""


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
            data={"grant_type": "client_credentials", "client_id": client_id, "client_secret": client_secret},
            timeout=30,
        )
        resp.raise_for_status()
        tok = resp.json()
        self._token = tok["access_token"]
        self._expiry_epoch = now + float(tok.get("expires_in", 1800))
        return self._token


# --------------------------------------------------------------------------------- #
# Shared credit ledger (data/raw/opensky/credit_log.csv) -- same 10 columns as
# step0n_opensky_visits.py's CreditLedger writes, so the one file stays one honest,
# shared record of every call made against the account by either script.
# --------------------------------------------------------------------------------- #
LEDGER_FIELDS = ["utc_time", "endpoint", "airport", "begin", "end", "status", "n_rows",
                  "remaining_after", "cost", "note"]


class SharedLedger:
    def __init__(self, path: Path, job_note_tag: str):
        self.path = path
        self.job_note_tag = job_note_tag
        self.account_last_remaining: int | None = None   # latest remaining_after, ANY row in the file
        self.job_total_spent = 0                          # cumulative spend, ONLY rows tagged for this job

    def reload(self):
        """Re-read the whole shared file fresh. Called before every call, in case the
        other OpenSky job is appending to it at the same time."""
        self.account_last_remaining = None
        self.job_total_spent = 0
        if not self.path.exists():
            return
        with open(self.path, newline="") as f:
            for row in csv.DictReader(f):
                rem = row.get("remaining_after")
                if rem not in (None, "", "None"):
                    try:
                        self.account_last_remaining = int(float(rem))
                    except ValueError:
                        pass
                if row.get("note", "").startswith(self.job_note_tag):
                    cost = row.get("cost")
                    if cost not in (None, "", "None"):
                        try:
                            self.job_total_spent += int(float(cost))
                        except ValueError:
                            pass

    def append(self, *, endpoint: str, airport: str, begin: str, end: str, status,
               n_rows: int, remaining_after: int | None, note: str) -> int | None:
        cost = None
        if remaining_after is not None and self.account_last_remaining is not None:
            cost = self.account_last_remaining - remaining_after
        is_new = not self.path.exists()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=LEDGER_FIELDS)
            if is_new:
                w.writeheader()
            w.writerow({
                "utc_time": utc_now_iso(), "endpoint": endpoint, "airport": airport,
                "begin": begin, "end": end, "status": status, "n_rows": n_rows,
                "remaining_after": remaining_after, "cost": cost, "note": note,
            })
        if remaining_after is not None:
            self.account_last_remaining = remaining_after
        if cost and cost > 0:
            self.job_total_spent += cost
        return cost

    def can_afford(self, estimated_cost: int) -> tuple[bool, str]:
        if self.job_total_spent + estimated_cost > JOB_CREDIT_BUDGET:
            return False, (f"this job's own budget would be exceeded "
                            f"({self.job_total_spent} + {estimated_cost} > {JOB_CREDIT_BUDGET})")
        if self.account_last_remaining is not None and self.account_last_remaining < MIN_ACCOUNT_REMAINING:
            return False, (f"account remaining already below floor "
                            f"({self.account_last_remaining} < {MIN_ACCOUNT_REMAINING})")
        return True, ""


# --------------------------------------------------------------------------------- #
# Fetch one 2-day chunk (cached on disk; never re-requested once cached)
# --------------------------------------------------------------------------------- #
def fetch_chunk(endpoint: str, airport: str, start_date: date, end_date_inclusive: date,
                 token_mgr: TokenManager, ledger: SharedLedger, dry_run: bool) -> str:
    """Returns a status label in {"cached", "fetched", "dry_run"}. Raises StopBudget to
    halt the whole job (after logging, for a real error response)."""
    cpath = cache_path(endpoint, airport, start_date, end_date_inclusive)
    if cpath.exists():
        return "cached"

    ledger.reload()  # fresh view of the shared ledger before spending anything
    ok, reason = ledger.can_afford(EST_COST_PER_CALL)
    if not ok:
        raise StopBudget(reason)

    if dry_run:
        return "dry_run"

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

    if resp.status_code in (429, 403):
        ledger.append(endpoint=endpoint, airport=airport, begin=start_date.isoformat(),
                       end=end_date_inclusive.isoformat(), status=resp.status_code, n_rows=0,
                       remaining_after=remaining_after,
                       note=f"{JOB_NOTE_TAG} -- HTTP {resp.status_code}, stopping immediately per policy")
        raise StopBudget(f"received HTTP {resp.status_code} from OpenSky")

    if resp.status_code != 200:
        ledger.append(endpoint=endpoint, airport=airport, begin=start_date.isoformat(),
                       end=end_date_inclusive.isoformat(), status=resp.status_code, n_rows=0,
                       remaining_after=remaining_after,
                       note=f"{JOB_NOTE_TAG} -- error body: {resp.text[:200]!r}")
        return "fetched"  # logged as an empty result, not a hard stop

    data = resp.json()
    if data is None:
        data = []
    cpath.parent.mkdir(parents=True, exist_ok=True)
    cpath.write_text(json.dumps(data))

    ledger.append(endpoint=endpoint, airport=airport, begin=start_date.isoformat(),
                  end=end_date_inclusive.isoformat(), status=200, n_rows=len(data),
                  remaining_after=remaining_after, note=JOB_NOTE_TAG)

    if remaining_after is not None and remaining_after < MIN_ACCOUNT_REMAINING:
        raise StopBudget(f"remaining_after={remaining_after} < floor {MIN_ACCOUNT_REMAINING}; "
                          f"this chunk's data was still fetched and cached.")
    return "fetched"


# --------------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------------- #
@dataclass
class RunResult:
    completed: list = field(default_factory=list)
    stopped_reason: str | None = None


def run_fetch_plan(token_mgr: TokenManager, ledger: SharedLedger, dry_run: bool) -> RunResult:
    result = RunResult()
    try:
        for window_id, start_date, end_date_inclusive, purpose in EXTRA_WINDOWS:
            for airport in AIRPORTS:
                for endpoint in ENDPOINTS:
                    for chunk_start, chunk_end in chunk_date_range(start_date, end_date_inclusive, WINDOW_DAYS):
                        status = fetch_chunk(endpoint, airport, chunk_start, chunk_end,
                                              token_mgr, ledger, dry_run)
                        result.completed.append({
                            "window_id": window_id, "airport": airport, "endpoint": endpoint,
                            "chunk_start": chunk_start.isoformat(), "chunk_end": chunk_end.isoformat(),
                            "status": status,
                        })
    except StopBudget as e:
        result.stopped_reason = str(e)
    return result


def coverage_status() -> dict:
    """Which of the 48 (window, airport, endpoint, chunk) cache files actually exist on
    disk right now, so _extra_windows.json always reflects the true, current coverage
    (even across partial/interrupted runs) rather than just this one run's outcome."""
    missing = []
    total = 0
    for window_id, start_date, end_date_inclusive, _purpose in EXTRA_WINDOWS:
        for airport in AIRPORTS:
            for endpoint in ENDPOINTS:
                for chunk_start, chunk_end in chunk_date_range(start_date, end_date_inclusive, WINDOW_DAYS):
                    total += 1
                    if not cache_path(endpoint, airport, chunk_start, chunk_end).exists():
                        missing.append({
                            "window_id": window_id, "airport": airport, "endpoint": endpoint,
                            "chunk_start": chunk_start.isoformat(), "chunk_end": chunk_end.isoformat(),
                        })
    return {"total_chunks": total, "chunks_present": total - len(missing), "missing_chunks": missing}


def write_extra_windows_file():
    """Describes P4/P5 so the visits builder (step0n_opensky_visits.py, or whoever
    rebuilds it) can add them to its own PRIORITY_WINDOWS list later. This file is
    written regardless of how far the fetch got, so the intent is on record either way.
    Includes a live coverage status so a partial run (budget/floor stop) is visible
    without having to cross-reference credit_log.csv or the cache directory by hand."""
    cov = coverage_status()
    payload = {
        "purpose": ("scatter per-plane ground-truth weeks across seasons: the original 5 weeks "
                    "(2019 Nov/CES/Sep + 2024 Feb Super Bowl-CNY + 2024 Nov F1 GP) were event-heavy "
                    "with no spring/summer baseline -- see docs/DECISIONS.md D12"),
        "owner_approved": "2026-10-03",
        "windows": [
            {"window_id": wid, "start": start.isoformat(), "end": end.isoformat(), "purpose": purpose}
            for wid, start, end, purpose in EXTRA_WINDOWS
        ],
        "airports": AIRPORTS,
        "endpoints": ENDPOINTS,
        "window_days": WINDOW_DAYS,
        "cache_file_convention": "data/raw/opensky/<endpoint>_<airport_icao>_<chunk_start>_<chunk_end>.json "
                                  "(same as step0n_opensky_visits.py's P1-P3)",
        "generated_utc": utc_now_iso(),
        "note": "This file only describes the windows; data/opensky/visits.csv itself is still built "
                "exclusively by step0n_opensky_visits.py, not by this script.",
        "coverage": cov,
    }
    EXTRA_WINDOWS_PATH.write_text(json.dumps(payload, indent=2))


def main():
    # The two caps below can be raised from the command line. The owner approved more OpenSky
    # use on 2026-10-03 ~12:40 ("do we still have open sky api? if so you can use it").
    global JOB_CREDIT_BUDGET, MIN_ACCOUNT_REMAINING
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="Plan every call without hitting the network or spending credits.")
    parser.add_argument("--job-budget", type=int, default=JOB_CREDIT_BUDGET,
                        help="Lifetime credit cap for this job (default 1440).")
    parser.add_argument("--account-floor", type=int, default=MIN_ACCOUNT_REMAINING,
                        help="Stop before any call once the account is below this many credits (default 330).")
    args = parser.parse_args()
    JOB_CREDIT_BUDGET = args.job_budget
    MIN_ACCOUNT_REMAINING = args.account_floor

    RAW_OPENSKY.mkdir(parents=True, exist_ok=True)
    ledger = SharedLedger(CREDIT_LOG_PATH, JOB_NOTE_TAG)
    ledger.reload()
    token_mgr = TokenManager(CREDENTIALS_PATH)

    print(f"[start] account last known remaining: {ledger.account_last_remaining}; "
          f"this job's own cumulative spend so far: {ledger.job_total_spent} / {JOB_CREDIT_BUDGET}")

    result = run_fetch_plan(token_mgr, ledger, dry_run=args.dry_run)

    write_extra_windows_file()

    n_total = len(result.completed)
    n_fetched = sum(1 for c in result.completed if c["status"] == "fetched")
    n_cached = sum(1 for c in result.completed if c["status"] == "cached")
    n_dry = sum(1 for c in result.completed if c["status"] == "dry_run")

    ledger.reload()
    print(f"[plan] {n_total} chunk-calls planned; {n_fetched} fetched, {n_cached} already cached"
          + (f", {n_dry} dry-run" if n_dry else "") + ".")
    if result.stopped_reason:
        print(f"[STOPPED] {result.stopped_reason}")
    else:
        print("[done] both windows (P4, P5) completed within budget.")
    print(f"[end] this job's cumulative spend: {ledger.job_total_spent} / {JOB_CREDIT_BUDGET}; "
          f"account last known remaining: {ledger.account_last_remaining}")
    print(f"[output] wrote {EXTRA_WINDOWS_PATH}")


if __name__ == "__main__":
    main()
