"""
step0n3_opensky_round2.py
=========================
OpenSky "round 2" fetcher (decision D42, owner OK 2026-10-03 ~12:40: "do we still have
open sky api? if so you can use it").  Pre-registered BEFORE any of this data was fetched.

WHAT IT FETCHES (windows are UTC calendar dates, inclusive; 2-day chunks, same as step0n2)
    P6  2018-05-09 .. 2018-05-16   pre-2019 coverage check
    P7  2020-04-15 .. 2020-04-22   Nevada casinos closed
    P8  2020-06-04 .. 2020-06-11   casinos reopening
    P9  2021-11-08 .. 2021-11-15   US reopens to vaccinated international travellers
    P10 2022-08-10 .. 2022-08-17   post-COVID normal
  for KLAS, KHND, KVGT x arrivals + departures.  Flat 30 credits per call (OpenSky docs:
  a request that crosses 1-2 UTC day partitions costs 30 credits), so 24 calls = 720
  credits per window, 3,600 credits for all five.

TWO PRE-REGISTERED PLANS (each has its OWN caps, kept on the Plan object -- NOT module
globals, because step0n2's SharedLedger.can_afford() reads step0n2's own globals)
    --plan today   P7 first chunk 2020-04-15..16 (KLAS/KHND/KVGT x arrival + departure, 6
                   calls) + P8 first chunk 2020-06-04..05 (arrivals only, 3 calls).
                   9 calls = 270 credits.  Job cap 280, account floor 0.
    --plan p6_p10  every chunk of P6..P10.  Job cap 3,600, account floor 300.
                   Runs LATER, after the daily 4,000-credit quota resets.  Only --dry-run
                   it before then.
  Cached chunks are never requested again, so p6_p10 skips the 9 chunks "today" fetched.

HARD RULES (all enforced in code and covered by tests/test_opensky_round2.py)
  * Dates <= 2024-12-31 only (D20/D37): building a plan with a later date raises.
  * Before EVERY call: the plan's own lifetime spend (ledger rows carrying its note tag)
    plus 30 must stay <= its job cap, and the account balance minus 30 must stay >= its
    floor.  After every call the X-Rate-Limit-Remaining header is checked again.
  * HTTP 429 or 403 -> log the row and stop immediately.  Any other unexpected status
    (5xx, 400, ...), a network error or a missing header also stops the run (credits are
    metered, so we never keep going blind).  404 means "no flights found" (docs) and is
    logged as an empty chunk.
  * Every call is appended to the shared ledger data/raw/opensky/credit_log.csv with the
    same 10 columns step0n and step0n2 use.  Rows carry the note tag "step0n3_round2
    plan=<name>" so spend can be split by plan.
  * Cache files use EXACTLY step0n2's naming: data/raw/opensky/<endpoint>_<ICAO>_<start>_<end>.json
  * The client secret and the bearer token are never printed, logged or cached.
  * Nothing here touches data/opensky/*, data/casino_plane/*, step0n_opensky_visits.py or
    step0n2_opensky_extra_fetch.py (D42: descriptive uses only, no classifier refit).
    The windows are listed in data/raw/opensky/_round2_windows.json, NOT in
    _extra_windows.json, so the visits builder does not pick them up.

THE DAILY QUOTA RESET: the OpenSky docs say standard users get 4,000 credits "Daily" but do
not say when the day starts.  If the ledger's last balance was logged on an earlier UTC day
the script treats the balance as UNKNOWN (the quota has probably refilled) and learns the
real balance from the first response header.  --assume-refilled forces that behaviour.

Sources (accessed 2026-10-03):
  OpenSky REST API docs, credits table and flights endpoints:
      https://openskynetwork.github.io/opensky-api/rest.html
  OpenSky API intro (terms of use, research / non-commercial licence):
      https://openskynetwork.github.io/opensky-api/index.html

Run (from the project root):
    python -m src.step0n3_opensky_round2 --plan today --dry-run
    python -m src.step0n3_opensky_round2 --plan today
    python -m src.step0n3_opensky_round2 --plan p6_p10 --dry-run
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, NamedTuple

import requests

# --------------------------------------------------------------------------------- #
# Paths and constants (naming / chunking copied from step0n2 on purpose; a test checks
# they stay identical)
# --------------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[1]
RAW_OPENSKY = ROOT / "data" / "raw" / "opensky"
CREDENTIALS_PATH = ROOT / "credentials.json"
CREDIT_LOG_PATH = RAW_OPENSKY / "credit_log.csv"
ROUND2_WINDOWS_PATH = RAW_OPENSKY / "_round2_windows.json"

TOKEN_URL = "https://auth.opensky-network.org/auth/realms/opensky-network/protocol/openid-connect/token"
API_BASE = "https://opensky-network.org/api"

AIRPORTS = ["KLAS", "KHND", "KVGT"]
ENDPOINTS = ["arrival", "departure"]
WINDOW_DAYS = 2                  # the API allows at most 2 days per request
EST_COST_PER_CALL = 30           # OpenSky docs: 1-2 day partitions = 30 credits
DAILY_ALLOWANCE = 4000           # standard-user daily quota (OpenSky docs)
LAST_ALLOWED_DATE = date(2024, 12, 31)   # D20 / D37: nothing after the development period

LEDGER_FIELDS = ["utc_time", "endpoint", "airport", "begin", "end", "status", "n_rows",
                 "remaining_after", "cost", "note"]
NOTE_PREFIX = "step0n3_round2"   # every ledger row of this script starts with this


class Window(NamedTuple):
    window_id: str
    start: date          # inclusive, UTC calendar date
    end: date            # inclusive
    purpose: str


# D42, in priority order.
WINDOWS = [
    Window("P6_may2018_coverage", date(2018, 5, 9), date(2018, 5, 16), "pre-2019 coverage check"),
    Window("P7_apr2020_closed", date(2020, 4, 15), date(2020, 4, 22), "Nevada casinos closed"),
    Window("P8_jun2020_reopening", date(2020, 6, 4), date(2020, 6, 11), "casinos reopening"),
    Window("P9_nov2021_intl_reopen", date(2021, 11, 8), date(2021, 11, 15),
           "US reopens to vaccinated international travellers"),
    Window("P10_aug2022_normal", date(2022, 8, 10), date(2022, 8, 17), "post-COVID normal"),
]
WINDOW_BY_ID = {w.window_id: w for w in WINDOWS}


class Call(NamedTuple):
    window_id: str
    airport: str         # ICAO, e.g. KLAS
    endpoint: str        # arrival | departure
    start: date          # chunk start (inclusive)
    end: date            # chunk end (inclusive)


@dataclass
class Plan:
    name: str
    note_tag: str        # ledger notes start with this; spend is summed per tag
    job_cap: int         # lifetime credits this plan may spend (all re-runs together)
    account_floor: int   # never start a call that would leave the account below this
    description: str
    calls: list = field(default_factory=list)


# --------------------------------------------------------------------------------- #
# Small date helpers (identical behaviour to step0n2's, see tests)
# --------------------------------------------------------------------------------- #
def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def epoch_bounds(start_date: date, end_date_inclusive: date) -> tuple[int, int]:
    """UTC-midnight [begin, end) epoch seconds for an inclusive date range."""
    begin_dt = datetime(start_date.year, start_date.month, start_date.day, tzinfo=timezone.utc)
    end_dt = datetime(end_date_inclusive.year, end_date_inclusive.month, end_date_inclusive.day,
                      tzinfo=timezone.utc) + timedelta(days=1)
    return int(begin_dt.timestamp()), int(end_dt.timestamp())


def chunk_date_range(start_date: date, end_date_inclusive: date, window_days: int = WINDOW_DAYS):
    """Yield (chunk_start, chunk_end_inclusive) pieces of at most window_days days."""
    cur = start_date
    while cur <= end_date_inclusive:
        chunk_end = min(cur + timedelta(days=window_days - 1), end_date_inclusive)
        yield cur, chunk_end
        cur = chunk_end + timedelta(days=1)


def cache_path(endpoint: str, airport: str, start_date: date, end_date_inclusive: date,
               cache_dir: Path = RAW_OPENSKY) -> Path:
    """Same file name as step0n2 / step0n: arrival_KLAS_2020-04-15_2020-04-16.json"""
    return Path(cache_dir) / f"{endpoint}_{airport}_{start_date.isoformat()}_{end_date_inclusive.isoformat()}.json"


# --------------------------------------------------------------------------------- #
# Plans (D42)
# --------------------------------------------------------------------------------- #
def check_dates(calls) -> None:
    """D20 / D37 guard: refuse any call whose dates fall after 2024-12-31."""
    for c in calls:
        if c.start > LAST_ALLOWED_DATE or c.end > LAST_ALLOWED_DATE:
            raise ValueError(f"date after {LAST_ALLOWED_DATE} is not allowed (D20/D37): {c}")
        if c.endpoint not in ENDPOINTS or c.airport not in AIRPORTS:
            raise ValueError(f"unknown airport or endpoint: {c}")
        if (c.end - c.start).days + 1 > WINDOW_DAYS:
            raise ValueError(f"chunk longer than {WINDOW_DAYS} days: {c}")


def first_chunk(window_id: str):
    w = WINDOW_BY_ID[window_id]
    return next(chunk_date_range(w.start, w.end))


def build_plan(name: str) -> Plan:
    if name == "today":
        # Arrivals first (they feed the COVID snapshot), departures last.
        p7_s, p7_e = first_chunk("P7_apr2020_closed")
        p8_s, p8_e = first_chunk("P8_jun2020_reopening")
        calls = []
        calls += [Call("P7_apr2020_closed", a, "arrival", p7_s, p7_e) for a in AIRPORTS]
        calls += [Call("P8_jun2020_reopening", a, "arrival", p8_s, p8_e) for a in AIRPORTS]
        calls += [Call("P7_apr2020_closed", a, "departure", p7_s, p7_e) for a in AIRPORTS]
        plan = Plan(name="today", note_tag=f"{NOTE_PREFIX} plan=today", job_cap=280, account_floor=0,
                    description="D42 today's leftover: P7 first chunk (arr+dep) + P8 first chunk (arr)",
                    calls=calls)
    elif name == "p6_p10":
        calls = []
        for w in WINDOWS:
            for airport in AIRPORTS:
                for endpoint in ENDPOINTS:
                    for cs, ce in chunk_date_range(w.start, w.end):
                        calls.append(Call(w.window_id, airport, endpoint, cs, ce))
        plan = Plan(name="p6_p10", note_tag=f"{NOTE_PREFIX} plan=p6_p10", job_cap=3600, account_floor=300,
                    description="D42 after the daily quota reset: every chunk of P6..P10",
                    calls=calls)
    else:
        raise ValueError(f"unknown plan {name!r}")
    check_dates(plan.calls)
    return plan


def note_for(plan: Plan, extra: str = "") -> str:
    base = f"{plan.note_tag} (D42 OpenSky round 2, owner OK 2026-10-03)"
    return f"{base} -- {extra}" if extra else base


# --------------------------------------------------------------------------------- #
# Shared ledger (data/raw/opensky/credit_log.csv)
# --------------------------------------------------------------------------------- #
class Ledger:
    """Reads and appends the shared 10-column ledger.  Caps are NOT stored here; the
    caller passes the plan's own numbers (the step0n2 pitfall the task warned about)."""

    def __init__(self, path: Path, note_tag: str):
        self.path = Path(path)
        self.note_tag = note_tag
        self.last_remaining = None      # latest remaining_after in ANY row of the file
        self.last_remaining_time = None # UTC datetime of that row
        self.job_spent = 0              # lifetime spend of rows whose note starts with note_tag
        self.run_spent = 0              # spend appended by THIS run

    def reload(self) -> None:
        self.last_remaining = None
        self.last_remaining_time = None
        self.job_spent = 0
        if not self.path.exists():
            return
        with open(self.path, newline="") as f:
            for row in csv.DictReader(f):
                rem = row.get("remaining_after")
                if rem not in (None, "", "None"):
                    try:
                        self.last_remaining = int(float(rem))
                        self.last_remaining_time = datetime.fromisoformat(row["utc_time"])
                    except (ValueError, KeyError):
                        pass
                if (row.get("note") or "").startswith(self.note_tag):
                    c = row.get("cost")
                    if c not in (None, "", "None"):
                        try:
                            self.job_spent += int(float(c))
                        except ValueError:
                            pass

    def balance(self, now: datetime, assume_refilled: bool = False):
        """(balance or None, how we know).  None = unknown (quota probably refilled)."""
        if assume_refilled:
            return DAILY_ALLOWANCE, "assumed refilled (--assume-refilled)"
        if self.last_remaining is None:
            return None, "no balance in the ledger yet"
        if self.last_remaining_time is not None and self.last_remaining_time.date() < now.date():
            return None, (f"ledger balance {self.last_remaining} is from {self.last_remaining_time.date()} "
                          f"(an earlier UTC day), the daily quota has probably refilled")
        return self.last_remaining, "ledger (latest remaining_after)"

    def append(self, *, endpoint: str, airport: str, begin: str, end: str, status, n_rows: int,
               remaining_after, note: str, now: datetime | None = None):
        """Append one row; returns the cost.  Cost = drop in remaining_after.  If the
        balance went UP (daily refill between two calls) the cost is inferred from the
        daily allowance instead, so the ledger never gets a negative cost."""
        prev = self.last_remaining
        if remaining_after is None:
            cost = None
        elif prev is None or remaining_after > prev:
            cost = max(0, DAILY_ALLOWANCE - remaining_after)
            note += " [cost inferred from the daily allowance: balance rose since the previous row]"
        else:
            cost = prev - remaining_after
        now = now or utc_now()
        is_new = not self.path.exists()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=LEDGER_FIELDS)
            if is_new:
                w.writeheader()
            w.writerow({"utc_time": now.isoformat(), "endpoint": endpoint, "airport": airport,
                        "begin": begin, "end": end, "status": status, "n_rows": n_rows,
                        "remaining_after": remaining_after, "cost": cost, "note": note})
        if remaining_after is not None:
            self.last_remaining = remaining_after
            self.last_remaining_time = now
        if cost and cost > 0:
            self.job_spent += cost
            self.run_spent += cost
        return cost


def can_afford(*, job_spent: int, job_cap: int, balance, account_floor: int,
               est_cost: int = EST_COST_PER_CALL) -> tuple[bool, str]:
    """The pre-call check.  Uses only the numbers passed in (the plan's own caps)."""
    if job_spent + est_cost > job_cap:
        return False, f"job cap would be exceeded ({job_spent} + {est_cost} > {job_cap})"
    if balance is not None and balance - est_cost < account_floor:
        return False, (f"account floor would be broken ({balance} - {est_cost} < {account_floor})")
    return True, ""


def simulate_budget(n_calls: int, balance, job_spent: int, job_cap: int, account_floor: int,
                    est_cost: int = EST_COST_PER_CALL):
    """Dry-run helper: how many of n_calls the caps would allow, and why it stops."""
    done = 0
    reason = None
    while done < n_calls:
        ok, why = can_afford(job_spent=job_spent, job_cap=job_cap, balance=balance,
                             account_floor=account_floor, est_cost=est_cost)
        if not ok:
            reason = why
            break
        job_spent += est_cost
        if balance is not None:
            balance -= est_cost
        done += 1
    return {"calls_allowed": done, "stop_reason": reason, "balance_after": balance,
            "job_spent_after": job_spent}


# --------------------------------------------------------------------------------- #
# HTTP layer (injectable so the tests never touch the network)
# --------------------------------------------------------------------------------- #
class StopRun(Exception):
    """Unwinds the fetch loop.  kind: job_cap | account_floor | http_429 | http_403 |
    http_error | network | no_header | auth | bad_json."""

    def __init__(self, kind: str, reason: str):
        super().__init__(reason)
        self.kind = kind
        self.reason = reason


def default_http_get(url, headers, params, timeout):
    return requests.get(url, headers=headers, params=params, timeout=timeout)


class TokenManager:
    """OAuth2 client-credentials token.  The secret and the token are never printed."""

    def __init__(self, credentials_path: Path = CREDENTIALS_PATH, http_post=None):
        self._path = credentials_path
        self._post = http_post or requests.post
        self._token = None
        self._expiry = 0.0

    def get_token(self, force_refresh: bool = False) -> str:
        now = time.time()
        if self._token and now < self._expiry - 60 and not force_refresh:
            return self._token
        with open(self._path) as f:
            creds = json.load(f)
        try:
            resp = self._post(TOKEN_URL, data={"grant_type": "client_credentials",
                                               "client_id": creds["clientId"],
                                               "client_secret": creds["clientSecret"]}, timeout=30)
        except requests.RequestException as e:
            raise StopRun("auth", f"token request failed ({type(e).__name__})")
        if resp.status_code != 200:
            raise StopRun("auth", f"token request failed (HTTP {resp.status_code})")
        tok = resp.json()
        self._token = tok["access_token"]
        self._expiry = now + float(tok.get("expires_in", 1800))
        return self._token


# --------------------------------------------------------------------------------- #
# The runner
# --------------------------------------------------------------------------------- #
@dataclass
class RunResult:
    calls: list = field(default_factory=list)       # one dict per planned call
    stopped: StopRun | None = None
    fetched: int = 0
    cached: int = 0
    would_fetch: int = 0
    credits_this_run: int = 0
    last_remaining: int | None = None


def write_cache(path: Path, data) -> None:
    """Write the JSON atomically (temp file, then rename) so a crash cannot leave half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)


def run_plan(plan: Plan, ledger: Ledger, token_mgr, *, dry_run: bool = False,
             cache_dir: Path = RAW_OPENSKY, http_get: Callable = default_http_get,
             now_fn: Callable = utc_now, assume_refilled: bool = False,
             out: Callable = print) -> RunResult:
    """Walk the plan call by call.  Cached chunks are skipped; every real call is checked
    against the plan's own caps first and logged afterwards."""
    result = RunResult()
    ledger.reload()
    balance, balance_source = ledger.balance(now_fn(), assume_refilled)
    out(f"[start] plan={plan.name} job spend so far {ledger.job_spent}/{plan.job_cap}; "
        f"account balance: {balance if balance is not None else 'unknown'} ({balance_source}); "
        f"floor {plan.account_floor}")
    try:
        for c in plan.calls:
            cpath = cache_path(c.endpoint, c.airport, c.start, c.end, cache_dir)
            label = f"{c.endpoint} {c.airport} {c.start}..{c.end} ({c.window_id})"
            if cpath.exists():
                result.cached += 1
                result.calls.append({**c._asdict(), "status": "cached"})
                continue
            if dry_run:
                result.would_fetch += 1
                result.calls.append({**c._asdict(), "status": "would_fetch"})
                continue
            ledger.reload()                      # fresh view in case another job also writes
            ok, why = can_afford(job_spent=ledger.job_spent, job_cap=plan.job_cap, balance=balance,
                                 account_floor=plan.account_floor)
            if not ok:
                kind = "job_cap" if why.startswith("job cap") else "account_floor"
                raise StopRun(kind, why)
            balance = _one_call(c, plan, ledger, token_mgr, cpath, label, http_get, now_fn, out, result)
            result.calls.append({**c._asdict(), "status": "fetched"})
            result.fetched += 1
    except StopRun as stop:
        result.stopped = stop
    result.credits_this_run = ledger.run_spent
    result.last_remaining = ledger.last_remaining
    return result


def _one_call(c: Call, plan: Plan, ledger: Ledger, token_mgr, cpath: Path, label: str,
              http_get, now_fn, out, result: RunResult):
    """Make ONE real API call, cache + log it, and return the new account balance."""
    begin_epoch, end_epoch = epoch_bounds(c.start, c.end)
    url = f"{API_BASE}/flights/{c.endpoint}"
    params = {"airport": c.airport, "begin": begin_epoch, "end": end_epoch}
    row = dict(endpoint=c.endpoint, airport=c.airport, begin=c.start.isoformat(), end=c.end.isoformat())
    try:
        resp = http_get(url, {"Authorization": f"Bearer {token_mgr.get_token()}"}, params, 60)
        if resp.status_code == 401:              # token expired: refresh once and retry once
            resp = http_get(url, {"Authorization": f"Bearer {token_mgr.get_token(force_refresh=True)}"},
                            params, 60)
    except requests.RequestException as e:
        # We cannot know whether credits were used; log the attempt and stop.
        ledger.append(**row, status=f"network_error:{type(e).__name__}", n_rows=0,
                      remaining_after=None, note=note_for(plan, "network error, stopping"), now=now_fn())
        raise StopRun("network", f"network error ({type(e).__name__}) on {label}")

    hdr = resp.headers.get("X-Rate-Limit-Remaining")
    remaining_after = int(hdr) if hdr not in (None, "") else None

    if resp.status_code in (429, 403):
        retry = resp.headers.get("X-Rate-Limit-Retry-After-Seconds")
        extra = f"HTTP {resp.status_code}, stopping immediately per policy"
        if retry:
            extra += f" (retry-after {retry}s)"
        ledger.append(**row, status=resp.status_code, n_rows=0, remaining_after=remaining_after,
                      note=note_for(plan, extra), now=now_fn())
        raise StopRun(f"http_{resp.status_code}", f"HTTP {resp.status_code} from OpenSky on {label}")

    if resp.status_code == 404:                  # docs: 404 = no flights in this interval
        cost = ledger.append(**row, status=404, n_rows=0, remaining_after=remaining_after,
                             note=note_for(plan, "no flights found (empty chunk, not cached)"), now=now_fn())
        out(f"[fetch] {label} -> 404 (no flights), remaining {remaining_after}, cost {cost}")
        return remaining_after if remaining_after is not None else ledger.last_remaining

    if resp.status_code != 200:
        ledger.append(**row, status=resp.status_code, n_rows=0, remaining_after=remaining_after,
                      note=note_for(plan, "unexpected status, stopping"), now=now_fn())
        raise StopRun("http_error", f"unexpected HTTP {resp.status_code} on {label}")

    try:
        data = resp.json()
    except ValueError:
        ledger.append(**row, status="200(bad_json)", n_rows=0, remaining_after=remaining_after,
                      note=note_for(plan, "response was not JSON, stopping"), now=now_fn())
        raise StopRun("bad_json", f"response was not JSON on {label}")
    if data is None:
        data = []
    if not isinstance(data, list):               # the flights endpoints return a JSON list; anything else is not data
        ledger.append(**row, status="200(unexpected_json)", n_rows=0, remaining_after=remaining_after,
                      note=note_for(plan, "response was not a list of flights, stopping"), now=now_fn())
        raise StopRun("bad_json", f"response was not a list of flights on {label}")
    write_cache(cpath, data)                     # cache first, so a crash never re-spends
    cost = ledger.append(**row, status=200, n_rows=len(data), remaining_after=remaining_after,
                         note=note_for(plan), now=now_fn())
    out(f"[fetch] {label} -> 200, {len(data)} rows, remaining {remaining_after}, cost {cost}")

    if remaining_after is None:
        raise StopRun("no_header", f"no X-Rate-Limit-Remaining header on {label}; cannot enforce the floor")
    if remaining_after < plan.account_floor:
        raise StopRun("account_floor",
                      f"remaining {remaining_after} is below the floor {plan.account_floor} "
                      f"(this chunk was still cached)")
    return remaining_after


# --------------------------------------------------------------------------------- #
# _round2_windows.json (what is planned, what is cached)
# --------------------------------------------------------------------------------- #
def coverage_of(calls, cache_dir: Path = RAW_OPENSKY) -> dict:
    missing = []
    for c in calls:
        if not cache_path(c.endpoint, c.airport, c.start, c.end, cache_dir).exists():
            missing.append({"window_id": c.window_id, "airport": c.airport, "endpoint": c.endpoint,
                            "chunk_start": c.start.isoformat(), "chunk_end": c.end.isoformat()})
    return {"total_chunks": len(calls), "chunks_present": len(calls) - len(missing),
            "missing_chunks": missing}


def write_windows_file(path: Path = ROUND2_WINDOWS_PATH, cache_dir: Path = RAW_OPENSKY,
                       ledger_path: Path = CREDIT_LOG_PATH) -> dict:
    """Describes both plans and how much of each is cached.  Rewritten on every run."""
    plans = {n: build_plan(n) for n in ("today", "p6_p10")}
    full = plans["p6_p10"].calls
    per_window = {}
    for w in WINDOWS:
        cov = coverage_of([c for c in full if c.window_id == w.window_id], cache_dir)
        per_window[w.window_id] = {"total_chunks": cov["total_chunks"], "chunks_present": cov["chunks_present"]}
    spent = {}
    for name, p in plans.items():
        led = Ledger(ledger_path, p.note_tag)
        led.reload()
        spent[name] = led.job_spent
    payload = {
        "decision": "D42 (docs/DECISIONS.md): OpenSky round 2, owner OK 2026-10-03 ~12:40",
        "purpose": ("(1) FAA TFMSC vs OpenSky coverage table for the limitations section; (2) private-jet "
                    "activity during the 2020 casino closure and reopening for the regime section; "
                    "(3) out-of-sample look at the casino-plane classifier on unseen years, NO refit. "
                    "Descriptive only, no strategy input."),
        "windows": [{"window_id": w.window_id, "start": w.start.isoformat(), "end": w.end.isoformat(),
                     "purpose": w.purpose} for w in WINDOWS],
        "airports": AIRPORTS, "endpoints": ENDPOINTS, "window_days": WINDOW_DAYS,
        "cost_per_call_credits": EST_COST_PER_CALL,
        "cache_file_convention": "data/raw/opensky/<endpoint>_<airport_icao>_<chunk_start>_<chunk_end>.json "
                                 "(same as step0n2)",
        "plans": {n: {"note_tag": p.note_tag, "job_cap": p.job_cap, "account_floor": p.account_floor,
                      "description": p.description, "calls": len(p.calls),
                      "credits_if_all_requested": len(p.calls) * EST_COST_PER_CALL,
                      "coverage": coverage_of(p.calls, cache_dir),
                      "spent_so_far_per_ledger": spent[n]}
                  for n, p in plans.items()},
        "coverage_by_window_p6_p10": per_window,
        "generated_utc": utc_now().isoformat(),
        "note": ("This file is NOT _extra_windows.json on purpose: data/opensky/visits.csv is still built "
                 "only from P1-P5 by step0n_opensky_visits.py (D42: no classifier refit)."),
    }
    Path(path).write_text(json.dumps(payload, indent=2))
    return payload


# --------------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------------- #
def print_dry_run_report(plan: Plan, ledger: Ledger, result: RunResult, now: datetime,
                         assume_refilled: bool, out: Callable = print) -> None:
    """Plain summary of what a real run would do (no network, nothing written)."""
    n_total = len(plan.calls)
    n_fetch = result.would_fetch
    credits = n_fetch * EST_COST_PER_CALL
    out("")
    out(f"[dry-run] plan {plan.name}: {n_total} chunk-calls in the plan, {result.cached} already cached, "
        f"{n_fetch} would be requested = {credits} credits (flat {EST_COST_PER_CALL} per call).")
    out(f"[dry-run] job cap {plan.job_cap}: {'OK' if ledger.job_spent + credits <= plan.job_cap else 'TOO SMALL'} "
        f"(spent so far {ledger.job_spent} + {credits} planned = {ledger.job_spent + credits}).")
    by_window = {}
    for c in result.calls:
        d = by_window.setdefault(c["window_id"], {"cached": 0, "would_fetch": 0})
        d[c["status"]] += 1
    for wid, d in by_window.items():
        out(f"[dry-run]   {wid}: {d['would_fetch']} to fetch, {d['cached']} cached")
    balance, source = ledger.balance(now, assume_refilled)
    now_sim = simulate_budget(n_fetch, balance, ledger.job_spent, plan.job_cap, plan.account_floor)
    out(f"[dry-run] account X-Rate-Limit-Remaining last logged: {ledger.last_remaining} "
        f"at {ledger.last_remaining_time.isoformat() if ledger.last_remaining_time else 'n/a'}; balance used: "
        f"{balance if balance is not None else 'unknown'} ({source}).")
    out(f"[dry-run] if run NOW: {now_sim['calls_allowed']} of {n_fetch} calls allowed"
        + (f", then it would stop: {now_sim['stop_reason']}." if now_sim["stop_reason"] else "."))
    full = simulate_budget(n_fetch, DAILY_ALLOWANCE, ledger.job_spent, plan.job_cap, plan.account_floor)
    out(f"[dry-run] if run right after the daily refill (balance {DAILY_ALLOWANCE}): "
        f"{full['calls_allowed']} of {n_fetch} calls allowed, account would end at {full['balance_after']} "
        f"(floor {plan.account_floor})"
        + (f", stopping: {full['stop_reason']}." if full["stop_reason"] else "."))


def main(argv=None) -> int:
    try:                                          # keep console output safe on Windows code pages
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    parser = argparse.ArgumentParser(description="OpenSky round 2 fetcher (D42).")
    parser.add_argument("--plan", required=True, choices=["today", "p6_p10"])
    parser.add_argument("--dry-run", action="store_true",
                        help="Plan only: no network, no credits, no ledger rows, no cache files.")
    parser.add_argument("--assume-refilled", action="store_true",
                        help="Treat the account as refilled to the daily allowance (use after the quota reset "
                             "if the ledger still shows the old low balance). The first response header corrects it.")
    parser.add_argument("--list", action="store_true", help="Dry-run: print every planned call.")
    args = parser.parse_args(argv)

    # Paths are read from the module at call time (not bound as defaults) so tests can point them at a temp folder.
    cache_dir, ledger_path, windows_path = RAW_OPENSKY, CREDIT_LOG_PATH, ROUND2_WINDOWS_PATH
    plan = build_plan(args.plan)
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    ledger = Ledger(ledger_path, plan.note_tag)
    token_mgr = TokenManager(CREDENTIALS_PATH)
    result = run_plan(plan, ledger, token_mgr, dry_run=args.dry_run, cache_dir=cache_dir,
                      http_get=default_http_get, assume_refilled=args.assume_refilled)

    if args.dry_run:
        if args.list:
            for c in result.calls:
                b, e = epoch_bounds(c["start"], c["end"])
                print(f"[plan] {c['status']:<12} {c['endpoint']:<9} {c['airport']} {c['start']}..{c['end']} "
                      f"(begin={b}, end={e}) {c['window_id']}")
        print_dry_run_report(plan, ledger, result, utc_now(), args.assume_refilled)
    write_windows_file(windows_path, cache_dir, ledger_path)

    ledger.reload()
    print("")
    if not args.dry_run:
        print(f"[spend] this run: {result.fetched} calls fetched, {result.cached} already cached, "
              f"{result.credits_this_run} credits spent.")
        print(f"[spend] plan lifetime: {ledger.job_spent}/{plan.job_cap} credits (cap).")
        print(f"[account] last X-Rate-Limit-Remaining: {ledger.last_remaining}")
        if result.stopped:
            print(f"[STOPPED] {result.stopped.kind}: {result.stopped.reason}")
        else:
            print(f"[done] plan {plan.name} finished within its caps.")
    print(f"[output] wrote {windows_path}")
    return 1 if result.stopped else 0


if __name__ == "__main__":
    sys.exit(main())
