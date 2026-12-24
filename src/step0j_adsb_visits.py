"""
src/step0j_adsb_visits.py

Build a tail-level GROUND-TRUTH sample of private-plane visits to the Las Vegas
airports (LAS, HND, VGT) + five control airports (TEB, PBI, VNY, SDL, OPF),
from real ADS-B flight tracks, for pre-registered 8-day windows in 2023-2024.

This script OWNS: data/adsb/* . It does not read or write any other workflow's
data files except read-only use of data/aircraft_classes.csv (bizjet flag) and
the owner-supplied raw TFMSC-Report-98189.xls (for the validation cross-check
only).

WHY: the FAA TFMSC file (owned by another workflow -> data/tfmsc_vegas_by_type.csv)
only gives MONTHLY counts by aircraft type, with no tail numbers and no dwell
time. To build an ML model that guesses "is this visit a casino/high-roller
trip" from aircraft type + how long it stays, we need real example visits with
real dwell times. ADS-B tracks give us that for a sample of real days.

HOW IT WORKS (two stages, each independently re-runnable):
  1. "points" stage (slow, network+CPU heavy): for one calendar day, stream
     the ADSB.lol daily release tarball (never saved to disk whole - piped
     straight through tarfile), decompress only the per-aircraft
     "trace_full_*" trace files, and keep (lat, lon, altitude, ...) for any
     aircraft that ever came within 4 km of one of our 8 airports while on
     the ground or within 2000 ft of field elevation. Writes one compact
     parquet file per day: data/adsb/points/<date>.parquet. Already-written
     days are skipped (resumable), and a status json per day
     (data/adsb/_status/<date>.json) records whether that day succeeded,
     had no release available (HTTP 404), or errored (so a re-run can retry
     just the errors). If the server refuses to say whether a release exists
     (HTTP 403, ...), the run stops and stores nothing for that day.
  2. "visits" stage (CPU only, no network): reload the per-day points
     parquets for each window and turn each aircraft's point sequence into
     ground-stay "visits" (arrival time, departure time, dwell, origin,
     destination, etc). Writes data/adsb/visits.csv + _window_coverage.json
     (temp file + os.replace, never half-written). Memory-safe: one GROUP of
     aircraft at a time, never a whole window (see MEMORY SAFETY at the end
     of this docstring). Safe to re-run any time the points parquets change;
     does not re-download anything.

A third mode, "validate", prints the checks the task asked for (visit counts,
median dwell by type, 5 spot-checked aircraft, and a comparison of ADS-B
daily arrival counts against the FAA TFMSC daily file for the same days).

USAGE (run from the project root):
    python -m src.step0j_adsb_visits points --all-days [--workers 8] [--max-seconds 18000]
    python -m src.step0j_adsb_visits points --window W5
    python -m src.step0j_adsb_visits points --days 2024-11-18,2024-11-19
    python -m src.step0j_adsb_visits visits        # all 6 windows (about 20 min)
    python -m src.step0j_adsb_visits visits --windows W5 --out scratch.csv   # test run
    python -m src.step0j_adsb_visits validate
    python -m src.step0j_adsb_visits status        # prints what's done so far

HOLDOUT RULE: all 6 sample windows are in 2023-2024, i.e. inside the
development period (<= 2024-12-31), so nothing here touches the holdout.

------------------------------------------------------------------------
SOURCES (recorded here AND returned in the calling workflow's structured
output; every one of these is an external data source this script reads):

1. ADSB.lol open ADS-B archive (ground truth aircraft tracks).
   Publisher: adsb.lol (community ADS-B feed aggregator).
   Title: "globe_history_2023" / "globe_history_2024" GitHub release
          archives, readsb "globe_history" trace format (one GitHub release
          per UTC day, assets `*.tar` or split `*.tar.aa`+`*.tar.ab`[+...]).
   URL: https://github.com/adsblol/globe_history_2023
        https://github.com/adsblol/globe_history_2024
   Accessed: 2026-10-03.
   Licence: Open Database License (ODbL) 1.0, per that repo's
   LICENSE-ODbL.txt. Required attribution (reproduced here and in
   data/adsb/README_SOURCES.txt): "Contains information from adsb.lol
   aircraft tracking data, which is made available here under the Open
   Database License (ODbL)."

2. OurAirports (reference coordinates + field elevation for the 8 airports).
   Publisher: OurAirports / David Megginson.
   Title: "airports.csv" data export.
   URL: https://davidmegginson.github.io/ourairports-data/airports.csv
   Accessed: 2026-10-03. Licence: public domain / unrestricted use (per
   OurAirports data use terms). Coordinates below were read from that file
   on the access date and hardcoded (no runtime dependency on the file).

3. FAA TFMSC Airport report (used ONLY in `validate` for a sanity
   cross-check of ADS-B arrival counts vs FAA-counted IFR operations; the
   file itself and its monthly derivative are owned by another workflow and
   are not modified here).
   Publisher: FAA Air Traffic Management System Counts (TFMSC).
   Title: "TFMSC Report (Airport)", Airport = LAS, HND, VGT, daily,
          01/01/2015-01/01/2027.
   URL (query form): https://www.aspm.faa.gov/tfms/sys/Airport.asp
   Local file: TFMSC-Report-98189.xls (owner-downloaded HTML table).
   Accessed by owner: 2026-10-02.
------------------------------------------------------------------------

MEMORY SAFETY OF THE "visits" STAGE (after the 2026-10-03 06:56 crash, DECISIONS D31;
design: results/crash_audit/memory_risk.md section 3A)
  * An 8-day window is 17-24 million points. The old code held a whole window as one
    DataFrame (about 200 bytes per point) plus the copies made by concat and sort,
    10-15 GB in all, and brought the laptop down.
  * The visits of one aircraft never depend on any other aircraft. So each window is cut
    into consecutive groups of aircraft (sorted by icao24) holding at most
    MAX_GROUP_POINTS points. For each group only the 12 needed columns of the wanted
    aircraft are read, one parquet row group (about 1M points) at a time, with the text
    columns dictionary-encoded while reading. The group is derived, its visits are kept,
    its points are freed. Peak memory is about 1.2 GB however big the window is.
  * The result equals the old whole-window method exactly: the W5 output is byte for byte
    the old W5 file, and every build re-derives a sample of aircraft with the plain method
    and compares (_check_sample); any difference stops the build before anything is written.
  * Outputs are written to a temporary name and swapped in with os.replace, so a crash or
    a MemoryError can never leave a half-written visits.csv or _window_coverage.json.
"""

import argparse
import gc
import gzip
import io
import json
import math
import os
import re
import sys
import time
import traceback
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests
import urllib3
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src import _memguard   # importing anything from `src` already installed the 4 GB memory guard
from src.config import DATA, ROOT, TFMSC_VEGAS_HTML

# ---------------------------------------------------------------- paths
ADSB_DIR = DATA / "adsb"
POINTS_DIR = ADSB_DIR / "points"
STATUS_DIR = ADSB_DIR / "_status"
PROGRESS_LOG = ADSB_DIR / "_progress.jsonl"
VISITS_CSV = ADSB_DIR / "visits.csv"
AIRCRAFT_CLASSES_CSV = DATA / "aircraft_classes.csv"  # owned by another workflow; READ ONLY

for _p in (ADSB_DIR, POINTS_DIR, STATUS_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- airports
# lat/lon/elevation_ft from OurAirports airports.csv, accessed 2026-10-03 (see SOURCES above).
AIRPORTS = {
    "LAS": dict(lat=36.083361,    lon=-115.151817,   elev_ft=2181, kind="target",
                name="Harry Reid International Airport"),
    "HND": dict(lat=35.9728012085, lon=-115.134002686, elev_ft=2492, kind="target",
                name="Henderson Executive Airport"),
    "VGT": dict(lat=36.209074,    lon=-115.193982,   elev_ft=2205, kind="target",
                name="North Las Vegas Airport"),
    "TEB": dict(lat=40.850101,    lon=-74.060799,    elev_ft=9,    kind="control",
                name="Teterboro Airport"),
    "PBI": dict(lat=26.683201,    lon=-80.095596,    elev_ft=19,   kind="control",
                name="Palm Beach International Airport"),
    "VNY": dict(lat=34.209801,    lon=-118.489998,   elev_ft=802,  kind="control",
                name="Van Nuys Airport"),
    "SDL": dict(lat=33.622898101807, lon=-111.91100311279, elev_ft=1510, kind="control",
                name="Scottsdale Airport"),
    "OPF": dict(lat=25.907,       lon=-80.278397,    elev_ft=8,    kind="control",
                name="Miami-Opa Locka Executive Airport"),
}
RADIUS_KM = 4.0       # "within 4 km" per task spec
AGL_FT_MAX = 2000.0   # "below 2,000 ft above field elevation" per task spec

# Coarse continental-US bounding box (covers all 8 airports with a wide margin)
# used to cheaply skip the vast majority of the world's aircraft before doing
# any real distance math.
BBOX_LAT = (24.0, 42.5)
BBOX_LON = (-120.0, -73.0)

# ---------------------------------------------------------------- pre-registered sample windows
# (window_id -> (start_date, end_date, label)), IN THE PRIORITY ORDER the task
# says to use if we can't finish all 48 days: W5, W2, W1, W4, W3, W6.
WINDOWS = {
    "W5": ("2024-11-18", "2024-11-25", "F1 Las Vegas GP"),
    "W2": ("2024-02-07", "2024-02-14", "Super Bowl LVIII + Chinese New Year"),
    "W1": ("2024-01-07", "2024-01-14", "CES"),
    "W4": ("2024-07-10", "2024-07-17", "summer baseline"),
    "W3": ("2024-04-17", "2024-04-24", "baseline"),
    # 2023 archive covers back to at least 2023-08-24 (checked 2026-10-03 against
    # the adsblol/globe_history_2023 release list), so the originally pre-registered
    # window is fully covered -> used as-is, no substitution needed.
    "W6": ("2023-10-11", "2023-10-18", "baseline"),
}


def window_days(window_id):
    start_s, end_s, _ = WINDOWS[window_id]
    start = date.fromisoformat(start_s)
    end = date.fromisoformat(end_s)
    d, out = start, []
    while d <= end:
        out.append(d)
        d += timedelta(days=1)
    return out


def all_days_priority_order():
    """Every day of every window, flattened, in the task's priority order."""
    out = []
    for wid in WINDOWS:
        for d in window_days(wid):
            out.append((wid, d))
    return out


# ---------------------------------------------------------------- geometry
def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def nearest_airport(lat, lon):
    """Nearest of our 8 reference airports to (lat, lon). Coarse box first, exact haversine second."""
    best_code, best_dist = None, 1e9
    for code, a in AIRPORTS.items():
        if abs(lat - a["lat"]) > 1.0 or abs(lon - a["lon"]) > 1.3:
            continue
        d = haversine_km(lat, lon, a["lat"], a["lon"])
        if d < best_dist:
            best_dist, best_code = d, code
    if best_code is None:
        for code, a in AIRPORTS.items():
            d = haversine_km(lat, lon, a["lat"], a["lon"])
            if d < best_dist:
                best_dist, best_code = d, code
    return best_code, best_dist


# ---------------------------------------------------------------- HTTP session (retries for transient errors)
def _session():
    s = requests.Session()
    retry = Retry(total=4, backoff_factor=1.5, status_forcelist=[429, 500, 502, 503, 504])
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.headers.update({"User-Agent": "casino-jets-research-script/1.0 (+contact: owner's project, non-commercial research)"})
    return s


SESSION = _session()

REPO_BY_YEAR = {2023: "globe_history_2023", 2024: "globe_history_2024", 2025: "globe_history_2025", 2026: "globe_history_2026"}


def _part_suffix(i):
    """0->'aa', 1->'ab', ... matching GNU split's default double-letter suffixes."""
    return chr(ord("a") + i // 26) + chr(ord("a") + i % 26)


def _release_file_exists(url):
    """HEAD request: True = the file is there (HTTP 200), False = it does not exist (HTTP 404). Any other answer
    (403, 451, ...) is a refusal that says nothing about the file, so it raises: process_day would otherwise store
    the day as missing for ever."""
    r = SESSION.head(url, timeout=20, allow_redirects=True)
    if r.status_code not in (200, 404):
        raise RuntimeError(f"HTTP {r.status_code} for {url}: refused, so nobody knows whether this release exists. "
                           "Nothing was stored for this day; run the same command again later.")
    return r.status_code == 200


def find_release(d: date):
    """
    Find the download URL(s) for day `d`'s ADSB.lol release, trying 'prod' then
    'staging'. Uses only HEAD requests on the predictable
    github.com/.../releases/download/<tag>/<tag>(.tar|.tar.aa...) URL pattern,
    so it never touches the rate-limited api.github.com REST API.
    Returns (tag, variant, [part_urls]) or (None, None, []) if neither exists
    (HTTP 404 for all of them). Raises on any other answer.
    """
    repo = REPO_BY_YEAR.get(d.year)
    if repo is None:
        raise ValueError(f"no ADSB.lol archive is known for {d.year} (add it to REPO_BY_YEAR)")
    datestr = d.strftime("%Y.%m.%d")
    for variant in ("prod", "staging"):
        tag = f"v{datestr}-planes-readsb-{variant}-0"
        base = f"https://github.com/adsblol/{repo}/releases/download/{tag}/{tag}"
        if _release_file_exists(base + ".tar"):
            return tag, variant, [base + ".tar"]
        parts, i = [], 0
        while True:
            u = f"{base}.tar.{_part_suffix(i)}"
            if not _release_file_exists(u):
                break
            parts.append(u)
            i += 1
        if parts:
            return tag, variant, parts
    return None, None, []


class ConcatReader:
    """File-like object that reads several URLs back-to-back as one stream,
    e.g. a .tar.aa followed by a .tar.ab. Used so tarfile can treat a split
    release as one continuous tar stream, with nothing ever written to disk.

    RESUME ON MID-STREAM DROP: on this shared, heavily-loaded machine a
    connection can break partway through a multi-GB part (seen for real:
    "IncompleteRead(734003200 bytes read, 935690240 more expected)" after
    ~40 minutes, which previously forced the whole day to restart from byte
    0). We now catch that and re-open the SAME part with an HTTP Range
    request starting at the byte offset already consumed, so a transient
    drop costs seconds, not a full re-download. If the server does not
    honor the Range request (no 206 response) we fail loudly rather than
    silently splice in a byte offset mismatch into the tar stream.
    """

    MAX_RETRIES_PER_PART = 6

    def __init__(self, urls):
        self.urls = urls
        self.i = -1
        self.resp = None
        self.part_pos = 0   # bytes consumed from the CURRENT part (for Range resume)
        self._open_next()

    def _open_next(self):
        if self.resp is not None:
            self.resp.close()
        self.i += 1
        self.part_pos = 0
        if self.i >= len(self.urls):
            self.resp = None
            return
        self.resp = SESSION.get(self.urls[self.i], stream=True, timeout=(15, 180))
        self.resp.raise_for_status()
        self.resp.raw.decode_content = True

    def _resume_current_part(self, offset):
        if self.resp is not None:
            try:
                self.resp.close()
            except Exception:
                pass
        self.resp = SESSION.get(self.urls[self.i], stream=True, timeout=(15, 180),
                                 headers={"Range": f"bytes={offset}-"})
        self.resp.raise_for_status()
        if offset > 0 and self.resp.status_code != 206:
            raise RuntimeError(f"server did not honor Range resume for {self.urls[self.i]} "
                                f"(wanted bytes={offset}-, got HTTP {self.resp.status_code})")
        self.resp.raw.decode_content = True
        self.part_pos = offset

    def read(self, size=-1):
        out = bytearray()
        need = size if (size is not None and size > 0) else None
        while self.resp is not None and (need is None or len(out) < need):
            want = (need - len(out)) if need is not None else io.DEFAULT_BUFFER_SIZE
            chunk = None
            for attempt in range(self.MAX_RETRIES_PER_PART):
                try:
                    chunk = self.resp.raw.read(want)
                    break
                except (urllib3.exceptions.ProtocolError, urllib3.exceptions.ReadTimeoutError,
                        requests.exceptions.ChunkedEncodingError, requests.exceptions.ConnectionError,
                        ConnectionError) as e:
                    if attempt == self.MAX_RETRIES_PER_PART - 1:
                        raise
                    wait = min(30.0, 2.0 ** attempt)
                    print(f"[retry] connection dropped at byte {self.part_pos} of part {self.i} "
                          f"({self.urls[self.i]}): {e}; resuming in {wait:.0f}s "
                          f"(attempt {attempt + 1}/{self.MAX_RETRIES_PER_PART})")
                    time.sleep(wait)
                    self._resume_current_part(self.part_pos)
            if chunk:
                out += chunk
                self.part_pos += len(chunk)
            else:
                self._open_next()
        return bytes(out)

    def close(self):
        if self.resp is not None:
            self.resp.close()


# ---------------------------------------------------------------- per-trace worker (runs in a process pool)
def scan_member(args):
    """
    Decompress + parse one `trace_full_*` member and, if the aircraft ever came
    within RADIUS_KM of one of our 8 airports while on the ground or below
    AGL_FT_MAX, return its metadata + every point that fell inside our
    continental-US bounding box (not just the near-airport points, so later
    steps can see the approach/departure leg and the previous/next airport).
    Returns None for aircraft that never qualify (the overwhelming majority).

    Point format (verified against a real 2024-11-18 globe_history_2024 file,
    see sources above): [dt_seconds_since_file_timestamp, lat, lon,
    altitude_ft_or_'ground', ground_speed_kt, track, flags, baro_rate,
    extra_dict_or_None, source_str, alt_geom, geom_rate, ias, roll/track_rate].
    """
    name, raw = args
    try:
        content = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
        d = json.loads(content)
    except Exception:
        return None
    trace = d.get("trace")
    base_ts = d.get("timestamp")
    if not trace or base_ts is None:
        return None

    hit = False
    rows = []
    for pt in trace:
        if len(pt) < 4:
            continue
        dt, lat, lon, alt = pt[0], pt[1], pt[2], pt[3]
        if lat is None or lon is None:
            continue
        if not (BBOX_LAT[0] <= lat <= BBOX_LAT[1] and BBOX_LON[0] <= lon <= BBOX_LON[1]):
            continue
        code, dist = nearest_airport(lat, lon)
        on_ground = alt == "ground"
        alt_num = alt if (not on_ground and isinstance(alt, (int, float))) else None
        elev = AIRPORTS[code]["elev_ft"]
        low = on_ground or (alt_num is not None and (alt_num - elev) < AGL_FT_MAX)
        near = (dist <= RADIUS_KM) and low
        if near:
            hit = True
        callsign = None
        extra = pt[8] if len(pt) > 8 else None
        if isinstance(extra, dict):
            cs = extra.get("flight")
            if cs:
                callsign = cs.strip()
        gs = pt[4] if len(pt) > 4 and isinstance(pt[4], (int, float)) else None
        rows.append((base_ts + dt, lat, lon, alt_num, on_ground, gs, code, dist, callsign))

    if not hit or not rows:
        return None
    return {
        "icao24": d.get("icao"),
        "registration": d.get("r"),
        "type_code": d.get("t"),
        "desc": d.get("desc"),
        "ownOp": d.get("ownOp"),
        "year": d.get("year"),
        "points": rows,
    }


def trace_member_iter(tf):
    """Yield (name, raw_bytes) for every traces/*/trace_full_* member in a streaming tarfile."""
    for member in tf:
        if member.isfile() and "trace_full" in member.name and "/traces/" in (member.name.replace("\\", "/")):
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            yield member.name, fobj.read()


def _log_progress(rec):
    with open(PROGRESS_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")


def process_day(d: date, pool, force=False, limit_members=None):
    """Download + filter one day. Writes data/adsb/points/<date>.parquet and a
    status json. Returns the status dict. Safe to call again later (skips if
    already done, unless force=True). A run that limit_members cut short stores
    nothing: a part of a day must neither look complete nor replace a complete one."""
    import tarfile

    dstr = d.isoformat()
    status_path = STATUS_DIR / f"{dstr}.json"
    parquet_path = POINTS_DIR / f"{dstr}.parquet"

    if not force and status_path.exists():
        prev = json.loads(status_path.read_text())
        if prev.get("status") in ("ok", "missing_release"):
            print(f"[skip] {dstr}: already {prev['status']}")
            return prev

    t0 = time.time()
    tag, variant, urls = find_release(d)
    if not urls:
        rec = {"date": dstr, "status": "missing_release", "note": "no prod or staging release found"}
        status_path.write_text(json.dumps(rec, indent=2))
        _log_progress(rec)
        print(f"[MISSING] {dstr}: no ADSB.lol release found (checked prod + staging)")
        return rec

    print(f"[start] {dstr}: tag={tag} variant={variant} parts={len(urls)}")
    reader = ConcatReader(urls)
    n_members, n_hits = 0, 0
    limited = False
    results = []
    try:
        tf = tarfile.open(fileobj=reader, mode="r|")

        def gen():
            for item in trace_member_iter(tf):
                yield item

        for res in pool.imap_unordered(scan_member, gen(), chunksize=48):
            n_members += 1
            if limit_members and n_members >= limit_members:
                limited = True
                break
            if res is not None:
                n_hits += 1
                results.append(res)
    except Exception as e:
        rec = {"date": dstr, "status": "error", "error": f"{type(e).__name__}: {e}",
               "traceback": traceback.format_exc()[-2000:]}
        status_path.write_text(json.dumps(rec, indent=2))
        _log_progress(rec)
        print(f"[ERROR] {dstr}: {e}")
        return rec
    finally:
        reader.close()

    if limited:
        print(f"[test run] {dstr}: stopped after {n_members} members (--limit-members), {len(results)} qualifying "
              "aircraft; nothing was stored, a normal run still does this day")
        return {"date": dstr, "status": "limited", "n_members_scanned": n_members,
                "n_qualifying_aircraft": len(results)}

    # flatten into one DataFrame
    recs = []
    for a in results:
        for (t_utc, lat, lon, alt_ft, on_ground, gs, code, dist, callsign) in a["points"]:
            recs.append((a["icao24"], a["registration"], a["type_code"], a["desc"], a["ownOp"], a["year"],
                         dstr, t_utc, lat, lon, alt_ft, on_ground, gs, code, dist, callsign))
    cols = ["icao24", "registration", "type_code", "desc", "ownOp", "year", "src_date",
            "t_utc", "lat", "lon", "alt_ft", "on_ground", "gs", "nearest_airport", "nearest_dist_km",
            "flight_callsign"]
    df = pd.DataFrame.from_records(recs, columns=cols)
    df.to_parquet(parquet_path, engine="pyarrow", compression="snappy", index=False)

    elapsed = time.time() - t0
    rec = {"date": dstr, "status": "ok", "release_tag": tag, "variant": variant,
           "n_members_scanned": n_members, "n_qualifying_aircraft": len(results),
           "n_points_written": len(recs), "elapsed_sec": round(elapsed, 1)}
    status_path.write_text(json.dumps(rec, indent=2))
    _log_progress(rec)
    print(f"[done] {dstr}: {len(results)} qualifying aircraft, {len(recs)} points, "
          f"{n_members} members scanned, {elapsed:.0f}s")
    return rec


# ---------------------------------------------------------------- visit derivation (no network; fast)
def _mode_or_none(values):
    # NOTE (behaviour kept exactly so visits.csv stays identical to the earlier builds): the points parquets give
    # pandas 3 text columns whose missing values are NaN, and NaN counts as "true" in `if v`, so a missing callsign is
    # NOT dropped here: it is counted like one more callsign, and the visit's flight_callsign comes out blank whenever
    # most of its fixes carry no callsign. (Plain None values, as in the synthetic tests, are dropped.)
    vals = [v for v in values if v]
    if not vals:
        return None
    return Counter(vals).most_common(1)[0][0]


def derive_visits_for_window(wid, df):
    """df: concatenated points (all days of window wid, any airport) of ONE OR MORE aircraft. Returns a
    list of visit dict rows, aircraft in ascending icao24 order, each aircraft's visits in time order.

    Every aircraft is handled completely on its own (nothing is carried from one aircraft to the next), so
    cmd_visits can call this once per GROUP of aircraft instead of once per window (memory safety, see the
    module docstring); the rows come out exactly as if the whole window had been passed in one go.

    Episode merging rule (important): a parked GA/bizjet typically shuts its
    avionics off, so ADS-B goes completely silent while it sits for hours or
    days -- it does NOT keep sending a trickle of fixes. So a real multi-day
    ground stay shows up in the data as one fix right after taxi-in, then
    NOTHING until the next fix is the aircraft powering up to taxi out, maybe
    days later. We therefore treat two "at this airport, on the ground / low"
    fixes for the same aircraft as the SAME visit whenever there is no fix in
    between that shows it away from that airport, no matter how large the
    real time gap between them is; we only close a visit when a fix actually
    shows the aircraft airborne/elsewhere (or the aircraft's data in this
    window simply ends, i.e. censored_right). An earlier version of this
    script instead required consecutive fixes within a fixed 15-minute gap,
    which fragmented every real overnight stay into a meaningless "arrival"
    + "departure" pair of near-zero-dwell touch-and-gos -- caught by
    comparing dwell_hours distributions against notes/ANALYSIS_PLAN.md's
    expectation of 1-4 NIGHT casino stays, which the old version could never
    produce. Fixed before this job's numbers were finalized.

    KNOWN LIMIT of origin_airport: it is the LAST of our 8 airports where the
    aircraft was seen earlier in the window, however long ago that was. An
    aircraft seen at TEB on Monday that lands at LAS on Friday from a field we
    do not watch gets origin TEB. (dest_airport looks forward in the same way.)
    step0l uses the field for its "came from >= 1,000 km" vote and for the
    flight type. An age limit (about 12 hours before the arrival) would change
    those training labels, and the classifier is not refitted (D42), so the
    rule stays as it is; add a limit only together with a deliberate rebuild.
    """
    out = []
    la_tz = ZoneInfo("America/Los_Angeles")
    elev = {c: a["elev_ft"] for c, a in AIRPORTS.items()}

    df = df.sort_values(["icao24", "t_utc"]).reset_index(drop=True)
    for icao24, g in df.groupby("icao24", sort=False):
        g = g.reset_index(drop=True)
        n = len(g)
        alt = g["alt_ft"].to_numpy(dtype="float64")
        on_ground = g["on_ground"].to_numpy(dtype=bool)
        gs_arr = pd.to_numeric(g["gs"], errors="coerce").to_numpy(dtype="float64") if "gs" in g.columns \
            else np.full(n, np.nan)
        dist = g["nearest_dist_km"].to_numpy(dtype="float64")
        codes = g["nearest_airport"].to_numpy()
        elev_arr = np.array([elev[c] for c in codes], dtype="float64")
        low = on_ground | ((~np.isnan(alt)) & ((alt - elev_arr) < AGL_FT_MAX))
        at_target = (dist <= RADIUS_KM) & low
        t_utc = g["t_utc"].to_numpy(dtype="float64")

        k = 0
        while k < n:
            if not at_target[k]:
                k += 1
                continue
            code = codes[k]
            si = k
            ei = k
            j = k + 1
            # extend the episode through every following fix that is still
            # "at this same airport" -- regardless of the real time gap to
            # the previous fix (see docstring). Any fix that fails this
            # (shows the aircraft elsewhere, or at a different airport) ends
            # the episode; the outer while-loop starts fresh from there.
            while j < n and at_target[j] and codes[j] == code:
                ei = j
                j += 1

            arr_t = t_utc[si]
            dep_t = t_utc[ei]
            censored_left = (si == 0)
            censored_right = (ei == n - 1)

            # origin: walk backward from si-1 for the most recent at_target point (any airport), however old it is
            # (see KNOWN LIMIT in the docstring)
            origin_code, origin_dist = "unknown", np.nan
            for m in range(si - 1, -1, -1):
                if at_target[m]:
                    origin_code, origin_dist = codes[m], dist[m]
                    break

            # destination: walk forward from ei+1 for the next at_target point (any airport)
            dest_code = "unknown"
            for m in range(ei + 1, n):
                if at_target[m]:
                    dest_code = codes[m]
                    break

            dwell_hours = (dep_t - arr_t) / 3600.0
            arr_dt_utc = datetime.fromtimestamp(arr_t, tz=timezone.utc)
            arr_dt_local = arr_dt_utc.astimezone(la_tz)
            callsign = _mode_or_none(g["flight_callsign"].iloc[si:ei + 1].tolist())

            # has_ground_evidence: without this, a low pass/approach/overflight through the 4 km
            # / 2000 ft AFE cylinder (never actually touching down) counts as a "visit" with a
            # tiny dwell, indistinguishable from a real touch-and-go. Flagged by an independent
            # reviewer (22% of visits had no ground evidence; PBI in particular is ~0% grounded,
            # almost entirely short low passes -- it is a weak control airport for that reason,
            # left in place but worth knowing downstream). True if any fix in the episode reports
            # on_ground, OR the episode's minimum AGL < 300 ft, OR its minimum ground speed < 40 kt.
            ep_on_ground = on_ground[si:ei + 1]
            ep_agl = alt[si:ei + 1] - elev_arr[si:ei + 1]
            ep_gs = gs_arr[si:ei + 1]
            min_agl = np.nanmin(ep_agl) if np.any(~np.isnan(ep_agl)) else np.nan
            min_gs = np.nanmin(ep_gs) if np.any(~np.isnan(ep_gs)) else np.nan
            has_ground_evidence = bool(ep_on_ground.any()
                                        or (not np.isnan(min_agl) and min_agl < 300.0)
                                        or (not np.isnan(min_gs) and min_gs < 40.0))

            row0 = g.iloc[si]
            out.append({
                "icao24": icao24,
                "registration": row0["registration"],
                "type_code": row0["type_code"],
                "desc": row0["desc"],
                "ownOp": row0["ownOp"],
                "airport": code,
                "arr_time_utc": arr_dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "dep_time_utc": (None if censored_right else
                                 datetime.fromtimestamp(dep_t, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")),
                "censored_left": censored_left,
                "censored_right": censored_right,
                "dwell_hours": round(dwell_hours, 3),
                "origin_airport": origin_code,
                "origin_distance_km": None if pd.isna(origin_dist) else round(float(origin_dist), 2),
                "dest_airport": dest_code,
                "arr_dow_local": arr_dt_local.strftime("%A"),
                "arr_hour_local": arr_dt_local.hour,
                "window_id": wid,
                # A censored visit's dwell_hours is only a LOWER BOUND (the plane was already
                # parked at window start, or still parked at window end) -- it is NOT a measured
                # dwell, so it must never be called a touch-and-go. An earlier version computed
                # this from dwell_hours alone, which flagged planes still sitting at LAS/HND/VGT
                # when the sample window ended as "touch-and-go", exactly mislabeling the long
                # casino stays this dataset exists to capture (caught by an independent reviewer:
                # 3,448 censored rows / 18% of visits were wrongly flagged before this fix).
                "is_touch_and_go": bool(dwell_hours * 60.0 < 10.0 and not censored_left and not censored_right),
                "has_ground_evidence": has_ground_evidence,
                "flight_callsign": callsign,
            })
            k = j
    return out


# ---------------------------------------------------------------- memory-safe "visits" driver
# The derivation above uses only these columns. lat, lon, year and src_date are NOT used by it, so they are
# never read (they are about a third of the bytes of every point).
VISIT_COLS = ["icao24", "registration", "type_code", "desc", "ownOp", "t_utc", "alt_ft", "on_ground", "gs",
              "nearest_airport", "nearest_dist_km", "flight_callsign"]
# The text columns among them. They are read "dictionary-encoded" (every distinct text is stored once and each
# point only holds a small number pointing to it): about 5x faster to read and 4x smaller than millions of
# separate strings. They are turned back into ordinary strings only for the points we keep.
VISIT_TEXT_COLS = ["icao24", "registration", "type_code", "desc", "ownOp", "nearest_airport", "flight_callsign"]

# A group of aircraft holds at most this many points (one aircraft is never split). Measured on the biggest window
# (W5, 24.35M points, default 4 GB guard, peak = committed memory incl. about 0.47 GB for numpy/pandas/pyarrow
# themselves): 1.5M points -> peak 1.42 GB, 1.0M -> 1.23 GB (1.36 GB with the self-check). A smaller group lowers
# the peak but re-reads the day files more often (about +3 s per group), so the total time hardly changes.
MAX_GROUP_POINTS = 1_000_000
# Each build re-derives this many aircraft per window with the plain (old) method and compares; 0 = skip the check.
CHECK_AIRCRAFT = 150


def _peak_memory_gb():
    """Peak memory this Python process has used so far, as (GB held in RAM, GB committed), or None when it
    cannot be read. 'Committed' is the number that the 4 GB memory guard (src/_memguard.py) limits.
    Uses the Windows psapi call GetProcessMemoryInfo (struct PROCESS_MEMORY_COUNTERS)."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi")
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        c = Counters()
        c.cb = ctypes.sizeof(c)
        if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            return None
        return c.PeakWorkingSetSize / 1024 ** 3, c.PeakPagefileUsage / 1024 ** 3
    except Exception:
        return None


def _aircraft_row_counts(paths):
    """How many points each aircraft (icao24) has in these day files: {icao24: n_points}.
    Reads ONLY the icao24 column, one row group (about 1M points) at a time: fast and tiny in memory."""
    counts = Counter()
    for path in paths:
        with pq.ParquetFile(path, read_dictionary=["icao24"]) as pf:
            for i in range(pf.num_row_groups):
                column = pf.read_row_group(i, columns=["icao24"]).column("icao24")
                vc = pc.value_counts(column)          # one entry per distinct icao24 with its count
                for icao24, n in zip(vc.field("values").to_pylist(), vc.field("counts").to_pylist()):
                    if icao24 is not None:            # a missing icao24 can never be a visit (old code dropped it too)
                        counts[icao24] += n
    return counts


def _split_into_groups(counts, max_points):
    """Cut the SORTED aircraft list into consecutive groups of at most max_points points (an aircraft is never
    split, its points must stay together). Because the groups are consecutive ranges of the sorted ids,
    handling them in order gives the visits in the same order as one big sort over the whole window would."""
    groups, current, current_points = [], [], 0
    for icao24 in sorted(counts):
        if current and current_points + counts[icao24] > max_points:
            groups.append(current)
            current, current_points = [], 0
        current.append(icao24)
        current_points += counts[icao24]
    if current:
        groups.append(current)
    return groups


def _dictionaries_to_text(table):
    """Turn the dictionary-encoded columns of a (small, already filtered) table back into ordinary text columns,
    so pandas gets the same plain 'str' columns that pd.read_parquet gave the old code."""
    columns = []
    for name in table.column_names:
        column = table[name]
        if pa.types.is_dictionary(column.type):
            column = column.cast(pa.large_string())
        columns.append(column)
    return pa.Table.from_arrays(columns, names=table.column_names)


def _read_points_for_aircraft(paths, aircraft):
    """DataFrame with every point of the given aircraft from the day files, in the same order the old code had
    after pd.concat (day by day, file order inside a day). Reads one row group (about 1M points) at a time and keeps
    only the wanted aircraft, so memory stays small however big the window is."""
    wanted = pa.array(aircraft, type=pa.large_string())
    pieces = []
    for path in paths:                                         # day order, as in the old pd.concat(frames)
        with pq.ParquetFile(path, read_dictionary=VISIT_TEXT_COLS) as pf:
            for i in range(pf.num_row_groups):
                part = pf.read_row_group(i, columns=VISIT_COLS)
                part = part.filter(pc.is_in(part["icao24"], value_set=wanted))
                if part.num_rows:
                    pieces.append(_dictionaries_to_text(part))
    if not pieces:
        return pd.DataFrame(columns=VISIT_COLS)
    return pa.concat_tables(pieces).to_pandas()


def _check_sample(wid, paths, all_aircraft, rows, n_check):
    """Safety net for the grouped method. Take n_check aircraft spread evenly over the window, derive their visits
    the PLAIN way (this is the old method: every point of those aircraft from the day files in one DataFrame,
    all columns, ordinary pandas read) and require the result to equal what the grouped method produced for them.
    Raises RuntimeError on any difference, so a bad build can never replace the good files."""
    if n_check <= 0 or not all_aircraft:
        return
    step = max(1, len(all_aircraft) // n_check)
    sample = all_aircraft[::step][:n_check]
    # plain read: ALL 16 columns, ordinary (not dictionary) strings, one DataFrame holding all sampled aircraft.
    # (pd.read_parquet(filters=...) would give the same frame but peaks at 1.8 GB; going one row group at a
    # time keeps this check light.)
    wanted = pa.array(sample, type=pa.large_string())
    frames = []
    for path in paths:
        with pq.ParquetFile(path) as pf:
            for i in range(pf.num_row_groups):
                part = pf.read_row_group(i)
                part = part.filter(pc.is_in(part["icao24"], value_set=wanted))
                if part.num_rows:
                    frames.append(part.to_pandas())
    plain_rows = derive_visits_for_window(wid, pd.concat(frames, ignore_index=True))
    frames = None
    sample_set = set(sample)
    grouped_rows = [r for r in rows if r["icao24"] in sample_set]
    if not pd.DataFrame(plain_rows).equals(pd.DataFrame(grouped_rows)):
        raise RuntimeError(f"[{wid}] SELF-CHECK FAILED: the grouped method and the plain method disagree for the "
                           f"{len(sample)} sampled aircraft ({len(grouped_rows)} vs {len(plain_rows)} visits). "
                           "Nothing was written.")
    print(f"[{wid}] self-check OK: {len(sample)} sampled aircraft, {len(plain_rows)} visits identical to the "
          "plain method", flush=True)


def derive_visits_in_groups(wid, paths, max_points=MAX_GROUP_POINTS, n_check=CHECK_AIRCRAFT):
    """All visit rows of window wid, derived group of aircraft by group of aircraft (memory-safe).
    paths = the existing day files of the window, in day order. Same rows, same order as the old
    derive_visits_for_window(wid, <whole window DataFrame>)."""
    counts = _aircraft_row_counts(paths)
    all_aircraft = sorted(counts)
    groups = _split_into_groups(counts, max_points)
    print(f"[{wid}] {sum(counts.values()):,} points of {len(all_aircraft):,} aircraft -> {len(groups)} group(s) "
          f"of at most {max_points:,} points", flush=True)
    rows = []
    for number, aircraft in enumerate(groups, start=1):
        t0 = time.time()
        points = _read_points_for_aircraft(paths, aircraft)
        expected = sum(counts[a] for a in aircraft)
        if len(points) != expected:      # every point of every aircraft in the group must have been read
            raise RuntimeError(f"[{wid}] group {number}: read {len(points)} points but expected {expected}")
        group_rows = derive_visits_for_window(wid, points)
        rows.extend(group_rows)
        n_points = len(points)
        points = None                    # free this group's points before the next group is read
        gc.collect()
        pa.default_memory_pool().release_unused()
        peak = _peak_memory_gb()
        print(f"  [{wid}] group {number}/{len(groups)}: {len(aircraft)} aircraft, {n_points:,} points -> "
              f"{len(group_rows)} visits ({time.time() - t0:.1f} s"
              f"{'' if peak is None else f', peak memory so far {peak[1]:.2f} GB'})", flush=True)
    _check_sample(wid, paths, all_aircraft, rows, n_check)
    return rows


def _write_json_atomically(path, obj):
    """Write obj as JSON next to `path` under a temporary name, then swap it in (os.replace is atomic)."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def cmd_visits(args):
    wanted = list(WINDOWS) if not args.windows else [w.strip() for w in args.windows.split(",")]
    unknown = [w for w in wanted if w not in WINDOWS]
    if unknown:
        raise SystemExit(f"unknown window(s) {unknown}; choose from {list(WINDOWS)}")
    wanted = [w for w in WINDOWS if w in wanted]                 # keep the standard window order
    if args.out is None and len(wanted) < len(WINDOWS):
        # visits.csv always holds ALL windows; a partial run must not replace it
        raise SystemExit("a partial run (--windows) must write somewhere else: add --out PATH")
    out_csv = VISITS_CSV if args.out is None else Path(args.out)
    tmp_csv = out_csv.with_name(out_csv.name + ".tmp")
    t_start = time.time()
    if tmp_csv.exists():
        tmp_csv.unlink()                                         # left over from an earlier crashed run

    coverage = {}
    n_rows = 0
    try:
        for wid in wanted:
            days = window_days(wid)
            paths, have, missing = [], [], []
            for d in days:
                p = POINTS_DIR / f"{d.isoformat()}.parquet"
                if p.exists():
                    paths.append(p)
                    have.append(d.isoformat())
                else:
                    missing.append(d.isoformat())
            coverage[wid] = {"have": have, "missing": missing}
            if not paths:
                print(f"[{wid}] no points data yet -> skipped")
                continue
            rows = derive_visits_in_groups(wid, paths, args.group_points, args.check)
            print(f"[{wid}] {len(have)}/{len(days)} days available -> {len(rows)} visits "
                  f"({len(missing)} days missing: {missing})", flush=True)
            if rows:
                # append this window's rows to the temporary file (header only once), then forget them
                pd.DataFrame(rows).to_csv(tmp_csv, mode="a", header=(n_rows == 0), index=False)
                n_rows += len(rows)
    except BaseException:
        if tmp_csv.exists():
            tmp_csv.unlink()                                     # the good old visits.csv stays untouched
        raise

    if n_rows == 0:
        print("No visits derived (no points data yet). Run the 'points' stage first.")
        return
    try:
        os.replace(tmp_csv, out_csv)                             # atomic swap: never a half-written visits.csv
    except PermissionError:
        # Windows refuses to replace a file that another program (Excel, an editor...) has open
        raise SystemExit(f"Could not replace {out_csv} (is it open in another program?). The finished result "
                         f"is kept in {tmp_csv}: close the other program and rename that file by hand.")
    print(f"Wrote {out_csv} ({n_rows} visit rows)")
    if args.out is None:
        _write_json_atomically(ADSB_DIR / "_window_coverage.json", coverage)
        print(f"Wrote {ADSB_DIR / '_window_coverage.json'}")
    else:
        print("(test run with --out: data/adsb/_window_coverage.json not touched)")
    peak = _peak_memory_gb()
    guard = _memguard.status()
    if peak is not None:
        print(f"Peak memory of this run: {peak[1]:.2f} GB committed ({peak[0]:.2f} GB in RAM); "
              f"memory guard cap {guard.get('limit_gb')} GB per process; total time {time.time() - t_start:.0f} s")


# ---------------------------------------------------------------- TFMSC cross-check (validate only)
_TD_RE = re.compile(r"<td[^>]*>(.*?)</td>", re.S)
_TAG_RE = re.compile(r"<[^>]+>")


def _cell_text(html):
    return _TAG_RE.sub("", html).strip()


def parse_tfmsc_days(target_dates_mdy, airports=("LAS", "HND", "VGT")):
    """
    Stream-parse the 479MB TFMSC HTML table ONCE, keeping only rows whose
    Date column is in `target_dates_mdy` (a set of 'mm/dd/yyyy' strings) and
    whose Airport column starts with one of `airports`. Never loads the
    whole file into the DOM: reads line by line, buffers only the current
    <tr>...</tr> block. Skips Sub-Total/Total rows (they don't have 13 <td>
    of per-type detail).
    """
    rows = []
    buf = []
    in_row = False
    t0 = time.time()
    n_lines = 0
    with open(TFMSC_VEGAS_HTML, "r", encoding="iso-8859-1", errors="replace") as f:
        for line in f:
            n_lines += 1
            if "<tr>" in line:
                in_row = True
                buf = [line]
                continue
            if in_row:
                buf.append(line)
                if "</tr>" in line:
                    in_row = False
                    block = "".join(buf)
                    tds = _TD_RE.findall(block)
                    if len(tds) == 13:
                        date_txt = _cell_text(tds[2])
                        if date_txt in target_dates_mdy:
                            airport_txt = _cell_text(tds[1])
                            code = airport_txt.split("-")[0].strip()
                            if code in airports:
                                rows.append({
                                    "airport": code,
                                    "date_mdy": date_txt,
                                    "flight_type": _cell_text(tds[3]),
                                    "weight_class": _cell_text(tds[4]),
                                    "aircraft_type_raw": _cell_text(tds[5]),
                                    "departures": _cell_text(tds[6]),
                                    "arrivals": _cell_text(tds[7]),
                                })
    elapsed = time.time() - t0
    print(f"[tfmsc] scanned {n_lines:,} lines of {TFMSC_VEGAS_HTML.name} in {elapsed:.0f}s "
          f"-> {len(rows)} matching rows")
    df = pd.DataFrame(rows)
    if not df.empty:
        df["ac_code"] = df["aircraft_type_raw"].str.split("-").str[0].str.strip()
        df["arrivals"] = pd.to_numeric(df["arrivals"], errors="coerce").fillna(0).astype(int)
        df["departures"] = pd.to_numeric(df["departures"], errors="coerce").fillna(0).astype(int)
    return df


def cmd_validate(args):
    if not VISITS_CSV.exists():
        print("No visits.csv yet -- run `visits` mode first.")
        return
    v = pd.read_csv(VISITS_CSV, parse_dates=["arr_time_utc", "dep_time_utc"])

    print("\n=== visits per airport per window ===")
    print(v.pivot_table(index="airport", columns="window_id", values="icao24",
                         aggfunc="count", fill_value=0))

    print("\n=== median dwell (hours) by aircraft type (top 15 by count) ===")
    g = v.groupby("type_code")["dwell_hours"]
    top_types = v["type_code"].value_counts().head(15).index
    med = g.median().loc[top_types]
    cnt = g.count().loc[top_types]
    print(pd.DataFrame({"n_visits": cnt, "median_dwell_hours": med.round(2)}))

    if AIRCRAFT_CLASSES_CSV.exists():
        ac = pd.read_csv(AIRCRAFT_CLASSES_CSV)
        v2 = v.merge(ac[["ac_code", "is_bizjet"]], left_on="type_code", right_on="ac_code", how="left")
        v2["is_bizjet"] = v2["is_bizjet"].fillna(0).astype(int)
        print("\n=== median dwell (hours), bizjet vs non-bizjet (by data/aircraft_classes.csv) ===")
        print(v2.groupby("is_bizjet")["dwell_hours"].agg(["count", "median"]))

    print("\n=== spot-check: 5 example visits (raw points) ===")
    sample = v.sort_values("dwell_hours", ascending=False).head(5)
    for _, r in sample.iterrows():
        print(f"\nicao24={r['icao24']} reg={r['registration']} type={r['type_code']} "
              f"airport={r['airport']} window={r['window_id']} "
              f"arr={r['arr_time_utc']} dep={r['dep_time_utc']} dwell_h={r['dwell_hours']}")
        day = pd.Timestamp(r["arr_time_utc"]).date().isoformat()
        p = POINTS_DIR / f"{day}.parquet"
        if p.exists():
            # read only this aircraft and only the columns printed below (a whole day is 3.6M points)
            pts = pd.read_parquet(p, filters=[("icao24", "==", r["icao24"])],
                                  columns=["icao24", "t_utc", "lat", "lon", "alt_ft", "on_ground",
                                           "nearest_airport", "nearest_dist_km"])
            pts = pts[pts["icao24"] == r["icao24"]].sort_values("t_utc")
            arr_ts = pd.Timestamp(r["arr_time_utc"]).timestamp()
            dep_ts = pd.Timestamp(r["dep_time_utc"]).timestamp() if pd.notna(r["dep_time_utc"]) else pts["t_utc"].max()
            during = pts[(pts["t_utc"] >= arr_ts - 60) & (pts["t_utc"] <= dep_ts + 60)]
            print(f"  -> {len(during)} raw points during this visit (showing up to 8, evenly spaced):")
            if len(during) > 8:
                during = during.iloc[np.linspace(0, len(during) - 1, 8).astype(int)]
            print(during[["t_utc", "lat", "lon", "alt_ft", "on_ground", "nearest_airport", "nearest_dist_km"]]
                  .to_string(index=False))
        else:
            print(f"  (points file for {day} not found - may span a day whose parquet was pruned)")

    print("\n=== ADS-B vs TFMSC daily arrival cross-check (LAS/HND/VGT) ===")
    done_days = sorted(p.stem for p in POINTS_DIR.glob("*.parquet"))
    if not done_days:
        print("No points parquet files found.")
        return
    done_set = set(done_days)

    v["arr_date_local"] = pd.to_datetime(v["arr_time_utc"], utc=True).dt.tz_convert(
        "America/Los_Angeles").dt.strftime("%Y-%m-%d")
    v_target = v[v["airport"].isin(["LAS", "HND", "VGT"])]

    # A LOCAL (Pacific) calendar day spans two UTC calendar days (UTC-7/-8), so it is only
    # "fully covered" by our per-UTC-day downloads if BOTH underlying UTC days were
    # downloaded. Comparing TFMSC (which counts by local day) to ADS-B on a day that's only
    # half-covered would understate ADS-B for no real reason, so those edge days are dropped
    # from the apples-to-apples comparison (they still exist in visits.csv, just not here).
    local_days_seen = sorted(v_target["arr_date_local"].unique())
    fully_covered = []
    for ld in local_days_seen:
        d0 = date.fromisoformat(ld)
        if d0.isoformat() in done_set and (d0 + timedelta(days=1)).isoformat() in done_set:
            fully_covered.append(ld)
    dropped = sorted(set(local_days_seen) - set(fully_covered))
    if dropped:
        print(f"(dropping {len(dropped)} UTC-day-boundary-partial local date(s) from the comparison: {dropped})")
    v_target = v_target[v_target["arr_date_local"].isin(fully_covered)]

    mdy = {datetime.fromisoformat(d).strftime("%m/%d/%Y") for d in fully_covered}
    tfmsc = parse_tfmsc_days(mdy)
    if tfmsc.empty:
        print("No matching TFMSC rows found for these days (unexpected -- check date format).")
        return
    ac = pd.read_csv(AIRCRAFT_CLASSES_CSV) if AIRCRAFT_CLASSES_CSV.exists() else None
    bizjet_codes = set(ac.loc[ac["is_bizjet"] == 1, "ac_code"]) if ac is not None else set()
    tfmsc["date_iso"] = pd.to_datetime(tfmsc["date_mdy"], format="%m/%d/%Y").dt.strftime("%Y-%m-%d")
    tfmsc_daily = tfmsc.groupby(["date_iso", "airport"])["arrivals"].sum().rename("tfmsc_arrivals_all")
    tfmsc_biz = (tfmsc[tfmsc["ac_code"].isin(bizjet_codes)]
                 .groupby(["date_iso", "airport"])["arrivals"].sum().rename("tfmsc_arrivals_bizjet"))

    # Real arrivals only: a visit with censored_left==True means the aircraft was ALREADY on the
    # ground when our window/download started (we never saw it arrive), so counting it as an
    # "arrival" inflates ADS-B vs. TFMSC for no real reason -- caught by an independent reviewer
    # (52 of 110 extra counts on 2024-11-18 alone were censored_left rows). Excluded here, matching
    # tests/test_casino_adsb.py::test_tfmsc_bizjet_order_of_magnitude's own definition of "arrival".
    v_arr = v_target[~v_target["censored_left"]]
    adsb_daily = v_arr.groupby(["arr_date_local", "airport"])["icao24"].count().rename("adsb_arrivals_all")
    adsb_biz = None
    adsb_biz_grounded = None
    if ac is not None:
        v_arr = v_arr.merge(ac[["ac_code", "is_bizjet"]], left_on="type_code", right_on="ac_code", how="left")
        biz_rows = v_arr[v_arr["is_bizjet"] == 1]
        adsb_biz = biz_rows.groupby(["arr_date_local", "airport"])["icao24"].count().rename("adsb_arrivals_bizjet")
        # Stricter variant: also require at least one on-ground / low / slow fix during the visit,
        # so a low pass or overflight through the 4 km cylinder (never actually landing) isn't
        # counted as an "arrival" either (22% of all visits have no ground evidence at all).
        if "has_ground_evidence" in biz_rows.columns:
            adsb_biz_grounded = (biz_rows[biz_rows["has_ground_evidence"].astype(bool)]
                                  .groupby(["arr_date_local", "airport"])["icao24"].count()
                                  .rename("adsb_arrivals_bizjet_grounded"))

    cmp_df = pd.concat([tfmsc_daily, tfmsc_biz, adsb_daily, adsb_biz, adsb_biz_grounded], axis=1).fillna(0)
    print(cmp_df.to_string())
    if "adsb_arrivals_bizjet" in cmp_df and cmp_df["tfmsc_arrivals_bizjet"].sum() > 0:
        tf_biz = cmp_df["tfmsc_arrivals_bizjet"].sum()
        ratio = cmp_df["adsb_arrivals_bizjet"].sum() / tf_biz
        print(f"\nTOTAL bizjet arrival ratio ADS-B / TFMSC across these days+airports (excludes "
              f"censored_left, i.e. planes already parked before the window): {ratio:.2f}"
              f"  (ADS-B={cmp_df['adsb_arrivals_bizjet'].sum():.0f}, TFMSC={tf_biz:.0f})"
              "\n(TFMSC counts IFR only; ADS-B also catches VFR arrivals, so ratio >= 1 is expected.)")
        if adsb_biz_grounded is not None:
            ratio_g = cmp_df["adsb_arrivals_bizjet_grounded"].sum() / tf_biz
            print(f"Stricter ratio (also requires ground evidence, excludes low passes/overflights): "
                  f"{ratio_g:.2f}  (ADS-B={cmp_df['adsb_arrivals_bizjet_grounded'].sum():.0f}, TFMSC={tf_biz:.0f})")


def cmd_status(args):
    rows = []
    for wid, (start_s, end_s, label) in WINDOWS.items():
        for d in window_days(wid):
            sp = STATUS_DIR / f"{d.isoformat()}.json"
            st = json.loads(sp.read_text())["status"] if sp.exists() else "not_started"
            rows.append({"window": wid, "label": label, "date": d.isoformat(), "status": st})
    df = pd.DataFrame(rows)
    print(df.pivot_table(index="window", columns="status", values="date", aggfunc="count", fill_value=0))
    print()
    for wid in WINDOWS:
        sub = df[df["window"] == wid]
        print(wid, dict(zip(sub["date"], sub["status"])))


# ---------------------------------------------------------------- CLI
def parse_days_arg(args):
    if args.window:
        return [(args.window, d) for d in window_days(args.window)]
    if args.days:
        return [(None, date.fromisoformat(s.strip())) for s in args.days.split(",")]
    if args.all_days:
        return all_days_priority_order()
    raise SystemExit("points mode needs one of --window / --days / --all-days")


def cmd_points(args):
    import multiprocessing as mp

    todo = parse_days_arg(args)
    print(f"Processing {len(todo)} day(s): {[d.isoformat() for _, d in todo]}")
    t0 = time.time()
    with mp.Pool(processes=args.workers) as pool:
        for wid, d in todo:
            if args.max_seconds and (time.time() - t0) > args.max_seconds:
                print(f"[budget] hit --max-seconds={args.max_seconds}, stopping before {d.isoformat()}")
                break
            process_day(d, pool, force=args.force, limit_members=args.limit_members)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="mode", required=True)

    pp = sub.add_parser("points", help="download+filter one or more days (resumable)")
    pp.add_argument("--window", choices=list(WINDOWS), default=None)
    pp.add_argument("--days", default=None, help="comma-separated YYYY-MM-DD list")
    pp.add_argument("--all-days", action="store_true", help="all 48 pre-registered days, priority order")
    pp.add_argument("--workers", type=int, default=8)
    pp.add_argument("--force", action="store_true", help="redo days even if already marked done")
    pp.add_argument("--max-seconds", type=float, default=None, help="stop starting new days after this long")
    pp.add_argument("--limit-members", type=int, default=None,
                    help="debug: stop a day early after N trace files and store nothing")
    pp.set_defaults(func=cmd_points)

    vp = sub.add_parser("visits", help="derive visits.csv from whatever points/*.parquet exist (memory-safe)")
    vp.add_argument("--windows", default=None,
                    help="comma-separated window ids, e.g. W5 (default: all 6). A partial run needs --out")
    vp.add_argument("--out", default=None,
                    help="write the CSV here instead of data/adsb/visits.csv (test runs; leaves data/adsb alone)")
    vp.add_argument("--group-points", type=int, default=MAX_GROUP_POINTS,
                    help="max points per group of aircraft (memory knob; the result does not depend on it)")
    vp.add_argument("--check", type=int, default=CHECK_AIRCRAFT,
                    help="aircraft per window re-derived with the plain method as a self-check (0 = skip)")
    vp.set_defaults(func=cmd_visits)

    va = sub.add_parser("validate", help="print validation report")
    va.set_defaults(func=cmd_validate)

    st = sub.add_parser("status", help="show which days are done / missing / errored")
    st.set_defaults(func=cmd_status)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
