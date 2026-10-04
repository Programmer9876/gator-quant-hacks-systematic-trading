"""
step0n4_opensky_coverage.py
===========================
OpenSky round 2 (D42) analysis: what a live flight database (OpenSky) sees compared with
the FAA's own counts (TFMSC), and what private-jet traffic looked like in Las Vegas while
the casinos were closed (April 2020) and reopening (June 2020).

DESCRIPTIVE ONLY.  Nothing here feeds the strategy, and the casino-plane classifier is NOT
refit (D42).  Dates are limited to 2024-12-31 or earlier (D20 / D37): the TFMSC file is read
with a "date <= 2024-12-31" filter, so later rows are never loaded.

Reads (read-only):
  data/raw/opensky/<endpoint>_<ICAO>_<start>_<end>.json   cached OpenSky chunks, windows P1-P10
  data/raw/opensky/aircraftDatabase.csv                   OpenSky aircraft database (icao24 -> type code)
  data/tfmsc_daily_by_class.parquet                       FAA TFMSC daily counts by aircraft type
Writes (this job's own files):
  results/tables/opensky_faa_coverage.csv     one row per sampled day / airport / direction / class, then summaries
  results/tables/opensky_covid_snapshot.csv   closure (2020-04-15/16) and reopening (2020-06-04/05) vs baselines
  results/opensky_round2.md                   plain-English findings; every number is read back from the two tables

SAME AIRCRAFT-TYPE MAPPING AS THE VISITS BUILDER
  classify_aircraft() in src/step0n_opensky_visits.py (line ~229) turns an ICAO type code into
  airline / bizjet / turboprop / other-unknown using the sets AIRLINE_TYPECODES,
  BIZJET_TYPECODES and TURBOPROP_TYPECODES.  It is IMPORTED here, not copied, and used on
  BOTH sides: for OpenSky the type code comes from the OpenSky aircraft database exactly as
  the builder's finalize_visits_schema() joins it (icao24 -> "typecode"); for TFMSC the
  type code is its own ac_code column.  So "bizjet" means the same list of aircraft types in
  both sources.  That list is a rough one (40 codes), so a second TFMSC-only class,
  tfmsc_bizjet_buckets, counts every aircraft in the four business-jet buckets of
  data/ref/type_class_map.csv to show how much of FAA's business-jet traffic the list covers.

HOW THE TWO SOURCES COUNT (why the ratio is not expected to be 1)
  * TFMSC counts IFR flights: flights with a filed instrument flight plan that the FAA's
    en-route computers captured.  The FAA says "Most VFR and some non-enroute IFR traffic is
    excluded" and that TFMS "may exclude certain flights that do not enter the enroute airspace
    and other low-altitude flights".
  * OpenSky counts what its volunteer receivers heard.  An aircraft appears only if it
    transmits ADS-B (or Mode S) and a receiver was in range, and OpenSky assigns each flight
    to an airport itself (estArrivalAirport / estDepartureAirport, an estimate from the
    last / first position seen near the airport).  VFR flights, helicopters and pattern work
    ARE seen when they carry a transponder, but flights over receiver gaps, aircraft without
    ADS-B Out, and aircraft hiding their identity are not.
  So at an IFR-heavy airport (LAS) the ratio is near 1; at general-aviation fields (HND, VGT)
  it is far above 1 because OpenSky also sees the VFR traffic TFMSC leaves out.

DATE ALIGNMENT (a finding of this job)
  OpenSky chunks are UTC days.  The FAA pages we could read do not say which time zone the
  TFMSC "date" uses, so we tested it: counting OpenSky arrivals by LOCAL (America/Los_Angeles)
  day lines up with TFMSC clearly better than counting by UTC day (the daily ratio at LAS
  scatters by about 5% instead of 9%, see the cv_daily_ratio columns).  Both are in the table:
      opensky_utc    = arrivals in the UTC calendar day  (the cache / visits-builder convention)
      opensky_local  = arrivals in the local calendar day, only when the whole local day was fetched
  ratio_local is the better-aligned number; ratio_utc is kept for comparison and because the
  2-day slices fetched for P7 / P8 hold only one complete local day each.

Sources (accessed 2026-10-03):
  FAA ASPMHelp, TFMSC overview and data limitations: https://www.aspm.faa.gov/aspmhelp/index/TFMSC.html
  FAA ASPMHelp, TFMSC definitions of variables:      https://www.aspm.faa.gov/aspmhelp/index/TFMSC__Definitions_of_Variables.html
  FAA ASPM TFMSC Airport report (the data source):   https://www.aspm.faa.gov/tfms/sys/Airport.asp
  OpenSky REST API documentation:                    https://openskynetwork.github.io/opensky-api/rest.html
  OpenSky API intro and terms of use:                https://openskynetwork.github.io/opensky-api/index.html

Run (from the project root):   python -m src.step0n4_opensky_coverage
"""
from __future__ import annotations

import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

# The SAME aircraft-type mapping and aircraft-database join the visits builder uses.
from src.step0n_opensky_visits import (AIRLINE_TYPECODES, BIZJET_TYPECODES, PRIORITY_WINDOWS, TURBOPROP_TYPECODES,
                                       classify_aircraft, load_aircraft_lookup, load_extra_windows)
from src import step0n3_opensky_round2 as round2
from src.step0n3_opensky_round2 import (AIRPORTS, ENDPOINTS, LAST_ALLOWED_DATE, RAW_OPENSKY, WINDOWS as ROUND2_WINDOWS,
                                        cache_path, chunk_date_range, epoch_bounds)

ROOT = Path(__file__).resolve().parents[1]
TFMSC_PATH = ROOT / "data" / "tfmsc_daily_by_class.parquet"
LEDGER_PATH = RAW_OPENSKY / "credit_log.csv"
OUT_COVERAGE = ROOT / "results" / "tables" / "opensky_faa_coverage.csv"
OUT_SNAPSHOT = ROOT / "results" / "tables" / "opensky_covid_snapshot.csv"
OUT_REPORT = ROOT / "results" / "opensky_round2.md"

LOCAL_TZ = ZoneInfo("America/Los_Angeles")       # Las Vegas; same zone the visits builder uses
ICAO_TO_FAA = {"KLAS": "LAS", "KHND": "HND", "KVGT": "VGT"}
FAA_TO_ICAO = {v: k for k, v in ICAO_TO_FAA.items()}

# Class names used in the tables.  "all" and "bizjet_turboprop" are sums of the four basic classes.
BASIC_CLASSES = ["airline", "bizjet", "turboprop", "other_unknown"]
CLASSES = ["all", "airline", "bizjet", "turboprop", "bizjet_turboprop", "other_unknown"]
TFMSC_ONLY = "tfmsc_bizjet_buckets"
CLASS_ORDER = {c: i for i, c in enumerate(CLASSES + [TFMSC_ONLY])}
CLASS_NAME = {"airline": "airline", "bizjet": "bizjet", "turboprop": "turboprop", "other/unknown": "other_unknown"}
TFMSC_BIZJET_BUCKETS = ["light_jet", "midsize_bizjet", "large_bizjet", "longrange_bizjet"]

LOW_COVERAGE_SHARE = 0.25     # same rule as the visits builder: a day under 25% of the window's median day
MIN_DAYS_FOR_FLAG = 4         # a 2-day slice has no meaningful median

# COVID snapshot (D42): two event slices, compared with the same weekdays of the P4 spring-2019 baseline.
BASELINE_WINDOW = "P4_apr2019_baseline"
EVENTS = [
    ("P7_apr2020_closed", "casinos closed", [date(2020, 4, 15), date(2020, 4, 16)]),
    ("P8_jun2020_reopening", "casinos reopening", [date(2020, 6, 4), date(2020, 6, 5)]),
]


# --------------------------------------------------------------------------------- #
# 1. Read the cached OpenSky chunks
# --------------------------------------------------------------------------------- #
def all_windows() -> list:
    """P1-P3 (builder), P4-P5 (step0n2, via _extra_windows.json) and P6-P10 (round 2): (id, start, end)."""
    wins = [(w, s, e) for (w, s, e) in PRIORITY_WINDOWS] + list(load_extra_windows())
    wins += [(w.window_id, w.start, w.end) for w in ROUND2_WINDOWS]
    return wins


def read_cached(windows, cache_dir: Path = RAW_OPENSKY):
    """Read every PLANNED chunk that is on disk.  (The extra calibration chunk
    arrival_KHND_2019-11-14_2019-11-15.json belongs to no window and is ignored.)
    Returns (records, spans):
      records: window_id, airport (ICAO), direction, icao24, ts, callsign
               (ts = lastSeen for arrivals, firstSeen for departures)
      spans:   window_id, airport, direction, chunk_start, chunk_end, n_planned
               (n_planned = chunks planned for that window)
    A record outside its own chunk's [begin, end) is dropped so no flight is ever counted twice."""
    recs, spans = [], []
    for window_id, start, end in windows:
        chunks = list(chunk_date_range(start, end))
        for airport in AIRPORTS:
            for direction in ENDPOINTS:
                for cs, ce in chunks:
                    p = cache_path(direction, airport, cs, ce, cache_dir)
                    if not p.exists():
                        continue
                    spans.append((window_id, airport, direction, cs, ce, len(chunks)))
                    lo, hi = epoch_bounds(cs, ce)
                    key = "lastSeen" if direction == "arrival" else "firstSeen"
                    for f in json.loads(p.read_text()):
                        ts, icao24 = f.get(key), f.get("icao24")
                        if ts is None or icao24 is None or not (lo <= ts < hi):
                            continue
                        recs.append((window_id, airport, direction, icao24.lower(), int(ts),
                                     (f.get("callsign") or "").strip()))
    records = pd.DataFrame(recs, columns=["window_id", "airport", "direction", "icao24", "ts", "callsign"])
    span_df = pd.DataFrame(spans, columns=["window_id", "airport", "direction", "chunk_start", "chunk_end", "n_planned"])
    return records, span_df


def add_classes(records: pd.DataFrame, lookup_fn=load_aircraft_lookup) -> pd.DataFrame:
    """Add typecode and cls (airline / bizjet / turboprop / other_unknown) using the visits builder's mapping."""
    out = records.copy()
    if out.empty:
        out["typecode"], out["cls"] = pd.Series(dtype=object), pd.Series(dtype=object)
        return out
    lk = lookup_fn(set(out["icao24"]), allow_network=False)       # reads the cached database, never the network
    out["typecode"] = out["icao24"].map(lk["typecode"])
    cls_of = {t: CLASS_NAME[classify_aircraft(t)] for t in out["typecode"].dropna().unique()}  # one call per distinct code
    out["cls"] = out["typecode"].map(cls_of).fillna("other_unknown")   # no type code -> other_unknown, as in the builder
    return out


# --------------------------------------------------------------------------------- #
# 2. OpenSky counts per day (UTC day and local day)
# --------------------------------------------------------------------------------- #
def local_day_is_covered(d: date, covered_utc_dates: set, tz=LOCAL_TZ) -> bool:
    """True when every UTC date that the local calendar day d touches was fetched."""
    nxt = d + timedelta(days=1)
    start = datetime(d.year, d.month, d.day, tzinfo=tz).astimezone(timezone.utc)
    end = datetime(nxt.year, nxt.month, nxt.day, tzinfo=tz).astimezone(timezone.utc)
    cur, last = start.date(), (end - timedelta(seconds=1)).date()
    while cur <= last:
        if cur not in covered_utc_dates:
            return False
        cur += timedelta(days=1)
    return True


def opensky_daily(records: pd.DataFrame, spans: pd.DataFrame):
    """One row per (window, airport, direction, date, basic class) for every UTC date that was fetched.
      opensky_utc   = records in that UTC day
      opensky_local = records in that LOCAL day, NaN unless the whole local day was fetched
      window_chunks = 'cached/planned' chunks of that window (shows partial windows)
    Also returns known: {(airport, direction, date): records with a known type code} (UTC day)."""
    rec = records.copy()
    t = pd.to_datetime(rec["ts"], unit="s", utc=True)
    rec["utc_date"] = t.dt.date
    rec["local_date"] = t.dt.tz_convert(LOCAL_TZ).dt.date
    utc_n = rec.groupby(["airport", "direction", "utc_date", "cls"]).size().to_dict()
    loc_n = rec.groupby(["airport", "direction", "local_date", "cls"]).size().to_dict()
    known = rec[rec["typecode"].notna()].groupby(["airport", "direction", "utc_date"]).size().to_dict()

    rows = []
    for (airport, direction), grp in spans.groupby(["airport", "direction"]):
        covered = set()
        for r in grp.itertuples():
            covered.update(r.chunk_start + timedelta(days=i) for i in range((r.chunk_end - r.chunk_start).days + 1))
        cached = grp.groupby("window_id").size().to_dict()
        planned = grp.groupby("window_id")["n_planned"].first().to_dict()
        for r in grp.itertuples():
            for i in range((r.chunk_end - r.chunk_start).days + 1):
                d = r.chunk_start + timedelta(days=i)
                full = local_day_is_covered(d, covered)
                for cls in BASIC_CLASSES:
                    rows.append({"window_id": r.window_id, "airport": airport, "direction": direction, "date": d,
                                 "class": cls, "opensky_utc": utc_n.get((airport, direction, d, cls), 0),
                                 "opensky_local": loc_n.get((airport, direction, d, cls), 0) if full else np.nan,
                                 "window_chunks": f"{cached[r.window_id]}/{planned[r.window_id]}"})
    return pd.DataFrame(rows), known


def add_combined_classes(df: pd.DataFrame, value_cols: list, key_cols: list) -> pd.DataFrame:
    """Append 'all' (the four basic classes) and 'bizjet_turboprop' rows, summing value_cols.
    NaN stays NaN (min_count=1): a day with no local-day count has none for the combined rows either."""
    basic = df[df["class"].isin(BASIC_CLASSES)]
    parts = [df]
    for names, label in ((BASIC_CLASSES, "all"), (["bizjet", "turboprop"], "bizjet_turboprop")):
        s = basic[basic["class"].isin(names)].groupby(key_cols, as_index=False)[value_cols].sum(min_count=1)
        s["class"] = label
        parts.append(s)
    return pd.concat(parts, ignore_index=True)


# --------------------------------------------------------------------------------- #
# 3. FAA TFMSC daily counts, classified with the same mapping
# --------------------------------------------------------------------------------- #
def load_tfmsc(path: Path = TFMSC_PATH) -> pd.DataFrame:
    """TFMSC rows up to LAST_ALLOWED_DATE only (the filter is applied while reading), plus
       cls = classify_aircraft(ac_code): the same mapping OpenSky's type codes go through.
    TFMSC's own bucket (column type_class, from data/ref/type_class_map.csv) is kept as is."""
    df = pd.read_parquet(path, filters=[("date", "<=", pd.Timestamp(LAST_ALLOWED_DATE))])
    assert df["date"].max() <= pd.Timestamp(LAST_ALLOWED_DATE), "TFMSC rows after 2024-12-31 must never be loaded"
    df["date"] = df["date"].dt.date
    cls_of = {c: CLASS_NAME[classify_aircraft(c)] for c in df["ac_code"].unique()}
    df["cls"] = df["ac_code"].map(cls_of)
    return df


def tfmsc_daily(tf: pd.DataFrame, dates: set) -> pd.DataFrame:
    """TFMSC arrivals / departures per (airport ICAO, direction, date, class) for the sampled dates,
    including the combined classes and the TFMSC-only class tfmsc_bizjet_buckets."""
    sub = tf[tf["date"].isin(dates) & tf["airport"].isin(FAA_TO_ICAO)]
    parts = []
    for direction, col in (("arrival", "arrivals"), ("departure", "departures")):
        basic = sub.groupby(["airport", "date", "cls"], as_index=False)[col].sum()
        buckets = sub[sub["type_class"].isin(TFMSC_BIZJET_BUCKETS)].groupby(["airport", "date"], as_index=False)[col].sum()
        buckets["cls"] = TFMSC_ONLY
        both = pd.concat([basic, buckets], ignore_index=True).rename(columns={col: "tfmsc", "cls": "class"})
        both["direction"] = direction
        parts.append(both)
    out = pd.concat(parts, ignore_index=True)
    out["airport"] = out["airport"].map(FAA_TO_ICAO)
    # every (airport, direction, date, class) gets a row; 0 when TFMSC lists no such flights that day
    grid = pd.MultiIndex.from_product([AIRPORTS, ["arrival", "departure"], sorted(dates), BASIC_CLASSES + [TFMSC_ONLY]],
                                      names=["airport", "direction", "date", "class"])
    out = out.set_index(["airport", "direction", "date", "class"]).reindex(grid, fill_value=0).reset_index()
    return add_combined_classes(out, ["tfmsc"], ["airport", "direction", "date"])


# --------------------------------------------------------------------------------- #
# 4. Coverage table: one row per sampled day, then summaries
# --------------------------------------------------------------------------------- #
def safe_ratio(num, den):
    """num / den as floats; NaN where den is 0 or missing."""
    num = pd.to_numeric(num, errors="coerce").astype(float)
    den = pd.to_numeric(den, errors="coerce").astype(float)
    return (num / den.where(den > 0)).replace([np.inf, -np.inf], np.nan)


def build_day_table(os_daily: pd.DataFrame, known: dict, tf_daily: pd.DataFrame) -> pd.DataFrame:
    """Merge OpenSky and TFMSC per day; add the ratios, the low-coverage flag and the year."""
    keys = ["airport", "direction", "date", "class"]
    day_keys = ["window_id", "airport", "direction", "date", "window_chunks"]
    os_all = add_combined_classes(os_daily, ["opensky_utc", "opensky_local"], day_keys)
    # TFMSC joins the OpenSky rows (left join: a TFMSC day/direction that OpenSky never sampled is dropped);
    # the TFMSC-only class has no OpenSky side, so it is attached to the sampled days separately.
    tf_main = tf_daily[tf_daily["class"] != TFMSC_ONLY]
    tf_only = tf_daily[tf_daily["class"] == TFMSC_ONLY].merge(
        os_daily[day_keys].drop_duplicates(), on=["airport", "direction", "date"])
    day = pd.concat([os_all.merge(tf_main, on=keys, how="left"), tf_only], ignore_index=True)
    # type-code count: only meaningful on the 'all' rows
    day["n_known_type"] = [known.get((a, d, dt), 0) if c == "all" and not pd.isna(u) else np.nan
                           for a, d, dt, c, u in zip(day["airport"], day["direction"], day["date"], day["class"], day["opensky_utc"])]
    day["tfmsc_local_basis"] = day["tfmsc"].where(day["opensky_local"].notna())
    day["ratio_utc"] = safe_ratio(day["opensky_utc"], day["tfmsc"])
    day["ratio_local"] = safe_ratio(day["opensky_local"], day["tfmsc_local_basis"])
    day["year"] = pd.to_datetime(day["date"]).dt.year
    # Low-coverage flag per (window, airport, direction, day), on 'all' counts: the visits builder's 25%-of-median rule.
    flag = {}
    for (w, a, d), g in day[day["class"] == "all"].groupby(["window_id", "airport", "direction"]):
        med = g["opensky_utc"].median()
        for dt, n in zip(g["date"], g["opensky_utc"]):
            if len(g) < MIN_DAYS_FOR_FLAG:
                flag[(w, a, d, dt)] = "not_evaluated"
            else:
                flag[(w, a, d, dt)] = "low_coverage" if (med > 0 and n < LOW_COVERAGE_SHARE * med) else ""
    day["coverage_flag"] = [flag.get(k, "") for k in zip(day["window_id"], day["airport"], day["direction"], day["date"])]
    return day.reset_index(drop=True)


def cv_of_daily_ratio(ratios: pd.Series, min_days: int = 5) -> float:
    """Coefficient of variation (sd / mean) of the daily ratios; NaN with fewer than min_days days."""
    r = ratios.replace([np.inf, -np.inf], np.nan).dropna()
    if len(r) < min_days or r.mean() == 0:
        return np.nan
    return float(r.std(ddof=1) / r.mean())


def summarize(day: pd.DataFrame) -> pd.DataFrame:
    """Pooled ratios (sum of OpenSky / sum of TFMSC) by year, airport, direction, class; also year 'all'.
    Every set is computed twice: all days, and without the days flagged low_coverage."""
    out = []
    sum_cols = ["opensky_utc", "opensky_local", "tfmsc", "tfmsc_local_basis", "n_known_type"]
    for excl in (False, True):
        d = day[day["coverage_flag"] != "low_coverage"] if excl else day
        year_sets = [(int(y), d[d["year"] == y]) for y in sorted(d["year"].dropna().unique())] + [("all", d)]
        for year_label, dy in year_sets:
            for (airport, direction, cls), g in dy.groupby(["airport", "direction", "class"]):
                s = {c: g[c].sum(min_count=1) for c in sum_cols}
                has_os = g["opensky_utc"].notna().any()
                out.append({"level": "airport_year", "year": year_label, "airport": airport, "direction": direction,
                            "class": cls, **s,
                            "ratio_utc": s["opensky_utc"] / s["tfmsc"] if has_os and s["tfmsc"] > 0 else np.nan,
                            "ratio_local": (s["opensky_local"] / s["tfmsc_local_basis"]
                                            if has_os and s["tfmsc_local_basis"] > 0 else np.nan),
                            "n_days": int(g["opensky_utc"].notna().sum()), "n_days_local": int(g["opensky_local"].notna().sum()),
                            "low_cov_days_excluded": excl,
                            "cv_daily_ratio_utc": cv_of_daily_ratio(g["ratio_utc"]),
                            "cv_daily_ratio_local": cv_of_daily_ratio(g["ratio_local"])})
    return pd.DataFrame(out)


COVERAGE_COLUMNS = ["level", "window_id", "date", "year", "airport", "direction", "class", "opensky_utc", "opensky_local",
                    "tfmsc", "tfmsc_local_basis", "ratio_utc", "ratio_local", "n_known_type", "coverage_flag",
                    "window_chunks", "n_days", "n_days_local", "low_cov_days_excluded",
                    "cv_daily_ratio_utc", "cv_daily_ratio_local"]


def coverage_table(day: pd.DataFrame) -> pd.DataFrame:
    """Day rows first (airports as FAA codes, like visits.csv), then the airport/year summaries."""
    d = day.copy()
    d["level"] = "day"
    d["airport"] = d["airport"].map(ICAO_TO_FAA)
    d["_c"] = d["class"].map(CLASS_ORDER)
    d = d.sort_values(["date", "airport", "direction", "_c"], kind="mergesort")
    s = summarize(day)
    s["airport"] = s["airport"].map(ICAO_TO_FAA)
    s["_c"] = s["class"].map(CLASS_ORDER)
    s["_y"] = s["year"].astype(str).replace({"all": "9999"})
    s = s.sort_values(["low_cov_days_excluded", "_y", "airport", "direction", "_c"], kind="mergesort")
    out = pd.concat([d, s], ignore_index=True)
    for c in COVERAGE_COLUMNS:
        if c not in out.columns:
            out[c] = np.nan
    for c in ["opensky_utc", "opensky_local", "tfmsc", "tfmsc_local_basis", "n_known_type", "n_days", "n_days_local"]:
        out[c] = pd.to_numeric(out[c]).round().astype("Int64")
    for c in ["ratio_utc", "ratio_local", "cv_daily_ratio_utc", "cv_daily_ratio_local"]:
        out[c] = pd.to_numeric(out[c]).round(4)
    out["year"] = out["year"].astype(str).str.replace(r"\.0$", "", regex=True)
    out["date"] = out["date"].astype(str).replace({"nan": "", "NaT": ""})
    return out[COVERAGE_COLUMNS].reset_index(drop=True)


# --------------------------------------------------------------------------------- #
# 5. COVID snapshot
# --------------------------------------------------------------------------------- #
def pct_change(event, base):
    if base is None or pd.isna(base) or base == 0 or pd.isna(event):
        return np.nan
    return (event / base - 1.0) * 100.0


def prior_year_dates(events=EVENTS) -> set:
    """The same weekday 364 days before each event day (2020-04-15 Wed -> 2019-04-17 Wed): a seasonal
    control that only TFMSC can give (we have no OpenSky sample for those dates)."""
    return {d - timedelta(days=364) for _, _, dates in events for d in dates}


def build_snapshot(day: pd.DataFrame, tf_prior: pd.DataFrame | None = None, events=EVENTS,
                   baseline_window: str = BASELINE_WINDOW) -> pd.DataFrame:
    """Event days vs the SAME WEEKDAYS of the baseline window, for OpenSky and for TFMSC.
    Baseline = mean over the baseline window's days that fall on that weekday (a Wednesday event day is
    compared with the Wednesdays 2019-04-24 and 2019-05-01).  A 'both days' row adds the two event days
    and the two weekday baselines.  UTC-day counts are used for OpenSky (a 2-day slice holds only one
    complete local day); the aligned local-day ratio is in the coverage table.
    tf_prior (optional, from tfmsc_daily on prior_year_dates()) adds a TFMSC-only seasonal control: the
    same weekdays 364 days earlier."""
    rows = []
    base_all = day[day["window_id"] == baseline_window].copy()
    base_all["weekday"] = pd.to_datetime(base_all["date"]).dt.weekday
    prior = {} if tf_prior is None else {
        (a, di, c, dt): n for a, di, c, dt, n in zip(tf_prior["airport"], tf_prior["direction"], tf_prior["class"],
                                                     tf_prior["date"], tf_prior["tfmsc"])}
    for window_id, label, event_dates in events:
        ev_all = day[day["window_id"] == window_id]
        for (airport, direction), ev_grp in ev_all.groupby(["airport", "direction"]):
            base = base_all[(base_all["airport"] == airport) & (base_all["direction"] == direction)]
            for cls in CLASSES + [TFMSC_ONLY]:
                per_day = []
                for d in event_dates:
                    ev = ev_grp[(ev_grp["date"] == d) & (ev_grp["class"] == cls)]
                    if ev.empty:
                        continue
                    b = base[(base["class"] == cls) & (base["weekday"] == d.weekday())]
                    pd_date = d - timedelta(days=364)
                    per_day.append({"period": d.isoformat(), "weekday": d.strftime("%A"),
                                    "os_event": ev["opensky_utc"].iloc[0], "tf_event": ev["tfmsc"].iloc[0],
                                    "os_base": b["opensky_utc"].mean() if len(b) else np.nan,
                                    "tf_base": b["tfmsc"].mean() if len(b) else np.nan,
                                    "n_base": len(b), "base_dates": ";".join(sorted(x.isoformat() for x in b["date"])),
                                    "tf_prior": prior.get((airport, direction, cls, pd_date), np.nan),
                                    "prior_dates": pd_date.isoformat()})
                pieces = list(per_day)
                if len(per_day) == len(event_dates) and len(per_day) > 1:       # both days present -> add a total row
                    pieces.append({"period": "both days", "weekday": "+".join(p["weekday"] for p in per_day),
                                   "os_event": sum(p["os_event"] for p in per_day), "tf_event": sum(p["tf_event"] for p in per_day),
                                   "os_base": sum(p["os_base"] for p in per_day), "tf_base": sum(p["tf_base"] for p in per_day),
                                   "n_base": sum(p["n_base"] for p in per_day),
                                   "base_dates": " | ".join(p["base_dates"] for p in per_day),
                                   "tf_prior": sum(p["tf_prior"] for p in per_day),
                                   "prior_dates": ";".join(p["prior_dates"] for p in per_day)})
                for p in pieces:
                    tf_only = cls == TFMSC_ONLY
                    os_ev = np.nan if tf_only else p["os_event"]
                    os_bs = np.nan if tf_only else p["os_base"]
                    rows.append({
                        "event_window": window_id, "event": label, "period": p["period"], "weekday": p["weekday"],
                        "airport": ICAO_TO_FAA[airport], "direction": direction, "class": cls,
                        "baseline_window": baseline_window, "baseline_dates": p["base_dates"], "n_baseline_days": p["n_base"],
                        "opensky_event": os_ev, "opensky_baseline": os_bs, "opensky_change_pct": pct_change(os_ev, os_bs),
                        "tfmsc_event": p["tf_event"], "tfmsc_baseline": p["tf_base"],
                        "tfmsc_change_pct": pct_change(p["tf_event"], p["tf_base"]),
                        "ratio_event": os_ev / p["tf_event"] if p["tf_event"] and not pd.isna(os_ev) else np.nan,
                        "ratio_baseline": os_bs / p["tf_base"] if p["tf_base"] and not pd.isna(os_bs) else np.nan,
                        "tfmsc_prior_year": p["tf_prior"], "prior_year_dates": p["prior_dates"],
                        "tfmsc_change_pct_vs_prior_year": pct_change(p["tf_event"], p["tf_prior"])})
    snap = pd.DataFrame(rows)
    if snap.empty:
        return snap
    snap["_c"] = snap["class"].map(CLASS_ORDER)
    snap["_p"] = snap["period"].map(lambda s: "z" if s == "both days" else s)
    snap = snap.sort_values(["event_window", "direction", "airport", "_c", "_p"], kind="mergesort").drop(columns=["_c", "_p"])
    for c in ["opensky_event", "tfmsc_event", "tfmsc_prior_year"]:
        snap[c] = pd.to_numeric(snap[c]).round().astype("Int64")
    snap["n_baseline_days"] = snap["n_baseline_days"].astype("Int64")
    for c, n in [("opensky_baseline", 2), ("tfmsc_baseline", 2), ("opensky_change_pct", 1), ("tfmsc_change_pct", 1),
                 ("tfmsc_change_pct_vs_prior_year", 1), ("ratio_event", 4), ("ratio_baseline", 4)]:
        snap[c] = pd.to_numeric(snap[c]).round(n)
    return snap.reset_index(drop=True)


# --------------------------------------------------------------------------------- #
# 6. The written report.  Every number is read back from the tables built above
#    (or from the credit ledger / the cached records, where the text says so), so the
#    prose cannot drift away from the CSV files.
# --------------------------------------------------------------------------------- #
CLASS_LABEL = {"all": "all flights", "airline": "airline types", "bizjet": "business jets", "turboprop": "turboprops",
               "bizjet_turboprop": "jets + turboprops", "other_unknown": "other / unknown"}
SMALL_FAA_COUNT = 30          # ratios built on fewer FAA-counted flights than this are marked with a dagger
UNKNOWN_TYPE_NOTE_SHARE = 0.05   # show the call-sign breakdown for years where some airport has >= 5% arrivals without a type
AIRLINE_STYLE_CALLSIGN = r"[A-Z]{3}\d{1,4}[A-Z]?"      # three letters + digits, e.g. SWA1234
N_NUMBER_CALLSIGN = r"N\d{1,5}[A-Z]{0,2}"               # U.S. registration used as call sign, e.g. N123AB


def f_n(x) -> str:
    return "n/a" if pd.isna(x) else f"{int(round(float(x))):,}"


def f_r(x, nd: int = 2) -> str:
    return "n/a" if pd.isna(x) else f"{float(x):.{nd}f}"


def f_d1(x) -> str:
    """A count with thousands separator and one decimal (baselines are means)."""
    return "n/a" if pd.isna(x) else f"{float(x):,.1f}"


def f_pct(x, nd: int = 1) -> str:
    """Signed percent change, e.g. -79.0%."""
    return "n/a" if pd.isna(x) else f"{float(x):+.{nd}f}%"


def f_drop(x, nd: int = 0) -> str:
    """A fall written without a sign: -78.9 -> '79%'."""
    return "n/a" if pd.isna(x) else f"{abs(float(x)):.{nd}f}%"


def f_share(x, nd: int = 1) -> str:
    return "n/a" if pd.isna(x) else f"{100 * float(x):.{nd}f}%"


def md_table(headers: list, rows: list) -> list:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def cell(cov: pd.DataFrame, year, airport: str, cls: str, col: str, direction: str = "arrival", excl: bool = False):
    """One value from the airport/year summary rows of the coverage table (NaN when absent)."""
    s = cov[(cov["level"] == "airport_year") & (cov["year"] == str(year)) & (cov["airport"] == airport) &
            (cov["class"] == cls) & (cov["direction"] == direction) & (cov["low_cov_days_excluded"] == excl)]
    return s[col].iloc[0] if len(s) else np.nan


def snap_cell(snap: pd.DataFrame, window: str, airport: str, cls: str, col: str, period: str = "both days",
              direction: str = "arrival"):
    s = snap[(snap["event_window"] == window) & (snap["airport"] == airport) & (snap["class"] == cls) &
             (snap["period"] == period) & (snap["direction"] == direction)]
    return s[col].iloc[0] if len(s) else np.nan


def plan_facts(cache_dir: Path = RAW_OPENSKY, ledger_path: Path = LEDGER_PATH) -> dict:
    """Credits and cache status for the report (from the ledger and the cache, not from the tables)."""
    today, full = round2.build_plan("today"), round2.build_plan("p6_p10")
    led_t, led_f = round2.Ledger(ledger_path, today.note_tag), round2.Ledger(ledger_path, full.note_tag)
    led_t.reload()
    led_f.reload()
    missing = round2.coverage_of(full.calls, cache_dir)["missing_chunks"]
    per_window = {w.window_id: round2.coverage_of([c for c in full.calls if c.window_id == w.window_id], cache_dir)
                  for w in round2.WINDOWS}
    p8_dep = round2.coverage_of([c for c in full.calls if c.window_id == EVENTS[1][0] and c.endpoint == "departure"], cache_dir)
    return {"today": today, "full": full, "today_spent": led_t.job_spent, "full_spent": led_f.job_spent,
            "last_remaining": led_t.last_remaining, "last_time": led_t.last_remaining_time,
            "n_missing": len(missing), "credits_needed": len(missing) * round2.EST_COST_PER_CALL,
            "per_window": per_window, "windows": round2.WINDOWS, "p8_departure_chunks": p8_dep["chunks_present"]}


def utc_vs_local_two_day(day: pd.DataFrame, airport: str, cls: str = "all", direction: str = "arrival") -> list:
    """For every pair of consecutive complete local days: |2-day UTC total / 2-day local total - 1|.
    This is the error made by comparing a 2-day UTC slice with TFMSC's two (local) dates."""
    d = day[(day["airport"] == airport) & (day["direction"] == direction) & (day["class"] == cls)]
    out = []
    for _, g in d.sort_values("date").groupby("window_id"):
        g = g.reset_index(drop=True)
        for i in range(len(g) - 1):
            a, b = g.iloc[i], g.iloc[i + 1]
            if (b["date"] - a["date"]).days != 1 or pd.isna(a["opensky_local"]) or pd.isna(b["opensky_local"]):
                continue
            loc = a["opensky_local"] + b["opensky_local"]
            if loc > 0:
                out.append(abs((a["opensky_utc"] + b["opensky_utc"]) / loc - 1))
    return out


def type_gap_rows(records: pd.DataFrame) -> pd.DataFrame:
    """Arrivals without a type code, by year and airport, split by call-sign style (computed from the cached records)."""
    r = records[records["direction"] == "arrival"].copy()
    r["year"] = pd.to_datetime(r["ts"], unit="s", utc=True).dt.year
    rows = []
    for (y, ap), g in r.groupby(["year", "airport"]):
        u = g[g["typecode"].isna()]
        n_air = int(u["callsign"].str.fullmatch(AIRLINE_STYLE_CALLSIGN).sum())
        n_nn = int(u["callsign"].str.fullmatch(N_NUMBER_CALLSIGN).sum())
        top = ", ".join(u.loc[u["callsign"].str.fullmatch(AIRLINE_STYLE_CALLSIGN), "callsign"].str[:3].value_counts().head(5).index)
        rows.append({"year": int(y), "airport": ICAO_TO_FAA[ap], "arrivals": len(g), "no_type": len(u),
                     "share": len(u) / len(g) if len(g) else np.nan, "airline_style": n_air, "n_number": n_nn,
                     "other": len(u) - n_air - n_nn, "top_prefixes": top})
    return pd.DataFrame(rows)


def lowcov_table(day: pd.DataFrame) -> pd.DataFrame:
    """Arrival airport-days flagged low_coverage, with OpenSky's and TFMSC's count and a 'typical day' (mean of
    the same window's unflagged days) for each."""
    flagged = day[(day["coverage_flag"] == "low_coverage") & (day["class"] == "all") & (day["direction"] == "arrival")]
    rows = []
    for _, r in flagged.sort_values(["date", "airport"]).iterrows():
        same = day[(day["window_id"] == r["window_id"]) & (day["airport"] == r["airport"]) & (day["direction"] == "arrival") &
                   (day["class"] == "all") & (day["coverage_flag"] == "")]
        t_os, t_tf = same["opensky_utc"].mean(), same["tfmsc"].mean()
        rows.append({"window": r["window_id"], "date": r["date"], "airport": ICAO_TO_FAA[r["airport"]],
                     "opensky": r["opensky_utc"], "opensky_typical": t_os, "tfmsc": r["tfmsc"], "tfmsc_typical": t_tf,
                     "tfmsc_also_low": bool(t_tf > 0 and r["tfmsc"] < 0.75 * t_tf),
                     "opensky_deeper": bool(t_os > 0 and t_tf > 0 and
                                            (1 - r["opensky_utc"] / t_os) - (1 - r["tfmsc"] / t_tf) > 0.25)})
    return pd.DataFrame(rows)


def build_report(day: pd.DataFrame, cov: pd.DataFrame, snap: pd.DataFrame, records: pd.DataFrame, facts: dict) -> str:
    L = []
    A = L.append
    years = sorted(int(y) for y in cov.loc[cov["level"] == "airport_year", "year"].unique() if y != "all")
    AP = ("LAS", "HND", "VGT")
    c = lambda *a, **k: cell(cov, *a, **k)                     # short aliases
    S = lambda *a, **k: snap_cell(snap, *a, **k)
    P7, P8 = EVENTS[0][0], EVENTS[1][0]

    def n_days_local(y, a="LAS"):
        return c(y, a, "all", "n_days_local")

    known_share = {(a, y): c(y, a, "all", "n_known_type") / c(y, a, "all", "opensky_utc") for a in AP for y in years + ["all"]}
    lowcov = lowcov_table(day)
    gap = type_gap_rows(records)
    y0, y1 = (2019 if 2019 in years else None), (2024 if 2024 in years else None)
    las_gap = gap[(gap["airport"] == "LAS") & (gap["year"] == y1)] if y1 else gap.iloc[0:0]

    A("# OpenSky round 2 (D42): what a live flight database sees, and Las Vegas private jets in the 2020 closure")
    A("")
    A(f"Generated {datetime.now().date().isoformat()} by `python -m src.step0n4_opensky_coverage` from the cached OpenSky chunks "
      f"(windows with data: {', '.join(sorted(day['window_id'].unique()))}) and the FAA TFMSC daily file, which is read only up to 2024-12-31 "
      f"(decisions D20 and D37). The job is descriptive: nothing here feeds the strategy, and the casino-plane classifier is not refit (D42). "
      f"Every number below is read from `results/tables/opensky_faa_coverage.csv` or `results/tables/opensky_covid_snapshot.csv`, except the credits "
      f"(shared ledger `data/raw/opensky/credit_log.csv`) and the call-sign breakdown in section 3.3 (cached OpenSky records).")
    A("")
    A("How to read the numbers: the **ratio** is OpenSky's count divided by the FAA TFMSC count for the same airport and day, so 1.00 means the two "
      "agree. \"Airline types\", \"business jets\" and \"turboprops\" are the aircraft-type lists of the visits builder "
      f"(`classify_aircraft()` in `src/step0n_opensky_visits.py`: {len(AIRLINE_TYPECODES)}, {len(BIZJET_TYPECODES)} and {len(TURBOPROP_TYPECODES)} ICAO type codes), "
      "applied to OpenSky's type codes and to TFMSC's own aircraft codes alike, so both sides use the same list. "
      "**Local-day basis** means days are counted in Las Vegas time (America/Los_Angeles), the basis TFMSC turned out to use (section 3.2); "
      "**UTC basis** means UTC calendar days, the convention of the OpenSky cache.")
    A("")

    # ----------------------------------------------------------------------------------- bottom line
    A("## Bottom line")
    A("")
    r_air = {y: c(y, "LAS", "airline", "ratio_local") for y in years}
    day_las_air = day[(day["airport"] == "KLAS") & (day["direction"] == "arrival") & (day["class"] == "airline") &
                      (day["year"] == y0)]["ratio_local"].dropna()
    A(f"1. **Airline flights at LAS: OpenSky sees essentially all of them.** On {f_n(n_days_local(y0))} complete local days in {y0}, OpenSky counted "
      f"{f_n(c(y0, 'LAS', 'airline', 'opensky_local'))} airline-type arrivals against {f_n(c(y0, 'LAS', 'airline', 'tfmsc_local_basis'))} in TFMSC, "
      f"a ratio of {f_r(r_air.get(y0, np.nan), 3)} (daily ratios {f_r(day_las_air.min(), 3)} to {f_r(day_las_air.max(), 3)}).")
    bj = {a: c(y0, a, "bizjet", "ratio_local") for a in AP}
    tp = {a: c(y0, a, "turboprop", "ratio_local") for a in AP}
    A(f"2. **Business jets: OpenSky sees about {f_share(bj['LAS'], 0)} of the FAA's count at LAS, and about all of it at HND and VGT.** For business-jet types (same list on both sides) "
      f"the {y0} ratio is {f_r(bj['LAS'])} at LAS ({f_n(c(y0, 'LAS', 'bizjet', 'opensky_local'))} vs {f_n(c(y0, 'LAS', 'bizjet', 'tfmsc_local_basis'))}), "
      f"{f_r(bj['HND'])} at HND and {f_r(bj['VGT'])} at VGT; for turboprops {f_r(tp['LAS'])}, {f_r(tp['HND'])} and {f_r(tp['VGT'])}. "
      f"HND and VGT have only {f_n(c(y0, 'HND', 'bizjet', 'tfmsc_local_basis'))} and {f_n(c(y0, 'VGT', 'bizjet', 'tfmsc_local_basis'))} FAA-counted business-jet arrivals "
      f"in those {y0} days, so their ratios are noisy.")
    allr = {a: c(y0, a, "all", "ratio_local") for a in AP}
    A(f"3. **Counting every flight, OpenSky shows more than the FAA.** The {y0} all-flights ratio is {f_r(allr['LAS'])} at LAS, {f_r(allr['HND'])} at HND and "
      f"{f_r(allr['VGT'])} at VGT. TFMSC counts instrument-flight-rules (IFR) flights and leaves out most VFR traffic, while OpenSky counts "
      f"anything with a transponder that its receivers heard; the small general-aviation fields have the most such traffic.")
    share = {a: c(y0, a, "bizjet", "tfmsc") / c(y0, a, TFMSC_ONLY, "tfmsc") for a in AP}
    A(f"4. **The business-jet type list is a subset.** It matches {f_share(share['LAS'], 0)} (LAS), {f_share(share['HND'], 0)} (HND) and {f_share(share['VGT'], 0)} (VGT) of the "
      f"arrivals that TFMSC puts in its four business-jet buckets ({y0}). So the \"business jet\" class used for the casino-plane work is a core, not a census.")
    cv_u, cv_l = c(y0, "LAS", "airline", "cv_daily_ratio_utc"), c(y0, "LAS", "airline", "cv_daily_ratio_local")
    A(f"5. **TFMSC's dates behave like Las Vegas dates, not UTC dates.** The day-to-day scatter of the LAS airline ratio is {f_share(cv_l)} on the local-day basis but {f_share(cv_u)} on the UTC basis "
      f"({y0}), so the aligned numbers above use local days; the UTC versions are in the CSV.")
    if y1:
        unk_air = las_gap["airline_style"].iloc[0] / las_gap["no_type"].iloc[0] if len(las_gap) and las_gap["no_type"].iloc[0] else np.nan
        A(f"6. **Missing aircraft types, not missing flights, most likely lower the {y1} airline ratio.** The LAS airline ratio is {f_r(r_air.get(y1, np.nan))} in {y1} against "
          f"{f_r(r_air.get(y0, np.nan))} in {y0}. But only {f_share(known_share[('LAS', y1)])} of the {y1} LAS arrivals have a type code in OpenSky's aircraft database "
          f"({y0}: {f_share(known_share[('LAS', y0)])}), and {f_share(unk_air, 0)} of the arrivals without one carry airline-style call signs. The all-flights ratio did not fall "
          f"({f_r(allr['LAS'])} in {y0}, {f_r(c(y1, 'LAS', 'all', 'ratio_local'))} in {y1}). Details in section 3.3.")
    if len(lowcov):
        windows_flagged = ", ".join(sorted(lowcov["window"].unique()))
        A(f"7. **Low OpenSky counts often coincide with low FAA counts.** {len(lowcov)} arrival airport-days are flagged as low OpenSky coverage (window {windows_flagged}); on "
          f"{int(lowcov['tfmsc_also_low'].sum())} of them TFMSC is also below 75% of its typical day, so the dip is at least partly real traffic, not only an OpenSky receiver gap (section 3.4).")
    cl = (S(P7, "LAS", "all", "opensky_change_pct"), S(P7, "LAS", "all", "tfmsc_change_pct"))
    A(f"8. **Closure (2020-04-15/16): LAS arrivals fell {f_drop(cl[0])} in OpenSky and {f_drop(cl[1])} in TFMSC** against the same weekdays of spring 2019; "
      f"jets + turboprops {f_pct(S(P7, 'LAS', 'bizjet_turboprop', 'opensky_change_pct'), 0)} (OpenSky) and {f_pct(S(P7, 'LAS', 'bizjet_turboprop', 'tfmsc_change_pct'), 0)} (TFMSC), "
      f"airline types {f_pct(S(P7, 'LAS', 'airline', 'opensky_change_pct'), 0)} and {f_pct(S(P7, 'LAS', 'airline', 'tfmsc_change_pct'), 0)}. "
      f"**Reopening (2020-06-04/05):** all flights {f_pct(S(P8, 'LAS', 'all', 'opensky_change_pct'), 0)} / {f_pct(S(P8, 'LAS', 'all', 'tfmsc_change_pct'), 0)}, "
      f"jets + turboprops {f_pct(S(P8, 'LAS', 'bizjet_turboprop', 'opensky_change_pct'), 0)} / {f_pct(S(P8, 'LAS', 'bizjet_turboprop', 'tfmsc_change_pct'), 0)}, "
      f"airline types {f_pct(S(P8, 'LAS', 'airline', 'opensky_change_pct'), 0)} / {f_pct(S(P8, 'LAS', 'airline', 'tfmsc_change_pct'), 0)} (OpenSky / TFMSC). "
      f"Two days each, so read the direction, not the decimals.")
    left = f"{f_n(facts['n_missing'])} calls ({f_n(facts['credits_needed'])} credits)"
    spent_txt = (f"{f_n(facts['today_spent'])} credits, all on 2026-10-03 for the first P7 and P8 chunks" if not facts["full_spent"] else
                 f"{f_n(facts['today_spent'] + facts['full_spent'])} credits ({f_n(facts['today_spent'])} on 2026-10-03 for the first P7 and P8 chunks, "
                 f"{f_n(facts['full_spent'])} in the P6-P10 run)")
    A(f"9. **Credits:** this job has spent {spent_txt}; "
      f"the account's last logged X-Rate-Limit-Remaining is {f_n(facts['last_remaining'])}. "
      + (f"The rest of the plan (P6-P10) needs {left} and waits for the daily refill." if facts["n_missing"] else "The P6-P10 plan is fully fetched."))
    A("")

    # ----------------------------------------------------------------------------------- 1 fetch and cost
    A("## 1. What was fetched, and what it cost")
    A("")
    A("D42 pre-registered five new one-week windows (P6-P10) for KLAS, KHND and KVGT, arrivals and departures, in 2-day chunks at a flat 30 credits per call "
      "(OpenSky docs: a request that crosses 1-2 UTC day partitions costs 30 credits; a standard account gets 4,000 credits per day). "
      "On 2026-10-03 the day's leftover credits bought the first chunk of P7 (casinos closed; arrivals and departures) and the first chunk of P8 (reopening; arrivals only). "
      "Chunks cached now:")
    A("")
    rows = [[w.window_id, f"{w.start} to {w.end}", w.purpose, f"{facts['per_window'][w.window_id]['chunks_present']} / {facts['per_window'][w.window_id]['total_chunks']}"]
            for w in facts["windows"]]
    L += md_table(["Window", "Dates (UTC)", "Purpose", "Chunks cached / planned"], rows)
    A("")
    L += md_table(["Plan", "Calls", "Credits spent (ledger)", "Job cap", "Account floor", "Status"], [
        ["today", len(facts["today"].calls), f_n(facts["today_spent"]), facts["today"].job_cap, facts["today"].account_floor, "done"],
        ["p6_p10", len(facts["full"].calls), f_n(facts["full_spent"]), f_n(facts["full"].job_cap), facts["full"].account_floor,
         f"{left} still to fetch after the refill" if facts["n_missing"] else "done"]])
    A("")
    lt = facts["last_time"].isoformat(timespec="seconds") if facts["last_time"] is not None else "n/a"
    A(f"The ledger's last X-Rate-Limit-Remaining is {f_n(facts['last_remaining'])} (logged {lt}). `python -m src.step0n3_opensky_round2 --plan p6_p10 --dry-run` "
      f"lists the {f_n(facts['n_missing'])} calls still to make; a real run stops on HTTP 429 or 403, at its job cap, or before a call that would take the account below its floor of {facts['full'].account_floor}.")
    A("")

    # ----------------------------------------------------------------------------------- 2 how the sources count
    A("## 2. How the two sources count")
    A("")
    A("- **FAA TFMSC** \"includes data for flights that fly under Instrument Flight Rules (IFR) and are captured by the FAA's enroute computers. "
      "Most VFR and some non-enroute IFR traffic is excluded.\" Its flight records are built from filed flight plans and from NAS detections (usually radar), and TFMS \"may exclude certain flights that do not enter the "
      "enroute airspace and other low-altitude flights\" (FAA ASPMHelp, TFMSC). Monthly files are \"typically not modified or updated\" after they arrive.")
    A("- **OpenSky** counts what volunteer receivers heard. A flight appears only if the aircraft transmits ADS-B or Mode S and a receiver was in range, and OpenSky assigns the airport itself "
      "(`estArrivalAirport` / `estDepartureAirport`, an estimate from the position last or first seen near the airport; the visits builder drops arrivals whose last position was more than 5 km away). "
      "Its arrivals are \"updated by a batch process at night\", so the flights endpoints are not real time, and the API is offered for \"research and non-commerical [sic] purposes\" (OpenSky API documentation).")
    A("- Because of this the two counts differ by design: TFMSC has no VFR flights, OpenSky has no aircraft that fly without a transponder or outside receiver range. Airline flights are IFR and carry ADS-B, "
      "so they are the cleanest test of coverage. Since 2020-01-01 ADS-B Out is also required in Class B and C airspace (14 CFR 91.225(d)), which matters for the pre-2020 windows.")
    A("")

    # ----------------------------------------------------------------------------------- 3 coverage
    A("## 3. Coverage: OpenSky against FAA TFMSC")
    A("")
    A("### 3.1 Arrival ratios by airport and year (local-day basis)")
    A("")
    ndl = {y: n_days_local(y) for y in years}
    A("Each cell is the ratio, with OpenSky's count / TFMSC's count over the same complete local days in brackets. The Local days column says how many days stand behind a row: "
      + ", ".join(f"{f_n(v)} for {y}" for y, v in ndl.items())
      + f". A dagger marks a cell where TFMSC counted fewer than {SMALL_FAA_COUNT} flights, so the ratio is a handful of aircraft, not a measurement.")
    A("")
    rows = []
    for y in years + ["all"]:
        for a in AP:
            nl = c(y, a, "all", "n_days_local")
            if pd.isna(nl) or nl == 0:
                continue
            cells = []
            for k in ("all", "airline", "bizjet", "turboprop", "bizjet_turboprop"):
                tf_n = c(y, a, k, "tfmsc_local_basis")
                dag = " †" if (pd.isna(tf_n) or tf_n < SMALL_FAA_COUNT) else ""
                cells.append(f"{f_r(c(y, a, k, 'ratio_local'))}{dag} ({f_n(c(y, a, k, 'opensky_local'))} / {f_n(tf_n)})")
            rows.append([("all years" if y == "all" else y), a, f_n(nl)] + cells)
    L += md_table(["Year", "Airport", "Local days", "All flights", "Airline types", "Business jets", "Turboprops", "Jets + turboprops"], rows)
    A("")
    A("Read across a row: the airline column tests receiver coverage (airline flights are IFR and carry ADS-B), the business-jet and turboprop columns are the private-aircraft classes "
      "the casino-plane work cares about, and the all-flights column mixes in the VFR traffic that TFMSC does not count.")
    A("")
    dep = {a: {k: c(y0, a, k, "ratio_local", "departure") for k in ("bizjet", "turboprop")} for a in AP}
    lower = all(dep[a]["bizjet"] < bj[a] for a in AP)
    A(f"Departures ({y0}, local-day basis) for comparison" + (": the business-jet ratio is lower than the arrival ratio at all three airports." if lower else ":"))
    A("")
    rows = [[a] + [f"{f_r(c(y0, a, k, 'ratio_local', 'departure'))}"
                   f"{' †' if (pd.isna(c(y0, a, k, 'tfmsc_local_basis', 'departure')) or c(y0, a, k, 'tfmsc_local_basis', 'departure') < SMALL_FAA_COUNT) else ''} "
                   f"({f_n(c(y0, a, k, 'opensky_local', 'departure'))} / {f_n(c(y0, a, k, 'tfmsc_local_basis', 'departure'))})"
                   for k in ("all", "airline", "bizjet", "turboprop")] for a in AP]
    L += md_table(["Airport", "All flights", "Airline types", "Business jets", "Turboprops"], rows)
    A("")

    A("### 3.2 Date alignment: TFMSC dates behave like local dates")
    A("")
    A(f"The FAA pages we could read do not say which time zone the TFMSC date uses, so it was tested on the {y0} days (when the type look-up is complete): the same OpenSky arrivals were counted "
      "by UTC day and by Las Vegas day and divided by TFMSC's daily count. The coefficient of variation (sd / mean) of the daily ratio measures how steady the match is; lower is better.")
    A("")
    rows = []
    for a in AP:
        for k in ("airline", "bizjet", "all"):
            cu, cl_ = c(y0, a, k, "cv_daily_ratio_utc"), c(y0, a, k, "cv_daily_ratio_local")
            if pd.isna(cu) and pd.isna(cl_):
                continue
            rows.append([a, CLASS_LABEL[k], f_share(cu), f_share(cl_), f_n(c(y0, a, k, "n_days")), f_n(c(y0, a, k, "n_days_local"))])
    L += md_table(["Airport", "Class", "Scatter, UTC days", "Scatter, local days", "UTC days", "Local days"], rows)
    A("")
    dd = {a: utc_vs_local_two_day(day, f"K{a}") for a in AP}
    A("At LAS, where the counts are large, the local-day basis is far steadier, so TFMSC's dates behave like Las Vegas calendar days. "
      "(A trial of whole-hour day boundaries fitted about equally well for any boundary 7 to 12 hours behind UTC, because few flights land in those hours; UTC midnight fitted clearly worse.) "
      "At HND and VGT the counts are small and the VFR share is large, so both scatters are high. "
      "For the 2-day COVID slices only one local day per slice is complete, so the snapshot below uses UTC days for OpenSky, a 7-hour offset against TFMSC's dates. "
      "How much that matters for a 2-day total, measured on every pair of consecutive complete local days of all-flights arrivals: "
      + "; ".join(f"{a} median {f_share(np.median(v), 1)}, largest {f_share(max(v), 1)} (n={len(v)})" for a, v in dd.items() if v) + ".")
    A("")

    A("### 3.3 Aircraft types are missing for new airframes")
    A("")
    A("Every class above depends on a type code looked up from the OpenSky aircraft database by transponder address (the visits builder does the same). The share of arrivals whose address has a type code:")
    A("")
    rows = [[("all years" if y == "all" else y)] + [f_share(known_share[(a, y)]) for a in AP] for y in years + ["all"]]
    L += md_table(["Year", "LAS", "HND", "VGT"], rows)
    A("")
    big = gap[gap["share"] >= UNKNOWN_TYPE_NOTE_SHARE]
    if len(big):
        yrs_big = sorted(big["year"].unique())
        A(f"In {', '.join(str(y) for y in yrs_big)} some airport has {f_share(UNKNOWN_TYPE_NOTE_SHARE, 0)} or more of its arrivals without a type code. Who they are, by call sign (computed from the cached records):")
        A("")
        g2 = gap[gap["year"].isin(yrs_big)]
        rows = [[r["year"], r["airport"], f_n(r["arrivals"]), f_n(r["no_type"]), f_share(r["share"]), f_n(r["airline_style"]), f_n(r["n_number"]), f_n(r["other"])]
                for _, r in g2.iterrows()]
        L += md_table(["Year", "Airport", "Arrivals", "No type code", "Share", "Airline-style call sign", "N-number call sign", "Other / blank"], rows)
        A("")
        if len(las_gap) and las_gap["no_type"].iloc[0]:
            r0 = las_gap.iloc[0]
            A(f"At LAS in {y1}, {f_share(r0['airline_style'] / r0['no_type'], 0)} of the arrivals without a type carry an airline-style call sign (three letters plus digits; most frequent prefixes {r0['top_prefixes']}). "
              "These are airline aircraft the database has no type for, most likely recently registered airframes, so the airline column of section 3.1 reads low for "
              f"{y1} because of the look-up, not because the receivers missed the flights. As a check (an upper bound, since some airline-style call signs belong to charter or fractional operators): "
              f"counting those {f_n(r0['airline_style'])} arrivals as airline types would lift the {y1} LAS airline ratio on the UTC basis from "
              f"{f_r(c(y1, 'LAS', 'airline', 'ratio_utc'))} to {f_r((c(y1, 'LAS', 'airline', 'opensky_utc') + r0['airline_style']) / c(y1, 'LAS', 'airline', 'tfmsc'))} "
              f"({f_n(c(y1, 'LAS', 'airline', 'opensky_utc') + r0['airline_style'])} vs {f_n(c(y1, 'LAS', 'airline', 'tfmsc'))} in TFMSC).")
            A("")
            ga = gap[(gap["year"] == y1) & gap["airport"].isin(["HND", "VGT"])]
            if len(ga) and ga["no_type"].sum():
                A(f"At the general-aviation fields {f_share(ga['n_number'].sum() / ga['no_type'].sum(), 0)} of the arrivals without a type carry an N-number (U.S. registration) call sign, "
                  f"the kind of aircraft the casino-plane work tries to identify. Even so, the {y1} business-jet ratios against TFMSC are {f_r(c(y1, 'HND', 'bizjet', 'ratio_local'))} at HND and "
                  f"{f_r(c(y1, 'VGT', 'bizjet', 'ratio_local'))} at VGT (section 3.1; VGT rests on {f_n(c(y1, 'VGT', 'bizjet', 'tfmsc_local_basis'))} FAA-counted jets), so the business-jet class itself lost little.")
            A("")
    A("For a live strategy the same gap applies to any registry look-up that lags new aircraft. It also matters for the casino-plane work: its type-based features are only as good as this look-up, which is nearly complete in 2019 and is not in 2024.")
    A("")

    A("### 3.4 Low-coverage days")
    A("")
    A("The visits builder's rule flags an airport-day whose count is under 25% of its window's median day. Applied to arrivals (windows with at least 4 days), with TFMSC's count for the same day next to it:")
    A("")
    if len(lowcov):
        rows = [[r["window"], r["date"].isoformat(), r["airport"], f_n(r["opensky"]), f_n(r["opensky_typical"]), f_n(r["tfmsc"]), f_n(r["tfmsc_typical"])]
                for _, r in lowcov.iterrows()]
        L += md_table(["Window", "Date", "Airport", "OpenSky arrivals", "OpenSky typical day", "TFMSC arrivals", "TFMSC typical day"], rows)
        A("")
        deeper = lowcov[lowcov["opensky_deeper"]]
        txt = (f"On {int(lowcov['tfmsc_also_low'].sum())} of these {len(lowcov)} days TFMSC is also below 75% of its typical day, so the traffic itself dropped as well as OpenSky's count. ")
        if len(deeper):
            txt += ("On " + ", ".join(f"{r['airport']} {r['date'].isoformat()}" for _, r in deeper.iterrows())
                    + " OpenSky's count is more than 25 percentage points further below its typical day than TFMSC's is, so a receiver gap may add to the traffic dip there. ")
        jul = lowcov[lowcov["date"].isin([date(2024, 7, 16), date(2024, 7, 17)])]
        if len(jul):
            txt += ("The earlier write-up (`docs/data/opensky_adsb_samples.md`) read the 2024-07-16/17 dip at HND and VGT as an OpenSky receiver gap that was not independently confirmed; "
                    "the TFMSC counts now show it is at least partly real. We did not establish the cause. One candidate to check against FAA notices: President Biden landed in Las Vegas on the evening of 2024-07-15 "
                    "and was due to address the NAACP on 2024-07-16 (Fox5 Las Vegas headline), and presidential visits usually bring flight restrictions; "
                    "whether one covered HND and VGT was not verified.")
        A(txt)
        A("")
        moves = [abs(c(y, a, k, "ratio_local", excl=True) - c(y, a, k, "ratio_local")) for y in years for a in AP
                 for k in ("all", "airline", "bizjet", "turboprop")
                 if not (pd.isna(c(y, a, k, "ratio_local")) or pd.isna(c(y, a, k, "ratio_local", excl=True)))]
        A(f"Leaving the flagged days out changes no ratio in section 3.1 by more than {f_r(max(moves) if moves else np.nan)} (the second set of summary rows in the CSV, `low_cov_days_excluded = True`).")
    else:
        A("No arrival day is flagged.")
    A("")

    # ----------------------------------------------------------------------------------- 4 covid snapshot
    A("## 4. Private jets while the casinos were closed and reopening")
    A("")
    A("Nevada's state-ordered casino closure ran 2020-03-17 to 2020-06-03 (decision D38). The two slices are 2020-04-15/16 (Wednesday and Thursday, closed) and 2020-06-04/05 (Thursday and Friday, "
      "the first two days after the reopening). Each is compared with the same weekdays of the P4 spring-2019 baseline (2019-04-24 to 05-01: two Wednesdays, one Thursday, one Friday), for OpenSky and for TFMSC. "
      "The last two columns are a seasonal control only TFMSC can give: the same weekdays 364 days earlier (2019-04-17/18 and 2019-06-06/07). All figures are arrivals; "
      "\"event / baseline\" are 2-day totals, and OpenSky is counted in UTC days (section 3.2).")
    A("")
    for window, title in ((P7, "Closure, 2020-04-15/16 (Wed + Thu)"), (P8, "Reopening, 2020-06-04/05 (Thu + Fri)")):
        A(f"**{title}**")
        A("")
        rows = []
        for a in AP:
            for k in ("all", "airline", "bizjet", "turboprop", "bizjet_turboprop"):
                if a != "LAS" and k in ("airline", "turboprop"):
                    continue
                rows.append([a, CLASS_LABEL[k],
                             f"{f_n(S(window, a, k, 'opensky_event'))} / {f_d1(S(window, a, k, 'opensky_baseline'))}", f_pct(S(window, a, k, "opensky_change_pct")),
                             f"{f_n(S(window, a, k, 'tfmsc_event'))} / {f_d1(S(window, a, k, 'tfmsc_baseline'))}", f_pct(S(window, a, k, "tfmsc_change_pct")),
                             f"{f_n(S(window, a, k, 'tfmsc_event'))} / {f_n(S(window, a, k, 'tfmsc_prior_year'))}", f_pct(S(window, a, k, "tfmsc_change_pct_vs_prior_year"))])
        L += md_table(["Airport", "Class", "OpenSky event / baseline", "OpenSky change", "TFMSC event / baseline", "TFMSC change",
                       "TFMSC event / prior year", "TFMSC change vs prior year"], rows)
        A("")
    jt_cl, ai_cl = S(P7, "LAS", "bizjet_turboprop", "opensky_change_pct"), S(P7, "LAS", "airline", "opensky_change_pct")
    jt_re, ai_re = S(P8, "LAS", "bizjet_turboprop", "opensky_change_pct"), S(P8, "LAS", "airline", "opensky_change_pct")
    jt_re_t, ai_re_t = S(P8, "LAS", "bizjet_turboprop", "tfmsc_change_pct"), S(P8, "LAS", "airline", "tfmsc_change_pct")
    jt_re_p, ai_re_p = S(P8, "LAS", "bizjet_turboprop", "tfmsc_change_pct_vs_prior_year"), S(P8, "LAS", "airline", "tfmsc_change_pct_vs_prior_year")
    A("What the snapshot shows at LAS (the private-aircraft class here is the business-jet and turboprop lists together):")
    A("")
    if abs(jt_cl - ai_cl) <= 10:
        A(f"- During the closure, jets + turboprops fell {f_drop(jt_cl)} in OpenSky and airline types {f_drop(ai_cl)}: private arrivals dropped about as hard as scheduled airline arrivals.")
    else:
        A(f"- During the closure, jets + turboprops fell {f_drop(jt_cl)} in OpenSky and airline types {f_drop(ai_cl)}.")
    if jt_re > ai_re + 10 and jt_re_t > ai_re_t + 10 and jt_re_p > ai_re_p + 10:
        A(f"- By June 4-5 private arrivals were much closer to normal than airline arrivals: jets + turboprops {f_pct(jt_re, 0)} (OpenSky), {f_pct(jt_re_t, 0)} (TFMSC vs the 2019 baseline) and "
          f"{f_pct(jt_re_p, 0)} (TFMSC vs a year earlier), against airline types {f_pct(ai_re, 0)}, {f_pct(ai_re_t, 0)} and {f_pct(ai_re_p, 0)}. The three comparisons (two sources, two baselines) agree on the direction.")
    else:
        A(f"- At the reopening jets + turboprops changed {f_pct(jt_re, 0)} (OpenSky), {f_pct(jt_re_t, 0)} (TFMSC vs baseline), {f_pct(jt_re_p, 0)} (TFMSC vs a year earlier); "
          f"airline types {f_pct(ai_re, 0)}, {f_pct(ai_re_t, 0)}, {f_pct(ai_re_p, 0)}. The three comparisons do not agree on a faster private recovery.")
    gaps = [abs(S(w, "LAS", k, "opensky_change_pct") - S(w, "LAS", k, "tfmsc_change_pct")) for w in (P7, P8) for k in ("all", "airline")]
    A(f"- For all flights and airline types at LAS the two sources agree on the size of the change within {f_r(max(gaps), 1)} percentage points, which supports reading the OpenSky numbers as a fair mirror of the FAA's.")
    A(f"- At VGT the all-flights counts diverge: OpenSky {f_pct(S(P7, 'VGT', 'all', 'opensky_change_pct'), 0)} against TFMSC {f_pct(S(P7, 'VGT', 'all', 'tfmsc_change_pct'), 0)} in the closure, "
      f"{f_pct(S(P8, 'VGT', 'all', 'opensky_change_pct'), 0)} against {f_pct(S(P8, 'VGT', 'all', 'tfmsc_change_pct'), 0)} at the reopening. That fits VFR flying (training, tours, pattern work) carrying on: OpenSky counts it, TFMSC leaves it out. "
      f"HND is closer ({f_pct(S(P7, 'HND', 'all', 'opensky_change_pct'), 0)} vs {f_pct(S(P7, 'HND', 'all', 'tfmsc_change_pct'), 0)} and {f_pct(S(P8, 'HND', 'all', 'opensky_change_pct'), 0)} vs {f_pct(S(P8, 'HND', 'all', 'tfmsc_change_pct'), 0)}). "
      "The business-jet and turboprop rows at HND and VGT rest on single-digit daily counts, too few for percentages to mean much.")
    A("")

    # ----------------------------------------------------------------------------------- 5 caveats
    A("## 5. Caveats")
    A("")
    p7n, p8n = facts["per_window"][P7]["chunks_present"], facts["per_window"][P8]["chunks_present"]
    A(f"- **Short samples.** Each COVID slice is 2 UTC days (one complete local day), and each baseline weekday has one or two observations. P7 has {p7n} of 24 chunks cached and P8 {p8n} of 24"
      + (" (P8 departures are not fetched yet)" if facts["p8_departure_chunks"] == 0 else "") + ". Day-level percentages for business jets at HND and VGT rest on single-digit counts.")
    A("- **Season.** The baseline is late April 2019; the reopening slice is early June. The prior-year columns are the only seasonal control and exist for TFMSC only.")
    A("- **Receiver coverage and airport assignment.** OpenSky depends on volunteer receivers; section 3.4 shows days where its count collapses. Airport assignment is an estimate, and this job counts raw arrivals "
      "(the visits builder additionally drops arrivals whose last position was more than 5 km from the field: 1,293 of 33,859 raw arrivals in P1-P5, `data/opensky/validation_report.md`).")
    A("- **Time zones.** TFMSC dates behave like local dates (section 3.2); OpenSky chunks are UTC days. Where a table says \"UTC\" the two sources are offset by 7 or 8 hours.")
    A("- **Type codes.** They come from the OpenSky aircraft database as cached on 2026-10-03 (a current snapshot, applied to flights of 2018-2024)"
      + (f"; the share without a type is {f_share(1 - known_share[('LAS', y1)], 0)} at LAS in {y1} (section 3.3)" if y1 else "") + ". "
      "The business-jet list is a core of common types, not every business jet (item 4 of the bottom line).")
    A("- **Privacy.** The FAA's Privacy ICAO Address (PIA) program lets eligible U.S. aircraft use \"an alternate, temporary ICAO aircraft address, which will not be assigned to the owner in the Civil Aircraft Registry\", "
      "so a registry look-up of the transponder address (what this job and the visits builder do) would not find that aircraft's type or owner; "
      "the LADD program (formerly BARR) blocks aircraft data in the FAA's public data feed. This job cannot measure how many Las Vegas arrivals use either program.")
    A("- **What is not in this job.** D42 use (3), the out-of-sample check of the casino-plane classifier on unseen years, is not done here: the classifier, the index and `data/opensky/visits.csv` are untouched, "
      "and the new windows are not in `_extra_windows.json`, so the visits builder does not pick them up.")
    A("")

    # ----------------------------------------------------------------------------------- 6 what P6-P10 add
    A("## 6. What P6-P10 will add after the reset")
    A("")
    if facts["n_missing"]:
        A(f"- The {left} still to fetch need at least {f_n(facts['credits_needed'] + facts['full'].account_floor)} credits at the start (spend plus the floor of {facts['full'].account_floor}); "
          f"that is possible only after the daily quota refills to 4,000. Run `python -m src.step0n3_opensky_round2 --plan p6_p10`, then `python -m src.step0n4_opensky_coverage` rebuilds both tables and this report.")
    else:
        A("- The P6-P10 plan is fully fetched; this report already includes it.")
    A("- **P7 and P8 as full 8-day windows**: seven complete local days each instead of one, departures for P8, and a same-week baseline for every weekday of the closure.")
    A("- **P6 (2018-05-09 to 16)** shows how complete OpenSky was before the 2020 ADS-B Out requirement; the same airline / business-jet / turboprop ratios against TFMSC answer whether 2018 history is usable.")
    A("- **P9 (2021-11-08 to 15) and P10 (2022-08-10 to 17)** add two more years of coverage ratios, a recovery point and a post-COVID normal, and show whether the type look-up gap of section 3.3 starts before 2024.")
    A("")

    # ----------------------------------------------------------------------------------- sources
    A("## Sources (all accessed 2026-10-03)")
    A("")
    A("- OpenSky Network, REST API documentation (credits table, flights endpoints, update schedule): https://openskynetwork.github.io/opensky-api/rest.html")
    A("- OpenSky Network, API introduction and terms of use (research / non-commercial use): https://openskynetwork.github.io/opensky-api/index.html")
    A("- Schäfer, M., Strohmeier, M., Lenders, V., Martinovic, I. and Wilhelm, M. (2014). \"Bringing Up OpenSky: A Large-scale ADS-B Sensor Network for Research.\" IPSN 2014, pp. 83-94 (the citation OpenSky asks for).")
    A("- OpenSky aircraft database: https://opensky-network.org/datasets/metadata/aircraftDatabase.csv (cached copy dated 2026-10-03).")
    A("- FAA ASPMHelp, TFMSC (scope, data sources, limitations): https://www.aspm.faa.gov/aspmhelp/index/TFMSC.html")
    A("- FAA ASPMHelp, TFMSC definitions of variables: https://www.aspm.faa.gov/aspmhelp/index/TFMSC__Definitions_of_Variables.html")
    A("- FAA ASPM, TFMSC Airport report (the data source; the page needs an FAA ASPM login, the file was downloaded by the owner): https://www.aspm.faa.gov/tfms/sys/Airport.asp")
    A("- 14 CFR 91.225, ADS-B Out equipment and use: https://www.law.cornell.edu/cfr/text/14/91.225")
    A("- FAA, ADS-B Privacy (Privacy ICAO Address program and LADD): https://www.faa.gov/air_traffic/technology/equipadsb/privacy")
    A("- Fox5 Las Vegas, \"President Biden lands in Las Vegas; Addresses NAACP Tuesday\" (headline only, updated 2024-07-15 21:59 PDT; used only for the visit dates in section 3.4): https://www.fox5vegas.com/video/2024/07/16/president-biden-lands-las-vegas-addresses-naacp-tuesday/")
    A("")
    return "\n".join(L)


# --------------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------------- #
def build_tables():
    """Everything except writing files.  Returns (day, coverage, snapshot, records)."""
    records, spans = read_cached(all_windows())
    records = add_classes(records)
    os_daily, known = opensky_daily(records, spans)
    dates = set(os_daily["date"])
    assert max(dates) <= LAST_ALLOWED_DATE, "a sampled date is after 2024-12-31 (D20/D37)"
    tf = load_tfmsc()
    day = build_day_table(os_daily, known, tfmsc_daily(tf, dates))
    snapshot = build_snapshot(day, tf_prior=tfmsc_daily(tf, prior_year_dates()))
    return day, coverage_table(day), snapshot, records


def main() -> int:
    try:
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    day, cov, snap, records = build_tables()
    OUT_COVERAGE.parent.mkdir(parents=True, exist_ok=True)
    cov.to_csv(OUT_COVERAGE, index=False)
    snap.to_csv(OUT_SNAPSHOT, index=False)
    OUT_REPORT.write_text(build_report(day, cov, snap, records, plan_facts()), encoding="utf-8")
    print(f"[read] {len(records)} OpenSky records; windows with data: {sorted(day['window_id'].unique())}")
    print(f"[output] {OUT_COVERAGE} ({len(cov)} rows)")
    print(f"[output] {OUT_SNAPSHOT} ({len(snap)} rows)")
    print(f"[output] {OUT_REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
