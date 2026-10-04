"""
Tester (round 1) checks for src/step0j_adsb_visits.py and its outputs in data/adsb/.

Offline: these tests never touch the network. They re-derive things with the tester's own
code from the builder's per-day points parquet, the owner's TFMSC file and the script's
own derive function run on small synthetic tracks.

Run:  python -m pytest tests/test_casino_adsb.py -q
"""
from __future__ import annotations

import json
import re
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
ADSB = ROOT / "data" / "adsb"
POINTS = ADSB / "points"
VISITS = ADSB / "visits.csv"
SCRIPT = ROOT / "src" / "step0j_adsb_visits.py"
TFMSC = ROOT / "TFMSC-Report-98189.xls"
CLASSES = ROOT / "data" / "aircraft_classes.csv"
LA = ZoneInfo("America/Los_Angeles")
HOLDOUT_START = pd.Timestamp("2025-01-01", tz="UTC")

REQUIRED_COLS = [
    "icao24", "registration", "type_code", "desc", "ownOp", "airport", "arr_time_utc",
    "dep_time_utc", "censored_left", "censored_right", "dwell_hours", "origin_airport",
    "origin_distance_km", "dest_airport", "arr_dow_local", "arr_hour_local", "window_id",
    "is_touch_and_go", "flight_callsign",
]

# Same reference coordinates the builder took from OurAirports (checked against the task's
# LAS/HND/VGT coords: all within 0.25 km).
AP = {"LAS": (36.083361, -115.151817, 2181), "HND": (35.9728012085, -115.134002686, 2492),
      "VGT": (36.209074, -115.193982, 2205), "TEB": (40.850101, -74.060799, 9),
      "PBI": (26.683201, -80.095596, 19), "VNY": (34.209801, -118.489998, 802),
      "SDL": (33.622898101807, -111.91100311279, 1510), "OPF": (25.907, -80.278397, 8)}
TASK_COORDS = {"LAS": (36.0840, -115.1537), "HND": (35.9728, -115.1344), "VGT": (36.2107, -115.1945)}


def hav(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.minimum(1, np.sqrt(a)))


@pytest.fixture(scope="module")
def visits():
    if not VISITS.exists():
        pytest.skip("data/adsb/visits.csv not built yet")
    return pd.read_csv(VISITS)


@pytest.fixture(scope="module")
def mod():
    import src.step0j_adsb_visits as m
    return m


# ------------------------------------------------------------------ schema / basic integrity
def test_schema(visits):
    missing = [c for c in REQUIRED_COLS if c not in visits.columns]
    assert not missing, f"visits.csv missing columns {missing}"
    assert len(visits) > 0


def test_airport_coords_match_task(mod):
    for c, (la, lo) in TASK_COORDS.items():
        a = mod.AIRPORTS[c]
        assert hav(la, lo, a["lat"], a["lon"]) < 0.5, c


def test_dep_nan_iff_censored_right_and_dwell_consistent(visits):
    v = visits
    assert (v["dep_time_utc"].isna() == v["censored_right"]).all()
    unc = v[~v["censored_right"]]
    d = (pd.to_datetime(unc["dep_time_utc"], utc=True) - pd.to_datetime(unc["arr_time_utc"], utc=True))
    assert (np.abs(d.dt.total_seconds() / 3600 - unc["dwell_hours"]) < 0.01).all()
    assert (v["dwell_hours"] >= 0).all()


def test_local_dow_hour_recomputed(visits):
    """arr_dow_local / arr_hour_local must be America/Los_Angeles (DST-aware) of arr_time_utc."""
    loc = pd.to_datetime(visits["arr_time_utc"], utc=True).dt.tz_convert(LA)
    assert (loc.dt.hour.to_numpy() == visits["arr_hour_local"].to_numpy()).all()
    assert (loc.dt.day_name().to_numpy() == visits["arr_dow_local"].to_numpy()).all()


# ------------------------------------------------------------------ holdout rule
def test_holdout_no_2025_data(mod, visits):
    for wid, (s, e, _) in mod.WINDOWS.items():
        assert date.fromisoformat(e) <= date(2024, 12, 31), wid
    assert pd.to_datetime(visits["arr_time_utc"], utc=True).max() < HOLDOUT_START
    for p in POINTS.glob("*.parquet"):
        assert date.fromisoformat(p.stem) <= date(2024, 12, 31), p.name
    # and the script fits nothing (no sklearn/statsmodels/fit calls)
    src = SCRIPT.read_text(encoding="utf-8")
    assert not re.search(r"\.fit\(|sklearn|statsmodels", src)


def test_w6_not_substituted(mod):
    assert mod.WINDOWS["W6"][:2] == ("2023-10-11", "2023-10-18")


# ------------------------------------------------------------------ honest status / coverage
def test_status_matches_files(mod):
    for wid in mod.WINDOWS:
        for d in mod.window_days(wid):
            sp = ADSB / "_status" / f"{d.isoformat()}.json"
            pp = POINTS / f"{d.isoformat()}.parquet"
            if sp.exists():
                st = json.loads(sp.read_text())
                if st["status"] == "ok":
                    assert pp.exists(), d
                assert st.get("status") != "missing_release" or not st.get("skipped_by_scope"), \
                    f"{d}: scope-skip disguised as missing_release"
            else:
                assert not pp.exists(), f"{d}: parquet without status"
    cov = json.loads((ADSB / "_window_coverage.json").read_text())
    have = sorted(d for w in cov.values() for d in w["have"])
    assert have == sorted(p.stem for p in POINTS.glob("*.parquet"))


# ------------------------------------------------------------------ sources cited
def test_sources_cited():
    src = SCRIPT.read_text(encoding="utf-8")
    head = src[:6000]
    for needle in ["github.com/adsblol/globe_history_2023", "github.com/adsblol/globe_history_2024",
                   "Open Database License", "ourairports", "aspm.faa.gov/tfms/sys/Airport.asp",
                   "Accessed"]:
        assert needle.lower() in head.lower(), needle
    readme = (ADSB / "README_SOURCES.txt").read_text(encoding="utf-8")
    assert "ODbL" in readme and "adsb.lol" in readme


# ------------------------------------------------------------------ independent re-derivation (real data)
def _independent_visits(df):
    """Tester's own episode builder: run of consecutive at-airport fixes (same airport) per aircraft."""
    df = df.sort_values(["icao24", "t_utc"], kind="stable").reset_index(drop=True)
    D = np.stack([hav(df.lat.values, df.lon.values, a[0], a[1]) for a in AP.values()], 1)
    codes = np.array(list(AP))
    k = D.argmin(1)
    ap, dist = codes[k], D[np.arange(len(df)), k]
    elev = np.array([a[2] for a in AP.values()])[k]
    at = (dist <= 4.0) & (df.on_ground.values | ((df.alt_ft.values - elev) < 2000))
    key = pd.Series(np.where(at, ap, "_"))
    run = ((df.icao24 != df.icao24.shift()) | (key != key.shift())).cumsum()
    df = df.assign(ap=ap, at=at, run=run.values,
                   first=df.groupby("icao24").cumcount() == 0,
                   last=df.groupby("icao24").cumcount(ascending=False) == 0)
    e = df[df["at"]].groupby("run").agg(icao24=("icao24", "first"), airport=("ap", "first"),
                                         arr=("t_utc", "min"), dep=("t_utc", "max"),
                                         cl=("first", "any"), cr=("last", "any"))
    e["arr_time_utc"] = pd.to_datetime(e.arr, unit="s", utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    e["dwell"] = (e.dep - e.arr) / 3600
    return e


def test_rederive_subset_matches(visits, mod):
    # Visits are derived per 8-day window, so the independent re-derivation must read the days of that ONE window.
    # (This used to read every points file. That was only right while W5 was the only window on disk; with all 48 days
    # it also derives the other five windows' visits and joins an aircraft's tracks across windows: the failure
    # {'right_only': 4436, 'both': 1742, 'left_only': 51} is the same whether visits.csv holds W5 only or all 6 windows.)
    w5_days = {d.isoformat() for d in mod.window_days("W5")}
    files = sorted(f for f in POINTS.glob("*.parquet") if f.stem in w5_days)
    if not files:
        pytest.skip("no points")
    # all aircraft seen at HND (a manageable subset), every day of W5 that exists
    w5 = visits[visits.window_id == "W5"]
    ids = sorted(w5.loc[w5.airport == "HND", "icao24"].unique())
    cols = ["icao24", "t_utc", "lat", "lon", "alt_ft", "on_ground"]
    df = pd.concat([pd.read_parquet(f, columns=cols, filters=[("icao24", "in", ids)]) for f in files],
                   ignore_index=True)
    mine = _independent_visits(df)
    theirs = w5[w5.icao24.isin(ids)]
    m = theirs.merge(mine, on=["icao24", "airport", "arr_time_utc"], how="outer", indicator=True)
    assert (m["_merge"] == "both").all(), m["_merge"].value_counts().to_dict()
    assert (np.abs(m.dwell_hours - m.dwell) < 0.002).all()
    assert (m.censored_left == m.cl).all() and (m.censored_right == m.cr).all()


# ------------------------------------------------------------------ synthetic unit tests of derive logic
def _pts(rows, icao="abc123"):
    out = []
    for t, code, dist_km, alt, ground in rows:
        out.append(dict(icao24=icao, registration="N1", type_code="GLF4", desc="G-IV", ownOp=None,
                        t_utc=float(t), lat=0.0, lon=0.0, alt_ft=alt, on_ground=ground, gs=None,
                        nearest_airport=code, nearest_dist_km=dist_km, flight_callsign=None))
    return pd.DataFrame(out)


T0 = datetime(2024, 7, 11, 0, 0, tzinfo=timezone.utc).timestamp()   # summer: PDT = UTC-7


def test_silent_parked_stay_is_one_visit(mod):
    rows = [(T0, "LAS", 50.0, 20000.0, False),            # en route (away)
            (T0 + 600, "LAS", 3.0, 3500.0, False),         # final approach
            (T0 + 900, "LAS", 0.5, None, True),            # taxi in, then silent 2 days
            (T0 + 2 * 86400, "LAS", 0.5, None, True),      # power up
            (T0 + 2 * 86400 + 600, "LAS", 3.5, 3800.0, False),
            (T0 + 2 * 86400 + 900, "LAS", 30.0, 15000.0, False)]
    out = mod.derive_visits_for_window("W4", _pts(rows))
    assert len(out) == 1
    r = out[0]
    assert not r["censored_left"] and not r["censored_right"]
    assert abs(r["dwell_hours"] - (2 * 86400) / 3600) < 0.01
    assert r["arr_hour_local"] == 17 and r["arr_dow_local"] == "Wednesday"   # 00:10Z Jul 11 = 17:10 PDT Jul 10
    assert not r["is_touch_and_go"]


def test_away_fix_splits_visits_and_origin_dest(mod):
    rows = [(T0, "VNY", 0.5, None, True),
            (T0 + 600, "VNY", 20.0, 9000.0, False),
            (T0 + 3600, "LAS", 0.5, None, True),
            (T0 + 7200, "LAS", 20.0, 9000.0, False),
            (T0 + 9000, "LAS", 0.5, None, True)]
    out = mod.derive_visits_for_window("W4", _pts(rows))
    assert [o["airport"] for o in out] == ["VNY", "LAS", "LAS"]
    assert out[0]["censored_left"] and not out[0]["censored_right"]
    assert out[1]["origin_airport"] == "VNY" and out[1]["dest_airport"] == "LAS"
    assert out[2]["censored_right"] and out[2]["dep_time_utc"] is None


def test_touch_and_go_not_asserted_for_censored_visits(mod):
    """A plane that lands and is still parked when data ends has an UNKNOWN dwell (lower bound
    only). Calling it a touch-and-go mislabels exactly the long casino stays the model needs."""
    rows = [(T0, "LAS", 30.0, 9000.0, False),
            (T0 + 300, "LAS", 3.0, 3500.0, False),
            (T0 + 400, "LAS", 0.4, None, True)]            # last fix in window: parked
    r = mod.derive_visits_for_window("W4", _pts(rows))[0]
    assert r["censored_right"]
    assert r["is_touch_and_go"] is not True and r["is_touch_and_go"] != True  # noqa: E712


def test_real_data_censored_rows_not_flagged_touch_and_go(visits):
    bad = visits[(visits.censored_left | visits.censored_right) & visits.is_touch_and_go]
    assert len(bad) == 0, (f"{len(bad)} censored visits ({len(bad)/len(visits):.0%} of rows) are flagged "
                           "is_touch_and_go although their true dwell is unknown")


# ------------------------------------------------------------------ TFMSC cross-check (tester's own parser)
def _tfmsc_days(days_mdy):
    span = re.compile(r"<span >(.*?)</span>")
    rows, cells = [], []
    with open(TFMSC, encoding="iso-8859-1") as f:
        for line in f:
            if line.startswith("<tr"):
                cells = []
            elif line.startswith("</tr"):
                if len(cells) == 12 and cells[1] in days_mdy:
                    rows.append(cells)
                cells = []
            elif line.startswith("<td"):
                m = span.search(line)
                if m:
                    cells.append(m.group(1).strip())
    t = pd.DataFrame([[r[0], r[1], r[4], r[6]] for r in rows], columns=["airport", "date", "actype", "arr"])
    t["airport"] = t.airport.str.split(" - ").str[0].str.strip()
    t["ac_code"] = t.actype.str.split(" - ").str[0].str.strip()
    t["arr"] = pd.to_numeric(t.arr.str.replace(",", ""))
    return t


def test_tfmsc_bizjet_order_of_magnitude(visits):
    if not TFMSC.exists() or not CLASSES.exists():
        pytest.skip("TFMSC file or aircraft_classes.csv missing")
    have = {p.stem for p in POINTS.glob("*.parquet")}
    v = visits[visits.airport.isin(["LAS", "HND", "VGT"])].copy()
    v["ld"] = pd.to_datetime(v.arr_time_utc, utc=True).dt.tz_convert(LA).dt.date
    full = sorted(d for d in v.ld.unique()
                  if d.isoformat() in have and (d + pd.Timedelta(days=1)).isoformat() in have)
    assert full, "no fully covered local day"
    biz = set(pd.read_csv(CLASSES).query("is_bizjet == 1").ac_code)
    t = _tfmsc_days({d.strftime("%m/%d/%Y") for d in full})
    tf_biz = t[t.ac_code.isin(biz)].arr.sum()
    # real arrivals only: not already parked at window start (censored_left is NOT an arrival)
    a = v[v.ld.isin(full) & v.type_code.isin(biz) & ~v.censored_left]
    ratio = len(a) / tf_biz
    assert 0.5 < ratio < 2.0, ratio
