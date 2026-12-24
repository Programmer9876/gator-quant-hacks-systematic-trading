"""
Independent VERIFIER tests (round 1) for job "adsb_visits": the memory-safe rewrite of the 'visits' stage of
src/step0j_adsb_visits.py (results/crash_audit/memory_risk.md section 3A, after the 2026-10-03 06:56 crash).

Run:  python -m pytest tests/test_recovery_adsb_visits.py -q

What this file checks, in plain words:
  A. SYNTHETIC (small made-up parquet files in a temp folder, no real data):
     1. _split_into_groups cuts the sorted aircraft list into consecutive groups, never splits an aircraft,
        covers every aircraft once and respects the size cap.
     2. _read_points_for_aircraft returns EXACTLY the frame the old code saw (pd.read_parquet of each whole day,
        pd.concat, keep the wanted aircraft): same rows, same order, same dtypes, missing text kept as missing.
     3. The grouped build gives the SAME visit rows (all columns, same order) as the old whole-window call,
        whatever the group size (1 point .. everything), including tied timestamps, missing callsigns,
        a missing icao24 and an aircraft that spans several days and several parquet row groups.
     4. The self-check really fires when the grouped rows differ from the plain method.
     5. Atomic write: if the build fails half way, the old output file is untouched and no .tmp file is
        left; a partial run (--windows) without --out is refused before anything is touched.
  B. REAL OUTPUTS (read-only; only data/adsb/visits.csv, _window_coverage.json and small filtered reads of
     the points parquets):
     6. all 6 windows are present with the expected visit counts (W5/W2/W1/W4/W3 equal the pre-crash log),
        in the standard window order, icao24 ascending inside each window, nothing in the 2025+ holdout,
        every arrival inside its window's UTC days.
     7. W5 equals the OLD 03:27 build: 24,748 rows, 10,922 LAS/HND/VGT rows (the numbers quoted in
        data/opensky/validation_report.md at 03:44, before any rewrite), and -- when the builder's preserved
        copy of the old file is present -- byte-identical and equal row-by-row after sorting all columns.
     8. _window_coverage.json lists all 48 parquet days and no missing days; no .tmp leftovers.
     9. Nothing was re-downloaded: every points parquet predates the crash and matches its status json.
    10. Real-data parity on random aircraft (seeded, NOT the builder's evenly spaced sample) of every window:
        my own plain read (pd.read_parquet per day with a filter, all columns, pd.concat) + the unchanged
        derive function reproduces the CSV rows as text.
    11. The round-1 tester's fully independent episode builder (tests/test_casino_adsb.py) agrees with the CSV
        for all HND aircraft of EVERY window (that test file itself now checks W5 only).

    12. (added by the verifier) W5 reproduces the ADS-B numbers that step0n wrote at 03:44 FROM THE OLD FILE into
        results/thesis_snapshot/validation_report.md (n and median dwell per aircraft class): an equality check
        on the old W5 that does not depend on the scratchpad copy of the old file.
    13. (opt-in, slow: set RUN_SLOW_ADSB=1, about 2-4 min) a real W5 rebuild into a temp file under the default
        memguard: peak committed memory (the script's own GetProcessMemoryInfo printout) < 2 GB, output
        byte-identical to the W5 block of visits.csv, data/adsb untouched.

Memory: the synthetic tests use a few MB. The real-data reads are filtered to a few dozen aircraft (well under
0.5 GB); visits.csv is 22 MB. The project memguard (installed by `import src` below) caps it at 4 GB anyway.
"""
import src  # noqa: F401  (installs the memory guard for this test process - project rule)

import hashlib
import io
import json
import os
import random
from argparse import Namespace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

import src.step0j_adsb_visits as m

ROOT = Path(__file__).resolve().parents[1]
ADSB = ROOT / "data" / "adsb"
POINTS = ADSB / "points"
VISITS = ADSB / "visits.csv"
COVERAGE = ADSB / "_window_coverage.json"

# Visit counts per window. W5..W3 come from the pre-crash log (the old whole-window code printed them just
# before it died at 06:56); W6 never finished before the crash.
EXPECTED_COUNTS = {"W5": 24748, "W2": 21595, "W1": 19654, "W4": 19711, "W3": 23924, "W6": 23373}

# Folder with the builder's copy of the OLD 03:27 visits.csv (outside the project; without the variable the comparison is
# skipped). Its _window_coverage.json twin has the sha256 that results/thesis_snapshot/MANIFEST.md recorded for that file.
OLD_DIR = Path(os.environ.get("ADSB_OLD_VISITS_DIR", "no folder with the old visits given"))
OLD_VISITS = OLD_DIR / "visits_OLD_0327.csv"
OLD_COVERAGE = OLD_DIR / "_window_coverage_OLD_0327.json"
OLD_COVERAGE_SHA256_IN_MANIFEST = "a81ca4b0a8ec36841c3a4e64121aed7bc693f2c791981fc89bab0cd3c48bc0d5"

CRASH_TIME = datetime(2026, 10, 3, 6, 56).timestamp()   # local time of the memory crash


# ====================================================================== synthetic helpers
def _synthetic_day(day_iso, aircraft, rng, t_start):
    """One made-up points table with the real 16-column layout. Each aircraft hops between the 8 airports'
    'at airport' state and 'away' state so that visits, origins, destinations and censoring all occur."""
    codes = list(m.AIRPORTS)
    rows = []
    for icao in aircraft:
        n = int(rng.integers(5, 40))
        home = codes[int(rng.integers(0, len(codes)))]
        t = t_start + float(rng.integers(0, 3600))
        for i in range(n):
            state = rng.random()
            if state < 0.5:      # on the ground at `home`
                code, dist, alt, ground = home, float(rng.uniform(0, 3.9)), np.nan, True
            elif state < 0.65:   # low near `home`
                code, dist, alt, ground = home, float(rng.uniform(0, 3.9)), \
                    m.AIRPORTS[home]["elev_ft"] + float(rng.uniform(0, 2500)), False
            elif state < 0.8:    # switch airport
                home = codes[int(rng.integers(0, len(codes)))]
                code, dist, alt, ground = home, float(rng.uniform(0, 3.9)), np.nan, True
            else:                # away / airborne
                code, dist, alt, ground = home, float(rng.uniform(5, 80)), 15000.0, False
            # some exact duplicate timestamps so the sort's tie handling matters
            if i == 0 or rng.random() > 0.15:
                t += float(rng.integers(1, 20000))
            cs = None if rng.random() < 0.4 else ["EJA1", "XSR2", "N1AB"][int(rng.integers(0, 3))]
            gs = None if rng.random() < 0.2 else float(rng.uniform(0, 300))
            rows.append((icao, "N" + icao[:3], ["GLF4", "C680", None][int(rng.integers(0, 3))],
                         "desc " + icao, None if rng.random() < 0.5 else "Owner LLC", "2001", day_iso,
                         t, 36.0, -115.0, alt, ground, gs, code, dist, cs))
    cols = ["icao24", "registration", "type_code", "desc", "ownOp", "year", "src_date", "t_utc", "lat", "lon",
            "alt_ft", "on_ground", "gs", "nearest_airport", "nearest_dist_km", "flight_callsign"]
    df = pd.DataFrame.from_records(rows, columns=cols)
    return df.sample(frac=1.0, random_state=int(rng.integers(0, 10**6))).reset_index(drop=True)  # file order random


@pytest.fixture(scope="module")
def synth_days(tmp_path_factory):
    """Three day files of 12 aircraft (some only on some days, one with a missing icao24), small row groups."""
    folder = tmp_path_factory.mktemp("synth_points")
    rng = np.random.default_rng(20261003)
    ids = [f"a{n:05x}" for n in range(12)]
    paths = []
    previous = None
    t0 = datetime(2024, 11, 18, tzinfo=timezone.utc).timestamp()
    for k, day in enumerate(["2024-11-18", "2024-11-19", "2024-11-20"]):
        todays = [a for i, a in enumerate(ids) if (i + k) % 4 != 0]
        df = _synthetic_day(day, todays, rng, t0 + k * 86400)
        if previous is not None:
            # the same fix (same aircraft, same t_utc) also present in the NEXT day's file with another callsign:
            # then only the day-by-day read order decides which comes first after the sort, so a wrong day order
            # changes the callsign vote (made these exact-ties on purpose)
            dup = previous[previous["icao24"].notna()].iloc[:60].copy()
            dup["flight_callsign"] = "TIE9"
            dup["src_date"] = day
            df = pd.concat([df, dup], ignore_index=True)
        previous = df
        df.loc[3, "icao24"] = None                     # a point without icao24 (old code dropped it in groupby)
        p = folder / f"{day}.parquet"
        df.to_parquet(p, engine="pyarrow", index=False, row_group_size=37)   # many row groups
        paths.append(p)
    return paths


def _old_whole_window_frame(paths):
    """The OLD read path exactly: every column of every day, plain pd.read_parquet, then pd.concat."""
    return pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)


def _rows_to_csv_text(rows):
    return pd.DataFrame(rows).to_csv(index=False)


# ====================================================================== A. synthetic tests
def test_split_into_groups_invariants():
    rng = random.Random(5)
    counts = {f"{rng.randrange(16**6):06x}": rng.randint(1, 500) for _ in range(300)}
    counts["ffffff"] = 5000                                    # one aircraft bigger than the cap
    for cap in (1, 100, 499, 1000, 10**9):
        groups = m._split_into_groups(counts, cap)
        flat = [a for g in groups for a in g]
        assert flat == sorted(counts), "groups must be consecutive ranges of the sorted ids, each id once"
        for g in groups:
            total = sum(counts[a] for a in g)
            assert total <= cap or len(g) == 1, "a group over the cap must be a single (unsplittable) aircraft"
        # greedy: no two neighbouring groups could have been merged under the cap
        for g1, g2 in zip(groups, groups[1:]):
            assert sum(counts[a] for a in g1) + counts[g2[0]] > cap


def test_read_points_equals_old_plain_read(synth_days):
    old = _old_whole_window_frame(synth_days)
    for subset in (["a00000"], ["a00003", "a00007", "a0000b"], sorted(set(old["icao24"].dropna()))):
        new = m._read_points_for_aircraft(synth_days, subset)
        expected = old[old["icao24"].isin(subset)][m.VISIT_COLS].reset_index(drop=True)
        pd.testing.assert_frame_equal(new.reset_index(drop=True), expected, check_dtype=True)
        # missing text must stay missing (not "None"/"nan" strings)
        assert new["flight_callsign"].isna().sum() == expected["flight_callsign"].isna().sum()


@pytest.mark.parametrize("max_points", [1, 13, 60, 200, 10**9])
def test_grouped_build_equals_whole_window(synth_days, max_points):
    old_rows = m.derive_visits_for_window("W5", _old_whole_window_frame(synth_days))
    new_rows = m.derive_visits_in_groups("W5", synth_days, max_points=max_points, n_check=0)
    assert len(old_rows) > 30, "synthetic data should produce a fair number of visits"
    assert _rows_to_csv_text(new_rows) == _rows_to_csv_text(old_rows)
    pd.testing.assert_frame_equal(pd.DataFrame(new_rows), pd.DataFrame(old_rows))


def test_self_check_passes_and_detects_a_difference(synth_days):
    rows = m.derive_visits_in_groups("W5", synth_days, max_points=50, n_check=0)
    ids = sorted({r["icao24"] for r in rows})
    m._check_sample("W5", synth_days, ids, rows, n_check=len(ids))           # identical -> no error
    bad = [dict(r) for r in rows]
    bad[len(bad) // 2]["dwell_hours"] += 0.001
    with pytest.raises(RuntimeError, match="SELF-CHECK FAILED"):
        m._check_sample("W5", synth_days, ids, bad, n_check=len(ids))
    with pytest.raises(RuntimeError, match="SELF-CHECK FAILED"):
        m._check_sample("W5", synth_days, ids, rows[:-1], n_check=len(ids))  # a missing visit


def _fake_points_dir(tmp_path, synth_days, windows):
    """A points folder holding a copy of the synthetic day for every day of the given windows."""
    pts = tmp_path / "points"
    pts.mkdir()
    for wid in windows:
        for i, d in enumerate(m.window_days(wid)):
            (pts / f"{d.isoformat()}.parquet").write_bytes(synth_days[i % len(synth_days)].read_bytes())
    return pts


def test_atomic_write_failure_leaves_old_file(tmp_path, synth_days, monkeypatch):
    monkeypatch.setattr(m, "POINTS_DIR", _fake_points_dir(tmp_path, synth_days, ["W5", "W2"]))
    monkeypatch.setattr(m, "ADSB_DIR", tmp_path)              # coverage json would go here (must not be written)
    out = tmp_path / "out.csv"
    out.write_text("OLD CONTENT\n")
    real = m.derive_visits_in_groups
    calls = {"n": 0}

    def failing(wid, paths, max_points=m.MAX_GROUP_POINTS, n_check=m.CHECK_AIRCRAFT):
        calls["n"] += 1
        if calls["n"] == 2:
            raise MemoryError("simulated crash in the 2nd window")
        return real(wid, paths, max_points, n_check)

    monkeypatch.setattr(m, "derive_visits_in_groups", failing)
    args = Namespace(windows="W5,W2", out=str(out), group_points=40, check=5)
    with pytest.raises(MemoryError):
        m.cmd_visits(args)
    assert out.read_text() == "OLD CONTENT\n", "old output must be untouched after a failed build"
    assert not (tmp_path / "out.csv.tmp").exists(), "temp file must be removed after a failed build"
    assert not (tmp_path / "_window_coverage.json").exists()

    # the same run without the failure replaces the file in one go, leaves no temp file and, being a --out
    # test run, still does not write a coverage json
    monkeypatch.setattr(m, "derive_visits_in_groups", real)
    m.cmd_visits(args)
    text = out.read_text()
    assert text != "OLD CONTENT\n" and not (tmp_path / "out.csv.tmp").exists()
    got = pd.read_csv(out)
    assert list(dict.fromkeys(got["window_id"])) == ["W5", "W2"]
    assert not (tmp_path / "_window_coverage.json").exists()


def test_partial_run_without_out_is_refused(tmp_path, monkeypatch):
    sentinel = tmp_path / "visits.csv"
    sentinel.write_text("KEEP\n")
    monkeypatch.setattr(m, "VISITS_CSV", sentinel)
    with pytest.raises(SystemExit):
        m.cmd_visits(Namespace(windows="W5", out=None, group_points=10, check=0))
    assert sentinel.read_text() == "KEEP\n"
    with pytest.raises(SystemExit):
        m.cmd_visits(Namespace(windows="W9", out=str(tmp_path / "x.csv"), group_points=10, check=0))


# ====================================================================== B. real outputs (read-only)
@pytest.fixture(scope="module")
def visits_text():
    if not VISITS.exists():
        pytest.skip("data/adsb/visits.csv not built")
    return pd.read_csv(VISITS, dtype=str, keep_default_na=False)


def test_all_six_windows_present_with_expected_counts(visits_text):
    counts = visits_text["window_id"].value_counts().to_dict()
    assert counts == EXPECTED_COUNTS
    assert len(visits_text) == sum(EXPECTED_COUNTS.values()) == 133005
    # windows appear as contiguous blocks in the standard order, icao24 ascending inside each block
    order = list(dict.fromkeys(visits_text["window_id"]))
    assert order == list(m.WINDOWS)
    block_starts = (visits_text["window_id"] != visits_text["window_id"].shift()).sum()
    assert block_starts == 6
    for wid, g in visits_text.groupby("window_id", sort=False):
        ids = g["icao24"].tolist()
        assert ids == sorted(ids), wid


def test_arrivals_inside_window_and_no_holdout(visits_text):
    arr = pd.to_datetime(visits_text["arr_time_utc"], utc=True)
    assert arr.max() < pd.Timestamp("2025-01-01", tz="UTC")
    for wid, (s, e, _) in m.WINDOWS.items():
        a = arr[visits_text["window_id"] == wid]
        assert a.min() >= pd.Timestamp(s, tz="UTC"), wid
        assert a.max() < pd.Timestamp(e, tz="UTC") + pd.Timedelta(days=1), wid


def test_w5_equals_old_0327_build(visits_text):
    w5 = visits_text[visits_text["window_id"] == "W5"]
    # independent numbers written by step0n at 03:44 from the OLD file (data/opensky/validation_report.md)
    assert len(w5) == 24748
    assert w5["airport"].isin(["LAS", "HND", "VGT"]).sum() == 10922
    if not OLD_VISITS.exists():
        pytest.skip("builder's copy of the old 03:27 visits.csv not present (scratchpad cleaned)")
    # the old copy is genuine: its coverage twin has the hash recorded in the thesis snapshot MANIFEST
    if OLD_COVERAGE.exists():
        assert hashlib.sha256(OLD_COVERAGE.read_bytes()).hexdigest() == OLD_COVERAGE_SHA256_IN_MANIFEST
    old_bytes = OLD_VISITS.read_bytes()
    new_bytes = VISITS.read_bytes()
    assert new_bytes[:len(old_bytes)] == old_bytes, "W5 block must be byte-identical to the old file"
    old = pd.read_csv(OLD_VISITS, dtype=str, keep_default_na=False)
    assert (old["window_id"] == "W5").all() and len(old) == 24748
    cols = list(old.columns)
    assert cols == list(visits_text.columns)
    a = old.sort_values(cols).reset_index(drop=True)
    b = w5[cols].sort_values(cols).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_coverage_json_complete_and_no_tmp_leftovers():
    cov = json.loads(COVERAGE.read_text())
    assert list(cov) == list(m.WINDOWS)
    for wid in m.WINDOWS:
        assert cov[wid]["missing"] == [], wid
        assert cov[wid]["have"] == [d.isoformat() for d in m.window_days(wid)], wid
    have = sorted(d for w in cov.values() for d in w["have"])
    assert have == sorted(p.stem for p in POINTS.glob("*.parquet")) and len(have) == 48
    assert not list(ADSB.glob("*.tmp")), "no temp files may be left in data/adsb"


def test_nothing_was_redownloaded():
    VISITS.stat()        # FileNotFoundError: skipped without the private files (tests/conftest.py)
    files = sorted(POINTS.glob("*.parquet"))
    assert len(files) == 48
    for p in files:
        assert p.stat().st_mtime < CRASH_TIME, f"{p.name} was rewritten after the crash"
        st = json.loads((ADSB / "_status" / f"{p.stem}.json").read_text())
        assert st["status"] == "ok"
        assert st["n_points_written"] == pq.ParquetFile(p).metadata.num_rows, p.name


def _plain_rows_as_text(wid, sample):
    """My own plain read: whole-row pd.read_parquet per day filtered to `sample`, concat, unchanged derive."""
    frames = [pd.read_parquet(POINTS / f"{d.isoformat()}.parquet", filters=[("icao24", "in", sample)])
              for d in m.window_days(wid)]
    df = pd.concat(frames, ignore_index=True)
    rows = m.derive_visits_for_window(wid, df)
    return pd.read_csv(io.StringIO(pd.DataFrame(rows).to_csv(index=False)), dtype=str, keep_default_na=False)


@pytest.mark.parametrize("wid", list(EXPECTED_COUNTS))
def test_real_parity_random_aircraft(visits_text, wid):
    win = visits_text[visits_text["window_id"] == wid].reset_index(drop=True)
    ids = sorted(win["icao24"].unique())
    rng = random.Random(sum(map(ord, wid)) * 7919)   # fixed seed per window; random, unlike the builder's even spacing
    sample = sorted(rng.sample(ids, 25))
    mine = _plain_rows_as_text(wid, sample)
    theirs = win[win["icao24"].isin(sample)].reset_index(drop=True)
    assert len(theirs) > 0
    pd.testing.assert_frame_equal(mine, theirs)


@pytest.mark.parametrize("wid", list(EXPECTED_COUNTS))
def test_independent_episode_builder_every_window(visits_text, wid):
    """tests/test_casino_adsb.py::test_rederive_subset_matches was scoped to W5 by the builder. Here the SAME
    independent episode builder (the round-1 tester's own code, not the script's derive function) is run on
    every window, so the scoping cannot hide a problem in W1-W4/W6. All HND aircraft of the window."""
    from tests.test_casino_adsb import _independent_visits
    days = {d.isoformat() for d in m.window_days(wid)}
    files = sorted(f for f in POINTS.glob("*.parquet") if f.stem in days)
    w = visits_text[visits_text["window_id"] == wid]
    ids = sorted(w.loc[w["airport"] == "HND", "icao24"].unique())
    cols = ["icao24", "t_utc", "lat", "lon", "alt_ft", "on_ground"]
    df = pd.concat([pd.read_parquet(f, columns=cols, filters=[("icao24", "in", ids)]) for f in files],
                   ignore_index=True)
    mine = _independent_visits(df)
    theirs = w[w["icao24"].isin(ids)].copy()
    theirs["dwell_hours"] = theirs["dwell_hours"].astype(float)
    merged = theirs.merge(mine, on=["icao24", "airport", "arr_time_utc"], how="outer", indicator=True)
    assert (merged["_merge"] == "both").all(), merged["_merge"].value_counts().to_dict()
    assert (np.abs(merged["dwell_hours"] - merged["dwell"]) < 0.002).all()
    assert ((merged["censored_left"] == "True") == merged["cl"]).all()
    assert ((merged["censored_right"] == "True") == merged["cr"]).all()


# ====================================================================== C. added by the round-1 verifier
SNAPSHOT_REPORT = ROOT / "results" / "thesis_snapshot" / "validation_report.md"


def test_w5_reproduces_step0n_numbers_from_old_file(visits_text):
    """step0n_opensky_visits.py wrote, at 03:44 and from the OLD 03:27 visits.csv (W5 only), the n and median dwell
    of the LAS/HND/VGT visits per aircraft class (frozen copy in results/thesis_snapshot/validation_report.md).
    The new W5 block must give the same numbers with step0n's own classifier (same code path as step0n)."""
    import re
    if not SNAPSHOT_REPORT.exists():
        pytest.skip("thesis snapshot report not present")
    from src.step0n_opensky_visits import classify_aircraft
    text = SNAPSHOT_REPORT.read_text(encoding="utf-8")
    old = {cls: (int(n), float(med)) for cls, n, med in
           re.findall(r"- (\w+): OpenSky-2019 n=\d+ median=[\d.]+h\s+\|\s+ADS-B-2023-24 n=(\d+) median=([\d.]+)h", text)}
    assert set(old) >= {"bizjet", "turboprop", "airline"}, old
    w5 = visits_text[visits_text["window_id"] == "W5"]
    vegas = w5[w5["airport"].isin(["LAS", "HND", "VGT"])].copy()
    vegas["dwell_hours"] = pd.to_numeric(vegas["dwell_hours"], errors="coerce")
    vegas = vegas.dropna(subset=["dwell_hours"])
    cls = vegas["type_code"].replace("", np.nan).apply(classify_aircraft)
    for name, (n_old, med_old) in old.items():
        s = vegas.loc[cls == name, "dwell_hours"]
        assert len(s) == n_old, (name, len(s), n_old)
        assert round(float(s.median()), 2) == med_old, (name, s.median(), med_old)


@pytest.mark.skipif(os.environ.get("RUN_SLOW_ADSB") != "1", reason="slow real rebuild; set RUN_SLOW_ADSB=1")
def test_real_w5_rebuild_peak_memory_and_bytes(tmp_path):
    """Rebuild W5 (the biggest window, 24.35M points) into a temp file in a separate process under the DEFAULT
    memguard (nothing overridden) and check the peak memory the script itself reports, plus byte equality."""
    import re
    import subprocess
    import sys
    before = (VISITS.stat().st_mtime, COVERAGE.stat().st_mtime)
    out = tmp_path / "w5.csv"
    env = {k: v for k, v in os.environ.items() if not k.startswith("MEMGUARD")}
    proc = subprocess.run([sys.executable, "-m", "src.step0j_adsb_visits", "visits", "--windows", "W5",
                           "--out", str(out)], cwd=str(ROOT), env=env, capture_output=True, text=True,
                          timeout=1800)
    assert proc.returncode == 0, proc.stderr[-2000:]
    peak = re.search(r"Peak memory of this run: ([\d.]+) GB committed .*cap ([\d.]+) GB per process", proc.stdout)
    assert peak, proc.stdout[-2000:]
    assert float(peak.group(2)) == 4.0, "default 4 GB memguard must be active"
    assert float(peak.group(1)) < 2.0, f"peak {peak.group(1)} GB"
    assert "self-check OK" in proc.stdout
    new = out.read_bytes()
    assert VISITS.read_bytes()[:len(new)] == new, "W5 rebuild must equal the W5 block of visits.csv byte for byte"
    if OLD_VISITS.exists():
        assert new == OLD_VISITS.read_bytes()
    assert (VISITS.stat().st_mtime, COVERAGE.stat().st_mtime) == before, "a --out run must not touch data/adsb"
