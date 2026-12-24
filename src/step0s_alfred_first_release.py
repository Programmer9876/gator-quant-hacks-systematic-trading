"""
step0s_alfred_first_release.py  --  job "fix_data" (FX-D2)

Finds, for each FRED series the factor library uses, the date each observation FIRST
appeared in ALFRED (the St. Louis Fed's archive of past data vintages). The factor library
uses that date as a floor under its rule-based public dates, so a month can never be
stamped public before it was really published.

Source: Federal Reserve Bank of St. Louis, ALFRED, keyless graph endpoint
  https://alfred.stlouisfed.org/graph/alfredgraph.csv?id=<CODE>&vintage_date=<d1>,<d2>,...
  accessed 2026-10-03. Public data, no key. The method (12 vintage dates per request, first
  vintage in which the observation is non-missing) is the one in data/raw/tester2_market_yf_alfred.py.

Run from the project root:
    python -m src.step0s_alfred_first_release            # fetch the series below
Output: data/factors/alfred_first_release.csv  (series_code, date, first_release)
DSPIC96 / PSAVERT / UNRATE / UMCSENT are copied from the earlier scan data/raw/tester2_alfred_first_release_*.csv
(same method, same vintage range) instead of being fetched again; without those files they are scanned like the others.
The scan sends about 360 requests per series. Finished series are kept in a .partial file next to the output, so a
broken run goes on where it stopped; the output is replaced only when every series is there.
"""
import io
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from src.config import DATA, RAW

OUT = DATA / "factors" / "alfred_first_release.csv"
SERIES = ["CPIAUCSL", "DJFUELUSGULF", "PCE", "HOUST", "CCSA", "NFCI", "RSAFS"]
SCAN_START, SCAN_END = "2014-12-01", "2026-10-03"   # vintages scanned (dev window starts 2015-01)
BATCH = 12          # vintage dates per request
THREADS = 6


def fetch_chunk(code, chunk):
    """One request: the series as it stood on each of the (up to 12) vintage dates."""
    url = ("https://alfred.stlouisfed.org/graph/alfredgraph.csv?id=" + ",".join([code] * len(chunk))
           + "&vintage_date=" + ",".join(d.strftime("%Y-%m-%d") for d in chunk))
    for _ in range(5):
        try:
            r = requests.get(url, timeout=90)
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text), na_values=".")
            df["observation_date"] = pd.to_datetime(df["observation_date"])
            df = df.set_index("observation_date")
            assert df.shape[1] == len(chunk)
            df.columns = list(chunk)
            return df
        except Exception:
            time.sleep(3)
    raise RuntimeError(f"ALFRED request failed for {code} {chunk[0]}")


def scan(code):
    """First vintage date in which each observation is non-missing."""
    days = pd.date_range(SCAN_START, SCAN_END, freq="D")
    chunks = [days[i:i + BATCH] for i in range(0, len(days), BATCH)]
    with ThreadPoolExecutor(THREADS) as ex:
        frames = list(ex.map(lambda c: fetch_chunk(code, c), chunks))   # chronological order kept
    first = {}
    for df in frames:
        for obs, row in df.iterrows():
            if obs in first:
                continue
            nn = row.dropna()
            if len(nn):
                first[obs] = nn.index[0]
    s = pd.Series(first, name="first_release").sort_index()
    return pd.DataFrame({"series_code": code, "date": s.index, "first_release": s.values})


def write(res, path):
    """Write with plain YYYY-MM-DD dates (the copied scans and the fresh ones use different formats).
    The file is swapped in whole: a run killed while writing must not leave half a series that looks finished."""
    res = res.copy()
    for c in ("date", "first_release"):
        res[c] = pd.to_datetime(res[c], format="mixed").dt.strftime("%Y-%m-%d")
    tmp_path = path.with_suffix(".tmp")
    res.to_csv(tmp_path, index=False)
    os.replace(tmp_path, path)


COPIED = ("DSPIC96", "PSAVERT", "UNRATE", "UMCSENT")   # scanned earlier, same method


def main():
    import sys
    parts = []
    if "--copy-only" in sys.argv and OUT.exists():
        # keep the fetched series already in the output, refresh only the copied ones
        old = pd.read_csv(OUT)
        parts.append(old[~old["series_code"].isin(COPIED)])
        for code in COPIED:
            parts.append(pd.read_csv(RAW / f"tester2_alfred_first_release_{code}.csv"))
        write(pd.concat(parts, ignore_index=True), OUT)
        print("refreshed copied series in", OUT)
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    partial = OUT.with_name(f"{OUT.stem}_to_{SCAN_END}.partial")   # the series finished so far
    finished = pd.read_csv(partial) if partial.exists() else pd.DataFrame({"series_code": []})
    for code in (*SERIES, *COPIED):
        t0 = time.time()
        earlier_scan = RAW / f"tester2_alfred_first_release_{code}.csv"
        if code in COPIED and earlier_scan.exists():
            parts.append(pd.read_csv(earlier_scan))
        elif (finished["series_code"] == code).any():
            parts.append(finished[finished["series_code"] == code])
        else:
            parts.append(scan(code))
        print(code, len(parts[-1]), "obs", round(time.time() - t0), "s", flush=True)
        res = pd.concat(parts, ignore_index=True)
        write(res, partial)
    os.replace(partial, OUT)
    print("wrote", OUT, len(res))


if __name__ == "__main__":
    main()
