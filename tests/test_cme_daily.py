"""
test_cme_daily.py -- the daily rows of Yahoo (daily() of src/cme/option_data.py) on small made-up files. No real data, no network.
"""
import json
import os

import numpy as np
import pandas as pd
import pytest

from src.cme import option_data as od
from src.cme.data import DEV_END

DAYS = pd.bdate_range("2018-01-02", "2018-02-28").drop(["2018-01-15", "2018-02-19"])


def stamp(day, hour=14, minute=30) -> int:
    return int((pd.Timestamp(day) + pd.Timedelta(hours=hour, minutes=minute)).tz_localize("America/New_York").timestamp())


def yahoo_file(folder, ticker, close, dividends=None, splits=None, days=DAYS):
    ev = {}
    if dividends:
        ev["dividends"] = {str(i): {"date": stamp(d, 9), "amount": a} for i, (d, a) in enumerate(dividends.items())}
    if splits:
        ev["splits"] = {str(i): {"date": stamp(d, 9), "numerator": a, "denominator": b} for i, (d, (a, b)) in enumerate(splits.items())}
    x = [None if np.isnan(v) else float(v) for v in close]
    r = {"meta": {"exchangeTimezoneName": "America/New_York"}, "timestamp": [stamp(d, 9) for d in days], "indicators": {"quote": [{k: x for k in ("open", "high", "low", "close", "volume")}]}, "events": ev}
    f = folder / (ticker.replace("^", "_") + ".json")
    f.write_text(json.dumps({"chart": {"result": [r]}}))
    return f


@pytest.fixture
def series(tmp_path, monkeypatch):
    """The folder of the raw files; the later years are locked."""
    folder = tmp_path / "yahoo"
    folder.mkdir()
    monkeypatch.setenv("CME_YAHOO_RAW", str(folder))
    monkeypatch.delenv("CME_HOLDOUT", raising=False)
    monkeypatch.setattr("src.cme.yahoo._get", lambda url: pytest.fail("no test may use the network"))
    return folder


@pytest.mark.parametrize("copied", [False, True])
def test_a_running_day_is_left_out_also_after_a_copy(series, copied):
    """The row of a running day has the time of the last trade. The date of the file says the same until somebody copies it."""
    f = yahoo_file(series, "SPY", [100.0, 101.0, 55.0], days=DAYS[:3])
    a = json.loads(f.read_text())
    a["chart"]["result"][0]["timestamp"][2] = stamp(DAYS[2], 12, 41)
    f.write_text(json.dumps(a))
    t = stamp(DAYS[2] + pd.Timedelta(days=3 if copied else 0), 12, 42)
    os.utime(f, (t, t))
    assert od.daily("SPY")["close"].tolist() == [100.0, 101.0]


def test_a_day_given_twice_keeps_its_close_when_the_second_row_is_empty(series):
    yahoo_file(series, "SPY", [100.0, 101.0, np.nan, 102.0, 103.0, 104.0], days=DAYS[[0, 1, 1, 2, 3, 3]])
    assert od.daily("SPY")["close"].tolist() == [100.0, 101.0, 102.0, 104.0]


def _supplier(days, close, splits):
    """Answers like Yahoo: the rows and the splits between the two dates, everything after DEV_END is 999. -> function, list of questions"""
    asked = []

    def get(url):
        q = dict(x.split("=") for x in url.split("?")[1].split("&"))
        lo, hi = int(q["period1"]), int(q["period2"])
        asked.append((url.split("/")[-1].split("?")[0], lo, hi))
        n = [i for i, d in enumerate(days) if lo <= stamp(d, 9, 30) <= hi]
        r = {"meta": {"exchangeTimezoneName": "America/New_York"}, "timestamp": [stamp(days[i], 9, 30) for i in n], "events": {"splits": {str(i): {"date": stamp(d, 9, 30), "numerator": a, "denominator": 1} for i, (d, a) in
             enumerate(splits.items()) if lo <= stamp(d, 9, 30) <= hi}} if asked[-1][0] == "XYZ" else {}, "indicators": {"quote": [{k: [float(close[i]) for i in n] for k in ("open", "high", "low", "close", "volume")}], "adjclose": [{"adjclose": [float(close[i]) for i in n]}]}}
        return json.dumps({"chart": {"result": [r]}}).encode()
    return get, asked


def test_a_missing_file_is_asked_for_only_up_to_the_lock(series, monkeypatch, capsys):
    from src.cme import alpha_lab as lab
    days = pd.bdate_range("2018-12-03", "2019-02-28")
    late = days > DEV_END
    get, asked = _supplier(days, np.where(late, 999.0, 50.0), {"2018-12-12": 3, "2019-02-04": 2})
    monkeypatch.setattr("src.cme.yahoo._get", get)
    lock = int(pd.Timestamp("2019-01-01").timestamp())
    for ticker, name in (("KE=F", "KE_F"), ("^XYZ", "_XYZ"), ("XYZ", "XYZ")):
        asked.clear()
        d = od.daily(ticker)
        text = (series / f"{name}.json").read_text()
        assert d.index[-1] == pd.Timestamp("2018-12-31") and (d["close"] == 50).all() and "999" not in text
        assert asked[0][1:] == (0, lock) and "asked for the days up to 2018-12-31 only" in capsys.readouterr().out
        assert len(asked) == (2 if ticker == "XYZ" else 1)
        assert len(od.daily(ticker)) == len(d) and len(asked) <= 2                              # from now on it is on disk
    # A split after the lock is in the old prices already: what a share really cost needs it.
    assert lab.yahoo("XYZ")["quoted"].loc["2018-12-11"] == 6 and lab.yahoo("XYZ")["quoted"].loc["2018-12-13"] == 2
    # An answer that goes further than the question is cut.
    monkeypatch.setattr("src.cme.yahoo._get", lambda url: get(url.replace(f"period2={lock}", "period2=2000000000")))
    assert od.daily("ZR=F").index[-1] == pd.Timestamp("2018-12-31") and "999" not in (series / "ZR_F.json").read_text()
    # The bitcoin topic has a later lock (2021): a file that ends before it is fetched again, and then serves everybody.
    monkeypatch.setattr("src.cme.yahoo._get", get)
    asked.clear()
    assert od.daily("KE=F", end="2019-01-31").index[-1] == pd.Timestamp("2019-01-31") and asked[0][2] == int(pd.Timestamp("2019-02-01").timestamp())
    assert len(od.daily("KE=F", end="2019-01-31")) == len(od.daily("KE=F")) and len(asked) == 1
    # Once the years are open the short file is asked for again, and only once.
    monkeypatch.setenv("CME_HOLDOUT", "1")
    monkeypatch.setattr("src.cme.yahoo._get", get)
    asked.clear()
    d = od.daily("XYZ")
    assert d.index[-1] == days[-1] and len(od.daily("XYZ")) == len(days) and len(asked) == 1 and lab.yahoo("XYZ")["quoted"].iloc[0] == 6


def test_a_file_that_goes_further_is_never_shortened(series, monkeypatch, capsys):
    """`options fetch` without the switch: the older files with all days stay as they are."""
    days = pd.bdate_range("2018-12-03", "2019-02-28")
    get, asked = _supplier(days, np.full(len(days), 50.0), {})
    monkeypatch.setattr("src.cme.yahoo._get", get)
    f = yahoo_file(series, "SPY", np.full(len(DAYS), 9.0))
    before = f.read_bytes()
    assert (od.daily("SPY", refresh=True)["close"] == 9).all() and f.read_bytes() == before and not asked and "is kept" in capsys.readouterr().out
    od.daily("ZR=F")
    asked.clear()
    od.daily("ZR=F", refresh=True)                                       # this one ends at the lock and may be fetched again
    assert len(asked) == 1


def test_files_that_end_at_the_lock_are_completed_without_showing_anything(series, monkeypatch, capsys):
    days = pd.bdate_range("2018-12-03", "2019-02-28")
    get, asked = _supplier(days, np.where(days > DEV_END, 999.0, 50.0), {})
    monkeypatch.setattr("src.cme.yahoo._get", get)
    od.daily("KE=F"), od.daily("^XYZ")
    yahoo_file(series, "SPY", np.full(len(DAYS), 9.0))
    capsys.readouterr()
    assert sorted(od.complete()) == ["KE=F", "^XYZ"] and od.complete() == [] and "999" not in capsys.readouterr().out
    assert od.daily("KE=F").index[-1] == days[-1] and not list(series.glob("*.new"))
    monkeypatch.setenv("CME_OFFLINE", "1")
    assert len(od.daily("KE=F")) == len(days)
    with pytest.raises(FileNotFoundError, match="during a locked test"):
        od.daily("ZR=F")


def test_a_split_after_the_lock_stops_a_fund_with_options_too(series, tmp_path, monkeypatch):
    """Its strikes are those of the time; prices and dividends would be those after the split."""
    (tmp_path / "chains" / "spy").mkdir(parents=True)
    monkeypatch.setenv("CME_OPTIONS_DIR", str(tmp_path / "chains"))
    monkeypatch.setattr(od.pd, "read_parquet", lambda *a, **k: pd.DataFrame({"date": DAYS, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0}))
    for t in od.INDEXES.values():
        yahoo_file(series, t, np.full(len(DAYS), 12.0))
    f = yahoo_file(series, "SPY", np.full(len(DAYS), 100.0), splits={"2019-06-03": (2, 1)})
    assert len(od.day_table("SPY", DEV_END)) == len(DAYS)
    a = json.loads(f.read_text())
    a["chart"]["locked_after"] = DEV_END
    f.write_text(json.dumps(a))
    with pytest.raises(ValueError, match="split"):
        od.day_table("SPY", DEV_END)
