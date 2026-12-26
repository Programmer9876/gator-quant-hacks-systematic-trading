"""
test_cme_yahoo.py -- the bridge from contract-level prices to the most recent closes (src/cme/yahoo.py).

Made-up contracts with a known price gap show that the bridge gains what a holder of the contracts gains. Last trading days
are written down by hand, and so are the download answers: nothing goes online. One test uses the real files and is skipped
where they are missing.
Run:  python -m pytest tests/test_cme_yahoo.py -q
"""
import io
import json
import urllib.error
import urllib.request

import numpy as np
import pandas as pd
import pytest

from src.cme import yahoo
from src.cme.data import DEV_END, FIELDS, load_panel, pst_dir, save_panel

BD = yahoo.business_days()
ZN_ENDS = ["2014-03-20", "2014-06-19", "2014-09-19", "2014-12-19"]
ZC_ENDS = ["2014-03-14", "2014-05-14", "2014-07-14", "2014-09-12", "2014-12-12"]


@pytest.fixture(autouse=True)
def closes(tmp_path, monkeypatch):
    """An empty folder for the closes, and a locked holdout whatever the machine's settings are."""
    monkeypatch.setenv("CME_YAHOO_DIR", str(tmp_path / "yahoo"))
    monkeypatch.delenv("CME_HOLDOUT", raising=False)
    return tmp_path / "yahoo"


def days(first: str, last: str) -> pd.DatetimeIndex:
    return BD[(BD >= first) & (BD <= last)]


def walk(d: pd.DatetimeIndex, start: float, seed: int, vol: float = 0.01) -> pd.Series:
    return pd.Series(start * np.exp(np.random.default_rng(seed).normal(0, vol, len(d)).cumsum()), d)


def write(folder, name: str, y: pd.Series, columns=("date", "close")) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    y.rename_axis(columns[0]).rename(columns[1]).to_csv(folder / f"{name}.csv", date_format="%Y-%m-%d")


def after(d: pd.DatetimeIndex, ends: list[str]) -> np.ndarray:
    """Number of contracts that ended before each day."""
    return pd.DatetimeIndex(ends).searchsorted(d, side="left")


# ---------------------------------------------------------------------------------------------- which contract, until when
@pytest.mark.parametrize("sym, ends", [
    ("ES", ["2008-03-20", "2018-12-21", "2026-06-18"]),         # third Friday; Good Friday and Juneteenth: the day before
    ("ZF", ["2018-03-29", "2018-12-31"]),                       # Good Friday was the last weekday of March 2018
    ("ZN", ZN_ENDS + ["2018-12-19"]), ("ZB", ZN_ENDS),
    ("CL", ["2014-01-21", "2014-02-20", "2018-12-19", "2020-04-21"]),
    ("NG", ["2014-11-25", "2018-12-27"]), ("HG", ["2018-12-27"]), ("SI", ["2018-02-26"]),
    ("ZC", ZC_ENDS + ["2018-12-14"]), ("ZS", ["2014-08-14", "2014-11-14"]),
    ("GC", ["2024-05-31", "2024-07-31", "2024-11-29", "2025-01-31"]),
])
def test_known_last_days(sym, ends):
    ends = pd.DatetimeIndex(ends)
    assert ends.isin(yahoo.last_days(sym, 2008, 2026)).all()
    for y in range(2008, 2027):                                 # one per contract, on a business day, in order
        e = yahoo.last_days(sym, y, y)
        assert len(e) == len(yahoo.LAST_SHOWN[sym][0]) and e.is_monotonic_increasing and e.isin(BD).all()


@pytest.mark.parametrize("sym, ends, gap", [("ZN", ZN_ENDS, -0.75), ("ZC", ZC_ENDS, 12.0)])
def test_price_gap_between_contracts_is_not_profit(closes, sym, ends, gap):
    d = days("2013-12-31", "2014-12-31")
    held = walk(d, 100, 1)                                      # every contract moves like this, each one `gap` higher
    front = held + gap * after(d, ends)
    write(closes, sym, front)
    b = yahoo.bridge(sym, d[0], None, np.nan)
    true, last = held.diff().iloc[1:], d.isin(pd.DatetimeIndex(ends))
    new = last[:-1]                                             # rows of b that are the first day of a new contract
    np.testing.assert_allclose(b["chg"][~new], true[~new], atol=1e-9)
    assert (b["chg"][new] == 0).all() and new.sum() == len(ends)
    assert list(b.index[b["roll"] == 1]) == list(d[last])       # paid at the last close of the old contract
    assert (front.diff().sum() - true.sum()) == pytest.approx(gap * len(ends))      # what the raw closes would add


def test_known_yield_corrects_stock_indices_and_metals(closes):
    """Futures that cost 5% a year more the later they end. A holder loses that premium; Yahoo's closes do not show it."""
    d, r = days("2009-12-31", "2014-12-31"), 0.05
    spot = walk(d, 1000, 2)
    end = yahoo.last_days("ES", 2010, 2015)
    end = end[after(d, end)]                                    # of the contract that is shown on each day
    front = spot * np.exp(r * (end - d).days / 365)
    old = spot.shift(1) * np.exp(r * (end - d[[0, *range(len(d) - 1)]]).days / 365)     # same contract, day before
    write(closes, "ES", front)
    write(closes, "GC", spot)                                   # metals: the front month costs what the metal costs
    true = (front - old).iloc[1:]
    for sym, y, want in (("ES", front, true.sum()), ("GC", spot, (spot.diff() - r / 252 * spot.shift(1)).sum())):
        b, raw = yahoo.bridge(sym, d[0], None, -r), y.diff().sum()
        assert abs(b["chg"].sum() - want) < 0.01 * abs(raw - want), sym
        assert raw - want > 0.2 * spot.mean(), sym              # about five years at 5%
    es = yahoo.bridge("ES", d[0], None, -r)
    np.testing.assert_allclose(es["chg"], true, atol=1)         # also day by day (the gaps are 8 to 14 points)
    lost = yahoo.bridge("ES", d[0], None, np.nan)["chg"]        # no yield known: those days are dropped as in other markets
    assert (lost[es["roll"].shift(1) == 1] == 0).all()


def test_roll_yield():
    price, carry = np.full(100, 200.0), np.full(100, -4.0)
    carry[:40], carry[70], carry[80:] = 99.0, 500.0, np.nan     # too old, one bad quote, not quoted lately
    assert yahoo.roll_yield(carry, price) == pytest.approx(-0.02)
    assert np.isnan(yahoo.roll_yield(np.full(5, np.nan), price[:5]))


# ---------------------------------------------------------------------------------------------- the panel
SYMS = ["ES", "YM", "SI", "ZC", "CL"]                           # YM has no closes; SI ends before the panel does
ALONE = {"ES": "2014-09-03", "CL": "2014-10-08"}                # days on which only this market has a close


@pytest.fixture
def panel(closes) -> dict:
    d = days("2013-01-02", "2014-06-30")
    price = np.column_stack([walk(d, 100 * (j + 1), j) for j in range(5)])
    p = {"dates": d, "sym": list(SYMS), "cls": ["EQUITY", "EQUITY", "METALS", "GRAINS", "ENERGY"], "price": price,
         "chg": np.diff(price, axis=0, prepend=price[:1]), "carry": -0.03 * price, "ok": np.ones_like(price),
         "roll": np.zeros_like(price)} | {k: np.ones(5) for k in ("mult", "tick", "fee", "hs")}
    end = d.get_loc("2014-03-28")
    p["price"][end:, 2], p["chg"][end + 1:, 2], p["ok"][end + 1:, 2], p["carry"][end + 1:, 2] = price[end, 2], 0, 0, np.nan
    for j, s in enumerate(SYMS):
        y = walk(days("2013-06-03", "2019-01-31"), 100 * (j + 1), 10 + j)
        y = y.drop(pd.DatetimeIndex([v for k, v in ALONE.items() if k != s] + ["2014-09-04"] * (s == "ES")))
        if s != "YM":
            write(closes, s, y)
    return p


def test_extend(closes, panel):
    before = {k: panel[k].copy() for k in FIELDS}
    x, T0 = yahoo.extend(panel, "2014-12-31"), len(panel["dates"])
    assert x["dates"][:T0].equals(panel["dates"]) and x["dates"][-1] == pd.Timestamp("2014-12-31")
    assert all(x[k].shape == (len(x["dates"]), 5) for k in FIELDS)
    row = x["dates"].get_loc

    # what was known stays as it was, but the change to the front month is paid at the last contract-level close
    seam = {"ES": T0 - 1, "SI": row("2014-03-28"), "ZC": T0 - 1, "CL": T0 - 1}
    for k in FIELDS:
        np.testing.assert_array_equal(panel[k], before[k])
        for j, s in enumerate(SYMS):
            n = seam.get(s, T0 - 1)
            np.testing.assert_array_equal(x[k][:n, j], before[k][:n, j])
            assert x[k][n, j] == (1 if k == "roll" and s in seam else before[k][n, j])

    # a market without closes has no quotes any more, silver starts again where its own data ended, carry is unknown
    assert not x["ok"][T0:, 1].any() and not x["chg"][T0:, 1].any() and (x["price"][T0:, 1] == panel["price"][-1, 1]).all()
    assert x["ok"][seam["SI"] + 1:, 2].all() and np.isnan(x["carry"][T0:]).all()

    # one market of four has a close: the date is dropped and the move belongs to the next one, with or without a quote there
    assert not x["dates"].isin(pd.DatetimeIndex(ALONE.values())).any()
    es, cl, i, k = yahoo.load("ES"), yahoo.load("CL"), row("2014-09-04"), row("2014-10-09")
    assert x["ok"][i, 0] == 0 and x["price"][i, 0] == es["2014-09-03"] and x["price"][k, 4] == cl["2014-10-09"]
    assert x["chg"][i, 0] == pytest.approx(es["2014-09-03"] - es["2014-09-02"])
    assert x["chg"][i + 1, 0] == pytest.approx(es["2014-09-05"] - es["2014-09-03"])
    assert x["chg"][k, 4] == pytest.approx(cl["2014-10-09"] - cl["2014-10-07"])

    # nothing is lost or counted twice. Silver: all moves since its seam minus the 3% a year known there
    y = yahoo.load("SI")["2014-03-28":"2014-12-31"]
    assert x["chg"][seam["SI"] + 1:, 2].sum() == pytest.approx(y.iloc[-1] - y.iloc[0] - 0.03 / 252 * y.iloc[:-1].sum())
    # corn: all moves except those of the first days of new contracts
    y = yahoo.load("ZC")["2014-06-30":"2014-12-31"]
    first_days = ["2014-07-15", "2014-09-15", "2014-12-15"]
    assert x["chg"][T0:, 3].sum() == pytest.approx(y.iloc[-1] - y.iloc[0] - y.diff()[first_days].sum())
    np.testing.assert_allclose(x["price"][T0:, 3], y.reindex(x["dates"][T0:]))
    assert [str(t.date()) for t in x["dates"][T0:][x["roll"][T0:, 3] == 1]] == ["2014-07-14", "2014-09-12", "2014-12-12"]


def test_extend_does_not_look_ahead(closes, panel):
    long = yahoo.extend(panel, "2014-12-31")
    for f in closes.glob("*.csv"):
        d = pd.read_csv(f)
        d[d["date"] <= "2014-09-12"].to_csv(f, index=False)     # ends on the last day of the September corn contract
    short = yahoo.extend(panel)
    n = len(short["dates"])
    assert short["dates"][-1] == pd.Timestamp("2014-09-12")
    for k in FIELDS:
        np.testing.assert_array_equal(short[k], long[k][:n])


def test_holdout_stays_locked(panel, tmp_path):
    for call in (lambda: yahoo.extend(panel), lambda: yahoo.extend(panel, "2019-01-02"),
                 lambda: yahoo.compare("ES", "2024-04-01", "2025-09-23")):
        with pytest.raises(PermissionError, match="holdout is locked"):
            call()
    save_panel(panel, tmp_path / "old")
    with pytest.raises(PermissionError):
        yahoo.main(["extend", str(tmp_path / "old"), str(tmp_path / "new")])
    assert not (tmp_path / "new.bin").exists()


def test_extend_from_the_command_line(panel, tmp_path, capsys):
    save_panel(panel, tmp_path / "old")
    assert yahoo.main(["extend", str(tmp_path / "old"), str(tmp_path / "new"), "2018-12-31"]) == 0
    x, new = yahoo.extend(panel, "2018-12-31"), load_panel(tmp_path / "new")
    assert new["dates"].equals(x["dates"]) and "2018-12-31" in capsys.readouterr().out
    for k in FIELDS:
        np.testing.assert_array_equal(new[k], x[k])


def test_a_market_that_was_asked_for_and_has_no_file_is_named(panel, closes):
    """The paper account asks for its markets by name: one without a file would stand still for ever, and nobody would notice."""
    (closes / "CL.csv").unlink()
    with pytest.raises(FileNotFoundError, match="no closes of CL in .*src.cme.yahoo update CL"):
        yahoo.extend(panel, "2014-12-31", ["ES", "CL"])
    assert yahoo.extend(panel, "2014-12-31")["ok"].any()                         # without names: those that have one


def test_no_closes(panel, monkeypatch):
    with pytest.raises(FileNotFoundError, match="src.cme.yahoo update"):
        yahoo.extend(panel, "2014-12-31", ["YM"])
    monkeypatch.setenv("CME_YAHOO_DIR", "nowhere")
    with pytest.raises(FileNotFoundError, match="src.cme.yahoo update"):
        yahoo.main(["check"])


def test_compare_finds_the_gaps(closes, monkeypatch):
    """The held contract and the closes move together, but each new contract starts 2 points higher."""
    d = days("2013-01-02", "2014-12-31")
    held = walk(d, 100, 3)
    write(closes, "ZN", held + 2.0 * after(d, ["2013-03-20", "2013-06-19", "2013-09-19", "2013-12-19"] + ZN_ENDS))
    table = pd.DataFrame({"price": held, "chg": held.diff().fillna(0), "carry": 0.0})
    monkeypatch.setattr(yahoo, "clean_market", lambda c, end: table[:end])
    r = yahoo.compare("ZN", "2013-12-31", "2014-12-31")
    assert r["rolls"] == 4 and r["rawdrift"] > 0.3 > 0.15 > abs(r["drift"])
    assert r["corr"] > 0.98 > r["rawcorr"]


# ---------------------------------------------------------------------------------------------- files
def test_load_drops_what_is_no_settlement(closes):
    closes.mkdir()
    (closes / "CL.csv").write_text("date,close\n2014-07-07,103.5\n2014-07-02,104.5\n2014-07-03,104.1\n2014-07-03,104.0\n"
                                   "2014-07-04,103.9\n2014-07-05,103.8\n2014-07-08,-37.63\n2014-07-09,0\n2014-07-10,\n"
                                   "2014-07-11,100.8\n")
    y = yahoo.load("CL")                                        # holiday, Saturday, negative, zero and empty rows are gone
    assert {str(t.date()): v for t, v in y.items()} == {"2014-07-02": 104.5, "2014-07-03": 104.0, "2014-07-07": 103.5,
                                                        "2014-07-11": 100.8}
    with pytest.raises(FileNotFoundError, match="update ES"):
        yahoo.load("ES")


def test_import_caches(closes, tmp_path, capsys):
    y = walk(days("2014-01-02", "2014-03-31"), 1800, 4).round(2)
    a, b = y[:40].copy(), y.copy()
    a.iloc[20] += 5.0                                           # differs from the other file, which reaches further
    a.iloc[-1] += 9.0                                           # unfinished last day
    write(tmp_path / "a", "yf_ES_F", a, ("Date", "ES=F"))
    write(tmp_path / "b", "cache_ES_F", b)
    write(tmp_path / "b", "cache_XX_F", b)                      # no market of ours
    for order in (("a", "b"), ("b", "a")):
        assert yahoo.main(["import", *(str(tmp_path / k) for k in order)]) == 0
        pd.testing.assert_series_equal(yahoo.load("ES"), y.iloc[:-1], check_names=False, check_freq=False)
    assert "ES: 60 new days" in capsys.readouterr().out and [f.name for f in closes.iterdir()] == ["ES.csv"]
    write(tmp_path / "c", "cache_ES_F", y.shift(1).dropna())    # every close one day late
    with pytest.raises(ValueError, match="do not match"):
        yahoo.import_caches(tmp_path / "c")
    pd.testing.assert_series_equal(yahoo.load("ES"), y.iloc[:-1], check_names=False, check_freq=False)
    with pytest.raises(FileNotFoundError):
        yahoo.import_caches(tmp_path / "nothing")


# ---------------------------------------------------------------------------------------------- download
def answer(bars: list[tuple[str, float | None]], zone: str = "America/New_York") -> bytes:
    """What the chart endpoint sends, reduced to the parts that matter plus a few that must not disturb."""
    t = [int(pd.Timestamp(day, tz=zone).timestamp()) for day, _ in bars]
    c = [v for _, v in bars]
    r = {"meta": {"currency": "USD", "symbol": "ES=F", "exchangeTimezoneName": zone, "regularMarketPrice": 1.0},
         "indicators": {"quote": [{"open": c, "close": c, "volume": [None] * len(c)} if c else {}],
                        "adjclose": [{"adjclose": c}]}}
    return json.dumps({"chart": {"result": [r | ({"timestamp": t} if t else {})], "error": None}}).encode()


def test_parse_chart():
    bars = [("2024-03-07", 5164.5), ("2024-03-08", 5130.25), ("2024-03-11", None), ("2024-03-12", 5180.0)]
    running = bars + [("2024-03-13 10:31:07", 5171.75)]
    want = ["2024-03-07", "2024-03-08", "2024-03-12"]           # clocks changed on 03-10, no close on 03-11

    def dates(b, now):
        return [str(t.date()) for t in yahoo.parse_chart(answer(b), pd.Timestamp(now, tz="America/New_York")).index]

    assert dates(running, "2024-03-13 10:31:10") == want
    assert dates(bars, "2024-03-13 00:05") == want
    assert dates(bars, "2024-03-12 21:00") == want[:2]          # 03-13 in London, but the day is not over in New York
    assert dates(running, "2024-03-14 09:00") == want           # still the last trade, not the settlement
    assert dates([], "2024-03-13 10:31") == []
    y = yahoo.parse_chart(answer(running), pd.Timestamp("2024-03-13 15:00", tz="UTC"))
    assert y.tolist() == [5164.5, 5130.25, 5180.0]
    with pytest.raises(ValueError, match="delisted"):
        yahoo.parse_chart('{"chart": {"result": null, "error": {"code": "Not Found", "description": "may be delisted"}}}')


def test_update(closes, monkeypatch):
    y = walk(days("2014-01-02", "2014-02-28"), 1800, 5).round(2)
    write(closes, "ES", y)
    more = walk(days("2014-02-18", "2014-03-14"), 1800, 6).round(2)
    more[y.index.intersection(more.index)] = y[y.index.intersection(more.index)]
    more["2014-02-28"] += 1.0                                   # corrected since the last download
    asked, slept = [], []

    def urlopen(request, timeout):
        asked.append(request)
        if "XX" in request.full_url or "NQ" in request.full_url:
            text = b'{"chart": {"result": null, "error": {"description": "No data found"}}}'
            raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, io.BytesIO(text))
        return io.BytesIO(answer([(str(t.date()), v) for t, v in more.items()]))

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(yahoo.time, "sleep", slept.append)
    assert yahoo.update(["ES", "NQ", "ZN"]) == {"ES": 10, "NQ": "skipped: No data found", "ZN": len(more)}
    assert yahoo.load("ES")["2014-02-28"] == more["2014-02-28"] and yahoo.load("ES")["2014-01-02"] == y.iloc[0]
    assert f"period1={int(pd.Timestamp('2014-02-18').timestamp())}&" in asked[0].full_url and "/ES%3DF?" in asked[0].full_url
    assert "period1=0&" in asked[2].full_url and slept[1:] == [1.5, 1.5]


@pytest.mark.parametrize("error, hint", [
    (urllib.error.URLError(OSError("Tunnel connection failed: 403 Forbidden")), "403 Forbidden.*src.cme.yahoo import"),
    (urllib.error.HTTPError("u", 429, "Too Many Requests", {}, None), "429"), (TimeoutError("timed out"), "timed out")])
def test_blocked_host_is_named_and_nothing_is_stored(closes, monkeypatch, error, hint):
    def urlopen(request, timeout):
        if "ES" in request.full_url:
            return io.BytesIO(answer([("2014-01-02", 1800.0), ("2014-01-03", 1801.0)]))
        raise error
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    with pytest.raises(ConnectionError, match=f"{yahoo.HOST}.*{hint}"):
        yahoo.update(["ES", "ZN"], pause=0)
    assert not closes.exists()                                  # ES must not be ahead of the others
    assert yahoo.update(["ES"]) == {"ES": 2}


def test_a_full_disk_or_a_power_cut_leaves_the_stored_closes_as_they_are(closes, monkeypatch):
    y = walk(days("2014-01-02", "2014-03-31"), 1800, 5)
    write(closes, "ES", y[:"2014-03-14"])
    before, real, order = (closes / "ES.csv").read_bytes(), pd.Series.to_csv, []

    def full(self, out, **k):
        text = real(self, None, **k)[:700]                      # cut in the middle of a number
        out.write(text) if hasattr(out, "write") else out.write_text(text)
        raise OSError(28, "No space left on device")
    with monkeypatch.context() as m, pytest.raises(OSError):
        m.setattr(pd.Series, "to_csv", full)
        yahoo.store("ES", y["2014-03-03":])
    assert (closes / "ES.csv").read_bytes() == before
    with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
        m.setattr(yahoo.os, "fsync", lambda n: order.append("on the disk"))
        m.setattr(yahoo.os, "replace", lambda *x: (_ for _ in ()).throw(KeyboardInterrupt("power cut")))
        yahoo.store("ES", y["2014-03-03":])
    assert (closes / "ES.csv").read_bytes() == before and order == ["on the disk"]
    assert yahoo.store("ES", y["2014-03-03":]) == len(y[:"2014-03-31"]) - len(y[:"2014-03-14"]) and [f.name for f in closes.iterdir()] == ["ES.csv"]
    pd.testing.assert_series_equal(yahoo.load("ES"), y, check_names=False, check_freq=False)


# ---------------------------------------------------------------------------------------------- real files, up to 2018
@pytest.mark.parametrize("sym, week, raw_drift", [("ES", 0.99, None), ("ZN", 0.97, -0.45), ("ZW", 0.94, 0.43)])
def test_real_bridge(monkeypatch, sym, week, raw_drift):
    monkeypatch.undo()                                          # back to the machine's own folder
    monkeypatch.delenv("CME_HOLDOUT", raising=False)
    try:
        pst_dir()
        yahoo.load(sym)
    except FileNotFoundError as e:
        pytest.skip(str(e))
    r = yahoo.compare(sym, "2012-01-01", DEV_END)
    assert r["week"] > week and abs(r["drift"]) < 0.2
    assert raw_drift is None or abs(r["rawdrift"] - raw_drift) < 0.05
