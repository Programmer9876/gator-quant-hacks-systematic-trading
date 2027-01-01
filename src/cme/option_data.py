"""
option_data.py -- real option prices for the engine: end-of-day chains of SPY, QQQ and IWM with bid and ask, 2008 to 2025.

    python -m src.cme options fetch              # public chains (1.4 GB) and the daily series -> data/cme/
    python -m src.cme options build [SPY ...]    # -> data/cme/options/SPY_dev.{txt,bin}, up to DEV_END (needs pyarrow)
    python -m src.cme options audit              # is the data any good? does the simulation match real products? (option_check.py)
    python -m src.cme options zoo [SPY ...]      # all strategies of option_zoo.txt on the development years

SOURCES
* Chains: github.com/anahatsingh-ui/options-dataset-hist (MIT licence), a mirror of the set published by Philipp Dubach. One row
  per contract and day, quotes from about 16:15 New York, when these options stop trading, while the fund's close is from 16:00: call
  minus put already knows news of that quarter of an hour (1 to 2% on evenings with large reports such as QQQ on 25 October 2018, 0.1% on a usual day), and the next
  opening confirms it. A delta hedge traded at the fund's close gains about 0.1% to 0.3% a year by it that nobody can earn (at most 1.0%, weekly straddles
  on IWM). Options on these three funds are the most traded ones in the world and move
  like the options on the E-mini S&P 500, Nasdaq-100 and Russell 2000 futures at CME.
* Dividends, the 13-week Treasury bill and the volatility indexes: Yahoo's chart data (the same host as yahoo.py).

WHAT WE DO WITH THEM
1. Rows without an ask, with bid > ask, more than 400 days to expiry or a strike further than 50% from the price are left out. A contract that was
   within the 50% on an earlier day stays to its end: somebody may hold it, and after a crash he must be able to close it.
   A bid of zero stays: nobody buys that option, but it can still be bought.
2. The fund's dividends come from Yahoo, because the chains' own price file has none for IWM.
3. Expiries before February 2015 are dated on a Saturday; the last trading day is the Friday before it. The engine settles every
   contract at the close of the last trading day that is not after the expiry date.
4. A day without a chain (1 to 9 per fund in 17 years) stays in the file without quotes: positions are then valued with a model.
5. Quotes at half the true price are left out: the publisher himself found no price for them (see _unpriced). Very wide quotes stay.
   So are those that ask less than two thirds of what the option is worth when exercised.
6. After the special dividend of QQQ on 2014-02-27 all its strikes were lowered by 0.37. The column strike_cut tells the engine, which then
   lowers the strikes of the options it holds.

LOCK. Files that reach beyond DEV_END need CME_HOLDOUT=1, like the futures panel (see data.py), and the open window of the new strategies (holdout.new_until). Without it Yahoo is not even asked for later days.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd

from src.cme.data import CME_DATA, DEV_END, _guard

SYMS = ("SPY", "QQQ", "IWM")
CHAINS = "https://github.com/anahatsingh-ui/options-dataset-hist"
INDEXES = {"rate": "^IRX", "vix": "^VIX", "vix9d": "^VIX9D", "vix3m": "^VIX3M", "vix6m": "^VIX6M", "skew": "^SKEW", "vvix": "^VVIX", "vxn": "^VXN"}
DAY_COLUMNS = ["open", "high", "low", "close", "dividend", *INDEXES]
MAX_DAYS, MAX_AWAY = 400, 0.5


# ------------------------------------------------------------------------------------------------------ daily series
def raw_folder() -> Path:
    return Path(os.environ.get("CME_YAHOO_RAW") or CME_DATA / "yahoo_raw")


# Closes that cannot be true: they jump away from everything related and come back the next day. The index of sold puts "gains" 4.1% on 2015-08-21, when stocks
# lose 3.2%, and loses 8.9% the day after (stocks 3.9%); on 2020-03-13 it gains 35% and loses 28% on the next day. The others are single stray trades.
# The day is left out, so the move of two days is booked on the next one.
FALSE_CLOSES = {"^PUT": ["2015-08-21", "2020-03-13"], "BTAL": ["2015-04-29"], "UUP": ["2007-06-20"], "PBP": ["2008-04-30"]}


def _locked(end: str) -> None:
    """The option years after DEV_END: no test has opened them yet, those of the first contest had no options."""
    _guard(end)
    if pd.Timestamp(end) > pd.Timestamp(DEV_END):
        from src.cme.holdout import new_guard
        new_guard(end)


def _open() -> bool:
    return os.environ.get("CME_HOLDOUT") == "1"


def _download(ticker: str, end: str, everything: bool = False) -> dict:
    """Yahoo's answer: all days, or while the later years are locked the days up to `end` and no other. Such an answer is marked, so that it is asked for
    again once more is allowed (everything=True: all days in any case, for complete()). The splits after `end` come along all the same, without prices: Yahoo has put them into the old prices."""
    from src.cme.yahoo import CHART, _get

    def ask(first: int, stop: int) -> dict:
        text = _get(CHART.format(quote(ticker), first, stop).replace("events=history", "events=div%2Csplit"))
        return json.loads(text) if b'"timestamp"' in text else {}
    if os.environ.get("CME_OFFLINE") == "1":
        raise FileNotFoundError(f"the file of {ticker} is missing or ends at the lock, and nothing may be downloaded during a locked test")
    everything = everything or _open()
    now, stop = int(time.time()), int(pd.Timestamp(end).timestamp()) + 86400
    a = ask(0, now if everything else stop)
    if not a:
        raise ValueError(f"no data for {ticker}")
    if not everything:
        r = a["chart"]["result"][0]
        n = int((np.array(r["timestamp"]) < stop).sum())                                    # more than was asked for is not kept
        r["timestamp"], r["indicators"] = r["timestamp"][:n], {"quote": [{k: v[:n] for k, v in r["indicators"]["quote"][0].items()}]}
        if not ticker.startswith("^") and "=" not in ticker:                                # an index or a future is never split
            for x in (ask(stop, now).get("chart", {}).get("result") or [])[:1]:
                if later := x.get("events", {}).get("splits"):
                    r.setdefault("events", {}).setdefault("splits", {}).update(later)
        a["chart"] |= {"locked_after": end, "ticker": ticker}
        print(f"{ticker}: Yahoo was asked for the days up to {end} only, the later ones are locked")
    return a


def _keep(f: Path, a: dict) -> None:
    """Another program may be reading or fetching the same file: it sees the old one or the new one, never half of one."""
    f.parent.mkdir(parents=True, exist_ok=True)
    part = f.with_name(f"{f.name}.{os.getpid()}.new")
    part.write_text(json.dumps(a))
    os.replace(part, f)


def complete() -> list[str]:
    """Replaces every raw file that ends at the lock by one with all days, and returns their tickers. Shows nothing of the later days. For the locked test of
    the book: a download that fails, or old days that come back with other last digits, must happen before the test begins and not in it."""
    done = []
    for f in sorted(raw_folder().glob("*.json")):
        chart = json.loads(f.read_bytes())["chart"]
        if "locked_after" in chart:
            ticker = chart["ticker"]
            _keep(f, _download(ticker, DEV_END, everything=True))
            done.append(ticker)
    return done


def daily(ticker: str, refresh: bool = False, end: str = DEV_END) -> pd.DataFrame:
    """All daily rows Yahoo has for a ticker: open, high, low, close (not adjusted for dividends), dividend, split. The answer is
    kept on disk. A row that is dated today is left out: the day may still be running. So are the FALSE_CLOSES.
    end: where the lock is, for a file that has to be fetched (only the bitcoin topic has a later one); the rows of an older file are not cut here.
    attrs["later_splits"]: product of the splits after the last row, when the file ends at the lock."""
    f = raw_folder() / (ticker.replace("^", "_").replace("=", "_") + ".json")
    chart = json.loads(f.read_bytes())["chart"] if f.is_file() else {}
    if refresh and chart and not _open() and chart.get("locked_after", "9999") > end:
        refresh = False
        print(f"{ticker}: the file goes further than the lock and is kept, not fetched again")
    if refresh or not chart or ("locked_after" in chart and (_open() or chart["locked_after"] < end)):
        a = _download(ticker, end)
        _keep(f, a)
        chart = a["chart"]
    r = chart["result"][0]
    tz, q = r["meta"]["exchangeTimezoneName"], r["indicators"]["quote"][0]
    local = lambda s: pd.to_datetime(s, unit="s", utc=True).tz_convert(tz).tz_localize(None)                                                 # noqa: E731
    day = lambda s: pd.DatetimeIndex(local(s).normalize(), name="date")                                                                      # noqa: E731
    d = pd.DataFrame({k: np.array(q[k], float) for k in ("open", "high", "low", "close")}, index=day(r["timestamp"]))
    # A running day has the time of its last trade, a finished one the hour at which the session began. (The date of the file, below, is lost by a copy.)
    t = local(r["timestamp"][-2:])
    if len(t) == 2 and t[1] - t[1].normalize() != t[0] - t[0].normalize():
        d = d.iloc[:-1]
    d = d.dropna(subset=["close"])
    d = d[~d.index.duplicated(keep="last")]
    ev = r.get("events", {})
    for name, key, value in (("dividend", "dividends", lambda e: e["amount"]), ("split", "splits", lambda e: e["numerator"] / e["denominator"])):
        x = pd.Series({day([e["date"]])[0]: value(e) for e in ev.get(key, {}).values()}, dtype=float)
        d[name] = x.reindex(d.index).fillna(0.0 if name == "dividend" else 1.0)
    d.attrs["later_splits"] = float(x[pd.DatetimeIndex(x.index) > chart["locked_after"]].prod()) if chart.get("locked_after") else 1.0
    made = pd.Timestamp(f.stat().st_mtime, unit="s", tz="UTC").tz_convert(tz).tz_localize(None).normalize()
    return d[(d.index < made) & ~d.index.isin(pd.to_datetime(FALSE_CLOSES.get(ticker, [])))]


# ------------------------------------------------------------------------------------------------------ chains
def chain_folder() -> Path:
    """Where the public chains are: $CME_OPTIONS_DIR, data/cme/options-dataset-hist, or a checkout next to this project."""
    cands = [os.environ.get("CME_OPTIONS_DIR"), CME_DATA / "options-dataset-hist", "/workspace/anahatsingh-ui/options-dataset-hist"]
    for c in cands:
        if c and (Path(c) / "spy").is_dir():
            return Path(c)
    raise FileNotFoundError("the option chains are missing: python -m src.cme options fetch")


def fetch() -> None:
    import subprocess
    try:
        chain_folder()
    except FileNotFoundError:
        subprocess.run(["git", "clone", "--depth", "1", CHAINS, str(CME_DATA / "options-dataset-hist")], check=True)
    for t in (*SYMS, *INDEXES.values()):
        print(f"{t}: {len(daily(t, refresh=True))} days")


def read_year(sym: str, year: int) -> pd.DataFrame:
    """One year of a fund's chain, the columns we need, untouched."""
    cols = ["date", "expiration", "strike", "type", "mark", "bid", "ask", "volume", "open_interest"]
    d = pd.read_parquet(chain_folder() / sym.lower() / f"options_{year}.parquet", columns=cols)
    d["date"], d["expiration"] = pd.to_datetime(d["date"]), pd.to_datetime(d["expiration"])
    return d


def day_table(sym: str, end: str) -> pd.DataFrame:
    """One row per trading day of the fund: prices, dividend on the ex-day, bill rate (0.05 = 5% a year), volatility indexes in
    per cent. An index that has no value on a day keeps its last one; before its first day it is missing."""
    _locked(end)
    u = pd.read_parquet(chain_folder() / sym.lower() / "underlying_prices.parquet", columns=["date", "open", "high", "low", "close"])
    u = u.set_index(pd.DatetimeIndex(pd.to_datetime(u.pop("date")), name="date")).sort_index()
    y = daily(sym)
    if (y["split"] != 1).loc["2008":].any() or y.attrs.get("later_splits", 1.0) != 1:
        raise ValueError(f"{sym}: a split after 2008 is not handled")
    u["dividend"] = y["dividend"].reindex(u.index).fillna(0.0)
    lost = y.index[(y["dividend"] > 0) & (y.index >= u.index[0]) & (y.index <= u.index[-1])].difference(u.index)
    if len(lost):
        raise ValueError(f"{sym}: ex-days without a price: {list(lost)}")
    for name, ticker in INDEXES.items():
        s = daily(ticker)["close"]
        u[name] = s.reindex(u.index.union(s.index)).ffill().reindex(u.index) / (100.0 if name == "rate" else 1.0)
    return u.loc[:end, DAY_COLUMNS]


# On 27 February 2014 the strikes of all QQQ options were lowered by 0.37 dollars. Until 11 March the files also go on with the old strikes, without a trade
# and without a price of the publisher: {fund: (first day, last day, difference in 1/1000 dollar)}. From 28 February on new options with
# whole strikes came beside them, and these are real: they have such a price also on a day on which nobody trades them.
TWICE = {"QQQ": ("2014-02-27", "2014-03-11", 370)}


def _agree(strike: np.ndarray, put: np.ndarray, middle: np.ndarray, close: float) -> bool:
    """Do the quotes of one expiry fit together? Every strike with a call and a put says what the fund will cost (strike + call - put). At least five strikes
    within 10% of the close must say the same to 2% of the close. (Good days: up to 1.1% apart; IWM, September 2011, seen in March: 4.6% and more.)"""
    c, p = (pd.Series(middle[put == s], index=strike[put == s]) for s in (False, True))
    f = (c - p).dropna()
    f = (f + f.index)[np.abs(f.index / close - 1) <= 0.1]
    return len(f) >= 5 and f.max() - f.min() < 0.02 * close


def _ghosts(sym: str, d: pd.DataFrame) -> np.ndarray:
    """True for quotes of old strikes: no trade and no price of the publisher ("mark", see _unpriced) that day, and the same option with the lower strike is there too."""
    if sym not in TWICE:
        return np.zeros(len(d), bool)
    first, last, gap = TWICE[sym]
    x = pd.DataFrame({"date": d["date"].to_numpy(), "e": d["expiration"].to_numpy(), "type": d["type"].to_numpy(), "k": np.rint(d["strike"].to_numpy(float) * 1000).astype(int)})
    twin = pd.MultiIndex.from_frame(x.assign(k=x["k"] - gap)).isin(pd.MultiIndex.from_frame(x))
    return twin & d["date"].between(first, last).to_numpy() & (d["volume"].fillna(0).to_numpy() == 0) & (d["mark"].to_numpy() < 0.0101)


def _moved_interest(sym: str, d: pd.DataFrame, old: np.ndarray) -> pd.DataFrame:
    """Open interest around the day on which the strikes were lowered. On the first day all of it (4.2 million) still stands at the old strikes and none at the
    lowered ones, where it is a day later: the same options, so they get it on the first day too. For two more days a new option with a whole strike shows
    exactly half of what the old one of that strike had (1.3 million on 2014-03-03): nobody holds it yet. old: what _ghosts says."""
    if not old.any():
        return d
    (first, last, gap), day = TWICE[sym], d["date"]
    name = lambda x: pd.MultiIndex.from_arrays([x["expiration"], x["type"], np.rint(x["strike"].to_numpy(float) * 1000).astype(int)])                      # noqa: E731
    was = d[old & (day == first).to_numpy()]
    had, names, oi = pd.Series(was["open_interest"].to_numpy(float), name(was)), name(d), d["open_interest"].to_numpy(float)
    moved = had.reindex(names.set_levels(names.levels[2] + gap, level=2)).to_numpy()
    rest = had.reindex(names).to_numpy()
    oi = np.where((day == first).to_numpy() & ~old & np.isfinite(moved), moved, oi)
    return d.assign(open_interest=np.where(day.between(first, last).to_numpy() & ~old & (rest > 0) & (np.abs(2 * oi - rest) <= 1), 0.0, oi))


def _unpriced(d: pd.DataFrame) -> np.ndarray:
    """True for half prices: a quote of five cents or more beside which the publisher's own price of the option ("mark", else the middle of the quote) is the
    empty 0.01. The bid, and mostly the ask as well, is then the mean of the true one and of nothing: call 113.5 of QQQ on 2016-08-25 at 2.11 to 2.14 between
    4.48 and 3.69; hundreds of options of all three funds on 2018-03-28. In 2008, 2009 and early 2010 most options have no such price: on a day like that it says nothing.
    But many quotes without that price are true, only very wide, most of them on the worst days (2011-10-04, 2015-08-24, 2018-02-05). So one with an ask above
    2.3 times the bid goes only if its middle is a fifth below the line between the nearest strikes that have his price. And whole expiries stay in which call minus put falls by a dollar per dollar of strike, not by half a dollar (SPY on 2012-04-30, 740 quotes)."""
    middle, empty = (d["bid"] + d["ask"]) / 2, d["mark"] < 0.0101
    share = empty.where(middle > 0.05).groupby(d["date"]).transform("mean")
    bad = empty & (d["bid"] >= 0.05) & (share < 0.5)
    sure = ~empty & (d["bid"] > 0)
    x = d[["date", "expiration", "type", "strike"]].assign(k=d["strike"].where(sure), v=np.log(middle.where(sure))).sort_values(["date", "expiration", "type", "strike"])
    g = x.groupby(["date", "expiration", "type"])[["k", "v"]]
    a, b = g.ffill(), g.bfill()
    line = (a["v"] + (b["v"] - a["v"]) * (x["strike"] - a["k"]) / (b["k"] - a["k"])).reindex(d.index)
    bad &= (d["ask"] <= 2.3 * d["bid"]) | (middle < 0.8 * np.exp(line))
    x = d.loc[bad, ["date", "expiration", "strike"]].assign(call=middle.where(d["type"] == "call"), put=middle.where(d["type"] == "put"))
    x = x.groupby(["date", "expiration", "strike"])[["call", "put"]].mean().dropna()
    x = (x["call"] - x["put"]).reset_index(name="gap").groupby(["date", "expiration"])
    fall = ((x["gap"].first() - x["gap"].last()) / (x["strike"].last() - x["strike"].first()))[x.size() >= 10]
    true = fall.index[fall.between(0.9, 1.1)]
    return (bad & ~pd.MultiIndex.from_frame(d[["date", "expiration"]]).isin(true)).to_numpy()


def _out_of_line(p: pd.DataFrame, days: pd.DataFrame) -> np.ndarray:
    """True for the quotes that cannot stand beside the others of their expiry on that day. A call (put) further out of the money is never worth more, so its bid
    does not lie above the ask of a nearer one; where it does (by more than 5 cents and a tenth), the largest set of options without such a contradiction
    stays. An option that agrees with the other one of its strike about the price of the fund counts double.
    p: sorted by row, expiry, put, strike; prices in 1/10,000 dollar. This finds the half prices of 2008 and 2009, when the publisher gave no price of his own."""
    put = p["put"].to_numpy()
    bid, ask = p["bid"].to_numpy(float), p["ask"].to_numpy(float)
    group = p.groupby(["row", "expiry", "put"]).ngroup().to_numpy()
    rest = np.maximum(500, 0.1 * ask)
    best = lambda b: b.groupby(group[b.index]).cummax().groupby(group[b.index]).shift().reindex(range(len(p))).to_numpy()                    # noqa: E731
    farther = np.where(put == 1, best(pd.Series(bid)), best(pd.Series(bid)[::-1]))
    drop = np.zeros(len(p), bool)
    odd = np.unique(group[np.nan_to_num(farther) - ask > rest])
    if not len(odd):
        return drop
    # The fund's price by call and put of a strike, against the middle one of the expiry.
    q = p.assign(i=np.arange(len(p)), mid=(bid + ask) / 2)[p.set_index(["row", "expiry"]).index.isin(p.iloc[np.searchsorted(group, odd)].set_index(["row", "expiry"]).index)]
    q = q[q["put"] == 0].merge(q[q["put"] == 1], on=["row", "expiry", "strike"], suffixes=("", "_put"))
    day = np.array([pd.Timestamp(str(e)) for e in q["expiry"]], "datetime64[D]") - days.index[q["row"]].to_numpy().astype("datetime64[D]")
    fund = (q["mid"] - q["mid_put"]) / 1e4 + q["strike"] / 1e3 * np.exp(-days["rate"].to_numpy()[q["row"]] * day.astype(int) / 365)
    middle = fund.groupby([q["row"], q["expiry"]]).transform("median")
    agrees = (fund - middle).abs().to_numpy() < 0.003 * middle.to_numpy()
    weight = np.ones(len(p))
    weight[np.r_[q["i"][agrees], q["i_put"][agrees]].astype(int)] = 2.0
    for g in odd:
        i = np.arange(*np.searchsorted(group, [g, g + 1]))
        if not put[i[0]]:
            i = i[::-1]                                                                      # from the farthest option to the dearest
        sum_, before = weight[i].copy(), np.full(len(i), -1)
        for j in range(1, len(i)):
            fits = np.where(bid[i[:j]] - ask[i[j]] <= rest[i[j]], sum_[:j], 0.0)
            if fits.max() > 0:
                before[j] = int(np.argmax(fits))
                sum_[j] += fits.max()
        j, stays = int(np.argmax(sum_)), []
        while j >= 0:
            stays.append(j)
            j = before[j]
        drop[np.delete(i, stays)] = True
    return drop


def _whole_interest(q: pd.DataFrame, first: np.ndarray) -> np.ndarray:
    """Open interest without the days on which the file has half of it (2012-07-19, 2014-11-11, six of December 2018, ...). Such a day is known by the last one
    before it: most options have exactly half of what they had. There every number below two thirds of the last one is doubled."""
    key, oi, last = q["strike"].to_numpy(np.int64) << 32 | q["expiry"].to_numpy(np.int64) << 1 | q["put"].to_numpy(np.int64), q["oi"].to_numpy(copy=True), None
    for a, b in zip(first[:-1], first[1:]):
        if a == b:
            continue
        now = pd.Series(oi[a:b], index=key[a:b])
        if last is not None and now.sum() < 0.85 * last.sum():
            old = last.reindex(now.index).to_numpy()
            share = now.to_numpy()[old >= 100] / old[old >= 100]
            if len(share) and (np.abs(share - 0.5) < 0.02).mean() > 0.5:
                now = now.where(~(now.to_numpy() < old * 2 / 3), now * 2)
                oi[a:b] = now.to_numpy()
        last = now
    return oi


def build(sym: str, end: str = DEV_END, start: str = "2008-01-01") -> dict:
    """The arrays of one fund: 'days' (a table with DAY_COLUMNS; for QQQ also strike_cut, dollars by which all strikes were lowered that
    morning), 'first' (index of each day's first quote, one more than days), and for every quote expiry (yyyymmdd), strike (thousandths of a dollar), put (0/1), bid, ask (1/10,000 dollars), oi, volume.
    Quotes of a day are sorted by expiry, calls before puts, strike. On some days of 2008 to 2013 a few expiries carry
    placeholders (bid 0, ask 4999.50). They are left out. Where the other quotes of that expiry contradict each other (_agree) the whole expiry counts as
    not quoted on that day."""
    days = day_table(sym, end).loc[start:]                     # refuses a locked end
    if sym in TWICE:                                        # the engine must lower the strikes of the options it holds
        days["strike_cut"] = np.where(days.index == TWICE[sym][0], TWICE[sym][2] / 1000, 0.0)
    parts, known = [], np.array([], np.int64)                    # known: contracts that were within MAX_AWAY on an earlier day
    for year in range(days.index[0].year, days.index[-1].year + 1):
        if not (chain_folder() / sym.lower() / f"options_{year}.parquet").is_file():
            if parts:                                       # before the first chain there is nothing (QQQ); a hole after it is a download that broke off
                raise ValueError(f"{sym}: the chains of {year} are missing, but there are older ones")
            continue
        d = read_year(sym, year)
        d = d[d["date"] <= pd.Timestamp(end)]
        old = _ghosts(sym, d)
        d = _moved_interest(sym, d, old)[~old]
        d = d[~_unpriced(d)]
        row = days.index.get_indexer(d["date"])
        close = days["close"].to_numpy()[row]
        left = (d["expiration"] - d["date"]).dt.days.to_numpy()
        k, bid, ask = (d[c].to_numpy(float) for c in ("strike", "bid", "ask"))
        near = (row >= 0) & (left >= 0) & (left <= MAX_DAYS) & (np.abs(k / close - 1) <= MAX_AWAY)
        e = d["expiration"].dt
        name = (e.year * 10000 + e.month * 100 + e.day).to_numpy(np.int64) * 10**10 + np.rint(k * 1000).astype(np.int64) * 2 + (d["type"] == "put").to_numpy(np.int64)
        first = pd.Series(np.where(near, row, len(days))).groupby(name).transform("min").to_numpy()
        keep = (row >= 0) & (left >= 0) & (left <= MAX_DAYS) & ((row >= first) | np.isin(name, known)) & (ask > 0) & (bid >= 0) & (bid <= ask)
        known = np.union1d(known, name[near])
        # An American option asked for at less than it is worth at once: half prices again (November 2010, with a mark), and quotes that are months old. By a
        # wide margin only: the quotes are a quarter of an hour younger than the close, and in September 2008 the price moved by 2% in that time.
        worth = np.where(d["type"] == "put", k - close, close - k)
        keep &= ~((ask < worth * 2 / 3) & (worth - ask > 0.015 * close))
        odd = pd.Series(keep & (ask > np.where(d["type"] == "put", k, close)))                   # no option is worth more than its strike or the fund
        odd = odd.to_numpy()
        keep &= ~odd
        for r, x in set(zip(row[odd], d["expiration"].to_numpy()[odd])):
            one = keep & (row == r) & (d["expiration"] == x).to_numpy()
            if not _agree(k[one], (d["type"] == "put").to_numpy()[one], (bid + ask)[one] / 2, days["close"].iloc[r]):
                keep &= ~one
        p = pd.DataFrame({"row": row, "expiry": (e.year * 10000 + e.month * 100 + e.day).to_numpy(), "put": (d["type"] == "put").to_numpy(np.int8),
                          "strike": np.rint(k * 1000), "bid": np.rint(bid * 10000), "ask": np.rint(ask * 10000),
                          "oi": d["open_interest"].fillna(0).to_numpy(), "volume": d["volume"].fillna(0).to_numpy()})[keep]
        p = p.sort_values(["row", "expiry", "put", "strike"], kind="stable", ignore_index=True).astype("int32")
        parts.append(p[~_out_of_line(p, days)])
    q = pd.concat(parts, ignore_index=True)
    if q.duplicated(["row", "expiry", "put", "strike"]).any():
        raise ValueError(f"{sym}: the same contract twice on one day")
    first = np.r_[0, np.cumsum(np.bincount(q["row"], minlength=len(days)))].astype("<i8")
    q["oi"] = _whole_interest(q, first)
    # Days before the first chain (QQQ starts in March 2011) are of no use.
    t0 = int(np.flatnonzero(np.diff(first))[0])
    return {"sym": sym, "days": days.iloc[t0:], "first": first[t0:], **{c: q[c].to_numpy("<i4") for c in ("expiry", "strike", "put", "bid", "ask", "oi", "volume")}}


def save(c: dict, stem: Path) -> None:
    """<stem>.txt: 'CMECHAIN 1', the symbol, 'days quotes columns', the column names, the dates. <stem>.bin: day table (row by row,
    doubles), first (int64), then expiry, strike, put, bid, ask, oi, volume (int32 each). Little-endian."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    T, N = len(c["days"]), len(c["expiry"])
    Path(f"{stem}.txt").write_text(f"CMECHAIN 1\n{c['sym']}\n{T} {N} {len(c['days'].columns)}\n{' '.join(c['days'].columns)}\n" + " ".join(c["days"].index.strftime("%Y%m%d")) + "\n")
    with open(f"{stem}.bin", "wb") as f:
        c["days"].to_numpy("<f8").tofile(f)
        c["first"].astype("<i8").tofile(f)
        for k in ("expiry", "strike", "put", "bid", "ask", "oi", "volume"):
            c[k].astype("<i4").tofile(f)


def load(stem: Path | str) -> dict:
    """The arrays that `save` wrote."""
    head = Path(f"{stem}.txt").read_text().splitlines()
    if head[0] != "CMECHAIN 1":
        raise ValueError(f"{stem}.txt is not a chain file")
    T, N, K = map(int, head[2].split())
    with open(f"{stem}.bin", "rb") as f:
        days = pd.DataFrame(np.fromfile(f, "<f8", T * K).reshape(T, K), columns=head[3].split(), index=pd.DatetimeIndex(pd.to_datetime(head[4].split()), name="date"))
        out = {"sym": head[1], "days": days, "first": np.fromfile(f, "<i8", T + 1)}
        for k in ("expiry", "strike", "put", "bid", "ask", "oi", "volume"):
            out[k] = np.fromfile(f, "<i4", N)
    return out


def stem(sym: str, end: str = DEV_END) -> Path:
    return CME_DATA / "options" / (f"{sym}_dev" if end == DEV_END else f"{sym}_{end}")


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in ("fetch", "build", "audit", "zoo"):
        print(__doc__)
        return 2
    if argv[0] == "fetch":
        fetch()
    elif argv[0] == "build":
        for s in argv[1:] or SYMS:
            c = build(s)
            save(c, stem(s))
            print(f"{s}: {len(c['days'])} days {c['days'].index[0].date()} .. {c['days'].index[-1].date()}, {len(c['expiry']):,} quotes, "
                  f"{int((np.diff(c['first']) == 0).sum())} days without a chain")
    elif argv[0] == "audit":
        from src.cme.option_check import main as audit
        return audit()
    else:
        from src.cme.__main__ import call
        from src.cme.data import OUT
        (OUT / "options").mkdir(parents=True, exist_ok=True)
        rest = [a for a in argv[1:] if a not in SYMS]
        for s in [a for a in argv[1:] if a in SYMS] or SYMS:
            if rc := call("options", "--chain", stem(s), "--specs", Path(__file__).with_name("option_zoo.txt"), "--out", OUT / "options" / f"zoo_{s}", *rest):
                return rc
    return 0
