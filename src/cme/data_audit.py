"""
data_audit.py -- are the futures data right? Checks the data only, never a strategy.

    python -m src.cme.data audit        # -> results/cme/data_audit.txt, about a minute with 3 processes

  a  coverage       first quote, number of quotes, longest gap, how often the close is the 23:00 row
  b  stale rows     how often the 23:00 row holds yesterday's close, and what a naive series would have done
  c  other sources  our daily moves against Yahoo Finance and against the newer data set, year by year
  d  peers          every market against a related one: a wrong date shows up as a lead or a lag
  e  rolls          the roll spreads we booked against the back-adjusted file and against the newer data set
  f  odd prices     unchanged closes, largest moves, spikes that reverse, quotes that stood still
  g  truncation     a panel built to an earlier date must equal the first rows of the longer one, bit for bit
  h  junction       only when the panel ends after HOLDOUT_END: the change to the newer file, market by market

Shares and correlations are printed times 100. Correlations use ranks, so that a jump does no harm (Yahoo does not adjust
for rolls). "Late" means: our move of today looks like the other series' move of the session before.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import src.cme.data as da
from src.cme.universe import UNIVERSE, Contract

WORKERS = 3
CUTS = ["1996-06-28", "2009-06-30", "2015-03-31"]       # earlier end dates of the truncation check
SPANS = [(1980, 1989), (1990, 1999), (2000, 2007), (2008, 2012), (2013, 2016), (2017, 2018), (2019, 2021), (2022, 2025)]
PEER = {"ES": "NQ", "NQ": "ES", "YM": "ES", "RTY": "ES", "EMD": "ES",
        "ZT": "ZF", "ZF": "ZN", "ZN": "ZB", "TN": "ZN", "ZB": "ZN", "UB": "ZB", "ZQ": "ZT", "SR3": "ZT",
        "6A": "6N", "6B": "6E", "6C": "6A", "6E": "6S", "6J": "6S", "6S": "6E", "6N": "6A", "6M": "6C", "6L": "6M",
        "GC": "SI", "SI": "GC", "HG": "SI", "PL": "GC", "PA": "PL", "CL": "HO", "NG": "HO", "RB": "HO", "HO": "CL",
        "ZC": "ZS", "ZW": "KE", "KE": "ZW", "ZS": "ZM", "ZM": "ZS", "ZL": "ZS", "ZO": "ZC", "ZR": "ZW",
        "HE": "LE", "LE": "GF", "GF": "LE", "BTC": "ETH", "ETH": "BTC"}     # Class III milk has no relative among our markets


# ---------------------------------------------------------------------------------------- one market, in a worker process
def _moves(price: pd.Series, contract: pd.Series) -> pd.Series:
    """Relative daily moves, without the nights on which the contract changed."""
    return (price.diff() / price.abs().shift()).where(contract == contract.shift())


def _stale(m: pd.DataFrame) -> pd.DataFrame:
    """Per year: share of 23:00 rows that are closer to the last intraday price of YESTERDAY than to today's."""
    t = m.index
    is23 = (t.hour == 23) & (t.minute == 0) & (t.second == 0)
    g, d = m[~is23 & (t.hour <= 22) & (t.dayofweek < 5)], m[is23 & (t.dayofweek < 5)]
    j = g.groupby(g.index.normalize())[["PRICE", "PRICE_CONTRACT"]].last()
    j = j.join(d.set_axis(d.index.normalize())[["PRICE", "PRICE_CONTRACT"]], how="inner", rsuffix="_23")
    prev, con = j["PRICE"].shift(), j["PRICE_CONTRACT"]
    fair = (con == con.shift()) & (con == j["PRICE_CONTRACT_23"]) & (j["PRICE"] != prev)
    hit = ((j["PRICE_23"] - prev).abs() < (j["PRICE_23"] - j["PRICE"]).abs())[fair]
    return hit.groupby(hit.index.year).agg(["mean", "size"])


def _quote(y: pd.DataFrame, days: pd.DatetimeIndex, contract: np.ndarray) -> np.ndarray:
    """Price of `contract` in the daily rows y, in whichever column it stands (held, next, neighbour); NaN if absent."""
    r, out = y.reindex(days), np.full(len(days), np.nan)
    for k in ("CARRY", "FORWARD", "PRICE"):
        hit = (r[k + "_CONTRACT"].to_numpy(float) == contract) & r[k].notna().to_numpy()
        out = np.where(hit, r[k].to_numpy(float), out)
    return out


def _rolls(path: Path, m: pd.DataFrame, x: pd.DataFrame, other: pd.DataFrame | None) -> pd.DataFrame:
    """One line per change of contract in the clean series x: the spread new minus old that was booked (ours), and what it
    should have been according to
      row     the quote of the new contract in the very row that gave yesterday's close,
      last    its last quote in the two weeks before, from any row,
      median  the median of its last five daily quotes,
      file    the data set's back-adjusted series: its distance to the contract price is one constant per contract,
      other   the newer data set: today's move of the new contract there."""
    adj = pd.read_csv(path.parent.parent / "adjusted_prices_csv" / path.name, parse_dates=["DATETIME"])
    adj = adj.set_index("DATETIME").iloc[:, 0]
    gap = (adj[~adj.index.duplicated(keep="last")].reindex(m.index) - m["PRICE"]).groupby(m["PRICE_CONTRACT"]).median()
    con, price, chg = x["contract"].to_numpy(int), x["price"].to_numpy(float), x["chg"].to_numpy(float)
    i = np.flatnonzero(con[1:] != con[:-1]) + 1
    old, new, move = con[i - 1], con[i], price[i] - price[i - 1]
    out = pd.DataFrame({"date": x.index[i], "old": old // 100, "new": new // 100, "move": move, "ours": move - chg[i],
                        "row": _quote(da.daily_rows(m), x.index[i - 1], new) - price[i - 1], "last": np.nan, "median": np.nan,
                        "file": gap.reindex(old).to_numpy() - gap.reindex(new).to_numpy(), "other": np.nan,
                        "sd": x["chg"].rolling(60, min_periods=20).std().shift().to_numpy()[i]})
    if other is not None:
        out["other"] = move - (_quote(other, x.index[i], new) - _quote(other, x.index[i - 1], new))
    t, d = (k.to_numpy().astype("datetime64[ns]").astype("int64") for k in (m.index, x.index))
    p, f, c, held, f_con, c_con = (m[k].to_numpy(float) for k in
                                   ("PRICE", "FORWARD", "CARRY", "PRICE_CONTRACT", "FORWARD_CONTRACT", "CARRY_CONTRACT"))
    day, quotes = 86_400_000_000_000, np.full((len(i), 2), np.nan)
    for n, j in enumerate(i):
        a, b = np.searchsorted(t, [d[j] - 14 * day, d[j]])
        s = np.where(f_con[a:b] == con[j], f[a:b] - p[a:b], np.nan)
        s = np.where(np.isnan(s) & (c_con[a:b] == con[j]), c[a:b] - p[a:b], s)
        k = np.flatnonzero((held[a:b] == con[j - 1]) & np.isfinite(s))
        if len(k):
            q = s[k][np.diff(t[a:b][k] // day, append=-1) != 0]             # the last quote of each day
            quotes[n] = q[-1], np.median(q[-5:])
    out[["last", "median"]] = quotes
    out["used"] = "other"
    for k in ("file", "median", "last", "row"):                             # several may agree: the later name wins
        out.loc[(out["ours"] - out[k]).abs() <= 1e-9 * np.abs(price[i]), "used"] = k
    out.loc[out["last"].isna() & (chg[i] == 0), "used"] = "nothing"
    return out


def _market(c: Contract, ends: list[str]) -> dict:
    """Everything that needs the raw files of one market; only small tables travel back."""
    if not hasattr(da.read_raw, "cache_info"):                              # every end date starts from the same files
        da.read_raw = lru_cache(maxsize=2)(da.read_raw)
    end, path = ends[-1], da.pst_dir() / "multiple_prices_csv" / f"{c.pst}.csv"
    chains = {e: da.clean_market(c, e) for e in ends}
    x, m, other, join = chains[end], da.read_raw(c)[:end], None, None
    main, after = x[x.index <= da.HOLDOUT_END], x[x.index > da.HOLDOUT_END]
    naive = m.groupby(m.index.normalize())[["PRICE", "PRICE_CONTRACT"]].last()              # "the last price of each date"
    naive = naive[naive.index.dayofweek < 5]
    if (newer := da.newer_file(c)) is not None:
        n = da.read_raw(c, newer)[:end]
        other = da.daily_rows(n)
    rolls = _rolls(path, m, main, other)
    if len(after):
        rolls = pd.concat([rolls, _rolls(newer, n, after, None)], ignore_index=True)
        a, b, first = main.iloc[-1], other[:da.HOLDOUT_END].iloc[-1], after.iloc[0]
        sds = first["chg"] / main["chg"][-60:].std()
        join = [b.name.date(), int(a["contract"]) // 100, int(b["PRICE_CONTRACT"]) // 100, a["price"], b["PRICE"],
                int(a["roll"]), first.name.date(), first["price"], first["chg"], sds, len(after)]
    other = None if other is None else _moves(other["PRICE"], other["PRICE_CONTRACT"])[:da.HOLDOUT_END]
    return {"chains": chains, "stale": _stale(m), "naive": _moves(naive["PRICE"], naive["PRICE_CONTRACT"]), "rolls": rolls,
            "join": join, "other": other}


# ---------------------------------------------------------------------------------------- tables
def _fit(x: pd.Series, y: pd.Series, spans: list, lags: tuple = (0, 1)) -> list[tuple]:
    """For every span of years: rank correlation of the moves x with the moves y of the same day, of the session before (lag
    1: x is late) and of the session after (lag -1: x is early)."""
    out = np.full((len(spans), len(lags)), np.nan)
    for n, lag in enumerate(lags):
        d = pd.DataFrame({"x": x, "y": y.shift(lag)}).dropna()
        for k, (a, b) in enumerate(spans):
            i, j = np.searchsorted(d.index.year, [a, b + 1])
            if j - i >= 40:
                r = d.iloc[i:j].rank()
                out[k, n] = 100 * np.corrcoef(r["x"], r["y"])[0, 1]
    return [tuple(v) for v in out]


def _show(rows: dict, cols: list) -> str:
    def text(v) -> str:
        if isinstance(v, tuple):
            return "" if np.isnan(v).any() else "/".join(str(round(float(k))) for k in v)
        return f"{v:.6g}" if isinstance(v, float) else str(v)
    return pd.DataFrame({s: [text(v) for v in r] for s, r in rows.items()}, index=cols).T.to_string()


def _lines(items: list[str], n: int) -> list[str]:
    return ["   " + "; ".join(items[i:i + n]) for i in range(0, len(items), n)] or ["   none"]


def _names(spans: list) -> list[str]:
    return [f"{a}-{b % 100:02d}" for a, b in spans]


def coverage(per: dict, dates: pd.DatetimeIndex, spans: list) -> list[str]:
    rows = {}
    for s, r in per.items():
        x = r["x"][r["x"].index >= dates[0]]
        k = np.flatnonzero(dates.isin(x.index))
        g = np.diff(k) - 1                                       # sessions of the panel between two quotes
        missing = 100 * g.sum() / (len(dates) - k[0])
        part = [x["src"][(x.index.year >= a) & (x.index.year <= b)] for a, b in spans]
        rows[s] = [x.index[0].date(), len(x), g.max(), dates[k[g.argmax()]].date(), f"{missing:.1f}"]
        rows[s] += [f"{100 * v.eq('D').mean():.0f}" if len(v) else "" for v in part]
    return ["a. COVERAGE. Gap = longest run of sessions without a quote, and the last day before it. Missing = all of them.",
            "   Last columns: share of closes taken from the 23:00 row. All others are the day's last intraday row.", "",
            _show(rows, ["first", "quotes", "gap", "after", "missing%", *_names(spans)])]


def stale_rows(per: dict, years: list) -> list[str]:
    rows = {}
    for s, r in per.items():
        st, naive = r["stale"], _fit(r["naive"], r["clean"], [(years[0], years[-1])])[0]
        rows[s] = [f"{100 * st['mean'][y]:.0f}" if y in st.index and st["size"][y] >= 40 else "" for y in years]
        rows[s] += ["" if np.isnan(v) else f"{v:.0f}" for v in naive]
    return ["b. STALE ROWS. Share of days whose 23:00 row is closer to YESTERDAY's last intraday price than to today's. Good",
            "   rows score 10-25. Empty = no intraday rows to compare with: a late row would go unnoticed here (see c, d).",
            f"   Last columns: moves of a naive series (last price of each date) against ours since {years[0]}, same day/late.",
            "", _show(rows, [*years, "same", "late"])]


def other_sources(per: dict, years: list) -> list[str]:
    folder, spans = Path(os.environ.get("CME_YAHOO_DIR") or da.CME_DATA / "yahoo"), [(y, y) for y in years]
    yahoo, newer = {}, {}
    for s, r in per.items():
        if (folder / f"{s}.csv").is_file():
            y = pd.read_csv(folder / f"{s}.csv", parse_dates=["date"]).set_index("date")["close"].sort_index()
            y = y[y > 0].pct_change()
            yahoo |= {f"{s} ours": _fit(r["clean"], y, spans), f"{s} naive": _fit(r["naive"], y, spans)}
        if r["other"] is not None:
            newer[s] = _fit(r["clean"][:da.HOLDOUT_END], r["other"], spans)
    odd = [f"{s} {y}" for t in (yahoo, newer) for s, v in t.items() if "naive" not in s
           for y, (same, late) in zip(years, v) if late > 25 or same < 50]
    out = ["c. OTHER SOURCES. Daily moves by year: same day/one day late.", ""]
    out += [f"   against Yahoo Finance continuous contracts, {len(yahoo) // 2} markets", _show(yahoo, years)] if yahoo else \
        [f"   Yahoo: skipped, no <SYM>.csv with the columns date,close in {folder}"]
    out += ["", f"   against the newer data set over the same dates, {len(newer)} markets", _show(newer, years)] if newer \
        else ["   newer data set: skipped, not found"]
    return out + ["", f"   to look at (late above 25 or same day below 50): {', '.join(odd) or 'nothing'}"]


def peers(per: dict, spans: list) -> list[str]:
    rows = {f"{s} ~ {q}": _fit(per[s]["clean"], per[q]["clean"], spans, (0, 1, -1))
            for s, q in PEER.items() if s in per and q in per}
    odd = [f"{s} {n}" for s, v in rows.items() for n, (same, late, early) in zip(_names(spans), v)
           if max(abs(late), abs(early)) > max(0.4 * abs(same), 15)]
    return ["d. PEERS. Same day/late/early. Where the dates are right, the last two numbers are small.", "",
            _show(rows, _names(spans)), "",
            f"   to look at (lead or lag above 15 and above 40% of the same day): {', '.join(odd) or 'nothing'}"]


def rolls(per: dict) -> list[str]:
    r = pd.concat([v["rolls"].assign(sym=s) for s, v in per.items()], ignore_index=True)
    r = r[(r["date"] >= da.START) & (r["sd"] > 0)]
    r["err"] = (r["file"] - r["ours"]) / r["sd"]                            # change booked minus the right one
    rows = {s: [len(g), (g["new"] <= g["old"]).sum(), g["last"].isna().sum(), (g["used"] == "median").sum(),
                (g["err"].abs() > 1).sum(), f"{(g['err'] ** 2).mean() ** .5:.2f}"] for s, g in r.groupby("sym", sort=False)}
    rules = {"booked": r["ours"], "same row": r["row"].fillna(r["last"]), "last quote": r["last"],
             "median of 5": r["median"], "file": r["file"]}
    score = {}
    for yard, name in (("file", "back-adjusted file"), ("other", "newer data set")):
        k = r[yard].notna()
        if k.any():                                                         # a rule without a quote books nothing
            e = [(((r["move"] - v).fillna(0.0) - (r["move"] - r[yard])) / r["sd"])[k].clip(-20, 20) for v in rules.values()]
            score[f"{name}, {k.sum()} rolls"] = [f"{(v * v).mean() ** .5:.2f} ({100 * (v.abs() > 1).mean():.1f}%)" for v in e]
    bad = r.sort_values("err", key=abs, ascending=False).head(20)
    bad = bad.assign(date=bad["date"].dt.date, err=bad["err"].round(1))
    bad = bad[["sym", "date", "old", "new", "ours", "row", "last", "median", "file", "other", "used", "err"]]
    return ["e. ROLLS. Spread new minus old contract that was taken out of the price change. Errors: in daily standard",
            "   deviations, against the back-adjusted file. Backward = the new contract is not later than the old one.", "",
            _show(rows, ["rolls", "backward", "no quote", "median used", "err > 1", "rms err"]), "",
            f"   all: {len(r)} rolls, {(r['new'] <= r['old']).sum()} backward, {r['last'].isna().sum()} without a quote",
            f"   booked from: {', '.join(f'{k} {n}' for k, n in r['used'].value_counts().items())}", "",
            "   rms error (share above 1) of what was booked and of the simple rules, judged by two sources",
            _show(score, list(rules)), "", "   largest errors (other = spread according to the newer data set)",
            bad.to_string(index=False, float_format=lambda v: f"{v:.5g}")]


def odd_prices(per: dict) -> list[str]:
    big, back, froze, rows = [], [], [], {}
    for s, r in per.items():
        x = r["x"][r["x"].index >= da.START]
        c, p, d, g = x["chg"], x["price"], [str(k.date()) for k in x.index], x["chg"].to_numpy(float)
        z = (c / c.rolling(250, min_periods=60).std().shift()).replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
        pct = (100 * c / p.shift().abs()).to_numpy()
        still = np.ones(len(x), int)                             # equal closes in a row, up to and including this one
        for i in np.flatnonzero((p == p.shift()) & (x["contract"] == x["contract"].shift())):
            still[i] = still[i - 1] + 1
        typical = c.abs().where(c != 0).rolling(250, min_periods=20).median().shift().to_numpy()
        rev = np.flatnonzero((np.abs(z[:-1]) > 4) & (np.abs(g[:-1] + g[1:]) < 0.25 * np.abs(g[:-1])))
        jump = np.flatnonzero((still[:-1] >= 5) & (np.abs(g[1:]) > 10 * typical[1:])) + 1
        big += [(abs(z[i]), f"{s} {d[i]} {pct[i]:+.1f}% {z[i]:+.0f}") for i in np.argsort(-np.abs(z))[:3]]
        back += [f"{s} {d[i]} {pct[i]:+.1f}% {pct[i + 1]:+.1f}%" for i in rev]
        froze += [f"{s} {d[i]}: {still[i - 1]} closes at {p.iloc[i - 1]:g}, then {g[i]:+.5g} = "
                  f"{abs(g[i]) / typical[i]:.0f} typical moves" for i in jump]
        rows[s] = [f"{100 * (g == 0).mean():.1f}", (still == 5).sum(), still.max(), len(rev)]
    big = [t for _, t in sorted(big, key=lambda v: -v[0])][:30]
    return ["f. ODD PRICES. Unchanged = share of closes equal to the day before. Still = runs of 5 or more equal closes,",
            "   longest = the longest run. Reversed = moves above 4 standard deviations, taken back the next day.", "",
            _show(rows, ["unchanged%", "still", "longest", "reversed"]), "",
            "   largest moves (change, standard deviations of the year before)", *_lines(big, 5),
            "   moves that reversed the next day", *_lines(back, 4),
            "   prices that stood still and then jumped: placeholders, nobody could trade there", *_lines(froze, 1)]


def truncation(per: dict, ends: list[str], full: dict) -> list[str]:
    out = ["g. TRUNCATION. Panels built to an earlier end date against the first rows of the full one. The roll flag of the",
           "   last day is left out: a sale at that close only shows in the next day's rows (a cost, not a signal).", ""]
    for e in ends[:-1]:
        s = da.assemble([r["chains"][e] for r in per.values()], da.START)
        T = len(s["dates"])
        diff = [k for k in da.FIELDS if s[k][:T - (k == "roll")].tobytes() != full[k][:T - (k == "roll")].tobytes()]
        diff += [] if s["dates"].equals(full["dates"][:T]) else ["dates"]
        out.append(f"   {e}: {T} days, {'DIFFERENT in ' + ', '.join(diff) if diff else 'identical bit for bit'}; "
                   f"{int((s['roll'][-1] != full['roll'][T - 1]).sum())} roll flags of the last day not yet known")
    return out


def junction(per: dict) -> list[str]:
    rows = {s: r["join"] for s, r in per.items() if r["join"]}
    cols = ["last day", "held", "held newer", "price", "price newer", "roll", "first day", "price then", "change", "in sd", "n"]
    return ["h. JUNCTION. The last day of the main file as both files see it, and the first day after it, whose change counts",
            "   from the newer file's own close. If that file held another contract, we pay for a roll. n = quotes after it.",
            "", _show(rows, cols), "",
            f"   markets that end with the main file: {', '.join(s for s in per if s not in rows)}"]


# ---------------------------------------------------------------------------------------- report
def run(end: str = da.DEV_END) -> str:
    """Write and print the report for a panel that ends on `end`. The holdout lock of data.py applies."""
    da._guard(end)
    t0, ends, last = time.time(), [e for e in CUTS if e < end] + [end], int(end[:4])
    with ProcessPoolExecutor(WORKERS) as ex:
        got = list(ex.map(_market, UNIVERSE, [ends] * len(UNIVERSE)))
    per = {c.sym: r | {"x": r["chains"][end]} for c, r in zip(UNIVERSE, got) if len(r["chains"][end])}
    for r in per.values():
        r["clean"] = _moves(r["x"]["price"], r["x"]["contract"])
    full = da.assemble([r["x"] for r in per.values()], da.START)
    spans, years = [(a, min(b, last)) for a, b in SPANS if a <= last], list(range(max(last - 14, 1981), last + 1))
    parts = [coverage(per, full["dates"], spans), stale_rows(per, [y for y in years if y >= 2008]),
             other_sources(per, years), peers(per, spans), rolls(per), odd_prices(per), truncation(per, ends, full)]
    parts += [junction(per)] if end > da.HOLDOUT_END else []
    head = f"DATA AUDIT, panel up to {end}: {len(full['dates'])} days x {len(per)} markets, {int(full['ok'].sum())} closes"
    text = "\n\n\n".join([head] + ["\n".join(p) for p in parts]) + "\n"
    da.OUT.mkdir(parents=True, exist_ok=True)
    (da.OUT / ("data_audit.txt" if end == da.DEV_END else f"data_audit_{end}.txt")).write_text(text)
    print(text, f"\n({time.time() - t0:.0f} s)")
    return text
