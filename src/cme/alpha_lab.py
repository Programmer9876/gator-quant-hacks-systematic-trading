"""
alpha_lab.py -- one yardstick for every new idea: does it survive costs, is it really new, and could it be luck?

    python -m src.cme.alpha_lab ready                       # which data are on this computer, and how to get what is missing
    python -m src.cme.alpha_lab build 2016-12-30            # the data files as they would have been on an earlier day, for shorter()
    python -m src.cme.alpha_lab known                       # daily returns of what is known already -> results/cme/alpha/known_2018-12-31.csv
    python -m src.cme.alpha_lab judge FILE.csv [--tried N]  # FILE: first column date, then daily net returns, one column per variant

THE RULES OF THE LAB (written before the first idea was tested; they are the same for every topic)
 1. Development years only. Daily data up to 2018-12-31 (fund options from 2008, VIX futures from 2007), intraday futures prices of
    pysystemtrade 2014 to 2018, hourly Yahoo bars up to 2025-10-31. Everything later stays locked until ONE final test of all topics
    together. Nobody sets CME_HOLDOUT, and nobody looks at a chart or a number of the locked years "just to check".
    The windows that the first contest opened (holdout.py) stay locked for the lab: see holdout.new_until.
 2. First the list, then the test. Ideas, settings and the expected sign are written into the module before their first result is seen.
    A rule that loses is a result; it is not turned around. A second list, made after the first results, is marked as second.
 3. Every variant counts. All of them stay in the table that run() returns, the failures too: the more was tried, the better the best one
    looks by luck. A setting is never picked because it was the best; show its neighbours (half and double) as well.
 4. After costs. Futures: the simulator's commissions, half-spreads, rolls and dearer early years. Options: real bid and ask, one day later.
    Funds: at least one cent or 2 hundredths of a per cent per side, whichever is more, and the cost of borrowing for short positions.
 5. In time. A decision uses numbers known at the close of day t and trades at the close of the next session (options: the next day's
    quotes; hourly: the next bar). Proof: replace everything after a date by junk; nothing before it may change.
 6. A candidate has: a reason why somebody pays for it; a profit in both halves; a t-value of at least 2.5 for what stocks, bonds, trend,
    carry and put selling do not explain; a profit with double costs and with one more day of delay; no single market, year or crash that
    carries it alone. Fewer candidates are better than weak ones, and "nothing found" is a good answer.
 7. One module per topic, src/cme/alpha/<topic>.py, with
        CANDIDATES: dict[str, str]        name of a column -> the rule in one sentence (may be empty)
        run(end=DEV_END) -> DataFrame     index = dates, one column per variant: daily net return above bills, about 10% volatility a year
    run() must call guard(end) first and work unchanged for a later `end`: that is how the final test is made. Calling the module writes
    results/cme/alpha/<topic>.csv and prints the verdict of judge().

TOOLS (all cut the data at `end`; all return daily net returns as a share of capital, above the bill rate)
    prices(end)                           the 43 futures, the VIX future and ten gauges: days x markets tables of price, chg, carry, ok, roll
    futures(table, end)                   back-test of a table of positions or forecasts by the C++ simulator
    yahoo(ticker, end), funds(weights, end)     daily prices of a fund or an index; back-test of a table of weights in funds
    chain(sym, end), options(specs, sym, end, extra)     real option quotes; back-test of strategies in the language of opt_spec.hpp, which may
                                          use your own daily signals (`extra`) in if= and while=
    peek(run)                             does run() change its own past when everything after a date is junk?
    shorter(run, end)                     does run(end) with data that stop earlier give the same days as run() with all of them?
    stressed(cost, delay)                 with stressed(cost=2): run()   everything inside costs twice as much
    judge(returns), finish(topic, returns, candidates)   the verdict
"""
from __future__ import annotations

import hashlib
import math
import os
import subprocess
import sys
import tempfile
import warnings
import zlib
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from src.cme.data import CME_DATA, DEV_END, OUT, _guard, load_panel, save_panel

FOLDER = OUT / "alpha"
KNOWN = ["stocks", "bonds", "trend", "carry", "put_selling", "stocks_plain", "put_plain"]
YEAR = 252
DUST = 1e-12                # a smaller daily return is the rounding rest of an idle account: such a day must not count as a day with a profit or loss


def guard(end: str) -> None:
    """Refuses a later end date. CME_HOLDOUT=1 alone does not help: the windows of the first contest are open, those of the new strategies are not, and only the
    one test of the book opens them (holdout.new_until)."""
    _guard(end)
    if pd.Timestamp(end) > pd.Timestamp(DEV_END):
        from src.cme.holdout import new_guard
        new_guard(end)


# ------------------------------------------------------------------------------------------------ data, never later than `end`
_junk_after: pd.Timestamp | None = None                 # set by peek()
_decided: list[pd.DataFrame] | None = None              # in a peek test: every table of positions, weights or signals that was handed over
_last_cut = pd.Timestamp.max
_junk_files: dict = {}                                  # in a peek test: (true file, day) -> the folder with the same file with junk in it, its tables
price_ends: dict[str, pd.Timestamp] = {}                # last day of every table that yahoo() gave out; a fund held beyond it stands still and still pays interest


def _late(index: pd.Index) -> np.ndarray:
    """Which rows are junk: those after the day of the test. The bars of that day itself are still true."""
    return np.asarray(pd.DatetimeIndex(index).tz_localize(None).normalize() > _junk_after)


def _spoil(d: pd.DataFrame, kind: float = 0.3, name: str = "", signs: bool | None = None) -> pd.DataFrame:
    """In a peek test: every number after the date is multiplied by junk, other junk for every date and name, or without a name for every content: equal
    junk in two tables would leave their ratio true. signs: the junk may turn a number around; not given: in columns called chg or carry."""
    if _junk_after is None:
        return d
    d = d.astype(float).copy()
    late = _late(d.index)
    rng, shape = np.random.default_rng([zlib.crc32(name.encode() or d.to_numpy().tobytes()), _junk_after.toordinal()]), (int(late.sum()), d.shape[1])
    turn = d.columns.isin(["chg", "carry"]) if signs is None else signs
    d.iloc[late] *= np.exp(rng.normal(0, kind, shape)) * np.where(turn, rng.choice([-1.0, 1.0], shape), 1.0)
    return d


def _spoil_flags(d: pd.DataFrame, share: float, name: str) -> pd.DataFrame:
    """The same for a table of 0 and 1: `share` of ones after the date."""
    if _junk_after is None:
        return d
    late, rng = _late(d.index), np.random.default_rng([zlib.crc32(name.encode()), _junk_after.toordinal()])
    return d.where(np.broadcast_to(~late[:, None], d.shape), (rng.random(d.shape) < share).astype(float))


def _note(table: pd.DataFrame) -> None:
    if _decided is not None:
        _decided.append(table.sort_index().loc[:_last_cut].dropna(axis=1, how="all").astype("float32"))


def _ends_in_time(stem: Path, line: int, end: str) -> Path:
    """The name of a file is only a promise: its own list of days (in this line of the .txt) must not go beyond `end`."""
    head = Path(f"{stem}.txt")
    if head.is_file() and (last := pd.Timestamp(head.read_text().split("\n", line + 1)[line].split()[-1])) > pd.Timestamp(end):
        raise ValueError(f"{head} goes on to {last.date()}, after {end}: build it again")
    return stem


def _stem(end: str) -> Path:
    """The panel file for the engine and for everybody who reads it himself. In a peek test it is a file with the junk of prices() in it: who can be held, the
    size of the whole and the rules of the engine must not know the true prices either."""
    guard(end)
    from src.cme.cross_data import stem
    true = _ends_in_time(stem(end), 3, end)
    if _junk_after is None:
        return true
    if (key := (true, _junk_after)) not in _junk_files:
        folder, p = tempfile.TemporaryDirectory(), load_panel(true)
        junk = _junk_panel(p)
        save_panel(p | {k: t.to_numpy(float) for k, t in junk.items()}, Path(folder.name) / "panel")
        _junk_files[key] = folder, junk
    return Path(_junk_files[key][0].name) / "panel"


def _junk_panel(p: dict) -> dict[str, pd.DataFrame]:
    t = {k: pd.DataFrame(p[k], index=p["dates"], columns=p["sym"]) for k in ("price", "chg", "carry", "ok", "roll")}
    return {"price": _spoil(t["price"], name="price"), "chg": _spoil(t["chg"], name="chg", signs=True), "carry": _spoil(t["carry"], name="carry", signs=True),
            "ok": _spoil_flags(t["ok"], 0.8, "ok").where(t["price"].notna(), t["ok"]), "roll": _spoil_flags(t["roll"], 0.05, "roll")}


def _chain_stem(sym: str, end: str) -> Path:
    guard(end)
    from src.cme.option_data import stem
    return _ends_in_time(stem(sym, end), 4, end)


def prices(end: str = DEV_END) -> dict[str, pd.DataFrame]:
    """Tables of the panel cross_dev, days x columns (43 futures, VX, and gauges whose names begin with _): price, chg (points gained by a long
    position since the day before, the roll taken out), carry (roll yield a year in points), ok (1 = a quote that day), roll."""
    stem = _stem(end)
    for folder, junk in _junk_files.values():
        if stem.parent == Path(folder.name):
            return {k: t.copy() for k, t in junk.items()}
    return _junk_panel(load_panel(stem))                                          # without a peek test nothing is junk


def quoted(ok: pd.DataFrame, price: pd.DataFrame) -> pd.DataFrame:
    """Junk flags may not name a quote where there is no price (a market that did not exist yet): the engine refuses such a panel."""
    return ok if _junk_after is None else ok.where(price.notna(), 0.0)


def yahoo(ticker: str, end: str = DEV_END) -> pd.DataFrame:
    """Daily open, high, low, close (after splits, not adjusted for dividends), dividend and split of a fund or an index. `quoted` = what a share really
    cost that day / close: all later splits undone, also those after `end`, because Yahoo has put them into the old prices."""
    guard(end)
    from src.cme.option_data import daily
    d = daily(ticker)
    d["quoted"] = d["split"][::-1].cumprod()[::-1].shift(-1).fillna(1.0) * d.attrs.get("later_splits", 1.0)
    d = d.loc[:end]
    price_ends[ticker] = d.index[-1] if len(d) else pd.NaT
    x = _spoil(d[["open", "high", "low", "close"]], 0.1, ticker)
    return d.assign(**x)


def chain(sym: str, end: str = DEV_END) -> dict:
    """All option quotes of SPY, QQQ or IWM (the arrays of option_data.build)."""
    from src.cme.option_data import load
    c = load(_chain_stem(sym, end))
    if _junk_after is not None:
        a = c["first"][int((c["days"].index <= _junk_after).sum())]
        rng = np.random.default_rng(1)
        for k in ("bid", "ask", "oi", "volume"):
            c[k] = c[k].copy()
            c[k][a:] = rng.permutation(c[k][a:])
        lo, hi = np.minimum(c["bid"], c["ask"]), np.maximum(c["bid"], c["ask"])
        c["bid"], c["ask"], c["days"] = lo, hi, _spoil(c["days"], 0.1, sym)
    return c


# ------------------------------------------------------------------------------------------------ back-tests
_stress = {"cost": 1.0, "delay": 0}                     # set by stressed()


@contextmanager
def stressed(cost: float = 1.0, delay: int = 0):
    """Inside this block every back-test of futures(), options() and funds() costs `cost` times as much and trades `delay` days later. (Options without
    signals too; only the fund alone, a strategy without legs=, has nothing to delay and gives the normal result again.)"""
    old = dict(_stress)
    _stress.update(cost=cost, delay=delay)
    try:
        yield
    finally:
        _stress.update(old)


def _harder(settings: dict) -> dict:
    return settings | {"cost": settings.get("cost", 1.0) * _stress["cost"], "lag": settings.get("lag", 1) + _stress["delay"]}


def futures(table: pd.DataFrame, end: str = DEV_END, direct: bool = True, start: str = "1990-01-01", **settings) -> pd.DataFrame:
    """Daily net, gross and cost of a table of positions: rows = days on which you decide (at the close, traded at the next close), columns = symbols of the panel.
    A missing number means out of the market; 0 means no position is wanted, but a small rest (a tenth of a usual position) may stay to save costs.
    direct=True: 10 = one unit of risk in that market (its share is the same dollar volatility everywhere), legs keep their proportions. But a market that is
    not live (its first year, no quote for a week, too dear) is not held and the other legs are: a table of up to five markets gets a warning about it.
    direct=False: forecasts from -20 to +20 (10 = usual), the risk is shared out among the groups of markets by the simulator.
    Either way the simulator scales the whole to 10% volatility a year with what it knew, by 8 times at most: a table of tiny positions stays below. settings: cost=2, lag=2, buffer=0.2 ...;
    own=0.5 (markets that move together share one bet) and cost_buffer=True size forecasts, so they need direct=False."""
    from src.cme import engine
    p = load_panel(_stem(end))
    if len(bad := set(table.columns) - set(p["sym"])):
        raise ValueError(f"not in the panel: {sorted(bad)}")
    _note(table)
    x, settings = table.reindex(index=p["dates"], columns=p["sym"]).astype(float).to_numpy(), _harder(settings)
    with tempfile.TemporaryDirectory() as tmp:
        engine.write_table(f"{tmp}/x", x)
        engine.run("sim", *(["direct"] if direct else []), panel=_stem(end), forecast=f"{tmp}/x", out=f"{tmp}/r", **{"from": pd.Timestamp(start).strftime("%Y%m%d")}, **settings)
        r = pd.read_csv(f"{tmp}/r.csv", index_col=0)
        if direct and 1 < table.shape[1] <= 5:
            _torn(x, p, f"{tmp}/live", _stem(end), pd.Timestamp(start))
    r.index = pd.to_datetime(r.index.astype(str))
    return r


def _torn(x: np.ndarray, p: dict, tmp: str, stem: Path, start: pd.Timestamp) -> None:
    """A spread of a few legs is no spread on days on which the simulator holds only some of them. It says nothing about that, so the lab does."""
    from src.cme import engine
    engine.run("dump", panel=stem, what="live", out=tmp)
    asked, live = np.nan_to_num(x) != 0, engine.read_table(tmp) == 1
    torn = (asked & live).any(axis=1) & (asked & ~live).any(axis=1) & np.asarray(p["dates"] >= start)
    if torn.any():
        out = [f"{s} ({n})" for s, n in zip(p["sym"], (asked & ~live)[torn].sum(axis=0)) if n]
        warnings.warn(f"on {torn.sum()} days from {p['dates'][np.flatnonzero(torn)[0]].date()} on a leg is traded without the others, because these markets are too new, silent or too dear: "
                      + ", ".join(out), stacklevel=3)


def options(specs: str, sym: str = "SPY", end: str = DEV_END, extra: pd.DataFrame | None = None, days: bool = False, **settings) -> pd.DataFrame:
    """Daily net returns above bills of option strategies, one column each. specs: a file or the text itself, 'name: legs=... ; name2: ...'.
    extra: your own signals, known at the close of their day, one column per name; the simulator acts on them one day later, at real quotes.
    settings: cost=2 (the bid-ask gap; fee=, stock_half= and borrow= are apart, stressed() raises all four), lag=2 (every decision one session later), margin="broker" ... The volatility is the strategy's own: see target_volatility.
    days=True: also `fund`, the return of the fund itself, and what the simulator writes down at every close: 'name.equity', 'name.cost', 'name.delta', 'name.vega' ..."""
    stem = _chain_stem(sym, end)
    from src.cme import engine
    from src.cme.option_data import load, save
    settings = _harder(settings)
    if _stress["cost"] != 1:                                                     # the engine's `cost` is the bid-ask gap only
        settings |= {k: settings.get(k, usual) * _stress["cost"] for k, usual in (("fee", 0.65), ("stock_half", 0.005))}
    settings["borrow"] = settings.get("borrow", 0.01) * _stress["cost"]            # shares sold short for a hedge cost 1% a year, as in funds()
    with tempfile.TemporaryDirectory() as tmp:
        if _junk_after is not None:                                              # the engine must read the junk as well
            save(chain(sym, end), stem := Path(tmp) / "chain")
        if extra is not None:
            _note(extra)
            engine.write_table(f"{tmp}/x", extra.reindex(load(stem)["days"].index).astype(float).to_numpy())
            settings |= {"extra": f"{tmp}/x", "extra_names": ",".join(extra.columns)}
        engine.run("options", chain=stem, specs=specs, out=f"{tmp}/r", **settings)
        r = pd.read_csv(f"{tmp}/r.csv", index_col=0)
        r = r.mask(r.abs() < DUST, 0.0)                                           # an account without a position earns the bill rate less the bill rate
        if days:
            r = r.join(pd.read_csv(f"{tmp}/r_days.csv", index_col=0))
    r.index = pd.to_datetime(r.index.astype(str))
    return r if days else r.drop(columns="fund")


def funds(weights: pd.DataFrame, end: str = DEV_END, lag: int = 1, cost: float = 1.0, borrow: float = 0.01) -> pd.DataFrame:
    """Daily net, gross and cost of a table of weights in funds: rows = days on which you decide (at the close), columns = tickers, values = share of the capital
    (negative = short). Traded `lag` closes later. A side costs one cent a share or 0.02%, whichever is more; money that is not invested earns the bill
    rate, borrowed money and shares cost it (and `borrow` a year more for the shares). A row holds until the next one."""
    guard(end)
    _note(weights)
    cost, lag, borrow = cost * _stress["cost"], lag + _stress["delay"], borrow * _stress["cost"]   # everything twice as dear: the shares one borrows too
    data = {t: yahoo(t, end) for t in weights.columns}
    days = pd.DatetimeIndex(sorted(set().union(*(d.index for d in data.values()))))
    close = pd.DataFrame({t: d["close"] for t, d in data.items()}).reindex(days)
    div = pd.DataFrame({t: d["dividend"] for t, d in data.items()}).reindex(days).fillna(0.0)
    quoted = pd.DataFrame({t: d["quoted"] for t, d in data.items()}).reindex(days).bfill()
    last = close.ffill()
    r = ((last + div) / last.shift() - 1).fillna(0.0)
    bill = (yahoo("^IRX", end)["close"].reindex(days, method="ffill") / 100 * np.r_[0, np.diff(days).astype("timedelta64[D]").astype(int)] / 360).fillna(0.0)
    known = weights.reindex(weights.index.union(days)).ffill().reindex(days)                        # a decision on a day without prices counts on the next day
    want = known.shift(lag).fillna(0.0).where(close.notna()).ffill().fillna(0.0)       # no trade without a price
    side = np.maximum(0.01 / (last * quoted), 0.0002) * cost
    held = want.shift().fillna(0.0)
    gross = (held * r).sum(axis=1) - held.sum(axis=1) * bill - held.clip(upper=0).abs().sum(axis=1) * borrow / YEAR
    drift = held * (1 + r)
    paid = ((want - drift).abs().where((want - held).abs() > 1e-12, 0.0) * side.fillna(0.0)).sum(axis=1)            # it trades when the table changes
    return pd.DataFrame({"net": gross - paid, "gross": gross, "cost": paid})


def peek(run, cuts=("1999-06-30", "2010-06-30", "2015-06-30"), end: str = DEV_END) -> dict[str, list[str]]:
    """run(end) once with the true data and once per date with junk after it: a column that differs up to the date has seen the future. -> {date: columns}.
    The positions, weights and signals given to futures(), funds() and options() up to the date are compared as well: a look one or two days ahead shows
    there and nowhere else, because its profit comes after the date. Works for everything that reads its data by prices(), yahoo(), chain() and _stem(), and the engine reads the junk, too. The junk
    does not reach files that you read in another way. Not noticed either: knowledge of coming dividends and splits, of when a fund or market will disappear,
    and of the list of coming sessions (the last one of a month), because none of these is junk after the date. A rule that acts on few days needs dates on such days: a date in between says nothing about it."""
    cuts = [pd.Timestamp(c) for c in cuts]

    def tables(cut: pd.Timestamp | None) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
        global _junk_after, _decided, _last_cut
        _junk_after, _decided, _last_cut = cut, [], cut or max(cuts)
        try:
            return run(end), _decided
        finally:
            _junk_after, _decided, _last_cut = None, None, pd.Timestamp.max
            while _junk_files:
                _junk_files.popitem()[1][0].cleanup()

    (true, mine), bad = tables(None), {}
    for cut in cuts:
        z, theirs = tables(cut)
        a, b = true.loc[:cut].align(z.loc[:cut].reindex(columns=true.columns), axis=0)               # a day that is missing in one of them is a difference, too
        c1, c2 = true[true.index > cut].align(z[z.index > cut].reindex(columns=true.columns), axis=0)
        early = [t.loc[:cut].dropna(axis=1, how="all") for t in mine]
        if a.abs().sum().sum() == 0 and not any(len(t) and t.shape[1] for t in early):
            continue
        off = [c for c in a if not np.allclose(a[c], b[c], rtol=1e-9, atol=1e-14, equal_nan=True)]
        off += [f"positions in {', '.join(map(str, t.columns[:5]))}" for i, t in enumerate(early) if not any(_equal(t, u) for u in theirs[i:] + theirs[:i])]
        same = [c for c in true if a[c].abs().sum() > 0 and np.allclose(c1[c], c2[c], rtol=1e-9, atol=1e-14, equal_nan=True)]
        bad[str(cut.date())] = off + [f"{c}: the junk did not reach it, the test says nothing" for c in same]
    return bad


def _equal(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return a.shape == b.shape and a.columns.equals(b.columns) and a.index.equals(b.index) and np.allclose(a, b, rtol=1e-5, atol=1e-7, equal_nan=True)


def build(end: str) -> None:
    """The files that prices() and chain() read, and the panel of 79 markets of countries.py, for another last day (python -m src.cme.alpha_lab build END)."""
    guard(end)
    from src.cme import cross_data, option_data, world
    cross_data.main(["build", end])
    save_panel(world.build("both", end), world.stem("both", end))
    for sym in option_data.SYMS:
        option_data.save(option_data.build(sym, end), option_data.stem(sym, end))


def missing(end: str) -> list[str]:
    """What the files of build(end) need and this computer does not have. For the book's test: it must be known before it begins. Reads names of files only."""
    from src.cme.data import SWITCH, newer_dir
    from src.cme.option_data import SYMS, chain_folder
    lost = []
    if newer_dir() is None:
        lost += [f"newer futures prices ($CME_NEW_DIR, python -m src.cme data fetch): without them {s} has no price after {day}" for s, day in SWITCH.items() if end > day]
    for sym in SYMS:
        folder = chain_folder() / sym.lower()
        lost += [str(f) for y in range(int(DEV_END[:4]) + 1, int(end[:4]) + 1) if not (f := folder / f"options_{y}.parquet").is_file()]
    return lost


def silent(end: str, first: str) -> list[str]:
    """What the files of build(end) do not have although they are there: files that stop before `end`, and markets that were quoted up to `first` and have
    no price afterwards, or none in the last three months. A rule goes on without such a market and says nothing."""
    from src.cme import cross_data, option_data, world
    out, day = [], pd.Timestamp(end)
    for stem in (cross_data.stem(end), world.stem("both", end)):
        if not Path(f"{stem}.txt").is_file():
            continue
        p = load_panel(stem)
        ok, seen = pd.DataFrame(p["ok"], p["dates"], p["sym"]) > 0, f"{stem.name}: " + "{}"
        if ok.index[-1] < day - pd.Timedelta(days=10):
            out.append(seen.format(f"ends on {ok.index[-1].date()}"))
        before, after = ok.loc[pd.Timestamp(first) - pd.Timedelta(days=365):pd.Timestamp(first) - pd.Timedelta(days=1)].any(), ok.loc[first:]
        last = {s: after.index[after[s]].max() for s in ok if before[s]}
        if gone := [s for s, d in last.items() if pd.isna(d)]:
            out.append(seen.format(f"no price from {first} on: {', '.join(gone)}"))
        if short := [f"{s} ({d.date()})" for s, d in last.items() if d < day - pd.Timedelta(days=90)]:
            out.append(seen.format(f"prices stop early: {', '.join(short)}"))
    for sym in option_data.SYMS:
        head = Path(f"{option_data.stem(sym, end)}.txt")
        if head.is_file() and (last := pd.Timestamp(head.read_text().split("\n", 5)[4].split()[-1])) < day - pd.Timedelta(days=10):
            out.append(f"{head.stem}: ends on {last.date()}")
    for t in ("^IRX", "^PUT", "^VIX"):                                            # the bill rate would stand still for years, the put index would earn nothing
        if (option_data.raw_folder() / f"_{t[1:]}.json").is_file() and (last := option_data.daily(t).loc[:end].index[-1]) < day - pd.Timedelta(days=10):
            out.append(f"{t}: ends on {last.date()}")
    return out


def shorter(run, end: str = "2016-12-30") -> list[str]:
    """The columns of run() that change before `end` when the data stop there: they know the future, or depend on where the file ends. The last day
    may differ (whether a contract is rolled that night shows only on the next day)."""
    a, b = run(DEV_END), run(end)
    a = a.loc[:end].iloc[:-1]
    a, b = a.align(b.loc[:a.index[-1]], axis=0)                                                      # days that are missing in one of them count as well
    return [c for c in a if c not in b or not np.allclose(a[c], b[c], rtol=1e-9, atol=1e-14, equal_nan=True)]


# ------------------------------------------------------------------------------------------------ what is known already
def target_volatility(r: pd.Series, vol: float = 0.10, span: int = 63) -> pd.Series:
    """Brings a daily profit series to a volatility a year, by what was known two days before: the volatility of the last quarter or that of its whole
    life so far, whichever is larger. (With the last quarter alone, a strategy that sells insurance grows and grows in calm years and meets the
    crash at five times its size.) Days without a profit or loss say nothing about the risk of a trade: the first size needs 40 days with one, and a
    day in the market never gets more than three times the usual risk of a day, however rare such days are."""
    q, on = r**2, r.abs().ge(DUST).cumsum()
    size = np.maximum(q.ewm(span=span, min_periods=40).mean(), q.expanding(min_periods=40).mean())
    size = np.maximum(size, q.cumsum() / on / 9).where(on >= 40)
    return r / size.shift(2) ** 0.5 * vol / YEAR**0.5


def known(end: str = DEV_END) -> pd.DataFrame:
    """Daily returns of long stocks, long ten-year notes, the classic trend and carry mixes, and selling at-the-money puts on the S&P (Cboe
    PutWrite index above bills, from 1996), each at about 10% volatility a year. Stocks and put selling also as they are, without any sizing: otherwise
    the mere habit of holding less in wild times would count as a new idea."""
    guard(end)
    from src.cme import engine
    from src.cme.option_data import daily
    stem = _stem(end)
    with tempfile.TemporaryDirectory() as tmp:                                    # several topics may ask at the same time
        subprocess.run([str(engine.binary()), "rules", "--panel", str(stem), "--rules", "combo_trend,combo_carry", "--from", "19900101", "--split", "20050101", "--out", f"{tmp}/r"],
                       check=True, stdout=subprocess.DEVNULL)
        r = pd.read_csv(f"{tmp}/r_net.csv", index_col=0)
    r.index = pd.to_datetime(r.index.astype(str))
    p = load_panel(stem)
    for name, sym in (("stocks", "ES"), ("bonds", "ZN")):
        j = p["sym"].index(sym)
        r[name] = target_volatility(pd.Series(p["chg"][:, j], index=p["dates"])).reindex(r.index)
    put = (daily("^PUT")["close"].loc[:end].pct_change() - daily("^IRX")["close"].loc[:end].ffill() / 100 / YEAR).dropna()
    r["put_selling"] = target_volatility(put).reindex(r.index)
    es = p["sym"].index("ES")
    r["stocks_plain"] = pd.Series(np.r_[0.0, p["chg"][1:, es] / np.abs(p["price"][:-1, es])], index=p["dates"]).reindex(r.index)
    r["put_plain"] = put.reindex(r.index)
    return r.rename(columns={"combo_trend": "trend", "combo_carry": "carry"})[KNOWN].fillna(0.0)


def _made_from() -> str | None:
    """Fingerprint of all that known() depends on: this code, the engine, the panel and Yahoo's two files. None when one of them is not there."""
    from src.cme import engine, option_data
    raw = option_data.raw_folder()
    files = [Path(__file__), Path(option_data.__file__), engine.binary(build=False), *(Path(f"{_stem(DEV_END)}.{x}") for x in ("txt", "bin")), raw / "_PUT.json", raw / "_IRX.json"]
    if not all(f and f.is_file() for f in files):
        return None
    return hashlib.sha256(b"".join(hashlib.sha256(f.read_bytes()).digest() for f in files)).hexdigest()[:16]


def _kept() -> pd.DataFrame | None:
    """The stored known(), if it was made from what is here now. The fingerprint stands in the heading of the first column: "date <fingerprint>"."""
    f = FOLDER / f"known_{DEV_END}.csv"
    d = pd.read_csv(f, index_col=0, parse_dates=True) if f.is_file() else None
    return d if d is not None and list(d) == KNOWN and (made := _made_from()) and d.index.name == f"date {made}" else None


def yardstick(new: bool = False) -> pd.DataFrame:
    """known() of the development years, kept on disk; made again (always with new=True) when code, engine or data are others than those it was made from."""
    if not new and (d := _kept()) is not None:
        return d
    d = known()
    FOLDER.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=FOLDER) as tmp:                          # nobody ever reads half a file
        d.rename_axis(f"date {_made_from()}").to_csv(f"{tmp}/known.csv")
        os.replace(f"{tmp}/known.csv", FOLDER / f"known_{DEV_END}.csv")
    return d


# ------------------------------------------------------------------------------------------------ the verdict
def regression(y: np.ndarray, X: np.ndarray, lags: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Least squares with a constant; standard errors that allow for changing volatility and memory (Newey, West). -> b, error, rest"""
    X = np.column_stack([np.ones(len(y)), X])
    inv = np.linalg.pinv(X.T @ X)
    b = inv @ X.T @ y
    e = y - X @ b
    if e.std() < 1e-6 * y.std():                    # a copy of the known: nothing is left, and rounding errors are no profit
        return np.r_[0.0, b[1:]], np.full(len(b), np.inf), e
    g = X * e[:, None]
    s = g.T @ g
    for k in range(1, lags + 1):
        c = g[k:].T @ g[:-k]
        s += (1 - k / (lags + 1)) * (c + c.T)
    return b, np.sqrt(np.maximum(np.diag(inv @ s @ inv), 0)), e


def luck(x: pd.DataFrame, draws: int = 2000, block: int = 20, seed: int = 7, tried: int | None = None) -> pd.Series:
    """Chance that the best of all these columns would look this good if none earned anything (step-down, days drawn in blocks). tried = how many
    variants there were in all: those not shown count as independent ones, because nobody can see here how much they had in common.
    Every column is measured by the spread of its OWN draws: by its daily deviation a variant whose days hang together (a steady loser, say) had
    draws two or three times too wide, and made the good ones look like luck.
    Too kind to sellers of insurance (small gains, a rare crash): the best of 12 without an edge has p < 5% in 60 to 70% of made-up cases, because one
    fixed spread serves all draws. With the spread of every draw itself it is about 10%, but then an honest strategy among sellers is not found any more."""
    x = x.loc[:, x.std() > 1e-12]
    mask, val = x.notna().to_numpy(float), x.fillna(0).to_numpy()
    n = mask.sum(0)
    mean, sd = val.sum(0) / n, x.std().to_numpy()
    T, rng = len(x), np.random.default_rng(seed)
    best = np.empty((draws, x.shape[1]))
    for i in range(draws):
        new = rng.random(T) < 1 / block
        new[0] = True
        start = rng.integers(0, T, T)
        first = np.maximum.accumulate(np.where(new, np.arange(T), 0))
        w = np.bincount((start[first] + np.arange(T) - first) % T, minlength=T)
        best[i] = w @ val / np.maximum(w @ mask, 1) - mean
    wide = np.maximum(best.std(0), 0.5 * sd / n**0.5)                # never less than half the error of independent days
    best, t = best / wide, mean / wide
    order, p, last = np.argsort(-t), np.empty(len(t)), 0.0
    for k, j in enumerate(order):
        last = max(last, (1 + (best[:, order[k:]].max(1) >= t[j]).sum()) / (draws + 1))
        p[j] = last
    if tried and tried > len(t):                     # and none of the missing ones, each with a normal t-value of its own, may do as well
        p = 1 - (1 - p) * (1 - np.array([0.5 * math.erfc(v / 2**0.5) for v in t])) ** (tried - len(t))
    return pd.Series(p, index=x.columns)


def judge(returns: pd.DataFrame, tried: int | None = None, base: pd.DataFrame | None = None) -> pd.DataFrame:
    """One line per variant. alpha = what stocks, bonds, trend, carry and put selling do not explain, as a Sharpe ratio; t1 and t2 = its
    t-value in the first and second half of the variant's own life; p_luck = chance of luck among all columns (and at least `tried`)."""
    if base is None:
        base = yardstick()
    rows, rest = [], {}
    for name in returns:
        y = returns[name]
        y = y[y.fillna(0).ne(0).cumsum() > 0].fillna(0.0)
        y = y[y.index >= base.index[0]]                                 # before that nothing is known to compare with (and all those days would count as one)
        day = base.index.searchsorted(y.index)                          # a day that the calendar of the known does not have counts on its next one
        if len(y) and y.index[-1] > base.index.max() + pd.Timedelta(days=7):
            raise ValueError(f"{name} runs to {y.index[-1].date()}, the returns of what is known end on {base.index[-1].date()}: pass base=known(end)")
        y = y[day < len(base)].groupby(base.index[day[day < len(base)]]).sum()
        if len(y) < 250 or not y.std() > 1e-12:                         # as in luck(): the rounding error of a constant is no risk
            continue
        X = base.loc[y.index]
        X = X.loc[:, X.std() > 0]
        b, se, e = regression(y.to_numpy(), X.to_numpy())
        rest[name] = pd.Series(b[0] + e, index=y.index)
        eq = y.cumsum()
        half = len(y) // 2
        ts = [(lambda q: q[0][0] / q[1][0])(regression(y.iloc[s].to_numpy(), X.iloc[s].to_numpy())) for s in (slice(0, half), slice(half, None))]
        sr = [z.mean() / z.std() * YEAR**0.5 if z.std() > 0 else np.nan for z in (y.iloc[:half], y.iloc[half:])]
        rows.append({"variant": name, "from": y.index[0].date(), "sharpe": y.mean() / y.std() * YEAR**0.5, "half1": sr[0], "half2": sr[1], "vol": y.std() * YEAR**0.5,
                     "drawdown": (eq.cummax().clip(lower=0) - eq).max(), "skew": y.skew(), "alpha": b[0] / e.std() * YEAR**0.5 if b[0] else 0.0, "t": b[0] / se[0], "t1": ts[0], "t2": ts[1],
                     **{k: c * X[k].std() / y.std() for k, c in zip(X.columns, b[1:])}})
    if not rows:
        return pd.DataFrame(columns=["sharpe", "half1", "half2", "t", "p_luck"], dtype=float)
    d = pd.DataFrame(rows).set_index("variant")
    return d.assign(p_luck=luck(pd.DataFrame(rest), tried=tried)).sort_values("t", ascending=False)


def finish(topic: str, returns: pd.DataFrame, candidates: dict[str, str], tried: int | None = None) -> pd.DataFrame:
    """Writes the table of a topic and prints the verdict."""
    FOLDER.mkdir(parents=True, exist_ok=True)
    returns.to_csv(FOLDER / f"{topic}.csv")
    d = judge(returns, tried)
    d.to_csv(FOLDER / f"{topic}_verdict.csv")
    print(d.round(2).to_string())
    for k, text in candidates.items():
        print(f"candidate {k}: {text}")
    return d


# ------------------------------------------------------------------------------------------------ is this computer ready?
def ready() -> int:
    from src.cme import engine
    from src.cme.data import newer_dir, pst_dir
    from src.cme.option_data import chain_folder

    def there(f) -> bool:
        try:
            return f() is not None
        except FileNotFoundError:
            return False
    steps = [("futures prices (github.com/robcarver17/pysystemtrade; $CME_PST_DIR)", there(pst_dir), "python -m src.cme data fetch"),
             ("option chains (github.com/anahatsingh-ui/options-dataset-hist; $CME_OPTIONS_DIR)", there(chain_folder), "python -m src.cme options fetch"),
             ("newer futures prices (github.com/bug-or-feature/pst-csv-data; $CME_NEW_DIR): SR3 from 2017 and VX from November 2018 come from here, without it they just end", there(newer_dir), "python -m src.cme data fetch"),
             ("the C++ engine", engine.binary() is not None, "bash cpp/cme_engine/build.sh"),
             ("panel of 43 futures", (CME_DATA / "panel_dev.bin").is_file(), "python -m src.cme data build"),
             ("the same with VIX futures and gauges", (CME_DATA / "cross_dev.bin").is_file(), "python -m src.cme.cross_data build"),
             ("option files of SPY, QQQ and IWM", all((CME_DATA / "options" / f"{s}_dev.bin").is_file() for s in ("SPY", "QQQ", "IWM")), "python -m src.cme options build"),
             ("returns of what is known, made from these data", _kept() is not None, "python -m src.cme.alpha_lab known")]
    for text, ok, how in steps:
        print(f"{'ok     ' if ok else 'MISSING'} {text}{'' if ok else '   ->  ' + how}")
    return 0 if all(ok for _, ok, _ in steps) else 1


def main(argv: list[str]) -> int:
    if argv[:1] == ["ready"]:
        return ready()
    if argv[:1] == ["build"] and len(argv) == 2:
        build(argv[1])
        return 0
    if argv[:1] == ["known"]:
        d = yardstick(new=True)
        print((d.mean() / d.std() * YEAR**0.5).round(2).to_string())
        return 0
    if argv[:1] == ["judge"] and len(argv) in (2, 4):
        d = judge(pd.read_csv(Path(argv[1]), index_col=0, parse_dates=True), int(argv[3]) if len(argv) == 4 else None)
        print(d.round(2).to_string())
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
