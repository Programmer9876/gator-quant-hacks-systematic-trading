"""
paper.py -- a paper-trading account on the newest closes. No broker, no real money, no way to send an order anywhere.

    python -m src.cme.paper step                 # every morning (New York) before 13:00: settle, then write today's orders
    python -m src.cme.paper show                 # the account so far
    python -m src.cme.paper replay --days 60     # act day by day on old data and compare with the back-test (must be equal)
    ... --trader ridge                           # another trader; default is the council, the champion of the locked test
                                                 # (replay: the classic mix, because the council learns anew for every day)

Why this exists: a back-test can always be repaired afterwards. Orders that were written to a file with a time stamp BEFORE
the prices were known cannot. orders.csv is only ever appended to; every line says when it was made, up to which day data
existed, and the fingerprint of that data. Free closes are final only on the next morning, so that is when to run it: with
yesterday's close, for today's. A step after 13:00 is refused, because by then today's close is no longer the future.

One step, exactly like one day of the engine (cpp/cme_engine/src/sim.hpp):
  1. new sessions: yesterday's positions earn dollars per point x change of the close; if an older close came in late or was
     corrected, the difference is booked as well;
  2. the orders of the last step are filled at the close of the first session after them, if the market has a close that day
     (otherwise they lapse, and a line says so), and pay commission and half the spread; a roll pays two commissions and half a spread;
  3. the trader looks at everything up to the last close and writes the orders for the next session.
A day on which nobody runs `step` is a day without new orders, as in real life. A step counts completely or not at all: its
files are prepared in the folder step.tmp, and one renaming of that folder makes them valid. A real step looks at the newest
prices, so it opens the lock of the holdout years, but only after all of its windows have been run (or with --unlock).
To prove the dates of the orders to somebody else, commit a copy of orders.csv before the close (results/ is ignored by git).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.cme import engine
from src.cme.data import CME_DATA, FIELDS, FORWARD_END, OUT, build_panel, load_panel, save_panel
from src.cme.universe import CORE

ORDER_COLS = ["made_at", "data_until", "data_id", "sym", "have", "order", "low", "high", "forecast", "price"]
KNOWN_DAYS = 250        # so far back closes are compared with the ones known at the last step
CAPITAL = 5e6           # play money of a new account. Contracts are large (gold: $375,000 each in December 2026): with 1 million, whole
                        # contracts follow the strategy only loosely (correlation of the daily profit 0.83, with 5 million 0.98)


def era_cost(day: pd.Timestamp) -> float:
    """The engine's assumption on older, dearer markets (derived.cpp). 1 for every date a paper account will ever see."""
    return 3.0 if day < pd.Timestamp("1995-01-01") else 2.0 if day < pd.Timestamp("2005-01-01") else 1.0


def cut(p: dict, last_row: int) -> dict:
    """The panel as it was known at the close of a row."""
    return p | {"dates": p["dates"][:last_row + 1]} | {k: p[k][:last_row + 1] for k in FIELDS}


def data_id(p: dict) -> str:
    """Fingerprint of everything in the panel: days, markets, prices and costs."""
    h = hashlib.sha256(" ".join([*p["sym"], *p["dates"].strftime("%Y%m%d")]).encode())
    for k in (*FIELDS, "mult", "tick", "fee", "hs"):
        h.update(np.ascontiguousarray(p[k], "<f8").tobytes())
    return h.hexdigest()[:16]


def check_clock(data_until: pd.Timestamp, now: pd.Timestamp) -> None:
    """Orders made from the close of `data_until` are filled at the close of the next business day. Refuse to write them when
    that close is known already, or nearly."""
    from src.cme.yahoo import business_days
    days = business_days()
    fill = days[days.searchsorted(data_until, side="right")]
    now = now.tz_convert("America/New_York")
    if now.tz_localize(None) >= fill + pd.Timedelta(hours=13):
        raise RuntimeError(f"too late: the newest close is of {data_until.date()}, its orders were due before 13:00 New York time on {fill.date()}, "
                           f"and it is {now:%Y-%m-%d %H:%M} there. Run this in the morning, when the last close has arrived.")


_locks: set = set()                       # the lock files that this program holds


def _let_go() -> None:
    """In a helper process: its copy of the lock would live on when the program itself is killed, because the helpers of a killed program wait for ever."""
    while _locks:
        _locks.pop().close()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_let_go)


@contextmanager
def alone(folder: Path):
    """Only one program at a time may work in this folder. The system drops the lock when the program ends, however it ends."""
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "lock", "a") as f:
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RuntimeError(f"another program is working in {folder}") from None
        _locks.add(f)
        try:
            yield
        finally:
            _locks.discard(f)


class Account:
    """The files of one paper account: settings.json, positions.csv, the data of the last step (panel_now), and three files
    that only ever grow: orders.csv, days.csv and book.csv (contracts of every market after every close)."""

    def __init__(self, folder: Path, trader: str = "human_mix", capital: float = CAPITAL, vol: float = 0.10):
        self.dir = Path(folder)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.set = {"trader": trader, "capital": capital, "vol": vol, "last_day": None}      # of a new account: its first step stores them
        with alone(self.dir) if (self.dir / "step.done").is_dir() else nullcontext():
            self._load()

    def _load(self) -> None:
        """Read the settings. If a step was interrupted while its files were moved into their places, finish that first."""
        done = self.dir / "step.done"
        if done.is_dir():
            for f in sorted(done.iterdir()):
                os.replace(f, self.dir / f.name)
            done.rmdir()
        if (self.dir / "settings.json").is_file():
            self.set = json.loads((self.dir / "settings.json").read_text())

    def positions(self) -> dict[str, float]:
        f = self.dir / "positions.csv"
        return dict(pd.read_csv(f).itertuples(index=False, name=None)) if f.is_file() else {}

    def orders(self) -> pd.DataFrame:
        f = self.dir / "orders.csv"
        return pd.read_csv(f, dtype={"data_until": str}) if f.is_file() else pd.DataFrame(columns=ORDER_COLS)

    def days(self) -> pd.DataFrame:
        f = self.dir / "days.csv"
        return pd.read_csv(f, parse_dates=["date"]) if f.is_file() else pd.DataFrame(columns=["date", "gross", "cost", "net", "equity"])

    def book(self) -> pd.DataFrame:
        f = self.dir / "book.csv"
        return pd.read_csv(f, parse_dates=["date"]).set_index("date") if f.is_file() else pd.DataFrame()

    def check_files(self) -> None:
        """Do the files still belong together, as the last step left them? A lost, cut or edited file must stop the account: read as it is, a missing
        positions.csv would mean "nothing held" and a changed date in orders.csv "nothing ordered", and nobody would notice. Reads only."""
        def need(ok, what: str) -> None:
            if not ok:
                raise RuntimeError(f"the files in {self.dir} do not belong together: {what}. Nothing was changed; bring back the files of the last step")
        last, grown = self.set["last_day"], [self.dir / f for f in ("orders.csv", "days.csv", "book.csv")]
        if last is None:
            need(not any(f.is_file() for f in grown), "there are orders or days, but settings.json is missing or names no last day")
            return
        need(all(f.read_bytes().endswith(b"\n") for f in grown if f.is_file()), "a file ends in the middle of a line")
        old, o, d, b = load_panel(self.dir / "panel_now"), self.orders(), self.days(), self.book()
        need(str(old["dates"][-1].date()) == last, "panel_now is not of the last day")
        need(sorted(o.loc[o["data_until"] == last, "sym"]) == sorted(old["sym"]), f"orders.csv has not one order per market for {last}")
        have = self.positions()
        need(sorted(have) == sorted(old["sym"]), "positions.csv has not one line per market")
        held = np.array([have[s] for s in old["sym"]], float)
        if d.empty and b.empty and o["data_until"].nunique() == 1:                          # only the first step was made: nothing settled yet
            need((held == 0).all(), "contracts are held, but no day was settled")
            return
        need(len(d) and len(b) and d["date"].tolist() == b.index.tolist() and str(d["date"].iloc[-1].date()) == last, "days.csv and book.csv do not end on the last day")
        need(np.array_equal(b.iloc[-1][old["sym"]].to_numpy(float), held), "positions.csv and the last line of book.csv differ")
        need(np.allclose(d["equity"], self.set["capital"] + d["net"].cumsum(), rtol=0, atol=1e-6 * self.set["capital"]), "the equity in days.csv is not the capital plus all profits")

    # ------------------------------------------------------------------------------------------------ one step
    def check_history(self, p: dict) -> int:
        """Is this the data set the account was run on? A few corrected closes are normal (returns how many of the last 250
        days x markets changed), anything more would silently rewrite the past. Every market is looked at alone, over the days since its first changed
        close: a lost or wrong file spoils one market from some day on, and among all markets and days that is little. The supplier's files only ever
        grow, so a close that is gone is no correction (one is allowed: somebody may have taken out a wrong one)."""
        old = load_panel(self.dir / "panel_now")
        rows = p["dates"].get_indexer(old["dates"][-KNOWN_DAYS:])
        if old["sym"] != p["sym"] or rows[-1] < 0 or (rows < 0).mean() > 0.02:
            raise RuntimeError("other markets or other dates than before: this is not the data set the account was run on")
        a, b = old["price"][-KNOWN_DAYS:][rows >= 0], p["price"][rows[rows >= 0]]
        changed = np.abs(a - b) > 1e-6 * np.abs(a)
        if changed.mean() > 0.05:
            raise RuntimeError(f"{changed.mean():.0%} of the known closes changed: this is not the data set the account was run on")
        gone = (old["ok"][-KNOWN_DAYS:][rows >= 0] == 1) & (p["ok"][rows[rows >= 0]] != 1)
        real = changed & (old["ok"][-KNOWN_DAYS:][rows >= 0] == 1)                    # closes that came late only replace the price that stood in for them
        since = len(real) - np.argmax(real, axis=0)
        n = real.sum(axis=0)
        if (bad := (gone.sum(axis=0) > 1) | ((n > 3) & (n > 0.2 * since))).any():
            what = ", ".join(f"{p['sym'][j]} ({n[j]} changed, {gone[:, j].sum()} gone)" for j in np.flatnonzero(bad))
            raise RuntimeError(f"too many known closes changed or are gone in {what}: this is not the data set the account was run on. Nothing was changed; "
                               "look at the files of these markets (python -m src.cme.yahoo update brings lost closes back)")
        for k, what in (("mult", "dollars per point"), ("fee", "commission")):
            if not np.array_equal(old[k], p[k]):
                raise RuntimeError(f"other {what} than before in {', '.join(np.array(p['sym'])[old[k] != p[k]])}: this is not the data set the account was run on")
        return int(changed.sum())

    @staticmethod
    def jumps(p: dict, rows: np.ndarray) -> list[str]:
        """Changes on these rows of more than 12 usual ones (the median of the last 60 days, if there are 20) or more than a fifth of the price. They can be
        true, so the account believes them, but nobody should have to find a wrong price in the profits."""
        out = []
        for t in rows:
            before = np.abs(p["chg"][max(0, t - 60):t])
            quoted = p["ok"][max(0, t - 60):t] == 1
            for j in np.flatnonzero((p["ok"][t] == 1) & (p["chg"][t] != 0)):
                move, level = p["chg"][t, j], abs(p["price"][t, j] - p["chg"][t, j])
                usual = max(np.median(before[quoted[:, j], j]), 1e-3 * level) if quoted[:, j].sum() >= 20 else np.inf
                if abs(move) > min(12 * usual, 0.2 * level):
                    out.append(f"{p['sym'][j]} {move:+g} points to {p['price'][t, j]:g} on {p['dates'][t].date()}")
        return out

    def late_news(self, p: dict) -> tuple[float, float]:
        """Dollars by which gross profit and costs of the settled sessions would look different with today's knowledge: closes
        that were corrected, and rolls that showed only in the session after them."""
        old, book = load_panel(self.dir / "panel_now"), self.book().iloc[-KNOWN_DAYS - 1:]
        gross = cost = 0.0
        for k, b in enumerate(book.index):
            held = book.loc[b, p["sym"]].to_numpy(float)
            rolled = (p["roll"][p["dates"] == b].sum(axis=0) == 1).astype(float) - (old["roll"][old["dates"] == b].sum(axis=0) == 1)
            cost += float((rolled * np.abs(held) * self.roll_cost(p)).sum()) * era_cost(b)
            if k:
                a = book.index[k - 1]
                new = p["chg"][(p["dates"] > a) & (p["dates"] <= b)].sum(axis=0)
                was = old["chg"][(old["dates"] > a) & (old["dates"] <= b)].sum(axis=0)
                carried = book.loc[a, p["sym"]].to_numpy(float)
                gross += float((carried * p["mult"] * (new - was)).sum())
                # A whole session between a and b that was not known then: what was held at a went through its rolls.
                missed = p["roll"][(p["dates"] > a) & (p["dates"] < b)].sum(axis=0) - old["roll"][(old["dates"] > a) & (old["dates"] < b)].sum(axis=0)
                cost += float((missed * np.abs(carried) * self.roll_cost(p)).sum()) * era_cost(b)
        return gross, cost

    @staticmethod
    def roll_cost(p: dict) -> np.ndarray:
        """Dollars per contract for changing into the next one: two fees and one half-spread."""
        return 2 * p["fee"] + p["hs"] * p["mult"]

    def settle(self, p: dict) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
        """Work out all sessions after the last one we know: the new lines of days.csv and book.csv, and the contracts held now.
        Nothing is written."""
        self.check_files()
        fresh = self.set["last_day"] is None
        changed = 0 if fresh else self.check_history(p)
        if changed:
            print(f"note: {changed} closes of the last {KNOWN_DAYS} days were corrected since the last step")
        rows = [] if fresh else np.flatnonzero(p["dates"] > pd.Timestamp(self.set["last_day"]))
        for x in self.jumps(p, rows if len(rows) or not fresh else [len(p["dates"]) - 1]):
            print(f"WARNING: a very large move, {x}. The account believes it. Compare it with another source before you use these orders")
        held = np.array([self.positions().get(s, 0.0) for s in p["sym"]])
        o = self.orders()
        o = o[o["data_until"] == self.set["last_day"]].drop_duplicates("sym", keep="last").set_index("sym")["order"]
        pending = np.array([o.get(s, 0.0) for s in p["sym"]])
        equity = self.days()["equity"].iloc[-1] if len(self.days()) else self.set["capital"]
        late_gross, late_cost = self.late_news(p) if len(rows) else (0.0, 0.0)
        out, book = [], []
        for t in rows:
            gross = float((held * p["mult"] * p["chg"][t]).sum()) + late_gross
            fill = np.where(p["ok"][t] == 1, pending, 0.0)
            if (fill != pending).any():
                print(f"no close on {p['dates'][t].date()}, order lapsed: " + ", ".join(f"{pending[j]:+g} {p['sym'][j]}" for j in np.flatnonzero(fill != pending)))
            held = held + fill
            cost = float((np.abs(fill) * (p["fee"] + p["hs"] * p["mult"]) + (p["roll"][t] == 1) * np.abs(held) * self.roll_cost(p)).sum())
            cost = cost * era_cost(p["dates"][t]) + late_cost
            late_gross = late_cost = 0.0
            equity += gross - cost
            out.append([p["dates"][t].date(), gross, cost, gross - cost, equity])
            book.append([p["dates"][t].date(), *held])
            pending = np.zeros_like(pending)
        return pd.DataFrame(out, columns=["date", "gross", "cost", "net", "equity"]), pd.DataFrame(book, columns=["date", *p["sym"]]), held

    def decide(self, p: dict, held: np.ndarray, folder: Path, **options) -> pd.DataFrame:
        """Ask the engine what to do in the next session. Its files (data, positions, answer) go into `folder`."""
        save_panel(p, folder / "panel_now")
        pd.DataFrame({"sym": p["sym"], "contracts": held}).to_csv(folder / "positions.csv", index=False)
        engine.run("orders", panel=folder / "panel_now", trader=self.set["trader"], capital=self.set["capital"], vol=self.set["vol"],
                   positions=folder / "positions.csv", out=folder / "next.csv", **options)
        n = pd.read_csv(folder / "next.csv").rename(columns={"last_quote": "quote"})
        n["made_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        n["data_until"], n["data_id"] = str(p["dates"][-1].date()), data_id(p)
        return n

    def step(self, p: dict, now: pd.Timestamp | None = None, **options) -> pd.DataFrame | None:
        """Settle and decide. None when there is no new session since the last step. `now` = the clock; without it (replays)
        nobody checks whether the orders come in time."""
        started = time.monotonic()
        with alone(self.dir):
            self._load()
            fresh = self.set["last_day"] is None
            if now is not None and (fresh or p["dates"][-1] > pd.Timestamp(self.set["last_day"])):
                check_clock(p["dates"][-1], now)
            days, book, held = self.settle(p)
            if days.empty and not fresh:
                return None
            new = self.dir / "step.tmp"
            shutil.rmtree(new, ignore_errors=True)
            new.mkdir()
            n = self.decide(p, held, new, **options)
            if now is not None:                              # a slow trader may have thought until after the deadline
                check_clock(p["dates"][-1], now + pd.Timedelta(seconds=time.monotonic() - started))
            for name, x in (("days.csv", days), ("book.csv", book), ("orders.csv", n[ORDER_COLS])):
                old = (self.dir / name).read_bytes() if (self.dir / name).is_file() else b""
                if len(x):
                    (new / name).write_bytes(old + x.to_csv(header=not old, index=False, lineterminator="\n").encode())
            (new / "settings.json").write_text(json.dumps(self.set | {"last_day": n["data_until"].iloc[0]}, indent=1))
            for f in new.iterdir():                          # on the disk, not only on the way there
                with open(f, "rb+") as h:
                    os.fsync(h.fileno())
            os.replace(new, self.dir / "step.done")          # now the step counts; before this line nothing has happened
            self._load()
        return n


def newest_panel(base: Path | None = None, download: bool = True) -> dict:
    """Contract-level history (built once from the data of  python -m src.cme.data fetch) continued with the newest free closes,
    in the markets of the locked test's last window (elsewhere a free close is no good stand-in for the contract we hold)."""
    from src.cme import yahoo
    from src.cme.holdout import PLAN
    if base is None:
        base = CME_DATA / "panel_live"
        if not Path(f"{base}.bin").is_file():
            save_panel(build_panel(FORWARD_END, contracts=CORE), base)
    p = load_panel(Path(base))
    if download:
        try:
            print("downloaded:", ", ".join(f"{s} {k}" for s, k in yahoo.update().items()))
        except ConnectionError as e:
            print(f"no download ({e}); going on with the closes on disk")
    return yahoo.extend(p, syms=PLAN["yahoo_markets"])


def replay(p: dict, days: int, folder: Path, trader: str = "human_mix", capital: float = CAPITAL, **options) -> pd.DataFrame:
    """Run the account day by day over the last `days` sessions of a panel, each day seeing only its own past, and put the
    engine's back-test of the same days next to it. Both columns must agree to rounding."""
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"{folder} is not empty: a replay must start from nothing")
    a, T = Account(folder, trader, capital), len(p["dates"])
    for t in range(T - 1 - days, T):
        a.step(cut(p, t), **options)
    stem = folder / "panel_all"
    save_panel(p, stem)
    first = p["dates"][T - days].strftime("%Y%m%d")
    engine.run("league", panel=stem, agents=trader, out=folder / "bt", **options)
    if "," in trader:                    # a council: the arena writes its common forecast
        engine.run("arena", panel=stem, agents=trader, forecasts=folder / "bt", out=folder / "bt")
    engine.run("sim", "whole", "cost-buffer", panel=stem, capital=capital, own=0.5, buffer=0.2, out=folder / "bt_sim",
               forecast=f"{folder}/bt_{'council_equal' if ',' in trader else trader}.forecast", **{"from": first})
    b, d = engine.read_series(folder / "bt_sim.csv"), a.days().set_index("date")
    return pd.DataFrame({"paper": d["net"], "backtest": b["net"].reindex(d.index) * capital})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("cmd", choices=["step", "show", "replay"])
    ap.add_argument("--trader", default=None, help="an AI trader, a classic rule, several names with commas, or `council` (default; for replay human_mix)")
    ap.add_argument("--capital", type=float, default=None, help=f"only for a new account (default {CAPITAL:,.0f})")
    ap.add_argument("--base", default=None, help="saved panel without suffix (default data/cme/panel_live)")
    ap.add_argument("--account", default=None, help="folder of the account (default results/cme/paper/<trader>)")
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--offline", action="store_true", help="do not download, use the closes on disk")
    ap.add_argument("--unlock", action="store_true", help="step although the holdout has not been run: its years are then no holdout any more")
    a = ap.parse_args(argv)
    from src.cme.holdout import PLAN
    name = a.trader or ("human_mix" if a.cmd == "replay" else "council")
    folder = Path(a.account) if a.account else OUT / "paper" / name
    a.trader = ",".join(PLAN["council"]) if name == "council" else name
    if a.cmd == "replay":
        from src.cme.holdout import guard
        base = Path(a.base) if a.base else CME_DATA / "panel_dev"
        guard(base)
        x = replay(load_panel(base), a.days, Path(str(folder) + "_replay"), a.trader, a.capital or CAPITAL)
        print(x.round(2).tail(10).to_string())
        gap = float((x["paper"] - x["backtest"]).abs().max())
        print(f"{len(x)} days, largest difference between paper account and back-test: {gap:.6f} dollars")
        return int(not gap < 0.01)
    acc = Account(folder, a.trader, a.capital or CAPITAL)
    if acc.set["trader"] != a.trader or a.capital not in (None, acc.set["capital"]):
        ap.error(f"this account belongs to {acc.set['trader']} and started with {acc.set['capital']:,.0f}: a change needs a new account (--account FOLDER)")
    if a.cmd == "step":
        from src.cme import holdout
        if shown := holdout.still_locked():
            if not a.unlock:
                ap.error(f"the holdout years are still locked ({', '.join(shown)}): run  python -m src.cme.holdout run {shown[0]}  first, or give them up with --unlock")
            holdout.give_up("paper account")
        os.environ["CME_HOLDOUT"] = "1"
        n = acc.step(newest_panel(a.base, not a.offline), pd.Timestamp.now(tz="UTC"))
        if n is None:
            print("no new session since the last step")
        else:
            todo = n[n["order"] != 0]
            print(f"orders for the session after {n['data_until'].iloc[0]} ({len(todo)}):")
            print(todo[["sym", "have", "order", "low", "high", "price"]].to_string(index=False) if len(todo) else "nothing to do")
    d = acc.days()
    if len(d):
        r = d["net"] / acc.set["capital"]
        print(f"{acc.set['trader']}: {len(d)} sessions since {d['date'].iloc[0].date()}, equity {d['equity'].iloc[-1]:,.0f}, "
              f"costs {d['cost'].sum():,.0f}, last day {d['net'].iloc[-1]:+,.0f}" + (f", Sharpe {r.mean() / r.std() * 252 ** 0.5:.2f}" if len(d) > 20 else ""))
    else:
        print(f"{acc.set['trader']}: {'orders written, ' if acc.set['last_day'] else ''}no session settled yet")
    return 0


if __name__ == "__main__":
    sys.exit(main())
