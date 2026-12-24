"""
alpha_lab.py -- one yardstick for every new idea: does it survive costs, is it really new, and could it be luck?

    python -m src.cme.alpha_lab ready                       # which data are on this computer, and how to get what is missing
    python -m src.cme.alpha_lab known                       # daily returns of what is known already -> results/cme/alpha/known.csv
    python -m src.cme.alpha_lab judge FILE.csv [--tried N]  # FILE: first column date, then daily net returns, one column per variant

THE RULES OF THE LAB (written before the first idea was tested; they are the same for every topic)
 1. Development years only. Daily data up to 2018-12-31 (fund options from 2008, VIX futures from 2007), intraday futures prices of
    pysystemtrade 2014 to 2018, hourly Yahoo bars up to 2025-10-31. Everything later stays locked until ONE final test of all topics
    together. Nobody sets CME_HOLDOUT, and nobody looks at a chart or a number of the locked years "just to check".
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
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.cme.data import CME_DATA, DEV_END, OUT, _guard, load_panel

FOLDER = OUT / "alpha"
KNOWN = ["stocks", "bonds", "trend", "carry", "put_selling"]
YEAR = 252
guard = _guard              # refuses a later end date unless the locked years were opened on purpose


# ------------------------------------------------------------------------------------------------ what is known already
def target_volatility(r: pd.Series, vol: float = 0.10, span: int = 63) -> pd.Series:
    """Scales a daily profit series to a volatility, with the volatility known two days before."""
    return r / (r**2).ewm(span=span, min_periods=40).mean().shift(2) ** 0.5 * vol / YEAR**0.5


def known(end: str = DEV_END) -> pd.DataFrame:
    """Daily returns of long stocks, long ten-year notes, the classic trend and carry mixes, and selling at-the-money puts on the S&P (Cboe
    PutWrite index above bills, from 1996), each at about 10% volatility a year."""
    guard(end)
    from src.cme import engine
    from src.cme.option_data import daily
    stem = CME_DATA / ("cross_dev" if end == DEV_END else f"cross_{end}")
    FOLDER.mkdir(parents=True, exist_ok=True)
    out = FOLDER / f"known_{end}"
    subprocess.run([str(engine.binary()), "rules", "--panel", str(stem), "--rules", "combo_trend,combo_carry", "--from", "19900101", "--split", "20050101", "--out", str(out)],
                   check=True, stdout=subprocess.DEVNULL)
    r = pd.read_csv(f"{out}_net.csv", index_col=0)
    r.index = pd.to_datetime(r.index.astype(str))
    p = load_panel(stem)
    for name, sym in (("stocks", "ES"), ("bonds", "ZN")):
        j = p["sym"].index(sym)
        r[name] = target_volatility(pd.Series(p["chg"][:, j], index=p["dates"])).reindex(r.index)
    put = daily("^PUT")["close"].loc[:end].pct_change() - daily("^IRX")["close"].loc[:end].ffill() / 100 / YEAR
    r["put_selling"] = target_volatility(put.dropna()).reindex(r.index)
    return r.rename(columns={"combo_trend": "trend", "combo_carry": "carry"})[KNOWN].fillna(0.0)


# ------------------------------------------------------------------------------------------------ the verdict
def regression(y: np.ndarray, X: np.ndarray, lags: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Least squares with a constant; standard errors that allow for changing volatility and memory (Newey, West). -> b, error, rest"""
    X = np.column_stack([np.ones(len(y)), X])
    inv = np.linalg.pinv(X.T @ X)
    b = inv @ X.T @ y
    e = y - X @ b
    g = X * e[:, None]
    s = g.T @ g
    for k in range(1, lags + 1):
        c = g[k:].T @ g[:-k]
        s += (1 - k / (lags + 1)) * (c + c.T)
    return b, np.sqrt(np.maximum(np.diag(inv @ s @ inv), 0)), e


def luck(x: pd.DataFrame, draws: int = 2000, block: int = 20, seed: int = 7) -> pd.Series:
    """Chance that the best of all these columns would look this good if none earned anything (step-down, days drawn in blocks)."""
    x = x.loc[:, x.std() > 0]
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
        best[i] = (w @ val / np.maximum(w @ mask, 1) - mean) / (sd / n**0.5)
    t = mean / (sd / n**0.5)
    order, p, last = np.argsort(-t), np.empty(len(t)), 0.0
    for k, j in enumerate(order):
        last = max(last, (1 + (best[:, order[k:]].max(1) >= t[j]).sum()) / (draws + 1))
        p[j] = last
    return pd.Series(p, index=x.columns)


def judge(returns: pd.DataFrame, tried: int | None = None, base: pd.DataFrame | None = None) -> pd.DataFrame:
    """One line per variant. alpha = what stocks, bonds, trend, carry and put selling do not explain, as a Sharpe ratio; t1 and t2 = its
    t-value in the first and second half of the variant's own life; p_luck = chance of luck among all columns (and at least `tried`)."""
    if base is None:
        f = FOLDER / f"known_{DEV_END}.csv"
        base = pd.read_csv(f, index_col=0, parse_dates=True) if f.is_file() else known()
    rows, rest = [], {}
    for name in returns:
        y = returns[name]
        y = y[y.fillna(0).ne(0).cumsum() > 0].fillna(0.0)
        y = y[y.index.isin(base.index)]
        if len(y) < 250 or y.std() == 0:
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
                     "drawdown": (eq.cummax() - eq).max(), "skew": y.skew(), "alpha": b[0] / e.std() * YEAR**0.5, "t": b[0] / se[0], "t1": ts[0], "t2": ts[1],
                     **{k: c * X[k].std() / y.std() for k, c in zip(X.columns, b[1:])}})
    d = pd.DataFrame(rows).set_index("variant")
    p = luck(pd.DataFrame(rest))
    if tried and tried > len(d):                     # more was tried than is shown: as if the best of `tried` independent ones
        p = 1 - (1 - p) ** (tried / len(d))
    return d.assign(p_luck=p).sort_values("t", ascending=False)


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
             ("newer futures prices (github.com/bug-or-feature/pst-csv-data; $CME_NEW_DIR), not needed for development", there(newer_dir), "python -m src.cme data fetch"),
             ("the C++ engine", engine.binary() is not None, "bash cpp/cme_engine/build.sh"),
             ("panel of 43 futures", (CME_DATA / "panel_dev.bin").is_file(), "python -m src.cme data build"),
             ("the same with VIX futures and gauges", (CME_DATA / "cross_dev.bin").is_file(), "python -m src.cme.cross_data build"),
             ("option files of SPY, QQQ and IWM", all((CME_DATA / "options" / f"{s}_dev.bin").is_file() for s in ("SPY", "QQQ", "IWM")), "python -m src.cme options build"),
             ("returns of what is known", (FOLDER / f"known_{DEV_END}.csv").is_file(), "python -m src.cme.alpha_lab known")]
    for text, ok, how in steps:
        print(f"{'ok     ' if ok else 'MISSING'} {text}{'' if ok else '   ->  ' + how}")
    return 0 if all(ok for text, ok, _ in steps if "not needed" not in text) else 1


def main(argv: list[str]) -> int:
    if argv[:1] == ["ready"]:
        return ready()
    if argv[:1] == ["known"]:
        d = known()
        d.to_csv(FOLDER / f"known_{DEV_END}.csv")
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
