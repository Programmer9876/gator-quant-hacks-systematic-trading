"""
crypto.py -- the bitcoin future of the CME: against the coin itself, by its own trend, and after weekends.

    python -m src.cme.alpha.crypto audit      # the quotes: days, size of the gap, changes of the month
    python -m src.cme.alpha.crypto            # the list below on the development years -> results/cme/alpha/crypto.csv

THE TRADE. Many people want more bitcoin than they have money for. They buy futures, and pay for it: the future costs more than the coin, and
the gap (the "basis") is gone at expiry. Who owns the coin and sells the future earns the gap without caring where the price goes. The hedge
funds that did it were paid for real nuisances: the short future needs cash whenever the price rises, coins must be kept safe, exchanges
fail, and the gap can widen first.

ONE MOMENT. The public futures file has hourly bars, the coin has a price for every minute since 2012 (Bitstamp, github.com/ff137/
bitstamp-btcusd-minute-data). Matching the hourly moves of the two up to 2021 showed how to read the stamps: New York time plus five hours,
at the START of the bar; from May to August 2021 at its END. `bars` finds that out by itself, from the last sixty bars. So both prices are of the
same minute, and the day's row is the last fresh one between 13:00 and 16:00 in New York, when the stock market closes. The rows stamped 23:00 are
daily closes, often of the day before, and are not used (except on Sundays, when they are real bars).

THE MONTH HELD is the one named in the file; twice in 2021 it kept a month after its expiry (those rows are cut). When it changes, the new
month's price at that moment = the old one's x the usual distance of the two in the last five days, taken from hours in which both had a new
price (the later month is quiet, and its last price often old).

MONEY. Half of the equity buys coins, the same number of coins is sold as futures, the other half stays in bills as margin (the exchange asked
for 35-50%). Back to half at every change of the month, and when the coins are worth more than 70%. Results are above the bill rate. Costs
per side: coin 0.10%, and 0.50% a year for keeping it; future: half a spread and the commission of universe.py.

YEARS. The futures are young, so the usual development years (up to 2018) are too few. For this file alone: development 2017-12-22 .. 2021-12-31,
locked 2022-01-01 .. 2025-09-22 (CME_HOLDOUT=1). Nothing about crypto had been computed in this project before this list was written. But the
story of these years is public knowledge (a huge gap in early 2021, the failures of 2022), so even the locked years are no blind test. Ether has
only ten months of futures before 2022: left out.

THE LIST (settings and signs written before any result was seen)
  basis                    long coin, short future, always.
  basis_rich               only while the gap pays: start when it is more than 5% a year above bills, stop when less than 1% above.
  trend_20 .. trend_250    future long after a rise over n days, short after a fall (signal from the coin, whose history starts in 2012).
  trend_mix                the average of the four; trend_long = the same, but never short.
  crowd                    a gap far above its own usual level means crowded buyers: against them (Schmeling, Schrimpf, Todorov 2023).
  weekend                  the future does not trade from Friday to Sunday evening. A gap of more than 1% is "filled": against it until Monday.
  hold                     long at constant risk, the yardstick.
Trend, crowd, weekend and hold are sized to 10% volatility a year by what was known the day before.

RESULT (development years, after costs). Nothing passes the bar of the alpha lab (t-value of 2.5 beyond what anybody could have had). The basis earned
nothing: 2 to 4% a year before costs once the gap had come up in 2020, losses in 2019 while it was coming up, and the monthly change of
contracts eats the rest (Sharpe -0.1; 0.1 while it pays). Trend had a Sharpe of 0.9 (t 1.8 at best), about as much as simply holding at
constant risk (0.8). Going against crowds lost, weekends gave nothing. The locked years stay closed: there is nothing to test in them.
REPEATED only in part: the price files that the repaired code was run on end in 2018, so 237 days of the future are left, far too few for any verdict, and the
numbers above are those of the first run. On these days the look-ahead test, which now sees the positions, found nothing at the ends 2018-05-18, 2018-08-17
and 2018-11-16 (at 2018-12-14 the junk did not reach trend_long). Bill rates or stock prices that end long before the future now raise an error.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.cme import alpha_lab as lab
from src.cme.data import CME_DATA, pst_dir
from src.cme.option_data import daily

DEV, LAST = "2021-12-31", "2025-09-22"
YEAR = 252
HALF, FEE = 2.5, 2.40           # half a tick and the commission, dollars a coin
EARLY = ((2020, 4.0), (2021, 2.0), (9999, 1.0))     # spreads were wider at first: half a tick x this before that year (an assumption)
COIN_COST, KEEPING = 0.0010, 0.0050
SHARE, MOST = 0.5, 0.7          # of the equity in coins at a reset; more than MOST: reset
MINUTE = pd.Timedelta(minutes=1)


def guard(end: str) -> None:
    if pd.Timestamp(end) > pd.Timestamp(DEV) and os.environ.get("CME_HOLDOUT") != "1":
        raise PermissionError(f"crypto after {DEV} is locked")
    if pd.Timestamp(end) > pd.Timestamp(DEV):
        lab.guard(end)                                          # its own development years go further; after them the lock of all new strategies counts


# ------------------------------------------------------------------------------------------------ prices of one moment
def coin(end: str = DEV) -> tuple[pd.Timestamp, np.ndarray]:
    """The first minute (UTC) and the price at the end of every minute since then, up to the evening of `end`."""
    guard(end)
    f = CME_DATA / f"coin_{end}.npz"
    if not f.is_file():
        folder = Path(os.environ.get("CME_COIN_DIR", "/workspace/ff137/bitstamp-btcusd-minute-data")) / "data"
        stop, parts = pd.Timestamp(end).timestamp() + 86400, []
        for name in ("historical/btcusd_bitstamp_1min_2012-2025.csv.gz", "updates/btcusd_bitstamp_1min_latest.csv"):
            for part in pd.read_csv(folder / name, usecols=["timestamp", "close"], chunksize=1_000_000):
                parts.append(part[part["timestamp"] < stop])
                if len(parts[-1]) < len(part):
                    break
        d = pd.concat(parts).drop_duplicates("timestamp")
        t = d["timestamp"].to_numpy(np.int64)
        if not (np.diff(t) == 60).all():
            raise ValueError("the coin's minutes have holes")
        np.savez(f, first=t[0], close=d["close"].to_numpy(np.float32))
    z = np.load(f)
    return pd.Timestamp(int(z["first"]), unit="s"), z["close"].astype(float)


def pick(first: pd.Timestamp, close: np.ndarray, at: pd.DatetimeIndex) -> np.ndarray:
    """The coin's price at these moments (UTC): the close of the minute that ends there."""
    i = ((at - first) // MINUTE).to_numpy() - 1
    ok = (i >= 0) & (i < len(close))
    return np.where(ok, close[np.where(ok, i, 0)], np.nan)


def expiry(contract: float) -> pd.Timestamp:
    """Last Friday of the contract's month."""
    last = pd.Timestamp(year=int(contract) // 10000, month=int(contract) // 100 % 100, day=1) + pd.offsets.MonthEnd(0)
    return last - pd.Timedelta(days=(last.weekday() - 4) % 7)


def bars(end: str = DEV) -> pd.DataFrame:
    """The hourly bars with a new price: at = moment of the price (UTC), ny = the same in New York, the month held (month, near), the one after it
    (month2, later; missing if its price is old) and the coin's price in the same minute."""
    guard(end)
    x = pd.read_csv(pst_dir() / "multiple_prices_csv" / "BITCOIN.csv", parse_dates=["DATETIME"], index_col=0)
    x = x[(x.index < pd.Timestamp(end) + pd.Timedelta(days=1)) & x["PRICE"].notna()]
    x = x[~x.index.duplicated(keep="last") & ((x.index.hour != 23) | (x.index.weekday == 6))]
    x = x[x.index < x["PRICE_CONTRACT"].map({c: expiry(c) + pd.Timedelta(hours=16) for c in x["PRICE_CONTRACT"].unique()})]
    x = pd.DataFrame({"month": x["PRICE_CONTRACT"], "near": x["PRICE"], "month2": x["CARRY_CONTRACT"], "later": x["CARRY"]})
    begin = (x.index - pd.Timedelta(hours=5)).tz_localize("America/New_York", ambiguous=np.ones(len(x), bool), nonexistent="shift_forward").tz_convert("UTC").tz_localize(None)
    first, close = coin(end)
    held = x["month"].eq(x["month"].shift())
    new = x["near"].ne(x["near"].shift()) | ~held
    pair = held & new & (x.index.to_series().diff() == pd.Timedelta(hours=1))             # two bars in a row
    move, miss = np.log(x["near"]).diff(), {}
    for wait in (0, 60):
        c = pd.Series(np.log(pick(first, close, begin + wait * MINUTE)), x.index)
        miss[wait] = (c.diff() - move).abs().where(pair).rolling(60, min_periods=10).median()
    at = begin + np.where(miss[0] < miss[60], 0, 60) * MINUTE
    old = x["later"].eq(x["later"].shift()) & x["month2"].eq(x["month2"].shift())
    x = x.assign(at=at, ny=at.tz_localize("UTC").tz_convert("America/New_York").tz_localize(None), coin=pick(first, close, at), later=x["later"].mask(old))
    q = ["near", "later", "coin"]
    x[q] = lab._spoil(x[q].set_axis(x["ny"].dt.normalize()), 0.05).to_numpy()          # junk of a peek test: from the first day after its date
    return x[new & x["coin"].notna()]


def distance(x: pd.DataFrame, old: float, new: float) -> float:
    """log(new month / old month) at the change: the median of the last five days in which both had a new price."""
    q = x[(x["month"] == old) & (x["month2"] == new) & x["later"].notna()]
    q = q[q["at"] > x.loc[x["month"] == old, "at"].iloc[-1] - pd.Timedelta(days=5)]
    return float(np.log(q["later"] / q["near"]).median()) if len(q) else np.nan


def table(end: str = DEV, x: pd.DataFrame | None = None) -> pd.DataFrame:
    """A row per working day in New York: coin; fut = the future held; back = the price of the SAME future one row before; change = 1 if another month
    is held from this row on; left = days to its expiry; gap = its distance from the coin, a year; bill = bill rate."""
    x = bars(end) if x is None else x
    clock = x["ny"].dt.hour * 60 + x["ny"].dt.minute
    q = x[(clock >= 13 * 60) & (clock <= 16 * 60) & (x["ny"].dt.weekday < 5)]
    d = q.groupby(q["ny"].dt.normalize())[["near", "coin", "month"]].last().rename(columns={"near": "fut"})
    d.index.name = "date"
    last = d["month"].shift()
    d["back"] = d["fut"].shift()
    for day in d.index[(d["month"] != last) & last.notna()]:
        d.loc[day, "back"] *= np.exp(distance(x, last[day], d.loc[day, "month"]))
    d["change"] = (d["month"].shift(-1) != d["month"]).astype(float)
    d.iloc[-1, d.columns.get_loc("change")] = 0.0
    d["left"] = [(expiry(c) - day).days for c, day in zip(d["month"], d.index)]
    d["gap"] = np.log(d["fut"] / d["coin"]) * 365 / d["left"].clip(lower=7)
    bill = daily("^IRX", end=DEV)["close"].loc[:end] / 100
    if len(d) and bill.index[-1] < d.index[-1] - pd.Timedelta(days=10):          # a file cut at the other topics' lock would freeze the bill rate for years
        raise ValueError(f"the bill rate ends on {bill.index[-1].date()}, the bitcoin future on {d.index[-1].date()}: ^IRX is needed up to {end}")
    d["bill"] = bill.reindex(d.index.union(bill.index)).ffill().reindex(d.index)
    return d


def side(days: pd.DatetimeIndex) -> np.ndarray:
    """Dollars per coin and side of a future."""
    years = days.year.to_numpy()
    return HALF * np.select([years < y for y, _ in EARLY], [f for _, f in EARLY]) + FEE


# ------------------------------------------------------------------------------------------------ coin against future
def basis(d: pd.DataFrame, start: float = -np.inf, stop: float = -np.inf, lag: int = 1) -> pd.DataFrame:
    """Daily net, gross and cost of long coin, short future, above the bill rate. The gap over bills of `lag` rows before decides: on above
    `start`, off below `stop`. Where the price of the new month at the change is unknown, the trade is closed and opened again."""
    cost, lag = lab._stress["cost"], lag + lab._stress["delay"]
    lab._note((d["gap"] - d["bill"]).to_frame("decides"))                       # for the peek test, as in ride and weekend
    spot, fut, back, change, bill = (d[c].to_numpy(float) for c in ("coin", "fut", "back", "change", "bill"))
    extra, fee = (d["gap"] - d["bill"]).shift(lag).to_numpy(), side(d.index)
    nights = np.r_[0, np.diff(d.index.to_numpy()).astype("timedelta64[D]").astype(int)]
    out, equity, n, on = np.zeros((len(d), 2)), 1.0, 0.0, False                 # n = coins held, and sold as futures
    for t in range(len(d)):
        gain = n * ((spot[t] - spot[t - 1]) - (fut[t] - back[t]) - spot[t - 1] * nights[t] * (bill[t - 1] / 360 + KEEPING / 365)) if n and np.isfinite(back[t]) else 0.0
        on = bool(extra[t] > (stop if on else start))                           # missing = off
        worth = equity + gain
        reset = not n or change[t] or n * spot[t] > MOST * worth
        goal = (SHARE * worth / spot[t] if reset else n) if on else 0.0
        trades = n + goal if change[t] else abs(goal - n)                       # a new month: the old futures are bought back, new ones sold
        paid = cost * (abs(goal - n) * spot[t] * COIN_COST + trades * fee[t])
        out[t] = gain / equity, paid / equity
        equity, n = worth - paid, goal
        if equity <= 0:
            break
    r = pd.DataFrame(out, d.index, ["gross", "cost"])
    return r.assign(net=r["gross"] - r["cost"])[["net", "gross", "cost"]]


# ------------------------------------------------------------------------------------------------ the future alone
def risk(d: pd.DataFrame) -> pd.Series:
    """Volatility of a day, known at its close: that of the last 63 rows or of the whole life so far, whichever is larger."""
    q = np.log(d["fut"] / d["back"]) ** 2
    return np.sqrt(np.maximum(q.ewm(span=63, min_periods=40).mean(), q.expanding(40).mean()))


def ride(units: pd.Series, d: pd.DataFrame, lag: int = 1) -> pd.DataFrame:
    """units: +1 = long at 10% volatility a year, known at the close of its row, traded `lag` rows later."""
    cost, lag = lab._stress["cost"], lag + lab._stress["delay"]
    r = (d["fut"] / d["back"] - 1).fillna(0.0)
    lab._note((units.reindex(d.index) / risk(d)).to_frame("size"))
    w = (units.reindex(d.index) * 0.10 / YEAR**0.5 / risk(d)).shift(lag).fillna(0.0)
    paid = cost * side(d.index) / d["fut"] * np.where(d["change"] > 0, w.abs() + w.shift().fillna(0.0).abs(), (w - w.shift().fillna(0.0)).abs())
    gross = w.shift().fillna(0.0) * r
    return pd.DataFrame({"net": gross - paid, "gross": gross, "cost": paid})


def weekend(x: pd.DataFrame, d: pd.DataFrame, least: float = 0.01) -> pd.DataFrame:
    """Against the gap between Friday's last and Sunday's first bar, traded at the next bar (later with stressed()), closed at Monday's row."""
    vol, out, bets = risk(d), pd.DataFrame(0.0, d.index, ["net", "gross", "cost"]), {}
    for sunday in x["ny"][x["ny"].dt.weekday == 6].dt.normalize().unique():
        monday, week = sunday + pd.Timedelta(days=1), x[(x["ny"] > sunday - pd.Timedelta(days=2)) & (x["ny"] < sunday + pd.Timedelta(days=2))]
        before, after = week[week["ny"] < sunday], week[week["ny"] >= sunday]
        known = vol[vol.index < sunday].dropna()
        after = after[after["ny"] < monday + pd.Timedelta(hours=9)]
        if monday not in d.index or before.empty or len(after) < 2 + lab._stress["delay"] or known.empty or after["ny"].iloc[0] >= monday:
            continue
        first, entry = after.iloc[0], after.iloc[1 + lab._stress["delay"]]
        if len({before["month"].iloc[-1], first["month"], entry["month"], d.loc[monday, "month"]}) > 1:
            continue
        gap = np.log(first["near"] / before["near"].iloc[-1])
        if abs(gap) > least:
            w = bets[sunday] = -np.sign(gap) * 0.10 / YEAR**0.5 / known.iloc[-1]
            out.loc[monday, "gross"] = w * (d.loc[monday, "fut"] / entry["near"] - 1)
            out.loc[monday, "cost"] = lab._stress["cost"] * 2 * abs(w) * side(pd.DatetimeIndex([monday]))[0] / entry["near"]
    lab._note(pd.DataFrame({"weekend": list(bets.values())}, pd.DatetimeIndex(list(bets)), dtype=float))
    return out.assign(net=out["gross"] - out["cost"])


def signals(d: pd.DataFrame, end: str) -> dict[str, pd.Series]:
    """Units of risk, known at the close of their row. The coin's history: its price at 16:00 in New York on every day since 2012."""
    first, close = coin(end)
    days = pd.date_range("2012-01-02", d.index[-1])
    at = (days + pd.Timedelta(hours=16)).tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)
    s = lab._spoil(pd.DataFrame({"coin": pick(first, close, at)}, days), 0.05)["coin"]
    view = {n: np.sign(s / s.shift(n) - 1).reindex(d.index) for n in (20, 60, 120, 250)}
    mix, g = sum(view.values()) / 4, d["gap"]
    crowd = -((g - g.rolling(250, min_periods=60).mean()) / g.rolling(250, min_periods=60).std()).clip(-2, 2)
    return {**{f"trend_{n}": v for n, v in view.items()}, "trend_mix": mix, "trend_long": mix.clip(lower=0), "crowd": crowd, "hold": pd.Series(1.0, d.index)}


def run(end: str = DEV, part: str = "net") -> pd.DataFrame:
    x = bars(end)
    d = table(end, x)
    out = {"basis": basis(d), "basis_rich": basis(d, 0.05, 0.01), "weekend": weekend(x, d), **{k: ride(u, d) for k, u in signals(d, end).items()}}
    return pd.DataFrame({k: v[part] for k, v in out.items()}).fillna(0.0)


# ------------------------------------------------------------------------------------------------ the verdict
def benchmarks(end: str = DEV) -> pd.DataFrame:
    """What anybody could have had: the coin at constant risk, and the American stock market."""
    d = table(end)
    spy = daily("SPY", end=DEV).loc[:end]
    if spy.index[-1] < d.index[-1] - pd.Timedelta(days=10):
        raise ValueError(f"SPY ends on {spy.index[-1].date()}, the bitcoin future on {d.index[-1].date()}: it is needed up to {end}")
    r = ((spy["close"] + spy["dividend"]) / spy["close"].shift()).cumprod()
    r = r.reindex(d.index.union(r.index)).ffill().reindex(d.index).pct_change().fillna(0.0)
    return pd.DataFrame({"coin": ride(pd.Series(1.0, d.index), d)["gross"], "stocks": r})


def audit(end: str = DEV) -> None:
    x = bars(end)
    d = table(end, x)
    print(f"{len(x)} bars with a new price, {len(d)} days, {d.index[0].date()} .. {d.index[-1].date()}; {int((d['month'] != d['month'].shift()).sum()) - 1} changes of the month, "
          f"new month's price unknown at {[str(t.date()) for t in d.index[1:][d['back'].iloc[1:].isna()]]}")
    g = d["gap"].groupby(d.index.year)
    wait = ((x["ny"] - (x.index - pd.Timedelta(hours=5))) // MINUTE).groupby(x["ny"].dt.year).mean()
    print(pd.DataFrame({"days": g.size(), "gap_low": g.quantile(0.05), "gap_middle": g.median(), "gap_high": g.quantile(0.95), "days_left": d["left"].groupby(d.index.year).median(),
                        "longest_hole": d.index.to_series().diff().dt.days.groupby(d.index.year).max(), "price_minutes_after_stamp": wait}).round(3).to_string())
    h = ((np.log(d["fut"] / d["back"]) - np.log(d["coin"]).diff()) * 1e4).dropna()
    print("the future's day against the coin's, 1/100 per cent: middle", round(h.median(), 1), " usual size", round(h.abs().median(), 1), " largest:",
          h.round(0).sort_values(key=abs, ascending=False).head(8).rename(lambda t: str(t.date())).to_dict())


def main(argv: list[str]) -> int:
    if argv == ["audit"]:
        audit()
        return 0
    if argv:
        print(__doc__)
        return 2
    r = run()
    lab.FOLDER.mkdir(parents=True, exist_ok=True)
    r.to_csv(lab.FOLDER / "crypto.csv")
    d = lab.judge(r, base=benchmarks())
    with lab.stressed(cost=2.0):
        d["dear"] = run().agg(lambda x: x.mean() / x.std() * YEAR**0.5)
    with lab.stressed(delay=1):
        d["late"] = run().agg(lambda x: x.mean() / x.std() * YEAR**0.5)
    print(d.assign(year=r.mean() * YEAR).round(2).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
