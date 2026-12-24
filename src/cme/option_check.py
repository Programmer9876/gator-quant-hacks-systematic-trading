"""
option_check.py -- is the option data any good, and does the simulation earn what real products earned?

    python -m src.cme options audit      # both questions, development years only, no strategy is judged here

1. The quotes themselves: how wide they are, whether calls and puts agree on the price of the fund (put-call parity ties both to
   the fund's close), and days that are copies of the day before.
2. The simulation against products that exist: writing at-the-money puts every month against the Cboe PutWrite index, writing calls
   on a fund against the listed covered-call funds. The indexes trade at noon on expiry day and the funds charge a fee, so we
   expect nearly the same path, not the same number.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.cme import engine
from src.cme.data import CME_DATA, OUT
from src.cme.option_data import SYMS, daily, load


def quotes(sym: str) -> dict:
    """Health figures of one fund's development file. Parity: price of the fund implied by call and put (nearest expiry of 20-45
    days, five strikes around the money), against its close."""
    c = load(CME_DATA / "options" / f"{sym}_dev")
    f, close, rate = c["first"], c["days"]["close"].to_numpy(), c["days"]["rate"].to_numpy()
    day = c["days"].index.to_numpy()
    off, wide, stale, empty, before = [], [], [], [], None
    for t in range(len(close)):
        s = slice(f[t], f[t + 1])
        if f[t] == f[t + 1]:
            empty.append(str(day[t])[:10])
            continue
        q = pd.DataFrame({k: c[k][s] for k in ("expiry", "strike", "put", "bid", "ask")})
        key = q["expiry"].to_numpy(np.int64) * 100_000_000 + q["strike"].to_numpy(np.int64) * 2 + q["put"].to_numpy(np.int64)
        price = q["bid"].to_numpy(np.int64) * 100_000_000 + q["ask"].to_numpy(np.int64)
        now = pd.Series(price, index=key)
        if before is not None:
            both = now.index.intersection(before.index)
            if len(both) > 50 and (share := float((now[both].to_numpy() == before[both].to_numpy()).mean())) > 0.35:
                stale.append(f"{str(day[t])[:10]} {share:.0%}")
        before = now
        left = (pd.to_datetime(q["expiry"].astype(str)) - pd.Timestamp(day[t])).dt.days
        near = left[(left >= 20) & (left <= 45)]
        if near.empty:
            continue
        x = q[left == near.min()].pivot(index="strike", columns="put", values=["bid", "ask"]).dropna() / 10_000
        x = x.iloc[np.argsort(np.abs(x.index / 1000 - close[t]))[:5]]
        if len(x) < 3:
            continue
        call, put = ((x["bid"][k] + x["ask"][k]) / 2 for k in (0, 1))
        off.append(float(np.median(call - put + x.index / 1000 * np.exp(-rate[t] * near.min() / 365)) / close[t] - 1))
        wide.append(float(np.median((x["ask"] - x["bid"]).to_numpy() / ((x["ask"] + x["bid"]) / 2).to_numpy())))
    return {"days": len(close), "quotes": len(c["bid"]), "no bid": float((c["bid"] == 0).mean()), "gap at the money": float(np.median(wide)),
            "parity off (median)": float(np.median(np.abs(off))), "parity off (worst 1%)": float(np.quantile(np.abs(off), 0.99)), "days without chain": empty, "copies of the day before": stale}


def total(sym: str, spec: str) -> pd.Series:
    """Daily total return (bill interest included) of one strategy in the engine."""
    out = OUT / "options" / f"check_{sym}"
    out.parent.mkdir(parents=True, exist_ok=True)
    engine.run("options", chain=CME_DATA / "options" / f"{sym}_dev", specs=f"x: {spec}", out=out)
    x = engine.read_series(f"{out}.csv")["x"]
    rate = daily("^IRX")["close"].reindex(x.index).ffill() / 100
    return (x + rate.shift() * x.index.to_series().diff().dt.days / 360).iloc[1:]


def real(ticker: str) -> pd.Series:
    d = daily(ticker)
    return ((d["close"] + d["dividend"]) / d["close"].shift() - 1).dropna()


PRODUCTS = [("SPY", "legs=-1P:atm dte=30 monthly", "^PUT", "Cboe PutWrite index"), ("SPY", "stock=1 legs=-1C:atm dte=30 monthly", "PBP", "fund on the BuyWrite index, fee 0.75%"),
            ("QQQ", "stock=1 legs=-1C:atm dte=30 monthly", "QYLD", "fund on the Nasdaq BuyWrite index, fee 0.60%")]


def products() -> pd.DataFrame:
    rows = []
    for sym, spec, ticker, what in PRODUCTS:
        a, b = np.log1p(total(sym, spec)), np.log1p(real(ticker))
        d = pd.concat([a, b], axis=1).loc[max(a.index[0], b.index[0]):min(a.index[-1], b.index[-1])].fillna(0.0)      # a day that one of them lacks is in its next move
        m = d.resample("ME").sum().iloc[1:-1]
        year = np.expm1(m.mean() * 12) * 100
        rows.append({"ours": f"{sym} {spec}", "against": f"{ticker} ({what})", "months": len(m), "correlation": m.corr().iloc[0, 1], "ours % a year": year.iloc[0], "real % a year": year.iloc[1]})
    return pd.DataFrame(rows)


def main() -> int:
    for s in SYMS:
        print(s, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in quotes(s).items()})
    p = products()
    print(p.round(3).to_string(index=False))
    return int(not (p["correlation"] > 0.9).all())
