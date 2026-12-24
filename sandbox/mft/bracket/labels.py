"""
labels.py -- 1:1 bracket labels for the v2 entries (D61 job 1).

QUESTION: when the v2 strategy opens a position, which is touched FIRST: +d (target) or -d (stop)?
Nothing here decides what to trade; it only labels every entry with what a symmetric bracket would have done.

Run (project root):   python sandbox/mft/bracket/labels.py                 # dev 2018-05..2024-12 -> labels.parquet
                      python sandbox/mft/bracket/labels.py --period test2025   # one-time description of 2025-26
Test:                 python -m pytest -q tests/test_mft_bracket.py

ENTRIES (hedged C3 events, sources A, B_live, C20, weekly; one row per event x stock)
  decision minute = the first of 10:00, 10:30 ... 15:30 ET (12:30 on 13:00 early closes) at or after info_ts
                    (src.mft.backtest.decision_minutes; a signal public in the evening trades at 10:00 next session)
  entry bar       = the first 1-minute bar at or after the decision minute, at most 5 minutes later (the backtest's fill rule,
                    MAX_FILL_WAIT); entry price = that bar's CLOSE. No bar -> no entry.
  side            = the C3 `direction` of that stock (long MGM/WYNN, short RRR/BYD when the sleeve weight is positive; reversed
                    when negative; the same numbers src.bot.inventory uses).
  skipped         = kill switch active for the stock at the decision minute (src.mft.kill_switch, the only mask the v2 backtest
                    applies; the v1 COVID policy rule D48 is already inside the C3 table: skipped signals are simply absent),
                    sigma not available (fewer than 30 past daily returns), horizon beyond the sample end.
  The SCAN starts at the bar AFTER the entry bar (the entry bar's high/low happened before the fill at its close).

BRACKET
  sigma_h = std (ddof 1) of the last 60 daily close-to-close log returns ending at the PRIOR close (min 30) x sqrt(H)
  d = k x sigma_h, k in {0.5, 1, 1.5};  target = entry x (1 + side d), stop = entry x (1 - side d)   (a 1:1 payoff)
  H = '3s' (3 sessions: the entry session counts as session 1, as in the v1 plans) or 'plan' (the source's planned exit session:
      sessions from the entry session through the exit session inclusive; a D48 forced exit at the OPEN counts one fewer).
  Outcome: first minute bar whose high/low touches the target or the stop. Details
    * a bar whose OPEN is already beyond a level fills at the open (stop gap: loss > d, recorded in gap_size; a target gap
      fills at the open too, gain > d, which is what a resting limit order gets);
    * if one bar touches BOTH levels (open between them) the 1-second bars of that minute decide (first second to touch wins);
      if one second touches both, or the seconds show neither (data mismatch), it counts as a STOP (conservative; the second
      case is flagged tie_fallback);
    * neither by the last session -> 'timeout', exit at the close of the last session's last bar (open of the exit session
      for a forced open exit), marked to market.
  Everything is gross of costs (a label is a price path, costs belong to the sizing step).
  The column `stamp` says which code and data the labels were made from: calibrate.py refuses the file when either has changed.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src  # noqa: E402,F401  (first project import: memory guard)

import argparse  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SEC_DIR = ROOT / "data" / "raw" / "databento" / "ohlcv-1s" / "combined"
SECONDS_CODE = ROOT / "sandbox" / "exec_redo" / "seconds"               # combine_venues.py, which writes SEC_DIR
OUT_DEV = HERE / "labels.parquet"
OUT_TEST = HERE / "labels_test2025.parquet"

SOURCES = ("A", "B_live", "C20", "weekly")
K_VALUES = (0.5, 1.0, 1.5)
H_KINDS = ("3s", "plan")
SIGMA_WINDOW, SIGMA_MIN = 60, 30
OPEN_MIN = 570
MAX_FILL_WAIT = 5                       # minutes, as src.mft.backtest
DEV_START, DEV_END = pd.Timestamp("2018-05-01"), pd.Timestamp("2024-12-31")
NY = "America/New_York"


# ============================================================================================ price-path logic (pure)
def first_cross(op, hi, lo, target, stop, sgn):
    """First bar that touches the target or the stop. Arrays are in real prices; sgn = +1 long, -1 short.

    Returns None, or (i, kind, fill, gap) with kind in 'target' | 'stop' | 'both'.
      'target' / 'stop' : that level was touched first (or the open was beyond it); fill = the level, or the open if the bar
                          opened beyond it (gap = True)
      'both'            : the bar's open lies between the levels and the bar touches both -> the caller must break the tie
    """
    op, hi, lo = np.asarray(op, float), np.asarray(hi, float), np.asarray(lo, float)
    if sgn > 0:
        o, h, l_, T, S = op, hi, lo, target, stop
    else:                                # mirror so that "long" logic applies: price' = -price
        o, h, l_, T, S = -op, -lo, -hi, -target, -stop
    t_gap, s_gap = o >= T, o <= S
    t_hit, s_hit = (h >= T) | t_gap, (l_ <= S) | s_gap
    anyhit = t_hit | s_hit
    if not anyhit.any():
        return None
    i = int(np.argmax(anyhit))
    if s_gap[i]:
        return i, "stop", float(op[i]), True
    if t_gap[i]:
        return i, "target", float(op[i]), True
    if t_hit[i] and s_hit[i]:
        return i, "both", float("nan"), False
    if s_hit[i]:
        return i, "stop", float(stop), False
    return i, "target", float(target), False


def resolve_tie(sec_ts, sec_op, sec_hi, sec_lo, minute_ns, target, stop, sgn):
    """Break a one-minute tie with 1-second bars. sec_* are arrays sorted by time (sec_ts int64 UTC ns).
    Returns (kind, fill, gap, same_second, fallback): first second to touch wins; one second touching both = stop (same_second);
    no second touching anything = stop with fallback=True."""
    a = int(np.searchsorted(sec_ts, minute_ns, side="left"))
    b = int(np.searchsorted(sec_ts, minute_ns + 60_000_000_000, side="left"))
    if b > a:
        r = first_cross(sec_op[a:b], sec_hi[a:b], sec_lo[a:b], target, stop, sgn)
        if r is not None:
            _, kind, fill, gap = r
            if kind == "both":
                return "stop", float(stop), False, True, False
            return kind, fill, gap, False, False
    return "stop", float(stop), False, False, True


class FrameSeconds:
    """Tie resolver over an in-memory 1-second frame (columns ts [UTC, ns int or Timestamp], open, high, low). Used by tests."""

    def __init__(self, df):
        ts = pd.to_datetime(df["ts"], utc=True).astype("datetime64[ns, UTC]")
        self.ts = ts.astype("int64").to_numpy()
        self.op, self.hi, self.lo = (df[c].to_numpy(float) for c in ("open", "high", "low"))

    def __call__(self, stock, minute_ns, target, stop, sgn):
        return resolve_tie(self.ts, self.op, self.hi, self.lo, minute_ns, target, stop, sgn)


class MonthSeconds:
    """Tie resolver over the real 1-second files: one stock-month in memory at a time."""

    def __init__(self):
        self.key = None
        self.arr = None
        self.n_loads = 0

    def _load(self, stock, minute_ns):
        ym = pd.Timestamp(minute_ns, tz="UTC").tz_convert(NY).strftime("%Y-%m")
        if self.key != (stock, ym):
            f = SEC_DIR / f"{stock}_{ym}.parquet"
            if not f.exists():
                self.key, self.arr = (stock, ym), None
                return
            d = pd.read_parquet(f, columns=["ts_event", "open", "high", "low"])
            ts = d["ts_event"].dt.tz_convert("UTC").astype("datetime64[ns, UTC]").astype("int64").to_numpy()
            o = np.argsort(ts, kind="stable")
            self.arr = (ts[o], d["open"].to_numpy(float)[o], d["high"].to_numpy(float)[o], d["low"].to_numpy(float)[o])
            self.key = (stock, ym)
            self.n_loads += 1

    def __call__(self, stock, minute_ns, target, stop, sgn):
        self._load(stock, minute_ns)
        if self.arr is None:
            return "stop", float(stop), False, False, True
        return resolve_tie(*self.arr[:1], *self.arr[1:], minute_ns, target, stop, sgn)


@dataclass
class Bars:
    """One stock's regular-session minute bars as flat arrays (sorted). sidx = session index, gidx = grid minute (session offset
    + minute of day - 570, so gidx differences count trading minutes), ts_ns = bar start in UTC ns."""
    ts_ns: np.ndarray
    op: np.ndarray
    hi: np.ndarray
    lo: np.ndarray
    cl: np.ndarray
    sidx: np.ndarray
    gidx: np.ndarray


def scan_bracket(bars, stock, entry_i, side, d, last_sess, timeout="close", resolver=None):
    """Label ONE bracket. entry_i = index of the entry bar (price = its close). The scan covers bars entry_i+1 ... through session
    `last_sess` (timeout 'close': exit at the close of that session's last bar; 'open': the scan stops before session
    `last_sess` and the timeout exit is the open of that session's first bar).
    Returns a dict: outcome, exit_i, exit_px, gross_ret, bars_to_exit, sessions_held, tiebreak_used, same_second, tie_fallback,
    gap_fill, gap_size (>= 0: how far beyond the level the fill was, as a fraction of the entry price), target_px, stop_px."""
    entry_px = float(bars.cl[entry_i])
    target, stop = entry_px * (1 + side * d), entry_px * (1 - side * d)
    n = len(bars.cl)
    if timeout == "close":
        end = int(np.searchsorted(bars.sidx, last_sess, side="right"))      # bars of sessions <= last_sess
    else:
        end = int(np.searchsorted(bars.sidx, last_sess, side="left"))       # bars before session last_sess
    start = entry_i + 1
    out = dict(target_px=target, stop_px=stop, tiebreak_used=False, same_second=False, tie_fallback=False,
               gap_fill=False, gap_size=0.0, gap_overnight=False)
    hit = first_cross(bars.op[start:end], bars.hi[start:end], bars.lo[start:end], target, stop, side) if end > start else None
    if hit is not None:
        i, kind, fill, gap = hit
        i += start
        if kind == "both":
            out["tiebreak_used"] = True
            minute_ns = int(bars.ts_ns[i])
            if resolver is None:
                raise RuntimeError("a bar touches both levels and no 1-second resolver was given")
            kind, fill, gap, same, fb = resolver(stock, minute_ns, target, stop, side)
            out["same_second"], out["tie_fallback"] = bool(same), bool(fb)
        level = target if kind == "target" else stop
        out.update(outcome=kind, exit_i=i, exit_px=fill, gap_fill=bool(gap))
        # distance beyond the level in the direction of the fill (>= 0 for a stop gap = extra loss, for a target gap = extra gain)
        out["gap_size"] = float(abs(fill - level) / entry_px) if gap else 0.0
        # overnight = the gap bar is the first bar of its session (price moved while the market was closed)
        out["gap_overnight"] = bool(gap and (i == 0 or bars.sidx[i - 1] != bars.sidx[i]))
    else:
        if timeout == "open" and end < n:
            j = end
            px = float(bars.op[j])
        else:
            j = max(min(end - 1, n - 1), entry_i)
            px = float(bars.cl[j])
        out.update(outcome="timeout", exit_i=j, exit_px=px)
    j = out["exit_i"]
    out["gross_ret"] = float(side * (out["exit_px"] / entry_px - 1.0))
    out["bars_to_exit"] = int(bars.gidx[j] - bars.gidx[entry_i])
    out["sessions_held"] = int(bars.sidx[j] - bars.sidx[entry_i] + 1)
    return out


def sigma_before(closes, s, window=SIGMA_WINDOW, min_obs=SIGMA_MIN):
    """Std (ddof 1) of the last `window` daily close-to-close log returns that end at the close of session s-1. `closes` is the
    array of daily closes by session index. Uses closes[:s] only (the entry day's own close is never read). NaN if < min_obs."""
    c = np.asarray(closes[:s], float)
    if len(c) < 2:
        return float("nan")
    r = np.diff(np.log(c))[-window:]
    r = r[np.isfinite(r)]
    return float(np.std(r, ddof=1)) if len(r) >= min_obs else float("nan")


def sigma_series(closes, window=SIGMA_WINDOW, min_obs=SIGMA_MIN):
    """sigma_before(closes, s) for every session s (vectorised; identical numbers)."""
    r = pd.Series(np.log(np.asarray(closes, float))).diff()
    return r.rolling(window, min_periods=min_obs).std().shift(1).to_numpy()


# ============================================================================================ data access
def _sessions():
    from src.mft import data
    s = data.sessions().reset_index(drop=True)
    close_min = s["close_min"].to_numpy(np.int64)
    offs = np.concatenate([[0], np.cumsum(close_min - OPEN_MIN)]).astype(np.int64)
    return s, close_min, offs


def load_bars(stock, sess, close_min, offs):
    """Bars of one stock plus the daily close of every session (NaN where the stock has no bar)."""
    from src.mft import data
    m = data.load_minutes(stock)
    local = m["ts"].dt.tz_localize(None)
    dates = sess["date"].to_numpy("datetime64[ns]")
    day = local.dt.normalize().to_numpy("datetime64[ns]")
    mod = (local.dt.hour * 60 + local.dt.minute).to_numpy(np.int64)
    si = np.minimum(np.searchsorted(dates, day), len(dates) - 1)
    ok = (dates[si] == day) & (mod >= OPEN_MIN) & (mod < close_min[si])
    m, si, mod = m[ok], si[ok], mod[ok]
    bars = Bars(ts_ns=m["ts"].dt.tz_convert("UTC").dt.as_unit("ns").astype("int64").to_numpy(),
                op=m["open"].to_numpy(float), hi=m["high"].to_numpy(float), lo=m["low"].to_numpy(float),
                cl=m["close"].to_numpy(float), sidx=si.astype(np.int64), gidx=(offs[si] + mod - OPEN_MIN).astype(np.int64))
    daily = np.full(len(dates), np.nan)
    last = np.r_[np.flatnonzero(np.diff(bars.sidx) != 0), len(bars.sidx) - 1]       # last bar of each session
    daily[bars.sidx[last]] = bars.cl[last]
    return bars, daily


def decision_session_minute(info_ts, sess_dates, close_min):
    """(session index, decision minute) of the first decision at or after info_ts. None if beyond the session table."""
    from src.mft.backtest import decision_minutes
    et = pd.Timestamp(info_ts).tz_convert(NY)
    day = np.datetime64(et.tz_localize(None).normalize(), "ns")
    minute = et.hour * 60 + et.minute + (1 if (et.second or et.microsecond or et.nanosecond) else 0)
    s = int(np.searchsorted(sess_dates, day, side="left"))
    if s >= len(sess_dates):
        return None
    if sess_dates[s] == day:
        for dm in decision_minutes(int(close_min[s])):
            if dm >= minute:
                return s, dm
        s += 1
        if s >= len(sess_dates):
            return None
    return s, 600


# ============================================================================================ the label run
def stamp():
    """What the labels depend on: engine code and data (src.mft.backtest.engine_stamp), this file and the 1-second bars."""
    from src.mft import backtest as bt
    if str(SECONDS_CODE) not in sys.path:
        sys.path.append(str(SECONDS_CODE))
    import combine_venues as cv
    if not all(cv.is_fresh(s, m) for m in cv.months_available() for s in cv.SYMBOLS):
        raise RuntimeError("a combined 1-second file is missing or was made from other raw files: "
                           "run  python sandbox/exec_redo/seconds/combine_venues.py")
    return bt.engine_stamp(Path(__file__), *sorted(SEC_DIR.glob("*.parquet")))


def build_entries(period):
    """Hedged C3 rows of the four sources, with a decision session/minute. Returns a DataFrame sorted by stock, time."""
    from src.mft import events
    ev = events.load_events(variant="hedged", sources=list(SOURCES))
    return ev


def run(period="dev", verbose=True):
    from src.mft import kill_switch
    t0 = time.time()
    sess, close_min, offs = _sessions()
    sess_dates = sess["date"].to_numpy("datetime64[ns]")
    last_sess_date = pd.Timestamp(sess["date"].iloc[-1])
    if period == "dev":
        win_lo, win_hi, end_cap = DEV_START, DEV_END, DEV_END
    else:
        win_lo, win_hi, end_cap = DEV_END + pd.Timedelta(days=1), last_sess_date, last_sess_date
    ev = build_entries(period)
    resolver = MonthSeconds()
    rows, skips = [], []
    for stock in ("MGM", "WYNN", "RRR", "BYD"):
        bars, daily = load_bars(stock, sess, close_min, offs)
        sig = sigma_series(daily)
        e = ev[ev["stock"] == stock].sort_values("info_ts")
        killwin = kill_switch.windows(stock)
        kstart = killwin["start_et"].dt.tz_convert("UTC").dt.as_unit("ns").astype("int64").to_numpy() if len(killwin) else np.empty(0, np.int64)
        for r in e.itertuples(index=False):
            def skip(why):
                skips.append((r.source, stock, r.event_id, why))
            if pd.Timestamp(r.info_ts).tz_convert(NY).tz_localize(None).normalize() < pd.Timestamp(sess_dates[0]):
                continue                                                   # public before the minute data starts: no entry
            dec = decision_session_minute(r.info_ts, sess_dates, close_min)
            if dec is None:
                skip("no_session"); continue
            s_ent, dm = dec
            d_date = pd.Timestamp(sess_dates[s_ent])
            if d_date < win_lo or d_date > win_hi:
                continue                                                   # outside this period (not a skip)
            dec_ts = (d_date + pd.Timedelta(minutes=dm)).tz_localize(NY)
            if kill_switch.active(stock, dec_ts):
                skip("kill_switch"); continue
            g = offs[s_ent] + dm - OPEN_MIN
            i = int(np.searchsorted(bars.gidx, g, side="left"))
            if i >= len(bars.gidx) or bars.sidx[i] != s_ent or bars.gidx[i] - g > MAX_FILL_WAIT:
                skip("no_fill_bar"); continue
            sigma_d = sig[s_ent]
            if not np.isfinite(sigma_d):
                skip("no_sigma"); continue
            # planned exit session
            pe = pd.Timestamp(r.planned_exit).tz_convert(NY)
            s_pe = int(np.searchsorted(sess_dates, np.datetime64(pe.tz_localize(None).normalize(), "ns"), side="left"))
            open_kind = (r.exit_kind == "open")
            plan_ok = s_pe >= s_ent + (1 if open_kind else 0) and s_pe < len(sess_dates)
            specs = {}
            specs["3s"] = (s_ent + 2, "close", 3)
            if plan_ok:
                if open_kind:
                    specs["plan"] = (s_pe, "open", max(s_pe - s_ent, 1))
                else:
                    specs["plan"] = (s_pe, "close", s_pe - s_ent + 1)
            for hk in H_KINDS:
                if hk not in specs:
                    skip(f"plan_exit_before_entry_{hk}"); continue
                last_s, tmode, h_sess = specs[hk]
                scan_to = last_s if tmode == "close" else last_s       # session whose open (or close) ends the scan
                if scan_to >= len(sess_dates) or pd.Timestamp(sess_dates[min(scan_to, len(sess_dates) - 1)]) > end_cap:
                    skip(f"beyond_period_{hk}"); continue
                end_ts = bars.ts_ns[min(np.searchsorted(bars.sidx, scan_to, side="right") - 1, len(bars.sidx) - 1)]
                kill_in = bool(((kstart > bars.ts_ns[i]) & (kstart <= end_ts)).any())
                for k in K_VALUES:
                    sigma_h = sigma_d * np.sqrt(h_sess)
                    d = k * sigma_h
                    res = scan_bracket(bars, stock, i, int(r.direction), d, last_s, tmode, resolver)
                    j = res["exit_i"]
                    rows.append(dict(
                        event_id=r.event_id, source=r.source, stock=stock, side=int(r.direction), strength=float(r.strength),
                        info_ts=r.info_ts, decision_ts=dec_ts.tz_convert("UTC"),
                        entry_ts=pd.Timestamp(int(bars.ts_ns[i]), tz="UTC"), entry_px=float(bars.cl[i]),
                        entry_session=d_date, k=k, h_kind=hk, h_sessions=int(h_sess), sigma_daily=float(sigma_d),
                        sigma_h=float(sigma_h), d=float(d), target_px=res["target_px"], stop_px=res["stop_px"],
                        outcome=res["outcome"], exit_ts=pd.Timestamp(int(bars.ts_ns[j]), tz="UTC"), exit_px=res["exit_px"],
                        gross_ret=res["gross_ret"], bars_to_exit=res["bars_to_exit"], sessions_held=res["sessions_held"],
                        tiebreak_used=res["tiebreak_used"], same_second=res["same_second"], tie_fallback=res["tie_fallback"],
                        gap_fill=res["gap_fill"], gap_overnight=res["gap_overnight"], gap_size=res["gap_size"], kill_in_hold=kill_in))
        if verbose:
            print(f"[labels] {stock} done  rows={len(rows)}  1s-month loads={resolver.n_loads}  {time.time() - t0:.0f}s", flush=True)
    lab = pd.DataFrame(rows)
    lab["r_mult"] = lab["gross_ret"] / lab["d"]
    lab["period"] = period
    lab = lab.sort_values(["entry_ts", "source", "stock", "h_kind", "k"], kind="mergesort").reset_index(drop=True)
    skp = pd.DataFrame(skips, columns=["source", "stock", "event_id", "why"])
    return lab, skp


def report(lab, skp):
    """Text report: counts and the numbers the owner asked for."""
    L = []
    ent = lab.drop_duplicates(["event_id", "stock"])
    L.append(f"entries {len(ent)}  label rows {len(lab)}  ({lab['period'].iloc[0]}; {lab['entry_session'].min().date()} .. {lab['entry_session'].max().date()})")
    L.append("\nentries by source x stock\n" + ent.pivot_table(index="source", columns="stock", values="event_id", aggfunc="count", fill_value=0, margins=True).to_string())
    L.append("\nskipped entries by reason (event x stock; period filter not counted)\n" + (skp.groupby(["why", "source"]).size().unstack(fill_value=0).to_string() if len(skp) else "none"))
    for hk in H_KINDS:
        sub = lab[lab["h_kind"] == hk]
        L.append(f"\n=== H = {hk}  (mean H sessions {sub['h_sessions'].mean():.1f}) outcomes by k ===")
        t = sub.pivot_table(index="k", columns="outcome", values="event_id", aggfunc="count", fill_value=0)
        t["n"] = t.sum(axis=1)
        for c in ("target", "stop", "timeout"):
            if c in t:
                t[c + "_%"] = (100 * t[c] / t["n"]).round(1)
        L.append(t.to_string())
        dec = sub[sub["outcome"].isin(["target", "stop"])]
        base = dec.groupby("k").apply(lambda x: (x["outcome"] == "target").mean(), include_groups=False)
        L.append("base rate of target-first among decided (target vs stop only): " + ", ".join(f"k={k}: {100 * v:.1f}%" for k, v in base.items()))
        L.append("mean gross return per trade (incl. timeouts, in % of entry): " + ", ".join(f"k={k}: {100 * v:.3f}%" for k, v in sub.groupby("k")["gross_ret"].mean().items()))
    L.append("\n=== outcomes by source x k (H = 3s, then plan) ===")
    for hk in H_KINDS:
        sub = lab[lab["h_kind"] == hk]
        t = sub.pivot_table(index=["source", "k"], columns="outcome", values="event_id", aggfunc="count", fill_value=0)
        t["n"] = t.sum(axis=1)
        t["target_first_%"] = (100 * t.get("target", 0) / (t.get("target", 0) + t.get("stop", 0)).replace(0, np.nan)).round(1)
        L.append(f"-- {hk}\n" + t.to_string())
    L.append("\n=== outcomes by stock x k, H = 3s ===")
    sub = lab[lab["h_kind"] == "3s"]
    t = sub.pivot_table(index=["stock", "k"], columns="outcome", values="event_id", aggfunc="count", fill_value=0)
    t["n"] = t.sum(axis=1)
    t["target_first_%"] = (100 * t.get("target", 0) / (t.get("target", 0) + t.get("stop", 0)).replace(0, np.nan)).round(1)
    L.append(t.to_string())
    tb = lab.groupby(["h_kind", "k"]).agg(tie=("tiebreak_used", "mean"), n_tie=("tiebreak_used", "sum"), same_sec=("same_second", "sum"),
                                          fallback=("tie_fallback", "sum"), n=("event_id", "size"))
    tb["tie_%_of_all_labels"] = (100 * tb["tie"]).round(2)
    tb["tie_%_of_decided"] = (100 * tb["n_tie"] / lab[lab["outcome"] != "timeout"].groupby(["h_kind", "k"]).size()).round(2)
    L.append("\n=== 1-minute ties needing 1-second bars ===\n" + tb.drop(columns="tie").to_string())
    g = lab[lab["gap_fill"]]
    st = g[g["outcome"] == "stop"]
    tg = g[g["outcome"] == "target"]
    L.append("\n=== gaps (a bar opened beyond a level) ===")
    L.append(f"stop gap fills: {len(st)} of {int((lab['outcome'] == 'stop').sum())} stops "
             f"({100 * len(st) / max((lab['outcome'] == 'stop').sum(), 1):.1f}%); average extra loss beyond d (all stops): "
             f"{100 * lab.loc[lab['outcome'] == 'stop', 'gap_size'].mean():.3f}% of price; among the gap stops: {100 * st['gap_size'].mean():.3f}%")
    L.append(f"as a multiple of d: mean stop loss = {(-lab.loc[lab['outcome'] == 'stop', 'r_mult']).mean():.3f} d (1.000 would be no gaps)")
    L.append(f"  of the stop gaps, first bar of a session (overnight): {int(st['gap_overnight'].sum())}; mid-session (a minute with no trade): {int((~st['gap_overnight']).sum())}; "
             f"mean extra loss overnight {100 * st.loc[st['gap_overnight'], 'gap_size'].mean():.3f}%, mid-session {100 * st.loc[~st['gap_overnight'], 'gap_size'].mean():.3f}%")
    L.append(f"target gap fills: {len(tg)} of {int((lab['outcome'] == 'target').sum())} targets; average extra gain {100 * tg['gap_size'].mean():.3f}%")
    L.append("by k: avg extra stop loss (% price) " + ", ".join(f"k={k}: {100 * v:.3f}%" for k, v in lab[lab['outcome'] == 'stop'].groupby('k')['gap_size'].mean().items()))
    L.append("\nkill windows opening inside a hold (flag kill_in_hold): " + f"{int(ent.shape[0] and lab.drop_duplicates(['event_id','stock','h_kind'])['kill_in_hold'].sum())} (entry x H)")
    L.append("hold: median / p90 sessions held (all labels) " + f"{lab['sessions_held'].median():.0f} / {lab['sessions_held'].quantile(.9):.0f}")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", choices=("dev", "test2025"), default="dev")
    a = ap.parse_args(argv)
    made_from = stamp()                                       # taken before the data are read
    lab, skp = run(a.period)
    out = OUT_DEV if a.period == "dev" else OUT_TEST
    lab.assign(stamp=made_from).to_parquet(out, index=False)
    txt = report(lab, skp)
    (HERE / ("labels_report.txt" if a.period == "dev" else "labels_test2025_report.txt")).write_text(txt + "\n")
    print(txt)
    print(f"\nwrote {out}  ({len(lab)} rows)")


if __name__ == "__main__":
    main()
