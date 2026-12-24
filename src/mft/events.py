"""
events.py -- ONE table of every jets-signal event, mapped to a desired direction per stock (contract C3).

Run:   python -m src.mft.events          (about 10 seconds, reads CSVs only, no prices)
Read:  from src.mft.events import load_events;  ev = load_events(variant="hedged", period="dev")
Out:   sandbox/mft/events/signal_events.parquet   (+ signal_events_summary.csv, build_log.txt)

Nothing here creates a signal. It only COPIES signals the project already made and says, for each one:
when it became public (info_ts), which way each stock should be held, how strongly, and when the
original v1 plan would have closed it (planned_exit). The minute-level (v2) research uses this table as
its "what do the old signals say right now" input.

ONE ROW = one (signal event, stock, variant).  The key (event_id, stock, variant) is unique.
  variant 'hedged'   : 4 rows per event  (MGM, WYNN, RRR, BYD)
  variant 'unhedged' : 2 rows per event  (MGM, WYNN only; the same numbers as their hedged rows)
ALWAYS filter on variant before summing, or MGM/WYNN are counted twice.

COLUMNS (contract C3 first, then extras)
  source        'A' | 'B_live' | 'C20' | 'weekly' | 'weekly_lag30'
                  weekly       = weekly jets signal with LIVE timing (public the day after the week ends). That timing is an
                                 ASSUMPTION (a live ADS-B/FAA feed reproducing the official counts); it is flagged by live_assumed.
                  weekly_lag30 = the same weekly signal, public only 30 days after the week ends. That is still earlier than
                                 the official TFMSC release (31 days after the end of the month), so it needs such a feed too.
  event_id      '<source>:<key>', key = signal month 'YYYY-MM' (A, B_live, C20) or the week's Sunday (weekly*)
  info_ts       when the signal counts as public (UTC). Use it as: the event is known at any time t with info_ts < t.
  stock         MGM | WYNN | RRR | BYD
  direction     +1 = hold long, -1 = hold short.  Positive sleeve weight = long MGM+WYNN, short RRR+BYD; negative weight = reverse.
  strength      >= 0, the sleeve's own size in units of one base (z capped at 2 for A, B_live, weekly*; 1.0 for C20 = sign only).
                  The SIGNED desired exposure of the stock is  direction * strength  (units of base_usd per stock).
  planned_exit  when the v1 plan would close the trade (UTC): exit session's close (13:00 ET early-close days), or its open for a D48 forced exit.
  period        'dev' | 'test2025' by the D20 rule: 'dev' only if the v1 trade's entry AND exit session are both <= 2024-12-31.
                  So a 'dev' event never needs a 2025 price. 'test2025' = the 2025-01..2026-09 test.
  variant       'hedged' | 'unhedged'
  extras: leg ('basket'/'hedge'), weight (signed sleeve weight), entry_session (v1 planned entry), exit_kind, info_basis,
          live_assumed (True only for source 'weekly'), info_period ('dev' if info_ts date ET <= 2024-12-31 else 'test2025'),
          straddles_holdout (public in 2024, needs 2025 prices: 'test2025' by D20 but info_period 'dev'),
          mgm_bid_overlap (v1 trade overlaps the MGM takeover-bid window), has_minute_bars (v1 trade fully inside minute data).

HOW TO FEED A SIMULATION: ignore `period` for the signal input. At time t use every event with info_ts < t (for the right variant);
`period` only says which sample the event's own v1 trade belongs to. For walk-forward on 2018-05-01..2024-12-31 simply stop the
clock at 2024-12-31; events public in 2017 / early 2018 (has_minute_bars False) still matter for the decay of the first weeks.

SOURCES (all read-only)
  A, B_live, C20 development : results/tables/trades_<sleeve>.csv   (72 / 72 / 33 trades, 2017-2024)
  A, B_live, C20 holdout     : sandbox/exec_redo/lists/planned_<sleeve>_holdout.csv   (14 / 21 / 7 trades)
        The task text says "results/holdout/", but the holdout trade lists were never saved there. They were rebuilt by
        sandbox/exec_redo/build_lists.py with the project's own frozen builder (src.step8_holdout.holdout_trades); that
        builder's in-sample part matched the saved lists exactly. results/holdout/orderbook_costs.csv (written by the
        real holdout run) is used below as a cross-check.
  weekly jets (live, lag30)  : sandbox/weekly_jets/trades_{dev,holdout}_{live,cons30}_skip_2020-03_2021-11_z_40bp.csv
        = the two PRIMARY weekly variants (COVID weeks skipped, z-sized). 'cons30' there = 'weekly_lag30' here.
  exit kind (close / open)   : sandbox/exec_redo/lists/planned_<sleeve>_insample.csv (read from the Trade objects)
  The v1 COVID rules (D48 for A / B_live / C20, 2020-03..2021-11 skip for weekly) are already applied.
  Skipped signals of A / B_live / C20 are absent; the few weekly rows marked skipped = True in the files are kept and used here.

TIME RULES (exactly as v1 used them)
  A and C20     : release date at 17:00 ET (D3 rule for a date-only release; v1 enters at the next open)
  B_live        : 09:30 ET on the first session of the month (live timing; the national control enters at its own public date, D47)
  weekly        : the week's Sunday + 1 day, 17:00 ET     weekly_lag30 : the week's Sunday + 30 days, 17:00 ET
"""
import src  # noqa: F401  (always first: puts this process under the memory cap)

import hashlib
from pathlib import Path

import pandas as pd

from src.config import DATA, DEV_END, RESULTS, ROOT, TZ
from src.lib.calendar import session_open_close
from src.lib.sleeves import _load_mgm_bid_windows, _overlaps_any

OUT_DIR = ROOT / "sandbox" / "mft" / "events"
OUT_FILE = OUT_DIR / "signal_events.parquet"
LISTS = ROOT / "sandbox" / "exec_redo" / "lists"
LISTS_FROM = LISTS / "made_from.txt"           # written by build_lists.py: lists_stamp() at that time
WEEKLY = ROOT / "sandbox" / "weekly_jets"

SLEEVES = ("A", "B_live", "C20")
# stock, sign applied to the sleeve weight, leg name (same for every sleeve: long basket MGM+WYNN, hedge RRR+BYD, ratio 1.0)
STOCKS = (("MGM", +1, "basket"), ("WYNN", +1, "basket"), ("RRR", -1, "hedge"), ("BYD", -1, "hedge"))
STOCK_ORDER = {s: i for i, (s, _, _) in enumerate(STOCKS)}
# weekly trade-file timing name -> (source name in this table, days after the week's Sunday that it is public)
WEEKLY_TIMINGS = {"live": ("weekly", 1), "cons30": ("weekly_lag30", 30)}
INFO_BASIS = {"A": "release_date_1700ET", "C20": "release_date_1700ET", "B_live": "live_0930ET_first_session",
              "weekly": "assumed_S+1_1700ET", "weekly_lag30": "S+30_1700ET"}
# v1 trade counts (dev, holdout) from the trade lists of October 2026, a hard check: dev is over, the other one can only grow
EXPECTED_SIGNALS = {"A": (72, 14), "B_live": (72, 21), "C20": (33, 7), "weekly": (324, 87), "weekly_lag30": (319, 91)}

MINUTE_FIRST_SESSION = pd.Timestamp("2018-05-01")   # minute bars (data/raw/databento/ohlcv-1m) start here
MINUTE_LAST_SESSION = pd.Timestamp("2026-09-29")    # ... and end here
DEV_END_TS = pd.Timestamp(DEV_END)


def lists_stamp() -> str:
    """What the monthly lists of sandbox/exec_redo/build_lists.py depend on: the model data and the code that builds the trades."""
    h = hashlib.sha256()
    for f in (DATA / "model_data.csv", ROOT / "src" / "lib" / "sleeves.py", ROOT / "src" / "step2_sleeves.py", ROOT / "src" / "step8_holdout.py"):
        h.update(f.read_bytes())
    return h.hexdigest()


# ============================================================================================== read the trade lists
def monthly_signals() -> pd.DataFrame:
    """A, B_live, C20: one row per trade with info_ts (ET), entry/exit session, weight, exit kind."""
    parts = []
    for sleeve in SLEEVES:
        # development part: the saved Steps 2-4 list
        dev = pd.read_csv(RESULTS / "tables" / f"trades_{sleeve}.csv")
        dev = dev[dev["skipped_reason"].isna()]                      # none are skipped, kept for safety
        dev = dev.rename(columns={"signal_month": "key", "d0": "entry", "d1": "exit"})[["key", "info_ts", "entry", "exit", "weight"]]
        # exit kind ('close' or 'open') only exists in the planned lists; check they describe the same trades
        plan = pd.read_csv(LISTS / f"planned_{sleeve}_insample.csv")
        chk = dev.merge(plan, on="key", suffixes=("", "_p"), how="outer", indicator=True)
        same = (chk["_merge"] == "both").all() and (chk["entry"] == chk["d0"]).all() and (chk["exit"] == chk["d1"]).all() \
            and ((chk["weight"] - chk["weight_p"]).abs() < 1e-9).all() and (chk["info_ts"] == chk["info_ts_p"]).all()
        assert same, f"{sleeve}: saved trade list and planned list differ"
        dev = dev.merge(plan[["key", "exit_kind"]], on="key", how="left")
        # holdout part (and the trades that straddle the end of 2024)
        hold = pd.read_csv(LISTS / f"planned_{sleeve}_holdout.csv").rename(columns={"d0": "entry", "d1": "exit"})
        hold = hold[["key", "info_ts", "entry", "exit", "weight", "exit_kind"]]
        both = pd.concat([dev, hold], ignore_index=True)
        both["source"] = sleeve
        parts.append(both)
    out = pd.concat(parts, ignore_index=True)
    out["info_ts"] = pd.to_datetime(out["info_ts"], utc=True)        # strings carry their own ET offset
    return out


def weekly_signals() -> pd.DataFrame:
    """Weekly jets, both timings. info_ts = the week's Sunday + lag days at 17:00 ET (same rule as weekly.py)."""
    parts = []
    for timing, (source, lag_days) in WEEKLY_TIMINGS.items():
        rows = []
        for tag in ("dev", "holdout"):
            w = pd.read_csv(WEEKLY / f"trades_{tag}_{timing}_skip_2020-03_2021-11_z_40bp.csv")
            rows.append(w[["week", "weight", "entry", "exit"]].rename(columns={"week": "key"}))
        w = pd.concat(rows, ignore_index=True)
        assert not w["key"].duplicated().any(), f"{source}: a week appears in both the dev and holdout file"
        public_day = pd.to_datetime(w["key"]) + pd.Timedelta(days=lag_days)
        # public from 17:00 New York time on that date
        w["info_ts"] = (public_day + pd.Timedelta(hours=17)).dt.tz_localize(TZ).dt.tz_convert("UTC")
        w["exit_kind"] = "close"                                     # weekly trades exit at the close of the 5th session
        w["source"] = source
        parts.append(w)
    return pd.concat(parts, ignore_index=True)


# ============================================================================================== one row per stock
def planned_exit_utc(exit_session: str, kind: str) -> pd.Timestamp:
    """The planned exit moment: that session's close (or open for a D48 forced exit), in UTC."""
    open_ts, close_ts = session_open_close(exit_session)
    return (open_ts if kind == "open" else close_ts).tz_convert("UTC")


def build_events() -> pd.DataFrame:
    sig = pd.concat([monthly_signals(), weekly_signals()], ignore_index=True)
    sig["event_id"] = sig["source"] + ":" + sig["key"]
    assert not sig["event_id"].duplicated().any()

    sig["entry_session"] = pd.to_datetime(sig["entry"])
    sig["exit_session"] = pd.to_datetime(sig["exit"])
    sig["planned_exit"] = [planned_exit_utc(d, k) for d, k in zip(sig["exit"], sig["exit_kind"])]

    # D20 period label ('dev' needs no 2025 price) and the other flags
    inside_dev = (sig["entry_session"] <= DEV_END_TS) & (sig["exit_session"] <= DEV_END_TS)
    sig["period"] = inside_dev.map({True: "dev", False: "test2025"})
    info_day = sig["info_ts"].dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()
    sig["info_period"] = (info_day <= DEV_END_TS).map({True: "dev", False: "test2025"})
    sig["straddles_holdout"] = (info_day <= DEV_END_TS) & ~inside_dev
    windows = _load_mgm_bid_windows()
    sig["mgm_bid_overlap"] = [_overlaps_any(a, b, windows) for a, b in zip(sig["entry_session"], sig["exit_session"])]
    sig["has_minute_bars"] = (sig["entry_session"] >= MINUTE_FIRST_SESSION) & (sig["exit_session"] <= MINUTE_LAST_SESSION)
    sig["info_basis"] = sig["source"].map(INFO_BASIS)
    sig["live_assumed"] = sig["source"] == "weekly"

    # sanity: public before the planned entry, and the entry is before the exit
    entry_open = pd.Series([session_open_close(d)[0].tz_convert("UTC") for d in sig["entry"]], index=sig.index)
    assert (sig["info_ts"] <= entry_open).all(), "a signal is public AFTER its planned entry open"
    assert (sig["planned_exit"] > entry_open).all()
    assert (sig["weight"] != 0).all() and sig["weight"].notna().all()

    # explode: one row per stock (hedged variant)
    rows = []
    for stock, sign, leg in STOCKS:
        part = pd.DataFrame({
            "source": sig["source"], "event_id": sig["event_id"], "info_ts": sig["info_ts"], "stock": stock,
            "direction": (sign * (sig["weight"] > 0).map({True: 1, False: -1})).astype("int8"),
            "strength": sig["weight"].abs(), "planned_exit": sig["planned_exit"], "period": sig["period"],
            "variant": "hedged", "leg": leg, "weight": sig["weight"], "entry_session": sig["entry_session"],
            "exit_kind": sig["exit_kind"], "info_basis": sig["info_basis"], "live_assumed": sig["live_assumed"],
            "info_period": sig["info_period"], "straddles_holdout": sig["straddles_holdout"],
            "mgm_bid_overlap": sig["mgm_bid_overlap"], "has_minute_bars": sig["has_minute_bars"]})
        rows.append(part)
    hedged = pd.concat(rows, ignore_index=True)
    # unhedged variant = the basket rows only (same numbers)
    unhedged = hedged[hedged["leg"] == "basket"].assign(variant="unhedged")
    ev = pd.concat([hedged, unhedged], ignore_index=True)
    ev["_o"] = ev["stock"].map(STOCK_ORDER)
    ev = ev.sort_values(["info_ts", "source", "event_id", "variant", "_o"], kind="mergesort").drop(columns="_o").reset_index(drop=True)
    return ev


# ============================================================================================== checks
def verify(ev: pd.DataFrame) -> list:
    """Hard checks on the finished table. Returns log lines; raises AssertionError on any failure."""
    lines = []
    # contract columns, types, no missing values
    req = ["source", "event_id", "info_ts", "stock", "direction", "strength", "planned_exit", "period", "variant"]
    assert list(ev.columns[:len(req)]) == req, "contract columns are not the first nine columns"
    assert ev[req].notna().all().all(), "missing values in a contract column"
    assert str(ev["info_ts"].dt.tz) == "UTC" and str(ev["planned_exit"].dt.tz) == "UTC"
    assert set(ev["direction"]) == {-1, 1} and (ev["strength"] > 0).all() and (ev["strength"] <= 2.0 + 1e-12).all()
    assert set(ev["source"]) == set(EXPECTED_SIGNALS) and set(ev["variant"]) == {"hedged", "unhedged"}
    assert ev["info_ts"].is_monotonic_increasing, "table is not sorted by info_ts"
    assert not ev.duplicated(["event_id", "stock", "variant"]).any()
    # no look-ahead at the event level: public before its own planned exit
    assert (ev["info_ts"] < ev["planned_exit"]).all()
    # shape per event: 4 hedged rows, 2 unhedged rows, hedge legs opposite to the basket legs, same strength everywhere
    h = ev[ev["variant"] == "hedged"]
    u = ev[ev["variant"] == "unhedged"]
    assert (h.groupby("event_id").size() == 4).all() and (u.groupby("event_id").size() == 2).all()
    assert set(u["stock"]) == {"MGM", "WYNN"}
    piv = h.pivot(index="event_id", columns="stock", values="direction")
    assert ((piv["MGM"] == piv["WYNN"]) & (piv["RRR"] == piv["BYD"]) & (piv["MGM"] == -piv["RRR"])).all()
    assert (h.groupby("event_id")["strength"].nunique() == 1).all()
    assert (h.groupby("event_id")["weight"].apply(lambda s: (s > 0).all() or (s < 0).all())).all()
    # signed exposure = direction * strength must equal sign(weight) * |weight| * leg sign
    sign_leg = h["leg"].map({"basket": 1, "hedge": -1})
    assert ((h["direction"] * h["strength"] - sign_leg * h["weight"]).abs() < 1e-12).all()
    # the unhedged rows are copies of the hedged basket rows
    key = ["event_id", "stock"]
    cols = ["info_ts", "direction", "strength", "planned_exit", "period"]
    mm = h[h["leg"] == "basket"].merge(u, on=key, suffixes=("", "_u"))
    assert len(mm) == len(u) and all((mm[c] == mm[c + "_u"]).all() for c in cols)
    # timing patterns (ET): A / C20 / weekly* at 17:00, B_live at 09:30 on the entry day
    et = ev["info_ts"].dt.tz_convert(TZ)
    hh = et.dt.strftime("%H:%M")
    assert (hh[ev["source"].isin(["A", "C20", "weekly", "weekly_lag30"])] == "17:00").all()
    assert (hh[ev["source"] == "B_live"] == "09:30").all()
    b = ev[ev["source"] == "B_live"]
    assert (et[b.index].dt.tz_localize(None).dt.normalize() == b["entry_session"]).all(), "B_live info day != its first session"
    # weekly lags: lag30 minus live info_ts is exactly 29 days for the same week
    wk = ev[(ev["variant"] == "hedged") & (ev["stock"] == "MGM") & ev["source"].isin(["weekly", "weekly_lag30"])]
    wk = wk.assign(week=wk["event_id"].str.split(":").str[1]).pivot(index="week", columns="source", values="info_ts").dropna()
    # compare ET calendar days (a DST change inside the 29 days moves the UTC clock by one hour)
    gap = wk["weekly_lag30"].dt.tz_convert(TZ).dt.tz_localize(None) - wk["weekly"].dt.tz_convert(TZ).dt.tz_localize(None)
    assert (gap == pd.Timedelta(days=29)).all()
    # counts per source and period equal the v1 trade lists; months published since then may only add signals after 2024
    one = h[h["stock"] == "MGM"]
    for src_name, (n_dev, n_hold) in EXPECTED_SIGNALS.items():
        got = one[one["source"] == src_name]["period"].value_counts()
        assert got.get("dev", 0) == n_dev and got.get("test2025", 0) >= n_hold, (
            f"{src_name}: {got.get('dev', 0)} signals up to 2024 and {got.get('test2025', 0)} later ones, the lists of October 2026 had {n_dev} and {n_hold}. "
            "If a repair of the data or the rules explains this, write the new numbers into EXPECTED_SIGNALS in src/mft/events.py")
    lines.append("verify(): all checks passed (columns, dtypes, uniqueness, 4/2 rows per event, hedge opposite to basket, "
                 "exposure = direction*strength, ET timing patterns, weekly lag30 - live = 29 days, counts equal the v1 trade lists or, after 2024, hold more)")
    return lines


def check_against_orderbook_file(ev: pd.DataFrame) -> list:
    """results/holdout/orderbook_costs.csv was written by the real holdout run (primary cell). For every A/B_live/C20
    holdout trade it lists the symbol, the side (long/short) and the entry/exit dates. Compare with this table."""
    ev = ev[ev["variant"] == "hedged"]
    ob = pd.read_csv(RESULTS / "holdout" / "orderbook_costs.csv")
    ob = ob[ob["cell"] == ob["cell"].iloc[0]]                        # one cell is enough: the trades are the same in all cells
    lines = []
    for sleeve in SLEEVES:
        mine = ev[(ev["source"] == sleeve) & (ev["period"] == "test2025")]
        sub = ob[ob["sleeve"] == sleeve]
        # D20: the order-book file covers every trade that is not fully inside the development sample
        theirs = sub[sub["event"] == "entry"].drop_duplicates(["signal_month", "symbol"])
        theirs = theirs.assign(event_id=sleeve + ":" + theirs["signal_month"].astype(str),
                               direction=theirs["leg_side"].map({"long": 1, "short": -1}))
        mine = mine[mine["event_id"] <= theirs["event_id"].max()]    # the file ends with the last month the holdout run knew
        m = mine.merge(theirs[["event_id", "symbol", "direction", "date"]], left_on=["event_id", "stock"],
                       right_on=["event_id", "symbol"], how="outer", suffixes=("", "_ob"), indicator=True)
        ok_set = (m["_merge"] == "both").all()
        ok_dir = ok_set and (m["direction"] == m["direction_ob"]).all()
        ok_date = ok_set and (m["entry_session"] == pd.to_datetime(m["date"])).all()
        lines.append(f"cross-check vs results/holdout/orderbook_costs.csv  {sleeve:7s}: same trades+stocks = {ok_set}, "
                     f"same long/short = {ok_dir}, same entry date = {ok_date}  ({m['event_id'].nunique()} trades)")
        assert ok_set and ok_dir and ok_date, lines[-1]
    return lines


def summarize(ev: pd.DataFrame) -> pd.DataFrame:
    """Counts per source and period (signals, not stock rows). Uses the MGM hedged row of each event; its
    direction is the sign of the weight."""
    one = ev[(ev["stock"] == "MGM") & (ev["variant"] == "hedged")]
    return one.groupby(["source", "period"]).agg(
        n_signals=("event_id", "size"), first_info=("info_ts", "min"), last_info=("info_ts", "max"),
        n_with_minute_bars=("has_minute_bars", "sum"), n_straddle=("straddles_holdout", "sum"),
        n_mgm_bid=("mgm_bid_overlap", "sum"), mean_strength=("strength", "mean"),
        share_long=("direction", lambda s: float((s > 0).mean()))).reset_index()


# ============================================================================================== reader for other jobs
def load_events(variant: str = "hedged", period: str = None, sources=None, path: Path = OUT_FILE) -> pd.DataFrame:
    """Read the saved table. variant 'hedged' or 'unhedged'; period None / 'dev' / 'test2025'; sources None or a list."""
    ev = pd.read_parquet(path)
    ev = ev[ev["variant"] == variant]
    if period is not None:
        ev = ev[ev["period"] == period]
    if sources is not None:
        ev = ev[ev["source"].isin(list(sources))]
    return ev.reset_index(drop=True)


def checked_events() -> tuple:
    """(the table, log lines). If the lists it is made from are not of today's data, or a check fails, the old table is renamed:
    otherwise the backtests and the live loop would go on trading signals that are known to be wrong."""
    try:
        if not LISTS_FROM.exists() or LISTS_FROM.read_text(encoding="utf-8") != lists_stamp():
            raise ValueError("the monthly lists were made from another data/model_data.csv or other code: run  python sandbox/exec_redo/build_lists.py")
        ev = build_events()
        return ev, verify(ev) + check_against_orderbook_file(ev)
    except Exception:
        if OUT_FILE.exists():
            OUT_FILE.replace(OUT_FILE.with_name("signal_events_outdated.parquet"))
            print(f"{OUT_FILE.name} is out of date and was renamed to signal_events_outdated.parquet")
        raise


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ev, lines = checked_events()
    ev.to_parquet(OUT_FILE, index=False)
    summary = summarize(ev)
    summary.to_csv(OUT_DIR / "signal_events_summary.csv", index=False)

    h = ev[(ev["variant"] == "hedged") & (ev["stock"] == "MGM")]
    lines.insert(0, f"signal_events.parquet: {len(ev)} rows = {ev['event_id'].nunique()} signals; hedged {int((ev['variant'] == 'hedged').sum())} rows "
                    f"(4 per signal) + unhedged {int((ev['variant'] == 'unhedged').sum())} rows (2 per signal); columns {list(ev.columns)}")
    lines.append(f"info_ts range (UTC): {ev['info_ts'].min()} .. {ev['info_ts'].max()}")
    lines.append(f"signals by source x period (D20): {h.groupby(['source', 'period']).size().to_dict()}")
    lines.append(f"signals by info_period (info date ET <= 2024-12-31 is 'dev'): {h['info_period'].value_counts().to_dict()}")
    lines.append(f"signals that straddle 2024-12-31 (public in 2024, need 2025 prices, period test2025): {int(h['straddles_holdout'].sum())}")
    lines.append(f"signals without minute bars (v1 entry before 2018-05-01): {int((~h['has_minute_bars']).sum())}")
    lines.append(f"weekly rows with live_assumed True: {int(h[h['source'] == 'weekly'].shape[0])} (all 'weekly'; lag30 and monthly sources False)")
    (OUT_DIR / "build_log.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(summary.to_string())


if __name__ == "__main__":
    import argparse
    argparse.ArgumentParser(description="Build the one table of every signal event (sandbox/mft/events/). Takes no options.").parse_args()
    main()
