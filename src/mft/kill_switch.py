"""
kill_switch.py -- event-risk kill switch for MGM, WYNN, RRR, BYD (interface contract C5).

WHAT IT DOES
  active(stock, ts) -> True while a "kill window" is open for that stock: the strategy must hold ZERO in that stock
  (the inventory code turns this into desired = 0 through risk_overrides(..., kill_active)). The v1 holdout lost
  most of its P&L to a non-signal event (the People Inc. take-private bid for MGM, 2026-06-01..09-23); this
  switch is the missing control. A window is   announce_ts_et <= ts < clear_ts_et   (start inclusive, end exclusive).

USE
  from src.mft.kill_switch import active, active_mask, kill_flags
  active("MGM", pd.Timestamp("2026-06-01 10:00", tz="America/New_York"))   # True
  active_mask("MGM", minute_index)       # numpy bool array, one call for a whole DatetimeIndex (fast path for backtests)
  kill_flags(ts)                         # {"MGM": bool, "WYNN": bool, "RRR": bool, "BYD": bool} -> risk_overrides()
  Naive timestamps are read as America/New_York. An unknown ticker raises ValueError (typos must not pass silently).

THE EVENT LIST
  The source of truth is the EVENTS table below: every program start builds the windows from it, so an incident added or corrected
  there counts at once. sandbox/mft/kill/kill_events.csv is a written copy (`python -m src.mft.kill_switch` writes it, and
  test_kill_switch.py checks that the two agree). A line that is only in the copy counts as well, because in doubt a stock is
  killed; a message then says so. A window that was shortened or removed in EVENTS therefore ends when the copy is written again.
  Columns: stock, event, announce_ts_et, clear_ts_et, source_url   (the contract), then event_id, kind,
  announce_basis, resolution_ts_et, clear_rule, extra_sources, accessed, in_minute_data, note.
  Event classes, fixed BEFORE looking at any P&L (a class is in or out by what it is, not by how big the move was):
    bid         a take-private / merger proposal for the stock itself, and its withdrawal       (MGM 2026, + a follow-up report)
    market_halt market-wide circuit-breaker halts                                                (all four stocks)
    closure     government-ordered closure of the company's main casinos                        (Nevada 2020: all four; Macau 2020, 2022: WYNN, MGM)
    incident    company-specific operational / governance shock                                  (MGM cyberattack 2023, WYNN 2018)
  NOT kill events (listed with their day moves in considered_not_killed.csv): asset sales, REIT transactions, dividend
  changes, M&A that involves only a peer (Caesars/Fertitta). Earnings dates are handled by the earnings blackout (D46), not here.

TIMING RULES (no look-ahead)
  announce_ts_et = the EARLIEST time at which I could verify the news was public (timestamp of a dated source); when only
                   the date is known the end of that day is used, so the switch never fires before the news existed.
                   If a better (earlier) timestamp exists the only effect is a slightly late switch, never an early one.
  clear_ts_et    = depends on clear_rule:
                   'after_next_full_session'  kill stays on through the close (16:00 ET) of the first session that OPENS after the
                                              all-clear (withdrawal / restoration / reopening) became public. That session is the
                                              price-discovery day after the news, so it stays flat too. No all-clear yet
                                              (resolution=None): the switch stays on.
                   'same_session_close'       (halts) kill stays on until 16:00 ET of the halt day.
  Both ends are public information at the moment they take effect, so active(stock, t) only uses facts known at t.

FLIPPING THE SWITCH BY HAND  (sandbox/mft/kill/kill_manual.csv; this program reads the file and never writes it)
  One line per window, for example
      stock,announce_ts_et,clear_ts_et,note
      MGM,2026-12-23 10:40,,take-over bid on the news wire
  An empty clear_ts_et keeps the switch on until a time is filled in. Both files are read again as soon as they change, so a
  running live loop sees a new line at its next step (a change of EVENTS only after `python -m src.mft.kill_switch`, or when it is
  started again). A line that cannot be read raises an error instead of being skipped: the loop then sends nothing.
  (Do not add the line to kill_events.csv: the next `python -m src.mft.kill_switch` rewrites that file.)

CAVEAT (stated in the write-up): the LIST was curated after the fact, with hindsight about which events mattered. The
  timestamps do not use hindsight, but the choice of events does. In live trading the switch is flipped by hand (above); the
  backtest can only replay the curated list. Single-stock trading halts: the minute-bar scan (--scan-halts) finds none outside early-close days and the circuit-breaker days.

CHECK  python -m src.mft.kill_switch          rebuilds kill_events.csv, kill_summary.csv, event_diagnostics.csv,
                                              considered_not_killed.csv and prints the numbers.
       python -m src.mft.kill_switch --scan-halts   also scans the minute bars for single-stock halts -> halt_scan.csv
       python -m pytest -q sandbox/mft/kill/test_kill_switch.py
"""
import src  # noqa: F401  (always first: puts this process under the memory cap)

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ROOT, TZ

STOCKS = ("MGM", "WYNN", "RRR", "BYD")
OUT_DIR = ROOT / "sandbox" / "mft" / "kill"
KILL_CSV = OUT_DIR / "kill_events.csv"
MANUAL_CSV = OUT_DIR / "kill_manual.csv"
ACCESSED = "2026-10-03"          # the day every cited source was opened
MINUTE_DATA_START = pd.Timestamp("2018-05-01")   # data/raw/databento/ohlcv-1m starts here
MINUTE_DATA_END = pd.Timestamp("2026-09-30")     # last minute bar is 2026-09-29 15:59

# --------------------------------------------------------------------------------------------------
# THE CURATED EVENTS.  Times are naive America/New_York "YYYY-MM-DD HH:MM".
# --------------------------------------------------------------------------------------------------
_ALL = STOCKS
_CB_SRC = "https://en.wikipedia.org/wiki/Trading_curb"
_CB_EXTRA = ("https://www.aljazeera.com/economy/2020/3/9/circuit-breakers-halt-us-stock-trading-what-are-they-exactly | "
             "https://www.cnbc.com/2020/03/12/stock-futures-hit-a-limit-down-trading-halt-for-a-second-time-this-week-heres-what-that-means.html")

EVENTS = [
    dict(
        event_id="NV_CLOSURE_2020", kind="closure", stocks=_ALL,
        event="Nevada orders all casinos closed (COVID-19) until reopening on 2020-06-04",
        announce="2020-03-17 18:51", resolution="2020-06-04 03:01", clear_rule="after_next_full_session",
        announce_basis="first public report 3:51 pm PT = 18:51 ET (Carson Now); NGCB Notice 2020-19",
        source_url="https://www.gaming.nv.gov/siteassets/content/about/industry-notices/2020-19.pdf",
        extra_sources=("https://www.carsonnow.org/03/17/2020/nevada-governor-order-statewide-closure-non-essential-businesses-including-casinos | "
                       "https://www.gaming.nv.gov/siteassets/content/about/industry-notices/2020-30.pdf | "
                       "project files data/regime/policy_events.csv (P01, P02) and data/regime/nv_closure.csv (NV02)"),
        note="resolution = casinos allowed to reopen 12:01 am PT 2020-06-04 = 03:01 ET. The later capacity limits and the air-travel "
             "restrictions (to 2021-11-08) are handled by the D48 regime rule, not by this switch."),
    dict(
        event_id="CB_2020_03_09", kind="market_halt", stocks=_ALL,
        event="US market-wide circuit breaker, Level 1 (S&P 500 down 7%), 15-minute halt 09:35-09:49",
        announce="2020-03-09 09:35", resolution=None, clear_rule="same_session_close",
        announce_basis="first minute with no SPY bar (last bar 09:34); trading resumed 09:49",
        source_url=_CB_SRC, extra_sources=_CB_EXTRA + " | data/raw/databento/ohlcv-1m/SPY.parquet (15-minute gap)",
        note="Databento SPY minute bars: last bar 09:34, next bar 09:49."),
    dict(
        event_id="CB_2020_03_12", kind="market_halt", stocks=_ALL,
        event="US market-wide circuit breaker, Level 1, 15-minute halt 09:36-09:50",
        announce="2020-03-12 09:36", resolution=None, clear_rule="same_session_close",
        announce_basis="first minute with no SPY bar (last bar 09:35); trading resumed 09:50",
        source_url=_CB_SRC, extra_sources=_CB_EXTRA + " | data/raw/databento/ohlcv-1m/SPY.parquet (15-minute gap)",
        note="Databento SPY minute bars: last bar 09:35, next bar 09:50."),
    dict(
        event_id="CB_2020_03_16", kind="market_halt", stocks=_ALL,
        event="US market-wide circuit breaker, Level 1, 15-minute halt 09:31-09:45",
        announce="2020-03-16 09:31", resolution=None, clear_rule="same_session_close",
        announce_basis="first minute with no SPY bar (last bar 09:30); trading resumed 09:45",
        source_url=_CB_SRC, extra_sources=_CB_EXTRA + " | data/raw/databento/ohlcv-1m/SPY.parquet (15-minute gap)",
        note="Databento SPY minute bars: last bar 09:30, next bar 09:45."),
    dict(
        event_id="CB_2020_03_18", kind="market_halt", stocks=_ALL,
        event="US market-wide circuit breaker, Level 1, 15-minute halt 12:57-13:11",
        announce="2020-03-18 12:57", resolution=None, clear_rule="same_session_close",
        announce_basis="first minute with no SPY bar (last bar 12:56); trading resumed 13:11",
        source_url=_CB_SRC, extra_sources=_CB_EXTRA + " | data/raw/databento/ohlcv-1m/SPY.parquet (15-minute gap)",
        note="Inside the Nevada closure window (overlap is harmless; windows are merged)."),
    dict(
        event_id="MGM_CYBER_2023", kind="incident", stocks=("MGM",),
        event="MGM Resorts cyberattack: systems shut down, Las Vegas and regional operations disrupted until 2023-09-20",
        announce="2023-09-11 22:06", resolution="2023-09-20 21:09", clear_rule="after_next_full_session",
        announce_basis=("earliest dated source found: NBC News 2023-09-11 22:06 EDT. MGM's own X post came earlier on Monday "
                        "2023-09-11 but its time of day could not be verified, so the 09-11 session is NOT covered (no look-ahead); "
                        "company press release / 8-K exhibit dated 2023-09-12"),
        source_url="https://www.sec.gov/Archives/edgar/data/789570/000119312523233855/d502352dex991.htm",
        extra_sources=("https://www.nbcnews.com/news/us-news/mgm-resorts-says-cybersecurity-issue-may-widespread-impact-rcna104551 | "
                       "https://www.cybersecuritydive.com/news/mgm-resorts-investigates-cyberattack/693351/ | "
                       "https://thenevadaindependent.com/article/after-cyberattack-mgm-says-all-resort-and-management-systems-restored | "
                       "https://www.cbsnews.com/detroit/news/normal-operations-return-to-mgm-resorts-10-days-after-cyberattack-casino-company-says/ | "
                       "https://www.sec.gov/Archives/edgar/data/789570/000119312523251667/d461062d8k.htm"),
        note=("resolution = MGM statement 'all of our hotels and casinos are operating normally' (CBS, 2023-09-20 21:09 EDT); the 8-K of "
              "2023-10-05 puts the September hit at about $100M of Adjusted Property EBITDAR.")),
    dict(
        event_id="MGM_BID_2026", kind="bid", stocks=("MGM",),
        event="People Inc. (f/k/a IAC) non-binding $48.30 all-cash take-private proposal for MGM, withdrawn 2026-09-23",
        announce="2026-06-01 08:14", resolution="2026-09-23 18:05", clear_rule="after_next_full_session",
        announce_basis=("pre-market: Investing.com 08:14 ET already reports the official announcement and +11% pre-market move; MGM opened "
                        "2026-06-01 at 48.61 vs 43.67 the Friday before. MGM's own confirmation press release was 11:39 ET and the "
                        "13D/A was accepted 09:43:23 ET, both later; v1 used 11:39"),
        source_url="https://www.investing.com/news/stock-market-news/mgm-resorts-stock-surges-on-diller-takeover-bid-report-4719140",
        extra_sources=("https://www.prnewswire.com/news-releases/mgm-resorts-international-confirms-receipt-of-acquisition-proposal-from-people-incorporated-302787276.html | "
                       "https://www.sec.gov/Archives/edgar/data/0000789570/000110465926068674/tm2616473d1_ex99-1.htm | "
                       "https://www.prnewswire.com/news-releases/people-incorporated-withdraws-proposal-to-purchase-all-public-shares-of-mgm-resorts-international-302888293.html | "
                       "https://www.cnbc.com/2026/09/24/barry-diller-people-mgm-resorts.html | "
                       "project files results/checkpoint_holdout.md and data/corporate_events.csv"),
        note=("resolution = People Inc. withdrawal press release 2026-09-23 18:05 ET (after the close); MGM fell 10.96% after hours "
              "and opened 2026-09-24 at 33.97 (prior close about 37.85). Window covers the whole bid period plus the reaction day.")),
    dict(
        event_id="MGM_REVERSE_BID_REPORT_2026", kind="bid", stocks=("MGM",),
        event="WSJ/Bloomberg: MGM discussing a bid for its 27% holder People Inc. (M&A cloud continues after the withdrawal)",
        announce="2026-09-24 16:00", resolution="2026-09-24 16:00", clear_rule="after_next_full_session",
        announce_basis=("exact time of the report not verifiable (Bloomberg/Benzinga pages blocked); People Inc. rose 9% in early trading on "
                        "Friday 2026-09-25, so the report was out by the 2026-09-24 close. 16:00 is used; the stock is already killed "
                        "until that time by the withdrawal window, so no gap and no early switch"),
        source_url="https://sg.finance.yahoo.com/news/mgm-resorts-discussing-making-bid-173439068.html",
        extra_sources=("https://www.bloomberg.com/news/articles/2026-09-24/mgm-resorts-is-discussing-making-a-bid-for-people-wsj | "
                       "https://www.cnbc.com/2026/09/30/mgm-barry-diller-people-inc-casino-dealmaking.html (CEO leaves the door open, 2026-09-30; "
                       "minute data end 2026-09-29, so no window is added for it)"),
        note="informational in data/corporate_events.csv (exclude_flag 0); treated here as a one-session cool-off."),
    dict(
        event_id="WYNN_SCANDAL_2018", kind="incident", stocks=("WYNN",),
        event="WSJ reports sexual-misconduct allegations against Steve Wynn; he resigns as chairman and CEO on 2018-02-06",
        announce="2018-01-26 16:00", resolution="2018-02-06 23:59", clear_rule="after_next_full_session",
        announce_basis=("date only (WSJ story published during the 2018-01-26 session, stock fell about 7% that day); end of the session "
                        "is used. Before the minute data start (2018-05-01), kept for completeness"),
        source_url="https://www.cnbc.com/2018/01/26/wynn-stock-drops-7-percent-after-alleged-sexual-misconduct-by-steve-wynn-report.html",
        extra_sources=("https://www.sec.gov/Archives/edgar/data/0001174922/000119312518033939/d538506d8k.htm (8-K, resignation effective "
                       "immediately, 2018-02-06) | https://www.wbur.org/news/2018/02/06/wynn-resigns"),
        note="resolution = 2018-02-06 resignation 8-K (time of day not verified, end of day used)."),
    dict(
        event_id="MACAU_CLOSURE_2020", kind="closure", stocks=("WYNN", "MGM"),
        event="Macau closes all casinos for 15 days (COVID-19), reopening 2020-02-20",
        announce="2020-02-04 07:47", resolution="2020-02-19 11:00", clear_rule="after_next_full_session",
        announce_basis="Fortune article 2020-02-04 07:47 ET reporting the morning press conference; closure from midnight 2020-02-04/05 (Macau)",
        source_url="https://fortune.com/2020/02/04/coronavirus-macau-casinos",
        extra_sources="https://www.aljazeera.com/economy/2020/2/18/macau-casinos-to-reopen-after-virus-outbreak-forced-shutdowns",
        note=("resolution = 2020-02-20 00:00 Macau time = 2020-02-19 11:00 ET (reopening was announced 2020-02-17, conditional). "
              "Macau is most of WYNN's profit and part of MGM's (MGM China).")),
    dict(
        event_id="MACAU_CLOSURE_2022", kind="closure", stocks=("WYNN", "MGM"),
        event="Macau closes casinos from 2022-07-11 (COVID-19 outbreak), reopening from 2022-07-23",
        announce="2022-07-09 23:59", resolution="2022-07-22 12:00", clear_rule="after_next_full_session",
        announce_basis="announced Saturday 2022-07-09 (VOA, date only; markets closed until Monday), end of day used",
        source_url="https://www.voanews.com/a/macau-closes-casinos-other-businesses-to-contain-covid-outbreak/6651950.html",
        extra_sources=("https://igamingbusiness.com/legal-compliance/macau-announces-plans-to-reopen-casinos-from-saturday/ | "
                       "https://www.reviewjournal.com/business/casinos-gaming/casino-shutdown-affecting-three-local-companies-begins-in-macao-2605589/"),
        note=("resolution = reopening from midnight 2022-07-23 Macau = 2022-07-22 12:00 ET (announced by Chief Executive Ho Iat-seng on "
              "2022-07-20).")),
]

# Borderline events that are NOT kill events (what they are, why not). Day returns are filled from data/ohlcv_daily.csv.
# (stock, date of first reaction session, what, why not, source)
NOT_KILLED = [
    ("MGM", "2026-02-26", "Caesars buyout rumour (FT report); peer M&A", "peer event, MGM itself not in play",
     "https://www.bloomberg.com/news/articles/2026-02-26/caesars-casino-chain-draw-buyout-interest-from-fertitta-ft-says"),
    ("WYNN", "2026-02-26", "Caesars buyout rumour (FT report); peer M&A", "peer event", "same as above"),
    ("BYD", "2026-02-26", "Caesars buyout rumour (FT report); peer M&A", "peer event", "same as above"),
    ("RRR", "2026-02-26", "Caesars buyout rumour (FT report); peer M&A", "peer event", "same as above"),
    ("MGM", "2026-05-28", "Caesars signs definitive Fertitta agreement; peer M&A", "peer event",
     "https://www.nasdaq.com/press-release/caesars-entertainment-enters-agreement-be-acquired-fertitta-entertainment-2026-05-28"),
    ("MGM", "2021-08-05", "VICI to acquire MGM Growth Properties (MGM's REIT)", "restructures MGM's real estate, MGM stays independent; "
     "borderline (z 2.8) - listed honestly, rule is by event class",
     "https://www.businesswire.com/news/home/20220429005444/en/VICI-Properties-Inc.-Completes-$17.2-Billion-Strategic-Acquisition-of-MGM-Growth-Properties-LLC"),
    ("BYD", "2025-07-10", "Boyd sells its FanDuel stake to Flutter for $1.755B", "asset sale, no change of control",
     "https://www.boydgaming.com/news/boyd-gaming-agrees-sell-its-equity-interest-fanduel-flutter-entertainment"),
    ("RRR", "2021-05-04", "Red Rock agrees to sell the Palms for $650M", "asset sale",
     "https://www.sec.gov/Archives/edgar/data/1653653/000156459021023007/d184077dex991.htm"),
    ("WYNN", "2020-05-06", "Wynn suspends its dividend (COVID-19)", "falls inside the Nevada closure window anyway",
     "https://www.casino.org/news/wynn-posted-a-q1-loss-suspends-dividend-due-to-coronavirus/"),
]


# --------------------------------------------------------------------------------------------------
# Building the table
# --------------------------------------------------------------------------------------------------
def _clear_ts(ev, announce, resolution):
    """The time the kill switch turns off, from the event's clear_rule (naive ET Timestamp)."""
    from src.lib.calendar import is_trading_day, next_trading_day   # lazy: loading the calendar takes a moment
    if ev["clear_rule"] == "same_session_close":
        day = announce.normalize()
        assert is_trading_day(day) and announce < day + pd.Timedelta(hours=16), "halt must be inside a session"
        return day + pd.Timedelta(hours=16)
    if ev["clear_rule"] == "after_next_full_session":
        if pd.isna(resolution):                                     # no all-clear yet
            return pd.Timestamp(_STILL_ON)
        day = resolution.normalize()
        # first session whose 09:30 open is at or after the all-clear time
        if not (is_trading_day(day) and day + pd.Timedelta(hours=9, minutes=30) >= resolution):
            day = next_trading_day(day)
        return day + pd.Timedelta(hours=16)
    raise ValueError(ev["clear_rule"])


def build_table():
    """One row per (stock, event). Naive-ET timestamps are written as 'YYYY-MM-DD HH:MM'."""
    rows = []
    for ev in EVENTS:
        announce = pd.Timestamp(ev["announce"])
        resolution = pd.Timestamp(ev["resolution"]) if ev["resolution"] else pd.NaT
        clear = _clear_ts(ev, announce, resolution)
        assert clear > announce, ev["event_id"]
        in_data = bool(clear >= MINUTE_DATA_START and announce <= MINUTE_DATA_END)
        for stock in ev["stocks"]:
            rows.append(dict(
                stock=stock, event=ev["event"],
                announce_ts_et=announce.strftime("%Y-%m-%d %H:%M"), clear_ts_et=clear.strftime("%Y-%m-%d %H:%M"),
                source_url=ev["source_url"], event_id=ev["event_id"], kind=ev["kind"], announce_basis=ev["announce_basis"],
                resolution_ts_et="" if pd.isna(resolution) else resolution.strftime("%Y-%m-%d %H:%M"),
                clear_rule=ev["clear_rule"], extra_sources=ev["extra_sources"], accessed=ACCESSED,
                in_minute_data=int(in_data), note=ev["note"]))
    df = pd.DataFrame(rows)
    return df.sort_values(["stock", "announce_ts_et"], kind="stable").reset_index(drop=True)


def write_csv(path=KILL_CSV):
    """Regenerate kill_events.csv from EVENTS."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    build_table().to_csv(path, index=False)
    return path


# --------------------------------------------------------------------------------------------------
# Lookup (the contract): merged windows per stock as sorted int64 UTC nanoseconds
# --------------------------------------------------------------------------------------------------
_cache = {}
_STILL_ON = "2200-01-01 00:00"          # clear time of a window that has none yet


def load_events(path=KILL_CSV):
    """The event table (writes the CSV first if it does not exist yet)."""
    path = Path(path)
    if not path.exists():
        write_csv(path)
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _to_utc_ns(series):
    """Naive-ET strings -> int64 UTC nanoseconds. A missing or unreadable time raises."""
    t = pd.to_datetime(series, format="%Y-%m-%d %H:%M")
    if t.isna().any():
        raise ValueError(f"kill table: a line has no {series.name} (needed: New York time like 2026-12-23 10:40)")
    t = t.dt.tz_localize(TZ, ambiguous=False, nonexistent="shift_forward")
    return t.dt.tz_convert("UTC").dt.as_unit("ns").astype("int64").to_numpy()      # pandas 3 defaults to microseconds, so force ns


def _manual_events():
    """The windows flipped by hand (MANUAL_CSV; none if there is no such file). Anything unclear raises."""
    cols = ["stock", "announce_ts_et", "clear_ts_et"]
    if not MANUAL_CSV.exists():
        return pd.DataFrame(columns=cols)
    m = pd.read_csv(MANUAL_CSV, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if not set(cols) <= set(m.columns):
        raise ValueError(f"{MANUAL_CSV} needs the columns {', '.join(cols)}")
    m = m[cols].apply(lambda c: c.str.strip())
    m["clear_ts_et"] = m["clear_ts_et"].replace("", _STILL_ON)
    return m


def _file_state():
    """Change time and size of the two files."""
    return [(p.stat().st_mtime_ns, p.stat().st_size) if p.exists() else None for p in (KILL_CSV, MANUAL_CSV)]


def _windows():
    """{stock: (starts, ends)} merged, sorted, disjoint. Touching windows (end == next start) are merged.
    Read again whenever one of the two files has changed: a live loop runs all day in one process."""
    state = _file_state()
    if _cache.get("state") != state:
        manual = _manual_events()
        listed, copy = (t.reindex(columns=manual.columns, fill_value="") for t in (build_table(), load_events(KILL_CSV)))
        in_list, in_copy = (set(t.itertuples(index=False, name=None)) for t in (listed, copy))
        if in_list != in_copy:
            only = "; ".join(f"{s} {a} to {c}" for s, a, c in sorted(in_copy - in_list))
            print(f"[kill switch] {KILL_CSV} is not a copy of the EVENTS list in src/mft/kill_switch.py, so the windows of both count"
                  f"{'. Only in the file: ' + only if only else ''}. Move windows of your own to {MANUAL_CSV.name}, then run  "
                  "python -m src.mft.kill_switch", file=sys.stderr, flush=True)
        ev = pd.concat([listed, copy, manual], ignore_index=True)
        ev["stock"] = [_check_stock(s) for s in ev["stock"]]      # a line with a misspelt name must not be skipped silently
        out = {}
        for stock in STOCKS:
            e = ev[ev.stock == stock]
            if e.empty:
                out[stock] = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
                continue
            s = _to_utc_ns(e.announce_ts_et)
            c = _to_utc_ns(e.clear_ts_et)
            if not (c > s).all():
                raise ValueError(f"kill table: a window of {stock} ends before it starts")
            order = np.argsort(s, kind="stable")
            s, c = s[order], c[order]
            ms, me = [s[0]], [c[0]]
            for a, b in zip(s[1:], c[1:]):
                if a <= me[-1]:                 # overlaps or touches the previous window
                    me[-1] = max(me[-1], b)
                else:
                    ms.append(a)
                    me.append(b)
            out[stock] = (np.array(ms, dtype=np.int64), np.array(me, dtype=np.int64))
        _cache.update(state=state, w=out)
    return _cache["w"]


def _check_stock(stock):
    s = str(stock).upper()
    if s not in STOCKS:
        raise ValueError(f"unknown stock {stock!r}; the kill switch covers {STOCKS}")
    return s


def _scalar_ns(ts):
    """One timestamp -> UTC ns. Naive = America/New_York."""
    t = pd.Timestamp(ts)
    if t is pd.NaT:
        raise ValueError("NaT passed to the kill switch")
    if t.tzinfo is None:
        t = t.tz_localize(TZ, ambiguous=False, nonexistent="shift_forward")
    return t.value                                  # UTC nanoseconds


def active(stock, ts):
    """True if the kill switch is on for `stock` at time `ts` (announce <= ts < clear)."""
    starts, ends = _windows()[_check_stock(stock)]
    t = _scalar_ns(ts)
    i = int(np.searchsorted(starts, t, side="right")) - 1
    return bool(i >= 0 and t < ends[i])


def active_mask(stock, index):
    """Vectorised active(): bool array, one entry per timestamp of a DatetimeIndex / Series / datetime64 array."""
    starts, ends = _windows()[_check_stock(stock)]
    idx = pd.DatetimeIndex(index)
    if idx.tz is None:
        idx = idx.tz_localize(TZ, ambiguous=False, nonexistent="shift_forward")
    t = idx.tz_convert("UTC").as_unit("ns").asi8
    i = np.searchsorted(starts, t, side="right") - 1
    ok = i >= 0
    out = np.zeros(len(t), dtype=bool)
    out[ok] = t[ok] < ends[i[ok]]
    return out


def kill_flags(ts):
    """{stock: bool} for all four stocks at `ts`; plugs into inventory.risk_overrides(desired, stop_hit, kill_active)."""
    return {s: active(s, ts) for s in STOCKS}


def windows(stock):
    """The merged kill windows of one stock as a DataFrame with ET start / end (for reports and plots)."""
    starts, ends = _windows()[_check_stock(stock)]
    f = lambda a: pd.to_datetime(a, utc=True).tz_convert(TZ)       # noqa: E731
    return pd.DataFrame({"start_et": f(starts), "end_et": f(ends)})


# --------------------------------------------------------------------------------------------------
# Reports written next to the CSV
# --------------------------------------------------------------------------------------------------
def _session_summary():
    """Per stock and year: sessions touched / fully killed and the share of regular-session minutes (09:30-16:00) killed."""
    from src.lib.calendar import trading_days
    days = trading_days(MINUTE_DATA_START, MINUTE_DATA_END)
    open_off, close_off = pd.Timedelta(hours=9, minutes=30), pd.Timedelta(hours=16)
    w = _windows()
    rows = []
    for stock in STOCKS:
        starts, ends = w[stock]
        # windows as naive-ET nanoseconds are awkward; compare in UTC using each session's own UTC open/close
        per_year = {}
        for d in days:
            o = (d + open_off).tz_localize(TZ).value
            c = (d + close_off).tz_localize(TZ).value
            killed = 0
            for a, b in zip(starts, ends):
                lo, hi = max(a, o), min(b, c)
                if hi > lo:
                    killed += hi - lo
            y = per_year.setdefault(d.year, [0, 0, 0, 0])      # sessions, touched, fully, minutes killed
            y[0] += 1
            if killed > 0:
                y[1] += 1
            if killed >= (c - o):
                y[2] += 1
            y[3] += killed / 60e9
        for year, (n, touched, full, mins) in sorted(per_year.items()):
            rows.append(dict(stock=stock, year=year, sessions=n, sessions_touched=touched, sessions_fully_killed=full,
                             minutes_killed=round(mins), pct_of_session_minutes=round(100 * mins / (390 * n), 3)))
    return pd.DataFrame(rows)


def _daily_closes():
    d = pd.read_csv(ROOT / "data" / "ohlcv_daily.csv", usecols=["date", "ticker", "close"])
    d = d[d.ticker.isin(list(STOCKS))]
    return d.pivot(index="date", columns="ticker", values="close").sort_index()


def _diagnostics(table, closes):
    """Move of each (stock, event): last close at/before the announcement -> close of the clear day (hindsight, descriptive only)."""
    rets = closes.pct_change()
    rows = []
    for _, r in table.iterrows():
        a = pd.Timestamp(r.announce_ts_et)
        c = pd.Timestamp(r.clear_ts_et)
        if c < pd.Timestamp(closes.index[0]) or a > pd.Timestamp(closes.index[-1]) + pd.Timedelta(days=1):
            continue
        ref_day = a.normalize() if a >= a.normalize() + pd.Timedelta(hours=16) else a.normalize() - pd.Timedelta(days=1)
        ref = closes[r.stock].loc[:ref_day.strftime("%Y-%m-%d")].dropna()
        end = closes[r.stock].loc[:c.strftime("%Y-%m-%d")].dropna()
        if ref.empty or end.empty:
            continue
        inwin = rets[r.stock].loc[ref.index[-1]:end.index[-1]].iloc[1:]
        sig = rets[r.stock].loc[:ref.index[-1]].iloc[-20:].std()
        rows.append(dict(stock=r.stock, event_id=r.event_id, announce_ts_et=r.announce_ts_et, clear_ts_et=r.clear_ts_et,
                         sessions_in_window=len(inwin), ret_window=round(end.iloc[-1] / ref.iloc[-1] - 1, 4),
                         worst_day=round(inwin.min(), 4) if len(inwin) else np.nan,
                         best_day=round(inwin.max(), 4) if len(inwin) else np.nan,
                         sigma_daily_20=round(sig, 4),
                         worst_day_in_sigmas=round(inwin.abs().max() / sig, 1) if len(inwin) and sig > 0 else np.nan))
    return pd.DataFrame(rows)


def _not_killed(closes):
    rets = closes.pct_change()
    rows = []
    for stock, date, what, why, src_url in NOT_KILLED:
        r = rets[stock]
        sig = r.loc[:date].iloc[-21:-1].std()
        x = r.loc[date] if date in r.index else np.nan
        rows.append(dict(stock=stock, reaction_date=date, event=what, why_not_a_kill_event=why, day_return=round(x, 4),
                         sigma_daily_20=round(sig, 4), day_return_in_sigmas=round(x / sig, 1), source_url=src_url))
    return pd.DataFrame(rows)


def scan_halts(verbose=True):
    """Look for single-stock trading halts in the Nasdaq-venue minute bars: a gap of >= 20 minutes (MGM, WYNN) or >= 30 minutes
    (RRR, BYD: thinner on this venue) inside the regular session. A gap is 'explained' if it is on an early-close day (the venue
    goes quiet after 13:00) or on one of the market-wide circuit-breaker days; anything else would be a candidate halt.
    Result on the 2018-05..2026-09 data: no unexplained gap for any of the four stocks (written to halt_scan.csv)."""
    from src.lib.calendar import EARLY_CLOSES
    cb_days = {pd.Timestamp(e["announce"]).strftime("%Y-%m-%d") for e in EVENTS if e["kind"] == "market_halt"}
    rows = []
    for stock, thr in ("MGM", 20), ("WYNN", 20), ("RRR", 30), ("BYD", 30):
        m = pd.read_parquet(ROOT / "data" / "raw" / "databento" / "ohlcv-1m" / f"{stock}.parquet", columns=["ts", "rth"])
        m = m[m.rth].sort_values("ts")
        day = m.ts.dt.strftime("%Y-%m-%d")
        prev = m.ts.groupby(day).shift(1)
        gap = (m.ts - prev).dt.total_seconds() / 60
        hit = gap >= thr
        for ts, pv, g, d in zip(m.ts[hit], prev[hit], gap[hit], day[hit]):
            rows.append(dict(stock=stock, day=d, last_bar_before=pv.strftime("%H:%M"), next_bar=ts.strftime("%H:%M"),
                             gap_minutes=int(g), early_close_day=d in EARLY_CLOSES, circuit_breaker_day=d in cb_days))
    df = pd.DataFrame(rows)
    df["unexplained"] = ~(df.early_close_day | df.circuit_breaker_day)
    df.to_csv(OUT_DIR / "halt_scan.csv", index=False)
    if verbose:
        print(f"gaps found: {len(df)}  on early-close days: {int(df.early_close_day.sum())}  on circuit-breaker days: "
              f"{int(df.circuit_breaker_day.sum())}  unexplained (candidate single-stock halts): {int(df.unexplained.sum())}")
    return df


def build_all(verbose=True):
    """Write kill_events.csv and the three companion tables; print the headline numbers."""
    write_csv()
    _cache.clear()
    table = load_events()
    closes = _daily_closes()
    summary = _session_summary()
    summary.to_csv(OUT_DIR / "kill_summary.csv", index=False)
    diag = _diagnostics(table, closes)
    diag.to_csv(OUT_DIR / "event_diagnostics.csv", index=False)
    nk = _not_killed(closes)
    nk.to_csv(OUT_DIR / "considered_not_killed.csv", index=False)
    if verbose:
        print(f"events: {table.event_id.nunique()}  rows (stock x event): {len(table)}  -> {KILL_CSV}")
        print(table.groupby("stock").event_id.apply(lambda s: ", ".join(s)).to_string())
        print("\nkilled sessions by stock (all years):")
        print(summary.groupby("stock")[["sessions", "sessions_touched", "sessions_fully_killed", "minutes_killed"]].sum().to_string())
        print("\nby year (sessions touched):")
        print(summary.pivot(index="year", columns="stock", values="sessions_touched").fillna(0).astype(int).to_string())
        print("\nevent diagnostics (hindsight, descriptive):")
        print(diag.to_string(index=False))
    return table, summary, diag, nk


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Rebuild the kill-switch event list and its companion tables.")
    ap.add_argument("--scan-halts", action="store_true", help="also scan the minute bars for single-stock halts (about 1 minute)")
    args = ap.parse_args()
    build_all()
    if args.scan_halts:
        scan_halts()
