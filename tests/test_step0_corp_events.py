"""
Tester (round 1) checks for job "corp_events":
    data/corporate_events.csv and data/vegas_events.csv (written by src/step0i_events.py)

Spot values below were verified independently by the tester (Oct 2026):
  - Wynn Q1 2020 8-K press release (SEC, dated May 6 2020): dividend suspended.
  - Wynn Q1 2023 8-K press release (SEC, dated May 9 2023): dividend RESUMED ($0.25).
  - Caesars/Fertitta definitive agreement: $31.00, unaffected date 2026-02-25.
  - MGM 13D/A + press: People Inc. $48.30 proposal 2026-06-01, withdrawn 2026-09-23.
  - NFR 2016 ran Dec 1-10; NFR 2018 ran Dec 6-15 (NFR always starts on a Thursday).
  - NAB Show 2026 ran April 18-22 (exhibits 19-22).
  - CES 2022 was cut to Jan 5-7 (Omicron).
  - Chinese New Year dates 2015-2027 (standard lunar calendar).

Run:  python -m pytest tests/test_step0_corp_events.py -q
"""

import pandas as pd
import pytest

from src.config import DATA, CZR_LAST_DAY, LVS_NO_VEGAS_FROM

CORP = DATA / "corporate_events.csv"
VEGAS = DATA / "vegas_events.csv"


@pytest.fixture(scope="module")
def corp():
    return pd.read_csv(CORP, dtype=str, keep_default_na=False)


@pytest.fixture(scope="module")
def vegas():
    return pd.read_csv(VEGAS, dtype=str, keep_default_na=False)


def _row(df, prefix):
    hits = df[df["event"].str.startswith(prefix)]
    assert len(hits) == 1, f"expected exactly one row starting with {prefix!r}, got {len(hits)}"
    return hits.iloc[0]


# ---------------------------------------------------------------- structure
def test_files_exist():
    CORP.stat()        # FileNotFoundError: skipped without the private files (tests/conftest.py)
    VEGAS.stat()


def test_columns(corp, vegas):
    assert list(corp.columns) == ["ticker", "event", "start_date", "end_date",
                                  "exclude_flag", "note", "source",
                                  "announced_date", "announced_time_et", "announced_basis"]   # FX-D9
    assert list(vegas.columns) == ["event", "start_date", "end_date", "category",
                                   "expected_whale_draw", "source",
                                   "announced_date", "announced_time_et", "announced_basis"]


@pytest.mark.parametrize("which", ["corp", "vegas"])
def test_every_row_has_source_and_valid_dates(which, corp, vegas):
    df = corp if which == "corp" else vegas
    assert (df["source"].str.strip() != "").all()
    assert df["source"].str.contains("http").all()
    start = pd.to_datetime(df["start_date"], format="%Y-%m-%d")       # never blank
    end = pd.to_datetime(df["end_date"].replace("", None), format="%Y-%m-%d")
    ok = end.isna() | (end >= start)
    assert ok.all(), df[~ok]


def test_no_duplicates(corp, vegas):
    assert not corp.duplicated(["ticker", "event", "start_date"]).any()
    assert not vegas.duplicated(["event"]).any()
    assert not vegas.duplicated(["event", "start_date"]).any()


def test_allowed_values(corp, vegas):
    assert set(corp["exclude_flag"]) <= {"0", "1"}
    assert set(corp["ticker"]) <= {"MGM", "WYNN", "CZR", "RRR", "BYD", "LVS", "ALL"}
    assert set(vegas["category"]) <= {"sports", "convention", "holiday", "fight", "other"}
    assert set(vegas["expected_whale_draw"]) <= {"high", "medium", "low"}


# ---------------------------------------------------------------- corporate events
def test_mgm_people_bid_window(corp):
    r = corp[(corp.ticker == "MGM") & corp.event.str.contains("People")]
    assert len(r) == 1
    r = r.iloc[0]
    assert (r.start_date, r.end_date, r.exclude_flag) == ("2026-06-01", "2026-09-23", "1")
    assert "48.30" in r.note


def test_czr_takeover(corp):
    r = corp[(corp.ticker == "CZR") & corp.event.str.contains("Fertitta")].iloc[0]
    assert r.start_date == CZR_LAST_DAY == "2026-02-25"
    assert r.end_date == ""            # deal still pending as of 2026-10-03
    assert r.exclude_flag == "1"
    assert "31" in r.event


def test_lvs_sale(corp):
    r = corp[corp.ticker == "LVS"].iloc[0]
    assert r.start_date == LVS_NO_VEGAS_FROM == "2022-02-23"


def test_fixed_single_name_dates(corp):
    got = {(t, s) for t, s in zip(corp.ticker, corp.start_date)}
    for key in [("WYNN", "2018-01-26"),      # WSJ Steve Wynn report
                ("CZR", "2020-07-20"),       # Eldorado-Caesars close
                ("MGM", "2021-08-04"),       # VICI-MGP announced
                ("WYNN", "2020-05-06"),      # dividend suspension (SEC 8-K)
                ("ALL", "2020-03-17")]:      # Nevada casino closure
        assert key in got, key
    covid = corp[corp.ticker == "ALL"].iloc[0]
    assert covid.end_date == "2020-06-04"
    mgp = corp[(corp.ticker == "MGM") & corp.event.str.contains("Growth")].iloc[0]
    assert mgp.end_date == "2022-04-29"


def test_wynn_dividend_suspension_has_end_date(corp):
    # Wynn Q1 2023 press release (SEC 8-K, dated 2023-05-09) resumed the dividend.
    r = corp[(corp.ticker == "WYNN") & corp.event.str.contains("dividend", case=False)].iloc[0]
    assert r.end_date == "2023-05-09", "dividend was reinstated 2023-05-09; end_date must not be blank"


def test_named_tickers_have_events(corp):
    # spec: "Other material single-name events in 2015-2026 for MGM, WYNN, CZR, RRR, BYD"
    for t in ["MGM", "WYNN", "CZR", "RRR", "BYD"]:
        assert (corp.ticker == t).any(), f"no corporate events for {t}"


def test_mgm_oct1_2017_shooting_flagged(corp):
    # Route 91 mass shooting from Mandalay Bay (MGM property), 2017-10-01
    assert ((corp.ticker.isin(["MGM", "ALL"])) & (corp.start_date == "2017-10-01")).any()


# ---------------------------------------------------------------- vegas events
CNY = {2015: "2015-02-19", 2016: "2016-02-08", 2017: "2017-01-28", 2018: "2018-02-16",
       2019: "2019-02-05", 2020: "2020-01-25", 2021: "2021-02-12", 2022: "2022-02-01",
       2023: "2023-01-22", 2024: "2024-02-10", 2025: "2025-01-29", 2026: "2026-02-17",
       2027: "2027-02-06"}


@pytest.mark.parametrize("year,date", sorted(CNY.items()))
def test_cny(vegas, year, date):
    assert _row(vegas, f"Chinese New Year {year}").start_date == date


def test_yearly_coverage(vegas):
    for prefix in ["CES ", "Labor Day weekend ", "China Golden Week", "New Year's Eve ",
                   "SEMA Show "]:
        years = pd.to_datetime(vegas.loc[vegas.event.str.startswith(prefix), "start_date"]).dt.year
        assert set(range(2015, 2027)) <= set(years), prefix
    nfr_years = set(pd.to_datetime(vegas.loc[vegas.event.str.startswith("National Finals Rodeo"),
                                             "start_date"]).dt.year)
    assert nfr_years == set(range(2015, 2027)) - {2020}      # 2020 held in Texas


def test_labor_day_is_first_monday_of_september(vegas):
    for _, r in vegas[vegas.event.str.startswith("Labor Day weekend")].iterrows():
        end = pd.Timestamp(r.end_date)
        assert end.month == 9 and end.weekday() == 0 and end.day <= 7, r.event
        assert (end - pd.Timestamp(r.start_date)).days == 2


def test_nye_is_dec31(vegas):
    for _, r in vegas[vegas.event.str.startswith("New Year's Eve")].iterrows():
        assert r.start_date[5:] == "12-31"


def test_nfr_starts_thursday_and_runs_10_days(vegas):
    for _, r in vegas[vegas.event.str.startswith("National Finals Rodeo")].iterrows():
        s, e = pd.Timestamp(r.start_date), pd.Timestamp(r.end_date)
        assert s.weekday() == 3, f"{r.event} starts {s.date()} ({s.day_name()}), NFR starts Thursday"
        assert (e - s).days == 9, r.event


def test_nfr_spot_values(vegas):
    assert _row(vegas, "National Finals Rodeo (NFR) 2016").start_date == "2016-12-01"
    assert _row(vegas, "National Finals Rodeo (NFR) 2018").start_date == "2018-12-06"
    assert _row(vegas, "National Finals Rodeo (NFR) 2024").start_date == "2024-12-05"


def test_march_madness_starts_thursday(vegas):
    for _, r in vegas[vegas.event.str.startswith("March Madness")].iterrows():
        s = pd.Timestamp(r.start_date)
        expected = 4 if s.year == 2021 else 3    # 2021 bubble started Friday
        assert s.weekday() == expected, r.event


def test_convention_spot_values(vegas):
    assert _row(vegas, "NAB Show 2026").start_date == "2026-04-18"
    assert _row(vegas, "NAB Show 2026").end_date == "2026-04-22"
    assert _row(vegas, "CES 2025").start_date == "2025-01-07"
    assert _row(vegas, "CES 2022").end_date == "2022-01-07"      # cut short (Omicron)
    assert _row(vegas, "CES 2024").start_date == "2024-01-09"


def test_sports_and_fight_spot_values(vegas):
    assert _row(vegas, "Super Bowl LVIII").start_date == "2024-02-11"
    assert _row(vegas, "F1 Las Vegas Grand Prix 2023").end_date == "2023-11-18"
    assert _row(vegas, "F1 Las Vegas Grand Prix 2024").end_date == "2024-11-23"
    assert _row(vegas, "F1 Las Vegas Grand Prix 2025").end_date == "2025-11-22"
    assert _row(vegas, "Mayweather vs. Pacquiao").start_date == "2015-05-02"
    assert _row(vegas, "Mayweather vs. McGregor").start_date == "2017-08-26"
    assert _row(vegas, "UFC 229").start_date == "2018-10-06"


# ================================================================ round-2 tester additions
# Independently re-verified (Oct 2026) against SEC EDGAR full-text search / exhibits:
#   - LVS EX-99.1 (acc 0001300514-22-000023) "Sands Completes Sale of The Venetian Resort",
#     dated LAS VEGAS, February 23, 2022.
#   - RRR EX-99.1 (acc 0001564590-21-023007) Palms sale to San Manuel, $650M, May 4, 2021.
#   - WYNN 8-K filed 2020-05-06 (acc 0001174922-20-000082): "suspended its quarterly
#     dividend program"; Q1 2020 dividends declared $1.00 vs $0.75.
#   - MGM EX-99.1 (acc 0001193125-23-233855) cybersecurity statement dated Sept 12, 2023.
#   - CZR 8-K "Date of earliest event reported: July 20, 2020" (Eldorado/Caesars close).
#   - BYD/Flutter FanDuel sale agreed 2025-07-10, closed 2025-07-31 (press).
#   - People Inc. $48.30 proposal 2026-06-01 (CNBC/PRNewswire), withdrawn Wed 2026-09-23.
#   - China National Day holiday: 2017 was Oct 1-8 (combined with Mid-Autumn, Oct 4).

def test_sec_verified_corp_spot_values(corp):
    def one(ticker, text):
        r = corp[(corp.ticker == ticker) & corp.event.str.contains(text, case=False)]
        assert len(r) == 1, (ticker, text, len(r))
        return r.iloc[0]
    assert one("RRR", "Palms").start_date == "2021-05-04"
    byd = one("BYD", "FanDuel")
    assert (byd.start_date, byd.end_date) == ("2025-07-10", "2025-07-31")
    assert one("MGM", "cyber").start_date[:7] == "2023-09"
    eld = one("CZR", "Eldorado")
    assert (eld.start_date, eld.end_date) == ("2020-07-20", "2020-07-20")
    assert one("WYNN", "misconduct").end_date == "2018-02-06"     # Steve Wynn resigned


def test_exclude_flags(corp):
    # the three takeover/exit windows and the COVID closure are the exclusion windows
    flagged = set(corp.loc[corp.exclude_flag == "1", "ticker"])
    assert flagged == {"MGM", "CZR", "LVS", "ALL"}


# URLs that were checked and are dead (404 / 400, no Wayback snapshot). Each row must
# carry at least one working source; prefer the SEC EX-99.1 links listed above.
DEAD_URLS = [
    "https://www.redrockresorts.com/news/red-rock-resorts-announces-sale-of-palms-casino-resort/",
    "https://www.sands.com/news/press/sands-completes-sale-of-the-venetian-resort-in-las-vegas/",
    "https://www.wynnresorts.com/press-releases/wynn-resorts-reports-first-quarter-2023-results/",
]


def test_no_known_dead_source_urls(corp):
    for u in DEAD_URLS:
        assert not corp.source.str.contains(u, regex=False).any(), f"dead source URL: {u}"


GOLDEN_WEEK = {  # State Council National Day holiday (official days off)
    2015: ("2015-10-01", "2015-10-07"), 2016: ("2016-10-01", "2016-10-07"),
    2017: ("2017-10-01", "2017-10-08"), 2018: ("2018-10-01", "2018-10-07"),
    2019: ("2019-10-01", "2019-10-07"), 2020: ("2020-10-01", "2020-10-08"),
    2021: ("2021-10-01", "2021-10-07"), 2022: ("2022-10-01", "2022-10-07"),
    2023: ("2023-09-29", "2023-10-06"), 2024: ("2024-10-01", "2024-10-07"),
    2025: ("2025-10-01", "2025-10-08"), 2026: ("2026-10-01", "2026-10-07"),
}


@pytest.mark.parametrize("year,dates", sorted(GOLDEN_WEEK.items()))
def test_golden_week(vegas, year, dates):
    r = _row(vegas, f"China Golden Week (National Day holiday) {year}")
    assert (r.start_date, r.end_date) == dates


def test_more_fixed_event_dates(vegas):
    exp = {"CES 2015": "2015-01-06", "CES 2018": "2018-01-09", "CES 2020": "2020-01-07",
           "CES 2026": "2026-01-06", "SEMA Show 2017": "2017-10-31", "SEMA Show 2024": "2024-11-05",
           "ConExpo-Con/Agg 2020": "2020-03-10", "ConExpo-Con/Agg 2026": "2026-03-03",
           "NAB Show 2025": "2025-04-05", "UFC 196": "2016-03-05", "UFC 264": "2021-07-10",
           "Canelo Alvarez vs. Terence Crawford": "2025-09-13",
           "Tyson Fury vs. Deontay Wilder II ": "2020-02-22"}
    for prefix, d in exp.items():
        assert _row(vegas, prefix).start_date == d, prefix
    # no physical-Vegas event in years it did not happen
    assert not vegas.event.str.startswith("NAB Show 2020").any()
    assert not vegas.event.str.startswith("NAB Show 2021").any()
    assert not vegas.event.str.contains("March Madness.*2020").any()


def test_one_lunar_new_year_per_calendar_year(vegas):
    cny = vegas[vegas.event.str.startswith("Chinese New Year")]
    d = pd.to_datetime(cny.start_date)
    assert d.dt.year.is_unique and d.dt.month.isin([1, 2]).all()
    assert ((d.dt.month == 1) & (d.dt.day >= 21) | (d.dt.month == 2) & (d.dt.day <= 20)).all()


# ================================================================ round-3 tester additions
# Independently re-verified (2026-10-03) from primary sources:
#   - People Inc. Schedule 13D/A on MGM (acc 0001104659-26-110214, accepted 2026-09-24 12:02 ET):
#     "On September 23, 2026, People announced that it has withdrawn ..." (Date of Event 09/23/2026);
#     CNBC 2026-09-24: MGM shares down ~11% on Thursday (the next session).
#   - WSJ report that MGM is discussing a bid for People: 2026-09-24 (Bloomberg/Reuters wires).
#   - CZR 8-K (acc 0001193125-26-242995, accepted 2026-05-28 07:23 ET): merger agreement with
#     Fertitta Gaming Holdco dated May 27, 2026, $31.00 cash (+ ticking fee after 2027-06-26).
#   - CZR 8-K item 5.07 filed 2026-09-23: special meeting held Tue 2026-09-22 approved the merger.
#   - BYD 8-K item 1.01 (agreement July 10, 2025) and item 2.01 (closed July 31, 2025).
#   - WYNN 8-K accepted 2020-05-06 16:09 ET item 8.01: "suspended its quarterly dividend program".
#   - Benzinga/FT: CZR +19% on Thu 2026-02-26 on the FT Fertitta report -> 2026-02-25 unaffected.

import subprocess
import sys


def test_mgm_role_reversal_row(corp):
    r = corp[(corp.ticker == "MGM") & corp.event.str.contains("reversed bid", case=False)]
    assert len(r) == 1
    r = r.iloc[0]
    assert (r.start_date, r.end_date, r.exclude_flag) == ("2026-09-24", "", "0")


def test_people_bid_window_sources_and_timing(corp):
    r = corp[(corp.ticker == "MGM") & corp.event.str.contains("People")].iloc[0]
    assert "prnewswire.com" in r.source                # MGM's own 2026-06-01 confirmation
    # bid window ends on the announcement day (after-hours); reaction day is the next day
    assert pd.Timestamp(r.end_date).day_name() == "Wednesday"
    # only open-ended rows are the still-pending CZR deal and the open MGM role-reversal talk
    open_rows = corp[corp.end_date == ""]
    assert sorted(open_rows.ticker) == ["CZR", "MGM"]


def test_takeover_and_exclusion_windows_are_pre_or_in_holdout(corp):
    # the 2026 M&A windows must not leak into the 2015-2024 evaluation sample
    for t, txt in [("MGM", "People"), ("CZR", "Fertitta")]:
        r = corp[(corp.ticker == t) & corp.event.str.contains(txt)].iloc[0]
        assert r.start_date >= "2025-01-01"


def test_vegas_sports_spot_values(vegas):
    exp = {"F1 Las Vegas Grand Prix 2023": ("2023-11-16", "2023-11-18"),
           "F1 Las Vegas Grand Prix 2024": ("2024-11-21", "2024-11-23"),
           "F1 Las Vegas Grand Prix 2025": ("2025-11-20", "2025-11-22"),
           "Super Bowl LVIII": ("2024-02-11", "2024-02-11"),
           "National Finals Rodeo (NFR) 2025": ("2025-12-04", "2025-12-13"),
           "Mayweather vs. Pacquiao": ("2015-05-02", "2015-05-02"),
           "SEMA Show 2025": ("2025-11-04", "2025-11-07")}
    for prefix, dates in exp.items():
        r = _row(vegas, prefix)
        assert (r.start_date, r.end_date) == dates, prefix


def test_each_year_has_core_recurring_events(vegas):
    for y in range(2015, 2027):
        for name in ["CES", "Chinese New Year", "Labor Day weekend",
                     "China Golden Week", "New Year's Eve"]:
            hits = vegas[vegas.event.str.startswith(name) & vegas.start_date.str.startswith(str(y))]
            if name == "China Golden Week" and y == 2023:
                hits = vegas[vegas.event.str.startswith(name) & vegas.event.str.endswith("2023")]
            assert len(hits) == 1, (name, y, len(hits))


def test_script_is_deterministic(tmp_path):
    before = (CORP.read_bytes(), VEGAS.read_bytes())
    res = subprocess.run([sys.executable, "-m", "src.step0i_events"],
                         cwd=str(CORP.parent.parent), capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert (CORP.read_bytes(), VEGAS.read_bytes()) == before
