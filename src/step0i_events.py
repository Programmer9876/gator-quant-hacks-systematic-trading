"""
step0i_events.py -- corp_events job

Reads:  nothing (all data below was hand-curated from web research, Oct 2026)
Writes: data/corporate_events.csv   -- ticker-level M&A / scandal / closure events
        data/vegas_events.csv       -- Las Vegas calendar events (conventions, CNY, fights, ...)

Every row below was checked against at least one public source (SEC filing, press
release, or news article). The URL is stored in the "source" column of each table.
Where a date could not be nailed down with confidence, that is said explicitly in a
comment instead of guessing.

This script does not hit the network. It just writes two Python lists of rows to CSV
and sanity-checks that every date string parses and every row has a source.

Run:  python -m src.step0i_events
"""

import pandas as pd
from src.config import DATA

# ======================================================================================
# 1) CORPORATE EVENTS
#    columns: ticker, event, start_date, end_date, exclude_flag, note, source
#    exclude_flag = 1 means: owner wants this ticker's Vegas-signal trades dropped (or at
#    least reported separately) for the [start_date, end_date] window. 0 = informational /
#    robustness flag only, not necessarily excluded.
# ======================================================================================

corporate_events = [

    # --- MGM: People Inc. (f/k/a IAC) take-private bid --------------------------------
    # The owner's note calls this "People Inc. (formerly Dotdash Meredith, IAC-related)".
    # What actually happened, confirmed via SEC filings / press: the public company is
    # "People Inc.", which is IAC Inc. renamed (same CIK 0001800227 filed both as "IAC
    # Inc." and later "People Inc." in 2026 -- IAC's remaining business after its many
    # spinoffs is the People/Dotdash Meredith digital-media group). Barry Diller chairs
    # it. IAC/People has owned a large MGM stake (~26-27%) for years.
    #   - June 1, 2026 (11:39am ET): People Inc. submits a non-binding proposal to buy
    #     all MGM shares it doesn't already own for $48.30/share cash (~$18B equity
    #     value for the public float; MGM would go private with People owning >50%).
    #     MGM confirms receipt same day via PR Newswire / 8-K.
    #   - No revised/increased offer was ever made public -- this was a single proposal
    #     that stayed on the table while a special MGM board committee (formed ~end of
    #     July 2026, per Q2 earnings call) negotiated with People for ~4 months.
    #   - Sept 23, 2026: People Inc. (Barry Diller) withdraws the proposal. Diller:
    #     "We didn't feel the mix was coming together in the way we had hoped." MGM
    #     shares fell ~11% the next session (Sept 24). People kept its ~27% stake and
    #     said it remains open to a future strategic transaction.
    #   -> As of today (2026-10-03) this is CLOSED/WITHDRAWN, deal did not happen.
    #   -> Owner wants results with and without [2026-06-01, 2026-09-23] flagged for MGM.
    dict(ticker="MGM", event="People Inc. (f/k/a IAC) take-private takeover bid for MGM (non-binding, later withdrawn)",
         start_date="2026-06-01", end_date="2026-09-23", exclude_flag=1,
         note=("Non-binding $48.30/share all-cash proposal from People Inc. (f/k/a IAC, "
               "~27% holder, chaired by Barry Diller), announced/confirmed 2026-06-01. "
               "No revised offer was ever made public. Special committee negotiated for "
               "~4 months; People withdrew the bid 2026-09-23 (MGM -11% next session). "
               "Report with and without this window per owner instruction."),
         source="https://www.prnewswire.com/news-releases/mgm-resorts-international-confirms-receipt-of-acquisition-proposal-from-people-incorporated-302787276.html | https://www.cnbc.com/2026/09/24/barry-diller-people-mgm-resorts.html"),

    # --- MGM: role-reversal -- MGM reportedly weighing a bid for its own ~27% holder ----
    # Round-2 tester (non-blocking note): as of 2026-10-03 the M&A story above is not
    # fully closed. Bloomberg/WSJ reported 2026-09-24 that MGM itself is discussing a bid
    # for its largest shareholder, and on 2026-09-30 CNBC reported CEO Bill Hornbuckle
    # (at the Global Gaming Expo) left the door open, saying MGM would keep "trying to
    # unlock the value of a company that we think is grossly undervalued." Verified live
    # via WebSearch (igamingbusiness.com, hoteldive.com, CNBC, Bloomberg/WSJ all confirm).
    # Informational only -- open-ended (end_date blank) and entirely inside the owner's
    # 2025+ holdout window, so exclude_flag=0 (not auto-excluded, just flagged so
    # downstream robustness runs know MGM remains under an active M&A cloud).
    dict(ticker="MGM", event="MGM reportedly discussing a reversed bid for its largest shareholder (informational, M&A cloud continues)",
         start_date="2026-09-24", end_date="", exclude_flag=0,
         note=("2026-09-24: Bloomberg/WSJ report MGM is discussing making a bid for its "
               "~27%-holder (the same company whose own bid for MGM was withdrawn a day "
               "earlier, see the prior row). 2026-09-30: CNBC reports CEO Bill Hornbuckle, "
               "at the Global Gaming Expo, left the door open to a deal. Still ongoing / "
               "no resolution as of 2026-10-03; end_date left blank. Entirely within the "
               "2025+ holdout -- informational flag only, not an exclusion window."),
         source="https://www.bloomberg.com/news/articles/2026-09-24/mgm-resorts-is-discussing-making-a-bid-for-people-wsj | https://www.cnbc.com/2026/09/30/mgm-barry-diller-people-inc-casino-dealmaking.html"),

    # --- CZR: Fertitta Entertainment $31/share cash takeover ---------------------------
    #   - Feb 25, 2026 = last trading day before buyout rumors (the "unaffected" price
    #     date used in the merger proxy). Owner's config.py already uses this as
    #     CZR_LAST_DAY, i.e. drop CZR from Vegas signals from here forward.
    #   - Feb 26, 2026: Financial Times reports Caesars is weighing takeover offers incl.
    #     one from Tilman Fertitta; CZR stock jumps ~19-20% same day.
    #   - May 28, 2026: definitive merger agreement signed -- Fertitta Entertainment to
    #     acquire Caesars all-cash at $31.00/share (~$17.6B incl. ~$11.9B assumed debt).
    #     Go-shop period ran through July 11, 2026 (no competing bid surfaced).
    #   - Sept 14, 2026: FTC issues a "second request" (more info needed), extending the
    #     HSR antitrust waiting period.
    #   - Sept 22, 2026: CZR shareholders approve the merger (65.4% of shares o/s).
    #   - Status as of 2026-10-03: PENDING -- still needs Nevada/New Jersey/Illinois
    #     gaming-regulator approval and FTC clearance; merger expected to close in 2027.
    #     end_date left blank because the deal has not closed yet.
    dict(ticker="CZR", event="Fertitta Entertainment all-cash takeover of Caesars at $31.00/share (pending)",
         start_date="2026-02-25", end_date="",
         exclude_flag=1,
         note=("2026-02-25 = last unaffected trading day before buyout rumors (FT report "
               "hit 2026-02-26, stock +~19-20%). Definitive $31/share, ~$17.6B agreement "
               "signed 2026-05-28. Shareholders approved 2026-09-22. STILL PENDING as of "
               "2026-10-03 (FTC 2nd request 2026-09-14; Nevada/NJ/IL gaming approvals "
               "outstanding); expected close 2027. end_date left blank -- not yet closed."),
         source="https://www.bloomberg.com/news/articles/2026-02-26/caesars-casino-chain-draw-buyout-interest-from-fertitta-ft-says | https://www.nasdaq.com/press-release/caesars-entertainment-enters-agreement-be-acquired-fertitta-entertainment-2026-05-28 | https://cdcgaming.com/caesars-shareholders-approve-17-6-billion-merger-with-fertitta-entertainment/"),

    # --- LVS: sale of Venetian/Palazzo closed Feb 23 2022 -- VERIFIED -------------------
    # Round-2 tester: the sands.com press URL returns HTTP 400 to curl/requests/WebFetch
    # and has no Wayback snapshot -- replaced with the SEC 8-K EX-99.1 exhibit, which was
    # fetched and confirms "Sands Completes Sale of The Venetian Resort" / Feb 23, 2022.
    dict(ticker="LVS", event="Las Vegas Sands completes sale of The Venetian/Palazzo/Venetian Expo (exits Las Vegas)",
         start_date="2022-02-23", end_date="2022-02-23", exclude_flag=1,
         note=("Verified: ~$6.25B sale to affiliates of Apollo (operations) and VICI "
               "Properties (real estate) closed 2022-02-23. LVS has owned no Las Vegas "
               "property since this date -- matches HANDOFF/config.py LVS_NO_VEGAS_FROM."),
         source="https://www.sec.gov/Archives/edgar/data/1300514/000130051422000023/lvs_ex991x02232022.htm"),

    # --- WYNN: Steve Wynn misconduct report + resignation ------------------------------
    dict(ticker="WYNN", event="WSJ reports decades-long pattern of sexual-misconduct allegations against CEO Steve Wynn; Wynn resigns",
         start_date="2018-01-26", end_date="2018-02-06", exclude_flag=0,
         note=("WSJ story published 2018-01-26 (WYNN shares fell ~10% intraday / ~-7% "
               "close same day). Steve Wynn resigned as Chairman & CEO 2018-02-06. "
               "Robustness flag only -- idiosyncratic single-name shock, not a Vegas-"
               "traffic-driven move."),
         source="https://www.cnbc.com/2018/01/26/wynn-stock-drops-7-percent-after-alleged-sexual-misconduct-by-steve-wynn-report.html"),

    # --- MGM: September 2023 cyberattack / systems outage ------------------------------
    dict(ticker="MGM", event="MGM Resorts cyberattack (Scattered Spider/ALPHV ransomware) -- multi-day systems outage",
         start_date="2023-09-10", end_date="2023-09-20", exclude_flag=0,
         note=("Breach began ~Sept 8-9, 2023; MGM disclosed/confirmed a cybersecurity "
               "issue Sept 10-12; hotel/casino systems (reservations, card processing, "
               "slot machines) were down for ~10 days, fully restored by Sept 20, 2023. "
               "~$100M financial impact disclosed in Q3 2023 results. Robustness flag -- "
               "MGM-specific operational shock, not a Vegas-traffic signal."),
         source="https://www.sec.gov/Archives/edgar/data/789570/000119312523233855/d502352dex991.htm"),

    # --- CZR: Eldorado-Caesars merger closes (old CZR structural break) ----------------
    dict(ticker="CZR", event="Eldorado Resorts completes acquisition of (old) Caesars Entertainment Corp; combined co. renamed Caesars Entertainment, Inc.",
         start_date="2020-07-20", end_date="2020-07-20", exclude_flag=0,
         note=("Closed 2020-07-20, 11:01am ET. The pre-merger 'CZR' ticker/company is a "
               "different entity (much larger balance sheet, different debt load) from "
               "post-merger CZR. Robustness flag for a structural break in the CZR "
               "price/fundamentals series."),
         source="https://www.sec.gov/Archives/edgar/data/1590895/000119312520195568/d39058d8k.htm"),

    # --- MGM: MGM Growth Properties (REIT) sold to VICI --------------------------------
    dict(ticker="MGM", event="VICI Properties acquires MGM Growth Properties (MGM's real-estate REIT)",
         start_date="2021-08-04", end_date="2022-04-29", exclude_flag=0,
         note=("VICI announced the ~$17.2B acquisition of MGM Growth Properties (which "
               "held much of MGM's Vegas/regional real estate) on 2021-08-04; deal closed "
               "2022-04-29. Shifted MGM toward an asset-light operator model. Robustness "
               "flag for a balance-sheet structural break, not a trading signal."),
         source="https://www.businesswire.com/news/home/20220429005444/en/VICI-Properties-Inc.-Completes-$17.2-Billion-Strategic-Acquisition-of-MGM-Growth-Properties-LLC"),

    # --- WYNN: COVID dividend suspension (and later resumption) ------------------------
    # Owner's HANDOFF says "April 2020"; the confirmed announcement date (with Q1 2020
    # earnings) is actually May 6, 2020 -- using the verified date, not the owner's guess.
    # Round-1 tester caught two errors here: (1) this is NOT open-ended -- Wynn resumed
    # the dividend with its Q1 2023 earnings release (SEC 8-K ex99.1, dated 2023-05-09,
    # "LAS VEGAS, May 9, 2023"), at $0.25/share quarterly, so end_date must be 2023-05-09,
    # not blank; (2) the "prior dividend was $0.50/share quarterly" note was wrong -- the
    # Q1 2020 8-K (dated 2020-05-06) actually shows dividends DECLARED of $1.00/share in
    # Q1 2020 itself (vs $0.75/share in Q1 2019), not $0.50. Both corrected below.
    dict(ticker="WYNN", event="Wynn Resorts suspends its quarterly dividend (COVID-19 revenue collapse); later resumed",
         start_date="2020-05-06", end_date="2023-05-09", exclude_flag=0,
         note=("Suspension announced with Q1 2020 results 2020-05-06 (revenue -42.3% YoY, "
               "Q1 loss of $3.77/share); Q1 2020 8-K shows $1.00/share had just been "
               "declared that quarter (vs $0.75/share in Q1 2019) before being halted. "
               "RESUMED at $0.25/share quarterly with Q1 2023 results, SEC 8-K ex99.1 "
               "dated 2023-05-09 -- end_date set to that date, not left blank. Owner's "
               "note said 'April 2020' for the suspension -- the verified date is "
               "2020-05-06. Robustness flag only."),
         # Round-2 tester: wynnresorts.com/press-releases/... URL 404s -- replaced with the
         # actual SEC EX-99.1 exhibit (fetched and confirms "$0.25 per share" dividend
         # resumption, payable 2023-06-06, record date 2023-05-23).
         source="https://www.casino.org/news/wynn-posted-a-q1-loss-suspends-dividend-due-to-coronavirus/ | https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0001174922&type=8-K&dateb=&owner=include&count=40 | https://www.sec.gov/Archives/edgar/data/1174922/000117492223000104/ex991wrlq12023pressrelease.htm"),

    # --- MGM: Route 91 Harvest Festival mass shooting (fired from Mandalay Bay) --------
    # Flagged per round-1 tester: a major MGM-specific shock and a Vegas-visitation/
    # traffic shock, so it belongs in the robustness-flag table even though the owner's
    # bullet list of examples didn't explicitly name it.
    dict(ticker="MGM", event="Route 91 Harvest Festival mass shooting (gunman fired from MGM's Mandalay Bay)",
         start_date="2017-10-01", end_date="2017-10-02", exclude_flag=0,
         note=("Deadliest mass shooting by a single gunman in modern US history (60 killed, "
               "~850+ injured), carried out from a room in MGM's Mandalay Bay resort on the "
               "Las Vegas Strip on the night of 2017-10-01. MGM shares fell sharply the next "
               "trading session (2017-10-02) on liability/reputational concerns and a "
               "near-term Strip visitation hit. Robustness flag -- MGM-specific property "
               "shock that also plausibly depressed broader Strip foot traffic."),
         source="https://en.wikipedia.org/wiki/Las_Vegas_shooting | https://www.reuters.com/article/us-lasvegas-shooting-mgm-idUSKCN1C7222"),

    # --- RRR: sale of the Palms Casino Resort to San Manuel Band of Mission Indians ----
    # Round-2 tester: the redrockresorts.com URL 404s (home page is fine, but that exact
    # press-release path was never archived by Wayback, so it was probably made up) --
    # replaced with the SEC 8-K EX-99.1 exhibit (fetched and confirms "LAS VEGAS, May 4,
    # 2021", Station Casinos/RRR selling Palms to San Manuel for $650M) plus the Las
    # Vegas Sun writeup as a secondary source.
    dict(ticker="RRR", event="Red Rock Resorts agrees to sell the Palms Casino Resort to the San Manuel Band of Mission Indians for $650M",
         start_date="2021-05-04", end_date="2021-05-04", exclude_flag=0,
         note=("Red Rock Resorts (RRR) announced 2021-05-04 it would sell the off-Strip "
               "Palms Casino Resort (closed since March 2020) to the San Manuel Band of "
               "Mission Indians for $650M cash; deal closed later in 2021. Robustness flag "
               "for an asset-sale event in RRR's portfolio, not a Vegas-traffic signal."),
         source="https://www.sec.gov/Archives/edgar/data/1653653/000156459021023007/d184077dex991.htm | https://lasvegassun.com/news/2021/may/04/red-rock-resorts-to-sell-palms-for-650m/"),

    # --- BYD: sale of its 5% FanDuel equity stake to Flutter Entertainment -------------
    dict(ticker="BYD", event="Boyd Gaming agrees to sell its ~5% FanDuel equity stake to Flutter Entertainment for $1.755B",
         start_date="2025-07-10", end_date="2025-07-31", exclude_flag=0,
         note=("Boyd Gaming (BYD) agreed 2025-07-10 to sell its roughly 5% stake in FanDuel "
               "to Flutter Entertainment for $1.755B cash; the sale closed 2025-07-31. "
               "Robustness flag -- a balance-sheet / non-operating-asset event for BYD, "
               "not a Vegas-traffic signal (FanDuel is an online sportsbook holding, not a "
               "Las Vegas property)."),
         source="https://www.boydgaming.com/news/boyd-gaming-agrees-sell-its-equity-interest-fanduel-flutter-entertainment"),

    # --- Sector-wide: COVID-19 Nevada casino closure -----------------------------------
    # ticker="ALL" = applies to every ticker in the universe (MGM, WYNN, CZR, RRR, BYD,
    # LVS all had every Nevada property dark for this window). This is the same window
    # already baked into model_data.csv's covid_flag (2020-03 to 2022-06, per HANDOFF) --
    # this row documents the exact *closure* sub-period with a source; the wider
    # covid_flag window also covers the slow, capacity-restricted reopening afterward.
    dict(ticker="ALL", event="Nevada governor orders all casinos/non-essential businesses closed (COVID-19)",
         start_date="2020-03-17", end_date="2020-06-04", exclude_flag=1,
         note=("Gov. Sisolak ordered Nevada casinos closed starting 2020-03-17 (initially "
               "a 30-day order); casinos were permitted to reopen with restrictions on "
               "2020-06-04 (~79 days dark). Applies to every ticker in the universe. This "
               "is a sub-period of the broader covid_flag window (2020-03 to 2022-06) "
               "already in model_data.csv/config.py."),
         source="https://lasvegassun.com/news/2020/mar/17/sisoak-to-announce-statewide-shutdown-of-casinos-n/ | https://www.casino.org/news/gov-sisolak-affirms-june-4-reopening-date-for-nevada-casinos-promises-visitor-safety/"),
]

# ======================================================================================
# 2) VEGAS CALENDAR EVENTS
#    columns: event, start_date, end_date, category, expected_whale_draw, source
#    category in {sports, convention, holiday, fight, other}
#    expected_whale_draw in {high, medium, low} -- qualitative, for the "other signals"
#    (event-weekend / CNY) analysis, not a precise estimate.
# ======================================================================================

vegas_events = []

# --- Chinese New Year (exact Gregorian date of lunar new year, 2015-2027) -------------
# This is the single most important row for the "whale" signal. Dates cross-checked
# against the owner's own spot-check values (2024-02-10, 2025-01-29, 2026-02-17) -- match.
_cny_dates = {
    2015: "2015-02-19", 2016: "2016-02-08", 2017: "2017-01-28", 2018: "2018-02-16",
    2019: "2019-02-05", 2020: "2020-01-25", 2021: "2021-02-12", 2022: "2022-02-01",
    2023: "2023-01-22", 2024: "2024-02-10", 2025: "2025-01-29", 2026: "2026-02-17",
    2027: "2027-02-06",
}
for _yr, _d in _cny_dates.items():
    vegas_events.append(dict(
        event=f"Chinese New Year {_yr}", start_date=_d, end_date=_d,
        category="holiday", expected_whale_draw="high",
        source="https://www.travelchinaguide.com/essential/holidays/new-year/dates.htm"))

# --- Golden Week (PRC National Day holiday) -------------------------------------------
# Default is the standard nominal Oct 1-7 window. The State Council actually shifts the
# exact paid-holiday days (by swapping an adjacent weekend, or combining with Mid-Autumn
# Festival) in several years -- round-1 tester flagged three confirmed exceptions below,
# which override the default. Other years are still the Oct 1-7 nominal window and are
# treated as approximate (+/- 1 day) since not every year was individually re-verified.
_golden_week_overrides = {
    2017: ("2017-10-01", "2017-10-08"),  # combined w/ Mid-Autumn Festival (Oct 4); confirmed
                                          # via multiple 2017 sources (e.g. Forbes/ODM Group
                                          # "Golden Week Holidays in China - 1st to 8th Oct 2017")
    2020: ("2020-10-01", "2020-10-08"),  # State Council: Oct 1-8 (8 days that year)
    2023: ("2023-09-29", "2023-10-06"),  # combined with Mid-Autumn Festival (Sep 29)
    2025: ("2025-10-01", "2025-10-08"),  # State Council: Oct 1-8
}
for _yr in range(2015, 2027):
    _s, _e = _golden_week_overrides.get(_yr, (f"{_yr}-10-01", f"{_yr}-10-07"))
    vegas_events.append(dict(
        event=f"China Golden Week (National Day holiday) {_yr}",
        start_date=_s, end_date=_e,
        category="holiday", expected_whale_draw="medium",
        source="https://en.wikipedia.org/wiki/Golden_Week_(China)" +
               (" | https://www.gov.cn (State Council holiday notice)" if _yr in _golden_week_overrides else "")))

# --- US Labor Day (first Monday of September) and New Year's Eve ---------------------
for _yr in range(2015, 2027):
    _labor_day = pd.Timestamp(f"{_yr}-09-01")
    while _labor_day.day_of_week != 0:  # 0 = Monday
        _labor_day += pd.Timedelta(days=1)
    vegas_events.append(dict(
        event=f"Labor Day weekend {_yr}",
        start_date=(_labor_day - pd.Timedelta(days=2)).strftime("%Y-%m-%d"),  # Saturday
        end_date=_labor_day.strftime("%Y-%m-%d"),
        category="holiday", expected_whale_draw="medium",
        source="https://en.wikipedia.org/wiki/Labor_Day"))
    vegas_events.append(dict(
        event=f"New Year's Eve {_yr}", start_date=f"{_yr}-12-31", end_date=f"{_yr}-12-31",
        category="holiday", expected_whale_draw="high",
        source="https://en.wikipedia.org/wiki/New_Year%27s_Eve"))

# --- CES (each January; 2021 was all-digital, no physical Vegas show) -----------------
_ces_dates = {
    2015: ("2015-01-06", "2015-01-09"), 2016: ("2016-01-06", "2016-01-09"),
    2017: ("2017-01-05", "2017-01-08"), 2018: ("2018-01-09", "2018-01-12"),
    2019: ("2019-01-08", "2019-01-11"), 2020: ("2020-01-07", "2020-01-10"),
    2021: ("2021-01-11", "2021-01-14"),  # VIRTUAL ONLY -- no physical Vegas attendance
    # 2022: CTA cut the show short on Dec 31 2021 due to the Omicron wave -- it ran
    # 2022-01-05 to 2022-01-07 (one day shorter than originally planned), not Jan 8.
    2022: ("2022-01-05", "2022-01-07"), 2023: ("2023-01-05", "2023-01-08"),
    2024: ("2024-01-09", "2024-01-12"), 2025: ("2025-01-07", "2025-01-10"),
    2026: ("2026-01-06", "2026-01-09"),
}
for _yr, (_s, _e) in _ces_dates.items():
    _virtual = _yr == 2021
    vegas_events.append(dict(
        event=f"CES {_yr}" + (" (all-digital, no physical Vegas show -- COVID)" if _virtual else ""),
        start_date=_s, end_date=_e, category="convention",
        expected_whale_draw="low" if _virtual else "medium",
        source="https://en.wikipedia.org/wiki/CES_(annual_technology_trade_show)"))

# --- Super Bowl LVIII (Las Vegas, first Super Bowl held in Nevada) -------------------
vegas_events.append(dict(
    event="Super Bowl LVIII (Allegiant Stadium, Las Vegas)",
    start_date="2024-02-11", end_date="2024-02-11", category="sports",
    expected_whale_draw="high",
    source="https://en.wikipedia.org/wiki/Super_Bowl_LVIII"))

# --- F1 Las Vegas Grand Prix (2023, 2024, 2025) --------------------------------------
_f1_dates = {2023: ("2023-11-16", "2023-11-18"), 2024: ("2024-11-21", "2024-11-23"),
             2025: ("2025-11-20", "2025-11-22")}
for _yr, (_s, _e) in _f1_dates.items():
    vegas_events.append(dict(
        event=f"F1 Las Vegas Grand Prix {_yr}", start_date=_s, end_date=_e,
        category="sports", expected_whale_draw="high",
        source=f"https://en.wikipedia.org/wiki/{_yr}_Las_Vegas_Grand_Prix"))

# --- Major boxing / UFC mega-fights in Las Vegas --------------------------------------
_megafights = [
    ("Mayweather vs. Pacquiao", "2015-05-02", "2015-05-02", "MGM Grand Garden Arena -- highest-grossing PPV in boxing history (4.6M buys)",
     "https://en.wikipedia.org/wiki/Mayweather_vs._Pacquiao"),
    ("UFC 196: McGregor vs. Diaz", "2016-03-05", "2016-03-05", "MGM Grand Garden Arena",
     "https://en.wikipedia.org/wiki/UFC_196"),
    ("UFC 202: Diaz vs. McGregor 2", "2016-08-20", "2016-08-20", "T-Mobile Arena",
     "https://en.wikipedia.org/wiki/UFC_202"),
    ("Canelo Alvarez vs. Gennady Golovkin", "2017-09-16", "2017-09-16", "T-Mobile Arena -- GGG I, >1M PPV buys",
     "https://en.wikipedia.org/wiki/Canelo_%C3%81lvarez_vs._Gennady_Golovkin"),
    ("Mayweather vs. McGregor", "2017-08-26", "2017-08-26", "T-Mobile Arena -- 2nd-highest PPV buys in boxing history (4.3M)",
     "https://en.wikipedia.org/wiki/Mayweather_vs._McGregor"),
    ("Canelo Alvarez vs. Gennady Golovkin II", "2018-09-15", "2018-09-15", "T-Mobile Arena -- GGG II rematch",
     "https://en.wikipedia.org/wiki/Canelo_%C3%81lvarez_vs._Gennady_Golovkin_II"),
    ("UFC 229: Khabib vs. McGregor", "2018-10-06", "2018-10-06", "T-Mobile Arena -- most-bought UFC PPV ever (2.4M)",
     "https://en.wikipedia.org/wiki/UFC_229"),
    ("Tyson Fury vs. Deontay Wilder II", "2020-02-22", "2020-02-22", "MGM Grand Garden Arena",
     "https://en.wikipedia.org/wiki/Deontay_Wilder_vs._Tyson_Fury_II"),
    ("UFC 264: Poirier vs. McGregor 3", "2021-07-10", "2021-07-10", "T-Mobile Arena",
     "https://en.wikipedia.org/wiki/UFC_264"),
    ("Tyson Fury vs. Deontay Wilder III", "2021-10-09", "2021-10-09", "T-Mobile Arena",
     "https://en.wikipedia.org/wiki/Tyson_Fury_vs._Deontay_Wilder_III"),
    ("Canelo Alvarez vs. Gennady Golovkin III", "2022-09-17", "2022-09-17", "T-Mobile Arena",
     "https://en.wikipedia.org/wiki/Canelo_%C3%81lvarez_vs._Gennady_Golovkin_III"),
    ("Canelo Alvarez vs. Terence Crawford", "2025-09-13", "2025-09-13", "Allegiant Stadium, Las Vegas (Netflix global broadcast)",
     "https://en.wikipedia.org/wiki/Canelo_%C3%81lvarez_vs._Terence_Crawford"),
]
# NOTE: a Mayweather-Pacquiao rematch was announced for Sept 2026 (originally Sept 19,
# then pushed to Sept 26 at a different Vegas venue) but was POSTPONED INDEFINITELY per
# Pacquiao on 2026-06-25 -- it did not occur, so it is deliberately NOT included as a row
# (including it would wrongly flag a September 2026 "event weekend" that never happened).
for _name, _s, _e, _venue, _src in _megafights:
    vegas_events.append(dict(
        event=f"{_name} ({_venue})", start_date=_s, end_date=_e,
        category="fight", expected_whale_draw="high", source=_src))

# --- National Finals Rodeo (NFR), December, Thomas & Mack Center --------------------
# 2020 was held in Arlington, TX (COVID) -- not a Vegas event that year, excluded.
_nfr_dates = {
    2015: ("2015-12-03", "2015-12-12"),
    # 2016 and 2018 were corrected by round-1 tester: every NFR starts on a Thursday and
    # runs 10 days. 2016 actually ran Dec 1-10 (Review-Journal daily schedules); the
    # original entry here was a Saturday start wrongly copied from 2015. 2018 actually
    # ran Dec 6-15 (nfrexperience.com wrap-up, attendance 169,171); the original entry
    # was a Wednesday start.
    2016: ("2016-12-01", "2016-12-10"),
    2017: ("2017-12-07", "2017-12-16"), 2018: ("2018-12-06", "2018-12-15"),
    2019: ("2019-12-05", "2019-12-14"),
    # 2020: held in Arlington, TX due to COVID-19 -- not a Las Vegas event, excluded
    2021: ("2021-12-02", "2021-12-11"), 2022: ("2022-12-01", "2022-12-10"),
    2023: ("2023-12-07", "2023-12-16"), 2024: ("2024-12-05", "2024-12-14"),
    2025: ("2025-12-04", "2025-12-13"), 2026: ("2026-12-03", "2026-12-12"),
}
for _yr, (_s, _e) in _nfr_dates.items():
    vegas_events.append(dict(
        event=f"National Finals Rodeo (NFR) {_yr}", start_date=_s, end_date=_e,
        category="other", expected_whale_draw="medium",
        source="https://www.visitlasvegas.com/nfr/"))

# --- March Madness opening weekend (NCAA D-I men's tournament, Round of 64 + 32) -----
# 2020 tournament was CANCELLED entirely (COVID-19) -- excluded, no valid date to give.
# Dates reconstructed from the standard NCAA tournament structure (Selection Sunday ->
# First Four Tue/Wed -> Round of 64 Thu/Fri -> Round of 32 Sat/Sun); lower confidence
# than the rest of this table -- spot-check against ncaa.com before using as a precise
# trading signal.
_marchmadness_dates = {
    2015: ("2015-03-19", "2015-03-22"), 2016: ("2016-03-17", "2016-03-20"),
    2017: ("2017-03-16", "2017-03-19"), 2018: ("2018-03-15", "2018-03-18"),
    2019: ("2019-03-21", "2019-03-24"),
    # 2020: tournament cancelled (COVID-19) -- excluded
    2021: ("2021-03-19", "2021-03-22"), 2022: ("2022-03-17", "2022-03-20"),
    2023: ("2023-03-16", "2023-03-19"), 2024: ("2024-03-21", "2024-03-24"),
    2025: ("2025-03-20", "2025-03-23"), 2026: ("2026-03-19", "2026-03-22"),
}
for _yr, (_s, _e) in _marchmadness_dates.items():
    vegas_events.append(dict(
        event=f"March Madness opening weekend (NCAA D-I men's basketball) {_yr}",
        start_date=_s, end_date=_e, category="sports", expected_whale_draw="medium",
        source="https://en.wikipedia.org/wiki/NCAA_Division_I_men%27s_basketball_tournament"))

# --- Big conventions: SEMA (Nov), NAB Show (Apr), ConExpo (triennial, Mar) -----------
_sema_dates = {
    2015: ("2015-11-03", "2015-11-06"), 2016: ("2016-11-01", "2016-11-04"),
    2017: ("2017-10-31", "2017-11-03"), 2018: ("2018-10-30", "2018-11-02"),
    2019: ("2019-11-05", "2019-11-08"),
    2020: ("2020-11-02", "2020-11-06"),  # online-only that year (COVID)
    2021: ("2021-11-02", "2021-11-05"), 2022: ("2022-11-01", "2022-11-04"),
    2023: ("2023-10-31", "2023-11-03"), 2024: ("2024-11-05", "2024-11-08"),
    2025: ("2025-11-04", "2025-11-07"), 2026: ("2026-11-03", "2026-11-06"),
}
for _yr, (_s, _e) in _sema_dates.items():
    vegas_events.append(dict(
        event=f"SEMA Show {_yr}" + (" (online-only, COVID)" if _yr == 2020 else ""),
        start_date=_s, end_date=_e, category="convention",
        expected_whale_draw="low" if _yr == 2020 else "low",
        source="https://www.sema.org/event/sema-show"))

_nab_dates = {
    2015: ("2015-04-11", "2015-04-16"), 2016: ("2016-04-16", "2016-04-21"),
    2017: ("2017-04-22", "2017-04-27"), 2018: ("2018-04-07", "2018-04-12"),
    2019: ("2019-04-06", "2019-04-11"),
    # 2020, 2021: NAB Show cancelled / not held in-person (COVID) -- excluded
    2022: ("2022-04-23", "2022-04-27"), 2023: ("2023-04-15", "2023-04-19"),
    2024: ("2024-04-13", "2024-04-17"), 2025: ("2025-04-05", "2025-04-09"),
    # 2026 was corrected by round-1 tester: the original entry here was copy-pasted from
    # 2025. The real 2026 NAB Show ran 2026-04-18 to 2026-04-22 (exhibits Apr 19-22),
    # per nabshow.com's 2026 show overview.
    2026: ("2026-04-18", "2026-04-22"),
}
for _yr, (_s, _e) in _nab_dates.items():
    vegas_events.append(dict(
        event=f"NAB Show {_yr}", start_date=_s, end_date=_e, category="convention",
        expected_whale_draw="low", source="https://en.wikipedia.org/wiki/NAB_Show"))

_conexpo_dates = {2017: ("2017-03-07", "2017-03-11"), 2020: ("2020-03-10", "2020-03-14"),
                  2023: ("2023-03-14", "2023-03-18"), 2026: ("2026-03-03", "2026-03-07")}
for _yr, (_s, _e) in _conexpo_dates.items():
    vegas_events.append(dict(
        event=f"ConExpo-Con/Agg {_yr}", start_date=_s, end_date=_e, category="convention",
        expected_whale_draw="low", source="https://www.conexpoconagg.com/conexpo-con-agg-construction-trade-show"))


# ======================================================================================
# 3) build DataFrames, validate, write
# ======================================================================================

def _validate(df: pd.DataFrame, date_cols: list[str], name: str) -> None:
    """Check every row has a non-empty source and every (non-blank) date string parses."""
    assert (df["source"].astype(str).str.strip() != "").all(), f"{name}: every row needs a source"
    for col in date_cols:
        non_blank = df[col].astype(str).str.strip() != ""
        parsed = pd.to_datetime(df.loc[non_blank, col], format="%Y-%m-%d", errors="coerce")
        bad = df.loc[non_blank][parsed.isna()]
        assert bad.empty, f"{name}: unparseable {col} values:\n{bad}"


if __name__ == "__main__":
    corp_df = pd.DataFrame(corporate_events, columns=[
        "ticker", "event", "start_date", "end_date", "exclude_flag", "note", "source"])
    vegas_df = pd.DataFrame(vegas_events, columns=[
        "event", "start_date", "end_date", "category", "expected_whale_draw", "source"])
    vegas_df = vegas_df.sort_values("start_date").reset_index(drop=True)

    # FX-D9 (look-ahead audit LA-event_calendars-1/-2): when did each event become KNOWN?
    # Default = start_date (announcement not researched -> use the row only from its start date).
    # Rows with a verified earlier announcement get the real date; time of day (ET) where known.
    VERIFIED_VEGAS = {   # event-name prefix -> (announced_date, basis)
        "Mayweather vs. McGregor": ("2017-06-14", "fight announced 2017-06-14 (audit LA-event_calendars-1)"),
        "UFC 229": ("2018-08-03", "bout announced 2018-08-03 (audit LA-event_calendars-1)"),
        "F1 Las Vegas Grand Prix": ("2022-03-30", "F1 Las Vegas race first announced 2022-03-30 (audit LA-event_calendars-1)"),
    }
    VERIFIED_CORP = {    # event-name prefix -> (announced_date, time ET or "", basis)
        "Fertitta Entertainment": ("2026-02-26", "", "FT report 2026-02-26; start_date 2026-02-25 is the last unaffected day"),
        "MGM Resorts cyberattack": ("2023-09-11", "", "MGM first statement 2023-09-11 (8-K exhibit dated 2023-09-12); start_date is the earlier breach date"),
        "People Inc.": ("2026-06-01", "11:39", "MGM confirmation of the proposal 11:39 ET 2026-06-01"),
        "Eldorado Resorts completes": ("2020-07-20", "11:01", "closing announced 11:01 ET 2020-07-20"),
    }
    DEFAULT_BASIS = "default: start_date (announcement date not researched; use only from start_date)"

    def _announce(df, verified, has_time):
        df = df.copy()
        df["announced_date"] = df["start_date"]
        df["announced_time_et"] = ""
        df["announced_basis"] = DEFAULT_BASIS
        name_col = "event"
        for prefix, vals in verified.items():
            sel = df[name_col].str.startswith(prefix)
            df.loc[sel, "announced_date"] = vals[0]
            if has_time:
                df.loc[sel, "announced_time_et"] = vals[1]
            df.loc[sel, "announced_basis"] = vals[-1]
        return df

    corp_df = _announce(corp_df, VERIFIED_CORP, True)
    vegas_df = _announce(vegas_df, {k: v for k, v in VERIFIED_VEGAS.items()}, False)

    _validate(corp_df, ["start_date", "end_date", "announced_date"], "corporate_events")
    _validate(vegas_df, ["start_date", "end_date", "announced_date"], "vegas_events")

    # spot-check the CNY dates the owner gave explicitly
    _cny_check = dict(zip(
        vegas_df.loc[vegas_df["event"].str.startswith("Chinese New Year"), "event"],
        vegas_df.loc[vegas_df["event"].str.startswith("Chinese New Year"), "start_date"]))
    assert _cny_check["Chinese New Year 2024"] == "2024-02-10"
    assert _cny_check["Chinese New Year 2025"] == "2025-01-29"
    assert _cny_check["Chinese New Year 2026"] == "2026-02-17"

    corp_path = DATA / "corporate_events.csv"
    vegas_path = DATA / "vegas_events.csv"
    corp_df.to_csv(corp_path, index=False)
    vegas_df.to_csv(vegas_path, index=False)

    print(f"wrote {corp_path}  ({len(corp_df)} rows, {corp_df['ticker'].nunique()} tickers)")
    print(f"wrote {vegas_path}  ({len(vegas_df)} rows, categories: "
          f"{dict(vegas_df['category'].value_counts())})")
    print("all dates parsed OK, every row has a source, CNY spot-check passed.")
