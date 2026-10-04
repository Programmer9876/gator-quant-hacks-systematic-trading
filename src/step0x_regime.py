"""
step0x_regime.py  --  JOB "regime_data"  (pre-registered decision D38, notes/ANALYSIS_PLAN.md
'REGIME + ONLINE-OFFSET PRE-REGISTRATION').  Owns ONLY: this file, data/regime/*, tests/test_regime*.py

WHAT THIS BUILDS  (all in data/regime/, development sample only: nothing after 2024-12-31, D20)
  nv_closure.csv       Nevada casino closure / reopening / capacity-limit timeline with announcement dates
  regime_daily.csv     one row per CALENDAR DAY (2015-01-01 .. 2024-12-31): the regime flags that were
                       KNOWABLE on that day (row date = the day the information was public)
  regime_monthly.csv   the same flags summarised per calendar month (signal-month view)
  regime_periods.csv   every DISRUPTED episode found by every detector (onset, end, when each was knowable)
  regime_sensitivity.csv  onset 0.40/0.50/0.60 x recovery 0.80/0.85/0.90 grid for the three detectors
  policy_events.csv    (D48) the dated policy events behind the PRIMARY regime rule, each with the day it
                       took effect AND the day it became public, with sources
  (regime_daily.csv / regime_monthly.csv also carry the D48 RESTRICTED state, see section 5b)

THE RULES (thresholds are PRE-REGISTERED and must not be changed after seeing results)
  R1  CLOSURE (trade = 0): Nevada state-ordered casino closure 2020-03-17 .. 2020-06-03 inclusive.
      Public the day it was announced (2020-03-17).
  R2  AIR-TRAVEL DISRUPTION (trade = 0), real time, no finance indicators (COVID was a black swan):
        x_t = 28-day average of TSA checkpoint travelers (daily series, public next day)
        N_t = average of x over the prior 365 days (only data public before t)
        NORMAL -> DISRUPTED when x_t < 0.50 * N_t ; the baseline B = N_t at that moment is FROZEN
        DISRUPTED -> NORMAL  when x_t >= 0.85 * B  and at least 28 days after the onset
      Freezing B stops the detector quietly redefining a depressed COVID level as "normal".
      Before the TSA series has a full year of history (first value 2019-01-01 -> first N on 2020-01-28)
      the state is NORMAL (documented: "no_baseline_yet").
      Robustness detectors, same logic: Harry Reid (LAS) TOTAL passengers and INTERNATIONAL passengers,
      monthly (N = mean of the prior 12 months, "28 days after onset" = at least the next month),
      dated by the airport's own public dates in data/factors/harry_reid_monthly.csv.
  R3  = R1 OR R2 (primary regime variant).  Sensitivities: onset 0.40/0.60, recovery 0.80/0.90.

HOW TO USE A ROW (the project's D3 convention: information with a public DATE is usable from 17:00 ET that
day, so an entry at the open of session S may only use the row dated S minus one calendar day):
    flag = regime_daily.loc[entry_date - 1 day, "r3"]          # see flag_for_entry() below
REAL-TIME R1 / D48 (audit LA-regime_online-1): no ENTRY on a day whose flag (previous row) is set, and a position
that is open when the flag turns on exits at the open of the first session whose entry-flag is set
(entry_decision()).  The old "holding window overlaps the closure" test is hindsight for trades entered before the
announcement and is kept only as overlaps_closure_hindsight().

NO LOOK-AHEAD
  * TSA day d is public on the next WEEKDAY (not a US federal holiday) after d, TSA posts Monday-Friday by 9 am,
    and nothing before 2020-03-30 (TSA's daily page first appears in March 2020; earliest dated public use found is
    Calculated Risk 2020-03-30 15:24, which already shows 2020-03-29) -- audit LA-regime_online-3/4;
  * the Harry Reid month states are only knowable once EVERY month up to and including that month is
    public (running maximum of the public dates) because the frozen baseline depends on all earlier months;
  * input rows whose public date is after 2024-12-31 are dropped before anything is computed.
  * the Harry Reid file's public dates are PDF creation dates; a +2 business-day posting buffer is added (LA-6).
    The file's own dates for 2019-01 .. 2021-04 are 2021-08 (the airport re-published its archive then), so the
    strict-date airport detectors are blind until 2021-08.  The "_lag" version dates a month at month end + 90
    days (HRI_RULE_LAG_DAYS: not earlier than ANY observed development-sample date, max 87 days; the old 35-day
    cadence was earlier than the airport's own date for 13 of 38 months, LA-2).

SOURCES (publisher | title | URL | accessed 2026-10-03)  -- the full list with quotes is in data/regime/README.md
  Nevada Gaming Control Board | Notice to Licensees #2020-19 "Temporary Suspension of Licensee Operations"
      | https://www.gaming.nv.gov/siteassets/content/about/industry-notices/2020-19.pdf
  Transportation Security Administration | TSA checkpoint travel numbers (daily)
      | https://www.tsa.gov/travel/passenger-volumes   (loaded from data/factors/extra_daily.csv)
  Clark County Department of Aviation | Monthly Airport Traffic Report | see src/step0q_harry_reid.py

Run from the project root:   python -m src.step0x_regime
"""

import datetime as dt
import os

import numpy as np
import pandas as pd

from src.config import DATA, DEV_END, SAMPLE_START

OUT_DIR = DATA / "regime"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- pre-registered numbers (do not change)
ONSET_FRAC = 0.50          # DISRUPTED when the 28-day average falls below 50% of the normal level
RECOVER_FRAC = 0.85        # back to NORMAL at 85% of the FROZEN normal level ...
MIN_DAYS_DISRUPTED = 28    # ... and at least 28 days after the onset
TSA_WINDOW_DAYS = 28       # x_t = 28-day average
BASELINE_DAYS = 365        # N_t = average of x over the prior 365 days
BASELINE_MONTHS = 12       # monthly version of the same baseline
ONSET_GRID = (0.40, 0.50, 0.60)       # sensitivity: onset
RECOVER_GRID = (0.80, 0.85, 0.90)     # sensitivity: recovery
HRI_RULE_LAG_DAYS = 90     # CONSERVATIVE airport lag for the "_lag" version (observed max 87 d; LA-2)
HRI_POSTING_BUFFER_BDAYS = 2   # business days added to the PDF creation date (LA-6)
TSA_FIRST_PUBLIC = "2020-03-30"   # no TSA daily number was public before this day (LA-3)
CLOSURE_START = "2020-03-17"   # R1: first closure day (announced the same day)
CLOSURE_END = "2020-06-03"     # R1: last closed day (casinos reopened 2020-06-04 at 12:01 am)
CLOSURE_ANNOUNCED = "2020-03-17"

TSA_SERIES = "tsa_checkpoint_travelers"
EXTRA_DAILY = DATA / "factors" / "extra_daily.csv"
HRI_MONTHLY = DATA / "factors" / "harry_reid_monthly.csv"

# ===================================================================================== 1. NV timeline
ACCESSED = "2026-10-03"
NGCB = "Nevada Gaming Control Board"
NGCB_URL = "https://www.gaming.nv.gov/siteassets/content/about/industry-notices/{n}.pdf"
GOV_NV = "Office of the Governor of Nevada"


def _ngcb(n, title, date):
    """One NGCB 'Notice to Licensees' as a source tuple."""
    return (NGCB, f"Notice to Licensees #{n} - {title}", NGCB_URL.format(n=n), date)


# Each event: id, kind, start, end, announced (date the information was public), in_r1, capacity_pct,
# description, sources (publisher, title, url, date).  'announced' is the date the information was public;
# the D3 rule (usable from 17:00 ET that day) is applied by whoever reads the file.
NV_EVENTS = [
    dict(event_id="NV01", kind="RESTRICTION", start="2020-03-15", end="", announced="2020-03-16",
         in_r1=0, capacity_pct="",
         description="Governor directs gaming restrictions on Sunday 2020-03-15 (max 3 chairs per table game, "
                     "machine cleaning every 2 hours, no self-serve buffets); casinos stay open. NGCB enforces "
                     "from the notice dated 2020-03-16. Information only.",
         sources=[_ngcb("2020-18", "Restrictions on Operations during COVID-19 Outbreak", "2020-03-16")]),
    dict(event_id="NV02", kind="CLOSURE_PRIMARY", start=CLOSURE_START, end=CLOSURE_END, announced=CLOSURE_ANNOUNCED,
         in_r1=1, capacity_pct=0,
         description="STATE-ORDERED CLOSURE (R1). Governor announced on Tuesday 2020-03-17 (afternoon press "
                     "conference) a 30-day shutdown of all non-essential businesses; all gaming devices, machines, "
                     "tables and games had to be shut down by 11:59 pm on 2020-03-17 (Emergency Directive 002 was "
                     "dated 2020-03-18 and made this formal). The closure was extended by Directives 010 (to "
                     "2020-04-30) and 016 (open-ended until the NGCB deemed reopening safe) and ended when casinos "
                     "were allowed to reopen from 12:01 am on Thursday 2020-06-04, so the last closed day is "
                     "2020-06-03.",
         sources=[_ngcb("2020-19", "Temporary Suspension of Licensee Operations", "2020-03-17"),
                  (GOV_NV, "COVID-19 Declaration of Emergency Directive 002 (page title '2020-03-18 - COVID-19 "
                           "Declaration of Emergency Directive 002'; the page returned HTTP 404 when accessed, its "
                           "content is cited through NGCB Notice 2020-23)",
                   "https://gov.nv.gov/News/Emergency_Orders/2020/2020-03-18_-_COVID-19_Declaration_of_Emergency_Directive_002/",
                   "2020-03-18"),
                  ("Carson Now", "Nevada governor orders statewide closure of non-essential businesses, including "
                                 "casinos (published Tuesday 2020-03-17 3:51 pm Pacific)",
                   "https://www.carsonnow.org/03/17/2020/nevada-governor-order-statewide-closure-non-essential-businesses-including-casinos",
                   "2020-03-17")]),
    dict(event_id="NV03", kind="CLOSURE_EXTENSION", start="2020-04-01", end="", announced="2020-04-02",
         in_r1=0, capacity_pct=0,
         description="Directive 010 (issued 2020-04-01) extends the gaming shutdown until 11:59 pm on 2020-04-30; "
                     "the NGCB notice is dated 2020-04-02. Information only (inside the R1 window).",
         sources=[_ngcb("2020-23", "Additional Temporary Suspension of Licensee Operations", "2020-04-02")]),
    dict(event_id="NV04", kind="CLOSURE_OPEN_ENDED", start="2020-04-29", end="", announced="2020-05-01",
         in_r1=0, capacity_pct=0,
         description="Directive 016 (issued 2020-04-29): gaming operations may not resume until the NGCB deems it "
                     "safe; NGCB publishes health-and-safety reopening policies on 2020-05-01 (occupancy limited to "
                     "50% of the fire-code limit for each gaming area). Information only.",
         sources=[_ngcb("2020-25", "Health and Safety Policies for Reopening after Temporary Closure", "2020-05-01"),
                  (NGCB, "Health and Safety Policies for the Resumption of Gaming Operations: Nonrestricted Licensees "
                         "(version of 2020-05-01, hosted by White Pine County)",
                   "https://whitepinecounty.net/DocumentCenter/View/5560/Health-and-Safety-Policy-for-Nonrestricted-Gaming-Licensees?bidId=",
                   "2020-05-01")]),
    dict(event_id="NV05", kind="REOPENING_ANNOUNCEMENT", start="2020-05-22", end="", announced="2020-05-22",
         in_r1=0, capacity_pct="",
         description="Governor announces on Friday afternoon 2020-05-22 that casinos could reopen as soon as "
                     "2020-06-04 if COVID trends keep improving; the NGCB requires reopening plans 7 days before "
                     "opening. Information only (the end of R1 is fixed at 2020-06-03).",
         sources=[("The Nevada Independent", "Sisolak targeting June 4 reopening date for casinos (Jackie Valley)",
                   "https://thenevadaindependent.com/article/sisolak-targeting-june-4-reopening-date-for-casinos", "2020-05-22"),
                  ("NBC News (Associated Press card)", "Nevada eyes June 4 as reopening date for casinos "
                                                       "(posted 2020-05-23 04:53 UTC = Friday 2020-05-22 evening Pacific)",
                   "https://www.nbcnews.com/card/nevada-eyes-june-4-are-reopening-date-casinos-n1213626", "2020-05-22")]),
    dict(event_id="NV06", kind="REOPENING_ANNOUNCEMENT", start="2020-05-27", end="", announced="2020-05-27",
         in_r1=0, capacity_pct="",
         description="Governor affirms the 2020-06-04 reopening after the NGCB meeting; NGCB reissues its "
                     "health-and-safety policies on 2020-05-27. Casinos limited to 50% of maximum occupancy. "
                     "Information only.",
         sources=[("CDC Gaming Reports", "Governor: Nevada casinos can welcome back visitors on June 4 (2020-05-27)",
                   "https://cdcgaming.com/governor-nevada-casinos-can-welcome-back-visitors-on-june-4/", "2020-05-27"),
                  ("Casino.org", "Gov. Sisolak Affirms June 4 Reopening Date for Nevada Casinos, Promises Visitor Safety",
                   "https://www.casino.org/news/gov-sisolak-affirms-june-4-reopening-date-for-nevada-casinos-promises-visitor-safety/",
                   "2020-05-27"),
                  _ngcb("2020-30", "Updated Health and Safety Policies for Reopening after Temporary Closure", "2020-05-27")]),
    dict(event_id="NV07", kind="REOPENING_DIRECTIVE", start="2020-05-28", end="", announced="2020-05-28",
         in_r1=0, capacity_pct="",
         description="Phase 2 Directive 021 issued 2020-05-28 (Phase 2 starts Friday 2020-05-29): it allows gaming "
                     "establishments to open as of 2020-06-04. Information only.",
         sources=[("Sierra Nevada Ally (repost of the State of Nevada press release)",
                   "Nevada Health Response Releases Phase 2 Directive, Guidance",
                   "https://sierranevadaally.org/2020/05/28/nevada-health-response-releases-phase-2-directive-guidance/",
                   "2020-05-28")]),
    dict(event_id="NV08", kind="REOPENED", start="2020-06-04", end="", announced="2020-05-22",
         in_r1=0, capacity_pct=50,
         description="Casinos allowed to reopen from 12:01 am Thursday 2020-06-04 (many Strip resorts opened later "
                     "that day, e.g. 9 am). First day NOT in R1.",
         sources=[("CDC Gaming Reports", "Governor: Nevada casinos can welcome back visitors on June 4 (2020-05-27)",
                   "https://cdcgaming.com/governor-nevada-casinos-can-welcome-back-visitors-on-june-4/", "2020-05-27")]),
    dict(event_id="NV09", kind="CAPACITY_LIMIT", start="2020-06-04", end="2020-11-23", announced="2020-05-01",
         in_r1=0, capacity_pct=50,
         description="After reopening, gaming areas limited to no more than 50% of the occupancy limit set by the "
                     "fire code (plus 6-foot machine spacing). Information only.",
         sources=[_ngcb("2020-25", "Health and Safety Policies for Reopening after Temporary Closure", "2020-05-01")]),
    dict(event_id="NV10", kind="CAPACITY_LIMIT", start="2020-11-24", end="2021-02-14", announced="2020-11-22",
         in_r1=0, capacity_pct=25,
         description="Statewide 'Pause' (Directive 035), announced Sunday 2020-11-22, effective Tuesday 2020-11-24: "
                     "gaming floors limited to 25% of maximum capacity (extended through 2021-02-14). Information only.",
         sources=[_ngcb("2020-108", "Emergency Directive 035", "2020-11-24"),
                  _ngcb("2021-06", "Emergency Directive 035 (extension through 2021-02-14)", "2021-01-20"),
                  ("CDC Gaming Reports", "Nevada: Casinos face 25% capacity restrictions over next three weeks to bring "
                                         "down COVID numbers",
                   "https://cdcgaming.com/nevada-casinos-face-25-capacity-restrictions-over-next-three-weeks-to-bring-down-covid-numbers/",
                   "2020-11-22")]),
    dict(event_id="NV11", kind="CAPACITY_LIMIT", start="2021-02-15", end="2021-03-14", announced="2021-02-14",
         in_r1=0, capacity_pct=35,
         description="Directive 037 (dated 2021-02-14): gaming floors limited to 35% of maximum capacity from "
                     "12:00 am 2021-02-15. Information only.",
         sources=[_ngcb("2021-13", "Emergency Directive 037", "2021-02-16")]),
    dict(event_id="NV12", kind="CAPACITY_LIMIT", start="2021-03-15", end="2021-04-30", announced="2021-02-14",
         in_r1=0, capacity_pct=50,
         description="Directive 037: gaming floors limited to 50% of maximum capacity from 2021-03-15. "
                     "Information only.",
         sources=[_ngcb("2021-13", "Emergency Directive 037", "2021-02-16")]),
    dict(event_id="NV13", kind="CAPACITY_LIMIT", start="2021-05-01", end="2021-05-31", announced="2021-04-23",
         in_r1=0, capacity_pct=80,
         description="Directive 044: from 2021-05-01 each county's own plan sets the limit; Clark County 80% "
                     "(rising to 100% once 60% of eligible residents had a first vaccine dose). Information only.",
         sources=[_ngcb("2021-37", "Emergency Directive 044", "2021-04-23"),
                  _ngcb("2021-41", "Transition to Local Control for COVID-19 Mitigation Protocols", "2021-05-04")]),
    dict(event_id="NV14", kind="RESTRICTION_LIFTED", start="2021-06-01", end="", announced="2021-05-26",
         in_r1=0, capacity_pct=100,
         description="NGCB rescinds all COVID-19 mitigation protocols effective 12:00 am Tuesday 2021-06-01: none of "
                     "Nevada's counties retains occupancy or social-distancing limits for gaming licensees. "
                     "Information only.",
         sources=[_ngcb("2021-48", "COVID-19 Mitigation Protocols Update (PDF has no text layer; read from an image)",
                        "2021-05-26"),
                  ("CDC Gaming Reports", "Nevada Gaming Control Board issues notice on end of COVID-19 casino restrictions",
                   "https://cdcgaming.com/brief/nevada-gaming-control-board-issues-notice-on-end-of-covid-19-casino-restrictions/",
                   "2021-05-27")]),
]


def closure_table():
    """The Nevada timeline as a flat table (one row per event; up to three sources per row)."""
    rows = []
    for ev in NV_EVENTS:
        r = {k: v for k, v in ev.items() if k != "sources"}
        # D3 convention: a public DATE is usable from 17:00 ET that day (time of day unknown)
        r["knowable_ts_et"] = f"{ev['announced']} 17:00"
        for i, (pub, title, url, date) in enumerate(ev["sources"][:3], start=1):
            r[f"source{i}_publisher"], r[f"source{i}_title"] = pub, title
            r[f"source{i}_url"], r[f"source{i}_date"] = url, date
        r["accessed"] = ACCESSED
        rows.append(r)
    cols = ["event_id", "kind", "start_date", "end_date", "announced_date", "knowable_ts_et", "in_r1",
            "capacity_pct", "description"]
    df = pd.DataFrame(rows).rename(columns={"start": "start_date", "end": "end_date", "announced": "announced_date"})
    src_cols = [f"source{i}_{f}" for i in (1, 2, 3) for f in ("publisher", "title", "url", "date")]
    for c in src_cols:
        if c not in df.columns:
            df[c] = ""
    return df[cols + src_cols + ["accessed"]].fillna("")


# ===================================================================================== 1b. D48 policy events
# The PRIMARY regime (D48): RESTRICTED from Nevada's casino-closure order until the LATER of
#   (i) Nevada lifting its social-distancing / capacity limits for gaming, and
#   (ii) the US lifting its COVID international air-travel restrictions.
# Each event has an EFFECTIVE date (when the rule changed) and a PUBLIC date (when the document was published).
# A restriction counts as lifted only from max(effective, public): a rule that was public before it took effect
# changes nothing earlier, and one made public after its effective date is not used retroactively.
# Times are Eastern.  Sources are primary documents; copies are in data/raw/web/regime/.
P_NGCB = "https://www.gaming.nv.gov/siteassets/content/about/industry-notices/{n}.pdf"
P_EVENTS = [
    dict(event_id="P01", component="closure_start", effective_date="2020-03-17", effective_ts_et="2020-03-17 23:59",
         public_date="2020-03-17", public_ts_et="2020-03-17 18:51",
         description="Nevada orders all casinos closed: gaming devices, tables and games shut down by 11:59 pm "
                     "(Pacific) on 2020-03-17. First public report 3:51 pm Pacific = 6:51 pm ET (the D3 17:00 ET "
                     "default is ~2 h earlier, audit LA-7; irrelevant for session-open entries).",
         sources=[("Nevada Gaming Control Board", "Notice to Licensees #2020-19 Temporary Suspension of Licensee Operations",
                   P_NGCB.format(n="2020-19"), "2020-03-17"),
                  ("Carson Now", "Nevada governor orders statewide closure of non-essential businesses, including casinos "
                                 "(published 2020-03-17 3:51 pm Pacific)",
                   "https://www.carsonnow.org/03/17/2020/nevada-governor-order-statewide-closure-non-essential-businesses-including-casinos",
                   "2020-03-17")]),
    dict(event_id="P02", component="casino_reopen", effective_date="2020-06-04", effective_ts_et="2020-06-04 03:01",
         public_date="2020-05-28", public_ts_et="",
         description="Casinos may reopen from 12:01 am Pacific Thursday 2020-06-04 (50% capacity). Targeted publicly "
                     "2020-05-22 (conditional on COVID trends), affirmed 2020-05-27 (NGCB #2020-30), binding "
                     "Phase-2 Directive 021 issued 2020-05-28. Used for the casino-reopen-only variant.",
         sources=[("Nevada Gaming Control Board", "Notice to Licensees #2020-30 Updated Health and Safety Policies for Reopening",
                   P_NGCB.format(n="2020-30"), "2020-05-27"),
                  ("Sierra Nevada Ally (repost of the State of Nevada press release)",
                   "Nevada Health Response Releases Phase 2 Directive, Guidance",
                   "https://sierranevadaally.org/2020/05/28/nevada-health-response-releases-phase-2-directive-guidance/", "2020-05-28"),
                  ("The Nevada Independent", "Sisolak targeting June 4 reopening date for casinos",
                   "https://thenevadaindependent.com/article/sisolak-targeting-june-4-reopening-date-for-casinos", "2020-05-22")]),
    dict(event_id="P03", component="nv_limits_lifted", effective_date="2021-06-01", effective_ts_et="2021-06-01 03:00",
         public_date="2021-05-26", public_ts_et="",
         description="NGCB rescinds all COVID-19 mitigation protocols effective 12:00 am Pacific Tuesday 2021-06-01: "
                     "'none of Nevada's counties will retain social distancing or occupancy limitations that would apply to "
                     "a gaming licensee'. Notice dated 2021-05-26 (binding). The Governor had announced the goal on "
                     "2021-04-13 (conditional on case counts), and statewide distancing went to local control on 2021-05-01 "
                     "(Directive 044); Clark County kept 80% until 06-01.",
         sources=[("Nevada Gaming Control Board", "Notice to Licensees #2021-48 COVID-19 Mitigation Protocols Update "
                                                  "(PDF has no text layer; read from an image)",
                   P_NGCB.format(n="2021-48"), "2021-05-26"),
                  ("KOLO 8 News Now", "Gov. Sisolak: Nevada to open at 100% capacity by June 1 (the conditional plan)",
                   "https://www.kolotv.com/2021/04/13/gov-sisolak-to-give-update-on-covid-19-response-efforts/", "2021-04-13"),
                  ("Las Vegas Sun", "All Nevada counties now have local COVID control; mask mandate eased",
                   "https://lasvegassun.com/news/2021/may/03/nevada-counties-local-covid-control-mask-mandate-e/", "2021-05-03")]),
    dict(event_id="P04", component="us_air_travel_lifted", effective_date="2021-11-08", effective_ts_et="2021-11-08 00:01",
         public_date="2021-10-25", public_ts_et="",
         description="Proclamation 10294 revokes the country-specific entry bans (Proclamations 9984, 9992, 10143, 10199: "
                     "China, Iran, Schengen area, UK, Ireland, Brazil, South Africa, India) effective 12:01 am EST "
                     "2021-11-08 and replaces them with one global rule: foreign non-citizen air travellers must be fully "
                     "vaccinated. Proclamation signed 2021-10-25 (public that day; Federal Register 2021-10-28). The date "
                     "2021-11-08 was first announced 2021-10-15 by the White House.",
         sources=[("Federal Register / Executive Office of the President", "Proclamation 10294 of October 25, 2021, "
                   "Advancing the Safe Resumption of Global Travel During the COVID-19 Pandemic (FR Doc. 2021-23645)",
                   "https://www.federalregister.gov/documents/2021/10/28/2021-23645/advancing-the-safe-resumption-of-global-travel-during-the-covid-19-pandemic",
                   "2021-10-28"),
                  ("Al Jazeera", "US to lift curbs on vaccinated foreign travellers beginning Nov 8 (first announcement)",
                   "https://www.aljazeera.com/news/2021/10/15/us-to-lift-curbs-on-vaccinated-foreign-travellers-beginning-nov-8",
                   "2021-10-15")]),
    dict(event_id="P05", component="us_air_testing_lifted", effective_date="2022-06-12", effective_ts_et="2022-06-12 00:01",
         public_date="2022-06-10", public_ts_et="",
         description="CDC rescinds the order requiring a negative COVID-19 test before boarding a flight to the US, "
                     "effective 12:01 am ET 2022-06-12 (announced 2022-06-10). Used only by the extended variant.",
         sources=[("Centers for Disease Control and Prevention", "CDC Rescinds Order Requiring Negative Pre-Departure COVID-19 Test Prior to Flight to the US",
                   "https://archive.cdc.gov/www_cdc_gov/media/releases/2022/s0610-COVID-19-test.html", "2022-06-10")]),
    dict(event_id="P06", component="us_air_vaccine_lifted", effective_date="2023-05-12", effective_ts_et="2023-05-12 00:01",
         public_date="2023-05-09", public_ts_et="",
         description="Proclamation 10575 revokes the air-travel COVID-19 vaccination requirement for foreign visitors, "
                     "effective 12:01 am EDT 2023-05-12 (signed 2023-05-09; Federal Register 2023-05-15). Used only by the "
                     "extended variant (the last US air-travel restriction).",
         sources=[("Federal Register / Executive Office of the President", "Proclamation 10575 of May 9, 2023, Revoking the Air Travel "
                   "COVID-19 Vaccination Requirement (FR Doc. 2023-10406)",
                   "https://www.federalregister.gov/documents/2023/05/15/2023-10406/revoking-the-air-travel-covid-19-vaccination-requirement",
                   "2023-05-15")]),
]


def policy_events_table():
    """The D48 policy events as a flat table (up to three sources per row)."""
    rows = []
    for ev in P_EVENTS:
        r = {k: v for k, v in ev.items() if k != "sources"}
        r["free_from_date"] = _d(max(pd.Timestamp(ev["effective_date"]), pd.Timestamp(ev["public_date"])))
        for i, (pub, title, url, date) in enumerate(ev["sources"][:3], start=1):
            r[f"source{i}_publisher"], r[f"source{i}_title"] = pub, title
            r[f"source{i}_url"], r[f"source{i}_date"] = url, date
        r["accessed"] = ACCESSED
        rows.append(r)
    df = pd.DataFrame(rows)
    for c in [f"source{i}_{f}" for i in (1, 2, 3) for f in ("publisher", "title", "url", "date")]:
        if c not in df.columns:
            df[c] = ""
    return df.fillna("")


def policy_dates(events=None):
    """First day each restriction counts as lifted = max(effective, public); plus the closure's public date.
    `events` (default P_EVENTS) can be replaced by the canary test."""
    ev = {e["event_id"]: e for e in (P_EVENTS if events is None else events)}
    free = {k: max(pd.Timestamp(v["effective_date"]), pd.Timestamp(v["public_date"])) for k, v in ev.items()}
    pub = {k: pd.Timestamp(v["public_date"]) for k, v in ev.items()}
    return dict(start=pub["P01"], free_casino=free["P02"], free_nv=free["P03"], free_air=free["P04"],
                free_air_test=free["P05"], free_air_vax=free["P06"], pub_casino=pub["P02"], pub_nv=pub["P03"],
                pub_air=pub["P04"], pub_air_test=pub["P05"], pub_air_vax=pub["P06"])


def restricted_columns(days, events=None):
    """D48 state columns for calendar days (row date = day the information was public).
    restricted             1 from the closure announcement until the LATER of NV limits lifted / US air travel lifted
    restricted_casino_only 1 from the closure until casinos reopen (the 'casino-reopen only' variant, equals R1)
    restricted_full        like `restricted` but also waits for the last US air-travel rules (CDC testing order,
                           vaccine requirement) to end: the 'extended' variant
    restricted_nv_pending / restricted_air_pending   the two components of the primary rule
    restricted_phase       closure / nv_limits / air_travel / '' (which component is binding that day)
    restricted_knowable_date   public date of the latest document that decides the flag that day"""
    p = policy_dates(events)
    d = pd.Series(pd.DatetimeIndex(days))
    on = d >= p["start"]
    nv_pending = on & (d < p["free_nv"])
    air_pending = on & (d < p["free_air"])
    out = pd.DataFrame({"date": d})
    out["restricted"] = (nv_pending | air_pending).astype(int)
    out["restricted_casino_only"] = (on & (d < p["free_casino"])).astype(int)
    full_end = max(p["free_nv"], p["free_air"], p["free_air_test"], p["free_air_vax"])
    out["restricted_full"] = (on & (d < full_end)).astype(int)
    out["restricted_nv_pending"] = nv_pending.astype(int)
    out["restricted_air_pending"] = air_pending.astype(int)
    out["restricted_phase"] = np.where(on & (d < p["free_casino"]), "closure",
                                       np.where(nv_pending, "nv_limits", np.where(air_pending, "air_travel", "")))
    kd = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns]")
    kd[on] = p["start"]                                                  # state 1 depends on the closure notice only
    kd[d >= max(p["free_nv"], p["free_air"])] = max(p["pub_nv"], p["pub_air"])   # both lifted
    out["restricted_knowable_date"] = kd
    return out


# ===================================================================================== 2. the detector
def frozen_baseline_states(x, n, onset_frac=ONSET_FRAC, recover_frac=RECOVER_FRAC,
                           min_days=MIN_DAYS_DISRUPTED, day_of=None):
    """The R2 rule on any series.

    x : the smoothed level (pandas Series, ordered index)      n : the 'normal level' N_t aligned with x
    A NORMAL state turns DISRUPTED when x < onset_frac * N and the baseline B = N is frozen.
    A DISRUPTED state turns NORMAL when x >= recover_frac * B and at least min_days after the onset.
    day_of(index_value) -> pandas Timestamp used to count the days since the onset.
    Returns a DataFrame with x, N, ratio, state (0 normal / 1 disrupted), B (frozen baseline or NaN)
    and onset (the Timestamp of the current episode's onset, NaT while NORMAL)."""
    if day_of is None:
        day_of = lambda i: pd.Timestamp(i)
    state, base, onset_day = 0, np.nan, pd.NaT
    states, bases, onsets = [], [], []
    for pos in range(len(x)):
        xv, nv = x.iloc[pos], n.iloc[pos]
        today = day_of(x.index[pos])
        if state == 0:
            # onset: needs both a smoothed level and a normal level to compare
            if np.isfinite(xv) and np.isfinite(nv) and xv < onset_frac * nv:
                state, base, onset_day = 1, nv, today
        else:
            if np.isfinite(xv) and (today - onset_day).days >= min_days and xv >= recover_frac * base:
                state, base, onset_day = 0, np.nan, pd.NaT
        states.append(state)
        bases.append(base)
        onsets.append(onset_day)
    ratio = (x / n).where(n.notna() & (n != 0))
    return pd.DataFrame({"x": x.values, "N": n.values, "ratio": ratio.values, "state": states,
                         "B": bases, "onset": onsets}, index=x.index)


def episodes_of(det, day_of=None):
    """List of (onset_index, end_index or None) from a frozen_baseline_states frame.
    end_index is the first index at which the state is NORMAL again."""
    s = det["state"]
    eps, start = [], None
    for i, v in zip(det.index, s.values):
        if v == 1 and start is None:
            start = i
        elif v == 0 and start is not None:
            eps.append((start, i))
            start = None
    if start is not None:
        eps.append((start, None))
    return eps


# ===================================================================================== 3. data loaders
def tsa_posting_day(day, holidays=None):
    """Day TSA posts the count of data day `day`: the next weekday that is not a US federal holiday
    (TSA page: 'updated Monday through Friday by 9 a.m.'), never before TSA_FIRST_PUBLIC (audit LA-3 / LA-4)."""
    holidays = set() if holidays is None else holidays
    p = pd.Timestamp(day).normalize() + pd.Timedelta(days=1)
    while p.weekday() >= 5 or p in holidays:
        p += pd.Timedelta(days=1)
    return max(p, pd.Timestamp(TSA_FIRST_PUBLIC))


def load_tsa():
    """TSA checkpoint travelers as (value, public_date) by data day; only rows public by DEV_END.
    The file's own public_date (= day + 1) is replaced by tsa_posting_day() (weekday posting, March-2020 start)."""
    from pandas.tseries.holiday import USFederalHolidayCalendar
    d = pd.read_csv(EXTRA_DAILY, usecols=["date", "series", "value", "public_date"])
    d = d[d["series"] == TSA_SERIES].copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values("date").set_index("date")
    hol = set(USFederalHolidayCalendar().holidays(d.index.min(), d.index.max() + pd.Timedelta(days=15)))
    d["public_date"] = [tsa_posting_day(i, hol) for i in d.index]
    d = d[d["public_date"] <= pd.Timestamp(DEV_END)]
    full = pd.date_range(d.index.min(), d.index.max(), freq="D")
    if len(full) != len(d) or d.index.duplicated().any():
        # a missing day would silently shorten a 28-day window; stop instead
        raise ValueError("TSA series has missing or duplicate days; the 28-day average needs a full calendar")
    out = d[["value", "public_date"]].copy()
    out["value"] = out["value"].astype(float)
    return out


def load_hri():
    """Harry Reid monthly total and international passengers with the file's own public dates."""
    h = pd.read_csv(HRI_MONTHLY, usecols=["month", "public_date", "pax_total", "pax_intl_total"])
    h["month"] = pd.PeriodIndex(h["month"], freq="M")
    h["public_date"] = pd.to_datetime(h["public_date"])
    # keep only months whose own report was public by the end of the development sample
    h = h[(h["month"] <= pd.Period(DEV_END[:7], freq="M"))].copy()
    h.loc[h["public_date"] > pd.Timestamp(DEV_END), ["pax_total", "pax_intl_total", "public_date"]] = np.nan
    return h.set_index("month")


# ===================================================================================== 4. detectors
def tsa_detector(tsa, onset_frac=ONSET_FRAC, recover_frac=RECOVER_FRAC):
    """R2 on TSA daily throughput.  Index = data day; 'knowable' = the day that data day was public."""
    v = tsa["value"]
    x = v.rolling(TSA_WINDOW_DAYS, min_periods=TSA_WINDOW_DAYS).mean()      # 28-day average
    n = x.shift(1).rolling(BASELINE_DAYS, min_periods=BASELINE_DAYS).mean()  # mean of x over the prior 365 days
    det = frozen_baseline_states(x, n, onset_frac, recover_frac)
    det["knowable"] = tsa["public_date"].values
    return det


def hri_detector(hri, col, onset_frac=ONSET_FRAC, recover_frac=RECOVER_FRAC, mode="strict"):
    """R2 on a Harry Reid monthly series.  Index = data month.
    mode 'strict': knowable = running maximum of (file's public date + HRI_POSTING_BUFFER_BDAYS business days);
    mode 'lag'   : knowable = month end + 35 days (ASSUMED cadence)."""
    v = hri[col].astype(float)
    n = v.shift(1).rolling(BASELINE_MONTHS, min_periods=BASELINE_MONTHS).mean()
    det = frozen_baseline_states(v, n, onset_frac, recover_frac, day_of=lambda p: p.end_time.normalize())
    month_end = pd.Series([p.end_time.normalize() for p in hri.index], index=hri.index)
    if mode == "strict":
        # PDF creation date + posting buffer (LA-6); cummax: month m needs every earlier month's report
        pub = hri["public_date"] + pd.offsets.BDay(HRI_POSTING_BUFFER_BDAYS)
        det["knowable"] = pub.cummax().values            # NaT stays NaT until the first public month
    else:
        det["knowable"] = (month_end + pd.Timedelta(days=HRI_RULE_LAG_DAYS)).values
    return det


# ===================================================================================== 5. as-of daily view
def asof_daily(det, days, prefix):
    """For every calendar day t return the detector row that was knowable on t: the LAST row whose
    'knowable' date is <= t (ties -> the latest data period).  Days before the first knowable row are NORMAL
    with basis 'no_data_yet'."""
    d = det.reset_index().rename(columns={det.index.name or "index": "data_key"})
    d = d[d["knowable"].notna()].copy()
    d["data_key"] = d["data_key"].map(lambda v: v.strftime("%Y-%m-%d") if isinstance(v, pd.Timestamp) else str(v))
    d["knowable"] = pd.to_datetime(d["knowable"]).astype("datetime64[ns]")
    d = d.sort_values(["knowable", "data_key"], kind="stable").reset_index(drop=True)
    # position of the last row with knowable <= t (-1 = nothing public yet)
    pos = np.searchsorted(d["knowable"].values, pd.to_datetime(days).astype("datetime64[ns]").values, side="right") - 1
    have = pos >= 0
    take = d.iloc[np.where(have, pos, 0)].reset_index(drop=True)
    out = pd.DataFrame({"date": days})
    out[f"{prefix}_state"] = np.where(have, take["state"].values, 0).astype(int)
    out[f"{prefix}_data_key"] = np.where(have, take["data_key"].values, None)
    out[f"{prefix}_ratio"] = np.where(have, take["ratio"].values, np.nan)
    out[f"{prefix}_frozen_B"] = np.where(have, take["B"].values, np.nan)
    out[f"{prefix}_onset"] = pd.Series(take["onset"].values).where(have)
    out[f"{prefix}_knowable"] = pd.Series(take["knowable"].values).where(have)
    # basis: tells the reader why a NORMAL flag is NORMAL
    out[f"{prefix}_basis"] = np.where(~have, "no_data_yet", np.where(take["N"].isna().values, "no_baseline_yet", "evaluated"))
    return out


def build_all(tsa=None, hri=None, events=None):
    """Compute every detector and assemble the daily / monthly / period tables.
    tsa / hri / events default to the real inputs; the canary test passes perturbed copies."""
    days = pd.date_range(SAMPLE_START, DEV_END, freq="D")
    tsa = load_tsa() if tsa is None else tsa
    hri = load_hri() if hri is None else hri

    # ---- the detectors (primary + sensitivities) ----------------------------------------------
    dets = {}
    for on in ONSET_GRID:
        for rec in RECOVER_GRID:
            dets[("tsa", on, rec)] = tsa_detector(tsa, on, rec)
            for col, tag in (("pax_total", "hri_total"), ("pax_intl_total", "hri_intl")):
                dets[(tag, on, rec)] = hri_detector(hri, col, on, rec, "strict")
    for col, tag in (("pax_total", "hri_total"), ("pax_intl_total", "hri_intl")):
        dets[(tag + "_lag", ONSET_FRAC, RECOVER_FRAC)] = hri_detector(hri, col, mode="lag")

    # ---- daily as-of table -------------------------------------------------------------------
    daily = pd.DataFrame({"date": days})
    closure = (daily["date"] >= pd.Timestamp(CLOSURE_START)) & (daily["date"] <= pd.Timestamp(CLOSURE_END))
    daily["r1_closure"] = closure.astype(int)
    daily["r1_knowable_date"] = pd.Series(pd.NaT, index=daily.index, dtype="datetime64[ns]")
    daily.loc[closure, "r1_knowable_date"] = pd.Timestamp(CLOSURE_ANNOUNCED)

    # D48 primary state + variants (section 1b)
    rc = restricted_columns(days, events)
    for c in rc.columns[1:]:
        daily[c] = rc[c].values
    if events is None and not (daily["restricted_casino_only"] == daily["r1_closure"]).all():
        raise ValueError("casino-reopen-only variant must equal R1 (closure 2020-03-17 .. 2020-06-03)")

    prim = asof_daily(dets[("tsa", ONSET_FRAC, RECOVER_FRAC)], days, "tsa")
    daily["tsa_data_through"] = prim["tsa_data_key"].values
    daily["tsa_x28_over_N365"] = prim["tsa_ratio"].values
    daily["tsa_frozen_baseline"] = prim["tsa_frozen_B"].values
    daily["r2_tsa"] = prim["tsa_state"].values
    daily["r2_tsa_onset_data_day"] = prim["tsa_onset"].values
    daily["r2_tsa_knowable_date"] = prim["tsa_knowable"].values
    daily["r2_tsa_basis"] = prim["tsa_basis"].values
    for tag, on, rec in (("on040", 0.40, RECOVER_FRAC), ("on060", 0.60, RECOVER_FRAC),
                         ("rec080", ONSET_FRAC, 0.80), ("rec090", ONSET_FRAC, 0.90)):
        daily[f"r2_tsa_{tag}"] = asof_daily(dets[("tsa", on, rec)], days, "t")["t_state"].values

    for tag in ("hri_total", "hri_intl"):
        for mode, suffix in (("strict", ""), ("lag", "_lag")):
            key = (tag, ONSET_FRAC, RECOVER_FRAC) if mode == "strict" else (tag + "_lag", ONSET_FRAC, RECOVER_FRAC)
            a = asof_daily(dets[key], days, "h")
            daily[f"{tag}_month_used{suffix}"] = a["h_data_key"].values
            daily[f"r2_{tag}{suffix}"] = a["h_state"].values
            daily[f"{tag}_knowable_date{suffix}"] = a["h_knowable"].values

    # R3 = R1 OR R2 (primary = TSA); the same union with each robustness detector
    daily["r3"] = (daily["r1_closure"].astype(bool) | daily["r2_tsa"].astype(bool)).astype(int)
    for tag in ("r2_hri_total", "r2_hri_intl", "r2_hri_total_lag", "r2_hri_intl_lag",
                "r2_tsa_on040", "r2_tsa_on060", "r2_tsa_rec080", "r2_tsa_rec090"):
        daily["r3_" + tag[3:]] = (daily["r1_closure"].astype(bool) | daily[tag].astype(bool)).astype(int)

    # ---- period tables ------------------------------------------------------------------------
    periods, grid = [], []
    names = {"tsa": "R2 TSA 28-day average vs prior-365-day normal (daily)",
             "hri_total": "R2 robustness: Harry Reid TOTAL passengers (monthly)",
             "hri_intl": "R2 robustness: Harry Reid INTERNATIONAL passengers (monthly)",
             "hri_total_lag": "R2 robustness: Harry Reid TOTAL passengers, dated month-end + 90 days (conservative lag)",
             "hri_intl_lag": "R2 robustness: Harry Reid INTERNATIONAL passengers, dated month-end + 90 days (conservative lag)"}
    for (tag, on, rec), det in dets.items():
        for onset_i, end_i in episodes_of(det):
            row = det.loc[onset_i]
            end_row = det.loc[end_i] if end_i is not None else None
            periods.append(dict(
                detector=tag, description=names[tag], onset_frac=on, recover_frac=rec,
                onset_data_period=str(onset_i)[:10] if tag.startswith("tsa") else str(onset_i),
                onset_knowable_date=_d(row["knowable"]),
                frozen_baseline=row["B"], x_over_N_at_onset=row["ratio"],
                end_data_period=(str(end_i)[:10] if tag.startswith("tsa") else str(end_i)) if end_i is not None else "open",
                end_knowable_date=_d(end_row["knowable"]) if end_row is not None else "",
                still_disrupted_at_dev_end=int(end_i is None)))
        first = [e for e in episodes_of(det)]
        grid.append(dict(detector=tag, onset_frac=on, recover_frac=rec, n_episodes=len(first),
                         first_onset=(str(first[0][0])[:10] if first else ""),
                         first_end=(str(first[0][1])[:10] if first and first[0][1] is not None else "open" if first else ""),
                         first_onset_knowable=_d(det.loc[first[0][0], "knowable"]) if first else ""))
    periods = pd.DataFrame(periods)
    grid = pd.DataFrame(grid)

    # ---- monthly summary ------------------------------------------------------------------------
    daily["month"] = daily["date"].dt.to_period("M").astype(str)
    g = daily.groupby("month")
    monthly = pd.DataFrame({
        "r1_days": g["r1_closure"].sum(),
        "r2_tsa_days": g["r2_tsa"].sum(),
        "r3_days": g["r3"].sum(),
        "r3_at_month_end": g["r3"].last(),
        "r2_tsa_at_month_end": g["r2_tsa"].last(),
        "r2_hri_total_days": g["r2_hri_total"].sum(),
        "r2_hri_intl_days": g["r2_hri_intl"].sum(),
        "r2_hri_total_lag_days": g["r2_hri_total_lag"].sum(),
        "r2_hri_intl_lag_days": g["r2_hri_intl_lag"].sum(),
        "n_days": g["date"].size()}).reset_index()
    # the monthly DATA-MONTH states and when each became knowable (one row per data month)
    for tag in ("hri_total", "hri_intl"):
        det = dets[(tag, ONSET_FRAC, RECOVER_FRAC)]
        det_r = dets[(tag + "_lag", ONSET_FRAC, RECOVER_FRAC)]
        st = pd.DataFrame({"month": [str(p) for p in det.index],
                           f"{tag}_data_state": det["state"].values,
                           f"{tag}_knowable_strict": [_d(k) for k in det["knowable"]],
                           f"{tag}_knowable_lag": [_d(k) for k in det_r["knowable"]]})
        monthly = monthly.merge(st, on="month", how="left")
    monthly["month_any_r3_day"] = (monthly["r3_days"] > 0).astype(int)
    monthly = monthly.merge(restricted_monthly(daily), on="month", how="left")
    daily = daily.drop(columns=["month"])
    return daily, monthly, periods, grid, dets


def restricted_monthly(daily):
    """Monthly view of the D48 states for readers that work month by month.  Every flag has a `__public` date:
    the last day on which the underlying daily rows could still have been unknown, so a monthly reader that
    requires `<flag>__public <= decision day` cannot look ahead.
      restricted / r3                state on the LAST day of the month, public that day
      restricted_any_day             any day of the month RESTRICTED (the z-history exclusion flag), public at month end
      restricted_at_first_open       state used for an entry at the FIRST session open of the month (row = the day
                                     before that session), public before the month starts: safe for any decision in it
      base_effect_guard              the year-ago month had a RESTRICTED day (real-time D21), public at that month's end
    For exact timing use flag_for_entry()/entry_decision() on the daily file: a signal month's trade is entered
    LATER than the month, so a month-keyed flag can miss a closure that starts in between."""
    d = daily.copy()
    d["month"] = d["date"].dt.to_period("M")
    g = d.groupby("month")
    m = pd.DataFrame({"restricted_days": g["restricted"].sum(), "restricted_casino_only_days": g["restricted_casino_only"].sum(),
                      "restricted_full_days": g["restricted_full"].sum(),
                      "restricted": g["restricted"].last(), "restricted_casino_only": g["restricted_casino_only"].last(),
                      "restricted_full": g["restricted_full"].last(), "r3": g["r3"].last(),
                      "month_end_date": g["date"].max()})
    m["restricted_any_day"] = (m["restricted_days"] > 0).astype(int)
    m["restricted__public"] = m["month_end_date"]
    m["r3__public"] = m["month_end_date"]
    m["restricted_any_day__public"] = m["month_end_date"]
    m["restricted_phase_at_month_end"] = g["restricted_phase"].last()
    m["z_history_exclude"] = m["restricted_any_day"]               # D48: months touching RESTRICTED leave the z history
    m["z_history_exclude__public"] = m["month_end_date"]
    # entry at the first session open of the month uses the row of the previous calendar day
    by_day = d.set_index("date")
    first_flag, first_pub, first_open = [], [], []
    for per in m.index:
        try:
            from src.lib.calendar import trading_days
            first = trading_days(per.start_time, per.end_time)[0]
        except Exception:                                           # calendar unavailable: first weekday
            first = pd.bdate_range(per.start_time, per.end_time)[0]
        row = first - pd.Timedelta(days=1)
        first_open.append(first)
        first_pub.append(row if row in by_day.index else pd.NaT)
        first_flag.append(int(by_day.loc[row, "restricted"]) if row in by_day.index else 0)
    m["first_session_date"] = first_open
    m["restricted_at_first_open"] = first_flag
    m["restricted_at_first_open__public"] = first_pub
    ago = m["restricted_any_day"].copy()
    ago.index = ago.index + 12
    m["base_effect_guard"] = ago.reindex(m.index).fillna(0).astype(int)
    m["base_effect_guard__public"] = (m["month_end_date"].copy().set_axis(m.index + 12)).reindex(m.index)
    m = m.reset_index()
    m["month"] = m["month"].astype(str)
    for c in ("month_end_date", "restricted__public", "r3__public", "restricted_any_day__public", "z_history_exclude__public",
              "restricted_at_first_open__public", "base_effect_guard__public", "first_session_date"):
        m[c] = pd.to_datetime(m[c]).dt.strftime("%Y-%m-%d").fillna("")
    return m.drop(columns=["month_end_date"])


def _d(ts):
    """Timestamp -> 'YYYY-MM-DD' (empty string for missing)."""
    return "" if pd.isna(ts) else pd.Timestamp(ts).strftime("%Y-%m-%d")


# ===================================================================================== 6. helpers for other jobs
def load_regime_daily(path=None):
    """Read data/regime/regime_daily.csv with parsed dates (date index)."""
    p = path or (OUT_DIR / "regime_daily.csv")
    return pd.read_csv(p, parse_dates=["date"]).set_index("date")


def flag_for_entry(entry_date, column="r3", regime=None):
    """Regime flag usable for an entry at the OPEN of the session on `entry_date`.
    D3 convention: information public on date D is usable from 17:00 ET on D, so the entry uses the row dated
    one calendar day earlier.  Returns 0/1."""
    regime = load_regime_daily() if regime is None else regime
    key = pd.Timestamp(entry_date).normalize() - pd.Timedelta(days=1)
    return int(regime.loc[key, column])


def flag_asof(ts_et, column="restricted", regime=None):
    """Regime flag usable at the Eastern-time moment `ts_et` (D3: information public on date D is usable from 17:00 ET
    on D).  A timestamp before 17:00 reads the row of the previous calendar day, from 17:00 on the row of its own day.
    A date without a time is read as the session OPEN (09:30)."""
    regime = load_regime_daily() if regime is None else regime
    t = pd.Timestamp(ts_et)
    if t.tzinfo is not None:
        t = t.tz_convert("America/New_York").tz_localize(None)
    has_time = (t.hour, t.minute) != (0, 0)
    key = t.normalize() if (has_time and t.hour >= 17) else t.normalize() - pd.Timedelta(days=1)
    return int(regime.loc[key, column])


def _sessions(start, end):
    """NYSE sessions in [start, end]; plain weekdays if the calendar library is unavailable."""
    try:
        from src.lib.calendar import trading_days
        return trading_days(start, end)
    except Exception:
        return pd.bdate_range(start, end)


def entry_decision(entry_date, planned_exit_date, column="restricted", regime=None, sessions=None):
    """REAL-TIME rule (D48, audit LA-regime_online-1): what a trader who only knew the public flags would do.
      * entry blocked if the flag usable at the entry open is set                 -> take=False
      * otherwise the position is kept until the first session open S inside (entry, planned exit] at which
        the flag is set (the closure was announced after entry): forced exit at the OPEN of S
      * otherwise the planned exit stands.
    Returns dict(take, exit_date, exit_at, reason).  Trades entered before the announcement are therefore never
    dropped because of it (the old 'holding window overlaps the closure' rule did that)."""
    regime = load_regime_daily() if regime is None else regime
    entry, planned = pd.Timestamp(entry_date).normalize(), pd.Timestamp(planned_exit_date).normalize()
    if flag_for_entry(entry, column, regime) == 1:
        return dict(take=False, exit_date=None, exit_at=None, reason="entry_blocked_while_restricted")
    sess = _sessions(entry, planned) if sessions is None else pd.DatetimeIndex(sessions)
    for s_day in sess[(sess > entry) & (sess <= planned)]:
        if flag_for_entry(s_day, column, regime) == 1:
            return dict(take=True, exit_date=pd.Timestamp(s_day), exit_at="open", reason="forced_exit_at_next_open_after_announcement")
    return dict(take=True, exit_date=planned, exit_at="planned", reason="no_regime_event_during_hold")


def overlaps_closure(entry_date, exit_date, regime=None):
    """Real-time R1 (replaces the hindsight test): is this trade blocked, i.e. is the closure flag already set for
    the entry?  A trade entered BEFORE the closure was announced is not blocked here; entry_decision() also
    gives its forced exit.  The old hindsight version is overlaps_closure_hindsight()."""
    return flag_for_entry(entry_date, "r1_closure", regime) == 1


def overlaps_closure_hindsight(entry_date, exit_date, regime=None):
    """HINDSIGHT (disclosed variant only): does the holding window [entry, exit] touch a Nevada closure day?
    It drops trades entered before the closure was public (audit LA-regime_online-1)."""
    regime = load_regime_daily() if regime is None else regime
    w = regime.loc[pd.Timestamp(entry_date).normalize():pd.Timestamp(exit_date).normalize(), "r1_closure"]
    return bool(w.max() == 1) if len(w) else False


def z_exclusion_months(decision_date, column="restricted", regime=None):
    """Months to leave out of the expanding z-score history at `decision_date` (D48): every month that had a
    RESTRICTED day and has ended before the decision day ('as they occur', no later knowledge)."""
    regime = load_regime_daily() if regime is None else regime
    cut = pd.Timestamp(decision_date).normalize()
    r = regime.loc[regime.index < cut, column]
    months = r[r == 1].index.to_period("M").unique()
    return [str(m) for m in months if m.end_time.normalize() < cut]


# ===================================================================================== 7. main
def _write(df, name):
    """Write atomically: other jobs may read the file at any moment."""
    path = OUT_DIR / name
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)
    return path


def report(daily, periods, grid):
    """Print the detected DISRUPTED periods for every detector (the numbers that go in the summary)."""
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print("\n=== DISRUPTED episodes (primary thresholds 0.50 / 0.85) ===")
    p = periods[(periods["onset_frac"] == ONSET_FRAC) & (periods["recover_frac"] == RECOVER_FRAC)]
    print(p[["detector", "onset_data_period", "onset_knowable_date", "x_over_N_at_onset", "frozen_baseline",
             "end_data_period", "end_knowable_date"]].to_string(index=False))
    print("\n=== sensitivity grid: first episode ===")
    print(grid.to_string(index=False))
    for col in ("r1_closure", "restricted", "restricted_full", "r2_tsa", "r3", "r2_hri_total", "r2_hri_intl", "r2_hri_total_lag", "r2_hri_intl_lag"):
        on = daily.loc[daily[col] == 1, "date"]
        print(f"{col:20s} days flagged: {len(on):5d}  first {on.min().date() if len(on) else '-'}  last {on.max().date() if len(on) else '-'}")


def main():
    nv = closure_table()
    _write(nv, "nv_closure.csv")
    _write(policy_events_table(), "policy_events.csv")
    daily, monthly, periods, grid, dets = build_all()
    _write(daily, "regime_daily.csv")
    _write(monthly, "regime_monthly.csv")
    _write(periods, "regime_periods.csv")
    _write(grid, "regime_sensitivity.csv")
    print(f"wrote {len(nv)} NV events, {len(daily)} daily rows ({daily['date'].min().date()} .. "
          f"{daily['date'].max().date()}), {len(monthly)} months, {len(periods)} episodes -> {OUT_DIR}")
    report(daily, periods, grid)
    return daily, monthly, periods, grid


if __name__ == "__main__":
    main()
