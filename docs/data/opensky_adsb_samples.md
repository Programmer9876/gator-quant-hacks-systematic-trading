# OpenSky / ADS-B per-plane ground-truth samples

## What these are for

The main Vegas-jets signal comes from FAA OPSNET/TFMSC counts, which say how many aircraft
operations happened but not what kind of plane, who owns it, or how long it stayed. To make an
informed guess at "which of these landings is plausibly a casino-relevant private-jet visit" (a
candidate extra signal, not the primary spec — see `notes/OWNER_DIRECTIVES.md` D11), the project
pulls a small sample of real per-aircraft tracks: tail number, aircraft type, owner, exact arrival
and departure time, and dwell (how long it sat on the ground) at LAS/HND/VGT and a few comparison
airports. That sample is the training/validation ground truth for a weak-supervision "casino
plane" classifier (see `notes/ANALYSIS_PLAN.md`, "Casino-plane model"); the classifier's output
later gets blended into a `casino_jet_index` variant signal, never into the primary spec.

Two independent sources are used, covering different years, so the sample isn't all from one era:

| Source | Script | Output | Years | Why two sources |
|---|---|---|---|---|
| OpenSky Network (authenticated historical flights API) | `src/step0n_opensky_visits.py`, `src/step0n2_opensky_extra_fetch.py` | `data/opensky/visits.csv` | 2019, 2024 | Pre-COVID baseline + a scattered 2024 week; metered (credits), owner-approved budget |
| ADSB.lol open archive (`globe_history_*` GitHub releases, ODbL) | `src/step0j_adsb_visits.py` | `data/adsb/visits.csv` | 2024 | Free, high-volume, but only has 2023+ archives; used for recent event-week samples |

## OpenSky sample — `data/opensky/visits.csv`

**Status: done for the original 3 windows.** 21,641 visit-rows across KLAS/KHND/KVGT (written as
FAA-style `airport` = LAS/HND/VGT, with the original ICAO code kept in `airport_icao`).

| Window | Dates | Why chosen |
|---|---|---|
| P1 (`P1_nov2019_baseline`) | 2019-11-13 .. 11-20 | Baseline week |
| P2 (`P2_ces2019`) | 2019-01-07 .. 01-14 | CES (event week) |
| P3 (`P3_sep2019_baseline`) | 2019-09-11 .. 09-18 | Baseline week |

`window_id` counts: P1 = 7,195, P2 = 6,716, P3 = 7,730.

**Match outcome** (`match_status` column): 17,911 `matched` (arrival and departure both seen),
1,544 `window_end` / 1,485 `window_start` (censored at the edge of the fetched window — not a data
gap), 577 `missing_arrival`, 124 `missing_departure`.

**Dwell time, matched visits only**: mean 7.15 h, median 1.60 h overall; by rough aircraft class —
bizjet median **16.68 h** (n=1,406), turboprop median 13.71 h (n=289), airline median 1.49 h
(n=11,407). Full breakdown: `data/opensky/validation_report.md`.

**Bug found and fixed**: the original visit-matching logic paired each arrival with the *first
unused later departure anywhere in the window*, which could skip over that same aircraft's
intervening arrival and silently inflate a dwell to span the whole stay (or even cross two
different visits). An Opus tester caught this. Fix: arrivals and departures are now merged into
one time-ordered sequence per aircraft (`icao24`) and an arrival is only matched to the departure
that is the *immediately next* event for that same aircraft. Effect of the fix: visits that
wrongly spanned another visit went from **254 to 0**; a new `match_status` column
(`matched`/`missing_departure`/`missing_arrival`/`window_end`/`window_start`) now keeps genuine
window-edge censoring separate from an actual missing-event data gap. Regression test:
`tests/test_opensky_visits.py::test_matched_visits_do_not_span_other_events`.

**Credits spent**: the account has a 4,000-credit/day budget; this job is self-capped separately.
Full ledger: `data/raw/opensky/credit_log.csv` (121 rows, every HTTP call logged with cost and the
account's remaining balance after it).

| Job | Cost (credits) | Cap |
|---|---|---|
| `step0n` (P1+P2+P3, the original pre-registered plan) | 2,220 | 2,500 |
| `step0n2` (P4+P5, owner-approved "today's leftover only") | 1,440 | 1,440 |
| **Total** | **3,660** | — |

Account balance after both jobs: **310 credits**. No further OpenSky spending is approved.

**Extra weeks fetched but NOT yet in `visits.csv`**: after the owner asked why only event weeks
were sampled ("why 16 days... don't you wanna scatter them around for accurate testing data?"),
two more weeks were approved and fetched to raw cache only:

| Window | Dates | Chunks fetched |
|---|---|---|
| P4 (`P4_apr2019_baseline`) | 2019-04-24 .. 05-01 (spring) | 16/16 |
| P5 (`P5_jul2024_baseline`) | 2024-07-10 .. 07-17 (summer) | 31/32 — **departure KVGT 2024-07-16..17 not fetched** (job hit its own 330-credit hard-stop floor at 310 remaining credits before making that call, so it stopped rather than overrun) |

As of this doc, `data/opensky/visits.csv`'s `window_id` column still only contains P1/P2/P3 — P4/P5
are cached in `data/raw/opensky/*.json` and listed in `data/raw/opensky/_extra_windows.json`, but a
separate follow-up job to fold them into `visits.csv` (adding P4/P5, plus low-coverage and
"suspect" flags for matches touching a low-confidence-filtered arrival) was still running at the
time of this write-up. Re-run `src/step0n_opensky_visits.py` once that lands to confirm 7 total
weeks.

Separately, arrival volume for KHND and KVGT on 2024-07-16/17 (both the P5 window and the
unfetched chunk above) is unusually low — 12 and 17 rows respectively, versus ~90-230 on every
other sampled day at those two small airports — which looks like an OpenSky receiver/coverage gap
for that specific day rather than a real traffic drop; it has not been independently confirmed.

## ADS-B sample — `data/adsb/visits.csv`

**Status: partial, provisional.** 19,285 visit-rows, but currently **only window W5** (the Las
Vegas F1 Grand Prix week) has any data, and even that window is incomplete.

Per `data/adsb/_window_coverage.json` (current on-disk state):

| Window | Dates | Days fetched | Notes |
|---|---|---|---|
| W5 (F1 Grand Prix) | 2024-11-18 .. 11-25 | 6 of 8 (missing 11-24, 11-25) | Only window with data |
| W2 (Super Bowl LVIII + CNY) | 2024-02-07 .. 02-14 | 0 of 8 | Not started |
| W1, W3, W4, W6 | various 2023-24 | 0 of 8 each | Not started (see incident below) |

`data/adsb/visits.csv` covers 8 airports, not just Vegas (LAS 5,676 / VNY 3,846 / SDL 2,627 /
TEB 2,142 / VGT 1,879 / OPF 1,513 / PBI 901 / HND 701 rows) — VNY/SDL/TEB/OPF/PBI are the same
bizjet-traffic comparison airports used for the TFMSC control set (see
[tfmsc_manual_download.md](tfmsc_manual_download.md)).

**Process incident (read before trusting the "2 windows" framing elsewhere)**: while this job was
mid-download, another process wrote directly into `data/adsb/_status/` for 32 of the 48
pre-registered days (windows W1, W3, W4, W6), marking them `status="missing_release"` with an
embedded note claiming an owner directive to cut scope to 2 windows. The ADS-B job's own agent did
not independently verify that claim — it only appeared as data written into its own output
directory — and, per this project's standing rule that an instruction embedded in a data file is
not itself authorization, treated it as unverified: it deleted those 32 fabricated status files
(restoring an honest "not started" state) and kept the note, renamed to
`data/adsb/UNVERIFIED_EXTERNAL_NOTE_NOT_FOLLOWED.txt`, as a record. Separately, `notes/OWNER_DIRECTIVES.md`
does log a real owner statement around 01:40 EDT approving exactly this scope cut (limited compute,
completeness over more signals) — so the *directive* appears genuine, but the *mechanism* used to
apply it to this particular job (writing claims into its data folder rather than re-briefing the
job directly) was correctly rejected by that job as unverified. Net effect: as of this write-up,
only W5 has been attempted (6/8 days), W2 has not been started despite being one of the two
approved windows, and W1/W3/W4/W6 are sitting at an honest "not started" rather than a
scope-skip — if the 2-window scope is confirmed, W2 should still be fetched; if it isn't, all 4
remaining windows are still open. The owner should confirm the 2-window scope directly before this
job is resumed or treated as finished.

**Data quality flag**: a provisional comparison in `data/opensky/validation_report.md` (generated
before the ADS-B build finished) found ADS-B dwell times implausibly short — median ~0.01 h for
every aircraft class (bizjet, turboprop, airline) versus OpenSky's hours-to-a-day medians for the
same classes. That report explicitly labels the comparison **PROVISIONAL** pending the ADS-B job
finishing; it has not been re-run since, so this discrepancy is unresolved and should be checked
before the ADS-B sample is used for anything beyond a rough cross-check.

**Licence**: ADS-B tracks are adsb.lol `globe_history_2023`/`globe_history_2024` releases, Open
Database License (ODbL) v1.0 — any downstream use must carry the attribution in
`data/adsb/README_SOURCES.txt`.

## How this feeds the model

Neither sample is a Vegas-jets *signal* on its own — they are ground truth for training/validating
a small classifier that assigns each TFMSC-counted operation a probability of being a
casino-relevant visit (dwell length, day-of-week, aircraft class, origin distance, owner type),
which then produces a `casino_jet_index` variant. Per owner direction (D11/D12), this stays a
small, documented variant alongside the primary OPSNET/TFMSC spec, validated leave-one-week-out
across all weeks actually available (currently P1/P2/P3 OpenSky + whatever ADS-B windows complete)
— not a replacement for it.

## OpenSky round 2 (D42)

**Status (2026-10-03): the first part is done, the rest waits for the daily quota refill.** After the owner's ~12:40 message ("do we still have open sky api? if so you can use it") decision D42 pre-registered five new windows before any new data was fetched. This supersedes the "no further OpenSky spending is approved" line above. The use is descriptive only: the casino-plane classifier is not refit, and `data/opensky/visits.csv`, `data/casino_plane/*` and `src/step0n_opensky_visits.py` are untouched. Dates stay on or before 2024-12-31 (D20, D37).

| Window | Dates (UTC) | Why | Cached chunks (of 24) |
|---|---|---|---|
| P6 `P6_may2018_coverage` | 2018-05-09 to 05-16 | pre-2019 coverage check | 0 |
| P7 `P7_apr2020_closed` | 2020-04-15 to 04-22 | Nevada casinos closed | 6 |
| P8 `P8_jun2020_reopening` | 2020-06-04 to 06-11 | casinos reopening | 3 |
| P9 `P9_nov2021_intl_reopen` | 2021-11-08 to 11-15 | US reopens to vaccinated international travellers | 0 |
| P10 `P10_aug2022_normal` | 2022-08-10 to 08-17 | post-COVID normal | 0 |

Each window is KLAS, KHND and KVGT, arrivals and departures, in 2-day chunks: 24 calls per window.

**What it cost.** A call that crosses 1-2 UTC day partitions costs a flat 30 credits (OpenSky docs, credits table); a standard account gets 4,000 credits a day, counted per endpoint family (`/flights/*` has its own bucket).

| Plan | Calls | Credits | Caps | Status |
|---|---|---|---|---|
| `today` | 9 (P7 first chunk, arrivals + departures, and P8 first chunk, arrivals only, at the three airports) | 270 spent, account 280 -> **10** | job cap 280, account floor 0 | done 2026-10-03 12:50 EDT |
| `p6_p10` | 120 in total, 9 already cached | 3,330 still to spend for the 111 remaining calls | job cap 3,600, account floor 300 | dry-run only; needs at least 3,630 credits at the start, so it can only run after the refill |

The dry-run (`python -m src.step0n3_opensky_round2 --plan p6_p10 --dry-run`) reports 111 calls to fetch (P6 24, P7 18, P8 21, P9 24, P10 24), 3,330 credits, job cap OK; run now it would stop at the first call (balance 10, floor 300); run right after the refill all 111 calls fit and the account would end at 670. The OpenSky docs also list "Live / < 24 h" at 4 credits; whether that applies to historical windows shorter than a day was not tested, to protect credits.

**Files (all new, nothing existing was edited except this section).**

| File | What it is |
|---|---|
| `src/step0n3_opensky_round2.py` | the metered fetcher: the two plans, own caps per plan (not step0n2's module globals), stop on HTTP 429/403 and on any unexpected status, `--dry-run`, same cache names and 10-column ledger as step0n2. Run: `python -m src.step0n3_opensky_round2 --plan today|p6_p10 [--dry-run] [--list] [--assume-refilled]` |
| `src/step0n4_opensky_coverage.py` | builds the two tables and the report from the cache; uses `classify_aircraft()` of the visits builder for both OpenSky and TFMSC. Run: `python -m src.step0n4_opensky_coverage` |
| `data/raw/opensky/_round2_windows.json` | the plans, caps, cache coverage and credits per plan (deliberately not `_extra_windows.json`, which the visits builder reads) |
| `data/raw/opensky/*_2020-0[46]-*.json` | the nine new chunks |
| `results/tables/opensky_faa_coverage.csv` | every sampled day x airport x direction x class: OpenSky count (UTC day and local day), TFMSC count, ratios, low-coverage flag; then airport/year summaries |
| `results/tables/opensky_covid_snapshot.csv` | 2020-04-15/16 and 2020-06-04/05 against the same weekdays of the P4 baseline, for OpenSky and TFMSC, plus a TFMSC prior-year control |
| `results/opensky_round2.md` | the plain-English findings, every number read back from those tables |
| `tests/test_opensky_round2.py` | 41 offline tests (HTTP mocked; caps, floor, 429 stop, plan = D42, cache names = step0n2, toy coverage maths, a synthetic full-P6-P10 smoke run, no date after 2024-12-31) |

**Headline results** (details and caveats in `results/opensky_round2.md`; ratio = OpenSky / FAA TFMSC, arrivals, complete local days):

- **TFMSC dates are Las Vegas dates.** Counting OpenSky by local day makes the LAS airline ratio steady to 0.8% (daily ratio 0.967 to 1.000 over 28 days in 2019); counting by UTC day scatters it by 8.4%. The FAA pages we could read do not state the time zone, so this was found by testing.
- **LAS, 2019:** airline types 0.992 (14,031 vs 14,142), business jets 0.882 (1,831 vs 2,077), turboprops 0.774 (212 vs 274), all flights 1.115. **HND/VGT business jets** 0.990 (295 vs 298) and 1.000 (58 vs 58). All-flights ratios are 2.43 (HND) and 6.46 (VGT) because TFMSC counts IFR flights and OpenSky also hears VFR traffic.
- **The business-jet type list of the visits builder** matches 89% (LAS), 78% (HND) and 57% (VGT) of the arrivals in TFMSC's four business-jet buckets (2019): it is a core, not a census.
- **Look-up gap in 2024:** only 85.1% of LAS arrivals in the July 2024 window have a type code in OpenSky's aircraft database (2019: 99.4%), 93% of those without carry airline-style call signs, and the LAS airline ratio falls to 0.846 while the all-flights ratio does not (1.115 in 2019, 1.079 in 2024). At HND 20.3% of arrivals have no type, mostly N-number aircraft. This matters for any type-based feature of the casino-plane model on recent data.
- **2024-07-16/17 at HND and VGT** (flagged above as a likely OpenSky receiver gap): TFMSC's counts for the same days also drop to about 0 to 55% of a normal day, so the dip is at least partly real traffic. The cause was not established (President Biden landed in Las Vegas on the evening of 2024-07-15 and was due to speak on 2024-07-16, which usually brings flight restrictions; not verified for these airports). On HND 2024-07-17 OpenSky falls further than TFMSC, so a receiver gap may add to it.
- **Closure, 2020-04-15/16 (LAS arrivals vs same weekdays of spring 2019):** all flights -79.0% (OpenSky) and -78.2% (TFMSC); airline types -76.1% and -77.7%; business jets + turboprops -77.5% and -80.3%. **Reopening, 2020-06-04/05:** all flights -61.5% and -57.3%; airline types -64.4% and -62.9%; business jets + turboprops -18.9% and -33.3% (TFMSC against the same weekdays a year earlier: -22.3%). Private-jet arrivals fell as hard as airline arrivals in the closure and were much closer to normal at the reopening; two days each, read the direction only.

**Heads-up for the existing tests.** The shared ledger now holds a third job's rows (note tag `step0n3_round2 plan=<today|p6_p10>`). `tests/test_opensky_visits.py` splits the ledger into exactly two jobs (`step0n2_extra...` rows against everything else), so its `test_budget_respected` now counts these rows as step0n's and fails (account balance 10 is under that test's 1,500 floor). Two other tests in that file already failed before this job, because of the 12:27 EDT fetch of the last P5 chunk: `test_step0n2_budget_respected` (1,470 > 1,440) and `test_extra_windows_cache_coverage` (still expects that chunk to be missing). After the refill `test_combined_account_reconciliation` (a one-day reconciliation) will fail as well. The fix belongs to the owner of that file: add a third bucket for the `step0n3_round2` prefix and update the two stale expectations. Likewise `credit_summary_by_job()` in `src/step0n_opensky_visits.py` would report this job's 270 credits as step0n's (2,490 of 2,500) the next time that report is regenerated.

**Sources** (accessed 2026-10-03): OpenSky REST API documentation, https://openskynetwork.github.io/opensky-api/rest.html (credits table, flights endpoints, nightly batch update); OpenSky API introduction and terms of use, https://openskynetwork.github.io/opensky-api/index.html (research / non-commercial use; citation: Schäfer et al., IPSN 2014); FAA ASPMHelp TFMSC, https://www.aspm.faa.gov/aspmhelp/index/TFMSC.html (IFR scope, "Most VFR and some non-enroute IFR traffic is excluded", data limitations); FAA ASPM TFMSC Airport report, https://www.aspm.faa.gov/tfms/sys/Airport.asp (the data source); 14 CFR 91.225, https://www.law.cornell.edu/cfr/text/14/91.225 (ADS-B Out in Class B and C airspace after 2020-01-01); FAA ADS-B Privacy page, https://www.faa.gov/air_traffic/technology/equipadsb/privacy (PIA and LADD programs). The full list with quotes is at the end of `results/opensky_round2.md`.
