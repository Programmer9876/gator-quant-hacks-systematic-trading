# Private Jets Into Las Vegas as a Predictor of Casino Stock Returns

*A pre-registered, cost-aware backtest with no-look-ahead information timing, a correlation-sweep factor
study, a weak-supervision "casino plane" classifier, and walk-forward model validation with overfitting
controls.*

Gator Quant Hacks — development draft, 2026-10-03. Status: data build, event study, factor library, and
correlation sweep are complete; sleeve backtests, costs, combination, the trained model, and the
casino-plane classifier are still running (see §8). This draft is written so every section stands on its
own once those results land — placeholders are marked `{{RESULT: ...}}` and are **not** invented numbers.

**Provenance of every number in this draft.** The results tables this thesis quotes are regenerated in place by
concurrent background jobs (several changed more than once while this draft was being written). To keep every
quoted figure traceable to a fixed file, byte-identical copies of each source table were frozen at the moment of
this draft's final edit into `results/thesis_snapshot/` (one sha256, size and live-file timestamp per file in
`results/thesis_snapshot/MANIFEST.md`). Where a section cites a live path such as `results/tables/corr_sweep.csv`,
the numbers printed here come from that path's frozen copy; if the live file has since changed, the snapshot — not
this prose — is the record of what was measured, and the section should be re-checked against the live file before
the thesis is finalized.

---

## Abstract

{{RESULT: 150–250 word abstract, written last, after Steps 2–7 and the correlation sweep have final
numbers. Should state the hypothesis, data, primary-spec result (sleeve Sharpe/drawdown, gross and net),
the event-study gate finding, the correlation-sweep headline, the trained-model result with its
overfitting haircut (Deflated Sharpe Ratio, PBO), and the one-sentence limitation (N≈80–94 monthly
observations; see §11).}}

---

## 1. Introduction & Hypothesis

Las Vegas casino revenue is unusually exposed to a small number of high-spending visitors: baccarat
alone can swing the Strip's monthly win by tens of millions of dollars depending on the house's luck on
a handful of large bets (the "hold" effect; see §2.3). If a meaningful share of these high-rollers travel
by private aircraft, then the volume and composition of private-jet traffic into the three
general-aviation-heavy Las Vegas airports — Harry Reid International (LAS), Henderson Executive (HND),
and North Las Vegas (VGT) — should carry information about gaming volume before it is reported, and
potentially about the stocks of the casino operators most exposed to the Las Vegas Strip.

**Hypothesis.** Private-jet traffic into Las Vegas (LAS/HND/VGT), measured from FAA FAA OPSNET and TFMSC
counts [1][2] and controlled for national private-aviation activity (so the signal isolates
*Vegas-specific* travel, not a general rise in business aviation), predicts (a) same-month Las Vegas
Strip gaming volume, and (b) the subsequent stock returns of casino operators concentrated on the Las
Vegas Strip, net of realistic trading costs.

**Universe.** The hypothesis is tested on a basket of MGM Resorts (MGM) and Wynn Resorts (WYNN) — the two
major operators with the largest, most pure-play exposure to the Las Vegas Strip — hedged against Red
Rock Resorts (RRR) and Boyd Gaming (BYD), two regional/locals-market operators with Las Vegas-area but
non-Strip, non-whale-driven revenue. The hedge is designed to cancel out Las Vegas *macro* conditions
(local economy, weather, broad travel demand) that would move all four names together, isolating the
part of MGM/WYNN's return that is specific to Strip high-roller demand. Caesars (CZR) is used only as a
robustness basket member through 2026-02-25 — the last trading day before buyout rumors broke (an FT report
hit 2026-02-26, and the stock moved ~19–20%) and well before the definitive $31.00/share, ~$17.6B all-cash
agreement was actually signed on 2026-05-28 (`data/corporate_events.csv`; [3]) — because the deal-arbitrage
dynamics that followed would otherwise contaminate its price relative to Vegas fundamentals. Las Vegas Sands (LVS) is excluded entirely: it sold its last
Las Vegas property (The Venetian/Palazzo) on 2022-02-23 [4] and has had zero Las Vegas exposure since.

**Why this might work, and why it might not.** The economic logic — a whale's private flight to Vegas is
a leading indicator of a whale's bet in Vegas — is intuitive but has at least three threats to validity
that this project tries to address head-on rather than around: (i) the jet counts are *aggregate*
operations counts, not individual passenger itineraries, so "excess private jets this month" is a noisy
proxy for "excess high-roller visits this month"; (ii) even if the gaming-volume relationship holds, the
*stock market* may already price in Strip gaming trends from other public information (hotel occupancy,
analyst channel checks, same-store-sales commentary) well before NGCB's monthly report makes the jet
signal's target observable, in which case the jets would predict the *fundamental* but not the *tradeable
return*; and (iii) with roughly 80–94 non-COVID monthly observations in the development sample, almost
any back-tested trading rule risks finding a historically good-looking pattern that will not repeat (see
§11). Section 3 (event study) and §7 (overfitting controls) are built specifically to surface (ii) and
(iii) honestly rather than only reporting the headline Sharpe ratio.

---

## 2. Data

All datasets are point-in-time: every monthly/daily value in `data/model_data.csv` and
`data/factors_monthly.csv` carries, directly or through a documented release-lag rule, the date on which
it actually became public (§3). This section documents every dataset used anywhere in the project, what
it is, where it came from, how it was built, and how it was validated.

### 2.1 Primary jets & gaming data (`data/model_data.csv`)

`data/model_data.csv` is the monthly master table (2015-01 → 2026-08) that everything else is built on. It
reconstructs HANDOFF.md's pre-supplied tables from the owner's raw source files, because those pre-built
CSVs were not present in the project folder when work began (docs/DECISIONS.md D1).

| Series | What it is | Source |
|---|---|---|
| `vegas_private`, `vegas_yoy` | Air-taxi + general-aviation operations at LAS+HND+VGT | FAA OPSNET [1] |
| `natl_control_yoy`, `excess_natl` | National (ex-Vegas) private-ops YoY, and Vegas YoY minus it | FAA OPSNET [1] |
| `bizjet_ops`, `longrange_ops`, `lr_share`, `lr_share_chg` | Business-jet and long-range-jet (Gulfstream/Global/Falcon-class) operations at Vegas, and the long-range share of bizjets | FAA TFMSC [2] |
| `longrange_excess_natl`, `bizjet_excess_natl` | Long-range / bizjet YoY minus the national OPSNET control (§2.1.1) | derived |
| `bacc_handle`, `bacc_win`, `bacc_hold`, `slot_handle`, `slot_win`, `strip_total_win` | Las Vegas Strip baccarat and slot volume/win, and total Strip win | Nevada Gaming Control Board (NGCB) "Gaming Revenue Information" PDF reports, downloaded directly from gaming.nv.gov [5] |
| `exp_bacc_hold`, `hold_luck`, `luck_dollars_k` | Expected hold (trailing 12 months, month t excluded), actual minus expected ("luck"), luck in thousands of dollars | derived, see §2.3 |
| `cny_month`, `covid_flag` | Chinese New Year month flag; COVID exclusion window 2020-03..2022-06 | derived |

**2.1.1 Why a "national control."** Raw Vegas jet-traffic growth could simply track a nationwide rise in
business aviation unrelated to gambling. `excess_natl` and `longrange_excess_natl` subtract the YoY growth
rate of OPSNET private operations at the rest of the country (`natl_control_yoy`) from Vegas's own YoY
growth, so the signal isolates Vegas-specific travel. `tebpbi_control_yoy`/`excess_tebpbi` (Teterboro +
Palm Beach) is kept only as a second, older control for robustness. docs/DECISIONS.md D5 notes that no
national-level TFMSC (aircraft-type-detail) file was supplied, so the long-range control also uses the
all-GA OPSNET national series rather than a true national long-range count — see §2.1.2.

**2.1.2 Open data gap — TFMSC control airports.** A genuinely aircraft-type-level control (ten named
business-aviation airports: Teterboro, Palm Beach, Van Nuys, Scottsdale, Opa-locka, Westchester, Dallas
Love, Centennial, Chicago Midway, Aspen — chosen to span regions and traveler types, see
`docs/data/tfmsc_manual_download.md`) requires an authenticated FAA ASPM login that this project does not
have; an anonymous request to `https://www.aspm.faa.gov/tfms/sys/Airport.asp` is redirected before any
query form is served [2]. Until that manual pull happens, the long-range control falls back to the
all-GA, no-type-detail OPSNET national series — a documented, weaker stand-in (`docs/data/tfmsc_manual_download.md`,
docs/DECISIONS.md D5).

**2.1.3 Validation.** `results/checkpoint_step0.md` reports every data-coverage detail
(`results/tables/data_coverage.csv`, 41 rows) and reproduces HANDOFF.md's five pre-registered
"findings so far" correlations independently from the rebuilt raw data (`results/tables/findings_reproduction.csv`):

| Signal | Target | Owner's reported r | Rebuilt r | N |
|---|---|---:|---:|---:|
| `excess_natl` | `slot_handle_yoy` | 0.46 | **0.4263** | 80 |
| `excess_natl` | `bacc_handle_yoy` | 0.08 | **0.0517** | 80 |
| `longrange_excess_natl` | `bacc_handle_yoy` | 0.45 | **0.4168** | 80 |
| `lr_share_chg` | `bacc_handle_yoy` | 0.46 | **0.3988** | 80 |
| `longrange_excess_natl` | `slot_handle_yoy` | ~0 | **0.0502** | 80 |

All five correlations reproduce the owner's reported sign and land within about 0.03–0.06 of the owner's
point estimate on the same N=80 (2015-01..2024-12, non-COVID months) window — a fidelity check that the
rebuilt pipeline reconstructs the original dataset correctly, not a new finding. `hold_luck`'s standard
deviation reproduces at 3.46 percentage points against the owner's recalled "~4.3 pts/month"; §2.3
documents a dedicated 16-combination investigation into that gap, which found no bug and no definition
variant that closes it. The closest match found anywhere in that investigation is not a definition variant
at all but a different statistic computed on the same, unmodified series: the standard deviation of the
year-over-year change in `bacc_hold` is 4.24 percentage points (N=80), close to the owner's figure; §2.3
lists this alongside two further untested candidate explanations for the remaining gap.

Independent cross-checks of the two FAA PDF parsers against hand-transcription by vision-capable agents
(36 sampled pages: 16 facility OPSNET, 10 national OPSNET, 10 TFMSC; `results/vision_vs_parser.md`) found
**zero parser bugs**: all 905 vision-transcribed OPSNET rows and all 463 TFMSC data rows match the parsed
CSVs in every cell (100%), including two full-report grand-total rows checked against column sums of the
*entire* 591-page facility PDF. The only mismatches (17 cells, 6 TFMSC "Sub-Total" rows) were tracked down
to a genuine quirk in how the FAA's own report-writer closes subtotal groups (it keeps a running
accumulator across an airport/date break unless the specific column's own value changes) and were
reproduced exactly by re-implementing that exact logic — not a transcription or parsing error, and with no
effect on any downstream data because the data-building scripts never read subtotal rows.

**2.1.4 Known data issues** (`results/checkpoint_step0.md`): OPSNET has small genuine gaps (HND missing 13
scattered days 2025-07..2026-05; PBI missing 54 consecutive days through 2026-07-08); the OPSNET files
used are the FAA's final/revised counts (pulled 2026-10-02), not first-release counts, a small look-ahead
risk specific to the two national-control series; two NGCB Strip-gaming PDFs (2020-04, 2020-05) are
unparseable scanned images with no OCR available, falling inside the COVID exclusion window; TFMSC itself
posts up to 31 days after month end and is not live-available, which is why Sleeve B needs a day-1 ADS-B
proxy (§5); and `src/step0f_market_data.py`'s macro-release-date handling for two FRED series had a
confirmed shutdown-era look-ahead bug — it has no effect on `model_data.csv` (OPSNET/TFMSC/NGCB only) and
is fixed at the point it is actually used (§2.2).

### 2.2 Factor library (`data/factors_monthly.csv`, `data/factor_catalog.csv`)

The correlation sweep (§6) and the trained model (§7) draw on a 195-factor library of monthly series —
tourism, airport traffic, Macau gaming, macro, market prices, and online gambling — assembled from six
source files into one point-in-time table (142 months × 391 columns, 2015-01..2026-10). Every factor is
stored as a pair of columns, `<factor>` and `<factor>__public` (the date that value actually became
known), and the single sanctioned reader, `src/lib/factors.py`'s `as_of(date)`, returns only values public
as of that date. Full write-up: `docs/data/factor_library.md`.

| Group | Count | Publisher | Coverage |
|---|---:|---|---|
| `airport_*` | 38 | Clark County Dept. of Aviation / Harry Reid Intl monthly Traffic Summary [6] | 2019-01..2026-08 |
| `lvcva_*` | 26 | LVCVA Research Center, "Executive Summary of Southern Nevada Tourism Indicators" [7] | 2019-01..2026-08 |
| `macau_*` | 6 | DICJ (Macao Gaming Inspection and Coordination Bureau), monthly GGR feed [8] | 2015-01..2026-09 (GGR only) |
| `extra_*` (TSA) | 2 | TSA Passenger Volumes [9] | 2019/2020..2026-09 |
| `extra_*` (yfinance) | 51 | Yahoo! Finance: luxury/travel names, gaming REITs, Asia FX/indices, BTC-USD | 2015..2026-09 |
| `extra_*` (FRED) | 18 | FRED (St. Louis Fed) macro series [10] | 2014/2015..2026-09 |
| `mkt_*` (yfinance) | 44 | Casino, Macau-exposed, and market tickers | 2015-01..2026-10 |
| `mkt_*` (FRED) | 10 | FRED macro indicators | 2015-01..2026-08/09/10 |

42 of 195 factors have a confirmed `actual` public date; the remaining 153 use a documented, conservative
`release_rule` (recorded per-factor in `data/factor_catalog.csv`). The **online-gambling draw-away
factor** (`data/factors/online_gambling_monthly.csv`: New Jersey DGE iGaming/sports-wagering revenue [11],
Nevada mobile-sports share — checked, found not separable from NGCB's published tables, documented as
`NaN` — and AGA quarterly U.S. online-share estimates [12]) is built and validated (NJ iGaming figures
independently match DGE's own reported CY2023/CY2024 totals) but, due to a timing gap between two parallel
build jobs, is **not yet merged** into `factors_monthly.csv`/`factor_catalog.csv` as of this draft; it is
already included directly in the correlation sweep (§6) under category `draw_away`.

**Known limits** (`docs/data/factor_library.md`, read in full before using any one factor): LVCVA and
Harry Reid Intl have no usable machine-readable data before 2019-01; FRED values are today's revised
vintage, not point-in-time ALFRED first-release values (except where a specific shutdown-delay date was
confirmed and hard-coded, see below); Macau's VIP/mass GGR split and visitor arrivals have been
unpublished by DICJ since 2022 and are left `NaN`, not fabricated; and the TFMSC control-airport gap of
§2.1.2 means the library has no `tfmsc_control_*` columns yet.

**Shutdown-delay fix (D15).** A 2018-19 U.S. government shutdown, and later 2025-26 delays, pushed several
BEA/BLS releases (real disposable income, personal saving rate, unemployment) weeks past their normal
schedule. A `SHUTDOWN_RELEASE_OVERRIDE` table with confirmed actual release dates is applied inside
`step0u_factor_library.py` — i.e. exactly where these series are read for the sweep and model — rather
than in the upstream job that owns the raw macro files, to avoid two parallel jobs editing the same file;
`data/model_data.csv` (the primary spec) does not use these macro columns at all and is unaffected either
way.

### 2.3 The "hold-luck" reversal signal and its reproduction gap

Casino "hold" is the share of money wagered that the house actually keeps; because a handful of very
large baccarat bets have outsized variance, a month's *realized* hold can swing well away from its
*expected* value purely from randomness, independent of how much was actually wagered — "luck," not a
change in business. `hold_luck = bacc_hold − exp_bacc_hold`, where `exp_bacc_hold` is the trailing
12-calendar-month mean of `bacc_hold` (month t excluded), is Sleeve C's reversal signal (§4).

A dedicated 16-combination investigation (`results/hold_luck_investigation.md`) reproduces the
pre-registered formula exactly (std = 3.4604 percentage points, N=80, matching
`results/tables/findings_reproduction.csv` to the fourth decimal) and checked `model_data.csv`'s hold
columns for an actual bug: `bacc_win/bacc_handle == bacc_hold` to float precision; `exp_bacc_hold` exactly
reproduces a from-scratch rolling computation; every value matches `strip_gaming_monthly.csv` exactly.
**No bug was found.** Every one of 16 plausible alternate readings of the HANDOFF sentence (baccarat-only
vs. combined with mini-baccarat; including vs. excluding COVID months from the trailing window; including
vs. excluding the current month in its own baseline; non-COVID-only vs. all-months for the standard
deviation itself) was tried, without changing the pre-registered `hold_luck` formula itself; the closest of
the 16 reaches 3.8578 points, still 0.44 points short of the owner's recalled "~4.3." A further,
formula-unchanged check of a *different* statistic on the same series — the standard deviation of the
year-over-year change in `bacc_hold` — gives **4.2403** points (N=80), the closest match found anywhere in
this investigation. `results/hold_luck_investigation.md` lists three untested candidate explanations for
the remaining gap, none confirmed over the others: (1) the owner's "~4.3" may be an approximate
recollection from HANDOFF.md's own prose rather than a value computed identically to this reproduction;
(2) the owner's `bacc_hold` history may come from a different NGCB revision vintage than the PDFs this
project parsed; (3) a 24-month or calendar-anchored trailing window, not tried here because it would change
the pre-registered window's length/shape rather than just its COVID-handling or alignment (full detail in
`results/hold_luck_investigation.md`).

### 2.4 Market data

`data/ohlcv_daily.csv` (yfinance daily OHLCV + adjusted close, 2015-01-01..2026-10-02, 22 column-groups,
`results/checkpoint_step0.md`) is the fallback/liquidity source; minute and hourly bars for MGM, WYNN,
RRR, BYD, CZR, LVS, SPY (Databento `XNAS.ITCH`, schemas `ohlcv-1h`/`ohlcv-1m`, 2018-05-01..2026-09-30,
timestamps converted to America/New_York) [13] are the primary fill-timing source, used for entries/exits
and documented in `data/databento_coverage.csv`; three reduced-quality days and two NaN-OHLC-but-nonzero-volume
SPY after-hours bars are known and tolerated (`results/checkpoint_step0.md`). Databento spend, as of the
spend log's own last timestamp, 2026-10-03T02:53:22 (a live snapshot — the multi-venue liquidity pull,
§4.4, was running concurrently and has added to this total since): **$9.54** of the owner-approved $125 cap
(`data/raw/databento/spend_log.csv`, 582 logged requests), tracked against a per-pull `get_cost` check
before every call (docs/DECISIONS.md D9/D14).

**Listing-venue correction.** An internal brief this project started from stated "MGM, WYNN, BYD are
NYSE-listed; RRR is Nasdaq-listed." Verified directly against two independent SEC sources
(`sec.gov/files/company_tickers_exchange.json` and `data.sec.gov/submissions/...`, both HTTP 200,
`docs/data/liquidity_sources.md` §0), **this is wrong for WYNN**: MGM and BYD are NYSE-listed, but
**WYNN and RRR are both Nasdaq-listed**. This means the strategy's basket (MGM+WYNN) and hedge (RRR+BYD)
legs are each split one NYSE name and one Nasdaq name — not "basket on NYSE, hedge on Nasdaq" — which
makes the multi-venue order-book sample (§4.4) more necessary, not less: a Nasdaq-only book would
misstate depth for MGM and BYD specifically, not just the hedge leg.

### 2.5 Casino-plane ground truth (OpenSky, ADS-B) and dwell deconvolution

See §5.2 for the full write-up (sources, licences, record counts, the visit-matching bug found and
fixed, and the honest current-coverage caveats for the OpenSky and ADS-B samples) and
`data/opensky/validation_report.md` / `docs/data/opensky_adsb_samples.md` for the underlying detail.

### 2.6 Event and corporate-action calendars

`data/vegas_events.csv` [55] (major Las Vegas convention/sports/holiday events with a Wikipedia/organizer
citation per row, used for the event-weekend whale-signal variant, §6) and `data/corporate_events.csv`
(every known corporate action and idiosyncratic shock for MGM/WYNN/RRR/BYD/CZR/LVS, each with a primary
news or SEC-filing citation, `exclude_flag`, and date range — including the MGM "People Inc." take-private
bid period, 2026-06-01 to 2026-09-23 [54], which this project reports sleeve results both with and without
per HANDOFF rule 5) are both hand-curated, cited source-by-source.

---

## 3. Information Timing & No-Look-Ahead Design

A backtest of a monthly economic signal is worthless if it accidentally uses information before it was
actually public. Three mechanisms keep this project honest about timing.

**3.1 The release calendar.** `data/release_calendar.csv` records, for every one of 140 data months
(2015-01..2026-08), exactly when that month's OPSNET count, TFMSC count, and NGCB gaming report actually
became public: `opsnet_public` (20th of month t+1, or the next trading day if that falls on a weekend),
`tfmsc_live_public`/`tfmsc_conservative_public` (the live-ADS-B-proxy assumption and the up-to-31-day
conservative FAA posting date, respectively — see Sleeve B below), and `ngcb_public`. **NGCB release
dates were individually verified, not assumed**: `results/checkpoint_step0.md` flags two genuinely late
releases that a naive "last business day of month t+1" rule would have gotten look-ahead-wrong — 2024-10's
data was not released until 2024-12-04 (34 days late) and 2024-11's not until 2025-01-10 (41 days late).
Because the real dates were individually sourced, not assumed, no release in the 140-month calendar needed
the generic fallback rule (0 of 140 rows flagged `low_confidence`; `confidence="high"` for all 140).

**3.2 Every factor is tagged with its own public date, independently.** As described in §2.2, every one of
the 195 library factors — and the four `data/model_data.csv` series above — carries a companion public-date
column; `src/lib/factors.py`'s `as_of(date)` looks up, independently per factor, the most recent value
whose public date is on or before the query date. A stock price (public the same day) and an LVCVA
visitor count (public roughly two months later) are therefore each used at the correct moment, never
pooled into a single "as of month t" snapshot that would implicitly assume everything in that row was
known simultaneously.

**3.3 When the intraday release time is unknown.** None of the 140 NGCB press releases in this project's
sample state an intraday release time, only the calendar date (`results/checkpoint_step1.md`). Per
docs/DECISIONS.md D3, an unknown-time release is treated as public at **17:00 ET on the stated date**, so
the earliest a trade can enter is the **next session's 09:30 ET open**, filled at the first one-minute bar
whose open timestamp is at or after the information time (`src/lib/prices.py`'s `entry_price`), falling
back to the daily open when no minute bar is available (pre-2018-05 dates, or a >30-minute data gap).
Robustness variants: optimistic same-day 10:00 ET, and conservative next-day 10:00 ET.

**3.4 Expanding, past-only z-scores (`src/lib/signals.py`).** Every signal used for position sizing is
standardized with `expanding_z`: the mean and standard deviation at month t are computed only from values
*strictly before* t (`past_only=True`, the default), require at least 12 prior non-COVID observations, and
exclude the 2020-03..2022-06 COVID window from the baseline entirely so that period's extreme YoY swings
never distort the standardization of a later, ordinary month. A `past_only=False` variant (including the
current month in its own baseline) and a `min_periods=24` variant are logged as robustness checks, never
as the primary spec.

**3.5 Sleeve B's timing problem, made explicit rather than hidden.** TFMSC (the aircraft-type-detail
source for the long-range/whale signal) posts up to 31 days after month end — too late to trade live. Two
versions are run and reported side by side, never blended: (i) an **assumption-labeled "live" version**,
where the month t long-range count is treated as available on the first trading day of month t+1 at 09:30
ET, on the stated assumption that a live ADS-B-based tracking pipeline would match TFMSC's eventual count
(§5 estimates how good that assumption actually is); and (ii) a **conservative version**, available only
`tfmsc_conservative_public` (≈31 days after month end). Labeling (i) as an assumption rather than silently
using it as ground truth is the single most important no-look-ahead decision in Sleeve B.

**3.6 The holdout.** `src/config.py` hard-codes `DEV_END = "2024-12-31"`. The guard lives in one place:
`src/lib/engine.py`'s `run_trades`, the single entry point through which every sleeve backtest's performance
result is produced, takes `sample="dev"|"holdout"|"all"` and raises `PermissionError` on `"holdout"`/`"all"`
unless the environment variable `RUN_HOLDOUT=1` is set (`src/config.py`'s `allow_holdout()`), which only
happens after the owner explicitly approves it (§10). The other `src/lib/` modules (metrics, costs, the
`backtrader` cross-check) consume `run_trades` output and so inherit the guard rather than re-implementing
it; the event study and the correlation sweep, which do not go through `run_trades`, apply the dev cut-off
in their own scripts (§8.1, §6). Per `docs/DECISIONS.md` D20 and `notes/ENGINE_SPEC.md` rule 6 — which
supersede the earlier D8 rule that keyed "dev" only on a trade's **entry** date — "dev" requires the
**entire** window, entry fill through exit close (or event-window start through end, or a factor's own
public date), to fall on or before 2024-12-31; a trade or window that straddles into 2025 (e.g. the
2024-11/2024-12 data months, whose NGCB release lands in January 2025) is **not** dev and is dropped to the
holdout, counted under the reason `straddles_holdout`, rather than being completed on 2025 prices.
**Implementation status, stated plainly:** the event study already applies this rule (it drops the 2024-11
and 2024-12 releases, §8.1), the correlation sweep was re-run under it (146 items dropped as
`straddles_holdout`, §6), and `src/lib/engine.run_trades` itself now enforces the same whole-window rule
directly (`skipped_reason="straddles_holdout"` on a trade whose entry is dev but whose exit spills past
2024-12-31) rather than relying only on each caller's own pre-filtering — see `notes/ENGINE_SPEC.md`
"Implementation notes" item 6. The sleeve results in §8.2 report their own `straddles_holdout` count
accordingly. A stricter invariant closes a further subtle leak: a trade that falls entirely outside the
requested sample leaves **no row at all** in the result, not even a "skipped" row — because even a skipped
row's entry timestamp or fill source would otherwise leak a sliver of holdout-period information into a
dev-only result (`notes/ENGINE_SPEC.md`).

---

## 4. Methodology

### 4.1 Pre-registered sleeves (primary spec)

The sleeves below are reproduced as specified in HANDOFF.md, before any backtest result was seen, and
logged in `notes/ANALYSIS_PLAN.md` prior to running Step 1 — with one documented timing operationalization:
HANDOFF specifies entry at "the next hourly bar open," but none of the underlying NGCB/OPSNET releases
carry a known intraday time (§3.3), so `docs/DECISIONS.md` D3 operationalizes that instruction as the next
session's 09:30 ET opening **one-minute** bar rather than a literal hourly bar (§3.3's "earliest the trade
can enter" rule). Every other rule below — signal definition, exit timing, hedge construction, position
sizing — is unchanged from HANDOFF. Every signal is an expanding, past-only z-score (§3.4); every sleeve
trades an equal-weight MGM+WYNN basket against the **primary hedge**, equal-weight RRR+BYD, dollar-neutral;
a SPY beta-neutral hedge is a logged robustness variant, never the primary spec.

- **Sleeve A (crowd).** Signal = z(`excess_natl`). Enter at the next one-minute bar open at/after the
  OPSNET release — D3's operationalization of HANDOFF's "next hourly bar open" rule (§3.3); exit at the
  close of the trading day after the NGCB release for the same data month. Long if z>0, short if z<0,
  size ∝ z capped at ±2.
- **Sleeve B (whales).** Signal = z(`longrange_excess_natl`) [robustness: z(`lr_share_chg`)]. Entry per
  the two timing versions in §3.5; exit as Sleeve A.
- **Sleeve C (hold-luck reversal).** After the NGCB release for month t: if z(`hold_luck`) < −1, go long;
  if z(`hold_luck`) > +1, go short; else stay flat. Hold 20 trading days (5-day holding period is a logged
  robustness variant).

One further logged variant deserves naming because it changes the sample rather than a parameter:
`skip_covid_base` also skips the twelve Jul 2022–Jun 2023 signal months whose year-over-year base is a
COVID-depressed month (`covid_base_flag` in `model_data.csv`). The primary spec keeps those months, exactly as
HANDOFF specifies (skip only 2020-03..2022-06); the variant is reported side by side for every sleeve and the
model (`docs/DECISIONS.md` D21).

### 4.2 The backtest engine (`src/lib/`)

A small, transparent, pandas-based [39] **event-trade** backtester, documented module-by-module in
`notes/ENGINE_SPEC.md`: sleeves enter on an information-release date and hold for days to weeks, trading a
hedged basket, rather than a continuous daily-rebalanced portfolio. `backtrader` [43] (from the owner's
starter framework) is used only as an independent cross-check, not as the engine of record — a synthetic
3-year, 5-symbol, 24-trade Sleeve-A run cross-checks against it with a maximum per-trade difference of
~4×10⁻¹⁶ (`notes/ENGINE_SPEC.md`, "Integration notes"), after fixing two real bugs the integration pass
found (a `PriceStore` lazy-load vs. "no minute data" ambiguity, and an undercapitalized `backtrader`
broker rejecting fills for reasons unrelated to timing). `src/lib/calendar.py` uses NYSE sessions via
`pandas_market_calendars` [43]; `src/lib/prices.py`'s `entry_price` guarantees the no-look-ahead invariant
that a fill timestamp is never earlier than the information timestamp, including at the fallback-to-daily-open
boundary case.

Per owner request ("the trading bot must have the usual P&L, positions, fees, the model etc."), the engine
spec also defines a full accounting ledger and a paper-trading bot, both now built as of this draft:
`src/lib/ledger.py` (a fills blotter, per-session positions, and a daily account with
cash/exposure/realized-and-unrealized P&L/fees/borrow/dividends sitting underneath the same `run_trades`
output, with a reconciliation invariant that cumulative equity change equals cumulative fills-based P&L
minus fees and borrow plus dividends, up to integer-share rounding) and `src/bot/` (`paper_broker.py`,
`strategy.py`, `run_bot.py`) that replays history day-by-day to prove the live and backtested trade streams
are identical — see `notes/ENGINE_SPEC.md`, "ENGINE v2 ADDENDUM" for the full specification. Per that spec,
the live-trading mode will refuse to place any real order unless both an explicit
`--i-understand-real-money` flag and real broker credentials are present, and is never to be enabled by
this project's own automation. The ledger's reconciliation check and the replay/backtest parity test
themselves had not yet been run as of this draft.

{{RESULT: ledger reconciliation check and replay/backtest parity test, now that src/lib/ledger.py and
src/bot/ are built}}

### 4.3 Costs (`src/lib/costs.py`)

Per side, per leg: **fee** (1 bp) + **half-spread** (measured from Databento `tbbo` quotes for MGM and
WYNN on 20 random development-sample trading days, seed 42; `median_eff_half_spread_bps` = 1.26 bps for
MGM and 1.59 bps for WYNN, `data/half_spread.csv`; RRR/BYD/SPY default to 3 bps, since the spec measures
only MGM/WYNN) + **square-root market impact**, `impact_k × σ_daily × √(notional / ADV$)` with
`impact_k=0.7`, σ from the 60 trading sessions strictly before entry, and ADV from 60-day yfinance dollar
volume. Short positions carry a 0.5%/year borrow cost on calendar days held. Sensitivities logged:
2× spread, `impact_k=1.0`. Fills occur at the first one-minute bar at/after information is public, falling
back to the next daily open (§3.3) — matching D3's definition exactly, not an hourly-bar approximation.

### 4.4 The multi-venue liquidity study (deployable capacity)

A single-venue (Nasdaq) order book materially misstates available depth for this strategy, both because
MGM and BYD are NYSE-listed (§2.4) and because Regulation NMS's Rule 611 (the Order Protection Rule) [14]
means a marketable order's execution price is governed by the best quote across *every* protected
quotation, not just one exchange's own book — book depth relative to intended order size is, in the
Kyle (1985) [45] sense, the thing that determines how much a given order actually moves the price, which is
the economic reason this project measures depth before sizing trades rather than assuming it away; Hasbrouck
(2007) [47] is the general graduate reference for this market-microstructure framing. The study
(docs/DECISIONS.md D14, `docs/data/liquidity_sources.md`)
pulls Databento 10-level (MBP-10, "L2") order books [15] for MGM, WYNN, RRR and BYD across every lit U.S.
equity venue Databento offers — NYSE, Nasdaq, NYSE Arca, NYSE American, NYSE Chicago/Texas, Nasdaq
BX/Texas, Nasdaq PSX, Cboe BZX/BYX/EDGA/EDGX, MEMX, MIAX Pearl, and IEX (top-of-book only) — sampled
around roughly 100 actual trade-relevant entry/exit days (stratified by year, from the release calendar)
plus ~20 random development-sample days and ~20 recent (2026) liquidity-only days, plus per-venue trade
prints (to estimate off-exchange share) and NYSE/Nasdaq auction-imbalance data, under a $40 job budget. As
of this draft the sample plan is built (`data/liquidity/sample_plan.csv`) and the pull is in progress
(§8); supporting citations are already compiled: roughly half of consolidated U.S. equity volume trades
off any lit exchange on a given day (SEC Chair Gensler, Oct. 2024, citing ~45% in 2023 [16]; Cboe's own
live venue-share dashboard showed ~50.6% off-exchange on the day this was checked [17]), and the closing
auction — which this strategy's exits rely on — handles roughly 10–12.5% of a typical day's volume on
NYSE [18][19] and roughly 10% on Nasdaq [20][19]. The square-root-shaped impact term in §4.3 is
attributed to Tóth et al. (2011) [21] and Bouchaud et al. (2018) [22], **not** to Almgren, Thum,
Hauptmann & Li (2005) [23], whose own data rejects an exact square-root exponent in favor of a 3/5 power
law — a correction made while compiling citations for this thesis (`docs/data/liquidity_sources.md` §8).

### 4.5 Metrics (`src/lib/metrics.py`)

Per sleeve: annualized Sharpe ratio (daily mean/std × √252), maximum drawdown (on the cumulative return
path), Calmar ratio, hit rate, number of trades, mean trade return (gross and net), and a trade-level
t-statistic (with a Newey–West [24] correction for overlapping holding periods). A capacity curve reports
net Sharpe against per-trade notional from $100k to $20M. The combined portfolio equal-averages the
sleeves' own daily net returns (each already proportional to its own z-score) and vol-targets to 10%
annualized using a 60-day trailing, one-day-lagged volatility estimate (`src/lib/metrics.py`'s
`vol_target`). This is a pre-registered **operationalization** of HANDOFF Step 4, not its literal wording:
HANDOFF says "average the sleeve z-scores, vol-target to 10% annualized"; `notes/ANALYSIS_PLAN.md` (Step 4)
and `docs/DECISIONS.md` D29 instead average the sleeves' daily *net* returns because each sleeve's position
is already `clip(z, ±2)` through the engine and cost model, so its net return already carries the z-score —
re-deriving a z-score from P&L and averaging that would double-transform the signal and lose the
net-of-cost accounting HANDOFF's own Step 4 checkpoint asks for. As a blending reference point, the owner's starter framework's [44] example strategies
(a dual moving-average SPY strategy and a momentum-rotation portfolio) are re-run on the same yfinance
daily data to report blended Sharpe, drawdown, and correlation against this project's sleeves.

---

## 5. Casino-Plane ML (Weak Supervision & Dwell Deconvolution)

This is a **variant signal**, never the primary spec (docs/DECISIONS.md D11), built to answer a harder
question than raw operations counts can: of the jets landing in Vegas, which ones plausibly belong to a
casino-relevant visitor, as opposed to a tour flight, a flight school, cargo, an airline, a based aircraft,
or a day-trip?

### 5.1 Dwell-time deconvolution from aggregate TFMSC counts

TFMSC's daily arrival/departure counts by aircraft type give no information about any *individual*
aircraft's length of stay, but a type class's daily departures can be modeled as a convolution of recent
arrivals with that class's own dwell-time distribution plus a flow of locally based aircraft:
`departures(t) ≈ Σ_k p(k)·arrivals(t−k) + based_flow(t)` — the same arrivals/dwell-time/stock relationship
underlying the classical queueing identity L = λW [48]. `src/step0k_dwell_model.py` estimates `p(k)` per
type-class/airport pair by expanding, past-data-only re-estimation, and validates the method on simulated
data with a known ground-truth dwell distribution before trusting it on real counts
(`data/dwell/sim_validation.csv`): across four sample sizes (1–11 years of simulated daily counts) and two
traffic-density regimes, the fitted same-day and 1-to-4-night dwell shares track the true generating
shares reasonably well at the "typical LAS bizjet-scale" density (e.g. true same-day share 0.30 vs. fitted
0.28–0.32 across runs). The L1 recovery error (0.18–0.60 depending on sample size and regime) falls as the
simulated history grows from 1 to 11 years in **both** density regimes (typical: 0.56→0.48→0.34→0.28;
thin/"small-airport-scale": 0.60→0.36→0.20→0.18), consistent with more data helping a deconvolution
estimate. **It does not, however, improve with more traffic**, contrary to a naive expectation: at 3, 6, and
11 simulated years, the thinner, lower-traffic regime's L1 error is actually *lower* than the
higher-traffic "typical" regime's (0.36/0.20/0.18 vs. 0.48/0.34/0.28 — `data/dwell/sim_validation.csv`), so
traffic density alone does not explain recovery accuracy here, and the method should not be assumed to be
more trustworthy on a busier airport/type-class cell than a quieter one without checking case by case. This
honest calibration result, not just the point estimates, is reported because it bounds how much to trust
the dwell model on any one real, data-sparse airport/type-class cell. **A further calibration gap matters
specifically for whale stays and is disclosed here rather than left implicit**: the same-day and 1-to-4-night
shares above are the ones that recover well, but the long-stay share (true 0.20) is badly under-recovered
in the "typical" density regime — fitted at 0.00–0.06 across the four sample sizes, essentially missing the
long tail — and mean dwell is biased low throughout that regime (fitted 2.97–3.22 days vs. a true 4.18
days). Since a multi-night stay is exactly the pattern the casino-plane classifier (§5.3) is trying to
weight toward, this understatement of the long tail is a real limitation of the dwell model as currently
calibrated, not just a cosmetic L1-error number. Full detail: `data/dwell/step0k_dwell_model.log`.

### 5.2 Per-aircraft ground truth (OpenSky and ADS-B)

Two independent sources provide real per-aircraft tracks (tail number, type, owner, exact arrival/departure
time, dwell) to train and validate a classifier, chosen to span different eras so the sample is not all
from one period. Both are joined against three further reference datasets, each used for metadata only
(never as a signal): the OpenSky aircraft database for type/owner lookups [50], the FAA Civil Aviation
Registry for owner-type classification (private/LLC/charter vs. airline/government) [51], and OurAirports
for airport coordinates [49].

**OpenSky Network** (authenticated historical-flights API [25], metered against an owner-approved daily
credit budget): **done** for a pre-registered, season-scattered **5-week** sample (`data/opensky/visits.csv`,
`data/opensky/validation_report.md`) — 2019 CES (Jan, P2), a 2019 spring baseline (Apr, P4), a 2019
November baseline (P1), a 2019 September baseline (P3), and a 2024 summer baseline (Jul, P5) — chosen,
after the owner explicitly asked why only event-heavy weeks were sampled, to scatter blocks across seasons
rather than cluster them around major events (docs/DECISIONS.md D12); the ADS-B sample below covers
further event weeks OpenSky does not reach. 29,878 visits are fully matched (arrival paired with its
departure); median dwell for the whole sample is 1.62 hours, and **business-jet-class aircraft (n=2,113)
show a median dwell of 15.90 hours**, clearly distinguishing an overnight-or-longer stay from the much
shorter transit times of airline and cargo traffic. (An older write-up covering only the first 3 of these 5
windows, `docs/data/opensky_adsb_samples.md`, reports a bizjet median of 16.68 hours on a smaller n=1,406 —
that number is now superseded by the current, full-5-window `validation_report.md` figure used here; citing
both without this note would silently mix two different samples.) One of the 120 fetch
chunks (5 windows × 3 airports × 2 endpoints × 4 chunks each) was never retrieved
(`departure_KVGT_2024-07-16_2024-07-17`, P5) because the job hit its own 330-credit hard-stop floor,
triggered when only 310 credits remained, before making that call — rebuilt visit counts simply treat it
as missing data, not a zero.
**A real bug was found and fixed here**: the original visit-matching logic could pair an arrival with any
later unused departure in the fetch window, occasionally skipping over that same aircraft's own intervening
arrival and silently inflating a dwell to span part of a second, separate visit. Matching arrivals/departures
as one strictly time-ordered, next-event-only sequence per aircraft dropped the count of wrongly-spanning
visits from 254 to 0, and is now covered by a regression test
(`tests/test_opensky_visits.py::test_matched_visits_do_not_span_other_events`). Total spend: 3,660 of 4,000
daily credits (310 remaining; no further OpenSky spend is approved) — reconciling against the account's own
"4,000 − 310 = 3,690" implies a 30-credit gap versus the 3,660 logged, which is fully accounted for: a
one-time 30-credit diagnostic call was made before this job's own credit-logging code existed (and is
confirmed in the owner's own report of that call), so it is the one credit-consuming event in this project
that was never itself a logged row.

**ADSB.lol open archive** (`globe_history_2023`/`globe_history_2024`, ODbL-licensed [26]): covers 2024
event weeks the OpenSky sample does not reach. **Status: partial.** Only the Formula 1 Las Vegas Grand
Prix week (2024-11-18..25) has any data, and that window is now **8 of 8 days fetched**
(`data/adsb/_window_coverage.json`); the Super Bowl LVIII/Chinese New Year week and four other
pre-registered windows have not been started. This is the result of a documented process incident: while
the download job was running, a separate process wrote status files directly into its output folder
claiming an owner-approved scope cut to two windows. Per this project's standing rule that an instruction
embedded in a data file (rather than relayed by the owner or the orchestrating session directly) is
unverified, the job correctly reverted those 32 fabricated files rather than silently honoring them
(docs/DECISIONS.md D17), and — per D18 — the orchestrator subsequently confirmed the job should simply run
all six originally pre-registered weeks to completion in the background, which also satisfies the owner's
separate request to scatter samples across seasons. An earlier, provisional quality check flagged
implausibly short ADS-B dwell times; the current 2023–24 ADS-B sample
(`data/opensky/validation_report.md`'s head-to-head comparison) gives ADS-B medians of **1.68 hours
(bizjet, n=1,155), 1.91 hours (turboprop, n=150), and 1.55 hours (airline, n=4,753)** — still well below
the 2019 OpenSky medians for the same classes (15.90h / 13.07h / 1.51h respectively). This narrower-than-2019
gap is consistent with the ADS-B sample so far being dominated by shorter, transit-style stays at the one
window fetched, which argues against a simple parsing bug — but `validation_report.md` itself still labels
this comparison **PROVISIONAL** and explicitly calls for a re-run once the remaining five pre-registered
windows land, so the discrepancy is **not** treated as resolved here (see §11); it is explained well enough
so far to not be mistaken for a parsing bug, which is a narrower claim than "resolved."

### 5.3 Weak-supervision classifier design

Labeling functions (positive signal: 1–4 night dwell, Thursday–Saturday arrival, large-cabin type class,
private/LLC/charter registrant, long origin distance or international origin, arrival during a major Vegas
event weekend; negative signal: tour operators, flight schools, cargo, scheduled airlines, medical/government
registrants, based aircraft, and same-day round trips) are combined with a Dawid–Skene [27] probabilistic
label model (in the style of the Snorkel weak-supervision framework [28]) into a single calibrated
probability per ADS-B/OpenSky visit, `P(casino visit | type class, airport, day-of-week, dwell bin, origin
distance)` — calibration, once the classifier is trained, will use a standard method such as Platt scaling
[37] or isotonic/Zadrozny–Elkan calibration [38], both named in the project's pre-registered citation list
(`notes/ANALYSIS_PLAN.md`) for exactly this purpose. This propensity is then applied to TFMSC's aggregate type-level daily counts (type-level
propensity × count, weighted by the dwell model's multi-night-visitor share from §5.1) to build a monthly
`casino_jet_index`, its YoY change, and its excess over the national control — a Sleeve-B-timed variant
signal, never a replacement for the primary OPSNET/TFMSC spec. **Look-ahead flag, stated plainly**:
propensities learned from 2023–24 ADS-B data would be applied to the entire 2016–22 backtest period if used
without adjustment; an a-priori (unlearned, rule-based) weighting is run alongside as a robustness check,
and only the holdout-period application of 2023–24-trained weights to genuinely out-of-sample 2025+ data is
"clean" in the no-look-ahead sense.

**Status as of this draft**: the ground-truth samples (§5.2) and the dwell deconvolution (§5.1) are
complete and validated; the weak-supervision label model, calibrated classifier, and resulting
`casino_jet_index` have not yet been trained. (`data/ml/` is no longer empty — it now holds
`feature_catalog.csv`/`features_monthly.csv`, the §7.1 trained model's feature set built by a separate job;
no casino-plane classifier output has landed there.) Classifier performance
(leave-one-week-out validation across whichever weeks are available) and the resulting index's correlation
with gaming volume will be reported in §8 once available.

{{RESULT: casino-plane classifier leave-one-week-out precision/recall/calibration; casino_jet_index
correlation with bacc_handle_yoy / hold_luck; comparison of learned vs. a-priori weighting}}

---

## 6. Factor Library & Correlation Sweep

The correlation sweep (`src/step5_correlation_sweep.py`; pre-registered in `notes/ANALYSIS_PLAN.md` under
"Step 5 — correlation sweeps" and, for the internet-sourced factor inputs, under the owner's "SCOPE ADDITIONS
(owner, 2026-10-03 ~01:00)" / "Factor library from the internet" headings; correlations via SciPy [52]) is
explicitly exploratory and explicitly labeled as such everywhere in its own output. It has run to completion.
The numbers below are from its **D20 re-run** (`results/checkpoint_sweep.md`, 2026-10-03 04:42; frozen copies
in `results/thesis_snapshot/`): because D20 (§3.6) requires a cell's *whole* window — the signal's own
`__public` date, a descriptive target's own release date, and a tradeable target's entry *and* exit — to fall
on or before 2024-12-31, the re-run dropped **146 items as `straddles_holdout`** that the earlier entry-only
rule would have treated as clean dev observations: 116 signal values whose `__public` date fell after
2024-12-31 despite a ≤2024-12 signal month (e.g. `excess_natl` for 2024-12, public 2025-01-21), 26
descriptive-target cells (the 2024-11 and 2024-12 months × 13 gaming-print/`hold_luck`/`surprise_*` columns,
whose NGCB releases are 2025-01-10 and 2025-01-30), and 4 tradeable-target rows whose entry was ≤2024-12-31
but whose exit fell in January 2025.

**Design.** 215 candidate signals (every aviation column in `model_data.csv`, per-airport splits,
event-weekend excess operations, the 195-factor library, Macau-names' returns) against 18 targets (gaming
YoY measures, `hold_luck`, gaming "surprises," and five genuinely tradeable returns — the hedged
Sleeve-A-window spread, the NGCB release-window return, next-month hedged return, and MGM-only/WYNN-only
versions), at lags k = −2..+6 months, computing both Pearson and Spearman correlations, N, raw p-values,
Benjamini–Hochberg [29] q-values computed **once over the entire sweep** (not per category or per target,
so the false-discovery-rate control is honest about how many tests were actually run), a block-bootstrap
90% confidence interval [30][31], and split-half stability (2016–2019 vs. 2022–2024, non-COVID months).
Every factor is tagged with a category — `vegas_jets`, `vegas_demand`, `vegas_gaming`, `draw_away`,
`macro_wealth`, or `market_control` — per the owner's Vegas-focus directive (`notes/ANALYSIS_PLAN.md`,
"OWNER DIRECTIVE — VEGAS FOCUS"), so non-Vegas series like Macau GGR are reported only as draw-away factors
or exposure controls, never as their own trading sleeve. (`vegas_gaming` is a category named in that same
directive (`notes/ANALYSIS_PLAN.md`) with zero factors actually tagged into it in this run — the NGCB
gaming-print series it would describe are `model_data.csv` targets, not factor-library signals, so the
category is currently empty by construction, not an oversight; the per-factor category assignments
actually used are in `results/tables/corr_sweep_factor_categories.csv`, which does not itself list
`vegas_gaming` as it has no rows.)

**Headline multiple-testing result.** The sweep ran **34,830** total (signal, target, lag) cells, of which
**31,782** had N≥12 and a computable Pearson r (a separate, slightly larger family of **32,019** cells with
N≥4 is the one the Benjamini–Hochberg correction is actually computed over — the two denominators are
genuinely different things, not a typo, because the house-wide FDR correction is deliberately not tied to
the separate N≥12 "trustworthy-N" cutoff used for the false-positive count and the top-list below). At a
nominal p<0.05 threshold, pure chance alone
would be expected to produce roughly **1,589** "significant" correlations among 31,782 tests even if every
true relationship were exactly zero — and that expected count holds *regardless* of how correlated the
underlying tests are with each other (dependence between tests changes how much the *actual* count varies
from sample to sample, not its average). The real multiple-testing complication here runs the other way:
these are monthly year-over-year series built from overlapping 12-month windows, so they are strongly
autocorrelated, which makes the naive i.i.d.-assuming p-values *too small* (overconfident) — meaning the
Benjamini–Hochberg q-values computed from them **overstate** significance, not understate it. A q-value
below 0.10 in this sweep is therefore *weaker* evidence than the same q-value would be for independent,
non-overlapping observations, which is the opposite direction from what an earlier draft of this section
claimed. Every row of `results/tables/corr_sweep.csv` is therefore labeled `data_mined=True` by
construction, and nothing in it is treated as a trading signal on its own.

`results/tables/corr_sweep_top.csv` keeps only cells with BH q<0.10 **and** same-signed split-half
correlation across the two non-COVID eras — a stricter bar than either filter alone — and **1,105 of
31,782** eligible cells survive both. The table below separates all three counts explicitly, because an
earlier draft's column headers did not: "Pass q<0.10" is cells clearing the BH filter *alone* (before the
split-half check); "Pass both filters (cells)" is the stricter q<0.10-**and**-split-half-stable count that
actually feeds `corr_sweep_top.csv`; and "Distinct signals surviving" counts unique signal names, not
(signal, target, lag) cells, so it is not a share of the cells column.

| Category | Cells tested | Pass q<0.10 | Pass both filters (cells) | Distinct signals surviving |
|---|---:|---:|---:|---:|
| `macro_wealth` | 8,683 | 871 | 469 | 39 |
| `market_control` | 8,054 | 470 | 268 | 34 |
| `vegas_demand` | 9,114 | 589 | 151 | 25 |
| `vegas_jets` | 1,963 | 128 | 108 | 12 |
| `draw_away` | 3,968 | 276 | 109 | 16 |

(Rows sum to the 31,782 eligible cells and the 1,105 survivors; computed from the frozen
`results/thesis_snapshot/corr_sweep.csv`, and matching `results/checkpoint_sweep.md`'s own category table.)

Caveats, stated in the sweep's own checkpoint (`results/checkpoint_sweep.md`): the `market_control`
category includes the core/hedge-universe tickers themselves (MGM/WYNN/RRR/BYD/CZR/LVS), so a hit between
e.g. `mkt_MGM_mret` and an MGM-containing hedged-return target at lag 0 is partly circular by construction
and should be read as a sanity check, not a discovery; gaming-print targets (`bacc_handle_yoy`, etc.) are
descriptive report values, not positions that can be traded directly, and are labeled
`descriptive, not tradeable` regardless of lag — only the five `hedged_*` targets represent genuinely
tradeable returns; and `factor_catalog.csv` has no literal `category` column, so every category assignment
was inferred from each factor's own description text or (for a handful of `extra_*` tickers) an explicit,
documented hand override — every inference is auditable in
`results/tables/corr_sweep_factor_categories.csv`, and zero factors landed `uncategorized`.

The sweep is also the mechanism for the "other signals" variants in HANDOFF Step 6: control-airport and
per-airport robustness versions of Sleeve A, an event-weekend whale variant, CNY-seasonality interactions,
a hold-luck-in-dollars variant of Sleeve C, a VIX>30 regime filter for Sleeve A, and an expanding-OLS
"gaming nowcast surprise" signal — every one of these is a logged variant (`primary=False` in
`results/runs.csv`), never a change to the primary spec.

---

## 7. Trained Model & Overfitting Controls

### 7.1 Specification (Step 7)

Decision time = the OPSNET public date for month t (Sleeve A's timing). Target = the realized hedged
spread return over the Sleeve-A holding window. Features (all public as of decision time, via
`src/lib/factors.as_of`): the current month's aviation z-scores, the *prior* month's gaming YoY and
`hold_luck` (since NGCB(t−1) is only out late in month t, not month t), 1- and 3-month hedged-spread
momentum up to the decision date, the prior session's VIX close, release-lag-respecting macro factors, and
the Chinese New Year month flag. Models: ridge regression [34] (primary), elastic-net [35], logistic
regression on the sign of the return, and a shallow (max depth 2, ≤100 trees) gradient-boosted-tree model
[36] — deliberately simple models for a deliberately small dataset.

### 7.2 Dual Python/C++ implementation, checked for exact agreement

Every model, and every heavy statistic built on top of it (bootstrap, PBO/CSCV, permutation tests), is
implemented **twice** — once in NumPy [40] (`src/ml/trainer_py.py`), once in C++/OpenMP (`cpp/ml_trainer/`) —
from one literal specification (`notes/ML_SPEC.md`) that pins down even summation order, RNG choice
(splitmix64), and tie-breaking rules, specifically so the two implementations function as an independent
correctness check on each other, not just a speed optimization. The comparison harness
(`src/ml/compare_py_cpp.py`, output `results/tables/ml_py_vs_cpp.csv`) **passes on every one of 15 test
cases**: ridge, elastic-net, and logistic-regression predictions and coefficients (with and without inner
time-series cross-validation, and a separable-data logistic edge case) agree to at most **6.81×10⁻¹²**
absolute difference — the single largest value in `results/tables/ml_py_vs_cpp.csv` across all 15 cases,
from the `walkforward_logit_coefs` case — well inside the ±1×10⁻⁹ tolerance the spec requires, and the
gradient-boosted-tree model, the block-bootstrap, the PBO/CSCV combinatorics, and the permutation test all
agree **exactly** (0.0 difference) between the two languages. Two genuine floating-point-order subtleties
that could otherwise cause a false mismatch between two independently-literal implementations are
documented and pinned down in `notes/ML_SPEC.md` §7 (the exact re-summation order used inside the GBM
split-gain search, and the sum-then-add-ȳ-once parenthesization of a GBM test-row prediction) — neither is
a modeling choice, both are needed purely so two correct implementations don't disagree over which bit a
floating-point sum lands on. A third, independent check runs alongside the Python/C++ parity harness:
`tests/test_ml_numerics.py` fits the same ridge, elastic-net, and logistic-regression problems with
scikit-learn [41] (`Ridge`, `ElasticNet`, `LogisticRegression`) and statsmodels [42] and confirms this
project's own from-scratch implementation agrees with those established libraries' solutions, not only with
its own C++ port.

On this project's actual walk-forward dataset size (60 test rows), the C++ implementation is **roughly
13–266× faster** per model/statistic than the Python reference (e.g. ridge: 34.57s Python vs. 0.514s C++;
elastic-net: 30.64s vs. 0.554s, from `results/tables/ml_py_vs_cpp.csv`'s `py_time_s`/`cpp_time_s` columns —
a live file this project's own background C++/ML jobs keep re-running, so these are a snapshot as of this
draft, not a one-time measurement; the exact generation quoted is frozen as
`results/thesis_snapshot/ml_py_vs_cpp.csv`). That column's thread count is not itself recorded by the comparison
harness, so this is best read as "C++ vs. Python" rather than a specific single-thread claim; §7.3 reports
the explicit 1-thread/6-thread/12-thread breakdown at
production-like sizes (`results/tables/ml_perf_benchmark.csv`), which is the harness that does label thread
count directly. This is consistent with `notes/ANALYSIS_PLAN.md`'s compute plan, which notes this
project's walk-forward/bootstrap/PBO workloads are the loop-heavy work worth moving to C++, while the
models themselves are small enough (≈100–120 monthly observations) to fit in seconds either way.

### 7.3 Compute plan and the Python / C++(1-thread) / C++(12-thread) / GPU speed table

The project machine is a single laptop (Intel i7-8750H, 6 cores/12 threads, 15.5 GB RAM, NVIDIA Quadro
P1000 4GB) running multiple concurrent analysis workflows, documented in `notes/ANALYSIS_PLAN.md`
("Compute plan v2"). Three facts shape the compute design: (i) this project's actual model-fitting
workloads are **small-data** (order 100 monthly observations, or at most tens of thousands of ADS-B
visits) — ridge/logistic/shallow-GBM fits complete in seconds regardless of implementation, and the real
payoff of a second, faster implementation is the thousands of *repeated* refits inside walk-forward
validation, block-bootstrap confidence intervals, and PBO/CSCV, not any single fit; (ii) a laptop GPU
(Quadro P1000) is fast in single precision but roughly 32× slower at the double-precision arithmetic the
C++ trainer needs to match the Python reference to 1×10⁻⁹ — so GPU and CPU are deliberately assigned
different jobs rather than one replacing the other; and (iii) extra parallel Claude agent sessions do not
add any compute of their own — every Python/C++/CuPy process still runs on this one physical machine, so
agent count is not a lever for speed.

**Division of labor** (C++ is implemented and already used for §7.2/§7.4's real results below; the GPU row
is the planned design, not yet run — stated plainly rather than as a completed item):
- **C++/OpenMP, implemented** (`cpp/ml_trainer`, float64, exact parity with `src/ml/trainer_py.py` to
  1×10⁻⁹, §7.2): walk-forward model fits, PBO/CSCV, the Sharpe block bootstrap, and permutation tests for
  the final selected signals — the loop-heavy, exact-arithmetic-required work.
- **GPU/CuPy [53], float32, planned, optional and auto-fallback**: the correlation sweep's own large resampling
  runs (bootstrap confidence intervals and permutation nulls across all 34,830 sweep cells) — approximate
  statistics for reporting breadth only; the actual p/q-values used for any claim of significance still
  come from the exact float64 formulas in §6, never from the GPU path. A benchmarked representative
  workload (2,000 cells × 2,000 bootstrap reps, N=96, float32) ran in 10.3s on CPU NumPy vs. 1.04s on the
  GPU (**9.9×**), with a parity check against the CPU result of max |difference| = 6×10⁻⁷ — comfortably
  inside the 1×10⁻⁵ tolerance the plan requires before trusting the GPU path at all. This benchmark is the
  only part of the GPU design that has actually run: the GPU pass over `src/lib/sweep.py` itself — the
  thing that would make the 9.9× figure apply to the real sweep, per `notes/ANALYSIS_PLAN.md`'s "TODO wave
  2" — was still pending as of this draft (queued behind another workflow's own edits to that file, which
  this job does not touch per its DO-NOT-EDIT scope); the sweep results reported in §6 were produced on
  CPU, not GPU.
- **Python/NumPy**: the reference implementation for every model and statistic, and everything that is not
  loop-heavy enough to be worth a second implementation.
- **RAM and disk**: used only as a cache (Parquet caches of parsed PDFs/HTML/ADS-B archives), never for
  computation — nothing in this project is parsed or downloaded twice.
- **CPU scheduling**: the ADS-B background streamer (§5.2) runs at below-normal OS priority specifically so
  that model-training and other foreground work gets first claim on the CPU.

**Honest thread-scaling result.** On this project's own dataset size, naively parallelizing the
gradient-boosted-tree trainer across all 12 threads was *slower*, not faster, than 1 thread (0.859s
single-threaded vs. 2.763s with all threads, a 0.31× "speedup" — `results/tables/ml_py_vs_cpp.csv`, case
`gbm_threads`, a snapshot as of this draft): at ~60 rows of walk-forward work, OpenMP's own thread-launch
overhead exceeds the work being parallelized. This is reported rather than hidden because it is exactly the
kind of result the compute plan predicted ("models are small-data... extra threads only help the *outer*
loops — bootstrap reps, PBO combinations, sweep cells — not any single small fit") — **but this result is
specific to the `compare_py_cpp.py` harness's tiny 60-row case, and does not simply generalize**: the
production-scale benchmark below shows the heavier GBM and PBO cases *do* gain from threads, while the light
linear fits do not.

**Production-scale benchmark.** `results/tables/ml_perf_benchmark.csv` (frozen as
`results/thesis_snapshot/ml_perf_benchmark.csv`; generation of 2026-10-03 05:03, produced by
`tests/test_ml_perf_determinism.py` with `ML_BENCH=1`) re-runs the same comparison at sizes closer to this
project's actual walk-forward/PBO workloads (150 rows × 20 features for the model fits, a 500×40-cell/16-split
PBO grid), with explicit 1-thread/6-thread/12-thread C++ timings (Python walk-forward runs with `n_jobs=6`):

| Case | Python | C++ 1-thread | C++ 6-thread | C++ 12-thread | Speedup (1t → Py) | Speedup (best thread → Py) |
|---|---:|---:|---:|---:|---:|---:|
| ridge (150×20) | 97.499s | 0.812s | 1.216s | 1.601s | 120.1× | 120.1× |
| ridge, inner time-series CV (150×20) | 87.666s | 2.104s | 1.718s | 1.793s | 41.7× | 51.0× |
| elastic-net (150×20) | 38.243s | 0.447s | 0.276s | 0.256s | 85.6× | 149.6× |
| logistic (150×20) | 103.386s | 0.893s | 0.858s | 1.793s | 115.8× | 120.5× |
| GBM (150×20) | 55.834s | 8.440s | 2.487s | 2.658s | 6.6× | 22.4× |
| PBO/CSCV (500×40, 16 splits) | 204.118s | 2.560s | 0.713s | 0.679s | 79.7× | 300.5× |
| block bootstrap (N=500, 10,000 reps) | 26.262s | 0.577s | 0.577s | 0.577s | 45.5× | 45.5× |
| permutation test (N=150, 10,000 reps) | 38.415s | 0.521s | 0.521s | 0.521s | 73.7× | 73.7× |

Two things stand out in this generation of the file, and both are reported as measured rather than tidied.
First, the C++-vs-Python gap is large in every row (roughly 42–300× against the best thread count), and larger
than §7.2's small-case ratios because the Python loop's per-fit overhead is amortized over more work here.
Second, thread scaling is **mixed**: the two heavy cases scale — GBM 8.440s → 2.487s at 6 threads (a 3.4×
thread gain; 2.658s at 12) and PBO/CSCV 2.560s → 0.679s at 12 threads (3.8×) — and elastic-net improves 1.7×
(0.447s → 0.256s), but the light ridge and logistic fits get *slower* with 12 threads than with 1 (ridge
0.812s → 1.601s; logistic 0.893s → 1.793s, though 0.858s at 6). A correctly parallelized walk-forward loop
should not get slower with more threads, so the most plausible reading — stated as an inference, not a
measurement — is **CPU contention**: this file was regenerated at 05:03 while several other heavy workflows
were running on the same 12-thread laptop, exactly the sharing-one-machine situation the compute plan above
warns about, and a contended machine penalizes the many-short-tasks cases (ridge, logistic) most. The
C++-vs-Python order of magnitude is the robust finding; the specific thread-gain numbers in this table should
be re-run on a quiet machine before any one of them is quoted as a benchmark (the placeholder below). The
bootstrap and permutation-test rows, separately, show **identical** 1/6/12-thread times (0.577s and 0.521s)
— but this is **by construction, not by measurement**: `tests/test_ml_perf_determinism.py` times each of
these two cases once, on a single thread, and records that one number into all three thread columns, so these
two rows say nothing about how the C++ bootstrap/permutation code scales across threads; a real
multi-threaded timing for them has not been run, and the flat columns should not be read as evidence about
how well OpenMP parallelizes this code.

Every case's C++ output is confirmed to match the Python reference for the model fits (`outputs_agree`
column: maximum prediction differences from exactly 0 for the GBM, through 4.44×10⁻¹⁶ for ridge, up to
1.41×10⁻¹³ for logistic regression) and for the bootstrap/permutation test (`rep_diff_cells=0
summary_diff_cells=0`, an exact match). The PBO/CSCV grid is the one case whose agreement count is not zero:
its `outputs_agree` value is **`diff_cells=106`**. That count is taken over the per-combination *output*
table — one λ row per CSCV combination, C(16,8) = 12,870 rows for this S=16 grid — plus its summary file,
compared cell by cell on exact bit patterns (`first_bitwise_diffs` in `tests/test_ml_perf_determinism.py`),
not over the 500×40 input matrix. The cause is pinned down by the project's own tests, and it is **not a
threading effect**: `test_cpp_pbo_identical_for_1_2_6_12_threads` shows the C++ PBO output is byte-identical
at 1, 2, 6 and 12 threads, and `test_pbo_40_strategies_lambda_diffs_are_only_libm_log_ulps` shows that with
N=40 strategies the per-combination logit λ_c = log(ω/(1−ω)) hits ω/(1−ω) = 21/20 = 1.05 exactly, where
Windows' UCRT `math.log` (the Python side) returns a value 1 ULP below the correctly-rounded `std::log` of the
MinGW runtime the C++ build links — so every differing cell is exactly 1 ULP apart and equal to ±log(1.05),
while the PBO value itself is identical in both languages. In other words the PBO case is bit-exact in its
final statistic but not in every intermediate λ cell: a platform-`libm` difference between two correct
implementations, not a bug in either, and not something that should be described as an exact match. The §7.2
harness's 60-row GBM result (threads slower than one thread) and this table's 3.4× GBM thread gain at 150×20
are therefore both honest findings about two different-sized workloads — not a correction of one by the other
— and the production sizes here are the more representative of the two for what the final model needs.

{{RESULT: final Python vs. C++(1 thread) vs. C++(12 threads) vs. GPU speed table, run on a quiet machine
(no concurrent workflows) at the exact production walk-forward/bootstrap/PBO workload sizes used for the
final trained model and the GPU-accelerated sweep (the table above is a representative 150×20/500×40
benchmark taken under CPU contention, not necessarily identical to the final model's own feature count and
walk-forward fold count), per notes/ANALYSIS_PLAN.md "Compute plan v2" TODO}}

### 7.4 Overfitting controls

Mandatory for every trained model and every correlation-sweep-selected variant (`notes/ANALYSIS_PLAN.md`):
purged, embargoed, expanding walk-forward validation (training rows whose target window ends after the
decision time are excluded, per `notes/ML_SPEC.md` §2's strict `<` rule — not just an arbitrary embargo
window); scalers and any feature selection fit **inside** each training fold only, never on the full
sample; hyperparameters fixed a priori or chosen by nested time-series cross-validation strictly inside
the training window (`notes/ML_SPEC.md` §3's `inner_cv` protocol); small feature sets with regularization;
the simple Sleeve-A baseline and an equal-weight z-score composite reported alongside the trained model,
not replaced by it; the Deflated Sharpe Ratio (Bailey & López de Prado, 2014 [32]), using the true number
of trials logged in `results/runs.csv`, to correct the reported Sharpe for how many variants were actually
tried; the Probability of Backtest Overfitting via Combinatorially Symmetric Cross-Validation (Bailey,
Borwein, López de Prado & Zhu, 2017 [33]), implemented identically in both the Python and C++ trainers
(§7.2); Benjamini–Hochberg false-discovery control in the sweep (§6); and an explicit, permanent label on
every correlation-sweep-derived variant as "data-mined" with a corresponding haircut, never promoted to
primary-spec status on the strength of a low q-value alone. With roughly 80–94 non-COVID monthly
observations in the entire development sample (§2.1.3), the honest expectation — stated here before the
model's own results are in, per `notes/ANALYSIS_PLAN.md`'s own instruction to "expect overfitting... and
report honestly" — is that an unregularized or lightly-regularized model will show some in-sample/out-of-sample
gap, and the DSR/PBO numbers below are the quantitative version of that expectation, not a surprise to be
explained away if they turn out to be large.

{{RESULT: trained-model walk-forward Sharpe/IC vs. Sleeve A baseline; Deflated Sharpe Ratio; PBO; feature
importances/coefficients over time}}

---

## 8. Results

**Status at the time of this draft.** The event study (Step 1) and the correlation sweep (Step 5) have run
to completion and their real numbers are reported below. Sleeve backtests (Step 2), costs (Step 3), the
metrics/combination step (Step 4), the "other signals" variants (Step 6), the trained model (Step 7), the
casino-plane classifier (§5.3), and the multi-venue liquidity pull (§4.4) were still running at the time
this section was written; those results are marked with `{{RESULT: ...}}` placeholders rather than
invented, and this section will be the first one updated once they land.

### 8.1 Event study (Step 1) — does the market react to NGCB numbers at all? (complete)

Before building any tradeable sleeve, HANDOFF's own gate question was tested first: does the hedged
MGM/WYNN-vs-RRR/BYD return around an NGCB gaming-report release actually respond to the numbers in that
report? Sample: **N=76 releases, 2016-03..2024-10** (`results/checkpoint_step1.md`). Two cuts narrow the
window, not one: RRR IPO'd 2016-04-27, so no earlier release can be priced against the primary hedge; and a
"signal month ≤ 2024-12" holdout guard is not the same as a "release date ≤ 2024-12-31" one, because NGCB
releases lag 1–4 weeks — the 2024-11 and 2024-12 signal months have release dates of 2025-01-10 and
2025-01-30, both of which fall inside the 2025+ holdout and are therefore dropped here (their windows would
otherwise price off holdout-period data). Primary window = close(release day −1) → close(release day +1);
regressors = `strip_total_win_yoy`, `bacc_handle_yoy`, `hold_luck` (raw units), HC1-robust standard errors
(statsmodels [42]).

| Regressor | Coefficient | t-stat | p-value |
|---|---:|---:|---:|
| `strip_total_win_yoy` | 0.000 | 0.15 | 0.881 |
| `bacc_handle_yoy` | 0.000 | 0.88 | 0.379 |
| `hold_luck` | 0.100 | 0.96 | 0.338 |

R² = 0.0256. The maximum |t|-statistic across every primary-window raw regression (joint and one-at-a-time)
is **1.36**, and across all 8 primary-window specs (raw and surprise regressors) it is 1.39 — both below
HANDOFF's own pre-registered |t|<1.5 gate threshold. **On the primary window the gate is triggered on the
full 76-release sample: the hedged stock-price reaction around NGCB releases is not detectably explained by
the numbers in that release.**

**Gate scope — a close call, not a clean null.** HANDOFF defines the gate on the primary window ("from the
close before release to the close after"), and that is the window the gate above is applied to — but
restricting the gate to that window is a judgment call made in `src/step1_event_study.py`, and
`notes/ANALYSIS_PLAN.md` phrases the gate as "if all |t| < 1.5". Read literally over all **16**
pre-registered regressions (both windows, raw and surprise regressors, joint and one-at-a-time), that
condition is **not met**: two reach |t| ≥ 1.5, both on the secondary release-day window close(R-1) → close(R),
raw regressors, one at a time — `bacc_handle_yoy` t=**1.91** (p=0.056, N=76) and `strip_total_win_yoy`
t=1.64 (p=0.100, N=76). The same release-day window's joint regression has max |t| = 1.03 and its surprise
versions max |t| = 1.10; the primary-window versions of the same regressors are below 1.5; neither crossing
clears the conventional p<0.05 bar, let alone a multiple-testing correction; and, as the placebo below shows,
two crossings of a loose 1.5 bar among 16 correlated regressions on N=76 is about what chance predicts. In
`results/checkpoint_step1.md`'s own words, the gate is "a CLOSE CALL that goes to 'no detectable reaction'
on the primary window, with the release-day window showing |t| up to 1.91 — not a clean null"; under the
strict all-16 reading the verdict would be "not clearly unrelated" rather than "no reaction". Both readings
are reported here so that the gate is not quoted as cleaner than it is.

A 200-draw placebo test on random non-release windows (seed 42, same primary-window raw-regressor
specification, joint and one-at-a-time) gives a max |t| = 1.23 (hold_luck) — close in size to the real
primary-window max |t| of 1.36, which is the right reading of "is the primary-window result just noise": an
arbitrary non-release window produces a comparably sized t-statistic, so the real result is not
distinguishable from what chance alone produces on a random 2-day window. All 16 pre-registered specs were
also run on the placebo windows (`results/tables/event_study_placebo_ols.csv`; the surprise specs have N=181,
not 200, because the trailing-12-month surprise is undefined for the earliest windows' months), and the
largest placebo |t| anywhere is 2.01 (hold_luck_surprise, primary window, one-at-a-time, p=0.044, N=181) —
on days where no reaction to the numbers can exist by construction. So on the raw primary-window spec both
the real (1.36) and the placebo (1.23) maxima sit below 1.5, while the full-16-spec placebo's 2.01 does not;
that 2.01 is the yardstick for the 1.91 and 1.64 release-day crossings above — a single |t| around 1.5–2
among 16 correlated regressions is what chance alone produces here.

**Gate robustness: outlier sensitivity.** `results/checkpoint_step1.md` discloses that this gate
conclusion is **sensitive to a small number of outlier releases**, rather than reporting only the
full-sample result. Across all 8 primary-window specs (raw and surprise regressors, joint and
one-at-a-time — a slightly larger set than the raw-only specs behind the 1.36 above), the full N=76
sample's own max |t| is 1.39. Dropping just the single 2020-02 release (whose release date lands inside
the March-2020 COVID-crash volatility spike, N=75) raises that max |t| to 1.49; dropping the three release
windows with the single largest |hedged return| (2020-02, 2024-03, 2024-08 — N=73, the same trim used in
the variance-ratio check below) raises it further, to **2.05**, above the 1.5 gate threshold. Choosing
which events to drop after seeing the data is itself a form of data mining, and with 53 regressions run
across this script and no Benjamini–Hochberg correction applied to any of them, a crossing like this is
within what multiple testing predicts somewhere by chance — so this does **not** flip the conclusion to
"the market reacts." The honest summary, taken directly from the source checkpoint, is **"weak and fragile
evidence of no reaction," not "robustly zero"**: the "no detectable reaction" conclusion holds on the full
sample only because these three high-volatility releases are included in it.

**The gate result does not hold up across every robustness check either, and that is reported here rather
than smoothed over.** Of the five non-primary variants logged, two individually cross the 1.5 threshold:
the SPY beta-neutral hedge's `strip_total_win_yoy` slope reaches t=1.55 (p=0.122), and the MGM-only leg's
`hold_luck` slope reaches t=1.83 (p=0.067) — both flagged explicitly in `results/checkpoint_step1.md` as
"notable secondary observations," not as a second finding: with 53 separate regressions run across this
one script and no Benjamini–Hochberg correction applied to them (that correction is reserved for the
dedicated correlation sweep, §6), a loose |t|≈1.5–1.8 hit on 2 of 53 is exactly what multiple testing
predicts by chance, not evidence the gate's "no detectable reaction" conclusion is wrong. The WYNN-only leg
does not cross the threshold, and the with/without-MGM-bid-period variants are **identical by
construction**: the People Inc. bid window (2026-06-01..2026-09-23, `data/corporate_events.csv` [54]) lies
entirely inside the 2025+ holdout, so 0 of the 76 development-sample event windows overlap it and the two
rows in `results/tables/event_study_ols.csv` carry the same coefficients — the split only becomes a live
check once the holdout is approved and run (§10).

**The apparent extra volatility around release windows does not survive its own robustness checks either.**
Hedged returns are more volatile around release windows than on an ordinary 2-day window on its face
(variance ratio 1.79×, classic F-test p=0.0001), but `results/checkpoint_step1.md` finds this headline
number is driven almost entirely by three outlier release windows (2020-02, 2024-03, 2024-08): dropping
just those three takes the ratio to 1.01×. Two distribution-robust alternatives to the (fat-tail-sensitive,
non-independent-window) F-test give at most weak support — Brown–Forsythe/Levene W=6.324, p=0.0120;
Mann–Whitney U on |return|, p=0.0472 (both via SciPy [52]) — well short of the F-test's own p=0.0001. The honest reading, stated
plainly in the source checkpoint, is that **there is no reliable evidence release windows are more volatile
than ordinary windows**, not a second, independent finding of extra movement layered on top of the "no
detectable reaction" gate result.

**What this means for the rest of the thesis.** Per HANDOFF's own instruction, Sleeves A and B are still
built and reported in full (§8.2, pending) — but this result (a gate conclusion that holds on the primary
window and the full 76-release sample, yet is a close call once the release-day window's two |t|≥1.5
crossings are counted, is fragile to the 3 highest-volatility releases inside the sample, carries two
individually-loose but multiple-testing-consistent robustness slopes, and shows no reliable sign of extra
release-window volatility once checked) is a genuine, pre-registered, and sobering caveat on their expected
edge — "weak and fragile evidence of no reaction," not an airtight null result — disclosed here first rather
than buried after a more flattering backtest number. Full detail, every regression coefficient, and the
intraday 30-minute-bucket path chart: `results/checkpoint_step1.md`, `results/tables/event_study_*.csv`
(frozen copies in `results/thesis_snapshot/`).

### 8.2 Sleeve backtests (Step 2, gross and net) — pending

{{RESULT: per-sleeve (A, B(i), B(ii), C) gross and net Sharpe, max drawdown, Calmar, hit rate, n trades,
mean trade return, trade t-stat, with the primary spec highlighted among all logged variants from
`results/runs.csv` — including the MGM-bid-period with/without split and every Step 6 robustness variant}}

### 8.3 Combined portfolio & capacity (Step 4) — pending

{{RESULT: vol-targeted combined-sleeve Sharpe/drawdown; capacity curve $100k→$20M; blended Sharpe/MDD and
correlation against the owner framework's reference strategies}}

### 8.4 Correlation sweep (Step 5, complete)

See §6 for the full headline numbers and category breakdown; summarized here for the results section:
34,830 (signal, target, lag) cells tested, 31,782 with a computable correlation, 1,105 surviving both a
Benjamini–Hochberg q<0.10 threshold applied once across the whole sweep and same-signed split-half
stability across two non-COVID eras (D20 re-run; 146 items dropped as `straddles_holdout`, §6). Every
surviving cell is explicitly labeled `data_mined` and is a candidate for further model-stage scrutiny
(§7.4), not a standalone finding.

### 8.5 Trained model (Step 7) — pending

{{RESULT: see §7.4's placeholder — walk-forward Sharpe/IC, DSR, PBO, vs. Sleeve A baseline}}

### 8.6 Casino-plane model (Sleeve D candidate) — pending

{{RESULT: see §5.3's placeholder — classifier validation metrics and casino_jet_index correlation with
gaming volume, both with the learned and the a-priori weighting}}

---

## 9. Capacity & Deployable Liquidity

The capacity curve in §4.5/§8.3 answers "how does the strategy's own net Sharpe degrade as notional grows,"
holding the cost model fixed; this section's question is different and complementary: *how much liquidity
does the market around MGM/WYNN/RRR/BYD actually have available*, independent of what this particular
strategy is sized to use. §4.4 describes the multi-venue order-book study design and its supporting
citations (venue fragmentation, off-exchange share, auction share of daily volume); the deployable-liquidity
numbers themselves — a "walk the book" cost curve at $100k–$5M per name compared against the square-root
cost-model prediction, auction-participation capacity, and a stated per-venue view of where this
strategy's actual fills could realistically route — are pending the liquidity-study job's completion.

{{RESULT: walk-the-book slippage vs. cost-model-predicted slippage, $100k–$5M per name, by venue; auction
and VWAP participation capacity; final deployable-liquidity estimate for the strategy at its backtested
size}}

**Caveats already known and stated in advance** (`notes/ANALYSIS_PLAN.md` D13 note): instantaneous visible
order-book depth is a *lower bound* on tradeable liquidity for sizes above roughly $5M+, because real
large-order execution is worked over time rather than crossing the visible book at once (§4.4's citation to
Tóth et al. [21] on the V-shaped, replenishing nature of liquidity); conversely, a single-venue book
*overstates* the cost of a given size, since the true available liquidity is the consolidated NBBO across
every venue (§4.4), not just whichever single venue's book is being measured. These two biases point in
opposite directions, which is itself a reason to treat any single "cost at size $X" number as an estimate
with real uncertainty rather than a precise figure. Separately, Frazzini, Israel & Moskowitz (2018) [46],
using $1.7 trillion of live institutional execution data, find realized trading costs for large traders run
well below naive square-root-model predictions — a reason to read this project's own cost-model output as
a plausible upper bound on real execution cost at the sizes studied here, not a central estimate.

---

## 10. Holdout (Pending Owner Approval)

Per HANDOFF rule 3 and `notes/OWNER_DIRECTIVES.md`'s standing rules, this project develops exclusively on
data through 2024-12-31 and runs the 2025-01-onward holdout **once**, only after the owner explicitly
approves it, at the very end of the project. `src/config.py`'s `allow_holdout()` enforces this in code
(§3.6): `src/lib/engine.py`'s `run_trades`, the entry point every sleeve performance number flows through,
raises `PermissionError` on a holdout or all-sample request unless the environment variable `RUN_HOLDOUT=1`
is set, which this project's own automation never sets on its own initiative; the event study and the
correlation sweep, which bypass the engine, apply the same 2024-12-31 cut-off in their own scripts.

**As of this draft, the holdout has not been run, and no 2025+ performance number of any kind appears
anywhere in this thesis.** Once the owner approves it, this section will report every sleeve's and the
trained model's holdout-period performance side by side with the corresponding development-period numbers
from §8, using the identical code path (not a separately-tuned holdout-specific version of anything), plus
the MGM People Inc. take-private bid window (2026-06-01..2026-09-23) [54], which falls entirely inside the
holdout period and is therefore the first point at which the "with/without the bid-period trades" split
required by HANDOFF rule 5 actually produces two different numbers (§8.1 notes this split is identical by
construction in the dev-only event study).

{{RESULT: holdout-period performance, reported only after explicit owner approval and a single run}}

---

## 11. Limitations

1. **Small sample.** The core correlations and every sleeve backtest run on roughly 80–94 non-COVID
   monthly observations (2015/2016–2024). This is a hard floor set by how often NGCB and OPSNET report,
   not a choice this project made, and it is the single biggest reason §7.4's overfitting controls (DSR,
   PBO, purged walk-forward validation) matter more here than in a typical equity-factor study with
   thousands of observations.
2. **Contemporaneous, not necessarily causal, correlations.** The core reproduced correlations (§2.1.3)
   are same-month relationships between jets and gaming volume; they establish association, and the event
   study (§8.1) specifically tests whether that association shows up as a tradeable stock-price reaction —
   on the primary window it does not detectably, and the overall gate is a close call (two release-day-window
   crossings of |t|≥1.5 among 16 regressions) rather than a clean null, a result reported plainly rather
   than downplayed in either direction.
3. **Single-venue price bars for timing, corrected for cost analysis.** Entry/exit fills in the backtest
   use Databento `XNAS.ITCH` (Nasdaq) minute bars for *timing* purposes, which §2.4 and §4.4 establish
   covers only a fraction of each name's actual consolidated volume (and, for MGM/BYD, is not even that
   name's own listing exchange) — the multi-venue liquidity study (§4.4/§9) exists specifically to bound
   how much this timing simplification could mis-state real-world execution cost and available size, but
   the headline sleeve returns themselves are still computed from single-venue-timed fills.
4. **Aggregate, not per-passenger, jet data.** FAA OPSNET/TFMSC counts are operations counts by aircraft
   type, not passenger manifests; "excess long-range jet traffic" is a proxy for whale visits, not a direct
   measurement of them, which is precisely the gap §5's casino-plane classifier is trying to narrow — with
   its own, separately documented limitations (§5.2's incomplete ADS-B sample and unresolved dwell-time
   discrepancy; §5.1's dwell-deconvolution calibration error).
5. **Data-mining risk in the correlation sweep is real and large, and is reported as such rather than
   minimized**: §6's own "pure chance would produce ~1,589 false positives among 31,782 tests" calculation
   is the central fact to keep in mind when reading any individual sweep cell, including the 1,105 that
   survive both the q-value and split-half-stability filters — and, per §6, the autocorrelation in these
   overlapping monthly series means even a surviving q-value is weaker evidence than it would be for
   independent observations, not stronger.
6. **Known data gaps, each already documented at its source** rather than discovered late: no genuine
   aircraft-type-level national control for the long-range signal (§2.1.2, pending a manual FAA ASPM
   login); Macau's VIP/mass split and visitor arrivals are entirely unavailable since 2022 (§2.2); the
   online-gambling draw-away factor is built but not yet merged into the main factor library (§2.2); and
   the ADS-B casino-plane sample is incomplete (§5.2).
7. **Revised, not point-in-time, macro data** for most FRED series (§2.2) — a small, documented
   look-ahead risk for the handful of `macro_wealth`-category sweep factors that use FRED levels, with no
   effect on the primary OPSNET/TFMSC/NGCB-only spec.
8. **This is a hackathon-scale, single-researcher-plus-AI-agents project** built over a few hours on one
   laptop: every method used here is a standard one from the cited literature, but none of the individual
   pieces (the dwell model, the weak-supervision classifier, the trained model) has had the depth of
   validation a dedicated research project on any one of them would get.

---

## 12. Conclusion

{{RESULT: 2–3 paragraph conclusion, written last. Should state plainly whether the primary-spec sleeves
showed a net-of-cost edge after the Deflated Sharpe Ratio / PBO haircut, how that compares to the Step 1
event-study gate result (§8.1) that already cautioned the hypothesis's stock-price-reaction channel is
weak, what (if anything) the casino-plane classifier variant adds beyond the primary spec, and an honest
one-paragraph statement of what would need to be true — more data, a different reaction channel, a
different universe — for this strategy to be more convincing than the current evidence supports.}}

---

## References

### Data sources

[1] Federal Aviation Administration, Air Traffic Organization. *OPSNET (Operations Network), Airport
Operations Standard Report*. `https://aspm.faa.gov/opsnet/sys/`. Facility-level report ("OPSNET
Report.pdf," LAS/HND/VGT/TEB/PBI daily) and national all-facility report ("OPSNET Report all planes.pdf"),
owner-downloaded 2026-10-02. U.S. Government public data.

[2] Federal Aviation Administration, Air Traffic Organization. *TFMSC (Traffic Flow Management System
Counts), Airport report*. `https://www.aspm.faa.gov/tfms/sys/Airport.asp`. LAS/HND/VGT daily,
2015-01-01..2026-08-31 (`TFMSC-Report-98189.xls`, owner-downloaded 2026-10-02); control-airport pull
pending an authenticated FAA ASPM account login (`docs/data/tfmsc_manual_download.md`). Accessed
2026-10-03 (anonymous access check).

[3] Fertitta Entertainment / Caesars Entertainment (CZR) take-private agreement: Bloomberg, "Caesars Casino
Chain Draws Buyout Interest From Fertitta, Report Says" (2026-02-26; the headline as a web search lists it, the
URL slug still reads "...-ft-says"; Bloomberg refuses scripted requests, see the link-status note after the list),
`https://www.bloomberg.com/news/articles/2026-02-26/caesars-casino-chain-draw-buyout-interest-from-fertitta-ft-says`;
CDC Gaming, "Caesars Entertainment considering takeover offers; Tilman Fertitta could bid: report" (2026-02-26;
reports the same Financial Times story, and the page opens without a bot check),
`https://cdcgaming.com/caesars-entertainment-considering-takeover-offers-tilman-fertitta-could-bid-report/`;
Nasdaq press release (2026-05-28),
`https://www.nasdaq.com/press-release/caesars-entertainment-enters-agreement-be-acquired-fertitta-entertainment-2026-05-28`;
CDC Gaming, "Caesars shareholders approve $17.6 billion merger with Fertitta Entertainment,"
`https://cdcgaming.com/caesars-shareholders-approve-17-6-billion-merger-with-fertitta-entertainment/`.

[4] Las Vegas Sands Corp., 8-K exhibit re: sale of Venetian/Palazzo/Venetian Expo (closed 2022-02-23), press
release "Sands Completes Sale of The Venetian Resort in Las Vegas" (2022-02-23), SEC EDGAR,
`https://www.sec.gov/Archives/edgar/data/1300514/000130051422000023/lvs_ex991x02232022.htm`.

[5] Nevada Gaming Control Board (NGCB), "Gaming Revenue Information" (GRI) monthly PDF reports, Las Vegas
Strip ("Clark County Las Vegas Strip Area — All Nonrestricted Locations" summary page): baccarat,
mini-baccarat, table-games, slot, and total-gaming win/handle. Index page:
`https://www.gaming.nv.gov/about-us/gaming-revenue-information-gri/`; one PDF per month downloaded directly
from NGCB (not via a third-party archive — an earlier draft of this citation incorrectly attributed the data
to "via the UNLV Center for Gaming Research," which is not how `src/step0d_strip_gaming.py` actually sources
it). Release dates for all 140 project months were individually verified against each PDF's own "Release:"
line (§3.1). Owner-downloaded/parsed 2026-10-02/03.

[6] Clark County Department of Aviation / Harry Reid International Airport, monthly "Traffic Summary" /
Airport Activity report,
`https://www.harryreidairport.com/business/airport-operations/financial-reporting-statistics/airport-activity/`.

[7] Las Vegas Convention and Visitors Authority (LVCVA) Research Center, "Executive Summary of Southern
Nevada Tourism Indicators," monthly,
`https://www.lvcva.com/research/reports/post/lvcva-executive-summary-of-southern-nevada-tourism-indicators/`
(URL confirmed via `data/factor_catalog.csv`'s per-factor `source_url` column).

[8] Macao SAR Gaming Inspection and Coordination Bureau (DICJ), monthly "Gross Revenue from Games of
Fortune" statistics, `https://www.dicj.gov.mo/web/en/information/DadosEstat_mensal/{year}/report_en.xml`
(URL confirmed via `data/factor_catalog.csv`'s per-factor `source_url` column; `{year}` is a per-year XML
feed).

[9] Transportation Security Administration (TSA), TSA Checkpoint Travel Numbers,
`https://www.tsa.gov/travel/passenger-volumes` (URL confirmed via `data/factor_catalog.csv`'s per-factor
`source_url` column).

[10] Federal Reserve Bank of St. Louis, FRED (Federal Reserve Economic Data), `https://fred.stlouisfed.org/`
— series used include real disposable personal income (DSPIC96), personal saving rate (PSAVERT),
unemployment rate, Chicago Fed National Financial Conditions Index, continued claims, CPI, PCE, retail
sales, housing starts, Gulf Coast jet fuel spot price, and others per `data/factor_catalog.csv`.

[11] New Jersey Division of Gaming Enforcement (DGE) / NJ Office of the Attorney General, monthly "DGE
Announces ... Gaming/Total Gaming Revenue Results" press releases,
`https://www.nj.gov/oag/ge/docs/Financials/PressRelease<year>/<Month><year>.pdf` (2021–2026 naming pattern;
`PressRel<year>` for 2016–2020), archive index at
`https://www.njoag.gov/about/divisions-and-offices/division-of-gaming-enforcement-home/financial-and-statistical-information/monthly-press-releases-and-statistical-summaries/`
(URL pattern confirmed via `src/step0v_online_gambling.py`'s header; validated directly against the primary
source: the December 2024 release's own stated CY2023/CY2024 Internet Gaming Win figures match this
project's parsed values exactly).

[12] American Gaming Association (AGA), Commercial Gaming Revenue Tracker, national quarterly report PDFs. AGA
has no stable URL pattern, so each quarter has its own file; the eight quarters read from the primary PDFs
(`AGA_QUARTERS` in `src/step0v_online_gambling.py`, each URL answering HTTP 200 in the link check of 2026-10-03)
are: Q4 2020 (PDF dated 2021-02-17), `https://www.americangaming.org/wp-content/uploads/2021/02/Q4-Email-PDF.pdf`;
Q2 2021 (2021-08-10), `https://www.americangaming.org/wp-content/uploads/2021/08/Q2-2021-Email-PDF-v2.pdf`;
Q1 2022 (2022-05-10), `https://www.americangaming.org/wp-content/uploads/2022/05/CGRT-Q1-2022-Report.pdf`;
Q2 2022 (2022-08-11), `https://www.americangaming.org/wp-content/uploads/2022/08/CGRT_Q2_2022_Report.pdf`;
Q3 2022 (2022-11-08), `https://www.americangaming.org/wp-content/uploads/2022/11/CGRT_Q3_2022_Report31.pdf`;
Q1 2023 (2023-05-17), `https://www.americangaming.org/wp-content/uploads/2023/05/Q12023_CGRT_Report.pdf`;
Q2 2023 (2023-08-16), `https://www.americangaming.org/wp-content/uploads/2023/08/Q2-2023-CGRT-Report.pdf`;
Q1 2024 (2024-05-14), `https://www.americangaming.org/wp-content/uploads/2024/05/Q1-2024_CGRT.pdf`. Other
quarters are left empty in the data rather than guessed. (This entry replaces an earlier placeholder that gave
only the folder `.../wp-content/uploads/...`, which is not a document and refuses scripted requests.)

[13] Databento, `XNAS.ITCH` (Nasdaq TotalView-ITCH), `ohlcv-1h`/`ohlcv-1m` schemas, MGM/WYNN/RRR/BYD/CZR/
LVS/SPY, 2018-05-01..2026-09-30. `https://databento.com/datasets/XNAS.ITCH`.

### Market structure & liquidity

[14] U.S. Securities and Exchange Commission, *Final Rule: Regulation NMS*, Release No. 34-51808, File No.
S7-10-04 (2005), `https://www.sec.gov/files/rules/final/34-51808.pdf`; current codified text, 17 C.F.R.
§242.611, `https://www.ecfr.gov/current/title-17/part-242/section-242.611`.

[15] Databento, MBP-10 ("L2") schema documentation, `https://databento.com/docs/schemas-and-data-formats/mbp-10`;
defining text corroborated via per-venue dataset pages, e.g. `https://databento.com/datasets/XNYS.PILLAR`.

[16] Gary Gensler, Chair, U.S. Securities and Exchange Commission, "Modernizing Equity Markets: Even the Leader
Must Keep Training," remarks at the SIFMA Annual Meeting (2024-10-21),
`https://www.sec.gov/newsroom/speeches-statements/gensler-sifma-102124`.

[17] Cboe Global Markets, "US Equities Market Volume Summary" (live venue-share dashboard),
`https://www.cboe.com/us/equities/market_share/`, snapshot accessed 2026-10-03; durable historical version:
"U.S. Equities Market Statistics," `https://www.cboe.com/us/equities/market_statistics/`.

[18] NYSE Data Insights, "NYSE Closing Auction: price discovery opportunities reach new highs" (2024-08-29),
`https://www.nyse.com/data-insights/nyse-closing-auction-price-discovery-opportunities-reach-new-highs`.

[19] Tethys Technology, "Auction Volume Report: Americas" (December 2024),
`https://www.tethystech.com/wp-content/uploads/2024/12/Auction-Volume-Report-Americas.pdf`.

[20] Nasdaq, "Nasdaq Closing Cross FAQs,"
`https://www.nasdaqtrader.com/content/ETFs/closing_cross_faqs.pdf`.

[21] Tóth, B., Lempérière, Y., Deremble, C., de Lataillade, J., Kockelkoren, J., & Bouchaud, J.-P. (2011).
"Anomalous price impact and the critical nature of liquidity in financial markets." *Physical Review X*,
1, 021006. DOI: 10.1103/PhysRevX.1.021006. Preprint: `https://arxiv.org/abs/1105.1694`.

[22] Bouchaud, J.-P., Bonart, J., Donier, J., & Gould, M. (2018). *Trades, Quotes and Prices: Financial
Markets Under the Microscope.* Cambridge University Press. DOI: 10.1017/9781316659335.

[23] Almgren, R., Thum, C., Hauptmann, E., & Li, H. (2005). "Direct Estimation of Equity Market Impact."
*Risk*, 18(7), 58–62 (page range as cited in secondary sources; Risk's own pagination was not independently
verified). Working-paper version (May 10, 2005; 26 pages): `https://www.cis.upenn.edu/~mkearns/finread/costestim.pdf`,
accessed 2026-10-03; the abstract and the temporary-impact-exponent sentence were checked there. Cited here for
its empirical finding of a 3/5-power (not square-root) temporary impact law — the square-root form used in this
project's cost model is attributed to [21]/[22], not to this paper (see §4.4, `docs/data/liquidity_sources.md` §8).

[24] Newey, W. K., & West, K. D. (1987). "A Simple, Positive Semi-Definite, Heteroskedasticity and
Autocorrelation Consistent Covariance Matrix." *Econometrica*, 55(3), 703–708. DOI: 10.2307/1913610.

### Statistical & ML methods

[25] Schäfer, M., Strohmeier, M., Lenders, V., Martinovic, I., & Wilhelm, M. (2014). "Bringing Up OpenSky:
A Large-scale ADS-B Sensor Network for Research." *ACM/IEEE IPSN 2014*, 83–94. DOI: 10.1109/IPSN.2014.6846743.
OpenSky Network, `https://opensky-network.org/`.

[26] adsb.lol, `globe_history_2023`/`globe_history_2024` open archives,
`https://github.com/adsblol/globe_history_2023`, `https://github.com/adsblol/globe_history_2024`. Open
Database License (ODbL) v1.0; required attribution reproduced in `data/adsb/README_SOURCES.txt`.

[27] Dawid, A. P., & Skene, A. M. (1979). "Maximum Likelihood Estimation of Observer Error-Rates Using the
EM Algorithm." *Journal of the Royal Statistical Society, Series C*, 28(1), 20–28. DOI: 10.2307/2346806.

[28] Ratner, A., Bach, S. H., Ehrenberg, H., Fries, J., Wu, S., & Ré, C. (2017). "Snorkel: Rapid Training
Data Creation with Weak Supervision." *Proceedings of the VLDB Endowment*, 11(3), 269–282.
DOI: 10.14778/3157794.3157797.

[29] Benjamini, Y., & Hochberg, Y. (1995). "Controlling the False Discovery Rate: A Practical and Powerful
Approach to Multiple Testing." *Journal of the Royal Statistical Society, Series B*, 57(1), 289–300.
DOI: 10.1111/j.2517-6161.1995.tb02031.x.

[30] Efron, B. (1979). "Bootstrap Methods: Another Look at the Jackknife." *The Annals of Statistics*,
7(1), 1–26. DOI: 10.1214/aos/1176344552.

[31] Künsch, H. R. (1989). "The Jackknife and the Bootstrap for General Stationary Observations." *The
Annals of Statistics*, 17(3), 1217–1241. DOI: 10.1214/aos/1176347265. (Block-bootstrap method underlying the
sweep's confidence intervals and the ML trainer's `bootstrap` command.)

[32] Bailey, D. H., & López de Prado, M. (2014). "The Deflated Sharpe Ratio: Correcting for Selection Bias,
Backtest Overfitting, and Non-Normality." *The Journal of Portfolio Management*, 40(5), 94–107.
DOI: 10.3905/jpm.2014.40.5.094.

[33] Bailey, D. H., Borwein, J. M., López de Prado, M., & Zhu, Q. J. (2017). "The Probability of Backtest
Overfitting." *Journal of Computational Finance*, 20(4), 39–69. DOI: 10.21314/JCF.2016.322 (Crossref dates the
first online publication to September 2016). (Combinatorially Symmetric Cross-Validation.)

[34] Hoerl, A. E., & Kennard, R. W. (1970). "Ridge Regression: Biased Estimation for Nonorthogonal
Problems." *Technometrics*, 12(1), 55–67. DOI: 10.1080/00401706.1970.10488634.

[35] Zou, H., & Hastie, T. (2005). "Regularization and Variable Selection via the Elastic Net." *Journal
of the Royal Statistical Society, Series B*, 67(2), 301–320. DOI: 10.1111/j.1467-9868.2005.00503.x.

[36] Friedman, J. H. (2001). "Greedy Function Approximation: A Gradient Boosting Machine." *The Annals of
Statistics*, 29(5), 1189–1232. DOI: 10.1214/aos/1013203451.

[37] Platt, J. C. (1999). "Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized
Likelihood Methods." *Advances in Large Margin Classifiers*, MIT Press, 61–74 (the volume is dated 2000; the
paper circulated in 1999). DOI: 10.7551/mitpress/1113.003.0008 (Crossref lists the chapter as "Probabilities for
SV Machines").

[38] Zadrozny, B., & Elkan, C. (2002). "Transforming Classifier Scores into Accurate Multiclass Probability
Estimates." *Proceedings of the 8th ACM SIGKDD International Conference on Knowledge Discovery and Data
Mining*, 694–699. DOI: 10.1145/775047.775151.

### Software

[39] McKinney, W. (2010). "Data Structures for Statistical Computing in Python." *Proceedings of the 9th
Python in Science Conference*, 56–61. DOI: 10.25080/Majora-92bf1922-00a,
`https://conference.scipy.org/proceedings/scipy2010/mckinney.html`. (pandas 3.0.6 in this environment.)

[40] Harris, C. R., et al. (2020). "Array programming with NumPy." *Nature*, 585, 357–362.
DOI: 10.1038/s41586-020-2649-2. (NumPy 2.5.3 in this environment.)

[41] Pedregosa, F., et al. (2011). "Scikit-learn: Machine Learning in Python." *Journal of Machine Learning
Research*, 12, 2825–2830, `https://jmlr.org/papers/v12/pedregosa11a.html`. (scikit-learn 1.9.1 in this
environment.)

[42] Seabold, S., & Perktold, J. (2010). "statsmodels: Econometric and statistical modeling with python."
*Proceedings of the 9th Python in Science Conference*, 92–96. DOI: 10.25080/Majora-92bf1922-011,
`https://conference.scipy.org/proceedings/scipy2010/seabold.html`. (statsmodels 0.15.0 in this environment.)

[43] Supporting Python packages, with the versions installed in this project's environment (per `pip show`,
2026-10-03; project pages accessed 2026-10-03): Databento Python client library `databento` 0.87.0,
`https://databento.com/`, `https://pypi.org/project/databento/` (market-data pulls, §2.4); `yfinance` 1.7.0
(unofficial Yahoo! Finance client; daily OHLCV and the factor library's ticker series, §2.2/§2.4),
`https://pypi.org/project/yfinance/`, `https://github.com/ranaroussi/yfinance`; `pandas_market_calendars` 5.4.0
(NYSE session calendar, `src/lib/calendar.py`), `https://pypi.org/project/pandas-market-calendars/`; `pymupdf`
(PyMuPDF) 1.28.2 (PDF parsing and page rendering for the vision-transcription cross-check, §2.1.3),
`https://pypi.org/project/PyMuPDF/`; `backtrader` 1.9.78.123 (the owner-supplied starter framework, used only as
the engine cross-check in §4.2), `https://pypi.org/project/backtrader/`, `https://github.com/mementum/backtrader`.
Also imported by the project's scripts: `matplotlib` 3.11.2 (Hunter, J. D. (2007), "Matplotlib: A 2D Graphics
Environment," *Computing in Science & Engineering*, 9(3), 90–95, DOI: 10.1109/MCSE.2007.55), `pyarrow` 25.0.1
(`https://pypi.org/project/pyarrow/`), `joblib` 1.6.0 (`https://pypi.org/project/joblib/`), `requests` 2.34.2
(`https://pypi.org/project/requests/`), `urllib3` 2.8.0 (`https://pypi.org/project/urllib3/`), `lxml` 6.1.3
(`https://pypi.org/project/lxml/`), `openpyxl` 3.1.5 (`https://pypi.org/project/openpyxl/`), `plotly` 7.1.0
(`https://pypi.org/project/plotly/`) and, for the tests, `pytest` 9.1.1 (`https://pypi.org/project/pytest/`);
the full software list is in `docs/SOURCES.md`.

### Pending / to be finalized

[44] Owner's starter backtesting framework (`gqh-webull-backtrader-starter.zip`, unpacked to `_framework/`):
example strategies (`dual_ma`, momentum-rotation) used as the blending reference in §4.5.

### Additional citations (market microstructure & queueing)

[45] Kyle, A. S. (1985). "Continuous Auctions and Insider Trading." *Econometrica*, 53(6), 1315–1335. DOI:
10.2307/1913210. (Foundational linear-price-impact model; cited in §4.4/§9 as the theoretical basis for
sizing trades against measured book depth — confirmed, full citation and DOI check in
`docs/data/liquidity_sources.md` §8. Page range: the end page 1335 follows JSTOR,
`https://www.jstor.org/stable/1913210` (the JSTOR-digitized copy; JSTOR refuses scripted requests), and agrees
with RePEc, `https://ideas.repec.org/a/ecm/emetrp/v53y1985i6p1315-35.html`. Crossref's record for the DOI carries
only the first page, 1315, and the Econometric Society's own web page prints 1315–1336, so the sources differ
by one page at the end.)

[46] Frazzini, A., Israel, R., & Moskowitz, T. J. (2018). "Trading Costs." AQR Capital Management working
paper, `https://www.aqr.com/Insights/Research/Working-Paper/Trading-Costs`. (Finds realized institutional
trading costs run below naive square-root-model estimates; cited in §9 as a reason to treat the cost
model's output as an upper bound, not a point estimate — confirmed, full quote check in
`docs/data/liquidity_sources.md` §8.)

[47] Hasbrouck, J. (2007). *Empirical Market Microstructure: The Institutions, Economics, and Econometrics
of Securities Trading.* Oxford University Press. ISBN 978-0-19-530164-9, DOI: 10.1093/oso/9780195301649.001.0001,
`https://global.oup.com/academic/product/empirical-market-microstructure-9780195301649`. (General graduate
reference for the market-microstructure framing in §4.4/§9 — confirmed in `docs/data/liquidity_sources.md` §8.)

[48] Little, J. D. C. (1961). "A Proof for the Queuing Formula: L = λW." *Operations Research*, 9(3),
383–387. DOI: 10.1287/opre.9.3.383. (The classical queueing identity underlying §5.1's treatment of daily departures as a convolution
of arrivals with a dwell-time distribution — named in `notes/ANALYSIS_PLAN.md`'s own required-citations
list.)

[49] OurAirports, open airport reference database (coordinates, elevation),
`https://davidmegginson.github.io/ourairports-data/airports.csv`. Public domain. Used to join airport
coordinates in the OpenSky/ADS-B visit pipelines (§5.2).

[50] OpenSky Network aircraft metadata database (tail number, ICAO24, aircraft type, registered owner),
`https://opensky-network.org/datasets/metadata/` (file `https://opensky-network.org/datasets/metadata/aircraftDatabase.csv`;
accessed 2026-10-03), distributed with the OpenSky historical-flights API [25]. Used to classify aircraft by
type/owner in §5.2 and §5.3.

[51] Federal Aviation Administration, Civil Aviation Registry, "Releasable Aircraft Database" (MASTER and ACFTREF
files; a current snapshot, not a historical registry), `https://registry.faa.gov/database/ReleasableAircraft.zip`,
accessed 2026-10-03; project extract `data/ref/faa_registry.csv`. U.S. Government public data. Used to cross-reference OpenSky/ADS-B tail numbers against U.S.-registered
owners (e.g. private/LLC/charter vs. airline/government) for the weak-supervision labeling functions in
§5.3.

### Additional citations (software and event calendars added in review)

[52] Virtanen, P., Gommers, R., Oliphant, T. E., et al. (2020). "SciPy 1.0: Fundamental Algorithms for
Scientific Computing in Python." *Nature Methods*, 17(3), 261–272. DOI: 10.1038/s41592-019-0686-2. (SciPy 1.18.1 in this environment:
`scipy.stats` for the event study's Brown–Forsythe/Levene and Mann–Whitney tests, §8.1, and the sweep's
Pearson/Spearman correlations and p-values, §6; `scipy.optimize.nnls` for the dwell-model fit, §5.1;
`scipy.stats.norm` in `src/lib/overfit.py` for the Deflated Sharpe Ratio, §7.4.)

[53] Okuta, R., Unno, Y., Nishino, D., Hido, S., & Loomis, C. (2017). "CuPy: A NumPy-Compatible Library for
GPU Calculations." *Proceedings of the Workshop on Machine Learning Systems (LearningSys) at the 31st
Conference on Neural Information Processing Systems (NIPS 2017)*, `http://learningsys.org/nips17/assets/papers/paper_16.pdf`.
(`cupy-cuda12x` 14.2.0; the planned
float32 GPU path for the sweep's resampling runs, §7.3 — benchmarked, not yet applied to the real sweep.)

[54] MGM Resorts International, "MGM Resorts International Confirms Receipt of Acquisition Proposal from
People Incorporated," PR Newswire, 2026-06-01,
`https://www.prnewswire.com/news-releases/mgm-resorts-international-confirms-receipt-of-acquisition-proposal-from-people-incorporated-302787276.html`;
CNBC, report on People Inc.'s withdrawal of the bid, 2026-09-24,
`https://www.cnbc.com/2026/09/24/barry-diller-people-mgm-resorts.html`. (Both recorded as the `source`
of the MGM row in `data/corporate_events.csv`, which defines the 2026-06-01..2026-09-23 bid window used in
§2.6, §8.1 and §10.)

[55] Las Vegas major-event calendar, `data/vegas_events.csv`: hand-curated conventions, sporting events and
holidays (CES, Chinese New Year, the Formula 1 Las Vegas Grand Prix, Super Bowl LVIII, and others), each
row carrying its own `source` URL (Wikipedia event pages, organizer sites, and travelchinaguide.com for
Chinese New Year dates) and an `expected_whale_draw` rating; used by the event-weekend whale-signal variant
(§6) and the casino-plane labeling functions (§5.3).

**Access dates and licences.** Owner-downloaded FAA OPSNET/TFMSC files are dated 2026-10-02 ([1], [2]);
every programmatic pull (NGCB PDFs, LVCVA, Harry Reid, DICJ, TSA, FRED, yfinance, NJ DGE, AGA, Databento,
OpenSky, adsb.lol) was made on 2026-10-03 during the project build (`results/checkpoint_step0.md`;
`docs/DECISIONS.md` D16's build timestamps; `data/raw/databento/spend_log.csv`, whose first entry is
2026-10-03T00:44; `src/step0j_adsb_visits.py`'s "Accessed: 2026-10-03" header). Licences actually recorded
in a project file: adsb.lol archives are ODbL v1.0, with the required attribution reproduced in
`data/adsb/README_SOURCES.txt` [26]; OurAirports places its data in the public domain
(`src/step0m_reference_data.py`) [49]; SEC and FRED materials are U.S.-government public domain and Cboe
asks that its market-share data be cited as "Cboe Global Markets" (`docs/data/liquidity_sources.md`). No
other source's licence or terms of use is recorded in any project file; those sources (FAA, NGCB, LVCVA,
Harry Reid, DICJ, TSA, NJ DGE, AGA, NYSE, Nasdaq, Databento, OpenSky, news articles) are cited here as
publicly posted documents or account-accessed data only, with no licence claim made.

[verify] Most source URLs in this document were filled in directly from `data/factor_catalog.csv`'s
per-factor `source_url` column or from each data-building script's own header docstring (NGCB [5], LVCVA
[7], DICJ [8], TSA [9], NJ DGE [11]); these are no longer `[verify]`-marked. The one exception is AGA [12],
where only the publisher's domain is confirmed and the exact per-quarter report path is still marked
`[verify]`. **Before this thesis is finalized, `src/check_links.py`'s link-check pass
(`results/tables/link_check.csv`) must still be run against every URL in this document and cross-checked
against `docs/SOURCES.md`** (owned by a parallel documentation job), per the owner's explicit instruction to
"cite everything... and check the links work" (`notes/ANALYSIS_PLAN.md`, "FINAL DELIVERABLE — THESIS").
