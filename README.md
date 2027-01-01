# Private jets over Las Vegas, and AI traders on CME futures

Two separate research projects, code only:

1. **Private jets and casino stocks** (this page): a pre-registered backtest and paper-trading bot for the Gator Quant
   Hacks 2026 hackathon. Result: no significant edge.
2. **[CME futures](#cme-futures-ai-traders-against-classic-strategies)**: a C++20 engine, 86 classic strategies and AI
   traders that compete with them on real prices since 1980. Result: the champion passed its one locked test (net Sharpe
   ratio 1.00 in 2019 to March 2024) and has earned little since then; 0.70 over all locked days up to December 2026.

In December 2026 every strategy of the first project was tested again and audited:
[what was wrong and what it changes](#audit-of-december-2026).

**Hypothesis, in one sentence.** Abnormal private-jet traffic into Las Vegas, which the FAA publishes before Nevada
reports casino revenue, predicts the revenue surprise of the Strip casinos, so a dollar-neutral position (long MGM and
WYNN, short the locals-casino hedge RRR and BYD) opened when the FAA data come out earns a positive return after costs.

## Quick start (2 minutes, no data needed)

This repository holds **code only** (no data, no results), so the quickest way to see it work is the built-in demo. It
makes up a market and runs the real engine, sleeves, cost model, paper broker and report on it:

```
python -m pip install -r requirements.txt
python -m src.bot.demo
```

Then open **`demo_output/replay_report.html`** in a browser (the full path is printed at the end; the file works offline).
It takes about one minute (Python 3.13; developed on Windows 11, also runs on Linux).

What you get:

- **console summary**: the bot's first orders (price, shares, the fee split into commission / half-spread / market
  impact), its positions, cash and exposure on its busiest day, then net P&L after costs, Sharpe, maximum drawdown,
  turnover, and a PASS/FAIL check that the bot's fills equal the backtest engine's fills one by one;
- **`demo_output/replay_report.html`**: interactive charts (P&L, drawdown, exposure, cumulative costs, monthly P&L) and
  tables of every signal and every fill;
- **`demo_output/paper_ledger_*.csv`**: the bot's CSV ledger (fills, account per day, positions per day), plus
  `daily_report.txt` (every day in words) and `synthetic_inputs/` (the made-up prices and signal table).

**Everything the demo shows is labelled SYNTHETIC DATA - NOT REAL RESULTS, and it is.** The four stocks (MGM, WYNN, RRR,
BYD) are correlated random walks, the monthly "jets" signal and its release dates are invented, and a *small edge is
built in on purpose* (after each release the Strip pair beats the locals pair by about 0.8% per standard deviation of a
hidden revenue surprise that the signal sees through noise). So a profit here only shows that the machinery turns a
signal into orders, fills, costs and a P&L; it says nothing about real markets. With the built-in edge, 8 of 12 seeds
(42 to 53) end positive after costs, from a loss of about $350k to a gain of about $650k on $10M of capital over four
years; the default seed 49 was picked because its result (about +$224k, Sharpe about 0.3) is near the middle of those 12.
In the default run the costs take about 60% of the gross profit, which is the main lesson of the real project too.

```
python -m src.bot.demo --seed 7 --days 756 --out-dir my_demo     # another random market, three years long
```

Options: `--seed` (the random market), `--days` (trading sessions, ending 2024-12-31; 400 to 2000), `--out-dir`.
The demo only supplies the data side; the trading code is the real project code, called through the same function as
`python -m src.bot.run_bot --mode replay` (`src/bot/demo.py` explains the three small data files it replaces with
synthetic stand-ins, and the two speed-up caches it uses; no other module was changed for it).

## Screenshots

The no-data demo (`python -m src.bot.demo`, synthetic market, real engine and bot):

![Demo replay report](screenshots/demo_report.png)

The same bot on real 2024 data: version 1 (left) and the intraday inventory version (right) - both net of all trading costs.
The right picture is from before the audit, with a market impact that was two to three times too high:

| v1 replay, 2024 | v2 inventory replay, 2024 |
|---|---|
| ![v1 replay](screenshots/v1_replay_2024.png) | ![v2 inventory replay](screenshots/v2_inventory_replay_2024.png) |

## All the code in this repository

- `src/` - data builders (`step0*`), backtests and statistics (`step1`-`step8`, `src/lib/`), the bot (`src/bot/`), the intraday
  inventory version (`src/mft/`: data, point-in-time costs, events, kill switch, walk-forward backtest, MFT scorecard) and the
  live loop (`src/live/`: loop, broker, executor, dashboard; paper accounts only unless `--i-understand-real-money` is given).
  GPU robustness tools: `src/lib/robust_gpu.py`.
- `cpp/ml_trainer/` - the C++17 trainer and the `inventory` kernel (bit-for-bit with the Python versions).
- `tests/` - the project's test suite (`python -m pytest`); many tests need the local data, which is not published.
- `sandbox/` - research scripts for the post-holdout studies (decay sweeps, sizing search, 1:1 bracket test, 1-second data checks).
- `src/cme/` and `cpp/cme_engine/` - the CME futures project.

```
python -m src.bot.run_bot --mode replay --inventory --start 2024-01-01 --end 2024-12-31 --check-cpp   # v2 replay (needs minute data); exit code 1 if the C++ check finds a difference
python -m src.mft.walkforward --grid --workers 4      # v2 threshold grid + walk-forward selection on 2018-2024
python -m pytest tests/test_mft_inventory_module.py -q       # one of the tests that runs without data
```

## What the real strategy is

Each month three **pre-registered sleeves** trade the same basket, dollar-neutral: long MGM and WYNN (equal weight),
short RRR and BYD (equal weight), $1M per side at weight 1.

| Sleeve | Signal | Entry | Exit |
|---|---|---|---|
| **A "crowd"** | Las Vegas private-jet traffic growth minus national traffic growth (FAA OPSNET), as an expanding z-score; weight = z clipped to +-2 | the open after the OPSNET release (known after 17:00) | the close of the session after the Nevada Gaming Control Board (NGCB) revenue release |
| **B "whales"** | long-range jets only (FAA TFMSC) minus the national control, same z-score | the open of the first session of the next month; assumes that you count the flights yourself (ADS-B) and get the FAA's figure, which comes out about a month later | as A |
| **C "hold-luck reversal"** | casino "hold" luck from the NGCB release, contrarian: z below -1 long, above +1 short | the open after the NGCB release | 20 sessions later |

The z-scores need 12 months of history and use only months that were public at the time. Sleeve B is the exception, see its
entry: with the official FAA dates only 1 of its 72 development trades is left. The FAA counts are the version of October
2026, not the first print; how much they were revised was never measured. A COVID regime mask switches the sleeves off
while Nevada casinos and air travel were restricted. Costs are part of the model, not an afterthought: 1 bp commission, a
half-spread (measured with Databento quotes for MGM and WYNN, 3 bp otherwise), square-root market impact
`0.7 x sigma x sqrt(size / average daily dollar volume)`, and 0.5% a year borrow on short legs. The pieces:
`src/lib/sleeves.py` (signals to trades), `src/lib/engine.py` (event-trade backtester), `src/lib/costs.py`,
`src/lib/metrics.py`, `src/lib/ledger.py` (whole-share ledger), `src/bot/` (strategy, paper broker, replay and report).
A trained-model variant (ridge, elastic net, logistic, gradient boosting) lives in `src/step7_*.py`, `src/ml/` and
`cpp/ml_trainer/` (a C++17 trainer compared bit-for-bit with the Python one).

## Results, honestly

Version 1 (the three pre-registered sleeves, $1M per side at signal weight 1, next-open entry), net Sharpe after trading
costs. **These are the numbers published before the [audit](#audit-of-december-2026)**; they cannot be computed again without
the private data, and most corrections lower them:

| | Development 2016-2024 (used for design) | Holdout 2025-01 to 2026-09 (run once, after all training) |
|---|---|---|
| A "crowd" | **+0.30** (72 trades; +0.67 before costs) | -0.59 (14 trades) |
| B "whales" | -0.36 (72 trades) | +0.22 (21 trades; the gain comes from one trade entered in December 2024; 6 trades used an outdated national control) |
| C "hold-luck reversal" | -0.09 (33 trades) | -0.93 (7 trades) |
| Combined book, 10% volatility target, leverage up to 5x, cost of the daily rescaling not charged | +0.29 (about -0.19 without the leverage) | **-0.64** (42 trades); -0.19 without the 8 trades that overlap the MGM take-private bid |

- **No statistically significant edge.** Even sleeve A's in-sample +0.30 is not significant once the sleeves that were tried
  are accounted for (0.95 would be needed; the published deflated Sharpe probability of 0.12 was too strict, about 0.5 is
  right), and every one of the 12 size and entry variants of the combined book loses in the holdout (Sharpe -0.41 to -0.76).
- **The holdout loss is mainly the MGM take-private bid**, which moved MGM's price for reasons that have nothing to do
  with jets (the bid window is flagged in the data; results are reported with and without it).
- **Trading costs are the biggest lesson.** A round trip costs about 57-72 bp, of which 43-55 bp is market impact, so
  costs take most of a small edge (the demo's cost chart shows the same thing). With the opening spreads that the project's
  own liquidity study measured, a round trip costs roughly 50 bp more. By our estimate that removes sleeve A's small in-sample
  profit.
- **Executing at the open.** The information is public only after the close or at the open, so a realistic entry is
  the next session's open, after the first reaction has already happened; filling at a price you could not have traded
  would flatter every result, so the engine never does it (and checks every fill against its information time).
- **Follow-up after the holdout** (research code in `src/mft` and `sandbox/mft`): an intraday version that trades in quiet
  hours, sizes each stock as a share of its moving-average volume and is judged on a seven-metric scorecard (expectancy after
  costs, profit factor, win rate and payoff, hold time, drawdown depth and length, cost share, skew). First run, to be
  computed again: walk-forward out-of-sample 2019-2024 net Sharpe -0.13; 2025-26 -0.38; none of 693 size settings paid after
  costs. The audit found errors in both directions: market impact was two to three times too high, so the numbers look too
  bad (corrected in the code); the weekly jet counts (65% of the signals) were taken as known one day after the week ends,
  although the official data come out 31 to 61 days after it, which normally makes a result look too good. A 1:1 bracket with
  calibrated probabilities finds the signal barely better than a coin flip (AUC about 0.52; costs play no part in this).

## Audit of December 2026

Every strategy, tool and number-producing program of this project was tested again. The private data are not in this
repository, so each part was run on made-up markets with a known answer, rebuilt independently where money is counted, and
searched for look-ahead, missing costs and wrong statistics. A second reader then tried to refute every finding.
**The published numbers themselves could not be computed again**; the table says in which direction they are wrong.

The audit gave 276 verdicts on strategies, variants and building blocks: 71 sound, 164 sound with caveats, 26 broken and 15
that cannot be tested without the private data. Of 234 findings the second readers confirmed 212 (19 of them serious) and
refuted 22. 192 of the confirmed ones are repaired, most of them with a test that fails on the old code (`tests/test_repair_*.py`
and others); 18 are limits that the texts now state, and 2 rare cases were left alone. Labels such as SBX-4 in the tests are the
numbers of these findings.

| Strategy or part | Verdict | What was wrong, and what it changes |
|---|---|---|
| Sleeve A "crowd" | code sound, no significant edge | orders at the open pay 8 to 58 bp of half-spread in the project's own liquidity study, not the 1 to 3 bp charged: a round trip costs about 50 bp more, which by our estimate removes the +0.30 |
| Sleeve B "whales" | code sound, needs your own flight counts | with the official FAA dates 1 of 72 development trades is left; one missing day at one airport left 6 of the 21 holdout trades with a national control 2 to 3 months old (repaired) |
| Sleeve C20 "hold-luck" | sound | its holdout gain is the MGM bid |
| Combined book | **broken**, repaired | leverage of up to 5x without paying the extra trading costs: +0.29 is about 0.12 too high, and -0.64 is too favourable for the same reason. `python -m src.reproduce` now shows both |
| Blend with an existing portfolio | **broken**, repaired | even a book of zeros showed a "benefit" |
| Moving average on SPY, momentum rotation | not testable | only results of an outside program were kept |
| Version 2, intraday inventory | **parts broken**, repaired | market impact two to three times too high (total costs fall by about 40%); above the gross limit the same shares were sold and bought back every 30 minutes (3% to 58% of all costs); half-spreads of 2025-26 up to 1.9 bp too low, earlier ones 0.5 to 0.9 bp too high |
| Version 2, machine learning; monthly machine learning | **broken**, repaired | "beats the simple rules" was printed without testing the difference (6 false alarms in 20 made-up worlds), while a truly good model could never pass |
| Weekly jets, "conservative" timing | **broken**, repaired | two thirds of the trades used data that had not been published yet |
| 1:1 bracket, decay sweeps, 693 sizes | sound with caveats | printed standard errors 21% to 27% too small |
| Casino-plane index (not traded) | **broken**, repaired | it jumped every January because two yearly fits were compared |
| Correlation sweep, step 5 | **look-ahead**, repaired | a figure released on the decision day at 17:00 counted as known at 16:00; must be run again |
| Trades that cannot be made | repaired | a trade without a known hedge ratio went on unhedged, and a missing price could be filled months later; both are now skipped with a reason |
| Live and paper loop | **broken**, repaired | it had no 2-sigma stop although the backtest has one; a kill event froze the other three stocks as a one-sided book; an unreadable answer of the broker was read as "no positions" and the book bought a second time |
| Running a study again | **broken**, repaired | saved results of the old code, data or model were shown as new ones |
| Statistics | repaired | the deflated Sharpe counted 41 near-copies as 41 separate attempts (0.12 becomes about 0.5; 0.95 is needed) |

The conclusion of the project does not change: no significant edge.

**Changed behaviour.**

* Live and paper trading: the 2-sigma stop is on (`--no-stops` turns it off). A kill switch closes only the stock concerned and
  the loop goes on with the others (`--no-flatten-on-kill` gives the old stop). A model for the bot must say until when it was
  trained (`trained_through`).
* Backtest: a beta-hedged trade without a beta is skipped, an entry waits at most 5 sessions for a price, a missing or renamed
  price column stops the run, and a file of half-spreads that cannot be read is refused.
* The weekly study uses the official publication dates. In the sweep and in step 7 a figure released on the decision day is not known yet.
* Saved results carry a stamp of the code and data they were made from. Old ones (all of version 2) are refused or made again.
* The code lock of step 8 also covers the in-sample returns and the model file, `python -m src.reproduce` also needs
  `data/regime/regime_daily.csv`, `src.check_secrets` also refuses `docs/` and `notes/`, and `src.check_links` never writes a key from a web address into its log.
* Tests that need private files are skipped where those files are missing.

**To do for the owner of the data,** in this order (tried from the first to the last line on made-up data; `--stage blend` also needs
the private folder `_framework/`):

```bash
cp data/model_data.csv data/model_data_old.csv        # keep it, and compute the published numbers once more with it
bash cpp/ml_trainer/build.sh
python -m src.step0h_build_model_data
python -m src.lib.sleeves
python -m src.step4_final --source free               # steps 2 to 4; needs the earnings dates (src.risk_diagnostics --fetch-earnings)
python -m src.step4_final --source databento
python -m src.step4_final --stage blend
python -m src.reproduce
python sandbox/weekly_jets/dev.py
python sandbox/weekly_jets/holdout.py                 # refuses first and prints what to add to sandbox/PREREG.md; rename the old summary_holdout.csv
python sandbox/exec_redo/build_lists.py
python -m src.mft.events
python -m src.mft.features
python -m src.step5_correlation_sweep
python -m src.step7_features
python -m src.step7_train --target engine_net --tag v1 --variant all --net-from-step3 --freeze --out-root results/model_new
```

After that the version 2 studies (`src/mft/walkforward.py`, `sweep_decay*.py`, `ml*.py`, `sandbox/mft`) refuse their old results and
compute them again. Tests that hold old published numbers will fail until all this is done.
The holdout stays used: a new run of 2025-26 is a second look.

## Specs and assumptions

**Version 1** (the pre-registered strategy; `src/lib/costs.py`, `src/step3_costs.py`, `src/lib/ledger.py`, `src/config.py`)

| Item | Assumption |
|---|---|
| Universe | long MGM + WYNN, short RRR + BYD, equal weight within each side, dollar-neutral |
| Size | $1M per side at signal weight 1; weight = z-score clipped to +-2 (so at most $2M per side and sleeve). The combined book adds the three sleeves, and its 10% volatility target multiplies every position by up to 5; days without a position count as zero, so after the COVID pause it restarted at the full 5x |
| Entry and exit | next session's open after the information is public (the first 1-minute bar after it when minute data exist); exits as in the sleeve table above |
| Commission / fees | 1 bp per side of each leg |
| Half-spread | averages of the whole session, measured from Databento trades and quotes: MGM 1.26 bp, WYNN 1.59 bp (20 sample days, 2018-2024); 3 bp assumed for RRR and BYD. In the first minute, when the strategy enters, the project's own liquidity study measured 7.6 (MGM), 12.8 (WYNN), 57.8 (RRR) and 32.9 bp (BYD) |
| Market impact | 0.7 x daily volatility (60-day) x sqrt(order size / 60-day average daily dollar volume), per side |
| Short borrow (stock-loan fee) | 0.5% a year on short notional, prorated by calendar days held |
| Dividends | received on long legs and paid on short legs at the ex-date; positions are marked at unadjusted closes |
| Stock that stops trading | if one stock stops trading while a trade is open (take-over, delisting), the backtest engine closes the whole trade at that stock's last close with the normal exit costs and prints a warning; `python -m src.reproduce` stops with an error instead, because a price file that is cut short looks the same; a trade still open when the price data of all stocks end is left out |
| Cost sensitivity | also reported with the spread doubled, with the impact coefficient at 1.0 and with the half-spreads of the liquidity study. The same study finds room for only $18,000 per side in 10% of the opening and closing auctions, and $411,000 in 10% of the first and last hour |
| Samples | development 2016 to 2024-12-31; holdout 2025-01-01 to 2026-09-30, run once and locked by code hashes (since the audit also by hashes of the data and the cached prices) |
| COVID rule | no trading from Nevada's casino-closure order (2020-03-17) until distancing limits and US travel restrictions were both lifted (2021-11-08); each date used only once it was public |
| Bot limits | gross exposure at most 4x base notional in paper mode (a trade that does not fit is refused for good); real-money orders are refused |

**Version 2** (intraday inventory research; `src/mft/costs.py`, `src/mft/backtest.py`, `src/bot/inventory.py`)

| Item | Assumption |
|---|---|
| Decisions | every 30 minutes, 10:00-15:30 ET (last step 12:30 on early-close days); the backtest fills at the close of the decision minute's bar, the bot's replay (`run_bot --inventory`) at its open; no fill if there is no bar within 5 minutes |
| Fees | 1 bp per fill |
| Half-spread | point-in-time by half hour of day, from the 2018-2024 sample days available before each date |
| Market impact | 0.7 x 20-day daily volatility x sqrt(dollars / trailing 5-session average daily dollar volume); all orders of a day in one stock and one direction count as one order, so a later order pays what it adds to the day's total |
| Short borrow, dividends | 0.5% a year; dividends booked as in version 1 |
| Default size | $100k per unit of decayed signal; per-stock hold cap 5% of the 5-day average hourly dollar volume x 6.5 hours; trade at most 5% of the hour's dollar volume per step; $800k gross cap |
| Signal decay | half-lives of 6 (A), 6 (B), 20 (C) and 3 (weekly) trading sessions |
| Weekly jet counts | 411 of the 630 signals; taken as known on the Monday after the week ends, which needs a live flight feed that matches the FAA. The official counts come out 31 to 61 days after the week ends, when a signal with a half-life of 3 sessions has all but faded; version 2 has not been run with those dates |
| Risk | event kill switch (e.g. take-over bids; closes only the stock concerned), stop at 2 daily sigmas, long and short sides within 5% of gross. The backtest, the live loop and the paper program use the stop, the bot's replay only with `--stops` |

**Not modelled**

- Short availability: shares are assumed always borrowable at 0.5% a year (no hard-to-borrow fees or recalls); the four names are liquid mid and large caps.
- Venue-specific fees and rebates beyond the flat 1 bp; exchange fee schedules differ, but net prices after fees should be similar.
- Taxes, interest on cash, and margin financing.
- Partial fills in version 1 (each fill is assumed complete at the modelled cost), and crowding by other traders.
- In version 2 an order of up to 5% of an hour's volume is filled in full at the close of one minute bar, which can be more
  than was traded in that minute.

## Run it on real data

The data cannot be published (licences, and the owner's rule that this repo is code only), so you assemble the inputs
yourself; every source is a public publisher or a paid vendor.

```
python -m src.reproduce --inputs      # lists the input files, which ones you already have, and how to build the missing ones
python -m src.reproduce               # the in-sample headline (2016 to 2024), net and gross of costs; downloads free Yahoo prices itself
```

The headline needs four small tables in `data/` (`model_data.csv`, `corporate_events.csv`, `half_spread.csv` and
`regime/regime_daily.csv`); the bot's replay needs a few more:

| File | What it is | How to build it | What you need |
|---|---|---|---|
| `data/model_data.csv` | the monthly master table: FAA aircraft counts at Las Vegas (OPSNET, TFMSC), NGCB Strip revenue, and the date each month became public | `python -m src.step0a_opsnet`, `step0c_tfmsc`, `step0d_strip_gaming`, `step0e_release_dates`, `step0i_events`, then `step0h_build_model_data` | the FAA OPSNET report PDFs (https://aspm.faa.gov/opsnet/sys/) and the FAA TFMSC Airport report (https://www.aspm.faa.gov/tfms/sys/Airport.asp, needs a free FAA ASPM account), saved in the project folder; the NGCB pages are downloaded by the scripts |
| `data/corporate_events.csv` | dated corporate events (for example the MGM take-private bid window) | `python -m src.step0i_events` | nothing |
| `data/half_spread.csv` | the measured half-spread of MGM and WYNN | `python -m src.step0g_databento` | **your own Databento key** (paid); or run `src.reproduce` with `--default-half-spreads` (3 bp for every name) |
| `data/ohlcv_daily.csv`, `data/corporate_actions.csv` | daily prices and dividends | `python -m src.step0f_market_data` | nothing (Yahoo Finance, no key) |
| `data/regime/regime_daily.csv` | the COVID-closure regime flags | `python -m src.step0s_alfred_first_release`, `step0s_extra_factors`, `step0q_harry_reid`, then `step0x_regime` | the sources named in those scripts |

Minute bars are optional and **need your own Databento key** (`DATABENTO_API_KEY` as an environment variable, or in a file
named `.env` containing `DATABENTO_API_KEY=db-<your key>`; `python -m pip install -r requirements-optional.txt`). With
minute bars the engine fills at the first 1-minute bar after the information is public; without them it falls back to
the daily open, exactly as the demo does. The project capped its Databento spend at $125. OpenSky flight lists (the
`step0n*` scripts) need a `credentials.json` with your own client id and secret. `.gitignore` hides `.env` and
`credentials*.json`; never commit a key.

Then, with the inputs in place:

```
python -m src.bot.run_bot --mode replay --start 2024-01-01 --end 2024-12-31    # the same replay and report as the demo, on real prices
python -m src.bot.run_bot --help                                               # paper mode (locked after 2024-12-31) and a live-mode stub that refuses by default
```

The out-of-sample section stays locked unless you set `RUN_HOLDOUT=1`; it exists to be run once, after all design is done.
While it is unlocked, `--variant` is refused, the program warns when code or data differ from the frozen run, and every such
run is added to `results/headline/holdout_looks.csv`.

## Hackathon checklist

| Item | Where it is |
|---|---|
| Quant note (PDF, at most 5 pages) | submitted on Devpost; the PDF is not stored here |
| Public repo with README and dependency file | this file, `requirements.txt`, `requirements-optional.txt` |
| One command that runs the project | `python -m src.bot.demo` (synthetic data, no inputs needed) and `python -m src.reproduce` (the real headline, after you build the inputs) |
| No API keys or licensed raw data committed | none are; keys live in your environment or in `.env` / `credentials.json`, which `.gitignore` hides |

## Repository map

```
src/config.py              paths, dates (development sample ends 2024-12-31), universe, the holdout lock
src/reproduce.py           the one-command headline reproduction on real data
src/bot/demo.py            the synthetic demo of this README (python -m src.bot.demo)
src/bot/                   the paper-trading bot: strategy.py (which trades are open, how many shares), paper_broker.py
                           (fills and costs), run_bot.py (replay / paper / live CLI), replay_report.py (HTML report, CSV ledger)
src/lib/                   the engine: engine.py (event-trade backtester), sleeves.py, signals.py, costs.py, metrics.py,
                           prices.py, free_prices.py, calendar.py, overfit.py (deflated Sharpe, PBO), sweep.py, ledger.py,
                           rolling.py, plots.py, bt_crosscheck.py (backtrader cross-check of the engine's
                           P&L arithmetic; trade dates and hedge sizes come from the engine and are tested separately)
src/step0*.py              data pipeline, one script per source (FAA, NGCB, prices, ADS-B, OpenSky, SEC, regime, ...)
src/step1_event_study.py   the gate: does the market react to NGCB revenue releases?
src/step2_sleeves.py ...   Steps 2 to 4: sleeves gross, costs, metrics and combination
src/step5_*.py, step7_*.py correlation sweep (GPU optional) and the trained model (ridge, elastic net, logistic, gradient boosting)
src/conf_c1..c5_*.py       confidence pack: nowcast, placebo, permutation, consistency grid, power analysis
src/step3a_*.py, step3b_*  liquidity and capacity study (order books, FINRA off-exchange volume)
src/risk_diagnostics.py    risk numbers (betas, correlations, stress scenarios)
src/webull_sanity.py       read-only Webull account / quote check (needs your own Webull OpenAPI keys and
                           python -m pip install webull-openapi-python-sdk)
src/_memguard.py           importing `src` caps a Python process at 4 GB on Windows (MEMGUARD_GB / MEMGUARD_OFF=1 change it)
src/ml/                    Python reference trainer and the tools that compare it with the C++ trainer
cpp/ml_trainer/            C++17 trainer (OpenMP) with build scripts (after a pull: bash cpp/ml_trainer/build.sh)
src/cme/, cpp/cme_engine/  the CME futures project: data, engine, AI traders, locked test, paper account
tests/                     the test suite; tests that need the private data are skipped or fail without it
requirements.txt           pinned core dependencies;  requirements-optional.txt: Databento, GPU, backtrader, Webull SDK
```

Also in `src/`: `check_secrets.py`, `check_citations.py`, `check_links.py` and `build_note.py` are maintenance scripts
that read the project's unpublished `docs/` and result files, so they only work in the full local project. Comments
inside the code sometimes mention `docs/` or `notes/` files; those folders (the decision log, the analysis plan and the
documentation pages) are kept out of this code-only repository.

## CME futures: AI traders against classic strategies

A second project in this repository, independent of the jets: `src/cme/` and the C++20 engine `cpp/cme_engine/`. It trades 43
CME futures (stock indices, interest rates, currencies, metals, energy, grains, livestock) on real daily prices since 1980,
tests 86 textbook strategies (83 different ideas), lets AI traders that learn only from the past compete with them, and keeps a paper account.
No broker is connected.

```
python -m src.cme demo                 # made-up prices, no data needed: classic rules, look-ahead test, a small tournament (1 minute)
python -m src.cme data fetch           # real prices: two public data sets, about 1 GB
python -m src.cme data build           # -> one clean panel up to 2018
python -m src.cme zoo                  # the classic strategies
python -m src.cme league               # train the AI traders year by year on past data only
python -m src.cme arena                # duels, Elo, title fights, the council, stress tests
python -m src.cme holdout show         # what happened in the locked years
python -m src.cme paper step           # paper account: today's orders, written down before the close is known
```

The engine is built on first use (g++ with C++20). Its README holds every trading rule in enough detail to rebuild it, and
`src/cme/reference.py` is exactly that: a second version, written from the text alone, that must agree to the last contract.

### Result

Net Sharpe ratio after fees, spreads and rolls, at 10% target volatility:

| Trader | 1990-2018, used for the design | **Jan 2019 - Mar 2024, locked** | Apr 2024 - Sep 2025, locked | Sep 2025 - Dec 2026, locked, 11 markets | all 2,006 locked days |
|---|---|---|---|---|---|
| **Council** (the champion): nine traders that learn and the classic mix, equal weight | 1.39 | **1.00** | 0.11 | 0.21 | **0.70** |
| `mlp`, small neural network | 1.35 | 1.25 | 0.20 | 0.13 | 0.86 |
| `linear`, textbook weights, learns only each market's season | 1.41 | 0.96 | 0.22 | 0.67 | 0.77 |
| `lstm`, network with memory | 1.33 | 0.97 | 0.47 | 0.12 | 0.73 |
| `human_mix`, seven classic ideas in equal parts | 1.27 | 0.81 | 0.14 | 0.19 | 0.58 |
| `human_trend`, plain trend following | 0.76 | 0.77 | -0.10 | 0.43 | 0.56 |
| `human_long`, always long at equal risk | 0.67 | 0.50 | 0.33 | 0.43 | 0.46 |

* **The one test that counts was passed.** Champion, period and pass mark were fixed first; then the years 2019 to March 2024
  were opened once: Sharpe 1.00, 95% range 0.14 to 1.90. Without any edge such a result has a chance of 1.3%. With doubled
  costs it is 0.88, traded one day later 0.96.
* **The newest data are weak.** 0.11 and 0.21 since April 2024: too short to decide anything, and no reason to celebrate. Most
  of the profit since 2019 came in 2019, 2020 and 2025; 2023 and 2026 lost a little. Over all locked days the champion made 7.2% a
  year at 10.2% volatility, with a worst loss of 21% from the peak. The Sharpe ratio of 0.70 has an error of +-0.69: expect far
  less than the 1.39 of the design years.
* **AI against the classics: ahead, not proven.** The council beat the classic mix by 0.20 in 2019-2024 (95% range -0.00 to
  +0.39) and by nothing since. Its daily profit moves almost one to one with the mix (correlation 0.98). In 30 yearly title
  fights (1994-2023) nobody took the title from the classic mix once luck is allowed for. That `mlp` came out best is known only
  now, so it is no reason to pick it.
* **Size of the account.** Contracts are large: one gold contract is worth $375,000 now. Whole contracts follow the strategy with a
  daily correlation of 0.83 in an account of $1 million, 0.91 with $2 million and 0.98 with $5 million (11 markets, September 2025 to
  December 2026), so the paper account starts with $5 million of play money. With the micro contracts for stock indices, metals and
  oil it is 0.98 with $1 million, 0.93 with $250,000 and 0.76 with $100,000.
* **Classic strategies.** The 86 textbook rules hold 83 different ideas: three are the exact opposite of three others. Of the 86, 31 stand out from luck in 1985-2018 after costs. Best: the mix of seven ideas
  (1.21) and trend rules that look back about a year (0.87 to 1.05). In 2019-2024 trend held up (family average 0.40) and carry
  did not (-0.18). Buying what just fell, value and pairs lose money after costs in 1985-2018 and in 2019-2024. The classic rules were
  looked at on the locked years only after the contest was over.

### The same AI on 36 markets it had never seen

`src/cme/world.py` holds 36 futures outside CME: European, Canadian and Japanese bonds, 14 foreign stock indices, Brent, gasoil, sugar, cocoa, coffee,
cotton, canola, wheat. Rules, traders and settings were taken over unchanged. Plan, champion and pass mark were committed first; then January 2019
to March 2024 was opened once (`src/cme/world_holdout.py`).

| Net Sharpe ratio | 1990-2018 | **Jan 2019 - Mar 2024, locked** |
|---|---|---|
| **Council** (the champion) | 1.13 | **1.43** (95% range 0.39 to 2.48) |
| `mlp` | 0.96 | 1.53 |
| `human_mix`, seven classic ideas | 1.03 | 1.27 |
| `human_trend` | 0.80 | 0.88 |
| `human_long`, always long | 0.91 | 1.08 |

* **Passed.** Without any edge such a result has a chance of 0.5%. With doubled costs 1.31, traded a day later 1.35.
* **It hangs on few markets.** Farm and soft commodities earned most of it: without cocoa, which tripled in 2023-24, the Sharpe ratio is 1.15, without all soft
  commodities 0.99, without all farm products 0.59. Foreign bonds, the best part of the design years, earned nothing (0.09).
* **New markets, not new years.** The CME result of the same years was known. What the foreign markets earned beyond it is 8.4% a year at t 1.9: likely, not
  proven. Half of the money in each gives 1.37 against 0.98 for CME alone; the difference of 0.39 has a range from -0.12 to +0.92.
* **One council for all 79 markets** reaches 1.59 in 1990-2018 against 1.39 on CME alone (`src/cme/wide.py`). The gain comes from having more markets, not from better forecasts.

### Options, hedges, spreads and margin

* **Options** (`cme_engine options`, `src/cme/option_data.py`): covered calls, sold puts, collars, condors, calendars, straddles with and without delta hedge, on real
  end-of-day bids and offers of SPY, QQQ and IWM, 2008 to 2018. Holding the S&P 500 had a Sharpe ratio of 0.43. Covered calls had 0.37 to 0.49, sold puts of a month or more 0.35 to 0.47,
  0.77 when sold every week and 0.18 to 0.30 when sold only on chosen days: mostly the same risk in another form. Bought volatility (-0.5 to -1.4), calendars and protective puts cost money. The simulator agrees with the published
  Cboe strategies (correlation 0.96 for sold puts, 0.97 for covered calls). The chains were cleaned and the simulator repaired after these
  numbers were written down: 16 of 174 rules moved by 0.10 or more, no conclusion changed.
* **Between markets** (`cme_engine rules` on the wider panel of `src/cme/cross_data.py`): 67 rules, 1990 to 2018: hedged stock and bond mixes, recession switches, crack, crush and curve spreads, boom and bust, flows at the month's end,
  auctions, Fed days. Best is the classic mix with its stock risk hedged away (1.01); nine rules stand out from luck. Most spreads and all rules that fade a move lose after costs.
* **Margin** (`src/cme/margin_account.py`): what borrowing does, with interest, margin calls and forced sales. S&P 500 on a broker's loan 1990-2018: 6.3% a year above bills with a worst
  loss of 60% at one times the capital, 7.3% with 98% at three times. Futures, half trend and half carry (two ideas, 7.9% volatility; not the mix of seven ideas): 7.2%
  with 18%, at twice the risk 14.2% with 34%.
  Borrowing against stocks beyond twice the capital never paid.

### The research lab: 18 topics, 2,645 tries, one book

`src/cme/alpha/` holds one file per topic: what the idea is, who should lose the money and why, the lists of variants (the first one of a topic was written before its results), and what came out, also when nothing did.
All of it uses the years up to 2018 only. Every candidate was rebuilt and attacked by somebody else than its author; what the attack found stands next to the verdict in `src/cme/alpha_book.py`.

```
python -m src.cme.alpha.vix            # one topic: its table and the verdict
python -m src.cme.alpha_book collect   # every variant of every topic, also at double cost and one day later
python -m src.cme.alpha_book choose    # who gets into the book and why
```

Net Sharpe ratio at 10% planned volatility; t = what is left after stocks, bonds, trend, carry and put selling; luck = the chance that the best of 2,645 useless tries
would look as good (a small number is good):

| Candidate | since | Sharpe | t | luck | double cost | a day later | what can go wrong |
|---|---|---|---|---|---|---|---|
| `vix.fair_rich`: VIX futures against a fitted fair value | 2007 | 1.46 | 4.7 | 0.02 | 1.23 | 1.40 | volatility doubling in a day: up to 93% of the capital |
| `macro.macro_book_all_slow`: 42 ideas in which one market speaks about another, in equal parts, held for a month | 1990 | 1.13 | 4.4 | 0.01 | 0.98 | 1.10 | the auditor's own version has 0.86 |
| `curves.world_plan_2`: spreads between delivery months of 48 futures, planned 60 sessions ahead | 1995 | 0.94 | 4.2 | 0.10 | 0.75 | 0.81 | little before 2005; 0.38 without the five best markets |
| `vix.straddle_SPY`: the fair value again, with hedged three-month straddles on SPY | 2008 | 1.14 | 3.8 | 0.07 | 0.60 | 0.93 | half of it is gone at double cost |
| `option_flow.book_sized`: `calm_sized`, the days around expiry, and flow climaxes in equal parts | 2008 | 1.24 | 3.6 | 0.27 | 0.68 | 0.24 | most of it is gone one day later |
| `tax_selling.us_mlp_all`: pipeline partnerships bought after the December tax sales | 1993 | 0.79 | 3.5 | 0.34 | 0.53 | 0.80 | only funds that still exist, only for a small account |
| `discounts.january_all`: closed-end bond funds from mid-December to the end of January | 2000 | 1.38 | 3.2 | 0.99 | 1.29 | 1.38 | borrows 2.5 to 4.6 times the capital; a fall like 2008 takes all of it |
| `countries.bonds_stocks_world_63`: stocks follow bonds and the other way round, in five countries | 1990 | 0.57 | 3.2 | 0.50 | 0.45 | 0.53 | a day like October 1987 costs a third to a half of the capital |
| `boom_bust.vix_premium`: VIX futures against a forecast of the VIX | 2008 | 0.98 | 3.0 | 1.00 | 0.70 | 1.13 | a night like February 2018 costs about a third, at the worst size all |
| `option_volatility.book`: hedged calls sold, and VIX futures against forward volatility | 2008 | 1.06 | 3.0 | 0.98 | 0.73 | 0.91 | volatility doubling costs up to half of the capital |
| `option_flow.calm_sized`: hedged one-week straddles sold in calm markets | 2008 | 1.13 | 3.0 | 0.98 | 0.41 | 0.90 | a fall of 10% overnight on the worst evening costs more than the capital |
| `vix.rich_funds`: the fair value again, with VIX funds | 2011 | 1.12 | 2.9 | 0.94 | 0.59 | 1.03 | hangs on the fee for borrowed shares |
| `vix.p_near_limit`: the near VIX future against the VIX expected at its expiry, with a limit | 2007 | 0.70 | 2.7 | 0.72 | 0.49 | 0.64 | ten days earned 68% of the profit |

* **Nothing new was found** in hourly prices (one round trip costs more than the effects), fund flows, margin credit, relative value, AI learners beside the council, and the ideas about flows.
  Two rules that sell index options, and a machine that writes its own formulas, pass the numbers of the book but were left out: what they earn is known already (hedged put selling, the classic mix).
* **Only the first two stand out** once all 2,645 tries are counted (5% level). The other eleven passed the entry rules that were fixed before, but each alone could be luck.
* **The book** gives every family of similar members the same risk; no weight is fitted. 1990 to 2018: Sharpe ratio 1.73, 13.8% a year at 8.0% volatility, worst loss 13%; 1.26 at double cost, 1.65 a day later;
  0.8 in the nineties, when only four members existed. Without the sellers of insurance it is 1.60.
* **These numbers are too good, because the members were chosen on the same years.** The same rules, applied at the end of every year to all variants with what was known then, give 1.77 for 2001 to 2018 instead of
  2.21. That is not clean either: the ideas themselves were found by looking at the whole history.
* **Two warnings from tests on worlds without any edge.** Luck tests are far too kind to whoever sells insurance: the best of many useless sellers looks "significant" in 60 to 80% of such worlds, because the
  rare crash has not come yet. And 1,500 useless variants would still have put about ten members into a book that looks good on the years it was chosen on.
* **The test** of this book on 2019 to March 2024 is prepared, committed and has **not been run**. Expected is half of what the years up to 2018 show, so about 0.9.

### Option traders: a contest that waits

Nine traders in C++ (`cpp/cme_engine/src/opt_traders.cpp`) learn which option structure to buy or sell, among them a model of market states, a network, a forest and a policy that learns from its own deals.
They were written and audited in made-up worlds only. Plan, champion and pass mark are committed in `src/cme/option_contest.py`; the run on real prices of 2008 to 2018 has **not been started**. In made-up worlds a model of
market states loses 28% in a month like October 2008, so a good Sharpe ratio alone would not make it safe.

### Why these numbers can be trusted more than usual, and where not

* **Locked years.** The AI traders were designed on data up to 2012, the engine and the classic rules on data up to 2018. The
  plan, the champion and the pass mark were committed before any strategy result after 2018 was computed. `src/cme/holdout.py`
  writes every look into a log and refuses a second one without a reason. Not perfect: results of 2013-2018 for the classic
  rules and for six AI traders had been seen before the plan was final (the rule that makes the council the champion was
  older). All locked days are used up now, on CME and on the 36 markets outside it; only days after 10 December 2026 can be a fresh test.
* **Look-ahead tests.** The future is replaced by junk; no earlier forecast or profit may change by a single bit. This is run for all rules and all traders.
* **Data.** Three errors in the public data would have made every back-test wrong (closes of the wrong day, spreads between
  contracts read from different moments, rolls booked as profit). They are measured by `python -m src.cme data audit` and repaired in `src/cme/data.py`.
* **Luck.** In the design years the p-values allow for all tries (86 rules, 600 attempts in the AI contest). The locked test had
  one trader and one period, so there was nothing to choose from. It is not a sharp test, though: a trader whose true Sharpe ratio
  is 0.7 passes it in half of all cases, one without any edge in about 6%.
* **Not solved.** Dead contracts are missing from the list, spreads before 2005 are an assumption, lean hogs and live cattle are far
  contracts until spring 2015 (June or July, August or October) at the spread of near ones, closing prices of one date
  come from different hours, and carry data get thin in the last years. A back-test is not money.

## Data sources and licences

Every dataset comes from a public publisher or a paid vendor, and several forbid redistribution, which is why no data
is published here. In short: FAA (OPSNET, TFMSC, aircraft registry) and TSA are U.S. Government works; Nevada Gaming
Control Board and DICJ figures are public facts; New Jersey DGE data may be copied; SEC filings are public information;
OurAirports is public domain; FRED series carry their own labels; Yahoo Finance, FINRA, OpenSky, LVCVA, Clark County and
the American Gaming Association restrict copying; Databento is licensed exchange data.

Required credit lines: "Contains information from adsb.lol aircraft tracking data, which is made available here under
the Open Database License (ODbL)." OpenSky: Schaefer, Strohmeier, Lenders, Martinovic and Wilhelm, "Bringing up
OpenSky: A large-scale ADS-B sensor network for research", IPSN 2014, https://doi.org/10.1109/IPSN.2014.6846743 .
The licence of this repository's own code is the `LICENSE` file if one is present (without one, all rights are reserved
by default).
