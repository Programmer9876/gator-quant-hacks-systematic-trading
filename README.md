# Private jets over Las Vegas and casino stocks

A pre-registered, look-ahead-audited backtest and paper-trading bot for the Gator Quant Hacks 2026 hackathon.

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
It takes about one minute (Python 3.13; developed on Windows 11, other systems untested).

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

The same bot on real 2024 data: version 1 (left) and the intraday inventory version (right) - both net of all trading costs:

| v1 replay, 2024 | v2 inventory replay, 2024 |
|---|---|
| ![v1 replay](screenshots/v1_replay_2024.png) | ![v2 inventory replay](screenshots/v2_inventory_replay_2024.png) |

## All the code in this repository

- `src/` - data builders (`step0*`), backtests and statistics (`step1`-`step8`, `src/lib/`), the bot (`src/bot/`), the intraday
  inventory version (`src/mft/`: data, point-in-time costs, events, kill switch, walk-forward backtest, MFT scorecard) and the
  live loop (`src/live/`: broker, executor, dashboard; paper trading only). GPU robustness tools: `src/lib/robust_gpu.py`.
- `cpp/ml_trainer/` - the C++17 trainer and the `inventory` kernel (bit-for-bit with the Python versions).
- `tests/` - the project's test suite (`python -m pytest`); many tests need the local data, which is not published.
- `sandbox/` - research scripts for the post-holdout studies (decay sweeps, sizing search, 1:1 bracket test, 1-second data checks).

```
python -m src.bot.run_bot --mode replay --inventory --start 2024-01-01 --end 2024-12-31 --check-cpp   # v2 replay (needs minute data)
python -m src.mft.walkforward --grid --workers 4      # v2 threshold grid + walk-forward selection on 2018-2024
python -m pytest tests/test_mft_inventory.py -q       # one of the tests that runs without data
```

## What the real strategy is

Each month three **pre-registered sleeves** trade the same basket, dollar-neutral: long MGM and WYNN (equal weight),
short RRR and BYD (equal weight), $1M per side at weight 1.

| Sleeve | Signal | Entry | Exit |
|---|---|---|---|
| **A "crowd"** | Las Vegas private-jet traffic growth minus national traffic growth (FAA OPSNET), as an expanding z-score; weight = z clipped to +-2 | the open after the OPSNET release (known after 17:00) | the close of the session after the Nevada Gaming Control Board (NGCB) revenue release |
| **B "whales"** | long-range jets only (FAA TFMSC) minus the national control, same z-score | the open of the first session of the next month (TFMSC "live" figure) | as A |
| **C "hold-luck reversal"** | casino "hold" luck from the NGCB release, contrarian: z below -1 long, above +1 short | the open after the NGCB release | 20 sessions later |

The z-scores need 12 months of history and use only information that was public at the time; a COVID regime mask
switches the sleeves off while Nevada casinos and air travel were restricted. Costs are part of the model, not an afterthought: 1 bp commission, a
half-spread (measured with Databento quotes for MGM and WYNN, 3 bp otherwise), square-root market impact
`0.7 x sigma x sqrt(size / average daily dollar volume)`, and 0.5% a year borrow on short legs. The pieces:
`src/lib/sleeves.py` (signals to trades), `src/lib/engine.py` (event-trade backtester), `src/lib/costs.py`,
`src/lib/metrics.py`, `src/lib/ledger.py` (whole-share ledger), `src/bot/` (strategy, paper broker, replay and report).
A trained-model variant (ridge, elastic net, logistic, gradient boosting) lives in `src/step7_*.py`, `src/ml/` and
`cpp/ml_trainer/` (a C++17 trainer compared bit-for-bit with the Python one).

## Results, honestly

Version 1 (the three pre-registered sleeves, $1M per side, next-open entry), net Sharpe after all trading costs:

| | Development 2016-2024 (used for design) | Holdout 2025-01 to 2026-09 (run once, after all training) |
|---|---|---|
| A "crowd" | **+0.30** (72 trades; +0.67 before costs) | -0.59 (14 trades) |
| B "whales" | -0.36 (72 trades) | +0.22 (21 trades; the gain comes from one trade entered in December 2024) |
| C "hold-luck reversal" | -0.09 (33 trades) | -0.93 (7 trades) |
| Combined book | +0.29 | **-0.64** (42 trades); -0.19 without the 8 trades that overlap the MGM take-private bid |

- **No statistically significant edge.** Even sleeve A's in-sample +0.30 is not significant once the 41 variants that were
  tried are accounted for (deflated Sharpe probability 0.12), and every one of the 12 size and entry variants of the
  combined book loses in the holdout (Sharpe -0.41 to -0.76).
- **The holdout loss is mainly the MGM take-private bid**, which moved MGM's price for reasons that have nothing to do
  with jets (the bid window is flagged in the data; results are reported with and without it).
- **Trading costs are the biggest lesson.** A round trip costs about 57-72 bp, of which 43-55 bp is market impact, so
  costs take most of a small edge (the demo's cost chart shows the same thing).
- **Executing at the open.** The information is public only after the close or at the open, so a realistic entry is
  the next session's open, after the first reaction has already happened; filling at a price you could not have traded
  would flatter every result, so the engine never does it (and checks every fill against its information time).
- **Follow-up after the holdout** (research code, not in this repository): an intraday version that trades in quiet hours,
  sizes each stock as a share of its moving-average volume and is judged on a seven-metric scorecard (expectancy after
  costs, profit factor, win rate and payoff, hold time, drawdown depth and length, cost share, skew). Walk-forward
  out-of-sample 2019-2024: net Sharpe -0.13; 2025-26: -0.38. None of 693 size settings pays after costs (smaller loses
  less), and a 1:1 bracket with calibrated probabilities finds the signal barely better than a coin flip (AUC about 0.52).
  The limit is the signal, not execution or sizing.

## Specs and assumptions

**Version 1** (the pre-registered strategy; `src/lib/costs.py`, `src/step3_costs.py`, `src/lib/ledger.py`, `src/config.py`)

| Item | Assumption |
|---|---|
| Universe | long MGM + WYNN, short RRR + BYD, equal weight within each side, dollar-neutral |
| Size | $1M per side at signal weight 1; weight = z-score clipped to +-2 (so at most $2M per side) |
| Entry and exit | next session's open after the information is public (the first 1-minute bar after it when minute data exist); exits as in the sleeve table above |
| Commission / fees | 1 bp per side of each leg |
| Half-spread | measured from Databento trades and quotes: MGM 1.26 bp, WYNN 1.59 bp (20 sample days, 2018-2024); 3 bp assumed for RRR and BYD |
| Market impact | 0.7 x daily volatility (60-day) x sqrt(order size / 60-day average daily dollar volume), per side |
| Short borrow (stock-loan fee) | 0.5% a year on short notional, prorated by calendar days held |
| Dividends | received on long legs and paid on short legs at the ex-date; positions are marked at unadjusted closes |
| Cost sensitivity | also reported with the spread doubled and the impact coefficient at 1.0 |
| Samples | development 2016 to 2024-12-31; holdout 2025-01-01 to 2026-09-30, run once and locked by code hashes |
| COVID rule | no trading from Nevada's casino-closure order (2020-03-17) until distancing limits and US travel restrictions were both lifted (2021-11-08); each date used only once it was public |
| Bot limits | gross exposure at most 4x base notional in paper mode; real-money orders are refused |

**Version 2** (intraday inventory research; `src/mft/costs.py`, `src/mft/backtest.py`, `src/bot/inventory.py`)

| Item | Assumption |
|---|---|
| Decisions | every 30 minutes, 10:00-15:30 ET (last step 12:30 on early-close days); fill at the close of the decision minute's bar, no fill if there is no bar within 5 minutes |
| Fees | 1 bp per fill |
| Half-spread | point-in-time by half hour of day, from the 2018-2024 sample days available before each date |
| Market impact | 0.7 x 20-day daily volatility x sqrt(order dollars / trailing 5-session average hourly dollar volume) |
| Short borrow, dividends | 0.5% a year; dividends booked as in version 1 |
| Default size | $100k per unit of decayed signal; per-stock hold cap 5% of the 5-day average hourly dollar volume x 6.5 hours; trade at most 5% of the hour's dollar volume per step; $800k gross cap |
| Signal decay | half-lives of 6 (A), 6 (B), 20 (C) and 3 (weekly) trading sessions |
| Risk | event kill switch (e.g. take-over bids), stop at 2 sigma, long and short sides within 5% of gross |

**Not modelled**

- Short availability: shares are assumed always borrowable at 0.5% a year (no hard-to-borrow fees or recalls); the four names are liquid mid and large caps.
- Venue-specific fees and rebates beyond the flat 1 bp; exchange fee schedules differ, but net prices after fees should be similar.
- Taxes, interest on cash, and margin financing.
- Partial fills in version 1 (each fill is assumed complete at the modelled cost), and crowding by other traders.

## Run it on real data

The data cannot be published (licences, and the owner's rule that this repo is code only), so you assemble the inputs
yourself; every source is a public publisher or a paid vendor.

```
python -m src.reproduce --inputs      # lists the input files, which ones you already have, and how to build the missing ones
python -m src.reproduce               # the in-sample headline (2016 to 2024), net and gross of costs; downloads free Yahoo prices itself
```

The headline needs three small tables in `data/`; the bot's replay needs a few more:

| File | What it is | How to build it | What you need |
|---|---|---|---|
| `data/model_data.csv` | the monthly master table: FAA aircraft counts at Las Vegas (OPSNET, TFMSC), NGCB Strip revenue, and the date each month became public | `python -m src.step0a_opsnet`, `step0c_tfmsc`, `step0d_strip_gaming`, `step0e_release_dates`, `step0i_events`, then `step0h_build_model_data` | the FAA OPSNET report PDFs (https://aspm.faa.gov/opsnet/sys/) and the FAA TFMSC Airport report (https://www.aspm.faa.gov/tfms/sys/Airport.asp, needs a free FAA ASPM account), saved in the project folder; the NGCB pages are downloaded by the scripts |
| `data/corporate_events.csv` | dated corporate events (for example the MGM take-private bid window) | `python -m src.step0i_events` | nothing |
| `data/half_spread.csv` | the measured half-spread of MGM and WYNN | `python -m src.step0g_databento` | **your own Databento key** (paid); or run `src.reproduce` with `--default-half-spreads` (3 bp for every name) |
| `data/ohlcv_daily.csv`, `data/corporate_actions.csv` | daily prices and dividends | `python -m src.step0f_market_data` | nothing (Yahoo Finance, no key) |
| `data/regime/regime_daily.csv` | the COVID-closure regime flags | `python -m src.step0x_regime` | the sources named in that script |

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
                           rolling.py, plots.py, bt_crosscheck.py (independent backtrader cross-check)
src/step0*.py              data pipeline, one script per source (FAA, NGCB, prices, ADS-B, OpenSky, SEC, regime, ...)
src/step1_event_study.py   the gate: does the market react to NGCB revenue releases?
src/step2_sleeves.py ...   Steps 2 to 4: sleeves gross, costs, metrics and combination
src/step5_*.py, step7_*.py correlation sweep (GPU optional) and the trained model (ridge, elastic net, logistic, gradient boosting)
src/conf_c1..c5_*.py       confidence pack: nowcast, placebo, permutation, consistency grid, power analysis
src/step3a_*.py, step3b_*  liquidity and capacity study (order books, FINRA off-exchange volume)
src/risk_diagnostics.py    risk numbers (betas, correlations, stress scenarios)
src/webull_sanity.py       read-only Webull account / quote check (needs your own Webull OpenAPI keys)
src/_memguard.py           importing `src` caps a Python process at 4 GB on Windows (MEMGUARD_GB / MEMGUARD_OFF=1 change it)
src/ml/                    Python reference trainer and the tools that compare it with the C++ trainer
cpp/ml_trainer/            C++17 trainer (OpenMP) with build scripts
requirements.txt           pinned core dependencies;  requirements-optional.txt: Databento, GPU, backtrader, Webull SDK
```

Also in `src/`: `check_secrets.py`, `check_citations.py`, `check_links.py` and `build_note.py` are maintenance scripts
that read the project's unpublished `docs/` and result files, so they only work in the full local project. Comments
inside the code sometimes mention `docs/`, `notes/` or `tests/` files; those folders (the decision log, the analysis
plan, the documentation pages and the test suite) are kept out of this code-only repository.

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
