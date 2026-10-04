# Private jets over Las Vegas and casino stocks

A pre-registered, look-ahead-audited backtest for the Gator Quant Hacks 2026 hackathon.

**Hypothesis, in one sentence.** Abnormal private-jet traffic into Las Vegas, which the FAA publishes before Nevada
reports casino revenue, predicts the revenue surprise of the Strip casinos, so a dollar-neutral position (long MGM and
WYNN, short the locals-casino hedge RRR and BYD) opened when the FAA data come out earns a positive return after costs.

The hypothesis, the three trading sleeves (A "crowd", B "whales", C "hold-luck reversal"), the timing rules and the
ground rules were written down before any result existed: [HANDOFF.md](HANDOFF.md), [notes/ANALYSIS_PLAN.md](notes/ANALYSIS_PLAN.md)
and the decision log [docs/DECISIONS.md](docs/DECISIONS.md) (D1 to D50). Development data end on 2024-12-31; the
2025-01 to 2026-09 holdout is run once, after all training (decision D44).

| Hackathon checklist item | Where it is |
|---|---|
| 1 Quant note (PDF, at most 5 pages) | submitted on Devpost (the PDF is not stored here); its sources and the builder are in `docs/quant_note/` and `src/build_note.py` |
| 7 Public repo with README and dependency file | this file, [requirements.txt](requirements.txt), [requirements-optional.txt](requirements-optional.txt) |
| 8 One command reproduces the headline numbers | `python -m src.reproduce` (section 2) |
| 9 No API keys or licensed raw data committed | section 1; `python -m src.check_secrets` is the gate that checks it |

## 1. What is in this repository, and what is not

This repository is **code and documentation text only** (owner decisions D49 and D50). It holds the backtest engine,
the three pre-registered sleeves, the data pipeline, the trained-model code (Python and C++), the paper-trading bot,
the tests and the documentation. It does **not** hold:

- any data file (`.csv`, `.parquet`, `.xls`, `.zip`), any result table or picture, any PDF: every dataset comes from a
  public publisher or a paid vendor, and several of them forbid redistribution ([docs/data_licensing.md](docs/data_licensing.md));
- Databento market data, in any form, including row-level extracts (decision D45);
- API keys or credentials (they live in your environment or in two files that `.gitignore` hides, section 4);
- the organisers' starter code, build outputs, scratch folders.

So **you assemble the inputs yourself** (section 3). That costs a few steps, but nothing here needs a key to run the
headline, and every source is named, linked and licensed in [docs/data_licensing.md](docs/data_licensing.md).

Developed and tested on Windows 11 with Python 3.13.3. Other systems should work (the code uses `pathlib` and plain
pandas) but are untested.

## 2. Reproduce the headline numbers (one command)

```
python -m pip install -r requirements.txt
python -m src.reproduce --inputs      # lists the input files, which ones you already have, and how to build the missing ones
python -m src.reproduce               # the headline (needs the inputs of section 3; downloads the free Yahoo prices itself)
```

What it does, using exactly the code of Steps 2 to 4 of the project (no copy of the logic):

- builds the trade lists of the **primary spec**: Sleeve A, Sleeve B live and Sleeve C 20-day, plus the combined book
  (equal average of the sleeves, volatility-targeted to 10% with a 60-day lagged volatility);
- downloads free **daily prices** of MGM, WYNN, RRR and BYD from Yahoo Finance (through `yfinance`, cached in
  `data/public_prices/`, never committed) and fills every order at the **next session's open** after the information
  is public;
- applies the cost model (1 bp fee + measured half-spread + square-root impact + 0.5% a year borrow) and shows every number
  **net and gross** of costs;
- uses prices up to 2024-12-31 only (the in-sample period 2016 to 2024). The out-of-sample section (holdout 2025-01 to
  2026-09) is computed **only** with `RUN_HOLDOUT=1`, once, after all training (D44).

Outputs, in `results/headline/`: `headline.json` and `headline.csv` (Sharpe, maximum drawdown, turnover with its formula,
number of trades, hit rate, mean trade, t-statistic, for each sleeve and the combined book, net and gross),
`equity_*.png` (growth of $1 and drawdown), `trades_<sleeve>.csv`, `daily_<sleeve>.csv`, `daily_combined.csv` and
`run_info.json` (versions, timings, price checks). The same data give the same bytes in `headline.json`.

Runtime: under a minute on a laptop. In a fresh copy of this repository, with the inputs in place, the computation took
14 seconds and the one-time download of the four Yahoo price histories a few seconds more (test of 2026-10-03; the
docstring of `src/reproduce.py` allows 1 to 3 minutes for slower machines).

Other options: `--check` compares the run with the numbers printed in the quant note (`docs/quant_note/expected_numbers.json`,
PASS or DIFF with stated tolerances; Yahoo can revise old prices, which moves numbers in the last digits);
`--refresh` downloads the prices again; `--default-half-spreads` runs without the Databento file (3 bp for every name;
the numbers then differ from the note); `--variant NAME` runs the same three sleeves with a Step-2 variant such as the
COVID regime rules; `--out DIR` changes the output folder.

## 3. The input data

The headline needs three small tables in `data/` (about 90 KB together) besides the Yahoo prices. They are not in the
repository, so the command stops with exit code 2 and prints what is missing and how to build it.

| File | What it is | How to build it | What you need |
|---|---|---|---|
| `data/model_data.csv` | the monthly master table: FAA aircraft counts at Las Vegas (OPSNET, TFMSC), Nevada Gaming Control Board Strip revenue, and the date each month became public | `python -m src.step0a_opsnet`, `step0c_tfmsc`, `step0d_strip_gaming`, `step0e_release_dates`, `step0i_events`, then `step0h_build_model_data` | the FAA OPSNET reports `OPSNET Report.pdf` and `OPSNET Report all planes.pdf` (https://aspm.faa.gov/opsnet/sys/) and the FAA TFMSC Airport report `TFMSC-Report-98189.xls` (https://www.aspm.faa.gov/tfms/sys/Airport.asp, needs a free FAA ASPM account; manual steps in [docs/data/tfmsc_manual_download.md](docs/data/tfmsc_manual_download.md)), saved in the project folder; the NGCB pages are downloaded by the scripts |
| `data/corporate_events.csv` | dated corporate events (for example the MGM take-private bid window); only flags overlapping trades | `python -m src.step0i_events` | nothing (the events are written in the script) |
| `data/half_spread.csv` | the measured half-spread of MGM and WYNN (median over 20 random days) | `python -m src.step0g_databento` | a Databento key (section 4); or use `--default-half-spreads` |

Column-by-column descriptions of every table are in [docs/data/](docs/data/) and the source of every number is in
[docs/SOURCES.md](docs/SOURCES.md). The FAA files are the one real blocker: without them `data/model_data.csv`
cannot be rebuilt. The later steps (event study, correlation sweep, costs, model) need more tables; each `src/step*.py`
file says in its first lines what it reads, what it writes and how to run it.

## 4. Optional data that needs your own keys (never committed)

| You want | Set up | Used by |
|---|---|---|
| Databento minute bars, quotes and order books (paid; the project capped its spend at $125) | environment variable `DATABENTO_API_KEY`, or a file named `.env` in the project folder with the line `DATABENTO_API_KEY=db-<your key>`; install `requirements-optional.txt` | `src/step0g_databento.py`, `src/step3a_liquidity_pull.py` |
| OpenSky Network flight lists (non-profit research use; limited API credits a day) | a file named `credentials.json` in the project folder: `{"clientId": "<your client id>", "clientSecret": "<your client secret>"}` | `src/step0n_opensky_visits.py` and the other `step0n*` scripts |

In PowerShell: `$env:DATABENTO_API_KEY = "db-<your key>"`; in bash: `export DATABENTO_API_KEY=db-<your key>`.
`.gitignore` hides `.env`, `credentials*.json` and similar files, and `python -m src.check_secrets` fails if a key,
a data file, a picture or a file over 50 MB is about to be committed (it prints only file names).
Terms that apply to these accounts are in [docs/data_licensing.md](docs/data_licensing.md) (OpenSky asks that
publications cite Schaefer et al., IPSN 2014).

## 5. Repository map

```
HANDOFF.md                 the owner's brief: goal, ground rules, the pre-registered sleeves A, B and C
get_market_data.py         the first price and macro pull (kept for reference)
requirements*.txt          pinned dependencies (core) and optional ones (Databento, GPU, backtrader, plotly)
notes/ANALYSIS_PLAN.md     the pre-registered analysis plan (written before any real P&L existed)
docs/                      THESIS.md (full technical write-up), DECISIONS.md (D1-D50), SOURCES.md, data_licensing.md,
                           engine.md, DEMO.md (paper-trading replay), data/ (one page per dataset), results/, incidents/,
                           thesis_sections/, quant_note/ (sources of the note)
src/config.py              paths, dates (development sample ends 2024-12-31), universe, the holdout lock
src/reproduce.py           the one-command headline reproduction
src/lib/                   the engine: engine.py (event-trade backtester), sleeves.py, signals.py, costs.py, metrics.py,
                           prices.py, free_prices.py, calendar.py, overfit.py (deflated Sharpe, PBO), sweep.py,
                           ledger.py, rolling.py, plots.py, bt_crosscheck.py (independent backtrader cross-check)
src/step0*.py              data pipeline, one script per source (FAA, NGCB, prices, ADS-B, OpenSky, SEC, regime, ...)
src/step1_event_study.py   the gate: does the market react to NGCB revenue releases?
src/step2_sleeves.py ...   Steps 2 to 4: sleeves gross, costs, metrics and combination
src/step5_*.py, step7_*.py correlation sweep (GPU optional) and the trained model (ridge, elastic net, logistic, gradient boosting)
src/conf_c1..c5_*.py       confidence pack: nowcast, placebo, permutation, consistency grid, power analysis
src/step3a_*.py, step3b_*  liquidity and capacity study (order books, FINRA off-exchange volume)
src/risk_diagnostics.py    risk numbers (betas, correlations, stress scenarios)
src/bot/                   paper-trading bot with a share-level ledger and the 2024 replay
src/ml/                    Python reference trainer and the tools that compare it with the C++ trainer
src/build_note.py          builds the quant-note PDF from result files (every number is a placeholder filled from a result)
src/check_secrets.py       the push gate (keys, data files, size, pasted price tables)
src/check_citations.py, check_links.py   citation and link checkers for the documentation
cpp/ml_trainer/            C++17 trainer (OpenMP) with build scripts; results are compared with the Python trainer
tests/                     pytest suite (engine, look-ahead canaries, costs, metrics, data parsers, trainer, bot)
```

## 6. Data sources and licences

Every dataset, its publisher, its terms (with the URL of the terms page and the access date), the script that rebuilds
it and what a published work must say are in **[docs/data_licensing.md](docs/data_licensing.md)**; bibliographic detail
is in [docs/SOURCES.md](docs/SOURCES.md). In short: FAA (OPSNET, TFMSC, aircraft registry) and TSA are U.S. Government
works; Nevada Gaming Control Board and DICJ figures are public facts; New Jersey DGE data may be copied; SEC filings are
public information; OurAirports is public domain; FRED series carry their own labels (13 of the 19 we use are public
domain); Yahoo Finance, FINRA, OpenSky, LVCVA, Clark County and the American Gaming Association restrict copying;
Databento is licensed exchange data.

Required credit lines: "Contains information from adsb.lol aircraft tracking data, which is made available here under
the Open Database License (ODbL)." OpenSky: Schaefer, Strohmeier, Lenders, Martinovic and Wilhelm, "Bringing up
OpenSky: A large-scale ADS-B sensor network for research", IPSN 2014, https://doi.org/10.1109/IPSN.2014.6846743 .
Licence of this repository's own code: see the `LICENSE` file (without one, all rights are reserved by default).

## 7. Tests

```
python -m pytest tests/test_check_secrets.py -q                      # the push gate, a few seconds
python -m pytest tests/test_engine_metrics.py tests/test_engine_accounting.py tests/test_engine_lookahead.py -q   # the backtester
python -m pytest tests -q --continue-on-collection-errors            # everything (long: the heavy files take minutes each)
```

There are about 5,900 test cases. The engine, metrics, calendar, accounting, look-ahead canary, overfitting, citation
and push-gate tests run on synthetic data and pass in a fresh clone. Tests that read one of the unpublished data tables
(or the unpublished design notes) stop with `FileNotFoundError` until you have built the inputs of section 3, and a few
test files read such a file while they are collected, so use `--continue-on-collection-errors` as shown. The tests that compare the
Python and C++ trainers are skipped until you build the C++ binary with `cpp/ml_trainer/build.sh` (g++ with OpenMP).

## 8. Where things are

- **Quant note** (the judged deliverable): the PDF is submitted on Devpost. `python -m src.build_note` rebuilds it from the result files.
- **Full technical thesis**: [docs/THESIS.md](docs/THESIS.md), with the section drafts in `docs/thesis_sections/`.
- **Pre-registration trail**: [HANDOFF.md](HANDOFF.md), [notes/ANALYSIS_PLAN.md](notes/ANALYSIS_PLAN.md), [docs/DECISIONS.md](docs/DECISIONS.md).
- **No look-ahead**: every input is used only after its public date (release calendars in the data pipeline). The
  look-ahead audit is summarised in [docs/results/lookahead_audit.md](docs/results/lookahead_audit.md); the
  `tests/test_lookahead_*.py` files and the canaries in `tests/test_engine_lookahead.py` check it, and `src/reproduce.py`
  re-checks every executed trade (no fill before its information time).
- **Paper-trading demo**: [docs/DEMO.md](docs/DEMO.md) (a replay of 2024; live and paper modes stay locked until the holdout is done).
