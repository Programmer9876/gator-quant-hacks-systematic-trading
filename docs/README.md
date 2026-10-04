# Documentation index — Vegas private jets → casino stocks backtest

Start with **[STATUS.md](STATUS.md)** — a plain-English dashboard of what is done, what is running, results so far,
and anything waiting for your approval. **[CHANGELOG.md](CHANGELOG.md)** lists every change, newest first.

| Doc | What it covers |
|---|---|
| [STATUS.md](STATUS.md) | Where the project is right now (read this first) |
| [CHANGELOG.md](CHANGELOG.md) | Dated list of every change to code, data, and results |
| [DECISIONS.md](DECISIONS.md) | Every assumption / judgment call and why (e.g. trade timing, z-score rules) |
| [SOURCES.md](SOURCES.md) | Consolidated bibliography: every data source, news citation, method paper, and software package used, grouped by type |
| [methodology.md](methodology.md) | The pre-registered sleeves A/B/C, timing rules, hedges, costs, metrics |
| [engine.md](engine.md) | How the backtester in `src/lib/` works, module by module, with examples |
| [data/](data/) | One page per dataset: source, how it was built, columns, validation results, known issues |
| [results/](results/) | Results write-ups per step: [step0_data.md](results/step0_data.md), [step1_event_study.md](results/step1_event_study.md), [correlation_sweep.md](results/correlation_sweep.md), more as each step finishes |
| [how_to_run.md](how_to_run.md) | Exact commands to rebuild everything from scratch |

Folder map of the project: `src/` scripts (one per step) + `src/lib/` shared engine · `data/` processed CSVs ·
`data/raw/` downloads (not committed) · `results/` tables, plots, `runs.csv` · `tests/` pytest checks · `notes/` the AI's
working notes (engine spec, progress log) · `_framework/` your backtrader starter zip, unpacked.

Docs are maintained by a dedicated documentation agent that runs after every batch of work.
