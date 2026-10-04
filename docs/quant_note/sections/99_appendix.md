## Appendix

### A. Strategy variants tested

{{table:runs_summary}}

{{table:variant_list}}

### B. Rules behind the computed sentences

Three sentences in the Results and the Conclusion are chosen by fixed rules from the numbers, so the prose stays true whatever the sign of the result. The t-statistic of the in-sample Sharpe ratio is Sharpe × √years [@lo2002]: t of at least {{spec.t_significant|g}} reads "statistically significant", at least {{spec.t_weak|g}} "positive but weak evidence", between −{{spec.t_weak|g}} and {{spec.t_weak|g}} "statistically indistinguishable from zero", and −{{spec.t_weak|g}} or lower "negative". The out-of-sample Sharpe ratio "does not support" the in-sample result if it is not positive, "is consistent with" it if it is at least {{spec.oos_consistent_share|pct0}} as large, and "is weaker than" it otherwise. The pre-registered event-study gate is a largest |t| of {{event.gate|g}}.

### C. Reproduce the headline numbers

`{{meta.repro_command}}` rebuilds `results/headline/headline.json` with the same code as Steps 2-4: it downloads the free daily prices at run time [@yfinance] (no API key), prints where and how to obtain every other input (the README documents each source), and fills at the next session's open. `{{meta.check_command}}` then compares that file with `docs/quant_note/expected_numbers.json`, the numbers printed in this note, within stated tolerances. The out-of-sample section is computed only with `RUN_HOLDOUT=1` and is run once. This note is built by `python -m src.build_note` from section files and results files: every number in it is looked up, never typed. Repository: {{meta.repo_url}} (README, dependency file, the dated plan `notes/ANALYSIS_PLAN.md` that is the pre-registration evidence, and the technical thesis in `docs/THESIS.md`).

### D. Data, licences and what is not in the repository

The public repository holds code only: the engine, sleeves, model and pipeline in `src/`, the C++ trainer sources, the tests, the README, the dependency file and the text documents. It holds no data, results, keys or credentials, and no `.csv`, `.pdf`, `.parquet`, `.xls` or `.zip` file; this note is a Devpost document, not a repository file. The inputs are public or free and are described in the README with where to get each: FAA OPSNET and TFMSC [@faa_opsnet; @faa_tfmsc], the Nevada Gaming Control Board [@ngcb_gri], LVCVA [@lvcva], Harry Reid airport [@harryreid], TSA [@tsa_archive], New Jersey DGE [@nj_dge], SEC filings, and adsb.lol archives under their licence [@adsblol]. Databento data (licensed exchange data) and OpenSky responses [@opensky_terms] are never published; rows that need them (minute fills, order-book costs) need a reader's own access.

### E. Definitions used in the tables

- **Return unit.** {{headline.definitions.return_unit}}
- **Sharpe.** {{headline.definitions.sharpe}}
- **Max drawdown.** {{headline.definitions.max_drawdown}}
- **Turnover.** {{headline.definitions.turnover}}
- **Hit rate.** {{headline.definitions.hit_rate}}
- **Fills.** {{headline.definitions.fills}}
- **Gross versus net.** {{headline.definitions.gross_vs_net}}
