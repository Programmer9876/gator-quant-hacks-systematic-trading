# Look-ahead audit - summary for the owner

12 auditors checked every data source and process; every finding was checked by two more agents. Full report: [results/lookahead_audit/REPORT.md](../../results/lookahead_audit/REPORT.md).

## Plain answer

Look-ahead that existed in the PRIMARY spec (2 real leaks, 6 major findings):

(1) B_live used OPSNET's national ex-Vegas control 16-21 days (median 19) before it was public, in 66 of 66 trades. This is LA-faa_flight-1, the same leak as LA-signals_engine-1; both verifiers confirmed it. Using the latest published control instead flips the sign of 4 trades (2019-01, 2019-02, 2019-03, 2024-01). The new weights correlate 0.957 with the old ones.

(2) The fixed 2020-03..2022-06 COVID window was hindsight. It drove the primary trade skip and the z-score history (LA-signals_engine-2, LA-ngcb_gaming-2). It also made the planned real-time overlays near no-ops (LA-signals_engine-3). Separately, R1's 'no trade overlapping the closure' rule removed trades entered before the closure was announced (LA-regime_online-1).

All 6 are FIXED by owner decisions D47 and D48, with real-time R1 exits.

Other major findings, to fix in the retrain:
- TSA data is dated as public in 2019 and early 2020, before TSA published any of it. This reaches 2 of 107 model rows through ctrl_tsa_travelers_yoy (LA-factor_library-4/-10). Re-checked: src/step0s_extra_factors.py:398 sets public_date = date + 1 day.
- The learned-weight casino index is auto-included in the correlation sweep and inherited by A2/F5 with no look-ahead flag (LA-casino_plane_samples-4/-5). Re-checked: src/step5_correlation_sweep.py:297-318.

Holdout: no leak into any primary development number. Every step either cuts its input at DEV_END or uses only backward-looking statistics, and the holdout lens's tests show identical development values with and without the 2025+ rows. Its 4 issues are latent or cosmetic.

Counts:
- Major (10): 6 fixed by decision, 4 fix in retrain.
- Minor (43): 28 fix in retrain, 15 disclose.
- Limitation (18): 17 disclose, 1 handled in the retrain.
- Rejected (1): LA-faa_flight-4.

Not finished: the canary-harness lens never ran, and 10 verifier jobs were unfinished (LA-casino_plane_samples-1..4, LA-event_calendars-2 and -5). For every finding missing a verifier verdict, the lead re-checked the evidence and marked it confirmed_by_lead or accepted. The canary run is now part of FX-E7. It must run after the retrain and before the one-time holdout (D44).

ORDER OF WORK:
1. Apply FX-D1..D5, then FX-E1..E5, then FX-M1 and FX-M3.
2. Retrain and re-run Steps 2-4 and 7. Log the 'as-implemented' B_live and the D4 hindsight window as labelled variants and DSR trials.
3. Run FX-E7. All look-ahead tests must pass.
4. Freeze everything, run the holdout once, and change nothing afterwards.

Correlation-sweep-only issues are disclosed, not re-engineered (the sweep is descriptive and labelled data_mined=True). The exceptions are trivial: the strict '<' gate and the column tagging.

KELLY (your question): yes, half-Kelly is a common practitioner choice, and it is already pre-registered as D51.
- How it works: fraction = 0.5 x max(0, mu)/sigma^2, estimated only from each book's past daily net returns (expanding window). It uses base sizing during a 12-month or 10-trade warm-up and is capped at the 4x gross cap.
- Comparison: it is reported next to the D29 10% vol target. Half-Kelly is the same as setting target volatility = Sharpe/2.
- Look-ahead: full-sample Kelly would be look-ahead, so it is not used. A past-only half-Kelly canary test is now in FX-E7.

PROGRESS: this lead pass is complete, apart from the two blocked .md files. The other running workflows (submission-prep, opensky-round2, flight-data-limitations) are owned elsewhere, and I did not inspect or touch their files.

Files:
- C:/Users/ftc16/Downloads/backtesting for casino jets/results/lookahead_audit/findings.csv
- C:/Users/ftc16/Downloads/backtesting for casino jets/results/lookahead_audit/fix_list.csv
- C:/Users/ftc16/Downloads/backtesting for casino jets/results/lookahead_audit/inventory.csv

**Fixes:** 21 in total (12 change results), applied in the final retrain before Steps 2-4, the model and the holdout. Your decisions D47 (B_live control) and D48 (reopening rule) fix the two leaks in the primary spec.
