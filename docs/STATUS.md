# STATUS (2026-10-03) - RETRAIN RESUMED (pauses after training; holdout needs your OK)

**Bottom line:** The look-ahead audit is finished: 72 findings, and the two real leaks in the primary spec are fixed by
D47 (B_live uses the published national control) and D48 (COVID reopening rule). Retrain step 1 is done: the regime
and online-exposure data are finished and passed their check. Training has NOT started yet. The audit fixes in the code
(step 2) were just beginning when we paused. The quant note, risk plan, hypothesis text and release checks are handed
off to other AIs in `AI_handoffs/` (git-ignored). Resume steps: notes/RESUME.md (last block).

Still running locally (no AI cost): Databento order-book pull (budget-capped, finishes by itself) and the OpenSky
P6-P10 pull (tries 20:15 and 02:15; status in data/opensky/_overnight_status.txt).

## Waiting on you
- Nothing. When you're settled, tell Claude to "resume" (it follows notes/RESUME.md).
- Later: the holdout (2025-01 → 2026-09) runs once, only when you're ready for actual paper trading (D37).

## Done (key numbers)
| Item | Numbers |
|---|---|
| Step 0 data | `data/model_data.csv` (140 months); reproduces your 80-month correlations within 0.03–0.06 |
| Vision + audit QA | NGCB 160/160 cells, FAA pages 100% match; 11 confirmed bugs fixed |
| Step 1 event study | Primary gate: max \|t\| = 1.39 < 1.5 (no detectable reaction); strict reading 1.91 → close call |
| **Backtester** | **Passes** (6 rounds of Opus testing): 994 tests, backtrader cross-check 4e-16, look-ahead canaries clean, your 7 rules incl. an exact O(1) rolling window |
| Steps 2–4 + bot (prebuilt) | 22 configs (3 primary + 19 variants incl. your COVID variants); ledger reconciles; 2024 replay parity proven on synthetic data |
| Confidence C1 (mechanism) | Whale jets → baccarat/Strip win forecasts beat placebos **only with live ADS-B counts**; crowd jets → slots fails once COVID base months are skipped |
| Confidence C5 (power) | With 66 trades only Sharpe ≳ 1.0 is detectable at 80% power; Sharpe 0.5 would need ~31 years |
| Correlation sweep (GPU, 100k permutations) | 34,830 cells; ~1,100 survive FDR + split-half (permutation confirms the t-test, rank corr 0.9997); online-gambling factors: no tradeable survivors |
| Casino-plane classifier | Label model + calibrated classifier, 11 held-out weeks: AUC 0.944 (partly circular — features feed the labels); big/long-range jets ≈ 2.9× midsize propensity; index ≈ raw private arrivals (r 0.991) |
| Training v0 (PRELIMINARY, proxy target) | Simple rules B1 Sharpe 0.82 / B2 1.14 beat 16 trained models (best 0.13); PBO 0.70 |
| Databento | **$16.05 of $125** spent (liquidity pull paused, resumable) |

## Paused / still to do (in order) — details in notes/RESUME.md
1. Finish the liquidity pull + liquidity analysis (resume) and the GPU-sweep review.
2. Two small C++/Python trainer fixes (logistic parity, output-write error checks).
3. Final wave: Steps 2–4 on real data (+ COVID variants, framework blend), confidence checks C2–C4, model v1 on real
   net-of-cost targets, bot fixes + 2024 replay demo (`docs/DEMO.md`), thesis + citations + link check.

## Crash earlier today
06:56 memory exhaustion (two agent scripts at 16.3 + 9.8 GB) — fixed with a memory guard; audit found nothing corrupted.
See [incidents/2026-10-03_memory_crash.md](incidents/2026-10-03_memory_crash.md) and
[results/crash_audit/REPORT.md](../results/crash_audit/REPORT.md).
