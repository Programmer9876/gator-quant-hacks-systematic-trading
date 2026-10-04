# Incident: laptop ran out of memory, all jobs died (2026-10-03, 06:56 EDT)

**Status:** root cause found and fixed (memory guard installed and hardened). Stringent damage audit DONE: nothing corrupted, $0.0004 of Databento data lost — see [results/crash_audit/REPORT.md](../../results/crash_audit/REPORT.md). Interrupted work is being resumed in a safe order.

## What happened (timeline, EDT)
| Time | Event (source: Windows event logs) |
|---|---|
| 06:40:10 | Casino-plane agent starts `python -m src.step0j_adsb_visits visits` — builds plane visits from 42 days of ADS-B tracks by loading them all at once |
| 06:53:29 | GPU-sweep agent starts `bench_mc_stats.py` — a benchmark of the 100,000-permutation test that builds giant arrays in normal RAM |
| 06:56:09 | **Windows: "low virtual memory condition."** Commit charge **48.47 GB of 48.50 GB** (16 GB RAM + page file). Top users: python PID 35428 = **16.3 GB** (the benchmark), python PID 32428 = **9.8 GB** (the visits build), MySQL 2.5 GB, python 1.5 GB |
| 06:56:21–49 | dwm.exe (desktop window manager) crashes (exit 0xc00001ad), then Discord, Lenovo Vantage and **VS Code** (which runs Claude Code) |
| ~06:57 | Every running workflow and Python process is gone (8 workflows interrupted). No reboot |
| 06:58 | Claude Code restarted by the owner |

It was **not** the GPU (the display adapter never reset). It was two Python scripts each loading far too much data,
on top of ~10 other test runs.

## Interrupted work (8 workflows)
Engine owner-decisions re-test (critical path) · Steps 2–4 + trading bot prebuild · C++/Python trainer hardening ·
Confidence checks C1+C5 · Thesis execution section · GPU correlation-sweep pass · Multi-venue liquidity study ·
Casino-plane ML (ADS-B: 42 of 48 days were already processed).

## Fixes
1. **Memory guard** (decision D31): every Python process that imports `src` runs inside a Windows Job Object
   (`src/_memguard.py`) with a **4 GB per-process cap** and an **8 GB cap for the process plus all its children**
   (so 6 parallel workers can't add up past what the laptop has). Over a cap → a clean `MemoryError` in that one
   script. `MEMGUARD_GB` / `MEMGUARD_JOB_GB` change the caps only in a top-level process; a child can only make them
   tighter. Tested: per-process cap, whole-job cap across parent + child, nested caps, invalid settings (fall back to
   defaults with a warning). Note: numpy's math library commits ~0.3–0.4 GB at import, so a 4 GB cap leaves ~3.6 GB.
   Not covered: scratch scripts that never `import src` — agents are told to start every script with `import src`.
2. **The two culprits get chunked** before they run again (design in `results/crash_audit/memory_risk.md`):
   the ADS-B visits build processes one day at a time; the permutation test streams permutations in blocks
   instead of holding every permutation of every cell in memory.
3. **Concurrency limit:** at most 3 memory-heavy Python processes at a time when work resumes.

## Damage assessment
Six independent Opus auditors are checking every data file, the code state of each interrupted workflow
(half-finished edits, tests), the Python environment, and the memory risk of everything still to run.
Results: `results/crash_audit/*.md` and the consolidated `results/crash_audit/REPORT.md` (linked here when done).
Early checks by the orchestrator: no Python processes left running; `data/model_data.csv` unchanged.
