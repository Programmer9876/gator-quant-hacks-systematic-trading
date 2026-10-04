# Incident: high CPU from orphaned processes (2026-10-03, found 12:06 EDT)

**What the owner saw:** CPU near 95% with nothing else open.

**What was actually running (12:06 sample, 12 logical CPUs):**
| Process | Why it existed | CPU |
|---|---|---|
| `find / -name bench_mc_stats.py` (Git-Bash) | Started 07:05 by a crash-audit agent looking for a scratch file. Its shell timed out and died, but `find` kept crawling the whole disk for 5 hours | 4.4 CPU-hours, about one full core the whole time |
| 55 x `tail -f <log> \| grep` | Log watchers started between 00:54 and 07:09 by agents and the orchestrator; their shells died (incl. the 06:56 crash) but the watchers never exit by themselves | small each, but they also hold log files open |
| `pytest tests/test_sweep.py` + 6 joblib workers, `pytest` ADS-B tests | The resumed recovery workflow had missed its cache and was **re-verifying four items that had already passed** | the bulk of the 40-90% swings |
| Legitimate work | Final-wave builders (regime data, ML trainer fix, bot) | moderate |

**Fix (12:10-12:15):** killed the orphans (`find`, `head`, 55 `tail`/`grep`); stopped the recovery workflow (its four
items had already passed: online factor, liquidity repair, ADS-B visits, sweep streaming - all `pass_with_notes`);
the unfinished parts (paid liquidity pull + analysis, GPU-sweep review) moved to the new parallel wave.
The bot builder's pytest that also had no parent was **not** an orphan (started on purpose with `Start-Process` and a log file) and was left alone.

**Prevention (decision D41):** agents never search the whole disk; every background process / watcher is stopped by the
agent that started it; the orchestrator sweeps for orphans (parent process gone) and samples per-process CPU before resuming.

**Also noted:** background apps not related to the project use memory (MySQL server ~2.4 GB committed, Discord + Zoom
~1.2 GB, VS Code ~3 GB). Closing Discord/Zoom frees memory for training; MySQL is a Windows service (owner's choice).
