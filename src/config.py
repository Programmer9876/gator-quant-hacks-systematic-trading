"""
Shared settings for every script in src/.

Keep all paths, dates and universe rules HERE so every step uses the same values.
Import with:  from src.config import *   (run scripts from the project root:  python -m src.step0_xxx)
"""
import os
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]          # project folder
DATA = ROOT / "data"                                # processed CSVs live here
RAW = DATA / "raw"                                  # downloads / caches (gitignored)
RAW_DB = RAW / "databento"                          # Databento parquet files
RAW_NGCB = RAW / "ngcb"                             # NGCB / UNLV gaming downloads
RAW_WEB = RAW / "web"                               # other web pulls (news, FRED, ...)
RESULTS = ROOT / "results"
PLOTS = RESULTS / "plots"
TABLES = RESULTS / "tables"
RUNS_CSV = RESULTS / "runs.csv"                     # every variant ever tried gets a row here

# raw FAA source files supplied by the owner
OPSNET_FACILITY_PDF = ROOT / "OPSNET Report.pdf"            # LAS, HND, VGT, TEB, PBI daily
OPSNET_NATIONAL_PDF = ROOT / "OPSNET Report all planes.pdf"  # all US facilities, daily
TFMSC_VEGAS_HTML = ROOT / "TFMSC-Report-98189.xls"           # really an HTML table (LAS, HND, VGT)
TFMSC_VEGAS_PDF = ROOT / "TFMSC Report las Vegas.pdf"        # same report, PDF print

for _p in (DATA, RAW, RAW_DB, RAW_NGCB, RAW_WEB, RESULTS, PLOTS, TABLES):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- dates
SAMPLE_START = "2015-01-01"
DEV_END = "2024-12-31"          # development sample ends here (inclusive)
HOLDOUT_START = "2025-01-01"    # holdout: run ONCE, only after the owner approves
COVID_START, COVID_END = "2020-03", "2022-06"   # signal months to skip (inclusive)
TZ = "America/New_York"

# Databento pull window (XNAS.ITCH starts 2018-05-01)
DB_DATASET = "XNAS.ITCH"
DB_START, DB_END = "2018-05-01", "2026-09-30"
DB_SYMBOLS = ["MGM", "WYNN", "RRR", "BYD", "LVS", "SPY", "CZR"]
DB_BUDGET_USD = 125.0           # hard cap on total Databento spend (owner raised from $10 to $125 on 2026-10-03; "don't go super crazy")

# ---------------------------------------------------------------- universe
CORE = ["MGM", "WYNN"]          # traded basket (equal weight)
HEDGE_PRIMARY = ["RRR", "BYD"]  # equal-weight, dollar-neutral hedge (primary)
HEDGE_ROBUST = ["SPY"]          # beta-neutral robustness hedge
CZR_LAST_DAY = "2026-02-25"     # CZR under $31 cash takeover after this date -> drop
LVS_NO_VEGAS_FROM = "2022-02-23"  # LVS sold its Vegas assets; never use for Vegas signals

# ---------------------------------------------------------------- holdout guard
def allow_holdout() -> bool:
    """True only if the owner explicitly unlocked the holdout (env var RUN_HOLDOUT=1)."""
    return os.environ.get("RUN_HOLDOUT", "0") == "1"


def databento_key() -> str:
    """Read the Databento key from the environment (or the gitignored .env). Never hardcode it."""
    key = os.environ.get("DATABENTO_API_KEY")
    if not key:
        env_file = ROOT / ".env"
        if env_file.exists():
            for line in env_file.read_text().splitlines():
                if line.startswith("DATABENTO_API_KEY="):
                    key = line.split("=", 1)[1].strip()
    if not key:
        raise RuntimeError("Set DATABENTO_API_KEY (env var or .env file)")
    return key
