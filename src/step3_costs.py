"""
step3_costs.py -- HANDOFF Step 3: transaction costs (fee + half-spread + impact + borrow),
gross vs net per sleeve, the two HANDOFF sensitivities (2x spread, impact_k=1.0), a fee/spread/
impact/borrow cost breakdown, and (only if the data exists yet) the multi-venue liquidity-study
half-spread variant AND the cost-model-vs-walk-the-book comparison. See notes/ENGINE_SPEC.md
("Module: src/lib/costs.py") and HANDOFF.md "Step 3". Owns: this file, tests/test_step3_costs.py,
results/tables/sleeves_net.csv, results/tables/cost_breakdown.csv, results/checkpoint_step3.md
(and, when the liquidity study's tables exist, results/tables/step3_multivenue_half_spreads.csv and
results/tables/cost_model_vs_walk_the_book.csv).

Run with:  python -m src.step3_costs      (real engine + real data -- a later runner stage does this)

Does not edit src/lib/{engine,prices,costs,metrics,calendar,signals,runlog}.py, src/lib/sleeves.py
or src/step2_sleeves.py (owned by other workflows) -- imports them by the names
notes/ENGINE_SPEC.md / their own modules give them.

Cost decomposition (fee / spread / impact / borrow), exactly, with no cross term:
`CostModel.side_cost()` is a plain SUM of three independent terms (fee_bps + spread_mult*
half_spread + impact_k*sigma*sqrt(notional/ADV)), and `borrow_cost()` is independent of
side_cost entirely. So running the SAME trade list through the (black-box) engine with each term
switched on one at a time -- an "ablation ladder" gross -> +fee -> +spread -> +impact -> full --
gives an EXACT per-term attribution (the differences between consecutive rungs), using
`run_trades()` purely through its public interface. This never reaches into engine.py's
internals, which matters while engine.py is still being fixed elsewhere, and the SAME subset of
trades is dropped from every rung's dev-sample result (fee/spread/impact/borrow can't change an
entry fill date), so joining rungs on signal_month is exact, not approximate.

Every function that would otherwise call the real engine/prices takes an injectable
`run_trades_fn` / `prices` argument (defaulting to the real `src.lib.engine.run_trades` /
`src.lib.prices.PriceStore`), so tests/test_step3_costs.py can hand in a FAKE run_trades and
synthetic prices -- this file runs unchanged against the real modules once they (and the real
data) are ready; nothing here is run against real data in the development pass.

=================================================================================================
REVIEW-FIX LOG (what changed after each independent review, and why)
=================================================================================================
ROUND 1
 1. HALF-SPREAD BUG. `src.lib.costs.load_half_spreads()` once fell back to `df.columns[1]` BY
    POSITION, which on data/half_spread.csv is `n_days` (~20), not a spread in bps -- a ~13-16x
    overstatement of the biggest cost term. `load_half_spreads()` is defined HERE (same name),
    matches columns BY NAME ONLY (preferring `median_eff_half_spread_bps`: HANDOFF defines the
    half-spread as the measured median |price-mid|/mid, i.e. the EFFECTIVE spread) and
    sanity-checks every value against a plausible bps range.
 2. The cost-model-vs-walk-the-book comparison was defined but never called by `main()`.
 3. Only 6 of the Step-2 configs were costed, all on the primary EW(RRR,BYD) hedge. Now EVERY
    `src.step2_sleeves.CONFIGS` entry is built with `step2_sleeves.build_trades()` and costed with
    its own `step2_sleeves.build_legs()` (e.g. `A_spy_beta` keeps its SPY beta hedge).

ROUND 3
 4. MULTI-VENUE SPREADS WERE "LAST ROW WINS". The liquidity study writes several rows per name
    (per day type and per year, incl. the 2026 liquidity-only snapshot days), so the old loader
    returned an arbitrary row. Now: the MEDIAN over development-period (<= 2024-12-31), all-venue
    rows -- the same answer whatever the row or file order.
 5. QUOTED SPREADS COULD OVERWRITE EFFECTIVE ONES (files were read in sorted order, last one won).
    HANDOFF asks for measured EFFECTIVE half-spreads. Now effective columns from ALL files are
    pooled first; quoted columns are only a LABELLED fallback for names with no effective value.
    The per-name aggregate must also pass the same plausible-range check as `load_half_spreads()`.
 6. WALK-THE-BOOK COMPARISON: (a) extra key columns of the study's table (venue scope, day type,
    year, ...) are carried through instead of dropped; a wide table (one cost column per venue
    scope) is turned into labelled rows instead of silently using the first column; (b)
    model_cost_bps includes the 1 bp fee but the measured cost does not, so the table now also has
    model_cost_ex_fee_bps / diff_ex_fee_bps and the checkpoint says so; (c) sigma/ADV are read as of
    each measured row's own date (or year), not "today" (2026) -- the default is the end of the
    development sample.
 7. `main(configs=subset)` now builds and costs only that subset.
 8. Anything optional (multi-venue variant, walk-the-book comparison) that fails or finds
    unusable tables is reported in the checkpoint and never stops the primary outputs.
 9. Reading the study's tables is strict where a mistake would be silent: a bare number in a date
    column counts as YYYYMMDD only (as an epoch count it would let 2025 rows pass the
    development-period filter), a date that cannot be read is NOT development, and order sizes
    written as labels ('$100k', '2.5M') are understood rather than dropped.
"""
from __future__ import annotations

import inspect
import re
import statistics
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

from src import step2_sleeves
from src.config import (CORE, HEDGE_PRIMARY, CZR_LAST_DAY, LVS_NO_VEGAS_FROM, DATA, DEV_END, TABLES,
                        RESULTS)
from src.lib.costs import CostModel
from src.lib.engine import LegSpec, run_trades as _engine_run_trades
from src.lib.metrics import summarize
from src.lib.prices import PriceStore
from src.lib.runlog import log_run
from src.lib.sleeves import load_model_data

BASE_NOTIONAL = 1_000_000.0            # HANDOFF/D6: $1M per side at weight 1
SPREAD_MULT_SENSITIVITY = 2.0          # HANDOFF Step 3 sensitivity
IMPACT_K_SENSITIVITY = 1.0             # HANDOFF Step 3 sensitivity
PRIMARY_KEYS = {"A", "B_live", "C20"}  # fallback only, for a trades_by_key entry with no matching
                                        # src.step2_sleeves.CONFIGS name -- see _legs_for_key()/
                                        # main(). Every real config's primary flag now comes from
                                        # step2_sleeves.CONFIGS itself (fix #3 above).

MEASURED_HALF_SPREAD_CSV = DATA / "half_spread.csv"
HALF_SPREAD_SANITY_RANGE_BPS = (0.01, 50.0)   # plausible range for a single US-equity half-spread

SLEEVES_NET_CSV = TABLES / "sleeves_net.csv"
COST_BREAKDOWN_CSV = TABLES / "cost_breakdown.csv"
WALK_COMPARE_CSV = TABLES / "cost_model_vs_walk_the_book.csv"
# NOTE: must NOT start with "liquidity_" -- find_liquidity_tables() globs liquidity_*.csv in the
# same folder, and this script must never read its own output back in as a liquidity table.
MULTIVENUE_SPREADS_CSV = TABLES / "step3_multivenue_half_spreads.csv"
CHECKPOINT_MD = RESULTS / "checkpoint_step3.md"


# =================================================================================================
# LegSpec / CostModel builders
# =================================================================================================
def build_universe_filter() -> Callable:
    """(sym, date) -> bool. Per notes/ENGINE_SPEC.md's "Not yet wired" note: drop CZR after
    CZR_LAST_DAY, drop LVS from LVS_NO_VEGAS_FROM on. Neither symbol is in CORE/HEDGE_PRIMARY
    today, so this is a no-op in practice -- kept so the LegSpec stays correct if that ever
    changes, and so this is built from config's two constants in exactly one place. Used by
    `primary_legs()` below (the fallback leg builder); `src.step2_sleeves.build_legs()` builds its
    own equivalent filter for the configs that actually drive `main()` now (fix #3)."""
    czr_last = pd.Timestamp(CZR_LAST_DAY)
    lvs_from = pd.Timestamp(LVS_NO_VEGAS_FROM)

    def _filter(sym: str, date) -> bool:
        d = pd.Timestamp(date)
        if sym == "CZR" and d > czr_last:
            return False
        if sym == "LVS" and d >= lvs_from:
            return False
        return True

    return _filter


def primary_legs() -> LegSpec:
    """HANDOFF Step 2 primary basket/hedge: EW(MGM,WYNN) vs EW(RRR,BYD), dollar-neutral. Kept as
    a standalone builder (used directly by some tests, and as `_legs_for_key()`'s fallback for a
    key with no matching src.step2_sleeves.CONFIGS entry) -- `main()` itself no longer hard-codes
    this for every config (fix #3): each config gets `step2_sleeves.build_legs(cfg)` instead."""
    return LegSpec(long_basket=list(CORE), hedge=list(HEDGE_PRIMARY), hedge_mode="dollar",
                   universe_filter=build_universe_filter())


def load_half_spreads(path: Optional[Path] = None) -> dict:
    """
    {SYMBOL: measured half-spread in bps} from data/half_spread.csv.

    WORKAROUND, see fix #1 in the module docstring: `src.lib.costs.load_half_spreads()` has fallen
    back to reading a half-spread BY COLUMN POSITION (`df.columns[1]`), which on this project's
    data/half_spread.csv is a session count (~20), not a ~1.3-1.6 bps spread. costs.py is owned by
    another workflow, so this function (same name -- so `default_cost_model()` and anyone
    monkeypatching `step3_costs.load_half_spreads` keep working) reads the file itself: matches the
    half-spread column BY NAME ONLY, preferring `median_eff_half_spread_bps` (HANDOFF Step 3
    defines half-spread as the measured median |price-mid|/mid, i.e. the EFFECTIVE spread, not the
    quoted one), then `half_spread_bps`, then `median_quoted_half_spread_bps`. Every value is
    sanity-checked against HALF_SPREAD_SANITY_RANGE_BPS before being trusted, so a similar
    column mix-up can never again silently pass a 10s-of-bps number off as a spread.

    Returns {} if the file doesn't exist yet (same contract as `src.lib.costs.load_half_spreads`)
    -- callers fall back to CostModel's own `default_half_spread_bps` for every symbol.
    """
    path = Path(path) if path is not None else MEASURED_HALF_SPREAD_CSV
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    sym_col = cols.get("symbol", df.columns[0])
    bps_col = (cols.get("median_eff_half_spread_bps")
               or cols.get("half_spread_bps")
               or cols.get("median_quoted_half_spread_bps"))
    if bps_col is None:
        raise ValueError(
            f"{path}: no recognizable half-spread column among {list(df.columns)} (expected "
            "median_eff_half_spread_bps, half_spread_bps or median_quoted_half_spread_bps) -- "
            "refusing to guess a column by position, which is exactly the bug this function "
            "exists to avoid (see its docstring)."
        )
    lo, hi = HALF_SPREAD_SANITY_RANGE_BPS
    out = {}
    for _, row in df.iterrows():
        sym = str(row[sym_col]).strip().upper()
        bps = row[bps_col]
        if pd.isna(bps):
            continue
        bps = float(bps)
        if not (lo <= bps <= hi):
            raise ValueError(
                f"{path}: {sym} half-spread {bps:.4f} bps (column {bps_col!r}) is outside the "
                f"plausible range [{lo}, {hi}] bps for a single US equity -- looks like the "
                "wrong column is being read (e.g. a day/trade count, not a spread in bps). "
                "Refusing to use it; fix the source file or pass half_spreads= explicitly."
            )
        out[sym] = bps
    return out


def default_cost_model(half_spreads: Optional[dict] = None) -> CostModel:
    """HANDOFF Step 3 default: fee 1bp + measured/default half-spread + impact_k=0.7 + borrow
    0.5%/yr. `half_spreads` defaults to `load_half_spreads()` (THIS module's corrected loader --
    see fix #1 above -- reading data/half_spread.csv); tests pass a fixed dict so they don't
    depend on that file's real contents."""
    hs = load_half_spreads() if half_spreads is None else half_spreads
    return CostModel(fee_bps=1.0, half_spread_bps=hs, default_half_spread_bps=3.0,
                      spread_mult=1.0, impact_k=0.7, borrow_annual=0.005)


def _describe_cost_model(cm: CostModel) -> str:
    """One plain-English line for the checkpoint: exactly which cost model produced the numbers."""
    measured = ", ".join(f"{s} {v:.2f}" for s, v in sorted(cm.half_spread_bps.items())) or "none measured"
    return (f"Primary cost model, per side per leg: fee {cm.fee_bps:g} bp + half-spread x {cm.spread_mult:g} "
            f"(measured bps: {measured}; {cm.default_half_spread_bps:g} bp default for every other name) + "
            f"{cm.impact_k:g} x sigma60 x sqrt(notional/ADV60$); borrow {cm.borrow_annual:.2%}/yr on short "
            f"legs. Base notional ${BASE_NOTIONAL:,.0f} per side at weight 1. Development sample only "
            f"(trades entering <= {DEV_END}).")


def _ablation_ladder(base: CostModel) -> dict:
    """{"gross", "fee", "fee_spread", "fee_spread_impact", "full"} CostModels -- an additive
    ladder for exact fee/spread/impact/borrow attribution (see module docstring)."""
    return {
        "gross": CostModel.zero(),
        "fee": replace(CostModel.zero(), fee_bps=base.fee_bps),
        "fee_spread": replace(CostModel.zero(), fee_bps=base.fee_bps,
                               half_spread_bps=base.half_spread_bps,
                               default_half_spread_bps=base.default_half_spread_bps,
                               spread_mult=base.spread_mult),
        "fee_spread_impact": replace(CostModel.zero(), fee_bps=base.fee_bps,
                                      half_spread_bps=base.half_spread_bps,
                                      default_half_spread_bps=base.default_half_spread_bps,
                                      spread_mult=base.spread_mult, impact_k=base.impact_k),
        "full": base,
    }


def _sensitivity_models(base: CostModel) -> dict:
    """HANDOFF Step 3 sensitivities, each changing ONE field of the full cost model."""
    return {
        "spread2x": replace(base, spread_mult=SPREAD_MULT_SENSITIVITY),
        "impact1": replace(base, impact_k=IMPACT_K_SENSITIVITY),
    }


# =================================================================================================
# Multi-venue liquidity study (docs/DECISIONS.md D14) -- optional, only if it has produced output
# =================================================================================================
# The study (a separate job) has not pinned its column names down, so every reader below
# recognises columns BY NAME PATTERN (case-insensitive) instead of by a fixed list, and anything it
# cannot recognise is skipped with a note -- never guessed.
SYMBOL_NAMES = ("symbol", "ticker", "sym")
DATE_NAMES = ("date", "trade_date", "session_date", "session", "day")
DAY_TYPE_NAMES = ("day_type", "daytype", "sample_type")
SCOPE_NAMES = ("scope", "venue", "venues", "venue_scope", "book_scope")
# Day types that are 2026 "liquidity only" snapshot days (or holdout): never used for the
# development-period cost variant.
NON_DEV_DAY_WORDS = ("current", "snapshot", "recent", "holdout")
# step3b group tables (FX-E5): these group_type / period values and group labels are the 2025-26 days
NON_DEV_GROUP_TYPES = {"post_dev", "post-dev", "postdev", "holdout"}
NON_DEV_GROUPS = {"current_snapshot", "2025-2026", "2025_2026", "post_dev"}
# Words that say "all venues together" (NBBO / consolidated) vs "one venue only".
MULTI_VENUE_WORDS = {"all", "multi", "multivenue", "agg", "aggregate", "aggregated", "consolidated",
                     "nbbo", "combined", "total"}
SINGLE_VENUE_WORDS = {"xnas", "xnys", "nasdaq", "nyse", "arca", "arcx", "bats", "baty", "edgx", "edga",
                      "xpsx", "xbos", "xase", "iex", "iexg", "memx", "only", "single"}
# Name parts that mark a column as a statistic ABOUT the measurement (spread of values, counts,
# model output, shares ...) rather than the measurement itself.
_AUX_NAME_PART = re.compile(
    r"^(std|sd|se|stderr|iqr|min|max|n|count|cnt|ci\d*|p\d{1,2}|q\d{1,2}|lo|hi|low|high|lower|upper|"
    r"ratio|diff|minus|delta|error|err|model|improvement|share|frac|pct|exhausted|implied)$")


def _tokens(name) -> list:
    """'Eff_Half-Spread_bps' -> ['eff', 'half', 'spread', 'bps'] (lower-case words / numbers)."""
    return re.findall(r"[a-z0-9]+", str(name).lower())


def _find_col(columns, names) -> Optional[str]:
    """The column (original spelling) whose lower-cased name is one of `names`; earlier names win,
    so the answer never depends on the order of the file's columns."""
    lowered = {str(c).lower(): c for c in columns}
    return next((lowered[n] for n in names if n in lowered), None)


def _is_aux_name(tokens: list) -> bool:
    return any(_AUX_NAME_PART.match(t) for t in tokens)


def _venue_scope_kind(label) -> str:
    """'multi' (all venues / NBBO), 'single' (one venue) or 'unknown' -- read from a scope value or
    a column name. A single-venue word wins over a multi-venue one."""
    words = set(_tokens(label))
    if words & SINGLE_VENUE_WORDS:
        return "single"
    if words & MULTI_VENUE_WORDS:
        return "multi"
    return "unknown"


def _spread_column_tier(name) -> Optional[str]:
    """'effective' | 'quoted' | 'generic' if `name` is a half-spread-in-bps column (multi-venue, not
    a statistic about it), else None. 'generic' = a half-spread column labelled neither way."""
    words = _tokens(name)
    text = "_".join(words)
    if (not {"bps", "bp"} & set(words) or not ("half_spread" in text or "halfspread" in text)
            or _is_aux_name(words) or _venue_scope_kind(name) == "single"):
        return None
    effective = any(w.startswith("eff") for w in words)
    quoted = any(w.startswith("quot") for w in words)
    if effective and quoted:
        return None                       # e.g. "quoted_minus_effective": ambiguous, not a measurement
    return "effective" if effective else "quoted" if quoted else "generic"


def _clean_symbols(s: pd.Series) -> pd.Series:
    """Upper-cased, stripped symbols; missing / blank ones stay missing (never become 'NAN')."""
    out = s.astype("string").str.strip().str.upper()
    return out.where(out.notna() & (out != ""))


def _to_dates(s: pd.Series) -> pd.Series:
    """Naive timestamps (NaT where unreadable). Text in any common format is fine; a bare number is
    accepted only as YYYYMMDD -- never as an epoch count, which would silently read 2025 as 1970."""
    if pd.api.types.is_numeric_dtype(s):
        as_text = s.map(lambda v: f"{int(v):08d}" if pd.notna(v) and float(v).is_integer() else None)
        return pd.to_datetime(as_text, format="%Y%m%d", errors="coerce")
    return pd.to_datetime(s, errors="coerce", format="mixed", utc=True).dt.tz_localize(None)


def _dev_mask(df: pd.DataFrame) -> pd.Series:
    """True for rows that belong to the DEVELOPMENT period, judged from whichever of these columns
    the table has: day type (not a current/snapshot/recent/holdout day), year (<= DEV_END's year)
    and date (<= DEV_END). A row whose year/date cannot be read counts as NOT development."""
    mask = pd.Series(True, index=df.index)
    day_col = _find_col(df.columns, DAY_TYPE_NAMES)
    if day_col is not None:
        is_snapshot = df[day_col].astype(str).str.lower().str.contains("|".join(NON_DEV_DAY_WORDS), regex=True, na=False)
        mask &= ~is_snapshot.astype(bool)
    year_col = _find_col(df.columns, ("year",))
    if year_col is not None:
        mask &= pd.to_numeric(df[year_col], errors="coerce") <= pd.Timestamp(DEV_END).year
    date_col = _find_col(df.columns, DATE_NAMES)
    if date_col is not None:
        when = _to_dates(df[date_col])
        if len(when) == 0 or when.notna().mean() >= 0.5:       # mostly real dates (not e.g. a day-of-month number)
            mask &= when <= pd.Timestamp(DEV_END)
    # FX-E5 / LA-holdout_leak-1 (D40): the liquidity study's group tables (step3b) name the period in
    # group_type / group / period columns and carry no date or year column. Post-2024 groups are NOT development.
    gtype_col = _find_col(df.columns, ("group_type", "grouptype"))
    group_col = _find_col(df.columns, ("group",))
    period_col = _find_col(df.columns, ("period",))
    if gtype_col is not None:
        mask &= ~df[gtype_col].astype(str).str.strip().str.lower().isin(NON_DEV_GROUP_TYPES).astype(bool)
    if group_col is not None:
        g = df[group_col].astype(str).str.strip().str.lower()
        mask &= ~g.isin(NON_DEV_GROUPS).astype(bool)
        # a group that is a plain year (2025, 2026, ...) or starts with one: development only up to DEV_END's year
        first_year = pd.to_numeric(g.str.extract(r"^((?:19|20)\d{2})")[0], errors="coerce")
        mask &= ~(first_year > pd.Timestamp(DEV_END).year).fillna(False).astype(bool)
    if period_col is not None:
        mask &= ~df[period_col].astype(str).str.strip().str.lower().isin(NON_DEV_GROUP_TYPES).astype(bool)
    return mask


def find_liquidity_tables(tables_dir: Optional[Path] = None) -> list:
    """results/tables/liquidity_*.csv from the multi-venue liquidity study, if the parallel job
    has produced any yet. Returns [] otherwise -- callers must treat the multi-venue cost variant
    as optional, never required (this job does not wait for or trigger that study)."""
    tables_dir = Path(tables_dir) if tables_dir is not None else TABLES
    if not tables_dir.exists():
        return []
    return sorted(tables_dir.glob("liquidity_*.csv"))


def summarize_multivenue_half_spreads(paths: list) -> tuple:
    """
    One multi-venue half-spread (bps) per name, from the liquidity study's tables.
    Returns (table, notes):
      table  one row per symbol: symbol, half_spread_bps, kind, n_values, files
             kind = 'effective' | 'generic' (half-spread column labelled neither effective nor
             quoted) | 'quoted' (a LABELLED FALLBACK, see rule 5)
      notes  plain-English lines on what was read / skipped (they go into the checkpoint)

    The study writes several rows per name (per day type and per year), so the rules are fixed
    and the answer never depends on row or file order:
      1. only half-spread-in-bps columns count (name has half_spread + bps); statistic columns such
         as *_std / *_p90 / *_n are ignored, and so are single-venue columns (xnas, xnys, ...);
      2. only DEVELOPMENT-period rows count -- year <= 2024, date <= 2024-12-31 and not a
         current_snapshot / recent day (the 2026 liquidity-only days);
      3. if the table has a scope / venue column, only its all-venue (NBBO / consolidated) rows count;
      4. missing, non-numeric and non-positive values (locked / crossed books) are dropped;
      5. per name, EFFECTIVE columns from ALL files are pooled first (HANDOFF asks for measured
         effective half-spreads); a 'generic' column is used only if there is no effective value,
         and a quoted one only if there is neither -- and then `kind` says so;
      6. the per-name value is the MEDIAN of the pooled values and must lie inside
         HALF_SPREAD_SANITY_RANGE_BPS (the same check load_half_spreads() applies), else ValueError.
    """
    tiers = ("effective", "generic", "quoted")                 # priority order (rule 5)
    pooled = {t: {} for t in tiers}                            # tier -> {SYMBOL: [bps, ...]}
    sources = {}                                               # (tier, SYMBOL) -> {file names}
    notes = []
    for path in sorted(Path(p) for p in paths):                # sorted: caller's order never matters
        try:
            header = list(pd.read_csv(path, nrows=0).columns)
        except Exception as exc:
            notes.append(f"{path.name}: skipped (unreadable: {type(exc).__name__})")
            continue
        sym_col = _find_col(header, SYMBOL_NAMES)
        spread_cols = {}                                       # {column: 'effective' | 'generic' | 'quoted'}
        for c in header:
            tier = _spread_column_tier(c)
            if tier is not None:
                spread_cols[c] = tier
        if sym_col is None or not spread_cols:
            continue                                           # not a spread table (depth, walk-the-book ...)
        scope_col = _find_col(header, SCOPE_NAMES)
        period_cols = [_find_col(header, names) for names in (DAY_TYPE_NAMES, ("year",), DATE_NAMES)]
        keep = {sym_col, *spread_cols, *[c for c in (scope_col, *period_cols) if c is not None]}
        try:
            df = pd.read_csv(path, usecols=[c for c in header if c in keep])   # only the columns we need
        except Exception as exc:
            notes.append(f"{path.name}: skipped (unreadable: {type(exc).__name__})")
            continue

        mask = _dev_mask(df)
        if scope_col is not None:
            is_multi = df[scope_col].map(_venue_scope_kind) == "multi"
            if not is_multi.any():
                notes.append(f"{path.name}: skipped (its {scope_col!r} column has no all-venue rows)")
                continue
            mask &= is_multi
        symbols = _clean_symbols(df[sym_col])
        used = []
        for col, tier in spread_cols.items():
            rows = pd.DataFrame({"sym": symbols[mask], "v": pd.to_numeric(df.loc[mask, col], errors="coerce")})
            rows = rows[rows["sym"].notna() & (rows["v"] > 0) & (rows["v"] < float("inf"))]
            for sym, value in zip(rows["sym"], rows["v"]):
                pooled[tier].setdefault(str(sym), []).append(float(value))
                sources.setdefault((tier, str(sym)), set()).add(path.name)
            if len(rows):
                used.append(f"{col} [{tier}]")
        period = "development period" if any(c is not None for c in period_cols) else \
            "NO year/date/day_type column, so ALL rows"
        venues = "all venues" if scope_col is not None else "no venue column"
        notes.append(f"{path.name}: {int(mask.sum())} of {len(df)} rows kept ({period}; {venues}); "
                     + (f"columns read: {', '.join(used)}" if used else "no usable spread values"))

    rows = []
    for sym in sorted({s for tier in tiers for s in pooled[tier]}):
        for tier in tiers:
            values = pooled[tier].get(sym)
            if values:
                rows.append({"symbol": sym, "half_spread_bps": float(statistics.median(values)), "kind": tier,
                             "n_values": len(values), "files": ";".join(sorted(sources[(tier, sym)]))})
                break
    table = pd.DataFrame(rows, columns=["symbol", "half_spread_bps", "kind", "n_values", "files"])
    lo, hi = HALF_SPREAD_SANITY_RANGE_BPS
    bad = table[(table["half_spread_bps"] < lo) | (table["half_spread_bps"] > hi)]
    if len(bad):
        shown = ", ".join(f"{r.symbol} {r.half_spread_bps:.4f} bps ({r.kind}, {r.files})" for r in bad.itertuples())
        raise ValueError(
            f"multi-venue half-spread(s) outside the plausible range [{lo}, {hi}] bps for a single US "
            f"equity: {shown}. Looks like the wrong column or units; refusing to use them. Fix the "
            "liquidity table, or delete it to run without the multi-venue variant.")
    return table, notes


def load_multivenue_half_spreads(paths: list) -> dict:
    """{SYMBOL: measured multi-venue half-spread in bps} -- see summarize_multivenue_half_spreads()
    for the aggregation rules (median of development-period, all-venue rows; effective preferred
    over quoted; plausible-range check)."""
    table, _notes = summarize_multivenue_half_spreads(paths)
    return {row.symbol: float(row.half_spread_bps) for row in table.itertuples()}


def multivenue_cost_model_from_table(base: CostModel, table: Optional[pd.DataFrame]) -> Optional[CostModel]:
    """`base` with half_spread_bps MERGED with the multi-venue spreads in `table` (every other term
    unchanged -- "do not change the primary cost model"), or None if there is no table / it is empty.

    Merges (`{**base.half_spread_bps, **measured}`) rather than replacing the whole dict (round-1
    review note): the liquidity study may measure only some names -- if it replaced the dict
    outright, every OTHER name would silently fall back to the 3 bp default instead of keeping its
    own data/half_spread.csv value. A name the study DID measure gets the measured value."""
    if table is None or not len(table):
        return None
    measured = {row.symbol: float(row.half_spread_bps) for row in table.itertuples()}
    return replace(base, half_spread_bps={**base.half_spread_bps, **measured})


def build_multivenue_cost_model(base: CostModel, tables_dir: Optional[Path] = None) -> Optional[CostModel]:
    """`base` with the multi-venue measured half-spreads swapped in (see
    multivenue_cost_model_from_table), or None if no liquidity_*.csv tables exist yet or none of
    them has a usable half-spread column. Raises ValueError if the measured spreads are implausible."""
    table, _notes = summarize_multivenue_half_spreads(find_liquidity_tables(tables_dir))
    return multivenue_cost_model_from_table(base, table)


def _multivenue_note(table: pd.DataFrame) -> str:
    """'MGM 0.90 (effective), RRR 4.20 (quoted fallback)' -- for runs.csv notes and the checkpoint."""
    label = {"effective": "effective", "generic": "unlabelled", "quoted": "quoted fallback"}
    return ", ".join(f"{r.symbol} {r.half_spread_bps:.2f} ({label[r.kind]})" for r in table.itertuples())


# ---- walk-the-book table -----------------------------------------------------------------------
def _notional_column(columns) -> Optional[str]:
    """First column that holds an order size in dollars ('notional', 'order_usd', 'size_usd' ...)."""
    for c in columns:
        words = set(_tokens(c))
        if {"depth", "adv", "volume"} & words:
            continue                                           # a depth / volume column, not an order size
        is_order_size = ("order" in words and bool({"usd", "dollars", "size"} & words)) or {"size", "usd"} <= words
        if "notional" in words or is_order_size:
            return c
    return None


def _walk_cost_columns(columns, walk_named_file: bool = False) -> list:
    """Columns holding a MEASURED walk-the-book cost in bps: the name says walk or measured (or,
    inside a file whose own name says walk, simply cost / slippage), plus bps -- never model
    output, errors or statistics about them."""
    wanted = {"walk", "measured"} | ({"cost", "slippage"} if walk_named_file else set())
    out = []
    for c in columns:
        words = set(_tokens(c))
        if {"bps", "bp"} & words and wanted & words and not _is_aux_name(list(words)):
            out.append(c)
    return out


def _to_dollars(s: pd.Series) -> pd.Series:
    """Order sizes as dollars: numbers pass through; text such as '$100k', '2.5M', '1,000,000' is understood."""
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_numeric(s, errors="coerce")
    text = s.astype("string").str.strip().str.lower().str.replace(r"[$,\s]", "", regex=True)
    scale = text.str[-1:].map({"k": 1e3, "m": 1e6, "b": 1e9}).fillna(1.0).astype(float)
    return pd.to_numeric(text.str.rstrip("kmb"), errors="coerce") * scale


def _parse_walk_table(df: pd.DataFrame, file_name: str = "") -> Optional[pd.DataFrame]:
    """A liquidity table -> tidy walk-the-book table, or None if it is not one. Output columns:
    symbol, notional, <every other column of the table, unchanged>, measured_cost_bps. If the table
    has one cost column per scope (wide), it is turned into one row per scope with the original
    column name in `cost_basis`, so no scope is silently picked over another. `file_name` (optional)
    lets a file called ...walk... use plain cost_bps / slippage_bps columns."""
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()]
    sym_col, notional_col = _find_col(df.columns, SYMBOL_NAMES), _notional_column(df.columns)
    cost_cols = _walk_cost_columns(df.columns, walk_named_file="walk" in file_name.lower())
    if sym_col is None or notional_col is None or not cost_cols:
        return None
    df = df.rename(columns={sym_col: "symbol", notional_col: "notional"})
    df = df.loc[:, ~df.columns.duplicated()]
    if len(cost_cols) == 1:
        out = df.rename(columns={cost_cols[0]: "measured_cost_bps"})
    else:
        id_cols = [c for c in df.columns if c not in cost_cols]
        basis = "cost_basis" if "cost_basis" not in id_cols else "walk_cost_column"
        out = (df.melt(id_vars=id_cols, value_vars=cost_cols, var_name=basis,
                        value_name="measured_cost_bps", ignore_index=False)
                 .sort_index(kind="stable"))
    out["symbol"] = _clean_symbols(out["symbol"])
    out["notional"] = _to_dollars(out["notional"])
    out["measured_cost_bps"] = pd.to_numeric(out["measured_cost_bps"], errors="coerce")
    out = out[out["symbol"].notna() & out["notional"].notna() & out["measured_cost_bps"].notna()].copy()
    if out.empty:
        return None
    out["symbol"] = out["symbol"].astype(str)
    out["notional"] = out["notional"].astype(float)
    extras = [c for c in out.columns if c not in ("symbol", "notional", "measured_cost_bps")]
    return out[["symbol", "notional", *extras, "measured_cost_bps"]].reset_index(drop=True)


def find_walk_the_book_table(tables_dir: Optional[Path] = None) -> Optional[pd.DataFrame]:
    """
    Best-effort: the first liquidity_*.csv that looks like a per-(symbol, notional) measured ("walk
    the book") execution-cost table, parsed by `_parse_walk_table` (files with "walk" in their name
    are tried first). The schema is not finalized by the (separate) liquidity study, so this is
    deliberately forgiving and returns None rather than guessing. Only used for the optional
    "cost-model-vs-walk-the-book" comparison.
    """
    paths = sorted(find_liquidity_tables(tables_dir), key=lambda p: ("walk" not in p.name.lower(), p.name))
    for path in paths:
        try:
            parsed = _parse_walk_table(pd.read_csv(path), file_name=path.name)
        except Exception:
            continue
        if parsed is not None:
            return parsed
    return None


def _row_asof(row: pd.Series) -> Optional[pd.Timestamp]:
    """Date at which to read sigma/ADV for one walk-the-book row: its own `date` if the table has
    one; else July 1 of its `year` (a mid-year proxy for year-level rows); else None (the caller
    then uses its single reference date)."""
    for name in DATE_NAMES:
        if name in row.index and pd.notna(row[name]):
            when = _to_dates(pd.Series([row[name]])).iloc[0]
            if pd.notna(when):
                return pd.Timestamp(when).normalize()
    if "year" in row.index:
        year = pd.to_numeric(row["year"], errors="coerce")
        if pd.notna(year):
            return pd.Timestamp(year=int(year), month=7, day=1)
    return None


def compare_cost_model_vs_walk_the_book(cost_model: CostModel, walk_df: pd.DataFrame,
                                         sigma_adv_by_symbol: dict,
                                         sigma_adv_at: Optional[Callable] = None) -> pd.DataFrame:
    """
    For each row of the measured walk-the-book table: the model-implied cost of ONE side
    (CostModel.side_cost, in bps) vs the measured cost, and the difference.

    * Every other column of `walk_df` (day type, year, venue scope ...) is carried through,
      between `notional` and the cost columns, so rows stay distinguishable.
    * sigma / ADV: if `sigma_adv_at(sym, date) -> (sigma_daily, adv_dollars)` is given, a row with
      its own `date` (or a `year`, read at July 1) uses sigma/ADV as of that date, i.e. the
      measured day's own conditions; other rows use `sigma_adv_by_symbol` {SYM: (sigma, adv)}.
      Unavailable sigma/ADV (NaN) means no impact term -- the columns sigma_daily / adv_dollars
      show it.
    * model_cost_bps INCLUDES the exchange fee (fee_bps); the measured walk-the-book cost is
      against the mid and has no fee. So diff_bps = model - measured reads about fee_bps too HIGH;
      model_cost_ex_fee_bps / diff_ex_fee_bps are the like-for-like version.
    """
    new_cols = ["model_cost_bps", "measured_cost_bps", "diff_bps", "model_cost_ex_fee_bps",
                "diff_ex_fee_bps", "sigma_daily", "adv_dollars", "sigma_adv_asof"]
    extras = [c for c in walk_df.columns if c not in ("symbol", "notional", "measured_cost_bps")]
    renamed = {c: (f"src_{c}" if c in new_cols else c) for c in extras}      # never overwrite our columns
    nan_pair = (float("nan"), float("nan"))
    cache, rows = {}, []
    for _, r in walk_df.iterrows():
        sym = str(r["symbol"]).strip().upper()
        notional = _to_dollars(pd.Series([r["notional"]])).iloc[0]
        measured = pd.to_numeric(r["measured_cost_bps"], errors="coerce")
        if pd.isna(notional) or pd.isna(measured):
            continue
        asof = _row_asof(r) if sigma_adv_at is not None else None
        if asof is not None:
            if (sym, asof) not in cache:
                cache[(sym, asof)] = sigma_adv_at(sym, asof)
            sigma, adv = cache[(sym, asof)]
        else:
            sigma, adv = sigma_adv_by_symbol.get(sym, nan_pair)
        model_bps = cost_model.side_cost(sym, float(notional), sigma, adv) * 1e4
        row = {"symbol": sym, "notional": float(notional)}
        row.update({renamed[c]: r[c] for c in extras})
        row.update(model_cost_bps=model_bps, measured_cost_bps=float(measured), diff_bps=model_bps - float(measured),
                   model_cost_ex_fee_bps=model_bps - cost_model.fee_bps,
                   diff_ex_fee_bps=model_bps - cost_model.fee_bps - float(measured),
                   sigma_daily=sigma, adv_dollars=adv, sigma_adv_asof=asof)
        rows.append(row)
    return pd.DataFrame(rows, columns=["symbol", "notional", *renamed.values(), *new_cols])


def summarize_walk_compare(cmp_df: pd.DataFrame) -> pd.DataFrame:
    """Compact view of a (possibly thousands of rows) comparison for the checkpoint: the median
    model / measured / difference per (symbol, notional[, venue scope]) over DEVELOPMENT-period rows
    (D40: 2025-26 rows never count, and there is no 'all rows' fallback), with the number of rows behind each line."""
    if not len(cmp_df):
        return pd.DataFrame()
    dev = _dev_mask(cmp_df)
    if not dev.any():          # FX-E5: never fall back to "all rows" -- a table with no development row has no dev check
        return pd.DataFrame()
    used = cmp_df[dev]
    keys = ["symbol", "notional"] + [c for c in ("scope", "venue", "venues", "venue_scope", "book_scope",
                                                  "cost_basis", "walk_cost_column") if c in used.columns]
    values = ["model_cost_bps", "measured_cost_bps", "diff_bps", "diff_ex_fee_bps"]
    grouped = used.groupby(keys, dropna=False)
    out = grouped[values].median().reset_index()
    out.insert(len(keys), "n_rows", grouped.size().to_numpy())
    return out


def _accepts_date(fn: Callable) -> bool:
    """True if `fn` can be called as fn(sym, date); otherwise it is called as fn(sym)."""
    try:
        params = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        return False
    if any(p.kind is p.VAR_POSITIONAL for p in params):
        return True
    return len([p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]) >= 2


def _sigma_adv_getter(prices, sigma_adv_fn: Optional[Callable] = None) -> Callable:
    """(sym, date) -> (sigma_daily, adv_dollars) from `sigma_adv_fn` (tests inject one; it may take
    (sym) or (sym, date)) or else `prices.sigma_adv(sym, date)` (the 60 sessions strictly before
    `date`). A lookup that fails -- no price history, or `prices` is a bare sentinel in a test --
    gives (nan, nan), which CostModel.side_cost treats as "impact unavailable" instead of crashing
    the whole comparison over one bad / missing symbol."""
    with_date = sigma_adv_fn is not None and _accepts_date(sigma_adv_fn)

    def get(sym, when):
        try:
            if sigma_adv_fn is None:
                pair = prices.sigma_adv(sym, when)
            else:
                pair = sigma_adv_fn(sym, when) if with_date else sigma_adv_fn(sym)
            sigma, adv = pair
            return (float(sigma), float(adv))
        except Exception:                                      # includes a malformed return value
            return (float("nan"), float("nan"))

    return get


def build_sigma_adv_lookup(symbols: list, prices, reference_date,
                            sigma_adv_fn: Optional[Callable] = None) -> dict:
    """{SYMBOL: (sigma_daily, adv_dollars)} as of one `reference_date`, for
    `compare_cost_model_vs_walk_the_book()`'s per-symbol fallback (see `_sigma_adv_getter`)."""
    get = _sigma_adv_getter(prices, sigma_adv_fn)
    return {sym: get(sym, reference_date) for sym in symbols}


# =================================================================================================
# Engine wrapper (injectable) + per-config evaluation
# =================================================================================================
def run_cost_variant(trades: list, legs: LegSpec, prices, cost_model: CostModel,
                      base_notional: float = BASE_NOTIONAL, sample: str = "dev",
                      run_trades_fn: Optional[Callable] = None):
    """Thin, injectable wrapper around engine.run_trades (default) so tests can hand in a FAKE
    run_trades_fn returning the notes/ENGINE_SPEC.md BacktestResult shape, without needing
    src.lib.engine itself to be correct yet (see module docstring)."""
    fn = run_trades_fn or _engine_run_trades
    return fn(trades, legs, prices, cost_model, base_notional=base_notional, sample=sample)


def _result_series(result) -> tuple:
    """(daily_net_ret, trade_net_ret [non-skipped only]) Series out of a BacktestResult, tolerant
    of an empty result (0 trades, or every trade skipped/out of sample)."""
    daily = result.daily["net_ret"] if len(result.daily) else pd.Series(dtype=float)
    if len(result.trades):
        ok = result.trades["skipped_reason"] == ""
        trade = result.trades.loc[ok, "net_ret"]
    else:
        trade = pd.Series(dtype=float)
    return daily, trade


def evaluate_config(key: str, trades: list, legs: LegSpec, prices, base_cost_model: CostModel,
                     base_notional: float = BASE_NOTIONAL, sample: str = "dev",
                     run_trades_fn: Optional[Callable] = None,
                     multivenue_cost_model: Optional[CostModel] = None) -> dict:
    """
    Run one Step-2 config's `trades` (a single sleeve/variant key, e.g. "A" or "B_live") through
    every cost scenario Step 3 needs, reusing each engine call across both outputs:
      - the fee/spread/impact/borrow ABLATION LADDER (gross -> fee -> fee_spread ->
        fee_spread_impact -> full) -> cost_breakdown_row (fee/spread/impact/borrow attribution);
      - gross, full ("net"), and the two HANDOFF sensitivities (spread_mult=2.0, impact_k=1.0),
        plus the multi-venue variant if `multivenue_cost_model` is given -> sleeves_net_rows
        (one row per cost scenario, metrics.summarize() on that scenario's net_ret).
    Returns {"sleeves_net_rows": [dict, ...], "cost_breakdown_row": dict}.
    """
    ladder = _ablation_ladder(base_cost_model)
    sens = _sensitivity_models(base_cost_model)
    variants = {**ladder, **sens}
    if multivenue_cost_model is not None:
        variants["multivenue"] = multivenue_cost_model

    results = {
        name: run_cost_variant(trades, legs, prices, cm, base_notional=base_notional,
                                sample=sample, run_trades_fn=run_trades_fn)
        for name, cm in variants.items()
    }

    # ---- sleeves_net rows: gross, full("net"), sensitivities, multivenue -----------------------
    display_name = {"gross": "gross", "full": "net", "spread2x": "net_spread2x",
                     "impact1": "net_impact1", "multivenue": "net_multivenue"}
    sleeves_net_rows = []
    for internal, shown in display_name.items():
        if internal not in results:
            continue
        daily, trade = _result_series(results[internal])
        stats = summarize(daily, trade)
        stats["cost_variant"] = shown
        sleeves_net_rows.append(stats)

    # ---- cost breakdown: exact ladder-difference attribution (see module docstring) ------------
    def _mean_cost_ret(name: str) -> float:
        # cost_ret isn't in `trade` (summarize's trade_ret is net_ret) -- take it from the raw
        # (non-skipped) trades table directly so this doesn't depend on summarize()'s columns.
        df = results[name].trades
        if not len(df):
            return float("nan")
        ok = df.loc[df["skipped_reason"] == "", "cost_ret"]
        return float(ok.mean()) if len(ok) else float("nan")

    def _total_cost_usd(name: str) -> float:
        df = results[name].trades
        if not len(df):
            return 0.0
        ok = df["skipped_reason"] == ""
        return float((df.loc[ok, "cost_ret"] * df.loc[ok, "weight"].abs() * base_notional).sum())

    fee = -_mean_cost_ret("fee")
    spread = -(_mean_cost_ret("fee_spread") - _mean_cost_ret("fee"))
    impact = -(_mean_cost_ret("fee_spread_impact") - _mean_cost_ret("fee_spread"))
    borrow = -(_mean_cost_ret("full") - _mean_cost_ret("fee_spread_impact"))
    fee_usd = -_total_cost_usd("fee")
    spread_usd = -(_total_cost_usd("fee_spread") - _total_cost_usd("fee"))
    impact_usd = -(_total_cost_usd("fee_spread_impact") - _total_cost_usd("fee_spread"))
    borrow_usd = -(_total_cost_usd("full") - _total_cost_usd("fee_spread_impact"))

    n_trades = int((results["full"].trades["skipped_reason"] == "").sum()) if len(results["full"].trades) else 0
    cost_breakdown_row = {
        "n_trades": n_trades,
        "fee_bps": fee * 1e4, "spread_bps": spread * 1e4, "impact_bps": impact * 1e4, "borrow_bps": borrow * 1e4,
        "total_cost_bps": (fee + spread + impact + borrow) * 1e4,
        "fee_usd": fee_usd, "spread_usd": spread_usd, "impact_usd": impact_usd, "borrow_usd": borrow_usd,
        "total_cost_usd": fee_usd + spread_usd + impact_usd + borrow_usd,
    }
    return {"sleeves_net_rows": sleeves_net_rows, "cost_breakdown_row": cost_breakdown_row}


# =================================================================================================
# Trade-building entry point (fix #3) -- every src.step2_sleeves.CONFIGS entry, with its own legs
# =================================================================================================
def build_all_sleeves(md: pd.DataFrame, configs: Optional[list] = None) -> tuple:
    """
    `main()`'s trade-building entry point: (trades_by_key, skip_log) -- the SAME shape as
    `src.lib.sleeves.build_all_sleeves()` (so this stays a drop-in monkeypatch target for tests),
    but covers EVERY `src.step2_sleeves.CONFIGS` entry (however many Step 2 defines: today 3
    primary + the variants -- the original `src.lib.sleeves.build_all_sleeves()` only ever covered
    6 of them) by calling `step2_sleeves.build_trades(cfg, md)` for each one, so every config's
    trades come from EXACTLY the same builder and filters (MGM-bid exclusion, COVID variants) Step 2
    itself used -- never a separate, possibly-diverging copy, so costs land on the very trades Step
    2 reports. Pass `configs` to build only those. `skip_log` is always [] here --
    step2_sleeves.build_trades() doesn't thread one through; per-reason skip counts are Step 2's
    own concern (see its checkpoint/sleeves_gross.csv).
    """
    configs = configs if configs is not None else step2_sleeves.CONFIGS
    trades_by_key = {cfg["name"]: step2_sleeves.build_trades(cfg, md) for cfg in configs}
    return trades_by_key, []


def _legs_for_key(key: str, config_by_name: dict) -> LegSpec:
    """LegSpec for one trades_by_key entry: the matching src.step2_sleeves.CONFIGS entry's OWN
    legs (`step2_sleeves.build_legs(cfg)`) -- so e.g. A_spy_beta's SPY beta-neutral hedge is
    costed as itself, not force-fit to the primary EW(RRR,BYD) dollar hedge (fix #3). Falls back
    to the HANDOFF primary basket/hedge (`primary_legs()`) only for a key with no matching config
    (e.g. a test's hand-built trades_by_key using a name outside step2_sleeves.CONFIGS)."""
    cfg = config_by_name.get(key)
    return step2_sleeves.build_legs(cfg) if cfg is not None else primary_legs()


# =================================================================================================
# runs.csv logging, checkpoint, main
# =================================================================================================
def _log_rows(sleeve: str, key: str, primary: bool, sleeves_net_rows: list,
              mv_spreads: Optional[dict] = None, mv_note: str = "") -> None:
    """One results/runs.csv row per cost scenario (step='step3'); mean_trade_gross is only
    meaningful for the gross row, mean_trade_net for every costed row. The multi-venue row also
    records which half-spreads it used (params + notes), so runs.csv alone says what was run."""
    for row in sleeves_net_rows:
        variant_metrics = dict(row)
        is_gross = row["cost_variant"] == "gross"
        variant_metrics["mean_trade_gross"] = row.get("mean_trade") if is_gross else ""
        variant_metrics["mean_trade_net"] = "" if is_gross else row.get("mean_trade")
        params = {"config": key, "cost_variant": row["cost_variant"]}
        notes = f"Step 3 cost model ({row['cost_variant']}), config={key}"
        if row["cost_variant"] == "net_multivenue" and mv_spreads is not None:
            params["half_spread_bps"] = mv_spreads
            notes += f"; multi-venue half-spreads (bps): {mv_note}"
        log_run(step="step3", sleeve=sleeve, variant=f"{key}:{row['cost_variant']}",
                params=params, sample="dev",
                metrics=variant_metrics, primary=bool(primary and row["cost_variant"] == "net"),
                notes=notes)


def write_checkpoint(sleeves_net_df: pd.DataFrame, cost_breakdown_df: pd.DataFrame,
                     has_multivenue: bool, walk_compare_df: Optional[pd.DataFrame] = None,
                     out_path: Optional[Path] = None, *, multivenue_table: Optional[pd.DataFrame] = None,
                     multivenue_notes: Optional[list] = None, multivenue_error: Optional[str] = None,
                     liquidity_tables: Optional[list] = None, walk_notes: Optional[list] = None,
                     walk_error: Optional[str] = None, cost_model_note: Optional[str] = None) -> Path:
    """results/checkpoint_step3.md: which configs are primary vs variant (read from the data
    itself, via each row's own `primary` flag -- not a hard-coded list), gross-vs-net Sharpe per
    config, the cost breakdown, what the multi-venue liquidity variant used (or why it did not run),
    and the cost-model-vs-walk-the-book comparison if one was produced. The keyword-only
    arguments are optional extras `main()` fills in; the first five are the original interface."""
    out_path = Path(out_path) if out_path is not None else CHECKPOINT_MD
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines = ["# Step 3 checkpoint: costs", ""]
    if cost_model_note:
        lines += [cost_model_note, ""]
    if len(sleeves_net_df) and "primary" in sleeves_net_df.columns:
        primary_names = sorted(set(sleeves_net_df.loc[sleeves_net_df["primary"], "config"]))
        variant_names = sorted(set(sleeves_net_df["config"]) - set(primary_names))
    else:
        primary_names, variant_names = [], []
    lines.append("Primary configs (src.step2_sleeves.CONFIGS, primary=True): "
                  + (", ".join(primary_names) if primary_names else "(none evaluated)") + ".")
    lines.append("Variant configs (primary=False; every row is also logged to results/runs.csv): "
                  + (", ".join(variant_names) if variant_names else "(none evaluated)") + ".")
    lines.append("")
    lines.append("## Gross vs net per config (Sharpe)")
    pivot_cols = [c for c in ("gross", "net", "net_spread2x", "net_impact1", "net_multivenue")
                  if c in set(sleeves_net_df.get("cost_variant", []))]
    if len(sleeves_net_df):
        # unstack (not pivot_table) so a config whose Sharpe is NaN -- e.g. too few trades -- still
        # shows up as a row of NaN instead of silently disappearing from the checkpoint.
        piv = (sleeves_net_df.set_index(["sleeve", "config", "primary", "cost_variant"])["sharpe"]
               .unstack("cost_variant").reindex(columns=pivot_cols))
        lines.append(piv.round(3).to_string())
    else:
        lines.append("(no configs evaluated)")
    lines.append("")
    lines.append("## Cost breakdown (mean per trade, round trip over all legs, in bps of the trade's "
                  "|weight| x base notional)")
    if len(cost_breakdown_df):
        show = cost_breakdown_df[["sleeve", "config", "primary", "n_trades", "fee_bps", "spread_bps",
                                   "impact_bps", "borrow_bps", "total_cost_bps"]]
        lines.append(show.round(3).to_string(index=False))
    else:
        lines.append("(no configs evaluated)")
    lines.append("")

    lines.append("## Multi-venue liquidity study")
    label = {"effective": "effective", "generic": "unlabelled", "quoted": "quoted (fallback)"}
    if has_multivenue:
        lines.append("results/tables/liquidity_*.csv found -- `net_multivenue` above re-costs the SAME trades "
                      "with measured multi-venue half-spreads per name (the primary cost model is unchanged: "
                      "fee, impact and borrow are identical). Per name: the median over development-period "
                      "(<= " + DEV_END + "), all-venue rows; EFFECTIVE half-spreads are preferred and a quoted "
                      "one is used only for a name with no effective value (marked 'quoted (fallback)').")
        if multivenue_table is not None and len(multivenue_table):
            show = multivenue_table.assign(kind=multivenue_table["kind"].map(label))
            lines.append("")
            lines.append(show.round(3).to_string(index=False))
    elif multivenue_error:
        lines.append("results/tables/liquidity_*.csv found, but the multi-venue variant was NOT run: "
                      + multivenue_error + " -- fix or remove that table and re-run this script.")
    elif liquidity_tables:
        lines.append("results/tables/liquidity_*.csv found (" + ", ".join(Path(p).name for p in liquidity_tables)
                      + ") but none has a usable multi-venue half-spread column -- `net_multivenue` was not run.")
    else:
        lines.append("No results/tables/liquidity_*.csv yet (the multi-venue liquidity study, "
                      "docs/DECISIONS.md D14, is a separate in-progress job) -- net_multivenue "
                      "and the cost-model-vs-walk-the-book comparison are pending its output; "
                      "re-run this script once it has produced its tables.")
    for note in (multivenue_notes or []):
        lines.append("- " + note)
    lines.append("")

    lines.append("## Cost model vs walk-the-book (measured)")
    if walk_compare_df is not None and len(walk_compare_df):
        lines.append("results/tables/cost_model_vs_walk_the_book.csv has every row; below are the medians per "
                      "(symbol, notional[, venue scope]) over development-period rows. Figures are bps for ONE "
                      "side of one name. Positive diff = the cost model OVERSTATES the measured cost.")
        lines.append("- Fee bias: model_cost_bps is the PRIMARY cost model, which INCLUDES the 1 bp fee, while the "
                      "measured walk-the-book cost is against the mid and includes no fee. diff_bps therefore reads "
                      "about 1 bp too HIGH; diff_ex_fee_bps is the like-for-like difference.")
        for note in (walk_notes or []):
            lines.append("- " + note)
        lines.append("")
        lines.append(summarize_walk_compare(walk_compare_df).round(3).to_string(index=False))
    elif walk_error:
        lines.append("A walk-the-book table was found but the comparison FAILED: " + walk_error)
    elif liquidity_tables or has_multivenue:
        lines.append("results/tables/liquidity_*.csv exist but none of them look like a "
                      "walk-the-book table (need symbol / notional / *walk*-or-*measured*-bps "
                      "columns) -- comparison skipped.")
    else:
        lines.append("No walk-the-book table yet (needs a results/tables/liquidity_*.csv with "
                      "symbol / notional / measured-execution-cost-bps columns).")
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def main(model_data_path: Optional[Path] = None, run_trades_fn: Optional[Callable] = None,
         prices=None, output_dir: Optional[Path] = None, tables_dir: Optional[Path] = None,
         checkpoint_path: Optional[Path] = None, log_runs: bool = True,
         configs: Optional[list] = None, walk_compare_reference_date=None,
         sigma_adv_fn: Optional[Callable] = None) -> dict:
    """
    Build every `src.step2_sleeves.CONFIGS` entry (or just the `configs` you pass) and run each
    through every cost scenario Step 3 needs, each with ITS OWN legs (`step2_sleeves.build_legs(cfg)`,
    not one hard-coded LegSpec reused for every config). Writes <output_dir>/sleeves_net.csv and
    <output_dir>/cost_breakdown.csv; when the (optional) multi-venue liquidity study's tables exist
    also <output_dir>/step3_multivenue_half_spreads.csv and <output_dir>/cost_model_vs_walk_the_book.csv;
    writes <checkpoint_path>; logs every scenario to results/runs.csv (unless log_runs=False).

    Every argument defaults to the real module/file/function it names; tests pass fakes/tmp paths
    instead -- trade-building stays behind the separate, monkeypatchable `build_all_sleeves(md)`
    for exactly that reason. `tables_dir` controls ONLY where the liquidity_*.csv tables are looked
    for, independent of `output_dir` (where this script's own tables are written).

    The multi-venue variant and the walk-the-book comparison are optional extras: if their tables
    are unusable (implausible spreads, unreadable file ...) the reason goes into the checkpoint and
    a warning, and the primary outputs are still written.

    Walk-the-book sigma/ADV: `sigma_adv_fn` (sym) or (sym, date) overrides `prices.sigma_adv`.
    By default each measured row is read as of its own date (or year); rows with neither use the
    END OF THE DEVELOPMENT SAMPLE (config.DEV_END), never today. Pass `walk_compare_reference_date`
    to force one date for every row.
    """
    md = load_model_data(model_data_path)
    subset_requested = configs is not None
    configs = configs if subset_requested else step2_sleeves.CONFIGS
    config_by_name = {c["name"]: c for c in configs}
    prices = prices if prices is not None else PriceStore()
    base_cost = default_cost_model()
    out_dir = Path(output_dir) if output_dir is not None else TABLES
    liquidity_tables = find_liquidity_tables(tables_dir)

    # ---- optional: multi-venue half-spread variant (never allowed to block the primary outputs) ---
    mv_cost, mv_table, mv_notes, mv_error = None, None, [], None
    if liquidity_tables:
        try:
            mv_table, mv_notes = summarize_multivenue_half_spreads(liquidity_tables)
            mv_cost = multivenue_cost_model_from_table(base_cost, mv_table)
        except Exception as exc:
            mv_error = f"{type(exc).__name__}: {exc}"
            warnings.warn(f"step3: multi-venue half-spread variant NOT run -- {mv_error}", stacklevel=2)
    mv_spreads = mv_note = None
    if mv_cost is not None:
        mv_table = mv_table.assign(primary_bps=[base_cost.half_spread_bps.get(s, base_cost.default_half_spread_bps)
                                                for s in mv_table["symbol"]])[
            ["symbol", "half_spread_bps", "kind", "n_values", "primary_bps", "files"]]
        mv_spreads = dict(zip(mv_table["symbol"], mv_table["half_spread_bps"]))
        mv_note = _multivenue_note(mv_table)

    # ---- trades: every requested config, each built exactly as Step 2 builds it -----------------
    if subset_requested and "configs" in inspect.signature(build_all_sleeves).parameters:
        trades_by_key, _skip_log = build_all_sleeves(md, configs=configs)
    else:
        trades_by_key, _skip_log = build_all_sleeves(md)
    if subset_requested:
        trades_by_key = {k: v for k, v in trades_by_key.items() if k in config_by_name}

    sleeves_net_rows, cost_breakdown_rows = [], []
    for key, trades in trades_by_key.items():
        cfg = config_by_name.get(key)
        legs = _legs_for_key(key, config_by_name)
        sleeve = cfg["sleeve"] if cfg is not None else (trades[0].sleeve if trades else key[0])
        primary = bool(cfg["primary"]) if cfg is not None else (key in PRIMARY_KEYS)
        out = evaluate_config(key, trades, legs, prices, base_cost, run_trades_fn=run_trades_fn,
                               multivenue_cost_model=mv_cost)
        for row in out["sleeves_net_rows"]:
            row.update(sleeve=sleeve, config=key, primary=primary)
        sleeves_net_rows.extend(out["sleeves_net_rows"])
        out["cost_breakdown_row"].update(sleeve=sleeve, config=key, primary=primary)
        cost_breakdown_rows.append(out["cost_breakdown_row"])
        if log_runs:
            _log_rows(sleeve, key, primary, out["sleeves_net_rows"], mv_spreads=mv_spreads, mv_note=mv_note or "")

    sleeves_net_df = pd.DataFrame(sleeves_net_rows)
    cost_breakdown_df = pd.DataFrame(cost_breakdown_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    sleeves_net_df.to_csv(out_dir / "sleeves_net.csv", index=False)
    cost_breakdown_df.to_csv(out_dir / "cost_breakdown.csv", index=False)
    if mv_cost is not None:
        mv_table.to_csv(out_dir / MULTIVENUE_SPREADS_CSV.name, index=False)

    # ---- optional: cost model vs walk-the-book (only if the liquidity study produced a table) -----
    walk_compare_df, walk_notes, walk_error = None, [], None
    if liquidity_tables:
        try:
            walk_df = find_walk_the_book_table(tables_dir=tables_dir)
            if walk_df is not None and len(walk_df):
                forced = walk_compare_reference_date is not None
                reference = pd.Timestamp(walk_compare_reference_date) if forced else pd.Timestamp(DEV_END)
                symbols = sorted(walk_df["symbol"].astype(str).str.upper().unique())
                by_symbol = build_sigma_adv_lookup(symbols, prices, reference, sigma_adv_fn=sigma_adv_fn)
                walk_compare_df = compare_cost_model_vs_walk_the_book(
                    base_cost, walk_df, by_symbol,
                    sigma_adv_at=None if forced else _sigma_adv_getter(prices, sigma_adv_fn))
                walk_compare_df.to_csv(out_dir / WALK_COMPARE_CSV.name, index=False)
                walk_notes.append(
                    f"sigma and ADV (60 sessions strictly before the date): all rows as of {reference.date()}."
                    if forced else
                    f"sigma and ADV (60 sessions strictly before the date) are read as of each row's own date; "
                    f"year-only rows use July 1 of that year; rows with neither use {reference.date()} "
                    f"(end of the development sample), never today.")
                n_missing = int((walk_compare_df["sigma_daily"].isna() | walk_compare_df["adv_dollars"].isna()).sum())
                if n_missing:
                    walk_notes.append(f"{n_missing} of {len(walk_compare_df)} rows had no sigma/ADV available, so "
                                      "their model cost has no impact term.")
        except Exception as exc:
            walk_error = f"{type(exc).__name__}: {exc}"
            warnings.warn(f"step3: cost-model-vs-walk-the-book comparison FAILED -- {walk_error}", stacklevel=2)

    cp_path = write_checkpoint(sleeves_net_df, cost_breakdown_df, has_multivenue=mv_cost is not None,
                                walk_compare_df=walk_compare_df,
                                out_path=(checkpoint_path if checkpoint_path is not None else CHECKPOINT_MD),
                                multivenue_table=mv_table if mv_cost is not None else None,
                                multivenue_notes=mv_notes, multivenue_error=mv_error,
                                liquidity_tables=liquidity_tables, walk_notes=walk_notes, walk_error=walk_error,
                                cost_model_note=_describe_cost_model(base_cost))
    return {"sleeves_net": sleeves_net_df, "cost_breakdown": cost_breakdown_df,
            "checkpoint": cp_path, "walk_compare": walk_compare_df,
            "multivenue_spreads": mv_table if mv_cost is not None else None, "multivenue_error": mv_error}


if __name__ == "__main__":
    result = main()
    print(f"Wrote {TABLES / 'sleeves_net.csv'}, {TABLES / 'cost_breakdown.csv'} and {result['checkpoint']}")
