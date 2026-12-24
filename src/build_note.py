"""
build_note.py -- builds the QUANT NOTE, the judged deliverable of the hackathon (docs/quant_note.pdf).

WHAT THIS DOES (plain English)
  The note is ASSEMBLED, never typed.  The words live in short Markdown files (docs/quant_note/sections/NN_*.md).
  Every number in those words is a placeholder such as {{headline.combined.sharpe_is|f2}}.  This script looks each
  placeholder up in the results files (results/headline/headline.json, results/runs.csv, results/tables/*.csv, ...), so
  the note can never disagree with the code.  A number that does not exist yet is printed as a bright [PENDING:key]
  marker instead of a guess.  Tables and charts are generated from the same files (matplotlib).  The HTML is printed
  to PDF by Microsoft Edge in headless mode and pymupdf counts the pages: the MAIN BODY must be at most 5 pages
  (References and the Appendix start on new pages and are counted separately), otherwise the build fails.

  Extra guards: citations are numbered in order of first use and every reference needs a URL and an access date;
  numbers that look hand-typed are listed; the text is scanned for API-key patterns; the hackathon checklist
  (notes/RUBRIC.md, items 1-9) is printed with PASS / PENDING / FAIL; and docs/quant_note/expected_numbers.json is
  written from results/headline/headline.json so that `python -m src.reproduce --check` can compare a fresh run
  with the numbers the note shows.

READS   docs/quant_note/{sections/*.md, meta.json, spec.json, numbers_map.json, references.json, template.html, style.css}
        results/headline/*, results/runs.csv, results/tables/*.csv, data/*.csv   (never anything dated 2025 or later
        unless results/headline/headline.json itself contains the holdout block that src.reproduce wrote)
WRITES  docs/quant_note.pdf, docs/quant_note/expected_numbers.json, docs/quant_note/_build/* (html, figures, report)

Run from the project root:
    python -m src.build_note                  # real build; pending markers allowed; page limit enforced
    python -m src.build_note --strict         # final build: also fails on pending markers / unresolved citations
    python -m src.build_note --fixture        # layout estimate with SYNTHETIC numbers (never written to docs/quant_note.pdf)
    python -m src.build_note --estimate       # real numbers, filler text for sections that do not exist yet: does it fit 5 pages?
    python -m src.build_note --html-only      # skip Edge / the PDF
"""
from __future__ import annotations

import src  # noqa: F401  (importing anything from src installs the 4 GB memory guard, see src/_memguard.py)

import argparse
import datetime as dt
import html
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

# =====================================================================================================================
# 1. SETTINGS
# =====================================================================================================================
ROOT = Path(__file__).resolve().parents[1]
MAX_BODY_PAGES = 5                       # RUBRIC checklist item 1
EDGE_CANDIDATES = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                   r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"]
EDGE_TIMEOUT_S = 240

MISSING = object()                       # "no such key" (None / NaN are real values that can be missing too)
MINUS = "\u2212"
TOK_OPEN, TOK_CLOSE = "\ue000", "\ue001"            # private-use marks around saved HTML pieces
CITE_OPEN, CITE_CLOSE = "\ue004", "\ue005"          # a citation marker, merged into "[1, 3-5]" at the very end
XREF_OPEN, XREF_CLOSE = "\ue002", "\ue003"          # a cross reference (@tab:name), resolved at the very end

SECTION_TITLES = {1: "Hypothesis and economic foundation", 2: "Data and innovation", 3: "Method and no-look-ahead design",
                  4: "Results: in-sample and out-of-sample, net of costs", 5: "Risk management plan",
                  6: "Liquidity and capacity", 7: "Limitations and conclusion"}
SECTION_FILES = {0: "00_abstract.md", 1: "01_hypothesis_economics.md", 2: "02_data_innovation.md", 3: "03_method_nolookahead.md",
                 4: "04_results.md", 5: "05_risk.md", 6: "06_liquidity_capacity.md", 7: "07_limitations_conclusion.md",
                 99: "99_appendix.md"}
OTHER_JOB_SECTIONS = (1, 2, 5)                 # written by the hypothesis job, not by note_build
WORD_BUDGET = {0: 125, 1: 350, 2: 300, 3: 430, 4: 400, 5: 330, 6: 300, 7: 290}

SECRET_PATTERNS = [re.compile(p) for p in (r"\bdb-[A-Za-z0-9]{20,}\b", r"\bsk-[A-Za-z0-9_\-]{20,}\b", r"\bAKIA[0-9A-Z]{16}\b",
                                           r"(?i)\b(?:api[_-]?key|secret|password|token)\s*[:=]\s*[A-Za-z0-9_\-]{12,}")]


def esc(text) -> str:
    return html.escape(str(text), quote=False)


# =====================================================================================================================
# 2. FORMATTING NUMBERS
# =====================================================================================================================
def is_missing(v) -> bool:
    """True for None, NaN, an empty string or MISSING."""
    if v is MISSING or v is None:
        return True
    if isinstance(v, str):
        return v.strip() == ""
    try:
        return bool(pd.isna(v))
    except (TypeError, ValueError):
        return False


def _trim(s: str) -> str:
    """'1.0' -> '1', '2.50' -> '2.5' (only used by the auto dollar format)."""
    return s.rstrip("0").rstrip(".") if "." in s else s


def format_value(v, fmt: str | None = None) -> tuple[str, float | None]:
    """Turn a raw value into display text.  Returns (text, half-unit tolerance of the last digit or None)."""
    if isinstance(v, (bool, np.bool_)):
        return ("yes" if v else "no"), None
    numeric_fmt = fmt not in (None, "", "str", "raw", "year", "ym", "date")
    if isinstance(v, str):
        if fmt == "year":
            return v[:4], None
        if fmt == "ym":
            return v[:7], None
        if fmt == "date":
            return v[:10], None
        if not numeric_fmt:
            return v, None
        try:
            v = float(v)
        except ValueError:
            return v, None
    x = float(v)
    if fmt in (None, ""):
        fmt = "int" if x.is_integer() and abs(x) < 1e15 else "f2"
    if fmt in ("str", "raw"):
        return str(v), None
    tol = None
    m = re.fullmatch(r"(f|pct|pp|sgn|sci)(\d)", fmt)
    if fmt == "int":
        text, tol = f"{round(x):,}", 0.5
    elif fmt == "g":
        text = f"{x:g}"
    elif m:
        kind, nd = m.group(1), int(m.group(2))
        if kind == "f":
            text, tol = f"{x:.{nd}f}", 0.5 * 10 ** -nd
        elif kind == "pct":
            text, tol = f"{x * 100:.{nd}f}%", 0.5 * 10 ** -(nd + 2)
        elif kind == "pp":
            text, tol = f"{x:.{nd}f}%", 0.5 * 10 ** -nd
        elif kind == "sgn":
            text, tol = f"{x:+.{nd}f}", 0.5 * 10 ** -nd
        else:
            text = f"{x:.{nd}e}"
    elif fmt == "x1":
        text = f"{x:.1f}\u00d7"
    elif re.fullmatch(r"usd[kmb]?\d?", fmt):
        unit, nd = fmt[3:4] if fmt[3:4] in "kmb" and fmt[3:4] else "", fmt[-1] if fmt[-1].isdigit() else None
        if unit:
            div = {"k": 1e3, "m": 1e6, "b": 1e9}[unit]
            text = f"${x / div:,.{int(nd) if nd is not None else 1}f}{unit.upper() if unit != 'k' else 'k'}"
        elif nd is not None:
            text = f"${x:,.{int(nd)}f}"
        else:                                           # auto scale
            ax = abs(x)
            if ax >= 1e9:
                text = "$" + _trim(f"{x / 1e9:.1f}") + "B"
            elif ax >= 1e6:
                text = "$" + (f"{x / 1e6:.0f}" if ax >= 1e8 else _trim(f"{x / 1e6:.1f}")) + "M"
            elif ax >= 1e3:
                text = "$" + f"{x / 1e3:.0f}" + "k"
            else:
                text = f"${x:.0f}"
    else:
        raise ValueError(f"unknown number format {fmt!r}")
    if text.startswith("-"):
        text = MINUS + text[1:]
    return text, tol


# =====================================================================================================================
# 3. LOOKING NUMBERS UP  (the heart of "nothing is typed by hand")
# =====================================================================================================================
KEY_RE = re.compile(r"^([A-Za-z_]\w*)(\[[^\]]*\])?((?:\.[\w\-]+)*)$")
SAMPLE_BLOCK = {"is": "in_sample", "oos": "out_of_sample"}
# friendly row name -> path inside a sample block of headline.json (the real schema written by src/reproduce.py)
ROW_PATHS = {"A": ["sleeves.A"], "B": ["sleeves.B_live"], "B_live": ["sleeves.B_live"], "C": ["sleeves.C20"],
             # "combined" = 10% volatility target, leverage up to 5x, as registered: the cost of the scaling is NOT charged
             "C20": ["sleeves.C20"], "combined": ["combined.vol_targeted"], "combined_unscaled": ["combined.equal_average_unscaled"],
             "combined_scaling_costs_charged": ["combined.vol_targeted_scaling_costs_charged"]}
METRIC_PATHS = {"sharpe": "net.sharpe", "maxdd": "net.max_drawdown", "annret": "net.ann_return", "annvol": "net.ann_vol",
                "calmar": "net.calmar", "n_trades": "net.n_trades", "hit_rate": "net.hit_rate", "mean_trade": "net.mean_trade",
                "t_stat": "net.trade_t_stat", "t_stat_nw": "net.trade_t_stat_nw", "gross_sharpe": "gross.sharpe",
                "gross_annret": "gross.ann_return", "gross_maxdd": "gross.max_drawdown",
                "turnover": "turnover.two_way_x_per_year", "turnover_one_way": "turnover.one_way_x_per_year",
                "years": "turnover.years", "capital": "turnover.capital_usd", "cost_drag": "costs.ann_return_drag",
                "exposure": "invested_share_of_sessions", "first_day": "span.first_day", "last_day": "span.last_day",
                "n_sessions": "span.n_sessions", "cost_bps": "costs.mean_cost_per_trade_bps_of_long_leg"}
META_PATHS = {"is_start": "in_sample.combined.vol_targeted.span.first_day", "is_end": "in_sample.combined.vol_targeted.span.last_day",
              "oos_start": "out_of_sample.combined.vol_targeted.span.first_day",
              "oos_end": "out_of_sample.combined.vol_targeted.span.last_day", "turnover_definition": "definitions.turnover",
              "fills": "definitions.fills", "price_sha256": "data.price_data_sha256", "base_notional": "spec.base_notional_usd"}
# where the daily net returns behind a row live (used for the deflated Sharpe ratio); the OOS files start with "oos_"
DAILY_FILES = {"A": ("daily_A.csv", "net_ret"), "B": ("daily_B_live.csv", "net_ret"), "B_live": ("daily_B_live.csv", "net_ret"),
               "C": ("daily_C20.csv", "net_ret"), "C20": ("daily_C20.csv", "net_ret"),
               "combined": ("daily_combined.csv", "vol_targeted_net"), "combined_unscaled": ("daily_combined.csv", "equal_avg_net"),
               "combined_scaling_costs_charged": ("daily_combined.csv", "vol_targeted_net_scaling_costs_charged")}


def dig(data, parts):
    """data['a']['b']['c'] for parts ['a','b','c'], or MISSING."""
    cur = data
    for p in parts:
        if isinstance(cur, dict) and p in cur:
            cur = cur[p]
        else:
            return MISSING
    return cur


def lookup_json(data, parts):
    """dig() plus two fallbacks: a flat 'a.b' key, and 'metric_is' -> block 'is' / key 'metric' layouts."""
    if data is None:
        return MISSING
    v = dig(data, parts)
    if v is not MISSING:
        return v
    if isinstance(data, dict) and ".".join(parts) in data:
        return data[".".join(parts)]
    m = re.fullmatch(r"(.+)_(is|oos)", parts[-1]) if parts else None
    if m:
        metric, sample = m.groups()
        for cand in (parts[:-1] + [sample, metric], [sample] + parts[:-1] + [metric], parts[:-1] + [metric, sample]):
            v = dig(data, cand)
            if v is not MISSING:
                return v
    return MISSING


def parse_selector(sel: str) -> dict:
    """'[a=1;b=x]' -> {'a': '1', 'b': 'x'}"""
    out = {}
    for piece in sel.strip("[]").split(";"):
        if "=" in piece:
            k, v = piece.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def lookup_csv(df: pd.DataFrame, spec: dict, sel: str | None, parts: list):
    """One cell of a CSV: either by selector (c1[target=x;spec=y].col) or by key column (vol.RRR.col)."""
    if df is None or len(df) == 0:
        return MISSING
    if sel:
        mask = pd.Series(True, index=df.index)
        for col, val in parse_selector(sel).items():
            if col not in df.columns:
                return MISSING
            mask &= df[col].astype(str) == val
        rows, col = df[mask], (parts[0] if parts else None)
    else:
        key_col = spec.get("key")
        if not key_col or key_col not in df.columns or len(parts) < 2:
            return MISSING
        rows, col = df[df[key_col].astype(str) == parts[0]], parts[1]
    if rows.empty or col is None or col not in rows.columns:
        return MISSING
    v = rows.iloc[0][col]
    return v.item() if hasattr(v, "item") else v


class Numbers:
    """Resolves {{key|fmt}} placeholders, remembers which keys were used and which are still missing."""

    def __init__(self, build: "Build"):
        self.b = build
        reg = build.registry
        self.sources = reg.get("sources", {})
        self.aliases = reg.get("aliases", {})
        self.defaults = reg.get("defaults", {})
        self.used: dict = {}          # key -> {raw, canonical, display, fmt, tol}
        self.pending: dict = {}       # key -> count
        self._json, self._csv, self._comp, self._dsr = {}, {}, {}, {}
        self._in_default = False

    # ---- file caches
    def load_json(self, rel):
        if rel not in self._json:
            p = self.b.path(rel)
            try:
                self._json[rel] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
            except (OSError, ValueError) as exc:
                self.b.warn(f"cannot read {rel}: {exc}")
                self._json[rel] = None
        return self._json[rel]

    def load_csv(self, rel):
        if rel not in self._csv:
            p = self.b.path(rel)
            try:
                self._csv[rel] = pd.read_csv(p) if p.exists() else None
            except (OSError, ValueError) as exc:
                self.b.warn(f"cannot read {rel}: {exc}")
                self._csv[rel] = None
        return self._csv[rel]

    def computed(self, name):
        if name not in self._comp:
            fn = COMPUTED.get(name)
            try:
                self._comp[name] = fn(self.b) if fn else None
            except Exception as exc:   # a broken helper must show up as pending numbers, not crash the build
                self.b.warn(f"computed source {name!r} failed: {exc!r}")
                self._comp[name] = None
        return self._comp[name]

    # ---- the headline.json adapter
    def headline_candidates(self, parts):
        out = [list(parts)]                                         # 1. a real path, exactly as written
        if parts[0] == "meta" and len(parts) == 2 and parts[1] in META_PATHS:
            out.append(META_PATHS[parts[1]].split("."))
        m = re.fullmatch(r"(.+)_(is|oos)", parts[-1]) if len(parts) >= 2 else None
        if m:                                                       # 2. friendly: <row>.<metric>_<is|oos>
            metric, sample = m.groups()
            block = SAMPLE_BLOCK[sample]
            sub = METRIC_PATHS.get(metric, metric).split(".")
            row_parts = list(parts[:-1])
            prefix = [row_parts.pop(0)] if row_parts and row_parts[0].startswith("exec_") else []
            row = ".".join(row_parts)
            rowpaths = ROW_PATHS.get(row, [f"sleeves.{row}", f"variants.{row}", f"variants.{row}.vol_targeted", f"combined.{row}"])
            for rp in rowpaths:
                base = rp.split(".")
                out.append([block, *prefix, *base, *sub])
                if prefix:
                    out.append([*prefix, block, *base, *sub])
        return out

    def dsr(self, row: str, sample: str):
        """Deflated Sharpe ratio of a row from its daily net returns and the trials in results/runs.csv (src.lib.overfit)."""
        key = (row, sample)
        if key in self._dsr:
            return self._dsr[key]
        val = MISSING
        files = DAILY_FILES.get(row)
        if files:
            fname, col = files
            path = self.b.path(f"results/headline/{'' if sample == 'is' else 'oos_'}{fname}")
            runs = self.b.path("results/runs.csv")
            if path.exists() and runs.exists():
                try:
                    from src.lib.overfit import deflated_sharpe_ratio, n_trials_from_runs
                    r = pd.to_numeric(pd.read_csv(path, index_col=0)[col], errors="coerce").dropna()
                    if len(r) >= 30 and r.std(ddof=1) > 0:
                        trials = n_trials_from_runs(runs, periods_per_year=252)
                        sr_daily = float(r.mean() / r.std(ddof=1))
                        # the trials are near-copies of a few sleeves: uncapped, their spread (and with it the hurdle) would
                        # grow as fast as the edge of a good sleeve
                        res = deflated_sharpe_ratio(sr_daily, len(r), float(r.skew()), float(r.kurt() + 3.0), trials.sharpes,
                                                    cap_trial_variance=True)
                        val = float(res.dsr) if math.isfinite(res.dsr) else MISSING
                except Exception as exc:
                    self.b.warn(f"deflated Sharpe ratio for {row}/{sample} not computed: {exc!r}")
        self._dsr[key] = val
        return val

    # ---- the resolver
    def resolve(self, key: str):
        """-> (raw value or MISSING, canonical headline path or None)"""
        key = self.aliases.get(key, key)
        m = KEY_RE.match(key)
        if not m:
            return MISSING, None
        name, sel, rest = m.group(1), m.group(2), m.group(3)
        parts = [p for p in rest.split(".") if p]
        spec = self.sources.get(name)
        v, canon = MISSING, None
        if spec is not None:
            kind = spec.get("type")
            if kind == "headline":
                data = self.load_json(spec["file"])
                if data is not None and parts:
                    mm = re.fullmatch(r"(.+)_(is|oos)", parts[-1]) if len(parts) >= 2 else None
                    if mm and mm.group(1) == "dsr":
                        row = ".".join(parts[:-1])
                        v = self.dsr(row, mm.group(2))
                    else:
                        for cand in self.headline_candidates(parts):
                            got = dig(data, cand)
                            if got is not MISSING and not is_missing(got):
                                v, canon = got, ".".join(cand)
                                break
            elif kind == "json":
                v = lookup_json(self.load_json(spec["file"]), parts)
            elif kind == "csv":
                v = lookup_csv(self.load_csv(spec["file"]), spec, sel, parts)
            elif kind == "computed":
                v = lookup_json(self.computed(spec["fn"]), parts)
        if is_missing(v) and key in self.defaults and not self._in_default:
            d = self.defaults[key]
            if isinstance(d, str) and d.startswith("="):
                self._in_default = True
                try:
                    return self.resolve(d[1:])
                finally:
                    self._in_default = False
            v, canon = d, None
        return v, canon

    def value(self, key: str):
        """Raw value (or MISSING); records use."""
        v, canon = self.resolve(key)
        if is_missing(v):
            return MISSING
        self.used.setdefault(key, {"raw": v, "canonical": canon, "display": None, "fmt": None, "tol": None})
        return v

    def num(self, key: str):
        """A float, or None if missing / not numeric (for the verdict rules)."""
        v = self.value(key)
        if v is MISSING or isinstance(v, (str, bool)):
            return None
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None
        return f if math.isfinite(f) else None

    def text(self, key: str, fmt: str | None = None):
        """Display text, or None if missing."""
        v = self.value(key)
        if v is MISSING:
            return None
        text, tol = format_value(v, fmt)
        u = self.used[key]
        u["display"], u["fmt"], u["tol"] = text, fmt, tol
        return text

    def mark_pending(self, key: str):
        self.pending[key] = self.pending.get(key, 0) + 1

    def html(self, key: str, fmt: str | None = None) -> str:
        t = self.text(key, fmt)
        if t is None:
            self.mark_pending(key)
            return f'<span class="pending">[PENDING:{esc(key)}]</span>'
        return esc(t)


# =====================================================================================================================
# 4. COMPUTED SOURCES  (small functions that read a results file and return a nested dict)
# =====================================================================================================================
def comp_runs(b):
    """How many variants were tried?  Counted by src.lib.overfit.n_trials_from_runs with the arguments of Numbers.dsr, so
    this is the N of the note's deflated Sharpe ratios (daily development runs)."""
    from src.lib.overfit import n_trials_from_runs
    path = b.path("results/runs.csv")
    if not path.exists():
        return None
    df = pd.read_csv(path)
    scored = pd.to_numeric(df["sharpe"], errors="coerce").notna()
    is_primary = df["primary"].astype(str).str.lower().eq("true")
    count = lambda rows: int(n_trials_from_runs(rows, periods_per_year=252).n_trials)
    by_step = []
    for step in pd.unique(df["step"]):
        rows = df[df["step"] == step]
        by_step.append({"step": str(step), "rows": int(len(rows)), "rows_with_sharpe": int(scored[rows.index].sum()), "variants": count(rows)})
    return {"n_rows": int(len(df)), "n_rows_with_sharpe": int(scored.sum()), "n_variants": count(df),
            "n_primary_variants": count(df[is_primary]), "by_step": by_step}


def variant_table_rows(b):
    """Last logged development row of every distinct (step, sleeve, variant) that has a Sharpe ratio, for the appendix."""
    path = b.path("results/runs.csv")
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if "sample" in df.columns:
        label = df["sample"].fillna("").astype(str)
        df = df[label.eq("") | label.str.startswith("dev")].copy()
    df["_sh"] = pd.to_numeric(df["sharpe"], errors="coerce")
    df = df[df["_sh"].notna()].drop_duplicates(["step", "sleeve", "variant"], keep="last")
    return df


def comp_sweep(b):
    path = b.path("results/tables/corr_sweep.csv")
    if not path.exists():
        return None
    df = pd.read_csv(path, usecols=["target_type", "low_n", "pearson_r", "q_bh", "split_half_same_sign"])
    eligible = (~df["low_n"].astype(str).str.lower().eq("true")) & df["pearson_r"].notna()
    survive = eligible & (df["q_bh"] < 0.10) & df["split_half_same_sign"].astype(str).str.lower().eq("true")
    return {"n_cells": int(len(df)), "n_eligible": int(eligible.sum()), "n_survive": int(survive.sum()),
            "n_survive_tradeable": int((survive & df["target_type"].eq("tradeable")).sum())}


def spec_value(b, name):
    """One constant from docs/quant_note/spec.json."""
    spec = b.numbers.load_json("docs/quant_note/spec.json") or {}
    return spec.get(name)


def comp_event(b):
    """Pre-registered event-study gate: largest |t| of the hedged return on the NGCB numbers (ANALYSIS_PLAN Step 1)."""
    path = b.path("results/tables/event_study_ols.csv")
    if not path.exists():
        return None
    df = pd.read_csv(path)
    real = df[(df["run_family"] == "real_event") & (df["term"] != "const")]
    prim = real[real["window"].str.endswith("_primary")]
    other = real[~real["window"].str.endswith("_primary")]
    perm = b.path("results/tables/event_study_gate_permutation.csv")
    p_perm = pd.read_csv(perm).set_index("regressions")["p_perm"] if perm.exists() else pd.Series(dtype=float)
    return {"n_releases": int(prim["n_obs"].max()), "max_abs_t_primary": float(prim["t_stat"].abs().max()),
            "max_abs_t_release_day": float(other["t_stat"].abs().max()) if len(other) else float("nan"),
            "gate": spec_value(b, "event_gate"), "p_perm": float(p_perm.get("primary_window_8", float("nan"))),
            "p_perm_both_windows": float(p_perm.get("both_windows_16", float("nan")))}


def comp_data(b):
    out = {}
    cal = b.path("data/release_calendar.csv")
    if cal.exists():
        c = pd.read_csv(cal)
        out.update(n_release_months=int(len(c)), first_month=str(c["data_month"].min()), last_month=str(c["data_month"].max()))
    fc = b.path("data/factor_catalog.csv")
    if fc.exists():
        out["n_factors"] = int(len(pd.read_csv(fc)))
    md = b.path("data/model_data.csv")
    if md.exists():
        d = pd.read_csv(md, usecols=["month", "covid_flag", "excess_natl"])
        ok = (d["month"] <= "2024-12") & (d["covid_flag"] == 0) & d["excess_natl"].notna()
        out["n_signal_months_dev"] = int(ok.sum())
    return out or None


def comp_docs(b):
    p = b.path("docs/DECISIONS.md")
    if not p.exists():
        return None
    ids = {int(x) for x in re.findall(r"^\|\s*D(\d+)\s*\|", p.read_text(encoding="utf-8"), flags=re.M)}
    return {"n_decisions": len(ids), "last_decision": f"D{max(ids)}"} if ids else None


def comp_cfg(b):
    from src import config
    return {"dev_end": config.DEV_END, "holdout_start": config.HOLDOUT_START, "covid_start": config.COVID_START,
            "covid_end": config.COVID_END, "core": " + ".join(config.CORE), "hedge": " + ".join(config.HEDGE_PRIMARY),
            "hedge_robust": " + ".join(config.HEDGE_ROBUST), "today": b.today}


def comp_verdict(b):
    """Sentences chosen by fixed rules from the numbers, so the prose is right whatever the sign of the result.
    Rules (thresholds live in docs/quant_note/spec.json and are quoted in Appendix B): t = Sharpe x sqrt(years) (Lo 2002,
    i.i.d.); t >= t_significant 'significant', t >= t_weak 'weak', |t| < t_weak 'indistinguishable from zero', else
    'negative'.  Out-of-sample: <= 0 'does not support', >= oos_consistent_share of the in-sample Sharpe 'consistent
    with', otherwise 'weaker than'.  Event study: largest |t| below event_gate 'no detectable reaction'; above it a
    reaction is only claimed if the permutation p-value of that |t| is below 0.05 (chance alone often passes the gate).
    If only the p-value over both windows is below 0.05, the reaction is claimed for the release day alone."""
    N = b.numbers
    out = {}
    t_sig, t_weak, share = spec_value(b, "t_significant"), spec_value(b, "t_weak"), spec_value(b, "oos_consistent_share")
    sr, gsr, yrs = N.num("headline.combined.sharpe_is"), N.num("headline.combined.gross_sharpe_is"), N.num("headline.combined.years_is")
    dd, turn = N.num("headline.combined.maxdd_is"), N.num("headline.combined.turnover_is")
    if sr is not None and yrs:
        t = sr * math.sqrt(yrs)
        word = ("statistically significant" if t >= t_sig else "positive but weak evidence" if t >= t_weak
                else "statistically indistinguishable from zero" if t > -t_weak else "negative")
        out["is_t"] = t
        out["is_sentence"] = (f"In-sample, the combined book's net Sharpe ratio is {format_value(sr, 'f2')[0]} "
                              f"(max drawdown {format_value(dd, 'pct1')[0] if dd is not None else 'n/a'}), {word} "
                              f"(t = {format_value(t, 'f1')[0]} over {format_value(yrs, 'f1')[0]} years).")
    so = N.num("headline.combined.sharpe_oos")
    if so is not None and sr is not None:
        if so <= 0:
            reading = "does not support the in-sample result" if sr > 0 else "also shows no net edge, like the in-sample result"
        elif sr <= 0:
            reading = "is positive although the in-sample result was not, which is weak evidence at this sample length"
        elif so >= share * sr:
            reading = "is consistent with the in-sample result"
        else:
            reading = "is positive but weaker than the in-sample result"
        out["oos_reading"] = reading
        out["oos_sentence"] = f"Out-of-sample, the net Sharpe ratio is {format_value(so, 'f2')[0]}, which {reading}."
    if sr is not None and gsr is not None:
        if gsr > 0 and gsr > sr:
            share = (gsr - sr) / gsr
            out["cost_sentence"] = (f"Costs absorb {format_value(share, 'pct0')[0]} of the gross Sharpe ratio of {format_value(gsr, 'f2')[0]}"
                                    + (f" (turnover {format_value(turn, 'f1')[0]} times capital a year)" if turn is not None else "") + ".")
        elif gsr <= 0:
            out["cost_sentence"] = f"Even before costs the Sharpe ratio is only {format_value(gsr, 'f2')[0]}, so costs are not what limits the result."
        else:
            out["cost_sentence"] = f"The gross Sharpe ratio is {format_value(gsr, 'f2')[0]}; costs do not reduce it."
    ev = N.computed("event")
    if ev:
        p, r, gate, n = ev["max_abs_t_primary"], ev["max_abs_t_release_day"], ev["gate"], ev["n_releases"]
        nums = (f"largest |t| {format_value(p, 'f2')[0]} in the pre-registered window and {format_value(r, 'f2')[0]} on release day, "
                f"{n} releases; gate {format_value(gate, 'g')[0]}")
        if p < gate and (not math.isfinite(r) or r < gate):
            out["event_sentence"] = ("The pre-registered event study finds no detectable reaction of the hedged return to the published "
                                     f"NGCB numbers ({nums}), so this link is the weak one.")
        elif not ev["p_perm"] < 0.05 and ev["p_perm_both_windows"] < 0.05:
            out["event_sentence"] = ("The pre-registered event study finds no reliable reaction in the pre-registered window, but the "
                                     f"hedged return of the release day itself responds to the published NGCB numbers ({nums}; permutation "
                                     f"p = {format_value(ev['p_perm_both_windows'], 'f4')[0]}).")
        elif p < gate:
            out["event_sentence"] = ("The pre-registered event study is a close call: no detectable reaction in the pre-registered "
                                     f"window, but a |t| above the gate on release day ({nums}).")
        elif ev["p_perm"] < 0.05:
            out["event_sentence"] = ("The pre-registered event study finds that the hedged return responds to the published NGCB numbers "
                                     f"({nums}; permutation p = {format_value(ev['p_perm'], 'f4')[0]}).")
        else:
            chance = (f"chance alone gives one as large in {format_value(ev['p_perm'], 'pct0')[0]} of random shuffles"
                      if math.isfinite(ev["p_perm"]) else "chance alone often gives that with several regressions")
            out["event_sentence"] = ("The pre-registered event study shows no reliable reaction of the hedged return to the published NGCB "
                                     f"numbers: the largest |t| is above the gate, but {chance} ({nums}).")
    return out or None


def comp_audit(b):
    """Look-ahead audit numbers from results/lookahead_audit/{findings,inventory}.csv (+ canary.json when it exists).
    A results/lookahead_audit/summary.json, if present, overrides single keys."""
    f = b.path("results/lookahead_audit/findings.csv")
    out = {}
    if f.exists():
        d = pd.read_csv(f)
        is_true = lambda col: d[col].astype(str).str.lower().eq("true")
        out.update(n_findings=int(len(d)), n_lenses=int(d["lens"].nunique()), n_major=int((d["final_severity"] == "major").sum()),
                   n_primary=int(is_true("affects_primary_spec").sum()),
                   n_confirmed=int(d["verdict"].isin(["confirmed", "confirmed_by_lead", "accepted"]).sum()),
                   n_rejected=int((d["verdict"] == "rejected").sum()),
                   n_fixed=int(d["status"].astype(str).str.startswith("fix").sum()),
                   n_disclosed=int((d["status"] == "disclose").sum()), n_changes_results=int(is_true("changes_results").sum()))
    inv = b.path("results/lookahead_audit/inventory.csv")
    if inv.exists():
        out["n_inventory"] = int(len(pd.read_csv(inv)))
    out["n_areas"] = spec_value(b, "n_audit_areas")
    canary = b.numbers.load_json("results/lookahead_audit/canary.json")
    if isinstance(canary, dict) and "passed" in canary:
        out["canary_sentence"] = ("The \"perturb the future\" canary test, which rewrites all data after a date and checks that no earlier "
                                  f"result moves, {'passed' if canary['passed'] else 'FAILED'}.")
    else:
        out["canary_sentence"] = ("A \"perturb the future\" canary test (rewrite all data after a date; no earlier result may move) must "
                                  "pass after the retrain and before the holdout is run.")
    summary = b.numbers.load_json("results/lookahead_audit/summary.json")
    if isinstance(summary, dict):
        out.update({k: v for k, v in summary.items() if not isinstance(v, (dict, list))})
    return out or None


def deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def comp_econ(b):
    """Numbers behind the economic-foundation section. results/tables/econ_facts.json (written by the job that owns section 1)
    wins; the lead times between the FAA and NGCB releases are also computed here from data/release_calendar.csv."""
    out = {}
    cal = b.path("data/release_calendar.csv")
    if cal.exists():
        c = pd.read_csv(cal, parse_dates=["opsnet_public", "tfmsc_conservative_public", "ngcb_public"])
        lead = (c["ngcb_public"] - c["opsnet_public"]).dt.days.dropna()
        if len(lead):
            q1, med, q3 = np.percentile(lead, [25, 50, 75])
            out["lead"] = {"ops_median": float(med), "ops_q1": float(q1), "ops_q3": float(q3),
                           "tfmsc_slow_not_before_ngcb": int((c["tfmsc_conservative_public"] >= c["ngcb_public"]).sum())}
    j = b.numbers.load_json("results/tables/econ_facts.json")
    if isinstance(j, dict):
        out = deep_merge(out, j)
    return out or None


COMPUTED = {"econ": comp_econ, "runs": comp_runs, "sweep": comp_sweep, "event": comp_event, "data": comp_data, "docs": comp_docs,
            "cfg": comp_cfg, "verdict": comp_verdict, "audit": comp_audit}


# =====================================================================================================================
# 5. CITATIONS  (numbered in order of first use; central registry + each section's own local list)
# =====================================================================================================================
CITE_KEYED = re.compile(r"\[@([A-Za-z0-9_:\-]+(?:\s*;\s*@[A-Za-z0-9_:\-]+)*)\]")
CITE_LOCAL = re.compile(r"\[([A-Za-z]{0,3}\d{1,3}(?:\s*[,;\u2013\-]\s*[A-Za-z]{0,3}\d{1,3})*)\](?!\()")
CITE_ANY = re.compile(CITE_KEYED.pattern + "|" + CITE_LOCAL.pattern)
REF_HEAD_RE = re.compile(r"^(?:#{1,4}[ \t]*(?:Local[ \t]+)?References[ \t]*|\*\*(?:Local[ \t]+)?References\*\*[ \t]*)$", re.I | re.M)


def norm_url(text: str) -> str | None:
    """A comparable form of the first URL (or DOI) in a reference text, to detect the same source cited twice."""
    m = re.search(r"https?://[^\s)\]>,;]+", text)
    if m:
        u = m.group(0).rstrip(".").lower()
        u = re.sub(r"^https?://(www\.)?", "", u)
        return u.split("#")[0].rstrip("/")
    m = re.search(r"10\.\d{4,9}/[^\s)\]>,;]+", text)
    return ("doi:" + m.group(0).rstrip(".").lower()) if m else None


def parse_local_refs(block: str) -> dict:
    """'[E1] text...' entries (wrapped lines allowed, a blank line ends an entry) -> {label: text}."""
    out, cur = {}, None
    for line in block.splitlines():
        m = re.match(r"^\[([A-Za-z]{0,3}\d{1,3})\]\s+(.*)$", line)
        if m:
            cur = m.group(1)
            out[cur] = m.group(2).strip()
        elif cur and line.strip() and not line.startswith("#"):
            out[cur] += " " + line.strip()
        else:
            cur = None
    return {k: re.sub(r"\s+", " ", re.sub(r"`(https?://[^`]+)`", r"\1", v)).strip() for k, v in out.items()}


class Citations:
    def __init__(self, build: "Build", registry: dict):
        self.b = build
        self.central = registry
        self.by_url = {norm_url(t): k for k, t in registry.items() if norm_url(t)}
        self.order: list = []                   # global ids in order of first citation
        self.texts: dict = {}                   # id -> text
        self.local_by_url: dict = {}
        self.unresolved: list = []

    def number(self, gid: str) -> int:
        if gid not in self.order:
            self.order.append(gid)
        return self.order.index(gid) + 1

    def central_id(self, key: str):
        if key in self.central:
            self.texts[key] = self.central[key]
            return key
        self.unresolved.append(f"[@{key}] is not in references.json")
        return None

    def local_id(self, fname: str, label: str, text: str) -> str:
        url = norm_url(text)
        if url and url in self.by_url:
            gid = self.by_url[url]
            self.texts[gid] = self.central[gid]
            return gid
        if url and url in self.local_by_url:
            return self.local_by_url[url]
        gid = f"local:{fname}:{label}"
        self.texts[gid] = text
        if url:
            self.local_by_url[url] = gid
        return gid

    def expand(self, group: str, labels: dict):
        """'E1, E3-E5' -> ['E1','E3','E4','E5'] (ranges only for the same prefix); None if a label is unknown."""
        out = []
        for piece in re.split(r"\s*[,;]\s*", group.strip()):
            m = re.fullmatch(r"([A-Za-z]{0,3})(\d{1,3})\s*[\u2013\-]\s*([A-Za-z]{0,3})(\d{1,3})", piece)
            if m and m.group(1) == m.group(3):
                lo, hi = int(m.group(2)), int(m.group(4))
                out += [f"{m.group(1)}{i}" for i in range(lo, hi + 1)]
            else:
                out.append(piece)
        return out if all(x in labels for x in out) else None

    def render_list(self) -> str:
        items = []
        bad = []
        for gid in self.order:
            text = self.texts.get(gid, "")
            if "http" not in text and "doi" not in text.lower():
                bad.append(f"reference {gid} has no URL or DOI")
            if "ccessed" not in text:
                bad.append(f"reference {gid} has no access date")
            items.append(f"<li>{ref_inline(text)}</li>")
        self.unresolved += bad
        return '<ol class="refs">\n' + "\n".join(items) + "\n</ol>"


def ref_inline(text: str) -> str:
    """Reference text -> HTML: escape, *italic*, `code`, and links for bare URLs."""
    t = esc(text)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", t)
    t = re.sub(r"(?<![\"'>=])(https?://[^\s<)]+?)(?=[.,;)]*(?:\s|<|$))", r'<a href="\1">\1</a>', t)
    return t


def compress_numbers(nums: list) -> list:
    """[1, 2, 3, 5] -> ['1-3', '5'] (a range only for three or more consecutive numbers)."""
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        if j - i >= 2:
            out.append(f"{nums[i]}\u2013{nums[j]}")
        else:
            out.extend(str(n) for n in nums[i:j + 1])
        i = j + 1
    return out


def merge_citation_markers(text: str) -> str:
    """Runs of citation markers -> one '[1, 3-5]'."""
    def fix(m):
        nums = sorted({int(x) for x in re.findall(CITE_OPEN + r"(\d+)" + CITE_CLOSE, m.group(0))})
        trailing = " " if m.group(0).endswith((" ", "\n")) else ""
        return '<span class="cite">[' + ", ".join(compress_numbers(nums)) + "]</span>" + trailing
    return re.sub(r"(?:" + CITE_OPEN + r"\d+" + CITE_CLOSE + r"\s*)+", fix, text)


# =====================================================================================================================
# 6. MARKDOWN SUBSET -> HTML
# =====================================================================================================================
DIRECTIVE_RE = re.compile(r"^\{\{\s*(table|fig|pagebreak)\s*(?::\s*([\w\-]+))?\s*\}\}$")
TABLE_SEP_RE = re.compile(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?$")
LIST_RE = re.compile(r"^(\s*)([-*+]|\d{1,2}[.)])\s+(.*)$")
CAPTION_RE = re.compile(r"^(Table|Figure):\s*(.*)$")
LINT_PATTERNS = [re.compile(p) for p in (r"(?<![\w.])\$\s?\d[\d,]*(?:\.\d+)?\s?[kKmMbB]?(?![\w])",
                                         r"(?<![\w.])\d+(?:\.\d+)?\s?%",
                                         r"(?<![\w.\u00a7#/-])\d+\.\d+(?![\w.])",
                                         r"(?<![\w.,\u00a7#/-])(?:\d{1,3}(?:,\d{3})+|\d{3,})(?![\w.,]\d)")]


class SectionCtx:
    """State while converting one section file."""

    def __init__(self, fname: str, number: int | None, local_refs: dict):
        self.fname, self.number, self.local_refs = fname, number, local_refs
        self.h2_seen = 0
        self.words = 0


def strip_comments(text: str) -> str:
    return re.sub(r"<!--.*?-->", "", text, flags=re.S)


def split_table_row(row: str) -> list:
    """'| a | {{x|f2}} | b |' -> ['a', '{{x|f2}}', 'b']: a pipe inside {{ }} (a number format) or after a backslash is not a cell border."""
    row = row.strip()
    if row.startswith("|"):
        row = row[1:]
    if row.endswith("|") and not row.endswith("\\|"):
        row = row[:-1]
    cells, cur, depth, i = [], [], 0, 0
    while i < len(row):
        two = row[i:i + 2]
        if two == "{{":
            depth += 1; cur.append(two); i += 2; continue
        if two == "}}" and depth:
            depth -= 1; cur.append(two); i += 2; continue
        ch = row[i]
        if ch == "\\" and row[i + 1:i + 2] == "|":
            cur.append("|"); i += 2; continue
        if ch == "|" and depth == 0:
            cells.append("".join(cur).strip()); cur = []; i += 1; continue
        cur.append(ch); i += 1
    cells.append("".join(cur).strip())
    return cells


def split_local_refs(text: str):
    """(body text, {label: reference text}) - cuts a final '## References' block off a section file."""
    m = REF_HEAD_RE.search(text)
    if not m:
        return text, {}
    return text[:m.start()], parse_local_refs(text[m.end():])


class Renderer:
    """Markdown subset -> HTML for one build."""

    def __init__(self, build: "Build"):
        self.b = build

    # ---- inline text ------------------------------------------------------------------------------------------
    def inline(self, text: str, ctx: SectionCtx) -> str:
        b, store = self.b, []

        def keep(piece: str) -> str:
            store.append(piece)
            return f"{TOK_OPEN}{len(store) - 1}{TOK_CLOSE}"

        text = re.sub(r"`([^`\n]+)`", lambda m: keep(self.code_span(m.group(1), ctx)), text)
        text = re.sub(r"\{\{\s*([^{}]+?)\s*\}\}", lambda m: keep(self.placeholder(m.group(1), ctx)), text)
        text = re.sub(r"\[PENDING[^\]\n]*\]", lambda m: keep(self.pending_literal(m.group(0))), text)
        text = CITE_ANY.sub(lambda m: self.cite_any(m, ctx, keep), text)
        text = re.sub(r"@(tab|fig):([\w\-]+)", lambda m: keep(f"{XREF_OPEN}{m.group(1)}:{m.group(2)}{XREF_CLOSE}"), text)
        self.lint(text, ctx, store)
        ctx.words += len(re.findall(r"[A-Za-z][A-Za-z'\u2019-]*", re.sub(TOK_OPEN + r"\d+" + TOK_CLOSE, " ", text)))
        t = esc(text)
        t = re.sub(r"&lt;(/?)(sup|sub|br|em|strong|b|i)\s*(/?)&gt;", r"<\1\2\3>", t)
        t = re.sub(r"\[([^\]\n]+)\]\((https?://[^)\s]+|mailto:[^)\s]+|#[\w\-]+)\)", r'<a href="\2">\1</a>', t)
        t = re.sub(r"\*\*(?=\S)(.+?)(?<=\S)\*\*", r"<strong>\1</strong>", t)
        t = re.sub(r"(?<![\w*])\*(?=\S)(.+?)(?<=\S)\*(?![\w*])", r"<em>\1</em>", t)
        for _ in range(4):                                      # tokens can sit inside other tokens' text
            t = re.sub(TOK_OPEN + r"(\d+)" + TOK_CLOSE, lambda m: store[int(m.group(1))], t)
        return t

    def code_span(self, inner: str, ctx: SectionCtx) -> str:
        """`code` with {{placeholders}} inside it resolved (for example the reproduce command)."""
        out = []
        for piece in re.split(r"(\{\{[^{}]+\}\})", inner):
            m = re.fullmatch(r"\{\{\s*([^{}]+?)\s*\}\}", piece)
            out.append(self.placeholder(m.group(1), ctx) if m else esc(piece))
        return "<code>" + "".join(out) + "</code>"

    def placeholder(self, raw: str, ctx: SectionCtx) -> str:
        b = self.b
        raw = raw.strip()
        if raw.upper().startswith("RESULT"):
            return self.pending_literal("[PENDING:" + raw.split(":", 1)[-1].strip() + "]")
        if re.match(r"^(table|fig|pagebreak)\b", raw):
            b.warn(f"{ctx.fname}: block directive {{{{{raw}}}}} must be alone on its line")
            return f'<span class="pending">[PENDING:misplaced {esc(raw)}]</span>'
        key, _, fmt = raw.partition("|")
        return b.numbers.html(key.strip(), fmt.strip() or None)

    def pending_literal(self, literal: str) -> str:
        self.b.numbers.mark_pending("literal:" + literal[:60])
        return f'<span class="pending">{esc(literal)}</span>'

    def cite_keyed(self, group: str) -> str:
        out = []
        for key in re.findall(r"@([A-Za-z0-9_:\-]+)", "@" + group if not group.startswith("@") else group):
            gid = self.b.cites.central_id(key)
            if gid:
                out.append(f"{CITE_OPEN}{self.b.cites.number(gid)}{CITE_CLOSE}")
            else:
                self.b.numbers.mark_pending(f"reference:{key}")
                out.append(f'<span class="pending">[PENDING:ref {esc(key)}]</span>')
        return " ".join(out)

    def cite_any(self, m, ctx: SectionCtx, keep) -> str:
        """A [@key; @key] marker or a [1, 3] local marker, handled in the order they appear in the text."""
        if m.group(1) is not None:
            return keep(self.cite_keyed(m.group(1)))
        return self.cite_local(m.group(2), m.group(0), ctx, keep)

    def cite_local(self, group: str, literal: str, ctx: SectionCtx, keep) -> str:
        labels = self.b.cites.expand(group, ctx.local_refs) if ctx.local_refs else None
        if not labels:
            return literal                                      # not a citation of this file: leave the text alone
        cites = self.b.cites
        parts = []
        for lab in labels:
            gid = cites.local_id(ctx.fname, lab, ctx.local_refs[lab])
            parts.append(f"{CITE_OPEN}{cites.number(gid)}{CITE_CLOSE}")
        return keep(" ".join(parts))

    def lint(self, text: str, ctx: SectionCtx, store: list) -> None:
        """Advisory: numbers that look typed by hand (not a placeholder, year, date or small count). A number within 90
        characters of a citation is an external fact with its source, so it is not listed."""
        def mark(m):
            return "⦀" if CITE_OPEN in store[int(m.group(1))] else " "
        plain = re.sub(TOK_OPEN + r"(\d+)" + TOK_CLOSE, mark, text)
        plain = re.sub(r"\]\([^)]*\)|https?://\S+|\d{4}-\d{2}(?:-\d{2})?|\bD\d+\b", " ", plain)
        for pat in LINT_PATTERNS:
            for m in pat.finditer(plain):
                tok = m.group(0).strip()
                if re.fullmatch(r"(19|20)\d\d", tok):
                    continue
                if "⦀" in plain[max(0, m.start() - 90):m.end() + 90]:
                    continue
                self.b.lint.append((ctx.fname, tok))

    # ---- blocks -----------------------------------------------------------------------------------------------
    def blocks(self, text: str, ctx: SectionCtx) -> str:
        lines = text.split("\n")
        out, para, i = [], [], 0

        def flush():
            if para:
                out.append("<p>" + self.inline(" ".join(para), ctx) + "</p>")
                para.clear()

        while i < len(lines):
            line = lines[i]
            s = line.strip()
            if not s:
                flush(); i += 1; continue
            if s.startswith("```"):
                flush()
                j = i + 1
                while j < len(lines) and not lines[j].strip().startswith("```"):
                    j += 1
                out.append("<pre><code>" + esc("\n".join(lines[i + 1:j])) + "</code></pre>")
                i = j + 1; continue
            m = re.match(r"^:::\s*cols(?:\s+(\d+(?::\d+)+))?\s*$", s)
            if m:
                flush()
                j = i + 1
                while j < len(lines) and lines[j].strip() != ":::":
                    j += 1
                chunk, parts = lines[i + 1:j], [[]]
                for ln in chunk:
                    if ln.strip() == "|||":
                        parts.append([])
                    else:
                        parts[-1].append(ln)
                ratios = [float(x) for x in m.group(1).split(":")] if m.group(1) else [1.0] * len(parts)
                if len(ratios) != len(parts):
                    ratios = [1.0] * len(parts)
                cells = "".join(f'<div style="flex:{r:g} 1 0">{self.blocks(chr(10).join(p), ctx)}</div>' for r, p in zip(ratios, parts))
                out.append(f'<div class="cols">{cells}</div>')
                i = j + 1; continue
            m = DIRECTIVE_RE.match(s)
            if m:
                flush()
                caption, i = self.peek_caption(lines, i + 1)
                out.append(self.directive(m.group(1), m.group(2), caption, ctx))
                continue
            m = re.match(r"^(#{1,4})\s+(.+?)\s*#*\s*$", s)
            if m:
                flush()
                out.append(self.heading(len(m.group(1)), m.group(2), ctx)); i += 1; continue
            if s.startswith(">"):
                flush()
                j, inner = i, []
                while j < len(lines) and lines[j].strip().startswith(">"):
                    inner.append(re.sub(r"^\s*>\s?", "", lines[j])); j += 1
                out.append('<blockquote class="callout">' + self.blocks("\n".join(inner), ctx) + "</blockquote>")
                i = j; continue
            if s.startswith("|") and i + 1 < len(lines) and TABLE_SEP_RE.match(lines[i + 1].strip()):
                flush()
                end = i + 2
                while end < len(lines) and lines[end].strip().startswith("|"):
                    end += 1
                caption, nxt = self.peek_caption(lines, end)
                out.append(self.md_table(lines[i:end], ctx, caption))
                i = nxt; continue
            if LIST_RE.match(line):
                flush()
                j = i
                while j < len(lines) and (LIST_RE.match(lines[j]) or (lines[j].startswith("  ") and lines[j].strip() and j > i)):
                    j += 1
                out.append(self.list_html(lines[i:j], ctx)); i = j; continue
            if re.fullmatch(r"(-{3,}|\*{3,}|_{3,})", s):
                flush(); i += 1; continue
            if re.match(r"^<[A-Za-z/]", s):
                self.b.warn(f"{ctx.fname}: raw HTML block ignored as markup (shown as text): {s[:50]}")
            para.append(s)
            i += 1
        flush()
        return "\n".join(out)

    def peek_caption(self, lines, j):
        """If the next non-blank line is 'Table: ...' / 'Figure: ...', consume it.  -> (caption or None, next index)"""
        k = j
        while k < len(lines) and not lines[k].strip():
            k += 1
        if k < len(lines):
            m = CAPTION_RE.match(lines[k].strip())
            if m:
                return m.group(2), k + 1
        return None, j

    def heading(self, level: int, title: str, ctx: SectionCtx) -> str:
        title = re.sub(r"^\s*(?:\d+(?:\.\d+)*\.?|[A-Z]\.)\s+(?=[A-Z])", "", title)      # drop a hand-typed "3." or "A."
        if level <= 2 and ctx.fname == SECTION_FILES[99] and ctx.h2_seen == 0 and title.strip().lower() == "appendix":
            ctx.h2_seen += 1                                            # the template already prints 'Appendix'
            return ""
        if level <= 2:
            ctx.h2_seen += 1
            prefix = f"{ctx.number}. " if ctx.number and ctx.h2_seen == 1 else ""
            return f"<h2>{prefix}{self.inline(title, ctx)}</h2>"
        return f"<h3>{self.inline(title, ctx)}</h3>"

    def list_html(self, lines, ctx) -> str:
        """A bullet or numbered list; one level of nesting (items indented deeper than the first item)."""
        items = []                                   # [indent, ordered?, text]
        for ln in lines:
            m = LIST_RE.match(ln)
            if m:
                items.append([len(m.group(1)), m.group(2)[0].isdigit(), m.group(3).strip()])
            elif items:
                items[-1][2] += " " + ln.strip()
        base = min(i[0] for i in items)
        html_items, k = [], 0
        while k < len(items):
            it = items[k]
            k += 1
            sub = []
            while k < len(items) and items[k][0] > base:
                sub.append(items[k])
                k += 1
            inner = self.inline(it[2], ctx)
            if sub:
                tag = "ol" if sub[0][1] else "ul"
                inner += f"<{tag}>" + "".join(f"<li>{self.inline(s[2], ctx)}</li>" for s in sub) + f"</{tag}>"
            html_items.append(f"<li>{inner}</li>")
        tag = "ol" if items[0][1] else "ul"
        return f"<{tag}>" + "".join(html_items) + f"</{tag}>"

    def md_table(self, rows, ctx, caption) -> str:
        rows = [r for r in rows if r.strip().startswith("|")]
        cells = split_table_row
        head, sep, body = cells(rows[0]), cells(rows[1]), [cells(r) for r in rows[2:]]
        align = ["c" if c.startswith(":") and c.endswith(":") else "r" if c.endswith(":") else "" for c in sep]
        def cls(k):
            return f' class="{align[k]}"' if k < len(align) and align[k] else ""
        th = "".join(f"<th{cls(k)}>{self.inline(c, ctx)}</th>" for k, c in enumerate(head))
        trs = "".join("<tr>" + "".join(f"<td{cls(k)}>{self.inline(c, ctx)}</td>" for k, c in enumerate(r)) + "</tr>" for r in body)
        table = f'<table class="md"><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>'
        return self.wrap_table(table, caption, None, ctx)

    # ---- tables and figures ------------------------------------------------------------------------------------
    def wrap_table(self, table_html: str, caption: str | None, name: str | None, ctx) -> str:
        b = self.b
        b.counters["table"] += 1
        n = b.counters["table"]
        if name:
            b.labels[f"tab:{name}"] = f"Table {n}"
        cap = f"<strong>Table {n}.</strong> " + (self.inline(caption, ctx) if caption else "")
        return f'<figure class="tablefig"><figcaption>{cap}</figcaption>{table_html}</figure>'

    def directive(self, kind: str, name: str | None, caption: str | None, ctx: SectionCtx) -> str:
        b = self.b
        if kind == "pagebreak":
            return '<div class="pagebreak"></div>'
        if kind == "table":
            builder = TABLE_BUILDERS.get(name or "")
            if builder is None:
                b.warn(f"{ctx.fname}: unknown table {name!r}")
                b.numbers.mark_pending(f"table:{name}")
                return f'<div class="pendingbox">[PENDING:table {esc(name)}]</div>'
            table_html, default_caption = builder(b, ctx, self)
            return self.wrap_table(table_html, caption if caption is not None else default_caption, name, ctx)
        builder = FIGURE_BUILDERS.get(name or "")
        if builder is None:
            b.warn(f"{ctx.fname}: unknown figure {name!r}")
            b.numbers.mark_pending(f"figure:{name}")
            return f'<div class="pendingbox">[PENDING:figure {esc(name)}]</div>'
        rel_path, default_caption = builder(b)
        b.counters["figure"] += 1
        n = b.counters["figure"]
        b.labels[f"fig:{name}"] = f"Figure {n}"
        b.figures_used.add(name)
        cap = f"<strong>Figure {n}.</strong> " + self.inline(caption if caption is not None else default_caption, ctx)
        return f'<figure class="fig"><img src="{esc(rel_path)}" alt="{esc(name)}"><figcaption>{cap}</figcaption></figure>'


# =====================================================================================================================
# 7. TABLES (generated from results files)
# =====================================================================================================================
def table_results(b, ctx, rend, sample: str):
    cfg = b.registry["tables"]["results"]
    cols = cfg["columns"]
    head = "<tr><th>Strategy</th>" + "".join(f"<th>{esc(c[1])}</th>" for c in cols) + "</tr>"
    rows_html = []
    n_pending_rows = 0
    for row in cfg["rows"]:
        label = rend.inline(row["label"], ctx)
        keys = [f"headline.{row['key']}.{c[0]}_{sample}" for c in cols]
        cells = [b.numbers.text(k, c[2]) for k, c in zip(keys, cols)]
        cls = ' class="primary"' if row.get("primary") else ""
        if all(c is None for c in cells):                       # whole row missing: one short message instead of 6 markers
            n_pending_rows += 1
            b.numbers.mark_pending(f"headline.{row['key']}.*_{sample}")
            rows_html.append(f'<tr{cls}><td>{label}</td><td class="msg" colspan="{len(cols)}">'
                             f'<span class="pending">[PENDING:headline.{esc(row["key"])}.*_{sample}]</span></td></tr>')
            continue
        tds = []
        for k, c, t in zip(keys, cols, cells):
            if t is None:
                b.numbers.mark_pending(k)
                tds.append(f'<td><span class="pending">[PENDING:{esc(k)}]</span></td>')
            else:
                tds.append(f"<td>{esc(t)}</td>")
        rows_html.append(f"<tr{cls}><td>{label}</td>{''.join(tds)}</tr>")
    table = f"<table><thead>{head}</thead><tbody>{''.join(rows_html)}</tbody></table>"
    return table, cfg["caption_is"] if sample == "is" else cfg["caption_oos"]


def table_variants(b, ctx, rend):
    """One row per variant, in-sample and out-of-sample column groups side by side (same row, same code)."""
    cfg = b.registry["tables"]["variants"]
    groups, cols = cfg["groups"], cfg["columns"]
    head1 = "<tr><th rowspan=\"2\">Variant</th>" + "".join(f'<th colspan="{len(cols)}">{esc(g[1])}</th>' for g in groups) + "</tr>"
    head2 = "<tr>" + "".join(f"<th>{esc(c[1])}</th>" for _ in groups for c in cols) + "</tr>"
    rows_html = []
    for row in cfg["rows"]:
        label = rend.inline(row["label"], ctx)
        tds, missing = [], []
        for g in groups:
            for c in cols:
                key = f"headline.{row['key']}.{c[0]}_{g[0]}"
                t = b.numbers.text(key, c[2])
                if t is None:
                    missing.append(key)
                    tds.append('<td class="p">-</td>')
                else:
                    tds.append(f"<td>{esc(t)}</td>")
        cls = ' class="primary"' if row.get("primary") else ""
        if len(missing) == len(groups) * len(cols):                 # whole row missing
            b.numbers.mark_pending(f"headline.{row['key']}.*")
            rows_html.append(f'<tr{cls}><td>{label}</td><td class="msg" colspan="{len(groups) * len(cols)}">'
                             f'<span class="pending">[PENDING:headline.{esc(row["key"])}.*]</span></td></tr>')
            continue
        for key in missing:
            b.numbers.mark_pending(key)
        tds = [td.replace('<td class="p">-</td>', '<td><span class="pending">[PENDING]</span></td>') for td in tds]
        rows_html.append(f"<tr{cls}><td>{label}</td>{''.join(tds)}</tr>")
    return f"<table><thead>{head1}{head2}</thead><tbody>{''.join(rows_html)}</tbody></table>", cfg["caption"]


def table_liquidity(b, ctx, rend):
    cfg = b.registry["tables"]["liquidity_deployable"]
    cols = cfg["columns"]
    head = "<tr><th>Execution plan</th>" + "".join(f"<th>{esc(c[1])}</th>" for c in cols) + "</tr>"
    rows_html = []
    for row in cfg["rows"]:
        tds = []
        for c in cols:
            key = f"liq.{row['key']}.{cfg['cells'][c[0]]}"
            fmt = {"usd": "usd", "str": "str", "pct0": "pct0"}.get(c[2], c[2])
            tds.append(f"<td>{b.numbers.html(key, fmt)}</td>")
        rows_html.append(f"<tr><td>{esc(row['label'])}</td>{''.join(tds)}</tr>")
    return f"<table><thead>{head}</thead><tbody>{''.join(rows_html)}</tbody></table>", cfg["caption"]


def table_runs_summary(b, ctx, rend):
    runs = b.numbers.computed("runs")
    if not runs:
        b.numbers.mark_pending("runs.by_step")
        return '<div class="pendingbox">[PENDING:runs.by_step]</div>', "Analyses logged in results/runs.csv, by step."
    rows = "".join(f"<tr><td>{esc(r['step'])}</td><td>{r['rows']:,}</td><td>{r['rows_with_sharpe']:,}</td><td>{r['variants']:,}</td></tr>"
                   for r in runs["by_step"])
    rows += (f"<tr class=\"primary\"><td>All</td><td>{runs['n_rows']:,}</td><td>{runs['n_rows_with_sharpe']:,}</td>"
             f"<td>{runs['n_variants']:,}</td></tr>")
    table = ('<table class="small narrow"><thead><tr><th>Step</th><th>Rows logged</th><th>Rows with a Sharpe ratio</th>'
             f'<th>Distinct strategy variants</th></tr></thead><tbody>{rows}</tbody></table>')
    return table, ("Everything tried is appended to results/runs.csv and never edited. 'Distinct strategy variants' counts each "
                   "(step, sleeve, variant) with a daily development-sample Sharpe ratio once; it is the N of the deflated Sharpe "
                   "ratio. Holdout runs choose nothing and are not in it, nor are variants with fewer than 5 trades; the monthly "
                   "model trials of Step 7 are deflated there.")


def table_variant_list(b, ctx, rend):
    df = variant_table_rows(b)
    if df is None or df.empty:
        b.numbers.mark_pending("runs.variant_list")
        return '<div class="pendingbox">[PENDING:runs.variant_list]</div>', "Strategy variants tested."
    rows = []
    for k, (_, r) in enumerate(df.iterrows(), start=1):
        def f(v, fmt):
            return "" if pd.isna(pd.to_numeric(v, errors="coerce")) else format_value(float(v), fmt)[0]
        name = str(r["variant"])
        name = name if len(name) <= 30 else name[:29] + "\u2026"
        star = "*" if str(r["primary"]).lower() == "true" else ""
        rows.append((f"<tr><td>{k}</td><td>{esc(r['step'])}</td><td>{esc(r['sleeve'])}</td><td>{esc(name)}{star}</td>"
                     f"<td>{f(r['n_trades'], 'int')}</td><td>{f(r['sharpe'], 'f2')}</td><td>{f(r['max_drawdown'], 'pct0')}</td></tr>"))
    half = (len(rows) + 1) // 2
    head = ("<thead><tr><th>#</th><th>Step</th><th>Sleeve</th><th>Variant</th><th>Trades</th><th>Sharpe</th><th>Max DD</th></tr></thead>")
    tables = [f'<table class="small">{head}<tbody>{"".join(rows[a:z])}</tbody></table>' for a, z in ((0, half), (half, len(rows)))]
    return '<div class="cols"><div>' + tables[0] + "</div><div>" + tables[1] + "</div></div>", (
        "Every strategy variant with a Sharpe ratio in results/runs.csv (last logged row of each; * = primary specification). "
        "Sharpe as logged by each step, development sample, annualized.")


TABLE_BUILDERS = {"results_is": lambda b, c, r: table_results(b, c, r, "is"), "results_oos": lambda b, c, r: table_results(b, c, r, "oos"),
                  "variants": table_variants, "liquidity_deployable": table_liquidity, "runs_summary": table_runs_summary,
                  "variant_list": table_variant_list}


# =====================================================================================================================
# 8. FIGURES (matplotlib, drawn from results tables; the project's validated palette)
# =====================================================================================================================
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]   # same as src/lib/plots.py
INK, INK2, MUTED, GRID, BASE = "#0b0b0b", "#52514e", "#898781", "#e6e5e1", "#c3c2b7"


def mpl():
    """matplotlib with the Agg backend and a quiet, print-ready style."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Calibri", "Segoe UI", "Arial", "DejaVu Sans"],
                         "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "svg.fonttype": "path", "axes.edgecolor": BASE, "axes.linewidth": 0.6, "text.color": INK,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "legend.fontsize": 7,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    return plt


def style_ax(ax):
    ax.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=2, width=0.5)


def pending_panel(ax, what: str):
    ax.set_facecolor("#fff3b0")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#b00020"); sp.set_linestyle("--")
    import textwrap
    lines = textwrap.wrap(f"[PENDING:{what}]", width=26, break_long_words=True, break_on_hyphens=False)
    ax.text(0.5, 0.5, chr(10).join(lines), ha="center", va="center", color="#b00020", fontsize=6.5, fontweight="bold",
            family="monospace", transform=ax.transAxes)


def save_fig(b, fig, name: str) -> str:
    out = b.build_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.svg"
    fig.savefig(path, format="svg")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return f"figures/{name}.svg"


def read_daily(b, folder: str, fname: str, column: str):
    p = b.path(f"{folder}/{fname}")
    if not p.exists():
        return None
    try:
        df = pd.read_csv(p, index_col=0, parse_dates=True)
        s = pd.to_numeric(df[column], errors="coerce").dropna()
        return s if len(s) else None
    except (KeyError, ValueError, OSError):
        return None


def drawdown(r: pd.Series) -> pd.Series:
    """Same definition as src/lib/metrics.drawdown_series: compounded curve against its running peak, start = 1."""
    curve = (1.0 + r.fillna(0.0)).cumprod()
    return curve / curve.cummax().clip(lower=1.0) - 1.0


def fig_equity(b):
    cfg = b.registry["figures"]["equity"]
    plt = mpl()
    import matplotlib.dates as mdates
    fig = plt.figure(figsize=(7.2, 2.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[3.2, 1.0], width_ratios=[2.35, 1.0], hspace=0.09, wspace=0.17,
                          left=0.07, right=0.995, top=0.80, bottom=0.085)
    handles = {}
    for col, sample in enumerate(cfg["samples"]):
        ax, axd = fig.add_subplot(gs[0, col]), fig.add_subplot(gs[1, col])
        got, first, last = 0, None, None
        for i, s in enumerate(cfg["series"]):
            r = read_daily(b, cfg["dir"], sample["prefix"] + s["file"], s["column"])
            if r is None:
                continue
            got += 1
            eq = (1.0 + r).cumprod()
            style = s.get("style", "")
            color = CAT[0] if style in ("main", "gross") else CAT[1 + max(0, i - 2)]
            kw = {"lw": 1.7, "zorder": 3} if style == "main" else {"lw": 1.1, "ls": (0, (3, 2)), "zorder": 2, "alpha": 0.9} if style == "gross" else {"lw": 0.9, "alpha": 0.9, "zorder": 1}
            line, = ax.plot(eq.index, eq.values, color=color, label=s["label"], **kw)
            handles.setdefault(s["label"], line)
            first, last = (r.index.min() if first is None else min(first, r.index.min())), (r.index.max() if last is None else max(last, r.index.max()))
            if style == "main":
                dd = drawdown(r) * 100
                axd.fill_between(dd.index, dd.values, 0, color=CAT[0], alpha=0.18, lw=0)
                axd.plot(dd.index, dd.values, color=CAT[0], lw=0.7)
        if got == 0:
            pending_panel(ax, f"{cfg['dir']}/{sample['prefix']}daily_*.csv")
            axd.axis("off")
            b.numbers.mark_pending(f"figure:equity:{sample['key']}")
            ax.set_title(sample["title"], loc="left", color=INK, fontsize=7.6)
            continue
        style_ax(ax); style_ax(axd)
        ax.set_title(sample["title"] + "\n" + f"{first:%Y-%m} to {last:%Y-%m}", loc="left", color=INK, fontsize=7.6, linespacing=1.15)
        ax.axhline(1.0, color=BASE, lw=0.6)
        ax.tick_params(labelbottom=False)
        if col == 0:
            ax.set_ylabel("Growth of 1 (net)")
            axd.set_ylabel("Drawdown, %")
            axd.xaxis.set_major_locator(mdates.YearLocator(1))
            axd.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        else:
            axd.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
            axd.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        axd.axhline(0, color=BASE, lw=0.6)
        axd.set_xlim(ax.get_xlim())
    if handles:
        fig.legend(list(handles.values()), list(handles.keys()), loc="upper center", ncol=len(handles), frameon=False,
                   bbox_to_anchor=(0.5, 1.0), handlelength=2.2, columnspacing=1.4)
    return save_fig(b, fig, "equity"), cfg["caption"]


def fig_mechanism(b):
    cfg = b.registry["figures"]["mechanism"]
    plt = mpl()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 1.8), gridspec_kw={"width_ratios": [1.0, 1.15], "wspace": 0.28})
    # (a) walk-forward nowcast of baccarat handle growth from the jet signals
    fc = b.numbers.load_csv(cfg["forecasts"])
    sm = b.numbers.load_csv(cfg["summary"])
    ok_a = fc is not None and sm is not None and len(fc) > 0
    if ok_a:
        sel = cfg["select"]
        base = fc.copy()
        for k, v in sel.items():
            base = base[base[k].astype(str) == v]
        base = base[base["month"] <= "2024-12"]                         # development months only (D20)
        for variant, color, filled, label in (("cons", MUTED, False, "Official TFMSC file (up to 31 days late)"),
                                              ("live", CAT[0], True, "Live ADS-B count (assumed)")):
            d = base[base["tfmsc_variant"] == variant]
            row = sm[(sm["target"] == sel["target"]) & (sm["spec"] == sel["spec"]) & (sm["tfmsc_variant"] == variant)
                     & (sm["covid_variant"] == sel["covid_variant"])]
            if d.empty or row.empty:
                continue
            r2 = float(row.iloc[0]["r2_os"])
            ax1.scatter(d["forecast"], d["actual"], s=9, facecolors=color if filled else "none", edgecolors=color, linewidths=0.6,
                        alpha=0.85, label=f"{label}: out-of-sample R\u00b2 {format_value(r2, 'f2')[0]}, n={len(d)}",
                        zorder=3 if filled else 2)
        style_ax(ax1)
        lim = ax1.get_xlim()
        ax1.plot(lim, lim, color=BASE, lw=0.7, zorder=1)
        lo, hi = ax1.get_ylim()
        ax1.set_ylim(lo, hi + 0.42 * (hi - lo))                  # head-room so the legend never sits on data
        ax1.set_xlabel("Forecast from jets, % year on year")
        ax1.set_ylabel("Actual baccarat handle, % y/y")
        ax1.set_title("(a) Nowcast before the state publishes", loc="left", color=INK)
        ax1.legend(loc="upper left", frameon=False, fontsize=6.2, handletextpad=0.2, borderaxespad=0.1)
    else:
        pending_panel(ax1, cfg["forecasts"])
        b.numbers.mark_pending("figure:mechanism:a")
    # (b) when each input becomes public
    cal = b.numbers.load_csv(cfg["release_calendar"])
    if cal is not None and len(cal):
        cal = cal[cal["data_month"] <= "2024-12"].copy()
        month_end = pd.PeriodIndex(cal["data_month"], freq="M").end_time.normalize()
        rows = [("TFMSC, live ADS-B (assumed)", "tfmsc_live_public", CAT[2]), ("OPSNET public (Sleeve A entry)", "opsnet_public", CAT[1]),
                ("TFMSC official file", "tfmsc_conservative_public", MUTED), ("NGCB report (exit next day)", "ngcb_public", CAT[0])]
        meds = {}
        for k, (label, col, color) in enumerate(rows):
            lag = (pd.to_datetime(cal[col]) - month_end).dt.days.dropna()
            lo, med, hi = np.percentile(lag, [10, 50, 90])
            meds[col] = med
            y = len(rows) - 1 - k
            ax2.plot([lo, hi], [y, y], color=color, lw=2.0, solid_capstyle="round")
            ax2.scatter([med], [y], s=22, color=color, zorder=3, edgecolors="white", linewidths=0.8)
            ax2.text(hi + 1.2, y, f"{label}  (median day {med:.0f})", va="center", fontsize=6.4, color=INK2)
        ax2.axvspan(meds["opsnet_public"], meds["ngcb_public"] + 1, color=CAT[1], alpha=0.10, lw=0)
        style_ax(ax2)
        ax2.set_yticks([]); ax2.spines["left"].set_visible(False)
        ax2.set_xlim(-2, 95); ax2.set_ylim(-0.6, len(rows) - 0.4)
        ax2.set_xlabel("Days after the end of the data month (bar = 10th to 90th percentile)")
        ax2.set_title("(b) Point-in-time release calendar", loc="left", color=INK)
    else:
        pending_panel(ax2, cfg["release_calendar"])
        b.numbers.mark_pending("figure:mechanism:b")
    fig.subplots_adjust(left=0.07, right=0.995, top=0.88, bottom=0.21)
    return save_fig(b, fig, "mechanism"), cfg["caption"]


def fig_capacity(b):
    cfg = b.registry["figures"]["capacity"]
    plt = mpl()
    fig, ax = plt.subplots(figsize=(3.5, 1.9))
    files = sorted(b.path("results/tables").glob(Path(cfg["glob"]).name))
    k = 0
    for f in files:
        stem = f.stem.replace("capacity_curve_", "")
        variant = None
        for suffix in ("_vwap", "_participation", "_cap"):
            if stem.endswith(suffix):
                stem, variant = stem[:-len(suffix)], suffix[1:]
        try:
            df = pd.read_csv(f)
            x, y = pd.to_numeric(df[cfg["x"]]), pd.to_numeric(df[cfg["y"]])
        except (KeyError, ValueError, OSError):
            continue
        label = cfg["labels"].get(stem, stem) + (", capped fills" if variant else "")
        ax.plot(x, y, color=CAT[list(cfg["labels"]).index(stem) % 4 if stem in cfg["labels"] else k % 4], lw=1.2,
                ls=(0, (3, 2)) if variant else "-", marker="o", ms=2.6, label=label)
        k += 1
    if k == 0:
        pending_panel(ax, cfg["glob"])
        b.numbers.mark_pending("figure:capacity")
    else:
        style_ax(ax)
        ax.set_xscale("log")
        ax.set_xlabel("Base notional per side, $")
        ax.set_ylabel("Net Sharpe ratio")
        ax.axhline(0, color=BASE, lw=0.6)
        liq = b.numbers.load_csv(cfg["liq_file"])
        if liq is not None and "deployable_usd_per_side_median" in liq.columns:
            for rule, short in (("auction", "cross"), ("patient", "1 h")):
                row = liq[liq["rule"] == rule]
                if len(row):
                    v = float(row.iloc[0]["deployable_usd_per_side_median"])
                    ax.axvline(v, color=MUTED, lw=0.8, ls=":")
                    ax.text(v, ax.get_ylim()[1], f" {short}", fontsize=6, color=INK2, va="top", ha="left")
        ax.legend(loc="lower left", frameon=False, fontsize=6.4)
    fig.subplots_adjust(left=0.15, right=0.985, top=0.97, bottom=0.22)
    return save_fig(b, fig, "capacity"), cfg["caption"]


FIGURE_BUILDERS = {"equity": fig_equity, "mechanism": fig_mechanism, "capacity": fig_capacity}


# =====================================================================================================================
# 9. THE BUILD: sections, references, assembly
# =====================================================================================================================
class Build:
    def __init__(self, root: Path = ROOT, fixture: bool = False, today: str | None = None, filler_others: bool = False,
                 fill_missing: bool = False):
        self.root = Path(root)
        self.fixture = fixture
        self.filler_others = filler_others          # fixture only: budget-sized filler for the sections another job writes
        self.fill_missing = fill_missing            # estimate: real numbers, budget-sized filler for sections that do not exist yet
        self.filler_used: list = []
        self.today = today or dt.date.today().isoformat()
        self.note_dir = self.root / "docs" / "quant_note"
        self.build_dir = self.note_dir / "_build"
        self.fixture_dir = self.build_dir / "fixture"
        self.registry = json.loads((self.note_dir / "numbers_map.json").read_text(encoding="utf-8"))
        refs = json.loads((self.note_dir / "references.json").read_text(encoding="utf-8")).get("refs", {})
        self.warnings: list = []
        self.lint: list = []
        self.counters = {"table": 0, "figure": 0}
        self.labels: dict = {}
        self.figures_used: set = set()
        self.numbers = Numbers(self)
        self.cites = Citations(self, refs)
        self.rend = Renderer(self)
        self.section_info: dict = {}

    def path(self, rel) -> Path:
        rel = str(rel).replace("\\", "/")
        if self.fixture:
            cand = self.fixture_dir / rel
            if cand.exists():
                return cand
        return self.root / rel

    def warn(self, msg: str):
        if msg not in self.warnings:
            self.warnings.append(msg)

    # ---- sections
    def section_html(self, number: int, extra_md: str = "") -> str:
        fname = SECTION_FILES[number]
        path = self.note_dir / "sections" / fname
        title = SECTION_TITLES.get(number, "Appendix" if number == 99 else "Abstract")
        use_filler = number in WORD_BUDGET and (
            (self.fixture and (not path.exists() or (self.filler_others and number in OTHER_JOB_SECTIONS)))
            or (self.fill_missing and not path.exists()))
        if use_filler or not path.exists():
            if use_filler:
                text = filler_markdown(number, title)
                self.filler_used.append(fname)
                self.warn(f"{fname}: FILLER text of {WORD_BUDGET[number]} words used ({'fixture' if self.fixture else 'estimate'} build)")
            else:
                self.numbers.mark_pending(f"section:{fname}")
                self.section_info[number] = {"file": fname, "present": False, "words": 0}
                head = f"<h2>{number}. {esc(title)}</h2>" if 0 < number < 99 else ""
                box = f'<div class="pendingbox"><strong>[PENDING:section {esc(fname)}]</strong> not written yet (another job owns this file).</div>'
                extra = self.rend.blocks(extra_md, SectionCtx(fname, number, {})) if extra_md.strip() else ""
                return head + box + extra
        else:
            text = path.read_text(encoding="utf-8")
        text, local = split_local_refs(strip_comments(text))
        text += extra_md
        ctx = SectionCtx(fname, number if 0 < number < 99 else None, local)
        body = self.rend.blocks(text, ctx)
        self.section_info[number] = {"file": fname, "present": path.exists() and not use_filler, "words": ctx.words,
                                     "budget": WORD_BUDGET.get(number)}
        if number == 0:
            return f'<div class="abstract">{body}</div>'
        return body

    def title_block(self) -> str:
        ctx = SectionCtx("title block", None, {})
        m = lambda key: self.rend.placeholder(key, ctx)
        title = self.numbers.html("meta.title")
        sub = self.numbers.html("meta.subtitle")
        by = (f"{m('meta.event')} &middot; Team: {m('meta.team')} &middot; {m('meta.note_date')} &middot; "
              f"Code: {m('meta.repo_url')} &middot; Reproduce: <code>{m('meta.repro_command')}</code>")
        return f"<h1>{title}</h1>\n<div class=\"subtitle\">{sub}</div>\n<div class=\"byline\">{by}</div>"

    def assemble(self) -> dict:
        """Convert every section, then fill the template.  Returns the pieces and the final HTML."""
        # the mechanism figure belongs to the economic foundation: add it to section 1 if no section asks for it itself
        asked = False
        for number in SECTION_FILES:
            p = self.note_dir / "sections" / SECTION_FILES[number]
            if p.exists() and re.search(r"\{\{\s*fig\s*:\s*mechanism\s*\}\}", p.read_text(encoding="utf-8")):
                asked = True
        body_parts = []
        for number in range(0, 8):
            extra = "\n\n{{fig:mechanism}}\n" if (number == 1 and not asked) else ""
            body_parts.append(self.section_html(number, extra))
        body = "\n".join(body_parts)
        appendix = self.section_html(99)
        refs_html = self.cites.render_list()
        css = (self.note_dir / "style.css").read_text(encoding="utf-8")
        tpl = (self.note_dir / "template.html").read_text(encoding="utf-8")
        watermark = ""
        if self.fixture:
            watermark = '<div class="watermark">SYNTHETIC FIXTURE: NOT RESULTS</div>'
        elif self.filler_used:
            watermark = '<div class="watermark">ESTIMATE: FILLER TEXT FOR MISSING SECTIONS</div>'

        refs_section = f"<h2>References</h2>\n{refs_html}"
        app_section = f"<h2>Appendix</h2>\n{appendix}"
        doc = (tpl.replace("%%TITLE%%", esc(self.numbers.text("meta.title") or "Quant note")).replace("%%CSS%%", css)
               .replace("%%WATERMARK%%", watermark).replace("%%TITLEBLOCK%%", self.title_block())
               .replace("%%BODY%%", body).replace("%%REFERENCES%%", refs_section).replace("%%APPENDIX%%", app_section))
        doc = merge_citation_markers(doc)
        doc = re.sub(XREF_OPEN + r"(tab|fig):([\w\-]+)" + XREF_CLOSE,
                     lambda m: self.labels.get(f"{m.group(1)}:{m.group(2)}") or self._bad_xref(m.group(0)), doc)
        return {"html": doc, "body_text": strip_tags(body)}

    def _bad_xref(self, tok: str) -> str:
        self.numbers.mark_pending("xref:" + tok[1:-1])
        return f'<span class="pending">[PENDING:ref {esc(tok[1:-1])}]</span>'


def strip_tags(h: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", h))).strip()


# =====================================================================================================================
# 10. FIXTURE: synthetic numbers to estimate the layout (never written to docs/quant_note.pdf)
# =====================================================================================================================
FILLER_SENTENCES = [
    "Casino operators on the Strip earn a large share of their gaming revenue from a small number of high-limit baccarat players, "
    "and many of those players arrive by private aircraft.",
    "The monthly gaming report from the state regulator is published weeks after the month ends, while aircraft movements are "
    "counted by the aviation authority and released on a different schedule.",
    "We therefore stamp every input with the date on which it became public and we trade only after that moment.",
    "A hedge made of regional operators removes the part of the return that is shared by every Las Vegas casino stock.",
    "Each control below was fixed before any profit and loss existed, so it cannot have been tuned to the sample.",
    "The data come from public sources and each series is described together with its release lag and its limits.",
    "None of these statements is a result; they describe the design that the numbers in the next section test.",
]


def filler_markdown(number: int, title: str) -> str:
    """Placeholder prose of the budgeted length, used only in --fixture builds for sections another job has not written yet."""
    words, para, out = WORD_BUDGET[number], [], []
    count, i = 0, 0
    while count < words:
        s = FILLER_SENTENCES[i % len(FILLER_SENTENCES)]
        para.append(s); count += len(s.split()); i += 1
        if len(para) == 3:
            out.append(" ".join(para)); para = []
    if para:
        out.append(" ".join(para))
    head = f"## {title}\n\n"
    if number == 1:
        head += "> **H1 (stated before any result).** Filler hypothesis text of the same shape as the real callout box.\n\n"
    return head + "\n\n".join(out) + "\n"


def make_fixture(b: Build) -> None:
    """Write synthetic results (same file formats as the real ones) into docs/quant_note/_build/fixture/."""
    rng = np.random.default_rng(7)
    root = b.fixture_dir
    (root / "results" / "headline").mkdir(parents=True, exist_ok=True)
    (root / "results" / "tables").mkdir(parents=True, exist_ok=True)
    (root / "results" / "lookahead_audit").mkdir(parents=True, exist_ok=True)

    def daily(idx, mu, sd, exposure=0.25):
        active = rng.random(len(idx)) < exposure
        return pd.Series(np.where(active, rng.normal(mu / exposure, sd / np.sqrt(exposure), len(idx)), 0.0), index=idx)

    def stats(r, ntr):
        sd = r.std(ddof=1)
        eq = (1 + r).cumprod()
        return {"sharpe": float(r.mean() / sd * np.sqrt(252)), "ann_return": float(r.mean() * 252), "ann_vol": float(sd * np.sqrt(252)),
                "max_drawdown": float((eq / eq.cummax().clip(lower=1) - 1).min()), "calmar": 0.1, "n_trades": ntr,
                "hit_rate": float(rng.uniform(0.48, 0.58)), "mean_trade": 0.003, "trade_t_stat": 0.8, "trade_t_stat_nw": 0.7}

    spans = {"in_sample": pd.bdate_range("2017-02-22", "2024-12-05"), "out_of_sample": pd.bdate_range("2025-01-02", "2026-09-30")}
    sleeve_mu = {"A": 0.00022, "B_live": 0.00008, "C20": 0.00012}
    sleeve_sd = {"A": 0.0105, "B_live": 0.0155, "C20": 0.0105}
    headline = {"schema_version": 1, "title": "SYNTHETIC FIXTURE", "spec": {}, "data": {"price_data_sha256": "fixture"}, "definitions": {
        "return_unit": "fixture text", "sharpe": "fixture text", "max_drawdown": "fixture text", "turnover": "fixture text",
        "hit_rate": "fixture text", "fills": "fixture text", "gross_vs_net": "fixture text"}}
    for block, idx in spans.items():
        tag = "" if block == "in_sample" else "oos_"
        data, series = {"sleeves": {}, "combined": {}, "variants": {}}, {}
        for name in sleeve_mu:
            r = daily(idx, sleeve_mu[name], sleeve_sd[name])
            series[name] = r
            gross = r + 0.0002 * (r != 0)
            pd.DataFrame({"net_ret": r, "gross_ret": gross, "exposure": (r != 0).astype(float)}).to_csv(root / "results/headline" / f"{tag}daily_{name}.csv", index_label="date")
            data["sleeves"][name] = {"span": {"first_day": str(idx[0].date()), "last_day": str(idx[-1].date()), "n_sessions": len(idx)},
                                     "net": stats(r, 66 if block == "in_sample" else 20), "gross": stats(gross, 66),
                                     "turnover": {"two_way_x_per_year": 28.5, "one_way_x_per_year": 14.2, "years": len(idx) / 252, "capital_usd": 1e6},
                                     "costs": {"ann_return_drag": 0.05, "mean_cost_per_trade_bps_of_long_leg": 60.4}, "invested_share_of_sessions": 0.23}
        eq_avg = pd.DataFrame(series).mean(axis=1)
        scale = (0.10 / (eq_avg.rolling(60).std(ddof=1).shift(1) * np.sqrt(252))).clip(upper=5.0)
        vt = eq_avg * scale
        vt_gross = (eq_avg + 0.0002) * scale
        pd.DataFrame({"equal_avg_net": eq_avg, "equal_avg_gross": eq_avg + 0.0002, "leverage_factor": scale, "vol_targeted_net": vt,
                      "vol_targeted_gross": vt_gross}).to_csv(root / "results/headline" / f"{tag}daily_combined.csv", index_label="date")
        comb = {"span": {"first_day": str(vt.dropna().index[0].date()), "last_day": str(idx[-1].date()), "n_sessions": int(vt.notna().sum())},
                "net": stats(vt.dropna(), 163 if block == "in_sample" else 55), "gross": stats(vt_gross.dropna(), 163),
                "turnover": {"two_way_x_per_year": 31.9, "one_way_x_per_year": 15.9, "years": int(vt.notna().sum()) / 252, "capital_usd": 3e6},
                "leverage_factor": {"cap": 5.0, "mean": 2.2, "share_of_days_at_cap": 0.28}}
        data["combined"] = {"vol_targeted": comb, "equal_average_unscaled": comb}
        for name in ("combined_A1", "combined_R3", "model_A2"):
            r = vt.dropna() * rng.uniform(0.9, 1.1)
            data["variants"][name] = {"net": stats(r, 150), "turnover": {"two_way_x_per_year": 30.0}}
        headline[block] = data
    headline["exec_minute"] = {"in_sample": {"combined": {"vol_targeted": {"net": {"sharpe": 0.05}}}}}
    headline["exec_vwap"] = {"in_sample": {"combined": {"vol_targeted": {"net": {"sharpe": 0.03}}}}}
    (root / "results/headline/headline.json").write_text(json.dumps(headline, indent=1), encoding="utf-8")
    for name, k in (("A", 1.0), ("B_live", 0.6), ("C20", 0.8)):
        pd.DataFrame({"notional": [1e5, 2.5e5, 5e5, 1e6, 2e6, 5e6, 1e7, 2e7],
                      "sharpe": [0.35 * k - 0.02 * i for i in range(8)]}).to_csv(root / f"results/tables/capacity_curve_{name}.csv", index=False)
    pd.DataFrame({"rule": ["auction", "patient", "immediate_10bps", "immediate_25bps"],
                  "deployable_usd_per_side_median": [3.2e6, 1.1e7, 4.0e5, 9.0e5], "deployable_usd_per_side_p10": [1.1e6, 4.0e6, 1.5e5, 3.0e5],
                  "binding_name": ["RRR", "RRR", "RRR", "RRR"], "share_days_1m_base_fits": [0.8, 0.95, 0.2, 0.45], "n_days": [115] * 4}
                 ).to_csv(root / "results/tables/liquidity_deployable_limits.csv", index=False)
    (root / "results/lookahead_audit/summary.json").write_text(json.dumps({"n_areas": 12, "n_findings": 31, "n_confirmed": 19, "n_fixed": 17, "n_open": 2}), encoding="utf-8")
    real = pd.read_csv(b.root / "results/runs.csv") if (b.root / "results/runs.csv").exists() else pd.DataFrame()
    extra = pd.DataFrame({"run_id": [f"fx{i:03d}" for i in range(90)], "timestamp_utc": "2026-10-03", "step": rng.choice(["step2", "step3", "step4", "step7_train"], 90),
                          "sleeve": rng.choice(["A", "B", "C"], 90), "variant": [f"fixture_variant_{i}" for i in range(90)], "primary": False,
                          "sample": "dev", "n_trades": rng.integers(20, 70, 90), "sharpe": rng.normal(0.1, 0.25, 90), "max_drawdown": -rng.uniform(0.2, 0.6, 90)})
    pd.concat([real, extra], ignore_index=True).to_csv(root / "results/runs.csv", index=False)


# =====================================================================================================================
# 11. PDF: Edge headless, page counting, footer stamp, checks
# =====================================================================================================================
def find_edge() -> str:
    for p in EDGE_CANDIDATES:
        if Path(p).exists():
            return p
    raise FileNotFoundError("Microsoft Edge not found; expected " + " or ".join(EDGE_CANDIDATES))


def render_pdf(html_path: Path, pdf_path: Path, build_dir: Path) -> None:
    """Print the HTML to PDF with Edge in headless mode (own throw-away profile; the process tree is killed on a timeout)."""
    if pdf_path.exists():
        pdf_path.unlink()
    profile = Path(tempfile.mkdtemp(prefix="edge_profile_", dir=build_dir))
    cmd = [find_edge(), "--headless", "--disable-gpu", "--no-pdf-header-footer", "--no-first-run", "--no-default-browser-check",
           f"--user-data-dir={profile}", f"--print-to-pdf={pdf_path}", html_path.resolve().as_uri()]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        proc.wait(timeout=EDGE_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        raise RuntimeError(f"Edge did not finish within {EDGE_TIMEOUT_S} s (process tree killed)")
    finally:
        shutil.rmtree(profile, ignore_errors=True)
    if not pdf_path.exists() or pdf_path.stat().st_size < 2000:
        raise RuntimeError(f"Edge produced no PDF at {pdf_path} (exit code {proc.returncode})")


def inspect_pdf(pdf_path: Path) -> dict:
    """Page counts: body = pages before the References page (or the Appendix if there is no References page)."""
    import pymupdf
    doc = pymupdf.open(str(pdf_path))
    n = doc.page_count
    first = []
    for page in doc:
        blocks = [b for b in page.get_text("blocks") if b[4].strip()]
        blocks.sort(key=lambda b: (round(b[1]), b[0]))
        first.append(blocks[0][4].strip() if blocks else "")
    ref_page = next((i for i, t in enumerate(first) if t.startswith("References")), None)
    app_page = next((i for i, t in enumerate(first) if t.startswith("Appendix")), None)
    ends = [x for x in (ref_page, app_page) if x is not None]
    body = min(ends) if ends else n
    fills = []
    for i, page in enumerate(doc):
        h = page.rect.height
        top, bottom = 0.45 * 72, h - 0.52 * 72
        ys = [b[3] for b in page.get_text("blocks") if b[4].strip() and b[3] <= bottom + 2]
        fills.append(round((max(ys) - top) / (bottom - top), 2) if ys else 0.0)
    size = (doc[0].rect.width, doc[0].rect.height) if n else (0, 0)
    doc.close()
    return {"pages_total": n, "body_pages": body, "references_page": None if ref_page is None else ref_page + 1,
            "appendix_page": None if app_page is None else app_page + 1, "page_fill": fills[:body], "page_size_pt": size,
            "last_body_page_fill": fills[body - 1] if body else 0.0}


def stamp_pdf(src_pdf: Path, dst_pdf: Path, body_pages: int, label: str, title: str) -> None:
    """Footer on every page ('page N of M', body vs not counted), PDF title; written to dst_pdf."""
    import pymupdf
    doc = pymupdf.open(str(src_pdf))
    n = doc.page_count
    for i, page in enumerate(doc):
        tail = f"page {i + 1} of {n}" if i < body_pages else f"page {i + 1} of {n} (not counted in the {MAX_BODY_PAGES}-page limit)"
        page.insert_text((0.55 * 72, page.rect.height - 0.27 * 72), f"{label}  |  {tail}", fontsize=7, fontname="helv", color=(0.42, 0.42, 0.40))
    doc.set_metadata({"title": title, "author": "", "subject": "Quant note", "keywords": "", "creator": "src/build_note.py", "producer": "Edge headless + pymupdf"})
    dst_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(dst_pdf), garbage=3, deflate=True)
    doc.close()


def scan_secrets(text: str) -> list:
    return [m.group(0)[:6] + "..." for pat in SECRET_PATTERNS for m in pat.finditer(text)]


# =====================================================================================================================
# 12. THE HACKATHON CHECKLIST (notes/RUBRIC.md) and the expected-numbers file
# =====================================================================================================================
def checklist(b: Build, pdf_info: dict | None, body_text: str, secrets: list) -> list:
    N, rows = b.numbers, []
    pend = lambda prefix: sorted(k for k in N.pending if k.startswith(prefix))
    # 1 page limit
    if pdf_info:
        ok = pdf_info["body_pages"] <= MAX_BODY_PAGES
        rows.append((1, "Quant note PDF, at most 5 pages excluding references and appendix", "PASS" if ok else "FAIL",
                     f"{pdf_info['body_pages']} body page(s); last body page {pdf_info['last_body_page_fill']:.0%} full"))
    else:
        rows.append((1, "Quant note PDF, at most 5 pages excluding references and appendix", "PENDING", "no PDF built"))
    # 2 hypothesis before results
    s0, s1 = b.note_dir / "sections" / SECTION_FILES[0], b.note_dir / "sections" / SECTION_FILES[1]
    t0 = s0.read_text(encoding="utf-8").lower() if s0.exists() else ""
    t1 = s1.read_text(encoding="utf-8").lower() if s1.exists() else ""
    first_sentence = re.sub(r"[\*#>\s]+", " ", t0).strip()[:140]
    if not s1.exists():
        rows.append((2, "Hypothesis stated before results", "PENDING", "section 1 not written yet"))
    else:
        ok = "hypothes" in t1 and "hypothes" in first_sentence
        rows.append((2, "Hypothesis stated before results", "PASS" if ok else "FAIL",
                     "abstract opens with the hypothesis; section 1 (before the results) states it" if ok else "abstract or section 1 lacks the hypothesis"))
    # 3 IS and OOS separately, net of costs
    p3 = pend("headline.")
    rows.append((3, "In-sample and out-of-sample reported separately, net of costs", "PASS" if not p3 else "PENDING",
                 "two separate tables, all cells filled" if not p3 else f"{len(p3)} headline value(s) missing, e.g. {p3[0]}"))
    # 4 Sharpe, drawdown, turnover, equity curve
    cols = [c[0] for c in b.registry["tables"]["results"]["columns"]]
    has_cols = {"sharpe", "maxdd", "turnover"} <= set(cols)
    p4 = pend("figure:equity")
    rows.append((4, "Sharpe, max drawdown, turnover and an equity curve included", "PASS" if has_cols and not p4 else "PENDING" if has_cols else "FAIL",
                 "table columns present; equity curves drawn from data" if has_cols and not p4 else
                 "equity curve data missing: " + ", ".join(p4) if p4 else "a required column is missing"))
    # 5 risk + liquidity sections
    miss = [SECTION_FILES[k] for k in (5, 6) if not (b.note_dir / "sections" / SECTION_FILES[k]).exists()]
    rows.append((5, "Risk management and liquidity/capacity sections included", "PASS" if not miss else "PENDING",
                 "sections 5 and 6 present" if not miss else "missing: " + ", ".join(miss)))
    # 6 number of variants disclosed
    nv = N.text("runs.n_variants", "int")
    in_text = nv is not None and re.search(r"(?<![\d,.])" + re.escape(nv) + r"(?![\d,])", body_text) is not None
    rows.append((6, "Number of strategy variants tested disclosed", "PASS" if in_text else "FAIL" if nv else "PENDING",
                 f"N = {nv} printed in the body" if in_text else "runs.n_variants not available" if not nv else "N is not printed in the body"))
    # 7 repo + README + dependency file
    repo = N.text("meta.repo_url")
    has_readme = (b.root / "README.md").exists()
    has_deps = any((b.root / f).exists() for f in ("requirements.txt", "pyproject.toml"))
    miss7 = [x for x, v in (("repo URL in meta.json", repo), ("README.md", has_readme), ("requirements.txt/pyproject.toml", has_deps)) if not v]
    rows.append((7, "Public GitHub repo linked, with a README and dependency file", "PASS" if not miss7 else "PENDING", "all present" if not miss7 else "missing: " + ", ".join(miss7)))
    # 8 one command reproduces the headline numbers
    exp = b.note_dir / "expected_numbers.json"
    has_repro = (b.root / "src" / "reproduce.py").exists()
    rows.append((8, "One command reproduces the headline numbers", "PASS" if has_repro and exp.exists() else "PENDING",
                 f"{N.text('meta.repro_command') or 'src.reproduce'} + expected_numbers.json" if has_repro and exp.exists() else "src/reproduce.py or expected_numbers.json missing"))
    # 9 no keys / licensed data (note text scan; the repo-wide scan is another job)
    gi = (b.root / ".gitignore").read_text(encoding="utf-8") if (b.root / ".gitignore").exists() else ""
    ign = all(x in gi for x in (".env", "credentials.json"))
    rows.append((9, "No API keys or licensed raw data committed", "PASS" if not secrets and ign else "FAIL",
                 "no key patterns in the note; .env and credentials.json are git-ignored (repo-wide scan: submission job)" if not secrets and ign
                 else f"key-like strings in the note: {secrets}" if secrets else ".gitignore lacks .env / credentials.json"))
    rows.append((10, "All team members listed on Devpost", "OWNER", "owner's task"))
    return rows


def put_nested(doc: dict, parts: list, value) -> None:
    cur = doc
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = value


def export_expected(b: Build, path: Path, complete: bool) -> dict:
    """The headline numbers the note shows, with the SAME paths as results/headline/headline.json, for `reproduce --check`."""
    N = b.numbers
    prefixes = tuple(b.registry.get("expected", {}).get("prefixes", ["in_sample.", "out_of_sample."]))
    doc = {"schema_version": 1,
           "_comment": ("Written by src/build_note.py from results/headline/headline.json: the headline numbers the quant note shows "
                        "(same paths, full precision). `python -m src.reproduce --check` compares a fresh run with the in_sample./"
                        "out_of_sample. numbers below; note_display and note_computed are provenance only."),
           "complete": bool(complete)}
    sha = N.value("headline.meta.price_sha256")
    if sha is not MISSING:
        doc["data"] = {"price_data_sha256": sha}
    display, computed = {}, {}
    for key, u in sorted(N.used.items()):
        raw, canon = u["raw"], u["canonical"]
        if u.get("display") is not None:
            display[key] = u["display"]
        if canon and canon.startswith(prefixes) and isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(float(raw)):
            put_nested(doc, canon.split("."), raw)
        elif key.startswith("headline.") and key.rsplit("_", 1)[-1] in ("is", "oos") and isinstance(raw, (int, float)) and "dsr" in key:
            computed[key] = raw
    doc["note_display"], doc["note_computed"] = display, computed
    doc["pending"] = sorted(N.pending)
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return doc


def verify_spec_against_code(b: Build) -> list:
    """Warn if docs/quant_note/spec.json disagrees with the constants in the code (so the note cannot drift from the code)."""
    spec = json.loads((b.note_dir / "spec.json").read_text(encoding="utf-8"))
    problems = []

    def check(name, code_value):
        if code_value is not None and abs(float(spec[name]) - float(code_value)) > 1e-12:
            problems.append(f"spec.json {name}={spec[name]} but code has {code_value}")
    try:
        from src.lib.costs import CostModel
        cm = CostModel()
        check("fee_bps", cm.fee_bps); check("default_half_spread_bps", cm.default_half_spread_bps)
        check("impact_k", cm.impact_k); check("borrow_annual", cm.borrow_annual)
    except Exception as exc:
        problems.append(f"could not check costs: {exc!r}")
    try:
        txt = (b.root / "src" / "lib" / "metrics.py").read_text(encoding="utf-8")
        m = re.search(r"def vol_target\([^)]*target: float = ([\d.]+), lookback: int = (\d+)", txt)
        if m:
            check("vol_target", m.group(1)); check("vol_lookback", m.group(2))
        m = re.search(r"def summarize\([^)]*periods: int = (\d+)", txt)
        if m:
            check("periods_per_year", m.group(1))
        txt = (b.root / "src" / "lib" / "sleeves.py").read_text(encoding="utf-8")
        for name, pat in (("min_prior_months", r'"min_periods":\s*(\d+)'), ("z_cap", r'"z_cap":\s*([\d.]+)'), ("threshold_C", r'"threshold_k":\s*([\d.]+)')):
            m = re.search(pat, txt)
            if m:
                check(name, m.group(1))
    except OSError as exc:
        problems.append(f"could not read code files: {exc!r}")
    return problems


# =====================================================================================================================
# 13. COMMAND LINE
# =====================================================================================================================
def build_note(root: Path = ROOT, fixture: bool = False, html_only: bool = False, strict: bool = False, write_expected: bool = True,
               allow_over_limit: bool = False, out_pdf: Path | None = None, max_body_pages: int = MAX_BODY_PAGES,
               today: str | None = None, filler_others: bool = False, estimate: bool = False, log=print) -> dict:
    t0 = time.time()
    b = Build(root, fixture, today, filler_others, fill_missing=estimate)
    b.build_dir.mkdir(parents=True, exist_ok=True)
    if fixture:
        if b.fixture_dir.exists():
            shutil.rmtree(b.fixture_dir, ignore_errors=True)
        make_fixture(b)
        # fill the title-block gaps the owner will fill, only in the fixture
        b.numbers.defaults.update({"meta.team": "Fixture team", "meta.repo_url": "https://github.com/fixture/repo"})
    spec_problems = verify_spec_against_code(b)
    pieces = b.assemble()
    html_path = b.build_dir / ("quant_note_fixture.html" if fixture else "quant_note.html")
    html_path.write_text(pieces["html"], encoding="utf-8")
    secrets = scan_secrets(pieces["html"])
    result = {"html": str(html_path), "pending": dict(b.numbers.pending), "warnings": list(b.warnings), "spec_problems": spec_problems,
              "citation_problems": list(b.cites.unresolved), "secrets": secrets, "sections": b.section_info,
              "n_references": len(b.cites.order), "lint": b.lint[:200], "n_lint": len(b.lint), "pdf": None, "pdf_info": None}
    if not html_only:
        raw_pdf = b.build_dir / ("quant_note_fixture_raw.pdf" if fixture else "quant_note_raw.pdf")
        render_pdf(html_path, raw_pdf, b.build_dir)
        info = inspect_pdf(raw_pdf)
        result["pdf_info"] = info
        # how much text would have to go (or may be added): content in page-equivalents against the limit
        content = float(sum(info["page_fill"]))
        words = sum(v.get("words", 0) for k, v in b.section_info.items() if k != 99)
        per_page = words / content if content else 0.0
        result["fit"] = {"content_pages": round(content, 2), "limit": max_body_pages, "body_words": words,
                         "words_per_page": round(per_page), "words_to_cut": max(0, round((content - max_body_pages) * per_page)),
                         "words_that_still_fit": max(0, round((max_body_pages - content) * per_page))}
        label = b.numbers.text("meta.event") or "Quant note"
        title = b.numbers.text("meta.title") or "Quant note"
        too_long = info["body_pages"] > max_body_pages
        if fixture:
            target = b.build_dir / "quant_note_fixture.pdf"
        elif estimate:
            target = b.build_dir / "quant_note_estimate.pdf"
        elif too_long and not allow_over_limit:
            target = b.build_dir / "quant_note_OVER_LIMIT.pdf"
        else:
            target = Path(out_pdf) if out_pdf else b.root / "docs" / "quant_note.pdf"
        strict_problems = (list(b.numbers.pending) + b.cites.unresolved + spec_problems + secrets) if strict else []
        if strict and strict_problems and not fixture:
            target = b.build_dir / "quant_note_STRICT_FAILED.pdf"
        stamp_pdf(raw_pdf, target, info["body_pages"], ("SYNTHETIC FIXTURE  |  " if fixture else "") + label, title)
        result["pdf"] = str(target)
        result["over_limit"] = too_long
        result["strict_problems"] = strict_problems
    complete = not b.numbers.pending
    if write_expected and not fixture and not estimate:
        export_expected(b, b.note_dir / "expected_numbers.json", complete)
    rows = checklist(b, result["pdf_info"], pieces["body_text"], secrets)
    result["checklist"] = rows
    result["seconds"] = round(time.time() - t0, 1)
    (b.build_dir / ("build_report_fixture.json" if fixture else "build_report.json")).write_text(
        json.dumps(result, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
    report(result, log, fixture)
    return result


def report(r: dict, log, fixture: bool) -> None:
    log("")
    log("=" * 100)
    log("QUANT NOTE BUILD" + ("  (SYNTHETIC FIXTURE: layout estimate only)" if fixture else ""))
    log("=" * 100)
    info = r.get("pdf_info")
    if info:
        fills = " ".join(f"{x:.0%}" for x in info["page_fill"])
        log(f"pages: {info['pages_total']} total, BODY = {info['body_pages']} (limit {MAX_BODY_PAGES}); fill by body page: {fills}; "
            f"references on page {info['references_page']}, appendix on page {info['appendix_page']}")
        log(f"pdf: {r['pdf']}")
        fit = r.get("fit")
        if fit:
            advice = (f"cut about {fit['words_to_cut']} words" if fit["words_to_cut"] else f"about {fit['words_that_still_fit']} more words would still fit")
            log(f"fit: content = {fit['content_pages']} page-equivalents against a limit of {fit['limit']} ({fit['body_words']} body words, "
                f"about {fit['words_per_page']} per page): {advice}")
    log("section words (actual / budget): " + ", ".join(f"{k}:{v.get('words', 0)}/{v.get('budget') or '-'}" for k, v in sorted(r["sections"].items())))
    log(f"references used: {r['n_references']}")
    pend = r["pending"]
    log(f"PENDING markers: {len(pend)}" + ("" if not pend else "  ->  " + "; ".join(list(pend)[:25]) + (" ..." if len(pend) > 25 else "")))
    for label, items in (("warnings", r["warnings"]), ("spec vs code", r["spec_problems"]), ("citations", r["citation_problems"]), ("SECRET-LIKE TEXT", r["secrets"])):
        if items:
            log(f"{label}: " + " | ".join(str(x) for x in items[:10]))
    log(f"numbers that look hand-typed (advisory): {r['n_lint']}" + ("" if not r["lint"] else "  e.g. " + "; ".join(f"{f}: {t}" for f, t in r["lint"][:8])))
    log("-" * 100)
    log("SUBMISSION CHECKLIST (notes/RUBRIC.md)")
    for num, text, status, detail in r["checklist"]:
        log(f"  {num:2d}. [{status:7s}] {text}  ({detail})")
    if r.get("over_limit"):
        log("FAIL: the body is over the page limit; the PDF was NOT written to docs/quant_note.pdf")
    if r.get("strict_problems"):
        log(f"STRICT FAIL: {len(r['strict_problems'])} problem(s): " + "; ".join(str(x) for x in r["strict_problems"][:12]))
    log(f"done in {r['seconds']} s")


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass
    ap = argparse.ArgumentParser(prog="python -m src.build_note", description="Build docs/quant_note.pdf from docs/quant_note/sections/*.md")
    ap.add_argument("--strict", action="store_true", help="fail on any pending marker, unresolved citation, spec/code mismatch or key-like text")
    ap.add_argument("--fixture", action="store_true", help="layout estimate with SYNTHETIC numbers (never written to docs/quant_note.pdf)")
    ap.add_argument("--html-only", action="store_true", help="write the HTML only (no Edge, no PDF)")
    ap.add_argument("--no-expected", action="store_true", help="do not rewrite docs/quant_note/expected_numbers.json")
    ap.add_argument("--allow-over-limit", action="store_true", help="write docs/quant_note.pdf even if the body is over the page limit (debugging)")
    ap.add_argument("--estimate", action="store_true", help="real numbers, budget-sized filler for sections that do not exist yet (fit check; never written to docs/quant_note.pdf)")
    ap.add_argument("--filler-others", action="store_true", help="with --fixture: budget-sized filler for sections 1, 2 and 5 even if they exist")
    ap.add_argument("--max-body-pages", type=int, default=MAX_BODY_PAGES)
    ap.add_argument("--out", default=None, help="PDF path (default docs/quant_note.pdf)")
    args = ap.parse_args(argv)
    res = build_note(fixture=args.fixture, html_only=args.html_only, strict=args.strict, write_expected=not args.no_expected,
                     allow_over_limit=args.allow_over_limit, out_pdf=Path(args.out) if args.out else None, max_body_pages=args.max_body_pages,
                     filler_others=args.filler_others, estimate=args.estimate)
    failed = bool(res.get("over_limit")) or bool(res.get("strict_problems"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
