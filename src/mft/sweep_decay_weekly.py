"""
sweep_decay_weekly.py -- decay sweep for the WEEKLY jets signal family ('weekly' = assumed live, 'weekly_lag30' = 30 days later).

THIN WRAPPER, no sweep engine of its own. The sweep (decayed signal, forward returns, Spearman IC, event-date shuffle p, Benjamini-Hochberg q,
bootstrap CI and split halves through the verified src/lib/sweep.py, dollar-weighted correlation next to the rank IC, selftest) is
src/mft/sweep_decay.py, imported and used unchanged. This file
  1. registers the family  weekly = ('weekly', 'weekly_lag30')  and patches ONE function in memory (sd.group_signals: the original adds up exactly three
     sources, the weekly family has two); the patch is applied on import, so the joblib workers get it too,
  2. runs the same steps as sd.main (prep, shuffle chunks, tables), drops the 'ALL' group (it would add the two timings of the SAME weekly signal:
     meaningless) and recomputes Benjamini-Hochberg q over the whole family of unique tests,
  3. checks what matters for these inputs (REPORT.md section 5): the library's row-shuffle p against the event-date p, and the COVID weeks the v1 weekly
     sleeve skips (no events 2020-03..2021-11) but sweep_decay keeps.

  python -m src.mft.sweep_decay_weekly --selftest      # sweep_decay's own checks on the weekly events
  python -m src.mft.sweep_decay_weekly                 # full run (resumable chunks), then the combine step and REPORT.md
  python -m src.mft.sweep_decay_weekly --report-only   # tables and report from the chunks that exist
Out: sandbox/mft/sweep/weekly/  REPORT.md  best_tau.csv  results_family.csv  best_tau_dollar.csv  results_family_dollar.csv  covid_sensitivity.csv
     row_shuffle_check.csv  run.log  selftest.log
Development sample only (decisions 2018-05..2024-12, forward windows inside it). Data-mined: say so wherever the numbers are quoted.
Data: Databento XNAS.ITCH ohlcv-1m (https://databento.com/docs/schemas-and-data-formats/ohlcv, accessed 2026-10-03); events from FAA TFMSC and OPSNET counts.
"""
import src  # noqa: F401  (always first: puts this process under the memory cap)

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from src.lib import sweep as libsweep
from src.mft import sweep_decay as sd

SOURCES = ("weekly", "weekly_lag30")
OUT = sd.SWEEP_DIR / "weekly"
COVID_ROWS = ("2020-02-14", "2021-11-30")            # decisions whose forward window can touch 2020-03-01..2021-11-30 (10 sessions ahead)


def group_signals(W, prep, sources, perms):
    """sweep_decay.group_signals for any number of sources: u per source, then ALL = their sum (same float order as the original)."""
    parts = [W[s] @ prep[f"{s}_sgn"][perms[s]] for s in sources]
    return parts + [sum(parts[1:], parts[0])]


sd.FAMILIES["weekly"] = SOURCES                      # register the family ...
sd.group_signals = group_signals                     # ... and the 2-source version (also runs in the workers, which import this module)


def run_chunk(*args):
    """Worker entry point. Run as `python -m`, this module is __main__ and joblib ships the function by value, so the worker would not see the family
    or the patch: importing the module by its real name here applies both (module level code above) before sweep_decay.null_ics runs."""
    import src.mft.sweep_decay_weekly  # noqa: F401
    return sd.null_ics(*args)


def combine(df, best, rank=None):
    """Drop 'ALL', recompute q over the family of unique tests, `works` on that q. Returns (df, best).
    For the dollar-weighted statistic pass the rank table as `rank`: it was tested first, so its tests count in q as well."""
    df = df[df["group"].isin(SOURCES)].copy()
    p = df["p_two"].to_numpy() if rank is None else np.r_[df["p_two"], rank.loc[rank["group"].isin(SOURCES), "p_two"]]
    df["q_family"] = multipletests(p, method="fdr_bh")[1][:len(df)]
    df["works"] = (df["ic"] > 0) & (df["q_family"] <= 0.10) & df["stable"]
    df["n_tests_family"] = len(p)
    best = best[best["group"].isin(SOURCES)].drop(columns=[c for c in ("q_bh", "q_bh_target", "works") if c in best.columns])
    q = df.rename(columns={"tau": "best_tau"})[["group", "best_tau", "horizon", "target", "q_family", "works"]]
    best = best.merge(q, on=["group", "best_tau", "horizon", "target"], how="left")
    best["n_tests_family"] = len(p)
    return df, best


def row_shuffle_check(prep, R, df, n_perm=2000, backend="auto"):
    """The library's own permutation p (rows shuffled) on the 3 strongest spread cells, next to the event-date p of the sweep."""
    U = sd.observed_signals(prep, SOURCES)
    rows = []
    for r in df[df["target"] == "spread"].sort_values("p_two").head(3).itertuples():
        ti, gi, h = [sd.tau_name(t) for t in sd.TAUS].index(r.tau), SOURCES.index(r.group), sd.HORIZONS.index(r.horizon)
        X, Y = sd.unit_rank(U[ti][gi])[None, :], R[5][:, h][None, :]
        m = libsweep.mc_stats(X, Y, np.ones(X.shape, bool), n_perm=n_perm, n_boot=0, backend=backend, n_jobs=1)
        rows.append({"group": r.group, "tau": r.tau, "horizon": r.horizon, "ic": r.ic, "r_mc_stats": float(m["r_obs"].iat[0]), "rows": int(m["n"].iat[0]),
                     "p_row_shuffle": float(m["p_perm"].iat[0]), "p_event_date": r.p_two})
    return pd.DataFrame(rows)


def covid_sensitivity(prep):
    """Observed spread IC with and without the decisions dated in the COVID window, per source x tau x horizon (no p-values)."""
    d = prep["date_ord"]
    keep = ~((d >= np.datetime64(COVID_ROWS[0], "D").astype("int64")) & (d <= np.datetime64(COVID_ROWS[1], "D").astype("int64")))
    R_all, R_cut = sd.target_ranks(prep["Z"]), sd.target_ranks(prep["Z"][keep])
    U = sd.observed_signals(prep, SOURCES)
    rows = []
    for ti, tau in enumerate(sd.TAUS):
        for gi, s in enumerate(SOURCES):
            a, c = sd.ics(U[ti][gi], R_all)[5], sd.ics(U[ti][gi][keep], R_cut)[5]
            rows += [{"group": s, "tau": sd.tau_name(tau), "horizon": hz, "ic_all": a[h], "ic_without_covid_rows": c[h]} for h, hz in enumerate(sd.HORIZONS)]
    return pd.DataFrame(rows), int((~keep).sum()), int(len(keep))


def write_report(df, best, chk, cov, n_cut, n_all, B, meta, usd, best_usd):
    f, surv = sd.fmt, df[df["q_family"] <= 0.10]
    L = ["# Weekly jets signal: which decay speed (tau) lines up with the next price moves?", "",
         "Job `sweep_weekly` (v2 research). Sources `weekly` (assumed live: public Monday 17:00 ET after the week) and `weekly_lag30` (public 30 days after "
         "the week), kept separate. **Development sample only** (decisions 2018-05..2024-12, forward windows inside it; 2025-26 never read). "
         f"**Data-mined: {len(df)} tests, not a pre-registered test.** Engine = `src/mft/sweep_decay.py` (unchanged, see its REPORT for the method); this is the weekly view.", "",
         "## 1. Answer", ""]
    if len(surv) == 0:
        L.append(f"- **No cell survives the multiple-testing correction.** None of the {len(df)} tests has a Benjamini-Hochberg q <= 0.10 over the whole family "
                 "(2 sources x 8 decay settings x 6 horizons x 6 targets): at no decay speed does the weekly signal line up, in rank order, with the next moves of the "
                 "stocks more than shuffled event dates do.")
    else:
        L.append(f"- **{len(surv)} of {len(df)} cells have q <= 0.10** ({int((surv.ic > 0).sum())} with IC > 0 = trading with the signal paid, {int((surv.ic < 0).sum())} with "
                 f"IC < 0 = the market moved against it); {int(df['works'].sum())} pass `works` (IC > 0, q <= 0.10, same sign in both halves). By source: "
                 + "; ".join(f"{s}: {int(((surv.group == s) & (surv.ic > 0)).sum())} positive / {int(((surv.group == s) & (surv.ic < 0)).sum())} negative" for s in SOURCES) + ". Section 3.")
    L.append(f"- p < 0.05 in {int((df.p_two < 0.05).sum())} of {len(df)} cells (noise alone gives about {0.05 * len(df):.0f}); IC > 0 in {int((df.ic > 0).sum())} "
             f"(noise gives about half); smallest p = {df.p_two.min():.4f} (floor with B = {B} shuffles: {1 / (B + 1):.4f}).")
    L.append(f"- **Dollar-weighted correlation (added in December 2026):** {int((usd.q_family <= 0.10).sum())} of {len(usd)} cells have q <= 0.10 and {int(usd.works.sum())} pass "
             f"`works`, counting the {len(df) + len(usd)} tests of both statistics. It is there because the rank IC hardly sees the decay speed (fading keeps the ranks) and often misses "
             "a real effect with a half-life up to about 3 sessions. Same shuffles; all cells in `results_family_dollar.csv`.")
    sp = best[best.target == "spread"]
    for s in SOURCES:
        t = sp[sp.group == s].sort_values("ic", ascending=False).iloc[0]
        L.append(f"- `{s}`, spread: most favourable cell = tau {t['best_tau']} at {t['horizon']}, IC {t['ic']:+.3f}, p {t['p_two']:.3f}, q (family) {t['q_family']:.2f}, "
                 f"p after choosing the best of 8 taus {t['p_best_tau']:.2f}.")
    rec = []
    for s in SOURCES:
        ok = df[(df.group == s) & (df.target == "spread") & df.works]
        rec.append(f"`{s}`: corrected-significant and positive on the spread at tau {{{', '.join(sorted(set(ok.tau)))}}}: take these into the walk-forward grid." if len(ok) else
                   f"`{s}`: no tau earns a positive, corrected-significant spread IC, so tau cannot be tuned on this table; keep the contract default (3 sessions) as a "
                   "placeholder and let the walk-forward decide how much weight the source gets.")
    L += ["- **What to do:** " + " ".join(rec), "", "## 2. Best tau per source and horizon", "",
          f"Test count: **{len(df)}** = 2 sources x 8 decay settings x 6 horizons x 6 targets (pooled, MGM, WYNN, RRR, BYD, spread); {B} event-date shuffles per test. "
          "`best tau` = highest IC of the 8 settings (`hold` = the v1 rule); `p` its own two-sided shuffle p; `q fam` Benjamini-Hochberg over all tests; `p best-tau` the one-sided p "
          "after choosing the best of 8 (same shuffles); IC 18-21 / 22-24 = the two halves; `stable` = same sign in both. All 72 (source, horizon, target) rows are in `best_tau.csv`.", ""]
    for tg in ("spread", "pooled"):
        rows = [[r.group, r.horizon, r.best_tau, f(r.ic), f(r.p_two, 4), f(r.q_family, 3), f(r.p_best_tau, 3), f(r.ic_h1), f(r.ic_h2), "yes" if r.stable else "no", f(r.ic_hold)]
                for r in best[best.target == tg].itertuples()]
        L += [f"### Target: {tg}", "", sd.md_table(["source", "horizon", "best tau", "IC", "p", "q fam", "p best-tau", "IC 18-21", "IC 22-24", "stable", "IC hold"], rows), ""]
    rows = [[r.group, r.horizon, r.best_tau, f(r.ic), f(r.p_two, 4), f(r.q_family, 3), f(r.p_best_tau, 3), f(r.ic_h1), f(r.ic_h2)]
            for r in best_usd[best_usd.target == "spread"].itertuples()]
    L += ["### Target: spread, dollar-weighted correlation instead of the rank IC", "",
          sd.md_table(["source", "horizon", "best tau", "correlation", "p", "q both", "p best-tau", "r 18-21", "r 22-24"], rows), ""]
    L += ["## 3. IC of the spread by decay setting (`*` p < 0.05, `**` q(family) <= 0.10)", ""]
    cols = [sd.tau_name(t) for t in sd.TAUS]
    for s in SOURCES:
        sub = df[(df.group == s) & (df.target == "spread")]
        pv = lambda v: sub.pivot(index="horizon", columns="tau", values=v).reindex(index=sd.HORIZONS, columns=cols)
        ic, p, q = pv("ic"), pv("p_two"), pv("q_family")
        mk = lambda h, c: "**" if q.loc[h, c] <= 0.10 else ("*" if p.loc[h, c] < 0.05 else "")
        L += [f"**{s}** (tau in trading sessions)", "", sd.md_table(["horizon"] + cols, [[h] + [f(ic.loc[h, c]) + mk(h, c) for c in cols] for h in sd.HORIZONS]), ""]
    if len(surv):
        L += ["Cells with q(family) <= 0.10 (first 30):", "", sd.md_table(["source", "target", "horizon", "tau", "IC", "p", "q fam", "IC 18-21", "IC 22-24", "stable"],
              [[r.group, r.target, r.horizon, r.tau, f(r.ic), f(r.p_two, 4), f(r.q_family, 3), f(r.ic_h1), f(r.ic_h2), "yes" if r.stable else "no"]
               for r in surv.sort_values("q_family").head(30).itertuples()]), ""]
    top = df.sort_values("p_two").head(1).iloc[0]
    n_move = int((cov.loc[cov.groupby(["group", "horizon"]).ic_all.idxmax()].set_index(["group", "horizon"]).tau !=
                  cov.loc[cov.groupby(["group", "horizon"]).ic_without_covid_rows.idxmax()].set_index(["group", "horizon"]).tau).sum())
    L += ["## 4. Time of day", "",
          "Decisions run every 30 minutes 10:00-15:30 ET and are pooled: the weekly signal changes once a week, so the time of day changes the price paid, not the signal. "
          "Which hour is cheap is answered by the cost model (src/mft/costs.py), not here.", "",
          "## 5. Checks on the reused code", "",
          "- **The library's permutation p is not usable here.** `src/lib/sweep.py` `mc_stats(n_perm=...)` shuffles individual rows. The "
          f"{meta['n_obs']:,} decision rows overlap heavily (30-minute steps, 1-10 session horizons) and come from about 250 weekly events, so a row shuffle treats overlapping rows as "
          "independent and its p is far too small. The three strongest spread cells, both ways (the correlation itself is identical):", "",
          sd.md_table(["source", "tau", "horizon", "IC (sweep)", "r (mc_stats)", "rows", "p row shuffle (library)", "p event-date shuffle"],
                      [[r.group, r.tau, r.horizon, f(r.ic), f(r.r_mc_stats), r.rows, f(r.p_row_shuffle, 4), f(r.p_event_date, 4)] for r in chk.itertuples()]), "",
          "- **Date gate.** The library's `sweep()` compares days (`public_date < decision day`). `sweep_decay` never calls it: its events enter when "
          "`info_ts < decision minute` and the entry price is the last bar before the decision minute (both covered by its selftest, `selftest.log`), so nothing from the "
          "decision minute itself is used.",
          f"- **COVID weeks.** v1's weekly sleeve skips 2020-03..2021-11 (no events there) but sweep_decay keeps those decision times, where the signal is only a fading memory "
          f"against the crash returns. Spread IC recomputed without the {n_cut:,} of {n_all:,} decision rows dated {COVID_ROWS[0]}..{COVID_ROWS[1]}: largest change "
          f"{(cov.ic_without_covid_rows - cov.ic_all).abs().max():.3f}; the best tau moves in {n_move} of 12 (source, horizon) pairs (`covid_sensitivity.csv`; observed IC only).", "",
          "## 6. Limits", "",
          f"- {len(df)} cells from one data set: about {0.05 * len(df):.0f} are below p = 0.05 by luck. The effective sample is the event count ({meta['n_events']}; "
          f"{meta['n_events_in_sample']} dated inside the sample window), not the row count.",
          "- `weekly` is public on Monday 17:00 ET only if a live ADS-B/FAA feed reproduces the official counts (an assumption, `live_assumed`); `weekly_lag30` needs "
          "such a feed too: the official counts come 31 days after the end of the month, later than 30 days after any week of it.",
          "- Returns are log, divided by the stock's past-only 20-day sigma; prices are Nasdaq-venue one-minute bars. IC is not P&L: no costs here.",
          "- IC < 0 means the market moved against the signal (a reversal). It is reported as found, never flipped after the fact.",
          "- v2 research on 2018-05..2024-12 only; nothing here touches the v1 pre-registered holdout or any 2025-26 data.", "",
          "Run: `python -m src.mft.sweep_decay_weekly` (chunks in `chunks/`), `--selftest` for the checks."]
    (OUT / "REPORT.md").write_text("\n".join(L), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--shuffles", type=int, default=2250, help="event-date shuffles, rounded up to a multiple of --chunk and minus one (2250 -> B = 2249)")
    ap.add_argument("--chunk", type=int, default=250)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args(argv)
    sd.lower_priority()
    (OUT / "chunks").mkdir(parents=True, exist_ok=True)
    logp, prep_path = OUT / "run.log", OUT / "prep.npz"
    sd.log("building decision grid, forward returns and events ...", logp)
    sd.build_prep(SOURCES, prep_path)
    prep = sd.load_prep(prep_path)
    meta = json.loads(str(prep["meta"]))
    sd.log(f"prep: {meta}", logp)
    if a.selftest:
        good = sd.selftest("weekly", prep_path)
        sd.log("SELFTEST " + ("PASSED" if good else "FAILED"), logp)
        return 0 if good else 1
    if not a.report_only:
        from joblib import Parallel, delayed
        K = -(-a.shuffles // a.chunk)
        todo = [(ti, k) for k in range(K) for ti in range(len(sd.TAUS))]
        sd.log(f"{len(todo)} tasks ({len(sd.TAUS)} decay settings x {K} chunks of {a.chunk}), B={K * a.chunk - 1}, jobs={a.jobs}", logp)
        t0 = time.time()
        for i, fn in enumerate(Parallel(n_jobs=a.jobs, backend="loky", return_as="generator_unordered")(
                delayed(run_chunk)(str(prep_path), "weekly", ti, k, a.chunk, str(OUT)) for ti, k in todo), 1):
            if i % 8 == 0 or i == len(todo):
                sd.log(f"{i}/{len(todo)} tasks done, {time.time() - t0:.0f}s elapsed", logp)
    obs, null, B = sd.assemble(OUT, sd.inputs_key(prep, a.chunk))
    R = sd.target_ranks(prep["Z"])
    df, best, parity, be = sd.make_tables(prep, SOURCES, R, obs[:, 0], null[:, :, 0], B, "auto", a.boot)
    usd, best_usd, _, _ = sd.make_tables(prep, SOURCES, sd.target_ranks(prep["Z"], sd.unit), obs[:, 1], null[:, :, 1], B, "auto", a.boot, sd.unit)
    usd, best_usd = combine(usd, best_usd, df)
    df, best = combine(df, best)
    chk, (cov, n_cut, n_all) = row_shuffle_check(prep, R, df), covid_sensitivity(prep)
    df.to_csv(OUT / "results_family.csv", index=False)
    best.to_csv(OUT / "best_tau.csv", index=False)
    usd.to_csv(OUT / "results_family_dollar.csv", index=False)
    best_usd.to_csv(OUT / "best_tau_dollar.csv", index=False)
    chk.to_csv(OUT / "row_shuffle_check.csv", index=False)
    cov.to_csv(OUT / "covid_sensitivity.csv", index=False)
    write_report(df, best, chk, cov, n_cut, n_all, B, meta, usd, best_usd)
    sd.log(f"B={B}: {len(df)} tests, {int((df.q_family <= 0.10).sum())} with q<=0.10, {int((df.p_two < 0.05).sum())} with p<0.05; library parity {parity:.1e}; REPORT.md written", logp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
