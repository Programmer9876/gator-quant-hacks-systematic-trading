"""
tests/test_repair_research.py -- regression tests for the repaired research modules: the Step 1 event study, the
confidence pack (C1, C2, C3, C4, C5), the correlation sweep, the risk diagnostics and the quant note.

Every test fails on the code before the repair (audit findings confidence-pack-1 .. 10 and stats-overfit SO-03, SO-08,
SO-11, SO-15, SO-17, SO-18, and SO-02 and SO-14 as far as the note is concerned; finding 4 is tested in
tests/test_conf_c2_placebo.py). All inputs are made up here: no private data, no network.

Run:  python -m pytest tests/test_repair_research.py -q
"""
from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.lib import calendar as cal

DEV_MONTHS = [str(m) for m in pd.period_range("2016-01", "2024-12", freq="M")]
COVID = [m for m in DEV_MONTHS if "2020-03" <= m <= "2022-06"]           # covid_flag, 28 months
COVID_BASE = [m for m in DEV_MONTHS if "2021-03" <= m <= "2023-06"]      # covid_base_flag: the year-ago month is a COVID month
POLICY = [m for m in DEV_MONTHS if "2020-03" <= m <= "2021-11"]          # the sleeves' primary mask, 21 signal months


def month_flags(months=DEV_MONTHS) -> pd.DataFrame:
    return pd.DataFrame({"month": list(months), "covid_flag": [int(m in COVID) for m in months],
                         "covid_base_flag": [int(m in COVID_BASE) for m in months]})


# =================================================================================================
# 1. Step 1 event study: every sentence of the report must follow from the numbers of the same run
# =================================================================================================
RAW = ["strip_total_win_yoy", "bacc_handle_yoy", "hold_luck"]
WORLDS = {
    "chance": dict(seed=0),                    # prices ignore the numbers, yet one |t| of the gate is above 1.5
    "scope": dict(seed=4),                     # prices ignore the numbers; only the release-day window crosses, with p < 0.05
    "volatile": dict(seed=1, rel_vol=2.0),     # prices ignore the numbers; EVERY release window is twice as volatile
    "hidden": dict(seed=460, react=0.02, news=("2019-05", "2020-02", "2023-08")),   # three large unrelated moves hide a real reaction
    "one_day": dict(seed=402, react=0.02, back=1.0),    # prices follow the numbers on the release day and undo it on the next
    "one_day_passed": dict(seed=443, react=0.02, back=1.0),   # the same, but one |t| of the primary window is above 1.5 by chance
    "reaction": dict(seed=1, react=0.03),      # prices follow the released Strip win
}


def step1_world(seed, react=0.0, rel_vol=1.0, back=0.0, news=()):
    """Made-up monthly numbers and daily prices. `react`: move of the Strip-minus-locals spread on the release day per
    standard deviation of the released Strip win, `back`: share of it undone on the next day. `rel_vol`: noise of the two
    release sessions against other sessions. `news`: months whose release day also gets an unrelated move of 25%."""
    r = np.random.default_rng(seed)
    months = [m for m in DEV_MONTHS if m >= "2016-06"]
    days = pd.DatetimeIndex(cal.trading_days("2016-06-01", "2025-02-28"))
    bacc, hold = r.normal(0, 20, len(months)), r.normal(0, 0.02, len(months))
    win = 0.15 * bacc + 100 * hold + r.normal(0, 4, len(months))
    release = [cal.next_trading_day((pd.Period(m, "M") + 1).start_time + pd.Timedelta(days=int(r.integers(25, 30))),
                                    include_self=True) for m in months]
    noise, push = np.ones(len(days)), np.zeros(len(days))
    for w, k in zip((win - win.mean()) / win.std(), days.searchsorted(pd.DatetimeIndex(release))):
        noise[k:k + 2] = rel_vol
        push[k:k + 2] = react * w, -back * react * w
    for i, m in enumerate(news):
        push[days.searchsorted(release[months.index(m)])] += 0.25 * (-1) ** i
    market = 0.01 * r.normal(size=len(days))
    prices = {}
    for name, sd in (("MGM", 0.015), ("WYNN", 0.015), ("RRR", 0.012), ("BYD", 0.012), ("SPY", 0.0)):
        own = push if name in ("MGM", "WYNN") else 0
        prices[name] = 50 * np.cumprod(1 + market + noise * sd * r.standard_t(4, len(days)) + own)
    prices = pd.DataFrame(prices, index=days)
    prices.loc[:"2018-05-31", "RRR"] = np.nan                                    # listed later than the others
    data = month_flags(months).assign(bacc_handle_yoy=bacc, hold_luck=hold, strip_total_win_yoy=win,
                                      ngcb_public=[d.strftime("%Y-%m-%d") for d in release])
    return data, prices


def write_minute_bars(prices, folder):
    """A few 1-minute bars per session, all at the daily close, so the intraday chart can be built."""
    folder.mkdir(parents=True)
    for name in ("MGM", "WYNN", "RRR", "BYD"):
        close = prices[name].loc["2018-06-01":]
        bars = [pd.DataFrame({"ts": close.index + pd.Timedelta(minutes=m), "close": close.to_numpy(), "volume": 1000,
                              "rth": m < 960}) for m in (570, 720, 959, 960)]
        pd.concat(bars).to_parquet(folder / f"{name}.parquet", index=False)


@pytest.fixture(scope="module")
def step1_runs(tmp_path_factory):
    """src.step1_event_study.main() on each made-up world: its report, its console text and its tables."""
    from src import step1_event_study as s1
    out = {}
    with pytest.MonkeyPatch.context() as mp:
        for name in ("plot_coefficients", "plot_intraday", "plot_variance_ratio"):
            mp.setattr(s1, name, lambda *a: None)
        for name, world in WORLDS.items():
            data, prices = step1_world(**world)
            folder, logged, console = tmp_path_factory.mktemp(name), [], io.StringIO()
            write_minute_bars(prices, folder / "raw" / "databento" / "ohlcv-1m")
            for attr in ("DATA", "TABLES", "PLOTS", "RESULTS"):
                mp.setattr(s1, attr, folder)
            mp.setitem(s1._run_counter, "n", 0)
            mp.setattr(s1, "log_run", lambda *a, **k: logged.append(k))
            mp.setattr(s1, "load_model_data", lambda: data.copy())
            mp.setattr(s1, "load_price_pivot", lambda: prices.copy())
            mp.setattr(s1, "load_corporate_events", lambda: pd.DataFrame())
            mp.setattr(s1, "load_ngcb_release_notes", lambda: pd.DataFrame(
                {"release_time_note": ["date only"] * len(data), "flagged": 0, "confidence": "high"}))
            with contextlib.redirect_stdout(console):
                s1.main()
            table = lambda f: pd.read_csv(folder / f"event_study_{f}.csv")
            out[name] = SimpleNamespace(
                text=" ".join((folder / "checkpoint_step1.md").read_text(encoding="utf-8").split()),
                console=console.getvalue(), folder=folder, n_logged=len(logged), ev=table("events"), ols=table("ols"),
                sens=table("gate_sensitivity"), pool=table("other_windows"), vr=table("variance_ratio").set_index("group"))
    return out


def own_max_abs_t(ev, orders):
    """Largest |t| (HC1, textbook formula) over the 8 primary-window regressions (column 0) and over all 16 (column 1),
    with the release returns handed to the months in each of `orders`."""
    best = np.zeros((len(orders), 2))
    for col, cells in (("hedged_ret_2", [0, 1]), ("hedged_ret_1", [1])):
        returns = ev[col].to_numpy()
        for cols in (RAW, [c + "_surprise" for c in RAW]):
            for x_cols in [cols, *([c] for c in cols)]:
                x = ev[x_cols].to_numpy()
                ok = np.isfinite(x).all(axis=1)
                X = np.column_stack([np.ones(ok.sum()), x[ok]])
                inv = np.linalg.inv(X.T @ X)
                for i, order in enumerate(orders):
                    y = returns[order][ok]
                    b = inv @ (X.T @ y)
                    cov = inv @ (X.T * (y - X @ b) ** 2) @ X @ inv * len(X) / (len(X) - X.shape[1])
                    best[i, cells] = np.maximum(best[i, cells], np.abs(b / np.sqrt(np.diag(cov)))[1:].max())
    return best


def own_permutation(ev, n=400, seed=7):
    """(observed, shuffles) of own_max_abs_t."""
    rng = np.random.default_rng(seed)
    best = own_max_abs_t(ev, [np.arange(len(ev))] + [rng.permutation(len(ev)) for _ in range(n)])
    return best[0], best[1:]


def false_claims(run) -> list:
    """The conclusions this report prints although the tables of the same run say otherwise. Covers the sentences of
    the report before and after the repair; a sentence that is not printed is not judged."""
    slopes = run.ols[run.ols.term != "const"]
    real = slopes[slopes.run_family == "real_event"]
    full = real[real.window.str.contains("primary")].t_stat.abs().max()
    over = real[real.t_stat.abs() >= 1.5]
    cut = run.sens[run.sens.term != "const"].groupby("run_family").t_stat.apply(lambda t: t.abs().max())
    drop1, drop3 = cut["gate_sensitivity_drop_2020_02"], cut["gate_sensitivity_drop_3_largest_moves"]
    moves, others = run.ev.set_index("month").hedged_ret_2.abs(), run.pool.hedged_ret_2.abs()
    u, mw_p = stats.mannwhitneyu(moves, others, alternative="two-sided")
    # the other windows have no days of the March 2020 crash: an effect has to be there without the 2020-02 release too
    mw_p = max(mw_p, stats.mannwhitneyu(moves.drop("2020-02", errors="ignore"), others, alternative="two-sided").pvalue)
    larger = u > len(moves) * len(others) / 2
    cuts_by_chance = run.sens[run.sens.term != "const"].p_value.min() * run.n_logged >= 0.05               # Bonferroni
    observed, null = own_permutation(run.ev)
    p8, p16 = (1 + (null >= observed - 1e-9).sum(axis=0)) / (1 + len(null))
    related = p8 < 0.05                                     # chance alone does not explain the largest |t| of the gate
    text = run.text + " || " + run.console
    claims = {
        # the gate
        r"does appear related to the released numbers|passed \(reaction detected": related,
        r"no evidence that the hedged return is related": not related and p16 >= 0.05,
        r"the primary window gives no evidence of a relation": not related,
        r"does NOT detectably react": full < 1.5,
        r"\*\*Gate passed\*\*": full >= 1.5,
        r"and to its one-at-a-time specs": over.spec.str.startswith("uni_").all(),
        r"no crossing clears the conventional p < 0\.05": (over.p_value >= 0.05).all(),
        r"the gate is a CLOSE CALL": p16 >= 0.05,
        r"relation that is significant at the 5% level": p16 < 0.05,
        # the two cuts of the sample
        r"\*\*raises\*\* max\|t\|": drop1 > full,
        r"raises it further": drop3 > drop1 > full,
        r"holds on the full sample \(max\|t\|=[\d.]+ < 1\.5\)": full < 1.5,
        r"'no detectable reaction' gate conclusion is SENSITIVE": full < 1.5 <= max(drop1, drop3),
        r"passed gate is SENSITIVE": full >= 1.5 > min(drop1, drop3),
        r"kind of crossing that multiple testing predicts somewhere|not strong evidence of a reaction either": cuts_by_chance,
        r"chance does not explain this": not cuts_by_chance,
        r"does not depend on these outlier releases": (full < 1.5) == (drop1 < 1.5) == (drop3 < 1.5),
        r"single largest mover in the sample": moves.idxmax() == "2020-02",
        r"one of the 3 largest movers|the other 2 largest movers": "2020-02" in set(moves.nlargest(3).index),
        # the placebo: the windows lie before the publication, but inside or near the month itself
        r"can exist by construction": False,
        # the variance ratio: cutting the largest moves of one group cannot show what the extra variance comes from
        r"driven by a small number of outlier|driven almost entirely by a handful": False,
        r"should NOT be read as reliable evidence": mw_p >= 0.05,
        r"does NOT hold up as a reliable finding": mw_p >= 0.05,
        r"evidence that release windows move more than ordinary": mw_p < 0.05 and larger,
        r"moves LESS than an ordinary": mw_p < 0.05 and not larger,
        r"consistent with the gate's .{1,3}no detectable reaction": full < 1.5,
    }
    wrong = [c for c, true in claims.items() if re.search(c, text) and not true]
    # numbers with a verdict next to them
    for t, side in re.findall(r"to (\d+\.\d\d), which is \*\*(ABOVE|below) the 1\.5 gate threshold\*\*", text):
        wrong += [f"{t} {side}"] * ((float(t) >= 1.5) != (side == "ABOVE"))
    for t, side in re.findall(r"robustness check has \w+ t=(-?[\d.]+) \(p=[\d.]+\) -- (at or above|above|below)", text):
        wrong += [f"{t} {side}"] * ((abs(float(t)) >= 1.5) != (side != "below"))
    legs = slopes[((slopes.run_family == "robust_mgm_only_leg") & (slopes.term == "hold_luck"))
                  | ((slopes.run_family == "robust_spy_beta_hedge") & (slopes.term == "strip_total_win_yoy"))]
    beyond_chance = ((legs.p_value * run.n_logged < 0.05) & (legs.t_stat.abs() >= 1.5)).sum()
    if "robustness variant" in text and text.count("its p-value stays below 0.05 after a Bonferroni") != beyond_chance:
        wrong.append("Bonferroni")
    wrong += [f"N is {n}" for n in re.findall(r"why N is (\d+)", text) if int(n) != len(run.ev)]
    return wrong


@pytest.mark.parametrize("world", WORLDS)
def test_step1_report_prints_no_conclusion_that_its_own_tables_contradict(step1_runs, world):
    assert false_claims(step1_runs[world]) == []


def test_step1_report_says_what_the_numbers_show(step1_runs):
    chance, scope, volatile, reaction = (step1_runs[w].text for w in ("chance", "scope", "volatile", "reaction"))
    # a |t| above 1.5 that chance alone often gives is reported as such, not as a reaction
    assert "**Gate passed**" in chance and "this is no evidence that the hedged return is related" in chance
    assert "**The passed gate is SENSITIVE to a few outlier releases" in chance
    # a real reaction is still reported
    assert "**Gate passed**" in reaction and "does appear related to the released numbers" in reaction
    # what speaks against 'no reaction' stands next to the reasons for it
    assert "GATE TRIGGERED on the primary window" in scope and "**NOT met**" in scope and "Against that: 2 of the crossings clear" in scope
    assert "'no detectable reaction' gate conclusion is SENSITIVE" in scope
    # nothing crosses 1.5 anywhere, and every release window is more volatile
    assert "every one of the 16 pre-registered regressions" in volatile and "does not depend on these outlier releases" in volatile
    assert "clear evidence that release windows move more than ordinary 2-day windows in general" in volatile
    assert "should NOT be read as reliable evidence" in scope                    # no wider release windows in this world


def test_step1_report_does_not_explain_away_what_chance_cannot_explain(step1_runs):
    hidden, one_day = step1_runs["hidden"].text, step1_runs["one_day"].text
    # |t| is 1.4 with three large unrelated moves and 6.5 without them
    assert "gate conclusion is SENSITIVE to a few outlier releases" in hidden and "but not without the 3 largest moves (max|t|=6.54)" in hidden
    assert "chance does not explain this" in hidden and "do NOT quote 'no detectable reaction' without these cuts" in hidden
    assert "GATE TRIGGERED on the primary window" in one_day and "**NOT met**" in one_day
    assert "honest summary is that the release-day window shows a relation that is significant at the 5% level" in one_day
    passed = step1_runs["one_day_passed"].text                                   # |t| is 1.84 in the primary window, 9.5 on release day
    assert "**Gate passed**" in passed and "the primary window gives no evidence of a relation" in passed
    assert "the release-day window shows a relation that is significant at the 5% level" in passed


def test_step1_wider_release_windows_need_a_like_for_like_comparison(step1_runs):
    """The 2020-02 release was priced in the March 2020 crash and the other windows have no such days. A Mann-Whitney
    p-value that is below 0.05 only with that release is no evidence for the release windows in general."""
    run = step1_runs["hidden"]
    moves, others = run.ev.set_index("month").hedged_ret_2.abs(), run.pool.hedged_ret_2.abs()
    with_it = stats.mannwhitneyu(moves, others, alternative="two-sided").pvalue
    without = stats.mannwhitneyu(moves.drop("2020-02"), others, alternative="two-sided").pvalue
    assert with_it < 0.05 < without
    assert run.vr.loc["excl_2020_02_release", "mean_abs_hedged_ret"].endswith(f", p={without:.4f}")
    assert f"p={with_it:.4f} with and p={without:.4f} without the 2020-02 release" in run.text
    assert "should NOT be read as reliable evidence" in run.text and "evidence that release windows move more" not in run.text


def test_step1_permutation_table_is_right_and_logs_no_new_regression(step1_runs):
    """max |t| of the shuffled release returns against an own calculation; the yardstick is printed next to the real t."""
    for name, run in step1_runs.items():
        table = pd.read_csv(run.folder / "event_study_gate_permutation.csv")
        assert list(table.regressions) == ["primary_window_8", "both_windows_16"] and (table.n_perm == 10_000).all()
        slopes = run.ols[(run.ols.run_family == "real_event") & (run.ols.term != "const")]
        assert table.max_abs_t[0] == pytest.approx(slopes[slopes.window.str.contains("primary")].t_stat.abs().max(), abs=1e-9)
        assert table.max_abs_t[1] == pytest.approx(slopes.t_stat.abs().max(), abs=1e-9)
        observed, null = own_permutation(run.ev, n=600, seed=1)
        for k in (0, 1):
            assert table.p_perm[k] == pytest.approx((null[:, k] >= observed[k]).mean(), abs=0.08)       # 4 standard errors
            assert table.share_reaching_1_5[k] == pytest.approx((null[:, k] >= 1.5).mean(), abs=0.08)
            assert table.null_median[k] == pytest.approx(np.median(null[:, k]), abs=0.15)
            assert f"{table.null_median[k]:.2f}" in run.text or (k == 0 and table.max_abs_t[0] < 1.5)
        assert f"has a permutation p-value of {table.p_perm[1]:.4f}" in run.text
        assert run.n_logged == 53, name                                          # as before: no extra trial in the run log
    assert 0.4 < table.share_reaching_1_5[0] < 0.7                               # the gate alone is no evidence


def test_step1_permutation_of_small_or_incomplete_samples(step1_runs):
    from src import step1_event_study as s1
    ev = step1_runs["reaction"].ev
    for n in (0, 1, 5):                                                          # too few releases for any regression
        out = s1.permutation_max_t(ev.head(n), n_perm=50)
        assert (out.p_perm == 1.0).all() and (out.n_releases == n).all()
    holes = ev.copy()
    holes.loc[[3, 7], "hedged_ret_2"] = np.nan
    out = s1.permutation_max_t(holes, n_perm=200)
    assert (out.n_releases == len(ev) - 2).all() and np.isfinite(out.max_abs_t).all()
    rest = holes.dropna(subset=["hedged_ret_2"])
    assert out.max_abs_t[0] == pytest.approx(own_max_abs_t(rest, [np.arange(len(rest))])[0, 0])
    pd.testing.assert_frame_equal(out, s1.permutation_max_t(holes, n_perm=200))   # same seed, same answer


def test_step1_variance_table_has_the_numbers_behind_the_conclusion(step1_runs):
    run = step1_runs["volatile"]
    rel, oth = run.ev.hedged_ret_2, run.pool.hedged_ret_2
    without = rel[run.ev.month != "2020-02"].var() / oth.var()
    assert float(run.vr.loc["excl_2020_02_release", "var_hedged_ret"]) == pytest.approx(without)
    assert int(run.vr.loc["excl_2020_02_release", "n"]) == len(rel) - 1
    pairs = np.mean([(abs(a) > oth.abs()).mean() for a in rel])                   # share of pairs with the larger release move
    assert float(run.vr.loc["share_release_move_larger", "mean_abs_hedged_ret"]) == pytest.approx(pairs, abs=1e-3)
    assert pairs > 0.55 and f"larger move in {pairs:.1%} of all release/other pairs" in run.text


def note_build(folder):
    """A quant note without text: only the three small files its number lookup needs."""
    from src import build_note as bn
    note = folder / "docs" / "quant_note"
    for d in (note, folder / "results" / "tables", folder / "results" / "headline"):
        d.mkdir(parents=True, exist_ok=True)
    for name, content in (("numbers_map.json", {}), ("references.json", {}), ("spec.json", {"event_gate": 1.5})):
        (note / name).write_text(json.dumps(content), encoding="utf-8")
    return bn.Build(folder, today="2026-01-01")


def event_sentence(folder, t_primary, t_release_day, p_perm=None, p_both=0.9):
    """The event-study sentence of the quant note for given results."""
    from src import build_note as bn
    build, tables = note_build(folder), folder / "results" / "tables"
    pd.DataFrame([{"run_family": "real_event", "window": w, "term": "x", "t_stat": t, "n_obs": 76}
                  for w, t in (("close(R-1)->close(R+1)_primary", t_primary), ("close(R-1)->close(R)", t_release_day))]
                 ).to_csv(tables / "event_study_ols.csv", index=False)
    if p_perm is not None:
        pd.DataFrame({"regressions": ["primary_window_8", "both_windows_16"], "p_perm": [p_perm, p_both]}
                     ).to_csv(tables / "event_study_gate_permutation.csv", index=False)
    return bn.comp_verdict(build)["event_sentence"]


def test_note_claims_a_reaction_only_with_a_small_permutation_p_value(tmp_path):
    chance = event_sentence(tmp_path / "a", 1.9, 1.2, p_perm=0.31)
    assert "responds" not in chance and "chance alone gives one as large in 31% of random shuffles" in chance
    unknown = event_sentence(tmp_path / "b", 1.9, 1.2)                             # table of an older run: no permutation yet
    assert "responds" not in unknown and "shows no reliable reaction" in unknown
    assert "responds to the published NGCB numbers" in event_sentence(tmp_path / "c", 4.1, 1.2, p_perm=0.0004)
    close = event_sentence(tmp_path / "d", 1.3, 1.9, p_perm=0.6)
    assert "close call" in close and "but one on release day" not in close and "1.90" in close
    one_day = event_sentence(tmp_path / "e", 1.3, 6.0, p_perm=0.6, p_both=0.0002)
    assert "close call" not in one_day and "release day itself responds" in one_day and "permutation p = 0.0002" in one_day
    passed = event_sentence(tmp_path / "f", 1.9, 6.0, p_perm=0.31, p_both=0.0002)
    assert "chance alone" not in passed and "release day itself responds" in passed


def daily_returns(folder, sharpe, n=2150):
    """results/headline/daily_A.csv with exactly this annual Sharpe ratio."""
    z = np.random.default_rng(2).normal(size=n)
    r = 0.01 * ((z - z.mean()) / z.std(ddof=1) + sharpe / np.sqrt(252))
    pd.DataFrame({"net_ret": r}, index=pd.bdate_range("2016-05-02", periods=n)).to_csv(
        folder / "results" / "headline" / "daily_A.csv", index_label="date")


def test_note_counts_the_variants_that_its_deflated_sharpe_ratio_is_charged_for(tmp_path, monkeypatch):
    """The trials are the daily development runs. Holdout runs choose nothing, the monthly model trials of Step 7 are
    deflated there, and a variant with one trade has no Sharpe ratio worth the name."""
    from src import build_note as bn
    from src.lib import overfit
    build = note_build(tmp_path)
    log = [("step2_4", "A", "A|free", "dev", {}, 72, True, 0.30), ("step2_4", "A", "A|free", "dev", {}, 72, True, 0.31),
           ("step2_4", "B", "B|free", "dev", {}, 72, False, -0.36), ("step2_4", "B", "B_cons|free", "dev", {}, 1, False, 8.4),
           ("step7_train", "model", "ridge", "dev_primary", {"freq": "monthly"}, 24, False, 0.9),
           ("step8_holdout", "A", "A|open", "holdout", {}, 14, True, -0.59)]
    pd.DataFrame([dict(zip(("step", "sleeve", "variant", "sample", "params_json", "n_trades", "primary", "sharpe"), row),
                       params_json=json.dumps(row[4])) for row in log]).to_csv(tmp_path / "results" / "runs.csv", index=False)
    used, real = [], overfit.deflated_sharpe_ratio
    monkeypatch.setattr(overfit, "deflated_sharpe_ratio", lambda *a, **k: used.append(real(*a, **k)) or used[-1])
    daily_returns(tmp_path, 0.3)
    build.numbers.dsr("A", "is")
    runs = bn.comp_runs(build)
    assert runs["n_variants"] == used[0].n_trials == 2
    assert {r["step"]: r["variants"] for r in runs["by_step"]} == {"step2_4": 2, "step7_train": 0, "step8_holdout": 0}
    assert (runs["n_rows"], runs["n_rows_with_sharpe"], runs["n_primary_variants"]) == (6, 6, 1)
    assert set(bn.variant_table_rows(build)["step"]) == {"step2_4", "step7_train"}  # 'development sample', as its caption says


def test_note_deflated_sharpe_ratio_can_be_passed_by_a_real_edge(tmp_path):
    """41 trials: 15 near-copies of a sleeve with a Sharpe ratio of 2, and 26 variants of two sleeves without an edge."""
    from src.lib import overfit
    rng, scores = np.random.default_rng(3), {}
    for name, edge, sharpe in (("good", 2.0, 2.2), ("none", 0.0, 0.5)):
        build = note_build(tmp_path / name)
        trials = np.r_[edge + rng.normal(0, 0.1, 15), rng.normal(0, 0.1, 26)]
        pd.DataFrame({"step": "step2_4", "sleeve": "A", "variant": [f"v{i}" for i in range(41)], "sample": "dev",
                      "n_trades": 60, "sharpe": trials}).to_csv(tmp_path / name / "results" / "runs.csv", index=False)
        daily_returns(tmp_path / name, sharpe)
        r = pd.read_csv(tmp_path / name / "results" / "headline" / "daily_A.csv")["net_ret"]
        paper = overfit.deflated_sharpe_ratio(r.mean() / r.std(), len(r), r.skew(), r.kurt() + 3, trials / np.sqrt(252)).dsr
        scores[name] = (build.numbers.dsr("A", "is"), paper)
    assert scores["good"][0] > 0.95 and scores["good"][1] < 0.6                    # the published formula fails every edge here
    assert scores["none"][0] == pytest.approx(scores["none"][1], abs=1e-9) and scores["none"][0] < 0.9    # trials that differ by luck


# =================================================================================================
# 2. C1: a summary bullet quotes the numbers of the specifications it speaks about
# =================================================================================================
def nowcast_table(failing=(), cons_gain=-0.05):
    """A made-up C1 summary table: both whale targets pass with the live-ADS-B timing, except the specs in `failing`."""
    from src import conf_c1_nowcast as c1
    rows = []
    for variant in ("primary", "skip_covid_base"):
        for target, spec, signals in c1.SPEC_DEFS:
            for timing in (("live", "cons") if {"longrange_excess_natl", "lr_share_chg"} & set(signals) else ("live",)):
                ok = target in c1.WHALE_TARGETS and timing == "live" and (target, spec) not in failing
                gain = (0.14 if ok else cons_gain if timing == "cons" else -0.05) + 0.001 * len(rows)
                p_shuffle, p_shift = (0.0005, 0.021) if ok else (0.62, 0.55)
                rows.append(dict(target=target, spec=spec, tfmsc_variant=timing, covid_variant=variant, n=54, n_pre=26, n_base=12,
                                 n_later=16, r2_gain=gain, r2_gain_pre=0.05, r2_gain_base=0.05, r2_gain_later=0.05,
                                 placebo_p_shuffle=p_shuffle, placebo_p_shift=p_shift, placebo_p=max(p_shuffle, p_shift),
                                 verdict=c1.verdict_label(gain, p_shuffle, p_shift), surprise_r2=0.2, surprise_r2_nosignal=0.1,
                                 surprise_verdict="yes" if ok else "no"))
    return pd.DataFrame(rows)


def test_c1_summary_quotes_the_passing_and_the_failing_specifications_apart():
    from src import conf_c1_nowcast as c1
    whale = [(t, s) for t, s, _ in c1.SPEC_DEFS if t in c1.WHALE_TARGETS]
    table = nowcast_table(failing=whale[-1:])
    live = table[(table.covid_variant == "primary") & table.target.isin(c1.WHALE_TARGETS) & (table.tfmsc_variant == "live")]
    good, bad = live[live.verdict == "yes"], live[live.verdict != "yes"]
    first = c1._short_answer(table)[0]
    low, high, p_shuffle, p_shift = map(float, re.search(
        r"3 of 4 specifications have an out-of-sample R\^2 gain of ([+-][\d.]+) to ([+-][\d.]+) .*? placebo "
        r"\(placebo p at most ([\d.]+) for shuffled signals, ([\d.]+) for circular shifts\)", first).groups())
    assert (low, high) == pytest.approx((good.r2_gain.min(), good.r2_gain.max()), abs=6e-4)
    assert (p_shuffle, p_shift) == pytest.approx((good.placebo_p_shuffle.max(), good.placebo_p_shift.max()))
    assert f"Failing: 1 of 4 (gain {bad.r2_gain.iloc[0]:+.3f}" in first
    d21 = table[(table.covid_variant == "skip_covid_base") & table.target.isin(c1.WHALE_TARGETS) & (table.tfmsc_variant == "live")]
    good, bad = d21[d21.verdict == "yes"].r2_gain, d21[d21.verdict != "yes"].r2_gain
    assert f"3 of 4 beat both (gain {good.min():+.3f} to {good.max():+.3f}; failing: {bad.iloc[0]:+.3f})" in first

    none = c1._short_answer(nowcast_table(failing=whale))                         # no specification passes
    assert "beat both kinds of fake-signal placebo" not in none[0] and "Failing: 4 of 4" in none[0]
    assert "rests on the live-ADS-B assumption" not in none[1] and "The same pattern" not in none[-2]
    full = c1._short_answer(nowcast_table())                                      # all pass, as in the recorded run
    assert "4 of 4 specifications" in full[0] and "Failing" not in full[0] and "4 of 4 still do" in full[0]
    assert "do WORSE than a plain average" in full[1] and "rests on the live-ADS-B assumption" in full[1]
    assert "The same pattern." in full[-2]
    assert "do WORSE than a plain average" not in c1._short_answer(nowcast_table(cons_gain=0.03))[1]


# =================================================================================================
# 3. C2, C3, C4: what the reports say about the shuffles, the trade counts and the price source
# =================================================================================================
@pytest.fixture(scope="module")
def leaning_sleeves():
    """The C3 table of sleeves that are nearly always long a pair that drifts up (real engine, made-up prices)."""
    from src import conf_c3_permutation as c3
    from src.lib.prices import PriceStore
    from tests.test_conf_c3_permutation import make_backend, make_daily
    daily = make_daily(start="2021-12-01", end="2023-06-30")
    prices = ["open", "high", "low", "close", "adj_close"]
    drift = 1.012 ** daily.groupby("ticker").cumcount().where(daily["ticker"].isin(["AAA", "BBB"]), 0)
    daily[prices] = daily[prices].mul(drift, axis=0)
    rng = np.random.default_rng(3)
    base = make_backend(weights=rng.uniform(1.0, 2.0, 14), z=rng.uniform(-2.4, 0.4, 14), n_months=14,
                        prices=PriceStore(daily=daily, minute={}))
    sleeves = {"A": "A", "B_live": "B", "C20": "C"}
    backend = dataclasses.replace(base, configs={n: {**base.configs["S"], "name": n, "sleeve": s} for n, s in sleeves.items()})
    with pytest.MonkeyPatch.context() as mp, c3.limit_threads():
        python_only = c3.ic_permtest                                              # keep the test off the C++ program
        mp.setattr(c3, "ic_permtest", lambda x, y, reps, seed: python_only(x, y, reps=reps, seed=seed, backend="python"))
        table = c3.run_c3(backend, n_perm=300, seed=1, sleeves_net_path="no such file")
    return table, base.md


def test_c3_report_explains_the_shuffles_of_a_sleeve_with_a_steady_lean(leaning_sleeves, tmp_path):
    """Every shuffle keeps the lean and earns the drift too, so the test says nothing about money made that way."""
    from src import conf_c3_permutation as c3
    table, md = leaning_sleeves
    prim = table[table.primary_test]
    assert (prim.null_mean > 1).all() and (prim.p_net > 0.05).all()                # the case: the shuffles earn a lot
    text = " ".join(c3.write_markdown(table, tmp_path / "c3.md").read_text(encoding="utf-8").split())
    assert "below zero on average" not in text and "earns no gross edge" not in text and "luck alone produces" not in text
    assert "The test measures timing only" in text and "a steady lean earns from the pair's average return is in every shuffle" in text
    counts = f"{prim.n_executed.min()}-{prim.n_executed.max()}"                    # e.g. 12-14, not the counts of an older run
    assert set(re.findall(r"[Ww]ith (\d+(?:-\d+)?) trades", text)) == {counts}
    assert table.mean_weight.iloc[0] == pytest.approx(md.w.mean()) and f"average weight {md.w.mean():+.2f}" in text


def test_c2_and_c4_reports_take_the_trade_counts_from_their_table(tmp_path):
    from src import conf_c2_placebo as c2, conf_c4_consistency as c4
    from tests.test_conf_c2_placebo import _ok_row, _table
    from tests.test_conf_c4_consistency import cell, grid
    rows = [_ok_row("timing_shuffle", "A", 0.7, 0.02, c2.real_verdict(0.02)),
            {**_ok_row("placebo_airport", "TEB_PBI", -0.1, 0.9, c2.placebo_verdict(-0.1, 0.9)), "n_trades": 41},
            {**_ok_row("placebo_asset", "XLY_vs_SPY", 0.1, 0.4, c2.placebo_verdict(0.1, 0.4)), "n_trades": 72}]
    text = c2.write_markdown(_table(rows), [], tmp_path / "c2.md").read_text(encoding="utf-8")
    assert "With 41-72 trades" in text and "31-66" not in text
    cells = pd.concat([grid([cell(s, "full", "reference", 12.0, 1.4, n=n), cell(s, "p2016_19", "period", 6.0, 0.7)])
                       for s, n in (("A", 58), ("C20", 21))], ignore_index=True)
    text = c4.write_markdown(cells, c4.summarize_grid(cells), tmp_path / "c4.md").read_text(encoding="utf-8")
    assert "a fraction of the 21-58 trades" in text and "33-72" not in text


def test_databento_runs_keep_the_headline_files_and_name_their_prices(leaning_sleeves, tmp_path, monkeypatch):
    """C2, C3 and C4 run on the free prices and then on the Databento prices, with their default output folders."""
    from src import conf_c2_placebo as c2, conf_c3_permutation as c3, conf_c4_consistency as c4
    from tests.test_conf_c2_placebo import _ok_row, _table
    from tests.test_conf_c4_consistency import cell, grid
    results, tables = tmp_path / "results", tmp_path / "results" / "tables"
    for module in (c2, c3, c4):
        monkeypatch.setattr(module, "TABLES", tables, raising=False)
        monkeypatch.setattr(module, "RESULTS", results)
    monkeypatch.setattr(c3, "SLEEVES_NET_CSV", tables / "sleeves_net.csv")
    logged, compared_with = [], []

    # the result tables of the two price sources differ in one number; the engine runs are left out
    def c2_tables(source, **k):
        sharpe = {"free": 0.7, "databento": 0.4}[source]
        rows = [_ok_row("timing_shuffle", "A", sharpe, 0.02, "v"), _ok_row("placebo_airport", "TEB_PBI", -sharpe, 0.9, "v"),
                _ok_row("placebo_asset", "XLY_vs_SPY", 0.1, 0.4, "v")]
        return _table(rows), pd.DataFrame({"case": ["A"], "sharpe": [sharpe]}), []

    def c3_table(source, sleeves_net_path=None, **k):
        compared_with.append(sleeves_net_path)
        return leaning_sleeves[0].assign(sharpe_engine={"free": 0.7, "databento": 0.4}[source])

    def c4_tables(source, sleeves_net_path=None, **k):
        compared_with.append(sleeves_net_path)
        cells = grid([cell("A", "full", "reference", {"free": 12.0, "databento": 9.0}[source], 1.4), cell("A", "p2016_19", "period", 6.0, 0.7)])
        return cells, c4.summarize_grid(cells)

    monkeypatch.setattr(c2, "run_c2", c2_tables)
    monkeypatch.setattr(c3, "run_c3", c3_table)
    monkeypatch.setattr(c4, "run_c4", c4_tables)
    files = lambda: {p.relative_to(results).as_posix(): p.read_bytes() for p in results.rglob("*") if p.is_file()}
    for source in ("free", "databento"):
        for module in (c2, c3, c4):
            module.main(["--source", source], backend=source, log_run_fn=lambda **k: logged.append((source, k)) or "id")
        if source == "free":
            headline = files()
    after = files()
    assert {name: after[name] for name in headline} == headline                    # the headline files are untouched
    extra = {name: after[name].decode("utf-8") for name in set(after) - set(headline)}
    reports = {name: text for name, text in extra.items() if name.endswith(".md")}
    assert sorted(reports) == ["conf_c2_placebo_databento.md", "conf_c3_permutation_databento.md", "conf_c4_consistency_databento.md"]
    assert all(name.startswith("tables/execution_databento/") for name in extra if name not in reports)
    assert all("Databento minute fills" in text for text in reports.values())
    assert all("free daily opens" in headline[name.replace("_databento", "")].decode("utf-8") for name in reports)
    assert compared_with == [tables / "sleeves_net.csv"] * 2 + [tables / "execution_databento" / "sleeves_net.csv"] * 2
    # the run log names the prices of every row; the placebo assets always fill at the free daily open
    assert len(logged) == 2 * (3 + 3 + 1)
    for source, row in logged:
        assert row["params"]["exec_source"] == ("free" if "asset" in row["variant"] else source)


# =================================================================================================
# 4. C5: the clock without skipped months uses the months the sleeves really skip; the exact t-test
# =================================================================================================
@pytest.fixture
def power_files(tmp_path, monkeypatch):
    """Made-up month flags and planned trades for src.conf_c5_power: one trade in every month outside the policy mask."""
    from src import conf_c5_power as c5
    (tmp_path / "ml").mkdir(), (tmp_path / "tables").mkdir()
    flags = month_flags()
    flags.to_csv(tmp_path / "model_data.csv", index=False)
    flags.rename(columns={"month": "data_month"}).assign(dev_sample=True, straddles_holdout=False).to_csv(
        tmp_path / "ml" / "features_monthly.csv", index=False)
    entry = lambda m: (pd.Period(m, "M") + 1).start_time + pd.Timedelta(days=19)
    paths = {}
    for sleeve, step in (("A", 1), ("B_live", 1), ("C20", 2)):
        months = [m for m in DEV_MONTHS[12:-2] if m not in POLICY][::step]
        paths[sleeve] = tmp_path / "tables" / f"trades_planned_{sleeve}.csv"
        pd.DataFrame({"signal_month": months, "entry_session": [entry(m) for m in months], "covid_flag": 0,
                      "exit_session": [entry(m) + pd.Timedelta(days=9) for m in months]}).to_csv(paths[sleeve], index=False)
    for name, value in (("DATA", tmp_path), ("TABLES", tmp_path / "tables"), ("SLEEVE_TRADE_FILES", paths),
                        ("OUT_CSV", tmp_path / "tables" / "conf_c5_power.csv"), ("OUT_MD", tmp_path / "conf_c5_power.md")):
        monkeypatch.setattr(c5, name, value)
    return tmp_path


def test_c5_clock_leaves_out_exactly_the_months_the_sleeves_skip(power_files):
    from src import conf_c5_power as c5
    flags = month_flags()
    assert c5.skipped_month_set(flags, c5.PRIMARY) == set(POLICY)
    assert c5.skipped_month_set(flags, c5.D21) == set(COVID) | set(COVID_BASE)
    assert c5.skipped_month_set(flags.head(0), c5.PRIMARY) == set()
    traded = set(pd.read_csv(c5.SLEEVE_TRADE_FILES["A"]).signal_month)
    assert traded & set(COVID) and not traded & c5.skipped_month_set(flags, c5.PRIMARY)      # no traded month counts as skipped
    t = c5.collect_timing()[("A", c5.PRIMARY)]
    years = (pd.Timestamp(t["entry_max"]) - pd.Timestamp(t["entry_min"])).days / 365.25
    assert t["skipped_months_in_span"] == 21
    assert t["trades_per_year_ex_skipped"] == pytest.approx(t["n_trades"] / (years - 21 / 12), rel=0.03)
    assert t["trades_per_year_ex_skipped"] == pytest.approx(12, abs=0.4)                     # one trade a month
    c5.main(log=False)
    text = " ".join((power_files / "conf_c5_power.md").read_text(encoding="utf-8").split())
    assert "(21 COVID months, 2020-03..2021-11, plus 19 more, 2021-12..2023-06, in the D21 variant)" in text


@pytest.mark.parametrize("power", [0.8, 0.5])
def test_c5_exact_t_boundary_has_the_wanted_power_at_every_sample_size(power):
    """Power of the two-sided 5% t-test from scipy's noncentral t. statsmodels' own solver finds no answer at 73, 87, ..."""
    from src import conf_c5_power as c5
    for n in (5, 33, 60, 72, 73, 87, 92, 109, 117, 120):
        d = c5.min_detectable_d_exact_t(n, 0.05, power)
        crit, shift = stats.t.ppf(0.975, n - 1), d * np.sqrt(n)
        assert d > 0 and stats.nct.sf(crit, n - 1, shift) + stats.nct.cdf(-crit, n - 1, shift) == pytest.approx(power, abs=1e-4), n


# =================================================================================================
# 5. The correlation sweep
# =================================================================================================
@pytest.fixture(scope="module")
def sweep_run(tmp_path_factory):
    """src.step5_correlation_sweep.main() on two unrelated year-over-year series. Both jump in the twelve months whose
    year-ago month is a COVID month, as every series that fell in COVID does. Returns (sweep table, report, log rows)."""
    from src import step5_correlation_sweep as s5
    folder = tmp_path_factory.mktemp("sweep")
    months = pd.period_range("2016-01", "2025-06", freq="M")
    flags = month_flags(months.astype(str)).set_index(months)
    flags["opsnet_public"] = [(m + 1).start_time + pd.Timedelta(days=19) for m in months]
    rng = np.random.default_rng(12)
    rebound = 6.0 * np.array([("2022-07" <= str(m) <= "2023-06") for m in months])
    signal = pd.DataFrame({"made_up_yoy": rng.normal(size=len(months)) + rebound}, index=months)
    target = pd.Series(rng.normal(size=len(months)) + rebound, index=months, name="gaming_yoy")
    public = pd.DataFrame({"made_up_yoy": [(m + 1).start_time for m in months]}, index=months)
    nothing, logged = (None, None, {}, {}), []
    empty = pd.DataFrame(index=months[months <= s5.DEV_END_MONTH])
    with pytest.MonkeyPatch.context() as mp:
        for name, value in (("TABLES", folder), ("PLOTS", folder), ("RESULTS", folder), ("LAGS", range(0, 1)), ("N_JOBS", 1),
                            ("N_PERM", 300), ("USE_GPU", False), ("CASINO_JET_INDEX_PATH", folder / "none.csv"),
                            ("load_model_data", lambda: flags), ("load_prices", lambda: None), ("make_heatmaps", lambda df: None),
                            ("build_vegas_jets", lambda md: (signal, public, {"made_up_yoy": "vegas_jets"}, {"made_up_yoy": "made up"})),
                            ("build_factor_library", lambda: nothing), ("build_online_gambling", lambda: nothing),
                            ("build_casino_jet_index", lambda md: nothing),
                            ("build_descriptive_targets", lambda md: (target.reindex(md.index).to_frame(), {"gaming_yoy": "descriptive"})),
                            ("build_tradeable_targets", lambda md, px: (empty.copy(), empty.copy(), {})),
                            ("log_run", lambda *a, **k: logged.append(k))):
            mp.setattr(s5, name, value)
        s5.main()
    report = next(folder.glob("*.md")).read_text(encoding="utf-8")
    return pd.read_csv(folder / "corr_sweep.csv"), " ".join(report.split()), logged


def test_sweep_leaves_out_the_months_with_a_covid_base(sweep_run):
    table, report, logged = sweep_run
    row = table.iloc[0]
    clean = [m for m in DEV_MONTHS[:-1] if not "2020-03" <= m <= "2023-06"]        # 2024-12 is public only in 2025
    assert len(table) == 1 and row.n == len(clean) == 67                           # it was 79 with the 12 base months
    assert abs(row.pearson_r) < 0.3                                                # unrelated; the shared rebound alone gave 0.8
    assert "0 of 1** eligible cells survive" in report and "2020-03..2023-06" in report
    assert "2020-03..2023-06" in logged[0]["sample"]


def test_sweep_report_does_not_sell_the_block_interval_as_a_confirmation(sweep_run):
    """The 90% block interval misses zero in 20% to 30% of unrelated year-over-year pairs, so passing it is no proof."""
    report = sweep_run[1]
    assert "less optimistic, autocorrelation-aware check" not in report
    assert "UNRELATED year-over-year pairs that interval still excluded zero in roughly 20% to 30%" in report
    assert "Passing this check does not confirm" in report


def test_sweep_report_says_that_a_release_on_the_entry_day_is_not_used(sweep_run):
    """The gate compares whole days, and a release without a time of day comes after the close of the entry day."""
    report = sweep_run[1]
    assert "requires `public_date < decision_time`" in report and "`public_date <= decision_time`" not in report
    assert "a number released on the entry day itself is not used" in report


@pytest.mark.parametrize("dtype", [np.float64, np.float32])                        # the CPU path and the GPU path
def test_sweep_permutation_count_includes_exact_ties(dtype):
    """0/1 series: the correlation depends only on how many ones meet, so ties can be counted with whole numbers."""
    from src.lib.sweep import _permutation_count_batch
    rng = np.random.default_rng(5)
    n, cells, reps = 24, 40, 400
    x, y = rng.integers(0, 2, (cells, n)), rng.integers(0, 2, (cells, n))
    x[:, 0], x[:, 1], y[:, 0], y[:, 1] = 0, 1, 0, 1                                # never constant
    order = np.array([rng.permutation(n) for _ in range(reps)])
    observed = np.array([np.corrcoef(a, b)[0, 1] for a, b in zip(x, y)])
    counts = _permutation_count_batch(np, x.astype(dtype), y.astype(dtype), order, observed.astype(dtype))
    cov = lambda a, b: np.abs(n * (a * b).sum(axis=-1) - a.sum(axis=-1) * b.sum(axis=-1))        # n^2 x covariance, exact
    exact = [int((cov(a, b[order]) >= cov(a, b)).sum()) for a, b in zip(x, y)]
    assert list(counts) == exact


def casino_index(first_clean="2024-12", flag=True) -> pd.DataFrame:
    """The layout of data/casino_plane/casino_jet_index_monthly.csv, made-up values."""
    months = pd.period_range("2018-01", "2025-06", freq="M")
    out = pd.DataFrame({"month": months.astype(str)})
    for k, c in enumerate(("casino_jet_index_yoy", "casino_jet_index_apriori_yoy")):
        out[c] = np.arange(len(months)) * 0.1 + k
        out[c + "__public"] = [(m + 1).start_time.strftime("%Y-%m-%d") for m in months]
    if flag:
        out["lookahead_flag"] = ["after_training_clean" if first_clean and str(m) >= first_clean else "lookahead_partial" for m in months]
    return out


def test_sweep_marks_learned_casino_columns_and_dates_them_after_their_training(tmp_path, monkeypatch):
    from src import step5_correlation_sweep as s5
    monkeypatch.setattr(s5, "CASINO_JET_INDEX_PATH", tmp_path / "casino.csv")
    learned, fixed = "casino_jet_index_yoy", "casino_jet_index_apriori_yoy"

    def build(frame):
        frame.to_csv(tmp_path / "casino.csv", index=False)
        return s5.build_casino_jet_index(None)                                     # model_data is needed only without __public columns

    x, public, category, basis = build(casino_index())
    assert set(x.columns) == {learned, fixed} and set(category.values()) == {"vegas_jets"}
    assert "LOOK-AHEAD" in basis[learned] and "LOOK-AHEAD" not in basis[fixed]
    own = pd.Series([(m + 1).start_time for m in x.index], index=x.index)
    assert (public[fixed] == own).all()                                            # fixed weights: public when the month is over
    assert (public[learned] == own.clip(lower=pd.Timestamp("2024-12-01"))).all()   # learned weights: not before the first clean month
    x, public, _, basis = build(casino_index(first_clean=None))                    # weights newer than the whole file
    assert public[learned].isna().all() and (public[fixed] == own).all()
    x, public, _, basis = build(casino_index(flag=False))                          # an older file without the flag column
    assert "LOOK-AHEAD" in basis[learned] and (public[learned] == own).all()


# =================================================================================================
# 6. Risk diagnostics
# =================================================================================================
def test_spy_hedge_volatility_is_compared_over_the_same_sessions():
    """The SPY beta needs 252 sessions, so the SPY hedge starts a year later. Here both hedges leave the same daily risk."""
    from src import risk_diagnostics as rd
    days = pd.bdate_range("2016-05-02", periods=1500)
    rng = np.random.default_rng(4)
    calm = np.where(np.arange(len(days)) < 252, 0.4, 1.0)                          # a calm first year
    spy, own = 0.010 * rng.normal(size=len(days)) * calm, 0.014 * rng.normal(size=len(days)) * calm
    basket = 1.2 * spy + own
    books = pd.DataFrame({"basket": basket, "hedge": 1.2 * spy, "spread": own}, index=days)
    out = rd.hedge_effectiveness(pd.DataFrame({"SPY": spy}, index=days), books)
    assert out["ratio_vol_spyhedge_to_dollar_neutral"] == pytest.approx(1.0, abs=0.02)       # it was 1.09


@pytest.fixture
def strategy_folder(tmp_path, monkeypatch):
    """The files Steps 2 to 4 leave behind, made up: daily returns and the trade tables of the sleeves and of two variants."""
    from src import risk_diagnostics as rd
    from tests.test_conf_c3_permutation import make_daily
    daily = make_daily(start="2016-01-04", end="2024-12-31", syms={"MGM": 30.0, "WYNN": 90.0, "RRR": 30.0, "BYD": 40.0, "SPY": 300.0})
    real_loader = rd.load_prices
    monkeypatch.setattr(rd, "load_prices", lambda d=None, end=None, path=None: real_loader(daily, end))
    monkeypatch.setattr(rd, "DATA", tmp_path)
    days = pd.DatetimeIndex(sorted(daily["date"].unique()))
    book = pd.DataFrame(np.random.default_rng(6).normal(0, 0.005, (len(days), 2)), columns=["daily_equal_avg", "daily_vol_targeted"], index=days)
    tables = tmp_path / "tables"
    tables.mkdir()
    (tmp_path / "headline").mkdir()
    book.to_csv(tables / "combined_daily_returns.csv", index_label="date")
    rng = np.random.default_rng(8)
    months, trades = DEV_MONTHS[12:36], {}
    for sleeve in ("A", "B_live", "C20"):
        entry = [pd.Timestamp(m + "-22") for m in months]
        t = pd.DataFrame({"sleeve": sleeve[0], "signal_month": months, "d0": entry, "d1": [e + pd.Timedelta(days=9) for e in entry],
                          "weight": rng.uniform(0.5, 2, len(months)), "gross_ret": rng.normal(0, 0.03, len(months)), "skipped_reason": ""})
        trades[sleeve] = t
        gross = t.assign(cost_ret=0.0, net_ret=t["gross_ret"])                     # Step 2's tables: zero-cost runs
        for name in (sleeve, f"{sleeve}_ex_mgm_bid", f"{sleeve}_minp24"):          # the variants repeat the same trades
            gross.to_csv(tables / f"trades_{name}.csv", index=False)
    return tables, {s: t.assign(cost_ret=-0.004, net_ret=t["gross_ret"] - 0.004) for s, t in trades.items()}


def test_worst_trades_are_distinct_and_net_of_costs(strategy_folder, capsys):
    from src import risk_diagnostics as rd
    folder, net = strategy_folder
    for sleeve, t in net.items():
        t.to_csv(folder.parent / "headline" / f"trades_{sleeve}.csv", index=False)  # written by src.reproduce with the cost model
    worst = rd.run_strategy_diagnostics(tables_dir=folder)["risk_strategy_worst_trades"]
    every = pd.concat(net.values())
    dollars = (every["net_ret"] * every["weight"] * rd.BASE_NOTIONAL).sort_values().head(10)
    assert not worst.duplicated(["sleeve", "signal_month"]).any()                  # the variant copies are left out
    assert list(worst["net_usd_base"]) == pytest.approx(list(dollars)) and (worst["cost_ret"] < 0).all()
    assert (worst["costs"] == "net of costs").all()
    key = pd.read_csv(folder / rd.KEYS_CSV).set_index("key").loc["strat_worst_trade_usd_base"]
    assert key["value"] == pytest.approx(dollars.iloc[0]) and "net of costs" in key["description"]
    assert "WARNING" not in capsys.readouterr().out


def test_worst_trades_without_net_tables_say_that_they_are_gross(strategy_folder, capsys):
    """Steps 2 to 4 of an older run: only the zero-cost tables exist. One net table alone must not be mixed with them."""
    from src import risk_diagnostics as rd
    folder, net = strategy_folder
    net["A"].to_csv(folder.parent / "headline" / "trades_A.csv", index=False)
    worst = rd.run_strategy_diagnostics(tables_dir=folder)["risk_strategy_worst_trades"]
    assert not worst.duplicated(["sleeve", "signal_month"]).any()
    assert (worst["cost_ret"] == 0).all() and worst["costs"].str.startswith("GROSS").all()
    key = pd.read_csv(folder / rd.KEYS_CSV).set_index("key").loc["strat_worst_trade_usd_base"]
    assert "GROSS, before costs" in key["description"]
    assert "WARNING: the worst-trade table is GROSS" in capsys.readouterr().out
    # a glob given by the caller still decides; no table at all: no worst-trade table and no key
    chosen = rd.run_strategy_diagnostics(tables_dir=folder, trades_glob=str(folder.parent / "headline" / "trades_A.csv"))["risk_strategy_worst_trades"]
    assert (chosen["costs"] == "net of costs").all() and set(chosen["sleeve"]) == {"A"}
    assert "risk_strategy_worst_trades" not in rd.run_strategy_diagnostics(tables_dir=folder, trades_glob=str(folder / "none*.csv"))
