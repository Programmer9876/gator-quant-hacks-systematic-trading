"""
test_build_note.py -- tests for src/build_note.py, the pipeline that assembles docs/quant_note.pdf.

What is checked (plain English):
  * numbers: formats, minus signs, the lookup of friendly keys such as headline.A.sharpe_is in the REAL schema of
    results/headline/headline.json, selector lookups in CSV files, and that a missing value becomes a visible
    [PENDING:key] marker instead of a guess;
  * the Markdown subset: headings numbered by file, lists, tables with captions, callouts, columns, comments,
    placeholders inside code spans, hand-typed-number lint;
  * citations: numbered in order of first use, adjacent markers merged, unknown keys flagged, a local reference
    that duplicates a central one is merged with it;
  * the computed sentences (verdict.*) for every branch of their rules;
  * docs/quant_note/expected_numbers.json keeps the REAL paths of headline.json (what `src.reproduce --check` reads);
  * the PDF page counter (body = pages before the References page) on small synthetic PDFs;
  * the key-pattern scan, the spec.json versus code check, the reference registry;
  * an end-to-end HTML build with synthetic numbers, and (when Edge is installed) the page limit with filler text.
Everything except the last three tests runs in a temporary project folder and never touches results/ or docs/.
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import build_note as bn

REAL_ROOT = bn.ROOT
EDGE_OK = any(Path(p).exists() for p in bn.EDGE_CANDIDATES)


# ---------------------------------------------------------------------------------------------
# a small project folder with the real note machinery and a synthetic headline.json
# ---------------------------------------------------------------------------------------------
def _stats(sharpe, mdd, n, hit):
    return {"sharpe": sharpe, "ann_return": 0.05, "ann_vol": 0.1, "max_drawdown": mdd, "calmar": 0.1, "n_trades": n,
            "hit_rate": hit, "mean_trade": 0.003, "trade_t_stat": 0.5, "trade_t_stat_nw": 0.4}


def _headline(is_sharpe=0.02, gross=0.44, oos_sharpe=None, years=7.6):
    def block(sh, g):
        sleeve = {"span": {"first_day": "2017-02-22", "last_day": "2024-12-05", "n_sessions": 1961},
                  "net": _stats(sh, -0.3, 66, 0.53), "gross": _stats(g, -0.25, 66, 0.56),
                  "turnover": {"two_way_x_per_year": 28.5, "one_way_x_per_year": 14.25, "years": years, "capital_usd": 1e6},
                  "costs": {"ann_return_drag": 0.05, "mean_cost_per_trade_bps_of_long_leg": 60.4}, "invested_share_of_sessions": 0.23}
        comb = {"span": {"first_day": "2017-04-28", "last_day": "2024-12-05", "n_sessions": 1915},
                "net": _stats(sh, -0.35, 163, 0.52), "gross": _stats(g, -0.21, 163, 0.56),
                "turnover": {"two_way_x_per_year": 31.9, "one_way_x_per_year": 15.9, "years": years, "capital_usd": 3e6},
                "leverage_factor": {"cap": 5.0, "mean": 2.2, "share_of_days_at_cap": 0.28}}
        return {"sleeves": {"A": sleeve, "B_live": sleeve, "C20": sleeve},
                "combined": {"vol_targeted": comb, "equal_average_unscaled": comb}}
    h = {"schema_version": 1, "data": {"price_data_sha256": "abc123"}, "definitions": {"turnover": "long text"},
         "in_sample": block(is_sharpe, gross)}
    h["out_of_sample"] = block(oos_sharpe, 0.1) if oos_sharpe is not None else {"status": "not run"}
    return h


def make_root(tmp_path, headline=None, sections=None, extra_files=None):
    """A temporary project folder with the real registries/template and the given headline and section files."""
    note = tmp_path / "docs" / "quant_note"
    (note / "sections").mkdir(parents=True)
    for name in ("numbers_map.json", "references.json", "spec.json", "meta.json", "template.html", "style.css"):
        shutil.copy(REAL_ROOT / "docs" / "quant_note" / name, note / name)
    if headline is not None:
        (tmp_path / "results" / "headline").mkdir(parents=True)
        (tmp_path / "results" / "headline" / "headline.json").write_text(json.dumps(headline), encoding="utf-8")
    for fname, text in (sections or {}).items():
        (note / "sections" / fname).write_text(text, encoding="utf-8")
    for rel, content in (extra_files or {}).items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    return tmp_path


def build_for(tmp_path, **kw):
    return bn.Build(make_root(tmp_path, **kw), today="2026-10-03")


def render(b, md, fname="03_x.md", number=3):
    text, local = bn.split_local_refs(bn.strip_comments(md))
    ctx = bn.SectionCtx(fname, number, local)
    return b.rend.blocks(text, ctx)


# ---------------------------------------------------------------------------------------------
# number formats
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("value,fmt,expected", [
    (0.3459, "f2", "0.35"), (-0.349, "pct1", bn.MINUS + "34.9%"), (0.0123, "pct0", "1%"), (12.34, "pp1", "12.3%"),
    (66.0, None, "66"), (0.3456, None, "0.35"), (1234567, "int", "1,234,567"), (0.7, "g", "0.7"),
    (1_000_000, "usd", "$1M"), (500_000, "usd", "$500k"), (20_174_512, "usd", "$20.2M"), (189_000_000, "usd", "$189M"),
    (1_500_000_000, "usd", "$1.5B"), (1234.5, "usd0", "$1,234"), (2_500_000, "usdm1", "$2.5M"), (-0.5, "f1", bn.MINUS + "0.5"),
    (0.031, "sgn2", "+0.03"), ("2017-04-28", "ym", "2017-04"), ("2017-04-28", "year", "2017"), (True, None, "yes"),
    ("text", None, "text"), ("3.5", "f1", "3.5"),
])
def test_format_value(value, fmt, expected):
    assert bn.format_value(value, fmt)[0] == expected


def test_format_value_tolerance_is_half_a_unit_of_the_last_digit():
    assert bn.format_value(0.3459, "f2")[1] == pytest.approx(0.005)
    assert bn.format_value(0.349, "pct1")[1] == pytest.approx(0.0005)
    assert bn.format_value(66, "int")[1] == 0.5
    assert bn.format_value(1e6, "usd")[1] is None


def test_unknown_format_is_an_error():
    with pytest.raises(ValueError):
        bn.format_value(1.0, "bogus")


def test_compress_numbers():
    assert bn.compress_numbers([1, 2, 3, 5, 7, 8]) == ["1–3", "5", "7", "8"]
    assert bn.compress_numbers([4]) == ["4"]


# ---------------------------------------------------------------------------------------------
# looking numbers up
# ---------------------------------------------------------------------------------------------
def test_lookup_json_direct_flat_and_sample_layouts():
    data = {"a": {"b": {"c": 1}}, "x.y": 2, "A": {"is": {"sharpe": 0.5}}, "B": {"sharpe": {"oos": 0.7}}}
    assert bn.lookup_json(data, ["a", "b", "c"]) == 1
    assert bn.lookup_json(data, ["x", "y"]) == 2
    assert bn.lookup_json(data, ["A", "sharpe_is"]) == 0.5          # metric_is -> A.is.metric
    assert bn.lookup_json(data, ["B", "sharpe_oos"]) == 0.7         # metric_oos -> B.metric.oos
    assert bn.lookup_json(data, ["nope"]) is bn.MISSING


def test_lookup_csv_selector_and_key_column():
    df = pd.DataFrame({"target": ["a", "a", "b"], "variant": ["live", "cons", "live"], "r2": [0.17, -0.03, 0.2], "symbol": ["X", "Y", "Z"]})
    assert bn.lookup_csv(df, {}, "[target=a;variant=cons]", ["r2"]) == pytest.approx(-0.03)
    assert bn.lookup_csv(df, {"key": "symbol"}, None, ["Z", "r2"]) == pytest.approx(0.2)
    assert bn.lookup_csv(df, {}, "[target=zzz]", ["r2"]) is bn.MISSING
    assert bn.lookup_csv(df, {}, "[nocolumn=1]", ["r2"]) is bn.MISSING


def test_friendly_headline_keys_resolve_to_the_real_schema(tmp_path):
    b = build_for(tmp_path, headline=_headline(is_sharpe=0.35, oos_sharpe=0.2))
    N = b.numbers
    assert N.num("headline.A.sharpe_is") == 0.35
    assert N.num("headline.B.maxdd_is") == -0.3
    assert N.num("headline.C.turnover_is") == 28.5
    assert N.num("headline.combined.n_trades_is") == 163
    assert N.num("headline.combined.sharpe_oos") == 0.2
    assert N.num("headline.combined.gross_sharpe_is") == 0.44
    assert N.num("headline.A.cost_bps_is") == 60.4
    assert N.num("headline.combined.years_is") == 7.6
    # real paths work as written and are recorded as the canonical path
    assert N.text("headline.in_sample.sleeves.A.net.sharpe", "f2") == "0.35"
    assert N.used["headline.A.sharpe_is"]["canonical"] == "in_sample.sleeves.A.net.sharpe"
    assert N.used["headline.combined.sharpe_oos"]["canonical"] == "out_of_sample.combined.vol_targeted.net.sharpe"
    assert N.text("headline.meta.is_start", "ym") == "2017-04"
    assert N.text("headline.meta.is_end", "date") == "2024-12-05"


def test_missing_values_are_visible_pending_markers(tmp_path):
    b = build_for(tmp_path, headline=_headline(oos_sharpe=None))
    html = b.numbers.html("headline.combined.sharpe_oos", "f2")
    assert html == '<span class="pending">[PENDING:headline.combined.sharpe_oos]</span>'
    assert "headline.combined.sharpe_oos" in b.numbers.pending
    assert b.numbers.html("nosuchsource.key") == '<span class="pending">[PENDING:nosuchsource.key]</span>'
    # a headline.json that does not exist yet: everything pending, nothing crashes
    b2 = build_for(tmp_path / "second")
    assert "PENDING" in b2.numbers.html("headline.A.sharpe_is", "f2")


def test_aliases_and_defaults(tmp_path):
    b = build_for(tmp_path, headline=_headline())
    b.numbers.aliases["headline.alias.sharpe"] = "headline.A.sharpe_is"
    b.numbers.defaults["demo.key"] = "=headline.A.maxdd_is"
    b.numbers.sources["demo"] = {"type": "json", "file": "nowhere.json"}
    assert b.numbers.num("headline.alias.sharpe") == 0.02
    assert b.numbers.num("demo.key") == -0.3


def test_dsr_matches_the_overfit_module(tmp_path):
    overfit = pytest.importorskip("src.lib.overfit")
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2018-01-02", periods=900)
    r = pd.Series(rng.normal(0.0004, 0.01, len(idx)), index=idx, name="net_ret")
    runs = pd.DataFrame({"step": ["s"] * 12, "sleeve": list("ABCABCABCABC"), "variant": [f"v{i}" for i in range(12)],
                         "sharpe": rng.normal(0.2, 0.3, 12)})
    root = make_root(tmp_path, headline=_headline())
    (root / "results" / "headline" / "daily_A.csv").write_text(r.to_frame().to_csv(index_label="date"), encoding="utf-8")
    runs.to_csv(root / "results" / "runs.csv", index=False)
    b = bn.Build(root, today="2026-10-03")
    got = b.numbers.value("headline.A.dsr_is")
    trials = overfit.n_trials_from_runs(root / "results" / "runs.csv", periods_per_year=252)
    want = overfit.deflated_sharpe_ratio(float(r.mean() / r.std(ddof=1)), len(r), float(r.skew()), float(r.kurt() + 3.0), trials.sharpes).dsr
    assert got == pytest.approx(want)
    assert b.numbers.value("headline.B.dsr_is") is bn.MISSING        # no daily file for B: pending, not invented


def test_runs_n_variants_uses_the_deflated_sharpe_counting_rule(tmp_path):
    overfit = pytest.importorskip("src.lib.overfit")
    runs = pd.DataFrame({"step": ["a", "a", "a", "b", "b", "c"], "sleeve": ["x", "x", "x", "y", "y", "z"],
                         "variant": ["v1", "v1", "v2", "v1", "v1", "v1"], "primary": [True, True, False, False, False, False],
                         "sharpe": [0.1, 0.2, 0.3, np.nan, 0.5, np.nan]})
    root = make_root(tmp_path)
    (root / "results").mkdir(exist_ok=True)
    runs.to_csv(root / "results" / "runs.csv", index=False)
    b = bn.Build(root, today="2026-10-03")
    got = bn.comp_runs(b)
    assert got["n_rows"] == 6
    assert got["n_variants"] == overfit.n_trials_from_runs(runs).n_trials == 3     # (a,x,v1) (a,x,v2) (b,y,v1)
    assert got["n_primary_variants"] == 1


# ---------------------------------------------------------------------------------------------
# the Markdown subset
# ---------------------------------------------------------------------------------------------
def test_heading_is_numbered_from_the_file_and_hand_numbers_are_dropped(tmp_path):
    b = build_for(tmp_path)
    html = render(b, "## 3. Method\n\ntext\n\n### Sub\n\nmore", number=3)
    assert "<h2>3. Method</h2>" in html and "<h3>Sub</h3>" in html


def test_lists_tables_callouts_comments_and_inline_markup(tmp_path):
    b = build_for(tmp_path)
    md = ("<!-- a comment that must vanish -->\n## Title\n\n- one **bold**\n- two *italic* `code`\n  - nested\n\n1. first\n2. second\n\n"
          "> **H1.** the hypothesis\n\n| a | b |\n|---|--:|\n| 1 | 2 |\nTable: cap text\n\nA <sup>2</sup> & B < C [link](https://example.org/x).\n")
    html = render(b, md)
    assert "comment" not in html
    assert "<ul><li>one <strong>bold</strong></li><li>two <em>italic</em> <code>code</code><ul><li>nested</li></ul></li></ul>" in html
    assert "<ol><li>first</li><li>second</li></ol>" in html
    assert '<blockquote class="callout"><p><strong>H1.</strong> the hypothesis</p></blockquote>' in html
    assert '<td class="r">2</td>' in html and "<strong>Table 1.</strong> cap text" in html
    assert "A <sup>2</sup> &amp; B &lt; C" in html and '<a href="https://example.org/x">link</a>' in html


def test_placeholders_in_text_tables_and_code_spans(tmp_path):
    b = build_for(tmp_path, headline=_headline(is_sharpe=0.35))
    html = render(b, "Sharpe {{headline.A.sharpe_is|f2}} and `run {{meta.repro_command}}`.\n\n| x |\n|---|\n| {{headline.A.maxdd_is|pct1}} |\n")
    assert "Sharpe 0.35 and <code>run python -m src.reproduce</code>." in html
    assert f"<td>{bn.MINUS}30.0%</td>" in html


def test_pending_literals_and_result_markers_are_flagged(tmp_path):
    b = build_for(tmp_path)
    html = render(b, "Text [PENDING: the holdout] and {{RESULT: later}}.")
    assert html.count('class="pending"') == 2
    assert len(b.numbers.pending) == 2


def test_cols_container_and_directives_need_their_own_line(tmp_path):
    b = build_for(tmp_path)
    html = render(b, "::: cols 60:40\nleft text\n|||\nright text\n:::\n\ninline {{table:variants}} here\n")
    assert '<div class="cols"><div style="flex:60 1 0"><p>left text</p></div><div style="flex:40 1 0"><p>right text</p></div></div>' in html
    assert any("alone on its line" in w for w in b.warnings)


def test_table_directive_numbers_tables_and_resolves_cross_references(tmp_path):
    b = build_for(tmp_path, headline=_headline(oos_sharpe=0.1))
    html = render(b, "See @tab:results_is and @tab:results_oos.\n\n{{table:results_is}}\n\n{{table:results_oos}}\n")
    assert "<strong>Table 1.</strong>" in html and "<strong>Table 2.</strong>" in html
    final = bn.re.sub(bn.XREF_OPEN + r"(tab|fig):([\w\-]+)" + bn.XREF_CLOSE, lambda m: b.labels[f"{m.group(1)}:{m.group(2)}"], html)
    assert "See Table 1 and Table 2." in final
    # a whole missing row collapses to one short pending cell, a filled row prints its numbers
    assert "[PENDING:headline.combined_A1" not in html          # the results tables do not list that row
    assert "0.02" in html


def test_variants_table_has_column_groups_and_collapses_missing_rows(tmp_path):
    b = build_for(tmp_path, headline=_headline(oos_sharpe=0.1))
    html = render(b, "{{table:variants}}")
    assert 'colspan="3">In-sample</th>' in html and 'colspan="3">Out-of-sample</th>' in html
    assert "[PENDING:headline.combined_A1.*]" in html
    assert "Primary combined book" in html


def test_hand_typed_numbers_are_listed_but_placeholders_years_dates_and_ids_are_not(tmp_path):
    b = build_for(tmp_path, headline=_headline())
    render(b, "Typed 0.71 and 12% and $5M and 1,234 are flagged; {{headline.A.sharpe_is}}, 2024, 2024-12-31, D20, C1 and 5 are not.")
    flagged = {t for _, t in b.lint}
    assert {"0.71", "12%", "$5M", "1,234"} <= flagged
    assert not any(t in flagged for t in ("2024", "D20", "5", "0.02"))
    # an external number next to its citation is a cited fact, not a hand-typed result
    b2 = build_for(tmp_path / "second", headline=_headline())
    render(b2, "About 45% of share volume traded off exchange in 2023 [@gensler2024].")
    assert b2.lint == []


# ---------------------------------------------------------------------------------------------
# citations
# ---------------------------------------------------------------------------------------------
def test_citations_are_numbered_by_first_use_and_adjacent_markers_merge(tmp_path):
    b = build_for(tmp_path)
    html1 = render(b, "A [@faa_tfmsc]. B [@faa_opsnet; @faa_tfmsc]. C [@ngcb_gri] [@lvcva] [@harryreid].")
    merged = bn.merge_citation_markers(html1)
    assert 'A <span class="cite">[1]</span>.' in merged
    assert 'B <span class="cite">[1, 2]</span>.' in merged
    assert 'C <span class="cite">[3–5]</span>.' in merged
    assert b.cites.order == ["faa_tfmsc", "faa_opsnet", "ngcb_gri", "lvcva", "harryreid"]


def test_unknown_citation_key_is_flagged_and_pending(tmp_path):
    b = build_for(tmp_path)
    html = render(b, "Bad [@no_such_key].")
    assert "[PENDING:ref no_such_key]" in html
    assert any("no_such_key" in x for x in b.cites.unresolved)


def test_local_reference_list_is_merged_with_the_registry_by_url(tmp_path):
    b = build_for(tmp_path)
    url = "https://www.aspm.faa.gov/aspmhelp/index/TFMSC.html"
    md = (f"Fact one [1]. Fact two [2], again [@faa_tfmsc_help].\n\n## References\n\n[1] Some Author (2020). Own source. https://example.org/own. Accessed 2026-10-03.\n\n"
          f"[2] Federal Aviation Administration, ASPMHelp. TFMSC. {url}. Accessed 2026-10-03.\n")
    html = bn.merge_citation_markers(render(b, md))
    # [2] is the same URL as the registry's faa_tfmsc_help, so both point to ONE number
    assert b.cites.order[1] == "faa_tfmsc_help" and len(b.cites.order) == 2
    assert html.count('class="cite">[2]') == 2
    assert "own source" in b.cites.render_list().lower()


def test_labels_that_are_not_in_the_local_list_stay_plain_text(tmp_path):
    b = build_for(tmp_path)
    html = render(b, "An interval [0, 1] and a bracket [3] without any list.")
    assert "[0, 1]" in html and "[3]" in html and "cite" not in html


def test_reference_without_access_date_or_url_is_reported(tmp_path):
    b = build_for(tmp_path)
    b.cites.central["bad"] = "Somebody (2020). Title only."
    b.cites.texts["bad"] = b.cites.central["bad"]
    b.cites.number("bad")
    b.cites.render_list()
    assert any("no URL" in x for x in b.cites.unresolved) and any("access date" in x for x in b.cites.unresolved)


# ---------------------------------------------------------------------------------------------
# computed sentences
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("sharpe,years,phrase", [
    (0.9, 8.0, "statistically significant"), (0.45, 8.0, "positive but weak evidence"), (0.02, 8.0, "indistinguishable from zero"),
    (-0.8, 8.0, "negative"),
])
def test_verdict_in_sample_rules(tmp_path, sharpe, years, phrase):
    b = build_for(tmp_path, headline=_headline(is_sharpe=sharpe, years=years))
    assert phrase in b.numbers.text("verdict.is_sentence")


@pytest.mark.parametrize("is_sr,oos_sr,phrase", [
    (0.5, -0.1, "does not support"), (0.5, 0.3, "is consistent with"), (0.5, 0.1, "weaker than"),
    (-0.1, 0.4, "weak evidence"), (-0.1, -0.2, "no net edge"),
])
def test_verdict_out_of_sample_rules(tmp_path, is_sr, oos_sr, phrase):
    b = build_for(tmp_path, headline=_headline(is_sharpe=is_sr, oos_sharpe=oos_sr))
    assert phrase in b.numbers.text("verdict.oos_sentence")


def test_verdict_cost_sentence_branches(tmp_path):
    assert "Costs absorb 95%" in build_for(tmp_path / "a", headline=_headline(is_sharpe=0.02, gross=0.4)).numbers.text("verdict.cost_sentence")
    assert "not what limits" in build_for(tmp_path / "b", headline=_headline(is_sharpe=-0.2, gross=-0.1)).numbers.text("verdict.cost_sentence")
    assert "do not reduce" in build_for(tmp_path / "c", headline=_headline(is_sharpe=0.3, gross=0.3)).numbers.text("verdict.cost_sentence")


def test_verdict_is_pending_without_numbers(tmp_path):
    b = build_for(tmp_path)
    assert b.numbers.text("verdict.oos_sentence") is None
    assert "verdict.is_sentence" not in b.numbers.used


def test_event_sentence_branches(tmp_path):
    rows = []
    for window, t in (("close(R-1)->close(R+1)_primary", 1.3), ("close(R-1)->close(R)", 1.9)):
        rows.append({"run_family": "real_event", "window": window, "term": "x", "t_stat": t, "n_obs": 76})
        rows.append({"run_family": "real_event", "window": window, "term": "const", "t_stat": 9.0, "n_obs": 76})
    root = make_root(tmp_path, extra_files={"results/tables/event_study_ols.csv": pd.DataFrame(rows).to_csv(index=False)})
    b = bn.Build(root, today="2026-10-03")
    sentence = b.numbers.text("verdict.event_sentence")
    assert "close call" in sentence and "1.30" in sentence and "1.90" in sentence and "76 releases" in sentence


# ---------------------------------------------------------------------------------------------
# expected_numbers.json
# ---------------------------------------------------------------------------------------------
def test_expected_numbers_keep_the_real_headline_paths(tmp_path):
    b = build_for(tmp_path, headline=_headline(is_sharpe=0.35, oos_sharpe=0.2))
    for key in ("headline.A.sharpe_is", "headline.combined.maxdd_oos", "headline.B.n_trades_is", "headline.meta.is_start"):
        b.numbers.text(key, "f2")
    b.numbers.value("headline.meta.price_sha256")
    out = tmp_path / "expected.json"
    doc = bn.export_expected(b, out, complete=True)
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded == json.loads(json.dumps(doc))
    assert loaded["in_sample"]["sleeves"]["A"]["net"]["sharpe"] == 0.35
    assert loaded["in_sample"]["sleeves"]["B_live"]["net"]["n_trades"] == 66
    assert loaded["out_of_sample"]["combined"]["vol_targeted"]["net"]["max_drawdown"] == -0.35
    assert "span" not in loaded["out_of_sample"]["combined"]["vol_targeted"]         # strings are not numbers
    assert loaded["data"]["price_data_sha256"] == "abc123" and loaded["schema_version"] == 1 and loaded["complete"] is True
    assert loaded["note_display"]["headline.A.sharpe_is"] == "0.35"


def test_expected_numbers_flatten_like_src_reproduce(tmp_path):
    """The numbers written for `reproduce --check` must be found by reproduce.flatten_numbers under in_sample./out_of_sample."""
    try:
        import src.reproduce as repro
    except Exception as exc:                                  # the reproduction module belongs to another job and may be mid-edit
        pytest.skip(f"src.reproduce cannot be imported right now: {exc!r}")
    b = build_for(tmp_path, headline=_headline(is_sharpe=0.35))
    b.numbers.text("headline.A.sharpe_is", "f2")
    doc = bn.export_expected(b, tmp_path / "e.json", complete=False)
    flat = repro.flatten_numbers(doc)
    assert flat["in_sample.sleeves.A.net.sharpe"] == 0.35
    rows, passed = repro.compare_to_expected(json.loads(json.dumps(_headline(is_sharpe=0.35))), doc)
    assert passed and any(r[0] == "in_sample.sleeves.A.net.sharpe" and r[5] == "PASS" for r in rows)


# ---------------------------------------------------------------------------------------------
# PDF page counting, key scan, checklist
# ---------------------------------------------------------------------------------------------
def _pdf(path, first_lines):
    import pymupdf
    doc = pymupdf.open()
    for text in first_lines:
        page = doc.new_page(width=612, height=792)
        page.insert_text((60, 70), text, fontsize=12)
        page.insert_text((60, 400), "some body text further down the page", fontsize=10)
    doc.save(str(path))
    doc.close()
    return path


def test_inspect_pdf_body_ends_at_the_references_page(tmp_path):
    info = bn.inspect_pdf(_pdf(tmp_path / "a.pdf", ["Title", "p2", "p3", "p4", "p5", "References", "Appendix"]))
    assert info["body_pages"] == 5 and info["references_page"] == 6 and info["appendix_page"] == 7 and info["pages_total"] == 7
    assert info["last_body_page_fill"] == pytest.approx(0.5, abs=0.15)


def test_inspect_pdf_over_the_limit_and_without_references(tmp_path):
    over = bn.inspect_pdf(_pdf(tmp_path / "b.pdf", ["t"] * 7 + ["References"]))
    assert over["body_pages"] == 7 > bn.MAX_BODY_PAGES
    none = bn.inspect_pdf(_pdf(tmp_path / "c.pdf", ["t"] * 3))
    assert none["body_pages"] == 3 and none["references_page"] is None
    only_appendix = bn.inspect_pdf(_pdf(tmp_path / "d.pdf", ["t", "t", "Appendix"]))
    assert only_appendix["body_pages"] == 2


def test_stamp_pdf_adds_a_footer_without_changing_the_page_count(tmp_path):
    import pymupdf
    src = _pdf(tmp_path / "s.pdf", ["t", "t", "References"])
    dst = tmp_path / "out" / "s2.pdf"
    bn.stamp_pdf(src, dst, 2, "Label", "A title")
    doc = pymupdf.open(str(dst))
    assert doc.page_count == 3 and "page 1 of 3" in doc[0].get_text() and "not counted" in doc[2].get_text()
    assert doc.metadata["title"] == "A title"


def test_secret_scan_finds_key_shapes_only():
    assert bn.scan_secrets("key db-" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6") and bn.scan_secrets("api_key = abcdef123456789012")
    assert not bn.scan_secrets("The Databento dataset XNAS.ITCH and a token of thanks; sk-short")


def test_checklist_marks_pending_items_and_page_limit(tmp_path):
    b = build_for(tmp_path, headline=_headline())
    rows = bn.checklist(b, {"body_pages": 6, "last_body_page_fill": 0.5}, "N", [])
    status = {r[0]: r[2] for r in rows}
    assert status[1] == "FAIL" and status[10] == "OWNER" and status[7] == "PENDING"
    rows = bn.checklist(b, {"body_pages": 5, "last_body_page_fill": 0.9}, "N", ["db-abc..."])
    assert {r[0]: r[2] for r in rows}[1] == "PASS" and {r[0]: r[2] for r in rows}[9] == "FAIL"


# ---------------------------------------------------------------------------------------------
# figures with synthetic data, assembly
# ---------------------------------------------------------------------------------------------
def test_equity_figure_is_drawn_from_daily_files_and_missing_oos_is_pending(tmp_path):
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2018-01-02", periods=400)
    daily = pd.DataFrame({"net_ret": rng.normal(0.0003, 0.01, 400), "gross_ret": rng.normal(0.0004, 0.01, 400)}, index=idx)
    comb = pd.DataFrame({"vol_targeted_net": rng.normal(0.0003, 0.006, 400), "vol_targeted_gross": rng.normal(0.0005, 0.006, 400)}, index=idx)
    files = {f"results/headline/daily_{n}.csv": daily.to_csv(index_label="date") for n in ("A", "B_live", "C20")}
    files["results/headline/daily_combined.csv"] = comb.to_csv(index_label="date")
    b = build_for(tmp_path, headline=_headline(), extra_files=files)
    rel, caption = bn.fig_equity(b)
    svg = (b.build_dir / rel).read_text(encoding="utf-8")
    assert rel == "figures/equity.svg" and svg.startswith("<?xml") and caption
    assert "figure:equity:oos" in b.numbers.pending and "figure:equity:is" not in b.numbers.pending


def test_capacity_figure_without_data_is_a_pending_panel(tmp_path):
    b = build_for(tmp_path)
    rel, _ = bn.fig_capacity(b)
    assert (b.build_dir / rel).exists() and "figure:capacity" in b.numbers.pending


def test_assemble_builds_html_with_numbers_references_and_pending_boxes(tmp_path):
    sections = {"00_abstract.md": "## Abstract\n\n**Hypothesis.** Sharpe {{headline.combined.sharpe_is|f2}} [@faa_opsnet].\n",
                "03_method_nolookahead.md": "## Method\n\nSee @tab:results_is.\n\n{{table:results_is}}\n",
                "99_appendix.md": "## Appendix\n\n### A. Test\n\ntext\n"}
    b = build_for(tmp_path, headline=_headline(is_sharpe=0.35), sections=sections)
    pieces = b.assemble()
    h = pieces["html"]
    assert "Sharpe 0.35" in h and '<span class="cite">[1]</span>' in h
    assert "<h2>3. Method</h2>" in h and "See Table 1." in h
    assert h.count("<h2>Appendix</h2>") == 1                      # the template prints it, the file's own heading is dropped
    assert "[PENDING:section 01_hypothesis_economics.md]" in h and "[PENDING:section 05_risk.md]" in h
    assert "References" in h and '<ol class="refs">' in h
    assert "figures/mechanism.svg" in h                            # added to section 1 when nobody asked for it


def test_mechanism_figure_is_not_added_twice(tmp_path):
    sections = {"01_hypothesis_economics.md": "## Hypothesis\n\nText.\n\n{{fig:mechanism}}\n"}
    b = build_for(tmp_path, sections=sections)
    h = b.assemble()["html"]
    assert h.count('alt="mechanism"') == 1


# ---------------------------------------------------------------------------------------------
# the real project files
# ---------------------------------------------------------------------------------------------
def test_spec_json_matches_the_code():
    b = bn.Build(REAL_ROOT)
    assert bn.verify_spec_against_code(b) == []


def test_reference_registry_is_complete_and_the_section_keys_exist():
    refs = json.loads((REAL_ROOT / "docs" / "quant_note" / "references.json").read_text(encoding="utf-8"))["refs"]
    assert len(refs) >= 40
    for key, text in refs.items():
        assert "http" in text and "Accessed 2026-10-03" in text, key
    used = set()
    for f in (REAL_ROOT / "docs" / "quant_note" / "sections").glob("*.md"):
        for group in bn.CITE_KEYED.findall(f.read_text(encoding="utf-8")):
            used.update(k for k in bn.re.findall(r"@?([A-Za-z0-9_:\-]+)", group) if k)
    assert used <= set(refs), sorted(used - set(refs))


def test_numbers_map_tables_reference_known_sources():
    reg = json.loads((REAL_ROOT / "docs" / "quant_note" / "numbers_map.json").read_text(encoding="utf-8"))
    assert {"headline", "runs", "verdict", "spec", "meta", "audit"} <= set(reg["sources"])
    assert all(c[0] in bn.METRIC_PATHS or c[0] == "dsr" for c in reg["tables"]["results"]["columns"])
    assert all(c[0] in bn.METRIC_PATHS for c in reg["tables"]["variants"]["columns"])


def test_runs_count_on_the_real_log_matches_the_overfit_rule():
    overfit = pytest.importorskip("src.lib.overfit")
    b = bn.Build(REAL_ROOT)
    # periods_per_year as in Numbers.dsr: the monthly model trials of Step 7 are not in the N of the daily DSR
    assert bn.comp_runs(b)["n_variants"] == overfit.n_trials_from_runs(REAL_ROOT / "results" / "runs.csv", periods_per_year=252).n_trials


def test_real_headline_resolves_when_it_exists():
    path = REAL_ROOT / "results" / "headline" / "headline.json"
    if not path.exists():
        pytest.skip("results/headline/headline.json has not been written yet")
    b = bn.Build(REAL_ROOT)
    for key in ("headline.A.sharpe_is", "headline.combined.maxdd_is", "headline.C.turnover_is", "headline.combined.n_trades_is",
                "headline.combined.hit_rate_is", "headline.meta.is_start"):
        assert b.numbers.value(key) is not bn.MISSING, key


def test_fixture_html_build_runs_end_to_end():
    res = bn.build_note(fixture=True, html_only=True, filler_others=True, log=lambda *_: None)
    html = Path(res["html"]).read_text(encoding="utf-8")
    assert "SYNTHETIC FIXTURE" in html and res["pdf"] is None
    assert "headline.combined.sharpe_is" not in res["pending"]
    assert not res["secrets"]
    assert res["citation_problems"] == []


@pytest.mark.skipif(not EDGE_OK, reason="Microsoft Edge is not installed")
def test_note_fits_the_page_limit_with_budget_sized_text_for_the_other_sections():
    """note_build's own sections plus filler at the stated word budget for sections 1, 2 and 5 must fit 5 body pages."""
    res = bn.build_note(fixture=True, filler_others=True, log=lambda *_: None)
    info = res["pdf_info"]
    assert info["page_size_pt"] == (612.0, 792.0)                        # US Letter
    assert info["body_pages"] <= bn.MAX_BODY_PAGES, info
    assert info["references_page"] == info["body_pages"] + 1             # References start on a new page
    assert Path(res["pdf"]).name == "quant_note_fixture.pdf"             # a fixture build never writes docs/quant_note.pdf


def test_main_returns_nonzero_when_the_body_is_too_long(monkeypatch):
    monkeypatch.setattr(bn, "build_note", lambda **kw: {"over_limit": True, "strict_problems": []})
    assert bn.main(["--html-only"]) == 1
    monkeypatch.setattr(bn, "build_note", lambda **kw: {"over_limit": False, "strict_problems": ["x"]})
    assert bn.main(["--strict"]) == 1
    monkeypatch.setattr(bn, "build_note", lambda **kw: {"over_limit": False, "strict_problems": []})
    assert bn.main([]) == 0
