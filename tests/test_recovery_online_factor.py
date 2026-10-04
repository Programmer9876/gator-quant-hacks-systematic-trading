"""
Independent VERIFIER tests (round 1) for job "online_factor": the online-gambling loader that
src/step0u_factor_library.py gained for DECISIONS D16.

Run:  python -m pytest tests/test_recovery_online_factor.py -q

What this file checks, in plain words:
  1. data/factors_monthly.csv has exactly one `online_<col>` + `online_<col>__public` pair for every
     `<col>` / `<col>__public` pair of data/factors/online_gambling_monthly.csv, and nothing else new.
  2. NO LOOK-AHEAD: for every month, the library's online public date is the SAME TEXT as the
     source file's (so never earlier), every online value equals the source value exactly, and
     every value is public strictly after its own month has ended.
  3. src.lib.factors.as_of() returns, for the online factors, exactly what a hand lookup in the
     SOURCE file gives at several decision dates.
  4. data/factor_catalog.csv has one row per online factor, with publisher, http source_url,
     citation, a release_rule, public_date_kind and the draw_away label; first/last month and
     n_missing agree with the source file.
  5. NOTHING ELSE CHANGED: the 391 pre-existing columns of factors_monthly.csv are byte-identical
     (as text) to a fresh in-memory rebuild from the five OLD loaders, and -- when the builder's
     pre-change backup is present -- to that backup too; the old 195 catalog rows are identical.

Memory: every file here is < 1 MB; the whole run stays well under 1 GB (the project memguard,
installed by `import src` below, caps it at 4 GB anyway).
"""
import src  # noqa: F401  (installs the memory guard for this test process - project rule)

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import DATA
from src import step0u_factor_library as fl

SOURCE = DATA / "factors" / "online_gambling_monthly.csv"
LIB = DATA / "factors_monthly.csv"
CAT = DATA / "factor_catalog.csv"

# The builder's pre-change copies (session scratchpad). Optional: tests that need them skip if absent.
BACKUP = Path(os.environ.get(
    "ONLINE_FACTOR_BACKUP_DIR",
    r"C:\Users\ftc16\AppData\Local\Temp\claude\c--Users-ftc16-Downloads-backtesting-for-casino-jets"
    r"\8d9a99eb-9c9f-4319-af46-ea831d92f28d\scratchpad\backup_before"))


def _read_text(path):
    """Read a CSV with every cell as raw text (no number/date parsing, blanks stay '')."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


# Loaded once for the whole file (all three are small).
SRC_TXT = _read_text(SOURCE)
SRC_TXT["ym"] = SRC_TXT["month"].str[:7]                   # '2016-01-01' -> '2016-01'
LIB_TXT = _read_text(LIB)
CAT_DF = pd.read_csv(CAT)
SRC_FACTORS = [c for c in SRC_TXT.columns if f"{c}__public" in SRC_TXT.columns]


# ------------------------------------------------------------------ 1. columns are all there
def test_every_source_pair_is_in_the_library_and_nothing_else_is_new():
    assert len(SRC_FACTORS) == 14
    online_cols = [c for c in LIB_TXT.columns if c.startswith("online_")]
    expected = []
    for c in SRC_FACTORS:
        expected += [f"online_{c}", f"online_{c}__public"]
    assert sorted(online_cols) == sorted(expected)
    # Labels in the source file are NOT factors and must not leak in.
    for label in ("nj_release_date_type", "category", "source"):
        assert f"online_{label}" not in LIB_TXT.columns


def test_online_columns_are_appended_after_the_old_block():
    cols = list(LIB_TXT.columns)
    first_online = min(i for i, c in enumerate(cols) if c.startswith("online_"))
    assert all(c.startswith("online_") for c in cols[first_online:])
    assert first_online == 391          # month + 195 factors x 2


# ------------------------------------------------------------------ 2. no look-ahead
def test_public_dates_are_identical_text_to_the_source_never_earlier():
    lib = LIB_TXT.set_index("month")
    src_ = SRC_TXT.set_index("ym")
    assert set(src_.index) <= set(lib.index), "a source month is missing from the library"
    n_compared = 0
    for c in SRC_FACTORS:
        s = src_[f"{c}__public"]
        l_ = lib[f"online_{c}__public"].reindex(s.index)
        # identical text => identical date => never earlier, never later, never lost
        diff = s[s != l_]
        assert diff.empty, f"{c}: {len(diff)} public dates differ, e.g. {diff.head(3).to_dict()}"
        has = s != ""
        n_compared += int(has.sum())
        # and as real dates (belt and braces): library >= source wherever the source has a date
        sd, ld = pd.to_datetime(s[has]), pd.to_datetime(l_[has])
        assert (ld >= sd).all() and ld.notna().all()
    assert n_compared == 1352


def test_library_months_outside_the_source_have_no_online_data():
    extra = sorted(set(LIB_TXT["month"]) - set(SRC_TXT["ym"]))
    rows = LIB_TXT[LIB_TXT["month"].isin(extra)]
    online = [c for c in LIB_TXT.columns if c.startswith("online_")]
    assert (rows[online] == "").all().all(), f"online data invented for months {extra}"


def test_online_values_are_exactly_the_source_values():
    lib = pd.read_csv(LIB).set_index("month")
    src_ = pd.read_csv(SOURCE)
    src_.index = src_["month"].str[:7]
    for c in SRC_FACTORS:
        a = src_[c].astype(float)
        b = lib[f"online_{c}"].reindex(a.index).astype(float)
        same = (a == b) | (a.isna() & b.isna())     # exact equality, not 'close'
        assert same.all(), f"{c}: {(~same).sum()} values differ"


def test_every_online_value_is_public_strictly_after_its_month_ends():
    lib = pd.read_csv(LIB)
    month_end = pd.PeriodIndex(lib["month"], freq="M").end_time.normalize()
    for c in SRC_FACTORS:
        has_val = lib[f"online_{c}"].notna().to_numpy()
        pub = pd.to_datetime(lib[f"online_{c}__public"])
        ok = pub.notna().to_numpy() & (pub.to_numpy() > month_end.to_numpy())
        assert ok[has_val].all(), f"online_{c}: a value is undated or public on/before its month-end"


def test_check_online_block_passes_on_the_written_file_and_catches_an_earlier_date(tmp_path):
    """The builder's own guard: passes on the real file, and FAILS if we move one date 1 day earlier."""
    assert fl.check_online_block(LIB) == 1352
    bad = pd.read_csv(LIB)
    col = "online_nj_igaming_win__public"
    i = bad[col].first_valid_index()
    bad.loc[i, col] = (pd.Timestamp(bad.loc[i, col]) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    p = tmp_path / "factors_monthly.csv"
    bad.to_csv(p, index=False)
    with pytest.raises(ValueError, match="earlier"):
        fl.check_online_block(p)


# ------------------------------------------------------------------ 3. as_of matches a hand lookup
@pytest.mark.parametrize("decision", ["2016-02-11", "2016-02-12", "2019-07-01", "2021-05-03",
                                      "2022-11-30", "2024-06-15", "2024-12-31"])
def test_as_of_online_matches_hand_lookup_in_the_source(decision):
    from src.lib.factors import as_of
    got = as_of(decision)
    src_ = pd.read_csv(SOURCE)
    d = pd.Timestamp(decision)
    for c in SRC_FACTORS:
        pub = pd.to_datetime(src_[f"{c}__public"])
        ok = src_[c].notna() & pub.notna() & (pub <= d)
        name = f"online_{c}"
        if ok.any():
            want = src_.loc[ok[ok].index[-1], c]       # latest source month already public
            assert name in got.index and got[name] == want, (decision, c)
        else:
            assert name not in got.index, (decision, c)


# ------------------------------------------------------------------ 4. catalog rows
def test_catalog_has_one_cited_row_per_online_factor():
    rows = CAT_DF[CAT_DF["factor"].str.startswith("online_")].set_index("factor")
    assert sorted(rows.index) == sorted(f"online_{c}" for c in SRC_FACTORS)
    for f, r in rows.iterrows():
        for col in ("description", "units", "frequency", "source_publisher", "citation", "release_rule"):
            assert isinstance(r[col], str) and len(r[col].strip()) > 5 or col == "frequency", (f, col)
        assert r["source_url"].startswith("https://"), f
        assert r["public_date_kind"] in ("actual", "rule"), f
        assert "draw_away" in r["description"], f
        if pd.isna(r["first_month"]):                     # the documented EMPTY column (NV)
            assert r["public_date_kind"] == "rule" and "no values" in r["release_rule"], f
        else:                                             # says the source dates are copied as-is
            assert "unchanged" in r["release_rule"], f


def test_catalog_first_last_month_and_missing_count_match_the_source():
    rows = CAT_DF.set_index("factor")
    src_ = pd.read_csv(SOURCE)
    src_["ym"] = src_["month"].str[:7]
    for c in SRC_FACTORS:
        r = rows.loc[f"online_{c}"]
        vals = src_.loc[src_[c].notna(), "ym"]
        assert int(r["n_missing"]) == int(src_[c].isna().sum()), c
        if len(vals):
            assert (r["first_month"], r["last_month"]) == (vals.min(), vals.max()), c
        else:
            assert pd.isna(r["first_month"]) and pd.isna(r["last_month"]), c


def test_catalog_factors_equal_library_value_columns():
    value_cols = [c for c in LIB_TXT.columns if c != "month" and not c.endswith("__public")]
    assert sorted(value_cols) == sorted(CAT_DF["factor"])
    assert len(CAT_DF) == 209 and CAT_DF["factor"].is_unique
    assert all(f"{c}__public" in LIB_TXT.columns for c in value_cols)


# ------------------------------------------------------------------ 5. nothing else changed
def test_old_391_columns_equal_a_fresh_rebuild_from_the_five_old_loaders(tmp_path):
    """Independent of any backup: re-assemble the pre-D16 library in memory (same steps as main(),
    no file written) and compare it as TEXT to the first 391 columns of the written file."""
    pieces = [p for p in (fl.load_lvcva(), fl.load_harry_reid(), fl.load_macau(),
                          fl.load_extras(), fl.load_market()) if len(p)]
    full = fl.assemble_library(pieces)       # same assembly as main() (incl. the FX-D6 partial-month trim)
    p = tmp_path / "old_rebuild.csv"
    full.to_csv(p, index=False)              # round-trip through CSV text, like main() does
    old = _read_text(p)
    assert list(old.columns) == list(LIB_TXT.columns[:391])
    assert old["month"].tolist() == LIB_TXT["month"].tolist()
    pd.testing.assert_frame_equal(old, LIB_TXT.iloc[:, :391])


def test_full_rebuild_with_all_six_loaders_reproduces_both_written_files(tmp_path):
    """Re-run main()'s assembly in memory (all six loaders, online last), write to tmp_path, and
    require BOTH written files to be text-identical: the build is reproducible and the files on
    disk are not stale. CATALOG_ROWS is a module-level list, so it is emptied first."""
    fl.CATALOG_ROWS.clear()
    pieces = [p for p in (fl.load_lvcva(), fl.load_harry_reid(), fl.load_macau(), fl.load_extras(),
                          fl.load_market(), fl.load_online_gambling()) if len(p)]
    full = fl.assemble_library(pieces)       # same assembly as main()
    full.to_csv(tmp_path / "m.csv", index=False)
    pd.testing.assert_frame_equal(_read_text(tmp_path / "m.csv"), LIB_TXT)
    fl.finalize_catalog(fl.CATALOG_ROWS, full).to_csv(tmp_path / "c.csv", index=False)
    pd.testing.assert_frame_equal(_read_text(tmp_path / "c.csv").reset_index(drop=True),
                                  _read_text(CAT).reset_index(drop=True))


@pytest.mark.skipif(not (BACKUP / "factors_monthly.csv").exists(), reason="builder backup not present")
def test_old_columns_and_catalog_rows_identical_to_pre_change_backup():
    old = _read_text(BACKUP / "factors_monthly.csv")
    assert old.shape == (142, 391)
    assert list(old.columns) == list(LIB_TXT.columns[:391])
    # Look-ahead audit fixes (job fix_data, 2026-10-03) changed PUBLIC DATES and dropped the partial
    # month 2026-10, so the comparison is now: every VALUE column of the 141 kept months is
    # identical (nothing but dates moved); the __public columns are checked by
    # tests/test_lookahead_data_fixes.py.
    value_cols = [c for c in old.columns if not c.endswith("__public")]
    assert old["month"].tolist()[:-1] == LIB_TXT["month"].tolist() and old["month"].iloc[-1] == "2026-10"
    pd.testing.assert_frame_equal(old.iloc[:-1][value_cols].reset_index(drop=True), LIB_TXT[value_cols])
    old_cat = _read_text(BACKUP / "factor_catalog.csv")
    new_cat = _read_text(CAT)
    assert list(old_cat.columns) == list(new_cat.columns)
    kept = new_cat[~new_cat["factor"].str.startswith("online_")].reset_index(drop=True)
    # last_month moves back from the dropped partial month; the airport rows are now "rule"
    same = [c for c in old_cat.columns if c not in ("last_month", "public_date_kind", "release_rule")]
    pd.testing.assert_frame_equal(old_cat.reset_index(drop=True)[same], kept[same])


def test_no_tmp_files_left_behind():
    assert not list(DATA.glob("*.tmp"))


# ------------------------------------------------------------------ 6. verifier round-1 additions
# (a) The loader's own guards really fire. Each test writes a SMALL edited copy of the source file
#     to tmp_path and points fl.ONLINE_CSV at it (monkeypatch restores it afterwards).
def _patched_source(tmp_path, monkeypatch, edit):
    df = pd.read_csv(SOURCE, dtype=str, keep_default_na=False)
    edit(df)
    p = tmp_path / "online_gambling_monthly.csv"
    df.to_csv(p, index=False)
    monkeypatch.setattr(fl, "ONLINE_CSV", p)
    monkeypatch.setattr(fl, "CATALOG_ROWS", [])           # don't pollute the module-level list


def test_loader_refuses_a_value_public_on_or_before_its_month_end(tmp_path, monkeypatch):
    def edit(df):
        i = df.index[df["nj_igaming_win"] != ""][0]
        df.loc[i, "nj_igaming_win__public"] = (pd.Period(df.loc[i, "month"][:7], "M").end_time
                                               .strftime("%Y-%m-%d"))   # = the month-end itself
    _patched_source(tmp_path, monkeypatch, edit)
    with pytest.raises(ValueError, match="on/before month-end"):
        fl.load_online_gambling()


def test_loader_refuses_a_value_with_no_public_date(tmp_path, monkeypatch):
    def edit(df):
        i = df.index[df["us_igaming_rev_q"] != ""][0]
        df.loc[i, "us_igaming_rev_q__public"] = ""
    _patched_source(tmp_path, monkeypatch, edit)
    with pytest.raises(ValueError, match="no date"):
        fl.load_online_gambling()


def test_loader_refuses_an_undescribed_new_column(tmp_path, monkeypatch):
    def edit(df):
        df["nj_mystery"] = ""
        df["nj_mystery__public"] = ""
    _patched_source(tmp_path, monkeypatch, edit)
    with pytest.raises(KeyError, match="nj_mystery"):
        fl.load_online_gambling()


def test_check_online_block_catches_a_changed_value_and_a_lost_date(tmp_path):
    lib = pd.read_csv(LIB)
    i = lib["online_us_online_share_q"].first_valid_index()
    bad = lib.copy()
    bad.loc[i, "online_us_online_share_q"] = bad.loc[i, "online_us_online_share_q"] * 1.01
    bad.to_csv(tmp_path / "v.csv", index=False)
    with pytest.raises(ValueError, match="values differ"):
        fl.check_online_block(tmp_path / "v.csv")
    bad = lib.copy()
    bad.loc[i, "online_us_online_share_q__public"] = np.nan
    bad.to_csv(tmp_path / "d.csv", index=False)
    with pytest.raises(ValueError, match="earlier than, or missing"):
        fl.check_online_block(tmp_path / "d.csv")


def test_failed_check_leaves_the_previous_file_untouched(tmp_path):
    """_write_csv_safely: if the check raises, the old file stays byte-identical and no .tmp remains."""
    final = tmp_path / "out.csv"
    final.write_text("old\n")
    def boom(_p):
        raise ValueError("check failed")
    with pytest.raises(ValueError):
        fl._write_csv_safely(pd.DataFrame({"a": [1]}), final, check=boom)
    assert final.read_text() == "old\n"
    assert not list(tmp_path.glob("*.tmp"))


# (b) Release-date structure of the source is carried over intact.
def test_nj_columns_share_one_public_date_per_month_and_nj_lag_is_one_month():
    nj = [c for c in SRC_FACTORS if c.startswith("nj_")]
    dates = LIB_TXT[[f"online_{c}__public" for c in nj]].replace("", np.nan)
    per_month = dates.apply(lambda r: r.dropna().nunique(), axis=1)
    assert (per_month <= 1).all(), "two NJ columns of one month carry different public dates"
    has = dates.notna().any(axis=1)
    pub = pd.to_datetime(dates[has].bfill(axis=1).iloc[:, 0])
    lag = pub.dt.to_period("M").astype("int64") - pd.PeriodIndex(LIB_TXT.loc[has, "month"], freq="M").astype("int64")
    assert (lag == 1).all()          # every NJ figure is released in the month after it covers


def test_aga_quarter_values_public_after_the_quarter_ends():
    for c in ("us_igaming_rev_q", "us_sports_betting_rev_q", "us_online_share_q"):
        v = LIB_TXT[LIB_TXT[f"online_{c}"] != ""]
        q_end = pd.PeriodIndex(v["month"], freq="M").asfreq("Q").end_time
        pub = pd.to_datetime(v[f"online_{c}__public"])
        assert (pub.to_numpy() > q_end.to_numpy()).all(), c   # not just after the MONTH, after the QUARTER
        # the 3 months of a quarter share one value and one public date
        g = v.assign(q=pd.PeriodIndex(v["month"], freq="M").asfreq("Q"))
        assert (g.groupby("q")[[f"online_{c}", f"online_{c}__public"]].nunique() == 1).all().all(), c


def test_catalog_public_date_kind_counts_and_schema():
    assert list(CAT_DF.columns) == ["factor", "description", "units", "frequency", "source_publisher",
                                    "source_url", "citation", "release_rule", "public_date_kind",
                                    "first_month", "last_month", "n_missing", "job"]   # unchanged 13-column schema
    online = CAT_DF[CAT_DF["factor"].str.startswith("online_")]
    assert online["public_date_kind"].value_counts().to_dict() == {"actual": 13, "rule": 1}
    assert CAT_DF["public_date_kind"].value_counts().to_dict() == {"actual": 17, "rule": 192}   # FX-D4: 38 airport rows moved from actual to rule
    aga = online[online["factor"].str.startswith("online_us_")]
    assert aga["release_rule"].str.contains("LOWER bound").all()      # creationDate caveat is stated
    nj = online[online["factor"].str.startswith("online_nj_")]
    # A fallback month is named in the rule exactly when that column HAS a value in that month
    # (e.g. online-only sports revenue starts in 2025, so it has no fallback months).
    src_ = SRC_TXT.set_index("ym")
    for _, r in nj.iterrows():
        c = r["factor"][len("online_"):]
        rule_months = [m for m in src_.index
                       if src_.loc[m, "nj_release_date_type"] == "rule" and src_.loc[m, c] != ""]
        named = "rule-based fallback" in r["release_rule"]
        assert named == bool(rule_months), c
        for m in rule_months:
            assert m in r["release_rule"], (c, m)
            fifteenth_next = ((pd.Period(m, "M") + 1).start_time + pd.Timedelta(days=14)).strftime("%Y-%m-%d")
            assert LIB_TXT.set_index("month").loc[m, r["factor"] + "__public"] == fifteenth_next, (c, m)


# (c) Only additions in the code: every function of the pre-change step0u is unchanged.
@pytest.mark.skipif(not (BACKUP / "step0u_factor_library.py").exists(), reason="builder backup not present")
def test_pre_existing_step0u_functions_are_unchanged_except_main():
    import ast
    def funcs(path):
        tree = ast.parse(Path(path).read_text(encoding="utf-8"))
        return {n.name: ast.dump(n) for n in tree.body if isinstance(n, ast.FunctionDef)}
    old = funcs(BACKUP / "step0u_factor_library.py")
    new = funcs(Path(fl.__file__))
    # FX-D2/FX-D4 (fix_data): load_harry_reid (creation date + 2 business days, kind "rule") and
    # load_market (ALFRED first-release floor) were changed on purpose.
    changed = [name for name in old
               if name not in ("main", "load_harry_reid", "load_market") and old[name] != new.get(name)]
    assert not changed, f"pre-existing functions changed: {changed}"
