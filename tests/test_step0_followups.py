"""
Tester (round 1) for job "step0_followups".

(A) Macro release dates: every macro factor's `__public` date in data/factors_monthly.csv must be
    on/after the TRUE first release of every observation that month's value is built from.
    "True first release" = first ALFRED vintage containing the observation (St. Louis Fed ALFRED,
    keyless endpoint https://alfred.stlouisfed.org/graph/alfredgraph.csv?id=CODE&vintage_date=D),
    cross-checked for two BEA rows against BEA's own release pages:
      - https://apps.bea.gov/newsreleases/national/pi/2015/pi0615.htm
        ("EMBARGOED UNTIL RELEASE AT 8:30 A.M. EDT, Monday, August 3, 2015")
      - https://www.bea.gov/news/2026/personal-income-and-outlays-december-2025
        (schedule table: "December 2025 | February 20, 2026")
    Convention (same as tests/test_step0_market_yf.py::test_release_lag_vs_alfred_first_release):
    BEA/BLS/DOL releases are 8:30 ET pre-open, so a public date is OK if the first NYSE session
    on/after it is on/after the true release date.
(B) Hold-luck investigation: reproducible, does not change the pre-registered definition, and
    model_data.csv's hold columns implement that definition.

Development sample only for any statistic (signal months <= 2024-12). Release-DATE checks on
2025+ rows are data-integrity checks on the factor table, not results.
Run:  python -m pytest tests/test_step0_followups.py -q
"""
import io
import json

import numpy as np
import pandas as pd
import pytest

from src.config import DATA, RESULTS

FM = pd.read_csv(DATA / "factors_monthly.csv")
MACRO_COL = {"DSPIC96": "mkt_real_disp_income", "PSAVERT": "mkt_personal_saving_rate",
             "UNRATE": "mkt_unemployment", "ICSA": "mkt_initial_claims"}


def _sessions():
    import pandas_market_calendars as mcal
    return pd.DatetimeIndex(mcal.get_calendar("NYSE").schedule("2014-12-01", "2027-03-31").index)


SESSIONS = _sessions()


def usable_session(d):
    """First NYSE session on/after date d (release is pre-open, so that session can use it)."""
    d = pd.Timestamp(d).normalize()
    return SESSIONS[np.searchsorted(SESSIONS.values, np.datetime64(d, "ns"))]


def public_of(code, month):
    r = FM[FM["month"] == month]
    assert len(r) == 1, month
    col = MACRO_COL[code]
    return r.iloc[0][col], pd.Timestamp(r.iloc[0][col + "__public"])


# ============================================================ (A1) cached full ALFRED scan
def _cached_first_release(code):
    p = DATA / "raw" / f"tester2_alfred_first_release_{code}.csv"
    if not p.exists():
        pytest.skip(f"{p.name} not present")
    fr = pd.read_csv(p, parse_dates=["date", "first_release"])
    fr = fr[fr["first_release"] > pd.Timestamp("2015-01-20")]  # left-censored scan start
    fr["month"] = fr["date"].dt.strftime("%Y-%m")
    return fr


@pytest.mark.parametrize("period", ["dev_<=2024-12", "holdout_2025+"])
@pytest.mark.parametrize("code", ["DSPIC96", "PSAVERT", "UNRATE"])
def test_monthly_macro_public_not_before_alfred_first_release(code, period):
    fr = _cached_first_release(code)
    col = MACRO_COL[code]
    j = FM[["month", col, col + "__public"]].merge(fr[["month", "first_release"]], on="month")
    j = j[j[col].notna()]
    j = j[j["month"] <= "2024-12"] if period.startswith("dev") else j[j["month"] >= "2025-01"]
    assert len(j) > 5
    usable = j[col + "__public"].map(usable_session)
    bad = j[usable.values < j["first_release"].values]
    assert bad.empty, f"{code} public date before true first release:\n{bad.to_string()}"


# ============================================================ (A2) live ALFRED spot checks
# (code, factor month, obs date inside that month, true first-release date). Each one is
# re-verified live: obs ABSENT in the vintage the day before, PRESENT on the release date.
SPOT = [
    ("DSPIC96", "2015-06", "2015-06-01", "2015-08-03"),   # BEA pi0615: Mon Aug 3 2015 8:30
    ("DSPIC96", "2018-12", "2018-12-01", "2019-03-01"),   # 2018-19 shutdown backlog
    ("DSPIC96", "2019-01", "2019-01-01", "2019-03-29"),
    ("PSAVERT", "2019-02", "2019-02-01", "2019-04-29"),
    ("UNRATE",  "2018-12", "2018-12-01", "2019-01-04"),
    ("UNRATE",  "2019-12", "2019-12-01", "2020-01-10"),
    ("ICSA",    "2018-12", "2018-12-29", "2019-01-03"),
    ("DSPIC96", "2025-12", "2025-12-01", "2026-02-20"),   # BEA schedule: Dec-2025 PI on Feb 20 2026
    ("PSAVERT", "2025-12", "2025-12-01", "2026-02-20"),
    ("ICSA",    "2025-09", "2025-09-27", "2025-11-20"),   # 2025 shutdown bulk catch-up
]


def _alfred_has(code, obs, vintages):
    import requests
    url = ("https://alfred.stlouisfed.org/graph/alfredgraph.csv?id=" + ",".join([code] * len(vintages))
           + "&vintage_date=" + ",".join(vintages))
    try:
        r = requests.get(url, timeout=90)
        r.raise_for_status()
    except Exception as e:  # offline -> skip, not fail
        pytest.skip(f"ALFRED unreachable: {e}")
    df = pd.read_csv(io.StringIO(r.text), na_values=".")
    row = df[df["observation_date"] == obs]
    if row.empty:
        return [False] * len(vintages)
    return [pd.notna(v) for v in row.iloc[0, 1:].tolist()]


@pytest.mark.parametrize("code,month,obs,release", SPOT)
def test_live_alfred_spot_check(code, month, obs, release):
    rel = pd.Timestamp(release)
    before = (rel - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    has_before, has_on = _alfred_has(code, obs, [before, release])
    assert not has_before and has_on, f"{code} {obs}: first release is not {release} per ALFRED"
    val, pub = public_of(code, month)
    assert pd.notna(val)
    assert usable_session(pub) >= rel, (f"{code} month {month}: factors_monthly __public {pub.date()} "
                                         f"(usable {usable_session(pub).date()}) < true release {release}")


# ============================================================ (A3) internal consistency
def test_shutdown_overrides_never_earlier_than_rule_date():
    from src import step0u_factor_library as fl
    md = pd.read_csv(DATA / "macro_daily.csv", parse_dates=["date", "known_date_assumed"])
    for (name, month), d in fl.SHUTDOWN_RELEASE_OVERRIDE.items():
        rows = md[(md["series_name"] == name) & (md["date"].dt.strftime("%Y-%m") == month)]
        if len(rows):
            assert pd.Timestamp(d) >= rows["known_date_assumed"].max(), (name, month, d)


def test_shutdown_windows_cover_2019_backlog():
    from src import step0f_market_data as mk
    for code in ("DSPIC96", "PSAVERT"):
        f = mk.shutdown_flag_for(code, pd.to_datetime(["2018-12-01", "2019-01-01", "2019-02-01",
                                                        "2019-03-01"]))
        assert list(f) == [1, 1, 1, 0], (code, list(f))


def test_factors_monthly_matches_fresh_in_memory_rebuild():
    """Re-assemble factors_monthly from current upstream files (no write) and compare: catches a
    stale factors_monthly.csv that did not pick up the corrected __public dates."""
    from src import step0u_factor_library as fl
    full = fl.assemble_library([fl.load_lvcva(), fl.load_harry_reid(), fl.load_macau(),
                                fl.load_extras(), fl.load_market(), fl.load_online_gambling()])
    full = full.reset_index(drop=True)
    assert list(full.columns) == list(FM.columns)
    assert full["month"].tolist() == FM["month"].tolist()
    for c in [c for c in FM.columns if c.startswith("mkt_")]:
        a, b = full[c], FM[c]
        if c.endswith("__public"):
            a, b = pd.to_datetime(a), pd.to_datetime(b)
            assert ((a == b) | (a.isna() & b.isna())).all(), c
        else:
            assert np.allclose(a.astype(float), b.astype(float), equal_nan=True, rtol=1e-9), c


def test_macro_daily_and_monthly_same_run():
    """market_macro_monthly macro columns must be the monthly mean of macro_daily values."""
    md = pd.read_csv(DATA / "macro_daily.csv", parse_dates=["date"])
    mm = pd.read_csv(DATA / "market_macro_monthly.csv").set_index("month")
    for name in ("real_disp_income", "unemployment", "initial_claims"):
        s = md[md["series_name"] == name].set_index("date")["value"]
        m = s.groupby(s.index.strftime("%Y-%m")).mean()
        common = m.index.intersection(mm.index)
        assert np.allclose(m.loc[common], mm.loc[common, name], equal_nan=True), name


# ============================================================ (B) hold-luck investigation
MD = pd.read_csv(DATA / "model_data.csv")
MD = MD[MD["month"] <= "2024-12"].reset_index(drop=True)  # development sample only


def test_preregistered_exp_hold_definition_unchanged():
    exp = MD["bacc_hold"].shift(1).rolling(12, min_periods=12).mean()
    assert np.allclose(exp, MD["exp_bacc_hold"], equal_nan=True, atol=1e-12)
    assert np.allclose(MD["bacc_hold"] - exp, MD["hold_luck"], equal_nan=True, atol=1e-12)
    assert np.allclose(MD["bacc_win"] / MD["bacc_handle"], MD["bacc_hold"], equal_nan=True, atol=1e-12)
    assert MD["month"].is_unique and MD["month"].is_monotonic_increasing


def test_primary_std_reproduces_3_46_on_80_months():
    hl = (MD["hold_luck"] * 100)[MD["covid_flag"] == 0].dropna()
    assert len(hl) == 80
    assert abs(hl.std() - 3.4604) < 5e-4
    fr = pd.read_csv(RESULTS / "tables" / "findings_reproduction.csv")
    row = fr[(fr["signal"] == "hold_luck") & (fr["window"] == "full_available_through_dev_end")].iloc[0]
    assert abs(row["our_value"] - hl.std()) < 5e-4 and int(row["n"]) == 80


def test_investigation_grid_reproducible_without_logging(monkeypatch):
    from src import step0w_hold_luck_investigation as hl
    monkeypatch.setattr(hl, "HAVE_RUNLOG", False)  # do not append duplicate rows to runs.csv
    grid = hl.run_grid(hl.load_inputs())
    saved = pd.read_csv(RESULTS / "tables" / "hold_luck_investigation.csv")
    m = grid.merge(saved, on="variant", suffixes=("", "_saved"))
    assert len(m) == len(saved) == 17
    assert np.allclose(m["std_pct_points"], m["std_pct_points_saved"], atol=1e-4)
    assert (m["n"] == m["n_saved"]).all()
    prim = saved[saved["is_primary_spec"] == True]
    assert len(prim) == 1 and abs(prim.iloc[0]["std_pct_points"] - 3.4604) < 1e-4
    # stated conclusion: nothing within 0.05 of 4.3
    assert (saved["abs_diff_from_owner"] > 0.05).all()


def test_investigation_does_not_write_inputs():
    src = (DATA.parent / "src" / "step0w_hold_luck_investigation.py").read_text(encoding="utf-8")
    assert "model_data.csv\").to_csv" not in src and "DATA /" not in src.split("def main")[1]


def test_investigation_dev_sample_only():
    from src import step0w_hold_luck_investigation as hl
    df = hl.load_inputs()
    assert df["month"].max() <= "2024-12"


def test_runs_csv_has_investigation_rows():
    r = pd.read_csv(RESULTS / "runs.csv")
    s = r[(r["step"] == "step0_followups") & (r["sleeve"] == "hold_luck_investigation")]
    assert len(s) >= 16
    assert s["primary"].astype(str).str.lower().eq("true").sum() >= 1
    for p in s["params_json"]:
        json.loads(p)


def test_markdown_report_exists_and_states_definition_unchanged():
    t = (RESULTS / "hold_luck_investigation.md").read_text(encoding="utf-8")
    assert "3.4604" in t and "NOT changed" in t



# =====================================================================================
# ROUND-2 TESTER additions (job "step0_followups")
# Independent sources fetched by the round-2 tester (2026-10-03):
#   BLS Employment Situation archive  https://www.bls.gov/bls/news-release/empsit.htm
#     (Jun-2015 -> 2015-07-02, Dec-2018 -> 2019-01-04, Dec-2019 -> 2020-01-10,
#      Sep-2025 -> 2025-11-20, Oct-2025 "Not published", Nov-2025 -> 2025-12-16)
#   BEA release pages (embargo lines quoted):
#     https://bea.gov/news/2019/personal-income-and-outlays-december-2018-personal-income-january-2019
#       "8:30 A.M. EST, FRIDAY, MARCH 1, 2019" -- "Real DPI is unavailable for January"
#     https://www.bea.gov/news/2019/personal-income-and-outlays-march-2019
#       "8:30 A.M. EDT, MONDAY, APRIL 29, 2019" (February AND March 2019 combined)
#     https://www.bea.gov/news/2025/personal-income-and-outlays-september-2025
#       "10:00 a.m. EST, Friday, December 5, 2025"   <- AFTER the 9:30 NYSE open
#     https://www.bea.gov/news/2026/personal-income-and-outlays-october-and-november-2025
#       "10:00 a.m. EST, Thursday, January 22, 2026" <- AFTER the 9:30 NYSE open
#     https://www.bea.gov/news/2026/personal-income-and-outlays-december-2025
#       "8:30 a.m. EST, Friday, February 20, 2026"
#   UMich final readings (released 10:00 ET, i.e. AFTER the NYSE open):
#     Jul-2019 final 98.4 -> Fri 2019-08-02 (CNBC article JSON-LD datePublished
#       2019-08-02T14:01:58Z, https://www.cnbc.com/2019/08/02/us-consumer-sentiment-july-2019-final.html;
#       ALFRED first vintage 2019-08-02)
#     Jan-2024 final 79.0 -> Fri 2024-02-02 (Bloomberg 2024-02-02 "US Consumer Sentiment Increases
#       Sharply at Start of 2024"; ALFRED first vintage 2024-02-02)
#     Other first-Friday-of-t+1 finals: ALFRED first vintage == UMich date (data/raw/
#       tester2_alfred_first_release_UMCSENT.csv; ALFRED matches UMich on the two press-confirmed
#       cases above; the known exception is Mar-2018, which FRED ingested late).
# =====================================================================================
AGENCY_RELEASES = [
    # (code, factor month, release date, release clock ET)
    ("UNRATE", "2015-06", "2015-07-02", "08:30"),
    ("UNRATE", "2018-12", "2019-01-04", "08:30"),
    ("UNRATE", "2019-12", "2020-01-10", "08:30"),
    ("UNRATE", "2025-09", "2025-11-20", "08:30"),
    ("UNRATE", "2025-11", "2025-12-16", "08:30"),
    ("DSPIC96", "2018-12", "2019-03-01", "08:30"),
    ("DSPIC96", "2019-02", "2019-04-29", "08:30"),
    ("DSPIC96", "2019-03", "2019-04-29", "08:30"),
    ("PSAVERT", "2019-02", "2019-04-29", "08:30"),
    ("DSPIC96", "2025-12", "2026-02-20", "08:30"),
    ("PSAVERT", "2025-12", "2026-02-20", "08:30"),
]


@pytest.mark.parametrize("code,month,release,clock", AGENCY_RELEASES)
def test_r2_agency_release_page_spot_checks(code, month, release, clock):
    """8:30 ET pre-open releases: the first session on/after __public must be >= release date."""
    val, pub = public_of(code, month)
    assert pd.notna(val)
    assert usable_session(pub) >= pd.Timestamp(release), (code, month, pub.date(), release)


def test_r2_unrate_oct2025_not_published_has_no_value():
    val, _ = public_of("UNRATE", "2025-10")
    assert pd.isna(val)  # BLS: "Not published because of 2025 lapse in federal appropriations"


def test_r2_dspic96_jan2019_not_before_real_dpi_release():
    # The Mar-1-2019 release carried only NOMINAL Jan-2019 income; real DPI (DSPIC96) came 2019-03-29.
    _, pub = public_of("DSPIC96", "2019-01")
    assert pub >= pd.Timestamp("2019-03-29")


# ---- UMCSENT (consumer_sentiment): UMich final reading, 10:00 ET (after the open) ----
MACRO_COL["UMCSENT"] = "mkt_consumer_sentiment"
UMICH_FINAL_AFTER_MONTH_END = [
    # (month, UMich final release date) -- dev sample unless noted
    ("2016-03", "2016-04-01"), ("2017-08", "2017-09-01"), ("2019-01", "2019-02-01"),
    ("2019-07", "2019-08-02"), ("2024-01", "2024-02-02"),
    ("2025-07", "2025-08-01"),  # holdout, date-integrity only
]


@pytest.mark.parametrize("month,release", UMICH_FINAL_AFTER_MONTH_END)
def test_r2_umcsent_public_not_before_umich_final_date(month, release):
    """BLOCKING if it fails: factor becomes 'known' on a calendar day BEFORE UMich published it."""
    _, pub = public_of("UMCSENT", month)
    assert pub >= pd.Timestamp(release), (f"consumer_sentiment {month}: __public {pub.date()} < "
                                          f"UMich final release {release}")


@pytest.mark.xfail(strict=False, reason="non-blocking: same-day 10:00 ET release -> __public == release "
                   "date lets a decision at that day's 09:30 open see it; a lag of >=33d would fix it")
@pytest.mark.parametrize("month,release", UMICH_FINAL_AFTER_MONTH_END)
def test_r2_umcsent_public_strictly_after_10am_release_day(month, release):
    _, pub = public_of("UMCSENT", month)
    assert pub > pd.Timestamp(release)


@pytest.mark.xfail(strict=False, reason="non-blocking (holdout rows): BEA 2025-12-05 and 2026-01-22 "
                   "releases were 10:00 ET, after the open; __public equals the release date")
@pytest.mark.parametrize("code,month,release", [
    ("DSPIC96", "2025-09", "2025-12-05"), ("PSAVERT", "2025-09", "2025-12-05"),
    ("DSPIC96", "2025-10", "2026-01-22"), ("DSPIC96", "2025-11", "2026-01-22"),
])
def test_r2_bea_10am_releases_strictly_after_release_day(code, month, release):
    _, pub = public_of(code, month)
    assert pub > pd.Timestamp(release)


def test_r2_umcsent_lag_covers_alfred_first_release_lags():
    """Every 2015+ UMCSENT obs (except Mar-2018, a FRED-ingestion outlier) was on FRED within 32
    days; UMich finals can fall on the first Friday of t+1. The constant lag must cover that."""
    p = DATA / "raw" / "tester2_alfred_first_release_UMCSENT.csv"
    if not p.exists():
        pytest.skip("cached UMCSENT scan missing")
    fr = pd.read_csv(p, parse_dates=["date", "first_release"])
    fr = fr[(fr["date"] >= "2015-01-01") & (fr["date"] != "2018-03-01")]
    md = pd.read_csv(DATA / "macro_daily.csv")
    lag = int(md.loc[md["series_code"] == "UMCSENT", "release_lag_days_assumed"].iloc[0])
    worst = int((fr["first_release"] - fr["date"]).dt.days.max())
    assert lag >= worst, f"UMCSENT lag {lag}d < worst observed first-release lag {worst}d"


# ---- live ALFRED: every obs of each month present in the vintage at usable_session(__public) ----
ALFRED_GLITCHES = {("ICSA", "2019-06-08")}  # present in the 2019-06-13 vintage, missing from the
                                            # 2019-07-05 vintage only (an ALFRED data glitch)


def _alfred_vintages(code, vints):
    import requests
    out = {}
    for i in range(0, len(vints), 12):
        ch = vints[i:i + 12]
        url = ("https://alfred.stlouisfed.org/graph/alfredgraph.csv?id=" + ",".join([code] * len(ch))
               + "&vintage_date=" + ",".join(d.strftime("%Y-%m-%d") for d in ch))
        try:
            r = requests.get(url, timeout=90)
            r.raise_for_status()
        except Exception as e:
            pytest.skip(f"ALFRED unreachable: {e}")
        df = pd.read_csv(io.StringIO(r.text), na_values=".")
        df["observation_date"] = pd.to_datetime(df["observation_date"])
        df = df.set_index("observation_date")
        df.columns = ch
        for v in ch:
            out[v] = set(df.index[df[v].notna()])
    return out


@pytest.mark.parametrize("code", ["DSPIC96", "PSAVERT", "UNRATE", "ICSA"])
def test_r2_live_alfred_every_month_present_at_public_session(code):
    col = MACRO_COL[code]
    f = FM[FM[col].notna()][["month", col + "__public"]].copy()
    f["vint"] = f[col + "__public"].map(usable_session)
    vints = sorted(set(f["vint"]))
    pres = _alfred_vintages(code, vints)
    allobs = pres[vints[-1]]
    bad = []
    for _, r in f.iterrows():
        m0 = pd.Timestamp(r["month"] + "-01")
        m1 = m0 + pd.offsets.MonthEnd(0)
        for o in allobs:
            if (m0 <= o <= m1 and o not in pres[r["vint"]]
                    and (code, o.strftime("%Y-%m-%d")) not in ALFRED_GLITCHES):
                bad.append((r["month"], o.date(), r["vint"].date()))
    assert not bad, f"{code}: obs not yet on ALFRED at the public session: {bad[:10]}"


# ---- factors_monthly consistency with the override table ----
def test_r2_override_rows_equal_max_rule_in_factor_table():
    from src import step0u_factor_library as fl
    md = pd.read_csv(DATA / "macro_daily.csv", parse_dates=["date", "known_date_assumed"])
    for (name, month), d in fl.SHUTDOWN_RELEASE_OVERRIDE.items():
        r = FM[FM["month"] == month]
        if r.empty:
            continue
        pub = pd.Timestamp(r.iloc[0][f"mkt_{name}__public"])
        rows = md[(md["series_name"] == name) & (md["date"].dt.strftime("%Y-%m") == month)]
        me = pd.Timestamp(month + "-01") + pd.offsets.MonthEnd(0)
        expect = max(pd.Timestamp(d), rows["known_date_assumed"].max(), me)
        assert pub == expect, (name, month, pub, expect)


def test_r2_macro_public_never_before_month_end():
    keys = ("real_disp", "saving", "unemploy", "claims", "sentiment", "gas_price", "t10y2y",
            "hy_oas", "vix_fred", "wti")
    me = pd.to_datetime(FM["month"] + "-01") + pd.offsets.MonthEnd(0)
    for c in [c for c in FM.columns if c.startswith("mkt_") and c.endswith("__public")]:
        if any(k in c for k in keys):
            pub = pd.to_datetime(FM[c])
            assert (pub.isna() | (pub >= me)).all(), c


# ---- (B) hold-luck addendum independently reproduced ----
def test_r2_swing_addendum_numbers_reproduce_independently():
    hold = MD["bacc_hold"] * 100
    hl = MD["hold_luck"] * 100
    m = (MD["covid_flag"] == 0) & hl.notna()
    yoy = (hold - hold.shift(12))[m].dropna()
    mom = hold.diff()[m].dropna()
    hlm = hl.diff()[m].dropna()
    luck = MD.loc[m, "luck_dollars_k"]
    t = (RESULTS / "hold_luck_investigation.md").read_text(encoding="utf-8")
    for v in (f"{yoy.std():.4f}", f"{round(mom.std(), 4)}", f"{hlm.std():.4f}"):
        assert v in t, v
    assert f"{luck.std():,.1f}" in t
    assert len(yoy) == 80 and len(hlm) == 79
    # luck_dollars_k is hold_luck x bacc_handle (units $K) -- no hidden redefinition
    assert np.allclose(MD["luck_dollars_k"], MD["hold_luck"] * MD["bacc_handle"], equal_nan=True)



# =====================================================================================
# ROUND-3 TESTER additions (job "step0_followups"), 2026-10-03.
# Own live fetches (independent of the round-1/2 SPOT lists and of the builder's cached scans):
#   ALFRED keyless vintage endpoint https://alfred.stlouisfed.org/graph/alfredgraph.csv
#     (obs ABSENT in vintage release-1, PRESENT in vintage release) -- 8 new observations below.
#   BLS Employment Situation archive https://www.bls.gov/bls/news-release/empsit.htm
#     "December 2016 Employment Situation" -> empsit_01062017.htm (2017-01-06)
#     "December 2024 Employment Situation" -> empsit_01102025.htm (2025-01-10)
#   BEA https://www.bea.gov/news/2017/personal-income-and-outlays-november-2017
#     "EMBARGOED UNTIL RELEASE AT 8:30 A.M. EST, Friday, December 22, 2017"
#   EIA https://www.eia.gov/petroleum/gasdiesel/schedule.php (CURRENT schedule): "published around
#     10:00 a.m. Tuesday eastern time, except on government holidays, when the data are released on
#     Wednesday". ALFRED shows GASREGW Monday obs first on the SAME Monday for 2015..2024 (probed
#     2015-03-30 ... 2024-12-30) and on Tuesday only from 2025 (2025-06-30 -> 2025-07-01,
#     2026-03-30 -> 2026-03-31): the Tuesday schedule affects holdout rows only.
#   UMich Mar-2018 final (101.4): CNBC 2018-03-29
#     https://www.cnbc.com/2018/03/29/march-consumer-sentiment.html
#     (ALFRED did not carry it until after 2018-04-19 -- FRED ingestion lag, not the real release).
# =====================================================================================
R3_SPOT = [
    # (FRED code, factor month, obs date, true first-release date, release clock ET)
    ("UNRATE",  "2016-12", "2016-12-01", "2017-01-06", "08:30"),   # BLS archive
    ("UNRATE",  "2024-12", "2024-12-01", "2025-01-10", "08:30"),   # BLS archive (holiday-delayed)
    ("DSPIC96", "2017-11", "2017-11-01", "2017-12-22", "08:30"),   # BEA embargo line
    ("PSAVERT", "2024-11", "2024-11-01", "2024-12-20", "08:30"),
    ("DSPIC96", "2019-03", "2019-03-01", "2019-04-29", "08:30"),   # 2019 backlog (Feb+Mar combined)
    ("UMCSENT", "2016-12", "2016-12-01", "2016-12-23", "10:00"),
    ("ICSA",    "2016-12", "2016-12-31", "2017-01-05", "08:30"),
    ("GASREGW", "2016-05", "2016-05-30", "2016-05-31", "17:00"),   # Memorial Day -> Tuesday release
]
MACRO_COL["GASREGW"] = "mkt_gas_price"
MACRO_COL["DCOILWTICO"] = "mkt_wti_spot"


@pytest.mark.parametrize("code,month,obs,release,clock", R3_SPOT)
def test_r3_live_alfred_spot_checks(code, month, obs, release, clock):
    rel = pd.Timestamp(release)
    before = (rel - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    has_before, has_on = _alfred_has(code, obs, [before, release])
    assert not has_before and has_on, f"{code} {obs}: ALFRED first release is not {release}"
    val, pub = public_of(code, month)
    assert pd.notna(val)
    if clock <= "09:30":   # pre-open release: first session on/after __public must be >= release
        assert usable_session(pub) >= rel, (code, month, pub.date(), release)
    else:                  # after-open release: at minimum never a calendar day before it
        assert pub >= rel, (code, month, pub.date(), release)


def test_r3_umcsent_mar2018_after_umich_release():
    _, pub = public_of("UMCSENT", "2018-03")
    assert pub > pd.Timestamp("2018-03-29")  # CNBC 2018-03-29 final 101.4


def test_r3_macro_daily_known_date_is_date_plus_constant_lag():
    """macro_daily.csv must be the output of the CURRENT step0f FRED_SERIES table (no stale rerun)."""
    from src import step0f_market_data as mk
    md = pd.read_csv(DATA / "macro_daily.csv", parse_dates=["date", "known_date_assumed"])
    for code, (name, freq, lag, _note) in mk.FRED_SERIES.items():
        s = md[md["series_code"] == code]
        assert len(s), code
        assert (s["series_name"] == name).all() and (s["release_lag_days_assumed"] == lag).all(), code
        assert (s["known_date_assumed"] == s["date"] + pd.Timedelta(days=lag)).all(), code
    assert mk.FRED_SERIES["UMCSENT"][2] >= 33


def test_r3_build_order_is_consistent():
    """factors_monthly must have been rebuilt after macro_daily, which must post-date the step0f edit."""
    import os
    root = DATA.parent
    t = lambda p: os.path.getmtime(root / p)
    assert t("data/macro_daily.csv") >= t("src/step0f_market_data.py")
    assert t("data/factors_monthly.csv") >= t("data/macro_daily.csv")
    assert t("data/factors_monthly.csv") >= t("src/step0u_factor_library.py")


def _alfred_last_obs_status(code):
    """For each factor month: ALFRED status of that month's LAST contributing obs at vintages
    __public-1 ('before') and __public ('same_day'), else 'after'."""
    col = MACRO_COL[code]
    md = pd.read_csv(DATA / "macro_daily.csv", parse_dates=["date"])
    s = md[md["series_code"] == code]
    last = s.groupby(s["date"].dt.strftime("%Y-%m"))["date"].max()
    f = FM[FM[col].notna()][["month", col + "__public"]].copy()
    f = f[f["month"].isin(last.index)]
    f["obs"] = f["month"].map(last)
    f["pub"] = pd.to_datetime(f[col + "__public"])
    f = f[f["pub"] < pd.Timestamp.today().normalize()]  # future vintages do not exist yet
    vints = sorted(set(f["pub"]) | set(f["pub"] - pd.Timedelta(days=1)))
    pres = _alfred_vintages(code, vints)
    f["status"] = [("before" if o in pres[p - pd.Timedelta(days=1)] else "same_day" if o in pres[p] else "after")
                   for o, p in zip(f["obs"], f["pub"])]
    return f


def test_r3_live_alfred_gasregw_never_after_public():
    f = _alfred_last_obs_status("GASREGW")
    bad = f[f["status"] == "after"]
    assert bad.empty, f"gas_price __public before EIA/ALFRED first release:\n{bad.to_string()}"


@pytest.mark.xfail(strict=False, reason="non-blocking: dev month 2016-05 (Memorial Day 2016-05-30 obs, "
                   "EIA released Tue 2016-05-31) has __public == release day; plus COVID 2021-05/2022-05 "
                   "and 2025+ Tuesday-10am holdout rows. A GASREGW lag of 2-3 days would make it strict.")
def test_r3_live_alfred_gasregw_strictly_before_public():
    f = _alfred_last_obs_status("GASREGW")
    assert (f["status"] == "before").all(), f[f["status"] != "before"].to_string()


def test_r3_live_alfred_umcsent_dev_strictly_before_public():
    f = _alfred_last_obs_status("UMCSENT")
    f = f[(f["month"] <= "2024-12") & (f["month"] != "2018-03")]  # 2018-03: FRED late ingest, see above
    assert (f["status"] == "before").all(), f[f["status"] != "before"].to_string()


def test_r3_live_alfred_wti_late_months_are_only_the_known_ones():
    """WTI spot (EIA via FRED) is a market-visible price; step0f documents a residual tail beyond its
    14-day lag. Pin the set of dev months where the month's last obs reached ALFRED after __public so
    any NEW case is caught. 2019-11: 2019-11-29 (Black Friday) was first published as missing,
    later filled with 2019-11-27's 58.12; 2023-10: one day late; 2024-05: 2024-05-31 obs absent
    from ALFRED through at least 2024-06-21 (documented in step0f FRED_SERIES note)."""
    f = _alfred_last_obs_status("DCOILWTICO")
    late = set(f.loc[(f["status"] == "after") & (f["month"] <= "2024-12"), "month"])
    assert late <= {"2019-11", "2023-10", "2024-05"}, sorted(late)


# ---- (B) independent recomputation (no import of the builder's investigation module) ----
SG = pd.read_csv(DATA / "strip_gaming_monthly.csv")


def _indep_std(hold, covid, exclude_window, incl_t, all_months):
    if exclude_window:
        base = hold.where(covid == 0).dropna()
        exp = (base if incl_t else base.shift(1)).rolling(12, min_periods=12).mean().reindex(hold.index)
    else:
        exp = (hold if incl_t else hold.shift(1)).rolling(12, min_periods=12).mean()
    hl = (hold - exp) * 100
    v = (hl if all_months else hl[covid == 0]).dropna()
    return round(v.std(), 4), len(v)


def test_r3_model_data_hold_matches_strip_source_dev():
    j = MD[["month", "bacc_hold", "bacc_win", "bacc_handle"]].merge(SG, on="month", suffixes=("", "_sg"))
    assert len(j) == len(MD)
    for c in ("bacc_hold", "bacc_win", "bacc_handle"):
        assert np.allclose(j[c], j[c + "_sg"], equal_nan=True, rtol=1e-12), c


@pytest.mark.parametrize("hold_name", ["combined_bacc_plus_minibacc", "baccarat_only"])
def test_r3_grid_rows_reproduce_independently(hold_name):
    j = MD[["month", "bacc_hold", "covid_flag"]].merge(SG[["month", "bacc_only_hold"]], on="month", how="left")
    hold = j["bacc_hold"] if hold_name.startswith("combined") else j["bacc_only_hold"]
    saved = pd.read_csv(RESULTS / "tables" / "hold_luck_investigation.csv")
    for ex in (False, True):
        for it in (False, True):
            for am in (False, True):
                v = (f"hold={hold_name}|window_covid={'exclude' if ex else 'include'}|"
                     f"window_t={'incl_t' if it else 'prior_only'}|std_sample={'all_months' if am else 'non_covid'}")
                row = saved[saved["variant"] == v]
                assert len(row) == 1, v
                sd, n = _indep_std(hold, j["covid_flag"], ex, it, am)
                assert abs(row.iloc[0]["std_pct_points"] - sd) < 1e-4 and int(row.iloc[0]["n"]) == n, (v, sd, n)


def test_r3_no_variant_reaches_owner_value_and_primary_is_unchanged():
    saved = pd.read_csv(RESULTS / "tables" / "hold_luck_investigation.csv")
    assert saved["std_pct_points"].max() < 4.3 - 0.4
    prim = saved[saved["is_primary_spec"] == True].iloc[0]
    assert prim["window_alignment"] == "prior12_excl_t_PREREGISTERED"
    assert prim["window_covid_handling"] == "include_covid"
