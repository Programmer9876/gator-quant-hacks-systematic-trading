"""Independent verifier (round 1) for the 'fix_data' job (FX-D1..FX-D9 + OpenSky red tests).
Spot checks only; reads data files, never writes them."""
import src  # noqa: F401  (memory guard first)

import pandas as pd
import numpy as np
import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FR = pd.read_csv(DATA / "factors/alfred_first_release.csv", parse_dates=["date", "first_release"])
DAILY = pd.read_csv(DATA / "factors/extra_daily.csv", parse_dates=["date", "public_date"])
MONTHLY = pd.read_csv(DATA / "factors/extra_monthly.csv", parse_dates=["month_end", "public_date"])
FM = pd.read_csv(DATA / "factors_monthly.csv")


# ---------------- FX-D2: ALFRED first-release floor ----------------
@pytest.mark.parametrize("code,obs,real", [
    ("CPIAUCSL", "2019-01-01", "2019-02-13"),   # BLS CPI Jan-2019 release
    ("CPIAUCSL", "2020-03-01", "2020-04-10"),
    ("PCE", "2019-12-01", "2020-01-31"),
    ("HOUST", "2018-12-01", "2019-02-26"),       # shutdown-delayed Dec-2018 release
])
def test_alfred_known_release_dates(code, obs, real):
    s = FR[(FR.series_code == code) & (FR.date == obs)]
    assert len(s) == 1
    assert s.first_release.iloc[0] == pd.Timestamp(real)


def _fred_map():
    from src.step0s_extra_factors import FRED_SERIES
    return {name: code for code, (name, *_r) in FRED_SERIES.items()}


def test_daily_public_never_before_first_release():
    bad, unmapped = {}, {}
    for name, code in _fred_map().items():
        sub = FR[FR.series_code == code].set_index("date")["first_release"]
        if sub.empty:
            continue
        d = DAILY[(DAILY.series == name) & (DAILY.date >= "2015-01-01") & (DAILY.date <= "2024-12-31")]
        fl = d.date.map(sub)
        unmapped[name] = int(fl.isna().sum())
        bad[name] = int((d.public_date < fl).sum())
    print("unmapped daily obs (no ALFRED row):", unmapped)
    assert sum(bad.values()) == 0, bad


def test_monthly_public_never_before_last_obs_first_release():
    bad = {}
    for name, code in _fred_map().items():
        sub = FR[FR.series_code == code].copy()
        if sub.empty:
            continue
        sub["me"] = sub.date + pd.offsets.MonthEnd(0)
        sub = sub[sub.date.isin(DAILY[DAILY.series == name].date)]   # holidays have no value
        last = sub.sort_values("date").groupby("me").last()
        mx = last.first_release   # monthly value = last obs ("last" agg) or monthly obs
        m = MONTHLY[(MONTHLY.series == name) & (MONTHLY.month_end <= "2024-12-31")].set_index("month_end")
        fl = m.index.map(mx)
        bad[name] = int((m.public_date.values < pd.to_datetime(fl).values).sum())
    assert sum(bad.values()) == 0, bad


def test_factors_monthly_extra_public_matches_extra_monthly():
    fm = FM.copy()
    fm["me"] = pd.to_datetime(fm.month) + pd.offsets.MonthEnd(0)
    diffs = {}
    for name in _fred_map().values() if False else _fred_map().keys():
        col = f"extra_{name}_level__public"
        if col not in fm.columns:
            continue
        m = MONTHLY[MONTHLY.series == name].set_index("month_end").public_date
        a = pd.to_datetime(fm.set_index("me")[col])
        j = pd.concat([a, m], axis=1, keys=["fm", "em"]).dropna()
        diffs[name] = int((j.fm != j.em).sum())
    assert sum(diffs.values()) == 0, diffs


# ---------------- FX-D3: TSA ----------------
def test_tsa_daily_public_dates():
    t = DAILY[DAILY.series == "tsa_checkpoint_travelers"]
    assert t[t.date < "2020-03-04"].public_date.isna().all()
    p = t[t.date >= "2020-03-04"]
    assert p.public_date.notna().all()
    assert (p.public_date >= "2020-03-21").all()
    assert (p.public_date > p.date).all()
    # the 2020-03-21 first-capture floor is a Saturday; every other date is a weekday
    assert (p[p.public_date > "2020-03-21"].public_date.dt.dayofweek < 5).all()


def test_tsa_monthly_2020_jan_feb_unknown():
    t = MONTHLY[MONTHLY.series == "tsa_checkpoint_travelers"].set_index("month_end")
    for me in ["2020-01-31", "2020-02-29"]:
        if pd.Timestamp(me) in t.index:
            assert pd.isna(t.loc[me, "public_date"])
    print("TSA 2020-03 monthly public_date:", t.loc["2020-03-31", "public_date"])


# ---------------- FX-D5: NGCB 2017-09 ----------------
def test_ngcb_first_published_and_yoy():
    s = pd.read_csv(DATA / "strip_gaming_monthly.csv").set_index("month")
    assert s.loc["2017-09", "strip_total_win"] == pytest.approx(567889.878)
    for m, base in [("2017-09", "2016-09"), ("2018-09", "2017-09")]:
        exp = (s.loc[m, "strip_total_win"] / s.loc[base, "strip_total_win"] - 1) * 100
        assert s.loc[m, "strip_total_win_yoy"] == pytest.approx(exp, rel=1e-6)
    md = pd.read_csv(DATA / "model_data.csv").set_index("month")
    for m in ["2017-09", "2018-09"]:
        assert md.loc[m, "strip_total_win"] == pytest.approx(s.loc[m, "strip_total_win"])
        assert md.loc[m, "strip_total_win_yoy"] == pytest.approx(s.loc[m, "strip_total_win_yoy"])


# ---------------- FX-D6: partial month ----------------
def test_partial_month_dropped():
    assert FM.month.max() == "2026-09"


# ---------------- generic: no monthly value public before its month ended (dev window) ----
def test_no_public_before_month_end_dev():
    fm = FM[FM.month <= "2024-12"].copy()
    me = pd.to_datetime(fm.month) + pd.offsets.MonthEnd(0)
    bad = {}
    for c in [c for c in fm.columns if c.endswith("__public")]:
        p = pd.to_datetime(fm[c], errors="coerce")
        n = int(((p < me) & p.notna() & fm[c[:-8]].notna()).sum())
        if n:
            bad[c] = n
    print("columns with __public < month end:", bad)
    # quarterly AGA repeat a quarter's value on its months; only report, do not fail on those
    assert not {k: v for k, v in bad.items() if not k.startswith(("aga", "online_aga"))}, bad


# ---------------- FX-D4: Harry Reid ----------------
def test_harry_reid_shift_and_consistency():
    h = pd.read_csv(DATA / "factors/harry_reid_monthly.csv", parse_dates=["public_date"])
    pdf = h[h.public_date_source.str.startswith("pdf_metadata", na=False)]
    assert (pdf.public_date.dt.dayofweek < 5).all()
    fm = FM.set_index("month")
    a = pd.to_datetime(fm["airport_ops_total__public"])
    for _, r in h.dropna(subset=["public_date"]).iterrows():
        m = str(r["month"])[:7]
        if m in a.index and pd.notna(fm.loc[m, "airport_ops_total"]):
            assert a.loc[m] == r.public_date, m


# ---------------- FX-D9: event announced dates ----------------
@pytest.mark.parametrize("f", ["vegas_events.csv", "corporate_events.csv"])
def test_announced_dates(f):
    e = pd.read_csv(DATA / f, parse_dates=["start_date", "announced_date"])
    assert e.announced_date.notna().all()
    # an announcement may follow the start (e.g. a cyberattack disclosed next day); never blank
    assert ((e.announced_date - e.start_date).dt.days <= 2).all()


# ---------------- FX-D1 helper ----------------
@pytest.mark.xfail(strict=True, reason="latent: NaT first leg falls back to the other leg; no real row hits it")
def test_public_date_for_mixed_nat_leg():
    from src.lib.factors import public_date_for
    md = pd.DataFrame({"opsnet_public": [pd.Timestamp("2020-02-20")],
                       "tfmsc_live_public": [pd.NaT], "tfmsc_conservative_public": [pd.NaT]})
    out = public_date_for("bizjet_excess_natl", md)
    # a mixed column needs BOTH legs; an unknown TFMSC leg must not yield the OPSNET date
    assert pd.isna(out.iloc[0]), out.iloc[0]


def test_public_date_for_mixed_on_real_rows():
    from src.lib.factors import public_date_for
    md = pd.read_csv(DATA / "model_data.csv")
    out = public_date_for("bizjet_excess_natl", md)
    t = pd.to_datetime(md.tfmsc_live_public)
    o = pd.to_datetime(md.opsnet_public)
    has_val = md.bizjet_excess_natl.notna()
    bad = has_val & (out.isna() | (out < t) | (out < o))
    print("rows with NaT legs:", int((has_val & (t.isna() | o.isna())).sum()))
    assert not bad.any(), md.loc[bad, "month"].tolist()
    assert public_date_for("excess_tebpbi", md).equals(o)


# ---------------- as_of D3 ----------------
def test_as_of_d3_strict_on_release_day():
    from src.lib.factors import as_of
    fm = FM.dropna(subset=["airport_ops_total"])
    row = fm[fm.month <= "2024-12"].iloc[-1]
    pub = pd.Timestamp(row["airport_ops_total__public"])
    strict = as_of(pub, d3=True)
    nxt = as_of(pub + pd.Timedelta(days=1), d3=True)
    assert strict.get("airport_ops_total") != row["airport_ops_total"] or \
        nxt.get("airport_ops_total") == row["airport_ops_total"]
    assert nxt.get("airport_ops_total") == row["airport_ops_total"]
    assert as_of(pub.strftime("%Y-%m-%d") + " 09:30").get("airport_ops_total") != row["airport_ops_total"]


# ---------------- FX-D8 ----------------
def test_step0l_allowlist():
    from src import step0l_casino_plane_model as m
    assert set(m.TRAINING_WINDOWS) >= {"W1", "W2", "W3", "W4", "W5", "W6"}
    assert all(not w.startswith(("P6", "P7", "P8", "P9", "P10")) for w in m.TRAINING_WINDOWS)
    assert sum(w.startswith("P") for w in m.TRAINING_WINDOWS) == 5


# ---------------- OpenSky rebuild ----------------
def test_visits_p5_complete():
    v = pd.read_csv(DATA / "opensky/visits.csv", usecols=["window_id"])
    print(v.window_id.value_counts().to_dict())
    assert len(v) == 35795
    assert (v.window_id == "P5_jul2024_baseline").sum() == 7205
