"""
Tests for the look-ahead audit data fixes (job fix_data, 2026-10-03):
FX-D1 (public_date_for), FX-D2 (ALFRED first-release floor), FX-D3 (TSA), FX-D4 (Harry Reid +2
business days, AGA press-release dates), FX-D5 (NGCB 2017-09 first-published), FX-D6 (no partial
month), FX-D8 (step0l training-window allowlist), FX-D9 (announced_date), FX-E4 (as_of D3 rule).

All tests read files already on disk; none makes a network call.
Run:  python -m pytest tests/test_lookahead_data_fixes.py -q
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src  # noqa: F401  (memory guard first)
from src.lib import factors

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


# ---------------------------------------------------------------- FX-E4: as_of D3 rule
@pytest.fixture
def tiny_library(tmp_path, monkeypatch):
    """A 2-month factor file: month 2022-06 public 2022-08-01, month 2022-07 public 2022-09-21."""
    df = pd.DataFrame({
        "month": ["2022-06", "2022-07"], "x": [1.0, 2.0],
        "x__public": ["2022-08-01", "2022-09-21"],
    })
    path = tmp_path / "factors_monthly.csv"
    df.to_csv(path, index=False)
    monkeypatch.setattr(factors, "_FACTORS_CSV", path)
    monkeypatch.setattr(factors, "_cache", None)
    monkeypatch.setattr(factors, "_cache_mtime", None)
    return path


def test_as_of_same_day_release_hidden_at_open(tiny_library):
    assert factors.as_of("2022-09-21 09:30")["x"] == 1.0          # not yet public: 17:00 ET rule (D3)


def test_as_of_same_day_release_visible_after_1700(tiny_library):
    assert factors.as_of("2022-09-21 17:30")["x"] == 2.0


def test_as_of_bare_date_strict_with_d3_flag(tiny_library):
    assert factors.as_of("2022-09-21", d3=True)["x"] == 1.0
    assert factors.as_of("2022-09-22", d3=True)["x"] == 2.0


def test_as_of_bare_date_default_is_legacy_inclusive(tiny_library):
    """The bot passes a bare, already-reduced date; its meaning must not change."""
    assert factors.as_of("2022-09-21")["x"] == 2.0


# ---------------------------------------------------------------- FX-D1: public_date_for
def test_public_date_for_legs():
    md = pd.DataFrame({
        "opsnet_public": pd.to_datetime(["2024-12-20", "2024-01-10"]),
        "tfmsc_live_public": pd.to_datetime(["2024-12-03", "2024-02-02"]),
        "tfmsc_conservative_public": pd.to_datetime(["2025-01-02", "2024-03-02"]),
    })
    assert (factors.public_date_for("excess_tebpbi", md) == md["opsnet_public"]).all()      # OPSNET only
    assert (factors.public_date_for("bizjet_yoy", md) == md["tfmsc_live_public"]).all()      # TFMSC only
    mixed = factors.public_date_for("longrange_excess_natl", md)                              # later of both
    assert list(mixed) == list(pd.to_datetime(["2024-12-20", "2024-02-02"]))
    cons = factors.public_date_for("bizjet_excess_natl", md, tfmsc="conservative")
    assert list(cons) == list(pd.to_datetime(["2025-01-02", "2024-03-02"]))


# ---------------------------------------------------------------- FX-D2: ALFRED floor
FRED_FLOORED = {"cpi_all_urban": "CPIAUCSL", "jet_fuel_gulf_coast": "DJFUELUSGULF", "pce": "PCE",
                "housing_starts": "HOUST", "continued_claims": "CCSA", "chicago_fed_nfci": "NFCI",
                "retail_sales": "RSAFS"}


def test_extra_daily_not_public_before_alfred_first_release():
    fr = pd.read_csv(DATA / "factors" / "alfred_first_release.csv", parse_dates=["date", "first_release"])
    daily = pd.read_csv(DATA / "factors" / "extra_daily.csv", parse_dates=["date", "public_date"])
    for name, code in FRED_FLOORED.items():
        d = daily[daily["series"] == name].merge(
            fr[fr["series_code"] == code], on="date", how="inner")
        assert len(d) > 100, name
        assert (d["public_date"] >= d["first_release"]).all(), name


def test_jet_fuel_public_on_or_after_wednesday_after_week():
    d = pd.read_csv(DATA / "factors" / "extra_daily.csv", parse_dates=["date", "public_date"])
    d = d[d["series"] == "jet_fuel_gulf_coast"]
    friday = d["date"] + pd.to_timedelta((4 - d["date"].dt.dayofweek) % 7, unit="D")
    assert (d["public_date"] >= friday + pd.Timedelta(days=5)).all()


def test_dspic_psavert_unrate_umcsent_floor():
    fm = pd.read_csv(DATA / "factors_monthly.csv")
    fr = pd.read_csv(DATA / "factors" / "alfred_first_release.csv", parse_dates=["date", "first_release"])
    for col, code in [("mkt_real_disp_income", "DSPIC96"), ("mkt_personal_saving_rate", "PSAVERT"),
                      ("mkt_unemployment", "UNRATE"), ("mkt_consumer_sentiment", "UMCSENT")]:
        f = fm[["month", col + "__public"]].copy()
        f["date"] = pd.to_datetime(f["month"] + "-01")
        f[col + "__public"] = pd.to_datetime(f[col + "__public"])
        m = f.merge(fr[fr["series_code"] == code], on="date")
        m = m[m["date"] >= "2015-02-01"]
        assert (m[col + "__public"] >= m["first_release"]).all(), col


# ---------------------------------------------------------------- FX-D3: TSA
def test_tsa_never_public_before_first_posting():
    d = pd.read_csv(DATA / "factors" / "extra_daily.csv", parse_dates=["date", "public_date"])
    d = d[d["series"] == "tsa_checkpoint_travelers"]
    assert (d["public_date"].dropna() >= pd.Timestamp("2020-03-21")).all()
    assert d.loc[d["date"] < "2020-03-04", "public_date"].isna().all()
    # next weekday rule: never a weekend, except the floor date itself (2020-03-21 is a Saturday)
    pub = d["public_date"].dropna()
    assert (pub[pub != pd.Timestamp("2020-03-21")].dt.dayofweek < 5).all()


def test_tsa_monthly_blank_before_march_2020():
    m = pd.read_csv(DATA / "factors" / "extra_monthly.csv", parse_dates=["month_end", "public_date"])
    m = m[m["series"] == "tsa_checkpoint_travelers"]
    assert m.loc[m["month_end"] <= "2020-02-29", "public_date"].isna().all()
    assert m.loc[m["month_end"] >= "2020-03-31", "public_date"].notna().all()


def test_tsa_control_blank_in_factor_library_for_jan_feb_2020():
    fm = pd.read_csv(DATA / "factors_monthly.csv").set_index("month")
    col = "extra_tsa_checkpoint_travelers_yoy__public"
    assert fm.loc[["2020-01", "2020-02"], col].isna().all()


# ---------------------------------------------------------------- FX-D4: Harry Reid, AGA
def test_harry_reid_pdf_dates_shifted_two_business_days():
    h = pd.read_csv(DATA / "factors" / "harry_reid_monthly.csv")
    pdf = h[h["public_date_source"].astype(str).str.startswith("pdf_metadata_creation_date")]
    assert len(pdf) >= 90
    assert (pdf["public_date_adj"] == "pdf_creation_plus_2_business_days").all()
    assert (pd.to_datetime(pdf["public_date"]).dt.dayofweek < 5).all()      # lands on a business day
    rule = h[~h.index.isin(pdf.index) & h["public_date"].notna()]
    assert (rule["public_date_adj"].fillna("") == "").all()


def test_harry_reid_not_labelled_actual_in_catalog():
    cat = pd.read_csv(DATA / "factor_catalog.csv")
    assert (cat[cat["factor"].str.startswith("airport_")]["public_date_kind"] == "rule").all()
    fm = pd.read_csv(DATA / "factors_monthly.csv", nrows=1)
    assert not any("public_date_adj" in c for c in fm.columns)


def test_aga_public_not_before_press_release():
    from src.step0v_online_gambling import AGA_QUARTERS
    on = pd.read_csv(DATA / "factors" / "online_gambling_monthly.csv")
    for (y, q), d in AGA_QUARTERS.items():
        rows = on[on["month"].str[:7].isin([f"{y}-{m:02d}" for m in range(3 * q - 2, 3 * q + 1)])]
        assert len(rows) == 3
        assert (rows["us_online_share_q__public"] >= d["press"]).all(), (y, q)
    # the three audited quarters moved
    q1_24 = on[on["month"].str[:7] == "2024-03"].iloc[0]
    assert q1_24["us_online_share_q__public"] == "2024-05-16"


# ---------------------------------------------------------------- FX-D5: NGCB 2017-09
def test_strip_2017_09_is_first_published():
    s = pd.read_csv(DATA / "strip_gaming_monthly.csv").set_index("month")
    assert s.loc["2017-09", "strip_total_win"] == pytest.approx(567889.878)
    assert s.loc["2017-09", "strip_total_win_revised"] == pytest.approx(567042.0)
    assert s.loc["2017-09", "vintage"].startswith("revised")
    assert (s.drop(index="2017-09")["vintage"] == "first_published").all()
    # baccarat unchanged by the fix
    assert s.loc["2017-09", "bacc_win"] == pytest.approx(97863.0)


def test_model_data_carries_first_published_strip_win():
    md = pd.read_csv(DATA / "model_data.csv").set_index("month")
    assert md.loc["2017-09", "strip_total_win"] == pytest.approx(567889.878)


# ---------------------------------------------------------------- FX-D6: partial month
def test_no_partial_month_in_factor_library():
    fm = pd.read_csv(DATA / "factors_monthly.csv")
    last_end = pd.Period(fm["month"].iloc[-1], freq="M").end_time.normalize()
    assert last_end <= pd.Timestamp.today().normalize()


# ---------------------------------------------------------------- FX-D8: allowlist
def test_step0l_training_window_allowlist_in_source():
    src_text = (ROOT / "src" / "step0l_casino_plane_model.py").read_text(encoding="utf-8")
    assert "TRAINING_WINDOWS" in src_text and "P5_jul2024_baseline" in src_text
    allowed = {"W1", "W2", "W3", "W4", "W5", "W6", "P1_nov2019_baseline", "P2_ces2019",
               "P3_sep2019_baseline", "P4_apr2019_baseline", "P5_jul2024_baseline"}
    present = set(pd.read_csv(DATA / "adsb" / "visits.csv", usecols=["window_id"])["window_id"]) | \
        set(pd.read_csv(DATA / "opensky" / "visits.csv", usecols=["window_id"])["window_id"])
    assert present <= allowed        # nothing in the visits files is outside the allowlist today


# ---------------------------------------------------------------- FX-D9: announced_date
def test_event_calendars_have_announced_date():
    v = pd.read_csv(DATA / "vegas_events.csv")
    c = pd.read_csv(DATA / "corporate_events.csv")
    for df in (v, c):
        assert df["announced_date"].notna().all()
        assert df["announced_basis"].notna().all()
    mm = v[v["event"].str.startswith("Mayweather vs. McGregor")].iloc[0]
    assert mm["announced_date"] == "2017-06-14" and mm["start_date"] == "2017-08-26"
    czr = c[c["event"].str.startswith("Fertitta")].iloc[0]
    assert czr["announced_date"] == "2026-02-26"
    mgm = c[c["event"].str.startswith("People Inc.")].iloc[0]
    assert mgm["announced_time_et"] == "11:39"
