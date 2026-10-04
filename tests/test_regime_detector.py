"""
tests/test_regime_detector.py  --  tests for job "regime_data" part 1 (src/step0x_regime.py)

What is checked
  * the frozen-baseline rule on SYNTHETIC series where the right answer is known by hand
  * the real TSA / Harry Reid results (onset, recovery, frozen baseline, when each became knowable)
  * NO LOOK-AHEAD: re-running the detector on data truncated at each test date reproduces the stored flag
  * the closure table, the sensitivity ordering, R3 = R1 OR R2, the entry-day convention
  * nothing after 2024-12-31 (development sample only, D20)

Run:  python -m pytest -q tests/test_regime_detector.py
(Data tests read the files written by  python -m src.step0x_regime ; they do not use the network.)
"""
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import step0x_regime as rg

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "data" / "regime"
NGCB_CACHE = ROOT / "data" / "raw" / "web" / "regime"


@pytest.fixture(scope="module")
def daily():
    return pd.read_csv(REG / "regime_daily.csv", parse_dates=["date"])


@pytest.fixture(scope="module")
def periods():
    return pd.read_csv(REG / "regime_periods.csv")


# ------------------------------------------------------------------------------ synthetic: the rule itself
def _series(values, start="2019-01-01"):
    idx = pd.date_range(start, periods=len(values), freq="D")
    return pd.Series(np.asarray(values, dtype=float), index=idx)


def test_rule_onset_baseline_freeze_and_recovery():
    # 400 normal days at 100, then a collapse to 40 for 300 days, then back to 100
    x = _series([100.0] * 400 + [40.0] * 300 + [100.0] * 100)
    n = x.shift(1).rolling(365, min_periods=365).mean()          # the pre-registered normal level
    det = rg.frozen_baseline_states(x, n)
    eps = rg.episodes_of(det)
    assert len(eps) == 1
    onset, end = eps[0]
    assert onset == x.index[400]                                   # first day below 50% of 100
    assert det.loc[onset, "B"] == pytest.approx(100.0)             # baseline frozen at the onset level
    # the frozen baseline stays 100 for the whole episode even though the rolling N decays toward 40
    assert det.loc[x.index[650], "B"] == pytest.approx(100.0)
    assert n.loc[x.index[690]] < 60.0
    assert end == x.index[700]                                     # first day x >= 0.85 * 100
    # without freezing, the episode would have ended as soon as N fell to ~47 (x=40 >= 0.85*47) - the point of B
    assert (x.loc[x.index[500]:x.index[690]] < 0.85 * 100).all()


def test_rule_strictly_below_half_and_28_day_minimum():
    # explicit normal level of 100 on every day so the arithmetic is obvious
    vals = [100.0, 100.0, 50.0, 49.99] + [49.0] * 8 + [100.0] * 5 + [40.0] * 20 + [100.0] * 5
    x = _series(vals)
    n = _series([100.0] * len(vals))
    det = rg.frozen_baseline_states(x, n)
    (onset, end), = rg.episodes_of(det)
    assert onset == x.index[3]                          # exactly 50% (index 2) is NOT an onset, 49.99 is
    # the bounce back to 100 at index 12..16 is only 9-13 days after the onset: must NOT end the episode
    assert det.loc[x.index[12:17], "state"].eq(1).all()
    # it ends at the first day that is both >= 85% of the frozen baseline AND >= 28 days after the onset
    assert (end - onset).days >= 28
    assert end == x.index[onset.day - 1 + 28 + 0] or end > x.index[3 + 27]
    assert det.loc[end, "x"] >= 85.0


def test_recovery_threshold_is_of_frozen_baseline():
    x = _series([100.0] * 400 + [20.0] * 40 + [84.9] * 10 + [85.0] * 10)
    n = x.shift(1).rolling(365, min_periods=365).mean()
    det = rg.frozen_baseline_states(x, n)
    (onset, end), = rg.episodes_of(det)
    assert end == x.index[450]                                     # 84.9 < 85 stays disrupted, 85.0 ends it


def test_nan_inputs_never_trigger_or_end():
    x = _series([100.0] * 5 + [np.nan] * 3 + [30.0] * 3 + [np.nan] * 40 + [100.0] * 3)
    n = _series([100.0] * len(x))
    det = rg.frozen_baseline_states(x, n)
    assert det["state"].iloc[5:8].eq(0).all()          # a missing value is never an onset
    assert det["state"].iloc[8:11].eq(1).all()
    assert det["state"].iloc[11:51].eq(1).all()        # a missing value never ends an episode either
    assert det["state"].iloc[51] == 0                  # recovery on the first real value >= 85 after >= 28 days
    # no normal level yet (NaN N) -> never an onset, however low x is
    d2 = rg.frozen_baseline_states(_series([1.0] * 10), _series([np.nan] * 10))
    assert d2["state"].eq(0).all()


def test_asof_join_takes_latest_period_on_ties_and_respects_knowable_date():
    idx = pd.PeriodIndex(["2021-01", "2021-02", "2021-03"], freq="M")
    det = pd.DataFrame({"state": [0, 1, 1], "N": [1.0, 1.0, 1.0], "ratio": [0.9, 0.4, 0.3], "B": [np.nan, 1.0, 1.0],
                        "onset": [pd.NaT, pd.Timestamp("2021-02-28"), pd.Timestamp("2021-02-28")],
                        "knowable": pd.to_datetime(["2021-03-01", "2021-05-01", "2021-05-01"])}, index=idx)
    idx.name = "month"
    det.index.name = "month"
    days = pd.date_range("2021-02-27", "2021-05-03", freq="D")
    a = rg.asof_daily(det, days, "z").set_index("date")
    assert a.loc["2021-02-28", "z_basis"] == "no_data_yet" and a.loc["2021-02-28", "z_state"] == 0
    assert a.loc["2021-03-01", "z_data_key"] == "2021-01"
    assert a.loc["2021-04-30", "z_state"] == 0                      # Feb/Mar are not public until 2021-05-01
    assert a.loc["2021-05-01", "z_data_key"] == "2021-03" and a.loc["2021-05-01", "z_state"] == 1   # tie -> latest month


# ------------------------------------------------------------------------------ real data: shape and window
def test_daily_table_covers_the_dev_window_exactly(daily):
    assert daily["date"].min() == pd.Timestamp("2015-01-01")
    assert daily["date"].max() == pd.Timestamp("2024-12-31")
    assert len(daily) == (pd.Timestamp("2024-12-31") - pd.Timestamp("2015-01-01")).days + 1
    assert daily["date"].is_unique and (daily["date"].diff().dropna() == pd.Timedelta(days=1)).all()
    flags = [c for c in daily.columns if c.startswith(("r1_closure", "r2_", "r3")) and daily[c].dtype != object
             and "date" not in c and "basis" not in c and "onset" not in c]
    for c in flags:
        assert set(daily[c].unique()) <= {0, 1}, c


def test_nothing_after_the_development_end(daily, periods):
    for c in daily.columns:
        if "date" in c or "onset" in c or "knowable" in c:
            v = pd.to_datetime(daily[c], errors="coerce")
            assert v.dropna().max() <= pd.Timestamp("2024-12-31"), c
    for c in ("onset_knowable_date", "end_knowable_date"):
        v = pd.to_datetime(periods[c].replace("", np.nan), errors="coerce")
        assert v.dropna().max() <= pd.Timestamp("2024-12-31"), c


# ------------------------------------------------------------------------------ real data: the results
def test_r1_closure_days_and_announcement(daily):
    r1 = daily[daily["r1_closure"] == 1]
    assert r1["date"].min() == pd.Timestamp("2020-03-17") and r1["date"].max() == pd.Timestamp("2020-06-03")
    assert len(r1) == 79
    assert (pd.to_datetime(r1["r1_knowable_date"]) == pd.Timestamp("2020-03-17")).all()


def test_tsa_primary_episode(periods):
    p = periods[(periods["detector"] == "tsa") & (periods["onset_frac"] == 0.5) & (periods["recover_frac"] == 0.85)]
    assert len(p) == 1
    row = p.iloc[0]
    assert row["onset_data_period"] == "2020-03-31" and row["onset_knowable_date"] == "2020-04-01"
    assert row["end_data_period"] == "2021-07-05" and row["end_knowable_date"] == "2021-07-06"
    assert row["x_over_N_at_onset"] == pytest.approx(0.4771, abs=1e-3)
    assert row["frozen_baseline"] == pytest.approx(2_304_800, rel=1e-3)
    assert row["still_disrupted_at_dev_end"] == 0


def test_tsa_flag_dates_in_daily_file(daily):
    d = daily.set_index("date")
    assert d.loc["2020-03-31", "r2_tsa"] == 0 and d.loc["2020-04-01", "r2_tsa"] == 1   # onset data day 03-31 public 04-01
    assert d.loc["2021-07-05", "r2_tsa"] == 1 and d.loc["2021-07-06", "r2_tsa"] == 0
    assert d["r2_tsa"].sum() == 461
    # before the first full 365-day baseline (first N on data day 2020-01-28) the state is NORMAL by documentation
    assert (d.loc[:"2020-01-28", "r2_tsa"] == 0).all()
    assert d.loc["2019-06-01", "r2_tsa_basis"] in ("no_data_yet", "no_baseline_yet")
    # TSA published nothing before 2020-03-30 (audit LA-3): no ratio and no evaluation before that day
    assert d.loc["2020-03-29", "r2_tsa_basis"] == "no_data_yet" and d.loc["2020-03-30", "r2_tsa_basis"] == "evaluated"
    assert d.loc[:"2020-03-29", "tsa_x28_over_N365"].isna().all() and pd.notna(d.loc["2020-03-30", "tsa_x28_over_N365"])


def test_harry_reid_robustness_detectors(periods):
    p = periods[(periods["onset_frac"] == 0.5) & (periods["recover_frac"] == 0.85)].set_index("detector")
    assert p.loc["hri_total", "onset_data_period"] == "2020-03" and p.loc["hri_total", "end_data_period"] == "2021-06"
    assert p.loc["hri_intl", "onset_data_period"] == "2020-03" and p.loc["hri_intl", "end_data_period"] == "2022-10"
    # international passengers came back last (the owner's point)
    assert pd.Period(p.loc["hri_intl", "end_data_period"]) > pd.Period(p.loc["hri_total", "end_data_period"])
    # with the airport's OWN public dates the regime is invisible until the archive was published in 2021-08
    # 2021-08-16 (file's public date) + the 2-business-day posting buffer (LA-6)
    assert p.loc["hri_total", "onset_knowable_date"] == "2021-08-18"
    # conservative lag version: month end (2020-03-31) + 90 days (LA-2)
    assert p.loc["hri_total_lag", "onset_knowable_date"] == "2020-06-29"


def test_strict_airport_flags_are_zero_before_their_public_dates(daily):
    d = daily.set_index("date")
    assert d.loc[:"2021-08-17", "r2_hri_total"].sum() == 0
    assert d.loc[:"2021-08-17", "r2_hri_intl"].sum() == 0
    assert d.loc["2021-08-18", "r2_hri_total"] == 1


def test_r3_is_r1_or_r2_and_sensitivity_ordering(daily):
    d = daily.set_index("date")
    assert ((d["r1_closure"] == 1) | (d["r2_tsa"] == 1)).astype(int).equals(d["r3"])
    first = lambda c: d.index[d[c] == 1].min()
    last = lambda c: d.index[d[c] == 1].max()
    # a lower onset threshold fires later, a higher one earlier
    assert first("r2_tsa_on060") < first("r2_tsa") < first("r2_tsa_on040")
    # a lower recovery threshold ends earlier
    assert last("r2_tsa_rec080") < last("r2_tsa") < last("r2_tsa_rec090")
    for c in ("r2_tsa_on040", "r2_tsa_on060", "r2_tsa_rec080", "r2_tsa_rec090"):
        assert d[c].sum() > 300


# ------------------------------------------------------------------------------ NO LOOK-AHEAD (the key test)
def test_tsa_flag_equals_rerun_on_data_public_by_that_day(daily):
    """For random days t: run the detector on ONLY the TSA rows public by t; its last state must equal the
    stored flag for t.  If the stored file used any later information this would fail."""
    tsa = rg.load_tsa()
    d = daily.set_index("date")
    rnd = random.Random(7)
    days = [pd.Timestamp("2020-03-30"), pd.Timestamp("2020-04-01"), pd.Timestamp("2021-07-06")]
    days += [pd.Timestamp("2019-02-01") + pd.Timedelta(days=rnd.randrange(0, 2150)) for _ in range(40)]
    for t in days:
        sub = tsa[tsa["public_date"] <= t]
        if sub.empty:
            assert d.loc[t, "r2_tsa"] == 0
            continue
        det = rg.tsa_detector(sub)
        assert int(det["state"].iloc[-1]) == int(d.loc[t, "r2_tsa"]), t


def test_hri_flag_equals_rerun_on_months_public_by_that_day(daily):
    hri = rg.load_hri()
    d = daily.set_index("date")
    pub = (hri["public_date"] + pd.offsets.BDay(rg.HRI_POSTING_BUFFER_BDAYS)).cummax()
    rnd = random.Random(11)
    days = [pd.Timestamp("2021-08-17"), pd.Timestamp("2021-08-18"), pd.Timestamp("2022-01-25"), pd.Timestamp("2022-01-26"),
            pd.Timestamp("2023-01-27"), pd.Timestamp("2023-01-30")]
    days += [pd.Timestamp("2019-06-01") + pd.Timedelta(days=rnd.randrange(0, 2000)) for _ in range(40)]
    for t in days:
        known = hri[pub <= t]
        for col, name in (("pax_total", "r2_hri_total"), ("pax_intl_total", "r2_hri_intl")):
            if known.empty:
                assert d.loc[t, name] == 0
                continue
            det = rg.hri_detector(known, col)
            assert int(det["state"].iloc[-1]) == int(d.loc[t, name]), (t, name)


# ------------------------------------------------------------------------------ entry-day convention helpers
def test_flag_for_entry_uses_the_previous_calendar_day(daily):
    reg = daily.set_index("date")
    assert rg.flag_for_entry("2020-03-17", "r3", reg) == 0        # closure announced late that day: not usable for the open
    assert rg.flag_for_entry("2020-03-18", "r3", reg) == 1
    assert rg.flag_for_entry("2020-06-04", "r1_closure", reg) == 1  # conservative one day: row of 06-03 is still closure
    assert rg.flag_for_entry("2020-06-05", "r1_closure", reg) == 0
    assert rg.flag_for_entry("2021-07-06", "r3", reg) == 1        # row of 07-05 is still disrupted
    assert rg.flag_for_entry("2021-07-07", "r3", reg) == 0


def test_overlaps_closure_is_now_the_real_time_entry_rule(daily):
    reg = daily.set_index("date")
    assert rg.overlaps_closure("2020-03-10", "2020-03-20", reg) is False   # NOT blocked: closure was not public on 03-10
    assert rg.overlaps_closure("2020-03-18", "2020-03-20", reg) is True    # entry after the announcement is blocked
    assert rg.overlaps_closure("2020-06-04", "2020-06-10", reg) is True    # row of 06-03 is still closure (conservative day)
    assert rg.overlaps_closure("2020-06-05", "2020-06-10", reg) is False


def test_hindsight_variant_is_kept_under_its_own_name(daily):
    reg = daily.set_index("date")
    assert rg.overlaps_closure_hindsight("2020-03-10", "2020-03-20", reg)
    assert rg.overlaps_closure_hindsight("2020-06-03", "2020-06-10", reg)
    assert not rg.overlaps_closure_hindsight("2020-06-04", "2020-06-10", reg)
    assert not rg.overlaps_closure_hindsight("2020-03-02", "2020-03-16", reg)


# ------------------------------------------------------------------------------ Nevada table
def test_closure_table_structure_and_sources():
    nv = pd.read_csv(REG / "nv_closure.csv", dtype=str, keep_default_na=False)
    assert nv["event_id"].is_unique and len(nv) == 14
    prim = nv[nv["kind"] == "CLOSURE_PRIMARY"]
    assert len(prim) == 1
    p = prim.iloc[0]
    assert (p["start_date"], p["end_date"], p["announced_date"], p["in_r1"]) == ("2020-03-17", "2020-06-03", "2020-03-17", "1")
    assert (nv["in_r1"] == "1").sum() == 1                          # only the state-ordered closure is in R1
    assert p["source1_url"].endswith("/2020-19.pdf")
    # every event has a first source with a URL and a date
    assert (nv["source1_url"].str.startswith("http")).all() and (nv["source1_date"] != "").all()
    # the R1 closure was public on the day it started (no hindsight in the rule's own dates); a few information-only
    # rows are documented by a notice dated a day or two AFTER they began, which is the conservative direction
    assert pd.Timestamp(p["announced_date"]) <= pd.Timestamp(p["start_date"])
    ann = pd.to_datetime(nv["announced_date"])
    assert ann.min() >= pd.Timestamp("2020-03-15") and ann.max() <= pd.Timestamp("2021-06-01")
    assert (nv["knowable_ts_et"] == nv["announced_date"] + " 17:00").all()      # D3: public date -> usable from 17:00 ET
    # capacity periods are information only and do not overlap each other
    cap = nv[nv["kind"] == "CAPACITY_LIMIT"].sort_values("start_date")
    assert list(cap["capacity_pct"]) == ["50", "25", "35", "50", "80"]
    assert (pd.to_datetime(cap["end_date"]).iloc[:-1].values < pd.to_datetime(cap["start_date"]).iloc[1:].values).all()


@pytest.mark.parametrize("notice,phrase", [
    ("2020-19", "shut down by 11:59pm on March 17, 2020"),
    ("2020-23", "Directive 010 issued on April 1, 2020"),
    ("2020-25", "Directive 016, issued on April 29, 2020"),
    ("2020-108", "25% of its maximum capacity"),
    ("2021-13", "35% of its maximum capacity"),
    ("2021-13", "Effective March 15, 2021"),
    ("2021-37", "Occupancy Limit: 80%"),
])
def test_ngcb_notices_say_what_the_table_says(notice, phrase):
    """Re-reads the cached NGCB PDF (downloaded when the table was built) and looks for the quoted phrase."""
    import re
    import pymupdf
    path = NGCB_CACHE / f"ngcb_notice_{notice}.pdf"
    if not path.exists():
        pytest.skip(f"{path.name} not cached")
    text = re.sub(r"\s+", " ", "\n".join(pg.get_text() for pg in pymupdf.open(str(path))))
    assert phrase in text
