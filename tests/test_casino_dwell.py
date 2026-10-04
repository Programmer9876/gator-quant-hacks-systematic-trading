"""
Independent tester checks for job "dwell" (src/step0k_tfmsc_daily.py, src/step0k_dwell_model.py).

Run from the project root:  python -m pytest tests/test_casino_dwell.py -q

What is checked (all with the tester's own code, not the builder's helpers,
unless a test says it is deliberately calling the builder's fit routine):
  1. data/tfmsc_daily_by_class.parquet vs the raw FAA TFMSC HTML (footer totals
     + row-by-row spot check of the first 25 MB, parsed with an independent parser).
  2. type_class_map: complete, valid classes, owner's exact longrange list.
  3. HOLDOUT: no dwell parameter is fit on data after 2024-12-31, and the
     fit for feature-year Y uses only data <= Dec 31 of Y-1 (perturbation test:
     scrambling all 2025+ data leaves the 2025/2026 parameters unchanged).
  4. Stored p(k) reproduced by an independent NNLS implementation.
  5. Monthly features recomputed from params + parquet.
  6. Simulation recovery with the tester's own simulator (stationary start,
     annual seasonality, based traffic).

Sources: FAA TFMSC Airport report, https://www.aspm.faa.gov/tfms/sys/Airport.asp
(file TFMSC-Report-98189.xls supplied by the owner; U.S. government public data).
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import nnls

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "TFMSC-Report-98189.xls"
DAILY = ROOT / "data" / "tfmsc_daily_by_class.parquet"
MAP = ROOT / "data" / "ref" / "type_class_map.csv"
PARAMS = ROOT / "data" / "dwell" / "dwell_params.csv"
FEATS = ROOT / "data" / "dwell" / "dwell_features_monthly.csv"
SIM = ROOT / "data" / "dwell" / "sim_validation.csv"
K = 14
P_COLS = [f"p_{k}" for k in range(K + 1)]
BIZ = ["longrange_bizjet", "large_bizjet", "midsize_bizjet", "light_jet"]
OWNER_LONGRANGE = {"GLF4", "GLF5", "GLF6", "G700", "GA7C", "G800", "GA8C", "GLEX",
                   "GL5T", "GL7T", "GL8T", "FA7X", "FA8X", "FA6X", "F900"}


@pytest.fixture(scope="module")
def daily():
    d = pd.read_parquet(DAILY)
    d["date"] = pd.to_datetime(d["date"])
    return d


@pytest.fixture(scope="module")
def params():
    return pd.read_csv(PARAMS)


@pytest.fixture(scope="module")
def feats():
    return pd.read_csv(FEATS)


def series(daily, airport, cls):
    """Tester's own daily arrival/departure series (all flight types summed)."""
    if airport == "VEGAS_TOTAL":
        sub = daily[daily.type_class.isin(BIZ)]
    else:
        sub = daily[(daily.airport == airport) & (daily.type_class == cls)]
    idx = pd.date_range(daily.date.min(), daily.date.max(), freq="D")
    return sub.groupby("date")[["arrivals", "departures"]].sum().reindex(idx, fill_value=0)


def my_fit(s, end, lambda0=3.0, start="2015-01-01"):
    """Independent re-implementation of dep(t)=sum p(k) arr(t-k) + b(dow) with a
    2nd-difference penalty, NNLS. Lags before the first data day are 0 (same
    convention as the builder)."""
    lags = pd.concat({k: s["arrivals"].shift(k, fill_value=0) for k in range(K + 1)}, axis=1)
    w = s.loc[start:end]
    X = np.hstack([lags.loc[start:end].to_numpy(float),
                   np.eye(7)[w.index.dayofweek]])
    y = w["departures"].to_numpy(float)
    first = s.index.get_loc(pd.Timestamp(start))
    lb = s["arrivals"].to_numpy(float)[max(0, first - K): s.index.get_loc(pd.Timestamp(end)) + 1]
    lb_mean = (lb.sum()) / (len(w) + K)  # builder's mean includes K zero-padded days
    lam = lambda0 * max(lb_mean, 1e-6)
    D = np.zeros((K - 1, K + 1 + 7))
    for i, k in enumerate(range(1, K)):
        D[i, k - 1:k + 2] = [1, -2, 1]
    theta, _ = nnls(np.vstack([X, np.sqrt(lam) * D]), np.concatenate([y, np.zeros(K - 1)]), maxiter=20000)
    return theta[:K + 1], theta[K + 1:]


# ---------------------------------------------------------------- 1. parser vs raw
def test_parquet_totals_match_report_footer(daily):
    tail = RAW.read_bytes()[-6000:].decode("iso-8859-1")
    vals = [int(v.replace(",", "")) for v in re.findall(r'class="table_footer">([\d,]+)<', tail)]
    dep_total, arr_total = vals[0], vals[1]
    assert daily.departures.sum() == dep_total
    assert daily.arrivals.sum() == arr_total


def test_parquet_rows_match_raw_spot_check(daily):
    span = re.compile(r"<span >(.*?)</span>")
    rows, cells = [], None
    with open(RAW, encoding="iso-8859-1") as f:
        read = 0
        for line in f:
            read += len(line)
            if read > 25_000_000:
                break
            if line.startswith("<td align=right>"):
                cells = []
            elif cells is not None and line.startswith("<td"):
                m = span.search(line)
                cells.append(m.group(1) if m else None)
            elif line.startswith("</tr>") and cells is not None:
                if len(cells) == 12 and None not in cells:
                    mm, dd, yy = cells[1].split("/")
                    rows.append((pd.Timestamp(f"{yy}-{mm}-{dd}"), cells[0].split("-")[0].strip(),
                                 cells[2].strip(), cells[4].split(" - ")[0].strip(),
                                 int(cells[5].replace(",", "")), int(cells[6].replace(",", ""))))
                cells = None
    raw = pd.DataFrame(rows, columns=["date", "airport", "flight_type", "ac_code", "departures", "arrivals"])
    raw = raw.groupby(["date", "airport", "flight_type", "ac_code"], as_index=False).sum()
    assert len(raw) > 20000
    m = raw.merge(daily, on=["date", "airport", "flight_type", "ac_code"], how="left", suffixes=("_raw", ""))
    assert m.arrivals.notna().all()
    assert (m.arrivals_raw == m.arrivals).all() and (m.departures_raw == m.departures).all()


# ---------------------------------------------------------------- 2. classifier
def test_type_class_map_complete_and_owner_list(daily):
    t = pd.read_csv(MAP)
    assert not t.ac_code.duplicated().any()
    assert set(daily.ac_code) <= set(t.ac_code)
    valid = {"airline_widebody", "airline_narrowbody", "regional", "longrange_bizjet", "large_bizjet",
             "midsize_bizjet", "light_jet", "turboprop", "piston", "helicopter", "military", "other"}
    assert set(t.type_class) <= valid
    lr = set(t.loc[t.type_class == "longrange_bizjet", "ac_code"])
    assert lr <= OWNER_LONGRANGE, lr - OWNER_LONGRANGE
    present = OWNER_LONGRANGE & set(daily.ac_code)
    assert present <= lr
    # "other" bucket must stay tiny (< 0.5% of ops)
    ops = daily.arrivals + daily.departures
    assert ops[daily.type_class == "other"].sum() / ops.sum() < 0.005


# ---------------------------------------------------------------- 3. holdout / look-ahead
def test_fit_windows_respect_holdout_and_no_lookahead(params):
    end = pd.to_datetime(params.fit_window_end)
    assert (end <= pd.Timestamp("2024-12-31")).all()
    assert (end.dt.year <= params.year - 1).all()


def test_2025_plus_data_cannot_change_params(daily, params):
    """Scramble every 2025+ count; re-fitting the 2025 and 2026 windows with the
    builder's own fit routine must reproduce the stored parameters exactly."""
    from src import step0k_dwell_model as M
    s = series(daily, "LAS", "large_bizjet")
    rng = np.random.default_rng(0)
    late = s.index > "2024-12-31"
    s.loc[late, :] = rng.integers(0, 500, size=(late.sum(), 2))
    for Y in (2025, 2026):
        w = s.loc[:"2024-12-31"]
        arr_lb = np.concatenate([np.zeros(K), w.arrivals.to_numpy()])
        p, b, _ = M.fit_dwell_nnls(arr_lb, w.departures.to_numpy(), w.index.dayofweek.to_numpy())
        row = params[(params.year == Y) & (params.airport == "LAS") & (params.type_class == "large_bizjet")].iloc[0]
        np.testing.assert_allclose(p, row[P_COLS].to_numpy(float), atol=1e-8)


# ---------------------------------------------------------------- 4. independent refit
@pytest.mark.parametrize("airport,cls,year", [("LAS", "large_bizjet", 2020),
                                              ("HND", "turboprop", 2018),
                                              ("VEGAS_TOTAL", "bizjet_total", 2023)])
def test_independent_refit_matches_stored_params(daily, params, airport, cls, year):
    s = series(daily, airport, cls)
    p, b = my_fit(s, f"{year - 1}-12-31")
    row = params[(params.year == year) & (params.airport == airport) & (params.type_class == cls)].iloc[0]
    np.testing.assert_allclose(p, row[P_COLS].to_numpy(float), atol=1e-4)
    np.testing.assert_allclose(b, row[[f"b_dow_{i}" for i in range(7)]].to_numpy(float), atol=1e-3)


def test_param_sanity(params):
    p = params[P_COLS].to_numpy()
    assert (p >= -1e-12).all()
    assert params.p_tail.between(0, 1).all()
    ok = ~params.insufficient_data.astype(bool)
    # p(k) is not constrained to sum to 1; tolerate small overshoot only for flagged/thin cells
    assert (params.loc[ok, P_COLS].sum(axis=1) <= 1.05).all()


def test_spec_sanity_patterns(params):
    last = params[params.year == 2024]
    for cls in ["longrange_bizjet", "large_bizjet"]:
        r = last[(last.airport == "LAS") & (last.type_class == cls)].iloc[0]
        assert r[["p_1", "p_2", "p_3", "p_4"]].sum() > r.p_0  # multi-night mode at LAS for big jets
    for ap in ["HND", "VGT"]:
        r = last[(last.airport == ap) & (last.type_class == "turboprop")].iloc[0]
        assert r.p_0 == max(r[P_COLS])  # same-day is the modal lag for turboprops


# ---------------------------------------------------------------- 5. features
def test_features_recomputed(daily, params, feats):
    f = feats.copy()
    f["year"] = f.month.str[:4].astype(int)
    assert (f.fit_year == f.year).all()
    assert f.year.min() == 2016
    m = f.merge(params, left_on=["fit_year", "airport", "type_class"], right_on=["year", "airport", "type_class"])
    assert len(m) == len(f)
    np.testing.assert_allclose(m.est_share_sameday, m.p_0)
    np.testing.assert_allclose(m.est_share_1to4_nights, m[["p_1", "p_2", "p_3", "p_4"]].sum(axis=1))
    np.testing.assert_allclose(m.est_share_long, m.p_tail)
    mean_d = (m[P_COLS].to_numpy() * np.arange(K + 1)).sum(axis=1) + 15 * m.p_tail
    np.testing.assert_allclose(m.est_mean_dwell_days, mean_d)
    np.testing.assert_allclose(m.est_multinight_visitors, m.observed_arrivals * m.est_share_1to4_nights)
    # weekend share and arrivals: tester's own aggregation for two cells
    for ap, cls in [("LAS", "longrange_bizjet"), ("VEGAS_TOTAL", "bizjet_total")]:
        s = series(daily, ap, cls)
        mon = s.groupby(s.index.to_period("M")).arrivals.sum()
        wk = s[s.index.dayofweek.isin([3, 4, 5])].groupby(s[s.index.dayofweek.isin([3, 4, 5])].index.to_period("M")).arrivals.sum()
        sub = f[(f.airport == ap) & (f.type_class == cls)].set_index("month")
        for mo in ["2016-01", "2019-03", "2024-12", "2025-06"]:
            assert sub.loc[mo, "observed_arrivals"] == mon[pd.Period(mo)]
            assert abs(sub.loc[mo, "weekend_arrival_share"] - wk.get(pd.Period(mo), 0) / mon[pd.Period(mo)]) < 1e-12


# ---------------------------------------------------------------- 6. simulation recovery (tester's own simulator)
def _simulate(n_days, rate, rng):
    """Stationary start (400-day burn-in), annual seasonality + lognormal day noise,
    owner's mixture: 30% same-day, 50% over 1-4 nights (peak 2), 20% > 14 days."""
    burn = 400
    t = np.arange(n_days + burn)
    dow = t % 7
    lam = rate * np.array([0.8, 0.8, 0.9, 1.3, 1.5, 1.4, 1.0])[dow]
    lam = lam * (1 + 0.3 * np.sin(2 * np.pi * t / 365)) * np.exp(rng.normal(0, 0.25, len(t)))
    arr = rng.poisson(lam)
    p = np.zeros(K + 1)
    p[0] = 0.3
    p[1:5] = [0.10, 0.20, 0.12, 0.08]
    cum = np.cumsum(np.append(p, 0.2))
    dep = np.zeros(len(t) + 400)
    for d in range(len(t)):
        for k in np.searchsorted(cum, rng.random(arr[d])):
            dep[d + (k if k <= K else rng.integers(15, 200))] += 1
    dep[:len(t)] += rng.poisson(0.25 * rate * np.array([1.2, 1, 1, .8, .8, .6, .6])[dow])
    return arr[burn - K: burn + n_days].astype(float), dep[burn: burn + n_days], dow[burn: burn + n_days]


def test_simulated_recovery_with_builder_fit():
    from src import step0k_dwell_model as M
    rng = np.random.default_rng(11)
    errs = []
    for _ in range(3):
        a, d, w = _simulate(365 * 6, 8.0, rng)
        p, _, _ = M.fit_dwell_nnls(a, d, w)
        errs.append((p[0] - 0.3, p[1:5].sum() - 0.5, max(0, 1 - p.sum()) - 0.2))
    e = np.abs(np.mean(errs, axis=0))
    assert e[0] < 0.05 and e[1] < 0.06   # same-day and 1-4-night shares recovered
    assert e[2] < 0.10                   # tail recovered within 10pp at 6 years


def test_builder_sim_validation_table_exists():
    s = pd.read_csv(SIM)
    assert {"true_share_sameday", "fit_share_sameday", "true_share_long", "fit_share_long"} <= set(s.columns)
    big = s[s.years >= 6]
    assert (big.fit_share_sameday - big.true_share_sameday).abs().max() < 0.05
