"""Tester for job 'extras' (src/step0s_extra_factors.py). Run: python -m pytest -q tests/test_factor_extras.py
Re-fetches sample months from FRED / yfinance / TSA and checks look-ahead rules."""
import random, re, pandas as pd, pytest, requests
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
D = pd.read_csv(ROOT / "data/factors/extra_daily.csv", parse_dates=["date", "public_date"])
M = pd.read_csv(ROOT / "data/factors/extra_monthly.csv", parse_dates=["month_end", "public_date"])
random.seed(7)
# Real first-release dates (BLS/BEA/Census calendars) for Jan-2024 observations
TRUE_RELEASE = {"cpi_all_urban": "2024-02-13", "pce": "2024-02-29",
                "retail_sales": "2024-02-15", "housing_starts": "2024-02-16"}

def test_27_series_and_columns():
    assert M["series"].nunique() == 27
    for c in ["public_date", "release_lag_days", "release_lag_is_rule"]:
        assert c in D and c in M

def test_public_date_never_before_date():
    known = D.dropna(subset=["public_date"])        # TSA days before 2020-03-04 have no public date (FX-D3)
    assert (known["public_date"] >= known["date"]).all()

@pytest.mark.parametrize("s,true_rel", TRUE_RELEASE.items())
def test_monthly_macro_no_lookahead(s, true_rel):
    row = M[(M.series == s) & (M.month_end == "2024-01-31")].iloc[0]
    assert row.public_date >= pd.Timestamp(true_rel), f"{s} Jan-2024 public {row.public_date.date()} < real release {true_rel}"

def test_monthly_public_date_not_before_month_end():
    bad = M[M.public_date < M.month_end]
    assert bad.empty, f"{len(bad)} monthly rows public before month end: {bad.series.unique()}"

@pytest.mark.parametrize("code,name", [("CPIAUCSL", "cpi_all_urban"), ("RSAFS", "retail_sales"), ("HOUST", "housing_starts"), ("DJFUELUSGULF", "jet_fuel_gulf_coast"), ("CCSA", "continued_claims")])
def test_fred_refetch(code, name):
    f = pd.read_csv(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}", index_col=0, parse_dates=True, na_values=".").iloc[:, 0].dropna()
    loc = D[D.series == name].set_index("date")["value"]
    dates = random.sample(sorted(set(loc.index) & set(f.index[f.index < "2026-01-01"])), 5)
    for d in dates:
        assert abs(loc[d] - f[d]) <= 1e-6 * max(1, abs(f[d])), (code, d, loc[d], f[d])

def test_yfinance_refetch():
    import yfinance as yf
    for t in ["GD", "VICI", "MC.PA", "^N225", "KRW=X"]:
        y = yf.download(t, start="2019-01-01", end="2026-01-01", progress=False, auto_adjust=False)
        mine = D[D.series == t].set_index("date")["value"]
        cl = y["Close"].squeeze(); adj = y["Adj Close"].squeeze()
        for d in random.sample(sorted(set(mine.index) & set(cl.index)), 5):
            ok = abs(mine[d] / cl[d] - 1) < 0.01 or abs(mine[d] / adj[d] - 1) < 0.01
            assert ok, (t, d, mine[d], cl[d], adj[d])

def test_tsa_refetch_and_units():
    html = requests.get("https://www.tsa.gov/travel/passenger-volumes/2023", headers={"User-Agent": "Mozilla/5.0"}, timeout=60).text
    pairs = re.findall(r"(\d{1,2}/\d{1,2}/\d{4})\s*</td>\s*<td[^>]*>\s*([\d,]+)", html)
    assert len(pairs) > 300
    web = {pd.Timestamp(pd.to_datetime(a)): int(b.replace(",", "")) for a, b in pairs}
    mine = D[D.series == "tsa_checkpoint_travelers"].set_index("date")["value"]
    for d in random.sample(sorted(web), 5):
        assert mine[d] == web[d], (d, mine[d], web[d])
    m = M[M.series == "tsa_checkpoint_travelers"].set_index("month_end")["value"]
    assert 40e6 < m["2023-07-31"] < 90e6  # monthly SUM magnitude

# --- round 2: verify daily/weekly FRED public_date against real ALFRED vintages (first-release) ---
ALFRED = "https://alfred.stlouisfed.org/graph/alfredgraph.csv?id={c}&vintage_date={v}"

@pytest.mark.parametrize("code,name", [("DTWEXBGS", "broad_dollar_index"), ("DJFUELUSGULF", "jet_fuel_gulf_coast"),
                                       ("NFCI", "chicago_fed_nfci"), ("CCSA", "continued_claims"), ("CPIAUCSL", "cpi_all_urban")])
def test_public_date_matches_alfred_vintage(code, name):
    g = D[(D.series == name) & (D.date >= "2024-01-01") & (D.date < "2024-02-01")]
    for _, r in g.head(4).iterrows():
        v = pd.read_csv(ALFRED.format(c=code, v=r.public_date.date()), index_col=0, parse_dates=True, na_values=".").iloc[:, 0].dropna()
        assert r.date in v.index, f"{code} obs {r.date.date()} not yet public on file public_date {r.public_date.date()} (ALFRED) -> look-ahead"

def test_no_partial_current_month():
    # a month whose calendar end is after the run date is incomplete (e.g. TSA Oct-2026 = 2 days of data)
    last_obs = D.date.max()
    bad = M[M.month_end > last_obs]
    assert bad.empty, f"{len(bad)} partial-month rows, e.g. {bad.series.unique()[:5]}"
