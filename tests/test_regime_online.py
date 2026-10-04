"""
tests/test_regime_online.py  --  tests for job "regime_data" part 2 (src/step0y_online_exposure.py)

What is checked
  * arithmetic identities of the period table (share = online / total gaming, in-person = 1 - share)
  * every SEC number: (a) the filing that is stamped as its public date really is the EARLIEST filing in the
    parsed data that shows that period (no look-ahead), (b) the number can be found in the filing's own text
  * BetMGM is not in any MGM SEC filing (the scan), and the non-SEC quotes are in their cached sources
  * the as-of daily table equals an independent re-computation that only sees numbers public by each date
  * nothing the as-of table uses is public after 2024-12-31 (development sample only, D20)

Run:  python -m pytest -q tests/test_regime_online.py
(Tests read the files written by  python -m src.step0y_online_exposure  and the cached SEC downloads in
 data/raw/web/regime/; they skip a check when a cached source is missing and never use the network.)
"""
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import step0y_online_exposure as ox

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "data" / "regime"
OPS = ["MGM", "CZR", "WYNN", "BYD", "RRR"]


@pytest.fixture(scope="module")
def pt():
    return pd.read_csv(REG / "online_exposure.csv", dtype={"public_date": str})


@pytest.fixture(scope="module")
def led():
    return pd.read_csv(REG / "online_exposure_facts.csv", dtype={"public_date": str, "filing_date": str})


@pytest.fixture(scope="module")
def asof():
    return pd.read_csv(REG / "in_person_share_daily.csv", parse_dates=["date"]).set_index("date")


# ------------------------------------------------------------------------------ the period table
def test_period_table_coverage(pt):
    fy = pt[pt["period_type"] == "FY"]
    assert sorted(fy["fiscal_label"].unique()) == [f"FY{y}" for y in range(2018, 2025)]
    assert fy.groupby("operator").size().to_dict() == {op: 7 for op in OPS}
    q = pt[pt["period_type"] == "Q"]
    assert set(q["operator"]) == {"CZR", "BYD"}                     # the only two with quarterly online revenue
    assert (q["use_in_asof_table"] == 0).all() and (fy["use_in_asof_table"] == 1).all()


def test_identities(pt):
    d = pt.dropna(subset=["online_rev_usd"])
    assert np.allclose(d["online_share"], d["online_rev_usd"] / d["total_gaming_rev_usd"], rtol=1e-12)
    assert np.allclose(d["in_person_share"], 1 - d["online_share"], rtol=1e-12)
    assert np.allclose(pt["total_gaming_rev_usd"], pt["gaming_line_usd"] + pt["equity_online_added_to_denominator_usd"]
                       + pt["separate_line_online_added_to_denominator_usd"], rtol=1e-12)
    # only MGM has an equity-method piece; only WYNN and BYD book online revenue outside the casino line
    assert set(pt.loc[pt["equity_online_added_to_denominator_usd"] > 0, "operator"]) == {"MGM"}
    assert set(pt.loc[pt["separate_line_online_added_to_denominator_usd"] > 0, "operator"]) == {"WYNN", "BYD"}


def test_shares_are_sane(pt):
    fy = pt[pt["period_type"] == "FY"].dropna(subset=["online_share"])
    assert fy["online_share"].between(0, 0.30).all()
    assert (pt.loc[pt["operator"] == "RRR", "online_share"] == 0).all()           # stated zero
    assert pt.loc[pt["operator"] == "RRR", "online_status"].eq("none_operated").all()
    # Caesars Digital's reported net revenue was negative in 2022Q1 - flagged, not hidden
    neg = pt[pt["online_share"] < 0]
    assert list(neg["fiscal_label"]) == ["2022Q1"] and list(neg["operator"]) == ["CZR"]
    assert "negative" in neg["notes"].iloc[0]


def test_known_values_against_the_filings(pt):
    """A few numbers read by eye from the filings (10-K income statements and segment notes)."""
    g = pt.set_index(["operator", "fiscal_label"])
    # MGM: casino line FY2020 $2,871.7m; BetMGM 50% = half of $178m NGR
    assert g.loc[("MGM", "FY2020"), "gaming_line_usd"] == pytest.approx(2_871_720_000, rel=1e-6)
    assert g.loc[("MGM", "FY2020"), "online_rev_usd"] == pytest.approx(89_000_000)
    assert g.loc[("MGM", "FY2022"), "online_rev_usd"] == pytest.approx(720_000_000)
    # MGM FY2023: LeoVegas ($432m) was not public until the FY2024 10-K, so it is an extra_ column, not in the share
    assert g.loc[("MGM", "FY2023"), "extra_online_rev_usd"] == pytest.approx(432_146_000)
    assert g.loc[("MGM", "FY2023"), "extra_online_public_date"] == "2025-02-18"
    # Caesars Digital segment net revenue
    assert g.loc[("CZR", "FY2021"), "online_rev_usd"] == pytest.approx(337_000_000)
    assert g.loc[("CZR", "FY2023"), "online_rev_usd"] == pytest.approx(973_000_000)
    # Wynn Interactive: 2020 $6.171m, 2021 $59.438m, 2022 $72.078m, 2023 $85.127m
    assert [g.loc[("WYNN", f"FY{y}"), "online_rev_usd"] for y in (2020, 2021, 2022, 2023)] == pytest.approx(
        [6_171_000, 59_438_000, 72_078_000, 85_127_000])
    # Boyd's Online segment: 2021 $172.5m .. 2023 $422.2m
    assert [g.loc[("BYD", f"FY{y}"), "online_rev_usd"] for y in (2021, 2022, 2023)] == pytest.approx(
        [172_518_000, 253_898_000, 422_211_000])
    assert g.loc[("WYNN", "FY2024"), "online_status"] == "ceased"


def test_public_dates(pt, led):
    assert (pt["public_date"] > pt["period_end"]).all()                                # never before the period ended
    assert (pt["public_date"] >= pt["gaming_line_filing_date"]).all()
    # FY2024 rows are public in 2025 -> not usable in the development sample
    assert (pt.loc[pt["fiscal_label"] == "FY2024", "dev_usable"] == 0).all()
    assert (pt.loc[pt["fiscal_label"] != "FY2024", "dev_usable"] == 1).all()
    assert (led["public_date"] > led["period_end"]).all()
    sec = led[led["source_type"].isin(["SEC", "SEC_text"])]
    assert sec["accession"].str.fullmatch(r"\d{10}-\d{2}-\d{6}").all()
    # the EDGAR URL contains the accession number without dashes
    assert all(a.replace("-", "") in u for a, u in zip(sec["accession"], sec["source_url"]))
    assert (sec["public_date"] == sec["filing_date"]).all()


# ------------------------------------------------------------------------------ SEC numbers: first filing + text
def _facts(op):
    parts = []
    for f in ox.FACTS_DIR.glob(f"{op}_*.csv"):
        d = pd.read_csv(f, keep_default_na=False)
        if len(d):
            d["accession"] = f.stem.split("_", 1)[1]
            parts.append(d)
    return pd.concat(parts, ignore_index=True)


def test_each_sec_number_is_stamped_with_the_earliest_filing_that_shows_it(led):
    if not list(ox.FACTS_DIR.glob("MGM_*.csv")):
        pytest.skip("parsed SEC facts not cached")
    filings = pd.concat([ox.list_filings(op) for op in OPS])
    date_of = dict(zip(filings["accessionNumber"], filings["filingDate"]))
    sec = led[led["source_type"] == "SEC"]
    for op in OPS:
        F = _facts(op)
        F["filingDate"] = F["accession"].map(date_of)
        for _, r in sec[sec["operator"] == op].iterrows():
            dims = r["dims"] if isinstance(r["dims"], str) else ""                 # an empty string reads back as NaN
            same = F[(F["dims"] == dims) & (F["start"] == r["period_start"]) & (F["end"] == r["period_end"])
                     & F["concept"].str.split(":").str[-1].isin(ox.CONCEPT_ORDER)]
            assert len(same), r["metric"]
            assert same["filingDate"].min() == r["filing_date"], (op, r["metric"], r["fiscal_label"])
            # and the stamped value is what that first filing says
            first = same[same["filingDate"] == r["filing_date"]]
            assert np.isclose(first["value"].astype(float), r["value_usd"]).any()


def test_sec_numbers_appear_in_the_filing_text(led):
    """The number as printed in the filing (thousands or millions) is found in the filing's own text."""
    rng = random.Random(3)
    sec = led[(led["source_type"] == "SEC") & (led["metric"].isin(["gaming_line", "online_segment"]))]
    sample = sec.sample(n=min(25, len(sec)), random_state=5)
    checked = 0
    for _, r in sample.iterrows():
        doc = r["source_url"].rsplit("/", 1)[-1]
        path = ox.SEC_DIR / f"{r['operator']}_{r['accession']}_{doc}"
        if not path.exists():
            continue
        text = ox.filing_text(r["operator"], r["accession"], doc)
        v = abs(r["value_usd"])
        printed = {f"{round(v / 1e3):,}", f"{round(v / 1e6):,}"}
        assert any(p in text for p in printed), (r["operator"], r["metric"], r["fiscal_label"], printed)
        checked += 1
    if checked == 0:
        pytest.skip("filings not cached")


def test_text_derived_and_company_release_quotes_are_in_their_sources():
    if not (ox.SEC_DIR / "WYNN_0001174922-22-000031_wynn-20211231.htm").exists():
        pytest.skip("filings not cached")
    assert ox.verify_quotes() == []


# ------------------------------------------------------------------------------ BetMGM is not an SEC number
def test_mgm_sec_filings_never_state_betmgm_revenue():
    s = pd.read_csv(REG / "mgm_betmgm_disclosure_scan.csv", keep_default_na=False)
    assert len(s) >= 50 and s["form"].isin(["10-K", "10-Q", "8-K (earnings release)"]).all()
    assert (s["form"] == "10-K").sum() == 7 and (s["form"] == "10-Q").sum() == 18
    assert s["betmgm_mentions"].astype(float).sum() > 400            # it does talk about BetMGM a lot ...
    hits = s[s["betmgm_revenue_dollar_hits"].astype(float) > 0]
    assert (hits["manual_review"] != "").all()                      # ... and every automatic hit was read by hand
    assert hits["manual_review"].str.startswith("false positive").all()


def test_betmgm_rows_are_flagged_as_non_sec(led):
    b = led[led["metric"].str.startswith("betmgm")]
    assert set(b["source_type"]) == {"company_release"} and (b["accession"].isna() | (b["accession"] == "")).all()
    half = b[b["metric"] == "betmgm_equity_share_50pct"].set_index("fiscal_label")["value_usd"]
    full = b[b["metric"] == "betmgm_net_revenue_100pct"].set_index("fiscal_label")["value_usd"]
    assert np.allclose(half, 0.5 * full[half.index])
    assert full["FY2022"] == pytest.approx(1.44e9) and full["FY2020"] == pytest.approx(178e6)


# ------------------------------------------------------------------------------ the as-of daily table
def _independent_in_person(led, op, t):
    """Slow, plain re-implementation of the primary rule using only rows public by date t:
    newest fiscal year whose gaming revenue AND online pieces are public (older year if the newest has no online
    figure yet); nothing public -> 1.0."""
    L = led[(led["operator"] == op) & (led["period_type"] == "FY") & (led["public_date"] <= t)]
    g = L[L["metric"] == "gaming_line"]
    g = g[g["fiscal_label"].isin([f"FY{y}" for y in range(2018, 2025)])].sort_values("period_end", ascending=False)
    for _, cur in g.iterrows():
        n = L[(L["fiscal_label"] == cur["fiscal_label"]) & L["role"].isin(ox.NUMERATOR_ROLES)]
        if op == "MGM":
            n = n[~((n["metric"] == "mgm_digital_leovegas") & (n["fiscal_label"] == "FY2022"))]
        if n.empty:
            continue
        extra = n.loc[n["role"].isin(["numerator_equity", "numerator_separate_line"]), "value_usd"].sum()
        share = n["value_usd"].sum() / (cur["value_usd"] + extra)
        return 1.0 - min(max(share, 0.0), 1.0)
    return 1.0


def test_asof_table_matches_an_independent_recomputation(asof, led):
    rnd = random.Random(21)
    days = [pd.Timestamp(d) for d in ("2021-03-03", "2021-03-04", "2022-03-02", "2022-03-03", "2024-02-22", "2024-02-23",
                                      "2024-02-25", "2024-12-31", "2023-01-26", "2023-02-23", "2023-02-24")]
    days += [pd.Timestamp("2015-01-01") + pd.Timedelta(days=rnd.randrange(0, 3650)) for _ in range(60)]
    for t in days:
        for op in OPS:
            assert asof.loc[t, f"{op}_in_person_share"] == pytest.approx(_independent_in_person(led, op, t.strftime("%Y-%m-%d"))), (t, op)


def test_asof_table_is_flat_until_a_number_is_public(asof):
    # no filing in the window is public before 2020-02-21, so every share is exactly 1 until then
    pre = asof.loc[:"2020-02-20"]
    assert (pre[[f"{op}_in_person_share" for op in OPS]] == 1.0).all().all()
    assert (pre["MGM_basis"] == "no_filing_yet").all()
    # the first change is MGM's, when the BetMGM FY2020 figure becomes public (2021-03-04)
    first_change = asof.index[(asof["MGM_in_person_share"] < 1.0)].min()
    assert first_change == pd.Timestamp("2021-03-04")
    assert asof.loc["2021-03-04", "MGM_in_person_share"] == pytest.approx(1 - 89e6 / (2_871_720_000 + 89e6), rel=1e-6)
    assert asof.loc["2021-03-03", "MGM_basis"] == "online_not_disclosed"
    # FY2021 gaming revenue is public 2022-02-25 but BetMGM's FY2021 figure only 2022-03-03: the real FY2020 share is kept
    assert asof.loc["2022-03-02", "MGM_period_used"] == "FY2020" and asof.loc["2022-03-03", "MGM_period_used"] == "FY2021"
    assert asof.loc["2022-03-02", "MGM_in_person_share"] == pytest.approx(asof.loc["2021-03-04", "MGM_in_person_share"])


def test_asof_table_stays_inside_the_development_sample(asof):
    assert asof.index.min() == pd.Timestamp("2015-01-01") and asof.index.max() == pd.Timestamp("2024-12-31")
    assert len(asof) == 3653 and asof.index.is_unique
    for c in [c for c in asof.columns if c.endswith("period_used") or c.endswith("period_used_latest")]:
        assert not asof[c].astype(str).str.contains("FY2024").any(), c   # FY2024 numbers are public in 2025: holdout


def test_scale_is_the_preregistered_ratio(asof):
    basket = (asof["MGM_in_person_share"] + asof["WYNN_in_person_share"]) / 2
    hedge = (asof["RRR_in_person_share"] + asof["BYD_in_person_share"]) / 2
    assert np.allclose(asof["scale_vs_rrr_byd_hedge"], (basket / hedge).clip(0.5, 1.5))
    assert np.allclose(asof["scale_vs_spy_hedge"], basket.clip(0.5, 1.5))
    assert asof["scale_vs_rrr_byd_hedge"].between(0.5, 1.5).all()
    # the effect is small: online shares are small and the hedge also carries online (Boyd)
    assert asof["scale_vs_rrr_byd_hedge"].min() > 0.90 and asof["scale_vs_rrr_byd_hedge"].max() < 1.05


def test_latest_period_series_is_never_less_informed_than_the_annual_one(asof):
    # a later period can only be used once it is public; both series are identical until the first quarterly figure
    same_until = asof.index[(asof["scale_vs_rrr_byd_hedge"] != asof["scale_vs_rrr_byd_hedge_latest"])].min()
    assert same_until >= pd.Timestamp("2021-08-04")                 # first Caesars Digital 10-Q figure (2021Q2 + 2020Q2)


# ------------------------------------------------------------------------------ context and offset
def test_national_context_numbers():
    n = pd.read_csv(REG / "national_online_context.csv")
    nj = n[(n["series"] == "NJ_DGE_monthly") & (n["metric"] == "nj_online_share_of_total_win")].set_index("period")["value"]
    assert nj["2020-04"] == pytest.approx(0.9685, abs=1e-3)          # casinos closed: online was ~97% of NJ win
    ann = n[(n["series"] == "NJ_DGE_annual") & (n["metric"] == "nj_online_share_of_total_win")].set_index("period")["value"]
    assert ann["2019"] < ann["2020"] and ann["2023"] > ann["2022"]
    assert "2024" not in ann.index and "2024-12" not in set(n["period"])        # published in January 2025: holdout
    off = n[(n["series"] == "NJ_DGE_annual") & (n["metric"] == "online_gain_over_landbased_loss_vs_2019")].set_index("period")["value"]
    assert off["2020"] == pytest.approx(0.416, abs=2e-3)
    aga = n[(n["series"] == "AGA_CY2020") & (n["metric"] == "online_gain_over_slot_table_loss")]["value"].iloc[0]
    assert aga == pytest.approx(0.128, abs=2e-3)
    # public dates never later than the development end
    assert pd.to_datetime(n["public_date"]).max() <= pd.Timestamp("2024-12-31")


def test_aga_constants_match_the_cached_tracker():
    import pymupdf
    path = ROOT / "data" / "raw" / "factors" / "online" / "aga_cgrt" / "2020Q4.pdf"
    if not path.exists():
        pytest.skip("AGA PDF not cached")
    text = re.sub(r"\s+", " ", "\n".join(pg.get_text() for pg in pymupdf.open(str(path))))
    for needle in ("$29.98B -31.3%", "$18.87B -33.8%", "$5.09B -39.4%", "$1.53B +68.9%", "$1.55B +198.9%"):
        assert needle in text


def test_offset_summary():
    o = pd.read_csv(REG / "online_offset_summary.csv").set_index(["entity", "comparison"])
    assert o.loc[("MGM", "FY2019->FY2020"), "online_offset_ratio"] == pytest.approx(0.0244, abs=5e-4)
    assert o.loc[("WYNN", "FY2019->FY2020"), "online_offset_ratio"] == pytest.approx(0.0018, abs=5e-4)
    assert o.loc[("MGM", "FY2019->FY2020"), "change_in_person_usd"] == pytest.approx(-3.646e9, rel=1e-3)
    assert np.isnan(o.loc[("CZR", "FY2019->FY2020"), "online_offset_ratio"])        # merger: in-person revenue rose
