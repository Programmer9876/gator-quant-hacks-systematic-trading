"""Independent tester for job "online_gambling" (data/factors/online_gambling_monthly.csv).

Re-fetches LIVE from the original publishers (not the builder's cache) and checks values, units,
coverage, the no-look-ahead public-date rule, and citations.
Sources:
  NJ Division of Gaming Enforcement | monthly "DGE Announces <Month> <Year> ... Revenue Results" |
    https://www.nj.gov/oag/ge/docs/Financials/PressRel<yyyy>/<Month><yyyy>.pdf (<=2020)
    https://www.nj.gov/oag/ge/docs/Financials/PressRelease<yyyy>/<Month><yyyy>.pdf (2021+) | accessed 2026-10-03
  American Gaming Association | Commercial Gaming Revenue Tracker (quarterly PDFs, URLs in the
    builder's AGA_QUARTERS dict) | accessed 2026-10-03
Run: python -m pytest -q tests/test_factor_online.py
"""
import random
import re
from pathlib import Path

import pandas as pd
import pymupdf
import pytest
import requests

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data/factors/online_gambling_monthly.csv"
SCRIPT = ROOT / "src/step0v_online_gambling.py"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]

df = pd.read_csv(CSV, parse_dates=["month"])


def live_pdf_text(url):
    r = requests.get(url, headers=UA, timeout=40)
    assert r.status_code == 200, (url, r.status_code)
    doc = pymupdf.open(stream=r.content, filetype="pdf")
    return "\n".join(p.get_text() for p in doc)


def aga_sources():
    """_source_urls.csv has unquoted commas in its notes column (malformed CSV -- itself a
    finding), so take only the first 3 fields of each line."""
    lines = (ROOT / "data/raw/factors/online/aga_cgrt/_source_urls.csv").read_text().splitlines()[1:]
    return pd.DataFrame([l.split(",")[:3] for l in lines if l.strip()],
                        columns=["cached_file", "quarter", "source_url"])


def nj_live(ts):
    y, name = ts.year, MONTHS[ts.month - 1]
    folder = f"PressRel{y}" if y <= 2020 else f"PressRelease{y}"
    return live_pdf_text(f"https://www.nj.gov/oag/ge/docs/Financials/{folder}/{name}{y}.pdf")


# ---------------------------------------------------------------- 1. live re-fetch of 5 months
def test_five_random_nj_months_match_live():
    rows = df[df.nj_igaming_win.notna()].sample(5, random_state=random.randint(0, 99999))
    for _, r in rows.iterrows():
        t = nj_live(r.month)
        # iGaming win: first "$X million" after the label in the prose (independent regex)
        m = re.search(r"Internet\s+Gaming\s+Win.{0,200}?\$\s*([\d.]+)\s*million", t, re.S)
        live_ig = float(m.group(1)) * 1e6
        # release date from the dateline
        d = re.search(r"For Immediate Release:?\s*([A-Za-z]+\s+\d{1,2},?\s*\d{4})", t)
        print(r.month.date(), r.nj_igaming_win, live_ig, d.group(1) if d else None,
              r.nj_igaming_win__public, r.nj_release_date_type)
        assert abs(live_ig - r.nj_igaming_win) < 1e5                    # units = USD
        if r.nj_release_date_type == "actual":
            assert pd.Timestamp(d.group(1)) == pd.Timestamp(r.nj_igaming_win__public)
        # online handle row of the handle table (monthly column), when present
        h = re.search(r"Internet\s+\(On-[Ll]ine\)\s+Sports\s+Wagering\s*\$?\s*([\d,]+)", t)
        if h and pd.notna(r.nj_online_sports_handle):
            assert float(h.group(1).replace(",", "")) == r.nj_online_sports_handle


def test_aga_quarters_match_live_pdfs():
    """Every AGA level in the CSV must appear verbatim in the live AGA PDF it cites."""
    src = aga_sources()
    for _, s in src.iterrows():
        y, q = int(s.quarter[:4]), int(s.quarter[-1])
        row = df[(df.month.dt.year == y) & (df.month.dt.quarter == q)].iloc[0]
        txt = re.sub(r"\s+", " ", live_pdf_text(s.source_url))
        for col in ["us_igaming_rev_q", "us_sports_betting_rev_q"]:
            v = row[col]
            if pd.isna(v):
                continue
            pats = [f"${v/1e9:.2f}B", f"${v/1e9:.2f} billion", f"${v/1e6:.1f}M", f"${v/1e6:.1f} million"]
            assert any(p in txt for p in pats), (s.quarter, col, v)
        # quarter -> its 3 months, all with the same public date
        qrows = df[(df.month.dt.year == y) & (df.month.dt.quarter == q)]
        assert len(qrows) == 3 and qrows.us_online_share_q__public.nunique() == 1


# ---------------------------------------------------------------- 2. validation anchors
def test_nj_igaming_annual_totals():
    a = df.groupby(df.month.dt.year).nj_igaming_win.sum() / 1e9
    assert abs(a[2023] - 1.92) < 0.01 and abs(a[2024] - 2.39) < 0.01
    t = nj_live(pd.Timestamp("2024-12-01"))                             # DGE's own CY statement
    assert re.search(r"\$2\.39\s+billion", t) and re.search(r"\$1\.92\s+billion", t)


def test_nj_components_add_to_total():
    """Total Gaming Revenue = Casino Win + Internet Gaming Win + Sports Wagering Revenue."""
    s = df.nj_casino_win + df.nj_igaming_win + df.nj_sports_wagering_rev.fillna(0)
    bad = df.loc[(s - df.nj_total_gaming_rev).abs() > 0.25e6,
                 ["month", "nj_casino_win", "nj_igaming_win", "nj_total_gaming_rev"]]
    assert bad.empty, f"identity broken (wrong casino win parsed):\n{bad}"


# ---------------------------------------------------------------- 3. units / ranges
def test_units_and_ranges():
    assert df.nj_igaming_win.dropna().between(1e7, 5e8).all()           # $ per month
    assert df.nj_online_sports_handle.dropna().between(1e7, 3e9).all()
    assert df.nj_online_share_of_total_win.dropna().between(0, 1).all()  # fraction
    assert df.us_online_share_q.dropna().between(5, 40).all()           # percent (NB: != NJ unit)
    assert df.us_igaming_rev_q.dropna().between(1e8, 1e10).all()        # $ per quarter
    assert (df.category == "draw_away").all()
    assert df.loc[df.nj_igaming_win.notna(), "source"].str.contains("Gaming Enforcement").all()


def test_yoy_consistent():
    y = df.set_index("month").nj_igaming_win
    calc = y / y.shift(12) - 1
    assert (calc - df.set_index("month").nj_igaming_win_yoy).abs().max() < 1e-9


# ---------------------------------------------------------------- 4. coverage
def test_coverage():
    assert df.month.min() == pd.Timestamp("2015-01-01")
    assert (df.month.diff().dropna().dt.days.between(28, 31)).all()
    ig = df[df.month.between("2016-01-01", "2026-08-01")]
    assert ig.nj_igaming_win.notna().all()


def test_online_handle_covers_latest_releases():
    """DGE still publishes the retail/online handle split in 2025-2026 releases (row 'Online'),
    so nj_online_sports_handle should not stop at 2024-12."""
    t = nj_live(pd.Timestamp("2025-01-01"))
    m = re.search(r"Monthly Handle.*?\nOnline\n\s*([\d,]+)", t, re.S)
    assert m, "handle table not found in live Jan-2025 release"
    row = df[df.month == "2025-01-01"].iloc[0]
    assert pd.notna(row.nj_online_sports_handle), \
        f"Jan-2025 online handle {m.group(1)} is published but NaN in CSV"


# ---------------------------------------------------------------- 5. no look-ahead
def test_no_lookahead():
    month_end = df.month + pd.offsets.MonthEnd(0)
    today = pd.Timestamp.today().normalize()
    for c in [c for c in df.columns if c.endswith("__public")]:
        base = c[: -len("__public")]
        v = df[base].notna()
        pub = pd.to_datetime(df.loc[v, c])
        assert pub.notna().all(), c                                    # every value is dated
        assert (pub > month_end[v]).all(), c                            # never before month closes
        assert (pub <= today).all(), c


# ---------------------------------------------------------------- 6. citations
def test_sources_cited_in_script():
    s = SCRIPT.read_text(encoding="utf-8")
    for k in ["nj.gov/oag/ge", "americangaming.org", "gaming.nv.gov", "accessed 2026-10-03",
              "public NJ state government record"]:
        assert k in s, k
    src = aga_sources()
    for u in src.source_url:
        assert u in s, u
