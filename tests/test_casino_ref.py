"""
Independent tester checks for job "ref" (src/step0m_reference_data.py outputs):
  data/ref/faa_registry.csv, data/ref/airports.csv, data/ref/operator_categories.csv

Everything is re-derived from the RAW cached downloads (data/raw/web/...) with
our own code, not by calling the builder's functions (except the bizjet test,
which deliberately exercises the builder's classify_bizjet heuristic).

Sources used by these tests (same as the builder's):
  - U.S. FAA, Releasable Aircraft Database, https://registry.faa.gov/database/ReleasableAircraft.zip
    (accessed 2026-10-03, US Government public data)
  - OurAirports, airports.csv, https://davidmegginson.github.io/ourairports-data/airports.csv
    (accessed 2026-10-03, public domain)

Run:  python -m pytest tests/test_casino_ref.py -q
"""
import re
import zipfile
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "data" / "ref"
FAA_ZIP = ROOT / "data" / "raw" / "web" / "faa_releasable_aircraft.zip"
AIRPORTS_RAW = ROOT / "data" / "raw" / "web" / "ourairports_airports.csv"
SCRIPT = ROOT / "src" / "step0m_reference_data.py"

pytestmark = pytest.mark.skipif(
    not (FAA_ZIP.exists() and (REF / "faa_registry.csv").exists()),
    reason="reference data not built yet",
)


def _read_faa(name):
    """Read one FAA txt table from the zip, strip padding, drop trailing empty col."""
    with zipfile.ZipFile(FAA_ZIP) as z, z.open(name) as f:
        df = pd.read_csv(f, dtype=str, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    df = df.loc[:, [c for c in df.columns if c and not c.startswith("Unnamed")]]
    for c in df.columns:
        df[c] = df[c].str.strip()
    return df


@pytest.fixture(scope="module")
def master():
    return _read_faa("MASTER.txt")


@pytest.fixture(scope="module")
def acftref():
    return _read_faa("ACFTREF.txt")


@pytest.fixture(scope="module")
def registry():
    return pd.read_csv(REF / "faa_registry.csv", dtype=str, keep_default_na=False)


@pytest.fixture(scope="module")
def opcat():
    return pd.read_csv(REF / "operator_categories.csv", dtype=str, keep_default_na=False)


# ---------------------------------------------------------------- FAA registry
def test_registry_columns_exact(registry):
    assert list(registry.columns) == [
        "n_number", "mode_s_code_hex", "mfr_model_code", "manufacturer", "model",
        "type_registrant", "registrant_name", "city", "state", "year_mfr",
        "type_aircraft", "type_engine", "no_seats",
    ]


def test_registry_rowcount_matches_raw(registry, master):
    assert len(registry) == len(master)


def test_mode_s_hex_lowercase_unique_and_equals_octal(registry, master):
    hx = registry["mode_s_code_hex"]
    assert hx.str.fullmatch(r"[0-9a-f]{6}").all()
    assert hx.is_unique
    # independent check: hex must equal the FAA's octal MODE S CODE
    m = master.dropna(subset=["MODE S CODE", "MODE S CODE HEX"])
    assert (m["MODE S CODE"].map(lambda s: int(s, 8)) == m["MODE S CODE HEX"].map(lambda s: int(s, 16))).all()
    # all US civil icao24 are in the a00001..adf7c7 block
    ints = hx.map(lambda s: int(s, 16))
    assert ints.between(0xA00001, 0xADF7C7).all()


def test_type_registrant_decode_matches_raw(registry, master):
    decode = {"1": "Individual", "2": "Partnership", "3": "Corporation", "4": "Co-Owned",
              "5": "Government", "7": "LLC", "8": "Non-Citizen Corporation",
              "9": "Non-Citizen Co-Owned"}
    raw = master["TYPE REGISTRANT"].map(decode).fillna("Unknown")
    assert raw.value_counts().to_dict() == registry["type_registrant"].value_counts().to_dict()
    assert registry["type_registrant"].value_counts()["Individual"] == 129_997


def test_random_sample_rederived_from_raw(registry, master, acftref):
    ref = acftref.drop_duplicates("CODE").set_index("CODE")
    reg = registry.set_index("n_number")
    sample = master.sample(500, random_state=1)
    for _, r in sample.iterrows():
        o = reg.loc[r["N-NUMBER"]]
        assert o["mode_s_code_hex"] == r["MODE S CODE HEX"].lower()
        assert o["registrant_name"] == (r["NAME"] or "")
        assert o["state"] == (r["STATE"] if isinstance(r["STATE"], str) else "")
        assert o["type_engine"] == r["TYPE ENGINE"]
        a = ref.loc[r["MFR MDL CODE"]]
        assert o["manufacturer"] == a["MFR"] and o["model"] == a["MODEL"]
        assert float(o["no_seats"]) == float(a["NO-SEATS"])


def test_n_number_has_no_leading_N_convention(registry):
    # documented convention: raw FAA style, no 'N' prefix
    assert registry["n_number"].str.match(r"^[0-9]").all()


# ---------------------------------------------------------------- airports
def test_airports_slim_and_vegas_rows():
    ap = pd.read_csv(REF / "airports.csv", dtype={"iata": str})
    raw = pd.read_csv(AIRPORTS_RAW, dtype=str)
    assert list(ap.columns) == ["ident", "iata", "type", "name", "lat", "lon", "iso_country", "municipality"]
    assert len(ap) == len(raw) and ap["ident"].is_unique
    v = ap.set_index("ident")
    for ident, iata, lat, lon in [("KLAS", "LAS", 36.08, -115.15), ("KHND", "HSH", 35.97, -115.13),
                                  ("KVGT", "VGT", 36.21, -115.19)]:
        assert v.loc[ident, "iata"] == iata
        assert abs(v.loc[ident, "lat"] - lat) < 0.02 and abs(v.loc[ident, "lon"] - lon) < 0.02


# ---------------------------------------------------------------- operator categories
REQUIRED_CATS = {"air_tour", "flight_school", "cargo_feeder", "airline", "medical",
                 "government_military", "fractional_charter", "casino_operator",
                 "corporate", "individual/trust"}


def test_opcat_structure(opcat):
    assert list(opcat.columns) == ["category", "match_field", "pattern", "example", "note"]
    assert set(opcat["category"]) == REQUIRED_CATS
    assert (opcat["note"].str.len() > 0).all()
    for p in opcat["pattern"]:
        re.compile(p, re.I)


def test_opcat_required_named_operators_covered(opcat):
    names = ["Maverick Helicopters", "Papillon", "Grand Canyon Airlines", "Scenic Airlines",
             "Vision Airlines", "Sundance Helicopters", "FedEx", "UPS", "Ameriflight",
             "Care Flight", "Mercy Air", "REACH Air Medical Services", "NetJets", "Flexjet", "Wheels Up", "VistaJet",
             "Jet Edge", "Jet Linx", "Solairus", "Clay Lacy", "Executive Jet Management",
             "PlaneSense", "Volato", "JSX", "Mayo Aviation", "Wells Fargo Trust Co Trustee",
             "Bank of Utah Trustee"]
    pats = [re.compile(p, re.I) for p in opcat["pattern"]]
    missing = [n for n in names if not any(p.search(n) for p in pats)]
    assert not missing, missing


def test_opcat_patterns_can_match_their_declared_field(opcat, registry):
    """A row whose match_field is a faa_registry column must be able to match a
    value in that column. type_registrant is stored DECODED ('Individual'), so
    a pattern like '^1$' never matches."""
    dead = []
    for _, r in opcat.iterrows():
        if r["match_field"] in registry.columns and r["match_field"] != "registrant_name":
            if not registry[r["match_field"]].str.contains(r["pattern"], regex=True, case=False).any():
                dead.append((r["match_field"], r["pattern"]))
    assert not dead, f"patterns that can never match faa_registry.csv: {dead}"


def _casino_mask(registry, opcat):
    rows = opcat[(opcat["category"] == "casino_operator") & (opcat["match_field"] == "registrant_name")]
    m = pd.Series(False, index=registry.index)
    for p in rows["pattern"]:
        m |= registry["registrant_name"].str.contains(p, regex=True, case=False)
    return m


def test_casino_confirmed_n_numbers_present(registry, opcat):
    hit = registry.loc[_casino_mask(registry, opcat), "n_number"]
    expected = {"881CE", "883CE", "887CE", "889CE", "336LS", "337LS", "338LS", "339LS",
                "885LS", "889LS", "33BG", "721MM", "781MM", "782MM", "783MM", "784MM",
                "785MM", "786MM"}
    assert expected <= set(hit)
    # and the Las-Vegas-shell hits are all Las Vegas NV (no false positives
    # there). EXCEPTION: the Seminole Tribe of Florida -- Hard Rock
    # International's owner, added per tester feedback so Hard Rock is no
    # longer wrongly reported as "not found" -- is legitimately based in
    # Hollywood/Davie FL, not Las Vegas NV, so it is excluded from this
    # specific geography check (its own aircraft are asserted separately in
    # test_hard_rock_parent_seminole_tribe_considered).
    sub = registry[_casino_mask(registry, opcat) & ~registry["registrant_name"].str.contains("SEMINOLE TRIBE", case=False)]
    assert (sub["state"] == "NV").all() and (sub["city"] == "LAS VEGAS").all()


def test_casino_patterns_cover_aircraft_at_casino_hq_addresses(registry, opcat, master):
    """Independent search by HQ street address (not by name): aircraft registered
    at a casino company's HQ under a casino-company name must be covered.
      - N2BG 'CALIFORNIA HOTEL AND CASINO', 6465 S Rainbow Blvd = Boyd Gaming HQ
        (California Hotel and Casino is Boyd's long-standing operating subsidiary)."""
    hq = master[(master["STREET"].fillna("").str.contains("6465 S RAINBOW|1 CAESARS PALACE|6385 S RAINBOW BLVD STE 500"))
                & master["NAME"].str.contains("CASINO|RESORT|GAMING|CEOC")]
    covered = set(registry.loc[_casino_mask(registry, opcat), "n_number"])
    missing = sorted(set(hq["N-NUMBER"]) - covered)
    assert not missing, f"casino-HQ registrations not covered by casino_operator patterns: {missing}"


def test_hard_rock_parent_seminole_tribe_considered(registry, opcat):
    """Hard Rock International is owned by the Seminole Tribe of Florida; the
    tribe registers jets (N126HR G550, N71HR/N307HR G280, N857ST G-IV). The
    builder states Hard Rock was 'not found' -- the casino patterns should
    at least cover (or explicitly document) these."""
    covered = set(registry.loc[_casino_mask(registry, opcat), "n_number"])
    tribe = set(registry.loc[registry["registrant_name"].str.contains("SEMINOLE TRIBE"), "n_number"])
    documented = opcat["note"].str.contains("SEMINOLE TRIBE", case=False).any()
    assert tribe <= covered or documented, f"Seminole Tribe (Hard Rock parent) aircraft not handled: {sorted(tribe)}"


# ---------------------------------------------------------------- bizjet proxy
def test_bizjet_proxy_flags_common_bizjets(acftref):
    from src.step0m_reference_data import classify_bizjet
    flag = classify_bizjet(acftref)
    a = acftref.assign(flag=flag)
    probes = [("GULFSTREAM AEROSPACE", "GV-SP (G550)"), ("GULFSTREAM AEROSPACE CORP", "GVI (G650ER)"),
              ("GULFSTREAM AEROSPACE CORP", "GVII-G500"), ("BOMBARDIER INC", "BD-100-1A10"),
              ("BOMBARDIER INC", "BD-700-1A11"), ("EMBRAER SA", "EMB-550"),
              ("EMBRAER EXECUTIVE AIRCRAFT INC", "EMB-505"), ("TEXTRON AVIATION INC", "680A"),
              ("PILATUS AIRCRAFT LTD", "PC-24")]
    missed = []
    for mfr, model in probes:
        rows = a[(a["MFR"] == mfr) & (a["MODEL"] == model)]
        assert len(rows), (mfr, model)
        if not rows["flag"].any():
            missed.append(f"{mfr} {model}")
    assert not missed, f"bizjet proxy misses: {missed}"


# ---------------------------------------------------------------- provenance
def test_sources_cited_in_script_header():
    head = SCRIPT.read_text(encoding="utf-8")[:4000]
    assert "https://registry.faa.gov/database/ReleasableAircraft.zip" in head
    assert "https://davidmegginson.github.io/ourairports-data/airports.csv" in head
    assert "2026-10-03" in head and "public domain" in head.lower()
    assert "CURRENT snapshot" in head


# =============================================================================
# ROUND-2 independent tester checks (added 2026-10-03). Re-derived from the raw
# FAA zip / OurAirports CSV with our own code; same sources as cited above.
# =============================================================================
def test_r2_full_column_equality_with_raw(registry, master, acftref):
    """Not a sample: every row/column of faa_registry.csv must equal the raw
    MASTER.txt (+ ACFTREF.txt join) value."""
    ref = acftref.drop_duplicates("CODE").set_index("CODE")
    m = master.set_index("N-NUMBER")
    r = registry.set_index("n_number").loc[m.index]
    raw = {
        "mode_s_code_hex": m["MODE S CODE HEX"].str.lower(),
        "mfr_model_code": m["MFR MDL CODE"],
        "manufacturer": m["MFR MDL CODE"].map(ref["MFR"]),
        "model": m["MFR MDL CODE"].map(ref["MODEL"]),
        "registrant_name": m["NAME"],
        "city": m["CITY"], "state": m["STATE"], "year_mfr": m["YEAR MFR"],
        "type_aircraft": m["TYPE AIRCRAFT"], "type_engine": m["TYPE ENGINE"],
    }
    bad = {}
    for col, s in raw.items():
        diff = (r[col].fillna("") != s.fillna("").values).sum()
        if diff:
            bad[col] = int(diff)
    seats_raw = pd.to_numeric(m["MFR MDL CODE"].map(ref["NO-SEATS"]), errors="coerce")
    seats_out = pd.to_numeric(r["no_seats"], errors="coerce")
    if not ((seats_raw.values == seats_out.values) | (seats_raw.isna().values & seats_out.isna().values)).all():
        bad["no_seats"] = "mismatch"
    assert not bad, bad
    assert registry["n_number"].is_unique


def test_r2_casino_hit_set_exact_no_false_positives(registry, opcat):
    """The full set of registry rows hit by ANY casino_operator pattern must be
    exactly the confirmed list (guards the broad patterns -- CAESARS..., HARD
    ROCK..., GENTING, CIRCA..., MGM... -- against silently catching unrelated
    registrants such as 'MGM AVIATION LLC' (Montara CA) or 'HARD ROCK INC')."""
    hit = set(registry.loc[_casino_mask(registry, opcat), "n_number"])
    expected = {"881CE", "883CE", "887CE", "889CE",                       # Caesars (CEOC LLC)
                "336LS", "337LS", "338LS", "339LS", "885LS", "889LS",     # Las Vegas Sands
                "33BG", "2BG",                                            # Boyd
                "721MM", "781MM", "782MM", "783MM", "784MM", "785MM", "786MM",  # MGM shells
                "126HR", "71HR", "307HR", "857ST", "50HR", "57HR", "72HR"}      # Seminole/Hard Rock
    assert hit == expected, {"extra": sorted(hit - expected), "missing": sorted(expected - hit)}


def test_r2_unconfirmed_casino_rows_really_match_nothing(registry, opcat):
    """Rows whose note says UNCONFIRMED / NOT found must indeed have zero hits in
    the registry (so the notes are truthful about the data)."""
    rows = opcat[(opcat["category"] == "casino_operator")
                 & opcat["note"].str.contains(r"^(?:UNCONFIRMED|NOT found)", regex=True)]
    assert len(rows) >= 6
    live = {r["pattern"]: int(registry["registrant_name"].str.contains(r["pattern"], regex=True, case=False).sum())
            for _, r in rows.iterrows()}
    assert all(v == 0 for v in live.values()), live


def test_r2_confirmed_casino_rows_match_their_stated_counts(registry, opcat):
    """Each CONFIRMED casino row must hit at least one aircraft, and every
    N-number quoted in its note must be among its hits."""
    rows = opcat[(opcat["category"] == "casino_operator") & opcat["note"].str.startswith("CONFIRMED")]
    assert len(rows) == 6
    for _, r in rows.iterrows():
        hits = set(registry.loc[registry["registrant_name"].str.contains(r["pattern"], regex=True, case=False), "n_number"])
        assert hits, r["pattern"]
        quoted = {q.lstrip("N") for q in re.findall(r"\bN?(\d{1,5}[A-Z]{1,2})\b", r["note"])}
        assert quoted <= hits, (r["pattern"], sorted(quoted - hits))


def test_r2_operator_csv_equals_script_rows(opcat):
    from src.step0m_reference_data import OPERATOR_CATEGORY_ROWS
    exp = pd.DataFrame(OPERATOR_CATEGORY_ROWS, columns=["category", "match_field", "pattern", "example", "note"])
    pd.testing.assert_frame_equal(opcat.reset_index(drop=True), exp.fillna(""), check_dtype=False)
    assert set(opcat["match_field"]) <= {"ownOp", "registrant_name", "callsign_prefix", "type_registrant"}


def test_r2_named_operator_patterns_do_not_cross_categories(opcat):
    """A named operator (example string) should not be claimed by a pattern of a
    DIFFERENT specific category (corporate / individual/trust catch-alls excluded)."""
    specific = opcat[~opcat["category"].isin(["corporate", "individual/trust"])]
    probes = {"NetJets Aviation": "fractional_charter", "Maverick Helicopters": "air_tour",
              "Ameriflight LLC": "cargo_feeder", "Southwest Airlines Co": "airline",
              "Mercy Air": "medical", "CEOC LLC": "casino_operator",
              "Las Vegas Sands Corp": "casino_operator", "Seminole Tribe of Florida": "casino_operator"}
    for name, cat in probes.items():
        cats = {r["category"] for _, r in specific.iterrows() if re.search(r["pattern"], name, re.I)}
        assert cats == {cat}, (name, cats)


def test_r2_bizjet_proxy_sane(acftref, master):
    """Proxy is validation-only, but it must not flag airliners/regional jets
    (shared CL-600 / EMB code families) and must stay near ~17k aircraft."""
    from src.step0m_reference_data import classify_bizjet
    a = acftref.assign(flag=classify_bizjet(acftref))
    f = a[a["flag"]]
    assert f["TYPE-ENG"].isin(["4", "5"]).all()
    assert pd.to_numeric(f["NO-SEATS"]).between(1, 39).all()
    for airliner in ["CL-600-2B19", "CL-600-2C10", "CL-600-2D24", "CL-600-2E25", "EMB-145LR", "ERJ 170-200 LR"]:
        assert not f["MODEL"].eq(airliner).any(), airliner
    n = master["MFR MDL CODE"].isin(set(f["CODE"])).sum()
    assert 15_000 < n < 20_000, n


def test_r2_airports_full_equality_with_raw():
    ap = pd.read_csv(REF / "airports.csv", dtype=str, keep_default_na=False)
    raw = pd.read_csv(AIRPORTS_RAW, dtype=str, keep_default_na=False)
    for out_c, raw_c in [("ident", "ident"), ("iata", "iata_code"), ("type", "type"), ("name", "name"),
                         ("municipality", "municipality")]:
        assert (ap[out_c].values == raw[raw_c].values).all(), out_c
    for out_c, raw_c in [("lat", "latitude_deg"), ("lon", "longitude_deg")]:
        d = (pd.to_numeric(ap[out_c]) - pd.to_numeric(raw[raw_c])).abs()
        assert (d.fillna(0) < 1e-9).all(), out_c


def test_r2_script_records_snapshot_and_join_caveats():
    txt = SCRIPT.read_text(encoding="utf-8")
    assert "LIMITATION" in txt and "AS OF THE DAY THIS SCRIPT RAN" in txt
    assert "never on `iata`" in txt          # KHND iata is HSH, not HND
    assert "NO leading \"N\"" in txt          # n_number join convention


@pytest.mark.xfail(strict=True, reason="KNOWN non-blocking defect: build_airports() reads OurAirports with "
                   "pandas' default NA parsing, so Namibia's iso_country 'NA' (303 airports) is written blank. "
                   "Fix: pd.read_csv(..., keep_default_na=False). Irrelevant to the Vegas airports.")
def test_r2_airports_iso_country_namibia_preserved():
    ap = pd.read_csv(REF / "airports.csv", dtype=str, keep_default_na=False)
    raw = pd.read_csv(AIRPORTS_RAW, dtype=str, keep_default_na=False)
    assert (ap["iso_country"].values == raw["iso_country"].values).all()
