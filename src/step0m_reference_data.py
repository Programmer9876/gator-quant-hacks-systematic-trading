"""
step0m_reference_data.py

Reference data for classifying aircraft and operators in the "casino-plane" model
(notes/ANALYSIS_PLAN.md, section "Casino-plane model"). This script owns
data/ref/* (except data/ref/type_class_map.csv, which a different workflow owns)
and does NOT touch any other file in the project.

Sources (publisher, title, URL, licence, date accessed 2026-10-03):
  1) FAA Releasable Aircraft Database -- U.S. Federal Aviation Administration,
     "Releasable Aircraft Database" (MASTER.txt = registrations, ACFTREF.txt =
     aircraft reference/model table), https://registry.faa.gov/database/ReleasableAircraft.zip
     US Government public data, no licence restriction. This is a CURRENT snapshot
     (today's ownership), not a historical-by-date registry -- see LIMITATION below.
  2) OurAirports -- David Megginson, "Airports" (airports.csv),
     https://davidmegginson.github.io/ourairports-data/airports.csv
     Public domain (OurAirports places its data in the public domain).
  3) data/ref/operator_categories.csv is HAND-CURATED by us (not downloaded). The
     casino_operator entries were found by grep-searching the FAA registry NAME
     field for each operator named in notes/ANALYSIS_PLAN.md -- see the "casino
     operator search" validation output below for exactly what was and was not
     found, and the source note in the CSV itself for the reasoning per row.

Writes:
  data/ref/faa_registry.csv        n_number, mode_s_code_hex, mfr_model_code,
                                    manufacturer, model, type_registrant (decoded),
                                    registrant_name, city, state, year_mfr,
                                    type_aircraft, type_engine, no_seats
  data/ref/airports.csv            ident, iata, type, name, lat, lon, iso_country,
                                    municipality
  data/ref/operator_categories.csv category, match_field, pattern (regex),
                                    example, note

Downloads are cached under data/raw/web/ (gitignored) so re-running this script
is instant and does not re-hit the network; delete the cache file to force a
fresh pull. Everything here fits comfortably in memory (largest file ~195 MB),
so no chunking is needed (unlike the 479 MB TFMSC file another workflow owns).

LIMITATION (read before using faa_registry.csv): the FAA registry is a snapshot
of registrations AS OF THE DAY THIS SCRIPT RAN, not a historical record. An
aircraft's owner/operator in 2016 may differ from what this file says. Also,
several large operators (MGM Resorts, Wynn Resorts, Station Casinos/Red Rock
Resorts, Resorts World, Fontainebleau, Circa, Golden Entertainment) do NOT
register jets under their own corporate name at all; Hard Rock International
likewise has no aircraft under a "Hard Rock" name but IS found once you search
by its owner, the Seminole Tribe of Florida -- see operator_categories.csv and
the validation output for exactly which casino operators WERE and were NOT
found, and under what name.

NOTE: casino_operator patterns match on registrant_name alone, so they can hit
non-jet equipment registered to the same shell (e.g. MIRAGE RESORTS LLC owns a
DJI drone, N784MM) -- always AND with type_aircraft/type_engine downstream.
Also worth a documented look (not auto-tagged casino_operator, unconfirmed
links): N108MS "YONA AVIATION II LLC" (737-7BC) and N804MS "INTERFACE
OPERATIONS LLC" (767-3P6), both registered at LVS's 5500 Haven St hangar and
plausibly Adelson-family personal aircraft, not LVS corporate aircraft.

NOTE on n_number format: faa_registry.csv keeps the raw FAA MASTER.txt
convention of NO leading "N" (e.g. "336LS", not "N336LS"). ADS-B registration
fields (e.g. the "r" field in globe_history trace files) normally DO include
the "N" -- strip it (or add one here) before joining on n_number.

NOTE for downstream airport joins (data/ref/airports.csv): OurAirports' iata
column is NOT the same as the FAA LID used elsewhere in this project -- KHND's
iata is "HSH" (the string "HND" is Tokyo Haneda), and KPBI/KSDL likewise have
unrelated iata codes. Always join airports.csv on `ident` (the ICAO code,
e.g. KLAS/KHND/KVGT), never on `iata`.
"""

import re
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

from src.config import DATA, RAW_WEB

REF = DATA / "ref"
REF.mkdir(parents=True, exist_ok=True)

FAA_REGISTRY_URL = "https://registry.faa.gov/database/ReleasableAircraft.zip"
OURAIRPORTS_URL = "https://davidmegginson.github.io/ourairports-data/airports.csv"

FAA_ZIP_CACHE = RAW_WEB / "faa_releasable_aircraft.zip"
AIRPORTS_CACHE = RAW_WEB / "ourairports_airports.csv"

# registry.faa.gov (Akamai) returns 403/503 to requests with no / a non-browser
# User-Agent; a normal browser UA works fine. Verified 2026-10-03.
BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}


def download(url: str, dest: Path, headers=None, retries: int = 4, timeout: int = 180) -> None:
    """Stream-download url to dest, skipping if dest already exists (resumable
    across runs -- this script is cheap to re-run but the FAA zip is 70+ MB so
    we still don't want to re-fetch it every time)."""
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [cache] {dest.name} already present ({dest.stat().st_size:,} bytes) -- skip download")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            print(f"  downloading {url} (attempt {attempt}/{retries}) ...")
            with requests.get(url, headers=headers, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)
            tmp.rename(dest)
            print(f"  saved {dest} ({dest.stat().st_size:,} bytes)")
            return
        except Exception as e:  # noqa: BLE001 - we want to retry on anything and report it
            last_err = e
            print(f"  attempt {attempt} failed: {e}")
            if tmp.exists():
                tmp.unlink()
            time.sleep(3)
    raise RuntimeError(f"failed to download {url} after {retries} attempts: {last_err}")


# --------------------------------------------------------------------------
# 1) FAA Releasable Aircraft Registry -> data/ref/faa_registry.csv
# --------------------------------------------------------------------------

# FAA MASTER.txt TYPE REGISTRANT codes (per the owner's spec; code "6" is not
# currently assigned by the FAA and does not appear in the live file).
TYPE_REGISTRANT_MAP = {
    "1": "Individual",
    "2": "Partnership",
    "3": "Corporation",
    "4": "Co-Owned",
    "5": "Government",
    "7": "LLC",
    "8": "Non-Citizen Corporation",
    "9": "Non-Citizen Co-Owned",
}


def build_faa_registry() -> pd.DataFrame:
    download(FAA_REGISTRY_URL, FAA_ZIP_CACHE, headers=BROWSER_HEADERS)

    with zipfile.ZipFile(FAA_ZIP_CACHE) as z:
        with z.open("MASTER.txt") as f:
            master = pd.read_csv(f, dtype=str, encoding="utf-8-sig")
        with z.open("ACFTREF.txt") as f:
            acftref = pd.read_csv(f, dtype=str, encoding="utf-8-sig")

    # Every field is fixed-width padded with spaces; the FAA also appends a
    # trailing comma after the last column, which pandas turns into a spurious
    # all-NaN column -- strip whitespace and drop it.
    master.columns = [c.strip() for c in master.columns]
    acftref.columns = [c.strip() for c in acftref.columns]
    master = master.loc[:, [c for c in master.columns if c and not c.startswith("Unnamed")]]
    acftref = acftref.loc[:, [c for c in acftref.columns if c and not c.startswith("Unnamed")]]
    for c in master.columns:
        master[c] = master[c].str.strip()
    for c in acftref.columns:
        acftref[c] = acftref[c].str.strip()

    # ACFTREF: one row per (manufacturer, model) code -> join in manufacturer/
    # model/no_seats onto each registration via MFR MDL CODE.
    acft_slim = acftref[["CODE", "MFR", "MODEL", "NO-SEATS"]].drop_duplicates("CODE")
    merged = master.merge(
        acft_slim, left_on="MFR MDL CODE", right_on="CODE", how="left"
    )

    out = pd.DataFrame(
        {
            "n_number": merged["N-NUMBER"],
            "mode_s_code_hex": merged["MODE S CODE HEX"].str.lower(),
            "mfr_model_code": merged["MFR MDL CODE"],
            "manufacturer": merged["MFR"],
            "model": merged["MODEL"],
            "type_registrant": merged["TYPE REGISTRANT"].map(TYPE_REGISTRANT_MAP).fillna("Unknown"),
            "registrant_name": merged["NAME"],
            "city": merged["CITY"],
            "state": merged["STATE"],
            "year_mfr": merged["YEAR MFR"],
            "type_aircraft": merged["TYPE AIRCRAFT"],
            "type_engine": merged["TYPE ENGINE"],
            "no_seats": pd.to_numeric(merged["NO-SEATS"], errors="coerce"),
        }
    )
    out.to_csv(REF / "faa_registry.csv", index=False)
    print(f"  wrote {REF / 'faa_registry.csv'}  ({len(out):,} rows)")
    return out


# --------------------------------------------------------------------------
# 2) OurAirports -> data/ref/airports.csv
# --------------------------------------------------------------------------

def build_airports() -> pd.DataFrame:
    download(OURAIRPORTS_URL, AIRPORTS_CACHE)
    df = pd.read_csv(AIRPORTS_CACHE, dtype=str)
    out = pd.DataFrame(
        {
            "ident": df["ident"],
            "iata": df["iata_code"],
            "type": df["type"],
            "name": df["name"],
            "lat": pd.to_numeric(df["latitude_deg"], errors="coerce"),
            "lon": pd.to_numeric(df["longitude_deg"], errors="coerce"),
            "iso_country": df["iso_country"],
            "municipality": df["municipality"],
        }
    )
    out.to_csv(REF / "airports.csv", index=False)
    print(f"  wrote {REF / 'airports.csv'}  ({len(out):,} rows)")
    return out


# --------------------------------------------------------------------------
# 3) Hand-curated operator categories -> data/ref/operator_categories.csv
# --------------------------------------------------------------------------
# Each row is one regex pattern (case-insensitive) to try against one field
# (ownOp = ADS-B "owner/operator" string, registrant_name = FAA MASTER NAME,
# callsign_prefix = the non-numeric leading letters of an ADS-B callsign) ->
# category. Apply rows top-to-bottom per category block; "corporate" and
# "individual/trust" are deliberately last/broadest (catch-alls).
#
# The casino_operator rows were checked against the live FAA registry NAME
# field (see validation output below this script's run for exact counts).
# CONFIRMED found under an obvious corporate name: Caesars (as "CEOC LLC" --
# Caesars Entertainment Operating Company, its legal aircraft-holding entity,
# 1 Caesars Palace Dr, Las Vegas NV), Las Vegas Sands Corp (5500 Haven St, Las
# Vegas NV), Boyd Gaming (as both "BOYD GAMING CORP" and its downtown-Vegas
# subsidiary name "CALIFORNIA HOTEL AND CASINO", both at 6465 S Rainbow Blvd,
# Las Vegas NV), MGM Resorts under its *historical subsidiary* names "Mirage
# Resorts LLC" and "Mandalay Resort Group LLC" (both at 6385 S Rainbow Blvd
# Ste 500, Las Vegas NV -- MGM acquired Mirage in 2000 and Mandalay Resort
# Group in 2005 and evidently kept the old names as aircraft-holding shells),
# and Hard Rock International under its owner's name "SEMINOLE TRIBE OF
# FLORIDA" (the Tribe has wholly owned Hard Rock since 2007 and registers its
# jets/helicopters under its own tribal-government name, not "Hard Rock" --
# found by also searching MASTER.txt by HQ STREET address, not just NAME, for
# Boyd, and by searching for the parent-company name rather than the brand
# name for Hard Rock). NOT found under any obvious name: Wynn Resorts/Wynn Las
# Vegas, Station Casinos/Red Rock Resorts, Resorts World, Fontainebleau,
# Circa, Golden Entertainment -- these likely use trusts or unrelated-sounding
# shell LLCs (see individual/trust category) or charter/fractional providers
# instead of owning aircraft outright. The patterns for those are kept anyway
# (for ownOp, which comes from a different, ADS-B-side database and may use
# different naming) but will not match anything in the current FAA snapshot --
# flagged "unconfirmed" below. Also worth noting (found via HQ-address search,
# not matched into casino_operator since the ownership link is unverified):
# "GY GULFSTREAM LLC" at 6385 S Rainbow Blvd Ste 410 -- same building as MGM's
# aircraft-holding shells, but a different suite, so not assumed to be MGM's.

OPERATOR_CATEGORY_ROWS = [
    # -- air_tour ----------------------------------------------------------
    ("air_tour", "ownOp", r"MAVERICK\s*HELI", "Maverick Helicopters", "Grand Canyon / Vegas-strip air tour operator"),
    ("air_tour", "ownOp", r"PAPILLON", "Papillon Grand Canyon Helicopters", "Grand Canyon air tour operator"),
    ("air_tour", "ownOp", r"GRAND\s*CANYON\s*(?:AIRLINES|SCENIC)", "Grand Canyon Airlines / Scenic Airlines", "Fixed-wing Grand Canyon air tour operator"),
    ("air_tour", "ownOp", r"\bSCENIC\s*AIRLINES\b", "Scenic Airlines", "Fixed-wing Grand Canyon air tour operator"),
    ("air_tour", "ownOp", r"VISION\s*HOLDINGS|VISION\s*AIR", "Vision Airlines / Vision Holdings", "Las Vegas-based air tour / charter operator"),
    ("air_tour", "ownOp", r"SUNDANCE\s*HELI", "Sundance Helicopters", "Las Vegas strip air tour operator"),
    ("air_tour", "registrant_name", r"AIR\s*TOUR|HELICOPTER\s*TOUR", "Generic '...Air Tours'/'...Helicopter Tours'", "Generic air-tour naming pattern"),
    # -- flight_school -------------------------------------------------------
    ("flight_school", "registrant_name", r"FLIGHT\s*SCHOOL|FLYING\s*SCHOOL", "RED ROCK FLYING SCHOOL LLC (seen in FAA registry)", "Generic flight-school naming pattern"),
    ("flight_school", "registrant_name", r"FLIGHT\s*(?:ACADEMY|TRAINING)|AVIATION\s*ACADEMY", "ATP Flight School, Aviation Academy ...", "Generic flight-training naming pattern"),
    ("flight_school", "ownOp", r"\bCAE\b|\bFLIGHTSAFETY\b|FLYING\s*CLUB", "CAE, FlightSafety Intl, ... Flying Club", "Large training providers / clubs"),
    # -- cargo_feeder --------------------------------------------------------
    ("cargo_feeder", "ownOp", r"FEDEX|FEDERAL\s*EXPRESS", "FedEx Corporation", "FedEx mainline; feeders listed separately below"),
    ("cargo_feeder", "ownOp", r"\bUPS\b|UNITED\s*PARCEL", "United Parcel Service Co", "UPS mainline; feeders listed separately below"),
    ("cargo_feeder", "ownOp", r"AMERIFLIGHT", "Ameriflight LLC", "Large US Part 135 cargo feeder (DHL/UPS/regional bank runs)"),
    ("cargo_feeder", "ownOp", r"EMPIRE\s*AIRLINES", "Empire Airlines", "FedEx Feeder operator"),
    ("cargo_feeder", "ownOp", r"MOUNTAIN\s*AIR\s*CARGO", "Mountain Air Cargo", "FedEx Feeder operator"),
    ("cargo_feeder", "ownOp", r"BARON\s*AVIATION", "Baron Aviation Services", "FedEx Feeder operator"),
    ("cargo_feeder", "ownOp", r"WIGGINS\s*AIRWAYS", "Wiggins Airways", "FedEx Feeder operator"),
    ("cargo_feeder", "ownOp", r"IFL\s*GROUP", "IFL Group", "Ameriflight-affiliated cargo feeder"),
    ("cargo_feeder", "ownOp", r"AIR\s*CARGO\s*CARRIERS", "Air Cargo Carriers", "Part 135 cargo (Learjet/Shorts) feeder"),
    # -- airline ---------------------------------------------------------
    ("airline", "ownOp", r"SOUTHWEST\s*AIRLINES", "Southwest Airlines Co", "Largest carrier at LAS"),
    ("airline", "ownOp", r"DELTA\s*AIR\s*LINES", "Delta Air Lines Inc", "Mainline carrier"),
    ("airline", "ownOp", r"AMERICAN\s*AIRLINES", "American Airlines Inc", "Mainline carrier"),
    ("airline", "ownOp", r"UNITED\s*AIR\s*LINES", "United Air Lines Inc", "Mainline carrier"),
    ("airline", "ownOp", r"SKYWEST", "SkyWest Airlines", "Regional carrier"),
    ("airline", "ownOp", r"SPIRIT\s*AIRLINES", "Spirit Airlines", "Low-cost carrier"),
    ("airline", "ownOp", r"ALLEGIANT", "Allegiant Air", "Low-cost carrier, LAS-based"),
    ("airline", "ownOp", r"JETBLUE", "JetBlue Airways", "Low-cost carrier"),
    ("airline", "ownOp", r"FRONTIER\s*AIRLINES", "Frontier Airlines", "Low-cost carrier"),
    ("airline", "callsign_prefix", r"^(?:SWA|DAL|AAL|UAL|SKW|NKS|AAY|JBU|FFT)$", "ICAO 3-letter airline callsign prefixes", "Standard ICAO operator designators for the above"),
    # -- medical ------------------------------------------------------------
    ("medical", "ownOp", r"CARE\s*FLIGHT", "Care Flight", "Air ambulance"),
    ("medical", "ownOp", r"MERCY\s*AIR", "Mercy Air", "Air ambulance (AMR/Global Medical Response)"),
    ("medical", "ownOp", r"\bREACH\b.*AIR|REACH\s*MEDICAL", "REACH Air Medical Services", "Air ambulance"),
    ("medical", "ownOp", r"AIR\s*METHODS", "Air Methods Corp", "Largest US air-ambulance operator"),
    ("medical", "ownOp", r"PHI\s*AIR\s*MEDICAL", "PHI Air Medical", "Air ambulance"),
    ("medical", "ownOp", r"NATIVE\s*AIR|GUARDIAN\s*FLIGHT|CALSTAR|LIFE\s*FLIGHT|AIRMED", "Native Air, Guardian Flight, CALSTAR, LifeFlight, AirMed", "Other common air-ambulance brand names"),
    # -- government_military -----------------------------------------------
    ("government_military", "registrant_name", r"UNITED STATES OF AMERICA|U\.?S\.?\s*AIR\s*FORCE|U\.?S\.?\s*ARMY|U\.?S\.?\s*NAVY|DEPARTMENT\s*OF\s*(?:DEFENSE|THE)", "United States of America, US Air Force ...", "Federal military registrations"),
    ("government_military", "registrant_name", r"CUSTOMS AND BORDER|HOMELAND SECURITY|FEDERAL BUREAU", "US Customs and Border Protection, DHS, FBI", "Federal civilian agencies"),
    ("government_military", "registrant_name", r"\bCITY OF\b|\bCOUNTY OF\b|\bSTATE OF\b|NATIONAL GUARD|SHERIFF|METROPOLITAN POLICE", "City of Las Vegas, Clark County, Nevada Air National Guard, LVMPD", "State/local government and law enforcement"),
    ("government_military", "ownOp", r"\bFAA\b|FEDERAL AVIATION", "Federal Aviation Administration", "FAA flight-check / research aircraft"),
    # -- fractional_charter ---------------------------------------------
    ("fractional_charter", "ownOp", r"NETJETS", "NetJets Aviation / NetJets Inc", "Largest US fractional-ownership program"),
    ("fractional_charter", "ownOp", r"FLEXJET", "Flexjet LLC", "Fractional-ownership program"),
    ("fractional_charter", "ownOp", r"WHEELS\s*UP", "Wheels Up Partners", "Membership/charter program"),
    ("fractional_charter", "ownOp", r"VISTAJET|VISTA\s*GLOBAL|\bXO\b", "VistaJet / Vista Global / XO", "Global charter brand and its XO on-demand arm"),
    ("fractional_charter", "ownOp", r"JET\s*EDGE", "Jet Edge International", "Charter management"),
    ("fractional_charter", "ownOp", r"JET\s*LINX", "Jet Linx Aviation", "Charter/management"),
    ("fractional_charter", "ownOp", r"SOLAIRUS", "Solairus Aviation", "Aircraft management/charter"),
    ("fractional_charter", "ownOp", r"CLAY\s*LACY", "Clay Lacy Aviation", "Aircraft management/charter, LA-based"),
    ("fractional_charter", "ownOp", r"EXECUTIVE\s*JET\s*MANAGEMENT|\bEJM\b", "Executive Jet Management (NetJets subsidiary)", "Aircraft management"),
    ("fractional_charter", "ownOp", r"PLANESENSE", "PlaneSense Inc", "Fractional-ownership program (Pilatus PC-12/PC-24)"),
    ("fractional_charter", "ownOp", r"VOLATO", "Volato Group", "Fractional/charter (HondaJet)"),
    ("fractional_charter", "ownOp", r"\bJSX\b", "JSX Air", "Public-charter 'hop-on' operator"),
    ("fractional_charter", "ownOp", r"MAYO\s*AVIATION", "Mayo Aviation", "Charter operator"),
    # -- casino_operator ------------------------------------------------
    ("casino_operator", "registrant_name", r"^CEOC LLC$", "CEOC LLC, 1 Caesars Palace Dr, Las Vegas NV", "CONFIRMED in FAA registry: Caesars Entertainment Operating Co, 4 aircraft (881CE/883CE/887CE/889CE)"),
    ("casino_operator", "registrant_name", r"CAESARS\s*ENTERTAINMENT|CAESARS\s*WORLD|PARK\s*PLACE\s*ENTERTAINMENT|HARRAH'?S\s*(?:ENTERTAINMENT|OPERATING)", "Caesars Entertainment Corp / Park Place Entertainment / Harrah's Entertainment", "Historical names of the same company (pre-2004: Park Place Entertainment; pre-2020 merger: Caesars/Harrah's); unconfirmed in current registry, kept for ownOp"),
    ("casino_operator", "registrant_name", r"^LAS VEGAS SANDS CORP$", "LAS VEGAS SANDS CORP, 5500 Haven St, Las Vegas NV", "CONFIRMED in FAA registry: 6 aircraft (336LS/337LS/338LS/339LS/885LS/889LS); NOTE per config.py LVS has had no Vegas properties since 2022-02-23 -- do not use for Vegas signals"),
    ("casino_operator", "registrant_name", r"^BOYD GAMING CORP$", "BOYD GAMING CORP, 6465 S Rainbow Blvd, Las Vegas NV", "CONFIRMED in FAA registry: 1 aircraft (33BG); see also CALIFORNIA HOTEL AND CASINO row below, same HQ address, Boyd's other aircraft-holding name"),
    ("casino_operator", "registrant_name", r"^CALIFORNIA HOTEL AND CASINO$", "CALIFORNIA HOTEL AND CASINO, 6465 S Rainbow Blvd, Las Vegas NV", "CONFIRMED in FAA registry: Boyd Gaming's long-standing downtown-Vegas operating-subsidiary name, same HQ street address as BOYD GAMING CORP; 1 aircraft (N2BG, Gulfstream 200) found by searching MASTER.txt by HQ STREET, not just NAME"),
    ("casino_operator", "registrant_name", r"^MIRAGE RESORTS LLC$|^MANDALAY RESORT GROUP LLC$", "MIRAGE RESORTS LLC / MANDALAY RESORT GROUP LLC, 6385 S Rainbow Blvd Ste 500, Las Vegas NV", "CONFIRMED in FAA registry: these are MGM Resorts Intl's own historical-subsidiary names (MGM bought Mirage Resorts 2000, Mandalay Resort Group 2005) kept as aircraft-holding shells; 7 aircraft (721MM/781MM/782MM/783MM/784MM/785MM/786MM)"),
    ("casino_operator", "registrant_name", r"MGM\s*RESORTS|MGM\s*GRAND\s*INC|MGM\s*AVIATION\b.*RESORTS", "MGM Resorts International", "NOT found under this name in current FAA registry (see MIRAGE RESORTS LLC / MANDALAY RESORT GROUP LLC above for the entities that ARE found); kept for ownOp / future use"),
    ("casino_operator", "registrant_name", r"WYNN\s*RESORTS|WYNN\s*LAS\s*VEGAS|WYNN\s*MACAU", "Wynn Resorts Ltd / Wynn Las Vegas LLC", "UNCONFIRMED: not found under any obvious name in the FAA registry (plain 'WYNN' substring hits are all unrelated surnames/street names, e.g. Wynne AR, Wynnewood) -- likely owns via a trust or an unrelated-sounding shell; kept for ownOp"),
    ("casino_operator", "registrant_name", r"STATION\s*CASINOS|RED\s*ROCK\s*RESORTS", "Station Casinos LLC / Red Rock Resorts Inc", "UNCONFIRMED: not found in the FAA registry (the many 'RED ROCK ...' registrants found -- flying school, balloon tours, warbirds, aircraft leasing -- are unrelated small aviation businesses, most at the Las Vegas/Red Rock Canyon GA field, not the casino company); kept for ownOp"),
    ("casino_operator", "registrant_name", r"HARD\s*ROCK\s*(?:INTERNATIONAL|HOTEL|CASINO)|SEMINOLE\s*HARD\s*ROCK", "Hard Rock International / Seminole Hard Rock", "Not found under a 'Hard Rock' name itself (the 'HARD ROCK INC'/'HARD ROCK MILLING LLC' registrants found are unrelated -- a private individual in Purcell OK and a homebuilt-aircraft owner in Spring Branch TX); kept for ownOp. BUT see SEMINOLE TRIBE OF FLORIDA row below -- Hard Rock International's owner DOES register jets, just not under any 'Hard Rock' string, so the original 'not found' claim for Hard Rock was wrong and is corrected here"),
    ("casino_operator", "registrant_name", r"^SEMINOLE TRIBE OF FLORIDA(?:\s+DBA.*)?$", "SEMINOLE TRIBE OF FLORIDA", "CONFIRMED in FAA registry: the Seminole Tribe of Florida has wholly owned Hard Rock International since 2007 and registers its jets under its tribal-government name rather than 'Hard Rock' -- N126HR (Gulfstream G550), N71HR and N307HR (Gulfstream G280), N857ST (Gulfstream G-IV), plus helicopters N50HR/N57HR/N72HR. CAVEAT: the Tribe also runs non-gaming tribal-government operations under this same name, so a hit here is not guaranteed to be Hard-Rock-casino travel specifically -- downstream code should sanity-check aircraft type (these are all Gulfstreams/helicopters, not airliners) before treating a visit as a casino trip"),
    ("casino_operator", "registrant_name", r"RESORTS\s*WORLD\s*LAS\s*VEGAS|GENTING", "Resorts World Las Vegas / Genting Group", "UNCONFIRMED: no match in the FAA registry at all; kept for ownOp"),
    ("casino_operator", "registrant_name", r"FONTAINEBLEAU\s*(?:DEVELOPMENT|LAS\s*VEGAS|RESORTS)", "Fontainebleau Development / Fontainebleau Las Vegas", "UNCONFIRMED: the one 'FONTAINEBLEAU' hit in the registry (Argenjet Air Lease Inc) is unrelated; kept for ownOp"),
    ("casino_operator", "registrant_name", r"CIRCA\s*(?:RESORT|LAS\s*VEGAS|GROUP)", "Circa Resort & Casino / Circa Group", "UNCONFIRMED: the one 'CIRCA' hit in the registry (Biotech Vending LLC) is unrelated; kept for ownOp"),
    ("casino_operator", "registrant_name", r"GOLDEN\s*ENTERTAINMENT", "Golden Entertainment Inc", "UNCONFIRMED: no match in the FAA registry at all; kept for ownOp"),
    # -- individual/trust (anonymous private ownership) ----------------
    ("individual/trust", "registrant_name", r"TRUSTEE|\bTRUST\b", "'Wells Fargo Trust Co Trustee', 'Bank of Utah Trustee', '... Trust'", "Owner trusts are the single most common way a private jet is registered anonymously"),
    ("individual/trust", "registrant_name", r"^N[0-9]{1,5}[A-Z]{0,2}\s*,?\s*LLC$", "e.g. 'N67236 LLC', 'N72113 LLC' (seen in FAA registry)", "Single-aircraft shell LLC named only after its own N-number -- a strong anonymity signal, common for private jets"),
    ("individual/trust", "type_registrant", r"^Individual$", "FAA TYPE REGISTRANT code 1, decoded", "Registered directly to a natural person. NOTE: faa_registry.csv stores type_registrant DECODED ('Individual'), not the raw code '1' -- match on the decoded word, not the raw FAA code"),
    # -- corporate (generic catch-all; apply LAST, after all of the above) ---
    ("corporate", "registrant_name", r"\b(?:INC|CORP|CORPORATION|LLC|L\.?L\.?C\.?|LTD|LP|L\.?P\.?)\.?$", "Generic '... Inc' / '... Corp' / '... LLC' not matched by any category above", "Catch-all for ordinary corporate ownership once air_tour/charter/cargo/medical/government/casino patterns have all been tried and failed"),
]


def build_operator_categories() -> pd.DataFrame:
    df = pd.DataFrame(
        OPERATOR_CATEGORY_ROWS,
        columns=["category", "match_field", "pattern", "example", "note"],
    )
    df.to_csv(REF / "operator_categories.csv", index=False)
    print(f"  wrote {REF / 'operator_categories.csv'}  ({len(df):,} rows, {df['category'].nunique()} categories)")
    return df


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------

# A proxy "is this a business jet model" test used ONLY for the validation
# printout below (not written to any file): named jet-family keywords in the
# ACFTREF MODEL field, restricted to turbine power (TYPE-ENG 4=turbojet,
# 5=turbofan) and a plausible bizjet seat count (1-39, which comfortably spans
# a 5-seat VisionJet to a 19-seat Global 7500 -- FAA NO-SEATS sometimes counts
# jump/crew seats so big-cabin jets can show >19), plus:
#   - a manufacturer-level branch for families whose MODEL string does NOT
#     contain the manufacturer/family name at all (Gulfstream's MODEL is just
#     "GV-SP", "GVI", "GVII-G500", "GVIII-G700" etc, never "GULFSTREAM"; Honda
#     stores some HondaJet rows under MFR "HONDA ..." without "HA-420" always
#     present in MODEL) -- gated only by MFR + the turbine/seat filter above,
#     which is safe because Gulfstream and Honda Aircraft Co. build nothing
#     else that both (a) is turbojet/turbofan and (b) seats <=39 (Gulfstream's
#     only non-bizjet product, the Gulfstream I, is a turboprop and fails the
#     TYPE-ENG filter).
#   - a Bombardier/Canadair branch matched by MODEL *code* prefix (BD-100-...
#     = Challenger 300/350, BD-700-... = Global family, CL-600-... = Challenger
#     600/601/604/605/650) rather than by name, since ACFTREF never spells out
#     "Challenger"/"Global" in MODEL either. The CL-600-2B* code family is
#     shared with the 50-99 seat CRJ regional jet (CL-600-2B19 etc) and the
#     70+ seat CRJ700/900/1000 (CL-600-2C/2D/2E codes) -- these are NOT
#     bizjets, but they are already excluded by the seats<=39 gate above
#     (CRJ100/200 seats ~50, CRJ700+ seats ~70+), so no extra exclusion is
#     needed here.
#   - an Embraer branch matched by MODEL code prefix (EMB-500 Phenom 100,
#     EMB-505 Phenom 300, EMB-545 Legacy 450, EMB-550 Legacy 500/Praetor
#     500/600, "135BJ" = the Legacy 600/650 business variant of the ERJ-135).
#     Embraer's regional ERJ-135/140/145 and E-Jets are excluded by the same
#     seats<=39 gate.
#   - a Pilatus branch for the PC-24 (Pilatus's only turbofan; its PC-6/PC-12/
#     PC-21 turboprops already fail the TYPE-ENG turbojet/turbofan filter, so
#     gating on MODEL "PC-24" specifically is just extra safety).
#   - a Cessna/Beechcraft "numeric" branch matched by bare model number
#     (Citations are coded "525", "560", "680" etc in ACFTREF, not by the word
#     "Citation"; Beechjet 400/400A and Premier I/IA 390/390A are coded as
#     bare numbers too) AND manufacturer in the set of names FAA uses across
#     the type's production history (Cessna built and later sold the line to
#     Textron Aviation; Beechjet/Premier were built by Beech / Raytheon
#     Aircraft / Hawker Beechcraft / Textron Aviation at different times).
#   - a Learjet branch matched by manufacturer name.
# Military/trainer variants that share a family name (Hawker Hunter fighter,
# Hawker Siddeley Dominie trainer, Cessna T-37/A-37) are explicitly excluded
# from the named-family keyword branch. This is a reporting heuristic, not a
# precise classifier -- treat the count as an order-of-magnitude estimate.
BIZJET_MODEL_KEYWORDS = [
    "GALAXY", "FALCON", "MYSTERE", "HAWKER", "BAE 125", "BAE.125",
    "HS 125", "HS125", "HS.125", "DH125", "CHALLENGER", "GLOBAL EXPRESS",
    "GLOBAL 5000", "GLOBAL 6000", "GLOBAL 7500", "GLOBAL 8000", "PHENOM",
    "LEGACY 450", "LEGACY 500", "LEGACY 600", "LEGACY 650", "PRAETOR",
    "LINEAGE", "ASTRA", "WESTWIND", "1124", "1125", "JETSTAR", "SABRELINER",
    "HA-420", "ECLIPSE 500", "EA500", "SF50", "GULFSTREAM",
]
BIZJET_EXCLUDE_KEYWORDS = ["HUNTER", "FURY", "SEA HAWK", "SEAHAWK", "DOMINIE"]

# Manufacturers whose MODEL field never spells out the family name -- matched
# on MFR alone (see comment block above for why this is safe).
BIZJET_MFR_ONLY_KEYWORDS = ["GULFSTREAM", "HONDA"]

# Manufacturers that have built the Citation / Beechjet / Premier lines over
# the decades (same airframes, different corporate owner at different times).
NUMERIC_BIZJET_MFRS = ["CESSNA", "TEXTRON AVIATION", "RAYTHEON", "HAWKER BEECHCRAFT", "BEECH"]
NUMERIC_BIZJET_MODELS = {
    # Cessna Citation family (bare ACFTREF model codes)
    "500", "501", "510", "525", "525A", "525B", "525C", "550", "551", "552",
    "560", "560XL", "560XLS", "560XLS+", "650", "680", "680A", "680SP", "750",
    "S550", "F500",
    # Beechjet / Hawker 400 and Premier I/IA (built by Beech / Raytheon /
    # Hawker Beechcraft / Textron Aviation across their respective eras)
    "400", "400A", "400T", "390", "390A",
}

# Bombardier/Canadair bizjet MODEL-code prefixes (see comment block above for
# why the shared CL-600-2B/2C/2D/2E regional-jet codes don't need excluding).
BOMBARDIER_BIZJET_MODEL_PREFIXES = ("BD-100", "BD-700", "CL-600")

# Embraer bizjet MODEL-code substrings (see comment block above).
EMBRAER_BIZJET_MODEL_SUBSTRINGS = ["EMB-500", "EMB-505", "EMB-545", "EMB-550", "135BJ"]


def classify_bizjet(acftref: pd.DataFrame) -> pd.Series:
    mfr = acftref["MFR"].str.upper()
    model = acftref["MODEL"].str.upper()
    eng = acftref["TYPE-ENG"]
    seats = pd.to_numeric(acftref["NO-SEATS"], errors="coerce")
    turbine_small = eng.isin(["4", "5"]) & seats.between(1, 39)

    kw_pat = "|".join(re.escape(k) for k in BIZJET_MODEL_KEYWORDS)
    excl_pat = "|".join(re.escape(k) for k in BIZJET_EXCLUDE_KEYWORDS)
    named_family = model.str.contains(kw_pat, regex=True, na=False) & ~model.str.contains(excl_pat, regex=True, na=False)

    learjet = mfr.str.match(r"^(?:LEARJET|GATES LEAR)", na=False)

    numeric_mfr_pat = "|".join(re.escape(m) for m in NUMERIC_BIZJET_MFRS)
    numeric_branch = mfr.str.contains(numeric_mfr_pat, regex=True, na=False) & model.isin(NUMERIC_BIZJET_MODELS)

    mfr_only_pat = "|".join(re.escape(m) for m in BIZJET_MFR_ONLY_KEYWORDS)
    mfr_only_branch = mfr.str.contains(mfr_only_pat, regex=True, na=False)

    bombardier_canadair = mfr.str.contains("BOMBARDIER|CANADAIR", regex=True, na=False) & model.str.startswith(
        BOMBARDIER_BIZJET_MODEL_PREFIXES, na=False
    )

    embraer_pat = "|".join(re.escape(c) for c in EMBRAER_BIZJET_MODEL_SUBSTRINGS)
    embraer = mfr.str.contains("EMBRAER", na=False) & model.str.contains(embraer_pat, regex=True, na=False)

    pilatus = mfr.str.contains("PILATUS", na=False) & model.str.contains("PC-?24", regex=True, na=False)

    return turbine_small & (
        named_family | learjet | numeric_branch | mfr_only_branch
        | bombardier_canadair | embraer | pilatus
    )


def run_validation(registry: pd.DataFrame, operator_categories: pd.DataFrame) -> None:
    print("\n" + "=" * 78)
    print("VALIDATION")
    print("=" * 78)

    print("\n--- counts per type_registrant (data/ref/faa_registry.csv) ---")
    print(registry["type_registrant"].value_counts().to_string())
    print(f"total rows: {len(registry):,}")

    print("\n--- bizjet proxy count (via ACFTREF model names; see classify_bizjet docstring) ---")
    with zipfile.ZipFile(FAA_ZIP_CACHE) as z:
        with z.open("ACFTREF.txt") as f:
            acftref = pd.read_csv(f, dtype=str, encoding="utf-8-sig")
    acftref.columns = [c.strip() for c in acftref.columns]
    acftref = acftref.loc[:, [c for c in acftref.columns if c and not c.startswith("Unnamed")]]
    for c in acftref.columns:
        acftref[c] = acftref[c].str.strip()
    is_bizjet_code = classify_bizjet(acftref)
    bizjet_codes = set(acftref.loc[is_bizjet_code, "CODE"])
    n_bizjet_models = is_bizjet_code.sum()
    n_bizjet_aircraft = registry["mfr_model_code"].isin(bizjet_codes).sum()
    print(f"  {n_bizjet_models:,} of {len(acftref):,} ACFTREF model codes look like business jets")
    print(f"  {n_bizjet_aircraft:,} of {len(registry):,} registered aircraft ({100*n_bizjet_aircraft/len(registry):.2f}%) match one of those model codes")

    print("\n--- casino_operator aircraft found, by N-number (registrant_name patterns) ---")
    casino_rows = operator_categories[operator_categories["category"] == "casino_operator"]
    any_found = False
    for _, row in casino_rows.iterrows():
        if row["match_field"] != "registrant_name":
            continue
        mask = registry["registrant_name"].str.contains(row["pattern"], regex=True, na=False, case=False)
        hits = registry.loc[mask, ["n_number", "registrant_name", "city", "state", "manufacturer", "model"]]
        if len(hits):
            any_found = True
            print(f"\n  pattern '{row['pattern']}'  ({row['example']})  -> {len(hits)} aircraft:")
            for _, h in hits.iterrows():
                print(f"    N{h['n_number']:<7} {h['registrant_name']:<35} {h['city']}, {h['state']:<3} {h['manufacturer']} {h['model']}")
        else:
            print(f"\n  pattern '{row['pattern']}'  ({row['example']})  -> 0 aircraft (not found)")
    if not any_found:
        print("  (none found at all -- unexpected, re-check patterns)")


def main() -> None:
    print("step0m_reference_data.py -- building data/ref/*\n")

    print("[1/3] FAA Releasable Aircraft Registry -> data/ref/faa_registry.csv")
    registry = build_faa_registry()

    print("\n[2/3] OurAirports -> data/ref/airports.csv")
    build_airports()

    print("\n[3/3] Hand-curated operator categories -> data/ref/operator_categories.csv")
    operator_categories = build_operator_categories()

    run_validation(registry, operator_categories)


if __name__ == "__main__":
    main()
