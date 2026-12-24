"""
step0k_tfmsc_daily.py  --  DAILY TFMSC counts by airport x flight_type x aircraft type_class

Owner: dwell-time / casino-plane workflow job "dwell" (see notes/ANALYSIS_PLAN.md,
"SCOPE ADDITIONS -> Casino-plane model"). This script owns:
  data/tfmsc_daily_by_class.parquet
  data/ref/type_class_map.csv  (+ data/ref/type_class_reconcile.csv, a diagnostic)
It does NOT touch data/tfmsc_vegas_by_type.csv, data/tfmsc_vegas_monthly.csv or
data/aircraft_classes.csv -- those belong to a different (monthly) workflow
(src/step0c_tfmsc.py) and are only READ here, to classify codes and to cross-check.

WHAT THIS SCRIPT DOES
  Streams the FAA TFMSC "Airport" report for LAS/HND/VGT (one <tr> per
  date x airport x flight_type x weight_class x aircraft-type row) and
  aggregates it to DAILY grain (date, airport, flight_type, ac_code) ->
  (arrivals, departures), keeping every calendar day separate (the sibling
  monthly workflow collapses dates into months; the dwell model needs the
  daily series to deconvolve arrival-to-departure lag). Each row is then
  tagged with a `type_class` via a hand-built aircraft-type classifier
  (data/ref/type_class_map.csv), independent of data/aircraft_classes.csv,
  but reconciled against it where both exist (is_bizjet / is_longrange flags
  should agree with the longrange_bizjet/large_bizjet/midsize_bizjet/
  light_jet buckets here -- see the reconciliation report).

SOURCES (also recorded in docs/SOURCES.md by the doc agent; duplicated here
per the job's "every source in a comment block" rule)
  - FAA Terminal Flight Data Manager / TFMSC "Airport" report.
    Publisher: Federal Aviation Administration (ASPM/TFMSC system).
    Title: "TFMSC Airport Operations Report" (query: Airport=LAS,HND,VGT;
    daily; 2015-01-01 to 2026-08-31).
    URL: https://www.aspm.faa.gov/tfms/sys/Airport.asp
    File as supplied by the project owner: TFMSC-Report-98189.xls (really an
    HTML table, ISO-8859-1 encoded, ~479 MB).
    Accessed (by the project owner, per HANDOFF/ANALYSIS_PLAN): 2026-10-02/03.
    Licence/terms: U.S. government public data (FAA ASPM); no additional
    licence restriction known. Attribution: "Source: FAA TFMSC".
  - Aircraft type/model identification (for the hand-built classifier below)
    uses general public knowledge of ICAO/FAA aircraft type designators
    (c.f. ICAO Doc 8643 "Aircraft Type Designators", publicly available at
    https://www.icao.int/publications/DOC8643) and manufacturer model
    specifications (cabin class / range) that are common industry knowledge,
    not any single scraped source. No proprietary data was used.

FILE FORMAT (same file as step0c_tfmsc.py; confirmed by that script's own
parse + reconciliation against the report's own Sub-Total/Total footer rows,
which we repeat here independently as a second check):
  Each data <tr> has 13 <td>: #, Airport, Date (mm/dd/yyyy), Flight Type,
  Weight Class, Aircraft Type ("CODE - name"), Departures, Arrivals,
  Total Ops, Dep Seats, Avg Dep Seats, Arr Seats, Avg Arr Seats.
  Sub-Total / Total rows (class="table_subtotal*"/"table_footer*") are
  skipped as data but used for the reconciliation check.

RESUMABILITY: the streaming parse of the 479 MB file took well under the
10-minute Bash-call limit in testing (a plain read-through of the file is a
few seconds; regex parsing of ~0.6M rows is well under a minute), so this
script is a single pass with no chunk checkpoint needed. If the file ever
grows much larger, rerun with CHUNK_SIZE unchanged -- the parse is O(file
size) with small constant memory (one dict of daily aggregates, a few
hundred thousand keys at most).

Writes:
  data/ref/type_class_map.csv       ac_code, ac_name, type_class, rule_note
                                     (one row per aircraft code seen in the
                                     TFMSC file; this IS the taxonomy used
                                     by step0k_dwell_model.py)
  data/ref/type_class_reconcile.csv diagnostic: for codes present in both
                                     this map and data/aircraft_classes.csv,
                                     do the is_bizjet/is_longrange flags
                                     there agree with the bucket here?
  data/tfmsc_daily_by_class.parquet date, airport, flight_type, type_class,
                                     ac_code, arrivals, departures (DAILY)
  data/dwell/step0k_tfmsc_daily.log  full text log of this run (validation
                                     report + classifier breakdown)
"""

import csv
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime

import pandas as pd

from src.config import DATA, TFMSC_VEGAS_HTML

REF_DIR = DATA / "ref"
DWELL_DIR = DATA / "dwell"
REF_DIR.mkdir(parents=True, exist_ok=True)
DWELL_DIR.mkdir(parents=True, exist_ok=True)

TYPE_CLASS_MAP_CSV = REF_DIR / "type_class_map.csv"
RECONCILE_CSV = REF_DIR / "type_class_reconcile.csv"
OUT_PARQUET = DATA / "tfmsc_daily_by_class.parquet"
LOG_PATH = DWELL_DIR / "step0k_tfmsc_daily.log"
AIRCRAFT_CLASSES_CSV = DATA / "aircraft_classes.csv"  # read-only, built by step0c

VALID_CLASSES = [
    "airline_widebody", "airline_narrowbody", "regional", "longrange_bizjet",
    "large_bizjet", "midsize_bizjet", "light_jet", "turboprop", "piston",
    "helicopter", "military", "other",
]

# ---------------------------------------------------------------- HTML parsing (same format as step0c_tfmsc.py)
SPAN_RE = re.compile(r"<span\s*>(.*?)</span>")
COUNTER_RE = re.compile(r"<td align=right>(\d+)</td>")
SUBTOTAL_LEAD_RE = re.compile(r'class="table_subtotal_lead"[^>]*>([^<]*)<')
SUBTOTAL_VAL_RE = re.compile(r'class="table_subtotal">([^<]*)<')
FOOTER_VAL_RE = re.compile(r'class="table_footer">([^<]*)<')
AIRPORT_SUBTOTAL_RE = re.compile(r"^\s*(LAS|HND|VGT)\s*-\s*Las Vegas\s*$")
VALID_AIRPORTS = {"LAS", "HND", "VGT"}
CHUNK_SIZE = 16 * 1024 * 1024  # 16 MB text chunks


def to_int(s):
    s = s.strip().replace(",", "")
    if s == "" or s == "&nbsp;":
        return 0
    return int(s)


def split_code_name(raw):
    raw = raw.strip()
    if " - " in raw:
        code, name = raw.split(" - ", 1)
        return code.strip(), name.strip()
    return raw, ""


# ================================================================== aircraft type_class classifier
# Built independently of data/aircraft_classes.csv (which only flags
# is_bizjet/is_longrange/is_longrange_ext). Priority order when a code
# could plausibly match more than one bucket: longrange_bizjet > large_bizjet
# > midsize_bizjet > light_jet > regional > turboprop > airline_widebody >
# airline_narrowbody > military > helicopter > piston > other. Every
# non-"other" code gets a short rule_note saying why.

# -- longrange_bizjet: EXACT owner list (notes/ANALYSIS_PLAN.md SCOPE ADDITIONS) --
LONGRANGE_BIZJET = {
    "GLF4": "owner-list:G-IV", "GLF5": "owner-list:G-V/G500/G550",
    "GLF6": "owner-list:G650", "GA7C": "owner-list:G700", "G700": "owner-list:G700(bare code)",
    "GA8C": "owner-list:G800", "G800": "owner-list:G800(bare code)",
    "GLEX": "owner-list:Global Express", "GL5T": "owner-list:Global 5000",
    "GL7T": "owner-list:Global 7500", "GL8T": "owner-list:Global 8000",
    "FA7X": "owner-list:Falcon 7X", "FA8X": "owner-list:Falcon 8X",
    "FA6X": "owner-list:Falcon 6X", "F900": "owner-list:Falcon 900",
}

# -- large_bizjet: large-cabin / intercontinental, NOT on the owner's exact list --
LARGE_BIZJET = {
    "GLF2": "Gulfstream II", "GLF3": "Gulfstream III",
    "G200": "Gulfstream G200(alt code)", "GALX": "IAI Galaxy/G200",
    "G450": "Gulfstream G450",
    "G550": "FLAG:Gulfstream G550, same family as GLF5 under a newer FAA code; "
            "NOT counted in longrange_bizjet (owner's list names GLF5 only)",
    "G650": "FLAG:Gulfstream G650, same family as GLF6 under a newer FAA code; "
            "NOT counted in longrange_bizjet (owner's list names GLF6 only)",
    "GA5C": "FLAG:Gulfstream G500 new-gen, borderline longrange; owner's list omits it",
    "GA6C": "FLAG:Gulfstream G600 new-gen, borderline longrange; owner's list omits it",
    "F2TH": "Dassault Falcon 2000", "FA50": "Dassault Falcon 50",
    "CL60": "Bombardier Challenger 600/601/604",
    "FA9": "FLAG:blank-name, assumed alt/legacy code for Falcon 900 (same family as F900, "
           "owner's exact list names F900 only -- not counted in longrange_bizjet)",
}

# -- midsize_bizjet --
MIDSIZE_BIZJET = {
    "ASTR": "IAI Astra 1125", "G150": "Gulfstream G150", "G280": "Gulfstream G280",
    "CL30": "Challenger 300", "CL35": "Challenger 300(dup code)",
    "LJ55": "Learjet 55", "LJ60": "Learjet 60", "LJ65": "Learjet 65",
    "LR60": "Learjet 60(alt code)",
    "C56X": "Citation Excel/XLS", "C650": "Citation III/VI/VII", "C680": "Citation Sovereign",
    "C68A": "Citation Latitude", "C700": "Citation Longitude",
    "C738": "FLAG:blank-name citation code, assumed Longitude/Latitude family",
    "C750": "Citation X", "H25A": "Hawker/HS125-400/600", "H25B": "Hawker 800",
    "H25C": "Hawker 1000", "HA4T": "FLAG:blank-name Hawker variant",
    "WW23": "IAI Westwind", "WW24": "IAI Westwind 2", "FA20": "Dassault Falcon 20",
    "E545": "Embraer Legacy 450", "E550": "Embraer Legacy 500",
}

# -- light_jet (incl. very-light jets, no separate bucket in the spec) --
LIGHT_JET = {
    "LJ23": "Learjet 23", "LJ24": "Learjet 24", "LJ25": "Learjet 25", "LJ28": "Learjet 28",
    "LJ31": "Learjet 31", "LJ35": "Learjet 35/36", "LJ40": "Learjet 40", "LJ45": "Learjet 45",
    "LJ70": "Learjet 70", "LJ75": "Learjet 75", "LR25": "Learjet 25(alt code)",
    "LR35": "Learjet 35(alt code)",
    "C500": "Citation I", "C501": "Citation I/SP", "C510": "Citation Mustang (VLJ)",
    "C525": "CitationJet/CJ1", "C526": "CitationJet(dup code)", "C52B": "Citation 525/526",
    "C52C": "FLAG:blank-name Citation 525-family variant", "C550": "Citation II/Bravo",
    "C551": "Citation II/SP", "C55B": "FLAG:blank-name Citation variant",
    "C560": "Citation V/Ultra/Encore", "C25A": "Citation CJ2", "C25B": "Citation CJ3",
    "C25C": "FLAG:blank-name, assumed Citation CJ4", "C25M": "Citation M2",
    "BE40": "Beechjet 400/T-1", "PRM1": "Raytheon/Beech Premier 1",
    "EA50": "Eclipse 500 (VLJ)", "HDJT": "Honda HondaJet (VLJ)", "PC24": "Pilatus PC-24 (VLJ)",
    "SF50": "Cirrus Vision SF50 (VLJ)", "E50P": "Embraer Phenom 100 (VLJ)",
    "E55P": "Embraer Phenom 300", "MU30": "Mitsubishi MU-300/Diamond I",
    "SJ30": "Swearingen SJ30", "SBR1": "North American Sabreliner 40/60",
    "SBR2": "North American Sabreliner 75", "FA10": "Dassault Falcon 10",
    "E35L": "FLAG:Embraer 135LR bizjet-variant code (distinct from bare E135, see regional)",
}

# -- regional: scheduled/commuter-airline-style turboprops & regional jets --
REGIONAL = {
    "CRJ": "Bombardier CRJ (generic)", "CRJ1": "CRJ-100", "CRJ2": "CRJ-200",
    "CRJ7": "CRJ-700", "CRJ9": "CRJ-900",
    "DH8A": "Dash 8-100", "DH8B": "Dash 8-200", "DH8C": "Dash 8-300", "DH8D": "Dash 8 Q400",
    "DHC7": "De Havilland DHC-7",
    "E120": "Embraer Brasilia EMB-120", "E145": "ERJ-145", "E170": "E170", "E175": "E175",
    "E190": "E190", "E195": "E195", "E45X": "ERJ-145 EX", "E75": "E175(dup)",
    "E75L": "E175(dup)", "E75S": "E175(dup)",
    "SF34": "Saab 340", "SB20": "Saab 2000", "AT45": "ATR 42-500", "AT46": "ATR 42/72",
    "B190": "Beech 1900 commuter airliner", "BE99": "Beech Airliner 99",
    "SH33": "Shorts 330", "SH36": "Shorts 360", "D328": "Dornier 328 turboprop",
    "J328": "Fairchild Dornier 328JET", "RJ1H": "Avro RJ-100", "F27": "Fokker F27",
    "CVLT": "Convair 540/580/600/640 classic regional airliner",
    "E295": "FLAG:ICAO type designator for Embraer E195-E2 (blank name in TFMSC)",
    "E135": "FLAG:TFMSC's static name for this code always reads '.../Legacy' with no "
            "per-row way to tell commercial ERJ-135 from a Legacy 600 bizjet; data shows "
            "almost all ops as weight_class Large Commuter Eqpt at LAS (looks commercial) "
            "-- classified regional here (differs from aircraft_classes.csv is_bizjet=0, "
            "which agrees on the sign but step0c leaves it 'unclassified' rather than "
            "giving it a positive label); ask owner whether to split or move to bizjet.",
}

# -- turboprop (non-scheduled / GA-style turboprops) --
TURBOPROP = {
    "PC12": "Pilatus PC-12", "TBM": "Socata/Daher TBM (generic)", "TBM1": "TBM 700",
    "TBM7": "TBM 700", "TBM8": "TBM 850", "TBM9": "TBM 900/930",
    "M600": "Piper M600 (turbine Malibu)", "P46T": "Piper Malibu Meridian",
    "P46P": "FLAG:blank-name, assumed Meridian/M600 variant",
    "BE9": "Beech King Air 90(generic)", "BE9L": "King Air 90", "BE9T": "King Air F90",
    "BE10": "King Air 100", "BE20": "King Air 200", "B200": "King Air 200(dup code)",
    "B250": "FLAG:blank-name, assumed King Air 250", "B300": "King Air 300",
    "B350": "King Air 350", "AC90": "Gulfstream/Rockwell Commander turboprop",
    "AC95": "Gulfstream Jetprop Commander 1000", "B90": "FLAG:blank-name, assumed King Air 90",
    "C208": "Cessna 208 Caravan", "C425": "Cessna 425 Conquest I (Corsair)",
    "C441": "Cessna 441 Conquest II", "DHC6": "De Havilland Twin Otter",
    "DH2T": "De Havilland DHC-2 Turbo Beaver", "DHC2": "FLAG:piston Beaver, see piston set instead",
    "MU2": "Mitsubishi MU-2", "MU2B": "Mitsubishi MU-2B", "MU2P": "Mitsubishi MU-2(variant)",
    "MU20": "Mitsubishi MU-2(variant)", "SW2": "Swearingen Merlin 2", "SW3": "Swearingen Merlin 3",
    "SW4": "Swearingen Metroliner", "SWA": "FLAG:blank-name, assumed Metroliner/Merlin",
    "P180": "Piaggio P-180 Avanti", "PAY": "Piper Cheyenne(generic)", "PAY1": "Cheyenne I",
    "PAY2": "Cheyenne II", "PAY3": "Cheyenne III", "PAY4": "Cheyenne 400",
    "PAY5": "FLAG:blank-name Cheyenne variant", "PAYE": "FLAG:blank-name Cheyenne variant",
    "PAYN": "FLAG:blank-name Cheyenne variant", "KODI": "Quest/Daher Kodiak",
    "LNP4": "Lancair Propjet (kit turboprop)", "EVOT": "Lancair Evolution Turbine (kit turboprop)",
    "B36T": "Allison 36 Turbine Bonanza conversion", "B60T": "Beech 60 Royal Turbine Duke conversion",
    "STAR": "Beech 2000 Starship (pusher turboprop)", "L410": "Let L-410",
    "BE30": "Raytheon/Beech 300 Super King Air", "BE90": "FLAG:blank, assumed King Air 90 variant",
    "G159": "Grumman/Gulfstream G-159 Gulfstream I (twin turboprop airliner/bizliner)",
    "EPIC": "FLAG:code name 'Dynasty', assumed Epic Aircraft (LT/E1000-family turboprop kit)",
    "C212": "FLAG:CASA C-212 Aviocar, civil/utility use assumed (also flown military)",
    "G21T": "Grumman G-21 Turbo Goose conversion",
}
# DHC2 is explicitly piston (see PISTON dict below); the entry above in
# TURBOPROP is just documentation that we considered and rejected it there.
del TURBOPROP["DHC2"]

# -- airline_widebody --
AIRLINE_WIDEBODY = {
    "B742": "747-200", "B744": "747-400", "B747": "747(generic)", "B748": "747-8",
    "B74S": "747SP", "B762": "767-200", "B763": "767-300", "B764": "767-400",
    "B767": "767(generic)", "B772": "777-200", "B773": "777-300", "B777": "777(generic)",
    "B77L": "777-200LR/F", "B77W": "777-300ER", "B788": "787-8", "B789": "787-9",
    "B78X": "787-10", "A330": "A330(generic)", "A332": "A330-200", "A333": "A330-300",
    "A335": "FLAG:blank-name, assumed A330 variant", "A339": "A330-900neo",
    "A342": "A340-200", "A343": "A340-300", "A345": "A340-500", "A346": "A340-600",
    "A359": "A350-900", "A35K": "A350-1000", "A388": "A380-800",
    "A306": "A300B4-600", "A310": "A310", "DC10": "DC-10", "MD11": "MD-11",
}

# -- airline_narrowbody --
AIRLINE_NARROWBODY = {
    "B712": "717-200", "B717": "717(generic)", "B721": "FLAG:blank-name, assumed 727",
    "B722": "727-200", "B732": "737-200", "B733": "737-300", "B734": "737-400",
    "B735": "737-500", "B736": "737-600", "B737": "737-700", "B738": "737-800",
    "B739": "737-900", "B73M": "737-300(dup code)", "B38M": "737 MAX 8", "B39M": "737 MAX 9",
    "B703": "707-300", "B752": "757-200", "B753": "757-300", "B757": "757(generic)",
    "BCS1": "Bombardier CS100/A220-100", "BCS3": "Bombardier CS300/A220-300",
    "A318": "A318", "A319": "A319", "A320": "A320", "A321": "A321",
    "A20N": "A320neo", "A21N": "A321neo",
    "DC91": "DC-9-10", "DC93": "DC-9-30", "DC87": "DC-8-70",
    "MD80": "MD-80(generic)", "MD81": "MD-81", "MD82": "MD-82", "MD83": "MD-83",
    "MD87": "MD-87", "MD88": "MD-88", "MD90": "MD-90",
}

# -- military (explicit: fighters/bombers/transports/tankers/trainers/mil helicopters/tiltrotor) --
MILITARY = {
    "F15": "F-15 Eagle", "F16": "F-16 Fighting Falcon", "F18": "F/A-18 Hornet",
    "F18H": "F/A-18 Hornet(dup)", "F18S": "F/A-18 Hornet(dup)", "F22": "F-22 Raptor",
    "F35": "F-35A", "F5": "F-5 Freedom Fighter", "F86": "F-86 Sabre", "F2H": "F2H Banshee",
    "FA18": "FLAG:reclassified from aircraft_classes.csv is_bizjet=1 (FALCON_RE false match on "
            "'FA'+digit); blank name, almost certainly F/A-18 not a Dassault Falcon "
            "(Dassault never made an 18-series) -- treated as military here",
    "EUFI": "Eurofighter Typhoon", "HAWK": "BAe Hawk", "AJET": "Dassault/Dornier Alpha Jet",
    "L29": "Aero L-29 Delfin", "L29B": "Aero L-29(variant)", "L39": "Aero L-39 Albatros",
    "L159": "Aero L-159", "M339": "Aermacchi MB-339", "S211": "SIAI-Marchetti S.211",
    "TEX2": "Raytheon T-6 Texan II", "TEX6": "Raytheon T-6(variant)",
    "TUCA": "Embraer T-27 Tucano", "T6": "North American T-6 Texan",
    "T28": "North American T-28", "T28R": "T-28(variant)", "T34": "Beech T-34 Mentor",
    "T34P": "Beech T-34B Mentor(piston)", "T34T": "Beech T-34C Turbo Mentor",
    "T38": "T-38 Talon", "T38C": "T-38C", "T45": "T-45 Goshawk",
    "AV8": "AV-8B Harrier", "HAR": "AV-8 Harrier(dup)", "F260": "Aermacchi SF.260 trainer",
    "C130": "C-130 Hercules", "C30J": "C-130J Hercules", "C13J": "C-130J(variant)",
    "C13O": "C-130(variant)", "C135": "C/KC-135", "C141": "C-141 StarLifter",
    "C17": "C-17 Globemaster III", "C17A": "C-17A(variant)", "C27J": "C-27J Spartan",
    "C295": "Airbus C-295 military transport", "CN35": "CASA/IPTN CN-235 military transport",
    "C2": "C-2 Greyhound", "C2A": "C-2A(variant)", "C5": "C-5 Galaxy",
    "C5B": "C-5B", "C5M": "C-5M", "C5X": "FLAG:blank-name, assumed C-5 variant",
    "K35A": "KC-135A Stratotanker", "K35R": "KC-135R", "K135": "KC-135(generic)",
    "KC10": "KC-10 Extender", "KC30": "KC-30/A330 MRTT", "KC35": "KC-135(dup)",
    "R135": "RC-135", "RC70": "FLAG:blank-name, assumed recon variant",
    "AH64": "AH-64 Apache", "H64": "AH-64(dup)", "H53": "H-53 Sea Stallion",
    "H60": "H-60 Black Hawk/Seahawk", "H46": "CH-46 Sea Knight(dup)",
    "H47": "CH-47 Chinook", "CH46": "CH-46 Sea Knight", "UH1": "UH-1 Huey",
    "UH1Y": "UH-1Y Venom", "UH60": "UH-60 Black Hawk", "HH60": "HH-60 rescue variant",
    "MV22": "MV-22 Osprey", "V22": "V-22 Osprey(generic)",
    "EA18": "EA-18G Growler", "EA6B": "EA-6B Prowler", "E2": "E-2 Hawkeye",
    "E6": "E-6 Mercury", "E3TF": "E-3 Sentry", "P3": "P-3 Orion", "P8": "P-8 Poseidon",
    "B1": "B-1 Lancer", "U21": "Beech U-21 Ute (military King Air)",
    "P51": "North American P-51 Mustang (warbird fighter)", "H25": "Piasecki H-25 Army Mule",
    "MQ4C": "MQ-4C Triton (UAS)", "A400": "Airbus A400M Atlas military transport",
    "PC9": "Pilatus PC-9 military trainer", "EXP1_MIL_NOTE": None,  # placeholder, removed below
}
del MILITARY["EXP1_MIL_NOTE"]

# -- helicopter: civil/commercial rotorcraft (military rotorcraft are in MILITARY above) --
HELICOPTER = {
    "A109": "Agusta A109", "A119": "AgustaWestland AW119 Koala", "A139": "Agusta AB-139",
    "AS50": "Aerospatiale AS-350/355", "AS65": "Aerospatiale AS-365",
    "GTWN": "Aerospatiale AS-355(dup code)", "B06": "Bell 206", "B407": "Bell 407",
    "B412": "Bell 412", "B429": "Bell 429", "BE22": "Bell 222",
    "EC30": "Eurocopter EC130", "EC35": "Eurocopter EC135", "EC45": "Eurocopter EC145",
    "ECHO": "Eurocopter EC120", "H160": "Airbus Helicopters H160",
    "R22": "Robinson R22", "R44": "Robinson R44", "S61": "Sikorsky S-61",
    "S76": "Sikorsky S-76", "S92": "Sikorsky S-92", "H269": "Hughes/Schweizer 269",
    "H500": "Boeing/MD 500", "EXP1": "McDonnell MD-902 Explorer", "HELI": "generic helicopter",
    "HELO": "generic helicopter(dup)",
}

# -- piston: GA piston singles & twins --
PISTON = {
    "C150": "Cessna 150", "C152": "Cessna 152", "C170": "Cessna 170", "C172": "Cessna 172",
    "C175": "Cessna 175", "C177": "Cessna 177", "C180": "Cessna 180", "C182": "Cessna 182",
    "C185": "Cessna 185", "C190": "Cessna 190", "C195": "Cessna 195", "C205": "Cessna 205",
    "C206": "Cessna 206", "C207": "Cessna 207", "C210": "Cessna 210", "C06T": "Cessna 206T",
    "C10T": "Cessna P210 turbo(piston)", "C212x_unused": None,
    "C22": "FLAG:blank-name, assumed Cessna single", "C240": "Cessna TTx 240",
    "C241": "FLAG:blank-name, assumed Cessna 240 variant", "C303": "Cessna T303 Crusader",
    "C310": "Cessna 310", "C320": "Cessna 320 Skyknight", "C335": "Cessna 335",
    "C337": "Cessna 337 Skymaster", "C340": "Cessna 340", "C401": "Cessna 401",
    "C402": "Cessna 402", "C404": "Cessna 404 Titan", "C408": "FLAG:blank-name Cessna twin",
    "C412": "Cessna 412", "C414": "Cessna 414 Chancellor", "C420": "FLAG:blank-name Cessna twin",
    "C421": "Cessna 421 Golden Eagle", "C72R": "Cessna Cutlass RG", "C77R": "Cessna Cardinal RG",
    "C82R": "Cessna Skylane RG", "C82S": "FLAG:blank Cessna variant", "C82T": "FLAG:blank Cessna variant",
    "C85R": "FLAG:blank Cessna variant", "DHC2": "De Havilland DHC-2 Beaver (piston)",
    "T210": "Cessna T210 (turbocharged piston single)", "T206": "Cessna T-206 (turbocharged piston single)",
    "P210": "Riley Super P210 (turbocharged piston single)", "D228": "Dornier Do-28 (piston twin)",
    "BE19": "Beech 19 Sport (piston single)", "BE18": "Beech 18 (classic piston twin)",
    "NAVI": "FLAG:name field literally says 'C335' -- Cessna 335 (piston twin)",
    "PA23": "Piper Aztec", "PA24": "Piper Comanche", "PA27": "Piper Aztec(dup)",
    "PA28": "Piper Cherokee", "PA30": "Piper Twin Comanche", "PA31": "Piper Navajo",
    "PA32": "Piper Cherokee Six", "PA34": "Piper Seneca", "PA36": "Piper Pawnee Brave",
    "PA38": "Piper Tomahawk", "PA44": "Piper Seminole", "PA46": "Piper Malibu(piston)",
    "P23R": "Piper Aztec PA23", "P28": "FLAG:blank, assumed Piper Cherokee",
    "P28A": "Piper Cherokee", "P28B": "Piper Turbo Dakota", "P28R": "Piper Arrow",
    "P28S": "Piper Turbo Arrow", "P28T": "Piper Arrow 4", "P28U": "FLAG:blank Piper variant",
    "P32A": "FLAG:blank, assumed Piper Cherokee Six", "P32R": "Piper PA-32",
    "P32T": "Piper/Embraer Lance 2", "P337": "Cessna T337 Skymaster(dup)",
    "P45T": "FLAG:blank, assumed Piper Malibu variant", "P46": "FLAG:blank, assumed Piper Malibu",
    "P46P": "FLAG:ambiguous, listed in TURBOPROP as assumed Meridian -- do not double-list",
    "P68": "Partenavia P68 Victor",
    "BE23": "Beech Sundowner", "BE24": "Beech Sierra", "BE26": "FLAG:blank Beech variant",
    "BE33": "Beech Bonanza 33", "BE35": "Beech Bonanza 35", "BE36": "Beech Bonanza 36",
    "BE50": "Beech Twin Bonanza", "BE55": "Beech Baron 55", "BE56": "Beech Turbo Baron 56",
    "BE58": "Beech Baron 58", "BE60": "Beech 60 Duke(piston)", "BE65": "Beech Queen Air 65",
    "BE68": "FLAG:blank Beech twin variant", "BE76": "Beech Duchess", "BE95": "Beech Travel Air",
    "B36": "FLAG:blank, assumed Beech Bonanza 36", "B58": "Beech Baron 58(dup)",
    "B58T": "FLAG:blank, assumed Baron 58 turbo", "B60": "FLAG:blank, assumed Beech 60 Duke",
    "M020": "Mooney M20(dup)", "M20": "Mooney M20(generic)", "M20A": "Mooney M20A",
    "M20C": "Mooney M20C", "M20E": "Mooney M20E", "M20G": "Mooney M20G", "M20K": "Mooney M20K",
    "M20P": "Mooney M20C Ranger", "M20Q": "Mooney M20Q", "M20R": "Mooney M20R",
    "M20S": "Mooney M20S", "M20T": "Turbo Mooney M20K", "M20U": "Mooney M20U",
    "MO20": "Mooney M20(dup)", "MO21": "Mooney M21(dup)", "MO2P": "FLAG:blank Mooney variant",
    "S22": "Cirrus SR22(dup code)", "S22T": "Cirrus SR22 Turbo", "SR20": "Cirrus SR20",
    "SR22": "Cirrus SR22", "SR10": "FLAG:blank, assumed Cirrus variant",
    "DA20": "Diamond DA20", "DA40": "Diamond DA40", "DA42": "Diamond DA42(piston twin)",
    "DA50": "FLAG:blank, assumed Diamond DA50", "DA60": "FLAG:blank, assumed Diamond variant",
    "DA62": "Diamond DA62", "DV20": "Diamond DV20",
    "AA1": "American AA-1 Trainer", "AA5": "American AA-5 Traveler", "AA5A": "AA-5A",
    "AA5B": "AA-5B", "AA7": "AA-7",
    "AERO": "Aerostar 600", "AEST": "Piper Aerostar", "ARST": "FLAG:blank, assumed Aerostar",
    "BL17": "Bellanca Viking", "BL8": "Bellanca 8 Scout", "B14C": "Bellanca 14",
    "AC50": "Aero Commander 500", "AC56": "Aero Commander 560", "AC68": "Aero Commander 680FP",
    "AC70": "FLAG:blank, assumed Aero Commander", "AC80": "Aero Commander Turbo 680",
    "AC09": "FLAG:blank, assumed small Commander/Cessna", "AC11": "North American Commander 112",
    "GA7": "Grumman American Cougar(piston twin)", "GA8": "Gippsland GA-8 Airvan",
    "G44": "Grumman Widgeon(piston amphibian)",
    "M5": "Maule M-5", "M7": "Maule M-7", "MAUL": "Maule(generic)",
    "TB9": "Socata TB-9", "TB10": "Socata TB-10 Tobago", "TB20": "FLAG:name says Taylorcraft Seabird",
    "TB21": "Socata TB-21", "TOBA": "Socata Tobago(dup)", "TRIN": "Socata TB-21 Trinidad(dup)",
    "RALL": "Socata/Morane-Saulnier Rallye", "RANG": "Navion Rangemaster", "COUR": "Helio Courier",
    "F8L": "Aeromere F-8L Falco", "BT36": "Beechcraft Bonanza(dup)",
    "G120": "Grob G-120 trainer(piston)", "P06T": "Tecnam P2006T(piston twin)",
    "P10T": "FLAG:blank, assumed Tecnam variant",
    "E300": "Extra EA-300 aerobatic", "E500": "Extra 500 aerobatic",
    "VL3": "FLAG:blank, assumed light-sport aircraft", "COL": "Lancair Columbia(generic)",
    "COL3": "Lancair Columbia 400", "COL4": "Lancair Columbia 400(dup)",
    "COLA": "FLAG:blank, assumed Columbia variant", "COLT": "FLAG:blank, assumed Columbia variant",
    "LNC2": "Lancair 360", "LNC3": "Lancair 320", "LNC4": "Lancair 4", "LNCE": "Lancair Super ES",
    "LNCR": "FLAG:blank, assumed Lancair variant", "LEG2": "Lancair Legacy 2000",
    "EVOL": "Lancair Evolution(piston)", "EVO": "FLAG:blank, assumed Lancair Evolution",
    "AG5B": "Lancair/Tiger AG-5B", "GLAS": "New Glasair", "GLST": "Stoddard-Hamilton GlaStar",
    "RV": "FLAG:blank, Van's RV(generic kit)", "RV4": "Van's RV-4", "RV4A": "RV-4A",
    "RV6": "RV-6", "RV6A": "RV-6A", "RV7": "RV-7", "RV7A": "RV-7A", "RV8": "RV-8",
    "RV9": "RV-9", "RV10": "RV-10", "RV12": "RV-12", "RV14": "RV-14",
    "SLG2": "Sling 2", "SLG4": "Sling 4", "SLNG": "FLAG:blank, assumed Sling",
    "XL2": "Liberty XL-2", "HROC": "Harmon Rocket", "BKUT": "Berkut",
    "COZY": "Rutan Cozy", "DEFI": "Rutan Defiant", "FDCT": "Flight Design CT (LSA)",
    "VELO": "Velocity", "VEL": "FLAG:blank, assumed Velocity", "EXTR": "FLAG:blank, assumed Extra",
    "EWP": "FLAG:blank, assumed experimental", "LGEZ": "Rutan Long-EZ", "PARO": "FLAG:blank, assumed homebuilt",
    "HUSK": "Aviat Husky", "CH7A": "Aeronca 7AC Champion", "CH7B": "Bellanca 7GCBC Citabria",
    "HXA": "Experimental (Cruise < 101 KT)", "HXB": "Experimental Aircraft", "HXC": "FLAG:blank experimental",
    "P92": "FLAG:blank, assumed Tecnam P92 LSA", "EV97": "FLAG:blank, assumed Evektor LSA",
    "EVSS": "Evektor Sportstar", "DV20_dup": None,
    "KIS4": "FLAG:blank, assumed kit aircraft", "IR23": "FLAG:blank, assumed homebuilt",
    "LSA": "generic light-sport aircraft", "VK3P": "FLAG:blank, assumed kit aircraft",
    "SX30": "Swearingen SX-300(piston homebuilt)",
}
del PISTON["C212x_unused"]
del PISTON["DV20_dup"]
# Resolve the one deliberate overlap note (P46P is listed for documentation
# in both dicts above; the TURBOPROP entry wins -- see CLASS_DICTS order).
del PISTON["P46P"]

# Priority order used to resolve the (very few) codes appearing in more than
# one dict above (documentation overlaps only -- enforced at build time, see
# _build_lookup's duplicate check).
CLASS_DICTS = [
    ("longrange_bizjet", LONGRANGE_BIZJET),
    ("large_bizjet", LARGE_BIZJET),
    ("midsize_bizjet", MIDSIZE_BIZJET),
    ("light_jet", LIGHT_JET),
    ("regional", REGIONAL),
    ("turboprop", TURBOPROP),
    ("airline_widebody", AIRLINE_WIDEBODY),
    ("airline_narrowbody", AIRLINE_NARROWBODY),
    ("military", MILITARY),
    ("helicopter", HELICOPTER),
    ("piston", PISTON),
]


def _build_lookup():
    """Flatten CLASS_DICTS into code -> (type_class, rule_note), erroring loudly
    if the same code was accidentally placed in two buckets (keeps the hand-built
    table honest)."""
    lookup = {}
    dupes = []
    for cls, d in CLASS_DICTS:
        for code, note in d.items():
            if code in lookup:
                dupes.append((code, lookup[code][0], cls))
            else:
                lookup[code] = (cls, note)
    if dupes:
        raise RuntimeError(f"aircraft code listed in >1 class bucket (fix the script): {dupes}")
    return lookup


CODE_LOOKUP = _build_lookup()

# A conservative GENERIC fallback for codes NOT in any dict above (new codes
# never seen while building this table, or ones legitimately too obscure to
# hand-classify). We do NOT use broad keyword heuristics here (e.g. "turbo"
# in the name is just as likely a turbocharged PISTON as a turboprop -- see
# the header comment) -- unmatched codes default to "other" and are listed in
# the run log so a human can extend the dicts above if a high-volume code
# ever lands here.


def classify_type_class(code, name):
    """Return (type_class, rule_note) for one TFMSC aircraft code."""
    hit = CODE_LOOKUP.get(code)
    if hit:
        return hit
    return "other", "unclassified (not in hand-built type_class_map; see run log)"


# ================================================================== streaming parse (daily grain)
def parse_tfmsc_daily():
    by_day = defaultdict(lambda: [0, 0])  # (date, airport, flight_type, ac_code) -> [dep, arr]
    ac_name_votes = defaultdict(Counter)
    ac_total_ops = Counter()
    flight_types_seen = Counter()
    months_seen = set()
    date_min, date_max = None, None
    n_data_rows = 0
    n_malformed = 0

    # lightweight reconciliation (airport Sub-Total + grand Total rows only --
    # cheaper than step0c's date-level check and gives us real confidence
    # that the daily sums reconcile to the report's own totals)
    airport_running = {a: [0, 0, 0] for a in VALID_AIRPORTS}
    grand_running = [0, 0, 0]
    airport_checks = {}
    grand_check = None

    buf = ""
    with open(TFMSC_VEGAS_HTML, encoding="latin-1", errors="replace") as f:
        while True:
            chunk = f.read(CHUNK_SIZE)
            buf += chunk
            parts = buf.split("</tr>")
            buf = parts.pop()
            for part in parts:
                if "table_header" in part or "<h1>" in part:
                    continue

                if "table_subtotal_lead" in part:
                    label_m = SUBTOTAL_LEAD_RE.search(part)
                    vals = SUBTOTAL_VAL_RE.findall(part)
                    if not label_m or len(vals) != 7:
                        continue
                    label = label_m.group(1).strip()
                    if label.startswith("Sub-Total for "):
                        label = label[len("Sub-Total for "):].strip()
                    am = AIRPORT_SUBTOTAL_RE.match(label)
                    if am:
                        dep, arr, tot = to_int(vals[0]), to_int(vals[1]), to_int(vals[2])
                        airport = am.group(1)
                        ok = [dep, arr, tot] == airport_running[airport]
                        airport_checks[airport] = (ok, (dep, arr, tot), tuple(airport_running[airport]))
                        airport_running[airport] = [0, 0, 0]
                    continue

                if "table_footer_lead" in part:
                    vals = [v for v in FOOTER_VAL_RE.findall(part) if v.strip() != "&nbsp;"]
                    if len(vals) == 7:
                        dep, arr, tot = to_int(vals[0]), to_int(vals[1]), to_int(vals[2])
                        grand_check = ((dep, arr, tot), tuple(grand_running))
                    continue

                cm = COUNTER_RE.search(part)
                spans = SPAN_RE.findall(part)
                if not cm or len(spans) != 12:
                    if "<td align=right>" in part:
                        n_malformed += 1
                    continue

                (airport_raw, date_raw, flight_type, weight_class, ac_raw,
                 dep_s, arr_s, tot_s, *_rest) = spans

                airport_code, _ = split_code_name(airport_raw)
                if airport_code not in VALID_AIRPORTS:
                    n_malformed += 1
                    continue
                ac_code, ac_name = split_code_name(ac_raw)
                dep, arr, tot = to_int(dep_s), to_int(arr_s), to_int(tot_s)

                date = datetime.strptime(date_raw.strip(), "%m/%d/%Y")
                date_key = date.strftime("%Y-%m-%d")
                if date_min is None or date < date_min:
                    date_min = date
                if date_max is None or date > date_max:
                    date_max = date
                months_seen.add(date.strftime("%Y-%m"))
                flight_types_seen[flight_type.strip()] += 1

                key = (date_key, airport_code, flight_type.strip(), ac_code)
                row = by_day[key]
                row[0] += dep
                row[1] += arr

                ac_name_votes[ac_code][ac_name] += 1
                ac_total_ops[ac_code] += tot
                n_data_rows += 1

                airport_running[airport_code][0] += dep
                airport_running[airport_code][1] += arr
                airport_running[airport_code][2] += tot
                grand_running[0] += dep
                grand_running[1] += arr
                grand_running[2] += tot

            if chunk == "":
                break

    return dict(
        by_day=by_day, ac_name_votes=ac_name_votes, ac_total_ops=ac_total_ops,
        flight_types_seen=flight_types_seen, months_seen=months_seen,
        date_min=date_min, date_max=date_max, n_data_rows=n_data_rows,
        n_malformed=n_malformed, airport_checks=airport_checks, grand_check=grand_check,
    )


def load_aircraft_classes_csv():
    """Read data/aircraft_classes.csv (built by the sibling monthly workflow),
    read-only, for reconciliation. Returns {} if it doesn't exist yet."""
    if not AIRCRAFT_CLASSES_CSV.exists():
        return {}
    out = {}
    with open(AIRCRAFT_CLASSES_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["ac_code"]] = row
    return out


def main(log):
    def p(*a):
        print(*a)
        print(*a, file=log)

    p(f"Reading {TFMSC_VEGAS_HTML} ...")
    result = parse_tfmsc_daily()

    p("\n=== Date range ===")
    p(f"{result['date_min'].date()} .. {result['date_max'].date()}  "
      f"({len(result['months_seen'])} distinct months)")
    p(f"data rows parsed: {result['n_data_rows']:,}  malformed/skipped: {result['n_malformed']:,}")
    p(f"distinct (date,airport,flight_type,ac_code) daily keys: {len(result['by_day']):,}")

    p("\n=== Flight types seen ===")
    for k, v in result["flight_types_seen"].most_common():
        p(f"  {k!r}: {v:,}")

    p("\n=== Reconciliation vs report's own Sub-Total/Total rows ===")
    for airport, (ok, parsed, computed) in sorted(result["airport_checks"].items()):
        p(f"  airport Sub-Total {airport}: parsed={parsed} computed={computed} match={ok}")
    if result["grand_check"]:
        parsed, computed = result["grand_check"]
        p(f"  grand Total: parsed={parsed} computed={computed} match={parsed == computed}")
    else:
        p("  grand Total row: NOT FOUND")
    # the grand Total is the only proof that the file is complete (same rule as step0c_tfmsc.py)
    if not result["grand_check"] or result["grand_check"][0] != result["grand_check"][1]:
        raise ValueError(f"the grand Total row of {TFMSC_VEGAS_HTML.name} is missing or differs from the rows read: "
                         "the download is incomplete; no table was written")

    # ---- classify every aircraft code seen ----
    codes = sorted(result["ac_total_ops"])
    class_rows = []
    class_counts = Counter()
    other_codes = []
    for code in codes:
        name = result["ac_name_votes"][code].most_common(1)[0][0] if result["ac_name_votes"][code] else ""
        cls, note = classify_type_class(code, name)
        class_rows.append((code, name, cls, note))
        class_counts[cls] += result["ac_total_ops"][code]
        if cls == "other":
            other_codes.append((code, name, result["ac_total_ops"][code]))

    p(f"\n=== type_class_map.csv: {len(class_rows)} aircraft codes classified ===")
    for cls in VALID_CLASSES:
        p(f"  {cls:18s}: {class_counts.get(cls, 0):>10,d} total ops")

    other_codes.sort(key=lambda r: -r[2])
    p(f"\n=== 'other' bucket: {len(other_codes)} codes (top 25 by ops, for manual review) ===")
    for code, name, ops in other_codes[:25]:
        p(f"  {code:6s} {ops:>8,d}  {name}")

    with open(TYPE_CLASS_MAP_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ac_code", "ac_name", "type_class", "rule_note"])
        w.writerows(class_rows)
    p(f"\nWrote {TYPE_CLASS_MAP_CSV}")

    # ---- reconcile against data/aircraft_classes.csv (read-only) ----
    other_map = load_aircraft_classes_csv()
    BIZJET_CLASSES = {"longrange_bizjet", "large_bizjet", "midsize_bizjet", "light_jet"}
    recon_rows = []
    agree_biz = disagree_biz = agree_lr = disagree_lr = 0
    if other_map:
        for code, name, cls, note in class_rows:
            other = other_map.get(code)
            if other is None:
                continue
            their_biz = other["is_bizjet"] == "1"
            their_lr = other["is_longrange"] == "1"
            our_biz = cls in BIZJET_CLASSES
            our_lr = cls == "longrange_bizjet"
            biz_ok = their_biz == our_biz
            lr_ok = their_lr == our_lr
            agree_biz += biz_ok
            disagree_biz += not biz_ok
            agree_lr += lr_ok
            disagree_lr += not lr_ok
            if not biz_ok or not lr_ok:
                recon_rows.append((code, name, cls, their_biz, our_biz, their_lr, our_lr, note))
        with open(RECONCILE_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["ac_code", "ac_name", "our_type_class", "their_is_bizjet", "our_is_bizjet_equiv",
                        "their_is_longrange", "our_is_longrange_equiv", "our_rule_note"])
            w.writerows(recon_rows)
        p(f"\n=== Reconciliation vs data/aircraft_classes.csv ===")
        p(f"  is_bizjet agree: {agree_biz}  disagree: {disagree_biz}")
        p(f"  is_longrange agree: {agree_lr}  disagree: {disagree_lr}")
        p(f"  {len(recon_rows)} mismatches written to {RECONCILE_CSV}")
    else:
        p("\ndata/aircraft_classes.csv not found yet (sibling workflow not done) -- "
          "skipping reconciliation; type_class_map.csv still written standalone.")

    # ---- build & write the daily parquet ----
    code_to_class = {code: cls for code, _name, cls, _note in class_rows}
    rows = []
    for (date, airport, ftype, code), (dep, arr) in result["by_day"].items():
        rows.append((date, airport, ftype, code_to_class.get(code, "other"), code, arr, dep))
    df = pd.DataFrame(rows, columns=["date", "airport", "flight_type", "type_class", "ac_code",
                                      "arrivals", "departures"])
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "airport", "type_class", "ac_code"]).reset_index(drop=True)
    df.to_parquet(OUT_PARQUET, index=False)
    p(f"\nWrote {OUT_PARQUET}  ({len(df):,} rows, {df['date'].min().date()}..{df['date'].max().date()})")

    p("\n=== Sanity: bizjet-class daily ops at LAS/HND/VGT, a few sample months ===")
    biz_df = df[df["type_class"].isin(BIZJET_CLASSES | {"turboprop"})]
    sample = biz_df[biz_df["date"].dt.strftime("%Y-%m").isin(["2019-06", "2023-06", "2024-06"])]
    agg = sample.groupby([sample["date"].dt.strftime("%Y-%m"), "airport", "type_class"])[
        ["arrivals", "departures"]].sum()
    p(agg.to_string())

    p("\nDone.")


if __name__ == "__main__":
    with open(LOG_PATH, "w", encoding="utf-8") as log:
        main(log)
