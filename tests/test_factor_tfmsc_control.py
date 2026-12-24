"""Tester for job tfmsc_control (round 1). Run: python -m pytest tests/test_factor_tfmsc_control.py -q
Offline checks only, plus one optional live probe (set TFMSC_LIVE=1) that confirms the login wall."""
import os
from pathlib import Path
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "src" / "step0t_tfmsc_control.py"
DOC = ROOT / "docs" / "data" / "tfmsc_manual_download.md"
CSV = ROOT / "data" / "factors" / "tfmsc_control_monthly.csv"
AIRPORTS = ["TEB", "PBI", "VNY", "SDL", "OPF", "HPN", "DAL", "APA", "MDW", "ASE"]
TYPES = ["GLF4", "GLF5", "GLF6", "GA7C", "GA8C", "GLEX", "GL5T", "GL7T", "FA7X", "FA8X", "FA6X", "F900"]

def test_files_exist():
    assert SCRIPT.exists()
    DOC.stat()        # FileNotFoundError: skipped without the private files (tests/conftest.py)

def test_script_cites_source():
    head = SCRIPT.read_text(encoding="utf-8")[:4000]
    for k in ["Publisher", "Title", "https://www.aspm.faa.gov/tfms/sys/Airport.asp", "Accessed", "Licence"]:
        assert k in head, k

def test_doc_has_full_instructions():
    t = DOC.read_text(encoding="utf-8")
    for a in AIRPORTS + TYPES:
        assert a in t, a
    for k in ["01/01/2015", "08/31/2026", "Month", "Aircraft Type", "Excel"]:
        assert k in t, k

def test_script_does_not_use_credentials_or_write_csv():
    src = SCRIPT.read_text(encoding="utf-8")
    code = src.split('"""', 2)[-1]  # skip header docstring
    assert "credentials.json" not in code
    assert "to_csv" not in code

def test_no_fabricated_csv_or_valid_if_present():
    if not CSV.exists():
        pytest.skip("no real data yet")
    df = pd.read_csv(CSV)
    need = {"month", "airport_group", "ac_code", "departures", "arrivals", "total_ops", "public_date"}
    assert need <= set(df.columns)
    assert (pd.to_datetime(df["public_date"]) > pd.to_datetime(df["month"]) + pd.offsets.MonthEnd(0)).all()

@pytest.mark.skipif(os.environ.get("TFMSC_LIVE") != "1", reason="live probe off")
def test_live_login_wall():
    import requests
    r = requests.get("https://www.aspm.faa.gov/tfms/sys/Airport.asp", allow_redirects=False, timeout=20,
                     headers={"User-Agent": "Mozilla/5.0"})
    assert r.status_code in (301, 302) and "default.asp" in r.headers.get("Location", "")
