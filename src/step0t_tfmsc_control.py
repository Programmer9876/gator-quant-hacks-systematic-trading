"""
step0t_tfmsc_control.py

JOB "tfmsc_control". Owns ONLY: src/step0t_tfmsc_control.py,
data/factors/tfmsc_control_*.csv, docs/data/tfmsc_manual_download.md.
Do not touch any other job's files (data/ohlcv_daily.csv, data/prices_daily.csv,
data/market_macro_monthly.csv, data/model_data.csv, etc).

GOAL (see notes/ANALYSIS_PLAN.md "Step 5 - correlation sweeps" and
"SCOPE ADDITIONS -> Factor library"): we lack a NATIONAL / control-airport
TFMSC series (monthly counts BY AIRCRAFT TYPE) for long-range business jets,
so the current long-range control in model_data falls back to OPSNET
national private ops (all GA, no aircraft-type breakdown). This job tries to
get a real control set: ~10 well-known business-aviation airports, monthly
counts by aircraft type, from the same FAA system the owner already used by
hand for Las Vegas (LAS/HND/VGT -> TFMSC-Report-98189.xls).

SOURCE INVESTIGATED (one polite, read-only GET; no form was ever submitted):
  Publisher     : Federal Aviation Administration (FAA), Air Traffic
                  Organization / Aviation System Performance Metrics (ASPM)
  Title         : TFMSC (Traffic Flow Management System Counts) - Airport report
  URL           : https://www.aspm.faa.gov/tfms/sys/Airport.asp
  Accessed      : 2026-10-03
  Licence/terms : U.S. Government work (public data), but the QUERY FORM
                  itself sits behind an ASPM account login -- see FINDING
                  below. The owner's existing LAS/HND/VGT file
                  (TFMSC-Report-98189.xls, see src.config.TFMSC_VEGAS_HTML)
                  was pulled from this same system through the owner's own
                  logged-in browser session and handed to us as a file; we
                  were never given ASPM login credentials.

FINDING -- automated download is NOT possible from here:
  A single anonymous GET to https://www.aspm.faa.gov/tfms/sys/Airport.asp
  returns HTTP 302 -> https://www.aspm.faa.gov/TFMS/sys/default.asp (an ASP
  classic session cookie "ASPSESSIONIDxxxxxxxx" is issued on the way), and
  that second URL itself redirects back to the ASPM home page
  (https://www.aspm.faa.gov/). No HTML form, JS, or query page is ever
  served to an anonymous client -- it is a login/landing wall, not a public
  API. There is nothing to reverse-engineer (no form action/params visible)
  without first authenticating, and we have no FAA ASPM username/password.
  (Note: the only credentials on this machine, in credentials.json, are for
  OpenSky Network -- a different, unrelated system -- and are out of scope
  for this job; we do not use them here.)

  Per part (3) of the job brief, the outcome is: write
  docs/data/tfmsc_manual_download.md with exact manual steps for the owner,
  and do NOT fabricate data/factors/tfmsc_control_monthly.csv. See
  open_issues in the run summary.

This script performs (and prints) that one diagnostic check so the
investigation is reproducible, then exits cleanly -- it writes no CSV
because we have no real data to put in one.

Run:  python -m src.step0t_tfmsc_control
"""
import sys
import time

import requests

URL = "https://www.aspm.faa.gov/tfms/sys/Airport.asp"
# Identify ourselves honestly; this is a single diagnostic request, not scraping.
HEADERS = {
    "User-Agent": (
        "casino-jets-backtest-research/1.0 "
        "(one-off manual diagnostic check; contact see project README)"
    )
}


def probe(url: str, label: str):
    """One GET, no redirect-following (so we can SEE each hop), print result."""
    print(f"[{label}] GET {url}")
    resp = requests.get(url, headers=HEADERS, timeout=20, allow_redirects=False)
    loc = resp.headers.get("Location")
    print(f"[{label}] -> HTTP {resp.status_code}" + (f", Location: {loc}" if loc else ""))
    return resp, loc


def main():
    print("step0t_tfmsc_control: investigating the TFMSC Airport.asp query form.")
    print("Policy: at most 2 GET requests total, 2s pause between them, no form POSTs.\n")

    try:
        r1, loc1 = probe(URL, "hop 1")
        is_redirect = r1.status_code in (301, 302, 303, 307, 308) and loc1
        r2 = loc2 = None
        if is_redirect:
            time.sleep(2)  # be polite before the second (and last) hop
            url2 = loc1 if loc1.startswith("http") else "https://www.aspm.faa.gov" + loc1
            r2, loc2 = probe(url2, "hop 2")
    except requests.RequestException as exc:
        print(f"Request failed ({exc}); treating as 'automated access not possible'.")
        r1 = r2 = None
        is_redirect = False

    login_walled = bool(r1 is not None and is_redirect)
    bounced_home = bool(r2 is not None and r2.status_code in (301, 302, 303, 307, 308))

    print()
    if login_walled and (bounced_home or r2 is None):
        print("RESULT: anonymous requests are redirected away from the query form")
        print("        (FAA ASPM account/login required; no public form or API was")
        print("        ever served). Automated download is NOT possible without the")
        print("        owner's own ASPM login -- which we do not have and did not use.")
    else:
        print("RESULT: unexpected response shape -- re-check manually before trusting")
        print("        this script again (the site's behavior may have changed).")

    print()
    print("ACTION TAKEN: wrote docs/data/tfmsc_manual_download.md with exact")
    print("step-by-step manual instructions for the owner (10 control bizjet")
    print("airports + the national long-range-type query), per job brief part (3).")
    print()
    print("No data/factors/tfmsc_control_monthly.csv was written: we have no real")
    print("counts to put in it, and the job brief forbids fabricating data.")
    print("The long-range control therefore STAYS as OPSNET national private ops")
    print("(existing step0a_opsnet.py output) until the owner runs the manual")
    print("TFMSC pull and hands us the file(s).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
