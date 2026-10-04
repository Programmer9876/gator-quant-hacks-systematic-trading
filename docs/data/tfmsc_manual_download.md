# TFMSC control-airport series — manual download instructions

**Job:** `tfmsc_control` (owns `src/step0t_tfmsc_control.py`,
`data/factors/tfmsc_control_*.csv`, this file).

## Why this is manual

`src/step0t_tfmsc_control.py` checked `https://www.aspm.faa.gov/tfms/sys/Airport.asp`
programmatically (2026-10-03, one polite GET + one follow-up GET, no form
POSTs). An anonymous request is redirected (`HTTP 302`) to
`/TFMS/sys/default.asp`, which redirects again to the ASPM home page — the
query form itself is never served to a logged-out client. FAA's
ASPM/TFMSC system requires a free FAA ASPM account login before any report
form appears, so there is no form markup to reverse-engineer and no public
API to call. This is the same system the owner already used by hand to get
`TFMSC-Report-98189.xls` (LAS/HND/VGT) — please repeat that process for the
control airports below using your existing ASPM login.

**Citation:** Federal Aviation Administration (FAA), Air Traffic
Organization — *TFMSC (Traffic Flow Management System Counts), Airport
report*. `https://www.aspm.faa.gov/tfms/sys/Airport.asp`. Accessed
2026-10-03. U.S. Government public data; ASPM account required to query
(terms of use at `https://www.aspm.faa.gov/`).

## Step-by-step (repeat the same steps you used for LAS/HND/VGT)

1. Log in to ASPM at `https://www.aspm.faa.gov/` with your existing account,
   then open **TFMSC → Airport** (`.../tfms/sys/Airport.asp`).
2. **Airport(s):** select the control set below, ideally **all in one query**
   if the airport picker allows multi-select (it did for LAS/HND/VGT — the
   output file tags each row with its own `Airport` column, so one combined
   file is fine and saves you trips). If the form only allows one airport at
   a time, repeat steps 2–6 per airport and save one file each.
3. **Date range:** `01/01/2015` to `08/31/2026` (same window as the Vegas
   pull), so the control series lines up month-for-month with
   `data/tfmsc_vegas_monthly.csv`.
4. **Grouping / output interval:** choose **Month** (not Day) if the form
   offers it — the Vegas file was daily and ~479 MB for 3 airports over this
   window; 10 airports daily would be enormous and is unnecessary since we
   only need monthly totals. If there is no monthly option, download daily
   as before — our existing parser (`src/step0c_tfmsc.py`) logic already
   knows how to sum daily rows to monthly.
5. **Breakdown by aircraft type:** make sure "Aircraft Type" (or equivalent)
   is a selected grouping/column, same as the Vegas report's `Aircraft Type`
   column — we need per-type counts, not just totals.
6. **Output format:** Excel/HTML export (same ".xls" that is really an HTML
   table, like `TFMSC-Report-98189.xls`) — whatever option produced that
   file before.
7. Save the result(s) as `TFMSC-Report-control-<airport-or-batch>.xls` next
   to the existing `TFMSC-Report-98189.xls` in the project root (or tell us
   the filename(s) you used) and let us know — `step0t_tfmsc_control.py`
   will be extended to parse it the same way `step0c_tfmsc.py` parses the
   Vegas file, writing `data/factors/tfmsc_control_monthly.csv`.
8. **(Optional, if the airport picker supports an "ALL" / national option)**
   also run one query with **all airports** (or "National") and the
   aircraft-type filter restricted to the long-range codes below, monthly,
   same date range. Save as `TFMSC-Report-national-longrange.xls`. This
   would give a true national long-range-jet control instead of our current
   stand-in (OPSNET national all-GA ops, which has no aircraft-type detail).

## Control airport set (10, documented choice)

Chosen as well-known, high-traffic U.S. business-aviation (Part 91/135
bizjet) airports, spanning regions and traveler types so the control isn't
just "another gambling destination":

| Code | Airport | Why chosen |
|------|---------|------------|
| TEB | Teterboro, NJ | Busiest U.S. bizjet airport (NYC metro) |
| PBI | Palm Beach Intl, FL | Heavy winter/seasonal bizjet traffic |
| VNY | Van Nuys, CA | Busiest GA airport in the U.S.; LA bizjet hub |
| SDL | Scottsdale, AZ | Major Southwest bizjet airport |
| OPF | Opa-locka Executive, FL | Miami-area bizjet/charter hub |
| HPN | Westchester County, NY | NYC-area bizjet alternative to TEB |
| DAL | Dallas Love Field, TX | Mixed commercial/charter, central U.S. |
| APA | Centennial, CO | Denver-area bizjet hub |
| MDW | Chicago Midway, IL | Mixed commercial/charter, Midwest |
| ASE | Aspen/Pitkin County, CO | Luxury ski-destination bizjet traffic — a useful *discretionary-leisure* control (high-net-worth travel that is NOT gambling-related), unlike the others which are mostly home-base/business bizjet traffic |

If the ASPM airport picker caps the number you can select at once, prioritize
TEB, VNY, PBI, HPN, APA first (largest, most liquid bizjet traffic; best
signal-to-noise as a control).

## Long-range aircraft type codes (for the optional national query, step 8)

`GLF4, GLF5, GLF6` (Gulfstream IV/V/650), `GA7C, GA8C` (Gulfstream
G700/G800), `GLEX, GL5T, GL7T` (Bombardier Global Express/5000/7500),
`FA7X, FA8X, FA6X` (Dassault Falcon 7X/8X/6X), `F900` (Falcon 900) — these
are the long-range / intercontinental-capable business jets most associated
with the kind of trip a Las Vegas high-roller would plausibly fly.

## What happens once a file lands

`step0t_tfmsc_control.py` will be extended to stream-parse it exactly like
`src/step0c_tfmsc.py` does for LAS/HND/VGT (never loading the whole HTML
table into memory), and write:

`data/factors/tfmsc_control_monthly.csv` — columns: `month, airport_group,
ac_code, departures, arrivals, total_ops`, plus bizjet/long-range monthly
totals for the control set, using the same `is_bizjet`/`is_longrange` rules
already in `data/aircraft_classes.csv`.

## Open issue

Until this manual download happens, the long-range/bizjet **control**
signal in the model keeps using OPSNET national private ops
(`src/step0a_opsnet.py` output) — an all-GA national count with no
aircraft-type breakdown — as a documented, weaker stand-in.
