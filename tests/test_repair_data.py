"""
Regression tests for the repaired mistakes of the data builders (src/step0*.py).
The ids (DB-1 ...) are those of the data audit.

Every test builds its own small synthetic input in tmp_path and points the builder there. Nothing reads or writes
the real data/ files and nothing goes online: every download function is replaced by a fake one.

Run:  python -m pytest tests/test_repair_data.py -q
"""
import datetime as dt
import importlib.util
import re
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf
import pytest


def _pdf(path, pages):
    """A PDF with a text layer. pages = [[(x, y, text), ...], ...]; y counts from the bottom of an 800 pt page."""
    doc = pymupdf.open()
    for cells in pages:
        page = doc.new_page(width=612, height=800)
        page.insert_text((40, 20), "x", fontsize=7)                 # only there to register the font "helv"
        esc = [(x, y, t.replace("(", r"\(").replace(")", r"\)")) for x, y, t in cells]
        body = " ".join(f"1 0 0 1 {x} {y} Tm ({t}) Tj" for x, y, t in esc)
        doc.update_stream(page.get_contents()[0], f"BT /helv 7 Tf {body} ET".encode())
    doc.save(path)
    doc.close()


# ============================================================================ step0a: FAA OPSNET PDFs
OPS_COLS = ["itin_air_carrier", "itin_air_taxi", "itin_ga", "itin_military", "itin_total", "total_ops"]
OPS_HEAD = ["Carrier", "Taxi", "Aviation", "Military", "Total", "Operations"]
OPS_DAY = {"HND": (0, 47, 122, 1), "LAS": (980, 367, 107, 16), "PBI": (148, 112, 153, 3), "TEB": (1, 228, 221, 1),
           "VGT": (0, 43, 152, 4), "NATIONAL": (41700, 18700, 38900, 3300)}      # a typical day


def _ops_day(place, k):
    """The six numbers of day number k (a little different every day)."""
    v = [n + (k * (i + 3)) % 17 for i, n in enumerate(OPS_DAY[place])]
    return v + [sum(v), sum(v) + 40]


def _total(rows):
    return [sum(v[i] for _, v in rows if v[i] is not None) for i in range(6)]


def _ops_pdf(path, rows):
    """rows = [(label words, six numbers)]; None = blank cell. The header is repeated on every page, as in the report."""
    pages = []
    for i in range(0, len(rows), 68):
        cells = [(200 + 60 * k, 750, word) for k, word in enumerate(OPS_HEAD)]
        for j, (label, values) in enumerate(rows[i:i + 68]):
            cells += [(40 + 45 * k, 730 - 10 * j, word) for k, word in enumerate(label)]
            cells += [(200 + 60 * k, 730 - 10 * j, f"{v:,}") for k, v in enumerate(values) if v is not None]
        pages.append(cells)
    _pdf(path, pages)


def _run_step0a(monkeypatch, out, start, end, drop=(), change=None):
    """Write both PDFs for start..end and run the real step0a. `drop` = (place, date) rows the FAA does not have.
    The reports' own totals are the sums of the rows they print, as in the real files. `change(report, rows)` may damage
    the printed rows of the "facility" or "national" report afterwards. Returns (monthly table, the facility rows)."""
    import src.step0a_opsnet as A
    days = list(pd.date_range(start, end))
    table = {p: [((p, f"{d:%m/%d/%Y}"), _ops_day(p, k)) for k, d in enumerate(days) if (p, f"{d:%Y-%m-%d}") not in drop]
             for p in OPS_DAY}
    fac = [r for p in A.FACILITIES for r in table[p]]
    totals = [(("Sub-Total", "for", p), _total(table[p])) for p in A.FACILITIES] + [(("Total:",), _total(fac))]
    natl = [(lab[1:], v) for lab, v in table["NATIONAL"]]
    out.mkdir(parents=True, exist_ok=True)
    for report, rows in {"facility": fac + totals, "national": natl + [(("Total:",), _total(natl))]}.items():
        _ops_pdf(out / f"{report}.pdf", change(report, rows) if change else rows)
    for name, value in {"DATA": out, "OPSNET_FACILITY_PDF": out / "facility.pdf", "OPSNET_NATIONAL_PDF": out / "national.pdf",
                        "VALIDATION_LOG": out / "log.txt"}.items():
        monkeypatch.setattr(A, name, value)
    A.main()
    return pd.read_csv(out / "opsnet_monthly.csv").set_index("month"), fac


def _private(rows, places, month):
    mm, yy = month[5:], month[:4]
    return sum(v[1] + v[2] for lab, v in rows if lab[0] in places and lab[1][:2] == mm and lab[1][-4:] == yy)


def test_db1_a_missing_henderson_day_does_not_blank_the_national_control(tmp_path, monkeypatch):
    m, fac = _run_step0a(monkeypatch, tmp_path, "2024-06-01", "2024-08-31",
                         drop={("HND", "2024-07-20"), ("NATIONAL", "2024-08-15")}
                         | {("HND", f"2024-06-{d:02d}") for d in range(1, 31)})
    vegas = {mon: _private(fac, ("LAS", "HND", "VGT"), mon) for mon in m.index}
    # July: one Henderson day missing -> no Las Vegas number, but the national control is there
    assert np.isnan(m.loc["2024-07", "vegas_private"])
    assert m.loc["2024-07", "natl_ex_vegas_private"] == m.loc["2024-07", "natl_private"] - vegas["2024-07"]
    # June: no Henderson row at all -> the same rule
    assert np.isnan(m.loc["2024-06", "vegas_private"])
    assert m.loc["2024-06", "natl_ex_vegas_private"] == m.loc["2024-06", "natl_private"] - vegas["2024-06"]
    # August: Las Vegas complete, the NATIONAL report misses a day -> the control must stay blank
    assert m.loc["2024-08", "vegas_private"] == vegas["2024-08"]
    assert np.isnan(m.loc["2024-08", "natl_ex_vegas_private"])


def test_db1_sleeve_b_uses_the_newest_published_national_control(tmp_path, monkeypatch):
    """The whole chain: FAA PDFs -> step0a -> step0h -> the national control Sleeve B trades on (rule D47)."""
    import src.step0h_build_model_data as H
    from src.lib import sleeves
    _run_step0a(monkeypatch, tmp_path, "2023-04-01", "2024-07-31", drop={("HND", "2024-06-08"), ("HND", "2024-06-20")})
    months = pd.period_range("2015-01", "2026-08", freq="M")
    n = np.arange(len(months))
    pd.DataFrame({"month": months, "bizjet_ops": 7000 + n, "longrange_ops": 1000 + n % 7, "lr_share": 0.15,
                  "lr_share_chg": 0.0, "foreign_arrivals_total": 100, "foreign_bizjet_arrivals": 50,
                  "foreign_longrange_arrivals": 20}).to_csv(tmp_path / "tfmsc_vegas_monthly.csv", index=False)
    pd.DataFrame({c: 1000.0 + n for c in ["bacc_handle", "bacc_win", "bacc_hold", "slot_handle", "slot_win",
                                          "nonbacc_table_handle", "strip_total_win"]}
                 ).assign(month=months).to_csv(tmp_path / "strip_gaming_monthly.csv", index=False)
    nxt = (months + 1).to_timestamp()
    pd.DataFrame({"data_month": months, "opsnet_public": nxt + pd.Timedelta(days=21), "tfmsc_live_public": nxt,
                  "tfmsc_conservative_public": nxt + pd.Timedelta(days=30), "ngcb_public": nxt + pd.Timedelta(days=28),
                  "ngcb_flagged": 0}).to_csv(tmp_path / "release_calendar.csv", index=False)
    monkeypatch.setattr(H, "DATA", tmp_path)
    H.main()
    md = sleeves.load_model_data(tmp_path / "model_data.csv")
    signal, control_month = sleeves.b_signal_public_control(md, "tfmsc_live_public", "09:30", "base")
    # decided at the start of August 2024, when June's national report was already out
    assert control_month["2024-07"] == "2024-06"
    row = md.set_index("month").loc["2024-06"]
    assert np.isnan(row["excess_natl"])                       # Sleeve A still has no June signal: Las Vegas is incomplete
    assert signal["2024-07"] == pytest.approx(md.set_index("month").loc["2024-07", "longrange_yoy"] - row["natl_control_yoy"])


def test_db11_blank_and_repeated_rows_are_not_reported_days(tmp_path, monkeypatch):
    """A report whose own totals agree with its rows, but three LAS days have empty private-flight cells and one
    national day is printed twice while another is missing: neither month may pass as complete."""
    import src.step0a_opsnet as A
    blank = {f"2024-07-{d}" for d in (10, 11, 12)}
    real_day = _ops_day
    first = pd.Timestamp("2024-07-01")

    def day(place, k):
        v = real_day(place, k)
        if place == "LAS" and f"{first + pd.Timedelta(days=k):%Y-%m-%d}" in blank:
            v[1] = v[2] = None
        return v
    monkeypatch.setitem(globals(), "_ops_day", day)
    real_national = A.parse_national_pdf

    def repeated(path):
        rows, total, page_of = real_national(path)
        gone = next(r for r in rows if r["date"] == dt.date(2024, 7, 25))
        twin = next(r for r in rows if r["date"] == dt.date(2024, 7, 24))
        total = {c: total[c] - gone[c] + twin[c] for c in total}
        return [dict(twin) if r is gone else r for r in rows], total, {d: p for d, p in page_of.items() if d != gone["date"]}
    monkeypatch.setattr(A, "parse_national_pdf", repeated)
    m, _ = _run_step0a(monkeypatch, tmp_path, "2024-07-01", "2024-07-31")
    assert m.loc["2024-07", "LAS_days_reported"] == 28 and m.loc["2024-07", "HND_days_reported"] == 31
    assert np.isnan(m.loc["2024-07", "vegas_private"])
    assert m.loc["2024-07", "natl_days_reported"] == 30
    assert np.isnan(m.loc["2024-07", "natl_ex_vegas_private"])


@pytest.mark.parametrize("report, label, damage, named", [
    ("facility", ("LAS", "07/20/2024"), "row lost", "LAS sub-total, FACILITY PDF grand total"),
    ("facility", ("LAS", "07/20/2024"), "cells blank", "LAS sub-total, FACILITY PDF grand total"),
    ("facility", ("Total:",), "row lost", "FACILITY PDF grand total"),
    ("national", ("07/20/2024",), "row lost", "NATIONAL PDF grand total")])
def test_db11_rows_that_miss_the_reports_own_totals_stop_the_build(tmp_path, monkeypatch, report, label, damage, named):
    def change(name, rows):
        if name != report:
            return rows
        i = next(k for k, r in enumerate(rows) if r[0] == label)
        v = rows[i][1]
        return rows[:i] + ([(label, [v[0], None, None] + v[3:])] if damage == "cells blank" else []) + rows[i + 1:]
    with pytest.raises(ValueError, match=re.escape(f"({named})")):
        _run_step0a(monkeypatch, tmp_path, "2024-07-01", "2024-07-31", change=change)
    assert not list(tmp_path.glob("*.csv"))


# ============================================================================ wording: FAA counts
def test_db2_the_revision_risk_of_the_faa_counts_is_not_called_small():
    import src.step0_checkpoint as K
    import src.step0h_build_model_data as H
    doc = " ".join(H.__doc__.split())
    assert "never measured" in doc and "2019-01" in doc and "2024-07" in doc
    for text in (H.__doc__, Path(K.__file__).read_text(encoding="utf-8")):
        assert "small look-ahead risk" not in text and "a small look-ahead" not in text


# ============================================================================ step0c + step0k: FAA TFMSC report
def _tfmsc_html(rows, total_off_by=0):
    """The report as the FAA site exports it. rows = [(airport, date, operations)], one long-range jet type."""
    out = ["<html><body><table><thead><tr><td>x</td></tr></thead><tbody>"]
    for i, (airport, day, ops) in enumerate(rows, 1):
        cells = [f" {airport} - Las Vegas", f"{day:%m/%d/%Y}", "Domestic", "Heavy", "GLF5 - Gulfstream V/G500/G550", ops, 0, ops, 0, 0, 0, 0]
        out.append(f"<tr><td align=right>{i}</td>" + "".join(f"<td><span >{c}</span></td>" for c in cells) + "</tr>")
        if i == len(rows) or rows[i][0] != airport:
            n = sum(r[2] for r in rows if r[0] == airport)
            out.append(f'<tr><td class="table_subtotal_lead" colspan=5>Sub-Total for {airport} - Las Vegas</td>'
                       + "".join(f'<td class="table_subtotal">{v}</td>' for v in (n, 0, n, 0, 0, 0, 0)) + "</tr>")
    n = sum(r[2] for r in rows) + total_off_by
    out.append('<tr><td class="table_footer_lead">Total</td>'
               + "".join(f'<td class="table_footer">{v}</td>' for v in (n, 0, n, 0, 0, 0, 0)) + "</tr>")
    return "\n".join(out) + "</tbody></table></body></html>"


def _run_tfmsc(monkeypatch, builder, folder, html):
    folder.mkdir()
    (folder / "report.xls").write_text(html, encoding="latin-1")
    if builder == "step0c":
        import src.step0c_tfmsc as C
        monkeypatch.setattr(C, "DATA", folder)
        monkeypatch.setattr(C, "TFMSC_VEGAS_HTML", folder / "report.xls")
        monkeypatch.setattr(C, "spot_check_pdf", lambda n: (0, 0, []))
        C.main()
        return pd.read_csv(folder / "tfmsc_vegas_monthly.csv").set_index("month").longrange_ops.to_dict()
    import src.step0k_tfmsc_daily as K
    for name, file in {"TFMSC_VEGAS_HTML": "report.xls", "TYPE_CLASS_MAP_CSV": "map.csv", "RECONCILE_CSV": "reconcile.csv",
                       "OUT_PARQUET": "daily.parquet", "AIRCRAFT_CLASSES_CSV": "none.csv"}.items():
        monkeypatch.setattr(K, name, folder / file)
    with open(folder / "log.txt", "w") as log:
        K.main(log)
    daily = pd.read_parquet(folder / "daily.parquet")
    return (daily.arrivals + daily.departures).groupby(daily.date.dt.strftime("%Y-%m")).sum().to_dict()


JULY = [(a, d, n) for a, n in (("HND", 9), ("LAS", 30), ("VGT", 2)) for d in pd.date_range("2024-07-01", "2024-07-31")]


@pytest.mark.parametrize("builder", ["step0c", "step0k"])
def test_db10_a_truncated_tfmsc_download_stops_the_build(tmp_path, monkeypatch, builder):
    good = _tfmsc_html(JULY)
    assert _run_tfmsc(monkeypatch, builder, tmp_path / "good", good) == {"2024-07": 31 * 41}
    cut = good[:good.index("07/20/2024", good.index("VGT"))]                       # the download broke off inside the last airport
    for name, html in {"cut": cut, "wrong_total": _tfmsc_html(JULY, total_off_by=5)}.items():
        with pytest.raises(ValueError, match="grand Total"):
            _run_tfmsc(monkeypatch, builder, tmp_path / name, html)
        assert not [f for f in (tmp_path / name).iterdir() if f.suffix in (".csv", ".parquet")]


def test_db10_missing_days_at_one_airport_are_reported(tmp_path, monkeypatch, capsys):
    gone = {("HND", 11), ("HND", 12), ("VGT", 5)}               # two Henderson days, and a normal quiet day at North Las Vegas
    rows = [r for r in JULY if (r[0], r[1].day) not in gone]
    assert _run_tfmsc(monkeypatch, "step0c", tmp_path / "hole", _tfmsc_html(rows)) == {"2024-07": 31 * 41 - 2 * 9 - 2}
    warnings = [line for line in capsys.readouterr().out.splitlines() if "WARNING" in line]
    assert len(warnings) == 1 and "HND" in warnings[0] and "{'2024-07': [11, 12]}" in warnings[0]


# ============================================================================ step0e: NGCB release dates
RELEASED = {"2024-08": "2024-09-27", "2024-09": "2024-10-31", "2024-10": "2024-12-04", "2024-11": "2025-01-09"}   # the real days


def _press_release(month, path, month_line=None):
    day = pd.Timestamp(RELEASED[month])
    lines = ["NEVADA GAMING CONTROL BOARD", f"Release:   {day:%B} {day.day}, {day.year}", month_line or f"{pd.Timestamp(month):%B %Y}",
             "Nevada Gaming Revenues and Collections", "LV Strip", "709,123,456", "Downtown"]
    _pdf(path, [[(60, 740 - 16 * i, line) for i, line in enumerate(lines)]])


def _archive_page(months, served=None):
    """NGCB's list of press releases. served = {month: the month whose PDF its link really leads to}."""
    rows = "".join(f"<tr><td>{out:%b %Y}</td><td><a href='/files/{(served or {}).get(m, m)}.pdf'>ARR</a></td><td>{out:%b}</td></tr>"
                   for m in months for out in [pd.Timestamp(m) + pd.offsets.MonthBegin(1)])
    return f"<html><body><table><caption>2024 Abbreviated Revenue Release</caption><tbody>{rows}</tbody></table></body></html>"


def _setup_step0e(monkeypatch, tmp_path, page_on_disk, page_on_server=None):
    """Point step0e at tmp_path and at a fake NGCB site that has every press release. Returns (module, requested urls)."""
    import src.step0e_release_dates as E
    pdfs = tmp_path / "pdfs"
    pdfs.mkdir()
    (tmp_path / "press.html").write_text("<html></html>")
    (tmp_path / "arr.html").write_text(page_on_disk)
    site = {E.ARR_ARCHIVE_URL: (page_on_server or page_on_disk).encode()}
    for m in RELEASED:
        _press_release(m, tmp_path / "x.pdf")
        site[f"{E.BASE_URL}/files/{m}.pdf"] = (tmp_path / "x.pdf").read_bytes()
    asked = []

    class Answer:
        def __init__(self, url):
            asked.append(url)
            self.content = site[url]

        def raise_for_status(self):
            pass
    for name, value in {"DATA": tmp_path, "PDF_DIR": pdfs, "ARR_ARCHIVE_HTML": tmp_path / "arr.html",
                        "PRESS_LIST_HTML": tmp_path / "press.html", "FIRST_DATA_MONTH": min(RELEASED),
                        "LAST_DATA_MONTH": max(RELEASED), "run_validation": lambda dates: None}.items():  # it prints fixed 2026 months
        monkeypatch.setattr(E, name, value)
    monkeypatch.setattr(E.requests, "get", lambda url, **kw: Answer(url))
    monkeypatch.setattr(E.time, "sleep", lambda s: None)
    return E, asked


def test_db4_an_old_archive_page_is_downloaded_again_when_a_month_is_missing(tmp_path, monkeypatch):
    E, asked = _setup_step0e(monkeypatch, tmp_path, _archive_page(["2024-08", "2024-09"]), _archive_page(RELEASED))
    E.main()
    dates = pd.read_csv(tmp_path / "ngcb_release_dates.csv").set_index("data_month")
    assert dates.release_date.to_dict() == RELEASED and (dates.flagged == 0).all()
    calendar = pd.read_csv(tmp_path / "release_calendar.csv").set_index("data_month")
    assert calendar.ngcb_public.to_dict() == {**RELEASED, "2024-11": "2025-01-10"}          # NYSE was closed on 2025-01-09
    asked.clear()
    E.main()                                                                                # all there: no request at all
    assert asked == []


def test_db4_a_month_without_a_release_date_stops_the_build(tmp_path, monkeypatch):
    E, asked = _setup_step0e(monkeypatch, tmp_path, _archive_page([m for m in RELEASED if m != "2024-11"]))
    with pytest.raises(RuntimeError, match="2024-11"):
        E.main()
    assert asked[0] == E.ARR_ARCHIVE_URL                                                    # it did look for a newer page first
    assert not list(tmp_path.glob("*.csv"))


def test_db5_the_press_release_of_another_month_is_not_a_date(tmp_path, monkeypatch):
    E, _ = _setup_step0e(monkeypatch, tmp_path, _archive_page(RELEASED, served={"2024-09": "2024-08"}))
    with pytest.raises(RuntimeError, match="2024-09 .*'August 2024' release"):
        E.main()
    assert not list(tmp_path.glob("*.csv"))


def test_db5_a_press_release_must_name_its_month(tmp_path, monkeypatch):
    """The month stands in a longer line, or there is none: another month's date must not pass as a sure one."""
    E, _ = _setup_step0e(monkeypatch, tmp_path, _archive_page(RELEASED))
    saved = tmp_path / "pdfs" / "2024-09.pdf"
    for month_line, named in (("Data month: August 2024", "August 2024"), ("Monthly report", "unknown month")):
        _press_release("2024-08", saved, month_line)
        with pytest.raises(RuntimeError, match=f"2024-09 .*'{named}' release"):
            E.main()
        assert not list(tmp_path.glob("*.csv"))
    _press_release("2024-09", saved, "After August 2024, data month: September 2024")       # the right one still counts
    E.main()
    assert pd.read_csv(tmp_path / "ngcb_release_dates.csv").set_index("data_month").release_date.to_dict() == RELEASED


def test_db3_a_reissued_strip_report_is_found_by_the_first_press_release(tmp_path, monkeypatch, capsys):
    E, _ = _setup_step0e(monkeypatch, tmp_path, _archive_page(RELEASED))
    strip = pd.DataFrame({"month": list(RELEASED), "strip_total_win": 709123.0})            # $ thousands, rounded as in the report
    strip.loc[1, "strip_total_win"] = 702200.0                                              # NGCB put a corrected report on its site
    strip.to_csv(tmp_path / "strip_gaming_monthly.csv", index=False)
    with pytest.raises(ValueError, match="2024-09: report 702,200, press release 709,123.456"):
        E.main()
    strip.loc[1, "strip_total_win"] = 709123.456                                            # the first-published figure was entered by hand
    strip.to_csv(tmp_path / "strip_gaming_monthly.csv", index=False)
    E.main()
    assert "4 months equal, 0 different" in capsys.readouterr().out


def test_db3_the_strip_check_never_reads_the_press_release_of_another_month(tmp_path, monkeypatch, capsys):
    """NGCB's September link leads to the August release, so a person entered the date by hand. September's total must
    not be compared with August's: the error text would tell that person to enter August's number."""
    E, _ = _setup_step0e(monkeypatch, tmp_path, _archive_page(RELEASED, served={"2024-09": "2024-08"}))
    monkeypatch.setitem(E.MANUAL_OVERRIDES, "2024-09", {"release_date": RELEASED["2024-09"], "source": "news", "confidence": "medium"})
    pd.DataFrame({"month": list(RELEASED), "strip_total_win": [709123.0, 655222.0, 709123.0, 709123.0]}
                 ).to_csv(tmp_path / "strip_gaming_monthly.csv", index=False)
    E.main()
    assert pd.read_csv(tmp_path / "ngcb_release_dates.csv").set_index("data_month").release_date.to_dict() == RELEASED
    said = [line for line in capsys.readouterr().out.splitlines() if line.startswith("Strip total win")]
    assert len(said) == 1 and "3 months equal, 0 different" in said[0] and "['2024-09']" in said[0]


# ============================================================================ step0d: NGCB Strip report
def test_db14_a_loss_in_parentheses_is_negative_in_the_old_layout():
    import src.step0d_strip_gaming as D
    row = "{:<22}|{:>5}{:>8}{:>12}{:>9}{:>9} | 0 0 0 0 0 | 0 0 0 0 0"
    text = "\n".join([row.format("BACCARAT", 20, 300, "91,498", "5.12", "14.21"),
                      row.format("MINI-BACCARAT", 15, 60, "(5,365)", "-2.00", "(6.64)")])
    baccarat, mini = D._parse_old(text)[:2]
    assert baccarat == [20, 300, 91498, 5.12, 14.21]
    assert mini == [15, 60, -5365, -2.00, -6.64]


def test_db14_two_report_links_for_one_month_give_a_warning(monkeypatch, capsys):
    import src.step0d_strip_gaming as D

    class Page:
        text = ("<a href='/siteassets/x/2024jun-gri.pdf'>June</a> <a href='/siteassets/x/2024jul-gri.pdf'>July</a>"
                "<a href='/siteassets/x/july-2024-monthly-revenue-report.pdf'>July</a>")

        def raise_for_status(self):
            pass
    monkeypatch.setattr(D.requests, "get", lambda url, **kw: Page())
    assert set(D.discover_report_urls()) == {(2024, 6), (2024, 7)}
    warnings = [line for line in capsys.readouterr().out.splitlines() if "WARNING" in line]
    assert len(warnings) == 1 and "2024-07" in warnings[0]
    assert "2024jul-gri.pdf" in warnings[0] and "july-2024-monthly-revenue-report.pdf" in warnings[0]


# ============================================================================ step0f: Yahoo prices
def test_db12_a_failed_download_of_a_traded_stock_keeps_the_old_price_files(tmp_path, monkeypatch):
    import src.step0f_market_data as F
    down = {"LVS"}

    class Ticker:
        def __init__(self, ticker):
            self.ticker = ticker

        def history(self, **kw):
            if self.ticker in down:
                raise ConnectionError("rate limited")
            days = pd.bdate_range("2024-01-02", periods=3, tz="America/New_York", name="Date")
            return pd.DataFrame({"Open": 10.0, "High": 10.0, "Low": 10.0, "Close": 10.0, "Adj Close": 10.0, "Volume": 1000.0,
                                 "Dividends": 0.0, "Stock Splits": 0.0}, index=days)
    monkeypatch.setattr(F, "DATA", tmp_path)
    monkeypatch.setattr(F.yf, "Ticker", Ticker)
    monkeypatch.setattr(F.time, "sleep", lambda s: None)
    F.build_ohlcv()                                                     # LVS is not traded by a sleeve: reported, not fatal
    before = {f.name: f.read_bytes() for f in tmp_path.iterdir()}
    assert set(pd.read_csv(tmp_path / "ohlcv_daily.csv").ticker) == set(F.ALL_TICKERS) - {"LVS"}
    for ticker in ("MGM", "WYNN", "RRR", "BYD", "SPY"):
        down.clear()
        down.add(ticker)
        with pytest.raises(RuntimeError, match=ticker):
            F.build_ohlcv()
        assert {f.name: f.read_bytes() for f in tmp_path.iterdir()} == before


# ============================================================================ step0g: Databento
class _PaidClient:
    """Stand-in for the Databento client: one bar at 10:00 New York time per symbol and NYSE session. The feed has no
    bars at all on 2025-12-31 and 2026-03-30, the last sessions of the first two purchases."""

    def __init__(self, price=0.01):
        import pandas_market_calendars as mcal
        self.metadata = self.timeseries = self
        self.price, self.paid = price, []
        self.sessions = mcal.get_calendar("NYSE").valid_days("2025-12-01", "2026-05-29").tz_localize(None).drop(["2025-12-31", "2026-03-30"])

    def get_cost(self, **req):
        return self.price

    def get_range(self, **req):
        self.paid.append((req["schema"], str(pd.Timestamp(req["start"]).date()), str(pd.Timestamp(req["end"]).date())))
        ts = (self.sessions + pd.Timedelta(hours=10)).tz_localize("America/New_York").tz_convert("UTC")
        ts = ts[(ts >= pd.Timestamp(req["start"], tz="UTC")) & (ts < pd.Timestamp(req["end"], tz="UTC"))]
        bars = pd.concat([pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 5, "symbol": s},
                                       index=pd.DatetimeIndex(ts, name="ts_event")) for s in req["symbols"]])

        class Store:
            def to_df(self, price_type, tz):
                return bars.tz_convert(tz)
        return Store()


@pytest.fixture
def step0g(tmp_path, monkeypatch):
    """A private copy of src/step0g_databento.py that writes to tmp_path; the `databento` package is not needed."""
    monkeypatch.setitem(sys.modules, "databento", types.ModuleType("databento"))
    spec = importlib.util.spec_from_file_location("step0g_for_test", Path(__file__).resolve().parents[1] / "src/step0g_databento.py")
    G = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(G)
    raw = tmp_path / "raw" / "databento"
    raw.mkdir(parents=True)
    for name, value in {"RAW_DB": raw, "DATA": tmp_path, "SPEND_LOG": raw / "spend_log.csv", "_spent": 0.0, "DB_SYMBOLS": ["MGM", "WYNN"],
                        "DB_START": "2025-12-01", "DB_END": "2026-03-31", "pull_czr_pre_merger_eri": lambda client: {}}.items():
        monkeypatch.setattr(G, name, value)
    return G


def test_db13_a_later_end_date_buys_only_the_new_days(step0g, monkeypatch):
    client = _PaidClient()

    def buy(end):
        """Run the download up to `end` (exclusive) and return the paid date ranges, the same for both bar sizes."""
        monkeypatch.setattr(step0g, "DB_END", end)
        client.paid.clear()
        step0g.pull_ohlcv(client)
        ranges = {schema: [r[1:] for r in client.paid if r[0] == schema] for schema in step0g.SCHEMAS}
        assert ranges["ohlcv-1h"] == ranges["ohlcv-1m"]
        for schema in step0g.SCHEMAS:                                   # every session once, none missing
            bars = pd.read_parquet(step0g.RAW_DB / schema / "WYNN.parquet")
            assert list(bars.ts.dt.date) == [d.date() for d in client.sessions if d < pd.Timestamp(end)] and bars.rth.all()
        return ranges["ohlcv-1m"]
    assert buy("2026-03-31") == [("2025-12-01", "2026-01-01"), ("2026-01-01", "2026-03-31")]
    assert buy("2026-03-31") == []                                      # nothing is paid twice, also for days without bars
    assert buy("2026-05-01") == [("2026-03-31", "2026-05-01")]
    for f in step0g.RAW_DB.glob("*/_chunks/2026.parquet"):              # a file from before this repair has no note about its end
        old = pd.read_parquet(f)
        old.attrs = {}
        old.to_parquet(f, index=False)
    assert buy("2026-05-01") == []
    assert buy("2026-05-05") == [("2026-05-01", "2026-05-05")]
    assert len(pd.read_csv(step0g.SPEND_LOG)) == 8
    for f in step0g.RAW_DB.glob("*/_chunks/2026.parquet"):              # an empty old file: nothing was delivered, ask again
        old.iloc[:0].to_parquet(f, index=False)
    assert buy("2026-05-05") == [("2026-01-01", "2026-05-05")]


def test_db13_measured_half_spreads_survive_an_empty_budget(step0g, monkeypatch):
    measured = "symbol,half_spread_bps,n_days,days_used\nMGM,1.26,20,2024-01-02\nWYNN,1.59,20,2024-01-02\n"
    (step0g.DATA / "half_spread.csv").write_text(measured)
    monkeypatch.setattr(step0g, "_spent", 7.95)                         # the job may spend 8 dollars
    client = _PaidClient(price=1.0)
    assert step0g.half_spread(client).set_index("symbol").half_spread_bps.to_dict() == {"MGM": 1.26, "WYNN": 1.59}
    assert (step0g.DATA / "half_spread.csv").read_text() == measured and client.paid == []
    (step0g.DATA / "half_spread.csv").unlink()                          # no measurement at all: the 3 bp default, as before
    assert step0g.half_spread(client).days_used.str.startswith("DEFAULT_3BPS").all()


# ============================================================================ step0s_alfred + step0u: factor library
def _fake_alfred(monkeypatch, tmp_path, broken=()):
    """The scan with a fake ALFRED (two months per series; no answer for the series in `broken`). Returns (module, output, asked)."""
    import src.step0s_alfred_first_release as A
    out = tmp_path / "factors" / "alfred_first_release.csv"
    asked = []

    def fetch(code, chunk):
        asked.append(code)
        if code in broken:
            raise RuntimeError("ALFRED request failed")
        obs = pd.date_range("2015-01-01", periods=2, freq="MS")         # each month appears 45 days after its first day
        return pd.DataFrame({d: [1.0 if d >= o + pd.Timedelta(days=45) else np.nan for o in obs] for d in chunk}, index=obs)
    for name, value in {"OUT": out, "RAW": tmp_path, "SCAN_START": "2015-02-01", "SCAN_END": "2015-04-30", "fetch_chunk": fetch}.items():
        monkeypatch.setattr(A, name, value)
    monkeypatch.setattr(sys, "argv", ["step0s"])
    out.parent.mkdir()
    return A, out, asked


def test_db7_the_first_release_scan_needs_only_this_repository(tmp_path, monkeypatch):
    broken = {"PCE"}
    A, out, asked = _fake_alfred(monkeypatch, tmp_path, broken)
    out.write_text("the file of an earlier complete scan")
    with pytest.raises(RuntimeError):
        A.main()
    assert out.read_text() == "the file of an earlier complete scan"    # a broken scan never replaces a complete file
    broken.clear()
    asked.clear()
    A.main()
    assert "CPIAUCSL" not in asked and "PCE" in asked                   # it went on where it had stopped
    fr = pd.read_csv(out, parse_dates=["date", "first_release"])
    assert set(fr.series_code) == {*A.SERIES, "DSPIC96", "PSAVERT", "UNRATE", "UMCSENT"} and len(fr) == 22
    assert (fr.first_release - fr.date == pd.Timedelta(days=45)).all()
    assert [f.name for f in out.parent.iterdir()] == [out.name]
    for code in ("DSPIC96", "PSAVERT", "UNRATE", "UMCSENT"):            # with the older scans on disk these four are copied
        pd.DataFrame({"series_code": [code], "date": ["2015-01-01"], "first_release": ["2015-02-10"]}).to_csv(
            tmp_path / f"tester2_alfred_first_release_{code}.csv", index=False)
    for option, scanned in ((["--copy-only"], set()), ([], set(A.SERIES))):
        monkeypatch.setattr(sys, "argv", ["step0s", *option])
        asked.clear()
        A.main()
        fr = pd.read_csv(out)
        assert set(asked) == scanned and len(fr) == 18 and (fr.first_release[~fr.series_code.isin(A.SERIES)] == "2015-02-10").all()


def test_db7_a_scan_killed_while_writing_is_finished_by_the_next_run(tmp_path, monkeypatch):
    A, out, asked = _fake_alfred(monkeypatch, tmp_path)
    write_csv, n = pd.DataFrame.to_csv, []

    def killed(self, path=None, **kw):
        n.append(path)
        if len(n) != 3:
            return write_csv(self, path, **kw)
        whole = write_csv(self, **kw).splitlines(True)
        Path(path).write_text("".join(whole[:-1]))                      # the last month of the third series does not reach the disk
        raise KeyboardInterrupt
    monkeypatch.setattr(pd.DataFrame, "to_csv", killed)
    with pytest.raises(KeyboardInterrupt):
        A.main()
    asked.clear()
    A.main()
    fr = pd.read_csv(out)
    assert set(fr.groupby("series_code").size()) == {2} and fr.series_code.nunique() == 11      # no month is lost
    assert set(asked) == {*A.SERIES[2:], "DSPIC96", "PSAVERT", "UNRATE", "UMCSENT"}             # the two finished series are kept


def test_db7_the_factor_library_stops_without_the_first_release_file(tmp_path, monkeypatch):
    import src.step0u_factor_library as U
    pd.DataFrame({"month": ["2024-01"], "unemployment": [3.7]}).to_csv(tmp_path / "market_macro_monthly.csv", index=False)
    monkeypatch.setattr(U, "DATA", tmp_path)
    monkeypatch.setattr(U, "FACTORS_DIR", tmp_path)
    monkeypatch.setattr(U, "_FR_CACHE", {})
    monkeypatch.setattr(U, "CATALOG_ROWS", [])
    with pytest.raises(FileNotFoundError, match="src.step0s_alfred_first_release"):
        U.load_market()
    (tmp_path / "alfred_first_release.csv").write_text("series_code,date,first_release\nUNRATE,2024-01-01,2024-04-15\n")
    assert U.load_market().loc["2024-01-31", "mkt_unemployment__public"] == pd.Timestamp("2024-04-15")


def test_db8_the_catalog_says_which_values_may_have_been_revised(tmp_path, monkeypatch):
    import src.step0u_factor_library as U
    monkeypatch.setattr(U, "FACTORS_DIR", tmp_path)
    monkeypatch.setattr(U, "CATALOG_ROWS", [])
    pd.DataFrame({"month": ["2024-01"], "visitor_volume": [3.4e6], "public_date": ["2024-02-29"],
                  "public_date_is_rule_based": [True]}).to_csv(tmp_path / "lvcva_monthly.csv", index=False)
    pd.DataFrame({"series": ["retail_sales", "tsa_checkpoint_travelers", "HLT"], "month_end": "2024-01-31", "value": 1.0,
                  "monthly_return_pct": 1.0, "yoy_pct": 1.0, "public_date": "2024-02-15", "release_lag_is_rule": True}
                 ).to_csv(tmp_path / "extra_monthly.csv", index=False)
    U.load_lvcva()
    U.load_extras()
    noted = {r["factor"]: "today's vintage, revisions not tracked" in r["description"] for r in U.CATALOG_ROWS}
    assert noted.pop("lvcva_visitor_volume") and len(noted) == 9
    assert all(flag == (not factor.startswith("extra_HLT")) for factor, flag in noted.items())     # a Yahoo price is not revised
