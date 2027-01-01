"""The one test of the book from the first refusal to the verdict, with a made-up topic, made-up returns and a made-up repository in a temporary folder."""
import json
import os
import signal
import subprocess
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd
import pytest

from src.cme import alpha, alpha_book as book, alpha_lab as lab, engine, holdout

DAYS = pd.bdate_range("2008-01-02", "2025-09-22", name="date")
TOPIC = '''
import json, os, time
from pathlib import Path
import numpy as np
import pandas as pd
from src.cme import alpha_lab as lab
HERE = Path(__file__).parent
CANDIDATES = {}
def mode():
    return json.loads((HERE / "mode.json").read_text())
def missing(end):
    return [] if (HERE / f"rows_{end}").is_file() else [f"rows_{end}"]
def fetch_until(end):
    lab.guard(end)
    (HERE / f"rows_{end}").touch()
def run(end="2018-12-31"):
    lab.guard(end)
    m = mode()
    lab.price_ends.update({"GONE": min(pd.Timestamp("2020-05-04"), pd.Timestamp(end)), "LONG AGO": pd.Timestamp("2012-05-04"), "HERE": pd.Timestamp(end)})     # as lab.yahoo() notes them
    x = pd.read_csv(HERE / "rows.csv", index_col=0, parse_dates=True)
    if end > "2018-12-31":
        (HERE / "pid").write_text(str(os.getpid()))
        time.sleep(m.get("wait", 0))
        if m.get("crash"):
            raise RuntimeError("no memory left")
        if m.get("peek"):
            x.iloc[100, 0] *= 1.0001
        if m.get("new day"):
            x.loc[pd.Timestamp("2015-01-03")] = 0.01
            x = x.sort_index()
    if m.get("deaf"):
        return x
    x = x.loc[:min(end, m.get("cut", end))]
    x = x.assign(sleeper=x["sleeper"].where(x.index < m.get("asleep from", "9999"), 0.0), winter=x["winter"].where((x.index.month == 1) & (x.index < m.get("no winter from", "9999")), 0.0))
    if end >= m.get("deaf neighbour", "9999"):
        x = x.join(pd.read_csv(HERE / "rows.csv", index_col=0, parse_dates=True)["steady"].rename("other"), how="outer")
    return x
'''


@pytest.fixture
def stage(monkeypatch, tmp_path):
    """-> a function that sets the mode of the topic."""
    repo, folder = tmp_path / "repo", tmp_path / "topics"
    (repo / "src/cme").mkdir(parents=True), folder.mkdir()
    (repo / "src/cme/rule.py").write_text("x = 1\n")
    git = lambda *a: subprocess.run(["git", "-c", "user.name=x", "-c", "user.email=x@x", *a], cwd=repo, check=True, capture_output=True)      # noqa: E731
    git("init", "-q"), git("add", "."), git("commit", "-q", "-m", "one")
    rng = np.random.default_rng(1)
    pd.DataFrame(rng.normal(0.0005, 0.006, (len(DAYS), 3)), DAYS, ["steady", "sleeper", "winter"]).to_csv(folder / "rows.csv")
    (folder / "madeup_rows.py").write_text(TOPIC)
    base = pd.DataFrame(rng.normal(0, 0.006, (len(DAYS), 2)), DAYS, ["stocks", "bonds"])
    for k, v in {"CME_HOLDOUT": None, "CME_BOOK": None, "CME_ENGINE": None, "CME_OFFLINE": None}.items():
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(alpha, "__path__", [*alpha.__path__, str(folder)])
    monkeypatch.setattr(holdout, "ROOT", repo)
    monkeypatch.setattr(holdout, "FOLDER", tmp_path / "holdout")
    monkeypatch.setattr(book, "FOLDER", tmp_path / "book")
    monkeypatch.setattr(book, "BOOK", [["madeup_rows.steady", "madeup_rows.sleeper"], ["madeup_rows.winter"]])
    monkeypatch.setattr(book, "OPENED", {})
    monkeypatch.setattr(book, "MAY_SLEEP", {}, raising=False)
    monkeypatch.setattr(engine, "build_engine", lambda: None)
    monkeypatch.setattr(book.option_data, "complete", lambda: [])
    monkeypatch.setattr(lab, "build", lambda end: lab.guard(end))
    monkeypatch.setattr(lab, "missing", lambda end: [], raising=False)
    monkeypatch.setattr(lab, "known", lambda end: base.loc[:end])

    def mode(**m):
        (folder / "mode.json").write_text(json.dumps(m))
        return repo
    mode()
    yield mode
    import sys
    sys.modules.pop("src.cme.alpha.madeup_rows", None)


def events() -> list[str]:
    return [e["event"] for e in holdout.log()]


def test_from_the_first_refusal_to_the_verdict(stage):
    with pytest.raises(PermissionError, match="locked"):
        lab.guard("2024-03-28")
    with pytest.raises(SystemExit, match="fetch these files up to 2024-03-28 first.*alpha_book fetch main"):
        book.final("main")
    assert book.fetch("main") == [] and events() == [] and "CME_HOLDOUT" not in os.environ
    out = "\n".join(book.final("main")["verdict"])
    assert events() == ["prepared", "started", "finished"] and out.count("Sharpe") == 5 and "NEVER" not in out
    assert out.endswith("data: Yahoo prices that stop early: GONE (2020-05-04)")                          # noted in a helper process
    x = pd.read_csv(book.FOLDER / "final_main.csv", index_col=0, parse_dates=True)
    assert (x.ne(0).groupby(x.index.year).sum() > 0).all().all() and str(x.index[-1].date()) == "2024-03-28"
    with pytest.raises(SystemExit, match="already opened"):
        book.final("main")
    assert "NOT THE FIRST RUN" in book.final("main", "to see it again")["verdict"][0]
    os.environ["CME_HOLDOUT"] = "1"                                            # the main window is open now for the lab, the later one is not
    lab.guard("2024-03-28")
    with pytest.raises(PermissionError, match="up to 2024-03-28 only"):
        lab.guard("2025-09-22")


@pytest.mark.parametrize("fault, text", [({"cut": "2018-12-31"}, "steady: never trades"), ({"asleep from": "2019-01-01"}, "sleeper: never trades"), ({"asleep from": "2021-06-01"}, "sleeper: stands still for .* last trade 2021-05-31"),
                                         ({"no winter from": "2020-01-01"}, "winter: stands still"), ({"deaf": True}, "does not listen to the last day"), ({"peek": True}, "added: madeup_rows.steady. Something"),
                                         ({"new day": True}, "Something looks ahead"), ({"cut": "2021-06-30"}, "steady: its rows stop at 2021-06-30")])
def test_a_test_that_cannot_mean_anything_is_not_begun(stage, fault, text):
    book.fetch("main")
    stage(**fault)
    with pytest.raises(SystemExit, match=text):
        book.final("main")
    assert "started" not in events() and not list(book.FOLDER.glob("*"))
    stage()
    assert ": PASSED" in book.final("main")["verdict"][0] and events().count("started") == 1


def test_a_member_that_may_sleep_is_named(stage, monkeypatch):
    book.fetch("main")
    stage(**{"asleep from": "2019-01-01"})
    monkeypatch.setattr(book, "MAY_SLEEP", {"madeup_rows.sleeper": "it waits for a crash"})
    out = book.final("main")["verdict"]
    assert [s for s in out if "madeup_rows.sleeper" in s] == [f"{'madeup_rows.sleeper':34s} NEVER TRADED in these years: it waits for a crash"]


def test_a_longer_stop_than_ever_is_named(stage):
    """No January in 2024: not long enough to refuse the test, but the table alone would not show it."""
    book.fetch("main")
    stage(**{"no winter from": "2024-01-01"})
    out = book.final("main")["verdict"]
    i = next(i for i, s in enumerate(out) if s.startswith("madeup_rows.winter"))
    assert "last trade 2023-01-31" in out[i + 1] and sum("stood still" in s for s in out) == 1


@pytest.mark.parametrize("since", ["2018", "2019"])
def test_days_of_another_variant_after_the_last_day_do_not_count(stage, since):
    """A variant of the same topic that is not in the book does not listen to the last day. Its later days looked like a long sleep of all members, or like a look ahead."""
    book.fetch("main")
    plain = book.final("main")["verdict"]
    stage(**{"deaf neighbour": since})
    assert book.final("main", "once more")["verdict"][1:] == plain
    x = pd.read_csv(book.FOLDER / "final_main_2.csv", index_col=0, parse_dates=True)
    assert str(x.index[-1].date()) == "2024-03-28"


def test_the_members_are_those_that_were_chosen(stage):
    """Half of the price files are not on this computer, or the program was changed since `collect`: the test would be one of other members than those of `choose`."""
    book.fetch("main")
    book.FOLDER.mkdir()
    x = book.collect(names=["madeup_rows"])
    x.assign(**{"madeup_rows.steady": x["madeup_rows.steady"] + 0.5 * x["madeup_rows.sleeper"]}).to_csv(book.FOLDER / "normal.csv")
    with pytest.raises(SystemExit, match="madeup_rows.steady: up to 2018 not the returns that were chosen"):
        book.final("main")
    assert "started" not in events()
    (x * 1.001).to_csv(book.FOLDER / "normal.csv")                             # a price file that was fetched again
    assert ": PASSED" in book.final("main")["verdict"][0]


def test_the_list_of_tests_can_be_shown_afterwards(stage, capsys):
    book.fetch("main")
    book.final("main")
    assert holdout.main(["show"]) == 0 and "the book: net Sharpe" in capsys.readouterr().out


def test_a_crash_in_the_middle_costs_nothing(stage):
    book.fetch("main")
    stage(crash=True)
    with pytest.raises(RuntimeError, match="no memory left"):
        book.final("main")
    assert events() == ["prepared", "refused"] and holdout.log()[-1]["why"] == "stopped by RuntimeError" and "CME_BOOK" not in os.environ
    stage()
    book.final("main")


def _final() -> None:
    try:
        book.final("main")
    except RuntimeError as e:
        raise SystemExit(7 if "another program is working" in str(e) else 8) from None


def _runs(pid: int) -> bool:
    try:
        return open(f"/proc/{pid}/stat").read().rsplit(")")[-1].split()[0] != "Z"
    except FileNotFoundError:
        return False


@pytest.mark.skipif(not os.path.isdir("/proc/self"), reason="needs Linux")
def test_two_starts_at_once_and_one_that_is_killed(stage, tmp_path):
    book.fetch("main")
    stage(wait=60)
    start, fork = time.time(), get_context("fork")
    a = fork.Process(target=_final)
    a.start()
    while not (tmp_path / "topics/pid").is_file() and time.time() < start + 60:
        time.sleep(0.1)
    b = fork.Process(target=_final)
    b.start(), b.join(30)
    assert b.exitcode == 7
    os.kill(a.pid, signal.SIGKILL)
    a.join(30)
    assert events() == ["prepared"]
    helper, end = int((tmp_path / "topics/pid").read_text()), time.time() + 20
    while _runs(helper) and time.time() < end:
        time.sleep(0.1)
    assert not _runs(helper)                                                   # its helpers ended with it
    stage()
    assert ": PASSED" in book.final("main")["verdict"][0]                      # and the lock was given back


def test_changed_code(stage, monkeypatch):
    book.fetch("main")
    repo = stage()
    (repo / "src/cme/rule.py").write_text("x = 2\n")
    with pytest.raises(SystemExit, match="commit first"):
        book.final("main")
    subprocess.run(["git", "checkout", "-q", "."], cwd=repo, check=True)
    (repo / "src/cme/new.py").write_text("")                                   # a program that git does not know is a change as well
    with pytest.raises(SystemExit, match="commit first"):
        book.final("main")
    (repo / "src/cme/new.py").unlink()
    monkeypatch.setattr(lab, "build", lambda end: (repo / "src/cme/rule.py").write_text("x = 3\n") if end > "2019" else None)
    assert "the code was changed while the test was running" in book.final("main")["verdict"][-1]


def test_what_is_missing_or_falls_silent_is_named(tmp_path, monkeypatch):
    """Without the newer futures prices the VIX future has no price after October 2018, and a rule on it just stood still."""
    from src.cme import cross_data, data, option_data, world
    from src.cme.data import save_panel
    from src.cme.synthetic import make_panel
    for m in (cross_data, option_data, world):
        monkeypatch.setattr(m, "CME_DATA", tmp_path)
    monkeypatch.setenv("CME_NEW_DIR", str(tmp_path / "nothing"))
    monkeypatch.setenv("CME_OPTIONS_DIR", str(tmp_path / "chains"))
    monkeypatch.setenv("CME_YAHOO_RAW", str(tmp_path / "raw"))
    for s in option_data.SYMS:
        (tmp_path / "chains" / s.lower()).mkdir(parents=True)
        for y in range(2008, 2024):
            (tmp_path / "chains" / s.lower() / f"options_{y}.parquet").touch()
    assert data.newer_dir() is None
    lost = lab.missing("2024-03-28")
    assert [x for x in lost if "VX has no price after 2018-10-30" in x] and len([x for x in lost if x.endswith("options_2024.parquet")]) == 3 and len(lost) == 5
    assert lab.missing("2016-12-30") == []
    p = make_panel(n_days=900, per_group=3, groups=1, seed=1)
    p["dates"], p["sym"] = pd.bdate_range(end="2021-12-31", periods=900), ["ES", "VX", "ZN"]
    p["ok"][:] = 1.0
    p["ok"][p["dates"] > "2018-10-30", 1] = 0.0
    p["ok"][p["dates"] > "2020-06-30", 2] = 0.0
    save_panel(p, tmp_path / "cross_2021-12-31")
    assert lab.silent("2021-12-31", "2019-01-02") == ["cross_2021-12-31: no price from 2019-01-02 on: VX", "cross_2021-12-31: prices stop early: ZN (2020-06-30)"]
    assert lab.silent("2024-03-28", "2019-01-02") == []                       # no such files: build() makes them or says why not
