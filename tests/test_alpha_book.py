"""The rules of the book (src/cme/alpha_book.py) on made-up returns."""
import os

import numpy as np
import pandas as pd
import pytest

from src.cme import alpha_book as book, alpha_lab as lab, engine, holdout

DAYS = pd.bdate_range("1998-01-01", "2018-12-31")


def series(edge: float, seed: int, start: str = "1998-01-01") -> pd.Series:
    x = pd.Series(np.random.default_rng(seed).normal(edge, 0.006, len(DAYS)), index=DAYS)
    return x.where(DAYS >= start, 0.0)


@pytest.fixture
def base() -> pd.DataFrame:
    return pd.concat([series(0.0002, 90 + i) for i in range(len(lab.KNOWN))], axis=1).set_axis(lab.KNOWN, axis=1)


def test_entry_needs_every_condition(base):
    good = series(0.0005, 1)
    r = pd.DataFrame({"good": good, "dear": good, "slow": good, "faded": good.where(DAYS < "2008", -0.0002 + series(0, 5)), "known": base["trend"] * 3, "nothing": series(0, 3)})
    r["deaf"] = good                                     # its module does not listen to the dials for cost and delay
    dear, late = r * 0.98, r * 0.99
    dear["dear"] = -good
    late["slow"] = -good
    dear["deaf"] = good
    d = book.entry(r, dear, late, base)
    assert list(d.index[d["in"]]) == ["good"]


def test_families_share_the_risk():
    a, b, c = series(0.0004, 1), series(0.0004, 2), series(0.0004, 3)
    r = pd.DataFrame({"a1": a, "a2": a + 0.3 * series(0, 11), "a3": a + 0.3 * series(0, 12), "b": b, "c": c})
    g = book.families(r)
    assert sorted(map(tuple, g)) == [("a1", "a2", "a3"), ("b",), ("c",)]
    x = book.make_book(r, g)
    assert abs(x.loc["2000":].std() * 252**0.5 - 0.10) < 0.01
    # Three copies of one idea weigh as much as one: every family moves the book equally.
    w = [x.corr(r[k]) for k in ("a1", "b", "c")]
    assert max(w) - min(w) < 0.08


def test_a_late_starter_does_not_dilute_the_others():
    r = pd.DataFrame({"a": series(0.0004, 1), "late": series(0.0004, 2, "2010-01-01")})
    x = book.make_book(r, [["a"], ["late"]])
    assert x.loc["2000":"2009"].corr(r["a"].loc["2000":"2009"]) > 0.97
    assert abs(x.loc["2011":].corr(r["late"].loc["2011":]) - 0.7) < 0.1


def test_the_book_knows_nothing_of_tomorrow():
    r = pd.DataFrame({"a": series(0.0004, 1), "b": series(0.0004, 2)})
    z = r.copy()
    z.loc["2010":] *= 7
    a, b = (book.make_book(q, [["a"], ["b"]]).loc[:"2009"] for q in (r, z))
    pd.testing.assert_series_equal(a, b)


def test_replay_chooses_with_the_past_only(base):
    """A variant that earned until 2008 and loses afterwards is held at first and dropped later; its first bad year is suffered in full."""
    r = pd.DataFrame({"good": series(0.0006, 1), "broke": series(0.0008, 2).where(DAYS < "2009", series(-0.0015, 4))})
    x = book.replay(r, r * 0.98, r * 0.99, base)
    assert x.index[0] >= pd.Timestamp("2001-01-01") and x.index[-1] == DAYS[-1]
    assert x.loc["2009"].corr(r["broke"].loc["2009"]) > 0.5 and abs(x.loc["2018"].corr(r["broke"].loc["2018"])) < 0.2


def test_chance_is_honest():
    p = [book.chance(series(0, 500 + i).iloc[:1000], draws=300, seed=i)[2] for i in range(60)]
    assert 0.35 < np.mean(p) < 0.65 and sum(q < 0.05 for q in p) <= 9
    lo, hi, q = book.chance(series(0.0006, 1), draws=1000)
    assert lo < book.sharpe(series(0.0006, 1)) < hi and q < 0.01


def test_no_risk_and_few_trades_give_no_absurd_numbers(base):
    """The same amount every day is no Sharpe ratio of 1e17, and a strategy with three trades still has a range."""
    x = pd.DataFrame({"same": 0.0001, "noise": np.random.default_rng(5).normal(0, 0.006, len(base))}, index=base.index)
    assert np.isnan(book.sharpe(x["same"])) and list(lab.judge(x, base=base).index) == ["noise"]
    few = pd.Series(0.0, base.index)
    few.iloc[[100, 500, 1000]] = 0.01
    lo, hi, p = book.chance(few, 500)
    assert lo == 0 and 0.5 < hi < 3 and p > 0.02


def test_final_refuses_an_empty_book_and_a_second_look(monkeypatch, tmp_path):
    monkeypatch.delenv("CME_ENGINE", raising=False)                            # whoever names an engine by hand is refused earlier, for another reason
    with pytest.raises(SystemExit, match="empty"):
        monkeypatch.setattr(book, "BOOK", [])
        book.final("main")
    monkeypatch.setattr(book, "BOOK", [["x.a"]])
    monkeypatch.setattr(holdout, "log", lambda: [{"window": "book_main", "event": "started", "time": "2026-12-25"}])
    with pytest.raises(SystemExit, match="already opened"):
        book.final("main")
    with pytest.raises(SystemExit, match="first"):
        book.final("later")
    monkeypatch.setattr(holdout, "log", lambda: [])
    monkeypatch.setattr(holdout, "code_state", lambda: {"changed": [" M src/cme/alpha_book.py"], "commit": "", "code": ""})
    with pytest.raises(SystemExit, match="commit first"):
        book.final("main")


@pytest.fixture
def locked(monkeypatch, tmp_path):
    """The whole test on made-up returns with one member, in a temporary folder. Yields the returns after 2018 that the fake topic hands out."""
    days = pd.bdate_range("2010-01-01", "2025-09-22")
    late = pd.Series(np.random.default_rng(1).normal(0.0006, 0.006, len(days)), index=days)
    base = pd.DataFrame(np.random.default_rng(2).normal(0, 0.006, (len(days), 2)), index=days, columns=["stocks", "bonds"])
    box = {"x": late, "built": []}
    monkeypatch.delenv("CME_ENGINE", raising=False)
    monkeypatch.setenv("CME_HOLDOUT", "0")                                    # put back after the test: final() opens the lock for its own program
    monkeypatch.setattr(holdout, "FOLDER", tmp_path / "holdout")
    monkeypatch.setattr(holdout, "code_state", lambda: {"changed": [], "commit": "c0", "code": "f0"})
    monkeypatch.setattr(book, "FOLDER", tmp_path / "book")
    monkeypatch.setattr(book, "BOOK", [["x.a"]])
    monkeypatch.setattr(book, "OPENED", {}, raising=False)
    monkeypatch.setattr(engine, "build_engine", lambda: box["built"].append("engine"))
    monkeypatch.setenv("CME_OFFLINE", "0")
    monkeypatch.setattr(book, "_module", lambda topic: box.get("module"))
    monkeypatch.setattr(book.option_data, "complete", lambda: box.get("short", []))
    monkeypatch.setattr(lab, "build", lambda end: box["built"].append(end))
    monkeypatch.setattr(lab, "missing", lambda end: [])
    monkeypatch.setattr(lab, "known", lambda end: base.loc[:end])
    monkeypatch.setattr(book, "collect", lambda end, names: box["x"].loc[:end].to_frame("x.a"))
    return box


def test_the_book_is_tested_once_also_in_a_new_clone(locked, monkeypatch):
    r = book.final("main")
    assert "PASSED" in r["verdict"][0] and [e["event"] for e in holdout.log()] == ["prepared", "started", "finished"]
    assert locked["built"] == ["engine", book.DEV_END, "2024-03-28"]                           # the engine of the committed code, before any number
    with pytest.raises(SystemExit, match="already opened"):
        book.final("main")
    (holdout.FOLDER / "log.jsonl").unlink()                                    # another computer: only what is written in the program is left
    monkeypatch.setattr(book, "OPENED", {"main": "2027-01-01: passed"})
    with pytest.raises(SystemExit, match="already opened on 2027-01-01"):
        book.final("main")
    book.final("later")
    assert [e["window"] for e in holdout.log()] == ["book_later"] * 3


def test_what_has_to_be_fetched_is_fetched_before_the_test_begins(locked, monkeypatch):
    """A download that fails must not use up the only look."""
    def broken():
        raise ConnectionError("429")
    with monkeypatch.context() as m:
        m.setattr(book.option_data, "complete", broken)
        with pytest.raises(ConnectionError):
            book.final("main")
    locked["module"] = type("topic", (), {"missing": staticmethod(lambda end: [f"ET until {end}"])})
    with pytest.raises(SystemExit, match="fetch these files up to 2024-03-28 first"):
        book.final("main")
    assert holdout.log() == []
    locked["module"], locked["short"], locked["built"] = None, ["SPY"], []
    seen = []
    real = book.collect
    monkeypatch.setattr(book, "collect", lambda end, names: (seen.append(os.environ["CME_OFFLINE"]), real(end, names))[1])
    book.final("main")
    assert locked["built"] == ["engine", book.DEV_END, "2024-03-28"] and seen == ["1", "1"]


def test_the_book_does_not_take_an_engine_named_by_hand(locked, monkeypatch):
    monkeypatch.setenv("CME_ENGINE", "/some/other/engine")
    with pytest.raises(SystemExit, match="CME_ENGINE"):
        book.final("main")
    assert holdout.log() == []


def test_a_look_ahead_costs_nothing_and_opens_nothing(locked, monkeypatch):
    real = book.collect
    with monkeypatch.context() as m:
        m.setattr(book, "collect", lambda end, names: real(end, names) * (1.0 if end == book.DEV_END else 1.01))
        with pytest.raises(SystemExit, match="Something looks ahead"):
            book.final("main")
    assert [e["event"] for e in holdout.log()] == ["prepared", "refused"] and holdout.new_until() == book.DEV_END and not (book.FOLDER / "final_main.csv").exists()
    with pytest.raises(SystemExit, match="run the window 'main' first"):        # there was no result
        book.final("later")
    assert "PASSED" in book.final("main")["verdict"][0]                        # repaired: nobody had seen a number, so this is the first look
    assert holdout.new_until() == "2024-03-28"


def test_a_test_that_broke_off_after_its_begin_is_used_up(locked, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(pd.DataFrame, "to_csv", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
        with pytest.raises(OSError):
            book.final("main")
    assert [e["event"] for e in holdout.log()] == ["prepared", "started"] and holdout.new_until() == book.DEV_END
    with pytest.raises(SystemExit, match="already opened"):
        book.final("main")
    out = book.final("main", "the disk was full")["verdict"]
    assert out[0].startswith("NOT THE FIRST RUN (1 before") and "the disk was full" in out[0] and (book.FOLDER / "final_main_2.csv").is_file()


def test_two_at_once_are_refused(locked):
    from src.cme.paper import alone
    with alone(holdout.FOLDER), pytest.raises(RuntimeError, match="another program"):
        book.final("main")


def test_a_first_loss_is_in_the_worst_fall_of_the_book():
    days = pd.bdate_range("2010-01-01", periods=600)
    x = pd.Series(np.random.default_rng(1).normal(0.0001, 0.0001, 600), index=days)
    x.iloc[0] = -0.10
    base = pd.DataFrame(np.random.default_rng(2).normal(0, 0.006, (600, 2)), index=days)
    assert "worst fall 10.0%" in book.line("x", x, base)


def test_choose_counts_all_tries(tmp_path, monkeypatch):
    """The number of tries written down by the topics must reach p_luck, not only the headline."""
    days = pd.bdate_range("2005-01-03", periods=1500)
    x = pd.DataFrame(np.random.default_rng(3).normal(0.0003, 0.006, (1500, 2)), index=days, columns=["a.x", "a.y"])
    base = pd.DataFrame(np.random.default_rng(4).normal(0, 0.006, (1500, 7)), index=days, columns=lab.KNOWN)
    for k in ("normal", "cost", "delay"):
        x.to_csv(tmp_path / f"{k}.csv")
    monkeypatch.setattr(book, "FOLDER", tmp_path)
    monkeypatch.setattr(book, "topics", lambda: [])
    monkeypatch.setattr(lab, "known", lambda *a: base)
    p = {}
    for n in (2, 500):
        monkeypatch.setattr(book, "TRIED", {"a": n})
        book.choose()
        p[n] = pd.read_csv(tmp_path / "entry.csv", index_col=0)["p_luck"].min()
    assert p[500] > 5 * p[2]


def test_every_topic_but_bitcoin_can_be_collected():
    """`choose` asks every topic for its candidates; the bitcoin future ends its development years later and has none for this book."""
    t = book.topics()
    assert "crypto" not in t and {"vix", "macro", "curves", "flows_gemini"} <= set(t) and all(isinstance(book._module(x).CANDIDATES, dict) for x in t)
