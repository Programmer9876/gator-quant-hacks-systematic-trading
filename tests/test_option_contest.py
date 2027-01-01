"""The plan of the option contest on made-up numbers: what passes, what does not, and that it can be run only once."""
import json
import re

import numpy as np
import pandas as pd
import pytest

from src.cme import engine, option_data
from src.cme import option_contest as oc

DAYS = pd.bdate_range("2011-01-03", "2018-12-31", name="date")
ALL = oc.PLAN["yardsticks"] + oc.PLAN["learners"] + [oc.PLAN["champion"], "council_merit"]


def noise(seed: int, sharpe: float = 0.0) -> np.ndarray:
    z = np.random.default_rng(seed).normal(0, 1, len(DAYS))
    return ((z - z.mean()) / z.std() + sharpe / 252 ** 0.5) * 0.1 / 252 ** 0.5


def results(own: float, premium: float = 0.8, share: float = 0.0, dear: float = 0.001, half1: float = 0.0) -> dict:
    """The champion = `share` of the premium that every seller earns, and a skill of its own."""
    sell = noise(1, premium)
    x = pd.DataFrame({n: noise(10 + i, 0.3) for i, n in enumerate(ALL)}, index=DAYS)
    x["hold"], x["sell_puts"], x["sell_all"], x["only_strangle"] = noise(2, 0.5), sell + 0.3 * noise(3), sell, sell
    x[oc.PLAN["champion"]] = share * sell + noise(4, own)
    x.loc[x.index < oc.PLAN["second_half"], oc.PLAN["champion"]] += half1
    return {"normal": x, "double cost": x - dear / 252, "a day later": x * 0.9}


def test_the_three_words():
    assert oc.verdict(results(1.5))[0] == "PASSED"
    assert oc.verdict(results(0.0, premium=1.5, share=1.0))[0] == "PREMIUM ONLY"
    assert oc.verdict(results(0.0))[0] == "NOT PASSED"
    assert oc.verdict(results(-1.5))[0] == "NOT PASSED"


def test_every_hard_condition_counts():
    assert oc.verdict(results(1.5, dear=0.3))[0] == "NOT PASSED"                 # costs of 30% a year
    assert oc.verdict(results(2.5, half1=-0.002))[0] == "NOT PASSED"             # a loss until 2014
    r = results(1.5)
    r["a day later"] = -r["a day later"]
    assert oc.verdict(r)[0] == "NOT PASSED"


def test_what_makes_it_invalid():
    """In any of the three runs: somebody is missing or too many, missing days, other days, a yardstick that never had a deal."""
    def late(x):
        return x.loc["2011-02-01":]

    def holes(x):
        return x.assign(hold=x["hold"].where(x.index > "2011-01-20"))
    for change, says in ((lambda x: x.drop(columns="forest"), "did not play: forest"), (lambda x: x.assign(guest=0.0), "not in the plan: guest"), (holes, "without a result: hold"),
                         (late, "2011-02-01|other days"), (lambda x: x.iloc[:-30], "2018-11-19|other days"), (lambda x: x.assign(only_strangle=0.0), "never had a deal: only_strangle")):
        for name in oc.RUNS:
            r = results(1.5)
            r[name] = change(r[name])
            word, text = oc.verdict(r)
            assert word == "INVALID" and re.search(says, text[0]), (name, says, text)


def test_a_trader_that_never_found_a_deal_is_named_and_a_champion_without_one_fails():
    r = {k: x.assign(ridge=0.0) for k, x in results(1.5).items()}
    word, text = oc.verdict(r)
    assert word == "PASSED" and "never found a deal, but had a voice all the same: ridge" in text[-1]
    d = oc.table(r)
    assert d.index[-1] == "ridge" and d.loc["ridge"].isna().all()
    r = {k: x.assign(**{oc.PLAN["champion"]: 0.0}) for k, x in results(1.5).items()}
    with np.errstate(all="ignore"):
        assert oc.verdict(r)[0] == "NOT PASSED"


def test_the_sharpe_ratio_counts_the_same_days_for_everybody():
    x = pd.Series(noise(1, 2.0), index=DAYS)
    late = x.where(x.index >= "2017-01-01", 0.0)                                 # slept for six years
    assert oc.sharpe(late) == pytest.approx(late.mean() / late.std() * 252 ** 0.5) and np.isnan(oc.sharpe(x * 0))


def test_table_names_everybody_and_the_crashes():
    d = oc.table(results(1.5))
    assert set(d.index) == set(ALL) and {f"{m} %" for m in oc.PLAN["crashes"]} <= set(d.columns) and d.notna().all().all()
    assert d.index[0] == oc.PLAN["champion"]


def chain(fund: str, last: str = "2018-12-31", ask: int = 200) -> dict:
    """A chain file with one option a day on three days."""
    days = pd.DatetimeIndex([{"QQQ": "2011-03-23"}.get(fund, "2008-01-02"), "2015-07-01", last], name="date")
    q = {"expiry": [20110415, 20150717, 20190118], "strike": [100000] * 3, "put": [0] * 3, "bid": [100] * 3, "ask": [ask] * 3, "oi": [0] * 3, "volume": [0] * 3}
    return {"sym": fund, "days": pd.DataFrame(1.0, days, option_data.DAY_COLUMNS), "first": np.arange(4)} | {k: np.array(v) for k, v in q.items()}


@pytest.fixture
def place(tmp_path, monkeypatch):
    """A folder of its own, committed code, chains that end in time and an engine that only writes numbers."""
    monkeypatch.setattr(oc, "FOLDER", tmp_path / "contest")
    monkeypatch.setattr(oc, "RESULT", "")
    monkeypatch.setattr(option_data, "CME_DATA", tmp_path)
    monkeypatch.setattr(option_data, "build", chain)
    monkeypatch.delenv("CME_ENGINE", raising=False)
    monkeypatch.setattr(oc.holdout, "code_state", lambda: {"commit": "c", "changed": [], "code": "x"})
    monkeypatch.setattr(engine, "build_engine", lambda: None)
    for f in oc.PLAN["funds"]:
        option_data.save(chain(f), option_data.stem(f))
    made, seen = results(1.5), []

    def run(command, **o):
        seen.append(o)
        name = {1: "normal", 2: "double cost"}[o.get("cost", 1)] if o.get("lag", 1) == 1 else "a day later"
        made[name].set_axis(made[name].index.strftime("%Y%m%d"), axis=0).to_csv(f"{o['out']}.csv")
        return "text"
    monkeypatch.setattr(engine, "run", run)
    return tmp_path, seen


def stops_at(monkeypatch, n: int, error: BaseException):
    """The engine of the fixture, but its n-th call ends like this."""
    good, calls = engine.run, []

    def run(*a, **k):
        calls.append(1)
        if len(calls) == n:
            raise error
        return good(*a, **k)
    monkeypatch.setattr(engine, "run", run)


def other_code(monkeypatch):
    monkeypatch.setattr(oc.holdout, "code_state", lambda: {"commit": "d", "changed": [], "code": "y"})


def test_it_runs_once_and_leaves_a_trace(place):
    folder, seen = place
    r = oc.run()
    assert r["word"] == "PASSED" and len(seen) == 3 and all(o["canary"] and o["from"] == "20110101" and "_dev" in o["chains"] for o in seen)
    start, end = oc.log()
    assert (start["event"], end["event"], end["word"]) == ("started", "finished", "PASSED") and start["plan"]["runs"] == oc.RUNS and len(start["prices"]) == 16
    assert "PASSED" in (folder / "contest" / "run_1" / "report.txt").read_text() and "PASSED" in r["note"]
    with pytest.raises(SystemExit, match="already run"):
        oc.run()
    r = oc.run(again="a mistake in the engine")
    assert "NOT THE FIRST RUN" in r["verdict"][0] and r["word"] == "DOES NOT COUNT" and "PASSED" not in r["note"]


def test_a_result_that_is_noted_in_the_file_closes_the_contest_on_every_computer(place, monkeypatch):
    monkeypatch.setattr(oc, "RESULT", "2027-01-02: NOT PASSED")
    with pytest.raises(SystemExit, match="already run: 2027-01-02"):
        oc.run()
    assert not oc.log() and oc.run(again="curious")["word"] == "DOES NOT COUNT"


def test_look_ahead_keeps_its_reason_and_shows_no_result(place, monkeypatch, capsys):
    """The engine prints results while it plays. Whoever repairs the trader must not see them, and the reason may stand far above the end."""
    folder, _ = place
    out = "ridge learner | 1.23 4.56 |\ncanary memory     LOOK-AHEAD\n" + "forest learner | 7.89 |\n" * 300
    stops_at(monkeypatch, 2, engine.EngineError("the end: 7.89", out))
    with pytest.raises(SystemExit, match="canary memory     LOOK-AHEAD") as e:
        oc.run()
    told = str(e.value) + json.dumps(oc.log()) + capsys.readouterr().out
    assert "7.89" not in told and "1.23" not in told and e.value.__suppress_context__
    assert [x["event"] for x in oc.log()] == ["started", "broken off"] and not (folder / "contest" / "run_1").exists()
    with pytest.raises(SystemExit, match="already run"):
        oc.run()
    other_code(monkeypatch)                                                      # repaired, and nobody has seen a result
    r = oc.run(again="memory repaired")
    assert r["word"] == "PASSED" and "it counts" in r["verdict"][0]


@pytest.mark.parametrize("error, says", [(engine.EngineError("x", "7.89", "", -9), r"code -9"), (engine.EngineError("x", "7.89", "error: disk full"), "disk full"),
                                         (KeyError("hold"), "KeyError: 'hold'")])
def test_every_kind_of_crash_is_written_down(place, monkeypatch, error, says):
    stops_at(monkeypatch, 3, error)
    with pytest.raises(SystemExit, match=says):
        oc.run()
    assert re.search(says, oc.log()[-1]["verdict"][0]) and "7.89" not in json.dumps(oc.log())


def test_a_run_stopped_by_hand_may_be_repeated_only_as_it_was(place, monkeypatch):
    """Its files could have been read: the same code and prices give the same numbers, others would be a choice."""
    folder, _ = place
    with monkeypatch.context() as m:
        stops_at(m, 2, KeyboardInterrupt())
        with pytest.raises(KeyboardInterrupt):
            oc.run()
    assert (folder / "contest" / "run_1" / "normal.csv").is_file() and oc.log()[-1]["event"] == "broken off"
    with monkeypatch.context() as m:
        other_code(m)
        r = oc.run(again="a better trader")
    assert r["word"] == "DOES NOT COUNT" and "code or prices were changed" in r["verdict"][0]
    (folder / "contest" / "log.jsonl").write_text("\n".join((folder / "contest" / "log.jsonl").read_text().splitlines()[:1]) + "\n")        # as after a power cut
    assert oc.run(again="power cut")["word"] == "PASSED"


def test_another_plan_after_the_first_start_does_not_count(place, monkeypatch):
    stops_at(monkeypatch, 1, engine.EngineError("x"))
    with pytest.raises(SystemExit):
        oc.run()
    monkeypatch.setitem(oc.PLAN, "alpha", 0.10)
    r = oc.run(again="x")
    assert r["word"] == "DOES NOT COUNT" and "plan was changed" in r["verdict"][0]


def test_code_that_changes_during_the_run_and_an_invalid_table_give_no_result(place, monkeypatch):
    states = iter([{"commit": "c", "changed": [], "code": "x"}, {"commit": "c", "changed": [" M y"], "code": "z"}])
    with monkeypatch.context() as m:
        m.setattr(oc.holdout, "code_state", lambda: next(states))
        with pytest.raises(SystemExit, match="changed while the contest was running"):
            oc.run()
    monkeypatch.setitem(oc.PLAN, "learners", oc.PLAN["learners"] + ["nobody"])
    with pytest.raises(SystemExit, match="INVALID: normal: did not play: nobody"):
        oc.run(again="x")
    assert [e["event"] for e in oc.log()] == ["started", "broken off"] * 2


def test_a_learner_that_does_not_react_to_junk_proves_nothing(place, monkeypatch):
    good = engine.run
    monkeypatch.setattr(engine, "run", lambda *a, **k: good(*a, **k) and "canary hold   ok (does not react to the junk at all)\ncanary ridge  ok (does not react to the junk at all)\n")
    with pytest.raises(SystemExit, match="junk changes nothing for ridge"):
        oc.run()


def test_two_starts_at_once(place):
    with oc.alone(oc.FOLDER), pytest.raises(RuntimeError, match="another program"):
        oc.run()
    assert not oc.log()


def test_wrong_files_and_changed_code_are_refused_before_the_start(place, monkeypatch):
    _, seen = place
    stem = option_data.stem("QQQ")
    for change, says in ((lambda: option_data.save(chain("QQQ", "2019-01-02"), stem), "QQQ_dev ends on 20190102"),
                         (lambda: option_data.save(chain("QQQ", "2016-12-30"), stem), "QQQ_dev ends on 20161230"),
                         (lambda: option_data.save(chain("SPY"), stem), "QQQ_dev begins on 20080102"),
                         (lambda: option_data.save(chain("QQQ", ask=300), stem), "QQQ_dev is not what this code makes"),           # made before a repair
                         (lambda: open(f"{stem}.bin", "ab").write(b"x"), "QQQ_dev is not what this code makes"),
                         (lambda: open(f"{stem}.txt", "w").close(), "QQQ_dev ends on nowhere"),
                         (lambda: open(f"{stem}.bin", "a").close() or (stem.with_name("QQQ_dev.bin")).unlink(), "QQQ_dev is missing")):
        change()
        with pytest.raises(SystemExit, match=says):
            oc.run()
        option_data.save(chain("QQQ"), stem)
    with monkeypatch.context() as m:
        m.setenv("CME_ENGINE", "old")
        with pytest.raises(SystemExit, match="unset CME_ENGINE"):
            oc.run()
    with monkeypatch.context() as m:
        m.setattr(engine, "build_engine", lambda: (_ for _ in ()).throw(RuntimeError("building cme_engine failed")))
        with pytest.raises(RuntimeError, match="building"):
            oc.run()
    monkeypatch.setattr(oc.holdout, "code_state", lambda: {"commit": "c", "changed": [" M x"], "code": "x"})
    with pytest.raises(SystemExit, match="commit first"):
        oc.run()
    assert not seen and not oc.log()


def test_the_text_output(place, capsys):
    assert oc.main(["plan"]) == 0 and json.loads(capsys.readouterr().out)["runs"] == oc.RUNS
    assert oc.main(["run", "--again", " "]) == 2 and oc.main(["run", "x"]) == 2 and not oc.log()
    capsys.readouterr()
    assert oc.main(["run"]) == 0
    out = capsys.readouterr().out
    assert all(n in out for n in ALL) and "RESULT = \"" in out
    assert oc.main(["show"]) == 0 and "PASSED" in capsys.readouterr().out


def test_the_junk_begins_where_it_shows_something():
    """Inside the traded days, on the first trading day of a quarter. The traders have learned at the close before: if they used deals that were not over, it shows there
    and only there. An engine with that mistake passed at the end of a quarter and in the middle of one, and was caught on the first day."""
    days = [pd.Timestamp(str(c["canary"])) for c in oc.RUNS.values()]
    trading = DAYS.drop(pd.to_datetime([f"{y}-01-01" for y in range(2011, 2019)]), errors="ignore")
    first = trading[np.r_[False, trading.quarter[1:] != trading.quarter[:-1]]]
    assert set(days) <= set(first[1:-2]) and len(set(days)) == 3


def test_the_plan_names_the_traders_of_the_engine():
    text = "".join(f.read_text() for f in (engine.HOME / "src").glob("opt_*.cpp"))
    there = re.findall(r'push_back\(\{"(\w+)", "(\w+)", "', text)               # everybody who is not "human" has a voice in the councils
    assert sorted(n for n, kind in there if kind != "human") == sorted(oc.PLAN["learners"])
    assert sorted(n for n, kind in there if kind == "human") == sorted(oc.PLAN["yardsticks"])


def test_question_2_knows_every_structure_that_sells():
    """A structure on the menu that sells options and has no rule of its own would count as skill."""
    menu = dict(re.findall(r'"(\w+): +legs=(\S+) ', (engine.HOME / "src" / "opt_league.cpp").read_text()))
    # Every leg is sold; the spread buys a cheaper option as a limit. The others pay for a bought option with the sold one: the fund itself, the risk reversal, the calendar.
    pays = {n for n, legs in menu.items() if "+" not in legs} | {"sell_spread"}
    assert len(menu) > 15 and pays == {n.removeprefix("only_") for n in oc.ONLY} | {"sell_put"}
    assert {n for n, legs in menu.items() if legs.startswith("-")} - pays == {"long_fund", "risk_reversal", "calendar"}


def test_the_engine_does_not_play_on_the_real_chains_by_itself():
    if engine.binary() is None:
        pytest.skip("cme_engine is not built and cannot be built here")
    with pytest.raises(engine.EngineError, match="--chains a,b is needed") as e:
        engine.run("optleague", traders="nobody")                                # nobody: an old engine, which knows where the real chains are, must not play either
    assert "is needed" in e.value.err and e.value.code == 1


def test_the_real_engine_plays_on_made_up_chains(tmp_path):
    if engine.binary() is None:
        pytest.skip("cme_engine is not built and cannot be built here")
    from tests import test_alpha_option_income as made
    d = made.fund(1).loc[made.START:]
    stems = []
    for name, dear in (("AAA", 0.24), ("BBB", 0.18)):
        option_data.save(made.make_chain(name, d, dear), tmp_path / name)
        stems.append(tmp_path / name)
    days = d.index
    r = oc.play(stems, tmp_path / "out", traders="hold,sell_all,memory,pricer", first=str(days[300].date()), half=str(days[600].date()),
                runs={k: v | {"canary": days[500].strftime("%Y%m%d")} for k, v in oc.RUNS.items()}, threads=2)
    assert set(r) == set(oc.RUNS) and {"hold", "memory", "pricer", "council_equal", "council_merit"} <= set(r["normal"])
    assert r["normal"]["sell_all"].mean() > r["double cost"]["sell_all"].mean()
    assert "canary memory" in (tmp_path / "out" / "normal.txt").read_text() and json.dumps(oc.PLAN)
