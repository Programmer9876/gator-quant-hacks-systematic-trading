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
    x["hold"], x["sell_puts"], x["sell_all"] = noise(2, 0.5), sell + 0.3 * noise(3), sell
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


def test_a_player_who_is_missing_makes_it_invalid():
    r = results(1.5)
    r["normal"] = r["normal"].drop(columns="forest")
    word, text = oc.verdict(r)
    assert word == "INVALID" and "forest" in text[0]


def test_table_names_everybody_and_the_crashes():
    d = oc.table(results(1.5))
    assert set(d.index) == set(ALL) and {f"{m} %" for m in oc.PLAN["crashes"]} <= set(d.columns) and d.notna().all().all()
    assert d.index[0] == oc.PLAN["champion"]


@pytest.fixture
def place(tmp_path, monkeypatch):
    """A folder of its own, committed code, chains that end in time and an engine that only writes numbers."""
    monkeypatch.setattr(oc, "FOLDER", tmp_path / "contest")
    monkeypatch.setattr(option_data, "CME_DATA", tmp_path)
    monkeypatch.delenv("CME_ENGINE", raising=False)
    monkeypatch.setattr(oc.holdout, "code_state", lambda: {"commit": "c", "changed": [], "code": "x"})
    monkeypatch.setattr(engine, "build_engine", lambda: None)
    (tmp_path / "options").mkdir()
    for f in oc.PLAN["funds"]:
        (tmp_path / "options" / f"{f}_dev.txt").write_text(f"CMECHAIN 1\n{f}\n2 0 1\nclose\n20181228 20181231\n")
    made, seen = results(1.5), []

    def run(command, **o):
        seen.append(o)
        name = {1: "normal", 2: "double cost"}[o.get("cost", 1)] if o.get("lag", 1) == 1 else "a day later"
        made[name].set_axis(made[name].index.strftime("%Y%m%d"), axis=0).to_csv(f"{o['out']}.csv")
        return "text"
    monkeypatch.setattr(engine, "run", run)
    return tmp_path, seen


def test_it_runs_once_and_leaves_a_trace(place):
    _, seen = place
    r = oc.run()
    assert r["word"] == "PASSED" and len(seen) == 3 and all(o["canary"] and o["from"] == "20110101" and "_dev" in o["chains"] for o in seen)
    assert [e["event"] for e in oc.log()] == ["started", "finished"]
    with pytest.raises(SystemExit, match="already run"):
        oc.run()
    assert "NOT THE FIRST RUN" in oc.run(again="a mistake in the engine")["verdict"][0]


def test_a_run_that_broke_off_counts_as_a_look(place, monkeypatch):
    monkeypatch.setattr(engine, "run", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("canary forest LOOK-AHEAD")))
    with pytest.raises(RuntimeError, match="LOOK-AHEAD"):
        oc.run()
    assert [e["event"] for e in oc.log()] == ["started", "broken off"]
    with pytest.raises(SystemExit, match="already run"):
        oc.run()


def test_prices_after_2018_and_changed_code_are_refused_before_the_start(place, monkeypatch):
    folder, seen = place
    f = folder / "options" / "QQQ_dev.txt"
    good = f.read_text()
    f.write_text(good.replace("20181231", "20190102"))
    with pytest.raises(SystemExit, match="QQQ_dev ends on 20190102"):
        oc.run()
    f.write_text(good)
    monkeypatch.setattr(oc.holdout, "code_state", lambda: {"commit": "c", "changed": [" M x"], "code": "x"})
    with pytest.raises(SystemExit, match="commit first"):
        oc.run()
    assert not seen and not oc.log()


def test_the_plan_names_the_traders_of_the_engine():
    text = "".join(f.read_text() for f in (engine.HOME / "src").glob("opt_*.cpp"))
    there = re.findall(r'push_back\(\{"(\w+)", "(\w+)", "', text)               # everybody who is not "human" has a voice in the councils
    assert sorted(n for n, kind in there if kind != "human") == sorted(oc.PLAN["learners"])
    assert sorted(n for n, kind in there if kind == "human") == sorted(oc.PLAN["yardsticks"])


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
