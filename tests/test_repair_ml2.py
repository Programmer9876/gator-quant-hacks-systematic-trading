"""
Regression tests for the second round of repairs of the machine-learning step (strategy audit, December 2026):
  - the defects the authors had marked as "expected failure" in both trainers, src/ml/trainer_py.py and cpp/ml_trainer,
  - the model hook of the bot, src/bot/strategy.py,
  - a check of the trade table in src/step7_train.py.

Small made-up inputs, no private data, no network. Every test fails on the code before the repair (where only the C++
trainer was wrong: if it is built). The names in brackets are the audit's finding numbers.

Run:  python -m pytest tests/test_repair_ml2.py -q
"""
import src  # noqa: F401  (memory guard - project rule)

import datetime
import math
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import src.bot.strategy as strategy
import src.step7_train as s7
from src.config import ROOT
from src.lib import calendar as cal
from src.lib.costs import CostModel
from src.lib.engine import LegSpec, Trade, run_trades
from src.lib.prices import PriceStore
from src.ml import compare_py_cpp as cmp
from src.ml import trainer_py

PROGRAMS = ["python"] + (["cpp"] if cmp.find_cpp_binary() else [])
CONFIG = "min_train=4\nmodel=ridge\nlambda=0.1\nn_threads=1\n"
COLUMNS = ["row_id", "decision_ts", "target_end", "y", "f0"]


# ---------------------------------------------------------------------------------------------
# both trainers on the same files
# ---------------------------------------------------------------------------------------------
def ask(args, table):
    """The file `table` that the trainers write for these arguments, or None if they refuse them. The C++ trainer is asked
    too when it is built, and must say the same."""
    answers = []
    for program in PROGRAMS:
        table.unlink(missing_ok=True)
        if program == "cpp":
            r = cmp.run_cpp_trainer(args, timeout=60)
            assert r["ok"] or (r["returncode"] == 1 and "Error" in r["stderr"]), r               # refused, not crashed
            refused = not r["ok"]
        else:
            try:
                trainer_py.main(args)
                refused = False
            except (ValueError, SystemExit):              # SystemExit: refused by the reader of the command line
                refused = True
        answers.append(None if refused else pd.read_csv(table, float_precision="round_trip"))
    if len(answers) == 2:
        assert (answers[0] is None) == (answers[1] is None), "one trainer accepts what the other one refuses"
        if answers[0] is not None:
            pd.testing.assert_frame_equal(answers[0], answers[1], check_dtype=False, rtol=1e-9, atol=1e-12)     # "1.0" and "1"
    return answers[0]


def series_file(path, values):
    path.write_text("x\n" + "".join("\n" if v != v else f"{v}\n" for v in values), encoding="utf-8")       # NaN: a blank line
    return path


def bootstrap(folder, values, reps=20, seed=1):
    return ask(cmp.bootstrap_args(series_file(folder / "r.csv", values), 5, reps, seed, folder / "b.csv"), folder / "b.csv")


def permtest(folder, x, y, reps=99):
    """r_obs and p_value."""
    files = series_file(folder / "x.csv", x), series_file(folder / "y.csv", y)
    return ask(cmp.permtest_args(*files, reps, 1, folder / "q.csv"), folder / "q_summary.csv")


def dataset(cells=(), columns=COLUMNS):
    """Twelve made-up months as the text of a data file; cells = {(row, column): text} replaces single cells."""
    rows = [[f"m{i}", f"2020-{i + 1:02d}-01", f"2020-{i + 1:02d}-20", f"{0.01 * math.sin(3 * i):.4f}", f"{math.cos(2 * i):.4f}"]
            for i in range(12)]
    for (i, column), text in dict(cells).items():
        rows[i][COLUMNS.index(column)] = text
    return "".join(",".join(row) + "\n" for row in [columns, *rows])


def walkforward(folder, data=None, config=CONFIG):
    """The predictions for this data file and these settings."""
    (folder / "d.csv").write_text(dataset() if data is None else data, encoding="utf-8")
    (folder / "c.txt").write_text(config, encoding="utf-8")
    return ask(cmp.walkforward_args(folder / "d.csv", folder / "c.txt", folder / "p.csv", folder / "k.csv"), folder / "p.csv")


# ---------------------------------------------------------------------------------------------
# statistics that do not exist
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n", [50, 20_000])
def test_a_constant_series_has_no_sharpe_ratio(tmp_path, n):
    """[ST-03] The computed deviation of fifty times 0.1 is 1e-17, not 0. The Sharpe ratio was 1e16 instead of undefined."""
    constant = bootstrap(tmp_path, [0.1] * n)
    assert constant["sharpe"].isna().all() and constant["mean"].tolist() == pytest.approx([0.1] * 20)
    varied = bootstrap(tmp_path, [0.1, 0.1 + 1e-9] * (n // 2))                 # a small but real variation still counts
    assert np.isfinite(varied["sharpe"]).all()


def test_a_constant_strategy_never_wins_the_selection_of_the_pbo(tmp_path):
    """[ST-03] With a Sharpe ratio of 1e16 it won every in-sample selection and set the overfitting probability alone. It must
    count like a strategy that never trades."""
    returns = np.random.default_rng(2).normal(0.001, 0.01, (64, 4))

    def pbo(constant):
        pd.DataFrame(np.column_stack([returns, np.full(64, constant)])).to_csv(tmp_path / "m.csv", index=False)
        args = cmp.pbo_args(tmp_path / "m.csv", 8, tmp_path / "l.csv")
        return pd.concat([ask(args, tmp_path / "l.csv"), ask(args, tmp_path / "l_summary.csv")], axis=1)

    never_trades = pbo(0.0)
    for constant in (0.1, -0.003, 1e-7):
        pd.testing.assert_frame_equal(pbo(constant), never_trades)


def test_a_constant_series_gets_no_p_value(tmp_path):
    """[ST-03] No permutation counted as "at least as extreme as nothing", so data without any information got
    p = 1 / (reps + 1), the most significant value there is."""
    x = np.random.default_rng(4).normal(size=30)
    for constant in (0.1, 0.0):
        for pair in ((x, [constant] * 30), ([constant] * 30, x)):
            assert permtest(tmp_path, *pair).isna().all(axis=None), (constant, pair)
    assert permtest(tmp_path, x, x)["p_value"].tolist() == [0.01]              # an ordinary pair keeps its p-value


def test_too_little_data_and_zero_repetitions_are_refused(tmp_path):
    """[ST-03] The C++ trainer stopped with an error, the Python trainer wrote a table without numbers, or p = 1."""
    x, gap = list(np.random.default_rng(5).normal(size=6)), float("nan")
    assert permtest(tmp_path, x, x[::-1]) is not None and bootstrap(tmp_path, x) is not None
    assert permtest(tmp_path, [x[0], x[1], gap, gap, gap, gap], [gap, x[1], x[2], x[3], x[4], x[5]]) is None       # one pair
    assert permtest(tmp_path, x, x[:5]) is None
    assert permtest(tmp_path, x, x[::-1], reps=0) is None
    assert bootstrap(tmp_path, x, reps=0) is None


# ---------------------------------------------------------------------------------------------
# training rows from the future
# ---------------------------------------------------------------------------------------------
def test_a_training_row_from_the_future_is_refused(tmp_path):
    """[ST-03] A negative embargo, or a target that ends before its own decision, lets the model learn from returns that did
    not exist yet. Both trainers accepted both."""
    assert walkforward(tmp_path, config=CONFIG + "embargo_days=0\n")["status"].tolist() == ["too_few"] * 4 + ["ok"] * 8
    assert walkforward(tmp_path, config=CONFIG + "embargo_days=-1\n") is None
    decision = "2020-06-01"
    assert walkforward(tmp_path, dataset({(5, "target_end"): decision})) is not None
    assert walkforward(tmp_path, dataset({(5, "target_end"): "2020-05-31"})) is None
    assert walkforward(tmp_path, dataset({(5, "target_end"): "2020-05-31", (5, "y"): ""})) is None


def test_a_month_without_a_return_yet_needs_no_end_date(tmp_path):
    """[ST-03] The Python trainer stopped at a blank target_end. Such a month is predicted, but nothing is learned from it."""
    blank = walkforward(tmp_path, dataset({(i, c): "" for i in (6, 11) for c in ("y", "target_end")}))
    dated = walkforward(tmp_path, dataset({(i, "y"): "" for i in (6, 11)}))
    pd.testing.assert_frame_equal(blank, dated)
    assert blank["pred"][4:].notna().all() and blank["n_train"].tolist() == [0, 1, 2, 3, 4, 5, 6, 6, 7, 8, 9, 10]
    assert walkforward(tmp_path, dataset({(11, "target_end"): ""})) is None                  # a return without its end date


# ---------------------------------------------------------------------------------------------
# input files: refuse what the two trainers would read differently
# ---------------------------------------------------------------------------------------------
def test_only_plain_numbers_and_dates_are_read(tmp_path):
    """[ST-03, ST-18] Python's float() takes "1_0", digits of other alphabets and a no-break space, the C library takes
    hexadecimal numbers. The two trainers read the same file differently."""
    for cell in ("1.5", " +1.5\t", "1.", ".5", "15E-1", "inf", "NaN", ""):
        assert walkforward(tmp_path, dataset({(5, "f0"): cell})) is not None, cell
    for cell in ("1_0", "0x1p3", "0x8", "nan(7)", "\u0661", "\uff11.5", "\u00a01.5", "1.5\u00a0", "\u22121.5", "1.5x", "1 5", "e5", "."):
        assert walkforward(tmp_path, dataset({(5, "f0"): cell})) is None, cell
        assert walkforward(tmp_path, dataset({(5, "y"): cell})) is None, cell
    assert walkforward(tmp_path, dataset({(5, "decision_ts"): " 2020-06-01 "})) is not None
    for day in ("2020-6-01", "2020-06-1", "2020-13-01", "2020-00-01", "2020-06-00", "2020-06-32", "20-06-01", "02020-06-01",
                "2020/06/01", "2020-06-01T00:00", "2020-06-0\u0661", "\u00a02020-06-01", "+020-06-01", ""):
        assert walkforward(tmp_path, dataset({(5, "decision_ts"): day, (5, "target_end"): "2020-06-20"})) is None, day


def test_a_setting_that_cannot_be_read_is_refused(tmp_path):
    """[ST-03] The Python trainer replaced it by the default value, or read it in its own way, without a word."""
    good = walkforward(tmp_path)
    for more in ("# a comment\n\n", "a_key_of_tomorrow=1\n", " lambda = 0.1 \n", "lambda=7\nlambda=0.1\n", "lambda_grid=0.1,1,\n"):
        pd.testing.assert_frame_equal(walkforward(tmp_path, config=CONFIG + more), good)
    for more in ("lambda 0.1\n", "lambda=\n", "lambda=0x1p3\n", "lambda=1_0\n", "lambda=\u0661\n", "min_train=4.0\n", "min_train=1_0\n",
                 "min_train=99999999999\n", "inner_cv=2\n", "inner_cv=yes\n", "lambda_grid=0.1,,1\n", "lambda_grid=\n", "model=Ridge\n",
                 "model=lasso\nmodel=ridge\n", "gbm_min_leaf=0\n"):
        assert walkforward(tmp_path, config=CONFIG + more) is None, more
    assert walkforward(tmp_path, config=CONFIG.replace("model=ridge\n", "")) is None


def test_the_first_setting_survives_a_byte_order_mark(tmp_path):
    """[ST-03] Some Windows editors put an invisible mark in front of the first key. Both trainers did not know the key then,
    and used the default: here 36 training months instead of 4, so nothing was predicted."""
    pd.testing.assert_frame_equal(walkforward(tmp_path, config="\ufeff" + CONFIG), walkforward(tmp_path))


def test_quoted_cells_are_refused(tmp_path):
    """[ST-03] The Python trainer removed the quotes, the C++ trainer kept them as part of the cell and cut at the comma inside."""
    everything = "\n".join(",".join(f'"{c}"' for c in line.split(",")) for line in dataset().splitlines())
    for data in (dataset({(5, "row_id"): '"m5"'}), dataset({(5, "row_id"): '"June, 2020"'}), dataset({(5, "f0"): '"1.5"'}), everything):
        assert walkforward(tmp_path, data) is None
    assert bootstrap(tmp_path, ['"0.01"', "0.02", "0.03", "-0.01", "0.02", "0.0"]) is None


def test_a_seed_counts_by_its_low_64_bits(tmp_path):
    """[ST-03] The description says so; the C++ trainer refused a seed beyond 64 bits. Python also read "5_0" as 50."""
    x = np.random.default_rng(6).normal(size=30)
    five = bootstrap(tmp_path, x, seed=5)
    for seed in (5 + 2 ** 64, 5 - 2 ** 64, 5 + 3 * 2 ** 70, "+5", "005"):
        pd.testing.assert_frame_equal(bootstrap(tmp_path, x, seed=seed), five)
    assert not bootstrap(tmp_path, x, seed=6).equals(five)
    for seed in ("5_0", "5.0", "0x5", "5e0", "five", ""):
        assert bootstrap(tmp_path, x, seed=seed) is None, seed


# ---------------------------------------------------------------------------------------------
# the text encoding of the computer
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("encoding", ["utf-8", "cp1252"])
def test_the_letters_of_a_file_do_not_depend_on_the_computer(tmp_path, encoding):
    """[ST-18] Python read and wrote in the encoding of the computer it ran on. On one with another encoding an accented row id
    stopped the trainer or came out as other letters. The C++ trainer passes the bytes through, and so must Python."""
    text = dataset({(5, "row_id"): "caf\u00e9"}, COLUMNS[:4] + ["temp\u00e9rature"])
    (tmp_path / "d.csv").write_bytes(text.encode(encoding))
    (tmp_path / "c.txt").write_bytes(("# r\u00e9glages\n" + CONFIG).encode(encoding))
    args = cmp.walkforward_args(tmp_path / "d.csv", tmp_path / "c.txt", tmp_path / "p.csv", tmp_path / "k.csv")
    commands = [[sys.executable, "-m", "src.ml.trainer_py"]] + [[str(cmp.find_cpp_binary())] for p in PROGRAMS if p == "cpp"]
    plain = {**os.environ, "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0", "LC_ALL": "C", "LANG": "C"}       # an ASCII computer
    for command in commands:
        for name in ("p.csv", "k.csv"):
            (tmp_path / name).unlink(missing_ok=True)
        r = subprocess.run(command + args, cwd=ROOT, env=plain, capture_output=True, timeout=60)
        assert r.returncode == 0, r.stderr[-500:]
        predictions, slopes = (tmp_path / "p.csv").read_bytes(), (tmp_path / "k.csv").read_bytes()
        assert predictions.splitlines()[6].startswith("caf\u00e9,2020-06-01,".encode(encoding))
        assert slopes.splitlines()[0] == "row_id,b0,temp\u00e9rature".encode(encoding)


def test_a_message_with_unknown_letters_is_reported_not_raised():
    """[ST-18] A refusal shows the bad cell. If the computer's encoding does not know its letters, the caller crashed."""
    r = cmp._run_subprocess([sys.executable, "-c", r"import sys; sys.stderr.buffer.write(b'bad cell \xff'); sys.exit(1)"], timeout=30)
    assert not r["ok"] and r["returncode"] == 1 and r["stderr"].startswith("bad cell")


# ---------------------------------------------------------------------------------------------
# the model hook of the bot
# ---------------------------------------------------------------------------------------------
class Model:
    """A stand-in for a trained model: always a position of 1. It has exactly the attributes it is given."""
    def __init__(self, **attributes):
        self.__dict__.update(attributes)

    def predict_weight(self, factors):
        return 1.0


def trade(info, sleeve="A"):
    return Trade(sleeve=sleeve, signal_month="2019-05", info_ts=pd.Timestamp(info, tz="America/New_York"),
                 exit_rule=("hold_days", 5), weight=0.5, meta={})


def weights(trades, model):
    return [t.weight for t in strategy._apply_model(trades, pd.Timestamp("2019-07-01"), model)[0]]


@pytest.mark.parametrize("attributes", [{}, {"trained_through": None}, {"trained_through": pd.NaT}, {"trained_through": float("nan")},
                                        {"trained_through": "2019-01-31"}, {"trained_through": 20190131}], ids=str)
def test_a_model_that_does_not_say_when_it_was_trained_is_refused(monkeypatch, attributes):
    """[ST-02] The bot took every model and never asked what it had been trained on."""
    monkeypatch.setattr(strategy, "factors_as_of", lambda ts: pd.Series({"x": 1.0}))
    for trades in ([trade("2019-06-20 17:00")], [trade("2019-06-20 17:00", "B")], []):       # also on a day without a sleeve A trade
        with pytest.raises(ValueError, match="trained_through"):
            weights(trades, Model(**attributes))


def test_a_model_may_only_predict_trades_after_its_last_training_target(monkeypatch):
    """[ST-02] A model trained on the whole sample would have traded that same sample in a replay, with its answers known."""
    monkeypatch.setattr(strategy, "factors_as_of", lambda ts: pd.Series({"x": 1.0}))
    trades = [trade("2019-06-20 17:00"), trade("2019-04-18 17:00", "B")]                     # only sleeve A uses the model
    for day in (pd.Timestamp("2019-06-19"), datetime.date(2019, 6, 19), pd.Timestamp("2019-06-19 23:59", tz="America/New_York")):
        assert weights(trades, Model(trained_through=day)) == [1.0, 0.5], day
    for day in (pd.Timestamp("2019-06-20"), datetime.date(2019, 6, 20), pd.Timestamp("2019-06-21"), pd.Timestamp("2024-12-31")):
        with pytest.raises(ValueError, match="2019-05 trade"):
            weights(trades, Model(trained_through=day))


# ---------------------------------------------------------------------------------------------
# step 7: the trade table of the engine
# ---------------------------------------------------------------------------------------------
def test_a_trade_that_ends_on_its_entry_day_is_accepted_if_a_stock_stopped_trading(tmp_path):
    """[note of the first round] The engine closes a trade at the last bar of a leg that stops trading. If that is the entry day,
    step 7 stopped with an error instead of using the result of that day."""
    entry, days = pd.Timestamp("2019-06-21"), cal.trading_days("2019-05-01", "2019-07-31")
    prices = pd.concat([pd.DataFrame({"date": days, "ticker": ticker, "open": 50.0, "high": 52.0, "low": 49.0, "close": 50.0 + i,
                                      "adj_close": 50.0 + i, "volume": 2e6, "dollar_volume": 1e8})
                        for i, ticker in enumerate(["MGM", "RRR", "BYD"])])
    prices = prices[(prices["ticker"] != "BYD") | (prices["date"] <= entry)]
    legs = LegSpec(long_basket=["MGM"], hedge=["RRR", "BYD"], hedge_mode="dollar")
    planned = Trade("A", "2019-05", pd.Timestamp("2019-06-21 09:30", tz="America/New_York"), ("close_on", pd.Timestamp("2019-07-12")), 1.0, {})
    with pytest.warns(UserWarning, match="BYD has no prices after that day"):
        result = run_trades([planned], legs, PriceStore(daily=prices, minute={}), CostModel(half_spread_bps={"MGM": 1.0}))
    result.trades.to_csv(tmp_path / "trades_A.csv", index=False)

    table = s7.read_trade_table(tmp_path / "trades_A.csv")
    assert table["d0"].tolist() == table["d1"].tolist() == [entry]
    target = s7.unit_weight_table(table).loc["2019-05"]
    assert target["y_gross"] == pytest.approx(-0.03) and target["y_net"] < target["y_gross"]
    # every other trade without a night is still an error
    for wrong in (table.assign(exit_at="close"), table.assign(exit_at="open"), table.drop(columns="exit_at"),
                  table.assign(d1=entry - pd.Timedelta(days=1))):
        with pytest.raises(ValueError, match="on or before its entry day"):
            s7.read_trade_table(wrong)
