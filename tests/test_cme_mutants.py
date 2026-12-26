"""Tests against planted faults: each of them failed on a small change of the code (a sign, a day, a dropped cost) that all other tests let pass."""
import math
import os

import numpy as np
import pandas as pd
import pytest

from src.cme import alpha_book as book, alpha_lab as lab, holdout

YEAR = 252


def noise(days: pd.DatetimeIndex, k: int, seed: int, edge: float = 0.0) -> pd.DataFrame:
    return pd.DataFrame(np.random.default_rng(seed).normal(edge, 0.006, (len(days), k)), index=days)


# ------------------------------------------------------------------------------------------------ the size of a strategy
def sized(r: np.ndarray, vol: float = 0.10, span: int = 63) -> np.ndarray:
    """target_volatility once more, day by day from its text."""
    q, out = 1 - 2 / (span + 1), np.full(len(r), np.nan)
    known = []                                                                     # size of the risk as known at every close
    for t in range(len(r)):
        past = r[:t + 1]
        moved = int((past != 0).sum())
        w = q ** np.arange(t, -1, -1)
        fast, whole = (w * past**2).sum() / w.sum(), (past**2).mean()
        known.append(math.sqrt(max(fast, whole, (past**2).sum() / moved / 9)) if moved >= 40 and t + 1 >= 40 else np.nan)
        if t >= 2:
            out[t] = r[t] / known[t - 2] * vol / math.sqrt(YEAR)
    return out


@pytest.mark.parametrize("busy", [1.0, 0.3, 0.04])
def test_target_volatility_a_second_time(busy):
    days, r = pd.bdate_range("2004-01-01", periods=1100), np.random.default_rng(7)
    x = np.where(r.random(1100) < busy, r.normal(0, 0.01, 1100) * np.exp(np.sin(np.arange(1100) / 70)), 0.0)
    np.testing.assert_allclose(lab.target_volatility(pd.Series(x, days)), sized(x), rtol=1e-10)


def test_make_book_a_second_time():
    """Members, then families, then the book: each step at 10% by what was known two days before. A family counts once."""
    days = pd.bdate_range("2004-01-01", periods=900)
    r = noise(days, 3, 1).set_axis(["a", "b", "c"], axis=1) * [1, 3, 0.2]
    r.iloc[:300, 2] = 0                                                            # c starts later: until then its family leaves the risk to the other
    member = {k: np.r_[np.full(s, np.nan), sized(r[k].to_numpy()[s:])] for k, s in (("a", 0), ("b", 0), ("c", 300))}
    first = sized(np.nan_to_num((member["a"] + member["b"]) / 2))
    second = np.r_[np.full(300, np.nan), sized(np.nan_to_num(member["c"][300:]))]
    # The days before the first size are missing, not zero: they belong to no average.
    mine = lab.target_volatility(pd.Series((member["a"] + member["b"]) / 2, days))
    whole = pd.concat([mine, lab.target_volatility(pd.Series(member["c"], days))], axis=1).mean(axis=1).dropna()
    pd.testing.assert_series_equal(book.make_book(r, [["a", "b"], ["c"]]), lab.target_volatility(whole).reindex(days), check_names=False)
    assert len(first) == len(second) == len(days)


# ------------------------------------------------------------------------------------------------ the verdict
def test_judge_a_second_time():
    """Alpha, its t-value with ten lags of memory (Newey, West), both halves and the loadings, from the formulas."""
    days = pd.bdate_range("2004-01-01", periods=1201)
    base = noise(days, len(lab.KNOWN), 1).set_axis(lab.KNOWN, axis=1)
    e = noise(days, 1, 2)[0].to_numpy()
    y = 0.0004 + e + 0.5 * np.r_[0, e[:-1]] + 0.7 * base["trend"].to_numpy() - 0.3 * base["put_plain"].to_numpy()
    d = lab.judge(pd.DataFrame({"x": y}, index=days), base=base).loc["x"]

    def fit(a, b):
        X = np.column_stack([np.ones(b - a), base.to_numpy()[a:b]])
        inv = np.linalg.inv(X.T @ X)
        beta = inv @ X.T @ y[a:b]
        u = y[a:b] - X @ beta
        s = np.zeros((X.shape[1],) * 2)
        for i in range(b - a):
            for j in range(max(0, i - 10), min(b - a, i + 11)):
                s += (1 - abs(i - j) / 11) * u[i] * u[j] * np.outer(X[i], X[j])
        return beta, u, beta[0] / math.sqrt((inv @ s @ inv)[0, 0])
    beta, u, t = fit(0, 1201)
    assert d["t"] == pytest.approx(t) and d["t1"] == pytest.approx(fit(0, 600)[2]) and d["t2"] == pytest.approx(fit(600, 1201)[2])
    assert d["alpha"] == pytest.approx(beta[0] / u.std() * YEAR**0.5)
    assert d["trend"] == pytest.approx(beta[1 + lab.KNOWN.index("trend")] * base["trend"].std() / y.std(ddof=1))
    assert d["half1"] == pytest.approx(y[:600].mean() / y[:600].std(ddof=1) * YEAR**0.5) and d["half2"] == pytest.approx(y[600:].mean() / y[600:].std(ddof=1) * YEAR**0.5)
    assert d["vol"] == pytest.approx(y.std(ddof=1) * YEAR**0.5)


def test_only_named_and_audited_variants_become_members(tmp_path, monkeypatch, capsys):
    """Rule 1 of the book: named by the author, not called broken by the auditor. No word of an auditor is no permission."""
    days = pd.bdate_range("1999-06-01", "2018-12-31")
    x = pd.concat([noise(days, 1, 10 + i, 0.0005)[0] for i in range(4)], axis=1).set_axis(["m.good", "m.broken", "m.unheard", "m.unnamed"], axis=1)
    for name, z in (("normal", x), ("cost", x * 0.99), ("delay", x * 0.98)):
        z.to_csv(tmp_path / f"{name}.csv")
    monkeypatch.setattr(book, "FOLDER", tmp_path)
    monkeypatch.setattr(book, "topics", lambda: ["m"])
    monkeypatch.setattr(book, "_module", lambda t: type("M", (), {"CANDIDATES": {"good": "", "broken": "", "unheard": ""}}))
    monkeypatch.setattr(book, "AUDIT", {"m.good": "sound", "m.broken": "broken", "m.unnamed": "sound"})
    monkeypatch.setattr(lab, "known", lambda *a: noise(days, len(lab.KNOWN), 1).set_axis(lab.KNOWN, axis=1))
    assert book.choose() == {"book": [["m.good"]]}
    assert pd.read_csv(tmp_path / "entry.csv", index_col=0)["in"].all() and "no word of an auditor yet: m.unheard" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------ the one test of the book, on made-up returns
@pytest.fixture
def test_bench(monkeypatch, tmp_path):
    """Everything `final` touches is made up: two strategies, the diary, the state of the code, the data."""
    days, diary = pd.bdate_range("2012-01-02", "2024-03-28"), []
    truth = {"edge": 0.0006, "changed": 0.0}

    def collect(end, names):
        diary.append(("collect", end, os.environ.get("CME_HOLDOUT")))
        x = pd.concat([noise(days, 1, 31)[0], noise(days, 1, 32)[0]], axis=1).set_axis(["a.x", "a.y"], axis=1) + truth["edge"]
        if end != book.DEV_END:
            x.iloc[1000, 1] += truth["changed"]
        return x.loc[:end].assign(**{"a.other": 0.5})

    def known(end=book.DEV_END):
        diary.append(("known", end, None))
        return noise(days, len(lab.KNOWN), 1).set_axis(lab.KNOWN, axis=1).loc[:end]
    monkeypatch.setenv("CME_HOLDOUT", "0")
    monkeypatch.setattr(book, "collect", collect)
    monkeypatch.setattr(lab, "known", known)
    monkeypatch.setattr(lab, "build", lambda end: diary.append(("build", end, os.environ.get("CME_HOLDOUT"))))
    monkeypatch.setattr(book, "BOOK", [["a.x"], ["a.y"]])
    monkeypatch.setattr(book, "FOLDER", tmp_path)
    monkeypatch.setattr(holdout, "FOLDER", tmp_path / "none")
    monkeypatch.setattr(holdout, "log", lambda: [])
    monkeypatch.setattr(holdout, "code_state", lambda: {"changed": [], "commit": "c", "code": "k"})
    monkeypatch.setattr(holdout, "_write", lambda e: diary.append((e["event"], e, os.environ.get("CME_HOLDOUT"))))
    return collect, truth, diary, tmp_path


@pytest.mark.parametrize("edge, word", [(0.0006, ": PASSED"), (0.0, "NOT PASSED"), (-0.0006, "NOT PASSED")])
def test_final_opens_the_years_once_and_judges_them_alone(test_bench, edge, word):
    collect, truth, diary, folder = test_bench
    truth["edge"] = edge
    out = book.final("main")["verdict"]
    # The diary: old years first, then the entry "started", and only then the lock is opened.
    assert [(e, x if isinstance(x, str) else x["window"], lock) for e, x, lock in diary] == [
        ("collect", "2018-12-31", "0"), ("started", "book_main", "0"), ("build", "2024-03-28", "1"), ("collect", "2024-03-28", "1"), ("known", "2024-03-28", None), ("finished", "book_main", "1")]
    assert diary[-1][1]["verdict"] == out and out[0].endswith(word)
    # Judged: the book as it runs on from 2018, from the first session of 2019 to the end.
    x = pd.read_csv(folder / "final_main.csv", index_col=0, parse_dates=True)
    whole = book.make_book(collect("2024-03-28", [])[["a.x", "a.y"]], [["a.x"], ["a.y"]])
    assert list(x) == ["the book", "a.x", "a.y"] and str(x.index[0].date()) == "2019-01-02" and str(x.index[-1].date()) == "2024-03-28"
    np.testing.assert_allclose(x["the book"], whole.loc["2019-01-02":], rtol=1e-12)
    v = whole.loc["2019-01-02":]
    assert f"net Sharpe {v.mean() / v.std() * YEAR**0.5:.2f} " in out[0]
    assert [f"  {y}: {100 * v.loc[str(y)].sum():+.1f}%" for y in range(2019, 2025)] == [s for s in out if s.startswith("  20")]


def test_final_gives_no_result_when_later_years_change_earlier_ones(test_bench):
    collect, truth, diary, folder = test_bench
    truth["changed"] = 1e-6
    with pytest.raises(SystemExit, match="up to 2018 change.*a.y"):
        book.final("main")
    assert diary[-1][0] == "finished" and diary[-1][1]["verdict"] == ["INVALID"] and diary[-1][1]["changed_before_2019"] == ["a.y"]
    assert not list(folder.iterdir())


# ------------------------------------------------------------------------------------------------ sold options in the account with borrowed money
def black(F: float, K: float, sd: float, D: float, put: bool) -> float:
    up = lambda x: 0.5 * math.erfc(-x / math.sqrt(2))                                 # noqa: E731
    d1 = math.log(F / K) / sd + sd / 2
    return D * (K * up(sd - d1) - F * up(-d1) if put else F * up(d1) - K * up(d1 - sd))


@pytest.mark.parametrize("kind", ["put", "covered", "spread"])
def test_an_option_sold_for_a_month_by_hand(kind, monkeypatch):
    """The index stands at 1000 (or falls to 900 on day 5), the VIX at 20, bills and dividends at 0. An option is sold at the close of day 0 and expires on day 21."""
    A = pytest.importorskip("src.cme.margin_account", exc_type=ImportError)
    days = pd.bdate_range("2004-01-01", periods=43)
    for low in (1000.0, 900.0):
        s = np.r_[np.full(5, 1000.0), np.full(38, low)]
        quotes = {"^GSPC": s, "^SP500TR": s * 2, "^VIX": np.full(43, 20.0), "^IRX": np.zeros(43)}
        monkeypatch.setattr(lab, "yahoo", lambda t, end: pd.DataFrame({"close": quotes[t]}, index=days))
        gain, need = A.option_book("2018-12-31", kind, 1.0, "broker", 0.1 if kind == "spread" else 0.0, level=0.9)
        sd = lambda K, F, left: 0.18 * max(1 - 0.10 * math.log(K / F) / (0.20 * math.sqrt(left / YEAR)), 0.7) * math.sqrt(left / YEAR)       # noqa: E731
        put = kind != "covered"
        price = lambda K, F, left: black(F, K, sd(K, F, left), 1.0, put)              # noqa: E731
        half = lambda p, at=1000: max(0.015 * p, 0.05 * at / 1000)                    # noqa: E731
        sold, bought = price(1000, 1000, 21), price(900, 1000, 21) if kind == "spread" else 0.0
        cost = half(sold) + (half(bought) if bought else 0.0)
        paid = 1000 - low                                                              # the put, or the shares without a call that is worth anything
        # The last day also pays the spread of the next sale, as a share of the index at that time.
        again = half(price(low, low, 21), low) + (half(price(0.9 * low, low, 21), low) if bought else 0.0)
        month = 1000 * (gain.iloc[:22].sum() + again / low)
        assert month == pytest.approx(sold - bought - cost - paid)
        # Day 4, one before the fall: the marks of 17 days to go.
        assert 1000 * gain.iloc[:5].sum() == pytest.approx(sold - bought - cost - price(1000, 1000, 17) + (price(900, 1000, 17) if bought else 0.0))
        K = {"put": 200.0, "covered": 250.0, "spread": 100 - price(1000, 1000, 17) + (price(900, 1000, 17) if bought else 0.0)}[kind]
        assert 1000 * need.iloc[4] == pytest.approx(K)
        # The exchange's margin: the worst of 14 cases, prices from -8% to +6% and volatility a quarter lower or higher.
        after = lambda K, m, v: black(1000 * (1 + m), K, v * sd(K, 1000 * (1 + m), 17), 1.0, put)      # noqa: E731
        cases = [after(1000, m, v) - price(1000, 1000, 17) - ((after(900, m, v) - price(900, 1000, 17)) if bought else 0.0) - (1000 * m if kind == "covered" else 0.0)
                 for m in (-0.08, -0.16 / 3, -0.08 / 3, 0, 0.02, 0.04, 0.06) for v in (0.75, 1.25)]
        scan = A.option_book("2018-12-31", kind, 1.0, "scan", 0.1 if kind == "spread" else 0.0, level=0.9)[1]
        assert 1000 * scan.iloc[4] == pytest.approx(max(cases))
    if kind == "put":                                                                  # after the fall: a fifth of 900 while the put is in the money
        assert 1000 * need.iloc[10] == pytest.approx(180)
