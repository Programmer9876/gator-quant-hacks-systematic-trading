"""The learners on strategies (src/cme/alpha/learners.py) on made-up data: junk in the future changes nothing before it, the votes are
the best votes, and the positions given to the simulator are the positions it takes."""
import numpy as np
import pandas as pd
import pytest

from src.cme.alpha import learners as L

T, N, S, CUT = 1700, 5, len(L.STRATEGIES), 1500


def world(home, junk: bool = False) -> dict:
    """Everything tables() returns, made up; with junk every number after row CUT is another one."""
    home.mkdir(exist_ok=True)

    def noise(seed, *shape):
        x = np.random.default_rng(seed).normal(size=(T, *shape))
        if junk:
            x[CUT + 1:] = np.random.default_rng(seed + 100).normal(size=(T - CUT - 1, *shape)) * 2
        return x
    z = noise(1, N)
    z[:, 1] = 0.6 * z[:, 0] + 0.8 * z[:, 1]
    U = np.repeat(noise(2, S, N)[::5], 5, 0)[:T] / N**0.5                         # strategies that change once a week
    if junk:
        U[:CUT + 1] = world(home.parent / "true")["U"][:CUT + 1]
    r = np.zeros((T, S))
    r[2:] = np.einsum("tsj,tj->ts", U[:-2], z[2:])
    c = np.vstack([np.zeros(N), np.cumsum(z, 0)])
    y, k = np.zeros((T, N)), T - 1 - L.STEP
    y[:k] = c[2 + L.STEP:T + 1] - c[2:T + 1 - L.STEP]
    np.save(home / "U.npy", U)
    return {"home": str(home), "dates": pd.bdate_range("1986-01-01", periods=T), "sym": list("ABCDE"), "cls": ["X"] * N, "U": U, "z": z, "net": r, "y": y, "live": np.ones((T, N)),
            "cumz": np.cumsum(z, 0), "state": np.clip(pd.DataFrame(noise(3, len(L.GAUGES))).ewm(span=50).mean().to_numpy() * 5, -3, 3), "trade": np.full((T, N), 0.01),
            "rollcost": np.full((T, N), 0.02), "rolls": np.zeros((T, N)), "M": [M for _, M in L.correlations(z)]}


@pytest.fixture(scope="module")
def worlds(tmp_path_factory):
    h = tmp_path_factory.mktemp("learners")
    return world(h / "true"), world(h / "junk", True)


VOTES = {"kelly": lambda d: L.kelly(d), "momentum": lambda d: L.momentum(d), "hmm": lambda d: L.regimes(d, 3), "cluster": lambda d: L.regimes(d, 4, "kmeans")}


@pytest.mark.parametrize("name", VOTES)
def test_votes_do_not_know_the_future(worlds, name):
    a, b = (VOTES[name](d) for d in worlds)
    assert np.abs(a[:CUT + 1]).sum() > 0 and (a >= 0).all()
    np.testing.assert_allclose(a[:CUT + 1], b[:CUT + 1], rtol=1e-9)
    assert not np.allclose(a[CUT + 1:], b[CUT + 1:])


@pytest.mark.parametrize("kind", ["linear", "net", "seq", "attention", "boost", "quantile"])
def test_trained_learners_do_not_know_the_future(worlds, kind):
    if kind in ("linear", "net", "seq", "attention"):
        pytest.importorskip("torch")
    out = []
    for d in worlds:
        L._deep_inputs(d)
        fold = [f for f in L.folds(d["dates"]) if f[1] <= CUT][-1]
        assert fold[0] < CUT < fold[2]
        fn = L._trees if kind in ("boost", "quantile") else L._train
        _, a, _, _, x = fn((kind, d["home"], fold, 1, {"penalty": 1.0, "worst": 1.0, "steps": 5}))
        out.append(x[:CUT + 1 - a])
    np.testing.assert_allclose(out[0], out[1], rtol=1e-9, atol=1e-12)


def test_training_weeks_are_over():
    for fit in (1000, 1001, 1004, 1007):
        t = L.weeks(fit)
        assert t[-1] + 1 + L.STEP <= fit < t[-1] + 1 + 2 * L.STEP


def test_votes_are_the_best_votes():
    rng = np.random.default_rng(4)
    r, w0 = rng.normal(0.02, 0.1, (300, 6)), np.full(6, 1 / 6)
    A, b, k = r.T @ r, r.sum(0), 6 / 0.5**2
    goal = lambda w: b @ w - w @ A @ w / 2 - k * ((w - w0) ** 2).sum() / 2
    w = L._votes(A, b, w0, 0.5)
    assert all(goal(w) >= goal(np.maximum(w + rng.normal(0, 0.05, 6), 0)) for _ in range(500))


def test_a_clear_edge_gets_more_votes(worlds):
    d = dict(worlds[0])
    d["net"] = d["net"] * 0.05
    d["net"][:, 7] += 0.02
    w = L.kelly(d)
    assert w[-1, 7] > 3 * L.prior_weights()[7]


def test_the_simulator_takes_the_wanted_positions(worlds):
    d = worlds[0]
    P = d["U"][:, 3]
    f = L.to_forecast(P, d)
    for t in (800, 1200):
        x = np.linalg.solve(d["M"][t], f[t])
        if np.abs(f[t]).max() < 20:                                             # nothing was cut off
            assert np.corrcoef(x, P[t])[0, 1] > 1 - 1e-9


def test_hidden_markov_model_finds_the_states():
    rng = np.random.default_rng(5)
    s = np.repeat(rng.integers(0, 2, 40), 25)
    x = rng.normal(size=(1000, 2)) + np.where(s[:, None] == 1, 2.0, -2.0)
    m, C, Q, p0 = L.fit_hmm(x, 2)
    p = L._forward(L._gauss(x, m, C), Q, p0)[0]
    hit = (p.argmax(1) == s).mean()
    assert max(hit, 1 - hit) > 0.97 and Q.diagonal().min() > 0.8


def test_prior_and_lists():
    w = L.prior_weights()
    assert abs(w.sum() - 1) < 1e-12 and w[L.STRATEGIES.index("combo_all")] > 0.5 and len(set(L.STRATEGIES)) == S == 153


def test_the_same_trader_has_no_lead():
    x = pd.Series(np.random.default_rng(6).normal(0.0003, 0.006, 1000), index=pd.bdate_range("2000-01-03", periods=1000))
    assert L.difference(x, x, 50) == (0.0, 0.0, 0.0)
    assert L.difference(x + 0.001, x, 200)[1] > 0


def test_changes_of_the_champion_do_not_know_the_future(worlds):
    out = []
    for d in worlds:
        d = d | {"champion": np.clip(d["U"][:, 3] * 10, -20, 20)}
        out.append(L.second(d))
    for n in out[0]:
        np.testing.assert_allclose(out[0][n][:CUT + 1], out[1][n][:CUT + 1], rtol=1e-8, atol=1e-10, err_msg=n)
        assert not np.allclose(out[0][n][CUT + 1:], out[1][n][CUT + 1:])


def test_the_satellite_has_no_common_risk_with_the_champion(worlds):
    d = worlds[0]
    P = d["U"][:, 3]
    Q, t = L.satellite(P, d, 1.0) - P, 1200
    C = d["M"][t] * 2 - np.eye(N)
    assert abs(Q[t] @ C @ P[t]) < 1e-9 * np.abs(Q[t]).sum() and np.abs(Q[t]).sum() > 0
