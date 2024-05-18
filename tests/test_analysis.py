import numpy as np
import pytest

from experiments.analysis import summarize, token_metrics
from experiments.study import Design
from experiments.training import Population, objective, train


@pytest.mark.parametrize("balance", [0, 0.4, 2])
def test_gradient(balance):
    rng = np.random.default_rng(99)
    w = rng.normal(size=(4, 3))
    x, y = Population.create(3, 3, rng).sample(40, 0.3, rng)
    _, grad, _ = objective(w, x, y, balance)
    for pos in np.ndindex(*w.shape):
        h = np.zeros_like(w)
        h[pos] = 1e-5
        a, b = [objective(candidate, x, y, balance)[0] for candidate in (w + h, w - h)]
        assert grad[pos] == pytest.approx((a - b) / 2e-5, abs=1e-8)


def test_stable_and_deterministic():
    rng = np.random.default_rng(7)
    x, y = Population.create(4, 5, rng).sample(90, 0.2, rng)
    w = np.zeros((6, 4))
    _, history = train(x, y, w, 0.25, 40)
    assert history[0]["objective"] > history[-1]["objective"]
    assert np.all(w == 0)
    assert history == train(x, y, w, 0.25, 40)[1]


def test_both_empty_count_as_unchanged():
    stats = token_metrics({"experts": [[], [1, 2]]}, {"experts": [[], [0, 1]]}, [0, 2])
    assert stats["changed"] == 0.5
    assert stats["jaccard_loss"] == pytest.approx(1 / 3)
    assert stats["target_recall"] == 0.5


@pytest.mark.parametrize(
    "invalid",
    [
        {"skews": [1.1]},
        {"replicas": 1},
        {"step": 0},
        {"policies": ["fallback"]},
        {"k": 7},
        {"draws": 0},
        {"balances": [1, 1]},
    ],
)
def test_design(invalid):
    with pytest.raises((ValueError, TypeError)):
        Design(**invalid).validate()


def test_missing_pairs():
    record = {"replica": 0, "policy": "fifo", "balance": 0, "factor": 1, "skew": 0.2}
    with pytest.raises(ValueError, match="unpaired"):
        summarize(
            [record, record | {"replica": 1}, record | {"policy": "optimal"}], 10, 1
        )
