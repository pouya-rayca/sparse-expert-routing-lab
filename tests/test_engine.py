import subprocess

import numpy as np
import pytest

from experiments.oracle import solve, verify
from experiments.study import Design, run_engine, run_study


@pytest.fixture(scope="session")
def engine(tmp_path_factory):
    path = tmp_path_factory.mktemp("bin") / "routebench"
    subprocess.run(["go", "build", "-o", str(path), "./cmd/routebench"], check=True)
    return path


def test_against_highs(engine):
    assert verify(engine, 30, 7)["max_mass_gap"] <= 1e-7


def test_slot_count_primary():
    count, mass = solve(
        {
            "logits": [[8, 0, -1], [2, 0, 1]],
            "k": 1,
            "candidates": 2,
            "capacities": [1, 1, 0],
        }
    )
    assert count == 2
    assert mass < 0.5


def test_zero_noise(engine):
    d = Design(
        replicas=3,
        skews=[0.3],
        balances=[0],
        factors=[1],
        noise=0,
        steps=5,
        draws=50,
        tokens=16,
    )
    study = run_study(d, engine)
    assert len(study["observations"]) == 15
    for row in study["observations"]:
        assert row["changed"] == row["jaccard_loss"] == 0
    fifo = next(r for r in study["summary"] if r["policy"] == "fifo")
    assert fifo["difference_from_fifo"]["mass"] == {
        "mean": 0.0,
        "low": 0.0,
        "high": 0.0,
    }


def test_score_shift(engine):
    values = np.array([[0.2, 0.3, 0.1], [0.5, 0.9, 0.4], [0.4, 0.8, 0.2]])
    requests = [
        {
            "id": str(i),
            "logits": (values + shift).tolist(),
            "k": 2,
            "factor": 1.1,
            "policies": ["optimal"],
        }
        for i, shift in enumerate([0, 2000])
    ]
    a, b = run_engine(engine, requests).values()
    assert a["optimal"]["metrics"]["mass"] == pytest.approx(
        b["optimal"]["metrics"]["mass"]
    )
