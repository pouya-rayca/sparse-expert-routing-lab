"""Small exhaustive comparators bypass both internal bundle scoring and HiGHS."""

import itertools
from math import ceil

import numpy as np
import pytest

from topology import (
    Batch,
    Fabric,
    Placement,
    evaluate,
    fit_placement,
    optimize,
    reserve,
)
from topology.study import run, sample_batches, summarize


def brute_cost(batch, owners, routes, fabric, coalesce):
    total = 0.0
    for source, bundle in zip(batch.sources, routes, strict=True):
        destinations = [owners[i] for i in bundle]
        for host in set(destinations) if coalesce else destinations:
            if source != host:
                total += (
                    1
                    if fabric.racks[source] == fabric.racks[host]
                    else fabric.inter_rack_cost
                )
    return total


def brute_value(batch, plan, k, capacity, price):
    scores = np.exp(batch.logits)
    scores /= scores.sum(axis=1, keepdims=True)
    feasible = []
    bundles = list(itertools.combinations(range(batch.experts), k))
    for routes in itertools.product(bundles, repeat=batch.tokens):
        if max(np.bincount(np.ravel(routes))) > capacity:
            continue
        reward = sum(scores[t, e] for t, bundle in enumerate(routes) for e in bundle)
        traffic = brute_cost(batch, plan.owner, routes, plan.fabric, True)
        feasible.append((reward - price * traffic) / batch.tokens)
    return max(feasible)


@pytest.mark.parametrize("price", [0, 0.05, 0.4])
@pytest.mark.parametrize("k", [1, 2, 3])
def test_optimum_against_all_dispatches(price, k):
    f = Fabric((0, 1), 2)
    p = Placement.striped(f)
    for seed in range(3):
        rng = np.random.default_rng(seed)
        b = Batch(rng.normal(size=(3, 4)), rng.integers(2, size=3))
        cap = ceil(3 * k / 4)
        ref = brute_value(b, p, k, cap, price)
        optimal = optimize(b, p, k, cap, price)
        kwargs = {"k": k, "capacity": cap, "price": price}
        assert evaluate(b, p, optimal, **kwargs)["objective"] == pytest.approx(
            ref, abs=1e-7
        )
        online = reserve(b, p, **kwargs)
        assert evaluate(b, p, online, **kwargs)["objective"] <= ref + 1e-7


@pytest.mark.parametrize("mode", ["linear", "coalesced"])
def test_optimum_placement_against_all_balanced_permutations(mode):
    f = Fabric((0, 0, 1), 2)
    rng = np.random.default_rng(128)
    b = Batch(rng.normal(size=(15, 6)), rng.integers(3, size=15))
    labels = Batch(b.logits, b.sources, rng.integers(6, size=15))
    fit = fit_placement(b, f, 2, mode)
    assert np.array_equal(fit.owner, fit_placement(labels, f, 2, mode).owner)

    def score(owner):
        return brute_cost(b, owner, b.preferred(2), f, mode == "coalesced")

    assert score(fit.owner) == min(
        score(o) for o in set(itertools.permutations([0, 0, 1, 1, 2, 2]))
    )


def test_coalescing_and_return_direction():
    f = Fabric((0, 0, 1), 2, token_bytes=10)
    p = Placement(f, [0, 0, 1, 1, 2, 2])
    b = Batch(np.zeros((3, 6)), [0, 2, 0], [1, 1, 1])
    out = evaluate(b, p, [[4, 5], [2, 4], [0, 2]], k=2, capacity=2, price=0)
    assert out["traffic_bytes"] == [[0, 10, 10], [10, 0, 10], [10, 10, 0]]
    assert out["cross_rack_bytes"] == 40
    assert out["activation_bytes"] == 60
    assert out["saved_transfers"] == 1
    assert out["weighted_transfers"] == 3
    assert out["target_recall"] == 0


def test_reservations_prevent_last_token_starvation():
    # Naive choices {0,1}, {0,2}, {1,2} saturate three experts,
    # leaving two unused slots on the same expert for a k=2 dispatch.
    f = Fabric((0, 1), 2)
    b = Batch([[4, 3, 2, 1], [4, 2, 3, 1], [2, 4, 3, 1], [4, 3, 2, 1]], [0] * 4)
    routes = reserve(b, Placement.striped(f), 2, 2, 0.0)
    assert 3 in routes[2]
    assert np.array_equal(np.bincount(routes.ravel()), [2, 2, 2, 2])


def test_reserve_does_not_peek():
    rng = np.random.default_rng(11)
    first = rng.normal(size=(3, 6))
    p = Placement.striped(Fabric((0, 1, 2), 2))

    def dispatch():
        x = np.vstack((first, rng.normal(size=(7, 6))))
        batch = Batch(x, [0, 1, 2] + rng.integers(3, size=7).tolist())
        return reserve(batch, p, 3, 5, 0.05)[:3]

    assert np.array_equal(dispatch(), dispatch())


def test_large_search_refused():
    f = Fabric((0, 1, 2, 3), 4)
    b = Batch(np.ones((48, 16)), [0] * 48)
    with pytest.raises(ValueError, match="placement search"):
        fit_placement(b, f, 2, "coalesced")
    with pytest.raises(ValueError, match="bundle search"):
        optimize(b, Placement.striped(f), 8, 24, 0.01)


def test_shift_preserves_labels_logits():
    f = Fabric((0, 0, 1, 1), 2)
    _, b = sample_batches(f, 12, 1, 12)
    assert np.array_equal(b["matched"].logits, b["shifted"].logits)
    assert np.array_equal(b["matched"].labels, b["shifted"].labels)
    assert np.all((b["matched"].sources // 2) != (b["shifted"].sources // 2))


def test_summary_matching_and_missing_pairs():
    design = {
        "seed": 42,
        "fabric": {"racks": [0, 1], "slots": 2},
        "replicas": 2,
        "tokens": 4,
        "k": 2,
        "prices": [0, 0.1],
    }
    rows = run(design)
    results = summarize(rows, 4)
    assert len(results) == 24
    assert summarize(rows[::-1], 4) == results
    with pytest.raises(ValueError, match="duplicate"):
        summarize(rows + rows[:1], 4)
    with pytest.raises(ValueError, match="unpaired"):
        summarize(rows[1:], 4)


@pytest.mark.parametrize("bad", [[0.0, 1.0], [-1, 0], [True, False]])
def test_invalid_sources(bad):
    with pytest.raises(ValueError):
        Batch([[1, 2], [3, 4]], bad)


def test_impossible_assignments_and_capacity():
    f = Fabric([0, 1], 2)
    p = Placement.striped(f)
    b = Batch(np.ones((4, 4)), [0] * 4)
    with pytest.raises(ValueError, match="exactly"):
        Placement(f, [0, 0, 0, 1])
    with pytest.raises(ValueError, match="insufficient"):
        reserve(b, p, 2, 1, 0.1)
    with pytest.raises(ValueError, match="twice"):
        evaluate(b, p, [[0, 0]] * 4, k=2, capacity=10, price=0)
