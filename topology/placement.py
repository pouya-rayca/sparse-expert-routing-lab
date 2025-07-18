"""Place experts using only the calibration demand and host topology."""

from collections.abc import Iterator
from itertools import combinations
from math import comb

import numpy as np
from scipy.optimize import linear_sum_assignment

from .fabric import Batch, Fabric, Placement


def count_placements(fabric: Fabric) -> int:
    """Number of balanced placements after quotienting local slot permutations."""
    total = 1
    for left in range(fabric.experts, 0, -fabric.slots):
        total *= comb(left, fabric.slots)
    return total


def _placements(fabric: Fabric) -> Iterator[Placement]:
    owner = np.empty(fabric.experts, dtype=np.int64)

    def visit(host, remaining):
        if host == fabric.hosts - 1:
            owner[list(remaining)] = host
            yield Placement(fabric, owner)
            return
        for group in combinations(remaining, fabric.slots):
            owner[list(group)] = host
            yield from visit(host + 1, tuple(i for i in remaining if i not in group))

    yield from visit(0, tuple(range(fabric.experts)))


def fit_placement(
    calibration: Batch, fabric: Fabric, k: int, method: str, *, limit: int = 10000
) -> Placement:
    """Fit from unconstrained top-k preferences, never from response labels.

    Linear assignment prices every remote expert separately. Enumeration
    prices each distinct destination once, capturing token co-activation.
    """
    fabric.validate(calibration)
    preferences = calibration.preferred(k)
    cost = fabric.cost
    if method == "linear":
        counts = np.zeros((fabric.hosts, fabric.experts))
        np.add.at(counts, (calibration.sources[:, None], preferences), 1)
        slots = np.repeat(np.arange(fabric.hosts), fabric.slots)
        matrix = (counts.T @ cost)[:, slots]
        experts, chosen = linear_sum_assignment(matrix)
        owner = np.empty(fabric.experts, dtype=np.int64)
        owner[experts] = slots[chosen]
        return Placement(fabric, owner)
    if method != "coalesced":
        raise ValueError("method must be linear or coalesced")
    if type(limit) is not int or count_placements(fabric) > limit:
        raise ValueError("balanced placement search exceeds limit")

    def score(p):
        dest = np.sort(p.owner[preferences], axis=1)
        first = np.ones_like(dest, dtype=bool)
        first[:, 1:] = dest[:, 1:] != dest[:, :-1]
        return float(cost[calibration.sources[:, None], dest][first].sum())

    return min(_placements(fabric), key=score)
