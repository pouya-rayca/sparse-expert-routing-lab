"""Capacity-constrained routing over distinct k-expert bundles."""

from dataclasses import dataclass
from itertools import combinations
from math import comb, isfinite

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .fabric import Batch, Indices, Matrix, Placement


@dataclass(frozen=True)
class _Options:
    bundles: Indices
    rewards: Matrix


def _options(batch, placement, k, capacity, price, max_variables):
    f = placement.fabric
    f.validate(batch)
    if type(k) is not int or not 1 <= k <= batch.experts:
        raise ValueError("invalid fanout")
    if type(capacity) is not int or capacity * batch.experts < batch.tokens * k:
        raise ValueError("insufficient total capacity for full dispatch")
    if not isfinite(price) or price < 0:
        raise ValueError("price must be finite and nonnegative")
    count = comb(batch.experts, k)
    if count * batch.tokens > max_variables or count * k > 500000:
        raise ValueError("bundle search exceeds size budget")
    bundles = np.asarray(list(combinations(range(batch.experts), k)), dtype=np.int64)
    hosts = np.sort(placement.owner[bundles], axis=1)
    first = np.ones_like(hosts, dtype=bool)
    first[:, 1:] = hosts[:, 1:] != hosts[:, :-1]
    mass = batch.probabilities
    costs = f.cost
    rewards = np.zeros((batch.tokens, count))
    # Loop over the small fanout dimension to avoid a T x bundles x k tensor.
    for j in range(k):
        rewards += mass[:, bundles[:, j]]
        rewards -= price * costs[batch.sources[:, None], hosts[:, j]] * first[:, j]
    return _Options(bundles, rewards)


def reserve(
    batch: Batch,
    placement: Placement,
    k: int,
    capacity: int,
    price: float,
    *,
    max_variables: int = 100000,
) -> Indices:
    """Online policy with a feasibility reservation for unseen tokens.

    Every token can reach every expert. With h future tokens, the remaining
    slots usable on expert e are min(h, residual[e]). Any deficiency at h
    makes full dispatch impossible. Sufficiency follows because the sum of
    these minima divided by h is nonincreasing in h. The same check thus
    holds for every subset of future tokens (capacitated Hall condition).
    Only the current token's probabilities are used in each decision.
    """
    options = _options(batch, placement, k, capacity, price, max_variables)
    remaining = np.full(batch.experts, min(capacity, batch.tokens), dtype=int)
    routes = np.empty((batch.tokens, k), dtype=np.int64)
    for i, score in enumerate(options.rewards):
        future = batch.tokens - i - 1
        for index in np.argsort(-score, kind="stable"):
            bundle = options.bundles[index]
            if not np.all(remaining[bundle] > 0):
                continue
            remaining[bundle] -= 1
            if np.minimum(remaining, future).sum() >= future * k:
                routes[i] = bundle
                break
            remaining[bundle] += 1
        else:
            raise RuntimeError("reservation invariant violated")
    return routes


def optimize(
    batch: Batch,
    placement: Placement,
    k: int,
    capacity: int,
    price: float,
    *,
    max_variables: int = 100000,
    seconds: float = 15.0,
) -> Indices:
    """Offline mixed-integer optimum conditional on a fixed placement.

    Binary variable x[t,b] accepts bundle b for token t. The token row
    sums to one. Each expert's row sums over bundles containing that
    expert. No approximate incumbent is returned after a timeout.
    """
    if not isfinite(seconds) or seconds <= 0:
        raise ValueError("seconds must be a positive finite number")
    options = _options(batch, placement, k, capacity, price, max_variables)
    n, m = options.rewards.shape
    if n * m * (k + 1) > 3000000:
        raise ValueError("sparse constraint budget exceeded")
    token = np.repeat(np.arange(n), m)
    expert = np.tile(options.bundles, (n, 1)) + n
    rows = np.column_stack([token, expert]).ravel()
    cols = np.repeat(np.arange(n * m), k + 1)
    matrix = coo_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(n + batch.experts, n * m)
    ).tocsc()
    lower = np.r_[np.ones(n), np.zeros(batch.experts)]
    upper = np.r_[np.ones(n), np.full(batch.experts, min(capacity, n))]
    fit = milp(
        -options.rewards.ravel(),
        integrality=np.ones(n * m),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(matrix, lower, upper),
        options={"time_limit": seconds, "mip_rel_gap": 0.0},
    )
    if not fit.success:
        raise RuntimeError(f"offline optimum unavailable: {fit.message}")
    x = fit.x.reshape(n, m)
    selected = np.argmax(x, axis=1)
    if not np.allclose(x, np.round(x), atol=1e-6) or not np.allclose(x.sum(1), 1.0):
        raise ArithmeticError("solver returned a nonintegral or incomplete dispatch")
    routes = options.bundles[selected]
    if np.bincount(routes.ravel()).max() > capacity:
        raise ArithmeticError("rounded optimum violates capacity")
    return routes
