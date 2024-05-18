"""Cross-check the routing objective with a two-stage linear program."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix
from scipy.special import softmax

from .study import run_engine


def solve(request):
    """Solve the bipartite flow relaxation using HiGHS and all edge variables."""
    logits = np.asarray(request["logits"], dtype=float)
    n, e = logits.shape
    if n * e > 20000:
        raise ValueError("use a smaller LP validation batch")
    k = request["k"]
    width = request.get("candidates") or e
    allowed = np.zeros_like(logits)
    indices = np.argsort(-logits, axis=1, kind="stable")[:, :width]
    np.put_along_axis(allowed, indices, 1, axis=1)
    probs = softmax(logits / (request.get("temperature") or 1), axis=1)
    if "capacities" in request:
        caps = np.array(request["capacities"])
    else:
        caps = np.full(e, min(n, np.ceil(request["factor"] * n * k / e)))
    cols = np.arange(n * e)
    node_ids = np.concatenate([cols // e, n + cols % e])
    incidence = coo_matrix(
        (np.ones(n * e * 2), (node_ids, np.tile(cols, 2))), shape=(n + e, n * e)
    ).tocsr()
    options = {
        "bounds": np.column_stack([np.zeros(n * e), allowed.ravel()]),
        "A_ub": incidence,
        "b_ub": np.r_[np.full(n, k), caps],
        "method": "highs",
    }
    first = linprog(-np.ones(n * e), **options)
    if not first.success:
        raise RuntimeError(first.message)
    slots = round(-first.fun)
    second = linprog(
        -probs.ravel(), A_eq=csr_matrix(np.ones((1, n * e))), b_eq=[slots], **options
    )
    if not second.success:
        raise RuntimeError(second.message)
    return slots, float(-second.fun / n)


def verify(engine: Path, trials: int, seed: int):
    rng = np.random.default_rng(seed)
    requests = []
    for i in range(trials):
        n = int(rng.integers(2, 15))
        e = int(rng.integers(2, 9))
        k = int(rng.integers(1, e + 1))
        logits = rng.normal(size=(n, e))
        if i % 3 == 0:
            logits = logits.round()
        budget = (
            {"capacities": rng.integers(n + 1, size=e).tolist()}
            if i % 2
            else {"factor": float(rng.uniform(0.25, 1.5))}
        )
        requests.append(
            {
                "id": str(i),
                "logits": logits.tolist(),
                "k": k,
                "candidates": int(rng.integers(k, e + 1)),
                "policies": ["optimal"],
                **budget,
            }
        )
    observed = run_engine(engine, requests)
    max_gap = 0.0
    for req in requests:
        count, mass = solve(req)
        metrics = observed[req["id"]]["optimal"]["metrics"]
        gap = abs(metrics["mass"] - mass)
        if metrics["accepted"] != count or gap > 1e-7:
            raise ValueError(f"mismatch at trial {req['id']}")
        max_gap = max(max_gap, gap)
    return {"trials": trials, "seed": seed, "max_mass_gap": max_gap}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=Path("bin/routebench"))
    parser.add_argument("--trials", type=int, default=64)
    parser.add_argument("--seed", type=int, default=83)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    print(json.dumps(verify(args.engine, args.trials, args.seed)))


if __name__ == "__main__":
    main()
