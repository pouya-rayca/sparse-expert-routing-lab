"""Grouped resampling, utility and perturbation metrics."""

from collections import defaultdict

import numpy as np


def token_metrics(clean, perturbed, targets):
    """Include drops in every denominator. Two empty sets have zero change."""
    original = clean["experts"]
    altered = perturbed["experts"]
    if len(original) == 0:
        raise ValueError("empty assignment")
    overlap = []
    changed = []
    covered = []
    for x, y, target in zip(original, altered, targets, strict=True):
        a, b = set(x), set(y)
        union = a | b
        overlap.append(len(a & b) / len(union) if union else 1.0)
        changed.append(a != b)
        covered.append(target in a)
    return {
        "target_recall": float(np.mean(covered)),
        "changed": float(np.mean(changed)),
        "jaccard_loss": 1 - float(np.mean(overlap)),
    }


def interval(values, indices):
    x = np.array(values, float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("invalid outcomes")
    if indices.ndim != 2 or indices.shape[1] != len(x):
        raise ValueError("resample shape mismatch")
    lo, hi = np.quantile(x[indices].mean(1), [0.025, 0.975])
    return {"mean": float(x.mean()), "low": float(lo), "high": float(hi)}


def summarize(rows, draws: int, seed: int):
    """Pair policies within a replica before resampling complete replicas."""
    if draws < 1:
        raise ValueError("draw count must be positive")
    groups = defaultdict(dict)
    for row in rows:
        key = tuple(row[k] for k in ("skew", "balance", "factor", "policy"))
        seed_id = row["replica"]
        if seed_id in groups[key]:
            raise ValueError("duplicate observation")
        groups[key][seed_id] = row
    if not groups:
        raise ValueError("empty study")
    ids = sorted(next(iter(groups.values())))
    if len(ids) < 2:
        raise ValueError("need two independent replicas")
    if any(sorted(by_id) != ids for by_id in groups.values()):
        raise ValueError("unpaired replicas")
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(ids), size=(draws, len(ids)))
    summary = []
    for key, by_id in sorted(groups.items()):
        skew, balance, factor, policy = key
        baseline = groups.get((skew, balance, factor, "fifo"))
        if baseline is None:
            raise ValueError("missing FIFO baseline")
        fields = (
            "slot_loss",
            "dropped",
            "mass",
            "load_cv",
            "target_recall",
            "changed",
            "jaccard_loss",
        )
        absolute = {}
        paired = {}
        for field in fields:
            values = np.array([by_id[i][field] for i in ids])
            delta = values - np.array([baseline[i][field] for i in ids])
            absolute[field] = interval(values, indices)
            paired[field] = interval(delta, indices)
        summary.append(
            {
                "skew": skew,
                "balance": balance,
                "factor": factor,
                "policy": policy,
                "replicas": len(ids),
                "estimate": absolute,
                "difference_from_fifo": paired,
            }
        )
    return summary
