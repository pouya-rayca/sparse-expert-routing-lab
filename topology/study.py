"""Paired source-shift experiments using the learned gate from this repository."""

import argparse
import json
from math import ceil
from pathlib import Path

import numpy as np

from experiments.training import Population, train

from .fabric import Batch, Fabric, Placement, evaluate
from .placement import fit_placement
from .routing import optimize, reserve


def sample_batches(fabric: Fabric, seed: int, replica: int, tokens: int):
    """Match the logits exactly across source regimes, changing only ingress."""
    streams = np.random.SeedSequence([seed, replica]).spawn(5)
    model, training, init, calib, holdout = map(np.random.default_rng, streams)
    e = fabric.experts
    population = Population.create(e, 2 * e, model)
    features, labels = population.sample(420, 0.10, training)
    weights, _ = train(
        features, labels, init.normal(scale=0.03, size=(features.shape[1], e)), 0.15, 45
    )
    # A random preferred ingress for each expert. The gate never observes host IDs.
    preferred = model.permutation(e) // fabric.slots

    def sample(n, rng):
        x, y = population.sample(n, 0.05, rng)
        source = np.where(
            rng.random(n) < 0.85, preferred[y], rng.integers(fabric.hosts, size=n)
        )
        return Batch(x @ weights, source, y)

    calibration = sample(180, calib)
    evaluation = sample(tokens, holdout)
    offset = fabric.hosts // 2
    shifted = Batch(
        evaluation.logits,
        (evaluation.sources + offset) % fabric.hosts,
        evaluation.labels,
    )
    return calibration, {"matched": evaluation, "shifted": shifted}


def run(config):
    fabric = Fabric(**config["fabric"])
    k = config["k"]
    tokens = config["tokens"]
    replicas = config["replicas"]
    prices = config["prices"]
    if min(tokens, replicas) < 2 or len(set(prices)) != len(prices) or 0 not in prices:
        raise ValueError(
            "need multiple tokens, replicas and unique prices including zero"
        )
    capacity = ceil(k * tokens / fabric.experts)
    rows = []
    for replica in range(replicas):
        calibration, tests = sample_batches(fabric, config["seed"], replica, tokens)
        plans = {"striped": Placement.striped(fabric)}
        for rule in ("linear", "coalesced"):
            plans[rule] = fit_placement(calibration, fabric, k, rule)
        for regime, batch in tests.items():
            for rule, plan in plans.items():
                for price in prices:
                    kwargs = {"k": k, "capacity": capacity, "price": price}
                    for policy in (reserve, optimize):
                        routes = policy(batch, plan, **kwargs)
                        metrics = evaluate(batch, plan, routes, **kwargs)
                        rows.append(
                            dict(
                                replica=replica,
                                regime=regime,
                                placement=rule,
                                owner=plan.owner.tolist(),
                                price=price,
                                policy=policy.__name__,
                                capacity=capacity,
                                routes=routes.tolist(),
                                **metrics,
                            )
                        )
    return rows


def summarize(rows, seed):
    """Average over independently trained gates with paired replica resampling."""
    keys = ("regime", "placement", "price", "policy")
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        group = groups.setdefault(key, {})
        if row["replica"] in group:
            raise ValueError("duplicate observation")
        group[row["replica"]] = row
    replicas = sorted(next(iter(groups.values())))
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(replicas), size=(2000, len(replicas)))

    def vector(group, metric):
        if sorted(group) != replicas:
            raise ValueError("unpaired replicas")
        return np.array([group[i][metric] for i in replicas])

    summary = []
    for key, group in sorted(groups.items()):
        regime, placement, price, policy = key
        baseline = groups[regime, "striped", 0, policy]
        reference = groups[regime, placement, price, "optimize"]
        gap = vector(reference, "objective") - vector(group, "objective")
        if gap.min() < -1e-6:
            raise ArithmeticError("online objective exceeds certified offline value")
        record = dict(zip(keys, key))
        record["mean_oracle_gap"] = float(gap.mean())
        for field in (
            "cross_rack_bytes",
            "activation_bytes",
            "peak_host_outbound_bytes",
            "retained_mass",
            "target_recall",
            "expert_peak_to_mean",
        ):
            values = vector(group, field)
            delta = values - vector(baseline, field)
            lower, upper = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
            record[field] = {
                "mean": float(values.mean()),
                "delta": float(delta.mean()),
                "interval": [float(lower), float(upper)],
            }
        summary.append(record)
    return summary


def markdown(summary):
    lines = [
        "# Held-out routing study",
        "",
        "Each row averages independent gate replicas. Intervals describe paired differences in cross-rack KiB relative to striped placement at zero price for the same policy and source regime.",
        "",
        "| Regime | Placement | Price | Policy | Mass | Recall | Cross-rack KiB | Paired change (95%) | Peak outbound KiB | Oracle gap |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        traffic = row["cross_rack_bytes"]
        lo, hi = traffic["interval"]
        lines.append(
            f"| {row['regime']} | {row['placement']} | {row['price']} | {row['policy']} | "
            f"{row['retained_mass']['mean']:.3f} | {row['target_recall']['mean']:.3f} | "
            f"{traffic['mean'] / 1024:.1f} | [{lo / 1024:.1f}, {hi / 1024:.1f}] | "
            f"{row['peak_host_outbound_bytes']['mean'] / 1024:.1f} | {row['mean_oracle_gap']:.4f} |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).parent / "examples/design.json"
    )
    parser.add_argument("--out", type=Path, default=Path("runs/topology"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    rows = run(config)
    stats = summarize(rows, config["seed"])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "study.json").write_text(
        json.dumps(
            {"design": config, "observations": rows, "summary": stats},
            allow_nan=False,
            indent=2,
        )
        + "\n"
    )
    (args.out / "summary.md").write_text(markdown(stats))
    print(f"Saved {len(rows)} dispatches to {args.out}")


if __name__ == "__main__":
    main()
