"""Reproducible factorial gate experiment using an external Go router."""

import argparse
import json
import subprocess
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

from .analysis import summarize, token_metrics
from .training import Population, train


@dataclass(frozen=True)
class Design:
    seed: int = 341
    replicas: int = 8
    experts: int = 6
    dimensions: int = 12
    train_tokens: int = 360
    tokens: int = 48
    k: int = 2
    candidates: int = 4
    noise: float = 0.12
    steps: int = 60
    train_skew: float = 0.36
    skews: tuple = (0.0, 0.55)
    balances: tuple = (0.0, 0.25)
    factors: tuple = (0.75, 1.0, 1.25)
    policies: tuple = ("fifo", "priority", "fallback", "deferred", "optimal")
    draws: int = 2000

    def validate(self):
        for key in (
            "seed",
            "replicas",
            "experts",
            "dimensions",
            "train_tokens",
            "tokens",
            "k",
            "candidates",
            "steps",
            "draws",
        ):
            if type(getattr(self, key)) is not int:
                raise ValueError(f"{key} must be an integer")
        if (
            self.seed < 0
            or self.replicas < 2
            or min(self.draws, self.train_tokens, self.tokens, self.steps) < 1
        ):
            raise ValueError("invalid study size or random seed")
        if not 1 <= self.k <= self.candidates <= self.experts <= self.dimensions:
            raise ValueError("expected k <= candidates <= experts <= dimensions")
        if (
            self.experts < 2
            or not 0 <= self.train_skew <= 1
            or not np.isfinite(self.noise)
            or self.noise < 0
        ):
            raise ValueError("invalid population or perturbation")
        for group in (self.skews, self.balances, self.factors, self.policies):
            if (
                not isinstance(group, (list, tuple))
                or not group
                or len(set(group)) != len(group)
            ):
                raise ValueError("study axes must be nonempty and unique")
        if (
            not all(0 <= s <= 1 for s in self.skews)
            or not all(0 <= b and np.isfinite(b) for b in self.balances)
            or not all(f > 0 and np.isfinite(f) for f in self.factors)
        ):
            raise ValueError("invalid study axis")
        if "fifo" not in self.policies:
            raise ValueError("paired results require fifo")


def run_engine(engine: Path, requests: list[dict]) -> dict:
    body = "".join(json.dumps(r, allow_nan=False) + "\n" for r in requests)
    run = subprocess.run(
        [str(engine.resolve())],
        input=body,
        text=True,
        capture_output=True,
        check=False,
        timeout=180,
    )
    if run.returncode:
        raise ValueError(f"router failed: {run.stderr.strip()}")
    records = [json.loads(line) for line in run.stdout.splitlines()]
    if [r["id"] for r in records] != [r["id"] for r in requests]:
        raise ValueError("missing or reordered result")
    return {r["id"]: r["routes"] for r in records}


def replica(design: Design, index: int, engine: Path):
    # Independent random streams keep changes to the evaluation loop from
    # consuming training draws. All arms in a given replica share shocks.
    seeds = np.random.SeedSequence([design.seed, index]).spawn(3)
    model_rng, data_rng, init_rng = map(np.random.default_rng, seeds)
    pop = Population.create(design.experts, design.dimensions, model_rng)
    features, labels = pop.sample(design.train_tokens, design.train_skew, data_rng)
    initial = init_rng.normal(scale=0.03, size=(features.shape[1], design.experts))
    requests = []
    pairings = []
    histories = []
    for balance in design.balances:
        weights, history = train(features, labels, initial, balance, design.steps)
        histories.append({"replica": index, "balance": balance, "history": history})
        for skew in design.skews:
            # Matching random quantiles generate shifted class proportions.
            rng = np.random.default_rng([design.seed, index, 43])
            x, y = pop.sample(design.tokens, skew, rng)
            clean = x @ weights
            noisy = clean + rng.normal(scale=design.noise, size=clean.shape)
            for factor in design.factors:
                tag = str(len(requests))
                for suffix, scores in (("base", clean), ("shock", noisy)):
                    requests.append(
                        {
                            "id": tag + suffix,
                            "logits": scores.tolist(),
                            "k": design.k,
                            "candidates": design.candidates,
                            "factor": factor,
                            "policies": design.policies,
                        }
                    )
                pairings.append((tag, balance, skew, factor, y))
    results = run_engine(engine, requests)
    observations = []
    for tag, balance, skew, factor, y in pairings:
        for policy in design.policies:
            base = results[tag + "base"][policy]
            shock = results[tag + "shock"][policy]
            observations.append(
                {
                    "replica": index,
                    "balance": balance,
                    "skew": skew,
                    "factor": factor,
                    "policy": policy,
                    **base["metrics"],
                    **token_metrics(base, shock, y),
                }
            )
    return observations, histories


def run_study(design: Design, engine: Path):
    design.validate()
    rows = []
    training = []
    for index in range(design.replicas):
        batch, history = replica(design, index, engine)
        rows.extend(batch)
        training.extend(history)
    return {
        "design": asdict(design),
        "training": training,
        "observations": rows,
        "summary": summarize(rows, design.draws, design.seed + 13),
    }


def report_markdown(study):
    """Format mean estimates and paired target-recall intervals."""
    lines = [
        "# Capacity and routing study",
        "",
        "Synthetic observations from independent training replicas. All outcome columns use fractions. The last column gives the paired 95% bootstrap interval for target recall minus FIFO.",
        "",
        "| Evaluation skew | Balance | Capacity | Rule | Lost slots | Target recall | Changed | Paired interval |",
        "|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for row in study["summary"]:
        a = row["estimate"]
        diff = row["difference_from_fifo"]["target_recall"]
        lines.append(
            f"| {row['skew']} | {row['balance']} | {row['factor']} | {row['policy']} | {a['slot_loss']['mean']:.3f} | {a['target_recall']['mean']:.3f} | {a['changed']['mean']:.3f} | [{diff['low']:.3f}, {diff['high']:.3f}] |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=Path("bin/routebench"))
    parser.add_argument("--design", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/default"))
    args = parser.parse_args()
    try:
        config = json.loads(args.design.read_text()) if args.design else {}
        if unknown := set(config) - {f.name for f in fields(Design)}:
            raise ValueError(f"unknown design fields {sorted(unknown)}")
        study = run_study(Design(**config), args.engine)
        report = json.dumps(study, sort_keys=True, allow_nan=False, indent=2)
        args.out.mkdir(exist_ok=True, parents=True)
        (args.out / "study.json").write_text(report + "\n")
        (args.out / "summary.md").write_text(report_markdown(study))
    except (OSError, ValueError, TypeError, subprocess.TimeoutExpired) as exc:
        parser.error(str(exc))
    print(f"Wrote {len(study['observations'])} observations to {args.out}")


if __name__ == "__main__":
    main()
