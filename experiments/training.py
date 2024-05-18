"""Linear gating with an explicit marginal balancing term."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Matrix = NDArray[np.float64]
Labels = NDArray[np.int64]


@dataclass(frozen=True)
class Population:
    """Feature clusters with known preferred experts and optional prior shift."""

    centers: Matrix

    @classmethod
    def create(cls, experts: int, dimensions: int, rng: np.random.Generator):
        if dimensions < experts or experts < 2:
            raise ValueError("dimensions >= experts >= 2 required")
        frame, _ = np.linalg.qr(rng.normal(size=(dimensions, experts)))
        return cls(2.2 * frame.T)

    def sample(
        self, n: int, skew: float, rng: np.random.Generator
    ) -> tuple[Matrix, Labels]:
        if n < 1 or not 0 <= skew <= 1:
            raise ValueError("invalid count or skew")
        experts, dims = self.centers.shape
        prior = np.full(experts, (1 - skew) / experts)
        prior[0] += skew
        labels = rng.choice(experts, size=n, p=prior)
        features = self.centers[labels] + rng.standard_normal((n, dims))
        # Last feature is the intercept. The trained gate can learn a prior.
        return np.column_stack((features, np.ones(n))), labels


def softmax(logits: Matrix) -> Matrix:
    shift = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shift)
    return exp / exp.sum(axis=1, keepdims=True)


def objective(
    weights: Matrix, features: Matrix, labels: Labels, balance: float
) -> tuple[float, Matrix, dict]:
    """Cross entropy plus squared deviation of mean probabilities from uniform.

    The smooth penalty acts before dispatch. Actual hard loads are evaluated
    independently after assignment by the Go engine.
    """
    if balance < 0 or not np.isfinite(balance):
        raise ValueError("invalid balance")
    logits = features @ weights
    n, e = logits.shape
    if n == 0 or labels.shape != (n,) or np.any(labels < 0) or np.any(labels >= e):
        raise ValueError("one valid label per token required")
    shifted = logits - logits.max(axis=1, keepdims=True)
    probs = softmax(logits)
    ix = (np.arange(n), labels)
    ce = np.mean(np.log(np.exp(shifted).sum(axis=1)) - shifted[ix])
    difference = probs.mean(0) - 1 / e
    penalty = e * (difference @ difference)
    residual = probs.copy()
    residual[ix] -= 1
    # For softmax p, J(p) v = p * (v - <p, v>), avoiding E x E arrays.
    direction = 2 * balance * e * difference
    residual += probs * (direction - (probs @ direction)[:, None])
    grad = features.T @ residual / n
    stats = {
        "cross_entropy": float(ce),
        "balance_penalty": float(penalty),
        "accuracy": float(np.mean(logits.argmax(1) == labels)),
    }
    return float(ce + balance * penalty), grad, stats


def train(
    features: Matrix,
    labels: Labels,
    initial: Matrix,
    balance: float,
    steps: int,
    rate: float = 0.045,
) -> tuple[Matrix, list[dict]]:
    """Full-batch Adam. The same initialization is reused across ablations."""
    if steps < 1 or rate <= 0 or not np.isfinite(rate):
        raise ValueError("invalid optimization budget")
    w = initial.copy()
    first = np.zeros_like(w)
    second = np.zeros_like(w)
    history = []
    for step in range(steps + 1):
        loss, grad, stats = objective(w, features, labels, balance)
        if not np.isfinite(loss):
            raise ValueError("nonfinite objective")
        if step % 10 == 0 or step == steps:
            history.append({"step": step, "objective": loss, **stats})
        if step == steps:
            break
        first = 0.9 * first + 0.1 * grad
        second = 0.999 * second + 0.001 * grad**2
        t = step + 1
        w -= rate * (first / (1 - 0.9**t)) / (np.sqrt(second / (1 - 0.999**t)) + 1e-8)
    return w, history
