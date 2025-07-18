"""Source-aware batches, hierarchical fabrics and a route accounting reference."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from numpy.typing import NDArray

from experiments.training import softmax

Matrix = NDArray[np.float64]
Indices = NDArray[np.int64]


def _integers(values, name: str) -> Indices:
    arr = np.asarray(values)
    if arr.ndim != 1 or arr.dtype.kind not in "iu" or not len(arr):
        raise ValueError(f"{name} must be a nonempty integer vector")
    if arr.min() < 0 or int(arr.max()) > np.iinfo(np.int64).max:
        raise ValueError(f"invalid {name}")
    result = np.array(arr, dtype=np.int64, copy=True)
    result.flags.writeable = False
    return result


@dataclass(frozen=True)
class Fabric:
    """One rack index per host. A weight measures one direction of a transfer."""

    racks: tuple[int, ...]
    slots: int
    inter_rack_cost: float = 4.0
    token_bytes: int = 8192

    def __post_init__(self):
        ids = _integers(self.racks, "rack IDs")
        object.__setattr__(self, "racks", tuple(map(int, ids)))
        for n in (self.slots, self.token_bytes):
            if type(n) is not int or n < 1:
                raise ValueError("slots and token_bytes must be positive integers")
        if not isfinite(self.inter_rack_cost) or self.inter_rack_cost < 1:
            raise ValueError("inter-rack cost must be finite and at least one")

    @property
    def hosts(self):
        return len(self.racks)

    @property
    def experts(self):
        return self.hosts * self.slots

    @property
    def cost(self) -> Matrix:
        ids = np.asarray(self.racks)
        cost = np.where(ids[:, None] == ids[None, :], 1.0, self.inter_rack_cost)
        np.fill_diagonal(cost, 0)
        return cost

    def validate(self, batch: "Batch"):
        if batch.experts != self.experts or batch.sources.max() >= self.hosts:
            raise ValueError("batch and fabric disagree on expert count or source IDs")


@dataclass(frozen=True, eq=False)
class Batch:
    """Token logits and originating hosts. Labels are only used by evaluate()."""

    logits: Matrix
    sources: Indices
    labels: Indices | None = None

    def __post_init__(self):
        values = np.array(self.logits, dtype=float, copy=True)
        if values.ndim != 2 or min(values.shape) < 1 or not np.isfinite(values).all():
            raise ValueError("expected a nonempty finite token by expert matrix")
        values.flags.writeable = False
        object.__setattr__(self, "logits", values)
        sources = _integers(self.sources, "source IDs")
        if len(sources) != self.tokens:
            raise ValueError("one source per token required")
        object.__setattr__(self, "sources", sources)
        if self.labels is not None:
            labels = _integers(self.labels, "labels")
            if len(labels) != self.tokens or labels.max() >= self.experts:
                raise ValueError("one in-range label per token required")
            object.__setattr__(self, "labels", labels)

    @property
    def tokens(self):
        return self.logits.shape[0]

    @property
    def experts(self):
        return self.logits.shape[1]

    @property
    def probabilities(self):
        return softmax(self.logits)

    def preferred(self, k: int) -> Indices:
        if type(k) is not int or not 1 <= k <= self.experts:
            raise ValueError("k must be between one and the expert count")
        return np.argsort(-self.logits, axis=1, kind="stable")[:, :k]


@dataclass(frozen=True, eq=False)
class Placement:
    """Map each expert to its sole host."""

    fabric: Fabric
    owner: Indices

    def __post_init__(self):
        owner = _integers(self.owner, "expert hosts")
        f = self.fabric
        if (
            len(owner) != f.experts
            or owner.max() >= f.hosts
            or not np.all(np.bincount(owner, minlength=f.hosts) == f.slots)
        ):
            raise ValueError("each host must contain exactly slots experts")
        object.__setattr__(self, "owner", owner)

    @classmethod
    def striped(cls, fabric: Fabric):
        return cls(fabric, np.arange(fabric.experts) % fabric.hosts)


def evaluate(
    batch: Batch,
    placement: Placement,
    routes: Indices,
    *,
    k: int,
    capacity: int,
    price: float,
) -> dict:
    """Reconstruct traffic from physical endpoints, independently of optimization.

    Each source sends a token once per participating remote host. The remote
    host reduces local outputs and sends one equal-size vector back.
    """
    fabric = placement.fabric
    fabric.validate(batch)
    if type(k) is not int or k < 1 or type(capacity) is not int or capacity < 1:
        raise ValueError("invalid fanout or capacity")
    if not isfinite(price) or price < 0:
        raise ValueError("invalid transfer price")
    routes = np.asarray(routes)
    if routes.shape != (batch.tokens, k) or routes.dtype.kind not in "iu":
        raise ValueError("route shape or type mismatch")
    if routes.min() < 0 or routes.max() >= batch.experts:
        raise ValueError("expert ID out of range")
    if np.any(np.diff(np.sort(routes, axis=1), axis=1) == 0):
        raise ValueError("an expert cannot serve the same token twice")
    loads = np.bincount(routes.ravel().astype(int), minlength=batch.experts)
    if loads.max() > capacity:
        raise ValueError("expert capacity exceeded")
    sends = np.zeros((fabric.hosts, fabric.hosts), dtype=np.int64)
    uncoalesced = 0
    for src, dest in zip(batch.sources, placement.owner[routes], strict=True):
        uncoalesced += np.count_nonzero(dest != src)
        for host in set(dest):
            if src != host:
                sends[src, host] += 1
    # Return traffic is transposed, not another forward transfer.
    traffic = (sends + sends.T) * fabric.token_bytes
    racks = np.asarray(fabric.racks)
    external = racks[:, None] != racks[None, :]
    units = float((sends * fabric.cost).sum()) / batch.tokens
    mass = (
        float(np.take_along_axis(batch.probabilities, routes, axis=1).sum())
        / batch.tokens
    )
    hits = None
    if batch.labels is not None:
        hits = float((routes == batch.labels[:, None]).any(axis=1).mean())
    return {
        "retained_mass": mass,
        "target_recall": hits,
        "weighted_transfers": units,
        "objective": mass - price * units,
        "expert_loads": loads.tolist(),
        "expert_peak_to_mean": float(loads.max() / loads.mean()),
        "activation_bytes": int(traffic.sum()),
        "cross_rack_bytes": int(traffic[external].sum()),
        "peak_host_outbound_bytes": int(traffic.sum(axis=1).max()),
        "saved_transfers": int(uncoalesced - sends.sum()),
        "traffic_bytes": traffic.tolist(),
    }
