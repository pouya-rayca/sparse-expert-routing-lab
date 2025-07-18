"""Simulate expert-parallel routing and account for coalesced communication."""

from .fabric import Batch, Fabric, Placement, evaluate
from .placement import fit_placement
from .routing import optimize, reserve

__all__ = [
    "Batch",
    "Fabric",
    "Placement",
    "evaluate",
    "fit_placement",
    "optimize",
    "reserve",
]
