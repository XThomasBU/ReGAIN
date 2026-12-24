"""Frame reorderings of a clip (the InfoNCE negatives), as frame reindexings at the original timestamps.

    reverse  t -> T-1-t
    shuffle  random permutation, never the identity

Molmo2 has one frame per LLM time step, so frames and time steps coincide.
"""
from __future__ import annotations

import random

import torch

TRANSFORMS = ("reverse", "shuffle")


def transform_index(name: str, t: int, rng: random.Random) -> torch.Tensor:
    """Index tensor p of length t: frame k of the transformed clip is frame p[k] of the original."""
    idx = list(range(t))
    if name == "reverse":
        p = idx[::-1]
    elif name == "shuffle":
        p = idx[:]
        while p == idx:
            rng.shuffle(p)
    else:
        raise ValueError(f"unknown transform {name!r} (known: {TRANSFORMS})")
    return torch.tensor(p, dtype=torch.long)
