"""Data parallelism without DistributedDataParallel.

One micro-batch of the method runs several forwards (live, baseline, positive view, k negatives) before a single
backward, and the baseline forward switches the adapters off; DDP expects one forward per backward. So every rank keeps a
plain model on its own GPU and reads its own shard, and the (small, LoRA-only) gradients are averaged with one flat
all-reduce per optimizer step. Weights start identical (broadcast from rank 0) and stay identical.
"""
from __future__ import annotations

import datetime
import os
from typing import Dict, List, Tuple

import torch
import torch.distributed as dist


def init() -> Tuple[int, int, torch.device]:
    """(rank, world_size, device); initializes NCCL when launched with torchrun."""
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    if world > 1 and not dist.is_initialized():
        dist.init_process_group("nccl", timeout=datetime.timedelta(hours=2))
    return rank, world, torch.device("cuda", local)


def is_main() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def barrier() -> None:
    if dist.is_initialized():
        dist.barrier(device_ids=[torch.cuda.current_device()] if torch.cuda.is_available() else None)


def broadcast_params(params: List[torch.nn.Parameter]) -> None:
    if dist.is_initialized():
        with torch.no_grad():
            for p in params:
                dist.broadcast(p.data, src=0)


def average_grads(params: List[torch.nn.Parameter]) -> None:
    if not dist.is_initialized():
        return
    has = torch.tensor([p.grad is not None for p in params], dtype=torch.float32, device=params[0].device)
    dist.all_reduce(has, op=dist.ReduceOp.MAX)
    params = [p for p, h in zip(params, has.tolist()) if h > 0]   # no gradient anywhere: stays None (AdamW skips it)
    if not params:
        return
    for p in params:
        if p.grad is None:                                 # a rank with no usable clip this step contributes zeros
            p.grad = torch.zeros_like(p)
    flat = torch.cat([p.grad.reshape(-1).float() for p in params])
    dist.all_reduce(flat)
    flat /= dist.get_world_size()
    off = 0
    for p in params:
        n = p.grad.numel()
        p.grad.copy_(flat[off:off + n].view_as(p.grad))
        off += n


def mean_metrics(sums: Dict[str, float], counts: Dict[str, float], keys: List[str]) -> Dict[str, float]:
    """Mean of each key over all ranks' contributions (keys must be the same list on every rank)."""
    vec = torch.tensor([[sums.get(k, 0.0), counts.get(k, 0.0)] for k in keys], dtype=torch.float64,
                       device=torch.cuda.current_device())
    if dist.is_initialized():
        dist.all_reduce(vec)
    return {k: float(vec[j, 0] / vec[j, 1]) for j, k in enumerate(keys) if vec[j, 1] > 0}


def union_keys(keys) -> List[str]:
    """The sorted union of every rank's metric names (so every rank all-reduces the same list)."""
    out = [sorted(keys)]
    if dist.is_initialized():
        out = [None] * dist.get_world_size()
        dist.all_gather_object(out, sorted(keys))
    return sorted(set().union(*out))


def sum_across(values: Dict[str, float], keys: List[str]) -> Dict[str, float]:
    vec = torch.tensor([float(values.get(k, 0.0)) for k in keys], dtype=torch.float64, device=torch.cuda.current_device())
    if dist.is_initialized():
        dist.all_reduce(vec)
    return dict(zip(keys, vec.tolist()))


def max_across(value: float) -> float:
    t = torch.tensor([float(value)], dtype=torch.float64, device=torch.cuda.current_device())
    if dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t)


def min_across(value: int) -> int:
    t = torch.tensor([value], device=torch.cuda.current_device())
    if dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return int(t)
