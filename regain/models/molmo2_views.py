"""Edited views of a Molmo2 clip for the order loss (InfoNCE).

Every view is "source frames src[0..T'-1] shown at timestamps times[0..T'-1]":
  drop k   src = every frame but k, times = the original times without t_k (the prompt shows the gap)   (positive view)
  reverse  src = reversed frames, times = the original times (same prompt, frames reordered in place)
  shuffle  src = a random permutation, times = the original times
Molmo2's prompt holds one '<time> <im_start> patches <im_end>' block per frame. The prompt is rebuilt by the
processor's own path (get_video_string + tokenizer); the caption's token ids are appended unchanged, since generated ids need
not survive re-tokenization. The frozen vision encoder encodes frames independently, so a view reuses the original per-frame
features.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..method.transforms import TRANSFORMS
from .base import IGNORE_INDEX

VIEWS = ("drop", *TRANSFORMS)
_FRAME = re.compile(r" ?(\d+\.\d) <im_start>(?:<im_patch>)+<im_end>")


def _decode(input_ids: torch.Tensor, processor) -> Tuple[str, bool, int]:
    tok = processor.tokenizer
    bos = tok.bos_token_id or tok.eos_token_id
    ids = input_ids.tolist()
    has_bos = ids[0] == bos
    text = tok.decode(ids[1:] if has_bos else ids, skip_special_tokens=False)
    if (([bos] if has_bos else []) + tok(text)["input_ids"]) != ids:
        raise RuntimeError("prompt does not round-trip through the tokenizer")
    return text, has_bos, bos


def _video_span(text: str) -> Tuple[int, int, List[float]]:
    frames = list(_FRAME.finditer(text))
    if not frames:
        raise RuntimeError("no video frames in the prompt")
    for a, b in zip(frames, frames[1:]):
        if a.end() != b.start():
            raise RuntimeError("video frames are not contiguous in the prompt")
    return frames[0].start(), frames[-1].end(), [float(m.group(1)) for m in frames]


def _split(input_ids: torch.Tensor, labels: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    """(prompt ids, caption ids): the caption is the labeled tail of the sequence (base._append), possibly empty."""
    n_cap = 0 if labels is None else int((labels != IGNORE_INDEX).sum().item())
    n = int(input_ids.shape[0]) - n_cap
    if n_cap and not bool((labels[n:] != IGNORE_INDEX).all()):
        raise RuntimeError("the caption labels are not the tail of the sequence")
    return input_ids[:n], input_ids[n:]


def frame_times(input_ids: torch.Tensor, processor, labels: Optional[torch.Tensor] = None) -> List[float]:
    """The per-frame timestamps written in the prompt (the caption, if labeled, is not decoded)."""
    return _video_span(_decode(_split(input_ids, labels)[0], processor)[0])[2]


def view_frames(name: str, times: Sequence[float], k: Optional[int] = None,
                perm: Optional[Sequence[int]] = None) -> Tuple[List[int], List[float]]:
    """(src, new times) of one temporal view."""
    t = len(times)
    if name == "drop":
        src = [j for j in range(t) if j != k]
        return src, [times[j] for j in src]
    if name in TRANSFORMS:
        return list(perm), list(times)
    raise ValueError(f"unknown frame view {name!r} (known: {VIEWS})")


def edit_prompt(input_ids: torch.Tensor, labels: torch.Tensor, new_times: Sequence[float], grid: Sequence[int],
                processor) -> Dict[str, torch.Tensor]:
    """input_ids / labels / attention_mask with the video string rebuilt for len(new_times) frames at new_times; the caption
    ids are kept as they are."""
    prompt_ids, cap_ids = _split(input_ids, labels)
    text, has_bos, bos = _decode(prompt_ids, processor)
    s, e, times = _video_span(text)
    t, h, w = (int(x) for x in grid)
    if len(times) != t:
        raise RuntimeError(f"{len(times)} timestamps in the prompt vs grid T={t}")
    new_text = text[:s] + processor.get_video_string(np.array([len(new_times), h, w]), np.array(new_times, dtype=float)) + text[e:]
    new_prompt = torch.tensor(([bos] if has_bos else []) + processor.tokenizer(new_text)["input_ids"], dtype=input_ids.dtype)
    new_ids = torch.cat([new_prompt, cap_ids])
    new_labels = torch.full_like(new_ids, IGNORE_INDEX)
    if len(cap_ids):
        new_labels[-len(cap_ids):] = cap_ids
    return {"input_ids": new_ids, "labels": new_labels, "attention_mask": torch.ones_like(new_ids)}


def edit_pooling(pool: torch.Tensor, src: Sequence[int], t: int, n_patch: int) -> torch.Tensor:
    """Token -> patch pooling indices for the frame sequence src (frame j's block taken from frame src[j], its indices
    moved to slot j)."""
    rows = int(pool.shape[0]) // t
    if rows * t != int(pool.shape[0]):
        raise RuntimeError(f"pooling rows {int(pool.shape[0])} not divisible by T={t}")
    blocks = pool.view(t, rows, -1)
    for j in range(t):                                  # each frame's tokens must index only that frame's patches
        b = blocks[j][blocks[j] >= 0]
        if b.numel() and (int(b.min()) < j * n_patch or int(b.max()) >= (j + 1) * n_patch):
            raise RuntimeError(f"pooling rows of frame {j} index patches outside the frame")
    out = []
    for j, s in enumerate(src):
        b = blocks[s].clone()
        b[b >= 0] += (j - s) * n_patch
        out.append(b)
    return torch.cat(out, 0)


def edit_frames(ex: Dict[str, Any], src: Sequence[int], new_times: Sequence[float], processor,
                image_token_ids: torch.Tensor) -> Dict[str, Any]:
    """An encoded example (Molmo2.encode + caption) for the frames src shown at new_times: the vision encoder features and
    pooling rows are the original per-frame ones, the prompt is rebuilt."""
    t = int(ex["video_grids"].view(-1)[0])
    pooled = ex["pooled"]
    per = int(pooled.shape[0]) // t
    if per * t != int(pooled.shape[0]):
        raise RuntimeError(f"pooled features {int(pooled.shape[0])} not divisible by T={t}")
    idx = torch.cat([torch.arange(s * per, (s + 1) * per) for s in src])
    out = dict(ex)
    out.update(edit_prompt(ex["input_ids"], ex["labels"], new_times, ex["video_grids"].view(-1).tolist(), processor))
    out["token_type_ids"] = torch.isin(out["input_ids"], image_token_ids).long()
    out["pooled"] = pooled[idx.to(pooled.device)]
    out["video_token_pooling"] = edit_pooling(ex["video_token_pooling"], src, t, int(ex["n_patch"]))
    g = ex["video_grids"].clone()
    g.view(-1)[0] = len(src)
    out["video_grids"] = g
    out["pixel_values_videos"] = torch.zeros(len(src), 1, 1)
    out["steps"] = len(src)
    return out
