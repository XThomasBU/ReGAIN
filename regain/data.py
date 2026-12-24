"""Training data: a list of video clips, plus the baseline model's own caption per clip.

A clip list is a JSON file {clip_id: {"path": video file, ...}}; relative paths are resolved against
the data config's root. Captions come from a file made before training (python -m regain.submit captions):
{clip_id: {"text": ..., "ids": [token ids incl. the end-of-turn token]}} (a plain {clip_id: text} file also works; it is
re-tokenized). Training never generates captions; a clip without one is skipped.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import torch
from torch.utils.data import DataLoader, Dataset

from .models.base import Batch, Preprocessor, VideoLLM


def load_clip_list(path: str, root: str = "", exclude: str = "") -> List[Dict[str, str]]:
    clips = json.loads(Path(path).read_text())
    stems = set(json.loads(Path(exclude).read_text())) if exclude else set()
    out = []
    for cid, c in sorted(clips.items()):
        p = Path(c["path"])
        p = p if p.is_absolute() or not root else Path(root) / p
        if p.stem not in stems:
            out.append({"id": cid, "path": str(p)})
    return out


def check_data(cfg) -> List[str]:
    """Before training: every listed clip (train + validation) has its video file and a caption in the model's captions
    file. Prints one line per check; returns the problems (empty = all present)."""
    from concurrent.futures import ThreadPoolExecutor
    from .captions import caption_path
    d = cfg.data
    sets = {"train": load_clip_list(d.train, d.train_root, d.exclude), "val": load_clip_list(d.val, d.val_root) if d.val else []}
    problems: List[str] = []
    with ThreadPoolExecutor(32) as pool:                         # file lookups on network storage: in parallel
        for name, clips in sets.items():
            found = list(pool.map(lambda c: Path(c["path"]).is_file(), clips))
            missing = [c["path"] for c, ok in zip(clips, found) if not ok]
            print(f"[check] {name} videos: {len(clips) - len(missing)}/{len(clips)} present"
                  + (f", missing e.g. {missing[:2]}" if missing else ""), flush=True)
            if missing:
                problems.append(f"{len(missing)} {name} videos missing (build them: bash data/build_videos.sh)")
    path = caption_path(cfg)
    if not path.exists():
        print(f"[check] captions: no file {path}", flush=True)
        return problems + [f"no captions file {path} (make it: python -m regain.submit captions --model {cfg.model.name})"]
    caps = json.loads(path.read_text())
    has = lambda v: bool((isinstance(v, dict) and v.get("ids")) or (isinstance(v, str) and v.strip()))
    for name, clips in sets.items():
        missing = [c["id"] for c in clips if not has(caps.get(c["id"]))]
        print(f"[check] {name} captions ({path.name}): {len(clips) - len(missing)}/{len(clips)} present"
              + (f", missing e.g. {missing[:2]}" if missing else ""), flush=True)
        if missing:
            problems.append(f"{len(missing)} {name} clips without a caption in {path} (rerun the captions command: "
                            f"it fills in only the missing ones)")
    return problems


class ClipDataset(Dataset):
    """Decodes a clip into {"main": caption_prompt example}; a clip that fails to decode yields None (logged, skipped)."""

    def __init__(self, clips: List[Dict[str, str]], preprocessor: Preprocessor, prompt: str):
        self.clips, self.pre, self.prompt = clips, preprocessor, prompt

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, i: int) -> Optional[Dict[str, Any]]:
        path = self.clips[i]["path"]
        try:
            return {"main": self.pre.prepare(path, self.prompt)}
        except Exception as e:                       # unreadable / corrupt video: skip it, never crash a long run
            print(f"[data] skipped {path}: {type(e).__name__}: {e}", flush=True)
            return None


def micro_batches(n: int, micro: int, rank: int, world: int, seed: int, epoch: int) -> List[List[int]]:
    """This rank's micro-batches for one epoch: a seeded shuffle shared by all ranks, dropped to a multiple of
    world * micro, sharded round-robin (DistributedSampler semantics)."""
    g = torch.Generator().manual_seed(seed + epoch)
    perm = torch.randperm(n, generator=g).tolist()
    perm = perm[: (n // (world * micro)) * world * micro][rank::world]
    return [perm[k:k + micro] for k in range(0, len(perm), micro)]


def epoch_loader(dataset: Dataset, batches: List[List[int]], workers: int) -> DataLoader:
    return DataLoader(dataset, batch_sampler=batches, collate_fn=list, num_workers=workers,
                      prefetch_factor=4 if workers > 0 else None, persistent_workers=False)


class Captions:
    """The baseline model's own caption per clip (video path -> token ids), read from the captions file made before training."""

    def __init__(self, path: str, clips: List[Dict[str, str]], tokenizer, max_tokens: int, end_id: Optional[int]):
        if not path or not Path(path).exists():
            raise FileNotFoundError(f"captions file {path!r} not found: make captions first "
                                    f"(python -m regain.submit captions --model <m>)")
        raw = json.loads(Path(path).read_text())
        self.ids: Dict[str, List[int]] = {}
        for c in clips:
            v = raw.get(c["id"])
            if isinstance(v, dict) and v.get("ids"):
                self.ids[c["path"]] = list(v["ids"])
            elif isinstance(v, str) and v.strip():           # plain {clip_id: text} files: re-tokenize, add the end-of-turn token
                ids = tokenizer.encode(v.strip(), add_special_tokens=False)
                self.ids[c["path"]] = ids if (len(ids) >= max_tokens or end_id is None) else ids + [end_id]
        self.missing = len(clips) - len(self.ids)

    def __call__(self, video: str) -> Optional[List[int]]:
        return self.ids.get(video)


def build_batch(raw: List[Optional[Dict[str, Any]]], model: VideoLLM, captions: Captions, min_steps: int, decode,
                stats: Optional[Dict[str, float]] = None) -> Optional[Batch]:
    """Worker items -> training Batch: encode on GPU, append the clip's caption, drop unusable clips (decode failures, fewer
    than `min_steps` LLM time steps, no caption; counted in `stats` when given). None if nothing is left."""
    keep = []
    stats = stats if stats is not None else {}
    for item in raw:
        stats["clips_seen"] = stats.get("clips_seen", 0) + 1
        reason = ("dropped_decode" if item is None else "dropped_short" if item["main"]["steps"] < min_steps else "")
        ids = captions(item["main"]["video"]) if not reason else None
        if not reason and (not ids or not decode(ids).strip()):
            reason = "dropped_caption"
        if reason:
            stats[reason] = stats.get(reason, 0) + 1
            continue
        stats["clips_used"] = stats.get("clips_used", 0) + 1
        keep.append(model.preprocessor.with_caption(model.encode(item["main"]), ids))
    if not keep:
        return None
    return model.collate(keep)


def iter_chunks(items: List[Any], size: int) -> Iterator[List[Any]]:
    for k in range(0, len(items) - size + 1, size):
        yield items[k:k + size]
