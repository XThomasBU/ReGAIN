"""The baseline model's own caption for every training and validation clip, made before training.

The KL term's text is the baseline model's greedy answer to `method.caption_prompt` (training frames, at most
`method.caption_max_tokens` new tokens). Training only reads the file this writes (data.captions, "{model}" -> model.name)
and never generates; a clip without a caption is skipped.

    python -m regain.submit captions --model molmo2_4b --data cia_llava [--shards 24]     # array job + merge job
    python -m regain.captions --model molmo2_4b --data cia_llava --shard 0 --shards 24    # one shard (inside a job)
    python -m regain.captions --model molmo2_4b --data cia_llava --merge --shards 24

File format: {clip_id: {"text": caption, "ids": [token ids, end-of-turn token included when generation stopped there]}}.
Shards go to <captions file>.shards/shard_<k>_of_<n>.json (resumable). The merge keeps existing entries and only adds
missing ones, after copying the previous file to <file>.bak_<timestamp>.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Dict, List

import torch

from .config import DEFAULT_DATA, DEFAULT_MODEL, Config, load_config
from .data import load_clip_list


def caption_path(cfg: Config) -> Path:
    if not cfg.data.captions:
        raise ValueError(f"data config {cfg.data.name!r} sets no data.captions path")
    return Path(cfg.data.captions.replace("{model}", cfg.model.name))


def all_clips(cfg: Config) -> List[Dict[str, str]]:
    """Training clips (exclusions applied) + validation clips, each once, sorted by clip id."""
    d = cfg.data
    clips = {c["id"]: c for c in load_clip_list(d.train, d.train_root, d.exclude)}
    if d.val:
        clips.update({c["id"]: c for c in load_clip_list(d.val, d.val_root)})
    return [clips[k] for k in sorted(clips)]


def shard_path(cfg: Config, shard: int, shards: int) -> Path:
    return Path(str(caption_path(cfg)) + ".shards") / f"shard_{shard:03d}_of_{shards:03d}.json"


def run_shard(cfg: Config, shard: int, shards: int) -> None:
    from .models import build_model
    out = shard_path(cfg, shard, shards)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = json.loads(out.read_text()) if out.exists() else {}
    have = json.loads(caption_path(cfg).read_text()) if caption_path(cfg).exists() else {}
    todo = [c for c in all_clips(cfg)[shard::shards] if c["id"] not in done and c["id"] not in have]
    print(f"[captions] shard {shard}/{shards}: {len(todo)} clips to caption ({len(done)} in this shard file, "
          f"{len(have)} already in {caption_path(cfg)})", flush=True)
    if not todo:
        out.write_text(json.dumps(done, ensure_ascii=False))     # an (unchanged) shard file, so the merge can run
        return
    model = build_model(cfg.model, torch.device("cuda"))         # no LoRA: the baseline model
    model.model.eval()
    tok = model.preprocessor.processor.tokenizer
    t0 = time.time()
    for n, c in enumerate(todo, 1):
        try:
            ex = model.encode(model.preprocessor.prepare(c["path"], cfg.method.caption_prompt))
            ids = model.generate(ex, cfg.method.caption_max_tokens)
            text = tok.decode(ids, skip_special_tokens=True).strip()
            if text:
                done[c["id"]] = {"text": text, "ids": [int(i) for i in ids]}
            else:
                print(f"[captions] empty caption, left out: {c['path']}", flush=True)
        except Exception as e:                                  # unreadable video: leave it out (training skips it too)
            print(f"[captions] failed {c['path']}: {type(e).__name__}: {e}", flush=True)
        if n % 50 == 0 or n == len(todo):
            out.write_text(json.dumps(done, ensure_ascii=False))
            print(f"[captions] {n}/{len(todo)} ({(time.time() - t0) / n:.2f} s/clip)", flush=True)


def merge(cfg: Config, shards: int) -> None:
    path = caption_path(cfg)
    merged = json.loads(path.read_text()) if path.exists() else {}
    before = len(merged)
    for k in range(shards):
        f = shard_path(cfg, k, shards)
        if not f.exists():
            raise FileNotFoundError(f"{f} missing: shard {k} has not run")
        for cid, v in json.loads(f.read_text()).items():
            merged.setdefault(cid, v)
    clips = all_clips(cfg)
    missing = [c["id"] for c in clips if c["id"] not in merged]
    if len(merged) > before:                                    # only rewrite (after a backup) when something was added
        if path.exists():
            shutil.copy2(path, str(path) + time.strftime(".bak_%m%d-%H%M%S"))
        path.write_text(json.dumps(merged, ensure_ascii=False))
    print(f"[captions] {path}: {len(merged)} captions ({len(merged) - before} new); {len(missing)}/{len(clips)} train+val clips "
          f"without one{(', e.g. ' + ', '.join(missing[:3])) if missing else ''}", flush=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    a = ap.parse_args(argv)
    cfg = load_config(a.model, a.data, a.set)
    merge(cfg, a.shards) if a.merge else run_shard(cfg, a.shard, a.shards)


if __name__ == "__main__":
    main()
