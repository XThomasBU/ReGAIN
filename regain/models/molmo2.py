"""Molmo2 (allenai/Molmo2-4B).

Training frames come from the processor's own timestamp sampler (2 fps, at most `model.num_frames` = 16), decoded with
PyAV. The frozen vision encoder and its 2D pooling run once per clip in `encode`. Their output (the connector's input)
gives the vision encoder features of the alignment loss and is injected into the LLM forward. The encoder works per
frame, so the order loss's views reorder these features instead of re-encoding frames. `view` builds the views
(molmo2_views.py).
"""
from __future__ import annotations

import random
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn

from ..method.transforms import transform_index
from . import molmo2_views as views
from .base import Batch, Preprocessor, VideoLLM, text_batch

FPS = 2.0
ASSISTANT_MARKER = "<|im_start|>assistant\n"
SEQ_KEYS = ("input_ids", "attention_mask", "token_type_ids")


def _force_pyav(processor) -> None:
    """Molmo2's own decoder + timestamp sampler (transformers' default loader picks slightly different frames)."""
    import importlib
    vp = processor.video_processor
    if getattr(vp, "_pyav_forced", False):
        return
    load_video = importlib.import_module(type(vp).__module__).load_video

    def fetch(urls, sample_timestamps_fn=None):
        if isinstance(urls, list):
            return list(zip(*[fetch(u, sample_timestamps_fn) for u in urls]))
        return load_video(urls, backend="pyav", sample_timestamps_fn=sample_timestamps_fn)

    vp.fetch_videos = fetch
    vp._pyav_forced = True


class Molmo2Preprocessor(Preprocessor):
    def __init__(self, processor, max_frames: int):
        self.processor, self.max_frames = processor, max_frames
        self.image_token_ids = torch.tensor([int(x) for x in processor.image_token_ids], dtype=torch.long)
        self.marker = processor.tokenizer.encode(ASSISTANT_MARKER, add_special_tokens=False)

    def prepare(self, video_path: str, prompt: str) -> Dict[str, Any]:
        item = {"type": "video", "video": video_path, "sampling_fps": FPS, "num_frames": self.max_frames}
        out = self.processor.apply_chat_template(
            [{"role": "user", "content": [item, {"type": "text", "text": prompt}]}], tokenize=True,
            add_generation_prompt=True, return_tensors="pt", return_dict=True,
            videos_kwargs={"sampling_fps": FPS, "max_fps": FPS, "num_frames": self.max_frames})
        ex = {k: (v[0] if k in SEQ_KEYS else v) for k, v in out.items() if torch.is_tensor(v)}
        if ex["input_ids"][-len(self.marker):].tolist() != self.marker:
            raise RuntimeError(f"prompt does not end at the assistant turn ({video_path})")
        t = int(ex["video_grids"].view(-1, 3)[0, 0])
        ex.update(steps=t, video=video_path)
        return ex

    def with_caption(self, example: Dict[str, Any], caption_ids: List[int]) -> Dict[str, Any]:
        ex = self._append(example, caption_ids)
        ex["token_type_ids"] = torch.isin(ex["input_ids"], self.image_token_ids).long()
        return ex


class Molmo2(VideoLLM):
    layer_pattern = r"transformer\.blocks\.(\d+)$"

    def _load(self) -> nn.Module:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(
            self.cfg.hf_id, revision=self.cfg.revision, trust_remote_code=True, dtype=torch.bfloat16,
            attn_implementation=self.cfg.attn, device_map={"": self.device})
        model.config.use_cache = False
        inner = model.model
        _patch_embedding_scatter(inner)
        _install_vision_injection(inner.vision_backbone)
        return model

    def _make_preprocessor(self) -> Preprocessor:
        from transformers import AutoProcessor
        processor = AutoProcessor.from_pretrained(self.cfg.hf_id, revision=self.cfg.revision, trust_remote_code=True,
                                                  dtype=torch.bfloat16)
        _force_pyav(processor)
        return Molmo2Preprocessor(processor, self.cfg.num_frames)

    @property
    def pad_id(self) -> int:
        return int(self.preprocessor.processor.tokenizer.pad_token_id)

    def enable_gradient_checkpointing(self) -> None:
        self.model.enable_input_require_grads()
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # ---------------------------------------------------------------- frozen vision encoder, once per clip
    @torch.no_grad()
    def _vit(self, example: Dict[str, Any], pixels: torch.Tensor) -> torch.Tensor:
        """Frozen vision encoder + pooling of one clip's pixels: the connector's input, [T*H*W, D]."""
        inner = self.base.model
        vb = inner.vision_backbone
        dev = self.device
        grabbed = {}
        was = vb.training
        vb.train(False)
        h = vb.image_projector.register_forward_hook(lambda _m, inp, _o: grabbed.setdefault("x", inp[0].detach()))
        try:
            images, pooling = inner.merge_visual_inputs(
                input_ids=example["input_ids"][None].to(dev), pixel_values_videos=pixels.to(dev),
                video_token_pooling=example["video_token_pooling"].to(dev), video_grids=example["video_grids"].to(dev))
            vb(images, pooling)
        finally:
            h.remove()
            vb.train(was)
        pooled = grabbed["x"][0][torch.any(pooling >= 0, dim=-1)[0]].to(torch.bfloat16)
        t, gh, gw = (int(x) for x in example["video_grids"].view(-1, 3)[0])
        if pooled.shape[0] != t * gh * gw:
            raise RuntimeError(f"pooled features {tuple(pooled.shape)} != T*H*W {t}*{gh}*{gw}")
        return pooled

    @torch.no_grad()
    def encode(self, example: Dict[str, Any]) -> Dict[str, Any]:
        t = int(example["video_grids"].view(-1, 3)[0, 0])
        pixels = example["pixel_values_videos"]
        ex = {k: v for k, v in example.items() if k != "pixel_values_videos"}
        ex["pooled"] = self._vit(example, pixels)
        ex["pixel_values_videos"] = torch.zeros(t, 1, 1)          # placeholder: the injection hook replaces the vision encoder
        ex["n_patch"] = int(pixels.shape[1])
        return ex

    # ---------------------------------------------------------------- order-loss views
    def view(self, batch: Batch, name_of: Dict[int, str], rng: random.Random) -> Batch:
        """The micro-batch with clip i replaced by its view name_of[i] (molmo2_views.py; others unchanged): drop (one
        random frame dropped; the positive view), reverse or shuffle (the negatives)."""
        proc, ids = self.preprocessor.processor, self.preprocessor.image_token_ids
        out = []
        for i, ex in enumerate(batch.extra["examples"]):
            name = name_of.get(i)
            if name is None:
                out.append(ex)
                continue
            t = int(ex["video_grids"].view(-1)[0])
            times = views.frame_times(ex["input_ids"], proc, ex.get("labels"))
            if name == "drop":
                src, new_t = views.view_frames("drop", times, k=rng.randrange(t))
            else:
                src, new_t = views.view_frames(name, times, perm=transform_index(name, t, rng).tolist())
            out.append(views.edit_frames(ex, src, new_t, proc, ids))
        return self.collate(out)

    def collate(self, examples: List[Dict[str, Any]]) -> Batch:
        dev = self.device
        inputs = text_batch(examples, self.pad_id, zero_keys=("token_type_ids",))
        labels = inputs.pop("labels")
        inputs.update(pixel_values_videos=torch.cat([e["pixel_values_videos"] for e in examples]),
                      video_token_pooling=torch.cat([e["video_token_pooling"] for e in examples]),
                      video_grids=torch.cat([e["video_grids"].view(-1, 3) for e in examples]))
        inputs = {k: v.to(dev) for k, v in inputs.items()}
        mask = inputs["input_ids"] == int(self.base.config.image_patch_id)
        return Batch(inputs=inputs, labels=labels.to(dev), video_mask=mask, steps=[e["steps"] for e in examples],
                     videos=[e["video"] for e in examples],
                     extra={"pooled": [e["pooled"] for e in examples], "examples": examples})

    def _run(self, batch: Batch) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        grids = batch.inputs["video_grids"]
        feats = []
        for i, p in enumerate(batch.extra["pooled"]):
            t, gh, gw = (int(x) for x in grids[i])
            feats.append(p.view(t, gh * gw, -1))
        vb = self.base.model.vision_backbone
        vb._inject = (torch.cat([f.reshape(-1, f.shape[-1]) for f in feats]), grids)
        try:
            logits = self.model(**batch.inputs, use_cache=False).logits
        finally:
            vb._inject = None
        return logits, [f.float() for f in feats]

    # ---------------------------------------------------------------- generation
    def generate(self, example: Dict[str, Any], max_new_tokens: int) -> List[int]:
        inputs = {k: example[k][None].to(self.device) for k in SEQ_KEYS if k in example}
        inputs.update(pixel_values_videos=example["pixel_values_videos"].to(self.device),
                      video_token_pooling=example["video_token_pooling"].to(self.device),
                      video_grids=example["video_grids"].view(-1, 3).to(self.device))
        vb = self.base.model.vision_backbone
        vb._inject = (example["pooled"], inputs["video_grids"])
        try:
            with self.generation_mode():
                out = self.base.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        finally:
            vb._inject = None
        return out[0, inputs["input_ids"].shape[1]:].tolist()


# -------------------------------------------------------------------- Molmo2 internals
def _patch_embedding_scatter(inner) -> None:
    """Clone the token embeddings before adding image features (in-place add breaks gradient checkpointing)."""
    def build_input_embeddings(input_ids, images=None, token_pooling=None):
        input_ids = input_ids * (input_ids != -1).to(input_ids.dtype)
        x = inner.transformer.wte(input_ids)
        image_features = None
        if images is not None:
            image_features = inner.vision_backbone(images, token_pooling).to(x.device)
            is_patch = input_ids.view(-1) == inner.config.image_patch_id
            assert int(is_patch.sum()) == len(image_features)
            x = x.clone()
            x.view(-1, x.shape[-1])[is_patch] += image_features
        return inner.transformer.emb_drop(x), image_features
    inner.build_input_embeddings = build_input_embeddings


def _install_vision_injection(vb) -> None:
    """When vb._inject = (pooled [N, D], grids [B, 3]) is set, skip the vision encoder + pooling and project the given features."""
    orig = vb.forward

    def forward(images, pooled_patches_idx):
        if getattr(vb, "_inject", None) is None:
            return orig(images, pooled_patches_idx)
        pooled, grids = vb._inject
        valid = torch.any(pooled_patches_idx >= 0, dim=-1)
        b, n_max = valid.shape
        padded = pooled.new_zeros(b, n_max, pooled.shape[-1])
        off = 0
        for i in range(b):
            n = int(grids[i].prod())
            padded[i, :n] = pooled[off:off + n]
            off += n
        if off != pooled.shape[0]:
            raise RuntimeError(f"injected features {pooled.shape[0]} != sum(T*H*W) {off}")
        out = vb.image_projector(padded)
        return out.reshape(-1, out.shape[-1])[valid.reshape(-1)]

    vb.forward = forward
    vb._inject = None

