"""The model interface the method sees, and the parts that do not depend on the model.

A model is split in two:
  Preprocessor  CPU only, runs in DataLoader workers: video file + prompt -> a prompt-only example (token ids ending at
                the assistant turn, the decoded frames in the model's own input format).
  VideoLLM      GPU side: collate examples, forward with hidden-state capture, generation, LoRA, the baseline model.

The method only ever sees `Batch` and `ForwardOut`:
  ForwardOut.hidden[L]   input of decoder layer L, [B, S, D] (captured with forward pre-hooks)
  ForwardOut.vision_feats[i]  clip i's vision encoder features on the LLM token grid, [T_i, P_i, D_vit] (no grad)
  Batch.video_mask            which sequence positions are visual tokens; per clip they reshape to [T_i, P_i, D]
"""
from __future__ import annotations

import abc
import contextlib
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ..config import LoraConfig, ModelConfig

IGNORE_INDEX = -100


@dataclass
class Batch:
    inputs: Dict[str, Any]                 # model-specific forward inputs, on device
    labels: torch.Tensor                   # [B, S], IGNORE_INDEX outside the caption
    video_mask: torch.Tensor               # [B, S] bool
    steps: List[int]                       # LLM time steps per clip
    videos: List[str]
    extra: Dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def final_token_positions(self) -> List[int]:
        """Last prompt token of each clip: the position whose next token is the caption's first or, in a prompt-only
        sequence (no caption labels), the last real token (sequences are right-padded)."""
        out = []
        for i, row in enumerate(self.labels):
            nz = (row != IGNORE_INDEX).nonzero()
            out.append(int(nz[0].item()) - 1 if len(nz) else int(self.inputs["attention_mask"][i].sum().item()) - 1)
        return out


@dataclass
class ForwardOut:
    hidden: Dict[int, torch.Tensor]
    logits: torch.Tensor
    vision_feats: List[torch.Tensor]


class Preprocessor(abc.ABC):
    @abc.abstractmethod
    def prepare(self, video_path: str, prompt: str) -> Dict[str, Any]:
        """Prompt-only training example (CPU tensors). Must contain input_ids [S], attention_mask [S], steps."""

    @abc.abstractmethod
    def with_caption(self, example: Dict[str, Any], caption_ids: List[int]) -> Dict[str, Any]:
        """Append the caption tokens; labels = caption tokens, IGNORE_INDEX on the prompt."""

    @staticmethod
    def _append(example: Dict[str, Any], caption_ids: List[int]) -> Dict[str, Any]:
        ex = dict(example)
        prompt = ex["input_ids"]
        cap = torch.tensor(caption_ids, dtype=prompt.dtype)
        ex["input_ids"] = torch.cat([prompt, cap])
        ex["attention_mask"] = torch.ones_like(ex["input_ids"])
        ex["labels"] = torch.cat([torch.full_like(prompt, IGNORE_INDEX), cap]).long()
        return ex


class VideoLLM(abc.ABC):
    layer_pattern: str = ""                # regex matching decoder-layer module names, group 1 = index

    def __init__(self, cfg: ModelConfig, device: torch.device):
        self.cfg = cfg
        self.device = torch.device(device)
        self.model: nn.Module = self._load()
        self.model.requires_grad_(False)
        self.model.eval()
        self.preprocessor: Preprocessor = self._make_preprocessor()
        self._layer_names: Optional[List[str]] = None

    # ------------------------------------------------------------------ implemented per model
    @abc.abstractmethod
    def _load(self) -> nn.Module: ...

    @abc.abstractmethod
    def _make_preprocessor(self) -> Preprocessor: ...

    @abc.abstractmethod
    def collate(self, examples: List[Dict[str, Any]]) -> Batch: ...

    @abc.abstractmethod
    def _run(self, batch: Batch) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Model forward -> (logits, vision encoder features per clip)."""

    @abc.abstractmethod
    def view(self, batch: Batch, name_of: Dict[int, str], rng) -> Batch:
        """The micro-batch with clip i replaced by its edited view name_of[i] (drop / reverse / shuffle)."""

    @abc.abstractmethod
    def generate(self, example: Dict[str, Any], max_new_tokens: int) -> List[int]:
        """Greedy continuation of one prompt-only example (as returned by encode), new token ids only."""

    @abc.abstractmethod
    def enable_gradient_checkpointing(self) -> None: ...

    def encode(self, example: Dict[str, Any]) -> Dict[str, Any]:
        """Optional GPU step after the worker (Molmo2 runs its frozen vision encoder once here)."""
        return example

    # ------------------------------------------------------------------ shared
    @property
    def base(self) -> nn.Module:
        """The underlying HF model (inside the PEFT wrapper once LoRA is attached)."""
        return self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model

    def decoder_layer_names(self) -> List[str]:
        if self._layer_names is None:
            pat = re.compile(self.layer_pattern)
            found = {int(m.group(1)): n for n, _ in self.model.named_modules() if (m := pat.search(n))}
            if not found:
                raise RuntimeError(f"no decoder layers match {self.layer_pattern!r}")
            self._layer_names = [found[i] for i in sorted(found)]
        return self._layer_names

    def forward(self, batch: Batch, layers: List[int]) -> ForwardOut:
        names = self.decoder_layer_names()
        modules = dict(self.model.named_modules())
        captured: Dict[int, torch.Tensor] = {}
        handles = []
        for li in sorted(set(int(x) for x in layers)):
            def hook(_m, args, kwargs, li=li):
                if li not in captured:                     # first firing only: gradient checkpointing re-runs the layer
                    captured[li] = args[0] if args else kwargs["hidden_states"]
            handles.append(modules[names[li]].register_forward_pre_hook(hook, with_kwargs=True))
        try:
            logits, vision_feats = self._run(batch)
        finally:
            for h in handles:
                h.remove()
        missing = sorted(set(layers) - set(captured))
        if missing:
            raise RuntimeError(f"layers {missing} were not captured")
        return ForwardOut(hidden=captured, logits=logits, vision_feats=vision_feats)

    def visual_tokens(self, out: ForwardOut, batch: Batch, layer: int, i: int) -> torch.Tensor:
        """Clip i's visual tokens at `layer` as [T, P, D] (fp32)."""
        h = out.hidden[layer][i]
        sel = h[batch.video_mask[i].to(h.device)]
        t = batch.steps[i]
        if sel.shape[0] % t:
            raise RuntimeError(f"{sel.shape[0]} visual tokens do not split into {t} steps ({batch.videos[i]})")
        return sel.float().view(t, sel.shape[0] // t, -1)

    # ------------------------------------------------------------------ LoRA
    def add_lora(self, cfg: LoraConfig) -> None:
        from peft import LoraConfig as PeftLoraConfig, get_peft_model
        names = self.decoder_layer_names()
        layers = parse_layers(cfg.layers)
        targets = [f"{names[i]}.{suffix}" for i in layers for suffix in cfg.targets]
        self.model = get_peft_model(self.model, PeftLoraConfig(r=cfg.rank, lora_alpha=cfg.alpha, lora_dropout=cfg.dropout,
                                                              target_modules=targets, bias="none"))
        for n, p in self.model.named_parameters():
            p.requires_grad_("lora_" in n)
        self._layer_names = None
        n_train = sum(p.numel() for p in self.trainable_parameters())
        n_all = sum(p.numel() for p in self.model.parameters())
        print(f"[lora] {len(targets)} modules, {n_train:,} trainable / {n_all:,} params ({100 * n_train / n_all:.2f}%)", flush=True)

    def trainable_parameters(self) -> List[nn.Parameter]:
        return [p for p in self.model.parameters() if p.requires_grad]

    @contextlib.contextmanager
    def baseline(self):
        """The baseline model: adapters off."""
        if hasattr(self.model, "disable_adapter"):
            with self.model.disable_adapter():
                yield
        else:
            yield

    @contextlib.contextmanager
    def generation_mode(self):
        """Generation needs the KV cache, which gradient checkpointing disables: switch it off on every layer meanwhile."""
        flags = {m: m.gradient_checkpointing for m in self.model.modules() if hasattr(m, "gradient_checkpointing")}
        for m in flags:
            m.gradient_checkpointing = False
        try:
            with torch.no_grad():
                yield
        finally:
            for m, v in flags.items():
                m.gradient_checkpointing = v

    def adapter_state_dict(self) -> Dict[str, torch.Tensor]:
        from peft import get_peft_model_state_dict
        return {k: v.detach().cpu().contiguous() for k, v in get_peft_model_state_dict(self.model, save_embedding_layers=False).items()}

    def load_adapter_state_dict(self, state: Dict[str, torch.Tensor]) -> None:
        import peft.utils.save_and_load as sl
        from peft import set_peft_model_state_dict
        shard = getattr(sl, "_maybe_shard_state_dict_for_tp", None)
        if shard is not None:                              # newer peft imports a tensor-parallel symbol some transformers lack
            sl._maybe_shard_state_dict_for_tp = lambda *a, **k: None
        try:
            res = set_peft_model_state_dict(self.model, state)
        finally:
            if shard is not None:
                sl._maybe_shard_state_dict_for_tp = shard
        unexpected = getattr(res, "unexpected_keys", [])
        if unexpected:
            raise RuntimeError(f"adapter checkpoint has unexpected keys, e.g. {unexpected[:3]}")


def parse_layers(spec: str) -> List[int]:
    """"0-34" / "18,19,20" / "0-3,8" -> sorted layer indices."""
    out = set()
    for part in str(spec).split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        elif part:
            out.add(int(part))
    return sorted(out)


def pad_right(rows: List[torch.Tensor], value: int) -> torch.Tensor:
    n = max(int(r.shape[0]) for r in rows)
    return torch.stack([torch.cat([r, r.new_full((n - int(r.shape[0]),), value)]) for r in rows])


def text_batch(examples: List[Dict[str, Any]], pad_id: int, zero_keys=()) -> Dict[str, torch.Tensor]:
    """Right-padded input_ids / attention_mask / labels (+ per-token type keys padded with 0)."""
    out = {"input_ids": pad_right([e["input_ids"] for e in examples], pad_id),
           "attention_mask": pad_right([e["attention_mask"] for e in examples], 0)}
    if all("labels" in e for e in examples):
        out["labels"] = pad_right([e["labels"] for e in examples], IGNORE_INDEX)
    for k in zero_keys:
        if all(k in e for e in examples):
            out[k] = pad_right([e[k] for e in examples], 0)
    return out
