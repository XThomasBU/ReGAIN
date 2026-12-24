"""The video LLM wrapper (Molmo2) and the interface the method uses (base.py)."""
from __future__ import annotations

import torch

from ..config import ModelConfig
from .base import Batch, ForwardOut, VideoLLM


def build_model(cfg: ModelConfig, device: torch.device) -> VideoLLM:
    from .molmo2 import Molmo2                             # imported lazily: needs transformers + the model's remote code
    return Molmo2(cfg, device)


__all__ = ["Batch", "ForwardOut", "VideoLLM", "build_model"]
