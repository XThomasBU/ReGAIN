"""Checkpoints: <run_dir>/checkpoints/step_<N>/, never pruned. Only the LoRA adapter is saved; the base model is the pinned
HF checkpoint. The folder is a standard PEFT adapter folder (PeftModel.from_pretrained(base_model, folder) loads it):
    adapter_model.safetensors   LoRA weights
    adapter_config.json         LoRA settings, base model id and revision
    trainer_state.pt            optimizer + scheduler state (only needed to resume training)
    DONE                        written last: a checkpoint without it is incomplete
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from safetensors.torch import load_file, save_file

ADAPTER, ADAPTER_CONFIG = "adapter_model.safetensors", "adapter_config.json"


def step_dir(run_dir: Path, step: int) -> Path:
    return Path(run_dir) / "checkpoints" / f"step_{step}"


def write_adapter_config(ckpt: Path, hf_id: str, revision: Optional[str], rank: int, alpha: int, dropout: float) -> Path:
    """adapter_config.json for a checkpoint, from the LoRA settings and the module names stored in its weights file."""
    from peft import LoraConfig
    from safetensors import safe_open
    with safe_open(str(Path(ckpt) / ADAPTER), "pt") as f:
        modules = sorted({k.removeprefix("base_model.model.").split(".lora_")[0] for k in f.keys() if ".lora_" in k})
    LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, target_modules=modules, bias="none",
               base_model_name_or_path=hf_id, revision=revision).save_pretrained(str(ckpt))
    return Path(ckpt) / ADAPTER_CONFIG


def save(run_dir: Path, step: int, model, optimizer, scheduler, extra: Dict[str, Any]) -> Path:
    d = step_dir(run_dir, step)
    d.mkdir(parents=True, exist_ok=True)
    save_file(model.adapter_state_dict(), str(d / ADAPTER))
    lora = model.cfg.lora
    write_adapter_config(d, model.cfg.hf_id, model.cfg.revision, lora.rank, lora.alpha, lora.dropout)
    torch.save({"step": step, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), **extra},
               d / "trainer_state.pt")
    (d / "DONE").write_text(json.dumps({"step": step}) + "\n")      # written last: a checkpoint without it is incomplete
    print(f"[ckpt] saved {d}", flush=True)
    return d


def latest(run_dir: Path) -> Optional[Path]:
    root = Path(run_dir) / "checkpoints"
    done = [p.parent for p in root.glob("step_*/DONE")] if root.exists() else []
    return max(done, key=lambda p: int(p.name.split("_")[1])) if done else None


def load_adapter(model, ckpt: Path) -> None:
    model.load_adapter_state_dict(load_file(str(Path(ckpt) / ADAPTER)))


def load_trainer_state(ckpt: Path) -> Dict[str, Any]:
    return torch.load(Path(ckpt) / "trainer_state.pt", map_location="cpu", weights_only=False)
