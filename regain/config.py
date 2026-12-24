"""Typed run configuration, assembled from YAML files.

A run's config is the deep merge of (later wins):
    configs/method.yaml  configs/cluster.yaml  configs/models/<model>.yaml  configs/data/<data>.yaml  CLI overrides "a.b=value"
`${VAR}` in any string is replaced from the environment (.env is loaded first). The merged, expanded tree is written to
<run_dir>/config.yaml when a run is created, and every later job (training resumes) reads that file.
"""
from __future__ import annotations

import copy
import dataclasses
import os
import re
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from .env import REPO_ROOT, load_dotenv

CONFIG_DIR = REPO_ROOT / "configs"
BASE_FILES = ("method.yaml", "cluster.yaml")
DEFAULT_MODEL = "molmo2_4b"
DEFAULT_DATA = "cia_llava"


# ----------------------------------------------------------------------------------------------- schema
@dataclass
class LoraConfig:
    layers: str                      # "0-34": decoder layers that get adapters
    targets: List[str]               # module suffixes inside each decoder layer
    rank: int = 16
    alpha: int = 64
    dropout: float = 0.05


@dataclass
class ModelConfig:
    name: str
    hf_id: str
    lora: LoraConfig
    env: str = ""                    # conda env the jobs activate
    revision: Optional[str] = None   # pinned HF revision
    num_frames: int = 16             # training frames per clip (at most; Molmo2 samples at 2 fps)
    attn: str = "sdpa"


@dataclass
class TargetConfig:
    margin: float = 0.20             # alignment target per layer: min(cap, baseline CKA + margin)
    cap: float = 0.95


@dataclass
class AlignConfig:
    layers: List[int]                # 0-based LLM layers (input of layer L) of the alignment loss
    target: TargetConfig
    weight: float = 3.0


@dataclass
class OrderConfig:
    layer: int                       # final token = input of this decoder layer at the last prompt token
    transforms: List[str]            # InfoNCE negatives (reverse, shuffle)
    k: int = 2                       # negatives drawn per clip per step
    weight: float = 1.0
    tau: float = 0.1                 # InfoNCE temperature


@dataclass
class MethodConfig:
    align: AlignConfig
    order: OrderConfig
    kl_weight: float = 1.0
    caption_prompt: str = "In one short sentence, describe what is happening in this video."
    caption_max_tokens: int = 100
    min_steps: int = 6               # clips with fewer LLM time steps are skipped


@dataclass
class TrainConfig:
    epochs: int = 2
    grad_accum: int = 16             # micro-batches per optimizer step on each GPU; clips per step = micro_batch x GPUs x grad_accum
    micro_batch: int = 4             # clips per forward on one GPU
    lr: float = 1e-5
    weight_decay: float = 0.05
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.1
    seed: int = 42
    save_every: int = 22             # checkpoint (+ held-out validation) every N steps, and at the end
    save_steps: List[int] = field(default_factory=list)   # extra checkpoint steps
    log_every: int = 1
    max_steps: int = 0               # 0 = full schedule
    workers: int = 2                 # decode workers per GPU
    val_limit: int = 0               # 0 = all validation clips


@dataclass
class DataConfig:
    name: str
    train: str                       # clips.json: {clip_id: {"path": ..., "source": ...}}
    train_root: str = ""             # prefix for relative paths in `train`
    val: str = ""                    # held-out clips (same format), logged during training
    val_root: str = ""
    exclude: str = ""                # json list of file stems never trained on
    captions: str = ""               # {clip_id: the baseline model's own caption}; "{model}" -> model.name


@dataclass
class JobConfig:
    h_rt: str = "11:30:00"
    gpus: int = 1
    gpu_c: str = "8.0"
    gpu_memory: str = ""
    omp: int = 4
    chain: int = 1                   # training: jobs in the resume chain


@dataclass
class ClusterConfig:
    scheduler: str = "local"         # local (run here, in the foreground) | sge
    project: str = ""
    conda_setup: str = ""
    train: JobConfig = field(default_factory=JobConfig)
    captions: JobConfig = field(default_factory=JobConfig)


@dataclass
class RunConfig:
    name: str = ""
    dir: str = ""
    note: str = ""


@dataclass
class Config:
    model: ModelConfig
    method: MethodConfig
    train: TrainConfig
    data: DataConfig
    cluster: ClusterConfig
    run: RunConfig = field(default_factory=RunConfig)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def save(self, path: Path) -> None:
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False))

    @classmethod
    def from_file(cls, path: Path) -> "Config":
        load_dotenv()
        return build(cls, yaml.safe_load(Path(path).read_text()))


# ----------------------------------------------------------------------------------------------- loading
def load_config(model: str = DEFAULT_MODEL, data: str = DEFAULT_DATA, overrides: List[str] = ()) -> Config:
    """Assemble a new run's config from the YAML tree (see module docstring)."""
    load_dotenv()
    tree: Dict[str, Any] = {}
    for f in [CONFIG_DIR / n for n in BASE_FILES] + [_named("models", model), _named("data", data)]:
        tree = deep_merge(tree, yaml.safe_load(f.read_text()) or {})
    for ov in overrides:
        key, sep, value = ov.partition("=")
        if not sep:
            raise ValueError(f"override {ov!r} is not key=value")
        _set(tree, key.strip(), yaml.safe_load(value))
    return build(Config, expand_env(tree))


def _named(kind: str, name: str) -> Path:
    p = Path(name)
    if p.suffix in (".yaml", ".yml") and p.exists():
        return p
    p = CONFIG_DIR / kind / f"{name}.yaml"
    if not p.exists():
        known = sorted(x.stem for x in (CONFIG_DIR / kind).glob("*.yaml"))
        raise FileNotFoundError(f"no {kind} config {name!r} (known: {known})")
    return p


def deep_merge(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def _set(tree: Dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = tree
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = value


_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")     # ${VAR} or ${VAR:-default}


def expand_env(node: Any) -> Any:
    if isinstance(node, dict):
        return {k: expand_env(v) for k, v in node.items()}
    if isinstance(node, list):
        return [expand_env(v) for v in node]
    if isinstance(node, str):
        def sub(m: re.Match) -> str:
            if m.group(1) not in os.environ:
                if m.group(2) is not None:
                    return m.group(2)
                raise KeyError(f"config uses ${{{m.group(1)}}} but it is not set (add it to .env)")
            return os.environ[m.group(1)]
        return _VAR.sub(sub, node)
    return node


def build(cls, data: Any):
    """Instantiate dataclass `cls` from a plain dict; unknown keys are an error (catches typos in YAML)."""
    if not dataclasses.is_dataclass(cls):
        return data
    if not isinstance(data, dict):
        raise TypeError(f"{cls.__name__} expects a mapping, got {data!r}")
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise KeyError(f"unknown {cls.__name__} keys {sorted(unknown)} (known: {sorted(names)})")
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name in data:
            kwargs[f.name] = _coerce(hints[f.name], data[f.name])
    return cls(**kwargs)


def _coerce(tp, value):
    origin = typing.get_origin(tp)
    if dataclasses.is_dataclass(tp):
        return build(tp, value)
    if origin is typing.Union:                                   # Optional[X]
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        return None if value is None else _coerce(args[0], value)
    if origin in (list, List):
        return [_coerce(typing.get_args(tp)[0], v) for v in (value or [])]
    if tp in (int, float, str, bool) and value is not None:
        return tp(value)
    return value
