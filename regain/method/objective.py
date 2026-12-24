"""The training objective: alignment loss + order loss (InfoNCE) + KL term to the baseline model.

  Align  For each layer L in align.layers and clip i, the alignment a_iL = debiased CKA between the standardized
         per-frame means of the LLM's visual tokens (input of layer L) and of the vision encoder features (the
         connector input). Per layer, the alignment target is kappa_L = min(cap, mean baseline a_L + margin), measured on the
         baseline model during the first optimizer step (no alignment gradient there) and saved to <run>/targets.json.
         The loss:
             loss = mean_L |kappa_L - mean_i a_iL(live)|
  Order  InfoNCE on the final token h_i (input of layer order.layer at the last prompt token). Positive view = the clip with
         one random frame dropped (T-1 frames at their original timestamps); negatives = the clip reordered by each of
         `order.transforms` (reverse, shuffle), k per clip:
             loss = mean_i CE([cos(h_i, h_i^+), cos(h_i, h_i^m1), ..., cos(h_i, h_i^mk)] / tau, target 0)
         Each view is a full live forward of the edited clip, read at its own final token.
  KL     KL(live || baseline) over the caption tokens; the caption is the baseline model's own greedy caption under
         caption_prompt (precomputed, regain/captions.py).
Baseline = the same model with its LoRA adapters off (nothing else is trained).
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F

from ..config import MethodConfig
from ..models.base import IGNORE_INDEX, Batch, ForwardOut, VideoLLM
from .cka import debiased_cka, zdim
from .transforms import TRANSFORMS

Metrics = Dict[str, float]


class AlignmentLoss:
    def __init__(self, cfg: MethodConfig, run_dir: Path):
        self.layers = list(cfg.align.layers)
        self.target_cfg = cfg.align.target
        self.path = Path(run_dir) / "targets.json"
        self.targets: Optional[Dict[int, float]] = None
        self._calib = {L: [0.0, 0] for L in self.layers}
        if self.path.exists():
            self.targets = {int(k): v for k, v in json.loads(self.path.read_text())["targets"].items()}

    def trajectories(self, model: VideoLLM, out: ForwardOut, batch: Batch) -> Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]]:
        """Per layer, one (LLM, vision) pair of standardized trajectories per clip, each frame the mean of its patches.
        Clips with fewer than 2 steps are skipped (their alignment is undefined)."""
        res: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]] = {L: [] for L in self.layers}
        for i in range(len(batch)):
            if batch.steps[i] < 2:
                continue
            vision = zdim(out.vision_feats[i].mean(1))
            for L in self.layers:
                llm = zdim(model.visual_tokens(out, batch, L, i).mean(1))
                res[L].append((llm, vision.to(llm.device)))
        return res

    @staticmethod
    def per_clip(pairs: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]]) -> Dict[int, List[torch.Tensor]]:
        return {L: [debiased_cka(s, t) for s, t in v] for L, v in pairs.items()}

    def __call__(self, live_pairs: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]],
                 baseline_pairs: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]],
                 training: bool) -> Tuple[Optional[torch.Tensor], Metrics]:
        live = self.per_clip(live_pairs)
        with torch.no_grad():
            baseline = self.per_clip(baseline_pairs)
        m: Metrics = {}
        for L in self.layers:
            m[f"align_L{L}"] = float(torch.stack(live[L]).detach().mean())
            m[f"align_baseline_L{L}"] = float(torch.stack(baseline[L]).mean())
        if self.targets is None:                          # first optimizer step: the model is still the baseline, only measure
            if training:
                for L in self.layers:
                    self._calib[L][0] += float(torch.stack(live[L]).detach().mean())
                    self._calib[L][1] += 1
            return None, m
        per_layer = [(self.targets[L] - torch.stack(live[L]).mean()).abs() for L in self.layers]
        m.update({f"target_L{L}": self.targets[L] for L in self.layers})
        return torch.stack(per_layer).mean(), m

    def finalize(self) -> None:
        """Called on every rank after the first optimizer step: the targets from all ranks' measurements."""
        if self.targets is not None:
            return
        vec = torch.tensor([[self._calib[L][0], self._calib[L][1]] for L in self.layers], dtype=torch.float64,
                           device=torch.cuda.current_device() if torch.cuda.is_available() else "cpu")
        if dist.is_initialized():
            dist.all_reduce(vec)
        if float(vec[:, 1].min()) == 0:
            raise RuntimeError(f"alignment targets: no calibration data (and no {self.path}); restart the run from step 0")
        baseline = {L: float(vec[j, 0] / vec[j, 1]) for j, L in enumerate(self.layers)}
        self.targets = {L: min(self.target_cfg.cap, baseline[L] + self.target_cfg.margin) for L in self.layers}
        if not dist.is_initialized() or dist.get_rank() == 0:
            self.path.write_text(json.dumps({"margin": self.target_cfg.margin, "cap": self.target_cfg.cap,
                                             "baseline_alignment": baseline, "targets": self.targets}, indent=2) + "\n")
        print(f"[align] targets {self.targets} (baseline alignment {baseline})", flush=True)


class OrderLoss:
    """The order loss: InfoNCE with a drop-one-frame positive view and reordered negatives (module docstring)."""

    def __init__(self, cfg: MethodConfig):
        self.cfg = cfg.order
        self.min_steps = cfg.min_steps
        if self.cfg.k > len(self.cfg.transforms):
            raise ValueError("order.k exceeds the number of transforms")
        bad = [t for t in self.cfg.transforms if t not in TRANSFORMS]
        if bad:
            raise ValueError(f"order.transforms {bad} unknown (known: {TRANSFORMS})")

    def __call__(self, model: VideoLLM, batch: Batch, live: ForwardOut,
                 rng: random.Random) -> Tuple[Optional[torch.Tensor], Metrics]:
        keep = [i for i in range(len(batch)) if batch.steps[i] >= self.min_steps]
        if not keep:
            return None, {}
        L = self.cfg.layer

        def read(b: Batch, out: ForwardOut) -> torch.Tensor:
            pos = b.final_token_positions()                # each view at its own final token (drop changes the length)
            return F.normalize(torch.stack([out.hidden[L][i, pos[i]].float() for i in keep]), dim=-1)

        def view_final_token(name_of: Dict[int, str]) -> torch.Tensor:
            vb = model.view(batch, name_of, rng)
            out = model.forward(vb, [L])
            r = read(vb, out)
            del out
            return r

        S = read(batch, live)
        choice = {i: rng.sample(list(self.cfg.transforms), self.cfg.k) for i in keep}
        S_pos = view_final_token({i: "drop" for i in keep})
        S_neg = [view_final_token({i: choice[i][j] for i in keep}) for j in range(self.cfg.k)]
        other = between_clip_cos(S)                        # [n] detached, None with one clip (metrics only)
        loss, logits = infonce_loss(S, S_pos, S_neg, self.cfg.tau)
        with torch.no_grad():
            own = logits[:, 1:] * self.cfg.tau
            m: Metrics = {"nce_acc": float((logits.argmax(1) == 0).float().mean()),
                          "nce_pos_cos": float(logits[:, 0].mean() * self.cfg.tau),
                          "nce_neg_cos": float(own.mean()), "nce_clips": float(len(keep))}
            if other is not None:
                m["nce_other_cos"] = float(other.mean())
            for name in sorted({c for cs in choice.values() for c in cs}):
                vals = [float(own[a, j]) for a, i in enumerate(keep) for j in range(self.cfg.k) if choice[i][j] == name]
                m[f"nce_cos_{name}"] = sum(vals) / len(vals)
        return loss, m


def between_clip_cos(S: torch.Tensor) -> Optional[torch.Tensor]:
    """Per clip, the mean cosine of its (unit) final token with the other clips' final tokens (detached); None with one clip."""
    n = S.shape[0]
    if n < 2:
        return None
    C = (S @ S.T).detach()
    return (C.sum(1) - C.diagonal()) / (n - 1)


def infonce_loss(S: torch.Tensor, S_pos: torch.Tensor, S_neg: List[torch.Tensor], tau: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per clip, cross-entropy over [positive, its own negatives] of cosine / tau (rows unit-normalized); -> (loss, logits)."""
    logits = torch.cat([(S * S_pos).sum(-1, keepdim=True)] + [(S * g).sum(-1, keepdim=True) for g in S_neg], dim=1) / tau
    return F.cross_entropy(logits, torch.zeros(len(S), dtype=torch.long, device=S.device)), logits


def kl_to_baseline(live_logits: torch.Tensor, baseline_logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """KL(live || baseline) of the next-token distributions over the caption tokens, mean over tokens."""
    mask = labels[:, 1:].to(live_logits.device) != IGNORE_INDEX
    lp = torch.log_softmax(live_logits[:, :-1][mask].float(), dim=-1)
    lq = torch.log_softmax(baseline_logits[:, :-1][mask].detach().to(lp.device).float(), dim=-1)
    return (lp.exp() * (lp - lq)).sum(-1).mean()


class Objective:
    def __init__(self, cfg: MethodConfig, model: VideoLLM, run_dir: Path, seed: int, rank: int = 0):
        self.cfg, self.model, self.seed, self.rank = cfg, model, seed, rank
        self.align = AlignmentLoss(cfg, run_dir)
        self.order = OrderLoss(cfg)

    def __call__(self, batch: Batch, step: int, micro: int, training: bool = True) -> Tuple[torch.Tensor, Metrics]:
        cfg, model = self.cfg, self.model
        layers = sorted(set(cfg.align.layers) | {cfg.order.layer})
        live = model.forward(batch, layers)
        with torch.no_grad(), model.baseline():
            baseline = model.forward(batch, cfg.align.layers)

        a_live = self.align.trajectories(model, live, batch)
        with torch.no_grad():
            a_baseline = self.align.trajectories(model, baseline, batch)
        loss_a, metrics = self.align(a_live, a_baseline, training)

        key = (self.seed, step if training else -1, self.rank, micro)   # a tuple of ints: hash() is deterministic
        loss_o, m_order = self.order(model, batch, live, random.Random(hash(key)))
        metrics.update(m_order)

        loss_kl = kl_to_baseline(live.logits, baseline.logits, batch.labels)
        loss = cfg.kl_weight * loss_kl
        metrics["kl"] = float(loss_kl.detach())
        self.last_terms = {"kl": cfg.kl_weight * loss_kl}           # the weighted terms, for train.grad_probe (logging only)
        if loss_a is not None:
            loss = loss + cfg.align.weight * loss_a.to(loss.device)
            metrics["loss_align"] = float(loss_a.detach())
            self.last_terms["align"] = cfg.align.weight * loss_a.to(loss.device)
        if loss_o is not None:
            loss = loss + cfg.order.weight * loss_o.to(loss.device)
            metrics["loss_order"] = float(loss_o.detach())
            self.last_terms["order"] = cfg.order.weight * loss_o.to(loss.device)
        metrics["clips"] = float(len(batch))
        return loss, metrics
