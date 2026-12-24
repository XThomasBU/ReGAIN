"""Training entry point.

    # what `python -m regain.submit train ...` runs inside a job; resumes automatically from the latest checkpoint:
    torchrun --nproc_per_node 8 -m regain.train --run_dir <run_dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch

from . import checkpoint, distributed
from .config import Config
from .data import Captions, ClipDataset, build_batch, epoch_loader, iter_chunks, load_clip_list, micro_batches
from .method.objective import Objective
from .models import build_model
from .run import log_event


def grad_probe(terms: Dict[str, torch.Tensor], params: List[torch.Tensor]) -> Dict[str, float]:
    """Gradient norm of each weighted loss term (grad_*), its share of the summed norms (grad_share_*) and the cosines between
    terms (grad_cos_*). Logging only: autograd.grad accumulates nothing. REGAIN_GRAD_PROBE=0 turns it off."""
    grads = {}
    for name, t in terms.items():
        if t.requires_grad:
            g = torch.autograd.grad(t, params, retain_graph=True, allow_unused=True)
            grads[name] = torch.cat([(x if x is not None else torch.zeros_like(p)).detach().float().flatten() for x, p in zip(g, params)])
    norms = {k: float(v.norm()) for k, v in grads.items()}
    total = sum(norms.values())
    m = {f"grad_{k}": v for k, v in norms.items()}
    m.update({f"grad_share_{k}": (v / total if total > 0 else 0.0) for k, v in norms.items()})
    names = [k for k in grads if norms[k] > 0]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            m[f"grad_cos_{a}_{b}"] = float(torch.nn.functional.cosine_similarity(grads[a], grads[b], dim=0))
    return m


def file_sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:12]


def near_deadline(now: float, deadline: float, step_times: List[float], margin_s: float = 600.0) -> bool:
    """True if another optimizer step (1.5 x the slowest of the last 3) plus a checkpoint and validation (margin_s)
    would run past the job's deadline. Always False without a deadline (0)."""
    if deadline <= 0 or not step_times:
        return False
    return now + 1.5 * max(step_times[-3:]) + margin_s > deadline


def write_environment(run_dir: Path, job: str) -> Path:
    """Everything about the software and hardware a job ran on: <run>/env/<job>.txt."""
    import peft
    import transformers
    out = run_dir / "env" / f"{job}.txt"
    out.parent.mkdir(exist_ok=True)
    smi = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv"],
                         capture_output=True, text=True)
    pip = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True)
    lines = [f"host {socket.gethostname()}", f"python {platform.python_version()} ({sys.executable})",
             f"conda env {os.environ.get('CONDA_DEFAULT_ENV', '?')}", f"torch {torch.__version__} cuda {torch.version.cuda} "
             f"cudnn {torch.backends.cudnn.version()}", f"transformers {transformers.__version__} peft {peft.__version__}",
             f"CUDA_VISIBLE_DEVICES {os.environ.get('CUDA_VISIBLE_DEVICES', 'all')}", "", "# nvidia-smi", smi.stdout.strip(),
             "", "# pip freeze", pip.stdout.strip()]
    out.write_text("\n".join(lines) + "\n")
    return out


class Trainer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.run_dir = Path(cfg.run.dir)
        self.rank, self.world, self.device = distributed.init()
        tc = cfg.train
        self.accum = int(tc.grad_accum)
        if self.accum < 1:
            raise ValueError(f"train.grad_accum {tc.grad_accum} must be >= 1")
        self.global_batch = tc.micro_batch * self.world * self.accum

        torch.manual_seed(tc.seed)                          # identical LoRA init on every rank (also broadcast below)
        self.model = build_model(cfg.model, self.device)
        self.model.add_lora(cfg.model.lora)
        self.model.enable_gradient_checkpointing()
        self.params = self.model.trainable_parameters()
        distributed.broadcast_params(self.params)
        self.objective = Objective(cfg.method, self.model, self.run_dir, tc.seed, self.rank)
        tok = self.model.preprocessor.processor.tokenizer
        self.decode = lambda ids: tok.decode(ids, skip_special_tokens=True).strip()

        d = cfg.data
        clips = load_clip_list(d.train, d.train_root, d.exclude)
        val_clips = load_clip_list(d.val, d.val_root) if d.val else []
        end = tok.convert_tokens_to_ids("<|im_end|>")
        cap_file = d.captions.replace("{model}", cfg.model.name)
        self.captions = Captions(cap_file, clips + val_clips, tok, cfg.method.caption_max_tokens, end)
        self.log(f"captions {cap_file}: {len(clips) + len(val_clips) - self.captions.missing}/{len(clips) + len(val_clips)} "
                 f"train+val clips (clips without one are skipped; no captioning during training)")
        self.train_set = ClipDataset(clips, self.model.preprocessor, cfg.method.caption_prompt)
        self.val_set = ClipDataset(val_clips, self.model.preprocessor, cfg.method.caption_prompt) if d.val else None
        self.micro_per_epoch = len(self.train_set) // (tc.micro_batch * self.world)
        total = self.micro_per_epoch * tc.epochs // self.accum
        self.total = min(total, tc.max_steps) if tc.max_steps > 0 else total

        self.opt = torch.optim.AdamW([{"params": list(self.params), "lr": tc.lr}], weight_decay=tc.weight_decay)
        warm = int(tc.warmup_ratio * self.total)
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lambda s: (s + 1) / max(1, warm) if s < warm else
                                                       0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, self.total - warm))))
        self.step = self.saved_step = 0
        self.skipped_updates, self.step_times = 0, []
        ckpt = checkpoint.latest(self.run_dir)
        if ckpt is not None:
            checkpoint.load_adapter(self.model, ckpt)
            state = checkpoint.load_trainer_state(ckpt)
            self.opt.load_state_dict(state["optimizer"])
            self.sched.load_state_dict(state["scheduler"])
            self.step, self.total = int(state["step"]), int(state["total"])     # the schedule saved with the checkpoint
            self.saved_step = self.step
            print(f"[train] resumed from {ckpt} (step {self.step}/{self.total})", flush=True)
        if distributed.is_main():
            import peft
            import transformers
            job = os.environ.get("JOB_ID") or f"local_{time.strftime('%m%d-%H%M%S')}"
            gpus = ", ".join(sorted({torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())}))
            env = write_environment(self.run_dir, job)
            log_event(self.run_dir, f"job {job} on {socket.gethostname()}: {self.world} x {gpus}, "
                                    f"torch {torch.__version__} transformers {transformers.__version__} peft {peft.__version__} "
                                    f"(full environment: env/{env.name}); "
                                    f"{'resuming at' if self.step else 'starting'} step {self.step}/{self.total}")
            log_event(self.run_dir, f"data: clip list {d.train} (sha {file_sha(d.train)}), captions {cap_file} "
                                    f"(sha {file_sha(cap_file)}), validation {d.val or 'none'}")
        if self.step > 0:
            self.objective.align.finalize()
        self.log(f"{len(self.train_set)} clips, {self.micro_per_epoch} micro-batches/epoch/GPU, {self.world} GPUs x "
                 f"{tc.micro_batch} clips x {self.accum} accumulation = {self.global_batch} clips/step, {self.total} steps")

    # ------------------------------------------------------------------ loop
    def fit(self) -> None:
        tc = self.cfg.train
        if self.step == 0:
            self.validate()
        done_micro = self.step * self.accum
        sums: Dict[str, float] = {}
        counts: Dict[str, float] = {}
        stats: Dict[str, float] = {}
        t0, micro_in_step = time.time(), 0
        self.model.model.train()
        torch.cuda.reset_peak_memory_stats()
        while self.step < self.total:
            epoch, start = divmod(done_micro, self.micro_per_epoch)
            batches = micro_batches(len(self.train_set), tc.micro_batch, self.rank, self.world, tc.seed, epoch)[start:]
            for raw in epoch_loader(self.train_set, batches, tc.workers):
                done_micro += 1
                micro_in_step += 1
                batch = build_batch(raw, self.model, self.captions, self.cfg.method.min_steps, self.decode, stats)
                if batch is not None:
                    loss, m = self.objective(batch, self.step, micro_in_step)
                    if (micro_in_step == 1 and (self.step + 1) % tc.log_every == 0
                            and os.environ.get("REGAIN_GRAD_PROBE", "1") != "0"):
                        m.update(grad_probe(self.objective.last_terms, self.params))
                    (loss / self.accum).backward()
                    for k, v in {"loss": float(loss.detach()), **m}.items():
                        sums[k], counts[k] = sums.get(k, 0.0) + v, counts.get(k, 0.0) + 1
                if micro_in_step < self.accum:
                    continue
                self.optimizer_step(sums, counts, stats, time.time() - t0, done_micro)
                sums, counts, stats, micro_in_step, t0 = {}, {}, {}, 0, time.time()
                if self.step >= self.total:
                    break
                if self.step < self.total and distributed.max_across(float(near_deadline(
                        time.time(), float(os.environ.get("REGAIN_DEADLINE", 0)), self.step_times))) > 0:
                    self.save()                             # stop at a checkpoint instead of being killed mid-way
                    self.log(f"job time limit near: stopped after step {self.step} (checkpoint saved); "
                             f"the next job resumes from here")
                    return
        self.save()
        if distributed.is_main():
            (self.run_dir / "TRAINING_DONE").write_text(f"{self.step}\n")
        self.log("done")

    def optimizer_step(self, sums: Dict[str, float], counts: Dict[str, float], stats: Dict[str, float], elapsed: float,
                       done_micro: int) -> None:
        distributed.average_grads(self.params)
        grad_norm = torch.nn.utils.clip_grad_norm_(self.params, self.cfg.train.max_grad_norm)
        lr = self.opt.param_groups[0]["lr"]
        if math.isfinite(float(grad_norm)):   # a non-finite step is skipped; grads are synced, so all ranks skip together
            self.opt.step()
        else:
            self.skipped_updates += 1
            self.log(f"step {self.step + 1}: non-finite grad norm, update skipped")
        self.sched.step()
        self.opt.zero_grad(set_to_none=True)
        self.step += 1
        if self.step == 1:
            self.objective.align.finalize()
        keys = distributed.union_keys(sums)                 # every rank's micro-batches count (collectives run on all ranks)
        means = distributed.mean_metrics(sums, counts, keys)
        data = distributed.sum_across(stats, ["clips_seen", "clips_used", "dropped_decode", "dropped_short", "dropped_caption"])
        mem = distributed.max_across(torch.cuda.max_memory_allocated() / 2 ** 30)
        torch.cuda.reset_peak_memory_stats()
        self.step_times.append(elapsed)
        if distributed.is_main() and (self.step % self.cfg.train.log_every == 0 or self.step == 1):
            per_step = sum(self.step_times[-10:]) / len(self.step_times[-10:])
            rec = {"step": self.step, "epoch": round(done_micro / self.micro_per_epoch, 4), "lr": lr,
                   "grad_norm": float(grad_norm), "clipped": float(grad_norm) > self.cfg.train.max_grad_norm,
                   "skipped_updates": self.skipped_updates, **means, **{k: int(v) for k, v in data.items()},
                   "step_s": round(elapsed, 1), "clips_per_s": round(data["clips_used"] / max(elapsed, 1e-6), 2),
                   "eta_h": round((self.total - self.step) * per_step / 3600, 1), "gpu_mem_gb": round(mem, 1),
                   "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            with (self.run_dir / "train_log.jsonl").open("a") as f:
                f.write(json.dumps(rec) + "\n")
            show = " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()
                            if k not in ("step", "time"))
            self.log(f"step {self.step}/{self.total} {show}")
        if self.step % self.cfg.train.save_every == 0 or self.step in self.cfg.train.save_steps:
            self.save()

    def save(self) -> None:
        if self.step == self.saved_step:                    # same decision on every rank (no filesystem race)
            return
        self.saved_step = self.step
        if distributed.is_main():
            checkpoint.save(self.run_dir, self.step, self.model, self.opt, self.sched, {"total": self.total})
            log_event(self.run_dir, f"[ckpt] checkpoints/step_{self.step}")
        distributed.barrier()
        self.validate()

    # ------------------------------------------------------------------ held-out validation
    @torch.no_grad()
    def validate(self) -> None:
        """The objective's terms on the held-out clips (no update), logged to val_log.jsonl. Every rank runs the
        same number of micro-batches of its own shard."""
        if self.val_set is None:
            return
        t_val = time.time()
        tc = self.cfg.train
        n = len(self.val_set) if tc.val_limit <= 0 else min(tc.val_limit, len(self.val_set))
        idx = list(range(n))[self.rank::self.world]
        chunks = list(iter_chunks(idx, tc.micro_batch))[: distributed.min_across(len(idx) // tc.micro_batch)]
        was = self.model.model.training
        self.model.model.eval()
        sums: Dict[str, float] = {}
        counts: Dict[str, float] = {}
        try:
            for j, raw in enumerate(epoch_loader(self.val_set, chunks, tc.workers)):
                batch = build_batch(raw, self.model, self.captions, self.cfg.method.min_steps, self.decode)
                if batch is None:
                    continue
                loss, m = self.objective(batch, self.step, j, training=False)
                for k, v in {"loss": float(loss.detach()), **m}.items():
                    sums[k], counts[k] = sums.get(k, 0.0) + v, counts.get(k, 0.0) + 1
        finally:
            self.model.model.train(was)
        keys = ["loss", "kl", "loss_align", "loss_order", "nce_acc"] + [
            f"align{s}_L{L}" for s in ("", "_baseline") for L in self.cfg.method.align.layers]
        rec = {"step": self.step, **distributed.mean_metrics(sums, counts, keys),
               "val_s": round(time.time() - t_val, 1), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        if distributed.is_main():
            with (self.run_dir / "val_log.jsonl").open("a") as f:
                f.write(json.dumps(rec) + "\n")
            self.log(" ".join(f"{k}={v:.4g}" for k, v in rec.items() if k != "time"), tag="val")

    def log(self, msg: str, tag: str = "train") -> None:
        """Rank 0 only: to the job's output and to the run's timeline (run.log)."""
        if distributed.is_main():
            print(f"[{tag}] {msg}", flush=True)
            log_event(self.run_dir, f"[{tag}] {msg}")


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run_dir", required=True, help="existing run (contains config.yaml; create one with regain.submit train)")
    args = ap.parse_args(argv)
    cfg = Config.from_file(Path(args.run_dir) / "config.yaml")
    try:
        Trainer(cfg).fit()
    except BaseException as e:
        rank = os.environ.get("RANK", "0")
        log_event(Path(cfg.run.dir), f"FAILED in job {os.environ.get('JOB_ID', 'local')} (rank {rank}): {type(e).__name__}: "
                                     f"{str(e).splitlines()[0][:300] if str(e) else ''}")
        if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
            # one rank failing alone: destroy_process_group (finally) would wait on the other ranks' pending collectives until
            # the NCCL timeout, so the traceback is printed here and the process ends at once (torchrun then stops the rest)
            import traceback
            traceback.print_exc()
            sys.stderr.flush()
            sys.stdout.flush()
            os._exit(1)
        raise
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
