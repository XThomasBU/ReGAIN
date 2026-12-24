"""Run captioning and training: right here (SCHEDULER=local, the default) or as SGE batch jobs (SCHEDULER=sge).

    python -m regain.submit check                                   # videos + captions present?
    python -m regain.submit captions --gpus 8                       # the baseline model's own captions (KL term)
    python -m regain.submit train [--gpus 8] [--smoke] [--name NAME] [--set key=value ...] [--dry_run]

Training jobs run the run's own code snapshot (<run_dir>/code, see run.py). Job scripts and raw logs go to <run_dir>/jobs and
<run_dir>/logs; the readable timeline is <run_dir>/run.log. With --dry_run the run folder and job script are written but
nothing is started.

local: commands run in the foreground on this machine's GPUs, in the active conda env. Training is one torchrun over --gpus
GPUs; `bash <run_dir>/jobs/train.sh` resumes it from the latest checkpoint.
sge: a training run is a chain of `cluster.train.chain` jobs, each held on the previous one; every job resumes from the
latest checkpoint and exits at once when the run is finished.
"""
from __future__ import annotations

import argparse
import os
import re
import shlex
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import List, Optional

from .config import DEFAULT_DATA, DEFAULT_MODEL, Config, JobConfig, load_config
from .run import code_dir, create_run, log_event

ENV_EXPORTS = """export PYTHONPATH={repo}:${{PYTHONPATH:-}}
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NCCL_P2P_DISABLE=1
export TMPDIR=$(mktemp -d /tmp/regain.XXXXXX); trap 'rm -rf "$TMPDIR"' EXIT     # node-local temp (data-loader workers)
unset TRANSFORMERS_CACHE                                                        # HF_HOME says where the cache is
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TRITON_CACHE_DIR=$TMPDIR/triton"""


def local(cfg: Config) -> bool:
    if cfg.cluster.scheduler not in ("local", "sge"):
        raise ValueError(f"cluster.scheduler {cfg.cluster.scheduler!r} (local | sge)")
    return cfg.cluster.scheduler == "local"


def render(cfg: Config, job: JobConfig, name: str, log_dir: Path, command: str) -> str:
    c = cfg.cluster
    code = code_dir(cfg)
    env = ["set -a; [ -f .env ] && source .env; set +a", ENV_EXPORTS.format(repo=code),
           'echo "host $(hostname) gpus ${CUDA_VISIBLE_DEVICES:-all}"', command]
    if local(cfg):                                          # runs in the caller's shell environment (conda env already active)
        return "\n".join(["#!/bin/bash", "set -euo pipefail", f"cd {code}", *env]) + "\n"
    lines = ["#!/bin/bash -l", f"#$ -N {name}", "#$ -j y", f"#$ -o {log_dir}", f"#$ -l h_rt={job.h_rt}",
             f"#$ -l gpus={job.gpus}", f"#$ -l gpu_c={job.gpu_c}", f"#$ -pe omp {job.omp}"]
    if c.project:
        lines.insert(1, f"#$ -P {c.project}")
    if job.gpu_memory:
        lines.append(f"#$ -l gpu_memory={job.gpu_memory}")
    body = ["set -euo pipefail", c.conda_setup, f"conda activate {cfg.model.env}", f"cd {code}", *env]
    return "\n".join(lines + [""] + [b for b in body if b]) + "\n"


def run_here(script: Path, log: Path, gpus: Optional[str] = None) -> int:
    """Run a job script in the foreground, its output both on the terminal and in `log`."""
    env = {k: v for k, v in os.environ.items() if k != "JOB_ID"}
    if gpus is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpus
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as f, subprocess.Popen(["bash", str(script)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                              text=True, env=env) as p:
        for line in p.stdout:
            sys.stdout.write(line)
            f.write(line)
    return p.returncode


def check_env(cfg: Config) -> None:
    active = os.environ.get("CONDA_DEFAULT_ENV", "")
    if cfg.model.env and active != cfg.model.env:
        print(f"[submit] warning: {cfg.model.name} expects conda env {cfg.model.env!r}, active is {active or 'none'!r}", flush=True)


def job_name(prefix: str, run_name: str) -> str:
    return (prefix + re.sub(r"[^A-Za-z0-9_]", "", run_name))[:60]


def qsub(script: Path, hold: Optional[str] = None) -> str:
    cmd = ["qsub", "-terse"] + (["-hold_jid", hold] if hold else []) + [str(script)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    return out.split(".")[0]


def submit_train(cfg: Config, gpus: int, chain: int, dry_run: bool = False) -> List[str]:
    run = Path(cfg.run.dir)
    job = JobConfig(**{**cfg.cluster.train.__dict__, "gpus": gpus})
    (run / "jobs").mkdir(exist_ok=True)
    (run / "logs").mkdir(exist_ok=True)
    h, m, s = (int(x) for x in job.h_rt.split(":"))
    deadline = "" if local(cfg) else f"export REGAIN_DEADLINE=$(( $(date +%s) + {h * 3600 + m * 60 + s} ))   # this job's end (h_rt)\n"
    command = (f'[ -f {run}/TRAINING_DONE ] && {{ echo "run already finished"; exit 0; }}\n' + deadline +
               f"torchrun --nnodes 1 --nproc_per_node {gpus} --rdzv_backend c10d "
               f"--rdzv_endpoint localhost:$((20000 + ${{JOB_ID:-$$}} % 20000)) -m regain.train --run_dir {run} "
               f'|| {{ rc=$?; echo "$(date "+%F %T")  job ${{JOB_ID:-local}} exited with code $rc (logs/)" >> {run}/run.log; '
               f"exit $rc; }}")
    script = run / "jobs" / "train.sh"
    script.write_text(render(cfg, job, job_name("T", cfg.run.name), run / "logs", command))
    if dry_run:
        print(f"[submit] wrote {script} (not run)")
        return []
    if local(cfg):
        check_env(cfg)
        log_event(run, f"started here on {gpus} GPUs ({socket.gethostname()}, pid {os.getpid()})")
        rc = run_here(script, run / "logs" / "train.log")
        if rc != 0:
            raise SystemExit(f"[submit] training exited with code {rc}; rerun `bash {script}` to resume")
        return []
    ids: List[str] = []
    for _ in range(max(1, chain)):
        ids.append(qsub(script, hold=ids[-1] if ids else None))
    with (run / "jobs" / "chain.txt").open("a") as f:
        f.write(" ".join(ids) + "\n")
    log_event(run, f"submitted on {gpus} GPUs: jobs {' -> '.join(ids)}")
    print(f"[submit] {cfg.run.name}: jobs {' -> '.join(ids)}\n[submit] follow: tail -f {run}/run.log", flush=True)
    return ids


def submit_captions(cfg: Config, model: str, data: str, shards: int, dry_run: bool = False, overrides: List[str] = ()) -> List[str]:
    """Captioning (regain/captions.py): `shards` one-GPU tasks (SGE array job / here: one per GPU, all at once), then
    the merge."""
    from .captions import caption_path
    root = Path(str(caption_path(cfg)) + ".shards")
    (root / "logs").mkdir(parents=True, exist_ok=True)
    base = f"python -m regain.captions --model {model} --data {data} --shards {shards}" + (
        " --set " + " ".join(shlex.quote(o) for o in overrides) if overrides else "")
    job = JobConfig(**{**cfg.cluster.captions.__dict__, "gpus": 1})
    gen = render(cfg, job, job_name("C", f"{cfg.model.name}_{cfg.data.name}"), root / "logs", f"{base} --shard $((SGE_TASK_ID - 1))")
    gen = gen.replace("#$ -j y\n", f"#$ -j y\n#$ -t 1-{shards}\n", 1)
    mrg = render(cfg, JobConfig(**{**job.__dict__, "gpus": 0, "gpu_memory": "", "h_rt": "01:00:00", "omp": 2}),
                 job_name("CM", f"{cfg.model.name}_{cfg.data.name}"), root / "logs", f"{base} --merge")
    mrg = "\n".join(l for l in mrg.splitlines() if not l.startswith(("#$ -l gpus=", "#$ -l gpu_c="))) + "\n"
    (root / "generate.sh").write_text(gen)
    (root / "merge.sh").write_text(mrg)
    if dry_run:
        print(f"[submit] wrote {root}/generate.sh and merge.sh (not run)")
        return []
    if local(cfg):
        check_env(cfg)
        os.environ.pop("SGE_TASK_ID", None)
        threads = []
        for k in range(shards):                             # shard k on GPU k
            sh = root / f"generate_{k}.sh"
            sh.write_text(render(cfg, job, "", root / "logs", f"{base} --shard {k}"))
            threads.append(threading.Thread(target=run_here, args=(sh, root / "logs" / f"shard_{k}.log", str(k))))
            threads[-1].start()
        for t in threads:
            t.join()
        if run_here(root / "merge.sh", root / "logs" / "merge.log"):
            raise SystemExit(f"[submit] captioning failed (logs in {root / 'logs'}); rerun to resume")
        return []
    gid = qsub(root / "generate.sh")
    mid = qsub(root / "merge.sh", hold=gid)
    print(f"[submit] captions {cfg.model.name}: {shards} shards job {gid}, merge job {mid} -> {caption_path(cfg)}", flush=True)
    return [gid, mid]


SMOKE = ["train.max_steps=2", "train.save_every=2", "train.val_limit=8", "train.grad_accum=1", "cluster.train.h_rt=02:00:00"]


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    t = sub.add_parser("train")
    t.add_argument("--model", default=DEFAULT_MODEL)
    t.add_argument("--data", default=DEFAULT_DATA)
    t.add_argument("--name", default="", help="run folder name under RUNS_ROOT (default <model>_<timestamp>)")
    t.add_argument("--note", default="")
    t.add_argument("--gpus", type=int, default=0, help="default: cluster.train.gpus (8)")
    t.add_argument("--chain", type=int, default=0, help="SGE: jobs in the resume chain (default: cluster.train.chain)")
    t.add_argument("--smoke", action="store_true", help="2 optimizer steps of one micro-batch per GPU")
    t.add_argument("--set", nargs="*", action="extend", default=[], metavar="KEY=VALUE")
    t.add_argument("--dry_run", action="store_true", help="create the run folder and job script, start nothing")
    t.add_argument("--allow_missing", action="store_true", help="start even if some videos or captions are missing (skipped)")
    k = sub.add_parser("check", help="do the videos and captions for training exist? (also run by `train`)")
    k.add_argument("--model", default=DEFAULT_MODEL)
    k.add_argument("--data", default=DEFAULT_DATA)
    c = sub.add_parser("captions", help="the baseline model's own captions for the train + val clips (KL term)")
    c.add_argument("--model", default=DEFAULT_MODEL)
    c.add_argument("--data", default=DEFAULT_DATA)
    c.add_argument("--shards", type=int, default=0, help="default: 24 on SGE, 1 per GPU here (= --gpus)")
    c.add_argument("--gpus", type=int, default=1, help="local: GPUs to caption on (one shard each)")
    c.add_argument("--set", nargs="*", action="extend", default=[], metavar="KEY=VALUE")
    c.add_argument("--dry_run", action="store_true")
    args = ap.parse_args(argv)

    if args.what == "check":
        from .data import check_data
        problems = check_data(load_config(args.model, args.data))
        print("[check] all videos and captions present" if not problems else "[check] problems: " + "; ".join(problems))
        raise SystemExit(1 if problems else 0)
    if args.what == "captions":
        cfg = load_config(args.model, args.data, list(args.set))
        shards = args.shards or (args.gpus if local(cfg) else 24)
        submit_captions(cfg, args.model, args.data, shards, args.dry_run, list(args.set))
        return
    overrides = list(args.set)
    probe = load_config(args.model, args.data, overrides)
    from .data import check_data
    problems = check_data(probe)
    if problems and not (args.allow_missing or args.dry_run):
        raise SystemExit("[check] not starting: " + "; ".join(problems) +
                         "\n[check] (--allow_missing starts anyway; those clips are then skipped during training)")
    gpus = args.gpus or probe.cluster.train.gpus
    chain = args.chain or probe.cluster.train.chain
    name = args.name
    if args.smoke:
        overrides += SMOKE
        chain = 1
        name = (name or f"{probe.model.name}_{time.strftime('%Y%m%d-%H%M%S')}") + "_smoke"
    cfg = create_run(args.model, args.data, name, overrides, args.note)
    submit_train(cfg, gpus, chain, args.dry_run)


if __name__ == "__main__":
    main()
