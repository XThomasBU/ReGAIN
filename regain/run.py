"""Run directories: ${RUNS_ROOT}/<name>/ is everything about one training run.

    config.yaml    the merged config, written once at creation (every later job reads it)
    code/          read-only snapshot of the repo at creation; every job of the run executes this copy
    meta.json      provenance: when, where, the exact command, git commit, code hash
    run.log        human-readable timeline: creation, jobs (host, GPUs, versions), steps, validation, checkpoints, failures
    targets.json   the alignment targets, measured on the baseline model during step 1
    train_log.jsonl  val_log.jsonl  checkpoints/  jobs/  logs/ (raw job output)  env/ (software and hardware per job)
"""
from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import socket
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import List

from .config import Config, load_config
from .env import REPO_ROOT, load_dotenv

SNAPSHOT = ("regain", "configs", "assets", "eval", "scripts", "pyproject.toml")


def runs_root() -> Path:
    load_dotenv()
    root = os.environ.get("RUNS_ROOT")
    if not root:
        raise KeyError("RUNS_ROOT is not set (add it to .env)")
    return Path(root)


def log_event(run_dir: Path, msg: str) -> None:
    """Append one timestamped line to <run_dir>/run.log."""
    with (Path(run_dir) / "run.log").open("a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}\n")


def code_dir(cfg: Config) -> Path:
    """Where a run's jobs execute: its snapshot, or this checkout for jobs without a run (captions)."""
    code = Path(cfg.run.dir) / "code" if cfg.run.dir else None
    return code if code is not None and code.is_dir() else REPO_ROOT


def _git(*args: str) -> str:
    out = subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else ""


def snapshot_code(dest: Path) -> str:
    """Copy the repo's code + configs into dest, make the files read-only, return a hash of the copied tree."""
    junk = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache", "*.egg-info", "results")
    for name in SNAPSHOT:
        src = REPO_ROOT / name
        if src.is_dir():
            shutil.copytree(src, dest / name, ignore=junk)
        elif src.exists():
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest / name)
    h = hashlib.sha256()
    for f in sorted(p for p in dest.rglob("*") if p.is_file()):
        h.update(str(f.relative_to(dest)).encode() + b"\0" + f.read_bytes())
        f.chmod(f.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    if (REPO_ROOT / ".env").exists():                       # machine paths the jobs source: owner-only
        shutil.copy2(REPO_ROOT / ".env", dest / ".env")
        (dest / ".env").chmod(0o600)
    return h.hexdigest()[:12]


def create_run(model: str, data: str, name: str = "", overrides: List[str] = (), note: str = "") -> Config:
    """New run in ${RUNS_ROOT}/<name>: snapshot the code, freeze the config, record provenance.
    Refuses a folder that already holds a run (runs are never overwritten)."""
    probe = load_config(model, data, list(overrides))
    name = name or f"{probe.model.name}_{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = runs_root() / name
    if (run_dir / "config.yaml").exists() or (run_dir / "code").exists():
        raise FileExistsError(f"{run_dir} already holds a run; pick a new --name")
    run_dir.mkdir(parents=True, exist_ok=True)
    code_sha = snapshot_code(run_dir / "code")
    previous = os.environ.get("REGAIN_REPO")
    os.environ["REGAIN_REPO"] = str(run_dir / "code")       # repo files the configs name (splits) resolve inside the snapshot
    try:
        cfg = load_config(model, data, list(overrides))
    finally:
        os.environ["REGAIN_REPO"] = previous if previous is not None else str(REPO_ROOT)
    cfg.run.name, cfg.run.dir, cfg.run.note = name, str(run_dir), note
    cfg.save(run_dir / "config.yaml")

    commit = _git("rev-parse", "HEAD")
    dirty = bool(_git("status", "--porcelain"))
    if commit and dirty:
        (run_dir / "code" / "git.diff").write_text(_git("diff", "HEAD") + "\n")
    command = shlex.join(["python", "-m", f"regain.{Path(sys.argv[0]).stem}"] + sys.argv[1:])
    meta = {"name": name, "note": note, "host": socket.gethostname(), "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "command": command, "model": model, "data": data, "overrides": list(overrides), "code_sha": code_sha,
            "git": {"commit": commit, "dirty": dirty}}
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    log_event(run_dir, f"created on {meta['host']}: {command}")
    log_event(run_dir, f"code {code_sha} (git {commit[:10] or 'none'}{' + uncommitted changes' if dirty else ''})")
    print(f"[run] {run_dir}", flush=True)
    return cfg
