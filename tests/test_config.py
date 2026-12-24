"""The resolved config is the paper's Molmo2-4B setting, and a run folder can be created without a GPU."""
import json

import yaml

from regain.config import Config, load_config
from regain.env import REPO_ROOT

# The Molmo2-4B setting behind the paper's results.
PAPER = {
    "model.hf_id": "allenai/Molmo2-4B", "model.revision": "042abfa7a38879a376cec03d949eff0aefaa0600", "model.num_frames": 16,
    "model.attn": "sdpa", "model.lora.layers": "0-34", "model.lora.rank": 16, "model.lora.alpha": 64, "model.lora.dropout": 0.05,
    "model.lora.targets": ["self_attn.att_proj", "self_attn.attn_out", "mlp.ff_proj", "mlp.ff_out"],
    "method.align.layers": [19, 20, 21], "method.align.target.margin": 0.2, "method.align.target.cap": 0.95,
    "method.align.weight": 3.0, "method.order.layer": 35, "method.order.transforms": ["reverse", "shuffle"],
    "method.order.k": 2, "method.order.weight": 1.0, "method.order.tau": 0.1, "method.kl_weight": 1.0, "method.min_steps": 6,
    "method.caption_prompt": "In one short sentence, describe what is happening in this video.", "method.caption_max_tokens": 100,
    "train.epochs": 2, "train.grad_accum": 16, "train.micro_batch": 4, "train.lr": 1e-5, "train.weight_decay": 0.05,
    "train.max_grad_norm": 1.0, "train.warmup_ratio": 0.1, "train.seed": 42, "train.save_every": 22, "train.max_steps": 0,
    "cluster.train.gpus": 8, "data.name": "cia_llava",
}


def get(d, dotted):
    for k in dotted.split("."):
        d = d[k]
    return d


def test_resolved_config_is_the_paper_setting():
    cfg = load_config().to_dict()
    bad = {k: (get(cfg, k), v) for k, v in PAPER.items() if get(cfg, k) != v}
    assert not bad, bad
    assert cfg["train"]["micro_batch"] * cfg["cluster"]["train"]["gpus"] * cfg["train"]["grad_accum"] == 512


def test_steps_per_run():
    """203 optimizer steps: 52,054 listed clips (the 394 held-out stems are not in the list), 512 clips per step, 2 epochs."""
    clips = json.loads((REPO_ROOT / "assets" / "splits" / "cia_llava.json").read_text())
    assert (len(clips) // 32) * 2 // 16 == 203


def test_dry_run_writes_the_run_folder(tmp_path, monkeypatch):
    from regain import submit
    monkeypatch.setattr("regain.data.check_data", lambda cfg: [])
    submit.main(["train", "--dry_run", "--name", "dry"])
    run = tmp_path / "runs" / "dry"
    cfg = Config.from_file(run / "config.yaml")
    assert cfg.run.dir == str(run) and cfg.data.train == str(run / "code" / "assets" / "splits" / "cia_llava.json")
    script = (run / "jobs" / "train.sh").read_text()
    assert "--nproc_per_node 8" in script and "-m regain.train" in script
    assert (run / "code" / "regain" / "train.py").exists() and json.loads((run / "meta.json").read_text())["name"] == "dry"
    submit.main(["train", "--dry_run", "--smoke", "--gpus", "2", "--name", "s"])
    s = yaml.safe_load((tmp_path / "runs" / "s_smoke" / "config.yaml").read_text())
    assert s["train"]["max_steps"] == 2 and s["train"]["grad_accum"] == 1
