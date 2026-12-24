"""TimeBlind (and Vinoground) evaluation of Molmo2-4B: the baseline model, or with a ReGAIN LoRA adapter.

    python eval/evaluate.py                                         # the baseline model, TimeBlind
    python eval/evaluate.py --adapter <run>/checkpoints/step_203    # a trained adapter
    python eval/evaluate.py --benchmarks timeblind,vinoground --adapter ...
    python eval/evaluate.py --limit 8                               # quick check on the first 8 items

Protocol:
    timeblind   question + " Please output Yes or No." / " Please output A or B."; greedy, <= 256 new tokens;
                groups of 4 minimal-pair items: Acc (items), Q-Acc (question pairs), V-Acc (video pairs), I-Acc (all 4 right)
    vinoground  the dataset question as is; greedy, <= 128 new tokens; text / video / group score
Molmo2 sees each video through its own processor (2 fps sampling, PyAV decoding), bf16, sdpa attention, one GPU.
Results: <out>/<benchmark>.json with the scores and every response (default out: <adapter>/eval, or
eval/results/baseline_<model> for the baseline model). A finished result is not recomputed (--force to redo).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
from regain.env import load_dotenv                                     # noqa: E402


def load_env() -> None:
    """The repo's .env (TIMEBLIND_DIR, VINOGROUND_DIR, HF_HOME, ...); benchmark folders default to ${DATA_ROOT}/benchmarks."""
    load_dotenv()
    for k, name in (("TIMEBLIND_DIR", "TimeBlind"), ("VINOGROUND_DIR", "vinoground")):
        if not os.environ.get(k):
            if not os.environ.get("DATA_ROOT"):
                sys.exit(f"set DATA_ROOT (or {k}) in .env")
            os.environ[k] = str(Path(os.environ["DATA_ROOT"]) / "benchmarks" / name)


# ================================================================================================ benchmarks
def load_items(bench: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if bench == "timeblind":
        root = Path(os.environ["TIMEBLIND_DIR"])
        rows = [json.loads(x) for x in (root / "data.jsonl").read_text().splitlines() if x.strip()]
        suffix = {"yes_no": " Please output Yes or No.", "multiple_choice": " Please output A or B."}
        for r in rows:
            items.append({"key": str(r["index"]), "index": int(r["index"]), "type": r["type"], "max_new_tokens": 256,
                          "video": str(root / "videos" / Path(r["video_path"]).name),
                          "prompt": r["question"] + suffix.get(r["type"], "")})
    elif bench == "vinoground":
        root = Path(os.environ["VINOGROUND_DIR"])
        for split in ("text", "video"):
            for row in json.loads((root / f"vinoground_{split}score.json").read_text()):
                items.append({"key": f"{split}:{row['idx']}", "split": split, "idx": row["idx"], "gt": row["GT"],
                              "video": str(root / row["video_name"]), "prompt": row["question"], "max_new_tokens": 128})
    else:
        raise KeyError(f"unknown benchmark {bench!r} (timeblind | vinoground)")
    return items


def _yes_no(t: str) -> int:
    t = (t or "").strip().lower()
    for p in (r"final\s*answer\s*[:：]\s*(yes|no)", r"answer\s*[:：]\s*(yes|no)", r"the\s+answer\s+is\s*[:：]?\s*(yes|no)",
              r"\*\*\s*(yes|no)\s*\*\*", r"\b(yes|no)\s*[.!]?\s*$"):
        if m := re.search(p, t):
            return int(m.group(1) == "yes")
    found = re.findall(r"\b(yes|no)\b", t)
    return int(found[-1] == "yes") if found else -1


def _a_b(t: str) -> int:
    t = (t or "").strip()
    for p in (r"final\s*answer\s*[:：]\s*([ABab])\b", r"answer\s*[:：]\s*([ABab])\b", r"the\s+answer\s+is\s*[:：]?\s*([ABab])\b",
              r"\*\*\s*([ABab])\s*\*\*", r"\(([ABab])\)"):
        if m := re.search(p, t, re.IGNORECASE):
            return int(m.group(1).upper() == "A")
    found = re.findall(r"\b([ABab])\b", t)
    return int(found[-1].upper() == "A") if found else -1


def score_timeblind(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Groups of 4 (index // 4) with answers yes/A, no/B, no/B, yes/A; I_Acc = all four right."""
    groups: Dict[int, Dict[int, int]] = defaultdict(dict)
    for r in records:
        groups[r["index"] // 4][r["index"] % 4] = _yes_no(r["response"]) if r["type"] == "yes_no" else _a_b(r["response"])
    gt = {0: 1, 1: 0, 2: 0, 3: 1}
    invalid = sum(1 for g in groups.values() for a in g.values() if a == -1)   # answers with no yes/no (A/B): format check
    acc = q = v = i_acc = n = 0
    for g in groups.values():
        if len(g) != 4:
            continue
        n += 1
        ok = {k: g[k] == gt[k] for k in range(4)}
        acc += sum(ok.values())
        q += int(ok[0] and ok[1]) + int(ok[2] and ok[3])
        v += int(ok[0] and ok[2]) + int(ok[1] and ok[3])
        i_acc += int(all(ok.values()))
    return {"I_Acc": 100 * i_acc / max(n, 1), "Acc": 100 * acc / max(4 * n, 1), "Q_Acc": 100 * q / max(2 * n, 1),
            "V_Acc": 100 * v / max(2 * n, 1), "groups": n, "invalid": invalid}


def score_vinoground(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    cats: Dict[str, List[str]] = {}
    with open(Path(os.environ["VINOGROUND_DIR"]) / "vinoground.csv", encoding="utf-8") as f:
        for row in list(csv.reader(f))[1:]:
            cats[row[0]] = ["all", row[1]] + [c for c in row[2].split(";") if c]
    by = {(r["split"], r["idx"]): r for r in records}
    ok = lambda r: r["response"].strip()[: len(r["gt"])].lower() == r["gt"].lower()
    tot, text, video, group = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(int)
    for index, cs in cats.items():
        rs = [by.get((s, f"{index}_{p}")) for s in ("text", "video") for p in ("pos", "neg")]
        if not all(rs):
            continue
        t_ok, v_ok = ok(rs[0]) and ok(rs[1]), ok(rs[2]) and ok(rs[3])
        for c in cs:
            tot[c] += 1
            text[c] += t_ok
            video[c] += v_ok
            group[c] += t_ok and v_ok
    pct = lambda d, c: 100 * d[c] / max(tot[c], 1)
    return {"group": pct(group, "all"), "text": pct(text, "all"), "video": pct(video, "all"), "pairs": tot["all"],
            "by_category": {c: {"group": pct(group, c), "text": pct(text, c), "video": pct(video, c)} for c in sorted(tot)}}


SCORERS: Dict[str, Callable] = {"timeblind": score_timeblind, "vinoground": score_vinoground}
SHOW = {"timeblind": ("Acc", "Q_Acc", "V_Acc", "I_Acc"), "vinoground": ("text", "video", "group")}


# ================================================================================================ model
class Molmo2:
    """Molmo2 with its own video sampling (2 fps) through its processor, decoded with PyAV."""

    def __init__(self, hf_id: str, revision: Optional[str], adapter: Optional[Path] = None):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.model = AutoModelForImageTextToText.from_pretrained(hf_id, revision=revision, trust_remote_code=True,
                                                                 dtype=torch.bfloat16, attn_implementation="sdpa",
                                                                 device_map={"": "cuda:0"})
        if adapter is not None:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, str(adapter)).eval()
            print(f"[eval] adapter {adapter} attached", flush=True)
        self.processor = AutoProcessor.from_pretrained(hf_id, revision=revision, trust_remote_code=True, dtype=torch.bfloat16)
        self._force_pyav()

    def _force_pyav(self) -> None:
        """Molmo2's own decoder + timestamp sampler (transformers' default loader picks slightly different frames)."""
        import importlib
        vp = self.processor.video_processor
        load_video = importlib.import_module(type(vp).__module__).load_video

        def fetch(urls, sample_timestamps_fn=None):
            if isinstance(urls, list):
                return list(zip(*[fetch(u, sample_timestamps_fn) for u in urls]))
            return load_video(urls, backend="pyav", sample_timestamps_fn=sample_timestamps_fn)

        vp.fetch_videos = fetch

    def prepare(self, video: str, prompt: str) -> Dict[str, Any]:
        """The model inputs for one question (CPU tensors): video decoding, frame sampling, crops, prompt tokens."""
        import torch
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "video", "video": video}, {"type": "text", "text": prompt}]}],
            tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        return {k: v for k, v in inputs.items() if torch.is_tensor(v)}

    def generate(self, inputs: Dict[str, Any], max_new_tokens: int) -> str:
        import torch
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.processor.tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


# ================================================================================================ run
def result_file(out_dir: Path, bench: str) -> Path:
    return out_dir / f"{bench}.json"


def evaluate(wrapper, bench: str, out_dir: Path, tag: Dict[str, Any], limit: int = 0) -> Dict[str, Any]:
    """Answer every item of `bench`, score, and write <out_dir>/<bench>.json (scores + every response)."""
    from concurrent.futures import ThreadPoolExecutor
    import torch
    items = load_items(bench)
    if limit > 0:
        items, out_dir = items[:limit], out_dir / "check"
    prepare = lambda it: wrapper.prepare(it["video"], it["prompt"])   # noqa: E731
    records, failed, t0 = [], 0, time.time()
    with ThreadPoolExecutor(max_workers=1) as pool:              # the next question's inputs load while the GPU generates
        nxt = pool.submit(prepare, items[0]) if items else None
        for n, it in enumerate(items, 1):
            cur, nxt = nxt, (pool.submit(prepare, items[n]) if n < len(items) else None)
            try:
                text = wrapper.generate(cur.result(), it["max_new_tokens"])
            except Exception as e:                                   # unreadable video, out of memory: counted, scored wrong
                failed, text = failed + 1, ""
                print(f"[eval/{bench}] failed {it['key']}: {type(e).__name__}: {str(e)[:200]}", flush=True)
                torch.cuda.empty_cache()
            records.append({**{k: v for k, v in it.items() if k not in ("prompt", "max_new_tokens")}, "response": text})
            if n % 200 == 0 or n == len(items):
                print(f"[eval/{bench}] {n}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    if items and failed == len(items):
        raise RuntimeError(f"{bench}: every one of the {len(items)} items failed; no result written")
    scores = {**SCORERS[bench](records), "failed": failed,
              "failed_keys": [r["key"] for r in records if r["response"] == ""], "items": len(items)}
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    payload = {**tag, "benchmark": bench, "gpu": gpu, "seconds": round(time.time() - t0), "limit": limit or None,
               "time": time.strftime("%Y-%m-%d %H:%M:%S"), "scores": scores, "records": records}
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f".{bench}.json.tmp{os.getpid()}"     # atomic: a crash mid-write leaves no result file
    tmp.write_text(json.dumps(payload) + "\n")
    tmp.replace(result_file(out_dir, bench))
    return scores


def show(bench: str, scores: Dict[str, Any], label: str) -> str:
    vals = "  ".join(f"{k.replace('_', '-')} {scores[k]:.1f}" for k in SHOW[bench])
    return f"[{bench}] {label}: {vals}" + (f"  ({scores['failed']} failed)" if scores.get("failed") else "")


def main(argv: Optional[List[str]] = None) -> None:
    import yaml
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="molmo2_4b", help="configs/models/<model>.yaml (base model id and revision)")
    ap.add_argument("--adapter", type=Path, help="a LoRA checkpoint folder (adapter_model.safetensors + adapter_config.json)")
    ap.add_argument("--benchmarks", default="timeblind", help="comma list of timeblind, vinoground")
    ap.add_argument("--out", type=Path, help="result folder (default: <adapter>/eval or eval/results/baseline_<model>)")
    ap.add_argument("--limit", type=int, default=0, help="first N items only (quick check, written to <out>/check)")
    ap.add_argument("--force", action="store_true", help="re-evaluate even if a result file exists")
    a = ap.parse_args(argv)
    load_env()
    m = yaml.safe_load((REPO / "configs" / "models" / f"{a.model}.yaml").read_text())["model"]
    benches = [b.strip() for b in a.benchmarks.split(",") if b.strip()]
    for b in benches:
        if b not in SCORERS:
            ap.error(f"unknown benchmark {b!r} ({', '.join(SCORERS)})")
    if a.adapter is not None:
        cfg = json.loads((a.adapter / "adapter_config.json").read_text())
        if cfg.get("base_model_name_or_path") != m["hf_id"]:
            raise SystemExit(f"{a.adapter} was trained on {cfg.get('base_model_name_or_path')}, not {m['hf_id']}")
        if cfg.get("revision") not in (None, m["revision"]):
            print(f"[eval] warning: adapter revision {cfg.get('revision')} != {m['revision']}", flush=True)
    out = a.out or (a.adapter / "eval" if a.adapter is not None else HERE / "results" / f"baseline_{a.model}")
    label = str(a.adapter) if a.adapter is not None else f"baseline {m['hf_id']}"
    todo = []
    for b in benches:
        f = result_file(out, b)
        if f.exists() and not a.force and not a.limit:
            print(show(b, json.loads(f.read_text())["scores"], label) + f"  [cached: {f}]", flush=True)
        else:
            todo.append(b)
    if not todo:
        return
    for b in todo:
        try:
            load_items(b)
        except FileNotFoundError as e:
            sys.exit(f"{e.filename} not found: run python eval/download_benchmarks.py")
    wrapper = Molmo2(m["hf_id"], m["revision"], a.adapter)
    tag = {"base": m["hf_id"], "revision": m["revision"], "adapter": str(a.adapter) if a.adapter else None}
    for b in todo:
        scores = evaluate(wrapper, b, out, tag, a.limit)
        print(show(b, scores, label) + (" [check only]" if a.limit else f"  -> {result_file(out, b)}"), flush=True)


if __name__ == "__main__":
    main()
