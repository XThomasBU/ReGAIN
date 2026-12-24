"""Download TimeBlind and Vinoground from Hugging Face at pinned revisions, then check them.

    python eval/download_benchmarks.py                   # both, into TIMEBLIND_DIR / VINOGROUND_DIR (see .env)
    python eval/download_benchmarks.py --only timeblind
    python eval/download_benchmarks.py --check           # only check what is already there

TimeBlind   https://huggingface.co/datasets/BaiqiL/TimeBlind (arXiv 2602.00288): data.jsonl (2400 questions) + videos/
            (1200 mp4), ~3.8 GB.
Vinoground  https://huggingface.co/datasets/HanSolo9682/Vinoground (arXiv 2410.02763): vinoground.csv, the text- and
            video-score question files (1000 each) and two video archives, unpacked to vinoground_videos/ and
            vinoground_videos_concated/ (1000 mp4 each), ~1.9 GB.
The question files are checked against their hashes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import load_env                                     # noqa: E402

TIMEBLIND = {"repo": "BaiqiL/TimeBlind", "revision": "bafceda3a2bd0e5128c390ec25fdc54e470a743d",
             "sha1": {"data.jsonl": "5f51be24bdeee24d96c2265a86e1d3fb6914aa23"}}
VINOGROUND = {"repo": "HanSolo9682/Vinoground", "revision": "82d7a9f43d132841720f2465508ea656198adfb2",
              "sha1": {"vinoground.csv": "0ad5721d63f2f8bb4848bdc2701ae26099c15ffd",
                       "vinoground_textscore.json": "75d89874014ec2e7c734299cad2b06116881214e",
                       "vinoground_videoscore.json": "1807da8dd3ac994be57ef7602743a0f0c754ea04"},
              "zips": ["vinoground_videos.zip", "vinoground_videos_concated.zip"]}


def git_sha1(path: Path) -> str:
    """The file's git blob hash (what the Hub lists for non-LFS files)."""
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def check(name: str, root: Path) -> bool:
    spec = TIMEBLIND if name == "timeblind" else VINOGROUND
    problems = []
    for f, want in spec["sha1"].items():
        if not (root / f).exists():
            problems.append(f"missing {f}")
        elif git_sha1(root / f) != want:
            problems.append(f"{f} differs from revision {spec['revision'][:12]}")
    if name == "timeblind":
        if (root / "data.jsonl").exists():
            rows = [json.loads(x) for x in (root / "data.jsonl").read_text().splitlines() if x.strip()]
            missing = sorted({Path(r["video_path"]).name for r in rows} - {p.name for p in (root / "videos").glob("*.mp4")})
            if len(rows) != 2400:
                problems.append(f"data.jsonl has {len(rows)} questions (expected 2400)")
            if missing:
                problems.append(f"{len(missing)} videos missing in videos/ (e.g. {missing[0]})")
    else:
        for split in ("text", "video"):
            f = root / f"vinoground_{split}score.json"
            if f.exists():
                missing = [r["video_name"] for r in json.loads(f.read_text()) if not (root / r["video_name"]).exists()]
                if missing:
                    problems.append(f"{len(missing)} videos of the {split}-score questions missing (e.g. {missing[0]})")
    print(f"[{name}] {root}: " + ("OK" if not problems else "; ".join(problems)), flush=True)
    return not problems


def download(name: str, root: Path) -> None:
    from huggingface_hub import hf_hub_download, snapshot_download
    root.mkdir(parents=True, exist_ok=True)
    if name == "timeblind":
        snapshot_download(TIMEBLIND["repo"], repo_type="dataset", revision=TIMEBLIND["revision"], local_dir=str(root))
        return
    for f in VINOGROUND["sha1"]:
        hf_hub_download(VINOGROUND["repo"], f, repo_type="dataset", revision=VINOGROUND["revision"], local_dir=str(root))
    for z in VINOGROUND["zips"]:
        target = root / z[:-4]
        if target.is_dir() and len(list(target.glob("*.mp4"))) >= 1000:
            print(f"[vinoground] {target} already unpacked", flush=True)
            continue
        path = hf_hub_download(VINOGROUND["repo"], z, repo_type="dataset", revision=VINOGROUND["revision"], local_dir=str(root))
        print(f"[vinoground] unpacking {z} ...", flush=True)
        with zipfile.ZipFile(path) as zf:
            zf.extractall(root)
        Path(path).unlink()                                          # the archive is not needed once unpacked


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["timeblind", "vinoground"])
    ap.add_argument("--check", action="store_true", help="only check the existing files")
    a = ap.parse_args()
    load_env()
    os.environ["HF_HUB_OFFLINE"] = "0"
    ok = True
    for name, var in (("timeblind", "TIMEBLIND_DIR"), ("vinoground", "VINOGROUND_DIR")):
        if a.only and a.only != name:
            continue
        root = Path(os.environ[var])
        if not a.check:
            download(name, root)
        ok &= check(name, root)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
