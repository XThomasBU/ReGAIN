"""Training data from the raw public releases: clip lists, and the videos they need (driven by the scripts in data/).

The raw sources are downloaded first (data/download_*.sh) into ${RAW_DIR} (default ${DATA_ROOT}/raw):
    raw/cia_annotations/cia-<charades|ssv2>-train.csv     Chirality in Action (bpiyush/chirality-in-action)
    raw/charades/Charades_v1.zip                          Charades, original resolution
    raw/ssv2/<id>.webm                                    Something-Something v2
    raw/llava_video_178k/<subset>/*.json, *.tar.gz        LLaVA-Video-178K annotations + video archives (lmms-lab/LLaVA-Video-178K)

A clip list is {clip_id: {"path": ..., "source": "cia" | "llava", ...}} with paths relative to the video root
${DATA_ROOT}/videos:
    videos/cia/charades_<id>_<start>_<end>.mp4   Chirality in Action (CiA) segment of a Charades video, trimmed at [start, end]
    videos/cia/ssv2_<id>.mp4                     CiA SSv2 video, converted to mp4
    videos/llava/<path in the release>           LLaVA-Video-178K video (entries carry their "subset")

    python -m regain.prepare_data build    --out my_list.json --cia charades,ssv2 --llava 30_60_s_youtube_v0_1:20000 [--seed 0]
    python -m regain.prepare_data subsets  [--lists ...]          # the LLaVA-Video subsets the lists need
    python -m regain.prepare_data charades [--lists ...] [--workers 8]
    python -m regain.prepare_data ssv2     [--lists ...]
    python -m regain.prepare_data llava    [--lists ...]          # extracts only the listed videos from the archives
    python -m regain.prepare_data link     --cia <dir of CiA mp4s> --llava <LLaVA-Video-178K dir>
    python -m regain.prepare_data check    [--lists ...]

--lists defaults to the training clips (assets/splits/cia_llava.json) and the validation clips (assets/splits/cia_val200.json).
Every step skips what is already there, so it can be rerun after an interruption. Rebuilt clips are re-encoded (H.264,
original resolution and frame rate).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

from .env import REPO_ROOT, load_dotenv

DEFAULT_LISTS = [REPO_ROOT / "assets" / "splits" / "cia_llava.json", REPO_ROOT / "assets" / "splits" / "cia_val200.json"]
H264 = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p"]


def data_root() -> Path:
    load_dotenv()
    if not os.environ.get("DATA_ROOT"):
        sys.exit("DATA_ROOT is not set (add it to .env)")
    return Path(os.environ["DATA_ROOT"])


def video_root() -> Path:
    return data_root() / "videos"


def raw_dir() -> Path:
    load_dotenv()
    return Path(os.environ.get("RAW_DIR") or data_root() / "raw")


def _raw(rel: str, script: str) -> Path:
    p = raw_dir() / rel
    if not p.exists():
        sys.exit(f"{p} not found: download the raw sources first (bash data/{script})")
    return p


def cia_origin(name: str) -> Optional[Dict]:
    """charades_<id>_<start>_<end> / ssv2_<id> (file stem) -> where the clip comes from."""
    m = re.fullmatch(r"charades_([A-Z0-9]{5})_([0-9.]+)_([0-9.]+)", name)
    if m:
        return {"dataset": "charades", "video": m[1], "start": float(m[2]), "end": float(m[3])}
    m = re.fullmatch(r"ssv2_([0-9]+)", name)
    return {"dataset": "ssv2", "video": m[1]} if m else None


def load_lists(paths: List[Path]) -> List[Dict]:
    """Every clip of the given lists, with its path under the video root and its origin."""
    out = []
    for p in paths:
        for cid, c in json.loads(Path(p).read_text()).items():
            rel = c["path"] if c["path"].startswith(("cia/", "llava/")) else f"{c.get('source', 'cia')}/{c['path']}"
            origin = cia_origin(Path(rel).stem) if rel.startswith("cia/") else {"dataset": "llava", "subset": c.get("subset")}
            out.append({"id": cid, "path": rel, "origin": origin})
    return out


def ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit("ffmpeg not found: install it (conda install -c conda-forge ffmpeg) or pip install imageio-ffmpeg")


def _encode(args: List[str], out: Path) -> bool:
    """One ffmpeg command into a temporary file, then moved into place (an interrupted run leaves no half clip)."""
    tmp = out.with_name(out.stem + ".part.mp4")
    r = subprocess.run([ffmpeg(), "-nostdin", "-loglevel", "error", "-y", *args, str(tmp)], capture_output=True, text=True)
    if r.returncode != 0 or not tmp.exists():
        tmp.unlink(missing_ok=True)
        print(f"[ffmpeg] failed {out.name}: {r.stderr.strip()[-300:]}", flush=True)
        return False
    tmp.replace(out)
    return True


def _parallel(fn, items: List, workers: int, what: str) -> None:
    ok, t0 = 0, time.time()
    with ThreadPoolExecutor(workers) as pool:
        for n, r in enumerate(pool.map(fn, items), 1):
            ok += bool(r)
            if n % 500 == 0 or n == len(items):
                print(f"[{what}] {n}/{len(items)} ({ok} ok, {time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------------------------------------ clip lists
def build(out: Path, cia: List[str], llava: Dict[str, int], seed: int, exclude: Path) -> None:
    """A clip list by rule: every train-split CiA clip of the chosen sources (Charades, SSv2) except the held-out clips,
    plus, per LLaVA-Video-178K subset, `n` of the videos in its annotation files drawn with `seed` (n = 0: all of them)."""
    held = set(json.loads(exclude.read_text()))
    clips: Dict[str, Dict] = {}
    for src in cia:
        for r in csv.DictReader(_raw(f"cia_annotations/cia-{src}-train.csv", "download_annotations.sh").open()):
            name = (f"charades_{r['id']}_{float(r['start_time']):.1f}_{float(r['end_time']):.1f}" if src == "charades"
                    else f"ssv2_{r['id']}")
            if name not in held:
                clips[f"cia/{name}"] = {"path": f"cia/{name}.mp4", "source": "cia"}
    n_cia = len(clips)
    for subset, n in llava.items():
        anns = sorted(_raw(f"llava_video_178k/{subset}", "download_annotations.sh").glob("*.json"))
        if not anns:
            sys.exit(f"no annotation files for {subset} in {raw_dir() / 'llava_video_178k'} (bash data/download_annotations.sh)")
        videos = sorted({r["video"] for a in anns for r in json.loads(a.read_text())})
        pick = videos if n <= 0 or n >= len(videos) else sorted(random.Random(seed).sample(videos, n))
        for v in pick:
            clips[f"llava/{Path(v).with_suffix('')}"] = {"path": f"llava/{v}", "source": "llava", "subset": subset}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("{\n" + ",\n".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in sorted(clips.items())) + "\n}\n")
    print(f"[build] {out}: {n_cia} CiA ({', '.join(cia)}) + {len(clips) - n_cia} LLaVA-Video clips", flush=True)


# ------------------------------------------------------------------------------------------------ videos
def charades(root: Path, clips: List[Dict], zip_path: Path, workers: int) -> None:
    """Trim every listed Charades segment from Charades_v1.zip (original resolution), reading each source video once."""
    todo: Dict[str, List[Dict]] = {}
    for c in clips:
        if c["origin"] and c["origin"]["dataset"] == "charades" and not (root / c["path"]).exists():
            todo.setdefault(c["origin"]["video"], []).append(c)
    print(f"[charades] {sum(map(len, todo.values()))} clips to cut from {len(todo)} videos", flush=True)
    if not todo:
        return
    (root / "cia").mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        members = {Path(n).stem: n for n in z.namelist() if n.endswith(".mp4")}
    missing = [v for v in todo if v not in members]
    if missing:
        print(f"[charades] {len(missing)} source videos are not in {zip_path}, e.g. {missing[:3]}", flush=True)
    tmpdir = Path(tempfile.mkdtemp(prefix="charades_", dir=root))

    def cut(video: str) -> bool:
        if video not in members:
            return False
        src = tmpdir / f"{video}.mp4"
        with zipfile.ZipFile(zip_path) as z, z.open(members[video]) as f, src.open("wb") as g:   # one handle per thread
            shutil.copyfileobj(f, g)
        ok = all(_encode(["-ss", f"{c['origin']['start']}", "-i", str(src),
                          "-t", f"{c['origin']['end'] - c['origin']['start']:.3f}", *H264, "-c:a", "aac"], root / c["path"])
                 for c in todo[video] if not (root / c["path"]).exists())
        src.unlink()
        return ok

    try:
        _parallel(cut, list(todo), workers, "charades")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def ssv2(root: Path, clips: List[Dict], src: Path, workers: int) -> None:
    """SSv2 clips: the whole (VP9 .webm) video re-encoded to H.264, padded to even width/height."""
    todo = [c for c in clips if c["origin"] and c["origin"]["dataset"] == "ssv2" and not (root / c["path"]).exists()]
    print(f"[ssv2] {len(todo)} clips to convert from {src}", flush=True)
    if not todo:
        return
    (root / "cia").mkdir(parents=True, exist_ok=True)
    index = {p.stem: p for p in src.rglob("*.webm")}

    def conv(c: Dict) -> bool:
        f = index.get(c["origin"]["video"])
        if f is None:
            print(f"[ssv2] missing source {c['origin']['video']}.webm", flush=True)
            return False
        return _encode(["-i", str(f), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", *H264, "-an"], root / c["path"])

    _parallel(conv, todo, workers, "ssv2")


def llava_subsets(clips: List[Dict]) -> List[str]:
    return sorted({c["origin"]["subset"] for c in clips if c["path"].startswith("llava/") and c["origin"]["subset"]})


def llava(root: Path, clips: List[Dict]) -> None:
    """Extract the listed videos from the downloaded LLaVA-Video-178K archives (raw/llava_video_178k/<subset>/*.tar.gz),
    each archive read once, start to end. Finished archives are recorded in <root>/llava/.done, so a rerun resumes."""
    want = {c["path"][len("llava/"):]: c for c in clips if c["path"].startswith("llava/")}
    out_dir = root / "llava"
    left = [p for p in want if not (out_dir / p).exists()]
    subsets = sorted({want[p]["origin"]["subset"] for p in left})
    print(f"[llava] {len(want)} clips, {len(left)} missing, from subsets {subsets}", flush=True)
    if not left:
        return
    if None in subsets:
        sys.exit("[llava] some listed clips have no 'subset' (make lists with prepare_data build)")
    out_dir.mkdir(parents=True, exist_ok=True)
    done_file = out_dir / ".done"
    done = set(done_file.read_text().split()) if done_file.exists() else set()
    src = _raw("llava_video_178k", "download_llava_video.sh")
    archives = sorted(str(p.relative_to(src)) for s in subsets for p in (src / s).glob("*.tar*"))
    absent = [s for s in subsets if not any(a.startswith(s + "/") for a in archives)]
    if absent:
        print(f"[llava] no archives for {absent} in {src} (bash data/download_llava_video.sh)", flush=True)
    for k, name in enumerate(archives, 1):
        if name in done:
            continue
        kept = 0
        try:
            with tarfile.open(src / name, mode="r|*") as tar:
                for member in tar:
                    dst = out_dir / member.name
                    if not member.isfile() or member.name not in want or dst.exists():
                        continue
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    tmp = dst.with_name(dst.name + ".part")
                    with tar.extractfile(member) as f, tmp.open("wb") as g:
                        shutil.copyfileobj(f, g)
                    tmp.replace(dst)
                    kept += 1
        except (tarfile.TarError, OSError, EOFError) as e:
            print(f"[llava] {name}: {type(e).__name__}: {e} (incomplete download? rerun download_llava_video.sh)", flush=True)
            continue
        done.add(name)
        done_file.write_text("\n".join(sorted(done)) + "\n")
        print(f"[llava] {k}/{len(archives)} {name}: kept {kept}", flush=True)


def link(root: Path, cia: Path, llava_dir: Path) -> None:
    """Use videos that already exist elsewhere (same file names / release layout) instead of rebuilding them."""
    root.mkdir(parents=True, exist_ok=True)
    for name, target in (("cia", cia), ("llava", llava_dir)):
        p = root / name
        if p.is_symlink() or not p.exists():
            p.unlink(missing_ok=True)
            p.symlink_to(target.resolve(), target_is_directory=True)
            print(f"[link] {p} -> {target.resolve()}", flush=True)
        else:
            print(f"[link] {p} exists and is not a link: left alone", flush=True)


def check(root: Path, clips: List[Dict]) -> int:
    total: Dict[str, int] = {}
    missing: Dict[str, List[str]] = {}
    for c in clips:
        k = c["origin"]["dataset"] if c["origin"] else "unknown"
        total[k] = total.get(k, 0) + 1
        if not (root / c["path"]).exists():
            missing.setdefault(k, []).append(c["id"])
    for k in sorted(total):
        print(f"[check] {k:10s} {total[k] - len(missing.get(k, [])):6d} / {total[k]}"
              + (f"   missing e.g. {missing[k][:2]}" if k in missing else ""))
    n = sum(map(len, missing.values()))
    print(f"[check] {root}: {'all listed clips present' if not n else f'{n} clips missing'}")
    return 1 if n else 0


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["build", "subsets", "charades", "ssv2", "llava", "link", "check"])
    ap.add_argument("--lists", nargs="+", type=Path, default=DEFAULT_LISTS, help="clip lists whose videos to fetch / check")
    ap.add_argument("--zip", type=Path, help="Charades_v1.zip (default: raw/charades/Charades_v1.zip)")
    ap.add_argument("--src", type=Path, help="SSv2 video folder with <id>.webm (default: raw/ssv2)")
    ap.add_argument("--cia", type=Path, help="build: CiA sources, comma list of charades,ssv2 | link: existing CiA clip dir")
    ap.add_argument("--llava", type=str, help="build: subset:count,... (count 0 = all) | link: existing LLaVA-Video-178K dir")
    ap.add_argument("--out", type=Path, help="build: output clip list")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude", type=Path, default=REPO_ROOT / "assets" / "splits" / "cia_heldout_exclude.json")
    ap.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 2) - 1)))
    a = ap.parse_args(argv)
    if a.step == "build":
        cia = [s for s in str(a.cia or "charades,ssv2").split(",") if s]
        llava_n = {s.split(":")[0]: int(s.split(":")[1]) if ":" in s else 0 for s in (a.llava or "").split(",") if s}
        build(a.out, cia, llava_n, a.seed, a.exclude)
        return
    root = video_root()
    if a.step == "link":
        link(root, a.cia, Path(a.llava))
        return
    clips = load_lists(a.lists)
    if a.step == "subsets":
        print(",".join(llava_subsets(clips)))
    elif a.step == "charades":
        charades(root, clips, a.zip or _raw("charades/Charades_v1.zip", "download_charades.sh"), a.workers)
    elif a.step == "ssv2":
        ssv2(root, clips, a.src or _raw("ssv2", "download_ssv2.sh"), a.workers)
    elif a.step == "llava":
        llava(root, clips)
    else:
        sys.exit(check(root, clips))


if __name__ == "__main__":
    main()
