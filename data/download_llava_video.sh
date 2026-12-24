#!/bin/bash
# LLaVA-Video-178K video archives -> ${RAW_DIR}/llava_video_178k/<subset>/*.tar.gz (resumable).
#   bash data/download_llava_video.sh                       # the subsets used in training (~200 GB)
#   bash data/download_llava_video.sh --subsets 30_60_s_youtube_v0_1,0_30_s_academic_v0_1
source "$(dirname "$0")/_env.sh"
SUBSETS=""
parse_lists "$@"; set -- ${REST[@]+"${REST[@]}"}
while [ $# -gt 0 ]; do case "$1" in --subsets) SUBSETS="$2"; shift 2 ;; *) echo "unknown argument $1" >&2; exit 1 ;; esac; done
[ -n "$SUBSETS" ] || SUBSETS=$(python -m regain.prepare_data subsets ${LIST_ARGS[@]+"${LIST_ARGS[@]}"})
echo "[llava] subsets: $SUBSETS"
python - "$SUBSETS" <<PY
import sys
from huggingface_hub import snapshot_download
subsets = [s for s in sys.argv[1].split(",") if s]
snapshot_download("lmms-lab/LLaVA-Video-178K", repo_type="dataset", local_dir="$RAW_DIR/llava_video_178k",
                  allow_patterns=[f"{s}/*" for s in subsets], max_workers=8)
PY
echo "[llava] done: $RAW_DIR/llava_video_178k"
