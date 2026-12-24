#!/bin/bash
# Every raw source except SSv2 (needs a registration: see data/download_ssv2.sh).
#   bash data/download_all.sh      then: bash data/build_videos.sh
source "$(dirname "$0")/_env.sh"
bash data/download_annotations.sh
bash data/download_charades.sh
bash data/download_llava_video.sh "$@"
[ -n "$(ls -A "$RAW_DIR/ssv2" 2>/dev/null)" ] || echo "[all] SSv2 still missing: download it after registering, then bash data/download_ssv2.sh <folder>"
