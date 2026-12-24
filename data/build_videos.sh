#!/bin/bash
# Raw sources -> training clips under ${DATA_ROOT}/videos, then a check that every listed clip is there.
#   bash data/build_videos.sh [--lists a.json b.json] [--only charades|ssv2|llava|check]
# Charades segments are cut with ffmpeg, SSv2 videos converted to mp4, LLaVA-Video videos extracted from the archives.
# Every step skips clips already built, so it can be rerun. Needs ffmpeg (or pip install imageio-ffmpeg).
source "$(dirname "$0")/_env.sh"
ONLY=""
parse_lists "$@"; set -- ${REST[@]+"${REST[@]}"}
while [ $# -gt 0 ]; do case "$1" in --only) ONLY="$2"; shift 2 ;; *) echo "unknown argument $1" >&2; exit 1 ;; esac; done
for s in charades ssv2 llava check; do
  if [ -z "$ONLY" ] || [ "$ONLY" = "$s" ]; then python -m regain.prepare_data "$s" ${LIST_ARGS[@]+"${LIST_ARGS[@]}"}; fi
done
