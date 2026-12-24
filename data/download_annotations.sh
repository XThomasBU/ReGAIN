#!/bin/bash
# Annotations: Chirality in Action (CiA) CSVs and every LLaVA-Video-178K subset's annotation files (~2 GB).
#   -> ${RAW_DIR}/cia_annotations/*.csv, ${RAW_DIR}/llava_video_178k/<subset>/*.json
source "$(dirname "$0")/_env.sh"
python - <<PY
from huggingface_hub import snapshot_download
snapshot_download("bpiyush/chirality-in-action", repo_type="dataset", local_dir="$RAW_DIR/cia_annotations", allow_patterns=["*.csv", "README.md"])
snapshot_download("lmms-lab/LLaVA-Video-178K", repo_type="dataset", local_dir="$RAW_DIR/llava_video_178k", allow_patterns=["*.json", "README.md"])
PY
echo "[annotations] done: $RAW_DIR/cia_annotations, $RAW_DIR/llava_video_178k/*/*.json"
