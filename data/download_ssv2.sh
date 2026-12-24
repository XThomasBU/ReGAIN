#!/bin/bash
# Something-Something v2 cannot be downloaded by a script: it needs a free registration on Qualcomm's
# "Something-Something v2" dataset page. Download the video archive parts (20bn-something-something-v2-00, -01, ...)
# into one folder, then:
#   bash data/download_ssv2.sh [folder]      (default: SSV2_DIR from .env)   -> ${RAW_DIR}/ssv2/<id>.webm
# A folder that already holds the extracted <id>.webm files is linked instead.
source "$(dirname "$0")/_env.sh"
SRC="${1:-${SSV2_DIR:?set SSV2_DIR in .env (or pass the folder): the downloaded SSv2 parts or the extracted .webm files}}"
OUT="$RAW_DIR/ssv2"
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo "[ssv2] $OUT already filled"; exit 0; fi
mkdir -p "$RAW_DIR"
if [ -n "$(find -L "$SRC" -maxdepth 1 -name '*.webm' -print -quit)" ]; then
  ln -sfn "$(cd "$SRC" && pwd)" "$OUT"; echo "[ssv2] linked $OUT -> $SRC"; exit 0
fi
PARTS=$(ls "$SRC"/20bn-something-something-v2-?? 2>/dev/null || true)
[ -n "$PARTS" ] || { echo "[ssv2] no 20bn-something-something-v2-?? parts and no .webm files in $SRC" >&2; exit 1; }
rm -rf "$OUT.part"; mkdir -p "$OUT.part"                  # renamed when complete, so an interrupted extraction is redone
cat $PARTS | tar -xz -C "$OUT.part" --strip-components=1   # the archive holds 20bn-something-something-v2/<id>.webm
rm -rf "$OUT"; mv "$OUT.part" "$OUT"
echo "[ssv2] done: $(ls "$OUT" | wc -l) videos in $OUT"
