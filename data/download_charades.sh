#!/bin/bash
# Charades, original resolution (59 GB, public): -> ${RAW_DIR}/charades/Charades_v1.zip. Resumable: rerun after an interruption.
source "$(dirname "$0")/_env.sh"
mkdir -p "$RAW_DIR/charades"
ZIP="$RAW_DIR/charades/Charades_v1.zip"
if [ -f "$ZIP.done" ]; then echo "[charades] already downloaded: $ZIP"; exit 0; fi
curl -L -C - --retry 10 --retry-delay 30 -o "$ZIP" https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/Charades_v1.zip
python -c "import zipfile, sys; print(len(zipfile.ZipFile(sys.argv[1]).namelist()), 'files')" "$ZIP" && touch "$ZIP.done"
echo "[charades] done: $ZIP"
