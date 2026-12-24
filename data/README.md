# Data

Download the raw sources, then build the training clips. Everything is written under `DATA_ROOT` (set in `.env`):

```
${DATA_ROOT}/raw/        downloads (RAW_DIR; ~270 GB, can be deleted after the build)
  cia_annotations/       Chirality in Action (CiA) CSVs        (Hugging Face: bpiyush/chirality-in-action)
  charades/              Charades_v1.zip                       (allenai, public)
  ssv2/                  Something-Something v2 <id>.webm      (Qualcomm, free registration)
  llava_video_178k/      LLaVA-Video-178K annotations + archives (Hugging Face: lmms-lab/LLaVA-Video-178K)
${DATA_ROOT}/videos/     training clips: cia/*.mp4, llava/<release path>.mp4
${DATA_ROOT}/captions/   the baseline model's captions (python -m regain.submit captions)
```

## 1. Download the raw sources

```bash
bash data/download_all.sh                        # annotations, Charades (59 GB), LLaVA-Video (~200 GB)
bash data/download_ssv2.sh /path/to/ssv2_parts   # after downloading SSv2 yourself (see below)
```

Downloads resume when rerun.

Something-Something v2 (SSv2) needs a free registration on Qualcomm's dataset page. Download the video archive parts
(`20bn-something-something-v2-00`, `-01`, ...) into one folder and pass it to `download_ssv2.sh`. A folder of extracted
`<id>.webm` files also works.

## 2. Build the training clips

```bash
bash data/build_videos.sh                        # cut Charades segments, convert SSv2, extract LLaVA-Video; then check
```

Charades clips are cut at the CiA segment's `[start, end]` and SSv2 videos are converted whole, both to H.264 at the original
resolution and frame rate. LLaVA-Video clips are extracted unchanged. The last step checks that every listed clip exists.

The clip lists are `assets/splits/cia_llava.json` (training: 26,984 CiA + 25,070 LLaVA-Video clips) and
`assets/splits/cia_val200.json` (200 held-out clips, logged during training); `assets/splits/cia_heldout_exclude.json`
lists the CiA clips kept out of training.
