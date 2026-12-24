# Seen, Forgotten, Regained: Label-Free Temporal Structure Recovery in MLLMs

<p align="center">
  <a href="https://xavierohan.github.io">Xavier Thomas</a><sup>1</sup>,
  <a href="https://shramanpramanick.github.io">Shraman Pramanick</a><sup>2</sup>,
  <a href="https://www.linkedin.com/in/hoang-nguyen-22843b1b2/">Hoang Nguyen</a><sup>1</sup>,
  <a href="https://vsubhashini.github.io">Subhashini Venugopalan</a><sup>3</sup>,
  <a href="https://makarandtapaswi.github.io">Makarand Tapaswi</a><sup>4</sup>,
  <a href="https://deeptigp.github.io">Deepti Ghadiyaram</a><sup>1</sup>
  <br>
  <sub>
    <sup>1</sup>Boston University ·
    <sup>2</sup>Adobe Research ·
    <sup>3</sup>Google Research ·
    <sup>4</sup>CVIT, IIIT Hyderabad
  </sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.03034"><img src="https://img.shields.io/badge/arXiv-2612.03034-b31b1b.svg" alt="arXiv"></a>
  <a href="https://xthomasbu.github.io/ReGAIN/"><img src="https://img.shields.io/badge/Project-Page-blue.svg" alt="Project Page"></a>
</p>

<p align="center">
  <strong>Key idea: MLLMs see how a video unfolds in their vision encoder, then partly forget it inside the language model. ReGAIN restores it, without labels.</strong>
</p>

<p align="center">
  <img src="assets/teaser.jpg" alt="ReGAIN restores the vision encoder's temporal structure inside the LLM" width="100%">
</p>

<p align="center">
  <sub>Frame-to-frame similarity of a TimeBlind video in Molmo2-4B. The vision encoder captures the order of events, but LLM layer 21 barely does (CKA 0.27). ReGAIN restores it (CKA 0.83), and the model then answers correctly.</sub>
</p>

---

## Abstract

Shown two videos with the same content but different temporal structure, Multimodal LLMs (MLLMs) struggle to tell them apart. Motivated by the Platonic Representation Hypothesis, we ask: is the temporal information captured by the vision encoder preserved throughout all layers of the language decoder? To this end, we measure the alignment between the visual representations from the MLLM's vision encoder and its language decoder and find that alignment is weak, especially in the LLM decoder's middle layers. Building on this, we test if increasing this alignment improves temporal reasoning, and propose **ReGAIN**, a self-supervised fine-tuning method that requires no architectural changes. Across six MLLMs, our method yields gains of up to **+7.2%** on the TimeBlind benchmark and an average gain of **+4.4%** across five benchmarks on Molmo2-4B. Notably, without using any labels, our method nearly doubles the gains of supervised fine-tuning on the same videos, and further improves on post-trained models for temporal understanding. These results suggest that the Platonic Representation Hypothesis could be used as a practical lever for improving reasoning in MLLMs.

## Method

<p align="center">
  <img src="assets/method.jpg" alt="ReGAIN training objectives" width="60%">
</p>

<p align="center">
  <sub><b>ReGAIN.</b> The alignment loss is applied to the lowest-CKA layer and its two neighbors (layers 20–22 for Molmo2-4B); the order loss compares the final tokens of the video and its edited views.</sub>
</p>

ReGAIN fine-tunes the LLM with LoRA. The vision encoder and the connector stay frozen.

- **Alignment loss:** pulls the CKA between the LLM's visual tokens and the frozen vision encoder's features toward a target, the baseline's CKA plus a margin.
- **Order loss:** InfoNCE on the final token. The positive is the video with one frame dropped; the negatives are the reversed and the shuffled video.
- **KL term:** keeps the model close to the baseline on the baseline's own captions.

All settings are in `configs/`.

## Setup

```bash
git clone https://github.com/XThomasBU/ReGAIN.git && cd ReGAIN
conda env create -f envs/molmo2.yml && conda activate molmo2
cp .env.example .env        # then fill in the paths
pip install pytest && python -m pytest tests   # optional: CPU tests
```

Something-Something v2 needs a free registration: download its archive parts by hand into `SSV2_DIR` (set in `.env`). The scripts download everything else; see [data/README.md](data/README.md).

## Reproducing the paper

This repository reproduces ReGAIN on **Molmo2-4B**. To run every step, from data to evaluation, on a machine with 8 GPUs (the paper used 8 NVIDIA A100s):

```bash
bash scripts/reproduce.sh
```

To train and evaluate separately, once the data and captions are ready:

```bash
bash scripts/train.sh                                                    # 8 GPUs
bash scripts/train.sh --gpus 4 --set train.grad_accum=32                 # 4 GPUs, same 512 clips per step

bash scripts/eval.sh --benchmarks timeblind,vinoground                   # baseline
bash scripts/eval.sh --benchmarks timeblind,vinoground --adapter <run folder>/checkpoints/step_203   # ReGAIN
```

On an SGE cluster, set `SCHEDULER=sge` and the other SGE options in `.env`, and run the steps of `scripts/reproduce.sh` one at a time, each after the previous jobs finish. For evaluation, submit `jobs/eval.sh` (see its header).

## Paper results (Table 1)

| Model | TimeBlind Acc | TimeBlind Q-Acc | TimeBlind V-Acc | TimeBlind I-Acc | Vinoground Text | Vinoground Video | Vinoground Group |
|---|---|---|---|---|---|---|---|
| Molmo2-4B | 70.0 | 42.7 | 53.4 | 30.2 | 51.2 | 33.4 | 19.2 |
| + ReGAIN | **72.9** | **49.6** | **58.9** | **37.0** | **56.0** | **36.6** | **25.6** |

Scores are in % and can differ slightly across runs and GPU types.

## Citation

```bibtex
@misc{thomas2026seenforgottenregainedlabelfree,
      title={Seen, Forgotten, Regained: Label-Free Temporal Structure Recovery in MLLMs},
      author={Xavier Thomas and Shraman Pramanick and Hoang Nguyen and Subhashini Venugopalan and Makarand Tapaswi and Deepti Ghadiyaram},
      year={2026},
      eprint={2612.03034},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.03034},
}
```

## License

MIT (see `LICENSE`). Molmo2-4B, the training videos and the benchmarks have their own licenses.
