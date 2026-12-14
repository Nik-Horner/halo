# Myna 1 — How Much Intelligence Does a Robot Need?

- Track: ft-hf
- Model: Qwen/Qwen3-0.6B
- Best-use tracks: modal
- Team lead: @Nik-Horner
- Branch of the public fork that holds the final code: codex/myna-1-ft-hf

## What changed and why

We used Halo supervised LoRA training to specialize a small planner for kitting. It maps a demonstration to new rack labels, stores its predictions and consults live progress before choosing a move. The training generator reserves entire pick orders so an unseen job cannot repeat a training question on a correct plan.

## Result

Untuned Qwen passed 0/120 paired layouts. Myna 1 passed 103/120, completing 210/240 jobs. Training seed 42. One H100, float32 scoring, greedy menu selection, batch up to 48, training limit 384 tokens. Three repeats per condition.

| Evaluation seed | Untuned | Fixed | Reworded |
|---|---:|---:|---:|
| 4201231 | 0/40 | 35/40 | 3/40 |
| 4201232 | 0/40 | 31/40 | 5/40 |
| 4201233 | 0/40 | 37/40 | 5/40 |

## How to reproduce

```bash
python -B competition/myna/score.py
```

The manifest embeds the same script for clean base checkouts. One H100 took 59.362542902 s cold and 48.798212528 s warm. [Writeup](https://huggingface.co/spaces/Nik6/myna-1) · [X](https://x.com/topcrewai/status/2132358934480695400)

## What it builds on

[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) · [RoboTwin2.0](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0) · [LIBERO-Pro2.0](https://github.com/LIBERO-Pro-Team/LIBERO-Pro2.0) · [10708763](https://zenodo.org/records/10708763) · [robomme](https://huggingface.co/datasets/lerobot/robomme) · [robomme_benchmark](https://github.com/RoboMME/robomme_benchmark) · [RMBench](https://github.com/RoboTwin-Platform/RMBench) · [embodied-astra-robomme](https://github.com/jackbjed/embodied-astra-robomme) · [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) · [libero-raw-hdf5](https://huggingface.co/datasets/dinyu/libero-raw-hdf5) · [smolvla_libero](https://huggingface.co/lerobot/smolvla_libero) · [mlx-lm](https://github.com/ml-explore/mlx-lm) · [mujoco](https://github.com/google-deepmind/mujoco) · [opencv](https://github.com/opencv/opencv) · [peft](https://github.com/huggingface/peft) · [transformers](https://github.com/huggingface/transformers)

## Limits

The position convention is known and a direct rule solves every pair. Performance falls with rewording. The RoboMME and LIBERO comparisons use separate historical checkpoints.

Codex assisted with the work. We omitted session logs because they contain private account information and unrelated work. We are not entering awards that evaluate agent trajectories.

## Acknowledgment

- Rules read and accepted by: @Nik-Horner, 2026-12-02
