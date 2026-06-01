# Unlearning the Unpromptable: Prompt-free Instance Unlearning in Diffusion Models

Official implementation of [Unlearning the Unpromptable: Prompt-free Instance Unlearning in Diffusion Models](https://arxiv.org/abs/2603.10445).

The paper studies instance unlearning for diffusion model outputs that cannot be cleanly specified with text prompts, such as a specific face or culturally or factually misinterpreted generations. It introduces a prompt-free surrogate-based unlearning method that uses edited surrogate images, timestep-aware weighting, and gradient surgery to forget target outputs while preserving the rest of the model behavior.

This repository contains a minimal runnable subset of the CelebA-HQ deletion experiment, together with a tiny bundled example so the core code path can be checked without downloading the full dataset.

## Included Example

The repository already includes:

- `data/examples/celeba_hq_256/00000.jpg`
- `data/examples/celeba_hq_256/00000_edit.jpg`

The default config uses:

- deletion target: `00000.jpg`
- surrogate target: `00000_edit.jpg`
- loss: `modified_noise_obj_modify`

## Setup

Recommended environment:

- Python 3.10
- PyTorch
- `diffusers`
- `accelerate`
- `hydra-core`
- `transformers`
- `datasets`
- `wandb`
- `matplotlib`
- `Pillow`

The default checkpoint is `google/ddpm-celebahq-256`.
If the checkpoint is already cached locally, the example runs without any additional download.
On a clean machine, the first run will download the model weights from Hugging Face.

## Run

```bash
WANDB_MODE=offline python main.py --config-name delete_celeb
```

Outputs are written to `checkpoints/celeb/deletion/`.

## Notes

- The bundled example is for code verification and debugging, not for reproducing full paper-scale results.
- `metrics.dino_inter` is disabled in the default config so the repository stays self-contained.
- This implementation is built on top of the [SISS codebase](https://github.com/claserken/SISS).
