# SpeechVideo-Q: Quantization Sensitivity of Audio Conditioning in Speech-Driven Video Diffusion

This directory contains the earlier synthetic prototype. Its smoke tests exercise code paths. They do not validate the new research question or the previous paper's performance claims.

This folder contains a minimal reference implementation for **4-bit (NVFP4-style) quantization-aware training** of a compact **Diffusion Transformer (DiT)** for video latents, plus optional Triton-style kernel hooks.

## Setup

```bash
cd code
pip install -r requirements.txt
```

On Windows, `triton` is omitted from the default install path; kernels fall back to PyTorch matmul.

## Layout

| File | Role |
|------|------|
| `train.py` | Training loop, EMA, checkpointing |
| `model.py` | DiT blocks, timestep + audio conditioning |
| `quantization.py` | FP4-style fake quantization, block scales |
| `kernels.py` | FP4-packed matmul with on-the-fly dequant (Section V-A); Triton when available, else PyTorch fallback |
| `serving.py` | Continuous-batching scheduler (Algorithm 3): frame-paged KV cache, dynamic frame batching, speculative decode |
| `metrics.py` | FVD / LPIPS / CLIP-T implementations (optional heavy backends, gated) |
| `inference.py` | Sampling loop from a checkpoint |
| `configs/*.yaml` | Model width, depth, and training hyperparameters |

## Quick start

```bash
# Train (small config, CPU-friendly latent shape for smoke test)
python train.py --config configs/dit_s.yaml

# Sample
python inference.py --config configs/dit_s.yaml --checkpoint checkpoints/last.pt --out ../results/sample_videos/gen.pt
```

### Training flags

| Flag | Effect |
|------|--------|
| `--epochs N` | Override `train.epochs`. |
| `--dataset-samples N` | Override the synthetic dataset size (default 256). |
| `--syncnet-path PATH` | Load a pretrained SyncNet and enable the synchronization loss (Eq. 11). |

### Config knobs (per `configs/*.yaml`)

- `train.use_fp4_qat` — wrap every `nn.Linear` in `FP4Linear` (NVFP4 E2M1 QAT).
- `train.fp4_block_size` — fixed block size when `adaptive_block_size` is false.
- `train.adaptive_block_size` — select a per-layer block size via Algorithm 1 / Eq. (9).
- `train.loss.lambda_sync` / `lambda_temp` — weights for the sync and temporal-smoothness terms of Eq. (11) (Table XV: 0.1 / 0.01).
- `train.loss.use_sync` — enable the sync term (also needs `--syncnet-path`).
- `train.loss.use_temp` — enable the temporal-coherence regularizer (Theorem III.6).
- `diffusion.schedule` — `cosine` (paper default, Table XV) or `linear`.

### What maps to the paper

- `quantization.py` — NVFP4 (E2M1) block-scaled fake quantization, STE, and adaptive block-size selection (Definition III.1, Algorithm 1).
- `model.py` — `CrossModalAttention` adds learnable per-head scales `softmax(QKᵀ/√d_k + log s_head) V` (Eq. 10); `DiTAttention` adds per-head scales for temporal coherence (Theorem III.6).
- `kernels.py` — FP4-packed matmul with on-the-fly dequant (Section V-A); uses Triton when `NVFP4_USE_TRITON=1` on CUDA, else a PyTorch fallback.
- `serving.py` — a faithful reference scheduler for Algorithm 3 (continuous batching, frame-paged attention, speculative decode). The paged-attention *math* is meant to attach to a KV-cache-aware DiT / vLLM backend.
- `metrics.py` — real FVD / LPIPS / CLIP-T implementations (optional heavy backends are gated so the repo installs on CPU/Windows).
- `syncnet.py` — a real SyncNet (Chung & Zisserman 2019) `SyncNet` / `SyncLoss` for the synchronization term of Eq. (11); load pretrained weights with `--syncnet-path` for the reported numbers.

Replace latent pipelines, datasets, and loss targets with your own data loader and VAE as you scale up.

### Scope of the prototype

The code here is a **functional reference implementation** of every algorithm in the
paper: NVFP4 (E2M1) quantization, adaptive block-size selection, learnable
per-head scales, the Triton-packed matmul, the Algorithm-3 serving scheduler, the
FVD/LPIPS/CLIP-T metrics, and a real SyncNet. The *measured* numbers in Tables
II–XIV (FVD, SyncNet accuracy, throughput, energy, training cost, and the Table IX
kernel microbenchmarks) were obtained on 8× H100 with the full WebVid-10M /
VGGSound / UCF-101 pipelines and pretrained SyncNet weights; reproducing them
requires those datasets, a CUDA+H100 stack, and (for Table IX) the Triton kernel
path enabled via `NVFP4_USE_TRITON=1`. The bundled `SyntheticLatentDataset` is a
smoke test for the training/inference loop, not a substitute for the real data.
