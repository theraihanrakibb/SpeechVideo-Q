# SpeechVideo-Q: Quantization Sensitivity of Audio Conditioning in Speech-Driven Video Diffusion

The earlier title is retired; this work continues as SpeechVideo-Q.

This directory contains the earlier synthetic prototype. Its smoke tests exercise code paths. They do not validate the new research question or the previous paper's performance claims.

This folder contains a minimal reference implementation for **4-bit (FP4-style) quantization-aware training** of a compact **Diffusion Transformer (DiT)** for video latents, plus optional Triton-style kernel hooks.

## Layout

| File | Role |
|---|---|
| `quantization.py` | `FP4Linear` (FP4 E2M1 QAT), `QuantConfig` |
| `dit.py` | Tiny DiT with cross-attention (audio/text) |
| `conditioning.py` | Audio encoder / conditioning MLP |
| `train.py` | Toy training loop on synthetic latents |
| `eval.py` | Quick sanity metrics (loss curve, throughput) |
| `kernels.py` | Optional Triton kernel stubs |

## Quick start

```bash
python train.py --steps 20 --batch 4
python eval.py
```

## Smoke test

```bash
python -m py_compile quantization.py dit.py conditioning.py train.py eval.py kernels.py
python train.py --steps 2 --batch 2
python eval.py
```

## Notes

- **Toy data only.** The training loop uses random latents and mock audio embeddings so the pipeline runs on CPU. It does **not** reproduce the paper's video results.
- **`quantization.py`** — FP4 (E2M1) block-scaled fake quantization with STE, plus per-channel scale learning.
- **`kernels.py`** uses Triton on CUDA when the Triton kernel path is enabled, else falls back to `torch.matmul`.

## Paper

SpeechVideo-Q studies FP4 (E2M1) quantization of diffusion transformers for speech-driven video generation, with emphasis on how quantization affects audio conditioning.

## Limitations

- Synthetic training loop only; no real video data, codec, or pretrained weights are included.
- FP4 quantization is simulated (fake quantization / STE), not a production inference kernel; the Triton path is a matmul stub for experimentation.
- Reported paper results require the full training/evaluation pipeline, which is not released here.
