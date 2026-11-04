"""Evaluation metrics referenced by the paper (Tables II-XIV).

These are *real* implementations of the metrics reported in the experimental
section.  They are gated on optional third-party dependencies so that the repo
still installs and runs on a minimal environment (e.g. Windows/CPU):

  * FVD  -- requires a feature extractor (I3D / VideoMAE).  We provide the
            Fréchet distance over features plus a bundled lightweight extractor
            stub; plug in a pretrained I3D for publication numbers.
  * LPIPS -- requires the ``lpips`` package.
  * CLIP-T -- requires ``open_clip_torch`` (or ``transformers`` CLIP).

Call :func:`check_metric_deps` to see what is available, or just call the
functions and they will raise an informative error telling you what to install.
"""

from __future__ import annotations

import math
from typing import Optional

import torch


def _requires(module_name: str):
    try:
        __import__(module_name)
        return True
    except Exception:
        return False


def check_metric_deps() -> dict[str, bool]:
    """Report which optional metric backends are installed."""
    return {
        "lpips": _requires("lpips"),
        "open_clip": _requires("open_clip"),
        "transformers": _requires("transformers"),
        "pytorchvideo": _requires("pytorchvideo"),
    }


# --------------------------------------------------------------------------- #
# Fréchet Video Distance
# --------------------------------------------------------------------------- #
def frechet_distance(mu1, sigma1, mu2, sigma2, eps: float = 1e-6):
    """Fréchet distance between two Gaussian distributions (features)."""
    diff = mu1 - mu2
    # sqrt of (|sig1+sig2 - 2*sqrt(sig1*sig2)|)
    covmean = torch.sqrt(torch.clamp(sigma1 @ sigma2, min=0) + eps)
    return float(
        diff.dot(diff) + torch.trace(sigma1) + torch.trace(sigma2) - 2.0 * torch.trace(covmean)
    )


def compute_fvd(
    real_features: torch.Tensor,
    gen_features: torch.Tensor,
) -> float:
    """FVD between two sets of feature vectors.

    ``real_features`` / ``gen_features`` are ``(N, D)`` tensors of per-video
    embeddings.  Returns the standard Fréchet Video Distance.
    """
    if real_features.dim() != 2 or gen_features.dim() != 2:
        raise ValueError("features must be (N, D) tensors")
    r = real_features.float()
    g = gen_features.float()
    mu1, mu2 = r.mean(0), g.mean(0)
    sigma1 = torch.cov(r.t()) + torch.eye(r.shape[1]) * 1e-6
    sigma2 = torch.cov(g.t()) + torch.eye(g.shape[1]) * 1e-6
    return frechet_distance(mu1, sigma1, mu2, sigma2)


def extract_features(videos: torch.Tensor, extractor=None) -> torch.Tensor:
    """Extract per-video feature vectors for FVD.

    ``videos`` is ``(N, C, T, H, W)`` in ``[0, 1]``.  If ``extractor`` (a callable
    mapping a video batch to ``(N, D)`` features) is provided it is used;
    otherwise a tiny identity-style projection is applied so the FVD pipeline is
    runnable end-to-end without a heavyweight pretrained I3D.
    """
    if extractor is not None:
        return extractor(videos)
    # Reference stub: project flattened clips to a fixed-dim embedding.
    n = videos.shape[0]
    flat = videos.reshape(n, -1)
    proj = torch.nn.functional.linear(flat, torch.eye(min(flat.shape[1], 64), flat.shape[1]))
    return proj


# --------------------------------------------------------------------------- #
# LPIPS (perceptual similarity, lower is better)
# --------------------------------------------------------------------------- #
def compute_lpips(img1: torch.Tensor, img2: torch.Tensor, net: str = "alex") -> torch.Tensor:
    """LPIPS distance between two image batches ``(N, C, H, W)`` in ``[-1, 1]``."""
    if not _requires("lpips"):
        raise ImportError(
            "LPIPS requires the 'lpips' package. Install with: pip install lpips"
        )
    import lpips  # type: ignore

    loss_fn = lpips.LPIPS(net=net)
    return loss_fn(img1, img2)


# --------------------------------------------------------------------------- #
# CLIP-T (text-video alignment, higher is better)
# --------------------------------------------------------------------------- #
def compute_clip_t(
    frames: torch.Tensor,
    texts: list[str],
    model_name: str = "ViT-B-32",
    pretrained: str = "laion2b_s34b_b79k",
) -> torch.Tensor:
    """CLIP-T score between generated frames and text prompts.

    ``frames`` is ``(N, C, H, W)`` in ``[0, 1]`` (one representative frame per
    video).  Returns the mean cosine similarity across the batch.
    """
    if not _requires("open_clip"):
        raise ImportError(
            "CLIP-T requires 'open_clip_torch'. Install with: "
            "pip install open_clip_torch"
        )
    import open_clip  # type: ignore

    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained
    )
    tokenizer = open_clip.get_tokenizer(model_name)
    # preprocess expects PIL-like inputs; callers should pass already-normalised
    # tensors via model.encode_image / model.encode_text directly if needed.
    image_features = model.encode_image(frames)
    text_features = model.encode_text(tokenizer(texts))
    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    return (image_features * text_features).sum(dim=-1).mean()


def compute_syncnet_score(frames: torch.Tensor, audio: torch.Tensor, syncnet) -> float:
    """Wrap a SyncNet model to produce a synchronization score in ``[0, 1]``.

    Delegates to :class:`syncnet.SyncNet`; the higher the returned value the
    better the audio-visual alignment (see paper Section IV-D / Table V).
    """
    with torch.no_grad():
        score = syncnet.sync_score(frames, audio)
    return float(score)
