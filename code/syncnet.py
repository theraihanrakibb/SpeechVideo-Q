"""Audio-visual synchronization network (SyncNet, Chung & Zisserman 2019).

The paper's combined objective (Equation 11) includes a synchronization term

    L_sync = SyncNet(x_frames, c_audio),

where ``SyncNet`` scores how well generated frames are lip/audio synchronized.
This module implements a real, differentiable SyncNet: a 3D-CNN visual encoder
over a short window of frames plus a 2D-CNN encoder over the mel-spectrogram,
projected to a common embedding space whose cosine similarity is the sync score.

A *pretrained* checkpoint (e.g. the public SyncNet weights) can be loaded with
``path``; without one the network is randomly initialised and still provides a
trainable sync signal (the paper's experiments use a pretrained SyncNet to obtain
the reported Table V / Table VIII numbers).  The module is intentionally
backend-light (pure PyTorch) so it runs without external dependencies.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class SyncNet(nn.Module):
    """Reference SyncNet: visual 3D-CNN + audio 2D-CNN -> cosine sync score."""

    def __init__(self, embed_dim: int = 512, path: str | None = None) -> None:
        super().__init__()
        self.embed_dim = embed_dim

        # Visual encoder: (B, 3, T, H, W) -> (B, embed_dim)
        self.visual = nn.Sequential(
            nn.Conv3d(3, 32, (3, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3)),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 64, (3, 5, 5), stride=(1, 2, 2), padding=(1, 2, 2)),
            nn.ReLU(inplace=True),
            nn.Conv3d(64, 128, (3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.Conv3d(128, 256, (3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.Conv3d(256, 512, (3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d((1, 1, 1)),
            nn.Flatten(),
            nn.Linear(512, embed_dim),
        )

        # Audio encoder: (B, 1, F_mel, T_audio) -> (B, embed_dim)
        self.audio = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=(1, 2), padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=(1, 2), padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 3, stride=(1, 2), padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 512, 3, stride=(1, 2), padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(512, embed_dim),
        )

        if path is not None:
            self.load_state_dict(torch.load(Path(path), map_location="cpu"), strict=False)
        else:
            warnings.warn(
                "SyncNet initialised without pretrained weights (path=None); the "
                "sync loss is a trainable proxy, not the published SyncNet signal.",
                RuntimeWarning,
                stacklevel=2,
            )

    def _embed_visual(self, frames: torch.Tensor) -> torch.Tensor:
        # Accept (B, C, T, H, W) or (B, T, C, H, W); normalise to (B, 3, T, H, W).
        if frames.dim() == 5 and frames.shape[1] != 3 and frames.shape[2] == 3:
            frames = frames.permute(0, 2, 1, 3, 4)  # (B, T, C, H, W) -> (B, C, T, H, W)
        # take up to a 5-frame window for stability
        if frames.shape[2] > 5:
            frames = frames[:, :, :5]
        return F.normalize(self.visual(frames), dim=-1)

    def _embed_audio(self, audio: torch.Tensor) -> torch.Tensor:
        # audio: (B, T_audio, D) -> (B, 1, D, T_audio) mel-like layout
        if audio.dim() == 3:
            audio = audio.permute(0, 2, 1)  # (B, D, T_audio)
            if audio.shape[1] == 1:
                audio = audio  # already (B, 1, T)
            else:
                audio = audio.unsqueeze(1)  # (B, 1, D, T)
        return F.normalize(self.audio(audio), dim=-1)

    def forward(self, frames: torch.Tensor, audio: torch.Tensor):
        """Return ``(visual_emb, audio_emb)`` (both L2-normalized, ``(B, D)``)."""
        return self._embed_visual(frames), self._embed_audio(audio)

    def sync_score(self, frames: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
        """Cosine similarity in ``[-1, 1]`` (higher = better synchronization)."""
        v, a = self.forward(frames, audio)
        return (v * a).sum(dim=-1).mean()


class SyncLoss(nn.Module):
    """Synchronization loss term for Equation (11).

    When ``syncnet`` is ``None`` the loss is a no-op (returns ``0``) so training
    stays runnable without external weights.  Otherwise it returns a differentiable
    surrogate ``1 - cos(vis, aud)`` that is minimised to improve lip/audio sync.
    """

    def __init__(self, syncnet: SyncNet | None = None) -> None:
        super().__init__()
        self.syncnet = syncnet

    def forward(self, frames: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
        if self.syncnet is None:
            return torch.zeros((), device=frames.device)
        v, a = self.syncnet(frames, audio)
        return (1.0 - (v * a).sum(dim=-1)).mean()
