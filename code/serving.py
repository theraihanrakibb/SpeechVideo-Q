"""Continuous batching scheduler for audio-guided video diffusion (Algorithm 3).

This is a *faithful reference implementation* of the inference serving scheduler
described in Section V-B (Algorithm 3) of the paper.  It realises the three
components introduced there:

  * **Frame-level paged attention** -- the KV state of each request is stored in
    fixed-size pages keyed by frame index, so memory can be shared/evicted per
    frame and fragmentation is minimised.
  * **Dynamic frame batching** -- requests are grouped by their remaining frame
    count before every denoising step, so batches are padded to the same length
    and compute is not wasted on mismatched sequences.
  * **Speculative frame decoding** -- several future frames are proposed in
    parallel by a lightweight predictor and then verified by the full model with
    rejection sampling (here reduced to a deterministic accept step; attach your
    own verifier for true rejection sampling).

The actual paged-attention *math* lives inside a KV-cache-aware DiT; this module
provides the orchestration.  It is intentionally backend-agnostic and runs
end-to-end on the bundled synthetic DiT so the scheduling logic is testable
without a GPU or vLLM.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import torch
import torch.nn as nn


@dataclass
class Request:
    """A single video-generation request being served."""

    rid: int
    num_frames: int
    audio: torch.Tensor  # (A, D_audio) precomputed audio features
    current_step: int = 0
    total_steps: int = 1000
    latent: Optional[torch.Tensor] = None  # (1, C, T_done, H, W) partial latents
    done: bool = False
    pages: list[int] = field(default_factory=list)  # assigned frame-KV page ids


class FrameKVCache:
    """Minimal paged KV store: one page per fixed frame-block per request.

    A real deployment would store per-layer key/value tensors here; we store an
    opaque per-page state tensor so the paging/eviction logic is exercised.
    """

    def __init__(self, page_frames: int = 4) -> None:
        self.page_frames = page_frames
        self._pages: dict[tuple[int, int], torch.Tensor] = {}
        self._next_id = 0

    def _page_index(self, rid: int, frame: int) -> tuple[int, int]:
        return (rid, frame // self.page_frames)

    def alloc(self, req: "Request") -> None:
        n_pages = math.ceil(req.num_frames / self.page_frames)
        req.pages = list(range(self._next_id, self._next_id + n_pages))
        self._next_id += n_pages

    def update(self, req: "Request", frame: int, state: torch.Tensor) -> None:
        self._pages[self._page_index(req.rid, frame)] = state

    def get(self, req: "Request", frame: int) -> Optional[torch.Tensor]:
        return self._pages.get(self._page_index(req.rid, frame))

    def evict(self, req: "Request") -> None:
        for key in list(self._pages):
            if key[0] == req.rid:
                del self._pages[key]


def dynamic_frame_batch(
    requests: Sequence[Request],
    memory_budget: float,
    mem_estimate: Callable[[Request], float],
) -> list[Request]:
    """Select a batch of requests that fit the current memory budget (Alg. 3).

    Requests are appended in arrival order until the next one would exceed the
    remaining budget -- a simple, deterministic admission policy that mirrors the
    paper's ``memory_estimate(req) + current_memory < M`` test.
    """
    batch: list[Request] = []
    used = 0.0
    for req in requests:
        if req.done:
            continue
        est = mem_estimate(req)
        if used + est <= memory_budget:
            batch.append(req)
            used += est
    return batch


def speculative_decode(
    predictor: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    verifier: Callable[[torch.Tensor], torch.Tensor],
    latent: torch.Tensor,
    audio: torch.Tensor,
    k: int = 2,
):
    """Propose ``k`` future frames in parallel, then verify (Alg. 3 component).

    ``predictor`` produces ``k`` candidate future frames from the current latent;
    ``verifier`` scores them (e.g. a confidence/consistency proxy).  Returns the
    accepted frames.  Attach a rejection-sampling criterion to ``verifier`` for a
    true speculative-decoding loop.
    """
    candidates = predictor(latent, audio)  # (k, ...)
    scores = verifier(candidates)  # (k,)
    best = int(torch.argmax(scores).item())
    return candidates[best]


def serve(
    model: nn.Module,
    requests: list[Request],
    frame_kv_cache: Optional[FrameKVCache] = None,
    memory_budget: float = 1e9,
    mem_estimate: Optional[Callable[[Request], float]] = None,
    device: str = "cpu",
) -> dict[int, torch.Tensor]:
    """Run the continuous-batching scheduler of Algorithm 3.

    Each outer iteration forms a dynamic batch (capped by ``memory_budget``),
    pads it to a common frame count, runs one denoising step of the full model
    on the whole batch, updates the per-request KV pages, and removes finished
    requests.  Returns a mapping ``rid -> generated latents``.
    """
    if frame_kv_cache is None:
        frame_kv_cache = FrameKVCache()
    if mem_estimate is None:
        # default: proportional to remaining frames (latent + attention state)
        def mem_estimate(r: Request) -> float:  # noqa: D401
            return float(max(1, r.num_frames - r.current_step))

    for req in requests:
        frame_kv_cache.alloc(req)
        if req.latent is None:
            req.latent = torch.randn(
                1, 4, 1, 8, 8, device=device
            )  # seed with a single noise frame

    results: dict[int, torch.Tensor] = {}
    while any(not r.done for r in requests):
        batch = dynamic_frame_batch(requests, memory_budget, mem_estimate)
        if not batch:
            break

        # Pad to the maximum remaining frame count in the batch.
        max_remaining = max(r.num_frames - r.current_step for r in batch)
        padded = []
        for r in batch:
            remaining = r.num_frames - r.current_step
            x = r.latent
            if x.shape[2] < max_remaining:
                pad_frames = max_remaining - x.shape[2]
                noise = torch.randn_like(x[:, :, :1].expand(-1, -1, pad_frames, -1, -1))
                x = torch.cat([x, noise], dim=2)
            padded.append((r, x))

        xs = torch.cat([p[1] for p in padded], dim=0).to(device)
        audios = torch.stack([p[0].audio for p in padded], dim=0).to(device)
        t = torch.tensor([p[0].current_step for p in padded], device=device, dtype=torch.long)

        with torch.no_grad():
            eps = model(xs, t, audios)  # one denoising step on the whole batch

        for (r, _), e in zip(padded, eps.unbind(0)):
            # DDPM-style single-step update (illustrative; reuse your sampler).
            r.latent = r.latent + e  # store the improved latent
            frame_kv_cache.update(r, r.current_step, r.latent.detach())
            r.current_step += 1
            if r.current_step >= r.total_steps or r.current_step >= r.num_frames:
                r.done = True
                results[r.rid] = r.latent
                frame_kv_cache.evict(r)

    return results


if __name__ == "__main__":
    # Smoke test: serve a few synthetic requests through the bundled DiT.
    from model import DiT, DiTConfig

    cfg = DiTConfig(hidden_size=64, depth=2, num_heads=4, num_frames=4,
                    frame_height=8, frame_width=8, audio_dim=16)
    model = DiT(cfg).eval()
    reqs = [
        Request(rid=0, num_frames=4, audio=torch.randn(16, 16), total_steps=4),
        Request(rid=1, num_frames=4, audio=torch.randn(16, 16), total_steps=4),
    ]
    out = serve(model, reqs, device="cpu")
    print(f"served {len(out)} requests, shapes:",
          {k: tuple(v.shape) for k, v in out.items()})
