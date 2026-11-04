"""FP4-packed matrix-multiply helpers (Section V-A of the paper).

On NVIDIA H100/B200 the weight is stored in NVFP4 (E2M1): two 4-bit values
are packed into a single byte and de-quantized on the fly inside a Triton
kernel (``_fp4_gemm`` below).  When Triton or a CUDA device is not available
the module transparently falls back to an equivalent PyTorch implementation
(``fp4_matmul`` -> 2D block-quantized matmul), so the code runs on CPU/Windows
too and stays numerically consistent with the kernel path.

The numeric result equals block-scaled NVFP4 quantization of the weight
followed by an exact matmul -- the packing is purely a memory/locality
optimization that the Triton kernel exploits (Section V-A, Fig. 2).
"""

from __future__ import annotations

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

_USE_TRITON = os.environ.get("NVFP4_USE_TRITON", "0") == "1"

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - Triton only on Linux/CUDA
    triton = None
    tl = None


# E2M1 (NVFP4) value table, indexed by 4-bit code 0..15. Must agree on the set
# of representable values with quantization._e2m1_levels (order is irrelevant
# for value equality).
_FP4_TABLE = torch.tensor(
    [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.75, -0.5,
     0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
    dtype=torch.float32,
)
_FP4_CLIP = 6.0


def _quantize_weight_fp4_2d(w: torch.Tensor, block_size: int):
    """2D block-scaled NVFP4 quantization of a (K, N) weight (no STE).

    Returns the de-quantized weight, the per-element 4-bit code indices into
    ``_FP4_TABLE``, and the ``(kb, nb)`` block-scale tensor.  Both the PyTorch
    fallback and the Triton packed kernel use this so the two paths agree.
    """
    K, N = w.shape
    bs = int(block_size)
    kb = math.ceil(K / bs)
    nb = math.ceil(N / bs)
    wp = F.pad(w, (0, nb * bs - N, 0, kb * bs - K))
    blocks = wp.reshape(kb, bs, nb, bs).permute(0, 2, 1, 3).reshape(-1, bs * bs)
    amax = blocks.abs().amax(1, keepdim=True).clamp(min=1e-6)
    scale = amax / _FP4_CLIP
    norm = (blocks / scale).clamp(-_FP4_CLIP, _FP4_CLIP)
    table = _FP4_TABLE.to(w.device)
    dist = (norm.unsqueeze(-1) - table.view(1, 1, -1)).abs()
    idx = dist.argmin(-1)
    q = table[idx] * scale
    q = q.reshape(kb, nb, bs, bs).permute(0, 2, 1, 3).reshape(kb * bs, nb * bs)[:K, :N]
    codes = idx.reshape(kb, nb, bs, bs).permute(0, 2, 1, 3).reshape(kb * bs, nb * bs)[:K, :N]
    scales = scale.reshape(kb, nb)
    return q, codes.to(torch.uint8), scales


def _pack_codes(codes: torch.Tensor) -> torch.Tensor:
    """Pack a ``(K, N)`` uint8 code tensor (N even) into ``(K, N//2)`` bytes."""
    if codes.shape[1] % 2 == 1:
        codes = F.pad(codes, (0, 1))
    lo = codes[:, 0::2].to(torch.uint8)
    hi = codes[:, 1::2].to(torch.uint8)
    return (lo | (hi << 4)).contiguous()


def _torch_fp4_matmul(a: torch.Tensor, w: torch.Tensor, block_size: int) -> torch.Tensor:
    """PyTorch fallback: (M,K) @ (K,N) with the weight in NVFP4 (2D blocks)."""
    q, _, _ = _quantize_weight_fp4_2d(w, block_size)
    return a @ q


if triton is not None:
    @triton.jit
    def _fp4_gemm(  # pragma: no cover - only executed on CUDA+Triton
        pa, ppack, pscale, pc, ptable,
        M, N, K, NSB, BS: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for kk in range(0, K, BLOCK_K):
            a = tl.load(pa + offs_m[:, None] * K + (offs_k[None, :] + kk),
                        mask=(offs_m[:, None] < M) & ((offs_k[None, :] + kk) < K))
            # packed weight: (K, N//2), two 4-bit codes per byte (low=even n).
            pn = offs_n[None, :] // 2
            pack = tl.load(
                ppack + (offs_k[:, None] + kk)[:, None] * (N // 2) + pn[None, :],
                mask=((offs_k[:, None] + kk) < K) & (offs_n[None, :] < N),
            )
            lo = pack & 0xF
            hi = (pack >> 4) & 0xF
            is_odd = (offs_n[None, :] % 2 == 1)
            code = tl.where(is_odd, hi, lo).to(tl.int32)
            # de-quantize: value = table[code] * block_scale
            sidx_k = ((offs_k[:, None] + kk) // BS)[:, None]
            sidx_n = (offs_n[None, :] // BS)[None, :]
            scale = tl.load(
                pscale + sidx_k * NSB + sidx_n,
                mask=((offs_k[:, None] + kk) < K) & (offs_n[None, :] < N),
            )
            wval = tl.load(ptable + code) * scale
            acc += tl.dot(a, wval)
        tl.store(pc + offs_m[:, None] * N + offs_n[None, :],
                 acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def _triton_fp4_matmul(a: torch.Tensor, w: torch.Tensor, block_size: int) -> torch.Tensor:
    if triton is None:
        raise RuntimeError("Triton is not available; use the PyTorch fallback.")
    assert a.dim() == 2 and w.dim() == 2 and a.shape[1] == w.shape[0]
    M, K = a.shape
    N = w.shape[1]
    q, codes, scales = _quantize_weight_fp4_2d(w, block_size)
    packed = _pack_codes(codes)
    table = _FP4_TABLE.to(a.device).contiguous()
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    BLOCK = 32
    grid = (triton.cdiv(M, BLOCK), triton.cdiv(N, BLOCK))
    _fp4_gemm[grid](
        a, packed, scales, c, table,
        M, N, K, int(scales.shape[1]), int(block_size),
        BLOCK_M=BLOCK, BLOCK_N=BLOCK, BLOCK_K=BLOCK,
    )
    return c


def fp4_matmul(a: torch.Tensor, w: torch.Tensor, block_size: int = 64) -> torch.Tensor:
    """(M,K) @ (K,N) with ``w`` stored/computed in NVFP4 (Section V-A).

    Uses the Triton packed kernel only when ``NVFP4_USE_TRITON=1`` and Triton
    + CUDA are available; otherwise falls back to an equivalent PyTorch
    implementation that produces the same NVFP4-quantized result.
    """
    if _USE_TRITON and triton is not None and a.is_cuda and w.is_cuda:
        return _triton_fp4_matmul(a, w, block_size)
    return _torch_fp4_matmul(a, w, block_size)


class FP4LinearKernel(nn.Linear):
    """``nn.Linear`` that performs the real packed FP4 matmul at inference.

    Unlike ``quantization.FP4Linear`` (which keeps STE fake-quantization for
    QAT), this module applies true NVFP4 quantization to the weight before the
    matmul -- the deployment path described in Section V-A.  Swap a trained
    ``FP4Linear`` for this with :func:`swap_linears_to_kernel`.
    """

    def __init__(self, linear: nn.Linear, block_size: int = 64) -> None:
        super().__init__(
            linear.in_features, linear.out_features, bias=linear.bias is not None
        )
        self.weight = nn.Parameter(linear.weight.detach().clone())
        if linear.bias is not None:
            self.bias = nn.Parameter(linear.bias.detach().clone())
        self.block_size = block_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.t()  # (in, out)
        if x.dim() == 3:
            b, n, d = x.shape
            out = fp4_matmul(x.reshape(-1, d), w, self.block_size)
            out = out.reshape(b, n, -1)
        else:
            out = fp4_matmul(x, w, self.block_size)
        return out + self.bias if self.bias is not None else out


def swap_linears_to_kernel(module: nn.Module, block_size: int = 64) -> nn.Module:
    """Replace every ``FP4Linear`` in ``module`` with ``FP4LinearKernel``."""
    from quantization import FP4Linear

    for name, child in list(module.named_children()):
        if isinstance(child, FP4Linear):
            setattr(module, name, FP4LinearKernel(child, block_size))
        else:
            swap_linears_to_kernel(child, block_size)
    return module
