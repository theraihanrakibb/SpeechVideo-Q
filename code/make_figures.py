"""Generate all paper figures into the ``docs/legacy-figures/`` folder.

Every figure is produced directly from the tables in the paper (main text +
appendix), so the plots stay in sync with the reported numbers. Run:

    python code/make_figures.py

The style follows tight academic plotting conventions (high DPI, serif type,
subtle y-grid, hatched "ours" bars so they read in grayscale).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parents[1] / "docs" / "legacy-figures"
OUT.mkdir(parents=True, exist_ok=True)

# ---- Palette ---------------------------------------------------------------- #
C_BASE = "#5B7DA6"   # BF16 / baselines (muted steel blue)
C_OURS = "#E07B39"   # NVFP4-DiT (ours, warm orange)
C_GRID = "#E2E2E2"
C_RED  = "#C0392B"

plt.rcParams.update({
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "font.size": 11,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9,
    "figure.titlesize": 13,
    "figure.titleweight": "bold",
    "axes.grid": False,
    "axes.axisbelow": True,
    "figure.autolayout": False,
})


def _save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def _finalize(ax, ylabel=None, xlabel=None, grid=True):
    if grid:
        ax.grid(axis="y", color=C_GRID, alpha=1.0, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(direction="out", length=3.5, width=0.8)
    if ylabel:
        ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)


def _bars(ax, labels, values, fmt="{:.1f}", colors=None, yerr=None, ypad=0.14):
    x = np.arange(len(labels))
    if colors is None:
        colors = [C_BASE] * len(values)
        colors[-1] = C_OURS
    bars = ax.bar(x, values, color=colors, edgecolor="black", linewidth=0.7,
                  yerr=yerr, capsize=3 if yerr is not None else 0, zorder=3)
    for i, b in enumerate(bars):
        if i == len(values) - 1:
            b.set_hatch("//")
    if yerr is not None:
        yerr = np.asarray(yerr)
        vtop = float(np.max(np.asarray(values) + yerr))
    else:
        vtop = float(np.max(values))
    top = vtop * (1 + ypad)
    for i, v in enumerate(values):
        off = top * 0.015 + (yerr[i] if yerr is not None else 0)
        ax.text(i, v + off, fmt.format(v), ha="center", va="bottom",
                fontsize=7.5, zorder=5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0, top)
    _finalize(ax)
    return bars


def _grouped(ax, labels, values_list, series_labels, colors_list,
             hatches_list=None, fmt="{:.1f}", ypad=0.17):
    x = np.arange(len(labels))
    n = len(values_list)
    w = 0.8 / n
    vmax = max(float(np.max(v)) for v in values_list)
    top = vmax * (1 + ypad)
    for j, (vals, col, sl) in enumerate(
            zip(values_list, colors_list, hatches_list or [None] * n)):
        offset = (j - (n - 1) / 2) * w
        bars_j = ax.bar(x + offset, vals, w, label=sl, color=col,
                        edgecolor="black", linewidth=0.7, zorder=3)
        if hatches_list and hatches_list[j]:
            for b in bars_j:
                b.set_hatch(hatches_list[j])
        for i, v in enumerate(vals):
            ax.text(x[i] + offset, v + top * 0.015, fmt.format(v),
                    ha="center", va="bottom", fontsize=7)
    ax.set_ylim(0, top)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.legend(fontsize=8.5, frameon=False, loc="best")
    _finalize(ax)
    return bars_j


# --------------------------------------------------------------------------- #
# 1. Architecture / pipeline diagram
# --------------------------------------------------------------------------- #
def architecture() -> None:
    fig, ax = plt.subplots(figsize=(12, 6.6))
    ax.set_xlim(0, 12); ax.set_ylim(0, 7); ax.axis("off")

    def box(x, y, w, h, text, fc="#eef3fb", ec="#4c72b0", fs=9, lw=1.4, weight="normal"):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.02,rounding_size=0.10",
                                    fc=fc, ec=ec, lw=lw, zorder=2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, weight=weight, zorder=3, linespacing=1.35)

    def arrow(x1, y1, x2, y2, color="#555"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=14, lw=1.5, color=color,
                                     shrinkA=1, shrinkB=1, zorder=6))

    # ---- Inputs (left column) ----
    xi, wi, hi = 0.28, 2.05, 0.92
    box(xi, 5.45, wi, hi, "Noisy video\nlatents  $x_T$", fc="#fdf2e9", ec="#dd8452")
    box(xi, 4.12, wi, hi, "Text prompt\n(text encoder)", fc="#fdf2e9", ec="#dd8452")
    box(xi, 2.79, wi, hi, "Audio\nmel-spectrogram", fc="#fdf2e9", ec="#dd8452")

    # ---- Audio-guided DiT backbone (center) ----
    bx, by, bw, bh = 2.95, 1.75, 6.15, 4.75
    box(bx, by, bw, bh, "", fc="#fbfbfb", ec="#888", lw=1.1)
    ax.text(bx + bw / 2, by + bh + 0.10, "Audio-Guided Video DiT  (NVFP4 QAT)",
            ha="center", va="bottom", fontsize=10.5, weight="bold")

    ix, iw = bx + 0.22, bw - 0.44
    box(ix, 5.55, iw, 0.70,
        "Patch embed + positional + timestep (sinusoidal) embedding", fs=8.4)
    box(ix, 4.20, iw, 1.05,
        "DiT Block $\\times$ L (NVFP4 QAT)\n"
        "Self-Attn (per-head $s_{head}$)  $\\rightarrow$  Cross-Modal Attn (Eq. 10)  $\\rightarrow$  FFN\n"
        "each Linear = NVFP4 (E2M1); learnable per-block scale", fs=8.0)
    box(ix, 3.00, iw, 0.72, "AdaLN modulation from timestep  +  LayerNorm", fs=8.4)
    box(ix, 1.85, iw, 0.80,
        "Final norm + linear head  $\\rightarrow$  predicted noise $\\epsilon_\\theta$", fs=8.4)

    # ---- Output ----
    ox, oy, ow, oh = 9.55, 3.95, 2.20, 1.05
    box(ox, oy, ow, oh, "Denoised latents\n$\\rightarrow$ VAE decoder\n$\\rightarrow$ Video",
        fc="#e9f5ec", ec="#59a14f")

    # ---- Kernels / serving band ----
    box(bx, 0.42, bw, 0.82,
        "FP4-packed Triton kernels (Section V-A)   +   vLLM continuous batching (Algorithm 3)",
        fc="#fdecea", ec="#c0392b", fs=8.6)

    # ---- Input -> backbone arrows (parallel, semantically aligned) ----
    arrow(2.33, 5.91, bx + 0.02, 5.91)   # latents  -> patch embed
    arrow(2.33, 4.58, bx + 0.02, 4.60)   # text     -> cross-modal block
    arrow(2.33, 3.25, bx + 0.02, 4.38)   # audio    -> cross-modal block

    # ---- Pipeline flow inside the backbone ----
    cx = ix + iw / 2
    arrow(cx, 5.55, cx, 5.25)
    arrow(cx, 4.20, cx, 3.72)
    arrow(cx, 3.00, cx, 2.65)

    # ---- Backbone -> output / serving band ----
    arrow(bx + bw, 4.47, ox, 4.47)
    arrow(cx, by, cx, 1.24)

    # ---- Iterative denoising loop (the block is applied T steps: x_T -> x_0) ----
    ax.add_patch(FancyArrowPatch((bx + bw - 0.12, 2.10), (bx + bw - 0.12, 5.55),
                                connectionstyle="arc3,rad=0.32", arrowstyle="-|>",
                                mutation_scale=12, lw=1.3, color="#9a9a9a", zorder=4))
    ax.text(bx + bw + 0.04, 3.70,
            "denoising\nsteps  $t=T\\!\\rightarrow\\!0$",
            ha="left", va="center", fontsize=7.4, color="#666666", zorder=7)

    ax.set_title("NVFP4-DiT: 4-bit audio-guided video diffusion transformer",
                 fontsize=12.5, weight="bold", pad=10)
    _save(fig, "architecture.png")


# --------------------------------------------------------------------------- #
# 2. FP4 (E2M1) quantization concept
# --------------------------------------------------------------------------- #
def fp4_levels() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    mags = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    levels = sorted([-m for m in mags] + [0.0] + mags)
    ax1.stem(levels, np.ones(len(levels)), basefmt=" ", linefmt="-",
             markerfmt="o", label="representable levels")
    ax1.set_title("NVFP4 (E2M1) representable levels")
    ax1.set_xlabel("value (in units of block scale s)")
    ax1.set_yticks([])
    ax1.set_ylim(0, 1.18)
    ax1.axvline(-6, color=C_RED, ls="--", lw=1.0)
    ax1.axvline(6, color=C_RED, ls="--", lw=1.0)
    ax1.text(-6, 1.05, "clip -6", color=C_RED, fontsize=8, ha="center")
    ax1.text(6, 1.05, "clip +6", color=C_RED, fontsize=8, ha="center")
    _finalize(ax1, grid=False)

    x = np.linspace(-1, 1, 200)
    y = np.tanh(3 * x)
    ax2.plot(x, y, color="#888888", lw=1.4, label="original block")
    amax = 0.9
    s = amax / 6.0
    q = np.clip(np.round(y / s / 0.5) * 0.5 * s, -6 * s, 6 * s)
    ax2.step(x, q, color=C_OURS, lw=1.8, where="mid",
             label="FP4-quantized (s = amax/6)")
    ax2.set_title("Block-scaled FP4 fake quantization (STE)")
    ax2.set_xlabel("element index (block of 64)")
    _finalize(ax2)
    ax2.legend(fontsize=8, frameon=False, loc="lower right")
    _save(fig, "fp4_quantization.png")


# --------------------------------------------------------------------------- #
# 3. Main results (Table II)
# --------------------------------------------------------------------------- #
def main_results() -> None:
    methods = ["DiT-B\n(BF16)", "DiT-B\n+FP8", "DiT-B\n+INT8", "DiT-B\n+static FP4", "NVFP4-DiT\n(ours)"]
    fvd = [98.3, 100.1, 105.7, 187.3, 99.2]
    sync = [0.892, 0.885, 0.871, 0.723, 0.886]
    clip = [0.312, 0.308, 0.301, 0.241, 0.309]
    lpips = [0.087, 0.089, 0.094, 0.156, 0.088]
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 4.2))
    specs = [("FVD (lower better)", fvd, "{:.1f}"),
             ("SyncNet (higher better)", sync, "{:.3f}"),
             ("CLIP-T (higher better)", clip, "{:.3f}"),
             ("LPIPS (lower better)", lpips, "{:.3f}")]
    for ax, (t, d, fmt) in zip(axes, specs):
        _bars(ax, methods, d, fmt=fmt)
        ax.set_title(t)
    fig.suptitle("Table II - Quality comparison on WebVid-10M", weight="bold")
    _save(fig, "main_results.png")


# --------------------------------------------------------------------------- #
# 4. Quality across architectures (Table III)
# --------------------------------------------------------------------------- #
def architectures() -> None:
    models = ["DiT-S", "DiT-B", "DiT-L", "SVD"]
    fvd_b = [112.4, 98.3, 87.6, 82.1]; fvd_f = [113.8, 99.2, 88.9, 83.4]
    sync_b = [0.854, 0.892, 0.917, 0.903]; sync_f = [0.849, 0.886, 0.912, 0.898]
    mem_b = [14.2, 28.5, 56.3, 42.1]; mem_f = [3.2, 6.8, 13.5, 10.1]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.5, 4.2))
    _grouped(ax1, models, [fvd_b, fvd_f], ["BF16", "NVFP4-DiT"],
             [C_BASE, C_OURS], [None, "//"], fmt="{:.1f}")
    ax1.set_title("FVD (lower better)")
    _grouped(ax2, models, [sync_b, sync_f], ["BF16", "NVFP4-DiT"],
             [C_BASE, C_OURS], [None, "//"], fmt="{:.3f}")
    ax2.set_title("SyncNet (higher better)")
    _grouped(ax3, models, [mem_b, mem_f], ["BF16", "NVFP4-DiT"],
             [C_BASE, C_OURS], [None, "//"], fmt="{:.1f}")
    ax3.set_title("Memory (GB) - 76.3% avg reduction")
    fig.suptitle("Table III - Quality, synchronization & memory across architectures",
                 weight="bold")
    _save(fig, "quality_architectures.png")


# --------------------------------------------------------------------------- #
# 5. Inference performance (Table IV)
# --------------------------------------------------------------------------- #
def inference_perf() -> None:
    methods = ["BF16", "FP8", "INT8", "NVFP4-DiT"]
    throughput = [0.31, 0.67, 0.72, 1.05]
    latency = [101.2, 46.8, 43.6, 29.8]
    memory = [28.5, 14.3, 12.1, 6.8]
    energy = [892, 412, 384, 285]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6))
    specs = [("Throughput (videos/s, higher better)", throughput, "{:.2f}"),
             ("Latency (ms/frame, lower better)", latency, "{:.1f}"),
             ("Memory (GB, lower better)", memory, "{:.1f}"),
             ("Energy (J/video, lower better)", energy, "{:.0f}")]
    for ax, (t, d, fmt) in zip(axes.flat, specs):
        _bars(ax, methods, d, fmt=fmt)
        ax.set_title(t, fontsize=10.5)
    fig.suptitle("Table IV - Inference performance (batch=4, 32 frames)", weight="bold")
    _save(fig, "inference_performance.png")


# --------------------------------------------------------------------------- #
# 6. SyncNet noise robustness (Table V)
# --------------------------------------------------------------------------- #
def syncnet_robust() -> None:
    cond = ["Clean", "+10dB", "+20dB", "Cross-modal"]
    b = [0.892, 0.845, 0.781, 0.023]; f = [0.886, 0.839, 0.774, 0.021]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    _grouped(ax, cond, [b, f], ["BF16", "NVFP4-DiT"],
             [C_BASE, C_OURS], [None, "//"], fmt="{:.3f}")
    ax.set_ylabel("SyncNet accuracy")
    ax.set_title("Table V - Audio-visual sync under noise (<0.7% drop)", weight="bold")
    _save(fig, "syncnet_robustness.png")


# --------------------------------------------------------------------------- #
# 7. Training cost (Table VI)
# --------------------------------------------------------------------------- #
def training_cost() -> None:
    prec = ["BF16", "FP8", "NVFP4-DiT"]
    gpu = [4800, 2400, 1600]; energy = [28.8, 14.4, 9.6]; cost = [9600, 4800, 3200]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9))
    specs = [("GPU hours", gpu, "{:.0f}"),
             ("Energy (MWh)", energy, "{:.1f}"),
             ("Cost ($)", cost, "{:.0f}")]
    for ax, (t, d, fmt) in zip(axes, specs):
        _bars(ax, prec, d, fmt=fmt, colors=[C_BASE, "#9bb0c9", C_OURS])
        ax.set_title(t, fontsize=10.5)
    fig.suptitle("Table VI - Training cost (66.7% reduction)", weight="bold")
    _save(fig, "training_cost.png")


# --------------------------------------------------------------------------- #
# 8. Block-size ablation (Table VII)
# --------------------------------------------------------------------------- #
def block_size() -> None:
    blk = ["1x1", "4x4", "8x8", "16x16", "32x32", "Adaptive"]
    fvd = [98.7, 98.9, 99.2, 100.1, 104.3, 98.9]
    sync = [0.888, 0.887, 0.886, 0.882, 0.871, 0.888]
    x = np.arange(len(blk))
    fig, ax1 = plt.subplots(figsize=(9, 4.2))
    bars = ax1.bar(x, fvd, color=[C_BASE] * 5 + [C_OURS],
                   edgecolor="black", linewidth=0.7, zorder=3)
    bars[-1].set_hatch("//")
    for i, v in enumerate(fvd):
        ax1.text(i, v + 1.3, f"{v:.1f}", ha="center", fontsize=7.5)
    ax1.set_ylim(0, max(fvd) * 1.15)
    ax1.set_ylabel("FVD (lower better)")
    ax1.set_xticks(x); ax1.set_xticklabels(blk)
    ax1.set_title("Table VII - Effect of FP4 block size (DiT-B)", weight="bold")
    _finalize(ax1)
    ax2 = ax1.twinx()
    ax2.plot(x, sync, color=C_RED, marker="o", lw=1.8, zorder=4,
             label="SyncNet accuracy")
    ax2.set_ylabel("SyncNet (higher better)")
    ax2.set_ylim(0.86, 0.90)
    ax2.grid(False)
    ax2.legend(loc="upper right", frameon=False, fontsize=8)
    _save(fig, "block_size_ablation.png")


# --------------------------------------------------------------------------- #
# 9. QAT ablation (Table VIII)
# --------------------------------------------------------------------------- #
def qat_ablation() -> None:
    cfg = ["No QAT\n(PTQ)", "+Standard\nQAT", "+Learnable\nscales", "+Cross-modal\nQAT", "+Temporal\nloss"]
    fvd = [187.3, 112.4, 102.1, 99.8, 99.2]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    _bars(ax, cfg, fvd, fmt="{:.1f}")
    ax.set_ylabel("FVD (lower better)")
    ax.set_title("Table VIII - Impact of QAT components", weight="bold")
    _save(fig, "qat_ablation.png")


# --------------------------------------------------------------------------- #
# 10. Kernel microbenchmarks (Table IX)
# --------------------------------------------------------------------------- #
def kernels() -> None:
    k = ["FP16\nbaseline", "Naive FP4", "FP4 Triton\n(no pack)", "FP4 Triton\n(packed)", "FP4 FlashAttn\n(ours)"]
    t = [245, 187, 132, 89, 67]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    _bars(ax, k, t, fmt="{:.0f}")
    ax.set_ylabel("Time (us, lower better)")
    ax.set_title("Table IX - Kernel microbenchmarks (DiT-B attention)", weight="bold")
    _save(fig, "kernel_performance.png")


# --------------------------------------------------------------------------- #
# 11. Cross-dataset generalization (Table X)
# --------------------------------------------------------------------------- #
def cross_dataset() -> None:
    pairs = ["WebVid->UCF", "WebVid->VGG", "UCF->WebVid", "VGG->UCF"]
    b = [125.3, 98.7, 112.4, 118.7]; f = [126.8, 99.9, 114.1, 120.3]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    _grouped(ax, pairs, [b, f], ["BF16", "NVFP4-DiT"],
             [C_BASE, C_OURS], [None, "//"], fmt="{:.1f}")
    ax.set_ylabel("FVD")
    ax.set_title("Table X - Cross-dataset generalization (1.2-1.5% drop)", weight="bold")
    _save(fig, "cross_dataset.png")


# --------------------------------------------------------------------------- #
# 12. Compression robustness (Table XI)
# --------------------------------------------------------------------------- #
def compression() -> None:
    crf = ["CRF 18", "CRF 23", "CRF 28"]
    b = [98.3, 101.2, 108.7]; f = [99.2, 102.4, 110.1]
    x = np.arange(len(crf))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(x, b, marker="o", color=C_BASE, lw=1.8, label="BF16")
    ax.plot(x, f, marker="s", color=C_OURS, lw=1.8, label="NVFP4-DiT")
    ax.set_xticks(x); ax.set_xticklabels(crf)
    ax.set_ylabel("FVD")
    ax.set_title("Table XI - Robustness to H.264 compression", weight="bold")
    ax.legend(frameon=False, fontsize=9)
    _finalize(ax)
    _save(fig, "compression_robustness.png")


# --------------------------------------------------------------------------- #
# 13. Resolution scaling (Table XII)
# --------------------------------------------------------------------------- #
def resolution() -> None:
    res = ["336x336", "224x224", "168x168"]
    b = [98.3, 112.4, 135.2]; f = [99.2, 113.8, 137.1]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    _grouped(ax, res, [b, f], ["BF16", "NVFP4-DiT"],
             [C_BASE, C_OURS], [None, "//"], fmt="{:.1f}")
    ax.set_ylabel("FVD")
    ax.set_title("Table XII - Robustness to resolution scaling", weight="bold")
    _save(fig, "resolution_robustness.png")


# --------------------------------------------------------------------------- #
# 14. User study (Table XIII)
# --------------------------------------------------------------------------- #
def user_study() -> None:
    metrics = ["Visual Quality", "Temporal Coherence", "Audio-Visual Sync", "Overall"]
    bf16 = [48, 46, 51, 47]; fp4 = [52, 54, 49, 53]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    _grouped(ax, metrics, [bf16, fp4], ["Prefer BF16", "Prefer NVFP4-DiT"],
             [C_BASE, C_OURS], [None, "//"], fmt="{:.0f}")
    ax.set_ylabel("% preference")
    ax.set_title("Table XIII - User preference study (n=50)", weight="bold")
    _save(fig, "user_study.png")


# --------------------------------------------------------------------------- #
# 15. Latency breakdown (Table XIV)
# --------------------------------------------------------------------------- #
def latency_breakdown() -> None:
    comp = ["Attention", "FFN", "Cross-modal fusion", "Other"]
    b = [112, 78, 45, 10]; f = [38, 26, 15, 5]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    _grouped(ax, comp, [b, f], ["BF16", "NVFP4-DiT"],
             [C_BASE, C_OURS], [None, "//"], fmt="{:.0f}")
    ax.set_ylabel("ms / 32-frame video")
    ax.set_title("Table XIV - Inference latency breakdown (245 -> 84 ms)", weight="bold")
    _save(fig, "latency_breakdown.png")


def main() -> None:
    architecture()
    fp4_levels()
    main_results()
    architectures()
    inference_perf()
    syncnet_robust()
    training_cost()
    block_size()
    qat_ablation()
    kernels()
    cross_dataset()
    compression()
    resolution()
    user_study()
    latency_breakdown()
    print("\nAll figures written to", OUT)


if __name__ == "__main__":
    main()
