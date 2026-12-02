"""Paper figures for the IEEE paper -> paper_assets/*.png (300 dpi, each < 2 MB) + paper_assets/CAPTIONS.md.

Documentation tooling only (not part of the pipeline). Every number is read from results/tables/; the example rooms
are the shipped v6 demo outputs (outputs/v6_demo, outputs/v6_review); three figures run models live on a few images
(SD 1.5 base vs + LoRA, Depth Anything vs MiDaS on NYU, the preprocessing examples).
Usage:  python scripts/make_paper_assets.py [--no-gpu]
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "paper_assets"
TAB = ROOT / "results" / "tables"
DPI, MAX_BYTES = 300, 2 * 1024 * 1024
# categorical slots 1-3 of the reference palette (validated colour-blind safe as a 3-set) + neutral grey baseline
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9a9a95"
INK, INK2 = "#191919", "#666666"
CAPTIONS: list[tuple[str, str]] = []
DEMO = [("a coastal style bedroom", 22), ("a mid-century modern style dining room", 44),
        ("a rustic style kitchen", 33), ("an art deco style bathroom", 55)]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": "#bbbbbb",
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 9, "axes.titleweight": "bold"})


def save(fig, name: str, caption: str) -> None:
    """Save at 300 dpi; if the PNG exceeds 2 MB, shrink the figure size (dpi stays 300) until it fits."""
    path = OUT / name
    w, h = fig.get_size_inches()
    for scale in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5):
        fig.set_size_inches(w * scale, h * scale)
        buf = io.BytesIO()
        fig.savefig(buf, dpi=DPI, bbox_inches="tight", format="png", facecolor="white")
        if buf.tell() <= MAX_BYTES:
            break
    path.write_bytes(buf.getvalue())
    plt.close(fig)
    CAPTIONS.append((name, caption))
    print(f"{name}: {buf.tell() / 2**20:.2f} MB")


def rgb(p) -> np.ndarray:
    """Read an image file as RGB."""
    return cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)


def slug(prompt: str, seed: int) -> str:
    """Folder name of a demo room (same rule as src/pipeline.slug)."""
    from src.pipeline import slug as s
    return s(prompt, seed)


def bars(ax, labels, values, colors, fmt="{:.3f}", title="", ylabel="", lower_better=None):
    """Thin bars with a value label on each bar (few bars per panel), recessive grid, one measure per axis."""
    x = np.arange(len(values))
    ax.bar(x, values, width=0.62, color=colors, edgecolor="white", linewidth=1.0)
    for i, v in enumerate(values):
        ax.text(i, v, fmt.format(v), ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.set_xticks(x, labels, fontsize=6.8)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    if lower_better is not None:
        title += "  (lower is better)" if lower_better else "  (higher is better)"
    ax.set_title(title, loc="left")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, max(values) * 1.18)


# ------------------------------------------------------------------------------------------------------------------
def fig_pipeline() -> None:
    """Architecture diagram of the final system (v6 360 degree mode + Quick mode), drawn with matplotlib."""
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis("off")

    def box(x, y, w, h, title, sub, color):
        """Rounded stage box with a bold title and a grey subtitle."""
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=color, ec="#888888",
                                    lw=0.6))
        ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center", fontsize=5.9, weight="bold", color=INK)
        ax.text(x + w / 2, y + h * 0.33, sub, ha="center", va="center", fontsize=4.4, color=INK2, linespacing=1.1)

    def arrow(x0, y0, x1, y1):
        """Arrow between two stage boxes."""
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.7, color="#555555"))

    lay, gen, ip, out = "#dbe9fb", "#fde3d4", "#d3f3ea", "#eeeeec"
    ax.text(0, 60, "360° Room mode (v6, scene first)", fontsize=8, weight="bold", color=INK)
    W, H, y1, y2 = 14.5, 9.5, 47, 33
    row1 = [("Text prompt", "room type + style\n+ seed", out),
            ("Layout rules", "size, door, windows,\nwall-aligned furniture", lay),
            ("Proxy 3D scene", "47 CC0 models fitted\nto footprints", lay),
            ("Ray casting", "equirect. depth,\nnormals, instance ids", ip),
            ("SDXL panorama", "360Redmond LoRA +\ndepth ControlNet 0.9\n2048×1024", gen),
            ("Window check", "SegFormer; SD\ninpaint / LaMa", ip)]
    xs = [0.5 + i * 16.5 for i in range(6)]
    for x, (t, s, c) in zip(xs, row1):
        box(x, y1, W, H, t, s, c)
    for i in range(5):
        arrow(xs[i] + W + 0.4, y1 + H / 2, xs[i + 1] - 0.4, y1 + H / 2)
    row2 = [("Floor plan", "from the layout +\nview cones (PNG/SVG)", out),
            ("Dollhouse", "textured proxy +\ntop-down (.glb)", out),
            ("Real-ESRGAN ×2", "pano 4096×2048,\nshots 1536×1152", ip),
            ("Shot re-render", "SD 1.5 + depth\nControlNet img2img,\nstrength 0.55", gen),
            ("Reprojection", "pano through proxy\n(z-buffer) + LaMa", ip),
            ("Cameras", "hero / H2 / walls A-D,\nlevel + lens shift", lay)]
    for x, (t, s, c) in zip(xs, row2):
        box(x, y2, W, H, t, s, c)
    for i in range(5, 0, -1):
        arrow(xs[i] - 0.4, y2 + H / 2, xs[i - 1] + W + 0.4, y2 + H / 2)
    arrow(xs[5] + W / 2, y1 - 0.4, xs[5] + W / 2, y2 + H + 0.4)

    ax.text(0, 26, "Quick mode (single image)", fontsize=8, weight="bold", color=INK)
    y3 = 12
    row3 = [("Text prompt", "a <style> style\n<room>", out),
            ("SD 1.5 + LoRA", "our MMIS LoRA, r 8;\nDDIM 30, CFG 7.5", gen),
            ("Preprocessing", "noise-gated Gaussian\ndenoise (σ>15)", ip),
            ("Analysis", "Canny edges,\nSegFormer + morphology", ip),
            ("Metric depth", "Depth Anything V2\nMetric + refinement", gen),
            ("3D + plan", "point cloud, mesh,\nRANSAC floor plan", out)]
    for x, (t, s, c) in zip(xs, row3):
        box(x, y3, W, H, t, s, c)
    for i in range(5):
        arrow(xs[i] + W + 0.4, y3 + H / 2, xs[i + 1] - 0.4, y3 + H / 2)
    for (c, t), x in zip([(lay, "layout / geometry"), (gen, "generative model"), (ip, "image processing / projection"),
                          (out, "input / output")], (0.5, 24, 47.5, 79)):
        ax.add_patch(FancyBboxPatch((x, 2), 3, 3, boxstyle="round,pad=0.2", fc=c, ec="#888888", lw=0.5))
        ax.text(x + 4.2, 3.5, t, va="center", fontsize=6.2, color=INK2)
    save(fig, "fig01_pipeline.png",
         "Architecture of RoomGen3D. Top: the final 360° Room mode (v6, scene first): a rule-based layout and a proxy "
         "scene of CC0 furniture models are decided first; the ray-cast depth conditions an SDXL panorama (360Redmond "
         "LoRA + depth ControlNet, scale 0.9); design shots are re-projected through the proxy and re-rendered; the "
         "floor plan and dollhouse come from the exact scene. Bottom: the Quick single-image mode (SD 1.5 + our MMIS "
         "LoRA → noise-gated preprocessing → Canny/segmentation → metric depth → point cloud, mesh, floor plan).")


def fig_examples() -> None:
    """Prompt -> 2D design shot -> panorama -> 3D dollhouse -> floor plan, for four demo prompts."""
    cols = ["2D design\n(hero shot)", "360° panorama\n(equirectangular)", "3D dollhouse\n(browser render)", "Floor plan\n(with view cones)"]
    fig, axes = plt.subplots(len(DEMO), 4, figsize=(7.2, 1.62 * len(DEMO)),
                             gridspec_kw={"width_ratios": [1.33, 2.0, 1.33, 1.05]})
    for r, (p, s) in enumerate(DEMO):
        d = ROOT / "outputs" / "v6_demo" / slug(p, s)
        ims = [rgb(d / "shots" / "H.jpg"), rgb(d / "pano_2048.jpg"),
               rgb(ROOT / "outputs" / "v6_review" / slug(p, s) / "r13_doll_a.png"), rgb(d / "floorplan_v6.png")]
        for c, im in enumerate(ims):
            ax = axes[r, c]
            ax.imshow(cv2.resize(im, (min(im.shape[1], 900), int(im.shape[0] * min(im.shape[1], 900) / im.shape[1])),
                                 interpolation=cv2.INTER_AREA))
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(cols[c], fontsize=6.5, weight="bold")
        axes[r, 0].set_ylabel(p.split(' ', 1)[1].replace(' style ', ' style\n') + f', seed {s}', fontsize=6, rotation=90, color=INK)
    fig.tight_layout(pad=0.3, w_pad=0.2, h_pad=0.4)
    save(fig, "fig02_examples.png",
         "Example outputs of the final pipeline (v6, tag v6-final) for four of the six fixed demo prompts: the hero "
         "design shot (1536×1152), the 2048×1024 panorama, the textured dollhouse rendered in a real browser "
         "(headed Chromium, <model-viewer>), and the floor plan drawn from the layout with the camera of every design "
         "shot and its view cone.")


def fig_metric_charts() -> None:
    """Bar charts for the metric tables (one measure per panel, values on the bars)."""
    # 2D: base vs LoRA checkpoints
    t = pd.read_csv(TAB / "eval_2d.csv").set_index("model").loc[["sd15_base", "lora_step1000", "lora_step2000", "lora_step3000"]]
    lab = ["SD 1.5\nbase", "LoRA\n1000", "LoRA\n2000", "LoRA\n3000"]
    col = [GREY, BLUE, BLUE, BLUE]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
    bars(axes[0], lab, t.fid.values, col, "{:.1f}", "FID", lower_better=True)
    bars(axes[1], lab, t.kid_mean.values * 1e3, col, "{:.1f}", "KID ×10³", lower_better=True)
    bars(axes[2], lab, t.clip_mean.values, col, "{:.1f}", "CLIP Score", lower_better=False)
    axes[2].set_ylim(20, 29.5)
    fig.tight_layout()
    save(fig, "fig03_2d_eval.png",
         "2D generation on 500 held-out MMIS captions (one image per caption and model, same seed per caption, DDIM 30 "
         "steps, CFG 7.5). FID/KID: Inception-v3 features against the 500 real held-out images (generated images "
         "resized to 256 px); KID mean over 100 subsets of 100. CLIP Score: ViT-L/14. The LoRA lowers FID by 15 % and "
         "roughly halves KID; CLIP drops by about one point (real MMIS images score 22.8 on the same captions). "
         "Source: results/tables/eval_2d.csv.")

    # depth models on NYU
    t = pd.read_csv(TAB / "depth_models.csv").set_index("model").loc[["midas", "depth_anything"]]
    lab = ["MiDaS\n(DPT-Hybrid)", "Depth Anything\n(ViT-B)"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
    bars(axes[0], lab, t.abs_rel.values, [GREY, BLUE], "{:.4f}", "AbsRel", lower_better=True)
    bars(axes[1], lab, t.rmse.values, [GREY, BLUE], "{:.3f}", "RMSE (m)", lower_better=True)
    bars(axes[2], lab, t.delta1.values, [GREY, BLUE], "{:.3f}", "δ < 1.25", lower_better=False)
    axes[2].set_ylim(0.8, 1.0)
    fig.tight_layout()
    save(fig, "fig04_depth_models.png",
         "Monocular depth on all 654 NYU Depth V2 test images (480×640, Eigen crop, valid depth ≤ 10 m). Both models "
         "predict relative inverse depth and are aligned per image by a least-squares scale and shift in disparity "
         "space. Depth Anything has 44 % lower AbsRel than MiDaS. Source: results/tables/depth_models.csv.")

    # preprocessing ablation
    t = pd.read_csv(TAB / "depth_ablation.csv")
    conds = ["raw", "denoise", "clahe", "full_plain", "full_plain_refine"]
    names = ["Raw", "+Denoise", "+CLAHE", "+Full", "+Full\n+refine"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4))
    for ax, model, title in zip(axes, ["depth_anything", "midas"], ["Depth Anything", "MiDaS"]):
        s = t[t.model == model].set_index("condition").reindex(conds)
        bars(ax, names, s.abs_rel.values, [GREY, BLUE, ORANGE, AQUA, AQUA], "{:.4f}", f"{title}: AbsRel",
             lower_better=True)
        ax.set_ylim(s.abs_rel.min() * 0.9, s.abs_rel.max() * 1.03)
        ax.axhline(s.abs_rel.iloc[0], color=INK2, lw=0.7, ls="--")
    fig.tight_layout()
    save(fig, "fig05_preprocessing_ablation.png",
         "Preprocessing ablation on the 654 clean NYU test images (AbsRel; dashed line = raw input; y-axis zoomed). "
         "Denoising = adaptive bilateral filter, CLAHE on the L channel of LAB (clip 2, 8×8 tiles), Full = denoise → "
         "CLAHE → unsharp mask, refine = depth-map refinement. No step reduces the error on clean images (negative "
         "result). Source: results/tables/depth_ablation.csv.")

    # noise-gated preprocessing on the test split
    t = pd.read_csv(TAB / "depth_gated_test.csv")
    degs = ["clean", "noise15", "noise25", "noise50", "motion_blur", "motion_blur25", "low_light", "low_light_severe"]
    dl = ["clean", "noise\nσ15", "noise\nσ25", "noise\nσ50", "blur\n15 px", "blur\n25 px", "low\nlight", "severe\nlow light"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5))
    for ax, model, title in zip(axes, ["depth_anything", "midas"], ["Depth Anything", "MiDaS"]):
        s = t[t.model == model]
        raw = s[s.condition == "raw"].set_index("degradation").reindex(degs).abs_rel.values
        gat = s[s.condition == "gated"].set_index("degradation").reindex(degs).abs_rel.values
        x = np.arange(len(degs))
        ax.bar(x - 0.19, raw, 0.36, color=GREY, label="raw input", edgecolor="white", lw=0.8)
        ax.bar(x + 0.19, gat, 0.36, color=BLUE, label="noise-gated denoising", edgecolor="white", lw=0.8)
        ax.set_xticks(x, dl, fontsize=6)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
        ax.set_title(f"{title}: AbsRel  (lower is better)", loc="left")
        ax.set_ylim(min(raw.min(), gat.min()) * 0.85, max(raw.max(), gat.max()) * 1.05)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.5, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "fig06_gated_preprocessing.png",
         "Noise-gated preprocessing (Gaussian σ = 1 only when the estimated noise σ > 15; selected on the 795 NYU "
         "train images, evaluated once on the 654 test images) under synthetic degradations. It recovers 49 % / 59 % "
         "of the AbsRel damage at noise σ = 25 / 50 for Depth Anything and leaves clean, blurred and moderately dark "
         "images unchanged. Source: results/tables/depth_gated_test.csv.")

    # denoising quality
    t = pd.read_csv(TAB / "depth_denoise_quality.csv")
    meth = ["noisy", "gaussian", "bilateral_fixed", "bilateral_auto"]
    ml = ["noisy input", "Gaussian σ=1", "bilateral, fixed", "bilateral, adaptive"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4))
    for ax, metric, title in zip(axes, ["psnr_mean", "ssim_mean"], ["PSNR (dB)", "SSIM"]):
        x = np.arange(3)
        for k, (mm, lab, c) in enumerate(zip(meth, ml, [GREY, BLUE, ORANGE, AQUA])):
            v = [t[(t.noise_sigma == s) & (t.method == mm)][metric].iloc[0] for s in (15, 25, 50)]
            ax.bar(x + (k - 1.5) * 0.2, v, 0.19, color=c, label=lab, edgecolor="white", lw=0.6)
        ax.set_xticks(x, ["noise σ = 15", "σ = 25", "σ = 50"])
        ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
        ax.set_title(f"{title}  (higher is better)", loc="left")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.5, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "fig07_denoising_quality.png",
         "Denoising quality against the clean image, mean over the 654 NYU test images. The adaptive bilateral filter "
         "(colour σ = 3 × estimated noise) has the best PSNR at σ = 15/25; the Gaussian filter has the best SSIM at "
         "every level. Source: results/tables/depth_denoise_quality.csv.")

    # depth refinement: flying pixels and AbsRel
    t = pd.read_csv(TAB / "depth_refinement_boundary.csv")
    rows = [("depth_anything", "clean", "raw", "DA, clean"), ("depth_anything", "noise25", "full_plain", "DA, noise σ25"),
            ("depth_anything", "low_light", "full_plain", "DA, low light"), ("midas", "clean", "raw", "MiDaS, clean")]
    fp_b, fp_a, ar_b, ar_a, lab = [], [], [], [], []
    for m, d, i, l in rows:
        r = t[(t.model == m) & (t.degradation == d) & (t["input"] == i)].iloc[0]
        fp_b.append(r.flying_pct); fp_a.append(r.flying_pct_refined); ar_b.append(r.abs_rel); ar_a.append(r.abs_rel_refined)
        lab.append(l)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.3))
    for ax, b, a, title, fmt in [(axes[0], fp_b, fp_a, "Flying pixels (%)  (lower is better)", "{:.2f}"),
                                 (axes[1], ar_b, ar_a, "AbsRel  (lower is better)", "{:.4f}")]:
        x = np.arange(len(lab))
        ax.bar(x - 0.19, b, 0.36, color=GREY, label="before refinement", edgecolor="white")
        ax.bar(x + 0.19, a, 0.36, color=BLUE, label="after refinement", edgecolor="white")
        for xi, v in zip(x, a):
            ax.text(xi + 0.19, v, fmt.format(v), ha="center", va="bottom", fontsize=5.8)
        ax.set_xticks(x, lab, fontsize=6.5); ax.set_title(title, loc="left")
        ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    axes[0].legend(fontsize=6, frameon=False)
    axes[1].set_ylim(0, max(ar_b) * 1.25)
    fig.tight_layout()
    save(fig, "fig08_depth_refinement.png",
         "Depth-map refinement (median + bilateral filter, Canny-guided edge-aware smoothing, morphological hole "
         "filling) on the 654 NYU test images: about a third of the flying pixels are removed, while AbsRel changes by "
         "≤ 0.001. Source: results/tables/depth_refinement_boundary.csv.")

    # panorama generators
    t = pd.read_csv(TAB / "pano_configs.csv")
    order = ["w0_nocirc", "w0_circ", "w05_circ", "w08_circ", "w10_circ", "alt_sd21_circ"]
    t = t.set_index("config").reindex(order)
    lab = ["LoRA,\nno pad", "LoRA,\ncircular", "+MMIS\n0.5", "+MMIS\n0.8", "+MMIS\n1.0", "SD 2.1\npano"]
    col = [GREY, BLUE, BLUE, BLUE, BLUE, ORANGE]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    bars(axes[0], lab, t.seam_median.values, col, "{:.2f}", "Seam ratio", lower_better=True)
    bars(axes[1], lab, t.kid_x1e3.values, col, "{:.1f}", "KID ×10³", lower_better=True)
    bars(axes[2], lab, t.clip_mean.values, col, "{:.1f}", "CLIP", lower_better=False)
    axes[2].set_ylim(18, 23.5)
    for ax in axes:
        ax.tick_params(axis="x", labelsize=5.4)
    fig.tight_layout()
    save(fig, "fig09_panorama_generators.png",
         "360° panorama generators (v2 experiment; LoRA = SD 1.5 + 360° pano LoRA, +MMIS w = our LoRA at weight w, all with circular padding except the first; 60 panoramas per configuration, CLIP/KID on four 90° crops each vs. "
         "the 500 MMIS hold-out images). Circular padding removes the wrap seam (median seam ratio 3.60 → 0.83); our "
         "MMIS LoRA does not help on panoramas (negative result); the SD 2.1 panorama model was best and was used "
         "until v5. Source: results/tables/pano_configs.csv.")

    # v6 shots: LoRA vs no LoRA
    t = pd.read_csv(TAB / "v6_shots_summary.csv").set_index("config")
    cfg = ["lora0_s0.35", "lora1_s0.35", "lora0_s0.45", "lora1_s0.45", "lora0_s0.55", "lora1_s0.55"]
    lab = ["no LoRA\n0.35", "LoRA\n0.35", "no LoRA\n0.45", "LoRA\n0.45", "no LoRA\n0.55", "LoRA\n0.55"]
    col = [GREY, BLUE] * 3
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    bars(axes[0], lab, t.loc[cfg].kid_x1e3.values, col, "{:.1f}", "KID ×10³", lower_better=True)
    bars(axes[1], lab, t.loc[cfg]["clip"].values, col, "{:.1f}", "CLIP", lower_better=False)
    bars(axes[2], lab, t.loc[cfg].brisque.values, col, "{:.1f}", "BRISQUE", lower_better=True)
    axes[1].set_ylim(22, 24.8)
    for ax in axes:
        ax.tick_params(axis="x", labelsize=5.4)
    fig.tight_layout()
    save(fig, "fig10_v6_shots_lora.png",
         "v6 design-shot re-rendering (SD 1.5 + depth ControlNet img2img) with and without our MMIS LoRA at three "
         "strengths, 10 development rooms × 6 shots. The LoRA is better on KID at every strength, on CLIP at 0.35 and "
         "0.55 but not at 0.45, and worse on BRISQUE; the mean ranks tie and the tie-break (consistency) selected no LoRA, strength 0.55. "
         "Source: results/tables/v6_shots_summary.csv.")

    # 3D: single view vs 360 room (empty share) and layout-first
    t = pd.read_csv(TAB / "room3d_empty.csv")
    views = t.view.unique().tolist()
    sv = t[t["mode"] == "single_view"].set_index("view").reindex(views).empty_all_yaws.values * 100
    r3 = t[t["mode"] != "single_view"].set_index("view").reindex(views).empty_all_yaws.values * 100
    fig, ax = plt.subplots(figsize=(4.6, 2.4))
    x = np.arange(len(views))
    ax.bar(x - 0.19, sv, 0.36, color=GREY, label="single-view mesh", edgecolor="white")
    ax.bar(x + 0.19, r3, 0.36, color=BLUE, label="360° room mesh", edgecolor="white")
    for xi, v in zip(x, r3):
        ax.text(xi + 0.19, v, f"{v:.1f}", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(x, [v.replace("inside, ", "inside\n").replace(" from centre", "") for v in views], fontsize=6.5)
    ax.set_title("Empty share of rendered views (%)  (lower is better)", loc="left")
    ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True); ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    save(fig, "fig11_3d_coverage.png",
         "3D coverage on the six demo prompts: share of ray-cast views (eight 90° views around, from the centre and "
         "0.5 / 1.0 m off-centre, and dollhouse views from above) that hit no surface. Single-view mesh (Quick mode) "
         "vs. full-room mesh from the 360° panorama (v2). Source: results/tables/room3d_empty.csv.")

    # floor plan on NYU
    t = pd.read_csv(TAB / "floorplan_nyu.csv").set_index("condition")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
    lab = ["predicted\ndepth", "median-scaled\n(diagnostic)"]
    bars(axes[0], lab, t.loc[["metric", "scaled"]].wall_len_rel_err_median.values * 100, [BLUE, GREY], "{:.0f} %",
         "Wall length error", lower_better=True)
    bars(axes[1], lab, t.loc[["metric", "scaled"]].furn_iou.values, [BLUE, GREY], "{:.2f}", "Furniture IoU",
         lower_better=False)
    bars(axes[2], lab, t.loc[["metric", "scaled"]].furn_centroid_err_m.values, [BLUE, GREY], "{:.2f} m",
         "Furniture centroid error", lower_better=True)
    fig.tight_layout()
    save(fig, "fig12_floorplan_nyu.png",
         "Single-view floor plans on the 654 NYU test images, compared with the plan built from the ground-truth "
         "Kinect depth (same segmentation and intrinsics). Median relative wall-length error, furniture-footprint IoU "
         "and mean centroid error; median scaling (needs ground truth) shows that most of the error is the global "
         "depth scale. Source: results/tables/floorplan_nyu.csv.")


def fig_loss() -> None:
    """LoRA training loss curve (per step and 100-step running mean)."""
    t = pd.read_csv(TAB / "lora_mmis_loss.csv")
    fig, ax = plt.subplots(figsize=(4.6, 2.3))
    ax.plot(t.step, t.loss, color=BLUE, lw=0.35, alpha=0.35, label="loss per optimizer step")
    ax.plot(t.step, t.loss.rolling(100, min_periods=1).mean(), color=BLUE, lw=1.6, label="100-step running mean")
    ax.set_xlabel("optimizer step (batch 1 × gradient accumulation 4)")
    ax.set_ylabel("MSE of the predicted noise")
    ax.grid(color="#e6e6e6", lw=0.6); ax.legend(fontsize=6, frameon=False)
    ax.set_ylim(0, 0.45)
    fig.tight_layout()
    save(fig, "fig13_lora_loss.png",
         "Training loss of the MMIS LoRA on SD v1.5 (rank 8, alpha 8, AdamW 8-bit, LR 1e-4 cosine, 3,000 steps × "
         "gradient accumulation 4 at 512 px, fp16, 7,028 images; 69 min on the RTX 5060 Laptop, peak 2.89 GB VRAM). "
         f"Mean loss of the first / last 100 steps: {t.loss.head(100).mean():.3f} / {t.loss.tail(100).mean():.3f}. "
         "Source: results/tables/lora_mmis_loss.csv.")


# ------------------------------------------------------------------------------------------------------------------
def fig_preprocessing(device) -> None:
    """Before / after examples of every preprocessing / analysis technique on real images."""
    from src import analysis as an
    from src import evaluate as ev
    from src import memory as mem
    from src import preprocessing as pp
    train = pd.read_csv(ROOT / "data/mmis/train.csv")
    src_img = pp.load_rgb(ROOT / "data/mmis" / train.path.iloc[10])
    nyu = ev.load_nyu_index(ROOT / "data/nyu/test")
    clean = pp.load_rgb(nyu.rgb_path.iloc[120])
    noisy = ev.degrade(clean, "noise25", seed=120)
    seg_model, seg_proc = an.load_segmenter(device)
    masks = an.segment_room(seg_model, seg_proc, clean, device)
    mem.free(seg_model, seg_proc)
    near = cv2.resize(src_img, (512, 512), interpolation=cv2.INTER_NEAREST)
    usm = pp.preprocess_for_training(src_img)
    items = [(near, "MMIS 256 px, nearest ×2"), (usm, "bicubic ×2 + unsharp mask\n(LoRA training input)"),
             (noisy, f"NYU + noise σ=25\nPSNR {pp.psnr(noisy, clean):.1f} dB"),
             (pp.preprocess_gated(noisy), f"noise-gated Gaussian σ=1\nPSNR {pp.psnr(pp.preprocess_gated(noisy), clean):.1f} dB"),
             (pp.denoise(noisy), f"adaptive bilateral\nPSNR {pp.psnr(pp.denoise(noisy), clean):.1f} dB"),
             (pp.clahe_lab(clean), "CLAHE on L of LAB\n(clip 2, 8×8 tiles)"),
             (an.overlay_edges(clean, an.canny_edges(clean)), "Canny edges\n(σ 1.4, median thresholds)"),
             (an.overlay_masks(clean, masks), "SegFormer + opening/closing\n(wall / floor / ceiling / furniture)")]
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.3))
    for ax, (im, t) in zip(axes.ravel(), items):
        ax.imshow(im); ax.set_title(t, fontsize=6.3, weight="normal"); ax.axis("off")
    fig.tight_layout(pad=0.3, h_pad=1.6)
    save(fig, "fig14_preprocessing_examples.png",
         "Image-processing steps, before/after. Top: LoRA training input (256 px MMIS image upsampled bicubically to "
         "512 px and sharpened by an unsharp mask, σ 1.0, amount 0.5); an NYU test image with synthetic Gaussian noise "
         "σ = 25, after the pipeline's noise-gated Gaussian filter, and after the adaptive bilateral filter. Bottom: "
         "CLAHE (evaluated and dropped), Canny edges, and SegFormer-B2 room masks cleaned by morphological opening and "
         "closing (7 px ellipse).")


def fig_base_vs_lora(device) -> None:
    """SD 1.5 base vs + our LoRA, same prompt and seed (generated live)."""
    from src import generate_2d as g2
    from src import memory as mem
    prompts = [("a coastal style bedroom", 22), ("a rustic style kitchen", 33), ("an art deco style bathroom", 55),
               ("a mediterranean style living room", 66)]
    rows = {}
    for name, lora in [("SD v1.5 (base)", None), ("SD v1.5 + our MMIS LoRA", g2.DEFAULT_LORA)]:
        pipe = g2.load_pipeline(lora, device)
        rows[name] = [g2.generate(pipe, p, s) for p, s in prompts]
        mem.free(pipe); del pipe
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.75))
    for r, (name, ims) in enumerate(rows.items()):
        for c, im in enumerate(ims):
            ax = axes[r, c]; ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(prompts[c][0].replace(' style ', ' style' + chr(10)), fontsize=6.3, weight="normal")
            if c == 0:
                ax.set_ylabel(name, fontsize=6.8)
    fig.tight_layout(pad=0.3)
    save(fig, "fig15_base_vs_lora.png",
         "Stable Diffusion v1.5 without (top) and with (bottom) our MMIS LoRA, same prompt and seed per column (DDIM "
         "30 steps, CFG 7.5, 512×512, seeds 22/33/55/66).")


def fig_depth_qualitative(device) -> None:
    """Depth Anything vs MiDaS on three NYU test images (aligned like the evaluation)."""
    from src import depth as dp
    from src import evaluate as ev
    from src import memory as mem
    from src.preprocessing import load_rgb
    nyu = ev.load_nyu_index(ROOT / "data/nyu/test")
    pick = nyu.iloc[[40, 230, 520]]
    preds = {}
    for name in ["depth_anything", "midas"]:
        model, proc = dp.load_depth_model(name, device)
        for _, r in pick.iterrows():
            img, gt = load_rgb(r.rgb_path), np.load(r.depth_path)
            mask = ev.nyu_valid_mask(gt)
            p = ev.align_scale_shift(dp.predict_disparity(model, proc, img, device), gt, mask)
            preds[(name, r["name"])] = (p, ev.depth_metrics(p, gt, mask)["abs_rel"])
        mem.free(model, proc); del model, proc
    fig, axes = plt.subplots(3, 4, figsize=(7.2, 4.9))
    for i, (_, r) in enumerate(pick.iterrows()):
        gt = np.load(r.depth_path); vmax = float(np.percentile(gt[gt > 0], 99))
        cells = [(load_rgb(r.rgb_path), f"NYU test {r['name']}", None), (gt, "ground truth (Kinect)", "magma_r")]
        for name, lab in [("depth_anything", "Depth Anything"), ("midas", "MiDaS")]:
            p, a = preds[(name, r["name"])]
            cells.append((p, f"{lab}, AbsRel {a:.3f}", "magma_r"))
        for j, (im, t, cm) in enumerate(cells):
            ax = axes[i, j]
            ax.imshow(im, cmap=cm, vmin=0 if cm else None, vmax=vmax if cm else None)
            ax.set_title(t, fontsize=6.3, weight="normal"); ax.axis("off")
    fig.tight_layout(pad=0.3, h_pad=1.4)
    save(fig, "fig16_depth_qualitative.png",
         "Depth Anything (ViT-B) vs. MiDaS (DPT-Hybrid) on three NYU Depth V2 test images; predictions aligned to the "
         "ground truth by a least-squares scale and shift in disparity space (as in the evaluation), same colour scale "
         "per row (dark = far). Per-image AbsRel in the titles.")


def write_captions() -> None:
    """paper_assets/CAPTIONS.md with one caption per figure."""
    lines = ["# Paper figures - captions", "",
             "All PNGs are 300 dpi and < 2 MB. Built by `python scripts/make_paper_assets.py` from `results/tables/` "
             "(numbers) and the shipped v6 demo outputs (`outputs/v6_demo`, `outputs/v6_review`); fig14-fig16 run the "
             "models live on a few images.", ""]
    for name, cap in sorted(CAPTIONS):
        lines += [f"## {name}", "", cap, ""]
    (OUT / "CAPTIONS.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    """Command-line entry point. Build every paper figure and the captions file."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-gpu", action="store_true", help="skip the three figures that run models")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    fig_pipeline()
    fig_examples()
    fig_metric_charts()
    fig_loss()
    if not a.no_gpu:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        fig_preprocessing(device)
        fig_base_vs_lora(device)
        fig_depth_qualitative(device)
    write_captions()


if __name__ == "__main__":
    main()
