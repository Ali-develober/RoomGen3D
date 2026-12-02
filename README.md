# RoomGen3D: Text-Driven 2D & 3D Interior Design Generation with Image-Processing Enhancement

**Course:** ARTI 403 – Image Processing | Imam Abdulrahman Bin Faisal University
**Team Leader:** Ali Jafar Altaweel (2240006456) | **Team:** Danyal Salman Alhashem (2240002713), Mohammed Moayed Alqurini (2240007325), Danial Adel Alsaeed (2240007144), Fadhel Abbas Al Asaad (2240002437), Hussain Aman AlHashem (2240006192)

---

## Final submission (December 2026)

- **Source-code notebook:** [`RoomGen3D_Final.ipynb`](RoomGen3D_Final.ipynb) — the whole pipeline in order (environment → datasets → preprocessing → SD + LoRA → layout / assets → panorama → depth / 3D → floor plan → evaluation → visualisations → optional Gradio demo), executed with outputs saved. Everything runs live except three heavy parts that are loaded from disk and labelled as such: the v6 360° room (needs ≥ 7 GB free RAM for SDXL), the LoRA training (70 min) and the full evaluations (hours).
- **Paper handoff:** [`PAPER_HANDOFF.md`](PAPER_HANDOFF.md) (every number with its source; `NOT MEASURED` where applicable) and `paper_assets/` (16 figures at 300 dpi + `CAPTIONS.md`, built by `scripts/make_paper_assets.py`); both zipped in `paper_handoff.zip` (not in git).
- **Pipeline frozen** at git tag `v6-final`; the submission is tagged `submission`. The submission changes no pipeline logic: docstrings and comments, pinned `requirements.txt`, the notebook, the paper figures, and `archive/` for files outside the pipeline.
- **Run:** `python -m venv .venv`, `.venv\Scripts\python.exe -m pip install -r requirements.txt`, then open the notebook from the repository root, or start the demo with `.venv\Scripts\python.exe app\app.py`.

---

## 1. Idea

The user types a description of the room design they want (e.g., *"modern minimalist bedroom with wooden floor and warm lighting"*). The system:

1. Generates a photorealistic **2D design** of the room.
2. Enhances and analyzes the image using **classical image-processing techniques**.
3. Converts it into a **3D model** (point cloud and mesh) that the user can rotate and explore.

**Input:** text prompt → **Output:** 2D image + interactive 3D room model.

---

## 2. Problem

- Visualizing an interior design idea usually requires a designer, 3D software skills, or expensive tools.
- Existing text-to-image tools produce only flat 2D images with no spatial or depth understanding.
- Single-image 3D reconstruction is sensitive to image quality (noise, poor lighting, blur), which degrades depth estimation.

**Goal:** an accessible pipeline that turns a text description into a 2D design and a 3D room, with image processing used to improve quality at every stage.

---

## 3. Pipeline

```
Text Prompt
   │
   ▼
[1] 2D Generation ───── Stable Diffusion v1.5 + custom-trained LoRA (MMIS)
   │
   ▼
[2] Preprocessing ───── Noise-gated denoising (CLAHE / sharpening evaluated and dropped, see section 8)
   │
   ▼
[3] Image Analysis ──── Canny edges · Room segmentation (walls / floor / furniture)
   │
   ▼
[4] Depth Estimation ── Depth Anything V2 Metric Indoor (Depth Anything and MiDaS compared on NYU)
   │
   ▼
[5] Depth Post-processing ── Bilateral / median filtering · edge-aware refinement · hole filling
   │
   ▼
[6] 3D Reconstruction ─ Depth → Point Cloud (Open3D) → Textured mesh with filled occlusions + room planes
   │
   ▼
[7] Floor Plan ──────── Gravity alignment (floor plane) → top-down projection → walls (morphology + RANSAC
   │                    lines + Manhattan snap) · furniture footprints · doors/windows · dimensions (PNG/SVG)
   ▼
[8] Interface ───────── Gradio: 2D image + floor plan + interactive 3D viewer + downloads (.png/.svg/.ply/.glb)
```

This is the **Quick mode** (one perspective image: a 3D relief of what the camera saw). Version 2 (PLAN_V2.md) adds two modes that build the **whole room**:

```
360° Room mode                                         Layout-first mode
──────────────                                         ─────────────────
Text prompt                                            Text prompt (room type + style) + seed
   │                                                      │
[1] 360° panorama: SD 2.1 panorama model,              [1] Parametric layout: room size, furniture boxes by
    circular padding (seamless wrap), 1024×512              placement rules → dimensioned floor plan (exact)
   │                                                      │
[2] Real-ESRGAN ×2 (wrap-padded tiles) → 2048×1024     [2] Layout rendered from the room centre →
   │                                                        equirectangular depth + semantic labels
[3] Depth: DAP + roll-and-blend wrap fix                  │
    (metric distance map)                              [3] SD 1.5 + ControlNet depth + 360° LoRA,
   │                                                        circular padding → panorama that follows the layout
[4] Segmentation: SegFormer on 14 perspective views,      │
    labels projected back                              [4] Real-ESRGAN ×2
   │                                                      │
[5] Full-room mesh: gravity alignment, wrap-around     [5] Mesh on the EXACT layout geometry (same mesh code),
    grid + pole caps, depth cuts, disocclusion band,        dollhouse; floor plan = the layout
    room box; dollhouse variant
   │
[6] 360° floor plan: closed room, walls, doors,
    windows, furniture, area
   │
[7] App: panorama + plan + inside / dollhouse viewers
```

Version 3 (PLAN_V3.md) makes the 360° room a **clean box room with solid furniture and an architect's plan** (the v2 360° pipeline stays selectable for comparison):

```
360° Room mode, v3 (default)
────────────────────────────
Text prompt
   │
[1] 1–4 candidate panoramas (SD 2.1 panorama model, one-room prompt) → DAP depth + SegFormer
    → boxiness score (wall fit, enclosed share, measured sides) → the most box-like one is kept
   │
[2] Instances: Mask2Former panoptic on 13 perspective views, merged across views (union-find);
    walls / floor / ceiling from SegFormer, furniture from the panoptic instances
   │
[3] Room box: dominant wall directions (normal histogram mod 90°), per-side wall = farthest strong
    density peak (detected) or floor extent (inferred); exact textured planes, openings flattened
    onto the walls, hidden texels inpainted in texture space (Navier–Stokes)
   │
[4] Furniture solids: cleaned + trimmed instance points → wall-aligned footprint → class size priors
    (clamp / reject) → back to the wall → overlaps merged / shrunk → extruded, textured box
   │
[5] Floor plan: axis-aligned, solid / hatched walls, doors with swings, windows, furniture symbols,
    collision-free labels, dimensions, scale bar, area → PNG / SVG / DXF
   │
[6] Viewers: inside (shell + observed surfaces, no cracks), dollhouse (single-sided: near walls
    disappear, solids), top view next to the plan
```

---

## 4. Image-Processing Techniques (Course Concepts)

| Stage | Technique | Purpose |
|---|---|---|
| Training data cleaning | Laplacian variance | Detect and remove blurry images |
| Training data cleaning | Histogram analysis | Remove over/under-exposed images |
| Preprocessing | Resize, normalization | Standardize inputs to model resolution |
| Preprocessing | Gaussian / bilateral filtering | Remove noise while preserving edges |
| Preprocessing | CLAHE (contrast-limited histogram equalization) | Fix uneven indoor lighting |
| Preprocessing | Unsharp masking | Sharpen fine details before depth estimation |
| Analysis | Canny edge detection | Detect wall and furniture boundaries |
| Analysis | Segmentation (thresholding / morphology + pretrained segmenter) | Separate walls, floor, and furniture |
| Depth refinement | Median / bilateral filtering on depth map | Remove depth noise and spikes |
| Depth refinement | Edge-aware refinement using Canny map | Keep sharp object boundaries in 3D |
| Depth refinement | Morphological operations | Fill holes in the depth map |
| 3D | Back-projection with pinhole camera model | Convert pixels + depth into 3D points |
| Floor plan | Orthographic projection to an occupancy grid, morphological closing / opening | Top-down wall and floor maps |
| Floor plan | RANSAC line fitting, Manhattan snapping, collinear merging | Straight walls from noisy wall points |
| Floor plan | Connected components + minimum-area rectangles | Furniture instances and footprints |

---

## 5. Datasets

| Dataset | Use | Notes |
|---|---|---|
| **MMIS** (Kassab et al., 2024) | Train the LoRA for 2D generation | ~160K interior images (256×256), 5 room types, ~35 styles. https://github.com/AhmedMahmoudMostafa/MMIS (accessed Oct. 15, 2026) |
| **NYU Depth V2** | Evaluate depth estimation and preprocessing effect | Indoor RGB images with ground-truth depth. https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html |

We use a **subset of MMIS** (e.g., 5–10K images after cleaning) to fit local GPU resources (RTX 5060, 8 GB VRAM).

---

## 6. Models

| Component | Model | Role |
|---|---|---|
| Text-to-image | Stable Diffusion v1.5 | Base generator |
| 360° panorama | SD 2.1-base panorama fine-tune (SD-T2I-360PanoImage); compared with SD v1.5 + 360 LoRA | Equirectangular room |
| Super-resolution | Real-ESRGAN ×2 | Panorama to 2048×1024 |
| Panoramic depth | DAP (Depth Any Panoramas) + our wrap fix; compared with our multi-view Depth Anything alignment | Metric 360° distance map |
| Domain adaptation | LoRA (trained by us on MMIS) | Specialize generation for interiors |
| Depth estimation | Depth Anything (best on NYU), MiDaS (baseline), Depth Anything V2 Metric Indoor (3D stage) | Monocular depth from a single image |
| Segmentation | SegFormer-B2 (ADE20K) | Room-element masks |
| 3D | Open3D + own textured grid mesh | Point cloud cleaning, RANSAC planes, Poisson (comparison); textured mesh |

---

## 7. Training Plan (LoRA)

1. Clean the MMIS subset with Laplacian blur detection and exposure filtering.
2. Preprocess: upsample 256×256 → 512×512 (bicubic), normalize, apply CLAHE.
3. Build captions from MMIS labels (room type + style).
4. Train LoRA on SD v1.5 (Diffusers + PEFT) locally on RTX 5060 (8 GB VRAM).
   - Rank: 4–16 | LR: 1e-4 | Steps: ~2–5K | fp16 | gradient checkpointing | 8-bit Adam | batch 1 + gradient accumulation.
5. Save checkpoints; select the best by validation FID / CLIP Score.

**Done:** rank 8, alpha 8, LR 1e-4 cosine, 3,000 steps × grad-accum 4, 512 px, fp16, on 7,028 cleaned MMIS images. CLAHE was not applied to training images; the preprocessing was bicubic upsampling plus a light unsharp mask (`src/preprocessing.py`). Peak VRAM was 2.9 GB, and training took about 70 min on the RTX 5060. **Selected checkpoint: step 3000** (see section 8, Results (2D)).

---

## 8. Evaluation

### 2D Generation
| Metric | Measures |
|---|---|
| FID | Realism vs. real MMIS images |
| CLIP Score | How well the image matches the text prompt |

Comparison: **Vanilla SD v1.5 vs. SD v1.5 + our LoRA**.

#### Results (2D)
Protocol: 500 held-out MMIS captions (never used in training, 9–10 per style×room cell), one image per caption per model, same seed per caption across models, DDIM 30 steps, CFG 7.5, 512×512. FID and KID use Inception-v3 features against the 500 real held-out images, with generated images downscaled to 256×256 to match MMIS. KID is mean ± std over 100 random subsets of 100. CLIP Score uses ViT-L/14 and is reported as mean ± std per image. Code: `src/evaluate.py`, `scripts/eval_2d.py`.

| Model | FID ↓ | KID ×10³ ↓ | CLIP Score ↑ |
|---|---|---|---|
| SD v1.5 (base) | 64.5 | 19.1 ± 2.4 | **27.9 ± 1.9** |
| + LoRA step 1000 | 55.0 | 11.4 ± 2.2 | 26.8 ± 2.1 |
| + LoRA step 2000 | 54.9 | 10.5 ± 2.2 | 27.0 ± 2.1 |
| + LoRA step 3000 | **54.6** | **10.2 ± 2.1** | 27.0 ± 2.2 |
| *Real held-out MMIS images* | – | – | *22.8 ± 3.1* |

**Chosen checkpoint: `checkpoints/lora_mmis/step_03000`** (lowest FID and KID; rule: mean FID/KID rank, CLIP as tiebreaker).

- The LoRA makes generations much closer to real MMIS interiors: FID drops by 15% (64.5 → 54.6) and KID roughly halves (19.1 → 10.2). That gap is about four times the KID std.
- The three checkpoints are nearly tied. Their KID differences (11.4 / 10.5 / 10.2) are smaller than one std. Most of the gain comes in the first 1,000 steps, and later steps add a little.
- CLIP Score falls by about 1 point (27.9 → 27.0, about half a per-image std). The real MMIS images themselves score only 22.8 on the same captions, so moving toward the MMIS look costs some text alignment as CLIP measures it. This is a trade-off rather than a failure, but objective 1 is only met for FID/KID.
- Figures: `results/figures/eval_2d_metrics.png` (metrics) and `results/figures/eval_2d_qualitative.png` (6 captions × real + 4 models). Tables: `results/tables/eval_2d.csv` and `eval_2d_clip_per_image.csv`.

### Depth / 3D
| Metric | Measures |
|---|---|
| AbsRel | Mean relative depth error |
| RMSE | Absolute depth error |
| δ < 1.25 | % of pixels with accurate depth |
| Edge AbsRel / Edge RMSE | The same errors, only on pixels near a ground-truth depth edge (object boundaries) |
| Flying pixels | % of back-projected 3D points hanging between a foreground and a background surface |

Comparison: **MiDaS vs. Depth Anything** on NYU Depth V2.

#### Results (Depth)
Protocol: all 654 NYU Depth V2 test images at 480×640. Both models predict relative inverse depth, so each prediction is aligned to the ground truth with a least-squares scale and shift in disparity space, then scored inside the Eigen crop on pixels with valid depth up to 10 m. Metrics are computed per image and averaged. Nothing was tuned on the test set: every filter parameter and metric threshold was fixed before the full run. Code: `src/depth.py`, `src/evaluate.py`, `scripts/eval_depth.py`.

**Models (clean images, raw input)**

| Model | AbsRel ↓ | RMSE (m) ↓ | δ<1.25 ↑ | Edge AbsRel ↓ | Edge RMSE ↓ | Flying px % ↓ |
|---|---|---|---|---|---|---|
| MiDaS (DPT-Hybrid) | 0.0975 | 0.418 | 0.904 | 0.142 | 0.570 | 0.58 |
| Depth Anything (ViT-B) | **0.0546** | **0.273** | **0.965** | **0.102** | **0.436** | 0.67 |
| Depth Anything V2 Metric Indoor (ViT-B), aligned the same way | 0.0660 | 0.315 | 0.951 | 0.115 | 0.494 | 0.80 |

Depth Anything has 44% lower AbsRel than MiDaS and is the model used for all NYU experiments below. The 3D stage uses the metric variant, for the reason given under "3D Reconstruction".

### Key Experiment: Effect of Image Processing (Ablation)
Depth estimation on the clean NYU Depth V2 test images under each condition. Denoising and CLAHE are each applied on their own; "full" is denoise → CLAHE → unsharp mask.

| Condition | Depth Anything AbsRel | RMSE | δ<1.25 | MiDaS AbsRel | RMSE | δ<1.25 |
|---|---|---|---|---|---|---|
| Raw images | **0.0546** | 0.273 | 0.965 | **0.0975** | **0.418** | **0.904** |
| + Denoising | 0.0547 | **0.271** | 0.965 | 0.1027 | 0.437 | 0.896 |
| + CLAHE | 0.0553 | 0.274 | 0.964 | 0.0975 | 0.423 | 0.903 |
| + Full preprocessing | 0.0563 | 0.280 | 0.962 | 0.1000 | 0.428 | 0.898 |
| + Full preprocessing + depth refinement | 0.0566 | 0.280 | 0.962 | 0.1001 | 0.428 | 0.898 |

**On clean images preprocessing does not reduce depth error.** Every step is neutral or slightly worse than the raw image for both models (full preprocessing: +3% AbsRel for both).

#### Robustness
Each image is degraded synthetically at a moderate and a severe level, then the same ablation is run. AbsRel (lower is better); bold = best in the row.

| Model | Degradation | Raw | + Denoise | + CLAHE | + Full (plain) | + Full (noise-aware) | + Full (plain) + refine |
|---|---|---|---|---|---|---|---|
| Depth Anything | Clean | **0.0546** | 0.0547 | 0.0553 | 0.0563 | 0.0563 | 0.0566 |
| | Gaussian noise σ=15 | **0.0580** | 0.0580 | 0.0602 | 0.0602 | 0.0607 | 0.0605 |
| | Gaussian noise σ=25 | 0.0616 | **0.0600** | 0.0670 | 0.0637 | 0.0647 | 0.0640 |
| | Gaussian noise σ=50 | 0.0786 | **0.0675** | 0.0977 | 0.0835 | 0.0832 | 0.0837 |
| | Motion blur 15 px | **0.0636** | 0.0637 | 0.0665 | 0.0678 | 0.0678 | 0.0682 |
| | Motion blur 25 px | **0.0754** | 0.0763 | 0.0810 | 0.0829 | 0.0829 | 0.0832 |
| | Low light (γ 2.2 + noise 10) | **0.0618** | 0.0621 | 0.0639 | 0.0653 | 0.0661 | 0.0656 |
| | Low light (γ 3.0 + noise 20) | 0.0789 | **0.0775** | 0.0855 | 0.0843 | 0.0894 | 0.0845 |
| MiDaS | Clean | **0.0975** | 0.1027 | 0.0975 | 0.1000 | 0.1000 | 0.1001 |
| | Gaussian noise σ=15 | **0.1008** | 0.1074 | 0.1056 | 0.1045 | 0.1125 | 0.1045 |
| | Gaussian noise σ=25 | **0.1066** | 0.1095 | 0.1139 | 0.1116 | 0.1185 | 0.1115 |
| | Gaussian noise σ=50 | 0.1205 | **0.1169** | 0.1323 | 0.1289 | 0.1332 | 0.1288 |
| | Motion blur 15 px | 0.1252 | 0.1285 | **0.1207** | 0.1218 | 0.1218 | 0.1220 |
| | Motion blur 25 px | 0.1433 | 0.1473 | **0.1428** | 0.1433 | 0.1433 | 0.1434 |
| | Low light (γ 2.2 + noise 10) | **0.1096** | 0.1171 | 0.1118 | 0.1116 | 0.1183 | 0.1116 |
| | Low light (γ 3.0 + noise 20) | **0.1314** | 0.1381 | 0.1358 | 0.1411 | 0.1498 | 0.1410 |

- **The full pipeline does not improve robustness.** It is worse than the raw degraded image in 12 of the 14 degraded cases and equal in one (MiDaS, 25 px blur). The only gain is MiDaS under 15 px motion blur (0.1252 → 0.1218, 12% of the damage recovered).
- **Denoising alone helps when the noise is strong.** For Depth Anything it recovers 24% of the damage at σ=25 and 46% at σ=50 (0.0786 → 0.0675), and 6% in severe low light. For MiDaS it helps only at σ=50 (16%).
- **CLAHE alone hurts on noisy input** (Depth Anything σ=50: 0.0786 → 0.0977) because it amplifies the noise. It gives MiDaS a small gain under motion blur (16% at 15 px).
- **Both models are already robust.** Moderate degradations cost Depth Anything only 6–17% AbsRel, so there is little damage for classical filters to win back; these networks were trained on large, varied data.
- Recovery % = (error on degraded raw − error after the step) / (error on degraded raw − error on clean raw). All values are in `results/tables/depth_robustness.csv`.

**Default full pipeline: plain three steps (`noise_aware=False`).** A noise-aware variant (denoise again after CLAHE and skip sharpening when the input is noisy) was also evaluated. The two are identical on clean and blurred images. On noisy and dark images the plain version is better for MiDaS in all five cases (AbsRel lower by 0.004–0.009, five to ten standard errors in a per-image paired comparison) and for Depth Anything in severe low light (0.0843 vs. 0.0894). For Depth Anything under Gaussian noise the two are within 0.001 of each other. The noise-aware variant is never clearly better, so the simpler pipeline is the default. Neither variant beats the raw image.

#### Noise-gated preprocessing
The results above show that denoising only pays off when the image is really noisy, and that CLAHE and sharpening never help depth. `preprocess_gated` (`src/preprocessing.py`) therefore estimates the noise σ of the image and denoises only if it is above a threshold; otherwise the image is passed through unchanged. No CLAHE, no sharpening.

**Selection on the NYU train split (795 images, never the test split).** For both models and all 8 degradations, the raw, Gaussian-denoised and adaptive-bilateral-denoised images were scored; every threshold was then scored from those per-image numbers. Rule, fixed before the run: lowest mean relative AbsRel change against the raw image, averaged equally over the 2 models × 8 degradations; ties go to the higher threshold. 30 configurations (2 denoisers × 15 thresholds).

| Rank | Denoiser | Threshold (noise σ) | Mean AbsRel change vs. raw | Depth Anything | MiDaS | Worst cell | Images denoised |
|---|---|---|---|---|---|---|---|
| **1** | **Gaussian (σ=1)** | **15** | **−1.63%** | −2.91% | −0.34% | +0.40% | 33% |
| 2 | Gaussian | 12 | −1.62% | −3.35% | +0.12% | +3.04% | 50% |
| 3 | Gaussian | 10 | −1.61% | −3.35% | +0.12% | +3.05% | 50% |
| 4 | Gaussian | 20 | −1.49% | −2.59% | −0.39% | 0.00% | 25% |
| 14 | Adaptive bilateral (its best) | 30 | −0.93% | −1.60% | −0.26% | 0.00% | 13% |
| 19 | Gaussian | 0 (always denoise) | −0.45% | −3.52% | +2.63% | +6.42% | 100% |
| 30 | Adaptive bilateral | 0 (always denoise) | +1.14% | −2.23% | +4.51% | +10.13% | 100% |

**Selected: Gaussian denoising when the estimated noise σ is above 15.** The top three are within 0.02 points of each other, so the exact threshold between 10 and 15 matters little. The Gaussian filter beats the adaptive bilateral filter at every threshold even though the bilateral filter has the better PSNR at σ=15 and σ=25: for depth, removing the noise completely matters more than keeping edges sharp. Tables: `results/tables/depth_gated_selection.csv`, `depth_gated_selection_cells.csv`, `depth_gated_selected.csv`.

**Evaluation on the 654 test images (run once with the selected config).** AbsRel, raw → gated; recovery = share of the damage won back.

| Degradation | Images denoised | Depth Anything | Recovery | MiDaS | Recovery |
|---|---|---|---|---|---|
| Clean | 0% | 0.0546 → 0.0546 | – | 0.0975 → 0.0975 | – |
| Gaussian noise σ=15 | 0% | 0.0580 → 0.0580 | 0% | 0.1008 → 0.1008 | 0% |
| Gaussian noise σ=25 | 100% | 0.0616 → **0.0582** | 49% | 0.1066 → **0.1054** | 14% |
| Gaussian noise σ=50 | 100% | 0.0786 → **0.0643** | 59% | 0.1205 → **0.1167** | 16% |
| Motion blur 15 px | 0% | 0.0636 → 0.0636 | 0% | 0.1252 → 0.1252 | 0% |
| Motion blur 25 px | 0% | 0.0754 → 0.0754 | 0% | 0.1433 → 0.1433 | 0% |
| Low light (γ 2.2 + noise 10) | 0% | 0.0618 → 0.0618 | 0% | 0.1096 → 0.1096 | 0% |
| Low light (γ 3.0 + noise 20) | 59% | 0.0789 → **0.0774** | 6% | 0.1314 → 0.1324 | −3% |

- **The gated pipeline never hurts where it does nothing:** clean, lightly noisy, blurred and moderately dark images pass through unchanged (5 of 8 conditions), so the losses of the full pipeline on those cases are gone.
- **It helps under strong Gaussian noise.** Depth Anything recovers 49% of the AbsRel damage at σ=25 and 59% at σ=50 (RMSE 0.350 → 0.303 m, δ<1.25 0.933 → 0.954); per image, AbsRel improves on 71% and 83% of the images. MiDaS gains less (14% and 16%).
- **Severe low light is mixed:** a small gain for Depth Anything (6%), a small loss for MiDaS (−3%, about two standard errors).
- **It does not address blur or moderate low light,** and it does not improve clean images. Averaged over the 8 conditions the AbsRel change is −3.2% for Depth Anything and −0.4% for MiDaS, close to the train-split estimates (−2.9% and −0.3%), so the selection did not overfit.
- **Depth refinement** on top of the gated input behaves as before: flying pixels drop by roughly a third (Depth Anything, σ=25: 0.61% → 0.39%), AbsRel changes by less than 0.001.
- Tables: `results/tables/depth_gated_test.csv`, `depth_gated_per_image.csv`. Figures: `results/figures/depth_gated_selection.png`, `depth_gated_test.png`. Code: `scripts/eval_gated.py`.

#### Denoising quality
PSNR and SSIM against the clean image, mean over the 654 images. "Adaptive bilateral" sets the colour sigma to three times the estimated noise level and is what the pipeline uses.

| Noise σ | Method | PSNR (dB) ↑ | SSIM ↑ |
|---|---|---|---|
| 15 | Noisy input | 25.1 | 0.596 |
| | Gaussian (σ=1) | 28.9 | **0.897** |
| | Bilateral, fixed | 32.2 | 0.881 |
| | Bilateral, adaptive | **32.4** | 0.887 |
| 25 | Noisy input | 20.9 | 0.405 |
| | Gaussian (σ=1) | 27.2 | **0.821** |
| | Bilateral, fixed | 25.4 | 0.622 |
| | Bilateral, adaptive | **28.9** | 0.791 |
| 50 | Noisy input | 15.3 | 0.211 |
| | Gaussian (σ=1) | **23.2** | **0.634** |
| | Bilateral, fixed | 16.5 | 0.247 |
| | Bilateral, adaptive | 21.3 | 0.443 |

The adaptive bilateral filter gives the best PSNR at σ=15 and σ=25 (+7.3 and +8.0 dB). The plain Gaussian filter has the best SSIM at every level and also the best PSNR at σ=50, where the bilateral filter leaves visible residual noise. A fixed bilateral filter stops working once the noise exceeds its colour sigma. Table: `results/tables/depth_denoise_quality.csv`.

#### Depth refinement and boundary metrics
Refinement = median + bilateral filtering of the depth map, edge-aware smoothing guided by the Canny map, and morphological hole filling. Depth Anything, before → after refinement:

| Input | Degradation | Flying px % | Edge AbsRel | AbsRel |
|---|---|---|---|---|
| Raw | Clean | 0.67 → 0.43 | 0.1020 → 0.1038 | 0.0546 → 0.0550 |
| Full (plain) | Clean | 0.68 → 0.44 | 0.1026 → 0.1037 | 0.0563 → 0.0566 |
| Full (plain) | Gaussian noise σ=25 | 0.58 → 0.37 | 0.1123 → 0.1134 | 0.0637 → 0.0640 |
| Full (plain) | Low light (γ 2.2 + noise 10) | 0.54 → 0.35 | 0.1145 → 0.1154 | 0.0653 → 0.0656 |

- **Refinement removes roughly a third of the flying pixels** for both models in every condition (MiDaS clean, raw: 0.58 → 0.38).
- **It does not improve accuracy.** Edge AbsRel and global AbsRel change by about 0.001 or less, slightly worse for Depth Anything and mixed for MiDaS. Its value is a cleaner point cloud, not a lower depth error.
- **Caveat, flying pixels:** the measure counts points whose neighbours on both sides are more than 5% of the depth away. A blurred prediction spreads a depth step over many pixels and falls under that threshold, so the ratio also drops when the depth map is simply smoother (Depth Anything under 25 px motion blur: 0.19% with a higher error). It must be read together with Edge AbsRel.
- **Caveat, Kinect edges:** the NYU ground truth is in-painted and imprecise near object boundaries, so the edge mask and the edge errors are approximate.
- Table: `results/tables/depth_refinement_boundary.csv`. Per-image values: `results/tables/depth_per_image.csv`.

Figures: `results/figures/depth_ablation.png`, `depth_robustness_depth_anything.png`, `depth_robustness_midas.png` (metrics); `depth_preprocessing_steps.png`, `depth_refinement_steps.png`, `depth_qualitative.png`, `analysis_edges_segmentation.png` (before/after examples).

### 3D Reconstruction
Code: `src/reconstruct_3d.py`, `src/pipeline.py`, `scripts/run_pipeline.py`, `scripts/compare_depth_3d.py`.

**Camera model.** A generated image has no real camera, so one is assumed: a pinhole camera with a **60° horizontal field of view** and the principal point at the image centre (focal length 443 px at 512×512). A pixel (u, v) with depth Z is back-projected to X = (u − cx)·Z/f, Y = (v − cy)·Z/f. A wrong FOV stretches or squeezes the room along the viewing direction.

**Steps.** Metric depth → depth refinement (on inverse depth) → back-projection → (a) coloured point cloud with flying-pixel and statistical outlier removal (Open3D, 20 neighbours, 2 std), exported as `.ply`; (b) textured mesh, exported as `.glb` and `.obj`.

**Mesh: textured grid with filled occlusions** (`src/textured_mesh.py`). The first version used Poisson surface reconstruction of the point cloud. It gave blurry colours (one colour per vertex), rounded edges and holes, so the mesh is now built directly on the pixel grid in three layers that share one texture atlas:

1. **Observed surface.** One vertex every 2 pixels, two triangles per quad, the generated image as UV texture at full resolution. Blurred depth edges are first turned into steps by a morphological toggle mapping (each pixel in a transition zone snaps to the local erosion or dilation, whichever is closer), and the foreground is grown by 2 px so that object-coloured boundary pixels stay on the object. Triangles are cut where the depth step between neighbouring vertices is above 8%, or above 4.5% with a Canny edge next to it.
2. **Disocclusion band.** Behind every cut, the background is continued 24 px under the foreground object: the strip is built by geodesic dilation, its depth is grown in from the background side, and its colour comes from `cv2.inpaint` (Telea) with the mask dilated by 11 px so that no foreground-coloured pixel is used as a source.
3. **Room planes.** RANSAC planes are fitted to the floor, ceiling and wall masks (up to three walls). Each pixel ray is intersected with the accepted planes and the nearest crossing is the room surface, which extends every plane to the edge of the view frustum and clips the planes against each other. Where that surface is hidden behind furniture it is added to the mesh, coloured by inpainting from the visible part of the same plane and fading to that plane's median colour far from it. A plane is skipped if too few mask points lie on it, if it is not roughly horizontal (floor, ceiling) or vertical (wall), or if more than 15% of the image shows geometry behind it. In the six demo rooms 17 of 25 fitted planes were accepted.

The `.glb` uses an unlit material, so a viewer shows the image colours unchanged. Poisson reconstruction (`reconstruct_3d.poisson_mesh`) is kept as the comparison method.

**Old vs. new mesh** on the six demo rooms (`scripts/compare_mesh.py`), each rendered from the original camera and with the camera turned ±25° around the scene. "Empty" is the share of the rendered picture where there is no surface:

| Method | Time (s) | Triangles | Empty, camera view | Empty, −25° | Empty, +25° |
|---|---|---|---|---|---|
| Poisson (old) | 9.3 | 200,000 | 3.1% | 24.0% | 18.7% |
| Textured grid, cuts only | 0.03 | 128,000 | 0.2% | 25.6% | 21.0% |
| Textured grid + inpainting + planes (new) | **0.7** | 193,000 | **0.0%** | **14.6%** | **13.0%** |

- **From the camera view the new mesh reproduces the image**, sharp and without holes; the Poisson mesh is blurred and 3% empty.
- **Turned by 25°, the empty share falls from 24% / 19% to 15% / 13%.** It is lower in all six rooms at −25° and in five of six at +25° (the bathroom, a flat wall, is unchanged). Most of what stays empty is the margin outside the original field of view, which a single image cannot fill.
- **It is about 12 times faster** (0.7 s vs. 9.3 s) and the `.glb` is 3.3–5.7 MB.
- **Where the new mesh still fails:**
  - Filled areas have no real texture. Large hidden regions get a flat plane colour (clearly visible as plain patches in the rustic kitchen).
  - Thin objects (chair legs, the chandelier, plant leaves) are torn into fragments when the view turns, because the depth map does not resolve them.
  - Surfaces seen at a grazing angle are stretched (the plants at the left edge of the mediterranean room).
  - The room planes assume a convex room with the camera inside; 8 of 25 planes were rejected, and those rooms are filled only by the 24 px band.
  - Beyond about ±30° the missing parts dominate, which is why the demo limits the orbit.
- Figures: `results/figures/mesh_old_vs_new.png` (all six rooms) and `results/figures/mesh_layers.png` (what each step adds). Table: `results/tables/mesh_old_vs_new.csv`.

**Depth model for the 3D stage: Depth Anything V2 Metric Indoor.** The relative Depth Anything model is the more accurate one on NYU after alignment, but alignment needs ground truth. On a generated image the unknown scale and shift have to be guessed (here: nearest point 1.5 m, farthest 6 m), and a wrong shift is not a uniform scaling: it bends the geometry. The metric model predicts metres directly. Both were compared on the six demo rooms (`results/figures/depth_relative_vs_metric_3d.png`, side and top views):

- **Visual:** with the relative model the far parts of the room are stretched into long streaks (the windows of the living room, the back wall of the bathroom); with the metric model the same rooms are compact and the bathroom wall is a straight line in the top view.
- **Room size:** the guessed range makes every room 1.4–6 m deep, a bathroom as well as a large living room. The metric model gives each room its own size (bathroom 2.0–3.1 m, living room 3.0–13.4 m).
- **Plane checks from the segmentation masks are not decisive.** The floor is slightly flatter with the metric model (RMS distance from the best plane 1.16% vs. 1.37% of the scene depth, better or equal in all 5 rooms with a visible floor). The floor–wall angle is closer to 90° for the relative model in 3 of 5 rooms and for the metric model in 2; the means (error 3.5° vs. 14.9°) are dominated by one room. Table: `results/tables/depth_3d_model_choice.csv`.

The choice rests on the visual comparison and on not having to guess a scale and shift. The price, measured on the 654 NYU test images (`scripts/eval_depth_metric.py`):

| Depth Anything V2 Metric Indoor (ViT-B) | AbsRel ↓ | RMSE (m) ↓ | δ<1.25 ↑ |
|---|---|---|---|
| Aligned (scale + shift, same protocol as the models table) | 0.0660 | 0.315 | 0.951 |
| As predicted, in metres, no alignment | 0.2195 | 0.660 | 0.664 |

After alignment it is a little less accurate than the relative model (0.0660 vs. 0.0546) and better than MiDaS. Without alignment its absolute scale is off by about 22% on NYU (it was trained on synthetic indoor scenes, not on NYU), so sizes read from the 3D model are approximate.

**End-to-end run** on six fixed prompts and seeds (not selected after looking at the results), RTX 5060 Laptop 8 GB, seconds per prompt:

| Prompt (seed) | 2D image | Analysis + depth | Point cloud | Mesh | Export | Total |
|---|---|---|---|---|---|---|
| a contemporary style living room (11) | 3.9 | 0.10 | 0.6 | 0.7 | 0.7 | 6.0 |
| a coastal style bedroom (22) | 3.7 | 0.10 | 0.2 | 0.7 | 0.7 | 5.4 |
| a rustic style kitchen (33) | 3.6 | 0.11 | 0.2 | 0.9 | 0.9 | 5.6 |
| a mid-century modern style dining room (44) | 3.6 | 0.10 | 0.1 | 0.7 | 0.7 | 5.3 |
| an art deco style bathroom (55) | 3.6 | 0.10 | 0.1 | 0.3 | 0.5 | 4.6 |
| a mediterranean style living room (66) | 3.5 | 0.10 | 0.1 | 1.1 | 0.8 | 5.6 |
| **Mean** | 3.7 | 0.10 | 0.2 | 0.7 | 0.7 | **5.4** |

- **Objective 4 is met:** 5.4 s per prompt on average (max 6.0 s) with the models loaded; loading the three models once adds 13.1 s. With the earlier Poisson mesh the average was 14.4 s. "Analysis + depth" covers gated preprocessing, Canny, segmentation, depth and refinement. Image generation is now the slowest stage.
- **Peak VRAM:** 2.7 GB (Stable Diffusion); the segmenter and the depth model need about 0.3 GB each. With all three loaded together, as in the demo, the peak is 2.9 GB.
- **What the 3D model is:** a single-view reconstruction. It matches the image from the original viewpoint and holds up for moderately turned views; what the image never showed is either filled with plane colour or missing.
- Table: `results/tables/pipeline_timing.csv`. Figures: `results/figures/pipeline_3d_results.png` (image, edges, segmentation, depth, point cloud, mesh for each prompt) and `results/figures/pointcloud_refinement.png` (point cloud without and with refinement + cleaning). The 3D files are written to `outputs/pipeline/` (not in git).

### Demo (local)
`app/app.py` is a Gradio app: prompt, seed, steps and CFG in; the **2D image, the floor plan and the 3D viewer** out, with download buttons for the image, the floor plan (`.svg`), the mesh (`.glb`) and the point cloud (`.ply`). The depth map (grayscale, white = near), the Canny edges and the segmentation are in a collapsed "Analysis" section. The 3D model is shown in two tabs:

- **Original view (limited orbit)**, the default: a `<model-viewer>` element that opens exactly at the camera of the generated image (60° field of view) and limits the orbit to ±30° left/right, so the first impression matches the image and the parts a single view cannot know stay out of sight. Its script is loaded from a CDN, so this tab needs an internet connection.
- **Free orbit**: `gr.Model3D` without limits (works offline). `gr.Model3D` has no setting for orbit limits, which is why the first tab uses a different viewer.

The three models stay loaded together (2.9 GB VRAM); a request takes about 5 s after the first one. Launch from the project root and open http://127.0.0.1:7860:

```
.venv\Scripts\python.exe app\app.py
```

It is not deployed to Hugging Face Spaces yet.

### Floor Plan (milestone 1 of PLAN_V2)
Code: `src/floorplan.py`, `scripts/eval_floorplan.py`, `scripts/floorplan_demo.py`.

**Method.** The metric point cloud and the SegFormer class map of one view are turned into a measured, architect-style plan:

1. **Gravity.** A RANSAC plane is fitted to the floor pixels (fallback: the ceiling, then an upright camera). Its normal is "up"; the camera height is its distance. Points are projected orthographically onto the floor plane, x to the right and y forward in metres, camera at the origin.
2. **Walls.** Wall points higher than 0.3 m are rasterised on a 2 cm grid, cleaned by morphological closing (5×5) and opening (3×3), and lines are found by sequential RANSAC on the occupied cells (inlier band 6 cm or 2% of the range, since depth noise grows with distance). Lines are split at gaps over 35 cm. A **free-space check** drops lines that have more than 15% of the visible floor/wall/furniture points behind them (a real boundary is the last surface along each ray), and of two nearly parallel lines that cover the same viewing directions only the better supported one is kept. If at least 60% of the wall length agrees with one direction (mod 90°), segments within 12° are snapped to it (Manhattan). Collinear segments are merged and perpendicular walls are extended to their corners.
3. **Furniture.** Each furniture class mask is split into instances (opening + connected components, at least 0.12% of the image, eroded by 3 px). The projected points are cleaned (range IQR filter, largest blob on a 5 cm grid), and the footprint is the **minimum-area rectangle**. One view sees only the front of an object, so a footprint thinner than a class prior (e.g. bed 1.0 m, sofa 0.8 m, chair 0.45 m) is extended away from the camera and drawn dashed. Same-label instances whose footprints overlap are merged (one object split by an occluder).
4. **Doors and windows** are projected onto the wall line most of their points lie on; their extent along it becomes the opening.
5. **Drawing.** Walls as thick black bands, door leaf + swing arc, window triple lines, labelled furniture outlines, dimension lines with "≈", a 1 m scale bar, the camera with its field of view, and the floor area if the room polygon is closed (otherwise the visible floor area). PNG and SVG.

All dimensions are marked approximate: the metric depth model is about 22% off in absolute scale on NYU (section 8, 3D Reconstruction).

**Validation on the 654 NYU test images.** Ground-truth floor plans do not exist for NYU, so the plan built from the **ground-truth Kinect depth** is the reference. The same segmentation, the real NYU camera intrinsics and the same pixels (Eigen crop, valid GT) are used for every plan, so the comparison measures what the depth prediction does to the plan. Walls are matched by the overlap of their viewing directions (independent of scale), furniture by shared image instances. "Median-scaled" multiplies the prediction by median(GT / prediction) per image; it needs ground truth and is a diagnostic only, separating the global-scale error from the shape error. Parameters were fixed on the six demo rooms before this run.

| Plan from | Wall recall | Wall precision | Wall length error (mean / rel. mean / rel. median) | Wall length ratio pred/GT (median) | Wall distance error | Furniture IoU | Furniture IoU (observed part) | Centroid error (mean / median) |
|---|---|---|---|---|---|---|---|---|
| Predicted metric depth, as is (the app) | 0.54 | 0.57 | 0.60 m / 32% / 23% | 1.16 | 27% | 0.25 | 0.20 | 0.53 m / 0.47 m |
| Predicted depth, median-scaled (diagnostic) | 0.53 | 0.60 | 0.42 m / 22% / 12% | 0.99 | 15% | 0.51 | 0.43 | 0.22 m / 0.17 m |

- **Scale dominates the error.** With the depth as predicted, walls come out 16% too long (median) and objects are placed about 0.5 m off; furniture footprints overlap their reference with IoU 0.25. Fixing only the global scale halves the relative length error (median 23% → 12%), cuts the centroid error by almost two thirds (median 0.47 → 0.17 m) and doubles the IoU (0.25 → 0.51). So the shape of the plan is mostly right and the absolute size is the weak point, which is what the "≈" marks are for.
- **Gravity is robust:** the up direction from predicted depth is within 1.8° (median) of the one from ground-truth depth; a floor plane is found in 84–86% of the images.
- **Walls agree only about half the time** (recall 0.54, precision 0.57). Many NYU views show short, cluttered wall pieces, and the reference plan is itself built from noisy Kinect depth, so small segments appear in one plan and not in the other.
- **No NYU view gives a closed room** (0 of 654): a single 60° view never shows walls on all four sides. This is why milestones 2–5 move to 360° panoramas.
- Plan building takes 0.17–0.19 s per image on the CPU. Ceiling height above the fitted floor, median: 2.36 m from GT depth, 2.91 m from predicted depth (the same scale bias).
- Tables: `results/tables/floorplan_nyu.csv` (summary), `floorplan_nyu_per_image.csv`, `floorplan_nyu_stats.csv`. Figure: `results/figures/floorplan_nyu_examples.png` (image | plan from GT depth | from predicted depth | median-scaled).

**Demo rooms** (`results/figures/floorplan_demo.png`, `results/tables/floorplan_demo.csv`): 2–3 walls per room after cleaning, 1–14 furniture items, 0.1–0.7 s to build and 0.1–0.2 s to draw. The generated rooms come out large (ceilings 3.7–5.2 m above the fitted floor), so either the scale is overestimated on generated images too or SD draws tall rooms; without ground truth the two cannot be told apart. In the bathroom no floor or ceiling is visible, so the plan falls back to an upright camera.

### 360° Panorama Generation (milestone 2 of PLAN_V2)
Code: `src/generate_pano.py`, `src/equirect.py`, `scripts/eval_pano.py`.

A single 60° view can only give a relief of what the camera saw. The 360° mode generates one **equirectangular panorama** (1024×512, 360°×180°) instead, which later stages turn into depth, a full-room mesh and a closed floor plan.

- **Generators.** (a) SD v1.5 + the panorama LoRA `ProGamerGov/360-Diffusion-LoRA-sd-v1-5` (trigger word `qxj`) + our MMIS LoRA at weight 0 / 0.5 / 0.8 / 1.0 (unfused PEFT adapters, so the weight can change per call). (b) The alternative generator of the plan, the SD 2.1-base panorama fine-tune of SD-T2I-360PanoImage (`archerfmy0831/sd-t2i-360panoimage`, only its `sd-base` text-to-panorama part, run with our code). DDIM 30 steps, CFG 7.5, fixed seeds.
- **Seamless wrap (image processing).** The left and right borders of an equirectangular image are the same meridian. Every padded convolution of the UNet and the VAE decoder is patched to pad **circularly along x** (zeros along y), so the borders are neighbours during the whole denoising and decoding. Optionally the padding is switched on only after half of the steps.
- **Protocol.** 5 rooms × 6 styles × 2 seeds = 60 panoramas per configuration. Seam ratio = mean |grey difference| across the wrap divided by the mean between neighbouring columns (1 = no visible seam). CLIP (ViT-L/14) and FID/KID are computed on four 90° perspective crops per panorama (yaw 0/90/180/270), 240 crops against the 500 MMIS hold-out images, the same protocol as the 2D evaluation. Selection rule, fixed before the run: lowest mean rank of KID and CLIP among the circular configurations.

| Configuration | Seam ratio (median) ↓ | CLIP ↑ | FID ↓ | KID ×10³ ↓ | s / panorama |
|---|---|---|---|---|---|
| Pano LoRA, no circular padding | 3.60 | 20.6 ± 2.5 | 121.9 | 66.0 ± 3.2 | 10.2 |
| Pano LoRA, circular from 50% of the steps | 0.77 | 20.5 ± 2.5 | 121.0 | 64.5 ± 3.0 | 10.1 |
| Pano LoRA, circular | 0.83 | 20.4 ± 2.8 | 124.3 | 63.7 ± 2.9 | 10.1 |
| + MMIS LoRA 0.5 | 0.79 | 20.2 ± 2.8 | 122.3 | 64.1 ± 3.1 | 10.1 |
| + MMIS LoRA 0.8 | 0.76 | 19.9 ± 2.5 | 123.1 | 64.6 ± 3.3 | 10.1 |
| + MMIS LoRA 1.0 | 0.73 | 19.8 ± 2.4 | 123.8 | 66.3 ± 3.2 | 10.1 |
| **SD 2.1 panorama model, circular (selected)** | 0.81 | **22.4 ± 2.0** | **93.3** | **38.2 ± 2.4** | **7.3** |

- **Circular padding removes the seam:** median seam ratio 3.60 → 0.83, i.e. the wrap looks like any other column boundary. Switching it on halfway is equally seamless; neither variant costs realism (KID within one std).
- **Our MMIS LoRA does not help in panorama mode** (negative result). KID stays within about one std (63.7 → 64.1 / 64.6 / 66.3) and CLIP falls slightly as its weight rises. Visually it changes materials (wood floors, rugs) but not the room layout. The LoRA was trained on perspective photos, so it brings little to equirectangular images.
- **The alternative generator is clearly better:** KID 38.2 vs. 63.7 (ten standard deviations), FID 93 vs. 124, CLIP +2.0, and 28% faster. The pano-LoRA rooms tend to repeat the same objects around the horizon and have bulging, arch-like walls; the SD 2.1 panorama model draws coherent rooms with straight walls. **It is the 360° generator from here on, so the 360° mode does not use our MMIS LoRA** (the 2D Quick mode still does). Peak VRAM: 3.6 GB (SD 1.5 + two adapters).
- Tables: `results/tables/pano_configs.csv`, `pano_per_image.csv`. Figures: `results/figures/pano_configs_grid.png` (panoramas rolled so the seam is in the middle), `pano_configs_metrics.png`.

**Super-resolution to 2048×1024** (30 panoramas of the selected configuration):

| Method | Sharpness (Laplacian variance) ↑ | PSNR after downscaling back (dB) | Seam ratio | s / panorama |
|---|---|---|---|---|
| Bicubic ×2 + unsharp mask (wrap-aware) | 97 | 51.6 | 0.98 | 0.05 |
| **Real-ESRGAN ×2** (tiled, wrap-padded) | **315** | 33.8 | 1.04 | 0.76 |

Real-ESRGAN (own minimal RRDBNet implementation, x2plus weights, 256-px tiles; the panorama is padded by 16 columns copied from the opposite border so the network sees continuous content across the seam) is 3.3 times sharper and stays seamless, so it is the default. It is less faithful to the input: downscaled back, it differs from it by 33.8 dB PSNR against 51.6 dB for bicubic, because it smooths fine texture into clean, painterly regions (`results/figures/pano_sr_compare.png`). Tables: `pano_sr.csv`, `pano_sr_per_image.csv`.

### Panoramic Depth (milestone 3 of PLAN_V2)
Code: `src/pano_depth.py`, `scripts/eval_pano_depth.py`.

Two ways to get a metric **distance map** for an equirectangular panorama were compared:

- **Method A (ours, image processing).** The panorama is cut into 14 overlapping 100° perspective views (6 cube faces + 8 views at ±35° pitch between them). Depth Anything V2 Metric Indoor predicts z-depth per view; z is converted to the distance along each ray (r = z·|ray|). Every view is resampled onto the equirectangular grid with a feather weight (cos⁴ of the angle to the view axis × a border ramp). Per-view **scales** are found by a global least-squares fit over all overlapping pixels in log space (log sᵢ − log sⱼ = log Dⱼ − log Dᵢ, mean log s = 0, robust Cauchy re-weighting), optionally followed by per-view **shifts** with the scales fixed (a joint scale + shift fit is ill-posed: all views can shrink and take the same shift, which makes them agree on a constant map). The aligned views are blended with the feather weights.
- **Method B: DAP** ("Depth Any Panoramas", Insta360, ViT-L/DINOv3), a metric panoramic depth network run on the whole 1024×512 image. It must run in fp32 (fp16 overflows to NaN); 2.3 GB VRAM.
- **Wrap fix for DAP (ours).** DAP does not treat the left and right borders as neighbours and its prediction jumps at ±180° (seam ratio 9.8). It is run a second time on the panorama rolled by half a width, the result is rolled back, and the two are cross-faded with weights cos²(lon/2) and sin²(lon/2), so each prediction is used far from its own border.
- **Post-processing:** the noise-gated denoising and the depth refinement of the Quick mode, applied with horizontal wrap padding (the filters see the opposite border).

**Evaluation** on the 30 panoramas of the selected generator (first seed of every prompt). Segmentation for the checks: SegFormer on the 14 perspective views, labels projected back (segmenting the equirectangular image directly labels most of the distorted ceiling as wall). Medians over the 30 panoramas:

| Method | View disagreement before → after | Floor: inliers / RMS (% of camera height) / tilt | Walls: points on a plane / RMS (% of distance) / angle error | Room height (share in 2.2–3.5 m) | Depth seam ratio | s / VRAM |
|---|---|---|---|---|---|---|
| A, views blended without alignment | 33% | 43% / 9.5% / 7.9° | 17% / 8.4% / 9.5° | 5.11 m (3%) | 0.67 | – |
| A, scale alignment | 33% → 10.3% | 62% / 6.6% / 4.3° | 17% / 8.5% / 6.6° | 6.13 m (0%) | 0.65 | 1.7 s / 0.3 GB |
| A, scale + shift | 33% → 10.7% | 61% / 6.5% / 4.8° | 21% / 7.9% / 4.2° | 6.05 m (0%) | 0.64 | 1.8 s / 0.3 GB |
| B, DAP | – | 95% / 2.6% / 0.4° | 28% / 8.3% / 4.5° | 2.88 m (100%) | 9.75 | 0.4 s / 2.3 GB |
| **B, DAP + wrap fix (selected)** | – | **95% / 2.7% / 0.5°** | **28% / 8.3% / 3.7°** | **2.88 m (100%)** | **0.62** | 0.9 s / 2.3 GB |
| B, DAP + wrap fix + gated denoise + refinement | – | 94% / 3.1% / 0.4° | 28% / 8.3% / 4.8° | 2.91 m (100%) | 0.74 | |

- **Our alignment works on its own terms:** the overlapping views disagree by 33% before and 10% after the scale fit, and the floor becomes much flatter (inliers 43% → 62%, tilt 7.9° → 4.3°). The shift step adds nothing (shifts come out near zero).
- **But DAP gives far better room geometry:** a flat, level floor (95% of the floor points on one plane, 0.4° tilt), and every room height between 2.2 and 3.5 m (median 2.88 m, camera 1.19 m above the floor). Method A puts the rooms twice as far away (median distance 3.9 m vs. 1.8 m) and makes them 6 m tall: the per-view metric model is given perspective crops of a generated room without scale cues (a crop of the ceiling is predicted 0.7 m away), and the alignment can only make the views agree with each other, not fix the common scale. The same overestimate showed up in the single-view floor plans (milestone 1: ceilings 3.7–5.2 m).
- **The wrap fix removes DAP's seam** (seam ratio 9.75 → 0.62) for 0.4 s more and changes none of the geometry numbers. Wrap-aware refinement alone also reduces the seam (to 1.31) but less.
- **Gated denoising + refinement do not improve the geometry** (floor RMS 2.7% → 3.1%), the same finding as on NYU (it cleans boundaries but does not lower the error), so the selected depth for the 3D stage is DAP + wrap fix without refinement.
- **Walls are only partly planar for every method** (28% of the wall points on one of up to 6 vertical planes within 2% of the distance): generated rooms contain curved and bulging walls, and SegFormer labels some cupboards and curtains as wall.
- **No ground truth.** No real RGB-D panorama set could be used within the plan's rules: the official Stanford2D3D, Matterport3D and Structured3D releases require a signed licence agreement, and the copies found on the Hugging Face Hub are third-party redistributions of that data, which were not used. The numbers above are geometric plausibility checks, not accuracy.
- Tables: `results/tables/pano_depth.csv` (summary), `pano_depth_per_image.csv`, `pano_depth_timing.csv`. Figure: `results/figures/pano_depth_examples.png`.

### Full-Room 3D (milestone 4 of PLAN_V2)
Code: `src/room_mesh.py`, `src/pipeline_360.py`, `scripts/run_room360.py`, `scripts/eval_room3d.py`.

**360° Room pipeline:** prompt → SD 2.1 panorama model with circular padding (1024×512) → Real-ESRGAN ×2 texture (2048×1024) → DAP + wrap fix (distance map) → SegFormer on 14 views (class map) → mesh + dollhouse + floor plan.

**Mesh** (`room_mesh.build_room_mesh`), reusing the Quick-mode mesh logic on a sphere:
- **Gravity alignment:** RANSAC floor plane → the mesh is rotated so that "up" is exact; the panorama centre is the origin.
- **Spherical back-projection** on a grid with one vertex every 2 pixels. The grid **wraps around**: the last column is joined to the first through a duplicate column that carries texture u = 1, so there is no seam in the mesh. **Pole caps** close the top and bottom with a fan of triangles (one pole vertex per column, so the texture is not smeared).
- **Observed surface (layer 0):** depth edges are sharpened and the foreground grown, then triangles are cut at depth discontinuities (8%, or 4.5% next to a Canny edge). Every 2D filter runs on a wrap-padded copy.
- **Disocclusion band (layer 1):** the background is continued 24 px behind every cut, coloured by inpainting.
- **Room box (layer 2):** floor plane, ceiling height and the four walls of the closed 360° floor plan (milestone 5). Where the box surface is hidden behind furniture it is added and painted from the visible part of the same plane, so moving away from the centre shows wall and floor behind objects instead of holes.
- **Dollhouse variant:** every triangle within 25 cm of the ceiling height is removed, so the room can be looked into from above.
- Exported as `.glb` (unlit, double-sided): 0.34–0.41 M triangles, 8–10 MB.

**Viewer (app, 360° Room mode):** "3D viewer" opens **inside** the room: the orbit target is the panorama centre, dragging turns the view around, and the zoom moves the camera 5 cm–1 m from the centre. "Dollhouse" orbits the ceiling-less room from outside and above (polar angle 0–80°). `gr.Model3D` stays as the offline fallback. The app keeps only the active mode's diffusion models on the GPU and moves the other mode's to the CPU when the mode changes (first switch 8.6 s, later about 2 s). Peak VRAM of a 360° request: 5.5 GB. Tested headlessly (both modes, switching back and forth); the two `<model-viewer>` modes have not yet been checked by hand in a browser.

**Evaluation** on the six demo prompts and seeds (the Quick mode's single-view meshes vs. the 360° meshes). Both are gravity-aligned and rendered by exact ray casting (Open3D); "empty" = share of rays that hit no surface. Inside: camera at the centre and moved 0.5 m / 1.0 m in four horizontal directions, eight 90° views around (yaw 0, 45, …, 315). "Front" = the three yaws within ±45° of the single view's own direction. Dollhouse: eight views from outside, 55° above the horizon, counting only rays that pass through the room's bounding box.

| Empty share | Single view (all directions / front) | 360° room (all directions / front) |
|---|---|---|
| Inside, at the centre | 89.7% / 72.4% | **0.4% / 0.3%** |
| Inside, 0.5 m from the centre | 89.3% / 71.5% | **0.5% / 0.4%** |
| Inside, 1.0 m from the centre | 88.6% / 69.7% | **0.7% / 0.5%** |
| Dollhouse (outside, above) | 57.2% / 64.7% | **27.6% / 27.1%** |

- **The 360° mesh is a whole room:** from the centre only 0.4% of the view is empty in any direction (the single view: 90%, and still 72% in its own direction because a 90° view is wider than the 60° image). Moving 1 m off-centre raises it only to 0.7%, because the band and the room box fill what the panorama did not see.
- **Dollhouse:** 28% of the rays through the room's bounding box miss (single view 57%). The misses are ragged room outlines (doors and windows open to outside depth, broken wall pieces at depth cuts, as in the kitchen) and the space between the bounding box and the walls.
- **Timing** (RTX 5060 Laptop, models loaded): 16.8 s per room on average (panorama 7.5 s, super-resolution 0.8 s, depth 0.9 s, segmentation 1.4 s, mesh + floor plan 5.7 s, export 0.3 s). Peak VRAM per stage: panorama 3.9 GB, DAP 2.3 GB, SegFormer 0.3 GB, Real-ESRGAN 0.2 GB. The SD 2.1 panorama model is converted once to fp16 safetensors (load time 70 s → 17 s, then cached).
- **Where it still fails:** the panorama model sometimes repeats large furniture (two beds in the coastal bedroom); thin objects are torn at depth cuts; the room box is a rectangle, so L-shaped or open-plan rooms are boxed (the mid-century dining room's box is 72 m²).
- Tables: `results/tables/room3d_empty.csv`, `room3d_empty_per_view.csv`, `room360_timing.csv`. Figures: `results/figures/room3d_views.png` (inside views, single view vs. 360°), `room3d_dollhouse.png`. The 3D files are in `outputs/room360/<room>/` (not in git).

### Floor Plan of the Full Room (milestone 5 of PLAN_V2)
Code: `src/floorplan.py` (`closed_room_360`, `room_edges`), `scripts/floorplan_360.py`.

The floor-plan code of milestone 1 runs unchanged on the spherical point cloud of the panorama (gravity from the floor plane, walls by RANSAC lines + Manhattan snapping, furniture rectangles, doors and windows). The azimuth tests were made wrap-aware for walls behind the camera. A 360° camera sees every side of the room, so the room is **closed into a rectangle** in the dominant direction, and its four sides become the walls of the plan (dimensions, area, doors and windows on them). A side with no detected wall line (e.g. a wall covered by wardrobes, which SegFormer labels as furniture) is drawn **hatched as inferred**.

**How to close the room: three rules compared.** The check that decides is the **wall agreement**: the share of wall-labelled points (0.3–2.0 m above the floor) within 30 cm of the plan's outline. It is independent of all three rules. The plan-vs-mesh floor check (convex hull of the floor triangles in the mesh ÷ plan area) must stay ≤ 1, because the room cannot be smaller than the floor that was seen. These are the same six rooms the rules were developed on, so this is a selection, not a test.

| Rule | Wall agreement (mean) | Hull ÷ plan (range) | Problem |
|---|---|---|---|
| Walls: longest wall line per side; missing side at the 98th percentile of the scene | 0.53 | 0.36–**2.38** | Picks inner lines: two plans are smaller than the floor seen (impossible) |
| Floor: floor + furniture extent per side, snapped to a wall within 0.5 m | 0.46 | 0.39–0.62 | Floor seen through doorways and open-plan areas inflates the room |
| **Walls + floor (selected):** the walls rule, but no side may cut through the observed floor (pushed out to its 95th percentile) | **0.55** | 0.36–1.08 | |

**Result on the six demo rooms** (rule "walls + floor"):

| Room | Plan (m) | Area (m²) | Inferred sides | Doors / windows | Furniture | Wall agreement | Mesh floor hull ÷ plan |
|---|---|---|---|---|---|---|---|
| Contemporary living room | 7.75 × 5.84 | 45.3 | 3 | 0 / 0 | 15 | 0.31 | 0.50 |
| Coastal bedroom | 4.56 × 5.20 | 23.7 | 2 | 1 / 1 | 8 | 0.99 | 0.38 |
| Rustic kitchen | 5.98 × 4.93 | 29.5 | 4 | 0 / 2 | 9 | 0.41 | 0.92 |
| Mid-century dining room | 9.00 × 8.00 | 72.0 | 3 | 2 / 1 | 16 | 0.40 | 0.36 |
| Art deco bathroom | 3.77 × 3.91 | 14.7 | 4 | 2 / 3 | 5 | 0.84 | 0.53 |
| Mediterranean living room | 6.22 × 4.68 | 29.1 | 4 | 1 / 0 | 14 | 0.36 | 1.08 |

- **Every 360° plan is closed** (6 of 6, against 0 of 654 single NYU views and 0 of 6 single demo views), with wall lengths, area, doors, windows and labelled furniture.
- **The bedroom and the bathroom are good plans:** 99% and 84% of the wall points lie on the outline, and the dollhouse view matches the drawing (`results/figures/floorplan_360_a_coastal_style_bedroom_s22.png`).
- **Open-plan rooms are boxed:** the dining room and the contemporary living room open into other spaces, so their rectangles (72 and 45 m²) contain more than the room. In those rooms only 31–41% of the wall points are on the outline.
- **Plan vs. mesh floor:** the convex hull of the floor that the mesh actually shows covers 36–108% of the plan area (median 51%). Below 100% is expected: furniture hides floor near the walls, and the hull of the visible floor misses the corners. The one value above 1 (1.08, Mediterranean living room) means the plan is about 8% smaller than the visible floor: a side is placed at the floor's 95th percentile, not its maximum.
- **Only 0–2 sides per room are backed by a detected wall line** (inferred: 2–4). Generated rooms are full of wardrobes, shelving and curtains, which SegFormer does not label as wall, so most sides come from the floor extent. Sizes also carry the depth scale (DAP; no ground truth here).
- Tables: `results/tables/floorplan_360.csv` (all three rules, all checks). Figures: `results/figures/floorplan_360_overview.png` (panorama | plan | dollhouse for all rooms) and one figure per room, `results/figures/floorplan_360_<room>.png` (plan next to the dollhouse). PNG and SVG plans per room: `outputs/room360/<room>/floorplan.png / .svg`.

### Layout First (milestone 6 of PLAN_V2, research experiment)
Code: `src/layout.py`, `generate_pano.generate_pano_controlled`, `scripts/eval_layout.py`.

**Idea:** like an architect, decide the plan first, then make the image obey it, so the 3D geometry is exact instead of estimated.

1. **Parametric layout** (`layout.generate_layout`, seeded): room size from realistic ranges per room type (e.g. bedroom 3.2–4.5 × 3.5–5.0 m, bathroom 2.2–3.0 × 2.4–3.5 m, ceiling 2.5–3.1 m), one door with 1 m clearance in front of it, one or two windows. Furniture are boxes placed by rules: bed against a wall with a nightstand on each side, wardrobe on another wall, desk with a chair in front; sofa facing the TV unit with the coffee table between them; a counter run with stove and sink, fridge, island if the room is wide enough; dining table in the middle with chairs around it, sideboard; bathtub, toilet and vanity against walls. Nothing may overlap (8 cm gap) or block the door. The camera is the free spot nearest the room centre, 1.4 m high. Output: JSON and a dimensioned plan.
2. **Rendering:** exact ray–box intersection from the camera gives an equirectangular distance map and an ADE20K label map (wall, floor, ceiling, door, window, furniture classes).
3. **Generation:** SD 1.5 + ControlNet depth (`lllyasviel/control_v11f1p_sd15_depth`) + the 360° LoRA, circular padding also in the ControlNet, conditioned on the inverse layout depth. (Our MMIS LoRA is left out: milestone 2 showed it does not help in panorama mode.)
4. **3D:** the panorama (Real-ESRGAN texture) is projected onto the **known geometry**: the room mesh of milestone 4 built on the layout distance and labels instead of estimated depth.
5. **Adherence:** DAP depth of the generated panorama vs. the layout depth, and SegFormer labels vs. the layout labels. Baseline: the same pipeline and seed with the ControlNet switched off.

**Evaluation:** the six demo prompts × two layouts = 12 rooms.

| Panorama | Depth AbsRel vs. layout (as predicted / median-scaled) | δ<1.25 (as predicted) | mIoU (wall / floor / ceiling / furniture) | CLIP (crops) |
|---|---|---|---|---|
| **Layout-conditioned (ControlNet)** | **0.062 / 0.033** | **0.989** | **0.49** (0.48 / 0.60 / 0.42 / 0.45) | 18.6 |
| Same seed, no ControlNet | 0.227 / 0.203 | 0.678 | 0.28 (0.28 / 0.40 / 0.37 / 0.07) | 21.2 |
| *Milestone 2, selected SD 2.1 generator (other prompts)* | – | – | – | *22.4* |

| 3D mesh (empty share) | Inside, centre | Inside, 1 m off-centre | Dollhouse |
|---|---|---|---|
| **Layout-first (exact geometry)** | **0.02%** | **0.02%** | **5.9%** |
| Milestone 4 (estimated geometry, same prompts) | 0.4% | 0.7% | 27.6% |

- **The images follow the layout closely.** The depth that DAP estimates from the generated panorama matches the layout with AbsRel 0.062, without any scale fitting (DAP's scale is right: median ratio 0.98, camera height 1.47 m vs. the true 1.40 m). Without the ControlNet the same seed gives AbsRel 0.227. Furniture lands where the boxes are (furniture IoU 0.45 vs. 0.07).
- **Ground truth for the plan pipeline.** Because the true room is known, this is the one place where the 360° floor-plan pipeline of milestones 3 + 5 (DAP + SegFormer + floor plan) can be checked: on the layout panoramas it recovers the room area with a median error of 8% (mean |error| 12%) and the side lengths within 6% on average. The bathrooms are the weak case (26% and 42% area error): small rooms where the camera is close to the walls.
- **The 3D is exact by construction** and has almost no holes: 0.02% empty from inside, 5.9% from the dollhouse views (milestone 4: 27.6%), because walls, floor and furniture are complete boxes.
- **The cost is image quality and text alignment** (negative side). CLIP falls from 21.2 to 18.6. Box-shaped conditions make box-shaped furniture (beds and tables become plain blocks), and the style words matter less: rooms look plain and similar. The SD 1.5 + 360 LoRA base is also weaker than the SD 2.1 panorama model selected in milestone 2 (no SD 2.1 depth ControlNet was tried, to stay within the plan).
- **Verdict:** adherence is good, so layout-first works as a mode for exact geometry and exact plans. It does not replace milestone 4 as the default 360° mode, which gives better-looking rooms. Both are in the app.
- Timing: layout 0.3 s, panorama 13.1 s (4.3 GB peak VRAM), mesh 2.1 s. Tables: `results/tables/layout_adherence.csv`, `layout_mesh.csv`, `layout_plan_check.csv`, `layout_per_room.csv`. Figure: `results/figures/layout_first.png` (layout | depth condition | conditioned panorama | same seed without ControlNet | plan recovered from the panorama | dollhouse on the exact geometry).

### PLAN_V3 test bench (layout-first rooms with ground truth)
Code: `scripts/make_bench.py`, `layout.render_full`. All PLAN_V3 milestones are measured on the same **40 layout-conditioned panoramas**: 5 room types × layout seeds 1–8, one style per room (8 styles). Each room has its exact layout (room box, furniture boxes, door, windows, camera), the true equirectangular distance, class and **furniture-instance** maps, the generated panorama (ControlNet depth + 360° LoRA, milestone-6 settings), the Real-ESRGAN texture, the DAP distance and the v2 SegFormer labels. **Seeds 1–4 (20 rooms) are the development set** (every choice is tuned there), **seeds 5–8 (20 rooms) the held-out set** (reported). The generated images follow the layout only approximately (milestone 6: furniture IoU 0.45), so all scores against the layout are lower bounds; v2 and v3 always run on identical panoramas. Index: `results/tables/bench_v3_rooms.csv`. Building the bench: 13 s per room.

### Instance segmentation on panoramas (milestone 1 of PLAN_V3)
Code: `src/instances.py`, `scripts/eval_instances.py`.

- **v2:** SegFormer on 14 views → one class map → connected components per furniture class. Touching objects of one class become one instance, an occluder splits one object in two, and an object crossing the panorama seam is always cut (connected components do not wrap).
- **v3:** 13 perspective views (100° FOV; 8 around the horizon at −15°, 4 looking down at −55°, 1 up) → **Mask2Former Swin-L ADE20K panoptic** (`facebook/mask2former-swin-large-ade-panoptic`, same 150 class ids as SegFormer, 0.6 GB VRAM, ~1 s per view) → every view's segment map projected back onto the panorama (each pixel from the view that sees it most centrally) → **cross-view merging**: inside the area two views share, the IoU of every pair of furniture segments is read from one contingency table; segments of the same furniture family with IoU ≥ 0.3 are joined (union-find). Score threshold and merge IoU were swept on the dev rooms (results/tables/inst_dev_sweep.csv; nearly flat, all segments score > 0.7).
- **Class map:** the pure panoptic class map was worse for room surfaces (dev ceiling IoU 0.16 vs. 0.58): Mask2Former calls the ceiling of the upward view "floor". The v3 class map is therefore a **hybrid**: walls / floor / ceiling / openings from SegFormer, furniture from the panoptic instances (`instances.hybrid_class_map`). This was decided on the dev numbers.

**Held-out rooms (20 rooms, 109 visible GT furniture boxes; IoU ≥ 0.5 matching):**

| | Pred. instances | Precision (any class) | Recall (any) | F1 (any) | F1 (same family) | Seam objects found | mIoU (wall/floor/ceiling/furniture) | Furniture IoU |
|---|---|---|---|---|---|---|---|---|
| v2 SegFormer + components | 165 | 0.14 | 0.21 | 0.17 | 0.05 | 1 / 12 | 0.585 | 0.46 |
| **v3 panoptic, merged** | 70 | **0.44** | **0.28** | **0.35** | **0.12** | **3 / 12** | **0.589** | **0.52** |
| v3 panoptic class map only | 70 | 0.44 | 0.28 | 0.35 | 0.12 | 3 / 12 | 0.452 | 0.36 |

- v3 doubles the instance F1 (dev: 0.37 vs. 0.14) mainly by **precision**: v2 produces 2.4 predictions per GT object (ceiling and floor patches labelled as furniture, objects split into fragments), v3 one clean mask per object. Per class (held-out): chairs 0.35 vs. 0.24 recall, wardrobes 0.50 vs. 0.00, toilets 0.50 vs. 0.00, beds equal (0.75).
- **What stays low and why:** recall 0.28. The generated rooms often do not contain what the layout says (a kitchen "counter run" becomes one block; armchairs and plants are drawn as something else or not at all), so "same family" scores (0.12) mostly measure the generator, not the segmenter. Doors and windows are almost never recognisable in these plain images (IoU ≈ 0 for both).
- Figure: `results/figures/inst_examples.png` (held-out: panorama | GT boxes | v2 | v3). Tables: `results/tables/inst_summary.csv`, `inst_by_class_test.csv`, `inst_per_room.csv`, `inst_dev_sweep.csv`.

### Room box regularization (milestone 2 of PLAN_V3)
Code: `src/room_box.py`, `scripts/eval_room_box.py`, `scripts/eval_horizonnet.py`.

1. **Dominant directions:** surface normals of the gravity-aligned point map (wrap-aware central differences); the horizontal angle of the wall normals modulo 90° (a rectangular room is 4-fold symmetric) is histogrammed with true surface-area weights; peak + local circular mean = room yaw. Everything is rotated so the walls are axis-aligned.
2. **Box fit per side:** wall pixels whose normal faces the side; their position along the axis is histogrammed (2 cm bins, area-weighted). Among the peaks holding ≥ 30% of the strongest peak's area (and ≥ 0.6 m²), the **farthest** is the wall: a large furniture front labelled "wall" (kitchen units, wardrobes) is always nearer than the wall behind it. A side counts as **detected** if its peak holds ≥ 0.6 m² of wall spanning ≥ 0.8 m; otherwise it is **inferred** from the floor extent (97th percentile) and the furniture (99th). Floor = fitted floor plane, ceiling = median height of ceiling pixels. *(The first version took the strongest peak; on two demo rooms it put a wall at the front of the kitchen units, see milestone 4. On the dev rooms "farthest" lowered the area error from 11.3% to 10.4% and removed all rooms that came out > 20% too small (5% → 0%); on the held-out rooms it is worse on average (12.6% vs. 10.6%). It was selected on dev; all numbers below are with it.)*
3. **Shell:** walls, floor and ceiling are exact planes (inward-facing quads), each with its own texture: every texel is projected into the panorama and coloured from it. What is seen **beyond** a wall (doorway, window, opening) is therefore **flattened onto the wall** as texture instead of sticking out as geometry. Texels **hidden** behind furniture (observed distance clearly shorter than the plane's) are inpainted in the plane's own texture space.
4. **Inpainting** of hidden texels: OpenCV Telea and Navier–Stokes, and our own exemplar-based patch fill (`room_box.patch_inpaint`, Criminisi-style: fill from the boundary inwards, copy the best of 800 known 9×9 patches by SSD on the known pixels). Scored on synthetic furniture-shaped holes in the visible part of each wall texture (dev 65 holes, held-out 54):

| Inpainting | PSNR dev / test | SSIM dev / test | Flat texels in the hole (test) | Time per hole |
|---|---|---|---|---|
| Telea | 27.0 / 23.3 | 0.722 / 0.674 | 0.53 | 6 ms |
| **Navier–Stokes (selected on dev, SSIM)** | **27.1** / 23.0 | **0.724** / 0.668 | 0.51 | 8 ms |
| Patch-based (ours) | 25.9 / 22.9 | 0.675 / 0.644 | **0.34** | 67 ms |

The diffusion methods win the pixel metrics because a smooth guess is closest on average; the patch fill keeps texture (a third fewer flat texels) but is penalised by PSNR/SSIM for misplaced detail. The pre-declared dev rule (SSIM) picked Navier–Stokes, so the shell is smoother than the photo where it was hidden (see "flat" below).

**v2 vs v3 on the held-out rooms (same DAP depth and textures):**

| | Sides detected (of 4) | Corner error (m) | Area \|error\| (as predicted / camera-height scaled*) | Wall planarity (RMS, cm) | Wall normal error | Surface outside the true room* | Added flat area, inside views | Flat area, dollhouse | Build time |
|---|---|---|---|---|---|---|---|---|---|
| v2 (room_mesh) | 2.5 | 0.33 | **12.1%** / 6.6% | 7.6 | 1.7° | 12.0% | −1.2% | **7.6%** | 3.6 s |
| **v3 box shell** | **3.85** | **0.25** | 12.6% / **4.9%** | **4.1** | **1.5°** | **8.6%** | +0.5% | 10.8% | **0.5 s** |

\*after scaling each mesh so that its camera is 1.4 m above its floor (removes DAP's global scale error). Dev rooms: sides 3.9 vs. 2.4, corners 0.20 vs. 0.31 m, area 10.4% vs. 14.2%, planarity 3.3 vs. 6.7 cm, outside 4.2% vs. 12.9%.

- The room is now a **box with straight walls**: almost every side is backed by a measured wall (3.85 of 4 instead of 2.5), walls are almost twice as planar, corners are 8 cm closer to the truth, and less geometry sticks out of the true room. Remaining planarity error and outside share come from furniture surfaces that cover pixels the layout calls "wall" (the generator drew furniture where the layout has none).
- **Negative:** the area error as predicted is not better than v2 on the held-out rooms (12.6% vs. 12.1%): it is dominated by DAP's global scale (with the true camera height v3 is clearly better, 4.9% vs. 6.6%). v3 renders are flatter (dollhouse 10.8% vs. 7.6% flat pixels): the inpainted hidden wall and floor regions are smooth (Navier–Stokes), where v2 showed stretched furniture texture or holes.
- **Pretrained layout estimator:** HorizonNet (`sunset1995/HorizonNet`, Matterport3D weights, cuboid mode; 0.33 GB) run on the same panoramas and scaled with the same DAP camera height: held-out area |error| 9.8% vs. 12.6% for our fit, corner error 0.20 vs. 0.25 m (dev: 15.7% vs. 10.4%, 0.27 vs. 0.20 m) — no clear winner. With the true camera height our box is clearly better (held-out area 4.9% vs. 10.4%, corners 0.16 vs. 0.21 m): **our error is mostly global scale, not shape.** HorizonNet needs no depth; we keep our fit because it also tells which sides are measured and shares the frame of the furniture.
- Figure: `results/figures/box_v2_v3.png` (held-out: panorama | v2 dollhouse | v3 dollhouse | v2 inside | v3 inside). Tables: `results/tables/box_summary.csv`, `box_per_room.csv`, `box_inpaint.csv`, `box_inpaint_trials.csv`, `box_horizonnet.csv`, `box_horizonnet_per_room.csv`.

### Solid furniture (milestone 3 of PLAN_V3)
Code: `src/furniture.py`, `scripts/eval_furniture.py`.

Per v3 instance, in the room-box frame:
1. **Points:** mask eroded, flying pixels (> 5% depth jump to a neighbour) dropped, only points ≥ 5 cm inside the room kept; then the 2% / 98% percentiles of the distance from the camera, and of each plan coordinate, trim the rest, so footprints are no longer stretched along the viewing ray.
2. **Footprint:** minimum-area rectangle, orientation **snapped to the wall axes within 20°**, extent re-measured.
3. **Class size priors** (`furniture.PRIORS`, long side / short side / height for 38 classes, e.g. bed 1.9–2.3 × 0.9–2.0 × 0.4–1.2 m): a dimension within ×1.5 of its range is clamped into it (the hidden back grows away from the camera); further outside, the instance is **rejected**.
4. **Walls:** a back side within 30 cm of a parallel wall is moved onto the wall.
5. **Overlaps:** duplicates of one family overlapping ≥ 50% of the smaller are merged, smaller overlaps are shrunk along the axis of least penetration, boxes are clipped to the room.
6. **Leftovers:** furniture pixels of the class map that no panoptic instance claims become extra candidates (v2-style components); the priors filter them.
7. **Solid:** the footprint is extruded from the floor to the instance's top (hanging lamps from their lowest point to the ceiling); 5 faces subdivided into 10 cm cells. A vertex the camera sees on this object takes its own panorama colour; a hidden vertex takes the colour of the same face coordinates on the object's most visible side (the top: its nearest visible point). Triangles crossing the panorama seam are mapped onto a texture extended by a quarter width, so there is no seam jump.

The switches were swept on the dev rooms (64 combinations, objective F1 at IoU 0.25; `furn_dev_sweep.csv`). Selected: erosion 1 px, trimming 2%, orientation snap on, wall snap on, priors on, leftovers on (priors only help together with leftovers: without leftovers they reject so much that recall drops).

**Held-out rooms (109 visible GT boxes, class-agnostic matching on bird's-eye IoU):**

| | Pred. | Precision@0.25 | Recall@0.25 | F1@0.25 | Matched IoU | Centre error | Long / short side error | Orientation error | Height error |
|---|---|---|---|---|---|---|---|---|---|
| v2 plan rectangles | 132 | 0.39 | **0.47** | 0.42 | 0.42 | 0.24 m | 30% / 20% | 5.3° | – |
| **v3 solids** | 61 | **0.67** | 0.38 | **0.48** | **0.44** | **0.20 m** | **25% / 19%** | **1.4°** | 5 cm |
| v3 without priors | 144 | 0.35 | 0.47 | 0.40 | 0.42 | 0.21 m | 22% / 25% | 1.4° | 5 cm |

(medians over matched pairs). Priors: 35 of 194 held-out candidates clamped, 98 rejected (mostly small leftover fragments and thin slivers of partly seen objects); 39 had too few points after cleaning; 5 overlaps shrunk. Dev: F1 0.54 vs. 0.39 for v2.

- Footprints are now **parallel to the walls** (1.4° vs. 5.3°) and no longer smeared along the view ray; the dollhouse shows closed boxes instead of thin shells.
- **Negative / limits:** recall (0.38) stays below v2's (0.47): v2 scatters many rectangles and some happen to hit; v3 trades this for precision. Everything is a box (no table legs, no sofa back), and hidden faces repeat the texture of the visible side. A counter run with stove and sink often becomes one long solid. Remaining centre error (0.20 m) is partly the generator, which does not put objects exactly where the layout boxes are.
- Figure: `results/figures/furn_plans.png` (10 held-out rooms: layout vs. v2 vs. v3 footprints from above, and the v3 dollhouse = box shell + solids). Tables: `results/tables/furn_summary.csv`, `furn_per_room.csv`, `furn_pairs.csv`, `furn_dev_sweep.csv`.

### Floor plan drawing (milestone 4 of PLAN_V3)
Code: `src/plan_v3.py`, `src/pipeline_v3.py`, `scripts/plan_v3_eval.py`.

The plan is built once as a list of primitives (lines, polygons, circles, arcs, texts, in metres) and rendered to **PNG and SVG** (matplotlib) and written to **DXF** (R12 ASCII, own writer; layers WALLS, OPENINGS, FURNITURE, TEXT, DIMS; hatching as plain lines), so the three files always agree.

- **Orientation:** axis-aligned (the room box frame), the longer side horizontal.
- **Walls:** a 10 cm band outside the measured inner face; **solid** where the side was detected, **hatched** only where it was inferred.
- **Doors and windows:** door / window pixels are cast onto the box walls (pixels in front of a wall, e.g. wardrobe doors, are ignored); per wall, runs of 5 cm bins become openings. Doors get a leaf and a 90° swing (double door above 1.1 m), windows three parallel lines; a door must reach the floor.
- **Furniture symbols** (back = side closest to a wall): bed with headboard, pillows and turned-down blanket; sofa / armchair with back, arms and seat divisions; chair; round or rectangular table; wardrobe with dashed door swings; cabinet / drawers (crossed box); shelf; lamp; plant; TV unit with screen; bathtub with drain; toilet; sink; hob with four rings; counter; fridge / washer; other classes a labelled rectangle. Items below 0.05 m² are hidden.
- **Labels:** inside the symbol when the text fits, otherwise at the first free position around it (16 directions × 3 distances) with a leader line; every candidate is checked against all labels and symbols already placed.
- **Dimensions:** room width and depth outside the walls, the clearance in front of the main items (bed, sofa, table) to the facing wall, a 2 m scale bar, the area and the "approximate" note.

**Held-out bench rooms (20), plan quality:**

| | Walls off the page axes | Inferred (hatched) sides | Furniture items | Overlapping furniture pairs | Furniture area outside the walls | Labels without a place |
|---|---|---|---|---|---|---|
| v2 plan | 3.8° | 1.5 | 6.6 | 2.9 | 17.9% | (no check) |
| **v3 plan** | **0°** | **0.15** | 3.1 | **0.3** | **0.1%** | **0** |

- **Doors and windows (negative):** against the layout's true openings (same wall, same kind, centre within 0.5 m) the v3 detector finds almost nothing on the bench: precision 0.05, recall 0.02 (19 predicted, 44 true). The layout-conditioned bench images rarely show a recognisable door or window (milestone 1: door / window IoU ≈ 0 for both segmenters), so the openings on the plans come mostly from the SegFormer labels of the demo panoramas and are not verified.
- **Demo rooms:** `results/figures/plan_v2_v3.png` shows the v2 plan next to the v3 plan for the six demo panoramas (`outputs/room360/<room>/v3/floorplan_v3.png/.svg/.dxf`). Bedroom (23.7 m², 2 beds, cabinets, double door), bathroom (12.3 m², bathtub, chair, cabinet) and kitchen (28.9 m²) read like architect plans. Failures: the open-plan dining room (74.7 m²) and contemporary living room (56 m²) are boxed around the neighbouring spaces too; the Mediterranean living room comes out as an 8.6 × 2.65 m strip. Milestone 5 targets these.
- **Change made here:** the first v3 plans of the demo rooms showed a kitchen of 2.15 × 5.3 m with no furniture: the box fit had taken the front of the kitchen units (labelled "wall") as the wall. The side fit now takes the farthest strong peak (milestone 2, step 2); milestones 2–4 were re-evaluated with it.
- Tables: `results/tables/plan_quality.csv`, `plan_quality_per_room.csv`, `plan_demo_v3.csv`.

### Panoramas that are one room (milestone 5 of PLAN_V3)
Code: `src/boxiness.py`, `generate_pano.ONE_ROOM_TEMPLATE / ONE_ROOM_NEGATIVE`, `pipeline_v3.generate_candidates`, `scripts/eval_one_room.py`.

1. **One-room prompt:** "360 panorama, interior of a single enclosed {room}, four walls around the camera, view from the centre of the room, photo, high quality"; the negative prompt adds corridor, hallway, open plan, multiple rooms, adjoining room, archway, open doorway, staircase, balcony.
2. **Boxiness score** of a candidate (DAP + SegFormer + box fit, 2.3 s): mean of the wall fit (share of the wall surface within 10 cm of a box wall), the enclosed share (1 − share of the view whose depth lies clearly beyond the box: openings into other spaces) and the detected sides / 4.
3. **Selection:** k candidates (seeds s … s + k − 1), the highest score is kept. In the app: slider "Candidates" (1–4, default 1) in the 360° options.

**Experiment:** SD 2.1 panorama model, 5 room types × 2 styles (scandinavian = dev, industrial = held-out) × 4 seeds, each with the current and the one-room template (same seeds): 80 panoramas. Decision rule fixed before running: one-room template if its dev score is higher and its dev CLIP is not lower by more than 0.5.

| Template | Boxiness dev / held-out | Wall fit (held-out) | View beyond the box (held-out) | Sides (held-out) | Median room area (held-out) | CLIP dev / held-out |
|---|---|---|---|---|---|---|
| Current | 0.844 / 0.798 | 0.56 | 3.0% | 3.45 | 25.9 m² | 23.3 / 21.8 |
| **One room (selected)** | **0.856 / 0.830** | **0.61** | 3.9% | **3.70** | **18.4 m²** | 23.3 / 22.1 |

| Best of k (one-room template, held-out) | Boxiness | Enclosed | Wall fit | Sides | CLIP | Extra time |
|---|---|---|---|---|---|---|
| k = 1 | 0.830 | 0.961 | 0.61 | 3.70 | 22.1 | – |
| k = 2 | 0.894 | 0.995 | 0.69 | 4.00 | 22.7 | +9.6 s |
| k = 4 | **0.919** | **0.998** | **0.76** | **4.00** | 23.4 | +28.7 s |

- **The template alone is a small effect, within noise:** paired over the same seeds, boxiness +0.012 ± 0.024 (dev) and +0.032 ± 0.033 (held-out), CLIP unchanged (+0.03 ± 0.41, +0.27 ± 0.46). The rooms do come out more compact (median area 18 vs. 26 m², −5.8 ± 3.0 m² paired), i.e. fewer open-plan spaces boxed together. Kept because it was chosen on dev and costs nothing.
- **Selection is the real lever:** best of 2 already gives four measured walls in every held-out room and lifts the wall fit from 0.61 to 0.69 (best of 4: 0.76) without lowering CLIP (22.1 → 23.4). Cost: 9.6 s per extra candidate (7.3 s generation + 2.3 s scoring).
- **Caveat:** the score prefers a certain "look": in the held-out figure the same seed (504, wooden ceiling, plain rectangular room) wins in 5 of 6 rows, so selection reduces variety. Dining rooms with several tables are still often open-plan.
- **App:** 360° Room now runs the v3 pipeline by default (v2 selectable for comparison) with the candidate slider; tested headlessly in all modes: v3 with 1 candidate 13.7 s, with 2 candidates 29.6 s, peak VRAM 5.9 GB; v2 15.2 s; Quick 6.2 s (2.9 GB); Layout-first 18.0 s (4.6 GB).
- Figure: `results/figures/oneroom_candidates.png` (held-out: 4 candidates per template, the kept one framed). Tables: `results/tables/oneroom_templates.csv`, `oneroom_selection.csv`, `oneroom_per_pano.csv`, `oneroom_decision.json`.

### Viewers (milestone 6 of PLAN_V3)
Code: `src/viewers.py`, `textured_mesh.export_glb(double_sided=...)`, `pipeline_v3.build / save`, `app/app.py`, `scripts/viewer_check.py`.

- **Dollhouse:** the v3 meshes are exported **single-sided** (glTF `doubleSided: false`). The shell's quads face inwards and the furniture solids outwards, so in any viewer the walls between the viewer and the room are back faces and disappear by themselves, while the far walls stay (the commercial "dollhouse" look); the ceiling is not exported. Neutral background (#e9e8e4). The material stays unlit: the panorama already contains the lighting, a second lighting pass would darken it twice.
- **Inside:** the inside mesh is the box shell **plus the observed surfaces of everything clearly in front of it** (furniture, but also a real wall standing in front of the fitted one), not the solids: from the centre it reproduces the panorama, and the closed shell behind leaves no cracks. The viewer background is the room's mean colour instead of white. (A first version with the solids looked crude from inside: big flat box faces right in front of the camera.)
- **Top view:** an orthographic ray-cast of the dollhouse straight down, in the orientation of the floor plan, shown next to the plan in the app and in `results/figures/plan_vs_topdown.png`; beds, tables and islands sit where the plan draws them.
- **Real browser:** Playwright 1.65 drove a **headed Chromium** (WebGL on the GPU) with `<model-viewer>` 3.5, the component the app uses, for the six demo rooms. Inside views: camera at the centre, azimuth 0/90/180/270°. To measure holes, the page background was set to pure magenta and the share of magenta pixels counted:

| Inside views (6 rooms × 4 directions) | Mean share of the view showing no surface | Worst view |
|---|---|---|
| v2 mesh | 0.34% | 2.0% |
| **v3 (shell + observed surfaces)** | **0.00%** | **0.00%** |

- Screenshots: `results/figures/viewer_inside.png` (v2 vs v3 inside, 3 rooms × 4 directions; v2 shows white specks at depth edges, v3 none) and `results/figures/viewer_dollhouse.png` (4 orbit angles: v2 shows fragments and walls sticking out, v3 a closed room with solid furniture and the near walls culled). All screenshots: `outputs/viewer_check/`. Table: `results/tables/viewer_gaps.csv`, `viewer_gaps_per_view.csv`.
- **Limitations:** furniture solids are boxes whose hidden faces repeat the visible side's texture, which is obvious in close dollhouse views; the inpainted floor under furniture shows smooth blotches in the top view. The orbit and zoom limits of the app's viewers were checked by setting camera attributes from a script, not by dragging with a mouse.

### Layout-first image quality (milestone 7 of PLAN_V3)
Code: `layout.proxy_parts / render_full(shapes=True)`, `generate_pano.load_controlnet_pipeline_sd21`, `generate_pano_controlled(end=...)`, `scripts/eval_layout_quality.py`.

1. **Shaped proxies** in the depth condition instead of boxes: bed = mattress + headboard, sofa / armchair = seat + back + arms, chair = seat + four legs + back, desk / tables = top + four legs (the back is the side facing the nearest wall).
2. **Doors and windows in the condition:** drawn as recesses (door 12 cm, window 25 cm behind the wall), so the depth map shows them.
3. **ControlNet strength** 1.0 / 0.75 / 0.5 × **step range** (all steps / first 60%).
4. **SD 2.1:** the SD 2.1 panorama model selected in PLAN_V2 milestone 2 is compatible with an SD 2.1 depth ControlNet (`thibaud/controlnet-sd21-depth-diffusers`, 0.73 GB; same UNet, 1024-d text embeddings), so it was tried with the same shaped conditions.
5. **img2img texture pass** (strength 0.3, no ControlNet) after the selected configuration.

The 40 bench layouts and prompts, dev = layout seeds 1–4, held-out = 5–8. Adherence is measured against each configuration's own layout rendering; quality by CLIP (8 crops per panorama) and KID / FID of the 160 crops of a configuration against the 500 MMIS hold-out images. Rule fixed before running: among the dev configurations with depth AbsRel ≤ 0.10, the highest CLIP (ties within 0.1 → lower KID).

| Dev layouts (20) | Depth AbsRel | Furniture IoU | Door / window IoU | mIoU | CLIP | KID ×10³ |
|---|---|---|---|---|---|---|
| Milestone 6 (boxes, SD 1.5, scale 1.0) | 0.060 | 0.42 | 0.00 / 0.00 | 0.46 | 18.0 | 114 ± 4 |
| Shapes, SD 1.5, scale 1.0 all steps | **0.044** | 0.45 | 0.40 / 0.12 | **0.51** | 19.1 | 104 ± 4 |
| Shapes, SD 1.5, scale 0.75, first 60% | 0.063 | 0.38 | 0.34 / 0.15 | 0.49 | 20.0 | 87 ± 3 |
| Shapes, SD 1.5, scale 0.5, all steps | 0.071 | 0.38 | 0.20 / 0.14 | 0.49 | 20.5 | 75 ± 3 |
| Shapes, SD 2.1, scale 1.0 all steps | 0.046 | 0.36 | 0.42 / 0.37 | 0.41 | 19.6 | 77 ± 3 |
| **Shapes, SD 2.1, scale 0.75, first 60% (selected)** | 0.055 | **0.48** | 0.39 / **0.45** | 0.42 | **20.6** | **67 ± 3** |
| Selected + img2img 0.3 | 0.057 | 0.50 | 0.35 / 0.44 | 0.42 | 20.5 | 69 ± 4 |

(all nine dev configurations: `results/tables/lq_summary.csv`, trade-off plot `results/figures/lq_tradeoff.png`)

| Held-out layouts (20) | Depth AbsRel | Furniture IoU | Door / window IoU | mIoU | CLIP | KID ×10³ | FID |
|---|---|---|---|---|---|---|---|
| Milestone 6 | 0.060 | 0.43 | 0.02 / 0.00 | **0.47** | 18.5 | 120 ± 4 | 192 |
| Shapes, SD 1.5, scale 1.0 | **0.050** | 0.47 | 0.22 / 0.10 | 0.50 | 19.2 | 107 ± 4 | 175 |
| **Selected (SD 2.1, shapes, 0.75, first 60%)** | 0.059 | 0.47 | **0.31 / 0.24** | 0.42 | **21.6** | **63 ± 3** | **139** |
| Selected + img2img 0.3 | 0.062 | **0.48** | 0.27 / 0.22 | 0.43 | 21.5 | 66 ± 3 | 139 |

- **Image quality is the big change:** with the SD 2.1 panorama model under the depth ControlNet, KID halves (120 → 63 ×10³), FID drops 192 → 139 and CLIP rises 18.5 → 21.6 (the 360° mode's own SD 2.1 panoramas scored 22.4 in PLAN_V2), while the layout is followed as well as before (depth AbsRel 0.059 vs. 0.060, furniture IoU 0.47 vs. 0.43). Beds get pillows and bedding, dining tables chairs, rooms have real windows and doors (`results/figures/lq_examples.png`).
- **Shaped proxies alone** (SD 1.5) already help adherence (AbsRel 0.050, furniture IoU 0.47) and make doors visible (IoU 0.02 → 0.22), but barely improve quality.
- **Strength / step range:** less ControlNet buys quality (dev KID 104 → 75 from scale 1.0 to 0.5) at the cost of adherence (AbsRel 0.044 → 0.071), a clean trade-off; applying it only for the first 60% of the steps is in between.
- **Negative:** the selected configuration recognises walls / floor / ceiling slightly worse (mIoU 0.47 → 0.42: wooden panelling and lighting coves confuse SegFormer). The **img2img pass** did not raise dev CLIP (20.6 → 20.5) and lowered adherence slightly, so it is **not used**.
- **App:** Layout-first now uses the shaped layout, the SD 2.1 panorama model + SD 2.1 depth ControlNet at scale 0.75 for the first 60% of the steps, and builds the mesh on the shaped (exact) geometry: 20.8 s per room, 4.8 GB peak VRAM.

### PLAN_V3 summary (before / after)
All numbers on held-out data (`results/tables/v3_summary.csv`, built by `scripts/v3_summary.py`):

| Milestone | Metric | v2 | v3 |
|---|---|---|---|
| 1 instances | instance F1 / precision / recall | 0.17 / 0.14 / 0.21 | **0.35 / 0.44 / 0.28** |
| 2 room box | walls measured (of 4) · corner error · planarity | 2.5 · 0.33 m · 7.6 cm | **3.85 · 0.25 m · 4.1 cm** |
| 2 room box | area error as predicted / camera-height scaled | **12.1%** / 6.6% | 12.6% / **4.9%** |
| 2 room box | flat pixels in dollhouse renders | **7.6%** | 10.8% |
| 3 furniture | F1 · precision · recall (BEV IoU ≥ 0.25) | 0.42 · 0.39 · **0.47** | **0.48 · 0.67** · 0.38 |
| 3 furniture | centre · long-side size · orientation error | 0.24 m · 30% · 5.3° | **0.20 m · 25% · 1.4°** |
| 4 floor plan | off-axis · hatched sides · overlapping pairs · furniture outside walls | 3.8° · 1.5 · 2.9 · 17.9% | **0° · 0.15 · 0.3 · 0.1%** |
| 5 one room | boxiness · walls measured · CLIP (current template ×1 → one-room, best of 4) | 0.80 · 3.45 · 21.8 | **0.92 · 4.00 · 23.4** |
| 6 viewers | inside view showing no surface (real browser) | 0.34% | **0.00%** |
| 7 layout-first | depth AbsRel · furniture IoU · CLIP · KID ×10³ | 0.060 · 0.43 · 18.5 · 120 | **0.059 · 0.47 · 21.6 · 63** |

Summary figures (panorama | v2 dollhouse | v3 dollhouse | v2 plan | v3 plan): `results/figures/v3_summary_<room>.png` for the six demo rooms and `v3_summary_overview.png`. Not improved (written down above): raw area error (DAP scale), flatter inpainted surfaces, lower furniture recall, door / window detection (recall 0.02 on the bench).

### Readable 2D design shots (milestone 1 of PLAN_V4)
Code: `src/design_shots.py`, `src/pipeline_v4.py`, `plan_v3.draw_views`, `viewers.pano_sphere`, `app/app.py`, `scripts/eval_design_shots.py`, `scripts/pano_viewer_check.py`.

The raw equirectangular panorama is distorted and hard to read, so the main 2D output of the 360° mode (v4) is now a set of normal interior photos cut out of it by exact perspective re-projection (no generation):
- **Camera:** at the panorama centre (DAP camera height, 1.12–1.29 m on the demo rooms), **level** in the gravity frame of the fitted room box (roll and pitch 0, vertical lines stay vertical), 1024 × 768, rendered from the Real-ESRGAN texture (2048 × 1024) with bicubic interpolation.
- **Wall views A–D:** facing the four box walls, 90° horizontal FOV (together they cover the horizon). A faces the top of the floor-plan drawing, then clockwise.
- **Hero view(s) H, H2:** every 5° of yaw (80° FOV) is scored on the predicted maps: furniture instances ≥ 50% inside the frame, distinct families, furniture / wall share, ceiling + floor beyond 45% of the frame (penalty), frame share of the room's main piece (bed, sofa, table, bathtub, island…) and median scene distance. A second hero is kept if it is ≥ 60° away and scores ≥ 80% of the first.
- **Weights chosen on the 20 development bench rooms** (3 888-combination grid) by a ground-truth objective that the score never sees: the layout's main piece ≥ 50% in view, then the number of layout furniture boxes ≥ 50% in view (`gt_inst.png`). Selected: `results/tables/shots_weights_selected.json`.
- **Plan:** the camera position and each shot's view cone with its letter (blue = wall views, orange = hero) are drawn on the v4 plan (PNG / SVG / DXF layer `VIEWS`); the gallery captions use the same letters.
- **360° viewer:** the panorama on an inward-facing sphere (`pano_sphere.glb`) in `<model-viewer>`, opened facing the hero view.

Hero selection vs. "always the first wall" (same 80° FOV), **20 held-out bench rooms** (`results/tables/shots_selection.csv`, paired differences with bootstrap 95% CI in `shots_selection_paired.csv`):

| View | Layout furniture ≥ 50% in view | Main piece in view | Predicted instances in view | Furniture + wall share of frame (pred / GT) |
|---|---|---|---|---|
| Baseline: first wall | 0.70 | 0.10 | 0.45 | 0.92 / 0.97 |
| Random direction (mean over yaws) | 0.77 | 0.09 | 0.48 | 0.90 / 0.94 |
| Hero, weights fixed before tuning | 1.30 | 0.25 | 1.75 | 0.92 / 0.94 |
| **Hero, dev-tuned weights (used)** | **1.35** | **0.25** | **1.70** | 0.90 / 0.91 |
| Oracle (best yaw by the layout GT) | 2.25 | 0.45 | 1.00 | 0.90 / 0.93 |

- Hero − baseline: layout furniture **+0.65** [0.00, +1.35] (better / equal / worse in 7 / 10 / 3 rooms); main piece +0.15 [−0.05, +0.40]; predicted instances +1.25 [+0.85, +1.70] (17 / 3 / 0). The furniture + wall share does not improve (0.92 → 0.90): the depth term prefers deeper views that show a little more floor and ceiling.
- Six demo rooms (`shots_demo.csv`, predicted maps only): instances in view 11 → 26 in total, main piece in view 2 → 4 of 6; 1.9 s per room for all shots.
- **Real browser:** the 360° viewer opened in headed Chromium (Playwright, `<model-viewer>` 3.5) matches the hero shot: NCC 0.92–0.997 for the six rooms, vs. ≤ 0.34 for a mirrored sign or the opposite direction (`results/tables/pano_viewer_check.csv`, `results/figures/pano_viewer_check.png`).
- Figures: `results/figures/shots_<room>.png` (hero + walls + plan with view cones), `shots_overview.png`, `shots_before_after.png` (raw panorama → hero shot).
- **Limitations:** the shots are as sharp as the panorama (a 90° view of a 2048-px panorama is upsampled about 2× — milestone 2); all shots share one camera position (the panorama centre: moving it would open disocclusion holes), and that camera sits at 1.1–1.3 m, a little below eye height; the hero still sometimes prefers a cluttered close-up (coastal bedroom: cabinets, the bed is in H2 and the wall views) because fragmented instances (cabinet doors) each count; the improvement over the baseline is modest against the oracle (1.35 vs. 2.25 pieces).

### A sharper panorama (milestone 2 of PLAN_V4)
Code: `src/pano_refine.py`, `pipeline_v4.sharpen`, `scripts/eval_pano_refine.py`.

**Measured first (detail budget):** the generated panorama is 1024 px wide = 2.8 px/deg; the v3 texture (Real-ESRGAN ×2 on the equirectangular image) 5.7 px/deg; a 1024-px design shot needs 8.9 px/deg at its centre (90° FOV) or 10.7 px/deg (80°). So the shots were upsampled ~1.6–2× from the texture, and the v3 shots had a mean Laplacian variance of 15.5 (dev rooms).

**Method:** 26 perspective views of the texture (75° FOV; 8 at pitch 0, 8 at ±42°, 2 poles; every sphere point covered, ~3 views per point), each 512² (no loss vs. the texture) → optional **img2img on the 512 view** (SD 1.5 at its native size, with or without the MMIS LoRA fused, same prompt + "sharp focus, high detail", fixed seed per view, 30 DDIM steps × strength, guidance 5; **low-frequency lock**: only the SD output's detail band above a 2-px Gaussian is kept) → **Real-ESRGAN ×2 per view** (undistorted perspective image) → **multi-band blend** (5-level Laplacian pyramids on the GPU, cos feather weights in normalised view coordinates, wrap-around padding so the left/right seam stays continuous) to **4096 × 2048** (11.4 px/deg). Blend 1.7 s; the round trip without refinement reproduces the texture at 45 dB PSNR.

**First attempt, negative:** img2img on the 1024² views (after upscaling) took 16–21 s per view (~8 min per room) and *smoothed* the views (SD 1.5 is outside its training resolution there) → moved before the upscaler.

Development rooms (10 bench rooms; 8 level shots per room, 80° FOV, 1024 × 768; `results/tables/pano_refine_dev.csv`):

| Configuration | Sharpness (Lap. var.) ↑ | BRISQUE ↓ | KID ×10³ ↓ (std 4.5) | CLIP ↑ | Edge F1 vs. input ↑ | Depth AbsRel vs. input ↓ | View overlap diff | s / room | VRAM GB |
|---|---|---|---|---|---|---|---|---|---|
| v3 texture (2048) | 15.5 | 49.6 | 110.5 | 17.62 | 1.00 | 0.012 | – | 0 | – |
| bicubic views | 14.0 | 50.2 | 111.4 | 17.61 | 0.98 | 0.015 | 0.62 | 3.6 | 2.0 |
| **Real-ESRGAN views** | **47.6** | 41.1 | 108.9 | 17.27 | 0.97 | 0.016 | 1.57 | 12.8 | 2.0 |
| img2img base 0.2 + ESRGAN | 28.4 | 41.1 | 100.3 | 17.65 | 0.95 | 0.022 | 2.91 | 65.6 | 6.0 |
| img2img base 0.3 + ESRGAN | 25.7 | 40.8 | 98.6 | 17.77 | 0.94 | 0.026 | 2.99 | 90.6 | 6.0 |
| img2img LoRA 0.2 + ESRGAN | 28.2 | 40.8 | 100.9 | 17.65 | 0.94 | 0.022 | 2.98 | 65.4 | 6.0 |
| **img2img LoRA 0.3 + ESRGAN (selected)** | 26.0 | **40.1** | 99.3 | **17.81** | 0.94 | 0.026 | 3.16 | 96.6 | 6.0 |

- **Selection rule (fixed before running):** among configurations within the drift guard (edge F1 ≥ 0.9 × ESRGAN's, depth AbsRel ≤ 2 × ESRGAN's + 0.01 — all passed), best mean rank of sharpness, BRISQUE, KID and CLIP → **img2img + MMIS LoRA, strength 0.3** (`pano_refine_decision.json`). So our LoRA re-enters the 360° mode by the rule, but honestly: **LoRA vs. no LoRA is within noise** (KID 99.3 vs 98.6, BRISQUE 40.1 vs 40.8, CLIP 17.81 vs 17.77).
- Held-out report (10 bench + 6 demo rooms, `pano_refine_report.csv`): v3 texture / ESRGAN views / selected — sharpness 18.9 / **52.1** / 30.1, BRISQUE 49.6 / 43.0 / 43.0, KID 75.0 / 76.0 / **69.4** (std 3.4), CLIP 18.95 / 18.97 / **19.35**, edge F1 1.00 / 0.97 / 0.95, depth AbsRel 0.011 / 0.014 / 0.018, 0 / 12.8 / 86 s. Demo rooms alone: sharpness 29.2 / 79.0 / 42.1.
- **What img2img does and does not do:** it makes the shots more photo-like (KID −7, CLIP +0.4, both about 2 std) but *not sharper* than Real-ESRGAN alone: SD at strength 0.3 smooths fine texture before the upscaler; neighbouring views disagree twice as much (overlap difference 3.2 vs 1.6 grey levels, hidden by the multi-band blend: boundary gradient ratio 1.01 vs 1.05) and depth drifts slightly more. Both refinements clearly beat the v3 texture (BRISQUE 50 → 41–43, less grain: compare `results/figures/pano_refine_crops.png`).
- **Used:** offline v4 runs use the selected configuration (demo rooms: `outputs/room360/<room>/v4/pano_4096_detail.png`, ESRGAN-only `pano_4096_esrgan.png`). In the **app** the img2img detail pass is an opt-in checkbox (+~75–90 s per room, peak 6.2 GB with the 360° models parked on the CPU); by default v4 sharpens with Real-ESRGAN views only (12.6 s), which gives the sharpest shots. The design shots and the 360° viewer use the 4096 panorama.
- Limitations: KID is computed at 256 px (MMIS resolution), so it sees content and style, not fine detail; "sharpness" (Laplacian variance) also rewards Real-ESRGAN's crisp but sometimes painted-looking texture; refined panoramas exist for the demo and bench rooms only (intermediate files, 1.4 GB, deleted after the tables were saved).

### A sharp, clean 3D view (milestone 3 of PLAN_V4)
Code: `src/room_v4.py`, `room_box.plane_texture/build_shell(texel_m, max_tex, band_m)`, `textured_mesh.export_glb(mipmaps, jpeg_quality)`, `pipeline_v4.build(hires=)`, `app.inside_html(yaw_deg)`, `scripts/eval_room_v4.py` (offline), `scripts/viewer_check_v4.py` (headed browser).

**Losses found in the v3 texture path:** (1) the shell textures were sampled at 1.5 cm per texel (cap 1024 px), ~3× coarser than the 4096 panorama gives at 3 m (≈ 5 mm); (2) texels just behind a furniture silhouette were inpainted, but the furniture surface ends on a coarse 0.7° pixel staircase, so from the centre the gaps showed inpainted wall instead of the panorama; (3) the GLB sampler had no mipmaps (minified floors sparkle); (4) one tall stacked atlas. Fixes: 4096 panorama, 5 mm texels (cap 4096), a 6 cm **silhouette band** that keeps the projected panorama colour, shelf-packed atlas (≤ 8192 wide; WebGL max here 16384), `LINEAR_MIPMAP_LINEAR`, JPEG q92.

**Stair-steps** (off-centre views): the furniture surface silhouette follows the depth-map pixel grid. Compared: stride 1 (vs 2), depth smoothing inside instances, Taubin along the camera rays (borders fixed), and **3D Taubin with border vertices smoothed along their border chain and UVs re-projected** from each vertex's direction (from the centre every vertex still shows its own panorama pixel). Only the last one removes the sawtooth; the others cannot move silhouettes.

Offline (exact ray casting, bilinear lookup, 2× supersampling), renders from the panorama centre at the design-shot poses vs the design shots; jaggedness = contour length / smoothed contour length of the furniture silhouettes seen 0.6 m behind the centre (`room_v4_dev.csv`, `room_v4_report.csv`):

| Held-out (5 bench + 6 demo rooms) | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Jaggedness ↓ | GLB MB | Triangles |
|---|---|---|---|---|---|---|
| v3 inside mesh | 28.5 | 0.915 | 0.124 | 1.183 | 1.6 | 46 k |
| 4096 texture + 5 mm texels | 32.9 | 0.975 | 0.039 | 1.183 | 2.3 | 46 k |
| + silhouette band | 35.2 | 0.981 | 0.032 | 1.183 | 2.3 | 46 k |
| + stride 1 | 37.4 | 0.984 | 0.028 | 1.180 | 5.3 | 191 k |
| + depth smoothing in instances | 37.8 | 0.985 | 0.028 | 1.182 | 5.3 | 191 k |
| + radial Taubin (borders fixed) | 37.4 | 0.984 | 0.028 | 1.180 | 5.3 | 191 k |
| **+ 3D Taubin, 30 it. (selected)** | **37.5** | **0.984** | **0.027** | **1.079** | 5.3 | 191 k |
| + bilateral denoise of the shell | 37.2 | 0.980 | 0.049 | 1.085 | 5.3 | 191 k |
| + NL-means denoise of the shell | 36.3 | 0.974 | 0.080 | 1.085 | 5.3 | 191 k |

- **Selection rule (dev rooms):** lowest jaggedness within 0.3 dB of the best centre PSNR → 3D Taubin 30; denoising only if it lowers grain with sharpness within 5 % and LPIPS within 10 % → **none** (both denoisers double or triple LPIPS; the LPIPS condition was added after a one-room smoke test, before the real run). `room_v4_selection.json`.
- **Grain:** the fine-noise estimate (Immerkær, flat wall pixels) stays tiny along the whole chain (generator 0.25–0.30, v3 texture 0.27–0.31, 4096 panorama 0.38–0.54, renders 0.18–0.28 grey levels) and the mid-band (DoG 1–4 px) energy is dominated by real texture (`room_v4_grain.csv`): the grain seen in the v3 viewer was not noise baked into the images but **sampling** — un-mipmapped minification and 1.5 cm texels magnified ~3×.
- **Real browser** (headed Chromium, `<model-viewer>` 3.5, six demo rooms × 5–6 poses, `viewer_v4_summary.csv`): v3 → v4 PSNR 25.0 → **28.4**, SSIM 0.860 → **0.921**, LPIPS 0.152 → **0.048**, colour error ΔE2000 2.77 → **1.77** (below the ~2.3 just-noticeable difference), no gaps in either. Tone mapping "neutral" vs "none": identical (PSNR 28.39 / 28.32, ΔE 1.771 / 1.773), so the viewer keeps the image colours; "neutral" stays. Mipmaps vs none at a floor pose against a 4× supersampled reference: PSNR 29.1 → 30.0, LPIPS 0.029 → 0.026 (`viewer_v4_sampling.csv`). Anisotropic filtering cannot be set through `<model-viewer>`/glTF (limitation).
- **Camera:** the inside viewer opens level (polar 90°) at the panorama centre (eye height), 5 cm from the centre, facing the hero view; screenshots match the hero shots (`results/figures/viewer_v4_opening.png`).
- **Size:** inside GLB 3.2–11.7 MB (v3 1.0–3.2), dollhouse 1.6–2.1 MB (`viewer_v4_sizes.csv`); target < 25 MB met. App: 360° v4 57 s cold / 32 s warm (sharpening 13 s, v4 meshes ~7 s), peak 6.4 GB; v3 12.5 s.
- Figures: `room_v4_offcentre.png` (shot | v3 | v4 from the centre | v3 | v4 0.6 m behind), `viewer_v4_inside.png`, `viewer_v4_opening.png`.
- **Limitations:** the browser numbers are lower than the offline ones (28.4 vs 37.5 dB) because the browser's pinhole and pixel grid are not identical to ours; off-centre, disoccluded areas behind furniture still show inpainted or band texture; furniture is still blocks in the dollhouse (milestone 4).

### Real furniture shapes (milestone 4 of PLAN_V4) — negative result for the shapes, positive for the relief tier
Code: `src/objects3d.py`, `pipeline_v4.add_objects / relief_mask`, `room_v4.build_meshes(block_solids, relief)`, `textured_mesh.export_glb(extra=)` (vertex-coloured object primitive), app slider, `scripts/eval_objects.py`.

**Model choice:** TripoSR (MIT, 1.56 GB) — 2–4 s per object, **2.36 GB** peak VRAM. Two fixes were needed to run it here: its compiled `torchmcubes` dependency was replaced by scikit-image marching cubes (same vertex convention), and its DINO ViT checkpoint keys were renamed for transformers 5 (weights unchanged). **Stable Fast 3D** was not usable (gated licence, no Hugging Face login on this machine, and compiled C++ extensions with no compiler installed); **Hunyuan3D-2mini** was not tried (23.5 GB repository; its texture stage needs a compiled rasterizer).

**Per instance:** perspective crop centred on the instance from the 4096 panorama (the panorama has one viewpoint, so the "best view" is the centred crop; FOV 1.3× the angular extent) → mask from the panoptic instance, refined by **GrabCut** at crop resolution and holes filled → occluded hull parts **inpainted** (Telea) → feathered cut-out on grey → TripoSR (256³ marching cubes, decimated to 8 k triangles) → mapped into the room facing the camera, **render-and-compare yaw** (every 15° + the 4 wall-aligned directions, +0.02 bonus for wall-aligned) with silhouette IoU against the instance mask (closer occluders ignored), scaled into the v3 solid's box (footprint and height: rests on the floor / hangs like the solid, which v3 already made collision-free) → vertices visible from the centre take the panorama colour. **Relief tier:** instances that v3 rejected (uncertain) are kept in the dollhouse as their observed surface.

**Choices on the 20 development rooms** (`objects_dev_threshold.csv`, `objects_classes_dev.csv`): the generated objects match the panorama silhouette **worse than the v3 blocks in every class** (dev means: cabinet 0.60 vs 0.74, bed 0.54 vs 0.64, counter 0.47 vs 0.68, table 0.57 vs 0.59, desk 0.40 vs 0.83; all objects 0.55 vs ~0.71). Rule-selected IoU threshold **0.7** (mean final IoU 0.71; only 15 % of dev instances keep the object) and block-only classes **bed, cabinet, counter** (`objects_selection.json`).

Held-out bench (20 rooms) and the six demo rooms (`objects_summary.csv`, `objects_per_room.csv`):

| | Held-out bench | Demo rooms |
|---|---|---|
| pieces: generated object / block / total | 3 / 58 / 61 | 3 / 34 / 37 |
| uncertain instances shown as relief (v3: dropped) | 93 | 62 |
| silhouette IoU from the centre, v3 → v4 | 0.657 → 0.658 | 0.640 → 0.636 |
| full-room re-render vs panorama: PSNR v3 → v4 (v4 without relief) | 24.40 → **26.17** (24.41) | 18.24 → **19.51** (18.26) |
| SSIM / LPIPS v3 → v4 | 0.922 → 0.931 / 0.070 → 0.063 | 0.819 → 0.854 / 0.137 → 0.118 |
| furniture found (layout boxes, IoU ≥ 0.25) per room: v3 → with relief | 2.05 → **2.60** of 5.45 | – |
| footprint IoU (unchanged: objects fill the v3 box) | 0.44 | – |
| facing vs layout (wall-adjacent pieces): plan rule / objects | 0.83 (33 pairs) / 0.33 (3 pairs, same pieces: rule 0.67) | – |
| plan symbol facing = object front | 0 / 3 | 1 / 2 |
| objects step per room / peak VRAM | 9.6 s / 2.36 GB | 19.0 s / 2.36 GB |

- **Reading:** single-view TripoSR objects from cropped, partly occluded panorama views do not fit the observed silhouettes as well as boxes fitted to the same masks, so the rule keeps almost all blocks; the whole full-room rendering gain comes from the **relief tier** (with relief removed, v4 equals v3). Facing from the generated shapes is not reliable (1 of 3 correct); the plan keeps its back-to-wall rule.
- **App:** slider "v4 furniture objects" (0–12, default 4, largest first, ~3 s each, objects cached per prompt + seed; the 360° models are parked on the CPU while TripoSR runs); below the threshold or for the block classes the block stays; relief is always on in v4. Measured: 80.6 s cold with 4 objects (13.1 s for the objects), 40.8 s warm (cache: 3.3 s), peak 6.4 GB.
- Figure: `results/figures/objects_dollhouse.png` (v3 vs v4 dollhouse, TripoSR inputs).
- **Limitations:** silhouette IoU from the single panorama viewpoint is the only shape check available (no 3D ground truth for generated furniture); relief surfaces are thin shells that can look like floating fragments from above.

### Remaining v3 weaknesses (milestone 5 of PLAN_V4)
Code: `room_box.inpaint` (new "tile", "patch_base", "tile_base"; "none"), `room_box.side_beyond_shares / mark_open_sides`, `pipeline_v3.build(open_sides=, opening_map=)` (off for v3), `plan_v3` open-side drawing, `instances.run_views / merge_views(fov, size)`, `room_v4.DEFAULTS["fill"]`, `scripts/eval_v4_m5.py`.

**1. Hidden floor / wall areas** (texels behind furniture in the 5 mm v4 shell textures). Compared: NS (v3), exemplar patch fill, **periodic tiling** (dominant repetition from the masked FFT autocorrelation, copy along it; exact on a synthetic tiled floor), and patch / tile detail on a smooth NS base. Synthetic holes in visible walls and floors (truth known) and the real hidden regions (no truth: texture-energy ratio = 1–4 px DoG energy inside the fill / in the visible plane, 1 = same texture; darkness = |fill mean − visible median| grey; BRISQUE). Held-out bench (`fill_summary.csv`):

| Method | Synthetic PSNR / SSIM | Real holes: energy ratio | darkness | BRISQUE |
|---|---|---|---|---|
| NS (v3) | 27.8 / 0.795 | 0.50 | 32.5 | 51.9 |
| **exemplar patch (selected)** | 27.3 / 0.785 | **0.91** | **24.5** | 45.0 |
| patch on NS base | 27.0 / 0.764 | 0.94 | 30.0 | 37.0 |
| periodic tile | 25.9 / 0.750 | 1.29 | 31.4 | 38.7 |
| tile on NS base | 26.4 / 0.735 | 1.23 | 30.0 | **36.7** |

Rule (dev): SSIM within 0.02 of NS on synthetic holes, then mean rank of |energy − 1|, darkness, BRISQUE on the real holes → **patch** (the tiling variants fail the SSIM guard: generated textures are rarely strictly periodic, so copied periods misalign). v4 shells now use it (`room_v4.DEFAULTS["fill"]`); figure `fill_examples.png`.

**2. Open-plan rooms.** v3's box sides sit on the *farthest* supported wall peak, so in open-plan panoramas the wall of the adjoining space became the room's wall (dining 74.7 m², living 56 m²). New: the box is also fitted with the main-wall rule (largest wall peak); a side whose main wall is ≥ 0.5 m closer and through which ≥ 15 % of the view goes clearly beyond it is **open**: drawn dashed with "open side" on the plan (no wall band, no door/window), placed at the main wall or — when furniture is seen beyond it — at the furniture extent (never cutting furniture). Threshold = lowest with ≤ 5 % false-open sides on the closed dev bench rooms (0.15; `open_sides_thresholds.csv`): false-open sides 0 % dev, 1.25 % held-out, area error unchanged (10.1 % median). Demo rooms (`open_sides_demo.csv`, `open_sides_demo.png`): open sides found in the contemporary living room (1), kitchen (2), dining room (1) and Mediterranean living room (2), none in the bedroom and bathroom. **Limitation:** the area only shrinks in one room (22.7 → 19.6 m²): in the others furniture is seen beyond the main wall (furniture of the adjoining space cannot be told apart), and a first version that cut the box at the main wall removed real furniture (kitchen island, dining table) from the plan, so it was rejected. Candidate default is now **3** in the app.

**3. Doors / windows on refined perspective views** — negative. Mask2Former on the 13 v3 view directions cut from the 4096 panorama at 1024 px, or on the 26 milestone-2 views, against v3 (640 px views of the 1024 panorama), held-out 44 layout openings (`doors_v4.csv`): recall 0.023 for all three, precision 0.053 → 0.056 / 0.059. The bench panoramas rarely show the layout's doors and windows at all, so resolution is not the bottleneck; v4 keeps the v3 detection.

App (headless): 360° v4 with 3 candidates and 4 objects 97 s cold, peak 6.4 GB; v3 14 s; Layout-first 20 s.

### Polish round (after PLAN_V4)
Code: `design_shots.MAIN_CLASSES / main_piece / pick_heroes(require_main)`, `src/shot_enhance.py`, `pipeline_v4.build(prompt=, shot_net=)`, app checkbox "sharp design shots", `scripts/eval_hero_v2.py`, `scripts/eval_shot_enhance.py`, `scripts/eval_objects_final.py`.

**1. Hero view shows the room's main piece.** Main classes per room type (bed; sofa; dining table; island / counter; bathtub / vanity); the main piece is the largest, least occluded instance of them (occlusion = closer instances on a ring around its mask). The hero must show at least half of the most of it that any yaw shows (relative, because a low bed close to a level camera at ~1.2 m never fits a frame completely), and a centring weight was tuned on dev (selected weight 0: centring did not help on dev). Bench, ground truth main piece = layout box 0 (`hero_v2_bench.csv`):

| | Dev: main-piece share in view / centred / layout pieces | Held-out: main-piece share / centred / layout pieces |
|---|---|---|
| before (milestone 1) | 0.312 / 0.334 / 2.15 | 0.281 / 0.149 / 1.35 |
| after (main piece) | 0.275 / 0.300 / 2.10 | **0.337 / 0.214 / 1.50** |

Mixed on dev, better on held-out. The main piece is found in 30 % (dev) / 45 % (held-out) of the bench rooms only (instance recall); elsewhere the hero is unchanged. Demo rooms (`hero_v2_demo.csv`, `results/figures/hero_v2_demo.png`): **coastal bedroom hero now shows the bed** (before: the cabinet wall), art-deco bathroom now shows the bathtub; living, dining and Mediterranean rooms keep their hero (it already showed the sofa / table); the kitchen has no detected island or counter instance, so it is unchanged.

**2. Sharper design shots** (perspective shots only, 1536 × 1152; demo rooms: hero + 4 walls, 10 held-out bench rooms: hero + wall A; `shot_enhance.csv`):

| Method | Sharpness bench / demo ↑ | BRISQUE bench / demo ↓ | Edge F1 vs. original shot ↑ | s / shot |
|---|---|---|---|---|
| shot cut at 1536 from the 4096 panorama (fast path) | 13.8 / 28.4 | 56.1 / 49.2 | 1.00 | 0 |
| from the img2img detail-pass panorama (demo) | – / 15.7 | – / 50.7 | 0.79 | 0 |
| **Real-ESRGAN on the 1024 shot (selected)** | **39.9 / 58.9** | **38.1 / 39.8** | 0.97 | 0.9 |
| SD 1.5 + ControlNet tile, strength 0.35 | 13.9 / 24.2 | 47.8 / 45.7 | 0.92 / 0.89 | 27.2 |
| SD 1.5 + ControlNet tile, strength 0.5 | 13.4 / 21.2 | 47.4 / 46.0 | 0.90 / 0.87 | 38.9 |

Rule (fixed before running): best sharpness and best BRISQUE among methods with edge F1 ≥ 0.85, BRISQUE ≥ 3 below the fast path → **Real-ESRGAN on the shot** is clearly better and is now the gallery default (checkbox; off = the fast 1024 shots). The tile ControlNet gives cleaner, more coherent texture (better BRISQUE) but not more measurable detail, at 30–40 s per shot (4.1 GB); the detail pass moves geometry (edge F1 0.79). Figure `shot_enhance_crops.png`. Download: `lllyasviel/control_v11f1e_sd15_tile` (1.38 GB, fp32 .bin; only used in this comparison).

**3. Last furniture attempt — final negative result.** Only the single largest piece per room; input = the instance-centred crop enhanced with the step-2 winner (Real-ESRGAN, 1024 px) and a clean cut-out (mask upsampled, GrabCut at 1024 px, holes filled, occlusions inpainted, feathered), then TripoSR and the same render-and-compare placement; paired with the milestone-4 input for the same instance (`objects_final.csv`, `objects_final_per_instance.csv`, `objects_final_inputs.png`):

| Silhouette IoU from the centre | Block (v3) | TripoSR, milestone-4 input | TripoSR, enhanced input | Enhanced beats block |
|---|---|---|---|---|
| Dev (19 rooms) | **0.712** | 0.511 | 0.509 | 16 % |
| Held-out (20 rooms) | **0.665** | 0.473 | 0.476 | 20 % |
| Demo (6 rooms) | **0.646** | 0.570 | 0.564 | 33 % |

The sharper input changes nothing (0.473 → 0.476 held-out) and the generated shape still loses clearly to the block, so by the rule fixed before the run this is recorded as the **final negative result** for single-view image-to-3D furniture in this project; no further attempts. (Cost: 1.6 s enhancement + 3.2 s TripoSR per object.)

App after the polish round: v4 with sharp shots 76 s (cold, incl. model loads) / fast 1024 shots 38.7 s, peak 6.4 GB; the six demo rooms and `v4_summary_<room>.png` were rebuilt with the new hero rule and the sharp shots.

### PLAN_V4 summary (before / after)
All numbers from `results/tables/v4_summary.csv` (built by `scripts/v4_summary.py` from the milestone tables; "data" says which rooms):

| Milestone | Metric | Data | v3 | v4 |
|---|---|---|---|---|
| 1 design shots | layout furniture >= 50% in the main 2D view (v3: first wall) | held-out bench | 0.700 | **1.350** |
| 1 design shots | main piece in the main 2D view (v3: first wall) | held-out bench | 0.100 | **0.250** |
| 1 design shots | predicted instances in the main 2D view (v3: first wall) | held-out bench | 0.450 | **1.700** |
| 2 sharper panorama | shot sharpness (Laplacian var.) (v4: i2i_lora_0.3) | held-out bench + demo | 18.9 | **30.1** |
| 2 sharper panorama | shot BRISQUE (v4: i2i_lora_0.3) | held-out bench + demo | 49.6 | **43.0** |
| 2 sharper panorama | shot KID x1e3 vs MMIS (v4: i2i_lora_0.3) | held-out bench + demo | 75.0 | **69.4** |
| 2 sharper panorama | shot CLIP (v4: i2i_lora_0.3) | held-out bench + demo | 19.0 | **19.4** |
| 2 sharper panorama | shot sharpness (v4 app default: ESRGAN views) | held-out bench + demo | 18.9 | **52.1** |
| 3 sharp 3D | inside render vs shot PSNR | held-out bench + demo (offline) | 28.5 | **37.5** |
| 3 sharp 3D | inside render vs shot SSIM | held-out bench + demo (offline) | 0.915 | **0.984** |
| 3 sharp 3D | inside render vs shot LPIPS | held-out bench + demo (offline) | 0.124 | **0.027** |
| 3 sharp 3D | furniture silhouette jaggedness | held-out bench + demo (offline) | 1.183 | **1.079** |
| 3 sharp 3D | inside GLB size (MB) | held-out bench + demo (offline) | 1.559 | 5.335 |
| 3 sharp 3D | browser render vs shot PSNR | demo rooms, headed Chromium | 25.0 | **28.4** |
| 3 sharp 3D | browser SSIM | demo rooms, headed Chromium | 0.860 | **0.921** |
| 3 sharp 3D | browser LPIPS | demo rooms, headed Chromium | 0.152 | **0.048** |
| 3 sharp 3D | browser colour error dE2000 | demo rooms, headed Chromium | 2.771 | **1.771** |
| 4 furniture | silhouette IoU from the centre | held-out bench | 0.657 | 0.658 |
| 4 furniture | full-room render vs panorama PSNR | held-out bench | 24.4 | **26.2** |
| 4 furniture | full-room render SSIM | held-out bench | 0.922 | **0.931** |
| 4 furniture | full-room render LPIPS | held-out bench | 0.070 | **0.063** |
| 4 furniture | furniture found per room (IoU >= 0.25), with relief | held-out bench | 2.050 | **2.600** |
| 4 furniture | share of pieces as generated objects | held-out bench | 0.000 | 0.049 |
| 5 weaknesses | hidden-area fill |texture energy ratio - 1| (v4: patch) | held-out bench | 0.503 | **0.405** |
| 5 weaknesses | hidden-area darkness (v4: patch) | held-out bench | 32.5 | **24.5** |
| 5 weaknesses | hidden-area BRISQUE (v4: patch) | held-out bench | 51.9 | **45.0** |
| 5 weaknesses | synthetic-hole SSIM (v4: patch) | held-out bench | 0.795 | 0.785 |
| 5 weaknesses | door / window recall (refined views) | held-out bench | 0.023 | 0.023 |
| 5 weaknesses | demo rooms with open sides marked | demo rooms | 0.000 | 4.000 |

23 of 27 comparable rows improve (bold). Not improved: inside GLB size (1.6 → 5.3 MB, within the 25 MB target), silhouette IoU of the furniture (generated objects rarely beat blocks), synthetic-hole SSIM (−0.01 for the texture-keeping fill) and door / window recall. Summary figures (hero shot, wall shots, plan with view cones, v3 / v4 dollhouse, v3 / v4 inside render): `results/figures/v4_summary_<room>.png` for the six demo rooms and `v4_summary_overview.png`.

### PLAN_V5: outputs that look good to a person
The owner's verdict on v4 (dining room, seed 44): the hero shot was a tilted close-up of plates, textures were painterly mush (Real-ESRGAN sharpened edges of a low-resolution panorama but added no detail), the camera stood among the furniture, and the inside 3D view tore (ribbons, noisy floor, holes). v5 pipeline (`src/pipeline_v5.py`; v4 stays callable):

```
prompt + "spacious room, photographed from near a wall, no close-ups"
  -> SDXL 1.0 + 360Redmond LoRA, 2048 x 1024, circular padding, CPU offload      (src/generate_pano_xl.py)
  -> 2 candidates (app) / 3 (evaluation): DAP + SegFormer, boxiness; cameras < 0.5 m from furniture rejected
  -> v4 room (Mask2Former, box, blocks, plan) + 4096 panorama (Real-ESRGAN per view)
  -> valid design shots: level, 85-90 deg; main piece 15-50 % of the frame, median distance > 1.5 m,
     < 15 % of the frame nearer than 0.8 m                                          (src/camera_v5.py, src/shots_v5.py)
  -> each shot RE-RENDERED: SD 1.5 + our MMIS LoRA + depth ControlNet img2img (768 x 576, strength 0.55)
     -> Real-ESRGAN 1536 x 1152                                                     (src/shot_render.py)
  -> Inside view = panorama viewer (WebGL2, offline, turn + zoom only)              (src/pano_viewer.py)
  -> dollhouse: furniture masked out of wall / floor textures, LaMa + bilateral; flat colour on unseen block faces
                                                                                    (src/dollhouse_v5.py)
Quick mode: 512 -> img2img 1024 (strength 0.4, LoRA) -> Real-ESRGAN                (src/quick_v5.py)
```

Rooms: 10 development (scandinavian / farmhouse), 10 held-out (industrial / bohemian), the six demo rooms; all choices made on the development rooms. Full table: `results/tables/v5_summary.csv` (`scripts/v5_summary.py`).

| Milestone | Metric | Data | v4 | v5 |
|---|---|---|---|---|
| 1 panorama source | view BRISQUE (SD 2.1 + ESRGAN → SDXL + 360Redmond) | held-out / demo | 34.7 / 38.8 | **26.1 / 28.2** |
| 1 panorama source | view CLIP | held-out / demo | 21.7 / 20.9 | **22.3 / 23.6** |
| 1 panorama source | view KID ×10³ vs MMIS | held-out / demo | **61.8 / 47.6** | 69.0 / 51.9 |
| 1 panorama source | boxiness | held-out / demo | **0.89 / 0.85** | 0.62 / 0.68 |
| 1 panorama source | s / panorama, peak VRAM, process RAM | demo | 9 s, 3.9 GB, 1.7 GB | 51 s, 5.9 GB, 10.1 GB |
| 2 camera | rooms whose hero passes the distance test | dev / held-out / demo | 0.30 / 0.20 / 0.50 | **0.80 / 0.50 / 0.67** |
| 2 camera | camera to nearest furniture (m) | dev / held-out / demo | 0.62 / 0.88 / 0.81 | **1.16 / 1.03 / 1.14** |
| 3 shot detail | shot BRISQUE (ESRGAN → re-render + LoRA) | held-out / demo | 22.7 / 28.6 | **20.4 / 23.4** |
| 3 shot detail | shot KID ×10³ vs MMIS | held-out / demo | 64.5 / 48.3 | **51.0 / 43.7** |
| 3 shot detail | shot CLIP | held-out / demo | 20.5 / 22.7 | **21.9 / 22.8** |
| 3 shot detail | LoRA effect, same re-render without → with LoRA: BRISQUE / KID | held-out | 21.1 / 56.6 | **20.4 / 51.0** |
| 3 shot detail | structure kept (edge F1 vs crop) | held-out | **0.96** | 0.56 |
| 4 inside view | pixels never seen from the centre at 0.5 m (mesh) vs panorama viewer | dev | 7.2 % | **0 %** |
| 4 inside view | browser: opening view vs hero shot NCC | demo, headed Chromium | – | **0.99** |
| 5 dollhouse | residual furniture on wall / floor textures | held-out / demo | 2.2 % / 3.0 % | **0.9 % / 1.5 %** |
| 5 dollhouse | flat-area noise | held-out / demo | 0.29 / 0.30 | **0.24 / 0.24** |
| 5 dollhouse | BRISQUE of wall / floor textures | held-out / demo | **43.6 / 46.2** | 52.0 / 56.0 |
| 6 Quick | BRISQUE / KID ×10³ (512 → hires 0.4 + ESRGAN) | held-out | 54.4 / 12.9 | **28.1 / 5.2** |
| 6 Quick | CLIP / seconds | held-out | **28.7 / 3.7 s** | 28.3 / 14.5 s |
| app | 360° request (v4 k = 3 vs v5 k = 2), peak VRAM, peak RAM | demo dining room | **69 s**, 6.4 GB, 8.6 GB | 212 s fresh (527 s right after a Quick request), 6.2 GB, 10.6 GB |

Decisions and negative results (details in `PROGRESS.md`): SDXL was adopted although the fixed mean-rank rule preferred the v4 source by 0.2 rank points (its Laplacian term rewards ESRGAN's over-sharpened edges; at 100 % the SDXL views show real texture, `results/figures/v5_pano_crops_dev.jpg`); the ProGamerGov SDXL 360 UNet makes empty rooms (not used). Area / clearance terms in the candidate score did not help (only the rejection rule is kept). Our MMIS LoRA clearly helps for the first time in the 360° mode: in the shot re-render it beats the same pipeline without it on BRISQUE, KID and CLIP on dev, held-out and demo. The depth-mesh inside view tears after 5 cm of walking (2 % threshold), so the default Inside view does not move. Dollhouse: furniture is gone from walls and floors, but very large unseen areas get a grey cast; two fixes tried in the self-review (colour matching, smooth base) were rejected.

Figures: before / after per demo room (v4 vs v5: hero, hero at 100 %, Inside, dollhouse; headed Chromium) `results/figures/v5_before_after_<room>.png` and `v5_before_after_overview.png`; Inside viewer `v5_inside_<room>.png`; shot re-render crops `v5_shots_crops.png`; panorama sources `v5_pano_views.png`, `v5_pano_crops_dev.jpg`; mesh walking limit `v5_viewer_mesh.png`; Quick hires `v5_quick_crops.png`.

### PLAN_V6: scene first, image second (default 360° mode)
The owner's verdict on v5 (dining room seed 44, coastal bedroom seed 22): bent lines, melted chairs, a split oversized table, glass walls / a sea view for "coastal", a 7 x 7 m room with a 3.9 m ceiling, a low camera touching furniture, two-piece dollhouses, an unreadable top-down, 221-237 s per room. Root cause: v5 generated an image first and then estimated the room from it. v6 reverses the order, as in Ctrl-Room (Fang et al., arXiv:2310.03602): **layout -> proxy 3D scene -> depth-conditioned generation**, so geometry, sizes, furniture, floor plan and cameras are known by construction (`src/pipeline_v6.py`; v5 stays callable):

```
prompt + seed -> layout by interior-design rules (room size per type, ceiling 2.6-3.0 m, one door, 1-2 windows,
                 wall-aligned pieces: bed + nightstands, table + chairs facing it, sofa facing TV unit, counter run...)
                                                                                     (src/layout_v6.py, 9 unit tests)
  -> proxy scene: shell with real openings, frames, fabric curtains, pendant / ceiling light, wall art,
     47 CC0 furniture models (Kenney, Poly Haven) fitted to the footprints         (src/assets_v6.py, src/scene_v6.py)
  -> CPU ray casting (Open3D): depth, normals, instance ids, any camera             (src/raycast_v6.py)
  -> SDXL + 360Redmond + depth ControlNet small (scale 0.9) on the proxy depth, 2048 x 1024, circular padding,
     style words -> materials + palette + floor, <= 77 CLIP tokens                 (src/pano_v6.py)
  -> window check: missing windows inpainted, invented windows removed (LaMa)      (src/window_fix_v6.py)
  -> cameras in the scene: hero / H2 from corners or the doorway, wall views A-D, 1.5 m, level with lens shift,
     validity from instance ids                                                    (src/cameras_v6.py)
  -> shots: panorama reprojected through the proxy (z-buffer) -> LaMa holes -> SD 1.5 + depth ControlNet img2img
     (strength 0.55) on the exact depth -> Real-ESRGAN 1536 x 1152                 (src/shots_v6.py)
  -> dollhouse (textured proxy, real openings, coloured furniture models) + top-down (src/dollhouse_v6.py)
  -> floor plan from the layout with every view cone                               (src/plan_v6.py)
```

| Milestone | Metric | Data | v5 | v6 |
|---|---|---|---|---|
| 1 scene | layout rule violations / missing required pieces | 1400 layouts | – | **0 / 0** |
| 2 panorama † | KID ×10³ vs MMIS hold-out | dev / held-out / demo | 70.2 / 69.0 / 51.9 | **50.2 / 66.0 / 45.5** |
| 2 panorama † | CLIP | dev / held-out / demo | **21.3 / 22.3 / 23.6** | 21.1 / 22.2 / 20.6 |
| 2 panorama † | depth agreement with the scene (δ1) | dev / held-out / demo | – | 0.97 / 0.99 / 0.99 |
| 2 panorama † | straight-line share / BRISQUE of views (same code) | demo | 0.34 / **40.9** | **0.49** / 43.9 |
| 2 panorama † | window share generated / scene | demo | (owner: "every wall glass") | 0.035 / 0.046 |
| 3 shots | valid shots (main group 15-50 %, near < 15 %, floor < 35 %) | demo | 0.23 | **36 / 36** |
| 3 shots | consistency with the panorama (ΔLab / LPIPS, co-visible) | dev | – | 4.6 / 0.15 |
| 3 shots | our LoRA vs none (same pipeline, s 0.55): KID / CLIP / BRISQUE | dev | – | 44.0 / 24.2 / 35.0 vs 53.5 / 23.9 / 32.9 |
| 4 dollhouse | furniture pieces = layout | demo rooms | coastal bedroom: 2 blocks | **6 / 6 rooms** |
| 4 dollhouse | residual furniture / noise / BRISQUE of wall + floor textures | demo | **1.5 % / 0.24 / 56.0** | 6.0 % / 0.52 / 57.5 |
| 4 plan | plan / shot agreement | 152 pairs | – | 73 % |
| 5 app | 360° request, fresh process; VRAM; RAM | dining 44 | 212 s; 6.2 GB; 10.6 GB | **128 s** (136 s with window repair); 6.5 GB; 11.2 GB |

† **v6 panorama metrics: measured before the final prompt order and window repair; not re-measured.** The shipped panorama (window phrase right after the room, window repair, extra-window removal) was not measured with these metrics. A post-freeze re-measurement was started and stopped (memory / disk limits, see `PROGRESS.md`). The panorama ranking rule (ControlNet small 0.9) was written after the sweep and ranked only the 5 dev rooms of that sweep; it is post-hoc and was not validated on held-out rooms.

**Final shipped panoramas, six demo rooms only (measured 2 Dec 2026, same code `scripts/eval_v6_pano.py`, `results/tables/v6_pano_final_demo_summary.csv`; n = 6, so KID / FID are noisy):** depth AbsRel / δ1 vs the proxy 0.035 / 0.991, furniture present 68 %, straight-line share 0.45, BRISQUE 41.7, seam ratio 0.77, CLIP 20.3, KID 49.6 ×10³, window share generated / proxy 0.060 / 0.046 (pre-final on the same rooms: 0.034 / 0.994, 64 %, 0.49, 43.9, 0.88, 20.6, 45.5, 0.035 / 0.046). Dev and held-out rooms remain not re-measured.

Decisions and negative results (details in `PROGRESS.md`): the ControlNet-mid and the T2I-Adapter lost to ControlNet-small 0.9 by mean rank on 5 dev rooms (post-hoc: the ranking rule was written after the sweep and not validated on held-out rooms); weaker conditioning split the 8-seat table into two tables; the depth condition had to be redesigned after looking at the first panoramas (window backdrop instead of a flat pane, fabric curtains instead of box pleats, a camera away from blank near walls); moving the window phrase forward in the prompt did not bring back painted-over windows (the repair does); a border-crop penalty for cameras made the wall views worse (reverted); IP-Adapter was not tested (disk floor). In the shots our LoRA ties with the no-LoRA pipeline on the rank (better KID at every strength, better CLIP at 0.35 and 0.55 but not at 0.45, softer) and the tie went to the no-LoRA config by the consistency priority. The milestone-2 metrics were measured before the final prompt order and window repair; not re-measured. Screens: `results/figures/v6_review_r13_<room>.png` (every view, headed Chromium), `v6_before_after_<room>.png` and `v6_before_after_overview.png`, `v6_scene_demo.png`, `v6_assets_sheet.png`, `v6_ui_*_arabic_locale.png`. Acceptance list: `PLAN_V6.md`.

### Demo modes (v6)
**360° Room** runs **v6, scene first** by default (toggle: image first = v5). Top: gallery of the design shots (H, H2, A-D; captions say whether each passes the framing test) next to the floor plan with every camera and view cone. Tabs: **Inside** (panorama viewer, opens towards the main furniture, offline), **Dollhouse** (textured scene, real furniture models; local model-viewer, offline), **Top-down** (orthographic, plan orientation), **Free orbit**. Analysis: the reprojected shots before re-rendering, panorama, depth condition, edges, segmentation. **Quick** keeps its Steps / CFG / hires options, shown only in Quick. Nothing loads at start; the app makes no Hub requests once the models are local.

### Demo modes (v5)
**360° Room** runs **v5** by default (switch v5 / v4 / v3 / v2). Top: gallery of the re-rendered design shots (1536 × 1152, hero first, captions say whether the view passes the distance test) next to the floor plan with view cones. Tabs: **Inside** (panorama viewer: drag to turn, scroll to zoom, double-click returns to the hero; works offline), **Dollhouse**, **Top-down**, **360° panorama**, **Experimental: walkable mesh** (the v4 depth mesh, at most 5 cm from the centre), free orbit. Analysis: the raw shot crops before re-rendering, panorama, depth, edges, segmentation. Candidates default 2 (~55 s per SDXL panorama). **Quick** has a hires pass checkbox (default on). App test `scripts/test_app_v5.py` (`results/tables/v5_app_test.csv`): Quick 31 s (4.6 GB), v5 212 s in a fresh process / 527 s right after a Quick request (6.2 GB VRAM, 10.6 GB RAM), v4 69 s; all pass.

### Demo modes (v4)
**360° Room** runs **v4** by default (pipeline switch v4 / v3 / v2; options: candidates (default 3), number of generated furniture objects (default 4), img2img detail pass). Page layout: design-shot gallery + floor plan with view cones on top, then the viewer tabs **Inside**, **Dollhouse**, **Top-down**, **360° panorama** (+ free orbit), then the Analysis section. The top of the page is a **gallery of design shots** (hero first, then A–D, captions with the plan letters; Quick and the other modes show their single image or panorama there) next to the **floor plan with view cones**; the viewer tabs are Inside, Dollhouse (+ top view), **360° panorama** (new) and Free orbit; the panorama itself is in the Analysis section. New download: the design shots + plan as a zip. Headless test: v4 one candidate 40.7 s including the first model loads, peak 5.9 GB; v3 15.1 s; Quick 13.0 s.

### Demo modes (v3)
The **360° Room** mode now runs the v3 pipeline by default (`app/app.py` → `src/pipeline_v3.py`); the "360° Room options" accordion has the **pipeline switch** (v3 / v2 for comparison) and the **Candidates** slider (1–4 panoramas, the most box-like one is kept). Outputs: the panorama, the architectural plan (PNG, SVG and **DXF** downloads), the inside viewer (background = the room's mean colour), the dollhouse viewer (single-sided, near walls culled, neutral background) with the **orthographic top view** next to it, and the free-orbit fallback. Mask2Former is parked on the CPU with the other large models when another mode is active. Headless test of all modes (one request each, after switching): v3 with 1 candidate 13.7 s, with 2 candidates 29.6 s, peak 5.9 GB VRAM; v2 15.2 s; Quick 6.2 s (2.9 GB); Layout-first 18.0 s (4.6 GB).

### Demo modes (v2)
`app/app.py` now has three modes (radio button): **Quick (single view)**, **360° Room** and **Layout-first**. 360° and layout-first show the panorama, the floor plan (360° plan / exact layout plan), an **inside** viewer (camera at the room centre, look around, move up to 1 m) and a **dollhouse** viewer (ceiling removed, orbit from above), with `gr.Model3D` as the offline fallback. Only the active mode's large models sit on the GPU. Measured peaks: Quick 2.9 GB, Layout-first 4.6 GB, 360° 5.5 GB (6.8 GB reserved). One request: Quick 7–9 s, 360° 17.5 s, Layout-first 17.9 s. Tested headlessly in all three modes with switching back and forth; the `<model-viewer>` inside / dollhouse modes have not been checked by hand in a browser yet.

### Visual Results
- Prompt → 2D image → edges → segmentation → depth → point cloud → mesh: `results/figures/pipeline_3d_results.png`
- Floor plans of the demo rooms: `results/figures/floorplan_demo.png`; NYU plans from GT vs. predicted depth: `results/figures/floorplan_nyu_examples.png`
- 360° panoramas (configurations, seam): `results/figures/pano_configs_grid.png`; super-resolution: `pano_sr_compare.png`
- Panoramic depth, method A vs. DAP: `results/figures/pano_depth_examples.png`
- Full-room mesh vs. single view (inside views, dollhouse): `results/figures/room3d_views.png`, `room3d_dollhouse.png`
- 360° floor plans next to the dollhouse: `results/figures/floorplan_360_overview.png`, `floorplan_360_<room>.png`
- Layout-first: `results/figures/layout_first.png`
- Poisson mesh vs. textured grid mesh: `results/figures/mesh_old_vs_new.png`, `results/figures/mesh_layers.png`
- Point cloud without / with refinement and cleaning: `results/figures/pointcloud_refinement.png`
- Relative vs. metric depth in 3D: `results/figures/depth_relative_vs_metric_3d.png`
- Before/after preprocessing examples: `results/figures/depth_preprocessing_steps.png`
- Edge and segmentation overlays: `results/figures/analysis_edges_segmentation.png`

---

## 9. Tech Stack

Python · PyTorch · HuggingFace Diffusers · PEFT · Transformers · OpenCV · scikit-image · Open3D · NumPy · Matplotlib · Gradio · Hugging Face Spaces · GitHub

---

## 10. Repository Structure

```
RoomGen3D/
├── README.md
├── RoomGen3D_Final.ipynb      # Full pipeline, step by step (course submission, executed)
├── PAPER_HANDOFF.md           # Facts and numbers for the IEEE paper
├── paper_assets/              # Paper figures (300 dpi) + CAPTIONS.md (scripts/make_paper_assets.py)
├── archive/                   # Files kept for the record, not part of the pipeline (see archive/README.md)
├── requirements.txt           # Pinned versions of the project .venv
├── src/
│   ├── data_cleaning.py       # Blur/exposure filtering
│   ├── preprocessing.py       # Denoise, CLAHE, sharpen, normalize
│   ├── analysis.py            # Canny, segmentation
│   ├── generate_2d.py         # SD + LoRA inference
│   ├── train_lora.py          # LoRA training
│   ├── depth.py               # Depth estimation + refinement
│   ├── reconstruct_3d.py      # Point cloud, Poisson mesh (comparison)
│   ├── textured_mesh.py       # Textured grid mesh, disocclusion filling, room planes
│   ├── floorplan.py           # Floor plan: gravity alignment, walls, furniture, doors/windows, drawing
│   ├── equirect.py            # Equirectangular geometry, perspective crops, seam ratio
│   ├── generate_pano.py       # 360° panoramas: circular padding, LoRAs / SD 2.1 panorama model, Real-ESRGAN
│   ├── pano_depth.py          # Panoramic depth: multi-view alignment (ours), DAP + wrap fix, wrap-aware filters
│   ├── room_mesh.py           # Full-room mesh from a panorama: wrap-around grid, poles, room box, dollhouse, ray casting
│   ├── pipeline_360.py        # 360° Room mode stages (used by the script and the demo)
│   ├── layout.py              # Layout-first: parametric room layouts, equirectangular depth / label rendering
│   ├── instances.py           # v3: Mask2Former panoptic on 13 views, cross-view instance merging, hybrid class map
│   ├── room_box.py            # v3: wall directions, per-side box fit, textured exact shell, texture-space inpainting
│   ├── furniture.py           # v3: furniture solids (cleaning, priors, wall snapping, overlaps, textured boxes)
│   ├── plan_v3.py             # v3: openings on walls, architectural plan drawing, PNG / SVG / DXF
│   ├── boxiness.py            # v3: "one closed room" score for candidate selection
│   ├── viewers.py             # v3: room colour, orthographic top view; v4: panorama sphere for the 360° viewer
│   ├── pipeline_v3.py         # v3 360° Room stages (comparison in the demo)
│   ├── design_shots.py        # v4: level perspective design shots (hero + wall views) from the panorama
│   ├── pano_refine.py         # v4: 4096 x 2048 panorama from refined perspective views (ESRGAN, img2img, multi-band blend)
│   ├── room_v4.py             # v4: sharp 3D (hires shell textures, silhouette band, 3D Taubin, packed atlas, mipmaps)
│   ├── objects3d.py           # v4: TripoSR furniture objects (crop, mask, inpaint, generate, render-and-compare)
│   ├── pipeline_v4.py         # v4 360° Room stages (comparison)
│   ├── pipeline_v5.py         # v5 360° Room stages (default in the demo, PLAN_V5)
│   ├── generate_pano_xl.py    # SDXL + 360° LoRA panoramas, 2048 x 1024, circular padding, CPU offload
│   ├── camera_v5.py / shots_v5.py  # camera clearance, candidate rejection, valid design shots
│   ├── shot_render.py         # shot re-rendering: SD 1.5 + MMIS LoRA + depth ControlNet img2img
│   ├── pano_viewer.py         # offline WebGL2 panorama viewer (Inside view)
│   ├── dollhouse_v5.py        # furniture-free plane textures (LaMa), flat-coloured hidden block faces
│   ├── quick_v5.py            # Quick-mode hires pass
│   ├── layout_v6.py           # v6 (default 360°): rule-based layouts (oriented, wall-aligned pieces, tests in tests/)
│   ├── assets_v6.py           # CC0 furniture library (Kenney + Poly Haven; assets/LICENSES.md, scripts/download_assets_v6.py)
│   ├── scene_v6.py            # proxy 3D scene: shell with real openings + fitted furniture models
│   ├── raycast_v6.py          # CPU ray casting (Open3D): depth, normals, instance ids, colours
│   ├── pano_v6.py             # SDXL + 360Redmond + depth ControlNet on the proxy depth; style words; token limits
│   ├── window_fix_v6.py       # missing windows inpainted, invented windows removed
│   ├── cameras_v6.py          # design-shot cameras placed in the scene (lens shift, validity from instance ids)
│   ├── shots_v6.py            # panorama reprojected through the proxy + depth-ControlNet re-render
│   ├── dollhouse_v6.py        # textured proxy dollhouse + orthographic top-down
│   ├── plan_v6.py             # floor plan drawn from the layout with every view cone
│   ├── pipeline_v6.py         # the v6 request (one GPU model at a time)
│   ├── views_v6.py, local_models.py   # aligned panorama views; local snapshot paths (no Hub requests)
│   └── memory.py              # RAM / VRAM helpers (free, wait_for_ram, PeakMonitor)
│   ├── pipeline.py            # End-to-end stages (used by the script and the demo)
│   └── evaluate.py            # FID, CLIP, AbsRel, RMSE, δ
├── scripts/                   # Long jobs: training, evaluations, run_pipeline.py, figures
├── app/
│   └── app.py                 # Gradio demo (2D + 3D viewer)
├── results/                   # Figures, tables, sample outputs
└── paper/                     # IEEE paper (Word + PDF)
```

---

## 11. Work Plan

| Phase | Week | Tasks | Deliverable |
|---|---|---|---|
| 1. Proposal | ≤ Week 8 | Title, team, roles, intro, problem, datasets | **Project proposal** |
| 2. Literature | Week 8–9 | Review text-to-image, monocular depth, 3D reconstruction, image enhancement papers | Related-work notes |
| 3. Data | Week 9 | Download MMIS subset + NYU Depth V2, cleaning, preprocessing | Clean dataset |
| 4. 2D model | Week 9–10 | Train LoRA, generate samples, FID/CLIP | Trained LoRA + results |
| 5. Depth & 3D | Week 10–11 | Depth estimation, refinement, point cloud, mesh | Working 3D pipeline |
| 6. Experiments | Week 11–12 | Ablation, robustness tests, model comparisons | Tables + figures |
| 7. Demo | Week 12 | Gradio app, deploy to HF Spaces | Live demo |
| 8. Paper | Week 12–13 | IEEE-format paper, similarity check | Paper (Word + PDF) + report |
| 9. Final | Week 13 | Clean notebook, slides | **Code + paper + slides** |

---

## 12. Paper Outline (IEEE Format)

1. **Introduction:** problem, relevance to DIP, proposed solution
2. **Goals & Objectives:** measurable objectives, techniques, evaluation criteria
3. **Related Work:** text-to-image, monocular depth, 3D reconstruction, image enhancement; gaps
4. **Data Acquisition & Preprocessing:** MMIS, NYU Depth V2, cleaning, preprocessing
5. **Image Processing & Model Development:** pipeline, LoRA training, depth, 3D
6. **Results, Discussion & Visualization:** metrics, ablation, comparisons, limitations
7. **Conclusion & Future Work**

---

## 13. Objectives (Measurable)

1. Train a LoRA that improves FID and CLIP Score over vanilla SD v1.5. *Status: FID 64.5 → 54.6 and KID 19.1 → 10.2 ×10³ (met). CLIP 27.9 → 27.0 (not met; see section 8).*
2. Show that preprocessing reduces depth error (AbsRel/RMSE) on NYU Depth V2. *Status: not met. On clean images every preprocessing step is neutral or slightly worse for both models (Depth Anything AbsRel 0.0546 raw vs. 0.0563 full). The noise-gated pipeline leaves clean images unchanged, so it avoids the loss but gives no gain; see section 8.*
3. Show that preprocessing improves robustness under noise, blur, and low light. *Status: partly met, for strong noise only. The full pipeline (denoise + CLAHE + unsharp) is worse than raw in 12 of 14 degraded cases. The noise-gated pipeline, selected on the NYU train split and evaluated once on the test split, recovers 49% (σ=25) and 59% (σ=50) of the AbsRel damage for Depth Anything and 14% / 16% for MiDaS. It changes nothing under σ=15 noise, motion blur and moderate low light, and is mixed in severe low light (+6% Depth Anything, −3% MiDaS).*
4. Produce a 3D mesh from any generated design in under ~1 minute on a GPU. *Status: met. 5.4 s per prompt on average (max 6.0 s) over six prompts, 2.7 GB peak VRAM; see section 8.*
5. Deploy a public demo showing 2D and 3D outputs side by side. *Status: the Gradio demo runs locally (`app/app.py`, three modes); not deployed yet.*

Version 2 (PLAN_V2.md):

6. Replace the depth heat map by a measured floor plan. *Status: met. Plans with walls, doors, windows, furniture and dimensions in all modes; on NYU the plan from predicted depth has walls 16% too long (median) and furniture IoU 0.25 against the plan from ground-truth depth, 0.51 after fixing the global scale.*
7. Build the whole room, not a relief. *Status: met. 360° mode: 0.4% of the view empty from the room centre (single view 89.7%), 0.7% at 1 m off-centre; 16.8 s per room, 5.5 GB peak VRAM. Every 360° floor plan is closed (6/6). Our MMIS LoRA does not carry over to panoramas (negative result), so the 360° mode uses another generator.*
8. Make the geometry exact by generating the layout first. *Status: met as an experiment. The generated panoramas follow the layout (depth AbsRel 0.062, furniture IoU 0.45, vs. 0.227 and 0.07 without conditioning) and the 3D is exact, at the cost of image quality (CLIP 21.2 → 18.6). Kept as a separate mode; the 360° mode stays the default.*

Version 3 (PLAN_V3.md):

9. Turn the 360° room into a clean box room with solid furniture. *Status: met on the layout-first bench (40 rooms, held-out half): 3.85 of 4 walls measured (v2 2.5), corner error 0.25 m (0.33), wall planarity 4.1 cm (7.6), furniture F1 0.48 (0.42) with orientation error 1.4° (5.3°); the area error as predicted is not better (12.6% vs. 12.1%, DAP scale).*
10. A readable floor plan. *Status: met: axis-aligned, symbols, collision-free labels, PNG/SVG/DXF; overlapping furniture 2.9 → 0.3 pairs per plan, furniture outside the walls 17.9% → 0.1%. Doors / windows are not detected reliably (recall 0.02 on the bench).*
11. Better layout-first images. *Status: met: KID 120 → 63 ×10³, CLIP 18.5 → 21.6 at unchanged adherence (SD 2.1 panorama model + SD 2.1 depth ControlNet, shaped proxies).*

Version 4 (PLAN_V4.md):

12. Readable 2D design shots instead of the raw panorama. *Status: met: level perspective hero + wall views; on the held-out bench the hero view holds 1.35 layout furniture pieces vs 0.70 for "always the first wall" (CI [0.00, +1.35]); view cones on the plan; 360° viewer opens facing the hero.*
13. A sharper panorama. *Status: met: 4096 × 2048 from 26 refined views; shot sharpness 18.9 → 52.1 (ESRGAN views, app default), BRISQUE 49.6 → 43.0; the rule-selected img2img + MMIS LoRA pass is more photo-like (KID 75 → 69) but not sharper; our LoRA re-enters the 360° mode only through this optional pass, and LoRA vs. no LoRA is within noise.*
14. A sharp, clean 3D view. *Status: met: inside renders vs. design shots PSNR 28.5 → 37.5 dB offline, 25.0 → 28.4 dB in a real browser, ΔE 2.8 → 1.8; stair-steps removed (jaggedness 1.18 → 1.08); grain traced to sampling (mipmaps added).*
15. Real furniture shapes. *Status: not met: TripoSR objects fit the panorama silhouettes worse than blocks in every class (dev 0.55 vs 0.71), so only 5 % of held-out pieces use them; the relief tier for uncertain instances improves the full-room render (PSNR 24.4 → 26.2) and recall (2.05 → 2.60 pieces per room).*
16. Remaining v3 weaknesses. *Status: partly met: hidden-area fill keeps texture (energy ratio 0.50 → 0.91, BRISQUE 51.9 → 45.0); open sides are detected and drawn (4 of 6 demo rooms) but the area rarely shrinks; door / window recall unchanged (0.02).*

Version 5 (PLAN_V5.md):

17. A better panorama source. *Status: met by eye, not by the pre-fixed rule: SDXL + 360Redmond at 2048 x 1024 runs in 8 GB VRAM / 16 GB RAM; BRISQUE 34.7 -> 26.1 and CLIP 21.7 -> 22.3 on held-out views, but KID vs MMIS 61.8 -> 69.0 and boxiness 0.89 -> 0.62 are worse, and it is 6x slower.*
18. Shots from a distance. *Status: met: rooms whose hero passes the distance test 0.30 -> 0.80 (dev), 0.20 -> 0.50 (held-out), 0.50 -> 0.67 (demo).*
19. Real detail in the design shots. *Status: met: re-rendering with SD 1.5 + MMIS LoRA + depth ControlNet: held-out BRISQUE 22.7 -> 20.4, KID 64.5 -> 51.0, CLIP 20.5 -> 21.9 vs Real-ESRGAN only; the LoRA beats no LoRA on all three; structure moves more (edge F1 0.56).*
20. An inside view without tearing. *Status: met: panorama viewer (0 % unseen pixels, opens on the hero, NCC 0.99 in Chromium); the depth mesh would show 2 % holes after 5 cm.*
21. A clean dollhouse. *Status: partly met: residual furniture on wall / floor textures 2.2 % -> 0.9 %, noise 0.29 -> 0.24 (held-out); large unseen areas look grey, BRISQUE worse (43.6 -> 52.0).*
22. Quick mode hires. *Status: met: BRISQUE 54.4 -> 28.1, KID 12.9 -> 5.2 (held-out), CLIP -0.4, 4x slower.*

---

## 14. Limitations

- In Quick mode the 3D comes from a **single view**, so hidden areas (behind furniture, other walls) are not reconstructed. The 360° Room mode builds the whole room, but from one viewpoint: surfaces hidden from the panorama centre are only filled by the background band and the rectangular room box.
- The **floor plan** of a single view is never a closed room (0 of 654 NYU views); furniture behind the visible face is completed from class priors, and sizes carry the depth model's scale error (wall lengths +16% median on NYU). The 360° plan is always closed, but as a rectangle: open-plan and L-shaped rooms are boxed, and most sides are inferred from the floor extent because walls hidden behind furniture are not detected.
- An **isometric cutaway mode** (prompting for a corner view from above on a plain white background, so that fewer regions are hidden) was tried with base SD v1.5 and with the LoRA at strength 1.0 and 0.5 on the six demo prompts and dropped: only four of six images got the corner view, five of six had no plain background to remove, and the room style was mostly lost.
- Depth from generated images has **no ground truth**, so depth accuracy is measured on NYU Depth V2 only; for panoramas only plausibility checks (and the layout-first adherence) are available, since no licensed real RGB-D panorama set was used.
- The **360° mode does not use our MMIS LoRA** (it did not help on panoramas), and the panorama model sometimes repeats large furniture. **Layout-first** gives exact geometry but box-shaped furniture and weaker styles.
- The 360° room box and plan are rectangles; open-plan and L-shaped rooms are boxed too large.
- **v3 (PLAN_V3):** the room is always one rectangle and the furniture always boxes (hidden faces repeat the visible side's texture); hidden wall / floor regions are inpainted smoothly (Navier–Stokes was chosen by SSIM; the patch fill keeps more texture). Doors and windows are rarely found on generated images. The box fit takes the farthest strong wall peak, which fixes rooms cut by furniture fronts but boxes open-plan panoramas around the neighbouring spaces (dining 74.7 m²). All v3 numbers come from layout-conditioned panoramas whose images follow the layout only approximately; the selection of the best of k panoramas favours one "look" and reduces variety.
- **v4 (PLAN_V4):** all design shots and the inside view share one camera (the panorama centre, ~1.2 m high); moving it would open disocclusion holes. The hero choice is better than a fixed wall but far from the oracle (1.35 vs 2.25 pieces). Generated 3D furniture (TripoSR, single cropped view) does not beat boxes, so the dollhouse is still mostly blocks plus relief shells that can look like floating fragments. Open-plan rooms are now marked "open" but stay large, because furniture seen in the adjoining space cannot be assigned. Doors and windows remain rarely detected. The img2img detail pass costs ~75–90 s per room. Real-browser numbers come from scripted camera poses, not mouse interaction.
- **v5 (PLAN_V5):** the 360° mode needs ~3.5 min per room (two SDXL candidates) and ~11 GB of RAM, so every other model is unloaded first; right after another request it can take ~9 min (RAM pressure). SDXL rooms are less box-like and repeat furniture (several beds / tables); the camera stays at the panorama height (~1.0-1.1 m), and walking in the 3D room is not possible (the mesh tears after 5 cm). Re-rendered shots invent small content (glassware, ceiling shapes) where the depth allows. The dollhouse is clean of smeared furniture, but most of each floor / wall is unseen from one viewpoint and its LaMa fill looks grey; rejected furniture (e.g. the bathroom's bathtub) is missing.
- **v6 (PLAN_V6):** layouts come from rules and a fixed library of 47 CC0 furniture models, so variety is lower than free generation: every bedroom has a bed against a wall with two nightstands, every dining table is rectangular with chairs on its long sides, and a style can only choose among 1-4 models per class (low-poly Kenney models for kitchens and bathrooms). The panorama follows the scene's depth but repaints materials freely: small pieces (toilet, stove, vanity) are drawn poorly or not at all (plan / shot agreement 73 %), the panorama model sometimes paints windows over or invents new ones (repaired afterwards, +9-18 s), and in dense rooms foreground chairs are cut by the frame. The camera of the Inside view stays at one point (rotation only); in rooms whose free floor is near a wall, two of the four directions face a near wall. 42 % of the dollhouse wall / floor area is never seen from the panorama and is synthesised (quilted floor, smooth walls), and the dollhouse texture measures of v5 (residual furniture, noise, BRISQUE) are worse because real wall texture and wall art are kept. A room still needs ~2.2 min and ~11 GB of RAM.
- Training on a subset of MMIS due to compute limits.
- The 3D stage uses a metric depth model, but its absolute scale is only approximate (AbsRel 0.22 without alignment on NYU), and the camera field of view (60°) is assumed, so sizes in the 3D model are rough.
- Classical preprocessing did **not** improve depth accuracy on clean NYU Depth V2 images: modern depth networks are already robust to moderate noise, blur and low light. Only noise-gated denoising helps, and only under strong noise (σ ≥ 25); nothing tested helps against blur. Depth refinement gives a cleaner point cloud (fewer flying pixels) but not a lower depth error.

## 15. Future Work

- A panorama LoRA trained on MMIS-style interiors (our 2D LoRA does not transfer to equirectangular images)
- Text-guided editing of individual furniture items
- Metric-scale depth for real measurements
- AR/VR export

---

## 16. Submission Checklist (Week 13)

- [ ] Paper (Word + PDF) in IEEE format, template source cited in footnote
- [ ] Plagiarism/similarity report
- [x] Jupyter notebook: clean, commented, logical order (`RoomGen3D_Final.ipynb`)
- [x] Paper handoff with all results (`PAPER_HANDOFF.md`, `paper_assets/`)
- [ ] PowerPoint slides
- [ ] Project title + team members on every file
