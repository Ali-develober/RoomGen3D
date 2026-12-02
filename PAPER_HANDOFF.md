# RoomGen3D — Paper handoff (for the IEEE paper writer)

Self-contained facts for writing the ARTI 403 IEEE paper. **Every number below was measured in this project** and its source
table / script is named; nothing is estimated. Where something was not measured it says **NOT MEASURED**. Numbers computed
for this handoff on 2 Dec 2026 are marked **(new, 2 Dec 2026)**.

- Project: *RoomGen3D: Text-Driven 2D & 3D Interior Design Generation with Image-Processing Enhancement*
- Course: ARTI 403 – Image Processing, Imam Abdulrahman Bin Faisal University
- Team: Ali Jafar Altaweel (2240006456, team leader), Danyal Salman Alhashem (2240002713), Mohammed Moayed Alqurini (2240007325), Danial Adel Alsaeed (2240007144), Fadhel Abbas Al Asaad (2240002437), Hussain Aman AlHashem (2240006192)
- Code: https://github.com/Ali-develober/RoomGen3D (pipeline frozen at git tag `v6-final`; submission tag `submission`)
- Figures: `paper_assets/` (16 PNGs, 300 dpi, captions in `paper_assets/CAPTIONS.md`)

**Caveats the paper must keep** (details in the sections):
1. The final 360° panorama configuration (SDXL depth ControlNet *small*, scale 0.9) was chosen by a ranking rule written
   *after* the sweep, on the same 5 development rooms it ranked (post-hoc), and was never validated on held-out rooms.
2. The v6 panorama metrics on dev / held-out rooms were measured *before* the final prompt order and the window repair and
   were not re-measured; only the 6 demo rooms were re-measured on the final outputs (new, 2 Dec 2026, n = 6).
3. Generated scenes have no ground truth: depth accuracy is measured on NYU Depth V2 only; 360° geometry numbers are
   plausibility checks or agreement with the layout the image was conditioned on.
4. The MMIS LoRA is used in the final system only in the Quick (single-image) mode; the final 360° mode does not use it
   (rule-selected "no LoRA" for the design shots; it did not help panoramas in v2).

---

## 1. Problem and motivation

Visualising an interior-design idea normally requires a designer or 3D software skills, and text-to-image models produce only
a flat picture without spatial structure: no consistent room size, no floor plan, no way to look around. Single-image 3D
reconstruction from such pictures depends on monocular depth, which is sensitive to image quality (noise, blur, low light)
and has an unknown scale. RoomGen3D turns a text prompt ("a coastal style bedroom") into a 2D interior design, a 360°
panorama, an explorable 3D room (inside view and dollhouse) and a dimensioned floor plan on one 8 GB laptop GPU, and it
measures where classical image-processing techniques (denoising, CLAHE, sharpening, edge-aware filtering, morphology,
projections) actually help the deep models and where they do not.

---

## 2. Final pipeline (tag `v6-final`)

Two modes, both in the Gradio app (`app/app.py`).

### 2.1 360° Room mode (default; "v6, scene first") — `src/pipeline_v6.py`

| # | Stage | Model / method (exact) | Key parameters | Input → output | Code |
|---|---|---|---|---|---|
| 1 | Prompt parsing | rule-based | room type ∈ {bedroom, living room, kitchen, dining room, bathroom}; style from 14 known words | text → (room, style) | `layout_v6.parse_prompt` |
| 2 | Layout | rule-based generator, seeded; best of ≤ 20 derived seeds (score = 10·violations + missing pieces) | room W×D ranges: bedroom 3.4–4.6 × 3.6–5.0 m, living 4.0–5.2 × 4.4–5.8, kitchen 3.2–4.4 × 3.6–5.0, dining 3.6–4.8 × 3.8–5.2, bathroom 2.4–3.0 × 2.8–3.6; ceiling 2.6–3.0 m; door 0.9 × 2.1 m + 1.0 m swing zone; 1–2 windows 1.0–1.5 m; gap 5 cm; walking path 0.6 m; access strip 0.45 m; pieces > 1.0 m never in front of openings; yaw ∈ {0, 90, 180, 270}; panorama camera at 1.5 m, ≥ 0.5 m from furniture and walls | (room, style, seed) → layout JSON | `src/layout_v6.py` (9 unit tests, `tests/test_layout_v6.py`) |
| 3 | Proxy 3D scene | 47 CC0 models (14 Kenney Furniture Kit 2.0, 33 Poly Haven, 23 classes, 1–4 per class chosen by style) fitted to the footprints | per-axis scale ratio ≤ 1.2; shell with real door / window openings (15 cm reveals, window frame 10 cm behind the wall, backdrop 3 m outside), fabric curtains (4 cm folds), pendant / ceiling light, wall art | layout → triangle meshes | `src/assets_v6.py`, `src/scene_v6.py` |
| 4 | Ray casting | Open3D `RaycastingScene` (CPU) | equirectangular 2048×1024 (0.50 s), perspective 768×576 (0.071 s) | scene → distance, normals, instance ids, colours | `src/raycast_v6.py` |
| 5 | Depth condition | inverse depth, 0.5–99.5 percentile → 0–255 | — | distance → 2048×1024 control image | `scene_v6.depth_control` |
| 6 | Panorama | SDXL base 1.0 (`stabilityai/stable-diffusion-xl-base-1.0`, fp16) + VAE `madebyollin/sdxl-vae-fp16-fix` + 360Redmond LoRA (`artificialguybr/360Redmond`, View360.safetensors, fused at 1.0) + ControlNet `diffusers/controlnet-depth-sdxl-1.0-small` | DPM-Solver++ multistep, Karras sigmas, **25 steps**, **CFG 7.0**, ControlNet scale **0.9** for all steps, **2048×1024**, seed = user seed (CPU generator), circular x-padding in UNet, VAE and ControlNet, model CPU offload, prompt and negative ≤ 77 CLIP tokens (asserted); style word → materials + palette + floor words | control + prompt → panorama | `src/pano_v6.py` |
| 7 | Window check | SegFormer-B2 ADE20K (`nvidia/segformer-b2-finetuned-ade-512-512`) on the panorama | window presence = share of the proxy's window pixels labelled window / curtain / sky; repair if < 0.5 | panorama → presence, extra-window count | `pipeline_v6.window_presence / extra_windows` |
| 8 | Window repair | missing windows: SD 1.5 + depth ControlNet inpainting (30 steps, CFG 7.0, strength 1.0) on the window + curtain mask dilated 13 px, feathered paste-back; invented windows (≥ 0.2 % of the panorama, touching no proxy window): LaMa (`big-lama` TorchScript) with a 35 px dilated mask | +9–18 s when triggered | panorama → repaired panorama | `src/window_fix_v6.py` |
| 9 | Cameras | placed in the scene: hero H from the 4 corners (0.45 m from both walls) or 0.6 m inside the door, H2 > 1 m from H, wall views A–D | eye height 1.5 m, level, hFOV 70/75/80°, vertical lens shift 0 / 15 / 25 % of the image height, yaw swept ±25°; validity: main group 15–50 % of the frame (hero), < 15 % nearer than 0.8 m, < 35 % floor | scene → 6 cameras | `src/cameras_v6.py` |
| 10 | Design shots | panorama reprojected through the proxy (z-buffer) → holes by LaMa → SD 1.5 (`stable-diffusion-v1-5/stable-diffusion-v1-5`) + ControlNet `lllyasviel/control_v11f1p_sd15_depth` img2img on the exact proxy depth → Real-ESRGAN ×2 | 768×576, DDIM **30 steps**, CFG **6.0**, ControlNet scale **0.8**, strength **0.55**, **no LoRA** (rule-selected), seed + shot index; output **1536×1152** | panorama + cameras → 6 shots | `src/shots_v6.py`, `src/shot_render.py` |
| 11 | Panorama upscale | Real-ESRGAN x2plus (own RRDBNet implementation, 23 RRDB blocks, tiled, wrap-padded) | → **4096×2048** | Inside viewer texture | `generate_pano.esrgan_upscale` |
| 12 | Dollhouse | textured proxy: wall / floor texels (100 / m) take the panorama colour if visible from the panorama centre (z-buffer) **and** SegFormer agrees; floor > 55° below the horizon and highlights (> 1.2 × median luminance + 8-texel fringe) treated as unseen; unseen floor = image quilting (Efros–Freeman, 48 px patches, 12 px overlap, 300 candidates) with Lab mean/std matching; unseen wall = normalised convolution (σ 0.6 m); furniture meshes subdivided to 4 cm and vertex-coloured | glTF `.glb`; orthographic top-down ≥ 1024 px | `src/dollhouse_v6.py` |
| 13 | Floor plan | drawn from the layout (class symbols, door swing, windows, overall dimensions, 2 m scale bar, label collision avoidance, every camera with its view cone) | PNG + SVG | `src/plan_v6.py` |
| 14 | Inside viewer | offline WebGL2 panorama viewer, opens towards the main furniture group | — | `src/pano_viewer.py` |

One GPU model is loaded at a time and freed before the next (`src/memory.py`); per request: one SDXL load and one SD 1.5 load.

### 2.2 Quick mode (single image) — `src/pipeline.py`, `src/quick_v5.py`

| Stage | Model / method | Parameters |
|---|---|---|
| 2D generation | SD v1.5 fp16 + our MMIS LoRA (`checkpoints/lora_mmis/step_03000`, fused at 1.0) | DDIM 30 steps, CFG 7.5, 512×512, seed |
| Hires pass (app default on) | SD 1.5 img2img with the same LoRA, then Real-ESRGAN ×2 | bicubic to 1024, strength 0.4, 30 steps, CFG 6.5 → 2048 |
| Preprocessing | noise-gated Gaussian denoising | Gaussian σ = 1 only if the estimated noise σ > 15 (Immerkær estimator) |
| Analysis | Canny edges; SegFormer-B2 ADE20K room masks + morphological opening/closing | Canny: Gaussian σ 1.4, thresholds 0.66 / 1.33 × median grey; 7 px ellipse |
| Depth | Depth Anything V2 Metric Indoor (ViT-B) `depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf` | metres; + depth refinement |
| 3D | pinhole back-projection (60° hFOV), point cloud (flying-pixel + statistical outlier removal: 20 neighbours, 2 std), textured grid mesh (vertex every 2 px, cuts at > 8 % depth step or > 4.5 % next to a Canny edge, 24 px disocclusion band with Telea inpainting, RANSAC room planes) | `.ply`, `.glb`, `.obj` |
| Floor plan | RANSAC floor plane → 2 cm top-down grid → closing 5×5 / opening 3×3 → sequential RANSAC lines, Manhattan snap (12°), furniture = minimum-area rectangles | PNG + SVG |

### 2.3 Why v6 (layout first) replaced the earlier approach
Up to v5 the system generated an image first and estimated the room from it (monocular / panoramic depth, segmentation, box
fitting). The owner's review of v5 (dining room seed 44, coastal bedroom seed 22) found bent lines, melted chairs, a split
oversized table, glass walls / a sea view for "coastal", a 7 × 7 m room with a 3.9 m ceiling, a low camera touching
furniture, two-piece dollhouses, an unreadable top-down and 221–237 s per room. All trace back to estimating geometry from
pixels. v6 reverses the order, as in Ctrl-Room (Fang et al., 2023): layout → proxy 3D scene → depth-conditioned generation,
so room size, furniture, floor plan and cameras are exact by construction and the image only has to paint materials.

---

## 3. Pipeline evolution (v1 → v6)

| Version | What changed | What failed / why it was replaced |
|---|---|---|
| v1 (Quick) | SD 1.5 + MMIS LoRA → preprocessing → Canny + SegFormer → depth → point cloud + Poisson mesh, later a textured grid mesh; single-view floor plan | A single 60° view is only a relief: 89.7 % of views around the camera are empty; no NYU view ever gives a closed room (0 / 654); depth scale off (walls +16 % median) |
| v2 (PLAN_V2) | 360° panoramas: SD 2.1 panorama model (`archerfmy0831/sd-t2i-360panoimage`) with circular padding, Real-ESRGAN ×2, DAP panoramic depth with our wrap fix, full-room mesh, closed 360° plan; layout-first experiment | MMIS LoRA does not help panoramas; open-plan rooms boxed (72 m²); repeated furniture; only 0–2 sides per room backed by a detected wall |
| v3 (PLAN_V3) | Mask2Former panoptic instances across 13 views, room-box regularisation, furniture solids, architectural plan (PNG/SVG/DXF), one-room prompt + boxiness candidate selection, single-sided dollhouse; layout-first with SD 2.1 + depth ControlNet | Door/window recall 0.02; area error dominated by DAP scale (12.6 %); flatter inpainted surfaces; furniture recall 0.38 |
| v4 (PLAN_V4) | Readable design shots (hero + wall views), 4096 panorama from refined views, sharp 3D view (3D Taubin, mipmaps), TripoSR furniture objects | TripoSR objects fit worse than boxes in every class (negative); textures "painterly"; camera stood among furniture (owner review) |
| v5 (PLAN_V5) | SDXL + 360Redmond 2048×1024, camera rejection near furniture, shot re-render with SD 1.5 + MMIS LoRA + depth ControlNet, panorama viewer, LaMa dollhouse, Quick hires pass | Image-first geometry: bent lines, melted / split furniture, glass walls, oversized rooms, 212 s per room, 10.6 GB RAM |
| v6 (PLAN_V6, final) | Scene first: rule layout → CC0 proxy scene → depth-conditioned SDXL panorama → window repair → cameras in the scene → reprojected + re-rendered shots → textured dollhouse → plan from the layout | See §8 and §10 (small pieces drawn poorly, synthetic unseen areas, rule-based variety, 128–136 s per room) |

---

## 4. Datasets

| | MMIS (Kassab et al., 2024) | NYU Depth V2, labeled (Silberman et al., 2012) |
|---|---|---|
| Link | https://github.com/AhmedMahmoudMostafa/MMIS (images from the project's Google Drive folder https://drive.google.com/drive/folders/1FO_sNVZi757I_QBdwibPX--14O24ff0m) | https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html; files `nyu_depth_v2_labeled.mat` and `splits.mat` from http://horatio.cs.nyu.edu/mit/silberman/ |
| Accessed | repository page 15 Oct 2026 (README); images downloaded 10 Nov 2026 (file timestamps) | 10 Nov 2026 |
| Full dataset | ~160K interior images, 5 room types, ~35 styles (per the MMIS description); total size NOT MEASURED | 1,449 labeled RGB-D frames; `.mat` = 2,972,037,809 bytes (2.97 GB) |
| Subset used | balanced 8,030 images = 5 room types × 11 styles × 146 (`data/mmis/subset.csv`); 115 MB of images + 180 MB metadata on disk | official split: 795 train (threshold selection only) + 654 test (all reported depth metrics) |
| Cleaning | 7,528 kept (93.7 %); 502 rejected: duplicates 247, clipped bright 98, blurry 91, clipped dark 45, underexposed 23 (`mmis_reject_reasons.csv`) | none |
| Splits | LoRA train 7,028; FID hold-out 500 (9–10 per style × room cell, never used in training) (`mmis_split_counts.csv`) | train 795 / test 654 |
| Per class (after cleaning, `mmis_counts_by_room.csv`) | Bathroom 1,497 · Bedroom 1,508 · Dining 1,500 · Kitchen 1,515 · Living 1,508 | — |
| Per style (after cleaning, `mmis_counts_by_style.csv`) | Art Deco 670 · Bohemian 674 · Coastal 689 · Contemporary 687 · Eclectic 697 · Farmhouse 695 · Mediterranean 680 · Mid-Century Modern 698 · Rustic 693 · Traditional 691 · Transitional 654 | — |
| Image properties | 256×256 RGB JPEG; captions "a <style> style <room>" built from the labels | 480×640 RGB PNG + depth in metres (`.npy`, in-painted Kinect), depth range 0.71–9.99 m on the test set |

Other data: 47 CC0 furniture models (Kenney Furniture Kit 2.0, https://kenney.nl/assets/furniture-kit; Poly Haven,
https://polyhaven.com), accessed 15 Nov 2026, 47 MB (`assets/LICENSES.md` lists every model and author). Evaluation room sets
(`scripts/v5_common.py`): 6 fixed demo prompts/seeds (contemporary living 11, coastal bedroom 22, rustic kitchen 33,
mid-century modern dining 44, art deco bathroom 55, mediterranean living 66); v5/v6 dev = scandinavian + farmhouse × 5 room
types (seed 701), held-out = industrial + bohemian × 5 (seed 701). v3/v4 bench: 40 layout-conditioned panoramas
(5 room types × layout seeds 1–8; dev = seeds 1–4, held-out = 5–8).

---

## 5. Image-processing techniques (with parameters and code location)

| Technique | Where used | Exact parameters | Code |
|---|---|---|---|
| Laplacian-variance blur score | MMIS cleaning | reject if < 271.355 (Tukey fence, k = 1.5) | `data_cleaning.blur_score`, `choose_thresholds` |
| Grey-level histogram exposure checks | MMIS cleaning | brightness 56.18–237.54; % pixels ≤ 5 at most 11.12; % ≥ 250 at most 31.91 | `data_cleaning.exposure_stats` |
| Perceptual hash (pHash, DCT) | MMIS near-duplicates | 32×32 grey → DCT → 8×8 low-frequency signs; Hamming ≤ 8 | `data_cleaning.phash`, `duplicate_pairs` |
| Bicubic resizing | LoRA training input | 256 → 512 | `preprocessing.upsample_bicubic` |
| Unsharp masking | LoRA training input (also in the "full" ablation) | σ 1.0, amount 0.5 | `preprocessing.unsharp_mask` |
| Normalisation | model input | uint8 → [−1, 1] | `preprocessing.to_model_tensor` |
| Noise estimation (Immerkær 1996) | gate of the depth preprocessing | 3×3 kernel [[1,−2,1],[−2,4,−2],[1,−2,1]], σ = √(π/2)·mean|r|/6, /0.669 for per-channel σ | `preprocessing.estimate_noise_sigma` |
| Gaussian denoising (noise-gated) | depth input (pipeline default) | σ = 1, only if estimated noise σ > 15 | `preprocessing.preprocess_gated` |
| Bilateral filter (fixed / adaptive) | ablation | d = 9, σ_space 5, σ_colour 40 (fixed) or 3 × noise clipped to 10–90 (adaptive) | `preprocessing.denoise_bilateral`, `denoise` |
| CLAHE on the L channel of LAB (colour-space conversion) | ablation (dropped) | clip 2.0, 8×8 tiles | `preprocessing.clahe_lab` |
| Full preprocessing | ablation (dropped) | denoise → CLAHE → unsharp | `preprocessing.preprocess_for_depth` |
| Canny edge detection | analysis, depth refinement guide, mesh cuts | Gaussian σ 1.4; thresholds 0.66 / 1.33 × median grey | `analysis.canny_edges` |
| Morphological opening + closing | segmentation masks | 7 px elliptical element | `analysis.clean_mask` |
| Median + bilateral filtering of depth | depth refinement | median 5 px; bilateral d 9, range σ 3 % of the depth range, spatial σ 5 px | `depth.median_bilateral` |
| Edge-aware smoothing | depth refinement | depth left sharp within 8 px of a Canny edge | `depth.edge_aware_smooth` |
| Morphological hole filling | depth refinement | closing 7 px, pits deeper than 3 % of the range | `depth.fill_holes` |
| Pinhole back-projection | Quick 3D | 60° hFOV, principal point at the centre (f = 443 px at 512) | `reconstruct_3d` |
| Morphological toggle mapping + depth-discontinuity cuts | Quick mesh | cut at > 8 % step, or > 4.5 % next to a Canny edge | `textured_mesh` |
| Telea / Navier–Stokes inpainting | Quick mesh band (Telea, 11 px dilated mask); v3 shell (NS) | — | `textured_mesh`, `room_box.inpaint` |
| Exemplar patch inpainting (Criminisi-style) | v4 shells | 9×9 patches, best of 800 by SSD | `room_box.patch_inpaint` |
| Orthographic projection to an occupancy grid, RANSAC planes / lines, Manhattan snap, connected components, minimum-area rectangles | floor plan from depth | 2 cm grid; closing 5×5, opening 3×3; inlier band 6 cm or 2 %; split at 35 cm gaps; snap within 12° | `floorplan.py` |
| Equirectangular projection; equirectangular ↔ perspective re-projection | panoramas, views, shots, viewer | e2p with bicubic interpolation | `equirect.py`, `views_v6.py`, `shots_v6.reproject` |
| Circular (wrap) padding | panorama generation, all wrap-aware filters | every padded Conv2d pads circularly along x | `generate_pano.install_circular` |
| Super-resolution (Real-ESRGAN ×2) | panorama 4096×2048, shots 1536×1152 | 256-px tiles (512 for shots), panorama padded by 16 columns from the opposite border | `generate_pano.esrgan_upscale` |
| Seam ratio | panorama quality | mean |grey diff| across the wrap / mean between neighbouring columns | `equirect.seam_ratio` |
| Geometric transforms of assets | v6 proxy scene | rotation about y, per-axis scaling into the footprint (ratio ≤ 1.2), glTF z-flip | `assets_v6.py` |
| Ray casting / z-buffer visibility | v6 depth condition, reprojection, dollhouse texturing | Open3D RaycastingScene | `raycast_v6.py` |
| Image quilting (Efros–Freeman) + Lab mean/std matching | v6 unseen floor | 48 px patches, 12 px overlap, 300 candidates | `dollhouse_v6.quilt`, `match_stats` |
| Normalised convolution | v6 unseen walls | σ = 0.6 m | `dollhouse_v6.smooth_fill` |
| Laplacian-pyramid multi-band blending | v4 panorama refinement | 5 levels, wrap-padded | `pano_refine.py` |
| 3D Taubin smoothing | v4 mesh silhouettes | 30 iterations | `room_v4.py` |

---

## 6. LoRA training

| Item | Value |
|---|---|
| Base model | Stable Diffusion v1.5 (`stable-diffusion-v1-5/stable-diffusion-v1-5`) |
| Library | Diffusers 0.42.1 + PEFT 0.21.2 |
| Target modules | UNet attention `to_q`, `to_k`, `to_v`, `to_out.0` |
| Rank / alpha | 8 / 8 (scale 1.0) |
| Optimizer | AdamW 8-bit (bitsandbytes 0.50.2), LR 1e-4, cosine schedule, no warm-up, grad-norm clip 1.0 |
| Steps / batch | 3,000 optimizer steps × batch 1 × gradient accumulation 4 = 12,000 samples ≈ 1.71 epochs of 7,028 images |
| Resolution / precision | 512×512, fp16 mixed precision, gradient checkpointing |
| Captions | "a <style> style <room>" from MMIS labels |
| Preprocessing | bicubic 256 → 512 + unsharp mask (σ 1.0, amount 0.5); CLAHE not applied |
| Seed | 42 |
| Training time | 68.6 min (sum of per-step times), ≈ 70 min wall clock |
| Hardware | NVIDIA RTX 5060 Laptop GPU 8 GB; peak VRAM 2.89 GB |
| Loss (MSE of predicted noise) | first-100-step mean 0.175; last-100-step mean 0.149; final step (3000) value 0.269 (single-step values are noisy, range over training 0.008–0.591) |
| Checkpoints | every 500 steps; selected step 3000 (lowest FID and KID, rule: mean FID/KID rank, CLIP tiebreak) |
| Log / curve | `results/tables/lora_mmis_loss.csv`; `paper_assets/fig13_lora_loss.png` |
| Code | `src/train_lora.py`, `scripts/train_lora.py` |

---

## 7. Evaluation

### 7.1 2D generation: base SD v1.5 vs + LoRA (`scripts/eval_2d.py`, `results/tables/eval_2d.csv`)
500 held-out MMIS captions, one image per caption and model, seed 20000 + row index (same across models), DDIM 30, CFG 7.5,
512×512. FID/KID: Inception-v3 (torch-fidelity) vs the 500 real held-out images, generated images resized to 256×256; KID =
mean ± std over 100 subsets of 100. CLIP Score: ViT-L/14 (`openai/clip-vit-large-patch14`), mean ± std per image.

| Model | FID ↓ | KID ×10³ ↓ | CLIP Score ↑ |
|---|---|---|---|
| SD v1.5 (base) | 64.5 | 19.1 ± 2.4 | 27.9 ± 1.9 |
| + LoRA step 1000 | 55.0 | 11.4 ± 2.2 | 26.8 ± 2.1 |
| + LoRA step 2000 | 54.9 | 10.5 ± 2.2 | 27.0 ± 2.1 |
| + LoRA step 3000 (selected) | **54.6** | **10.2 ± 2.1** | 27.0 ± 2.2 |
| Real held-out MMIS images | – | – | 22.8 ± 3.1 |

Figures: `paper_assets/fig03_2d_eval.png`, `fig15_base_vs_lora.png`.

### 7.2 Depth: Depth Anything vs MiDaS on NYU Depth V2 (`scripts/eval_depth.py`, `depth_models.csv`, `depth_metric_model.csv`)
All 654 test images, 480×640; relative models aligned per image by least-squares scale + shift in disparity space; Eigen crop
(rows 45–471, cols 41–601), valid depth ≤ 10 m; per-image metrics averaged. Edge metrics on pixels within ±3 px of a GT depth
discontinuity (> 5 % step); flying pixels = back-projected points whose neighbours on both sides are > 5 % of the depth away.

| Model | AbsRel ↓ | RMSE (m) ↓ | δ<1.25 ↑ | Edge AbsRel ↓ | Edge RMSE ↓ | Flying px % ↓ |
|---|---|---|---|---|---|---|
| MiDaS (DPT-Hybrid, `Intel/dpt-hybrid-midas`) | 0.0975 | 0.418 | 0.904 | 0.142 | 0.570 | 0.58 |
| Depth Anything (ViT-B, `LiheYoung/depth-anything-base-hf`) | **0.0546** | **0.273** | **0.965** | **0.102** | **0.436** | 0.67 |
| Depth Anything V2 Metric Indoor (ViT-B), aligned | 0.0660 | 0.315 | 0.951 | 0.114 | 0.494 | 0.80 |
| Depth Anything V2 Metric Indoor, no alignment (metres) | 0.2195 | 0.660 | 0.664 | 0.250 | 0.773 | 0.82 |

δ<1.25² and δ<1.25³: NOT MEASURED. Live re-check in the final notebook on 8 evenly spaced test images (new, 2 Dec 2026):
Depth Anything AbsRel 0.0482 / RMSE 0.193 / δ1 0.977; MiDaS 0.0832 / 0.322 / 0.928. Figures: `fig04_depth_models.png`,
`fig16_depth_qualitative.png`.

### 7.3 Preprocessing ablation on clean NYU (`depth_ablation.csv`)

| Condition | DA AbsRel | DA RMSE | DA δ1 | MiDaS AbsRel | MiDaS RMSE | MiDaS δ1 |
|---|---|---|---|---|---|---|
| Raw | **0.0546** | 0.273 | 0.965 | **0.0975** | **0.418** | **0.904** |
| + Denoising (adaptive bilateral) | 0.0547 | **0.271** | 0.965 | 0.1027 | 0.437 | 0.896 |
| + CLAHE | 0.0553 | 0.274 | 0.964 | 0.0975 | 0.423 | 0.903 |
| + Full (denoise → CLAHE → unsharp) | 0.0563 | 0.280 | 0.962 | 0.1000 | 0.428 | 0.898 |
| + Full + depth refinement | 0.0566 | 0.280 | 0.962 | 0.1001 | 0.428 | 0.898 |

Robustness (AbsRel, 654 images; degradations: Gaussian noise σ 15/25/50, linear motion blur 15/25 px, low light γ 2.2 + noise
10, γ 3.0 + noise 20), full table `depth_robustness.csv` (README §8). The full pipeline is worse than raw in 12 of 14
degraded cases; denoising alone recovers 24 % (σ 25) and 46 % (σ 50) of the Depth Anything damage; CLAHE alone hurts on
noise (DA σ 50: 0.0786 → 0.0977). Figure `fig05_preprocessing_ablation.png`.

**Noise-gated preprocessing** (selected on the 795 train images among 2 denoisers × 15 thresholds by mean relative AbsRel
change over 2 models × 8 degradations; winner Gaussian σ 1 with threshold 15: −1.63 % on train; evaluated once on test,
`depth_gated_test.csv`):

| Degradation | Images denoised | DA AbsRel raw → gated | DA recovery | MiDaS raw → gated | MiDaS recovery |
|---|---|---|---|---|---|
| Clean | 0 % | 0.0546 → 0.0546 | – | 0.0975 → 0.0975 | – |
| Noise σ 15 | 0 % | 0.0580 → 0.0580 | 0 % | 0.1008 → 0.1008 | 0 % |
| Noise σ 25 | 100 % | 0.0616 → **0.0582** | 49 % | 0.1066 → **0.1054** | 14 % |
| Noise σ 50 | 100 % | 0.0786 → **0.0643** | 59 % | 0.1205 → **0.1167** | 16 % |
| Motion blur 15 px | 0 % | 0.0636 → 0.0636 | 0 % | 0.1252 → 0.1252 | 0 % |
| Motion blur 25 px | 0 % | 0.0754 → 0.0754 | 0 % | 0.1433 → 0.1433 | 0 % |
| Low light (γ 2.2 + noise 10) | 0 % | 0.0618 → 0.0618 | 0 % | 0.1096 → 0.1096 | 0 % |
| Low light (γ 3.0 + noise 20) | 59 % | 0.0789 → **0.0774** | 6 % | 0.1314 → 0.1324 | −3 % |

Mean AbsRel change over the 8 conditions: −3.2 % DA, −0.4 % MiDaS (train estimate −2.9 % / −0.3 %). DA σ 25: RMSE 0.350 →
0.303 m, δ1 0.933 → 0.954. Figure `fig06_gated_preprocessing.png`.

**Denoising quality** (654 images, `depth_denoise_quality.csv`): PSNR / SSIM vs clean.

| Noise σ | Noisy | Gaussian σ 1 | Bilateral fixed | Bilateral adaptive |
|---|---|---|---|---|
| 15 | 25.1 / 0.596 | 28.9 / **0.897** | 32.2 / 0.881 | **32.4** / 0.887 |
| 25 | 20.9 / 0.405 | 27.2 / **0.821** | 25.4 / 0.622 | **28.9** / 0.791 |
| 50 | 15.3 / 0.211 | **23.2 / 0.634** | 16.5 / 0.247 | 21.3 / 0.443 |

**Depth refinement** (`depth_refinement_boundary.csv`): flying pixels DA clean 0.67 → 0.43 %, MiDaS clean 0.58 → 0.38 %; AbsRel
DA clean 0.0546 → 0.0550; edge AbsRel 0.1020 → 0.1038. Figures `fig07_denoising_quality.png`, `fig08_depth_refinement.png`.

### 7.4 Single-view 3D and floor plan (Quick mode)
- Mesh (6 demo rooms, `mesh_old_vs_new.csv`): empty share of renders camera view / −25° / +25°: Poisson 3.1 / 24.0 / 18.7 %;
  textured grid + inpainting + planes 0.0 / 14.6 / 13.0 %; 0.7 s vs 9.3 s; 17 of 25 RANSAC planes accepted.
- Floor plan on 654 NYU images vs the plan from GT Kinect depth (`floorplan_nyu.csv`): wall recall 0.54, precision 0.57,
  relative wall-length error median 23 % (median-scaled diagnostic 12 %), wall length ratio pred/GT 1.16, furniture IoU 0.25
  (scaled 0.51), centroid error mean 0.53 m / median 0.47 m (scaled 0.22 / 0.17 m); gravity within 1.8° (median); floor
  plane found in 84–86 %; 0 of 654 plans closed; 0.17–0.19 s per plan. Figure `fig12_floorplan_nyu.png`.

### 7.5 360° stages (v2–v5 history; key tables)
- Panorama generators (`pano_configs.csv`, 60 panoramas each, CLIP/KID on 4 crops vs 500 MMIS): seam ratio median 3.60 (no
  circular padding) → 0.83 (circular); pano LoRA KID 63.7, + MMIS LoRA 0.5/0.8/1.0: 64.1/64.6/66.3; SD 2.1 pano model KID
  38.2 ± 2.4, FID 93.3, CLIP 22.4, 7.3 s. Real-ESRGAN ×2 sharpness 315 vs 97 (bicubic + unsharp). Figure `fig09_panorama_generators.png`.
- Panoramic depth (30 panoramas, `pano_depth.csv`): DAP + wrap fix: floor inliers 95 %, tilt 0.5°, room height 2.88 m
  (100 % in 2.2–3.5 m), depth seam ratio 9.75 → 0.62; multi-view Depth Anything alignment: view disagreement 33 % → 10 %,
  room height 6.13 m (0 % plausible). No ground truth.
- Full-room vs single-view mesh (6 demo rooms, `room3d_empty.csv`): empty share inside at the centre 0.4 % vs 89.7 %, 1 m
  off-centre 0.7 % vs 88.6 %, dollhouse 27.6 % vs 57.2 %. Figure `fig11_3d_coverage.png`.
- Layout-first adherence (v2, 12 rooms, `layout_adherence.csv`): depth AbsRel vs layout 0.062 (no ControlNet 0.227), mIoU
  0.49 (0.28), furniture IoU 0.45 (0.07), CLIP 18.6 (21.2). 360° plan pipeline vs true layout: area error median 8 %.
- v3 bench (held-out 20 rooms): instance F1 0.17 → 0.35; walls measured 2.5 → 3.85 of 4; corner error 0.33 → 0.25 m;
  furniture F1@0.25 0.42 → 0.48, orientation error 5.3° → 1.4°; door/window recall 0.02 (`v3_summary.csv`).
- v4 / v5 summaries: `v4_summary.csv`, `v5_summary.csv` (README §8).

### 7.6 Final system (v6) metrics (`v6_summary.csv`, `v6_pano_*`, `v6_shots_*`, `v6_doll_*`, `v6_app_test.csv`)

**Scene** (`v6_scene_rules.csv`, 1,400 layouts = 5 room types × 14 styles × 20 seeds): 0 rule violations, 0 missing required
pieces; 23 / 23 furniture classes covered; mean pieces per room: bathroom 3.6, bedroom 6.4, living 7.6, kitchen 9.2, dining
10.3; scene build 0.04–0.13 s. Unit tests: 9 / 9 pass on 450 layouts.

**Panorama — sweep (5 dev rooms, `v6_pano_sweep_summary.csv`; ranking rule post-hoc):**

| Config | depth AbsRel ↓ | δ1 ↑ | instance IoU ↑ | structure-edge recall ↑ | straight share ↑ | BRISQUE ↓ | KID ×10³ ↓ | CLIP ↑ | s |
|---|---|---|---|---|---|---|---|---|---|
| CN small 0.5 | 0.119 | 0.84 | 0.22 | 0.26 | 0.38 | 44.3 | 46.6 | 22.5 | 56 |
| CN small 0.7 | 0.081 | 0.89 | 0.30 | 0.37 | 0.43 | 48.7 | 60.1 | 21.2 | 58 |
| **CN small 0.9 (selected)** | 0.053 | 0.95 | 0.32 | 0.49 | 0.54 | 45.4 | 74.9 | 20.6 | 52 |
| CN mid 0.7 | 0.032 | 0.99 | 0.32 | 0.41 | 0.55 | 47.4 | 80.3 | 20.3 | 52 |
| T2I-Adapter 1.0 | 0.042 | 0.98 | 0.29 | 0.23 | 0.48 | 48.3 | 71.3 | 21.6 | 45 |

**Panorama — selected config, measured before the final prompt order and window repair (`v6_pano_summary.csv`):**

| | v5 (SDXL + 360Redmond, no condition) | v6 dev (10) | v6 held-out (10) | v6 demo (6) |
|---|---|---|---|---|
| depth δ1 / AbsRel vs proxy | – | 0.973 / 0.044 | 0.985 / 0.040 | 0.994 / 0.034 |
| furniture present where the proxy puts it | – | 55 % | 51 % | 64 % |
| KID ×10³ vs MMIS (8 level views per room) | dev 70.2, held-out 69.0, demo 51.9 | 50.2 | 66.0 | 45.5 |
| CLIP | dev 21.3, held-out 22.3, demo 23.6 | 21.1 | 22.2 | 20.6 |
| straight-line share (demo, same code) | 0.34 | – | – | 0.49 |
| BRISQUE (demo, same code) | 40.9 | 47.1 | 37.3 | 43.9 |
| window share generated / proxy | – | 0.055 / 0.052 | 0.047 / 0.052 | 0.035 / 0.046 |
| s / panorama, peak VRAM, process RAM | 55 s, 5.9 GB, 10 GB | 50.5 s, 6.46 GB, 11.1 GB | 49.5 s | 49.8 s |

**Panorama — final shipped outputs, 6 demo rooms (new, 2 Dec 2026; `results/tables/v6_pano_final_demo_summary.csv`,
same code `scripts/eval_v6_pano.py`; n = 6, 48 views, so KID/FID are noisy):**

| Demo rooms (6) | depth AbsRel / δ1 vs proxy | instance IoU / present | struct. recall | straight share | window share gen / proxy | BRISQUE | seam ratio | CLIP | KID ×10³ | FID |
|---|---|---|---|---|---|---|---|---|---|---|
| pre-final (sweep config, as reported above) | 0.034 / 0.994 | 0.302 / 0.636 | 0.475 | 0.494 | 0.035 / 0.046 | 43.9 | 0.88 | 20.57 | 45.5 | 168.9 |
| final prompt, before window repair | 0.035 / 0.991 | 0.314 / 0.643 | 0.431 | 0.502 | 0.041 / 0.046 | 42.8 | 0.80 | 20.40 | 47.1 | 170.4 |
| **final shipped (after window repair)** | 0.035 / 0.991 | 0.346 / 0.676 | 0.434 | 0.450 | 0.060 / 0.046 | 41.7 | 0.77 | 20.28 | 49.6 | 172.5 |

Window presence before → after repair (review round 5–6, 3 demo rooms): coastal 0.0 → 1.0, bathroom 0.0 → 1.0, contemporary
0.577 → 1.0. Final dev / held-out panoramas: NOT MEASURED (post-freeze re-measurement stopped for memory, 24 of 26 panoramas
generated, no metric computed). Held-out validation of the ranking rule: NOT MEASURED.

**Design shots** (10 dev rooms × 6 shots, 768×576, `v6_shots_summary.csv`; constraints LPIPS ≤ 0.30, ΔLab ≤ 12, depth AbsRel ≤ 0.15,
edge recall ≥ 0.5; rule: mean rank of BRISQUE, KID, CLIP; tie → lower LPIPS):

| Config | ΔLab ↓ | LPIPS ↓ | depth AbsRel ↓ | edge recall ↑ | BRISQUE ↓ | sharpness | CLIP ↑ | KID ×10³ ↓ |
|---|---|---|---|---|---|---|---|---|
| reprojection only (no re-render) | 0.35 | 0.005 | 0.058 | 0.59 | 33.6 | 169 | 22.98 | 52.3 |
| no LoRA, s 0.35 / 0.45 / **0.55 (selected)** | 3.33 / 3.90 / 4.62 | 0.104 / 0.124 / 0.148 | 0.052 / 0.049 / 0.048 | 0.56 / 0.56 / 0.55 | 33.5 / 33.2 / 32.9 | 112 / 110 / 113 | 23.16 / 23.60 / 23.92 | 53.5 / 52.5 / 53.5 |
| MMIS LoRA, s 0.35 / 0.45 / 0.55 | 3.33 / 3.90 / 4.65 | 0.105 / 0.128 / 0.156 | 0.053 / 0.050 / 0.049 | 0.56 / 0.56 / 0.56 | 33.6 / 34.0 / 35.0 | 95 / 85 / 77 | 23.18 / 23.41 / 24.16 | 47.8 / 45.7 / 44.0 |

Note: README / PROGRESS say the LoRA is better on "KID and CLIP at every strength"; the table shows KID better at every
strength but CLIP lower at 0.45 (23.41 vs 23.60). Use the table. Valid shots on the 6 demo rooms: 36 / 36 (v5: 0.23 of
shots). Figure `fig10_v6_shots_lora.png`.

**Dollhouse and plan** (6 demo rooms, `v6_doll_summary.json`, `v6_plan_shot_agreement.csv`): furniture pieces = layout in
6 / 6 rooms (v5 coastal bedroom: 2 blocks); 58 % of wall/floor area seen from the panorama; plan/shot agreement 73 % of 152
(shot, piece) pairs (78 % for hero shots); residual-furniture share of wall/floor textures 6.0 % (v5 1.5 %), flat-area noise
0.52 (v5 0.24), BRISQUE 57.5 (v5 56.0).

**Perceptual / user study:** NOT MEASURED. **Accuracy of v6 room sizes against real rooms:** not applicable (sizes come from
the layout rules); **3D accuracy of v6 against any real scan:** NOT MEASURED.

---

## 8. Negative results (with numbers)

1. **Preprocessing does not help depth on clean images.** Full preprocessing raises AbsRel by 3 % for both models (DA 0.0546 →
   0.0563, MiDaS 0.0975 → 0.1000); CLAHE alone amplifies noise (DA σ 50: 0.0786 → 0.0977); the full pipeline is worse than raw
   in 12 of 14 degraded cases. Only noise-gated Gaussian denoising helps, and only for σ ≥ 25 (49–59 % recovery for DA).
   Nothing tested helps against motion blur.
2. **Depth refinement does not lower depth error** (AbsRel ±0.001) — it only removes ≈ ⅓ of flying pixels.
3. **The MMIS LoRA costs text alignment:** CLIP 27.9 → 27.0 while FID/KID improve (objective "improve CLIP" not met).
4. **The MMIS LoRA does not help panoramas** (v2): KID 63.7 → 64.1 / 64.6 / 66.3 at weight 0.5 / 0.8 / 1.0, CLIP 20.4 → 19.8.
   In v6 design shots it ties with no LoRA by rank and was not selected.
5. **TripoSR single-view furniture failed** (v4 + polish round): silhouette IoU from the panorama centre, block vs TripoSR —
   dev 0.712 vs 0.511, held-out 0.665 vs 0.473 (enhanced input 0.476), demo 0.646 vs 0.570; only 5 % of held-out pieces
   kept an object; facing correct in 1 of 3.
6. **Doors/windows are rarely detected** on generated panoramas: recall 0.023, precision 0.05–0.06 (v3/v4 bench).
7. **Room area from estimated depth is scale-limited:** v3 box area error 12.6 % vs v2 12.1 % as predicted (4.9 % with the
   true camera height); single-view NYU plans walls +16 % (median length ratio 1.16).
8. **SDXL source (v5) was adopted against its own pre-fixed rule** (KID 61.8 → 69.0, boxiness 0.89 → 0.62 on held-out views).
9. **v6 dollhouse texture measures are worse than v5** (residual furniture 6.0 % vs 1.5 %, noise 0.52 vs 0.24, BRISQUE 57.5 vs
   56.0) because real wall texture and wall art are kept; 42 % of wall/floor area is unseen and synthesised.
10. **v6 panorama vs v5:** CLIP lower on demo (20.6 vs 23.6; final shipped 20.3), BRISQUE slightly worse on demo (43.9 vs
    40.9, final 41.7). Moving the window phrase earlier in the prompt did not restore painted-over windows (coastal 0.0,
    bathroom 0.0, contemporary 0.58 → 0.31); a border-crop penalty for cameras made shots worse (reverted); weak
    conditioning (scale 0.5–0.7) split the 8-seat table into two tables.
11. **Isometric cutaway prompts** were dropped: 4 of 6 images got the corner view, 5 of 6 had no plain background.
12. **img2img detail passes**: on 1024 px views (v4) they smoothed the image and took ~8 min per room; the v4 rule-selected
    pass was within noise of no-LoRA (KID 99.3 vs 98.6).
13. **Exact re-measurement of the final v6 panoramas on dev / held-out** could not be run on 16 GB RAM (stopped twice for
    memory; see §9).

---

## 9. Runtime and resources

Hardware: NVIDIA GeForce RTX 5060 Laptop GPU (8 GB VRAM, Blackwell), Intel Core i7-14650HX, 16 GB RAM (15.6 GB visible),
Windows 11 Home, Python 3.12.10, PyTorch 2.11.0 + CUDA 12.8, Diffusers 0.42.1, Transformers 5.22.2, Open3D 0.20.0.

| Request (fresh process, app test `v6_app_test.csv`) | Time | Peak VRAM | Peak RAM |
|---|---|---|---|
| Quick (dining 44) | 28.6 s | 4.64 GB | 2.62 GB |
| 360° v6 (dining 44) | 128.0 s | 6.46 GB | 11.17 GB |
| 360° v6 (coastal bedroom 22, incl. window repair) | 136.1 s | 6.46 GB | 11.44 GB |
| 360° v5 (dining 44) | 195.1 s | 5.93 GB | 11.53 GB |

Per stage, v6 (6 demo rooms; mean of the shipped build logs `outputs/v6_demo/*/timing.json`, panorama reused from cache in
those builds): scene 0.3 s, segmentation 1.3 s, cameras 2.9 s, shots 32.6 s, window repair 10.1 s (when run; 2.4–18.2 s),
Real-ESRGAN 4.8 s, dollhouse 2.9 s, export 0.4 s. Panorama generation 50.5 s / 6.46 GB VRAM / 11.1 GB RAM (dev sweep,
`v6_pano_summary.csv`). Per-stage peak VRAM inside a v6 request: NOT MEASURED (only per request).

Quick 3D, original measurement (`pipeline_timing.csv`, 6 prompts, models loaded): 2D image 3.7 s, preprocessing + analysis +
depth + refinement 0.10 s, point cloud 0.2 s, mesh 0.7 s, export 0.7 s, total 5.4 s per prompt (max 6.0 s); loading 3 models
13.1 s once; peak VRAM 2.7 GB. Notebook re-run (new, 2 Dec 2026): SD 1.5 + LoRA 3.5 s per 512 image, peak 2.6 GB; single-view
3D stages: depth 0.59 s, mesh 0.68 s, floor plan 0.16 s, export 0.9 s.

Other measured stages: LoRA training 69 min, 2.89 GB; v2 360° room 16.8 s (panorama 7.5, SR 0.8, depth 0.9, segmentation 1.4,
mesh + plan 5.7); DAP 2.3 GB VRAM; SDXL load uses CPU offload. Disk: model checkpoints ≈ 16 GB (`checkpoints/`).

Memory limit observed: the v6 stage refuses to load SDXL with < 7 GB free RAM. On 2 Dec 2026 a fresh-process build waited at
that guard for 600 s with 3.4–5.7 GB free and stopped (`MemoryError`), so the final notebook loads the shipped demo room.

---

## 10. Limitations and future work (observed)

Limitations:
- **Variety:** layouts come from rules and a fixed library of 47 CC0 models (1–4 per class); every bedroom has a bed against a
  wall with two nightstands; dining tables are rectangular; kitchens/bathrooms use low-poly Kenney models.
- **Small pieces:** toilet, stove, vanity, TV unit are drawn poorly or not recognisable (plan/shot agreement 73 %).
- **Windows:** the panorama model paints windows over or invents new ones; a repair is needed (+9–18 s).
- **Unseen surfaces:** 42 % of the dollhouse wall/floor area is never seen from the single panorama position and is synthesised
  (quilted floor, smooth walls).
- **Inside view:** rotation only from one point; in rooms whose free floor is near a wall, two of four directions face a near
  wall. Walking through the depth mesh tears after 5 cm (2 % holes).
- **Dense rooms:** foreground chairs cut by the frame edge.
- **Cost:** ≈ 2.2 min and ≈ 11 GB RAM per 360° room; needs ≥ 7 GB free RAM.
- **Selection rigour:** the v6 panorama rule is post-hoc and not validated on held-out rooms; final v6 panorama metrics exist
  only for 6 demo rooms.
- **Depth scale:** metric depth on NYU without alignment has AbsRel 0.22; the Quick-mode camera FOV (60°) is assumed.
- **Classical preprocessing** improves depth only under strong noise; it cannot fix blur.
- **Data:** LoRA trained on an 8K MMIS subset at 256 px source resolution.

Future work (from development): a panorama LoRA trained on interior panoramas; text-guided editing of individual pieces;
metric-scale depth for real measurements; IP-Adapter for style consistency (not tested: disk limit); a larger, procedurally
varied asset library; multi-position panoramas to reduce unseen areas; AR/VR export; deployment as a public demo (the app
runs locally only).

---

## 11. References (what was actually used)

Models and methods
- R. Rombach et al., "High-Resolution Image Synthesis with Latent Diffusion Models," CVPR 2022 (Stable Diffusion v1.5: https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5).
- D. Podell et al., "SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis," arXiv:2307.01952 (https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0); SDXL VAE fp16 fix: https://huggingface.co/madebyollin/sdxl-vae-fp16-fix.
- E. J. Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models," ICLR 2022.
- L. Zhang, A. Rao, M. Agrawala, "Adding Conditional Control to Text-to-Image Diffusion Models" (ControlNet), ICCV 2023; checkpoints https://huggingface.co/lllyasviel/control_v11f1p_sd15_depth, https://huggingface.co/diffusers/controlnet-depth-sdxl-1.0-small, https://huggingface.co/thibaud/controlnet-sd21-depth-diffusers (v3).
- 360Redmond SDXL panorama LoRA: https://huggingface.co/artificialguybr/360Redmond; 360-Diffusion LoRA for SD 1.5: https://huggingface.co/ProGamerGov/360-Diffusion-LoRA-sd-v1-5 (v2); SD-T2I-360PanoImage SD 2.1 panorama model: https://huggingface.co/archerfmy0831/sd-t2i-360panoimage (v2–v4).
- J. Song et al., DDIM: "Denoising Diffusion Implicit Models," ICLR 2021; C. Lu et al., "DPM-Solver++," arXiv:2211.01095; T. Karras et al., "Elucidating the Design Space of Diffusion-Based Generative Models," NeurIPS 2022 (Karras sigmas).
- L. Yang et al., "Depth Anything: Unleashing the Power of Large-Scale Unlabeled Data," CVPR 2024 (https://huggingface.co/LiheYoung/depth-anything-base-hf); L. Yang et al., "Depth Anything V2," arXiv:2406.09414 (https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf).
- R. Ranftl et al., "Towards Robust Monocular Depth Estimation" (MiDaS), TPAMI 2022; R. Ranftl et al., "Vision Transformers for Dense Prediction" (DPT), ICCV 2021 (https://huggingface.co/Intel/dpt-hybrid-midas).
- DAP, "Depth Any Panoramas," Insta360 Research (weights https://huggingface.co/Insta360-Research/DAP-weights) (v2–v5).
- E. Xie et al., "SegFormer," NeurIPS 2021 (https://huggingface.co/nvidia/segformer-b2-finetuned-ade-512-512); B. Cheng et al., "Masked-attention Mask Transformer for Universal Image Segmentation" (Mask2Former), CVPR 2022 (https://huggingface.co/facebook/mask2former-swin-large-ade-panoptic) (v3–v5); B. Zhou et al., ADE20K, CVPR 2017.
- X. Wang et al., "Real-ESRGAN," ICCVW 2021 (x2plus weights); X. Wang et al., "ESRGAN," ECCVW 2018.
- R. Suvorov et al., "Resolution-robust Large Mask Inpainting with Fourier Convolutions" (LaMa), WACV 2022 (TorchScript port https://huggingface.co/JosephCatrambone/big-lama-torchscript).
- D. Tochilkin et al., "TripoSR," arXiv:2403.02151 (v4 experiment, negative).
- C. Sun et al., "HorizonNet," CVPR 2019 (v3 comparison).
- A. Radford et al., "Learning Transferable Visual Models From Natural Language Supervision" (CLIP), ICML 2021; J. Hessel et al., "CLIPScore," EMNLP 2021.
- M. Heusel et al., FID, NeurIPS 2017; M. Bińkowski et al., KID, ICLR 2018; torch-fidelity (https://github.com/toshas/torch-fidelity).
- A. Mittal et al., BRISQUE, IEEE TIP 2012 (implementation: piq); R. Zhang et al., LPIPS, CVPR 2018.
- Related systems: L. Höllein et al., "Text2Room," ICCV 2023; S. Zhou et al., "DreamScene360," ECCV 2024; C. Fang et al., "Ctrl-Room: Controllable Text-to-3D Room Meshes Generation with Layout Constraints," arXiv:2310.03602.

Classical image processing
- J. Canny, "A Computational Approach to Edge Detection," TPAMI 1986. K. Zuiderveld, "Contrast Limited Adaptive Histogram Equalization," Graphics Gems IV, 1994. C. Tomasi, R. Manduchi, "Bilateral Filtering," ICCV 1998. J. Immerkær, "Fast Noise Variance Estimation," CVIU 1996. M. Fischler, R. Bolles, RANSAC, CACM 1981. A. Telea, "An Image Inpainting Technique Based on the Fast Marching Method," JGT 2004. M. Bertalmio et al., Navier–Stokes inpainting, CVPR 2001. A. Criminisi et al., exemplar-based inpainting, TIP 2004. A. Efros, W. Freeman, "Image Quilting," SIGGRAPH 2001. H. Knutsson, C.-F. Westin, normalised convolution, CVPR 1993. P. Burt, E. Adelson, Laplacian-pyramid blending, ACM TOG 1983. G. Taubin, "A Signal Processing Approach to Fair Surface Design," SIGGRAPH 1995. M. Kazhdan et al., Poisson surface reconstruction, SGP 2006.

Datasets and assets
- A. Kassab et al., "MMIS: Multimodal Dataset for Interior Scene Visual Generation and Recognition," 2024 (https://github.com/AhmedMahmoudMostafa/MMIS).
- N. Silberman et al., "Indoor Segmentation and Support Inference from RGBD Images," ECCV 2012 (NYU Depth V2); D. Eigen et al., NeurIPS 2014 (Eigen crop).
- Kenney Furniture Kit 2.0 (CC0), https://kenney.nl/assets/furniture-kit; Poly Haven models (CC0), https://polyhaven.com (authors per model in `assets/LICENSES.md`).

Tools
- PyTorch, Hugging Face Diffusers / Transformers / PEFT, bitsandbytes, OpenCV, scikit-image, Open3D (Q.-Y. Zhou et al., arXiv:1801.09847), trimesh, NumPy, pandas, Matplotlib, Gradio, `<model-viewer>` 3.5 (Google, BSD-3), Playwright (headed-browser checks), piq, torchmetrics.

---

## 12. Repository

GitHub: https://github.com/Ali-develober/RoomGen3D

```
RoomGen3D/
├── RoomGen3D_Final.ipynb     # final course notebook (executed, outputs saved)
├── README.md                 # full project log with every result table
├── PAPER_HANDOFF.md          # this file
├── PROGRESS.md, PLAN_V2..V6.md   # development log and plans per version
├── requirements.txt          # pinned versions of the .venv
├── app/app.py                # Gradio demo (Quick + 360° Room), app/static/model-viewer.min.js
├── src/                      # all pipeline code (54 modules), e.g.
│   ├── data_cleaning.py, data_prep.py, preprocessing.py, analysis.py
│   ├── generate_2d.py, train_lora.py, evaluate.py, depth.py
│   ├── reconstruct_3d.py, textured_mesh.py, floorplan.py, pipeline.py        (Quick mode)
│   ├── equirect.py, generate_pano.py, pano_depth.py, room_mesh.py, layout.py (v2)
│   ├── instances.py, room_box.py, furniture.py, plan_v3.py, boxiness.py      (v3)
│   ├── design_shots.py, pano_refine.py, room_v4.py, objects3d.py             (v4)
│   ├── generate_pano_xl.py, shot_render.py, dollhouse_v5.py, quick_v5.py ... (v5)
│   └── layout_v6.py, assets_v6.py, scene_v6.py, raycast_v6.py, pano_v6.py, window_fix_v6.py,
│       cameras_v6.py, shots_v6.py, dollhouse_v6.py, plan_v6.py, pipeline_v6.py, memory.py  (v6, final)
├── scripts/                  # resumable jobs: downloads, cleaning, training, every evaluation, figures
│   └── make_paper_assets.py  # builds paper_assets/
├── tests/test_layout_v6.py   # 9 layout unit tests
├── results/figures/          # before/after figures of every step (final notebook: final_nb_*.png)
├── results/tables/           # every metric as CSV / JSON
├── paper_assets/             # 16 paper figures (300 dpi) + CAPTIONS.md
├── assets/LICENSES.md        # CC0 asset licences
├── archive/                  # files kept for the record, not part of the pipeline
└── data/, checkpoints/, outputs/   # datasets, model weights, generated rooms (git-ignored)
```
