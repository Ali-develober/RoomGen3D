# Paper figures - captions

All PNGs are 300 dpi and < 2 MB. Built by `python scripts/make_paper_assets.py` from `results/tables/` (numbers) and the shipped v6 demo outputs (`outputs/v6_demo`, `outputs/v6_review`); fig14-fig16 run the models live on a few images.

## fig01_pipeline.png

Architecture of RoomGen3D. Top: the final 360° Room mode (v6, scene first): a rule-based layout and a proxy scene of CC0 furniture models are decided first; the ray-cast depth conditions an SDXL panorama (360Redmond LoRA + depth ControlNet, scale 0.9); design shots are re-projected through the proxy and re-rendered; the floor plan and dollhouse come from the exact scene. Bottom: the Quick single-image mode (SD 1.5 + our MMIS LoRA → noise-gated preprocessing → Canny/segmentation → metric depth → point cloud, mesh, floor plan).

## fig02_examples.png

Example outputs of the final pipeline (v6, tag v6-final) for four of the six fixed demo prompts: the hero design shot (1536×1152), the 2048×1024 panorama, the textured dollhouse rendered in a real browser (headed Chromium, <model-viewer>), and the floor plan drawn from the layout with the camera of every design shot and its view cone.

## fig03_2d_eval.png

2D generation on 500 held-out MMIS captions (one image per caption and model, same seed per caption, DDIM 30 steps, CFG 7.5). FID/KID: Inception-v3 features against the 500 real held-out images (generated images resized to 256 px); KID mean over 100 subsets of 100. CLIP Score: ViT-L/14. The LoRA lowers FID by 15 % and roughly halves KID; CLIP drops by about one point (real MMIS images score 22.8 on the same captions). Source: results/tables/eval_2d.csv.

## fig04_depth_models.png

Monocular depth on all 654 NYU Depth V2 test images (480×640, Eigen crop, valid depth ≤ 10 m). Both models predict relative inverse depth and are aligned per image by a least-squares scale and shift in disparity space. Depth Anything has 44 % lower AbsRel than MiDaS. Source: results/tables/depth_models.csv.

## fig05_preprocessing_ablation.png

Preprocessing ablation on the 654 clean NYU test images (AbsRel; dashed line = raw input; y-axis zoomed). Denoising = adaptive bilateral filter, CLAHE on the L channel of LAB (clip 2, 8×8 tiles), Full = denoise → CLAHE → unsharp mask, refine = depth-map refinement. No step reduces the error on clean images (negative result). Source: results/tables/depth_ablation.csv.

## fig06_gated_preprocessing.png

Noise-gated preprocessing (Gaussian σ = 1 only when the estimated noise σ > 15; selected on the 795 NYU train images, evaluated once on the 654 test images) under synthetic degradations. It recovers 49 % / 59 % of the AbsRel damage at noise σ = 25 / 50 for Depth Anything and leaves clean, blurred and moderately dark images unchanged. Source: results/tables/depth_gated_test.csv.

## fig07_denoising_quality.png

Denoising quality against the clean image, mean over the 654 NYU test images. The adaptive bilateral filter (colour σ = 3 × estimated noise) has the best PSNR at σ = 15/25; the Gaussian filter has the best SSIM at every level. Source: results/tables/depth_denoise_quality.csv.

## fig08_depth_refinement.png

Depth-map refinement (median + bilateral filter, Canny-guided edge-aware smoothing, morphological hole filling) on the 654 NYU test images: about a third of the flying pixels are removed, while AbsRel changes by ≤ 0.001. Source: results/tables/depth_refinement_boundary.csv.

## fig09_panorama_generators.png

360° panorama generators (v2 experiment; LoRA = SD 1.5 + 360° pano LoRA, +MMIS w = our LoRA at weight w, all with circular padding except the first; 60 panoramas per configuration, CLIP/KID on four 90° crops each vs. the 500 MMIS hold-out images). Circular padding removes the wrap seam (median seam ratio 3.60 → 0.83); our MMIS LoRA does not help on panoramas (negative result); the SD 2.1 panorama model was best and was used until v5. Source: results/tables/pano_configs.csv.

## fig10_v6_shots_lora.png

v6 design-shot re-rendering (SD 1.5 + depth ControlNet img2img) with and without our MMIS LoRA at three strengths, 10 development rooms × 6 shots. The LoRA is better on KID at every strength, on CLIP at 0.35 and 0.55 but not at 0.45, and worse on BRISQUE; the mean ranks tie and the tie-break (consistency) selected no LoRA, strength 0.55. Source: results/tables/v6_shots_summary.csv.

## fig11_3d_coverage.png

3D coverage on the six demo prompts: share of ray-cast views (eight 90° views around, from the centre and 0.5 / 1.0 m off-centre, and dollhouse views from above) that hit no surface. Single-view mesh (Quick mode) vs. full-room mesh from the 360° panorama (v2). Source: results/tables/room3d_empty.csv.

## fig12_floorplan_nyu.png

Single-view floor plans on the 654 NYU test images, compared with the plan built from the ground-truth Kinect depth (same segmentation and intrinsics). Median relative wall-length error, furniture-footprint IoU and mean centroid error; median scaling (needs ground truth) shows that most of the error is the global depth scale. Source: results/tables/floorplan_nyu.csv.

## fig13_lora_loss.png

Training loss of the MMIS LoRA on SD v1.5 (rank 8, alpha 8, AdamW 8-bit, LR 1e-4 cosine, 3,000 steps × gradient accumulation 4 at 512 px, fp16, 7,028 images; 69 min on the RTX 5060 Laptop, peak 2.89 GB VRAM). Mean loss of the first / last 100 steps: 0.175 / 0.149. Source: results/tables/lora_mmis_loss.csv.

## fig14_preprocessing_examples.png

Image-processing steps, before/after. Top: LoRA training input (256 px MMIS image upsampled bicubically to 512 px and sharpened by an unsharp mask, σ 1.0, amount 0.5); an NYU test image with synthetic Gaussian noise σ = 25, after the pipeline's noise-gated Gaussian filter, and after the adaptive bilateral filter. Bottom: CLAHE (evaluated and dropped), Canny edges, and SegFormer-B2 room masks cleaned by morphological opening and closing (7 px ellipse).

## fig15_base_vs_lora.png

Stable Diffusion v1.5 without (top) and with (bottom) our MMIS LoRA, same prompt and seed per column (DDIM 30 steps, CFG 7.5, 512×512, seeds 22/33/55/66).

## fig16_depth_qualitative.png

Depth Anything (ViT-B) vs. MiDaS (DPT-Hybrid) on three NYU Depth V2 test images; predictions aligned to the ground truth by a least-squares scale and shift in disparity space (as in the evaluation), same colour scale per row (dark = far). Per-image AbsRel in the titles.
