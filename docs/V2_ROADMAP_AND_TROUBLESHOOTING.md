# Deepfake Image Detection & XAI — V2 Roadmap & Engineering Troubleshooting Log

Consolidated record of every real-world failure, root-cause diagnosis, verified fix, and the locked **V2.0 → V2.3** evolution plan. Every metric below is grounded in repository artifacts or reproducible diagnostics executed on Apple MacBook Pro M2 (`8 GB` RAM, `mps`).

---

## Part 1 — Engineering Problems & Verified Solutions (V1 → Pre-V2)

### 1. Inverted Dataset Labels & Cross-Class Perceptual Conflicts (Phase 1)
- **Problem:** `Hemg/deepfake-and-real-images` stores class indices as `["Fake", "Real"]` (`0=Fake`, `1=Real`)—the inverse of our canonical contract (`real: 0`, `fake: 1`). Raw scanning (`190,335` images) also contained **`17,135` exact MD5 duplicates** and **`14,498` near-duplicate pHash matches (`d <= 4`)**, including **`2,846` cross-class conflicts** (near-identical images labeled both `real` and `fake`).
- **Root Cause:** Blindly trusting integer class IDs causes silent label inversion across training, checkpoints, and UI; splitting before deduplication leaks identical/conflicting images across Train/Val/Test.
- **Verified Solution:**
  - Case-insensitive name-based label resolution in `src/data/hf_loader.py` (raises `ValueError` on missing, unexpected, or split-inconsistent names).
  - Global pre-split MD5 + 64-bit multi-band pHash (`hash_size=8`, `hamming_threshold=4`) deduplication before stratified `80/10/10` splitting (`seed=42`).
  - **Result:** `158,702` clean images (`66,685` real / `92,017` fake), `126,964 / 15,869 / 15,869` splits, verified **`0` exact MD5** and **`0` near-pHash cross-split leakage** (`artifacts/reports/phase1_data_audit.json`).

### 2. Data Ingestion, Drive Persistence & Resumable Training Hardening (Phases 1–2)
- **Problem:** Early code reviews caught:
  - Premature PNG-encoding of `PIL.Image` payloads misclassifying `CMYK`/`YCbCr` or `F` modes.
  - `resolve_output_dir` checking leaf Drive directory existence instead of the mount root (`/content/drive`).
  - `phash_hash_size` propagation and non-byte-aligned `np.packbits` padding.
  - `--resume` ignoring prior `stopped_early` state and `total_epochs` mismatch.
  - Gradient accumulation tail-window under-scaling and missing device placement / normalization drift checks in `load_inference_checkpoint`.
- **Verified Solution:** Fixed in Phase 1 (`97726a4`, `622ad8d`) and Phase 2 (`12e26c9`, `b99a0cc`) with strict `atol=1e-4` normalization verification against `timm.data.resolve_model_data_config(model)`, atomic checkpointing, and `--resume` integrity guards.

### 3. Colab Tesla T4 `bf16` Emulation Crash (Phase 3)
- **Problem:** Evaluating `ConvNeXt-Small` on a Tesla T4 crashed inside `conv_dw` with:
  `RuntimeError: GET was unable to find an engine to execute this computation`.
- **Root Cause:** PyTorch 2.3+ `torch.cuda.is_bf16_supported()` defaults to `including_emulation=True`, returning `True` on Tesla T4 (`SM 7.5`), where cuDNN lacks native `bf16` depthwise-convolution kernels.
- **Verified Solution (`0bab4ae`):** Added `_cuda_native_bf16_supported(device)` checking `including_emulation=False` and `major >= 8` so Ampere+ GPUs (`L4`/`A100`) use `bf16` while Turing (`T4`) automatically falls back to `fp16` + `GradScaler`. Phase 3 completed cleanly on T4 in `3m19s`.

### 4. Half-Body Portrait Upload Squash Failure (Local Serving — Issue #17 / PR #18)
- **Problem:** Uploading a real-world `1546×1600` half-body face-swap photo (manipulated face ~`10%` of frame area) caused all 3 models to predict **`96.3%–98.3% REAL`**.
- **Root Cause:** All three locked models were trained on tight `256×256` face crops. Squashing the entire frame to `256×256` shrunk the manipulated face to ~`70 px` and erased blending seams; additionally, `decode_uploaded_image` did not apply EXIF orientation (`ImageOps.exif_transpose`).
- **Verified Solution (`510cc2f`, PR #18, `Closes #17`):**
  - Applied `PIL.ImageOps.exif_transpose` with pre- and post-transpose pixel-limit validation in `src/app/inference_service.py`.
  - Added thread-safe offline OpenCV **`cv2.FaceDetectorYN` (YuNet, `227 KB` ONNX)** in `src/app/face_crop.py` (`src/app/assets/face_detection_yunet_2023mar.onnx`), zero new Python dependencies.
  - **Result on the exact `1546×1600` upload (`box=[367, 72, 1013, 718]`, `507.4 MB` peak RAM on `mps`):**
    - `EfficientNetV2-M`: `96.3% REAL` → **`72.1% FAKE`**
    - `ConvNeXt-Small`: `97.6% REAL` → **`73.6% FAKE`**
    - `SwinV2-Small`: `98.3% REAL` → **`97.0% FAKE`**
  - Curated `artifacts/samples/` images always return `sample_bypassed` to keep Phase 3 benchmark metrics 100% reproducible.

### 5. Cross-Generator Generalization Gap (Domain Shift — Scheduled for V2.2)
- **Problem:** Modern Diffusion-generated images (e.g., an AI-edited Mona Lisa portrait: `528×434`) were predicted **`93%–98% REAL`** by all 3 models—even after manual face cropping.
- **Root Cause:** V1 models were trained exclusively on `Hemg/deepfake-and-real-images` (GAN/FaceSwap manipulation traces). Diffusion/autoregressive generators (`Midjourney`, `Nano Banana`, `Flux`, `SDXL`) leave completely different spectral and spatial signatures (**Cross-Generator Generalization Gap**).
- **Planned Solution:** Addressed structurally in **Milestone V2.2** (Dedicated General Modern AI-Image Detector trained across multiple modern generators with JPEG/WebP robustness and strict Leave-One-Generator-Out evaluation).

### 6. Priority #0 — Pre-V2.1 XAI / Grad-CAM Faithfulness Audit
User inspection correctly spotted faulty Grad-CAM heatmaps. We ran a quantitative **Occlusion Sensitivity (`32×32` patch perturbation, logit margin drop)** audit on Apple M2 (`mps`) across `real_004`, `fake_004`, `fake_005`, and `fake_001` comparing current target layers against candidate fixes:

| Model | Configuration | Mean Occlusion Corr | Per-Image Corr (`real_004`, `fake_004`, `fake_005`, `fake_001`) | `Corr(real_004, fake_004)` *(Static-Blob Check)* | Diagnosis |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **EfficientNetV2-M** | `conv_head` + Grad-CAM *(Current — Broken)* | **`-0.161`** | `[-0.43, +0.02, +0.11, -0.34]` | `-0.218` | Hooks **pre-BN/SiLU** where face activations are negative (`[-0.38, 0.03]`); `ReLU` erases the face (`center/border = 0.02–0.11`) and leaves corners `(7,0)`/`(7,7)`. |
| **EfficientNetV2-M** | `bn2` (`8×8`, `1280` ch) + HiResCAM *(Selected — V2.0)* | **`+0.383`** *(12-sample)* | `4m=+0.362`, `min=-0.022`, `occ_raw=+0.354` | `+0.734` | Fixes pre-BN sign inversion across all real & fake samples (`c/b=[2.88, 2.55, 2.79]`). |
| **EfficientNetV2-M** | `blocks[-2]` (`8×8`, `304` ch) + HiResCAM *(Rejected on 12-sample audit)* | `+0.384` *(12-sample)* | `4m=+0.547`, `min=-0.107`, `occ_raw=+0.346` | `-0.147` | Actually `8×8` (not `16×16`); failed `c/b > 0.5` on `real_004` (`0.21`) and `real_005` (`0.04`), highlighting shirt/poster instead of the face. |
| **SwinV2-Small** | `layers[-1]` + Grad-CAM *(Old — Collapsed)* | `+0.312` *(12-sample)* | `4m=+0.261` *(center-bias artifact)* | **`+1.000`** | **Critical static-blob collapse:** produces a virtually identical center box across unrelated real & fake images (`real_vs_fake_corr = 0.999–1.000`). |
| **SwinV2-Small** | **`layers[-2]` (`16×16`, `384` ch) + HiResCAM** *(Selected — V2.0)* | `+0.196` *(12-sample)* | `4m=+0.203`, `occ_raw=+0.095` | **`+0.343`** | Breaks static collapse (`1.000 → 0.343`), 4× finer grid with eyes/nose/mouth localization. |
| **ConvNeXt-Small** | `stages[-1]` (`8×8`, `768` ch) + HiResCAM *(Kept — V2.0)* | **`+0.290`** *(12-sample)* | `4m=+0.448`, `occ_raw=+0.147` | `+0.811` | Positive faithfulness preserved; `stages[-2]` regressed faithfulness and produced 8/12 flat maps under HiResCAM. |

> **Action Rule:** Because XAI directly guides forensic trust and debugging, **Milestone V2.0 (XAI Faithfulness Fix)** MUST land and pass regression tests **before** starting V2.1.

---

## Part 2 — Locked V2 Evolution Roadmap

```text
V2.0 (XAI Fix — Priority #0)
  └── V2.1 (Multi-Face + Unified Ensemble + PDF Export)
        └── V2.2 (General Modern AI Detector — Any Content: Nano Banana, Midjourney, ...)
              └── V2.3 (Dual-Engine Smart Router under 8 GB M2 Single-Model Cache)
```

### Milestone V2.0 — Fix XAI & Grad-CAM Faithfulness *(Priority #0 · Completed & Merged in PR #20, Closes #19)*
- Updated `src/xai/gradcam.py` to binary class-contrast logit score (`logits[0, t] - logits[0, 1 - t]`) and faithful elementwise **HiResCAM** while keeping `generate_gradcam(...)` signature and `method="gradcam"` unchanged.
- Updated `EfficientNetV2-M` (`src/models/efficientnetv2.py`) from pre-BN `conv_head` to post-BN/SiLU **`bn2` (`8×8`, `1280` ch)** after a 12-sample MPS benchmark showed `blocks[-2]` is also `8×8` (`304` ch, not `16×16`), failed `center/border > 0.5` on `real_004` (`0.21`) and `real_005` (`0.04`), and highlighted clothing/background instead of the face — whereas `bn2` achieved `occ_pos` 12-sample mean `+0.383` (`min=-0.022`), `occ_raw` `+0.354`, `center/border=[2.88, 2.55, 2.79]`, and `rvf_corr=+0.734`.
- Updated `SwinV2-Small` (`src/models/swinv2.py`) from collapsed `layers[-1]` to **`layers[-2]` (`16×16`, `384` ch)** (`Corr(real_004, fake_004): +1.000 → +0.343`, `occ_pos` 12-sample mean `+0.196`), keeping `get_attention_module` / `get_attention_geometry` on `layers[-1].blocks[-1]`.
- Kept `ConvNeXt-Small` (`src/models/convnext.py`) on **`stages[-1]` (`8×8`, `768` ch)** (`occ_pos` 4-sample `+0.448`, 12-sample `+0.290`, `rvf_corr=+0.811`; `stages[-2]` regressed faithfulness and produced 8/12 flat maps under HiResCAM).
- Added unit tests (`tests/test_models.py`, `tests/test_xai_cleanup.py`) and real-checkpoint regression tests (`tests/test_xai_faithfulness.py`) asserting non-flat maps, `Corr(real_004, fake_004) < 0.90`, positive occlusion correlation, `EfficientNetV2-M` `center/border > 0.5`, and `count_registered_hooks == 0`.

### Milestone V2.1 — Product Quality, Multi-Face & PDF Report *(Local · No Retraining)*
1. **Multi-Face Pipeline (`src/app/face_crop.py`, `src/app/inference_service.py`):**
   - **Inverted Loop Order (Strict 8 GB M2 Cache Discipline):** Load Model 1 once → evaluate **all valid faces** → evict Model 1 → load Model 2 once → evaluate all valid faces → evict → Model 3. (A 6-face photo loads each checkpoint **1×**, never `6×`.)
   - **No Hard Face Count Cap:** Do **not** impose an arbitrary `max_faces` cap; instead, filter out faces whose crop region is too small / pixelated below a calibrated minimum pixel dimension threshold (returning them cleanly as skipped tiny faces so noise never triggers bogus verdicts).
   - **Editorial Minimalism UI:** Render numbered, color-coded bounding boxes directly on the oriented original image (`Face #1 · REAL`, `Face #2 · FAKE`); clicking any face opens its per-model breakdown and on-demand Grad-CAM / SwinV2 Attention map.
   - **Benchmark Preservation:** Curated `artifacts/samples/` images MUST continue returning `sample_bypassed` untouched.
2. **Unified Ensemble Verdict + Full Per-Model Transparency:**
   - Compute a single unified verdict across all 3 backbones (`REAL` / `FAKE` / `UNCERTAIN` when split or low-confidence) **while always displaying every individual model's verdict, probabilities, latency, and XAI map**.
3. **Metadata / EXIF / C2PA Forensic Layer *(Deferred / Parked)*:**
   - **Status:** Parked while the user completes dedicated research. **Do not implement yet** — explicitly revisit and confirm requirements with the user before designing this module.
4. **Full PDF Forensic Report Export:**
   - One-click PDF export containing image metadata/SHA-256 hash, oriented input & detected face boxes, unified verdict + per-model breakdown, latency/RAM telemetry, and aligned XAI visualizations.

### Milestone V2.2 — General Modern AI-Image Detector *(Any Content · Colab GPU)*
- Build a **single general-purpose detector** covering **both human portraits and non-human content** (animals, landscapes, objects, fantasy art) generated by modern tools (**`Nano Banana`**, **`Midjourney`**, `Flux`, `SDXL`, etc.).
- Train on a curated, deduplicated multi-generator dataset with **JPEG/WebP social-media compression augmentation** and evaluate strictly via **Leave-One-Generator-Out** zero-shot benchmarks (plus real-world social-media robustness curves).
- Compare candidate generalization backbones (e.g., `ConvNeXt-Small` multi-gen + frequency/compression augmentation vs. frozen `CLIP`/`DINOv2` + lightweight head) keeping inference weights compact for 8 GB MacBook M2.

### Milestone V2.3 — Dual-Engine Smart Router *(Unified Image Verification)*
- Unify both specialist engines inside the single-process FastAPI + Editorial Minimalism app under strict Single-Model Cache (`<= 1` loaded model at a time):
  1. **General Modern AI Engine (Full Image / Patches):** Detects full-image AI generation across any subject (humans, animals, landscapes, fantasy).
  2. **Multi-Face Deepfake Specialist (Per-Face Crops):** Runs when `YuNet` detects valid face(s) to catch partial face-swaps / inpainting inside otherwise authentic photographs.
- Final verdict clearly distinguishes: `Authentic`, `AI-Generated (Full Image)`, `Face-Swapped (Face #k of N)`, and `Uncertain / Needs Review`.
