# Deepfake Image Detection & Explainable AI — Defense Notes

Evidence-backed technical briefing and 5-minute defense runbook. Every metric below is grounded directly in persisted repository artifacts:
- Phase 1 audit: `artifacts/reports/phase1_data_audit.json`
- Phase 2 training logs: `artifacts/reports/train_{efficientnetv2_m,convnext_small,swinv2_small}_history.json`
- Phase 3 held-out test report: `artifacts/reports/test_benchmark_report.json`
- Local M2 MPS benchmark: `artifacts/reports/local_m2_benchmark.json`

---

## 1. Executive Summary & Research Question

**Research Question:** When ~50M-parameter vision architectures from three distinct inductive-bias families are trained under an identical, leakage-free data split (`256x256` RGB) and artifact-preserving optimization protocol, how do they compare on (a) held-out generalization, (b) shared vs. architecture-specific failure modes, and (c) real-time inference and on-demand Explainable AI (XAI) under strict **8 GB unified RAM** constraints?

| Architecture Family | Short Name | Locked `timm` Model Tag | Params | Native Normalization (`timm`) | XAI Methods |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **MBConv / Fused-MBConv CNN** | `efficientnetv2_m` | `tf_efficientnetv2_m.in21k_ft_in1k` | ~54.4M | `(0.5, 0.5, 0.5)` / `(0.5, 0.5, 0.5)` | Grad-CAM (`conv_head`) |
| **Modernized Pure CNN** | `convnext_small` | `convnext_small.fb_in22k_ft_in1k` | ~50.2M | ImageNet `(0.485, 0.456, 0.406)` / `(0.229, 0.224, 0.225)` | Grad-CAM (`stages[-1]`) |
| **Hierarchical Shifted-Window Transformer** | `swinv2_small` | `swinv2_small_window8_256.ms_in1k` | ~49.7M | ImageNet `(0.485, 0.456, 0.406)` / `(0.229, 0.224, 0.225)` | Grad-CAM (`layers[-1]` + `reshape_transform`) & SwinV2 Attention Map |

---

## 2. Phase 1 — Data Integrity & Leakage Prevention

Dataset: **`Hemg/deepfake-and-real-images`** at native `256x256` RGB (single Hugging Face source split `train`, verified by `phase1_data_audit.json`).

- **Explicit Label Canonicalization:** The Hugging Face source schema orders class indices as `["Fake", "Real"]` (`0=Fake`, `1=Real`). Phase 1 explicitly resolves labels by class name into the canonical project contract **`real: 0, fake: 1`**, preventing silent label inversion across training, evaluation, and UI inference.
- **Image Integrity Audit:** `190,335` raw images audited (`95,201` real / `95,134` fake) → **`0` corrupted** and **`0` invalid-mode** images (`190,335` valid).
- **Pre-Split Deduplication (`31,633` removed, ~`16.6%`):**
  1. **Exact MD5:** `17,135` exact byte duplicates removed (`0` cross-class conflicts) → `173,200` remaining.
  2. **Near-Duplicate pHash (`hash_size=8`, Hamming `d <= 4`):** `14,498` perceptual near-duplicates removed (**including `2,846` cross-class conflicts**) → **`158,702` unique clean corpus**.
- **Cleaned Corpus Class Balance:** `66,685` `real` (`42.02%`) and `92,017` `fake` (`57.98%`).
- **Deterministic Stratified `80 / 10 / 10` Splits (`seed=42`):**
  - **Train:** `126,964` (`53,349` real / `73,615` fake; `80.00%`)
  - **Validation:** `15,869` (`6,668` real / `9,201` fake; `10.00%`)
  - **Held-Out Test:** `15,869` (`6,668` real / `9,201` fake; `10.00%`)
- **Post-Split Leakage Verification (`passed: true`):** **`0`** exact MD5 cross-split overlaps and **`0`** near-pHash cross-split overlaps.

---

## 3. Phase 2 — Fair Training Protocol & Convergence

Shared locked hyperparameters across all three runs (`configs/train_*.yaml`, `src/training/train.py`):
- **Loss & Regularization:** `CrossEntropyLoss(label_smoothing=0.05)` (`real`, `fake`)
- **Optimizer & Schedule:** `AdamW`, Cosine Annealing LR with **`1` linear warmup epoch**, `batch_size=64`, `grad_accum_steps=1`
- **Precision & Early Stopping:** `mixed_precision="auto"` (hardware-native `bf16` on L4/A100, `fp16` fallback on T4), max `10` epochs, early stopping on `val_roc_auc` (`patience=3`)
- **Artifact-Preserving Augmentations:** `RandomHorizontalFlip(p=0.5)` and mild `ColorJitter(0.05, 0.05, 0.05, 0.01)` only (no aggressive JPEG recompression, heavy blur, or geometric distortion that would erase manipulation traces)

| Model | LR / Weight Decay | Best Epoch / Completed | Best Val ROC-AUC | Inference Checkpoint Size (`*_inference.pt`) |
| :--- | :---: | :---: | :---: | :---: |
| **EfficientNetV2-M** | `3.0e-4` / `1.0e-2` | `3 / 6` (early stopped) | `0.998915` | `203.1 MiB` (`212,974,779 B`) |
| **ConvNeXt-Small** | `1.0e-4` / `5.0e-2` | `3 / 6` (early stopped) | `0.999311` | `188.8 MiB` (`197,938,151 B`) |
| **SwinV2-Small** | `1.0e-4` / `5.0e-2` | `6 / 9` (early stopped) | `0.999232` | `186.9 MiB` (`195,983,739 B`) |

---

## 4. Phase 3 — Held-Out Test Benchmark & Cross-Architecture Error Analysis

Evaluated sequentially on the identical **`15,869`-image held-out test set** (`6,668` real, `9,201` fake; threshold `0.5`):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | FP (`real→fake`) | FN (`fake→real`) | Total Errors |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **ConvNeXt-Small** *(Best)* | **`98.86%`** | `99.38%` | **`98.65%`** | **`0.9901`** | **`0.9993`** | `57` | **`124`** | **`181`** |
| **SwinV2-Small** | `98.78%` | `99.28%` | `98.61%` | `0.9894` | `0.9991` | `66` | `128` | `194` |
| **EfficientNetV2-M** | `98.48%` | **`99.48%`** | `97.89%` | `0.9868` | `0.9989` | **`47`** | `194` | `241` |

*Exact unrounded values: `ConvNeXt-Small` (`0.988594` Acc, `0.990128` F1, `0.999255` AUC), `SwinV2-Small` (`0.987775` Acc, `0.989422` F1, `0.999100` AUC), `EfficientNetV2-M` (`0.984813` Acc, `0.986798` F1, `0.998892` AUC).*

### Key Architectural Insights
- **`ConvNeXt-Small` Wins Overall with Zero Val-to-Test Gap:** Achieves the highest Accuracy (`98.86%`), Recall (`98.65%`), F1 (`0.9901`), and ROC-AUC (`0.9993`) with virtually zero drop from validation ROC-AUC (`0.999311` val → `0.999255` test). Depthwise `7x7` modernized conv blocks capture both fine high-frequency synthesis artifacts and broader facial structure.
- **`SwinV2-Small` Closely Trails on Global/Window Structure:** `98.78%` Accuracy / `0.9991` ROC-AUC (`194` errors — only `13` more errors than `ConvNeXt-Small`), showing shifted-window attention excels at structural coherence even with ImageNet-1k pretraining (`ms_in1k`).
- **`EfficientNetV2-M` Precision/Recall Trade-Off:** Highest Precision (`99.48%`) and fewest False Positives (`47` FP vs `57` and `66`), meaning fewer genuine images are falsely flagged, at the cost of higher False Negatives (`194` FN).
- **Complementary Failure Modes (`cross_model_error_analysis`):** Across all `15,869` test images, only **`86` shared errors** fail on all 3 models simultaneously, whereas **`49`** (`ConvNeXt-Small`), **`65`** (`SwinV2-Small`), and **`104`** (`EfficientNetV2-M`) errors are unique to a single architecture—quantitatively justifying multi-architecture side-by-side comparison.

---

## 5. Phase 4 & 5 — On-Demand XAI & MacBook Pro M2 (8GB RAM) Discipline

Measured against a live single-process `uvicorn` server on **Apple MacBook Pro M2 (`8.0 GB` RAM, `macOS 27.2.1`, PyTorch `2.15.0` `mps`)** with built static React assets (`frontend/dist/`), `1` warmup pass + `5` measured runs (`fake_001`):

| Mode / Model | XAI Mode | Inference `mean (min–max)` ms | XAI `mean (min–max)` ms | Peak RAM `mean (max)` MB |
| :--- | :--- | ---: | ---: | ---: |
| **EfficientNetV2-M** | `none` | `151.64 (148.34–153.84)` | `0.0` | `527.12 (527.17)` |
| **ConvNeXt-Small** | `none` | `52.63 (50.63–54.47)` | `0.0` | `534.38 (534.38)` |
| **SwinV2-Small** | `none` | `66.66 (52.91–115.10)` | `0.0` | `593.32 (599.28)` |
| **EfficientNetV2-M** | `gradcam` | `155.86 (140.48–172.19)` | `581.67 (548.31–661.67)` | `531.81 (532.44)` |
| **ConvNeXt-Small** | `gradcam` | `50.49 (49.57–51.10)` | `273.47 (268.29–284.88)` | `539.84 (542.36)` |
| **SwinV2-Small** | `gradcam` | `59.41 (52.71–67.29)` | `296.66 (290.21–302.62)` | `566.52 (601.09)` |
| **SwinV2-Small** | `swin_attention` | `61.10 (56.60–66.30)` | `102.62 (101.45–103.37)` | `457.19 (457.19)` |
| **Sequential All-3 (`model="all"`)** | `none` | `287.03 (281.63–295.53)` | `0.0` | `554.15 (627.20)` |
| **Sequential All-3 (`model="all"`)** | `gradcam` | `286.03 (266.32–323.14)` | `1200.46 (1147.96–1264.13)` | `618.51 (637.67)` |

*Cold first-load HTTP roundtrip (checkpoint load + MPS first-kernel compile): `EfficientNetV2-M` `2371.45 ms`, `ConvNeXt-Small` `1026.06 ms`, `SwinV2-Small` `1156.81 ms`.*

### 8GB Unified RAM Stability Proof (10 Alternating XAI Requests)
- **Single-Model Cache:** Thread-safe `InferenceService` holds `<= 1` `nn.Module` (`max_cached_models_observed = 1`); `model="all"` explicitly runs `efficientnetv2_m → convnext_small → swinv2_small` sequentially with intermediate eviction (`cached_model = null` post-comparison).
- **Hook & Tensor Hygiene:** Every XAI `finally` block removes all forward/backward hook handles (`count_registered_hooks == 0`), zeroes/clears gradients, deletes intermediate tensors, and invokes `gc.collect() + torch.mps.empty_cache()`.
- **10-Iteration Alternating Pass (`fake_001` / `real_001`, Grad-CAM + SwinV2 Attention):** `rss_start = 580.56 MB` → `rss_end = 393.08 MB`, `max_rss = 604.52 MB` (peak `635.70 MB` = ~`7.8%` of 8 GB RAM), `net_drift = -187.48 MB` (flat, zero leak).
- **Zero Node.js Serving Overhead:** FastAPI serves `frontend/dist/` statically on `http://localhost:8000` (no Node/Vite runtime active during defense).

---

## 6. Live Defense Demo Script (5-Minute Runbook)

### Pre-Demo Launch & Sanity Check (~30s)
```bash
cd "/Users/3bdo/Documents/work-space/Deep fake"
.venv/bin/uvicorn src.app.main:app --host 127.0.0.1 --port 8000
```
Verify readiness in another terminal (or browser tab):
```bash
curl -s http://127.0.0.1:8000/api/health
# Expect: status="ok", device="mps", all 3 checkpoints available=true
```
Open **`http://localhost:8000`** in Chrome/Safari.

### Step-by-Step Live Walkthrough (~4.5 min)
1. **Curated Sample & Single-Model Baseline (~45s):**
   - Point out the top telemetry bar (`Device: MPS`, `Cache: Idle`, live `Process RAM`).
   - Click a curated test sample (e.g., `real_001` or `fake_001`), keep `ConvNeXt-Small` + XAI `Off`, and run inference (~`53 ms` warm forward pass). Highlight the crisp `Real`/`Fake` probability split and ~`534 MB` RSS.
2. **Sequential 3-Model Comparison + Grad-CAM (~90s):**
   - Switch selector to **`All 3 Models`** with **`Grad-CAM`** enabled and run on **`fake_001`** (note `fake_001` is a curated *challenging* test sample where `EfficientNetV2-M` predicts `real` while `ConvNeXt-Small` and `SwinV2-Small` catch `fake`, illustrating our `cross_model_error_analysis` finding!).
   - Point out the sequential execution (`~286 ms` total inference, `~1.2 s` total Grad-CAM across all 3 models, peak `< 640 MB` RAM) and highlight how the 3 `256x256` Grad-CAM overlays focus on distinct spatial regions across architectures.
3. **SwinV2 Attention Map + Interactive Opacity Slider (~60s):**
   - Switch to **`SwinV2-Small`** → **`SwinV2 Attention Map`** (`~103 ms` forward-only attention XAI vs `~297 ms` Grad-CAM).
   - Drag the **Opacity Slider** (`0% → 50% → 100%`) in the Side-by-Side Original + XAI Heatmap viewer so examiners can inspect exact underlying facial pixels beneath the attribution hotspot.
4. **Benchmark Dashboard Tab (~45s):**
   - Switch to **`Benchmark Dashboard`**.
   - Show the **Phase 3 Held-Out Test Comparison** (`15,869` test images; `ConvNeXt-Small` `98.86%` Acc / `0.9993` ROC-AUC), all three exported **Confusion Matrices**, Cross-Model Error Overlap (`86` shared vs `49/65/104` unique), and the **Phase 1 Dataset & Leakage Audit** (`190,335 → 158,702`, `31,633` duplicates removed, `0` cross-split leakage).

---

## 7. Examiner Q&A Cheat Sheet

1. **Why unify all three models at `256x256` RGB instead of `384x384` or `480x480`?**
   `Hemg/deepfake-and-real-images` images are natively `256x256`, and `swinv2_small_window8_256.ms_in1k` is natively pretrained at `256x256` (`window_size=8`). Upscaling `256x256` inputs to larger resolutions injects synthetic interpolation artifacts and distorts frequency/boundary cues, while keeping `256x256` preserves native signal and enables ~`50–155 ms` local M2 inference.

2. **Why run both MD5 and pHash deduplication *before* splitting?**
   Splitting before deduplication leaks identical (`17,135` MD5) or near-identical (`14,498` pHash `d <= 4`) images across train/val/test, inflating accuracy artificially. Pre-split deduplication also uncovered **`2,846` cross-class pHash conflicts** (`16.6%` redundant/conflicting images overall) and yielded verified **`0` cross-split overlaps** (`phase1_data_audit.json`).

3. **Why avoid strong JPEG recompression, heavy blur, or geometric warps during augmentation?**
   GAN and diffusion manipulators leave subtle high-frequency and upsampling/blending traces in pixel neighborhoods. Aggressive JPEG recompression or Gaussian blur destroys those discriminative artifacts and degrades generalization; therefore we restrict augmentation to artifact-preserving `RandomHorizontalFlip(0.5)` and mild `ColorJitter` (`0.05` / `0.01`).

4. **Why did `ConvNeXt-Small` outperform `EfficientNetV2-M` and slightly edge out `SwinV2-Small`?**
   `ConvNeXt-Small` combines modern Transformer-inspired macro-design (`7x7` depthwise convolutions, inverted bottlenecks, LayerNorm, GELU, ImageNet-22k pretraining) with strong local translation-equivariant inductive bias—capturing both local texture/blending inconsistencies and mid-scale facial geometry (`98.86%` Acc, `0.9993` ROC-AUC, `181` total errors vs `194` for SwinV2-Small and `241` for EfficientNetV2-M). Meanwhile, `EfficientNetV2-M` achieves the highest precision (`99.48%`, lowest FP=`47`), making the ensemble/comparison complementary.

5. **How can Grad-CAM run on `SwinV2-Small`, which outputs Transformer tokens instead of 2D feature maps?**
   In `src/models/swinv2.py`, `get_target_layer` hooks `model.layers[-1]` and `reshape_transform` converts `SwinV2` stage outputs from NHWC `(B, H, W, C)` or sequence tokens `(B, L, C)` (`H = W = sqrt(L)`) into standard NCHW `(B, C, H, W)` feature maps so gradient-weighted activation maps localize cleanly back onto the `256x256` image grid. In addition, `swin_attention.py` extracts final-stage `WindowAttention.attn_drop` maps without backward passes (`102.62 ms` vs `296.66 ms` for Grad-CAM).

6. **How do you guarantee the web app won't OOM or swap-thrash on an 8 GB MacBook Pro M2?**
   Four safeguards keep peak RSS at `~619–638 MB` (`< 8%` of 8 GB RAM): (1) exported inference-only `*_inference.pt` weights without optimizer state (`187–203 MiB`), (2) thread-safe **Single-Model Cache** loading at most 1 model at a time and evicting sequentially during 3-model comparisons, (3) **on-demand XAI** with guaranteed `finally`-block hook removal (`0` leaked hooks), gradient clearing, `gc.collect()`, and `torch.mps.empty_cache()`, and (4) serving pre-built React (`frontend/dist/`) directly from FastAPI with zero Node.js process overhead.

7. **How is model normalization prevented from drifting between CNNs and Transformers?**
   `tf_efficientnetv2_m.in21k_ft_in1k` expects `(0.5, 0.5, 0.5)` mean/std whereas `ConvNeXt-Small` and `SwinV2-Small` expect ImageNet `(0.485, 0.456, 0.406)` / `(0.229, 0.224, 0.225)`. Every training, evaluation, checkpoint-export, and inference path dynamically queries `timm.data.resolve_model_data_config(model)` and embeds the exact resolved stats into each `*_inference.pt` file.
