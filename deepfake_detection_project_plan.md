# Deepfake Image Detection & Explainability System — Engineering Plan

## 1. Project Overview & Engineering Goals
This project builds an end-to-end **Image-Only Deepfake Detection and Explainable AI (XAI) System** designed for a university course defense.

- **Training & Evaluation Environment:** Google Colab (**Google AI Pro** plan: CPU High-RAM for Phase 1, **L4 / A100** GPUs for Phase 2 training, **T4 / L4** for Phase 3 evaluation).
- **Local Inference & Demo Environment:** Apple MacBook Pro (**M2, 8GB Unified RAM, 256GB SSD**) running an interactive **FastAPI + React** web application locally on `http://localhost:8000` with strict memory management and on-demand XAI generation.
- **Core Research & Engineering Objectives:**
  - Compare three distinct, parameter-matched (~50M params) vision architectures on identical `256x256` inputs and exact same dataset splits:
    1. `tf_efficientnetv2_m.in21k_ft_in1k` (~54.4M params) — Efficient MBConv / Fused-MBConv CNN
    2. `convnext_small.fb_in22k_ft_in1k` (~50.2M params) — Modernized Pure CNN
    3. `swinv2_small_window8_256.ms_in1k` (~49.7M params) — Hierarchical Shifted-Window Vision Transformer (native `256x256`, `window_size=8`)
  - Evaluate quantitative classification metrics (Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix) and local system metrics (inference latency, XAI latency, peak RAM footprint).
  - Generate visual attribution maps **on demand** (**Grad-CAM** across all three backbones with `reshape_transform` for SwinV2-Small, plus optional **SwinV2 Attention Map**) while immediately releasing hooks, gradients, and tensors after each request.
  - Serve a responsive local **FastAPI + React** web UI on `http://localhost:8000` supporting single-model or 3-model live comparison, Side-by-Side Original + XAI Heatmap with an Opacity Slider, curated test samples, and a Benchmark Dashboard tab.

---

## 2. Scope, Dataset & Leakage Prevention Strategy
- **Input Scope:** Static RGB images only (`256x256` unified input resolution). Video frame extraction and audio/multimodal pipelines are excluded to guarantee low-latency local inference and predictable memory usage within 8GB unified RAM.
- **Dataset Source:** Full **`Hemg/deepfake-and-real-images`** (~190k images, native `256x256`) on Hugging Face, streamed/cached to Colab local SSD (`/content/cache`) during execution.
- **Phase 1 — Data Integrity & Leakage Prevention:**
  - Audit class balance (`real` vs. `fake`) and filter corrupted/unreadable files or invalid image modes.
  - Run exact **MD5 deduplication** followed by near-duplicate **Perceptual Hashing (`pHash`, hash_size=8, Hamming threshold=4)** **before** splitting to guarantee zero train/val/test leakage.
  - Perform deterministic, stratified **`80% Train / 10% Val / 10% Test`** split (`seed=42`).
  - Persist exact split manifests (`train.csv`, `val.csv`, `test.csv`) and deduplication audit reports to Google Drive (`artifacts/splits/` and `artifacts/reports/`) so every architecture trains and evaluates on identical partitions.

---

## 3. Model Architectures & Comparative Evaluation
We evaluate three distinct ~50M-parameter vision architectures at unified **`256x256`** resolution:

| Model Family | `timm` Identifier | Pretraining | Params | XAI Method |
| :--- | :--- | :--- | :--- | :--- |
| **EfficientNetV2-M** | `tf_efficientnetv2_m.in21k_ft_in1k` | ImageNet-21k → 1k | ~54.4M | Grad-CAM |
| **ConvNeXt-Small** | `convnext_small.fb_in22k_ft_in1k` | ImageNet-22k → 1k | ~50.2M | Grad-CAM |
| **SwinV2-Small** | `swinv2_small_window8_256.ms_in1k` | ImageNet-1k (`256x256`, `w=8`) | ~49.7M | Grad-CAM (`reshape_transform`) + optional Attention Map |

### Evaluation Metrics
- **Classification Metrics:** Accuracy, Precision, Recall, F1-Score, ROC-AUC, and Confusion Matrix on the held-out test set.
- **System & Local Demo Metrics (`MacBook Pro M2, 8GB RAM`):** Single-image inference latency (ms), on-demand XAI generation latency (ms), and peak RAM footprint on `http://localhost:8000`.

---

## 4. Data Preprocessing & Training Protocol (Phase 2)
- **Model-Specific Normalization:** Query `timm.data.resolve_model_data_config` per backbone (`(0.5, 0.5, 0.5)` mean/std for `tf_efficientnetv2_m.in21k_ft_in1k`; ImageNet `(0.485, 0.456, 0.406)` / `(0.229, 0.224, 0.225)` for `convnext_small.fb_in22k_ft_in1k` and `swinv2_small_window8_256.ms_in1k`).
- **Artifact-Preserving Augmentation:** `RandomHorizontalFlip(p=0.5)` and mild `ColorJitter` during training; avoid aggressive JPEG recompression, heavy blur, or extreme geometric warping that erase subtle synthetic artifacts.
- **Optimization & Scheduling:**
  - Loss: 2-class `CrossEntropyLoss` with `label_smoothing=0.05`.
  - Optimizer & Schedule: `AdamW`, Cosine Annealing LR schedule with `1` epoch linear warmup.
  - Precision: Mixed Precision `auto` (`bf16` on L4/A100, `fp16` fallback on T4).
  - Early Stopping: Monitor `val_roc_auc` (max `10` epochs, `patience=3`).
- **Checkpointing & Export:**
  - Persist `best.pt` and `last.pt` per epoch to Google Drive with `--resume` support for Colab session recovery.
  - Export stripped, lightweight **inference-only checkpoints** (`*_inference.pt`, no optimizer/scheduler state) for manual download to local `artifacts/checkpoints/`.

---

## 5. Explainable AI (XAI) & 8GB M2 Memory Discipline (Phase 4)
- **Unified Visual Comparison:** **Grad-CAM** on all three models (final conv stage for `EfficientNetV2-M` and `ConvNeXt-Small`; final stage with token-to-spatial `reshape_transform` for `SwinV2-Small`) plus optional **SwinV2 Attention Map** to compare gradient-based vs. attention-based attribution.
- **Strict 8GB Unified RAM Management:**
  - Attribution maps are generated **on demand** only when requested in the UI (never precomputed or bulk-cached).
  - Use a **Single-Model Cache** and execute 3-model comparisons **sequentially** (one model loaded/active at a time on MPS/CPU).
  - Immediately after generating and encoding each heatmap overlay, remove forward/backward hooks, clear gradients and temporary tensors, and run `gc.collect()` + `torch.mps.empty_cache()` (when MPS is active).

---

## 6. Local Web Application (`FastAPI + React`, Phase 5)
- **Single-Command Defense Serving:** During development, Vite runs normally; for demos and defense, build React (`frontend/dist/`) and let **FastAPI** serve the static frontend + REST API from a single process on **`http://localhost:8000`** with zero Node.js RAM overhead.
- **UI Views & Capabilities:**
  1. **Live Detection & XAI:** Drag-and-drop image upload or selection from curated test samples (`artifacts/samples/`); single-model or 3-model comparison; predicted class (`Real` vs. `Fake`), class probabilities, inference latency, XAI latency, and peak RAM footprint; **Side-by-Side Original + XAI Heatmap** viewer with interactive **Opacity Slider**.
  2. **Benchmark Dashboard:** Displays held-out Test Set comparison metrics and Confusion Matrices loaded from `artifacts/reports/`.

---

## 7. Colab ↔ GitHub ↔ Local Workflow & MCP Integration
- **Single Source of Truth (`Private GitHub Repo`):** `abdelhamid-almeldeen/deepfake-image-detection` holds `src/`, `configs/`, `notebooks/`, `frontend/`, `tests/`, and lightweight `artifacts/reports/`. Heavy checkpoints, raw datasets, and virtual environments are excluded via `.gitignore`.
- **Colab Integration:** Thin runner notebooks (`notebooks/`) mount Google Drive, securely clone/pull the private repo using **Colab Secrets** (`GITHUB_TOKEN` — never hardcoded or printed), install `requirements-colab.txt`, cache Hugging Face data on Colab local SSD (`/content/cache`), and invoke `src/` modules.
- **Separated Dependencies:** `requirements-colab.txt` for Colab training/evaluation; `requirements-local.txt` for local MacBook M2 FastAPI + PyTorch MPS + XAI + tests.
- **Dual-Agent MCP Bridge (`colab-mcp`):** Configured for both **OpenCode** (primary Colab coding/execution agent) and **Antigravity** (architecture, code review, and oversight) to collaborate seamlessly with live Colab runtimes.

---

## 8. Repository Structure
```text
deepfake-image-detection/
├── AGENTS.md
├── README.md
├── deepfake_detection_project_plan.md
├── pyproject.toml
├── requirements-colab.txt
├── requirements-local.txt
├── .gitignore
├── configs/
│   ├── dataset.yaml
│   ├── train_efficientnetv2.yaml
│   ├── train_convnext.yaml
│   └── train_swinv2.yaml
├── notebooks/
│   ├── 01_eda_and_splits.ipynb
│   ├── 02_train_efficientnetv2_m.ipynb
│   ├── 03_train_convnext_small.ipynb
│   ├── 04_train_swinv2_small.ipynb
│   └── 05_evaluation_and_error_analysis.ipynb
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── hf_loader.py
│   │   ├── dedup.py
│   │   ├── splits.py
│   │   └── transforms.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── factory.py
│   │   ├── efficientnetv2.py
│   │   ├── convnext.py
│   │   └── swinv2.py
│   ├── training/
│   │   ├── __init__.py
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   ├── metrics.py
│   │   └── export.py
│   ├── xai/
│   │   ├── __init__.py
│   │   ├── gradcam.py
│   │   ├── swin_attention.py
│   │   └── memory_utils.py
│   └── app/
│       ├── __init__.py
│       ├── main.py
│       ├── schemas.py
│       └── inference_service.py
├── frontend/
│   └── README.md
├── artifacts/
│   ├── splits/.gitkeep
│   ├── checkpoints/.gitkeep
│   ├── reports/.gitkeep
│   └── samples/.gitkeep
└── tests/
    ├── __init__.py
    ├── test_splits.py
    ├── test_models.py
    └── test_xai_cleanup.py
```

---

## 9. Phased Execution Roadmap
1. **Phase 1 — Dataset & Split Verification (Colab CPU High-RAM):** Load `Hemg/deepfake-and-real-images`, filter corrupted files, run MD5 + pHash deduplication, generate deterministic stratified `80/10/10` splits, and save manifests + audit report to Drive.
2. **Phase 2 — Multi-Architecture Training (Colab L4/A100):** Train `EfficientNetV2-M`, `ConvNeXt-Small`, and `SwinV2-Small` at `256x256` on identical splits with Drive checkpointing (`--resume`), and export `*_inference.pt` checkpoints.
3. **Phase 3 — Comparative Evaluation & Error Analysis (Colab T4/L4):** Evaluate all three models on the held-out test set, generate metrics JSON + confusion matrices in `artifacts/reports/`, and export curated sample images.
4. **Phase 4 — On-Demand XAI Module (`src/xai/`, MacBook M2):** Implement Grad-CAM (all 3 models) + optional SwinV2 Attention Map with sequential execution, hook removal, and MPS/RAM cleanup tests.
5. **Phase 5 — Local `FastAPI + React` Web App & Defense Polish (MacBook M2):** Build FastAPI endpoints + React Live Detection/XAI & Benchmark Dashboard UI, bundle `frontend/dist/`, benchmark latency & peak RAM on `http://localhost:8000`, and prepare defense notes.
