# Project Engineering Guidelines (`AGENTS.md`)

Shared instructions for **OpenCode**, **Antigravity**, and human contributors working in this repository or on connected Google Colab runtimes.

## 1. Locked Model & Resolution Specs
Do **not** change these model identifiers or input dimensions without explicit user approval:
- **Unified Input Resolution:** `256x256` RGB for all three models (matches native `Hemg/deepfake-and-real-images` scale; avoid upscaling artifacts).
- **EfficientNetV2-M:** `tf_efficientnetv2_m.in21k_ft_in1k`
- **ConvNeXt-Small:** `convnext_small.fb_in22k_ft_in1k`
- **SwinV2-Small:** `swinv2_small_window8_256.ms_in1k`
- **Normalization:** Always resolve per-model `mean` and `std` via `timm.data.resolve_model_data_config(model)` (EfficientNetV2 uses `(0.5, 0.5, 0.5)` while ConvNeXt and SwinV2 use ImageNet stats `(0.485, 0.456, 0.406)`).

## 2. Dataset & Leakage Prevention (Phase 1)
- Dataset: `Hemg/deepfake-and-real-images` (full dataset on Colab).
- Always run corrupted-image filtering, exact **MD5 deduplication**, and near-duplicate **pHash deduplication** (`hash_size=8`, `hamming_threshold=4`) **before** splitting.
- Stratified split: `80% Train / 10% Val / 10% Test` with `seed=42`.
- Save and reuse exact split manifests (`train.csv`, `val.csv`, `test.csv`) on Google Drive so all three models train and evaluate on identical partitions.

## 3. Colab, Security & Storage Rules
- **Private Repo Auth:** Never hardcode, echo, or commit `GITHUB_TOKEN` or any API keys. In Colab, read it exclusively from `google.colab.userdata.get("GITHUB_TOKEN")`.
- **Colab I/O:** Cache Hugging Face datasets on Colab local SSD (`/content/cache`), **not** on Google Drive. Persist only `splits/`, `checkpoints/`, and `reports/` to Google Drive (`/content/drive/MyDrive/deepfake-image-detection/artifacts`).
- **Checkpointing:** Save `last.pt` and `best.pt` (tracking `val_roc_auc`) after every epoch with `--resume` support. At the end of training, export stripped inference-only weights (`*_inference.pt`, no optimizer/scheduler state) for manual download to `artifacts/checkpoints/`.

## 4. Training & Augmentation Protocol (Phase 2)
- Keep augmentations artifact-preserving (`RandomHorizontalFlip(0.5)`, mild `ColorJitter`). Never apply heavy JPEG recompression, strong blur, or aggressive warps that erase synthetic manipulation traces.
- Loss: `CrossEntropyLoss(label_smoothing=0.05)` for 2 classes (`real`, `fake`).
- Optimizer/Schedule: `AdamW` + Cosine Annealing LR with `1` warmup epoch, mixed precision `auto` (`bf16` on L4/A100, `fp16` on T4), early stopping on `val_roc_auc` (max `10` epochs, `patience=3`).

## 5. Local M2 8GB RAM & XAI Rules (Phases 4 & 5)
- Generate XAI maps (**HiResCAM / Grad-CAM** via `method="gradcam"` on all 3 models with `reshape_transform` for `SwinV2-Small`, plus optional **SwinV2 Attention Map**) **on demand only**.
- In multi-model comparisons on MacBook M2 (8GB Unified RAM), load/run models **sequentially** (single-model cache), never keep all 3 active with backward graphs simultaneously.
- After every XAI pass, remove all forward/backward hooks, clear gradients/tensors, and call `gc.collect()` + `torch.mps.empty_cache()` (when MPS is available).
- For production/defense serving, serve built React (`frontend/dist/`) statically from FastAPI on `http://localhost:8000` so Node.js is not running during the demo.

## Agent skills

### Issue tracker

Issues and specs are tracked in GitHub Issues (`abdelhamid-almeldeen/deepfake-image-detection`) via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Uses the five default canonical triage labels (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout (`GLOSSARY.md` and `docs/adr/` at the repo root, created lazily). See `docs/agents/domain.md`.
