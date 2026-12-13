# Deepfake Image Detection & Explainability System

End-to-end **Image-Only Deepfake Detection and Explainable AI (XAI)** project comparing three ~50M-parameter vision architectures at unified **`256x256`** resolution on **`Hemg/deepfake-and-real-images`**, with a local **FastAPI + React** web application optimized for an **Apple MacBook Pro M2 (8GB RAM)**.

## Architectures

| Model Family | `timm` Model Tag | Pretraining | Params | Input | XAI |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **EfficientNetV2-M** | `tf_efficientnetv2_m.in21k_ft_in1k` | ImageNet-21k → 1k | ~54.4M | `256x256` | Grad-CAM |
| **ConvNeXt-Small** | `convnext_small.fb_in22k_ft_in1k` | ImageNet-22k → 1k | ~50.2M | `256x256` | Grad-CAM |
| **SwinV2-Small** | `swinv2_small_window8_256.ms_in1k` | ImageNet-1k (`w=8`) | ~49.7M | `256x256` | Grad-CAM (`reshape_transform`) + optional Attention Map |

## Workflow: Colab + Private GitHub + Local M2 MacBook

1. **Single Source of Truth (`GitHub Private Repo`):**
   - `src/`, `configs/`, `notebooks/`, `frontend/`, `tests/`, and lightweight `artifacts/reports/` live in this repo.
   - Checkpoints (`*.pt`), dataset files, and `node_modules/` are ignored via `.gitignore`.
2. **Google Colab Training & Evaluation (Google AI Pro):**
   - Store a GitHub Personal Access Token (with `repo` read/write scope) in **Colab Secrets** under the name **`GITHUB_TOKEN`**.
   - Open any notebook in `notebooks/` (`01` → `05`), mount Google Drive, and pull the private repo securely via `userdata.get("GITHUB_TOKEN")`.
   - Dataset downloads to Colab local SSD (`/content/cache`); splits, checkpoints (`best.pt`, `last.pt`), and inference exports (`*_inference.pt`) persist to Google Drive.
3. **Local Inference & Defense Demo (MacBook Pro M2, 8GB RAM):**
   - Manually download the three `*_inference.pt` checkpoints from Google Drive into `artifacts/checkpoints/`.
   - Install local dependencies:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     pip install -r requirements-local.txt -e .
     ```
   - Build the React UI (`frontend/dist/`) and serve everything from FastAPI on `http://localhost:8000` (Phase 5).

## Dual-Agent Setup (`colab-mcp`)
- **OpenCode:** Connected to `colab-mcp` for interactive Colab notebook/script execution and training iteration.
- **Antigravity:** Connected to `colab-mcp` for architecture oversight, code review, and local FastAPI + React + XAI integration.
- See [AGENTS.md](AGENTS.md) for shared technical constraints and conventions.
