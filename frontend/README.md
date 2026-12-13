# Frontend (React + Vite)

This directory will house the **React + Vite** web interface built in **Phase 5**:

- **Live Detection & XAI:** Drag-and-drop image upload or curated test sample picker, single or 3-model comparison (`EfficientNetV2-M`, `ConvNeXt-Small`, `SwinV2-Small`), class probabilities, inference/XAI latency & peak RAM telemetry, and a Side-by-Side Original + XAI Heatmap viewer with an Opacity Slider.
- **Benchmark Dashboard:** Renders held-out test set metrics and confusion matrices from `artifacts/reports/`.

## Serving Modes
- **Development:** Run `npm run dev` (proxying `/api` to FastAPI on `localhost:8000`).
- **Defense / Production (8GB RAM safe):** Run `npm run build` to generate `frontend/dist/`, then start FastAPI alone (`uvicorn src.app.main:app --host 127.0.0.1 --port 8000`) so Node.js consumes zero RAM during the live demo.
