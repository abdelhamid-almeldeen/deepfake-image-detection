import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { fetchHealth, runPrediction } from "./api.js";

const FALLBACK_MODELS = [
  {
    short_name: "efficientnetv2_m",
    display_name: "EfficientNetV2-M",
    model_name: "tf_efficientnetv2_m.in21k_ft_in1k",
    checkpoint_available: false,
    supports_gradcam: true,
    supports_swin_attention: false,
  },
  {
    short_name: "convnext_small",
    display_name: "ConvNeXt-Small",
    model_name: "convnext_small.fb_in22k_ft_in1k",
    checkpoint_available: false,
    supports_gradcam: true,
    supports_swin_attention: false,
  },
  {
    short_name: "swinv2_small",
    display_name: "SwinV2-Small",
    model_name: "swinv2_small_window8_256.ms_in1k",
    checkpoint_available: false,
    supports_gradcam: true,
    supports_swin_attention: true,
  },
];

const XAI_MODES = [
  {
    id: "none",
    label: "Off (Fast Inference)",
    description: "No-grad classification only; zero XAI graph overhead.",
  },
  {
    id: "gradcam",
    label: "Grad-CAM",
    description: "Class-discriminative spatial attribution on the target stage.",
  },
  {
    id: "swin_attention",
    label: "SwinV2 Attention Map",
    description: "Final-stage shifted-window self-attention map (SwinV2-Small only).",
  },
];

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatPct(value) {
  return `${(Number(value || 0) * 100).toFixed(1)}%`;
}

function formatMs(value) {
  return `${Number(value || 0).toFixed(1)} ms`;
}

function formatMb(value) {
  return `${Number(value || 0).toFixed(1)} MB`;
}

function toPngDataUrl(b64) {
  return b64 ? `data:image/png;base64,${b64}` : null;
}

export default function App() {
  const fileInputRef = useRef(null);

  const [health, setHealth] = useState(null);
  const [healthLoading, setHealthLoading] = useState(true);
  const [selectedModel, setSelectedModel] = useState("efficientnetv2_m");
  const [xaiMode, setXaiMode] = useState("gradcam");
  const [opacity, setOpacity] = useState(0.5);

  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [isDragging, setIsDragging] = useState(false);

  const [predicting, setPredicting] = useState(false);
  const [result, setResult] = useState(null);
  const [errorBanner, setErrorBanner] = useState(null);

  const models = health?.models?.length ? health.models : FALLBACK_MODELS;
  const activeModelSpec = useMemo(
    () => models.find((item) => item.short_name === selectedModel) || models[0],
    [models, selectedModel]
  );

  const refreshHealth = useCallback(async ({ autoSelectAvailable = false } = {}) => {
    setHealthLoading(true);
    try {
      const data = await fetchHealth();
      setHealth(data);
      if (autoSelectAvailable && Array.isArray(data?.models)) {
        const firstReady = data.models.find((m) => m.checkpoint_available);
        if (firstReady) {
          setSelectedModel(firstReady.short_name);
        }
      }
    } catch (err) {
      setErrorBanner({
        code: err.code || "health_error",
        status: err.status || 0,
        message: err.message,
      });
    } finally {
      setHealthLoading(false);
    }
  }, []);

  useEffect(() => {
    refreshHealth({ autoSelectAvailable: true });
  }, [refreshHealth]);

  useEffect(() => {
    if (!selectedFile) {
      setPreviewUrl(null);
      return undefined;
    }
    const objectUrl = URL.createObjectURL(selectedFile);
    setPreviewUrl(objectUrl);
    return () => URL.revokeObjectURL(objectUrl);
  }, [selectedFile]);

  const handleSelectModel = (shortName) => {
    setSelectedModel(shortName);
    const nextSpec = models.find((m) => m.short_name === shortName);
    if (xaiMode === "swin_attention" && !nextSpec?.supports_swin_attention) {
      setXaiMode("gradcam");
    }
  };

  const acceptFile = (file) => {
    if (!file) return;
    setErrorBanner(null);
    setResult(null);
    setSelectedFile(file);
  };

  const handleClearFile = () => {
    setSelectedFile(null);
    setResult(null);
    setErrorBanner(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  const handleFileInputChange = (event) => {
    const file = event.target.files?.[0];
    if (file) {
      acceptFile(file);
    }
  };

  const handleDrop = (event) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragging(false);
    const file = event.dataTransfer?.files?.[0];
    if (file) {
      acceptFile(file);
    }
  };

  const handleDragOver = (event) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragging(true);
  };

  const handleDragLeave = (event) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragging(false);
  };

  const handleAnalyze = async (event) => {
    event.preventDefault();
    if (!selectedFile) {
      setErrorBanner({
        code: "no_file_selected",
        status: 0,
        message: "Select or drop an image file before running analysis.",
      });
      return;
    }

    setPredicting(true);
    setErrorBanner(null);
    try {
      const payload = await runPrediction({
        file: selectedFile,
        model: selectedModel,
        xai: xaiMode,
        alpha: opacity,
      });
      setResult(payload);
    } catch (err) {
      setErrorBanner({
        code: err.code || "predict_failed",
        status: err.status || 0,
        message: err.message,
      });
    } finally {
      setPredicting(false);
      refreshHealth();
    }
  };

  const originalPngUrl = toPngDataUrl(result?.original_base64);
  const heatmapPngUrl = toPngDataUrl(result?.heatmap_base64);
  const hasXaiMaps = Boolean(originalPngUrl && heatmapPngUrl);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-block">
          <div className="brand-eyebrow">256x256 Forensic Deepfake Analysis · Single-Model Cache</div>
          <h1>Deepfake Image Detection &amp; Explainable AI</h1>
        </div>

        <div className="health-strip" aria-label="Backend Telemetry">
          <span className={`pill ${health?.ready ? "pill-ready" : "pill-warn"}`}>
            {healthLoading
              ? "Checking backend..."
              : health?.ready
              ? "Models Ready"
              : "No Local Checkpoints"}
          </span>
          <span className="pill pill-neutral">
            Device: <strong>{health?.device ? health.device.toUpperCase() : "—"}</strong>
          </span>
          <span className="pill pill-neutral">
            Cache: <strong>{health?.cached_model || "Idle (0 loaded)"}</strong>
          </span>
          <span className="pill pill-neutral">
            Process RAM: <strong>{health ? formatMb(health.ram_mb) : "—"}</strong>
          </span>
          <button
            type="button"
            className="btn-secondary btn-compact"
            onClick={() => refreshHealth()}
            disabled={healthLoading}
          >
            Refresh
          </button>
        </div>
      </header>

      {errorBanner && (
        <div className="error-banner" role="alert">
          <div className="error-banner-body">
            <span className="error-code">
              {errorBanner.status ? `HTTP ${errorBanner.status}` : "Client"} · {errorBanner.code}
            </span>
            <p>{errorBanner.message}</p>
          </div>
          <button
            type="button"
            className="btn-dismiss"
            onClick={() => setErrorBanner(null)}
            aria-label="Dismiss error"
          >
            Dismiss
          </button>
        </div>
      )}

      <main className="workspace-grid">
        <section className="panel controls-panel" aria-label="Analysis Configuration">
          <form onSubmit={handleAnalyze} className="controls-form">
            <div className="section-heading">
              <h2>1. Input Image</h2>
              {selectedFile && (
                <button type="button" className="link-button" onClick={handleClearFile}>
                  Clear
                </button>
              )}
            </div>

            <div
              className={`dropzone ${isDragging ? "dropzone-active" : ""} ${
                selectedFile ? "dropzone-filled" : ""
              }`}
              onDrop={handleDrop}
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onClick={() => fileInputRef.current?.click()}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  fileInputRef.current?.click();
                }
              }}
              role="button"
              tabIndex={0}
              aria-label="Upload image by clicking or dragging and dropping"
            >
              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                className="sr-only"
                onChange={handleFileInputChange}
              />
              {previewUrl ? (
                <div className="dropzone-preview">
                  <img src={previewUrl} alt="Uploaded preview" className="preview-thumb" />
                  <div className="file-meta">
                    <span className="file-name">{selectedFile.name}</span>
                    <span className="file-size">{formatBytes(selectedFile.size)}</span>
                    <span className="file-hint">Click or drop another image to replace</span>
                  </div>
                </div>
              ) : (
                <div className="dropzone-empty">
                  <div className="dropzone-icon" aria-hidden="true">
                    +
                  </div>
                  <p className="dropzone-title">Drag &amp; drop an image or click to browse</p>
                  <p className="dropzone-subtitle">
                    Standardized server-side to 256×256 RGB before inference &amp; XAI
                  </p>
                </div>
              )}
            </div>

            <div className="section-heading">
              <h2>2. Backbone Architecture</h2>
            </div>
            <div className="model-list" role="radiogroup" aria-label="Select model">
              {models.map((item) => {
                const isSelected = item.short_name === selectedModel;
                const isCached = health?.cached_model === item.short_name;
                return (
                  <button
                    key={item.short_name}
                    type="button"
                    role="radio"
                    aria-checked={isSelected}
                    className={`model-card ${isSelected ? "model-card-selected" : ""}`}
                    onClick={() => handleSelectModel(item.short_name)}
                  >
                    <div className="model-card-top">
                      <span className="model-title">{item.display_name}</span>
                      <div className="model-badges">
                        {isCached && <span className="badge badge-cache">In Cache</span>}
                        <span
                          className={`badge ${
                            item.checkpoint_available ? "badge-ok" : "badge-missing"
                          }`}
                        >
                          {item.checkpoint_available ? "Checkpoint Ready" : "Missing .pt"}
                        </span>
                      </div>
                    </div>
                    <div className="model-id">{item.model_name}</div>
                  </button>
                );
              })}
            </div>

            <div className="section-heading">
              <h2>3. On-Demand XAI Mode</h2>
            </div>
            <div className="xai-list" role="radiogroup" aria-label="Select XAI method">
              {XAI_MODES.map((mode) => {
                const disabled =
                  mode.id === "swin_attention" && !activeModelSpec?.supports_swin_attention;
                const isSelected = xaiMode === mode.id;
                return (
                  <button
                    key={mode.id}
                    type="button"
                    role="radio"
                    aria-checked={isSelected}
                    disabled={disabled}
                    title={
                      disabled
                        ? "SwinV2 Attention Map is available only when SwinV2-Small is selected."
                        : mode.description
                    }
                    className={`xai-card ${isSelected ? "xai-card-selected" : ""}`}
                    onClick={() => setXaiMode(mode.id)}
                  >
                    <div className="xai-title-row">
                      <span className="xai-title">{mode.label}</span>
                      {disabled && <span className="badge badge-muted">SwinV2 Only</span>}
                    </div>
                    <span className="xai-desc">{mode.description}</span>
                  </button>
                );
              })}
            </div>

            <button
              type="submit"
              className="btn-primary btn-analyze"
              disabled={predicting || !selectedFile}
            >
              {predicting
                ? "Running Single-Model Inference..."
                : xaiMode === "none"
                ? `Run ${activeModelSpec.display_name} Detection`
                : `Run Detection + ${xaiMode === "gradcam" ? "Grad-CAM" : "SwinV2 Attention"}`}
            </button>
          </form>
        </section>

        <section className="results-column" aria-label="Prediction Telemetry and XAI Viewer">
          <div className="panel telemetry-panel">
            <div className="section-heading">
              <h2>Prediction &amp; Memory Telemetry</h2>
              {result && (
                <span className="telemetry-model-tag">
                  {result.model} · {result.device.toUpperCase()}
                </span>
              )}
            </div>

            {result ? (
              <div className="telemetry-content">
                <div className="verdict-row">
                  <div
                    className={`verdict-badge ${
                      result.predicted_class === "fake" ? "verdict-fake" : "verdict-real"
                    }`}
                  >
                    <span className="verdict-label">Verdict</span>
                    <strong className="verdict-value">
                      {result.predicted_class.toUpperCase()}
                    </strong>
                  </div>

                  <div className="confidence-block">
                    <div className="confidence-header">
                      <span>Confidence</span>
                      <strong>{formatPct(result.confidence)}</strong>
                    </div>
                    <div className="prob-rows">
                      <div className="prob-item">
                        <div className="prob-label-row">
                          <span>Real</span>
                          <span>{formatPct(result.probabilities.real)}</span>
                        </div>
                        <div className="bar-track">
                          <div
                            className="bar-fill bar-real"
                            style={{ width: formatPct(result.probabilities.real) }}
                          />
                        </div>
                      </div>
                      <div className="prob-item">
                        <div className="prob-label-row">
                          <span>Fake</span>
                          <span>{formatPct(result.probabilities.fake)}</span>
                        </div>
                        <div className="bar-track">
                          <div
                            className="bar-fill bar-fake"
                            style={{ width: formatPct(result.probabilities.fake) }}
                          />
                        </div>
                      </div>
                    </div>
                  </div>
                </div>

                <div className="metrics-grid">
                  <div className="metric-card">
                    <span className="metric-label">Inference Latency</span>
                    <strong className="metric-value">
                      {formatMs(result.inference_latency_ms)}
                    </strong>
                  </div>
                  <div className="metric-card">
                    <span className="metric-label">XAI Latency</span>
                    <strong className="metric-value">
                      {result.xai_method === "none" ? "Off (0 ms)" : formatMs(result.xai_latency_ms)}
                    </strong>
                  </div>
                  <div className="metric-card">
                    <span className="metric-label">Peak Process RAM</span>
                    <strong className="metric-value">{formatMb(result.peak_ram_mb)}</strong>
                  </div>
                  <div className="metric-card">
                    <span className="metric-label">XAI Method</span>
                    <strong className="metric-value">
                      {result.xai_method === "gradcam"
                        ? "Grad-CAM"
                        : result.xai_method === "swin_attention"
                        ? "SwinV2 Attention"
                        : "None"}
                    </strong>
                  </div>
                </div>
              </div>
            ) : (
              <div className="empty-state">
                <p>
                  Upload an image and click <strong>Run Detection</strong> to inspect class
                  probabilities, forward/XAI latency, and process peak RAM.
                </p>
              </div>
            )}
          </div>

          <div className="panel viewer-panel">
            <div className="viewer-header">
              <div>
                <h2>Side-by-Side Original &amp; XAI Heatmap</h2>
                <p className="viewer-subtitle">
                  256×256 standardized input alongside interactive heatmap overlay blending
                </p>
              </div>

              <div className="slider-control">
                <label htmlFor="xai-opacity-slider">
                  Heatmap Opacity: <strong>{Math.round(opacity * 100)}%</strong>
                </label>
                <input
                  id="xai-opacity-slider"
                  type="range"
                  min="0"
                  max="1"
                  step="0.01"
                  value={opacity}
                  onChange={(e) => setOpacity(Number(e.target.value))}
                  disabled={!hasXaiMaps}
                />
              </div>
            </div>

            {hasXaiMaps ? (
              <div className="side-by-side-grid">
                <figure className="image-frame">
                  <div className="square-stage">
                    <img src={originalPngUrl} alt="Standardized 256x256 original input" />
                  </div>
                  <figcaption>Standardized Original (256×256 RGB)</figcaption>
                </figure>

                <figure className="image-frame">
                  <div className="square-stage blended-stage">
                    <img
                      src={originalPngUrl}
                      alt="Original under XAI heatmap"
                      className="layer-base"
                    />
                    <img
                      src={heatmapPngUrl}
                      alt="XAI saliency heatmap overlay"
                      className="layer-heatmap"
                      style={{ opacity }}
                    />
                  </div>
                  <figcaption>
                    {result.xai_method === "gradcam" ? "Grad-CAM" : "SwinV2 Attention"} Blend (
                    {Math.round(opacity * 100)}% overlay)
                  </figcaption>
                </figure>
              </div>
            ) : result ? (
              <div className="viewer-no-xai">
                {previewUrl && (
                  <img
                    src={previewUrl}
                    alt="Analyzed input without XAI"
                    className="no-xai-thumb"
                  />
                )}
                <div>
                  <h3>XAI Overlay Disabled</h3>
                  <p>
                    Inference ran with <code>xai=none</code>. Select <strong>Grad-CAM</strong> or{" "}
                    <strong>SwinV2 Attention Map</strong> and re-run to inspect spatial attribution
                    heatmaps.
                  </p>
                </div>
              </div>
            ) : (
              <div className="empty-state viewer-empty">
                <p>
                  No attribution map rendered yet. Attribution tensors and PyTorch hooks are created
                  on demand and released immediately after each request.
                </p>
              </div>
            )}
          </div>
        </section>
      </main>
    </div>
  );
}
