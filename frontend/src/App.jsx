import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { fetchHealth, fetchReports, fetchSamples, runPrediction } from "./api.js";
import BenchmarkDashboard from "./components/BenchmarkDashboard.jsx";
import CompareResultsGrid from "./components/CompareResultsGrid.jsx";
import DropzoneUpload from "./components/DropzoneUpload.jsx";
import SamplePicker from "./components/SamplePicker.jsx";
import TelemetryPanel from "./components/TelemetryPanel.jsx";
import XaiViewer from "./components/XaiViewer.jsx";
import { FALLBACK_MODELS, XAI_LABEL_MAP, XAI_MODES, formatMb } from "./utils/format.js";

export default function App() {
  const fileInputRef = useRef(null);

  const [activeTab, setActiveTab] = useState("live");

  const [health, setHealth] = useState(null);
  const [healthLoading, setHealthLoading] = useState(true);
  const [samples, setSamples] = useState([]);
  const [samplesLoading, setSamplesLoading] = useState(true);
  const [reports, setReports] = useState(null);
  const [reportsLoading, setReportsLoading] = useState(true);
  const [reportsError, setReportsError] = useState(null);

  const [compareAll, setCompareAll] = useState(false);
  const [selectedModel, setSelectedModel] = useState("efficientnetv2_m");
  const [xaiMode, setXaiMode] = useState("gradcam");
  const [opacity, setOpacity] = useState(0.5);

  const [selectedFile, setSelectedFile] = useState(null);
  const [uploadPreviewUrl, setUploadPreviewUrl] = useState(null);
  const [selectedSample, setSelectedSample] = useState(null);

  const [predicting, setPredicting] = useState(false);
  const [singleResult, setSingleResult] = useState(null);
  const [compareResult, setCompareResult] = useState(null);
  const [errorBanner, setErrorBanner] = useState(null);

  const models = health?.models?.length ? health.models : FALLBACK_MODELS;
  const activeModelSpec = useMemo(
    () => models.find((item) => item.short_name === selectedModel) || models[0],
    [models, selectedModel]
  );
  const activePreviewUrl = selectedSample ? selectedSample.image_url : uploadPreviewUrl;
  const hasInputSource = Boolean(selectedFile || selectedSample);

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

  const refreshSamples = useCallback(async () => {
    setSamplesLoading(true);
    try {
      const data = await fetchSamples();
      setSamples(Array.isArray(data?.samples) ? data.samples : []);
    } catch (err) {
      setErrorBanner({
        code: err.code || "samples_error",
        status: err.status || 0,
        message: err.message,
      });
    } finally {
      setSamplesLoading(false);
    }
  }, []);

  const refreshReports = useCallback(async () => {
    setReportsLoading(true);
    setReportsError(null);
    try {
      const data = await fetchReports();
      setReports(data);
    } catch (err) {
      setReportsError({
        code: err.code || "reports_error",
        status: err.status || 0,
        message: err.message,
      });
    } finally {
      setReportsLoading(false);
    }
  }, []);

  useEffect(() => {
    refreshHealth({ autoSelectAvailable: true });
    refreshSamples();
    refreshReports();
  }, [refreshHealth, refreshReports, refreshSamples]);

  useEffect(() => {
    if (!selectedFile) {
      setUploadPreviewUrl(null);
      return undefined;
    }
    const objectUrl = URL.createObjectURL(selectedFile);
    setUploadPreviewUrl(objectUrl);
    return () => URL.revokeObjectURL(objectUrl);
  }, [selectedFile]);

  const executePrediction = useCallback(
    async ({ file = null, sample = null }) => {
      if (!file && !sample) {
        setErrorBanner({
          code: "no_input_selected",
          status: 0,
          message: "Upload an image or pick a curated test sample before running analysis.",
        });
        return;
      }

      const modelParam = compareAll ? "all" : selectedModel;
      const xaiParam = compareAll && xaiMode === "swin_attention" ? "gradcam" : xaiMode;

      setPredicting(true);
      setErrorBanner(null);
      try {
        const payload = await runPrediction({
          file,
          sampleId: sample?.id || null,
          model: modelParam,
          xai: xaiParam,
          alpha: opacity,
        });
        if (payload?.model === "all") {
          setSingleResult(null);
          setCompareResult(payload);
        } else {
          setCompareResult(null);
          setSingleResult(payload);
        }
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
    },
    [compareAll, opacity, refreshHealth, selectedModel, xaiMode]
  );

  const handleToggleCompareMode = (enableAll) => {
    setCompareAll(enableAll);
    if (enableAll && xaiMode === "swin_attention") {
      setXaiMode("gradcam");
    }
  };

  const handleSelectModel = (shortName) => {
    setCompareAll(false);
    setSelectedModel(shortName);
    const nextSpec = models.find((m) => m.short_name === shortName);
    if (xaiMode === "swin_attention" && !nextSpec?.supports_swin_attention) {
      setXaiMode("gradcam");
    }
  };

  const handleSelectFile = (file) => {
    if (!file) return;
    setErrorBanner(null);
    setSingleResult(null);
    setCompareResult(null);
    setSelectedSample(null);
    setSelectedFile(file);
  };

  const handleClearFile = () => {
    setSelectedFile(null);
    setSingleResult(null);
    setCompareResult(null);
    setErrorBanner(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  const handleSelectSample = (sample) => {
    if (!sample || predicting) return;
    setSelectedFile(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
    setSelectedSample(sample);
    setSingleResult(null);
    setCompareResult(null);
    executePrediction({ sample });
  };

  const handleClearSample = () => {
    setSelectedSample(null);
    setSingleResult(null);
    setCompareResult(null);
    setErrorBanner(null);
  };

  const handleAnalyzeSubmit = (event) => {
    event.preventDefault();
    executePrediction({ file: selectedFile, sample: selectedSample });
  };

  const runButtonLabel = predicting
    ? compareAll
      ? "Running Sequential 3-Model Analysis..."
      : "Running Single-Model Inference..."
    : compareAll
    ? xaiMode === "none"
      ? "Compare All 3 Models"
      : `Compare All 3 Models + ${XAI_LABEL_MAP[xaiMode] || "Grad-CAM"}`
    : xaiMode === "none"
    ? `Run ${activeModelSpec.display_name} Detection`
    : `Run Detection + ${XAI_LABEL_MAP[xaiMode] || "Grad-CAM"}`;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-block">
          <div className="brand-eyebrow">
            256x256 Forensic Deepfake Analysis · Single-Model Cache
          </div>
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
            onClick={() => {
              refreshHealth();
              refreshSamples();
              refreshReports();
            }}
            disabled={healthLoading}
          >
            Refresh
          </button>
        </div>
      </header>

      <nav className="app-tabs" role="tablist" aria-label="Application Views">
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === "live"}
          className={`app-tab-btn ${activeTab === "live" ? "app-tab-active" : ""}`}
          onClick={() => setActiveTab("live")}
        >
          Live Detection &amp; XAI
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === "benchmark"}
          className={`app-tab-btn ${activeTab === "benchmark" ? "app-tab-active" : ""}`}
          onClick={() => setActiveTab("benchmark")}
        >
          Benchmark Dashboard
        </button>
      </nav>

      {errorBanner && activeTab === "live" && (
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

      {activeTab === "benchmark" ? (
        <main className="benchmark-main" role="tabpanel" aria-label="Benchmark Dashboard">
          <BenchmarkDashboard
            reports={reports}
            loading={reportsLoading}
            error={reportsError}
            onRefresh={refreshReports}
          />
        </main>
      ) : (
        <main className="workspace-grid" role="tabpanel" aria-label="Live Detection and XAI">
        <section className="panel controls-panel" aria-label="Analysis Configuration">
          <form onSubmit={handleAnalyzeSubmit} className="controls-form">
            <DropzoneUpload
              fileInputRef={fileInputRef}
              selectedFile={selectedFile}
              previewUrl={uploadPreviewUrl}
              onSelectFile={handleSelectFile}
              onClearFile={handleClearFile}
            />

            <SamplePicker
              samples={samples}
              loading={samplesLoading}
              disabled={predicting}
              selectedSampleId={selectedSample?.id || null}
              onSelectSample={handleSelectSample}
              onClearSample={handleClearSample}
            />

            <div className="section-heading">
              <h2>2. Comparison Mode &amp; Backbone</h2>
            </div>

            <div className="mode-toggle" role="tablist" aria-label="Evaluation mode">
              <button
                type="button"
                role="tab"
                aria-selected={!compareAll}
                className={`mode-toggle-btn ${!compareAll ? "mode-toggle-active" : ""}`}
                onClick={() => handleToggleCompareMode(false)}
              >
                Single Model
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={compareAll}
                className={`mode-toggle-btn ${compareAll ? "mode-toggle-active" : ""}`}
                onClick={() => handleToggleCompareMode(true)}
              >
                All 3 Models
              </button>
            </div>

            {compareAll && (
              <p className="compare-mode-note">
                Runs <strong>EfficientNetV2-M → ConvNeXt-Small → SwinV2-Small</strong> strictly
                sequentially, evicting each model before loading the next.
              </p>
            )}

            <div
              className="model-list"
              role={compareAll ? "list" : "radiogroup"}
              aria-label={compareAll ? "Sequential comparison queue" : "Select model"}
            >
              {models.map((item, idx) => {
                const isSelected = !compareAll && item.short_name === selectedModel;
                const isCached = health?.cached_model === item.short_name;
                return (
                  <button
                    key={item.short_name}
                    type="button"
                    role={compareAll ? undefined : "radio"}
                    aria-checked={compareAll ? undefined : isSelected}
                    className={`model-card ${
                      compareAll
                        ? "model-card-queued"
                        : isSelected
                        ? "model-card-selected"
                        : ""
                    }`}
                    onClick={() => handleSelectModel(item.short_name)}
                  >
                    <div className="model-card-top">
                      <span className="model-title">
                        {compareAll ? `${idx + 1}. ${item.display_name}` : item.display_name}
                      </span>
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
                  mode.id === "swin_attention" &&
                  (compareAll || !activeModelSpec?.supports_swin_attention);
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
                        ? compareAll
                          ? "3-Model Comparison uses unified Grad-CAM across all backbones."
                          : "SwinV2 Attention Map is available only when SwinV2-Small is selected."
                        : mode.description
                    }
                    className={`xai-card ${isSelected ? "xai-card-selected" : ""}`}
                    onClick={() => setXaiMode(mode.id)}
                  >
                    <div className="xai-title-row">
                      <span className="xai-title">{mode.label}</span>
                      {disabled && (
                        <span className="badge badge-muted">
                          {compareAll ? "Single SwinV2 Only" : "SwinV2 Only"}
                        </span>
                      )}
                    </div>
                    <span className="xai-desc">{mode.description}</span>
                  </button>
                );
              })}
            </div>

            <button
              type="submit"
              className="btn-primary btn-analyze"
              disabled={predicting || !hasInputSource}
            >
              {runButtonLabel}
            </button>
          </form>
        </section>

        <section className="results-column" aria-label="Prediction Telemetry and XAI Viewer">
          {compareResult ? (
            <CompareResultsGrid
              compareResult={compareResult}
              activeSample={selectedSample}
            />
          ) : (
            <TelemetryPanel
              result={singleResult}
              activeSample={selectedSample}
            />
          )}

          <XaiViewer
            result={singleResult}
            compareResult={compareResult}
            opacity={opacity}
            onOpacityChange={setOpacity}
            previewUrl={activePreviewUrl}
          />
        </section>
      </main>
      )}
    </div>
  );
}
