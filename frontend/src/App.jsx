import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  exportForensicPdf,
  fetchHealth,
  fetchReports,
  fetchSamples,
  runMultiFacePrediction,
  runPrediction,
} from "./api.js";
import BenchmarkDashboard from "./components/BenchmarkDashboard.jsx";
import CompareResultsGrid from "./components/CompareResultsGrid.jsx";
import DropzoneUpload from "./components/DropzoneUpload.jsx";
import ErrorBanner from "./components/ErrorBanner.jsx";
import MultiFaceResultsPanel from "./components/MultiFaceResultsPanel.jsx";
import OverviewPage from "./components/OverviewPage.jsx";
import SamplePicker from "./components/SamplePicker.jsx";
import TelemetryPanel from "./components/TelemetryPanel.jsx";
import XaiViewer from "./components/XaiViewer.jsx";
import { FALLBACK_MODELS, XAI_LABEL_MAP, XAI_MODES, formatMb, modelDisplayName } from "./utils/format.js";

function buildFaceXaiCacheKey(faceIndex, modelParam, xaiParam) {
  return `${faceIndex}:${modelParam}:${xaiParam}`;
}

function findCachedFaceXai(faceXaiCache, faceIndex, modelParam, preferredXaiParam) {
  if (preferredXaiParam && preferredXaiParam !== "none") {
    const preferredKey = buildFaceXaiCacheKey(faceIndex, modelParam, preferredXaiParam);
    if (faceXaiCache[preferredKey]) {
      return faceXaiCache[preferredKey];
    }
  }
  const prefix = `${faceIndex}:${modelParam}:`;
  const match = Object.entries(faceXaiCache).find(([cacheKey]) => cacheKey.startsWith(prefix));
  return match ? match[1] : null;
}

function EditorialEmblem() {
  const petals = Array.from({ length: 12 }, (_, idx) => idx * 30);
  return (
    <svg
      width="34"
      height="34"
      viewBox="0 0 40 40"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
    >
      {petals.map((angle) => (
        <ellipse
          key={angle}
          cx="20"
          cy="11.2"
          rx="2.9"
          ry="7.6"
          stroke="currentColor"
          strokeWidth="0.95"
          transform={`rotate(${angle} 20 20)`}
        />
      ))}
      <circle cx="20" cy="20" r="3.4" stroke="currentColor" strokeWidth="0.95" />
    </svg>
  );
}

export default function App() {
  const fileInputRef = useRef(null);

  const [activeTab, setActiveTab] = useState("overview");
  const [statusDrawerOpen, setStatusDrawerOpen] = useState(false);

  const [health, setHealth] = useState(null);
  const [healthLoading, setHealthLoading] = useState(true);
  const [samples, setSamples] = useState([]);
  const [samplesLoading, setSamplesLoading] = useState(true);
  const [reports, setReports] = useState(null);
  const [reportsLoading, setReportsLoading] = useState(true);
  const [reportsError, setReportsError] = useState(null);

  const [compareAll, setCompareAll] = useState(false);
  const [selectedModel, setSelectedModel] = useState("convnext_small");
  const [xaiMode, setXaiMode] = useState("gradcam");
  const [opacity, setOpacity] = useState(0.5);
  const [autoFaceCrop, setAutoFaceCrop] = useState(true);

  const [selectedFile, setSelectedFile] = useState(null);
  const [uploadPreviewUrl, setUploadPreviewUrl] = useState(null);
  const [selectedSample, setSelectedSample] = useState(null);

  const [predicting, setPredicting] = useState(false);
  const [singleResult, setSingleResult] = useState(null);
  const [compareResult, setCompareResult] = useState(null);
  const [multiFaceResult, setMultiFaceResult] = useState(null);
  const [selectedFaceIndex, setSelectedFaceIndex] = useState(null);
  const [faceXaiCache, setFaceXaiCache] = useState({});
  const [faceXaiLoading, setFaceXaiLoading] = useState(false);
  const [exportingPdf, setExportingPdf] = useState(false);
  const [errorBanner, setErrorBanner] = useState(null);

  const models = health?.models?.length ? health.models : FALLBACK_MODELS;
  const activeModelSpec = useMemo(
    () => models.find((item) => item.short_name === selectedModel) || models[0],
    [models, selectedModel]
  );
  const activeModelParam = compareAll ? "all" : selectedModel;
  const multiFaceModelParam = multiFaceResult?.model || activeModelParam;
  const multiFaceXaiParam =
    xaiMode === "swin_attention" && multiFaceModelParam !== "swinv2_small"
      ? "gradcam"
      : xaiMode;
  const activeFaceXaiKey =
    multiFaceResult && selectedFaceIndex != null
      ? buildFaceXaiCacheKey(selectedFaceIndex, multiFaceModelParam, multiFaceXaiParam)
      : null;
  const activeFaceXaiResult = activeFaceXaiKey ? faceXaiCache[activeFaceXaiKey] || null : null;
  const activePreviewUrl = selectedSample ? selectedSample.image_url : uploadPreviewUrl;
  const hasInputSource = Boolean(selectedFile || selectedSample);
  const hasCompletedResult = Boolean(singleResult || compareResult || multiFaceResult);

  const clearAnalysisResults = useCallback(() => {
    setSingleResult(null);
    setCompareResult(null);
    setMultiFaceResult(null);
    setSelectedFaceIndex(null);
    setFaceXaiCache({});
    setFaceXaiLoading(false);
  }, []);

  const refreshHealth = useCallback(async ({ autoSelectAvailable = false } = {}) => {
    setHealthLoading(true);
    try {
      const data = await fetchHealth();
      setHealth(data);
      if (autoSelectAvailable && Array.isArray(data?.models)) {
        const preferred = data.models.find(
          (m) => m.short_name === "convnext_small" && m.checkpoint_available
        );
        const firstReady = preferred || data.models.find((m) => m.checkpoint_available);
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

  const inspectFaceXai = useCallback(
    async (face, overrideOpts = null) => {
      const targetFile = overrideOpts?.file || selectedFile;
      if (!face || !targetFile) return;

      const modelParam = overrideOpts?.modelParam || multiFaceModelParam;
      const xaiParam =
        overrideOpts?.xaiParam ||
        (xaiMode === "swin_attention" && modelParam !== "swinv2_small" ? "gradcam" : xaiMode);
      if (xaiParam === "none") return;

      const cacheKey = buildFaceXaiCacheKey(face.face_index, modelParam, xaiParam);
      if (!overrideOpts?.skipCache && faceXaiCache[cacheKey]) {
        return;
      }

      setFaceXaiLoading(true);
      setErrorBanner(null);
      try {
        const payload = await runPrediction({
          file: targetFile,
          model: modelParam,
          xai: xaiParam,
          alpha: opacity,
          autoFaceCrop: false,
          cropBox: face.box,
        });
        setFaceXaiCache((prev) => ({ ...prev, [cacheKey]: payload }));
      } catch (err) {
        setErrorBanner({
          code: err.code || "face_xai_failed",
          status: err.status || 0,
          message: err.message,
        });
      } finally {
        setFaceXaiLoading(false);
        refreshHealth();
      }
    },
    [faceXaiCache, multiFaceModelParam, opacity, refreshHealth, selectedFile, xaiMode]
  );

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
        if (file && autoFaceCrop) {
          const facesPayload = await runMultiFacePrediction({
            file,
            model: modelParam,
            autoFaceCrop: true,
          });
          if (Number(facesPayload?.faces_evaluated || 0) >= 1) {
            const firstFake = facesPayload.faces.find((f) => f.ensemble?.verdict === "fake");
            const initialFace = firstFake || facesPayload.faces[0];
            setSingleResult(null);
            setCompareResult(null);
            setFaceXaiCache({});
            setMultiFaceResult(facesPayload);
            setSelectedFaceIndex(initialFace.face_index);
            if (facesPayload.faces_evaluated === 1 && xaiParam !== "none") {
              await inspectFaceXai(initialFace, {
                file,
                modelParam,
                xaiParam,
                skipCache: true,
              });
            }
            return;
          }
          // Seamless fallback to uncropped full-frame analysis when no face is detected.
          setMultiFaceResult(null);
          setSelectedFaceIndex(null);
          setFaceXaiCache({});
          const fallbackPayload = await runPrediction({
            file,
            model: modelParam,
            xai: xaiParam,
            alpha: opacity,
            autoFaceCrop: false,
          });
          if (fallbackPayload?.model === "all") {
            setSingleResult(null);
            setCompareResult(fallbackPayload);
          } else {
            setCompareResult(null);
            setSingleResult(fallbackPayload);
          }
          return;
        }

        const payload = await runPrediction({
          file,
          sampleId: sample?.id || null,
          model: modelParam,
          xai: xaiParam,
          alpha: opacity,
          autoFaceCrop: false,
        });
        setMultiFaceResult(null);
        setSelectedFaceIndex(null);
        setFaceXaiCache({});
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
    [autoFaceCrop, compareAll, inspectFaceXai, opacity, refreshHealth, selectedModel, xaiMode]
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
    clearAnalysisResults();
    setSelectedSample(null);
    setSelectedFile(file);
  };

  const handleClearFile = () => {
    setSelectedFile(null);
    clearAnalysisResults();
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
    clearAnalysisResults();
    executePrediction({ sample });
  };

  const handleInspectSampleFromOverview = async (item) => {
    if (!item) {
      setActiveTab("detector");
      return;
    }
    setActiveTab("detector");
    clearAnalysisResults();
    setErrorBanner(null);
    window.scrollTo({ top: 0, behavior: "smooth" });

    if (item.isStaticAsset) {
      setSelectedSample(null);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
      try {
        const response = await fetch(item.image_url);
        if (!response.ok) {
          throw new Error(`Failed to load ${item.image_url} (HTTP ${response.status}).`);
        }
        const blob = await response.blob();
        const file = new File([blob], item.filename || "plate.jpg", {
          type: blob.type || "image/jpeg",
        });
        setSelectedFile(file);
        executePrediction({ file });
      } catch (err) {
        setErrorBanner({
          code: "plate_load_failed",
          status: 0,
          message: err?.message || "Unable to load the selected overview image.",
        });
      }
      return;
    }

    setSelectedFile(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
    setSelectedSample(item);
    executePrediction({ sample: item });
  };

  const handleClearSample = () => {
    setSelectedSample(null);
    clearAnalysisResults();
    setErrorBanner(null);
  };

  const handleAnalyzeSubmit = (event) => {
    event.preventDefault();
    executePrediction({ file: selectedFile, sample: selectedSample });
  };

  const handleExportPdf = useCallback(async () => {
    if (!hasCompletedResult || (!selectedFile && !selectedSample) || exportingPdf) {
      return;
    }

    let reportPayload;
    if (multiFaceResult) {
      const faceXaiResults = {};
      for (const face of multiFaceResult.faces || []) {
        const cachedPayload = findCachedFaceXai(
          faceXaiCache,
          face.face_index,
          multiFaceModelParam,
          multiFaceXaiParam
        );
        if (cachedPayload) {
          faceXaiResults[String(face.face_index)] = cachedPayload;
        }
      }
      reportPayload = {
        mode: "multi_face",
        generated_at: new Date().toISOString(),
        multi_face_result: multiFaceResult,
        face_xai_results: faceXaiResults,
      };
    } else if (compareResult) {
      reportPayload = {
        mode: "compare",
        generated_at: new Date().toISOString(),
        compare_result: compareResult,
      };
    } else {
      reportPayload = {
        mode: "single",
        generated_at: new Date().toISOString(),
        single_result: singleResult,
      };
    }

    setExportingPdf(true);
    setErrorBanner(null);
    try {
      const { blob, filename } = await exportForensicPdf({
        file: selectedFile,
        sampleId: selectedSample?.id || null,
        reportPayload,
      });
      const objectUrl = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = objectUrl;
      anchor.download = filename;
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      window.setTimeout(() => URL.revokeObjectURL(objectUrl), 100);
    } catch (err) {
      setErrorBanner({
        code: err.code || "pdf_export_failed",
        status: err.status || 0,
        message: err.message || "Failed to generate forensic PDF report.",
      });
    } finally {
      setExportingPdf(false);
    }
  }, [
    compareResult,
    exportingPdf,
    faceXaiCache,
    hasCompletedResult,
    multiFaceModelParam,
    multiFaceResult,
    multiFaceXaiParam,
    selectedFile,
    selectedSample,
    singleResult,
  ]);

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

  const statusSummaryText = healthLoading && !health
    ? "Checking..."
    : health
    ? `${health.device ? health.device.toUpperCase() : "CPU"} · ${formatMb(health.ram_mb)} · ${
        health.cached_model ? health.cached_model : "Idle"
      }`
    : "Offline";

  return (
    <div className="app-shell">
      <header className="editorial-topbar">
        <nav className="topbar-nav" role="tablist" aria-label="Primary Navigation">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "overview"}
            className={`topbar-nav-btn ${activeTab === "overview" ? "is-active" : ""}`}
            onClick={() => setActiveTab("overview")}
          >
            Overview
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "detector"}
            className={`topbar-nav-btn ${activeTab === "detector" ? "is-active" : ""}`}
            onClick={() => setActiveTab("detector")}
          >
            Detector
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "benchmark"}
            className={`topbar-nav-btn ${activeTab === "benchmark" ? "is-active" : ""}`}
            onClick={() => setActiveTab("benchmark")}
          >
            Benchmarks
          </button>
        </nav>

        <button
          type="button"
          className="topbar-emblem-btn"
          onClick={() => setActiveTab("overview")}
          aria-label="Return to Deep Fake Recognition Overview"
          title="Deep Fake Recognition"
        >
          <EditorialEmblem />
        </button>

        <div className="topbar-right">
          <button
            type="button"
            className="topbar-status-trigger"
            aria-expanded={statusDrawerOpen}
            aria-controls="system-telemetry-drawer"
            onClick={() => setStatusDrawerOpen((prev) => !prev)}
          >
            <span
              className={`topbar-status-dot ${health?.ready ? "" : "is-warn"}`}
              aria-hidden="true"
            />
            <span className="topbar-status-meta">{statusSummaryText}</span>
            <span className="topbar-status-arrow" aria-hidden="true">
              {statusDrawerOpen ? "×" : "↗"}
            </span>
          </button>
        </div>
      </header>

      {statusDrawerOpen && (
        <aside
          id="system-telemetry-drawer"
          className="telemetry-drawer"
          aria-label="Backend Telemetry"
        >
          <div className="health-strip">
            <span className={`pill ${health?.ready ? "pill-ready" : "pill-warn"}`}>
              {healthLoading
                ? "Checking backend..."
                : health?.ready
                ? "Models Ready"
                : "No Local Checkpoints"}
            </span>
            <span className="pill">
              Device: <strong>{health?.device ? health.device.toUpperCase() : "—"}</strong>
            </span>
            <span className="pill">
              Cache: <strong>{health?.cached_model || "Idle (0 loaded)"}</strong>
            </span>
            <span className="pill">
              Process RAM: <strong>{health ? formatMb(health.ram_mb) : "—"}</strong>
            </span>
          </div>
          <div className="drawer-actions">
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
              Refresh Status
            </button>
          </div>
        </aside>
      )}

      {activeTab === "overview" ? (
        <OverviewPage
          reports={reports}
          onOpenDetector={() => {
            setActiveTab("detector");
            window.scrollTo({ top: 0, behavior: "smooth" });
          }}
          onOpenBenchmarks={() => {
            setActiveTab("benchmark");
            window.scrollTo({ top: 0, behavior: "smooth" });
          }}
          onInspectSample={handleInspectSampleFromOverview}
        />
      ) : activeTab === "benchmark" ? (
        <main className="benchmark-main" role="tabpanel" aria-label="Benchmark Dashboard">
          <div className="page-intro">
            <div>
              <span className="eyebrow">Evaluation &amp; Data Integrity</span>
              <h1 className="page-intro-title">
                Benchmark <em>Dashboard</em>
              </h1>
              <p className="page-intro-subtitle">
                Held-out test comparison across 15,869 leakage-free images, confusion matrix
                plates, cross-model error overlap, and the Phase 1 Dataset audit.
              </p>
            </div>
            <button
              type="button"
              className="editorial-cta-link"
              onClick={() => setActiveTab("overview")}
            >
              Back to Overview <span aria-hidden="true">↗</span>
            </button>
          </div>

          <BenchmarkDashboard
            reports={reports}
            loading={reportsLoading}
            error={reportsError}
            onRefresh={refreshReports}
          />
        </main>
      ) : (
        <main className="detector-page" role="tabpanel" aria-label="Live Detection and XAI">
          <div className="page-intro">
            <div>
              <span className="eyebrow">256×256 Forensic Inspection · Single-Model Cache</span>
              <h1 className="page-intro-title">
                Forensic <em>Detector</em>
              </h1>
              <p className="page-intro-subtitle">
                Upload an image or select a curated held-out plate to run single-model or
                sequential three-model verification with on-demand spatial attribution.
              </p>
            </div>
            <button
              type="button"
              className="editorial-cta-link"
              onClick={() => setActiveTab("overview")}
            >
              Back to Overview <span aria-hidden="true">↗</span>
            </button>
          </div>

          <ErrorBanner error={errorBanner} onDismiss={() => setErrorBanner(null)} />

          <div className="workspace-grid">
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

                <div className={`face-crop-control ${selectedSample ? "is-bypassed" : ""}`}>
                  <div className="face-crop-copy">
                    <span className="face-crop-title">Auto Face Crop</span>
                    <span className="face-crop-note">
                      {selectedSample
                        ? "Bypassed for curated test samples to keep benchmark parity."
                        : autoFaceCrop
                        ? "EXIF orientation + offline YuNet square crop before 256×256 scaling."
                        : "Off — feeds the full oriented image directly to 256×256."}
                    </span>
                  </div>
                  {selectedSample ? (
                    <span className="badge badge-muted">Bypassed for curated test samples</span>
                  ) : (
                    <button
                      type="button"
                      role="switch"
                      aria-checked={autoFaceCrop}
                      aria-label="Auto Face Crop"
                      className={`editorial-switch ${autoFaceCrop ? "is-on" : ""}`}
                      onClick={() => setAutoFaceCrop((prev) => !prev)}
                      disabled={predicting}
                    >
                      <span className="editorial-switch-thumb" aria-hidden="true" />
                      <span className="editorial-switch-text">{autoFaceCrop ? "ON" : "OFF"}</span>
                    </button>
                  )}
                </div>

                <hr className="controls-divider" />

                <div className="section-heading">
                  <h2 className="control-step-heading">02 · Comparison Mode &amp; Backbone</h2>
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
                              {item.checkpoint_available ? "Ready" : "Missing .pt"}
                            </span>
                          </div>
                        </div>
                        <div className="model-id">{item.model_name}</div>
                      </button>
                    );
                  })}
                </div>

                <hr className="controls-divider" />

                <div className="section-heading">
                  <h2 className="control-step-heading">03 · On-Demand XAI Mode</h2>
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

                <p className="scope-footnote">
                  Scientific scope: Trained on 256×256 RGB face-crop real &amp; synthetic images (
                  <code>Hemg/deepfake-and-real-images</code>). Runs locally on modest hardware
                  down to 6 GB RAM / 3 GB VRAM via Single-Model Cache.
                </p>
              </form>
            </section>

            <section className="results-column" aria-label="Prediction Telemetry and XAI Viewer">
              {hasCompletedResult && (
                <div className="export-pdf-bar">
                  <div className="export-pdf-copy">
                    <span className="eyebrow">Forensic Report Deliverable</span>
                    <span className="export-pdf-note">
                      Exports SHA-256 digest, verdicts, telemetry, face boxes, and cached XAI
                      plates without re-running inference.
                    </span>
                  </div>
                  <button
                    type="button"
                    className="btn-secondary export-pdf-btn"
                    onClick={handleExportPdf}
                    disabled={exportingPdf}
                  >
                    {exportingPdf ? "Generating PDF..." : "Export PDF Report"}
                  </button>
                </div>
              )}

              {multiFaceResult ? (
                <MultiFaceResultsPanel
                  result={multiFaceResult}
                  selectedFaceIndex={selectedFaceIndex}
                  onSelectFace={setSelectedFaceIndex}
                  xaiMode={multiFaceXaiParam}
                  xaiCached={Boolean(activeFaceXaiResult)}
                  xaiLoading={faceXaiLoading}
                  onInspectFaceXai={(face) => inspectFaceXai(face)}
                  inspectModelLabel={
                    multiFaceModelParam === "all"
                      ? "All 3 Models"
                      : modelDisplayName(multiFaceModelParam)
                  }
                />
              ) : compareResult ? (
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
                result={
                  multiFaceResult
                    ? activeFaceXaiResult?.model === "all"
                      ? null
                      : activeFaceXaiResult
                    : singleResult
                }
                compareResult={
                  multiFaceResult
                    ? activeFaceXaiResult?.model === "all"
                      ? activeFaceXaiResult
                      : null
                    : compareResult
                }
                opacity={opacity}
                onOpacityChange={setOpacity}
                previewUrl={multiFaceResult ? null : activePreviewUrl}
                emptyMessage={
                  multiFaceResult && selectedFaceIndex != null
                    ? multiFaceXaiParam === "none"
                      ? `XAI overlay is off. Switch XAI Mode above to Grad-CAM or SwinV2 Attention, then click "Inspect XAI for Face #${selectedFaceIndex}".`
                      : `Click "Inspect XAI for Face #${selectedFaceIndex}" above to run on-demand spatial attribution for that face.`
                    : null
                }
              />
            </section>
          </div>
        </main>
      )}
    </div>
  );
}
