import EnsembleVerdictBanner from "./EnsembleVerdictBanner.jsx";
import ModelResultCards from "./ModelResultCards.jsx";
import MultiFaceCanvas from "./MultiFaceCanvas.jsx";
import { XAI_LABEL_MAP, formatMb, formatMs, formatPct, getVerdictMeta, modelDisplayName } from "../utils/format.js";

export default function MultiFaceResultsPanel({
  result,
  selectedFaceIndex,
  onSelectFace,
  xaiMode,
  xaiCached,
  xaiLoading,
  onInspectFaceXai,
  inspectModelLabel,
}) {
  if (!result || !Array.isArray(result.faces) || result.faces.length === 0) {
    return null;
  }

  const overall = result.overall_verdict;
  const overallState = overall?.verdict || "uncertain";
  const overallMeta = getVerdictMeta(overallState);
  const selectedFace =
    result.faces.find((face) => face.face_index === selectedFaceIndex) || result.faces[0];
  const selectedMeta = getVerdictMeta(selectedFace.ensemble?.verdict || "uncertain");
  const boxCoords = `[${selectedFace.box[0]}, ${selectedFace.box[1]}] → [${selectedFace.box[2]}, ${selectedFace.box[3]}]`;
  const xaiLabel = XAI_LABEL_MAP[xaiMode] || xaiMode;

  return (
    <div className="panel compare-panel multi-face-panel">
      <div className="section-heading">
        <div>
          <h2>Multi-Face Forensic Analysis</h2>
          <p className="viewer-subtitle">
            Model-outer cache: each backbone loads once across all {result.faces_evaluated} valid
            face{result.faces_evaluated === 1 ? "" : "s"}, then evicts
          </p>
        </div>
        <span className="telemetry-model-tag">
          {result.faces_evaluated} face{result.faces_evaluated === 1 ? "" : "s"} ·{" "}
          {result.device.toUpperCase()}
        </span>
      </div>

      {overall && (
        <section
          className={`ensemble-banner ensemble-banner-${overallState}`}
          aria-label="Whole-Image Roll-Up Verdict"
        >
          <div className="ensemble-banner-head">
            <div>
              <span className="eyebrow">Whole-Image Roll-Up Verdict</span>
              <span className="ensemble-strategy-tag">
                {result.faces_evaluated} evaluated · {result.model === "all" ? "3-model queue" : modelDisplayName(result.model)}
              </span>
            </div>
            <div className="ensemble-badges">
              <span className="badge badge-cache">
                {overall.manipulated_face_indices.length} Fake ·{" "}
                {overall.uncertain_face_indices.length} Uncertain ·{" "}
                {overall.real_face_indices.length} Real
              </span>
              {result.skipped_tiny_faces > 0 && (
                <span className="badge badge-muted">
                  Skipped {result.skipped_tiny_faces} tiny face(s) &lt; {result.min_face_size_px}px
                </span>
              )}
            </div>
          </div>

          <div className="multi-face-overall-row">
            <div className={`verdict-badge ensemble-verdict-pill ${overallMeta.toneClass}`}>
              <span className="verdict-label">Image</span>
              <strong className="verdict-value">{overallMeta.label}</strong>
            </div>
            <p className="multi-face-overall-rationale">{overall.rationale}</p>
          </div>
        </section>
      )}

      <div className="metrics-grid compare-summary-grid">
        <div className="metric-card">
          <span className="metric-label">Faces Evaluated</span>
          <strong className="metric-value">{result.faces_evaluated}</strong>
        </div>
        <div className="metric-card">
          <span className="metric-label">Skipped Tiny (&lt;{result.min_face_size_px}px)</span>
          <strong className="metric-value">{result.skipped_tiny_faces}</strong>
        </div>
        <div className="metric-card">
          <span className="metric-label">Total Infer Latency</span>
          <strong className="metric-value">{formatMs(result.total_inference_latency_ms)}</strong>
        </div>
        <div className="metric-card">
          <span className="metric-label">Overall Peak RAM</span>
          <strong className="metric-value">{formatMb(result.overall_peak_ram_mb)}</strong>
        </div>
      </div>

      <MultiFaceCanvas
        result={result}
        selectedFaceIndex={selectedFace.face_index}
        onSelectFace={onSelectFace}
      />

      <div className="face-chips-bar" role="group" aria-label="Detected face selector">
        {result.faces.map((face) => {
          const verdict = face.ensemble?.verdict || "uncertain";
          const meta = getVerdictMeta(verdict);
          const isSelected = face.face_index === selectedFace.face_index;
          return (
            <button
              key={face.face_index}
              type="button"
              aria-pressed={isSelected}
              className={`face-chip face-chip-${verdict} ${isSelected ? "is-active" : ""}`}
              onClick={() => onSelectFace(face.face_index)}
            >
              <span>Face #{face.face_index}</span>
              <span className={`badge ${meta.badgeTone}`}>{meta.label}</span>
            </button>
          );
        })}
      </div>

      <div className="selected-face-detail">
        <div className="selected-face-head">
          <div>
            <h3>
              Face #{selectedFace.face_index} · Detailed Breakdown
            </h3>
            <span className="crop-box-coords">
              Detection {formatPct(selectedFace.detection_score)} · Crop {boxCoords}
            </span>
          </div>
          <span className={`badge ${selectedMeta.badgeTone}`}>
            {selectedMeta.label} · {formatPct(selectedFace.ensemble?.confidence)}
          </span>
        </div>

        <EnsembleVerdictBanner ensemble={selectedFace.ensemble} activeSample={null} />

        <ModelResultCards
          results={selectedFace.results}
          unavailableModels={result.unavailable_models}
          activeSample={null}
          xaiFallbackLabel="On click"
        />

        <div className="face-xai-action-bar">
          <button
            type="button"
            className="btn-secondary face-xai-btn"
            disabled={xaiLoading || xaiMode === "none"}
            onClick={() => onInspectFaceXai(selectedFace)}
          >
            {xaiLoading
              ? `Generating ${xaiLabel} for Face #${selectedFace.face_index}...`
              : xaiCached
              ? `Showing Cached ${xaiLabel} for Face #${selectedFace.face_index}`
              : `Inspect XAI for Face #${selectedFace.face_index}`}
          </button>
          <span className="face-xai-note">
            {xaiMode === "none"
              ? "Select Grad-CAM or SwinV2 Attention in step 03 above to run on-demand XAI."
              : xaiCached
              ? `Cached for (${inspectModelLabel} · ${xaiLabel}). Switching faces is instant.`
              : `Calls POST /api/predict with crop_box for Face #${selectedFace.face_index} (${inspectModelLabel} · ${xaiLabel}).`}
          </span>
        </div>
      </div>
    </div>
  );
}
