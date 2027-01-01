import ActiveSampleStrip from "./ActiveSampleStrip.jsx";
import EnsembleVerdictBanner from "./EnsembleVerdictBanner.jsx";
import FaceCropBadge from "./FaceCropBadge.jsx";
import ModelResultCards from "./ModelResultCards.jsx";
import { XAI_LABEL_MAP, formatMb, formatMs } from "../utils/format.js";

export default function CompareResultsGrid({ compareResult, activeSample }) {
  return (
    <div className="panel compare-panel">
      <div className="section-heading">
        <div>
          <h2>Sequential 3-Model Comparison</h2>
          <p className="viewer-subtitle">
            Executed 1 model at a time under Single-Model Cache (load → infer → on-demand XAI → evict)
          </p>
        </div>
        <span className="telemetry-model-tag">
          all ({compareResult.results.length}/3 evaluated) · {compareResult.device.toUpperCase()}
        </span>
      </div>

      <ActiveSampleStrip activeSample={activeSample} prefix="Curated Sample" />
      <FaceCropBadge result={compareResult} />
      <EnsembleVerdictBanner
        ensemble={compareResult.ensemble}
        activeSample={activeSample}
      />

      <div className="metrics-grid compare-summary-grid">
        <div className="metric-card">
          <span className="metric-label">Total Inference Latency</span>
          <strong className="metric-value">
            {formatMs(compareResult.total_inference_latency_ms)}
          </strong>
        </div>
        <div className="metric-card">
          <span className="metric-label">Total XAI Latency</span>
          <strong className="metric-value">
            {compareResult.xai_method === "none"
              ? "Off (0 ms)"
              : formatMs(compareResult.total_xai_latency_ms)}
          </strong>
        </div>
        <div className="metric-card">
          <span className="metric-label">Overall Peak RAM</span>
          <strong className="metric-value">
            {formatMb(compareResult.overall_peak_ram_mb)}
          </strong>
        </div>
        <div className="metric-card">
          <span className="metric-label">XAI Method</span>
          <strong className="metric-value">
            {XAI_LABEL_MAP[compareResult.xai_method] || compareResult.xai_method}
          </strong>
        </div>
      </div>

      <ModelResultCards
        results={compareResult.results}
        unavailableModels={compareResult.unavailable_models}
        activeSample={activeSample}
        xaiFallbackLabel="0 ms"
      />
    </div>
  );
}
