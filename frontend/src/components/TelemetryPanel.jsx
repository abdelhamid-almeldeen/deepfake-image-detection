import ProbabilityBars from "./ProbabilityBars.jsx";
import { XAI_LABEL_MAP, formatMb, formatMs, formatPct } from "../utils/format.js";

export default function TelemetryPanel({ result, activeSample }) {
  return (
    <div className="panel telemetry-panel">
      <div className="section-heading">
        <h2>Prediction &amp; Memory Telemetry</h2>
        {result && (
          <span className="telemetry-model-tag">
            {result.model} · {result.device.toUpperCase()}
          </span>
        )}
      </div>

      {activeSample && (
        <div className="active-source-strip">
          <span>
            Active Curated Sample: <strong>{activeSample.id}</strong>
          </span>
          <span
            className={`badge ${
              activeSample.label_name === "fake" ? "badge-fake-soft" : "badge-ok"
            }`}
          >
            Ground Truth: {activeSample.label_name.toUpperCase()}
          </span>
        </div>
      )}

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
              <ProbabilityBars probabilities={result.probabilities} />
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
                {XAI_LABEL_MAP[result.xai_method] || result.xai_method}
              </strong>
            </div>
          </div>
        </div>
      ) : (
        <div className="empty-state">
          <p>
            Upload an image or select a curated sample, then click{" "}
            <strong>Run Detection</strong> to inspect class probabilities, latency, and peak RAM.
          </p>
        </div>
      )}
    </div>
  );
}
