import ProbabilityBars from "./ProbabilityBars.jsx";
import { XAI_LABEL_MAP, formatMb, formatMs, formatPct, modelDisplayName } from "../utils/format.js";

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

      {activeSample && (
        <div className="active-source-strip">
          <span>
            Curated Sample: <strong>{activeSample.id}</strong>
            {activeSample.category ? ` (${activeSample.category})` : ""}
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

      <div className="compare-cards-grid">
        {compareResult.results.map((item) => {
          const matchesGroundTruth =
            activeSample ? item.predicted_class === activeSample.label_name : null;

          return (
            <article key={item.model} className="compare-card">
              <div className="compare-card-header">
                <div>
                  <h3>{modelDisplayName(item.model)}</h3>
                  <div className="model-id">{item.model_name}</div>
                </div>
                <span
                  className={`verdict-pill ${
                    item.predicted_class === "fake" ? "verdict-fake" : "verdict-real"
                  }`}
                >
                  {item.predicted_class.toUpperCase()} · {formatPct(item.confidence)}
                </span>
              </div>

              {matchesGroundTruth !== null && (
                <div className="gt-match-row">
                  <span className={`badge ${matchesGroundTruth ? "badge-ok" : "badge-fake-soft"}`}>
                    {matchesGroundTruth ? "Matches Ground Truth" : "Misclassified"}
                  </span>
                </div>
              )}

              <ProbabilityBars probabilities={item.probabilities} />

              <div className="compare-card-metrics">
                <div>
                  <span>Infer</span>
                  <strong>{formatMs(item.inference_latency_ms)}</strong>
                </div>
                <div>
                  <span>XAI</span>
                  <strong>
                    {item.xai_method === "none" ? "0 ms" : formatMs(item.xai_latency_ms)}
                  </strong>
                </div>
                <div>
                  <span>Peak RAM</span>
                  <strong>{formatMb(item.peak_ram_mb)}</strong>
                </div>
              </div>
            </article>
          );
        })}

        {compareResult.unavailable_models?.map((missing) => (
          <article key={missing.model} className="compare-card compare-card-unavailable">
            <div className="compare-card-header">
              <div>
                <h3>{missing.display_name}</h3>
                <div className="model-id">{missing.model_name}</div>
              </div>
              <span className="badge badge-missing">Unavailable</span>
            </div>
            <p className="unavailable-reason">{missing.reason}</p>
          </article>
        ))}
      </div>
    </div>
  );
}
