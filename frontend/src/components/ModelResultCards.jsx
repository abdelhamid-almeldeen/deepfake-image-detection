import ProbabilityBars from "./ProbabilityBars.jsx";
import { formatMb, formatMs, formatPct, getVerdictMeta, modelDisplayName } from "../utils/format.js";

export default function ModelResultCards({
  results,
  unavailableModels = [],
  activeSample = null,
  xaiFallbackLabel = "0 ms",
}) {
  return (
    <div className="compare-cards-grid">
      {results.map((item) => {
        const matchesGroundTruth = activeSample
          ? item.predicted_class === activeSample.label_name
          : null;
        const meta = getVerdictMeta(item.predicted_class);

        return (
          <article key={item.model} className="compare-card">
            <div className="compare-card-header">
              <div>
                <h3>{modelDisplayName(item.model)}</h3>
                <div className="model-id">{item.model_name}</div>
              </div>
              <span className={`verdict-pill ${meta.toneClass}`}>
                {meta.label} · {formatPct(item.confidence)}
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
                  {item.xai_method === "none" ? xaiFallbackLabel : formatMs(item.xai_latency_ms)}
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

      {unavailableModels.map((missing) => (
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
  );
}
