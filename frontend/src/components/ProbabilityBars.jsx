import { formatPct } from "../utils/format.js";

export default function ProbabilityBars({ probabilities }) {
  return (
    <div className="prob-rows">
      <div className="prob-item">
        <div className="prob-label-row">
          <span>Real</span>
          <span>{formatPct(probabilities?.real)}</span>
        </div>
        <div className="bar-track">
          <div
            className="bar-fill bar-real"
            style={{ width: formatPct(probabilities?.real) }}
          />
        </div>
      </div>
      <div className="prob-item">
        <div className="prob-label-row">
          <span>Fake</span>
          <span>{formatPct(probabilities?.fake)}</span>
        </div>
        <div className="bar-track">
          <div
            className="bar-fill bar-fake"
            style={{ width: formatPct(probabilities?.fake) }}
          />
        </div>
      </div>
    </div>
  );
}
