import ProbabilityBars from "./ProbabilityBars.jsx";
import { formatPct } from "../utils/format.js";

function agreementLabel(ensemble) {
  const evaluated = Number(ensemble?.models_evaluated || 0);
  if (ensemble?.agreement === "single_model") {
    return "Single Model";
  }
  if (ensemble?.agreement === "unanimous") {
    return `Unanimous ${evaluated}/${evaluated}`;
  }
  const fakeVotes = Number(ensemble?.votes?.fake ?? 0);
  const realVotes = Number(ensemble?.votes?.real ?? 0);
  return `Split ${fakeVotes}F / ${realVotes}R`;
}

function groundTruthBadge(ensemble, activeSample) {
  if (!activeSample) return null;
  if (ensemble.verdict === "uncertain") {
    return { label: "Needs Review (Uncertain)", tone: "badge-missing" };
  }
  if (ensemble.verdict === activeSample.label_name) {
    return { label: "Matches Ground Truth", tone: "badge-ok" };
  }
  return { label: "Misclassified", tone: "badge-fake-soft" };
}

export default function EnsembleVerdictBanner({ ensemble, activeSample }) {
  if (!ensemble) return null;

  const verdict = ensemble.verdict || "uncertain";
  const verdictTone =
    verdict === "fake"
      ? "verdict-fake"
      : verdict === "real"
      ? "verdict-real"
      : "verdict-uncertain";
  const agreementTone =
    ensemble.agreement === "split"
      ? "badge-missing"
      : ensemble.agreement === "unanimous"
      ? "badge-cache"
      : "badge-muted";
  const gtBadge = groundTruthBadge(ensemble, activeSample);

  return (
    <section
      className={`ensemble-banner ensemble-banner-${verdict}`}
      aria-label="Unified Ensemble Verdict"
    >
      <div className="ensemble-banner-head">
        <div>
          <span className="eyebrow">Unified Ensemble Verdict</span>
          <span className="ensemble-strategy-tag">
            mean probability · {ensemble.models_evaluated} model
            {ensemble.models_evaluated === 1 ? "" : "s"}
          </span>
        </div>
        <div className="ensemble-badges">
          <span className={`badge ${agreementTone}`}>{agreementLabel(ensemble)}</span>
          {gtBadge && <span className={`badge ${gtBadge.tone}`}>{gtBadge.label}</span>}
        </div>
      </div>

      <div className="verdict-row ensemble-verdict-row">
        <div className={`verdict-badge ensemble-verdict-pill ${verdictTone}`}>
          <span className="verdict-label">Ensemble</span>
          <strong className="verdict-value">{verdict.toUpperCase()}</strong>
        </div>

        <div className="confidence-block">
          <div className="confidence-header">
            <span>Ensemble Confidence</span>
            <strong>{formatPct(ensemble.confidence)}</strong>
          </div>
          <ProbabilityBars probabilities={ensemble.probabilities} />
        </div>
      </div>

      <p className="ensemble-rationale">{ensemble.rationale}</p>
    </section>
  );
}
