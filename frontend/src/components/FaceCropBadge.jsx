import { faceCropSummary } from "../utils/format.js";

export default function FaceCropBadge({ result, compact = false }) {
  const summary = faceCropSummary(result);
  if (!summary) {
    return null;
  }

  return (
    <div className={`crop-status-row ${compact ? "is-compact" : ""}`}>
      <span className={`badge ${summary.tone}`}>{summary.label}</span>
      {summary.detail && (
        <span className="crop-box-coords" title="Crop bounding box in oriented source coordinates">
          {summary.detail}
        </span>
      )}
    </div>
  );
}