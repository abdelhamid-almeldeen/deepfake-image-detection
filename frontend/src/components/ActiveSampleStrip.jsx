export default function ActiveSampleStrip({ activeSample, prefix = "Curated Sample" }) {
  if (!activeSample) {
    return null;
  }

  return (
    <div className="active-source-strip">
      <span>
        {prefix}: <strong>{activeSample.id}</strong>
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
  );
}
