export default function SamplePicker({
  samples,
  loading,
  disabled = false,
  selectedSampleId,
  onSelectSample,
  onClearSample,
}) {
  return (
    <div className="sample-picker">
      <div className="section-heading">
        <h3 className="control-step-heading">Curated Held-Out Samples</h3>
        {selectedSampleId ? (
          <button type="button" className="link-button" onClick={onClearSample}>
            Clear Sample
          </button>
        ) : (
          <span className="sample-count-tag">
            {loading ? "Loading..." : `${samples.length} available`}
          </span>
        )}
      </div>

      {loading ? (
        <div className="sample-empty-note">Checking curated Phase 3 samples...</div>
      ) : samples.length === 0 ? (
        <div className="sample-empty-note">
          No curated test samples exported yet. Export held-out samples in Phase 3 to{" "}
          <code>artifacts/samples/</code>, or upload an image above.
        </div>
      ) : (
        <div className="sample-grid" role="listbox" aria-label="Curated test samples">
          {samples.map((sample) => {
            const isSelected = sample.id === selectedSampleId;
            return (
              <button
                key={sample.id}
                type="button"
                role="option"
                aria-selected={isSelected}
                disabled={disabled}
                className={`sample-card ${isSelected ? "sample-card-selected" : ""}`}
                onClick={() => onSelectSample(sample)}
              >
                <div className="sample-thumb-wrap">
                  <img
                    src={sample.image_url}
                    alt={`${sample.id} (${sample.label_name})`}
                    className="sample-thumb"
                    loading="lazy"
                  />
                  <span
                    className={`sample-gt-badge ${
                      sample.label_name === "fake" ? "gt-fake" : "gt-real"
                    }`}
                  >
                    {sample.label_name.toUpperCase()}
                  </span>
                </div>
                <div className="sample-meta">
                  <span className="sample-id">{sample.id}</span>
                  {sample.category && <span className="sample-category">{sample.category}</span>}
                </div>
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
