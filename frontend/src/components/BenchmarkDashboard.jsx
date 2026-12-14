import ErrorBanner from "./ErrorBanner.jsx";
import {
  formatNumber,
  formatPct,
  formatTimestamp,
  modelDisplayName,
} from "../utils/format.js";

const METRIC_COLUMNS = [
  { key: "accuracy", label: "Accuracy" },
  { key: "precision", label: "Precision" },
  { key: "recall", label: "Recall" },
  { key: "f1", label: "F1-Score" },
  { key: "roc_auc", label: "ROC-AUC" },
];

function ConfusionMatrixCard({ modelEntry }) {
  const matrix = modelEntry?.metrics?.confusion_matrix || [
    [0, 0],
    [0, 0],
  ];
  const tn = Number(matrix[0]?.[0] || 0);
  const fp = Number(matrix[0]?.[1] || 0);
  const fn = Number(matrix[1]?.[0] || 0);
  const tp = Number(matrix[1]?.[1] || 0);

  const realRowTotal = tn + fp;
  const fakeRowTotal = fn + tp;
  const formatRowShare = (count, denom) =>
    denom > 0 ? `${((count / denom) * 100).toFixed(1)}%` : "0.0%";

  return (
    <article className="panel cm-card">
      <div className="cm-card-header">
        <div>
          <h3>{modelEntry.display_name}</h3>
          <span className="telemetry-model-tag">{modelEntry.model_name}</span>
        </div>
        <span className="badge badge-cache">
          AUC {formatPct(modelEntry.metrics?.roc_auc)}
        </span>
      </div>

      <div className="cm-grid-wrap" role="table" aria-label={`${modelEntry.display_name} confusion matrix`}>
        <div className="cm-corner" />
        <div className="cm-col-head" role="columnheader">Pred: Real</div>
        <div className="cm-col-head" role="columnheader">Pred: Fake</div>

        <div className="cm-row-head" role="rowheader">True: Real</div>
        <div className="cm-cell cm-cell-diag" role="cell">
          <strong>{formatNumber(tn)}</strong>
          <span>{formatRowShare(tn, realRowTotal)} · TN</span>
        </div>
        <div className="cm-cell cm-cell-err" role="cell">
          <strong>{formatNumber(fp)}</strong>
          <span>{formatRowShare(fp, realRowTotal)} · FP</span>
        </div>

        <div className="cm-row-head" role="rowheader">True: Fake</div>
        <div className="cm-cell cm-cell-err" role="cell">
          <strong>{formatNumber(fn)}</strong>
          <span>{formatRowShare(fn, fakeRowTotal)} · FN</span>
        </div>
        <div className="cm-cell cm-cell-diag" role="cell">
          <strong>{formatNumber(tp)}</strong>
          <span>{formatRowShare(tp, fakeRowTotal)} · TP</span>
        </div>
      </div>

      {modelEntry.confusion_matrix_url && (
        <figure className="cm-png-figure">
          <img
            src={modelEntry.confusion_matrix_url}
            alt={`Phase 3 exported confusion matrix for ${modelEntry.display_name}`}
            loading="lazy"
          />
          <figcaption>Exported Phase 3 Plot ({modelEntry.confusion_matrix_plot})</figcaption>
        </figure>
      )}
    </article>
  );
}

function DatasetAuditCard({ audit }) {
  if (!audit) return null;
  const leakagePassed = Boolean(audit.leakage_check?.passed);
  const md5Cross = Number(audit.leakage_check?.exact_md5_cross_split ?? 0);
  const phashCross = Number(audit.leakage_check?.near_phash_cross_split ?? 0);
  const realCount = Number(audit.class_balance?.per_class?.real || 0);
  const fakeCount = Number(audit.class_balance?.per_class?.fake || 0);
  const realProp = Number(audit.class_balance?.proportions?.real || 0);
  const fakeProp = Number(audit.class_balance?.proportions?.fake || 0);

  return (
    <section className="panel audit-panel" aria-label="Phase 1 Dataset & Leakage Audit">
      <div className="section-heading">
        <div>
          <h2>Phase 1 Dataset &amp; Leakage Audit</h2>
          <p className="viewer-subtitle">
            {audit.dataset_id || "Hemg/deepfake-and-real-images"} · {audit.image_size || 256}x
            {audit.image_size || 256} RGB · Seed {audit.seed ?? 42}
          </p>
        </div>
        <span className={`badge ${leakagePassed ? "badge-ok" : "badge-missing"}`}>
          {leakagePassed
            ? `${md5Cross + phashCross} Cross-Split Leakage (Verified)`
            : "Leakage Alert"}
        </span>
      </div>

      <div className="metrics-grid audit-summary-grid">
        <div className="metric-card">
          <span className="metric-label">Raw Images Audited</span>
          <strong className="metric-value">{formatNumber(audit.raw_total)}</strong>
          <span className="audit-sub">
            Corrupted: {formatNumber(audit.corrupted_count)} · Invalid Mode:{" "}
            {formatNumber(audit.invalid_mode_count)}
          </span>
        </div>
        <div className="metric-card">
          <span className="metric-label">MD5 Exact Dedup Removed</span>
          <strong className="metric-value">{formatNumber(audit.md5_duplicates_removed)}</strong>
          <span className="audit-sub">Exact byte-hash duplicates dropped</span>
        </div>
        <div className="metric-card">
          <span className="metric-label">pHash Near-Dedup Removed</span>
          <strong className="metric-value">{formatNumber(audit.phash_duplicates_removed)}</strong>
          <span className="audit-sub">
            Total removed: {formatNumber(audit.total_duplicates_removed)}
          </span>
        </div>
        <div className="metric-card">
          <span className="metric-label">Unique Post-Dedup Dataset</span>
          <strong className="metric-value">{formatNumber(audit.post_dedup_total)}</strong>
          <span className="audit-sub">
            Real {formatNumber(realCount)} ({formatPct(realProp)}) · Fake{" "}
            {formatNumber(fakeCount)} ({formatPct(fakeProp)})
          </span>
        </div>
      </div>

      <div className="audit-splits-grid">
        {["train", "val", "test"].map((splitKey) => {
          const splitInfo = audit.splits?.[splitKey];
          if (!splitInfo) return null;
          return (
            <div key={splitKey} className="audit-split-card">
              <div className="audit-split-top">
                <span className="audit-split-name">{splitKey.toUpperCase()} Split</span>
                <span className="badge badge-cache">{formatPct(splitInfo.proportion)}</span>
              </div>
              <strong className="audit-split-count">{formatNumber(splitInfo.count)} images</strong>
              <span className="audit-sub">
                Real: {formatNumber(splitInfo.per_class?.real || 0)} · Fake:{" "}
                {formatNumber(splitInfo.per_class?.fake || 0)}
              </span>
            </div>
          );
        })}
      </div>

      <div className="leakage-footer">
        <span>
          Exact MD5 Cross-Split Overlaps: <strong>{md5Cross}</strong>
        </span>
        <span>
          Near-pHash Cross-Split Overlaps: <strong>{phashCross}</strong>
        </span>
      </div>
    </section>
  );
}

export default function BenchmarkDashboard({ reports, loading, error, onRefresh }) {
  const comparisonRows = reports?.comparison_table || [];
  const modelsMap = reports?.models || {};
  const orderedModelEntries = comparisonRows
    .map((row) => modelsMap[row.short_name])
    .filter(Boolean);
  const crossErrors = reports?.cross_model_error_analysis;

  return (
    <div className="dashboard-stack">
      <section className="panel dashboard-header-panel">
        <div className="section-heading dashboard-top-row">
          <div>
            <h2>Held-Out Test Benchmark &amp; Dataset Integrity</h2>
            <p className="viewer-subtitle">
              Phase 3 offline test evaluation results alongside Phase 1 deduplication &amp; leakage audit
            </p>
          </div>
          <button
            type="button"
            className="btn-secondary btn-compact"
            onClick={onRefresh}
            disabled={loading}
          >
            {loading ? "Refreshing..." : "Refresh Reports"}
          </button>
        </div>

        <ErrorBanner error={error} fallbackCode="reports_error" />

        {reports?.benchmark_available ? (
          <>
            <div className="metrics-grid benchmark-kpi-grid">
              <div className="metric-card metric-card-highlight">
                <span className="metric-label">Best Model (ROC-AUC)</span>
                <strong className="metric-value">
                  {modelDisplayName(reports.best_model_by_roc_auc)}
                </strong>
              </div>
              <div className="metric-card">
                <span className="metric-label">Held-Out Test Samples</span>
                <strong className="metric-value">
                  {formatNumber(reports.test_samples_count)}
                </strong>
              </div>
              <div className="metric-card">
                <span className="metric-label">Dataset Partition</span>
                <strong className="metric-value">
                  {reports.dataset_id || "Hemg/deepfake-and-real-images"}
                </strong>
              </div>
              <div className="metric-card">
                <span className="metric-label">Evaluated At</span>
                <strong className="metric-value">
                  {formatTimestamp(reports.generated_at)}
                </strong>
              </div>
            </div>

            <div className="benchmark-table-wrap">
              <table className="benchmark-table">
                <thead>
                  <tr>
                    <th>Architecture</th>
                    <th>Accuracy</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>F1-Score</th>
                    <th>ROC-AUC</th>
                    <th>FP</th>
                    <th>FN</th>
                  </tr>
                </thead>
                <tbody>
                  {comparisonRows.map((row) => {
                    const isBest = row.short_name === reports.best_model_by_roc_auc;
                    return (
                      <tr key={row.short_name} className={isBest ? "benchmark-row-best" : ""}>
                        <td>
                          <div className="benchmark-model-cell">
                            <strong>{row.display_name}</strong>
                            {isBest && <span className="badge badge-ok">Best AUC</span>}
                          </div>
                          <div className="model-id">{row.model_name}</div>
                        </td>
                        <td>{formatPct(row.accuracy)}</td>
                        <td>{formatPct(row.precision)}</td>
                        <td>{formatPct(row.recall)}</td>
                        <td>{formatPct(row.f1)}</td>
                        <td><strong>{formatPct(row.roc_auc)}</strong></td>
                        <td>{formatNumber(row.false_positives)}</td>
                        <td>{formatNumber(row.false_negatives)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            <div className="metric-bars-grid">
              {METRIC_COLUMNS.map((metric) => (
                <div key={metric.key} className="metric-bar-card">
                  <h3>{metric.label}</h3>
                  <div className="metric-bar-list">
                    {comparisonRows.map((row) => {
                      const val = Number(row[metric.key] || 0);
                      return (
                        <div key={`${metric.key}-${row.short_name}`} className="metric-bar-row">
                          <div className="prob-label-row">
                            <span>{row.display_name}</span>
                            <strong>{formatPct(val)}</strong>
                          </div>
                          <div className="bar-track">
                            <div
                              className={`bar-fill ${
                                row.short_name === reports.best_model_by_roc_auc
                                  ? "bar-accent"
                                  : "bar-real"
                              }`}
                              style={{ width: `${Math.max(0, Math.min(100, val * 100))}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              ))}
            </div>
          </>
        ) : loading && !reports ? (
          <div className="empty-state" role="status">
            <p>Loading held-out benchmark &amp; dataset audit...</p>
          </div>
        ) : !loading && !error && !reports?.benchmark_available ? (
          <div className="empty-state benchmark-empty-state">
            <h3>Held-Out Test Benchmark Not Exported Yet</h3>
            <p>
              {reports?.status_message ||
                "Phase 3 evaluation artifacts have not been exported to artifacts/reports/test_benchmark_report.json yet."}
            </p>
            <div className="benchmark-commands">
              <code>notebooks/05_evaluation_and_error_analysis.ipynb</code>
              <span>or</span>
              <code>python -m src.training.evaluate --dataset-config configs/dataset.yaml</code>
            </div>
          </div>
        ) : null}
      </section>

      {reports?.benchmark_available && orderedModelEntries.length > 0 && (
        <section className="cm-section" aria-label="Per-Model Confusion Matrices">
          <div className="section-heading">
            <h2>Held-Out Confusion Matrices (Real vs. Fake)</h2>
          </div>
          <div className="cm-cards-grid">
            {orderedModelEntries.map((entry) => (
              <ConfusionMatrixCard key={entry.short_name} modelEntry={entry} />
            ))}
          </div>
        </section>
      )}

      {reports?.benchmark_available && crossErrors && (
        <section className="panel cross-error-panel" aria-label="Cross-Model Error Analysis">
          <div className="section-heading">
            <div>
              <h2>Cross-Model Error Overlap</h2>
              <p className="viewer-subtitle">
                Errors shared by all compared models vs. errors unique to a single architecture
              </p>
            </div>
            <span className="badge badge-missing">
              Shared Hard Errors: {formatNumber(crossErrors.shared_errors_count)}
            </span>
          </div>

          <div className="cross-error-grid">
            {Object.entries(crossErrors.model_unique_errors || {}).map(([shortName, stats]) => (
              <div key={shortName} className="metric-card">
                <span className="metric-label">Unique to {modelDisplayName(shortName)}</span>
                <strong className="metric-value">{formatNumber(stats.count)}</strong>
                <span className="audit-sub">
                  {stats.sample_ids?.length
                    ? `Examples: ${stats.sample_ids.slice(0, 3).join(", ")}`
                    : "No unique misclassifications"}
                </span>
              </div>
            ))}
          </div>
        </section>
      )}

      <DatasetAuditCard audit={reports?.dataset_audit} />
    </div>
  );
}
