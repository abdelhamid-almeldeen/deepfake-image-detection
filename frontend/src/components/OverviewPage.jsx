import { formatNumber, formatPct } from "../utils/format.js";

const ARCHITECTURE_CARDS = [
  {
    index: "01",
    short_name: "efficientnetv2_m",
    display_name: "EfficientNetV2-M",
    family: "MBConv / Fused-MBConv CNN",
    params: "~54.4M",
    normalization: "0.5 / 0.5",
    xai: "Grad-CAM",
    summary:
      "Compound-scaled convolutional backbone tuned for high precision—minimizing false positives on authentic portraits while preserving local texture cues.",
  },
  {
    index: "02",
    short_name: "convnext_small",
    display_name: "ConvNeXt-Small",
    family: "Modernized Pure CNN",
    params: "~50.2M",
    normalization: "ImageNet",
    xai: "Grad-CAM",
    summary:
      "Depthwise 7×7 convolutional architecture combining translation-equivariant local inductive bias with Transformer-inspired macro design for top overall generalization.",
  },
  {
    index: "03",
    short_name: "swinv2_small",
    display_name: "SwinV2-Small",
    family: "Shifted-Window Transformer",
    params: "~49.7M",
    normalization: "ImageNet",
    xai: "Grad-CAM + Attention",
    summary:
      "Hierarchical self-attention backbone capturing global facial coherence and long-range synthesis inconsistencies across 256×256 native windows.",
  },
];

const PIPELINE_STEPS = [
  {
    num: "01",
    title: "Data Integrity",
    metric: "190,335 → 158,702",
    description:
      "Corrupted-image screening, exact MD5 deduplication, and perceptual pHash filtering remove 31,633 redundant or conflicting samples before splitting.",
  },
  {
    num: "02",
    title: "Fair Training",
    metric: "80 / 10 / 10 · Seed 42",
    description:
      "All three ~50M-parameter families share identical stratified splits, artifact-preserving augmentations, label-smoothed loss, and early stopping.",
  },
  {
    num: "03",
    title: "Explainable AI",
    metric: "On-Demand Heatmaps",
    description:
      "Grad-CAM across all three backbones (with NHWC→NCHW reshape for SwinV2) plus forward-only SwinV2 shifted-window attention maps.",
  },
  {
    num: "04",
    title: "Low-Resource Serving",
    metric: "6 GB RAM · 3 GB VRAM Ready",
    description:
      "Hardware-agnostic local execution with a Single-Model Cache, sequential 3-model comparison, and guaranteed hook and tensor cleanup after every pass.",
  },
];

function selectTriptychSamples(samples) {
  if (!Array.isArray(samples) || samples.length === 0) {
    return [];
  }
  const byId = new Map(samples.map((item) => [item.id, item]));
  const preferred = [
    { sample: byId.get("real_004"), role: "Authentic Reference", slot: "left" },
    { sample: byId.get("fake_001"), role: "Challenging Synthetic", slot: "center" },
    { sample: byId.get("fake_004"), role: "Synthetic Reference", slot: "right" },
  ];

  if (preferred.every((entry) => entry.sample)) {
    return preferred;
  }

  return samples.slice(0, 3).map((sample, idx) => ({
    sample,
    role: `${sample.category ? `${sample.category} ` : ""}${sample.label_name === "fake" ? "Synthetic" : "Authentic"}`,
    slot: idx === 1 ? "center" : idx === 0 ? "left" : "right",
  }));
}

export default function OverviewPage({
  samples,
  samplesLoading,
  reports,
  onOpenDetector,
  onOpenBenchmarks,
  onInspectSample,
}) {
  const triptych = selectTriptychSamples(samples);
  const modelsMap = reports?.models || {};
  const audit = reports?.dataset_audit;

  return (
    <main className="overview-page" role="tabpanel" aria-label="Project Overview">
      <section className="editorial-hero">
        <span className="editorial-hero-eyebrow">
          Egyptian Russian University · Faculty of Artificial Intelligence · Team 56
        </span>
        <h1 className="editorial-hero-title">
          Deep Fake <em>Recognition</em>
        </h1>
        <p className="editorial-hero-subtitle">
          A comparative forensic study of CNN and Vision Transformer architectures for
          256×256 image authenticity verification with on-demand Explainable AI.
        </p>

        <div className="editorial-hero-actions">
          <button
            type="button"
            className="editorial-cta-primary"
            onClick={onOpenDetector}
          >
            Open Detector <span aria-hidden="true">↗</span>
          </button>
          <button
            type="button"
            className="editorial-cta-link"
            onClick={onOpenBenchmarks}
          >
            Explore Benchmarks <span aria-hidden="true">↗</span>
          </button>
        </div>
      </section>

      <section className="editorial-triptych-section" aria-label="Curated Held-Out Sample Plates">
        {triptych.length > 0 ? (
          <div className="editorial-triptych">
            {triptych.map(({ sample, role, slot }) => (
              <button
                key={sample.id}
                type="button"
                className={`triptych-plate ${slot === "center" ? "triptych-plate-center" : ""}`}
                onClick={() => onInspectSample(sample)}
                aria-label={`Inspect curated sample ${sample.id} (${sample.label_name}) in Detector`}
              >
                <div className="triptych-frame">
                  <img
                    src={sample.image_url}
                    alt={`${sample.id} — ${role}`}
                    loading="eager"
                  />
                </div>
                <div className="triptych-caption">
                  <div className="triptych-caption-main">
                    <span className="triptych-id">{sample.id}</span>
                    <span className="triptych-role">{role}</span>
                  </div>
                  <span className="triptych-inspect">Inspect ↗</span>
                </div>
              </button>
            ))}
          </div>
        ) : (
          <div className="editorial-triptych">
            {["Plate I", "Plate II", "Plate III"].map((label, idx) => (
              <div
                key={label}
                className={`triptych-plate ${idx === 1 ? "triptych-plate-center" : ""}`}
              >
                <div className="triptych-frame">
                  <div className="triptych-placeholder">
                    {samplesLoading ? "Loading plate..." : label}
                  </div>
                </div>
                <div className="triptych-caption">
                  <div className="triptych-caption-main">
                    <span className="triptych-id">{label}</span>
                    <span className="triptych-role">Held-Out Test Sample</span>
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}

        <p className="triptych-footnote">
          Select any curated plate above to launch immediate forensic detection and spatial
          attribution in the Detector, or upload your own image.
        </p>
      </section>

      <section className="overview-section" aria-label="About the Study">
        <div className="overview-section-head">
          <div>
            <span className="eyebrow">Study Abstract</span>
            <h2 className="overview-section-title">
              Rigorous verification, <em>transparently explained</em>
            </h2>
          </div>
        </div>

        <div className="about-grid">
          <p className="about-pullquote">
            When three distinct vision paradigms train on the exact same{" "}
            <em>leakage-free</em> corpus, their errors reveal why no single inductive bias tells
            the whole story.
          </p>

          <div className="about-body">
            <p>
              This mini-project evaluates <strong>EfficientNetV2-M</strong>,{" "}
              <strong>ConvNeXt-Small</strong>, and <strong>SwinV2-Small</strong> at native{" "}
              <strong>256×256 RGB</strong> resolution on the{" "}
              <code>Hemg/deepfake-and-real-images</code> benchmark. Exact MD5 and perceptual
              pHash deduplication are enforced prior to splitting so every validation and test
              metric reflects true generalization with zero cross-split leakage.
            </p>
            <p>
              Designed for <strong>hardware-agnostic low-resource local deployment</strong>, the
              serving stack operates smoothly on modest machines down to{" "}
              <strong>6 GB RAM and 3 GB VRAM</strong> by keeping at most one stripped model in
              memory at a time, comparing all three sequentially, and reclaiming XAI hooks and
              tensors immediately after every inspection.
            </p>

            <div className="about-stats-row">
              <div className="about-stat">
                <strong>{audit ? formatNumber(audit.post_dedup_total) : "158,702"}</strong>
                <span>Clean Unique Images</span>
              </div>
              <div className="about-stat">
                <strong>
                  {modelsMap?.convnext_small?.metrics?.accuracy
                    ? formatPct(modelsMap.convnext_small.metrics.accuracy)
                    : "—"}
                </strong>
                <span>Top Test Accuracy</span>
              </div>
              <div className="about-stat">
                <strong>0</strong>
                <span>Cross-Split Leakage</span>
              </div>
            </div>
          </div>
        </div>
      </section>

      <section className="overview-section" aria-label="Three Architectural Families">
        <div className="overview-section-head">
          <div>
            <span className="eyebrow">Model Lineup</span>
            <h2 className="overview-section-title">
              Three architectural <em>families</em>
            </h2>
          </div>
          <button
            type="button"
            className="editorial-cta-link"
            onClick={onOpenBenchmarks}
          >
            View full held-out benchmark <span aria-hidden="true">↗</span>
          </button>
        </div>

        <div className="arch-grid">
          {ARCHITECTURE_CARDS.map((card) => {
            const metrics = modelsMap?.[card.short_name]?.metrics;
            const isBest = reports?.best_model_by_roc_auc === card.short_name;

            return (
              <article key={card.short_name} className="arch-card">
                <div className="arch-card-top">
                  <span className="arch-index">{card.index}</span>
                  {isBest ? (
                    <span className="badge badge-ok">Best AUC</span>
                  ) : (
                    <span className="badge badge-muted">{card.params}</span>
                  )}
                </div>
                <h3 className="arch-name">{card.display_name}</h3>
                <p className="arch-family">{card.family}</p>
                <p className="arch-summary">{card.summary}</p>

                <div className="arch-specs">
                  <div className="arch-spec-item">
                    <span>Test Accuracy</span>
                    <strong>{metrics ? formatPct(metrics.accuracy) : "—"}</strong>
                  </div>
                  <div className="arch-spec-item">
                    <span>ROC-AUC</span>
                    <strong>{metrics ? formatPct(metrics.roc_auc) : "—"}</strong>
                  </div>
                  <div className="arch-spec-item">
                    <span>Normalization</span>
                    <strong>{card.normalization}</strong>
                  </div>
                  <div className="arch-spec-item">
                    <span>XAI Support</span>
                    <strong>{card.xai}</strong>
                  </div>
                </div>
              </article>
            );
          })}
        </div>
      </section>

      <section className="overview-section" aria-label="Methodology Pipeline">
        <div className="overview-section-head">
          <div>
            <span className="eyebrow">Methodology</span>
            <h2 className="overview-section-title">
              From raw corpus to <em>live inspection</em>
            </h2>
          </div>
        </div>

        <div className="pipeline-grid">
          {PIPELINE_STEPS.map((step) => (
            <article key={step.num} className="pipeline-step">
              <span className="pipeline-num">Step {step.num}</span>
              <h3>{step.title}</h3>
              <span className="pipeline-metric">{step.metric}</span>
              <p>{step.description}</p>
            </article>
          ))}
        </div>
      </section>

      <footer className="editorial-footer">
        <span className="editorial-footer-credit">
          Egyptian Russian University · Faculty of Artificial Intelligence · Deep Learning · Team 56
        </span>
        <button
          type="button"
          className="editorial-cta-link"
          onClick={onOpenDetector}
        >
          Launch Forensic Detector <span aria-hidden="true">↗</span>
        </button>
      </footer>
    </main>
  );
}
