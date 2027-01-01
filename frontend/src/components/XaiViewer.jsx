import FaceCropBadge from "./FaceCropBadge.jsx";
import { XAI_LABEL_MAP, modelDisplayName, toPngDataUrl } from "../utils/format.js";

function OriginalStageFigure({ originalUrl, faceCropped = false }) {
  return (
    <figure className="image-frame">
      <div className="square-stage">
        <img
          src={originalUrl}
          alt={
            faceCropped
              ? "Auto-cropped 256x256 face input"
              : "Standardized 256x256 original input"
          }
        />
      </div>
      <figcaption>
        {faceCropped ? "Auto-Cropped Face (256×256 RGB)" : "Standardized Original (256×256 RGB)"}
      </figcaption>
    </figure>
  );
}

function BlendedSquareStage({ originalUrl, heatmapUrl, opacity, label }) {
  return (
    <div className="square-stage blended-stage">
      <img src={originalUrl} alt={`Original under ${label} heatmap`} className="layer-base" />
      <img
        src={heatmapUrl}
        alt={`${label} saliency heatmap overlay`}
        className="layer-heatmap"
        style={{ opacity }}
      />
    </div>
  );
}

export default function XaiViewer({
  result,
  compareResult,
  opacity,
  onOpacityChange,
  previewUrl,
  emptyMessage = null,
}) {
  const isCompareMode = Boolean(compareResult);
  const compareItemsWithMaps = (compareResult?.results || []).filter(
    (item) => item.original_base64 && item.heatmap_base64
  );
  const sharedCompareOriginalUrl = toPngDataUrl(compareItemsWithMaps[0]?.original_base64);

  const singleOriginalUrl = toPngDataUrl(result?.original_base64);
  const singleHeatmapUrl = toPngDataUrl(result?.heatmap_base64);
  const hasSingleXai = Boolean(singleOriginalUrl && singleHeatmapUrl);
  const hasAnyXai = isCompareMode ? compareItemsWithMaps.length > 0 : hasSingleXai;
  const hasAnyResult = Boolean(result || compareResult);
  const activeCropResult = isCompareMode ? compareResult : result;
  const isFaceCropped = Boolean(activeCropResult?.face_crop_applied);

  return (
    <div className="panel viewer-panel">
      <div className="viewer-header">
        <div>
          <h2>
            {isCompareMode
              ? "Synced 3-Model Original & XAI Heatmaps"
              : "Side-by-Side Original & XAI Heatmap"}
          </h2>
          <p className="viewer-subtitle">
            256×256 {isFaceCropped ? "auto-cropped face" : "standardized input"} alongside
            interactive {isCompareMode ? "synchronized Grad-CAM" : "heatmap"} overlay blending
          </p>
          <FaceCropBadge result={activeCropResult} compact />
        </div>

        <div className="slider-control">
          <label htmlFor="xai-opacity-slider">
            Heatmap Opacity: <strong>{Math.round(opacity * 100)}%</strong>
          </label>
          <input
            id="xai-opacity-slider"
            type="range"
            min="0"
            max="1"
            step="0.01"
            value={opacity}
            onChange={(e) => onOpacityChange(Number(e.target.value))}
            disabled={!hasAnyXai}
          />
        </div>
      </div>

      {isCompareMode && hasAnyXai ? (
        <div className="compare-xai-grid">
          <OriginalStageFigure
            originalUrl={sharedCompareOriginalUrl}
            faceCropped={isFaceCropped}
          />

          {compareItemsWithMaps.map((item) => (
            <figure key={item.model} className="image-frame">
              <BlendedSquareStage
                originalUrl={toPngDataUrl(item.original_base64)}
                heatmapUrl={toPngDataUrl(item.heatmap_base64)}
                opacity={opacity}
                label={modelDisplayName(item.model)}
              />
              <figcaption>
                <strong>{modelDisplayName(item.model)}</strong> ·{" "}
                {item.predicted_class.toUpperCase()} ({Math.round(opacity * 100)}%{" "}
                {XAI_LABEL_MAP[item.xai_method] || item.xai_method})
              </figcaption>
            </figure>
          ))}
        </div>
      ) : !isCompareMode && hasSingleXai ? (
        <div className="side-by-side-grid">
          <OriginalStageFigure originalUrl={singleOriginalUrl} faceCropped={isFaceCropped} />

          <figure className="image-frame">
            <BlendedSquareStage
              originalUrl={singleOriginalUrl}
              heatmapUrl={singleHeatmapUrl}
              opacity={opacity}
              label={XAI_LABEL_MAP[result.xai_method] || "XAI"}
            />
            <figcaption>
              {XAI_LABEL_MAP[result.xai_method] || result.xai_method} Blend (
              {Math.round(opacity * 100)}% overlay)
            </figcaption>
          </figure>
        </div>
      ) : hasAnyResult ? (
        <div className="viewer-no-xai">
          {previewUrl && (
            <img
              src={previewUrl}
              alt="Analyzed input without XAI"
              className="no-xai-thumb"
            />
          )}
          <div>
            <h3>XAI Overlay Disabled</h3>
            <p>
              Inference ran with <code>xai=none</code>. Select <strong>Grad-CAM</strong>
              {!isCompareMode && (
                <>
                  {" "}
                  or <strong>SwinV2 Attention Map</strong>
                </>
              )}{" "}
              and re-run to inspect spatial attribution heatmaps.
            </p>
          </div>
        </div>
      ) : (
        <div className="empty-state viewer-empty">
          <p>
            {emptyMessage ||
              "No attribution map rendered yet. Attribution tensors and PyTorch hooks are created on demand and released immediately after each model run."}
          </p>
        </div>
      )}
    </div>
  );
}
