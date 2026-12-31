const VERDICT_COLORS = {
  real: "#2c5e46",
  fake: "#8e1f2d",
  uncertain: "#9a6324",
};

function verdictColor(verdict) {
  return VERDICT_COLORS[verdict] || VERDICT_COLORS.uncertain;
}

export default function MultiFaceCanvas({ result, selectedFaceIndex, onSelectFace }) {
  if (!result || !result.oriented_preview_base64) return null;

  const imgW = Math.max(1, Number(result.image_width || 1));
  const imgH = Math.max(1, Number(result.image_height || 1));
  const maxDim = Math.max(imgW, imgH);
  const strokeWidth = Math.max(2, Math.round(maxDim / 260));
  const fontSize = Math.max(12, Math.round(maxDim / 48));
  const labelHeight = Math.round(fontSize * 1.6);
  const padX = Math.round(fontSize * 0.55);

  const previewUrl = `data:image/jpeg;base64,${result.oriented_preview_base64}`;
  const faces = Array.isArray(result.faces) ? result.faces : [];

  return (
    <div className="multi-face-canvas-wrap">
      <div className="multi-face-canvas-stage">
        <div className="multi-face-canvas-frame">
          <img
            src={previewUrl}
            alt={`Annotated upload showing ${faces.length} detected face${faces.length === 1 ? "" : "s"}`}
            className="multi-face-preview-img"
            width={imgW}
            height={imgH}
          />
          <svg
            className="multi-face-svg"
            viewBox={`0 0 ${imgW} ${imgH}`}
            preserveAspectRatio="xMidYMid meet"
            aria-label="Interactive face bounding box overlay"
          >
          {faces.map((face) => {
            const coords =
              Array.isArray(face.raw_box) && face.raw_box.length === 4
                ? face.raw_box
                : face.box;
            const [x1, y1, x2, y2] = coords;
            const w = Math.max(1, x2 - x1);
            const h = Math.max(1, y2 - y1);
            const verdict = face.ensemble?.verdict || "uncertain";
            const color = verdictColor(verdict);
            const isSelected = face.face_index === selectedFaceIndex;
            const labelText = `Face #${face.face_index} · ${verdict.toUpperCase()}`;
            const labelWidth = Math.min(
              imgW,
              Math.max(labelHeight * 2.5, Math.round(labelText.length * fontSize * 0.62 + padX * 2))
            );
            const labelX = Math.max(0, Math.min(x1, imgW - labelWidth));
            const labelY =
              y1 >= labelHeight + strokeWidth
                ? y1 - labelHeight - strokeWidth
                : Math.min(imgH - labelHeight, y1 + strokeWidth);

            const handleActivate = () => onSelectFace(face.face_index);
            const handleKeyDown = (event) => {
              if (event.key === "Enter" || event.key === " ") {
                event.preventDefault();
                handleActivate();
              }
            };

            return (
              <g
                key={face.face_index}
                role="button"
                tabIndex={0}
                aria-label={labelText}
                aria-pressed={isSelected}
                className={`face-box-group ${isSelected ? "is-selected" : ""}`}
                onClick={handleActivate}
                onKeyDown={handleKeyDown}
              >
                {isSelected && (
                  <rect
                    x={x1 - strokeWidth}
                    y={y1 - strokeWidth}
                    width={w + strokeWidth * 2}
                    height={h + strokeWidth * 2}
                    fill={color}
                    fillOpacity="0.12"
                    stroke="#fffdf9"
                    strokeWidth={strokeWidth * 1.15}
                  />
                )}
                <rect
                  x={x1}
                  y={y1}
                  width={w}
                  height={h}
                  fill="transparent"
                  stroke={color}
                  strokeWidth={isSelected ? strokeWidth * 1.5 : strokeWidth}
                />
                <rect
                  x={labelX}
                  y={labelY}
                  width={labelWidth}
                  height={labelHeight}
                  fill={color}
                  rx="2"
                />
                <text
                  x={labelX + padX}
                  y={labelY + labelHeight * 0.7}
                  fill="#fffdf9"
                  fontSize={fontSize}
                  fontWeight="600"
                  fontFamily="Inter, -apple-system, BlinkMacSystemFont, sans-serif"
                >
                  {labelText}
                </text>
              </g>
            );
          })}
          </svg>
        </div>
      </div>

      {result.skipped_tiny_faces > 0 && (
        <p className="multi-face-tiny-note">
          Skipped {result.skipped_tiny_faces} tiny face(s) &lt; {result.min_face_size_px}px
        </p>
      )}
    </div>
  );
}
