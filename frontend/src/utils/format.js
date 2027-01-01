export const FALLBACK_MODELS = [
  {
    short_name: "efficientnetv2_m",
    display_name: "EfficientNetV2-M",
    model_name: "tf_efficientnetv2_m.in21k_ft_in1k",
    checkpoint_available: false,
    supports_gradcam: true,
    supports_swin_attention: false,
  },
  {
    short_name: "convnext_small",
    display_name: "ConvNeXt-Small",
    model_name: "convnext_small.fb_in22k_ft_in1k",
    checkpoint_available: false,
    supports_gradcam: true,
    supports_swin_attention: false,
  },
  {
    short_name: "swinv2_small",
    display_name: "SwinV2-Small",
    model_name: "swinv2_small_window8_256.ms_in1k",
    checkpoint_available: false,
    supports_gradcam: true,
    supports_swin_attention: true,
  },
];

export const MODEL_DISPLAY_MAP = Object.fromEntries(
  FALLBACK_MODELS.map((model) => [model.short_name, model.display_name])
);

export const XAI_MODES = [
  {
    id: "none",
    label: "Off (Fast Inference)",
    shortLabel: "None",
    description: "No-grad classification only; zero XAI graph overhead.",
  },
  {
    id: "gradcam",
    label: "Grad-CAM",
    shortLabel: "Grad-CAM",
    description: "Class-discriminative spatial attribution on the target stage.",
  },
  {
    id: "swin_attention",
    label: "SwinV2 Attention Map",
    shortLabel: "SwinV2 Attention",
    description: "Final-stage shifted-window self-attention map (SwinV2-Small only).",
  },
];

export const XAI_LABEL_MAP = Object.fromEntries(
  XAI_MODES.map((mode) => [mode.id, mode.shortLabel])
);

export function formatNumber(value) {
  const numeric = Number(value);
  return Number.isFinite(numeric) ? numeric.toLocaleString("en-US") : "—";
}

export function formatTimestamp(isoString) {
  if (!isoString || typeof isoString !== "string") return "—";
  const parsed = new Date(isoString);
  if (Number.isNaN(parsed.getTime())) return isoString;
  return parsed.toLocaleString("en-US", {
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatPct(value) {
  return `${(Number(value || 0) * 100).toFixed(1)}%`;
}

export function formatMs(value) {
  return `${Number(value || 0).toFixed(1)} ms`;
}

export function formatMb(value) {
  return `${Number(value || 0).toFixed(1)} MB`;
}

export function toPngDataUrl(b64) {
  return b64 ? `data:image/png;base64,${b64}` : null;
}

export function modelDisplayName(shortName) {
  return MODEL_DISPLAY_MAP[shortName] || shortName;
}

export const VERDICT_META = {
  real: {
    label: "REAL",
    toneClass: "verdict-real",
    badgeTone: "badge-ok",
    color: "#2c5e46",
  },
  fake: {
    label: "FAKE",
    toneClass: "verdict-fake",
    badgeTone: "badge-fake-soft",
    color: "#8e1f2d",
  },
  uncertain: {
    label: "UNCERTAIN",
    toneClass: "verdict-uncertain",
    badgeTone: "badge-missing",
    color: "#9a6324",
  },
};

export function getVerdictMeta(verdict) {
  return VERDICT_META[verdict] || VERDICT_META.uncertain;
}

export function faceCropSummary(result) {
  if (!result || !result.face_crop_status) return null;
  const box =
    Array.isArray(result.face_crop_box) && result.face_crop_box.length === 4
      ? `[${result.face_crop_box[0]}, ${result.face_crop_box[1]}] → [${result.face_crop_box[2]}, ${result.face_crop_box[3]}]`
      : null;

  switch (result.face_crop_status) {
    case "cropped":
      return { label: "Face Auto-Cropped", tone: "badge-ok", detail: box };
    case "skipped_already_cropped":
      return { label: "Tight Face · Full Frame", tone: "badge-cache", detail: null };
    case "no_face_detected":
      return { label: "Full Frame · No Face Detected", tone: "badge-missing", detail: null };
    case "sample_bypassed":
      return { label: "Curated Sample · Uncropped", tone: "badge-muted", detail: null };
    case "disabled":
    default:
      return { label: "Full Frame · Crop Off", tone: "badge-muted", detail: null };
  }
}
