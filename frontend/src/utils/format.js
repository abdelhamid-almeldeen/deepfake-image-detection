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

export const MODEL_DISPLAY_MAP = {
  efficientnetv2_m: "EfficientNetV2-M",
  convnext_small: "ConvNeXt-Small",
  swinv2_small: "SwinV2-Small",
};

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

export const XAI_LABEL_MAP = {
  none: "None",
  gradcam: "Grad-CAM",
  swin_attention: "SwinV2 Attention",
};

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
