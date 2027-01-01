export class ApiError extends Error {
  constructor(message, { status = 0, code = "request_failed", detail = null } = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.detail = detail;
  }
}

async function parseErrorResponse(response) {
  const status = response.status;
  try {
    const payload = await response.json();
    const message =
      payload?.message ||
      (typeof payload?.detail === "string" ? payload.detail : null) ||
      `Request failed with status ${status}.`;
    const code = payload?.error || `http_${status}`;
    return new ApiError(message, { status, code, detail: payload?.detail ?? null });
  } catch {
    return new ApiError(`Request failed with HTTP ${status}.`, {
      status,
      code: `http_${status}`,
    });
  }
}

async function requestJson(url, options, fallbackErrorMessage) {
  let response;
  try {
    response = await fetch(url, options);
  } catch (err) {
    throw new ApiError(
      `${fallbackErrorMessage}: ${err?.message || "network error"}.`,
      { code: "network_error" }
    );
  }
  if (!response.ok) {
    throw await parseErrorResponse(response);
  }
  return response.json();
}

export async function fetchHealth() {
  return requestJson("/api/health", undefined, "Unable to reach FastAPI backend (/api/health)");
}

export async function fetchSamples() {
  return requestJson("/api/samples", undefined, "Unable to load curated samples (/api/samples)");
}

export async function fetchReports() {
  return requestJson(
    "/api/reports",
    undefined,
    "Unable to load benchmark and dataset audit reports (/api/reports)"
  );
}

export async function runPrediction({
  file = null,
  sampleId = null,
  model,
  xai,
  alpha = 0.45,
  autoFaceCrop = true,
  cropBox = null,
}) {
  const formData = new FormData();
  if (file) {
    formData.append("file", file);
  } else if (sampleId) {
    formData.append("sample_id", sampleId);
  }
  formData.append("model", model);
  formData.append("xai", xai);
  formData.append("alpha", String(alpha));
  formData.append("auto_face_crop", autoFaceCrop ? "true" : "false");
  if (Array.isArray(cropBox) && cropBox.length === 4) {
    formData.append("crop_box", cropBox.join(","));
  } else if (typeof cropBox === "string" && cropBox.trim()) {
    formData.append("crop_box", cropBox.trim());
  }

  return requestJson(
    "/api/predict",
    {
      method: "POST",
      body: formData,
    },
    "Prediction request failed to reach backend"
  );
}

export async function runMultiFacePrediction({
  file = null,
  sampleId = null,
  model = "all",
  autoFaceCrop = true,
  minFaceSizePx = 48,
}) {
  const formData = new FormData();
  if (file) {
    formData.append("file", file);
  } else if (sampleId) {
    formData.append("sample_id", sampleId);
  }
  formData.append("model", model);
  formData.append("auto_face_crop", autoFaceCrop ? "true" : "false");
  formData.append("min_face_size_px", String(minFaceSizePx));

  return requestJson(
    "/api/predict/faces",
    {
      method: "POST",
      body: formData,
    },
    "Multi-face prediction request failed to reach backend"
  );
}

function extractFilenameFromDisposition(headerValue, fallback = "forensic-report.pdf") {
  if (!headerValue || typeof headerValue !== "string") {
    return fallback;
  }
  const utf8Match = headerValue.match(/filename\*=UTF-8''([^;]+)/i);
  const plainMatch = headerValue.match(/filename="([^"]+)"/i) || headerValue.match(/filename=([^;]+)/i);
  const raw = utf8Match?.[1] || plainMatch?.[1];
  if (!raw) {
    return fallback;
  }
  let decoded = raw.trim();
  if (utf8Match) {
    try {
      decoded = decodeURIComponent(decoded);
    } catch {
      return fallback;
    }
  }
  const sanitized = decoded.split(/[\\/]/).pop()?.trim();
  return sanitized || fallback;
}

export async function exportForensicPdf({
  file = null,
  sampleId = null,
  reportPayload,
}) {
  const formData = new FormData();
  if (file) {
    formData.append("file", file);
  } else if (sampleId) {
    formData.append("sample_id", sampleId);
  }
  formData.append("report_payload", JSON.stringify(reportPayload));

  let response;
  try {
    response = await fetch("/api/report/pdf", {
      method: "POST",
      body: formData,
    });
  } catch (err) {
    throw new ApiError(
      `PDF report export failed to reach backend: ${err?.message || "network error"}.`,
      { code: "network_error" }
    );
  }
  if (!response.ok) {
    throw await parseErrorResponse(response);
  }
  const blob = await response.blob();
  const filename = extractFilenameFromDisposition(response.headers.get("Content-Disposition"));
  return { blob, filename };
}
