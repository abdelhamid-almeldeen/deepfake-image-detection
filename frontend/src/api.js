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

  return requestJson(
    "/api/predict",
    {
      method: "POST",
      body: formData,
    },
    "Prediction request failed to reach backend"
  );
}
