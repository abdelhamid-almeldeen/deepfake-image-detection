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

export async function fetchHealth() {
  let response;
  try {
    response = await fetch("/api/health");
  } catch (err) {
    throw new ApiError(
      `Unable to reach FastAPI backend (/api/health): ${err?.message || "network error"}.`,
      { code: "network_error" }
    );
  }
  if (!response.ok) {
    throw await parseErrorResponse(response);
  }
  return response.json();
}

export async function fetchSamples() {
  let response;
  try {
    response = await fetch("/api/samples");
  } catch (err) {
    throw new ApiError(
      `Unable to load curated samples (/api/samples): ${err?.message || "network error"}.`,
      { code: "network_error" }
    );
  }
  if (!response.ok) {
    throw await parseErrorResponse(response);
  }
  return response.json();
}

export async function runPrediction({ file = null, sampleId = null, model, xai, alpha = 0.45 }) {
  const formData = new FormData();
  if (file) {
    formData.append("file", file);
  } else if (sampleId) {
    formData.append("sample_id", sampleId);
  }
  formData.append("model", model);
  formData.append("xai", xai);
  formData.append("alpha", String(alpha));

  let response;
  try {
    response = await fetch("/api/predict", {
      method: "POST",
      body: formData,
    });
  } catch (err) {
    throw new ApiError(
      `Prediction request failed to reach backend: ${err?.message || "network error"}.`,
      { code: "network_error" }
    );
  }
  if (!response.ok) {
    throw await parseErrorResponse(response);
  }
  return response.json();
}
