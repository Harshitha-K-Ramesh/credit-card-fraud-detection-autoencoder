const API_BASE = "/api";

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, options);
  const contentType = response.headers.get("content-type") || "";
  const data = contentType.includes("application/json")
    ? await response.json()
    : await response.text();

  if (!response.ok) {
    const message =
      typeof data === "object" && data?.detail
        ? data.detail
        : `Request failed (${response.status})`;
    throw new Error(message);
  }
  return data;
}

export const api = {
  getHealth: () => request("/health"),
  getOverview: () => request("/overview"),
  getDataset: () => request("/dataset"),
  getExperiments: () => request("/experiments"),
  getTraining: () => request("/training"),
  getEvaluation: () => request("/evaluation"),
  getSamples: () => request("/samples"),
  predictTransactions: (transactions, includeTrace = true, customThreshold = null) =>
    request("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        transactions,
        include_trace: includeTrace,
        custom_threshold: customThreshold,
      }),
    }),
  predictCsv: (file, maxRows = 2000, customThreshold = null) => {
    const formData = new FormData();
    formData.append("file", file);
    const params = new URLSearchParams({ max_rows: String(maxRows) });
    if (customThreshold !== null && customThreshold !== undefined) {
      params.set("custom_threshold", String(customThreshold));
    }
    return request(`/predict-csv?${params.toString()}`, {
      method: "POST",
      body: formData,
    });
  },
};
