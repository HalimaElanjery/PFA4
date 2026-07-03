const API_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';

export async function fetchPredictions(limit = 20, offset = 0) {
  const response = await fetch(`${API_URL}/predictions?limit=${limit}&offset=${offset}`);
  if (!response.ok) {
    throw new Error('Unable to load predictions');
  }
  return response.json();
}

export async function fetchStats() {
  const response = await fetch(`${API_URL}/stats`);
  if (!response.ok) {
    throw new Error('Unable to load stats');
  }
  return response.json();
}

export async function fetchTrend(days = 7) {
  const response = await fetch(`${API_URL}/stats/trend?days=${days}`);
  if (!response.ok) {
    throw new Error('Unable to load trend data');
  }
  return response.json();
}

export async function submitPrediction(text) {
  // Debug logs to help trace 400 errors when sending emojis
  const payload = { text };
  console.log('submitPrediction -> API_URL', API_URL);
  console.log('submitPrediction -> payload', payload);

  const response = await fetch(`${API_URL}/predict`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    // Try to log full response body for easier debugging
    const text = await response.text().catch(() => null);
    console.error('submitPrediction -> non-ok response', response.status, text);
    const error = text ? (() => {
      try { return JSON.parse(text); } catch { return { detail: text }; }
    })() : null;
    throw new Error(error?.detail || 'Prediction failed');
  }
  return response.json();
}

export async function submitBulkPrediction(texts) {
  const response = await fetch(`${API_URL}/bulk-predict`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ texts }),
  });
  if (!response.ok) {
    const error = await response.json().catch(() => null);
    throw new Error(error?.detail || 'Bulk prediction failed');
  }
  return response.json();
}

export async function submitBulkFile(file) {
  const formData = new FormData();
  formData.append('file', file);

  const response = await fetch(`${API_URL}/bulk-predict/file`, {
    method: 'POST',
    body: formData,
  });
  if (!response.ok) {
    const error = await response.json().catch(() => null);
    throw new Error(error?.detail || 'File processing failed');
  }
  return response.json();
}

export async function fetchModelComparison() {
  const response = await fetch(`${API_URL}/evaluation/compare`);
  if (!response.ok) {
    throw new Error('Unable to load model comparison');
  }
  return response.json();
}

export async function setActiveModel(model) {
  const response = await fetch(`${API_URL}/model/select`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model }),
  });
  if (!response.ok) {
    const err = await response.json().catch(() => null);
    throw new Error(err?.detail || 'Failed to set model');
  }
  return response.json();
}

export async function getModelStatus() {
  const response = await fetch(`${API_URL}/model/status`);
  if (!response.ok) {
    throw new Error('Unable to load model status');
  }
  return response.json();
}

export async function fetchModelCounts() {
  const response = await fetch(`${API_URL}/stats/models`);
  if (!response.ok) {
    throw new Error('Unable to load model counts');
  }
  return response.json();
}

export async function fetchLatestBulk() {
  const response = await fetch(`${API_URL}/analytics/latest-bulk`);
  if (!response.ok) {
    throw new Error('Unable to load latest bulk analytics');
  }
  return response.json();
}

export async function fetchAllBulks(limit = 10) {
  const response = await fetch(`${API_URL}/analytics/all-bulks?limit=${limit}`);
  if (!response.ok) {
    throw new Error('Unable to load all bulks history');
  }
  return response.json();
}
