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
  const response = await fetch(`${API_URL}/predict`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ text }),
  });
  if (!response.ok) {
    const error = await response.json().catch(() => null);
    throw new Error(error?.detail || 'Prediction failed');
  }
  return response.json();
}
