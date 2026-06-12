export function getPredictionKey(prediction) {
  if (prediction.id) {
    return prediction.id;
  }
  return `${prediction.timestamp}-${prediction.text}-${prediction.sentiment_value}`;
}

export function upsertPredictions(current, incoming, limit = 20) {
  const key = getPredictionKey(incoming);
  const filtered = current.filter((item) => getPredictionKey(item) !== key);
  return [incoming, ...filtered].slice(0, limit);
}
