import React from 'react';
import { getPredictionKey } from '../utils/predictions';

function PredictionsList({ predictions, onRefresh }) {
  return (
    <div className="rounded-3xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="mb-6 flex items-center justify-between gap-4">
        <div>
          <h2 className="text-xl font-semibold text-slate-900">Historique des prédictions</h2>
          <p className="text-sm text-slate-500">Les dernières entrées en temps réel.</p>
        </div>
        <button
          onClick={onRefresh}
          className="rounded-3xl border border-slate-200 bg-slate-50 px-4 py-2 text-sm font-semibold text-slate-700 transition hover:bg-slate-100"
        >
          🔄 Rafraîchir
        </button>
      </div>

      {predictions.length === 0 ? (
        <div className="rounded-3xl border border-dashed border-slate-200 bg-slate-50 p-8 text-center text-slate-500">
          Aucune prédiction disponible pour le moment.
        </div>
      ) : (
        <div className="space-y-4">
          {predictions.map((prediction) => (
            <div
              key={getPredictionKey(prediction)}
              className="rounded-3xl border border-slate-200 bg-slate-50 p-5 shadow-sm transition hover:-translate-y-0.5 hover:shadow-md"
            >
              <div className="flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
                <div>
                  <p className="text-slate-900">"{prediction.text}"</p>
                  <p className="mt-2 text-sm text-slate-500">{new Date(prediction.timestamp).toLocaleString()}</p>
                    {prediction.emojis_detected && prediction.emojis_detected.length > 0 && (
                      <p className="mt-2 text-sm">Emojis: {prediction.emojis_detected.join(' ')}</p>
                    )}
                    {prediction.emoji_keywords && prediction.emoji_keywords.length > 0 && (
                      <p className="mt-1 text-xs text-slate-500">Keywords: {prediction.emoji_keywords.join(', ')}</p>
                    )}
                </div>
                <div className="flex items-center gap-3">
                  <span className="rounded-full px-3 py-1 text-xs font-semibold text-slate-700 bg-slate-100">{formatLanguage(prediction.language)}</span>
                  <span className="rounded-full px-4 py-2 text-sm font-semibold text-white" style={{ backgroundColor: getColorHex(prediction.sentiment) }}>
                    {prediction.sentiment}
                  </span>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function formatLanguage(lang) {
  if (!lang) return 'und';
  const map = {
    en: 'English',
    fr: 'Français',
    ar: 'Arabic',
    darija: 'Darija',
    es: 'Español',
    de: 'Deutsch',
    it: 'Italiano',
    pt: 'Português',
    tr: 'Türkçe',
  };
  return map[lang] || lang;
}

function getColorHex(sentiment) {
  switch (sentiment) {
    case 'Positive':
      return '#10b981';
    case 'Negative':
      return '#ef4444';
    case 'Neutral':
      return '#64748b';
    default:
      return '#3b82f6';
  }
}

export default PredictionsList;
