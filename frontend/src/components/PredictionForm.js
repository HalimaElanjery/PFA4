import React, { useState } from 'react';
import { submitPrediction } from '../api/sentimentService';

function PredictionForm({ onPrediction }) {
  const [text, setText] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!text.trim()) {
      setError('Veuillez saisir un texte valide.');
      return;
    }

    setLoading(true);
    setError(null);

    try {
      const data = await submitPrediction(text);
      setResult(data);
      onPrediction(data);
      setText('');
    } catch (err) {
      setError(err.message || 'La prédiction a échoué.');
    } finally {
      setLoading(false);
    }
  };

  const getSentimentColor = (sentiment) => {
    switch (sentiment) {
      case 'Positive':
        return '#10b981';
      case 'Negative':
        return '#ef4444';
      case 'Neutral':
        return '#64748b';
      default:
        return '#0f172a';
    }
  };

  return (
    <div className="rounded-3xl border border-slate-200 bg-white p-8 shadow-sm">
      <h2 className="text-2xl font-semibold text-slate-900">Analyse de sentiment</h2>
      <p className="mt-2 text-slate-500">Entrez un message pour obtenir une prédiction instantanée.</p>

      <form onSubmit={handleSubmit} className="mt-6 space-y-4">
        <div>
          <label className="mb-2 block text-sm font-semibold text-slate-700" htmlFor="text">
            Texte à analyser
          </label>
          <textarea
            id="text"
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Saisissez votre texte ici..."
            rows="5"
            className="w-full rounded-3xl border border-slate-200 bg-slate-50 p-4 text-slate-900 shadow-sm focus:border-sky-400 focus:ring-2 focus:ring-sky-100"
            disabled={loading}
          />
        </div>

        <button
          type="submit"
          disabled={loading || !text.trim()}
          className="inline-flex items-center justify-center rounded-3xl bg-slate-900 px-6 py-3 text-sm font-semibold text-white transition hover:bg-slate-700 disabled:cursor-not-allowed disabled:opacity-60"
        >
          {loading ? 'Analyse en cours...' : 'Lancer l’analyse'}
        </button>
      </form>

      {error && <div className="mt-5 rounded-3xl bg-red-50 p-4 text-sm text-red-700">{error}</div>}

      {result && (
        <div className="mt-6 rounded-3xl border border-slate-200 bg-slate-50 p-5">
          <h3 className="text-lg font-semibold text-slate-900">Résultat</h3>
          <div className="mt-4 flex flex-wrap items-center gap-3">
            <span className="rounded-full px-4 py-2 font-semibold text-white" style={{ backgroundColor: getSentimentColor(result.sentiment) }}>
              {result.sentiment}
            </span>
            <span className="text-sm text-slate-500">{new Date(result.timestamp).toLocaleString()}</span>
          </div>
        </div>
      )}
    </div>
  );
}

export default PredictionForm;
