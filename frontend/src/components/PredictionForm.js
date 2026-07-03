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
        return '#10b981'; // Green
      case 'Negative':
        return '#ef4444'; // Red
      case 'Neutral':
        return '#64748b';  // Slate
      default:
        return '#0f172a';
    }
  };

  return (
    <div className="rounded-3xl border border-slate-200 bg-white p-8 shadow-sm">
      <h2 className="text-2xl font-bold text-slate-900">Analyse de sentiment unitaire</h2>
      <p className="mt-2 text-sm text-slate-500">Entrez un texte ou un avis client pour obtenir une prédiction instantanée avec explication.</p>

      <form onSubmit={handleSubmit} className="mt-6 space-y-4">
        <div>
          <label className="mb-2 block text-xs font-bold text-slate-400 uppercase tracking-wider" htmlFor="text">
            Texte à analyser
          </label>
          <textarea
            id="text"
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Saisissez votre texte ici (ex. Le service est parfait mais la livraison a du retard...)"
            rows="4"
            className="w-full rounded-3xl border border-slate-200 bg-slate-50 p-4 text-slate-950 shadow-sm focus:border-sky-400 focus:ring-2 focus:ring-sky-100 outline-none transition-all focus:bg-white"
            disabled={loading}
          />
        </div>

        <button
          type="submit"
          disabled={loading || !text.trim()}
          className="inline-flex items-center justify-center rounded-3xl bg-slate-900 px-6 py-3 text-sm font-bold text-white transition hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {loading ? 'Analyse en cours...' : 'Lancer l’analyse'}
        </button>
      </form>

      {error && <div className="mt-5 rounded-2xl bg-red-50 p-4 text-sm font-semibold text-red-700">{error}</div>}

      {result && (
        <div className="mt-6 rounded-3xl border border-slate-200 bg-slate-50 p-5 shadow-xs">
          <h3 className="text-md font-bold text-slate-900">Résultat de l'analyse</h3>
          <div className="mt-4 flex flex-wrap items-center gap-3">
            <span
              className="rounded-full px-4 py-1.5 text-sm font-bold text-white shadow-sm"
              style={{ backgroundColor: getSentimentColor(result.sentiment) }}
            >
              {result.sentiment === 'Positive' ? 'Positif' : result.sentiment === 'Negative' ? 'Négatif' : 'Neutre'}
            </span>
            <span className="text-xs font-medium text-slate-500">{new Date(result.timestamp).toLocaleString()}</span>
            {result.language && (
              <span className="ml-2 rounded-md bg-slate-100 px-2 py-1 text-xs font-medium text-slate-700">{formatLanguage(result.language)}</span>
            )}
          </div>

          {/* Explainable AI (XAI) block */}
          {result.explanations && result.explanations.length > 0 && (
            <div className="mt-5 pt-4 border-t border-slate-200">
              <h4 className="text-2xs font-bold text-slate-400 uppercase tracking-wider mb-3">
                Mots-clés influents détectés (XAI)
              </h4>
              <div className="space-y-2.5">
                {result.explanations.map((exp, idx) => (
                  <div key={`${exp.word}-${idx}`} className="flex items-center gap-3">
                    <span className="text-xs font-bold text-slate-700 w-24 truncate">{exp.word}</span>
                    <div className="flex-1 bg-slate-200/70 h-2 rounded-full overflow-hidden">
                      <div
                        className="h-2 rounded-full transition-all duration-550"
                        style={{
                          width: `${exp.influence}%`,
                          backgroundColor: getSentimentColor(result.sentiment),
                        }}
                      ></div>
                    </div>
                    <span className="text-2xs font-bold text-slate-500 w-12 text-right">
                      +{exp.influence}%
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function formatLanguage(lang) {
  if (!lang) return 'und';
  const map = { en: 'English', fr: 'Français', ar: 'Arabic', darija: 'Darija', es: 'Español', de: 'Deutsch', it: 'Italiano', pt: 'Português', tr: 'Türkçe' };
  return map[lang] || lang;
}

export default PredictionForm;
