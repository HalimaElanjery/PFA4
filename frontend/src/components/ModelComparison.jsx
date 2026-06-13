import React, { useEffect, useState } from 'react';
import { fetchModelComparison } from '../api/sentimentService';

function ModelComparison() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    async function loadMetrics() {
      try {
        const res = await fetchModelComparison();
        setData(res);
      } catch (err) {
        setError(err.message || 'Impossible de charger la comparaison de modèles.');
      } finally {
        setLoading(false);
      }
    }
    loadMetrics();
  }, []);

  if (loading) {
    return (
      <div className="rounded-3xl border border-slate-200 bg-white p-8 text-center text-slate-500 shadow-sm animate-pulse">
        Évaluation comparative des modèles en cours (FastAPI & HuggingFace)...
      </div>
    );
  }

  if (error) {
    return (
      <div className="rounded-3xl border border-red-200 bg-red-50 p-6 text-center text-red-700 shadow-sm">
        {error}
      </div>
    );
  }

  if (!data) return null;

  const renderConfusionMatrix = (matrix, classes, isDark = false) => {
    return (
      <div className="overflow-x-auto mt-4 rounded-2xl border border-slate-100">
        <table className="w-full text-center border-collapse">
          <thead>
            <tr className={isDark ? 'bg-slate-800/50' : 'bg-slate-50'}>
              <th className={`p-2.5 text-xs font-semibold uppercase tracking-wider border-b border-slate-200 ${isDark ? 'text-slate-400' : 'text-slate-500'}`}>
                Réel \ Prédit
              </th>
              {classes.map(c => (
                <th key={c} className={`p-2.5 text-xs font-semibold uppercase tracking-wider border-b border-slate-200 ${isDark ? 'text-slate-300' : 'text-slate-600'}`}>
                  {c}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, rIdx) => (
              <tr key={rIdx}>
                <td className={`p-2.5 text-xs font-bold border-b border-slate-100 text-left pl-4 ${isDark ? 'text-slate-300 bg-slate-800/30' : 'text-slate-700 bg-slate-50'}`}>
                  {classes[rIdx]}
                </td>
                {row.map((val, cIdx) => {
                  const isCorrect = rIdx === cIdx;
                  const rowSum = row.reduce((a, b) => a + b, 0) || 1;
                  const ratio = val / rowSum;
                  
                  let cellBg = '';
                  let textStyle = '';
                  
                  if (isCorrect) {
                    // Correct predictions: shades of green
                    cellBg = isDark 
                      ? `rgba(16, 185, 129, ${0.1 + ratio * 0.75})`
                      : `rgba(16, 185, 129, ${0.05 + ratio * 0.7})`;
                    textStyle = isDark ? 'text-emerald-300 font-bold' : 'text-emerald-800 font-bold';
                  } else {
                    // Errors: shades of red
                    cellBg = isDark 
                      ? `rgba(244, 63, 94, ${0.02 + ratio * 0.4})`
                      : `rgba(239, 68, 68, ${0.01 + ratio * 0.35})`;
                    textStyle = isDark ? 'text-rose-400' : 'text-rose-700';
                  }

                  return (
                    <td
                      key={cIdx}
                      className={`p-3 text-sm border-b border-r border-slate-100/10 ${textStyle}`}
                      style={{ backgroundColor: cellBg }}
                      title={`Réel: ${classes[rIdx]} -> Prédit: ${classes[cIdx]} (${val} fois)`}
                    >
                      {val}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  };

  return (
    <div className="rounded-3xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="mb-6">
        <h2 className="text-xl font-bold text-slate-900">Comparaison de performances des modèles</h2>
        <p className="text-sm text-slate-500">
          Évaluation quantitative du classificateur actuel TF-IDF par rapport à un modèle profond CamemBERT/BERT.
        </p>
      </div>

      <div className="grid gap-6 xl:grid-cols-2">
        {/* TF-IDF + Logistic Regression/SVC */}
        <div className="p-6 rounded-3xl bg-slate-50 border border-slate-100 flex flex-col justify-between">
          <div>
            <div className="flex justify-between items-center mb-4">
              <h3 className="font-bold text-slate-800">TF-IDF + Machine Learning (Actuel)</h3>
              <span className="rounded-full bg-slate-200/80 px-3 py-1 text-2xs font-semibold text-slate-700">Léger & Ultra-Rapide</span>
            </div>
            
            <div className="grid grid-cols-2 gap-4 mb-6">
              <div className="bg-white p-3.5 rounded-2xl border border-slate-100 shadow-2xs">
                <span className="text-2xs text-slate-400 font-semibold block uppercase">Accuracy</span>
                <span className="text-xl font-bold text-slate-700">{(data.tfidf_model.accuracy * 100).toFixed(1)}%</span>
              </div>
              <div className="bg-white p-3.5 rounded-2xl border border-slate-100 shadow-2xs">
                <span className="text-2xs text-slate-400 font-semibold block uppercase">F1-Score</span>
                <span className="text-xl font-bold text-slate-700">{(data.tfidf_model.f1_score * 100).toFixed(1)}%</span>
              </div>
              <div className="bg-white p-3.5 rounded-2xl border border-slate-100 shadow-2xs">
                <span className="text-2xs text-slate-400 font-semibold block uppercase">Précision</span>
                <span className="text-xl font-bold text-slate-700">{(data.tfidf_model.precision * 100).toFixed(1)}%</span>
              </div>
              <div className="bg-white p-3.5 rounded-2xl border border-slate-100 shadow-2xs">
                <span className="text-2xs text-slate-400 font-semibold block uppercase">Rappel</span>
                <span className="text-xl font-bold text-slate-700">{(data.tfidf_model.recall * 100).toFixed(1)}%</span>
              </div>
            </div>
          </div>
          
          <div>
            <h4 className="text-2xs font-bold text-slate-500 uppercase tracking-wider mb-2">Matrice de confusion (TF-IDF)</h4>
            {renderConfusionMatrix(data.tfidf_model.confusion_matrix, data.classes, false)}
          </div>
        </div>

        {/* BERT Model */}
        <div className="p-6 rounded-3xl bg-slate-900 text-white border border-slate-800 flex flex-col justify-between">
          <div>
            <div className="flex justify-between items-center mb-4">
              <h3 className="font-bold text-sky-400">Transformers BERT (CamemBERT)</h3>
              <span className="rounded-full bg-sky-500/20 px-3 py-1 text-2xs font-semibold text-sky-300">Deep Learning / Contextuel</span>
            </div>
            
            <div className="grid grid-cols-2 gap-4 mb-6 text-slate-900">
              <div className="bg-slate-850 p-3.5 rounded-2xl border border-slate-800 shadow-2xs text-white">
                <span className="text-2xs text-slate-400 font-semibold block uppercase">Accuracy</span>
                <span className="text-xl font-bold text-slate-100">{(data.bert_model.accuracy * 100).toFixed(1)}%</span>
              </div>
              <div className="bg-slate-850 p-3.5 rounded-2xl border border-slate-800 shadow-2xs text-white">
                <span className="text-2xs text-slate-400 font-semibold block uppercase">F1-Score</span>
                <span className="text-xl font-bold text-emerald-400">{(data.bert_model.f1_score * 100).toFixed(1)}%</span>
              </div>
              <div className="bg-slate-850 p-3.5 rounded-2xl border border-slate-800 shadow-2xs text-white">
                <span className="text-2xs text-slate-400 font-semibold block uppercase">Précision</span>
                <span className="text-xl font-bold text-slate-100">{(data.bert_model.precision * 100).toFixed(1)}%</span>
              </div>
              <div className="bg-slate-850 p-3.5 rounded-2xl border border-slate-800 shadow-2xs text-white">
                <span className="text-2xs text-slate-400 font-semibold block uppercase">Rappel</span>
                <span className="text-xl font-bold text-slate-100">{(data.bert_model.recall * 100).toFixed(1)}%</span>
              </div>
            </div>
          </div>

          <div>
            <h4 className="text-2xs font-bold text-slate-400 uppercase tracking-wider mb-2">Matrice de confusion (BERT)</h4>
            {renderConfusionMatrix(data.bert_model.confusion_matrix, data.classes, true)}
          </div>
        </div>
      </div>
    </div>
  );
}

export default ModelComparison;
