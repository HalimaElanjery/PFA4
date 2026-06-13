import React, { useState } from 'react';
import { submitBulkPrediction, submitBulkFile } from '../api/sentimentService';

function BulkUpload({ onUploadSuccess, progressData }) {
  const [activeMode, setActiveMode] = useState('file'); // 'file' or 'paste'
  const [textInput, setTextInput] = useState('');
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files.length > 0) {
      setFile(e.target.files[0]);
      setError(null);
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError(null);
    setLoading(true);

    try {
      let result;
      if (activeMode === 'file') {
        if (!file) {
          setError('Veuillez sélectionner un fichier CSV ou TXT valide.');
          setLoading(false);
          return;
        }
        result = await submitBulkFile(file);
      } else {
        // Parse lines, removing empty ones
        const lines = textInput
          .split('\n')
          .map((line) => line.trim())
          .filter((line) => line.length > 1);

        if (lines.length === 0) {
          setError('Veuillez coller au moins un commentaire valide à analyser.');
          setLoading(false);
          return;
        }
        result = await submitBulkPrediction(lines);
      }
      
      onUploadSuccess(result);
      setTextInput('');
      setFile(null);
    } catch (err) {
      setError(err.message || "L'analyse massive a échoué. Veuillez vérifier le format de votre fichier.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="rounded-3xl border border-slate-200 bg-white p-6 shadow-sm">
      <h2 className="text-xl font-bold text-slate-900">Module d'analyse massive (Bulk)</h2>
      <p className="text-sm text-slate-500 mb-6">
        Importez un fichier contenant des centaines de commentaires ou collez vos données directement.
      </p>

      {/* Tabs */}
      <div className="flex border-b border-slate-200 mb-6">
        <button
          type="button"
          onClick={() => { setActiveMode('file'); setError(null); }}
          className={`pb-3 px-4 text-sm font-semibold transition-all duration-200 ${
            activeMode === 'file'
              ? 'border-b-2 border-slate-900 text-slate-900'
              : 'text-slate-400 hover:text-slate-700'
          }`}
        >
          📂 Fichier (CSV / TXT)
        </button>
        <button
          type="button"
          onClick={() => { setActiveMode('paste'); setError(null); }}
          className={`pb-3 px-4 text-sm font-semibold transition-all duration-200 ${
            activeMode === 'paste'
              ? 'border-b-2 border-slate-900 text-slate-900'
              : 'text-slate-400 hover:text-slate-700'
          }`}
        >
          ✍️ Collage manuel de commentaires
        </button>
      </div>

      <form onSubmit={handleSubmit} className="space-y-6">
        {activeMode === 'file' ? (
          <div className="border-2 border-dashed border-slate-200 rounded-3xl p-8 text-center bg-slate-50 hover:bg-slate-100/40 transition-colors relative">
            <input
              type="file"
              accept=".csv,.txt"
              onChange={handleFileChange}
              className="absolute inset-0 w-full h-full opacity-0 cursor-pointer"
              disabled={loading}
            />
            <div className="space-y-2">
              <span className="text-3xl block">📥</span>
              <p className="text-sm font-bold text-slate-700">
                {file ? file.name : "Cliquez ou glissez-déposez votre fichier ici"}
              </p>
              <p className="text-xs text-slate-400">
                CSV (détection automatique de colonnes de texte) ou TXT (un retour par ligne)
              </p>
            </div>
          </div>
        ) : (
          <div>
            <label className="block text-2xs font-bold text-slate-400 uppercase tracking-wider mb-2" htmlFor="paste-area">
              Saisir plusieurs commentaires (un par ligne)
            </label>
            <textarea
              id="paste-area"
              value={textInput}
              onChange={(e) => setTextInput(e.target.value)}
              placeholder="Exemple :&#10;Produit excellent, je recommande vivement.&#10;Livraison en retard de 3 jours, déçu...&#10;Pas d'avis tranché, la qualité est correcte sans plus."
              rows="6"
              className="w-full rounded-3xl border border-slate-200 bg-slate-50 p-4 text-sm text-slate-950 focus:ring-2 focus:ring-sky-100 focus:border-sky-400 focus:bg-white outline-none transition-all"
              disabled={loading}
            />
          </div>
        )}

        {error && (
          <div className="rounded-2xl bg-rose-50 border border-rose-100 p-4 text-xs font-semibold text-rose-700">
            {error}
          </div>
        )}

        {/* Real-time WebSocket Progress Indicator */}
        {loading && progressData && (
          <div className="space-y-2">
            <div className="flex justify-between text-xs font-bold text-slate-600">
              <span>{progressData.message}</span>
              <span className="text-sky-600">{progressData.progress}%</span>
            </div>
            <div className="w-full bg-slate-100 rounded-full h-2 overflow-hidden">
              <div
                className="bg-slate-900 h-2 rounded-full transition-all duration-300 ease-out"
                style={{ width: `${progressData.progress}%` }}
              ></div>
            </div>
          </div>
        )}

        <button
          type="submit"
          disabled={loading || (activeMode === 'file' ? !file : !textInput.trim())}
          className="w-full inline-flex items-center justify-center rounded-3xl bg-slate-900 py-3 text-sm font-bold text-white transition hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {loading ? 'Analyse en cours...' : 'Lancer l’analyse massive'}
        </button>
      </form>
    </div>
  );
}

export default BulkUpload;
