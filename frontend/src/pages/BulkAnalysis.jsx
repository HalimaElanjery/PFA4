import React, { useState, useEffect } from 'react';
import BulkUpload from '../components/BulkUpload';
import MetricCard from '../components/MetricCard';
import TopicChart from '../components/TopicChart';
import WordCloud from '../components/WordCloud';
import InsightsPanel from '../components/InsightsPanel';

function BulkAnalysis({ wsProgress, onRefreshGlobalStats }) {
  const [bulkResult, setBulkResult] = useState(null);

  // Sync results when the websocket informs us of final completion
  useEffect(() => {
    if (wsProgress && wsProgress.status === 'completed' && wsProgress.results) {
      setBulkResult(wsProgress.results);
      if (onRefreshGlobalStats) {
        onRefreshGlobalStats();
      }
    }
  }, [wsProgress, onRefreshGlobalStats]);

  const handleUploadSuccess = (result) => {
    setBulkResult(result);
    if (onRefreshGlobalStats) {
      onRefreshGlobalStats();
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-1">
        <h2 className="text-2xl font-bold text-slate-900">Analyse massive de commentaires (Bulk)</h2>
        <p className="text-sm text-slate-500">
          Traitez instantanément des centaines d'avis clients ou de commentaires de réseaux sociaux en un seul clic.
        </p>
      </div>

      <div className="grid gap-6 lg:grid-cols-[1fr_2fr]">
        {/* Left side: Upload card */}
        <div className="space-y-6">
          <BulkUpload
            onUploadSuccess={handleUploadSuccess}
            progressData={wsProgress}
          />

          {bulkResult && (
            <div className="rounded-3xl border border-slate-200 bg-white p-6 shadow-sm">
              <h4 className="text-sm font-bold text-slate-900 mb-3">Récapitulatif des données importées</h4>
              <ul className="space-y-2 text-xs text-slate-600 font-medium">
                <li className="flex justify-between py-1.5 border-b border-slate-100">
                  <span>Identifiant du lot :</span>
                  <span className="font-bold text-slate-800">{bulkResult.bulk_id.substring(0, 8)}...</span>
                </li>
                <li className="flex justify-between py-1.5 border-b border-slate-100">
                  <span>Date d'analyse :</span>
                  <span className="font-bold text-slate-800">{new Date(bulkResult.timestamp).toLocaleString()}</span>
                </li>
                <li className="flex justify-between py-1.5">
                  <span>Statut de persistance :</span>
                  <span className="text-emerald-600 font-bold">Sauvegardé (MongoDB)</span>
                </li>
              </ul>
            </div>
          )}
        </div>

        {/* Right side: Analytics result panel */}
        <div className="space-y-6">
          {!bulkResult ? (
            <div className="rounded-3xl border border-dashed border-slate-200 bg-white p-16 text-center text-slate-400 shadow-sm flex flex-col items-center justify-center min-h-[400px]">
              <span className="text-5xl mb-4 animate-bounce">📊</span>
              <h3 className="text-lg font-bold text-slate-700">En attente d'importation</h3>
              <p className="text-sm text-slate-400 mt-2 max-w-md leading-relaxed">
                Utilisez le volet de gauche pour charger des données de réseaux sociaux. Les graphiques interactifs,
                le topic modeling et les insights automatiques s'afficheront instantanément.
              </p>
            </div>
          ) : (
            <div className="space-y-6">
              {/* KPIs summary */}
              <div className="rounded-3xl border border-slate-200 bg-white p-6 shadow-sm">
                <div className="flex justify-between items-center mb-6">
                  <h3 className="text-lg font-bold text-slate-950">Statistiques globales du lot</h3>
                  <span className="text-xs font-semibold bg-emerald-50 text-emerald-700 border border-emerald-100 rounded-full px-3 py-1">
                    Traitement complété
                  </span>
                </div>

                <div className="grid gap-4 sm:grid-cols-4">
                  <MetricCard label="Total commentaires" value={bulkResult.total_comments} accent="" />
                  <div className="bg-emerald-50/70 border border-emerald-100 p-4 rounded-3xl text-emerald-800 flex flex-col justify-center">
                    <span className="text-2xs font-bold uppercase tracking-wider block text-emerald-600">Avis positifs</span>
                    <span className="text-2xl font-extrabold mt-1">{bulkResult.sentiment_stats.Positive}</span>
                  </div>
                  <div className="bg-slate-50 border border-slate-200 p-4 rounded-3xl text-slate-700 flex flex-col justify-center">
                    <span className="text-2xs font-bold uppercase tracking-wider block text-slate-500">Avis neutres</span>
                    <span className="text-2xl font-extrabold mt-1">{bulkResult.sentiment_stats.Neutral}</span>
                  </div>
                  <div className="bg-rose-50/70 border border-rose-100 p-4 rounded-3xl text-rose-800 flex flex-col justify-center">
                    <span className="text-2xs font-bold uppercase tracking-wider block text-rose-600">Avis négatifs</span>
                    <span className="text-2xl font-extrabold mt-1">{bulkResult.sentiment_stats.Negative}</span>
                  </div>
                </div>
              </div>

              {/* Topic modeling chart */}
              <TopicChart topics={bulkResult.topics} />

              {/* Word Clouds side by side */}
              <div className="grid gap-6 md:grid-cols-2">
                <WordCloud words={bulkResult.word_cloud?.positive} type="positive" />
                <WordCloud words={bulkResult.word_cloud?.negative} type="negative" />
              </div>

              {/* Insights Panel */}
              <InsightsPanel insights={bulkResult.insights} />
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export default BulkAnalysis;
