import React, { useState, useEffect } from 'react';
import { fetchLatestBulk } from '../api/sentimentService';
import TopicChart from '../components/TopicChart';
import WordCloud from '../components/WordCloud';
import InsightsPanel from '../components/InsightsPanel';
import ModelComparison from '../components/ModelComparison';
import MetricCard from '../components/MetricCard';

function Analytics() {
  const [latestBulk, setLatestBulk] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    async function loadLatestBulkData() {
      try {
        const data = await fetchLatestBulk();
        if (data && data.bulk_id) {
          setLatestBulk(data);
        }
      } catch (err) {
        console.error('Error loading latest bulk analysis:', err);
        setError('Impossible de récupérer l’état des analyses massives.');
      } finally {
        setLoading(false);
      }
    }
    loadLatestBulkData();
  }, []);

  return (
    <div className="space-y-8">
      {/* Title section */}
      <div className="flex flex-col gap-1">
        <h2 className="text-2xl font-bold text-slate-900">Tableau de bord décisionnel (BI)</h2>
        <p className="text-sm text-slate-500">
          Visualisation transversale des thématiques, mots-clés prépondérants et comparaison des performances modèles.
        </p>
      </div>

      {/* Latest Bulk Statistics */}
      {latestBulk ? (
        <div className="space-y-6">
          <div className="rounded-3xl border border-slate-200 bg-white p-6 shadow-sm">
            <h3 className="text-lg font-bold text-slate-900 mb-4">Dernière session d'analyse massive</h3>
            <div className="grid gap-4 sm:grid-cols-4">
              <MetricCard label="Volume de commentaires" value={latestBulk.total_comments} accent="" />
              <div className="bg-emerald-50 border border-emerald-100 p-4 rounded-3xl text-emerald-800 flex flex-col justify-center">
                <span className="text-2xs font-bold uppercase tracking-wider block text-emerald-600">Positifs</span>
                <span className="text-2xl font-extrabold mt-1">{latestBulk.sentiment_stats.Positive}</span>
              </div>
              <div className="bg-slate-50 border border-slate-200 p-4 rounded-3xl text-slate-700 flex flex-col justify-center">
                <span className="text-2xs font-bold uppercase tracking-wider block text-slate-500">Neutres</span>
                <span className="text-2xl font-extrabold mt-1">{latestBulk.sentiment_stats.Neutral}</span>
              </div>
              <div className="bg-rose-50 border border-rose-100 p-4 rounded-3xl text-rose-800 flex flex-col justify-center">
                <span className="text-2xs font-bold uppercase tracking-wider block text-rose-600">Négatifs</span>
                <span className="text-2xl font-extrabold mt-1">{latestBulk.sentiment_stats.Negative}</span>
              </div>
            </div>
          </div>

          <div className="grid gap-6 lg:grid-cols-[1.25fr_1fr]">
            <TopicChart topics={latestBulk.topics} />
            <InsightsPanel insights={latestBulk.insights} />
          </div>

          <div className="grid gap-6 md:grid-cols-2">
            <WordCloud words={latestBulk.word_cloud?.positive} type="positive" />
            <WordCloud words={latestBulk.word_cloud?.negative} type="negative" />
          </div>
        </div>
      ) : (
        <div className="rounded-3xl border border-dashed border-slate-200 bg-white p-12 text-center text-slate-400 shadow-sm">
          <span className="text-4xl block mb-3">📂</span>
          <h3 className="text-md font-bold text-slate-700">Aucun historique d'import massif disponible</h3>
          <p className="text-xs text-slate-400 mt-2">
            Visitez la section "Analyse Massive" pour charger vos fichiers CSV ou TXT.
          </p>
        </div>
      )}

      {/* Model Performance Comparison Section */}
      <ModelComparison />
    </div>
  );
}

export default Analytics;
