import React, { useEffect, useState } from 'react';
import PredictionForm from './PredictionForm';
import MetricCard from './MetricCard';
import RealtimeChart from './RealtimeChart';
import StatisticsChart from './StatisticsChart';
import PredictionsList from './PredictionsList';

function SentimentDashboard({
  predictions,
  stats,
  trend,
  onPrediction,
  onRefresh,
  error,
}) {
  const [activeModel, setActiveModel] = useState(null);
  const [modelCounts, setModelCounts] = useState({});

  useEffect(() => {
    let mounted = true;
    import('../api/sentimentService').then((svc) => {
      svc.getModelStatus().then((res) => {
        if (!mounted) return;
        setActiveModel(res.active_model || null);
      }).catch(() => {});
      svc.fetchModelCounts().then((res) => {
        if (!mounted) return;
        setModelCounts(res.models || {});
      }).catch(() => {});
    });
    return () => { mounted = false; };
  }, []);
  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-1">
        <h2 className="text-2xl font-bold text-slate-900">Analyse unitaire & temps réel</h2>
        <p className="text-sm text-slate-500">
          Soumettez un avis de manière individuelle et observez les métriques de sentiment instantanément.
        </p>
      </div>

      {error && (
        <div className="rounded-3xl border border-red-200 bg-red-50 p-4 text-sm font-semibold text-red-700 shadow-sm">
          {error}
        </div>
      )}

      <div className="grid gap-6 xl:grid-cols-[1.35fr_1fr]">
        {/* Left column: input form and trends */}
        <div className="space-y-6">
          <PredictionForm onPrediction={onPrediction} />

          <div className="grid gap-4 sm:grid-cols-3">
            <MetricCard label="Total analysés" value={stats.total || 0} accent="" />
            <MetricCard label="Positifs (Vert)" value={stats.Positive || 0} accent="" />
            <MetricCard label="Négatifs (Rouge)" value={stats.Negative || 0} accent="" />
          </div>

            {activeModel && (
              <div className="mt-4 rounded-2xl border border-slate-100 bg-white p-3 text-sm">
                <h4 className="font-semibold">Modèle actif</h4>
                <div className="text-slate-700">{activeModel}</div>
                <div className="mt-2 text-xs text-slate-500">Utilisations par modèle:</div>
                <div className="flex gap-2 mt-2">
                  {Object.entries(modelCounts).map(([m, c]) => (
                    <div key={m} className="rounded-md bg-slate-50 px-3 py-1 text-xs">
                      <div className="font-semibold">{m}</div>
                      <div className="text-slate-500">{c}</div>
                    </div>
                  ))}
                </div>
              </div>
            )}

          {stats.by_language && (
            <div className="mt-4 rounded-2xl border border-slate-100 bg-slate-50 p-4 text-sm">
              <h4 className="font-semibold mb-2">Répartition par langue</h4>
              <div className="flex flex-wrap gap-2">
                {Object.entries(stats.by_language).map(([lang, counts]) => (
                  <div key={lang} className="rounded-md bg-white px-3 py-2 text-xs shadow-sm">
                    <div className="font-semibold">{lang}</div>
                    <div className="text-slate-500">Tot: {counts.total || 0}</div>
                    <div className="text-slate-500">+{counts.Positive || 0} / -{counts.Negative || 0} / ={counts.Neutral || 0}</div>
                  </div>
                ))}
              </div>
            </div>
          )}

          <RealtimeChart data={trend} />
        </div>

        {/* Right column: charts and history list */}
        <div className="space-y-6">
          <StatisticsChart stats={stats} />
          <PredictionsList predictions={predictions} onRefresh={onRefresh} />
        </div>
      </div>
    </div>
  );
}

export default SentimentDashboard;
