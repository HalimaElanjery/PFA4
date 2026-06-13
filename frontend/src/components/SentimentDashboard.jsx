import React from 'react';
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
