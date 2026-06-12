import React from 'react';
import { ResponsiveContainer, BarChart, Bar, XAxis, Tooltip, CartesianGrid, Legend } from 'recharts';

function StatisticsChart({ stats }) {
  const chartData = [
    { name: 'Positive', value: stats.Positive || 0 },
    { name: 'Neutral', value: stats.Neutral || 0 },
    { name: 'Negative', value: stats.Negative || 0 },
  ];

  return (
    <div className="rounded-3xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="mb-5 flex items-center justify-between">
        <div>
          <h3 className="text-lg font-semibold text-slate-900">Distribution des sentiments</h3>
          <p className="text-sm text-slate-500">Répartition en barres des prédictions.</p>
        </div>
        <div className="rounded-full bg-slate-100 px-4 py-2 text-sm text-slate-600">Total: {stats.total || 0}</div>
      </div>
      <div className="h-80">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={chartData} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
            <XAxis dataKey="name" tick={{ fill: '#475569' }} />
            <Tooltip />
            <Legend />
            <Bar dataKey="value" fill="#2563eb" radius={[10, 10, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

export default StatisticsChart;
