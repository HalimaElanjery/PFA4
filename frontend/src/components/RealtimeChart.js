import React from 'react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  CartesianGrid,
  XAxis,
  Tooltip,
  Legend,
} from 'recharts';

function RealtimeChart({ data }) {
  return (
    <div className="rounded-3xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="mb-4 flex items-center justify-between">
        <div>
          <h3 className="text-lg font-semibold text-slate-900">Évolution des sentiments</h3>
          <p className="text-sm text-slate-500">Dernières 7 journées</p>
        </div>
      </div>
      <div className="h-80">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 10, right: 20, left: 0, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
            <XAxis dataKey="date" tick={{ fill: '#475569' }} />
            <Tooltip />
            <Legend />
            <Line type="monotone" dataKey="Positive" stroke="#10b981" strokeWidth={3} />
            <Line type="monotone" dataKey="Neutral" stroke="#64748b" strokeWidth={3} />
            <Line type="monotone" dataKey="Negative" stroke="#ef4444" strokeWidth={3} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

export default RealtimeChart;
