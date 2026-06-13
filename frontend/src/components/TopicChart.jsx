import React from 'react';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell } from 'recharts';

function TopicChart({ topics }) {
  if (!topics || topics.length === 0) {
    return (
      <div className="rounded-3xl border border-dashed border-slate-200 bg-slate-50 p-8 text-center text-slate-500">
        Aucune donnée thématique disponible pour le moment.
      </div>
    );
  }

  // Helper to color topics by their dominant sentiment
  const getSentimentColor = (sentiment) => {
    switch (sentiment) {
      case 'Positive': return '#10b981'; // Emerald
      case 'Negative': return '#ef4444'; // Rose
      case 'Neutral': return '#64748b';  // Slate
      default: return '#3b82f6';         // Blue
    }
  };

  return (
    <div className="rounded-3xl border border-slate-200 bg-white p-6 shadow-sm">
      <h3 className="text-lg font-semibold text-slate-900">Distribution thématique (LDA)</h3>
      <p className="text-sm text-slate-500 mb-6">Thématiques détectées et sentiment prépondérant.</p>

      <div className="h-64 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart
            data={topics}
            layout="vertical"
            margin={{ top: 5, right: 30, left: 10, bottom: 5 }}
          >
            <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#f1f5f9" />
            <XAxis type="number" stroke="#94a3b8" fontSize={11} tickLine={false} />
            <YAxis
              dataKey="label"
              type="category"
              stroke="#475569"
              fontSize={10}
              width={140}
              tickLine={false}
              tickFormatter={(value) => {
                // Shorten labels like "Sujet 1: livraison, retard" to "Sujet 1: livr..." or similar
                if (value.length > 25) {
                  return value.substring(0, 22) + '...';
                }
                return value;
              }}
            />
            <Tooltip
              contentStyle={{ backgroundColor: '#0f172a', borderRadius: '16px', border: 'none', color: '#fff' }}
              labelStyle={{ fontWeight: 'bold', color: '#38bdf8' }}
              formatter={(value, name, props) => [
                `${value} commentaires (${props.payload.percentage}%)`,
                `Sentiment dominant : ${props.payload.dominant_sentiment}`
              ]}
            />
            <Bar dataKey="count" radius={[0, 8, 8, 0]} barSize={18}>
              {topics.map((entry, index) => (
                <Cell key={`cell-${index}`} fill={getSentimentColor(entry.dominant_sentiment)} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      <div className="mt-4 flex flex-wrap gap-4 justify-center text-xs font-medium text-slate-600">
        <div className="flex items-center gap-1.5">
          <span className="h-3 w-3 rounded-full bg-[#10b981]"></span>
          <span>Sujet Positif</span>
        </div>
        <div className="flex items-center gap-1.5">
          <span className="h-3 w-3 rounded-full bg-[#64748b]"></span>
          <span>Sujet Neutre</span>
        </div>
        <div className="flex items-center gap-1.5">
          <span className="h-3 w-3 rounded-full bg-[#ef4444]"></span>
          <span>Sujet Négatif</span>
        </div>
      </div>
    </div>
  );
}

export default TopicChart;
