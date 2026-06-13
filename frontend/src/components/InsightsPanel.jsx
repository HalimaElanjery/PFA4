import React from 'react';

function InsightsPanel({ insights }) {
  if (!insights || insights.length === 0) {
    return (
      <div className="rounded-3xl border border-dashed border-slate-200 bg-slate-50 p-8 text-center text-slate-500">
        Aucun insight disponible. Veuillez d'abord charger ou lancer une analyse massive de données.
      </div>
    );
  }

  // Parse insight context to assign meaningful icons
  const getInsightIcon = (text) => {
    const lower = text.toLowerCase();
    if (lower.includes('satisfaction') || lower.includes('positif') || lower.includes('forts')) {
      return '✅';
    }
    if (lower.includes('alerte') || lower.includes('insatisfaction') || lower.includes('frustration') || lower.includes('plaintes')) {
      return '⚠️';
    }
    if (lower.includes('recommandation') || lower.includes('stratégique')) {
      return '💡';
    }
    return '📊';
  };

  return (
    <div className="rounded-3xl border border-slate-200 bg-white p-6 shadow-sm h-full">
      <h3 className="text-lg font-semibold text-slate-900">Insights automatiques & BI</h3>
      <p className="text-sm text-slate-500 mb-6">Analyses décisionnelles extraites automatiquement de l'ensemble de données.</p>

      <div className="space-y-4">
        {insights.map((insight, idx) => {
          const isWarning = insight.toLowerCase().includes('alerte') || insight.toLowerCase().includes('insatisfaction');
          const isReco = insight.toLowerCase().includes('recommandation');
          
          let cardBg = 'bg-slate-50 border-slate-100';
          if (isWarning) cardBg = 'bg-red-50 border-red-100 text-red-950';
          if (isReco) cardBg = 'bg-sky-50 border-sky-100 text-sky-950';

          return (
            <div
              key={`insight-${idx}`}
              className={`flex gap-3.5 p-4 rounded-3xl border ${cardBg} items-start shadow-sm transition hover:shadow-md`}
            >
              <span className="text-lg leading-none mt-0.5">{getInsightIcon(insight)}</span>
              <p className="text-sm font-medium leading-relaxed">{insight}</p>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export default InsightsPanel;
