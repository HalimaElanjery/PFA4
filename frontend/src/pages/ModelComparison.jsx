import React, { useEffect, useState } from 'react';

function ModelComparison() {
  const [metrics, setMetrics] = useState(null);

  useEffect(() => {
    let mounted = true;
    import('../api/sentimentService').then((svc) => {
      svc.fetchModelComparison().then((res) => {
        if (!mounted) return;
        setMetrics(res);
      }).catch(() => {});
    });
    return () => { mounted = false; };
  }, []);

  if (!metrics) return <div>Loading model comparison...</div>;

  return (
    <div className="space-y-4">
      <h2 className="text-2xl font-bold">Comparaison des modèles</h2>
      <div className="grid gap-4 sm:grid-cols-2">
        {Object.entries(metrics).map(([model, m]) => (
          <div key={model} className="rounded-lg border p-4 bg-white">
            <h3 className="font-semibold">{model}</h3>
            <div className="text-sm mt-2">Accuracy: {m.accuracy}</div>
            <div className="text-sm">Precision: {m.precision}</div>
            <div className="text-sm">Recall: {m.recall}</div>
            <div className="text-sm">F1: {m.f1}</div>
          </div>
        ))}
      </div>
    </div>
  );
}

export default ModelComparison;
