import React from 'react';

function WordCloud({ words, type }) {
  if (!words || words.length === 0) {
    return (
      <div className="rounded-3xl border border-dashed border-slate-200 bg-slate-50 p-6 text-center text-slate-500">
        Aucun mot disponible pour cette catégorie.
      </div>
    );
  }

  const values = words.map(w => w.value);
  const maxVal = Math.max(...values, 1);
  const minVal = Math.min(...values, 0);

  // Calculate proportional font sizes
  const getFontSize = (val) => {
    if (maxVal === minVal) return '16px';
    const minSize = 13; // min font-size in px
    const maxSize = 30; // max font-size in px
    const size = minSize + ((val - minVal) / (maxVal - minVal)) * (maxSize - minSize);
    return `${Math.round(size)}px`;
  };

  const getWordColor = (idx) => {
    // Curated color palettes matching positive/negative moods
    if (type === 'positive') {
      const posColors = [
        'text-emerald-600', 'text-emerald-500', 'text-teal-600',
        'text-green-600', 'text-teal-500', 'text-emerald-700',
        'text-sky-600', 'text-green-500'
      ];
      return posColors[idx % posColors.length];
    } else {
      const negColors = [
        'text-rose-600', 'text-rose-500', 'text-red-600',
        'text-red-500', 'text-orange-600', 'text-rose-700',
        'text-amber-600', 'text-red-400'
      ];
      return negColors[idx % negColors.length];
    }
  };

  return (
    <div className="rounded-3xl border border-slate-200 bg-white p-6 shadow-sm flex flex-col justify-between">
      <div>
        <h3 className="text-lg font-semibold text-slate-900">
          {type === 'positive' ? 'Nuage de mots positifs' : 'Nuage de mots négatifs'}
        </h3>
        <p className="text-sm text-slate-500 mb-4">
          {type === 'positive' ? 'Termes récurrents des avis de satisfaction.' : 'Plaintes fréquentes des avis d’insatisfaction.'}
        </p>
      </div>

      <div className="flex flex-wrap items-center justify-center gap-x-4 gap-y-3 min-h-[140px] p-6 rounded-3xl bg-slate-50 border border-slate-100">
        {words.map((word, idx) => (
          <span
            key={`${word.text}-${idx}`}
            className={`font-semibold transition-transform duration-200 hover:scale-115 cursor-pointer inline-block ${getWordColor(idx)}`}
            style={{ fontSize: getFontSize(word.value) }}
            title={`Fréquence : ${word.value}`}
          >
            {word.text}
          </span>
        ))}
      </div>
    </div>
  );
}

export default WordCloud;
