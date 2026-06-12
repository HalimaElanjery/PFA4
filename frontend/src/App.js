import React, { useState, useEffect, useRef, useCallback } from 'react';
import './App.css';
import PredictionForm from './components/PredictionForm';
import StatisticsChart from './components/StatisticsChart';
import PredictionsList from './components/PredictionsList';
import RealtimeChart from './components/RealtimeChart';
import MetricCard from './components/MetricCard';
import { fetchPredictions, fetchStats, fetchTrend } from './api/sentimentService';
import { upsertPredictions } from './utils/predictions';

function App() {
  const [predictions, setPredictions] = useState([]);
  const [stats, setStats] = useState({ Positive: 0, Neutral: 0, Negative: 0, total: 0 });
  const [trend, setTrend] = useState([]);
  const [error, setError] = useState(null);
  const [statusMessage, setStatusMessage] = useState('Chargement en cours...');
  const wsRef = useRef(null);
  const reconnectTimeout = useRef(null);
  const retryCount = useRef(0);
  const API_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';
  const WS_URL = process.env.REACT_APP_WS_URL || API_URL.replace(/^http/, 'ws') + '/ws';
  const MAX_RECONNECTS = 5;

  const loadPredictions = useCallback(async () => {
    try {
      const data = await fetchPredictions();
      setPredictions(data.predictions || []);
    } catch (err) {
      console.error('Error loading predictions:', err);
      setError('Impossible de charger les prédictions');
    }
  }, []);

  const loadStats = useCallback(async () => {
    try {
      const data = await fetchStats();
      setStats(data);
    } catch (err) {
      console.error('Error loading stats:', err);
    }
  }, []);

  const loadTrend = useCallback(async () => {
    try {
      const data = await fetchTrend(7);
      setTrend(data.trend || []);
    } catch (err) {
      console.error('Error loading trend:', err);
    }
  }, []);

  const addPrediction = useCallback((prediction) => {
    setPredictions((current) => upsertPredictions(current, prediction));
  }, []);

  const handlePrediction = useCallback((prediction) => {
    addPrediction(prediction);
    loadTrend();
  }, [addPrediction, loadTrend]);

  const connectWebSocket = useCallback(() => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      return;
    }

    const socket = new WebSocket(WS_URL);
    wsRef.current = socket;

    socket.onopen = () => {
      console.log('WebSocket connected');
      setStatusMessage('Connexion temps réel active');
      retryCount.current = 0;
      setError(null);
    };

    socket.onmessage = (event) => {
      try {
        const message = JSON.parse(event.data);
        if (message.type === 'prediction' && message.payload) {
          addPrediction(message.payload);
        }
        if (message.type === 'stats' && message.payload) {
          setStats(message.payload);
        }
      } catch (err) {
        console.error('WebSocket message parse error:', err);
      }
    };

    socket.onclose = (event) => {
      console.log('WebSocket disconnected', event.code, event.reason || 'closed');
      if (event.code === 1000) {
        setStatusMessage('Connexion temps réel fermée');
        return;
      }

      setStatusMessage('Connexion temps réel interrompue');
      if (retryCount.current < MAX_RECONNECTS) {
        reconnectTimeout.current = window.setTimeout(() => {
          retryCount.current += 1;
          connectWebSocket();
        }, 3000);
      } else {
        setError('Impossible de se connecter au WebSocket. Vérifiez que le backend tourne sur le port 8000.');
      }
    };

    socket.onerror = () => {
      console.error('WebSocket error on', WS_URL);
    };
  }, [WS_URL, addPrediction]);

  useEffect(() => {
    loadPredictions();
    loadStats();
    loadTrend();
    connectWebSocket();

    const interval = setInterval(() => {
      loadPredictions();
      loadStats();
      loadTrend();
    }, 30000);

    return () => {
      clearInterval(interval);
      if (reconnectTimeout.current) {
        clearTimeout(reconnectTimeout.current);
      }
      const socket = wsRef.current;
      if (socket && socket.readyState === WebSocket.OPEN) {
        socket.close();
      }
    };
  }, [connectWebSocket, loadPredictions, loadStats, loadTrend]);

  return (
    <div className="App min-h-screen bg-slate-50 text-slate-900">
      <header className="bg-slate-900 py-10 text-white shadow-lg">
        <div className="mx-auto max-w-7xl px-6 lg:px-8">
          <h1 className="text-4xl font-semibold">Dashboard Sentiment Temps réel</h1>
          <p className="mt-3 max-w-2xl text-slate-300">
            Analyse de texte, stockage MongoDB et suivi temps réel via WebSocket.
          </p>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-6 py-10 lg:px-8">
        <div className="mb-6 flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
          <div>
            <h2 className="text-2xl font-semibold text-slate-900">Vue d'ensemble</h2>
            <p className="text-slate-500">Dernières prédictions et indicateurs de sentiment.</p>
          </div>
          <div className="rounded-3xl border border-slate-200 bg-white px-5 py-4 shadow-sm">
            <p className="text-sm text-slate-500">Statut WebSocket</p>
            <p className="mt-1 text-base font-medium text-slate-900">{statusMessage}</p>
          </div>
        </div>

        {error && <div className="mb-6 rounded-3xl border border-red-200 bg-red-50 p-4 text-red-700 shadow-sm">{error}</div>}

        <div className="grid gap-6 xl:grid-cols-[1.4fr_1fr]">
          <div className="space-y-6">
            <PredictionForm onPrediction={handlePrediction} />

            <div className="grid gap-4 sm:grid-cols-3">
              <MetricCard label="Total" value={stats.total || 0} accent="" />
              <MetricCard label="Positifs" value={stats.Positive || 0} accent="" />
              <MetricCard label="Négatifs" value={stats.Negative || 0} accent="" />
            </div>

            <RealtimeChart data={trend} />
          </div>

          <div className="space-y-6">
            <StatisticsChart stats={stats} />
            <PredictionsList predictions={predictions} onRefresh={loadPredictions} />
          </div>
        </div>
      </main>

      <footer className="border-t border-slate-200 bg-white py-6">
        <div className="mx-auto max-w-7xl px-6 text-center text-sm text-slate-500 lg:px-8">
          Backend FastAPI • MongoDB • Réel via WebSocket • React + Tailwind
        </div>
      </footer>
    </div>
  );
}

export default App;
