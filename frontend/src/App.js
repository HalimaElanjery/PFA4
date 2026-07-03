import React, { useState, useEffect, useRef, useCallback } from 'react';
import './App.css';
import SentimentDashboard from './components/SentimentDashboard';
import BulkAnalysis from './pages/BulkAnalysis';
import Analytics from './pages/Analytics';
import { fetchPredictions, fetchStats, fetchTrend } from './api/sentimentService';
import { upsertPredictions } from './utils/predictions';

function App() {
  const [activeTab, setActiveTab] = useState('dashboard'); // 'dashboard', 'bulk', 'analytics'
  const [predictions, setPredictions] = useState([]);
  const [stats, setStats] = useState({ Positive: 0, Neutral: 0, Negative: 0, total: 0 });
  const [trend, setTrend] = useState([]);
  const [error, setError] = useState(null);
  const [statusMessage, setStatusMessage] = useState('Chargement en cours...');
  
  // Real-time WebSocket progress state for bulk analyses
  const [bulkProgress, setBulkProgress] = useState(null);

  const wsRef = useRef(null);
  const reconnectTimeout = useRef(null);
  const retryCount = useRef(0);
  const API_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';
  const WS_URL = process.env.REACT_APP_WS_URL || (process.env.REACT_APP_API_URL ? process.env.REACT_APP_API_URL.replace(/^http/, 'ws') + '/ws' : 'ws://localhost:8000/ws');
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
        
        // Single predictions
        if (message.type === 'prediction' && message.payload) {
          addPrediction(message.payload);
        }
        
        // General Statistics updates
        if (message.type === 'stats' && message.payload) {
          setStats(message.payload);
        }

        // Bulk Analysis progress
        if (message.type === 'bulk_progress' && message.payload) {
          setBulkProgress(message.payload);
        }

        // Bulk Analysis completion
        if (message.type === 'bulk_completed' && message.payload) {
          setBulkProgress(message.payload);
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
    <div className="App min-h-screen bg-slate-50 text-slate-900 pb-12">
      <header className="bg-slate-900 py-8 text-white shadow-md">
        <div className="mx-auto max-w-7xl px-6 lg:px-8 flex flex-col md:flex-row md:items-center md:justify-between gap-4">
          <div>
            <h1 className="text-3xl font-extrabold tracking-tight">Plateforme Intelligente d'Analyse de Sentiment</h1>
            <p className="mt-2 text-sm text-slate-350">
              Traitement NLP, modélisation supervisée (TF-IDF + ML), XAI et analytics en temps réel.
            </p>
          </div>
          
          <div className="rounded-2xl border border-slate-700 bg-slate-800/80 px-5 py-3 shadow-inner min-w-[200px]">
            <p className="text-2xs font-bold text-slate-400 uppercase tracking-wider">Statut du WebSocket</p>
            <div className="mt-1 flex items-center gap-2">
              <span className={`h-2.5 w-2.5 rounded-full ${statusMessage.includes('active') ? 'bg-emerald-400 animate-pulse' : 'bg-rose-500'}`}></span>
              <span className="text-xs font-bold text-slate-200">{statusMessage}</span>
            </div>
          </div>
        </div>
      </header>

      {/* Tabs navigation bar */}
      <nav className="bg-white border-b border-slate-200 sticky top-0 z-40 shadow-xs">
        <div className="mx-auto max-w-7xl px-6 lg:px-8">
          <div className="flex gap-1 h-14 items-center">
            <button
              onClick={() => setActiveTab('dashboard')}
              className={`h-full px-5 text-sm font-bold transition-all border-b-2 flex items-center gap-2 ${
                activeTab === 'dashboard'
                  ? 'border-slate-900 text-slate-950 bg-slate-50/50'
                  : 'border-transparent text-slate-500 hover:text-slate-800 hover:bg-slate-50/30'
              }`}
            >
              🔎 Analyse Unitaire
            </button>
            
            <button
              onClick={() => setActiveTab('bulk')}
              className={`h-full px-5 text-sm font-bold transition-all border-b-2 flex items-center gap-2 ${
                activeTab === 'bulk'
                  ? 'border-slate-900 text-slate-950 bg-slate-50/50'
                  : 'border-transparent text-slate-500 hover:text-slate-800 hover:bg-slate-50/30'
              }`}
            >
              📥 Analyse Massive (Bulk)
            </button>
            
            <button
              onClick={() => setActiveTab('analytics')}
              className={`h-full px-5 text-sm font-bold transition-all border-b-2 flex items-center gap-2 ${
                activeTab === 'analytics'
                  ? 'border-slate-900 text-slate-950 bg-slate-50/50'
                  : 'border-transparent text-slate-500 hover:text-slate-800 hover:bg-slate-50/30'
              }`}
            >
              📊 Analytics & BI
            </button>
          </div>
        </div>
      </nav>

      <main className="mx-auto max-w-7xl px-6 py-8 lg:px-8">
        {activeTab === 'dashboard' && (
          <SentimentDashboard
            predictions={predictions}
            stats={stats}
            trend={trend}
            onPrediction={handlePrediction}
            onRefresh={loadPredictions}
            error={error}
          />
        )}

        {activeTab === 'bulk' && (
          <BulkAnalysis
            wsProgress={bulkProgress}
            onRefreshGlobalStats={() => {
              loadStats();
              loadTrend();
            }}
          />
        )}

        {activeTab === 'analytics' && (
          <Analytics />
        )}
      </main>

      <footer className="border-t border-slate-200 bg-white py-6 mt-12">
        <div className="mx-auto max-w-7xl px-6 text-center text-xs font-semibold text-slate-500 lg:px-8">
          Projet de Fin d'Études • FastAPI Backend • MongoDB Persistance • WebSockets Temps Réel • React + Tailwind CSS
        </div>
      </footer>
    </div>
  );
}

export default App;
