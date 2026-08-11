import React, { useState, useEffect } from 'react';
import { api } from '@/services/api';
import { motion, AnimatePresence } from 'framer-motion';
import { Plus, Play, Trash2, BarChart3, TrendingUp, Clock, ChevronDown } from 'lucide-react';
import type { EvalPair, EvalRun } from '@/types';

export const EvalDashboard: React.FC = () => {
  const [pairs, setPairs] = useState<EvalPair[]>([]);
  const [runs, setRuns] = useState<EvalRun[]>([]);
  const [running, setRunning] = useState(false);
  const [showAddForm, setShowAddForm] = useState(false);
  const [newPair, setNewPair] = useState({ question: '', expected_answer: '', expected_sources: '' });
  const [selectedRun, setSelectedRun] = useState<string | null>(null);

  useEffect(() => {
    api.eval.getPairs().then(setPairs).catch(() => {});
    api.eval.getRuns().then(setRuns).catch(() => {});
  }, []);

  const handleAdd = async () => {
    if (!newPair.question || !newPair.expected_answer) return;
    try {
      const pair = await api.eval.addPair({
        question: newPair.question,
        expected_answer: newPair.expected_answer,
        expected_sources: newPair.expected_sources.split(',').map(s => s.trim()).filter(Boolean),
      });
      setPairs(prev => [...prev, pair]);
      setNewPair({ question: '', expected_answer: '', expected_sources: '' });
      setShowAddForm(false);
    } catch {}
  };

  const handleDelete = async (id: string) => {
    await api.eval.deletePair(id);
    setPairs(prev => prev.filter(p => p.id !== id));
  };

  const handleRun = async () => {
    if (pairs.length === 0) return;
    setRunning(true);
    try {
      const run = await api.eval.run();
      setRuns(prev => [...prev, run]);
    } catch {}
    setRunning(false);
  };

  const latestRun = runs[runs.length - 1];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%' }}>
      <header style={{
        height: '56px', borderBottom: '1px solid var(--glass-border)',
        background: 'var(--glass-bg)', backdropFilter: 'blur(20px)',
        display: 'flex', alignItems: 'center', justifyContent: 'space-between',
        padding: '0 24px',
      }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
          <h2 style={{ fontSize: '15px', fontWeight: 700, color: 'var(--neutral-800)' }}>
            Evaluation Dashboard
          </h2>
          <span className="badge badge--neutral">{pairs.length} pairs · {runs.length} runs</span>
        </div>
        <div style={{ display: 'flex', gap: '8px' }}>
          <button className="btn btn--ghost btn--sm" onClick={() => setShowAddForm(!showAddForm)}>
            <Plus size={14} /> Add Pair
          </button>
          <button
            className="btn btn--primary btn--sm"
            onClick={handleRun}
            disabled={running || pairs.length === 0}
          >
            {running ? <span className="animate-spin">⏳</span> : <Play size={14} />}
            {running ? 'Running...' : 'Run Eval'}
          </button>
        </div>
      </header>

      <div style={{ flex: 1, overflowY: 'auto', padding: '24px' }}>
        <div style={{ maxWidth: '900px', margin: '0 auto' }}>
          {/* Metrics Summary */}
          {latestRun && (
            <motion.div
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              style={{
                display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)',
                gap: '16px', marginBottom: '32px',
              }}
            >
              <MetricGauge label="Faithfulness" value={latestRun.avg_faithfulness} />
              <MetricGauge label="Relevance" value={latestRun.avg_relevance} />
              <MetricGauge label="Recall@K" value={latestRun.avg_recall} />
              <MetricGauge label="Groundedness" value={latestRun.avg_groundedness} />
            </motion.div>
          )}

          {/* Add Form */}
          <AnimatePresence>
            {showAddForm && (
              <motion.div
                initial={{ height: 0, opacity: 0 }}
                animate={{ height: 'auto', opacity: 1 }}
                exit={{ height: 0, opacity: 0 }}
                className="glass-card"
                style={{ padding: '20px', marginBottom: '20px', overflow: 'hidden' }}
              >
                <h3 style={{ fontSize: '14px', fontWeight: 600, marginBottom: '12px' }}>
                  Add Q&A Evaluation Pair
                </h3>
                <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
                  <input
                    className="input"
                    placeholder="Question"
                    value={newPair.question}
                    onChange={(e) => setNewPair(p => ({ ...p, question: e.target.value }))}
                  />
                  <textarea
                    className="input"
                    placeholder="Expected answer"
                    value={newPair.expected_answer}
                    onChange={(e) => setNewPair(p => ({ ...p, expected_answer: e.target.value }))}
                    style={{ minHeight: '80px', resize: 'vertical' }}
                  />
                  <input
                    className="input"
                    placeholder="Expected sources (comma-separated filenames)"
                    value={newPair.expected_sources}
                    onChange={(e) => setNewPair(p => ({ ...p, expected_sources: e.target.value }))}
                  />
                  <button className="btn btn--primary" onClick={handleAdd}>Add Pair</button>
                </div>
              </motion.div>
            )}
          </AnimatePresence>

          {/* Eval Pairs */}
          <div style={{ marginBottom: '32px' }}>
            <h3 style={{ fontSize: '13px', fontWeight: 600, color: 'var(--neutral-600)', marginBottom: '12px' }}>
              Evaluation Pairs
            </h3>
            {pairs.length === 0 ? (
              <div className="glass-card" style={{ padding: '32px', textAlign: 'center' }}>
                <BarChart3 size={32} style={{ color: 'var(--neutral-300)', margin: '0 auto 12px' }} />
                <p style={{ fontSize: '13px', color: 'var(--neutral-500)' }}>
                  No evaluation pairs yet. Add Q&A pairs to measure RAG quality.
                </p>
              </div>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                {pairs.map((pair) => (
                  <div key={pair.id} className="glass-card" style={{ padding: '12px 16px', display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                    <div style={{ flex: 1, minWidth: 0 }}>
                      <p style={{ fontSize: '13px', fontWeight: 500, color: 'var(--neutral-800)' }}>
                        Q: {pair.question}
                      </p>
                      <p style={{ fontSize: '11px', color: 'var(--neutral-400)', marginTop: '2px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                        A: {pair.expected_answer.slice(0, 100)}...
                      </p>
                    </div>
                    <button onClick={() => handleDelete(pair.id)} className="btn btn--ghost btn--icon btn--sm">
                      <Trash2 size={14} />
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Run History */}
          {runs.length > 0 && (
            <div>
              <h3 style={{ fontSize: '13px', fontWeight: 600, color: 'var(--neutral-600)', marginBottom: '12px' }}>
                <TrendingUp size={14} style={{ display: 'inline', verticalAlign: 'middle', marginRight: '6px' }} />
                Regression Tracking
              </h3>
              {/* Simple bar chart representation */}
              <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                {runs.map((run) => (
                  <div key={run.id} className="glass-card" style={{ padding: '12px 16px' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                      <div style={{ display: 'flex', gap: '8px', alignItems: 'center' }}>
                        <Clock size={12} style={{ color: 'var(--neutral-400)' }} />
                        <span style={{ fontSize: '11px', color: 'var(--neutral-500)' }}>
                          {new Date(run.timestamp).toLocaleString()}
                        </span>
                      </div>
                      <div style={{ display: 'flex', gap: '12px' }}>
                        <MiniMetric label="Faith" value={run.avg_faithfulness} />
                        <MiniMetric label="Rel" value={run.avg_relevance} />
                        <MiniMetric label="Rec" value={run.avg_recall} />
                        <MiniMetric label="Grnd" value={run.avg_groundedness} />
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

// --- Gauge Component ---
const MetricGauge: React.FC<{ label: string; value: number }> = ({ label, value }) => {
  const pct = Math.round(value * 100);
  const circumference = 2 * Math.PI * 40;
  const offset = circumference - (value * circumference);
  const color = pct >= 80 ? 'var(--accent-500)' : pct >= 50 ? 'var(--warning)' : 'var(--danger)';

  return (
    <div className="glass-card" style={{ padding: '20px', textAlign: 'center' }}>
      <div className="gauge" style={{ margin: '0 auto' }}>
        <svg viewBox="0 0 100 100" width="100" height="100">
          <circle className="gauge__circle gauge__bg" cx="50" cy="50" r="40" />
          <circle
            className="gauge__circle gauge__fill"
            cx="50" cy="50" r="40"
            style={{
              stroke: color,
              strokeDasharray: circumference,
              strokeDashoffset: offset,
            }}
          />
        </svg>
        <div className="gauge__value">{pct}%</div>
      </div>
      <div className="gauge__label">{label}</div>
    </div>
  );
};

const MiniMetric: React.FC<{ label: string; value: number }> = ({ label, value }) => (
  <div style={{ textAlign: 'center' }}>
    <span style={{
      fontSize: '12px', fontWeight: 700,
      color: value >= 0.8 ? 'var(--accent-600)' : value >= 0.5 ? 'var(--warning)' : 'var(--danger)',
    }}>
      {Math.round(value * 100)}%
    </span>
    <span style={{ fontSize: '9px', color: 'var(--neutral-400)', display: 'block' }}>
      {label}
    </span>
  </div>
);
