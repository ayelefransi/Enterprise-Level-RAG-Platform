import React, { useState } from 'react';
import { Play, Plus, Trash2 } from 'lucide-react';
import { api } from '@/services/api';
import { Card, Page, useAsync } from '@/components/shared/Page';
import { Stat } from '@/components/agents/RunInspector';
import { AGENT_NAMES } from '@/components/agents/ExecutionGraph';
import { WORKFLOW_LABELS } from '@/types/agents';

const fmt = (v: any) => (v === null || v === undefined ? '—' : typeof v === 'number' ? (Math.abs(v) < 10 ? v.toFixed(3) : Math.round(v)) : String(v));

/** Tiny inline bar list — no chart library needed. */
const Bars: React.FC<{ rows: { label: string; value: number }[]; unit?: string }> = ({ rows, unit = '' }) => {
  const max = Math.max(1, ...rows.map((r) => r.value));
  return <div>{rows.map((r) => (
    <div key={r.label} className="bar-row">
      <span className="bar-row__label">{r.label}</span>
      <span className="bar-row__track"><span className="bar-row__fill" style={{ width: `${(r.value / max) * 100}%` }} /></span>
      <span className="bar-row__value">{Math.round(r.value)}{unit}</span>
    </div>))}</div>;
};

/* ---------------------------------------------------------------- Evaluation Center */
export const EvaluationCenter: React.FC = () => {
  const cases = useAsync(() => api.eval.getPairs(), []);
  const runs = useAsync(() => api.eval.getRuns(), []);
  const online = useAsync(() => api.eval.online(), []);
  const [form, setForm] = useState({ question: '', expected_answer: '', expected_sources: '' });
  const [workflow, setWorkflow] = useState('');
  const [busy, setBusy] = useState(false);
  const [last, setLast] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);

  const add = async () => {
    if (!form.question) return;
    await api.eval.addPair({ question: form.question, expected_answer: form.expected_answer,
      expected_sources: form.expected_sources.split(',').map((s) => s.trim()).filter(Boolean) });
    setForm({ question: '', expected_answer: '', expected_sources: '' });
    cases.reload();
  };
  const run = async () => {
    setBusy(true); setErr(null);
    try { setLast(await api.eval.run(workflow || undefined)); runs.reload(); online.reload(); }
    catch (e: any) { setErr(e.message); } finally { setBusy(false); }
  };
  const metricKeys = ['faithfulness', 'answer_relevancy', 'citation_correctness', 'groundedness', 'context_precision',
    'recall@5', 'mrr', 'ndcg@5', 'context_recall', 'answer_correctness_token_f1', 'latency_ms'];
  const onlineAvg = (k: string) => {
    const vals = (online.data || []).map((r: any) => r.metrics?.[k]).filter((v: any) => typeof v === 'number');
    return vals.length ? vals.reduce((a: number, b: number) => a + b, 0) / vals.length : null;
  };
  return (
    <Page title="Evaluation Center" subtitle="Labelled datasets, offline metrics and per-request online metrics"
      actions={<>
        <select className="select" value={workflow} onChange={(e) => setWorkflow(e.target.value)}>
          <option value="">Auto-routed workflow</option>
          {Object.entries(WORKFLOW_LABELS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
        </select>
        <button className="btn btn--primary btn--sm" onClick={run} disabled={busy || !cases.data?.length}><Play size={14} /> {busy ? 'Running…' : 'Run evaluation'}</button>
      </>}>
      {err && <p className="alert alert--danger">{err}</p>}
      <div className="grid grid--4">
        <Card><Stat label="Online faithfulness (avg)" value={fmt(onlineAvg('faithfulness'))} /></Card>
        <Card><Stat label="Online citation correctness" value={fmt(onlineAvg('citation_correctness'))} /></Card>
        <Card><Stat label="Online answer relevancy" value={fmt(onlineAvg('answer_relevancy'))} /></Card>
        <Card><Stat label="Requests scored" value={online.data?.length ?? 0} /></Card>
      </div>
      <div className="grid grid--2" style={{ marginTop: 16 }}>
        <Card title={`Dataset (${cases.data?.length || 0} cases)`}>
          <div className="form-grid">
            <input className="input input--sm" placeholder="Question" value={form.question} onChange={(e) => setForm({ ...form, question: e.target.value })} />
            <input className="input input--sm" placeholder="Expected answer" value={form.expected_answer} onChange={(e) => setForm({ ...form, expected_answer: e.target.value })} />
            <input className="input input--sm" placeholder="Expected source documents (comma-separated)" value={form.expected_sources} onChange={(e) => setForm({ ...form, expected_sources: e.target.value })} />
            <button className="btn btn--primary btn--sm" onClick={add}><Plus size={14} /> Add case</button>
          </div>
          <table className="table" style={{ marginTop: 10 }}><tbody>{(cases.data || []).map((c: any) => (
            <tr key={c.id}><td className="clip">{c.question}</td><td className="muted">{c.expected_sources.join(', ')}</td>
              <td><button className="btn btn--ghost btn--sm" aria-label="Delete case" onClick={async () => { await api.eval.deletePair(c.id); cases.reload(); }}><Trash2 size={12} /></button></td></tr>))}
          </tbody></table>
        </Card>
        <Card title="Run history (offline)">
          <div className="table-scroll"><table className="table"><thead><tr><th>When</th>{['faithfulness', 'recall@5', 'mrr', 'ndcg@5', 'citation_correctness'].map((k) => <th key={k}>{k}</th>)}</tr></thead>
            <tbody>{(runs.data || []).map((r: any) => <tr key={r.id}><td>{new Date(r.timestamp).toLocaleString()}</td>
              {['faithfulness', 'recall@5', 'mrr', 'ndcg@5', 'citation_correctness'].map((k) => <td key={k}>{fmt(r.aggregate?.[k])}</td>)}</tr>)}
            </tbody></table></div>
        </Card>
      </div>
      {last && <Card title="Latest run" style={{ marginTop: 16 }}>
        <div className="stat-grid">{metricKeys.map((k) => <Stat key={k} label={k} value={fmt(last.aggregate[k])} />)}</div>
        <div className="table-scroll"><table className="table" style={{ marginTop: 10 }}><thead><tr><th>Question</th><th>Workflow</th><th>Faithfulness</th><th>Recall@5</th><th>MRR</th><th>Verification</th></tr></thead>
          <tbody>{last.results.map((r: any) => <tr key={r.case_id}><td className="clip">{r.question}</td>
            {r.error ? <td colSpan={5} className="muted">{r.error}</td> : <>
              <td>{r.metrics.workflow}</td><td>{fmt(r.metrics.faithfulness)}</td><td>{fmt(r.metrics['recall@5'])}</td>
              <td>{fmt(r.metrics.mrr)}</td><td>{r.metrics.verification_status}</td></>}</tr>)}</tbody></table></div>
        <p className="muted" style={{ fontSize: 11, marginTop: 6 }}>Retrieval metrics use chunk labels when provided, otherwise document-level labels. RAGAS metrics appear when the ragas package is installed.</p>
      </Card>}
    </Page>
  );
};

/* ---------------------------------------------------------------- Analytics */
export const AnalyticsPage: React.FC = () => {
  const a = useAsync(() => api.workspace.analytics(), []);
  const d = a.data;
  if (!d) return <Page title="Analytics"><p className="muted">{a.error || 'Loading…'}</p></Page>;
  const totalCost = d.agents.reduce((s: number, x: any) => s + x.cost_usd, 0);
  const totalTokens = d.agents.reduce((s: number, x: any) => s + x.tokens, 0);
  return (
    <Page title="Analytics" subtitle="Latency, token usage, cost and quality across agents and workflows">
      <div className="grid grid--4">
        <Card><Stat label="Total tokens" value={totalTokens.toLocaleString()} /></Card>
        <Card><Stat label="Total cost" value={`$${totalCost.toFixed(4)}`} /></Card>
        <Card><Stat label="Feedback 👍 / 👎" value={`${d.feedback.positive} / ${d.feedback.negative}`} /></Card>
        <Card><Stat label="Audit events" value={d.audit_events} /></Card>
      </div>
      <div className="grid grid--2" style={{ marginTop: 16 }}>
        <Card title="Avg latency by agent (ms)"><Bars rows={d.agents.map((x: any) => ({ label: AGENT_NAMES[x.agent_id] || x.agent_id, value: x.avg_latency_ms }))} /></Card>
        <Card title="Tokens by agent"><Bars rows={d.agents.map((x: any) => ({ label: AGENT_NAMES[x.agent_id] || x.agent_id, value: x.tokens }))} /></Card>
        <Card title="Runs by workflow"><Bars rows={d.workflows.map((x: any) => ({ label: x.workflow, value: x.runs }))} /></Card>
        <Card title="Verification outcomes"><Bars rows={Object.entries(d.verification).map(([k, v]) => ({ label: k, value: v as number }))} /></Card>
      </div>
      <Card title="Recent run latency" style={{ marginTop: 16 }}>
        <div className="spark">{d.recent.map((r: any, i: number) => {
          const max = Math.max(1, ...d.recent.map((x: any) => x.latency_ms));
          return <span key={i} title={`${r.workflow}: ${Math.round(r.latency_ms)} ms`} style={{ height: `${(r.latency_ms / max) * 100}%` }} />;
        })}</div>
      </Card>
    </Page>
  );
};
