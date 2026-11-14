import React, { useState } from 'react';
import ReactMarkdown from 'react-markdown';
import { FlaskConical, Square } from 'lucide-react';
import { api } from '@/services/api';
import { Card, Page, useAsync } from '@/components/shared/Page';
import { ExecutionGraph, runsFromEvents } from '@/components/agents/ExecutionGraph';
import { RunTrace, VerificationView } from '@/components/agents/RunInspector';
import type { AgentEvent, AgentFinal, WorkflowName } from '@/types/agents';

const MODES: { id: WorkflowName; label: string; hint: string }[] = [
  { id: 'complex_research', label: 'Deep research', hint: 'Planner decomposes the question; independent subtasks run in parallel' },
  { id: 'comparative', label: 'Compare documents', hint: 'One retrieval branch per document, then contradiction detection' },
  { id: 'multi_hop', label: 'Multi-hop', hint: 'Each retrieval hop uses entities found by the previous one' },
];

export const ResearchWorkspace: React.FC = () => {
  const docs = useAsync(() => api.documents.list(), []);
  const [mode, setMode] = useState<WorkflowName>('complex_research');
  const [q, setQ] = useState('');
  const [picked, setPicked] = useState<string[]>([]);
  const [events, setEvents] = useState<AgentEvent[]>([]);
  const [final, setFinal] = useState<AgentFinal | null>(null);
  const [runId, setRunId] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const start = async () => {
    if (!q.trim()) return;
    setBusy(true); setErr(null); setEvents([]); setFinal(null);
    try {
      const f = await api.agents.stream({ query: q, workflow: mode, document_ids: picked }, {
        onMeta: (m) => setRunId(m.run_id), onEvent: (e) => setEvents((p) => [...p, e]),
      });
      setFinal(f);
    } catch (e: any) { setErr(e.message); } finally { setBusy(false); setRunId(null); }
  };

  const plan = final?.plan || events.find((e) => e.type === 'plan_created')?.payload;
  const tasks = (final?.plan?.tasks || (plan as any)?.tasks || []) as any[];
  const comparison = final?.comparison;

  return (
    <Page title="Research Workspace" subtitle="Multi-document research with plans, evidence, comparisons and verified reports">
      <Card>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginBottom: 10 }}>
          {MODES.map((m) => <button key={m.id} className={`btn btn--sm ${mode === m.id ? 'btn--primary' : 'btn--ghost'}`}
            onClick={() => setMode(m.id)} title={m.hint}>{m.label}</button>)}
        </div>
        <p className="muted" style={{ fontSize: 12, marginBottom: 8 }}>{MODES.find((m) => m.id === mode)?.hint}</p>
        <textarea className="input" rows={3} value={q} onChange={(e) => setQ(e.target.value)}
          placeholder="e.g. Compare the security policies in these documents and identify contradictions" />
        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', margin: '8px 0' }}>
          {(docs.data || []).map((d: any) => (
            <label key={d.id} className="toggle-label"><input type="checkbox" checked={picked.includes(d.id)}
              onChange={(e) => setPicked(e.target.checked ? [...picked, d.id] : picked.filter((x) => x !== d.id))} /> {d.name}</label>
          ))}
        </div>
        <div style={{ display: 'flex', gap: 8 }}>
          <button className="btn btn--primary" onClick={start} disabled={busy}><FlaskConical size={14} /> {busy ? 'Researching…' : 'Start research'}</button>
          {busy && runId && <button className="btn btn--ghost" onClick={() => api.agents.cancel(runId)}><Square size={14} /> Cancel</button>}
        </div>
        {err && <p className="alert alert--danger" style={{ marginTop: 8 }}>{err}</p>}
      </Card>

      {(busy || final) && (
        <div className="grid grid--2" style={{ marginTop: 16 }}>
          <Card title="Research plan & subtasks">
            {tasks.length ? <table className="table"><thead><tr><th>#</th><th>Kind</th><th>Depends</th><th>Subtask</th></tr></thead>
              <tbody>{tasks.map((t) => <tr key={t.id}><td>{t.id}</td><td>{t.kind}</td><td>{(t.depends_on || []).join(', ') || '—'}</td>
                <td>{t.description}</td></tr>)}</tbody></table> : <p className="muted">Waiting for the planner…</p>}
          </Card>
          <Card title="Live execution"><ExecutionGraph runs={final ? final.agent_runs : runsFromEvents(events)} height={360} /></Card>
        </div>
      )}

      {comparison && comparison.findings.length > 0 && (
        <Card title={`Document comparison · ${comparison.contradictions} contradiction(s)`} style={{ marginTop: 16 }}>
          <p className="muted" style={{ fontSize: 11 }}>Method: {comparison.method} (automated; verify before relying on it)</p>
          <table className="table"><thead><tr><th>Relation</th><th>Topic</th>{comparison.documents.map((d) => <th key={d}>{d}</th>)}</tr></thead>
            <tbody>{comparison.findings.map((f: any, i: number) => (
              <tr key={i} className={f.relation === 'contradict' ? 'row--danger' : ''}>
                <td><span className={`badge ${f.relation === 'contradict' ? 'badge--danger' : f.relation === 'agree' ? 'badge--success' : 'badge--neutral'}`}>{f.relation}</span></td>
                <td>{f.topic}</td>{comparison.documents.map((d) => <td key={d} style={{ fontSize: 12 }}>{f.positions[d] || '—'}</td>)}
              </tr>))}</tbody></table>
        </Card>
      )}

      {final && (
        <div className="grid grid--2" style={{ marginTop: 16 }}>
          <Card title="Final research report">
            <div className="prose"><ReactMarkdown>{final.answer}</ReactMarkdown></div>
            <h4 className="section-title">Citations</h4>
            {final.citations.map((c) => <div key={c.index} style={{ fontSize: 12, marginBottom: 4 }}>
              <span className="citation-chip">{c.index}</span> {c.source_doc}{c.page_number ? `, p.${c.page_number}` : ''} — <span className="muted">{c.excerpt.slice(0, 120)}…</span></div>)}
          </Card>
          <Card title="Verification"><VerificationView final={final} /></Card>
        </div>
      )}
      {final && <Card title="Full trace" style={{ marginTop: 16 }}><RunTrace final={final} /></Card>}
    </Page>
  );
};
