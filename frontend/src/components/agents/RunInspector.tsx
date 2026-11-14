import React, { useMemo, useState } from 'react';
import { CheckCircle2, XCircle, AlertTriangle, MinusCircle, ChevronRight } from 'lucide-react';
import type { AgentFinal, AgentRun, ToolCall } from '@/types/agents';
import { WORKFLOW_LABELS } from '@/types/agents';
import { AGENT_NAMES, ExecutionGraph, STATUS_COLORS } from './ExecutionGraph';

export const Json: React.FC<{ value: unknown }> = ({ value }) => (
  <pre className="json-view">{JSON.stringify(value, null, 2)}</pre>
);

export const Stat: React.FC<{ label: string; value: React.ReactNode }> = ({ label, value }) => (
  <div className="stat"><span className="stat__label">{label}</span><span className="stat__value">{value}</span></div>
);

const fmtCost = (c: number) => (c ? `$${c.toFixed(5)}` : '$0');

export const AgentDetail: React.FC<{ run: AgentRun; tools: ToolCall[] }> = ({ run, tools }) => (
  <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
    <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
      <h3 style={{ fontSize: 15 }}>{AGENT_NAMES[run.agent_id] || run.agent_id}</h3>
      <span className="badge badge--neutral">{run.node}</span>
      <span className="badge" style={{ background: STATUS_COLORS[run.status], color: 'white' }}>{run.status}</span>
      {run.parallel_group && <span className="badge badge--accent">parallel · {run.parallel_group}</span>}
    </div>
    {run.activation_reason && <p className="muted"><b>Why activated:</b> {run.activation_reason}</p>}
    {run.decision_summary && <p><b>Decision:</b> {run.decision_summary}</p>}
    <div className="stat-grid">
      <Stat label="Latency" value={`${Math.round(run.latency_ms)} ms`} />
      <Stat label="Provider" value={run.provider || '—'} />
      <Stat label="Model" value={run.model || '—'} />
      <Stat label="Method" value={run.method || '—'} />
      <Stat label="Tokens in/out" value={`${run.input_tokens}/${run.output_tokens}${run.usage_estimated ? ' (est.)' : ''}`} />
      <Stat label="Cost" value={fmtCost(run.cost_usd)} />
      <Stat label="Retries" value={run.retries} />
    </div>
    {run.error && <div className="alert alert--danger"><AlertTriangle size={14} /> {run.error}</div>}
    {tools.length > 0 && (
      <div>
        <h4 className="section-title">Tool calls</h4>
        <table className="table">
          <thead><tr><th>Tool</th><th>Status</th><th>ms</th><th>Args</th><th>Result</th></tr></thead>
          <tbody>{tools.map((t, i) => (
            <tr key={i}><td><code>{t.tool}</code></td><td>{t.status}</td><td>{Math.round(t.latency_ms)}</td>
              <td><code className="clip">{JSON.stringify(t.args)}</code></td>
              <td><code className="clip">{t.error || JSON.stringify(t.result_summary)}</code></td></tr>
          ))}</tbody>
        </table>
      </div>
    )}
    <details open><summary className="section-title">Structured input</summary><Json value={run.input} /></details>
    <details open><summary className="section-title">Structured output</summary><Json value={run.output} /></details>
  </div>
);

export const VerificationView: React.FC<{ final: AgentFinal }> = ({ final }) => {
  const v = final.verification;
  if (!v) return <p className="muted">Verification did not run.</p>;
  const icon = (s: string) => s === 'supported' ? <CheckCircle2 size={14} color="var(--success)" /> :
    s === 'contradicted' ? <XCircle size={14} color="var(--danger)" /> : <MinusCircle size={14} color="var(--warning)" />;
  return (
    <div>
      <div className="stat-grid">
        <Stat label="Status" value={v.status} />
        <Stat label="Supported" value={`${v.supported}/${v.claims.length}`} />
        <Stat label="Contradicted" value={v.contradicted} />
        <Stat label="Citation errors" value={v.citation_errors.length} />
        <Stat label="Method" value={v.method} />
      </div>
      <p className="muted" style={{ fontSize: 11, margin: '6px 0' }}>Scores are raw model / heuristic outputs, not calibrated probabilities.</p>
      {v.claims.map((c, i) => (
        <div key={i} className="claim-row">
          {icon(c.status)}
          <span style={{ flex: 1 }}>{c.claim}</span>
          {c.entailment_score != null && <span className="badge badge--neutral">e={c.entailment_score}</span>}
        </div>
      ))}
    </div>
  );
};

/** Full trace view of one run: graph + agent list + inspector. Used in chat side panel and the explorer. */
export const RunTrace: React.FC<{ final: AgentFinal; compact?: boolean }> = ({ final, compact }) => {
  const [selected, setSelected] = useState<string | null>(null);
  const [tab, setTab] = useState<'graph' | 'agents' | 'verify' | 'routing' | 'evidence'>('graph');
  const run = final.agent_runs.find((r) => r.exec_id === selected) || null;
  const toolsFor = useMemo(() => final.tool_calls.filter((t) => t.exec_id === selected), [final, selected]);
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
      <div className="stat-grid">
        <Stat label="Workflow" value={final.workflow ? (WORKFLOW_LABELS as any)[final.workflow] || final.workflow : '—'} />
        <Stat label="Status" value={final.status} />
        <Stat label="Latency" value={`${Math.round(final.latency_ms)} ms`} />
        <Stat label="Tokens" value={final.usage.input_tokens + final.usage.output_tokens} />
        <Stat label="Cost" value={fmtCost(final.usage.cost_usd)} />
        <Stat label="Correlation" value={<code>{final.correlation_id.slice(0, 10)}</code>} />
      </div>
      <div className="tab-nav">
        {(['graph', 'agents', 'verify', 'routing', 'evidence'] as const).map((t) => (
          <button key={t} className={`tab-btn ${tab === t ? 'tab-btn--active' : ''}`} onClick={() => setTab(t)}>{t}</button>
        ))}
      </div>
      {tab === 'graph' && <ExecutionGraph runs={final.agent_runs} selected={selected}
        onSelect={(id) => { setSelected(id); setTab('agents'); }} height={compact ? 420 : 560} />}
      {tab === 'agents' && (
        <div style={{ display: 'grid', gridTemplateColumns: compact ? '1fr' : '260px 1fr', gap: 12 }}>
          <div className="list">
            {final.agent_runs.map((r) => (
              <button key={r.exec_id} className={`list-item ${selected === r.exec_id ? 'list-item--active' : ''}`}
                onClick={() => setSelected(r.exec_id)}>
                <span className="agent-node__dot" style={{ background: STATUS_COLORS[r.status] }} />
                <span style={{ flex: 1, textAlign: 'left' }}>{r.sequence}. {AGENT_NAMES[r.agent_id]} <span className="muted">· {r.node}</span></span>
                <span className="muted">{Math.round(r.latency_ms)}ms</span><ChevronRight size={12} />
              </button>
            ))}
          </div>
          <div>{run ? <AgentDetail run={run} tools={toolsFor} /> : <p className="muted">Select an agent to inspect its structured input and output.</p>}</div>
        </div>
      )}
      {tab === 'verify' && <VerificationView final={final} />}
      {tab === 'routing' && (
        <div>
          {final.routing && <>
            <p><b>Decision:</b> {final.routing.action} → {final.routing.workflow}{final.routing.overridden_by_user ? ' (selected by user)' : ''}</p>
            <p className="muted">{final.routing.reason}</p>
            <h4 className="section-title">Activated</h4>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              {final.routing.agents_planned.map((a) => <span key={a} className="badge badge--accent">{AGENT_NAMES[a] || a}</span>)}
            </div>
            <h4 className="section-title">Skipped</h4>
            <table className="table"><tbody>{Object.entries(final.routing.agents_skipped).map(([a, why]) => (
              <tr key={a}><td>{AGENT_NAMES[a] || a}</td><td className="muted">{why}</td></tr>))}</tbody></table>
          </>}
          {final.plan && <>
            <h4 className="section-title">Plan</h4>
            <table className="table"><thead><tr><th>Task</th><th>Kind</th><th>Depends on</th><th>Description</th></tr></thead>
              <tbody>{final.plan.tasks.map((t) => <tr key={t.id}><td>{t.id}</td><td>{t.kind}</td>
                <td>{t.depends_on.join(', ') || '—'}</td><td>{t.description}</td></tr>)}</tbody></table>
          </>}
          <h4 className="section-title">Events</h4>
          <div className="event-log">{final.events.map((e) => (
            <div key={e.seq}><code>{e.seq}</code> {e.type} {e.agent_id ? `· ${e.agent_id}` : ''}</div>))}</div>
        </div>
      )}
      {tab === 'evidence' && (
        <div>
          {final.context_stats && <div className="stat-grid">
            <Stat label="Chunks in → out" value={`${final.context_stats.input_chunks} → ${final.context_stats.output_chunks}`} />
            <Stat label="Token savings" value={`${final.context_stats.token_savings_pct}%`} />
            <Stat label="Loss risk" value={final.context_stats.information_loss_risk} />
            <Stat label="Duplicates removed" value={final.context_stats.duplicates_removed} />
            <Stat label="Parents expanded" value={final.context_stats.parents_expanded} />
          </div>}
          {final.citations.map((c) => (
            <div key={c.index} className="chunk-card" style={{ marginTop: 8 }}>
              <div style={{ display: 'flex', gap: 6, marginBottom: 6 }}>
                <span className="citation-chip">{c.index}</span>
                <span className="badge badge--accent">{c.source_doc}</span>
                {c.page_number ? <span className="badge badge--neutral">p.{c.page_number}</span> : null}
              </div>
              <p style={{ fontSize: 12 }}>{c.excerpt}</p>
            </div>
          ))}
          {!final.citations.length && <p className="muted">No citations.</p>}
        </div>
      )}
    </div>
  );
};
