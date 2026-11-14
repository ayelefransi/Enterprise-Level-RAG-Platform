import React from 'react';
import { api } from '@/services/api';
import { useAppStore } from '@/stores/appStore';
import { Card, Page, useAsync } from '@/components/shared/Page';
import { Stat } from '@/components/agents/RunInspector';
import { WORKFLOW_LABELS } from '@/types/agents';

export const OverviewPage: React.FC = () => {
  const { setActiveTab, openRun } = useAppStore();
  const health = useAsync(() => api.health(), []);
  const stats = useAsync(() => api.documents.stats(), []);
  const analytics = useAsync(() => api.workspace.analytics(), []);
  const runs = useAsync(() => api.agents.runs(), []);
  const a = analytics.data;
  const totalRuns = (a?.workflows || []).reduce((s: number, w: any) => s + w.runs, 0);
  const passed = a?.verification?.passed || 0;

  return (
    <Page title="Overview" subtitle="Multi-agent knowledge intelligence platform">
      <div className="grid grid--4">
        <Card><Stat label="Documents" value={stats.data?.total_documents ?? '—'} /></Card>
        <Card><Stat label="Indexed chunks" value={stats.data?.total_chunks ?? '—'} /></Card>
        <Card><Stat label="Agent runs" value={totalRuns} /></Card>
        <Card><Stat label="Verification pass rate" value={totalRuns ? `${Math.round((passed / totalRuns) * 100)}%` : '—'} /></Card>
      </div>
      <div className="grid grid--2" style={{ marginTop: 16 }}>
        <Card title="System health">
          {health.data ? (
            <table className="table"><tbody>
              <tr><td>Status</td><td>{health.data.status}</td></tr>
              <tr><td>Database</td><td>{health.data.database}</td></tr>
              <tr><td>Vector store</td><td>{health.data.vector_backend}</td></tr>
              <tr><td>LLM providers</td><td>{health.data.providers_available.length ? health.data.providers_available.join(', ')
                : <span className="muted">none configured — agents use deterministic fallbacks</span>}</td></tr>
            </tbody></table>
          ) : <p className="muted">{health.error || 'Loading…'}</p>}
        </Card>
        <Card title="Workflows">
          <table className="table"><thead><tr><th>Workflow</th><th>Runs</th><th>Avg latency</th></tr></thead>
            <tbody>{Object.entries(WORKFLOW_LABELS).map(([k, label]) => {
              const w = (a?.workflows || []).find((x: any) => x.workflow === k);
              return <tr key={k}><td>{label}</td><td>{w?.runs || 0}</td><td>{w ? `${Math.round(w.avg_latency_ms)} ms` : '—'}</td></tr>;
            })}</tbody></table>
        </Card>
      </div>
      <Card title="Recent runs" style={{ marginTop: 16 }}
        actions={<button className="btn btn--primary btn--sm" onClick={() => setActiveTab('chat')}>Ask a question</button>}>
        <table className="table"><thead><tr><th>Query</th><th>Workflow</th><th>Status</th><th>Verification</th><th>Latency</th></tr></thead>
          <tbody>{(runs.data || []).slice(0, 8).map((r: any) => (
            <tr key={r.id} className="clickable" onClick={() => openRun(r.id)}>
              <td className="clip">{r.query}</td><td>{r.workflow || '—'}</td><td>{r.status}</td>
              <td>{r.verification_status || '—'}</td><td>{Math.round(r.latency_ms)} ms</td></tr>))}
          </tbody></table>
        {!runs.data?.length && <p className="muted">No runs yet.</p>}
      </Card>
    </Page>
  );
};
