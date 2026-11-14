import React, { useEffect, useState } from 'react';
import { RefreshCw } from 'lucide-react';
import { api } from '@/services/api';
import { useAppStore } from '@/stores/appStore';
import { Card, Page, useAsync } from '@/components/shared/Page';
import { RunTrace } from '@/components/agents/RunInspector';
import { WORKFLOW_LABELS } from '@/types/agents';

export const ExecutionExplorer: React.FC = () => {
  const { explorerRunId, openRun } = useAppStore();
  const [filter, setFilter] = useState('');
  const runs = useAsync(() => api.agents.runs(filter || undefined), [filter]);
  const [detail, setDetail] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    const id = explorerRunId || runs.data?.[0]?.id;
    if (!id) return;
    setErr(null);
    api.agents.run(id).then(setDetail).catch((e) => setErr(e.message));
  }, [explorerRunId, runs.data]);

  return (
    <Page title="Agent Execution Explorer" subtitle="Every agent, tool call, routing decision and parallel branch of a run"
      actions={<>
        <select className="select" value={filter} onChange={(e) => setFilter(e.target.value)}>
          <option value="">All workflows</option>
          {Object.entries(WORKFLOW_LABELS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
        </select>
        <button className="btn btn--ghost btn--sm" onClick={runs.reload}><RefreshCw size={14} /></button></>}>
      <div className="split">
        <div className="list">
          {(runs.data || []).map((r: any) => (
            <button key={r.id} className={`list-item list-item--stack ${detail?.run?.id === r.id ? 'list-item--active' : ''}`}
              onClick={() => openRun(r.id)}>
              <span className="clip" style={{ fontWeight: 600 }}>{r.query}</span>
              <span className="muted" style={{ fontSize: 11 }}>{r.workflow || '—'} · {r.status} · {Math.round(r.latency_ms)} ms · {new Date(r.created_at).toLocaleString()}</span>
            </button>
          ))}
          {!runs.data?.length && <p className="muted">No runs recorded yet.</p>}
        </div>
        <div>
          {err && <div className="alert alert--danger">{err}</div>}
          {detail ? (
            <Card title={detail.run.query}>
              <RunTrace final={detail.final} />
              {detail.final.answer && <details style={{ marginTop: 12 }}><summary className="section-title">Final answer</summary>
                <p style={{ whiteSpace: 'pre-wrap' }}>{detail.final.answer}</p></details>}
            </Card>
          ) : <p className="muted">Select a run.</p>}
        </div>
      </div>
    </Page>
  );
};
