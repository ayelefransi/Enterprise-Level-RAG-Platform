import React, { useState } from 'react';
import { api } from '@/services/api';
import { Card, Page, useAsync } from '@/components/shared/Page';
import { Json, Stat } from '@/components/agents/RunInspector';
import { useAppStore } from '@/stores/appStore';

const PROVIDERS = ['', 'gemini', 'groq', 'openrouter', 'huggingface'];

export const AgentStudio: React.FC = () => {
  const agents = useAsync(() => api.agents.list(), []);
  const [selected, setSelected] = useState<string>('supervisor');
  const agent = (agents.data || []).find((a: any) => a.id === selected);
  return (
    <Page title="Agent Studio" subtitle="Responsibilities, contracts, models, limits and health of every agent">
      <div className="split">
        <div className="list">
          {(agents.data || []).map((a: any) => (
            <button key={a.id} className={`list-item ${selected === a.id ? 'list-item--active' : ''}`} onClick={() => setSelected(a.id)}>
              <span className={`health-dot health-dot--${a.stats.health}`} />
              <span style={{ flex: 1, textAlign: 'left' }}>{a.name}</span>
              {!a.config.enabled && <span className="badge badge--neutral">off</span>}
            </button>
          ))}
          {agents.error && <p className="alert alert--danger">{agents.error}</p>}
        </div>
        <div>{agent ? <AgentEditor key={agent.id} agent={agent} onSaved={agents.reload} /> : <p className="muted">Loading…</p>}</div>
      </div>
    </Page>
  );
};

const AgentEditor: React.FC<{ agent: any; onSaved: () => void }> = ({ agent, onSaved }) => {
  const [cfg, setCfg] = useState<any>(agent.config);
  const [msg, setMsg] = useState<string | null>(null);
  const openRun = useAppStore((s) => s.openRun);
  const history = useAsync(() => api.agents.runs(), []);
  const save = async () => {
    try { await api.agents.updateConfig(agent.id, cfg); setMsg('Saved'); onSaved(); }
    catch (e: any) { setMsg(e.message); }
  };
  const reset = async () => { await api.agents.resetConfig(agent.id); onSaved(); setMsg('Reset to defaults'); };
  const set = (k: string, v: unknown) => setCfg({ ...cfg, [k]: v });
  const setParam = (k: string, v: string) => setCfg({ ...cfg, params: { ...cfg.params, [k]: Number(v) } });
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <Card title={agent.name}>
        <p>{agent.responsibility}</p>
        {agent.fallback && <p className="muted" style={{ marginTop: 6 }}><b>Fallback:</b> {agent.fallback}</p>}
        <div className="stat-grid" style={{ marginTop: 12 }}>
          <Stat label="Health" value={agent.stats.health} />
          <Stat label="Executions" value={agent.stats.executions} />
          <Stat label="Avg latency" value={`${agent.stats.avg_latency_ms} ms`} />
          <Stat label="Fail/fallback rate" value={agent.stats.failure_or_fallback_rate ?? '—'} />
          <Stat label="Tokens" value={agent.stats.tokens} />
          <Stat label="Model tier" value={agent.model_tier} />
        </div>
      </Card>
      <Card title="Contract">
        <div className="grid grid--2">
          <div><h4 className="section-title">Input (state fields)</h4>{agent.input_fields.map((f: string) => <code key={f} className="pill">{f}</code>)}</div>
          <div><h4 className="section-title">Output ({agent.output_schema})</h4>{agent.output_fields.map((f: string) => <code key={f} className="pill">{f}</code>)}</div>
        </div>
      </Card>
      <Card title="Configuration" actions={<div style={{ display: 'flex', gap: 6 }}>
        <button className="btn btn--ghost btn--sm" onClick={reset}>Reset</button>
        <button className="btn btn--primary btn--sm" onClick={save}>Save</button></div>}>
        <div className="form-grid">
          <label>Enabled <input type="checkbox" checked={cfg.enabled} disabled={!agent.optional}
            onChange={(e) => set('enabled', e.target.checked)} />{!agent.optional && <span className="muted"> (required)</span>}</label>
          {agent.uses_llm && <>
            <label>Provider <select className="select" value={cfg.provider || ''} onChange={(e) => set('provider', e.target.value || null)}>
              {PROVIDERS.map((p) => <option key={p} value={p}>{p || 'auto (priority order)'}</option>)}</select></label>
            <label>Model <input className="input input--sm" value={cfg.model || ''} placeholder="tier default"
              onChange={(e) => set('model', e.target.value || null)} /></label>
            <label>Temperature <input className="input input--sm" type="number" step="0.1" min="0" max="2" value={cfg.temperature}
              onChange={(e) => set('temperature', Number(e.target.value))} /></label>
            <label>Max tokens <input className="input input--sm" type="number" value={cfg.max_tokens}
              onChange={(e) => set('max_tokens', Number(e.target.value))} /></label>
          </>}
          <label>Timeout (s) <input className="input input--sm" type="number" value={cfg.timeout_s ?? ''} placeholder={String(agent.timeout_s)}
            onChange={(e) => set('timeout_s', e.target.value ? Number(e.target.value) : null)} /></label>
          <label>Max retries <input className="input input--sm" type="number" min="0" max="5" value={cfg.max_retries}
            onChange={(e) => set('max_retries', Number(e.target.value))} /></label>
          {Object.entries(cfg.params || {}).map(([k, v]) => (
            <label key={k}>{k} <input className="input input--sm" type="number" value={String(v)} onChange={(e) => setParam(k, e.target.value)} /></label>
          ))}
        </div>
        {agent.tools.length > 0 && <>
          <h4 className="section-title">Tools</h4>
          <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>{agent.tools.map((t: string) => {
            const on = cfg.tools == null || cfg.tools.includes(t);
            return <label key={t} className="toggle-label"><input type="checkbox" checked={on} onChange={(e) => {
              const cur: string[] = cfg.tools ?? agent.tools;
              set('tools', e.target.checked ? [...cur, t] : cur.filter((x) => x !== t));
            }} /> <code>{t}</code></label>;
          })}</div>
        </>}
        {msg && <p className="muted" style={{ marginTop: 8 }}>{msg}</p>}
      </Card>
      <Card title="Recent runs (workspace)">
        <table className="table"><tbody>{(history.data || []).slice(0, 6).map((r: any) => (
          <tr key={r.id} className="clickable" onClick={() => openRun(r.id)}><td className="clip">{r.query}</td><td>{r.workflow}</td><td>{r.status}</td></tr>))}
        </tbody></table>
      </Card>
      <details><summary className="section-title">Raw spec</summary><Json value={agent} /></details>
    </div>
  );
};
