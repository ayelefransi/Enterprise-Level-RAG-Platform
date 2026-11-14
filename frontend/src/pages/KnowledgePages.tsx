import React, { useMemo, useState } from 'react';
import { ReactFlow, Background, Controls, type Node, type Edge } from '@xyflow/react';
import '@xyflow/react/dist/style.css';
import { Trash2, Plus, Search } from 'lucide-react';
import { api } from '@/services/api';
import { Card, Page, useAsync } from '@/components/shared/Page';

/* ---------------------------------------------------------------- Knowledge Collections */
export const CollectionsPage: React.FC = () => {
  const cols = useAsync(() => api.workspace.collections(), []);
  const docs = useAsync(() => api.documents.list(), []);
  const [name, setName] = useState('');
  const [active, setActive] = useState<string | null>(null);
  const [members, setMembers] = useState<Set<string>>(new Set());
  const [err, setErr] = useState<string | null>(null);

  const select = async (id: string) => {
    setActive(id);
    setMembers(new Set(await api.workspace.collectionDocuments(id)));
  };
  const create = async () => {
    if (!name.trim()) return;
    try { await api.workspace.createCollection(name.trim()); setName(''); cols.reload(); } catch (e: any) { setErr(e.message); }
  };
  const save = async () => {
    if (!active) return;
    await api.workspace.setCollectionDocuments(active, [...members]);
    cols.reload();
  };
  return (
    <Page title="Knowledge Collections" subtitle="Group documents to scope retrieval for chat and research">
      <div className="split">
        <div>
          <div style={{ display: 'flex', gap: 6, marginBottom: 10 }}>
            <input className="input input--sm" placeholder="New collection" value={name} onChange={(e) => setName(e.target.value)} />
            <button className="btn btn--primary btn--sm" onClick={create}><Plus size={14} /></button>
          </div>
          {err && <p className="alert alert--danger">{err}</p>}
          <div className="list">{(cols.data || []).map((c: any) => (
            <div key={c.id} className={`list-item ${active === c.id ? 'list-item--active' : ''}`} onClick={() => select(c.id)} role="button">
              <span style={{ flex: 1 }}>{c.name}</span><span className="badge badge--neutral">{c.document_count}</span>
              <button className="btn btn--ghost btn--sm" aria-label="Delete collection" onClick={async (e) => {
                e.stopPropagation(); await api.workspace.deleteCollection(c.id); if (active === c.id) setActive(null); cols.reload();
              }}><Trash2 size={12} /></button>
            </div>))}
            {!cols.data?.length && <p className="muted">No collections yet.</p>}
          </div>
        </div>
        <Card title={active ? 'Documents in collection' : 'Select a collection'}
          actions={active && <button className="btn btn--primary btn--sm" onClick={save}>Save membership</button>}>
          {active && (docs.data || []).map((d: any) => (
            <label key={d.id} className="toggle-label" style={{ display: 'flex', padding: '6px 0' }}>
              <input type="checkbox" checked={members.has(d.id)} onChange={(e) => {
                const next = new Set(members); e.target.checked ? next.add(d.id) : next.delete(d.id); setMembers(next);
              }} /> {d.name} <span className="muted">· {d.chunk_count} chunks</span>
            </label>
          ))}
        </Card>
      </div>
    </Page>
  );
};

/* ---------------------------------------------------------------- Retrieval Playground */
const ResultCol: React.FC<{ title: string; items: any[]; extra?: (e: any) => React.ReactNode }> = ({ title, items, extra }) => (
  <Card title={`${title} (${items.length})`}>
    {items.map((e, i) => (
      <div key={e.chunk_id + i} className="chunk-card" style={{ marginBottom: 8 }}>
        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 4 }}>
          <span className="badge badge--neutral">#{i + 1}</span>
          <span className="badge badge--accent">{e.source_doc}</span>
          {Object.entries(e.scores || {}).map(([k, v]) => <span key={k} className="badge badge--neutral">{k} {Number(v).toFixed(3)}</span>)}
          {extra?.(e)}
          {e.injection_flags?.length > 0 && <span className="badge badge--danger">injection?</span>}
        </div>
        <p style={{ fontSize: 12 }}>{e.text.slice(0, 260)}</p>
      </div>
    ))}
  </Card>
);

export const RetrievalPlayground: React.FC = () => {
  const [q, setQ] = useState('');
  const [topK, setTopK] = useState(8);
  const [rrfK, setRrfK] = useState(60);
  const [res, setRes] = useState<any>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const run = async (e?: React.FormEvent) => {
    e?.preventDefault();
    if (!q.trim()) return;
    setBusy(true); setErr(null);
    try { setRes(await api.workspace.playground({ query: q, top_k: topK, rrf_k: rrfK, rerank: true })); }
    catch (x: any) { setErr(x.message); } finally { setBusy(false); }
  };
  return (
    <Page title="Retrieval Playground" subtitle="Compare dense, BM25, RRF-fused and reranked results for a query">
      <form onSubmit={run} className="chat-toolbar" style={{ padding: 0, border: 0, background: 'none' }}>
        <input className="input" style={{ flex: 1, minWidth: 220 }} value={q} onChange={(e) => setQ(e.target.value)} placeholder="Query" />
        <label>top_k <input className="input input--sm" type="number" value={topK} min={1} max={50} onChange={(e) => setTopK(Number(e.target.value))} /></label>
        <label>RRF k <input className="input input--sm" type="number" value={rrfK} onChange={(e) => setRrfK(Number(e.target.value))} /></label>
        <button className="btn btn--primary" disabled={busy}><Search size={14} /> Search</button>
      </form>
      {err && <p className="alert alert--danger">{err}</p>}
      {res && <>
        <p className="muted" style={{ margin: '8px 0' }}>Rerank method: {res.rerank_method || 'n/a'}</p>
        <div className="grid grid--4">
          <ResultCol title="Dense" items={res.dense} />
          <ResultCol title="BM25" items={res.sparse} />
          <ResultCol title="Hybrid (RRF)" items={res.hybrid} />
          <ResultCol title="Reranked" items={res.reranked} extra={(e) => <span className="badge badge--accent">{e.before}→{e.after}</span>} />
        </div>
      </>}
    </Page>
  );
};

/* ---------------------------------------------------------------- Knowledge Graph */
export const KnowledgeGraphPage: React.FC = () => {
  const g = useAsync(() => api.workspace.knowledgeGraph(), []);
  const [sel, setSel] = useState<any>(null);
  const { nodes, edges } = useMemo(() => {
    const data = g.data || { nodes: [], edges: [] };
    const n = data.nodes.length || 1;
    const maxC = Math.max(1, ...data.nodes.map((x: any) => x.count));
    const nodes: Node[] = data.nodes.map((x: any, i: number) => {
      const ring = i < 12 ? 180 : 380;
      const angle = (2 * Math.PI * i) / (i < 12 ? Math.min(12, n) : Math.max(1, n - 12));
      const size = 28 + 40 * (x.count / maxC);
      return { id: x.id, position: { x: Math.cos(angle) * ring, y: Math.sin(angle) * ring }, data: { label: x.id },
        style: { width: 'auto', minWidth: size, fontSize: 11, borderRadius: 999, padding: '4px 10px',
          border: '1px solid var(--accent-500)', background: sel?.id === x.id ? 'var(--accent-100)' : 'white' } };
    });
    const edges: Edge[] = data.edges.map((e: any) => ({ id: `${e.source}|${e.target}`, source: e.source, target: e.target,
      style: { strokeWidth: Math.min(6, e.weight), stroke: 'rgba(0,0,0,0.15)' } }));
    return { nodes, edges };
  }, [g.data, sel]);
  return (
    <Page title="Knowledge Graph" subtitle={g.data ? `${g.data.method} · ${g.data.chunks_scanned} chunks scanned` : 'Entity co-occurrence across documents'}>
      <div className="split split--wide">
        <div style={{ height: 620, background: 'white', border: '1px solid var(--glass-border)', borderRadius: 12 }}>
          {g.data?.nodes?.length ? (
            <ReactFlow nodes={nodes} edges={edges} fitView proOptions={{ hideAttribution: true }}
              onNodeClick={(_, n) => setSel(g.data.nodes.find((x: any) => x.id === n.id))}>
              <Background /><Controls showInteractive={false} />
            </ReactFlow>
          ) : <div className="empty-state">{g.loading ? 'Building graph…' : 'No entities found. Upload documents first.'}</div>}
        </div>
        <Card title={sel ? sel.id : 'Entity'}>
          {sel ? <>
            <p>Mentioned in {sel.count} chunk(s)</p>
            <h4 className="section-title">Documents</h4>
            {sel.documents.map((d: string) => <div key={d} className="badge badge--accent" style={{ marginRight: 4 }}>{d}</div>)}
            <h4 className="section-title">Connected entities</h4>
            {(g.data.edges as any[]).filter((e) => e.source === sel.id || e.target === sel.id).slice(0, 15).map((e) => (
              <div key={e.source + e.target}>{e.source === sel.id ? e.target : e.source} <span className="muted">×{e.weight}</span></div>))}
          </> : <p className="muted">Click an entity.</p>}
        </Card>
      </div>
    </Page>
  );
};
