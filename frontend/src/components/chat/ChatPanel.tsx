import React, { useEffect, useRef, useState } from 'react';
import { useAppStore } from '@/stores/appStore';
import { api } from '@/services/api';
import { motion, AnimatePresence } from 'framer-motion';
import { Send, AlertTriangle, Eye, Sparkles, User, Square, ThumbsUp, ThumbsDown, Plus, Network } from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import type { Message, Citation } from '@/types';
import type { AgentEvent, WorkflowName } from '@/types/agents';
import { WORKFLOW_LABELS } from '@/types/agents';
import { PageHeader, useAsync } from '@/components/shared/Page';
import { AGENT_NAMES, runsFromEvents } from '@/components/agents/ExecutionGraph';

export const ChatPanel: React.FC = () => {
  const { messages, addMessage, updateMessage, isLoading, setLoading, error, setError, documents,
    setActiveTrace, setAgentTrace, conversationId, clearMessages } = useAppStore();
  const [input, setInput] = useState('');
  const [workflow, setWorkflow] = useState<WorkflowName | ''>('');
  const [collection, setCollection] = useState('');
  const [model, setModel] = useState('');
  const [legacy, setLegacy] = useState(false);
  const [live, setLive] = useState<AgentEvent[]>([]);
  const [runId, setRunId] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const endRef = useRef<HTMLDivElement>(null);
  const collections = useAsync(() => api.workspace.collections(), []);

  useEffect(() => { endRef.current?.scrollIntoView({ behavior: 'smooth' }); }, [messages, isLoading, live.length]);

  const send = async (e?: React.FormEvent) => {
    e?.preventDefault();
    const q = input.trim();
    if (!q || isLoading) return;
    addMessage({ id: crypto.randomUUID(), role: 'user', content: q, timestamp: Date.now() });
    setInput(''); setLoading(true); setError(null); setLive([]);
    if (legacy) {
      try {
        const result = await api.query.send(q);
        addMessage({ id: crypto.randomUUID(), role: 'assistant', content: result.response.answer, timestamp: Date.now(),
          citations: result.response.citations, groundedness_score: result.response.overall_groundedness_score,
          provider_used: result.response.provider_used, trace_id: result.trace.id, trace: result.trace });
      } catch (err: any) { setError(err.message); } finally { setLoading(false); }
      return;
    }
    const msgId = crypto.randomUUID();
    addMessage({ id: msgId, role: 'assistant', content: '', timestamp: Date.now(), streaming: true });
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    let draft = '';
    try {
      const final = await api.agents.stream({
        query: q, conversation_id: conversationId, workflow: workflow || null,
        collection_ids: collection ? [collection] : [], model: model || null,
      }, {
        onMeta: (m) => setRunId(m.run_id),
        onEvent: (ev) => setLive((prev) => [...prev, ev]),
        onToken: (d) => { draft += d; updateMessage(msgId, { content: draft }); },
      }, ctrl.signal);
      updateMessage(msgId, {
        content: final.answer, streaming: false, agent: final, trace_id: final.run_id,
        citations: final.citations.map((c) => ({ index: c.index, chunk_id: c.chunk_id, chunk_text: c.excerpt,
          source_doc: c.source_doc, page_number: c.page_number ?? undefined, section_title: c.section_title ?? undefined,
          relevance_score: 0 })),
        groundedness_score: final.verification?.supported_ratio,
        provider_used: final.agent_runs.find((r) => r.agent_id === 'generation')?.provider || undefined,
      });
    } catch (err: any) {
      updateMessage(msgId, { content: draft || '_No answer (run stopped)._', streaming: false });
      if (err.name !== 'AbortError') setError(err.message || 'An error occurred');
    } finally {
      setLoading(false); setRunId(null); abortRef.current = null;
    }
  };

  const stop = async () => {
    if (runId) { try { await api.agents.cancel(runId); } catch { /* already finished */ } }
  };

  const liveRuns = runsFromEvents(live);
  const active = liveRuns.filter((r) => r.status === 'running');
  const route = live.find((e) => e.type === 'routing_decision')?.payload;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%' }}>
      <PageHeader title="AI Chat" subtitle={`${documents.length} document(s) · conversation ${conversationId.slice(0, 8)}`}
        actions={<button className="btn btn--ghost btn--sm" onClick={clearMessages}><Plus size={14} /> New chat</button>} />

      <div className="chat-toolbar">
        <label>Workflow
          <select className="select" value={workflow} onChange={(e) => setWorkflow(e.target.value as WorkflowName | '')} disabled={legacy}>
            <option value="">Auto (supervisor decides)</option>
            {Object.entries(WORKFLOW_LABELS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
          </select>
        </label>
        <label>Collection
          <select className="select" value={collection} onChange={(e) => setCollection(e.target.value)} disabled={legacy}>
            <option value="">All documents</option>
            {(collections.data || []).map((c: any) => <option key={c.id} value={c.id}>{c.name}</option>)}
          </select>
        </label>
        <label>Generation model
          <input className="input input--sm" placeholder="default" value={model} onChange={(e) => setModel(e.target.value)} disabled={legacy} />
        </label>
        <label className="toggle-label">
          <input type="checkbox" checked={legacy} onChange={(e) => setLegacy(e.target.checked)} /> Legacy pipeline
        </label>
      </div>

      <div className="chat-scroll">
        <div style={{ maxWidth: 760, margin: '0 auto' }}>
          <AnimatePresence>
            {messages.map((m) => <MessageBubble key={m.id} message={m} onTrace={() =>
              m.agent ? setAgentTrace(m.agent) : m.trace && setActiveTrace(m.trace)} />)}
          </AnimatePresence>

          {isLoading && !legacy && (
            <div className="glass-card agent-activity">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <strong style={{ fontSize: 12 }}><Network size={12} /> Agents working{route ? ` · ${route.workflow}` : ''}</strong>
                <button className="btn btn--ghost btn--sm" onClick={stop} disabled={!runId}><Square size={12} /> Stop</button>
              </div>
              {route?.reason && <p className="muted" style={{ fontSize: 11 }}>{route.reason}</p>}
              <div className="activity-chips">
                {liveRuns.map((r) => (
                  <span key={r.exec_id} className={`activity-chip activity-chip--${r.status}`}>
                    {AGENT_NAMES[r.agent_id] || r.agent_id}{r.parallel_group ? ' ∥' : ''}
                  </span>
                ))}
              </div>
              {active.length > 0 && <p className="muted" style={{ fontSize: 11 }}>Running: {active.map((r) => r.node).join(', ')}</p>}
            </div>
          )}
          {isLoading && legacy && <div className="glass-card agent-activity">Processing pipeline…</div>}

          {error && <div className="alert alert--danger" style={{ margin: '12px 0' }}><AlertTriangle size={16} /> {error}</div>}
          <div ref={endRef} />
        </div>
      </div>

      <div className="chat-input">
        <form onSubmit={send} style={{ maxWidth: 760, margin: '0 auto', position: 'relative' }}>
          <input type="text" value={input} onChange={(e) => setInput(e.target.value)} disabled={isLoading} className="input"
            placeholder={documents.length ? 'Ask about your documents…' : 'Upload documents to start…'}
            style={{ paddingRight: 50, borderRadius: 14 }} aria-label="Question" />
          <button type="submit" disabled={!input.trim() || isLoading} className="btn btn--primary btn--icon"
            style={{ position: 'absolute', right: 6, top: '50%', transform: 'translateY(-50%)', borderRadius: 10 }} aria-label="Send">
            <Send size={16} />
          </button>
        </form>
        <p className="muted" style={{ fontSize: 10, textAlign: 'center', marginTop: 8 }}>
          Answers are grounded in your documents and verified claim-by-claim · open the trace on any answer
        </p>
      </div>
    </div>
  );
};

const MessageBubble: React.FC<{ message: Message; onTrace: () => void }> = ({ message, onTrace }) => {
  const [hovered, setHovered] = useState<Citation | null>(null);
  const [rated, setRated] = useState<number | null>(null);
  const isUser = message.role === 'user';
  const v = message.agent?.verification;
  const unsupported = new Set((v?.claims || []).filter((c) => c.status !== 'supported').map((c) => c.claim.slice(0, 60)));

  const rate = async (r: 1 | -1) => {
    if (!message.agent) return;
    try { await api.agents.feedback(message.agent.run_id, r); setRated(r); } catch { /* ignore */ }
  };

  const content = isUser || !message.citations?.length ? (
    <div className="prose"><ReactMarkdown>{message.content || (message.streaming ? '…' : '')}</ReactMarkdown></div>
  ) : (
    <div className="prose">
      <ReactMarkdown components={{
        a: ({ href, children, ...props }) => {
          if (href?.startsWith('#cite-')) {
            const idx = parseInt(href.replace('#cite-', ''));
            const c = message.citations?.find((x) => x.index === idx);
            return <span className="citation-chip" onMouseEnter={() => c && setHovered(c)} onMouseLeave={() => setHovered(null)}
              title={c ? `${c.source_doc}${c.page_number ? `, p.${c.page_number}` : ''}` : undefined}>{idx}</span>;
          }
          return <a href={href} {...props}>{children}</a>;
        },
      }}>{message.content.replace(/\[(\d+)\]/g, '[$1](#cite-$1)')}</ReactMarkdown>
    </div>
  );

  return (
    <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.2 }}
      style={{ display: 'flex', flexDirection: isUser ? 'row-reverse' : 'row', gap: 12, marginBottom: 22 }}>
      <div className={`avatar ${isUser ? 'avatar--user' : ''}`}>{isUser ? <User size={18} /> : <Sparkles size={18} />}</div>
      <div style={{ maxWidth: '82%', minWidth: 0 }}>
        <div className={isUser ? 'bubble bubble--user' : 'glass-card bubble'} style={{ position: 'relative' }}>
          {content}
          {hovered && (
            <div className="glass-card glass-card--accent citation-pop">
              <div style={{ display: 'flex', gap: 6, marginBottom: 6, flexWrap: 'wrap' }}>
                <span className="badge badge--accent">{hovered.source_doc}</span>
                {hovered.page_number ? <span className="badge badge--neutral">Page {hovered.page_number}</span> : null}
              </div>
              <p className="mono-excerpt">{hovered.chunk_text.slice(0, 260)}…</p>
            </div>
          )}
          {v && unsupported.size > 0 && (
            <div className="alert alert--warning" style={{ marginTop: 8, fontSize: 12 }}>
              <AlertTriangle size={14} /> {unsupported.size} statement(s) not supported by the sources:
              <ul>{(v.claims || []).filter((c) => c.status !== 'supported').slice(0, 4).map((c, i) =>
                <li key={i}><b>{c.status}</b>: {c.claim.slice(0, 140)}</li>)}</ul>
            </div>
          )}
        </div>
        <div className="msg-meta">
          <span>{new Date(message.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}</span>
          {!isUser && message.agent?.workflow && <span className="badge badge--neutral">{message.agent.workflow}</span>}
          {!isUser && !!message.citations?.length && <span className="badge badge--accent">{message.citations.length} sources</span>}
          {!isUser && v && <span className={`badge ${v.status === 'passed' ? 'badge--success' : v.status === 'partial' ? 'badge--warning' : v.status === 'skipped' ? 'badge--neutral' : 'badge--danger'}`}>
            verification: {v.status} ({v.supported}/{v.claims.length})</span>}
          {!isUser && message.groundedness_score !== undefined && !v && <span className="badge badge--neutral">{Math.round(message.groundedness_score * 100)}% grounded</span>}
          {!isUser && message.provider_used && <span className="badge badge--neutral">via {message.provider_used}</span>}
          {!isUser && (message.agent || message.trace) && (
            <button onClick={onTrace} className="btn btn--ghost btn--sm"><Eye size={12} /> Trace</button>)}
          {!isUser && message.agent && (<>
            <button className="btn btn--ghost btn--sm" aria-label="Helpful" onClick={() => rate(1)} disabled={rated !== null}
              style={{ color: rated === 1 ? 'var(--success)' : undefined }}><ThumbsUp size={12} /></button>
            <button className="btn btn--ghost btn--sm" aria-label="Not helpful" onClick={() => rate(-1)} disabled={rated !== null}
              style={{ color: rated === -1 ? 'var(--danger)' : undefined }}><ThumbsDown size={12} /></button>
          </>)}
        </div>
      </div>
    </motion.div>
  );
};
