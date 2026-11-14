/* API client for the backend. Every request carries the selected workspace. */
import type { AgentFinal, AgentEvent, AgentQuery } from '@/types/agents';

const API_BASE = '/api';

let workspaceId: string | null = null;
try { workspaceId = localStorage.getItem('rag.workspace'); } catch { /* storage unavailable */ }

export function setWorkspace(id: string | null) {
  workspaceId = id;
  try { id ? localStorage.setItem('rag.workspace', id) : localStorage.removeItem('rag.workspace'); } catch { /* ignore */ }
}

function headers(extra?: HeadersInit): HeadersInit {
  const h: Record<string, string> = { 'Content-Type': 'application/json' };
  if (workspaceId) h['X-Workspace-Id'] = workspaceId;
  return { ...h, ...(extra as Record<string, string>) };
}

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, { ...options, headers: headers(options?.headers) });
  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: response.statusText }));
    throw new Error(typeof error.detail === 'string' ? error.detail : `API error: ${response.status}`);
  }
  return response.json();
}

const post = <T>(path: string, body?: unknown) =>
  request<T>(path, { method: 'POST', body: body === undefined ? undefined : JSON.stringify(body) });
const put = <T>(path: string, body: unknown) => request<T>(path, { method: 'PUT', body: JSON.stringify(body) });
const del = <T>(path: string) => request<T>(path, { method: 'DELETE' });

export interface StreamHandlers {
  onMeta?: (m: { run_id: string; correlation_id: string }) => void;
  onEvent?: (e: AgentEvent) => void;
  onToken?: (delta: string) => void;
}

/** POST + server-sent events over fetch (EventSource cannot POST). */
async function streamQuery(body: AgentQuery, h: StreamHandlers, signal?: AbortSignal): Promise<AgentFinal> {
  const res = await fetch(`${API_BASE}/agents/query/stream`, {
    method: 'POST', headers: headers(), body: JSON.stringify(body), signal,
  });
  if (!res.ok || !res.body) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'stream failed');
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let final: AgentFinal | null = null;
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let idx;
    while ((idx = buffer.indexOf('\n\n')) >= 0) {
      const chunk = buffer.slice(0, idx);
      buffer = buffer.slice(idx + 2);
      const ev = /^event: (.*)$/m.exec(chunk)?.[1];
      const dataLine = /^data: (.*)$/m.exec(chunk)?.[1];
      if (!ev || dataLine === undefined) continue;
      const data = JSON.parse(dataLine);
      if (ev === 'meta') h.onMeta?.(data);
      else if (ev === 'agent') h.onEvent?.(data);
      else if (ev === 'token') h.onToken?.(data.delta);
      else if (ev === 'final') final = data;
      else if (ev === 'error') throw new Error(data.detail);
    }
  }
  if (!final) throw new Error('stream ended without a final answer');
  return final;
}

export const api = {
  documents: {
    list: (collectionId?: string) =>
      request<any[]>(`/documents/${collectionId ? `?collection_id=${encodeURIComponent(collectionId)}` : ''}`),
    get: (id: string) => request<any>(`/documents/${id}`),
    delete: (id: string) => del<any>(`/documents/${id}`),
    upload: async (file: File, collectionId?: string) => {
      const formData = new FormData();
      formData.append('file', file);
      if (collectionId) formData.append('collection_id', collectionId);
      const h: Record<string, string> = {};
      if (workspaceId) h['X-Workspace-Id'] = workspaceId;
      const response = await fetch(`${API_BASE}/documents/upload`, { method: 'POST', body: formData, headers: h });
      if (!response.ok) {
        const error = await response.json().catch(() => ({ detail: 'Upload failed' }));
        throw new Error(error.detail);
      }
      return response.json();
    },
    stats: () => request<any>('/documents/stats/summary'),
  },

  query: {
    send: (query: string, language: string = 'en') => post<any>('/query/', { query, language }),
    getTrace: (traceId: string) => request<any>(`/query/trace/${traceId}`),
  },

  agents: {
    query: (body: AgentQuery) => post<AgentFinal>('/agents/query', body),
    stream: streamQuery,
    cancel: (runId: string) => post<any>(`/agents/runs/${runId}/cancel`),
    runs: (workflow?: string) => request<any[]>(`/agents/runs${workflow ? `?workflow=${workflow}` : ''}`),
    run: (runId: string) => request<any>(`/agents/runs/${runId}`),
    feedback: (runId: string, rating: 1 | -1, comment = '') => post<any>(`/agents/runs/${runId}/feedback`, { rating, comment }),
    list: () => request<any[]>('/agents'),
    updateConfig: (agentId: string, cfg: unknown) => put<any>(`/agents/${agentId}/config`, cfg),
    resetConfig: (agentId: string) => del<any>(`/agents/${agentId}/config`),
    tools: () => request<any[]>('/agents/meta/tools'),
    workflows: () => request<Record<string, { nodes: string[]; edges: any[] }>>('/agents/meta/workflows'),
  },

  workspace: {
    me: () => request<any>('/me'),
    create: (name: string) => post<any>('/workspaces', { name }),
    collections: () => request<any[]>('/collections'),
    createCollection: (name: string, description = '') => post<any>('/collections', { name, description }),
    deleteCollection: (id: string) => del<any>(`/collections/${id}`),
    collectionDocuments: (id: string) => request<string[]>(`/collections/${id}/documents`),
    setCollectionDocuments: (id: string, document_ids: string[]) => put<any>(`/collections/${id}/documents`, { document_ids }),
    memory: () => request<any[]>('/memory'),
    addMemory: (kind: string, content: string) => post<any>('/memory', { kind, content, approved: true }),
    approveMemory: (id: string, approved: boolean) =>
      request<any>(`/memory/${id}`, { method: 'PATCH', body: JSON.stringify({ approved }) }),
    deleteMemory: (id: string) => del<any>(`/memory/${id}`),
    deleteAllMemory: () => del<any>('/memory'),
    conversations: () => request<any[]>('/conversations'),
    playground: (body: unknown) => post<any>('/retrieval/playground', body),
    knowledgeGraph: () => request<any>('/knowledge-graph'),
    analytics: () => request<any>('/analytics/summary'),
  },

  settings: {
    getProviders: () => request<any>('/settings/providers'),
    updateKey: (provider: string, key: string) => post<any>(`/settings/providers/${provider}/key`, { key }),
    testProvider: (provider: string) => post<any>(`/settings/providers/${provider}/test`),
    getPipeline: () => request<any>('/settings/pipeline'),
    updatePipeline: (config: Record<string, unknown>) => post<any>('/settings/pipeline', config),
    updatePriority: (priority: string[]) => post<any>('/settings/providers/priority', { priority }),
  },

  eval: {
    getPairs: () => request<any[]>('/eval/pairs'),
    addPair: (pair: { question: string; expected_answer: string; expected_sources: string[]; workflow?: string }) =>
      post<any>('/eval/pairs', pair),
    deletePair: (id: string) => del<any>(`/eval/pairs/${id}`),
    run: (workflow?: string) => post<any>(`/eval/run${workflow ? `?workflow=${workflow}` : ''}`),
    getRuns: () => request<any[]>('/eval/runs'),
    online: () => request<any[]>('/eval/online'),
  },

  health: () => request<any>('/health'),
};
