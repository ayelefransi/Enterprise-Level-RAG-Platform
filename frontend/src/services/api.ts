/* API client for the backend */

const API_BASE = '/api';

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...options?.headers },
    ...options,
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: response.statusText }));
    throw new Error(error.detail || `API error: ${response.status}`);
  }
  return response.json();
}

// Documents
export const api = {
  documents: {
    list: () => request<any[]>('/documents/'),
    get: (id: string) => request<any>(`/documents/${id}`),
    delete: (id: string) => request<any>(`/documents/${id}`, { method: 'DELETE' }),
    upload: async (file: File) => {
      const formData = new FormData();
      formData.append('file', file);
      const response = await fetch(`${API_BASE}/documents/upload`, {
        method: 'POST',
        body: formData,
      });
      if (!response.ok) {
        const error = await response.json().catch(() => ({ detail: 'Upload failed' }));
        throw new Error(error.detail);
      }
      return response.json();
    },
    stats: () => request<any>('/documents/stats/summary'),
  },

  query: {
    send: (query: string, language: string = 'en') =>
      request<any>('/query/', {
        method: 'POST',
        body: JSON.stringify({ query, language }),
      }),
    getTrace: (traceId: string) => request<any>(`/query/trace/${traceId}`),
  },

  settings: {
    getProviders: () => request<any>('/settings/providers'),
    updateKey: (provider: string, key: string) =>
      request<any>(`/settings/providers/${provider}/key`, {
        method: 'POST',
        body: JSON.stringify({ key }),
      }),
    testProvider: (provider: string) =>
      request<any>(`/settings/providers/${provider}/test`, { method: 'POST' }),
    getPipeline: () => request<any>('/settings/pipeline'),
    updatePipeline: (config: Record<string, unknown>) =>
      request<any>('/settings/pipeline', {
        method: 'POST',
        body: JSON.stringify(config),
      }),
    updatePriority: (priority: string[]) =>
      request<any>('/settings/providers/priority', {
        method: 'POST',
        body: JSON.stringify({ priority }),
      }),
  },

  eval: {
    getPairs: () => request<any[]>('/eval/pairs'),
    addPair: (pair: { question: string; expected_answer: string; expected_sources: string[] }) =>
      request<any>('/eval/pairs', {
        method: 'POST',
        body: JSON.stringify(pair),
      }),
    deletePair: (id: string) => request<any>(`/eval/pairs/${id}`, { method: 'DELETE' }),
    run: () => request<any>('/eval/run', { method: 'POST' }),
    getRuns: () => request<any[]>('/eval/runs'),
  },

  health: () => request<any>('/health'),
};
