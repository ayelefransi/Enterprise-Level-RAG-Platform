import { create } from 'zustand';
import type { Message, DocumentStatus, PipelineTrace, TabId, Language } from '@/types';
import type { AgentFinal } from '@/types/agents';
import { setWorkspace } from '@/services/api';

const newId = () => crypto.randomUUID();

interface AppState {
  // Navigation
  activeTab: TabId;
  setActiveTab: (tab: TabId) => void;

  // Language
  language: Language;
  setLanguage: (lang: Language) => void;

  // Sidebar
  sidebarOpen: boolean;
  setSidebarOpen: (open: boolean) => void;

  // Documents
  documents: DocumentStatus[];
  setDocuments: (docs: DocumentStatus[]) => void;
  addDocument: (doc: DocumentStatus) => void;
  removeDocument: (id: string) => void;
  updateDocument: (id: string, updates: Partial<DocumentStatus>) => void;

  // Messages
  messages: Message[];
  addMessage: (msg: Message) => void;
  clearMessages: () => void;

  // Loading
  isLoading: boolean;
  setLoading: (loading: boolean) => void;

  // Error
  error: string | null;
  setError: (error: string | null) => void;

  // Active trace (for inspector panel)
  activeTrace: PipelineTrace | null;
  setActiveTrace: (trace: PipelineTrace | null) => void;

  // Inspector panel
  inspectorOpen: boolean;
  setInspectorOpen: (open: boolean) => void;

  // Multi-agent
  updateMessage: (id: string, updates: Partial<Message>) => void;
  explorerRunId: string | null;
  openRun: (runId: string) => void;
  agentTrace: AgentFinal | null;
  setAgentTrace: (t: AgentFinal | null) => void;
  conversationId: string;
  newConversation: () => void;
  workspaceId: string | null;
  setWorkspaceId: (id: string | null) => void;
}

export const useAppStore = create<AppState>((set) => ({
  activeTab: 'overview',
  setActiveTab: (tab) => set({ activeTab: tab }),

  language: 'en',
  setLanguage: (language) => set({ language }),

  sidebarOpen: false,
  setSidebarOpen: (sidebarOpen) => set({ sidebarOpen }),

  documents: [],
  setDocuments: (documents) => set({ documents }),
  addDocument: (doc) => set((s) => ({ documents: [...s.documents, doc] })),
  removeDocument: (id) => set((s) => ({ documents: s.documents.filter((d) => d.id !== id) })),
  updateDocument: (id, updates) =>
    set((s) => ({
      documents: s.documents.map((d) => (d.id === id ? { ...d, ...updates } : d)),
    })),

  messages: [
    {
      id: 'welcome',
      role: 'assistant',
      content:
        "Welcome to the RAG Platform! Upload documents in the sidebar, then ask questions. Every answer shows the full pipeline trace — see exactly how your question was processed.",
      timestamp: Date.now(),
    },
  ],
  addMessage: (msg) => set((s) => ({ messages: [...s.messages, msg] })),
  clearMessages: () =>
    set({
      conversationId: newId(),
      messages: [
        {
          id: 'welcome',
          role: 'assistant',
          content: 'Chat cleared. Ready for new questions.',
          timestamp: Date.now(),
        },
      ],
      activeTrace: null,
    }),

  isLoading: false,
  setLoading: (isLoading) => set({ isLoading }),

  error: null,
  setError: (error) => set({ error }),

  activeTrace: null,
  setActiveTrace: (activeTrace) => set({ activeTrace, agentTrace: null, inspectorOpen: !!activeTrace }),

  inspectorOpen: false,
  setInspectorOpen: (inspectorOpen) => set({ inspectorOpen }),

  updateMessage: (id, updates) =>
    set((s) => ({ messages: s.messages.map((m) => (m.id === id ? { ...m, ...updates } : m)) })),
  explorerRunId: null,
  openRun: (runId) => set({ explorerRunId: runId, activeTab: 'explorer' }),
  agentTrace: null,
  setAgentTrace: (agentTrace) => set({ agentTrace, inspectorOpen: !!agentTrace, activeTrace: null }),
  conversationId: newId(),
  newConversation: () => set({ conversationId: newId() }),
  workspaceId: (() => { try { return localStorage.getItem('rag.workspace'); } catch { return null; } })(),
  setWorkspaceId: (workspaceId) => { setWorkspace(workspaceId); set({ workspaceId, documents: [] }); },
}));
