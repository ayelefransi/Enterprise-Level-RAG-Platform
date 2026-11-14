import React, { useEffect, useRef, useState } from 'react';
import {
  LayoutDashboard, MessageSquare, Bot, Network, FileText, FolderTree, SearchCode, FlaskConical, Share2,
  BarChart3, LineChart, Settings, Upload, X, Cpu,
} from 'lucide-react';
import { useAppStore } from '@/stores/appStore';
import { api } from '@/services/api';
import type { TabId } from '@/types';

const NAV: { id: TabId; label: string; icon: React.ReactNode }[] = [
  { id: 'overview', label: 'Overview', icon: <LayoutDashboard size={16} /> },
  { id: 'chat', label: 'AI Chat', icon: <MessageSquare size={16} /> },
  { id: 'studio', label: 'Agent Studio', icon: <Bot size={16} /> },
  { id: 'explorer', label: 'Execution Explorer', icon: <Network size={16} /> },
  { id: 'documents', label: 'Document Library', icon: <FileText size={16} /> },
  { id: 'collections', label: 'Knowledge Collections', icon: <FolderTree size={16} /> },
  { id: 'playground', label: 'Retrieval Playground', icon: <SearchCode size={16} /> },
  { id: 'research', label: 'Research Workspace', icon: <FlaskConical size={16} /> },
  { id: 'graph', label: 'Knowledge Graph', icon: <Share2 size={16} /> },
  { id: 'eval', label: 'Evaluation Center', icon: <BarChart3 size={16} /> },
  { id: 'analytics', label: 'Analytics', icon: <LineChart size={16} /> },
  { id: 'settings', label: 'Settings', icon: <Settings size={16} /> },
];

export const Sidebar: React.FC = () => {
  const { activeTab, setActiveTab, sidebarOpen, setSidebarOpen, documents, addDocument, setError,
    workspaceId, setWorkspaceId } = useAppStore();
  const [me, setMe] = useState<any>(null);
  const [uploading, setUploading] = useState(0);
  const fileRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    api.workspace.me().then((m) => {
      setMe(m);
      if (!workspaceId || !m.workspaces.some((w: any) => w.id === workspaceId)) setWorkspaceId(m.workspace_id);
    }).catch(() => {});
  }, [workspaceId, setWorkspaceId]);

  const upload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(e.target.files || []);
    setUploading(files.length);
    for (const f of files) {
      try { addDocument(await api.documents.upload(f)); } catch (err: any) { setError(err.message); }
      setUploading((n) => n - 1);
    }
    if (fileRef.current) fileRef.current.value = '';
  };

  return (
    <aside className={`sidebar ${sidebarOpen ? 'sidebar--open' : ''}`}>
      <div className="sidebar__brand">
        <div>
          <h1><Cpu size={18} /> RAG Agents</h1>
          <p>Multi-agent knowledge intelligence</p>
        </div>
        <button className="sidebar__close" onClick={() => setSidebarOpen(false)} aria-label="Close navigation"><X size={18} /></button>
      </div>

      {me && (
        <div className="sidebar__workspace">
          <label htmlFor="ws-select">Workspace</label>
          <select id="ws-select" value={workspaceId || ''} onChange={(e) => setWorkspaceId(e.target.value)}>
            {me.workspaces.map((w: any) => <option key={w.id} value={w.id}>{w.name} ({w.role})</option>)}
          </select>
        </div>
      )}

      <nav className="sidebar__nav">
        {NAV.map((t) => (
          <button key={t.id} className={`nav-item ${activeTab === t.id ? 'nav-item--active' : ''}`}
            onClick={() => { setActiveTab(t.id); setSidebarOpen(false); }}>
            {t.icon}<span>{t.label}</span>
          </button>
        ))}
      </nav>

      <div className="sidebar__footer">
        <span>{documents.length} document(s){uploading > 0 ? ` · uploading ${uploading}…` : ''}</span>
        <input type="file" ref={fileRef} onChange={upload} multiple accept=".pdf,.docx,.html,.htm,.md,.txt,.csv,.json" hidden />
        <button className="btn btn--primary btn--sm" style={{ width: '100%' }} onClick={() => fileRef.current?.click()}>
          <Upload size={14} /> Upload documents
        </button>
      </div>
    </aside>
  );
};
