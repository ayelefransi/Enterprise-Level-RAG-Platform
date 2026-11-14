import React, { useState } from 'react';
import { Trash2 } from 'lucide-react';
import { api } from '@/services/api';
import { SettingsPanel } from '@/components/settings/SettingsPanel';
import { Card, useAsync } from '@/components/shared/Page';
import { useAppStore } from '@/stores/appStore';

const MemoryManager: React.FC = () => {
  const mem = useAsync(() => api.workspace.memory(), []);
  const [pref, setPref] = useState('');
  return (
    <Card title="Memory (only you can see this)" actions={
      <button className="btn btn--danger btn--sm" onClick={async () => {
        if (confirm('Delete all of your memory records in this workspace? This cannot be undone.')) {
          await api.workspace.deleteAllMemory(); mem.reload();
        }
      }}>Delete all</button>}>
      <p className="muted" style={{ fontSize: 12, marginBottom: 8 }}>
        Preferences are used only after you approve them. Conversation summaries expire after 30 days.
      </p>
      <div style={{ display: 'flex', gap: 6, marginBottom: 10 }}>
        <input className="input input--sm" placeholder="Add a preference, e.g. 'Answer with bullet points'" value={pref}
          onChange={(e) => setPref(e.target.value)} />
        <button className="btn btn--primary btn--sm" onClick={async () => {
          if (pref.trim()) { await api.workspace.addMemory('preference', pref.trim()); setPref(''); mem.reload(); }
        }}>Add</button>
      </div>
      <table className="table"><thead><tr><th>Kind</th><th>Content</th><th>Approved</th><th>Expires</th><th /></tr></thead>
        <tbody>{(mem.data || []).map((m: any) => (
          <tr key={m.id}><td>{m.kind}</td><td className="clip" title={m.content}>{m.content}</td>
            <td><input type="checkbox" checked={m.approved} aria-label="Approved"
              onChange={async (e) => { await api.workspace.approveMemory(m.id, e.target.checked); mem.reload(); }} /></td>
            <td>{m.expires_at ? new Date(m.expires_at).toLocaleDateString() : 'never'}</td>
            <td><button className="btn btn--ghost btn--sm" aria-label="Delete memory"
              onClick={async () => { await api.workspace.deleteMemory(m.id); mem.reload(); }}><Trash2 size={12} /></button></td></tr>))}
        </tbody></table>
      {!mem.data?.length && <p className="muted">No memory stored.</p>}
    </Card>
  );
};

const WorkspaceAdmin: React.FC = () => {
  const [name, setName] = useState('');
  const setWorkspaceId = useAppStore((s) => s.setWorkspaceId);
  return (
    <Card title="Workspaces">
      <p className="muted" style={{ fontSize: 12, marginBottom: 8 }}>Documents, runs, memory and agent settings are isolated per workspace.</p>
      <div style={{ display: 'flex', gap: 6 }}>
        <input className="input input--sm" placeholder="New workspace name" value={name} onChange={(e) => setName(e.target.value)} />
        <button className="btn btn--primary btn--sm" onClick={async () => {
          if (!name.trim()) return;
          const ws = await api.workspace.create(name.trim()); setName(''); setWorkspaceId(ws.id);
        }}>Create & switch</button>
      </div>
    </Card>
  );
};

export const SettingsPage: React.FC = () => (
  <div style={{ display: 'flex', flexDirection: 'column', height: '100%', overflowY: 'auto' }}>
    <SettingsPanel />
    <div style={{ padding: '0 20px 20px', display: 'flex', flexDirection: 'column', gap: 16 }}>
      <WorkspaceAdmin />
      <MemoryManager />
    </div>
  </div>
);
