import React from 'react';
import { useAppStore } from '@/stores/appStore';
import { api } from '@/services/api';
import { motion, AnimatePresence } from 'framer-motion';
import {
  MessageSquare, FileText, BarChart3, Settings,
  Upload, Trash2, Menu, X, Cpu, Plus, Sparkles
} from 'lucide-react';
import type { TabId } from '@/types';

const tabs: { id: TabId; label: string; icon: React.ReactNode }[] = [
  { id: 'chat', label: 'Chat', icon: <MessageSquare size={16} /> },
  { id: 'documents', label: 'Documents', icon: <FileText size={16} /> },
  { id: 'eval', label: 'Eval', icon: <BarChart3 size={16} /> },
  { id: 'settings', label: 'Settings', icon: <Settings size={16} /> },
];

export const Sidebar: React.FC = () => {
  const {
    activeTab, setActiveTab, sidebarOpen, setSidebarOpen,
    documents, removeDocument, clearMessages,
  } = useAppStore();

  const fileInputRef = React.useRef<HTMLInputElement>(null);

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files;
    if (!files) return;

    for (let i = 0; i < files.length; i++) {
      try {
        const doc = await api.documents.upload(files[i]);
        useAppStore.getState().addDocument(doc);
      } catch (err: any) {
        useAppStore.getState().setError(err.message);
      }
    }
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  const handleDelete = async (id: string) => {
    try {
      await api.documents.delete(id);
      removeDocument(id);
    } catch (err: any) {
      useAppStore.getState().setError(err.message);
    }
  };

  return (
    <aside className={`sidebar ${sidebarOpen ? 'sidebar--open' : ''}`}>
      {/* Header */}
      <div style={{
        padding: '20px',
        borderBottom: '1px solid rgba(255,255,255,0.06)',
        background: 'linear-gradient(135deg, rgba(0,217,126,0.08) 0%, transparent 100%)',
      }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start' }}>
          <div>
            <h1 style={{
              fontSize: '18px', fontWeight: 800,
              background: 'linear-gradient(135deg, #00D97E, #34d399)',
              WebkitBackgroundClip: 'text', WebkitTextFillColor: 'transparent',
              display: 'flex', alignItems: 'center', gap: '8px',
            }}>
              <Cpu size={20} />
              RAG Platform
            </h1>
            <p style={{ fontSize: '11px', color: 'rgba(255,255,255,0.4)', marginTop: '4px' }}>
              Next-Level Document Intelligence
            </p>
          </div>
          <button
            onClick={() => setSidebarOpen(false)}
            style={{
              background: 'none', border: 'none', color: 'rgba(255,255,255,0.4)',
              cursor: 'pointer', padding: '4px', display: 'none',
            }}
            className="mobile-only"
          >
            <X size={20} />
          </button>
        </div>
      </div>

      {/* Tab Navigation */}
      <div style={{ padding: '12px 16px' }}>
        <div style={{
          display: 'flex', flexDirection: 'column', gap: '2px',
        }}>
          {tabs.map((tab) => (
            <button
              key={tab.id}
              onClick={() => {
                setActiveTab(tab.id);
                setSidebarOpen(false);
              }}
              style={{
                display: 'flex', alignItems: 'center', gap: '10px',
                padding: '10px 14px', borderRadius: '10px',
                fontSize: '13px', fontWeight: activeTab === tab.id ? 600 : 500,
                color: activeTab === tab.id ? '#00D97E' : 'rgba(255,255,255,0.5)',
                background: activeTab === tab.id ? 'rgba(0,217,126,0.1)' : 'transparent',
                border: 'none', cursor: 'pointer', textAlign: 'left',
                transition: 'all 150ms ease',
              }}
            >
              {tab.icon}
              {tab.label}
            </button>
          ))}
        </div>
      </div>

      <div style={{ height: '1px', background: 'rgba(255,255,255,0.06)', margin: '0 16px' }} />

      {/* Knowledge Base */}
      <div style={{ flex: 1, overflow: 'auto', padding: '16px' }}>
        <div style={{
          display: 'flex', justifyContent: 'space-between', alignItems: 'center',
          marginBottom: '12px',
        }}>
          <h2 style={{
            fontSize: '11px', fontWeight: 600, textTransform: 'uppercase',
            letterSpacing: '0.05em', color: 'rgba(255,255,255,0.4)',
            display: 'flex', alignItems: 'center', gap: '6px',
          }}>
            <FileText size={14} style={{ color: '#00D97E' }} />
            Knowledge Base
          </h2>
          <span style={{
            fontSize: '10px', background: 'rgba(255,255,255,0.06)',
            padding: '2px 8px', borderRadius: '99px', color: 'rgba(255,255,255,0.4)',
          }}>
            {documents.length} files
          </span>
        </div>

        {/* Document List */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '6px', marginBottom: '12px' }}>
          <AnimatePresence>
            {documents.map((doc) => (
              <motion.div
                key={doc.id}
                initial={{ opacity: 0, x: -10 }}
                animate={{ opacity: 1, x: 0 }}
                exit={{ opacity: 0, x: -10 }}
                style={{
                  display: 'flex', alignItems: 'center', justifyContent: 'space-between',
                  padding: '8px 10px', borderRadius: '8px',
                  background: 'rgba(255,255,255,0.04)',
                  border: '1px solid rgba(255,255,255,0.06)',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: '8px', overflow: 'hidden' }}>
                  <div style={{
                    width: '30px', height: '30px', borderRadius: '8px',
                    background: 'rgba(0,217,126,0.1)',
                    display: 'flex', alignItems: 'center', justifyContent: 'center',
                    flexShrink: 0,
                  }}>
                    <FileText size={14} style={{ color: '#00D97E' }} />
                  </div>
                  <div style={{ overflow: 'hidden' }}>
                    <p style={{
                      fontSize: '12px', fontWeight: 500, color: 'rgba(255,255,255,0.8)',
                      overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap',
                    }}>
                      {doc.name}
                    </p>
                    <p style={{ fontSize: '10px', color: 'rgba(255,255,255,0.3)' }}>
                      {doc.chunk_count} chunks · {doc.token_count.toLocaleString()} tokens
                    </p>
                  </div>
                </div>
                <button
                  onClick={() => handleDelete(doc.id)}
                  style={{
                    background: 'none', border: 'none',
                    color: 'rgba(255,255,255,0.3)', cursor: 'pointer',
                    padding: '4px', borderRadius: '4px',
                  }}
                >
                  <Trash2 size={14} />
                </button>
              </motion.div>
            ))}
          </AnimatePresence>

          {documents.length === 0 && (
            <div style={{
              textAlign: 'center', padding: '24px',
              border: '1px dashed rgba(255,255,255,0.1)',
              borderRadius: '12px', background: 'rgba(255,255,255,0.02)',
            }}>
              <Upload size={24} style={{ color: 'rgba(255,255,255,0.2)', margin: '0 auto 8px' }} />
              <p style={{ fontSize: '12px', color: 'rgba(255,255,255,0.3)' }}>
                No documents uploaded
              </p>
              <p style={{ fontSize: '10px', color: 'rgba(255,255,255,0.2)', marginTop: '4px' }}>
                Upload PDF, DOCX, HTML, MD, CSV
              </p>
            </div>
          )}
        </div>

        {/* Upload Button */}
        <input
          type="file"
          ref={fileInputRef}
          onChange={handleUpload}
          multiple
          accept=".pdf,.docx,.html,.htm,.md,.txt,.csv,.json"
          style={{ display: 'none' }}
        />
        <button
          onClick={() => fileInputRef.current?.click()}
          style={{
            width: '100%', display: 'flex', alignItems: 'center',
            justifyContent: 'center', gap: '8px',
            padding: '10px', borderRadius: '10px',
            background: 'linear-gradient(135deg, #00D97E, #059669)',
            color: 'white', border: 'none', cursor: 'pointer',
            fontSize: '13px', fontWeight: 600,
            boxShadow: '0 4px 12px rgba(0,217,126,0.3)',
            transition: 'all 150ms ease',
          }}
        >
          <Upload size={16} />
          Upload Documents
        </button>
      </div>

      {/* Footer */}
      <div style={{
        padding: '12px 16px',
        borderTop: '1px solid rgba(255,255,255,0.06)',
      }}>
        <button
          onClick={() => { clearMessages(); setSidebarOpen(false); }}
          style={{
            width: '100%', display: 'flex', alignItems: 'center',
            justifyContent: 'center', gap: '8px',
            padding: '8px', borderRadius: '8px',
            background: 'transparent', color: 'rgba(255,255,255,0.4)',
            border: '1px solid rgba(255,255,255,0.06)',
            cursor: 'pointer', fontSize: '12px', fontWeight: 500,
            transition: 'all 150ms ease',
          }}
        >
          <Plus size={14} />
          New Chat Session
        </button>
      </div>
    </aside>
  );
};
