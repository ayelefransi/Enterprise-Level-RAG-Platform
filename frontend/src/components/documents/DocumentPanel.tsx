import React, { useState, useRef } from 'react';
import { useAppStore } from '@/stores/appStore';
import { api } from '@/services/api';
import { motion, AnimatePresence } from 'framer-motion';
import {
  Upload, FileText, Trash2, ChevronDown, ChevronRight,
  Hash, Clock, CheckCircle, AlertCircle, Loader
} from 'lucide-react';
import type { DocumentStatus } from '@/types';

export const DocumentPanel: React.FC = () => {
  const { documents, addDocument, removeDocument, setError } = useAppStore();
  const [dragOver, setDragOver] = useState(false);
  const [uploading, setUploading] = useState<string[]>([]);
  const [selectedDoc, setSelectedDoc] = useState<string | null>(null);
  const [docDetail, setDocDetail] = useState<any>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFiles = async (files: FileList) => {
    for (let i = 0; i < files.length; i++) {
      const file = files[i];
      setUploading(prev => [...prev, file.name]);
      try {
        const doc = await api.documents.upload(file);
        addDocument(doc);
      } catch (err: any) {
        setError(`Upload failed for ${file.name}: ${err.message}`);
      } finally {
        setUploading(prev => prev.filter(n => n !== file.name));
      }
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragOver(false);
    if (e.dataTransfer.files.length > 0) handleFiles(e.dataTransfer.files);
  };

  const handleDelete = async (id: string) => {
    try {
      await api.documents.delete(id);
      removeDocument(id);
      if (selectedDoc === id) { setSelectedDoc(null); setDocDetail(null); }
    } catch (err: any) {
      setError(err.message);
    }
  };

  const handleSelectDoc = async (id: string) => {
    if (selectedDoc === id) { setSelectedDoc(null); setDocDetail(null); return; }
    setSelectedDoc(id);
    try {
      const detail = await api.documents.get(id);
      setDocDetail(detail);
    } catch { setDocDetail(null); }
  };

  const statusIcon = (status: string) => {
    switch (status) {
      case 'indexed': return <CheckCircle size={14} style={{ color: 'var(--accent-500)' }} />;
      case 'error': return <AlertCircle size={14} style={{ color: 'var(--danger)' }} />;
      default: return <Loader size={14} className="animate-spin" style={{ color: 'var(--accent-500)' }} />;
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%' }}>
      <header style={{
        height: '56px', borderBottom: '1px solid var(--glass-border)',
        background: 'var(--glass-bg)', backdropFilter: 'blur(20px)',
        display: 'flex', alignItems: 'center', padding: '0 24px',
      }}>
        <h2 style={{ fontSize: '15px', fontWeight: 700, color: 'var(--neutral-800)' }}>
          Document Manager
        </h2>
        <span className="badge badge--neutral" style={{ marginLeft: '12px' }}>
          {documents.length} documents
        </span>
      </header>

      <div style={{ flex: 1, overflowY: 'auto', padding: '24px' }}>
        <div style={{ maxWidth: '800px', margin: '0 auto' }}>
          {/* Upload Zone */}
          <div
            className={`upload-zone ${dragOver ? 'upload-zone--drag-over' : ''}`}
            onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
            onDragLeave={() => setDragOver(false)}
            onDrop={handleDrop}
            onClick={() => fileInputRef.current?.click()}
          >
            <input
              type="file"
              ref={fileInputRef}
              onChange={(e) => e.target.files && handleFiles(e.target.files)}
              multiple
              accept=".pdf,.docx,.html,.htm,.md,.txt,.csv,.json"
              style={{ display: 'none' }}
            />
            <motion.div
              animate={dragOver ? { scale: 1.05 } : { scale: 1 }}
            >
              <Upload size={36} style={{ color: dragOver ? 'var(--accent-500)' : 'var(--neutral-300)', margin: '0 auto 12px', display: 'block' }} />
              <p style={{ fontSize: '14px', fontWeight: 600, color: 'var(--neutral-600)', marginBottom: '4px' }}>
                {dragOver ? 'Drop files here' : 'Drag & drop documents or click to browse'}
              </p>
              <p style={{ fontSize: '12px', color: 'var(--neutral-400)' }}>
                Supports PDF, DOCX, HTML, MD, TXT, CSV, JSON
              </p>
            </motion.div>
          </div>

          {/* Uploading */}
          <AnimatePresence>
            {uploading.map(name => (
              <motion.div
                key={name}
                initial={{ opacity: 0, height: 0 }}
                animate={{ opacity: 1, height: 'auto' }}
                exit={{ opacity: 0, height: 0 }}
                className="glass-card"
                style={{ marginTop: '12px', padding: '12px 16px', display: 'flex', alignItems: 'center', gap: '12px' }}
              >
                <Loader size={16} className="animate-spin" style={{ color: 'var(--accent-500)' }} />
                <div style={{ flex: 1 }}>
                  <p style={{ fontSize: '13px', fontWeight: 500 }}>{name}</p>
                  <div className="stepper" style={{ marginTop: '6px' }}>
                    {['Parse', 'Chunk', 'Embed', 'Index'].map((step, i) => (
                      <React.Fragment key={step}>
                        <div className="stepper__step stepper__step--active">{step}</div>
                        {i < 3 && <div className="stepper__connector" />}
                      </React.Fragment>
                    ))}
                  </div>
                </div>
              </motion.div>
            ))}
          </AnimatePresence>

          {/* Document List */}
          <div style={{ marginTop: '24px', display: 'flex', flexDirection: 'column', gap: '8px' }}>
            <AnimatePresence>
              {documents.map((doc) => (
                <motion.div
                  key={doc.id}
                  initial={{ opacity: 0, y: 8 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -8 }}
                  layout
                >
                  <div
                    className="glass-card"
                    style={{
                      padding: '14px 18px', cursor: 'pointer',
                      borderColor: selectedDoc === doc.id ? 'var(--accent-400)' : undefined,
                    }}
                    onClick={() => handleSelectDoc(doc.id)}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
                        <div style={{
                          width: '40px', height: '40px', borderRadius: '10px',
                          background: 'linear-gradient(135deg, var(--accent-50), var(--accent-100))',
                          display: 'flex', alignItems: 'center', justifyContent: 'center',
                        }}>
                          <FileText size={18} style={{ color: 'var(--accent-600)' }} />
                        </div>
                        <div>
                          <p style={{ fontSize: '14px', fontWeight: 600, color: 'var(--neutral-800)' }}>
                            {doc.name}
                          </p>
                          <div style={{ display: 'flex', gap: '8px', marginTop: '4px' }}>
                            <span className="badge badge--neutral" style={{ fontSize: '10px' }}>
                              <Hash size={10} /> {doc.chunk_count} chunks
                            </span>
                            <span className="badge badge--neutral" style={{ fontSize: '10px' }}>
                              {doc.token_count.toLocaleString()} tokens
                            </span>
                            {doc.page_count > 0 && (
                              <span className="badge badge--neutral" style={{ fontSize: '10px' }}>
                                {doc.page_count} pages
                              </span>
                            )}
                          </div>
                        </div>
                      </div>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                        {statusIcon(doc.status)}
                        <button
                          onClick={(e) => { e.stopPropagation(); handleDelete(doc.id); }}
                          className="btn btn--ghost btn--icon btn--sm"
                          style={{ color: 'var(--neutral-400)' }}
                        >
                          <Trash2 size={14} />
                        </button>
                        {selectedDoc === doc.id ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                      </div>
                    </div>
                  </div>

                  {/* Expanded Detail */}
                  <AnimatePresence>
                    {selectedDoc === doc.id && docDetail && (
                      <motion.div
                        initial={{ height: 0, opacity: 0 }}
                        animate={{ height: 'auto', opacity: 1 }}
                        exit={{ height: 0, opacity: 0 }}
                        style={{ overflow: 'hidden' }}
                      >
                        <div style={{
                          margin: '4px 0 0 20px', padding: '16px',
                          borderLeft: '2px solid var(--accent-200)',
                          background: 'var(--neutral-25)', borderRadius: '0 8px 8px 0',
                        }}>
                          <h4 style={{ fontSize: '12px', fontWeight: 600, marginBottom: '12px', color: 'var(--neutral-600)' }}>
                            Chunks ({docDetail.chunks?.length || 0})
                          </h4>
                          <div style={{ display: 'flex', flexDirection: 'column', gap: '6px', maxHeight: '400px', overflowY: 'auto' }}>
                            {(docDetail.chunks || []).slice(0, 20).map((chunk: any, i: number) => (
                              <div key={chunk.id || i} className="chunk-card">
                                <p style={{ maxHeight: '60px', overflow: 'hidden' }}>
                                  {chunk.text?.slice(0, 200)}
                                </p>
                                <div className="chunk-card__meta">
                                  {chunk.metadata?.section_title && (
                                    <span className="badge badge--neutral" style={{ fontSize: '9px' }}>
                                      {chunk.metadata.section_title}
                                    </span>
                                  )}
                                  {chunk.metadata?.page_number && (
                                    <span className="badge badge--neutral" style={{ fontSize: '9px' }}>
                                      p.{chunk.metadata.page_number}
                                    </span>
                                  )}
                                  <span className="badge badge--neutral" style={{ fontSize: '9px' }}>
                                    {chunk.token_count} tokens
                                  </span>
                                </div>
                              </div>
                            ))}
                          </div>
                        </div>
                      </motion.div>
                    )}
                  </AnimatePresence>
                </motion.div>
              ))}
            </AnimatePresence>
          </div>
        </div>
      </div>
    </div>
  );
};
