import React, { useState, useRef, useEffect } from 'react';
import { useAppStore } from '@/stores/appStore';
import { api } from '@/services/api';
import { motion, AnimatePresence } from 'framer-motion';
import { Send, AlertTriangle, Menu, Eye, Sparkles, User, ChevronDown } from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import type { Message, Citation, PipelineTrace } from '@/types';

export const ChatPanel: React.FC = () => {
  const {
    messages, addMessage, isLoading, setLoading,
    error, setError, documents, setSidebarOpen, setActiveTrace,
  } = useAppStore();

  const [input, setInput] = useState('');
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isLoading]);

  const handleSend = async (e?: React.FormEvent) => {
    e?.preventDefault();
    if (!input.trim() || isLoading) return;

    const userMsg: Message = {
      id: crypto.randomUUID(),
      role: 'user',
      content: input,
      timestamp: Date.now(),
    };

    addMessage(userMsg);
    setInput('');
    setLoading(true);
    setError(null);

    try {
      const result = await api.query.send(input);
      const response = result.response;
      const trace: PipelineTrace = result.trace;

      const assistantMsg: Message = {
        id: crypto.randomUUID(),
        role: 'assistant',
        content: response.answer,
        timestamp: Date.now(),
        citations: response.citations,
        groundedness: response.groundedness,
        groundedness_score: response.overall_groundedness_score,
        provider_used: response.provider_used,
        trace_id: trace.id,
        trace: trace,
      };

      addMessage(assistantMsg);
    } catch (err: any) {
      setError(err.message || 'An error occurred');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%' }}>
      {/* Header */}
      <header style={{
        height: '56px', borderBottom: '1px solid var(--glass-border)',
        background: 'var(--glass-bg)', backdropFilter: 'blur(20px)',
        display: 'flex', alignItems: 'center', justifyContent: 'space-between',
        padding: '0 20px', flexShrink: 0,
      }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
          <button
            onClick={() => setSidebarOpen(true)}
            style={{
              background: 'none', border: 'none', color: 'var(--neutral-500)',
              cursor: 'pointer', padding: '4px',
            }}
          >
            <Menu size={20} />
          </button>
          <div>
            <h2 style={{ fontSize: '15px', fontWeight: 700, color: 'var(--neutral-800)' }}>
              Chat
            </h2>
            <p style={{ fontSize: '11px', color: 'var(--neutral-400)' }}>
              {documents.length} document(s) loaded
            </p>
          </div>
        </div>
      </header>

      {/* Messages */}
      <div style={{
        flex: 1, overflowY: 'auto', padding: '24px',
        background: 'linear-gradient(180deg, var(--neutral-25) 0%, white 100%)',
      }}>
        <div style={{ maxWidth: '720px', margin: '0 auto' }}>
          <AnimatePresence>
            {messages.map((msg) => (
              <MessageBubble key={msg.id} message={msg} />
            ))}
          </AnimatePresence>

          {isLoading && (
            <motion.div
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              style={{ display: 'flex', marginBottom: '24px' }}
            >
              <div className="glass-card" style={{
                padding: '16px 20px', display: 'flex', alignItems: 'center', gap: '12px',
                borderRadius: '16px 16px 16px 4px',
              }}>
                <div style={{ display: 'flex', gap: '4px' }}>
                  {[0, 1, 2].map((i) => (
                    <motion.div
                      key={i}
                      animate={{ scale: [1, 1.3, 1] }}
                      transition={{ repeat: Infinity, duration: 0.8, delay: i * 0.15 }}
                      style={{
                        width: '7px', height: '7px', borderRadius: '50%',
                        background: 'var(--accent-500)',
                      }}
                    />
                  ))}
                </div>
                <span style={{ fontSize: '12px', color: 'var(--neutral-500)', fontWeight: 500 }}>
                  Processing pipeline...
                </span>
              </div>
            </motion.div>
          )}

          {error && (
            <motion.div
              initial={{ opacity: 0, scale: 0.95 }}
              animate={{ opacity: 1, scale: 1 }}
              style={{ display: 'flex', justifyContent: 'center', marginBottom: '16px' }}
            >
              <div style={{
                background: '#fef2f2', color: '#dc2626',
                border: '1px solid #fecaca', borderRadius: '12px',
                padding: '12px 16px', display: 'flex', alignItems: 'center',
                gap: '10px', fontSize: '13px',
              }}>
                <AlertTriangle size={18} />
                {error}
              </div>
            </motion.div>
          )}

          <div ref={messagesEndRef} />
        </div>
      </div>

      {/* Input */}
      <div style={{
        padding: '16px 24px', background: 'white',
        borderTop: '1px solid var(--neutral-100)', flexShrink: 0,
      }}>
        <div style={{ maxWidth: '720px', margin: '0 auto' }}>
          <form onSubmit={handleSend} style={{ position: 'relative' }}>
            <input
              ref={inputRef}
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder={documents.length > 0 ? "Ask about your documents..." : "Upload documents to start..."}
              disabled={isLoading}
              className="input"
              style={{ paddingRight: '50px', borderRadius: '14px' }}
            />
            <button
              type="submit"
              disabled={!input.trim() || isLoading}
              className="btn btn--primary btn--icon"
              style={{
                position: 'absolute', right: '6px', top: '50%',
                transform: 'translateY(-50%)',
                borderRadius: '10px', opacity: !input.trim() ? 0.4 : 1,
              }}
            >
              <Send size={16} />
            </button>
          </form>
          <p style={{
            fontSize: '10px', textAlign: 'center', color: 'var(--neutral-400)',
            marginTop: '8px',
          }}>
            Answers are grounded in uploaded documents · Pipeline trace available for every response
          </p>
        </div>
      </div>
    </div>
  );
};

// --- Message Bubble ---
const MessageBubble: React.FC<{ message: Message }> = ({ message }) => {
  const { setActiveTrace } = useAppStore();
  const [showTrace, setShowTrace] = useState(false);
  const [hoveredCitation, setHoveredCitation] = useState<Citation | null>(null);
  const isUser = message.role === 'user';

  // Parse citations from answer text
  const renderContent = (text: string) => {
    if (isUser || !message.citations?.length) {
      return (
        <div className="prose">
          <ReactMarkdown>{text}</ReactMarkdown>
        </div>
      );
    }

    // Convert [N] to markdown links so ReactMarkdown can parse them inline
    // e.g. [5] -> [5](#cite-5)
    const processedText = text.replace(/\[(\d+)\]/g, '[$1](#cite-$1)');

    return (
      <div className="prose">
        <ReactMarkdown
          components={{
            a: ({ node, href, children, ...props }) => {
              if (href?.startsWith('#cite-')) {
                const idx = parseInt(href.replace('#cite-', ''));
                const citation = message.citations?.find((c) => c.index === idx);
                if (citation) {
                  return (
                    <span
                      className="citation-chip"
                      onMouseEnter={() => setHoveredCitation(citation)}
                      onMouseLeave={() => setHoveredCitation(null)}
                      title={`${citation.source_doc}${citation.page_number ? `, p.${citation.page_number}` : ''}`}
                    >
                      {idx}
                    </span>
                  );
                }
                return <span className="citation-chip">{idx}</span>;
              }
              return <a href={href} {...props}>{children}</a>;
            }
          }}
        >
          {processedText}
        </ReactMarkdown>
      </div>
    );
  };

  return (
    <motion.div
      initial={{ opacity: 0, y: 16 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25 }}
      style={{
        display: 'flex', flexDirection: isUser ? 'row-reverse' : 'row',
        gap: '12px', marginBottom: '24px',
      }}
    >
      {/* Avatar */}
      <div style={{
        width: '36px', height: '36px', borderRadius: '50%',
        display: 'flex', alignItems: 'center', justifyContent: 'center',
        flexShrink: 0,
        background: isUser
          ? 'linear-gradient(135deg, var(--accent-500), var(--accent-600))'
          : 'white',
        border: isUser ? 'none' : '1px solid var(--neutral-150)',
        boxShadow: '0 2px 8px rgba(0,0,0,0.08)',
        color: isUser ? 'white' : 'var(--accent-600)',
      }}>
        {isUser ? <User size={18} /> : <Sparkles size={18} />}
      </div>

      {/* Content */}
      <div style={{ maxWidth: '80%', minWidth: 0 }}>
        <div className={isUser ? '' : 'glass-card'} style={{
          padding: '14px 18px',
          borderRadius: isUser ? '16px 16px 4px 16px' : '16px 16px 16px 4px',
          background: isUser
            ? 'linear-gradient(135deg, var(--accent-500), var(--accent-600))'
            : undefined,
          color: isUser ? 'white' : undefined,
          position: 'relative',
        }}>
          {renderContent(message.content)}

          {/* Citation Popover */}
          <AnimatePresence>
            {hoveredCitation && (
              <motion.div
                initial={{ opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: 8 }}
                className="glass-card glass-card--accent"
                style={{
                  position: 'absolute', bottom: '100%', left: '16px',
                  marginBottom: '8px', padding: '12px', width: '300px',
                  zIndex: 10, fontSize: '12px',
                }}
              >
                <div style={{ display: 'flex', gap: '6px', marginBottom: '8px', flexWrap: 'wrap' }}>
                  <span className="badge badge--accent">{hoveredCitation.source_doc}</span>
                  {hoveredCitation.page_number && (
                    <span className="badge badge--neutral">Page {hoveredCitation.page_number}</span>
                  )}
                  {hoveredCitation.section_title && (
                    <span className="badge badge--neutral">{hoveredCitation.section_title}</span>
                  )}
                </div>
                <p style={{
                  fontFamily: 'var(--font-mono)', fontSize: '11px',
                  color: 'var(--neutral-600)', lineHeight: 1.5,
                  maxHeight: '100px', overflow: 'hidden',
                }}>
                  {hoveredCitation.chunk_text.slice(0, 200)}...
                </p>
              </motion.div>
            )}
          </AnimatePresence>
        </div>

        {/* Metadata row */}
        <div style={{
          display: 'flex', alignItems: 'center', gap: '8px',
          marginTop: '6px', paddingLeft: '4px', flexWrap: 'wrap',
        }}>
          <span style={{ fontSize: '10px', color: 'var(--neutral-400)' }}>
            {new Date(message.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
          </span>

          {!isUser && message.citations && message.citations.length > 0 && (
            <span className="badge badge--accent" style={{ fontSize: '10px' }}>
              {message.citations.length} sources
            </span>
          )}

          {!isUser && message.groundedness_score !== undefined && (
            <span
              className={`badge ${
                message.groundedness_score >= 0.8 ? 'badge--success' :
                message.groundedness_score >= 0.5 ? 'badge--warning' : 'badge--danger'
              }`}
              style={{ fontSize: '10px' }}
            >
              {message.groundedness_score >= 0.8 ? '✅' : '⚠️'}
              {' '}{Math.round(message.groundedness_score * 100)}% grounded
            </span>
          )}

          {!isUser && message.provider_used && (
            <span className="badge badge--neutral" style={{ fontSize: '10px' }}>
              via {message.provider_used}
            </span>
          )}

          {!isUser && message.trace && (
            <button
              onClick={() => setActiveTrace(message.trace!)}
              className="btn btn--ghost btn--sm"
              style={{ fontSize: '10px', padding: '2px 8px', gap: '4px' }}
            >
              <Eye size={12} />
              Pipeline Trace
            </button>
          )}
        </div>
      </div>
    </motion.div>
  );
};
