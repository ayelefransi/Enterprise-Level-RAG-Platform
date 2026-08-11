import React, { useState } from 'react';
import { useAppStore } from '@/stores/appStore';
import { motion, AnimatePresence } from 'framer-motion';
import {
  X, Search, Zap, Filter, Minimize2, FileText, CheckCircle,
  AlertTriangle, Cpu, Clock, ChevronDown, ChevronRight, ArrowDown, ArrowUp,
} from 'lucide-react';
import type { PipelineTrace, ScoredChunk } from '@/types';

interface Props {
  trace: PipelineTrace;
}

const STAGE_CONFIG = [
  { key: 'query_rewrite', label: 'Query Rewrite', icon: <Search size={14} />, color: '#6366f1' },
  { key: 'retrieval', label: 'Retrieval', icon: <Zap size={14} />, color: '#f59e0b' },
  { key: 'rerank', label: 'Reranking', icon: <ArrowUp size={14} />, color: '#8b5cf6' },
  { key: 'diversity', label: 'Diversity', icon: <Filter size={14} />, color: '#06b6d4' },
  { key: 'compression', label: 'Compression', icon: <Minimize2 size={14} />, color: '#ec4899' },
  { key: 'generation', label: 'Generation', icon: <Cpu size={14} />, color: '#00D97E' },
  { key: 'groundedness', label: 'Groundedness', icon: <CheckCircle size={14} />, color: '#10b981' },
];

export const PipelineTracePanel: React.FC<Props> = ({ trace }) => {
  const { setInspectorOpen, setActiveTrace } = useAppStore();
  const [expandedStage, setExpandedStage] = useState<string | null>('retrieval');
  const [activeStageIdx, setActiveStageIdx] = useState(0);

  const enabledStages = STAGE_CONFIG.filter((s) =>
    trace.stages_enabled.includes(s.key) || (trace as any)[s.key]
  );

  const handleClose = () => {
    setInspectorOpen(false);
    setActiveTrace(null);
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%' }}>
      {/* Header */}
      <div style={{
        padding: '16px 20px', borderBottom: '1px solid var(--glass-border)',
        display: 'flex', alignItems: 'center', justifyContent: 'space-between',
        background: 'linear-gradient(135deg, rgba(0,217,126,0.04) 0%, transparent 100%)',
      }}>
        <div>
          <h3 style={{ fontSize: '14px', fontWeight: 700, color: 'var(--neutral-800)' }}>
            Pipeline Trace
          </h3>
          <p style={{ fontSize: '11px', color: 'var(--neutral-400)', marginTop: '2px' }}>
            {trace.total_duration_ms ? `${Math.round(trace.total_duration_ms)}ms` : '...'} ·{' '}
            {trace.provider_used || 'processing'}
          </p>
        </div>
        <button onClick={handleClose} className="btn btn--ghost btn--icon">
          <X size={16} />
        </button>
      </div>

      {/* Timeline Scrubber */}
      <div style={{ padding: '12px 20px' }}>
        <div className="timeline">
          {enabledStages.map((stage, i) => (
            <React.Fragment key={stage.key}>
              <button
                className={`timeline__dot ${i <= activeStageIdx ? 'timeline__dot--completed' : ''} ${i === activeStageIdx ? 'timeline__dot--active' : ''}`}
                onClick={() => { setActiveStageIdx(i); setExpandedStage(stage.key); }}
                title={stage.label}
              />
              {i < enabledStages.length - 1 && (
                <div className={`timeline__connector ${i < activeStageIdx ? 'timeline__connector--active' : ''}`} />
              )}
            </React.Fragment>
          ))}
        </div>
      </div>

      {/* Stages */}
      <div style={{ flex: 1, overflowY: 'auto', padding: '0 16px 16px' }}>
        {/* Original Query */}
        <div style={{
          padding: '12px 16px', marginBottom: '8px',
          background: 'var(--neutral-50)', borderRadius: 'var(--radius-md)',
          border: '1px solid var(--neutral-150)',
        }}>
          <p style={{ fontSize: '10px', fontWeight: 600, color: 'var(--neutral-400)', textTransform: 'uppercase', marginBottom: '4px' }}>
            Original Query
          </p>
          <p style={{ fontSize: '13px', fontWeight: 500, color: 'var(--neutral-800)' }}>
            {trace.query}
          </p>
        </div>

        {/* Query Rewrite */}
        {trace.query_rewrite && (
          <StageSection
            config={STAGE_CONFIG[0]}
            expanded={expandedStage === 'query_rewrite'}
            onToggle={() => setExpandedStage(expandedStage === 'query_rewrite' ? null : 'query_rewrite')}
          >
            <div style={{ fontSize: '12px' }}>
              <p style={{ color: 'var(--neutral-500)', marginBottom: '8px' }}>
                <strong>Rewritten:</strong>{' '}
                <span style={{ color: 'var(--neutral-700)' }}>{trace.query_rewrite.rewritten_query}</span>
              </p>
              {trace.query_rewrite.sub_queries.length > 0 && (
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px' }}>
                  {trace.query_rewrite.sub_queries.map((sq, i) => (
                    <span key={i} className="badge badge--accent">{sq}</span>
                  ))}
                </div>
              )}
              {trace.query_rewrite.reasoning && (
                <p style={{ color: 'var(--neutral-400)', marginTop: '8px', fontSize: '11px', fontStyle: 'italic' }}>
                  {trace.query_rewrite.reasoning}
                </p>
              )}
            </div>
          </StageSection>
        )}

        {/* Retrieval */}
        {trace.retrieval && (
          <StageSection
            config={STAGE_CONFIG[1]}
            expanded={expandedStage === 'retrieval'}
            onToggle={() => setExpandedStage(expandedStage === 'retrieval' ? null : 'retrieval')}
          >
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '12px' }}>
              <div>
                <p style={{ fontSize: '10px', fontWeight: 600, color: 'var(--neutral-400)', marginBottom: '8px' }}>
                  Dense ({trace.retrieval.dense_count} hits)
                </p>
                {trace.retrieval.dense_results.slice(0, 5).map((chunk, i) => (
                  <ChunkMiniCard key={i} chunk={chunk} index={i + 1} />
                ))}
              </div>
              <div>
                <p style={{ fontSize: '10px', fontWeight: 600, color: 'var(--neutral-400)', marginBottom: '8px' }}>
                  BM25 ({trace.retrieval.sparse_count} hits)
                </p>
                {trace.retrieval.sparse_results.slice(0, 5).map((chunk, i) => (
                  <ChunkMiniCard key={i} chunk={chunk} index={i + 1} />
                ))}
              </div>
            </div>
            <p style={{ fontSize: '10px', color: 'var(--neutral-400)', marginTop: '8px', textAlign: 'center' }}>
              Fused via Reciprocal Rank Fusion → {trace.retrieval.fused_results.length} candidates
            </p>
          </StageSection>
        )}

        {/* Reranking */}
        {trace.rerank && (
          <StageSection
            config={STAGE_CONFIG[2]}
            expanded={expandedStage === 'rerank'}
            onToggle={() => setExpandedStage(expandedStage === 'rerank' ? null : 'rerank')}
          >
            <p style={{ fontSize: '10px', color: 'var(--neutral-400)', marginBottom: '8px' }}>
              Cross-encoder: {trace.rerank.model_used || 'default'}
            </p>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
              <AnimatePresence>
                {trace.rerank.after_rerank.map((chunk, i) => (
                  <motion.div
                    key={chunk.chunk_id}
                    layout
                    initial={{ opacity: 0, x: -10 }}
                    animate={{ opacity: 1, x: 0 }}
                    transition={{ delay: i * 0.05 }}
                  >
                    <ChunkMiniCard chunk={chunk} index={i + 1} showRank />
                  </motion.div>
                ))}
              </AnimatePresence>
            </div>
          </StageSection>
        )}

        {/* Diversity */}
        {trace.diversity && (
          <StageSection
            config={STAGE_CONFIG[3]}
            expanded={expandedStage === 'diversity'}
            onToggle={() => setExpandedStage(expandedStage === 'diversity' ? null : 'diversity')}
          >
            <p style={{ fontSize: '10px', color: 'var(--neutral-400)', marginBottom: '8px' }}>
              {trace.diversity.dropped_chunks.length} near-duplicates removed
            </p>
            {trace.diversity.dropped_chunks.map((dropped, i) => (
              <div key={i} style={{
                padding: '8px', background: '#fef2f2', borderRadius: '6px',
                marginBottom: '4px', fontSize: '11px', opacity: 0.7,
                textDecoration: 'line-through',
              }}>
                <span style={{ textDecoration: 'none', color: '#991b1b', fontWeight: 600 }}>
                  Dropped:
                </span>{' '}
                {dropped.text_preview?.slice(0, 60)}...
                <br />
                <span style={{ textDecoration: 'none', fontSize: '10px', color: '#dc2626' }}>
                  {dropped.reason}
                </span>
              </div>
            ))}
            <div style={{ display: 'flex', flexDirection: 'column', gap: '4px', marginTop: '8px' }}>
              {trace.diversity.after_filter.map((chunk, i) => (
                <ChunkMiniCard key={i} chunk={chunk} index={i + 1} />
              ))}
            </div>
          </StageSection>
        )}

        {/* Compression */}
        {trace.compression && (
          <StageSection
            config={STAGE_CONFIG[4]}
            expanded={expandedStage === 'compression'}
            onToggle={() => setExpandedStage(expandedStage === 'compression' ? null : 'compression')}
          >
            <div style={{
              display: 'flex', gap: '16px', alignItems: 'center',
              padding: '12px', background: 'var(--neutral-50)',
              borderRadius: '8px',
            }}>
              <div style={{ textAlign: 'center' }}>
                <p style={{ fontSize: '18px', fontWeight: 700, color: 'var(--neutral-800)' }}>
                  {trace.compression.before_tokens}
                </p>
                <p style={{ fontSize: '10px', color: 'var(--neutral-400)' }}>before</p>
              </div>
              <ArrowDown size={16} style={{ color: 'var(--accent-500)' }} />
              <div style={{ textAlign: 'center' }}>
                <p style={{ fontSize: '18px', fontWeight: 700, color: 'var(--accent-600)' }}>
                  {trace.compression.after_tokens}
                </p>
                <p style={{ fontSize: '10px', color: 'var(--neutral-400)' }}>after</p>
              </div>
              <div style={{ textAlign: 'center' }}>
                <p style={{ fontSize: '14px', fontWeight: 700, color: 'var(--accent-500)' }}>
                  {Math.round((1 - trace.compression.compression_ratio) * 100)}%
                </p>
                <p style={{ fontSize: '10px', color: 'var(--neutral-400)' }}>saved</p>
              </div>
            </div>
          </StageSection>
        )}

        {/* Generation */}
        {trace.generation && (
          <StageSection
            config={STAGE_CONFIG[5]}
            expanded={expandedStage === 'generation'}
            onToggle={() => setExpandedStage(expandedStage === 'generation' ? null : 'generation')}
          >
            <div style={{ display: 'flex', gap: '6px', flexWrap: 'wrap', marginBottom: '8px' }}>
              <span className="badge badge--accent">
                {trace.generation.provider_used}
              </span>
              <span className="badge badge--neutral">
                {trace.generation.model_used}
              </span>
              {trace.generation.context_chunks.length > 0 && (
                <span className="badge badge--neutral">
                  {trace.generation.context_chunks.length} chunks in context
                </span>
              )}
            </div>
            <p style={{
              fontSize: '11px', color: 'var(--neutral-500)',
              fontFamily: 'var(--font-mono)', background: 'var(--neutral-50)',
              padding: '8px', borderRadius: '6px', maxHeight: '80px',
              overflow: 'hidden',
            }}>
              {trace.generation.system_prompt_preview}
            </p>
          </StageSection>
        )}

        {/* Groundedness */}
        {trace.groundedness && (
          <StageSection
            config={STAGE_CONFIG[6]}
            expanded={expandedStage === 'groundedness'}
            onToggle={() => setExpandedStage(expandedStage === 'groundedness' ? null : 'groundedness')}
          >
            <div style={{
              display: 'flex', alignItems: 'center', gap: '12px',
              padding: '12px', background: trace.groundedness.overall_score >= 0.8
                ? '#ecfdf5' : '#fffbeb',
              borderRadius: '8px', marginBottom: '12px',
            }}>
              <span style={{ fontSize: '24px' }}>
                {trace.groundedness.overall_score >= 0.8 ? '✅' : '⚠️'}
              </span>
              <div>
                <p style={{ fontSize: '16px', fontWeight: 700, color: 'var(--neutral-800)' }}>
                  {Math.round(trace.groundedness.overall_score * 100)}%
                </p>
                <p style={{ fontSize: '10px', color: 'var(--neutral-500)' }}>
                  Overall groundedness score
                </p>
              </div>
            </div>
            {trace.groundedness.verdicts.map((v: any, i: number) => (
              <div key={i} style={{
                display: 'flex', alignItems: 'flex-start', gap: '8px',
                padding: '6px 0', borderBottom: '1px solid var(--neutral-100)',
                fontSize: '12px',
              }}>
                <span style={{ flexShrink: 0, marginTop: '2px' }}>
                  {v.verdict === 'supported' ? '✅' : v.verdict === 'partial' ? '🟡' : '❌'}
                </span>
                <p style={{ color: 'var(--neutral-600)', lineHeight: 1.5 }}>
                  {v.sentence}
                </p>
              </div>
            ))}
          </StageSection>
        )}
      </div>
    </div>
  );
};

// --- Stage Section (collapsible) ---
const StageSection: React.FC<{
  config: typeof STAGE_CONFIG[number];
  expanded: boolean;
  onToggle: () => void;
  children: React.ReactNode;
}> = ({ config, expanded, onToggle, children }) => (
  <div className="stage-card" style={{ marginBottom: '8px' }}>
    <button
      onClick={onToggle}
      style={{
        display: 'flex', alignItems: 'center', justifyContent: 'space-between',
        width: '100%', background: 'none', border: 'none', cursor: 'pointer',
        padding: '4px 0',
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
        <div style={{
          width: '24px', height: '24px', borderRadius: '6px',
          background: `${config.color}15`,
          display: 'flex', alignItems: 'center', justifyContent: 'center',
          color: config.color,
        }}>
          {config.icon}
        </div>
        <span style={{ fontSize: '12px', fontWeight: 600, color: 'var(--neutral-700)' }}>
          {config.label}
        </span>
      </div>
      {expanded ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
    </button>
    <AnimatePresence>
      {expanded && (
        <motion.div
          initial={{ height: 0, opacity: 0 }}
          animate={{ height: 'auto', opacity: 1 }}
          exit={{ height: 0, opacity: 0 }}
          transition={{ duration: 0.2 }}
          style={{ overflow: 'hidden', marginTop: '8px' }}
        >
          {children}
        </motion.div>
      )}
    </AnimatePresence>
  </div>
);

// --- Mini Chunk Card ---
const ChunkMiniCard: React.FC<{
  chunk: ScoredChunk;
  index: number;
  showRank?: boolean;
}> = ({ chunk, index, showRank }) => (
  <div className="chunk-card" style={{ marginBottom: '4px', padding: '8px' }}>
    <div className="chunk-card__score">{chunk.score.toFixed(3)}</div>
    <p style={{ fontSize: '11px', marginBottom: '4px', maxHeight: '40px', overflow: 'hidden' }}>
      {chunk.text.slice(0, 120)}...
    </p>
    <div className="chunk-card__meta">
      {showRank && <span className="badge badge--accent" style={{ fontSize: '9px' }}>#{index}</span>}
      <span className="badge badge--neutral" style={{ fontSize: '9px' }}>{chunk.source_doc}</span>
      {chunk.page_number && (
        <span className="badge badge--neutral" style={{ fontSize: '9px' }}>p.{chunk.page_number}</span>
      )}
    </div>
  </div>
);
