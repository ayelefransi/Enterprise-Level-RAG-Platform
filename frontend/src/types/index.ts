/* TypeScript interfaces matching the backend Pydantic models */

export type Language = 'en' | 'am';

export interface ChunkMetadata {
  source_doc_id: string;
  source_doc_name: string;
  section_title?: string;
  page_number?: number;
  parent_chunk_id?: string;
  doc_type: string;
  is_table: boolean;
  chunk_index: number;
  total_chunks: number;
}

export interface ScoredChunk {
  chunk_id: string;
  text: string;
  score: number;
  source_doc: string;
  page_number?: number;
  section_title?: string;
  metadata: Record<string, unknown>;
}

export interface Citation {
  index: number;
  chunk_id: string;
  chunk_text: string;
  source_doc: string;
  page_number?: number;
  section_title?: string;
  relevance_score: number;
}

export interface GroundednessVerdict {
  sentence: string;
  verdict: 'supported' | 'unsupported' | 'partial';
  confidence: number;
  explanation?: string;
}

export interface QueryResponse {
  answer: string;
  citations: Citation[];
  groundedness: GroundednessVerdict[];
  overall_groundedness_score: number;
  provider_used: string;
  trace_id: string;
  language: string;
}

// Pipeline trace types
export interface QueryRewriteTrace {
  stage_name: string;
  original_query: string;
  rewritten_query: string;
  sub_queries: string[];
  reasoning?: string;
  duration_ms?: number;
}

export interface RetrievalTrace {
  stage_name: string;
  dense_results: ScoredChunk[];
  sparse_results: ScoredChunk[];
  fused_results: ScoredChunk[];
  dense_count: number;
  sparse_count: number;
  duration_ms?: number;
}

export interface RerankTrace {
  stage_name: string;
  before_rerank: ScoredChunk[];
  after_rerank: ScoredChunk[];
  model_used: string;
  duration_ms?: number;
}

export interface DiversityTrace {
  stage_name: string;
  before_filter: ScoredChunk[];
  after_filter: ScoredChunk[];
  dropped_chunks: Array<{
    chunk_id: string;
    text_preview: string;
    reason: string;
    similarity_score: number;
  }>;
  duration_ms?: number;
}

export interface CompressionTrace {
  stage_name: string;
  before_tokens: number;
  after_tokens: number;
  compression_ratio: number;
  duration_ms?: number;
}

export interface GenerationTrace {
  stage_name: string;
  context_chunks: ScoredChunk[];
  system_prompt_preview: string;
  provider_used: string;
  model_used: string;
  tokens_in: number;
  tokens_out: number;
  duration_ms?: number;
}

export interface GroundednessTrace {
  stage_name: string;
  verdicts: Array<Record<string, unknown>>;
  overall_score: number;
  model_used: string;
  duration_ms?: number;
}

export interface PipelineTrace {
  id: string;
  query: string;
  timestamp: string;
  total_duration_ms?: number;
  query_rewrite?: QueryRewriteTrace;
  retrieval?: RetrievalTrace;
  rerank?: RerankTrace;
  diversity?: DiversityTrace;
  compression?: CompressionTrace;
  generation?: GenerationTrace;
  groundedness?: GroundednessTrace;
  agentic_hops: Array<Record<string, unknown>>;
  answer: string;
  provider_used: string;
  stages_enabled: string[];
}

export interface DocumentStatus {
  id: string;
  name: string;
  file_type: string;
  status: 'pending' | 'parsing' | 'chunking' | 'embedding' | 'indexing' | 'indexed' | 'error';
  chunk_count: number;
  token_count: number;
  page_count: number;
  error?: string;
  uploaded_at: string;
  indexed_at?: string;
}

export interface Message {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  timestamp: number;
  citations?: Citation[];
  groundedness?: GroundednessVerdict[];
  groundedness_score?: number;
  provider_used?: string;
  trace_id?: string;
  trace?: PipelineTrace;
  agent?: import('./agents').AgentFinal;
  streaming?: boolean;
}

export interface PipelineConfig {
  hybrid_search_enabled: boolean;
  reranking_enabled: boolean;
  mmr_diversity_enabled: boolean;
  context_compression_enabled: boolean;
  groundedness_check_enabled: boolean;
  agentic_mode_enabled: boolean;
  query_rewriting_enabled: boolean;
  dense_top_k: number;
  sparse_top_k: number;
  rerank_top_k: number;
  final_top_k: number;
  mmr_lambda: number;
  temperature: number;
  max_output_tokens: number;
}

export interface ProviderStatus {
  name: string;
  model: string;
  available: boolean;
  has_key: boolean;
}

export interface EvalPair {
  id: string;
  question: string;
  expected_answer: string;
  expected_sources: string[];
}

export interface EvalResult {
  pair_id: string;
  question: string;
  generated_answer: string;
  expected_answer: string;
  faithfulness: number;
  relevance: number;
  recall_at_k: number;
  groundedness: number;
  provider_used: string;
  duration_ms: number;
}

export interface EvalRun {
  id: string;
  timestamp: string;
  config_snapshot: Record<string, unknown>;
  results: EvalResult[];
  avg_faithfulness: number;
  avg_relevance: number;
  avg_recall: number;
  avg_groundedness: number;
}

export type TabId =
  | 'overview' | 'chat' | 'studio' | 'explorer' | 'documents' | 'collections' | 'playground'
  | 'research' | 'graph' | 'eval' | 'analytics' | 'settings';
