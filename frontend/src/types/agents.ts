/* Types mirroring app/agents/schemas.py and runtime.build_final */

export type WorkflowName = 'simple' | 'complex_research' | 'corrective' | 'comparative' | 'conversational' | 'multi_hop';

export const WORKFLOW_LABELS: Record<WorkflowName, string> = {
  simple: 'A · Simple RAG',
  complex_research: 'B · Complex research',
  corrective: 'C · Corrective RAG',
  comparative: 'D · Comparative',
  conversational: 'E · Conversational',
  multi_hop: 'F · Multi-hop',
};

export interface AgentQuery {
  query: string;
  conversation_id?: string;
  workflow?: WorkflowName | null;
  collection_ids?: string[];
  document_ids?: string[];
  model?: string | null;
  provider?: string | null;
}

export interface AgentCitation {
  index: number;
  evidence_id: string;
  chunk_id: string;
  source_doc: string;
  page_number?: number | null;
  section_title?: string | null;
  excerpt: string;
}

export interface ClaimVerdict {
  claim: string;
  status: 'supported' | 'unsupported' | 'contradicted';
  evidence_ids: string[];
  cited_indices: number[];
  entailment_score?: number | null;
  contradiction_score?: number | null;
  method: string;
  note?: string;
}

export interface Verification {
  status: 'passed' | 'partial' | 'failed' | 'skipped';
  method: string;
  supported: number;
  unsupported: number;
  contradicted: number;
  supported_ratio: number;
  citation_errors: { index: number; problem: string; claim: string }[];
  claims: ClaimVerdict[];
  note?: string;
}

export interface AgentRun {
  exec_id: string;
  agent_id: string;
  node: string;
  sequence: number;
  status: 'completed' | 'failed' | 'skipped' | 'timeout' | 'cancelled' | 'fallback';
  parallel_group?: string | null;
  activation_reason: string;
  decision_summary: string;
  input: Record<string, unknown>;
  output: Record<string, unknown>;
  tools: string[];
  provider?: string | null;
  model?: string | null;
  method?: string | null;
  input_tokens: number;
  output_tokens: number;
  cost_usd: number;
  latency_ms: number;
  retries: number;
  error?: string | null;
  started_at?: string;
  finished_at?: string;
  usage_estimated?: boolean;
}

export interface ToolCall {
  call_id?: string;
  exec_id?: string;
  agent_id: string;
  tool: string;
  status: string;
  args: Record<string, unknown>;
  result_summary: Record<string, unknown>;
  latency_ms: number;
  retries: number;
  error?: string | null;
}

export interface AgentEvent {
  seq: number;
  type: string;
  agent_id?: string | null;
  ts: string;
  run_id: string;
  payload: Record<string, any>;
}

export interface PlanTask {
  id: string;
  description: string;
  kind: string;
  query: string;
  target_document?: string | null;
  depends_on: string[];
}

export interface AgentFinal {
  run_id: string;
  correlation_id: string;
  answer: string;
  citations: AgentCitation[];
  facts: string[];
  inferences: string[];
  insufficient_evidence: boolean;
  format: string;
  generation_method?: string;
  verification: Verification | null;
  workflow: WorkflowName | 'none' | null;
  routing: { workflow: string; action: string; reason: string; agents_planned: string[];
             agents_skipped: Record<string, string>; overridden_by_user: boolean } | null;
  plan: { goal: string; tasks: PlanTask[]; rationale: string } | null;
  comparison: { documents: string[]; findings: any[]; contradictions: number; method: string } | null;
  context_stats: Record<string, any> | null;
  evaluation: Record<string, any> | null;
  conversation_id?: string | null;
  status: string;
  usage: { input_tokens: number; output_tokens: number; cost_usd: number; usage_estimated: boolean };
  latency_ms: number;
  errors: { agent_id?: string; error: string; status: string }[];
  agent_runs: AgentRun[];
  tool_calls: ToolCall[];
  events: AgentEvent[];
}
