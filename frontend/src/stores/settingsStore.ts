import { create } from 'zustand';
import type { PipelineConfig, ProviderStatus } from '@/types';

interface SettingsState {
  // Provider keys (masked)
  providerKeys: Record<string, string>;
  setProviderKey: (provider: string, key: string) => void;

  // Provider status
  providerStatus: Record<string, ProviderStatus>;
  setProviderStatus: (status: Record<string, ProviderStatus>) => void;

  // Provider priority
  providerPriority: string[];
  setProviderPriority: (priority: string[]) => void;

  // Pipeline config
  pipelineConfig: PipelineConfig;
  updatePipelineConfig: (updates: Partial<PipelineConfig>) => void;
}

const defaultPipelineConfig: PipelineConfig = {
  hybrid_search_enabled: true,
  reranking_enabled: true,
  mmr_diversity_enabled: true,
  context_compression_enabled: true,
  groundedness_check_enabled: true,
  agentic_mode_enabled: false,
  query_rewriting_enabled: true,
  dense_top_k: 30,
  sparse_top_k: 30,
  rerank_top_k: 8,
  final_top_k: 5,
  mmr_lambda: 0.7,
  temperature: 0.3,
  max_output_tokens: 2048,
};

export const useSettingsStore = create<SettingsState>((set) => ({
  providerKeys: { gemini: '', groq: '', openrouter: '', huggingface: '' },
  setProviderKey: (provider, key) =>
    set((s) => ({ providerKeys: { ...s.providerKeys, [provider]: key } })),

  providerStatus: {},
  setProviderStatus: (providerStatus) => set({ providerStatus }),

  providerPriority: ['gemini', 'groq', 'openrouter', 'huggingface'],
  setProviderPriority: (providerPriority) => set({ providerPriority }),

  pipelineConfig: defaultPipelineConfig,
  updatePipelineConfig: (updates) =>
    set((s) => ({ pipelineConfig: { ...s.pipelineConfig, ...updates } })),
}));
