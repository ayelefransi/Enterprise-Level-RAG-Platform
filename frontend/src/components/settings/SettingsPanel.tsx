import React, { useState, useEffect } from 'react';
import { useSettingsStore } from '@/stores/settingsStore';
import { api } from '@/services/api';
import { motion } from 'framer-motion';
import {
  Key, CheckCircle, XCircle, Loader, GripVertical,
  Settings, Zap, Eye, EyeOff, TestTube
} from 'lucide-react';

const PROVIDER_INFO: Record<string, { label: string; description: string; color: string }> = {
  gemini: { label: 'Google Gemini', description: 'Gemini 2.0 Flash (generous free tier)', color: '#4285f4' },
  groq: { label: 'Groq', description: 'Llama 3.3 70B (ultra-fast, free tier)', color: '#f55036' },
  openrouter: { label: 'OpenRouter', description: 'Free open models ($0)', color: '#6366f1' },
  huggingface: { label: 'HuggingFace', description: 'Embeddings + reranking + generation', color: '#ffbd45' },
};

const TOGGLE_CONFIG = [
  { key: 'hybrid_search_enabled', label: 'Hybrid Search', desc: 'Dense + BM25 retrieval with RRF fusion' },
  { key: 'query_rewriting_enabled', label: 'Query Rewriting', desc: 'LLM rewrites vague queries into explicit search' },
  { key: 'reranking_enabled', label: 'Cross-Encoder Reranking', desc: 'Rerank candidates with cross-encoder model' },
  { key: 'mmr_diversity_enabled', label: 'MMR Diversity', desc: 'Remove near-duplicate chunks from context' },
  { key: 'context_compression_enabled', label: 'Context Compression', desc: 'Extract only query-relevant sentences' },
  { key: 'groundedness_check_enabled', label: 'Groundedness Check', desc: 'Verify each sentence is supported by context' },
  { key: 'agentic_mode_enabled', label: 'Agentic Multi-Hop', desc: 'Iterative retrieval for complex questions' },
];

export const SettingsPanel: React.FC = () => {
  const { providerKeys, setProviderKey, pipelineConfig, updatePipelineConfig, providerPriority } = useSettingsStore();
  const [showKeys, setShowKeys] = useState<Record<string, boolean>>({});
  const [testResults, setTestResults] = useState<Record<string, boolean | null>>({});
  const [testing, setTesting] = useState<Record<string, boolean>>({});
  const [keyInputs, setKeyInputs] = useState<Record<string, string>>({});

  useEffect(() => {
    // Load current pipeline config
    api.settings.getPipeline().then((config) => {
      updatePipelineConfig(config);
    }).catch(() => {});
  }, []);

  const handleSaveKey = async (provider: string) => {
    const key = keyInputs[provider] || '';
    try {
      await api.settings.updateKey(provider, key);
      setProviderKey(provider, key);
    } catch {}
  };

  const handleTest = async (provider: string) => {
    setTesting(prev => ({ ...prev, [provider]: true }));
    setTestResults(prev => ({ ...prev, [provider]: null }));
    try {
      const result = await api.settings.testProvider(provider);
      setTestResults(prev => ({ ...prev, [provider]: result.success }));
    } catch {
      setTestResults(prev => ({ ...prev, [provider]: false }));
    }
    setTesting(prev => ({ ...prev, [provider]: false }));
  };

  const handleToggle = async (key: string) => {
    const newValue = !(pipelineConfig as any)[key];
    updatePipelineConfig({ [key]: newValue });
    try {
      await api.settings.updatePipeline({ [key]: newValue });
    } catch {}
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%' }}>
      <header style={{
        height: '56px', borderBottom: '1px solid var(--glass-border)',
        background: 'var(--glass-bg)', backdropFilter: 'blur(20px)',
        display: 'flex', alignItems: 'center', padding: '0 24px',
      }}>
        <h2 style={{ fontSize: '15px', fontWeight: 700, color: 'var(--neutral-800)' }}>
          Settings & Provider Management
        </h2>
      </header>

      <div style={{ flex: 1, overflowY: 'auto', padding: '24px' }}>
        <div style={{ maxWidth: '700px', margin: '0 auto' }}>
          {/* Provider Management */}
          <h3 style={{
            fontSize: '13px', fontWeight: 600, textTransform: 'uppercase',
            letterSpacing: '0.05em', color: 'var(--neutral-500)', marginBottom: '16px',
            display: 'flex', alignItems: 'center', gap: '8px',
          }}>
            <Key size={14} style={{ color: 'var(--accent-500)' }} />
            LLM Providers (Free Tier)
          </h3>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '12px', marginBottom: '40px' }}>
            {providerPriority.map((provider, index) => {
              const info = PROVIDER_INFO[provider];
              if (!info) return null;

              return (
                <motion.div
                  key={provider}
                  className="glass-card"
                  style={{ padding: '16px 20px' }}
                  layout
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: '12px', marginBottom: '12px' }}>
                    <GripVertical size={16} style={{ color: 'var(--neutral-300)', cursor: 'grab' }} />
                    <div style={{
                      width: '8px', height: '8px', borderRadius: '50%',
                      background: info.color,
                    }} />
                    <div style={{ flex: 1 }}>
                      <p style={{ fontSize: '14px', fontWeight: 600, color: 'var(--neutral-800)' }}>
                        {info.label}
                      </p>
                      <p style={{ fontSize: '11px', color: 'var(--neutral-400)' }}>
                        {info.description}
                      </p>
                    </div>
                    <span className="badge badge--neutral" style={{ fontSize: '10px' }}>
                      #{index + 1} priority
                    </span>
                  </div>

                  <div style={{ display: 'flex', gap: '8px', alignItems: 'center' }}>
                    <div style={{ flex: 1, position: 'relative' }}>
                      <input
                        className="input"
                        type={showKeys[provider] ? 'text' : 'password'}
                        placeholder={`${info.label} API Key`}
                        value={keyInputs[provider] ?? providerKeys[provider] ?? ''}
                        onChange={(e) => setKeyInputs(prev => ({ ...prev, [provider]: e.target.value }))}
                        style={{ paddingRight: '36px', fontSize: '12px' }}
                      />
                      <button
                        onClick={() => setShowKeys(prev => ({ ...prev, [provider]: !prev[provider] }))}
                        style={{
                          position: 'absolute', right: '8px', top: '50%',
                          transform: 'translateY(-50%)', background: 'none',
                          border: 'none', cursor: 'pointer', color: 'var(--neutral-400)',
                          padding: '4px',
                        }}
                      >
                        {showKeys[provider] ? <EyeOff size={14} /> : <Eye size={14} />}
                      </button>
                    </div>
                    <button
                      className="btn btn--ghost btn--sm"
                      onClick={() => handleSaveKey(provider)}
                    >
                      Save
                    </button>
                    <button
                      className="btn btn--ghost btn--sm"
                      onClick={() => handleTest(provider)}
                      disabled={testing[provider]}
                    >
                      {testing[provider] ? (
                        <Loader size={14} className="animate-spin" />
                      ) : testResults[provider] === true ? (
                        <CheckCircle size={14} style={{ color: 'var(--accent-500)' }} />
                      ) : testResults[provider] === false ? (
                        <XCircle size={14} style={{ color: 'var(--danger)' }} />
                      ) : (
                        <TestTube size={14} />
                      )}
                      Test
                    </button>
                  </div>
                </motion.div>
              );
            })}
          </div>

          {/* Pipeline Toggles */}
          <h3 style={{
            fontSize: '13px', fontWeight: 600, textTransform: 'uppercase',
            letterSpacing: '0.05em', color: 'var(--neutral-500)', marginBottom: '16px',
            display: 'flex', alignItems: 'center', gap: '8px',
          }}>
            <Settings size={14} style={{ color: 'var(--accent-500)' }} />
            Pipeline Stages
          </h3>

          <p style={{ fontSize: '12px', color: 'var(--neutral-400)', marginBottom: '16px' }}>
            Toggle stages on/off to see their impact on quality via the Eval Dashboard.
          </p>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
            {TOGGLE_CONFIG.map((toggle) => (
              <div
                key={toggle.key}
                className="glass-card"
                style={{
                  padding: '14px 18px',
                  display: 'flex', alignItems: 'center', justifyContent: 'space-between',
                }}
              >
                <div>
                  <p style={{ fontSize: '13px', fontWeight: 600, color: 'var(--neutral-800)' }}>
                    {toggle.label}
                  </p>
                  <p style={{ fontSize: '11px', color: 'var(--neutral-400)', marginTop: '2px' }}>
                    {toggle.desc}
                  </p>
                </div>
                <button
                  className={`toggle ${(pipelineConfig as any)[toggle.key] ? 'toggle--active' : ''}`}
                  onClick={() => handleToggle(toggle.key)}
                />
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
