import React, { useEffect } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { X } from 'lucide-react';
import { useAppStore } from '@/stores/appStore';
import { api } from '@/services/api';
import { ChatPanel } from '@/components/chat/ChatPanel';
import { DocumentPanel } from '@/components/documents/DocumentPanel';
import { SettingsPage } from '@/pages/SettingsPage';
import { PipelineTracePanel } from '@/components/pipeline/PipelineTracePanel';
import { Sidebar } from '@/components/shared/Sidebar';
import { RunTrace } from '@/components/agents/RunInspector';
import { OverviewPage } from '@/pages/OverviewPage';
import { AgentStudio } from '@/pages/AgentStudio';
import { ExecutionExplorer } from '@/pages/ExecutionExplorer';
import { CollectionsPage, KnowledgeGraphPage, RetrievalPlayground } from '@/pages/KnowledgePages';
import { ResearchWorkspace } from '@/pages/ResearchWorkspace';
import { AnalyticsPage, EvaluationCenter } from '@/pages/InsightPages';
import type { TabId } from '@/types';

const tabComponents: Record<TabId, React.FC> = {
  overview: OverviewPage,
  chat: ChatPanel,
  studio: AgentStudio,
  explorer: ExecutionExplorer,
  documents: DocumentPanel,
  collections: CollectionsPage,
  playground: RetrievalPlayground,
  research: ResearchWorkspace,
  graph: KnowledgeGraphPage,
  eval: EvaluationCenter,
  analytics: AnalyticsPage,
  settings: SettingsPage,
};

const App: React.FC = () => {
  const { activeTab, activeTrace, agentTrace, inspectorOpen, setInspectorOpen, sidebarOpen, setSidebarOpen,
    setDocuments, workspaceId } = useAppStore();
  const ActiveComponent = tabComponents[activeTab];

  useEffect(() => {
    api.documents.list().then(setDocuments).catch(() => {});
  }, [workspaceId, setDocuments]);

  return (
    <div className="layout-root">
      {sidebarOpen && <div className="sidebar-backdrop" onClick={() => setSidebarOpen(false)} />}
      <Sidebar />
      <div className="main-area">
        <AnimatePresence mode="wait">
          <motion.div key={activeTab + (workspaceId || '')} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -8 }} transition={{ duration: 0.18 }}
            style={{ flex: 1, display: 'flex', flexDirection: 'column', overflow: 'hidden' }}>
            <ActiveComponent />
          </motion.div>
        </AnimatePresence>
      </div>
      <AnimatePresence>
        {inspectorOpen && (activeTrace || agentTrace) && (
          <motion.div className="inspector-panel inspector-panel--wide" initial={{ width: 0, opacity: 0 }}
            animate={{ opacity: 1, width: agentTrace ? 560 : 420 }} exit={{ width: 0, opacity: 0 }} transition={{ duration: 0.25 }}>
            {agentTrace ? (
              <div style={{ padding: 16, overflowY: 'auto', height: '100%' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
                  <h3 style={{ fontSize: 15 }}>Execution trace</h3>
                  <button className="btn btn--ghost btn--sm" aria-label="Close trace" onClick={() => setInspectorOpen(false)}><X size={14} /></button>
                </div>
                <RunTrace final={agentTrace} compact />
              </div>
            ) : activeTrace && <PipelineTracePanel trace={activeTrace} />}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
};

export default App;
