import React, { useEffect } from 'react';
import { useAppStore } from '@/stores/appStore';
import { ChatPanel } from '@/components/chat/ChatPanel';
import { DocumentPanel } from '@/components/documents/DocumentPanel';
import { EvalDashboard } from '@/components/eval/EvalDashboard';
import { SettingsPanel } from '@/components/settings/SettingsPanel';
import { PipelineTracePanel } from '@/components/pipeline/PipelineTracePanel';
import { Sidebar } from '@/components/shared/Sidebar';
import { motion, AnimatePresence } from 'framer-motion';
import type { TabId } from '@/types';

const tabComponents: Record<TabId, React.FC> = {
  chat: ChatPanel,
  documents: DocumentPanel,
  eval: EvalDashboard,
  settings: SettingsPanel,
};

const App: React.FC = () => {
  const { activeTab, activeTrace, inspectorOpen, sidebarOpen, setSidebarOpen } = useAppStore();

  const ActiveComponent = tabComponents[activeTab];

  return (
    <div className="layout-root">
      {/* Mobile backdrop */}
      {sidebarOpen && (
        <div className="sidebar-backdrop" onClick={() => setSidebarOpen(false)} />
      )}

      {/* Sidebar */}
      <Sidebar />

      {/* Main area */}
      <div className="main-area">
        <AnimatePresence mode="wait">
          <motion.div
            key={activeTab}
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -8 }}
            transition={{ duration: 0.2 }}
            style={{ flex: 1, display: 'flex', flexDirection: 'column', overflow: 'hidden' }}
          >
            <ActiveComponent />
          </motion.div>
        </AnimatePresence>
      </div>

      {/* Inspector / Trace Panel */}
      <AnimatePresence>
        {inspectorOpen && activeTrace && (
          <motion.div
            className="inspector-panel"
            initial={{ width: 0, opacity: 0 }}
            animate={{ width: 420, opacity: 1 }}
            exit={{ width: 0, opacity: 0 }}
            transition={{ duration: 0.3, ease: 'easeInOut' }}
          >
            <PipelineTracePanel trace={activeTrace} />
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
};

export default App;
