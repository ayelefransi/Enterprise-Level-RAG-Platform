import React, { useMemo } from 'react';
import { ReactFlow, Background, Controls, MarkerType, type Edge, type Node, Handle, Position } from '@xyflow/react';
import '@xyflow/react/dist/style.css';
import type { AgentEvent, AgentRun } from '@/types/agents';

export const AGENT_NAMES: Record<string, string> = {
  supervisor: 'Supervisor', query_understanding: 'Query Understanding', planner: 'Planner', retrieval: 'Retrieval',
  research: 'Research', reranking: 'Reranking', context_optimizer: 'Context Optimizer', generation: 'Generation',
  verification: 'Verification', evaluation: 'Evaluation', memory: 'Memory',
};

export const STATUS_COLORS: Record<string, string> = {
  completed: 'var(--success)', running: 'var(--info)', fallback: 'var(--warning)', timeout: 'var(--danger)',
  failed: 'var(--danger)', skipped: 'var(--neutral-400)', cancelled: 'var(--neutral-500)', pending: 'var(--neutral-300)',
};

export type GraphRun = Pick<AgentRun, 'exec_id' | 'agent_id' | 'node' | 'parallel_group' | 'latency_ms' | 'decision_summary'>
  & { status: string };

/** Live view: reconstruct agent runs from streamed execution events. */
export function runsFromEvents(events: AgentEvent[]): GraphRun[] {
  const byExec = new Map<string, GraphRun>();
  const order: string[] = [];
  for (const e of events) {
    const p = e.payload || {};
    if (e.type === 'agent_started' && p.exec_id) {
      byExec.set(p.exec_id, { exec_id: p.exec_id, agent_id: e.agent_id || '', node: p.node, status: 'running',
        parallel_group: p.parallel_group, latency_ms: 0, decision_summary: p.reason || '' });
      order.push(p.exec_id);
    } else if (e.type === 'agent_completed' && p.exec_id && byExec.has(p.exec_id)) {
      const r = byExec.get(p.exec_id)!;
      byExec.set(p.exec_id, { ...r, status: p.status, latency_ms: p.latency_ms, decision_summary: p.decision || r.decision_summary });
    } else if (e.type === 'agent_skipped') {
      const id = `skip-${e.seq}`;
      byExec.set(id, { exec_id: id, agent_id: e.agent_id || '', node: p.node, status: 'skipped', parallel_group: null,
        latency_ms: 0, decision_summary: p.reason || 'skipped' });
      order.push(id);
    }
  }
  return order.map((id) => byExec.get(id)!);
}

/** Group consecutive runs that share a parallel group into one row. */
function rows(runs: GraphRun[]): GraphRun[][] {
  const out: GraphRun[][] = [];
  for (const r of runs) {
    const last = out[out.length - 1];
    if (last && r.parallel_group && last[0].parallel_group === r.parallel_group) last.push(r);
    else out.push([r]);
  }
  return out;
}

const AgentNode: React.FC<{ data: { run: GraphRun; selected: boolean } }> = ({ data }) => {
  const { run, selected } = data;
  const color = STATUS_COLORS[run.status] || 'var(--neutral-400)';
  return (
    <div className="agent-node" style={{ borderColor: selected ? 'var(--accent-600)' : color,
      boxShadow: selected ? '0 0 0 3px rgba(0,217,126,0.25)' : undefined }}>
      <Handle type="target" position={Position.Top} style={{ opacity: 0 }} />
      <div className="agent-node__head">
        <span className="agent-node__dot" style={{ background: color }} />
        <strong>{AGENT_NAMES[run.agent_id] || run.agent_id}</strong>
      </div>
      <div className="agent-node__meta">
        <span>{run.node}</span>
        <span>{run.status === 'running' ? 'running…' : `${Math.round(run.latency_ms)} ms`}</span>
      </div>
      {run.parallel_group && <div className="agent-node__group">∥ {run.parallel_group}</div>}
      <Handle type="source" position={Position.Bottom} style={{ opacity: 0 }} />
    </div>
  );
};

const nodeTypes = { agent: AgentNode };

export const ExecutionGraph: React.FC<{ runs: GraphRun[]; selected?: string | null; onSelect?: (execId: string) => void;
  height?: number }> = ({ runs, selected, onSelect, height = 520 }) => {
  const { nodes, edges } = useMemo(() => {
    const rs = rows(runs);
    const W = 190, H = 96;
    const nodes: Node[] = [];
    const edges: Edge[] = [];
    rs.forEach((row, ri) => {
      row.forEach((run, ci) => {
        nodes.push({ id: run.exec_id, type: 'agent', position: { x: (ci - (row.length - 1) / 2) * W, y: ri * H },
          data: { run, selected: run.exec_id === selected }, draggable: false });
        if (ri > 0) {
          for (const prev of rs[ri - 1]) {
            edges.push({ id: `${prev.exec_id}-${run.exec_id}`, source: prev.exec_id, target: run.exec_id,
              animated: run.status === 'running', markerEnd: { type: MarkerType.ArrowClosed },
              style: { stroke: run.status === 'skipped' ? 'var(--neutral-300)' : 'var(--neutral-400)',
                strokeDasharray: run.status === 'skipped' ? '4 4' : undefined } });
          }
        }
      });
    });
    return { nodes, edges };
  }, [runs, selected]);

  if (!runs.length) {
    return <div className="empty-state">No agent activity yet.</div>;
  }
  return (
    <div style={{ height, border: '1px solid var(--glass-border)', borderRadius: 'var(--radius-md)', background: 'white' }}>
      <ReactFlow nodes={nodes} edges={edges} nodeTypes={nodeTypes} fitView minZoom={0.2} proOptions={{ hideAttribution: true }}
        onNodeClick={(_, n) => onSelect?.(n.id)} nodesConnectable={false}>
        <Background gap={16} color="#eef0f2" />
        <Controls showInteractive={false} />
      </ReactFlow>
    </div>
  );
};
