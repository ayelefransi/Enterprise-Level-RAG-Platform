"""LangGraph definitions: one subgraph per workflow, plus the supervisor's top-level graph.

Agent node functions are shared; each workflow is its own StateGraph so its
topology (and conditional loops) is explicit and testable.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from app.agents.nodes.evaluation import evaluate
from app.agents.nodes.generation import generate
from app.agents.nodes.memory import memory_load, memory_update
from app.agents.nodes.planner import plan
from app.agents.nodes.ranking import optimize, rerank
from app.agents.nodes.research import aggregate, compare, extract_bridge, grade_context, research_worker
from app.agents.nodes.retrieval import hop_retrieve, retrieve
from app.agents.nodes.supervisor import clarify, dispatch, insufficient, research_gate, review
from app.agents.nodes.understanding import requery, understand
from app.agents.state import AgentState

MAX_HOPS = 3
MAX_CORRECTIVE = 2


# ------------------------------------------------------------------ routing helpers

def after_review(retrieval_node: str):
    def route(state: Dict[str, Any]) -> str:
        action = (state.get("review") or {}).get("action")
        if action == "re_research":
            return retrieval_node
        if action == "regenerate":
            return "generate"
        return END
    return route


def ready_tasks(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    status = state.get("task_status") or {}
    tasks = (state.get("plan") or {}).get("tasks", [])
    return [t for t in tasks if t["kind"] in ("retrieve", "hop", "extract") and status.get(t["id"]) == "pending"
            and all(status.get(d) in ("done", "failed", "delegated") for d in t.get("depends_on", []))]


def fan_out(next_when_done: str):
    """Conditional edge: Send every ready subtask to a parallel research worker, or move on."""
    def route(state: Dict[str, Any]):
        ready = ready_tasks(state)
        if not ready:
            return next_when_done
        wave = f"wave-{sum(1 for v in (state.get('task_status') or {}).values() if v != 'pending') + 1}"
        return [Send("research_worker", {
            "task": t, "parallel_group": wave if len(ready) > 1 else None,
            "task_results": state.get("task_results") or {}, "understanding": state.get("understanding"),
        }) for t in ready]
    return route


def _tail(g: StateGraph, retrieval_node: str) -> None:
    """rerank → optimize → generate → verify → review (→ loop)."""
    for name, fn in (("rerank", rerank), ("optimize", optimize), ("generate", generate),
                     ("verify", _verify()), ("review", review)):
        g.add_node(name, fn)
    g.add_edge("rerank", "optimize")
    g.add_edge("optimize", "generate")
    g.add_edge("generate", "verify")
    g.add_edge("verify", "review")
    g.add_conditional_edges("review", after_review(retrieval_node), [retrieval_node, "generate", END])


def _verify():
    from app.agents.nodes.verification import verify
    return verify


# ------------------------------------------------------------------ workflows

def build_simple() -> StateGraph:
    """A: retrieve → rerank → optimize → generate → verify → review."""
    g = StateGraph(AgentState)
    g.add_node("retrieve", retrieve)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "rerank")
    _tail(g, "retrieve")
    return g


def build_conversational() -> StateGraph:
    """E: contextual retrieval (history-resolved query + memory) → … ; memory is loaded/updated at top level."""
    return build_simple()


def build_corrective() -> StateGraph:
    """C: retrieve → grade context → (re-query → retrieve)* → rerank → … → verify."""
    g = StateGraph(AgentState)
    g.add_node("retrieve", retrieve)
    g.add_node("grade_context", grade_context)
    g.add_node("requery", requery)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "grade_context")

    def after_grade(state):
        grade = (state.get("context_grade") or {}).get("grade")
        if grade != "relevant" and state.get("corrective_attempts", 0) < MAX_CORRECTIVE:
            return "requery"
        return "rerank"
    g.add_conditional_edges("grade_context", after_grade, ["requery", "rerank"])
    g.add_edge("requery", "retrieve")
    _tail(g, "retrieve")
    return g


def build_complex_research() -> StateGraph:
    """B: plan → parallel research waves (dependency-aware) → gate → rerank → … → verify."""
    g = StateGraph(AgentState)
    g.add_node("plan", plan)
    g.add_node("research_worker", research_worker)
    g.add_node("aggregate", aggregate)
    g.add_node("research_gate", research_gate)
    g.add_node("retrieve", retrieve)   # supervisor-requested re-research after failed verification
    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", fan_out("research_gate"), ["research_worker", "research_gate"])
    g.add_edge("research_worker", "aggregate")
    g.add_conditional_edges("aggregate", fan_out("research_gate"), ["research_worker", "research_gate"])

    def after_gate(state):
        return "research_worker_dispatch" if ready_tasks(state) else "rerank"
    g.add_node("research_worker_dispatch", lambda s: {})
    g.add_conditional_edges("research_gate", after_gate, ["research_worker_dispatch", "rerank"])
    g.add_conditional_edges("research_worker_dispatch", fan_out("rerank"), ["research_worker", "rerank"])
    g.add_edge("retrieve", "rerank")
    _tail(g, "retrieve")
    return g


def build_comparative() -> StateGraph:
    """D: plan (one task per document) → parallel doc retrieval → compare → rerank → … → verify."""
    g = StateGraph(AgentState)
    g.add_node("plan", plan)
    g.add_node("research_worker", research_worker)
    g.add_node("aggregate", aggregate)
    g.add_node("compare", compare)
    g.add_node("retrieve", retrieve)
    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", fan_out("compare"), ["research_worker", "compare"])
    g.add_edge("research_worker", "aggregate")
    g.add_conditional_edges("aggregate", fan_out("compare"), ["research_worker", "compare"])
    g.add_edge("compare", "rerank")
    g.add_edge("retrieve", "compare")
    _tail(g, "retrieve")
    return g


def build_multi_hop() -> StateGraph:
    """F: plan → hop 1 → extract bridge entities → hop 2 (→ …) → rerank → … → verify."""
    g = StateGraph(AgentState)
    g.add_node("plan", plan)
    g.add_node("hop_retrieve", hop_retrieve)
    g.add_node("extract_bridge", extract_bridge)
    g.add_edge(START, "plan")
    g.add_edge("plan", "hop_retrieve")

    def after_hop(state):
        hops = state.get("hops") or []
        if (state.get("review") or {}).get("action") == "re_research":
            return "rerank"
        if len(hops) >= MAX_HOPS or (len(hops) > 1 and hops[-1].get("new", 0) == 0):
            return "rerank"
        if len(hops) >= 2 and not state.get("bridge_entities"):
            return "rerank"
        return "extract_bridge"
    g.add_conditional_edges("hop_retrieve", after_hop, ["extract_bridge", "rerank"])

    def after_bridge(state):
        return "hop_retrieve" if state.get("bridge_entities") else "rerank"
    g.add_conditional_edges("extract_bridge", after_bridge, ["hop_retrieve", "rerank"])
    _tail(g, "hop_retrieve")
    return g


WORKFLOW_BUILDERS = {
    "simple": build_simple,
    "complex_research": build_complex_research,
    "corrective": build_corrective,
    "comparative": build_comparative,
    "conversational": build_conversational,
    "multi_hop": build_multi_hop,
}


def finalize_node(state: Dict[str, Any]) -> Dict[str, Any]:
    from app.agents.runtime import build_final
    return {"final": build_final(state)}


APPEND_KEYS = ("agent_runs", "tool_calls", "errors", "research_notes", "hops")


def workflow_node(subgraph):
    """Run a workflow subgraph and return only its delta.

    Returning the subgraph's full final state would re-apply append-only
    reducers to entries the parent already holds (duplicated agent runs).
    """
    async def run(state: Dict[str, Any], config: RunnableConfig) -> Dict[str, Any]:
        sub_config = {"configurable": {"exec": config["configurable"]["exec"]},
                      "recursion_limit": config.get("recursion_limit", 60)}
        result = await subgraph.ainvoke(state, sub_config)
        delta = {}
        for k, v in result.items():
            if k in APPEND_KEYS:
                delta[k] = v[len(state.get(k) or []):]
            elif state.get(k) != v:
                delta[k] = v
        return delta
    return run


@lru_cache(maxsize=1)
def build_main_graph():
    """memory_load → understand → dispatch → <workflow | clarify | insufficient> → evaluate → memory_update → finalize."""
    g = StateGraph(AgentState)
    g.add_node("memory_load", memory_load)
    g.add_node("understand", understand)
    g.add_node("dispatch", dispatch)
    g.add_node("clarify", clarify)
    g.add_node("insufficient", insufficient)
    g.add_node("evaluate", evaluate)
    g.add_node("memory_update", memory_update)
    g.add_node("finalize", finalize_node)
    for name, builder in WORKFLOW_BUILDERS.items():
        g.add_node(f"wf_{name}", workflow_node(builder().compile()))

    g.add_edge(START, "memory_load")
    g.add_edge("memory_load", "understand")
    g.add_edge("understand", "dispatch")

    def after_dispatch(state):
        route = state.get("route") or {}
        if route.get("action") == "clarify":
            return "clarify"
        if route.get("action") in ("insufficient", "direct"):
            return "insufficient"
        return f"wf_{route['workflow']}"
    g.add_conditional_edges("dispatch", after_dispatch,
                            ["clarify", "insufficient"] + [f"wf_{n}" for n in WORKFLOW_BUILDERS])
    for n in WORKFLOW_BUILDERS:
        g.add_edge(f"wf_{n}", "evaluate")
    g.add_edge("clarify", "memory_update")
    g.add_edge("insufficient", "memory_update")
    g.add_edge("evaluate", "memory_update")
    g.add_edge("memory_update", "finalize")
    g.add_edge("finalize", END)
    return g.compile()


def graph_topology() -> Dict[str, Any]:
    """Static node/edge lists per workflow for the frontend graph view."""
    out = {}
    for name, builder in WORKFLOW_BUILDERS.items():
        gd = builder().compile().get_graph()
        out[name] = {"nodes": [n for n in gd.nodes if not n.startswith("__")] ,
                     "edges": [{"source": e.source, "target": e.target, "conditional": e.conditional}
                               for e in gd.edges]}
    return out
