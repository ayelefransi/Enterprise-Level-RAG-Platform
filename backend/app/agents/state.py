"""Shared, typed execution state for the LangGraph agent graphs.

Fields written by parallel branches use reducers so concurrent updates merge
deterministically instead of overwriting each other.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Dict, List, Optional, TypedDict


def merge_evidence(left: List[Dict[str, Any]], right: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Union by chunk_id; keep the best score per signal and the first provenance."""
    out: Dict[str, Dict[str, Any]] = {e["chunk_id"]: e for e in (left or [])}
    for e in right or []:
        cur = out.get(e["chunk_id"])
        if cur is None:
            out[e["chunk_id"]] = e
            continue
        scores = dict(cur.get("scores", {}))
        for k, v in (e.get("scores") or {}).items():
            scores[k] = max(scores.get(k, float("-inf")), v)
        out[e["chunk_id"]] = {**cur, "scores": scores}
    return list(out.values())


def merge_dict(left: Dict[str, Any], right: Dict[str, Any]) -> Dict[str, Any]:
    return {**(left or {}), **(right or {})}


class AgentState(TypedDict, total=False):
    # ---- request (immutable after start)
    run_id: str
    correlation_id: str
    organization_id: str
    workspace_id: str
    user_id: str
    role: str
    conversation_id: Optional[str]
    query: str
    history: List[Dict[str, str]]          # [{role, content}] recent turns (short-term memory)
    collection_ids: List[str]
    document_ids: List[str]
    requested_workflow: Optional[str]
    stream: bool

    # ---- memory agent
    memory_context: List[Dict[str, Any]]

    # ---- query understanding / supervisor
    understanding: Dict[str, Any]
    route: Dict[str, Any]
    workflow: str

    # ---- planning / research
    plan: Dict[str, Any]
    task_status: Annotated[Dict[str, str], merge_dict]       # task_id → pending|done|failed
    task_results: Annotated[Dict[str, Dict[str, Any]], merge_dict]
    research_iteration: int
    research_notes: Annotated[List[Dict[str, Any]], operator.add]
    hops: Annotated[List[Dict[str, Any]], operator.add]
    bridge_entities: List[str]

    # ---- evidence pipeline
    evidence: Annotated[List[Dict[str, Any]], merge_evidence]
    ranked_evidence: List[Dict[str, Any]]
    context: List[Dict[str, Any]]
    context_stats: Dict[str, Any]
    context_grade: Dict[str, Any]
    corrective_attempts: int
    comparison: Dict[str, Any]

    # ---- generation / verification / review
    generation: Dict[str, Any]
    generation_attempts: int
    regeneration_hint: str
    verification: Dict[str, Any]
    review: Dict[str, Any]
    iteration: int

    # ---- evaluation / final
    evaluation: Dict[str, Any]
    final: Dict[str, Any]
    status: str

    # ---- observability (append-only)
    agent_runs: Annotated[List[Dict[str, Any]], operator.add]
    tool_calls: Annotated[List[Dict[str, Any]], operator.add]
    errors: Annotated[List[Dict[str, Any]], operator.add]
