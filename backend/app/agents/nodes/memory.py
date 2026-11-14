"""Memory Agent: loads scoped short/long-term memory and writes it back after the run."""

from __future__ import annotations

from typing import Any, Dict

from app.agents.base import AgentScope, agent_node
from app.services import memory as mem


@agent_node("memory_load", inputs=["conversation_id", "query"], outputs=["history", "memory_context"],
            on_skip=lambda s: {"memory_context": []},
            on_error=lambda s, e: {"memory_context": [], "history": s.get("history", [])},
            reason=lambda s: "conversation id present" if s.get("conversation_id") else "load long-term memory")
async def memory_load(state: Dict[str, Any], scope: AgentScope) -> Dict[str, Any]:
    tctx = scope.ctx.tctx
    history = state.get("history") or []
    if state.get("conversation_id") and not history:
        import asyncio
        history = await asyncio.to_thread(mem.history, tctx, state["conversation_id"])
    items = await scope.tool("retrieve_memory", query=state["query"], limit=5)
    scope.decision = f"Loaded {len(history)} recent turns and {len(items)} long-term memory items"
    scope.method = "scoped_lookup"
    return {"history": history, "memory_context": items}


@agent_node("memory_update", inputs=["conversation_id", "final"], outputs=[],
            on_skip=lambda s: {}, on_error=lambda s, e: {},
            reason=lambda s: "persist conversation turn" if s.get("conversation_id") else "no conversation")
async def memory_update(state: Dict[str, Any], scope: AgentScope) -> Dict[str, Any]:
    conv = state.get("conversation_id")
    if not conv:
        scope.decision = "No conversation id — nothing to persist"
        return {}
    import asyncio
    tctx = scope.ctx.tctx
    final = state.get("final") or {}
    answer = final.get("answer") or (state.get("generation") or {}).get("answer", "")
    await asyncio.to_thread(mem.append_turns, tctx, conv, [
        {"role": "user", "content": state["query"]},
        {"role": "assistant", "content": answer, "run_id": state.get("run_id"),
         "citations": final.get("citations", [])},
    ])
    saved = 0
    if (state.get("verification") or {}).get("status") in ("passed", "partial") and answer:
        summary = f"Q: {state['query'][:300]}\nA: {answer[:600]}"
        await scope.tool("save_memory", kind="conversation_summary", content=summary, approved=False,
                         ttl_days=30, conversation_id=conv)
        saved += 1
    if state.get("collection_ids"):
        await scope.tool("save_memory", kind="knowledge_base_selection",
                         content="Selected collections: " + ", ".join(state["collection_ids"]), ttl_days=90,
                         conversation_id=conv)
        saved += 1
    scope.decision = f"Stored the turn in conversation {conv[:8]} and {saved} memory record(s)"
    return {}
