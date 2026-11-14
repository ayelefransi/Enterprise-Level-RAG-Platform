"""Planning Agent: dependency-aware decomposition into subtasks."""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List

from app.agents.base import AgentScope, agent_node
from app.agents.llm import MalformedOutputError
from app.agents.schemas import Plan, PlanTask
from app.services.retrieval import resolve_document_names

MAX_COMPARE_DOCS = 5


def template_plan(u: Dict[str, Any], workflow: str, docs: List[Dict[str, Any]]) -> Plan:
    q = u.get("resolved_query") or u["normalized_query"]
    tasks: List[PlanTask] = []
    if workflow == "comparative":
        for i, d in enumerate(docs[:MAX_COMPARE_DOCS], 1):
            tasks.append(PlanTask(id=f"t{i}", kind="retrieve", target_document=d["id"], query=q,
                                  description=f"Retrieve evidence relevant to the question from '{d['name']}'"))
        n = len(tasks)
        tasks.append(PlanTask(id=f"t{n + 1}", kind="compare", description="Compare statements across documents "
                              "and identify contradictions", depends_on=[t.id for t in tasks]))
        tasks.append(PlanTask(id=f"t{n + 2}", kind="verify", description="Verify each comparison claim",
                              depends_on=[f"t{n + 1}"]))
        tasks.append(PlanTask(id=f"t{n + 3}", kind="synthesize", description="Write a structured comparison report",
                              depends_on=[f"t{n + 2}"]))
        rationale = f"one retrieval task per document ({len(docs[:MAX_COMPARE_DOCS])}), run in parallel"
    elif workflow == "multi_hop":
        tasks = [
            PlanTask(id="t1", kind="hop", query=q, description="First hop: find the bridging fact"),
            PlanTask(id="t2", kind="extract", description="Extract bridge entities from first-hop evidence",
                     depends_on=["t1"]),
            PlanTask(id="t3", kind="hop", description="Second hop: retrieve using the bridge entities",
                     depends_on=["t2"]),
            PlanTask(id="t4", kind="synthesize", description="Combine both hops into the answer", depends_on=["t3"]),
        ]
        rationale = "chain of retrievals where each hop depends on entities found in the previous one"
    else:
        queries = u.get("search_queries") or [q]
        for i, sq in enumerate(queries[:4], 1):
            tasks.append(PlanTask(id=f"t{i}", kind="retrieve", query=sq, description=f"Research: {sq}"))
        for j, e in enumerate(u.get("entities", [])[:2], len(tasks) + 1):
            tasks.append(PlanTask(id=f"t{j}", kind="retrieve", query=f"{e} {q}"[:300],
                                  description=f"Gather evidence about '{e}'"))
        tasks.append(PlanTask(id=f"t{len(tasks) + 1}", kind="synthesize", description="Synthesize findings",
                              depends_on=[t.id for t in tasks]))
        rationale = "independent research angles run in parallel, then synthesized"
    return Plan(goal=q, tasks=tasks, rationale=rationale).validate_dependencies()


SYSTEM = """You are the Planning Agent. Break the question into 2-7 executable subtasks for a document research
system. Task kinds: retrieve (search documents; give a focused `query`; set `target_document` to a document id
when the task concerns one document), extract, compare, verify, synthesize. Use `depends_on` with task ids when a
task needs another task's results; independent tasks have no dependencies so they can run in parallel.
Use ids t1, t2, ...  Available documents (id: name):
{docs}"""


@agent_node("plan", inputs=["understanding", "workflow"], outputs=["plan"],
            on_error=lambda s, e: {"plan": template_plan(s["understanding"], s.get("workflow", ""), []).model_dump()},
            reason=lambda s: f"workflow '{s.get('workflow')}' requires decomposition")
async def plan(state: Dict[str, Any], scope: AgentScope) -> Dict[str, Any]:
    u, wf = state["understanding"], state.get("workflow", "complex_research")
    all_docs = [d for d in await scope.tool("list_documents") if d["status"] == "indexed"]
    docs = all_docs
    if wf == "comparative":
        named = await asyncio.to_thread(resolve_document_names, scope.ctx.tctx, u.get("target_documents", []))
        picked = [d for d in all_docs if d["id"] in set(named.values())]
        docs = picked if len(picked) >= 2 else all_docs
    result = template_plan(u, wf, docs)
    scope.method = "template"
    if scope.llm.available() and wf == "complex_research":
        listing = "\n".join(f"{d['id']}: {d['name']}" for d in all_docs[:30])
        try:
            llm_plan, _ = await scope.llm.structured(SYSTEM.format(docs=listing),
                                                     f"Question: {u['normalized_query']}", Plan)
            valid_docs = {d["id"] for d in all_docs}
            for t in llm_plan.tasks:
                if t.target_document and t.target_document not in valid_docs:
                    t.target_document = None   # never let a plan reach outside the accessible scope
                if t.kind == "retrieve" and not t.query:
                    t.query = t.description
            if any(t.kind == "retrieve" for t in llm_plan.tasks):
                result = llm_plan.validate_dependencies()
                scope.method = "llm"
        except MalformedOutputError:
            scope.status_override = "fallback"
            scope.method = "template (llm output malformed)"
    parallel = sum(1 for t in result.tasks if not t.depends_on and t.kind in ("retrieve", "hop"))
    scope.decision = f"{len(result.tasks)} subtasks ({parallel} independent → parallel): {result.rationale}"
    await scope.ctx.emit("plan_created", "planner", tasks=[t.model_dump() for t in result.tasks])
    return {"plan": result.model_dump(), "task_status": {t.id: "pending" for t in result.tasks}}
