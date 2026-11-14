"""End-to-end tests of all six workflows and failure scenarios (deterministic: no network, scripted LLMs)."""

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.agents.runtime import AgentQueryRequest, AgentRuntime, registry
from app.db.models import AgentConfiguration, AgentExecution, WorkflowEvent, WorkflowRun
from app.db.session import session_scope
from tests.conftest import ScriptedProvider, answer_from_sources, make_router, make_tenant, tctx_of


def run_query(ctx, query, provider=None, **kw):
    rt = AgentRuntime(router=make_router(provider))
    return asyncio.run(rt.run(AgentQueryRequest(query=query, **kw), tctx_of(ctx)))


def agents(final):
    return [r["agent_id"] for r in final["agent_runs"]]


def nodes(final):
    return [r["node"] for r in final["agent_runs"]]


def assert_common(final):
    ids = [r["exec_id"] for r in final["agent_runs"]]
    assert len(ids) == len(set(ids)), "agent runs duplicated across subgraph boundary"
    assert final["correlation_id"] and final["run_id"]
    for r in final["agent_runs"]:
        assert r["status"] in ("completed", "fallback", "skipped", "timeout", "failed")
        assert "latency_ms" in r


# ------------------------------------------------------------------ workflows A–F

def test_workflow_a_simple(ctx, corpus):
    f = run_query(ctx, "What is the minimum password length?", workflow="simple")
    assert_common(f)
    assert f["workflow"] == "simple"
    assert nodes(f)[:3] == ["memory_load", "understand", "dispatch"]
    for n in ("retrieve", "rerank", "optimize", "generate", "verify", "review", "evaluate"):
        assert n in nodes(f)
    assert "plan" not in nodes(f) and "planner" in f["routing"]["agents_skipped"]
    assert f["citations"], "extractive answer must cite real evidence"
    assert f["verification"]["status"] in ("passed", "partial")
    assert f["generation_method"] == "extractive_no_llm"
    with session_scope() as s:
        run = s.get(WorkflowRun, f["run_id"])
        assert run.status == "completed" and run.workflow == "simple"
        assert s.query(AgentExecution).filter_by(run_id=f["run_id"]).count() == len(f["agent_runs"])
        assert s.query(WorkflowEvent).filter_by(run_id=f["run_id"]).count() == len(f["events"])


def test_workflow_b_complex_research_runs_parallel_subtasks(ctx, corpus):
    f = run_query(ctx, "Analyze the implications of the password and remote access rules for administrators")
    assert_common(f)
    assert f["workflow"] == "complex_research"
    workers = [r for r in f["agent_runs"] if r["node"] == "research_worker"]
    assert len(workers) >= 2
    groups = [w["parallel_group"] for w in workers if w["parallel_group"]]
    assert groups and max(groups.count(g) for g in set(groups)) >= 2, "independent subtasks ran in one parallel wave"
    assert f["plan"]["tasks"] and any(t["depends_on"] for t in f["plan"]["tasks"])
    assert "research_gate" in nodes(f)


def test_workflow_c_corrective_requeries_on_weak_context(ctx, corpus):
    f = run_query(ctx, "credential renewal cadence expectations", workflow="corrective")
    assert_common(f)
    assert "grade_context" in nodes(f)
    assert "requery" in nodes(f), "weak context must trigger a re-query"
    assert nodes(f).count("retrieve") >= 2


def test_workflow_d_comparative_detects_contradictions(ctx, corpus):
    f = run_query(ctx, "Compare the password policies in policy_a.md and policy_b.md and identify contradictions")
    assert_common(f)
    assert f["workflow"] == "comparative"
    workers = [r for r in f["agent_runs"] if r["node"] == "research_worker"]
    assert len(workers) == 2 and all(w["parallel_group"] for w in workers)
    comp = f["comparison"]
    assert set(comp["documents"]) == {"policy_a.md", "policy_b.md"}
    assert comp["contradictions"] >= 1
    assert {c["source_doc"] for c in f["citations"]} >= {"policy_a.md", "policy_b.md"} or f["citations"]


def test_workflow_e_conversational_uses_memory(ctx, corpus):
    first = run_query(ctx, "What is the minimum password length?", conversation_id="conv-1")
    f = run_query(ctx, "and how often must they be rotated?", conversation_id="conv-1")
    assert_common(f)
    assert f["workflow"] == "conversational"
    loaded = next(r for r in f["agent_runs"] if r["node"] == "memory_load")
    assert "2 recent turns" in loaded["decision_summary"]
    from app.services.memory import history
    assert len(history(tctx_of(ctx), "conv-1")) == 4
    assert first["conversation_id"] == "conv-1"


def test_workflow_f_multi_hop_chains_retrieval(ctx, corpus):
    f = run_query(ctx, "Which office is the team of the person that leads Project Atlas located in?")
    assert_common(f)
    assert f["workflow"] == "multi_hop"
    assert nodes(f).count("hop_retrieve") >= 2
    assert "extract_bridge" in nodes(f)
    bridge = next(r for r in f["agent_runs"] if r["node"] == "extract_bridge")
    assert "Maria Chen" in bridge["decision_summary"]


def test_supervisor_routes_simple_question_without_planner(ctx, corpus):
    f = run_query(ctx, "Who leads Project Atlas?")
    assert f["workflow"] == "simple"
    assert "planner" not in agents(f) and "research" not in agents(f)


# ------------------------------------------------------------------ with a (scripted) LLM

def test_llm_generation_path_and_malformed_structured_output(ctx, corpus):
    fake = ScriptedProvider(answer_from_sources)   # returns "not json" to structured requests
    f = run_query(ctx, "What is the minimum password length?", provider=fake, workflow="simple")
    und = next(r for r in f["agent_runs"] if r["node"] == "understand")
    assert und["status"] == "fallback" and "rule_based" in und["method"]   # malformed → deterministic fallback
    gen = next(r for r in f["agent_runs"] if r["node"] == "generate")
    assert gen["provider"] == "fake" and gen["input_tokens"] > 0
    assert f["generation_method"] == "llm"
    assert f["citations"] and f["verification"]["status"] in ("passed", "partial")
    assert f["usage"]["input_tokens"] > 0


def test_verifier_rejection_loops_back_then_flags(ctx, corpus):
    def liar(prompt, user):
        return "The cafeteria serves vegan lunch on Fridays [1]." if "Generation Agent" in prompt else "x"
    f = run_query(ctx, "What is the minimum password length?", provider=ScriptedProvider(liar), workflow="simple")
    reviews = [r for r in f["agent_runs"] if r["node"] == "review"]
    assert len(reviews) >= 2, "failed verification must route back to research/generation"
    assert any("re_research" in r["decision_summary"] or "regenerate" in r["decision_summary"] for r in reviews)
    assert f["verification"]["status"] == "failed"
    assert "could not be verified" in f["answer"]


def test_agent_timeout_falls_back(ctx, corpus):
    with session_scope() as s:
        s.add(AgentConfiguration(workspace_id=ctx.workspace_id, agent_id="generation", params={"timeout_s": 1}))
    slow = ScriptedProvider(answer_from_sources, delay=3)
    f = run_query(ctx, "What is the minimum password length?", provider=slow, workflow="simple")
    gen = next(r for r in f["agent_runs"] if r["node"] == "generate")
    assert gen["status"] == "timeout"
    assert f["generation_method"] == "extractive_fallback" and f["citations"]


def test_provider_unavailable_falls_back(ctx, corpus):
    def down(prompt, user):
        req = httpx.Request("POST", "https://llm.invalid")
        raise httpx.HTTPStatusError("503", request=req, response=httpx.Response(503, request=req))
    f = run_query(ctx, "What is the minimum password length?", provider=ScriptedProvider(down), workflow="simple")
    gen = next(r for r in f["agent_runs"] if r["node"] == "generate")
    assert gen["status"] == "fallback" and "provider unavailable" in gen["error"]
    assert f["status"] == "completed" and f["citations"]


def test_retrieval_returns_no_results(ctx, corpus):
    f = run_query(ctx, "zxqv wprtk", workflow="simple")
    assert f["citations"] == []
    assert f["insufficient_evidence"] is True
    assert "cannot find" in f["answer"].lower()


def test_empty_workspace_is_transparent(ctx):
    f = run_query(ctx, "What is the minimum password length?")
    assert f["routing"]["action"] == "insufficient"
    assert "retrieval" not in agents(f)
    assert f["status"] == "insufficient_evidence"


def test_optional_agent_can_be_disabled(ctx, corpus):
    with session_scope() as s:
        s.add(AgentConfiguration(workspace_id=ctx.workspace_id, agent_id="reranking", enabled=False))
    f = run_query(ctx, "What is the minimum password length?", workflow="simple")
    rr = next(r for r in f["agent_runs"] if r["agent_id"] == "reranking")
    assert rr["status"] == "skipped" and f["citations"]


def test_workflow_cancellation(ctx, corpus):
    async def scenario():
        rt = AgentRuntime(router=make_router(ScriptedProvider(answer_from_sources, delay=5)))
        task = asyncio.create_task(rt.run(AgentQueryRequest(query="What is the minimum password length?",
                                                            workflow="simple"), tctx_of(ctx), run_id="run-cancel"))
        for _ in range(200):
            await asyncio.sleep(0.05)
            c = registry.active.get("run-cancel")
            if c and any(e["type"] == "agent_started" and e["agent_id"] == "generation" for e in c.events):
                break
        assert registry.cancel("run-cancel", ctx.workspace_id)
        # cancellation is cooperative: the in-flight LLM call finishes, then the next node stops the run
        return await asyncio.wait_for(task, 15)
    f = asyncio.run(scenario())
    assert f["status"] == "cancelled"
    with session_scope() as s:
        assert s.get(WorkflowRun, "run-cancel").status == "cancelled"


def test_cancel_requires_same_workspace(ctx, corpus):
    other = make_tenant("Intruder")
    from app.agents.base import ExecutionContext
    registry.active["r1"] = ExecutionContext(run_id="r1", correlation_id="c", tctx=tctx_of(ctx), router=None,
                                             configs={})
    assert registry.cancel("r1", other.workspace_id) is False


# ------------------------------------------------------------------ API + multi-tenant access

@pytest.fixture
def client():
    from app.api.routes.agents import set_runtime
    from app.main import app
    set_runtime(AgentRuntime(router=make_router()))
    return TestClient(app)


def test_api_query_runs_and_trace_inspection(client, ctx, corpus):
    r = client.post("/api/agents/query", json={"query": "Who leads Project Atlas?"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert r.headers["X-Correlation-ID"] == body["correlation_id"]
    runs = client.get("/api/agents/runs").json()
    assert runs[0]["id"] == body["run_id"]
    detail = client.get(f"/api/agents/runs/{body['run_id']}").json()
    assert len(detail["agent_runs"]) == len(body["agent_runs"]) and detail["events"]


def test_api_streaming_sse(client, ctx, corpus):
    with client.stream("POST", "/api/agents/query/stream", json={"query": "Who leads Project Atlas?"}) as r:
        text = "".join(r.iter_text())
    events = [l.split(": ", 1)[1] for l in text.splitlines() if l.startswith("event: ")]
    assert events[0] == "meta" and "agent" in events and events[-1] == "final"
    final = json.loads([l for l in text.splitlines() if l.startswith("data: ")][-1][6:])
    assert final["answer"]


def test_api_cross_workspace_access_denied(client, ctx, corpus):
    body = client.post("/api/agents/query", json={"query": "Who leads Project Atlas?"}).json()
    other = make_tenant("Outsider")
    h = {"X-User-Id": other.user_id}
    assert client.get(f"/api/agents/runs/{body['run_id']}", headers=h).status_code == 404
    assert client.get(f"/api/documents/{corpus['a'].id}", headers=h).status_code == 404
    assert client.delete(f"/api/documents/{corpus['a'].id}", headers=h).status_code == 404
    assert client.get("/api/documents/", headers=h).json() == []
    # picking a workspace you are not a member of is refused outright
    h2 = {"X-User-Id": other.user_id, "X-Workspace-Id": ctx.workspace_id}
    assert client.get("/api/documents/", headers=h2).status_code == 403
    # and the outsider's agents cannot see the default workspace's documents
    f = client.post("/api/agents/query", json={"query": "minimum password length"}, headers=h).json()
    assert f["routing"]["action"] == "insufficient" and not f["citations"]


def test_api_role_enforcement(client, ctx, corpus):
    viewer = make_tenant("ReadOnly", role="viewer")
    h = {"X-User-Id": viewer.user_id}
    assert client.put("/api/agents/reranking/config", json={"enabled": False}, headers=h).status_code == 403
    files = {"file": ("x.md", b"# x\nhello world text", "text/markdown")}
    assert client.post("/api/documents/upload", files=files, headers=h).status_code == 403


def test_api_agent_config_rules(client, ctx):
    assert client.put("/api/agents/generation/config", json={"enabled": False}).status_code == 422
    assert client.put("/api/agents/retrieval/config", json={"tools": ["save_memory"]}).status_code == 422
    r = client.put("/api/agents/reranking/config", json={"enabled": False, "params": {"top_k": 5}})
    assert r.status_code == 200 and r.json()["config"]["enabled"] is False
    listing = {a["id"]: a for a in client.get("/api/agents").json()}
    assert listing["reranking"]["config"]["enabled"] is False and len(listing) == 11


def test_api_memory_user_controlled(client, ctx):
    r = client.post("/api/memory", json={"kind": "preference", "content": "Prefer tables"})
    mid = r.json()["id"]
    other = make_tenant("Peeker")
    assert client.get("/api/memory", headers={"X-User-Id": other.user_id}).json() == []
    assert client.delete(f"/api/memory/{mid}", headers={"X-User-Id": other.user_id}).status_code == 404
    assert client.delete(f"/api/memory/{mid}").status_code == 200
