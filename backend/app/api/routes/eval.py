"""Evaluation Center API: datasets, labelled cases, runs through the agent workflows, history.

Metrics are computed by the Evaluation Agent's metric functions; when the
``ragas`` package is installed, RAGAS faithfulness/answer-relevancy are added
(they need an LLM configured for RAGAS itself).
"""

from __future__ import annotations

import logging
import uuid
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select

from app.agents.nodes.evaluation import offline_metrics
from app.agents.runtime import AgentQueryRequest
from app.api.deps import RequestContext, get_context, require_role
from app.config import pipeline_config
from app.db.models import EvaluationCase, EvaluationDataset, EvaluationResult, EvaluationRun
from app.db.session import session_scope
from app.services.retrieval import ToolContext

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/eval", tags=["eval"])
DEFAULT_DATASET = "default"


class CaseIn(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    expected_answer: str = ""
    expected_sources: List[str] = Field(default_factory=list)
    relevant_chunk_ids: List[str] = Field(default_factory=list)
    workflow: Optional[str] = None


class DatasetIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str = ""


def _dataset(s, ctx: RequestContext, dataset_id: Optional[str]) -> EvaluationDataset:
    if dataset_id:
        ds = s.get(EvaluationDataset, dataset_id)
        if ds is None or ds.workspace_id != ctx.workspace_id:
            raise HTTPException(status_code=404, detail="Dataset not found")
        return ds
    ds = s.scalar(select(EvaluationDataset).where(EvaluationDataset.workspace_id == ctx.workspace_id,
                                                  EvaluationDataset.name == DEFAULT_DATASET))
    if ds is None:
        ds = EvaluationDataset(workspace_id=ctx.workspace_id, name=DEFAULT_DATASET)
        s.add(ds)
        s.flush()
    return ds


def _case(c: EvaluationCase) -> Dict[str, Any]:
    return {"id": c.id, "dataset_id": c.dataset_id, "question": c.question, "expected_answer": c.expected_answer,
            "expected_sources": c.expected_sources, "relevant_chunk_ids": c.relevant_chunk_ids, "workflow": c.workflow}


@router.get("/datasets")
async def datasets(ctx: RequestContext = Depends(get_context)):
    with session_scope() as s:
        _dataset(s, ctx, None)
        rows = s.scalars(select(EvaluationDataset).where(EvaluationDataset.workspace_id == ctx.workspace_id)).all()
        return [{"id": d.id, "name": d.name, "description": d.description} for d in rows]


@router.post("/datasets")
async def create_dataset(body: DatasetIn, ctx: RequestContext = Depends(require_role("editor"))):
    with session_scope() as s:
        d = EvaluationDataset(workspace_id=ctx.workspace_id, name=body.name, description=body.description)
        s.add(d)
        s.flush()
        return {"id": d.id, "name": d.name}


# --- legacy-compatible "pairs" endpoints (default dataset)
@router.get("/pairs")
async def get_pairs(dataset_id: Optional[str] = None, ctx: RequestContext = Depends(get_context)):
    with session_scope() as s:
        ds = _dataset(s, ctx, dataset_id)
        return [_case(c) for c in s.scalars(select(EvaluationCase).where(EvaluationCase.dataset_id == ds.id)
                                            .order_by(EvaluationCase.created_at)).all()]


@router.post("/pairs")
async def add_pair(body: CaseIn, dataset_id: Optional[str] = None, ctx: RequestContext = Depends(require_role("editor"))):
    with session_scope() as s:
        ds = _dataset(s, ctx, dataset_id)
        c = EvaluationCase(dataset_id=ds.id, **body.model_dump())
        s.add(c)
        s.flush()
        return _case(c)


@router.delete("/pairs/{case_id}")
async def delete_pair(case_id: str, ctx: RequestContext = Depends(require_role("editor"))):
    with session_scope() as s:
        c = s.get(EvaluationCase, case_id)
        if c is None or s.get(EvaluationDataset, c.dataset_id).workspace_id != ctx.workspace_id:
            raise HTTPException(status_code=404, detail="Case not found")
        s.delete(c)
    return {"deleted": True}


def _ragas(question: str, answer: str, contexts: List[str]) -> Dict[str, Any]:
    try:
        from datasets import Dataset  # type: ignore
        from ragas import evaluate as ragas_evaluate  # type: ignore
        from ragas.metrics import answer_relevancy, faithfulness  # type: ignore
    except ImportError:
        return {}
    try:
        res = ragas_evaluate(Dataset.from_dict({"question": [question], "answer": [answer], "contexts": [contexts]}),
                             metrics=[faithfulness, answer_relevancy])
        return {f"ragas_{k}": float(v) for k, v in res.items()}
    except Exception as e:  # noqa: BLE001 — RAGAS needs its own LLM configuration
        return {"ragas_error": str(e)[:200]}


@router.post("/run")
async def run_evaluation(dataset_id: Optional[str] = None, workflow: Optional[str] = None, k: int = 5,
                         ctx: RequestContext = Depends(require_role("editor"))):
    from app.api.routes.agents import get_runtime
    with session_scope() as s:
        ds = _dataset(s, ctx, dataset_id)
        cases = [_case(c) for c in s.scalars(select(EvaluationCase).where(EvaluationCase.dataset_id == ds.id)).all()]
        er = EvaluationRun(workspace_id=ctx.workspace_id, dataset_id=ds.id,
                           config_snapshot={"pipeline": pipeline_config.model_dump(), "workflow": workflow, "k": k})
        s.add(er)
        s.flush()
        eval_run_id = er.id
    results = []
    for c in cases:
        run_id = str(uuid.uuid4())
        tctx = ToolContext(ctx.organization_id, ctx.workspace_id, ctx.user_id, ctx.role, run_id=run_id)
        try:
            final = await get_runtime().run(AgentQueryRequest(query=c["question"], workflow=workflow or c["workflow"]),
                                            tctx, run_id=run_id)
        except Exception as e:  # noqa: BLE001
            results.append({"case_id": c["id"], "question": c["question"], "error": str(e)[:300]})
            continue
        ctx_runs = [r for r in final["agent_runs"] if r["agent_id"] == "reranking"]
        ranked_ids: List[str] = []
        ranked_docs: List[str] = []
        for r in final["agent_runs"]:
            if r["agent_id"] == "context_optimizer":
                for e in (r.get("output") or {}).get("context", []) or []:
                    if isinstance(e, dict):
                        ranked_ids.append(e.get("chunk_id", ""))
                        ranked_docs.append(e.get("source_doc", ""))
        if not ranked_ids:
            ranked_docs = [x["source_doc"] for x in final.get("citations", [])]
            ranked_ids = [x["chunk_id"] for x in final.get("citations", [])]
        contexts = [x.get("excerpt", "") for x in final.get("citations", [])]
        m = offline_metrics(ranked_ids, ranked_docs, c["relevant_chunk_ids"], c["expected_sources"],
                            final["answer"], c["expected_answer"], final.get("evaluation") or {},
                            context_texts=contexts, k=k)
        m.update(_ragas(c["question"], final["answer"], contexts))
        m.update({"workflow": final.get("workflow"), "run_id": run_id, "rerank_ran": bool(ctx_runs)})
        results.append({"case_id": c["id"], "question": c["question"], "answer": final["answer"],
                        "expected_answer": c["expected_answer"], "metrics": m})
        with session_scope() as s:
            s.add(EvaluationResult(eval_run_id=eval_run_id, workflow_run_id=run_id, workspace_id=ctx.workspace_id,
                                   case_id=c["id"], kind="offline", metrics=m))

    def avg(key):
        vals = [r["metrics"][key] for r in results if "metrics" in r and isinstance(r["metrics"].get(key), (int, float))]
        return round(sum(vals) / len(vals), 3) if vals else None
    keys = ["faithfulness", "answer_relevancy", "citation_correctness", "groundedness", "context_precision",
            f"recall@{k}", "mrr", f"ndcg@{k}", "context_recall", "answer_correctness_token_f1", "latency_ms",
            "cost_usd"]
    aggregate = {key: avg(key) for key in keys}
    aggregate["cases"] = len(cases)
    aggregate["errors"] = sum(1 for r in results if "error" in r)
    with session_scope() as s:
        er = s.get(EvaluationRun, eval_run_id)
        er.status, er.aggregate = "completed", aggregate
    return {"id": eval_run_id, "aggregate": aggregate, "results": results}


@router.get("/runs")
async def eval_runs(ctx: RequestContext = Depends(get_context)):
    with session_scope() as s:
        rows = s.scalars(select(EvaluationRun).where(EvaluationRun.workspace_id == ctx.workspace_id)
                         .order_by(EvaluationRun.created_at.desc()).limit(50)).all()
        return [{"id": r.id, "timestamp": r.created_at.isoformat(), "status": r.status, "aggregate": r.aggregate,
                 "config_snapshot": r.config_snapshot, "dataset_id": r.dataset_id} for r in rows]


@router.get("/runs/{run_id}")
async def eval_run(run_id: str, ctx: RequestContext = Depends(get_context)):
    with session_scope() as s:
        r = s.get(EvaluationRun, run_id)
        if r is None or r.workspace_id != ctx.workspace_id:
            raise HTTPException(status_code=404, detail="Evaluation run not found")
        res = s.scalars(select(EvaluationResult).where(EvaluationResult.eval_run_id == run_id)).all()
        return {"id": r.id, "aggregate": r.aggregate, "config_snapshot": r.config_snapshot,
                "results": [{"case_id": x.case_id, "workflow_run_id": x.workflow_run_id, "metrics": x.metrics}
                            for x in res]}


@router.get("/online")
async def online_history(limit: int = 100, ctx: RequestContext = Depends(get_context)):
    """Per-request metrics recorded by the Evaluation Agent (historical comparison)."""
    with session_scope() as s:
        rows = s.scalars(select(EvaluationResult).where(EvaluationResult.workspace_id == ctx.workspace_id,
                                                        EvaluationResult.kind == "online")
                         .order_by(EvaluationResult.created_at.desc()).limit(min(limit, 500))).all()
        return [{"run_id": r.workflow_run_id, "ts": r.created_at.isoformat(), "metrics": r.metrics} for r in rows]
