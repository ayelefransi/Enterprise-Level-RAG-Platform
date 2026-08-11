"""Eval API route — evaluation harness for RAG quality metrics."""

import logging
import uuid
from typing import List, Dict, Any, Optional
from datetime import datetime

from fastapi import APIRouter
from pydantic import BaseModel, Field

from app.models.query import QueryRequest
from app.core.query_engine import run_pipeline
from app.providers.router import llm_router

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/eval", tags=["eval"])


class EvalPair(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str
    expected_answer: str
    expected_sources: List[str] = Field(default_factory=list)


class EvalResult(BaseModel):
    pair_id: str
    question: str
    generated_answer: str
    expected_answer: str
    faithfulness: float = 0.0
    relevance: float = 0.0
    recall_at_k: float = 0.0
    mrr: float = 0.0
    groundedness: float = 0.0
    provider_used: str = ""
    duration_ms: float = 0.0


class EvalRun(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    config_snapshot: Dict[str, Any] = Field(default_factory=dict)
    results: List[EvalResult] = Field(default_factory=list)
    avg_faithfulness: float = 0.0
    avg_relevance: float = 0.0
    avg_recall: float = 0.0
    avg_groundedness: float = 0.0


# In-memory storage
_eval_pairs: List[EvalPair] = []
_eval_runs: List[EvalRun] = []


@router.get("/pairs", response_model=List[EvalPair])
async def get_eval_pairs():
    return _eval_pairs


@router.post("/pairs", response_model=EvalPair)
async def add_eval_pair(pair: EvalPair):
    _eval_pairs.append(pair)
    return pair


@router.delete("/pairs/{pair_id}")
async def delete_eval_pair(pair_id: str):
    global _eval_pairs
    _eval_pairs = [p for p in _eval_pairs if p.id != pair_id]
    return {"deleted": True}


@router.post("/run", response_model=EvalRun)
async def run_evaluation():
    """Run the evaluation harness against all Q&A pairs."""
    from app.config import pipeline_config

    run = EvalRun(
        config_snapshot=pipeline_config.model_dump(),
    )

    for pair in _eval_pairs:
        try:
            request = QueryRequest(query=pair.question)
            response, trace = await run_pipeline(request, llm_router)

            # Simple metrics calculation
            faithfulness = _calculate_faithfulness(
                response.answer, pair.expected_answer
            )
            relevance = _calculate_relevance(
                response.answer, pair.question
            )
            recall = _calculate_recall(
                [c.source_doc for c in response.citations],
                pair.expected_sources,
            )

            result = EvalResult(
                pair_id=pair.id,
                question=pair.question,
                generated_answer=response.answer,
                expected_answer=pair.expected_answer,
                faithfulness=faithfulness,
                relevance=relevance,
                recall_at_k=recall,
                groundedness=response.overall_groundedness_score,
                provider_used=response.provider_used,
                duration_ms=trace.total_duration_ms or 0,
            )
            run.results.append(result)

        except Exception as e:
            logger.error(f"Eval failed for pair {pair.id}: {e}")
            run.results.append(EvalResult(
                pair_id=pair.id,
                question=pair.question,
                generated_answer=f"Error: {e}",
                expected_answer=pair.expected_answer,
            ))

    # Calculate averages
    if run.results:
        run.avg_faithfulness = sum(r.faithfulness for r in run.results) / len(run.results)
        run.avg_relevance = sum(r.relevance for r in run.results) / len(run.results)
        run.avg_recall = sum(r.recall_at_k for r in run.results) / len(run.results)
        run.avg_groundedness = sum(r.groundedness for r in run.results) / len(run.results)

    _eval_runs.append(run)
    return run


@router.get("/runs", response_model=List[EvalRun])
async def get_eval_runs():
    return _eval_runs


@router.get("/runs/{run_id}", response_model=EvalRun)
async def get_eval_run(run_id: str):
    for run in _eval_runs:
        if run.id == run_id:
            return run
    return None


def _calculate_faithfulness(generated: str, expected: str) -> float:
    """Simple word-overlap faithfulness metric."""
    gen_words = set(generated.lower().split())
    exp_words = set(expected.lower().split())
    if not exp_words:
        return 1.0
    overlap = gen_words & exp_words
    return round(len(overlap) / len(exp_words), 3)


def _calculate_relevance(answer: str, question: str) -> float:
    """Simple relevance metric based on question term coverage."""
    q_words = set(question.lower().split()) - {"what", "how", "why", "when", "where", "is", "the", "a"}
    a_words = set(answer.lower().split())
    if not q_words:
        return 1.0
    coverage = len(q_words & a_words) / len(q_words)
    return round(min(1.0, coverage), 3)


def _calculate_recall(retrieved_sources: List[str], expected_sources: List[str]) -> float:
    """Recall of expected sources in retrieved results."""
    if not expected_sources:
        return 1.0
    retrieved_set = set(s.lower() for s in retrieved_sources)
    expected_set = set(s.lower() for s in expected_sources)
    hits = len(retrieved_set & expected_set)
    return round(hits / len(expected_set), 3)
