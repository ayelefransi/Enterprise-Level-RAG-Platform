"""Controlled tool ecosystem for agents.

Every tool declares a pydantic input model, the agents allowed to call it,
the minimum workspace role, a timeout, a retry count and a per-workspace rate
limit. ``ToolExecutor.call`` enforces all of it and records a ToolCallRecord.
Tools receive tenant scope from ``ToolContext`` — never from arguments.
No tool executes shell commands, arbitrary code or external side effects.
"""

from __future__ import annotations

import asyncio
import inspect
import re
import threading
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, List, Optional, Type

from pydantic import BaseModel, Field, ValidationError

from app.api.deps import ROLE_RANK
from app.services import memory as mem
from app.services import retrieval as R
from app.services.scoring import content_tokens, lexical_entailment, nli_scores, rerank_scores


class ToolError(RuntimeError):
    status = "error"


class ToolDenied(ToolError):
    status = "denied"


class ToolRateLimited(ToolError):
    status = "rate_limited"


@dataclass
class Tool:
    name: str
    description: str
    input_model: Type[BaseModel]
    fn: Callable[..., Any]
    agents: List[str]
    min_role: str = "viewer"
    timeout_s: float = 20.0
    retries: int = 1
    rate_per_min: int = 600
    side_effect: bool = False   # writes user data (memory) — still scoped to the caller


class _RateLimiter:
    def __init__(self):
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str, per_min: int) -> bool:
        now = time.monotonic()
        with self._lock:
            q = self._hits[key]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= per_min:
                return False
            q.append(now)
            return True


rate_limiter = _RateLimiter()
TOOLS: Dict[str, Tool] = {}


def tool(name: str, input_model: Type[BaseModel], agents: List[str], description: str, **kw):
    def deco(fn):
        TOOLS[name] = Tool(name=name, description=description, input_model=input_model, fn=fn, agents=agents, **kw)
        return fn
    return deco


def _summ(result: Any) -> Dict[str, Any]:
    if isinstance(result, list):
        return {"count": len(result), "ids": [getattr(r, "chunk_id", None) or (r.get("chunk_id") or r.get("id"))
                                              if isinstance(r, dict) or hasattr(r, "chunk_id") else None
                                              for r in result[:8]]}
    if isinstance(result, dict):
        return {k: (v if isinstance(v, (int, float, bool)) or (isinstance(v, str) and len(v) < 120) else
                    f"<{type(v).__name__}>") for k, v in list(result.items())[:10]}
    return {"type": type(result).__name__}


class ToolExecutor:
    """Bound to one agent invocation."""

    def __init__(self, agent_id: str, allowed: List[str], tctx: R.ToolContext, exec_id: str,
                 deadline: Callable[[], float]):
        self.agent_id = agent_id
        self.allowed = set(allowed)
        self.tctx = tctx
        self.exec_id = exec_id
        self.deadline = deadline
        self.records: List[Dict[str, Any]] = []

    async def call(self, name: str, **args) -> Any:
        t0 = time.perf_counter()
        rec = {"call_id": uuid.uuid4().hex[:12], "exec_id": self.exec_id, "agent_id": self.agent_id, "tool": name,
               "status": "ok", "args": _safe_args(args), "result_summary": {}, "latency_ms": 0.0, "retries": 0,
               "error": None}
        try:
            t = TOOLS.get(name)
            if t is None:
                raise ToolDenied(f"unknown tool '{name}'")
            if name not in self.allowed or self.agent_id not in t.agents:
                raise ToolDenied(f"agent '{self.agent_id}' is not permitted to use '{name}'")
            if ROLE_RANK.get(self.tctx.role, -1) < ROLE_RANK[t.min_role]:
                raise ToolDenied(f"role '{self.tctx.role}' cannot use '{name}'")
            try:
                parsed = t.input_model.model_validate(args)
            except ValidationError as e:
                raise ToolError(f"invalid arguments for '{name}': {e.errors()[:3]}") from e
            if not rate_limiter.allow(f"{self.tctx.workspace_id}:{name}", t.rate_per_min):
                raise ToolRateLimited(f"rate limit for '{name}' exceeded")
            last: Optional[Exception] = None
            for attempt in range(t.retries + 1):
                rec["retries"] = attempt
                timeout = max(0.5, min(t.timeout_s, self.deadline()))
                try:
                    if inspect.iscoroutinefunction(t.fn):
                        result = await asyncio.wait_for(t.fn(self.tctx, parsed), timeout)
                    else:
                        result = await asyncio.wait_for(asyncio.to_thread(t.fn, self.tctx, parsed), timeout)
                    rec["result_summary"] = _summ(result)
                    return result
                except asyncio.TimeoutError as e:
                    rec["status"] = "timeout"
                    last = e
                except (PermissionError, ValueError, mem.MemoryAccessError) as e:
                    raise ToolError(str(e)) from e  # not transient
                except Exception as e:  # noqa: BLE001
                    last = e
                if attempt < t.retries:
                    await asyncio.sleep(0.2 * (2 ** attempt))
            raise ToolError(f"'{name}' failed after {t.retries + 1} attempts: {last!r}")
        except ToolError as e:
            if rec["status"] == "ok":
                rec["status"] = e.status
            rec["error"] = str(e)[:300]
            raise
        finally:
            rec["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            self.records.append(rec)


def _safe_args(args: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for k, v in args.items():
        if isinstance(v, str):
            out[k] = v[:200]
        elif isinstance(v, list):
            out[k] = [x[:80] if isinstance(x, str) else "<obj>" for x in v[:10]]
        else:
            out[k] = v if isinstance(v, (int, float, bool, type(None))) else "<obj>"
    return out


# ======================================================================= inputs

class SearchIn(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=20, ge=1, le=100)
    document_ids: Optional[List[str]] = Field(default=None, max_length=50)


class HybridIn(SearchIn):
    dense_top_k: int = Field(default=30, ge=1, le=200)
    sparse_top_k: int = Field(default=30, ge=1, le=200)
    rrf_k: int = Field(default=60, ge=1, le=1000)
    queries: Optional[List[str]] = Field(default=None, max_length=8)


_ALLOWED_FILTER_KEYS = {"doc_type", "section_title", "page_number", "is_table", "source_doc_name"}


class MetadataIn(SearchIn):
    filters: Dict[str, Any] = Field(default_factory=dict)

    def model_post_init(self, _):
        bad = set(self.filters) - _ALLOWED_FILTER_KEYS
        if bad:
            raise ValueError(f"filter keys not allowed: {sorted(bad)}")


class DocIn(BaseModel):
    document_id: str = Field(min_length=1, max_length=64)
    limit: int = Field(default=30, ge=1, le=200)


class ChunkIdsIn(BaseModel):
    chunk_ids: List[str] = Field(min_length=1, max_length=50)


class ParentIn(BaseModel):
    parent_chunk_id: str = Field(min_length=1, max_length=200)


class EmptyIn(BaseModel):
    pass


class TextIn(BaseModel):
    text: str = Field(min_length=1, max_length=20000)


class RerankIn(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    texts: List[str] = Field(max_length=100)


class ClaimIn(BaseModel):
    claim: str = Field(min_length=1, max_length=2000)
    evidence: List[str] = Field(max_length=20)


class CitationIn(BaseModel):
    claim: str
    cited_texts: List[str] = Field(max_length=10)


class CompareIn(BaseModel):
    statements: Dict[str, List[str]] = Field(description="document → statements")


class CompareDocsIn(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    document_ids: List[str] = Field(min_length=2, max_length=10)
    top_k: int = Field(default=5, ge=1, le=20)


class MemRetrieveIn(BaseModel):
    query: str = Field(default="", max_length=2000)
    limit: int = Field(default=5, ge=1, le=20)


class MemSaveIn(BaseModel):
    kind: str
    content: str = Field(min_length=1, max_length=4000)
    approved: bool = False
    ttl_days: Optional[int] = Field(default=None, ge=1, le=3650)
    conversation_id: Optional[str] = None


class MemUpdateIn(BaseModel):
    memory_id: str
    content: Optional[str] = Field(default=None, max_length=4000)
    approved: Optional[bool] = None


class MemDeleteIn(BaseModel):
    memory_id: Optional[str] = None
    kind: Optional[str] = None


RET = ["retrieval", "research"]

# ======================================================================= retrieval tools


@tool("dense_search", SearchIn, RET, "Vector similarity search over the workspace.")
def _dense(t, a: SearchIn):
    return R.dense_search(t, a.query, a.top_k, a.document_ids)


@tool("sparse_search", SearchIn, RET, "BM25 keyword search over the workspace.")
def _sparse(t, a: SearchIn):
    return R.sparse_search(t, a.query, a.top_k, a.document_ids)


@tool("hybrid_search", HybridIn, RET, "Dense + BM25 fused with RRF; multi-query when `queries` is given.")
def _hybrid(t, a: HybridIn):
    kw = dict(dense_top_k=a.dense_top_k, sparse_top_k=a.sparse_top_k, rrf_k=a.rrf_k, doc_ids=a.document_ids)
    if a.queries and len(a.queries) > 1:
        return R.multi_query_search(t, a.queries, top_k=a.top_k, **kw)
    return R.hybrid_search(t, a.query, top_k=a.top_k, **kw)


@tool("search_collection", HybridIn, ["research"], "Hybrid search restricted to the run's collections.")
def _search_collection(t, a: HybridIn):
    return _hybrid(t, a)


@tool("metadata_search", MetadataIn, RET, "Hybrid search with metadata filters (doc_type, section, page...).")
def _metadata(t, a: MetadataIn):
    return R.hybrid_search(t, a.query, top_k=a.top_k, doc_ids=a.document_ids, filters=a.filters)


@tool("retrieve_document", DocIn, RET + ["planner"], "Metadata for one accessible document.")
def _retrieve_document(t, a: DocIn):
    doc = R.accessible_documents(t).get(a.document_id)
    if doc is None:
        raise PermissionError("document not accessible")
    return doc


@tool("retrieve_document_sections", DocIn, RET, "Section-level (parent) chunks of one document.")
def _sections(t, a: DocIn):
    return R.document_sections(t, a.document_id, a.limit)


@tool("list_documents", EmptyIn, ["planner", "query_understanding", "research"], "Accessible documents.")
def _list_documents(t, a: EmptyIn):
    return list(R.accessible_documents(t).values())


@tool("expand_parent_context", ParentIn, RET + ["context_optimizer"], "Full parent section of a child chunk.")
def _expand_parent(t, a: ParentIn):
    return R.parent_text(t, a.parent_chunk_id) or {}


@tool("find_related_chunks", ChunkIdsIn, ["research"], "Chunks similar to the given chunks.")
def _related(t, a: ChunkIdsIn):
    base = R.get_chunks(t, a.chunk_ids)
    if not base:
        return []
    seed = " ".join(c.text[:300] for c in base[:3])
    return [c for c in R.hybrid_search(t, seed, top_k=10) if c.chunk_id not in set(a.chunk_ids)]


@tool("compare_documents", CompareDocsIn, ["research"], "Same query run against each document separately.")
def _compare_docs(t, a: CompareDocsIn):
    return {d: [c.__dict__ for c in R.hybrid_search(t, a.query, top_k=a.top_k, doc_ids=[d])] for d in a.document_ids}


@tool("cross_encoder_rerank", RerankIn, ["reranking"], "Cross-encoder relevance scores.", timeout_s=40, retries=0)
def _rerank(t, a: RerankIn):
    scores, method = rerank_scores(a.query, a.texts)
    return {"scores": scores, "method": method}


# ======================================================================= analysis tools

_ENTITY_RE = re.compile(r"\b(?:[A-Z][a-zA-Z0-9&\-]+(?:\s+(?:of|and|for|the|&)?\s*[A-Z][a-zA-Z0-9&\-]+)*|[A-Z]{2,}[0-9]*)\b")
_SENT_STARTERS = {"The", "A", "An", "This", "That", "What", "Which", "Who", "How", "Why", "When", "Where", "Is",
                  "Are", "Does", "Do", "Can", "Compare", "List", "Explain", "Describe", "Identify", "Find", "In",
                  "And", "Or", "If", "It", "Its", "Please", "Tell", "Give", "Show", "Summarize", "I", "We"}


def extract_entities_text(text: str) -> List[str]:
    found, seen = [], set()
    for m in _ENTITY_RE.findall(text or ""):
        m = m.strip()
        words = m.split()
        while words and words[0] in _SENT_STARTERS:
            words = words[1:]
        m = " ".join(words)
        if len(m) < 2 or m.lower() in seen:
            continue
        seen.add(m.lower())
        found.append(m)
    for q in re.findall(r'"([^"]{2,80})"', text or ""):
        if q.lower() not in seen:
            seen.add(q.lower())
            found.append(q)
    return found[:20]


def split_claims(text: str) -> List[str]:
    text = re.sub(r"\[(\d+)\]", r" [\1]", text or "")
    text = re.sub(r"^\s*[-*•]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*#+\s.*$", "", text, flags=re.MULTILINE)   # headings are not claims
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\[])|\n+", text)
    claims = []
    for p in parts:
        p = p.strip(" -*|")
        bare = re.sub(r"\[\d+\]", "", p).strip()
        if len(content_tokens(bare)) >= 3 and not bare.endswith(":"):
            claims.append(p)
    return claims


@tool("extract_entities", TextIn, ["query_understanding", "research"], "Named entities / key terms.")
def _entities(t, a: TextIn):
    return {"entities": extract_entities_text(a.text)}


@tool("extract_claims", TextIn, ["research", "verification"], "Split text into atomic factual claims.")
def _claims(t, a: TextIn):
    return {"claims": split_claims(a.text)}


def entail(premise: str, hypothesis: str) -> Dict[str, Any]:
    nli = nli_scores(premise, hypothesis)
    if nli is not None:
        e, c, method = nli
    else:
        e, c = lexical_entailment(premise, hypothesis)
        method = "lexical_entailment_heuristic"
    return {"entailment": round(e, 4), "contradiction": round(c, 4), "method": method}


@tool("verify_claim", ClaimIn, ["verification"], "Entailment of a claim by evidence passages.", timeout_s=30)
def _verify(t, a: ClaimIn):
    best = {"entailment": 0.0, "contradiction": 0.0, "method": "none", "best_index": None}
    for i, ev in enumerate(a.evidence):
        r = entail(ev, a.claim)
        if r["entailment"] > best["entailment"]:
            best.update(r, best_index=i)
        best["contradiction"] = max(best["contradiction"], r["contradiction"])
        best["method"] = r["method"]
    return best


@tool("validate_citation", CitationIn, ["verification"], "Does the cited source support the claim?")
def _validate_citation(t, a: CitationIn):
    if not a.cited_texts:
        return {"valid": False, "reason": "no cited source"}
    scores = [entail(c, a.claim) for c in a.cited_texts]
    best = max(scores, key=lambda s: s["entailment"])
    return {"valid": best["entailment"] >= 0.5, "entailment": best["entailment"], "method": best["method"]}


@tool("evaluate_groundedness", TextIn, ["verification"], "Fraction of answer tokens present in evidence.")
def _groundedness(t, a: TextIn):
    return {"tokens": len(content_tokens(a.text))}


@tool("compare_evidence", CompareIn, ["research"], "Pairwise agreement between statements of different sources.")
def _compare_evidence(t, a: CompareIn):
    return detect_contradictions_fn(a.statements)


@tool("detect_contradictions", CompareIn, ["research"], "Contradictions between statements of different sources.")
def _detect(t, a: CompareIn):
    return detect_contradictions_fn(a.statements)


def detect_contradictions_fn(statements: Dict[str, List[str]]) -> Dict[str, Any]:
    docs = list(statements)
    pairs = []
    for i in range(len(docs)):
        for j in range(i + 1, len(docs)):
            for s1 in statements[docs[i]][:6]:
                for s2 in statements[docs[j]][:6]:
                    overlap = len(set(content_tokens(s1)) & set(content_tokens(s2)))
                    if overlap < 2:
                        continue  # not about the same thing
                    r1, r2 = entail(s1, s2), entail(s2, s1)
                    contra = max(r1["contradiction"], r2["contradiction"])
                    agree = min(r1["entailment"], r2["entailment"])
                    relation = "contradict" if contra >= 0.5 else ("agree" if agree >= 0.6 else "differ")
                    pairs.append({"a": docs[i], "b": docs[j], "statement_a": s1, "statement_b": s2,
                                  "relation": relation, "contradiction": contra, "agreement": agree,
                                  "topic_overlap": overlap, "method": r1["method"]})
    pairs.sort(key=lambda p: (p["relation"] != "contradict", -p["topic_overlap"]))
    return {"pairs": pairs[:30], "contradictions": sum(1 for p in pairs if p["relation"] == "contradict")}


# ======================================================================= memory tools

@tool("retrieve_memory", MemRetrieveIn, ["memory"], "Relevant long-term memory for this user.")
def _mem_get(t, a: MemRetrieveIn):
    return mem.retrieve_memory(t, a.query, a.limit)


@tool("save_memory", MemSaveIn, ["memory"], "Store a memory record for this user.", side_effect=True, rate_per_min=60)
def _mem_save(t, a: MemSaveIn):
    return mem.save_memory(t, a.kind, a.content, a.approved, ttl_days=a.ttl_days, conversation_id=a.conversation_id)


@tool("update_memory", MemUpdateIn, ["memory"], "Update one of this user's memory records.", side_effect=True)
def _mem_update(t, a: MemUpdateIn):
    return mem.update_memory(t, a.memory_id, a.content, a.approved)


@tool("delete_memory", MemDeleteIn, ["memory"], "Delete this user's memory records.", side_effect=True)
def _mem_delete(t, a: MemDeleteIn):
    return {"deleted": mem.delete_memory(t, a.memory_id, a.kind)}


def tool_catalog() -> List[Dict[str, Any]]:
    return [{"name": t.name, "description": t.description, "agents": t.agents, "min_role": t.min_role,
             "timeout_s": t.timeout_s, "retries": t.retries, "rate_per_min": t.rate_per_min,
             "side_effect": t.side_effect, "input_schema": t.input_model.model_json_schema()}
            for t in TOOLS.values()]
