"""Query Understanding Agent: classification, entities, rewriting, ambiguity, follow-ups."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from app.agents.base import AgentScope, agent_node
from app.agents.llm import MalformedOutputError
from app.agents.schemas import QueryUnderstanding
from app.agents.tools import extract_entities_text
from app.providers.router import NoProviderError, ProviderUnavailableError
from app.services.scoring import content_tokens

_COMPARE = re.compile(r"\b(compare|comparison|versus|vs\.?|differences?|differ|contrast|contradict\w*|"
                      r"inconsisten\w*|conflict\w*|similarit\w*|agree\w*)\b", re.I)
_ANALYTIC = re.compile(r"\b(why|analy[sz]e|evaluate|assess|implications?|impact|relationship|trade-?offs?|"
                       r"summari[sz]e (all|the)|overview|explain how|root cause|pros and cons|strategy)\b", re.I)
_PROCEDURAL = re.compile(r"\b(how (do|can|should) (i|we)|steps?|procedure|process for|configure|set up|install)\b", re.I)
_MULTIHOP = re.compile(r"\b(who|what|which|when|where)\b.{3,80}\b(of|by|for|in) the \w+(\s\w+){0,4} "
                       r"(that|which|who|whose)\b|\b(then|based on (that|this)|in turn)\b", re.I)
_FOLLOWUP = re.compile(r"^(and|also|what about|how about|why|so|then|ok|okay)\b|\b(it|its|they|them|their|that|this|"
                       r"those|these|he|she|the same|the former|the latter|above|previous)\b", re.I)
_CHITCHAT = re.compile(r"^(hi|hello|hey|thanks|thank you|good (morning|afternoon|evening)|who are you|help)\W*$", re.I)


def heuristic_understanding(query: str, history: List[Dict[str, str]]) -> QueryUnderstanding:
    q = " ".join(query.split())
    tokens = content_tokens(q)
    entities = extract_entities_text(q)
    docs = re.findall(r"[\w\-]+\.(?:pdf|docx|md|txt|html|csv)", q, re.I)
    quoted = re.findall(r'"([^"]+)"', q)
    targets = docs + [x for x in quoted if x not in docs]

    is_follow_up = bool(history) and (len(tokens) <= 6 or bool(_FOLLOWUP.search(q)))
    resolved = None
    if is_follow_up:
        last_user = next((h["content"] for h in reversed(history) if h["role"] == "user"), "")
        resolved = f"{q} (context: {last_user[:200]})" if last_user else q

    if _CHITCHAT.match(q):
        category, complexity, evidence = "chitchat", "low", "single_passage"
    elif _COMPARE.search(q):
        category, complexity, evidence = "comparative", "high", "multi_document"
    elif _MULTIHOP.search(q):
        category, complexity, evidence = "multi_hop", "high", "cross_reference"
    elif _ANALYTIC.search(q):
        category, complexity, evidence = "analytical", "high" if len(tokens) > 6 else "medium", "multi_passage"
    elif _PROCEDURAL.search(q):
        category, complexity, evidence = "procedural", "medium", "multi_passage"
    else:
        category, complexity, evidence = "factual", "low" if len(tokens) <= 8 else "medium", "single_passage"
    if is_follow_up and category == "factual":
        category = "conversational"

    ambiguous = (not history and len(tokens) <= 1 and not entities and category != "chitchat")
    clar = (f"Your question \"{q}\" is very short. Which document, topic or aspect do you mean?"
            if ambiguous else None)
    base = resolved or q
    search = [base]
    if len(tokens) > 3:
        search.append(" ".join(tokens))
    for e in entities[:3]:
        if e.lower() not in base.lower()[:20]:
            search.append(f"{e} {' '.join(tokens[:6])}")
    return QueryUnderstanding(
        original_query=query, normalized_query=q, search_queries=search[:5], entities=entities,
        category=category, intent=f"{category} question", required_evidence=evidence, complexity=complexity,
        is_ambiguous=ambiguous, clarification_question=clar, is_follow_up=is_follow_up, resolved_query=resolved,
        target_documents=targets,
    )


SYSTEM = """You are the Query Understanding Agent of a document question-answering system.
Analyse the user's question (and recent conversation, if any). Produce:
- normalized_query: the question rewritten to be explicit and self-contained (resolve pronouns using history)
- search_queries: 2-5 diverse keyword-rich search queries
- entities: named entities and key terms
- category: factual | analytical | comparative | procedural | multi_hop | conversational | chitchat | out_of_scope
  (multi_hop = answer needs a fact found via another fact; comparative = compare/contrast sources)
- required_evidence: single_passage | multi_passage | multi_document | cross_reference
- complexity: low | medium | high
- is_ambiguous + clarification_question: only if the question cannot be answered without asking the user
- is_follow_up / resolved_query: whether it depends on previous turns, and the resolved form
- target_documents: document names explicitly mentioned"""


def _merge(llm: QueryUnderstanding, h: QueryUnderstanding) -> QueryUnderstanding:
    data = llm.model_dump()
    data["original_query"] = h.original_query
    data["search_queries"] = (llm.search_queries or []) + [q for q in h.search_queries if q not in llm.search_queries]
    data["search_queries"] = data["search_queries"][:6]
    data["entities"] = list(dict.fromkeys((llm.entities or []) + h.entities))[:20]
    data["target_documents"] = list(dict.fromkeys((llm.target_documents or []) + h.target_documents))
    if h.category == "comparative" and llm.category not in ("comparative",):
        data["category"] = "comparative"    # explicit comparison keywords are strong evidence
    return QueryUnderstanding.model_validate(data)


def _fallback(state, err):
    return {"understanding": heuristic_understanding(state["query"], state.get("history") or []).model_dump()}


@agent_node("understand", inputs=["query", "history", "memory_context"], outputs=["understanding"],
            on_error=_fallback, reason=lambda s: "every request is classified before routing")
async def understand(state: Dict[str, Any], scope: AgentScope) -> Dict[str, Any]:
    history = state.get("history") or []
    h = heuristic_understanding(state["query"], history)
    result = h
    scope.method = "rule_based"
    if scope.llm.available():
        hist = "\n".join(f"{t['role']}: {t['content'][:300]}" for t in history[-6:]) or "(none)"
        try:
            llm_out, _ = await scope.llm.structured(
                SYSTEM, f"Conversation history:\n{hist}\n\nQuestion: {state['query']}", QueryUnderstanding)
            result = _merge(llm_out, h)
            scope.method = "llm+rules"
        except (MalformedOutputError, NoProviderError, ProviderUnavailableError) as e:
            scope.status_override = "fallback"
            scope.method = f"rule_based (llm failed: {type(e).__name__})"
    scope.decision = (f"category={result.category}, complexity={result.complexity}, "
                      f"follow_up={result.is_follow_up}, ambiguous={result.is_ambiguous}, "
                      f"{len(result.search_queries)} search queries")
    return {"understanding": result.model_dump()}


@agent_node("requery", inputs=["understanding", "context_grade"], outputs=["understanding"],
            on_error=lambda s, e: {"corrective_attempts": s.get("corrective_attempts", 0) + 1},
            reason=lambda s: f"context graded '{(s.get('context_grade') or {}).get('grade')}'")
async def requery(state: Dict[str, Any], scope: AgentScope) -> Dict[str, Any]:
    u = dict(state["understanding"])
    grade = state.get("context_grade") or {}
    tried = set(q.lower() for q in u.get("search_queries", []))
    new: List[str] = []
    if scope.llm.available():
        try:
            call = await scope.llm.complete(
                "Rewrite the search for a document retrieval system. The previous queries found weak or "
                "irrelevant passages. Return 3 alternative search queries, one per line, using synonyms, "
                "broader/narrower terms and likely document vocabulary. No numbering, no commentary.",
                f"Question: {u['normalized_query']}\nPrevious queries: {list(tried)}\n"
                f"Missing aspects: {grade.get('missing_terms', [])}", max_tokens=200, temperature=0)
            new = [l.strip(" -*0123456789.") for l in call.text.splitlines() if len(l.strip()) > 3][:3]
            scope.method = "llm_rewrite"
        except Exception:  # noqa: BLE001
            new = []
    if not new:
        toks = content_tokens(u["normalized_query"])
        missing = grade.get("missing_terms") or []
        new = [" ".join(missing + toks[:4]) if missing else " ".join(toks),
               " ".join(sorted(toks, key=len, reverse=True)[:4])]
        new += [e for e in u.get("entities", [])[:2]]
        scope.method = "keyword_expansion"
    new = [q for q in new if q and q.lower() not in tried]
    u["search_queries"] = new or u["search_queries"]
    scope.decision = f"Re-query #{state.get('corrective_attempts', 0) + 1}: {new[:3]}"
    return {"understanding": u, "corrective_attempts": state.get("corrective_attempts", 0) + 1}
