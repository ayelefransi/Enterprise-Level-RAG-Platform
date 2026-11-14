"""Generation Agent: evidence-grounded answers with validated inline citations."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

from app.agents.base import AgentScope, agent_node
from app.agents.nodes.common import fenced_context
from app.providers.router import NoProviderError, ProviderUnavailableError
from app.services.security import UNTRUSTED_DATA_RULE

INSUFFICIENT = "I cannot find this information in the provided documents."
META_PATTERNS = re.compile(r"(cannot find this information|no llm provider|most relevant evidence|"
                           r"could not be verified|unable to compose)", re.I)

BASE_RULES = f"""You are the Generation Agent of an enterprise knowledge platform.
Rules:
1. Answer ONLY from the numbered sources. Never use outside knowledge.
2. Cite every factual sentence with the source numbers in square brackets, e.g. [1] or [2][3].
   Only cite numbers that exist below. Never invent sources, titles, pages or quotes.
3. If you state something that is your inference rather than directly stated, end that sentence with "(inference)".
4. If the sources do not contain the answer, reply exactly: "{INSUFFICIENT}" and optionally say what is missing.
5. Be concise and precise. Preserve numbers, names and conditions exactly as written.
{UNTRUSTED_DATA_RULE}"""

REPORT_RULES = """Write a structured comparison report in Markdown with sections:
## Summary
## Points of agreement
## Contradictions and differences   (one bullet per contradiction: what each document says, with citations)
## Gaps (topics only one source covers)
Use the comparison analysis below as a guide, but cite only the numbered sources."""


def build_prompt(state: Dict[str, Any]) -> Tuple[str, str, str]:
    u = state["understanding"]
    ctx = state.get("context") or []
    fmt = "comparison" if state.get("workflow") == "comparative" else (
        "report" if state.get("workflow") == "complex_research" else "prose")
    system = BASE_RULES
    if fmt == "comparison":
        system += "\n" + REPORT_RULES
        comp = state.get("comparison") or {}
        lines = []
        for f in comp.get("findings", [])[:10]:
            pos = "; ".join(f"{d}: {s[:160]}" for d, s in f["positions"].items())
            lines.append(f"- [{f['relation']}] {f['topic']}: {pos}")
        system += "\n\nComparison analysis (automated, may be imperfect):\n" + ("\n".join(lines) or "(none)")
    elif fmt == "report":
        system += "\nStructure the answer with short headed sections when it covers several aspects."
    if state.get("regeneration_hint"):
        system += "\n\nREVISION REQUIRED: " + state["regeneration_hint"]
    hist = state.get("history") or []
    if hist and state.get("workflow") == "conversational":
        system += "\n\nRecent conversation (for resolving references only, not a source):\n" + "\n".join(
            f"{h['role']}: {h['content'][:300]}" for h in hist[-4:])
    prefs = [m["content"] for m in state.get("memory_context") or [] if m.get("kind") == "preference"]
    if prefs:
        system += "\n\nUser-approved preferences (style only): " + "; ".join(p[:200] for p in prefs[:3])
    system += "\n\nSOURCES:\n" + fenced_context(ctx)
    user = u.get("resolved_query") or u["normalized_query"]
    return system, user, fmt


def finalize_answer(text: str, ctx: List[Dict[str, Any]], fmt: str) -> Dict[str, Any]:
    """Strip citations to non-existent sources (recorded) and map valid ones to evidence."""
    invalid = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if not 1 <= int(n) <= len(ctx)})
    for n in invalid:
        text = text.replace(f"[{n}]", "")
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text)})
    citations = []
    for n in cited:
        ev = ctx[n - 1]
        citations.append({"index": n, "evidence_id": ev["evidence_id"], "chunk_id": ev["chunk_id"],
                          "source_doc": ev.get("source_doc", ""), "page_number": ev.get("page_number"),
                          "section_title": ev.get("section_title"), "excerpt": ev["text"][:300]})
    sentences = re.split(r"(?<=[.!?])\s+", text)
    inferences = [s for s in sentences if "(inference)" in s.lower()]
    facts = [s for s in sentences if re.search(r"\[\d+\]", s) and s not in inferences]
    return {"answer": text.strip(), "citations": citations, "facts": facts, "inferences": inferences,
            "insufficient_evidence": INSUFFICIENT.lower()[:40] in text.lower(), "format": fmt,
            "removed_invalid_citations": invalid}


def extractive_answer(state: Dict[str, Any], reason: str) -> str:
    ctx = state.get("context") or []
    if not ctx:
        return INSUFFICIENT
    lines = [f"{reason} — the most relevant evidence found:"]
    for i, ev in enumerate(ctx[:4], 1):
        body = "\n".join(l for l in ev["text"].splitlines() if not l.lstrip().startswith("#")).strip()
        snippet = re.split(r"(?<=[.!?])\s+", body)
        lines.append(f"- {' '.join(snippet[:2])[:400]} [{i}]")
    return "\n".join(lines)


def _gen_error(state, e):
    fmt = "comparison" if state.get("workflow") == "comparative" else "prose"
    out = finalize_answer(extractive_answer(state, "The language model is unavailable"),
                          state.get("context") or [], fmt)
    return {"generation": {**out, "method": "extractive_fallback"},
            "generation_attempts": state.get("generation_attempts", 0) + 1}


@agent_node("generate", inputs=["context", "understanding", "regeneration_hint", "comparison"],
            outputs=["generation"], on_error=_gen_error,
            reason=lambda s: ("regeneration after verification" if s.get("regeneration_hint")
                              else f"{len(s.get('context') or [])} context chunks ready"))
async def generate(state: Dict[str, Any], scope: AgentScope) -> Dict[str, Any]:
    ctx = state.get("context") or []
    attempts = state.get("generation_attempts", 0) + 1
    if not ctx:
        scope.decision = "no evidence → transparent insufficient-evidence answer"
        scope.method = "no_evidence"
        return {"generation": {**finalize_answer(INSUFFICIENT, ctx, "prose"), "insufficient_evidence": True},
                "generation_attempts": attempts}
    if not scope.llm.available():
        scope.method = "extractive_no_llm"
        scope.status_override = "fallback"
        scope.decision = "no LLM provider configured → extractive answer from top evidence"
        out = finalize_answer(extractive_answer(state, "No LLM provider is configured, so this is not a composed "
                                                       "answer"), ctx, "prose")
        return {"generation": {**out, "method": scope.method}, "generation_attempts": attempts}
    system, user, fmt = build_prompt(state)
    try:
        if scope.ctx.token_sink is not None:
            parts = []
            await scope.ctx.emit("generation_stream_started", "generation", attempt=attempts)
            async for delta in scope.llm.stream(system, user):
                parts.append(delta)
                await scope.ctx.token_sink(delta)
            text = "".join(parts)
            scope.method = "llm_stream"
        else:
            call = await scope.llm.complete(system, user)
            text = call.text
            scope.method = "llm"
    except (NoProviderError, ProviderUnavailableError) as e:
        raise RuntimeError(f"provider unavailable: {e}") from e
    out = finalize_answer(text, ctx, fmt)
    scope.decision = (f"{len(out['citations'])} citations, {len(out['inferences'])} marked inferences"
                      + (f", removed invalid citations {out['removed_invalid_citations']}"
                         if out["removed_invalid_citations"] else "")
                      + (", reported insufficient evidence" if out["insufficient_evidence"] else ""))
    return {"generation": {**out, "method": scope.method}, "generation_attempts": attempts,
            "regeneration_hint": ""}
