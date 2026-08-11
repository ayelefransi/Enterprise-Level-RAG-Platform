"""Grounded generation — enforces citation-per-claim and refusal-if-insufficient.

System prompt forces the LLM to cite specific chunks for every claim
and refuse to answer if the context doesn't contain the information.
"""

import logging
import re
from typing import List, Optional, AsyncGenerator
from datetime import datetime

from app.models.trace import ScoredChunk, GenerationTrace
from app.models.query import Citation

logger = logging.getLogger(__name__)


def build_grounded_prompt(
    query: str,
    chunks: List[ScoredChunk],
    language: str = "en",
) -> str:
    """Build a system prompt that enforces grounded generation with citations."""

    context_blocks = []
    for i, chunk in enumerate(chunks):
        header = f"[Source {i + 1}]"
        if chunk.source_doc:
            header += f" Document: {chunk.source_doc}"
        if chunk.page_number:
            header += f", Page {chunk.page_number}"
        if chunk.section_title:
            header += f", Section: {chunk.section_title}"

        context_blocks.append(f"{header}\n{chunk.text}")

    context = "\n\n---\n\n".join(context_blocks)

    lang_instruction = ""
    if language == "am":
        lang_instruction = "\nIMPORTANT: Answer in Amharic (አማርኛ) language."

    system_prompt = f"""You are a precise RAG assistant. You MUST follow these rules strictly:

1. **Answer ONLY from the provided context below.** Do not use any prior knowledge.
2. **Cite every claim** using [1], [2], etc. matching the source numbers below.
3. **If the context does not contain the answer**, say: "I cannot find this information in the provided documents."
4. **Do not fabricate, speculate, or fill gaps** from your training data.
5. **Be concise but thorough.** Include all relevant information from the context.
6. **For tables/structured data**, preserve the structure in your answer.
{lang_instruction}

CONTEXT:
{context}

USER QUESTION: {query}

ANSWER (with citations):"""

    return system_prompt


def build_user_message(query: str) -> str:
    """Build the user message for the LLM."""
    return query


def extract_citations(
    answer: str,
    chunks: List[ScoredChunk],
) -> List[Citation]:
    """Extract citation references from the generated answer.

    Finds [1], [2], etc. in the answer and maps them to source chunks.
    """
    citations: List[Citation] = []
    seen_indices = set()

    # Find all [N] references in the answer
    pattern = r'\[(\d+)\]'
    matches = re.findall(pattern, answer)

    for match in matches:
        idx = int(match) - 1  # Convert to 0-indexed
        if idx < 0 or idx >= len(chunks) or idx in seen_indices:
            continue

        seen_indices.add(idx)
        chunk = chunks[idx]

        citations.append(Citation(
            index=idx + 1,
            chunk_id=chunk.chunk_id,
            chunk_text=chunk.text,
            source_doc=chunk.source_doc,
            page_number=chunk.page_number,
            section_title=chunk.section_title,
            relevance_score=chunk.score,
        ))

    return citations


def build_generation_trace(
    chunks: List[ScoredChunk],
    system_prompt: str,
    provider_used: str,
    model_used: str,
    tokens_in: int = 0,
    tokens_out: int = 0,
) -> GenerationTrace:
    """Build the generation trace for the UI."""
    return GenerationTrace(
        started_at=datetime.utcnow().isoformat(),
        context_chunks=chunks,
        system_prompt_preview=system_prompt[:500] + "..." if len(system_prompt) > 500 else system_prompt,
        provider_used=provider_used,
        model_used=model_used,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
    )
