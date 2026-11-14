"""Groundedness checker — NLI-style entailment verification.

After generation, verifies each sentence in the answer is actually
supported by the cited chunks. Flags unsupported claims.
"""

import logging
import re
from typing import List, Tuple, Optional, Dict, Any
from datetime import datetime

from app.models.query import GroundednessVerdict, Citation
from app.models.trace import GroundednessTrace, ScoredChunk

logger = logging.getLogger(__name__)


async def check_groundedness(
    answer: str,
    citations: List[Citation],
    chunks: List[ScoredChunk],
    llm_provider=None,
) -> Tuple[List[GroundednessVerdict], GroundednessTrace]:
    """Check each sentence in the answer for groundedness.

    Uses LLM-based NLI (entailment check) if provider available,
    otherwise falls back to keyword overlap heuristic.

    Returns:
        (verdicts, trace)
    """
    trace = GroundednessTrace(started_at=datetime.utcnow().isoformat())

    # Split answer into sentences
    sentences = _split_into_sentences(answer)
    if not sentences:
        trace.overall_score = 1.0
        trace.completed_at = datetime.utcnow().isoformat()
        return [], trace

    # Build context from citations
    citation_map: Dict[int, str] = {}
    for citation in citations:
        citation_map[citation.index] = citation.chunk_text

    all_context = " ".join(c.text for c in chunks)

    verdicts: List[GroundednessVerdict] = []

    if llm_provider is not None:
        try:
            verdicts = await _llm_groundedness_check(
                sentences, all_context, citation_map, llm_provider
            )
            trace.model_used = "llm"
        except Exception as e:
            logger.warning(f"LLM groundedness check failed: {e}, using heuristic")
            verdicts = _heuristic_groundedness_check(sentences, all_context, citation_map)
            trace.model_used = "heuristic"
    else:
        verdicts = _heuristic_groundedness_check(sentences, all_context, citation_map)
        trace.model_used = "heuristic"

    # Calculate overall score
    supported_count = sum(1 for v in verdicts if v.verdict == "supported")
    total = len(verdicts)
    overall_score = supported_count / max(total, 1)

    trace.verdicts = [v.model_dump() for v in verdicts]
    trace.overall_score = round(overall_score, 3)
    trace.completed_at = datetime.utcnow().isoformat()

    logger.info(f"Groundedness: {supported_count}/{total} sentences supported ({overall_score:.1%})")
    return verdicts, trace


async def _llm_groundedness_check(
    sentences: List[str],
    context: str,
    citation_map: Dict[int, str],
    llm_provider,
) -> List[GroundednessVerdict]:
    """Use an LLM to check entailment for each sentence."""
    verdicts = []

    # Batch all sentences into one prompt for efficiency
    sentences_text = "\n".join(f"{i+1}. {s}" for i, s in enumerate(sentences))

    prompt = f"""For each numbered sentence below, determine if it is SUPPORTED by the given context.
Reply with a JSON array where each entry has:
- "index": sentence number
- "verdict": "supported" or "unsupported"
- "explanation": brief reason

Context:
{context[:3000]}

Sentences:
{sentences_text}

JSON array:"""

    try:
        result = await llm_provider.generate(prompt, max_tokens=1000, temperature=0)
        # LLMRouter.generate returns (text, provider, model); a bare provider returns text.
        if isinstance(result, tuple):
            result = result[0]

        # Parse JSON from response
        import json
        # Try to extract JSON array from response
        json_match = re.search(r'\[.*\]', result, re.DOTALL)
        if json_match:
            parsed = json.loads(json_match.group())
            for entry in parsed:
                idx = entry.get("index", 0) - 1
                if 0 <= idx < len(sentences):
                    verdicts.append(GroundednessVerdict(
                        sentence=sentences[idx],
                        verdict=entry.get("verdict", "supported"),
                        confidence=0.9,
                        explanation=entry.get("explanation"),
                    ))
    except Exception as e:
        logger.warning(f"LLM groundedness parsing failed: {e}")

    # Fill in any missing sentences
    for i, sentence in enumerate(sentences):
        if not any(v.sentence == sentence for v in verdicts):
            # Not verified is not the same as supported — never report it as such.
            verdicts.append(GroundednessVerdict(
                sentence=sentence,
                verdict="partial",
                confidence=0.0,
                explanation="Could not verify",
            ))

    return verdicts


def _heuristic_groundedness_check(
    sentences: List[str],
    context: str,
    citation_map: Dict[int, str],
) -> List[GroundednessVerdict]:
    """Keyword-overlap heuristic for groundedness checking."""
    context_lower = context.lower()
    context_words = set(re.findall(r'\b\w+\b', context_lower))

    verdicts = []
    for sentence in sentences:
        # Skip very short sentences, meta-sentences, or citation-only sentences
        clean = re.sub(r'\[\d+\]', '', sentence).strip()
        if len(clean) < 10:
            verdicts.append(GroundednessVerdict(
                sentence=sentence,
                verdict="supported",
                confidence=1.0,
            ))
            continue

        # Check word overlap with context
        sentence_words = set(re.findall(r'\b\w+\b', clean.lower()))
        # Remove common words
        stop_words = {"the", "a", "an", "is", "are", "was", "were", "in", "on", "at",
                       "to", "for", "of", "and", "or", "but", "not", "this", "that",
                       "it", "from", "by", "with", "as", "be", "has", "have", "had",
                       "can", "will", "do", "does", "did"}
        content_words = sentence_words - stop_words

        if not content_words:
            verdicts.append(GroundednessVerdict(
                sentence=sentence,
                verdict="supported",
                confidence=0.8,
            ))
            continue

        overlap = content_words & context_words
        overlap_ratio = len(overlap) / max(len(content_words), 1)

        if overlap_ratio >= 0.5:
            verdict = "supported"
            confidence = min(0.9, overlap_ratio)
        elif overlap_ratio >= 0.3:
            verdict = "partial"
            confidence = overlap_ratio
        else:
            verdict = "unsupported"
            confidence = 1.0 - overlap_ratio

        verdicts.append(GroundednessVerdict(
            sentence=sentence,
            verdict=verdict,
            confidence=round(confidence, 3),
            explanation=f"Word overlap: {overlap_ratio:.0%} ({len(overlap)}/{len(content_words)} content words)",
        ))

    return verdicts


def _split_into_sentences(text: str) -> List[str]:
    """Split text into sentences for individual verification."""
    # Remove citation markers for cleaner splitting
    text = re.sub(r'\s*\[\d+\]\s*', ' ', text)

    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if s.strip() and len(s.strip()) > 5]
