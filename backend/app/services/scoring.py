"""Model-backed scoring: cross-encoder reranking and NLI entailment.

Each function reports the method it actually used. When no model is
reachable it falls back to a lexical method and says so — a fallback is never
presented as a model judgement. Scores are raw model outputs, not calibrated
probabilities.
"""

from __future__ import annotations

import logging
import re
from typing import List, Optional, Sequence, Tuple

import httpx

from app.config import pipeline_config, settings

logger = logging.getLogger(__name__)

NLI_MODEL = "cross-encoder/nli-deberta-v3-small"
_STOP = {"the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to", "for", "of", "and", "or", "but",
         "this", "that", "it", "from", "by", "with", "as", "be", "has", "have", "had", "can", "will", "do",
         "does", "did", "which", "what", "who", "how", "why", "when", "where", "its", "their", "there", "these",
         "those", "than", "also", "such", "into", "about", "not", "no"}
_NEG = {"not", "no", "never", "none", "cannot", "can't", "without", "prohibited", "forbidden", "disallowed",
        "neither", "nor", "isn't", "aren't", "doesn't", "don't", "won't", "shouldn't", "mustn't"}

_cross_encoder = None
_nli_model = None
_local_unavailable = {"rerank": False, "nli": False}


def _stem(t: str) -> str:
    """Very light suffix stripping so 'passwords'/'password', 'rotated'/'rotate' match."""
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 5 and t.endswith("ing"):
        return t[:-3]
    if len(t) > 4 and t.endswith("ed"):
        return t[:-2] if not t.endswith("eed") else t
    if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def content_tokens(text: str) -> List[str]:
    return [_stem(t) for t in re.findall(r"[a-z0-9]+", (text or "").lower()) if t not in _STOP and len(t) > 1]


def lexical_overlap(query: str, text: str) -> float:
    q = set(content_tokens(query))
    if not q:
        return 0.0
    return len(q & set(content_tokens(text))) / len(q)


# ------------------------------------------------------------------ reranking

def rerank_scores(query: str, texts: Sequence[str]) -> Tuple[List[float], str]:
    if not texts:
        return [], "none"
    if settings.huggingface_api_key:
        try:
            r = httpx.post(
                f"https://api-inference.huggingface.co/models/{pipeline_config.reranker_model}",
                json={"inputs": [{"text": query, "text_pair": t} for t in texts], "options": {"wait_for_model": True}},
                headers={"Authorization": f"Bearer {settings.huggingface_api_key}"}, timeout=30.0)
            r.raise_for_status()
            out = []
            for s in r.json():
                if isinstance(s, list):
                    s = max(x.get("score", 0) for x in s)
                elif isinstance(s, dict):
                    s = s.get("score", 0)
                out.append(float(s))
            if len(out) == len(texts):
                return out, f"cross_encoder_api:{pipeline_config.reranker_model}"
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Reranker API failed: {e}")
    global _cross_encoder
    if not _local_unavailable["rerank"]:
        try:
            if _cross_encoder is None:
                from sentence_transformers import CrossEncoder
                _cross_encoder = CrossEncoder(pipeline_config.reranker_model)
            scores = _cross_encoder.predict([(query, t) for t in texts])
            return [float(s) for s in scores], f"cross_encoder_local:{pipeline_config.reranker_model}"
        except Exception as e:  # noqa: BLE001
            _local_unavailable["rerank"] = True
            logger.info(f"Local cross-encoder unavailable: {e}")
    return [lexical_overlap(query, t) for t in texts], "lexical_fallback (cross-encoder unavailable)"


# ------------------------------------------------------------------ NLI

def nli_scores(premise: str, hypothesis: str) -> Optional[Tuple[float, float, str]]:
    """(entailment, contradiction, method) from an NLI model, or None if no model is reachable."""
    global _nli_model
    if not _local_unavailable["nli"]:
        try:
            if _nli_model is None:
                from sentence_transformers import CrossEncoder
                _nli_model = CrossEncoder(NLI_MODEL)
            import numpy as np
            logits = np.asarray(_nli_model.predict([(premise[:2000], hypothesis)]))[0]
            probs = np.exp(logits - logits.max())
            probs = probs / probs.sum()
            # label order for cross-encoder/nli-*: contradiction, entailment, neutral
            return float(probs[1]), float(probs[0]), f"nli_local:{NLI_MODEL}"
        except Exception as e:  # noqa: BLE001
            _local_unavailable["nli"] = True
            logger.info(f"Local NLI model unavailable: {e}")
    return None


def _sentence_entailment(premise: str, hypothesis: str, h: List[str]) -> Tuple[float, float]:
    p_tokens = set(content_tokens(premise))
    shared = sum(1 for t in set(h) if t in p_tokens)
    coverage = sum(1 for t in h if t in p_tokens) / len(h)
    numbers_h = set(re.findall(r"\d+(?:\.\d+)?", hypothesis))
    numbers_p = set(re.findall(r"\d+(?:\.\d+)?", premise))
    neg_h = bool(_NEG & set(re.findall(r"[a-z']+", hypothesis.lower())))
    neg_p = bool(_NEG & set(re.findall(r"[a-z']+", premise.lower())))
    contradiction = 0.0
    if shared >= 2 and coverage >= 0.4 and neg_h != neg_p:
        # same subject, flipped polarity: a negated restatement is not entailed
        contradiction = 0.7 if coverage >= 0.6 else 0.6
        coverage *= 0.3
    if numbers_h and numbers_p and not numbers_h <= numbers_p and coverage >= 0.5:
        contradiction = max(contradiction, 0.6)
        coverage *= 0.6
    return coverage, contradiction


def lexical_entailment(premise: str, hypothesis: str) -> Tuple[float, float]:
    """Heuristic (entail, contradict), evaluated per premise sentence. Not a model score."""
    h = content_tokens(hypothesis)
    if not h:
        return 1.0, 0.0
    sentences = [x for x in re.split(r"(?<=[.!?])\s+|\n+", premise or "") if x.strip()] or [premise or ""]
    best_e, best_c = 0.0, 0.0
    for sent in sentences:
        e, c = _sentence_entailment(sent, hypothesis, h)
        best_e, best_c = max(best_e, e), max(best_c, c)
    return round(best_e, 3), best_c
