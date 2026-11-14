"""LLM gateway for agents: per-agent model routing, structured output, usage, cost, cache.

``structured()`` is the only way agents get typed data out of an LLM: the
response must parse as JSON and validate against the agent's pydantic output
schema. One repair round-trip is attempted; after that a
``MalformedOutputError`` is raised and the agent uses its deterministic fallback.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, Optional, Tuple, Type, TypeVar

from pydantic import BaseModel, ValidationError

from app.agents.registry import AGENT_SPECS, TIER_MODELS, AgentConfig
from app.services.cache import llm_cache, make_key
from app.services.security import ExecutionBudget

T = TypeVar("T", bound=BaseModel)

# USD per 1M tokens (input, output). Free-tier models cost the caller $0. Extend via
# MODEL_PRICING='{"model-name": [in, out]}'. Unlisted models are reported as unpriced.
DEFAULT_PRICING: Dict[str, Tuple[float, float]] = {
    "gemini-2.0-flash": (0.0, 0.0), "gemini-2.0-flash-lite": (0.0, 0.0),
    "llama-3.3-70b-versatile": (0.0, 0.0), "llama-3.1-8b-instant": (0.0, 0.0),
    "meta-llama/llama-3.1-8b-instruct:free": (0.0, 0.0),
}
try:
    DEFAULT_PRICING.update({k: tuple(v) for k, v in json.loads(os.getenv("MODEL_PRICING", "{}")).items()})
except ValueError:
    pass


class MalformedOutputError(ValueError):
    def __init__(self, message: str, raw: str = ""):
        super().__init__(message)
        self.raw = raw[:500]


@dataclass
class LLMCall:
    text: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    usage_reported: bool
    cost_usd: float
    priced: bool
    cached: bool
    latency_ms: float
    attempts: int = 1


def price(model: str, tin: int, tout: int) -> Tuple[float, bool]:
    p = DEFAULT_PRICING.get(model)
    if p is None:
        return 0.0, False
    return round(tin / 1e6 * p[0] + tout / 1e6 * p[1], 6), True


def extract_json(text: str) -> Any:
    """Parse the first JSON object/array in an LLM response (tolerates ```json fences)."""
    if not text:
        raise ValueError("empty response")
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else text
    for opener, closer in (("{", "}"), ("[", "]")):
        start = candidate.find(opener)
        end = candidate.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(candidate[start:end + 1])
            except ValueError:
                continue
    raise ValueError("no JSON found")


class AgentLLM:
    """Bound to one agent invocation; accumulates that agent's usage."""

    def __init__(self, router, agent_id: str, cfg: AgentConfig, budget: ExecutionBudget,
                 model_override: Optional[str] = None, provider_override: Optional[str] = None):
        self.router = router
        self.agent_id = agent_id
        self.cfg = cfg
        self.budget = budget
        self.model_override = model_override
        self.provider_override = provider_override
        self.calls: list[LLMCall] = []

    # -------------------------------------------------------------- routing
    def available(self) -> bool:
        return bool(self.router and self.router.get_available_providers())

    def resolve(self) -> Tuple[Optional[str], Optional[str]]:
        provider = self.provider_override or self.cfg.provider
        model = self.model_override or self.cfg.model
        available = self.router.get_available_providers() if self.router else []
        if provider not in available:
            provider = available[0] if available else None
            if self.cfg.provider and self.cfg.provider not in available:
                model = None  # configured model belongs to an unavailable provider
        if provider and not model:
            tier = AGENT_SPECS[self.agent_id].model_tier if self.agent_id in AGENT_SPECS else "large"
            model = TIER_MODELS.get(tier, {}).get(provider)
        return provider, model

    # -------------------------------------------------------------- calls
    async def complete(self, system: str, user: str = "", max_tokens: Optional[int] = None,
                       temperature: Optional[float] = None) -> LLMCall:
        self.budget.before_llm()
        provider, model = self.resolve()
        temp = self.cfg.temperature if temperature is None else temperature
        mt = max_tokens or self.cfg.max_tokens
        key = make_key("llm", provider, model, system, user, mt) if temp == 0 else None
        if key and (hit := llm_cache.get(key)):
            call = LLMCall(**{**hit, "cached": True, "latency_ms": 0.0, "cost_usd": 0.0})
            self.calls.append(call)
            return call
        t0 = time.perf_counter()
        timeout = min(self.cfg.timeout_s or AGENT_SPECS.get(self.agent_id, AGENT_SPECS["generation"]).timeout_s,
                      max(1.0, self.budget.remaining_s()))
        res = await self.router.generate_detailed(
            prompt=system, user_message=user, max_tokens=mt, temperature=temp,
            preferred_provider=provider, model=model, timeout=timeout, max_retries=self.cfg.max_retries,
        )
        cost, priced = price(res.model, res.input_tokens, res.output_tokens)
        call = LLMCall(text=res.text, provider=res.provider, model=res.model, input_tokens=res.input_tokens,
                       output_tokens=res.output_tokens, usage_reported=res.usage_reported, cost_usd=cost,
                       priced=priced, cached=False, latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                       attempts=1 + len(res.attempts))
        self.budget.charge_llm(res.input_tokens + res.output_tokens)
        if key:
            llm_cache.set(key, {k: v for k, v in call.__dict__.items() if k not in ("cached", "latency_ms")})
        self.calls.append(call)
        return call

    async def structured(self, system: str, user: str, schema: Type[T],
                         max_tokens: Optional[int] = None) -> Tuple[T, LLMCall]:
        schema_hint = json.dumps(_compact_schema(schema))
        prompt = (f"{system}\n\nRespond with ONLY a JSON object matching this schema "
                  f"(no prose, no markdown):\n{schema_hint}")
        call = await self.complete(prompt, user, max_tokens=max_tokens, temperature=0)
        try:
            return schema.model_validate(extract_json(call.text)), call
        except (ValueError, ValidationError) as first_err:
            repair = (f"Your previous reply was not valid JSON for the schema. Error: {str(first_err)[:300]}\n"
                      f"Previous reply:\n{call.text[:1500]}\n\nReturn ONLY the corrected JSON object.")
            call2 = await self.complete(prompt, repair, max_tokens=max_tokens, temperature=0)
            try:
                return schema.model_validate(extract_json(call2.text)), call2
            except (ValueError, ValidationError) as e:
                raise MalformedOutputError(f"{self.agent_id}: malformed structured output: {e}", call2.text) from e

    async def stream(self, system: str, user: str = "") -> AsyncIterator[str]:
        self.budget.before_llm()
        provider, model = self.resolve()
        t0 = time.perf_counter()
        parts = []
        used_provider, used_model = provider or "", model or ""
        timeout = self.cfg.timeout_s or AGENT_SPECS["generation"].timeout_s
        async for prov, mdl, delta in self.router.stream(
            system, user, self.cfg.max_tokens, self.cfg.temperature, preferred_provider=provider,
            model=model, timeout=timeout,
        ):
            used_provider, used_model = prov, mdl
            parts.append(delta)
            yield delta
        from app.providers.base import estimate_tokens
        text = "".join(parts)
        tin, tout = estimate_tokens(system + user), estimate_tokens(text)
        cost, priced = price(used_model, tin, tout)
        self.budget.charge_llm(tin + tout)
        self.calls.append(LLMCall(text=text, provider=used_provider, model=used_model, input_tokens=tin,
                                  output_tokens=tout, usage_reported=False, cost_usd=cost, priced=priced,
                                  cached=False, latency_ms=round((time.perf_counter() - t0) * 1000, 1)))

    # -------------------------------------------------------------- accounting
    def usage(self) -> Dict[str, Any]:
        last = self.calls[-1] if self.calls else None
        return {
            "provider": last.provider if last else None,
            "model": last.model if last else None,
            "input_tokens": sum(c.input_tokens for c in self.calls),
            "output_tokens": sum(c.output_tokens for c in self.calls),
            "cost_usd": round(sum(c.cost_usd for c in self.calls), 6),
            "retries": sum(max(0, c.attempts - 1) for c in self.calls) + max(0, len(self.calls) - 1),
            "llm_calls": len(self.calls),
            "usage_estimated": any(not c.usage_reported for c in self.calls if not c.cached),
            "unpriced": any(not c.priced for c in self.calls),
            "cache_hits": sum(1 for c in self.calls if c.cached),
        }


def _compact_schema(schema: Type[BaseModel]) -> Dict[str, Any]:
    """A small field→type description; full JSON Schema is too verbose for small models."""
    import typing

    def describe(ann: Any) -> Any:
        origin, args = typing.get_origin(ann), typing.get_args(ann)
        if isinstance(ann, type) and issubclass(ann, BaseModel):
            return _compact_schema(ann)
        if origin in (list, typing.List):
            return [describe(args[0])] if args else ["any"]
        if origin in (dict, typing.Dict):
            return {"<key>": describe(args[1]) if len(args) == 2 else "any"}
        if origin is typing.Literal:
            return " | ".join(repr(a) for a in args)
        if origin is typing.Union:
            parts = [describe(a) for a in args if a is not type(None)]
            return parts[0] if len(parts) == 1 else parts
        return getattr(ann, "__name__", str(ann))

    return {name: describe(f.annotation) for name, f in schema.model_fields.items()}
