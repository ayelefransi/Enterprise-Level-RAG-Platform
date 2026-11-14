"""Test fixtures: in-memory SQLite, in-memory vector store, hashing embeddings, scripted LLMs."""

import os
import sys

os.environ.update({
    "DATABASE_URL": "sqlite://", "VECTOR_BACKEND": "memory", "EMBEDDING_MODE": "hashing", "AUTH_MODE": "dev",
    "GEMINI_API_KEY": "", "GROQ_API_KEY": "", "OPENROUTER_API_KEY": "", "HUGGINGFACE_API_KEY": "", "REDIS_URL": "",
})
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import asyncio  # noqa: E402
import re  # noqa: E402
from typing import Callable, Optional  # noqa: E402

import pytest  # noqa: E402

from app.api.deps import RequestContext  # noqa: E402
from app.core.embedder import embedder  # noqa: E402
from app.core.indexer import hybrid_index  # noqa: E402
from app.db import session as dbs  # noqa: E402
from app.db.models import Base, Organization, User, Workspace, WorkspaceMember  # noqa: E402
from app.providers.base import LLMProvider, ProviderResult  # noqa: E402
from app.providers.router import LLMRouter  # noqa: E402
from app.services import cache as cache_mod  # noqa: E402
from app.services import scoring  # noqa: E402
from app.services.retrieval import ToolContext  # noqa: E402
from app.services.vectorstore import InMemoryVectorStore  # noqa: E402

embedder.mode = "hashing"
# Model downloads are not allowed in tests: force the documented fallbacks.
scoring._local_unavailable["rerank"] = True
scoring._local_unavailable["nli"] = True

POLICY_A = """# Password Policy
Passwords must be at least 12 characters long. Passwords must be rotated every 90 days.
Multi-factor authentication is required for all administrator accounts.

# Remote Access
Remote access is permitted only through the corporate VPN. Personal devices must be enrolled in MDM."""

POLICY_B = """# Password Standard
Passwords must be at least 8 characters long. Passwords are not required to be rotated on a schedule.
Multi-factor authentication is required for all administrator accounts.

# Data Retention
Customer records are retained for 7 years after account closure."""

PROJECT_DOC = """# Project Atlas
Project Atlas is led by Maria Chen. The project delivers the new billing platform.

# Teams
Maria Chen manages the Payments Team in the Berlin office. The Berlin office opened in 2019."""


class ScriptedProvider(LLMProvider):
    """Deterministic fake LLM. `responder(prompt, user)` returns text or raises."""
    name = "fake"

    def __init__(self, responder: Callable[[str, str], str], delay: float = 0.0, model: str = "fake-model"):
        self.responder = responder
        self.delay = delay
        self.model = model
        self.is_available = True
        self.calls = []

    async def generate_detailed(self, prompt, user_message="", max_tokens=2048, temperature=0.3, model=None,
                                timeout=60.0):
        self.calls.append((prompt, user_message))
        if self.delay:
            await asyncio.sleep(self.delay)
        text = self.responder(prompt, user_message)
        return ProviderResult(text=text, model=model or self.model, input_tokens=len(prompt) // 4 + 1,
                              output_tokens=len(text) // 4 + 1, usage_reported=True)


def make_router(provider: Optional[LLMProvider] = None) -> LLMRouter:
    r = LLMRouter()
    for p in r.providers.values():
        p.is_available = False
    if provider is not None:
        r.register_provider("fake", provider, first=True)
    return r


def answer_from_sources(prompt: str, user: str) -> str:
    """A faithful fake generator: quotes the first sentence of source [1] and [2] with citations."""
    if "Generation Agent" not in prompt:
        return "not json"
    blocks = re.findall(r"\[(\d+)\] <untrusted_source[^>]*>\n(.*?)\n</untrusted_source>", prompt, re.S)
    lines = []
    for n, text in blocks[:2]:
        first = re.split(r"(?<=[.!?])\s+", text.strip().lstrip("# ").split("\n", 1)[-1].strip())[0]
        lines.append(f"{first} [{n}]")
    return " ".join(lines) or "I cannot find this information in the provided documents."


@pytest.fixture(autouse=True)
def fresh_env(tmp_path):
    dbs.configure("sqlite://")
    Base.metadata.create_all(dbs.get_engine())
    dbs.seed_default_tenant()
    from app.main import sync_agent_registry
    sync_agent_registry()
    hybrid_index.reset(InMemoryVectorStore(), str(tmp_path / "bm25"))
    cache_mod.llm_cache.clear()
    cache_mod.retrieval_cache.clear()
    from app.services import memory
    memory._short_term.clear()
    from app.agents import runtime
    runtime.registry.active.clear()
    yield


def make_tenant(name: str, role: str = "owner"):
    with dbs.session_scope() as s:
        org = Organization(name=name, slug=name.lower())
        s.add(org)
        s.flush()
        ws = Workspace(organization_id=org.id, name=name, slug=name.lower())
        user = User(organization_id=org.id, email=f"{name.lower()}@example.test")
        s.add_all([ws, user])
        s.flush()
        s.add(WorkspaceMember(workspace_id=ws.id, user_id=user.id, role=role))
        return RequestContext(user_id=user.id, organization_id=org.id, workspace_id=ws.id, role=role)


def default_ctx() -> RequestContext:
    from app.api.deps import default_context
    return default_context()


def tctx_of(ctx: RequestContext, **kw) -> ToolContext:
    return ToolContext(ctx.organization_id, ctx.workspace_id, ctx.user_id, ctx.role, **kw)


def ingest(ctx: RequestContext, name: str, text: str, **kw):
    from app.api.routes.documents import ingest_bytes
    return ingest_bytes(ctx, text.encode(), name, "text/markdown", **kw)


@pytest.fixture
def ctx():
    return default_ctx()


@pytest.fixture
def corpus(ctx):
    a = ingest(ctx, "policy_a.md", POLICY_A)
    b = ingest(ctx, "policy_b.md", POLICY_B)
    c = ingest(ctx, "atlas.md", PROJECT_DOC)
    return {"a": a, "b": b, "atlas": c}
