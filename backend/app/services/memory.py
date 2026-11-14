"""Short-term and long-term memory, strictly scoped to (organization, workspace, user).

Short-term: recent conversation turns + intermediate task state, kept in Redis
(or the in-process TTL cache) and backed by the ``messages`` table.
Long-term: ``memory_records`` rows. Preferences are only used once the user
approved them; every record can be listed and deleted by its owner; records
with ``expires_at`` in the past are never returned and are purged.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import delete, or_, select

from app.db.models import Conversation, MemoryRecord, Message
from app.db.session import session_scope
from app.services.cache import get_cache
from app.services.retrieval import ToolContext
from app.services.scoring import lexical_overlap

_short_term = get_cache("stm", default_ttl=6 * 3600)
MEMORY_KINDS = ("preference", "conversation_summary", "knowledge_base_selection", "workspace_context")


class MemoryAccessError(PermissionError):
    pass


def _stm_key(tctx: ToolContext, conversation_id: str) -> str:
    return f"{tctx.organization_id}:{tctx.workspace_id}:{tctx.user_id}:{conversation_id}"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _aware(dt: Optional[datetime]) -> Optional[datetime]:
    return dt if dt is None or dt.tzinfo else dt.replace(tzinfo=timezone.utc)


# ------------------------------------------------------------------ conversations

def ensure_conversation(tctx: ToolContext, conversation_id: Optional[str], title: str = "") -> str:
    with session_scope() as s:
        if conversation_id:
            conv = s.get(Conversation, conversation_id)
            if conv is not None:
                if conv.workspace_id != tctx.workspace_id or conv.user_id != tctx.user_id:
                    raise MemoryAccessError("Conversation belongs to another user or workspace")
                return conv.id
        conv = Conversation(workspace_id=tctx.workspace_id, user_id=tctx.user_id, title=title[:200])
        if conversation_id:
            conv.id = conversation_id
        s.add(conv)
        s.flush()
        return conv.id


def history(tctx: ToolContext, conversation_id: Optional[str], limit: int = 8) -> List[Dict[str, str]]:
    if not conversation_id:
        return []
    cached = _short_term.get(_stm_key(tctx, conversation_id))
    if cached is not None:
        return cached[-limit:]
    with session_scope() as s:
        conv = s.get(Conversation, conversation_id)
        if conv is None:
            return []
        if conv.workspace_id != tctx.workspace_id or conv.user_id != tctx.user_id:
            raise MemoryAccessError("Conversation belongs to another user or workspace")
        rows = s.scalars(select(Message).where(Message.conversation_id == conversation_id)
                         .order_by(Message.created_at.desc()).limit(limit)).all()
        turns = [{"role": m.role, "content": m.content} for m in reversed(rows)]
    _short_term.set(_stm_key(tctx, conversation_id), turns)
    return turns


def append_turns(tctx: ToolContext, conversation_id: str, turns: List[Dict[str, Any]]) -> None:
    ensure_conversation(tctx, conversation_id)
    with session_scope() as s:
        for t in turns:
            s.add(Message(conversation_id=conversation_id, role=t["role"], content=t["content"],
                          run_id=t.get("run_id"), citations=t.get("citations", [])))
    cached = _short_term.get(_stm_key(tctx, conversation_id)) or []
    cached.extend({"role": t["role"], "content": t["content"]} for t in turns)
    _short_term.set(_stm_key(tctx, conversation_id), cached[-20:])


def save_task_state(tctx: ToolContext, run_id: str, state: Dict[str, Any], ttl: int = 3600) -> None:
    _short_term.set(f"task:{tctx.workspace_id}:{tctx.user_id}:{run_id}", state, ttl)


def load_task_state(tctx: ToolContext, run_id: str) -> Optional[Dict[str, Any]]:
    return _short_term.get(f"task:{tctx.workspace_id}:{tctx.user_id}:{run_id}")


# ------------------------------------------------------------------ long-term

def _scoped(stmt, tctx: ToolContext):
    return stmt.where(MemoryRecord.organization_id == tctx.organization_id,
                      MemoryRecord.workspace_id == tctx.workspace_id,
                      MemoryRecord.user_id == tctx.user_id)


def _to_dict(r: MemoryRecord) -> Dict[str, Any]:
    return {"id": r.id, "kind": r.kind, "content": r.content, "metadata": r.meta, "approved": r.approved,
            "source_conversation_id": r.source_conversation_id,
            "expires_at": r.expires_at.isoformat() if r.expires_at else None,
            "created_at": r.created_at.isoformat() if r.created_at else None}


def save_memory(tctx: ToolContext, kind: str, content: str, approved: bool = False,
                metadata: Optional[Dict[str, Any]] = None, ttl_days: Optional[int] = None,
                conversation_id: Optional[str] = None) -> Dict[str, Any]:
    if kind not in MEMORY_KINDS:
        raise ValueError(f"unknown memory kind {kind}")
    with session_scope() as s:
        rec = MemoryRecord(organization_id=tctx.organization_id, workspace_id=tctx.workspace_id,
                           user_id=tctx.user_id, kind=kind, content=content[:4000], meta=metadata or {},
                           approved=approved, source_conversation_id=conversation_id,
                           expires_at=_now() + timedelta(days=ttl_days) if ttl_days else None)
        s.add(rec)
        s.flush()
        return _to_dict(rec)


def update_memory(tctx: ToolContext, memory_id: str, content: Optional[str] = None,
                  approved: Optional[bool] = None) -> Dict[str, Any]:
    with session_scope() as s:
        rec = s.scalar(_scoped(select(MemoryRecord).where(MemoryRecord.id == memory_id), tctx))
        if rec is None:
            raise MemoryAccessError("Memory not found for this user")
        if content is not None:
            rec.content = content[:4000]
        if approved is not None:
            rec.approved = approved
        s.flush()
        return _to_dict(rec)


def delete_memory(tctx: ToolContext, memory_id: Optional[str] = None, kind: Optional[str] = None) -> int:
    """Delete one record, all of a kind, or (no args) everything this user stored in this workspace."""
    with session_scope() as s:
        stmt = _scoped(delete(MemoryRecord), tctx)
        if memory_id:
            stmt = stmt.where(MemoryRecord.id == memory_id)
        if kind:
            stmt = stmt.where(MemoryRecord.kind == kind)
        return s.execute(stmt).rowcount or 0


def list_memory(tctx: ToolContext, kind: Optional[str] = None) -> List[Dict[str, Any]]:
    with session_scope() as s:
        stmt = _scoped(select(MemoryRecord), tctx).where(
            or_(MemoryRecord.expires_at.is_(None), MemoryRecord.expires_at > _now()))
        if kind:
            stmt = stmt.where(MemoryRecord.kind == kind)
        return [_to_dict(r) for r in s.scalars(stmt.order_by(MemoryRecord.created_at.desc())).all()]


def retrieve_memory(tctx: ToolContext, query: str, limit: int = 5) -> List[Dict[str, Any]]:
    """Relevant, approved, unexpired long-term memory for this user (preferences always included)."""
    items = [m for m in list_memory(tctx) if m["approved"] or m["kind"] != "preference"]
    for m in items:
        m["relevance"] = 1.0 if m["kind"] == "preference" else round(lexical_overlap(query, m["content"]), 3)
    items = [m for m in items if m["relevance"] > 0.15 or m["kind"] in ("preference", "knowledge_base_selection")]
    items.sort(key=lambda m: m["relevance"], reverse=True)
    return items[:limit]


def purge_expired() -> int:
    with session_scope() as s:
        return s.execute(delete(MemoryRecord).where(
            MemoryRecord.expires_at.is_not(None), MemoryRecord.expires_at < _now())).rowcount or 0
