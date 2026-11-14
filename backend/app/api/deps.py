"""Request context: authentication, tenant resolution and role checks.

AUTH_MODE=dev   — identity from ``X-User-Id`` / ``X-Workspace-Id`` headers,
                  falling back to the seeded default tenant. Membership is
                  still verified against the database, so a user cannot pick
                  a workspace they do not belong to.
AUTH_MODE=token — ``Authorization: Bearer <token>``; tokens are stored as
                  SHA-256 hashes in ``api_tokens``.
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, field
from typing import Optional

from fastapi import Depends, Header, HTTPException, Request
from sqlalchemy import select

from app.config import settings
from app.db.models import ApiToken, User, Workspace, WorkspaceMember, utcnow
from app.db.session import DEFAULT_ORG_SLUG, DEFAULT_USER_EMAIL, DEFAULT_WORKSPACE_SLUG, session_scope

ROLE_RANK = {"viewer": 0, "editor": 1, "admin": 2, "owner": 3}


@dataclass(frozen=True)
class RequestContext:
    user_id: str
    organization_id: str
    workspace_id: str
    role: str
    correlation_id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def has_role(self, minimum: str) -> bool:
        return ROLE_RANK.get(self.role, -1) >= ROLE_RANK[minimum]


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def resolve_context(user_id: Optional[str], workspace_id: Optional[str],
                    correlation_id: Optional[str] = None) -> RequestContext:
    """Resolve and verify (user, workspace) membership. Raises 403 on mismatch."""
    with session_scope() as s:
        if user_id:
            user = s.get(User, user_id)
        else:
            user = s.scalar(select(User).where(User.email == DEFAULT_USER_EMAIL))
        if user is None or not user.is_active:
            raise HTTPException(status_code=401, detail="Unknown or inactive user")

        if workspace_id:
            ws = s.get(Workspace, workspace_id)
        else:
            # first workspace the user belongs to (default tenant in dev)
            ws = s.scalar(
                select(Workspace).join(WorkspaceMember, WorkspaceMember.workspace_id == Workspace.id)
                .where(WorkspaceMember.user_id == user.id).order_by(Workspace.created_at)
            )
        if ws is None:
            raise HTTPException(status_code=404, detail="Workspace not found")

        member = s.scalar(select(WorkspaceMember).where(
            WorkspaceMember.workspace_id == ws.id, WorkspaceMember.user_id == user.id))
        if member is None or ws.organization_id != user.organization_id:
            raise HTTPException(status_code=403, detail="Not a member of this workspace")

        return RequestContext(
            user_id=user.id, organization_id=ws.organization_id, workspace_id=ws.id,
            role=member.role, correlation_id=correlation_id or uuid.uuid4().hex,
        )


async def get_context(
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_user_id: Optional[str] = Header(default=None),
    x_workspace_id: Optional[str] = Header(default=None),
    x_correlation_id: Optional[str] = Header(default=None),
) -> RequestContext:
    corr = x_correlation_id or getattr(request.state, "correlation_id", None)
    if settings.auth_mode == "token":
        if not authorization or not authorization.lower().startswith("bearer "):
            raise HTTPException(status_code=401, detail="Missing bearer token")
        digest = hash_token(authorization.split(" ", 1)[1].strip())
        with session_scope() as s:
            tok = s.scalar(select(ApiToken).where(ApiToken.token_hash == digest, ApiToken.revoked.is_(False)))
            if tok is None:
                raise HTTPException(status_code=401, detail="Invalid token")
            tok.last_used_at = utcnow()
            uid = tok.user_id
        return resolve_context(uid, x_workspace_id, corr)
    return resolve_context(x_user_id, x_workspace_id, corr)


def require_role(minimum: str):
    async def _dep(ctx: RequestContext = Depends(get_context)) -> RequestContext:
        if not ctx.has_role(minimum):
            raise HTTPException(status_code=403, detail=f"Requires role '{minimum}' or higher")
        return ctx
    return _dep


def default_context() -> RequestContext:
    """Context for internal/background callers (legacy routes, startup jobs)."""
    return resolve_context(None, None)


__all__ = ["RequestContext", "get_context", "require_role", "resolve_context", "default_context",
           "hash_token", "DEFAULT_ORG_SLUG", "DEFAULT_WORKSPACE_SLUG"]
