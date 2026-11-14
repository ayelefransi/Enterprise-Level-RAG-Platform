"""Database engine/session management and default-tenant bootstrap."""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from typing import Iterator, Optional

from sqlalchemy import create_engine, event, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import settings
from app.db.models import Base, Organization, User, Workspace, WorkspaceMember

logger = logging.getLogger(__name__)

DEFAULT_ORG_SLUG = "default"
DEFAULT_WORKSPACE_SLUG = "default"
DEFAULT_USER_EMAIL = "local-user@localhost"

_engine: Optional[Engine] = None
_SessionLocal: Optional[sessionmaker] = None


def _make_engine(url: str) -> Engine:
    kwargs = {"future": True, "pool_pre_ping": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
        path = url.replace("sqlite:///", "", 1)
        if path and path != ":memory:" and not path.startswith(":"):
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        if url in ("sqlite://", "sqlite:///:memory:"):
            from sqlalchemy.pool import StaticPool
            kwargs["poolclass"] = StaticPool
    engine = create_engine(url, **kwargs)
    if url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _fk_on(dbapi_conn, _):  # enforce FK constraints (incl. cascades) on SQLite
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            cur.close()
    return engine


def configure(url: Optional[str] = None) -> Engine:
    """(Re)configure the engine. Tests call this with an in-memory URL."""
    global _engine, _SessionLocal
    _engine = _make_engine(url or settings.database_url)
    _SessionLocal = sessionmaker(bind=_engine, expire_on_commit=False, future=True)
    return _engine


def get_engine() -> Engine:
    if _engine is None:
        configure()
    return _engine  # type: ignore[return-value]


@contextmanager
def session_scope() -> Iterator[Session]:
    if _SessionLocal is None:
        configure()
    session: Session = _SessionLocal()  # type: ignore[misc]
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_db(create_tables: Optional[bool] = None) -> None:
    """Create tables (SQLite/dev) and make sure the default tenant exists.

    PostgreSQL deployments run ``alembic upgrade head`` instead; set
    ``create_tables=False`` (the default for non-SQLite URLs).
    """
    engine = get_engine()
    if create_tables is None:
        create_tables = engine.url.get_backend_name() == "sqlite"
    if create_tables:
        Base.metadata.create_all(engine)
    seed_default_tenant()


def seed_default_tenant() -> dict:
    with session_scope() as s:
        org = s.scalar(select(Organization).where(Organization.slug == DEFAULT_ORG_SLUG))
        if org is None:
            org = Organization(name="Default Organization", slug=DEFAULT_ORG_SLUG)
            s.add(org)
            s.flush()
        ws = s.scalar(select(Workspace).where(
            Workspace.organization_id == org.id, Workspace.slug == DEFAULT_WORKSPACE_SLUG))
        if ws is None:
            ws = Workspace(organization_id=org.id, name="Default Workspace", slug=DEFAULT_WORKSPACE_SLUG)
            s.add(ws)
            s.flush()
        user = s.scalar(select(User).where(User.email == DEFAULT_USER_EMAIL))
        if user is None:
            user = User(organization_id=org.id, email=DEFAULT_USER_EMAIL, display_name="Local User")
            s.add(user)
            s.flush()
        member = s.scalar(select(WorkspaceMember).where(
            WorkspaceMember.workspace_id == ws.id, WorkspaceMember.user_id == user.id))
        if member is None:
            s.add(WorkspaceMember(workspace_id=ws.id, user_id=user.id, role="owner"))
        return {"organization_id": org.id, "workspace_id": ws.id, "user_id": user.id}
