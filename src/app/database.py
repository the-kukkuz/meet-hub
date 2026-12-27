"""Database configuration and session management."""

import os
import re
import threading
from collections.abc import Generator

from dotenv import load_dotenv
from fastapi import Request
from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.models import Base
from app.settings import DEFAULT_DB_PATH, DEFAULT_DB_URL, PROJECT_ROOT, resolve_database_url

load_dotenv(PROJECT_ROOT / ".env")

DATABASE_URL = resolve_database_url(os.getenv("DATABASE_URL"))

# For SQLite, we need check_same_thread=False for async usage
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(DATABASE_URL, connect_args=connect_args, echo=False)

if DATABASE_URL.startswith("sqlite"):
    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# ─── Ephemeral Incognito Session Store ──────────────────────────────────────
INCOGNITO_HEADER = "X-Incognito-Session"
_SESSION_ID_RE = re.compile(r"^[a-zA-Z0-9\-_]{8,64}$")
_MAX_INCOGNITO_SESSIONS = 20

_incognito_lock = threading.Lock()
_incognito_sessions: dict[str, tuple[Engine, sessionmaker]] = {}


def _is_valid_incognito_id(session_id: str | None) -> bool:
    return bool(session_id and _SESSION_ID_RE.match(session_id))


def _get_incognito_sessionmaker(session_id: str) -> sessionmaker:
    """Return (creating if needed) an isolated in-memory SQLite sessionmaker."""
    with _incognito_lock:
        if session_id in _incognito_sessions:
            return _incognito_sessions[session_id][1]

        # Evict oldest session if cap is reached to bound memory usage
        if len(_incognito_sessions) >= _MAX_INCOGNITO_SESSIONS:
            oldest_key = next(iter(_incognito_sessions))
            old_engine, _ = _incognito_sessions.pop(oldest_key)
            old_engine.dispose()

        temp_engine = create_engine(
            "sqlite:///:memory:",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
            echo=False,
        )
        Base.metadata.create_all(bind=temp_engine)
        temp_factory = sessionmaker(autocommit=False, autoflush=False, bind=temp_engine)
        _incognito_sessions[session_id] = (temp_engine, temp_factory)
        return temp_factory


def clear_incognito_session(session_id: str | None) -> bool:
    """Dispose and remove an ephemeral incognito session."""
    if not _is_valid_incognito_id(session_id):
        return False
    with _incognito_lock:
        entry = _incognito_sessions.pop(session_id, None)
    if entry is not None:
        entry[0].dispose()
        return True
    return False


def get_db(request: Request = None) -> Generator[Session, None, None]:
    """Get database session dependency (routes incognito sessions to in-memory SQLite)."""
    session_id = request.headers.get(INCOGNITO_HEADER) if request is not None else None
    if _is_valid_incognito_id(session_id):
        factory = _get_incognito_sessionmaker(session_id)
    else:
        factory = SessionLocal

    db = factory()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Initialize database tables."""
    Base.metadata.create_all(bind=engine)
