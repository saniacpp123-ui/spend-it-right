"""
Database session & initialization with PostgreSQL primary support and
seamless local SQLite fallback when DATABASE_URL is not configured.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.database.models import Base

logger = logging.getLogger("spend_it_right.db")

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_SQLITE_URL = f"sqlite:///{BASE_DIR / 'data' / 'spend_it_right.db'}"


def get_database_url() -> str:
    url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        return DEFAULT_SQLITE_URL
    # Normalize postgres:// to postgresql:// for SQLAlchemy 2.x
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql://", 1)
    return url


def build_engine():
    url = get_database_url()
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    try:
        eng = create_engine(url, connect_args=connect_args, pool_pre_ping=True)
        # Test connectivity on startup; fall back cleanly to SQLite if remote DB unreachable
        with eng.connect() as conn:
            conn.exec_driver_sql("SELECT 1")
        return eng, ("postgresql" if "postgresql" in url else "sqlite_local_fallback")
    except Exception as exc:
        logger.warning("Primary DATABASE_URL unreachable (%s); falling back to local SQLite.", type(exc).__name__)
        eng = create_engine(DEFAULT_SQLITE_URL, connect_args={"check_same_thread": False})
        return eng, "sqlite_local_fallback"


engine, db_backend_mode = build_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db() -> None:
    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
