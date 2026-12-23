from __future__ import annotations

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from malgen.models import Base

_IN_MEMORY = {"sqlite://", "sqlite:///:memory:"}
_engines: dict[str, Engine] = {}


def get_engine(db_url: str) -> Engine:
    if db_url not in _engines:
        kwargs: dict = {}
        if db_url in _IN_MEMORY:
            kwargs = {
                "connect_args": {"check_same_thread": False},
                "poolclass": StaticPool,
            }
        _engines[db_url] = create_engine(db_url, **kwargs)
    return _engines[db_url]


def get_session(db_url: str) -> Session:
    return sessionmaker(bind=get_engine(db_url))()


_MIGRATIONS = [
    ("binaries", "scan_error", "TEXT"),
    ("binaries", "disassembly", "TEXT"),
]


def init_db(db_url: str) -> None:
    engine = get_engine(db_url)
    Base.metadata.create_all(engine)
    _migrate(engine)


def _migrate(engine: Engine) -> None:
    """Add columns added after the initial schema, so existing DBs keep working."""
    from sqlalchemy import inspect, text

    insp = inspect(engine)
    tables = insp.get_table_names()
    for table, column, ctype in _MIGRATIONS:
        if table not in tables:
            continue
        cols = {c["name"] for c in insp.get_columns(table)}
        if column not in cols:
            with engine.begin() as conn:
                conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {ctype}"))
