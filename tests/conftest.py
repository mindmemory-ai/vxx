import pytest

import malgen.db as db


@pytest.fixture(autouse=True)
def _isolate_db_engines():
    """Fresh in-memory SQLite per test: drop cached engines around each test."""
    db._engines.clear()
    yield
    db._engines.clear()
