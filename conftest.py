"""
Shared pytest fixtures.
"""
import pytest
from fastapi.testclient import TestClient

from src.database.models import init_db, SessionLocal, Base, engine
from src.api.app import app


@pytest.fixture(scope="session", autouse=True)
def setup_test_db():
    """Create all tables once for the entire test session."""
    init_db()
    yield
    # Teardown: drop all tables to leave clean state
    Base.metadata.drop_all(bind=engine)


@pytest.fixture(scope="module")
def db_session():
    """Provide a DB session for direct DB tests."""
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture(scope="module")
def api_client():
    """FastAPI test client."""
    with TestClient(app) as client:
        yield client
