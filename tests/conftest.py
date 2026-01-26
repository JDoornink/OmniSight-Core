import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch

from src.api import app, vector_engine, extractor


@pytest.fixture
def client():
    """FastAPI test client for making HTTP requests."""
    return TestClient(app)

@pytest.fixture
def mock_vector_engine():
    """Mock the vector engine to avoid needing Qdrant connection."""
    with patch("src.api.vector_engine") as mock_engine:
        yield mock_engine