import pytest
from fastapi.testclient import TestClient
from  unittest.mock import patch, MagicMock

from src.api import app

class TestHealthEndpoint:
    """Integration tests for GET /health endpoint."""

    def test_health_returns_ok(self, client, mock_vector_engine):
        """Health check should return status ok when Qdrant is available."""
        # Arrange - mock successful Qdrant connection
        mock_vector_engine.client.get_collections.return_value = MagicMock()
        # Act
        response = client.get("/health")
        # 
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}

    def test_health_returns_error_when_qdrant_unavailable(self, client, mock_vector_engine):
        """Health check should return error when Qdrant is unavailable."""
        # Arrange - mock Qdrant connection failure
        mock_vector_engine.client.get_collections.side_effect = Exception("Qdrant unavailable")
        # Act
        response = client.get("/health")
        # Assert
        assert response.status_code == 503
       

class TestSearchEndpoint:
    """Integration tests for POST /search endpoint."""

    def test_search_return_results(self, client, mock_vector_engine):
        """Search should return results when vector engine responds."""
        # Arrange - mock vector engine search response
        mock_vector_engine.search.return_value = [
            MagicMock(
                frame_index=0,
                timestamp_sec=1.5,
                filename="frame_0000.jpg",
                source_video="test.mp4",
                score=0.95
            )
        ]
        # Act
        response = client.post("/search", json={"query": "a red car", "top_k": 5})

        # Assert
        assert response.status_code == 200
        data = response.json()
        assert data["query"] == "a red car"
        assert len(data["results"]) == 1
        assert data["results"][0]["score"] == 0.95

    def test_search_with_default_top_k(self, client, mock_vector_engine):
        """Search should use default top_k=5 when not provided."""
        # Arrange - mock vector engine search response
        mock_vector_engine.search.return_value = []
        # Act
        response = client.post("/search", json={"query": "test"})

        # Assert
        assert response.status_code == 200
        mock_vector_engine.search.assert_called_once_with("test", limit=5)
        
    def test_search_returns_422_for_missing_query(self, client):
        """Search should return 422 when query is missing."""
        # Act
        response = client.post("/search", json={})
        
        # Assert
        assert response.status_code == 422

    def test_search_returns_503_when_vector_engine_fails(self, client, mock_vector_engine):
        """Search should return 503 when vector engine raises an exception."""
        # Arrange - mock vector engine to raise exception
        mock_vector_engine.search.side_effect = Exception("Vector engine error")
        
        # Act
        response = client.post("/search", json={"query": "test"})
        
        # Assert
        assert response.status_code == 503