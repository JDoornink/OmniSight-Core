import json
import pytest
import numpy as np
from pathlib import Path
from PIL import Image
from unittest.mock import patch, MagicMock

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from vector_engine import VectorEngine, SearchResult, format_timestamp, COLLECTION_NAME, VECTOR_DIM


class TestSearchResult:
    def test_search_result_creation(self):
        """Test SearchResult dataclass creation."""
        result = SearchResult(
            frame_index=5,
            timestamp_sec=10.5,
            filename="frame_00005.jpg",
            source_video="test.mp4",
            score=0.85
        )

        assert result.frame_index == 5
        assert result.timestamp_sec == 10.5
        assert result.filename == "frame_00005.jpg"
        assert result.source_video == "test.mp4"
        assert result.score == 0.85


class TestFormatTimestamp:
    def test_format_timestamp_zero(self):
        """Test formatting zero seconds."""
        assert format_timestamp(0) == "00:00"

    def test_format_timestamp_seconds_only(self):
        """Test formatting seconds under a minute."""
        assert format_timestamp(45) == "00:45"

    def test_format_timestamp_minutes_and_seconds(self):
        """Test formatting minutes and seconds."""
        assert format_timestamp(125) == "02:05"

    def test_format_timestamp_fractional(self):
        """Test formatting fractional seconds (should truncate)."""
        assert format_timestamp(90.7) == "01:30"


class TestVectorEngineConstants:
    def test_collection_name(self):
        """Test that collection name is set correctly."""
        assert COLLECTION_NAME == "omnisight_frames"

    def test_vector_dimension(self):
        """Test that vector dimension matches CLIP output."""
        assert VECTOR_DIM == 512


@pytest.fixture
def sample_frames_dir(tmp_path):
    """Create a temporary directory with sample frames and metadata."""
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()

    # Create sample images
    for i in range(3):
        img = Image.new('RGB', (100, 100), color=(i * 80, 128, 255 - i * 80))
        img.save(frames_dir / f"frame_{i:05d}.jpg")

    # Create metadata.json
    metadata = [
        {"frame_index": 0, "timestamp_sec": 0.0, "filename": "frame_00000.jpg", "source_video": "test.mp4"},
        {"frame_index": 1, "timestamp_sec": 1.0, "filename": "frame_00001.jpg", "source_video": "test.mp4"},
        {"frame_index": 2, "timestamp_sec": 2.0, "filename": "frame_00002.jpg", "source_video": "test.mp4"},
    ]
    with open(frames_dir / "metadata.json", "w") as f:
        json.dump(metadata, f)

    return frames_dir


@pytest.fixture
def vector_engine():
    """Create a VectorEngine instance with in-memory Qdrant."""
    return VectorEngine(qdrant_url=":memory:")


class TestVectorEngine:
    def test_init_creates_collection(self, vector_engine):
        """Test that VectorEngine creates collection on init."""
        collections = vector_engine.client.get_collections().collections
        collection_names = [c.name for c in collections]
        assert COLLECTION_NAME in collection_names

    def test_init_with_memory_backend(self):
        """Test VectorEngine initialization with in-memory backend."""
        engine = VectorEngine(qdrant_url=":memory:")
        assert engine.client is not None
        assert engine.model is not None

    def test_index_frames_missing_metadata(self, vector_engine, tmp_path):
        """Test that index_frames raises error when metadata.json is missing."""
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()

        with pytest.raises(FileNotFoundError) as exc_info:
            vector_engine.index_frames(str(empty_dir))

        assert "metadata.json not found" in str(exc_info.value)

    def test_index_frames_basic(self, vector_engine, sample_frames_dir):
        """Test basic frame indexing."""
        count = vector_engine.index_frames(str(sample_frames_dir))
        assert count == 3

    def test_index_frames_empty_metadata(self, vector_engine, tmp_path):
        """Test indexing with empty metadata list."""
        frames_dir = tmp_path / "frames"
        frames_dir.mkdir()

        with open(frames_dir / "metadata.json", "w") as f:
            json.dump([], f)

        count = vector_engine.index_frames(str(frames_dir))
        assert count == 0

    def test_index_frames_missing_image(self, vector_engine, tmp_path):
        """Test that missing images are skipped during indexing."""
        frames_dir = tmp_path / "frames"
        frames_dir.mkdir()

        # Create only one image but metadata for two
        img = Image.new('RGB', (100, 100), color=(128, 128, 128))
        img.save(frames_dir / "frame_00000.jpg")

        metadata = [
            {"frame_index": 0, "timestamp_sec": 0.0, "filename": "frame_00000.jpg", "source_video": "test.mp4"},
            {"frame_index": 1, "timestamp_sec": 1.0, "filename": "frame_00001.jpg", "source_video": "test.mp4"},
        ]
        with open(frames_dir / "metadata.json", "w") as f:
            json.dump(metadata, f)

        count = vector_engine.index_frames(str(frames_dir))
        assert count == 1  # Only one image was indexed

    def test_search_returns_results(self, vector_engine, sample_frames_dir):
        """Test that search returns results after indexing."""
        vector_engine.index_frames(str(sample_frames_dir))

        results = vector_engine.search("a colorful image", limit=2)

        assert len(results) == 2
        assert all(isinstance(r, SearchResult) for r in results)

    def test_search_result_fields(self, vector_engine, sample_frames_dir):
        """Test that search results have all required fields."""
        vector_engine.index_frames(str(sample_frames_dir))

        results = vector_engine.search("test query", limit=1)

        assert len(results) == 1
        result = results[0]
        assert isinstance(result.frame_index, int)
        assert isinstance(result.timestamp_sec, float)
        assert isinstance(result.filename, str)
        assert isinstance(result.source_video, str)
        assert isinstance(result.score, float)

    def test_search_respects_limit(self, vector_engine, sample_frames_dir):
        """Test that search respects the limit parameter."""
        vector_engine.index_frames(str(sample_frames_dir))

        results = vector_engine.search("query", limit=1)
        assert len(results) == 1

        results = vector_engine.search("query", limit=2)
        assert len(results) == 2

    def test_search_empty_collection(self, vector_engine):
        """Test searching an empty collection."""
        results = vector_engine.search("test query")
        assert len(results) == 0

    def test_search_scores_are_valid(self, vector_engine, sample_frames_dir):
        """Test that search scores are valid numbers."""
        vector_engine.index_frames(str(sample_frames_dir))

        results = vector_engine.search("image", limit=3)

        for result in results:
            assert result.score is not None
            assert isinstance(result.score, float)
