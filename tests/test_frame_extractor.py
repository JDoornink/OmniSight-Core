import json
import pytest
import numpy as np
import cv2
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from frame_extractor import FrameExtractor, FrameMetadata


@pytest.fixture
def temp_output_dir(tmp_path):
    """Create a temporary output directory for tests."""
    return tmp_path / "test_frames"


@pytest.fixture
def sample_video(tmp_path):
    """Create a minimal test video file."""
    video_path = tmp_path / "test_video.mp4"

    # Create a simple 3-second video at 10 FPS (30 frames total)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(video_path), fourcc, 10.0, (640, 480))

    for i in range(30):
        # Create frames with different colors to make them distinguishable
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:, :] = (i * 8, 255 - i * 8, 128)  # Varying colors
        out.write(frame)

    out.release()
    return video_path


class TestFrameMetadata:
    def test_frame_metadata_creation(self):
        """Test FrameMetadata dataclass creation."""
        metadata = FrameMetadata(
            frame_index=0,
            timestamp_sec=1.5,
            filename="frame_00000.jpg",
            source_video="test.mp4"
        )

        assert metadata.frame_index == 0
        assert metadata.timestamp_sec == 1.5
        assert metadata.filename == "frame_00000.jpg"
        assert metadata.source_video == "test.mp4"


class TestFrameExtractor:
    def test_init_creates_output_directory(self, temp_output_dir):
        """Test that FrameExtractor creates output directory on init."""
        extractor = FrameExtractor(output_dir=str(temp_output_dir))
        assert temp_output_dir.exists()

    def test_extract_frames_file_not_found(self, temp_output_dir):
        """Test that extract_frames raises error for missing video."""
        extractor = FrameExtractor(output_dir=str(temp_output_dir))

        with pytest.raises(FileNotFoundError):
            extractor.extract_frames("nonexistent_video.mp4")

    def test_extract_frames_basic(self, sample_video, temp_output_dir):
        """Test basic frame extraction from video."""
        extractor = FrameExtractor(output_dir=str(temp_output_dir))
        metadata_list = extractor.extract_frames(str(sample_video), target_fps=1.0)

        # 3-second video at 1 FPS should extract ~3 frames
        assert len(metadata_list) >= 2
        assert len(metadata_list) <= 4

        # Check that frames were actually saved
        for meta in metadata_list:
            frame_path = temp_output_dir / meta.filename
            assert frame_path.exists()

    def test_extract_frames_metadata_saved(self, sample_video, temp_output_dir):
        """Test that metadata.json is created after extraction."""
        extractor = FrameExtractor(output_dir=str(temp_output_dir))
        extractor.extract_frames(str(sample_video), target_fps=1.0)

        metadata_path = temp_output_dir / "metadata.json"
        assert metadata_path.exists()

        with open(metadata_path) as f:
            saved_metadata = json.load(f)

        assert isinstance(saved_metadata, list)
        assert len(saved_metadata) > 0
        assert "frame_index" in saved_metadata[0]
        assert "timestamp_sec" in saved_metadata[0]
        assert "filename" in saved_metadata[0]
        assert "source_video" in saved_metadata[0]

    def test_extract_frames_custom_fps(self, sample_video, temp_output_dir):
        """Test frame extraction with custom FPS."""
        extractor = FrameExtractor(output_dir=str(temp_output_dir))

        # Extract at 5 FPS from 10 FPS video (should get ~15 frames from 30 total)
        metadata_list = extractor.extract_frames(str(sample_video), target_fps=5.0)

        # Should extract more frames at higher FPS
        assert len(metadata_list) >= 10

    def test_extract_frames_sequential_indices(self, sample_video, temp_output_dir):
        """Test that frame indices are sequential."""
        extractor = FrameExtractor(output_dir=str(temp_output_dir))
        metadata_list = extractor.extract_frames(str(sample_video), target_fps=1.0)

        for i, meta in enumerate(metadata_list):
            assert meta.frame_index == i

    def test_extract_frames_timestamp_increases(self, sample_video, temp_output_dir):
        """Test that timestamps increase monotonically."""
        extractor = FrameExtractor(output_dir=str(temp_output_dir))
        metadata_list = extractor.extract_frames(str(sample_video), target_fps=1.0)

        for i in range(1, len(metadata_list)):
            assert metadata_list[i].timestamp_sec > metadata_list[i-1].timestamp_sec

    def test_extract_frames_source_video_name(self, sample_video, temp_output_dir):
        """Test that source video name is correctly recorded."""
        extractor = FrameExtractor(output_dir=str(temp_output_dir))
        metadata_list = extractor.extract_frames(str(sample_video), target_fps=1.0)

        for meta in metadata_list:
            assert meta.source_video == "test_video.mp4"
