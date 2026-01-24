import cv2
import json
import argparse
from pathlib import Path
from dataclasses import dataclass, asdict


@dataclass
class FrameMetadata:
    frame_index: int
    timestamp_sec: float
    filename: str
    source_video: str


class FrameExtractor:
    def __init__(self, output_dir: str = "extracted_frames"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def extract_frames(
        self,
        video_path: str,
        target_fps: float = 1.0,
        quality: int = 95
    ) -> list[FrameMetadata]:
        """
        Extract frames from video at specified FPS rate.

        Args:
            video_path: Path to the input video file.
            target_fps: Frames per second to extract (default 1.0).
            quality: JPEG quality 0-100 (default 95).

        Returns:
            List of FrameMetadata for each extracted frame.
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        source_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if source_fps <= 0:
            raise ValueError(f"Invalid video FPS: {source_fps}")

        frame_interval = int(source_fps / target_fps)
        if frame_interval < 1:
            frame_interval = 1

        print(f"Video: {video_path.name}")
        print(f"Source FPS: {source_fps:.2f}, Target FPS: {target_fps}")
        print(f"Total frames: {total_frames}, Extracting every {frame_interval} frames")

        metadata_list: list[FrameMetadata] = []
        frame_count = 0
        saved_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % frame_interval == 0:
                timestamp_sec = frame_count / source_fps
                filename = f"frame_{saved_count:05d}.jpg"
                output_path = self.output_dir / filename

                cv2.imwrite(
                    str(output_path),
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, quality]
                )

                metadata = FrameMetadata(
                    frame_index=saved_count,
                    timestamp_sec=round(timestamp_sec, 3),
                    filename=filename,
                    source_video=video_path.name
                )
                metadata_list.append(metadata)
                saved_count += 1

            frame_count += 1

        cap.release()

        # Save metadata for vector engine to use
        self._save_metadata(metadata_list)

        print(f"Extracted {saved_count} frames to {self.output_dir}")
        return metadata_list

    def _save_metadata(self, metadata_list: list[FrameMetadata]) -> None:
        metadata_path = self.output_dir / "metadata.json"
        data = [asdict(m) for m in metadata_list]
        with open(metadata_path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"Metadata saved to {metadata_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Extract frames from video at 1 FPS for semantic search indexing."
    )
    parser.add_argument("video", help="Path to input video file")
    parser.add_argument(
        "-o", "--output",
        default="extracted_frames",
        help="Output directory for frames (default: extracted_frames)"
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=1.0,
        help="Target frames per second (default: 1.0)"
    )
    parser.add_argument(
        "--quality",
        type=int,
        default=95,
        help="JPEG quality 0-100 (default: 95)"
    )

    args = parser.parse_args()

    extractor = FrameExtractor(output_dir=args.output)
    extractor.extract_frames(
        video_path=args.video,
        target_fps=args.fps,
        quality=args.quality
    )


if __name__ == "__main__":
    main()
