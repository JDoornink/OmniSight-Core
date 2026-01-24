import json
import os
import argparse
from pathlib import Path
from dataclasses import dataclass

from dotenv import load_dotenv
from PIL import Image
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

load_dotenv()


COLLECTION_NAME = "omnisight_frames"
VECTOR_DIM = 512


@dataclass
class SearchResult:
    frame_index: int
    timestamp_sec: float
    filename: str
    source_video: str
    score: float


class VectorEngine:
    def __init__(self, qdrant_url: str = ":memory:", qdrant_api_key: str | None = None):
        """
        Initialize the vector engine with CLIP model and Qdrant client.

        Args:
            qdrant_url: Qdrant server URL or ":memory:" for local testing.
            qdrant_api_key: API key for Qdrant Cloud (optional).
        """
        self.model = SentenceTransformer("clip-ViT-B-32")

        if qdrant_api_key:
            self.client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
        else:
            self.client = QdrantClient(qdrant_url)

        self._ensure_collection()

    def _ensure_collection(self) -> None:
        """Create collection if it doesn't exist."""
        collections = self.client.get_collections().collections
        exists = any(c.name == COLLECTION_NAME for c in collections)

        if not exists:
            self.client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
            )
            print(f"Created collection: {COLLECTION_NAME}")

    def index_frames(self, frames_dir: str) -> int:
        """
        Generate CLIP embeddings for frames and index them in Qdrant.

        Args:
            frames_dir: Directory containing extracted frames and metadata.json.

        Returns:
            Number of frames indexed.
        """
        frames_path = Path(frames_dir)
        metadata_path = frames_path / "metadata.json"

        if not metadata_path.exists():
            raise FileNotFoundError(
                f"metadata.json not found in {frames_dir}. "
                "Run frame_extractor.py first."
            )

        with open(metadata_path) as f:
            metadata_list = json.load(f)

        if not metadata_list:
            print("No frames to index.")
            return 0

        print(f"Indexing {len(metadata_list)} frames...")

        points = []
        for meta in metadata_list:
            img_path = frames_path / meta["filename"]
            if not img_path.exists():
                print(f"Warning: {img_path} not found, skipping.")
                continue

            image = Image.open(img_path).convert("RGB")
            embedding = self.model.encode(image).tolist()

            point = PointStruct(
                id=meta["frame_index"],
                vector=embedding,
                payload={
                    "frame_index": meta["frame_index"],
                    "timestamp_sec": meta["timestamp_sec"],
                    "filename": meta["filename"],
                    "source_video": meta["source_video"],
                },
            )
            points.append(point)

        self.client.upsert(collection_name=COLLECTION_NAME, points=points)
        print(f"Indexed {len(points)} frames to collection '{COLLECTION_NAME}'")
        return len(points)

    def search(self, query: str, limit: int = 5) -> list[SearchResult]:
        """
        Perform semantic search with a text query.

        Args:
            query: Natural language search query (e.g., "blue truck at night").
            limit: Maximum number of results to return.

        Returns:
            List of SearchResult objects sorted by relevance.
        """
        query_vector = self.model.encode(query).tolist()

        results = self.client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=limit,
        ).points

        return [
            SearchResult(
                frame_index=hit.payload["frame_index"],
                timestamp_sec=hit.payload["timestamp_sec"],
                filename=hit.payload["filename"],
                source_video=hit.payload["source_video"],
                score=hit.score,
            )
            for hit in results
        ]


def format_timestamp(seconds: float) -> str:
    """Convert seconds to MM:SS format."""
    mins = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{mins:02d}:{secs:02d}"


def main():
    parser = argparse.ArgumentParser(
        description="CLIP-based vector engine for semantic video search."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Index subcommand
    index_parser = subparsers.add_parser("index", help="Index extracted frames")
    index_parser.add_argument(
        "frames_dir",
        help="Directory containing frames and metadata.json"
    )

    # Search subcommand
    search_parser = subparsers.add_parser("search", help="Search indexed frames")
    search_parser.add_argument("query", help="Natural language search query")
    search_parser.add_argument(
        "-n", "--limit",
        type=int,
        default=5,
        help="Number of results (default: 5)"
    )

    args = parser.parse_args()

    ## Initialize engine (in-memory for local testing)
    #engine = VectorEngine()

    # Initialize engine with Qdrant Cloud credentials from environment
    qdrant_url = os.getenv("QDRANT_URL", ":memory:")
    qdrant_api_key = os.getenv("QDRANT_API_KEY")

    engine = VectorEngine(qdrant_url=qdrant_url, qdrant_api_key=qdrant_api_key)

    if args.command == "index":
        engine.index_frames(args.frames_dir)

    elif args.command == "search":
        results = engine.search(args.query, limit=args.limit)

        if not results:
            print("No results found.")
            return

        print(f"\nResults for: \"{args.query}\"\n")
        for i, result in enumerate(results, 1):
            timestamp = format_timestamp(result.timestamp_sec)
            print(f"{i}. [{timestamp}] {result.filename} (score: {result.score:.3f})")


if __name__ == "__main__":
    main()
