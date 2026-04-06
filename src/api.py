from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
from dotenv import load_dotenv
from prometheus_fastapi_instrumentator import Instrumentator
from prometheus_client import Histogram, Counter

from src.vector_engine import VectorEngine
from src.frame_extractor import FrameExtractor

load_dotenv()

qdrant_url = os.getenv("QDRANT_URL", ":memory:")
qdrant_api_key = os.getenv("QDRANT_API_KEY")

app = FastAPI()
Instrumentator().instrument(app).expose(app, endpoint="/metrics")

vector_engine = VectorEngine(qdrant_url=qdrant_url, qdrant_api_key=qdrant_api_key)
extractor = FrameExtractor(output_dir="temp_frames")

search_score = Histogram(
    "omnisight_search_score",
    "CLIP similarity scores returned by search",
    buckets=[0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.75, 1.0],
)
search_result_count = Histogram(
    "omnisight_search_result_count",
    "Number of results returned per search",
    buckets=[0, 1, 2, 3, 5, 10, 20],
)
searches_no_results = Counter(
    "omnisight_searches_no_results_total",
    "Number of searches that returned zero results",
)

# Request model
class SearchRequest(BaseModel):
    query: str      # required field
    top_k: int = 5  # optional field with default value

# Response model
class SearchResultItem(BaseModel):
    frame_index: int
    timestamp_sec: float
    filename: str
    source_video: str
    score: float

class SearchResponse(BaseModel):
    query: str
    results: list[SearchResultItem]

@app.get("/health")
def health_check():
    try:
        vector_engine.client.get_collections()
        return {"status": "ok"}
    except Exception:
        raise HTTPException(status_code=503, detail="Qdrant unavailable")

@app.post("/search")
def search_videos(request: SearchRequest) -> SearchResponse:
    try:
        results = vector_engine.search(request.query, limit=request.top_k)
    except Exception:
        raise HTTPException(status_code=503, detail="Vector database unavailable")

    search_result_count.observe(len(results))
    if not results:
        searches_no_results.inc()
    for r in results:
        search_score.observe(r.score)

    response_items = [
        SearchResultItem(
            frame_index=res.frame_index,
            timestamp_sec=res.timestamp_sec,
            filename=res.filename,
            source_video=res.source_video,
            score=res.score
        )
        for res in results
    ]
    return SearchResponse(query=request.query, results=response_items)