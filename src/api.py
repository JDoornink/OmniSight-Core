from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
from dotenv import load_dotenv

from src.vector_engine import VectorEngine, SearchResult
from src.frame_extractor import FrameExtractor

load_dotenv()

qdrant_url = os.getenv("QDRANT_URL", ":memory:")
qdrant_api_key = os.getenv("QDRANT_API_KEY")

app = FastAPI()
vector_engine = VectorEngine(qdrant_url=qdrant_url, qdrant_api_key=qdrant_api_key)
extractor = FrameExtractor(output_dir="temp_frames")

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
    except Exception as e:
        raise HTTPException(status_code=503, detail="Vector database unavailable")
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