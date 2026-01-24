# OmniSight: A Self-Healing Multimodal Search Engine

OmniSight is a production-grade **Machine Learning Engineering** project that bridges the gap between cutting-edge **Computer Vision** and **Site Reliability Engineering (SRE)**. 

It features a multimodal video search engine capable of understanding semantic queries (e.g., "Find a red truck at night") and a self-healing infrastructure that automatically detects model performance decay and triggers retraining.

Note: "Extracted at 1 FPS to balance semantic coverage with computational efficiency, reducing storage costs by 96% compared to raw 24 FPS video while maintaining event detection accuracy."

## 🌟 Key Features

* **Multimodal Semantic Search:** Uses **CLIP (Contrastive Language-Image Pre-training)** to map video frames and natural language queries into the same vector space.
* **Vector Database Integration:** Powered by **Qdrant** for high-performance, low-latency nearest-neighbor search.
* **Autonomous MLOps:** Integrated monitoring with **Prometheus** and **Evidently AI** to detect data drift.
* **Self-Healing Pipeline:** An **LLM Agent** analyzes drift alerts and triggers automated retraining via **GitHub Actions**.
* **Cloud-Native Infrastructure:** Managed via **Terraform** and deployed on **Google Kubernetes Engine (GKE)**.

---

## 🚀 Getting Started

This project is built with a **DevOps-first mindset**, prioritizing environment isolation, reproducibility, and cloud-native scalability.

### 1. Prerequisites
* **Python 3.10+**
* **Docker** & **Terraform**
* **GCP Account** (Artifact Registry and GKE APIs enabled)
* **Qdrant Cloud API Key** (Get a free tier key at [qdrant.tech](https://qdrant.tech))

### 2. Local Environment Setup
We use a virtual environment to ensure dependency isolation.

```bash
# Clone the repository
git clone https://github.com/JDoornink/OmniSight-Core.git
cd OmniSight-Core

# Create and activate virtual environment
python -m venv venv
source venv/Scripts/activate  # Git Bash on Windows
# Or on Linux/Mac: source venv/bin/activate

# Verify you're in the virtual environment
echo $VIRTUAL_ENV  # Should show the venv path

# Install dependencies
pip install -r requirements.txt
```

### 3. Extract Frames from Video
Extract frames at 1 FPS from a sample video:

```bash
python src/frame_extractor.py sample_data/your_video.mp4 -o test_frames
```

Options:
- `-o, --output` — Output directory (default: `extracted_frames`)
- `--fps` — Target frames per second (default: `1.0`)
- `--quality` — JPEG quality 0-100 (default: `95`)

### 4. Index and Search while runnning locally
Index extracted frames and perform semantic search:

```bash
python -c "
from src.vector_engine import VectorEngine

engine = VectorEngine()
engine.index_frames('test_frames')
results = engine.search('cars on the road')
for r in results:
    print(f'{r.timestamp_sec}s - {r.filename} (score: {r.score:.3f})')
"
```

Try different queries:
- `"traffic at night"`
- `"pedestrians crossing"`
- `"blue truck"`

Note: Currently uses in-memory Qdrant. Data resets between runs.

---

## ☁️ Using Qdrant Cloud

For persistent storage across sessions, configure Qdrant Cloud.

### 1. Configure Credentials

```bash
# Copy the example environment file
cp .env.example .env

# Edit .env and add your Qdrant Cloud credentials:
# QDRANT_URL=https://your-cluster.us-east4-0.gcp.cloud.qdrant.io
# QDRANT_API_KEY=your-api-key-here
```

Get your credentials from [cloud.qdrant.io](https://cloud.qdrant.io).

### 2. Index Frames

Index extracted frames to Qdrant Cloud:

```bash
python src/vector_engine.py index test_frames/
```

### 3. Semantic Search

Perform semantic search queries from the terminal:

```bash
python src/vector_engine.py search "car on the road"
python src/vector_engine.py search "truck"
python src/vector_engine.py search "traffic at night"
python src/vector_engine.py search "highway"
```

Get more results with the `-n` flag:

```bash
python src/vector_engine.py search "vehicle" -n 10
```

Your frames are persistently stored in Qdrant Cloud, so you can search across sessions without re-indexing.

# Using FastAPI
## To run: 
```bash
uvicorn src.api:app --reload
```
## Visit localhost:8000/docs to see Swagger page with endpoints
