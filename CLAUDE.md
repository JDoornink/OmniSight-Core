# CLAUDE.md — OmniSight-Core

## What This Project Is

OmniSight is a **self-healing multimodal video search engine**. It indexes city street video and allows semantic natural language queries (e.g., "Find a blue truck at night") using CLIP embeddings and Qdrant vector search. The "self-healing" aspect means Prometheus detects model drift, an LLM Agent analyzes the logs, and GitHub Actions automatically triggers retraining.

**User background:** DevOps Engineer transitioning to ML Engineer. This project demonstrates production-grade MLOps, Computer Vision, and IaC skills.

---

## Project Structure

```
OmniSight-Core/
├── src/
│   ├── frame_extractor.py   # OpenCV video frame extraction at 1 FPS
│   ├── vector_engine.py     # CLIP embeddings + Qdrant vector search
│   ├── api.py               # FastAPI REST API (GET /health, POST /search)
│   └── Dockerfile           # python:3.10-slim, installs OpenCV system deps
├── tests/
│   ├── conftest.py          # Fixtures: TestClient, mock_vector_engine
│   ├── test_api.py          # Integration tests for API endpoints
│   ├── test_frame_extractor.py
│   └── test_vector_engine.py
├── infrastructure/
│   ├── main.tf              # GCP APIs, Artifact Registry, VPC, GKE Autopilot
│   ├── variables.tf
│   ├── outputs.tf
│   └── terraform.tfvars.example
├── requirements.txt
├── .env                     # Local only — Qdrant Cloud credentials (gitignored)
└── .env.example             # Gitignored — contains real URL/key as template
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| ML Model | CLIP ViT-B-32 via `sentence-transformers` |
| Vector DB | Qdrant Cloud (free tier, 1GB / 1M vectors) |
| Vector Dim | 512 |
| Collection | `omnisight_frames` |
| API | FastAPI + Uvicorn |
| Testing | pytest, httpx, pytest-cov |
| Container | Docker (python:3.10-slim) |
| IaC | Terraform ~> 5.0 (Google provider) |
| Cloud | GCP — GKE Autopilot + Artifact Registry |
| CI/CD | GitHub Actions (not yet implemented) |
| Monitoring | Prometheus + Evidently AI (not yet implemented) |
| Self-healing | LangChain LLM Agent (not yet implemented) |

---

## Development Progress (21-Day Plan)

### Week 1 — ML Core ✅ Complete
- [x] Day 1-2: `frame_extractor.py` — OpenCV, 1 FPS extraction
- [x] Day 3-4: `vector_engine.py` — CLIP embeddings, 512-dim
- [x] Day 5-6: Qdrant Cloud integration, terminal search working
- [x] Day 7: Unit tests for frame_extractor and vector_engine

### Week 2 — Engineering & Cloud Infrastructure (In Progress)
- [x] Day 8-9: FastAPI wrapper (`/health`, `/search`)
- [x] Day 10: Integration tests for API endpoints
- [x] Day 11-12: Terraform — GCP Artifact Registry + GKE Autopilot + VPC
- [ ] **Day 13: GitHub Actions CI/CD — lint, test, build Docker image, push to Artifact Registry** ← NEXT
- [ ] Day 14: Deploy to GKE, Streamlit public UI

### Week 3 — MLOps & Self-Healing
- [ ] Day 15-16: Prometheus + Evidently AI (search confidence + embedding drift metrics)
- [ ] Day 17-18: GitHub Action webhook for retraining on drifted data
- [ ] Day 19-20: LangChain LLM Agent parses alerts and triggers self-healing
- [ ] Day 21: End-to-end test of self-healing pipeline + docs cleanup

---

## Local Setup

```bash
# Activate virtual environment (Windows Git Bash)
source venv/Scripts/activate

# Install dependencies
pip install -r requirements.txt

# Run tests (no Qdrant needed — tests use mocks)
pytest tests/ -v

# Run API locally
uvicorn src.api:app --reload
# Swagger UI: http://localhost:8000/docs
```

### Environment Variables
Copy `.env.example` to `.env` and fill in Qdrant Cloud credentials:
```
QDRANT_URL=https://your-cluster.us-east4-0.gcp.cloud.qdrant.io
QDRANT_API_KEY=your-api-key
```
Without `.env`, the app falls back to `:memory:` (in-process Qdrant, resets on restart).

### Frame Extraction + Search (CLI)
```bash
python src/frame_extractor.py sample_data/your_video.mp4 -o test_frames
python src/vector_engine.py index test_frames/
python src/vector_engine.py search "blue truck at night"
```

---

## Infrastructure (Terraform)

All Terraform lives in `infrastructure/`. GCP project: `omnisight-core`, region: `us-central1`.

```bash
cd infrastructure
cp terraform.tfvars.example terraform.tfvars  # add your project_id
terraform init
terraform plan
terraform apply
terraform destroy  # run when not in use to avoid billing
```

**Important:** GKE Autopilot costs ~$0.10/hr even with no workloads. Destroy when not in use.

GCP requires admin PowerShell for gcloud auth:
```powershell
gcloud auth application-default login
```

---

## Key Conventions

- **Tests use mocks** — `mock_vector_engine` fixture patches Qdrant; no real connection needed for tests
- **VectorEngine supports `:memory:`** — pass no env vars for local in-process testing
- **Branch workflow** — feature branches merged to `main` via PRs; current branch: `containerization_and_deploy`
- **Terraform state** is local (not remote backend yet); `.tfstate` files are gitignored
- **`sample_data/`, `test_frames/`, `Timeline-Checklist.md`** are gitignored (local only)

---

## Cost Controls

- Set GCP budget alerts at $25 / $50 / $75
- Artifact Registry: 500MB free tier
- Qdrant Cloud: 1GB / 1M vectors free tier
- Run `terraform destroy` when GKE cluster is not needed
