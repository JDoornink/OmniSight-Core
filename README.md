# OmniSight: A Self-Healing Multimodal Video Search Engine

OmniSight is a production-grade **Machine Learning Engineering** project that bridges **Computer Vision** and **Site Reliability Engineering (SRE)**. It indexes city street video for semantic natural language search and includes a fully automated self-healing pipeline that detects model drift, analyzes it with an LLM agent, and triggers retraining — all without human intervention.

---

## Key Features

- **Multimodal Semantic Search** — CLIP (ViT-B-32) maps video frames and text queries into the same vector space for natural language search (e.g. "Find a red truck at night")
- **Vector Database** — Qdrant for high-performance nearest-neighbor search over 512-dim embeddings
- **Self-Healing Pipeline** — Prometheus detects score drift → Evidently AI confirms it → Gemini LLM Agent analyzes the alert → GitHub Actions triggers automated retraining
- **Cloud-Native Infrastructure** — Terraform-managed GKE Autopilot + Artifact Registry on GCP
- **Full CI/CD** — GitHub Actions: lint (ruff) → test (pytest) → build & push Docker image → deploy to GKE

---

## Self-Healing Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        GKE Autopilot                            │
│                                                                 │
│  ┌─────────────────┐     scrape /metrics     ┌──────────────┐  │
│  │  omnisight-api  │ ──────────────────────► │  Prometheus  │  │
│  │  (FastAPI+CLIP) │                         │  (ClusterIP) │  │
│  └─────────────────┘                         └──────┬───────┘  │
│                                                     │ query    │
│  ┌──────────────────────────────────────────────────▼───────┐  │
│  │                  drift-detector (CronJob, hourly)         │  │
│  │  1. Fetch omnisight_search_score histogram from Prometheus│  │
│  │  2. Evidently AI: DataDriftPreset vs baseline_scores.csv  │  │
│  │  3. Drift detected → hand off to self-healing agent       │  │
│  └──────────────────────────────┬────────────────────────────┘  │
└─────────────────────────────────│───────────────────────────────┘
                                  │
                    ┌─────────────▼──────────────┐
                    │    healing_agent.py          │
                    │    (LangChain + Gemini 2.0) │
                    │                             │
                    │  Tools:                     │
                    │  • query_prometheus          │
                    │  • check_api_health          │
                    │  • trigger_retraining ──────────────────────┐
                    └─────────────────────────────┘              │
                                                                  │ repository_dispatch
                                                    ┌────────────▼─────────────┐
                                                    │  GitHub Actions           │
                                                    │  retrain.yml              │
                                                    │  → reindex frames         │
                                                    │    with CLIP embeddings   │
                                                    └──────────────────────────┘
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| ML Model | CLIP ViT-B-32 via `sentence-transformers` |
| Vector DB | Qdrant Cloud (free tier, 1GB / 1M vectors, 512-dim) |
| API | FastAPI + Uvicorn |
| UI | Streamlit |
| Monitoring | Prometheus + Evidently AI (DataDriftPreset) |
| Self-Healing Agent | LangChain + Gemini 2.0 Flash (LangGraph react agent) |
| Container | Docker (python:3.10-slim) |
| IaC | Terraform ~> 5.0 (Google provider) |
| Cloud | GCP — GKE Autopilot + Artifact Registry |
| CI/CD | GitHub Actions — lint → test → build & push → deploy |
| Secrets | Kubernetes Secrets managed via Terraform |
| Testing | pytest, httpx, pytest-cov (51 tests) |
| Linting | ruff |

---

## Getting Started

### Prerequisites
- Python 3.10+
- Docker & Terraform
- GCP Account (Artifact Registry and GKE APIs enabled)
- Qdrant Cloud API key — [cloud.qdrant.io](https://cloud.qdrant.io)
- Google Gemini API key — [aistudio.google.com](https://aistudio.google.com/apikey)

### Local Setup

```bash
git clone https://github.com/JDoornink/OmniSight-Core.git
cd OmniSight-Core

python -m venv venv
source venv/Scripts/activate  # Windows Git Bash
# source venv/bin/activate    # Linux/Mac

pip install -r requirements.txt
```

### Environment Variables

```bash
cp .env.example .env
# Edit .env:
# QDRANT_URL=https://your-cluster.us-east4-0.gcp.cloud.qdrant.io
# QDRANT_API_KEY=your-api-key
```

Without `.env`, the app uses in-memory Qdrant (resets on restart).

### Run Tests

```bash
pytest tests/ -v
# 51 tests — no real Qdrant, Prometheus, or LLM connections needed
```

### Run API Locally

```bash
uvicorn src.api:app --reload
# Swagger UI: http://localhost:8000/docs
# Metrics:    http://localhost:8000/metrics
```

### Frame Extraction + Search (CLI)

```bash
python src/frame_extractor.py sample_data/your_video.mp4 -o test_frames
python src/vector_engine.py index test_frames/
python src/vector_engine.py search "blue truck at night"
```

---

## Cloud Deployment (GKE)

### 1. Provision Infrastructure

```bash
cd infrastructure
cp terraform.tfvars.example terraform.tfvars
# Fill in: project_id, qdrant_url, qdrant_api_key, gemini_api_key, github_token

terraform init
terraform plan
terraform apply
```

This provisions: GKE Autopilot cluster, Artifact Registry, VPC, and all Kubernetes Secrets.

> **Cost:** GKE Autopilot costs ~$0.10/hr. Run `terraform destroy` when not in use.

### 2. Deploy

Merge to `main` — CI/CD automatically:
1. Lints (ruff)
2. Tests (pytest)
3. Builds and pushes Docker image to Artifact Registry
4. Deploys to GKE

### 3. Access Services

```bash
# API + Streamlit UI — get external IPs
kubectl get services

# Prometheus
kubectl port-forward svc/prometheus 9090:9090
# Open: http://localhost:9090
```

---

## Self-Healing Pipeline

The self-healing loop runs automatically once deployed:

1. **Prometheus** scrapes `/metrics` from the API every 15s, recording `omnisight_search_score` (CLIP similarity scores)

2. **Drift Detector** (`k8s/drift-cronjob.yaml`) runs hourly:
   ```bash
   python src/drift_detector.py
   ```
   Queries the Prometheus histogram, reconstructs the score distribution, and runs an Evidently AI `DataDriftPreset` comparison against `data/baseline_scores.csv`

3. **Healing Agent** (`src/healing_agent.py`) — if drift is detected, a LangGraph react agent (Gemini 2.0 Flash) is invoked with tools to:
   - Query Prometheus for additional context
   - Check API health
   - Decide whether to trigger retraining

4. **Retraining** — if the agent confirms drift, it fires a `repository_dispatch` to GitHub Actions, which runs `retrain.yml` to reindex frames with updated embeddings

### Manual Trigger

Test the retraining workflow manually from GitHub Actions → `Retrain` → `Run workflow`.

### Create a Baseline

```bash
# Index some frames and run searches, then capture the scores
python src/vector_engine.py index data/
# Scores are recorded automatically by Prometheus; export to data/baseline_scores.csv
```

---

## Project Structure

```
OmniSight-Core/
├── src/
│   ├── frame_extractor.py   # OpenCV video frame extraction at 1 FPS
│   ├── vector_engine.py     # CLIP embeddings + Qdrant vector search
│   ├── api.py               # FastAPI REST API + Prometheus metrics
│   ├── drift_detector.py    # Evidently AI drift detection + agent handoff
│   ├── healing_agent.py     # LangChain + Gemini self-healing agent
│   └── Dockerfile
├── tests/
│   ├── test_api.py
│   ├── test_frame_extractor.py
│   ├── test_vector_engine.py
│   ├── test_healing_agent.py
│   └── test_e2e_self_healing.py  # End-to-end pipeline tests
├── k8s/
│   ├── deployment.yaml
│   ├── service.yaml
│   ├── streamlit-deployment.yaml
│   ├── streamlit-service.yaml
│   ├── prometheus-config.yaml
│   ├── prometheus-deployment.yaml
│   └── drift-cronjob.yaml        # Hourly drift detection job
├── infrastructure/
│   ├── main.tf              # GCP + K8s secrets (Terraform)
│   ├── variables.tf
│   └── terraform.tfvars.example
├── ui/
│   └── app.py               # Streamlit search UI
├── .github/workflows/
│   ├── ci.yml               # lint → test → build & push → deploy
│   └── retrain.yml          # triggered by repository_dispatch
└── data/
    └── baseline_scores.csv  # Reference distribution for drift detection
```

---

## Cost Controls

- Set GCP budget alerts at $25 / $50 / $75
- Run `terraform destroy` when GKE is not needed
- Artifact Registry: 500MB free tier
- Qdrant Cloud: 1GB / 1M vectors free tier
- Gemini API: free tier sufficient for hourly CronJob usage
