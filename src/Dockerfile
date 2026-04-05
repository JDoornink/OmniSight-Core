# Use a lightweight Python image
FROM python:3.10-slim

# Install system dependencies for OpenCV
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Set the working directory
WORKDIR /app

# Copy requirements and install
COPY requirements.txt .
# Install CPU-only PyTorch first to avoid pulling in CUDA (~2GB of GPU libraries we don't need)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the CLIP model so it's baked into the image.
# This avoids a runtime download and prevents ephemeral storage eviction on GKE.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('clip-ViT-B-32')"

# Copy source code and baseline data
COPY src/ ./src/
COPY data/ ./data/

# Expose the port uvicorn will listen on
EXPOSE 8080

# Start the FastAPI app
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8080"]