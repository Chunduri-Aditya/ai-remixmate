# ─── AI RemixMate — Multi-stage Docker Build ───────────────────────────────
FROM python:3.12-slim AS base

# System deps for audio processing
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    libsndfile1-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# Create non-root user
# Canonical runtime dirs match scripts/core/paths.py:
#   library/ — operator-curated CC catalogue
#   outputs/ — rendered mixes  (was: output/ + mixes/ — stale, removed)
#   data/    — SQLite DB, embeddings, audit log
RUN useradd -m -s /bin/bash remixmate \
    && mkdir -p /app/library /app/data /app/outputs \
    && chown -R remixmate:remixmate /app
USER remixmate

# API port (the Streamlit UI is not deployed; the frontend is a separate build)
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Inside a container the server must accept connections from outside it; which
# address the port is published on is the choice of docker run or compose.
ENV REMIXMATE_API_HOST=0.0.0.0

# Default: start API server
CMD ["python", "-m", "scripts.api.main"]
