# ── EmailTriageEnv Dockerfile ─────────────────────────────────────────────
# Tagged with `openenv` per HF Space requirements.
# Build: docker build -t emailtriageenv .
# Run:   docker run -p 7860:7860 emailtriageenv

FROM python:3.11-slim

LABEL space-sdk="openenv"

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY . .

# HF Spaces uses port 7860 by default
EXPOSE 7860

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "7860"]