# syntax=docker/dockerfile:1
FROM python:3.11-slim

# System deps occasionally needed by sentence-transformers / chromadb wheels.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface

WORKDIR /code

# Install dependencies first for better layer caching.
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# App source and data folder.
COPY app ./app
COPY data ./data

EXPOSE 8000

# Persisted vector store and model cache live on mounted volumes (see compose).
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
