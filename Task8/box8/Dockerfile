FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Копируем исходники и pyproject.toml до pip install, чтобы hatchling видел файлы из only-include
COPY pyproject.toml server.py bio_embedder.py chroma_client.py ./

RUN pip install --upgrade pip && \
    pip install --extra-index-url https://pytorch.org .

RUN mkdir -p /app/data/antibody_chroma_db /app/models/esm2_8M /app/sequences

EXPOSE 8000

CMD ["fastmcp", "run", "server.py", "--transport", "sse", "--host", "0.0.0.0", "--port", "8000"]
