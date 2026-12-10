FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[ui]"

# Optional local embeddings (EMBEDDING_BACKEND=local): adds CPU PyTorch and bakes the
# model into the image. Build with:  docker compose build --build-arg LOCAL_EMBEDDINGS=1
ARG LOCAL_EMBEDDINGS=0
ARG LOCAL_EMBEDDING_MODEL=intfloat/multilingual-e5-small
RUN if [ "$LOCAL_EMBEDDINGS" = "1" ]; then \
        pip install torch --index-url https://download.pytorch.org/whl/cpu && \
        pip install ".[local]" && \
        python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('${LOCAL_EMBEDDING_MODEL}')"; \
    fi

COPY ui ./ui

EXPOSE 8000 8501
CMD ["uvicorn", "rag_drive.api:app", "--host", "0.0.0.0", "--port", "8000"]
