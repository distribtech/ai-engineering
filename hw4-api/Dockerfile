# Образ API «Радару зборів». Збирається з кореня репозиторію (там ДЗ2 і ДЗ3, які API загортає):
#   docker compose -f hw4-api/compose.yaml up --build      (або make up у hw4-api/)
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/models \
    HW2_DIR=/app/hw2-rag HW3_DIR=/app/hw3-agent
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-rus curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app

# torch без CUDA: образ на ~2 ГБ менший і запускається без GPU, але reranker на CPU — ~1.5 хв на пошук
# (на GPU 0.2 с). Для демо й бенчмарку — локальний запуск на GPU: make serve
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY hw2-rag/pyproject.toml hw2-rag/README.md hw2-rag/
COPY hw2-rag/src hw2-rag/src
RUN pip install -e hw2-rag
COPY hw4-api/requirements.txt hw4-api/
RUN pip install -r hw4-api/requirements.txt

COPY hw2-rag hw2-rag
COPY hw3-agent hw3-agent
COPY hw4-api hw4-api
WORKDIR /app/hw4-api
RUN useradd -m radar && mkdir -p logs output /models && chown -R radar logs output /models /app/hw3-agent /app/hw2-rag
USER radar
EXPOSE 8040
HEALTHCHECK --interval=15s --timeout=5s --start-period=600s CMD curl -fs localhost:8040/health || exit 1
CMD ["uvicorn", "radar_api.main:app", "--host", "0.0.0.0", "--port", "8040"]
