FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install . && useradd --create-home appuser && mkdir -p /app/data && chown -R appuser:appuser /app

COPY --chown=appuser:appuser data/documents /app/documents
COPY --chown=appuser:appuser evals /app/evals
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health')" || exit 1
CMD ["uvicorn", "verigraph.app:app", "--host", "0.0.0.0", "--port", "8000"]
