# syntax=docker/dockerfile:1.7

FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    APP_MODULE=src.api.main:app \
    APP_HOST=0.0.0.0 \
    APP_PORT=8000 \
    UVICORN_WORKERS=1 \
    MODEL_DIR=/app/models \
    RESULTS_DIR=/app/results \
    MLFLOW_TRACKING_URI=http://127.0.0.1:5000 \
    MLFLOW_EXPERIMENT_NAME=churn-prediction-xgboost

WORKDIR /app

RUN addgroup --system appgroup \
    && adduser --system --ingroup appgroup appuser

COPY requirements.txt ./requirements.txt
RUN python -m pip install --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY models ./models
COPY train.py ./train.py
COPY explain.py ./explain.py
COPY README.md ./README.md

RUN mkdir -p /app/results /app/artifacts /app/mlruns \
    && chown -R appuser:appgroup /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health').read()"

CMD ["sh", "-c", "uvicorn ${APP_MODULE} --host ${APP_HOST} --port ${APP_PORT} --workers ${UVICORN_WORKERS}"]
