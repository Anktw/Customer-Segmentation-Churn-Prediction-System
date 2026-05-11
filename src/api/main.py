"""
Module: src.api.main
Description: Production-grade FastAPI inference service for churn prediction.
Author: Ankit Tiwari
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.api.schemas import (
    BatchPredictRequest,
    BatchPredictionResponse,
    ErrorResponse,
    HealthResponse,
    PredictRequest,
    PredictionResponse,
)
from src.api.utils import get_settings, load_inference_artifacts, score_records
from src.utils.logger import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Warm up and validate inference dependencies at startup."""
    settings = get_settings()
    logger.info("Starting churn inference service")
    logger.info("MLflow tracking URI: %s", settings.mlflow_tracking_uri)
    logger.info("MLflow experiment: %s", settings.mlflow_experiment_name)

    try:
        artifacts = await run_in_threadpool(load_inference_artifacts)
        app.state.artifacts = artifacts
        app.state.ready = True
        logger.info("Inference artifacts loaded during startup")
    except Exception as exc:
        app.state.artifacts = None
        app.state.ready = False
        logger.exception("Startup artifact loading failed: %s", str(exc))

    yield
    logger.info("Shutting down churn inference service")


app = FastAPI(
    title="Customer Churn Prediction API",
    description=(
        "Production-grade FastAPI service for churn prediction, segmentation, "
        "and optional SHAP-based risk driver explanations."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_tags=[
        {
            "name": "health",
            "description": "Deployment and readiness checks for orchestration platforms.",
        },
        {
            "name": "inference",
            "description": "Single-record and batch churn predictions with business segmentation.",
        },
    ],
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
    """Return a compact validation error payload."""
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content=ErrorResponse(
            detail="Request validation failed.",
            error_type="validation_error",
            extra={"errors": exc.errors()},
        ).model_dump(),
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(_: Request, exc: HTTPException) -> JSONResponse:
    """Return consistent HTTP error payloads."""
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            detail=str(exc.detail),
            error_type="http_error",
        ).model_dump(),
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(_: Request, exc: Exception) -> JSONResponse:
    """Return a safe generic error response for unexpected failures."""
    logger.exception("Unhandled API error: %s", str(exc))
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=ErrorResponse(
            detail="Internal server error.",
            error_type="internal_server_error",
        ).model_dump(),
    )


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["health"],
    summary="Health check",
    description="Checks whether the model, preprocessing pipeline, and explainability layer are ready.",
)
async def health() -> HealthResponse:
    """Deployment-ready health endpoint for load balancers and container probes."""
    settings = get_settings()
    artifacts_ready = getattr(app.state, "ready", False)
    artifacts = getattr(app.state, "artifacts", None)

    return HealthResponse(
        status="ok" if artifacts_ready else "degraded",
        model_loaded=artifacts_ready and artifacts is not None and artifacts.model is not None,
        preprocessor_loaded=artifacts_ready and artifacts is not None and artifacts.preprocessor is not None,
        explainability_loaded=bool(artifacts and artifacts.explainer_service is not None),
        tracking_uri=settings.mlflow_tracking_uri,
        experiment_name=settings.mlflow_experiment_name,
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["inference"],
    summary="Predict churn for a single customer",
    description="Returns churn probability, class, segment, and top risk drivers when explainability is available.",
    response_description="A single prediction with business-friendly explanation.",
)
async def predict(request: PredictRequest) -> PredictionResponse:
async def predict(request: PredictRequest) -> PredictionResponse:
    """Score a single customer record with optimized threadpool execution."""
    predictions = await score_records([request.model_dump()])
    prediction = predictions[0]
    return PredictionResponse(
        customer_id=prediction["customer_id"],
        churn_probability=prediction["churn_probability"],
        predicted_class=prediction["predicted_class"],
        customer_segment=prediction["customer_segment"],
        top_risk_drivers=prediction["top_risk_drivers"],
    )


@app.post(
    "/batch-predict",
    response_model=BatchPredictionResponse,
    tags=["inference"],
    summary="Predict churn for a batch of customers",
    description="Scores a list of customer records in one request for efficient batch inference.",
    response_description="Batch predictions with optional risk drivers per customer.",
)
async def batch_predict(request: BatchPredictRequest) -> BatchPredictionResponse:
    """Score multiple customers asynchronously."""
    predictions = await score_records([record.model_dump() for record in request.records])
    return BatchPredictionResponse(
        predictions=[PredictionResponse(**prediction) for prediction in predictions],
        total_records=len(predictions),
        model_loaded=getattr(app.state, "ready", False),
        explainability_enabled=bool(getattr(app.state, "artifacts", None) and getattr(app.state.artifacts, "explainer_service", None)),
    )
