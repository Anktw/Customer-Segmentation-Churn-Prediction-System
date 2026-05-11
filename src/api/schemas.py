"""
Module: src.api.schemas
Description: Pydantic request and response schemas for the churn prediction API.
Author: Ankit Tiwari
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class CustomerRecord(BaseModel):
    """Single customer feature payload for churn prediction."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={
        "example": {
            "customerID": "7590-VHVEG",
            "gender": "Female",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "No",
            "tenure": 1,
            "PhoneService": "No",
            "MultipleLines": "No phone service",
            "InternetService": "DSL",
            "OnlineSecurity": "No",
            "OnlineBackup": "Yes",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 29.85,
            "TotalCharges": "29.85",
        }
    })

    customerID: Optional[str] = None
    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: float = Field(ge=0)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: str


class BatchPredictRequest(BaseModel):
    """Batch prediction request payload."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={
        "example": {
            "records": [
                {
                    "customerID": "7590-VHVEG",
                    "gender": "Female",
                    "SeniorCitizen": 0,
                    "Partner": "Yes",
                    "Dependents": "No",
                    "tenure": 1,
                    "PhoneService": "No",
                    "MultipleLines": "No phone service",
                    "InternetService": "DSL",
                    "OnlineSecurity": "No",
                    "OnlineBackup": "Yes",
                    "DeviceProtection": "No",
                    "TechSupport": "No",
                    "StreamingTV": "No",
                    "StreamingMovies": "No",
                    "Contract": "Month-to-month",
                    "PaperlessBilling": "Yes",
                    "PaymentMethod": "Electronic check",
                    "MonthlyCharges": 29.85,
                    "TotalCharges": "29.85",
                }
            ]
        }
    })

    records: List[CustomerRecord] = Field(min_length=1)


class PredictRequest(CustomerRecord):
    """Single prediction request payload."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={
        "example": {
            "customerID": "7590-VHVEG",
            "gender": "Female",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "No",
            "tenure": 1,
            "PhoneService": "No",
            "MultipleLines": "No phone service",
            "InternetService": "DSL",
            "OnlineSecurity": "No",
            "OnlineBackup": "Yes",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 29.85,
            "TotalCharges": "29.85",
        }
    })


class RiskDriver(BaseModel):
    """Top feature contribution returned by the API."""

    feature: str
    shap_value: float


class PredictionResponse(BaseModel):
    """Single prediction response payload."""

    model_config = ConfigDict(json_schema_extra={
        "example": {
            "customer_id": "7590-VHVEG",
            "churn_probability": 0.83,
            "predicted_class": 1,
            "customer_segment": "High-Value At-Risk",
            "top_risk_drivers": [
                {"feature": "Contract_Month-to-month", "shap_value": 0.41},
                {"feature": "tenure", "shap_value": 0.28},
                {"feature": "MonthlyCharges", "shap_value": 0.17},
            ],
        }
    })

    customer_id: Optional[str]
    churn_probability: float
    predicted_class: int
    customer_segment: str
    top_risk_drivers: List[RiskDriver] = Field(default_factory=list)


class BatchPredictionResponse(BaseModel):
    """Batch prediction response payload."""

    predictions: List[PredictionResponse]
    total_records: int
    model_loaded: bool
    explainability_enabled: bool


class HealthResponse(BaseModel):
    """Health check response payload."""

    status: str
    model_loaded: bool
    preprocessor_loaded: bool
    explainability_loaded: bool
    tracking_uri: str
    experiment_name: str


class ErrorResponse(BaseModel):
    """Standard API error payload."""

    detail: str
    error_type: str
    extra: Dict[str, Any] = Field(default_factory=dict)
