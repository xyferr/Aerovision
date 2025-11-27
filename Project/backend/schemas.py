"""
Pydantic Schemas for AeroVision API
"""

from pydantic import BaseModel, Field
from typing import Dict, List, Optional


class ClassificationResponse(BaseModel):
    """Response schema for classification endpoint"""
    
    predicted_class: str = Field(
        ..., 
        description="Predicted object class (Drone, Bird, Aircraft, Ground Vehicle)"
    )
    confidence: float = Field(
        ..., 
        ge=0, 
        le=1, 
        description="Classification confidence score"
    )
    is_jammed: bool = Field(
        ..., 
        description="Whether jamming was detected"
    )
    jamming_probability: float = Field(
        ..., 
        ge=0, 
        le=1, 
        description="Probability of signal jamming"
    )
    probabilities: Dict[str, float] = Field(
        ..., 
        description="Probability distribution over all classes"
    )
    attention_weights: Optional[List[float]] = Field(
        None, 
        description="Temporal attention weights for each frame"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "predicted_class": "Drone",
                "confidence": 0.87,
                "is_jammed": False,
                "jamming_probability": 0.12,
                "probabilities": {
                    "drone": 0.87,
                    "bird": 0.08,
                    "aircraft": 0.03,
                    "vehicle": 0.02
                },
                "attention_weights": [0.15, 0.22, 0.45, 0.78, 0.92, 0.85, 0.62]
            }
        }


class HealthResponse(BaseModel):
    """Response schema for health check endpoint"""
    
    status: str = Field(..., description="Service health status")
    model_loaded: bool = Field(..., description="Whether the ML model is loaded")
    version: str = Field(..., description="API version")


class BatchClassificationResult(BaseModel):
    """Schema for individual result in batch classification"""
    
    filename: str
    result: ClassificationResponse


class BatchClassificationResponse(BaseModel):
    """Response schema for batch classification endpoint"""
    
    batch_results: List[BatchClassificationResult]


class ClassInfo(BaseModel):
    """Schema for class information"""
    
    id: int
    name: str
    description: str


class ModelInfo(BaseModel):
    """Schema for model information"""
    
    model_name: str
    architecture: str
    input_format: str
    num_classes: int
    features: Dict[str, bool]
    supported_formats: Dict[str, List[str]]
