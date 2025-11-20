"""
Pydantic models for API request/response validation.
"""
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any


class PredictionRequest(BaseModel):
    """Single transaction prediction request."""
    raw_text: str = Field(..., description="Raw transaction string")


class SimilarExample(BaseModel):
    """Similar transaction example."""
    id: int
    raw_text: str
    category: str
    similarity: float


class Explainability(BaseModel):
    """Explainability details for prediction."""
    rule_match: Optional[str] = None
    top_tokens: List[str] = []
    shap_summary: str = ""
    rule_confidence: float = 0.0
    classifier_confidence: float = 0.0
    similarity_score: float = 0.0


class PredictionResponse(BaseModel):
    """Single transaction prediction response."""
    category: str
    confidence: float
    explainability: Explainability
    similar_examples: List[SimilarExample] = []


class BulkPredictionRequest(BaseModel):
    """Bulk prediction request (JSON format)."""
    transactions: List[str]


class BulkPredictionSummary(BaseModel):
    """Summary statistics for bulk predictions."""
    total: int
    by_category: Dict[str, int]
    avg_confidence: float
    low_confidence_count: int


class BulkPredictionResponse(BaseModel):
    """Bulk prediction response."""
    predictions: List[PredictionResponse]
    summary: BulkPredictionSummary


class FeedbackRequest(BaseModel):
    """User feedback for correction."""
    transaction_id: str
    raw_text: str
    predicted_category: str
    correct_category: str
    reason: Optional[str] = None


class FeedbackResponse(BaseModel):
    """Feedback submission response."""
    success: bool
    message: str
    feedback_id: int


class TaxonomyCategory(BaseModel):
    """Taxonomy category definition."""
    name: str
    keywords: List[str]
    weight: float


class TaxonomyResponse(BaseModel):
    """Taxonomy configuration response."""
    categories: List[TaxonomyCategory]
    rule_config: Dict[str, Any]
    fusion_weights: Dict[str, float]


class RetrainRequest(BaseModel):
    """Model retraining request."""
    include_feedback: bool = True


class RetrainResponse(BaseModel):
    """Model retraining response."""
    success: bool
    message: str
    new_metrics: Dict[str, float]


class MetricsResponse(BaseModel):
    """Model metrics response."""
    macro_f1: float
    weighted_f1: float
    train_samples: int
    test_samples: int
    num_categories: int
    per_category: Optional[Dict[str, Dict[str, float]]] = None
