"""
FastAPI application for transaction categorization.
"""
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import json
from typing import List
import io
from pathlib import Path
import subprocess
import sys

from api.models import (
    PredictionRequest, PredictionResponse,
    BulkPredictionResponse, BulkPredictionSummary,
    FeedbackRequest, FeedbackResponse,
    TaxonomyResponse, TaxonomyCategory,
    RetrainRequest, RetrainResponse,
    MetricsResponse, Explainability, SimilarExample
)
from api.predictor import HybridPredictor
import yaml


# Initialize FastAPI app
app = FastAPI(
    title="Hybrid AI Transaction Categorization",
    description="AI-powered transaction categorization using rules, embeddings, and ML",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize predictor (lazy loading)
predictor = None
feedback_store = []


def get_predictor():
    """Get or initialize predictor."""
    global predictor
    if predictor is None:
        predictor = HybridPredictor()
    return predictor


@app.on_event("startup")
async def startup_event():
    """Initialize predictor on startup."""
    print("Initializing predictor...")
    get_predictor()
    print("Predictor ready!")


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Hybrid AI Transaction Categorization API",
        "version": "1.0.0",
        "endpoints": {
            "predict": "/predict",
            "bulk_predict": "/bulk_predict",
            "feedback": "/feedback",
            "taxonomy": "/taxonomy",
            "retrain": "/retrain",
            "metrics": "/metrics"
        }
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Predict category for a single transaction.
    """
    try:
        pred = get_predictor()
        result = pred.predict(request.raw_text)
        
        # Convert to response model
        return PredictionResponse(
            category=result['category'],
            confidence=result['confidence'],
            explainability=Explainability(**result['explainability']),
            similar_examples=[
                SimilarExample(**ex) for ex in result['similar_examples']
            ]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/bulk_predict")
async def bulk_predict(file: UploadFile = File(...)):
    """
    Predict categories for multiple transactions from CSV file.
    Expected CSV format: column 'raw_text' with transaction strings.
    """
    try:
        # Read CSV
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode('utf-8')))
        
        if 'raw_text' not in df.columns:
            raise HTTPException(
                status_code=400,
                detail="CSV must contain 'raw_text' column"
            )
        
        # Predict
        pred = get_predictor()
        results = pred.predict_batch(df['raw_text'].tolist())
        
        # Build response
        predictions = []
        categories = []
        confidences = []
        
        for result in results:
            predictions.append(PredictionResponse(
                category=result['category'],
                confidence=result['confidence'],
                explainability=Explainability(**result['explainability']),
                similar_examples=[
                    SimilarExample(**ex) for ex in result['similar_examples']
                ]
            ))
            categories.append(result['category'])
            confidences.append(result['confidence'])
        
        # Build summary
        category_counts = pd.Series(categories).value_counts().to_dict()
        avg_confidence = sum(confidences) / len(confidences)
        low_confidence_count = sum(1 for c in confidences if c < 0.7)
        
        summary = BulkPredictionSummary(
            total=len(predictions),
            by_category=category_counts,
            avg_confidence=avg_confidence,
            low_confidence_count=low_confidence_count
        )
        
        return BulkPredictionResponse(
            predictions=predictions,
            summary=summary
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/feedback", response_model=FeedbackResponse)
async def submit_feedback(request: FeedbackRequest):
    """
    Submit feedback for a prediction correction.
    """
    try:
        # Store feedback
        feedback_entry = {
            "transaction_id": request.transaction_id,
            "raw_text": request.raw_text,
            "predicted_category": request.predicted_category,
            "correct_category": request.correct_category,
            "reason": request.reason
        }
        feedback_store.append(feedback_entry)
        
        # Save to file
        feedback_file = Path("data/feedback.json")
        if feedback_file.exists():
            with open(feedback_file, "r") as f:
                all_feedback = json.load(f)
        else:
            all_feedback = []
        
        all_feedback.append(feedback_entry)
        
        with open(feedback_file, "w") as f:
            json.dump(all_feedback, f, indent=2)
        
        return FeedbackResponse(
            success=True,
            message="Feedback recorded successfully",
            feedback_id=len(all_feedback)
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/taxonomy", response_model=TaxonomyResponse)
async def get_taxonomy():
    """
    Get current taxonomy configuration.
    """
    try:
        with open("configs/taxonomy.yaml", "r") as f:
            taxonomy = yaml.safe_load(f)
        
        categories = [
            TaxonomyCategory(**cat) for cat in taxonomy['categories']
        ]
        
        return TaxonomyResponse(
            categories=categories,
            rule_config=taxonomy.get('rule_config', {}),
            fusion_weights=taxonomy.get('fusion_weights', {})
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/retrain", response_model=RetrainResponse)
async def retrain_model(request: RetrainRequest = RetrainRequest()):
    """
    Retrain the model with feedback data.
    """
    try:
        # Incorporate feedback if requested
        if request.include_feedback:
            feedback_file = Path("data/feedback.json")
            if feedback_file.exists():
                with open(feedback_file, "r") as f:
                    feedback_data = json.load(f)
                
                # Append to training data
                train_df = pd.read_csv("data/train.csv")
                feedback_df = pd.DataFrame([
                    {
                        "raw_text": fb["raw_text"],
                        "category": fb["correct_category"]
                    }
                    for fb in feedback_data
                ])
                
                train_df = pd.concat([train_df, feedback_df], ignore_index=True)
                train_df.to_csv("data/train.csv", index=False)
        
        # Run training script
        result = subprocess.run(
            [sys.executable, "model/train.py"],
            capture_output=True,
            text=True
        )
        
        if result.returncode != 0:
            raise Exception(f"Training failed: {result.stderr}")
        
        # Reload predictor
        global predictor
        predictor = None
        get_predictor()
        
        # Load new metrics
        with open("model/metrics.json", "r") as f:
            metrics = json.load(f)
        
        return RetrainResponse(
            success=True,
            message="Model retrained successfully",
            new_metrics=metrics
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics", response_model=MetricsResponse)
async def get_metrics():
    """
    Get current model metrics.
    """
    try:
        with open("model/metrics.json", "r") as f:
            metrics = json.load(f)
        
        return MetricsResponse(**metrics)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
