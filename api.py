"""
FastAPI Web Service for Text Classification
===========================================

This module provides a REST API for the text classification model
using FastAPI framework.

Endpoints:
- GET /: Health check and API information
- POST /predict: Predict text category
- GET /categories: Get available categories
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, List
import pickle
import uvicorn
from main import TextClassifier

# Initialize FastAPI app
app = FastAPI(
    title="Text Classification API",
    description="API for classifying text into newsgroup categories",
    version="1.0.0"
)

# Global classifier instance
classifier = None

class TextInput(BaseModel):
    """Input model for text classification requests."""
    text: str
    
    class Config:
        schema_extra = {
            "example": {
                "text": "I'm having trouble with my graphics card. The display keeps flickering."
            }
        }

class PredictionResponse(BaseModel):
    """Response model for prediction results."""
    predicted_category: str
    confidence_scores: Dict[str, float]
    
    class Config:
        schema_extra = {
            "example": {
                "predicted_category": "comp.graphics",
                "confidence_scores": {
                    "comp.graphics": 0.85,
                    "sci.med": 0.08,
                    "alt.atheism": 0.03,
                    "soc.religion.christian": 0.02,
                    "talk.politics.guns": 0.02
                }
            }
        }

@app.on_event("startup")
async def startup_event():
    """Load the trained model on startup."""
    global classifier
    classifier = TextClassifier()
    
    # Try to load existing model
    if not classifier.load_model():
        print("No pre-trained model found. Please train the model first by running main.py")
        # For demo purposes, we'll train a model if none exists
        print("Training model for API demo...")
        train_data, test_data = classifier.load_data()
        classifier.train_models(train_data, test_data)
    
    print("Text Classification API is ready!")

@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Text Classification API",
        "description": "Classify text into newsgroup categories",
        "version": "1.0.0",
        "endpoints": {
            "predict": "/predict (POST) - Classify text",
            "categories": "/categories (GET) - Get available categories",
            "docs": "/docs - Interactive API documentation"
        }
    }

@app.get("/categories", response_model=List[str])
async def get_categories():
    """Get list of available categories."""
    if classifier is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    return classifier.categories

@app.post("/predict", response_model=PredictionResponse)
async def predict_text(input_data: TextInput):
    """
    Predict the category of input text.
    
    Args:
        input_data: TextInput object containing the text to classify
        
    Returns:
        PredictionResponse with predicted category and confidence scores
    """
    if classifier is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        predicted_category, confidence_scores = classifier.predict(input_data.text)
        
        return PredictionResponse(
            predicted_category=predicted_category,
            confidence_scores=confidence_scores
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": classifier is not None,
        "categories_count": len(classifier.categories) if classifier else 0
    }

def run_api():
    """Run the FastAPI server."""
    uvicorn.run(app, host="0.0.0.0", port=8000)

if __name__ == "__main__":
    run_api()
