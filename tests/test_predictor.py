"""
Unit tests for the hybrid predictor.
"""
import pytest
import sys
sys.path.append('.')

from api.predictor import HybridPredictor
import numpy as np


@pytest.fixture
def predictor():
    """Create predictor instance."""
    return HybridPredictor()


def test_rule_matching(predictor):
    """Test rule-based matching."""
    # Test with clear keyword match
    category, conf, keywords = predictor._rule_match("SWIGGY FOOD ORDER 340 INR")
    assert category == "Food & Dining"
    assert conf > 0.0
    assert len(keywords) > 0
    
    # Test with no match
    category, conf, keywords = predictor._rule_match("RANDOM TEXT 123")
    assert category is None or conf < 0.85


def test_embedding_generation(predictor):
    """Test embedding generation."""
    text = "UPI-PAYTM-FOODPANDA 12-11-24 340 INR"
    embedding = predictor._get_embedding(text)
    
    assert isinstance(embedding, np.ndarray)
    assert len(embedding) > 0
    
    # Test caching
    embedding2 = predictor._get_embedding(text)
    assert np.array_equal(embedding, embedding2)


def test_classifier_prediction(predictor):
    """Test classifier prediction."""
    text = "AMAZON SHOPPING ORDER"
    embedding = predictor._get_embedding(text)
    category, confidence = predictor._classifier_predict(embedding)
    
    assert isinstance(category, str)
    assert 0.0 <= confidence <= 1.0


def test_similarity_scores(predictor):
    """Test similarity scoring."""
    text = "SWIGGY FOOD DELIVERY"
    embedding = predictor._get_embedding(text)
    similarities = predictor._similarity_scores(embedding)
    
    assert isinstance(similarities, dict)
    assert len(similarities) > 0
    assert all(0.0 <= score <= 1.0 for score in similarities.values())


def test_full_prediction(predictor):
    """Test complete prediction pipeline."""
    test_cases = [
        ("UPI-PAYTM-FOODPANDA 12-11-24 340 INR", "Food & Dining"),
        ("AMAZON SHOPPING 15-11-2024 RS.2499", "Shopping"),
        ("UBER RIDE 18NOV24 250", "Transportation"),
        ("BIGBASKET GROCERY ORDER 20-11 1200 INR", "Groceries"),
    ]
    
    for text, expected_category in test_cases:
        result = predictor.predict(text)
        
        # Check structure
        assert 'category' in result
        assert 'confidence' in result
        assert 'explainability' in result
        assert 'similar_examples' in result
        
        # Check types
        assert isinstance(result['category'], str)
        assert isinstance(result['confidence'], float)
        assert 0.0 <= result['confidence'] <= 1.0
        
        # Check explainability
        exp = result['explainability']
        assert 'rule_match' in exp
        assert 'top_tokens' in exp
        assert 'shap_summary' in exp
        
        print(f"✓ {text[:40]:40s} -> {result['category']:20s} ({result['confidence']:.2%})")


def test_batch_prediction(predictor):
    """Test batch prediction."""
    texts = [
        "SWIGGY ORDER 340",
        "AMAZON PURCHASE 2499",
        "UBER RIDE 250"
    ]
    
    results = predictor.predict_batch(texts)
    
    assert len(results) == len(texts)
    assert all('category' in r for r in results)
    assert all('confidence' in r for r in results)


def test_similar_examples(predictor):
    """Test similar examples retrieval."""
    text = "SWIGGY FOOD ORDER"
    embedding = predictor._get_embedding(text)
    
    similar = predictor._find_similar_examples(embedding, "Food & Dining", top_k=3)
    
    assert isinstance(similar, list)
    assert len(similar) <= 3
    
    if similar:
        assert all('raw_text' in ex for ex in similar)
        assert all('category' in ex for ex in similar)
        assert all('similarity' in ex for ex in similar)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
