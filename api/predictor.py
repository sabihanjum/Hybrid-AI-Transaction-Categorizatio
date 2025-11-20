"""
Hybrid prediction engine combining rules, embeddings, and ML classifier.
"""
import pickle
import json
import numpy as np
import yaml
import re
from typing import Dict, List, Tuple, Optional
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd


class HybridPredictor:
    """Hybrid transaction categorization predictor."""
    
    def __init__(
        self,
        model_path: str = "model/model.pkl",
        label_encoder_path: str = "model/label_encoder.pkl",
        centroids_path: str = "model/centroids.pkl",
        taxonomy_path: str = "configs/taxonomy.yaml",
        train_data_path: str = "data/train.csv"
    ):
        """Initialize the hybrid predictor."""
        # Load model artifacts
        with open(model_path, "rb") as f:
            self.classifier = pickle.load(f)
        
        with open(label_encoder_path, "rb") as f:
            self.label_encoder = pickle.load(f)
        
        with open(centroids_path, "rb") as f:
            self.centroids = pickle.load(f)
        
        # Load taxonomy
        with open(taxonomy_path, "r") as f:
            self.taxonomy = yaml.safe_load(f)
        
        # Load embedding model
        with open("model/model_config.json", "r") as f:
            config = json.load(f)
        self.embedding_model = SentenceTransformer(config["embedding_model"])
        
        # Load training data for similar examples
        self.train_df = pd.read_csv(train_data_path)
        self.train_embeddings = None  # Lazy load
        
        # Build keyword index
        self._build_keyword_index()
        
        # Cache for embeddings
        self.embedding_cache = {}
    
    def _build_keyword_index(self):
        """Build keyword index for rule-based matching."""
        self.keyword_index = {}
        for category in self.taxonomy['categories']:
            cat_name = category['name']
            for keyword in category['keywords']:
                keyword_lower = keyword.lower()
                if keyword_lower not in self.keyword_index:
                    self.keyword_index[keyword_lower] = []
                self.keyword_index[keyword_lower].append({
                    'category': cat_name,
                    'weight': category['weight']
                })
    
    def _rule_match(self, text: str) -> Tuple[Optional[str], float, List[str]]:
        """
        Apply rule-based matching.
        Returns: (category, confidence, matched_keywords)
        """
        text_lower = text.lower()
        matches = {}
        matched_keywords = []
        
        for keyword, categories in self.keyword_index.items():
            if keyword in text_lower:
                matched_keywords.append(keyword)
                for cat_info in categories:
                    cat_name = cat_info['category']
                    weight = cat_info['weight']
                    if cat_name not in matches:
                        matches[cat_name] = 0
                    matches[cat_name] += weight
        
        if not matches:
            return None, 0.0, []
        
        # Get best match
        best_category = max(matches, key=matches.get)
        max_score = matches[best_category]
        
        # Normalize confidence
        confidence = min(max_score / 3.0, 1.0)  # Scale to 0-1
        
        rule_config = self.taxonomy.get('rule_config', {})
        min_confidence = rule_config.get('min_confidence', 0.85)
        
        if confidence >= min_confidence:
            return best_category, confidence, matched_keywords
        
        return None, confidence, matched_keywords
    
    def _get_embedding(self, text: str) -> np.ndarray:
        """Get embedding for text (with caching)."""
        if text in self.embedding_cache:
            return self.embedding_cache[text]
        
        embedding = self.embedding_model.encode([text])[0]
        self.embedding_cache[text] = embedding
        return embedding
    
    def _classifier_predict(self, embedding: np.ndarray) -> Tuple[str, float]:
        """
        Get classifier prediction.
        Returns: (category, confidence)
        """
        proba = self.classifier.predict_proba([embedding])[0]
        pred_idx = np.argmax(proba)
        category = self.label_encoder.inverse_transform([pred_idx])[0]
        confidence = float(proba[pred_idx])
        return category, confidence
    
    def _similarity_scores(self, embedding: np.ndarray) -> Dict[str, float]:
        """
        Compute similarity to category centroids.
        Returns: dict of category -> similarity score
        """
        similarities = {}
        for category, centroid in self.centroids.items():
            sim = cosine_similarity([embedding], [centroid])[0][0]
            similarities[category] = float(sim)
        return similarities
    
    def _fusion(
        self,
        rule_result: Tuple[Optional[str], float, List[str]],
        classifier_result: Tuple[str, float],
        similarity_scores: Dict[str, float]
    ) -> Tuple[str, float, Dict]:
        """
        Fuse predictions from all layers.
        Returns: (final_category, final_confidence, explainability_dict)
        """
        rule_category, rule_conf, matched_keywords = rule_result
        classifier_category, classifier_conf = classifier_result
        
        # Get fusion weights
        weights = self.taxonomy.get('fusion_weights', {
            'rule_score': 0.4,
            'classifier_score': 0.4,
            'similarity_score': 0.2
        })
        
        # Build score dict for all categories
        category_scores = {}
        
        # Add classifier scores
        for category in self.centroids.keys():
            category_scores[category] = 0.0
        
        # Rule contribution
        if rule_category:
            category_scores[rule_category] += weights['rule_score'] * rule_conf
        
        # Classifier contribution
        category_scores[classifier_category] += weights['classifier_score'] * classifier_conf
        
        # Similarity contribution
        for category, sim_score in similarity_scores.items():
            category_scores[category] += weights['similarity_score'] * sim_score
        
        # Get final prediction
        final_category = max(category_scores, key=category_scores.get)
        final_confidence = category_scores[final_category]
        
        # Normalize confidence to 0-1
        final_confidence = min(final_confidence, 1.0)
        
        # Build explainability
        explainability = {
            'rule_match': matched_keywords[0] if matched_keywords else None,
            'top_tokens': matched_keywords[:3] if matched_keywords else [],
            'rule_confidence': rule_conf,
            'classifier_confidence': classifier_conf,
            'similarity_score': similarity_scores.get(final_category, 0.0)
        }
        
        return final_category, final_confidence, explainability
    
    def _find_similar_examples(
        self,
        embedding: np.ndarray,
        category: str,
        top_k: int = 3
    ) -> List[Dict]:
        """Find similar examples from training data."""
        # Lazy load train embeddings
        if self.train_embeddings is None:
            print("Computing training embeddings for similarity search...")
            self.train_embeddings = self.embedding_model.encode(
                self.train_df['raw_text'].tolist(),
                show_progress_bar=False
            )
        
        # Filter by category
        category_mask = self.train_df['category'] == category
        category_indices = np.where(category_mask)[0]
        
        if len(category_indices) == 0:
            return []
        
        # Compute similarities
        category_embeddings = self.train_embeddings[category_indices]
        similarities = cosine_similarity([embedding], category_embeddings)[0]
        
        # Get top-k
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        similar_examples = []
        for idx in top_indices:
            train_idx = category_indices[idx]
            similar_examples.append({
                'id': int(train_idx),
                'raw_text': self.train_df.iloc[train_idx]['raw_text'],
                'category': category,
                'similarity': float(similarities[idx])
            })
        
        return similar_examples
    
    def predict(self, raw_text: str) -> Dict:
        """
        Predict category for a single transaction.
        Returns complete prediction with explainability.
        """
        # Layer 1: Rule matching
        rule_result = self._rule_match(raw_text)
        
        # Layer 2: Embedding
        embedding = self._get_embedding(raw_text)
        
        # Layer 3: Classifier
        classifier_result = self._classifier_predict(embedding)
        
        # Compute similarities
        similarity_scores = self._similarity_scores(embedding)
        
        # Fusion
        category, confidence, explainability = self._fusion(
            rule_result, classifier_result, similarity_scores
        )
        
        # Find similar examples
        similar_examples = self._find_similar_examples(embedding, category)
        
        # Build SHAP summary
        shap_summary = self._build_shap_summary(explainability)
        explainability['shap_summary'] = shap_summary
        
        return {
            'category': category,
            'confidence': float(confidence),
            'explainability': explainability,
            'similar_examples': similar_examples
        }
    
    def _build_shap_summary(self, explainability: Dict) -> str:
        """Build human-readable SHAP summary."""
        parts = []
        
        if explainability['rule_match']:
            parts.append(f"keyword match '{explainability['rule_match']}'")
        
        if explainability['classifier_confidence'] > 0.7:
            parts.append("strong ML classifier signal")
        
        if explainability['similarity_score'] > 0.7:
            parts.append("high embedding similarity")
        
        if not parts:
            parts.append("weak signals across all layers")
        
        return " + ".join(parts)
    
    def predict_batch(self, texts: List[str]) -> List[Dict]:
        """Predict categories for multiple transactions."""
        return [self.predict(text) for text in texts]
