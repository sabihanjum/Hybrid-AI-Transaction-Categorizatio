"""
Train the hybrid transaction categorization model.
Combines rule-based matching, sentence embeddings, and ML classifier.
"""
import pickle
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, f1_score
from sentence_transformers import SentenceTransformer
import yaml
from pathlib import Path


def load_taxonomy():
    """Load taxonomy configuration."""
    with open("configs/taxonomy.yaml", "r") as f:
        return yaml.safe_load(f)


def load_data():
    """Load training and test data."""
    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    return train_df, test_df


def compute_embeddings(texts, model):
    """Compute sentence embeddings for texts."""
    print(f"Computing embeddings for {len(texts)} texts...")
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=32)
    return embeddings


def compute_category_centroids(embeddings, labels, label_encoder):
    """Compute centroid embeddings for each category."""
    centroids = {}
    unique_labels = np.unique(labels)
    
    for label in unique_labels:
        mask = labels == label
        category_embeddings = embeddings[mask]
        centroid = np.mean(category_embeddings, axis=0)
        category_name = label_encoder.inverse_transform([label])[0]
        centroids[category_name] = centroid
    
    return centroids


def train_model():
    """Train the complete hybrid model."""
    print("=" * 60)
    print("Training Hybrid Transaction Categorization Model")
    print("=" * 60)
    
    # Load data
    print("\n1. Loading data...")
    train_df, test_df = load_data()
    print(f"   Train samples: {len(train_df)}")
    print(f"   Test samples: {len(test_df)}")
    
    # Load taxonomy
    print("\n2. Loading taxonomy...")
    taxonomy = load_taxonomy()
    categories = [cat['name'] for cat in taxonomy['categories']]
    print(f"   Categories: {len(categories)}")
    
    # Initialize sentence transformer
    print("\n3. Loading sentence transformer model...")
    embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    print(f"   Model loaded: all-MiniLM-L6-v2")
    
    # Encode labels
    print("\n4. Encoding labels...")
    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(train_df['category'])
    y_test = label_encoder.transform(test_df['category'])
    
    # Compute embeddings
    print("\n5. Computing embeddings...")
    X_train = compute_embeddings(train_df['raw_text'].tolist(), embedding_model)
    X_test = compute_embeddings(test_df['raw_text'].tolist(), embedding_model)
    
    # Compute category centroids
    print("\n6. Computing category centroids...")
    centroids = compute_category_centroids(X_train, y_train, label_encoder)
    
    # Train classifier
    print("\n7. Training Logistic Regression classifier...")
    classifier = LogisticRegression(
        max_iter=1000,
        multi_class='multinomial',
        solver='lbfgs',
        random_state=42,
        class_weight='balanced'
    )
    classifier.fit(X_train, y_train)
    
    # Evaluate
    print("\n8. Evaluating model...")
    y_pred = classifier.predict(X_test)
    
    # Calculate metrics
    macro_f1 = f1_score(y_test, y_pred, average='macro')
    weighted_f1 = f1_score(y_test, y_pred, average='weighted')
    
    print(f"\n   Macro F1 Score: {macro_f1:.4f}")
    print(f"   Weighted F1 Score: {weighted_f1:.4f}")
    
    # Detailed classification report
    print("\n9. Classification Report:")
    print(classification_report(
        y_test, y_pred,
        target_names=label_encoder.classes_,
        digits=4
    ))
    
    # Save model artifacts
    print("\n10. Saving model artifacts...")
    Path("model").mkdir(exist_ok=True)
    
    # Save classifier
    with open("model/model.pkl", "wb") as f:
        pickle.dump(classifier, f)
    print("    ✓ model.pkl")
    
    # Save label encoder
    with open("model/label_encoder.pkl", "wb") as f:
        pickle.dump(label_encoder, f)
    print("    ✓ label_encoder.pkl")
    
    # Save centroids
    with open("model/centroids.pkl", "wb") as f:
        pickle.dump(centroids, f)
    print("    ✓ centroids.pkl")
    
    # Save embedding model name (for loading later)
    model_config = {
        "embedding_model": "all-MiniLM-L6-v2",
        "embedding_dim": X_train.shape[1]
    }
    with open("model/model_config.json", "w") as f:
        json.dump(model_config, f, indent=2)
    print("    ✓ model_config.json")
    
    # Save metrics
    metrics = {
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "train_samples": len(train_df),
        "test_samples": len(test_df),
        "num_categories": len(categories)
    }
    with open("model/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("    ✓ metrics.json")
    
    print("\n" + "=" * 60)
    print("Training complete!")
    print("=" * 60)
    
    return metrics


if __name__ == "__main__":
    train_model()
