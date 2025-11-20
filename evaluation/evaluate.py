"""
Evaluation script for the hybrid transaction categorization model.
Computes metrics and generates visualizations.
"""
import pickle
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, precision_score, recall_score
)
from pathlib import Path
import sys
sys.path.append('.')

from api.predictor import HybridPredictor


def evaluate_model():
    """Run complete evaluation."""
    print("=" * 60)
    print("Evaluating Hybrid Transaction Categorization Model")
    print("=" * 60)
    
    # Load test data
    print("\n1. Loading test data...")
    test_df = pd.read_csv("data/test.csv")
    print(f"   Test samples: {len(test_df)}")
    
    # Initialize predictor
    print("\n2. Initializing predictor...")
    predictor = HybridPredictor()
    
    # Make predictions
    print("\n3. Making predictions...")
    predictions = []
    confidences = []
    
    for idx, row in test_df.iterrows():
        if idx % 100 == 0:
            print(f"   Progress: {idx}/{len(test_df)}")
        
        result = predictor.predict(row['raw_text'])
        predictions.append(result['category'])
        confidences.append(result['confidence'])
    
    # True labels
    y_true = test_df['category'].tolist()
    y_pred = predictions
    
    # Calculate metrics
    print("\n4. Computing metrics...")
    
    # Overall metrics
    macro_f1 = f1_score(y_true, y_pred, average='macro')
    weighted_f1 = f1_score(y_true, y_pred, average='weighted')
    macro_precision = precision_score(y_true, y_pred, average='macro')
    macro_recall = recall_score(y_true, y_pred, average='macro')
    
    print(f"\n   Macro F1 Score:      {macro_f1:.4f}")
    print(f"   Weighted F1 Score:   {weighted_f1:.4f}")
    print(f"   Macro Precision:     {macro_precision:.4f}")
    print(f"   Macro Recall:        {macro_recall:.4f}")
    print(f"   Avg Confidence:      {np.mean(confidences):.4f}")
    
    # Per-class metrics
    print("\n5. Per-class metrics:")
    report = classification_report(
        y_true, y_pred,
        output_dict=True,
        zero_division=0
    )
    
    per_class_df = pd.DataFrame(report).transpose()
    print(per_class_df.to_string())
    
    # Confusion matrix
    print("\n6. Generating confusion matrix...")
    cm = confusion_matrix(y_true, y_pred)
    categories = sorted(test_df['category'].unique())
    
    # Plot confusion matrix
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=categories,
        yticklabels=categories
    )
    plt.title('Confusion Matrix - Transaction Categorization')
    plt.ylabel('True Category')
    plt.xlabel('Predicted Category')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    Path("evaluation").mkdir(exist_ok=True)
    plt.savefig("evaluation/confusion_matrix.png", dpi=300, bbox_inches='tight')
    print("   ✓ Saved confusion_matrix.png")
    
    # Plot per-class F1 scores
    print("\n7. Generating per-class F1 plot...")
    per_class_f1 = {cat: report[cat]['f1-score'] for cat in categories}
    
    plt.figure(figsize=(12, 6))
    plt.bar(per_class_f1.keys(), per_class_f1.values(), color='steelblue')
    plt.axhline(y=macro_f1, color='r', linestyle='--', label=f'Macro F1: {macro_f1:.3f}')
    plt.title('Per-Category F1 Scores')
    plt.xlabel('Category')
    plt.ylabel('F1 Score')
    plt.xticks(rotation=45, ha='right')
    plt.ylim(0, 1.0)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig("evaluation/per_class_f1.png", dpi=300, bbox_inches='tight')
    print("   ✓ Saved per_class_f1.png")
    
    # Confidence distribution
    print("\n8. Generating confidence distribution plot...")
    plt.figure(figsize=(10, 6))
    plt.hist(confidences, bins=50, color='steelblue', edgecolor='black', alpha=0.7)
    plt.axvline(x=np.mean(confidences), color='r', linestyle='--',
                label=f'Mean: {np.mean(confidences):.3f}')
    plt.title('Prediction Confidence Distribution')
    plt.xlabel('Confidence Score')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig("evaluation/confidence_distribution.png", dpi=300, bbox_inches='tight')
    print("   ✓ Saved confidence_distribution.png")
    
    # Error analysis
    print("\n9. Error analysis...")
    errors = []
    for i, (true, pred) in enumerate(zip(y_true, y_pred)):
        if true != pred:
            errors.append({
                'raw_text': test_df.iloc[i]['raw_text'],
                'true_category': true,
                'predicted_category': pred,
                'confidence': confidences[i]
            })
    
    error_df = pd.DataFrame(errors)
    if len(error_df) > 0:
        error_df.to_csv("evaluation/errors.csv", index=False)
        print(f"   ✓ Found {len(errors)} errors ({len(errors)/len(test_df)*100:.2f}%)")
        print(f"   ✓ Saved errors.csv")
        
        # Show top errors
        print("\n   Top 5 errors (lowest confidence):")
        top_errors = error_df.nsmallest(5, 'confidence')
        for _, row in top_errors.iterrows():
            print(f"     {row['raw_text'][:50]:50s} | True: {row['true_category']:20s} | "
                  f"Pred: {row['predicted_category']:20s} | Conf: {row['confidence']:.3f}")
    
    # Save detailed metrics
    print("\n10. Saving detailed metrics...")
    detailed_metrics = {
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "avg_confidence": float(np.mean(confidences)),
        "test_samples": len(test_df),
        "error_count": len(errors),
        "error_rate": float(len(errors) / len(test_df)),
        "per_category": {
            cat: {
                "precision": float(report[cat]['precision']),
                "recall": float(report[cat]['recall']),
                "f1-score": float(report[cat]['f1-score']),
                "support": int(report[cat]['support'])
            }
            for cat in categories
        }
    }
    
    with open("evaluation/detailed_metrics.json", "w") as f:
        json.dump(detailed_metrics, f, indent=2)
    print("   ✓ Saved detailed_metrics.json")
    
    print("\n" + "=" * 60)
    print("Evaluation complete!")
    print("=" * 60)
    
    return detailed_metrics


if __name__ == "__main__":
    evaluate_model()
