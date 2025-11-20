"""
Generate explainability examples using SHAP and token analysis.
"""
import sys
sys.path.append('.')

from api.predictor import HybridPredictor
import json
import numpy as np


def generate_explainability_examples():
    """Generate explainability examples for sample transactions."""
    print("=" * 60)
    print("Generating Explainability Examples")
    print("=" * 60)
    
    # Sample transactions
    samples = [
        "UPI-PAYTM-FOODPANDA 12-11-24 340 INR",
        "AMAZON SHOPPING 15-11-2024 RS.2499",
        "UBER RIDE 18NOV24 250",
        "BIGBASKET GROCERY ORDER 20-11 1200 INR",
        "HP PETROL PUMP FUEL 22/11/24 3500",
        "NETFLIX SUBSCRIPTION 01-11-2024 649",
        "SWIGGY FOOD DELIVERY 25-11-24 450",
        "FLIPKART ELECTRONICS 28-11 15000 INR"
    ]
    
    # Initialize predictor
    print("\nInitializing predictor...")
    predictor = HybridPredictor()
    
    # Generate explanations
    examples = []
    
    print("\nGenerating explanations...\n")
    for i, transaction in enumerate(samples, 1):
        print(f"{i}. Transaction: {transaction}")
        
        result = predictor.predict(transaction)
        
        print(f"   Category: {result['category']}")
        print(f"   Confidence: {result['confidence']:.2%}")
        
        exp = result['explainability']
        print(f"   Rule Match: {exp['rule_match']}")
        print(f"   Top Tokens: {', '.join(exp['top_tokens'])}")
        print(f"   Layer Scores:")
        print(f"     - Rule: {exp['rule_confidence']:.3f}")
        print(f"     - Classifier: {exp['classifier_confidence']:.3f}")
        print(f"     - Similarity: {exp['similarity_score']:.3f}")
        print(f"   Summary: {exp['shap_summary']}")
        print()
        
        examples.append({
            'transaction': transaction,
            'prediction': result['category'],
            'confidence': float(result['confidence']),
            'explainability': {
                'rule_match': exp['rule_match'],
                'top_tokens': exp['top_tokens'],
                'rule_confidence': float(exp['rule_confidence']),
                'classifier_confidence': float(exp['classifier_confidence']),
                'similarity_score': float(exp['similarity_score']),
                'shap_summary': exp['shap_summary']
            },
            'similar_examples': [
                {
                    'raw_text': ex['raw_text'],
                    'category': ex['category'],
                    'similarity': float(ex['similarity'])
                }
                for ex in result['similar_examples']
            ]
        })
    
    # Save examples
    with open("explainability/examples.json", "w") as f:
        json.dump(examples, f, indent=2)
    
    print("=" * 60)
    print("Explainability examples saved to explainability/examples.json")
    print("=" * 60)
    
    # Generate summary report
    print("\nSummary Statistics:")
    print(f"  Total examples: {len(examples)}")
    print(f"  Avg confidence: {np.mean([e['confidence'] for e in examples]):.2%}")
    
    rule_matches = sum(1 for e in examples if e['explainability']['rule_match'])
    print(f"  Rule matches: {rule_matches}/{len(examples)}")
    
    high_conf = sum(1 for e in examples if e['confidence'] > 0.8)
    print(f"  High confidence (>80%): {high_conf}/{len(examples)}")


if __name__ == "__main__":
    generate_explainability_examples()
