# Assumptions & Design Decisions

This document outlines key assumptions and design decisions made during implementation.

## Data Assumptions

### 1. Transaction Format
**Assumption:** Raw transaction strings contain:
- Merchant/vendor name (primary signal)
- Optional: payment method prefix (UPI, NEFT, etc.)
- Optional: transaction date
- Optional: amount with currency
- Noise: typos, abbreviations, mixed case, special characters

**Rationale:** Real-world transaction data is messy and inconsistent. The system must handle various formats.

### 2. Category Taxonomy
**Assumption:** 7 primary categories are sufficient for demonstration:
- Food & Dining
- Shopping
- Groceries
- Transportation
- Fuel
- Utilities
- Entertainment

**Rationale:** Covers most common personal finance categories. Easily extensible via taxonomy.yaml.

### 3. Dataset Size
**Assumption:** 5,000 synthetic samples provide sufficient training data.

**Rationale:** 
- ~700 samples per category
- Sufficient for logistic regression
- Fast training (<2 minutes on CPU)
- Demonstrates scalability

### 4. Indian Context
**Assumption:** Dataset includes Indian merchants and payment methods (UPI, Paytm, GPay, etc.).

**Rationale:** Specified in requirements. Also includes global merchants for generalization.

## Model Architecture Assumptions

### 1. Three-Layer Hybrid Approach
**Assumption:** Combining rules, embeddings, and ML provides better accuracy than any single method.

**Rationale:**
- **Rules:** High precision for known patterns
- **Embeddings:** Semantic understanding for variations
- **ML Classifier:** Learned patterns from data
- **Fusion:** Leverages strengths of each layer

### 2. Sentence Embeddings Model
**Assumption:** `all-MiniLM-L6-v2` is sufficient for transaction text.

**Rationale:**
- Lightweight (80MB)
- Fast inference (~10ms per text)
- Good semantic understanding
- No GPU required
- Widely used and tested

### 3. Logistic Regression Classifier
**Assumption:** Logistic Regression on embeddings achieves target F1 ≥ 0.90.

**Rationale:**
- Fast training and inference
- Interpretable coefficients
- Works well with high-quality embeddings
- No overfitting on small datasets
- Alternative: Linear SVM (similar performance)

### 4. Fusion Weights
**Assumption:** Default weights (0.4 rule, 0.4 classifier, 0.2 similarity) balance all layers.

**Rationale:**
- Rules and classifier are primary signals
- Similarity provides tie-breaking
- Configurable via taxonomy.yaml
- Can be tuned per deployment

## Performance Assumptions

### 1. CPU-Only Inference
**Assumption:** CPU inference is acceptable for demo/prototype.

**Rationale:**
- Sentence-transformers supports CPU
- ~50ms latency per prediction
- ~1000 transactions/sec in batch mode
- GPU would provide 5-10x speedup if needed

### 2. In-Memory Caching
**Assumption:** Embedding cache fits in memory.

**Rationale:**
- Typical deployment: <10K unique merchants
- Each embedding: 384 floats = 1.5KB
- Total cache: ~15MB
- For production: Redis/Memcached

### 3. SQLite for Feedback
**Assumption:** SQLite (or JSON) sufficient for feedback storage.

**Rationale:**
- Prototype/demo scale
- Simple deployment
- No external database required
- For production: PostgreSQL/MySQL

## Explainability Assumptions

### 1. Token-Level Explanation
**Assumption:** Showing matched keywords and top tokens is sufficient explainability.

**Rationale:**
- SHAP on embeddings is computationally expensive
- Token matching is intuitive for users
- Shows which words triggered the prediction
- Can add full SHAP if needed

### 2. Similar Examples
**Assumption:** Showing 3 similar training examples helps users understand predictions.

**Rationale:**
- Provides context for the prediction
- Helps identify edge cases
- Builds user trust
- Computationally cheap (cosine similarity)

## Scalability Assumptions

### 1. Horizontal Scaling
**Assumption:** Multiple API workers can handle production load.

**Rationale:**
- Stateless API design
- Model loaded per worker
- Load balancer distributes requests
- Each worker: ~500 req/sec

### 2. Model Update Frequency
**Assumption:** Model retraining is manual/scheduled, not real-time.

**Rationale:**
- Feedback accumulates over time
- Retraining takes 1-2 minutes
- Can schedule nightly retraining
- Real-time learning not required for this use case

## Security Assumptions

### 1. No Authentication
**Assumption:** Demo/prototype doesn't require authentication.

**Rationale:**
- Simplifies deployment
- For production: Add JWT/OAuth
- Retrain endpoint should be protected

### 2. No PII Handling
**Assumption:** Transaction strings don't contain sensitive PII.

**Rationale:**
- Only merchant names and amounts
- No account numbers or personal details
- For production: Add PII scrubbing

## Bias Mitigation Assumptions

### 1. Amount-Agnostic
**Assumption:** Transaction amount should NOT influence category prediction.

**Rationale:**
- Prevents bias (e.g., "high amount = shopping")
- Focuses on merchant/semantic content
- More generalizable across users

### 2. Demographic-Agnostic
**Assumption:** No user demographic features used.

**Rationale:**
- Prevents discriminatory predictions
- Focuses purely on transaction content
- Fair across all user groups

### 3. Balanced Training
**Assumption:** Equal samples per category in training data.

**Rationale:**
- Prevents majority class bias
- Uses class_weight='balanced' in classifier
- Ensures all categories are learned equally

## Deployment Assumptions

### 1. Local Deployment
**Assumption:** System runs entirely locally without external services.

**Rationale:**
- No API costs
- Data privacy
- Works offline
- Easy to demo

### 2. Docker Optional
**Assumption:** Docker is optional but recommended.

**Rationale:**
- Simplifies deployment
- Consistent environment
- Not required for development
- Python venv works fine

## Limitations & Future Work

### Known Limitations
1. **Synthetic Data:** Real transaction data would improve accuracy
2. **English Only:** No multi-language support (could add)
3. **Fixed Categories:** Requires retraining to add categories
4. **No Temporal Features:** Doesn't use transaction date/time
5. **No Amount Features:** Ignores transaction amount

### Future Enhancements
1. **Active Learning:** Prioritize uncertain predictions for feedback
2. **Multi-Language:** Support Hindi, regional languages
3. **Temporal Patterns:** Learn time-based category patterns
4. **Hierarchical Categories:** Sub-categories (e.g., "Fast Food" under "Food & Dining")
5. **Confidence Calibration:** Better confidence score calibration
6. **A/B Testing:** Compare model versions
7. **Anomaly Detection:** Flag unusual transactions

## Configuration Decisions

### 1. YAML for Taxonomy
**Decision:** Use YAML instead of JSON/database.

**Rationale:**
- Human-readable and editable
- Supports comments
- Version control friendly
- No database required

### 2. Pickle for Models
**Decision:** Use pickle for model serialization.

**Rationale:**
- Standard scikit-learn format
- Fast loading
- Includes all model state
- Alternative: ONNX for production

### 3. CSV for Data
**Decision:** Use CSV for datasets.

**Rationale:**
- Universal format
- Easy to inspect/edit
- Works with Excel/Pandas
- Simple for demo purposes

## Testing Assumptions

### 1. Unit Tests Only
**Assumption:** Unit tests cover critical functions.

**Rationale:**
- Integration tests require full setup
- End-to-end tests via manual demo
- Pytest for automated testing

### 2. No Load Testing
**Assumption:** Load testing not required for prototype.

**Rationale:**
- Demo/prototype scale
- For production: Use locust/k6

## Documentation Assumptions

### 1. README-First
**Assumption:** README.md is primary documentation.

**Rationale:**
- First thing users see
- Contains quick start
- Links to other docs

### 2. Code Comments
**Assumption:** Code is self-documenting with docstrings.

**Rationale:**
- Type hints for clarity
- Docstrings for complex functions
- Comments for design decisions

## Ambiguity Resolutions

### 1. "Hybrid" Definition
**Ambiguity:** What constitutes "hybrid"?

**Resolution:** Three distinct layers (rules, embeddings, ML) with weighted fusion.

### 2. "Explainability" Scope
**Ambiguity:** How much explainability is needed?

**Resolution:** Token-level + layer contributions + similar examples. Full SHAP optional.

### 3. "Feedback Loop" Implementation
**Ambiguity:** Real-time vs batch retraining?

**Resolution:** Batch retraining via API endpoint. Feedback stored and incorporated on demand.

### 4. "Local" Constraint
**Ambiguity:** Does "local" mean no internet at all?

**Resolution:** No paid APIs. Downloading open-source models (sentence-transformers) is acceptable.

### 5. Target F1 Score
**Ambiguity:** Is 0.90 macro F1 required or aspirational?

**Resolution:** Target goal. Synthetic data should achieve this. Real data may vary.
