# System Architecture

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         User Interface                           │
│  ┌──────────────────┐              ┌──────────────────┐         │
│  │  Streamlit UI    │              │   REST Clients   │         │
│  │  - Dashboard     │              │   - curl         │         │
│  │  - Predictions   │              │   - Postman      │         │
│  │  - Feedback      │              │   - Custom Apps  │         │
│  └────────┬─────────┘              └────────┬─────────┘         │
└───────────┼──────────────────────────────────┼──────────────────┘
            │                                  │
            │         HTTP/REST API            │
            └──────────────┬───────────────────┘
                           │
┌──────────────────────────▼────────────────────────────────────┐
│                      FastAPI Server                            │
│  ┌──────────────────────────────────────────────────────────┐ │
│  │  API Endpoints                                           │ │
│  │  - POST /predict        - GET /taxonomy                  │ │
│  │  - POST /bulk_predict   - POST /retrain                  │ │
│  │  - POST /feedback       - GET /metrics                   │ │
│  └──────────────────────────────────────────────────────────┘ │
│                           │                                    │
│  ┌──────────────────────────────────────────────────────────┐ │
│  │  Hybrid Predictor Engine                                 │ │
│  │                                                           │ │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐     │ │
│  │  │   Layer 1   │  │   Layer 2   │  │   Layer 3   │     │ │
│  │  │    Rules    │→ │  Embeddings │→ │ ML Classifier│     │ │
│  │  │  (Keywords) │  │  (MiniLM)   │  │  (LogReg)   │     │ │
│  │  └─────────────┘  └─────────────┘  └─────────────┘     │ │
│  │         │                 │                 │            │ │
│  │         └─────────────────┼─────────────────┘            │ │
│  │                           │                               │ │
│  │                    ┌──────▼──────┐                       │ │
│  │                    │   Fusion    │                       │ │
│  │                    │   Logic     │                       │ │
│  │                    └──────┬──────┘                       │ │
│  │                           │                               │ │
│  │                    ┌──────▼──────┐                       │ │
│  │                    │ Explainability│                     │ │
│  │                    │   + Similar  │                      │ │
│  │                    │   Examples   │                      │ │
│  │                    └──────────────┘                      │ │
│  └──────────────────────────────────────────────────────────┘ │
└───────────────────────────┬───────────────────────────────────┘
                            │
┌───────────────────────────▼───────────────────────────────────┐
│                      Data Layer                                │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐        │
│  │  Model Files │  │   Datasets   │  │   Feedback   │        │
│  │  - model.pkl │  │  - train.csv │  │  - feedback  │        │
│  │  - encoder   │  │  - test.csv  │  │    .json     │        │
│  │  - centroids │  │              │  │              │        │
│  └──────────────┘  └──────────────┘  └──────────────┘        │
│                                                                │
│  ┌──────────────┐  ┌──────────────┐                          │
│  │ Configuration│  │  Evaluation  │                          │
│  │  - taxonomy  │  │  - metrics   │                          │
│  │    .yaml     │  │  - plots     │                          │
│  └──────────────┘  └──────────────┘                          │
└───────────────────────────────────────────────────────────────┘
```

## Prediction Pipeline

```
┌─────────────────────────────────────────────────────────────┐
│                    Input Transaction                         │
│         "UPI-PAYTM-FOODPANDA 12-11-24 340 INR"              │
└────────────────────────┬────────────────────────────────────┘
                         │
         ┌───────────────▼────────────────┐
         │  Preprocessing & Normalization │
         │  - Lowercase                   │
         │  - Remove special chars        │
         └───────────────┬────────────────┘
                         │
         ┌───────────────▼────────────────┐
         │     Layer 1: Rule Matching     │
         │  - Keyword lookup              │
         │  - Pattern matching            │
         │  - Confidence scoring          │
         └───────────────┬────────────────┘
                         │
                    Rule Match?
                    /         \
                  Yes          No
                   │            │
         High Confidence?       │
              /    \            │
            Yes     No          │
             │       │          │
             │       └──────────┼──────────┐
             │                  │          │
         ┌───▼──────────────────▼──────────▼───┐
         │   Layer 2: Sentence Embeddings      │
         │   - Generate 384-dim vector         │
         │   - Cache for reuse                 │
         │   - Compute similarity to centroids │
         └───────────────┬─────────────────────┘
                         │
         ┌───────────────▼─────────────────────┐
         │   Layer 3: ML Classifier            │
         │   - Logistic Regression             │
         │   - Probability distribution        │
         │   - Top prediction + confidence     │
         └───────────────┬─────────────────────┘
                         │
         ┌───────────────▼─────────────────────┐
         │        Fusion Logic                 │
         │   Score = 0.4*Rule                  │
         │         + 0.4*Classifier             │
         │         + 0.2*Similarity             │
         │   Category = argmax(Scores)         │
         └───────────────┬─────────────────────┘
                         │
         ┌───────────────▼─────────────────────┐
         │      Explainability Generation      │
         │   - Matched keywords                │
         │   - Top tokens                      │
         │   - Layer contributions             │
         │   - SHAP summary                    │
         └───────────────┬─────────────────────┘
                         │
         ┌───────────────▼─────────────────────┐
         │    Similar Examples Retrieval       │
         │   - Cosine similarity search        │
         │   - Top-3 from training data        │
         │   - Same category filter            │
         └───────────────┬─────────────────────┘
                         │
┌────────────────────────▼─────────────────────────────────────┐
│                    Final Response                             │
│  {                                                            │
│    "category": "Food & Dining",                              │
│    "confidence": 0.92,                                       │
│    "explainability": {...},                                  │
│    "similar_examples": [...]                                 │
│  }                                                            │
└──────────────────────────────────────────────────────────────┘
```

## Component Interaction

```
┌──────────────┐
│   Dashboard  │
│  (Streamlit) │
└──────┬───────┘
       │ HTTP
       ▼
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  API Server  │────▶│  Predictor   │────▶│  Embedding   │
│  (FastAPI)   │     │   Engine     │     │    Model     │
└──────┬───────┘     └──────┬───────┘     └──────────────┘
       │                    │
       │                    ▼
       │             ┌──────────────┐
       │             │  Classifier  │
       │             │   (sklearn)  │
       │             └──────┬───────┘
       │                    │
       ▼                    ▼
┌──────────────┐     ┌──────────────┐
│   Feedback   │     │   Training   │
│    Store     │────▶│    Data      │
└──────────────┘     └──────────────┘
       │                    │
       │                    ▼
       │             ┌──────────────┐
       └────────────▶│   Retrain    │
                     │   Pipeline   │
                     └──────────────┘
```

## Data Flow

### Training Phase

```
┌──────────────┐
│  Taxonomy    │
│   Config     │
└──────┬───────┘
       │
       ▼
┌──────────────┐     ┌──────────────┐
│   Dataset    │────▶│  Embeddings  │
│  Generator   │     │  Generation  │
└──────────────┘     └──────┬───────┘
                            │
                            ▼
                     ┌──────────────┐
                     │  Classifier  │
                     │   Training   │
                     └──────┬───────┘
                            │
                            ▼
                     ┌──────────────┐
                     │   Centroid   │
                     │ Computation  │
                     └──────┬───────┘
                            │
                            ▼
                     ┌──────────────┐
                     │ Save Models  │
                     │  & Metrics   │
                     └──────────────┘
```

### Inference Phase

```
┌──────────────┐
│ Transaction  │
│    Input     │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ Rule Engine  │
└──────┬───────┘
       │
       ▼
┌──────────────┐     ┌──────────────┐
│  Embedding   │────▶│  Classifier  │
│  Generation  │     │  Prediction  │
└──────────────┘     └──────┬───────┘
                            │
                            ▼
                     ┌──────────────┐
                     │   Fusion &   │
                     │ Explanation  │
                     └──────┬───────┘
                            │
                            ▼
                     ┌──────────────┐
                     │   Response   │
                     └──────────────┘
```

## Deployment Architecture

### Development

```
┌─────────────────────────────────────┐
│         Local Machine               │
│                                     │
│  ┌──────────────┐  ┌─────────────┐ │
│  │   Terminal   │  │   Browser   │ │
│  │              │  │             │ │
│  │  uvicorn     │  │  localhost  │ │
│  │  :8000       │  │  :8501      │ │
│  └──────┬───────┘  └──────┬──────┘ │
│         │                 │        │
│  ┌──────▼─────────────────▼──────┐ │
│  │      Python Process           │ │
│  │  - API Server                 │ │
│  │  - Streamlit App              │ │
│  │  - Model in Memory            │ │
│  └───────────────────────────────┘ │
└─────────────────────────────────────┘
```

### Docker

```
┌─────────────────────────────────────┐
│         Docker Host                 │
│                                     │
│  ┌──────────────┐  ┌─────────────┐ │
│  │  Container   │  │  Container  │ │
│  │     API      │  │  Dashboard  │ │
│  │   :8000      │  │   :8501     │ │
│  └──────┬───────┘  └──────┬──────┘ │
│         │                 │        │
│  ┌──────▼─────────────────▼──────┐ │
│  │    Shared Volumes             │ │
│  │  - model/                     │ │
│  │  - data/                      │ │
│  │  - configs/                   │ │
│  └───────────────────────────────┘ │
└─────────────────────────────────────┘
```

### Production (Recommended)

```
┌─────────────────────────────────────────────────────────┐
│                    Load Balancer                         │
│                      (Nginx)                             │
└────────────────────┬────────────────────────────────────┘
                     │
        ┌────────────┼────────────┐
        │            │            │
┌───────▼──────┐ ┌──▼──────┐ ┌──▼──────┐
│  API Worker  │ │  API    │ │  API    │
│      1       │ │ Worker 2│ │ Worker 3│
└───────┬──────┘ └──┬──────┘ └──┬──────┘
        │           │           │
        └───────────┼───────────┘
                    │
        ┌───────────▼───────────┐
        │   Redis Cache         │
        │  (Embeddings)         │
        └───────────┬───────────┘
                    │
        ┌───────────▼───────────┐
        │   PostgreSQL          │
        │  (Feedback)           │
        └───────────────────────┘
```

## Technology Stack

### Core Technologies

```
┌─────────────────────────────────────┐
│          Application Layer          │
│  ┌──────────────┐  ┌─────────────┐ │
│  │   FastAPI    │  │  Streamlit  │ │
│  │   (API)      │  │    (UI)     │ │
│  └──────────────┘  └─────────────┘ │
└─────────────────────────────────────┘
                 │
┌────────────────▼────────────────────┐
│          ML/NLP Layer               │
│  ┌──────────────┐  ┌─────────────┐ │
│  │ scikit-learn │  │ sentence-   │ │
│  │ (Classifier) │  │ transformers│ │
│  └──────────────┘  └─────────────┘ │
└─────────────────────────────────────┘
                 │
┌────────────────▼────────────────────┐
│          Data Layer                 │
│  ┌──────────────┐  ┌─────────────┐ │
│  │    Pandas    │  │    NumPy    │ │
│  │   (Data)     │  │  (Compute)  │ │
│  └──────────────┘  └─────────────┘ │
└─────────────────────────────────────┘
```

## Security Architecture

```
┌─────────────────────────────────────┐
│          Security Layers            │
│                                     │
│  ┌──────────────────────────────┐  │
│  │  Input Validation            │  │
│  │  - Pydantic models           │  │
│  │  - Type checking             │  │
│  └──────────────────────────────┘  │
│                                     │
│  ┌──────────────────────────────┐  │
│  │  Rate Limiting               │  │
│  │  - Per-endpoint limits       │  │
│  │  - DDoS protection           │  │
│  └──────────────────────────────┘  │
│                                     │
│  ┌──────────────────────────────┐  │
│  │  Authentication (Optional)   │  │
│  │  - JWT tokens                │  │
│  │  - API keys                  │  │
│  └──────────────────────────────┘  │
│                                     │
│  ┌──────────────────────────────┐  │
│  │  Data Privacy                │  │
│  │  - No PII storage            │  │
│  │  - Local processing          │  │
│  └──────────────────────────────┘  │
└─────────────────────────────────────┘
```

## Scalability Considerations

### Horizontal Scaling

```
┌─────────────────────────────────────┐
│         Load Balancer               │
└────────────┬────────────────────────┘
             │
    ┌────────┼────────┐
    │        │        │
┌───▼───┐ ┌─▼───┐ ┌──▼───┐
│Worker │ │Worker│ │Worker│
│  1    │ │  2   │ │  3   │
└───┬───┘ └─┬───┘ └──┬───┘
    │       │       │
    └───────┼───────┘
            │
    ┌───────▼────────┐
    │  Shared Cache  │
    │    (Redis)     │
    └────────────────┘
```

### Caching Strategy

```
┌─────────────────────────────────────┐
│         Cache Hierarchy             │
│                                     │
│  L1: In-Memory (per worker)        │
│  - Embedding cache                  │
│  - Model cache                      │
│                                     │
│  L2: Redis (shared)                 │
│  - Frequent transactions            │
│  - Merchant embeddings              │
│                                     │
│  L3: Database (persistent)          │
│  - Training data                    │
│  - Feedback history                 │
└─────────────────────────────────────┘
```

## Monitoring & Observability

```
┌─────────────────────────────────────┐
│         Monitoring Stack            │
│                                     │
│  ┌──────────────────────────────┐  │
│  │  Application Metrics         │  │
│  │  - Request rate              │  │
│  │  - Latency (p50, p95, p99)   │  │
│  │  - Error rate                │  │
│  └──────────────────────────────┘  │
│                                     │
│  ┌──────────────────────────────┐  │
│  │  Model Metrics               │  │
│  │  - Prediction confidence     │  │
│  │  - Category distribution     │  │
│  │  - Feedback rate             │  │
│  └──────────────────────────────┘  │
│                                     │
│  ┌──────────────────────────────┐  │
│  │  System Metrics              │  │
│  │  - CPU usage                 │  │
│  │  - Memory usage              │  │
│  │  - Disk I/O                  │  │
│  └──────────────────────────────┘  │
└─────────────────────────────────────┘
```

## Design Principles

1. **Modularity:** Each component is independent and replaceable
2. **Scalability:** Horizontal scaling via stateless workers
3. **Explainability:** Every prediction includes reasoning
4. **Configurability:** Taxonomy and weights via config files
5. **Testability:** Unit tests for all critical functions
6. **Observability:** Metrics and logging at every layer
7. **Privacy:** No external APIs, local processing only
8. **Simplicity:** Clear code, minimal dependencies

## Future Architecture Enhancements

1. **Microservices:** Split into prediction, training, feedback services
2. **Event-Driven:** Use message queues for async processing
3. **Multi-Model:** A/B testing with multiple model versions
4. **Real-Time Learning:** Online learning from feedback
5. **Distributed Training:** Spark/Dask for large datasets
6. **Model Registry:** MLflow for version management
7. **Feature Store:** Centralized feature management
8. **API Gateway:** Kong/Tyk for advanced routing
