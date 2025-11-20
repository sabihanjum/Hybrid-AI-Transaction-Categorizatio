# Deliverables Checklist

This document lists all deliverables and how to run each component.

## ✅ Core Components

### 1. API Server (`/api`)
**Files:**
- `api/main.py` - FastAPI application with all endpoints
- `api/models.py` - Pydantic request/response models
- `api/predictor.py` - Hybrid prediction engine

**Run:**
```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

**Test:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"raw_text": "UPI-PAYTM-FOODPANDA 12-11-24 340 INR"}'
```

### 2. ML Model (`/model`)
**Files:**
- `model/train.py` - Training script
- `model/model.pkl` - Trained classifier (generated)
- `model/label_encoder.pkl` - Label encoder (generated)
- `model/centroids.pkl` - Category centroids (generated)
- `model/metrics.json` - Training metrics (generated)

**Run:**
```bash
python model/train.py
```

### 3. Dataset Generation (`/data`)
**Files:**
- `data/generate_dataset.py` - Synthetic dataset generator
- `data/train.csv` - Training data (generated)
- `data/test.csv` - Test data (generated)

**Run:**
```bash
python data/generate_dataset.py --size 5000
```

### 4. Configuration (`/configs`)
**Files:**
- `configs/taxonomy.yaml` - Categories, keywords, and fusion weights

**Edit:**
```bash
# Edit taxonomy.yaml to add/modify categories
# Then retrain:
curl -X POST http://localhost:8000/retrain
```

### 5. Dashboard (`/dashboard`)
**Files:**
- `dashboard/app.py` - Streamlit web interface

**Run:**
```bash
streamlit run dashboard/app.py
```

**Features:**
- Single transaction prediction with explainability
- Bulk CSV upload and prediction
- Feedback submission
- Metrics visualization
- Taxonomy viewer

### 6. Evaluation (`/evaluation`)
**Files:**
- `evaluation/evaluate.py` - Evaluation script
- `evaluation/confusion_matrix.png` - Confusion matrix (generated)
- `evaluation/per_class_f1.png` - Per-class F1 scores (generated)
- `evaluation/confidence_distribution.png` - Confidence distribution (generated)
- `evaluation/detailed_metrics.json` - Detailed metrics (generated)
- `evaluation/errors.csv` - Error analysis (generated)

**Run:**
```bash
python evaluation/evaluate.py
```

### 7. Explainability (`/explainability`)
**Files:**
- `explainability/examples.py` - Generate explainability examples
- `explainability/examples.json` - Example outputs (generated)

**Run:**
```bash
python explainability/examples.py
```

### 8. Tests (`/tests`)
**Files:**
- `tests/test_predictor.py` - Unit tests for predictor

**Run:**
```bash
pytest tests/ -v
```

## 📦 Deployment

### Docker
**Files:**
- `Dockerfile` - Container definition
- `docker-compose.yml` - Multi-container orchestration

**Run:**
```bash
docker-compose up
```

**Access:**
- API: http://localhost:8000
- Dashboard: http://localhost:8501

## 🚀 Quick Start

### Complete Setup
```bash
# 1. Setup environment
./setup.sh

# 2. Start API
uvicorn api.main:app --reload &

# 3. Start Dashboard
streamlit run dashboard/app.py
```

### Windows Setup
```powershell
# 1. Create virtual environment
python -m venv venv
venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate dataset
python data/generate_dataset.py --size 5000

# 4. Train model
python model/train.py

# 5. Run evaluation
python evaluation/evaluate.py

# 6. Start API
uvicorn api.main:app --reload
```

## 📊 API Endpoints

### POST /predict
Single transaction prediction
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"raw_text": "SWIGGY ORDER 340"}'
```

### POST /bulk_predict
Bulk prediction from CSV
```bash
curl -X POST http://localhost:8000/bulk_predict \
  -F "file=@transactions.csv"
```

### POST /feedback
Submit correction feedback
```bash
curl -X POST http://localhost:8000/feedback \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "123",
    "raw_text": "SWIGGY ORDER",
    "predicted_category": "Shopping",
    "correct_category": "Food & Dining",
    "reason": "Merchant correction"
  }'
```

### GET /taxonomy
Get taxonomy configuration
```bash
curl http://localhost:8000/taxonomy
```

### POST /retrain
Retrain model with feedback
```bash
curl -X POST http://localhost:8000/retrain \
  -H "Content-Type: application/json" \
  -d '{"include_feedback": true}'
```

### GET /metrics
Get model metrics
```bash
curl http://localhost:8000/metrics
```

## 📈 Performance Benchmarks

Run benchmark:
```bash
python -c "
import time
from api.predictor import HybridPredictor

predictor = HybridPredictor()
texts = ['SWIGGY ORDER 340'] * 1000

start = time.time()
results = predictor.predict_batch(texts)
elapsed = time.time() - start

print(f'Processed {len(texts)} transactions in {elapsed:.2f}s')
print(f'Throughput: {len(texts)/elapsed:.0f} transactions/sec')
"
```

## 🎯 Demo Script (2-3 minutes)

### Scene 1: Architecture (20s)
```bash
# Show README architecture diagram
cat README.md | grep -A 20 "Architecture"
```

### Scene 2: Live Demo (40s)
```bash
# Start dashboard
streamlit run dashboard/app.py

# Upload sample CSV
# Show predictions with explainability
```

### Scene 3: Add Category (30s)
```bash
# Edit taxonomy
nano configs/taxonomy.yaml

# Add "Pet Care" category with keywords
# Retrain
curl -X POST http://localhost:8000/retrain
```

### Scene 4: Feedback Loop (20s)
```bash
# Submit feedback via dashboard
# Show updated metrics
```

### Scene 5: Performance (10s)
```bash
# Show metrics
curl http://localhost:8000/metrics
```

## ✅ Verification Checklist

- [ ] Dataset generated (5000+ samples)
- [ ] Model trained (Macro F1 ≥ 0.90)
- [ ] API server running
- [ ] Dashboard accessible
- [ ] All endpoints working
- [ ] Evaluation metrics generated
- [ ] Explainability examples created
- [ ] Tests passing
- [ ] Docker build successful

## 📝 Notes

- All components run locally (CPU-only)
- No external paid APIs required
- Model artifacts < 100MB
- Complete repository < 200MB
- Python 3.10+ required
