# Quick Start Guide

Get the transaction categorization system running in 5 minutes!

## Prerequisites

- Python 3.10 or higher
- pip (Python package manager)
- 2GB free disk space
- 4GB RAM minimum

## Installation

### Option 1: Automated Setup (Recommended)

**Linux/Mac:**
```bash
chmod +x setup.sh
./setup.sh
```

**Windows:**
```cmd
setup.bat
```

This will:
1. Create virtual environment
2. Install dependencies
3. Generate dataset (5000 samples)
4. Train model
5. Run evaluation

### Option 2: Manual Setup

```bash
# 1. Create virtual environment
python -m venv venv

# 2. Activate environment
# Linux/Mac:
source venv/bin/activate
# Windows:
venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Generate dataset
python data/generate_dataset.py --size 5000

# 5. Train model
python model/train.py

# 6. Run evaluation
python evaluation/evaluate.py
```

## Running the System

### Start API Server

```bash
uvicorn api.main:app --reload
```

API will be available at: http://localhost:8000

### Start Dashboard

Open a new terminal:

```bash
streamlit run dashboard/app.py
```

Dashboard will be available at: http://localhost:8501

### Using Docker

```bash
docker-compose up
```

- API: http://localhost:8000
- Dashboard: http://localhost:8501

## First Steps

### 1. Test Single Prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"raw_text": "UPI-PAYTM-FOODPANDA 12-11-24 340 INR"}'
```

Expected response:
```json
{
  "category": "Food & Dining",
  "confidence": 0.92,
  "explainability": {
    "rule_match": "foodpanda",
    "top_tokens": ["foodpanda", "paytm"],
    "shap_summary": "keyword match 'foodpanda' + strong ML classifier signal"
  },
  "similar_examples": [...]
}
```

### 2. Use Dashboard

1. Open http://localhost:8501
2. Go to "Single Prediction" page
3. Enter a transaction string
4. Click "Predict"
5. View results with explainability

### 3. Bulk Prediction

1. Create a CSV file with `raw_text` column:
```csv
raw_text
UPI-PAYTM-FOODPANDA 12-11-24 340 INR
AMAZON SHOPPING 15-11-2024 RS.2499
UBER RIDE 18NOV24 250
```

2. Upload via dashboard or API:
```bash
curl -X POST http://localhost:8000/bulk_predict \
  -F "file=@transactions.csv"
```

### 4. View Metrics

```bash
curl http://localhost:8000/metrics
```

Or visit the "Metrics" page in the dashboard.

## Common Issues

### Issue: Module not found

**Solution:** Ensure virtual environment is activated
```bash
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows
```

### Issue: Port already in use

**Solution:** Change port
```bash
uvicorn api.main:app --port 8001
streamlit run dashboard/app.py --server.port 8502
```

### Issue: Model not found

**Solution:** Train the model first
```bash
python model/train.py
```

### Issue: Out of memory

**Solution:** Reduce batch size in training
```python
# In model/train.py, change:
embeddings = model.encode(texts, batch_size=16)  # Reduce from 32
```

## Next Steps

1. **Add Custom Categories**
   - Edit `configs/taxonomy.yaml`
   - Add category name and keywords
   - Retrain: `curl -X POST http://localhost:8000/retrain`

2. **Submit Feedback**
   - Use dashboard "Feedback" page
   - Correct mispredictions
   - Retrain to incorporate feedback

3. **Run Tests**
   ```bash
   pytest tests/ -v
   ```

4. **Benchmark Performance**
   ```bash
   python benchmark.py
   ```

5. **Generate Explainability Examples**
   ```bash
   python explainability/examples.py
   ```

## API Documentation

Interactive API docs available at:
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## Getting Help

- Check [README.md](README.md) for detailed documentation
- Review [ASSUMPTIONS.md](ASSUMPTIONS.md) for design decisions
- See [DELIVERABLES.md](DELIVERABLES.md) for all components
- Open an issue on GitHub

## Performance Expectations

- **Latency:** ~50ms per prediction
- **Throughput:** ~1000 transactions/sec (batch mode)
- **Accuracy:** Macro F1 ≥ 0.90 on synthetic data
- **Memory:** ~500MB RAM

## What's Next?

Explore the full documentation:
- [README.md](README.md) - Complete guide
- [DELIVERABLES.md](DELIVERABLES.md) - All components
- [ASSUMPTIONS.md](ASSUMPTIONS.md) - Design decisions
- [CONTRIBUTING.md](CONTRIBUTING.md) - How to contribute

Happy categorizing! 🎉
