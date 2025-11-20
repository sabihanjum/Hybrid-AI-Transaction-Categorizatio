#!/bin/bash

echo "Setting up Hybrid AI Transaction Categorization System..."

# Create virtual environment
python3 -m venv venv

# Activate virtual environment
if [[ "$OSTYPE" == "msys" || "$OSTYPE" == "win32" ]]; then
    source venv/Scripts/activate
else
    source venv/bin/activate
fi

# Upgrade pip
pip install --upgrade pip

# Install dependencies
pip install -r requirements.txt

# Create necessary directories
mkdir -p model
mkdir -p data
mkdir -p evaluation
mkdir -p logs

# Generate dataset
echo "Generating synthetic dataset..."
python data/generate_dataset.py --size 5000

# Train model
echo "Training model..."
python model/train.py

# Run evaluation
echo "Running evaluation..."
python evaluation/evaluate.py

echo "Setup complete!"
echo ""
echo "To start the API server:"
echo "  uvicorn api.main:app --reload"
echo ""
echo "To start the Streamlit dashboard:"
echo "  streamlit run dashboard/app.py"
