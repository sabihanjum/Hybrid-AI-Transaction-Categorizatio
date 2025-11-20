@echo off
echo Setting up Hybrid AI Transaction Categorization System...

REM Create virtual environment
python -m venv venv

REM Activate virtual environment
call venv\Scripts\activate.bat

REM Upgrade pip
python -m pip install --upgrade pip

REM Install dependencies
pip install -r requirements.txt

REM Create necessary directories
if not exist "model" mkdir model
if not exist "data" mkdir data
if not exist "evaluation" mkdir evaluation
if not exist "logs" mkdir logs

REM Generate dataset
echo Generating synthetic dataset...
python data\generate_dataset.py --size 5000

REM Train model
echo Training model...
python model\train.py

REM Run evaluation
echo Running evaluation...
python evaluation\evaluate.py

echo.
echo Setup complete!
echo.
echo To start the API server:
echo   uvicorn api.main:app --reload
echo.
echo To start the Streamlit dashboard:
echo   streamlit run dashboard\app.py
