@echo off
REM Portable launcher for Concrete Strength Predictor
REM Users need Python 3.11+ installed

echo ============================================================
echo    Concrete Strength Predictor v2.0
echo ============================================================
echo.

REM Check if Python is available
python --version >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Python not found!
    echo.
    echo Please install Python 3.11 or later from:
    echo https://www.python.org/downloads/
    echo.
    pause
    exit /b 1
)

echo Checking dependencies...
pip show pandas >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo Installing required packages...
    pip install -r requirements.txt
    if %ERRORLEVEL% NEQ 0 (
        echo.
        echo ERROR: Failed to install dependencies!
        pause
        exit /b 1
    )
)

echo Checking model files...
if not exist "models\best_model.joblib" (
    echo.
    echo Model files not found. Training models...
    echo This will take 5-10 minutes...
    echo.
    python train_model.py
    if %ERRORLEVEL% NEQ 0 (
        echo.
        echo ERROR: Model training failed!
        pause
        exit /b 1
    )
)

echo.
echo Starting application...
echo.
python gui_app.py

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo ERROR: Application failed to start!
    pause
    exit /b 1
)
