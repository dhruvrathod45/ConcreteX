# Quick Start Guide
# Run these commands to get started with the Concrete Strength Predictor

# Step 1: Install required packages
Write-Host "Installing required packages..." -ForegroundColor Green
pip install -r requirements.txt

# Step 2: Train the ML model
Write-Host "`nTraining machine learning models..." -ForegroundColor Green
python train_model.py

# Step 3: Launch the application
Write-Host "`nLaunching GUI application..." -ForegroundColor Green
python gui_app.py
