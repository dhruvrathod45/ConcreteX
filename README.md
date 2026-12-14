# Concrete Compressive Strength Prediction Application

## 📋 Overview

A standalone desktop application that predicts concrete compressive strength based on mix design parameters and curing age. Built using machine learning models trained on the UCI Concrete Compressive Strength dataset.

## ✨ Features

### Core Functionality
- **ML-Powered Predictions**: Uses ensemble models (Random Forest, Gradient Boosting, XGBoost) with R² > 0.90
- **Comprehensive Input Form**: Cement, water, aggregates, admixtures, and curing age
- **Detailed Outputs**:
  - Predicted compressive strength (MPa)
  - 95% confidence interval
  - Comparison with ACI code-based formulas
  - Sustainability metrics (CO₂ footprint, embodied energy)
  
### Advanced Features
- **Mix Design Presets**: Pre-configured mixes for common concrete grades
- **Prediction History**: Track and export all predictions to CSV
- **Visual Analysis**: Charts comparing predictions with reference values
- **Real-time Calculations**: W/C ratio, SCM percentage, binder content
- **Smart Recommendations**: Context-aware suggestions for mix optimization

## 🚀 Quick Start

### Option 1: Use Pre-built Executable (Recommended for End Users)

1. Download the distribution package
2. Extract to any location
3. Double-click `ConcreteStrengthPredictor.exe`
4. No Python installation required!

### Option 2: Run from Source (For Developers)

#### Prerequisites
- Python 3.8 or higher
- pip package manager

#### Installation

```powershell
# 1. Clone or download the project
cd "d:\ANN WORK\Software"

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train the ML model
python train_model.py

# 4. Launch the application
python gui_app.py
```

## 📦 Project Structure

```
Software/
├── dataset/
│   └── Concrete Compressive Strength.csv    # Training dataset
├── models/                                   # Generated after training
│   ├── best_model.joblib                    # Trained ML model
│   ├── scaler.joblib                        # Feature scaler
│   ├── feature_names.json                   # Feature configuration
│   └── model_metadata.json                  # Model performance metrics
├── train_model.py                           # Model training script
├── gui_app.py                               # Desktop GUI application
├── build_exe.py                             # Executable builder
├── requirements.txt                         # Python dependencies
└── README.md                                # This file
```

## 🎯 Usage Guide

### 1. Training the Model

```powershell
python train_model.py
```

**What it does:**
- Loads and preprocesses the dataset (1030 concrete samples)
- Engineers additional features (W/C ratio, binder content, SCM %)
- Trains multiple ML models (Random Forest, Gradient Boosting, XGBoost, Neural Network)
- Evaluates and selects the best performer
- Saves model artifacts in `models/` directory

**Expected output:**
```
Training Models...
✓ Random Forest trained
✓ Gradient Boosting trained
✓ XGBoost trained
✓ Neural Network trained

Model Evaluation Results
Best Model: XGBoost (R² = 0.9165)
```

### 2. Running the GUI Application

```powershell
python gui_app.py
```

**Interface Tabs:**

#### Prediction Tab
- Enter mix design parameters
- Use preset mixes or custom values
- Click "Predict Strength" for instant results

#### Results & Analysis Tab
- Detailed prediction results
- Mix design summary
- Calculated parameters (W/C ratio, SCM %)
- ACI formula comparison
- Sustainability metrics
- Design recommendations
- Visual charts

#### Model Information Tab
- Model type and performance metrics
- Feature importance
- Comparison of all trained models
- Training date and metadata

#### Prediction History Tab
- Table of all predictions
- Export to CSV functionality
- Clear history option

### 3. Building Standalone Executable

```powershell
python build_exe.py
```

**Process:**
1. Packages Python app + dependencies into single .exe
2. Includes model files and dataset
3. Creates distribution folder with README
4. Output: `dist/ConcreteStrengthPredictor.exe` (~150-200 MB)

**Requirements:**
- Trained model must exist (`models/` directory)
- PyInstaller installed (`pip install pyinstaller`)

## 🔬 Technical Details

### Dataset
- **Source**: UCI Machine Learning Repository
- **Samples**: 1030 concrete test results
- **Features**: 8 input parameters
- **Target**: Compressive strength (MPa)
- **Range**: 2.33 - 82.60 MPa

### Input Features
1. **Cement** (kg/m³): 102-540
2. **Blast Furnace Slag** (kg/m³): 0-359
3. **Fly Ash** (kg/m³): 0-200
4. **Water** (kg/m³): 121-247
5. **Superplasticizer** (kg/m³): 0-32
6. **Coarse Aggregate** (kg/m³): 801-1145
7. **Fine Aggregate** (kg/m³): 594-992
8. **Age** (days): 1-365

### Engineered Features
- Water/Cement Ratio
- Total Binder Content
- SCM Percentage
- Total Aggregate
- Fine Aggregate Ratio

### Models Trained
- **Random Forest**: Ensemble of 200 decision trees
- **Gradient Boosting**: Sequential boosting with 200 estimators
- **XGBoost**: Optimized gradient boosting (typically best performer)
- **Neural Network**: 3-layer MLP (100-50-25 neurons)

### Performance Metrics (Typical)
- **R² Score**: 0.91-0.92
- **RMSE**: 4.5-5.0 MPa
- **MAE**: 3.2-3.5 MPa

## 🌍 Sustainability Features

The app estimates environmental impact:

- **CO₂ Footprint**: Based on material emission factors
  - Cement: 0.9 kg CO₂/kg
  - Blast Furnace Slag: 0.05 kg CO₂/kg
  - Fly Ash: 0.02 kg CO₂/kg
  
- **Embodied Energy**: Material production energy
  - Cement: 4.5 MJ/kg
  - SCMs: Lower energy alternatives

## 📊 Example Predictions

### Standard Grade C30/37
**Input:**
- Cement: 350 kg/m³
- Water: 175 kg/m³
- Coarse Aggregate: 1050 kg/m³
- Fine Aggregate: 750 kg/m³
- Superplasticizer: 3.5 kg/m³
- Age: 28 days

**Output:** ~38-42 MPa

### High Strength C50/60
**Input:**
- Cement: 450 kg/m³
- Blast Furnace Slag: 50 kg/m³
- Water: 160 kg/m³
- Superplasticizer: 8 kg/m³
- Age: 28 days

**Output:** ~55-60 MPa

### Eco-Friendly Mix (50% SCM)
**Input:**
- Cement: 200 kg/m³
- Blast Furnace Slag: 100 kg/m³
- Fly Ash: 100 kg/m³
- Water: 180 kg/m³
- Age: 90 days

**Output:** ~42-48 MPa (with 50% lower CO₂)

## 🛠️ Development

### Adding New Features

**To add new mix presets:**
Edit `gui_app.py`, locate the `load_preset()` method, and add to the `presets` dictionary.

**To retrain with new data:**
1. Add samples to `dataset/Concrete Compressive Strength.csv`
2. Run `python train_model.py`
3. Restart the application

**To modify UI:**
Edit `create_widgets()` method in `gui_app.py` for layout changes.

### Extending the Model

**Include additional features:**
1. Modify `load_and_prepare_data()` in `train_model.py`
2. Add feature engineering logic
3. Update `feature_names` list
4. Retrain model

**Try different algorithms:**
Add new model training in `train_models()` method with your chosen algorithm.

## 📋 Dependencies

```
numpy>=1.21.0          # Numerical computing
pandas>=1.3.0          # Data manipulation
scikit-learn>=1.0.0    # ML algorithms
matplotlib>=3.4.0      # Visualization
joblib>=1.1.0          # Model serialization
xgboost>=1.5.0         # Gradient boosting
pyinstaller>=5.0.0     # Executable packaging
```

## 🚢 Distribution

### For End Users (Executable)
1. Run `python build_exe.py`
2. Share the `ConcreteStrengthPredictor_Distribution/` folder
3. Users run the .exe directly (no Python needed)

### For Developers (Source)
Share the entire project folder with `requirements.txt`

## 🔧 Troubleshooting

### "Model files not found" error
**Solution:** Run `python train_model.py` first

### Import errors during training
**Solution:** Install missing packages
```powershell
pip install -r requirements.txt
```

### XGBoost not available
**Solution:** Install manually
```powershell
pip install xgboost
```

### Executable doesn't start
- Check Windows Defender SmartScreen
- Run as Administrator
- Verify antivirus isn't blocking

### Poor predictions
- Verify input values are within typical ranges
- Check W/C ratio (should be 0.3-0.6)
- Ensure age is realistic (1-365 days)

## 📄 License & Citation

This software is licensed for non-commercial use only. You may use, modify, and distribute it freely for personal, academic, or research purposes. However, selling this software or any derivative work for monetary gain is strictly prohibited unless you are the original author, Moutaman M. Abbas.

### Citation

When using this software in publications, please cite:

```
Abbas, M. (2025). ConcreteML [software]. Zenodo. https://doi.org/10.5281/zenodo.18012141
```

**BibTeX:**
```bibtex
@software{abbas2025concreteml,
  author = {Abbas, Moutaman M.},
  title = {ConcreteML},
  year = {2025},
  publisher = {Zenodo},
  doi = {10.5281/zenodo.18012141},
  url = {https://doi.org/10.5281/zenodo.18012141}
}
```

---

**Developed for civil engineering research and practice**  
**Combining machine learning with domain expertise for reliable concrete strength prediction**
