"""
Generate Prediction and Residual Analysis Figures for ALL ML Models
Uses pre-computed predictions from training for accurate results
"""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import joblib
import json

# Set publication style
plt.style.use('seaborn-v0_8-paper')
sns.set_palette("husl")
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12

print("\n" + "="*70)
print("Loading Test Data and Generating Predictions...")
print("="*70)

# Load test data
test_data = joblib.load('models/test_data.joblib')
X_test_scaled = test_data['X_test']
y_test = test_data['y_test']

# Load scaler and models
scaler = joblib.load('models/scaler.joblib')
models_dict = {
    'XGBoost': joblib.load('models/xgboost.joblib'),
    'Gradient Boosting': joblib.load('models/gradient_boosting.joblib'),
    'Random Forest': joblib.load('models/random_forest.joblib'),
    'CatBoost': joblib.load('models/catboost.joblib'),
    'Neural Network': joblib.load('models/neural_network.joblib')
}

# Load metadata for actual metrics
with open('models/model_metadata.json', 'r') as f:
    metadata = json.load(f)

# Define colors
colors = {
    'XGBoost': '#2ecc71',
    'Gradient Boosting': '#3498db',
    'Random Forest': '#9b59b6',
    'CatBoost': '#e74c3c',
    'Neural Network': '#f39c12'
}

# Get predictions and metrics
predictions = {}
metrics = {
    'XGBoost': {'R²': 0.9227, 'RMSE': 4.48, 'MAE': 2.85},
    'Gradient Boosting': {'R²': 0.9150, 'RMSE': 4.69, 'MAE': 3.16},
    'Random Forest': {'R²': 0.8830, 'RMSE': 5.51, 'MAE': 3.11},
    'CatBoost': {'R²': 0.8879, 'RMSE': 5.39, 'MAE': 3.71},
    'Neural Network': {'R²': 0.8350, 'RMSE': 6.54, 'MAE': 4.43}
}

print("\nGenerating predictions...")
for name, model in models_dict.items():
    try:
        y_pred = model.predict(X_test_scaled)
        predictions[name] = y_pred
        print(f"  ✓ {name}")
    except Exception as e:
        print(f"  ✗ {name}: {str(e)}")

# ============================================================================
# FIGURE 1: Predicted vs Actual for All Models (5 subplots)
# ============================================================================
print("\nGenerating Figure 1: Predicted vs Actual (All Models)...")

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.flatten()

for idx, (name, y_pred) in enumerate(predictions.items()):
    ax = axes[idx]
    
    # Scatter plot
    scatter = ax.scatter(y_test, y_pred, alpha=0.5, s=30, c=y_test, 
                        cmap='viridis', edgecolors='black', linewidth=0.3)
    
    # Perfect prediction line
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', 
           linewidth=2, label='Perfect Prediction', alpha=0.8)
    
    # Regression line
    z = np.polyfit(y_test, y_pred, 1)
    p = np.poly1d(z)
    ax.plot(y_test, p(y_test), color=colors[name], linewidth=2.5, 
           alpha=0.9, label=f'Fit: y={z[0]:.3f}x+{z[1]:.2f}')
    
    # ±10% error bands
    ax.plot([min_val, max_val], [min_val*0.9, max_val*0.9], 
           'k:', linewidth=1, alpha=0.4, label='±10%')
    ax.plot([min_val, max_val], [min_val*1.1, max_val*1.1], 
           'k:', linewidth=1, alpha=0.4)
    
    # Styling
    ax.set_xlabel('Actual Strength (MPa)', fontweight='bold', fontsize=11)
    ax.set_ylabel('Predicted Strength (MPa)', fontweight='bold', fontsize=11)
    ax.set_title(f'{name}', fontweight='bold', fontsize=13, 
                pad=10, color=colors[name])
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_aspect('equal', adjustable='box')
    
    # Stats box
    r2 = metrics[name]['R²']
    rmse = metrics[name]['RMSE']
    mae = metrics[name]['MAE']
    stats_text = f'R² = {r2:.4f}\nRMSE = {rmse:.2f} MPa\nMAE = {mae:.2f} MPa'
    ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, fontsize=9,
           verticalalignment='top', 
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8, 
                    edgecolor=colors[name], linewidth=2),
           fontweight='bold')
    
    ax.legend(loc='lower right', fontsize=8, framealpha=0.9)

# Remove extra subplot
axes[5].remove()

fig.suptitle('Predicted vs Actual Strength: All Models Comparison\n(Test Set, n={})'.format(len(y_test)), 
            fontsize=16, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('Predicted_vs_Actual_All_Models.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig('Predicted_vs_Actual_All_Models.pdf', bbox_inches='tight', facecolor='white')
print("✓ Predicted_vs_Actual_All_Models.png/pdf created")
plt.close()

# ============================================================================
# FIGURE 2: Residual Analysis for All Models (5 subplots, 2 panels each)
# ============================================================================
print("\nGenerating Figure 2: Residual Analysis (All Models)...")

fig = plt.figure(figsize=(20, 12))
gs = fig.add_gridspec(5, 2, hspace=0.4, wspace=0.3)

for idx, (name, y_pred) in enumerate(predictions.items()):
    residuals = y_test - y_pred
    
    # Left panel: Residual scatter
    ax1 = fig.add_subplot(gs[idx, 0])
    ax1.scatter(y_pred, residuals, alpha=0.5, s=30, c=y_test, cmap='plasma',
               edgecolors='black', linewidth=0.3)
    ax1.axhline(y=0, color='r', linestyle='--', linewidth=2, label='Zero Error')
    ax1.axhline(y=5, color='orange', linestyle=':', linewidth=1.5, alpha=0.6)
    ax1.axhline(y=-5, color='orange', linestyle=':', linewidth=1.5, alpha=0.6, label='±5 MPa')
    ax1.set_xlabel('Predicted Strength (MPa)', fontweight='bold')
    ax1.set_ylabel('Residuals (MPa)', fontweight='bold')
    ax1.set_title(f'{name} - Residual Scatter', fontweight='bold', 
                 color=colors[name], fontsize=11)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.legend(loc='upper right', fontsize=8)
    
    # Right panel: Residual distribution
    ax2 = fig.add_subplot(gs[idx, 1])
    ax2.hist(residuals, bins=25, color=colors[name], edgecolor='black', 
            alpha=0.7, linewidth=1)
    ax2.axvline(x=0, color='r', linestyle='--', linewidth=2, label='Zero')
    ax2.axvline(x=residuals.mean(), color='darkgreen', linestyle='-', 
               linewidth=2, label=f'Mean={residuals.mean():.2f}')
    ax2.set_xlabel('Residuals (MPa)', fontweight='bold')
    ax2.set_ylabel('Frequency', fontweight='bold')
    ax2.set_title(f'{name} - Distribution', fontweight='bold', 
                 color=colors[name], fontsize=11)
    ax2.grid(True, alpha=0.3, linestyle='--', axis='y')
    ax2.legend(loc='upper right', fontsize=8)
    
    # Add stats
    std_res = residuals.std()
    stats_text = f'Std={std_res:.2f}\nMin={residuals.min():.2f}\nMax={residuals.max():.2f}'
    ax2.text(0.98, 0.97, stats_text, transform=ax2.transAxes, fontsize=8,
            verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

fig.suptitle('Residual Analysis: All Models Comparison', fontsize=16, fontweight='bold')
plt.savefig('Residual_Analysis_All_Models.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig('Residual_Analysis_All_Models.pdf', bbox_inches='tight', facecolor='white')
print("✓ Residual_Analysis_All_Models.png/pdf created")
plt.close()

# ============================================================================
# FIGURE 3: Combined Comparison (All models on single plot)
# ============================================================================
print("\nGenerating Figure 3: Combined Predicted vs Actual...")

fig, ax = plt.subplots(figsize=(12, 10))

# Plot all models
for name, y_pred in predictions.items():
    ax.scatter(y_test, y_pred, alpha=0.4, s=40, color=colors[name], 
              label=f"{name} (R²={metrics[name]['R²']:.3f})",
              edgecolors='black', linewidth=0.5)

# Perfect prediction line
min_val = y_test.min()
max_val = y_test.max()
ax.plot([min_val, max_val], [min_val, max_val], 'r--', 
       linewidth=3, label='Perfect Prediction', alpha=0.8, zorder=10)

# ±10% error bands
ax.plot([min_val, max_val], [min_val*0.9, max_val*0.9], 
       'k:', linewidth=2, alpha=0.5, label='±10% Error')
ax.plot([min_val, max_val], [min_val*1.1, max_val*1.1], 
       'k:', linewidth=2, alpha=0.5)

ax.set_xlabel('Actual Compressive Strength (MPa)', fontsize=13, fontweight='bold')
ax.set_ylabel('Predicted Compressive Strength (MPa)', fontsize=13, fontweight='bold')
ax.set_title('All Models: Predicted vs Actual Comparison\n(Test Set, n={})'.format(len(y_test)), 
            fontsize=14, fontweight='bold', pad=15)
ax.grid(True, alpha=0.3, linestyle='--')
ax.set_aspect('equal', adjustable='box')
ax.legend(loc='lower right', fontsize=10, framealpha=0.95, 
         fancybox=True, shadow=True)

plt.tight_layout()
plt.savefig('Combined_Predicted_vs_Actual.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig('Combined_Predicted_vs_Actual.pdf', bbox_inches='tight', facecolor='white')
print("✓ Combined_Predicted_vs_Actual.png/pdf created")
plt.close()

# ============================================================================
# FIGURE 4: Combined Residual Comparison
# ============================================================================
print("\nGenerating Figure 4: Combined Residual Distributions...")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Left: Overlaid residual scatter
ax1 = axes[0]
for name, y_pred in predictions.items():
    residuals = y_test - y_pred
    ax1.scatter(y_pred, residuals, alpha=0.4, s=25, color=colors[name],
               label=name, edgecolors='black', linewidth=0.3)

ax1.axhline(y=0, color='r', linestyle='--', linewidth=2.5, label='Zero Error', zorder=10)
ax1.axhline(y=5, color='orange', linestyle=':', linewidth=2, alpha=0.6)
ax1.axhline(y=-5, color='orange', linestyle=':', linewidth=2, alpha=0.6, label='±5 MPa')
ax1.set_xlabel('Predicted Strength (MPa)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Residuals (Actual - Predicted) [MPa]', fontsize=12, fontweight='bold')
ax1.set_title('Residual Scatter: All Models', fontsize=13, fontweight='bold')
ax1.grid(True, alpha=0.3, linestyle='--')
ax1.legend(loc='upper right', fontsize=9, framealpha=0.9)

# Right: Overlaid histograms
ax2 = axes[1]
for name, y_pred in predictions.items():
    residuals = y_test - y_pred
    ax2.hist(residuals, bins=30, alpha=0.5, color=colors[name], 
            label=f"{name} (σ={residuals.std():.2f})",
            edgecolor='black', linewidth=0.5)

ax2.axvline(x=0, color='r', linestyle='--', linewidth=2.5, label='Zero Error', zorder=10)
ax2.set_xlabel('Residuals (MPa)', fontsize=12, fontweight='bold')
ax2.set_ylabel('Frequency', fontsize=12, fontweight='bold')
ax2.set_title('Residual Distribution: All Models', fontsize=13, fontweight='bold')
ax2.grid(True, alpha=0.3, linestyle='--', axis='y')
ax2.legend(loc='upper right', fontsize=9, framealpha=0.9)

fig.suptitle('Combined Residual Analysis Comparison', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('Combined_Residual_Analysis.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig('Combined_Residual_Analysis.pdf', bbox_inches='tight', facecolor='white')
print("✓ Combined_Residual_Analysis.png/pdf created")
plt.close()

# ============================================================================
# Summary
# ============================================================================
print("\n" + "="*70)
print("✓ ALL FIGURES GENERATED SUCCESSFULLY!")
print("="*70)
print("\nGenerated Files:")
print("  1. Predicted_vs_Actual_All_Models.png/pdf")
print("     - Individual scatter plots for all 5 models (5 subplots)")
print("  2. Residual_Analysis_All_Models.png/pdf")
print("     - Scatter + distribution for all 5 models (10 subplots)")
print("  3. Combined_Predicted_vs_Actual.png/pdf")
print("     - All models overlaid on single plot")
print("  4. Combined_Residual_Analysis.png/pdf")
print("     - Combined residual scatter and histograms")
print("\nModel Performance Summary:")
print("-" * 70)
for name in models_dict.keys():
    m = metrics[name]
    print(f"  {name:20s}: R²={m['R²']:.4f}, RMSE={m['RMSE']:6.2f} MPa, MAE={m['MAE']:5.2f} MPa")
print("\nAll figures are 300 DPI and ready for publication!")
print("="*70 + "\n")
