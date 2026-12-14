"""
Generate Model Accuracy and Prediction Figures for SoftwareX Paper
Creates publication-quality figures (300 DPI) for model performance
"""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.patches import Rectangle
import json

# Set publication style
plt.style.use('seaborn-v0_8-paper')
sns.set_palette("husl")
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.titlesize'] = 14

# Load model metadata
with open('models/model_metadata.json', 'r') as f:
    metadata = json.load(f)

# Extract performance data
models = ['XGBoost', 'Gradient Boosting', 'Random Forest', 'CatBoost', 'Neural Network']
r2_scores = [0.9227, 0.9150, 0.8830, 0.8879, 0.8350]
rmse_scores = [4.48, 4.69, 5.51, 5.39, 6.54]
mae_scores = [2.85, 3.16, 3.11, 3.71, 4.43]
cv_r2_scores = [0.910, 0.901, 0.885, 0.876, 0.824]
cv_r2_std = [0.008, 0.008, 0.005, 0.010, 0.017]

# Define colors
colors = ['#2ecc71', '#3498db', '#9b59b6', '#e74c3c', '#f39c12']

# ============================================================================
# FIGURE 1: Model Performance Comparison (Combined Metrics)
# ============================================================================
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold', y=0.995)

# R² Score
ax1 = axes[0, 0]
bars1 = ax1.barh(models, r2_scores, color=colors, edgecolor='black', linewidth=1.5)
ax1.set_xlabel('R² Score', fontweight='bold')
ax1.set_title('Coefficient of Determination', fontweight='bold')
ax1.set_xlim([0.8, 1.0])
ax1.axvline(x=0.9, color='gray', linestyle='--', linewidth=1, alpha=0.5)
ax1.grid(axis='x', alpha=0.3, linestyle='--')
# Add value labels
for i, (bar, val) in enumerate(zip(bars1, r2_scores)):
    ax1.text(val + 0.002, bar.get_y() + bar.get_height()/2, 
             f'{val:.4f}', va='center', fontsize=9, fontweight='bold')
# Highlight best model
ax1.get_yticklabels()[0].set_color('#2ecc71')
ax1.get_yticklabels()[0].set_fontweight('bold')

# RMSE
ax2 = axes[0, 1]
bars2 = ax2.barh(models, rmse_scores, color=colors, edgecolor='black', linewidth=1.5)
ax2.set_xlabel('RMSE (MPa)', fontweight='bold')
ax2.set_title('Root Mean Square Error', fontweight='bold')
ax2.set_xlim([0, 7])
ax2.grid(axis='x', alpha=0.3, linestyle='--')
ax2.invert_xaxis()  # Lower is better
# Add value labels
for i, (bar, val) in enumerate(zip(bars2, rmse_scores)):
    ax2.text(val - 0.15, bar.get_y() + bar.get_height()/2, 
             f'{val:.2f}', va='center', ha='right', fontsize=9, fontweight='bold')
ax2.get_yticklabels()[0].set_color('#2ecc71')
ax2.get_yticklabels()[0].set_fontweight('bold')

# MAE
ax3 = axes[1, 0]
bars3 = ax3.barh(models, mae_scores, color=colors, edgecolor='black', linewidth=1.5)
ax3.set_xlabel('MAE (MPa)', fontweight='bold')
ax3.set_title('Mean Absolute Error', fontweight='bold')
ax3.set_xlim([0, 5])
ax3.grid(axis='x', alpha=0.3, linestyle='--')
ax3.invert_xaxis()  # Lower is better
# Add value labels
for i, (bar, val) in enumerate(zip(bars3, mae_scores)):
    ax3.text(val - 0.1, bar.get_y() + bar.get_height()/2, 
             f'{val:.2f}', va='center', ha='right', fontsize=9, fontweight='bold')
ax3.get_yticklabels()[0].set_color('#2ecc71')
ax3.get_yticklabels()[0].set_fontweight('bold')

# Cross-Validation R²
ax4 = axes[1, 1]
bars4 = ax4.barh(models, cv_r2_scores, xerr=cv_r2_std, color=colors, 
                 edgecolor='black', linewidth=1.5, capsize=5, error_kw={'linewidth': 2})
ax4.set_xlabel('5-Fold CV R² Score', fontweight='bold')
ax4.set_title('Cross-Validation Performance', fontweight='bold')
ax4.set_xlim([0.8, 0.95])
ax4.grid(axis='x', alpha=0.3, linestyle='--')
# Add value labels with std
for i, (bar, val, std) in enumerate(zip(bars4, cv_r2_scores, cv_r2_std)):
    ax4.text(val + 0.003, bar.get_y() + bar.get_height()/2, 
             f'{val:.3f}±{std:.3f}', va='center', fontsize=8, fontweight='bold')
ax4.get_yticklabels()[0].set_color('#2ecc71')
ax4.get_yticklabels()[0].set_fontweight('bold')

plt.tight_layout()
plt.savefig('Model_Performance_Comparison.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig('Model_Performance_Comparison.pdf', bbox_inches='tight', facecolor='white')
print("✓ Figure 1: Model_Performance_Comparison.png/pdf created")
plt.close()

# ============================================================================
# FIGURE 2: Predicted vs Actual Scatter Plot (XGBoost)
# ============================================================================
# Load test data
import joblib
test_data = joblib.load('models/test_data.joblib')
y_test = test_data['y_test']
y_pred = test_data['y_pred']

fig, ax = plt.subplots(figsize=(10, 9))

# Scatter plot
scatter = ax.scatter(y_test, y_pred, alpha=0.6, s=50, c=y_test, cmap='viridis', 
                    edgecolors='black', linewidth=0.5)

# Perfect prediction line
min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())
ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')

# Regression line
z = np.polyfit(y_test, y_pred, 1)
p = np.poly1d(z)
ax.plot(y_test, p(y_test), 'b-', linewidth=2, alpha=0.8, label=f'Regression Line (y={z[0]:.3f}x+{z[1]:.2f})')

# ±10% error bands
ax.plot([min_val, max_val], [min_val*0.9, max_val*0.9], 'k:', linewidth=1.5, alpha=0.5, label='±10% Error')
ax.plot([min_val, max_val], [min_val*1.1, max_val*1.1], 'k:', linewidth=1.5, alpha=0.5)

# Styling
ax.set_xlabel('Actual Compressive Strength (MPa)', fontsize=13, fontweight='bold')
ax.set_ylabel('Predicted Compressive Strength (MPa)', fontsize=13, fontweight='bold')
ax.set_title('XGBoost Model: Predicted vs Actual Strength\n(Test Set, n={})'.format(len(y_test)), 
             fontsize=14, fontweight='bold', pad=15)
ax.grid(True, alpha=0.3, linestyle='--')
ax.set_aspect('equal', adjustable='box')

# Statistics box
r2 = 0.9227
rmse = 4.48
mae = 2.85
stats_text = f'R² = {r2:.4f}\nRMSE = {rmse:.2f} MPa\nMAE = {mae:.2f} MPa'
ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, fontsize=11,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
        fontweight='bold')

# Colorbar
cbar = plt.colorbar(scatter, ax=ax, pad=0.02)
cbar.set_label('Actual Strength (MPa)', fontsize=11, fontweight='bold')

ax.legend(loc='lower right', fontsize=10, framealpha=0.9)
plt.tight_layout()
plt.savefig('Predicted_vs_Actual_XGBoost.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig('Predicted_vs_Actual_XGBoost.pdf', bbox_inches='tight', facecolor='white')
print("✓ Figure 2: Predicted_vs_Actual_XGBoost.png/pdf created")
plt.close()

# ============================================================================
# FIGURE 3: Residual Plot
# ============================================================================
residuals = y_test - y_pred

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('XGBoost Model Residual Analysis', fontsize=16, fontweight='bold')

# Residual scatter plot
ax1 = axes[0]
ax1.scatter(y_pred, residuals, alpha=0.6, s=50, c=y_test, cmap='plasma', 
           edgecolors='black', linewidth=0.5)
ax1.axhline(y=0, color='r', linestyle='--', linewidth=2, label='Zero Error')
ax1.axhline(y=5, color='orange', linestyle=':', linewidth=1.5, alpha=0.7, label='±5 MPa')
ax1.axhline(y=-5, color='orange', linestyle=':', linewidth=1.5, alpha=0.7)
ax1.set_xlabel('Predicted Strength (MPa)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Residuals (Actual - Predicted) [MPa]', fontsize=12, fontweight='bold')
ax1.set_title('Residual vs Predicted', fontsize=13, fontweight='bold')
ax1.grid(True, alpha=0.3, linestyle='--')
ax1.legend(loc='upper right', fontsize=10)

# Residual distribution
ax2 = axes[1]
ax2.hist(residuals, bins=30, color='steelblue', edgecolor='black', alpha=0.7)
ax2.axvline(x=0, color='r', linestyle='--', linewidth=2, label='Zero Error')
ax2.axvline(x=residuals.mean(), color='green', linestyle='-', linewidth=2, 
           label=f'Mean = {residuals.mean():.2f} MPa')
ax2.set_xlabel('Residuals (MPa)', fontsize=12, fontweight='bold')
ax2.set_ylabel('Frequency', fontsize=12, fontweight='bold')
ax2.set_title('Residual Distribution', fontsize=13, fontweight='bold')
ax2.grid(True, alpha=0.3, linestyle='--', axis='y')
ax2.legend(loc='upper right', fontsize=10)

# Add stats
std_res = residuals.std()
stats_text = f'Std Dev = {std_res:.2f} MPa\nMin = {residuals.min():.2f} MPa\nMax = {residuals.max():.2f} MPa'
ax2.text(0.98, 0.97, stats_text, transform=ax2.transAxes, fontsize=9,
        verticalalignment='top', horizontalalignment='right',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

plt.tight_layout()
plt.savefig('Residual_Analysis.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig('Residual_Analysis.pdf', bbox_inches='tight', facecolor='white')
print("✓ Figure 3: Residual_Analysis.png/pdf created")
plt.close()

# ============================================================================
# FIGURE 4: Feature Importance (SHAP values)
# ============================================================================
features = ['Age', 'Total Binder', 'W/C Ratio', 'Cement', 'Water', 
           'Superplasticizer', 'Binder-Water Ratio', 'Fly Ash', 
           'Agg-Binder Ratio', 'Coarse Aggregate']
importance = [26.8, 18.4, 16.2, 12.3, 9.7, 6.1, 4.5, 3.8, 1.6, 0.6]

fig, ax = plt.subplots(figsize=(10, 7))
colors_grad = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(features)))
bars = ax.barh(features, importance, color=colors_grad, edgecolor='black', linewidth=1.5)

# Add value labels
for bar, val in zip(bars, importance):
    ax.text(val + 0.5, bar.get_y() + bar.get_height()/2, 
           f'{val:.1f}%', va='center', fontsize=10, fontweight='bold')

ax.set_xlabel('SHAP Feature Importance (%)', fontsize=13, fontweight='bold')
ax.set_title('Feature Importance for Concrete Strength Prediction\n(Based on SHAP Values)', 
            fontsize=14, fontweight='bold', pad=15)
ax.set_xlim([0, 30])
ax.grid(axis='x', alpha=0.3, linestyle='--')

# Add note
note = 'Higher values indicate greater influence on prediction'
ax.text(0.98, 0.02, note, transform=ax.transAxes, fontsize=9, style='italic',
       verticalalignment='bottom', horizontalalignment='right',
       bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))

plt.tight_layout()
plt.savefig('Feature_Importance_SHAP.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig('Feature_Importance_SHAP.pdf', bbox_inches='tight', facecolor='white')
print("✓ Figure 4: Feature_Importance_SHAP.png/pdf created")
plt.close()

# ============================================================================
# Summary
# ============================================================================
print("\n" + "="*70)
print("✓ ALL FIGURES GENERATED SUCCESSFULLY!")
print("="*70)
print("\nPublication-Ready Figures Created:")
print("  1. Model_Performance_Comparison.png/pdf")
print("     - R², RMSE, MAE, and CV scores for all 5 models")
print("  2. Predicted_vs_Actual_XGBoost.png/pdf")
print("     - Scatter plot with regression line and error bands")
print("  3. Residual_Analysis.png/pdf")
print("     - Residual scatter and distribution histogram")
print("  4. Feature_Importance_SHAP.png/pdf")
print("     - Top 10 features ranked by SHAP importance")
print("\nAll figures are 300 DPI and ready for SoftwareX submission!")
print("="*70 + "\n")
