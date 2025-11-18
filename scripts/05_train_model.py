"""
Phase 4: Model Training with Proper Validation
Multiple models with cross-validation, no overfitting!
Authors: Sheryar & Shamoon Waheed
"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import cross_val_score, learning_curve
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("PHASE 4: MODEL TRAINING")
print("="*80)

# Paths
DATA_PROCESSED = Path('data/processed')
MODELS_DIR = Path('models')
REPORTS_DIR = Path('data/reports')

# ============================================================================
# 1. LOAD PREPROCESSED DATA
# ============================================================================

print("\n📂 Loading preprocessed data...")

train_df = pd.read_csv(DATA_PROCESSED / 'train_data.csv')
val_df = pd.read_csv(DATA_PROCESSED / 'val_data.csv')
test_df = pd.read_csv(DATA_PROCESSED / 'test_data.csv')

print(f"✓ Train: {len(train_df):,} samples")
print(f"✓ Validation: {len(val_df):,} samples")
print(f"✓ Test: {len(test_df):,} samples")

# Load feature names
with open(MODELS_DIR / 'feature_names.json', 'r') as f:
    feature_info = json.load(f)

feature_names = feature_info['numerical_features']
target_name = feature_info['target']

print(f"\n📊 Features ({len(feature_names)}): {feature_names}")
print(f"🎯 Target: {target_name}")

# Separate features and target
X_train = train_df[feature_names].values
y_train = train_df[target_name].values

X_val = val_df[feature_names].values
y_val = val_df[target_name].values

X_test = test_df[feature_names].values
y_test = test_df[target_name].values

print(f"\n✓ Data shapes:")
print(f"   X_train: {X_train.shape}, y_train: {y_train.shape}")
print(f"   X_val: {X_val.shape}, y_val: {y_val.shape}")
print(f"   X_test: {X_test.shape}, y_test: {y_test.shape}")

# ============================================================================
# 2. DEFINE MODELS
# ============================================================================

print("\n" + "="*80)
print("🤖 DEFINING MODELS")
print("="*80)

models = {
    'Linear Regression': LinearRegression(),
    
    'Ridge Regression': Ridge(alpha=1.0, random_state=42),
    
    'Lasso Regression': Lasso(alpha=0.1, random_state=42),
    
    'Random Forest': RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    ),
    
    'Gradient Boosting': GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        min_samples_split=10,
        random_state=42
    )
}

print(f"\n📋 Models to train: {len(models)}")
for name in models.keys():
    print(f"   - {name}")

# ============================================================================
# 3. TRAIN AND EVALUATE MODELS
# ============================================================================

print("\n" + "="*80)
print("🔄 TRAINING MODELS")
print("="*80)

results = {}

for name, model in models.items():
    print(f"\n{'='*80}")
    print(f"Training: {name}")
    print(f"{'='*80}")
    
    # Train
    print("   Fitting model...")
    model.fit(X_train, y_train)
    
    # Predictions
    y_train_pred = model.predict(X_train)
    y_val_pred = model.predict(X_val)
    y_test_pred = model.predict(X_test)
    
    # Metrics
    train_r2 = r2_score(y_train, y_train_pred)
    val_r2 = r2_score(y_val, y_val_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    
    train_mae = mean_absolute_error(y_train, y_train_pred)
    val_mae = mean_absolute_error(y_val, y_val_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    
    # Cross-validation on training data
    print("   Running 5-fold cross-validation...")
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, 
                                scoring='r2', n_jobs=-1)
    cv_mean = cv_scores.mean()
    cv_std = cv_scores.std()
    
    # Store results
    results[name] = {
        'model': model,
        'train_r2': train_r2,
        'val_r2': val_r2,
        'test_r2': test_r2,
        'train_mae': train_mae,
        'val_mae': val_mae,
        'test_mae': test_mae,
        'train_rmse': train_rmse,
        'val_rmse': val_rmse,
        'test_rmse': test_rmse,
        'cv_mean': cv_mean,
        'cv_std': cv_std,
        'predictions': {
            'train': y_train_pred,
            'val': y_val_pred,
            'test': y_test_pred
        }
    }
    
    # Print results
    print(f"\n   Results:")
    print(f"      R² - Train: {train_r2:.4f}, Val: {val_r2:.4f}, Test: {test_r2:.4f}")
    print(f"      MAE - Train: {train_mae:.2f}, Val: {val_mae:.2f}, Test: {test_mae:.2f}")
    print(f"      RMSE - Train: {train_rmse:.2f}, Val: {val_rmse:.2f}, Test: {test_rmse:.2f}")
    print(f"      CV R² - Mean: {cv_mean:.4f} ± {cv_std:.4f}")
    
    # Check for overfitting
    overfit_gap = train_r2 - val_r2
    if overfit_gap > 0.1:
        print(f"      ⚠️ WARNING: Possible overfitting (gap: {overfit_gap:.4f})")
    else:
        print(f"      ✓ Good generalization (gap: {overfit_gap:.4f})")

print("\n" + "="*80)
print("✅ ALL MODELS TRAINED!")
print("="*80)

# ============================================================================
# 4. MODEL COMPARISON
# ============================================================================

print("\n" + "="*80)
print("📊 MODEL COMPARISON")
print("="*80)

# Create comparison table
comparison_df = pd.DataFrame({
    'Model': list(results.keys()),
    'Train R²': [results[m]['train_r2'] for m in results.keys()],
    'Val R²': [results[m]['val_r2'] for m in results.keys()],
    'Test R²': [results[m]['test_r2'] for m in results.keys()],
    'Val MAE': [results[m]['val_mae'] for m in results.keys()],
    'Test MAE': [results[m]['test_mae'] for m in results.keys()],
    'CV R² Mean': [results[m]['cv_mean'] for m in results.keys()],
    'CV R² Std': [results[m]['cv_std'] for m in results.keys()],
})

print("\n" + comparison_df.to_string(index=False))

# Select best model based on validation R²
best_model_name = comparison_df.loc[comparison_df['Val R²'].idxmax(), 'Model']
best_model_result = results[best_model_name]

print(f"\n🏆 BEST MODEL: {best_model_name}")
print(f"   Validation R²: {best_model_result['val_r2']:.4f}")
print(f"   Test R²: {best_model_result['test_r2']:.4f}")
print(f"   Test MAE: {best_model_result['test_mae']:.2f} kcal")
print(f"   Test RMSE: {best_model_result['test_rmse']:.2f} kcal")

# ============================================================================
# 5. FEATURE IMPORTANCE (for tree-based models)
# ============================================================================

print("\n" + "="*80)
print("📈 FEATURE IMPORTANCE")
print("="*80)

best_model = best_model_result['model']

if hasattr(best_model, 'feature_importances_'):
    importances = best_model.feature_importances_
    feature_imp_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values('Importance', ascending=False)
    
    print("\n" + feature_imp_df.to_string(index=False))
    
    # Save feature importance
    feature_imp_df.to_csv(REPORTS_DIR / 'feature_importance.csv', index=False)
elif hasattr(best_model, 'coef_'):
    coefficients = best_model.coef_
    feature_imp_df = pd.DataFrame({
        'Feature': feature_names,
        'Coefficient': coefficients
    }).sort_values('Coefficient', ascending=False, key=abs)
    
    print("\n" + feature_imp_df.to_string(index=False))
    feature_imp_df.to_csv(REPORTS_DIR / 'feature_coefficients.csv', index=False)

# ============================================================================
# 6. CREATE VISUALIZATIONS
# ============================================================================

print("\n" + "="*80)
print("📊 CREATING VISUALIZATIONS")
print("="*80)

fig = plt.figure(figsize=(20, 12))

# Plot 1: Model Comparison (R² scores)
ax1 = plt.subplot(3, 3, 1)
x_pos = np.arange(len(comparison_df))
colors = ['green' if m == best_model_name else 'skyblue' for m in comparison_df['Model']]
bars = ax1.bar(x_pos, comparison_df['Val R²'], color=colors, edgecolor='black')
ax1.set_xticks(x_pos)
ax1.set_xticklabels(comparison_df['Model'], rotation=45, ha='right')
ax1.set_ylabel('R² Score')
ax1.set_title('Model Comparison (Validation R²)', fontweight='bold')
ax1.grid(axis='y', alpha=0.3)
for i, (bar, val) in enumerate(zip(bars, comparison_df['Val R²'])):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
             f'{val:.4f}', ha='center', va='bottom', fontsize=9)

# Plot 2: MAE Comparison
ax2 = plt.subplot(3, 3, 2)
bars = ax2.bar(x_pos, comparison_df['Test MAE'], color=colors, edgecolor='black')
ax2.set_xticks(x_pos)
ax2.set_xticklabels(comparison_df['Model'], rotation=45, ha='right')
ax2.set_ylabel('MAE (kcal)')
ax2.set_title('Model Comparison (Test MAE)', fontweight='bold')
ax2.grid(axis='y', alpha=0.3)

# Plot 3: Actual vs Predicted (Best Model)
ax3 = plt.subplot(3, 3, 3)
y_test_pred = best_model_result['predictions']['test']
ax3.scatter(y_test, y_test_pred, alpha=0.5, s=20)
ax3.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
         'r--', lw=2, label='Perfect Prediction')
ax3.set_xlabel('Actual Calories')
ax3.set_ylabel('Predicted Calories')
ax3.set_title(f'{best_model_name}: Actual vs Predicted\nTest R²={best_model_result["test_r2"]:.4f}',
              fontweight='bold')
ax3.legend()
ax3.grid(alpha=0.3)

# Plot 4: Residuals
ax4 = plt.subplot(3, 3, 4)
residuals = y_test - y_test_pred
ax4.scatter(y_test_pred, residuals, alpha=0.5, s=20)
ax4.axhline(y=0, color='r', linestyle='--', lw=2)
ax4.set_xlabel('Predicted Calories')
ax4.set_ylabel('Residuals')
ax4.set_title('Residual Plot', fontweight='bold')
ax4.grid(alpha=0.3)

# Plot 5: Residual Distribution
ax5 = plt.subplot(3, 3, 5)
ax5.hist(residuals, bins=50, edgecolor='black', alpha=0.7, color='skyblue')
ax5.axvline(x=0, color='r', linestyle='--', lw=2)
ax5.set_xlabel('Residuals (kcal)')
ax5.set_ylabel('Frequency')
ax5.set_title(f'Residual Distribution\nMean: {residuals.mean():.2f} kcal',
              fontweight='bold')
ax5.grid(alpha=0.3)

# Plot 6: Feature Importance
ax6 = plt.subplot(3, 3, 6)
if hasattr(best_model, 'feature_importances_'):
    sorted_idx = np.argsort(importances)
    pos = np.arange(sorted_idx.shape[0])
    ax6.barh(pos, importances[sorted_idx], color='lightgreen', edgecolor='black')
    ax6.set_yticks(pos)
    ax6.set_yticklabels(np.array(feature_names)[sorted_idx])
    ax6.set_xlabel('Importance')
    ax6.set_title('Feature Importance', fontweight='bold')
    ax6.grid(axis='x', alpha=0.3)

# Plot 7: Train vs Val vs Test R²
ax7 = plt.subplot(3, 3, 7)
metrics = ['Train R²', 'Val R²', 'Test R²']
best_scores = [best_model_result['train_r2'], 
               best_model_result['val_r2'],
               best_model_result['test_r2']]
bars = ax7.bar(metrics, best_scores, color=['skyblue', 'orange', 'green'], 
               edgecolor='black')
ax7.set_ylabel('R² Score')
ax7.set_title(f'{best_model_name}: Performance Across Splits', fontweight='bold')
ax7.grid(axis='y', alpha=0.3)
for bar, score in zip(bars, best_scores):
    ax7.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
             f'{score:.4f}', ha='center', va='bottom')

# Plot 8: Learning Curve (if time permits)
ax8 = plt.subplot(3, 3, 8)
try:
    train_sizes, train_scores, val_scores = learning_curve(
        best_model, X_train[:5000], y_train[:5000], cv=3,
        train_sizes=np.linspace(0.1, 1.0, 10),
        scoring='r2', n_jobs=-1
    )
    
    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    val_mean = val_scores.mean(axis=1)
    val_std = val_scores.std(axis=1)
    
    ax8.plot(train_sizes, train_mean, label='Training score', color='blue')
    ax8.fill_between(train_sizes, train_mean - train_std, train_mean + train_std,
                     alpha=0.1, color='blue')
    ax8.plot(train_sizes, val_mean, label='Validation score', color='orange')
    ax8.fill_between(train_sizes, val_mean - val_std, val_mean + val_std,
                     alpha=0.1, color='orange')
    ax8.set_xlabel('Training Size')
    ax8.set_ylabel('R² Score')
    ax8.set_title('Learning Curve', fontweight='bold')
    ax8.legend(loc='lower right')
    ax8.grid(alpha=0.3)
except:
    ax8.text(0.5, 0.5, 'Learning curve\nskipped\n(too time-consuming)',
             ha='center', va='center', fontsize=12)
    ax8.axis('off')

# Plot 9: Error Distribution by Range
ax9 = plt.subplot(3, 3, 9)
error_pct = np.abs(residuals) / y_test * 100
bins = [0, 10, 20, 30, 50, 100]
labels = ['<10%', '10-20%', '20-30%', '30-50%', '>50%']
error_dist = pd.cut(error_pct, bins=bins, labels=labels).value_counts()
ax9.bar(error_dist.index, error_dist.values, color='coral', edgecolor='black')
ax9.set_ylabel('Count')
ax9.set_title('Prediction Error Distribution', fontweight='bold')
ax9.grid(axis='y', alpha=0.3)

plt.tight_layout()
viz_path = REPORTS_DIR / 'model_training_results.png'
plt.savefig(viz_path, dpi=300, bbox_inches='tight')
print(f"✓ Saved: {viz_path}")

plt.close()

# ============================================================================
# 7. SAVE BEST MODEL
# ============================================================================

print("\n" + "="*80)
print("💾 SAVING BEST MODEL")
print("="*80)

# Save model
model_path = MODELS_DIR / 'best_model.pkl'
joblib.dump(best_model, model_path)
print(f"✓ Model saved: {model_path}")

# Save metadata
metadata = {
    'model_name': best_model_name,
    'model_type': str(type(best_model).__name__),
    'train_r2': float(best_model_result['train_r2']),
    'val_r2': float(best_model_result['val_r2']),
    'test_r2': float(best_model_result['test_r2']),
    'test_mae': float(best_model_result['test_mae']),
    'test_rmse': float(best_model_result['test_rmse']),
    'cv_mean': float(best_model_result['cv_mean']),
    'cv_std': float(best_model_result['cv_std']),
    'features': feature_names,
    'n_features': len(feature_names),
    'train_samples': len(X_train),
    'all_models_comparison': comparison_df.to_dict('records')
}

metadata_path = MODELS_DIR / 'model_metadata.json'
with open(metadata_path, 'w', encoding='utf-8') as f:
    json.dump(metadata, f, indent=2)
print(f"✓ Metadata saved: {metadata_path}")

# ============================================================================
# 8. GENERATE TRAINING REPORT
# ============================================================================

print("\n" + "="*80)
print("📄 GENERATING TRAINING REPORT")
print("="*80)

report_path = REPORTS_DIR / 'training_report.txt'

with open(report_path, 'w', encoding='utf-8') as f:
    f.write("="*80 + "\n")
    f.write("MODEL TRAINING REPORT\n")
    f.write("Calorie Burn Prediction Project\n")
    f.write("Authors: Sheryar & Shamoon Waheed\n")
    f.write("="*80 + "\n\n")
    
    f.write("DATASET SUMMARY:\n")
    f.write("-"*80 + "\n")
    f.write(f"Training samples: {len(X_train):,}\n")
    f.write(f"Validation samples: {len(X_val):,}\n")
    f.write(f"Test samples: {len(X_test):,}\n")
    f.write(f"Features: {len(feature_names)}\n")
    f.write(f"Target: {target_name}\n\n")
    
    f.write("MODEL COMPARISON:\n")
    f.write("-"*80 + "\n")
    f.write(comparison_df.to_string(index=False))
    
    f.write("\n\nBEST MODEL:\n")
    f.write("-"*80 + "\n")
    f.write(f"Name: {best_model_name}\n")
    f.write(f"Type: {type(best_model).__name__}\n\n")
    
    f.write("Performance Metrics:\n")
    f.write(f"  Train R²: {best_model_result['train_r2']:.4f}\n")
    f.write(f"  Validation R²: {best_model_result['val_r2']:.4f}\n")
    f.write(f"  Test R²: {best_model_result['test_r2']:.4f}\n")
    f.write(f"  Cross-validation R²: {best_model_result['cv_mean']:.4f} ± {best_model_result['cv_std']:.4f}\n\n")
    
    f.write(f"  Test MAE: {best_model_result['test_mae']:.2f} kcal\n")
    f.write(f"  Test RMSE: {best_model_result['test_rmse']:.2f} kcal\n\n")
    
    overfit_gap = best_model_result['train_r2'] - best_model_result['val_r2']
    f.write(f"Overfitting Check:\n")
    f.write(f"  Train-Val gap: {overfit_gap:.4f}\n")
    if overfit_gap < 0.05:
        f.write("  Status: Excellent generalization\n")
    elif overfit_gap < 0.1:
        f.write("  Status: Good generalization\n")
    else:
        f.write("  Status: Possible overfitting\n")
    
    if hasattr(best_model, 'feature_importances_'):
        f.write("\n\nFEATURE IMPORTANCE:\n")
        f.write("-"*80 + "\n")
        f.write(feature_imp_df.to_string(index=False))
    elif hasattr(best_model, 'coef_'):
        f.write("\n\nFEATURE COEFFICIENTS:\n")
        f.write("-"*80 + "\n")
        f.write(feature_imp_df.to_string(index=False))
    
    f.write("\n\n" + "="*80 + "\n")
    f.write("END OF REPORT\n")
    f.write("="*80 + "\n")

print(f"✓ Report saved: {report_path}")

# ============================================================================
# 9. FINAL SUMMARY
# ============================================================================

print("\n" + "="*80)
print("✅ MODEL TRAINING COMPLETE!")
print("="*80)

print(f"\n🏆 Best Model: {best_model_name}")
print(f"   Test R²: {best_model_result['test_r2']:.4f} ({best_model_result['test_r2']*100:.2f}%)")
print(f"   Test MAE: ±{best_model_result['test_mae']:.2f} kcal")
print(f"   Generalization: {'GOOD' if overfit_gap < 0.1 else 'NEEDS IMPROVEMENT'}")

print(f"\n📁 Files Saved:")
print(f"   - {model_path}")
print(f"   - {metadata_path}")
print(f"   - {viz_path}")
print(f"   - {report_path}")

print(f"\n🚀 Next Step: Build Streamlit App")
print("   Command: streamlit run app/streamlit_app.py")