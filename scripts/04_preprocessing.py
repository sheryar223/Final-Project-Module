"""
Phase 3: Data Preprocessing & Feature Engineering
Prepare data for ML model training
Authors: Sheryar & Shamoon Waheed
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import json

print("="*80)
print("PHASE 3: DATA PREPROCESSING")
print("="*80)

# Paths
DATA_PATH = Path('data/raw/combined_calories.csv')
DATA_PROCESSED = Path('data/processed')
DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
MODELS_DIR = Path('models')
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================================
# 1. LOAD DATA
# ============================================================================

print("\n📂 Loading dataset...")
df = pd.read_csv(DATA_PATH)
print(f"✓ Loaded: {len(df):,} rows, {df.shape[1]} columns")

# ============================================================================
# 2. FEATURE ENGINEERING
# ============================================================================

print("\n" + "="*80)
print("🔧 FEATURE ENGINEERING")
print("="*80)

# Calculate BMI if not present
if 'BMI' not in df.columns:
    print("\n1️⃣ Calculating BMI...")
    df['BMI'] = df['Weight'] / (df['Height'] / 100) ** 2
    print(f"   Mean BMI: {df['BMI'].mean():.2f}")
    print(f"   Range: {df['BMI'].min():.2f} - {df['BMI'].max():.2f}")

# Calorie burn rate (calories per minute)
print("\n2️⃣ Calculating burn rate...")
df['Burn_Rate'] = df['Calories'] / df['Duration']
df['Burn_Rate'] = df['Burn_Rate'].replace([np.inf, -np.inf], np.nan)
df['Burn_Rate'].fillna(df['Burn_Rate'].median(), inplace=True)
print(f"   Mean burn rate: {df['Burn_Rate'].mean():.2f} kcal/min")

# Heart rate as % of max (220 - age)
print("\n3️⃣ Calculating HR percentage...")
df['Max_HR'] = 220 - df['Age']
df['HR_Percentage'] = (df['Heart_Rate'] / df['Max_HR']) * 100
print(f"   Mean HR%: {df['HR_Percentage'].mean():.1f}%")

# Body temp deviation from normal (37°C)
print("\n4️⃣ Calculating temp deviation...")
df['Temp_Deviation'] = df['Body_Temp'] - 37.0
print(f"   Mean deviation: {df['Temp_Deviation'].mean():.2f}°C")

# Age groups
print("\n5️⃣ Creating age categories...")
df['Age_Group'] = pd.cut(df['Age'], 
                         bins=[0, 25, 35, 50, 100],
                         labels=['Young', 'Adult', 'Middle', 'Senior'])
print(df['Age_Group'].value_counts())

# BMI categories
print("\n6️⃣ Creating BMI categories...")
df['BMI_Category'] = pd.cut(df['BMI'],
                            bins=[0, 18.5, 25, 30, 100],
                            labels=['Underweight', 'Normal', 'Overweight', 'Obese'])
print(df['BMI_Category'].value_counts())

# Workout intensity based on HR
print("\n7️⃣ Creating intensity categories...")
df['Intensity'] = pd.cut(df['HR_Percentage'],
                         bins=[0, 60, 75, 85, 100],
                         labels=['Light', 'Moderate', 'Vigorous', 'Maximum'])
print(df['Intensity'].value_counts())

print(f"\n✓ Total features now: {df.shape[1]}")

# ============================================================================
# 3. FEATURE SELECTION
# ============================================================================

print("\n" + "="*80)
print("🎯 FEATURE SELECTION")
print("="*80)

# Define features for model
numerical_features = [
    'Age', 'Height', 'Weight', 'Duration', 'Heart_Rate', 'Body_Temp',
    'BMI', 'Burn_Rate', 'Max_HR', 'HR_Percentage', 'Temp_Deviation'
]

categorical_features = [
    'Gender'
    # We'll add Age_Group, BMI_Category, Intensity as optional
]

target = 'Calories'

print(f"\n📊 Numerical features ({len(numerical_features)}):")
for feat in numerical_features:
    print(f"   - {feat}")

print(f"\n📊 Categorical features ({len(categorical_features)}):")
for feat in categorical_features:
    print(f"   - {feat}")

print(f"\n🎯 Target variable: {target}")

# ============================================================================
# 4. HANDLE MISSING VALUES
# ============================================================================

print("\n" + "="*80)
print("🧹 HANDLING MISSING VALUES")
print("="*80)

missing = df[numerical_features + categorical_features + [target]].isnull().sum()
if missing.sum() > 0:
    print("\nMissing values found:")
    print(missing[missing > 0])
    
    # Fill numerical with median
    for col in numerical_features:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].median(), inplace=True)
            print(f"   Filled {col} with median")
    
    # Fill categorical with mode
    for col in categorical_features:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].mode()[0], inplace=True)
            print(f"   Filled {col} with mode")
else:
    print("✓ No missing values!")

# ============================================================================
# 5. ENCODE CATEGORICAL FEATURES
# ============================================================================

print("\n" + "="*80)
print("🔢 ENCODING CATEGORICAL FEATURES")
print("="*80)

# Label encoding for Gender
print("\nEncoding Gender...")
label_encoder = LabelEncoder()
df['Gender_Encoded'] = label_encoder.fit_transform(df['Gender'])
print(f"   male → {label_encoder.transform(['male'])[0]}")
print(f"   female → {label_encoder.transform(['female'])[0]}")

# Save encoder
encoder_path = MODELS_DIR / 'label_encoder.pkl'
joblib.dump(label_encoder, encoder_path)
print(f"✓ Saved encoder: {encoder_path}")

# Update feature list
numerical_features.append('Gender_Encoded')
final_features = [f for f in numerical_features if f != 'Gender']

print(f"\n✓ Final feature count: {len(final_features)}")

# ============================================================================
# 6. OUTLIER HANDLING
# ============================================================================

print("\n" + "="*80)
print("🔍 OUTLIER HANDLING")
print("="*80)

def remove_outliers_iqr(data, column, threshold=1.5):
    """Remove outliers using IQR method"""
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - threshold * IQR
    upper_bound = Q3 + threshold * IQR
    
    outliers = ((data[column] < lower_bound) | (data[column] > upper_bound)).sum()
    data_cleaned = data[(data[column] >= lower_bound) & (data[column] <= upper_bound)]
    
    return data_cleaned, outliers

# Remove outliers from target variable only
print("\nRemoving outliers from Calories...")
df_clean, n_outliers = remove_outliers_iqr(df, 'Calories', threshold=3.0)
print(f"   Removed: {n_outliers:,} outliers ({n_outliers/len(df)*100:.2f}%)")
print(f"   Remaining: {len(df_clean):,} samples")

df = df_clean.copy()

# ============================================================================
# 7. TRAIN-VAL-TEST SPLIT
# ============================================================================

print("\n" + "="*80)
print("✂️ SPLITTING DATA")
print("="*80)

# Prepare X and y
X = df[final_features]
y = df[target]

print(f"\nFeature matrix X: {X.shape}")
print(f"Target vector y: {y.shape}")

# Split: 70% train, 15% validation, 15% test
print("\nSplitting strategy:")
print("   Train: 70%")
print("   Validation: 15%")
print("   Test: 15%")

# First split: 70% train, 30% temp
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=42, shuffle=True
)

# Second split: 15% validation, 15% test (from 30% temp)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, shuffle=True
)

print(f"\n✓ Train set: {len(X_train):,} samples ({len(X_train)/len(df)*100:.1f}%)")
print(f"✓ Validation set: {len(X_val):,} samples ({len(X_val)/len(df)*100:.1f}%)")
print(f"✓ Test set: {len(X_test):,} samples ({len(X_test)/len(df)*100:.1f}%)")

# ============================================================================
# 8. FEATURE SCALING
# ============================================================================

print("\n" + "="*80)
print("⚖️ FEATURE SCALING")
print("="*80)

print("\nApplying StandardScaler (zero mean, unit variance)...")

scaler = StandardScaler()

# Fit on training data only!
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

print("✓ Training data scaled (fit + transform)")
print("✓ Validation data scaled (transform only)")
print("✓ Test data scaled (transform only)")

# Save scaler
scaler_path = MODELS_DIR / 'scaler.pkl'
joblib.dump(scaler, scaler_path)
print(f"\n✓ Saved scaler: {scaler_path}")

# Verify scaling
print(f"\nScaling verification:")
print(f"   Train mean: {X_train_scaled.mean():.6f} (should be ~0)")
print(f"   Train std: {X_train_scaled.std():.6f} (should be ~1)")

# ============================================================================
# 9. SAVE PROCESSED DATA
# ============================================================================

print("\n" + "="*80)
print("💾 SAVING PROCESSED DATA")
print("="*80)

# Convert back to DataFrames with feature names
X_train_df = pd.DataFrame(X_train_scaled, columns=final_features)
X_val_df = pd.DataFrame(X_val_scaled, columns=final_features)
X_test_df = pd.DataFrame(X_test_scaled, columns=final_features)

# Add target back
X_train_df['Calories'] = y_train.values
X_val_df['Calories'] = y_val.values
X_test_df['Calories'] = y_test.values

# Save
train_path = DATA_PROCESSED / 'train_data.csv'
val_path = DATA_PROCESSED / 'val_data.csv'
test_path = DATA_PROCESSED / 'test_data.csv'

X_train_df.to_csv(train_path, index=False)
X_val_df.to_csv(val_path, index=False)
X_test_df.to_csv(test_path, index=False)

print(f"✓ Train data: {train_path}")
print(f"✓ Validation data: {val_path}")
print(f"✓ Test data: {test_path}")

# Save feature names
features_dict = {
    'numerical_features': final_features,
    'categorical_features': categorical_features,
    'target': target,
    'feature_count': len(final_features)
}

features_path = MODELS_DIR / 'feature_names.json'
with open(features_path, 'w') as f:
    json.dump(features_dict, f, indent=2)

print(f"✓ Feature names: {features_path}")

# ============================================================================
# 10. PREPROCESSING SUMMARY
# ============================================================================

print("\n" + "="*80)
print("📊 PREPROCESSING SUMMARY")
print("="*80)

summary = f"""
DATASET SUMMARY:
  Original samples: 30,000
  After outlier removal: {len(df):,}
  
FEATURES:
  Numerical: {len(final_features)}
  Categorical: {len(categorical_features)} (encoded)
  Total: {len(final_features)}
  
SPLITS:
  Training: {len(X_train):,} ({len(X_train)/len(df)*100:.1f}%)
  Validation: {len(X_val):,} ({len(X_val)/len(df)*100:.1f}%)
  Test: {len(X_test):,} ({len(X_test)/len(df)*100:.1f}%)
  
TARGET VARIABLE:
  Name: Calories
  Train mean: {y_train.mean():.2f} kcal
  Train std: {y_train.std():.2f} kcal
  Train range: [{y_train.min():.0f}, {y_train.max():.0f}]
  
PREPROCESSING APPLIED:
  ✓ Feature engineering (BMI, burn rate, HR%, etc.)
  ✓ Missing value imputation
  ✓ Categorical encoding
  ✓ Outlier removal (IQR method, threshold=3.0)
  ✓ Train-val-test split (70-15-15)
  ✓ Feature scaling (StandardScaler)
  
FILES SAVED:
  ✓ train_data.csv ({len(X_train):,} rows)
  ✓ val_data.csv ({len(X_val):,} rows)
  ✓ test_data.csv ({len(X_test):,} rows)
  ✓ scaler.pkl
  ✓ label_encoder.pkl
  ✓ feature_names.json
"""

print(summary)

# Save summary
summary_path = DATA_PROCESSED / 'preprocessing_summary.txt'
with open(summary_path, 'w', encoding='utf-8') as f:
    f.write("="*80 + "\n")
    f.write("PREPROCESSING SUMMARY\n")
    f.write("="*80 + "\n")
    f.write(summary)

print(f"✓ Summary saved: {summary_path}")

print("\n" + "="*80)
print("✅ PREPROCESSING COMPLETE!")
print("="*80)
print("\n🚀 Next step: Model Training")
print("   Command: python scripts/05_train_model.py")