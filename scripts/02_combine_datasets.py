"""
Combine Kaggle and Synthetic Datasets
Strategy: Use both for robust training and validation
"""

import pandas as pd
import numpy as np
from pathlib import Path

print("="*80)
print("COMBINING DATASETS")
print("="*80)

DATA_RAW = Path('data/raw')
DATA_PROCESSED = Path('data/processed')
DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

# ============================================================================
# LOAD BOTH DATASETS
# ============================================================================

print("\n📂 Loading datasets...")

# Load Kaggle dataset
kaggle_files = list(DATA_RAW.glob('kaggle*.csv'))
if not kaggle_files:
    # Try any csv that's not synthetic
    kaggle_files = [f for f in DATA_RAW.glob('*.csv') if 'synthetic' not in f.name]

if kaggle_files:
    df_kaggle = pd.read_csv(kaggle_files[0])
    print(f"✓ Kaggle dataset: {len(df_kaggle):,} rows")
    print(f"  Columns: {list(df_kaggle.columns)}")
else:
    print("⚠️ Kaggle dataset not found!")
    df_kaggle = None

# Load Synthetic dataset
synthetic_path = DATA_RAW / 'synthetic_calories.csv'
if synthetic_path.exists():
    df_synthetic = pd.read_csv(synthetic_path)
    print(f"✓ Synthetic dataset: {len(df_synthetic):,} rows")
    print(f"  Columns: {list(df_synthetic.columns)}")
else:
    print("⚠️ Synthetic dataset not found!")
    df_synthetic = None

# ============================================================================
# STANDARDIZE COLUMN NAMES
# ============================================================================

print("\n🔧 Standardizing columns...")

def standardize_columns(df):
    """Ensure consistent column names"""
    column_mapping = {
        'gender': 'Gender',
        'age': 'Age',
        'height': 'Height',
        'weight': 'Weight',
        'duration': 'Duration',
        'heart_rate': 'Heart_Rate',
        'heartrate': 'Heart_Rate',
        'hr': 'Heart_Rate',
        'body_temp': 'Body_Temp',
        'bodytemp': 'Body_Temp',
        'temperature': 'Body_Temp',
        'workout_type': 'Workout_Type',
        'workout': 'Workout_Type',
        'exercise': 'Workout_Type',
        'calories': 'Calories',
        'cal': 'Calories'
    }
    
    df = df.copy()
    df.columns = [column_mapping.get(col.lower(), col) for col in df.columns]
    return df

if df_kaggle is not None:
    df_kaggle = standardize_columns(df_kaggle)
    df_kaggle['Source'] = 'Kaggle'
    print(f"  Kaggle: {list(df_kaggle.columns)}")

if df_synthetic is not None:
    df_synthetic = standardize_columns(df_synthetic)
    df_synthetic['Source'] = 'Synthetic'
    print(f"  Synthetic: {list(df_synthetic.columns)}")

# ============================================================================
# ALIGN COLUMNS
# ============================================================================

print("\n🔄 Aligning columns...")

required_columns = [
    'Gender', 'Age', 'Height', 'Weight', 'Duration',
    'Heart_Rate', 'Body_Temp', 'Calories'
]

optional_columns = ['Workout_Type', 'User_ID', 'BMI', 'Intensity']

if df_kaggle is not None and df_synthetic is not None:
    # Find common columns
    common_cols = list(set(df_kaggle.columns) & set(df_synthetic.columns))
    
    # Keep required + any common optional
    final_cols = required_columns + ['Source']
    for col in optional_columns:
        if col in common_cols:
            final_cols.append(col)
    
    # Select columns
    df_kaggle_aligned = df_kaggle[final_cols].copy()
    df_synthetic_aligned = df_synthetic[final_cols].copy()
    
    print(f"  Final columns: {final_cols}")
    
    # ========================================================================
    # COMBINE
    # ========================================================================
    
    print("\n🔗 Combining datasets...")
    
    df_combined = pd.concat([df_kaggle_aligned, df_synthetic_aligned], ignore_index=True)
    
    print(f"✓ Combined dataset: {len(df_combined):,} rows")
    print(f"  Kaggle: {len(df_kaggle_aligned):,} ({len(df_kaggle_aligned)/len(df_combined)*100:.1f}%)")
    print(f"  Synthetic: {len(df_synthetic_aligned):,} ({len(df_synthetic_aligned)/len(df_combined)*100:.1f}%)")

else:
    print("⚠️ Using only available dataset")
    if df_kaggle is not None:
        df_combined = df_kaggle
    else:
        df_combined = df_synthetic

# ============================================================================
# DATA CLEANING
# ============================================================================

print("\n🧹 Cleaning combined dataset...")

# Remove duplicates
duplicates = df_combined.duplicated().sum()
if duplicates > 0:
    print(f"  Removing {duplicates} duplicates...")
    df_combined = df_combined.drop_duplicates()

# Handle missing values
missing = df_combined.isnull().sum()
if missing.sum() > 0:
    print("  Missing values:")
    print(missing[missing > 0])
    
    # Fill or drop based on amount
    for col in missing[missing > 0].index:
        if missing[col] / len(df_combined) < 0.05:  # <5%
            if df_combined[col].dtype in ['float64', 'int64']:
                df_combined[col].fillna(df_combined[col].median(), inplace=True)
                print(f"    Filled {col} with median")
            else:
                df_combined[col].fillna(df_combined[col].mode()[0], inplace=True)
                print(f"    Filled {col} with mode")
        else:
            df_combined = df_combined.dropna(subset=[col])
            print(f"    Dropped rows with missing {col}")

# ============================================================================
# FINAL STATISTICS
# ============================================================================

print("\n📊 Final dataset statistics:")
print(f"  Total rows: {len(df_combined):,}")
print(f"  Total columns: {len(df_combined.columns)}")
print(f"\n  Calories: {df_combined['Calories'].min():.1f} - {df_combined['Calories'].max():.1f} kcal")
print(f"  Mean: {df_combined['Calories'].mean():.1f} kcal")
print(f"  Median: {df_combined['Calories'].median():.1f} kcal")

if 'Workout_Type' in df_combined.columns:
    print(f"\n  Workout types: {df_combined['Workout_Type'].nunique()}")
    print(df_combined['Workout_Type'].value_counts())

print(f"\n  Gender distribution:")
print(df_combined['Gender'].value_counts())

# ============================================================================
# SAVE
# ============================================================================

print("\n💾 Saving combined dataset...")

output_path = DATA_RAW / 'combined_calories.csv'
df_combined.to_csv(output_path, index=False)

print(f"✓ Saved to: {output_path}")
print(f"  Size: {output_path.stat().st_size / 1024 / 1024:.2f} MB")

# Save sample for quick inspection
sample_path = DATA_RAW / 'combined_sample.csv'
df_combined.sample(min(1000, len(df_combined))).to_csv(sample_path, index=False)
print(f"✓ Saved sample: {sample_path}")

# Preview
print("\n📋 Sample data:")
print(df_combined.sample(10).to_string(index=False))

print("\n" + "="*80)
print("✅ DATASETS COMBINED!")
print("="*80)
print(f"\n📊 Ready for EDA: {output_path}")
print("\n🚀 Next step: Exploratory Data Analysis")
print("   Command: python scripts/03_eda.py")