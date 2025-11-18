"""
Merge Kaggle Dataset Files
The dataset comes split into calories.csv and exercise.csv
"""

import pandas as pd
from pathlib import Path

print("="*80)
print("MERGING KAGGLE DATASET FILES")
print("="*80)

DATA_RAW = Path('data/raw')

# ============================================================================
# LOAD BOTH FILES
# ============================================================================

print("\n📂 Loading files...")

# Load calories (target variable)
calories_path = DATA_RAW / 'calories.csv'
if not calories_path.exists():
    print(f"❌ File not found: {calories_path}")
    exit(1)

df_calories = pd.read_csv(calories_path)
print(f"✓ Loaded calories.csv: {len(df_calories):,} rows, {df_calories.shape[1]} columns")
print(f"  Columns: {list(df_calories.columns)}")

# Load exercise (features)
exercise_path = DATA_RAW / 'exercise.csv'
if not exercise_path.exists():
    print(f"❌ File not found: {exercise_path}")
    exit(1)

df_exercise = pd.read_csv(exercise_path)
print(f"✓ Loaded exercise.csv: {len(df_exercise):,} rows, {df_exercise.shape[1]} columns")
print(f"  Columns: {list(df_exercise.columns)}")

# ============================================================================
# INSPECT BOTH FILES
# ============================================================================

print("\n🔍 Inspecting data...")

print("\n📊 Calories.csv preview:")
print(df_calories.head())

print("\n📊 Exercise.csv preview:")
print(df_exercise.head())

print("\n📈 Calories.csv info:")
print(df_calories.info())

print("\n📈 Exercise.csv info:")
print(df_exercise.info())

# ============================================================================
# MERGE ON USER_ID
# ============================================================================

print("\n🔗 Merging datasets on User_ID...")

# Merge the two dataframes
df_merged = pd.merge(df_exercise, df_calories, on='User_ID', how='inner')

print(f"✓ Merged dataset: {len(df_merged):,} rows, {df_merged.shape[1]} columns")
print(f"  Columns: {list(df_merged.columns)}")

# Check if merge was successful
if len(df_merged) == 0:
    print("\n❌ Merge failed! No matching User_IDs found.")
    print("\nChecking User_ID format...")
    print(f"Exercise User_ID sample: {df_exercise['User_ID'].head()}")
    print(f"Calories User_ID sample: {df_calories['User_ID'].head()}")
    exit(1)

if len(df_merged) < len(df_exercise):
    missing = len(df_exercise) - len(df_merged)
    print(f"\n⚠️ Warning: {missing} rows lost in merge ({missing/len(df_exercise)*100:.1f}%)")

# ============================================================================
# DATA VALIDATION
# ============================================================================

print("\n✅ Validating merged dataset...")

# Check for required columns
required_columns = ['Gender', 'Age', 'Height', 'Weight', 'Duration', 
                   'Heart_Rate', 'Body_Temp', 'Calories']

missing_cols = [col for col in required_columns if col not in df_merged.columns]

if missing_cols:
    print(f"\n⚠️ Missing columns: {missing_cols}")
    print("\nAvailable columns:")
    print(df_merged.columns.tolist())
    
    # Try to find similar column names
    print("\nTrying to map column names...")
    column_mapping = {}
    
    for col in df_merged.columns:
        col_lower = col.lower().replace('_', '').replace(' ', '')
        if 'gender' in col_lower:
            column_mapping[col] = 'Gender'
        elif 'age' in col_lower:
            column_mapping[col] = 'Age'
        elif 'height' in col_lower:
            column_mapping[col] = 'Height'
        elif 'weight' in col_lower:
            column_mapping[col] = 'Weight'
        elif 'duration' in col_lower or 'time' in col_lower:
            column_mapping[col] = 'Duration'
        elif 'heart' in col_lower or 'pulse' in col_lower or 'hr' in col_lower:
            column_mapping[col] = 'Heart_Rate'
        elif 'temp' in col_lower or 'body' in col_lower:
            column_mapping[col] = 'Body_Temp'
        elif 'calor' in col_lower:
            column_mapping[col] = 'Calories'
    
    if column_mapping:
        print(f"✓ Applying column mapping: {column_mapping}")
        df_merged = df_merged.rename(columns=column_mapping)
else:
    print("✓ All required columns present!")

# ============================================================================
# DISPLAY MERGED DATA
# ============================================================================

print("\n📊 Merged Dataset Preview:")
print(df_merged.head(10))

print("\n📈 Merged Dataset Statistics:")
print(df_merged.describe())

print("\n🔍 Data Types:")
print(df_merged.dtypes)

print("\n📉 Missing Values:")
missing = df_merged.isnull().sum()
if missing.sum() == 0:
    print("✓ No missing values!")
else:
    print(missing[missing > 0])

# ============================================================================
# SAVE MERGED DATASET
# ============================================================================

print("\n💾 Saving merged dataset...")

output_path = DATA_RAW / 'kaggle_calories.csv'
df_merged.to_csv(output_path, index=False)

print(f"✓ Saved to: {output_path}")
print(f"  Rows: {len(df_merged):,}")
print(f"  Columns: {len(df_merged.columns)}")
print(f"  Size: {output_path.stat().st_size / 1024:.1f} KB")

# Save sample
sample_path = DATA_RAW / 'kaggle_sample.csv'
df_merged.head(100).to_csv(sample_path, index=False)
print(f"✓ Saved sample: {sample_path}")

print("\n" + "="*80)
print("✅ KAGGLE DATASET READY!")
print("="*80)
print(f"\n📊 Final dataset: {output_path}")
print(f"   {len(df_merged):,} samples with {len(df_merged.columns)} features")

print("\n🚀 Next step: Generate synthetic data")
print("   Command: python scripts/01_generate_synthetic.py")