"""
Quick inspection of downloaded files
"""

import pandas as pd
from pathlib import Path

DATA_RAW = Path('data/raw')

print("="*80)
print("INSPECTING DOWNLOADED FILES")
print("="*80)

# Check calories.csv
calories_path = DATA_RAW / 'calories.csv'
if calories_path.exists():
    df_cal = pd.read_csv(calories_path)
    print("\n📄 CALORIES.CSV")
    print(f"   Rows: {len(df_cal):,}")
    print(f"   Columns: {list(df_cal.columns)}")
    print("\n   Sample data:")
    print(df_cal.head())
else:
    print("\n❌ calories.csv not found")

# Check exercise.csv
exercise_path = DATA_RAW / 'exercise.csv'
if exercise_path.exists():
    df_ex = pd.read_csv(exercise_path)
    print("\n📄 EXERCISE.CSV")
    print(f"   Rows: {len(df_ex):,}")
    print(f"   Columns: {list(df_ex.columns)}")
    print("\n   Sample data:")
    print(df_ex.head())
    print("\n   Data types:")
    print(df_ex.dtypes)
else:
    print("\n❌ exercise.csv not found")

print("\n" + "="*80)