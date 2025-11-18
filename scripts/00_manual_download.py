"""
Manual Dataset Download Helper
Use this if Kaggle CLI doesn't work
"""

import zipfile
from pathlib import Path
import pandas as pd

print("="*80)
print("MANUAL DATASET SETUP")
print("="*80)

DATA_RAW = Path('data/raw')
DATA_RAW.mkdir(parents=True, exist_ok=True)

print("\n📥 Manual Download Instructions:")
print("\n1. Go to: https://www.kaggle.com/datasets/fmendes/fmendesdat263xdemos")
print("2. Click 'Download' button")
print("3. Save the zip file to your Downloads folder")
print("\nPress Enter when download is complete...")
input()

# Look for zip file in common locations
possible_locations = [
    Path.home() / 'Downloads' / 'fmendesdat263xdemos.zip',
    Path.home() / 'Downloads' / 'archive.zip',
    Path('fmendesdat263xdemos.zip'),
]

zip_file = None
for loc in possible_locations:
    if loc.exists():
        zip_file = loc
        print(f"\n✓ Found zip file: {loc}")
        break

if zip_file is None:
    print("\n❌ Zip file not found!")
    print("\n📂 Please manually:")
    print("   1. Find your downloaded zip file")
    print("   2. Copy the full path")
    
    zip_path = input("\nPaste the full path to your zip file: ")
    zip_file = Path(zip_path.strip('"'))  # Remove quotes if pasted with them

if zip_file.exists():
    print(f"\n📦 Extracting: {zip_file}")
    
    with zipfile.ZipFile(zip_file, 'r') as zip_ref:
        zip_ref.extractall(DATA_RAW)
    
    print("✓ Extraction complete!")
    
    # Find the extracted CSV files
    csv_files = list(DATA_RAW.glob('*.csv'))
    
    if csv_files:
        print(f"\n📄 Files extracted:")
        for f in csv_files:
            print(f"   - {f.name}")
        
        # Load and inspect the main file
        main_file = csv_files[0]
        df = pd.read_csv(main_file)
        
        print(f"\n📊 Dataset: {main_file.name}")
        print(f"   Rows: {len(df):,}")
        print(f"   Columns: {list(df.columns)}")
        
        print("\nFirst 5 rows:")
        print(df.head())
        
        # Rename to standard name
        standard_path = DATA_RAW / 'kaggle_calories.csv'
        df.to_csv(standard_path, index=False)
        print(f"\n✓ Saved as: {standard_path}")
        
        print("\n" + "="*80)
        print("✅ DATASET READY!")
        print("="*80)
    else:
        print("\n❌ No CSV files found after extraction")
        print("Please check the data/raw folder manually")
else:
    print(f"\n❌ File not found: {zip_file}")