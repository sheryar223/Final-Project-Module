"""
Phase 2: Exploratory Data Analysis (EDA)
Complete statistical analysis and visualization
Authors: Sheryar & Shamoon Waheed
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("PHASE 2: EXPLORATORY DATA ANALYSIS")
print("="*80)

# Setup
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

DATA_PATH = Path('data/raw/combined_calories.csv')
# If combined doesn't exist, try synthetic
if not DATA_PATH.exists():
    DATA_PATH = Path('data/raw/synthetic_calories.csv')
    print(f"\n📂 Using: {DATA_PATH}")

REPORTS_DIR = Path('data/reports')
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Load data
print("\n📊 Loading dataset...")
df = pd.read_csv(DATA_PATH)
print(f"✓ Loaded: {len(df):,} rows, {df.shape[1]} columns")

# ============================================================================
# 1. BASIC STATISTICS
# ============================================================================

print("\n" + "="*80)
print("1️⃣ BASIC STATISTICS")
print("="*80)

print("\n📋 Dataset Info:")
print(df.info())

print("\n📊 Statistical Summary:")
print(df.describe().round(2))

print("\n🔍 Data Types:")
print(df.dtypes)

print("\n📈 Shape:", df.shape)
print(f"Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

# ============================================================================
# 2. MISSING VALUES & DUPLICATES
# ============================================================================

print("\n" + "="*80)
print("2️⃣ DATA QUALITY CHECKS")
print("="*80)

print("\n🔍 Missing Values:")
missing = df.isnull().sum()
if missing.sum() == 0:
    print("✓ No missing values!")
else:
    print(missing[missing > 0])
    print(f"\nTotal missing: {missing.sum()} ({missing.sum()/df.size*100:.2f}%)")

print("\n🔍 Duplicates:")
duplicates = df.duplicated().sum()
print(f"Duplicate rows: {duplicates} ({duplicates/len(df)*100:.2f}%)")

print("\n🔍 Unique Values:")
for col in df.columns:
    unique = df[col].nunique()
    print(f"  {col}: {unique:,} unique values")

# ============================================================================
# 3. DISTRIBUTION ANALYSIS
# ============================================================================

print("\n" + "="*80)
print("3️⃣ DISTRIBUTION ANALYSIS")
print("="*80)

# Gender distribution
print("\n👥 Gender Distribution:")
print(df['Gender'].value_counts())
print(f"Ratio - {df['Gender'].value_counts(normalize=True).round(3)}")

# Workout Type distribution
if 'Workout_Type' in df.columns:
    print("\n🏃 Workout Type Distribution:")
    workout_counts = df['Workout_Type'].value_counts()
    print(workout_counts)
    print(f"\nTotal workout types: {df['Workout_Type'].nunique()}")

# Calories by Gender
print("\n🔥 Calories by Gender:")
print(df.groupby('Gender')['Calories'].agg(['count', 'mean', 'std', 'min', 'max']).round(2))

# Calories by Workout Type
if 'Workout_Type' in df.columns:
    print("\n🔥 Calories by Workout Type:")
    print(df.groupby('Workout_Type')['Calories'].agg(['count', 'mean', 'std', 'min', 'max']).round(2).sort_values('mean', ascending=False))

# ============================================================================
# 4. CORRELATION ANALYSIS
# ============================================================================

print("\n" + "="*80)
print("4️⃣ CORRELATION ANALYSIS")
print("="*80)

# Select numeric columns
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
print(f"\nNumeric columns: {numeric_cols}")

# Correlation with target
print("\n🎯 Correlation with Calories:")
correlations = df[numeric_cols].corr()['Calories'].sort_values(ascending=False)
print(correlations)

# Strong correlations
strong_corr = correlations[(correlations.abs() > 0.3) & (correlations.abs() < 1.0)]
print(f"\n🔥 Strong correlations (>0.3): {len(strong_corr)}")
print(strong_corr)

# ============================================================================
# 5. OUTLIER DETECTION
# ============================================================================

print("\n" + "="*80)
print("5️⃣ OUTLIER DETECTION")
print("="*80)

def detect_outliers_iqr(data, column):
    """Detect outliers using IQR method"""
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = data[(data[column] < lower_bound) | (data[column] > upper_bound)]
    return len(outliers), lower_bound, upper_bound

print("\n🔍 Outliers (IQR method):")
for col in ['Age', 'Height', 'Weight', 'Duration', 'Heart_Rate', 'Body_Temp', 'Calories']:
    if col in df.columns:
        n_outliers, lower, upper = detect_outliers_iqr(df, col)
        print(f"  {col}: {n_outliers} outliers ({n_outliers/len(df)*100:.2f}%) - Range: [{lower:.1f}, {upper:.1f}]")

# ============================================================================
# 6. CREATE COMPREHENSIVE VISUALIZATIONS
# ============================================================================

print("\n" + "="*80)
print("6️⃣ CREATING VISUALIZATIONS")
print("="*80)

fig = plt.figure(figsize=(20, 24))

# Plot 1: Distribution of Calories
ax1 = plt.subplot(5, 3, 1)
df['Calories'].hist(bins=50, edgecolor='black', alpha=0.7, color='coral')
ax1.axvline(df['Calories'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df["Calories"].mean():.1f}')
ax1.axvline(df['Calories'].median(), color='green', linestyle='--', linewidth=2, label=f'Median: {df["Calories"].median():.1f}')
ax1.set_xlabel('Calories Burned (kcal)')
ax1.set_ylabel('Frequency')
ax1.set_title('Distribution of Calories Burned', fontweight='bold', fontsize=12)
ax1.legend()
ax1.grid(alpha=0.3)

# Plot 2: Calories by Gender
ax2 = plt.subplot(5, 3, 2)
df.boxplot(column='Calories', by='Gender', ax=ax2)
ax2.set_xlabel('Gender')
ax2.set_ylabel('Calories (kcal)')
ax2.set_title('Calories by Gender', fontweight='bold', fontsize=12)
plt.suptitle('')  # Remove auto-title

# Plot 3: Calories by Workout Type
if 'Workout_Type' in df.columns:
    ax3 = plt.subplot(5, 3, 3)
    workout_means = df.groupby('Workout_Type')['Calories'].mean().sort_values()
    workout_means.plot(kind='barh', ax=ax3, color='skyblue', edgecolor='black')
    ax3.set_xlabel('Average Calories (kcal)')
    ax3.set_title('Average Calories by Workout Type', fontweight='bold', fontsize=12)
    ax3.grid(axis='x', alpha=0.3)

# Plot 4: Age Distribution
ax4 = plt.subplot(5, 3, 4)
df['Age'].hist(bins=30, edgecolor='black', alpha=0.7, color='lightblue')
ax4.set_xlabel('Age (years)')
ax4.set_ylabel('Frequency')
ax4.set_title('Age Distribution', fontweight='bold', fontsize=12)
ax4.grid(alpha=0.3)

# Plot 5: Height vs Weight
ax5 = plt.subplot(5, 3, 5)
colors = df['Gender'].map({'male': 'blue', 'female': 'pink'})
ax5.scatter(df['Height'], df['Weight'], alpha=0.5, c=colors, s=20)
ax5.set_xlabel('Height (cm)')
ax5.set_ylabel('Weight (kg)')
ax5.set_title('Height vs Weight (Blue=Male, Pink=Female)', fontweight='bold', fontsize=12)
ax5.grid(alpha=0.3)

# Plot 6: Duration Distribution
ax6 = plt.subplot(5, 3, 6)
df['Duration'].hist(bins=40, edgecolor='black', alpha=0.7, color='lightgreen')
ax6.set_xlabel('Duration (minutes)')
ax6.set_ylabel('Frequency')
ax6.set_title('Workout Duration Distribution', fontweight='bold', fontsize=12)
ax6.grid(alpha=0.3)

# Plot 7: Heart Rate Distribution
ax7 = plt.subplot(5, 3, 7)
df['Heart_Rate'].hist(bins=40, edgecolor='black', alpha=0.7, color='salmon')
ax7.set_xlabel('Heart Rate (BPM)')
ax7.set_ylabel('Frequency')
ax7.set_title('Heart Rate Distribution', fontweight='bold', fontsize=12)
ax7.grid(alpha=0.3)

# Plot 8: Calories vs Duration
ax8 = plt.subplot(5, 3, 8)
ax8.scatter(df['Duration'], df['Calories'], alpha=0.5, s=20, color='purple')
ax8.set_xlabel('Duration (minutes)')
ax8.set_ylabel('Calories (kcal)')
ax8.set_title('Calories vs Duration', fontweight='bold', fontsize=12)
ax8.grid(alpha=0.3)

# Add correlation
corr_dur_cal = df['Duration'].corr(df['Calories'])
ax8.text(0.05, 0.95, f'Correlation: {corr_dur_cal:.3f}', 
         transform=ax8.transAxes, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# Plot 9: Calories vs Heart Rate
ax9 = plt.subplot(5, 3, 9)
ax9.scatter(df['Heart_Rate'], df['Calories'], alpha=0.5, s=20, color='red')
ax9.set_xlabel('Heart Rate (BPM)')
ax9.set_ylabel('Calories (kcal)')
ax9.set_title('Calories vs Heart Rate', fontweight='bold', fontsize=12)
ax9.grid(alpha=0.3)
corr_hr_cal = df['Heart_Rate'].corr(df['Calories'])
ax9.text(0.05, 0.95, f'Correlation: {corr_hr_cal:.3f}', 
         transform=ax9.transAxes, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# Plot 10: Calories vs Weight
ax10 = plt.subplot(5, 3, 10)
ax10.scatter(df['Weight'], df['Calories'], alpha=0.5, s=20, color='orange')
ax10.set_xlabel('Weight (kg)')
ax10.set_ylabel('Calories (kcal)')
ax10.set_title('Calories vs Weight', fontweight='bold', fontsize=12)
ax10.grid(alpha=0.3)
corr_wt_cal = df['Weight'].corr(df['Calories'])
ax10.text(0.05, 0.95, f'Correlation: {corr_wt_cal:.3f}', 
         transform=ax10.transAxes, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# Plot 11: Correlation Heatmap
ax11 = plt.subplot(5, 3, 11)
numeric_df = df[numeric_cols]
corr_matrix = numeric_df.corr()
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
            center=0, ax=ax11, square=True, linewidths=1)
ax11.set_title('Correlation Heatmap', fontweight='bold', fontsize=12)

# Plot 12: Calories by Gender and Workout
if 'Workout_Type' in df.columns:
    ax12 = plt.subplot(5, 3, 12)
    gender_workout = df.groupby(['Workout_Type', 'Gender'])['Calories'].mean().unstack()
    gender_workout.plot(kind='bar', ax=ax12, color=['skyblue', 'pink'], edgecolor='black')
    ax12.set_xlabel('Workout Type')
    ax12.set_ylabel('Average Calories (kcal)')
    ax12.set_title('Calories by Workout & Gender', fontweight='bold', fontsize=12)
    ax12.legend(title='Gender')
    ax12.grid(axis='y', alpha=0.3)
    plt.setp(ax12.xaxis.get_majorticklabels(), rotation=45, ha='right')

# Plot 13: BMI Distribution (if exists)
if 'BMI' in df.columns:
    ax13 = plt.subplot(5, 3, 13)
    df['BMI'].hist(bins=30, edgecolor='black', alpha=0.7, color='teal')
    ax13.set_xlabel('BMI')
    ax13.set_ylabel('Frequency')
    ax13.set_title('BMI Distribution', fontweight='bold', fontsize=12)
    ax13.axvline(18.5, color='red', linestyle='--', linewidth=1, label='Underweight')
    ax13.axvline(25, color='orange', linestyle='--', linewidth=1, label='Overweight')
    ax13.axvline(30, color='red', linestyle='--', linewidth=1, label='Obese')
    ax13.legend()
    ax13.grid(alpha=0.3)

# Plot 14: Body Temperature Distribution
ax14 = plt.subplot(5, 3, 14)
df['Body_Temp'].hist(bins=40, edgecolor='black', alpha=0.7, color='yellow')
ax14.set_xlabel('Body Temperature (°C)')
ax14.set_ylabel('Frequency')
ax14.set_title('Body Temperature Distribution', fontweight='bold', fontsize=12)
ax14.axvline(37.0, color='red', linestyle='--', linewidth=2, label='Normal: 37°C')
ax14.legend()
ax14.grid(alpha=0.3)

# Plot 15: Workout Type Distribution
if 'Workout_Type' in df.columns:
    ax15 = plt.subplot(5, 3, 15)
    workout_counts = df['Workout_Type'].value_counts()
    ax15.pie(workout_counts.values, labels=workout_counts.index, autopct='%1.1f%%',
             startangle=90, textprops={'fontsize': 9})
    ax15.set_title('Workout Type Distribution', fontweight='bold', fontsize=12)

plt.tight_layout()
plot_path = REPORTS_DIR / 'eda_comprehensive.png'
plt.savefig(plot_path, dpi=300, bbox_inches='tight')
print(f"✓ Saved: {plot_path}")

# ============================================================================
# 7. GENERATE DETAILED REPORT
# ============================================================================

print("\n" + "="*80)
print("7️⃣ GENERATING EDA REPORT")
print("="*80)

report_path = REPORTS_DIR / 'eda_report.txt'

with open(report_path, 'w', encoding='utf-8') as f:
    f.write("="*80 + "\n")
    f.write("EXPLORATORY DATA ANALYSIS REPORT\n")
    f.write("Calorie Burn Prediction Project\n")
    f.write("Authors: Sheryar & Shamoon Waheed\n")
    f.write("="*80 + "\n\n")
    
    f.write("1. DATASET OVERVIEW\n")
    f.write("-"*80 + "\n")
    f.write(f"Total Samples: {len(df):,}\n")
    f.write(f"Total Features: {df.shape[1]}\n")
    f.write(f"Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB\n")
    f.write(f"Missing Values: {df.isnull().sum().sum()}\n")
    f.write(f"Duplicate Rows: {duplicates}\n\n")
    
    f.write("Columns:\n")
    for col in df.columns:
        f.write(f"  - {col} ({df[col].dtype}): {df[col].nunique()} unique values\n")
    
    f.write("\n2. STATISTICAL SUMMARY\n")
    f.write("-"*80 + "\n")
    f.write(df.describe().to_string())
    
    f.write("\n\n3. CALORIES ANALYSIS\n")
    f.write("-"*80 + "\n")
    f.write(f"Mean: {df['Calories'].mean():.2f} kcal\n")
    f.write(f"Median: {df['Calories'].median():.2f} kcal\n")
    f.write(f"Std Dev: {df['Calories'].std():.2f} kcal\n")
    f.write(f"Min: {df['Calories'].min():.2f} kcal\n")
    f.write(f"Max: {df['Calories'].max():.2f} kcal\n")
    f.write(f"Range: {df['Calories'].max() - df['Calories'].min():.2f} kcal\n")
    
    f.write("\n4. GENDER DISTRIBUTION\n")
    f.write("-"*80 + "\n")
    f.write(df['Gender'].value_counts().to_string())
    
    if 'Workout_Type' in df.columns:
        f.write("\n\n5. WORKOUT TYPE ANALYSIS\n")
        f.write("-"*80 + "\n")
        f.write(df['Workout_Type'].value_counts().to_string())
        
        f.write("\n\nCalories by Workout Type:\n")
        f.write(df.groupby('Workout_Type')['Calories'].agg(['count', 'mean', 'std', 'min', 'max']).to_string())
    
    f.write("\n\n6. CORRELATION ANALYSIS\n")
    f.write("-"*80 + "\n")
    f.write("Correlation with Calories:\n")
    f.write(correlations.to_string())
    
    f.write("\n\n7. OUTLIER DETECTION\n")
    f.write("-"*80 + "\n")
    for col in ['Age', 'Height', 'Weight', 'Duration', 'Heart_Rate', 'Body_Temp', 'Calories']:
        if col in df.columns:
            n_outliers, lower, upper = detect_outliers_iqr(df, col)
            f.write(f"{col}: {n_outliers} outliers ({n_outliers/len(df)*100:.2f}%)\n")
            f.write(f"  Valid range (IQR): [{lower:.2f}, {upper:.2f}]\n")
    
    f.write("\n" + "="*80 + "\n")
    f.write("END OF REPORT\n")
    f.write("="*80 + "\n")

print(f"✓ Saved: {report_path}")

# ============================================================================
# 8. KEY INSIGHTS
# ============================================================================

print("\n" + "="*80)
print("8️⃣ KEY INSIGHTS")
print("="*80)

print("\n🔍 Summary:")
print(f"  • Dataset size: {len(df):,} samples")
print(f"  • Average calories burned: {df['Calories'].mean():.1f} kcal")
print(f"  • Most common workout: {df['Workout_Type'].mode()[0] if 'Workout_Type' in df.columns else 'N/A'}")
print(f"  • Gender balance: {(df['Gender']=='male').sum()}/{(df['Gender']=='female').sum()} (M/F)")
print(f"  • Strongest predictor: {correlations.index[1]} (r={correlations.iloc[1]:.3f})")

print("\n📊 Data Quality:")
print(f"  • Missing values: {df.isnull().sum().sum()} (Perfect!)" if df.isnull().sum().sum() == 0 else f"  • Missing values: {df.isnull().sum().sum()}")
print(f"  • Duplicates: {duplicates}")
print(f"  • Outliers in Calories: {detect_outliers_iqr(df, 'Calories')[0]}")

print("\n" + "="*80)
print("✅ EDA COMPLETE!")
print("="*80)
print(f"\n📊 Report: {report_path}")
print(f"📈 Visualizations: {plot_path}")
print("\n🚀 Next step: Data Preprocessing")
print("   Command: python scripts/04_preprocessing.py")