"""
Generate High-Quality Synthetic Calorie Dataset
Physiologically accurate, no underestimation issues
"""

import pandas as pd
import numpy as np
from pathlib import Path

print("="*80)
print("GENERATING SYNTHETIC DATASET")
print("="*80)

np.random.seed(42)

# Configuration
N_SAMPLES = 15000
DATA_RAW = Path('data/raw')
DATA_RAW.mkdir(parents=True, exist_ok=True)

print(f"\n🎯 Target: {N_SAMPLES:,} samples")

# ============================================================================
# WORKOUT DEFINITIONS (Based on Ainsworth Compendium 2011)
# ============================================================================

WORKOUTS = {
    'Walking': {
        'MET': 3.5,
        'duration_range': (15, 60),
        'hr_base': 100,
        'hr_variance': 15,
        'intensity': 'low'
    },
    'Running': {
        'MET': 8.5,
        'duration_range': (15, 60),
        'hr_base': 150,
        'hr_variance': 20,
        'intensity': 'high'
    },
    'Cycling': {
        'MET': 6.8,
        'duration_range': (20, 90),
        'hr_base': 130,
        'hr_variance': 18,
        'intensity': 'moderate'
    },
    'Swimming': {
        'MET': 7.0,
        'duration_range': (20, 60),
        'hr_base': 135,
        'hr_variance': 20,
        'intensity': 'moderate'
    },
    'HIIT': {
        'MET': 9.0,
        'duration_range': (15, 45),
        'hr_base': 160,
        'hr_variance': 15,
        'intensity': 'high'
    },
    'Yoga': {
        'MET': 2.5,
        'duration_range': (30, 90),
        'hr_base': 85,
        'hr_variance': 12,
        'intensity': 'low'
    },
    'Weightlifting': {
        'MET': 4.5,
        'duration_range': (30, 90),
        'hr_base': 110,
        'hr_variance': 18,
        'intensity': 'moderate'
    },
    'Elliptical': {
        'MET': 5.5,
        'duration_range': (20, 60),
        'hr_base': 120,
        'hr_variance': 15,
        'intensity': 'moderate'
    },
    'Jumping_Jacks': {
        'MET': 8.0,
        'duration_range': (10, 30),
        'hr_base': 145,
        'hr_variance': 18,
        'intensity': 'high'
    },
    'Pushups': {
        'MET': 3.8,
        'duration_range': (10, 30),
        'hr_base': 105,
        'hr_variance': 15,
        'intensity': 'moderate'
    },
}

print(f"\n📋 Workout types: {len(WORKOUTS)}")
for name, info in WORKOUTS.items():
    print(f"   - {name}: MET={info['MET']}, Intensity={info['intensity']}")

# ============================================================================
# GENERATE USER PROFILES
# ============================================================================

print("\n👥 Generating user profiles...")

# Gender (50-50 split)
gender = np.random.choice(['male', 'female'], N_SAMPLES)

# Age (realistic distribution: more young/middle-aged exercisers)
age_base = np.random.beta(2, 3, N_SAMPLES) * 60 + 18  # Beta distribution
age = np.clip(age_base, 18, 75).astype(int)

# Height (gender-dependent, normal distribution)
height_male = np.random.normal(175, 7, N_SAMPLES)
height_female = np.random.normal(162, 6, N_SAMPLES)
height = np.where(gender == 'male', height_male, height_female)
height = np.clip(height, 145, 205).round(1)

# Weight (correlated with height via BMI)
# Realistic BMI distribution: 19-32, with concentration around 22-27
bmi = np.random.gamma(5, 1.2, N_SAMPLES) + 18
bmi = np.clip(bmi, 18, 35)
weight = (bmi * (height/100)**2)
weight = np.clip(weight, 45, 140).round(1)

# Calculate actual BMI for reference
actual_bmi = weight / (height/100)**2

print(f"   Age: {age.min()}-{age.max()} years (mean: {age.mean():.1f})")
print(f"   Height: {height.min():.1f}-{height.max():.1f} cm")
print(f"   Weight: {weight.min():.1f}-{weight.max():.1f} kg")
print(f"   BMI: {actual_bmi.min():.1f}-{actual_bmi.max():.1f} (mean: {actual_bmi.mean():.1f})")

# ============================================================================
# GENERATE WORKOUT SESSIONS
# ============================================================================

print("\n🏃 Generating workout sessions...")

# Workout type (weighted by popularity)
workout_weights = {
    'Walking': 0.15,
    'Running': 0.15,
    'Cycling': 0.12,
    'Swimming': 0.08,
    'HIIT': 0.10,
    'Yoga': 0.12,
    'Weightlifting': 0.13,
    'Elliptical': 0.08,
    'Jumping_Jacks': 0.04,
    'Pushups': 0.03,
}

workout_type = np.random.choice(
    list(workout_weights.keys()),
    N_SAMPLES,
    p=list(workout_weights.values())
)

# Duration (workout-specific)
duration = np.zeros(N_SAMPLES)
for workout, params in WORKOUTS.items():
    mask = workout_type == workout
    n = mask.sum()
    if n > 0:
        # Gamma distribution for realistic duration (most sessions shorter)
        dur_mean = np.mean(params['duration_range'])
        dur_std = (params['duration_range'][1] - params['duration_range'][0]) / 4
        duration[mask] = np.random.gamma(
            (dur_mean/dur_std)**2,
            dur_std**2/dur_mean,
            n
        )
        duration[mask] = np.clip(
            duration[mask],
            params['duration_range'][0],
            params['duration_range'][1]
        )

duration = duration.round(1)

# Heart Rate (based on age, fitness, and workout intensity)
max_hr = 220 - age  # Age-predicted max HR
resting_hr = 60 + np.random.randint(-5, 10, N_SAMPLES)  # Resting: 55-70

heart_rate = np.zeros(N_SAMPLES)
for workout, params in WORKOUTS.items():
    mask = workout_type == workout
    n = mask.sum()
    if n > 0:
        # HR based on intensity + individual variation
        target_hr = params['hr_base']
        hr_variation = np.random.normal(target_hr, params['hr_variance'], n)
        
        # Adjust for age (older people lower HR for same effort)
        age_factor = 1 - (age[mask] - 30) * 0.003  # Slight decrease with age
        hr_variation = hr_variation * age_factor
        
        # Adjust for fitness (approximated by BMI - lower BMI = fitter = lower HR)
        fitness_factor = 1 + (actual_bmi[mask] - 24) * 0.01
        hr_variation = hr_variation * fitness_factor
        
        heart_rate[mask] = hr_variation

# Clip to realistic ranges
heart_rate = np.clip(heart_rate, 60, 200).astype(int)

# Body Temperature (increases with exercise intensity)
base_temp = 36.8
temp_increase = (heart_rate - resting_hr) / (max_hr - resting_hr) * 1.8  # 0-1.8°C increase
body_temp = base_temp + temp_increase + np.random.normal(0, 0.15, N_SAMPLES)
body_temp = np.clip(body_temp, 36.0, 39.8).round(1)

print(f"   Duration: {duration.min():.1f}-{duration.max():.1f} min (mean: {duration.mean():.1f})")
print(f"   Heart Rate: {heart_rate.min()}-{heart_rate.max()} BPM (mean: {heart_rate.mean():.0f})")
print(f"   Body Temp: {body_temp.min():.1f}-{body_temp.max():.1f} °C")

# ============================================================================
# CALCULATE CALORIES (PHYSIOLOGICALLY ACCURATE)
# ============================================================================

print("\n🔥 Calculating calories burned...")

def calculate_accurate_calories(gender, age, weight, duration, heart_rate, workout_type):
    """
    Accurate calorie calculation using validated formulas
    """
    
    # Get MET value
    met = WORKOUTS[workout_type]['MET']
    
    # Method 1: MET-based (Standard formula)
    # Calories/min = (MET × 3.5 × weight_kg) / 200
    cal_per_min_met = (met * 3.5 * weight) / 200
    cal_met = cal_per_min_met * duration
    
    # Method 2: Heart Rate-based (Keytel et al., 2005)
    if gender == 'male':
        cal_per_min_hr = (
            (-55.0969 + (0.6309 * heart_rate) + (0.1988 * weight) + (0.2017 * age))
            / 4.184
        )
    else:
        cal_per_min_hr = (
            (-20.4022 + (0.4472 * heart_rate) - (0.1263 * weight) + (0.074 * age))
            / 4.184
        )
    
    cal_hr = max(0, cal_per_min_hr * duration)
    
    # Weighted combination (MET more reliable for steady-state, HR for intervals)
    if WORKOUTS[workout_type]['intensity'] == 'high':
        weight_met, weight_hr = 0.4, 0.6  # High intensity: trust HR more
    else:
        weight_met, weight_hr = 0.7, 0.3  # Low/moderate: trust MET more
    
    calories_final = weight_met * cal_met + weight_hr * cal_hr
    
    return max(10, calories_final)  # Minimum 10 kcal

# Calculate for all samples
calories = np.array([
    calculate_accurate_calories(g, a, w, d, hr, wt)
    for g, a, w, d, hr, wt in zip(gender, age, weight, duration, heart_rate, workout_type)
])

# Add small realistic measurement noise (±3%)
noise = np.random.normal(1.0, 0.03, N_SAMPLES)
calories = (calories * noise).round(1)

print(f"   Calories: {calories.min():.1f}-{calories.max():.1f} kcal")
print(f"   Mean: {calories.mean():.1f} kcal")
print(f"   Median: {np.median(calories):.1f} kcal")

# ============================================================================
# CREATE DATAFRAME
# ============================================================================

print("\n📊 Creating dataset...")

df = pd.DataFrame({
    'User_ID': [f'SYN{i:05d}' for i in range(1, N_SAMPLES + 1)],
    'Gender': gender,
    'Age': age,
    'Height': height,
    'Weight': weight,
    'Duration': duration,
    'Heart_Rate': heart_rate,
    'Body_Temp': body_temp,
    'Workout_Type': workout_type,
    'Calories': calories
})

# Add derived features
df['BMI'] = (df['Weight'] / (df['Height']/100)**2).round(1)
df['Intensity'] = df['Workout_Type'].map(lambda x: WORKOUTS[x]['intensity'])

print(f"   Shape: {df.shape}")
print(f"   Columns: {list(df.columns)}")

# ============================================================================
# QUALITY VALIDATION
# ============================================================================

print("\n✅ Quality validation...")

# Check for issues
issues = []

if df.isnull().sum().sum() > 0:
    issues.append("Missing values detected")

if df.duplicated().sum() > 0:
    issues.append(f"{df.duplicated().sum()} duplicates found")

if (df['Calories'] < 10).sum() > 0:
    issues.append(f"{(df['Calories'] < 10).sum()} unrealistic low calories")

if (df['Calories'] > 1500).sum() > 0:
    issues.append(f"{(df['Calories'] > 1500).sum()} unrealistic high calories")

if len(issues) == 0:
    print("   ✓ No quality issues detected")
else:
    print("   ⚠️ Issues found:")
    for issue in issues:
        print(f"      - {issue}")

# ============================================================================
# SAVE DATASET
# ============================================================================

print("\n💾 Saving dataset...")

output_path = DATA_RAW / 'synthetic_calories.csv'
df.to_csv(output_path, index=False)

print(f"✓ Saved to: {output_path}")
print(f"  Size: {output_path.stat().st_size / 1024:.1f} KB")

# Save summary
summary_path = DATA_RAW.parent / 'reports' / 'synthetic_dataset_summary.txt'
summary_path.parent.mkdir(exist_ok=True)

with open(summary_path, 'w') as f:
    f.write("="*80 + "\n")
    f.write("SYNTHETIC DATASET SUMMARY\n")
    f.write("="*80 + "\n\n")
    
    f.write("BASIC STATISTICS:\n")
    f.write(df.describe().to_string())
    
    f.write("\n\nWORKOUT DISTRIBUTION:\n")
    f.write(df['Workout_Type'].value_counts().to_string())
    
    f.write("\n\nCALORIES BY WORKOUT:\n")
    f.write(df.groupby('Workout_Type')['Calories'].agg(['mean', 'std', 'min', 'max']).round(1).to_string())
    
    f.write("\n\nGENDER DISTRIBUTION:\n")
    f.write(df['Gender'].value_counts().to_string())
    
    f.write("\n\nINTENSITY DISTRIBUTION:\n")
    f.write(df.groupby('Intensity')['Calories'].agg(['count', 'mean']).round(1).to_string())

print(f"✓ Saved summary: {summary_path}")

# Display sample
print("\n" + "="*80)
print("📋 SAMPLE DATA:")
print("="*80)
print(df.head(10).to_string(index=False))

print("\n" + "="*80)
print("✅ SYNTHETIC DATASET COMPLETE!")
print("="*80)
print(f"\n📊 Total samples: {len(df):,}")
print(f"📁 File: {output_path}")
print("\n🚀 Next: Combine with Kaggle data")
print("   Command: python scripts/02_combine_datasets.py")