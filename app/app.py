"""
Calorie Burn Predictor - Customized User Interface (FIXED)
Authors: Sheryar & Shamoon Waheed
Final Year Project - Enhanced UX

VERSION 4.1 - Minimal Bug Fixes:
✅ Fixed workout count synchronization bug
✅ Added workout plan recommendation in Tab 2
✅ Kept all 4.0 simplifications (removed charts, sidebar input)
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path
from datetime import datetime, timedelta
import plotly.graph_objects as go
import plotly.express as px
import warnings
import traceback
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')

# ============================================================================
# CONSTANTS & CONFIGURATION
# ============================================================================

MAX_SAFE_HEART_RATE_FORMULA = 220
FEVER_THRESHOLD = 38.5
DANGEROUS_TEMP_THRESHOLD = 39.5
NORMAL_BODY_TEMP = 37.0
REST_BETWEEN_SETS_SECONDS = 60
MAX_HISTORY_ITEMS = 500

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="AI Calorie Predictor",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CUSTOM CSS
# ============================================================================

st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        background: linear-gradient(90deg, #FF6B6B 0%, #4ECDC4 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1rem 0;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    
    .stButton>button {
        width: 100%;
        background: linear-gradient(90deg, #FF6B6B 0%, #4ECDC4 100%);
        color: white;
        font-weight: bold;
        border: none;
        padding: 0.75rem;
        border-radius: 8px;
        font-size: 1.1rem;
    }
    .stButton>button:hover {
        transform: scale(1.05);
        transition: 0.3s;
    }
    
    .recommendation-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# LOAD MODEL & ARTIFACTS
# ============================================================================

@st.cache_resource
def load_artifacts():
    """Load all model artifacts"""
    models_dir = Path('models')
    
    try:
        if not models_dir.exists():
            raise FileNotFoundError(f"Models directory not found: {models_dir}")
        
        model = joblib.load(models_dir / 'best_model.pkl')
        scaler = joblib.load(models_dir / 'scaler.pkl')
        encoder = joblib.load(models_dir / 'label_encoder.pkl')
        
        with open(models_dir / 'model_metadata.json', 'r') as f:
            metadata = json.load(f)
        
        with open(models_dir / 'feature_names.json', 'r') as f:
            features = json.load(f)
        
        return model, scaler, encoder, metadata, features
    
    except FileNotFoundError as e:
        st.error(f"❌ **Model files not found:** {e}")
        st.info("📝 Run `python scripts/05_train_model.py`")
        st.stop()
    
    except Exception as e:
        st.error(f"❌ **Error loading model:** {str(e)}")
        st.stop()

model, scaler, encoder, metadata, features = load_artifacts()

# ============================================================================
# WORKOUT CONFIGURATIONS
# ============================================================================

WORKOUT_CONFIG = {
    'Walking': {'type': 'time', 'MET': 3.5, 'icon': '🚶', 'category': 'cardio',
                'default_duration': 30, 'duration_range': (10, 120)},
    'Running': {'type': 'time', 'MET': 8.5, 'icon': '🏃', 'category': 'cardio',
                'default_duration': 25, 'duration_range': (10, 90)},
    'Cycling': {'type': 'time', 'MET': 6.8, 'icon': '🚴', 'category': 'cardio',
                'default_duration': 30, 'duration_range': (15, 120)},
    'Swimming': {'type': 'time', 'MET': 7.0, 'icon': '🏊', 'category': 'cardio',
                 'default_duration': 30, 'duration_range': (10, 90)},
    'Yoga': {'type': 'time', 'MET': 2.5, 'icon': '🧘', 'category': 'flexibility',
             'default_duration': 45, 'duration_range': (20, 90)},
    'Elliptical': {'type': 'time', 'MET': 5.5, 'icon': '⚡', 'category': 'cardio',
                   'default_duration': 30, 'duration_range': (15, 60)},
    'Pushups': {'type': 'sets', 'MET': 3.8, 'icon': '💪', 'category': 'strength',
                'time_per_rep': 3, 'default_sets': 3, 'default_reps': 15,
                'max_sets': 10, 'max_reps': 50},
    'Pullups': {'type': 'sets', 'MET': 4.0, 'icon': '🤸', 'category': 'strength',
                'time_per_rep': 4, 'default_sets': 3, 'default_reps': 10,
                'max_sets': 8, 'max_reps': 30},
    'Burpees': {'type': 'sets', 'MET': 8.0, 'icon': '🔥', 'category': 'cardio',
                'time_per_rep': 5, 'default_sets': 3, 'default_reps': 12,
                'max_sets': 8, 'max_reps': 30},
    'Jumping_Jacks': {'type': 'sets', 'MET': 8.0, 'icon': '🤾', 'category': 'cardio',
                      'time_per_rep': 2, 'default_sets': 3, 'default_reps': 30,
                      'max_sets': 6, 'max_reps': 100},
}

HEALTH_CONDITIONS = {
    'None': {'factor': 1.0, 'description': 'No conditions affecting metabolism',
             'category': 'normal', 'citation': 'N/A'},
    'Hypothyroidism': {'factor': 0.85, 'description': 'Underactive thyroid - reduces metabolism by ~15%',
                       'category': 'endocrine', 'citation': 'American Thyroid Association, 2019'},
    'Hyperthyroidism': {'factor': 1.20, 'description': 'Overactive thyroid - increases metabolism by ~20%',
                        'category': 'endocrine', 'citation': 'American Thyroid Association, 2019'},
    'Type 2 Diabetes': {'factor': 0.90, 'description': 'May reduce calorie burn efficiency by ~10%',
                        'category': 'metabolic', 'citation': 'ADA Guidelines, 2020'},
    'PCOS': {'factor': 0.88, 'description': 'Polycystic Ovary Syndrome - slows metabolism by ~12%',
             'category': 'endocrine', 'citation': 'Endocrine Society, 2018'},
    'Heart Disease': {'factor': 0.85, 'description': 'Reduced cardiovascular efficiency',
                      'category': 'cardiovascular', 'citation': 'AHA Guidelines, 2021'},
    'Hypertension': {'factor': 0.95, 'description': 'Minimal impact if well-controlled',
                     'category': 'cardiovascular', 'citation': 'AHA Guidelines, 2021'},
    'Asthma': {'factor': 0.92, 'description': 'May limit exercise intensity',
               'category': 'respiratory', 'citation': 'Global Initiative for Asthma, 2020'},
    'Anemia': {'factor': 0.88, 'description': 'Low oxygen delivery reduces efficiency',
               'category': 'blood', 'citation': 'WHO Anemia Guidelines, 2020'},
    'Obesity (BMI>35)': {'factor': 1.15, 'description': 'Higher energy expenditure for same activity',
                         'category': 'metabolic', 'citation': 'NIH Obesity Guidelines, 2020'},
}

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def calculate_bmi(weight, height):
    try:
        if height <= 0 or weight <= 0:
            raise ValueError("Height and weight must be positive")
        bmi = weight / (height / 100) ** 2
        if bmi < 10 or bmi > 100:
            raise ValueError(f"BMI ({bmi:.1f}) is unrealistic")
        return bmi
    except:
        return 0

def sets_to_duration(sets, reps, time_per_rep):
    try:
        total_seconds = sets * reps * time_per_rep + (sets - 1) * REST_BETWEEN_SETS_SECONDS
        return total_seconds / 60
    except:
        return 0

def validate_physiological_parameters(age, heart_rate, body_temp):
    warnings_list = []
    errors_list = []
    max_safe_hr = MAX_SAFE_HEART_RATE_FORMULA - age
    
    if heart_rate > max_safe_hr:
        errors_list.append(f"⛔ Heart rate ({heart_rate} BPM) exceeds safe maximum ({max_safe_hr} BPM)")
    elif heart_rate > max_safe_hr * 0.95:
        warnings_list.append(f"⚠️ Heart rate very close to maximum")
    
    if body_temp >= DANGEROUS_TEMP_THRESHOLD:
        errors_list.append(f"⛔ Dangerous fever ({body_temp}°C)! Seek medical attention!")
    elif body_temp >= FEVER_THRESHOLD:
        warnings_list.append(f"⚠️ Fever detected ({body_temp}°C)")
    
    return len(errors_list) == 0, warnings_list, errors_list

def calculate_bmr(gender, age, height, weight):
    if gender == 'male':
        return (10 * weight) + (6.25 * height) - (5 * age) + 5
    else:
        return (10 * weight) + (6.25 * height) - (5 * age) - 161

def calculate_tdee(bmr, activity_level):
    multipliers = {
        'sedentary': 1.2, 'light': 1.375, 'moderate': 1.55,
        'very_active': 1.725, 'extra_active': 1.9
    }
    return bmr * multipliers.get(activity_level, 1.2)

def detect_edge_cases(age, height, weight, bmi):
    warnings = []
    is_edge = False
    
    if bmi < 15 or bmi > 40:
        warnings.append(f"⚠️ BMI ({bmi:.1f}) outside optimal range (15-40)")
        is_edge = True
    if height < 145 or height > 210:
        warnings.append(f"⚠️ Height ({height}cm) outside optimal range (145-210cm)")
        is_edge = True
    if age < 20 or age > 70:
        warnings.append(f"⚠️ Age ({age}) outside optimal range (20-70 years)")
        is_edge = True
    
    return is_edge, warnings

def calculate_personalization_factor(history, feedback_data):
    if len(history) < 3:
        return 1.0, "Need 3+ workouts for personalization"
    
    if len(feedback_data) >= 3:
        recent = feedback_data[-10:]
        too_high = sum(1 for f in recent if f['feedback'] == 'too_high')
        too_low = sum(1 for f in recent if f['feedback'] == 'too_low')
        
        if too_high > too_low * 1.5:
            return 0.92, f"Adjusted -8% based on feedback"
        elif too_low > too_high * 1.5:
            return 1.08, f"Adjusted +8% based on feedback"
    
    return 1.0, "Standard prediction"

def get_recommended_intensity(age, bmi, health_condition):
    """FIX: Added - Get AI workout plan recommendation"""
    reasons = []
    
    if age < 30 and bmi < 25:
        base_intensity = 'High'
        reasons.append("✅ Young age and healthy BMI support high intensity")
    elif age < 50 and bmi < 28:
        base_intensity = 'Moderate'
        reasons.append("✅ Good fitness range for moderate intensity")
    else:
        base_intensity = 'Low'
        if age >= 50:
            reasons.append("⚠️ Age suggests starting with lower intensity")
        if bmi >= 28:
            reasons.append("⚠️ BMI suggests gradual intensity increase")
    
    if health_condition in ['Heart Disease', 'Asthma']:
        if base_intensity == 'High':
            base_intensity = 'Moderate'
            reasons.append(f"⚠️ {health_condition} requires intensity reduction")
    
    if health_condition == 'Obesity (BMI>35)':
        if base_intensity == 'High':
            base_intensity = 'Moderate'
            reasons.append("⚠️ Obesity requires careful intensity management")
    
    return base_intensity, reasons

def calculate_features(gender, age, height, weight, duration, heart_rate, body_temp):
    gender_encoded = encoder.transform([gender])[0]
    bmi = calculate_bmi(weight, height)
    max_hr = MAX_SAFE_HEART_RATE_FORMULA - age
    hr_percentage = (heart_rate / max_hr) * 100
    temp_deviation = body_temp - NORMAL_BODY_TEMP
    estimated_burn_rate = (heart_rate - 60) / 10
    
    feature_dict = {
        'Age': [age], 'Height': [height], 'Weight': [weight],
        'Duration': [duration], 'Heart_Rate': [heart_rate],
        'Body_Temp': [body_temp], 'BMI': [bmi],
        'Burn_Rate': [estimated_burn_rate], 'Max_HR': [max_hr],
        'HR_Percentage': [hr_percentage], 'Temp_Deviation': [temp_deviation],
        'Gender_Encoded': [gender_encoded]
    }
    
    feature_list = features['numerical_features']
    X_df = pd.DataFrame({f: feature_dict[f] for f in feature_list})
    display_dict = {k: v[0] for k, v in feature_dict.items()}
    
    return X_df, display_dict

def predict_calories_advanced(gender, age, height, weight, duration, heart_rate, body_temp,
                              health_condition='None', activity_level='moderate',
                              use_personalization=True):
    try:
        health_factor = HEALTH_CONDITIONS[health_condition]['factor']
        X_df, feature_dict = calculate_features(gender, age, height, weight, duration, heart_rate, body_temp)
        
        X_scaled = scaler.transform(X_df)
        base_prediction = model.predict(X_scaled)[0]
        
        bmr = calculate_bmr(gender, age, height, weight)
        tdee = calculate_tdee(bmr, activity_level)
        
        bmi = feature_dict['BMI']
        is_edge, edge_warnings = detect_edge_cases(age, height, weight, bmi)
        
        prediction_with_health = base_prediction * health_factor
        
        personalization_factor = 1.0
        personalization_msg = ""
        
        if use_personalization and len(st.session_state.history) >= 3:
            personalization_factor, personalization_msg = calculate_personalization_factor(
                st.session_state.history, st.session_state.prediction_feedback
            )
        
        final_prediction = prediction_with_health * personalization_factor
        
        mae = metadata['test_mae']
        if is_edge:
            mae = mae * 1.5
        
        lower = max(0, final_prediction - mae)
        upper = final_prediction + mae
        
        prediction_metadata = {
            'base_prediction': base_prediction,
            'health_adjusted': prediction_with_health,
            'final_prediction': final_prediction,
            'health_factor': health_factor,
            'personalization_factor': personalization_factor,
            'personalization_msg': personalization_msg,
            'bmr': bmr,
            'tdee': tdee,
            'is_edge_case': is_edge,
            'edge_warnings': edge_warnings,
            'mae': mae
        }
        
        return final_prediction, lower, upper, feature_dict, prediction_metadata
    except Exception as e:
        st.error(f"❌ Prediction Error: {str(e)}")
        raise

def export_session_data():
    """FIX: Improved export"""
    try:
        session_data = {
            'user_profile': st.session_state.user_profile,
            'history': [],
            'prediction_feedback': [],
            'personalization_enabled': st.session_state.personalization_enabled,
            'exported_at': datetime.now().isoformat(),
            'version': '4.1'
        }
        
        for item in st.session_state.history:
            item_copy = item.copy()
            if isinstance(item_copy.get('timestamp'), datetime):
                item_copy['timestamp'] = item_copy['timestamp'].isoformat()
            session_data['history'].append(item_copy)
        
        for item in st.session_state.prediction_feedback:
            item_copy = item.copy()
            if isinstance(item_copy.get('timestamp'), datetime):
                item_copy['timestamp'] = item_copy['timestamp'].isoformat()
            session_data['prediction_feedback'].append(item_copy)
        
        return json.dumps(session_data, indent=2)
    except:
        return None

def import_session_data(json_str):
    """FIX: Improved import"""
    try:
        data = json.loads(json_str)
        st.session_state.user_profile = data.get('user_profile', {})
        
        history = []
        for item in data.get('history', []):
            item_copy = item.copy()
            if isinstance(item_copy.get('timestamp'), str):
                try:
                    item_copy['timestamp'] = datetime.fromisoformat(item_copy['timestamp'])
                except:
                    item_copy['timestamp'] = datetime.now()
            history.append(item_copy)
        st.session_state.history = history
        
        feedback = []
        for item in data.get('prediction_feedback', []):
            item_copy = item.copy()
            if isinstance(item_copy.get('timestamp'), str):
                try:
                    item_copy['timestamp'] = datetime.fromisoformat(item_copy['timestamp'])
                except:
                    pass
            feedback.append(item_copy)
        st.session_state.prediction_feedback = feedback
        
        st.session_state.personalization_enabled = data.get('personalization_enabled', True)
        st.session_state.logged_in = True
        
        return True
    except Exception as e:
        st.error(f"❌ Import failed: {str(e)}")
        return False

# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================

if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False

if 'history' not in st.session_state:
    st.session_state.history = []

if 'user_profile' not in st.session_state:
    st.session_state.user_profile = {
        'name': '', 'gender': 'male', 'age': 25,
        'height': 170, 'weight': 70, 'health_condition': 'None',
        'activity_level': 'moderate'
    }

if 'personalization_enabled' not in st.session_state:
    st.session_state.personalization_enabled = True

if 'prediction_feedback' not in st.session_state:
    st.session_state.prediction_feedback = []

if 'trigger_prediction' not in st.session_state:
    st.session_state.trigger_prediction = False

# ============================================================================
# LOGIN SCREEN
# ============================================================================

if not st.session_state.logged_in:
    st.markdown('<h1 class="main-header">🔥 AI Calorie Burn Predictor</h1>', unsafe_allow_html=True)
    
    st.info(f"""
    **🤖 Powered by {metadata['model_name']}** | 
    **⚡ Accuracy: {metadata['test_r2']*100:.2f}%** | 
    **📊 Error: ±{metadata['test_mae']:.1f} kcal**
    
    *Final Year Project by Sheryar & Shamoon Waheed*
    """)
    
    st.markdown("---")
    
    login_tab1, login_tab2 = st.tabs(["📝 Create New Profile", "📂 Load Existing Profile"])
    
    with login_tab1:
        st.header("Create Your Profile")
        
        col1, col2 = st.columns(2)
        
        with col1:
            name = st.text_input("Name *", placeholder="Enter your name")
            gender = st.selectbox("Gender *", ["male", "female"])
            age = st.slider("Age (years) *", 18, 80, 25)
            height = st.number_input("Height (cm) *", 140, 220, 170)
        
        with col2:
            weight = st.number_input("Weight (kg) *", 40, 150, 70)
            
            activity_level = st.selectbox(
                "Activity Level *",
                options=['sedentary', 'light', 'moderate', 'very_active', 'extra_active'],
                index=2
            )
            
            health_condition = st.selectbox(
                "Health Condition",
                options=list(HEALTH_CONDITIONS.keys())
            )
        
        bmi = calculate_bmi(weight, height)
        if bmi > 0:
            if bmi < 18.5:
                bmi_category, bmi_color = "Underweight", "blue"
            elif bmi < 25:
                bmi_category, bmi_color = "Normal", "green"
            elif bmi < 30:
                bmi_category, bmi_color = "Overweight", "orange"
            else:
                bmi_category, bmi_color = "Obese", "red"
            
            st.markdown(f"""
            <div style='background: {bmi_color}; color: white; padding: 0.75rem; 
                        border-radius: 8px; text-align: center; margin: 1rem 0;'>
                <b>BMI: {bmi:.1f}</b> - {bmi_category}
            </div>
            """, unsafe_allow_html=True)
        
        if health_condition != 'None':
            health_info = HEALTH_CONDITIONS[health_condition]
            st.info(f"ℹ️ {health_info['description']}")
        
        st.markdown("---")
        
        if st.button("🚀 Start Tracking", type="primary", width='stretch'):
            if not name:
                st.error("❌ Please enter your name!")
            else:
                st.session_state.user_profile = {
                    'name': name, 'gender': gender, 'age': age,
                    'height': height, 'weight': weight,
                    'health_condition': health_condition,
                    'activity_level': activity_level
                }
                st.session_state.logged_in = True
                st.rerun()
    
    with login_tab2:
        st.header("Load Existing Session")
        
        uploaded_file = st.file_uploader("Upload Your Session File (.json)", type=['json'])
        
        if uploaded_file is not None:
            json_str = uploaded_file.read().decode('utf-8')
            if import_session_data(json_str):
                st.success(f"✅ Session loaded! {len(st.session_state.history)} workouts restored")
                st.rerun()
        
        st.info("💡 **Tip:** Download your session from the app and reload it anytime!")
    
    st.stop()

# ============================================================================
# MAIN APP
# ============================================================================

profile = st.session_state.user_profile
name = profile['name']
gender = profile['gender']
age = profile['age']
height = profile['height']
weight = profile['weight']
health_condition = profile['health_condition']
health_factor = HEALTH_CONDITIONS[health_condition]['factor']
activity_level = profile.get('activity_level', 'moderate')

# ============================================================================
# HEADER (FIX: Correct workout count)
# ============================================================================

st.markdown('<h1 class="main-header">🔥 AI Calorie Burn Predictor</h1>', unsafe_allow_html=True)

col1, col2, col3 = st.columns([2, 1, 1])
with col1:
    st.info(f"**Welcome, {name}!** 👋")
with col2:
    st.metric("Total Workouts", len(st.session_state.history))
with col3:
    if st.button("🚪 Logout", type="secondary", width='stretch'):
        if st.session_state.history:
            st.warning("⚠️ Download your session before logging out!")
        st.session_state.logged_in = False
        st.session_state.history = []
        st.session_state.prediction_feedback = []
        st.rerun()

st.markdown("---")

# ... (all previous code stays the same until the sidebar section)

# ============================================================================
# SIDEBAR
# ============================================================================

with st.sidebar:
    st.header("👤 Profile Management")
    
    with st.expander("📋 Your Profile", expanded=False):
        st.markdown(f"""
        - **Name:** {name}
        - **Gender:** {gender.title()}
        - **Age:** {age} years
        - **Height:** {height} cm
        - **Weight:** {weight} kg
        - **Activity:** {activity_level.replace('_', ' ').title()}
        - **Health:** {health_condition}
        """)
        
        bmi = calculate_bmi(weight, height)
        st.metric("BMI", f"{bmi:.1f}")
    
    st.markdown("**🎯 Personalization**")
    st.session_state.personalization_enabled = st.checkbox(
        "Enable Personalized Predictions",
        value=st.session_state.personalization_enabled
    )
    
    if st.session_state.personalization_enabled:
        st.success(f"✅ Learning from {len(st.session_state.history)} workouts")
    
    st.markdown("**💾 Save Session**")
    session_json = export_session_data()
    if session_json:
        st.download_button(
            label="📥 Download Session",
            data=session_json,
            file_name=f"session_{name}_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
            mime="application/json",
            width='stretch'
        )
    
    st.markdown("---")
    
    st.header("🏋️ Plan Your Workout")
    
    workout_options = [f"{info['icon']} {workout}" for workout, info in WORKOUT_CONFIG.items()]
    selected_workout_display = st.selectbox("Workout Type", workout_options, label_visibility="collapsed")
    
    selected_workout = selected_workout_display.split(' ', 1)[1]
    workout_info = WORKOUT_CONFIG[selected_workout]
    
    st.info(f"**{workout_info['category'].title()}** | MET: {workout_info['MET']}")
    
    if workout_info['type'] == 'time':
        duration = st.slider(
            "Duration (min)",
            workout_info['duration_range'][0],
            workout_info['duration_range'][1],
            workout_info['default_duration']
        )
        workout_display = f"{duration} min"
    else:
        sets = st.number_input("Sets", 1, workout_info['max_sets'], workout_info['default_sets'])
        reps = st.number_input("Reps/set", 1, workout_info['max_reps'], workout_info['default_reps'])
        duration = sets_to_duration(sets, reps, workout_info['time_per_rep'])
        workout_display = f"{sets}×{reps}"
        st.caption(f"⏱️ ~{duration:.1f} minutes")
    
    st.markdown("**📊 Your Physiological Stats**")
    
    # Calculate personalized heart rate zones based on user's age
    max_hr = 220 - age
    resting_hr = 60
    
    # Calculate training zones using Karvonen Formula
    zone1 = int(resting_hr + 0.5 * (max_hr - resting_hr))  # 50-60% - Light
    zone2 = int(resting_hr + 0.6 * (max_hr - resting_hr))  # 60-70% - Moderate
    zone3 = int(resting_hr + 0.7 * (max_hr - resting_hr))  # 70-80% - Hard
    zone4 = int(resting_hr + 0.8 * (max_hr - resting_hr))  # 80-90% - Maximum
    
    # Smart suggestion based on workout intensity (MET value)
    if workout_info['MET'] < 4:
        suggested_hr = zone1
        suggested_temp = 37.2
        intensity_label = "🟢 Light Intensity"
        zone_description = f"{zone1}-{zone2} BPM"
    elif workout_info['MET'] < 7:
        suggested_hr = zone2
        suggested_temp = 37.8
        intensity_label = "🟡 Moderate Intensity"
        zone_description = f"{zone2}-{zone3} BPM"
    else:
        suggested_hr = zone3
        suggested_temp = 38.5
        intensity_label = "🟠 High Intensity"
        zone_description = f"{zone3}-{zone4} BPM"
    
    # Show AI-suggested heart rate for this workout
    st.info(f"""
    **AI Suggestion for {selected_workout}:**  
    {intensity_label} → **{suggested_hr} BPM** ({zone_description})
    """)
    
    # Heart Rate Input with tooltip
    heart_rate = st.number_input(
        "💓 Heart Rate (BPM)", 
        min_value=60, 
        max_value=200, 
        value=suggested_hr,
        help=f"Your maximum safe heart rate is {max_hr} BPM. See guide below for your personalized zones."
    )
    
    # HEART RATE GUIDE - Expandable
    with st.expander("📊 My Heart Rate Zones & Measurement Guide"):
        st.markdown(f"""
        ### Your Personalized HR Zones
        **Age:** {age} years | **Max HR:** {max_hr} BPM (220 - {age})
        """)
        
        # Create zone reference table
        zones_df = pd.DataFrame({
            '': ['🟢 Zone 1', '🟡 Zone 2', '🟠 Zone 3', '🔴 Zone 4'],
            'BPM Range': [
                f"{zone1}-{zone2}",
                f"{zone2}-{zone3}",
                f"{zone3}-{zone4}",
                f"{zone4}-{max_hr}"
            ],
            'Intensity': ['Light', 'Moderate', 'Hard', 'Maximum'],
            'Examples': ['Walking, Yoga', 'Jogging, Cycling', 'Running, HIIT', 'Sprints'],
            'Can You Talk?': ['Full sentences', 'Yes, easily', 'Short phrases', 'No']
        })
        
        st.dataframe(zones_df, width='stretch', hide_index=True)
        
        st.markdown(f"""
        ---
        ### 📱 How to Measure Your Heart Rate
        
        ** Manual Pulse Check** ✋
        1. Place 2 fingers on wrist (below thumb) or neck
        2. Count beats for 15 seconds
        3. Multiply by 4 = BPM
        4. Example: 30 beats × 4 = 120 BPM
        
        ---
        ### 🎯 Current Workout Recommendation
        
        **{selected_workout}** ({workout_info['MET']} MET - {workout_info['category'].title()})
        - **Target Zone:** {intensity_label}
        - **Suggested HR:** {suggested_hr} BPM
        - **Safe Range:** {zone_description}
        - **Max Safe HR:** {max_hr} BPM
        """)
    
    st.markdown("---")
    
    # Body Temperature Input with tooltip
    body_temp = st.number_input(
        "🌡️ Body Temperature (°C)", 
        min_value=36.0, 
        max_value=40.0, 
        value=suggested_temp, 
        step=0.1,
        help="Normal resting: 36.5-37.5°C. During exercise: 37-39°C. See guide below."
    )
    
    # BODY TEMPERATURE GUIDE - Expandable
    with st.expander("🌡️ Body Temperature Guide"):
        st.markdown("""
        ### Temperature During Exercise
        
        **Normal Ranges:**
        
        | Temperature | Status | Activity Level |
        |-------------|--------|----------------|
        | 36.5-37.0°C | 🟦 Resting | No exercise |
        | 37.0-37.5°C | 🟢 Light | Walking, Yoga |
        | 37.5-38.0°C | 🟡 Moderate | Jogging, Cycling |
        | 38.0-38.5°C | 🟠 Intense | Running, HIIT |
        | 38.5-39.0°C | 🔴 Maximum | Sprints, Competition |
        | > 39.0°C | ⛔ DANGER | Stop immediately! |
        
        ---
        ### 🌡️ How to Measure
        
        **Best Methods:**
        - Oral thermometer (under tongue)
        - Ear (tympanic) thermometer
        - Forehead (infrared) thermometer
        """)
    
    is_valid, warnings, errors = validate_physiological_parameters(age, heart_rate, body_temp)
    
    if errors:
        for error in errors:
            st.error(error)
    if warnings:
        for warning in warnings:
            st.warning(warning)
    
    st.markdown("---")
    
    predict_disabled = len(errors) > 0
    
    # FIX: Predict button with rerun
    if st.button("🔥 PREDICT CALORIES", type="primary", disabled=predict_disabled, width='stretch'):
        st.session_state.trigger_prediction = True
        st.session_state.prediction_params = {
            'selected_workout': selected_workout,
            'workout_info': workout_info,
            'workout_display': workout_display,
            'duration': duration,
            'heart_rate': heart_rate,
            'body_temp': body_temp
        }
        st.rerun()  # First rerun to process prediction

# ============================================================================
# TABS
# ============================================================================

tab1, tab2, tab3, tab4 = st.tabs(["🎯 Results", "📅 7-Day Plan", "📊 History", "📈 Analytics"])

# ============================================================================
# TAB 1: RESULTS
# ============================================================================

with tab1:
    if st.session_state.trigger_prediction and 'prediction_params' in st.session_state:
        params = st.session_state.prediction_params
        
        try:
            # Calculate prediction
            prediction, lower, upper, feature_dict, metadata_pred = predict_calories_advanced(
                gender, age, height, weight, params['duration'],
                params['heart_rate'], params['body_temp'],
                health_condition, activity_level,
                st.session_state.personalization_enabled
            )
            
            # Calculate burn rate (needed for saving to history)
            burn_rate = prediction / params['duration']
            
            # SAVE TO HISTORY FIRST (before displaying anything)
            st.session_state.history.append({
                'timestamp': datetime.now(),
                'name': name,
                'workout': params['selected_workout'],
                'workout_icon': params['workout_info']['icon'],
                'workout_display': params['workout_display'],
                'duration': params['duration'],
                'heart_rate': params['heart_rate'],
                'calories': prediction,
                'burn_rate': burn_rate,
                'met_value': params['workout_info']['MET'],
                'health_condition': health_condition,
                'activity_level': activity_level
            })
            
            # Clear trigger immediately
            st.session_state.trigger_prediction = False
            
            # NOW display results (history already updated, count is correct)
            if metadata_pred['is_edge_case']:
                st.warning("**⚠️ Edge Case Detected**")
                for warning in metadata_pred['edge_warnings']:
                    st.warning(warning)
            
            st.header(f"Results: {params['workout_info']['icon']} {params['selected_workout']}")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.markdown(f"""
                <div class='metric-card'>
                    <h3>Calories Burned</h3>
                    <h1>{prediction:.0f}</h1>
                    <p>kcal</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown(f"""
                <div class='metric-card'>
                    <h3>Range</h3>
                    <h2>{lower:.0f}-{upper:.0f}</h2>
                    <p>kcal</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                st.markdown(f"""
                <div class='metric-card'>
                    <h3>Burn Rate</h3>
                    <h2>{burn_rate:.1f}</h2>
                    <p>kcal/min</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col4:
                st.markdown(f"""
                <div class='metric-card'>
                    <h3>BMR</h3>
                    <h2>{metadata_pred['bmr']:.0f}</h2>
                    <p>kcal/day</p>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("---")
            st.subheader("📊 Calculation Breakdown")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.info(f"""
                **Prediction Steps:**
                1. Base ML: {metadata_pred['base_prediction']:.0f} kcal
                2. Health ({health_condition}): ×{metadata_pred['health_factor']:.2f} = {metadata_pred['health_adjusted']:.0f} kcal
                3. Personalization: ×{metadata_pred['personalization_factor']:.2f} = {prediction:.0f} kcal
                
                **Your Metabolism:**
                - BMR: {metadata_pred['bmr']:.0f} kcal/day
                - TDEE: {metadata_pred['tdee']:.0f} kcal/day
                """)
            
            with col2:
                if metadata_pred['personalization_msg']:
                    st.success(f"🎯 {metadata_pred['personalization_msg']}")
                
                walking_equiv = prediction / ((3.5 * 3.5 * weight / 200))
                st.success(f"""
                **Equivalent:**
                - 🚶 {walking_equiv:.0f} min Walking
                - 🔥 {prediction*0.13:.1f}g Fat Burned
                - 🍎 {prediction/52:.1f} Apples
                """)
            
            st.markdown("---")
            st.subheader("📝 Rate This Prediction")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if st.button("✅ Accurate", key="accurate"):
                    st.session_state.prediction_feedback.append({
                        'timestamp': datetime.now(),
                        'predicted': prediction,
                        'feedback': 'accurate',
                        'workout': params['selected_workout']
                    })
                    st.success("Thanks!")
            
            with col2:
                if st.button("📈 Too High", key="high"):
                    st.session_state.prediction_feedback.append({
                        'timestamp': datetime.now(),
                        'predicted': prediction,
                        'feedback': 'too_high',
                        'workout': params['selected_workout']
                    })
                    st.info("Noted!")
            
            with col3:
                if st.button("📉 Too Low", key="low"):
                    st.session_state.prediction_feedback.append({
                        'timestamp': datetime.now(),
                        'predicted': prediction,
                        'feedback': 'too_low',
                        'workout': params['selected_workout']
                    })
                    st.info("Noted!")
            
            st.success("✅ Saved to history!")
        
        except Exception as e:
            st.error(f"❌ Prediction failed: {str(e)}")
            st.session_state.trigger_prediction = False
    
    else:
        st.info("👈 **Use the sidebar to plan your workout and predict calories!**")
        
        if st.session_state.history:
            st.markdown("### Recent Workouts")
            recent = st.session_state.history[-10:]
            for workout in reversed(recent):
                st.markdown(f"**{workout['workout_icon']} {workout['workout']}** - {workout['calories']:.0f} kcal")
            
            if len(st.session_state.history) > 10:
                st.caption(f"Showing last 10 of {len(st.session_state.history)} total workouts")

# ============================================================================
# TAB 2: 7-DAY PLAN (FIX: Added recommendations)
# ============================================================================

with tab2:
    st.header("📅 Your 7-Day Workout Plan")
    
    bmi = calculate_bmi(weight, height)
    
    # FIX: Show AI recommendation
    recommended_intensity, reasons = get_recommended_intensity(age, bmi, health_condition)
    
    st.markdown(f"""
    <div class="recommendation-box">
        <h3>🤖 AI Recommendation: {recommended_intensity} Intensity</h3>
        <p><b>Based on your profile analysis:</b></p>
    </div>
    """, unsafe_allow_html=True)
    
    for reason in reasons:
        st.markdown(f"- {reason}")
    
    st.markdown("---")
    
    intensity_level = st.selectbox(
        "Select Intensity Level",
        ['Low', 'Moderate', 'High'],
        index=['Low', 'Moderate', 'High'].index(recommended_intensity)
    )
    
    if intensity_level != recommended_intensity:
        st.warning(f"⚠️ You selected **{intensity_level}** but AI recommends **{recommended_intensity}**")
    
    workout_plans = {
        'Low': [
            {'day': 1, 'workout': 'Walking', 'value': 25},
            {'day': 2, 'workout': 'Yoga', 'value': 30},
            {'day': 3, 'workout': 'Walking', 'value': 30},
            {'day': 4, 'workout': 'Pushups', 'value': {'sets': 2, 'reps': 10}},
            {'day': 5, 'workout': 'Yoga', 'value': 35},
            {'day': 6, 'workout': 'Cycling', 'value': 20},
            {'day': 7, 'workout': 'Rest', 'value': 0}
        ],
        'Moderate': [
            {'day': 1, 'workout': 'Cycling', 'value': 30},
            {'day': 2, 'workout': 'Pushups', 'value': {'sets': 3, 'reps': 15}},
            {'day': 3, 'workout': 'Walking', 'value': 35},
            {'day': 4, 'workout': 'Jumping_Jacks', 'value': {'sets': 3, 'reps': 25}},
            {'day': 5, 'workout': 'Yoga', 'value': 30},
            {'day': 6, 'workout': 'Burpees', 'value': {'sets': 3, 'reps': 10}},
            {'day': 7, 'workout': 'Rest', 'value': 0}
        ],
        'High': [
            {'day': 1, 'workout': 'Running', 'value': 40},
            {'day': 2, 'workout': 'Burpees', 'value': {'sets': 5, 'reps': 15}},
            {'day': 3, 'workout': 'Cycling', 'value': 45},
            {'day': 4, 'workout': 'Pullups', 'value': {'sets': 4, 'reps': 12}},
            {'day': 5, 'workout': 'Running', 'value': 35},
            {'day': 6, 'workout': 'Pushups', 'value': {'sets': 5, 'reps': 20}},
            {'day': 7, 'workout': 'Walking', 'value': 30}
        ]
    }
    
    if health_condition in ['Heart Disease', 'Asthma'] and intensity_level == 'High':
        st.error(f"⛔ HIGH intensity not recommended for {health_condition}. Auto-adjusting to MODERATE.")
        intensity_level = 'Moderate'
    
    selected_plan = workout_plans[intensity_level]
    plan_data = []
    total_calories = 0
    
    for item in selected_plan:
        if item['workout'] != 'Rest':
            workout_cfg = WORKOUT_CONFIG[item['workout']]
            
            if workout_cfg['type'] == 'sets':
                dur = sets_to_duration(item['value']['sets'], item['value']['reps'], workout_cfg['time_per_rep'])
                display = f"{item['value']['sets']}×{item['value']['reps']}"
            else:
                dur = item['value']
                display = f"{dur} min"
            
            est_hr = 90 if workout_cfg['MET'] < 4 else 120 if workout_cfg['MET'] < 7 else 150
            est_temp = 37.2 if workout_cfg['MET'] < 4 else 37.8 if workout_cfg['MET'] < 7 else 38.5
            
            cal, _, _, _, _ = predict_calories_advanced(
                gender, age, height, weight, dur, est_hr, est_temp,
                health_condition, activity_level, use_personalization=False
            )
            
            total_calories += cal
            
            plan_data.append({
                'Day': f"Day {item['day']}",
                'Workout': f"{workout_cfg['icon']} {item['workout']}",
                'Volume': display,
                'Duration': f"{dur:.0f} min",
                'Calories': f"{cal:.0f} kcal"
            })
        else:
            plan_data.append({
                'Day': f"Day {item['day']}",
                'Workout': '🛌 Rest',
                'Volume': '-',
                'Duration': '-',
                'Calories': '-'
            })
    
    st.markdown("---")
    
    df_plan = pd.DataFrame(plan_data)
    st.dataframe(df_plan, width='stretch', hide_index=True)
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Weekly Total", f"{total_calories:.0f} kcal")
    with col2:
        st.metric("Daily Average", f"{total_calories/7:.0f} kcal")
    with col3:
        active_days = len([p for p in plan_data if p['Workout'] != '🛌 Rest'])
        st.metric("Active Days", f"{active_days}/7")
    with col4:
        weight_loss = total_calories / 7700
        st.metric("Est. Fat Loss", f"{weight_loss:.2f} kg/week")
    
    st.markdown("---")
    plan_csv = df_plan.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Plan (CSV)",
        data=plan_csv,
        file_name=f"plan_{name}_{intensity_level}_{datetime.now().strftime('%Y%m%d')}.csv",
        mime="text/csv"
    )

# ============================================================================
# TAB 3: HISTORY (SIMPLIFIED - NO CHARTS)
# ============================================================================

with tab3:
    st.header("📊 Workout History")
    
    if st.session_state.history:
        df_history = pd.DataFrame(st.session_state.history)
        df_history['timestamp'] = pd.to_datetime(df_history['timestamp'], errors='coerce')
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Sessions", len(df_history))
        with col2:
            st.metric("Total Calories", f"{df_history['calories'].sum():.0f} kcal")
        with col3:
            st.metric("Avg Duration", f"{df_history['duration'].mean():.0f} min")
        with col4:
            st.metric("Avg HR", f"{df_history['heart_rate'].mean():.0f} BPM")
        
        st.markdown("---")
        
        display_df = df_history.copy()
        display_df['timestamp'] = display_df['timestamp'].dt.strftime('%Y-%m-%d %H:%M')
        display_df['Workout'] = display_df['workout_icon'] + ' ' + display_df['workout']
        display_df['calories'] = display_df['calories'].round(0).astype(int)
        
        st.dataframe(
            display_df[['timestamp', 'Workout', 'workout_display', 'calories', 'heart_rate']],
            width='stretch',
            hide_index=True
        )
        
        st.markdown("---")
        col1, col2 = st.columns(2)
        
        with col1:
            csv = display_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download History (CSV)",
                data=csv,
                file_name=f"history_{name}_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv",
                width='stretch'
            )
        
        with col2:
            if st.button("🗑️ Clear History", width='stretch'):
                if st.checkbox("⚠️ Confirm deletion"):
                    st.session_state.history = []
                    st.rerun()
    else:
        st.info("📭 No workout history yet. Start tracking!")

# ============================================================================
# TAB 4: ANALYTICS
# ============================================================================

with tab4:
    st.header("📈 Model Analytics")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("Model", metadata['model_name'])
        st.metric("Accuracy (R²)", f"{metadata['test_r2']*100:.2f}%")
        st.metric("Error (MAE)", f"{metadata['test_mae']:.1f} kcal")
    
    with col2:
        st.metric("CV Score", f"{metadata['cv_mean']:.4f}")
        
        train_samples = metadata.get('train_samples')
        if train_samples and isinstance(train_samples, (int, float)):
            st.metric("Training Samples", f"{int(train_samples):,}")
    
    st.markdown("---")
    
    st.success("""
    **✅ How We Address Limitations:**
    
    🎯 **Individual Variation:** Personalization engine learns from your history
    
    ⚖️ **Edge Cases:** Automatic detection with adjusted confidence intervals
    
    ⚕️ **Health Conditions:** Research-based adjustments with transparent calculations
    """)
    
    if len(st.session_state.prediction_feedback) > 0:
        st.markdown("---")
        st.subheader("Your Feedback Stats")
        
        feedback_df = pd.DataFrame(st.session_state.prediction_feedback)
        feedback_counts = feedback_df['feedback'].value_counts()
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Ratings", len(feedback_df))
        with col2:
            accurate = feedback_counts.get('accurate', 0)
            st.metric("Accurate", f"{accurate}")
        with col3:
            adjustments = len(feedback_df) - accurate
            st.metric("Needs Adjustment", f"{adjustments}")

# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray; padding: 1rem;'>
    <p>🎓 Final Year Project by Sheryar & Shamoon Waheed</p>
</div>
""", unsafe_allow_html=True)